//! Typed reads of whole datasets.

use super::{
    Hdf5File,
    chunked_read::{ChunkedRead, reserve},
    dataset_io::confirm_region,
    reader,
};
use crate::{
    constants::UNDEFINED_ADDRESS,
    dataset::{Hdf5Dataset, StorageLayout},
    datatype::representation::is_plain_number,
    object_header::{ObjectHeader, message_types},
};
use alloc::{format, vec, vec::Vec};
use consus_core::{
    ByteOrder, Datatype, Error, Layout, NumericElement, Result, Shape, decode_exact,
    decode_in_place,
};
use consus_io::ReadAt;

/// Bytes that a contiguous read decodes at a time: a multiple of the size of
/// every number, and small enough to stay in the cache until it is decoded.
const BLOCK_BYTES: usize = 256 * 1024;

/// A whole dataset of numbers in memory.
///
/// The values are in the order of the file, which is row-major for the
/// dimensions that the file states. [`Self::dims`] gives the dimensions for a
/// row-major or a column-major array of these values, so neither is a copy.
#[derive(Debug, Clone, PartialEq)]
pub struct Hdf5Array<T> {
    shape: Shape,
    values: Vec<T>,
}

impl<T> Hdf5Array<T> {
    /// The shape that the file states.
    #[must_use]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The values in the order of the file.
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// The values in the order of the file, without a copy.
    #[must_use]
    pub fn into_values(self) -> Vec<T> {
        self.values
    }

    /// The dimensions of the array of rank `N` whose elements in `layout` order
    /// are [`Self::values`].
    ///
    /// A C or Rust program reads and writes HDF5 dimensions as they are, which is
    /// [`Layout::RowMajor`]. MATLAB, Fortran, and Julia store the values of a
    /// column-major array with its dimensions reversed, so the array that they
    /// wrote has the dimensions for [`Layout::ColumnMajor`].
    ///
    /// # Errors
    ///
    /// [`Error::ShapeError`] if the dataset does not have rank `N`. A null
    /// dataspace has no rank.
    pub fn dims<const N: usize>(&self, layout: Layout) -> Result<[usize; N]> {
        let stored = self.shape.current_dims();
        let mut dims = <[usize; N]>::try_from(stored.as_slice())
            .ok()
            .filter(|_| !self.shape.is_null())
            .ok_or_else(|| Error::ShapeError {
                message: format!("expected rank {N}, found the shape {stored:?}"),
            })?;
        if layout == Layout::ColumnMajor {
            dims.reverse();
        }
        Ok(dims)
    }

    /// The only value of a scalar, or of an array of any rank with one element,
    /// which is how MATLAB and k-Wave store a scalar.
    ///
    /// # Errors
    ///
    /// [`Error::ShapeError`] if there is not exactly one element.
    pub fn into_scalar(self) -> Result<T> {
        let count = self.values.len();
        let mut values = self.values.into_iter();
        match (values.next(), count) {
            (Some(value), 1) => Ok(value),
            _ => Err(Error::ShapeError {
                message: format!("expected one element, found {count}"),
            }),
        }
    }
}

/// Check that every element of a dataset is a number and nothing else.
///
/// # Errors
///
/// [`Error::UnsupportedFeature`] if a plain decode would give other numbers.
fn check_plain_number(header: &ObjectHeader, datatype: &Datatype) -> Result<()> {
    let message = reader::find_message(header, message_types::DATATYPE)
        .expect("invariant: the metadata has the datatype");
    if is_plain_number(message.body()?, datatype)? {
        return Ok(());
    }
    Err(Error::UnsupportedFeature {
        feature: format!("numbers that are not stored as {datatype:?} in all bits of an element"),
    })
}

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// Read the whole dataset at `path` as numbers of type `T`.
    ///
    /// Contiguous, compact and chunked datasets, filters, and fill values are read as in
    /// [`Self::read_dataset_raw`]. The stored numbers may have another type and
    /// byte order. [`decode_exact`] converts them, and a value that `T` does not
    /// hold is an error: a negative integer for `u64`, or a 64-bit float for
    /// `f32`.
    ///
    /// # Errors
    ///
    /// - The errors of [`Self::open_path`], such as [`Error::NotFound`], and of
    ///   [`Self::dataset_at`] if the object is not a dataset.
    /// - [`Error::DatatypeMismatch`] if the dataset does not hold numbers, or `T`
    ///   does not hold them. Datatypes are compared before any data is read.
    /// - [`Error::UnsupportedFeature`] for numbers that take only some of the bits
    ///   of an element, such as those of a 12-bit converter, and for floats that
    ///   are not IEEE 754. libhdf5 converts them.
    /// - The errors of [`Self::read_dataset_raw`], such as
    ///   [`Error::ResourceLimit`] for a chunked dataset over the budget.
    ///
    /// # Examples
    ///
    /// MATLAB stores a 2 x 3 matrix as a 3 x 2 dataset.
    ///
    /// ```
    /// use consus_core::{Layout, NumericElement, Shape, encode_elements};
    /// use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps};
    /// use consus_hdf5::{Hdf5File, Hdf5FileBuilder};
    /// use consus_io::MemCursor;
    ///
    /// let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    /// builder.add_dataset(
    ///     "m",
    ///     &i16::DATATYPE,
    ///     &Shape::fixed(&[3, 2]),
    ///     &encode_elements(&[11_i16, 21, 12, 22, 13, 23]),
    ///     &DatasetCreationProps::default(),
    /// )?;
    /// let file = Hdf5File::open(MemCursor::from_bytes(builder.finish()?))?;
    ///
    /// let matrix = file.read_array::<f64>("/m")?;
    /// let [rows, columns] = matrix.dims(Layout::ColumnMajor)?;
    /// assert_eq!((rows, columns), (2, 3));
    /// let (row, column) = (1, 2);
    /// assert_eq!(matrix.values()[row + rows * column], 23.0);
    /// # Ok::<(), consus_core::Error>(())
    /// ```
    pub fn read_array<T: NumericElement>(&self, path: &str) -> Result<Hdf5Array<T>> {
        self.read_array_at(self.open_path(path)?)
    }

    /// Read the whole dataset at `path` as numbers of type `T`, or `None` if
    /// nothing is there.
    ///
    /// # Errors
    ///
    /// Those of [`Self::read_array`] without [`Error::NotFound`]. An object that
    /// is there and cannot be read is an error.
    pub fn find_array<T: NumericElement>(&self, path: &str) -> Result<Option<Hdf5Array<T>>> {
        self.find_path(path)?
            .map(|address| self.read_array_at(address))
            .transpose()
    }

    /// Read a whole dataset from its object header address, as
    /// [`Self::read_array`] does from its path.
    ///
    /// # Errors
    ///
    /// Those of [`Self::read_array`], without those of the path.
    pub fn read_array_at<T: NumericElement>(
        &self,
        object_header_address: u64,
    ) -> Result<Hdf5Array<T>> {
        let header = self.dataset_header(object_header_address)?;
        let mut dataset = reader::read_dataset_metadata(&header, &self.ctx)?;
        dataset.object_header_address = object_header_address;
        // Without data this compares the datatypes, or fails for no numbers.
        decode_exact::<T>(&[], &dataset.datatype, &mut Vec::new())?;
        check_plain_number(&header, &dataset.datatype)?;

        let values = match (dataset.data_address, T::stored_order(&dataset.datatype)) {
            (Some(address), _)
                if dataset.layout == StorageLayout::Contiguous
                    && address != UNDEFINED_ADDRESS
                    && !dataset.shape.is_null() =>
            {
                self.read_contiguous_elements(&dataset, address)?
            }
            (_, Some(order))
                if dataset.layout == StorageLayout::Chunked && !dataset.shape.is_null() =>
            {
                self.read_chunked_elements(&header, order)?
            }
            _ => {
                let raw = self.read_dataset_raw(&dataset, None)?;
                let mut values = Vec::new();
                reserve(&mut values, dataset.shape.num_elements())?;
                decode_exact(&raw, &dataset.datatype, &mut values)?;
                values
            }
        };
        Ok(Hdf5Array {
            shape: dataset.shape,
            values,
        })
    }

    /// Read a chunked dataset that stores `T` in `byte_order` into its values, so
    /// that they are the only copy of the data.
    fn read_chunked_elements<T: NumericElement>(
        &self,
        header: &ObjectHeader,
        byte_order: ByteOrder,
    ) -> Result<Vec<T>> {
        let registry = consus_compression::DefaultCodecRegistry::new();
        let plan = ChunkedRead::new(header, &self.ctx, None, &registry)?;
        let chunks = self.chunk_list(&plan)?;

        let count = plan.byte_count() / size_of::<T>();
        let mut values = Vec::new();
        reserve(&mut values, count)?;
        values.resize(count, T::default());
        decode_in_place(&mut values, byte_order, |bytes| {
            plan.fill_missing(&chunks, bytes)?;
            self.read_chunks(&plan, &chunks, bytes)
        })?;
        Ok(values)
    }

    /// Decode a contiguous dataset block by block, so that only its values and
    /// one block are in memory.
    fn read_contiguous_elements<T: NumericElement>(
        &self,
        dataset: &Hdf5Dataset,
        address: u64,
    ) -> Result<Vec<T>> {
        let element_size = dataset
            .datatype
            .element_size()
            .expect("invariant: decode_exact accepted the datatype of a number");
        let bytes = self.contiguous_byte_count(dataset, element_size)?;
        confirm_region(&self.source, address, bytes)?;

        let mut values = Vec::new();
        reserve(&mut values, bytes / element_size)?;
        let mut block = vec![0; bytes.min(BLOCK_BYTES)];
        for start in (0..bytes).step_by(BLOCK_BYTES) {
            let part = &mut block[..(bytes - start).min(BLOCK_BYTES)];
            // The last byte of the dataset was read, so no address overflows.
            self.source.read_at(address + start as u64, part)?;
            decode_exact(part, &dataset.datatype, &mut values)?;
        }
        Ok(values)
    }
}
