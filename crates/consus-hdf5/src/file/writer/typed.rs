//! Attributes and datasets from Rust values.

use super::{DatasetCreationProps, Hdf5FileBuilder, SubGroupBuilder};
use crate::property_list::DatasetLayout;
use alloc::{format, vec, vec::Vec};
use consus_core::{
    Datatype, Error, Layout, NumericElement, Result, Shape, StringEncoding, encode_elements,
};

/// An attribute to write, made from Rust values.
///
/// The writers take the raw form of an attribute, which [`Self::parts`] gives.
/// [`ArraySpec::attributes`] and [`Hdf5FileBuilder::add_root_attributes`] take the
/// attribute itself.
#[derive(Debug, Clone, PartialEq)]
pub struct AttributeSpec<'a> {
    name: &'a str,
    datatype: Datatype,
    shape: Shape,
    raw_data: Vec<u8>,
}

impl<'a> AttributeSpec<'a> {
    /// A scalar with a string of fixed length.
    ///
    /// The string is declared as ASCII if it is, and as UTF-8 otherwise. HDF5 has
    /// no fixed length of 0, so an empty string is one null character.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] if `text` has a null character. Readers end the
    /// string there.
    pub fn text(name: &'a str, text: &str) -> Result<Self> {
        Self::encode_texts(name, &[text], Shape::scalar())
    }

    /// An array of strings of the length of the longest, padded with null
    /// characters.
    ///
    /// # Errors
    ///
    /// Those of [`Self::text`].
    pub fn texts<S: AsRef<str>>(name: &'a str, texts: &[S]) -> Result<Self> {
        Self::encode_texts(name, texts, Shape::fixed(&[texts.len()]))
    }

    /// A scalar number.
    #[must_use]
    pub fn number<T: NumericElement>(name: &'a str, value: T) -> Self {
        Self {
            shape: Shape::scalar(),
            ..Self::numbers(name, &[value])
        }
    }

    /// An array of numbers.
    #[must_use]
    pub fn numbers<T: NumericElement>(name: &'a str, values: &[T]) -> Self {
        Self {
            name,
            datatype: T::DATATYPE,
            shape: Shape::fixed(&[values.len()]),
            raw_data: encode_elements(values),
        }
    }

    /// `(name, datatype, shape, raw_data)`, which the raw writers take.
    #[must_use]
    pub fn parts(&self) -> (&str, &Datatype, &Shape, &[u8]) {
        (self.name, &self.datatype, &self.shape, &self.raw_data)
    }

    fn encode_texts<S: AsRef<str>>(name: &'a str, texts: &[S], shape: Shape) -> Result<Self> {
        let texts = texts.iter().map(AsRef::as_ref);
        if texts.clone().any(|text| text.contains('\0')) {
            return Err(Error::InvalidFormat {
                message: format!("the text of attribute {name:?} has a null character"),
            });
        }
        let length = texts.clone().map(str::len).max().unwrap_or(0).max(1);
        let encoding = if texts.clone().all(str::is_ascii) {
            StringEncoding::Ascii
        } else {
            StringEncoding::Utf8
        };
        let mut raw_data = vec![0; length * texts.len()];
        for (field, text) in raw_data.chunks_exact_mut(length).zip(texts) {
            field[..text.len()].copy_from_slice(text.as_bytes());
        }
        Ok(Self {
            name,
            datatype: Datatype::FixedString { length, encoding },
            shape,
            raw_data,
        })
    }
}

/// A dataset of numbers to write, made from Rust values.
///
/// # Examples
///
/// ```
/// use consus_core::Layout;
/// use consus_hdf5::file::writer::{ArraySpec, AttributeSpec, FileCreationProps};
/// use consus_hdf5::{Hdf5File, Hdf5FileBuilder};
/// use consus_io::MemCursor;
///
/// // A 2 x 3 matrix in column-major order, as MATLAB has it in memory.
/// let matrix = [11.0_f32, 21.0, 12.0, 22.0, 13.0, 23.0];
///
/// let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
/// builder.add_array(&ArraySpec {
///     layout: Layout::ColumnMajor,
///     attributes: &[AttributeSpec::text("unit", "Pa")?],
///     ..ArraySpec::new("m", &[2, 3], &matrix)
/// })?;
///
/// let file = Hdf5File::open(MemCursor::from_bytes(builder.finish()?))?;
/// let read = file.read_array::<f32>("m")?;
/// assert_eq!(read.values(), matrix);
/// assert_eq!(read.dims(Layout::ColumnMajor)?, [2, 3]);
/// // Another program that reads the dimensions as they are sees a 3 x 2 array.
/// assert_eq!(read.dims(Layout::RowMajor)?, [3, 2]);
/// # Ok::<(), consus_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct ArraySpec<'a, T> {
    /// Name of the dataset in its group.
    pub name: &'a str,
    /// Dimensions of the array. A scalar has none.
    pub dims: &'a [usize],
    /// Order of `values`. The dimensions of a column-major array are stored
    /// reversed, as MATLAB, Fortran, and Julia store them, and the values are
    /// written in their order either way.
    pub layout: Layout,
    /// The elements.
    pub values: &'a [T],
    /// Storage of the dataset. Chunk dimensions are in the order of the file, so
    /// they are reversed too for a column-major array.
    pub dcpl: DatasetCreationProps,
    /// Attributes of the dataset.
    pub attributes: &'a [AttributeSpec<'a>],
}

impl<'a, T: NumericElement> ArraySpec<'a, T> {
    /// A row-major array in contiguous storage, without attributes.
    #[must_use]
    pub fn new(name: &'a str, dims: &'a [usize], values: &'a [T]) -> Self {
        Self {
            name,
            dims,
            layout: Layout::RowMajor,
            values,
            dcpl: DatasetCreationProps::default(),
            attributes: &[],
        }
    }

    /// Pass the raw form of the dataset to `add`.
    fn write(&self, add: impl FnOnce(RawDataset<'_>) -> Result<u64>) -> Result<u64> {
        let count = self
            .dims
            .iter()
            .try_fold(1_usize, |count, &extent| count.checked_mul(extent));
        if count != Some(self.values.len()) {
            return Err(Error::ShapeError {
                message: format!(
                    "dataset {:?} of dimensions {:?} has {} values",
                    self.name,
                    self.dims,
                    self.values.len()
                ),
            });
        }
        if !matches!(
            self.dcpl.layout,
            DatasetLayout::Contiguous | DatasetLayout::Chunked
        ) {
            return Err(Error::UnsupportedFeature {
                feature: format!("write of a dataset with {:?} layout", self.dcpl.layout),
            });
        }
        let mut dims = Vec::from(self.dims);
        if self.layout == Layout::ColumnMajor {
            dims.reverse();
        }
        let attributes: Vec<_> = self.attributes.iter().map(AttributeSpec::parts).collect();
        add(RawDataset {
            datatype: &T::DATATYPE,
            shape: &Shape::fixed(&dims),
            raw_data: &encode_elements(self.values),
            attributes: &attributes,
        })
    }
}

/// The parts of a dataset that its bytes and header are made of.
struct RawDataset<'a> {
    datatype: &'a Datatype,
    shape: &'a Shape,
    raw_data: &'a [u8],
    attributes: &'a [(&'a str, &'a Datatype, &'a Shape, &'a [u8])],
}

impl Hdf5FileBuilder {
    /// Add a dataset of numbers to the root group, and return the address of its
    /// object header.
    ///
    /// # Errors
    ///
    /// - [`Error::ShapeError`] if the dimensions do not have as many elements as
    ///   there are values.
    /// - [`Error::UnsupportedFeature`] for a layout that is neither contiguous nor
    ///   chunked.
    /// - The errors of [`Self::add_dataset`].
    pub fn add_array<T: NumericElement>(&mut self, array: &ArraySpec<'_, T>) -> Result<u64> {
        array.write(|raw| {
            self.add_dataset_with_attributes(
                array.name,
                raw.datatype,
                raw.shape,
                raw.raw_data,
                &array.dcpl,
                raw.attributes,
            )
        })
    }

    /// Add attributes to the root group.
    ///
    /// # Errors
    ///
    /// Those of [`Self::add_root_attribute`].
    pub fn add_root_attributes(&mut self, attributes: &[AttributeSpec<'_>]) -> Result<()> {
        for attribute in attributes {
            let (name, datatype, shape, raw_data) = attribute.parts();
            self.add_root_attribute(name, datatype, shape, raw_data)?;
        }
        Ok(())
    }
}

impl SubGroupBuilder<'_> {
    /// Add a dataset of numbers to this group, as [`Hdf5FileBuilder::add_array`]
    /// does to the root group.
    ///
    /// # Errors
    ///
    /// Those of [`Hdf5FileBuilder::add_array`].
    pub fn add_array<T: NumericElement>(&mut self, array: &ArraySpec<'_, T>) -> Result<u64> {
        array.write(|raw| {
            self.add_dataset_with_attributes(
                array.name,
                raw.datatype,
                raw.shape,
                raw.raw_data,
                &array.dcpl,
                raw.attributes,
            )
        })
    }
}
