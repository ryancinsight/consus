use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::highlevel::attributes::Attributes;
use crate::highlevel::file::{UnifiedBackend, ZeroCopyBytes};
use crate::sync::{IoRange, selection_byte_len};
use consus_core::{
    ChunkShape, Compression, Datatype, Error, NumericElement, Result, Selection, Shape,
    decode_exact,
};

/// Unified format-agnostic dataset facade.
///
/// This type contains no format-specific logic. It stores only:
/// - an erased backend handle,
/// - the absolute dataset path,
/// - the selected parallelism policy inherited from the owning file/group.
///
/// All concrete storage behavior is delegated through [`UnifiedBackend`].
pub struct Dataset {
    backend: Arc<dyn UnifiedBackend>,
    path: String,
    parallelism: crate::sync::Parallelism,
}

/// Immutable dataset metadata snapshot.
///
/// This is a backend-neutral value object derived from the canonical
/// `consus-core` abstractions.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetMetadata {
    /// Absolute dataset path.
    pub path: String,
    /// Canonical element datatype.
    pub datatype: Datatype,
    /// Dataset shape.
    pub shape: Shape,
    /// Chunk shape when the dataset is chunked.
    pub chunk_shape: Option<ChunkShape>,
    /// Compression configuration.
    pub compression: Compression,
}

/// Result of a dataset read operation.
///
/// `ZeroCopy` preserves backend-provided borrowed-or-shared storage.
/// `Owned` contains materialized bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionRead {
    /// Backend-provided zero-copy bytes.
    ZeroCopy(ZeroCopyBytes),
    /// Materialized owned bytes.
    Owned(Vec<u8>),
}

impl SelectionRead {
    /// Returns the bytes as a slice.
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::ZeroCopy(bytes) => bytes.as_slice(),
            Self::Owned(bytes) => bytes.as_slice(),
        }
    }

    /// Converts the read result into owned bytes.
    pub fn into_owned(self) -> Vec<u8> {
        match self {
            Self::ZeroCopy(bytes) => bytes.into_owned(),
            Self::Owned(bytes) => bytes,
        }
    }

    /// Returns whether the result preserves zero-copy storage.
    pub fn is_zero_copy(&self) -> bool {
        matches!(self, Self::ZeroCopy(_))
    }

    /// Returns the byte length.
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns whether the result is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Declarative read plan for a dataset selection.
///
/// This type is format-neutral. It describes whether the facade can satisfy
/// the request through a zero-copy backend path or through explicit byte-range
/// reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadPlan {
    /// Backend can satisfy the request through its zero-copy path.
    ZeroCopy,
    /// Request can be decomposed into independent byte ranges.
    Parallel(Vec<IoRange>),
    /// Request requires a single materialized read.
    Materialized,
}

impl Dataset {
    /// Creates a new dataset facade from an erased backend and absolute path.
    pub(crate) fn new(
        backend: Arc<dyn UnifiedBackend>,
        path: String,
        parallelism: crate::sync::Parallelism,
    ) -> Self {
        Self {
            backend,
            path,
            parallelism,
        }
    }

    /// Returns the dataset leaf name.
    pub fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or("")
    }

    /// Returns the absolute dataset path.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Returns the backend format identifier.
    pub fn format(&self) -> &str {
        self.backend.format()
    }

    /// Returns the attributes of this dataset.
    pub fn attributes(&self) -> Attributes<'_> {
        Attributes::new(&*self.backend, &self.path)
    }

    /// Returns the configured parallelism policy.
    pub fn parallelism(&self) -> &crate::sync::Parallelism {
        &self.parallelism
    }

    /// Returns the canonical element datatype.
    pub fn datatype(&self) -> Result<Datatype> {
        self.backend.file_read().dataset_datatype(&self.path)
    }

    /// Returns the dataset shape.
    pub fn shape(&self) -> Result<Shape> {
        self.backend.file_read().dataset_shape(&self.path)
    }

    /// Returns the chunk shape, or `None` if the storage is not chunked.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFeature`] if the backend does not know.
    pub fn chunk_shape(&self) -> Result<Option<ChunkShape>> {
        self.backend.file_read().dataset_chunk_shape(&self.path)
    }

    /// Returns the compression configuration.
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFeature`] if the backend does not know, or if
    /// [`Compression`] does not have it.
    pub fn compression(&self) -> Result<Compression> {
        self.backend.file_read().dataset_compression(&self.path)
    }

    /// Returns the bytes of `selection`.
    ///
    /// # Errors
    ///
    /// [`Error::SelectionOutOfBounds`] if it is not valid for the shape, and
    /// [`Error::UnsupportedFeature`] for elements of variable length.
    fn byte_len(&self, selection: &Selection) -> Result<usize> {
        selection_byte_len(&self.datatype()?, &self.shape()?, selection)
    }

    /// Returns a metadata snapshot.
    pub fn metadata(&self) -> Result<DatasetMetadata> {
        Ok(DatasetMetadata {
            path: self.path.clone(),
            datatype: self.datatype()?,
            shape: self.shape()?,
            chunk_shape: self.chunk_shape()?,
            compression: self.compression()?,
        })
    }

    /// Reads raw bytes for `selection` into `buf`, and returns how many.
    ///
    /// The elements are in the order of the selection and as [`Self::datatype`] says.
    pub fn read_raw_into(&self, selection: &Selection, buf: &mut [u8]) -> Result<usize> {
        let required = self.byte_len(selection)?;
        if buf.len() < required {
            return Err(Error::BufferTooSmall {
                required,
                provided: buf.len(),
            });
        }

        self.backend
            .file_read()
            .read_dataset_raw(&self.path, selection, buf)
    }

    /// Reads raw bytes for `selection`.
    ///
    /// The elements are in the order of the selection and as [`Self::datatype`] says.
    /// [`Self::values`] has them as numbers.
    pub fn read(&self, selection: &Selection) -> Result<SelectionRead> {
        Ok(match self.backend.read_dataset(&self.path, selection)? {
            ZeroCopyBytes::Owned(bytes) => SelectionRead::Owned(bytes),
            borrowed @ ZeroCopyBytes::Borrowed(_) => SelectionRead::ZeroCopy(borrowed),
        })
    }

    /// Reads the entire dataset as raw bytes.
    pub fn read_all(&self) -> Result<SelectionRead> {
        self.read(&Selection::All)
    }

    /// Reads the numbers of `selection`, in its order.
    ///
    /// The dataset can store another type of number in either byte order.
    ///
    /// # Errors
    ///
    /// Those of [`Self::read`]. [`Error::DatatypeMismatch`] if the elements are not
    /// numbers, or if `T` does not have one of them exactly.
    pub fn values<T: NumericElement>(&self, selection: &Selection) -> Result<Vec<T>> {
        let datatype = self.datatype()?;
        let bytes = self.read(selection)?;
        let mut values = Vec::new();
        decode_exact(bytes.as_slice(), &datatype, &mut values)?;
        Ok(values)
    }

    /// Writes raw bytes to `selection`, with the elements in its order and as
    /// [`Self::datatype`] says.
    ///
    /// # Errors
    ///
    /// [`Error::ReadOnly`] if the file is open for reading.
    /// [`Error::BufferTooSmall`] if `data` has less than the bytes of the selection.
    /// [`Error::UnsupportedFeature`] if the backend cannot write this selection.
    pub fn write_raw(&self, selection: &Selection, data: &[u8]) -> Result<()> {
        let required = self.byte_len(selection)?;
        let data = data.get(..required).ok_or(Error::BufferTooSmall {
            required,
            provided: data.len(),
        })?;
        self.backend.write_dataset_raw(&self.path, selection, data)
    }

    /// Attempts a zero-copy read for `selection`.
    ///
    /// Returns `Ok(None)` when the backend cannot satisfy the request through
    /// its zero-copy path.
    pub fn read_zero_copy(&self, selection: &Selection) -> Result<Option<ZeroCopyBytes>> {
        match self.backend.read_dataset_zero_copy(&self.path, selection) {
            Ok(bytes) => {
                let required = self.byte_len(selection)?;
                let provided = bytes.as_slice().len();
                if provided != required {
                    return Err(Error::BufferTooSmall { required, provided });
                }
                Ok(Some(bytes))
            }
            Err(Error::UnsupportedFeature { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Builds a format-neutral read plan for `selection`.
    pub fn read_plan(&self, selection: &Selection) -> Result<ReadPlan> {
        let required = self.byte_len(selection)?;
        if self.read_zero_copy(selection)?.is_some() {
            return Ok(ReadPlan::ZeroCopy);
        }

        if self.parallelism.is_enabled() && required > 0 {
            let partitions = self.parallelism.partitions_for_len(required);
            if partitions > 1 {
                let ranges = crate::sync::partition_range(required, partitions)?;
                return Ok(ReadPlan::Parallel(ranges));
            }
        }

        Ok(ReadPlan::Materialized)
    }

    /// Reads the dataset selection, as [`Self::read`] does.
    ///
    /// A backend reads the parts of a selection in parallel where its format has them,
    /// as the chunks of HDF5 with the `parallel-io` feature of `consus-hdf5`.
    pub fn read_parallel(&self, selection: &Selection) -> Result<SelectionRead> {
        self.read(selection)
    }

    /// Returns `true` when the dataset exists and resolves as a dataset node.
    pub fn exists(&self) -> Result<bool> {
        self.backend.file_read().exists(&self.path)
    }
}
