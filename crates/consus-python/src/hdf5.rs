//! HDF5 Python bindings: `Hdf5File`, `FileBuilder`, `DatasetInfo`.
//!
//! Uses `MemCursor` for in-memory round-trips so no filesystem access is required.

use core::num::NonZeroUsize;

use consus_core::{ByteOrder, Compression, Datatype, ParseBudget, Shape};
use consus_hdf5::attribute::Hdf5Attribute;
use consus_hdf5::dataset::StorageLayout;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps, Hdf5FileBuilder};
use consus_hdf5::file::Hdf5File;
use consus_hdf5::heap::resolve_vl_references;
use consus_hdf5::property_list::DatasetLayout;
use consus_io::MemCursor;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::sync::Mutex;

use crate::error::from_consus;
use crate::locking;

// ---------------------------------------------------------------------------
// DatasetInfo — read-only view of dataset metadata
// ---------------------------------------------------------------------------

/// Metadata for a single HDF5 dataset.
#[pyclass(frozen)]
pub struct PyDatasetInfo {
    #[pyo3(get)]
    pub address: u64,
    #[pyo3(get)]
    pub dtype: String,
    /// ``None`` for a dataset with a null dataspace, as in h5py.
    #[pyo3(get)]
    pub shape: Option<Vec<usize>>,
    #[pyo3(get)]
    pub layout: String,
    #[pyo3(get)]
    pub chunk_shape: Option<Vec<usize>>,
    #[pyo3(get)]
    pub filters: Vec<u16>,
}

fn dtype_str(dt: &Datatype) -> String {
    match dt {
        Datatype::Boolean => "bool".into(),
        Datatype::Integer {
            bits,
            byte_order,
            signed,
        } => {
            let order = if *byte_order == ByteOrder::LittleEndian {
                "<"
            } else {
                ">"
            };
            let sign = if *signed { "i" } else { "u" };
            format!("{order}{sign}{}", bits.get() / 8)
        }
        Datatype::Float { bits, byte_order } => {
            let order = if *byte_order == ByteOrder::LittleEndian {
                "<"
            } else {
                ">"
            };
            format!("{order}f{}", bits.get() / 8)
        }
        Datatype::FixedString { length, .. } => format!("S{length}"),
        Datatype::VariableString { .. } => "object".into(),
        _ => "opaque".into(),
    }
}

fn layout_str(l: StorageLayout) -> &'static str {
    match l {
        StorageLayout::Contiguous => "contiguous",
        StorageLayout::Chunked => "chunked",
        StorageLayout::Compact => "compact",
        StorageLayout::Virtual => "virtual",
    }
}

// ---------------------------------------------------------------------------
// Hdf5File — in-memory HDF5 reader
// ---------------------------------------------------------------------------

/// In-memory HDF5 file reader.
///
/// Instantiate via :meth:`Hdf5File.open_path` with the raw file bytes.
#[pyclass(frozen)]
pub struct PyHdf5File {
    data: Vec<u8>,
    budget: ParseBudget,
}

#[pymethods]
impl PyHdf5File {
    /// Construct from raw HDF5 bytes.
    ///
    /// ``max_alloc_bytes`` is the most bytes that one attribute or another part
    /// of the metadata may have, 64 MiB by default. A listing of links or
    /// attributes may take four times as many. Raise it for files that you trust
    /// if one of these is a ``ResourceLimit``, or if an attribute is ``None``.
    #[staticmethod]
    #[pyo3(signature = (data, max_alloc_bytes=None))]
    fn open_path(data: &[u8], max_alloc_bytes: Option<usize>) -> PyResult<Self> {
        let mut budget = ParseBudget::DEFAULT;
        if let Some(bytes) = max_alloc_bytes {
            budget.max_alloc_bytes = bytes;
        }
        Ok(Self {
            data: data.to_vec(),
            budget,
        })
    }

    /// List direct children of the root group. Returns a list of names.
    fn list_root_group(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| {
            let children = self.open_file()?.list_root_group().map_err(from_consus)?;
            Ok(children.into_iter().map(|(name, _, _)| name).collect())
        })
    }

    /// List children of the group at `path`. Returns a list of names.
    fn list_group_at(&self, py: Python<'_>, path: &str) -> PyResult<Vec<String>> {
        py.detach(|| {
            let file = self.open_file()?;
            let address = file.open_path(path).map_err(from_consus)?;
            let children = file.list_group_at(address).map_err(from_consus)?;
            Ok(children.into_iter().map(|(name, _, _)| name).collect())
        })
    }

    /// Return dataset metadata for the object at `path`.
    fn dataset_at(&self, py: Python<'_>, path: &str) -> PyResult<PyDatasetInfo> {
        py.detach(|| {
            let file = self.open_file()?;
            let address = file.open_path(path).map_err(from_consus)?;
            let ds = file.dataset_at(address).map_err(from_consus)?;
            let shape = (!ds.shape.is_null()).then(|| ds.shape.current_dims().to_vec());
            let chunk_shape = ds.chunk_shape.as_ref().map(|cs| cs.dims().to_vec());
            Ok(PyDatasetInfo {
                address,
                dtype: dtype_str(&ds.datatype),
                shape,
                layout: layout_str(ds.layout).into(),
                chunk_shape,
                filters: ds.filters,
            })
        })
    }

    /// Read the raw byte payload of the dataset at `path`.
    fn read_dataset(&self, path: &str, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let bytes = py.detach(|| {
            let file = self.open_file()?;
            let address = file.open_path(path).map_err(from_consus)?;
            let ds = file.dataset_at(address).map_err(from_consus)?;
            match ds.layout {
                StorageLayout::Chunked => file
                    .read_chunked_dataset_all_bytes(address)
                    .map_err(from_consus),
                StorageLayout::Contiguous | StorageLayout::Compact => {
                    let elem_size = ds.datatype.element_size().ok_or_else(|| {
                        PyRuntimeError::new_err(
                            "variable-length datasets are not supported by read_dataset",
                        )
                    })?;
                    let total = ds.shape.num_elements() * elem_size;
                    let data_address = ds.data_address.ok_or_else(|| {
                        PyRuntimeError::new_err("contiguous dataset has no data address")
                    })?;
                    if data_address == consus_hdf5::constants::UNDEFINED_ADDRESS {
                        // Never written, so without storage: the fill value.
                        return file.read_dataset_raw(&ds, None).map_err(from_consus);
                    }
                    let mut buf = vec![0u8; total];
                    file.read_contiguous_dataset_bytes(data_address, 0, &mut buf)
                        .map_err(from_consus)?;
                    Ok(buf)
                }
                StorageLayout::Virtual => Err(PyRuntimeError::new_err(
                    "virtual datasets are not supported",
                )),
            }
        })?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    /// Return attributes of the object at `path` as a ``dict[str, bytes | None]``.
    ///
    /// The value has the bytes of the elements in the file. A variable-length
    /// string is its text instead, and an array of them has a null byte, which no
    /// such string contains, between two strings. These are the bytes in the file
    /// too, usually UTF-8. They are not decoded, so text in another encoding,
    /// such as Latin-1, is for the caller to decode.
    ///
    /// ``None`` stands for a value that was not read: it has more bytes than the
    /// ``max_alloc_bytes`` of the file allows, or the file does not have one of
    /// its strings.
    fn attributes_at(&self, path: &str, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let attrs = py.detach(|| {
            let file = self.open_file()?;
            let address = file.open_path(path).map_err(from_consus)?;
            file.attributes_at(address)
                .map_err(from_consus)?
                .into_iter()
                .map(|attr| {
                    Ok((
                        attribute_bytes(&file, &attr).map_err(from_consus)?,
                        attr.name,
                    ))
                })
                .collect::<PyResult<Vec<_>>>()
        })?;
        let dict = PyDict::new(py);
        for (value, name) in attrs {
            dict.set_item(name, value.map(|value| PyBytes::new(py, &value)))?;
        }
        Ok(dict.unbind())
    }
}

/// The value of an attribute for `attributes_at`.
fn attribute_bytes(
    file: &Hdf5File<MemCursor>,
    attr: &Hdf5Attribute,
) -> consus_core::Result<Option<Vec<u8>>> {
    if attr.omitted.is_some() {
        return Ok(None);
    }
    if !matches!(attr.datatype, Datatype::VariableString { .. }) {
        return Ok(Some(attr.raw_data.clone()));
    }
    let Some(strings) = &attr.strings else {
        return Ok(None);
    };
    if !strings.iter().any(|text| text.contains('\u{FFFD}')) {
        return Ok(Some(strings.join("\0").into_bytes()));
    }
    // Some bytes were not UTF-8 and were replaced, so get them from the file.
    let values = resolve_vl_references(file.addressed_source(), &attr.raw_data, file.context())?;
    let texts: Vec<&[u8]> = values
        .iter()
        .map(|value| value.split(|&byte| byte == 0).next().unwrap_or_default())
        .collect();
    Ok(Some(texts.join(&0)))
}

impl PyHdf5File {
    /// Parse the stored bytes into a reader over a private copy of them.
    fn open_file(&self) -> PyResult<Hdf5File<MemCursor>> {
        Hdf5File::open_with_budget(MemCursor::from_bytes(self.data.clone()), self.budget)
            .map_err(from_consus)
    }
}

// ---------------------------------------------------------------------------
// FileBuilder — HDF5 file writer
// ---------------------------------------------------------------------------

fn parse_dtype(dtype: &str) -> PyResult<Datatype> {
    let s = dtype.trim();
    let (order, rest) = if let Some(rest) = s.strip_prefix('<') {
        (ByteOrder::LittleEndian, rest)
    } else if let Some(rest) = s.strip_prefix('>') {
        (ByteOrder::BigEndian, rest)
    } else {
        (ByteOrder::LittleEndian, s)
    };
    match rest {
        "f2" => Ok(Datatype::Float {
            bits: NonZeroUsize::new(16).expect("nonzero literal"),
            byte_order: order,
        }),
        "f4" => Ok(Datatype::Float {
            bits: NonZeroUsize::new(32).expect("nonzero literal"),
            byte_order: order,
        }),
        "f8" => Ok(Datatype::Float {
            bits: NonZeroUsize::new(64).expect("nonzero literal"),
            byte_order: order,
        }),
        "i1" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(8).expect("nonzero literal"),
            byte_order: order,
            signed: true,
        }),
        "i2" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(16).expect("nonzero literal"),
            byte_order: order,
            signed: true,
        }),
        "i4" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(32).expect("nonzero literal"),
            byte_order: order,
            signed: true,
        }),
        "i8" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(64).expect("nonzero literal"),
            byte_order: order,
            signed: true,
        }),
        "u1" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(8).expect("nonzero literal"),
            byte_order: order,
            signed: false,
        }),
        "u2" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(16).expect("nonzero literal"),
            byte_order: order,
            signed: false,
        }),
        "u4" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(32).expect("nonzero literal"),
            byte_order: order,
            signed: false,
        }),
        "u8" => Ok(Datatype::Integer {
            bits: NonZeroUsize::new(64).expect("nonzero literal"),
            byte_order: order,
            signed: false,
        }),
        "bool" | "bool_" => Ok(Datatype::Boolean),
        _ => Err(PyValueError::new_err(format!("unsupported dtype: {dtype}"))),
    }
}

fn parse_compression(compression: &str) -> PyResult<Compression> {
    match compression {
        "none" | "None" => Ok(Compression::None),
        "gzip" | "deflate" => Ok(Compression::Gzip { level: 6 }),
        "lzf" | "lz4" => Ok(Compression::Lz4),
        _ => Err(PyValueError::new_err(format!(
            "unsupported compression: {compression}"
        ))),
    }
}

/// HDF5 file writer.
///
/// Build datasets and call :meth:`FileBuilder.finish` to obtain the HDF5 bytes.
///
/// One builder may be shared between threads: calls are serialized, and
/// :meth:`FileBuilder.finish` consumes the builder for every caller.
#[pyclass(frozen)]
pub struct PyFileBuilder {
    builder: Mutex<Option<Hdf5FileBuilder>>,
}

#[pymethods]
impl PyFileBuilder {
    #[new]
    fn new() -> Self {
        Self {
            builder: Mutex::new(Some(Hdf5FileBuilder::new(FileCreationProps::default()))),
        }
    }

    /// Add a dataset to the root group.
    ///
    /// Parameters
    /// ----------
    /// name : str
    ///     Dataset name within the root group.
    /// dtype : str
    ///     Dtype string e.g. ``"<f4"``, ``"<i4"``, ``">u2"``, ``"bool"``.
    /// shape : list[int]
    ///     Dataset shape as a list of dimension sizes.
    /// data : bytes
    ///     Raw dataset payload bytes (must match dtype × product(shape)).
    /// layout : str, optional
    ///     Storage layout: ``"contiguous"`` (default) or ``"chunked"``.
    /// chunk_dims : list[int] | None, optional
    ///     Chunk dimensions (required when ``layout="chunked"``).
    /// compression : str, optional
    ///     Compression codec: ``"none"`` (default), ``"gzip"``, ``"lzf"``.
    /// layout_version : int | None, optional
    ///     Layout message version (3 or 4). ``None`` selects version 3.
    #[pyo3(signature = (name, dtype, shape, data, layout="contiguous", chunk_dims=None, compression="none", layout_version=None))]
    fn add_dataset(
        &self,
        py: Python<'_>,
        name: &str,
        dtype: &str,
        shape: Vec<u64>,
        data: &[u8],
        layout: &str,
        chunk_dims: Option<Vec<u64>>,
        compression: &str,
        layout_version: Option<u8>,
    ) -> PyResult<()> {
        let dt = parse_dtype(dtype)?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let sh = Shape::fixed(&dims);
        let comp = parse_compression(compression)?;
        let dl = match layout {
            "contiguous" => DatasetLayout::Contiguous,
            "chunked" => DatasetLayout::Chunked,
            "compact" => DatasetLayout::Compact,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unsupported layout: {layout}"
                )))
            }
        };
        let chunk_dims_usize = chunk_dims.map(|v| v.into_iter().map(|d| d as usize).collect());
        let dcpl = DatasetCreationProps {
            layout: dl,
            chunk_dims: chunk_dims_usize,
            compression: comp,
            layout_version,
            ..Default::default()
        };
        let mut guard = locking::lock(&self.builder, py, "FileBuilder")?;
        let builder = guard
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("FileBuilder already consumed by finish()"))?;
        py.detach(|| builder.add_dataset(name, &dt, &sh, data, &dcpl))
            .map_err(from_consus)?;
        Ok(())
    }

    /// Finalize the HDF5 file and return the raw bytes.
    fn finish(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let builder = locking::lock(&self.builder, py, "FileBuilder")?
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("FileBuilder already consumed by finish()"))?;
        let bytes = py.detach(|| builder.finish()).map_err(from_consus)?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }
}
