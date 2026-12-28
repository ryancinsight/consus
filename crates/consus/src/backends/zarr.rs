//! Zarr hierarchies in a directory.

use super::{ChunkGuess, has_extension};
use crate::highlevel::{
    BackendFactory, DatasetCreateSpec, FileOptions, UnifiedBackend, ZeroCopyBytes,
};
use alloc::{
    string::{String, ToString},
    sync::Arc,
    vec::Vec,
};
use consus_core::{
    Attribute, AttributeValue, ByteOrder, ChunkShape, Compression, Datatype, Error, FileRead,
    FileWrite, HasAttributes, NodeType, Result, Selection, Shape, encode_elements,
};
use consus_zarr::{
    ArrayMetadata, FillValue, Hierarchy, ZarrVersion,
    metadata::{ChunkKeyEncoding, Codec},
    shard::extract_sharding_config,
    store::FsStore,
};
use std::{
    fs,
    path::Path,
    sync::{PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

/// Opens, changes and creates Zarr hierarchies, which are directories.
///
/// A directory is Zarr if it has `zarr.json`, `.zgroup` or `.zarray`. It is created for
/// the extension `zarr`. Each change is on the disk when its call returns, and `flush` has
/// nothing to do.
///
/// A hierarchy that is opened with [`FileOptions::write`] can be changed, but not get a new
/// dataset in Zarr v2. New hierarchies are v3. A new dataset has the chunk shape that
/// `zarr-python` would take, if none is given, and `Gzip` or `Deflate` is the codec `gzip`.
/// The elements are read in the byte order of this processor in v3, and of the dtype in v2;
/// a big-endian datatype of a new dataset is the order of the stored bytes.
///
/// [`FileOptions::truncate`] removes all that a directory has, if it is Zarr. Another
/// directory that is not empty is an error.
#[derive(Debug, Clone, Copy, Default)]
pub struct ZarrBackend;

const FORMAT: &str = "zarr";
/// The order of the elements that a v3 array is read and written with.
const NATIVE: ByteOrder = if cfg!(target_endian = "big") {
    ByteOrder::BigEndian
} else {
    ByteOrder::LittleEndian
};
const DOCUMENTS: [&str; 3] = ["zarr.json", ".zgroup", ".zarray"];

impl BackendFactory for ZarrBackend {
    fn name(&self) -> &str {
        FORMAT
    }

    fn can_open(&self, path: &str) -> bool {
        let path = Path::new(path);
        DOCUMENTS.iter().any(|name| path.join(name).is_file())
    }

    fn can_create(&self, path: &str) -> bool {
        has_extension(path, &["zarr"])
    }

    fn open(&self, path: &str, options: &FileOptions) -> Result<Arc<dyn UnifiedBackend>> {
        let zarr = Hierarchy::open(FsStore::open(path)?)?;
        Ok(shared(path, options.is_write(), zarr))
    }

    fn create(&self, path: &str, options: &FileOptions) -> Result<Arc<dyn UnifiedBackend>> {
        let store = FsStore::create(path)?;
        if fs::read_dir(path)?.next().is_some() {
            if !options.is_truncate() || !self.can_open(path) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    format!("{path} has files"),
                )
                .into());
            }
            clear(Path::new(path))?;
        }
        let zarr = Hierarchy::create(store, ZarrVersion::V3)?;
        Ok(shared(path, true, zarr))
    }
}

fn shared(path: &str, writable: bool, zarr: Hierarchy<FsStore>) -> Arc<dyn UnifiedBackend> {
    Arc::new(OpenZarr(Arc::new(State {
        path: path.into(),
        writable,
        zarr: RwLock::new(zarr),
    })))
}

/// Remove what the directory has. A symbolic link in it is removed, and not where it leads.
fn clear(directory: &Path) -> Result<()> {
    // Its documents come last. A directory of which only a part could be removed is still
    // Zarr, and can be replaced later.
    let (documents, others): (Vec<_>, Vec<_>) = fs::read_dir(directory)?
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .partition(|entry| DOCUMENTS.iter().any(|name| entry.file_name() == *name));
    for entry in others.into_iter().chain(documents) {
        if entry.file_type()?.is_dir() {
            fs::remove_dir_all(entry.path())?;
        } else {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

#[derive(Clone)]
struct OpenZarr(Arc<State>);

struct State {
    path: String,
    writable: bool,
    zarr: RwLock<Hierarchy<FsStore>>,
}

impl State {
    /// Nothing of a hierarchy is in memory, so a panic of another thread does not matter.
    fn zarr(&self) -> RwLockReadGuard<'_, Hierarchy<FsStore>> {
        self.zarr.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self) -> Result<RwLockWriteGuard<'_, Hierarchy<FsStore>>> {
        if !self.writable {
            return Err(Error::ReadOnly);
        }
        Ok(self.zarr.write().unwrap_or_else(PoisonError::into_inner))
    }

    fn array(&self, path: &str) -> Result<ArrayMetadata> {
        self.zarr().array(path)
    }

    fn root_attribute(&self, name: &str) -> Result<Attribute> {
        let attributes = self.zarr().attributes("/")?;
        attributes
            .into_iter()
            .find(|(found, _)| found == name)
            .ok_or_else(|| Error::NotFound { path: name.into() })?
            .1
    }
}

impl UnifiedBackend for OpenZarr {
    fn format(&self) -> &str {
        FORMAT
    }

    fn path(&self) -> &str {
        &self.0.path
    }

    fn file_read(&self) -> &dyn FileRead {
        &*self.0
    }

    fn file_write(&self) -> Option<&dyn FileWrite> {
        None
    }

    fn create_group(&self, path: &str) -> Result<()> {
        self.0.change()?.create_group(path)
    }

    fn create_dataset(&self, spec: &DatasetCreateSpec) -> Result<()> {
        // Before the metadata, whose errors a hierarchy for reading does not have.
        let mut zarr = self.0.change()?;
        zarr.create_array(&spec.path, &metadata(spec)?)
    }

    fn create_dataset_with_data(&self, spec: &DatasetCreateSpec, data: &[u8]) -> Result<()> {
        let mut zarr = self.0.change()?;
        zarr.create_array(&spec.path, &metadata(spec)?)?;
        let (width, order) = byte_order(&spec.datatype);
        if width > 1 && order != NATIVE {
            let mut data = data.to_vec();
            data.chunks_exact_mut(width).for_each(<[u8]>::reverse);
            return zarr.write(&spec.path, &Selection::All, &data);
        }
        zarr.write(&spec.path, &Selection::All, data)
    }

    fn read_dataset_zero_copy(&self, _path: &str, _selection: &Selection) -> Result<ZeroCopyBytes> {
        Err(Error::UnsupportedFeature {
            feature: "Zarr data without a copy".into(),
        })
    }

    fn for_each_attribute_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, Result<Attribute>) -> bool,
    ) -> Result<()> {
        // The visitor can change the file, so the lock is not held for it.
        let attributes = self.0.zarr().attributes(path)?;
        for (name, attribute) in attributes {
            if !visitor(&name, attribute) {
                break;
            }
        }
        Ok(())
    }

    fn set_attribute(&self, path: &str, name: &str, value: &AttributeValue) -> Result<()> {
        self.0.change()?.set_attribute(path, name, value)
    }

    fn read_dataset(&self, path: &str, selection: &Selection) -> Result<ZeroCopyBytes> {
        let data = self.0.zarr().read(path, selection)?;
        Ok(ZeroCopyBytes::Owned(data))
    }

    fn clone_boxed(&self) -> Arc<dyn UnifiedBackend> {
        Arc::new(self.clone())
    }

    fn flush(&self) -> Result<()> {
        self.0.change().map(drop)
    }

    fn write_dataset_raw(&self, path: &str, selection: &Selection, data: &[u8]) -> Result<()> {
        self.0.change()?.write(path, selection, data)
    }
}

/// The attributes of the root.
impl HasAttributes for State {
    fn num_attributes(&self) -> Result<usize> {
        Ok(self.zarr().attributes("/")?.len())
    }

    fn has_attribute(&self, name: &str) -> Result<bool> {
        let attributes = self.zarr().attributes("/")?;
        Ok(attributes.iter().any(|(found, _)| found == name))
    }

    fn attribute_datatype(&self, name: &str) -> Result<Datatype> {
        Ok(self.root_attribute(name)?.datatype)
    }

    fn read_attribute_raw(&self, name: &str, buf: &mut [u8]) -> Result<usize> {
        let Attribute {
            datatype, value, ..
        } = self.root_attribute(name)?;
        let value = match value {
            // A boolean is a number of 8 bits, as `datatype` says.
            AttributeValue::Uint(value) if datatype == Datatype::Boolean => vec![value as u8],
            AttributeValue::UintArray(values) if datatype == Datatype::Boolean => {
                values.into_iter().map(|value| value as u8).collect()
            }
            AttributeValue::Int(value) => encode_elements(&[value]).into_owned(),
            AttributeValue::Uint(value) => encode_elements(&[value]).into_owned(),
            AttributeValue::Float(value) => encode_elements(&[value]).into_owned(),
            AttributeValue::IntArray(values) => encode_elements(&values).into_owned(),
            AttributeValue::UintArray(values) => encode_elements(&values).into_owned(),
            AttributeValue::FloatArray(values) => encode_elements(&values).into_owned(),
            AttributeValue::String(text) => text.into_bytes(),
            AttributeValue::Bytes(bytes) => bytes,
            AttributeValue::StringArray(_) => {
                return Err(Error::UnsupportedFeature {
                    feature: "the bytes of an array of strings".into(),
                });
            }
        };
        let provided = buf.len();
        buf.get_mut(..value.len())
            .ok_or(Error::BufferTooSmall {
                required: value.len(),
                provided,
            })?
            .copy_from_slice(&value);
        Ok(value.len())
    }

    fn for_each_attribute(&self, visitor: &mut dyn FnMut(&str) -> bool) -> Result<()> {
        let attributes = self.zarr().attributes("/")?;
        for (name, _) in attributes {
            if !visitor(&name) {
                break;
            }
        }
        Ok(())
    }
}

impl FileRead for State {
    fn format(&self) -> &str {
        FORMAT
    }

    fn exists(&self, path: &str) -> Result<bool> {
        Ok(self.zarr().node_type(path)?.is_some())
    }

    fn node_type_at(&self, path: &str) -> Result<NodeType> {
        self.zarr()
            .node_type(path)?
            .ok_or_else(|| Error::NotFound { path: path.into() })
    }

    fn num_children_at(&self, path: &str) -> Result<usize> {
        Ok(self.zarr().children(path)?.len())
    }

    /// Visits the children that can be read, and then has the error of the first one that
    /// cannot.
    fn for_each_child_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, NodeType) -> bool,
    ) -> Result<()> {
        let children = self.zarr().children(path)?;
        let mut unreadable = Ok(());
        for (name, kind) in children {
            match kind {
                Ok(kind) => {
                    if !visitor(&name, kind) {
                        return Ok(());
                    }
                }
                Err(error) if unreadable.is_ok() => unreadable = Err(error),
                Err(_) => {}
            }
        }
        unreadable
    }

    fn dataset_datatype(&self, path: &str) -> Result<Datatype> {
        let meta = self.array(path)?;
        meta.datatype().ok_or_else(|| Error::UnsupportedFeature {
            feature: format!("the Zarr data type {:?}", meta.dtype),
        })
    }

    fn dataset_shape(&self, path: &str) -> Result<Shape> {
        Ok(Shape::fixed(&self.array(path)?.shape))
    }

    /// In an array with shards, this is the shape of the chunks in them, which are what is
    /// read at once.
    fn dataset_chunk_shape(&self, path: &str) -> Result<Option<ChunkShape>> {
        let meta = self.array(path)?;
        let chunks = match extract_sharding_config(&meta.codecs) {
            Some(shards) => shards.inner_chunk_shape,
            None => meta.chunks,
        };
        ChunkShape::new(&chunks)
            .map(Some)
            .ok_or_else(|| Error::InvalidFormat {
                message: format!("the chunks of {path} have no elements"),
            })
    }

    fn dataset_compression(&self, path: &str) -> Result<Compression> {
        let codecs = self.array(path)?.codecs;
        match extract_sharding_config(&codecs) {
            Some(shards) => compression(&shards.inner_codecs),
            None => compression(&codecs),
        }
    }

    fn read_dataset_raw(&self, path: &str, selection: &Selection, buf: &mut [u8]) -> Result<usize> {
        let data = self.zarr().read(path, selection)?;
        let provided = buf.len();
        buf.get_mut(..data.len())
            .ok_or(Error::BufferTooSmall {
                required: data.len(),
                provided,
            })?
            .copy_from_slice(&data);
        Ok(data.len())
    }
}

/// What compresses the chunks. Checksums and filters are no compression.
fn compression(codecs: &[Codec]) -> Result<Compression> {
    let level = |codec: &Codec| codec.config_value("level")?.parse::<i32>().ok();
    // -1 is the default of zlib, which is 6.
    let deflate = |codec| level(codec).map_or(6, |level| u32::try_from(level).unwrap_or(6));
    let mut compression = Compression::None;
    for codec in codecs {
        let found = match codec.name.as_str() {
            "bytes" | "transpose" | "shuffle" | "crc32c" | "crc32" => continue,
            "gzip" => Compression::Gzip {
                level: deflate(codec),
            },
            "zlib" | "deflate" => Compression::Deflate {
                level: deflate(codec),
            },
            "zstd" => Compression::Zstd {
                level: level(codec).unwrap_or(0),
            },
            "lz4" => Compression::Lz4,
            other => {
                return Err(Error::UnsupportedFeature {
                    feature: format!("compression with the Zarr codec {other:?}"),
                });
            }
        };
        if compression != Compression::None {
            return Err(Error::UnsupportedFeature {
                feature: "a dataset that is compressed twice".into(),
            });
        }
        compression = found;
    }
    Ok(compression)
}

/// The size of the numbers in an element, and their byte order.
fn byte_order(datatype: &Datatype) -> (usize, ByteOrder) {
    match *datatype {
        Datatype::Integer {
            bits, byte_order, ..
        }
        | Datatype::Float { bits, byte_order }
        | Datatype::Complex {
            component_bits: bits,
            byte_order,
        } => (bits.get() / 8, byte_order),
        _ => (1, NATIVE),
    }
}

/// The metadata of a new array.
fn metadata(spec: &DatasetCreateSpec) -> Result<ArrayMetadata> {
    let unsupported = |feature: String| Err(Error::UnsupportedFeature { feature });
    let dtype = match spec.datatype {
        Datatype::Boolean => "bool".to_string(),
        Datatype::Integer { bits, signed, .. } if matches!(bits.get(), 8 | 16 | 32 | 64) => {
            format!("{}int{bits}", if signed { "" } else { "u" })
        }
        Datatype::Float { bits, .. } if matches!(bits.get(), 16 | 32 | 64) => {
            format!("float{bits}")
        }
        Datatype::Complex { component_bits, .. } if matches!(component_bits.get(), 32 | 64) => {
            format!("complex{}", 2 * component_bits.get())
        }
        ref other => return unsupported(format!("a Zarr array of {other:?}")),
    };
    if spec.shape.has_unlimited() {
        return unsupported("an unlimited dimension in Zarr".into());
    }
    let element_size = spec.datatype.element_size().unwrap_or(1);
    let shape = spec.shape.current_dims().to_vec();
    let chunks = match &spec.chunk_shape {
        Some(chunks) => chunks.clone(),
        None => ChunkGuess::ZARR.shape(&spec.shape, element_size),
    };

    let codec = |name: &str, configuration: &[(&str, &str)]| Codec {
        name: name.into(),
        configuration: configuration
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect(),
    };
    let (width, order) = byte_order(&spec.datatype);
    let bytes = match order {
        // One byte has no order.
        _ if width <= 1 => codec("bytes", &[]),
        ByteOrder::LittleEndian => codec("bytes", &[("endian", "little")]),
        ByteOrder::BigEndian => codec("bytes", &[("endian", "big")]),
    };
    let compressor = match spec.compression {
        Compression::None => None,
        // `level` is checked here, since the codec has its error when there is an array.
        Compression::Gzip { level } | Compression::Deflate { level } if level <= 9 => {
            Some(codec("gzip", &[("level", &level.to_string())]))
        }
        Compression::Zstd { level } => Some(codec(
            "zstd",
            &[("level", &level.to_string()), ("checksum", "false")],
        )),
        ref other => return unsupported(format!("a Zarr array with the compression {other:?}")),
    };
    Ok(ArrayMetadata {
        version: ZarrVersion::V3,
        shape,
        chunks,
        dtype,
        fill_value: FillValue::Default,
        order: 'C',
        codecs: [bytes].into_iter().chain(compressor).collect(),
        chunk_key_encoding: ChunkKeyEncoding::default(),
        dimension_names: None,
    })
}
