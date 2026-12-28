//! HDF5 files.

use super::{create_file, has_extension};
use crate::highlevel::{
    BackendFactory, DatasetCreateSpec, FileOptions, UnifiedBackend, ZeroCopyBytes,
};
use alloc::{string::String, sync::Arc, vec::Vec};
use consus_core::{
    Attribute, AttributeValue, ChunkShape, Compression, Datatype, Error, FileRead, FileWrite,
    HasAttributes, NodeType, NumericElement, Result, Selection, Shape, encode_elements,
};
use consus_hdf5::{
    Hdf5File,
    attribute::Hdf5Attribute,
    constants::HDF5_MAGIC,
    dataset::Hdf5Dataset,
    file::writer::{DatasetCreationProps, FileCreationProps, Hdf5TreeWriter, encode_fixed_strings},
    property_list::DatasetLayout,
};
use consus_io::{Length, ReadAt};
use std::{
    fs::File,
    sync::{Mutex, MutexGuard, PoisonError},
};

/// Opens and creates HDF5 files.
///
/// A file is open for reading, or it is new and takes groups and datasets until its
/// last handle is dropped. An existing file cannot be changed. Its content decides
/// whether a file is HDF5, and the extension `h5`, `hdf5`, `hdf` or `he5` whether to
/// create one.
///
/// A new dataset is contiguous, unless it has a chunk shape, compression or an unlimited
/// dimension. The last two need chunks, whose shape is that which h5py would take. The
/// whole of a dataset is written at once, and in place of what was written before.
///
/// A number in an attribute has 64 bits, and a string has a fixed length, which h5py
/// reads as `numpy.bytes_`. An attribute has at most 65,535 bytes with its name. The
/// attributes of a dataset that change after a flush are written with a new object
/// header, whose old space stays unused.
///
/// HDF5 has no type for `bool`. It is stored, and read, as an unsigned integer of 8 bits.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hdf5Backend;

const FORMAT: &str = "hdf5";

impl BackendFactory for Hdf5Backend {
    fn name(&self) -> &str {
        FORMAT
    }

    fn can_open(&self, path: &str) -> bool {
        File::open(path).is_ok_and(|file| has_signature(&file))
    }

    fn can_create(&self, path: &str) -> bool {
        has_extension(path, &["h5", "hdf5", "hdf", "he5"])
    }

    fn open(&self, path: &str, options: &FileOptions) -> Result<Arc<dyn UnifiedBackend>> {
        if options.is_write() {
            return Err(Error::UnsupportedFeature {
                feature: "change of an existing HDF5 file".into(),
            });
        }
        let file = Hdf5File::open(File::open(path)?)?;
        Ok(Arc::new(Reader(Arc::new((path.into(), file)))))
    }

    fn create(&self, path: &str, options: &FileOptions) -> Result<Arc<dyn UnifiedBackend>> {
        let file = create_file(path, options)?;
        let source = file.try_clone()?;
        let tree = Hdf5TreeWriter::create(FileCreationProps::default(), file)?;
        Ok(Arc::new(Writer(Arc::new(NewFile {
            path: path.into(),
            source: Hdf5File::open(source)?,
            tree: Mutex::new(tree),
        }))))
    }
}

/// Whether the file has the signature at 0, 512 or a power of two after that.
fn has_signature(file: &File) -> bool {
    let length = file.len().unwrap_or(0);
    let mut position = 0;
    while position < length {
        let mut signature = [0; HDF5_MAGIC.len()];
        if file.read_at(position, &mut signature).is_err() {
            break;
        }
        if signature == HDF5_MAGIC {
            return true;
        }
        position = if position == 0 { 512 } else { position * 2 };
    }
    false
}

fn no_zero_copy() -> Error {
    Error::UnsupportedFeature {
        feature: "HDF5 data without a copy".into(),
    }
}

/// An existing file.
#[derive(Clone)]
struct Reader(Arc<(String, Hdf5File<File>)>);

impl UnifiedBackend for Reader {
    fn format(&self) -> &str {
        FORMAT
    }

    fn path(&self) -> &str {
        &self.0.0
    }

    fn file_read(&self) -> &dyn FileRead {
        &self.0.1
    }

    fn file_write(&self) -> Option<&dyn FileWrite> {
        None
    }

    fn create_group(&self, _path: &str) -> Result<()> {
        Err(Error::ReadOnly)
    }

    fn create_dataset(&self, _spec: &DatasetCreateSpec) -> Result<()> {
        Err(Error::ReadOnly)
    }

    fn read_dataset_zero_copy(&self, _path: &str, _selection: &Selection) -> Result<ZeroCopyBytes> {
        Err(no_zero_copy())
    }

    fn for_each_attribute_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, Result<Attribute>) -> bool,
    ) -> Result<()> {
        let file = &self.0.1;
        visit(file.attributes_at(file.open_path(path)?)?, visitor);
        Ok(())
    }

    fn read_dataset(&self, path: &str, selection: &Selection) -> Result<ZeroCopyBytes> {
        let file = &self.0.1;
        let dataset = file.dataset_at(file.open_path(path)?)?;
        file.read_selection(&dataset, selection)
            .map(ZeroCopyBytes::Owned)
    }

    fn clone_boxed(&self) -> Arc<dyn UnifiedBackend> {
        Arc::new(self.clone())
    }
}

fn visit(attributes: Vec<Hdf5Attribute>, visitor: &mut dyn FnMut(&str, Result<Attribute>) -> bool) {
    for attribute in attributes {
        let value = attribute.decode_value();
        let Hdf5Attribute { name, datatype, .. } = attribute;
        let attribute = value.map(|value| Attribute {
            name: name.clone(),
            datatype,
            value,
        });
        if !visitor(&name, attribute) {
            break;
        }
    }
}

/// The datatype, dimensions and bytes of a value.
fn encode(value: &AttributeValue) -> Result<(Datatype, Shape, Vec<u8>)> {
    fn numbers<T: NumericElement>(values: &[T], shape: Shape) -> (Datatype, Shape, Vec<u8>) {
        (T::DATATYPE, shape, encode_elements(values).into_owned())
    }
    fn array<T: NumericElement>(values: &[T]) -> (Datatype, Shape, Vec<u8>) {
        numbers(values, Shape::fixed(&[values.len()]))
    }

    Ok(match value {
        AttributeValue::Int(value) => numbers(&[*value], Shape::scalar()),
        AttributeValue::Uint(value) => numbers(&[*value], Shape::scalar()),
        AttributeValue::Float(value) => numbers(&[*value], Shape::scalar()),
        AttributeValue::IntArray(values) => array(values),
        AttributeValue::UintArray(values) => array(values),
        AttributeValue::FloatArray(values) => array(values),
        AttributeValue::String(text) => {
            let (datatype, data) = encode_fixed_strings(&[text])?;
            (datatype, Shape::scalar(), data)
        }
        AttributeValue::StringArray(texts) => {
            let (datatype, data) = encode_fixed_strings(texts)?;
            (datatype, Shape::fixed(&[texts.len()]), data)
        }
        AttributeValue::Bytes(bytes) => {
            let datatype = Datatype::Opaque {
                size: bytes.len(),
                tag: None,
            };
            (datatype, Shape::scalar(), bytes.clone())
        }
    })
}

/// A file that this process creates.
#[derive(Clone)]
struct Writer(Arc<NewFile>);

struct NewFile {
    path: String,
    /// Reads the datasets, by the addresses that `tree` has.
    source: Hdf5File<File>,
    tree: Mutex<Hdf5TreeWriter<File>>,
}

impl Drop for NewFile {
    fn drop(&mut self) {
        // `File::flush` is the way to see the error.
        let _ = self.tree().commit();
    }
}

impl NewFile {
    /// A panic of another thread leaves the tree as it was before its change.
    fn tree(&self) -> MutexGuard<'_, Hdf5TreeWriter<File>> {
        self.tree.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn dataset(&self, path: &str) -> Result<Hdf5Dataset> {
        let address = {
            let tree = self.tree();
            tree.dataset_address(path)
                .ok_or_else(|| match tree.node_type(path) {
                    None => Error::NotFound { path: path.into() },
                    Some(_) => Error::InvalidFormat {
                        message: format!("{path} is not a dataset"),
                    },
                })?
        };
        self.source.dataset_at(address)
    }

    fn create(&self, spec: &DatasetCreateSpec, data: Option<&[u8]>) -> Result<()> {
        let props = creation_props(spec)?;
        self.tree()
            .add_dataset(&spec.path, &spec.datatype, &spec.shape, data, &props)
            .map(drop)
    }
}

impl UnifiedBackend for Writer {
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
        self.0.tree().create_group(path)
    }

    fn create_dataset(&self, spec: &DatasetCreateSpec) -> Result<()> {
        self.0.create(spec, None)
    }

    fn create_dataset_with_data(&self, spec: &DatasetCreateSpec, data: &[u8]) -> Result<()> {
        // A dataset without elements has no storage.
        self.0.create(spec, (!data.is_empty()).then_some(data))
    }

    fn read_dataset_zero_copy(&self, _path: &str, _selection: &Selection) -> Result<ZeroCopyBytes> {
        Err(no_zero_copy())
    }

    fn for_each_attribute_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, Result<Attribute>) -> bool,
    ) -> Result<()> {
        // The visitor can use the file, so the lock is not held for it.
        let attributes = self.0.tree().attributes(path)?;
        visit(attributes, visitor);
        Ok(())
    }

    fn set_attribute(&self, path: &str, name: &str, value: &AttributeValue) -> Result<()> {
        let (datatype, shape, data) = encode(value)?;
        let mut tree = self.0.tree();
        tree.set_attribute(path, name, &datatype, &shape, &data)
    }

    fn read_dataset(&self, path: &str, selection: &Selection) -> Result<ZeroCopyBytes> {
        let dataset = self.0.dataset(path)?;
        self.0
            .source
            .read_selection(&dataset, selection)
            .map(ZeroCopyBytes::Owned)
    }

    fn clone_boxed(&self) -> Arc<dyn UnifiedBackend> {
        Arc::new(self.clone())
    }

    fn flush(&self) -> Result<()> {
        self.0.tree().commit()
    }

    fn write_dataset_raw(&self, path: &str, selection: &Selection, data: &[u8]) -> Result<()> {
        let dataset = self.0.dataset(path)?;
        match selection {
            Selection::None => return Ok(()),
            Selection::All => {}
            _ => {
                return Err(Error::UnsupportedFeature {
                    feature: "write to a part of an HDF5 dataset".into(),
                });
            }
        }
        if data.is_empty() {
            return Ok(());
        }
        let spec = DatasetCreateSpec {
            path: path.into(),
            chunk_shape: dataset.chunk_shape.map(|chunk| chunk.dims().to_vec()),
            compression: self
                .0
                .source
                .compression_at(dataset.object_header_address)?,
            datatype: dataset.datatype,
            shape: dataset.shape,
        };
        let props = creation_props(&spec)?;
        self.0
            .tree()
            .replace_dataset(path, &spec.datatype, &spec.shape, Some(data), &props)
            .map(drop)
    }
}

impl NewFile {
    fn root_attribute(&self, name: &str) -> Result<Hdf5Attribute> {
        let attributes = self.tree().attributes("/")?;
        attributes
            .into_iter()
            .find(|attribute| attribute.name == name)
            .ok_or_else(|| Error::NotFound { path: name.into() })
    }
}

/// The attributes of the root group.
impl HasAttributes for NewFile {
    fn num_attributes(&self) -> Result<usize> {
        Ok(self.tree().attributes("/")?.len())
    }

    fn has_attribute(&self, name: &str) -> Result<bool> {
        match self.root_attribute(name) {
            Ok(_) => Ok(true),
            Err(Error::NotFound { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn attribute_datatype(&self, name: &str) -> Result<Datatype> {
        Ok(self.root_attribute(name)?.datatype)
    }

    fn read_attribute_raw(&self, name: &str, buf: &mut [u8]) -> Result<usize> {
        let value = self.root_attribute(name)?.raw_data;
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
        let attributes = self.tree().attributes("/")?;
        for attribute in attributes {
            if !visitor(&attribute.name) {
                break;
            }
        }
        Ok(())
    }
}

impl FileRead for NewFile {
    fn format(&self) -> &str {
        FORMAT
    }

    fn exists(&self, path: &str) -> Result<bool> {
        Ok(self.tree().node_type(path).is_some())
    }

    fn node_type_at(&self, path: &str) -> Result<NodeType> {
        self.tree()
            .node_type(path)
            .ok_or_else(|| Error::NotFound { path: path.into() })
    }

    fn num_children_at(&self, path: &str) -> Result<usize> {
        let mut children = 0;
        self.for_each_child_at(path, &mut |_, _| {
            children += 1;
            true
        })?;
        Ok(children)
    }

    fn for_each_child_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, NodeType) -> bool,
    ) -> Result<()> {
        // The visitor can use the file, so the lock is not held for it.
        let children: Option<Vec<(String, NodeType)>> = self
            .tree()
            .children(path)
            .map(|children| children.map(|(name, kind)| (name.into(), kind)).collect());
        let Some(children) = children else {
            self.node_type_at(path)?;
            return Err(Error::InvalidFormat {
                message: format!("{path} is not a group"),
            });
        };
        for (name, kind) in children {
            if !visitor(&name, kind) {
                break;
            }
        }
        Ok(())
    }

    fn dataset_datatype(&self, path: &str) -> Result<Datatype> {
        Ok(self.dataset(path)?.datatype)
    }

    fn dataset_shape(&self, path: &str) -> Result<Shape> {
        Ok(self.dataset(path)?.shape)
    }

    fn dataset_chunk_shape(&self, path: &str) -> Result<Option<ChunkShape>> {
        Ok(self.dataset(path)?.chunk_shape)
    }

    fn dataset_compression(&self, path: &str) -> Result<Compression> {
        self.source
            .compression_at(self.dataset(path)?.object_header_address)
    }

    fn read_dataset_raw(&self, path: &str, selection: &Selection, buf: &mut [u8]) -> Result<usize> {
        self.source
            .read_selection_into(&self.dataset(path)?, selection, buf)
    }
}

/// How a dataset is stored.
fn creation_props(spec: &DatasetCreateSpec) -> Result<DatasetCreationProps> {
    /// Chunks that the index of layout version 3, which HDF5 1.8 reads, is written for.
    const MOST_CHUNKS_OF_VERSION_3: usize = 64;

    let chunked = spec.compression != Compression::None || spec.shape.has_unlimited();
    let chunk_dims = match &spec.chunk_shape {
        Some(dims) => dims.clone(),
        None if chunked => {
            let element_size =
                spec.datatype
                    .element_size()
                    .ok_or_else(|| Error::UnsupportedFeature {
                        feature: "chunks of elements of variable length".into(),
                    })?;
            guess_chunk(&spec.shape, element_size)
        }
        None => return Ok(DatasetCreationProps::default()),
    };
    if chunk_dims.is_empty() {
        return Err(Error::UnsupportedFeature {
            feature: "chunks or compression of an HDF5 dataset without dimensions".into(),
        });
    }
    let chunks = spec
        .shape
        .current_dims()
        .iter()
        .zip(&chunk_dims)
        .fold(1, |chunks: usize, (&extent, &chunk)| {
            chunks.saturating_mul(extent.div_ceil(chunk.max(1)))
        });
    Ok(DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        layout_version: (chunks > MOST_CHUNKS_OF_VERSION_3).then_some(4),
        chunk_dims: Some(chunk_dims),
        compression: spec.compression.clone(),
        ..DatasetCreationProps::default()
    })
}

/// The chunk shape that h5py takes if a caller gives none (`guess_chunk` in
/// `h5py/_hl/filters.py`): from 8 KiB for a small dataset to 1 MiB for a large one.
///
/// The extents are halved in turn until a chunk is near that size.
fn guess_chunk(shape: &Shape, element_size: usize) -> Vec<usize> {
    const BASE: f64 = 16.0 * 1024.0;
    const LEAST: f64 = 8.0 * 1024.0;
    const MOST: f64 = 1024.0 * 1024.0;

    // An unlimited dimension without elements is taken for one of 1024.
    let mut dims: Vec<usize> = shape
        .current_dims()
        .iter()
        .map(|&extent| if extent == 0 { 1024 } else { extent })
        .collect();
    let bytes = |dims: &[usize]| {
        dims.iter()
            .fold(element_size as f64, |bytes, &extent| bytes * extent as f64)
    };
    let target = (BASE * (bytes(&dims) / MOST).log10().exp2()).clamp(LEAST, MOST);
    let rank = dims.len();
    for axis in (0..rank).cycle() {
        let size = bytes(&dims);
        let near = size < target || (size - target).abs() / target < 0.5;
        if (near && size < MOST) || dims.iter().all(|&extent| extent == 1) {
            break;
        }
        dims[axis] = dims[axis].div_ceil(2);
    }
    dims
}

#[cfg(test)]
mod tests {
    use super::*;
    use consus_core::Extent;

    /// The values are those of `h5py._hl.filters.guess_chunk` in h5py 3.16.
    #[test]
    fn chunks_are_those_of_h5py() {
        for (shape, element_size, expected) in [
            (&[100][..], 8, &[100][..]),
            (&[1_000_000], 8, &[3907]),
            (&[1000, 1000], 8, &[63, 63]),
            (&[100, 200, 300], 8, &[7, 25, 38]),
            (&[], 8, &[]),
            (&[1, 1, 1], 16, &[1, 1, 1]),
        ] {
            let chunk = guess_chunk(&Shape::fixed(shape), element_size);
            assert_eq!(chunk, expected, "{shape:?}");
        }
        let growing = Shape::new(&[Extent::Unlimited { current: 0 }, Extent::Fixed(3)]);
        assert_eq!(guess_chunk(&growing, 8), [512, 2]);
    }
}
