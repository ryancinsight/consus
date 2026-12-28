//! The format-neutral traits of `consus-core`.

use super::{Hdf5File, reader};
use crate::{
    dataset::Hdf5Dataset,
    filter::{Hdf5FilterPipeline, filter_ids},
    object_header::message_types,
};
use alloc::{format, vec::Vec};
use consus_core::{
    ChunkShape, Compression, Datatype, Error, FileRead, HasAttributes, LinkType, NodeType, Result,
    Selection, Shape,
};
use consus_io::ReadAt;

/// Registered filters that [`Compression`] has.
const ZSTD: u16 = 32015;
const LZ4: u16 = 32004;

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// The compression of the dataset with this object header address.
    ///
    /// Filters that are no compression, such as shuffle and checksums, are not in it.
    /// A dataset without a filter that compresses has [`Compression::None`].
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedFeature`] if [`Compression`] does not have it, such as SZIP
    /// and Blosc, or if the dataset has two. The errors of a malformed object header.
    pub fn compression_at(&self, address: u64) -> Result<Compression> {
        let header = self.dataset_header(address)?;
        let Some(message) = reader::find_message(&header, message_types::FILTER_PIPELINE) else {
            return Ok(Compression::None);
        };
        let mut compression = Compression::None;
        for filter in Hdf5FilterPipeline::parse(message.body()?)?.filters {
            let level = filter.client_data.first().copied();
            let found = match filter.filter_id {
                filter_ids::SHUFFLE | filter_ids::FLETCHER32 => continue,
                filter_ids::DEFLATE => Compression::Deflate {
                    level: level.unwrap_or(6),
                },
                ZSTD => Compression::Zstd {
                    level: level.map_or(3, u32::cast_signed),
                },
                LZ4 => Compression::Lz4,
                other => {
                    return Err(Error::UnsupportedFeature {
                        feature: format!("compression with the HDF5 filter {other}"),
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

    /// The children of the group at `path`, with the types of those that exist.
    fn children(&self, path: &str) -> Result<Vec<(alloc::string::String, u64, LinkType)>> {
        let address = self.open_path(path)?;
        match self.node_type_at(address)? {
            NodeType::Group => self.list_group_at(address),
            other => Err(wrong_node(path, other, "group")),
        }
    }

    fn dataset(&self, path: &str) -> Result<Hdf5Dataset> {
        let address = self.open_path(path)?;
        match self.node_type_at(address)? {
            NodeType::Dataset => self.dataset_at(address),
            other => Err(wrong_node(path, other, "dataset")),
        }
    }

    fn root_attribute(&self, name: &str) -> Result<crate::attribute::Hdf5Attribute> {
        self.attributes_at(self.superblock.root_group_address)?
            .into_iter()
            .find(|attribute| attribute.name == name)
            .ok_or_else(|| Error::NotFound { path: name.into() })
    }
}

fn wrong_node(path: &str, found: NodeType, expected: &str) -> Error {
    Error::InvalidFormat {
        message: format!("{path} is not a {expected} but {found:?}"),
    }
}

/// The attributes of the root group.
impl<R: ReadAt + Sync> HasAttributes for Hdf5File<R> {
    fn num_attributes(&self) -> Result<usize> {
        Ok(self
            .attributes_at(self.superblock.root_group_address)?
            .len())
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
        let attribute = self.root_attribute(name)?;
        if attribute.omitted.is_some() {
            return Err(Error::UnsupportedFeature {
                feature: format!("attribute {name}, which is larger than the byte budget"),
            });
        }
        let provided = buf.len();
        let value = &attribute.raw_data;
        buf.get_mut(..value.len())
            .ok_or(Error::BufferTooSmall {
                required: value.len(),
                provided,
            })?
            .copy_from_slice(value);
        Ok(value.len())
    }

    fn for_each_attribute(&self, visitor: &mut dyn FnMut(&str) -> bool) -> Result<()> {
        for attribute in self.attributes_at(self.superblock.root_group_address)? {
            if !visitor(&attribute.name) {
                break;
            }
        }
        Ok(())
    }
}

/// Paths follow soft links, as [`Hdf5File::open_path`] does.
///
/// The data of a dataset is in the byte order of the file, which its datatype has.
impl<R: ReadAt + Sync> FileRead for Hdf5File<R> {
    fn format(&self) -> &str {
        "hdf5"
    }

    fn exists(&self, path: &str) -> Result<bool> {
        Ok(self.find_path(path)?.is_some())
    }

    fn node_type_at(&self, path: &str) -> Result<NodeType> {
        Self::node_type_at(self, self.open_path(path)?)
    }

    fn num_children_at(&self, path: &str) -> Result<usize> {
        Ok(self.children(path)?.len())
    }

    /// A link that leads to no object, to itself or to another file is not visited.
    /// [`FileRead::num_children_at`] counts it.
    fn for_each_child_at(
        &self,
        path: &str,
        visitor: &mut dyn FnMut(&str, NodeType) -> bool,
    ) -> Result<()> {
        for (name, address, link) in self.children(path)? {
            let address = match link {
                LinkType::Hard => address,
                LinkType::Soft => match self.find_path(&format!("{path}/{name}")) {
                    Ok(Some(address)) => address,
                    Ok(None)
                    | Err(Error::UnsupportedFeature { .. } | Error::InvalidFormat { .. }) => {
                        continue;
                    }
                    Err(error) => return Err(error),
                },
                LinkType::External => continue,
            };
            if !visitor(&name, Self::node_type_at(self, address)?) {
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
        self.compression_at(self.dataset(path)?.object_header_address)
    }

    fn read_dataset_raw(&self, path: &str, selection: &Selection, buf: &mut [u8]) -> Result<usize> {
        self.read_selection_into(&self.dataset(path)?, selection, buf)
    }
}
