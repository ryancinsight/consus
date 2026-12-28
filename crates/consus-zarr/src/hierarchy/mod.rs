//! The groups, arrays and attributes in a store, by path.

mod attribute;
mod datatype;
mod selection;
#[cfg(test)]
mod tests;

use alloc::{
    borrow::ToOwned,
    collections::BTreeMap,
    format,
    string::{String, ToString},
    vec::Vec,
};
use consus_core::{Attribute, AttributeValue, Error, NodeType, Result, Selection};
use serde_json::value::RawValue;

use crate::metadata::{
    ArrayMetadata, ArrayMetadataV2, GroupMetadata, WriteZarrJsonError, ZarrJson, ZarrVersion,
    write_group_json, write_zarr_json,
};
use crate::shard::extract_sharding_config;
use crate::store::Store;

/// The members of a JSON object. A value that does not change is written as it was read.
type Members = BTreeMap<String, Box<RawValue>>;

const V3_DOCUMENT: &str = "zarr.json";
const V2_ARRAY: &str = ".zarray";
const V2_GROUP: &str = ".zgroup";
const V2_ATTRIBUTES: &str = ".zattrs";
const V2_CONSOLIDATED: &str = ".zmetadata";
const V3_CONSOLIDATED: &str = "consolidated_metadata";

/// The groups and arrays of a Zarr store, by path.
///
/// A path has the names of the nodes with `/` between them, such as `/run/temperature`.
/// The root is `/`, and can be an array. Each call reads the metadata that it needs, so
/// changes of other programs are seen.
///
/// A name can be a symbolic link in a directory, and lead to a group above it. A program
/// that visits all nodes needs a limit for the depth.
///
/// Consolidated metadata is not read. It is a copy of the metadata below a group, which a
/// change here would make wrong, so a change removes it from the groups on the path.
///
/// ```
/// use consus_core::{NodeType, NumericElement, Selection};
/// use consus_zarr::{Hierarchy, ZarrVersion, store::InMemoryStore};
///
/// let mut zarr = Hierarchy::create(InMemoryStore::new(), ZarrVersion::V3)?;
/// zarr.create_group("run")?;
/// zarr.set_attribute("run", "duration", &1.5.into())?;
/// assert_eq!(zarr.children("/")?[0].0, "run");
/// assert_eq!(zarr.node_type("run")?, Some(NodeType::Group));
/// assert_eq!(zarr.attributes("run")?[0].1.as_ref().unwrap().value, 1.5.into());
/// # Ok::<(), consus_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct Hierarchy<S> {
    store: S,
    version: ZarrVersion,
}

/// The documents of a node.
struct Node {
    kind: NodeType,
    /// The text of `zarr.json`, `.zarray` or `.zgroup`.
    text: String,
}

impl<S: Store> Hierarchy<S> {
    /// Open the hierarchy in `store`, whose root is a group or an array.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if there is no root, and the errors of the store.
    pub fn open(store: S) -> Result<Self> {
        let mut hierarchy = Self {
            store,
            version: ZarrVersion::V3,
        };
        if hierarchy.find_root()? {
            Ok(hierarchy)
        } else {
            Err(Error::NotFound { path: "/".into() })
        }
    }

    /// Take the version of the metadata of the root, if there is one.
    fn find_root(&mut self) -> Result<bool> {
        // A store can have both versions, of which the later one counts.
        for version in [ZarrVersion::V3, ZarrVersion::V2] {
            self.version = version;
            if self.node("")?.is_some() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Write a root group to a store without a root.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] if the store has a root, and the errors of the store.
    pub fn create(store: S, version: ZarrVersion) -> Result<Self> {
        let mut hierarchy = Self { store, version };
        if hierarchy.find_root()? {
            return Err(exists("/"));
        }
        hierarchy.version = version;
        hierarchy.write_group("")?;
        Ok(hierarchy)
    }

    /// The version of the metadata.
    pub fn version(&self) -> ZarrVersion {
        self.version
    }

    /// The store.
    pub fn store(&self) -> &S {
        &self.store
    }

    /// The store, after the last change.
    pub fn into_store(self) -> S {
        self.store
    }

    /// The type of the node at `path`, which is a group or a dataset, or `None` if there
    /// is none.
    ///
    /// # Errors
    ///
    /// The errors of the store and of a document that is no metadata. The metadata of an
    /// array can still be one that this crate does not support.
    pub fn node_type(&self, path: &str) -> Result<Option<NodeType>> {
        match key_of(path) {
            Some(key) => Ok(self.node(&key)?.map(|node| node.kind)),
            None => Ok(None),
        }
    }

    /// The names and types of the nodes in the group at `path`, sorted by name.
    ///
    /// The type is an error where [`Self::node_type`] is one, such as for a damaged
    /// document, so that the other nodes can be found.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`], [`Error::InvalidFormat`] if an array is there, and the errors
    /// of the store for the list of names.
    pub fn children(&self, path: &str) -> Result<Vec<(String, Result<NodeType>)>> {
        let (key, node) = self.existing(path)?;
        if node.kind != NodeType::Group {
            return Err(Error::InvalidFormat {
                message: format!("{path} is an array and has no children"),
            });
        }
        let mut children = Vec::new();
        for name in self.store.list_dir(&key)? {
            if !is_name(&name) {
                continue;
            }
            match self.node(&join(&key, &name)) {
                Ok(Some(node)) => children.push((name, Ok(node.kind))),
                Ok(None) => {}
                Err(error) => children.push((name, Err(error))),
            }
        }
        Ok(children)
    }

    /// The metadata of the array at `path`.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`], and [`Error::InvalidFormat`] if a group is there or the
    /// metadata is not supported.
    pub fn array(&self, path: &str) -> Result<ArrayMetadata> {
        self.array_at(path).map(|(_, meta)| meta)
    }

    fn array_at(&self, path: &str) -> Result<(String, ArrayMetadata)> {
        let (key, node) = self.existing(path)?;
        if node.kind != NodeType::Dataset {
            return Err(Error::InvalidFormat {
                message: format!("{path} is a group and not an array"),
            });
        }
        let invalid = |error: &dyn core::fmt::Display| Error::InvalidFormat {
            message: format!("the metadata of {path}: {error}"),
        };
        let meta = match self.version {
            ZarrVersion::V2 => ArrayMetadataV2::parse(&node.text)
                .map_err(|error| invalid(&error))?
                .to_canonical(),
            ZarrVersion::V3 => ZarrJson::parse(&node.text)
                .map_err(|error| invalid(&error))?
                .to_array_canonical()
                .ok_or_else(|| invalid(&"no array"))?,
        };
        Ok((key, meta))
    }

    /// The elements of the array at `path` that `selection` has, in row-major order.
    ///
    /// They are encoded as [`ArrayMetadata::datatype`] says. An element that was not
    /// written has the fill value.
    ///
    /// The selection can be as large as there is memory. A chunk can have up to 1 GiB,
    /// or as many bytes as the selection.
    ///
    /// # Errors
    ///
    /// - The errors of [`Self::array`].
    /// - [`Error::SelectionOutOfBounds`].
    /// - [`Error::UnsupportedFeature`] for a data type without a known size.
    /// - [`Error::InvalidFormat`] if a chunk cannot be read.
    pub fn read(&self, path: &str, selection: &Selection) -> Result<Vec<u8>> {
        let (key, meta) = self.array_at(path)?;
        selection::read(&self.store, &key, &meta, selection)
    }

    /// Write `data` to the elements of the array at `path` that `selection` has.
    ///
    /// The data is what [`Self::read`] returns for the selection. A chunk that the
    /// selection has in part is read and written again. If a point is selected twice, it
    /// has the later value.
    ///
    /// # Errors
    ///
    /// Those of [`Self::read`], and [`Error::ShapeError`] if the data does not have the
    /// size of the selection. Chunks before the one that failed are written.
    pub fn write(&mut self, path: &str, selection: &Selection, data: &[u8]) -> Result<()> {
        let (key, meta) = self.array_at(path)?;
        selection::write(&mut self.store, &key, &meta, selection, data)
    }

    /// Create the group at `path`, and the groups on the way that do not exist.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] if an array is at `path` or on the way, and
    /// [`Error::UnsupportedFeature`] for a name that Zarr does not allow: `.`, `..`, one
    /// that starts with `__`, and the names of metadata documents.
    pub fn create_group(&mut self, path: &str) -> Result<()> {
        let key = key_for_new(path)?;
        let mut missing = Vec::new();
        let mut group = Some(key.as_str());
        while let Some(key) = group {
            match self.node(key)?.map(|node| node.kind) {
                None => missing.push(key.to_owned()),
                Some(NodeType::Group) => break,
                Some(_) => {
                    return Err(Error::InvalidFormat {
                        message: format!("/{key} is an array and no group"),
                    });
                }
            }
            group = parent(key);
        }
        // From the top, so that every group can be reached at all times.
        while let Some(key) = missing.pop() {
            self.remove_consolidated(&key)?;
            self.write_group(&key)?;
        }
        Ok(())
    }

    /// Create an array at `path` without a chunk, and the groups on the way that do not
    /// exist.
    ///
    /// The metadata of a v2 array is written in the terms of v3, as
    /// [`write_zarr_json`] does.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFormat`] if a node is at `path`, or an array on the way, and for
    ///   a chunk shape, or names of dimensions, that do not fit the shape of the array.
    /// - [`Error::UnsupportedFeature`] for a name that [`Self::create_group`] refuses,
    ///   for metadata that v3 cannot have, and in a hierarchy of version 2.
    pub fn create_array(&mut self, path: &str, meta: &ArrayMetadata) -> Result<()> {
        let key = key_for_new(path)?;
        if self.version == ZarrVersion::V2 {
            return Err(Error::UnsupportedFeature {
                feature: "a new array in a Zarr v2 hierarchy".into(),
            });
        }
        let Some(group) = parent(&key) else {
            return Err(exists("/"));
        };
        check_grid(meta)?;
        if self.node(&key)?.is_some() {
            return Err(exists(path));
        }
        self.create_group(group)?;
        self.remove_consolidated(&key)?;
        write_zarr_json(&mut self.store, &key, meta).map_err(|error| match error {
            WriteZarrJsonError::Serialize(error) => Error::UnsupportedFeature {
                feature: error.to_string(),
            },
            WriteZarrJsonError::Store(message) => Error::Io(std::io::Error::other(message)),
        })
    }

    /// The attributes of the node at `path`, by name.
    ///
    /// An attribute is an error if [`AttributeValue`] cannot have its value, such as
    /// `null`, an object, and an array of different or nested values. Numbers and
    /// booleans in an array are widened to one type. An integer that neither `i64` nor
    /// `u64` has is the nearest `f64`, and so are all numbers of an array that needs it.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if there is no node, and the errors of a document that is not
    /// JSON.
    pub fn attributes(&self, path: &str) -> Result<Vec<(String, Result<Attribute>)>> {
        let (key, node) = self.existing(path)?;
        let attributes = self.members_of_attributes(&key, &node)?;
        Ok(attributes
            .into_iter()
            .map(|(name, json)| {
                let attribute = attribute::from_json(&name, &json);
                (name, attribute)
            })
            .collect())
    }

    /// Set an attribute of the node at `path`, in place of one with that name. The others
    /// stay as they are written.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if there is no node. [`Error::UnsupportedFeature`] for bytes,
    /// and for a float that is not finite, which JSON does not have.
    pub fn set_attribute(&mut self, path: &str, name: &str, value: &AttributeValue) -> Result<()> {
        let json = attribute::to_json(value)?;
        let (key, node) = self.existing(path)?;
        let mut attributes = self.members_of_attributes(&key, &node)?;
        attributes.insert(name.into(), json);
        self.remove_consolidated(&key)?;
        if self.version == ZarrVersion::V2 {
            return self.store_members(&join(&key, V2_ATTRIBUTES), &attributes);
        }
        let mut document = members(&node.text, &key)?;
        document.remove(V3_CONSOLIDATED);
        document.insert("attributes".into(), raw(&attributes)?);
        self.store_members(&join(&key, V3_DOCUMENT), &document)
    }

    fn members_of_attributes(&self, key: &str, node: &Node) -> Result<Members> {
        if self.version == ZarrVersion::V2 {
            return match self.text(&join(key, V2_ATTRIBUTES))? {
                Some(text) => members(&text, key),
                None => Ok(Members::new()),
            };
        }
        match members(&node.text, key)?.get("attributes") {
            Some(json) if json.get() != "null" => members(json.get(), key),
            _ => Ok(Members::new()),
        }
    }

    /// The node at `path` with its key.
    fn existing(&self, path: &str) -> Result<(String, Node)> {
        let not_found = || Error::NotFound { path: path.into() };
        let key = key_of(path).ok_or_else(not_found)?;
        let node = self.node(&key)?.ok_or_else(not_found)?;
        Ok((key, node))
    }

    fn node(&self, key: &str) -> Result<Option<Node>> {
        if self.version == ZarrVersion::V2 {
            for (name, kind) in [(V2_ARRAY, NodeType::Dataset), (V2_GROUP, NodeType::Group)] {
                if let Some(text) = self.text(&join(key, name))? {
                    return Ok(Some(Node { kind, text }));
                }
            }
            return Ok(None);
        }
        let Some(text) = self.text(&join(key, V3_DOCUMENT))? else {
            return Ok(None);
        };
        let document = members(&text, key)?;
        let kind = match document.get("node_type").map(|json| json.get()) {
            Some("\"group\"") => NodeType::Group,
            Some("\"array\"") => NodeType::Dataset,
            other => {
                return Err(Error::InvalidFormat {
                    message: format!("/{key} has the node type {}", other.unwrap_or("(none)")),
                });
            }
        };
        Ok(Some(Node { kind, text }))
    }

    /// The document at `key`, or `None` if there is none.
    fn text(&self, key: &str) -> Result<Option<String>> {
        match self.store.get(key) {
            Ok(bytes) => String::from_utf8(bytes)
                .map(Some)
                .map_err(|_| Error::InvalidFormat {
                    message: format!("/{key} is not UTF-8"),
                }),
            Err(Error::NotFound { .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn write_group(&mut self, key: &str) -> Result<()> {
        if self.version == ZarrVersion::V2 {
            return self
                .store
                .set(&join(key, V2_GROUP), b"{\n  \"zarr_format\": 2\n}");
        }
        let group = GroupMetadata::default();
        write_group_json(&mut self.store, key, &group)
            .map_err(|error| Error::Io(std::io::Error::other(error.to_string())))
    }

    /// Remove the consolidated metadata of the node at `key` and of the groups above it.
    fn remove_consolidated(&mut self, key: &str) -> Result<()> {
        let mut group = Some(key);
        while let Some(key) = group {
            group = parent(key);
            if self.version == ZarrVersion::V2 {
                match self.store.delete(&join(key, V2_CONSOLIDATED)) {
                    Ok(()) | Err(Error::NotFound { .. }) => continue,
                    Err(error) => return Err(error),
                }
            }
            let document = join(key, V3_DOCUMENT);
            let Some(text) = self.text(&document)? else {
                continue;
            };
            let mut members = members(&text, key)?;
            if members.remove(V3_CONSOLIDATED).is_some() {
                self.store_members(&document, &members)?;
            }
        }
        Ok(())
    }

    fn store_members(&mut self, key: &str, members: &Members) -> Result<()> {
        let json = serde_json::to_string_pretty(members).map_err(|error| Error::InvalidFormat {
            message: error.to_string(),
        })?;
        self.store.set(key, json.as_bytes())
    }
}

/// Check that an array has a chunk for each element, and a shard whole inner chunks.
fn check_grid(meta: &ArrayMetadata) -> Result<()> {
    let rank = meta.shape.len();
    let fits = |chunks: &[usize]| chunks.len() == rank && !chunks.contains(&0);
    let shards = extract_sharding_config(&meta.codecs);
    let whole = shards.is_none_or(|shards| {
        let inner = &shards.inner_chunk_shape;
        let mut dims = meta.chunks.iter().zip(inner);
        fits(inner) && dims.all(|(shard, inner)| shard.is_multiple_of(*inner))
    });
    let names = meta.dimension_names.as_ref();
    if fits(&meta.chunks) && whole && names.is_none_or(|names| names.len() == rank) {
        return Ok(());
    }
    Err(Error::InvalidFormat {
        message: format!(
            "chunks of {:?}, or their inner chunks, or the names of the dimensions, do not fit \
             an array of {:?}",
            meta.chunks, meta.shape
        ),
    })
}

fn members(json: &str, key: &str) -> Result<Members> {
    serde_json::from_str(json).map_err(|error| Error::InvalidFormat {
        message: format!("the metadata of /{key}: {error}"),
    })
}

fn raw<T: serde::Serialize>(value: &T) -> Result<Box<RawValue>> {
    serde_json::value::to_raw_value(value).map_err(|error| Error::InvalidFormat {
        message: error.to_string(),
    })
}

fn exists(path: &str) -> Error {
    Error::InvalidFormat {
        message: format!("{path} exists"),
    }
}

fn join(key: &str, name: &str) -> String {
    if key.is_empty() {
        name.into()
    } else {
        format!("{key}/{name}")
    }
}

/// The group that has the node with this key, or `None` for the root.
fn parent(key: &str) -> Option<&str> {
    match key.rsplit_once('/') {
        Some((parent, _)) => Some(parent),
        None if key.is_empty() => None,
        None => Some(""),
    }
}

/// The key of the node at `path`, or `None` if no node can have the path.
fn key_of(path: &str) -> Option<String> {
    let names: Vec<&str> = path.split('/').filter(|name| !name.is_empty()).collect();
    names
        .iter()
        .all(|name| is_name(name))
        .then(|| names.join("/"))
}

/// Whether `name` is a name in the directory of a store, and leads to no other one.
fn is_name(name: &str) -> bool {
    let separators: &[char] = if cfg!(windows) {
        &['/', '\0', '\\', ':']
    } else {
        &['/', '\0']
    };
    !matches!(name, "" | "." | "..") && !name.contains(separators)
}

fn key_for_new(path: &str) -> Result<String> {
    let reserved = |name: &str| {
        name.starts_with("__")
            || matches!(
                name,
                V3_DOCUMENT | V2_ARRAY | V2_GROUP | V2_ATTRIBUTES | V2_CONSOLIDATED
            )
    };
    key_of(path)
        .filter(|key| !key.split('/').any(reserved))
        .ok_or_else(|| Error::UnsupportedFeature {
            feature: format!("the Zarr path {path:?}"),
        })
}
