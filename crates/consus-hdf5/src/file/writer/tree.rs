//! A writer that takes objects by path, in any order.

use super::{
    DatasetCreationProps, FileCreationProps, WriteState,
    builder::BuilderSink,
    dataset::{encode_fill_value, finish_dataset, prepare_dataset},
    encode_contiguous, encode_dataset_layout, encode_group_info, encode_hard_link,
    encode_link_info, state, write_contiguous_data, write_dataset, write_object_header_v2,
};
use crate::{
    constants::UNDEFINED_ADDRESS, object_header::message_types, property_list::DatasetLayout,
};
use alloc::{collections::BTreeMap, format, string::String, vec, vec::Vec};
use consus_core::{Datatype, Error, NodeType, Result, Shape};
use consus_io::WriteAt;

/// Writes groups and datasets by path to a positioned sink.
///
/// The data of a dataset goes to the sink at once, so only the names and addresses are
/// in memory. [`Self::commit`] writes the groups, and then the superblock that leads to
/// them, so the sink always has the complete file of the last commit. More objects can
/// follow. The groups that change are written again then, and their space from before
/// stays unused, as that of a dataset that is replaced.
///
/// [`Hdf5FileBuilder`](super::Hdf5FileBuilder) writes a file in one pass, and has
/// attributes.
pub struct Hdf5TreeWriter<W> {
    sink: BuilderSink<W>,
    state: WriteState,
    root: Group,
}

#[derive(Default)]
struct Group {
    children: BTreeMap<String, Node>,
    /// The address of the object header, unless the group changed since.
    written: Option<u64>,
}

enum Node {
    Group(Group),
    /// The address of the object header.
    Dataset(u64),
}

/// Most bytes of a name, so that a link message has room for it.
const LONGEST_NAME: usize = 65_000;
/// Most groups on the way to an object. The groups are written depth first.
const DEEPEST: usize = 1024;

/// Check that a file can have an object at `path`.
fn check_path(path: &str) -> Result<()> {
    let problem = if path.contains('\0') {
        "a null byte, which ends a name in HDF5"
    } else if components(path).any(|name| name.len() > LONGEST_NAME) {
        "a name of more than 65,000 bytes"
    } else if components(path).count() > DEEPEST {
        "more than 1024 names"
    } else {
        return Ok(());
    };
    Err(Error::UnsupportedFeature {
        feature: format!("HDF5 path with {problem}"),
    })
}

fn components(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|name| !matches!(*name, "" | "."))
}

impl<W: WriteAt> Hdf5TreeWriter<W> {
    /// Write a file without objects to an empty, non-appending sink, such as a file
    /// that was created or truncated.
    ///
    /// # Errors
    ///
    /// The errors of the sink.
    pub fn create(props: FileCreationProps, sink: W) -> Result<Self> {
        let mut state = WriteState::new(props);
        state.eof = 16 + 4 * state.ctx.offset_bytes() as u64;
        let mut writer = Self {
            sink: BuilderSink {
                inner: sink,
                append: |sink, state, data, _| write_contiguous_data(sink, state, data),
            },
            state,
            root: Group::default(),
        };
        writer.commit()?;
        Ok(writer)
    }

    /// The sink, which has the objects up to the last commit.
    pub fn sink(&self) -> &W {
        &self.sink.inner
    }

    /// The type of the object at `path`, or `None` if there is none.
    pub fn node_type(&self, path: &str) -> Option<NodeType> {
        if components(path).next().is_none() {
            return Some(NodeType::Group);
        }
        self.node(path).map(Node::kind)
    }

    /// The names and types of the children of the group at `path`, or `None` if there is
    /// no group.
    pub fn children(&self, path: &str) -> Option<impl Iterator<Item = (&str, NodeType)>> {
        let group = match components(path).next() {
            None => &self.root,
            Some(_) => match self.node(path)? {
                Node::Group(group) => group,
                Node::Dataset(_) => return None,
            },
        };
        let children = group.children.iter();
        Some(children.map(|(name, node)| (name.as_str(), node.kind())))
    }

    /// The object header address of the dataset at `path`, or `None` if there is none.
    ///
    /// The header and the data are in the sink before the next commit.
    pub fn dataset_address(&self, path: &str) -> Option<u64> {
        match self.node(path)? {
            Node::Dataset(address) => Some(*address),
            Node::Group(_) => None,
        }
    }

    /// Create the group at `path`, and the groups on the way that do not exist.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] if a dataset is at `path` or on the way.
    /// [`Error::UnsupportedFeature`] for a path with a null byte, a name of more than
    /// 65,000 bytes, or more than 1024 names.
    pub fn create_group(&mut self, path: &str) -> Result<()> {
        check_path(path)?;
        self.check_groups(components(path))?;
        if self.node_type(path).is_none() {
            self.group_for(components(path));
        }
        Ok(())
    }

    /// Add the dataset `path` with its data, and the groups on the way that do not
    /// exist. Returns the address of its object header.
    ///
    /// `data` has the elements in row-major order and as `datatype` encodes them.
    /// Without data, the dataset has no storage, and its elements have the
    /// fill value of `props`, or are zero.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidFormat`] if an object is at `path`, or a dataset on the way.
    /// - [`Error::UnsupportedFeature`] for a path that [`Self::create_group`] refuses, and
    ///   for a dataset without data that is not contiguous or chunked.
    /// - The errors of
    ///   [`Hdf5FileBuilder::add_dataset`](super::Hdf5FileBuilder::add_dataset).
    ///
    /// The file is as before if there is an error.
    pub fn add_dataset(
        &mut self,
        path: &str,
        datatype: &Datatype,
        shape: &Shape,
        data: Option<&[u8]>,
        props: &DatasetCreationProps,
    ) -> Result<u64> {
        if self.node_type(path).is_some() {
            return Err(Error::InvalidFormat {
                message: format!("{path} exists"),
            });
        }
        self.put_dataset(path, datatype, shape, data, props)
    }

    /// Put another dataset in the place of the one at `path`, as [`Self::add_dataset`]
    /// adds it.
    ///
    /// # Errors
    ///
    /// [`Error::NotFound`] if no dataset is at `path`, and the errors of
    /// [`Self::add_dataset`].
    pub fn replace_dataset(
        &mut self,
        path: &str,
        datatype: &Datatype,
        shape: &Shape,
        data: Option<&[u8]>,
        props: &DatasetCreationProps,
    ) -> Result<u64> {
        if self.dataset_address(path).is_none() {
            return Err(Error::NotFound { path: path.into() });
        }
        self.put_dataset(path, datatype, shape, data, props)
    }

    fn put_dataset(
        &mut self,
        path: &str,
        datatype: &Datatype,
        shape: &Shape,
        data: Option<&[u8]>,
        props: &DatasetCreationProps,
    ) -> Result<u64> {
        check_path(path)?;
        let mut groups: Vec<&str> = components(path).collect();
        // The root exists, so neither caller has it.
        let name = groups
            .pop()
            .ok_or_else(|| Error::NotFound { path: path.into() })?;
        self.check_groups(groups.iter().copied())?;
        let before = self.state.eof;
        let address = self
            .write_object(datatype, shape, data, props)
            .and_then(|address| self.state.check_end(self.state.eof).map(|()| address))
            // The next object takes the space of one that was not written.
            .inspect_err(|_| self.state.eof = before)?;
        let group = self.group_for(groups.into_iter());
        group.children.insert(name.into(), Node::Dataset(address));
        Ok(address)
    }

    /// Write the data and the object header of a dataset, and return its address.
    fn write_object(
        &mut self,
        datatype: &Datatype,
        shape: &Shape,
        data: Option<&[u8]>,
        props: &DatasetCreationProps,
    ) -> Result<u64> {
        match data {
            Some(data) => write_dataset(
                &mut self.sink,
                &mut self.state,
                datatype,
                shape,
                data,
                props,
                &[],
            ),
            None => self.write_without_storage(datatype, shape, props),
        }
    }

    fn write_without_storage(
        &mut self,
        datatype: &Datatype,
        shape: &Shape,
        props: &DatasetCreationProps,
    ) -> Result<u64> {
        let (mut messages, _) = prepare_dataset(&self.state, datatype, shape, props, &[])?;
        let element_size = datatype
            .element_size()
            .ok_or_else(|| Error::UnsupportedFeature {
                feature: "dataset of elements of variable length without data".into(),
            })?;
        if props.fill_value.is_none() {
            let message = encode_fill_value(props, Some(element_size))?;
            messages.push((message_types::FILL_VALUE, message));
        }
        let bytes = super::dataset::payload_len(shape, element_size)?;
        let ctx = &self.state.ctx;
        let layout = match props.layout {
            DatasetLayout::Contiguous => encode_contiguous(UNDEFINED_ADDRESS, bytes as u64, ctx),
            DatasetLayout::Chunked => {
                encode_dataset_layout(UNDEFINED_ADDRESS, props, ctx, shape, element_size)?
            }
            _ => {
                return Err(Error::UnsupportedFeature {
                    feature: "compact or virtual dataset without data".into(),
                });
            }
        };
        finish_dataset(&mut self.sink, &mut self.state, messages, layout)
    }

    /// Write the groups that changed, and make them the file.
    ///
    /// The sink is flushed before the superblock is written and after it. This does not
    /// request a disk sync. Without a change, it only flushes.
    ///
    /// # Errors
    ///
    /// The errors of the sink. Those before the superblock is written leave the file of
    /// the last commit.
    pub fn commit(&mut self) -> Result<()> {
        if self.root.written.is_none() {
            let root = write_group(&mut self.sink, &mut self.state, &mut self.root)?;
            let eof = self.state.eof;
            let superblock = self.state.check_end(eof).and_then(|()| {
                self.sink.flush()?;
                state::emit_superblock(&mut self.sink, &mut self.state, root, eof)
            });
            if superblock.is_err() {
                self.root.written = None;
            }
            superblock?;
        }
        self.sink.flush()
    }

    fn node(&self, path: &str) -> Option<&Node> {
        let mut found = None;
        let mut group = Some(&self.root);
        for name in components(path) {
            let node = group?.children.get(name)?;
            group = match node {
                Node::Group(group) => Some(group),
                Node::Dataset(_) => None,
            };
            found = Some(node);
        }
        found
    }

    /// Check that no dataset has the path of one of these groups.
    fn check_groups<'p>(&self, groups: impl Iterator<Item = &'p str>) -> Result<()> {
        let mut group = &self.root;
        for name in groups {
            match group.children.get(name) {
                Some(Node::Group(child)) => group = child,
                Some(Node::Dataset(_)) => {
                    return Err(Error::InvalidFormat {
                        message: format!("{name} is a dataset and has no children"),
                    });
                }
                None => break,
            }
        }
        Ok(())
    }

    /// The group at a path that [`Self::check_groups`] accepted, for a change to it.
    fn group_for<'p>(&mut self, groups: impl Iterator<Item = &'p str>) -> &mut Group {
        let mut group = &mut self.root;
        group.written = None;
        for name in groups {
            let node = group
                .children
                .entry(name.into())
                .or_insert_with(|| Node::Group(Group::default()));
            let Node::Group(child) = node else {
                unreachable!("invariant: check_groups found no dataset on the way");
            };
            child.written = None;
            group = child;
        }
        group
    }
}

/// Write the groups below `group` that changed, and then `group`.
fn write_group<W: WriteAt>(
    sink: &mut BuilderSink<W>,
    state: &mut WriteState,
    group: &mut Group,
) -> Result<u64> {
    if let Some(address) = group.written {
        return Ok(address);
    }
    let mut messages = vec![
        (
            message_types::LINK_INFO,
            encode_link_info(state.ctx.offset_bytes()),
        ),
        (message_types::GROUP_INFO, encode_group_info()),
    ];
    for (name, node) in &mut group.children {
        let address = match node {
            Node::Group(child) => write_group(sink, state, child)?,
            Node::Dataset(address) => *address,
        };
        let link = encode_hard_link(name, address, &state.ctx)?;
        messages.push((message_types::LINK, link));
    }
    let messages: Vec<_> = messages
        .iter()
        .map(|(kind, data)| (*kind, data.as_slice()))
        .collect();
    let address = write_object_header_v2(sink, state, &messages)?;
    group.written = Some(address);
    Ok(address)
}

impl Node {
    fn kind(&self) -> NodeType {
        match self {
            Self::Group(_) => NodeType::Group,
            Self::Dataset(_) => NodeType::Dataset,
        }
    }
}
