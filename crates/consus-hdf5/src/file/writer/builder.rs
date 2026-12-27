//! High-level file-creation builder composing the low-level writer primitives.

#[cfg(feature = "alloc")]
use super::attribute_payloads::RootAttributePayloads;
#[cfg(feature = "alloc")]
use super::{
    ChildDatasetSpec, ChildGroupSpec, DatasetCreationProps, FileCreationProps, SubGroupBuilder,
    WriteState, check_message_sizes, encode_attribute_in, encode_datatype, encode_group_info,
    encode_hard_link, encode_link_info, write_dataset, write_dataset_header, write_group_node,
    write_object_header_v2, write_v1_group_header,
};
#[cfg(feature = "alloc")]
use crate::object_header::message_types;
#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Result, Shape};
#[cfg(feature = "alloc")]
use consus_io::WriteAt;

#[cfg(feature = "alloc")]
type Append<W> = fn(&mut W, &mut WriteState, &[u8], &[(u16, Vec<u8>)]) -> Result<u64>;

/// Choose the contiguous write once at construction. This keeps borrowed
/// positioned sinks usable without type erasure or a 'static bound.
#[cfg(feature = "alloc")]
pub(crate) struct BuilderSink<W> {
    pub(super) inner: W,
    pub(super) append: Append<W>,
}

#[cfg(feature = "alloc")]
impl<W: WriteAt> WriteAt for BuilderSink<W> {
    fn write_at(&mut self, pos: u64, data: &[u8]) -> Result<()> {
        self.inner.write_at(pos, data)
    }

    fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }
}

// ---------------------------------------------------------------------------
// High-level file builder
// ---------------------------------------------------------------------------

/// High-level HDF5 file builder.
///
/// Use [`Hdf5FileBuilder::new`] for an in-memory image or [`Self::with_sink`]
/// to emit datasets directly to positioned storage. Finalization writes the
/// root and a single complete superblock.
///
/// ### Write Order (bottom-up; no back-patching required)
///
/// 1. Superblock space reserved at offset 0.
/// 2. Dataset raw data blocks (addresses known before headers).
/// 3. Dataset object headers (data address known).
/// 4. Root group object header (all child addresses known).
/// 5. Actual superblock written at offset 0; EOF and checksum included.
///
/// This ordering guarantees every address reference in each structure
/// points to an already-allocated region.
#[cfg(feature = "alloc")]
pub struct Hdf5FileBuilder<W = consus_io::MemCursor> {
    pub(super) sink: BuilderSink<W>,
    pub(super) state: WriteState,
    /// Encoded hard-link (name, address) pairs for the root group.
    pub(super) root_links: Vec<(String, u64)>,
    /// Encoded attribute message payloads for the root group.
    root_attributes: RootAttributePayloads,
}

#[cfg(feature = "alloc")]
impl Hdf5FileBuilder {
    /// Create a new builder with the given file creation properties.
    pub fn new(props: FileCreationProps) -> Self {
        Self::from_sink(
            props,
            consus_io::MemCursor::new(),
            super::dataset::append_contiguous,
        )
    }

    /// Finalise an in-memory file and return its complete image.
    pub fn finish(self) -> Result<Vec<u8>> {
        Ok(self.finish_into_sink()?.into_bytes())
    }
}

#[cfg(feature = "alloc")]
impl<W: consus_io::WriteAt> Hdf5FileBuilder<W> {
    /// Write to an empty, non-appending positioned sink such as a newly
    /// created file. The caller owns truncation. No read access is needed.
    /// Discard the sink and builder on I/O failure. Writes are not atomic.
    pub fn with_sink(props: FileCreationProps, sink: W) -> Self {
        Self::from_sink(props, sink, |sink, state, data, _| {
            super::write_contiguous_data(sink, state, data)
        })
    }

    fn from_sink(props: FileCreationProps, sink: W, append: Append<W>) -> Self {
        let mut state = WriteState::new(props);
        // Reserve superblock space at offset 0 so subsequent allocations
        // do not overwrite it.
        let sb_size = 12 + 4 * state.ctx.offset_bytes() + 4;
        state.eof = sb_size as u64;
        Self {
            sink: BuilderSink {
                inner: sink,
                append,
            },
            state,
            root_links: Vec::new(),
            root_attributes: RootAttributePayloads::default(),
        }
    }

    /// Add a dataset to the root group.
    ///
    /// The dataset is written immediately (data block + object header).
    /// Returns the object header address.
    ///
    /// ## Errors
    ///
    /// Nothing is written for a dataset that is refused for one of these.
    ///
    /// - [`Error::InvalidFormat`](consus_core::Error::InvalidFormat) or [`Error::UnsupportedFeature`](consus_core::Error::UnsupportedFeature) if the
    ///   datatype is not encodable, or the properties do not go with the layout.
    ///   A virtual layout is not supported. Compression and other filters require chunks.
    /// - [`Error::ShapeError`](consus_core::Error::ShapeError) if `raw_data` does
    ///   not have the bytes of the elements of `shape`.
    /// - [`Error::CapacityExceeded`](consus_core::Error::CapacityExceeded) for a
    ///   compact dataset of more than 65,531 bytes, or an attribute of more than
    ///   65,535, which an object header does not hold.
    pub fn add_dataset(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        raw_data: &[u8],
        dcpl: &DatasetCreationProps,
    ) -> Result<u64> {
        self.add_dataset_with_attributes(name, dt, shape, raw_data, dcpl, &[])
    }

    /// Add a dataset to the root group, pointing to a predefined data address.
    ///
    /// This writes the dataset object header (datatype, dataspace, layout) but
    /// does **not** write the raw data bytes. Useful for generating layout messages
    /// pointing to external or virtual regions.
    ///
    /// ## Errors
    ///
    /// Those of [`Self::add_dataset`] for the datatype and the properties.
    /// [`Error::UnsupportedFeature`](consus_core::Error::UnsupportedFeature) for a
    /// compact layout, since it has the data in the object header.
    pub fn add_virtual_dataset(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        data_addr: u64,
        dcpl: &DatasetCreationProps,
    ) -> Result<u64> {
        let header_addr =
            write_dataset_header(&mut self.sink, &mut self.state, dt, shape, data_addr, dcpl)?;
        self.root_links.push((String::from(name), header_addr));
        Ok(header_addr)
    }

    /// Add a dataset with attached attributes to the root group.
    ///
    /// `attributes` is a slice of `(name, datatype, shape, raw_data)`.
    /// Attributes are encoded into the dataset's object header.
    ///
    /// ## Errors
    ///
    /// Those of [`Self::add_dataset`].
    pub fn add_dataset_with_attributes(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        raw_data: &[u8],
        dcpl: &DatasetCreationProps,
        attributes: &[(&str, &Datatype, &Shape, &[u8])],
    ) -> Result<u64> {
        let header_addr = write_dataset(
            &mut self.sink,
            &mut self.state,
            dt,
            shape,
            raw_data,
            dcpl,
            attributes,
        )?;
        self.root_links.push((String::from(name), header_addr));
        Ok(header_addr)
    }

    /// Add a named datatype to the root group.
    ///
    /// Emits an object header containing only a Datatype message (no Dataspace,
    /// no Layout). The object is linked from the root group under `name`.
    /// Returns the object header address.
    ///
    /// ## HDF5 specification
    ///
    /// HDF5 spec §IV.A.2.3: a committed datatype object header carries a
    /// single Datatype message (0x0003) without Dataspace or Data Layout.
    /// `classify_object` returns `NodeType::NamedDatatype` for such headers.
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`](consus_core::Error::InvalidFormat) or [`Error::UnsupportedFeature`](consus_core::Error::UnsupportedFeature) if the
    ///   datatype cannot be encoded.
    pub fn add_named_datatype(&mut self, name: &str, datatype: &Datatype) -> Result<u64> {
        let dt_bytes = encode_datatype(datatype)?;
        let msgs: &[(u16, &[u8])] = &[(message_types::DATATYPE, &dt_bytes)];
        let header_addr = write_object_header_v2(&mut self.sink, &mut self.state, msgs)?;
        self.root_links.push((String::from(name), header_addr));
        Ok(header_addr)
    }

    /// Add a v1 group linked from the root with explicit child link names.
    ///
    /// The writer emits a local heap, SNOD symbol-table node, and B-tree v1
    /// group index so `list_group_v1` can resolve the child names.
    pub fn add_v1_group_with_children(
        &mut self,
        name: &str,
        children: &[(&str, u64)],
    ) -> Result<u64> {
        let (names, addresses): (Vec<&str>, Vec<u64>) = children.iter().copied().unzip();
        let group_addr =
            write_v1_group_header(&mut self.sink, &mut self.state, &names, &addresses)?;
        self.root_links.push((String::from(name), group_addr));
        Ok(group_addr)
    }

    /// Add an attribute to the root group.
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`](consus_core::Error::InvalidFormat) or [`Error::UnsupportedFeature`](consus_core::Error::UnsupportedFeature) if the
    ///   datatype is not encodable.
    /// - [`Error::CapacityExceeded`](consus_core::Error::CapacityExceeded) if it
    ///   has more than 65,535 bytes. The file can be finished without it.
    pub fn add_root_attribute(
        &mut self,
        name: &str,
        dt: &Datatype,
        shape: &Shape,
        raw_data: &[u8],
    ) -> Result<()> {
        let bytes = encode_attribute_in(name, dt, shape, raw_data, &self.state.ctx)?;
        check_message_sizes([(message_types::ATTRIBUTE, bytes.as_slice())])?;
        self.root_attributes.push(bytes);
        Ok(())
    }

    /// Write the root and superblock, flush and return the sink.
    /// Its cursor position is unspecified. This does not request a disk sync.
    ///
    /// # Errors
    /// Returns metadata, address overflow, write and flush errors to the caller.
    pub fn finish_into_sink(mut self) -> Result<W> {
        let ctx = self.state.ctx;

        // Root group messages: LINK_INFO + GROUP_INFO first, then links and attributes.
        let mut msgs: Vec<(u16, Vec<u8>)> = vec![
            (
                message_types::LINK_INFO,
                encode_link_info(ctx.offset_bytes()),
            ),
            (message_types::GROUP_INFO, encode_group_info()),
        ];

        for (name, addr) in &self.root_links {
            let link_bytes = encode_hard_link(name, *addr, &ctx)?;
            msgs.push((message_types::LINK, link_bytes));
        }

        let mut msg_refs: Vec<(u16, &[u8])> = msgs
            .iter()
            .map(|(message_type, data)| (*message_type, data.as_slice()))
            .collect();
        msg_refs.extend(
            self.root_attributes
                .iter()
                .map(|payload| (message_types::ATTRIBUTE, payload)),
        );
        let root_addr = write_object_header_v2(&mut self.sink, &mut self.state, &msg_refs)?;

        self.state.check_end(self.state.eof)?;
        let eof = self.state.eof;
        super::state::emit_superblock(&mut self.sink, &mut self.state, root_addr, eof)?;
        self.sink.flush()?;
        Ok(self.sink.inner)
    }

    /// Add a named group to the root group with attached attributes and child datasets.
    ///
    /// ## Write model
    ///
    /// For each child in `children`:
    /// 1. Data bytes are written, as a contiguous block or in chunks.
    /// 2. A dataset object header is written with Datatype + Dataspace + Layout
    ///    messages and optional attribute messages.
    ///
    /// Then the group object header is written with:
    /// - One LINK message per child mapping the child name to its header address.
    /// - One ATTRIBUTE message per entry in `group_attributes`.
    ///
    /// The group is linked from the root group.
    ///
    /// ## Errors
    ///
    /// Returns an error if any datatype or layout cannot be encoded.
    pub fn add_group_with_attributes(
        &mut self,
        group_name: &str,
        group_attributes: &[(&str, &Datatype, &Shape, &[u8])],
        children: &[ChildDatasetSpec<'_>],
    ) -> Result<u64> {
        let group_addr = write_group_node(
            &mut self.sink,
            &mut self.state,
            group_attributes,
            children,
            &[],
        )?;
        self.root_links.push((String::from(group_name), group_addr));
        Ok(group_addr)
    }

    /// Add a named group to the root group with both child datasets and child sub-groups.
    ///
    /// Sub-groups support arbitrary nesting depth: each [`ChildGroupSpec`] can
    /// contain further `ChildGroupSpec` values in its `sub_groups` field.
    /// The hierarchy is written depth-first (leaf nodes first).
    ///
    /// ## Errors
    ///
    /// Returns an error if any datatype or layout cannot be encoded.
    pub fn add_group_with_children(
        &mut self,
        group_name: &str,
        group_attributes: &[(&str, &Datatype, &Shape, &[u8])],
        datasets: &[ChildDatasetSpec<'_>],
        sub_groups: &[ChildGroupSpec<'_>],
    ) -> Result<u64> {
        let group_addr = write_group_node(
            &mut self.sink,
            &mut self.state,
            group_attributes,
            datasets,
            sub_groups,
        )?;
        self.root_links.push((String::from(group_name), group_addr));
        Ok(group_addr)
    }

    /// Open an incremental write context for a named group linked from the root.
    ///
    /// Datasets can be written one at a time, and the returned address from each
    /// write is immediately available for constructing attributes on subsequent
    /// datasets (e.g. `DIMENSION_LIST` referencing dimension-scale addresses).
    ///
    /// The group must be finished with
    /// [`SubGroupBuilder::finish_with_attributes`] before [`Self::finish_into_sink`]
    /// is called.
    pub fn begin_group(&mut self, name: &str) -> SubGroupBuilder<'_, W> {
        SubGroupBuilder {
            sink: &mut self.sink,
            state: &mut self.state,
            parent_links: &mut self.root_links,
            name: String::from(name),
            child_links: Vec::new(),
        }
    }
}
