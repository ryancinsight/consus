//! HDF5 file reader: high-level read operations composing all parsers.
//!
//! This module provides functions that orchestrate the low-level parsers
//! (object headers, B-trees, heaps, datatypes, dataspaces, layouts) into
//! coherent read operations: opening files, navigating groups, reading
//! dataset metadata, and extracting raw data.
//!
//! ## Architecture (Dependency Inversion Principle)
//!
//! All I/O is performed through `consus_io::ReadAt`. Compression is
//! accessed through `consus_compression::CompressionRegistry`. No
//! concrete I/O or codec types are referenced directly.
//!
//! ## Read Path
//!
//! ```text
//! Hdf5File::open
//!   └─► Superblock::read_from
//!         └─► read_object_header (root group)
//!               ├─► classify_object → NodeType
//!               ├─► list_group_v1 (symbol table + B-tree v1 + local heap)
//!               ├─► list_group_v2 (link messages or link info)
//!               └─► read_dataset_metadata (datatype + dataspace + layout + filters)
//! ```

#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, string::String, vec, vec::Vec};

#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, NodeType, Result};

#[cfg(feature = "alloc")]
use consus_io::ReadAt;

#[cfg(feature = "alloc")]
use crate::address::ParseContext;
#[cfg(feature = "alloc")]
use crate::attribute::{Hdf5Attribute, MAX_PREFIX, OmittedData, until_null};
#[cfg(feature = "alloc")]
use crate::btree::v2::{BTreeV2Header, Records, read_records, record_type};
#[cfg(feature = "alloc")]
use crate::constants::UNDEFINED_ADDRESS;
#[cfg(feature = "alloc")]
use crate::heap::{
    fractal::{HeapObjects, Object},
    global::{self, Reference},
};
#[cfg(feature = "alloc")]
use crate::metered::Metered;
#[cfg(feature = "alloc")]
use crate::object_header::{
    HeaderMessage, OHDR_SIGNATURE, ObjectHeader, message_types,
    shared::{self, SharedMessages},
};

/// Maximum local-heap data segment materialized by the v1 group reader.
///
/// Local heaps are file-declared byte ranges. The reader must bound the
/// allocation before converting the untrusted length to `usize`; the limit
/// matches the existing maximum object-header chunk allocation budget.
#[cfg(feature = "alloc")]
const MAX_LOCAL_HEAP_DATA_BYTES: u64 = 64 * 1024 * 1024;

#[cfg(feature = "alloc")]
fn checked_local_heap_data_size(size: u64) -> Result<usize> {
    if size > MAX_LOCAL_HEAP_DATA_BYTES {
        return Err(Error::InvalidFormat {
            message: alloc::format!(
                "local heap data segment size {size} exceeds the {}-byte allocation limit",
                MAX_LOCAL_HEAP_DATA_BYTES
            ),
        });
    }

    usize::try_from(size).map_err(|_| Error::InvalidFormat {
        message: alloc::format!("local heap data segment size {size} does not fit usize"),
    })
}

// ---------------------------------------------------------------------------
// Object header dispatch
// ---------------------------------------------------------------------------

/// Read and parse the object header at `address`.
///
/// Dispatches to the v1 or v2 parser based on the first 4 bytes:
/// - If the bytes match the `OHDR` signature → version 2.
/// - Otherwise → version 1 (first byte is the version number `1`).
///
/// A shared message in the file is a reference to a committed datatype or to the
/// heap of shared messages. The result has the content in its place, and bit 1
/// of its flags is clear. `source` must count from the superblock, as
/// [`Hdf5File::addressed_source`](super::Hdf5File::addressed_source) does.
///
/// ## Errors
///
/// - [`Error::InvalidFormat`] if the header is structurally invalid, or a shared
///   message leads nowhere.
/// - I/O errors propagated from the source.
#[cfg(feature = "alloc")]
pub fn read_object_header<R: ReadAt>(
    source: &R,
    address: u64,
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    read_header_with(source, address, &shared::SHARABLE_MESSAGES, ctx)
}

/// Read an object header with the content of the shared messages of the types in
/// `kinds`. The others stay references, which
/// [`HeaderMessage::body`] rejects.
#[cfg(feature = "alloc")]
pub(crate) fn read_header_with<R: ReadAt>(
    source: &R,
    address: u64,
    kinds: &[u16],
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    let mut header = read_unresolved_header(source, address, ctx)?;
    shared::resolve(source, &mut header, kinds, ctx)?;
    Ok(header)
}

/// Read an object header without following the shared messages in it.
///
/// It is enough for the kind of an object and the links of a group, which are
/// never shared.
#[cfg(feature = "alloc")]
pub(crate) fn read_unresolved_header<R: ReadAt>(
    source: &R,
    address: u64,
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    let mut peek = [0u8; 4];
    source.read_at(address, &mut peek)?;

    if peek == OHDR_SIGNATURE {
        crate::object_header::v2::parse(source, address, ctx)
    } else {
        crate::object_header::v1::parse(source, address, ctx)
    }
}

// ---------------------------------------------------------------------------
// Message search helpers
// ---------------------------------------------------------------------------

/// Return the first header message matching `msg_type`, or `None`.
#[cfg(feature = "alloc")]
pub fn find_message(header: &ObjectHeader, msg_type: u16) -> Option<&HeaderMessage> {
    header.messages.iter().find(|m| m.message_type == msg_type)
}

/// Return all header messages matching `msg_type`.
#[cfg(feature = "alloc")]
pub fn find_messages(header: &ObjectHeader, msg_type: u16) -> Vec<&HeaderMessage> {
    header
        .messages
        .iter()
        .filter(|m| m.message_type == msg_type)
        .collect()
}

// ---------------------------------------------------------------------------
// Object classification
// ---------------------------------------------------------------------------

/// Classify an object by inspecting its header messages.
///
/// ## Classification Rules
///
/// | Condition | Result |
/// |-----------|--------|
/// | Dataspace + Datatype + Layout present | `Dataset` |
/// | Datatype present without Dataspace | `NamedDatatype` |
/// | Otherwise | `Group` |
#[cfg(feature = "alloc")]
pub fn classify_object(header: &ObjectHeader) -> NodeType {
    let has_dataspace = header
        .messages
        .iter()
        .any(|m| m.message_type == message_types::DATASPACE);
    let has_datatype = header
        .messages
        .iter()
        .any(|m| m.message_type == message_types::DATATYPE);
    let has_layout = header
        .messages
        .iter()
        .any(|m| m.message_type == message_types::DATA_LAYOUT);

    if has_dataspace && has_datatype && has_layout {
        NodeType::Dataset
    } else if has_datatype && !has_dataspace {
        NodeType::NamedDatatype
    } else {
        NodeType::Group
    }
}

// ---------------------------------------------------------------------------
// Dataset metadata extraction
// ---------------------------------------------------------------------------

/// Extract resolved dataset metadata from a parsed object header.
///
/// Parses the datatype (0x0003), dataspace (0x0001), layout (0x0008),
/// and optional filter pipeline (0x000B) messages.
///
/// ## Errors
///
/// - [`Error::InvalidFormat`] if a required message is missing or malformed.
/// - [`Error::UnsupportedFeature`] if one of them is still a reference to a
///   shared message, which [`read_object_header`] replaces by its content.
#[cfg(feature = "alloc")]
pub fn read_dataset_metadata(
    header: &ObjectHeader,
    ctx: &ParseContext,
) -> Result<crate::dataset::Hdf5Dataset> {
    // --- Datatype ---
    let dt_msg =
        find_message(header, message_types::DATATYPE).ok_or_else(|| Error::InvalidFormat {
            message: String::from("dataset object header missing datatype message"),
        })?;
    let datatype = crate::datatype::compound::parse_datatype(dt_msg.body()?, &ctx.budget)?;

    // --- Dataspace ---
    let ds_msg =
        find_message(header, message_types::DATASPACE).ok_or_else(|| Error::InvalidFormat {
            message: String::from("dataset object header missing dataspace message"),
        })?;
    let shape = crate::dataspace::parse_dataspace(ds_msg.body()?, ctx.length_size)?;

    // --- Layout ---
    let layout_msg =
        find_message(header, message_types::DATA_LAYOUT).ok_or_else(|| Error::InvalidFormat {
            message: String::from("dataset object header missing layout message"),
        })?;
    let layout_info = crate::dataset::layout::DataLayout::parse(layout_msg.body()?, ctx)?;

    // --- Filter pipeline (optional) ---
    let filters: Vec<u16> =
        if let Some(fp_msg) = find_message(header, message_types::FILTER_PIPELINE) {
            let pipeline = crate::filter::Hdf5FilterPipeline::parse(fp_msg.body()?)?;
            pipeline.filters.iter().map(|f| f.filter_id).collect()
        } else {
            Vec::new()
        };

    // --- Chunk shape ---
    // For v4 chunked layouts the parsed dims include the element-size as a
    // trailing dimension; trim to the spatial rank before constructing ChunkShape.
    let spatial_rank = shape.rank();
    let chunk_shape = layout_info.chunk_dims.as_ref().and_then(|dims| {
        let dims_usize: Vec<usize> = dims
            .iter()
            .take(spatial_rank.max(1))
            .map(|&d| d as usize)
            .collect();
        consus_core::ChunkShape::new(&dims_usize)
    });

    Ok(crate::dataset::Hdf5Dataset {
        path: String::new(),
        object_header_address: 0,
        datatype,
        shape,
        layout: layout_info.layout,
        chunk_shape,
        data_address: layout_info.data_address,
        filters,
    })
}

// ---------------------------------------------------------------------------
// Attribute extraction
// ---------------------------------------------------------------------------

/// Extract all attributes from an object header.
///
/// Iterates over all attribute messages (0x000C) and parses each one.
/// Also enumerates dense attributes via the Attribute Info message (0x0015)
/// when present: uses the fractal heap + v2 B-tree (record type 8) as the
/// authoritative attribute store for that object.
/// Returns attributes in the order they appear in the header, compact first.
///
/// `source` must count from the superblock, as
/// [`Hdf5File::addressed_source`](super::Hdf5File::addressed_source) does. The
/// attributes, their datatypes, and their dataspaces may be shared messages.
/// Variable-length strings are read from the global heap into
/// [`Hdf5Attribute::strings`](crate::attribute::Hdf5Attribute::strings).
///
/// ## Errors
///
/// - [`Error::InvalidFormat`] or [`Error::Corrupted`] if a message or the dense
///   storage is malformed.
/// - [`Error::ResourceLimit`] if the names and types of the attributes take more
///   than the limit below.
/// - I/O errors propagated from the source.
///
/// ## Limits
///
/// The data of one attribute may have as many bytes as the byte budget, and what
/// is read for all of them together, with their strings, four times as many: 64
/// and 256 MiB, unless the file was opened with
/// [another budget](super::Hdf5File::open_with_budget). An attribute over a limit
/// is in the list without its value, which it says in
/// [`omitted`](crate::attribute::Hdf5Attribute::omitted). An attribute has no
/// `strings` either if one of its heap references leads nowhere. Only the
/// [`decode_value`](crate::attribute::Hdf5Attribute::decode_value) of such an
/// attribute fails, so a caller that skips values without a counterpart should
/// look at `omitted`.
#[cfg(feature = "alloc")]
pub fn read_attributes<R: ReadAt>(
    source: &R,
    header: &ObjectHeader,
    ctx: &ParseContext,
) -> Result<Vec<Hdf5Attribute>> {
    let metered = Metered::new(source, &ctx.budget, "attribute bytes");
    let mut shared = SharedMessages::new(&metered, ctx);
    let mut attrs = Vec::new();

    // Compact attributes: direct attribute messages (0x000C).
    for msg in header
        .messages
        .iter()
        .filter(|m| m.message_type == message_types::ATTRIBUTE)
    {
        let attr = if msg.is_shared() {
            let message = shared.attribute(&msg.data, size_of::<Hdf5Attribute>(), MAX_PREFIX)?;
            parse_attribute(&message, &mut shared, ctx)?
        } else {
            Hdf5Attribute::parse_shared(&msg.data, None, &mut shared, ctx)?
        };
        attrs.push(attr);
    }

    // Dense attributes: Attribute Info message (0x0015) -> fractal heap + B-tree v2.
    if let Some(ai_msg) = find_message(header, message_types::ATTRIBUTE_INFO)
        && let Ok(attr_info) = crate::attribute::info::AttributeInfo::parse(ai_msg.body()?, ctx)
        && attr_info.fractal_heap_address != UNDEFINED_ADDRESS
    {
        let index = dense_records(
            source,
            attr_info.name_btree_address,
            record_type::ATTRIBUTE_NAME,
            ctx,
        )?;
        let heap = HeapObjects::open(&metered, attr_info.fractal_heap_address, ctx)?;
        collect_dense_attributes(&index, heap, &mut shared, &mut attrs, ctx)?;
    }

    resolve_strings(&metered, &mut attrs, ctx)?;
    Ok(attrs)
}

// ---------------------------------------------------------------------------
// Group child enumeration — version 1 (symbol table)
// ---------------------------------------------------------------------------

/// Name, object header address, type, and soft link target of a link.
///
/// The address of a link that is not hard is [`UNDEFINED_ADDRESS`].
#[cfg(feature = "alloc")]
pub(crate) type GroupLink = (String, u64, consus_core::LinkType, Option<String>);

/// List children of a v1 group via symbol table + B-tree v1 + local heap.
///
/// Returns `(name, object_header_address)` pairs for each hard link. A soft link
/// has no address.
///
/// ## Algorithm
///
/// 1. Locate the symbol table message (0x0011) in the object header.
/// 2. Parse the local heap to obtain the name string pool.
/// 3. Walk the B-tree v1, collecting leaf-node children (symbol table
///    nodes, "SNOD").
/// 4. Resolve each entry's name from the local heap.
///
/// ## Errors
///
/// - [`Error::InvalidFormat`] if the symbol table, local heap, or
///   B-tree structures are malformed.
#[cfg(feature = "alloc")]
pub fn list_group_v1<R: ReadAt>(
    source: &R,
    header: &ObjectHeader,
    ctx: &ParseContext,
) -> Result<Vec<(String, u64)>> {
    Ok(list_symbol_table(source, header, ctx)?
        .into_iter()
        .filter(|(_, _, kind, _)| *kind == consus_core::LinkType::Hard)
        .map(|(name, address, ..)| (name, address))
        .collect())
}

/// List the links of a v1 group, with the targets of its soft links.
///
/// The errors are those of [`list_group_v1`].
#[cfg(feature = "alloc")]
pub(crate) fn list_symbol_table<R: ReadAt>(
    source: &R,
    header: &ObjectHeader,
    ctx: &ParseContext,
) -> Result<Vec<GroupLink>> {
    use crate::group::symbol_table::SymbolTableMessage;

    let st_msg =
        find_message(header, message_types::SYMBOL_TABLE).ok_or_else(|| Error::InvalidFormat {
            message: String::from("v1 group missing symbol table message"),
        })?;

    let sym_table = SymbolTableMessage::parse(st_msg.body()?, ctx)?;

    // Parse local heap header and read data segment.
    let heap = crate::heap::local::LocalHeap::parse(source, sym_table.local_heap_address, ctx)?;

    let heap_data_size = checked_local_heap_data_size(heap.data_segment_size)?;
    heap.data_address
        .checked_add(heap.data_segment_size)
        .ok_or_else(|| Error::InvalidFormat {
            message: alloc::format!(
                "local heap data range overflows at address 0x{:x} with length {}",
                heap.data_address,
                heap.data_segment_size
            ),
        })?;
    let mut heap_data = vec![0u8; heap_data_size];
    source.read_at(heap.data_address, &mut heap_data)?;

    // Walk B-tree v1 leaves collecting symbol table entries.
    let mut children = Vec::new();
    collect_btree_v1_leaves(
        source,
        sym_table.btree_address,
        ctx,
        &heap_data,
        &mut children,
        0,
    )?;

    Ok(children)
}

/// The text at an offset in a local heap, up to its null terminator, or `None`
/// if there is none or it is not UTF-8.
#[cfg(feature = "alloc")]
fn heap_text(heap_data: &[u8], offset: u64) -> Option<String> {
    let text = heap_data.get(usize::try_from(offset).ok()?..)?;
    let text = text.split(|&byte| byte == 0).next()?;
    match core::str::from_utf8(text) {
        Ok(text) if !text.is_empty() => Some(String::from(text)),
        _ => None,
    }
}

/// Recursively collect the links of a group from a B-tree v1.
///
/// Leaf nodes (level 0) point to symbol table nodes ("SNOD"); internal
/// nodes recurse into children.
///
/// `descent` counts the levels already entered. Nothing in the on-disk format
/// forces a child pointer to address a *lower* node: `header.level` is re-read
/// from each node rather than decremented, so a node whose child points back
/// at itself recurses forever. Rust performs no tail-call elimination and a
/// stack overflow is an uncatchable abort, so the cycle is bounded here — the
/// same bound that `btree::v2` applies to the
/// version-2 tree.
#[cfg(feature = "alloc")]
fn collect_btree_v1_leaves<R: ReadAt>(
    source: &R,
    btree_address: u64,
    ctx: &ParseContext,
    heap_data: &[u8],
    children: &mut Vec<GroupLink>,
    descent: u16,
) -> Result<()> {
    use crate::btree::v1::BTreeV1Header;
    use crate::group::symbol_table::{SymbolCacheType, SymbolTableNode};

    let descent = ctx.budget.descend(descent, "b-tree v1 group tree depth")?;

    let header = BTreeV1Header::parse(source, btree_address, ctx)?;

    let s = ctx.offset_bytes();
    // B-tree v1 fixed header: signature(4) + type(1) + level(1) + entries(2) + left(S) + right(S)
    let header_size = 8 + 2 * s;

    // For group B-trees (type 0), each key is one length-size field.
    let key_size = ctx.length_bytes();
    // Each pair is: key + child pointer.
    let pair_size = key_size + s;
    // Total data: N pairs + 1 trailing key.
    let data_size = header.entries_used as usize * pair_size + key_size;

    let mut data = vec![0u8; data_size];
    source.read_at(btree_address + header_size as u64, &mut data)?;

    if header.level == 0 {
        // Leaf: children point to symbol table nodes.
        for i in 0..header.entries_used as usize {
            let child_off = key_size + i * pair_size;
            let child_addr = ctx.read_offset(&data[child_off..]);

            let snod = SymbolTableNode::parse(source, child_addr, ctx)?;

            for entry in &snod.entries {
                let Some(name) = heap_text(heap_data, entry.name_offset) else {
                    continue;
                };
                // The entry of a soft link has no object, and the offset of its
                // target instead of cached metadata.
                let (address, kind, target) = match entry.cache {
                    SymbolCacheType::SymbolicLink { link_target_offset } => (
                        UNDEFINED_ADDRESS,
                        consus_core::LinkType::Soft,
                        heap_text(heap_data, link_target_offset.into()),
                    ),
                    _ => (
                        entry.object_header_address,
                        consus_core::LinkType::Hard,
                        None,
                    ),
                };
                children.push((name, address, kind, target));
            }
        }
    } else {
        // Internal node: recurse into each child.
        for i in 0..header.entries_used as usize {
            let child_off = key_size + i * pair_size;
            let child_addr = ctx.read_offset(&data[child_off..]);
            collect_btree_v1_leaves(source, child_addr, ctx, heap_data, children, descent)?;
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Group child enumeration — version 2 (link messages / link info)
// ---------------------------------------------------------------------------

/// List children of a v2 group via link messages (0x0006) or link info.
///
/// Returns `(name, object_header_address, link_type)` triples.
///
/// v2 groups store links in one of two ways:
/// - **Compact**: individual link messages in the object header.
/// - **Dense**: link info message pointing to a fractal heap + B-tree v2
///   (not yet fully supported; returns only compact links).
#[cfg(feature = "alloc")]
pub fn list_group_v2<R: ReadAt>(
    source: &R,
    header: &ObjectHeader,
    ctx: &ParseContext,
) -> Result<Vec<GroupLink>> {
    let mut children = Vec::new();

    // Compact storage: direct link messages (0x0006).
    let link_msgs = find_messages(header, message_types::LINK);
    if !link_msgs.is_empty() {
        for msg in link_msgs {
            let link = crate::link::Hdf5Link::parse(msg.body()?, ctx)?;
            let addr = link.hard_link_address.unwrap_or(UNDEFINED_ADDRESS);
            children.push((link.name, addr, link.link_type, link.soft_link_target));
        }
        return Ok(children);
    }

    // Dense storage: Link Info message (0x0002) -> fractal heap + B-tree v2.
    if let Some(li_msg) = find_message(header, message_types::LINK_INFO) {
        let link_info = crate::link::LinkInfo::parse(li_msg.body()?, ctx)?;
        if link_info.fractal_heap_address != UNDEFINED_ADDRESS {
            children = collect_dense_links(source, &link_info, ctx)?;
        }
    }

    Ok(children)
}

// ---------------------------------------------------------------------------
// Dense link enumeration (v2 groups with fractal heap + B-tree v2)
// ---------------------------------------------------------------------------

/// Enumerate links from dense storage: fractal heap + B-tree v2 (record type 5).
///
/// ### B-tree v2 type-5 record layout
///
/// | Offset | Size           | Field          |
/// |--------|----------------|----------------|
/// | 0      | 4              | Name hash      |
/// | 4      | heap_id_length | Heap ID        |
///
/// Each heap object is a raw link message payload. The list grows with the
/// objects that were read, since the number of records is not to be trusted.
#[cfg(feature = "alloc")]
fn collect_dense_links<R: ReadAt>(
    source: &R,
    link_info: &crate::link::LinkInfo,
    ctx: &ParseContext,
) -> Result<Vec<GroupLink>> {
    const HASH: usize = 4;

    let index = dense_records(
        source,
        link_info.name_btree_address,
        record_type::LINK_NAME,
        ctx,
    )?;
    let source = Metered::new(source, &ctx.budget, "link bytes");
    let mut heap = HeapObjects::open(&source, link_info.fractal_heap_address, ctx)?;
    let mut links = Vec::new();
    for record in index.iter() {
        let id = record
            .get(HASH..)
            .filter(|id| id.len() == heap.id_length())
            .ok_or_else(|| dense_record_size(record.len()))?;
        let message = heap.read(id, size_of::<GroupLink>())?;
        let link = crate::link::Hdf5Link::parse(&message, ctx)?;
        let addr = link.hard_link_address.unwrap_or(UNDEFINED_ADDRESS);
        links.push((link.name, addr, link.link_type, link.soft_link_target));
    }
    Ok(links)
}

/// Read the name index of dense links or attributes, with records of type
/// `kind`.
#[cfg(feature = "alloc")]
fn dense_records<R: ReadAt>(
    source: &R,
    address: u64,
    kind: u8,
    ctx: &ParseContext,
) -> Result<Records> {
    let header = BTreeV2Header::parse(source, address, ctx)?;
    if header.record_type != kind {
        return Err(Error::InvalidFormat {
            message: alloc::format!(
                "name index with records of type {}, expected {kind}",
                header.record_type
            ),
        });
    }
    read_records(source, &header, 0, ctx)
}

#[cfg(feature = "alloc")]
fn dense_record_size(length: usize) -> Error {
    Error::InvalidFormat {
        message: alloc::format!("name index records of {length} bytes do not fit the heap IDs"),
    }
}

// ---------------------------------------------------------------------------
// Dense attribute enumeration (objects with fractal heap + B-tree v2)
// ---------------------------------------------------------------------------

/// Enumerate attributes from dense storage: fractal heap + B-tree v2 (record type 8).
///
/// ### B-tree v2 type-8 record layout
///
/// | Offset             | Size           | Field          |
/// |--------------------|----------------|----------------|
/// | 0                  | heap_id_length | Heap ID        |
/// | heap_id_length     | 1              | Message flags  |
/// | heap_id_length + 1 | 4              | Creation order |
/// | heap_id_length + 5 | 4              | Name hash      |
///
/// Unlike the records of dense links, these start with the heap ID. Each heap
/// object is a raw attribute message payload. If the flags have the bit of a
/// shared message, the ID is that of an object in the heap of shared messages.
///
/// An attribute that is over the limit of one buffer, or over what the limit of all
/// has left, does not have its data. The others do.
#[cfg(feature = "alloc")]
fn collect_dense_attributes<'a, R: ReadAt>(
    index: &Records,
    mut heap: HeapObjects<'a, R>,
    shared: &mut SharedMessages<'a, R>,
    attrs: &mut Vec<Hdf5Attribute>,
    ctx: &ParseContext,
) -> Result<()> {
    /// Bytes after the heap ID: flags, creation order, and hash.
    const REST: usize = 9;

    for record in index.iter() {
        let (id, rest) = record
            .split_at_checked(heap.id_length())
            .filter(|(_, rest)| rest.len() == REST)
            .ok_or_else(|| dense_record_size(record.len()))?;
        let heap = if rest[0] & shared::SHARED != 0 {
            shared.heap(message_types::ATTRIBUTE)?
        } else {
            &mut heap
        };
        let message = heap.read_or_start(id, size_of::<Hdf5Attribute>(), MAX_PREFIX)?;
        attrs.push(parse_attribute(&message, shared, ctx)?);
    }
    Ok(())
}

/// Parse an attribute message, or the start of one that is over a limit.
#[cfg(feature = "alloc")]
fn parse_attribute<R: ReadAt>(
    message: &Object,
    shared: &mut SharedMessages<'_, R>,
    ctx: &ParseContext,
) -> Result<Hdf5Attribute> {
    let cut = (message.length > message.bytes.len() as u64).then_some(OmittedData {
        size: message.length,
        limit: message.limit,
    });
    Hdf5Attribute::parse_shared(&message.bytes, cut, shared, ctx)
}

/// Read the values of the variable-length string attributes in `attrs`.
///
/// They are resolved together, so that a heap collection with the strings of
/// several attributes, as usual, is read once. An attribute with a string that
/// leads nowhere stays without `strings`, and one over the limit of `source` is
/// `omitted` too.
#[cfg(feature = "alloc")]
fn resolve_strings<R: ReadAt>(
    source: &Metered<'_, R>,
    attrs: &mut [Hdf5Attribute],
    ctx: &ParseContext,
) -> Result<()> {
    /// The attribute and the element that a string is for.
    type Key = (usize, usize);

    let mut references = Vec::new();
    for (position, attr) in attrs.iter_mut().enumerate() {
        if !matches!(attr.datatype, Datatype::VariableString { .. }) || attr.omitted.is_some() {
            continue;
        }
        let count = attr.shape.num_elements();
        if Some(attr.raw_data.len()) != count.checked_mul(global::element_size(ctx)) {
            continue;
        }
        if let Err(error) =
            source.charge(count * (size_of::<Reference<Key>>() + size_of::<String>()))
        {
            attr.omitted = OmittedData::of(&error);
            continue;
        }
        let start = references.len();
        let mut valid = true;
        for (element, target) in global::elements(&attr.raw_data, ctx).enumerate() {
            let Some((address, index)) = target else {
                continue;
            };
            let Ok(object) = u16::try_from(index) else {
                valid = false;
                break;
            };
            references.push(Reference {
                address,
                object,
                key: (position, element),
            });
        }
        if valid {
            attr.strings = Some(vec![String::new(); count]);
        } else {
            references.truncate(start);
        }
    }
    global::read_objects(
        source,
        &mut references,
        ctx,
        // Every read counts here, since the listing as a whole has a limit.
        |_| (),
        |references, object| {
            let (attribute, element) = references[0].key;
            let omitted = match object {
                Ok(Some(text)) => match store_text(&mut attrs[attribute], element, text, source) {
                    Ok(()) => return Ok(()),
                    Err(error) => OmittedData::of(&error),
                },
                Ok(None) => None,
                Err(error) if leads_nowhere(&error) => OmittedData::of(&error),
                Err(error) => return Err(error),
            };
            for reference in references {
                let attr = &mut attrs[reference.key.0];
                attr.strings = None;
                attr.undecoded = Vec::new();
                attr.omitted = attr.omitted.or(omitted);
            }
            Ok(())
        },
    )?;
    // They were found in the order of the heap.
    for attr in attrs {
        attr.undecoded.sort_unstable_by_key(|&(element, _)| element);
    }
    Ok(())
}

/// Decode `text` as the string `element` of an attribute that has `strings`.
#[cfg(feature = "alloc")]
fn store_text<R>(
    attr: &mut Hdf5Attribute,
    element: usize,
    text: &[u8],
    source: &Metered<'_, R>,
) -> Result<()> {
    let Some(strings) = &mut attr.strings else {
        return Ok(());
    };
    let text = until_null(text);
    let decoded = String::from_utf8_lossy(text);
    if let Cow::Owned(_) = decoded {
        // Two copies, and one byte may become three.
        source.charge(decoded.len())?;
        attr.undecoded.push((element, text.to_vec()));
    }
    strings[element] = decoded.into_owned();
    Ok(())
}

/// Whether an error comes from the content of the file, and not from reading it.
#[cfg(feature = "alloc")]
fn leads_nowhere(error: &Error) -> bool {
    match error {
        #[cfg(feature = "std")]
        Error::Io(error) => error.kind() == std::io::ErrorKind::UnexpectedEof,
        _ => true,
    }
}

// ---------------------------------------------------------------------------
// Contiguous data read
// ---------------------------------------------------------------------------

/// Read raw bytes from a contiguously-stored dataset.
///
/// Reads `buf.len()` bytes starting at `data_address + byte_offset`.
///
/// ## Errors
///
/// - I/O errors propagated from the source.
#[cfg(feature = "alloc")]
pub fn read_contiguous_raw<R: ReadAt>(
    source: &R,
    data_address: u64,
    byte_offset: u64,
    buf: &mut [u8],
) -> Result<()> {
    let position = data_address
        .checked_add(byte_offset)
        .ok_or(consus_core::Error::Overflow)?;
    source.read_at(position, buf)
}

// ---------------------------------------------------------------------------
// Fill value extraction
// ---------------------------------------------------------------------------

/// Extract the fill value from an object header, if defined.
///
/// Parses the fill value message (0x0005), or the old fill value message
/// (0x0004) of a file without one. Returns `None` if no fill value message is
/// present, the fill value is marked as undefined, or it is the default, which
/// is zero.
///
/// ### Fill Value Message Layout (Version 1/2)
///
/// | Offset | Size | Field |
/// |--------|------|-------|
/// | 0 | 1 | Version (1 or 2) |
/// | 1 | 1 | Space allocation time |
/// | 2 | 1 | Fill value write time |
/// | 3 | 1 | Fill value defined (0 = undefined) |
/// | 4 | 4 | Fill value size, 0 for the default (only if defined) |
/// | 8 | N | Fill value data |
///
/// ### Fill Value Message Layout (Version 3)
///
/// | Offset | Size | Field |
/// |--------|------|-------|
/// | 0 | 1 | Version (3) |
/// | 1 | 1 | Bits 0-1: allocation time, bits 2-3: write time, bit 4: undefined, bit 5: value present |
/// | 2 | 4 | Fill value size (only if present) |
/// | 6 | N | Fill value data |
#[cfg(feature = "alloc")]
pub fn read_fill_value(header: &ObjectHeader) -> Option<Vec<u8>> {
    fill_message(header).and_then(|(_, value)| value.map(Vec::from))
}

/// The value of an element that has no storage, or `None` for zero.
///
/// It is the fill value, except in a dataset that is never filled. libhdf5
/// leaves the memory for such an element as it was, and h5py gives it zeros.
#[cfg(feature = "alloc")]
pub(crate) fn unallocated_value(header: &ObjectHeader) -> Option<Vec<u8>> {
    /// `H5D_FILL_TIME_NEVER`.
    const NEVER: u8 = 1;

    fill_message(header)
        .filter(|&(write_time, _)| write_time != NEVER)
        .and_then(|(_, value)| value.map(Vec::from))
}

/// The write time and the value, if one is stored, of the fill value message.
#[cfg(feature = "alloc")]
fn fill_message(header: &ObjectHeader) -> Option<(u8, Option<&[u8]>)> {
    use byteorder::{ByteOrder, LittleEndian};

    /// `H5D_FILL_TIME_IFSET`, the default.
    const IF_SET: u8 = 2;

    // A size of 0 is the default value.
    let sized = |field: &[u8]| -> Option<core::ops::Range<usize>> {
        let size = usize::try_from(LittleEndian::read_u32(field.get(..4)?)).ok()?;
        (size != 0 && size <= field.len() - 4).then(|| 4..4 + size)
    };
    let value = |data: &'_ [u8], start: usize| {
        let field = data.get(start..)?;
        sized(field).map(|range| start + range.start..start + range.end)
    };
    if let Some(message) = find_message(header, message_types::FILL_VALUE) {
        let data = message.body().ok()?;
        return match *data {
            [1 | 2, _, write_time, defined, ..] => {
                let range = value(data, 4).filter(|_| defined != 0);
                Some((write_time, range.map(|range| &data[range])))
            }
            [3, flags, ..] => {
                let range = value(data, 2).filter(|_| flags & 0x20 != 0);
                Some((flags >> 2 & 3, range.map(|range| &data[range])))
            }
            _ => None,
        };
    }
    let data = find_message(header, message_types::FILL_VALUE_OLD)?
        .body()
        .ok()?;
    Some((IF_SET, value(data, 0).map(|range| &data[range])))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "alloc")]
    use alloc::vec;

    /// Hostile local-heap lengths are rejected before allocation or narrowing.
    #[cfg(feature = "alloc")]
    #[test]
    fn local_heap_data_size_is_bounded() {
        assert!(checked_local_heap_data_size(MAX_LOCAL_HEAP_DATA_BYTES).is_ok());
        let err = checked_local_heap_data_size(MAX_LOCAL_HEAP_DATA_BYTES + 1)
            .expect_err("oversized local heap must be rejected");
        assert!(matches!(err, Error::InvalidFormat { .. }));
        let err = checked_local_heap_data_size(u64::MAX)
            .expect_err("hostile local heap must be rejected");
        assert!(matches!(err, Error::InvalidFormat { .. }));
    }

    /// A v1 group B-tree whose child points at itself must terminate.
    ///
    /// `header.level` is re-read from each node rather than decremented, so
    /// nothing in the format stops a child pointer from addressing its own
    /// node. Without the descent bound this recurses until the process stack
    /// overflows — an abort, not a catchable panic, so no caller can recover.
    #[cfg(feature = "alloc")]
    #[test]
    fn self_referential_v1_group_btree_terminates() {
        use consus_io::MemCursor;

        let ctx = ParseContext::new(8, 8);
        // Fixed header (24 B) + one key/child pair (16 B) + trailing key (8 B).
        let mut node = vec![0u8; 48];
        node[..4].copy_from_slice(b"TREE");
        node[4] = 0; // node type 0 = group
        node[5] = 1; // level 1 = internal, so the child is recursed into
        node[6..8].copy_from_slice(&1u16.to_le_bytes()); // one entry
        // Child pointer follows the leading key at data offset 8, i.e. file
        // offset 24 + 8 = 32. It addresses this very node.
        node[32..40].copy_from_slice(&0u64.to_le_bytes());

        let source = MemCursor::from_bytes(node);
        let mut children = Vec::new();
        let err = collect_btree_v1_leaves(&source, 0, &ctx, &[], &mut children, 0)
            .expect_err("a self-referential child must be rejected, not recursed");
        assert!(
            matches!(
                err,
                Error::ResourceLimit {
                    what: "b-tree v1 group tree depth",
                    ..
                }
            ),
            "expected a depth ResourceLimit naming the violated invariant, got {err:?}"
        );
    }

    /// Classify an object header with dataspace + datatype + layout → Dataset.
    #[cfg(feature = "alloc")]
    #[test]
    fn classify_dataset() {
        let header = ObjectHeader {
            version: 2,
            messages: vec![
                HeaderMessage {
                    message_type: message_types::DATASPACE,
                    data_size: 0,
                    flags: 0,
                    data: vec![],
                },
                HeaderMessage {
                    message_type: message_types::DATATYPE,
                    data_size: 0,
                    flags: 0,
                    data: vec![],
                },
                HeaderMessage {
                    message_type: message_types::DATA_LAYOUT,
                    data_size: 0,
                    flags: 0,
                    data: vec![],
                },
            ],
        };
        assert_eq!(classify_object(&header), NodeType::Dataset);
    }

    /// Classify an object header with only datatype → NamedDatatype.
    #[cfg(feature = "alloc")]
    #[test]
    fn classify_named_datatype() {
        let header = ObjectHeader {
            version: 2,
            messages: vec![HeaderMessage {
                message_type: message_types::DATATYPE,
                data_size: 0,
                flags: 0,
                data: vec![],
            }],
        };
        assert_eq!(classify_object(&header), NodeType::NamedDatatype);
    }

    /// Classify an empty object header → Group.
    #[cfg(feature = "alloc")]
    #[test]
    fn classify_group() {
        let header = ObjectHeader {
            version: 2,
            messages: vec![],
        };
        assert_eq!(classify_object(&header), NodeType::Group);
    }

    /// Classify a v1 group with a symbol table message → Group.
    #[cfg(feature = "alloc")]
    #[test]
    fn classify_v1_group_with_symbol_table() {
        let header = ObjectHeader {
            version: 1,
            messages: vec![HeaderMessage {
                message_type: message_types::SYMBOL_TABLE,
                data_size: 0,
                flags: 0,
                data: vec![],
            }],
        };
        assert_eq!(classify_object(&header), NodeType::Group);
    }

    /// `find_message` returns the first matching message.
    #[cfg(feature = "alloc")]
    #[test]
    fn find_message_returns_first_match() {
        let header = ObjectHeader {
            version: 2,
            messages: vec![
                HeaderMessage {
                    message_type: 0x0001,
                    data_size: 10,
                    flags: 0,
                    data: vec![1],
                },
                HeaderMessage {
                    message_type: 0x0001,
                    data_size: 20,
                    flags: 0,
                    data: vec![2],
                },
            ],
        };
        let msg = find_message(&header, 0x0001).unwrap();
        assert_eq!(msg.data_size, 10);
        assert_eq!(msg.data, vec![1]);
    }

    /// `find_messages` returns all matching messages.
    #[cfg(feature = "alloc")]
    #[test]
    fn find_messages_returns_all() {
        let header = ObjectHeader {
            version: 2,
            messages: vec![
                HeaderMessage {
                    message_type: 0x000C,
                    data_size: 10,
                    flags: 0,
                    data: vec![1],
                },
                HeaderMessage {
                    message_type: 0x0003,
                    data_size: 5,
                    flags: 0,
                    data: vec![],
                },
                HeaderMessage {
                    message_type: 0x000C,
                    data_size: 20,
                    flags: 0,
                    data: vec![2],
                },
            ],
        };
        let msgs = find_messages(&header, 0x000C);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].data_size, 10);
        assert_eq!(msgs[1].data_size, 20);
    }

    /// `find_message` returns `None` when no message matches.
    #[cfg(feature = "alloc")]
    #[test]
    fn find_message_none_when_absent() {
        let header = ObjectHeader {
            version: 1,
            messages: vec![],
        };
        assert!(find_message(&header, 0x0001).is_none());
    }

    /// `read_fill_value` returns `None` for empty messages.
    #[cfg(feature = "alloc")]
    #[test]
    fn fill_value_none_for_empty() {
        let header = ObjectHeader {
            version: 2,
            messages: vec![],
        };
        assert!(read_fill_value(&header).is_none());
    }

    #[cfg(feature = "alloc")]
    fn with_message(message_type: u16, data: &[u8]) -> ObjectHeader {
        ObjectHeader {
            version: 2,
            messages: vec![HeaderMessage {
                message_type,
                data_size: data.len() as u16,
                flags: 0,
                data: data.to_vec(),
            }],
        }
    }

    /// The messages that libhdf5 2.0.0 wrote for `create_dataset('d', (4,),
    /// '<i4', fillvalue=..., fill_time=...)` in h5py 3.16, with `libver`
    /// `'earliest'` (version 2) and `'latest'` (version 3).
    ///
    /// The version 2 message has 1, not 2, in the "defined" field. The test here
    /// had 2, and the parser took only that, so it found no fill value in a file
    /// from an HDF5 library.
    #[cfg(feature = "alloc")]
    #[test]
    fn fill_value_messages_of_libhdf5() {
        let seven = (-7i32).to_le_bytes().to_vec();
        // Message, fill value, value of an element without storage.
        let cases: [(&[u8], Option<&[u8]>, Option<&[u8]>); 6] = [
            (
                &[2, 2, 2, 1, 4, 0, 0, 0, 0xF9, 0xFF, 0xFF, 0xFF],
                Some(&seven),
                Some(&seven),
            ),
            (&[2, 2, 2, 1, 0, 0, 0, 0], None, None),
            // `fill_time='never'`
            (
                &[2, 2, 1, 1, 4, 0, 0, 0, 0xF9, 0xFF, 0xFF, 0xFF],
                Some(&seven),
                None,
            ),
            (
                &[3, 0x2A, 4, 0, 0, 0, 0xF9, 0xFF, 0xFF, 0xFF],
                Some(&seven),
                Some(&seven),
            ),
            (&[3, 0x0A], None, None),
            (
                &[3, 0x26, 4, 0, 0, 0, 0xF9, 0xFF, 0xFF, 0xFF],
                Some(&seven),
                None,
            ),
        ];
        for (data, value, unallocated) in cases {
            let header = with_message(message_types::FILL_VALUE, data);
            assert_eq!(read_fill_value(&header).as_deref(), value, "{data:02x?}");
            assert_eq!(
                unallocated_value(&header).as_deref(),
                unallocated,
                "{data:02x?}"
            );
            for length in 0..data.len() {
                let header = with_message(message_types::FILL_VALUE, &data[..length]);
                assert_eq!(read_fill_value(&header), None, "{length} of {data:02x?}");
            }
        }
    }

    /// Specification version 3.0, section IV.A.2.e: size, then value. It is not
    /// used in a file with the newer message, even if that has no value.
    #[cfg(feature = "alloc")]
    #[test]
    fn old_fill_value_message() {
        let old = [2u8, 0, 0, 0, 0xAB, 0xCD, 0, 0];
        let mut header = with_message(message_types::FILL_VALUE_OLD, &old);
        assert_eq!(read_fill_value(&header).as_deref(), Some(&old[4..6]));
        assert_eq!(unallocated_value(&header).as_deref(), Some(&old[4..6]));
        let newer = with_message(message_types::FILL_VALUE, &[2, 2, 2, 0]);
        header.messages.extend(newer.messages);
        assert_eq!(read_fill_value(&header), None);
    }

    /// Build a minimal valid FractalHeapHeader at offset 0 in .
    ///
    /// Sets signature, version, and heap_id_length. All other fields
    /// default to zero, which causes collect_all_records to return
    /// immediately (total_records == 0 after B-tree header is built with
    /// build_bthd_empty_in_buf). The buffer is pre-allocated by the caller.
    #[cfg(feature = "alloc")]
    fn build_frhp_in_buf(buf: &mut [u8], heap_id_len: u16, _base: usize) {
        use byteorder::{ByteOrder, LittleEndian};
        // Signature: "FRHP"
        buf[0..4].copy_from_slice(b"FRHP");
        // Version 0
        buf[4] = 0;
        // heap_id_length
        LittleEndian::write_u16(&mut buf[5..7], heap_id_len);
        // io_filter_size = 0, flags = 0, max_managed_object_size = 0
        // Variable-width fields (8-byte lengths, 8-byte offsets):
        //   next_huge_id (14..22): 0
        //   huge_object_btree_address (22..30): UNDEFINED
        for b in &mut buf[22..30] {
            *b = 0xFF;
        }
        //   free_space_manager_address (30..38): UNDEFINED
        for b in &mut buf[30..38] {
            *b = 0xFF;
        }
        //   managed_space, allocated_managed_space, iter_offset,
        //   managed_object_count, huge/tiny sizes and counts: all 0
        // table_width (102..104): 4 (non-zero to avoid division issues)
        LittleEndian::write_u16(&mut buf[102..104], 4);
        // starting_block_size (104..112): 512
        LittleEndian::write_u64(&mut buf[104..112], 512);
        // max_direct_block_size (112..120): 65536
        LittleEndian::write_u64(&mut buf[112..120], 65536);
        // max_heap_size_bits (120..122): 32
        LittleEndian::write_u16(&mut buf[120..122], 32);
        // starting_rows (122..124): 0
        // root_block_address (124..132): UNDEFINED
        for b in &mut buf[124..132] {
            *b = 0xFF;
        }
        // root_indirect_rows (132..134): 0
    }

    /// Build a minimal empty BTreeV2Header at  in .
    ///
    /// Sets signature, version, record_type, and leaves total_records == 0
    /// and root_address == UNDEFINED_ADDRESS so that collect_all_records
    /// returns immediately with an empty Vec.
    #[cfg(feature = "alloc")]
    fn build_bthd_empty_in_buf(buf: &mut [u8], offset: usize, rt: u8) {
        use byteorder::{ByteOrder, LittleEndian};
        use consus_compression::{Checksum, Lookup3};
        // Signature: "BTHD"
        buf[offset..offset + 4].copy_from_slice(b"BTHD");
        // Version 0
        buf[offset + 4] = 0;
        // Record type
        buf[offset + 5] = rt;
        // node_size = 512
        LittleEndian::write_u32(&mut buf[offset + 6..offset + 10], 512);
        // record_size = 11 (typical for type-5 with heap_id_len=7: 4+7)
        LittleEndian::write_u16(&mut buf[offset + 10..offset + 12], 11);
        // depth = 0, split_percent = 0, merge_percent = 0
        // root_address = UNDEFINED_ADDRESS (causes early return)
        for b in &mut buf[offset + 16..offset + 24] {
            *b = 0xFF;
        }
        // root_num_records = 0, total_records = 0, and the checksum at the end
        let checksum = Lookup3::compute(&buf[offset..offset + 34]);
        LittleEndian::write_u32(&mut buf[offset + 34..offset + 38], checksum);
    }

    /// collect_dense_links returns empty Vec for an empty B-tree.
    ///
    /// Synthetic source layout (8-byte offsets/lengths):
    /// - offset 0:   FractalHeapHeader (256-byte read window, heap_id_len=7)
    /// - offset 256: BTreeV2Header with total_records=0 (UNDEFINED root)
    #[cfg(feature = "alloc")]
    #[test]
    fn collect_dense_links_empty_btree() {
        use consus_io::MemCursor;

        let mut buf = vec![0u8; 512];
        build_frhp_in_buf(&mut buf, 7, 0); // heap at 0, root_block irrelevant (no records)
        build_bthd_empty_in_buf(&mut buf, 256, 5); // btree (type 5 = LINK_NAME) at 256

        let ctx = ParseContext::new(8, 8);
        let link_info = crate::link::LinkInfo {
            flags: 0,
            max_creation_index: None,
            fractal_heap_address: 0,
            name_btree_address: 256,
            creation_order_btree_address: None,
        };

        let cursor = MemCursor::from_bytes(buf);
        let result = collect_dense_links(&cursor, &link_info, &ctx)
            .expect("collect_dense_links must succeed");
        assert!(result.is_empty(), "empty btree must yield no links");
    }

    /// Dense attributes with an empty B-tree are an empty list.
    ///
    /// Same layout as collect_dense_links_empty_btree but uses record type 8.
    #[cfg(feature = "alloc")]
    #[test]
    fn collect_dense_attributes_empty_btree() {
        use consus_io::MemCursor;

        let mut buf = vec![0u8; 512];
        build_frhp_in_buf(&mut buf, 7, 0);
        build_bthd_empty_in_buf(&mut buf, 256, 8); // type 8 = ATTRIBUTE_NAME

        // Version, flags, heap address, and name index address.
        let mut info = vec![0, 0];
        info.extend_from_slice(&0u64.to_le_bytes());
        info.extend_from_slice(&256u64.to_le_bytes());
        let header = with_message(message_types::ATTRIBUTE_INFO, &info);
        let ctx = ParseContext::new(8, 8);
        let result = read_attributes(&MemCursor::from_bytes(buf), &header, &ctx)
            .expect("an object without attributes");
        assert!(result.is_empty(), "empty btree must yield no attributes");
    }
}
