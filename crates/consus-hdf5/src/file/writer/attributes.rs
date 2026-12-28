//! v2 object-header assembly, attribute message encoding, and v1 group node emission.

#[cfg(feature = "alloc")]
use super::{
    ChildDatasetSpec, ChildGroupSpec, WriteState, chunk_size_encoding, encode_dataspace_in,
    encode_datatype, encode_group_info, encode_hard_link, encode_link_info, write_chunk_size,
    write_dataset, write_v2_message,
};
#[cfg(feature = "alloc")]
use crate::{address::ParseContext, object_header::message_types};
#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};
#[cfg(feature = "alloc")]
use byteorder::{ByteOrder, LittleEndian};
#[cfg(feature = "alloc")]
use consus_compression::Checksum;
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, Result, Shape};
#[cfg(feature = "alloc")]
use consus_io::WriteAt;

// ---------------------------------------------------------------------------
// Generalised V2 object header writer
// ---------------------------------------------------------------------------

/// Check that the size field of each message can hold its size.
///
/// ## Errors
///
/// [`Error::CapacityExceeded`] for the first message over 65,535 bytes.
#[cfg(feature = "alloc")]
pub(super) fn check_message_sizes<'a>(
    messages: impl IntoIterator<Item = (u16, &'a [u8])>,
) -> Result<()> {
    for (kind, data) in messages {
        if data.len() > usize::from(u16::MAX) {
            return Err(Error::CapacityExceeded {
                message: alloc::format!(
                    "object header message of type {kind:#06x} has {} bytes, and at most 65535 fit",
                    data.len()
                ),
            });
        }
    }
    Ok(())
}

/// Write a v2 object header containing the given messages.
///
/// Each entry in `messages` is `(message_type, data)`. The header is
/// allocated at an 8-byte-aligned address and appended at the current EOF.
///
/// Returns the file address of the written header.
///
/// ## Buffer sizing
///
/// Uses at least 4 bytes for chunk data to accommodate a minimal NIL
/// message when `messages` is empty, preventing a CRC-field buffer overflow.
///
/// ## Errors
///
/// [`Error::CapacityExceeded`] if a message has more than 65,535 bytes, which its
/// size field does not hold. This limits the value of an attribute.
#[cfg(feature = "alloc")]
pub fn write_object_header_v2<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    messages: &[(u16, &[u8])],
) -> Result<u64> {
    let messages = encode_messages(messages.iter().copied(), &state.ctx)?;
    write_encoded_header(sink, state, &messages)
}

/// Encode header messages one after another, each with its type and size.
///
/// An attribute info message goes before the first attribute, unless there is one.
/// libhdf5 finds the attributes of a version 2 header without it, but counts none.
///
/// ## Errors
///
/// [`Error::CapacityExceeded`] for a message over 65,535 bytes.
#[cfg(feature = "alloc")]
pub(super) fn encode_messages<'a>(
    messages: impl Iterator<Item = (u16, &'a [u8])> + Clone,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    check_message_sizes(messages.clone())?;
    let info = encode_attribute_info(ctx);
    let mut first_attribute = if messages
        .clone()
        .any(|(kind, _)| kind == message_types::ATTRIBUTE_INFO)
    {
        None
    } else {
        messages
            .clone()
            .position(|(kind, _)| kind == message_types::ATTRIBUTE)
    };
    let size: usize = messages.clone().map(|(_, data)| 4 + data.len()).sum();
    let mut encoded = vec![0; size + first_attribute.map_or(0, |_| 4 + info.len())];
    let mut pos = 0;
    for (index, (kind, data)) in messages.enumerate() {
        if first_attribute.take_if(|first| *first == index).is_some() {
            pos += write_v2_message(&mut encoded, pos, message_types::ATTRIBUTE_INFO, 0, &info);
        }
        pos += write_v2_message(&mut encoded, pos, kind, 0, data);
    }
    Ok(encoded)
}

/// An attribute info message for attributes that are all in the header: version 0, no
/// flags, and no address of a fractal heap or a name index.
#[cfg(feature = "alloc")]
fn encode_attribute_info(ctx: &ParseContext) -> Vec<u8> {
    let mut message = vec![0xFF; 2 + 2 * ctx.offset_bytes()];
    message[..2].fill(0);
    message
}

/// Write a v2 object header with messages that [`encode_messages`] encoded.
#[cfg(feature = "alloc")]
pub(super) fn write_encoded_header<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    messages: &[u8],
) -> Result<u64> {
    // Without a message, a NIL message of zeros (type 0, size 0, flags 0) fills space.
    let effective_size = messages.len().max(4);
    let (csf_width, csf_flags) = chunk_size_encoding(effective_size);
    let total = 4 + 1 + 1 + csf_width + effective_size + 4;

    let addr = state.allocate_aligned(total as u64);
    let mut buf = vec![0u8; total];

    buf[0..4].copy_from_slice(b"OHDR");
    buf[4] = 2; // version
    buf[5] = csf_flags;
    let mut pos = 6;
    write_chunk_size(&mut buf[pos..], csf_width, effective_size);
    pos += csf_width;
    buf[pos..pos + messages.len()].copy_from_slice(messages);
    pos += effective_size;

    // Jenkins lookup3 checksum per HDF5 spec §IV.A.1.2 (Object Header v2)
    let checksum = consus_compression::Lookup3::compute(&buf[..pos]);
    buf[pos..pos + 4].copy_from_slice(&checksum.to_le_bytes());

    sink.write_at(addr, &buf)?;
    Ok(addr)
}

// ---------------------------------------------------------------------------
// Attribute message encoding
// ---------------------------------------------------------------------------

/// Encode an attribute as a version-3 attribute message (type 0x000C).
///
/// ### Version 3 Layout
///
/// Per HDF5 spec §IV.A.2.m: the Name Size field includes the null terminator.
///
/// | Offset | Size | Field |
/// |--------|------|-------|
/// | 0 | 1 | Version (3) |
/// | 1 | 1 | Flags (0) |
/// | 2 | 2 | Name size (byte count INCLUDING null terminator) |
/// | 4 | 2 | Datatype size |
/// | 6 | 2 | Dataspace size |
/// | 8 | 1 | Encoding (0=ASCII, 1=UTF-8) |
/// | 9 | N+1 | Name bytes (null-terminated) |
/// | var | var | Datatype |
/// | var | var | Dataspace |
/// | var | var | Raw data |
///
/// This is for a file with lengths of 8 bytes, the default.
/// [`encode_attribute_in`] is for any file.
#[cfg(feature = "alloc")]
pub fn encode_attribute(
    name: &str,
    dt: &Datatype,
    shape: &Shape,
    raw_data: &[u8],
) -> Result<Vec<u8>> {
    encode_attribute_in(name, dt, shape, raw_data, &ParseContext::new(8, 8))
}

/// Encode an attribute as [`encode_attribute`] does, with the field sizes of
/// `ctx`.
#[cfg(feature = "alloc")]
pub fn encode_attribute_in(
    name: &str,
    dt: &Datatype,
    shape: &Shape,
    raw_data: &[u8],
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    let name_bytes = name.as_bytes();
    let dt_bytes = encode_datatype(dt)?;
    let ds_bytes = encode_dataspace_in(shape, ctx)?;

    // Detect UTF-8 name (non-ASCII bytes present).
    let encoding: u8 = if name_bytes.iter().any(|&b| b > 0x7F) {
        1
    } else {
        0
    };

    // Per HDF5 spec §IV.A.2.m v3: Name Size includes the null terminator.
    let name_size = name_bytes.len() + 1;
    let total = 9 + name_size + dt_bytes.len() + ds_bytes.len() + raw_data.len();

    let mut buf = vec![0u8; total];
    buf[0] = 3; // version
    buf[1] = 0; // flags
    LittleEndian::write_u16(&mut buf[2..4], name_size as u16);
    LittleEndian::write_u16(&mut buf[4..6], dt_bytes.len() as u16);
    LittleEndian::write_u16(&mut buf[6..8], ds_bytes.len() as u16);
    buf[8] = encoding;

    let mut pos = 9;
    buf[pos..pos + name_bytes.len()].copy_from_slice(name_bytes);
    // buf[pos + name_bytes.len()] = 0; // null terminator (already 0 from vec![0u8; total])
    pos += name_size; // advance past name + null
    buf[pos..pos + dt_bytes.len()].copy_from_slice(&dt_bytes);
    pos += dt_bytes.len();
    buf[pos..pos + ds_bytes.len()].copy_from_slice(&ds_bytes);
    pos += ds_bytes.len();
    buf[pos..pos + raw_data.len()].copy_from_slice(raw_data);

    Ok(buf)
}

// ---------------------------------------------------------------------------
// Recursive group node writer
// ---------------------------------------------------------------------------

/// Write a group node recursively: datasets first, then sub-groups, then the
/// group object header.
///
/// Returns the byte offset of the written group object header.
/// The caller is responsible for recording the returned address in its own
/// link table (root group or parent group).
///
/// ### Write order (depth-first, leaf-first)
///
/// 1. Each dataset in `datasets`: data blocks → object header.
/// 2. Each sub-group in `sub_groups`: recurse into `write_group_node`.
/// 3. Group object header containing LINK messages for all children and
///    ATTRIBUTE messages for `group_attributes`.
#[cfg(feature = "alloc")]
pub(crate) fn write_group_node<W: WriteAt>(
    sink: &mut super::builder::BuilderSink<W>,
    state: &mut WriteState,
    group_attributes: &[(&str, &Datatype, &Shape, &[u8])],
    datasets: &[ChildDatasetSpec<'_>],
    sub_groups: &[ChildGroupSpec<'_>],
) -> Result<u64> {
    let ctx = state.ctx;
    let mut child_links: Vec<(String, u64)> = Vec::with_capacity(datasets.len() + sub_groups.len());

    // Step 1: write each child dataset (data blocks + object header).
    for child in datasets {
        let child_addr = write_dataset(
            sink,
            state,
            child.datatype,
            child.shape,
            child.raw_data,
            &child.dcpl,
            child.attributes,
        )?;
        child_links.push((String::from(child.name), child_addr));
    }

    // Step 2: recursively write each sub-group and record its address.
    for sub in sub_groups {
        let addr = write_group_node(sink, state, sub.attributes, sub.datasets, sub.sub_groups)?;
        child_links.push((String::from(sub.name), addr));
    }

    // Step 3: build group object header messages (LINK_INFO + GROUP_INFO + links + group attributes).
    let mut group_msgs: Vec<(u16, Vec<u8>)> = vec![
        (
            message_types::LINK_INFO,
            encode_link_info(ctx.offset_bytes()),
        ),
        (message_types::GROUP_INFO, encode_group_info()),
    ];

    for (child_name, child_addr) in &child_links {
        group_msgs.push((
            message_types::LINK,
            encode_hard_link(child_name, *child_addr, &ctx)?,
        ));
    }

    for (attr_name, attr_dt, attr_shape, attr_data) in group_attributes {
        group_msgs.push((
            message_types::ATTRIBUTE,
            encode_attribute_in(attr_name, attr_dt, attr_shape, attr_data, &ctx)?,
        ));
    }

    // Step 4: write the group object header and return its address.
    let msg_refs: Vec<(u16, &[u8])> = group_msgs.iter().map(|(t, d)| (*t, d.as_slice())).collect();
    write_object_header_v2(sink, state, &msg_refs)
}
