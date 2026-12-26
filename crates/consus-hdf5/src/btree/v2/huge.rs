//! The B-tree v2 that locates the huge objects of a fractal heap.

use super::{BTreeV2Header, node::NodeRef, record_type};
use crate::{address::ParseContext, constants::UNDEFINED_ADDRESS};
use alloc::{format, string::String};
use consus_core::{Error, Result};
use consus_io::ReadAt;

/// Location of a HUGE object in the file: direct address and length.
///
/// Extracted from a type-1 B-tree v2 record in the fractal heap's
/// HUGE object B-tree. The record layout is:
/// | Offset | Size | Field                  |
/// |--------|------|------------------------|
/// | 0      | O    | File address           |
/// | O      | L    | Object length          |
/// | O+L    | L    | Object key             |
///
/// where O = offset_size and L = length_size from the parse context.
#[derive(Debug, Clone)]
pub struct HugeObjectLocation {
    /// File address of the HUGE object data.
    pub address: u64,
    /// Size of the object data in bytes.
    pub length: u64,
    /// B-tree key (heap ID) for this object.
    pub object_key: u64,
}

/// Find a HUGE object record in the fractal heap's v2 B-tree by key.
///
/// The heap IDs of huge objects hold a key if they have no room for the address
/// and length of the object.
///
/// ## Arguments
///
/// - `source`: I/O source (ReadAt).
/// - `_btree_address`: Address of the v2 B-tree, which is not needed.
/// - `btree_header`: The already-parsed B-tree header.
/// - `key`: The B-tree key to search for (from the heap ID's `btree_key`).
/// - `ctx`: Parse context (for variable-width address/length fields).
///
/// ## Returns
///
/// - `Ok(Some(HugeObjectLocation))` if the record is found.
/// - `Ok(None)` if no record with the given key exists.
///
/// ## Errors
///
/// - [`Error::UnsupportedFeature`] if the records are of filtered objects.
/// - [`Error::InvalidFormat`] if the B-tree has other records.
/// - Propagates errors from reading the nodes.
pub fn find_huge_object_record<R: ReadAt>(
    source: &R,
    _btree_address: u64,
    btree_header: &BTreeV2Header,
    key: u64,
    ctx: &ParseContext,
) -> Result<Option<HugeObjectLocation>> {
    match btree_header.record_type {
        record_type::HUGE_INDIRECT => {}
        record_type::HUGE_INDIRECT_FILTERED => {
            return Err(Error::UnsupportedFeature {
                feature: String::from("filtered huge fractal heap objects"),
            });
        }
        other => {
            return Err(Error::InvalidFormat {
                message: format!("huge object B-tree with records of type {other}"),
            });
        }
    }
    let (offset_bytes, length_bytes) = (ctx.offset_bytes(), ctx.length_bytes());
    let size = offset_bytes + 2 * length_bytes;
    if usize::from(btree_header.record_size) != size {
        return Err(Error::InvalidFormat {
            message: format!(
                "huge object B-tree with records of {} bytes, not {size}",
                btree_header.record_size
            ),
        });
    }
    if btree_header.root_address == UNDEFINED_ADDRESS {
        return Ok(None);
    }

    // Each step goes to a child, one level lower. The keys increase.
    let mut node = NodeRef::root(btree_header, ctx)?;
    loop {
        let bytes = node.read(source, btree_header, ctx)?;
        let (records, pointers) = node.content(&bytes, btree_header)?;
        let mut position = 0;
        for record in records.chunks_exact(size) {
            let object_key = ctx.read_length(&record[offset_bytes + length_bytes..]);
            if object_key == key {
                return Ok(Some(HugeObjectLocation {
                    address: ctx.read_offset(record),
                    length: ctx.read_length(&record[offset_bytes..]),
                    object_key,
                }));
            }
            if object_key > key {
                break;
            }
            position += 1;
        }
        if node.depth == 0 {
            return Ok(None);
        }
        // A node has one child more than records.
        node = node
            .children(pointers, btree_header, ctx)
            .nth(position)
            .ok_or(Error::Overflow)??;
    }
}
