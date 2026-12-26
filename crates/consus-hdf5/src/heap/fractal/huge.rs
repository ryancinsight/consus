//! Huge objects, which have storage of their own.

use super::{FractalHeapHeader, HeapObjects, read_uint_le};
use crate::{
    address::ParseContext,
    btree::v2::{BTreeV2Header, find_huge_object_record},
    constants::UNDEFINED_ADDRESS,
    metered::Metered,
};
use alloc::{format, vec::Vec};
use consus_core::{Error, Result};
use consus_io::ReadAt;

/// Read a HUGE object from a fractal heap.
///
/// HUGE objects are stored outside the managed address space. An ID with room
/// for the address and the length of an object holds both. Otherwise it holds
/// the key of the object in a v2 B-tree, whose records have the two
/// (`H5HF__huge_init`). `btree_key` is that of
/// [`FractalHeapId::Huge`][super::FractalHeapId::Huge], which covers either.
///
/// ## Arguments
///
/// - `source`: I/O source.
/// - `header`: Parsed fractal heap header.
/// - `btree_key`: The key from `FractalHeapId::Huge`.
/// - `ctx`: Parse context.
///
/// ## Errors
///
/// - [`Error::UnsupportedFeature`] if the heap has I/O filters, or if the
///   address and length in an ID need more than the 8 bytes of `btree_key`.
/// - [`Error::InvalidFormat`] if the B-tree has no such object.
/// - Propagates errors from the B-tree search and the read.
pub fn read_huge_object<R: ReadAt>(
    source: &R,
    header: &FractalHeapHeader,
    btree_key: u64,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    let key = btree_key.to_le_bytes();
    if is_direct(header, ctx) && ctx.offset_bytes() + ctx.length_bytes() > key.len() {
        return Err(Error::UnsupportedFeature {
            feature: format!(
                "huge object by a key of {} bytes, whose ID holds {} bytes",
                key.len(),
                ctx.offset_bytes() + ctx.length_bytes()
            ),
        });
    }
    let source = Metered::new(source, &ctx.budget, "fractal heap object bytes");
    HeapObjects::new(&source, header.clone(), ctx).huge(&key)
}

/// Whether the IDs of huge objects hold their addresses and lengths.
pub(super) fn is_direct(header: &FractalHeapHeader, ctx: &ParseContext) -> bool {
    ctx.offset_bytes() + ctx.length_bytes() < usize::from(header.heap_id_length)
}

/// The address and length in the ID of a huge object.
pub(super) fn direct_location(key: &[u8], ctx: &ParseContext) -> Result<(u64, u64)> {
    let offset_bytes = ctx.offset_bytes();
    if key.len() < offset_bytes + ctx.length_bytes() {
        return Err(Error::InvalidFormat {
            message: "huge heap ID too short".into(),
        });
    }
    Ok((ctx.read_offset(key), ctx.read_length(&key[offset_bytes..])))
}

/// Read the header of the B-tree with the huge objects of a heap.
pub(super) fn open_index<R: ReadAt>(
    source: &R,
    header: &FractalHeapHeader,
    ctx: &ParseContext,
) -> Result<BTreeV2Header> {
    let address = header.huge_object_btree_address;
    if address == UNDEFINED_ADDRESS {
        return Err(Error::InvalidFormat {
            message: "huge object B-tree address is undefined".into(),
        });
    }
    BTreeV2Header::parse(source, address, ctx)
}

/// The address and length of the huge object with a key in the B-tree.
pub(super) fn indexed_location<R: ReadAt>(
    source: &R,
    index: &BTreeV2Header,
    key: &[u8],
    ctx: &ParseContext,
) -> Result<(u64, u64)> {
    let key = read_uint_le(key, key.len().min(8));
    find_huge_object_record(source, index.root_address, index, key, ctx)?
        .map(|location| (location.address, location.length))
        .ok_or_else(|| Error::InvalidFormat {
            message: format!("huge object {key} not found in B-tree"),
        })
}
