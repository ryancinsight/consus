//! Managed-object reads.

use super::{FractalHeapHeader, HeapObjects};
use crate::{address::ParseContext, metered::Metered};
use alloc::vec::Vec;
use consus_core::Result;
use consus_io::ReadAt;

/// Read a managed object from a fractal heap.
///
/// Locates and reads the object at the given `offset` and `length` (decoded
/// from a [`FractalHeapId::Managed`][super::FractalHeapId::Managed]).  Handles both the simple case where
/// the root block is a direct block (`root_indirect_rows == 0`) and the
/// general case where the root block is an indirect block.
///
/// # Indirect block traversal
///
/// When `root_indirect_rows > 0` the root block is a fractal heap indirect
/// block (`"FHIB"`).  The offset of the object selects one entry of it, which
/// points to the direct block with the object, or to another indirect block.
///
/// `offset` counts the header of a direct block too:
///
/// ```text
/// 5 (sig + ver)
/// + offset_size               (heap header address)
/// + ⌈max_heap_size_bits / 8⌉  (block offset field)
/// + 4 (if FRHP flags bit 1)   (per-block checksum, stored before data)
/// ```
///
/// # Errors
///
/// - [`Error::InvalidFormat`][consus_core::Error::InvalidFormat] if a block has
///   an invalid signature, or no direct block holds the object.
/// - [`Error::UnsupportedFeature`][consus_core::Error::UnsupportedFeature] if
///   the heap has I/O filters.
/// - Propagates I/O errors from `source.read_at`.
pub fn read_managed_object<R: ReadAt>(
    source: &R,
    header: &FractalHeapHeader,
    offset: u64,
    length: u64,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    let source = Metered::new(source, &ctx.budget, "fractal heap object bytes");
    HeapObjects::new(&source, header.clone(), ctx).managed(offset, length)
}
