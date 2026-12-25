//! Variable-width record-count and unsigned-integer decoding helpers.

use super::{BTreeV2Header, MIN_NODE_BYTES};
use crate::address::ParseContext;

/// Bytes that hold every value from 0 to `limit`: `log2(limit) / 8 + 1`.
const fn width_of(limit: u64) -> usize {
    match limit.checked_ilog2() {
        Some(log) => log as usize / 8 + 1,
        None => 1,
    }
}

/// Widths of the two record counts in the child pointers of an internal node
/// `depth` levels above the leaves.
///
/// The first is the count of the child node. It holds the capacity of a leaf,
/// the node with the most records. The second is the count of the child and
/// everything below it. It holds the capacity of that subtree, so it depends on
/// the depth, and it is absent (0) when the children are leaves.
///
/// With `P(d)` the size of a child pointer at depth `d`, an internal node has
/// room for `(node_size - 10 - P(d)) / (record_size + P(d))` records. This is
/// `H5B2__hdr_init` and `H5B2_INT_POINTER_SIZE` of libhdf5.
pub(crate) fn child_count_widths(
    header: &BTreeV2Header,
    depth: u16,
    ctx: &ParseContext,
) -> (usize, usize) {
    let body = u64::from(header.node_size).saturating_sub(MIN_NODE_BYTES as u64);
    let record = u64::from(header.record_size);
    let mut subtree = body.checked_div(record).unwrap_or(0);
    let count = width_of(subtree);
    let mut total = 0;
    for _ in 1..depth {
        let pointer = (ctx.offset_bytes() + count + total) as u64;
        let records = body.saturating_sub(pointer) / (record + pointer);
        subtree = records
            .saturating_add(1)
            .saturating_mul(subtree)
            .saturating_add(records);
        total = width_of(subtree);
    }
    (count, total)
}

/// Read a variable-width unsigned integer (1–8 bytes, little-endian).
pub(crate) fn read_variable_width_uint(buf: &[u8], width: usize) -> u64 {
    let mut value = 0u64;
    for i in 0..width.min(8).min(buf.len()) {
        value |= (buf[i] as u64) << (i * 8);
    }
    value
}
