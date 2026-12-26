//! What leaf and internal nodes have in common.

use super::{
    BTREE_V2_INTERNAL_SIGNATURE, BTREE_V2_LEAF_SIGNATURE, BTreeV2Header, child_count_widths,
    read_variable_width_uint,
};
use crate::{
    address::ParseContext,
    block::{CHECKSUM, PREFIX, verify},
};
use alloc::{format, vec::Vec};
use consus_core::{Error, Result};
use consus_io::ReadAt;
#[cfg(feature = "async")]
use moirai_async::io::AsyncReadAt;

/// A node to read, as its parent or the header describes it.
#[derive(Debug, Clone, Copy)]
pub(super) struct NodeRef {
    pub(super) address: u64,
    pub(super) records: u16,
    /// Levels above the leaves.
    pub(super) depth: u16,
}

impl NodeRef {
    /// The root of the tree.
    ///
    /// # Errors
    ///
    /// [`Error::ResourceLimit`] if the tree has more levels than the budget
    /// allows.
    pub(super) fn root(header: &BTreeV2Header, ctx: &ParseContext) -> Result<Self> {
        ctx.budget
            .descend(header.depth.saturating_sub(1), "b-tree v2 tree depth")?;
        Ok(Self {
            address: header.root_address,
            records: header.root_num_records,
            depth: header.depth,
        })
    }

    /// Bytes of a child pointer, and of the first record count in it.
    fn pointer(self, header: &BTreeV2Header, ctx: &ParseContext) -> (usize, usize) {
        let (count, total) = child_count_widths(header, self.depth, ctx);
        (ctx.offset_bytes() + count + total, count)
    }

    /// Bytes of the node up to and with its checksum.
    ///
    /// The checksum follows the last record or child pointer, and what is after
    /// it in the node is undefined.
    pub(super) fn length(self, header: &BTreeV2Header, ctx: &ParseContext) -> Result<usize> {
        ctx.budget
            .checked_bytes(u64::from(header.node_size), "b-tree v2 node size")?;
        let records = usize::from(self.records);
        let pointers = if self.depth == 0 {
            0
        } else {
            (records + 1) * self.pointer(header, ctx).0
        };
        let used = PREFIX + records * usize::from(header.record_size) + pointers + CHECKSUM;
        if header.record_size == 0 || used as u64 > u64::from(header.node_size) {
            return Err(Error::InvalidFormat {
                message: format!(
                    "b-tree v2 node at offset {:#x} of {} bytes with {records} records of {} bytes",
                    self.address, header.node_size, header.record_size
                ),
            });
        }
        Ok(used)
    }

    /// Read the [`length`](Self::length) bytes of the node.
    pub(super) fn read<R: ReadAt>(
        self,
        source: &R,
        header: &BTreeV2Header,
        ctx: &ParseContext,
    ) -> Result<Vec<u8>> {
        let length = self.length(header, ctx)? as u64;
        consus_io::read_at_bounded(source, self.address, length, &ctx.budget, "b-tree v2 node")
    }

    /// Read the [`length`](Self::length) bytes of the node.
    #[cfg(feature = "async")]
    pub(super) async fn async_read<R: AsyncReadAt>(
        self,
        source: &R,
        header: &BTreeV2Header,
        ctx: &ParseContext,
    ) -> Result<Vec<u8>> {
        let length = self.length(header, ctx)? as u64;
        crate::file::async_reader::read_at_bounded(
            source,
            self.address,
            length,
            &ctx.budget,
            "b-tree v2 node",
        )
        .await
    }

    /// Check the signature, version, record type, and checksum of the bytes that
    /// [`length`](Self::length) covers. Returns the records, and what follows
    /// them.
    pub(super) fn content<'b>(
        self,
        bytes: &'b [u8],
        header: &BTreeV2Header,
    ) -> Result<(&'b [u8], &'b [u8])> {
        let (signature, kind) = if self.depth == 0 {
            (BTREE_V2_LEAF_SIGNATURE, "leaf")
        } else {
            (BTREE_V2_INTERNAL_SIGNATURE, "internal")
        };
        let address = self.address;
        if bytes[..4] != signature {
            return Err(Error::InvalidFormat {
                message: format!(
                    "expected B-tree v2 {kind} signature '{}' at offset {address:#x}, \
                     found {:02x?}",
                    signature.escape_ascii(),
                    &bytes[..4]
                ),
            });
        }
        if bytes[4] != 0 {
            return Err(Error::InvalidFormat {
                message: format!(
                    "unsupported B-tree v2 {kind} node version: {}, expected 0",
                    bytes[4]
                ),
            });
        }
        if bytes[5] != header.record_type {
            return Err(Error::InvalidFormat {
                message: format!(
                    "B-tree v2 {kind} node at offset {address:#x} has records of type {} in a \
                     tree of type {}",
                    bytes[5], header.record_type
                ),
            });
        }
        let body = &verify(bytes, signature)?[PREFIX..];
        Ok(body.split_at(usize::from(self.records) * usize::from(header.record_size)))
    }

    /// The children of an internal node, given the second part of its
    /// [`content`](Self::content).
    pub(super) fn children<'b>(
        self,
        pointers: &'b [u8],
        header: &BTreeV2Header,
        ctx: &'b ParseContext,
    ) -> impl Iterator<Item = Result<Self>> + use<'b> {
        let (length, count) = self.pointer(header, ctx);
        let depth = self.depth.saturating_sub(1);
        // An address, the records in the child, and above the lowest internal
        // level also the records in the child and below.
        pointers.chunks_exact(length).map(move |pointer| {
            let records = read_variable_width_uint(&pointer[ctx.offset_bytes()..], count);
            Ok(Self {
                address: ctx.read_offset(pointer),
                records: u16::try_from(records).map_err(|_| Error::Overflow)?,
                depth,
            })
        })
    }
}
