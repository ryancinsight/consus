//! B-tree v2 internal-node (`BTIN`) child pointers and routing.

use super::{BTreeV2Header, BTreeV2Record, leaf::split_records, node::NodeRef};
use crate::address::ParseContext;
use alloc::vec::Vec;
use consus_core::Result;
use consus_io::ReadAt;
#[cfg(feature = "async")]
use moirai_async::io::AsyncReadAt;

/// Parsed B-tree v2 internal node.
///
/// Contains records and child node pointers for tree traversal.
#[derive(Debug, Clone)]
pub struct BTreeV2InternalNode {
    /// Record type, which is that of the tree header.
    pub record_type: u8,
    /// Records in this internal node.
    pub records: Vec<BTreeV2Record>,
    /// Addresses of child nodes (length = num_records + 1).
    pub child_addresses: Vec<u64>,
    /// Number of records in each child node.
    pub child_num_records: Vec<u16>,
}

impl BTreeV2InternalNode {
    /// Parse a B-tree v2 internal node whose children are leaves.
    ///
    /// Reads the "BTIN" signature, records, and child pointer table. For a node
    /// higher in the tree use [`parse_at_depth`](Self::parse_at_depth): its child
    /// pointers have one more field.
    ///
    /// ## Arguments
    ///
    /// - `source`: I/O source.
    /// - `address`: file address of the internal node.
    /// - `header`: B-tree v2 header (provides record size, node size).
    /// - `num_records`: number of records in this node.
    /// - `ctx`: parsing context for variable-width addresses.
    ///
    /// ## Errors
    ///
    /// Those of [`parse_at_depth`](Self::parse_at_depth).
    pub fn parse<R: ReadAt>(
        source: &R,
        address: u64,
        header: &BTreeV2Header,
        num_records: u16,
        ctx: &ParseContext,
    ) -> Result<Self> {
        Self::parse_at_depth(source, address, header, num_records, 1, ctx)
    }

    /// Parse a B-tree v2 internal node `depth` levels above the leaves.
    ///
    /// The root of a tree is at [`BTreeV2Header::depth`]. Each child pointer of a
    /// node at depth 2 or more also stores the number of records below it. A
    /// depth of 0, which is that of a leaf, is taken as 1.
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`][consus_core::Error::InvalidFormat] if the
    ///   signature is not "BTIN", the version is not 0, the type is not that of
    ///   the tree, or the node has no room for the records and pointers.
    /// - [`Error::Corrupted`][consus_core::Error::Corrupted] if the checksum
    ///   does not match.
    pub fn parse_at_depth<R: ReadAt>(
        source: &R,
        address: u64,
        header: &BTreeV2Header,
        num_records: u16,
        depth: u16,
        ctx: &ParseContext,
    ) -> Result<Self> {
        let node = Self::node(address, num_records, depth);
        Self::decode(node, &node.read(source, header, ctx)?, header, ctx)
    }

    /// Parse a B-tree v2 internal node from an async I/O source.
    ///
    /// See [`parse`](Self::parse).
    #[cfg(feature = "async")]
    pub async fn async_parse<R: AsyncReadAt>(
        source: &R,
        address: u64,
        header: &BTreeV2Header,
        num_records: u16,
        ctx: &ParseContext,
    ) -> Result<Self> {
        Self::async_parse_at_depth(source, address, header, num_records, 1, ctx).await
    }

    /// Parse a B-tree v2 internal node `depth` levels above the leaves from an
    /// async I/O source.
    ///
    /// See [`parse_at_depth`](Self::parse_at_depth).
    #[cfg(feature = "async")]
    pub async fn async_parse_at_depth<R: AsyncReadAt>(
        source: &R,
        address: u64,
        header: &BTreeV2Header,
        num_records: u16,
        depth: u16,
        ctx: &ParseContext,
    ) -> Result<Self> {
        let node = Self::node(address, num_records, depth);
        let bytes = node.async_read(source, header, ctx).await?;
        Self::decode(node, &bytes, header, ctx)
    }

    fn node(address: u64, records: u16, depth: u16) -> NodeRef {
        NodeRef {
            address,
            records,
            depth: depth.max(1),
        }
    }

    fn decode(
        node: NodeRef,
        bytes: &[u8],
        header: &BTreeV2Header,
        ctx: &ParseContext,
    ) -> Result<Self> {
        let (records, pointers) = node.content(bytes, header)?;
        let children = node
            .children(pointers, header, ctx)
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            record_type: header.record_type,
            records: split_records(records, header),
            child_addresses: children.iter().map(|child| child.address).collect(),
            child_num_records: children.iter().map(|child| child.records).collect(),
        })
    }
}
