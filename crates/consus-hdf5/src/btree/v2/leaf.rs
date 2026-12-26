//! B-tree v2 leaf-node (`BTLF`) record and node parsing.

use super::{BTreeV2Header, node::NodeRef};
use crate::address::ParseContext;
use alloc::vec::Vec;
use consus_core::Result;
use consus_io::ReadAt;
#[cfg(feature = "async")]
use moirai_async::io::AsyncReadAt;

/// A raw record extracted from a B-tree v2 leaf or internal node.
///
/// The interpretation of the record bytes depends on the B-tree's
/// `record_type`. Callers must decode the bytes according to the
/// applicable record schema.
#[derive(Debug, Clone)]
pub struct BTreeV2Record {
    /// Raw record bytes (length = `BTreeV2Header::record_size`).
    pub data: Vec<u8>,
}

/// The records in `bytes`.
pub(super) fn split_records(bytes: &[u8], header: &BTreeV2Header) -> Vec<BTreeV2Record> {
    bytes
        .chunks_exact(usize::from(header.record_size))
        .map(|record| BTreeV2Record {
            data: record.to_vec(),
        })
        .collect()
}

/// Parsed B-tree v2 leaf node.
///
/// Contains the raw records stored in the leaf. The record format
/// depends on the B-tree's record type.
#[derive(Debug, Clone)]
pub struct BTreeV2LeafNode {
    /// Record type, which is that of the tree header.
    pub record_type: u8,
    /// Records in this leaf.
    pub records: Vec<BTreeV2Record>,
}

impl BTreeV2LeafNode {
    /// Parse a B-tree v2 leaf node at the given address.
    ///
    /// Reads the "BTLF" signature, version, type, and `num_records`
    /// records of `record_size` bytes each, and verifies the checksum after
    /// them.
    ///
    /// ## Arguments
    ///
    /// - `source`: I/O source.
    /// - `address`: file address of the leaf node.
    /// - `header`: the B-tree v2 header (provides record size and node size).
    /// - `num_records`: number of records in this leaf node.
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`][consus_core::Error::InvalidFormat] if the
    ///   signature is not "BTLF", the version is not 0, the type is not that of
    ///   the tree, or the node has no room for the records.
    /// - [`Error::Corrupted`][consus_core::Error::Corrupted] if the checksum
    ///   does not match.
    pub fn parse<R: ReadAt>(
        source: &R,
        address: u64,
        header: &BTreeV2Header,
        num_records: u16,
        ctx: &ParseContext,
    ) -> Result<Self> {
        let node = Self::node(address, num_records);
        Self::decode(node, &node.read(source, header, ctx)?, header)
    }

    /// Parse a B-tree v2 leaf node from an async I/O source.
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
        let node = Self::node(address, num_records);
        Self::decode(node, &node.async_read(source, header, ctx).await?, header)
    }

    const fn node(address: u64, records: u16) -> NodeRef {
        NodeRef {
            address,
            records,
            depth: 0,
        }
    }

    fn decode(node: NodeRef, bytes: &[u8], header: &BTreeV2Header) -> Result<Self> {
        let (records, _) = node.content(bytes, header)?;
        Ok(Self {
            record_type: header.record_type,
            records: split_records(records, header),
        })
    }
}
