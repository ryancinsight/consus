//! Version 2 B-tree: the chunks of a dataset with several unlimited dimensions.
//!
//! ```text
//! BTHD    type(1) node size(4) record size(2) depth(2) split(1) merge(1)
//!         root(S) records in root(2) records in tree(L)
//! BTLF    type(1) records
//! BTIN    type(1) records, child pointers
//! record  address(S) [stored size, filter mask(4)] grid coordinates(8 each)
//! ```
//!
//! Type 10 is the unfiltered record and type 11 the filtered one. The checksum
//! of a node follows its last used byte, and the rest of the node is undefined.

use super::{CHECKSUM, ChunkRecord, Content, IndexWalk, PREFIX, RecordFormat, checked};
use crate::{
    address::ParseContext,
    btree::v2::{
        BTREE_V2_INTERNAL_SIGNATURE, BTREE_V2_LEAF_SIGNATURE, BTREE_V2_SIGNATURE, BTreeV2Header,
        child_count_widths, read_variable_width_uint, record_type,
    },
    constants::UNDEFINED_ADDRESS,
};
use alloc::vec::Vec;
use byteorder::{ByteOrder, LittleEndian};
use consus_core::{Error, Result};

/// A node, with the fields of the header that its decoder needs.
#[derive(Debug, Clone, Copy)]
pub(super) struct Node {
    format: RecordFormat,
    record_type: u8,
    /// Bytes that each node has in the file.
    size: u32,
    record_size: u16,
    /// Levels above the leaves.
    depth: u16,
    records: u16,
}

pub(super) const fn header_length(ctx: &ParseContext) -> usize {
    BTreeV2Header::encoded_len(ctx)
}

impl IndexWalk<'_> {
    pub(super) fn tree_v2_header(&mut self, address: u64, bytes: &[u8]) -> Result<()> {
        checked(bytes, BTREE_V2_SIGNATURE)?;
        let header = BTreeV2Header::decode(bytes, address, self.ctx)?;
        let filtered = match header.record_type {
            record_type::CHUNK_V4_NON_FILTERED => false,
            record_type::CHUNK_V4_FILTERED => true,
            other => {
                return Err(Error::InvalidFormat {
                    message: alloc::format!("chunk index B-tree with records of type {other}"),
                });
            }
        };
        // The rank is that of the dataset. The rest of the record says how wide
        // the stored size is.
        let coordinates = 8 * self.grid.counts().len();
        let prefix = usize::from(header.record_size).saturating_sub(coordinates);
        let format = RecordFormat::of_length(self.ctx, filtered, prefix)?;
        self.ctx
            .budget
            .descend(header.depth.saturating_sub(1), "chunk index B-tree depth")?;
        self.tree_v2_child(
            header.root_address,
            Node {
                format,
                record_type: header.record_type,
                size: header.node_size,
                record_size: header.record_size,
                depth: header.depth,
                records: header.root_num_records,
            },
        )
    }

    fn tree_v2_child(&mut self, address: u64, node: Node) -> Result<()> {
        if address == UNDEFINED_ADDRESS || (node.depth == 0 && node.records == 0) {
            return Ok(());
        }
        // Read what the records use, not the whole node.
        let length = self.tree_v2_used(node)?;
        self.visit(address, length, Content::TreeV2Node(node))
    }

    /// Bytes of a node up to and with its checksum.
    fn tree_v2_used(&self, node: Node) -> Result<usize> {
        let records = usize::from(node.records);
        let pointers = if node.depth == 0 {
            0
        } else {
            (records + 1) * self.tree_v2_pointer(node).0
        };
        let used = PREFIX + records * usize::from(node.record_size) + pointers + CHECKSUM;
        if used as u64 > u64::from(node.size) {
            return Err(Error::InvalidFormat {
                message: alloc::format!(
                    "chunk index B-tree node of {} bytes with {records} records",
                    node.size
                ),
            });
        }
        Ok(used)
    }

    /// Bytes of a child pointer, and of its first record count.
    fn tree_v2_pointer(&self, node: Node) -> (usize, usize) {
        let header = BTreeV2Header {
            record_type: node.record_type,
            node_size: node.size,
            record_size: node.record_size,
            depth: node.depth,
            split_percent: 0,
            merge_percent: 0,
            root_address: 0,
            root_num_records: 0,
            total_records: 0,
        };
        let (count, total) = child_count_widths(&header, node.depth, self.ctx);
        (self.ctx.offset_bytes() + count + total, count)
    }

    pub(super) fn tree_v2_node(&mut self, node: Node, bytes: &[u8]) -> Result<()> {
        let signature = if node.depth == 0 {
            BTREE_V2_LEAF_SIGNATURE
        } else {
            BTREE_V2_INTERNAL_SIGNATURE
        };
        let (record_type, body) = checked(bytes, signature)?;
        if record_type != node.record_type {
            return Err(Error::InvalidFormat {
                message: "chunk index B-tree node of another type".into(),
            });
        }
        let record_size = usize::from(node.record_size);
        let (records, pointers) = body.split_at(usize::from(node.records) * record_size);
        let records = records.chunks_exact(record_size);
        let Some(depth) = node.depth.checked_sub(1) else {
            for record in records {
                let record = self.tree_v2_record(node, record)?;
                self.push_key(record)?;
            }
            return Ok(());
        };

        // In order: child 0, record 0, child 1, record 1, ..., child n. The last
        // one asked for comes first.
        let (pointer, count) = self.tree_v2_pointer(node);
        let records = records
            .map(|record| self.tree_v2_record(node, record))
            .collect::<Result<Vec<_>>>()?;
        let mut records = records.into_iter().rev();
        for pointer in pointers.chunks_exact(pointer).rev() {
            let child = read_variable_width_uint(&pointer[self.ctx.offset_bytes()..], count);
            let child = Node {
                depth,
                records: u16::try_from(child).map_err(|_| Error::Overflow)?,
                ..node
            };
            self.tree_v2_child(self.ctx.read_offset(pointer), child)?;
            if let Some(record) = records.next() {
                self.visit(0, 0, Content::TreeV2Record(record))?;
            }
        }
        Ok(())
    }

    fn tree_v2_record(&self, node: Node, record: &[u8]) -> Result<ChunkRecord> {
        let (element, coordinates) = record.split_at(node.format.length());
        let cell = self
            .grid
            .cell(coordinates.chunks_exact(8).map(LittleEndian::read_u64))?;
        let (address, size, mask) = node.format.decode(self.ctx, element);
        Ok(ChunkRecord {
            cell,
            address,
            size: size.unwrap_or(self.grid.bytes as u64),
            mask,
        })
    }
}
