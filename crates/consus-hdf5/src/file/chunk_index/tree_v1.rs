//! Version 1 B-tree of raw data chunks, the index of layout version 3.
//!
//! ```text
//! TREE  type(1) level(1) entries(2) left(S) right(S)
//!       key[0] child[0] key[1] child[1] ... key[n-1] child[n-1] key[n]
//! key   stored size(4) filter mask(4) element offsets(8 each) 0(8)
//! ```
//!
//! Key `i` describes the chunk at child `i` of a leaf, at level 0. In a node
//! above, child `i` is a node of the next lower level. The nodes have no
//! checksum.

use super::{ChunkRecord, Content, IndexWalk};
use crate::{
    address::ParseContext,
    btree::v1::{BTreeV1Header, BTreeV1Type},
    file::checked_v1_chunk_btree_data_size,
};
use byteorder::{ByteOrder, LittleEndian};
use consus_core::{Error, Result};
use consus_io::SliceReader;

pub(super) fn header_length(ctx: &ParseContext) -> usize {
    BTreeV1Header::header_size(ctx)
}

impl IndexWalk<'_> {
    pub(super) fn tree_v1_node(
        &mut self,
        address: u64,
        level: Option<u8>,
        bytes: &[u8],
    ) -> Result<()> {
        let header = BTreeV1Header::parse(&SliceReader::new(bytes), 0, self.ctx)?;
        if header.node_type != BTreeV1Type::RawDataChunk
            || level.is_some_and(|level| level != header.level)
        {
            return Err(Error::InvalidFormat {
                message: "chunk index B-tree node of another type or level".into(),
            });
        }
        let count = header.entries_used;
        let length = checked_v1_chunk_btree_data_size(self.ctx, self.grid.counts().len(), count)?;
        let start = address
            .checked_add(bytes.len() as u64)
            .ok_or(Error::Overflow)?;
        let level = header.level;
        self.visit(start, length, Content::TreeV1Entries { level, count })
    }

    pub(super) fn tree_v1_entries(&mut self, level: u8, count: u16, bytes: &[u8]) -> Result<()> {
        let offsets = 8 * (self.grid.counts().len() + 1);
        let key = 8 + offsets;
        let entries = bytes
            .chunks_exact(key + self.ctx.offset_bytes())
            .take(count.into());
        if let Some(below) = level.checked_sub(1) {
            let length = header_length(self.ctx);
            for entry in entries.rev() {
                let child = self.ctx.read_offset(&entry[key..]);
                if !self.ctx.is_undefined(child) {
                    let level = Some(below);
                    self.visit(child, length, Content::TreeV1Node { level })?;
                }
            }
            return Ok(());
        }
        for entry in entries {
            let address = self.ctx.read_offset(&entry[key..]);
            if self.ctx.is_undefined(address) {
                continue;
            }
            let cell = self
                .grid
                .cell_at(entry[8..key].chunks_exact(8).map(LittleEndian::read_u64))?;
            self.push_key(ChunkRecord {
                cell,
                address,
                size: LittleEndian::read_u32(entry).into(),
                mask: LittleEndian::read_u32(&entry[4..]),
            })?;
        }
        Ok(())
    }
}
