//! Readers for the indexes that locate the chunks of a dataset.
//!
//! ```text
//! chunk_index/
//! ├── record            # encoding of one chunk, for readers and writers
//! ├── order             # numbering of the chunks in the two array indexes
//! ├── fixed_array       # fixed dimensions (layout versions 4 and 5)
//! ├── extensible_array  # one unlimited dimension
//! ├── tree_v2           # two or more unlimited dimensions
//! └── tree_v1           # layout version 3
//! ```
//!
//! A single chunk and an implicit index have no structure to read.
//!
//! [`IndexWalk`] does no I/O. It asks for one [`Block`] after another, and the
//! caller reads each and gives the bytes back. The synchronous and asynchronous
//! readers are two short loops around the same decoders.
//!
//! ## Untrusted input
//!
//! Every block has a checksum, which is verified, except the nodes of a version
//! 1 B-tree, which have none. The walk ends on any input: the blocks that it
//! asks for add up to at most [`INDEX_BYTES_FACTOR`] times the byte budget. That
//! bounds a tree that contains itself, and many pointers to one block, and it
//! bounds the memory for the blocks still to read.
//!
//! No chunk comes twice, so a reader decodes at most one chunk for each cell of
//! the grid. The keys of a tree have to increase strictly
//! ([`push_key`](IndexWalk::push_key)). An array has no keys: a chunk is the
//! element with its number, and the walk gives each number to one element, since
//! the blocks and pages of an array cover disjoint ranges wherever their
//! pointers lead.

mod extensible_array;
mod fixed_array;
mod order;
mod record;
mod tree_v1;
mod tree_v2;

pub(crate) use fixed_array::PAGE_BITS;
pub(crate) use record::RecordFormat;

use super::chunk_grid::{ChunkGrid, MAX_RANK};
use crate::{
    address::ParseContext,
    dataset::layout::{ChunkIndex, ChunkedLayout},
};
use alloc::{format, vec::Vec};
use byteorder::{ByteOrder, LittleEndian};
use consus_compression::{Checksum, Lookup3};
use consus_core::{Error, Result};
use order::ArrayOrder;

/// Largest extent of each axis in chunks, or `None` for an unlimited axis.
pub(super) type Limits = [Option<u64>; MAX_RANK];

/// Index bytes that a walk may read, as a multiple of the byte budget.
///
/// The records of the chunks, 32 bytes each, are limited to the budget itself.
/// An index entry is not much larger, and the nodes of a B-tree are at least
/// half full, so an index of allowed size stays below the limit.
const INDEX_BYTES_FACTOR: u64 = 4;

/// Bytes of a checksum.
const CHECKSUM: usize = 4;

/// Signature(4), version(1), and class or type(1), which start each block.
const PREFIX: usize = 6;

/// Storage of one allocated chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ChunkRecord {
    /// Row-major number of the chunk in the grid.
    pub(super) cell: usize,
    pub(super) address: u64,
    /// Bytes in the file.
    pub(super) size: u64,
    pub(super) mask: u32,
}

/// The allocated chunks of a dataset.
pub(super) struct ChunkList {
    pub(super) records: Vec<ChunkRecord>,
    /// Whether every chunk of the grid has a record.
    pub(super) complete: bool,
}

/// What a block is, with what its decoder needs from the blocks above it.
#[derive(Debug, Clone, Copy)]
enum Content {
    TreeV1Node {
        /// Level that the parent implies. The root may have any.
        level: Option<u8>,
    },
    TreeV1Entries {
        level: u8,
        count: u16,
    },
    TreeV2Header,
    TreeV2Node(tree_v2::Node),
    /// A record of an internal node, which comes between two of its children.
    TreeV2Record(ChunkRecord),
    FixedHeader,
    FixedBlock(fixed_array::Array),
    FixedPage {
        array: fixed_array::Array,
        first: u64,
    },
    ExtensibleHeader,
    ExtensibleIndex(extensible_array::Array),
    ExtensibleSuper {
        array: extensible_array::Array,
        level: extensible_array::Level,
    },
    ExtensibleData {
        array: extensible_array::Array,
        first: u64,
    },
    ExtensiblePage {
        array: extensible_array::Array,
        first: u64,
    },
}

/// A part of the index to read.
#[derive(Debug, Clone, Copy)]
pub(super) struct Block {
    pub(super) address: u64,
    /// Never above the byte budget.
    pub(super) length: usize,
    content: Content,
}

/// The walk over the index of one dataset.
pub(super) struct IndexWalk<'a> {
    ctx: &'a ParseContext,
    grid: &'a ChunkGrid,
    order: ArrayOrder,
    /// Address of the header of an array index, which its blocks repeat.
    root: u64,
    /// Blocks still to read. The next one is the last, so that chunks come in
    /// the order of the index.
    pending: Vec<Block>,
    unread: u64,
    records: Vec<ChunkRecord>,
    /// Cell of the last key of a tree.
    last_key: Option<usize>,
}

impl<'a> IndexWalk<'a> {
    /// Start at the index that `layout` names.
    pub(super) fn new(
        layout: &ChunkedLayout,
        grid: &'a ChunkGrid,
        limits: &Limits,
        ctx: &'a ParseContext,
    ) -> Result<Self> {
        let mut walk = Self {
            ctx,
            grid,
            order: ArrayOrder::none(),
            root: layout.address,
            pending: Vec::new(),
            unread: (ctx.budget.max_alloc_bytes as u64).saturating_mul(INDEX_BYTES_FACTOR),
            records: Vec::new(),
            last_key: None,
        };
        // An index is created with the first chunk.
        if grid.cells == 0 || ctx.is_undefined(layout.address) {
            return Ok(walk);
        }
        let (length, content) = match layout.index {
            ChunkIndex::BTreeV1 => (
                tree_v1::header_length(ctx),
                Content::TreeV1Node { level: None },
            ),
            ChunkIndex::BTreeV2 => (tree_v2::header_length(ctx), Content::TreeV2Header),
            ChunkIndex::FixedArray => {
                walk.order = ArrayOrder::fixed(grid, limits)?;
                (fixed_array::header_length(ctx), Content::FixedHeader)
            }
            ChunkIndex::ExtensibleArray => {
                walk.order = ArrayOrder::extensible(grid, limits)?;
                (
                    extensible_array::header_length(ctx),
                    Content::ExtensibleHeader,
                )
            }
            ChunkIndex::Implicit => {
                walk.implicit(limits)?;
                return Ok(walk);
            }
            ChunkIndex::Single { filtered } => {
                if grid.cells != 1 {
                    return Err(Error::InvalidFormat {
                        message: format!("single chunk index for {} chunks", grid.cells),
                    });
                }
                let (size, mask) = filtered.unzip();
                walk.record(0, layout.address, size, mask.unwrap_or(0))?;
                return Ok(walk);
            }
        };
        walk.visit(layout.address, length, content)?;
        Ok(walk)
    }

    /// The next block to read, or `None` at the end of the index.
    pub(super) fn next_block(&mut self) -> Result<Option<Block>> {
        while let Some(block) = self.pending.pop() {
            if let Content::TreeV2Record(record) = block.content {
                self.push_key(record)?;
            } else {
                return Ok(Some(block));
            }
        }
        Ok(None)
    }

    /// Decode `bytes`, the content of `block`.
    pub(super) fn accept(&mut self, block: &Block, bytes: &[u8]) -> Result<()> {
        match block.content {
            Content::TreeV1Node { level } => self.tree_v1_node(block.address, level, bytes),
            Content::TreeV1Entries { level, count } => self.tree_v1_entries(level, count, bytes),
            Content::TreeV2Header => self.tree_v2_header(block.address, bytes),
            Content::TreeV2Node(node) => self.tree_v2_node(node, bytes),
            Content::TreeV2Record(record) => self.push_key(record),
            Content::FixedHeader => self.fixed_header(bytes),
            Content::FixedBlock(array) => self.fixed_block(array, block.address, bytes),
            Content::FixedPage { array, first } => self.fixed_page(array, first, bytes),
            Content::ExtensibleHeader => self.extensible_header(bytes),
            Content::ExtensibleIndex(array) => self.extensible_index(array, bytes),
            Content::ExtensibleSuper { array, level } => self.extensible_super(array, level, bytes),
            Content::ExtensibleData { array, first } => self.extensible_data(array, first, bytes),
            Content::ExtensiblePage { array, first } => self.extensible_page(array, first, bytes),
        }
    }

    /// The chunks, once [`next_block`](Self::next_block) has returned `None`.
    pub(super) fn finish(self) -> ChunkList {
        ChunkList {
            complete: self.records.len() == self.grid.cells,
            records: self.records,
        }
    }

    /// Ask for a block after those already asked for in this step are read.
    fn visit(&mut self, address: u64, length: usize, content: Content) -> Result<()> {
        self.ctx
            .budget
            .checked_bytes(length as u64, "chunk index block")?;
        // The charge covers the memory for the block here as well.
        let charge = length.max(size_of::<Block>()) as u64;
        self.unread = self
            .unread
            .checked_sub(charge)
            .ok_or(Error::ResourceLimit {
                what: "chunk index bytes",
                requested: charge,
                limit: self.unread,
            })?;
        reserve(&mut self.pending)?;
        self.pending.push(Block {
            address,
            length,
            content,
        });
        Ok(())
    }

    /// Record a chunk. One without an address is not allocated.
    fn record(&mut self, cell: usize, address: u64, size: Option<u64>, mask: u32) -> Result<()> {
        if self.ctx.is_undefined(address) {
            return Ok(());
        }
        self.push(ChunkRecord {
            cell,
            address,
            size: size.unwrap_or(self.grid.bytes as u64),
            mask,
        })
    }

    fn push(&mut self, record: ChunkRecord) -> Result<()> {
        self.ctx.budget.checked_elements(
            self.records.len() as u64 + 1,
            size_of::<ChunkRecord>(),
            "chunk index entries",
        )?;
        reserve(&mut self.records)?;
        self.records.push(record);
        Ok(())
    }

    /// Record a chunk of a tree.
    ///
    /// Both B-trees order their keys by the grid coordinate, the first axis
    /// first, and have each coordinate once: `H5D__btree_cmp2`, `H5D__btree_cmp3`
    /// and `H5D__bt2_compare` are all `H5VM_vector_cmp_u` on the coordinates. That
    /// is the order of the cells. In a tree with shared nodes a key repeats, and
    /// each repetition would cost a decoding of the chunk.
    fn push_key(&mut self, record: ChunkRecord) -> Result<()> {
        if self.last_key.is_some_and(|last| last >= record.cell) {
            return Err(Error::InvalidFormat {
                message: "chunk index B-tree keys do not increase".into(),
            });
        }
        self.last_key = Some(record.cell);
        if self.ctx.is_undefined(record.address) {
            return Ok(());
        }
        self.push(record)
    }

    /// Record the elements of an array index from number `first` on. Elements
    /// outside the current extent of the dataset are not chunks of it.
    fn elements(&mut self, format: RecordFormat, first: u64, elements: &[u8]) -> Result<()> {
        for (index, element) in (first..).zip(elements.chunks_exact(format.length())) {
            let (address, size, mask) = format.decode(self.ctx, element);
            if self.ctx.is_undefined(address) {
                continue;
            }
            if let Some(cell) = self.order.cell(self.grid, index) {
                self.record(cell, address, size, mask)?;
            }
        }
        Ok(())
    }

    /// Record the chunks of an implicit index: all of them, one after another.
    fn implicit(&mut self, limits: &Limits) -> Result<()> {
        let order = ArrayOrder::fixed(self.grid, limits)?;
        for cell in 0..self.grid.cells {
            let address = order
                .index(self.grid, cell)
                .and_then(|index| index.checked_mul(self.grid.bytes as u64))
                .and_then(|offset| offset.checked_add(self.root))
                .ok_or(Error::Overflow)?;
            self.record(cell, address, None, 0)?;
        }
        Ok(())
    }

    /// The content of an array block after the address of the array header.
    fn array_block<'b>(
        &self,
        bytes: &'b [u8],
        signature: [u8; 4],
        filtered: bool,
    ) -> Result<&'b [u8]> {
        let (class, body) = checked(bytes, signature)?;
        let (header, body) = body.split_at(self.ctx.offset_bytes());
        if class != u8::from(filtered) || self.ctx.read_offset(header) != self.root {
            return Err(Error::InvalidFormat {
                message: format!("{} block of another array", signature.escape_ascii()),
            });
        }
        Ok(body)
    }
}

/// Make room for one more element.
fn reserve<T>(items: &mut Vec<T>) -> Result<()> {
    items.try_reserve(1).map_err(|_| Error::ResourceLimit {
        what: "chunk index memory",
        requested: items.len() as u64 + 1,
        limit: items.len() as u64,
    })
}

/// Verify the signature, version 0, and checksum of a block. Returns its class
/// or type byte, and what is between that and the checksum.
///
/// `bytes` has room for at least the prefix and the checksum.
fn checked(bytes: &[u8], signature: [u8; 4]) -> Result<(u8, &[u8])> {
    let content = verify(bytes, signature)?;
    if content[..4] != signature || content[4] != 0 {
        return Err(Error::InvalidFormat {
            message: format!(
                "expected {} version 0, found {:02x?}",
                signature.escape_ascii(),
                &content[..5]
            ),
        });
    }
    Ok((content[5], &content[PREFIX..]))
}

/// Verify the lookup3 checksum in the last four bytes, and remove it.
fn verify(bytes: &[u8], signature: [u8; 4]) -> Result<&[u8]> {
    let (content, checksum) = bytes.split_at(bytes.len() - CHECKSUM);
    let (stored, computed) = (LittleEndian::read_u32(checksum), Lookup3::compute(content));
    if stored != computed {
        return Err(Error::Corrupted {
            message: format!(
                "{} checksum mismatch: stored {stored:#010x}, computed {computed:#010x}",
                signature.escape_ascii()
            ),
        });
    }
    Ok(content)
}

/// Whether bit `index` of a page bitmap is set. The first bit is the high bit
/// of the first byte.
fn bit(bitmap: &[u8], index: usize) -> bool {
    bitmap[index / 8] >> (7 - index % 8) & 1 != 0
}

#[cfg(test)]
mod tests;
