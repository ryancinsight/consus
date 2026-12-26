//! Extensible array: the chunks of a dataset with one unlimited dimension.
//!
//! ```text
//! EAHD  class(1) element size(1) max bits(1) index elements(1) min elements(1)
//!       min pointers(1) page bits(1) statistics(6 L) index block(S)
//! EAIB  class(1) header(S) elements, data blocks(S each), super blocks(S each)
//! EASB  class(1) header(S) offset(B) page bitmap, data blocks(S each)
//! EADB  class(1) header(S) offset(B) elements              up to 2^page bits
//! EADB  class(1) header(S) offset(B)                       more than that
//!       pages of 2^page bits elements, each with a checksum
//! ```
//!
//! `B` is `max bits` in whole bytes. After the elements in the index block come
//! levels 0, 1, 2 and so on, so that an element is found in at most three steps
//! while the array grows by appending. Level `u` has `2^(u / 2)` data blocks of
//! `min elements * 2^((u + 1) / 2)` elements, with integer division. The index
//! block points to the data blocks of the first `2 log2(min pointers)` levels,
//! and to one super block for each later level.

use super::{CHECKSUM, Content, IndexWalk, PREFIX, RecordFormat, bit, checked, verify};
use crate::{address::ParseContext, constants::UNDEFINED_ADDRESS};
use consus_core::{Error, Result};

const HEADER: [u8; 4] = *b"EAHD";
const INDEX_BLOCK: [u8; 4] = *b"EAIB";
const SUPER_BLOCK: [u8; 4] = *b"EASB";
const DATA_BLOCK: [u8; 4] = *b"EADB";

/// The fields of the header.
#[derive(Debug, Clone, Copy)]
pub(super) struct Array {
    format: RecordFormat,
    filtered: bool,
    max_bits: u8,
    /// Elements in the index block.
    index_elements: u8,
    /// Elements in a data block of level 0, a power of two.
    min_elements: u8,
    /// Data blocks of the index block at least, a power of two.
    min_pointers: u8,
    page_bits: u8,
}

/// One level of data blocks.
#[derive(Debug, Clone, Copy)]
pub(super) struct Level {
    /// Number of the first element.
    first: u64,
    /// Data blocks.
    blocks: u64,
    /// Elements in a data block.
    elements: u64,
}

pub(super) const fn header_length(ctx: &ParseContext) -> usize {
    PREFIX + 6 + 6 * ctx.length_bytes() + ctx.offset_bytes() + CHECKSUM
}

impl Array {
    /// Levels, and how many of them the index block has the data blocks of.
    fn levels(self) -> (u32, u32) {
        (
            1 + u32::from(self.max_bits) - self.min_elements.ilog2(),
            2 * self.min_pointers.ilog2(),
        )
    }

    /// The levels in order. The header has at most 64 bits of elements, so the
    /// shifts are at most 32, and the last level ends the array.
    fn level(self) -> impl Iterator<Item = Level> {
        let mut first = u64::from(self.index_elements);
        (0..self.levels().0).map(move |number| {
            let level = Level {
                first,
                blocks: 1 << (number / 2),
                elements: u64::from(self.min_elements) << number.div_ceil(2),
            };
            first = first.saturating_add(level.blocks.saturating_mul(level.elements));
            level
        })
    }

    /// Pages in a data block, or 0 if it is not paged.
    fn pages(self, level: Level) -> u64 {
        let pages = level.elements >> self.page_bits;
        if pages > 1 { pages } else { 0 }
    }

    /// Bytes of an element number.
    const fn offset_bytes(self) -> usize {
        (self.max_bits as usize).div_ceil(8)
    }

    /// Bytes of a data block without its elements.
    const fn data_prefix(self, ctx: &ParseContext) -> usize {
        PREFIX + ctx.offset_bytes() + self.offset_bytes() + CHECKSUM
    }

    /// Bytes of `count` elements.
    fn bytes(self, count: u64) -> Result<usize> {
        size(count, self.format.length())
    }
}

/// `count * width` as a size.
fn size(count: u64, width: usize) -> Result<usize> {
    usize::try_from(count)
        .ok()
        .and_then(|count| count.checked_mul(width))
        .ok_or(Error::Overflow)
}

impl IndexWalk<'_> {
    pub(super) fn extensible_header(&mut self, bytes: &[u8]) -> Result<()> {
        let (class, body) = checked(bytes, HEADER)?;
        let &[
            element,
            max_bits,
            index_elements,
            min_elements,
            min_pointers,
            page_bits,
            ref rest @ ..,
        ] = body
        else {
            return Err(invalid());
        };
        let filtered = class == 1;
        let array = Array {
            format: RecordFormat::of_length(self.ctx, filtered, usize::from(element))?,
            filtered,
            max_bits,
            index_elements,
            min_elements,
            min_pointers,
            page_bits,
        };
        // The conditions of `H5EA__hdr_create`. The last two keep the data
        // blocks of the index block unpaged.
        let valid = class <= 1
            && (1..=64).contains(&max_bits)
            && min_elements.is_power_of_two()
            && min_elements.ilog2() <= u32::from(max_bits)
            && min_pointers.is_power_of_two()
            && min_pointers >= 2
            && page_bits <= max_bits
            && array.levels().1 <= array.levels().0
            && array
                .level()
                .take(array.levels().1 as usize)
                .all(|level| level.elements.checked_shr(page_bits.into()).unwrap_or(0) <= 1);
        if !valid || page_bits >= 64 {
            return Err(invalid());
        }

        let address = self.ctx.read_offset(&rest[6 * self.ctx.length_bytes()..]);
        if address == UNDEFINED_ADDRESS {
            return Ok(());
        }
        // At most 255 elements, 254 data blocks and 65 super blocks.
        let (levels, direct) = array.levels();
        let pointers = 2 * (usize::from(min_pointers) - 1) + (levels - direct) as usize;
        let length = PREFIX
            + self.ctx.offset_bytes()
            + usize::from(index_elements) * array.format.length()
            + pointers * self.ctx.offset_bytes()
            + CHECKSUM;
        self.visit(address, length, Content::ExtensibleIndex(array))
    }

    pub(super) fn extensible_index(&mut self, array: Array, bytes: &[u8]) -> Result<()> {
        let body = self.array_block(bytes, INDEX_BLOCK, array.filtered)?;
        let (elements, pointers) = body.split_at(array.bytes(array.index_elements.into())?);
        self.elements(array.format, 0, elements)?;

        let direct = array.levels().1 as usize;
        let split = 2 * (usize::from(array.min_pointers) - 1) * self.ctx.offset_bytes();
        let (blocks, supers) = pointers.split_at(split);
        // The last block asked for is read first: ask in reverse order.
        let supers = supers.chunks_exact(self.ctx.offset_bytes());
        for (level, pointer) in array
            .level()
            .skip(direct)
            .zip(supers)
            .take_while(|(level, _)| level.first < self.order.end)
            .collect::<alloc::vec::Vec<_>>()
            .into_iter()
            .rev()
        {
            let address = self.ctx.read_offset(pointer);
            if address == UNDEFINED_ADDRESS {
                continue;
            }
            let length = self
                .bitmap_bytes(array, level)?
                .checked_add(size(level.blocks, self.ctx.offset_bytes())?)
                .and_then(|length| length.checked_add(array.data_prefix(self.ctx)))
                .ok_or(Error::Overflow)?;
            self.visit(address, length, Content::ExtensibleSuper { array, level })?;
        }
        let firsts = array.level().take(direct).flat_map(|level| {
            (0..level.blocks).map(move |block| (level, level.first + block * level.elements))
        });
        for ((level, first), pointer) in firsts
            .zip(blocks.chunks_exact(self.ctx.offset_bytes()))
            .collect::<alloc::vec::Vec<_>>()
            .into_iter()
            .rev()
        {
            let address = self.ctx.read_offset(pointer);
            self.extensible_data_block(array, level, first, address)?;
        }
        Ok(())
    }

    /// Bytes of the bitmap in a super block: whole bytes for each data block.
    fn bitmap_bytes(&self, array: Array, level: Level) -> Result<usize> {
        let block = usize::try_from(array.pages(level).div_ceil(8)).map_err(|_| Error::Overflow)?;
        size(level.blocks, block)
    }

    /// Ask for a data block without pages.
    fn extensible_data_block(
        &mut self,
        array: Array,
        level: Level,
        first: u64,
        address: u64,
    ) -> Result<()> {
        if address == UNDEFINED_ADDRESS || first >= self.order.end {
            return Ok(());
        }
        let length = array
            .bytes(level.elements)?
            .checked_add(array.data_prefix(self.ctx))
            .ok_or(Error::Overflow)?;
        self.visit(address, length, Content::ExtensibleData { array, first })
    }

    pub(super) fn extensible_super(
        &mut self,
        array: Array,
        level: Level,
        bytes: &[u8],
    ) -> Result<()> {
        let body = self.array_block(bytes, SUPER_BLOCK, array.filtered)?;
        // Not the offset of the first element: `H5EA__lookup_elmt` stores the
        // offsets of data blocks without the elements before them.
        let body = &body[array.offset_bytes()..];
        let (bitmap, pointers) = body.split_at(self.bitmap_bytes(array, level)?);
        let pages = array.pages(level);
        for (block, pointer) in pointers
            .chunks_exact(self.ctx.offset_bytes())
            .enumerate()
            .rev()
        {
            let (block, address) = (block as u64, self.ctx.read_offset(pointer));
            let Some(first) = block
                .checked_mul(level.elements)
                .and_then(|offset| offset.checked_add(level.first))
                .filter(|&first| first < self.order.end)
            else {
                continue;
            };
            if pages == 0 {
                self.extensible_data_block(array, level, first, address)?;
            } else if address != UNDEFINED_ADDRESS {
                self.extensible_pages(array, pages, bitmap, block * pages, first, address)?;
            }
        }
        Ok(())
    }

    /// Ask for the initialised pages of a data block. `bit_offset` is the
    /// number of its first page in the bitmap.
    fn extensible_pages(
        &mut self,
        array: Array,
        pages: u64,
        bitmap: &[u8],
        bit_offset: u64,
        first: u64,
        address: u64,
    ) -> Result<()> {
        let count = 1u64 << array.page_bits;
        let length = array
            .bytes(count)?
            .checked_add(CHECKSUM)
            .ok_or(Error::Overflow)?;
        let used = (self.order.end - first).div_ceil(count).min(pages);
        for page in (0..used).rev() {
            let index = usize::try_from(bit_offset + page).map_err(|_| Error::Overflow)?;
            if !bit(bitmap, index) {
                continue;
            }
            let start = page
                .checked_mul(length as u64)
                .and_then(|offset| offset.checked_add(array.data_prefix(self.ctx) as u64))
                .and_then(|offset| offset.checked_add(address))
                .ok_or(Error::Overflow)?;
            let first = first + page * count;
            self.visit(start, length, Content::ExtensiblePage { array, first })?;
        }
        Ok(())
    }

    pub(super) fn extensible_data(&mut self, array: Array, first: u64, bytes: &[u8]) -> Result<()> {
        let body = self.array_block(bytes, DATA_BLOCK, array.filtered)?;
        self.elements(array.format, first, &body[array.offset_bytes()..])
    }

    pub(super) fn extensible_page(&mut self, array: Array, first: u64, bytes: &[u8]) -> Result<()> {
        self.elements(array.format, first, verify(bytes, DATA_BLOCK)?)
    }
}

fn invalid() -> Error {
    Error::InvalidFormat {
        message: "invalid extensible array header".into(),
    }
}
