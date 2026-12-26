//! Fixed array: one element for each chunk of a dataset with fixed dimensions.
//!
//! ```text
//! FAHD  class(1) element size(1) page bits(1) elements(L) data block(S)
//! FADB  class(1) header(S) elements                        up to 2^page bits
//! FADB  class(1) header(S) page bitmap                     more than that
//!       pages of 2^page bits elements, each with a checksum
//! ```
//!
//! A page that no chunk was written to is not initialised. Its bit is clear and
//! its bytes are undefined.

use super::{
    Block, CHECKSUM, ChunkRecord, Content, IndexWalk, PREFIX, RecordFormat, bit, checked, verify,
};
use crate::{address::ParseContext, constants::UNDEFINED_ADDRESS};
use consus_core::{Error, Result};

const HEADER: [u8; 4] = *b"FAHD";
const DATA_BLOCK: [u8; 4] = *b"FADB";

/// Base-2 logarithm of the elements in a page that this crate, and libhdf5 with
/// `H5D_FARRAY_MAX_DBLK_PAGE_NELMTS_BITS`, writes.
pub(crate) const PAGE_BITS: u8 = 10;

/// The fields of the header.
#[derive(Debug, Clone, Copy)]
pub(super) struct Array {
    format: RecordFormat,
    filtered: bool,
    /// Elements in the array.
    count: u64,
    /// Elements in a page.
    page: u64,
}

pub(super) const fn header_length(ctx: &ParseContext) -> usize {
    PREFIX + 2 + ctx.length_bytes() + ctx.offset_bytes() + CHECKSUM
}

impl Array {
    /// Bytes of `count` elements.
    fn bytes(self, count: u64) -> Result<usize> {
        usize::try_from(count)
            .ok()
            .and_then(|count| count.checked_mul(self.format.length()))
            .ok_or(Error::Overflow)
    }
}

impl IndexWalk<'_> {
    pub(super) fn fixed_header(&mut self, bytes: &[u8]) -> Result<()> {
        let (class, body) = checked(bytes, HEADER)?;
        let filtered = class == 1;
        let format = RecordFormat::of_length(self.ctx, filtered, usize::from(body[0]))?;
        let array = Array {
            format,
            filtered,
            count: self.ctx.read_length(&body[2..]),
            page: 1u64
                .checked_shl(u32::from(body[1]))
                .ok_or(Error::Overflow)?,
        };
        if class > 1 || self.order.elements(self.grid) != Some(array.count) {
            return Err(Error::InvalidFormat {
                message: "fixed array for another chunk grid".into(),
            });
        }
        let address = self.ctx.read_offset(&body[2 + self.ctx.length_bytes()..]);
        if address == UNDEFINED_ADDRESS {
            return Ok(());
        }
        let content = if array.count <= array.page {
            array.bytes(array.count)?
        } else {
            usize::try_from(array.count.div_ceil(array.page).div_ceil(8))
                .map_err(|_| Error::Overflow)?
        };
        let length = content
            .checked_add(PREFIX + self.ctx.offset_bytes() + CHECKSUM)
            .ok_or(Error::Overflow)?;
        self.visit(address, length, Content::FixedBlock(array))
    }

    pub(super) fn fixed_block(&mut self, array: Array, address: u64, bytes: &[u8]) -> Result<()> {
        let body = self.array_block(bytes, DATA_BLOCK, array.filtered)?;
        if array.count <= array.page {
            self.elements(array.format, 0, body)?;
            return if array.filtered {
                Ok(())
            } else {
                self.check_unfiltered(address)
            };
        }
        let page_bytes = array.bytes(array.page)?;
        let stride = page_bytes.checked_add(CHECKSUM).ok_or(Error::Overflow)?;
        // Pages past the current extent hold no chunk of the dataset.
        let pages = self.order.end.div_ceil(array.page);
        for page in (0..pages).rev() {
            if !bit(body, usize::try_from(page).map_err(|_| Error::Overflow)?) {
                continue;
            }
            let first = page * array.page;
            let start = page
                .checked_mul(stride as u64)
                .and_then(|offset| offset.checked_add(bytes.len() as u64))
                .and_then(|offset| offset.checked_add(address))
                .ok_or(Error::Overflow)?;
            let length = array.bytes(array.page.min(array.count - first))? + CHECKSUM;
            self.visit(start, length, Content::FixedPage { array, first })?;
        }
        Ok(())
    }

    pub(super) fn fixed_page(&mut self, array: Array, first: u64, bytes: &[u8]) -> Result<()> {
        self.elements(array.format, first, verify(bytes, DATA_BLOCK)?)
    }

    /// Address-only entries cannot disambiguate older clipped storage. Refuse
    /// overlapping full-size slots including the start of either index block.
    fn check_unfiltered(&self, block: u64) -> Result<()> {
        let header = self.root;
        let mut records: alloc::borrow::Cow<'_, [ChunkRecord]> = (&self.records).into();
        if !records.is_sorted_by_key(|record| record.address) {
            records
                .to_mut()
                .sort_unstable_by_key(|record| record.address);
        }
        for (i, record) in records.iter().enumerate() {
            let end = record
                .address
                .checked_add(record.size)
                .ok_or(Error::Overflow)?;
            let chunk = record.address..end;
            if records.get(i + 1).is_some_and(|next| next.address < end)
                || chunk.contains(&header)
                || chunk.contains(&block)
            {
                return Err(Error::InvalidFormat {
                    message: "overlapping fixed-array chunk storage".into(),
                });
            }
        }

        // Consus through 0.6.1 put FAHD directly after the payloads and FADB
        // directly after FAHD. The allocation cursor followed align8(start) +
        // clipped_length. An alignment gap can conceal a short record. Without
        // explicit lengths this complete pattern is ambiguous, so reject it
        // when an earlier row changes stride. A clipped prefix alone is safe.
        let adjacent = block.checked_sub(header) == Some(header_length(self.ctx) as u64);
        if adjacent
            && self
                .records
                .first()
                .is_some_and(|record| record.address < header)
            && self
                .grid
                .is_clipped_storage(self.records.iter().map(|record| record.address), header)?
        {
            return Err(Error::InvalidFormat {
                message: "ambiguous legacy fixed-array chunk strides".into(),
            });
        }
        Ok(())
    }
}

// A `Block` is copied for each part of an index, so its size matters.
const _: () = assert!(size_of::<Block>() <= 96);
