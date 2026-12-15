//! Fixed array metadata and entries, shared between positioned I/O paths.
use super::{ChunkIndexEntry, chunk_grid::ChunkGrid};
pub(super) const PAGE_BITS: u8 = 10;
use crate::{address::ParseContext, constants::UNDEFINED_ADDRESS};
use alloc::vec::Vec;
use byteorder::{ByteOrder, LittleEndian};
use consus_core::{Error, Result};

pub(super) struct FixedArray {
    count: usize,
    stride: usize,
    offsets: usize,
    filtered: bool,
    pub address: u64,
    pub length: usize,
}

impl FixedArray {
    pub fn header(ctx: &ParseContext, header: &[u8]) -> Result<Self> {
        if &header[..4] != b"FAHD" || header[4] != 0 || header[5] > 1 {
            return Err(Error::InvalidFormat {
                message: "invalid fixed array header".into(),
            });
        }
        let filtered = header[5] == 1;
        let stride = usize::from(header[6]);
        let offsets = ctx.offset_bytes();
        if (!filtered && stride != offsets)
            || (filtered && !(offsets + 5..=offsets + 12).contains(&stride))
        {
            return Err(Error::InvalidFormat {
                message: "invalid fixed array entry width".into(),
            });
        }
        let count = ctx.budget.checked_elements(
            ctx.read_length(&header[8..]),
            stride,
            "fixed-array chunk entry count",
        )?;
        if 1usize
            .checked_shl(u32::from(header[7]))
            .is_some_and(|page| count > page)
        {
            return Err(Error::UnsupportedFeature {
                feature: "paged fixed array".into(),
            });
        }
        let length = count
            .checked_mul(stride)
            .and_then(|n| n.checked_add(10 + offsets))
            .ok_or(Error::Overflow)?;
        let address = ctx.read_offset(&header[8 + ctx.length_bytes()..]);
        Ok(Self {
            count,
            stride,
            offsets,
            filtered,
            address,
            length,
        })
    }

    pub fn entries(
        &self,
        ctx: &ParseContext,
        block: &[u8],
        grid: &[usize],
    ) -> Result<Vec<ChunkIndexEntry>> {
        if &block[..4] != b"FADB" || block[4] != 0 || block[5] != u8::from(self.filtered) {
            return Err(Error::InvalidFormat {
                message: "invalid fixed array data block".into(),
            });
        }
        let cells = grid
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .ok_or(Error::Overflow)?;
        if self.count > cells {
            return Err(Error::InvalidFormat {
                message: "fixed array larger than chunk grid".into(),
            });
        }
        let mut entries = ctx.budget.vec_with_capacity(
            u64::try_from(self.count).map_err(|_| Error::Overflow)?,
            "fixed-array entries",
        )?;
        for (i, record) in block[6 + self.offsets..self.length - 4]
            .chunks_exact(self.stride)
            .enumerate()
        {
            let chunk_address = ctx.read_offset(record);
            let (chunk_size, filter_mask) = if self.filtered {
                let end = self.stride - 4;
                let count = LittleEndian::read_uint(&record[self.offsets..end], end - self.offsets);
                (
                    Some(u32::try_from(count).map_err(|_| Error::Overflow)?),
                    LittleEndian::read_u32(&record[end..]),
                )
            } else {
                (None, 0)
            };
            let mut coord = vec![0; grid.len()];
            let mut remaining = i;
            for axis in (0..grid.len()).rev() {
                coord[axis] = u64::try_from(remaining % grid[axis]).map_err(|_| Error::Overflow)?;
                remaining /= grid[axis];
            }
            entries.push(ChunkIndexEntry {
                dimension_offsets: coord,
                chunk_address,
                chunk_size,
                filter_mask,
            });
        }
        Ok(entries)
    }
}

/// Address-only entries cannot disambiguate older clipped storage. Refuse
/// overlapping full-size slots including the start of either index block.
pub(super) fn check_extents(
    entries: &[ChunkIndexEntry],
    grid: &ChunkGrid<'_>,
    header: u64,
    block: u64,
) -> Result<()> {
    let mut addresses: Vec<_> = entries
        .iter()
        .filter(|v| v.chunk_size.is_none() && v.chunk_address != UNDEFINED_ADDRESS)
        .map(|v| v.chunk_address)
        .collect();
    if !addresses.is_sorted() {
        addresses.sort_unstable();
    }
    let size = u64::try_from(grid.bytes).map_err(|_| Error::Overflow)?;
    for (i, &address) in addresses.iter().enumerate() {
        let end = address.checked_add(size).ok_or(Error::Overflow)?;
        if addresses.get(i + 1).is_some_and(|&next| next < end)
            || (address..end).contains(&header)
            || (address..end).contains(&block)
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
    if block.checked_sub(header) == Some(28)
        && let Some(first) = addresses.first()
        && *first < header
        && addresses.len() == entries.len()
        && grid.ambiguous_array(entries, header)?
    {
        return Err(Error::InvalidFormat {
            message: "ambiguous legacy fixed-array chunk strides".into(),
        });
    }
    Ok(())
}
