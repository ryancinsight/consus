//! Doubling table: the addresses that each block of a fractal heap covers.
//!
//! A direct block holds objects, and an indirect block a table of `width`
//! columns that points to other blocks. The blocks of row 0 and row 1 have the
//! starting size `s`, and those of each later row twice the size of the row
//! before, so row `r >= 1` starts at offset `s * width * 2^(r - 1)`. Rows of
//! blocks up to the largest direct block point to direct blocks, and the rows
//! after them to indirect blocks. This is `H5HF__dtable_init` and
//! `H5HF__dtable_lookup` of libhdf5.
//!
//! The header also has the number of rows that a new root indirect block starts
//! with. It says how much space the root got at first, and not where a block is.

use super::FractalHeapHeader;
use alloc::format;
use consus_core::{Error, Result};

/// The shape of the table, which the root and every other indirect block share.
#[derive(Debug, Clone, Copy)]
pub(super) struct DoublingTable {
    width_bits: u32,
    start_bits: u32,
    /// Rows of direct blocks in an indirect block with enough rows.
    direct_rows: u32,
}

/// A block, as an entry of an indirect block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Entry {
    pub(super) row: u32,
    /// Number of the entry in the indirect block, row by row.
    pub(super) index: u64,
    /// Base-2 logarithm of the bytes that the block covers.
    size_bits: u32,
    /// Offset from the start of the block.
    pub(super) offset: u64,
}

impl Entry {
    /// Bytes of heap offsets that the block covers.
    pub(super) const fn size(&self) -> u64 {
        1 << self.size_bits
    }
}

impl DoublingTable {
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] if a size or the width is not a power of two, or
    /// the largest direct block is smaller than the first one.
    pub(super) fn new(header: &FractalHeapHeader) -> Result<Self> {
        let log2 = |value: u64| value.is_power_of_two().then(|| value.trailing_zeros());
        let table = log2(u64::from(header.table_width))
            .zip(log2(header.starting_block_size))
            .zip(log2(header.max_direct_block_size));
        match table {
            Some(((width_bits, start_bits), max_direct_bits))
                if start_bits <= max_direct_bits && width_bits + start_bits < u64::BITS =>
            {
                Ok(Self {
                    width_bits,
                    start_bits,
                    direct_rows: max_direct_bits - start_bits + 2,
                })
            }
            _ => Err(Error::InvalidFormat {
                message: format!(
                    "fractal heap with a table width of {} and direct blocks of {} to {} bytes",
                    header.table_width, header.starting_block_size, header.max_direct_block_size
                ),
            }),
        }
    }

    /// The entry that covers `offset`, counted from the start of the block that
    /// an indirect block describes.
    pub(super) fn entry(&self, offset: u64) -> Entry {
        let first_row_bits = self.start_bits + self.width_bits;
        let (row, row_start, size_bits) = match offset.checked_ilog2() {
            // The highest set bit is the offset of the row.
            Some(bits) if bits >= first_row_bits => {
                let above = bits - first_row_bits;
                (above + 1, 1 << bits, self.start_bits + above)
            }
            _ => (0, 0, self.start_bits),
        };
        let within = offset - row_start;
        let column = within >> size_bits;
        Entry {
            row,
            index: (u64::from(row) << self.width_bits) + column,
            size_bits,
            offset: within - (column << size_bits),
        }
    }

    /// Whether the entry points to a direct block.
    pub(super) const fn is_direct(&self, entry: &Entry) -> bool {
        entry.row < self.direct_rows
    }

    /// Rows of the indirect block that `entry` points to. They cover the size of
    /// the entry (`H5HF__man_iblock_protect`).
    pub(super) const fn child_rows(&self, entry: &Entry) -> u32 {
        (entry.size_bits + 1).saturating_sub(self.start_bits + self.width_bits)
    }

    /// Entries of an indirect block with `rows` rows.
    pub(super) fn entries(&self, rows: u32) -> u64 {
        u64::from(rows) << self.width_bits
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::header;
    use super::*;

    /// The blocks of the table, row by row, with offsets that add up the sizes:
    /// s, s, 2s, 4s, ... for the rows (specification, section III.G).
    #[test]
    fn entries_follow_each_other() {
        for (width, start, largest) in [(4, 512, 65536), (2, 64, 128), (1, 8, 8)] {
            let table = DoublingTable::new(&header(width, start, largest)).unwrap();
            let mut offset = 0;
            for row in 0..12u32 {
                let size = start << row.saturating_sub(1);
                for column in 0..u64::from(width) {
                    let entry = Entry {
                        row,
                        index: u64::from(row) * u64::from(width) + column,
                        size_bits: size.trailing_zeros(),
                        offset: 0,
                    };
                    assert_eq!(table.entry(offset), entry, "{width} {start} {row} {column}");
                    let last = Entry {
                        offset: size - 1,
                        ..entry
                    };
                    assert_eq!(table.entry(offset + size - 1), last);
                    assert_eq!(table.is_direct(&entry), size <= largest);
                    offset += size;
                }
            }
        }
    }

    /// The rows of a child cover the size of its entry: rows 0 to `n - 1` hold
    /// `start * width * 2^(n - 1)` bytes.
    #[test]
    fn child_rows_cover_the_entry() {
        let (width, start) = (4u16, 512u64);
        let table = DoublingTable::new(&header(width, start, 65536)).unwrap();
        for row in 9..20 {
            let entry = table.entry((start * u64::from(width)) << (row - 1));
            assert_eq!(entry.row, row);
            let rows = table.child_rows(&entry);
            assert_eq!(
                (start * u64::from(width)) << (rows - 1),
                entry.size(),
                "row {row}"
            );
        }
    }

    #[test]
    fn impossible_tables_are_format_errors() {
        for (width, start, largest) in [
            (0, 512, 65536),
            (3, 512, 65536),
            (4, 0, 65536),
            (4, 500, 65536),
            (4, 512, 0),
            (4, 512, 256),
            (4, 1 << 62, 1 << 63),
        ] {
            let error = DoublingTable::new(&header(width, start, largest)).unwrap_err();
            assert!(matches!(error, Error::InvalidFormat { .. }), "{error:?}");
        }
    }
}
