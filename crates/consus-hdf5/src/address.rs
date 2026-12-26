//! HDF5 parsing context and address utilities.
//!
//! The parsing context carries superblock-derived structural parameters
//! (offset size, length size) and the resource ceilings applied to
//! attacker-chosen sizes, needed by all binary parsers in the crate.

use consus_core::ParseBudget;

use crate::constants::UNDEFINED_ADDRESS;
use crate::primitives::{read_length, read_offset};

/// Parsing context derived from the superblock.
///
/// Carries the variable-width field sizes needed to parse HDF5 structures,
/// and the [`ParseBudget`] every structure-size field is checked against.
/// Passed by reference to all parsing functions, so the budget reaches each
/// allocation site without a second parameter on every signature.
#[derive(Debug, Clone, Copy)]
pub struct ParseContext {
    /// Size of file offsets in bytes (2, 4, or 8).
    pub offset_size: u8,
    /// Size of file lengths in bytes (2, 4, or 8).
    pub length_size: u8,
    /// Ceilings applied to sizes, counts, and nesting depths read from the
    /// file. Every field of an HDF5 header is attacker-chosen.
    pub budget: ParseBudget,
}

impl ParseContext {
    /// Create a new parsing context with the default parse budget.
    #[must_use]
    pub const fn new(offset_size: u8, length_size: u8) -> Self {
        Self {
            offset_size,
            length_size,
            budget: ParseBudget::DEFAULT,
        }
    }

    /// Create a new parsing context with explicit resource ceilings.
    #[must_use]
    pub const fn with_budget(offset_size: u8, length_size: u8, budget: ParseBudget) -> Self {
        Self {
            offset_size,
            length_size,
            budget,
        }
    }

    /// Read a file offset from a buffer using this context's offset size.
    ///
    /// The undefined address has all bits set in that size. It is read as
    /// [`UNDEFINED_ADDRESS`] for every size, as `H5F_addr_decode` does, so a
    /// caller compares with that one value.
    pub fn read_offset(&self, buf: &[u8]) -> u64 {
        let address = read_offset(buf, self.offset_size as usize);
        if address == all_ones(self.offset_size) {
            UNDEFINED_ADDRESS
        } else {
            address
        }
    }

    /// Read a file length from a buffer using this context's length size.
    pub fn read_length(&self, buf: &[u8]) -> u64 {
        read_length(buf, self.length_size as usize)
    }

    /// Offset size as usize for buffer arithmetic.
    pub const fn offset_bytes(&self) -> usize {
        self.offset_size as usize
    }

    /// Length size as usize for buffer arithmetic.
    pub const fn length_bytes(&self) -> usize {
        self.length_size as usize
    }
}

/// The largest value of a field of `size` bytes, at most 8.
///
/// It is the undefined address in an offset and the unlimited extent in a
/// dimension.
pub(crate) fn all_ones(size: u8) -> u64 {
    let unused = u64::BITS.saturating_sub(8 * u32::from(size));
    u64::MAX.checked_shr(unused).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `H5F_addr_decode_len` of libhdf5 gives `HADDR_UNDEF` for all bits set in
    /// any size. HDF5 File Format Specification version 3.0, section I.C.
    #[test]
    fn undefined_address_of_each_offset_size() {
        for size in [2u8, 4, 8] {
            let ctx = ParseContext::new(size, size);
            let mut field = [0xFF; 8];
            assert_eq!(ctx.read_offset(&field), UNDEFINED_ADDRESS, "{size}");
            field[0] = 0xFE;
            assert_eq!(ctx.read_offset(&field), all_ones(size) - 1, "{size}");
            assert_eq!(ctx.read_length(&[0xFF; 8]), all_ones(size), "{size}");
        }
        assert_eq!(all_ones(2), 0xFFFF);
        assert_eq!(all_ones(4), 0xFFFF_FFFF);
    }
}
