//! Shared table generation for reflected (bit-reversed) CRC algorithms.
//!
//! CRC-32 and CRC-32C differ only in their generator polynomial; the table
//! construction and the update rule are identical. This module
//! is the single owner of both, so a second reflected CRC costs a polynomial
//! constant rather than a second copy of the algorithm.

/// Compute the 256-entry lookup table for a reflected CRC at compile time.
///
/// For each byte value `i`, the entry is computed by iterating 8 bit
/// positions: if the least-significant bit is set, shift right and XOR with
/// the polynomial, otherwise shift right.
///
/// ## Proof sketch
///
/// Each entry `T[i]` equals `CRC(i)` where `i` is treated as a degree-7
/// polynomial over GF(2), divided by the generator polynomial in reflected
/// bit order. The 8-iteration loop is the standard bit-at-a-time division.
pub(super) const fn reflected_table(polynomial: u32) -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i: usize = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut j = 0;
        while j < 8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ polynomial;
            } else {
                crc >>= 1;
            }
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// The bytes that [`fold`] takes at a time.
const BLOCK: usize = 16;

/// Tables for [`fold`]: number `n` has the CRC register of each byte after `n` zero bytes.
pub(super) type Tables = [[u32; 256]; BLOCK];

/// Compute the tables for a reflected CRC at compile time.
pub(super) const fn reflected_tables(polynomial: u32) -> Tables {
    let mut tables = [reflected_table(polynomial); BLOCK];
    let mut zeros = 1;
    while zeros < BLOCK {
        let mut i = 0;
        while i < 256 {
            let before = tables[zeros - 1][i];
            tables[zeros][i] = tables[0][(before & 0xFF) as usize] ^ (before >> 8);
            i += 1;
        }
        zeros += 1;
    }
    tables
}

/// Fold `data` into a running reflected-CRC register.
///
/// One byte is `state = tables[0][(state ^ byte) & 0xFF] ^ (state >> 8)`, which is linear
/// over GF(2). So the register after a block is the sum of what each byte of it, with the
/// register added to the first four, is after the bytes that follow ("slicing"). The sum
/// has no dependency between its parts, which a processor can look up at the same time.
///
/// The result does not depend on how the data is split, as the
/// [`super::traits::Checksum`] contract needs.
#[inline]
pub(super) fn fold(state: u32, tables: &Tables, data: &[u8]) -> u32 {
    let mut crc = state;
    let (blocks, rest) = data.as_chunks::<BLOCK>();
    for block in blocks {
        // The register goes into the first word. The first byte has the most bytes after
        // it, so it takes the last table.
        let (words, _) = block.as_chunks::<4>();
        let mut register = crc;
        crc = 0;
        for (word, tables) in words.iter().zip(tables.as_rchunks::<4>().1.iter().rev()) {
            let word = u32::from_le_bytes(*word) ^ register;
            register = 0;
            crc ^= tables[3][(word & 0xFF) as usize]
                ^ tables[2][(word >> 8 & 0xFF) as usize]
                ^ tables[1][(word >> 16 & 0xFF) as usize]
                ^ tables[0][(word >> 24) as usize];
        }
    }
    for &byte in rest {
        crc = tables[0][((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two polynomials must produce genuinely different tables.
    ///
    /// A table generator that ignored its argument would satisfy every
    /// check-value test for whichever polynomial happened to be baked in,
    /// so the distinguishing assertion belongs here.
    #[test]
    fn distinct_polynomials_yield_distinct_tables() {
        let ieee = reflected_table(0xEDB8_8320);
        let castagnoli = reflected_table(0x82F6_3B78);
        assert_ne!(ieee, castagnoli);
        // Entry 0 is zero for any polynomial: no bits are ever set.
        assert_eq!(ieee[0], 0);
        assert_eq!(castagnoli[0], 0);
    }

    /// The definition of a reflected CRC, one bit at a time.
    fn by_bits(mut crc: u32, polynomial: u32, data: &[u8]) -> u32 {
        for &byte in data {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ if crc & 1 == 0 { 0 } else { polynomial };
            }
        }
        crc
    }

    /// Every length and start around the block size, and every split of the data.
    #[test]
    fn fold_is_the_division_for_every_length_and_split() {
        let data: [u8; 80] = core::array::from_fn(|i| (i * 151 + 7) as u8);
        for polynomial in [0xEDB8_8320, 0x82F6_3B78] {
            let tables = reflected_tables(polynomial);
            for start in 0..BLOCK {
                for end in start..data.len() {
                    let data = &data[start..end];
                    let expected = by_bits(0xFFFF_FFFF, polynomial, data);
                    assert_eq!(fold(0xFFFF_FFFF, &tables, data), expected);
                }
            }
            let expected = by_bits(0x1234_5678, polynomial, &data);
            for middle in 0..=data.len() {
                let (first, second) = data.split_at(middle);
                let split = fold(fold(0x1234_5678, &tables, first), &tables, second);
                assert_eq!(split, expected, "{middle}");
            }
        }
    }
}
