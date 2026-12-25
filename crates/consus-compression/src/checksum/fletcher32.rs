//! Fletcher-32 checksum of HDF5 filter 3.
//!
//! ## Algorithm
//!
//! The input is a sequence of 16-bit **big-endian** words. A trailing odd byte
//! is the high byte of a last word whose low byte is zero. With both sums
//! starting at zero:
//!
//! ```text
//!   s1 = s1 + word_i
//!   s2 = s2 + s1
//! ```
//!
//! Checksum = `(s2 << 16) | s1`
//!
//! The sums are reduced with an end-around carry, `(s & 0xffff) + (s >> 16)`.
//! That keeps the residue modulo 65535, and it keeps a non-zero sum non-zero.
//! A sum that is a multiple of 65535 is therefore `0xFFFF`, not `0`: only input
//! of nothing but zero bytes has a zero sum.
//!
//! ## Reference
//!
//! `H5_checksum_fletcher32` in `H5checksum.c` of libhdf5, which the HDF5 File
//! Format Specification names for filter 3. The byte order and the reduction are
//! not in the specification. The tests hold values that libhdf5 2.0.0 stored.

use super::traits::Checksum;

/// Words that one step of [`Fletcher32::add_words`] sums side by side.
const LANES: usize = 16;

/// Steps between reductions. The sum of the running lane sums is at most
/// `0xFFFF * n * (n + 1) / 2` after `n` steps, which is below `2^32` for 360.
const STEPS: usize = 360;

/// Fletcher-32 checksum (HDF5 convention).
///
/// ## Invariants
///
/// - `s1` and `s2` are at most `0xFFFF` between calls.
/// - `pending` holds the last byte when the input so far has an odd length, so
///   the result does not depend on how the input is divided over `update` calls.
#[derive(Debug, Clone)]
pub struct Fletcher32 {
    s1: u64,
    s2: u64,
    pending: Option<u8>,
}

/// Reduce a sum to 16 bits with an end-around carry.
#[inline]
const fn fold(mut sum: u64) -> u64 {
    while sum > 0xFFFF {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    sum
}

impl Fletcher32 {
    /// Create a new Fletcher-32 instance with both sums at zero.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            s1: 0,
            s2: 0,
            pending: None,
        }
    }

    /// Add the big-endian words of `data`, whose length is even.
    ///
    /// Lane `j` of step `m` holds word `i = m * LANES + j`. In a block of
    /// `n = steps * LANES` words that word is in `n - i` of the values that `s2`
    /// adds up, and `n - i = (steps - m) * LANES - j`. With `a[j]` the sum of the
    /// words of lane `j`, and `b[j]` the sum of the running values of `a[j]`:
    ///
    /// ```text
    ///   s2' = s2 + n * s1 + sum over j of (LANES * b[j] - j * a[j])
    ///   s1' = s1 + sum over j of a[j]
    /// ```
    fn add_words(&mut self, data: &[u8]) {
        for block in data.chunks(2 * LANES * STEPS) {
            let (steps, rest) = block.as_chunks::<{ 2 * LANES }>();
            let mut a = [0u32; LANES];
            let mut b = [0u32; LANES];
            for step in steps {
                let (words, _) = step.as_chunks::<2>();
                for ((a, b), &word) in a.iter_mut().zip(&mut b).zip(words) {
                    *a += u32::from(u16::from_be_bytes(word));
                    *b += *a;
                }
            }
            self.s2 += (steps.len() * LANES) as u64 * self.s1;
            for (j, (&a, &b)) in (0u64..).zip(a.iter().zip(&b)) {
                self.s2 += LANES as u64 * u64::from(b) - j * u64::from(a);
                self.s1 += u64::from(a);
            }
            for &word in rest.as_chunks::<2>().0 {
                self.s1 += u64::from(u16::from_be_bytes(word));
                self.s2 += self.s1;
            }
            self.s1 = fold(self.s1);
            self.s2 = fold(self.s2);
        }
    }
}

impl Default for Fletcher32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Checksum for Fletcher32 {
    type Output = u32;

    /// Feed data into the Fletcher-32 computation.
    fn update(&mut self, mut data: &[u8]) {
        if let Some(high) = self.pending {
            let Some((&low, rest)) = data.split_first() else {
                return;
            };
            self.pending = None;
            self.add_words(&[high, low]);
            data = rest;
        }
        let (words, tail) = data.split_at(data.len() & !1);
        self.add_words(words);
        self.pending = tail.first().copied();
    }

    /// Return the 32-bit Fletcher checksum, `(s2 << 16) | s1`.
    fn finalize(&self) -> u32 {
        let (mut s1, mut s2) = (self.s1, self.s2);
        if let Some(high) = self.pending {
            s1 = fold(s1 + (u64::from(high) << 8));
            s2 = fold(s2 + s1);
        }
        // Both sums are at most 0xFFFF.
        ((s2 << 16) | s1) as u32
    }

    /// Reset to the zero-initialised state.
    fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    /// `H5_checksum_fletcher32` transcribed word by word, without the blocks.
    fn reference(data: &[u8]) -> u32 {
        let (mut s1, mut s2) = (0u64, 0u64);
        for word in data.chunks(2) {
            let low = word.get(1).copied().unwrap_or(0);
            s1 = fold(s1 + u64::from(word[0]) * 256 + u64::from(low));
            s2 = fold(s2 + s1);
        }
        ((s2 << 16) | s1) as u32
    }

    /// Every length around the lane and block boundaries, with the largest
    /// words, which come closest to an overflow of a lane.
    #[test]
    fn blocks_equal_the_word_by_word_sum() {
        const BLOCK: usize = 2 * LANES * STEPS;
        let ramp: Vec<u8> = (0..2 * BLOCK + 70).map(|i| (i * 31 % 253) as u8).collect();
        let high = alloc::vec![0xFFu8; ramp.len()];
        for data in [&ramp, &high] {
            for len in (0..70)
                .chain(BLOCK - 35..BLOCK + 35)
                .chain(2 * BLOCK - 3..2 * BLOCK + 70)
            {
                assert_eq!(
                    Fletcher32::compute(&data[..len]),
                    reference(&data[..len]),
                    "length {len}"
                );
            }
        }
    }

    /// The contract of [`Checksum`]: the division over calls does not matter,
    /// at odd positions either.
    #[test]
    fn any_division_gives_the_same_sum() {
        let data: Vec<u8> = (0..97u8).collect();
        let whole = Fletcher32::compute(&data);
        for first in 0..data.len() {
            for second in (first..data.len()).step_by(7) {
                let mut sum = Fletcher32::new();
                sum.update(&data[..first]);
                sum.update(&data[first..second]);
                sum.update(&[]);
                sum.update(&data[second..]);
                assert_eq!(sum.finalize(), whole, "{first}, {second}");
            }
        }
    }

    #[test]
    fn reset_forgets_a_pending_byte() {
        let mut sum = Fletcher32::new();
        sum.update(&[1, 2, 3]);
        sum.reset();
        sum.update(&[1, 2]);
        assert_eq!(sum.finalize(), 0x0102_0102);
    }
}
