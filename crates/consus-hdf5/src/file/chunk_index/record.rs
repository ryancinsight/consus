//! The encoding of a chunk in an index, shared by the readers and the writers.

use crate::address::ParseContext;
use byteorder::{ByteOrder, LittleEndian};
use consus_core::{Error, Result};

/// Bytes of a filter mask.
const MASK_BYTES: usize = 4;

/// Layout of an array element, or of the start of a B-tree v2 record.
///
/// Unfiltered: address(S). Filtered: address(S), stored size, filter mask(4).
/// The width of the stored size follows from the length of the element, which
/// each index header has. Layout version 4 uses
/// `1 + (log2(chunk bytes) + 8) / 8` bytes, at most 8, and version 5 uses the
/// length size of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecordFormat {
    address: usize,
    /// Bytes of the stored size. Zero for an unfiltered chunk.
    size: usize,
}

impl RecordFormat {
    /// The format that layout version 4 gives a chunk of `bytes` bytes.
    pub(crate) fn v4(ctx: &ParseContext, filtered: bool, bytes: usize) -> Self {
        let log = bytes.checked_ilog2().unwrap_or(0) as usize;
        Self {
            address: ctx.offset_bytes(),
            size: if filtered {
                (1 + (log + 8) / 8).min(8)
            } else {
                0
            },
        }
    }

    /// The format of an element of `length` bytes.
    pub(super) fn of_length(ctx: &ParseContext, filtered: bool, length: usize) -> Result<Self> {
        let address = ctx.offset_bytes();
        let size = if filtered {
            length
                .checked_sub(address + MASK_BYTES)
                .filter(|size| (1..=8).contains(size))
        } else {
            (length == address).then_some(0)
        };
        size.map(|size| Self { address, size })
            .ok_or_else(|| Error::InvalidFormat {
                message: alloc::format!(
                    "chunk index element of {length} bytes, for {address}-byte addresses"
                ),
            })
    }

    /// Bytes of an element.
    pub(crate) const fn length(self) -> usize {
        match self.size {
            0 => self.address,
            size => self.address + size + MASK_BYTES,
        }
    }

    /// Address, stored size if the chunk is filtered, and filter mask.
    pub(super) fn decode(self, ctx: &ParseContext, element: &[u8]) -> (u64, Option<u64>, u32) {
        let address = ctx.read_offset(element);
        if self.size == 0 {
            return (address, None, 0);
        }
        let (size, mask) = element[self.address..].split_at(self.size);
        (
            address,
            Some(LittleEndian::read_uint(size, self.size)),
            LittleEndian::read_u32(mask),
        )
    }

    /// Write an element into the first [`length`](Self::length) bytes.
    ///
    /// # Errors
    ///
    /// [`Error::Overflow`] when the stored size does not fit its field, as when
    /// a filter has expanded a chunk by more than the format allows for.
    pub(crate) fn encode(
        self,
        element: &mut [u8],
        address: u64,
        size: u64,
        mask: u32,
    ) -> Result<()> {
        crate::file::writer::write_offset(element, self.address, address);
        if self.size == 0 {
            return Ok(());
        }
        let (field, rest) = element[self.address..].split_at_mut(self.size);
        let bytes = size.to_le_bytes();
        if bytes[self.size..].iter().any(|&byte| byte != 0) {
            return Err(Error::Overflow);
        }
        field.copy_from_slice(&bytes[..self.size]);
        LittleEndian::write_u32(rest, mask);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Element sizes that libhdf5 2.0.0 stored for layout version 4: 15 bytes
    /// for a chunk of 4096 bytes in a fixed array (`46 41 48 44 00 01 0f 0a`),
    /// and records of 30 bytes for a rank 2 chunk of 40 bytes in a B-tree.
    #[test]
    fn libhdf5_element_lengths() {
        let ctx = ParseContext::new(8, 8);
        assert_eq!(RecordFormat::v4(&ctx, true, 4096).length(), 15);
        assert_eq!(RecordFormat::v4(&ctx, true, 40).length() + 2 * 8, 30);
        assert_eq!(RecordFormat::v4(&ctx, false, 4096).length(), 8);
        // One byte more than the size of the chunk needs, and at most 8.
        for (bytes, size) in [(1, 2), (255, 2), (256, 3), (65_535, 3), (65_536, 4)] {
            assert_eq!(RecordFormat::v4(&ctx, true, bytes).size, size, "{bytes}");
        }
        assert_eq!(RecordFormat::v4(&ctx, true, usize::MAX).size, 8);
    }

    #[test]
    fn elements_round_trip_and_reject_a_size_that_does_not_fit() {
        for width in [2, 4, 8] {
            let ctx = ParseContext::new(width, width);
            let format = RecordFormat::v4(&ctx, true, 40);
            let mut element = [0xEE; 20];
            format
                .encode(&mut element, 0x1234, 0xFFFF, 5)
                .expect("two bytes of size");
            assert_eq!(element[format.length()], 0xEE, "wrote past the element");
            let read =
                RecordFormat::of_length(&ctx, true, format.length()).expect("the same format");
            assert_eq!(read, format);
            assert_eq!(read.decode(&ctx, &element), (0x1234, Some(0xFFFF), 5));
            assert!(matches!(
                format.encode(&mut element, 0, 0x1_0000, 0),
                Err(Error::Overflow)
            ));
        }
    }

    #[test]
    fn impossible_lengths_are_rejected() {
        let ctx = ParseContext::new(8, 8);
        for (filtered, valid) in [(false, 8..=8), (true, 13..=20)] {
            for length in 0..=255 {
                assert_eq!(
                    RecordFormat::of_length(&ctx, filtered, length).is_ok(),
                    valid.contains(&length),
                    "{filtered}, {length}"
                );
            }
        }
    }
}
