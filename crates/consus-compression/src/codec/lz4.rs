//! LZ4 codec implementation.
//!
//! Uses the `lz4_flex` pure-Rust crate.
//!
//! ## HDF5 Mapping
//!
//! HDF5 filter ID 32004.

use alloc::vec::Vec;

use super::traits::{Codec, CompressionLevel};
use consus_core::{Error, ParseBudget, Result};

/// LZ4 block codec.
#[derive(Debug, Default)]
pub struct Lz4Codec;

impl Codec for Lz4Codec {
    fn name(&self) -> &str {
        "lz4"
    }

    fn hdf5_filter_id(&self) -> Option<u16> {
        Some(32004)
    }

    fn compress(&self, input: &[u8], _level: CompressionLevel) -> Result<Vec<u8>> {
        // LZ4 block format does not have compression levels.
        Ok(lz4_flex::compress_prepend_size(input))
    }

    fn decompress(&self, input: &[u8], _expected_size: usize) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        decompress_block(input, &ParseBudget::DEFAULT, &mut output)?;
        Ok(output)
    }

    fn decompress_into(&self, input: &[u8], limit: usize, output: &mut Vec<u8>) -> Result<()> {
        let budget = ParseBudget::new(
            limit,
            ParseBudget::DEFAULT.max_elements,
            ParseBudget::DEFAULT.max_depth,
        );
        decompress_block(input, &budget, output)
    }
}

/// Most bytes that one byte of a block can produce. The longest match length of a
/// sequence is 19 and 255 for each further byte, and a sequence with a match has a
/// token and a two-byte offset, so `n` bytes produce fewer than `255 * n`.
const MAX_EXPANSION: usize = 255;

/// Decompress a block after its size, which has to be within `budget` and one that
/// the block can produce, into the allocation that `output` has.
fn decompress_block(input: &[u8], budget: &ParseBudget, output: &mut Vec<u8>) -> Result<()> {
    let malformed = |error: &dyn core::fmt::Display| Error::CompressionError {
        message: alloc::format!("lz4 decompress failed: {error}"),
    };
    let (size, block) =
        lz4_flex::block::uncompressed_size(input).map_err(|error| malformed(&error))?;
    let declared = u64::try_from(size).map_err(|_| Error::Overflow)?;
    budget.checked_bytes(declared, "decompressed output")?;
    if size > block.len().saturating_mul(MAX_EXPANSION) {
        return Err(malformed(&format_args!(
            "{size} bytes declared for a block of {}",
            block.len()
        )));
    }
    output
        .try_reserve_exact(size.saturating_sub(output.len()))
        .map_err(|_| Error::ResourceLimit {
            what: "decompressed output",
            requested: declared,
            limit: budget.max_alloc_bytes as u64,
        })?;
    output.resize(size, 0);
    let written =
        lz4_flex::block::decompress_into(block, output).map_err(|error| malformed(&error))?;
    output.truncate(written);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_lz4() {
        let codec = Lz4Codec;
        let input: Vec<u8> = (0u8..=255).cycle().take(2048).collect();
        let compressed = codec
            .compress(&input, CompressionLevel::default())
            .expect("compress must succeed");
        let decompressed = codec
            .decompress(&compressed, input.len())
            .expect("decompress must succeed");
        assert_eq!(decompressed, input);
    }

    #[test]
    fn decompression_output_is_bounded() {
        let codec = Lz4Codec;
        let mut compressed = u32::MAX.to_le_bytes().to_vec();
        compressed.push(0);
        let error = codec
            .decompress(&compressed, 0)
            .expect_err("oversized prepended output must be rejected");
        assert!(matches!(error, Error::ResourceLimit { .. }));
    }

    /// The stated size is what is allocated. The result is what the block has.
    #[test]
    fn a_block_shorter_than_the_declared_size_has_its_own_length() {
        let codec = Lz4Codec;
        let mut stream = codec
            .compress(b"abcdef", CompressionLevel::default())
            .expect("compress");
        stream[0] += 1;
        assert_eq!(codec.decompress(&stream, 0).expect("decompress"), b"abcdef");
    }

    /// The densest block, one run of zeros, decodes. A size above what the block
    /// can produce does not allocate it.
    #[test]
    fn a_block_that_cannot_have_the_declared_size_is_malformed() {
        let codec = Lz4Codec;
        let zeros = vec![0; 1 << 20];
        let stream = codec
            .compress(&zeros, CompressionLevel::default())
            .expect("compress");
        assert_eq!(codec.decompress(&stream, 0).expect("decompress"), zeros);

        let mut declared = (256_u32 << 20).to_le_bytes().to_vec();
        declared.extend_from_slice(&stream[4..]);
        let mut output = Vec::new();
        let error = codec
            .decompress_into(&declared, 256 << 20, &mut output)
            .expect_err("256 MiB of 4 KiB");
        assert!(matches!(error, Error::CompressionError { .. }), "{error:?}");
        assert_eq!(output.capacity(), 0);
    }
}
