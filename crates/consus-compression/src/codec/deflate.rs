//! Deflate/zlib codec implementation.
//!
//! Uses the `flate2` crate with the pure-Rust `miniz_oxide` backend.
//!
//! ## HDF5 Mapping
//!
//! HDF5 filter ID 1 (deflate). HDF5 stores deflate-compressed chunks in
//! **zlib format** (RFC 1950): a 2-byte zlib header, raw DEFLATE-compressed
//! payload, and a 4-byte Adler-32 checksum. This is what h5py/libhdf5
//! produces and expects. Raw DEFLATE (no header/trailer) is NOT compatible.
//!
//! Compression levels 0–9 map directly to `flate2::Compression` levels.

use alloc::vec::Vec;

use super::flate::{
    PRODUCIBLE_ONLY, ZlibFraming, flate2_decompress, zlib_compress, zlib_decompress_into,
};
use super::traits::{Codec, CompressionLevel};
use consus_core::Result;

/// Deflate codec using zlib framing (RFC 1950).
///
/// Stores data in zlib format: `0x78 <level_byte> <deflate_payload> <adler32>`.
/// This matches the HDF5 filter ID 1 on-disk representation used by
/// the HDF5 C library, h5py, and all compliant HDF5 tools.
#[derive(Debug, Default)]
pub struct DeflateCodec;

impl Codec for DeflateCodec {
    fn name(&self) -> &str {
        "deflate"
    }

    fn hdf5_filter_id(&self) -> Option<u16> {
        Some(1) // HDF5 deflate filter ID
    }

    fn compress(&self, input: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
        zlib_compress(input, level)
    }

    fn decompress(&self, input: &[u8], expected_size: usize) -> Result<Vec<u8>> {
        flate2_decompress::<ZlibFraming>(input, expected_size, &PRODUCIBLE_ONLY)
    }

    fn decompress_into(&self, input: &[u8], limit: usize, output: &mut Vec<u8>) -> Result<()> {
        zlib_decompress_into(input, limit, output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::flate::MAX_DEFLATE_EXPANSION;

    /// Round-trip invariant: decompress(compress(data)) == data.
    ///
    /// Tests with a non-trivial payload to verify real compression occurs.
    #[test]
    fn round_trip_deflate() {
        let codec = DeflateCodec;
        // Non-trivial data: 1024 bytes of repeating pattern
        let input: Vec<u8> = (0u8..=255).cycle().take(1024).collect();
        let compressed = codec
            .compress(&input, CompressionLevel(6))
            .expect("compress must succeed");
        // Compressed output should be smaller for repetitive data
        assert!(
            compressed.len() < input.len(),
            "compressed size {} must be < input size {}",
            compressed.len(),
            input.len()
        );
        let decompressed = codec
            .decompress(&compressed, input.len())
            .expect("decompress must succeed");
        assert_eq!(decompressed, input, "round-trip must be lossless");
    }

    #[test]
    fn decompression_output_is_bounded() {
        let codec = DeflateCodec;
        let compressed = codec
            .compress(&vec![7u8; 8192], CompressionLevel::default())
            .expect("compress must succeed");
        let decoded = codec
            .decompress(&compressed, usize::MAX)
            .expect("a hostile declaration is a hint and must not refuse the stream");
        assert_eq!(decoded, vec![7u8; 8192]);
        assert!(decoded.capacity() <= compressed.len() * MAX_DEFLATE_EXPANSION);
    }

    /// `decompress_into` gives the result of `decompress` for every limit that
    /// has room for it, and keeps the allocation. A smaller limit is an error.
    #[test]
    fn decompress_into_equals_decompress_up_to_the_limit() {
        let input: Vec<u8> = (0u8..=255).cycle().take(5000).collect();
        let stream = DeflateCodec
            .compress(&input, CompressionLevel(6))
            .expect("compress");
        let mut output = Vec::new();
        for limit in [5000, 5001, 9000, usize::MAX] {
            output.clear();
            output.extend_from_slice(b"content of an earlier chunk");
            DeflateCodec
                .decompress_into(&stream, limit, &mut output)
                .expect("decode");
            assert_eq!(output, input, "limit {limit}");
        }
        for limit in [0, 1, 4999] {
            let error = DeflateCodec
                .decompress_into(&stream, limit, &mut output)
                .expect_err("more than the limit");
            assert!(
                matches!(error, consus_core::Error::ResourceLimit { .. }),
                "limit {limit}: {error:?}"
            );
        }

        let mut reused = Vec::with_capacity(5000);
        let allocation = reused.as_ptr();
        for _ in 0..3 {
            DeflateCodec
                .decompress_into(&stream, 5000, &mut reused)
                .expect("decode");
            assert_eq!(reused, input);
            assert_eq!(reused.as_ptr(), allocation, "reallocated");
        }

        let mut broken = stream.clone();
        *broken.last_mut().expect("trailer") ^= 1;
        for bad in [&broken[..], &stream[..stream.len() - 5], &[][..], &[0x78]] {
            let error = DeflateCodec
                .decompress_into(bad, 5000, &mut output)
                .expect_err("malformed stream");
            assert!(
                matches!(error, consus_core::Error::CompressionError { .. }),
                "got {error:?}"
            );
        }
    }

    /// A stream of 8 MiB for a result of 100 bytes grows the buffer to no more
    /// than the limit.
    #[test]
    fn a_stream_past_the_limit_is_not_expanded() {
        let stream = DeflateCodec
            .compress(&vec![0; 8 << 20], CompressionLevel(9))
            .expect("compress");
        let mut output = Vec::new();
        let error = DeflateCodec
            .decompress_into(&stream, 100, &mut output)
            .expect_err("more than 100 bytes");
        assert!(
            matches!(error, consus_core::Error::ResourceLimit { limit: 100, .. }),
            "got {error:?}"
        );
        assert!(output.capacity() <= 100, "{} bytes", output.capacity());
    }

    /// The provided method of the trait has the same limit.
    #[test]
    fn the_provided_method_checks_the_limit() {
        struct Doubling;
        impl Codec for Doubling {
            fn name(&self) -> &str {
                "doubling"
            }
            fn hdf5_filter_id(&self) -> Option<u16> {
                None
            }
            fn compress(&self, input: &[u8], _level: CompressionLevel) -> Result<Vec<u8>> {
                Ok(input.to_vec())
            }
            fn decompress(&self, input: &[u8], _expected_size: usize) -> Result<Vec<u8>> {
                Ok([input, input].concat())
            }
        }
        let mut output = Vec::new();
        Doubling
            .decompress_into(b"ab", 4, &mut output)
            .expect("four bytes");
        assert_eq!(output, b"abab");
        assert!(matches!(
            Doubling.decompress_into(b"ab", 3, &mut output),
            Err(consus_core::Error::ResourceLimit {
                requested: 4,
                limit: 3,
                ..
            })
        ));
    }
}
