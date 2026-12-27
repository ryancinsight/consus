//! Codec trait, compression level, and codec identifiers.
//!
//! ## Contract
//!
//! - `compress` produces output that `decompress` can invert exactly.
//! - `decompress` must validate the compressed stream and return
//!   `Error::CompressionError` on malformed input rather than producing garbage.
//! - Buffer sizing: callers provide output buffers. Implementations write into
//!   the buffer and return the number of bytes written.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use consus_core::Result;

/// Compression level hint.
///
/// Codecs interpret this value according to their own scale.
/// Out-of-range values are clamped to the codec's valid range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionLevel(pub i32);

impl Default for CompressionLevel {
    fn default() -> Self {
        CompressionLevel(6) // typical default for deflate
    }
}

/// A compression/decompression codec.
///
/// ## Contract
///
/// - `compress` produces output that `decompress` can invert exactly.
/// - `decompress` must validate the compressed stream and return `Error::CompressionError`
///   on malformed input rather than producing garbage.
pub trait Codec: Send + Sync {
    /// Human-readable name of this codec (e.g., "deflate", "zstd").
    fn name(&self) -> &str;

    /// HDF5 filter ID, if applicable.
    fn hdf5_filter_id(&self) -> Option<u16>;

    /// Compress `input` and return the compressed bytes.
    ///
    /// # Errors
    ///
    /// Returns `Error::CompressionError` on codec failure.
    #[cfg(feature = "alloc")]
    fn compress(&self, input: &[u8], level: CompressionLevel) -> Result<Vec<u8>>;

    /// Decompress `input` and return the decompressed bytes.
    ///
    /// The DEFLATE codecs treat `expected_size` as a capacity hint: it only
    /// sizes the initial reservation (see `codec::flate::FlateFraming::ceiling`
    /// for the output limit). Other codecs may compare it or ignore it.
    ///
    /// # Errors
    ///
    /// Returns `Error::CompressionError` on malformed input and
    /// `Error::ResourceLimit` when the output would exceed a bound of the
    /// codec or cannot be allocated.
    #[cfg(feature = "alloc")]
    fn decompress(&self, input: &[u8], expected_size: usize) -> Result<Vec<u8>>;

    /// Decompress `input` into `output`, replacing its content, if the result
    /// has at most `limit` bytes.
    ///
    /// Unlike the size that [`decompress`](Self::decompress) takes, `limit` is
    /// not a hint. It is for a caller that knows the size of the result, and
    /// whose input may expand to more. The codecs of this crate stop at the
    /// limit. The `deflate`, `zlib`, `zstd` and `lz4` codecs decode into the
    /// allocation that `output` has, for a caller that decodes many streams in
    /// turn. The provided method checks the length of what `decompress` returns.
    ///
    /// The content of `output` is unspecified after an error.
    ///
    /// # Errors
    ///
    /// Those of [`decompress`](Self::decompress), and `Error::ResourceLimit` when
    /// the result has more than `limit` bytes.
    #[cfg(feature = "alloc")]
    fn decompress_into(&self, input: &[u8], limit: usize, output: &mut Vec<u8>) -> Result<()> {
        *output = self.decompress(input, limit)?;
        if output.len() > limit {
            return Err(consus_core::Error::ResourceLimit {
                what: "decompressed output",
                requested: output.len() as u64,
                limit: limit as u64,
            });
        }
        Ok(())
    }
}

/// Identifies a codec by either its HDF5 filter ID or a string name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CodecId {
    /// HDF5 filter identifier (e.g., 1 = deflate, 32004 = lz4, 32015 = zstd).
    FilterId(u16),
    /// String identifier (e.g., "blosc", "gzip" — used by Zarr).
    #[cfg(feature = "alloc")]
    Name(alloc::string::String),
}
