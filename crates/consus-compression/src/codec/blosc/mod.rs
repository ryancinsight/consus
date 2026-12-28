//! Blosc meta-compressor container codec, HDF5 filter 32001.
//!
//! The format is that of C-Blosc 1.x, which numcodecs, `zarr-python` and the HDF5
//! filter write. All numbers are little-endian.
//!
//! ## Header (16 bytes)
//!
//! | Offset | Size | Content |
//! |--------|------|---------|
//! | 0      | 1    | Version of the container format, 2 |
//! | 1      | 1    | Version of the format of the inner compressor, 1 |
//! | 2      | 1    | Flags |
//! | 3      | 1    | Size of an element in bytes |
//! | 4      | 4    | Size of the data |
//! | 8      | 4    | Size of a block |
//! | 12     | 4    | Size of the container, with this header |
//!
//! | Bit of the flags | Meaning |
//! |------------------|---------|
//! | 0    | Bytes are shuffled |
//! | 1    | The data follows the header as it is, and not shuffled, whatever bits 0 and 2 are |
//! | 2    | Bits are shuffled |
//! | 4    | Blocks are not split |
//! | 5–7  | Inner compressor: 0 `blosclz`, 1 LZ4, 2 Snappy, 3 zlib, 4 Zstandard |
//!
//! ## Blocks
//!
//! After the header there is the offset of each block, from the start of the
//! container. Each block is shuffled by itself. A full block is then split into one
//! stream for each byte of an element, unless bit 4 is set, the element has more than
//! 16 bytes, or a stream would have less than 128. A stream has its compressed size in
//! front, and is stored as it is if that is its size.
//!
//! ## Scope
//!
//! Reads `blosclz`, LZ4, zlib and Zstandard, and writes the last three. zlib needs the
//! feature `deflate` or `gzip`. Snappy, and containers of C-Blosc2 that C-Blosc cannot
//! read, are [`Error::UnsupportedFeature`].

mod blosclz;
mod decode;
mod encode;

use alloc::vec::Vec;

use super::traits::{Codec, CompressionLevel};
use consus_core::{Error, ParseBudget, Result};

const HEADER_SIZE: usize = 16;
const FORMAT_VERSION: u8 = 2;
/// The version of the format of each inner compressor.
const INNER_VERSION: u8 = 1;

const FLAG_BYTE_SHUFFLE: u8 = 0x01;
const FLAG_STORED: u8 = 0x02;
const FLAG_BIT_SHUFFLE: u8 = 0x04;
/// Reserved in C-Blosc, and used by C-Blosc2.
const FLAG_RESERVED: u8 = 0x08;
const FLAG_NOT_SPLIT: u8 = 0x10;
const INNER_SHIFT: u32 = 5;

const MOST_SPLITS: usize = 16;
/// The least size of a stream that a block is split into, and of data to compress.
const LEAST_BUFFER: usize = 128;

/// The number of streams of a full block if it may be split.
fn splits(typesize: usize, block_size: usize) -> Option<usize> {
    (typesize <= MOST_SPLITS && block_size / typesize >= LEAST_BUFFER).then_some(typesize)
}

/// Configuration for the [`BloscCodec`].
///
/// ## Fields
///
/// - `typesize`: element width in bytes used by the shuffle transform.
///   Must be ≥ 1. Default: 1 (no effective shuffle).
/// - `do_shuffle`: enable byte-shuffle preprocessing. Default: `false`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloscConfig {
    /// Element width in bytes for shuffle. Must be ≥ 1.
    pub typesize: u8,
    /// Enable byte-shuffle before compression.
    pub do_shuffle: bool,
}

impl Default for BloscConfig {
    /// Default: `typesize = 1`, `do_shuffle = false`.
    fn default() -> Self {
        Self {
            typesize: 1,
            do_shuffle: false,
        }
    }
}

/// The inner compressor of the blocks that a [`BloscCodec`] writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BloscCompressor {
    /// LZ4, which C-Blosc uses for both `lz4` and `lz4hc`.
    #[default]
    Lz4,
    /// zlib. Needs the feature `deflate` or `gzip`.
    Zlib,
    /// Zstandard.
    Zstd,
}

/// What a [`BloscCodec`] does with a block before it compresses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BloscShuffle {
    /// Nothing.
    #[default]
    None,
    /// Put the bytes with the same position in an element together.
    Byte,
    /// Put the bits with the same position in an element together.
    Bit,
}

/// Blosc meta-compressor container codec (HDF5 filter ID 32001).
///
/// It reads a container of any configuration, since the header has it. See the
/// [module](self) for the format and the inner compressors.
///
/// ## Example
///
/// ```
/// use consus_compression::codec::blosc::{BloscCodec, BloscCompressor, BloscConfig, BloscShuffle};
/// use consus_compression::{Codec, CompressionLevel};
///
/// let data: Vec<u8> = (0..1000_u32).flat_map(u32::to_le_bytes).collect();
/// let codec = BloscCodec::new(BloscConfig { typesize: 4, do_shuffle: true })
///     .with_compressor(BloscCompressor::Zstd);
/// let stored = codec.compress(&data, CompressionLevel(5))?;
/// assert!(stored.len() < data.len() / 4);
/// assert_eq!(BloscCodec::DEFAULT.decompress(&stored, data.len())?, data);
/// # Ok::<(), consus_core::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct BloscCodec {
    typesize: u8,
    shuffle: BloscShuffle,
    compressor: BloscCompressor,
    block_size: Option<core::num::NonZeroUsize>,
}

impl BloscCodec {
    /// Compile-time default instance: LZ4, `typesize = 1`, no shuffle.
    ///
    /// Used by the codec registry for `static` initialization.
    pub const DEFAULT: Self = Self {
        typesize: 1,
        shuffle: BloscShuffle::None,
        compressor: BloscCompressor::Lz4,
        block_size: None,
    };

    /// Create a `BloscCodec` with the given configuration, and LZ4 inside.
    pub fn new(config: BloscConfig) -> Self {
        Self {
            typesize: config.typesize,
            shuffle: if config.do_shuffle {
                BloscShuffle::Byte
            } else {
                BloscShuffle::None
            },
            ..Self::DEFAULT
        }
    }

    /// Write blocks with this inner compressor.
    pub fn with_compressor(self, compressor: BloscCompressor) -> Self {
        Self { compressor, ..self }
    }

    /// Shuffle blocks this way, instead of what [`BloscConfig::do_shuffle`] says.
    pub fn with_shuffle(self, shuffle: BloscShuffle) -> Self {
        Self { shuffle, ..self }
    }

    /// Write blocks of about `bytes` bytes. For 0, which is the default, the size
    /// depends on the level, as in C-Blosc.
    pub fn with_block_size(self, bytes: usize) -> Self {
        Self {
            block_size: core::num::NonZeroUsize::new(bytes),
            ..self
        }
    }
}

impl Default for BloscCodec {
    fn default() -> Self {
        Self::DEFAULT
    }
}

impl Codec for BloscCodec {
    fn name(&self) -> &str {
        "blosc"
    }

    fn hdf5_filter_id(&self) -> Option<u16> {
        Some(32001)
    }

    /// Compress `input` at a level from 0, which stores it, to 9.
    ///
    /// Data that does not get shorter is stored, so the result has at most 16 bytes
    /// more than `input`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] if `typesize` is 0, [`Error::Overflow`] for 2 GiB of
    /// data, and [`Error::UnsupportedFeature`] for zlib without its feature.
    fn compress(&self, input: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
        encode::encode(self, input, level)
    }

    /// Decompress `input`, which is a container without a byte more, if it has at most `expected_size` bytes, or 64 MiB if that
    /// is more.
    fn decompress(&self, input: &[u8], expected_size: usize) -> Result<Vec<u8>> {
        let limit = expected_size.max(ParseBudget::DEFAULT.max_alloc_bytes);
        let mut output = Vec::new();
        decode::decode(input, limit, &mut output)?;
        Ok(output)
    }

    fn decompress_into(&self, input: &[u8], limit: usize, output: &mut Vec<u8>) -> Result<()> {
        decode::decode(input, limit, output)
    }
}

/// Inner compressor `name` needs a feature, or is not implemented.
fn unsupported(name: &str) -> Error {
    Error::UnsupportedFeature {
        feature: alloc::format!("blosc: the inner compressor {name}"),
    }
}

#[cfg(test)]
mod tests;
