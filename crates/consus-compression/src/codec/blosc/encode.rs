//! Encoding of a container.

use alloc::vec::Vec;

use consus_core::{Error, Result};

use super::{
    BloscCodec, BloscCompressor, BloscShuffle, FLAG_BIT_SHUFFLE, FLAG_BYTE_SHUFFLE, FLAG_NOT_SPLIT,
    FLAG_STORED, FORMAT_VERSION, HEADER_SIZE, INNER_SHIFT, INNER_VERSION, LEAST_BUFFER, splits,
};
use crate::codec::traits::CompressionLevel;
use crate::pipeline::bitshuffle::bit_shuffle;
use crate::pipeline::shuffle::shuffle_block;
use crate::pipeline::traits::FilterDirection;

/// The size of a block at level 2, that of an L1 cache.
const BLOCK: usize = 32 << 10;
/// The most data: the size of the container has to fit an `i32` of C-Blosc.
const MOST_DATA: usize = i32::MAX as usize - HEADER_SIZE;

pub(super) fn encode(codec: &BloscCodec, input: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
    let typesize = usize::from(codec.typesize);
    if typesize == 0 {
        return Err(Error::InvalidFormat {
            message: "blosc: the size of an element is 0".into(),
        });
    }
    if input.len() > MOST_DATA {
        return Err(Error::Overflow);
    }
    let level = level.0.clamp(0, 9).unsigned_abs();
    let forced = codec.block_size.map(core::num::NonZeroUsize::get);
    let block_size = block_size(codec.compressor, level, typesize, input.len(), forced);
    let split = split(codec.compressor, typesize, block_size);
    let shuffle = match codec.shuffle {
        BloscShuffle::None => 0,
        BloscShuffle::Byte => FLAG_BYTE_SHUFFLE,
        BloscShuffle::Bit => FLAG_BIT_SHUFFLE,
    };
    let inner = match codec.compressor {
        BloscCompressor::Lz4 => 1,
        BloscCompressor::Zlib => 3,
        BloscCompressor::Zstd => 4,
    };
    let not_split = if split.is_none() { FLAG_NOT_SPLIT } else { 0 };
    let flags = shuffle | not_split | (inner << INNER_SHIFT);

    let mut output = Vec::with_capacity(HEADER_SIZE + input.len());
    output.extend_from_slice(&[FORMAT_VERSION, INNER_VERSION, flags, codec.typesize]);
    for size in [input.len(), block_size, 0] {
        output.extend_from_slice(&number(size));
    }
    let compressed = level > 0
        && input.len() >= LEAST_BUFFER
        && compress_blocks(
            codec,
            input,
            level,
            block_size,
            split.unwrap_or(1),
            &mut output,
        )?;
    if !compressed {
        output.truncate(HEADER_SIZE);
        output.extend_from_slice(input);
        output[2] |= FLAG_STORED;
    }
    let size = number(output.len());
    output[12..HEADER_SIZE].copy_from_slice(&size);
    Ok(output)
}

/// A size below [`MOST_DATA`] and a header.
fn number(size: usize) -> [u8; 4] {
    (size as u32).to_le_bytes()
}

/// Append the offsets and the blocks to the header in `output`. False if that has as
/// many bytes as the data.
fn compress_blocks(
    codec: &BloscCodec,
    input: &[u8],
    level: u32,
    block_size: usize,
    split: usize,
    output: &mut Vec<u8>,
) -> Result<bool> {
    let typesize = usize::from(codec.typesize);
    let most = HEADER_SIZE + input.len();
    let blocks = input.len().div_ceil(block_size);
    output.resize(HEADER_SIZE + 4 * blocks, 0);
    let filtered =
        codec.shuffle == BloscShuffle::Bit || (codec.shuffle == BloscShuffle::Byte && typesize > 1);
    let mut shuffled = Vec::new();
    if filtered {
        shuffled.resize(block_size, 0);
    }
    let mut stream = Vec::new();
    for (index, block) in input.chunks(block_size).enumerate() {
        let start = number(output.len());
        output[HEADER_SIZE + 4 * index..][..4].copy_from_slice(&start);
        let data = if filtered {
            let shuffled = &mut shuffled[..block.len()];
            if codec.shuffle == BloscShuffle::Bit {
                bit_shuffle(typesize, block, shuffled);
            } else {
                shuffle_block(FilterDirection::Forward, typesize, block, shuffled);
            }
            &*shuffled
        } else {
            block
        };
        let streams = if block.len() == block_size { split } else { 1 };
        for part in data.chunks_exact(data.len() / streams) {
            let size = compress_stream(codec.compressor, level, part, &mut stream)?;
            // A stream of the size of the data would be read as data.
            let stored = if size < part.len() {
                &stream[..size]
            } else {
                part
            };
            if output.len() + 4 + stored.len() >= most {
                return Ok(false);
            }
            output.extend_from_slice(&number(stored.len()));
            output.extend_from_slice(stored);
        }
    }
    Ok(true)
}

/// Compress `part` into the front of `stream`, which grows as needed.
fn compress_stream(
    compressor: BloscCompressor,
    level: u32,
    part: &[u8],
    stream: &mut Vec<u8>,
) -> Result<usize> {
    let failed = |name: &str, error: &dyn core::fmt::Display| Error::CompressionError {
        message: alloc::format!("blosc: {name} compress failed: {error}"),
    };
    let room = match compressor {
        BloscCompressor::Lz4 => lz4_flex::block::get_maximum_output_size(part.len()),
        BloscCompressor::Zstd => zrip::compress_bound(part.len()),
        // One that is longer than the data is not used.
        BloscCompressor::Zlib => part.len(),
    };
    if stream.len() < room {
        stream.resize(room, 0);
    }
    match compressor {
        BloscCompressor::Lz4 => {
            lz4_flex::block::compress_into(part, stream).map_err(|error| failed("lz4", &error))
        }
        BloscCompressor::Zstd => {
            // The levels of C-Blosc, 2n - 1, up to the best that `zrip` has.
            let level = (2 * level.cast_signed() - 1).min(4);
            zrip::compress_into(part, stream, level).map_err(|error| failed("zstd", &error))
        }
        #[cfg(all(feature = "std", any(feature = "deflate", feature = "gzip")))]
        BloscCompressor::Zlib => {
            let mut encoder = flate2::Compress::new(flate2::Compression::new(level), true);
            let status = encoder
                .compress(part, &mut stream[..room], flate2::FlushCompress::Finish)
                .map_err(|error| failed("zlib", &error))?;
            Ok(match status {
                flate2::Status::StreamEnd => encoder.total_out() as usize,
                _ => part.len(),
            })
        }
        #[cfg(not(all(feature = "std", any(feature = "deflate", feature = "gzip"))))]
        BloscCompressor::Zlib => Err(super::unsupported(
            "zlib without the feature `deflate` or `gzip`",
        )),
    }
}

/// The number of streams of a full block. C-Blosc does not split for Zstandard.
fn split(compressor: BloscCompressor, typesize: usize, block_size: usize) -> Option<usize> {
    splits(typesize, block_size).filter(|_| compressor != BloscCompressor::Zstd)
}

/// The size of a block that C-Blosc 1.21 uses, which is a multiple of `typesize`
/// unless it is less than that.
fn block_size(
    compressor: BloscCompressor,
    level: u32,
    typesize: usize,
    data: usize,
    forced: Option<usize>,
) -> usize {
    if data < typesize {
        return data.max(1);
    }
    let dense = compressor != BloscCompressor::Lz4;
    let mut size = match forced {
        Some(size) => size.max(LEAST_BUFFER),
        None if data < BLOCK => data,
        None => {
            let base = if dense { 2 * BLOCK } else { BLOCK };
            match level {
                0 => base / 4,
                1 => base / 2,
                2 => base,
                3 => 2 * base,
                4 | 5 => 4 * base,
                9 if dense => 16 * base,
                _ => 8 * base,
            }
        }
    };
    if level > 0 && split(compressor, typesize, size).is_some() {
        size = (size.min(256 << 10) * typesize).clamp(64 << 10, 1 << 20);
    }
    size = size.min(data);
    if size > typesize {
        size -= size % typesize;
    }
    size
}
