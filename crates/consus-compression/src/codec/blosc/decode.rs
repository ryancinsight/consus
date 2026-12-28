//! Decoding of a container.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use consus_core::{Error, Result};

use super::{
    FLAG_BIT_SHUFFLE, FLAG_BYTE_SHUFFLE, FLAG_NOT_SPLIT, FLAG_RESERVED, FLAG_STORED,
    FORMAT_VERSION, HEADER_SIZE, INNER_SHIFT, INNER_VERSION, blosclz, splits, unsupported,
};
use crate::pipeline::bitshuffle::bit_unshuffle;
use crate::pipeline::shuffle::shuffle_block;
use crate::pipeline::traits::FilterDirection;

/// Decoder of one stream, which has to fill the second slice.
type InnerDecoder = fn(&[u8], &mut [u8]) -> Result<()>;

fn invalid(message: impl core::fmt::Display) -> Error {
    Error::InvalidFormat {
        message: alloc::format!("blosc: {message}"),
    }
}

fn failed(name: &str, error: impl core::fmt::Display) -> Error {
    Error::CompressionError {
        message: alloc::format!("blosc: {name} decompress failed: {error}"),
    }
}

fn wrong_length() -> String {
    "the stream does not have the length of its part of a block".to_string()
}

fn read_u32(data: &[u8], at: usize) -> Option<usize> {
    let bytes = data.get(at..)?.first_chunk()?;
    usize::try_from(u32::from_le_bytes(*bytes)).ok()
}

/// Decode a container of at most `limit` bytes of data into the allocation that
/// `output` has.
pub(super) fn decode(input: &[u8], limit: usize, output: &mut Vec<u8>) -> Result<()> {
    let Some((header, stored)) = input.split_first_chunk::<HEADER_SIZE>() else {
        return Err(invalid(format_args!(
            "{} bytes are too short for a header",
            input.len()
        )));
    };
    let [version, inner_version, flags, typesize, ..] = *header;
    let size = |at| read_u32(header, at).ok_or(Error::Overflow);
    let (data_size, block_size, container_size) = (size(4)?, size(8)?, size(12)?);
    if container_size != input.len() {
        return Err(invalid(format_args!(
            "the header says {container_size} bytes, and there are {}",
            input.len()
        )));
    }
    if version != FORMAT_VERSION || flags & FLAG_RESERVED != 0 {
        return Err(Error::UnsupportedFeature {
            feature: alloc::format!("blosc: format version {version} with flags {flags:#04x}"),
        });
    }
    let past_the_limit = || Error::ResourceLimit {
        what: "decompressed output",
        requested: data_size as u64,
        limit: limit as u64,
    };
    if data_size > limit {
        return Err(past_the_limit());
    }
    if flags & FLAG_STORED != 0 {
        if stored.len() != data_size {
            return Err(invalid(format_args!(
                "{data_size} bytes of stored data, and there are {}",
                stored.len()
            )));
        }
        output.clear();
        output.extend_from_slice(stored);
        return Ok(());
    }
    if data_size == 0 {
        output.clear();
        return Ok(());
    }
    let typesize = usize::from(typesize);
    if block_size == 0 || typesize == 0 {
        return Err(invalid("a size of 0 for blocks or elements"));
    }
    let (inner, most_expansion) = inner_decoder(flags >> INNER_SHIFT)?;
    if inner_version != INNER_VERSION {
        return Err(Error::UnsupportedFeature {
            feature: alloc::format!("blosc: version {inner_version} of the inner format"),
        });
    }
    let blocks = data_size.div_ceil(block_size);
    if blocks > stored.len() / 4 || data_size > stored.len().saturating_mul(most_expansion) {
        return Err(invalid(format_args!(
            "{data_size} bytes in {blocks} blocks cannot be in {} bytes",
            stored.len()
        )));
    }
    output
        .try_reserve_exact(data_size.saturating_sub(output.len()))
        .map_err(|_| past_the_limit())?;
    output.resize(data_size, 0);

    let split = if flags & FLAG_NOT_SPLIT == 0 {
        splits(typesize, block_size).unwrap_or(1)
    } else {
        1
    };
    // An element of one byte has nothing to shuffle, and C-Blosc ignores the bit.
    let by_byte = flags & FLAG_BYTE_SHUFFLE != 0 && typesize > 1;
    let by_bit = !by_byte && flags & FLAG_BIT_SHUFFLE != 0;
    // The streams of a container that C-Blosc wrote do not overlap. If they could, a short
    // container would have a long stream in each block, and take very long to decode.
    let mut left = stored.len();
    let mut shuffled = Vec::new();
    if by_byte || by_bit {
        shuffled.resize(block_size.min(data_size), 0);
    }
    for (index, block) in output.chunks_mut(block_size).enumerate() {
        let start = read_u32(stored, 4 * index).ok_or(Error::Overflow)?;
        let streams = if block.len() == block_size { split } else { 1 };
        if by_byte || by_bit {
            let shuffled = &mut shuffled[..block.len()];
            decode_block(input, start, &mut left, streams, inner, shuffled)?;
            if by_byte {
                shuffle_block(FilterDirection::Reverse, typesize, shuffled, block);
            } else {
                bit_unshuffle(typesize, shuffled, block);
            }
        } else {
            decode_block(input, start, &mut left, streams, inner, block)?;
        }
    }
    Ok(())
}

/// Decode the streams at `at` into equal parts of `block`. All blocks together can have
/// `left` more bytes of streams.
///
/// `block` has a multiple of `streams` bytes in a container that C-Blosc wrote. In
/// another one, the bytes after the last stream are not decoded, so it is an error.
fn decode_block(
    input: &[u8],
    mut at: usize,
    left: &mut usize,
    streams: usize,
    inner: InnerDecoder,
    block: &mut [u8],
) -> Result<()> {
    if !block.len().is_multiple_of(streams) {
        return Err(invalid("a block is not a whole number of elements"));
    }
    for part in block.chunks_exact_mut(block.len() / streams) {
        let stream = read_u32(input, at).and_then(|size| input[at + 4..].get(..size));
        let stream = stream.ok_or_else(|| invalid("a block is not within the container"))?;
        at += 4 + stream.len();
        *left = left
            .checked_sub(4 + stream.len())
            .ok_or_else(|| invalid("its blocks overlap"))?;
        if stream.len() == part.len() {
            part.copy_from_slice(stream);
        } else {
            inner(stream, part)?;
        }
    }
    Ok(())
}

/// The decoder of inner format `code`, and the most bytes that one byte can produce.
fn inner_decoder(code: u8) -> Result<(InnerDecoder, usize)> {
    match code {
        // A byte that extends a match adds 255 to it.
        0 => Ok((decode_blosclz, 255)),
        1 => Ok((decode_lz4, 255)),
        2 => Err(unsupported("snappy")),
        #[cfg(all(feature = "std", any(feature = "deflate", feature = "gzip")))]
        3 => Ok((decode_zlib, crate::codec::flate::MAX_DEFLATE_EXPANSION)),
        #[cfg(not(all(feature = "std", any(feature = "deflate", feature = "gzip"))))]
        3 => Err(unsupported("zlib without the feature `deflate` or `gzip`")),
        // A block of four bytes can be 128 KiB of one byte.
        4 => Ok((decode_zstd, 32 << 10)),
        code => Err(unsupported(&alloc::format!("with code {code}"))),
    }
}

fn decode_blosclz(stream: &[u8], part: &mut [u8]) -> Result<()> {
    blosclz::decode(stream, part).ok_or_else(|| failed("blosclz", "the stream is malformed"))
}

fn decode_lz4(stream: &[u8], part: &mut [u8]) -> Result<()> {
    match lz4_flex::block::decompress_into(stream, part) {
        Ok(size) if size == part.len() => Ok(()),
        Ok(_) => Err(failed("lz4", wrong_length())),
        Err(error) => Err(failed("lz4", error)),
    }
}

#[cfg(all(feature = "std", any(feature = "deflate", feature = "gzip")))]
fn decode_zlib(stream: &[u8], part: &mut [u8]) -> Result<()> {
    let mut decoder = flate2::Decompress::new(true);
    match decoder.decompress(stream, part, flate2::FlushDecompress::Finish) {
        Ok(flate2::Status::StreamEnd) if decoder.total_out() == part.len() as u64 => Ok(()),
        Ok(_) => Err(failed("zlib", wrong_length())),
        Err(error) => Err(failed("zlib", error)),
    }
}

fn decode_zstd(stream: &[u8], part: &mut [u8]) -> Result<()> {
    match zrip::decompress_to_slice(stream, part) {
        Ok(size) if size == part.len() => Ok(()),
        Ok(_) => Err(failed("zstd", wrong_length())),
        Err(error) => Err(failed("zstd", error)),
    }
}
