#[cfg(feature = "alloc")]
use alloc::{collections::BTreeMap, vec, vec::Vec};

#[cfg(feature = "std")]
use crate::codec::CodecPipeline;
#[cfg(feature = "std")]
use crate::codec::default_registry;
use crate::metadata::Codec;
use consus_core::Result;

use super::ShardError;

/// The size of an entry of the shard index: the offset and the length of a chunk.
#[cfg(feature = "alloc")]
pub(crate) const INDEX_ENTRY: usize = 16;

/// Compute the row-major linear index for inner chunk coordinates within a shard.
///
/// `linear = sum_i( coords[i] * product(inner_per_dim[i+1..]) )`
#[must_use]
pub fn inner_linear_index(coords: &[usize], inner_per_dim: &[usize]) -> usize {
    let mut linear = 0usize;
    for (i, &coord) in coords.iter().enumerate() {
        let stride: usize = if i + 1 < inner_per_dim.len() {
            inner_per_dim[i + 1..].iter().product()
        } else {
            1
        };
        linear += coord * stride;
    }
    linear
}

/// Read and decompress a single inner chunk from a shard byte slice.
///
/// ## Layout
///
/// The shard index occupies the last `total_inner_chunks * 16` bytes of `shard_data`.
/// Each index entry is `(offset: u64 LE, nbytes: u64 LE)`.
/// Uninitialized chunks have `(u64::MAX, u64::MAX)` and return an empty `Vec`.
///
/// ## Returns
///
/// The decompressed inner chunk bytes, or an empty `Vec` for uninitialized chunks.
/// They can be far longer than the shard, since the size of an inner chunk is not
/// known here.
///
/// `element_size` is the size of what the byte order applies to, as for
/// [`CodecPipeline::with_element_size`](crate::codec::CodecPipeline::with_element_size):
/// that of a number, so 4 for `complex64`, and 4 for the characters of `<U5`. It is
/// required rather than defaulted because the inner codec chain runs the `bytes`
/// codec, which needs it to swap byte order.
#[cfg(feature = "alloc")]
pub fn read_inner_chunk_from_shard(
    shard_data: &[u8],
    inner_linear_idx: usize,
    total_inner_chunks: usize,
    inner_codecs: &[Codec],
    element_size: usize,
) -> Result<Vec<u8>> {
    let Some(stored) = stored_inner_chunk(shard_data, inner_linear_idx, total_inner_chunks)? else {
        return Ok(Vec::new());
    };
    if inner_codecs.is_empty() {
        return Ok(stored.to_vec());
    }
    #[cfg(not(feature = "std"))]
    return Err(consus_core::Error::UnsupportedFeature {
        feature: alloc::string::String::from("shard_codec_requires_std"),
    });
    #[cfg(feature = "std")]
    return CodecPipeline::new(inner_codecs.to_vec())
        .with_element_size(element_size)
        .decompress(stored, default_registry());
}

/// The bytes of an inner chunk in a shard, or `None` for an uninitialized one.
///
/// [`read_inner_chunk_from_shard`] has the layout.
#[cfg(feature = "alloc")]
pub(crate) fn stored_inner_chunk(
    shard_data: &[u8],
    inner_linear_idx: usize,
    total_inner_chunks: usize,
) -> Result<Option<&[u8]>> {
    let index_size = total_inner_chunks.saturating_mul(INDEX_ENTRY);
    if shard_data.len() < index_size {
        return Err(ShardError::ShardTooSmall {
            shard_size: shard_data.len() as u64,
            index_size: index_size as u64,
        }
        .into());
    }
    let index_start = shard_data.len() - index_size;
    let entry_offset = index_start + inner_linear_idx.saturating_mul(16);
    if entry_offset + 16 > shard_data.len() {
        return Err(ShardError::ChunkOutOfBounds {
            coords: vec![inner_linear_idx],
            grid: vec![total_inner_chunks],
        }
        .into());
    }
    let offset = u64::from_le_bytes(
        shard_data[entry_offset..entry_offset + 8]
            .try_into()
            .expect("8-byte slice for u64 deserialization"),
    );
    let length = u64::from_le_bytes(
        shard_data[entry_offset + 8..entry_offset + 16]
            .try_into()
            .expect("8-byte slice for u64 deserialization"),
    );
    if offset == u64::MAX && length == u64::MAX {
        return Ok(None);
    }
    let start = offset as usize;
    let end = start.saturating_add(length as usize);
    if end > index_start {
        return Err(ShardError::InvalidChunkEntry {
            coords: vec![inner_linear_idx],
            offset,
            length,
            shard_size: shard_data.len() as u64,
        }
        .into());
    }
    Ok(Some(&shard_data[start..end]))
}

/// Assemble a shard file from a map of compressed inner chunks.
///
/// ## Layout
///
/// `[inner_chunk_0][inner_chunk_1]...[inner_chunk_N-1][shard_index]`
///
/// Index entries use absolute byte offsets from the start of the shard file.
/// Uninitialized entries use `(u64::MAX, u64::MAX)`.
///
/// ## Parameters
///
/// - `inner_chunks`: `linear_idx -> compressed_chunk_bytes`.
/// - `total_inner_chunks`: total number of inner chunk slots (index entries).
///
/// # Panics
///
/// If there is no memory for the shard.
#[cfg(feature = "alloc")]
pub fn write_shard(inner_chunks: &BTreeMap<usize, Vec<u8>>, total_inner_chunks: usize) -> Vec<u8> {
    try_write_shard(inner_chunks, total_inner_chunks).expect("memory for the shard")
}

/// [`write_shard`], or `None` if there is no memory for the shard.
#[cfg(feature = "alloc")]
pub(crate) fn try_write_shard(
    inner_chunks: &BTreeMap<usize, Vec<u8>>,
    total_inner_chunks: usize,
) -> Option<Vec<u8>> {
    let stored = || inner_chunks.range(..total_inner_chunks);
    let index_start = stored().map(|(_, chunk)| chunk.len()).sum::<usize>();
    let size = total_inner_chunks
        .checked_mul(INDEX_ENTRY)?
        .checked_add(index_start)?;
    let mut shard = Vec::new();
    shard.try_reserve_exact(size).ok()?;
    for (_, chunk) in stored() {
        shard.extend_from_slice(chunk);
    }
    // An entry of ones is a chunk that is not in the shard.
    shard.resize(size, 0xFF);
    let mut offset = 0;
    for (&number, chunk) in stored() {
        let entry = &mut shard[index_start + number * INDEX_ENTRY..][..INDEX_ENTRY];
        let (start, length) = entry.split_at_mut(INDEX_ENTRY / 2);
        start.copy_from_slice(&(offset as u64).to_le_bytes());
        length.copy_from_slice(&(chunk.len() as u64).to_le_bytes());
        offset += chunk.len();
    }
    Some(shard)
}
