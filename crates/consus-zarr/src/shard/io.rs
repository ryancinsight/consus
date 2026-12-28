#[cfg(feature = "alloc")]
use alloc::{collections::BTreeMap, vec::Vec};

#[cfg(feature = "std")]
use crate::codec::CodecPipeline;
#[cfg(feature = "std")]
use crate::codec::default_registry;
use crate::metadata::Codec;
use consus_core::Result;

use super::ShardError;
#[cfg(feature = "alloc")]
use super::index::ShardIndex;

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
/// This is an index without `index_codecs`. [`read_array`](crate::chunk::read_array)
/// reads one with the codecs and at the location that the array declares.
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
    let Some(index) = ShardIndex::raw(total_inner_chunks) else {
        return Err(ShardError::ShardTooSmall {
            shard_size: shard_data.len() as u64,
            index_size: u64::MAX,
        }
        .into());
    };
    let Some(stored) = index.open(shard_data)?.chunk(inner_linear_idx)? else {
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

/// Assemble a shard file from a map of compressed inner chunks.
///
/// ## Layout
///
/// `[inner_chunk_0][inner_chunk_1]...[inner_chunk_N-1][shard_index]`
///
/// Index entries use absolute byte offsets from the start of the shard file.
/// Uninitialized entries use `(u64::MAX, u64::MAX)`.
///
/// This is an index without `index_codecs`. [`write_array`](crate::chunk::write_array)
/// writes one with the codecs and at the location that the array declares.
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
    ShardIndex::raw(total_inner_chunks)
        .and_then(|index| {
            let stored = inner_chunks.range(..total_inner_chunks);
            index.write(stored.map(|(&number, chunk)| (number, chunk.as_slice())))
        })
        .expect("memory for the shard")
}
