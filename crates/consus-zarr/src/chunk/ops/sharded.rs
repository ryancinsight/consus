//! Sharded (v3) read/write paths, decomposing shards into inner chunks.

#[cfg(feature = "alloc")]
use super::{
    ChunkCodecs, ChunkLayout, ChunkWalk, PaddedChunk, RegionCopy, Span, check_extents,
    checked_chunk_bytes, chunk_key_for_array, selected_elements, strides, try_expand_fill_value,
};
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::chunk::selection::Selection;
#[cfg(feature = "alloc")]
use crate::metadata::ArrayMetadata;
#[cfg(feature = "alloc")]
use crate::shard::{INDEX_ENTRY, ShardingConfig, stored_inner_chunk, try_write_shard};
#[cfg(feature = "alloc")]
use crate::store::Store;
#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, collections::BTreeMap, string::ToString, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::ParseBudget;

/// Where the inner chunks of a shard are in its index.
#[cfg(feature = "alloc")]
struct InnerGrid {
    /// The number of inner chunks in a shard.
    total: usize,
    strides: Vec<usize>,
}

#[cfg(feature = "alloc")]
impl InnerGrid {
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if the inner chunks have another number of
    /// dimensions than the shards, or a zero, and [`ChunkError::ChunkSizeOverflow`]
    /// if the index is larger than a buffer can be.
    fn new(shards: &[usize], config: &ShardingConfig) -> Result<Self, ChunkError> {
        check_extents(&config.inner_chunk_shape, shards.len())?;
        let per_dim = config.inner_chunks_per_dim(shards);
        let total = per_dim
            .iter()
            .try_fold(1usize, |total, &count| total.checked_mul(count))
            // A buffer has at most `isize::MAX` bytes.
            .filter(|&total| total <= isize::MAX as usize / INDEX_ENTRY)
            .ok_or(ChunkError::ChunkSizeOverflow)?;
        Ok(Self {
            total,
            strides: strides(per_dim.into_iter(), 'C'),
        })
    }

    /// The number of an inner chunk in the index of the shard.
    fn index(&self, spans: &[Span]) -> usize {
        spans
            .iter()
            .zip(&self.strides)
            .map(|(span, stride)| span.chunk * stride)
            .sum()
    }
}

#[cfg(feature = "alloc")]
pub(crate) fn read_array_sharded<S: Store>(
    store: &S,
    array_key: &str,
    selection: &Selection,
    meta: &ArrayMetadata,
    shard_cfg: &ShardingConfig,
    budget: &ParseBudget,
) -> Result<Vec<u8>, ChunkError> {
    let steps = selection.normalized_steps(&meta.shape)?;
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    let mut layout = ChunkLayout::new(&shard_cfg.inner_chunk_shape, 'C', element_size)?;
    let mut shards = ChunkWalk::new(&steps, &meta.shape, &meta.chunks)?;
    let grid = InnerGrid::new(&meta.chunks, shard_cfg)?;
    let mut output = try_expand_fill_value(
        &meta.fill_value,
        &meta.dtype,
        selected_elements(&steps),
        budget,
    )?;
    let output_strides = strides(steps.iter().map(|step| step.count as usize), 'C');
    // The most that an inner chunk may decode to. As in an array without shards, a
    // size over the budget is an error if there is a chunk.
    let chunk_bytes = checked_chunk_bytes(layout.elements(), element_size, budget);
    let codecs = ChunkCodecs::new(&shard_cfg.inner_codecs, &meta.dtype);
    let mut region = RegionCopy::new(element_size);
    let mut coords: Vec<u64> = Vec::new();

    while let Some(spans) = shards.next() {
        coords.clear();
        coords.extend(spans.iter().map(|span| span.chunk as u64));
        let key = chunk_key_for_array(array_key, &coords, &meta.chunk_key_encoding);
        let shard = match store.get(&key) {
            Ok(shard) => shard,
            Err(consus_core::Error::NotFound { .. }) => continue,
            Err(error) => return Err(ChunkError::StoreError(error.to_string())),
        };

        let mut inner = shards.inside(&shard_cfg.inner_chunk_shape)?;
        while let Some(spans) = inner.next() {
            let Some(stored) = stored_inner_chunk(&shard, grid.index(spans), grid.total)
                .map_err(|_| ChunkError::DecompressFailed)?
            else {
                continue;
            };
            let chunk = codecs.decode(Cow::Borrowed(stored), chunk_bytes.clone()?)?;
            if chunk.is_empty() {
                continue;
            }
            let chunk_strides = layout.strides_in(chunk.len(), spans)?;
            region.gather(
                spans,
                (&chunk, chunk_strides),
                (&mut output, &output_strides),
            )?;
        }
    }
    Ok(output)
}

#[cfg(feature = "alloc")]
pub(crate) fn write_array_sharded<S: Store>(
    store: &mut S,
    array_key: &str,
    meta: &ArrayMetadata,
    data: &[u8],
    shard_cfg: &ShardingConfig,
) -> Result<(), ChunkError> {
    let steps = Selection::full(meta.shape.len()).normalized_steps(&meta.shape)?;
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    if data.len() as u64 != selected_elements(&steps).saturating_mul(element_size as u64) {
        return Err(ChunkError::UnexpectedLength);
    }
    let mut layout = ChunkLayout::new(&shard_cfg.inner_chunk_shape, 'C', element_size)?;
    let mut shards = ChunkWalk::new(&steps, &meta.shape, &meta.chunks)?;
    let grid = InnerGrid::new(&meta.chunks, shard_cfg)?;
    if selected_elements(&steps) == 0 {
        return Ok(());
    }
    let data_strides = strides(meta.shape.iter().copied(), 'C');
    let codecs = ChunkCodecs::new(&shard_cfg.inner_codecs, &meta.dtype);
    let mut padded = PaddedChunk::new(&meta.fill_value, &layout);
    let mut region = RegionCopy::new(element_size);
    let mut coords: Vec<u64> = Vec::new();

    while let Some(spans) = shards.next() {
        coords.clear();
        coords.extend(spans.iter().map(|span| span.chunk as u64));

        // An inner chunk that has no element in the array is not in the walk, and
        // not in the shard.
        let mut inner_chunks = BTreeMap::new();
        let mut inner = shards.inside(&shard_cfg.inner_chunk_shape)?;
        while let Some(spans) = inner.next() {
            let chunk = padded.for_region(spans)?;
            let chunk_strides = layout.strides_in(chunk.len(), spans)?;
            region.scatter(spans, (data, &data_strides), (chunk, chunk_strides))?;
            inner_chunks.insert(grid.index(spans), codecs.encode(chunk)?.into_owned());
        }
        let shard =
            try_write_shard(&inner_chunks, grid.total).ok_or(ChunkError::AllocationFailed)?;
        let key = chunk_key_for_array(array_key, &coords, &meta.chunk_key_encoding);
        store
            .set(&key, &shard)
            .map_err(|error| ChunkError::StoreError(error.to_string()))?;
    }
    Ok(())
}
