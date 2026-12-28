//! Sharded (v3) read/write paths, decomposing shards into inner chunks.

#[cfg(feature = "alloc")]
use super::{
    ChunkCodecs, ChunkLayout, ChunkRegions, PaddedChunk, Span, check_extents, checked_chunk_bytes,
    chunk_key_for_array, strides, try_expand_fill_value,
};
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::metadata::{ArrayMetadata, Codec};
#[cfg(feature = "alloc")]
use crate::shard::{ShardIndex, ShardingConfig};
#[cfg(feature = "alloc")]
use crate::store::Store;
#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, string::ToString, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::ParseBudget;

/// The index of a shard, and where the inner chunks are in it.
#[cfg(feature = "alloc")]
struct InnerGrid {
    /// The number of inner chunks in a shard.
    chunks: usize,
    index: ShardIndex,
    strides: Vec<usize>,
}

#[cfg(feature = "alloc")]
impl InnerGrid {
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if the inner chunks have another number of
    /// dimensions than the shards, or a zero, and [`ChunkError::ChunkSizeOverflow`]
    /// if the index is larger than a buffer can be, and
    /// [`ChunkError::InvalidCodecConfiguration`] if `codecs` declare an index that is
    /// not supported.
    fn new(
        shards: &[usize],
        config: &ShardingConfig,
        codecs: &[Codec],
    ) -> Result<Self, ChunkError> {
        check_extents(&config.inner_chunk_shape, shards.len())?;
        let per_dim = config.inner_chunks_per_dim(shards);
        let total = per_dim
            .iter()
            .try_fold(1usize, |total, &count| total.checked_mul(count))
            .ok_or(ChunkError::ChunkSizeOverflow)?;
        let index = ShardIndex::declared(codecs, total)
            .map_err(ChunkError::from_compression)?
            .ok_or(ChunkError::ChunkSizeOverflow)?;
        Ok(Self {
            chunks: total,
            index,
            strides: strides(per_dim.into_iter(), 'C'),
        })
    }

    /// The number of an inner chunk in the index of the shard.
    fn number(&self, spans: &[Span]) -> usize {
        spans
            .iter()
            .zip(&self.strides)
            .map(|(span, stride)| span.chunk * stride)
            .sum()
    }
}

/// The `elements` elements that `shards` visit, with the shards of the array as chunks.
#[cfg(feature = "alloc")]
pub(crate) fn read_regions_sharded<S: Store, R: ChunkRegions>(
    store: &S,
    array_key: &str,
    mut shards: R,
    elements: u64,
    meta: &ArrayMetadata,
    shard_cfg: &ShardingConfig,
    budget: &ParseBudget,
) -> Result<Vec<u8>, ChunkError> {
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    let mut layout = ChunkLayout::new(&shard_cfg.inner_chunk_shape, 'C', element_size)?;
    let grid = InnerGrid::new(&meta.chunks, shard_cfg, &meta.codecs)?;
    let mut output = try_expand_fill_value(&meta.fill_value, &meta.dtype, elements, budget)?;
    // The most that an inner chunk may decode to. As in an array without shards, a
    // size over the budget is an error if there is a chunk.
    let chunk_bytes = checked_chunk_bytes(layout.elements(), element_size, budget);
    let codecs = ChunkCodecs::new(&shard_cfg.inner_codecs, &meta.dtype);
    let mut coords: Vec<u64> = Vec::new();

    while shards.advance() {
        coords.clear();
        coords.extend(shards.spans().iter().map(|span| span.chunk as u64));
        let key = chunk_key_for_array(array_key, &coords, &meta.chunk_key_encoding);
        let shard = match store.get(&key) {
            Ok(shard) => shard,
            Err(consus_core::Error::NotFound { .. }) => {
                output.leave_unwritten()?;
                continue;
            }
            Err(error) => return Err(ChunkError::StoreError(error.to_string())),
        };

        let shard = grid
            .index
            .open(&shard)
            .map_err(|_| ChunkError::DecompressFailed)?;
        let mut inner = shards.inside(&shard_cfg.inner_chunk_shape)?;
        while inner.advance() {
            let Some(stored) = shard
                .chunk(grid.number(inner.spans()))
                .map_err(|_| ChunkError::DecompressFailed)?
            else {
                output.leave_unwritten()?;
                continue;
            };
            let chunk = codecs.decode(Cow::Borrowed(stored), chunk_bytes.clone()?)?;
            if chunk.is_empty() {
                output.leave_unwritten()?;
                continue;
            }
            let chunk_strides = layout.strides_in(chunk.len(), inner.spans())?;
            inner.gather(element_size, (&chunk, chunk_strides), &mut output.bytes)?;
        }
    }
    Ok(output.bytes)
}

/// Writes `data` to the elements that `shards` visit, with the shards of the array as
/// chunks. Its size is that of the selection.
///
/// A shard of which the selection has every element in the array is replaced. Any other
/// is read, and the inner chunks that the selection does not touch are copied as they are
/// stored.
///
/// The caller checks the size of an inner chunk, if the metadata is not its own.
#[cfg(feature = "alloc")]
pub(crate) fn write_regions_sharded<S: Store, R: ChunkRegions>(
    store: &mut S,
    array_key: &str,
    mut shards: R,
    meta: &ArrayMetadata,
    shard_cfg: &ShardingConfig,
    data: &[u8],
) -> Result<(), ChunkError> {
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    let mut layout = ChunkLayout::new(&shard_cfg.inner_chunk_shape, 'C', element_size)?;
    let grid = InnerGrid::new(&meta.chunks, shard_cfg, &meta.codecs)?;
    // An element can have a stated size that no fill value should be made for.
    if shards.is_empty() {
        return Ok(());
    }
    let codecs = ChunkCodecs::new(&shard_cfg.inner_codecs, &meta.dtype);
    let mut padded = PaddedChunk::new(meta, &layout);
    let mut coords: Vec<u64> = Vec::new();

    while shards.advance() {
        coords.clear();
        coords.extend(shards.spans().iter().map(|span| span.chunk as u64));
        let key = chunk_key_for_array(array_key, &coords, &meta.chunk_key_encoding);

        let stored = if shards.spans().iter().all(Span::has_all) {
            None
        } else {
            match store.get(&key) {
                Ok(shard) => Some(shard),
                Err(consus_core::Error::NotFound { .. }) => None,
                Err(error) => return Err(ChunkError::StoreError(error.to_string())),
            }
        };
        // The inner chunks by number, of which the index has as many.
        let mut inner_chunks: Vec<Option<Cow<'_, [u8]>>> = Vec::new();
        inner_chunks
            .try_reserve_exact(grid.chunks)
            .map_err(|_| ChunkError::AllocationFailed)?;
        inner_chunks.resize(grid.chunks, None);
        if let Some(stored) = &stored {
            let shard = grid.index.open(stored);
            let shard = shard.map_err(|_| ChunkError::DecompressFailed)?;
            // Entries that overlap would make the new shard larger than the stored one,
            // up to its size for each entry.
            let mut left = shard.data_size();
            for chunk in shard.chunks() {
                let (number, chunk) = chunk.map_err(|_| ChunkError::DecompressFailed)?;
                left = left
                    .checked_sub(chunk.len())
                    .ok_or(ChunkError::DecompressFailed)?;
                inner_chunks[number] = Some(Cow::Borrowed(chunk));
            }
        }

        // An inner chunk that has no element in the array is not in the walk, and is
        // not added to the shard.
        let mut inner = shards.inside(&shard_cfg.inner_chunk_shape)?;
        while inner.advance() {
            let spans = inner.spans();
            let number = grid.number(spans);
            let mut changed = match &inner_chunks[number] {
                Some(stored) if !spans.iter().all(Span::has_all) => {
                    let chunk = codecs.decode(Cow::Borrowed(stored.as_ref()), layout.bytes())?;
                    (!chunk.is_empty()).then(|| chunk.into_owned())
                }
                _ => None,
            };
            let chunk = match &mut changed {
                Some(chunk) => chunk.as_mut_slice(),
                None => padded.for_region(spans)?,
            };
            let chunk_strides = layout.strides_in(chunk.len(), spans)?;
            inner.scatter(element_size, data, (chunk, chunk_strides))?;
            let encoded = codecs.encode(chunk)?.into_owned();
            inner_chunks[number] = Some(Cow::Owned(encoded));
        }
        let inner_chunks = inner_chunks.iter().enumerate();
        let shard = grid
            .index
            .write(inner_chunks.filter_map(|(number, chunk)| Some((number, chunk.as_deref()?))))
            .ok_or(ChunkError::AllocationFailed)?;
        store
            .set(&key, &shard)
            .map_err(|error| ChunkError::StoreError(error.to_string()))?;
    }
    Ok(())
}
