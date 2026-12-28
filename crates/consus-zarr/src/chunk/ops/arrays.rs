//! Whole-array and selection read/write paths.

#[cfg(feature = "alloc")]
use super::{
    ChunkCodecs, ChunkLayout, ChunkRegions, PaddedChunk, PointWalk, SlabWalk, Span,
    checked_chunk_bytes, chunk_key_for_array, chunk_order, full_chunk_bytes,
    read_chunk_with_budget, read_regions_sharded, selected_elements, try_expand_fill_value,
    write_regions_sharded,
};
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::chunk::selection::Selection;
#[cfg(feature = "alloc")]
use crate::metadata::ArrayMetadata;
#[cfg(feature = "alloc")]
use crate::store::Store;
#[cfg(feature = "alloc")]
use alloc::{borrow::Cow, format, string::String, string::ToString, vec, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::{HyperslabDim, ParseBudget};

/// The bytes of decoded chunks that a read asks the store for at a time.
///
/// A store may fetch the chunks of one request at once, so a request has more than
/// one, and at least [`MIN_CHUNKS_PER_REQUEST`]. All that it returns is in memory
/// together, so a request does not have the whole array.
#[cfg(feature = "alloc")]
const BYTES_PER_REQUEST: usize = 16 << 20;

/// The fewest chunks in one request, unless the selection has fewer.
#[cfg(feature = "alloc")]
const MIN_CHUNKS_PER_REQUEST: usize = 16;

/// The most chunks in one request. A key takes more memory than a chunk of a few
/// bytes.
#[cfg(feature = "alloc")]
const MAX_CHUNKS_PER_REQUEST: usize = 4096;

/// Reads data from an array using a selection.
///
/// A chunk that is not in the store has the fill value. This is
/// [`read_array_with_budget`] with a budget of 64 MiB ([`ParseBudget::DEFAULT`]).
///
/// # Errors
///
/// Those of [`read_array_with_budget`].
#[cfg(feature = "alloc")]
pub fn read_array<S: Store>(
    store: &S,
    array_key: &str,
    selection: &Selection,
    meta: &ArrayMetadata,
) -> Result<Vec<u8>, ChunkError> {
    read_array_with_budget(store, array_key, selection, meta, &ParseBudget::DEFAULT)
}

/// Reads data from an array, as [`read_array`] does, if the selection and a chunk
/// of the array have at most `budget.max_alloc_bytes` bytes each.
///
/// The result is row-major, also for a v2 array in Fortran order (`meta.order` is
/// `'F'`), whose chunks are column-major.
///
/// The shapes are in the metadata, which a small file can state as it likes. Raise
/// the budget for large arrays from a source that is trusted, or up to what the
/// caller can spare.
///
/// # Errors
///
/// - [`ChunkError::UnexpectedLength`] for a chunk that decodes to another size
///   than the array gives it. One that would be longer is not expanded.
/// - [`ChunkError::DecompressFailed`] if a codec cannot decode a chunk.
/// - [`ChunkError::StoreError`] if the store fails, and for a selection or a
///   chunk shape of more bytes than the budget allows.
/// - [`ChunkError::ChunkSizeOverflow`] for a chunk shape of more bytes than
///   `usize` counts, and [`ChunkError::ChunkOutOfBounds`] for one with a zero, or
///   with another number of dimensions than the array.
/// - [`ChunkError::UnsupportedFillValue`] for a chunk that is not in the store, if the
///   dtype cannot have the fill value.
/// - The errors of [`Selection::normalized_steps`].
#[cfg(feature = "alloc")]
pub fn read_array_with_budget<S: Store>(
    store: &S,
    array_key: &str,
    selection: &Selection,
    meta: &ArrayMetadata,
    budget: &ParseBudget,
) -> Result<Vec<u8>, ChunkError> {
    let slabs = slabs(selection, meta)?;
    let walk = SlabWalk::new(&slabs, &meta.shape, &meta.chunks)?;
    read_regions(
        store,
        array_key,
        walk,
        selected_elements(&slabs),
        meta,
        budget,
    )
}

/// The blocks of a selection without blocks, in each dimension.
#[cfg(feature = "alloc")]
fn slabs(selection: &Selection, meta: &ArrayMetadata) -> Result<Vec<HyperslabDim>, ChunkError> {
    let index = |value| usize::try_from(value).map_err(|_| ChunkError::ChunkOutOfBounds);
    let steps = selection.normalized_steps(&meta.shape)?;
    let steps = steps.iter().map(|step| {
        Ok(HyperslabDim {
            start: index(step.start)?,
            // One index has no distance to the next one, and any value here.
            stride: if step.count > 1 {
                index(step.stride)?
            } else {
                1
            },
            count: index(step.count)?,
            block: 1,
        })
    });
    steps.collect()
}

/// Call `$run` with a walk over the chunks that have elements of a selection of
/// `consus-core`, and with the number of the elements. The selection has to be valid for
/// the array.
#[cfg(feature = "alloc")]
macro_rules! with_walk {
    ($meta:expr, $selection:expr, |$walk:ident, $elements:ident| $run:expr) => {{
        let ArrayMetadata { shape, chunks, .. } = $meta;
        let whole = || shape.iter().map(|&extent| HyperslabDim::range(0, extent));
        let slabs = match $selection {
            consus_core::Selection::Points(points) => {
                let $walk = PointWalk::new(&points.coords, shape, chunks)?;
                let $elements = points.num_points() as u64;
                return $run;
            }
            consus_core::Selection::None => vec![HyperslabDim::range(0, 0); shape.len()],
            consus_core::Selection::Hyperslab(slab) if !slab.dims.is_empty() => slab.dims.to_vec(),
            _ => whole().collect(),
        };
        let $walk = SlabWalk::new(&slabs, shape, chunks)?;
        let $elements = selected_elements(&slabs);
        $run
    }};
}

/// The elements of `selection`, which has to be valid for the array. The rest is as for
/// [`read_array_with_budget`].
#[cfg(feature = "alloc")]
pub(crate) fn read_selected<S: Store>(
    store: &S,
    array_key: &str,
    selection: &consus_core::Selection,
    meta: &ArrayMetadata,
    budget: &ParseBudget,
) -> Result<Vec<u8>, ChunkError> {
    with_walk!(meta, selection, |walk, elements| read_regions(
        store, array_key, walk, elements, meta, budget
    ))
}

/// Writes `data` to the elements of `selection`, which has to be valid for the array. The
/// rest is as for [`write_array_selection_with_budget`].
#[cfg(feature = "alloc")]
pub(crate) fn write_selected<S: Store>(
    store: &mut S,
    array_key: &str,
    selection: &consus_core::Selection,
    meta: &ArrayMetadata,
    data: &[u8],
    budget: &ParseBudget,
) -> Result<(), ChunkError> {
    with_walk!(meta, selection, |walk, elements| write_checked(
        store, array_key, walk, elements, meta, data, budget
    ))
}

/// The `elements` elements that `walk` visits.
#[cfg(feature = "alloc")]
fn read_regions<S: Store, R: ChunkRegions>(
    store: &S,
    array_key: &str,
    mut walk: R,
    elements: u64,
    meta: &ArrayMetadata,
    budget: &ParseBudget,
) -> Result<Vec<u8>, ChunkError> {
    if let Some(shard_cfg) = crate::shard::extract_sharding_config(&meta.codecs) {
        return read_regions_sharded(store, array_key, walk, elements, meta, &shard_cfg, budget);
    }
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    let mut layout = ChunkLayout::new(&meta.chunks, chunk_order(meta), element_size)?;
    let mut requested = walk.clone();
    let mut output = try_expand_fill_value(&meta.fill_value, &meta.dtype, elements, budget)?;
    // The most that a chunk may decode to. A size over the budget is an error if
    // there is a chunk.
    let chunk_bytes = checked_chunk_bytes(layout.elements(), element_size, budget);
    let codecs = ChunkCodecs::new(&meta.codecs, &meta.dtype);

    let per_request = (BYTES_PER_REQUEST / layout.bytes().max(1))
        .clamp(MIN_CHUNKS_PER_REQUEST, MAX_CHUNKS_PER_REQUEST);
    let mut keys: Vec<String> = Vec::new();
    let mut coords: Vec<u64> = Vec::new();
    loop {
        keys.clear();
        while keys.len() < per_request {
            if !requested.advance() {
                break;
            }
            coords.clear();
            coords.extend(requested.spans().iter().map(|span| span.chunk as u64));
            let key = chunk_key_for_array(array_key, &coords, &meta.chunk_key_encoding);
            keys.push(key);
        }
        if keys.is_empty() {
            return Ok(output.bytes);
        }
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let stored_chunks = store.get_many(&key_refs);
        if stored_chunks.len() != keys.len() {
            return Err(ChunkError::StoreError(format!(
                "the store returned {} values for {} keys",
                stored_chunks.len(),
                keys.len()
            )));
        }

        for stored in stored_chunks {
            walk.advance();
            let stored = match stored {
                Ok(stored) if !stored.is_empty() => stored,
                Ok(_) | Err(consus_core::Error::NotFound { .. }) => {
                    output.leave_unwritten()?;
                    continue;
                }
                Err(error) => return Err(ChunkError::StoreError(error.to_string())),
            };
            let chunk = codecs.decode(Cow::Owned(stored), chunk_bytes.clone()?)?;
            let chunk_strides = layout.strides_in(chunk.len(), walk.spans())?;
            walk.gather(element_size, (&chunk, chunk_strides), &mut output.bytes)?;
        }
    }
}

/// Writes data to an array using a selection.
///
/// This is [`write_array_selection_with_budget`] with a budget of 64 MiB
/// ([`ParseBudget::DEFAULT`]).
///
/// # Errors
///
/// Those of [`write_array_selection_with_budget`].
#[cfg(feature = "alloc")]
pub fn write_array_selection<S: Store>(
    store: &mut S,
    array_key: &str,
    selection: &Selection,
    meta: &ArrayMetadata,
    data: &[u8],
) -> Result<(), ChunkError> {
    let budget = ParseBudget::DEFAULT;
    write_array_selection_with_budget(store, array_key, selection, meta, data, &budget)
}

/// Writes data to an array using a selection, if the selection and a chunk of the
/// array have at most `budget.max_alloc_bytes` bytes each.
///
/// A chunk of which the selection has every element in the array is written as
/// [`write_array`] does. Any other is read, changed, and written again. In a sharded
/// array this holds for the inner chunks, which have the limit of the budget, and the
/// shard is written again with the ones that the selection does not touch.
///
/// # Errors
///
/// - [`ChunkError::UnexpectedLength`] if `data` is not as long as the selection.
/// - [`ChunkError::StoreError`] for a selection or a chunk shape over the budget.
/// - [`ChunkError::ChunkSizeOverflow`] and [`ChunkError::ChunkOutOfBounds`] for a
///   chunk shape as in [`write_array`].
/// - The errors of [`read_chunk_with_budget`] and [`write_chunk`](super::write_chunk).
#[cfg(feature = "alloc")]
pub fn write_array_selection_with_budget<S: Store>(
    store: &mut S,
    array_key: &str,
    selection: &Selection,
    meta: &ArrayMetadata,
    data: &[u8],
    budget: &ParseBudget,
) -> Result<(), ChunkError> {
    let slabs = slabs(selection, meta)?;
    let walk = SlabWalk::new(&slabs, &meta.shape, &meta.chunks)?;
    let elements = selected_elements(&slabs);
    write_checked(store, array_key, walk, elements, meta, data, budget)
}

/// Writes `data` to the `elements` elements that `walk` visits, if it has their size and
/// the budget allows it and a chunk.
#[cfg(feature = "alloc")]
fn write_checked<S: Store, R: ChunkRegions>(
    store: &mut S,
    array_key: &str,
    walk: R,
    elements: u64,
    meta: &ArrayMetadata,
    data: &[u8],
    budget: &ParseBudget,
) -> Result<(), ChunkError> {
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    let elements = usize::try_from(elements).unwrap_or(usize::MAX);
    if data.len() != checked_chunk_bytes(elements, element_size, budget)? {
        return Err(ChunkError::UnexpectedLength);
    }
    if let Some(shard_cfg) = crate::shard::extract_sharding_config(&meta.codecs) {
        if elements > 0 {
            full_chunk_bytes(&shard_cfg.inner_chunk_shape, element_size, budget)?;
        }
        return write_regions_sharded(store, array_key, walk, meta, &shard_cfg, data);
    }
    let layout = ChunkLayout::new(&meta.chunks, chunk_order(meta), element_size)?;
    if elements > 0 {
        checked_chunk_bytes(layout.elements(), element_size, budget)?;
    }
    write_regions(store, array_key, walk, meta, layout, data, budget)
}

/// Writes data to an entire array.
///
/// Every chunk is stored at the full `chunks` shape, and the cells of an edge
/// chunk past the array shape hold the fill value, which the Zarr v3 regular chunk
/// grid recommends and v2 leaves undefined. The same holds for the inner chunks of
/// a sharded array, and one with no cell in the array is not stored.
///
/// `data` is row-major. The chunks of a v2 array are column-major if `meta.order` is
/// `'F'`.
///
/// # Errors
///
/// [`ChunkError::UnexpectedLength`] if `data` is not as long as the array,
/// [`ChunkError::ChunkOutOfBounds`] for a zero chunk extent, or a chunk shape with
/// another number of dimensions than the array,
/// [`ChunkError::ChunkSizeOverflow`] when the chunk shape overflows `usize`,
/// [`ChunkError::AllocationFailed`] when the allocator refuses the chunk buffer, and
/// [`ChunkError::UnsupportedFillValue`] for an edge chunk of an array whose dtype cannot
/// have its fill value.
#[cfg(feature = "alloc")]
pub fn write_array<S: Store>(
    store: &mut S,
    array_key: &str,
    meta: &ArrayMetadata,
    data: &[u8],
) -> Result<(), ChunkError> {
    let slabs = slabs(&Selection::full(meta.shape.len()), meta)?;
    let element_size = crate::metadata::dtype_to_element_size(&meta.dtype).unwrap_or(8);
    if data.len() as u64 != selected_elements(&slabs).saturating_mul(element_size as u64) {
        return Err(ChunkError::UnexpectedLength);
    }
    let walk = SlabWalk::new(&slabs, &meta.shape, &meta.chunks)?;
    // The array replaces every chunk, so none is read under the budget, and the
    // writer's own chunk is no untrusted declaration.
    if let Some(shard_cfg) = crate::shard::extract_sharding_config(&meta.codecs) {
        return write_regions_sharded(store, array_key, walk, meta, &shard_cfg, data);
    }
    let budget = ParseBudget::DEFAULT;
    let layout = ChunkLayout::new(&meta.chunks, chunk_order(meta), element_size)?;
    write_regions(store, array_key, walk, meta, layout, data, &budget)
}

/// Writes `data` to the elements that `walk` visits, where its size is that of the
/// selection.
#[cfg(feature = "alloc")]
fn write_regions<S: Store, R: ChunkRegions>(
    store: &mut S,
    array_key: &str,
    mut walk: R,
    meta: &ArrayMetadata,
    mut layout: ChunkLayout,
    data: &[u8],
    budget: &ParseBudget,
) -> Result<(), ChunkError> {
    // An element can have a stated size that no fill value should be made for.
    if walk.is_empty() {
        return Ok(());
    }
    let element_size = layout.element_size();
    let codecs = ChunkCodecs::new(&meta.codecs, &meta.dtype);
    let mut padded = PaddedChunk::new(meta, &layout);
    let mut coords: Vec<u64> = Vec::new();

    while walk.advance() {
        let spans = walk.spans();
        coords.clear();
        coords.extend(spans.iter().map(|span| span.chunk as u64));

        let mut stored = None;
        if !spans.iter().all(Span::has_all) {
            stored = match read_chunk_with_budget(store, array_key, &coords, meta, budget) {
                Ok(chunk) => Some(chunk),
                Err(ChunkError::Uninitialized) => None,
                Err(error) => return Err(error),
            };
        }
        let chunk = match &mut stored {
            Some(chunk) => chunk.as_mut_slice(),
            None => padded.for_region(spans)?,
        };
        let chunk_strides = layout.strides_in(chunk.len(), spans)?;
        walk.scatter(element_size, data, (chunk, chunk_strides))?;

        let key = chunk_key_for_array(array_key, &coords, &meta.chunk_key_encoding);
        store
            .set(&key, &codecs.encode(chunk)?)
            .map_err(|error| ChunkError::StoreError(error.to_string()))?;
    }
    Ok(())
}
