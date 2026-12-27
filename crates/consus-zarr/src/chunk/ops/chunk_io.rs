//! Single-chunk read/write drivers against the store and codec pipeline.

#[cfg(feature = "alloc")]
use super::{chunk_key_for_array, full_chunk_bytes, validate_chunk_coords};
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::codec::{CodecPipeline, default_registry};
#[cfg(feature = "alloc")]
use crate::metadata::ArrayMetadata;
#[cfg(feature = "std")]
use crate::metadata::{dtype_to_element_size, dtype_to_order_width};
#[cfg(feature = "alloc")]
use crate::store::Store;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "alloc")]
use consus_core::ParseBudget;

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Reads and decompresses a single chunk from the store.
///
/// [`read_chunk_with_budget`] with a budget of 64 MiB
/// ([`ParseBudget::DEFAULT`]), which a compressed chunk may decode to.
///
/// # Errors
///
/// Those of [`read_chunk_with_budget`].
#[cfg(feature = "alloc")]
pub fn read_chunk<S: Store>(
    store: &S,
    array_key: &str,
    coords: &[u64],
    meta: &ArrayMetadata,
) -> Result<Vec<u8>, ChunkError> {
    read_chunk_with_budget(store, array_key, coords, meta, &ParseBudget::DEFAULT)
}

/// Reads and decompresses a single chunk that decodes to at most
/// `budget.max_alloc_bytes` bytes.
///
/// A few stored bytes can expand to a thousand times as many and more, and the
/// chunk shape is no safe limit where the metadata comes from the same source. A
/// chunk without codecs is as long as what the store has, and the budget does not
/// apply to it.
///
/// # Errors
///
/// - [`ChunkError::ChunkOutOfBounds`] for coordinates outside the array, and
///   [`ChunkError::Uninitialized`] for a chunk that is not in the store.
/// - [`ChunkError::DecompressFailed`] if a codec cannot decode the data.
/// - [`ChunkError::UnexpectedLength`] if the data decodes to more than a chunk
///   of the array has. It is not expanded beyond that.
/// - [`ChunkError::StoreError`] if the store fails, or if a chunk of the array is
///   over the budget. Elements without a fixed size leave the size of a chunk
///   open, so there the decoded data is.
/// - [`ChunkError::AllocationFailed`].
#[cfg(feature = "alloc")]
pub fn read_chunk_with_budget<S: Store>(
    store: &S,
    array_key: &str,
    coords: &[u64],
    meta: &ArrayMetadata,
    budget: &ParseBudget,
) -> Result<Vec<u8>, ChunkError> {
    validate_chunk_coords(coords, meta)?;

    let key = chunk_key_for_array(array_key, coords, &meta.chunk_key_encoding);

    let data = match store.get(&key) {
        Ok(data) => data,
        Err(consus_core::Error::NotFound { .. }) => return Err(ChunkError::Uninitialized),
        Err(e) => return Err(ChunkError::StoreError(e.to_string())),
    };

    if data.is_empty() {
        return Err(ChunkError::Uninitialized);
    }

    // Apply codec pipeline for decompression
    if !meta.codecs.is_empty() {
        #[cfg(not(feature = "std"))]
        return Err(ChunkError::DecompressFailed);
        #[cfg(feature = "std")]
        {
            let pipeline = CodecPipeline::new(meta.codecs.clone())
                .with_element_size(dtype_to_order_width(&meta.dtype));
            let decode = |limit| pipeline.decompress_within(&data, limit, default_registry());
            return match dtype_to_element_size(&meta.dtype) {
                Some(size) => decode(full_chunk_bytes(&meta.chunks, size, budget)?)
                    .map_err(ChunkError::from_decompression),
                None => decode(budget.max_alloc_bytes).map_err(|error| match error {
                    consus_core::Error::ResourceLimit {
                        requested, limit, ..
                    } if requested > limit => ChunkError::StoreError(error.to_string()),
                    error => ChunkError::from_decompression(error),
                }),
            };
        }
    }
    Ok(data)
}

/// Writes and compresses a single chunk to the store.
#[cfg(feature = "alloc")]
pub fn write_chunk<S: Store>(
    store: &mut S,
    array_key: &str,
    coords: &[u64],
    meta: &ArrayMetadata,
    data: &[u8],
) -> Result<(), ChunkError> {
    validate_chunk_coords(coords, meta)?;

    let key = chunk_key_for_array(array_key, coords, &meta.chunk_key_encoding);

    let encoded_data = if !meta.codecs.is_empty() {
        #[cfg(not(feature = "std"))]
        return Err(ChunkError::CompressFailed);
        #[cfg(feature = "std")]
        CodecPipeline::new(meta.codecs.clone())
            .with_element_size(dtype_to_order_width(&meta.dtype))
            .compress(data, default_registry())
            .map_err(ChunkError::from_compression)?
    } else {
        data.to_vec()
    };

    store
        .set(&key, &encoded_data)
        .map_err(|e| ChunkError::StoreError(e.to_string()))
}
