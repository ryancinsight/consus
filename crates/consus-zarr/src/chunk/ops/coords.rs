//! Chunk key derivation, and coordinate checks.

#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::metadata::ArrayMetadata;
#[cfg(feature = "alloc")]
use alloc::string::String;

/// Internal helper: generates the chunk key for a given array and coordinates.
///
/// This computes the hierarchical chunk key based on the array key and
/// chunk grid coordinates using the specified key encoding.
#[cfg(feature = "alloc")]
pub(crate) fn chunk_key_for_array(
    array_key: &str,
    coords: &[u64],
    chunk_key_encoding: &crate::metadata::ChunkKeyEncoding,
) -> String {
    use core::fmt::Write;

    let dot_separated = chunk_key_encoding.name == "v2" || chunk_key_encoding.separator == '.';
    let has_prefix = !(array_key.is_empty() || array_key == ".");

    // Build the key into a single pre-sized buffer: the previous form
    // materialised one `String` per coordinate plus an intermediate `join`
    // and a final `format!`, i.e. 6-9 heap allocations per chunk key on a
    // path taken once per chunk. Capacity allows for the prefix, `c/`,
    // separators, and a decimal `u64` (at most 20 digits) per coordinate.
    let mut key = String::with_capacity(array_key.len() + 2 + coords.len() * 21);
    if has_prefix {
        key.push_str(array_key);
        key.push('/');
    }
    if dot_separated {
        for (i, c) in coords.iter().enumerate() {
            if i > 0 {
                key.push('.');
            }
            write!(&mut key, "{c}").expect("write to String");
        }
    } else {
        key.push('c');
        for c in coords {
            key.push('/');
            write!(&mut key, "{c}").expect("write to String");
        }
    }
    key
}

#[cfg(feature = "alloc")]
pub(crate) fn validate_chunk_coords(
    coords: &[u64],
    meta: &ArrayMetadata,
) -> Result<(), ChunkError> {
    if coords.len() != meta.shape.len() || meta.chunks.len() != meta.shape.len() {
        return Err(ChunkError::ChunkOutOfBounds);
    }

    for ((&coord, &shape_dim), &chunk_dim) in
        coords.iter().zip(meta.shape.iter()).zip(meta.chunks.iter())
    {
        if chunk_dim == 0 {
            return Err(ChunkError::ChunkOutOfBounds);
        }

        let chunk_grid_extent = u64::try_from(shape_dim.div_ceil(chunk_dim))
            .map_err(|_| ChunkError::ChunkOutOfBounds)?;
        if coord >= chunk_grid_extent {
            return Err(ChunkError::ChunkOutOfBounds);
        }
    }

    Ok(())
}
