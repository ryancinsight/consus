//! Chunk key derivation, and coordinate checks.

#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::metadata::ArrayMetadata;
#[cfg(feature = "alloc")]
use alloc::string::String;

/// The key of a chunk in the store.
///
/// The encoding `"v2"` joins the coordinates with the separator, and is `0` for an array
/// without dimensions. Any other is `"default"`, which puts `c` and the separator before
/// them.
#[cfg(feature = "alloc")]
pub(crate) fn chunk_key_for_array(
    array_key: &str,
    coords: &[u64],
    chunk_key_encoding: &crate::metadata::ChunkKeyEncoding,
) -> String {
    use core::fmt::Write;

    let separator = chunk_key_encoding.separator;
    // One allocation for each key: a coordinate has at most 20 digits.
    let mut key = String::with_capacity(array_key.len() + 2 + coords.len() * 21);
    if !(array_key.is_empty() || array_key == ".") {
        key.push_str(array_key);
        key.push('/');
    }
    let mut coords = coords.iter();
    if chunk_key_encoding.name == "v2" {
        let first = coords.next().unwrap_or(&0);
        write!(&mut key, "{first}").expect("write to String");
    } else {
        key.push('c');
    }
    for coord in coords {
        write!(&mut key, "{separator}{coord}").expect("write to String");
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
