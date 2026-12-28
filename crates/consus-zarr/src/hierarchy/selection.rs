//! Reading and writing what a selection of `consus-core` has of an array.

use alloc::{format, vec::Vec};
use consus_core::{Error, ParseBudget, Result, Selection, Shape};

use crate::chunk::{ChunkError, read_selected, write_selected};
use crate::metadata::ArrayMetadata;
use crate::store::Store;

/// The most bytes of a chunk, if the selection does not have more. A few stored bytes can
/// decode to a chunk of any size.
const MOST_CHUNK_BYTES: usize = 1 << 30;

pub(super) fn read<S: Store>(
    store: &S,
    key: &str,
    meta: &ArrayMetadata,
    selection: &Selection,
) -> Result<Vec<u8>> {
    let bytes = selected_bytes(meta, selection)?;
    if bytes == 0 {
        return Ok(Vec::new());
    }
    read_selected(store, key, selection, meta, &budget(bytes)).map_err(error)
}

pub(super) fn write<S: Store>(
    store: &mut S,
    key: &str,
    meta: &ArrayMetadata,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    let bytes = selected_bytes(meta, selection)?;
    if data.len() != bytes {
        return Err(Error::ShapeError {
            message: format!(
                "the selection has {bytes} bytes, and the data {}",
                data.len()
            ),
        });
    }
    if bytes == 0 {
        return Ok(());
    }
    write_selected(store, key, selection, meta, data, &budget(bytes)).map_err(error)
}

fn budget(bytes: usize) -> ParseBudget {
    ParseBudget {
        max_alloc_bytes: bytes.max(MOST_CHUNK_BYTES),
        ..ParseBudget::DEFAULT
    }
}

/// The size of a selection, which has to be valid for the array.
fn selected_bytes(meta: &ArrayMetadata, selection: &Selection) -> Result<usize> {
    let size = meta
        .datatype()
        .and_then(|datatype| datatype.element_size())
        .ok_or_else(|| Error::UnsupportedFeature {
            feature: format!("the Zarr data type {:?}", meta.dtype),
        })?;
    let shape = Shape::fixed(&meta.shape);
    if !selection.is_valid_for_shape(&shape) {
        return Err(Error::SelectionOutOfBounds);
    }
    if meta.shape.contains(&0) {
        return Ok(0);
    }
    meta.shape
        .iter()
        .try_fold(size, |bytes, &extent| bytes.checked_mul(extent))
        .ok_or(Error::Overflow)?;
    let elements = selection.num_elements(&shape);
    elements.checked_mul(size).ok_or(Error::Overflow)
}

fn error(error: ChunkError) -> Error {
    match error {
        ChunkError::AllocationFailed => Error::CapacityExceeded {
            message: "no memory for the selection or a chunk".into(),
        },
        other => other.into(),
    }
}
