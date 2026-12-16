//! Chunk coordinate math, byte extraction, and chunked dataset data emission.

#[cfg(feature = "alloc")]
use super::{
    ChunkIndexEntry, DatasetCreationProps, WriteState, dataset_filter_ids, write_chunk_btree_v1,
    write_chunk_btree_v2, write_chunk_farray,
};
#[cfg(feature = "alloc")]
use crate::dataset::chunk::{ChunkLocation, write_chunk_raw};
#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, Result, Shape};
#[cfg(feature = "alloc")]
use consus_io::WriteAt;

#[cfg(feature = "alloc")]
fn increment_chunk_coord(coord: &mut [usize], grid_dims: &[usize]) -> bool {
    if coord.is_empty() {
        return false;
    }

    for dim in (0..coord.len()).rev() {
        coord[dim] += 1;
        if coord[dim] < grid_dims[dim] {
            return true;
        }
        coord[dim] = 0;
    }

    false
}

#[cfg(feature = "alloc")]
pub(crate) fn write_chunked_data<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    datatype: &Datatype,
    shape: &Shape,
    raw_data: &[u8],
    props: &DatasetCreationProps,
) -> Result<u64> {
    let element_size = datatype
        .element_size()
        .ok_or_else(|| Error::UnsupportedFeature {
            feature: String::from("chunked write requires fixed-size element datatype"),
        })?;
    write_chunked_data_with_element_size(sink, state, element_size, shape, raw_data, props)
}

#[cfg(feature = "alloc")]
pub(crate) fn write_chunked_data_with_element_size<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    element_size: usize,
    shape: &Shape,
    raw_data: &[u8],
    props: &DatasetCreationProps,
) -> Result<u64> {
    let chunk_dims = props
        .chunk_dims
        .as_ref()
        .ok_or_else(|| Error::InvalidFormat {
            message: String::from("chunked dataset write requires chunk dimensions"),
        })?;

    let dataset_dims = shape.current_dims();
    let grid = crate::file::chunk_grid::ChunkGrid::new(
        &state.ctx,
        &dataset_dims,
        chunk_dims,
        element_size,
    )?;
    if props
        .fill_value
        .as_ref()
        .is_some_and(|fv| fv.len() != element_size)
    {
        return Err(Error::ShapeError {
            message: "chunk fill must contain one complete element".into(),
        });
    }
    // The input slice is already owned by the caller. Only scratch
    // storage needs an allocation budget.
    let expected_len = dataset_dims
        .iter()
        .try_fold(element_size, |n, &dim| n.checked_mul(dim))
        .ok_or(Error::Overflow)?;
    if raw_data.len() != expected_len {
        return Err(Error::ShapeError {
            message: alloc::format!(
                "dataset payload byte length mismatch: expected {expected_len}, found {}",
                raw_data.len()
            ),
        });
    }

    let count = grid
        .counts
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or(Error::Overflow)?;
    if count == 0 {
        return Err(Error::UnsupportedFeature {
            feature: "empty chunk index".into(),
        });
    }
    if props.layout_version != Some(4) && count > super::chunk_index::LEAF_CAPACITY {
        return Err(Error::UnsupportedFeature {
            feature: "multi-level v1 chunk B-tree writes".into(),
        });
    }
    let filter_ids = dataset_filter_ids(props);
    let registry = consus_compression::DefaultCodecRegistry::new();
    let fixed_index = if props.layout_version == Some(4) && filter_ids.is_empty() {
        Some(write_chunk_farray(sink, state, count, grid.bytes)?)
    } else {
        None
    };
    let mut entries = Vec::new();

    let mut chunk_coord = vec![0; grid.counts.len()];
    let mut chunk_bytes = state.ctx.budget.zeroed(
        u64::try_from(grid.bytes).map_err(|_| Error::Overflow)?,
        "chunk write buffer",
    )?;
    loop {
        grid.write(
            &chunk_coord,
            raw_data,
            &mut chunk_bytes,
            props.fill_value.as_deref(),
        )?;
        let location: ChunkLocation = write_chunk_raw(
            sink,
            state.eof,
            &chunk_bytes,
            &filter_ids,
            element_size,
            &registry,
        )?;
        state.allocate(location.size);
        if fixed_index.is_none() {
            let chunk_offsets: Vec<u64> = chunk_coord
                .iter()
                .zip(chunk_dims.iter())
                .map(|(&coord, &dim)| {
                    let elem_offset = coord.checked_mul(dim).ok_or(Error::Overflow)?;
                    u64::try_from(elem_offset).map_err(|_| Error::Overflow)
                })
                .collect::<Result<Vec<u64>>>()?;

            entries.push(ChunkIndexEntry {
                chunk_offsets,
                filter_mask: location.filter_mask,
                chunk_size: u32::try_from(location.size).map_err(|_| Error::Overflow)?,
                chunk_address: location.address,
            });
        }
        if !increment_chunk_coord(&mut chunk_coord, &grid.counts) {
            break;
        }
    }

    let has_filters = !filter_ids.is_empty();
    if let Some(address) = fixed_index {
        Ok(address)
    } else if props.layout_version == Some(4) {
        write_chunk_btree_v2(sink, state, chunk_dims, &entries, has_filters)
    } else {
        write_chunk_btree_v1(sink, state, chunk_dims, &entries, element_size)
    }
}
