//! Byte extraction and chunked dataset data emission.

#[cfg(feature = "alloc")]
use super::{
    DatasetCreationProps, WriteState, WrittenIndex, dataset_filter_ids, fixed_array_length,
    write_chunk_btree_v1, write_chunk_btree_v2, write_chunk_farray,
};
#[cfg(feature = "alloc")]
use crate::dataset::{
    chunk::{ChunkLocation, write_filtered},
    pipeline::{ChunkBuffers, FilterChain},
};
#[cfg(feature = "alloc")]
use crate::file::{chunk_grid::ChunkGrid, chunk_index::RecordFormat};
#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, Result, Shape};
#[cfg(feature = "alloc")]
use consus_io::WriteAt;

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
    let grid = ChunkGrid::new(&state.ctx, &dataset_dims, chunk_dims, element_size)?;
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

    let count = grid.cells;
    if count == 0 {
        return Err(Error::UnsupportedFeature {
            feature: "empty chunk index".into(),
        });
    }
    let index = WrittenIndex::of(props, shape);
    if index == WrittenIndex::BTreeV1 && count > super::chunk_index::LEAF_CAPACITY {
        return Err(Error::UnsupportedFeature {
            feature: "multi-level v1 chunk B-tree writes".into(),
        });
    }
    let registry = consus_compression::DefaultCodecRegistry::new();
    let filters = FilterChain::from_ids(&dataset_filter_ids(props), element_size, &registry)?;
    let has_filters = !filters.is_empty();
    let format = RecordFormat::v4(&state.ctx, has_filters, grid.bytes);

    // Unfiltered payload lengths are known up front. Emit a fixed array before
    // the packed chunks, without buffering their locations or backpatching.
    let index_first = index == WrittenIndex::FixedArray && !has_filters;
    let mut address = 0;
    if index_first {
        address = allocate_fixed_array(state, format, count)?;
        let bytes = grid.bytes as u64;
        let data = state.eof;
        let end = bytes
            .checked_mul(count as u64)
            .and_then(|length| length.checked_add(data))
            .ok_or(Error::Overflow)?;
        state.check_end(end)?;
        let chunks = (0..count).map(|cell| ChunkLocation {
            address: data + cell as u64 * bytes,
            size: bytes,
            filter_mask: 0,
        });
        write_chunk_farray(sink, state, address, format, has_filters, chunks)?;
    }

    let mut chunks = Vec::new();
    let mut buffers = ChunkBuffers::default();
    state
        .ctx
        .budget
        .checked_bytes(grid.bytes as u64, "chunk write buffer")?;
    for cell in 0..count {
        buffers.data.resize(grid.bytes, 0);
        grid.write(
            cell,
            raw_data,
            &mut buffers.data,
            props.fill_value.as_deref(),
        )?;
        let chunk = write_filtered(sink, state.eof, &filters, &mut buffers)?;
        state.allocate(chunk.size);
        if !index_first {
            chunks.push(chunk);
        }
    }

    match index {
        WrittenIndex::BTreeV1 => write_chunk_btree_v1(sink, state, &grid, &chunks, element_size),
        WrittenIndex::BTreeV2 => {
            write_chunk_btree_v2(sink, state, &grid, format, &chunks, has_filters)
        }
        WrittenIndex::FixedArray => {
            if !index_first {
                address = allocate_fixed_array(state, format, count)?;
                let chunks = chunks.iter().copied();
                write_chunk_farray(sink, state, address, format, has_filters, chunks)?;
            }
            Ok(address)
        }
    }
}

/// Allocate the bytes of a fixed array, and return its address.
#[cfg(feature = "alloc")]
fn allocate_fixed_array(state: &mut WriteState, format: RecordFormat, count: usize) -> Result<u64> {
    let length = fixed_array_length(state, format, count)?;
    Ok(state.allocate_aligned(length as u64))
}
