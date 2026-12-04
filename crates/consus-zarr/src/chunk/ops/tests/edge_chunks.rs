//! `write_array` stores every chunk, edge chunks included, at the full chunk shape.

use super::super::*;
use crate::chunk::error::ChunkError;
use crate::chunk::selection::Selection;
use crate::metadata::{ArrayMetadata, ChunkKeyEncoding, FillValue, ZarrVersion};
use crate::store::InMemoryStore;

fn meta(shape: &[usize], chunks: &[usize], dtype: &str, fill_value: FillValue) -> ArrayMetadata {
    ArrayMetadata {
        version: ZarrVersion::V3,
        shape: shape.to_vec(),
        chunks: chunks.to_vec(),
        dtype: dtype.to_string(),
        fill_value,
        order: 'C',
        codecs: vec![],
        chunk_key_encoding: ChunkKeyEncoding::default(),
        dimension_names: None,
    }
}

/// Cell `(row, col)` of the 5 x 5 input, offset so no input cell equals the fill value.
fn input_cell(row: u64, col: u64) -> u8 {
    u8::try_from(10 + 5 * row + col).expect("invariant: at most 34")
}

#[test]
fn write_array_pads_two_dimensional_edge_chunks_with_the_fill_value() {
    const FILL: u8 = 7;
    let meta = meta(&[5, 5], &[4, 4], "|u1", FillValue::Uint(u64::from(FILL)));
    let data: Vec<u8> = (0..5)
        .flat_map(|row| (0..5).map(move |col| input_cell(row, col)))
        .collect();
    let mut store = InMemoryStore::new();

    write_array(&mut store, "a", &meta, &data).unwrap();

    for chunk_row in 0..2u64 {
        for chunk_col in 0..2u64 {
            let chunk = read_chunk(&store, "a", &[chunk_row, chunk_col], &meta).unwrap();
            let expected: Vec<u8> = (0..4)
                .flat_map(|row| {
                    (0..4).map(move |col| {
                        let (r, c) = (4 * chunk_row + row, 4 * chunk_col + col);
                        if r < 5 && c < 5 {
                            input_cell(r, c)
                        } else {
                            FILL
                        }
                    })
                })
                .collect();
            assert_eq!(chunk, expected, "chunk ({chunk_row}, {chunk_col})");
        }
    }
}

#[test]
fn write_array_pads_multi_byte_elements_and_reads_back_the_input() {
    let meta = meta(&[5], &[2], "<i4", FillValue::Int(-3));
    let values = [10i32, 11, 12, 13, 14];
    let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut store = InMemoryStore::new();

    write_array(&mut store, "a", &meta, &data).unwrap();

    let last = read_chunk(&store, "a", &[2], &meta).unwrap();
    let expected: Vec<u8> = [14i32, -3].iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(last, expected);
    let read = read_array(&store, "a", &Selection::full(1), &meta).unwrap();
    assert_eq!(read, data);
}

#[test]
fn write_array_of_a_scalar_stores_one_element_chunk() {
    let meta = meta(&[], &[], "|u1", FillValue::Uint(7));
    let mut store = InMemoryStore::new();

    write_array(&mut store, "a", &meta, &[42]).unwrap();

    assert_eq!(read_chunk(&store, "a", &[], &meta).unwrap(), vec![42]);
}

#[test]
fn read_array_still_accepts_an_edge_chunk_stored_at_its_clipped_extent() {
    let meta = meta(&[5], &[2], "|u1", FillValue::Uint(7));
    let mut store = InMemoryStore::new();
    write_chunk(&mut store, "a", &[0], &meta, &[1, 2]).unwrap();
    write_chunk(&mut store, "a", &[1], &meta, &[3, 4]).unwrap();
    write_chunk(&mut store, "a", &[2], &meta, &[5]).unwrap();

    let read = read_array(&store, "a", &Selection::full(1), &meta).unwrap();

    assert_eq!(read, vec![1, 2, 3, 4, 5]);
}

#[test]
fn write_array_rejects_a_chunk_shape_whose_element_count_overflows() {
    let meta = meta(&[5, 5], &[usize::MAX, 2], "|u1", FillValue::Uint(7));
    let mut store = InMemoryStore::new();

    let error = write_array(&mut store, "a", &meta, &[0; 25]).unwrap_err();

    assert!(
        matches!(&error, ChunkError::StoreError(message) if message == "zarr chunk element count overflow"),
        "{error:?}"
    );
}
