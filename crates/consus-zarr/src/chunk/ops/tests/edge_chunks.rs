//! `write_array` stores every chunk of an unsharded array at the full chunk shape.

use super::super::*;
use crate::chunk::error::ChunkError;
use crate::chunk::selection::{Selection, SelectionStep};
use crate::metadata::{ArrayMetadata, ChunkKeyEncoding, Codec, FillValue, ZarrVersion};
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

fn v2_meta(shape: &[usize], chunks: &[usize], dtype: &str, fill_value: FillValue) -> ArrayMetadata {
    ArrayMetadata {
        version: ZarrVersion::V2,
        ..meta(shape, chunks, dtype, fill_value)
    }
}

fn codec(name: &str, configuration: &[(&str, &str)]) -> Codec {
    Codec {
        name: name.to_string(),
        configuration: configuration
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect(),
    }
}

/// Cell `(row, col)` of the 5 x 5 input, offset so no input cell equals the fill value.
fn input_cell(row: u64, col: u64) -> u8 {
    u8::try_from(10 + 5 * row + col).expect("invariant: at most 34")
}

const FILL: u8 = 7;

/// Writes the 5 x 5 input under `meta` and checks all four 4 x 4 chunks.
fn assert_padded_two_dimensional_chunks(meta: &ArrayMetadata) {
    let data: Vec<u8> = (0..5)
        .flat_map(|row| (0..5).map(move |col| input_cell(row, col)))
        .collect();
    let mut store = InMemoryStore::new();

    write_array(&mut store, "a", meta, &data).unwrap();

    for chunk_row in 0..2u64 {
        for chunk_col in 0..2u64 {
            let chunk = read_chunk(&store, "a", &[chunk_row, chunk_col], meta).unwrap();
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
    let read = read_array(&store, "a", &Selection::full(2), meta).unwrap();
    assert_eq!(read, data);
}

#[test]
fn write_array_pads_two_dimensional_edge_chunks_with_the_fill_value() {
    assert_padded_two_dimensional_chunks(&meta(
        &[5, 5],
        &[4, 4],
        "|u1",
        FillValue::Uint(u64::from(FILL)),
    ));
}

#[test]
fn write_array_pads_edge_chunks_through_a_codec_pipeline() {
    let mut pipeline = meta(&[5, 5], &[4, 4], "|u1", FillValue::Uint(u64::from(FILL)));
    pipeline.codecs = vec![
        codec("bytes", &[("endian", "little")]),
        codec("zstd", &[("level", "3")]),
    ];
    assert_padded_two_dimensional_chunks(&pipeline);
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
fn write_array_pads_a_v2_big_endian_dtype_with_a_big_endian_fill() {
    let ints: Vec<u8> = [1i32, 2, 3].iter().flat_map(|v| v.to_be_bytes()).collect();
    let floats: Vec<u8> = [1.0f32, 2.0, 3.0]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let cases = [
        (
            v2_meta(&[3], &[2], ">i4", FillValue::Int(7)),
            ints,
            [3i32.to_be_bytes(), 7i32.to_be_bytes()].concat(),
        ),
        (
            v2_meta(&[3], &[2], ">f4", FillValue::Float("-1.5".to_string())),
            floats,
            [3.0f32.to_be_bytes(), (-1.5f32).to_be_bytes()].concat(),
        ),
    ];
    for (meta, data, expected_last) in cases {
        let mut store = InMemoryStore::new();

        write_array(&mut store, "a", &meta, &data).unwrap();

        let last = read_chunk(&store, "a", &[1], &meta).unwrap();
        assert_eq!(last, expected_last, "{}", meta.dtype);
        let fill = &expected_last[4..];
        let unwritten = read_array(&InMemoryStore::new(), "a", &Selection::full(1), &meta).unwrap();
        assert_eq!(unwritten, [fill, fill, fill].concat(), "{}", meta.dtype);
    }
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
fn write_array_stores_a_chunk_above_the_parse_budget() {
    const CHUNK: usize = 64 * 1024 * 1024 + 1;
    let meta = meta(&[1], &[CHUNK], "|u1", FillValue::Uint(u64::from(FILL)));
    let mut store = InMemoryStore::new();

    write_array(&mut store, "a", &meta, &[42]).unwrap();

    let chunk = read_chunk(&store, "a", &[0], &meta).unwrap();
    assert_eq!(chunk.len(), CHUNK);
    assert_eq!(chunk[0], 42);
    assert!(chunk[1..].iter().all(|&byte| byte == FILL));
}

#[test]
fn write_array_stores_a_two_dimensional_chunk_larger_than_its_array() {
    let meta = meta(
        &[1000, 1000],
        &[4096, 4096],
        "<f8",
        FillValue::Float("2.5".to_string()),
    );
    let data: Vec<u8> = (0..1000u32 * 1000)
        .flat_map(|cell| f64::from(cell).to_le_bytes())
        .collect();
    let mut store = InMemoryStore::new();

    write_array(&mut store, "a", &meta, &data).unwrap();

    let chunk = read_chunk(&store, "a", &[0, 0], &meta).unwrap();
    assert_eq!(chunk.len(), 4096 * 4096 * 8);
    let cell = |row: usize, col: usize| &chunk[(row * 4096 + col) * 8..][..8];
    assert_eq!(cell(0, 0), 0.0f64.to_le_bytes());
    assert_eq!(cell(1, 0), 1000.0f64.to_le_bytes());
    assert_eq!(cell(999, 999), 999_999.0f64.to_le_bytes());
    assert_eq!(cell(0, 1000), 2.5f64.to_le_bytes());
    assert_eq!(cell(4095, 4095), 2.5f64.to_le_bytes());
}

fn assert_size_overflow(chunks: &[usize]) {
    let shape = vec![5; chunks.len()];
    let meta = meta(&shape, chunks, "|u1", FillValue::Uint(7));
    let mut store = InMemoryStore::new();
    let cells = vec![0; 5usize.pow(u32::try_from(chunks.len()).unwrap())];

    let error = write_array(&mut store, "a", &meta, &cells).unwrap_err();

    assert_eq!(error, ChunkError::ChunkSizeOverflow, "{chunks:?}");
}

#[test]
fn write_array_rejects_a_chunk_shape_whose_leading_extent_overflows() {
    assert_size_overflow(&[usize::MAX, 2]);
}

#[test]
fn write_array_rejects_a_chunk_shape_whose_trailing_extents_overflow() {
    let half = 1usize << (usize::BITS / 2);
    assert_size_overflow(&[1, half, half]);
}

#[test]
fn write_array_rejects_a_zero_chunk_extent() {
    let meta = meta(&[5], &[0], "|u1", FillValue::Uint(7));
    let mut store = InMemoryStore::new();

    let error = write_array(&mut store, "a", &meta, &[0; 5]).unwrap_err();

    assert_eq!(error, ChunkError::ChunkOutOfBounds);
}

#[test]
fn write_array_reports_an_allocator_refusal_as_a_typed_error() {
    let meta = meta(&[1], &[usize::MAX / 2], "|u1", FillValue::Uint(7));
    let mut store = InMemoryStore::new();

    let error = write_array(&mut store, "a", &meta, &[0]).unwrap_err();

    assert_eq!(error, ChunkError::AllocationFailed);
}

#[test]
fn integer_fill_of_a_complex_dtype_is_the_real_part() {
    let wide = v2_meta(&[3], &[2], "<c16", FillValue::Int(-3));
    let narrow = v2_meta(&[3], &[2], "<c8", FillValue::Uint(5));
    let wide_fill = [(-3.0f64).to_le_bytes(), 0.0f64.to_le_bytes()].concat();
    let narrow_fill = [5.0f32.to_le_bytes(), 0.0f32.to_le_bytes()].concat();
    for (meta, fill) in [(wide, wide_fill), (narrow, narrow_fill)] {
        let size = fill.len();
        let data: Vec<u8> = (1..=3 * u8::try_from(size).unwrap()).collect();
        let mut store = InMemoryStore::new();

        write_array(&mut store, "a", &meta, &data).unwrap();

        let last = read_chunk(&store, "a", &[1], &meta).unwrap();
        assert_eq!(
            last,
            [&data[2 * size..], &fill[..]].concat(),
            "{}",
            meta.dtype
        );
        let unwritten = read_array(&InMemoryStore::new(), "a", &Selection::full(1), &meta).unwrap();
        assert_eq!(
            unwritten,
            [&fill[..], &fill[..], &fill[..]].concat(),
            "{}",
            meta.dtype
        );
    }
}

#[test]
fn write_array_reports_a_chunk_byte_count_that_overflows_as_a_typed_error() {
    let meta = meta(&[1], &[usize::MAX / 2 + 1], "<u2", FillValue::Uint(0));
    let mut store = InMemoryStore::new();
    let error = write_array(&mut store, "a", &meta, &[0, 0]).unwrap_err();
    assert_eq!(error, ChunkError::ChunkSizeOverflow);
}

#[test]
fn write_array_stores_an_integer_fill_on_an_element_wider_than_eight_bytes() {
    for (dtype, fill, extent) in [
        ("|V16", FillValue::Uint(0), 3),
        ("|S16", FillValue::Uint(0), 3),
        ("<c16", FillValue::Uint(0), 3),
        ("<c16", FillValue::Int(0), 4),
    ] {
        let meta = meta(&[extent], &[2], dtype, fill);
        let data: Vec<u8> = (0..16 * u8::try_from(extent).unwrap()).collect();
        let mut store = InMemoryStore::new();
        write_array(&mut store, "a", &meta, &data).unwrap();
        let last = read_chunk(&store, "a", &[1], &meta).unwrap();
        let mut expected = data[32..].to_vec();
        expected.resize(32, 0);
        assert_eq!(last, expected, "{dtype} {extent}");
        let read = read_array(&store, "a", &Selection::full(1), &meta).unwrap();
        assert_eq!(read, data, "{dtype} {extent}");
    }
}

#[test]
fn write_array_pads_a_big_endian_complex_or_time_dtype_with_a_big_endian_fill() {
    let cases = [
        (
            ">c16",
            FillValue::Int(-3),
            [(-3.0f64).to_be_bytes(), 0.0f64.to_be_bytes()].concat(),
        ),
        (
            ">c8",
            FillValue::Uint(5),
            [5.0f32.to_be_bytes(), 0.0f32.to_be_bytes()].concat(),
        ),
        (">M8[ns]", FillValue::Int(-3), (-3i64).to_be_bytes().into()),
        (">m8[s]", FillValue::Uint(5), 5u64.to_be_bytes().into()),
    ];
    for (dtype, fill_value, fill) in cases {
        let meta = v2_meta(&[3], &[2], dtype, fill_value);
        let size = fill.len();
        let data: Vec<u8> = (1..=3 * u8::try_from(size).unwrap()).collect();
        let mut store = InMemoryStore::new();
        write_array(&mut store, "a", &meta, &data).unwrap();

        let last = read_chunk(&store, "a", &[1], &meta).unwrap();
        assert_eq!(last, [&data[2 * size..], &fill[..]].concat(), "{dtype}");
        let unwritten = read_array(&InMemoryStore::new(), "a", &Selection::full(1), &meta).unwrap();
        assert_eq!(unwritten, fill.repeat(3), "{dtype}");
    }
}

/// Complex dtypes whose element is neither 8 nor 16 bytes: no real part is encoded.
const UNENCODED: [(&str, usize); 3] = [("<c4", 4), ("<c9", 9), ("<c32", 32)];

fn pattern(cells: usize, size: usize) -> Vec<u8> {
    (1..=u8::try_from(cells * size).unwrap()).collect()
}

#[test]
fn a_fully_stored_array_reads_and_writes_without_its_fill_value() {
    for (dtype, size) in UNENCODED {
        let meta = v2_meta(&[4], &[2], dtype, FillValue::Int(5));
        let data = pattern(4, size);
        let mut store = InMemoryStore::new();

        write_array(&mut store, "a", &meta, &data).unwrap();

        let read = read_array(&store, "a", &Selection::full(1), &meta);
        assert_eq!(read, Ok(data), "{dtype}");
    }
}

#[test]
fn a_non_zero_integer_fill_with_no_encoding_is_an_error_where_a_chunk_needs_it() {
    for (dtype, size) in UNENCODED {
        let meta = v2_meta(&[4], &[2], dtype, FillValue::Int(5));
        let clipped = v2_meta(&[3], &[2], dtype, FillValue::Int(5));
        let data = pattern(2, size);
        let mut store = InMemoryStore::new();

        let written = write_array(&mut store, "a", &clipped, &pattern(3, size));
        assert_eq!(written, Err(ChunkError::UnsupportedFillValue), "{dtype}");

        // Chunk 0 stored, chunk 1 missing: the whole array needs the fill, the
        // selection that stays inside chunk 0 does not.
        write_chunk(&mut store, "a", &[0], &meta, &data).unwrap();
        let all = read_array(&store, "a", &Selection::full(1), &meta);
        assert_eq!(all, Err(ChunkError::UnsupportedFillValue), "{dtype}");
        let first = Selection::from_steps(vec![SelectionStep {
            start: 0,
            count: 2,
            stride: 1,
        }]);
        assert_eq!(read_array(&store, "a", &first, &meta), Ok(data), "{dtype}");
    }
}

#[test]
fn a_zero_fill_pads_a_complex_element_of_any_width_with_zero_bits() {
    for (dtype, size) in UNENCODED {
        let meta = v2_meta(&[3], &[2], dtype, FillValue::Int(0));
        let data = pattern(3, size);
        let mut store = InMemoryStore::new();

        write_array(&mut store, "a", &meta, &data).unwrap();

        let last = read_chunk(&store, "a", &[1], &meta).unwrap();
        assert_eq!(last, [&data[2 * size..], &vec![0; size][..]].concat());
    }
}
