//! Reads and writes of regions, compared with a model that goes through every
//! element by its index.

use super::super::*;
use crate::chunk::error::ChunkError;
use crate::chunk::selection::{Selection, SelectionStep};
use crate::metadata::{ArrayMetadata, ChunkKeyEncoding, Codec, FillValue, ZarrVersion};
use crate::shard::{read_inner_chunk_from_shard, write_shard};
use crate::store::{InMemoryStore, Store};
use proptest::prelude::*;
use std::collections::BTreeMap;
use std::sync::Mutex;

const FILL: u8 = 7;

fn meta(shape: &[usize], chunks: &[usize], dtype: &str, order: char) -> ArrayMetadata {
    ArrayMetadata {
        version: ZarrVersion::V2,
        shape: shape.to_vec(),
        chunks: chunks.to_vec(),
        dtype: dtype.to_string(),
        fill_value: FillValue::Bytes(vec![FILL; 16]),
        order,
        codecs: vec![],
        chunk_key_encoding: ChunkKeyEncoding::default(),
        dimension_names: None,
    }
}

fn sharded(shape: &[usize], shards: &[usize], inner: &[usize], dtype: &str) -> ArrayMetadata {
    let configuration = vec![
        ("chunk_shape".to_string(), format!("{inner:?}")),
        ("codecs".to_string(), "[]".to_string()),
    ];
    ArrayMetadata {
        version: ZarrVersion::V3,
        codecs: vec![Codec {
            name: "sharding_indexed".to_string(),
            configuration,
        }],
        ..meta(shape, shards, dtype, 'C')
    }
}

fn step(start: u64, count: u64, stride: u64) -> SelectionStep {
    SelectionStep {
        start,
        count,
        stride,
    }
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

/// Every index of `shape`, in row-major order.
fn indices(shape: &[usize]) -> Vec<Vec<usize>> {
    shape.iter().fold(vec![vec![]], |indices, &extent| {
        let next = |index: Vec<usize>| (0..extent).map(move |i| [&index[..], &[i]].concat());
        indices.into_iter().flat_map(next).collect()
    })
}

/// The place of `index` in a buffer of `shape`.
fn place(index: &[usize], shape: &[usize], order: char) -> usize {
    let along = |place, (&i, &extent): (&usize, &usize)| place * extent + i;
    if order == 'F' {
        index.iter().zip(shape).rev().fold(0, along)
    } else {
        index.iter().zip(shape).fold(0, along)
    }
}

/// Element `n` of a buffer.
fn element(buffer: &[u8], n: usize, size: usize) -> &[u8] {
    &buffer[n * size..][..size]
}

/// The bytes of an array of `elements` elements. None of them is `FILL`.
fn bytes(elements: usize, size: usize) -> Vec<u8> {
    let byte = |i: usize| u8::try_from((i * 31 + i / 200) % 240).unwrap() + 10;
    (0..elements * size).map(byte).collect()
}

/// The chunk at `coords` of an array that has `data`, with the fill value outside.
fn chunk_of(data: &[u8], coords: &[usize], meta: &ArrayMetadata, size: usize) -> Vec<u8> {
    let mut chunk = vec![FILL; meta.chunks.iter().product::<usize>() * size];
    for local in indices(&meta.chunks) {
        let index = coords.iter().zip(&meta.chunks).zip(&local);
        let index: Vec<usize> = index.map(|((c, extent), l)| c * extent + l).collect();
        if index.iter().zip(&meta.shape).all(|(i, extent)| i < extent) {
            let to = place(&local, &meta.chunks, meta.order) * size;
            let from = place(&index, &meta.shape, 'C');
            chunk[to..to + size].copy_from_slice(element(data, from, size));
        }
    }
    chunk
}

/// The elements of the array that `steps` select, as positions in it.
fn selected(steps: &[SelectionStep], shape: &[usize]) -> Vec<usize> {
    let counts: Vec<usize> = steps.iter().map(|step| step.count as usize).collect();
    let index = |position: Vec<usize>| -> Vec<usize> {
        let along = steps.iter().zip(position);
        along
            .map(|(step, i)| step.start as usize + i * step.stride as usize)
            .collect()
    };
    let positions = indices(&counts).into_iter();
    positions.map(|p| place(&index(p), shape, 'C')).collect()
}

/// The grid of an array of `shape` in chunks of `chunks`.
fn grid(shape: &[usize], chunks: &[usize]) -> Vec<Vec<usize>> {
    let counts = shape.iter().zip(chunks).map(|(s, c)| s.div_ceil(*c));
    indices(&counts.collect::<Vec<_>>())
}

fn coords(chunk: &[usize]) -> Vec<u64> {
    chunk.iter().map(|&c| c as u64).collect()
}

#[derive(Debug, Clone)]
struct Case {
    shape: Vec<usize>,
    chunks: Vec<usize>,
    steps: Vec<SelectionStep>,
    dtype: &'static str,
    size: usize,
    order: char,
    /// A bit for each chunk that is not in the store.
    missing: u64,
    /// A bit for each chunk that is stored without the elements outside the array.
    clipped: u64,
}

fn dimension() -> impl Strategy<Value = (usize, usize, SelectionStep)> {
    (1usize..=9, 1usize..=5, 1u64..=4).prop_flat_map(|(extent, chunk, stride)| {
        (0..extent as u64).prop_flat_map(move |start| {
            let most = (extent as u64 - start).div_ceil(stride);
            (1..=most).prop_map(move |count| (extent, chunk, step(start, count, stride)))
        })
    })
}

fn case() -> impl Strategy<Value = Case> {
    let dtype = prop::sample::select(vec![
        ("|u1", 1),
        ("<i2", 2),
        ("|V3", 3),
        ("<f4", 4),
        ("<f8", 8),
        ("<c16", 16),
    ]);
    let dims = prop::collection::vec(dimension(), 0..=3);
    let order = prop::sample::select(vec!['C', 'F']);
    (dims, dtype, order, any::<u64>(), any::<u64>()).prop_map(
        |(dims, (dtype, size), order, missing, clipped)| Case {
            shape: dims.iter().map(|dim| dim.0).collect(),
            chunks: dims.iter().map(|dim| dim.1).collect(),
            steps: dims.into_iter().map(|dim| dim.2).collect(),
            dtype,
            size,
            order,
            missing,
            clipped,
        },
    )
}

/// An array, the store that it is in, and what is expected of both.
struct Stored {
    meta: ArrayMetadata,
    store: InMemoryStore,
    data: Vec<u8>,
}

impl Case {
    fn meta(&self) -> ArrayMetadata {
        meta(&self.shape, &self.chunks, self.dtype, self.order)
    }

    /// An array of which some chunks are missing, and some clipped.
    fn stored(&self) -> Stored {
        let meta = self.meta();
        let mut store = InMemoryStore::new();
        let mut data = bytes(self.shape.iter().product(), self.size);
        for (n, chunk) in grid(&self.shape, &self.chunks).into_iter().enumerate() {
            let is_set = |bits: u64| bits >> (n % 64) & 1 == 1;
            let extents = chunk.iter().zip(&self.chunks).zip(&self.shape);
            let extents: Vec<usize> = extents
                .map(|((c, extent), end)| (end - c * extent).min(*extent))
                .collect();
            if is_set(self.missing) {
                for local in indices(&extents) {
                    let index = chunk.iter().zip(&self.chunks).zip(&local);
                    let index: Vec<usize> = index.map(|((c, e), l)| c * e + l).collect();
                    let at = place(&index, &self.shape, 'C') * self.size;
                    data[at..at + self.size].fill(FILL);
                }
                continue;
            }
            let mut stored = chunk_of(&data, &chunk, &meta, self.size);
            if is_set(self.clipped) {
                let mut inside = vec![0; extents.iter().product::<usize>() * self.size];
                for local in indices(&extents) {
                    let to = place(&local, &extents, self.order) * self.size;
                    let from = place(&local, &self.chunks, self.order);
                    inside[to..to + self.size].copy_from_slice(element(&stored, from, self.size));
                }
                stored = inside;
            }
            write_chunk(&mut store, "a", &coords(&chunk), &meta, &stored).unwrap();
        }
        Stored { meta, store, data }
    }

    /// The elements of `data` that the case selects.
    fn select(&self, data: &[u8]) -> Vec<u8> {
        let selected = selected(&self.steps, &self.shape).into_iter();
        selected
            .flat_map(|n| element(data, n, self.size).to_vec())
            .collect()
    }

    fn selection(&self) -> Selection {
        Selection::from_steps(self.steps.clone())
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    #[test]
    fn write_array_stores_each_chunk_in_its_order_and_padded(case in case()) {
        let meta = case.meta();
        let data = bytes(case.shape.iter().product(), case.size);
        let mut store = InMemoryStore::new();

        write_array(&mut store, "a", &meta, &data).unwrap();

        let chunks = grid(&case.shape, &case.chunks);
        prop_assert_eq!(store.list("").unwrap().len(), chunks.len());
        for chunk in chunks {
            let stored = read_chunk(&store, "a", &coords(&chunk), &meta).unwrap();
            prop_assert_eq!(stored, chunk_of(&data, &chunk, &meta, case.size));
        }
    }

    #[test]
    fn read_array_returns_what_is_selected(case in case()) {
        let Stored { meta, store, data } = case.stored();

        let all = read_array(&store, "a", &Selection::full(0), &meta).unwrap();
        prop_assert_eq!(&all, &data);
        if !case.steps.is_empty() {
            let some = read_array(&store, "a", &case.selection(), &meta).unwrap();
            prop_assert_eq!(some, case.select(&data));
        }
    }

    #[test]
    fn write_array_selection_changes_what_is_selected(case in case()) {
        let Stored { meta, mut store, mut data } = case.stored();
        let selected = if case.steps.is_empty() {
            vec![0]
        } else {
            selected(&case.steps, &case.shape)
        };
        let new: Vec<u8> = bytes(selected.len(), case.size).iter().rev().copied().collect();

        write_array_selection(&mut store, "a", &case.selection(), &meta, &new).unwrap();

        for (n, at) in selected.into_iter().enumerate() {
            data[at * case.size..][..case.size].copy_from_slice(element(&new, n, case.size));
        }
        let all = read_array(&store, "a", &Selection::full(0), &meta).unwrap();
        prop_assert_eq!(&all, &data);
        // What was not stored is stored whole, with the fill value where it has none.
        for chunk in grid(&case.shape, &case.chunks) {
            match read_chunk(&store, "a", &coords(&chunk), &meta) {
                Ok(stored) if stored.len() == case.chunks.iter().product::<usize>() * case.size => {
                    prop_assert_eq!(stored, chunk_of(&data, &chunk, &meta, case.size));
                }
                Ok(_) | Err(ChunkError::Uninitialized) => {}
                Err(error) => prop_assert!(false, "{}", error),
            }
        }
    }

    #[test]
    fn shards_have_padded_inner_chunks_and_read_back(
        case in case(),
        // How many inner chunks a shard has along each dimension.
        inner in prop::array::uniform3(1usize..=3),
    ) {
        let shards: Vec<usize> = case.chunks.iter().zip(inner).map(|(c, n)| c * n).collect();
        let per_dim = &inner[..shards.len()];
        let total: usize = per_dim.iter().product();
        let meta = sharded(&case.shape, &shards, &case.chunks, case.dtype);
        let data = bytes(case.shape.iter().product(), case.size);
        let mut store = InMemoryStore::new();

        write_array(&mut store, "a", &meta, &data).unwrap();

        let all = read_array(&store, "a", &Selection::full(0), &meta).unwrap();
        prop_assert_eq!(&all, &data);
        if !case.steps.is_empty() {
            let some = read_array(&store, "a", &case.selection(), &meta).unwrap();
            prop_assert_eq!(some, case.select(&data));
        }
        let plain = ArrayMetadata { order: 'C', ..case.meta() };
        for shard in grid(&case.shape, &shards) {
            let key = chunk_key_for_array("a", &coords(&shard), &meta.chunk_key_encoding);
            let bytes = store.get(&key).unwrap();
            for (n, inner) in indices(per_dim).into_iter().enumerate() {
                let chunk = shard.iter().zip(per_dim).zip(&inner);
                let chunk: Vec<usize> = chunk.map(|((s, n), i)| s * n + i).collect();
                let stored = read_inner_chunk_from_shard(&bytes, n, total, &[], 1).unwrap();
                let starts = chunk.iter().zip(&case.chunks).zip(&case.shape);
                let expected = if starts.clone().all(|((c, extent), end)| c * extent < *end) {
                    chunk_of(&data, &chunk, &plain, case.size)
                } else {
                    vec![]
                };
                prop_assert_eq!(stored, expected);
            }
        }
    }

    #[test]
    fn write_array_selection_changes_what_is_selected_of_a_shard(
        case in case(),
        inner in prop::array::uniform3(1usize..=3),
        written in any::<bool>(),
    ) {
        let shards: Vec<usize> = case.chunks.iter().zip(inner).map(|(c, n)| c * n).collect();
        let meta = sharded(&case.shape, &shards, &case.chunks, case.dtype);
        let all = Selection::full(0);
        let mut store = InMemoryStore::new();
        let empty = read_array(&store, "a", &all, &meta).unwrap();
        let mut data = empty.clone();
        if written {
            data = bytes(case.shape.iter().product(), case.size);
            write_array(&mut store, "a", &meta, &data).unwrap();
        }

        let new: Vec<u8> = case.select(&data).iter().map(|byte| !byte).collect();
        write_array_selection(&mut store, "a", &case.selection(), &meta, &new).unwrap();
        let plain = case.meta();
        let mut expected = InMemoryStore::new();
        write_array(&mut expected, "a", &plain, &data).unwrap();
        write_array_selection(&mut expected, "a", &case.selection(), &plain, &new).unwrap();
        prop_assert_eq!(
            read_array(&store, "a", &all, &meta).unwrap(),
            read_array(&expected, "a", &all, &plain).unwrap()
        );
    }
}

// ---------------------------------------------------------------------------
// Fortran order
// ---------------------------------------------------------------------------

#[test]
fn the_chunks_of_an_array_in_fortran_order_are_column_major() {
    let two = meta(&[2, 3], &[2, 2], "|u1", 'F');
    let data = [1, 2, 3, 4, 5, 6];
    let full = Selection::full(2);

    let (mut store, mut by_selection) = (InMemoryStore::new(), InMemoryStore::new());
    write_array(&mut store, "a", &two, &data).unwrap();
    write_array_selection(&mut by_selection, "a", &full, &two, &data).unwrap();

    for store in [&store, &by_selection] {
        assert_eq!(read_chunk(store, "a", &[0, 0], &two).unwrap(), [1, 4, 2, 5]);
        let last = read_chunk(store, "a", &[0, 1], &two).unwrap();
        assert_eq!(last, [3, 6, FILL, FILL]);
        assert_eq!(read_array(store, "a", &full, &two).unwrap(), data);
    }

    let mut clipped = InMemoryStore::new();
    write_chunk(&mut clipped, "a", &[0, 0], &two, &[1, 4, 2, 5]).unwrap();
    write_chunk(&mut clipped, "a", &[0, 1], &two, &[3, 6]).unwrap();
    assert_eq!(read_array(&clipped, "a", &full, &two).unwrap(), data);
    let row = Selection::from_steps(vec![step(1, 1, 1), step(0, 3, 1)]);
    assert_eq!(read_array(&clipped, "a", &row, &two).unwrap(), [4, 5, 6]);

    let three = meta(&[2, 3, 2], &[2, 2, 2], "|u1", 'F');
    let data: Vec<u8> = (1..=12).collect();
    write_array(&mut store, "b", &three, &data).unwrap();
    let first = read_chunk(&store, "b", &[0, 0, 0], &three).unwrap();
    assert_eq!(first, [1, 7, 3, 9, 2, 8, 4, 10]);
}

/// In v3 only a `transpose` codec changes the order of a chunk. The metadata has an
/// order of its own if it comes from a v2 array.
#[test]
fn the_chunks_of_a_v3_array_are_row_major_whatever_its_order_is() {
    let plain = ArrayMetadata {
        version: ZarrVersion::V3,
        ..meta(&[2, 3], &[2, 2], "|u1", 'F')
    };
    let shards = ArrayMetadata {
        order: 'F',
        ..sharded(&[2, 3], &[2, 2], &[2, 2], "|u1")
    };
    let data = [1, 2, 3, 4, 5, 6];
    let one = Selection::from_steps(vec![step(1, 1, 1), step(0, 1, 1)]);

    let mut store = InMemoryStore::new();
    write_array(&mut store, "a", &plain, &data).unwrap();
    assert_eq!(store.get("a/c/0/0").unwrap(), [1, 2, 4, 5]);
    write_array_selection(&mut store, "a", &one, &plain, &[9]).unwrap();
    assert_eq!(store.get("a/c/0/0").unwrap(), [1, 2, 9, 5]);
    let read = read_array(&store, "a", &Selection::full(2), &plain).unwrap();
    assert_eq!(read, [1, 2, 3, 9, 5, 6]);

    write_array(&mut store, "b", &shards, &data).unwrap();
    assert_eq!(store.get("b/c/0/0").unwrap()[..4], [1, 2, 4, 5]);
    let read = read_array(&store, "b", &Selection::full(2), &shards).unwrap();
    assert_eq!(read, data);
    assert_eq!(read_array(&store, "b", &one, &shards).unwrap(), [4]);
}

// ---------------------------------------------------------------------------
// Shards
// ---------------------------------------------------------------------------

/// The array of 5 x 5 with `10 + 5 * row + column`, in shards of 4 x 4 of 2 x 2.
fn five_by_five() -> (ArrayMetadata, Vec<u8>) {
    (
        sharded(&[5, 5], &[4, 4], &[2, 2], "|u1"),
        (10..35).collect(),
    )
}

#[test]
fn an_inner_chunk_at_the_edge_has_the_fill_value_and_one_outside_is_not_stored() {
    let (meta, data) = five_by_five();
    let mut store = InMemoryStore::new();
    write_array(&mut store, "a", &meta, &data).unwrap();

    let inner = |shard: &str, n| {
        let bytes = store.get(&format!("a/c/{shard}")).unwrap();
        read_inner_chunk_from_shard(&bytes, n, 4, &[], 1).unwrap()
    };
    assert_eq!(inner("0/1", 0), [14, FILL, 19, FILL]);
    assert_eq!(inner("1/1", 0), [34, FILL, FILL, FILL]);
    let bytes = store.get("a/c/1/1").unwrap();
    // One inner chunk, and an index of 4 entries of which 3 are empty.
    assert_eq!(bytes.len(), 4 + 4 * 16);
    assert_eq!(bytes[4 + 16..], [0xFF; 3 * 16]);
}

/// zarr-python leaves the inner chunks outside in a shard when an array is resized,
/// and earlier versions of Consus stored those at the edge without the padding.
#[test]
fn inner_chunks_outside_the_array_are_not_read_into_it() {
    let (meta, data) = five_by_five();
    for clipped in [false, true] {
        let mut store = InMemoryStore::new();
        for shard in grid(&[5, 5], &[4, 4]) {
            let inner = indices(&[2, 2]).into_iter().enumerate().map(|(n, inner)| {
                let origin = [0, 1].map(|dim| 4 * shard[dim] + 2 * inner[dim]);
                let cells = indices(&[2, 2]).into_iter().filter_map(|local| {
                    let [row, column] = [origin[0] + local[0], origin[1] + local[1]];
                    let outside = u8::try_from(200 + n).unwrap();
                    match row < 5 && column < 5 {
                        true => Some(data[5 * row + column]),
                        false if clipped && origin[0] < 5 && origin[1] < 5 => None,
                        false => Some(outside),
                    }
                });
                (n, cells.collect())
            });
            let bytes = write_shard(&inner.collect::<BTreeMap<_, _>>(), 4);
            store
                .set(&format!("a/c/{}/{}", shard[0], shard[1]), &bytes)
                .unwrap();
        }

        let explicit = Selection::from_steps(vec![step(0, 5, 1), step(0, 5, 1)]);
        for selection in [Selection::full(2), explicit] {
            let read = read_array(&store, "a", &selection, &meta).unwrap();
            assert_eq!(read, data, "clipped: {clipped}");
        }
    }
}

#[test]
fn an_inner_chunk_of_no_bytes_has_the_fill_value() {
    let meta = sharded(&[4], &[4], &[2], "|u1");
    let mut store = InMemoryStore::new();
    let shard = write_shard(&BTreeMap::from([(0, vec![]), (1, vec![1, 2])]), 2);
    store.set("a/c/0", &shard).unwrap();
    let read = read_array(&store, "a", &Selection::full(1), &meta).unwrap();
    assert_eq!(read, [FILL, FILL, 1, 2]);
}

#[test]
fn an_inner_chunk_of_another_size_is_an_error() {
    let meta = sharded(&[2], &[2], &[2], "|u1");
    let mut store = InMemoryStore::new();
    let shard = write_shard(&BTreeMap::from([(0, vec![1, 2, 3])]), 1);
    store.set("a/c/0", &shard).unwrap();
    for selection in [
        Selection::full(1),
        Selection::from_steps(vec![step(0, 1, 1)]),
    ] {
        let error = read_array(&store, "a", &selection, &meta).unwrap_err();
        assert_eq!(error, ChunkError::UnexpectedLength);
    }
}

// ---------------------------------------------------------------------------
// Shapes
// ---------------------------------------------------------------------------

#[test]
fn an_array_with_a_dimension_of_zero_has_no_chunk() {
    for shape in [[0, 5], [5, 0]] {
        for meta in [
            meta(&shape, &[4, 4], "|u1", 'C'),
            sharded(&shape, &[4, 4], &[2, 2], "|u1"),
        ] {
            let mut store = InMemoryStore::new();
            write_array(&mut store, "a", &meta, &[]).unwrap();
            assert!(store.list("").unwrap().is_empty(), "{shape:?}");
            let read = read_array(&store, "a", &Selection::full(2), &meta).unwrap();
            assert!(read.is_empty(), "{shape:?}");
            let error = write_array(&mut store, "a", &meta, &[1]).unwrap_err();
            assert_eq!(error, ChunkError::UnexpectedLength, "{shape:?}");
        }
    }
    // An element of 1 TiB, of which there is none.
    for dtype in ["|u1", "|V1099511627776"] {
        let plain = meta(&[0, 5], &[1, 1], dtype, 'C');
        let mut store = InMemoryStore::new();
        write_array_selection(&mut store, "a", &Selection::full(2), &plain, &[]).unwrap();
        for meta in [plain, sharded(&[0, 5], &[1, 1], &[1, 1], dtype)] {
            write_array(&mut store, "a", &meta, &[]).unwrap();
            let read = read_array(&store, "a", &Selection::full(2), &meta).unwrap();
            assert!(read.is_empty());
        }
        assert!(store.list("").unwrap().is_empty());
    }
}

/// Everything that reads or writes an array of 5 elements in each of the last two
/// dimensions, with one cell of a selection.
fn errors(meta: &ArrayMetadata, shard: &[u8]) -> [ChunkError; 5] {
    let mut store = InMemoryStore::new();
    let cells: usize = meta.shape.iter().product();
    let key = chunk_key_for_array("a", &vec![0; meta.shape.len()], &meta.chunk_key_encoding);
    let write = write_array(&mut store, "a", meta, &vec![1; cells]).unwrap_err();
    assert!(store.list("").unwrap().is_empty());
    let nothing_stored = read_array(&store, "a", &Selection::full(0), meta).unwrap_err();
    store.set(&key, shard).unwrap();
    let one = Selection::from_steps(vec![step(0, 1, 1); meta.shape.len()]);
    [
        write,
        nothing_stored,
        read_array(&store, "a", &Selection::full(0), meta).unwrap_err(),
        read_array(&store, "a", &one, meta).unwrap_err(),
        match crate::shard::extract_sharding_config(&meta.codecs) {
            // Shards are written as a whole.
            Some(_) => read_array(&store, "a", &one, meta).unwrap_err(),
            None => write_array_selection(&mut store, "a", &one, meta, &[1]).unwrap_err(),
        },
    ]
}

#[test]
fn a_chunk_shape_that_overflows_is_an_error_everywhere() {
    let half = 1usize << (usize::BITS / 2);
    let shape = [1, 5, 5];
    for meta in [
        meta(&shape, &[1, half, half], "|u1", 'C'),
        meta(&shape, &[1, half, half], "|u1", 'F'),
        sharded(&shape, &[1, half, half], &[1, 1, 1], "|u1"),
        sharded(&shape, &[1, half, half], &[1, half, half], "|u1"),
        // `usize` counts these inner chunks, but not the bytes of their index.
        sharded(&shape, &[1, half / 4, half / 4], &[1, 1, 1], "|u1"),
    ] {
        for stored in [&[0; 16][..], &[9; 25]] {
            assert_eq!(
                errors(&meta, stored),
                [const { ChunkError::ChunkSizeOverflow }; 5]
            );
        }
    }
}

#[test]
fn a_shard_that_the_allocator_refuses_is_an_error() {
    // The index is as large as a buffer can be.
    let shards = sharded(&[1], &[isize::MAX as usize / 16], &[1], "|u1");
    let mut store = InMemoryStore::new();
    let error = write_array(&mut store, "a", &shards, &[1]).unwrap_err();
    assert_eq!(error, ChunkError::AllocationFailed);
}

#[test]
fn a_chunk_shape_with_a_zero_or_another_rank_is_an_error_everywhere() {
    for meta in [
        meta(&[5], &[0], "|u1", 'C'),
        meta(&[5], &[2, 2], "|u1", 'C'),
        meta(&[5, 5], &[2], "|u1", 'C'),
        sharded(&[5], &[0], &[1], "|u1"),
        sharded(&[5], &[2], &[0], "|u1"),
        sharded(&[5], &[2], &[2, 1], "|u1"),
        sharded(&[5, 5], &[2, 2], &[2], "|u1"),
    ] {
        let expected = [const { ChunkError::ChunkOutOfBounds }; 5];
        assert_eq!(errors(&meta, &[0; 16]), expected, "{:?}", meta.chunks);
    }
}

#[test]
fn a_step_past_the_largest_index_is_out_of_bounds() {
    let meta = meta(&[5], &[2], "|u1", 'C');
    for step in [
        step(u64::MAX, 1, 1),
        step(0, u64::MAX, 1),
        step(1, 2, u64::MAX),
        step(1, u64::MAX / 2 + 2, 2),
    ] {
        let selection = Selection::from_steps(vec![step]);
        let error = read_array(&InMemoryStore::new(), "a", &selection, &meta).unwrap_err();
        assert_eq!(error, ChunkError::ChunkOutOfBounds, "{:?}", selection.steps);
    }

    // No index is as large as the largest extent.
    let largest = ArrayMetadata {
        shape: vec![usize::MAX],
        ..meta
    };
    for step in [step(u64::MAX, 1, 1), step(3, u64::MAX / 2, 2)] {
        let selection = Selection::from_steps(vec![step]);
        let error = read_array(&InMemoryStore::new(), "a", &selection, &largest).unwrap_err();
        assert_eq!(error, ChunkError::ChunkOutOfBounds, "{:?}", selection.steps);
    }
    let last = Selection::from_steps(vec![step(usize::MAX as u64 - 1, 1, 1)]);
    let mut store = InMemoryStore::new();
    write_array_selection(&mut store, "a", &last, &largest, &[9]).unwrap();
    assert_eq!(read_array(&store, "a", &last, &largest).unwrap(), [9]);
}

// ---------------------------------------------------------------------------
// What is asked of the store
// ---------------------------------------------------------------------------

/// A store that notes how many keys each request has.
#[derive(Default)]
struct Watched {
    inner: InMemoryStore,
    requests: Mutex<Vec<usize>>,
    /// The number of values that a request returns too few.
    lost: usize,
}

impl Store for Watched {
    fn get(&self, key: &str) -> consus_core::Result<Vec<u8>> {
        self.requests.lock().unwrap().push(1);
        self.inner.get(key)
    }
    fn set(&mut self, key: &str, value: &[u8]) -> consus_core::Result<()> {
        self.inner.set(key, value)
    }
    fn delete(&mut self, key: &str) -> consus_core::Result<()> {
        self.inner.delete(key)
    }
    fn list(&self, prefix: &str) -> consus_core::Result<Vec<String>> {
        self.inner.list(prefix)
    }
    fn contains(&self, key: &str) -> consus_core::Result<bool> {
        self.inner.contains(key)
    }
    fn get_many(&self, keys: &[&str]) -> Vec<consus_core::Result<Vec<u8>>> {
        self.requests.lock().unwrap().push(keys.len());
        let found = keys.iter().skip(self.lost);
        found.map(|key| self.inner.get(key)).collect()
    }
}

impl Watched {
    fn requests(&mut self) -> Vec<usize> {
        std::mem::take(self.requests.get_mut().unwrap())
    }
}

/// The array has 2^60 elements, so a read that went through its chunks would not
/// end.
#[test]
fn only_the_chunks_that_a_selection_meets_are_asked_for() {
    let far = 1usize << 60;
    let three = Selection::from_steps(vec![step(5, 3, far as u64 / 4)]);
    let mut store = Watched::default();

    let plain = meta(&[far], &[1000], "|u1", 'C');
    write_array_selection(&mut store, "a", &three, &plain, &[1, 2, 3]).unwrap();
    assert_eq!(store.list("").unwrap().len(), 3);
    assert_eq!(store.requests(), [1, 1, 1]);
    assert_eq!(read_array(&store, "a", &three, &plain).unwrap(), [1, 2, 3]);
    assert_eq!(store.requests(), [3]);

    let shards = sharded(&[far], &[1000], &[10], "|u1");
    assert_eq!(read_array(&store, "b", &three, &shards).unwrap(), [FILL; 3]);
    assert_eq!(store.requests(), [1, 1, 1]);
}

#[test]
fn a_read_asks_for_a_part_of_the_chunks_at_a_time() {
    // 40 chunks of 4 MiB, of which none is stored, and 16 are the fewest.
    let large = meta(&[40], &[1 << 22], "|u1", 'C');
    let large = ArrayMetadata {
        shape: vec![40 << 22],
        ..large
    };
    let every = Selection::from_steps(vec![step(0, 40, 1 << 22)]);
    let mut store = Watched::default();
    assert_eq!(read_array(&store, "a", &every, &large).unwrap(), [FILL; 40]);
    assert_eq!(store.requests(), [16, 16, 8]);

    // Chunks of 64 KiB, of which 16 MiB are 256.
    let medium = meta(&[300 << 16], &[1 << 16], "|u1", 'C');
    let every = Selection::from_steps(vec![step(0, 300, 1 << 16)]);
    read_array(&store, "a", &every, &medium).unwrap();
    assert_eq!(store.requests(), [256, 44]);

    // Chunks of a byte, of which 4,096 are the most.
    let small = meta(&[10_000], &[1], "|u1", 'C');
    read_array(&store, "a", &Selection::full(1), &small).unwrap();
    assert_eq!(store.requests(), [4_096, 4_096, 1_808]);
}

#[test]
fn a_chunk_that_is_replaced_is_not_read() {
    let meta = meta(&[5], &[2], "|u1", 'C');
    let mut store = Watched::default();
    // Neither size is one of a chunk.
    store.set("a/c/1", &[9; 7]).unwrap();
    store.set("a/c/2", &[9; 7]).unwrap();
    let from_two = Selection::from_steps(vec![step(2, 3, 1)]);
    write_array_selection(&mut store, "a", &from_two, &meta, &[1, 2, 3]).unwrap();
    assert!(store.requests().is_empty());
    assert_eq!(read_chunk(&store, "a", &[2], &meta).unwrap(), [3, FILL]);
}

#[test]
fn a_store_that_returns_too_few_values_is_an_error() {
    let meta = meta(&[4], &[2], "|u1", 'C');
    let mut store = Watched::default();
    write_array(&mut store, "a", &meta, &[1, 2, 3, 4]).unwrap();
    store.lost = 1;
    let error = read_array(&store, "a", &Selection::full(1), &meta).unwrap_err();
    assert!(matches!(error, ChunkError::StoreError(_)), "{error}");
}
