//! Memory that a chunk takes to decode, against the size that its array gives it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use consus_core::ParseBudget;
use consus_zarr::chunk::{
    ChunkError, Selection, SelectionStep, read_array, read_array_with_budget, read_chunk,
    read_chunk_with_budget, write_array, write_array_selection, write_array_selection_with_budget,
};
use consus_zarr::codec::{CodecPipeline, default_registry};
use consus_zarr::metadata::{ArrayMetadata, ChunkKeyEncoding, Codec, FillValue, ZarrVersion};
use consus_zarr::shard::write_shard;
use consus_zarr::store::{InMemoryStore, Store};

thread_local! {
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, with the bytes of each thread counted.
struct Counting;

// SAFETY: both methods forward their arguments unchanged to `System`, which
// meets the contract of `GlobalAlloc`, and the provided `alloc_zeroed` and
// `realloc` go through them. The counters are plain thread-local cells that
// allocate nothing and have no destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        CURRENT.set(CURRENT.get().wrapping_add(layout.size()));
        PEAK.set(PEAK.get().max(CURRENT.get()));
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        CURRENT.set(CURRENT.get().saturating_sub(layout.size()));
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn peak_of<T>(action: impl FnOnce() -> T) -> (T, usize) {
    let before = CURRENT.get();
    PEAK.set(before);
    let result = action();
    (result, PEAK.get() - before)
}

/// Shape of a chunk, of bytes.
const CHUNK: [usize; 2] = [8, 16];
const CHUNK_BYTES: usize = CHUNK[0] * CHUNK[1];
/// What decoders need for their state.
const STATE: usize = 512 << 10;

fn codec(name: &str, configuration: &[(&str, &str)]) -> Codec {
    Codec {
        name: name.into(),
        configuration: configuration
            .iter()
            .map(|&(key, value)| (key.into(), value.into()))
            .collect(),
    }
}

/// Chains of codecs that expand. The last four have more than one stage.
fn chains() -> Vec<Vec<Codec>> {
    let bytes = || codec("bytes", &[("endian", "little")]);
    let level = |name| codec(name, &[("level", "3")]);
    vec![
        vec![level("gzip")],
        vec![level("zlib")],
        vec![level("zstd")],
        vec![level("lz4")],
        vec![bytes(), level("gzip"), codec("crc32", &[])],
        vec![codec("crc32", &[]), level("gzip")],
        vec![bytes(), level("lz4"), level("zstd")],
        vec![level("zstd"), codec("crc32", &[]), level("gzip")],
    ]
}

fn names(chain: &[Codec]) -> String {
    let names: Vec<_> = chain.iter().map(|codec| codec.name.as_str()).collect();
    names.join(", ")
}

fn array(codecs: Vec<Codec>) -> ArrayMetadata {
    ArrayMetadata {
        version: ZarrVersion::V3,
        shape: CHUNK.to_vec(),
        chunks: CHUNK.to_vec(),
        dtype: "|u1".into(),
        fill_value: FillValue::Int(0),
        order: 'C',
        codecs,
        chunk_key_encoding: ChunkKeyEncoding::default(),
        dimension_names: None,
    }
}

/// A store with `chunk` as the only one of array `a`, encoded or not.
fn store_with(chunk: &[u8]) -> InMemoryStore {
    let mut store = InMemoryStore::new();
    store.set("a/c/0/0", chunk).expect("store");
    store
}

fn encode(chain: &[Codec], data: &[u8]) -> Vec<u8> {
    CodecPipeline::new(chain.to_vec())
        .compress(data, default_registry())
        .expect("encode")
}

#[test]
fn a_chunk_longer_than_its_shape_is_not_expanded() {
    let whole = vec![7; CHUNK_BYTES];
    for chain in chains() {
        let name = names(&chain);
        let meta = array(chain.clone());
        let store = store_with(&encode(&chain, &whole));
        assert_eq!(read_chunk(&store, "a", &[0, 0], &meta).expect(&name), whole);
        let read = read_array(&store, "a", &Selection::full(2), &meta).expect(&name);
        assert_eq!(read, whole);

        for length in [CHUNK_BYTES + 1, 32 << 20] {
            let store = store_with(&encode(&chain, &vec![0; length]));
            let (chunk, peak) = peak_of(|| read_chunk(&store, "a", &[0, 0], &meta));
            assert!(
                matches!(chunk, Err(ChunkError::UnexpectedLength)),
                "{name}: {length} bytes: {:?}",
                chunk.map(|chunk| chunk.len())
            );
            assert!(peak <= STATE, "{name}: {length} bytes took {peak}");
            let (read, peak) = peak_of(|| read_array(&store, "a", &Selection::full(2), &meta));
            assert!(matches!(read, Err(ChunkError::UnexpectedLength)), "{name}");
            assert!(peak <= STATE, "{name}: {length} bytes took {peak}");
        }
    }
}

/// Each stage has a limit. Here the outer one is what expands.
#[test]
fn a_stage_longer_than_an_encoded_chunk_is_not_expanded() {
    let chain = ["lz4", "zstd"].map(|name| codec(name, &[("level", "3")]));
    let store = store_with(&encode(&chain[1..], &vec![0; 32 << 20]));
    let meta = array(chain.to_vec());
    let (chunk, peak) = peak_of(|| read_chunk(&store, "a", &[0, 0], &meta));
    assert!(matches!(chunk, Err(ChunkError::UnexpectedLength)));
    assert!(peak <= STATE, "took {peak}");
}

#[test]
fn an_inner_chunk_longer_than_its_shape_is_not_expanded() {
    let half = vec![7; CHUNK_BYTES / 2];
    for chain in chains() {
        let name = names(&chain);
        let inner = serde_json::to_string(
            &chain
                .iter()
                .map(|codec| {
                    let configuration: serde_json::Map<_, _> = codec
                        .configuration
                        .iter()
                        .map(|(key, value)| {
                            let value = value
                                .parse::<i64>()
                                .map_or_else(|_| value.as_str().into(), Into::into);
                            (key.clone(), value)
                        })
                        .collect();
                    serde_json::json!({"name": codec.name, "configuration": configuration})
                })
                .collect::<Vec<_>>(),
        )
        .expect("codecs");
        // Two inner chunks of 4 rows each.
        let sharding = [("chunk_shape", "[4,16]"), ("codecs", inner.as_str())];
        let meta = array(vec![codec("sharding_indexed", &sharding)]);
        let shard = |second: &[u8]| {
            let chunks = [encode(&chain, &half), encode(&chain, second)];
            store_with(&write_shard(&(0..).zip(chunks).collect(), 2))
        };

        let read = read_array(&shard(&half), "a", &Selection::full(2), &meta).expect(&name);
        assert_eq!(read, [&half[..], &half[..]].concat(), "{name}");
        for length in [CHUNK_BYTES / 2 + 1, 32 << 20] {
            let store = shard(&vec![0; length]);
            let (read, peak) = peak_of(|| read_array(&store, "a", &Selection::full(2), &meta));
            assert!(
                matches!(read, Err(ChunkError::UnexpectedLength)),
                "{name}: {length} bytes: {read:?}"
            );
            assert!(peak <= STATE, "{name}: {length} bytes took {peak}");
        }
    }
}

/// Data that no codec can compress takes more space with each one. The limits of
/// the stages have room for that.
#[test]
fn incompressible_chunks_decode_through_any_two_compressors() {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let noise: Vec<u8> = std::iter::repeat_with(|| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u8
    })
    .take(1 << 20)
    .collect();
    let compressors = ["gzip", "zlib", "zstd", "lz4"];
    for length in [0, 1, 1000, noise.len()] {
        let data = &noise[..length];
        for first in compressors {
            for second in compressors {
                let chain = [first, second, "crc32"].map(|name| codec(name, &[("level", "1")]));
                let pipeline = CodecPipeline::new(chain.to_vec());
                let encoded = encode(&chain, data);
                assert!(encoded.len() > length);
                let decoded = pipeline
                    .decompress_within(&encoded, length, default_registry())
                    .unwrap_or_else(|error| panic!("{first}, {second}, {length}: {error:?}"));
                assert!(decoded == data, "{first}, {second}, {length}");
            }
        }
    }
}

/// A budget for buffers of `bytes` bytes.
fn budget(bytes: usize) -> ParseBudget {
    ParseBudget {
        max_alloc_bytes: bytes,
        ..ParseBudget::DEFAULT
    }
}

/// Elements of a variable length have no size to check a chunk against, so it may
/// have what the budget allows.
#[test]
fn a_chunk_of_elements_without_a_fixed_size_has_the_budget_as_its_limit() {
    let chain = vec![codec("gzip", &[("level", "3")])];
    let mut meta = array(chain.clone());
    meta.dtype = "string".into();
    let text = vec![b'a'; 10 * CHUNK_BYTES];
    let store = store_with(&encode(&chain, &text));
    assert_eq!(
        read_chunk(&store, "a", &[0, 0], &meta).expect("chunk"),
        text
    );
    let read = |bytes| read_chunk_with_budget(&store, "a", &[0, 0], &meta, &budget(bytes));
    assert_eq!(read(text.len()).expect("chunk"), text);
    let error = read(text.len() - 1).expect_err("over the budget");
    assert!(matches!(error, ChunkError::StoreError(_)), "{error}");
}

/// The size of a chunk is that of its elements in numpy: five characters take 20
/// bytes, and `bfloat16` two.
#[test]
fn chunks_of_text_and_of_bfloat16_have_their_size() {
    let chain = vec![codec("zstd", &[("level", "3")])];
    for (dtype, size) in [
        ("<U5", 20),
        (">U3", 12),
        ("bfloat16", 2),
        ("|S7", 7),
        ("|V3", 3),
    ] {
        let mut meta = array(chain.clone());
        meta.dtype = dtype.into();
        let data: Vec<u8> = (0..CHUNK_BYTES * size).map(|byte| byte as u8).collect();
        let store = store_with(&encode(&chain, &data));
        assert_eq!(
            read_chunk(&store, "a", &[0, 0], &meta).expect(dtype),
            data,
            "{dtype}"
        );
        let read = read_array(&store, "a", &Selection::full(2), &meta).expect(dtype);
        assert_eq!(read, data, "{dtype}");
    }
}

/// The byte order is that of a number, and a complex one has two. The stored bytes
/// are those of zarr-python 3.5 for `[1+2j, -3+0.5j]` with a big-endian serializer.
#[test]
fn the_parts_of_a_complex_number_are_swapped_each() {
    let mut meta = array(vec![codec("bytes", &[("endian", "big")])]);
    (meta.shape, meta.chunks) = (vec![2], vec![2]);
    meta.dtype = "complex64".into();
    let stored = [
        0x3f, 0x80, 0, 0, 0x40, 0, 0, 0, 0xc0, 0x40, 0, 0, 0x3f, 0, 0, 0,
    ];
    let mut store = InMemoryStore::new();
    store.set("a/c/0", &stored).expect("store");
    let numbers: Vec<u8> = [1.0_f32, 2.0, -3.0, 0.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let full = Selection::full(1);
    assert_eq!(
        read_chunk(&store, "a", &[0], &meta).expect("chunk"),
        numbers
    );
    assert_eq!(
        read_array(&store, "a", &full, &meta).expect("array"),
        numbers
    );

    let mut written = InMemoryStore::new();
    write_array(&mut written, "a", &meta, &numbers).expect("write");
    assert_eq!(written.get("a/c/0").expect("chunk"), stored);

    let inner = r#"[{"name":"bytes","configuration":{"endian":"big"}}]"#;
    let sharding = [("chunk_shape", "[2]"), ("codecs", inner)];
    meta.codecs = vec![codec("sharding_indexed", &sharding)];
    write_array(&mut written, "a", &meta, &numbers).expect("write shard");
    assert_eq!(written.get("a/c/0").expect("shard")[..16], stored);
    assert_eq!(
        read_array(&written, "a", &full, &meta).expect("shard"),
        numbers
    );
}

/// Check that a read is refused for the size of a chunk, before anything is
/// expanded.
fn assert_refused(overflows: bool, read: impl FnOnce() -> Result<Vec<u8>, ChunkError>) {
    let (read, peak) = peak_of(read);
    let size = read.as_ref().map(Vec::len);
    match read {
        Err(ChunkError::ChunkSizeOverflow) => assert!(overflows),
        Err(ChunkError::StoreError(_)) => assert!(!overflows),
        _ => panic!("{size:?}"),
    }
    assert!(peak <= STATE, "took {peak}");
}

/// The metadata is as untrusted as the chunks: a chunk shape above the budget does
/// not raise the limit.
#[test]
fn a_chunk_shape_over_the_budget_is_refused_before_a_chunk_is_expanded() {
    let zeros = vec![0; 32 << 20];
    let names = ["gzip", "zlib", "zstd", "lz4"];
    // The first shape has more elements than `usize` counts.
    let cases = [(usize::MAX / 2, true), (1 << 14, false)];
    for (name, (huge, overflows)) in names.iter().flat_map(|name| cases.map(|case| (name, case))) {
        let chain = vec![codec(name, &[("level", "3")])];
        let bomb = encode(&chain, &zeros);

        let mut plain = array(chain);
        plain.shape = vec![1, 1];
        plain.chunks = vec![huge, huge];
        let store = store_with(&bomb);
        let full = Selection::full(2);
        assert_refused(overflows, || read_array(&store, "a", &full, &plain));
        assert_refused(overflows, || read_chunk(&store, "a", &[0, 0], &plain));

        let inner_shape = format!("[{huge},{huge}]");
        let inner = format!(r#"[{{"name":"{name}","configuration":{{"level":3}}}}]"#);
        let sharding = [
            ("chunk_shape", inner_shape.as_str()),
            ("codecs", inner.as_str()),
        ];
        let mut sharded = array(vec![codec("sharding_indexed", &sharding)]);
        sharded.shape = vec![1, 1];
        let store = store_with(&write_shard(&[(0, bomb)].into(), 1));
        assert_refused(overflows, || read_array(&store, "a", &full, &sharded));
    }
}

/// A caller sets the budget. The size of the array, and of its one chunk, is just
/// within the first one and just over the second.
#[test]
fn a_caller_can_raise_and_lower_the_budget() {
    let data: Vec<u8> = (0..CHUNK_BYTES as u8).collect();
    let gzip = codec("gzip", &[("level", "3")]);
    let inner = r#"[{"name":"gzip","configuration":{"level":3}}]"#;
    let sharding = [("chunk_shape", "[8,16]"), ("codecs", inner)];
    for codecs in [
        vec![],
        vec![gzip],
        vec![codec("sharding_indexed", &sharding)],
    ] {
        let name = names(&codecs);
        let is_sharded = name == "sharding_indexed";
        let meta = array(codecs);
        let mut store = InMemoryStore::new();
        write_array(&mut store, "a", &meta, &data).expect("write");
        let (room, tight) = (budget(CHUNK_BYTES), budget(CHUNK_BYTES - 1));

        let full = Selection::full(2);
        let read = |budget| read_array_with_budget(&store, "a", &full, &meta, budget);
        assert_eq!(read(&room).expect("array"), data, "{name}");
        assert!(
            matches!(read(&tight), Err(ChunkError::StoreError(_))),
            "{name}"
        );

        // One element is within any budget, but not the chunk that has it.
        let step = |start| SelectionStep {
            start,
            count: 1,
            stride: 1,
        };
        let one = Selection {
            steps: vec![step(1), step(2)],
        };
        let read = |budget| read_array_with_budget(&store, "a", &one, &meta, budget);
        assert_eq!(read(&room).expect("element"), [18], "{name}");
        assert!(
            matches!(read(&tight), Err(ChunkError::StoreError(_))),
            "{name}"
        );
        if !is_sharded {
            let read = |budget| read_chunk_with_budget(&store, "a", &[0, 0], &meta, budget);
            assert_eq!(read(&room).expect("chunk"), data, "{name}");
            // A chunk without codecs is what the store has, and nothing expands.
            assert_eq!(read(&tight).is_ok(), name.is_empty(), "{name}");
        }

        // The chunk that has the element is over the budget, also if it is not stored.
        let mut empty = InMemoryStore::new();
        let written =
            write_array_selection_with_budget(&mut empty, "a", &one, &meta, &[99], &tight);
        assert!(matches!(written, Err(ChunkError::StoreError(_))), "{name}");
        assert!(empty.is_empty(), "{name}");
        let mut write =
            |budget| write_array_selection_with_budget(&mut store, "a", &one, &meta, &[99], budget);
        assert!(
            matches!(write(&tight), Err(ChunkError::StoreError(_))),
            "{name}"
        );
        write(&room).expect("write an element");
        let mut changed = data.clone();
        changed[18] = 99;
        let read = read_array(&store, "a", &full, &meta).expect("array");
        assert_eq!(read, changed, "{name}");
    }
}

/// A compressed chunk over the 64 MiB of the default budget.
#[test]
fn a_chunk_over_the_default_budget_needs_a_larger_one() {
    const ROWS: usize = (64 << 20) / 16 + 1;
    let chain = vec![codec("zstd", &[("level", "1")])];
    let mut meta = array(chain.clone());
    (meta.shape, meta.chunks) = (vec![ROWS, 16], vec![ROWS, 16]);
    let store = store_with(&encode(&chain, &vec![7; ROWS * 16]));
    let error = read_chunk(&store, "a", &[0, 0], &meta).expect_err("over 64 MiB");
    assert!(matches!(error, ChunkError::StoreError(_)), "{error}");
    let room = budget(ROWS * 16);
    let chunk = read_chunk_with_budget(&store, "a", &[0, 0], &meta, &room);
    assert!(chunk.is_ok_and(|chunk| chunk == vec![7; ROWS * 16]));

    // One element is enough to need the chunk.
    let step = |start| SelectionStep {
        start,
        count: 1,
        stride: 1,
    };
    let last = Selection {
        steps: vec![step(ROWS as u64 - 1), step(15)],
    };
    let mut store = store;
    let write = write_array_selection(&mut store, "a", &last, &meta, &[9]);
    assert!(matches!(write, Err(ChunkError::StoreError(_))), "{write:?}");
    write_array_selection_with_budget(&mut store, "a", &last, &meta, &[9], &room).expect("write");
    let read = read_array(&store, "a", &last, &meta);
    assert!(matches!(read, Err(ChunkError::StoreError(_))), "{read:?}");
    let read = read_array_with_budget(&store, "a", &last, &meta, &room);
    assert_eq!(read.expect("element"), [9]);
}

/// No codec has a limit of its own here, so it is the length of the result.
#[test]
fn a_chunk_that_does_not_expand_has_a_limit_too() {
    for chain in [vec![], vec![codec("bytes", &[("endian", "little")])]] {
        let pipeline = CodecPipeline::new(chain);
        let decode = |limit| pipeline.decompress_within(&[1; 10], limit, default_registry());
        assert_eq!(decode(10).expect("as long as the limit"), [1; 10]);
        let error = decode(9).expect_err("longer than the limit");
        assert!(
            matches!(error, consus_core::Error::ResourceLimit { .. }),
            "{error}"
        );
    }
}

/// Neither a chunk that no codec changes is copied, nor are all chunks of an array
/// in memory at once.
#[test]
fn a_read_takes_little_more_than_what_it_returns() {
    const MIB: usize = 1 << 20;
    let native = if cfg!(target_endian = "little") {
        "little"
    } else {
        "big"
    };
    let mut meta = array(vec![codec("bytes", &[("endian", native)])]);
    (meta.shape, meta.chunks, meta.dtype) = (vec![5 * MIB], vec![MIB / 8], "<f8".into());
    let data = vec![1; 40 * MIB];
    let mut store = InMemoryStore::new();
    write_array(&mut store, "a", &meta, &data).expect("write");

    let (chunk, peak) = peak_of(|| read_chunk(&store, "a", &[3], &meta));
    assert_eq!(chunk.expect("chunk").len(), MIB);
    assert!(peak <= MIB + STATE, "a chunk took {peak}");

    let every = Selection::from_steps(vec![SelectionStep {
        start: 0,
        count: 5 * MIB as u64,
        stride: 1,
    }]);
    for selection in [Selection::full(1), every] {
        let (read, peak) = peak_of(|| read_array(&store, "a", &selection, &meta));
        assert_eq!(read.expect("array"), data);
        assert!(peak <= (40 + 16) * MIB + STATE, "the array took {peak}");

        // One chunk is filled, and the store makes its own copy of it.
        let write = || write_array_selection(&mut store, "a", &selection, &meta, &data);
        let (written, peak) = peak_of(write);
        written.expect("write");
        assert!(peak <= 2 * MIB + STATE, "a write took {peak}");
    }
}
