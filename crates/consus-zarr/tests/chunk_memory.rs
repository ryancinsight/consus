//! Memory that a chunk takes to decode, against the size that its array gives it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use consus_zarr::chunk::{ChunkError, Selection, read_array, read_chunk};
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

/// Chains of codecs that expand. The last three have more than one stage.
fn chains() -> Vec<Vec<Codec>> {
    let bytes = || codec("bytes", &[("endian", "little")]);
    let level = |name| codec(name, &[("level", "3")]);
    vec![
        vec![level("gzip")],
        vec![level("zlib")],
        vec![level("zstd")],
        vec![level("lz4")],
        vec![bytes(), level("gzip"), codec("crc32", &[])],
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

/// Elements of a variable length have no size to check a chunk against.
#[test]
fn a_chunk_of_elements_without_a_fixed_size_decodes_to_any_length() {
    let chain = vec![codec("gzip", &[("level", "3")])];
    let mut meta = array(chain.clone());
    meta.dtype = "string".into();
    let text = vec![b'a'; 10 * CHUNK_BYTES];
    let store = store_with(&encode(&chain, &text));
    assert_eq!(
        read_chunk(&store, "a", &[0, 0], &meta).expect("chunk"),
        text
    );
}

/// The metadata is as untrusted as the chunks: a chunk shape above the budget does
/// not raise the limit.
#[test]
fn a_chunk_shape_over_the_budget_is_refused_before_a_chunk_is_expanded() {
    let chain = vec![codec("gzip", &[("level", "3")])];
    let bomb = encode(&chain, &vec![0; 32 << 20]);
    let huge = usize::MAX / 2;

    let mut plain = array(chain);
    plain.shape = vec![1, 1];
    plain.chunks = vec![huge, huge];

    let inner_shape = format!("[{huge},{huge}]");
    let inner = r#"[{"name":"gzip","configuration":{"level":3}}]"#;
    let sharding = [("chunk_shape", inner_shape.as_str()), ("codecs", inner)];
    let mut sharded = array(vec![codec("sharding_indexed", &sharding)]);
    sharded.shape = vec![1, 1];

    let shard = write_shard(&[(0, bomb.clone())].into(), 1);
    for (meta, chunk) in [(plain, bomb), (sharded, shard)] {
        let store = store_with(&chunk);
        let (read, peak) = peak_of(|| read_array(&store, "a", &Selection::full(2), &meta));
        assert!(matches!(read, Err(ChunkError::StoreError(_))), "{read:?}");
        assert!(peak <= STATE, "took {peak}");
    }
}
