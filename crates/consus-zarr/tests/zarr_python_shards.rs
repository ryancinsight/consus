//! Arrays that `zarr-python` wrote with its default codecs, shards that declare how
//! their index is stored, and the errors for what is not supported.

use std::path::PathBuf;

use consus_zarr::chunk::{
    ChunkError, Selection, SelectionStep, read_array, write_array, write_array_selection,
};
use consus_zarr::metadata::{ArrayMetadata, ZarrJson};
use consus_zarr::shard::extract_sharding_config;
use consus_zarr::store::{FsStore, InMemoryStore, Store};
use serde_json::{Value, json};

fn parse(json: &str) -> ArrayMetadata {
    ZarrJson::parse(json)
        .expect("the metadata parses")
        .to_array_canonical()
        .expect("the metadata is that of an array")
}

/// The bytes of a JSON array of numbers or booleans, in the byte order of the host.
fn bytes_of(values: &Value, dtype: &str) -> Vec<u8> {
    let values = values.as_array().expect("a list of values").iter();
    match dtype {
        "float64" => values
            .flat_map(|value| value.as_f64().unwrap_or(f64::NAN).to_ne_bytes())
            .collect(),
        "int16" => values
            .flat_map(|value| (value.as_i64().unwrap() as i16).to_ne_bytes())
            .collect(),
        "int8" => values.map(|value| value.as_i64().unwrap() as u8).collect(),
        "bool" => values
            .map(|value| u8::from(value.as_bool().unwrap()))
            .collect(),
        other => panic!("no bytes for {other}"),
    }
}

#[test]
fn default_arrays_of_zarr_python_are_read() {
    let root =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/zarr_python_fixtures/generated");
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
    let mut fixtures = 0;
    for fixture in manifest["fixtures"].as_array().unwrap() {
        if fixture.get("inner_chunks").is_none() {
            continue;
        }
        fixtures += 1;
        let name = fixture["name"].as_str().unwrap();
        let dtype = fixture["dtype"].as_str().unwrap();
        let expected = bytes_of(&fixture["expected"]["full"], dtype);

        let store = FsStore::open(root.join(name)).unwrap();
        let meta = parse(std::str::from_utf8(&store.get("zarr.json").unwrap()).unwrap());

        let all = Selection::full(2);
        assert_eq!(
            read_array(&store, "", &all, &meta).unwrap(),
            expected,
            "{name}"
        );

        let steps = Selection::from_steps(vec![
            SelectionStep {
                start: 1,
                count: (meta.shape[0] / 2) as u64,
                stride: 2,
            },
            SelectionStep {
                start: 0,
                count: meta.shape[1].div_ceil(3) as u64,
                stride: 3,
            },
        ]);
        let strided = bytes_of(&fixture["expected"]["selection_strided"], dtype);
        assert_eq!(
            read_array(&store, "", &steps, &meta).unwrap(),
            strided,
            "{name}"
        );

        let mut written = InMemoryStore::new();
        write_array(&mut written, "", &meta, &expected).unwrap();
        assert_eq!(
            read_array(&written, "", &all, &meta).unwrap(),
            expected,
            "{name}"
        );
    }
    assert_eq!(fixtures, 5);
}

/// Metadata of 5 bytes in two shards of two inner chunks of two bytes.
fn sharded(codecs: Value) -> ArrayMetadata {
    parse(
        &json!({
            "zarr_format": 3, "node_type": "array", "shape": [5], "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": codecs, "fill_value": 0,
        })
        .to_string(),
    )
}

fn sharding(more: Value) -> Value {
    let mut configuration = json!({"chunk_shape": [2], "codecs": [{"name": "bytes"}]});
    let object = configuration.as_object_mut().unwrap();
    object.extend(more.as_object().unwrap().clone());
    json!([{"name": "sharding_indexed", "configuration": configuration}])
}

const DATA: [u8; 5] = [1, 2, 3, 4, 5];

fn entries(words: [u64; 4], bytes: fn(u64) -> [u8; 8]) -> Vec<u8> {
    words.into_iter().flat_map(bytes).collect()
}

/// `crc32c` of 32 zero bytes is `aa 36 91 8a`, in RFC 3720, B.4. This is the same
/// function over what the test has, bit by bit.
fn checksum(data: &[u8]) -> [u8; 4] {
    let crc = data.iter().fold(!0u32, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0x82F6_3B78 & (crc & 1).wrapping_neg())
        })
    });
    (!crc).to_le_bytes()
}

#[test]
fn the_index_is_stored_as_the_array_declares() {
    assert_eq!(checksum(&[0; 32]), [0xaa, 0x36, 0x91, 0x8a]);
    let checked = |mut index: Vec<u8>, times: usize| {
        for _ in 0..times {
            index.extend(checksum(&index));
        }
        index
    };
    let little = json!({"name": "bytes", "configuration": {"endian": "little"}});
    let big = json!({"name": "bytes", "configuration": {"endian": "big"}});
    let native = json!({"name": "bytes", "configuration": {"endian": "native"}});
    let crc = json!({"name": "crc32c"});
    let unconfigured = json!({"name": "crc32c", "configuration": null});
    let missing = u64::MAX;
    let ne = u64::to_ne_bytes as fn(u64) -> _;
    let (le, be) = (
        u64::to_le_bytes as fn(u64) -> _,
        u64::to_be_bytes as fn(u64) -> _,
    );

    let cases = [
        (json!({}), false, le, 0),
        (json!({"index_codecs": []}), false, le, 0),
        (json!({"index_codecs": [little]}), false, le, 0),
        (
            json!({"index_codecs": [little, crc], "index_location": "end"}),
            false,
            le,
            1,
        ),
        (json!({"index_codecs": [little, "crc32c"]}), false, le, 1),
        (
            json!({"index_codecs": [little, unconfigured]}),
            false,
            le,
            1,
        ),
        (json!({"index_codecs": [native]}), false, ne, 0),
        (json!({"index_codecs": [big, crc]}), false, be, 1),
        (
            json!({"index_codecs": [big], "index_location": "start"}),
            true,
            be,
            0,
        ),
        (
            json!({"index_codecs": [little, crc, crc], "index_location": "start"}),
            true,
            le,
            2,
        ),
    ];
    for (more, at_start, bytes, checksums) in cases {
        let meta = sharded(sharding(more.clone()));
        let mut store = InMemoryStore::new();
        write_array(&mut store, "", &meta, &DATA).unwrap();
        let first = if at_start {
            32 + 4 * checksums as u64
        } else {
            0
        };
        for (key, chunks, words) in [
            ("c/0", &[1, 2, 3, 4][..], [first, 2, first + 2, 2]),
            ("c/1", &[5, 0][..], [first, 2, missing, missing]),
        ] {
            let index = checked(entries(words, bytes), checksums);
            let shard = if at_start {
                [&index, chunks].concat()
            } else {
                [chunks, &index].concat()
            };
            assert_eq!(store.get(key).unwrap(), shard, "{more} {key}");
        }
        let read = read_array(&store, "", &Selection::full(1), &meta).unwrap();
        assert_eq!(read, DATA, "{more}");
    }
}

#[test]
fn a_damaged_index_is_an_error() {
    for location in ["start", "end"] {
        let meta = sharded(sharding(json!({
            "index_codecs": [
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "crc32c"},
            ],
            "index_location": location,
        })));
        let mut store = InMemoryStore::new();
        write_array(&mut store, "", &meta, &DATA).unwrap();
        let shard = store.get("c/0").unwrap();
        let index = if location == "start" { 0..36 } else { 4..40 };
        for byte in 0..shard.len() {
            let mut damaged = shard.clone();
            damaged[byte] ^= 1;
            store.set("c/0", &damaged).unwrap();
            let read = read_array(&store, "", &Selection::full(1), &meta);
            if index.contains(&byte) {
                assert!(matches!(read, Err(ChunkError::DecompressFailed)), "{byte}");
            } else {
                // The checksum is that of the index alone.
                assert_ne!(read.unwrap(), DATA, "{byte}");
            }
        }
        for size in [0, 1, 35] {
            store.set("c/0", &shard[..size]).unwrap();
            let read = read_array(&store, "", &Selection::full(1), &meta);
            assert!(matches!(read, Err(ChunkError::DecompressFailed)), "{size}");
        }
    }
}

/// An inner chunk is among the data, not in the index or partly in it.
#[test]
fn an_entry_that_points_at_the_index_is_an_error() {
    for (location, words) in [
        ("end", [0, 2, 3, 2]),
        ("end", [0, 2, 4, 2]),
        ("end", [0, 2, u64::MAX, 2]),
        ("end", [0, 2, 2, u64::MAX]),
        ("start", [32, 2, 31, 2]),
        ("start", [32, 2, 35, 2]),
    ] {
        let meta = sharded(sharding(json!({"index_location": location})));
        let index = entries(words, u64::to_le_bytes);
        let shard = if location == "end" {
            [&[1, 2, 3, 4], &index[..]].concat()
        } else {
            [&index[..], &[1, 2, 3, 4]].concat()
        };
        let mut store = InMemoryStore::new();
        store.set("c/0", &shard).unwrap();
        let read = read_array(&store, "", &Selection::full(1), &meta);
        assert!(
            matches!(read, Err(ChunkError::DecompressFailed)),
            "{location} {words:?}"
        );
        // The other inner chunk is as good as it was.
        let first = Selection::from_steps(vec![SelectionStep {
            start: 0,
            count: 2,
            stride: 1,
        }]);
        assert_eq!(read_array(&store, "", &first, &meta).unwrap(), [1, 2]);
    }
}

#[test]
fn an_index_that_is_not_supported_is_an_error() {
    let bytes = json!({"name": "bytes", "configuration": {"endian": "little"}});
    let beside = |before: bool| {
        let mut chain = sharding(json!({}));
        let list = chain.as_array_mut().unwrap();
        list.insert(if before { 0 } else { 1 }, json!({"name": "crc32c"}));
        chain
    };
    for (codecs, words) in [
        (beside(true), "beside it"),
        (beside(false), "beside it"),
        (sharding(json!({"index_location": "middle"})), "\"middle\""),
        (
            sharding(json!({"index_codecs": [{"name": "crc32c"}]})),
            "\"crc32c\"",
        ),
        (
            sharding(json!({"index_codecs": [bytes, bytes]})),
            "\"bytes\"",
        ),
        (
            sharding(json!({"index_codecs": [bytes, {"name": "gzip"}]})),
            "\"gzip\"",
        ),
        (
            sharding(json!({"index_codecs": [{"name": "bytes"}]})),
            "endian None",
        ),
        (
            sharding(json!({"index_codecs": [
                {"name": "bytes", "configuration": {"endian": "middle"}},
            ]})),
            "\"middle\"",
        ),
    ] {
        let meta = sharded(codecs);
        let mut store = InMemoryStore::new();
        for result in [
            read_array(&store, "", &Selection::full(1), &meta).map(drop),
            write_array(&mut store, "", &meta, &DATA),
        ] {
            let Err(ChunkError::InvalidCodecConfiguration(message)) = result else {
                panic!("{words}: {result:?}");
            };
            assert!(message.contains(words), "{message}");
        }
        assert!(store.list("").unwrap().is_empty());
    }
}

/// A buffer has at most `isize::MAX` bytes, which 2 to the 59 entries are more than.
#[test]
fn an_index_larger_than_a_buffer_is_an_error() {
    let mut meta = sharded(sharding(json!({"chunk_shape": [1]})));
    meta.chunks = vec![1 << 59];
    let read = read_array(&InMemoryStore::new(), "", &Selection::full(1), &meta);
    assert!(
        matches!(read, Err(ChunkError::ChunkSizeOverflow)),
        "{read:?}"
    );
}

/// Codecs that cannot be told are not left out of a chain, which would be another one.
#[test]
fn a_malformed_list_of_codecs_is_no_sharding() {
    for key in ["codecs", "index_codecs"] {
        for list in [
            json!(7),
            json!([7]),
            json!([{"name": "bytes"}, {"configuration": {}}]),
            json!([{"name": "bytes", "configuration": 7}]),
        ] {
            let meta = sharded(sharding(json!({ key: list })));
            assert_eq!(extract_sharding_config(&meta.codecs), None, "{key} {list}");
            let mut store = InMemoryStore::new();
            assert!(write_array(&mut store, "", &meta, &DATA).is_err());
            assert!(store.list("").unwrap().is_empty());
            store.set("c/0", &[0; 40]).unwrap();
            let read = read_array(&store, "", &Selection::full(1), &meta);
            assert!(read.is_err(), "{key} {list}");
        }
    }
}

#[test]
fn an_encoding_without_a_separator_has_its_own() {
    for (encoding, key) in [
        (json!("default"), "a/c/1"),
        (json!("v2"), "a/1"),
        (json!({"name": "default"}), "a/c/1"),
        (json!({"name": "default", "configuration": {}}), "a/c/1"),
        (
            json!({"name": "default", "configuration": {"separator": "."}}),
            "a/c.1",
        ),
        (json!({"name": "v2", "configuration": {}}), "a/1"),
    ] {
        let document = json!({
            "node_type": "array",
            "zarr_format": 3,
            "shape": [4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": encoding,
            "codecs": [{"name": "bytes"}],
            "fill_value": 0,
        });
        let meta = parse(&document.to_string());
        let separator = meta.chunk_key_encoding.separator;
        let mut store = InMemoryStore::new();
        write_array(&mut store, "a", &meta, &[1, 2, 3, 4]).unwrap();
        assert_eq!(store.get(key).unwrap(), [3, 4], "{encoding}");
        assert_eq!(
            separator,
            if meta.chunk_key_encoding.name == "v2" || key == "a/c.1" {
                '.'
            } else {
                '/'
            }
        );
    }
}

#[test]
fn an_unknown_encoding_or_separator_is_an_error() {
    let document = |encoding: Value| {
        json!({
            "node_type": "array",
            "zarr_format": 3,
            "shape": [4],
            "data_type": "uint8",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
            "chunk_key_encoding": encoding,
            "codecs": [{"name": "bytes"}],
            "fill_value": 0,
        })
        .to_string()
    };
    assert!(ZarrJson::parse(&document(json!("default"))).is_ok());
    for encoding in [
        json!("foo"),
        json!({"name": "V2"}),
        json!({"name": "default", "configuration": {"separator": "-"}}),
        json!({"name": "v2", "configuration": {"separator": "//"}}),
    ] {
        let parsed = ZarrJson::parse(&document(encoding.clone()));
        assert!(parsed.is_err(), "{encoding}");
    }
}

/// A selection of one element decodes the inner chunk that has it, and copies the others.
#[test]
fn a_write_copies_the_inner_chunks_that_it_does_not_touch() {
    let meta = sharded(sharding(json!({
        "codecs": [{"name": "bytes"}, {"name": "gzip", "configuration": {"level": 1}}],
        "index_codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32c"},
        ],
    })));
    let one = |start| {
        Selection::from_steps(vec![SelectionStep {
            start,
            count: 1,
            stride: 1,
        }])
    };
    let all = Selection::full(1);
    let mut store = InMemoryStore::new();
    write_array(&mut store, "a", &meta, &[1, 2, 3, 4, 5]).unwrap();

    // The second inner chunk is no gzip stream any more, which the copy does not notice.
    let mut shard = store.get("a/c/0").unwrap();
    let index = shard.len() - 36;
    let word = |at: usize| u64::from_le_bytes(shard[index + at..][..8].try_into().unwrap());
    let second = word(16) as usize..(word(16) + word(24)) as usize;
    let bytes = shard[second.clone()].to_vec();
    shard[second].fill(0xAB);
    store.set("a/c/0", &shard).unwrap();
    write_array_selection(&mut store, "a", &one(1), &meta, &[9]).unwrap();
    let changed = store.get("a/c/0").unwrap();
    assert!(
        changed
            .windows(bytes.len())
            .any(|part| part == vec![0xAB; bytes.len()])
    );
    let first = Selection::from_steps(vec![SelectionStep {
        start: 0,
        count: 2,
        stride: 1,
    }]);
    assert_eq!(read_array(&store, "a", &first, &meta).unwrap(), [1, 9]);
    assert_eq!(
        write_array_selection(&mut store, "a", &one(2), &meta, &[9]),
        Err(ChunkError::DecompressFailed)
    );
    assert_eq!(store.get("a/c/0").unwrap(), changed);

    // A selection with every element of the shard replaces it, whatever it is.
    store.set("a/c/0", b"no shard").unwrap();
    assert_eq!(
        write_array_selection(&mut store, "a", &one(0), &meta, &[7]),
        Err(ChunkError::DecompressFailed)
    );
    let four = Selection::from_steps(vec![SelectionStep {
        start: 0,
        count: 4,
        stride: 1,
    }]);
    write_array_selection(&mut store, "a", &four, &meta, &[6, 7, 8, 9]).unwrap();
    assert_eq!(
        read_array(&store, "a", &all, &meta).unwrap(),
        [6, 7, 8, 9, 5]
    );
}

/// Each entry is copied, so a small shard with many entries for the same bytes would
/// become a large one.
#[test]
fn a_write_refuses_entries_that_overlap() {
    let meta = sharded(sharding(json!({
        "index_codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
    })));
    let shard = [vec![1, 2, 3], entries([0, 2, 1, 2], u64::to_le_bytes)].concat();
    let mut store = InMemoryStore::new();
    store.set("a/c/0", &shard).unwrap();
    let one = Selection::from_steps(vec![SelectionStep {
        start: 0,
        count: 1,
        stride: 1,
    }]);
    let written = write_array_selection(&mut store, "a", &one, &meta, &[9]);
    assert_eq!(written, Err(ChunkError::DecompressFailed));
    assert_eq!(store.get("a/c/0").unwrap(), shard);
}
