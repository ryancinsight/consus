//! Arrays with the Blosc codec, the default of `Group.create_array` of `zarr-python` for
//! Zarr v2.

#![cfg(feature = "std")]

use consus_compression::Codec as _;
use consus_compression::codec::blosc::BloscCodec;
use consus_zarr::chunk::{ChunkError, Selection, read_array, write_array};
use consus_zarr::metadata::{ArrayMetadata, ArrayMetadataV2, Codec};
use consus_zarr::store::{InMemoryStore, Store};

/// `(np.arange(60) % 7).astype("<i4").reshape(6, 10)`, which `zarr-python` 3.5.0 wrote
/// with `chunks=(4, 10), zarr_format=2, compressors=numcodecs.Blosc()`.
const DOCUMENT: &str = r#"{"shape": [6, 10], "chunks": [4, 10], "dtype": "<i4", "fill_value": 0,
    "order": "C", "filters": null, "dimension_separator": ".", "compressor": {"id": "blosc",
    "cname": "lz4", "clevel": 5, "shuffle": 1, "blocksize": 0}, "zarr_format": 2}"#;
const CHUNKS: [(&str, &str); 2] = [
    (
        "0.0",
        "02013104a0000000a00000002e00000014000000160000007f0001020304050607000e1f0001\
     005f500000000000",
    ),
    (
        "1.0",
        "02013104a0000000a00000002d0000001400000015000000790506000102030407001f000100\
     73500000000000",
    ),
];

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|at| u8::from_str_radix(&text[at..at + 2], 16).unwrap())
        .collect()
}

fn values() -> Vec<u8> {
    (0..60_i32).flat_map(|i| (i % 7).to_ne_bytes()).collect()
}

fn array() -> ArrayMetadata {
    ArrayMetadataV2::parse(DOCUMENT).unwrap().to_canonical()
}

#[test]
fn an_array_of_zarr_python_is_read() {
    let mut store = InMemoryStore::new();
    for (key, chunk) in CHUNKS {
        store.set(key, &unhex(chunk)).unwrap();
    }
    let read = read_array(&store, "", &Selection::full(2), &array()).unwrap();
    assert_eq!(read, values());
}

#[test]
fn the_settings_of_the_document_are_kept() {
    let codec = &array().codecs[0];
    for (name, value) in [
        ("cname", "lz4"),
        ("clevel", "5"),
        ("shuffle", "1"),
        ("typesize", "4"),
    ] {
        assert_eq!(codec.config_value(name), Some(value), "{name}");
    }
    // Also after the document is written again.
    let again = ArrayMetadataV2::parse(DOCUMENT).unwrap().to_json().unwrap();
    let again = ArrayMetadataV2::parse(&again).unwrap().to_canonical();
    assert_eq!(&again.codecs[0], codec);
}

/// An array of one chunk with 1,000 numbers, and this codec.
fn with_codec(settings: &[(&str, &str)]) -> ArrayMetadata {
    let configuration = settings.iter().map(|(k, v)| (k.to_string(), v.to_string()));
    ArrayMetadata {
        shape: vec![1000],
        chunks: vec![1000],
        codecs: vec![Codec {
            name: "blosc".into(),
            configuration: configuration.collect(),
        }],
        ..array()
    }
}

/// The chunk of an array with these settings, after it was read again.
fn written(settings: &[(&str, &str)]) -> Result<Vec<u8>, ChunkError> {
    let meta = with_codec(settings);
    let data: Vec<u8> = (0..1000_i32)
        .flat_map(|i| (i % 100).to_ne_bytes())
        .collect();
    let mut store = InMemoryStore::new();
    write_array(&mut store, "", &meta, &data)?;
    assert_eq!(read_array(&store, "", &Selection::full(1), &meta)?, data);
    let chunk = store.get("0").unwrap();
    assert_eq!(BloscCodec::DEFAULT.decompress(&chunk, 4000).unwrap(), data);
    Ok(chunk)
}

/// The flags are the shuffle, 1 for bytes and 4 for bits, 16 if blocks are not split,
/// and 32 times the format of the inner compressor.
#[test]
fn chunks_have_the_settings() {
    for (settings, flags, typesize) in [
        (&[][..], 0x21, 4),
        (&[("cname", "lz4hc"), ("shuffle", "0")], 0x20, 4),
        (&[("cname", "zlib"), ("shuffle", "bitshuffle")], 0x64, 4),
        (&[("cname", "zstd"), ("shuffle", "shuffle")], 0x91, 4),
        (&[("cname", "zstd"), ("shuffle", "-1")], 0x91, 4),
        (&[("shuffle", "-1"), ("typesize", "1")], 0x24, 1),
        (&[("shuffle", "2"), ("typesize", "8")], 0x24, 8),
        (&[("shuffle", "2"), ("typesize", "300")], 0x24, 1),
        (&[("clevel", "0")], 0x23, 4),
    ] {
        let chunk = written(settings).unwrap();
        assert_eq!(chunk[2..4], [flags, typesize], "{settings:?}");
    }
    let chunk = written(&[("blocksize", "400")]).unwrap();
    assert_eq!(chunk[8..12], 400_u32.to_le_bytes());
}

#[test]
fn settings_that_cannot_be_written_are_errors() {
    for settings in [
        ("cname", "blosclz"),
        ("cname", "snappy"),
        ("cname", "lzma"),
        ("clevel", "10"),
        ("clevel", "high"),
        ("shuffle", "3"),
        ("typesize", "-4"),
    ] {
        assert!(written(&[settings]).is_err(), "{settings:?}");
    }
}
