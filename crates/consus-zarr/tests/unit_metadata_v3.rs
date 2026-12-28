//! Zarr v3 metadata parsing and validation tests.
//!
//! ## Specification Reference
//!
//! Tests validate compliance with Zarr v3 specification:
//! <https://zarr-specs.readthedocs.io/en/latest/v3/core/v3.0.html>
//!
//! ## Coverage
//!
//! - zarr.json parsing for arrays
//! - zarr.json parsing for groups
//! - Zarr v3 codec configuration
//! - Chunk key encoding
//! - Dimension names
//! - Fill value handling
//! - What write_zarr_json makes of the metadata of v2 arrays and of shards

use consus_zarr::chunk::{Selection, read_array, write_array};
use consus_zarr::metadata::{ArrayMetadata, ArrayMetadataV2, FillValue, ZarrJson};
use consus_zarr::store::{InMemoryStore, Store};
use consus_zarr::write_zarr_json;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

// ---------------------------------------------------------------------------
// zarr.json array parsing tests
// ---------------------------------------------------------------------------

/// Test minimal zarr.json array parsing.
///
/// ## Spec Compliance
///
/// Zarr v3 requires: zarr_format, node_type, shape, data_type, chunk_grid,
/// chunk_key_encoding, codecs, fill_value.
#[test]
fn parse_minimal_zarr_json_array() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "data_type": "float64",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [10, 10]}
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"}
        },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array {
            zarr_format, shape, ..
        } => {
            assert_eq!(*zarr_format, 3);
            assert_eq!(shape, &[100, 100]);
        }
        ZarrJson::Group { .. } => panic!("expected array, got group"),
    }
}

/// Test zarr.json array with gzip codec.
#[test]
fn parse_zarr_json_array_with_gzip() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1000, 1000],
        "data_type": "float32",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [100, 100]}
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"}
        },
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 5}}
        ],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs.len(), 2);
            assert_eq!(codecs[0].name, "bytes");
            assert_eq!(codecs[1].name, "gzip");
        }
        ZarrJson::Group { .. } => panic!("expected array, got group"),
    }
}

/// Test zarr.json array with blosc codec.
#[test]
fn parse_zarr_json_array_with_blosc() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [512, 512, 512],
        "data_type": "float64",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [64, 64, 64]}
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"}
        },
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 5, "shuffle": "shuffle"}}
        ],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs.len(), 2);
            assert_eq!(codecs[1].name, "blosc");
        }
        ZarrJson::Group { .. } => panic!("expected array, got group"),
    }
}

/// Test zarr.json array with zstd codec.
#[test]
fn parse_zarr_json_array_with_zstd() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "data_type": "int32",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [10, 10]}
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"}
        },
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "zstd", "configuration": {"level": 3}}
        ],
        "fill_value": -999
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs[1].name, "zstd");
        }
        ZarrJson::Group { .. } => panic!("expected array, got group"),
    }
}

/// Test zarr.json array with lz4 codec.
#[test]
fn parse_zarr_json_array_with_lz4() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "data_type": "uint16",
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": [10, 10]}
        },
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"}
        },
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "lz4", "configuration": {"level": 1}}
        ],
        "fill_value": 0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs[1].name, "lz4");
        }
        ZarrJson::Group { .. } => panic!("expected array, got group"),
    }
}

// ---------------------------------------------------------------------------
// Data type tests
// ---------------------------------------------------------------------------

/// Test float64 data type.
#[test]
fn data_type_float64() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { data_type, .. } => {
            assert_eq!(data_type, "float64");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test int32 data type.
#[test]
fn data_type_int32() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { data_type, .. } => {
            assert_eq!(data_type, "int32");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test uint16 data type.
#[test]
fn data_type_uint16() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "uint16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { data_type, .. } => {
            assert_eq!(data_type, "uint16");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test bool data type.
#[test]
fn data_type_bool() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "bool",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": false
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { data_type, .. } => {
            assert_eq!(data_type, "bool");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test complex64 data type.
#[test]
fn data_type_complex64() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "complex64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "0j"
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { data_type, .. } => {
            assert_eq!(data_type, "complex64");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

// ---------------------------------------------------------------------------
// Fill value tests
// ---------------------------------------------------------------------------

/// Test integer fill value.
#[test]
fn fill_value_integer() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "int32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": -999
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { fill_value, .. } => {
            let _fv = fill_value.to_fill_value();
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test NaN fill value.
#[test]
fn fill_value_nan() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "NaN"
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { fill_value, .. } => {
            let _fv = fill_value.to_fill_value();
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test positive infinity fill value.
#[test]
fn fill_value_infinity() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "Infinity"
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { fill_value, .. } => {
            let _fv = fill_value.to_fill_value();
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test negative infinity fill value.
#[test]
fn fill_value_neg_infinity() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": "-Infinity"
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { fill_value, .. } => {
            let _fv = fill_value.to_fill_value();
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test null fill value.
#[test]
fn fill_value_null() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": null
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { fill_value, .. } => {
            let _fv = fill_value.to_fill_value();
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

// ---------------------------------------------------------------------------
// zarr.json group parsing tests
// ---------------------------------------------------------------------------

/// Test minimal zarr.json group parsing.
#[test]
fn parse_minimal_zarr_json_group() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "group"
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Group { zarr_format, .. } => {
            assert_eq!(*zarr_format, 3);
        }
        ZarrJson::Array { .. } => panic!("expected group, got array"),
    }
}

/// Test zarr.json group with attributes.
#[test]
fn parse_zarr_json_group_with_attributes() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {
            "name": "experiment_001",
            "version": 1
        }
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Group { attributes, .. } => {
            let attrs = attributes.as_ref().expect("attributes must be present");
            assert!(attrs.contains_key("name"));
            assert!(attrs.contains_key("version"));
        }
        ZarrJson::Array { .. } => panic!("expected group, got array"),
    }
}

/// Test zarr.json group with codecs.
#[test]
fn parse_zarr_json_group_with_codecs() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "group",
        "codecs": []
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Group { codecs, .. } => {
            assert!(codecs.is_empty() || codecs.iter().all(|c| c.name == "bytes"));
        }
        ZarrJson::Array { .. } => panic!("expected group, got array"),
    }
}

// ---------------------------------------------------------------------------
// Chunk key encoding tests
// ---------------------------------------------------------------------------

/// Test default chunk key encoding (slash separator).
#[test]
fn chunk_key_encoding_default() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10, 10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5, 5]}},
        "chunk_key_encoding": {
            "name": "default",
            "configuration": {"separator": "/"}
        },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array {
            chunk_key_encoding, ..
        } => {
            assert_eq!(chunk_key_encoding.name, "default");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test v2-compatible chunk key encoding (dot separator).
#[test]
fn chunk_key_encoding_v2() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10, 10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5, 5]}},
        "chunk_key_encoding": {
            "name": "v2",
            "configuration": {"separator": "."}
        },
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array {
            chunk_key_encoding, ..
        } => {
            assert_eq!(chunk_key_encoding.name, "v2");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

// ---------------------------------------------------------------------------
// Dimension names tests
// ---------------------------------------------------------------------------

/// Test array with dimension names.
#[test]
fn dimension_names() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 50, 25],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10, 10, 10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0,
        "dimension_names": ["time", "latitude", "longitude"]
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array {
            dimension_names, ..
        } => {
            let names = dimension_names
                .as_ref()
                .expect("declared dimension_names must parse into Some");
            assert_eq!(names.len(), 3);
            assert_eq!(names[0], "time");
            assert_eq!(names[1], "latitude");
            assert_eq!(names[2], "longitude");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test array without dimension names.
#[test]
fn no_dimension_names() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10, 10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5, 5]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array {
            dimension_names, ..
        } => {
            assert!(dimension_names.is_none());
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

// ---------------------------------------------------------------------------
// Codec configuration tests
// ---------------------------------------------------------------------------

/// Test bytes codec with little endian.
#[test]
fn bytes_codec_little_endian() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs.len(), 1);
            assert_eq!(codecs[0].name, "bytes");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test bytes codec with big endian.
#[test]
fn bytes_codec_big_endian() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "big"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs[0].name, "bytes");
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test crc32 checksum codec.
#[test]
fn crc32_codec() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "crc32", "configuration": {}}
        ],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs.len(), 2);
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test multiple codecs in chain.
#[test]
fn multiple_codecs() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10, 10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 5, "shuffle": "shuffle"}},
            {"name": "crc32", "configuration": {}}
        ],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { codecs, .. } => {
            assert_eq!(codecs.len(), 3);
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

// ---------------------------------------------------------------------------
// Serialization tests
// ---------------------------------------------------------------------------

/// Test zarr.json array serialization roundtrip.
#[test]
fn zarr_json_array_roundtrip() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10, 10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    let serialized = meta.to_json().expect("serialize must succeed");
    let reparsed = ZarrJson::parse(&serialized).expect("reparse must succeed");

    match (&meta, &reparsed) {
        (
            ZarrJson::Array {
                shape: s1,
                data_type: dt1,
                ..
            },
            ZarrJson::Array {
                shape: s2,
                data_type: dt2,
                ..
            },
        ) => {
            assert_eq!(s1, s2);
            assert_eq!(dt1, dt2);
        }
        _ => panic!("type mismatch"),
    }
}

/// Test zarr.json group serialization roundtrip.
#[test]
fn zarr_json_group_roundtrip() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"name": "test"}
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    let serialized = meta.to_json().expect("serialize must succeed");
    let reparsed = ZarrJson::parse(&serialized).expect("reparse must succeed");

    match (&meta, &reparsed) {
        (
            ZarrJson::Group {
                zarr_format: zf1, ..
            },
            ZarrJson::Group {
                zarr_format: zf2, ..
            },
        ) => {
            assert_eq!(zf1, zf2);
        }
        _ => panic!("type mismatch"),
    }
}

// ---------------------------------------------------------------------------
// Canonical conversion tests
// ---------------------------------------------------------------------------

/// Test ZarrJson array to canonical conversion.
#[test]
fn zarr_json_array_to_canonical() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [100, 100],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [10, 10]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    let canonical = meta
        .to_array_canonical()
        .expect("canonical conversion must succeed");
    assert_eq!(canonical.shape, &[100, 100]);
}

/// Test ZarrJson group to canonical conversion.
#[test]
fn zarr_json_group_to_canonical() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"name": "test"}
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    let canonical = meta
        .to_group_canonical()
        .expect("canonical conversion must succeed");
    assert!(canonical.attributes.iter().any(|(k, _)| k == "name"));
}

// ---------------------------------------------------------------------------
// Edge cases
// ---------------------------------------------------------------------------

/// Test single-element array.
#[test]
fn single_element_array() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [1],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { shape, .. } => {
            assert_eq!(shape, &[1]);
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test large multi-dimensional array.
#[test]
fn large_multidimensional_array() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10000, 10000, 1000],
        "data_type": "float32",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [100, 100, 100]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { shape, .. } => {
            assert_eq!(shape, &[10000, 10000, 1000]);
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test 5D array.
#[test]
fn five_dimensional_array() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10, 20, 30, 40, 50],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5, 10, 15, 20, 25]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { shape, .. } => {
            assert_eq!(shape.len(), 5);
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

/// Test array with attributes.
#[test]
fn array_with_attributes() {
    let json = r#"{
        "zarr_format": 3,
        "node_type": "array",
        "shape": [10, 10],
        "data_type": "float64",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [5, 5]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "fill_value": 0.0,
        "attributes": {
            "units": "meters",
            "long_name": "Temperature"
        }
    }"#;

    let meta = ZarrJson::parse(json).expect("parse must succeed");
    match &meta {
        ZarrJson::Array { .. } => {
            // V3 array metadata may not have attributes field in our current representation
        }
        ZarrJson::Group { .. } => panic!("expected array"),
    }
}

// ---------------------------------------------------------------------------
// write_zarr_json
// ---------------------------------------------------------------------------

/// The metadata of a v2 array, with `more` in place of the defaults.
fn v2(more: Value) -> ArrayMetadata {
    let mut json = json!({
        "zarr_format": 2, "shape": [3, 4], "chunks": [2, 2], "dtype": "<f8",
        "compressor": null, "filters": null, "fill_value": 0, "order": "C",
    });
    let object = json.as_object_mut().unwrap();
    object.extend(more.as_object().unwrap().clone());
    ArrayMetadataV2::parse(&json.to_string())
        .expect("the metadata parses")
        .to_canonical()
}

/// The metadata of a v3 array of two dimensions.
fn v3(data_type: &str, codecs: Value) -> ArrayMetadata {
    let json = json!({
        "zarr_format": 3, "node_type": "array", "shape": [3, 4], "data_type": data_type,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "codecs": codecs, "fill_value": 0,
    });
    ZarrJson::parse(&json.to_string())
        .ok()
        .and_then(|document| document.to_array_canonical())
        .expect("the metadata is that of an array")
}

fn written(meta: &ArrayMetadata) -> Result<Value, String> {
    let mut store = InMemoryStore::new();
    match write_zarr_json(&mut store, "a", meta) {
        Ok(()) => Ok(serde_json::from_slice(&store.get("a/zarr.json").unwrap()).unwrap()),
        Err(error) => {
            assert!(store.list("").unwrap().is_empty());
            Err(error.to_string())
        }
    }
}

fn bytes(endian: &str) -> Value {
    json!({"name": "bytes", "configuration": {"endian": endian}})
}

const HOST: &str = if cfg!(target_endian = "big") {
    "big"
} else {
    "little"
};

/// Zarr v3 states the byte order in a codec, and not in the name of the data type.
#[test]
fn the_data_type_of_a_v2_array_gets_its_v3_name() {
    for (dtype, name, order) in [
        ("|b1", "bool", HOST),
        ("|i1", "int8", HOST),
        ("|u1", "uint8", HOST),
        ("<i2", "int16", "little"),
        (">i4", "int32", "big"),
        ("<i8", "int64", "little"),
        (">u2", "uint16", "big"),
        ("<u4", "uint32", "little"),
        (">u8", "uint64", "big"),
        ("<f2", "float16", "little"),
        ("<f4", "float32", "little"),
        (">f8", "float64", "big"),
        ("float64", "float64", HOST),
    ] {
        let json = written(&v2(json!({ "dtype": dtype }))).unwrap();
        assert_eq!(json["data_type"], name, "{dtype}");
        assert_eq!(json["codecs"], json!([bytes(order)]), "{dtype}");
        assert_eq!(json["shape"], json!([3, 4]));
    }
}

#[test]
fn the_compressor_of_a_v2_array_comes_after_the_bytes() {
    // `-1` is the default of zlib, which is 6.
    for (id, level, stated) in [("gzip", 5, 5), ("gzip", -1, 6), ("zstd", -1, -1)] {
        let meta = v2(json!({"dtype": ">f4", "compressor": {"id": id, "level": level}}));
        let codec = json!({"name": id, "configuration": {"level": stated}});
        assert_eq!(
            written(&meta).unwrap()["codecs"],
            json!([bytes("big"), codec])
        );
    }
}

/// The fill value `value` in the document, or the error, for a v2 data type.
fn fill(dtype: &str, value: Value) -> Result<Value, String> {
    written(&v2(json!({"dtype": dtype, "fill_value": value})))
        .map(|json| json["fill_value"].clone())
}

#[test]
fn a_fill_value_is_one_that_the_data_type_can_have() {
    for (dtype, least, most) in [
        ("|i1", json!(i8::MIN), json!(i8::MAX)),
        ("<i2", json!(i16::MIN), json!(i16::MAX)),
        ("<i4", json!(i32::MIN), json!(i32::MAX)),
        ("<i8", json!(i64::MIN), json!(i64::MAX)),
        ("|u1", json!(0), json!(u8::MAX)),
        ("<u2", json!(0), json!(u16::MAX)),
        ("<u4", json!(0), json!(u32::MAX)),
        ("<u8", json!(0), json!(u64::MAX)),
    ] {
        assert_eq!(fill(dtype, least.clone()).unwrap(), least, "{dtype}");
        assert_eq!(fill(dtype, most.clone()).unwrap(), most, "{dtype}");
        let above = most.as_u64().unwrap().checked_add(1);
        let below = least.as_i64().unwrap().checked_sub(1);
        for outside in [above.map(Value::from), below.map(Value::from)]
            .into_iter()
            .flatten()
        {
            let error = fill(dtype, outside.clone()).expect_err(dtype);
            assert!(error.contains("cannot have the fill value"), "{error}");
        }
        assert_eq!(fill(dtype, json!(3.0)).unwrap(), 3, "{dtype}");
        for other in [json!(2.5), json!("NaN"), json!(true), json!("x")] {
            assert!(fill(dtype, other.clone()).is_err(), "{dtype} {other}");
        }
    }
    for (value, stated) in [(json!(0), false), (json!(1), true), (json!(true), true)] {
        assert_eq!(fill("|b1", value).unwrap(), stated);
    }
    assert!(fill("|b1", json!(2)).is_err());
    assert!(fill("|b1", json!(-1)).is_err());
    for value in [
        json!(-2),
        json!(2.5),
        json!("NaN"),
        json!("Infinity"),
        json!("-Infinity"),
    ] {
        assert_eq!(fill("<f4", value.clone()).unwrap(), value);
    }
    assert!(fill("<f8", json!(true)).is_err());
    // Text is the bits of a number, with every digit of them.
    for (dtype, bits) in [
        ("<f2", "0x7e01"),
        ("<f4", "0x7fc00001"),
        ("<f8", "0x7ff8000000000001"),
    ] {
        assert_eq!(fill(dtype, json!(bits)).unwrap(), bits);
        for other in [
            &bits[..bits.len() - 1],
            &bits[2..],
            &bits.replace('7', "g"),
            "abc",
        ] {
            assert!(fill(dtype, json!(other)).is_err(), "{dtype} {other}");
        }
    }
    // The fill value of a complex number is a pair, and a number is its real part.
    for (value, pair) in [
        (json!(null), json!([0, 0])),
        (json!(3), json!([3, 0])),
        (json!(1.5), json!([1.5, 0])),
        (json!([1.0, "NaN"]), json!([1.0, "NaN"])),
    ] {
        assert_eq!(fill("<c8", value.clone()).unwrap(), pair, "{value}");
        assert_eq!(fill("<c16", value).unwrap(), pair);
    }
    let bits = json!(["0x7fc00001", 0]);
    assert_eq!(fill("<c8", bits.clone()).unwrap(), bits);
    assert!(fill("<c16", bits).is_err());
}

/// `"NaN"` in a document is a number, not text, which would be zeros in a chunk.
#[test]
fn the_fill_values_of_floats_with_a_name_are_numbers() {
    for (name, number) in [
        ("NaN", f64::NAN),
        ("Infinity", f64::INFINITY),
        ("-Infinity", f64::NEG_INFINITY),
    ] {
        let mut json = written(&v2(json!({"fill_value": name}))).unwrap();
        json["shape"] = json!([1, 1]);
        let meta = ZarrJson::parse(&json.to_string())
            .ok()
            .and_then(|document| document.to_array_canonical())
            .unwrap();
        let store = InMemoryStore::new();
        let read = read_array(&store, "", &Selection::full(2), &meta).unwrap();
        assert_eq!(read, number.to_ne_bytes(), "{name}");
    }
}

/// A program can have other names for the same numbers than a document.
#[test]
fn a_float_from_a_program_gets_its_name_in_v3() {
    let mut meta = v2(json!({}));
    for (text, stated) in [
        ("nan", json!("NaN")),
        ("inf", json!("Infinity")),
        ("-inf", json!("-Infinity")),
        ("1e400", json!("Infinity")),
        ("1.50", json!(1.5)),
    ] {
        meta.fill_value = FillValue::Float(text.into());
        assert_eq!(written(&meta).unwrap()["fill_value"], stated, "{text}");
    }
    meta.fill_value = FillValue::Float("x".into());
    assert!(written(&meta).is_err());
}

/// The first is the default fill value of netCDF. Without exact parsing, it came
/// out as the float next to it.
#[test]
fn a_fill_value_keeps_its_last_digit() {
    for text in [
        "9.969209968386869e36",
        "-9.969209968386869e36",
        "1.7976931348623157e308",
    ] {
        let number: f64 = text.parse().unwrap();
        let json = format!(
            r#"{{"zarr_format": 2, "shape": [1], "chunks": [1], "dtype": "<f8", "order": "C",
                "compressor": null, "filters": null, "fill_value": {text}}}"#
        );
        let meta = ArrayMetadataV2::parse(&json).unwrap().to_canonical();
        let store = InMemoryStore::new();
        let read = read_array(&store, "", &Selection::full(1), &meta).unwrap();
        assert_eq!(read, number.to_le_bytes(), "{text}");

        let mut store = InMemoryStore::new();
        write_zarr_json(&mut store, "a", &meta).unwrap();
        let document = String::from_utf8(store.get("a/zarr.json").unwrap()).unwrap();
        let meta = ZarrJson::parse(&document)
            .ok()
            .and_then(|document| document.to_array_canonical())
            .unwrap();
        let read = read_array(&store, "a", &Selection::full(1), &meta).unwrap();
        assert_eq!(read, number.to_ne_bytes(), "{text} in v3");
    }
}

/// Zarr v3 has no `null` for the fill value of a number.
#[test]
fn a_missing_fill_value_is_zero() {
    for (dtype, zero) in [("<f8", json!(0)), ("|u1", json!(0)), ("|b1", json!(false))] {
        let meta = v2(json!({"dtype": dtype, "fill_value": null}));
        assert_eq!(written(&meta).unwrap()["fill_value"], zero, "{dtype}");
    }
    let meta = v2(json!({"fill_value": 7}));
    assert_eq!(written(&meta).unwrap()["fill_value"], 7);
}

#[test]
fn what_v3_does_not_have_is_an_error() {
    for (more, words) in [
        (json!({"order": "F"}), "Fortran order"),
        (json!({"dtype": "<U4"}), "\"<U4\""),
        (json!({"dtype": "<M8[ns]"}), "\"<M8[ns]\""),
        (json!({"dtype": "S8"}), "\"S8\""),
        (
            json!({"compressor": {"id": "zlib", "level": 1}}),
            "\"zlib\"",
        ),
        (
            json!({"filters": [{"id": "shuffle", "elementsize": 8}]}),
            "\"shuffle\"",
        ),
        // The `crc32` of numcodecs is not the CRC-32C of Zarr v3.
        (json!({"filters": [{"id": "crc32"}]}), "\"crc32\""),
    ] {
        let error = written(&v2(more.clone())).expect_err("no translation");
        assert!(error.contains(words), "{more}: {error}");
    }
    let sharding = json!({"name": "sharding_indexed", "configuration": {
        "chunk_shape": [1, 1], "codecs": [7],
    }});
    let error = written(&v3("uint8", json!([sharding]))).expect_err("no codecs");
    assert!(
        error.contains("the codecs of `sharding_indexed`"),
        "{error}"
    );
}

/// The order of the elements of one dimension is the same in both.
#[test]
fn a_v2_array_of_one_dimension_can_be_in_fortran_order() {
    let meta = v2(json!({"shape": [3], "chunks": [2], "order": "F"}));
    assert_eq!(written(&meta).unwrap()["codecs"], json!([bytes("little")]));
}

#[test]
fn the_codecs_of_shards_are_written_as_json() {
    let checksum = json!({"name": "crc32c", "configuration": {}});
    let gzip = json!({"name": "gzip", "configuration": {"level": 1}});
    let sharding = |codecs: &Value, index: Option<Value>| {
        let mut configuration = json!({"chunk_shape": [1, 2], "codecs": codecs});
        if let Some(index) = index {
            configuration["index_codecs"] = index;
            configuration["index_location"] = json!("start");
        }
        json!([{"name": "sharding_indexed", "configuration": configuration}])
    };

    let complete = sharding(
        &json!([bytes("big"), gzip]),
        Some(json!([bytes("little"), checksum])),
    );
    let meta = v3("int16", complete.clone());
    assert_eq!(written(&meta).unwrap()["codecs"], complete);

    // What a reader takes for granted is stated: the raw index is little-endian.
    let mut stated = sharding(&json!([bytes(HOST), gzip]), Some(json!([bytes("little")])));
    let configuration = stated[0]["configuration"].as_object_mut().unwrap();
    configuration.remove("index_location");
    let meta = v3("int16", sharding(&json!([gzip]), None));
    assert_eq!(written(&meta).unwrap()["codecs"], stated);
}

/// The byte order of a data type is that of the elements, not that of an index.
#[test]
fn a_byte_order_in_the_data_type_is_in_the_inner_codecs() {
    let sharding = json!({"name": "sharding_indexed", "configuration": {
        "chunk_shape": [1, 2], "codecs": [],
    }});
    let json = written(&v3(">i2", json!([sharding]))).unwrap();
    assert_eq!(json["data_type"], "int16");
    let configuration = &json["codecs"][0]["configuration"];
    assert_eq!(configuration["codecs"], json!([bytes("big")]));
    assert_eq!(configuration["index_codecs"], json!([bytes("little")]));
}

/// The chunks of a v3 array are in row-major order, whatever `order` says.
#[test]
fn a_v3_array_has_no_order() {
    let mut meta = v3("int16", json!([bytes("little")]));
    let expected = written(&meta).unwrap();
    meta.order = 'F';
    assert_eq!(written(&meta).unwrap(), expected);
}

/// These make bytes themselves, so no `bytes` codec goes before them.
#[test]
fn codecs_for_text_are_as_they_were() {
    for name in ["vlen-utf8", "vlen"] {
        let codecs = json!([{"name": name, "configuration": {}}]);
        let json = written(&v3("string", codecs.clone())).unwrap();
        assert_eq!(json["codecs"], codecs);
    }
}

/// Names and values that this crate reads, and Zarr v3 does not have.
#[test]
fn earlier_names_are_written_as_those_of_v3() {
    let meta = v3("int32", json!([bytes("native"), {"name": "crc32"}]));
    let checksum = json!({"name": "crc32c", "configuration": {}});
    assert_eq!(
        written(&meta).unwrap()["codecs"],
        json!([bytes(HOST), checksum])
    );

    let meta = v3(
        "int32",
        json!([{"name": "zstd", "configuration": {"level": 3}}]),
    );
    let zstd = json!({"name": "zstd", "configuration": {"level": 3}});
    assert_eq!(
        written(&meta).unwrap()["codecs"],
        json!([bytes(HOST), zstd])
    );
}

/// The bytes that `write_array` stores by the metadata of the v2 array are those that
/// the written document describes. The elements of a v2 array are in its byte order for
/// `write_array`, and those of a v3 array in that of the host.
#[test]
fn a_v2_array_is_read_by_the_document() {
    let values = |bytes: fn(f64) -> [u8; 8]| -> Vec<u8> {
        (0..12).flat_map(|n| bytes(f64::from(n))).collect()
    };
    let expected = values(f64::to_ne_bytes);
    for (dtype, data) in [
        ("<f8", values(f64::to_le_bytes)),
        (">f8", values(f64::to_be_bytes)),
    ] {
        let meta = v2(json!({"dtype": dtype, "compressor": {"id": "gzip", "level": 1}}));
        let mut store = InMemoryStore::new();
        write_zarr_json(&mut store, "a", &meta).unwrap();
        write_array(&mut store, "a", &meta, &data).unwrap();
        let json = String::from_utf8(store.get("a/zarr.json").unwrap()).unwrap();
        let read = ZarrJson::parse(&json)
            .ok()
            .and_then(|document| document.to_array_canonical())
            .unwrap();
        let all = Selection::full(2);
        assert_eq!(
            read_array(&store, "a", &all, &read).unwrap(),
            expected,
            "{dtype}"
        );
    }
}

/// Text that looks like the pair of a complex number is text for every other data type.
#[test]
fn only_a_complex_array_has_a_pair_as_its_fill_value() {
    let v3 = |data_type: &str, fill_value: Value| {
        json!({
            "node_type": "array",
            "zarr_format": 3,
            "shape": [1],
            "data_type": data_type,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
            "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
            "codecs": [{"name": "vlen-utf8", "configuration": {}}],
            "fill_value": fill_value,
        })
    };
    let v2 = |dtype: &str, fill_value: Value| {
        json!({
            "zarr_format": 2, "shape": [1], "chunks": [1], "dtype": dtype,
            "fill_value": fill_value, "order": "C", "compressor": null, "filters": null,
        })
    };
    let through_v3 = |document: Value| {
        let parsed = ZarrJson::parse(&document.to_string()).ok()?;
        let again: Value = serde_json::from_str(&parsed.to_json().unwrap()).unwrap();
        let meta = parsed.to_array_canonical().unwrap();
        let mut store = InMemoryStore::new();
        write_zarr_json(&mut store, "a", &meta).unwrap();
        let written: Value = serde_json::from_slice(&store.get("a/zarr.json").unwrap()).unwrap();
        assert_eq!(written["fill_value"], again["fill_value"]);
        Some(again["fill_value"].clone())
    };
    let through_v2 = |document: Value| {
        let parsed = ArrayMetadataV2::parse(&document.to_string()).ok()?;
        let again: Value = serde_json::from_str(&parsed.to_json().unwrap()).unwrap();
        Some(again["fill_value"].clone())
    };
    for text in ["[1,2]", "[1, 2]", "[\"NaN\",\"0x1\"]"] {
        assert_eq!(through_v3(v3("string", json!(text))), Some(json!(text)));
        assert_eq!(through_v2(v2("<U5", json!(text))), Some(json!(text)));
    }
    let pair = json!([1.0, "NaN"]);
    // Also where the functions of the type are called, and not those of the trait.
    assert!(ZarrJson::deserialize(v3("string", pair.clone())).is_err());
    assert!(ArrayMetadataV2::deserialize(v2("<U5", pair.clone())).is_err());
    let complex = ZarrJson::deserialize(v3("complex64", pair.clone())).unwrap();
    let again = ZarrJson::serialize(&complex, serde_json::value::Serializer).unwrap();
    assert_eq!(again["fill_value"], pair);
    let complex = ArrayMetadataV2::deserialize(v2("<c8", pair.clone())).unwrap();
    let again = ArrayMetadataV2::serialize(&complex, serde_json::value::Serializer).unwrap();
    assert_eq!(again["fill_value"], pair);
    assert_eq!(through_v3(v3("string", pair.clone())), None);
    assert_eq!(through_v2(v2("<U5", pair.clone())), None);
    assert_eq!(
        through_v3(v3("complex64", pair.clone())),
        Some(pair.clone())
    );
    assert_eq!(through_v2(v2(">c16", pair.clone())), Some(pair));
}
