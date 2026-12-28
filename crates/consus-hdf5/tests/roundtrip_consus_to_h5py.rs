#![cfg(feature = "alloc")]

//! Roundtrip tests: consus-hdf5 writer → h5py reader.
//!
//! ## Purpose
//!
//! These tests verify that HDF5 files produced by consus-hdf5 can be read
//! correctly by h5py (Python HDF5 library).  Each test:
//!
//! 1. Builds an in-memory HDF5 image with `Hdf5FileBuilder`.
//! 2. Writes it to a `NamedTempFile`.
//! 3. Invokes `data/verify_consus_output.py --file <path> --case <name>`.
//! 4. Asserts exit code 0.
//!
//! The tests skip when Python or h5py is unavailable, or fail if
//! `CONSUS_REQUIRE_INTEROP` is set, as in CI.
//!
//! ## Coverage
//!
//! | Case                    | Layout      | Dtype   | Shape     | Notes              |
//! |-------------------------|-------------|---------|-----------|---------------------|
//! | `scalar_i32`            | contiguous  | int32   | scalar    | value 42            |
//! | `contiguous_1d_f64`     | contiguous  | float64 | (4,)      | [1.5,2.5,3.5,4.5]  |
//! | `contiguous_2d_i32`     | contiguous  | int32   | (3,4)     | 0..11              |
//! | `contiguous_3d_f64`     | contiguous  | float64 | (2,3,4)   | 0.0..23.0          |
//! | `chunked_1d_i32_v1`     | chunked v1  | int32   | (12,)     | chunks (4,)        |
//! | `chunked_2d_f64_v1`     | chunked v1  | float64 | (4,6)     | chunks (2,3)       |
//! | `chunked_1d_i32_v4`     | chunked v4  | int32   | (8,)      | chunks (4,)        |
//! | `deflate_chunked_1d_i32`| chunked v1  | int32   | (8,)      | deflate level 6    |
//! | `dataset_with_attr`     | contiguous  | int32   | scalar    | attribute "answer" |
//! | `group_nested_dataset`  | contiguous  | int32   | scalar    | grp/nested_value   |
//! | `fixed_string_charsets` | attributes  | string  | scalar    | ASCII and UTF-8    |
//! | `chunked_in_groups`     | chunked v4  | float32 | (4,6)     | in two groups      |
//! | `typed_writes`          | both        | several | several   | from Rust values   |
//! | `tree`                  | both        | several | several   | `Hdf5TreeWriter`   |

use core::num::NonZeroUsize;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use consus_core::{
    ByteOrder as CoreByteOrder, Compression, Datatype, Layout, NumericElement, Shape,
    StringEncoding, encode_elements,
};
use consus_hdf5::file::writer::{
    ArraySpec, AttributeSpec, ChildDatasetSpec, DatasetCreationProps, FileCreationProps,
    Hdf5FileBuilder,
};

/// Global lock that serializes Python subprocess spawns within this binary.
///
/// On Windows, concurrent HDF5+zlib DLL initialization across many child
/// processes causes non-deterministic filter read failures.  Serializing at
/// the Rust level removes this race without affecting test isolation.
static PYTHON_SPAWN_LOCK: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// Infrastructure helpers
// ---------------------------------------------------------------------------

/// Absolute path to `data/verify_consus_output.py` in the workspace.
fn verifier_script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("data")
        .join("verify_consus_output.py")
}

/// Report why a test cannot run. It fails if `CONSUS_REQUIRE_INTEROP` is set, as
/// in CI, and is skipped otherwise.
fn skip(reason: &str) {
    assert!(
        std::env::var_os("CONSUS_REQUIRE_INTEROP").is_none(),
        "CONSUS_REQUIRE_INTEROP is set: {reason}"
    );
    eprintln!("Skipping: {reason}");
}

/// Locate a Python interpreter that has `h5py` importable.
///
/// Returns `None` when no suitable interpreter is found, causing tests to
/// skip rather than fail.
fn find_python() -> Option<String> {
    let candidates = [r"D:\miniforge3\python.exe", "python3", "python"];
    for candidate in &candidates {
        let available = Command::new(candidate)
            .args(["-c", "import h5py"])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if available {
            return Some((*candidate).to_string());
        }
    }
    None
}

/// Write `bytes` to a `NamedTempFile` and return it (keeps the file on disk
/// until the caller drops the handle).
fn write_temp(bytes: Vec<u8>) -> tempfile::NamedTempFile {
    let mut tmp = tempfile::NamedTempFile::new().expect("create temp file");
    tmp.write_all(&bytes).expect("write temp file");
    tmp.flush().expect("flush temp file");
    tmp
}

/// Write `bytes` to a temp file, invoke the Python verifier for `case`, and
/// assert exit code 0.  Skips when Python/h5py is unavailable or the verifier
/// script does not exist.
fn verify_with_h5py(bytes: Vec<u8>, case: &str) {
    let script = verifier_script();
    if !script.exists() {
        return skip(&format!("{case}: no verifier at {script:?}"));
    }
    let Some(python) = find_python() else {
        return skip(&format!("{case}: no Python interpreter with h5py"));
    };

    let tmp = write_temp(bytes);

    // Serialize Python subprocess spawns to avoid concurrent HDF5/zlib
    // DLL initialization races on Windows (manifests as deflate filter
    // failures when many processes start simultaneously).
    // Recover from poisoning so a single test failure does not cascade.
    let _guard = PYTHON_SPAWN_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let output = Command::new(&python)
        .args([
            script.to_str().unwrap(),
            "--file",
            tmp.path().to_str().unwrap(),
            "--case",
            case,
        ])
        .output()
        .expect("invoke Python verifier");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "h5py verification FAILED for case {case:?}\nstdout: {stdout}\nstderr: {stderr}"
    );
}

// ---------------------------------------------------------------------------
// Datatype constructors
// ---------------------------------------------------------------------------

fn i32_dt() -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(32).unwrap(),
        byte_order: CoreByteOrder::LittleEndian,
        signed: true,
    }
}

fn f64_dt() -> Datatype {
    Datatype::Float {
        bits: NonZeroUsize::new(64).unwrap(),
        byte_order: CoreByteOrder::LittleEndian,
    }
}

fn f32_dt() -> Datatype {
    Datatype::Float {
        bits: NonZeroUsize::new(32).unwrap(),
        byte_order: CoreByteOrder::LittleEndian,
    }
}

fn u8_dt() -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(8).unwrap(),
        byte_order: CoreByteOrder::LittleEndian,
        signed: false,
    }
}

fn i16_dt() -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(16).unwrap(),
        byte_order: CoreByteOrder::LittleEndian,
        signed: true,
    }
}

// ---------------------------------------------------------------------------
// Tests: contiguous datasets
// ---------------------------------------------------------------------------

/// Write a scalar int32 dataset, value 42.  h5py must read back int32
/// scalar == 42.
///
/// ## Invariant
///
/// Scalar contiguous datasets written by consus are readable by h5py.
#[test]
fn consus_scalar_i32_readable_by_h5py() {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "scalar_i32",
            &i32_dt(),
            &Shape::scalar(),
            &42i32.to_le_bytes(),
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "scalar_i32");
}

/// Write a 1-D float64 contiguous dataset, shape (4,), values [1.5, 2.5, 3.5, 4.5].
///
/// ## Invariant
///
/// 1-D contiguous float64 datasets written by consus are readable by h5py.
#[test]
fn consus_contiguous_1d_f64_readable_by_h5py() {
    let values: Vec<f64> = vec![1.5, 2.5, 3.5, 4.5];
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "array_1d_f64",
            &f64_dt(),
            &Shape::fixed(&[4]),
            &raw,
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "contiguous_1d_f64");
}

/// Write a 2-D int32 contiguous dataset, shape (3,4), values 0..11.
///
/// ## Invariant
///
/// 2-D contiguous int32 datasets written by consus are readable by h5py.
#[test]
fn consus_contiguous_2d_i32_readable_by_h5py() {
    let values: Vec<i32> = (0..12).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "array_2d_i32",
            &i32_dt(),
            &Shape::fixed(&[3, 4]),
            &raw,
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "contiguous_2d_i32");
}

/// Write a 3-D float64 contiguous dataset, shape (2,3,4), values 0.0..23.0.
///
/// ## Invariant
///
/// 3-D contiguous float64 datasets written by consus are readable by h5py.
#[test]
fn consus_contiguous_3d_f64_readable_by_h5py() {
    let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "array_3d_f64",
            &f64_dt(),
            &Shape::fixed(&[2, 3, 4]),
            &raw,
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "contiguous_3d_f64");
}

// ---------------------------------------------------------------------------
// Tests: chunked datasets (B-tree v1)
// ---------------------------------------------------------------------------

/// Write a chunked 1-D int32 dataset (layout v3, B-tree v1), shape (12,),
/// chunk (4,), values 0..11.
///
/// ## Invariant
///
/// B-tree v1 chunk index written by consus is readable by h5py/libhdf5.
#[test]
fn consus_chunked_1d_i32_v1_readable_by_h5py() {
    let values: Vec<i32> = (0..12).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![4]),
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "chunked_1d_i32",
            &i32_dt(),
            &Shape::fixed(&[12]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "chunked_1d_i32_v1");
}

/// Write a chunked 2-D float64 dataset (layout v3, B-tree v1), shape (4,6),
/// chunks (2,3), values 0.0..23.0.
///
/// ## Invariant
///
/// Multi-dimensional B-tree v1 chunk index written by consus is readable by
/// h5py/libhdf5.
#[test]
fn consus_chunked_2d_f64_v1_readable_by_h5py() {
    let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![2, 3]),
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "chunked_2d_f64",
            &f64_dt(),
            &Shape::fixed(&[4, 6]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "chunked_2d_f64_v1");
}

// ---------------------------------------------------------------------------
// Tests: chunked datasets (B-tree v4 / layout v4)
// ---------------------------------------------------------------------------

/// Write a chunked 1-D int32 dataset (layout v4, B-tree v2), shape (8,),
/// chunks (4,), values 0..7.
///
/// ## Invariant
///
/// B-tree v2 chunk index (layout version 4) written by consus is readable by
/// h5py/libhdf5.
#[test]
fn consus_chunked_1d_i32_v4_readable_by_h5py() {
    let values: Vec<i32> = (0..8).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![4]),
        layout_version: Some(4),
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "chunked_1d_i32_v4",
            &i32_dt(),
            &Shape::fixed(&[8]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "chunked_1d_i32_v4");
}

// ---------------------------------------------------------------------------
// Tests: compressed chunked datasets
// ---------------------------------------------------------------------------

/// Write a deflate-compressed chunked 1-D int32 dataset (layout v3, B-tree v1),
/// shape (8,), chunks (4,), deflate level 6, values 0..7.
///
/// ## Invariant
///
/// Deflate-compressed B-tree v1 data written by consus is decompressed and
/// read correctly by h5py/libhdf5.
#[test]
fn consus_deflate_chunked_1d_i32_readable_by_h5py() {
    let values: Vec<i32> = (0..8).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![4]),
        compression: Compression::Deflate { level: 6 },
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "deflate_1d_i32",
            &i32_dt(),
            &Shape::fixed(&[8]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "deflate_chunked_1d_i32");
}

// ---------------------------------------------------------------------------
// Tests: dataset attributes
// ---------------------------------------------------------------------------

/// Write a scalar int32 dataset with a scalar int32 attribute "answer" = 99.
/// The dataset value is 7.
///
/// ## Invariant
///
/// Dataset attributes written by consus are readable by h5py.
#[test]
fn consus_dataset_with_scalar_attr_readable_by_h5py() {
    let dataset_raw = 7i32.to_le_bytes();
    let answer_raw = 99i32.to_le_bytes();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset_with_attributes(
            "dataset_with_attr",
            &i32_dt(),
            &Shape::scalar(),
            &dataset_raw,
            &DatasetCreationProps::default(),
            &[("answer", &i32_dt(), &Shape::scalar(), &answer_raw)],
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "dataset_with_attr");
}

// ---------------------------------------------------------------------------
// Tests: groups
// ---------------------------------------------------------------------------

/// Write a group "grp" containing a scalar int32 dataset "nested_value" = 77.
///
/// ## Invariant
///
/// Named groups with nested datasets written by consus are navigable and
/// readable by h5py.
#[test]
fn consus_group_nested_dataset_readable_by_h5py() {
    let nested_raw = 77i32.to_le_bytes();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let mut grp = builder.begin_group("grp");
    grp.add_dataset_with_attributes(
        "nested_value",
        &i32_dt(),
        &Shape::scalar(),
        &nested_raw,
        &DatasetCreationProps::default(),
        &[],
    )
    .unwrap();
    grp.finish_with_attributes(&[]).unwrap();

    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "group_nested_dataset");
}

// ---------------------------------------------------------------------------
// Tests: additional scalar types
// ---------------------------------------------------------------------------

/// Write a uint8 1-D contiguous dataset, shape (8,), values 0..7.
///
/// ## Invariant
///
/// uint8 contiguous datasets written by consus are readable by h5py.
#[test]
fn consus_contiguous_1d_u8_readable_by_h5py() {
    let values: Vec<u8> = (0..8).collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "array_1d_u8",
            &u8_dt(),
            &Shape::fixed(&[8]),
            &values,
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "contiguous_1d_u8");
}

/// Write a float32 1-D contiguous dataset, shape (4,), values [1.0, 2.0, 3.0, 4.0].
///
/// ## Invariant
///
/// float32 contiguous datasets written by consus are readable by h5py.
#[test]
fn consus_contiguous_1d_f32_readable_by_h5py() {
    let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "array_1d_f32",
            &f32_dt(),
            &Shape::fixed(&[4]),
            &raw,
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "contiguous_1d_f32");
}

/// Write an int16 1-D contiguous dataset, shape (4,), values [-100, 0, 100, 200].
///
/// ## Invariant
///
/// int16 contiguous datasets written by consus are readable by h5py.
#[test]
fn consus_contiguous_1d_i16_readable_by_h5py() {
    let values: Vec<i16> = vec![-100, 0, 100, 200];
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "array_1d_i16",
            &i16_dt(),
            &Shape::fixed(&[4]),
            &raw,
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "contiguous_1d_i16");
}

// ---------------------------------------------------------------------------
// Tests: layout v4, additional shapes
// ---------------------------------------------------------------------------

/// Write a float64 chunked 2-D dataset (layout v4), shape (4,6), chunks (2,3).
///
/// ## Invariant
///
/// v4 chunked layout for multi-dimensional datasets is readable by h5py.
#[test]
fn consus_chunked_2d_f64_v4_readable_by_h5py() {
    let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![2, 3]),
        layout_version: Some(4),
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "chunked_2d_f64_v4",
            &f64_dt(),
            &Shape::fixed(&[4, 6]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "chunked_2d_f64_v4");
}

// ---------------------------------------------------------------------------
// Tests: multiple datasets in root group
// ---------------------------------------------------------------------------

/// Write two datasets to the root group: int32 scalar "ds_a"=1 and float64
/// scalar "ds_b"=2.5.
///
/// ## Invariant
///
/// Multiple datasets in the root group written by consus are all accessible
/// by h5py.
#[test]
fn consus_multi_dataset_root_readable_by_h5py() {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "ds_a",
            &i32_dt(),
            &Shape::scalar(),
            &1i32.to_le_bytes(),
            &DatasetCreationProps::default(),
        )
        .unwrap();
    builder
        .add_dataset(
            "ds_b",
            &f64_dt(),
            &Shape::scalar(),
            &2.5f64.to_le_bytes(),
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "multi_dataset_root");
}

// ---------------------------------------------------------------------------
// Tests: deflate-compressed multi-dimensional dataset
// ---------------------------------------------------------------------------

/// Write a deflate-compressed 2-D int32 chunked dataset (layout v1),
/// shape (3,8), chunks (1,8), values 0..23.
///
/// ## Invariant
///
/// Deflate-compressed multi-dimensional chunked datasets written by consus
/// are decompressed and read correctly by h5py.
#[test]
fn consus_deflate_chunked_2d_i32_readable_by_h5py() {
    let values: Vec<i32> = (0..24).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![1, 8]),
        compression: Compression::Deflate { level: 6 },
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "deflate_2d_i32",
            &i32_dt(),
            &Shape::fixed(&[3, 8]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "deflate_chunked_2d_i32");
}

// ---------------------------------------------------------------------------
// Tests: 3-level nested groups
// ---------------------------------------------------------------------------

/// Write a 3-level group hierarchy: /lvl_a/lvl_b/ds_deep = int32 scalar 123.
///
/// ## Invariant
///
/// consus correctly writes and h5py correctly navigates 3-level group nesting.
#[test]
fn consus_nested_groups_3level_readable_by_h5py() {
    let val = 123i32.to_le_bytes();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let mut lvl_a = builder.begin_group("lvl_a");
    let mut lvl_b = lvl_a.begin_sub_group("lvl_b");
    lvl_b
        .add_dataset_with_attributes(
            "ds_deep",
            &i32_dt(),
            &Shape::scalar(),
            &val,
            &DatasetCreationProps::default(),
            &[],
        )
        .unwrap();
    lvl_b.finish_with_attributes(&[]).unwrap();
    lvl_a.finish_with_attributes(&[]).unwrap();

    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "nested_groups_3level");
}

// ---------------------------------------------------------------------------
// Tests: multiple attributes of different scalar types
// ---------------------------------------------------------------------------

/// Write a scalar int32 dataset with two attributes of different types:
/// "count" (int32 = 10) and "scale" (float64 = 3.14).
///
/// ## Invariant
///
/// consus correctly writes datasets with multiple heterogeneous attributes
/// that h5py reads with the correct dtypes and values.
#[test]
fn consus_multi_attrs_dataset_readable_by_h5py() {
    let ds_raw = 5i32.to_le_bytes();
    let count_raw = 10i32.to_le_bytes();
    let scale_raw = (157.0_f64 / 50.0).to_le_bytes();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset_with_attributes(
            "multi_attr_ds",
            &i32_dt(),
            &Shape::scalar(),
            &ds_raw,
            &DatasetCreationProps::default(),
            &[
                ("count", &i32_dt(), &Shape::scalar(), &count_raw),
                ("scale", &f64_dt(), &Shape::scalar(), &scale_raw),
            ],
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "multi_attrs_dataset");
}

// ---------------------------------------------------------------------------
// Tests: 3-D chunked dataset (v4 layout)
// ---------------------------------------------------------------------------

/// Write a float64 3-D chunked dataset (layout v4), shape (2,3,4), values 0..23.
///
/// ## Invariant
///
/// v4 chunked layout correctly encodes and h5py reads back 3-D float64 data.
#[test]
fn consus_chunked_3d_f64_v4_readable_by_h5py() {
    let values: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![1, 3, 4]),
        layout_version: Some(4),
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "chunked_3d_f64",
            &f64_dt(),
            &Shape::fixed(&[2, 3, 4]),
            &raw,
            &dcpl,
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "chunked_3d_f64_v4");
}

// ---------------------------------------------------------------------------
// Tests: integer-attributed 1-D float64 dataset
// ---------------------------------------------------------------------------

/// Write a 1-D float64 dataset with an int32 attribute "idx" = 7.
///
/// ## Invariant
///
/// consus correctly writes an integer scalar attribute alongside a numeric
/// dataset; h5py reads the attribute with the correct dtype and value.
#[test]
fn consus_int_attr_dataset_readable_by_h5py() {
    let values = [0.5f64, 1.5, 2.5, 3.5];
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx_raw = 7i32.to_le_bytes();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset_with_attributes(
            "int_attr_ds",
            &f64_dt(),
            &Shape::fixed(&[4]),
            &raw,
            &DatasetCreationProps::default(),
            &[("idx", &i32_dt(), &Shape::scalar(), &idx_raw)],
        )
        .unwrap();
    let bytes = builder.finish().unwrap();
    verify_with_h5py(bytes, "int_attr_dataset");
}

/// Consus declares the character set of a fixed-length string where libhdf5
/// looks for it.
#[test]
fn consus_fixed_string_charsets_readable_by_h5py() {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    for (name, text, encoding) in [
        ("unit", "m/s", StringEncoding::Ascii),
        ("place", "Z\u{fc}rich", StringEncoding::Utf8),
    ] {
        let datatype = Datatype::FixedString {
            length: text.len(),
            encoding,
        };
        builder
            .add_root_attribute(name, &datatype, &Shape::scalar(), text.as_bytes())
            .unwrap();
    }
    verify_with_h5py(builder.finish().unwrap(), "fixed_string_charsets");
}

/// Both group writers write a chunked dataset as the root group does.
#[test]
fn consus_chunked_datasets_in_groups_readable_by_h5py() {
    let values: Vec<f32> = (0..24_u8).map(f32::from).collect();
    let raw = encode_elements(&values);
    let shape = Shape::fixed(&[4, 6]);
    let props = || DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(vec![3, 4]),
        layout_version: Some(4),
        ..DatasetCreationProps::default()
    };

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let mut built = builder.begin_group("built");
    built
        .add_dataset_with_attributes("values", &f32::DATATYPE, &shape, &raw, &props(), &[])
        .unwrap();
    built.finish_with_attributes(&[]).unwrap();
    let listed = ChildDatasetSpec {
        name: "values",
        datatype: &f32::DATATYPE,
        shape: &shape,
        raw_data: &raw,
        dcpl: props(),
        attributes: &[],
    };
    builder
        .add_group_with_attributes("listed", &[], &[listed])
        .unwrap();
    let bytes = builder.finish().unwrap();

    let file = consus_hdf5::Hdf5File::open(consus_io::SliceReader::new(&bytes)).unwrap();
    for path in ["built/values", "listed/values"] {
        assert_eq!(file.read_array::<f32>(path).unwrap().values(), values);
    }
    verify_with_h5py(bytes, "chunked_in_groups");
}

/// Attributes and arrays from Rust values are what h5py expects, with the
/// dimensions of a column-major array reversed.
#[test]
fn consus_typed_writes_readable_by_h5py() {
    let volume: Vec<f32> = (0..4_u8)
        .flat_map(|k| (0..3_u8).flat_map(move |j| (0..2_u8).map(move |i| (i, j, k))))
        .map(|(i, j, k)| 100.0 * f32::from(i) + 10.0 * f32::from(j) + f32::from(k))
        .collect();

    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_root_attributes(&[
            AttributeSpec::text("kind", "input").unwrap(),
            AttributeSpec::texts("axes", &["x", "time"]).unwrap(),
            AttributeSpec::number("steps", 2500_u64),
            AttributeSpec::numbers("spacing", &[0.5_f32, 0.25]),
        ])
        .unwrap();
    builder
        .add_array(&ArraySpec::new("mask", &[3], &[1_u64, 7, 24]))
        .unwrap();
    builder
        .add_array(&ArraySpec::new("empty", &[0, 3], &[] as &[f64]))
        .unwrap();
    let mut fields = builder.begin_group("fields");
    fields
        .add_array(&ArraySpec {
            layout: Layout::ColumnMajor,
            dcpl: DatasetCreationProps {
                layout: consus_hdf5::property_list::DatasetLayout::Chunked,
                chunk_dims: Some(vec![2, 3, 2]),
                ..DatasetCreationProps::default()
            },
            attributes: &[AttributeSpec::text("unit", "Pa").unwrap()],
            ..ArraySpec::new("volume", &[2, 3, 4], &volume)
        })
        .unwrap();
    fields.finish_with_attributes(&[]).unwrap();
    verify_with_h5py(builder.finish().unwrap(), "typed_writes");
}

/// Compact datasets of every size that fits in a header message.
#[test]
fn consus_compact_datasets_readable_by_h5py() {
    let dcpl = DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Compact,
        ..DatasetCreationProps::default()
    };
    let largest: Vec<u8> = (0..65_531_u32).map(|index| (index % 251) as u8).collect();
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_array(&ArraySpec {
            dcpl: dcpl.clone(),
            attributes: &[AttributeSpec::text("unit", "Pa").unwrap()],
            ..ArraySpec::new("numbers", &[2, 3], &[1.0_f64, -2.0, 3.5, 4.0, 5.0, 6.0])
        })
        .unwrap();
    builder
        .add_array(&ArraySpec {
            dcpl: dcpl.clone(),
            ..ArraySpec::new("scalar", &[], &[7_i32])
        })
        .unwrap();
    builder
        .add_array(&ArraySpec {
            dcpl: dcpl.clone(),
            ..ArraySpec::new("empty", &[0, 3], &[] as &[f64])
        })
        .unwrap();
    let mut group = builder.begin_group("group");
    group
        .add_array(&ArraySpec {
            dcpl,
            ..ArraySpec::new("largest", &[65_531], &largest)
        })
        .unwrap();
    group.finish_with_attributes(&[]).unwrap();
    verify_with_h5py(builder.finish().unwrap(), "compact");
}

/// Check payloads as well as the pipeline. A level-zero stream must store
/// even repetitive data, while level four should shrink it considerably.
#[cfg(feature = "deflate")]
#[test]
fn deflate_levels_match_stored_chunks() {
    use consus_hdf5::property_list::DatasetLayout;
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    for (name, version, compression) in [
        ("stored", 3, Compression::Gzip { level: 0 }),
        ("compressed", 4, Compression::Deflate { level: 4 }),
    ] {
        builder
            .add_dataset(
                name,
                &f64::DATATYPE,
                &Shape::fixed(&[100]),
                &[0; 800],
                &DatasetCreationProps {
                    layout: DatasetLayout::Chunked,
                    chunk_dims: Some(vec![64]),
                    layout_version: Some(version),
                    compression,
                    filters: vec![1],
                    ..Default::default()
                },
            )
            .unwrap();
    }
    verify_with_h5py(builder.finish().unwrap(), "deflate_levels");
}

/// Objects added by path in two commits, with and without data.
#[test]
fn consus_tree_readable_by_h5py() {
    use consus_hdf5::file::writer::Hdf5TreeWriter;

    let chunked = |chunk_dims: &[usize], compression, layout_version| DatasetCreationProps {
        layout: consus_hdf5::property_list::DatasetLayout::Chunked,
        chunk_dims: Some(chunk_dims.to_vec()),
        compression,
        layout_version,
        ..DatasetCreationProps::default()
    };
    let contiguous = DatasetCreationProps::default();
    let sink = consus_io::MemCursor::new();
    let mut tree = Hdf5TreeWriter::create(FileCreationProps::default(), sink).unwrap();
    let sparse = chunked(&[2, 3], Compression::Deflate { level: 4 }, None);
    tree.add_dataset(
        "/sparse",
        &f64::DATATYPE,
        &Shape::fixed(&[4, 6]),
        None,
        &sparse,
    )
    .unwrap();
    let raw = encode_elements(&[1.5_f64, 2.5, 3.5, 4.5]);
    let square = Shape::fixed(&[2, 2]);
    tree.add_dataset("values", &f64::DATATYPE, &square, Some(&raw), &contiguous)
        .unwrap();
    let filled = DatasetCreationProps {
        fill_value: Some(vec![9]),
        ..DatasetCreationProps::default()
    };
    tree.add_dataset("filled", &u8::DATATYPE, &Shape::fixed(&[2]), None, &filled)
        .unwrap();
    tree.create_group("a/b").unwrap();
    tree.create_group("\u{b5}").unwrap();
    tree.commit().unwrap();

    let three = Shape::fixed(&[3]);
    let raw = encode_elements(&[7_i32, 8, 9]);
    tree.add_dataset("a/b/late", &i32::DATATYPE, &three, Some(&raw), &contiguous)
        .unwrap();
    tree.add_dataset("a/empty", &i32::DATATYPE, &three, None, &contiguous)
        .unwrap();
    let numbers: Vec<i32> = (0..100).collect();
    let raw = encode_elements(&numbers);
    let many = chunked(&[1], Compression::None, Some(4));
    tree.add_dataset(
        "chunks",
        &i32::DATATYPE,
        &Shape::fixed(&[100]),
        Some(&raw),
        &many,
    )
    .unwrap();
    let scalar = Shape::scalar();
    for (path, name, value) in [
        ("/", "level", 1_i32),
        ("a/b", "level", 2),
        ("values", "größe", 3),
    ] {
        tree.set_attribute(path, name, &i32::DATATYPE, &scalar, &value.to_le_bytes())
            .unwrap();
    }
    for (name, tag) in [("blob", None), ("tagged", Some("8 bytes.".into()))] {
        let opaque = Datatype::Opaque { size: 2, tag };
        tree.set_attribute("sparse", name, &opaque, &scalar, &[0, 1])
            .unwrap();
    }
    tree.commit().unwrap();
    verify_with_h5py(tree.sink().as_bytes().to_vec(), "tree");
}
