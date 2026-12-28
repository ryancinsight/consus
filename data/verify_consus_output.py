"""
Verify consus-hdf5 writer output using h5py.

Each ``--case`` value corresponds to one consus writer test scenario.
The script opens ``--file`` with h5py and asserts the expected structure
and values.  Exits 0 on success, 1 on verification failure, 2 when h5py
or numpy is unavailable.

Usage (from workspace root)::

    D:\\miniforge3\\python.exe data/verify_consus_output.py \\
        --file <path_to_consus_written_hdf5> --case <case_name>
"""

import argparse
import sys
import zlib

try:
    import h5py
    import numpy as np
except ImportError as _e:
    print(f"Dependency unavailable: {_e}", file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------------------
# Per-case verifiers
# ---------------------------------------------------------------------------

def _verify_scalar_i32(f: h5py.File) -> None:
    ds = f["scalar_i32"]
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (), f"shape: {ds.shape}"
    assert int(ds[()]) == 42, f"value: {ds[()]}"


def _verify_contiguous_1d_f64(f: h5py.File) -> None:
    ds = f["array_1d_f64"]
    expected = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    assert ds.dtype == np.dtype("float64"), f"dtype: {ds.dtype}"
    assert ds.shape == (4,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_contiguous_2d_i32(f: h5py.File) -> None:
    ds = f["array_2d_i32"]
    expected = np.arange(12, dtype=np.int32).reshape(3, 4)
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (3, 4), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values mismatch:\n{ds[:]}\nvs\n{expected}"


def _verify_contiguous_3d_f64(f: h5py.File) -> None:
    ds = f["array_3d_f64"]
    expected = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    assert ds.dtype == np.dtype("float64"), f"dtype: {ds.dtype}"
    assert ds.shape == (2, 3, 4), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values mismatch"


def _verify_chunked_1d_i32_v1(f: h5py.File) -> None:
    ds = f["chunked_1d_i32"]
    expected = np.arange(12, dtype=np.int32)
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (12,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_chunked_2d_f64_v1(f: h5py.File) -> None:
    ds = f["chunked_2d_f64"]
    expected = np.arange(24, dtype=np.float64).reshape(4, 6)
    assert ds.dtype == np.dtype("float64"), f"dtype: {ds.dtype}"
    assert ds.shape == (4, 6), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values mismatch"


def _verify_chunked_1d_i32_v4(f: h5py.File) -> None:
    ds = f["chunked_1d_i32_v4"]
    expected = np.arange(8, dtype=np.int32)
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (8,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_deflate_levels(f: h5py.File) -> None:
    for name, level in (("stored", 0), ("compressed", 4)):
        ds = f[name]
        assert ds.shape == (100,) and ds.chunks == (64,)
        assert ds.compression == "gzip" and ds.compression_opts == level
        assert ds.id.get_create_plist().get_nfilters() == 1
        assert ds[:].tobytes() == bytes(800)
        size = 0
        for offset in (0, 64):
            mask, stored = ds.id.read_direct_chunk((offset,))
            assert mask == 0 and zlib.decompress(stored) == bytes(512)
            size += len(stored)
        assert ds.id.get_storage_size() == size
        if level == 0:
            assert size > 1024
        else:
            assert 0 < size < 800


def _verify_deflate_chunked_1d_i32(f: h5py.File) -> None:
    ds = f["deflate_1d_i32"]
    expected = np.arange(8, dtype=np.int32)
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (8,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_dataset_with_attr(f: h5py.File) -> None:
    ds = f["dataset_with_attr"]
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (), f"shape: {ds.shape}"
    assert int(ds[()]) == 7, f"dataset value: {ds[()]}"
    assert "answer" in ds.attrs, f"attribute 'answer' missing; attrs={list(ds.attrs)}"
    attr_val = int(ds.attrs["answer"])
    assert attr_val == 99, f"attribute 'answer' value: {attr_val}"
    # The count comes from the attribute info message, and not from the attributes.
    assert len(ds.attrs) == 1, f"number of attributes: {len(ds.attrs)}"


def _verify_group_nested_dataset(f: h5py.File) -> None:
    assert "grp" in f, f"group 'grp' missing; root keys={list(f.keys())}"
    grp = f["grp"]
    assert "nested_value" in grp, (
        f"dataset 'grp/nested_value' missing; grp keys={list(grp.keys())}"
    )
    ds = grp["nested_value"]
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (), f"shape: {ds.shape}"
    assert int(ds[()]) == 77, f"value: {ds[()]}"


def _verify_contiguous_1d_u8(f: h5py.File) -> None:
    ds = f["array_1d_u8"]
    expected = np.arange(8, dtype=np.uint8)
    assert ds.dtype == np.dtype("uint8"), f"dtype: {ds.dtype}"
    assert ds.shape == (8,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_contiguous_1d_f32(f: h5py.File) -> None:
    ds = f["array_1d_f32"]
    expected = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert ds.dtype == np.dtype("float32"), f"dtype: {ds.dtype}"
    assert ds.shape == (4,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_contiguous_1d_i16(f: h5py.File) -> None:
    ds = f["array_1d_i16"]
    expected = np.array([-100, 0, 100, 200], dtype=np.int16)
    assert ds.dtype == np.dtype("int16"), f"dtype: {ds.dtype}"
    assert ds.shape == (4,), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values: {ds[:]}"


def _verify_chunked_2d_f64_v4(f: h5py.File) -> None:
    ds = f["chunked_2d_f64_v4"]
    expected = np.arange(24, dtype=np.float64).reshape(4, 6)
    assert ds.dtype == np.dtype("float64"), f"dtype: {ds.dtype}"
    assert ds.shape == (4, 6), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values mismatch"


def _verify_multi_dataset_root(f: h5py.File) -> None:
    assert "ds_a" in f, f"dataset 'ds_a' missing; root keys={list(f.keys())}"
    assert "ds_b" in f, f"dataset 'ds_b' missing; root keys={list(f.keys())}"
    ds_a = f["ds_a"]
    ds_b = f["ds_b"]
    assert ds_a.dtype == np.dtype("int32"), f"ds_a dtype: {ds_a.dtype}"
    assert ds_b.dtype == np.dtype("float64"), f"ds_b dtype: {ds_b.dtype}"
    assert ds_a.shape == (), f"ds_a shape: {ds_a.shape}"
    assert ds_b.shape == (), f"ds_b shape: {ds_b.shape}"
    assert int(ds_a[()]) == 1, f"ds_a value: {ds_a[()]}"
    assert abs(float(ds_b[()]) - 2.5) < 1e-10, f"ds_b value: {ds_b[()]}"


def _verify_deflate_chunked_2d_i32(f: h5py.File) -> None:
    ds = f["deflate_2d_i32"]
    expected = np.arange(24, dtype=np.int32).reshape(3, 8)
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (3, 8), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values mismatch"


# ---------------------------------------------------------------------------
# Extended cases: nested groups, multi-attribute datasets, 3-D chunked
# ---------------------------------------------------------------------------

def _verify_nested_groups_3level(f: h5py.File) -> None:
    """Verify 3-level group nesting: /lvl_a/lvl_b/ds_deep = int32 scalar 123."""
    assert "lvl_a" in f, f"group 'lvl_a' missing; root={list(f.keys())}"
    lvl_a = f["lvl_a"]
    assert "lvl_b" in lvl_a, f"group 'lvl_a/lvl_b' missing; lvl_a={list(lvl_a.keys())}"
    lvl_b = lvl_a["lvl_b"]
    assert "ds_deep" in lvl_b, f"dataset 'ds_deep' missing; lvl_b={list(lvl_b.keys())}"
    ds = lvl_b["ds_deep"]
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (), f"shape: {ds.shape}"
    assert int(ds[()]) == 123, f"value: {ds[()]}"


def _verify_multi_attrs_dataset(f: h5py.File) -> None:
    """Verify a dataset with multiple attributes of different types."""
    assert "multi_attr_ds" in f, f"dataset missing; root={list(f.keys())}"
    ds = f["multi_attr_ds"]
    assert ds.dtype == np.dtype("int32"), f"dtype: {ds.dtype}"
    assert ds.shape == (), f"shape: {ds.shape}"
    assert int(ds[()]) == 5, f"dataset value: {ds[()]}"

    assert "count" in ds.attrs, f"attr 'count' missing; attrs={list(ds.attrs)}"
    assert "scale" in ds.attrs, f"attr 'scale' missing; attrs={list(ds.attrs)}"

    count_val = int(ds.attrs["count"])
    assert count_val == 10, f"count attr: {count_val}"

    scale_val = float(ds.attrs["scale"])
    assert abs(scale_val - 3.14) < 1e-6, f"scale attr: {scale_val}"


def _verify_chunked_3d_f64_v4(f: h5py.File) -> None:
    """Verify a 3-D float64 chunked dataset (v4 layout): (2,3,4) arange(24)."""
    assert "chunked_3d_f64" in f, f"dataset missing; root={list(f.keys())}"
    ds = f["chunked_3d_f64"]
    expected = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    assert ds.dtype == np.dtype("float64"), f"dtype: {ds.dtype}"
    assert ds.shape == (2, 3, 4), f"shape: {ds.shape}"
    assert np.array_equal(ds[:], expected), f"values mismatch:\n{ds[:]}\nvs\n{expected}"


def _verify_int_attr_dataset(f: h5py.File) -> None:
    """Verify a float64 dataset with an int32 attribute 'idx'=7."""
    assert "int_attr_ds" in f, f"dataset missing; root={list(f.keys())}"
    ds = f["int_attr_ds"]
    assert ds.dtype == np.dtype("float64"), f"dtype: {ds.dtype}"
    assert ds.shape == (4,), f"shape: {ds.shape}"

    assert "idx" in ds.attrs, f"attr 'idx' missing; attrs={list(ds.attrs)}"
    idx_val = int(ds.attrs["idx"])
    assert idx_val == 7, f"idx attr: {idx_val}"

    expected = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    assert np.allclose(ds[:], expected), f"values mismatch: {ds[:]}"


def _verify_fixed_string_charsets(f: h5py.File) -> None:
    """Verify the character set that each fixed-length string attribute declares."""
    for name, encoding, text in [("unit", "ascii", "m/s"), ("place", "utf-8", "Zürich")]:
        kind = f.attrs.get_id(name).get_type()
        declared = {h5py.h5t.CSET_ASCII: "ascii", h5py.h5t.CSET_UTF8: "utf-8"}[kind.get_cset()]
        assert declared == encoding, f"{name}: declares {declared}, not {encoding}"
        assert kind.get_strpad() == h5py.h5t.STR_NULLPAD, f"{name}: padding {kind.get_strpad()}"
        stored = f.attrs[name]
        stored = stored.decode(encoding) if isinstance(stored, bytes) else stored
        assert stored == text, f"{name}: {stored!r}, not {text!r}"


def _verify_chunked_in_groups(f: h5py.File) -> None:
    """Verify chunked datasets in groups written by both group writers."""
    expected = np.arange(24, dtype=np.float32).reshape(4, 6)
    for path in ("built/values", "listed/values"):
        ds = f[path]
        assert ds.chunks == (3, 4), f"{path}: chunks {ds.chunks}"
        assert ds.dtype == np.dtype("<f4"), f"{path}: dtype {ds.dtype}"
        assert np.array_equal(ds[:], expected), f"{path}: values {ds[:]}"


def _verify_typed_writes(f: h5py.File) -> None:
    """Verify attributes and arrays that Consus wrote from Rust values."""
    text = h5py.check_string_dtype(f.attrs.get_id("kind").dtype)
    assert (text.encoding, text.length) == ("ascii", 5), f"kind: {text}"
    assert f.attrs["kind"] == b"input", f"kind: {f.attrs['kind']!r}"
    assert f.attrs["axes"].tolist() == [b"x", b"time"], f"axes: {f.attrs['axes']!r}"
    assert f.attrs["steps"].dtype == np.dtype("<u8") and f.attrs["steps"] == 2500
    assert f.attrs["spacing"].dtype == np.dtype("<f4")
    assert f.attrs["spacing"].tolist() == [0.5, 0.25]

    # MATLAB would show a 2 x 3 x 4 array with element (i, j, k) = 100 i + 10 j + k.
    volume = f["fields/volume"]
    i, j, k = np.meshgrid(range(2), range(3), range(4), indexing="ij")
    assert volume.dtype == np.dtype("<f4"), f"dtype: {volume.dtype}"
    assert volume.chunks == (2, 3, 2), f"chunks: {volume.chunks}"
    assert np.array_equal(volume[:].T, 100 * i + 10 * j + k), f"values: {volume[:]}"
    assert volume.attrs["unit"] == b"Pa", f"unit: {volume.attrs['unit']!r}"

    mask = f["mask"]
    assert mask.dtype == np.dtype("<u8") and mask[:].tolist() == [1, 7, 24]
    assert mask.id.get_storage_size() == 24, f"size: {mask.id.get_storage_size()}"
    assert f["empty"].shape == (0, 3), f"empty: {f['empty'].shape}"


def _verify_compact(f: h5py.File) -> None:
    """Verify datasets with their data in the object header."""
    values = np.arange(65531) % 251
    for name, expected in {
        "numbers": np.array([[1.0, -2.0, 3.5], [4.0, 5.0, 6.0]], "<f8"),
        "group/largest": values.astype("u1"),
        "scalar": np.array(7, "<i4"),
        "empty": np.empty((0, 3), "<f8"),
    }.items():
        dataset = f[name]
        assert dataset.id.get_create_plist().get_layout() == h5py.h5d.COMPACT, name
        assert dataset.dtype == expected.dtype, f"{name}: {dataset.dtype}"
        assert np.array_equal(dataset[()], expected), f"{name}: {dataset[()]}"
        size = dataset.id.get_storage_size()
        assert size == expected.nbytes, f"{name}: {size} bytes"
    assert f["numbers"].attrs["unit"] == b"Pa"


# ---------------------------------------------------------------------------
# Case registry
# ---------------------------------------------------------------------------

def _verify_tree(f: h5py.File) -> None:
    """Objects that a tree writer took by path, in two commits."""
    names = []
    f.visit(names.append)
    assert names == ["a", "a/b", "a/b/late", "a/empty", "chunks", "filled", "sparse", "values", "\u00b5"], names
    assert f.id.links.get_info("\u00b5".encode()).cset == h5py.h5t.CSET_UTF8
    assert f.id.links.get_info(b"values").cset == h5py.h5t.CSET_ASCII
    assert f["values"][...].tolist() == [[1.5, 2.5], [3.5, 4.5]]
    assert f["a/b/late"][...].tolist() == [7, 8, 9]
    # Datasets without storage.
    assert f["a/empty"].dtype == "<i4" and f["a/empty"][...].tolist() == [0, 0, 0]
    assert f["sparse"].chunks == (2, 3) and f["sparse"].compression == "gzip"
    assert not f["sparse"][...].any() and f["sparse"].id.get_storage_size() == 0
    assert f["filled"].fillvalue == 9 and f["filled"][...].tolist() == [9, 9]
    for path, name, value in [("/", "level", 1), ("a/b", "level", 2), ("values", "größe", 3)]:
        assert len(f[path].attrs) == 1 and f[path].attrs[name] == value, path
    assert len(f["sparse"].attrs) == 2
    assert f["sparse"].attrs["blob"].tobytes() == b"\x00\x01"
    assert f["sparse"].attrs.get_id("tagged").get_type().get_tag() == b"8 bytes."
    # More chunks than the index of layout version 3 has.
    assert f["chunks"].chunks == (1,)
    assert f["chunks"][...].tolist() == list(range(100))


CASES = {
    "scalar_i32":              _verify_scalar_i32,
    "contiguous_1d_f64":       _verify_contiguous_1d_f64,
    "contiguous_2d_i32":       _verify_contiguous_2d_i32,
    "contiguous_3d_f64":       _verify_contiguous_3d_f64,
    "chunked_1d_i32_v1":       _verify_chunked_1d_i32_v1,
    "chunked_2d_f64_v1":       _verify_chunked_2d_f64_v1,
    "chunked_1d_i32_v4":       _verify_chunked_1d_i32_v4,
    "deflate_levels":          _verify_deflate_levels,
    "deflate_chunked_1d_i32":  _verify_deflate_chunked_1d_i32,
    "dataset_with_attr":       _verify_dataset_with_attr,
    "group_nested_dataset":    _verify_group_nested_dataset,
    "contiguous_1d_u8":        _verify_contiguous_1d_u8,
    "contiguous_1d_f32":       _verify_contiguous_1d_f32,
    "contiguous_1d_i16":       _verify_contiguous_1d_i16,
    "chunked_2d_f64_v4":       _verify_chunked_2d_f64_v4,
    "multi_dataset_root":      _verify_multi_dataset_root,
    "deflate_chunked_2d_i32":  _verify_deflate_chunked_2d_i32,
    "nested_groups_3level":    _verify_nested_groups_3level,
    "multi_attrs_dataset":     _verify_multi_attrs_dataset,
    "chunked_3d_f64_v4":       _verify_chunked_3d_f64_v4,
    "int_attr_dataset":        _verify_int_attr_dataset,
    "fixed_string_charsets":   _verify_fixed_string_charsets,
    "chunked_in_groups":       _verify_chunked_in_groups,
    "typed_writes":            _verify_typed_writes,
    "compact":                 _verify_compact,
    "tree":                    _verify_tree,
}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify a consus-hdf5-written HDF5 file using h5py."
    )
    parser.add_argument("--file", required=True, help="Path to the HDF5 file to verify.")
    parser.add_argument(
        "--case",
        required=True,
        help=f"Verification case name. One of: {sorted(CASES)}",
    )
    args = parser.parse_args()

    if args.case not in CASES:
        print(
            f"Unknown case: {args.case!r}. Known cases: {sorted(CASES)}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        with h5py.File(args.file, "r") as f:
            CASES[args.case](f)
    except AssertionError as exc:
        print(f"FAIL [{args.case}]: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"ERROR [{args.case}]: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"OK: {args.case}")


if __name__ == "__main__":
    main()
