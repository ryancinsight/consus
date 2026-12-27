"""compare_hdf5.py — HDF5 compatibility tests between h5py and consus.

Tests
-----
1.  h5py writes f64 scalar → consus reads (dtype, shape, value)
2.  h5py writes i32 1-D array → consus reads
3.  h5py writes f32 2-D array → consus reads
4.  consus writes f32 1-D → h5py reads (dtype, shape, values)
5.  consus writes i32 1-D → h5py reads
6.  consus writes chunked f64 → h5py reads
7.  consus writes gzip-compressed f32 → h5py reads
8.  h5py writes chunked gzip i32 → consus reads
9.  h5py writes multiple datasets → consus lists root group
10. consus roundtrip: write → read, verify byte-exact values
11. h5py writes attributes → consus reads their bytes, and the text of strings
12. h5py writes files with 2-, 4-, and 8-byte offsets and lengths → consus reads
13. h5py writes text that is not UTF-8 → consus reads its bytes
14. h5py writes an attribute over the limit → consus reads the others
15. text that is not UTF-8 takes no more time than other text
16. consus and h5py read the compact datasets of each other
17. filters require chunks and gzip compresses the stored bytes
"""

import io
import itertools
import struct
import sys
import tempfile
import time
import zlib

import h5py
import numpy as np

import consus


PASS = "\u2713"
FAIL = "\u2717"

_results: list[tuple[str, bool, str]] = []


def check(label: str, ok: bool, detail: str = "") -> None:
    _results.append((label, ok, detail))
    symbol = PASS if ok else FAIL
    line = f"  {symbol} {label}"
    if detail:
        line += f": {detail}"
    print(line)


def _h5py_to_bytes(tmp: tempfile.SpooledTemporaryFile) -> bytes:
    tmp.seek(0)
    return tmp.read()


# ---------------------------------------------------------------------------
# Test 1: h5py writes f64 scalar → consus reads
# ---------------------------------------------------------------------------
def test_h5py_f64_scalar_to_consus() -> None:
    label = "h5py writes f64 scalar → consus reads"
    try:
        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f.create_dataset("x", data=np.float64(3.14))
        raw = buf.getvalue()

        hf = consus.Hdf5File.open_path(raw)
        info = hf.dataset_at("x")
        data = hf.read_dataset("x")

        shape_ok = info.shape == []
        dtype_ok = info.dtype == "<f8"
        val = struct.unpack("<d", data)[0]
        val_ok = abs(val - 3.14) < 1e-12
        check(label, shape_ok and dtype_ok and val_ok,
              f"shape={info.shape} dtype={info.dtype} val={val:.6f}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 2: h5py writes i32 1-D array → consus reads
# ---------------------------------------------------------------------------
def test_h5py_i32_1d_to_consus() -> None:
    label = "h5py writes i32 1-D → consus reads"
    try:
        arr = np.array([10, 20, 30, 40], dtype=np.int32)
        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f.create_dataset("arr", data=arr)
        raw = buf.getvalue()

        hf = consus.Hdf5File.open_path(raw)
        info = hf.dataset_at("arr")
        data = hf.read_dataset("arr")

        shape_ok = info.shape == [4]
        dtype_ok = "<i4" in info.dtype
        vals = list(struct.unpack("<4i", data))
        vals_ok = vals == [10, 20, 30, 40]
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={info.shape} dtype={info.dtype} vals={vals}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 3: h5py writes f32 2-D array → consus reads
# ---------------------------------------------------------------------------
def test_h5py_f32_2d_to_consus() -> None:
    label = "h5py writes f32 2-D → consus reads"
    try:
        arr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f.create_dataset("mat", data=arr)
        raw = buf.getvalue()

        hf = consus.Hdf5File.open_path(raw)
        info = hf.dataset_at("mat")
        data = hf.read_dataset("mat")

        shape_ok = info.shape == [3, 2]
        dtype_ok = "<f4" in info.dtype
        vals = list(struct.unpack("<6f", data))
        expected = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        vals_ok = all(abs(a - b) < 1e-6 for a, b in zip(vals, expected))
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={info.shape} dtype={info.dtype}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 4: consus writes f32 1-D → h5py reads
# ---------------------------------------------------------------------------
def test_consus_f32_1d_to_h5py() -> None:
    label = "consus writes f32 1-D → h5py reads"
    try:
        vals = [1.5, 2.5, 3.5, 4.5]
        raw_data = struct.pack("<4f", *vals)
        fb = consus.FileBuilder()
        fb.add_dataset("ds", "<f4", [4], raw_data)
        hdf5_bytes = fb.finish()

        buf = io.BytesIO(bytes(hdf5_bytes))
        with h5py.File(buf, "r") as f:
            arr = f["ds"][:]

        shape_ok = list(arr.shape) == [4]
        dtype_ok = arr.dtype == np.float32
        vals_ok = np.allclose(arr, vals)
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={list(arr.shape)} dtype={arr.dtype}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 5: consus writes i32 2-D → h5py reads
# ---------------------------------------------------------------------------
def test_consus_i32_2d_to_h5py() -> None:
    label = "consus writes i32 2-D → h5py reads"
    try:
        vals = [1, 2, 3, 4, 5, 6]
        raw_data = struct.pack("<6i", *vals)
        fb = consus.FileBuilder()
        fb.add_dataset("m", "<i4", [2, 3], raw_data)
        hdf5_bytes = fb.finish()

        buf = io.BytesIO(bytes(hdf5_bytes))
        with h5py.File(buf, "r") as f:
            arr = f["m"][:]

        shape_ok = list(arr.shape) == [2, 3]
        dtype_ok = arr.dtype == np.int32
        vals_ok = arr.flatten().tolist() == vals
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={list(arr.shape)} dtype={arr.dtype}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 6: consus writes chunked f64 → h5py reads
# ---------------------------------------------------------------------------
def test_consus_chunked_f64_to_h5py() -> None:
    label = "consus writes chunked f64 → h5py reads"
    try:
        n = 8
        vals = [float(i) * 0.5 for i in range(n)]
        raw_data = struct.pack(f"<{n}d", *vals)
        fb = consus.FileBuilder()
        fb.add_dataset("chunked", "<f8", [n], raw_data,
                       layout="chunked", chunk_dims=[4])
        hdf5_bytes = fb.finish()

        buf = io.BytesIO(bytes(hdf5_bytes))
        with h5py.File(buf, "r") as f:
            arr = f["chunked"][:]

        shape_ok = list(arr.shape) == [n]
        dtype_ok = arr.dtype == np.float64
        vals_ok = np.allclose(arr, vals)
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={list(arr.shape)} chunks={arr.chunks if hasattr(arr, 'chunks') else 'n/a'}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 7: consus writes gzip-compressed f32 → h5py reads
# ---------------------------------------------------------------------------
def test_consus_gzip_f32_to_h5py() -> None:
    label = "consus writes gzip f32 → h5py reads"
    try:
        n = 16
        vals = [float(i) for i in range(n)]
        raw_data = struct.pack(f"<{n}f", *vals)
        fb = consus.FileBuilder()
        fb.add_dataset("compressed", "<f4", [n], raw_data,
                       layout="chunked", chunk_dims=[8], compression="gzip")
        hdf5_bytes = fb.finish()

        buf = io.BytesIO(bytes(hdf5_bytes))
        with h5py.File(buf, "r") as f:
            arr = f["compressed"][:]

        shape_ok = list(arr.shape) == [n]
        dtype_ok = arr.dtype == np.float32
        vals_ok = np.allclose(arr, vals)
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={list(arr.shape)} dtype={arr.dtype}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 8: h5py writes chunked gzip i32 → consus reads
# ---------------------------------------------------------------------------
def test_h5py_chunked_gzip_to_consus() -> None:
    label = "h5py writes chunked gzip i32 → consus reads"
    try:
        arr = np.arange(20, dtype=np.int32)
        buf = io.BytesIO()
        with h5py.File(buf, "w") as f:
            f.create_dataset("data", data=arr, chunks=(10,), compression="gzip",
                             compression_opts=6)
        raw = buf.getvalue()

        hf = consus.Hdf5File.open_path(raw)
        info = hf.dataset_at("data")
        data = hf.read_dataset("data")

        shape_ok = info.shape == [20]
        dtype_ok = "<i4" in info.dtype
        vals = list(struct.unpack("<20i", data))
        vals_ok = vals == list(range(20))
        check(label, shape_ok and dtype_ok and vals_ok,
              f"shape={info.shape} dtype={info.dtype}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 9: h5py writes multiple datasets → consus lists root group
# ---------------------------------------------------------------------------
def test_h5py_multi_dataset_list() -> None:
    label = "h5py writes multiple datasets → consus lists all"
    try:
        buf = io.BytesIO()
        names = ["alpha", "beta", "gamma"]
        with h5py.File(buf, "w") as f:
            for i, name in enumerate(names):
                f.create_dataset(name, data=np.float32(i))
        raw = buf.getvalue()

        hf = consus.Hdf5File.open_path(raw)
        listed = sorted(hf.list_root_group())
        expected = sorted(names)
        check(label, listed == expected, f"listed={listed}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 10: consus roundtrip write → read, byte-exact values
# ---------------------------------------------------------------------------
def test_consus_roundtrip_byte_exact() -> None:
    label = "consus roundtrip write → read (byte-exact)"
    try:
        n = 12
        vals = [float(i) * 1.1 for i in range(n)]
        raw_data = struct.pack(f"<{n}d", *vals)
        fb = consus.FileBuilder()
        fb.add_dataset("rt", "<f8", [n], raw_data)
        hdf5_bytes = fb.finish()

        hf = consus.Hdf5File.open_path(bytes(hdf5_bytes))
        read_back = hf.read_dataset("rt")
        check(label, read_back == raw_data,
              f"n={n} bytes_match={read_back == raw_data}")
    except Exception as exc:
        check(label, False, str(exc))


# ---------------------------------------------------------------------------
# Test 11: h5py writes attributes → consus reads
# ---------------------------------------------------------------------------
def test_h5py_attributes_to_consus() -> None:
    values = {
        "flag": np.uint8(1),
        "three": np.arange(3, dtype="u1"),
        "fixed": np.bytes_("hello"),
        "empty": h5py.Empty("<f4"),
    }
    for libver in ("earliest", "latest"):
        buf = io.BytesIO()
        with h5py.File(buf, "w", libver=libver) as f:
            f["null"] = h5py.Empty("<f4")
            for name, value in values.items():
                f["null"].attrs[name] = value
            f["null"].attrs["text"] = "\u00b5m"
            f["null"].attrs["words"] = np.array(["a", "", "bc"], dtype=object)
        hf = consus.Hdf5File.open_path(buf.getvalue())
        found = hf.attributes_at("null")
        assert found == {
            "flag": b"\1",
            "three": b"\0\1\2",
            "fixed": b"hello",
            "empty": b"",
            "text": "\u00b5m".encode(),
            "words": b"a\0\0bc",
        }
        assert hf.dataset_at("null").shape is None
        assert hf.read_dataset("null") == b""
    check("h5py writes attributes → consus reads their values", True)


# ---------------------------------------------------------------------------
# Test 12: h5py writes files with other offsets and lengths → consus reads
# ---------------------------------------------------------------------------
def test_h5py_small_offsets_to_consus() -> None:
    for sizes in itertools.product((2, 4, 8), repeat=2):
        creation = h5py.h5p.create(h5py.h5p.FILE_CREATE)
        creation.set_sizes(*sizes)
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/small.h5"
            file = h5py.h5f.create(path.encode(), h5py.h5f.ACC_TRUNC, fcpl=creation)
            with h5py.File(file) as f:
                f["values"] = np.arange(12, dtype="<i4").reshape(3, 4)
                # Never written, so without storage.
                f.create_dataset("late", (3,), "<i4", fillvalue=9)
            with open(path, "rb") as f:
                hf = consus.Hdf5File.open_path(f.read())
        assert hf.dataset_at("values").shape == [3, 4]
        assert hf.read_dataset("values") == struct.pack("<12i", *range(12))
        assert hf.read_dataset("late") == struct.pack("<3i", 9, 9, 9)
    check("h5py writes other offsets and lengths → consus reads", True)


# ---------------------------------------------------------------------------
# Test 13: h5py writes text that is not UTF-8 → consus reads its bytes
# ---------------------------------------------------------------------------
def test_h5py_latin1_text_to_consus() -> None:
    texts = [b"caf\xe9", b"", b"plain"]
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        f.attrs["one"] = np.array(texts[0], dtype=h5py.string_dtype("ascii"))
        f.attrs["three"] = np.array(texts, dtype=h5py.string_dtype("ascii"))
        f.attrs["fixed"] = np.bytes_(texts[0])
    with h5py.File(buf) as f:
        # h5py has a surrogate for the byte.
        assert f.attrs["one"].encode("utf-8", "surrogateescape") == texts[0]
    found = consus.Hdf5File.open_path(buf.getvalue()).attributes_at("/")
    assert found == {"one": texts[0], "three": b"\0".join(texts), "fixed": texts[0]}
    check("h5py writes text that is not UTF-8 → consus reads its bytes", True)


# ---------------------------------------------------------------------------
# Test 14: h5py writes an attribute over the limit → consus reads the others
# ---------------------------------------------------------------------------
def test_h5py_large_attribute_to_consus() -> None:
    data = np.arange(200_000, dtype="<u4")
    text = "y" * 200_000
    buf = io.BytesIO()
    with h5py.File(buf, "w", libver="latest") as f:
        f.attrs["before"] = np.uint8(1)
        f.attrs["data"] = data
        f.attrs["text"] = text
        f.attrs["words"] = np.array(["a", "b"], dtype=object)
    limited = consus.Hdf5File.open_path(buf.getvalue(), max_alloc_bytes=100_000)
    others = {"before": b"\1", "words": b"a\0b"}
    assert limited.attributes_at("/") == {"data": None, "text": None} | others
    full = {"data": data.tobytes(), "text": text.encode()} | others
    for limit in (None, 1 << 20):
        hf = consus.Hdf5File.open_path(buf.getvalue(), max_alloc_bytes=limit)
        assert hf.attributes_at("/") == full
    check("h5py writes a large attribute → consus reads the others", True)


# ---------------------------------------------------------------------------
# Test 15: text that is not UTF-8 takes no more time than other text
# ---------------------------------------------------------------------------
def test_h5py_latin1_text_takes_linear_time() -> None:
    count = 2_000
    creation = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
    creation.set_attr_phase_change(0, 0)  # Dense, as there are many.
    buf = io.BytesIO()
    with h5py.File(buf, "w", libver="latest") as f:
        group = h5py.Group(h5py.h5g.create(f.id, b"g", gcpl=creation))
        for index in range(count):
            group.attrs.create(f"k{index:05}", b"x", dtype=h5py.string_dtype("ascii"))
    data = buf.getvalue()

    # Move all strings to one collection with 65535 objects of a megabyte.
    end = len(data) + -len(data) % 8
    moved, start = data, data.find(b"GCOL")
    while start >= 0:
        old = struct.pack("<IQ", 1, start)
        moved = moved.replace(old, struct.pack("<IQ", 1, end))
        start = data.find(b"GCOL", start + 1)

    def attributes(text: bytes) -> tuple[dict[str, bytes | None], float]:
        objects = b"".join(
            struct.pack("<HHIQ8s", index, 1, 0, 1, text) for index in range(1, 65536)
        )
        header = struct.pack("<4sB3xQ", b"GCOL", 1, 32 + len(objects))
        file = moved.ljust(end, b"\0") + header + objects + bytes(16)
        hf = consus.Hdf5File.open_path(file)
        times = []
        # Not `process_time`, which only ticks every 16 ms on Windows. A busy
        # machine can slow a few reads in a row, but not all of these.
        for _ in range(30):
            before = time.perf_counter()
            found = hf.attributes_at("g")
            times.append(time.perf_counter() - before)
        return found, min(times)

    names = [f"k{index:05}" for index in range(count)]
    ascii_text, ascii_time = attributes(b"x")
    latin1_text, latin1_time = attributes(b"\xe9")
    assert ascii_text == dict.fromkeys(names, b"x")
    assert latin1_text == dict.fromkeys(names, b"\xe9")
    # Reading the collection again for each attribute takes 800 times as long.
    detail = f"{latin1_time * 1e3:.1f} ms, {ascii_time * 1e3:.1f} ms for ASCII"
    assert latin1_time < 10 * ascii_time, detail
    check("text that is not UTF-8 takes no more time than other text", True, detail)


# ---------------------------------------------------------------------------
# Test 16: compact datasets, with their data in the object header
# ---------------------------------------------------------------------------
def test_compact_datasets_both_ways() -> None:
    values = np.array([1, -2, 3], "<i4")
    fb = consus.FileBuilder()
    fb.add_dataset("ds", "<i4", [3], values.tobytes(), layout="compact")
    with h5py.File(io.BytesIO(bytes(fb.finish())), "r") as f:
        assert f["ds"].id.get_create_plist().get_layout() == h5py.h5d.COMPACT
        assert f["ds"][:].tolist() == values.tolist()

    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple((3,))
        h5py.h5d.create(f.id, b"ds", h5py.h5t.STD_I32LE, space, plist)
        f["ds"][:] = values
    hf = consus.Hdf5File.open_path(buf.getvalue())
    assert hf.dataset_at("ds").layout == "compact"
    assert hf.read_dataset("ds") == values.tobytes()
    check("compact datasets are read and written", True)


def test_filters_require_chunks() -> None:
    raw = bytes(800)
    fb = consus.FileBuilder()
    for options in ({}, {"layout": "contiguous", "chunk_dims": [100]},
                    {"layout": "compact"}):
        for codec in ("gzip", "deflate"):
            try:
                fb.add_dataset("gz", "<f8", [100], raw, compression=codec, **options)
            except ValueError as error:
                assert "chunked layout" in str(error)
            else:
                raise AssertionError(f"accepted {options} with {codec}")
    fb.add_dataset("plain", "<f8", [100], raw)
    fb.add_dataset("gz", "<f8", [100], raw, layout="chunked",
                   chunk_dims=[50], compression="gzip")
    with h5py.File(io.BytesIO(fb.finish()), "r") as f:
        assert set(f) == {"plain", "gz"}
        plain = f["plain"]
        assert plain.chunks is None and plain.compression is None
        assert plain.id.get_create_plist().get_nfilters() == 0
        assert plain.id.get_storage_size() == len(raw)
        assert plain[:].tobytes() == raw
        gz = f["gz"]
        assert gz.chunks == (50,) and gz.compression == "gzip"
        assert gz.compression_opts == 6
        assert 0 < gz.id.get_storage_size() < len(raw)
        assert gz[:].tobytes() == raw
        for offset in (0, 50):
            mask, stored = gz.id.read_direct_chunk((offset,))
            assert mask == 0 and zlib.decompress(stored) == bytes(400)
    check("compression requires chunked storage", True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main() -> None:
    print("compare_hdf5.py \u2014 HDF5 compatibility tests\n")
    test_h5py_f64_scalar_to_consus()
    test_h5py_i32_1d_to_consus()
    test_h5py_f32_2d_to_consus()
    test_consus_f32_1d_to_h5py()
    test_consus_i32_2d_to_h5py()
    test_consus_chunked_f64_to_h5py()
    test_consus_gzip_f32_to_h5py()
    test_h5py_chunked_gzip_to_consus()
    test_h5py_multi_dataset_list()
    test_consus_roundtrip_byte_exact()
    test_h5py_attributes_to_consus()
    test_h5py_small_offsets_to_consus()
    test_h5py_latin1_text_to_consus()
    test_h5py_large_attribute_to_consus()
    test_h5py_latin1_text_takes_linear_time()
    test_compact_datasets_both_ways()
    test_filters_require_chunks()

    total = len(_results)
    passed = sum(1 for _, ok, _ in _results if ok)
    print(f"\n{passed}/{total} passed")
    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
