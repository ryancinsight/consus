"""Independent libhdf5 fixtures for every chunk index and fill-value case.

The committed fixtures use h5py 3.16.0 / HDF5 2.0.0. They have the same datasets
and differ in the format version:

- `chunk_index_earliest.h5`: layout version 3, a version 1 B-tree for all, with
  version 1 object headers and a 512-byte user block;
- `chunk_index_v110.h5`: layout version 4, with the five indexes of HDF5 1.10;
- `chunk_index_latest.h5`: layout version 5 for the filtered datasets.

Element `i` in row-major order is `3 i - 7`, in the type of the dataset, unless
`tests/chunk_index.rs` says otherwise. That test has the expected values in Rust
and does not read them from here.

Regenerate with `uv run --script tests/data/generate_chunk_index_fixtures.py`.
`--layouts` prints the layout messages in the tests of `dataset/layout.rs`. Pass
the directory that the tests wrote with CONSUS_CHUNK_OUTPUT to check in h5py what
Consus writes.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
import ctypes
import sys
import zlib
from pathlib import Path

import h5py
import numpy as np
from h5py import h5d, h5p

V110 = ("v110", "v110")
ALL = {"compression": "gzip", "shuffle": True, "fletcher32": True}
HERE = Path(__file__).parent


def ramp(shape, dtype):
    return (3 * np.arange(np.prod(shape)) - 7).astype(dtype).reshape(shape)


def early():
    plist = h5p.create(h5p.DATASET_CREATE)
    plist.set_alloc_time(h5d.ALLOC_TIME_EARLY)
    return plist


def partial_chunks_unfiltered():
    """Set H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS, which h5py does not wrap."""
    libraries = {
        line.split()[-1] for line in open("/proc/self/maps") if "libhdf5-" in line
    }
    library = ctypes.CDLL(libraries.pop())
    plist = h5p.create(h5p.DATASET_CREATE)
    plist.set_chunk((4,))
    library.H5Pset_chunk_opts.argtypes = [ctypes.c_int64, ctypes.c_uint]
    if library.H5Pset_chunk_opts(plist.id, 2) < 0:
        raise RuntimeError("H5Pset_chunk_opts")
    return plist


def fill(out):
    def add(name, shape, dtype, chunks, maxshape=None, values=None, **options):
        if values is None:
            values = ramp(shape, dtype)
        return out.create_dataset(
            name, data=values, dtype=dtype, chunks=chunks, maxshape=maxshape,
            track_times=False, **options,
        )

    def empty(name, shape, dtype, **options):
        return out.create_dataset(name, shape, dtype, track_times=False, **options)

    # One chunk.
    add("single", (3, 5), "<i2", (3, 5))
    add("single_filtered", (3, 5), "<i4", (3, 5), **ALL)
    # Fixed dimensions: an array without and with filters, over the maximum
    # extent, and with partial chunks on every axis.
    add("implicit", (3, 5), "<i2", (2, 2), maxshape=(4, 7), dcpl=early())
    add("fixed", (3, 5, 7), ">i2", (2, 2, 4))
    add("fixed_4d", (3, 4, 3, 5), "<f8", (2, 3, 2, 4), **ALL)
    add("fixed_max", (3, 7), "<i4", (2, 3), maxshape=(5, 13), compression="gzip")
    # Odd number of bytes under the checksum.
    add("odd", (10,), "u1", (7,), fletcher32=True)
    add("ones", (9,), "u1", (3,), values=np.full(9, 255), fletcher32=True)
    # 2500 chunks, in three pages of which the second is not initialised.
    pages = empty("pages", (2500,), "u1", chunks=(1,), fillvalue=9)
    pages[1000:1010] = np.arange(10)
    pages[2499] = 200
    pages = empty("pages_filtered", (2500,), "u1", chunks=(1,), fillvalue=9,
                  fletcher32=True)
    pages[1023] = 1
    pages[2048] = 2
    # One unlimited dimension. The array numbers the chunks along it last.
    add("grow", (3, 70), "u1", (2, 1), maxshape=(None, 70))
    add("grow_middle", (3, 5, 4), "<i4", (2, 2, 3), maxshape=(6, None, 9), **ALL)
    # Elements in the index block, in data blocks of the index block and of a
    # super block, and in the second page of a data block with two pages.
    far = empty("grow_pages", (133_000,), "u1", chunks=(1,), maxshape=(None,), fillvalue=9)
    for i in (0, 3, 4, 19, 20, 500, 132_999):
        far[i] = i % 256
    # Several unlimited dimensions.
    add("tree", (13, 9), "<i2", (1, 2), maxshape=(None, None))
    add("tree_filtered", (3, 4, 5), "<i4", (2, 3, 2), maxshape=(None,) * 3, **ALL)
    # Rank 32, the largest. A leaf has 7 records of 264 bytes, so 72 chunks take
    # two levels of internal nodes.
    add("tree_deep", (9, 8) + (1,) * 30, "u1", (1,) * 32, maxshape=(None,) * 32)

    # Filters that a chunk skipped: all of them, and then shuffle and checksum.
    masked = add("masked", (6,), "<i2", (3,), values=np.zeros(6), **ALL)
    masked.id.write_direct_chunk((0,), np.array([1, 2, 3], "<i2").tobytes(), 0b111)
    body = zlib.compress(np.array([4, 5, 6], "<i2").tobytes())
    masked.id.write_direct_chunk((3,), body, 0b101)
    # The last chunk extends past the dataset, and is stored without filters.
    add("partial_unfiltered", (6,), "<i2", (4,), compression="gzip",
        dcpl=partial_chunks_unfiltered())

    # Storage that was never allocated, whole and in part.
    empty("late", (4,), "<i4", fillvalue=9)
    empty("late_zero", (4,), "<i4")
    empty("late_never", (4,), "<i4", fillvalue=9, fill_time="never")
    empty("late_chunks", (6,), "<i4", chunks=(3,), fillvalue=5)
    empty("late_grow", (6,), "<i4", chunks=(3,), maxshape=(None,), fillvalue=5)
    empty("late_tree", (2, 3), "<i4", chunks=(2, 2), maxshape=(None, None), fillvalue=5)
    empty("no_elements", (0, 3), "<i4", chunks=(2, 2), maxshape=(None, 3))
    record = np.dtype([("a", "<i4"), ("b", "<f8")])
    empty("late_compound", (4,), record, chunks=(2,), fillvalue=np.array((7, 2.5), record))
    sparse = empty("sparse", (10,), "<i4", chunks=(4,), fillvalue=-7)
    sparse[0:3] = [1, 2, 3]
    sparse = empty("sparse_nan", (5, 3), "<f8", chunks=(2, 2), fillvalue=np.nan,
                   compression="gzip")
    sparse[4, 2] = 1.5
    sparse = empty("sparse_tree", (5, 5), "<i2", chunks=(2, 2), maxshape=(None, None),
                   fillvalue=-7)
    sparse[2, 2] = 6
    sparse = empty("sparse_never", (4,), "<i2", chunks=(2,), fillvalue=-7,
                   fill_time="never")
    sparse[2:] = [3, 4]
    # Chunks removed and chunks added by a change of the extent.
    resized = add("resized", (6, 6), "<i2", (2, 3), maxshape=(None, 9), fillvalue=-7,
                  compression="gzip")
    resized.resize((3, 4))
    resized.resize((5, 7))
    empty("external", (4,), "<i4", external=[("other.bin", 0, 16)])


def generate():
    for name, libver, block in [
        ("earliest", "earliest", 512), ("v110", V110, 0), ("latest", "latest", 0),
    ]:
        path = HERE / f"chunk_index_{name}.h5"
        with h5py.File(path, "w", libver=libver, userblock_size=block) as out:
            fill(out)
    # Link and attribute names in B-trees of depth 2. A tree of depth 1 has at
    # most 1149 links or 569 attributes.
    with h5py.File(HERE / "name_index.h5", "w", libver="latest") as out:
        for i in range(1150):
            out[f"{i:04}"] = h5py.SoftLink("x")
        for i in range(570):
            out.attrs[f"{i:03}"] = np.uint8(i % 256)


def layouts():
    """Print the layout message of a 4 by 5 dataset for each index."""
    fixed, tree = (4, 5), (None, None)
    for libver, chunks, maxshape, plist, options in [
        (V110, (4, 5), fixed, None, {}),
        (V110, (4, 5), fixed, None, {"compression": "gzip"}),
        (V110, (3, 2), fixed, early(), {}),
        (V110, (3, 2), fixed, None, {}),
        (V110, (3, 2), (None, 5), None, {}),
        (V110, (3, 2), tree, None, {}),
        ("latest", (4, 5), fixed, None, {"compression": "gzip"}),
        ("latest", (3, 2), tree, None, {"compression": "gzip"}),
    ]:
        with h5py.File("x", "w", libver=libver, driver="core", backing_store=False) as out:
            data = out.create_dataset("d", fixed, "<i4", chunks=chunks, maxshape=maxshape,
                                      track_times=False, dcpl=plist, **options)
            data[...] = 1
            out.flush()
            image = out.id.get_file_image()
            start = h5py.h5o.get_info(data.id).addr
        # A version 2 object header without times, then type, size(2), flags.
        flags = image[start + 5]
        width = 1 << (flags & 3)
        position = start + 6 + (16 if flags & 32 else 0) + width
        while image[position] != 8:
            position += 4 + int.from_bytes(image[position + 1:position + 3], "little")
        size = int.from_bytes(image[position + 1:position + 3], "little")
        print(image[position + 4:position + 4 + size].hex(" "))


def verify(folder):
    paths = sorted(folder.glob("*.h5"))
    if not paths:
        raise SystemExit(f"no files in {folder}")
    for path in paths:
        with h5py.File(path, "r+") as source:
            data = source["values"]
            expected = ramp(data.shape, data.dtype)
            np.testing.assert_array_equal(data[...], expected, err_msg=path.name)
            # An unlimited dataset has to grow in place.
            if None in data.maxshape:
                data.resize([n + 40 if limit is None else n
                             for n, limit in zip(data.shape, data.maxshape)])
                data[...] = ramp(data.shape, data.dtype)
        with h5py.File(path) as source:
            data = source["values"]
            np.testing.assert_array_equal(data[...], ramp(data.shape, data.dtype))
    print(f"{len(paths)} files")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate()
    elif sys.argv[1] == "--layouts":
        layouts()
    else:
        verify(Path(sys.argv[1]))
