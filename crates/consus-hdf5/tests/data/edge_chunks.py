"""Independent libhdf5 fixtures for the Rust edge-chunk regressions.

Regenerate with uv run --script tests/data/edge_chunks.py. Pass the directory
written by the tests with CONSUS_EDGE_OUTPUT to check the reverse direction.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.5"]
# ///
import sys
from pathlib import Path

import h5py
import numpy as np


def generate():
    for name, version in [("tree", "earliest"), ("array", ("v110", "v110"))]:
        path = Path(__file__).with_name(f"edge_{name}.h5")
        with h5py.File(path, "w", libver=version, track_times=False) as out:
            for key, shape, chunk, dtype in [
                ("plane", (5, 5), (4, 4), "<i4"),
                ("volume", (3, 5, 7), (2, 2, 4), ">i2"),
                ("line", (10,), (4,), "u1"),
            ]:
                values = np.arange(1, np.prod(shape) + 1, dtype=dtype).reshape(shape)
                out.create_dataset(key, data=values, chunks=chunk, fillvalue=117,
                                   track_times=False)
                out.create_dataset(key + "_deflate", data=values, chunks=chunk,
                                   compression="gzip", shuffle=True, track_times=False)


def verify(folder):
    for name in ["tree", "array", "deflate"]:
        with h5py.File(folder / f"{name}.h5") as source:
            d = source["values"]
            expected = np.arange(1, 26, dtype="<i4").reshape(5, 5)
            np.testing.assert_array_equal(d[...], expected)
            if d.chunks != (4, 4) or d.id.get_num_chunks() != 4:
                raise ValueError(f"Unexpected chunk grid for {name}")
            if name != "deflate":
                padded = np.pad(expected, ((0, 3), (0, 3)), constant_values=-37)
                for i, j in [(0, 0), (0, 4), (4, 0), (4, 4)]:
                    _, raw = d.id.read_direct_chunk((i, j))
                    np.testing.assert_array_equal(np.frombuffer(raw, "<i4").reshape(4, 4),
                                                  padded[i:i+4, j:j+4])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate()
    else:
        verify(Path(sys.argv[1]))
