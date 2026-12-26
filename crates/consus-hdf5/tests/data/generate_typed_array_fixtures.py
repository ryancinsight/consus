"""Independent libhdf5 fixtures for typed reads and path lookup.

The committed fixtures use h5py 3.16.0 / HDF5 2.0.0. They have the same objects:

- `typed_arrays_earliest.h5`: version 1 groups, with symbol tables, but `other`;
- `typed_arrays_latest.h5`: version 2 groups, with link messages.

`tests/typed_arrays.rs` has the expected values in Rust and does not read them
from here. `volume` is what MATLAB and k-Wave write for a 2 x 3 x 4 array: the
dimensions are reversed, and element (i, j, k) is 100 i + 10 j + k.

Regenerate with `uv run --script tests/data/generate_typed_array_fixtures.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).parent


def write(path, libver):
    with h5py.File(path, "w", libver=libver) as file:
        numbers = file.create_group("numbers")
        for name, values in {
            "i1": np.array([-128, 0, 127], "i1"),
            "u1": np.array([0, 1, 255], "u1"),
            "i2": np.array([-32768, -1, 32767], "<i2"),
            "u2": np.array([0, 1, 65535], ">u2"),
            "i4": np.array([-(2**31), -1, 2**31 - 1], ">i4"),
            "u4": np.array([0, 1, 2**32 - 1], "<u4"),
            "i8": np.array([-(2**53), 0, 2**53], "<i8"),
            "u8": np.array([0, 1, 2**53], ">u8"),
            "f4": np.array([-0.0, 0.1, np.inf], "<f4"),
            "f8": np.array([-0.0, 0.1, 2.0**60], ">f8"),
            "f2": np.array([0.5], "<f2"),
            "flags": np.array([True, False, True]),
            "past_f8": np.array([1, 2**53 + 1], "<i8"),
            "past_i8": np.array([1, 2**63], "<u8"),
        }.items():
            numbers[name] = values

        i, j, k = np.meshgrid(range(2), range(3), range(4), indexing="ij")
        volume = (100 * i + 10 * j + k).astype("<f4")
        file.create_dataset("volume", data=volume.T, chunks=(3, 2, 2))
        file.create_dataset("steps", data=np.full((1, 1, 1), 2500, "<u8"))
        file.create_dataset("none", shape=(0, 3), dtype="<f8")
        file.create_dataset("unwritten", shape=(2, 2), dtype="<f4", fillvalue=1.5)
        file.create_dataset("text", data=np.array([b"a", b"bc"], "S2"))

        file["alias"] = h5py.SoftLink("/numbers/u1")
        numbers["up"] = h5py.SoftLink("/volume")
        file["dangling"] = h5py.SoftLink("/nowhere")
        file["cycle"] = h5py.SoftLink("/cycle")
        # HDF5 has no external links in version 1 groups, so this one is version 2.
        file.create_group("other")["data"] = h5py.ExternalLink("other.h5", "/data")


if __name__ == "__main__":
    write(HERE / "typed_arrays_earliest.h5", "earliest")
    write(HERE / "typed_arrays_latest.h5", "latest")
