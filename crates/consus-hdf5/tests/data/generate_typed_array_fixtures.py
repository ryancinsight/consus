"""Independent libhdf5 fixtures for typed reads and path lookup.

The committed fixtures use h5py 3.16.0 / HDF5 2.0.0. They have the same objects:

- `typed_arrays_earliest.h5`: version 1 groups, with symbol tables, but `other`;
- `typed_arrays_latest.h5`: version 2 groups, with link messages.

`link_bomb.h5` has 40 soft links in version 1 groups, where each leads twice to the
next and the last to the root group. To follow the first takes 2^40 links.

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
from h5py import h5d, h5s, h5t

HERE = Path(__file__).parent


def packed(group, name, kind, precision, offset, values):
    """Numbers with fewer bits than their elements, which libhdf5 converts."""
    stored = kind.copy()
    stored.set_precision(precision)
    stored.set_offset(offset)
    space = h5s.create_simple((len(values),))
    dataset = h5d.create(group.id, name.encode(), stored, space)
    dataset.write(h5s.ALL, h5s.ALL, np.array(values, "<i4"))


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

        padded = file.create_group("padded")
        packed(padded, "i24", h5t.STD_I32LE, 24, 0, [-1, -(2**23), 7])
        packed(padded, "u12", h5t.STD_U16LE, 12, 4, [1, 5, 4095])
        biased = h5t.IEEE_F32LE.copy()
        biased.set_ebias(100)
        single = h5d.create(padded.id, b"bias", biased, h5s.create_simple((2,)))
        single.write(h5s.ALL, h5s.ALL, np.array([1.0, -3.5], "<f4"))
        base = h5t.STD_I32LE.copy()
        base.set_precision(24)
        flags = h5t.enum_create(base)
        flags.enum_insert(b"OFF", 0)
        flags.enum_insert(b"ON", -1)
        h5d.create(padded.id, b"enum", flags, h5s.create_simple((2,)))

        i, j, k = np.meshgrid(range(2), range(3), range(4), indexing="ij")
        volume = (100 * i + 10 * j + k).astype("<f4")
        file.create_dataset("volume", data=volume.T, chunks=(3, 2, 2))
        file.create_dataset("steps", data=np.full((1, 1, 1), 2500, "<u8"))
        file.create_dataset("none", shape=(0, 3), dtype="<f8")
        file.create_dataset("unwritten", shape=(2, 2), dtype="<f4", fillvalue=1.5)
        for name, dtype in {"sparse_le": "<f4", "sparse_be": ">f4"}.items():
            sparse = file.create_dataset(
                name, (5,), dtype, chunks=(2,), fillvalue=1.5, compression="gzip"
            )
            sparse[2:4] = [3.25, -4.0]
        file.create_dataset("text", data=np.array([b"a", b"bc"], "S2"))

        ragged = file.create_dataset("ragged", (2,), h5py.vlen_dtype("<i4"))
        ragged[0], ragged[1] = [1, 2], [3]

        file["alias"] = h5py.SoftLink("/numbers/u1")
        numbers["up"] = h5py.SoftLink("/volume")
        numbers["same"] = h5py.SoftLink("./u1")
        numbers["here"] = h5py.SoftLink(".")
        file["dangling"] = h5py.SoftLink("/nowhere")
        file["cycle"] = h5py.SoftLink("/cycle")
        # HDF5 has no external links in version 1 groups, so this one is version 2.
        file.create_group("other")["data"] = h5py.ExternalLink("other.h5", "/data")


def write_link_bomb(path):
    with h5py.File(path, "w", libver="earliest") as file:
        for level in range(39):
            file[f"l{level:02}"] = h5py.SoftLink(f"l{level + 1:02}/l{level + 1:02}")
        file["l39"] = h5py.SoftLink("/")


if __name__ == "__main__":
    write(HERE / "typed_arrays_earliest.h5", "earliest")
    write(HERE / "typed_arrays_latest.h5", "latest")
    write_link_bomb(HERE / "link_bomb.h5")
