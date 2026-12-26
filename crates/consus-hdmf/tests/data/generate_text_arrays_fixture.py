"""An HDMF table whose text attributes are arrays, for tests/text_arrays.rs.

The committed file uses h5py 3.16.0 / HDF5 2.0.0. Each text attribute that has one
value is a variable-length string of shape (1,), and the description of the column
`b` has two.

Regenerate with
`uv run --script tests/data/generate_text_arrays_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
from pathlib import Path

import h5py
import numpy as np

PATH = Path(__file__).parent / "text_arrays.h5"


def text(target, name, *values):
    target.attrs.create(name, np.array(values, dtype=object), dtype=h5py.string_dtype())


with h5py.File(PATH, "w", libver="v110") as f:
    text(f, "data_type", "DynamicTable")
    text(f, "description", "d")
    text(f, "colnames", "a", "b")
    f["id"] = np.arange(2, dtype="<i8")
    f["a"] = np.array([1.5, 2.5])
    text(f["a"], "description", "first")
    text(f["a"], "unit", "seconds")
    f["b"] = np.array([3, 4], dtype="<i4")
    text(f["b"], "description", "second", "ignored")
with h5py.File(PATH) as f:
    assert f.attrs["data_type"].shape == (1,) and f.attrs["description"].tolist() == ["d"]
    assert f["a"].attrs["unit"].tolist() == ["seconds"]
