"""An HDMF table whose columns are compressed with gzip, for tests/gzip.rs.

The committed file uses h5py 3.16.0 / HDF5 2.0.0.

Regenerate with `uv run --script tests/data/generate_gzip_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.5"]
# ///
from pathlib import Path

import h5py
import numpy as np

PATH = Path(__file__).parent / "gzip.h5"
GZIP = {"chunks": (32,), "compression": "gzip"}

with h5py.File(PATH, "w") as f:
    f.attrs["data_type"] = "DynamicTable"
    f.attrs["description"] = "compressed"
    f.attrs["colnames"] = np.array(["value"], dtype=h5py.string_dtype())
    f.create_dataset("id", data=np.arange(100, dtype="<i8"), **GZIP)
    f.create_dataset("value", data=np.arange(100) * 0.5, **GZIP)
    f["value"].attrs["description"] = "half of the row"
with h5py.File(PATH) as f:
    assert f["id"].compression == f["value"].compression == "gzip"
