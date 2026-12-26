"""libhdf5 fixture with soft links, for tests/soft_links.rs.

The committed file uses h5py 3.16.0 / HDF5 2.0.0. It has a dimension scale `x`, a
variable `t` on it, a soft link to `t`, and one to nothing. The groups are version
1, which h5py writes by default.

Regenerate with `uv run --script tests/data/generate_soft_links_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
from pathlib import Path

import h5py
import numpy as np

with h5py.File(Path(__file__).parent / "soft_links.nc", "w") as f:
    f["x"] = np.arange(3, dtype="<f4")
    f["x"].make_scale("x")
    f["t"] = np.arange(3, dtype="<i4")
    f["t"].dims[0].attach_scale(f["x"])
    f["again"] = h5py.SoftLink("/t")
    f["gone"] = h5py.SoftLink("/nowhere")
