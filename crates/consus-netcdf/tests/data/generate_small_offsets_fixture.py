"""libhdf5 fixture with offsets and lengths of 4 bytes, for tests/small_offsets.rs.

The committed file uses h5py 3.16.0 / HDF5 2.0.0. It has a dimension scale `x`, a
variable `late` on it that was defined and never written, with fill value 9, and
the string attributes that netCDF4-python writes, of variable length. The group
`inner` has no attribute, and a variable `v` with one.

Regenerate with
`uv run --script tests/data/generate_small_offsets_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
from pathlib import Path

import h5py
import numpy as np

PATH = Path(__file__).parent / "small_offsets.nc"

creation = h5py.h5p.create(h5py.h5p.FILE_CREATE)
creation.set_sizes(4, 4)
with h5py.File(h5py.h5f.create(str(PATH).encode(), h5py.h5f.ACC_TRUNC, fcpl=creation)) as f:
    f.attrs["title"] = "small"
    f["x"] = np.arange(3, dtype="<f4")
    f["x"].make_scale("x")
    late = f.create_dataset("late", (3,), "<i4", fillvalue=9)
    late.attrs["units"] = "m"
    late.attrs["flags"] = np.array(["good", "bad"], dtype=object)
    late.dims[0].attach_scale(f["x"])
    f["inner/v"] = np.int32(1)
    f["inner/v"].attrs["units"] = "s"
with h5py.File(PATH) as f:
    assert f["late"][:].tolist() == [9] * 3 and f["late"].id.get_offset() is None
