"""A netCDF-4 file with a variable that is compressed with gzip, for tests/gzip.rs.

The committed file uses netCDF4 1.7.6.

Regenerate with `uv run --script tests/data/generate_gzip_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["netCDF4==1.7.6", "numpy==2.5.5"]
# ///
from pathlib import Path

import netCDF4
import numpy as np

PATH = Path(__file__).parent / "gzip.nc"

with netCDF4.Dataset(PATH, "w", format="NETCDF4") as f:
    f.createDimension("x", 100)
    value = f.createVariable("value", "<f8", ("x",), compression="zlib", chunksizes=(32,))
    value[:] = np.arange(100) * 0.5
with netCDF4.Dataset(PATH) as f:
    assert f["value"].filters()["zlib"]
