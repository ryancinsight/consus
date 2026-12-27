"""An NWB file whose datasets are compressed with gzip, for tests/gzip.rs.

The committed file uses h5py 3.16.0 / HDF5 2.0.0. It has the groups and attributes that
the reader looks for, which are not those of PyNWB (issue 304).

Regenerate with `uv run --script tests/data/generate_gzip_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.5"]
# ///
from pathlib import Path

import h5py
import numpy as np

PATH = Path(__file__).parent / "gzip.nwb"
GZIP = {"chunks": (32,), "compression": "gzip", "shuffle": True}

with h5py.File(PATH, "w") as f:
    f.attrs["neurodata_type_def"] = "NWBFile"
    f.attrs["nwb_version"] = "2.7.0"
    series = f.create_group("acquisition/lfp")
    series.attrs["neurodata_type_def"] = "TimeSeries"
    series.create_dataset("data", data=np.arange(100) * 0.5, **GZIP)
    series.create_dataset("timestamps", data=np.arange(100) * 0.25, **GZIP)
    f.create_dataset("Units/spike_times", data=np.arange(100) * 0.125, **GZIP)
with h5py.File(PATH) as f:
    for name in ("acquisition/lfp/data", "acquisition/lfp/timestamps", "Units/spike_times"):
        assert f[name].compression == "gzip"
