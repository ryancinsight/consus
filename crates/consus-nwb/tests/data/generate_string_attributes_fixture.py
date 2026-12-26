"""libhdf5 fixture for tests/string_attributes.rs.

The committed file uses h5py 3.16.0 / HDF5 2.0.0. It has the root attributes of
an NWB file as PyNWB writes them: Python strings, which h5py stores with a
variable-length type.

Regenerate with
`uv run --script tests/data/generate_string_attributes_fixture.py`.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0"]
# ///
from pathlib import Path

import h5py

with h5py.File(Path(__file__).parent / "string_attributes.nwb", "w") as f:
    f.attrs["namespace"] = "core"
    f.attrs["neurodata_type"] = "NWBFile"
    f.attrs["nwb_version"] = "2.7.0"
    f.attrs["object_id"] = "0b2a7a3e-6e2c-4b1d-9a39-5f0c4f1d2e61"
