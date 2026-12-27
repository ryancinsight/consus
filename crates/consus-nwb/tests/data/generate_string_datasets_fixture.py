"""Variable-length text in every layout, for `tests/string_datasets.rs`.

The committed fixture uses h5py 3.16.0 / HDF5 2.0.0. The datasets have the same
strings, and `sparse` has a chunk that was never written.

Regenerate with
`uv run --script tests/data/generate_string_datasets_fixture.py`.
"""

# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
from pathlib import Path

import h5py
import numpy as np
from h5py import h5d, h5p, h5s

TEXTS = ["CA1", "", "Gyrus dentatus, \u03b1 cells", "CA3"]


def main():
    text = h5py.string_dtype("utf-8")
    values = np.array(TEXTS, dtype=text)
    path = Path(__file__).with_name("string_datasets.nwb")
    with h5py.File(path, "w") as file:
        file.create_dataset("contiguous", data=values)
        file.create_dataset("chunked", data=values, chunks=(3,))
        file.create_dataset("sparse", (4,), text, chunks=(2,))[:2] = values[:2]
        layout = h5p.create(h5p.DATASET_CREATE)
        layout.set_layout(h5d.COMPACT)
        layout.set_obj_track_times(False)
        kind = file["contiguous"].id.get_type()
        h5d.create(file.id, b"compact", kind, h5s.create_simple((4,)), layout)
        file["compact"][:] = values
        for name in file:
            expected = [*TEXTS[:2], "", ""] if name == "sparse" else TEXTS
            assert file[name].asstr()[:].tolist() == expected, name


if __name__ == "__main__":
    main()
