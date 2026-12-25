"""Generate the user-block regression fixtures with h5py.

The committed fixtures use h5py 3.16.0 / HDF5 2.0.0. Each has a user block, so
its superblock is not at byte 0 and every stored address counts from the
superblock. `user_block_v0.h5` has a 512-byte block, a version 0 superblock,
symbol-table groups, and a version 1 chunk B-tree. `user_block_v3.h5` has a
4096-byte block, a version 3 superblock, and a fixed-array chunk index.
"""

from pathlib import Path

import h5py
import numpy as np


def main():
    here = Path(__file__).parent
    for name, size, libver in (
        ("user_block_v0.h5", 512, "earliest"),
        ("user_block_v3.h5", 4096, "latest"),
    ):
        path = here / name
        with h5py.File(path, "w", libver=libver, userblock_size=size) as file:
            file.create_dataset("values", data=np.array([17, -23, 42], dtype="<i4"))
            file.create_dataset("chunked", data=np.arange(6, dtype="<i2"), chunks=(3,))
            group = file.create_group("group")
            group["names"] = np.array(["α", "", "終"], dtype=h5py.string_dtype("utf-8"))
            group.attrs["unit"] = "mm"
        with open(path, "r+b") as file:
            file.write(b"application data".ljust(size, b"."))


if __name__ == "__main__":
    main()
