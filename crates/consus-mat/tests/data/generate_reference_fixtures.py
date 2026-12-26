"""Generate the reference fixtures of tests/reference_files.rs.

The committed files use scipy 1.18.1 and h5py 3.16.0 / HDF5 2.0.0. Run this
script from any directory to write them again beside it.
"""

import struct
from pathlib import Path

import h5py
import numpy as np
import scipy.io
import scipy.sparse


def v5_struct_array():
    """A 2x2 struct array with three fields of three classes."""
    array = np.empty((2, 2), dtype=[("num", "O"), ("txt", "O"), ("flag", "O")])
    for column in range(2):
        for row in range(2):
            index = row + 2 * column
            array[row, column] = (
                np.float64(10 + index),
                "abcd"[index] * (index + 1),
                np.array([[index % 2 == 0]]),
            )
    return array


def sparse_matrices():
    dense = np.array([[0, 1], [2, 0], [0, 3]])
    return {
        "logical": scipy.sparse.csc_matrix(dense != 0),
        "int8": scipy.sparse.csc_matrix(-dense.astype("i1")),
        "single": scipy.sparse.csc_matrix(dense.astype("f4") / 2),
        "int64": scipy.sparse.csc_matrix(dense.astype("i8")),
        "complex": scipy.sparse.csc_matrix(dense * (1 + 2j)),
        "empty": scipy.sparse.csc_matrix((3, 2)),
    }


def put(parent, name, matlab_class, data, **options):
    dataset = parent.create_dataset(name, data=data, **options)
    dataset.attrs["MATLAB_class"] = np.bytes_(matlab_class)
    return dataset


def supported_arrays(file):
    put(file, "d", "double", np.arange(6.0).reshape(2, 3).T)
    units = np.frombuffer("hi \U0001f600".encode("utf-16-le"), "<u2")
    put(file, "c", "char", units.reshape(-1, 1))
    integers = np.arange(48, dtype="<i4").reshape(8, 6)
    put(file, "z", "int32", integers, chunks=(4, 6), compression="gzip")
    group = file.create_group("s")
    group.attrs["MATLAB_class"] = np.bytes_("struct")
    put(group, "a", "double", np.array([[7.5]]))


def soft_links(file):
    """Links that MATLAB does not write, beside arrays that it does."""
    put(file, "d", "double", np.array([[1.0, 2.0]]))
    file["again"] = h5py.SoftLink("/d")
    file["gone"] = h5py.SoftLink("/nowhere")
    group = file.create_group("s")
    group.attrs["MATLAB_class"] = np.bytes_("struct")
    put(group, "a", "double", np.array([[7.5]]))
    group["b"] = h5py.SoftLink("/nowhere")


def empty_array(file):
    """zeros(0,3): the dataset holds the dimensions."""
    dataset = put(file, "e", "double", np.array([0, 3], "<u8"))
    dataset.attrs["MATLAB_empty"] = np.uint8(1)


def struct_array(file):
    """struct('x', {1, 2}): the field holds object references."""
    group = file.create_group("s")
    group.attrs["MATLAB_class"] = np.bytes_("struct")
    elements = [
        put(file, f"#refs#/{name}", "double", np.array([[value]]))
        for name, value in (("a", 1.0), ("b", 2.0))
    ]
    references = np.array([[element.ref] for element in elements], h5py.ref_dtype)
    group.create_dataset("x", data=references)


def sparse_matrix(file):
    """sparse([0 1; 2 0; 0 0]): a group of the three CSC vectors."""
    group = file.create_group("s")
    group.attrs["MATLAB_class"] = np.bytes_("double")
    group.attrs["MATLAB_sparse"] = np.uint64(3)
    group["data"] = np.array([2.0, 1.0])
    group["ir"] = np.array([1, 0], "<u8")
    group["jc"] = np.array([0, 1, 2], "<u8")


def group_cycle(file):
    """A struct group with a field that is the group itself."""
    group = file.create_group("s")
    group.attrs["MATLAB_class"] = np.bytes_("struct")
    group["self"] = group


def shared_groups(file):
    """Forty groups in a chain, each with two links to the next: 2^40 paths."""
    groups = [file.create_group("s")]
    for _ in range(39):
        groups.append(file.create_group(None))
    for outer, inner in zip(groups, groups[1:]):
        outer["a"] = inner
        outer["b"] = inner
    for group in groups:
        group.attrs["MATLAB_class"] = np.bytes_("struct")


def unwritten_array(file):
    """An array whose elements were never written, so it has only a fill value."""
    dataset = file.create_dataset("n", (3, 2), "<f8", fillvalue=9)
    dataset.attrs["MATLAB_class"] = np.bytes_("double")


def null_array(file):
    """A dataset without elements or dimensions, which MATLAB does not write."""
    put(file, "n", "double", h5py.Empty("<f8"))


def create_v73(path, libver, size):
    """Create a file with a user block, and offsets and lengths of `size` bytes."""
    if size == 8:
        return h5py.File(path, "w", libver=libver, userblock_size=512)
    creation = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    creation.set_userblock(512)
    creation.set_sizes(size, size)
    path = str(path).encode()
    return h5py.File(h5py.h5f.create(path, h5py.h5f.ACC_TRUNC, fcpl=creation))


def write_v73(path, contents, libver="earliest", size=8):
    """An HDF5 file as MATLAB lays it out: a 512-byte user block that starts
    with the MAT header, and arrays with their dimensions reversed."""
    with create_v73(path, libver, size) as file:
        contents(file)
    text = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Thu Dec 24 00:00:00 2026"
    header = text.ljust(116) + bytes(8) + struct.pack("<H", 0x0200) + b"IM"
    with open(path, "r+b") as file:
        file.write(header)


def main():
    here = Path(__file__).parent
    scipy.io.savemat(here / "struct_array_v5.mat", {"st": v5_struct_array()})
    scipy.io.savemat(here / "sparse_v5.mat", sparse_matrices())
    scipy.io.savemat(
        here / "text_v4.mat",
        {"str": "hello", "chm": np.array(["ab", "cd"]), "num": np.array([[-3, 300]], "i2")},
        format="4",
    )
    scipy.io.savemat(
        here / "text_v5.mat",
        {
            "smile": "a\U0001f600",
            "rows": np.array(["\U0001f600a", "bc"]),
            "pages": np.array([["\U0001f600a", "bc"], ["d\U0001f601", "\U0001f602f"]]),
            "bmp": "h\u00e9\u4e2d",
        },
    )
    write_v73(here / "user_block_v73.mat", supported_arrays)
    write_v73(here / "empty_v73.mat", empty_array)
    write_v73(here / "struct_array_v73.mat", struct_array)
    write_v73(here / "sparse_v73.mat", sparse_matrix)
    write_v73(here / "group_cycle_v73.mat", group_cycle, "latest")
    write_v73(here / "shared_groups_v73.mat", shared_groups, "latest")
    write_v73(here / "unwritten_v73.mat", unwritten_array, size=4)
    write_v73(here / "null_v73.mat", null_array)
    write_v73(here / "soft_links_v73.mat", soft_links)

    # The values that reference_files.rs asserts, as the reference reader has them.
    for name in ("struct_array_v5", "sparse_v5", "text_v4", "text_v5"):
        loaded = scipy.io.loadmat(here / f"{name}.mat")
        print({k: v for k, v in loaded.items() if not k.startswith("__")})


if __name__ == "__main__":
    main()
