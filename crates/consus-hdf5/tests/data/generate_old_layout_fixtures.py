"""Datasets with data layout messages of version 1 and 2, as HDF5 1.4 and 1.6.0.

No library writes these any more, so libhdf5 writes the file with version 3 and this
script gives each dataset a new object header, with the same messages and another
layout message. It then checks that libhdf5 reads every value back.

`old_layouts.h5` has the groups `v1` and `v2` with the same datasets. The expected
values are in `tests/old_layouts.rs`.

Regenerate with `uv run --script tests/data/generate_old_layout_fixtures.py`.
"""

# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
import struct
from pathlib import Path

import h5py
import numpy as np
from h5py import h5d, h5o, h5p, h5s, h5t

HERE = Path(__file__).parent
CONTINUATION, LAYOUT = 0x10, 0x08
COMPACT, CONTIGUOUS, CHUNKED = 0, 1, 2


def create(group):
    """The datasets, and the values that a reader has to give."""
    # Two chunks extend past the array, and one is never written.
    chunked = np.arange(35, dtype="<i4").reshape(5, 7)
    chunked[4:, 3:6] = -1
    dataset = group.create_dataset(
        "chunked", (5, 7), "<i4", chunks=(2, 3), fillvalue=-1,
        shuffle=True, compression="gzip",
    )  # fmt: skip
    dataset[:4] = chunked[:4]
    dataset[4, :3], dataset[4, 6] = chunked[4, :3], chunked[4, 6]
    values = {
        "contiguous": np.arange(6, dtype=">f8").reshape(2, 3) / 4,
        "scalar": np.array(2.5, "<f4"),
        "unwritten": np.full((2, 2), 1.5, "<f4"),
        "compact": np.array([-3, 0, 70_000], "<i4"),
        "chunked": chunked,
    }
    group["contiguous"] = values["contiguous"]
    group["scalar"] = values["scalar"]
    group.create_dataset("unwritten", (2, 2), "<f4", fillvalue=1.5)
    compact = h5p.create(h5p.DATASET_CREATE)
    compact.set_layout(h5d.COMPACT)
    compact.set_obj_track_times(False)
    space = h5s.create_simple((3,))
    h5d.create(group.id, b"compact", h5t.STD_I32LE, space, compact).write(
        h5s.ALL, h5s.ALL, values["compact"]
    )
    return values


def messages(image, address):
    """Type, flags and data of the messages of a version 1 object header."""
    version, _, _, _, size = struct.unpack_from("<BBHII", image, address)
    assert version == 1
    blocks = [(address + 16, size)]
    for start, length in blocks:
        position, end = start, start + length
        while position < end:
            kind, size, flags = struct.unpack_from("<HHB", image, position)
            data = bytes(image[position + 8 : position + 8 + size])
            position += 8 + size
            if kind == CONTINUATION:
                blocks.append(struct.unpack("<QQ", data))
            else:
                yield kind, flags, data


def old_layout(version, message, dimensions):
    """A version 1 or 2 message for the version 3 `message`."""
    assert message[0] == 3
    kind = message[1]
    if kind == CHUNKED:
        address, count = message[3:11], message[2]
        sizes, data = message[11 : 11 + 4 * count], b""
    elif kind == CONTIGUOUS:
        address, data = message[2:10], b""
    else:
        size = int.from_bytes(message[2:4], "little")
        address, data = b"", struct.pack("<I", size) + message[4 : 4 + size]
    if kind != CHUNKED:
        count = len(dimensions)
        sizes = struct.pack(f"<{count}I", *dimensions)
    message = bytes([version, count, kind, 0, 0, 0, 0, 0]) + address + sizes + data
    return message.ljust((len(message) + 7) // 8 * 8, b"\0")


def replace_header(image, address, version, dimensions):
    """Append an object header with an old layout, and link it for the one there."""
    content, count = b"", 0
    for kind, flags, data in messages(image, address):
        if kind == LAYOUT:
            data = old_layout(version, data, dimensions)
        content += struct.pack("<HHB3x", kind, len(data), flags) + data
        count += 1
    new = len(image)
    image += struct.pack("<BBHII4x", 1, 0, count, 1, len(content)) + content
    # The link: an entry of the symbol table node, after the offset of the name.
    old, links = struct.pack("<Q", address), []
    position = image.find(b"SNOD")
    while position >= 0:
        for entry in range(*struct.unpack_from("<2xH", image, position + 4)):
            at = position + 8 + 40 * entry + 8
            if image[at : at + 8] == old:
                links.append(at)
        position = image.find(b"SNOD", position + 4)
    (link,) = links
    image[link : link + 8] = struct.pack("<Q", new)


def generate(path):
    with h5py.File(path, "w", libver="earliest") as file:
        expected = {name: create(file.create_group(name)) for name in ("v1", "v2")}
        addresses = {
            (group, name): h5o.get_info(file[group][name].id).addr
            for group in expected
            for name in expected[group]
        }
    image = bytearray(path.read_bytes())
    for (group, name), address in addresses.items():
        value = expected[group][name]
        # HDF5 1.4 stored the dimensions of the data and the size of an element.
        dimensions = (*value.shape, value.itemsize)
        replace_header(image, address, int(group[1]), dimensions)
    assert image[8] == 0, "superblock version"
    image[40:48] = struct.pack("<Q", len(image))
    path.write_bytes(image)

    with h5py.File(path) as file:
        for (group, name), address in addresses.items():
            dataset = file[group][name]
            found = h5o.get_info(dataset.id).addr
            (layout,) = (d for k, _, d in messages(image, found) if k == LAYOUT)
            assert found != address and layout[0] == int(group[1])
            np.testing.assert_array_equal(dataset[()], expected[group][name])


if __name__ == "__main__":
    generate(HERE / "old_layouts.h5")
