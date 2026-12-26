"""libhdf5 fixtures for attributes, datatypes, shared messages, heaps, and sizes.

The committed fixtures use h5py 3.16.0 / HDF5 2.0.0. The script reads each file
back with h5py. `tests/metadata.rs` has the expected values in Rust and does not
read them from here.

Regenerate with `uv run --script tests/data/generate_metadata_fixtures.py`.

metadata_{earliest,v110,latest}.h5
    The same objects for each `libver`. `/attributes` has 24 attributes, which
    are header messages in the first file and dense storage in the others.
dense_attributes.h5
    480 attributes, whose name index has three levels, and one of 5000 bytes,
    which the fractal heap stores as a huge object.
huge_links.h5, huge_links_direct.h5
    Dense links with names of 4100 bytes. In the second file offsets have 2
    bytes and lengths 4, so a heap ID holds the address and size of the object.
shared_messages.h5
    A file with shared-message indexes for every type that can be shared.
fractal_heaps.h5
    Heaps that no HDF5 function for applications can create: libhdf5's own
    `H5HF_create` is called with a starting row count of 3 in an indirect root
    block and small blocks, and with IDs of 40 bytes.
heap_collections.h5
    60 attributes of 200 characters, whose strings are in several collections of
    the global heap.
legacy_messages.h5
    A version 1 compound with an array member, and a version 1 reference to a
    committed datatype. libhdf5 2.0 reads both and writes neither, so the script
    edits a file.
sizes_<offsets><lengths>_v<superblock>.h5
    Files with offsets and lengths of 2, 4, or 8 bytes. libhdf5 cannot read dense
    storage back that it wrote with lengths of 2 bytes, so those have none.
"""
# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
import ctypes
import io
import os
import struct
from pathlib import Path

import h5py
import numpy as np

EARLIEST, V18, V110, LATEST = (
    h5py.h5f.LIBVER_EARLIEST,
    h5py.h5f.LIBVER_V18,
    h5py.h5f.LIBVER_V110,
    h5py.h5f.LIBVER_LATEST,
)
LIBRARY = ctypes.CDLL(
    {line.split()[-1] for line in open("/proc/self/maps") if "libhdf5-" in line}.pop()
)


def function(name, result, *arguments):
    found = getattr(LIBRARY, name)
    found.restype, found.argtypes = result, arguments
    return found


def create(name, low, high, *, sizes=None, istore_k=None, shared=()):
    """Create a file. `shared` has the message-type flags of each index."""
    fcpl = h5py.h5p.create(h5py.h5p.FILE_CREATE)
    if sizes:
        fcpl.set_sizes(*sizes)
    if istore_k:
        assert function("H5Pset_istore_k", ctypes.c_int, ctypes.c_int64, ctypes.c_uint)(
            fcpl.id, istore_k
        ) >= 0
    if shared:
        uint = ctypes.c_uint
        count = function("H5Pset_shared_mesg_nindexes", ctypes.c_int, ctypes.c_int64, uint)
        index = function(
            "H5Pset_shared_mesg_index", ctypes.c_int, ctypes.c_int64, uint, uint, uint
        )
        assert count(fcpl.id, len(shared)) >= 0
        for number, flags in enumerate(shared):
            assert index(fcpl.id, number, flags, 1) >= 0
    fapl = h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    fapl.set_libver_bounds(low, high)
    return h5py.File(
        h5py.h5f.create(name.encode(), h5py.h5f.ACC_TRUNC, fcpl=fcpl, fapl=fapl)
    )


def dense_group(parent, name):
    """A group that stores links and attributes densely from the first one."""
    gcpl = h5py.h5p.create(h5py.h5p.GROUP_CREATE)
    uint = ctypes.c_uint
    phase = function("H5Pset_link_phase_change", ctypes.c_int, ctypes.c_int64, uint, uint)
    assert phase(gcpl.id, 0, 0) >= 0
    gcpl.set_attr_phase_change(0, 0)
    lcpl = h5py.h5p.create(h5py.h5p.LINK_CREATE)
    return h5py.Group(h5py.h5g.create(parent.id, name.encode(), lcpl=lcpl, gcpl=gcpl))


COMPOUND = np.dtype([("a", "<i4"), ("d", "<f4", (2,))])
NESTED = np.dtype([("a", "<i2"), ("b", [("c", "u1"), ("d", ">f4", (2, 3))]), ("e", "<i8")])


def fill_attributes(target, file):
    """The attributes of `/attributes`."""
    ascii_text = h5py.string_dtype("ascii")
    target.attrs["bool"] = np.bool_(True)
    target.attrs.create("enum", [0, 1], dtype=h5py.enum_dtype({"NO": 0, "YES": 1}, "i1"))
    target.attrs["byte"] = np.uint8(200)
    target.attrs["bytes"] = np.arange(3, dtype="u1")
    target.attrs["fixed"] = np.bytes_("hello")
    target.attrs["fixed_array"] = np.array([b"ab", b"c"], dtype="S3")
    target.attrs["big_endian"] = np.array([[1.5, -2.0], [0.25, 8.0]], dtype=">f8")
    target.attrs["text"] = "hello"
    target.attrs.create("text_ascii", "ascii", dtype=ascii_text)
    target.attrs["text_empty"] = ""
    target.attrs["text_utf8"] = "\u00b5m \u03a9"
    target.attrs["text_array"] = np.array(["a", "bcd", "", "\u7d42"], dtype=object)
    target.attrs["null"] = h5py.Empty("<f4")
    target.attrs["null_text"] = h5py.Empty(h5py.string_dtype())
    target.attrs["null_fixed"] = h5py.Empty("S4")
    target.attrs.create("committed", np.arange(3, dtype="<i4"), dtype=file["type_i4"])
    target.attrs.create("committed_text", "named", dtype=file["type_text"])
    record = np.array((7, (0.5, 1.5)), dtype=COMPOUND)
    target.attrs.create("committed_compound", record, dtype=file["type_compound"])
    target.attrs["reference"] = file["plain"].ref
    for number in range(5):
        target.attrs[f"more_{number}"] = np.int16(number - 2)


def metadata(name, low, high):
    with create(name, low, high) as f:
        f["type_i4"] = np.dtype("<i4")
        f["type_compound"] = COMPOUND
        f["type_text"] = h5py.string_dtype()
        f["plain"] = np.array([(1, 2.0)], dtype=[("a", "<i4"), ("d", "<f4")])
        f["array_member"] = np.array([(1, [1, 2]), (-3, [4, 5])], dtype=COMPOUND)
        f["nested"] = np.zeros((1,), dtype=NESTED)
        f["null"] = h5py.Empty("<f4")
        f["null_text"] = h5py.Empty(h5py.string_dtype())
        f["scalar"] = np.float32(1.25)
        f.create_dataset("uses_type", data=[1, 2, 3], dtype=f["type_i4"])
        f.create_dataset(
            "uses_type_chunked", data=[4, 5, 6], dtype=f["type_i4"], chunks=(2,)
        )
        f.create_dataset(
            "uses_compound", data=np.array([(5, [6, 7])], dtype=COMPOUND), dtype=f["type_compound"]
        )
        f["uses_type"].attrs["unit"] = "mm"
        fill_attributes(f.create_group("attributes"), f)
    with h5py.File(name, "r") as f:
        attributes = f["attributes"].attrs
        assert len(attributes) == 24
        assert attributes["text_utf8"] == "\u00b5m \u03a9"
        assert list(attributes["text_array"]) == ["a", "bcd", "", "\u7d42"]
        assert attributes["null"].dtype == np.dtype("<f4")
        assert f["array_member"].dtype == COMPOUND and f["nested"].dtype == NESTED
        assert f["uses_type"][:].tolist() == [1, 2, 3]


def dense_attributes(name):
    with create(name, V110, V110) as f:
        g = f.create_group("many")
        for number in range(480):
            g.attrs[f"a{number:03}"] = np.arange(number % 3, dtype="<i2") + number
        g.attrs["huge"] = np.arange(5000, dtype="<u2").astype("u1")
    with h5py.File(name, "r") as f:
        attributes = f["many"].attrs
        assert len(attributes) == 481 and len(attributes["huge"]) == 5000


def huge_links(name, sizes, count, length):
    with create(name, V18, V110, sizes=sizes) as f:
        f["target"] = np.int8(5)
        g = dense_group(f, "g")
        for number in range(count):
            letter = chr(ord("a") + number)
            g[letter * length] = h5py.SoftLink("/target")
        g["short"] = h5py.SoftLink("/target")
    with h5py.File(name, "r") as f:
        assert len(f["g"]) == count + 1 and f["g/" + "a" * length][()] == 5


def shared_messages(name):
    # Dataspace, datatype, and then fill value, filter pipeline, and attribute.
    with create(name, V18, V110, shared=(0x2, 0x8, 0x20 | 0x800 | 0x1000)) as f:
        for number in range(3):
            d = f.create_dataset(f"plain_{number}", data=np.arange(5, dtype="<i4") + number)
            d.attrs["numbers"] = np.array([1, 2, 3], dtype="<i2")
            d.attrs["text"] = "hello"
            f.create_dataset(f"scalar_{number}", data=np.int16(3 + number))
            f.create_dataset(
                f"chunked_{number}",
                data=np.arange(6, dtype="<i4") * number,
                chunks=(4,),
                compression="gzip",
            )
            f.create_dataset(f"late_{number}", (4,), "<i4", fillvalue=-9)
            f.create_dataset(f"null_{number}", data=h5py.Empty("<i4"))
            g = dense_group(f, f"dense_{number}")
            for index in range(10):
                g.attrs[f"shared {index}"] = np.array([index, index * 7], dtype="<u4")
            g.attrs["huge"] = np.full(5000, 3, dtype="u1")
        # The object header has a reference to each attribute.
        g = f.create_group("compact")
        g.attrs["small"] = np.int16(1)
        g.attrs["huge"] = np.full(5001, 4, dtype="u1")
    with h5py.File(name, "r") as f:
        assert f["compact"].attrs["huge"].shape == (5001,)
        for number in range(3):
            assert f[f"plain_{number}"][:].tolist() == list(range(number, number + 5))
            assert f[f"plain_{number}"].attrs["text"] == "hello"
            assert f[f"chunked_{number}"][:].tolist() == [i * number for i in range(6)]
            assert f[f"late_{number}"][:].tolist() == [-9] * 4
            assert f[f"null_{number}"].shape is None
            assert f[f"dense_{number}"].attrs["shared 9"].tolist() == [9, 63]


class Table(ctypes.Structure):
    """`H5HF_dtable_cparam_t`."""

    _fields_ = [
        ("width", ctypes.c_uint),
        ("start_block_size", ctypes.c_size_t),
        ("max_direct_size", ctypes.c_size_t),
        ("max_index", ctypes.c_uint),
        ("start_root_rows", ctypes.c_uint),
    ]


class HeapParameters(ctypes.Structure):
    """`H5HF_create_t`, with an empty filter pipeline."""

    _fields_ = [
        ("managed", Table),
        ("checksum_dblocks", ctypes.c_bool),
        ("max_man_size", ctypes.c_uint32),
        ("id_len", ctypes.c_uint16),
        ("pline", ctypes.c_ubyte * 512),
    ]


def heap_object(number, length):
    return bytes((number * 7 + k) % 251 for k in range(length))


def write_heap(f, name, table, largest, id_length, lengths):
    """Write a fractal heap, and its address and IDs as attributes of `name`."""
    pointer, size = ctypes.c_void_p, ctypes.c_size_t
    file = function("H5VL_object", pointer, ctypes.c_int64)(f.id.id)
    node = ctypes.create_string_buffer(8192)
    assert function("H5CX_push", ctypes.c_int, pointer)(node) >= 0
    parameters = HeapParameters()
    parameters.managed = table
    parameters.checksum_dblocks = True
    parameters.max_man_size = largest
    parameters.id_len = id_length
    heap = function("H5HF_create", pointer, pointer, pointer)(file, ctypes.byref(parameters))
    assert heap
    address = ctypes.c_uint64()
    get = function("H5HF_get_heap_addr", ctypes.c_int, pointer, pointer)
    assert get(heap, ctypes.byref(address)) >= 0
    insert = function("H5HF_insert", ctypes.c_int, pointer, size, pointer, pointer)
    read = function("H5HF_read", ctypes.c_int, pointer, pointer, pointer)
    ids = []
    for number, length in enumerate(lengths):
        identifier = ctypes.create_string_buffer(id_length)
        assert insert(heap, length, heap_object(number, length), identifier) >= 0
        ids.append(identifier.raw)
    for number, length in enumerate(lengths):
        out = ctypes.create_string_buffer(length)
        assert read(heap, ids[number], out) >= 0
        assert out.raw == heap_object(number, length)
    assert function("H5HF_close", ctypes.c_int, pointer)(heap) >= 0
    assert function("H5CX_pop", ctypes.c_int, ctypes.c_bool)(True) >= 0
    d = f.create_dataset(
        name, data=np.frombuffer(b"".join(ids), dtype="u1").reshape(-1, id_length)
    )
    d.attrs["address"] = address.value
    d.attrs["lengths"] = np.array(lengths, dtype="<u8")


def fractal_heaps(name):
    with create(name, V110, V110) as f:
        f.create_dataset("first", data=np.arange(3))
        # The root block starts with 3 rows and grows to 10, of which the last 7
        # point to indirect blocks. Objects of 5 bytes are tiny, and those of
        # 150 are huge.
        write_heap(f, "rows", Table(2, 64, 128, 16, 3), 100, 8, [30, 40, 90, 5, 150] * 12)
        # The defaults of libhdf5 for links, in blocks that end up direct.
        write_heap(f, "root", Table(4, 512, 65536, 32, 1), 4096, 7, [30, 100, 6, 1, 4096])
        # An ID holds a tiny object of 38 bytes or the address and length of a
        # huge one.
        write_heap(f, "long", Table(4, 512, 1024, 16, 1), 256, 40, [39, 38, 17, 16, 1, 300])


def legacy_messages(name):
    with h5py.File(name, "w", libver="earliest") as f:
        f["type"] = np.dtype("<i2")
        kind = np.dtype({"names": ["a", "d", "e"], "formats": ["<i4", "<f4", "<u2"],
                         "offsets": [0, 4, 28], "itemsize": 30})
        data = np.zeros(1, dtype="S30")
        data[0] = struct.pack("<i6fH", 1, 2, 3, 4, 5, 6, 7, 8)
        f.create_dataset("array", data=data.view(kind))
        d = f.create_dataset("shared", data=[1, 2, 3, 4], dtype=f["type"])
        d.attrs["x"] = np.int8(1)
        shared, committed, first = (
            h5py.h5o.get_info(o.id).addr for o in (d, f["type"], f["array"])
        )
    raw = bytearray(open(name, "rb").read())
    # Member "d": name(8) offset(4), then rank(1) reserved(3) permutation(4)
    # reserved(4) dimensions(4 each).
    member = raw.index(b"d\0\0\0\0\0\0\0\x04\0\0\0", first)
    struct.pack_into("<B3xI4x4I", raw, member + 12, 2, 0, 2, 3, 0, 0)
    # A version 1 object header, with the reference in the form of version 1:
    # reserved(6) and a symbol table entry, which starts with a name offset(L).
    count, _, size = struct.unpack_from("<HII", raw, shared + 2)
    assert raw[shared] == 1
    messages, at, end = b"", shared + 16, shared + 16 + size
    kept = 0
    while at < end:
        kind, length, flags = struct.unpack_from("<HHB", raw, at)
        body = bytes(raw[at + 8 : at + 8 + length])
        at += 8 + length
        if kind == 3:
            assert flags & 2 and body[0] == 2
            body = struct.pack("<BB6xQQ24x", 1, 0, 0x1234, committed)
        if kind:
            messages += struct.pack("<HHB3x", kind, len(body), flags) + body
            kept += 1
    raw += bytes(-len(raw) % 8)
    address = len(raw)
    raw += struct.pack("<BBHII4x", 1, 0, kept, 1, len(messages)) + messages
    entry = struct.pack("<Q", shared)
    assert raw.count(entry) == 1
    raw = raw.replace(entry, struct.pack("<Q", address))
    struct.pack_into("<Q", raw, 40, len(raw))
    open(name, "wb").write(raw)
    with h5py.File(name, "r") as f:
        assert f["array"].dtype["d"] == np.dtype(("<f4", (2, 3))), f["array"].dtype
        assert f["array"]["d"].tolist() == [[[2, 3, 4], [5, 6, 7]]]
        assert f["shared"].dtype == "<i2" and f["shared"][:].tolist() == [1, 2, 3, 4]


def heap_collections(name):
    texts = {f"k{number:02}": f"{number:02}" * 100 for number in range(60)}
    with create(name, EARLIEST, V18) as f:
        for key, text in texts.items():
            f.attrs[key] = text
    data = open(name, "rb").read()
    starts = [at for at in range(len(data)) if data.startswith(b"GCOL", at)]
    assert len(starts) == 3, starts

    # Each damaged size of the first collection leaves the other strings.
    others = {}
    for size in (1 << 60, len(data), 8192, len(data) - starts[0], 64):
        damaged = bytearray(data)
        struct.pack_into("<Q", damaged, starts[0] + 8, size)
        with h5py.File(io.BytesIO(damaged), "r") as f:
            found = {}
            for key in f.attrs:
                try:
                    found[key] = f.attrs[key]
                except OSError:
                    pass
        assert found.items() <= texts.items()
        others[size] = len(found)
    print(name, "strings that h5py reads for each size:", others)


def sizes(offsets, lengths, superblock):
    name = f"sizes_{offsets}{lengths}_v{superblock}.h5"
    bounds = [(EARLIEST, V18), (EARLIEST, V18), (V18, V18), (V110, V110)][superblock]
    istore_k = 64 if superblock == 1 else None
    dense = superblock >= 2 and lengths > 2
    with create(name, *bounds, sizes=(offsets, lengths), istore_k=istore_k) as f:
        g = f.create_group("g")
        d = g.create_dataset("contiguous", data=np.arange(12, dtype="<i4"))
        d.attrs["a"] = np.int64(5)
        d.attrs["text"] = "hello"
        g.create_dataset("chunked", data=np.arange(12, dtype="<i4"), chunks=(5,))
        g.create_dataset(
            "unlimited", data=np.arange(12, dtype="<i4").reshape(3, 4), chunks=(2, 3),
            maxshape=(None, 9)
        )
        g.create_dataset("never", (3,), "<i4", fillvalue=9)
        g.create_dataset("null", data=h5py.Empty("<i4"))
        g["words"] = np.array(["one", "", "three"], dtype=object)
        many = dense_group(f, "many") if dense else f.create_group("many")
        for number in range(8 if lengths == 2 else 12):
            many[f"link {number}"] = d
            many.attrs[f"attribute {number}"] = np.int16(number)
        f["type"] = np.dtype("<u2")
        f.create_dataset("committed", data=[1, 2], dtype=f["type"])
    raw = open(name, "rb").read()
    assert raw[8] == superblock, (name, raw[8])
    with h5py.File(name, "r") as f:
        for data in ("contiguous", "chunked"):
            assert f["g"][data][:].tolist() == list(range(12))
        # libhdf5 reads the maximum of an unlimited axis back as 2^32 - 1, so it
        # cannot open the chunk index of superblock version 3 again.
        if superblock < 3:
            assert f["g/unlimited"][:].ravel().tolist() == list(range(12))
        assert f["g/never"][:].tolist() == [9] * 3
        assert f["many"].attrs["attribute 7"] == 7
        assert f["g/words"][:].tolist() == [b"one", b"", b"three"]


def main():
    os.chdir(Path(__file__).parent)
    metadata("metadata_earliest.h5", EARLIEST, V18)
    metadata("metadata_v110.h5", V110, V110)
    metadata("metadata_latest.h5", LATEST, LATEST)
    dense_attributes("dense_attributes.h5")
    huge_links("huge_links.h5", None, 2, 4100)
    huge_links("huge_links_direct.h5", (2, 4), 2, 4100)
    shared_messages("shared_messages.h5")
    fractal_heaps("fractal_heaps.h5")
    legacy_messages("legacy_messages.h5")
    heap_collections("heap_collections.h5")
    for superblock, cases in enumerate((
        ((2, 2), (4, 4), (4, 8), (8, 2)),
        ((4, 4), (8, 4)),
        ((2, 2), (4, 4), (2, 8), (8, 4)),
        ((4, 4),),
    )):
        for offsets, lengths in cases:
            sizes(offsets, lengths, superblock)


if __name__ == "__main__":
    main()
