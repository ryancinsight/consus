# consus-hdf5

Pure-Rust HDF5 format implementation for the
[Consus](https://github.com/ryancinsight/consus) scientific storage library.

No `hdf5-sys`, no C library, no CMake or pkg-config step. The reader and writer
are implemented directly against the HDF5 file-format specification and operate
over the `consus-io` synchronous positioned-read traits. Optional asynchronous
format reading uses Moirai's native `moirai_async::io::{AsyncReadAt,
AsyncLength}` contracts and executor; Consus does not define a second async
runtime or trait family.

```toml
[dependencies]
consus-hdf5 = { version = "0.4", default-features = false }
```

## Coverage

Read: superblocks v0/v1/v2/v3, object headers, datatype and dataspace parsing, link
traversal (including soft-link path resolution), attribute parsing, contiguous
dataset reads (including a streaming `std::io::Read` over the
payload, `Hdf5File::contiguous_dataset_reader`), chunked dataset reads, and
dense link/attribute enumeration.

Attributes come from object headers and from dense storage, with managed, tiny,
and huge heap objects. `Hdf5File::attributes_at` reads the text of
variable-length strings, in which bytes that are not UTF-8 become U+FFFD.
Committed datatypes and shared message heaps are followed, null dataspaces have no
elements, and offsets and lengths have 2, 4, or 8 bytes, in any combination. The
checksums of version 2 B-trees are verified. Fractal heaps with I/O
filters are `UnsupportedFeature`. See `tests/metadata.rs`.

A listing of links or attributes from dense storage may read 256 MiB, and one
attribute may have 64 MiB of data. An attribute with more is in the list without
its value, which `omitted` says, and the others are not affected.
`Hdf5File::open_with_budget` changes these limits.

Chunked reads cover data layout versions 3, 4 and 5 with every chunk index:
version 1 B-tree, single chunk, implicit, fixed array, extensible array, and
version 2 B-tree. Elements without storage have the fill value. Index checksums
and Fletcher-32 chunk checksums are verified. The filters are deflate, shuffle
and Fletcher-32, and the codecs that are enabled in `consus-compression`.

Write: superblock v2, object header v2, datatype/dataspace/layout encoding,
contiguous dataset data blocks, hard- and soft-link encoding, attribute
encoding, and chunked datasets. Data layout version 3 has a version 1 B-tree of
one leaf (up to 64 chunks). Version 4 has a fixed array for fixed dimensions, and
a version 2 B-tree of one leaf (up to 65,535 chunks) for unlimited ones.
Edge chunks occupy the full chunk shape on disk. The writer pads the
overhang with the fill value.
Explicitly sized clipped legacy chunks remain readable. Ambiguous legacy
fixed arrays can return `InvalidFormat` to avoid silently mixing rows.
See `tests/edge_chunks.rs`, `tests/chunk_index.rs` and the scripts in
`tests/data` for interoperability checks.

Chunk reads can be executed in parallel through Moirai under the
`parallel-io` feature. Async HDF5 reads are enabled with the `async` feature
and run on Moirai's native executor.

- Documentation: <https://docs.rs/consus-hdf5>

Licensed under MIT OR Apache-2.0.
