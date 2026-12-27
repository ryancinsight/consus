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
consus-hdf5 = "0.7"
```

The default features are `std` and `deflate`, the filter that h5py calls `gzip`.
`zstd` adds that filter, `parallel-io` decodes chunks in parallel, and `async` adds
the asynchronous reader. `lz4` reads and writes the LZ4 data of Consus alone, and
not that of the HDF5 plugin
([#331](https://github.com/ryancinsight/consus/issues/331)). Without the feature of
a filter, a dataset that uses it is `UnsupportedFeature`. Without `std`, `alloc`
has the readers and writers.

Compression and other filters require `DatasetLayout::Chunked` and explicit
`chunk_dims`. The default layout is contiguous, even if you supply dimensions.
The writer rejects filters on that layout before writing the dataset. Choose
`layout_version: Some(4)` for more than 64 chunks in a fixed-size dataset.

## Arrays of numbers

```rust
use consus_core::Layout;
use consus_hdf5::file::writer::{ArraySpec, AttributeSpec, FileCreationProps};
use consus_hdf5::{Hdf5File, Hdf5FileBuilder};
use consus_io::MemCursor;

fn main() -> consus_core::Result<()> {
    let speed = [1500.0_f32, 1480.0, 1520.0, 1500.0, 1540.0, 1510.0];
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder.add_array(&ArraySpec {
        attributes: &[AttributeSpec::text("unit", "m/s")?],
        ..ArraySpec::new("speed", &[2, 3], &speed)
    })?;

    let file = Hdf5File::open(MemCursor::from_bytes(builder.finish()?))?;
    let read = file.read_array::<f64>("speed")?;
    let [rows, columns] = read.dims(Layout::RowMajor)?;
    assert_eq!((rows, columns, read.values()[4]), (2, 3, 1540.0));
    assert!(file.find_array::<f64>("density")?.is_none());
    Ok(())
}
```

`read_array` takes contiguous and chunked datasets, any integer from 8 to 64 bits,
32- and 64-bit floats, and either byte order. It converts them to the type that you
name, or fails if a value would change: `u64` refuses -1, and `f32` refuses a 64-bit
float. Numbers with fewer bits than their element, such as those of a 12-bit
converter, are `UnsupportedFeature`. MATLAB, Fortran, and Julia store a
column-major array with its dimensions reversed, and `Layout::ColumnMajor` gives and
takes the dimensions of that array. The values are never reordered.

A contiguous dataset may have any size that the file has. A chunked one may have
64 MiB and 16 Mi elements, because a few stored bytes can expand to many. Raise that
with `Hdf5File::open_with_budget` for files that you trust.

## Coverage

Read: superblocks v0/v1/v2/v3, object headers, datatype and dataspace parsing, link
traversal (including soft-link path resolution in both group formats), attribute
parsing, contiguous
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

Contiguous, compact, and chunked datasets are read. Virtual ones are
`UnsupportedFeature`, for reads and writes.

Chunked reads cover data layout versions 1 to 5 with every chunk index:
version 1 B-tree, single chunk, implicit, fixed array, extensible array, and
version 2 B-tree. Elements without storage have the fill value. Index checksums
and Fletcher-32 chunk checksums are verified. The filters are deflate, shuffle
and Fletcher-32, and the codecs that are enabled in `consus-compression`.

Write: superblock v2, object header v2, datatype/dataspace/layout encoding,
contiguous dataset data blocks, compact datasets of up to 65,531 bytes, hard-
and soft-link encoding, attribute encoding, and chunked datasets, at the root and
in groups. Data layout version 3 has a version 1 B-tree of one leaf (up to 64
chunks). Version 4 has a fixed array for fixed dimensions, and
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
