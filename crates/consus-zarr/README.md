# consus-zarr

Pure-Rust Zarr v2 and v3 implementation for the
[Consus](https://github.com/ryancinsight/consus) scientific storage library.

```toml
[dependencies]
consus-zarr = "0.7"
consus-core = "0.5"
```

```rust
use consus_core::Selection;
use consus_zarr::store::FsStore;
use consus_zarr::{ArrayMetadata, Hierarchy};

/// Read an array of a store, such as one that `zarr-python` wrote.
fn read(store: &str, array: &str) -> consus_core::Result<(ArrayMetadata, Vec<u8>)> {
    let zarr = Hierarchy::open(FsStore::open(store)?)?;
    for (name, kind) in zarr.children("/")? {
        println!("{name}: {:?}", kind?);
    }
    Ok((zarr.array(array)?, zarr.read(array, &Selection::All)?))
}
```

## Coverage

Metadata parsing, codec pipeline, chunk read/write, full-array read/write, and
partial selection read/write for both v2 and v3 stores. Boundary-chunk stride
handling and the sharding codec are verified against Python-generated fixtures.
The v3 metadata write path preserves dimension names and group attributes.

`Hierarchy` has the groups, arrays and attributes of a store by path. It reads and
changes v2 and v3, and creates arrays in v3. It takes every selection of
`consus-core`, also points and blocks, and opens each shard once.

Chunks can be compressed with gzip, zlib, Zstandard, LZ4 and Blosc. Snappy in Blosc is
not supported, and `blosclz` can only be read.

A chunk decodes to at most the size that the array metadata gives it, and that has
to be within a budget, as has the selection of `read_array`: 64 MiB, so that a small
file cannot expand to a large buffer. For larger arrays, pass another
`consus_core::ParseBudget` to `read_array_with_budget`, `read_chunk_with_budget` or
`write_array_selection_with_budget`.

## Stores

The `Store` trait abstracts chunk placement. Filesystem and in-memory stores
are available without network clients; online object-storage integrations are
intentionally outside this crate.


- Documentation: <https://docs.rs/consus-zarr>

Licensed under MIT OR Apache-2.0.
