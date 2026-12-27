# consus-zarr

Pure-Rust Zarr v2 and v3 implementation for the
[Consus](https://github.com/ryancinsight/consus) scientific storage library.

```toml
[dependencies]
consus-zarr = { version = "0.6", default-features = false }
```

## Coverage

Metadata parsing, codec pipeline, chunk read/write, full-array read/write, and
partial selection read/write for both v2 and v3 stores. Boundary-chunk stride
handling and the sharding codec are verified against Python-generated fixtures.
The v3 metadata write path preserves dimension names and group attributes.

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
