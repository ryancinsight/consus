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

A chunk decodes to at most the size that the array metadata gives it, so a small
file cannot expand to a large buffer. `read_array` also has a budget of 64 MiB for
the selection and for a chunk (`consus_core::ParseBudget`).

## Stores

The `Store` trait abstracts chunk placement. Filesystem and in-memory stores
are available without network clients; online object-storage integrations are
intentionally outside this crate.


- Documentation: <https://docs.rs/consus-zarr>

Licensed under MIT OR Apache-2.0.
