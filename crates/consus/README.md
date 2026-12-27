# consus

Unified facade for the Consus scientific storage formats.

Consus is a pure-Rust, `no_std`-compatible reimplementation of hierarchical and
array-oriented scientific storage formats. This crate re-exports the format,
compression, and I/O crates behind one feature-controlled API, and adds the
synchronous parallel I/O helpers and a `File`/`Group`/`Dataset` interface.

Applications that need only one format can depend on that format crate directly
(`consus-hdf5`, `consus-zarr`, `consus-fits`, …) and skip this facade.

```toml
[dependencies]
consus = "0.7"
```

```rust
use consus::core::Layout;
use consus::hdf5::file::writer::{ArraySpec, FileCreationProps};
use consus::hdf5::{Hdf5File, Hdf5FileBuilder};
use consus::io::MemCursor;

fn main() -> consus::Result<()> {
    let temperature = [1.0_f64, 2.0, 3.0, 4.0];
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder.add_array(&ArraySpec::new("temperature", &[2, 2], &temperature))?;
    // The bytes of the file, as `std::fs::write("experiment.h5", bytes)` takes them.
    let bytes = builder.finish()?;

    let file = Hdf5File::open(MemCursor::from_bytes(bytes))?;
    let read = file.read_array::<f64>("temperature")?;
    assert_eq!(read.dims(Layout::RowMajor)?, [2, 2]);
    assert_eq!(read.values(), temperature);
    Ok(())
}
```

`consus::File`, with its groups and datasets, is an interface over backends that a
program registers. No format crate has one yet, so without a backend of your own
`File::open` and `File::create` return `UnsupportedFeature`
([#340](https://github.com/ryancinsight/consus/issues/340)). Use the module of the
format, as above.

## Re-exports

| Module | Crate | Feature |
| --- | --- | --- |
| `consus::core` | `consus-core` | always |
| `consus::io` | `consus-io` | always |
| `consus::compression` | `consus-compression` | always |
| `consus::hdf5` | `consus-hdf5` | `hdf5` (default) |
| `consus::fits` | `consus-fits` | `fits` (default) |
| `consus::zarr` | `consus-zarr` | `zarr` |
| `consus::netcdf` | `consus-netcdf` | `netcdf` |
| `consus::parquet` | `consus-parquet` | `parquet` |
| `consus::arrow` | `consus-arrow` | `arrow` |

## Parallel I/O

`consus::sync::par_read_ranges` executes disjoint positioned reads through
Moirai's parallel-slice API. `Parallelism::default()` sizes the partition count
from the Themis CPU topology when the default `atlas-themis` feature is on,
falling back to `std::thread::available_parallelism()` otherwise.

## Copy behavior

Hyperslab and selection reads materialize owned buffers. The `ZeroCopyRead`
trait in `consus::sync` is reserved surface, not a capability: its blanket
`impl<T: ReadAt>` always returns `ByteView::Owned`. To read a mapped file
without a copy, borrow from `consus::io::MmapReader::as_slice`.

- Documentation: <https://docs.rs/consus>
- Repository: <https://github.com/ryancinsight/consus>

Licensed under MIT OR Apache-2.0.
