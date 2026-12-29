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
consus = "0.8"
```

```rust
use consus::{AttributeValue, Compression, File, Hyperslab, Result, Selection};

fn main() -> Result<()> {
    let folder = std::env::temp_dir().join(format!("consus-{}", std::process::id()));
    std::fs::create_dir_all(&folder)?;
    let path = folder.join("experiment.h5").to_string_lossy().into_owned();

    let file = File::create(&path)?;
    let group = file.create_group("/simulations/run_001")?;
    group
        .create_dataset("temperature")
        .shape(&[2, 2])
        .compression(Compression::Deflate { level: 6 })
        .write(&[1.0_f64, 2.0, 3.0, 4.0])?;
    group.attributes().set("duration", 1.5)?;
    file.flush()?;

    let file = File::open(&path)?;
    let temperature = file.dataset("/simulations/run_001/temperature")?;
    assert_eq!(temperature.values::<f64>(&Selection::All)?, [1.0, 2.0, 3.0, 4.0]);
    let column = Selection::Hyperslab(Hyperslab::contiguous(&[0, 1], &[2, 1]));
    assert_eq!(temperature.values::<f64>(&column)?, [2.0, 4.0]);
    let run = file.group("/simulations/run_001")?;
    assert_eq!(run.attributes().get("duration")?, AttributeValue::Float(1.5));
    std::fs::remove_dir_all(&folder)?;
    Ok(())
}
```

`File::open` knows HDF5 and FITS files by their content, and `File::create` takes the
format from the extension: `h5`, `hdf5`, `hdf` and `he5`, or `fits`, `fit` and `fts`. A
new HDF5 file takes groups and datasets until its last handle is dropped. An existing one
is read only. An existing FITS file can be changed, with
`FileBuilder::new().path(path).write(true).open()`.

With the feature `zarr`, it also opens a directory that is a Zarr hierarchy, v2 or v3, and
creates one of v3 for the extension `zarr`. Each change is on the disk at once, and an
existing hierarchy can be changed in the same way as a FITS file. `File::create` replaces
an existing hierarchy. If the directory has any other file, at any depth, that is an error
and nothing is removed.

The attributes of a FITS dataset are the keywords of its header, which are read only.

The feature `blosc` reads HDF5 datasets with the Blosc filter. Zarr has it without that
feature.

`File` has no other formats yet. The module of each format has all
that Consus does with it, such as `consus::hdf5` and `consus::netcdf`.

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
