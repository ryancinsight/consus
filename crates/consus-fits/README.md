# consus-fits

Pure-Rust FITS (Flexible Image Transport System) implementation for the
[Consus](https://github.com/ryancinsight/consus) scientific storage library.

FITS is the standard interchange format for astronomical images, calibration
frames, and catalog tables. This crate reads and writes it without CFITSIO.

```toml
[dependencies]
consus-fits = { version = "0.8", default-features = false }
```

## Coverage

Read and write for primary images, `IMAGE` extensions, ASCII tables, and binary
tables, including header-card parsing and the 2880-byte block padding rules.

The `consus` facade has this crate as `consus::fits`, beside those of the other formats.

- Documentation: <https://docs.rs/consus-fits>

Licensed under MIT OR Apache-2.0.
