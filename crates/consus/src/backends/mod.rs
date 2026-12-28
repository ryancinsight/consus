//! Backends of [`File`](crate::File) for the formats of this crate.
//!
//! [`default_backend_registry`](crate::default_backend_registry) has those whose feature
//! is on. An application can put them in a registry with its own.

#[cfg(feature = "fits")]
mod fits;
#[cfg(feature = "hdf5")]
mod hdf5;

#[cfg(feature = "fits")]
pub use fits::FitsBackend;
#[cfg(feature = "hdf5")]
pub use hdf5::Hdf5Backend;

use crate::highlevel::FileOptions;
use consus_core::Result;
use std::fs::{File, OpenOptions};

/// Create a file for reading and writing, as `options` say.
///
/// Without truncation, an existing file is an error, since no backend would continue it.
fn create_file(path: &str, options: &FileOptions) -> Result<File> {
    let mut open = OpenOptions::new();
    open.read(true).write(true);
    if options.is_truncate() {
        open.create(true).truncate(true);
    } else {
        open.create_new(true);
    }
    Ok(open.open(path)?)
}

/// Whether the name of a file has one of these extensions, in any case.
fn has_extension(path: &str, extensions: &[&str]) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|found| {
            extensions
                .iter()
                .any(|extension| found.eq_ignore_ascii_case(extension))
        })
}
