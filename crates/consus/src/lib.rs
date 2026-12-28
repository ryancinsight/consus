#![cfg_attr(not(feature = "std"), no_std)]
//! Unified facade for Consus scientific data formats.
//!
//! The facade re-exports the format, compression, and I/O crates behind one
//! feature-controlled API. Applications that need only one format can depend
//! on that format crate directly.

#[cfg(feature = "alloc")]
extern crate alloc;

/// Core types, traits, and error definitions.
///
/// Available in all configurations including `no_std`.
pub use consus_core as core;

/// Sync and async I/O abstractions.
pub use consus_io as io;

/// Compression codec registry.
pub use consus_compression as compression;

/// HDF5 format backend.
#[cfg(feature = "hdf5")]
pub use consus_hdf5 as hdf5;

/// Zarr v2/v3 format backend.
#[cfg(feature = "zarr")]
pub use consus_zarr as zarr;

/// netCDF-4 format backend.
#[cfg(feature = "netcdf")]
pub use consus_netcdf as netcdf;

/// Apache Parquet interop layer.
#[cfg(feature = "parquet")]
pub use consus_parquet as parquet;

/// Apache Arrow interop layer.
#[cfg(feature = "arrow")]
pub use consus_arrow as arrow;

/// FITS format backend and convenience facade.
#[cfg(feature = "fits")]
pub mod fits {
    pub use consus_fits::*;

    #[cfg(all(feature = "alloc", feature = "std"))]
    pub use crate::builders::FileBuilder;

    #[cfg(all(feature = "alloc", feature = "std"))]
    pub use crate::highlevel::{BackendRegistry, File, FileOptions};

    /// Open a FITS file through the unified `consus` facade using an explicit registry.
    #[cfg(all(feature = "alloc", feature = "std"))]
    pub fn open_with_registry(
        path: impl AsRef<str>,
        registry: &BackendRegistry,
        options: FileOptions,
    ) -> crate::Result<File> {
        File::open_with_registry(path, registry, options)
    }

    /// Create a FITS file through the unified `consus` facade using an explicit registry.
    #[cfg(all(feature = "alloc", feature = "std"))]
    pub fn create_with_registry(
        path: impl AsRef<str>,
        registry: &BackendRegistry,
        options: FileOptions,
    ) -> crate::Result<File> {
        File::create_with_registry(path, registry, options)
    }

    /// Start a fluent FITS file-open builder matching the existing facade style.
    #[cfg(all(feature = "alloc", feature = "std"))]
    pub fn builder() -> FileBuilder {
        FileBuilder::new()
    }

    /// Open a FITS file with default read-only options through the unified facade.
    #[cfg(all(feature = "alloc", feature = "std"))]
    pub fn open(path: impl AsRef<str>) -> crate::Result<File> {
        File::open(path)
    }

    /// Create a FITS file with canonical create-new writable options through the unified facade.
    #[cfg(all(feature = "alloc", feature = "std"))]
    pub fn create(path: impl AsRef<str>) -> crate::Result<File> {
        File::create(path)
    }
}

#[cfg(all(
    feature = "std",
    any(feature = "hdf5", feature = "fits", feature = "zarr")
))]
pub mod backends;
#[cfg(feature = "alloc")]
pub mod builders;
#[cfg(feature = "alloc")]
pub mod highlevel;
#[cfg(all(feature = "hdf5", feature = "parquet"))]
pub mod hybrid;
#[cfg(feature = "alloc")]
pub mod sync;

#[cfg(feature = "alloc")]
pub use consus_core::Attribute;
pub use consus_core::{
    AttributeValue, ByteOrder, ChunkShape, Compression, Datatype, Error, Extent, Hyperslab,
    HyperslabDim, Layout, LinkType, NodeType, PointSelection, ReferenceType, Result, Selection,
    Shape, StringEncoding,
};

#[cfg(feature = "alloc")]
pub use builders::{
    DatasetBuilder, DatasetBuilderSpec, FileBuilder, FileOpenOptions, GroupBuilder,
};

#[cfg(feature = "alloc")]
pub use highlevel::{
    Attributes, BackendFactory, BackendRegistry, Dataset, DatasetCreateSpec, File, FileOptions,
    Group, UnifiedBackend, ZeroCopyBytes,
};

#[cfg(feature = "alloc")]
pub use sync::{
    ByteView as ZeroCopySlice, IoRange, TypedByteView, ZeroCopyRead, par_read_ranges,
    partition_range, read_ranges, read_typed, selection_byte_len, source_len, write_ranges,
};

#[cfg(feature = "std")]
use alloc::sync::Arc;

/// Returns a registry with the backends of this crate: `Hdf5Backend` with the
/// feature `hdf5`, `FitsBackend` with the feature `fits`, and `ZarrBackend` with the
/// feature `zarr`.
///
/// An application can [add](BackendRegistry::register) its own.
#[cfg(all(feature = "alloc", feature = "std"))]
pub fn default_backend_registry() -> BackendRegistry {
    let registry = BackendRegistry::new();
    #[cfg(feature = "hdf5")]
    let registry = registry.register(backends::Hdf5Backend);
    #[cfg(feature = "fits")]
    let registry = registry.register(backends::FitsBackend);
    #[cfg(feature = "zarr")]
    let registry = registry.register(backends::ZarrBackend);
    registry
}

/// Returns the [default registry](default_backend_registry) in a shared handle.
#[cfg(all(feature = "alloc", feature = "std"))]
pub fn shared_backend_registry() -> Arc<BackendRegistry> {
    Arc::new(default_backend_registry())
}

/// Prelude for the unified facade API.
pub mod prelude {
    pub use crate::{Compression, Error, Result, Selection, Shape};

    #[cfg(feature = "alloc")]
    pub use crate::{
        Dataset, DatasetBuilder, File, FileBuilder, FileOpenOptions, Group, GroupBuilder,
    };

    #[cfg(feature = "alloc")]
    pub use crate::sync::{ByteView, IoRange, ZeroCopyRead};
}

/// Compiles and runs the example in the README.
#[cfg(all(doctest, feature = "std", feature = "hdf5"))]
#[doc = include_str!("../README.md")]
struct Readme;
