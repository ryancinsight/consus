//! High-level public facade for format-agnostic container access.
//!
//! This module defines the canonical `consus::File`, `consus::Group`, and
//! `consus::Dataset` facade types together with the backend abstraction
//! boundary they depend on.
//!
//! This module contains zero format-specific logic. `crate::backends` has the
//! implementations for the formats of this crate, and an application can have its own.

pub(crate) mod attributes;
pub(crate) mod dataset;
pub(crate) mod file;
pub(crate) mod group;

pub use attributes::Attributes;
pub use dataset::Dataset;
#[cfg(all(feature = "std", feature = "fits"))]
pub(crate) use file::zeroed;
pub use file::{
    BackendFactory, BackendRegistry, DatasetCreateSpec, File, FileOptions, UnifiedBackend,
    ZeroCopyBytes,
};
pub use group::Group;
