//! # consus-core
//!
//! Core types, traits, and error definitions for the Consus scientific storage library.
//!
//! This crate provides the abstract storage model shared across all format
//! backends (HDF5, Zarr, netCDF-4, Parquet). It is `no_std`-compatible by
//! default; enable the `std` feature for `std::io` integration and
//! `std::error::Error` implementations.
//!
//! ## Architecture (Dependency Inversion Principle)
//!
//! Format-specific crates depend on the abstract traits defined in
//! [`core::traits`]. Type definitions are consolidated in [`types`] as
//! the Single Source of Truth (SSOT).
//!
//! ## Module Hierarchy
//!
//! ```text
//! consus-core
//! ├── core/            # Abstract traits and error hierarchy
//! │   ├── traits       # File, Group, Dataset, Attribute, Link, Selection traits
//! │   └── error        # Comprehensive error types and Result alias
//! ├── numeric          # FromSignMagnitude: u64 magnitudes to binary32 and binary64
//! ├── parse/           # Untrusted-input policy shared by every backend
//! │   └── budget       # ParseBudget: byte, element, and depth ceilings
//! └── types/           # Canonical type definitions (SSOT)
//!     ├── datatype     # Datatype, ByteOrder, StringEncoding, CompoundField, EnumMember
//!     ├── dimension    # Extent, Shape, ChunkShape, Layout
//!     ├── selection    # Selection, Hyperslab, HyperslabDim, PointSelection
//!     ├── reference    # ReferenceType
//!     ├── attribute    # AttributeValue, Attribute, UserMetadata
//!     └── node         # NodeType, LinkType, Compression, DatasetConfig
//! ```
//!
//! ## Invariants
//!
//! - All types are `Send + Sync` when their contents are.
//! - Datatype representations are canonical: two equivalent logical types
//!   produce identical `Datatype` values regardless of source format.
//! - Dimension ordering follows row-major (C) convention by default;
//!   column-major (Fortran) is explicitly represented via `Layout`.

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod core;
pub mod decode;
pub mod numeric;
pub mod parse;
#[cfg(all(feature = "alloc", any(test, feature = "test-util")))]
pub mod test_support;
pub mod types;

// ---------------------------------------------------------------------------
// Re-export error types at the crate root for convenience.
// ---------------------------------------------------------------------------

pub use self::core::error::{Error, Result};

// ---------------------------------------------------------------------------
// Re-export the untrusted-input parsing policy at the crate root.
// ---------------------------------------------------------------------------

pub use parse::ParseBudget;

// ---------------------------------------------------------------------------
// Re-export byte-decoding helpers at the crate root for convenience.
// ---------------------------------------------------------------------------

pub use decode::{
    EndianScalar, decode_each, read_int_width, read_integer, read_length, read_offset,
    read_uint_arbitrary, read_uint_be, read_uint_le, read_uint_width, sign_extend, swap_bytes,
    write_integer, write_uint_be, write_uint_le,
};
#[cfg(feature = "alloc")]
pub use decode::{decode_bytes_to_f64, decode_to_f64, decode_to_u64};
#[cfg(feature = "alloc")]
pub use decode::{decode_extend, extend_encoded};
#[cfg(feature = "std")]
pub use decode::{read_extend, read_from, write_to};

// ---------------------------------------------------------------------------
// Re-export abstract traits at the crate root.
// ---------------------------------------------------------------------------

pub use self::core::traits::{
    AttributeWrite, DatasetRead, DatasetWrite, FileRead, FileWrite, GroupRead, GroupWrite,
    HasAttributes, LinkRead, Node, SelectionOps,
};

// ---------------------------------------------------------------------------
// Re-export primary value types at the crate root.
// ---------------------------------------------------------------------------

pub use types::{
    ByteOrder, ChunkShape, Compression, Datatype, Extent, Hyperslab, HyperslabDim, Layout,
    LinkType, NodeType, PointSelection, ReferenceType, Selection, Shape, StringEncoding,
};

pub use types::AttributeValue;

#[cfg(feature = "alloc")]
pub use types::{Attribute, CompoundField, DatasetConfig, EnumMember, UserMetadata};
