//! # consus-hdf5
//!
//! Pure-Rust implementation of the HDF5 file format.
//!
//! ## HDF5 File Format Specification
//!
//! Reference: *HDF5 File Format Specification Version 3.0*
//! (The HDF Group, <https://docs.hdfgroup.org/hdf5/develop/_f_m_t3.html>)
//!
//! ### File Structure
//!
//! An HDF5 file consists of:
//! 1. **Superblock** (offset 0, or a power of two from 512 after a user block): file metadata and
//!    root group address
//! 2. **B-tree nodes**: index chunked data and group members
//! 3. **Heap blocks**: store variable-length data (names, VL strings)
//! 4. **Object headers**: metadata for groups and datasets
//! 5. **Data blocks**: raw array data (contiguous or chunked)
//!
//! ## Module Hierarchy
//!
//! ```text
//! consus-hdf5
//! ├── constants        # Magic bytes, search offsets, format constants
//! ├── primitives       # Low-level binary reading helpers
//! ├── superblock/      # Superblock parsing/writing
//! │   ├── v0_v1        # Version 0/1 superblock format
//! │   └── v2_v3        # Version 2/3 superblock format
//! ├── object_header/   # Object header parsing
//! │   └── message_types # Header message type identifiers
//! ├── btree/           # B-tree v1 and v2 implementations
//! │   ├── v1           # B-tree version 1 (group/chunk index)
//! │   └── v2           # B-tree version 2 (newer files)
//! ├── heap/            # Local and global heaps
//! │   ├── local        # Local heap (group member names)
//! │   └── global       # Global heap (variable-length objects)
//! ├── dataspace/       # Dataspace (shape) encoding
//! ├── datatype/        # HDF5 <-> canonical datatype mapping
//! │   └── classes      # HDF5 datatype class constants
//! ├── dataset/         # Dataset read/write operations
//! ├── group/           # Group operations
//! └── file/            # File-level API
//! ```
//!
//! ### Supported Superblock Versions
//!
//! - Version 0: original format
//! - Version 1: added shared message table
//! - Version 2: compact format with checksum (preferred for new files)
//! - Version 3: adds file space management

#![cfg_attr(not(feature = "std"), no_std)]
// HDF5 is a binary format whose readers/writers take many layout parameters
// (dimensions, strides, offsets, element sizes, …); wide signatures, complex
// nested return types, and explicit `for i in 0..rank` loops over parallel
// dimension arrays are inherent to format/codec code. Doc-list formatting lints
// flag rendering-neutral whitespace. These are disabled by reviewed policy;
// consolidating signatures into parameter structs is tracked in the backlog.
#![allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop,
    clippy::doc_lazy_continuation,
    clippy::doc_overindented_list_items,
    clippy::empty_line_after_doc_comments
)]

#[cfg(feature = "alloc")]
extern crate alloc;

pub mod address;
#[cfg(feature = "alloc")]
pub mod attribute;
#[cfg(feature = "alloc")]
pub(crate) mod block;
#[cfg(feature = "alloc")]
pub mod btree;
pub mod constants;
#[cfg(feature = "alloc")]
pub mod dataset;
#[cfg(feature = "alloc")]
pub mod dataspace;
#[cfg(feature = "alloc")]
pub mod datatype;
#[cfg(feature = "alloc")]
pub mod file;
#[cfg(feature = "alloc")]
pub mod filter;
#[cfg(feature = "alloc")]
pub mod group;
#[cfg(feature = "alloc")]
pub mod heap;
#[cfg(feature = "alloc")]
pub mod link;
#[cfg(feature = "alloc")]
pub(crate) mod metered;
#[cfg(feature = "alloc")]
pub mod object_header;
pub mod primitives;
#[cfg(feature = "alloc")]
pub mod property_list;
pub mod superblock;

/// A dataset of numbers in memory, from [`Hdf5File::read_array`].
#[cfg(feature = "alloc")]
pub use file::Hdf5Array;
/// File-level read facade (root re-export, mirroring the `consus-fits` pattern).
#[cfg(feature = "alloc")]
pub use file::Hdf5File;
/// File-writer builder facade (root re-export).
#[cfg(feature = "alloc")]
pub use file::writer::Hdf5FileBuilder;

/// Compiles and runs the example in the README.
#[cfg(all(doctest, feature = "alloc"))]
#[doc = include_str!("../README.md")]
struct Readme;
