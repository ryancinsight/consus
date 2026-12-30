//! # consus-io
//!
//! Synchronous I/O abstractions for the Consus storage library.
//!
//! ## Architecture
//!
//! This crate decouples format logic from physical I/O by defining
//! position-aware read/write traits. Format backends operate on these
//! traits rather than `std::fs::File` directly, enabling:
//!
//! - In-memory buffers for testing
//! - Memory-mapped I/O
//! - `no_std` environments with custom I/O
//!
//! ## Module Hierarchy
//!
//! ```text
//! consus-io
//! ├── io/
//! │   ├── traits/      # ReadAt, WriteAt, Length, Truncate, Seekable, SeekFrom, RandomAccess
//! │   ├── sync/        # Synchronous positioned I/O implementations
//! │   │   ├── cursor   # In-memory I/O source (MemCursor)
//! │   │   ├── slice    # Read-only &[u8] adapter (SliceReader)
//! │   │   ├── stream   # Cursor-based sequential reader (StreamReader)
//! │   │   ├── file     # std::fs::File positioned I/O implementation
//! │   │   └── mmap     # Read-only memory-mapped file reader (MmapReader)
//! │   └── selection    # Selections of an array in row-major order (StoredArray)
//! ```
//!
//! ### Trait Hierarchy
//!
//! ```text
//! ReadAt ──┐
//!          ├── RandomAccess (read + write + length + truncate)
//! WriteAt ─┘
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]
#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(all(feature = "protected", any(unix, windows)))]
mod access;
pub mod io;
#[cfg(all(feature = "staged", any(unix, windows)))]
pub mod staged;

// ── Convenience re-exports at crate root ───────────────────────────

// Sync traits
pub use io::traits::{Length, RandomAccess, ReadAt, SeekFrom, Seekable, Truncate, WriteAt};

#[cfg(feature = "alloc")]
pub use io::selection::StoredArray;

// Sync implementations
#[cfg(all(feature = "std", feature = "alloc"))]
pub use io::sync::bounded::read_exact_bounded;
#[cfg(feature = "alloc")]
pub use io::sync::bounded::{bounded_capacity, read_at_bounded};
#[cfg(feature = "alloc")]
pub use io::sync::cursor::MemCursor;
#[cfg(feature = "mmap")]
pub use io::sync::mmap::MmapReader;
pub use io::sync::slice::SliceReader;
#[cfg(feature = "alloc")]
pub use io::sync::stream::StreamReader;
