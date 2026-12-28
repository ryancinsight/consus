//! Core I/O module bridging trait definitions and implementations.
//!
//! ## Module Hierarchy
//!
//! ```text
//! io/
//! ├── traits/      # ReadAt, WriteAt, Length, Truncate, Seekable, SeekFrom, RandomAccess
//! ├── sync/        # Synchronous implementations (MemCursor, SliceReader, StreamReader, File)
//! └── selection    # Selections of an array in row-major order (StoredArray)
//! ```

pub mod traits;

#[cfg(feature = "alloc")]
pub mod selection;
pub mod sync;
