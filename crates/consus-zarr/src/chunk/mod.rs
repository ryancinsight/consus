//!
//! Chunk I/O operations for Zarr arrays.
//!
//! This module provides functions for reading and writing Zarr chunks,
//! including compression/decompression support and selection-based access.

mod error;
pub mod key_encoding;
mod ops;
mod selection;

pub use error::ChunkError;
pub use key_encoding::{ChunkKeySeparator, chunk_key};
pub use ops::{
    expand_fill_value, read_array, read_array_with_budget, read_chunk, read_chunk_with_budget,
    write_array, write_array_selection, write_array_selection_with_budget, write_chunk,
};
pub(crate) use ops::{read_selected, write_selected};
pub use selection::{Selection, SelectionStep};
