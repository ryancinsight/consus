//! Chunk read/write operation families: chunk addressing, region copies, fill
//! expansion, single-chunk IO, array-level and sharded paths.

mod arrays;
mod chunk_io;
mod coords;
mod fill;
#[cfg(feature = "alloc")]
mod fill_element;
mod region;
mod sharded;
#[cfg(test)]
mod tests;

pub use arrays::{
    read_array, read_array_with_budget, write_array, write_array_selection,
    write_array_selection_with_budget,
};
pub(crate) use arrays::{read_selected, write_selected};
pub(crate) use chunk_io::ChunkCodecs;
pub use chunk_io::{read_chunk, read_chunk_with_budget, write_chunk};
pub(crate) use coords::{chunk_key_for_array, validate_chunk_coords};
pub use fill::expand_fill_value;
pub(crate) use fill::{
    checked_chunk_bytes, chunk_elements, fill_in_place, full_chunk_bytes, try_expand_fill_value,
    try_filled_buffer,
};
pub(crate) use fill_element::fill_element_bytes;
pub(crate) use region::{
    ChunkLayout, ChunkRegions, PaddedChunk, PointWalk, SlabWalk, Span, check_extents, chunk_order,
    selected_elements, strides,
};
pub(crate) use sharded::{read_regions_sharded, write_regions_sharded};
