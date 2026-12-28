//! Fill-value expansion and checked chunk byte-size arithmetic.

#[cfg(feature = "alloc")]
use super::fill_element::fill_element_bytes;
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::metadata::FillValue;
#[cfg(feature = "alloc")]
use alloc::{
    string::{String, ToString},
    vec::Vec,
};
#[cfg(feature = "alloc")]
use consus_core::ParseBudget;

/// Expands a fill value to a byte vector of the specified length.
///
/// The elements are in the byte order that `dtype` states, and otherwise in that of the
/// host, as [`read_array`](super::read_array) gives them.
///
/// # Panics
///
/// If the bytes are more than the parser byte ceiling, which the caller has to check, or
/// if the dtype cannot have the fill value.
#[cfg(feature = "alloc")]
pub fn expand_fill_value(fill_value: &FillValue, dtype: &str, num_elements: u64) -> Vec<u8> {
    try_expand_fill_value(fill_value, dtype, num_elements, &ParseBudget::DEFAULT)
        .and_then(FilledBuffer::filled)
        .expect("the fill value must fit the dtype, and its elements the parser byte ceiling")
}

/// Fills `buffer` with repeated copies of `element` by doubling.
///
/// `buffer.len()` must be a multiple of `element.len()`.
#[cfg(feature = "alloc")]
pub(crate) fn fill_in_place(buffer: &mut [u8], element: &[u8]) {
    if element.is_empty() || buffer.is_empty() {
        return;
    }
    buffer[..element.len()].copy_from_slice(element);
    let mut filled = element.len();
    while filled < buffer.len() {
        let copied = filled.min(buffer.len() - filled);
        buffer.copy_within(..copied, filled);
        filled += copied;
    }
}

/// Allocates `bytes` bytes of repeated `element` copies for a chunk the caller
/// writes.
///
/// The byte count is the writer's own chunk, not an untrusted declaration, so
/// it carries no [`consus_core::ParseBudget`] ceiling; an allocator refusal is
/// [`ChunkError::AllocationFailed`].
#[cfg(feature = "alloc")]
pub(crate) fn try_filled_buffer(element: &[u8], bytes: usize) -> Result<Vec<u8>, ChunkError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(bytes)
        .map_err(|_| ChunkError::AllocationFailed)?;
    buffer.resize(bytes, 0);
    fill_in_place(&mut buffer, element);
    Ok(buffer)
}

/// The output of a read, which has the fill value in every element.
///
/// If the dtype cannot have the fill value, the elements are zero, and it is an error to
/// need one that is not in the store.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub(crate) struct FilledBuffer {
    pub(crate) bytes: Vec<u8>,
    fill: Result<(), ChunkError>,
}

#[cfg(feature = "alloc")]
impl FilledBuffer {
    /// Check that an element which is not in the store has its value.
    ///
    /// # Errors
    ///
    /// [`ChunkError::UnsupportedFillValue`].
    pub(crate) fn leave_unwritten(&self) -> Result<(), ChunkError> {
        self.fill.clone()
    }

    fn filled(self) -> Result<Vec<u8>, ChunkError> {
        self.fill.map(|()| self.bytes)
    }
}

/// Bounded variant of [`expand_fill_value`].
///
/// `num_elements` comes from an attacker-chosen `.zarray`/`zarr.json` chunk
/// shape, so `num_elements × element_size` is checked against the byte ceiling of
/// `budget` before the allocation, and the allocation itself is fallible — a
/// hostile shape is a typed error, not an allocation abort or a multiply overflow
/// panic.
#[cfg(feature = "alloc")]
pub(crate) fn try_expand_fill_value(
    fill_value: &FillValue,
    dtype: &str,
    num_elements: u64,
    budget: &ParseBudget,
) -> Result<FilledBuffer, ChunkError> {
    if num_elements == 0 {
        // The size of an element is not checked by a product with zero.
        return Ok(FilledBuffer {
            bytes: Vec::new(),
            fill: Ok(()),
        });
    }
    let element_size = crate::metadata::dtype_to_element_size(dtype).unwrap_or(8);
    let total_size = budget
        .checked_bytes(
            num_elements.saturating_mul(u64::try_from(element_size).unwrap_or(u64::MAX)),
            "zarr fill-value expansion",
        )
        .map_err(|e| ChunkError::StoreError(e.to_string()))?;
    let mut bytes = budget
        .zeroed(total_size as u64, "zarr fill-value buffer")
        .map_err(|e| ChunkError::StoreError(e.to_string()))?;
    let fill = fill_element_bytes(fill_value, dtype, element_size).map(|element| {
        if element.iter().any(|&byte| byte != 0) {
            fill_in_place(&mut bytes, &element);
        }
    });
    Ok(FilledBuffer { bytes, fill })
}

/// The number of elements in a chunk of the shape `chunks`.
///
/// # Errors
///
/// [`ChunkError::ChunkSizeOverflow`] if `usize` cannot count them.
#[cfg(feature = "alloc")]
pub(crate) fn chunk_elements(chunks: &[usize]) -> Result<usize, ChunkError> {
    chunks
        .iter()
        .try_fold(1usize, |elements, &extent| elements.checked_mul(extent))
        .ok_or(ChunkError::ChunkSizeOverflow)
}

/// The size of a chunk with all its elements, which has to be within the budget.
#[cfg(feature = "alloc")]
pub(crate) fn full_chunk_bytes(
    chunks: &[usize],
    element_size: usize,
    budget: &ParseBudget,
) -> Result<usize, ChunkError> {
    checked_chunk_bytes(chunk_elements(chunks)?, element_size, budget)
}

/// Compute `chunk_elements × element_size` under the parser byte ceiling.
///
/// Both operands derive from attacker-chosen `.zarray`/`zarr.json` shapes, so
/// the product is checked for overflow and against the [`consus_core::ParseBudget`] byte
/// ceiling before it is used to validate or allocate chunk buffers — a hostile
/// shape is a typed error, not a multiply-overflow panic.
#[cfg(feature = "alloc")]
pub(crate) fn checked_chunk_bytes(
    chunk_elements: usize,
    element_size: usize,
    budget: &ParseBudget,
) -> Result<usize, ChunkError> {
    budget
        .checked_bytes(
            u64::try_from(chunk_elements)
                .map_err(|_| {
                    ChunkError::StoreError(String::from("zarr chunk element count overflow"))
                })?
                .checked_mul(element_size as u64)
                .ok_or_else(|| {
                    ChunkError::StoreError(String::from("zarr chunk byte size overflow"))
                })?,
            "zarr chunk byte size",
        )
        .map_err(|e| ChunkError::StoreError(e.to_string()))
}
