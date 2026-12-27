//! Fill-value expansion and checked chunk byte-size arithmetic.

#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::metadata::FillValue;
#[cfg(feature = "alloc")]
use alloc::{
    string::{String, ToString},
    vec,
    vec::Vec,
};
#[cfg(feature = "alloc")]
use consus_core::ParseBudget;

/// Expands a fill value to a byte vector of the specified length.
///
/// The caller must have already bounded `num_elements`; this helper trusts it.
/// Production chunk-read paths use `try_expand_fill_value` instead, which
/// bounds the resulting byte size before allocating.
#[cfg(feature = "alloc")]
pub fn expand_fill_value(fill_value: &FillValue, dtype: &str, num_elements: u64) -> Vec<u8> {
    try_expand_fill_value(fill_value, dtype, num_elements, &ParseBudget::DEFAULT)
        .expect("fill-value expansion must fit the parser byte ceiling")
}

/// Bytes of one fill element, little-endian.
///
/// An integer fill value is its little-endian two's complement, sign-extended
/// past eight bytes. A complex dtype takes those bytes, not the real part with
/// a zero imaginary part. A v2 `>` dtype is stored big-endian, which this
/// template does not honor.
#[cfg(feature = "alloc")]
pub(crate) fn fill_element_bytes(fill_value: &FillValue, element_size: usize) -> Vec<u8> {
    match fill_value {
        FillValue::Default => vec![0u8; element_size],
        FillValue::Null => vec![0u8; element_size],
        FillValue::Bool(b) => {
            let mut bytes = vec![0u8; element_size];
            if element_size >= 1 {
                bytes[0] = if *b { 1 } else { 0 };
            }
            bytes
        }
        FillValue::Int(i) => integer_fill_bytes(i.to_le_bytes(), *i < 0, element_size),
        FillValue::Uint(u) => integer_fill_bytes(u.to_le_bytes(), false, element_size),
        FillValue::Float(s) => {
            let val: f64 = s.parse().unwrap_or(f64::NAN);
            match element_size {
                4 => (val as f32).to_le_bytes().to_vec(),
                8 => val.to_le_bytes().to_vec(),
                _ => {
                    let raw = val.to_le_bytes();
                    let mut bytes = vec![0u8; element_size];
                    let copy_len = core::cmp::min(element_size, raw.len());
                    bytes[..copy_len].copy_from_slice(&raw[..copy_len]);
                    bytes
                }
            }
        }
        FillValue::String(_) => vec![0u8; element_size],
        FillValue::Bytes(b) => {
            let mut bytes = b.clone();
            bytes.resize(element_size, 0);
            bytes
        }
    }
}

/// `little_endian` extended with `0xFF` when `negative`, else zero, to
/// `element_size` bytes, or truncated when the element is narrower.
#[cfg(feature = "alloc")]
fn integer_fill_bytes(little_endian: [u8; 8], negative: bool, element_size: usize) -> Vec<u8> {
    let mut bytes = vec![if negative { 0xFF } else { 0 }; element_size];
    let copied = element_size.min(little_endian.len());
    bytes[..copied].copy_from_slice(&little_endian[..copied]);
    bytes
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
) -> Result<Vec<u8>, ChunkError> {
    if num_elements == 0 {
        // The size of an element is not checked by a product with zero.
        return Ok(Vec::new());
    }
    let element_size = crate::metadata::dtype_to_element_size(dtype).unwrap_or(8);
    let total_size = budget
        .checked_bytes(
            num_elements.saturating_mul(u64::try_from(element_size).unwrap_or(u64::MAX)),
            "zarr fill-value expansion",
        )
        .map_err(|e| ChunkError::StoreError(e.to_string()))?;
    let fill_bytes = fill_element_bytes(fill_value, element_size);

    let mut result = budget
        .zeroed(total_size as u64, "zarr fill-value buffer")
        .map_err(|e| ChunkError::StoreError(e.to_string()))?;
    if fill_bytes.iter().any(|&byte| byte != 0) {
        fill_in_place(&mut result, &fill_bytes);
    }
    Ok(result)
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
