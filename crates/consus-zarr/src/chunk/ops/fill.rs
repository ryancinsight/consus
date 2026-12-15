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
use eunomia::{F32, F64};

/// Expands a fill value to a byte vector of the specified length.
///
/// The caller must have already bounded `num_elements`; this helper trusts it.
/// Production chunk-read paths use `try_expand_fill_value` instead, which
/// bounds the resulting byte size before allocating.
///
/// # Panics
///
/// When the expansion exceeds the parser byte ceiling, or the fill value is a
/// non-zero integer on a complex `dtype` whose element is neither 8 nor 16 bytes
/// wide.
#[cfg(feature = "alloc")]
pub fn expand_fill_value(fill_value: &FillValue, dtype: &str, num_elements: u64) -> Vec<u8> {
    try_expand_fill_value(fill_value, dtype, num_elements)
        .expect("fill-value expansion must fit the parser byte ceiling and encode for the dtype")
}

/// Bytes of one fill element for `dtype`, in the byte order of the stored chunk.
///
/// A v2 `>` dtype stores big-endian elements and has no `bytes` codec to swap
/// them, so its template is big-endian; every other dtype yields little-endian
/// bytes. An integer fill value on a complex dtype is the real part with a zero
/// imaginary part; on any other element wider than eight bytes it is sign- or
/// zero-extended.
///
/// # Errors
///
/// [`ChunkError::UnsupportedFillValue`] for a non-zero integer fill value on a
/// complex dtype whose element is neither 8 bytes (binary32 parts) nor 16 bytes
/// (binary64 parts) wide: this crate encodes no other real part. Zero is all
/// zero bits in every width and is never an error.
#[cfg(feature = "alloc")]
pub(crate) fn fill_element_bytes(
    fill_value: &FillValue,
    dtype: &str,
    element_size: usize,
) -> Result<Vec<u8>, ChunkError> {
    let fill_bytes: Vec<u8> = match fill_value {
        FillValue::Default => vec![0u8; element_size],
        FillValue::Null => vec![0u8; element_size],
        FillValue::Bool(b) => {
            let mut bytes = vec![0u8; element_size];
            if element_size >= 1 {
                bytes[0] = if *b { 1 } else { 0 };
            }
            bytes
        }
        FillValue::Int(i) => integer_fill_bytes(i128::from(*i), dtype, element_size)?,
        FillValue::Uint(u) => integer_fill_bytes(i128::from(*u), dtype, element_size)?,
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
    };

    let mut fill_bytes = fill_bytes;
    if dtype.trim().starts_with('>') {
        match dtype_kind(dtype) {
            Some(b'i' | b'u' | b'f' | b'M' | b'm') => fill_bytes.reverse(),
            Some(b'c') => {
                let (real, imaginary) = fill_bytes.split_at_mut(element_size / 2);
                real.reverse();
                imaginary.reverse();
            }
            _ => {}
        }
    }
    Ok(fill_bytes)
}

/// Little-endian two's complement of an integer fill value spread over one
/// element, sign-extended. A complex element takes the value as its real part
/// and zero as its imaginary part.
#[cfg(feature = "alloc")]
fn integer_fill_bytes(
    value: i128,
    dtype: &str,
    element_size: usize,
) -> Result<Vec<u8>, ChunkError> {
    if dtype_kind(dtype) == Some(b'c') {
        return complex_integer_fill_bytes(value, element_size);
    }
    let mut bytes = vec![if value < 0 { 0xFF } else { 0 }; element_size];
    let little_endian = value.to_le_bytes();
    let copied = element_size.min(little_endian.len());
    bytes[..copied].copy_from_slice(&little_endian[..copied]);
    Ok(bytes)
}

/// A complex element holding `value` as its real part and zero as its imaginary
/// part: binary32 parts for an 8-byte element, binary64 parts for a 16-byte one.
///
/// The conversion is eunomia's: `value` is an `i64` or a `u64`, and a value past
/// `i64::MAX` goes through its count conversion, which needs a `usize` that
/// holds it.
#[cfg(feature = "alloc")]
fn complex_integer_fill_bytes(value: i128, element_size: usize) -> Result<Vec<u8>, ChunkError> {
    let mut bytes = vec![0u8; element_size];
    if value == 0 {
        return Ok(bytes);
    }
    let signed = i64::try_from(value).ok();
    let count = usize::try_from(value).ok();
    match element_size {
        8 => {
            let real = signed
                .map(|k| F32::from_integer(k).0)
                .or_else(|| count.map(|n| F32::from_count(n).0))
                .ok_or(ChunkError::UnsupportedFillValue)?;
            bytes[..4].copy_from_slice(&real.to_le_bytes());
        }
        16 => {
            let real = signed
                .map(|k| F64::from_integer(k).0)
                .or_else(|| count.map(|n| F64::from_count(n).0))
                .ok_or(ChunkError::UnsupportedFillValue)?;
            bytes[..8].copy_from_slice(&real.to_le_bytes());
        }
        _ => return Err(ChunkError::UnsupportedFillValue),
    }
    Ok(bytes)
}

/// Dtype kind letter: `i`, `u`, `f`, `c`, ... of a v2 or v3 dtype string.
#[cfg(feature = "alloc")]
fn dtype_kind(dtype: &str) -> Option<u8> {
    let dtype = dtype.trim();
    if dtype.starts_with("complex") {
        return Some(b'c');
    }
    dtype
        .trim_start_matches(['<', '>', '=', '|'])
        .bytes()
        .next()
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
/// shape, so `num_elements × element_size` is checked against the
/// [`consus_core::ParseBudget`] byte ceiling before the allocation, and the allocation
/// itself is fallible — a hostile shape is a typed error, not an
/// allocation abort or a multiply overflow panic.
#[cfg(feature = "alloc")]
pub fn try_expand_fill_value(
    fill_value: &FillValue,
    dtype: &str,
    num_elements: u64,
) -> Result<Vec<u8>, ChunkError> {
    let (buffer, fill) = try_read_buffer(fill_value, dtype, num_elements)?;
    fill.map(|()| buffer)
}

/// Output buffer of `num_elements` cells for a read, prefilled with the fill
/// element, and whether the fill value has an encoding in `dtype`.
///
/// The byte size is bounded like [`try_expand_fill_value`]. A fill value with
/// no encoding leaves the buffer zeroed and comes back as the second element,
/// so a read that finds every chunk stored never needs it and a read that finds
/// a chunk missing returns it.
#[cfg(feature = "alloc")]
pub(crate) fn try_read_buffer(
    fill_value: &FillValue,
    dtype: &str,
    num_elements: u64,
) -> Result<(Vec<u8>, Result<(), ChunkError>), ChunkError> {
    let element_size = crate::metadata::dtype_to_element_size(dtype).unwrap_or(8);
    let total_size = consus_core::ParseBudget::DEFAULT
        .checked_bytes(
            num_elements.saturating_mul(u64::try_from(element_size).unwrap_or(u64::MAX)),
            "zarr fill-value expansion",
        )
        .map_err(|e| ChunkError::StoreError(e.to_string()))?;
    let mut buffer = consus_core::ParseBudget::DEFAULT
        .zeroed(
            u64::try_from(total_size).unwrap_or(u64::MAX),
            "zarr fill-value buffer",
        )
        .map_err(|e| ChunkError::StoreError(e.to_string()))?;
    let fill = fill_element_bytes(fill_value, dtype, element_size)
        .map(|element| fill_in_place(&mut buffer, &element));
    Ok((buffer, fill))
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
) -> Result<usize, ChunkError> {
    consus_core::ParseBudget::DEFAULT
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
