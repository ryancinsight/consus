//! The bytes of one element with the fill value.

use alloc::{format, vec, vec::Vec};
use eunomia::{Bf16, F16};

use crate::chunk::error::ChunkError;
use crate::metadata::{DtypeKind, FillValue, complex_parts, dtype_kind, dtype_to_order_width};

/// Bytes of one fill element, in the byte order that `dtype` states, and otherwise in
/// that of the host, which the elements of a decoded chunk have.
///
/// A number is converted to the type of the element: `3` in a float is 3.0, and in a
/// complex number its real part. The default is zero.
///
/// # Errors
///
/// [`ChunkError::UnsupportedFillValue`] for a value that the dtype cannot have, such as
/// 300 in a `u1` or 0.5 in an `i4`, and for one of a dtype that is not known, unless its
/// bytes are given.
pub(crate) fn fill_element_bytes(
    fill_value: &FillValue,
    dtype: &str,
    element_size: usize,
) -> Result<Vec<u8>, ChunkError> {
    // A dtype can state that its elements have no bytes.
    if element_size == 0 || is_zero(fill_value) {
        return Ok(vec![0; element_size]);
    }
    if let FillValue::Bytes(bytes) = fill_value {
        let mut bytes = bytes.clone();
        bytes.resize(element_size, 0);
        return Ok(bytes);
    }
    let mut element = dtype_kind(dtype)
        .and_then(|kind| little_endian(fill_value, kind, element_size))
        .ok_or_else(|| {
            ChunkError::UnsupportedFillValue(format!(
                "no element of the data type {dtype:?} has the fill value {fill_value:?}"
            ))
        })?;
    let big = match dtype.trim().as_bytes().first() {
        Some(b'>') => true,
        Some(b'<') => false,
        _ => cfg!(target_endian = "big"),
    };
    if big {
        for part in element.chunks_exact_mut(dtype_to_order_width(dtype).max(1)) {
            part.reverse();
        }
    }
    Ok(element)
}

/// Whether the value is zero in every dtype, also in one that is not known.
fn is_zero(fill_value: &FillValue) -> bool {
    match fill_value {
        FillValue::Default | FillValue::Null | FillValue::Bool(false) => true,
        FillValue::Int(0) | FillValue::Uint(0) => true,
        FillValue::String(text) => text.is_empty(),
        _ => false,
    }
}

/// The element of `size` bytes with each part in little-endian order.
fn little_endian(value: &FillValue, kind: DtypeKind, size: usize) -> Option<Vec<u8>> {
    match kind {
        DtypeKind::Boolean => u8::try_from(whole(value)?)
            .ok()
            .filter(|&bit| size == 1 && bit <= 1)
            .map(|bit| vec![bit]),
        DtypeKind::Signed => integer(whole(value)?, size, true),
        DtypeKind::Unsigned => integer(whole(value)?, size, false),
        DtypeKind::Time => match value {
            // "Not a time" is the least number.
            FillValue::String(text) if text == "NaT" => integer(i64::MIN.into(), size, true),
            _ => integer(whole(value)?, size, true),
        },
        DtypeKind::Float => float(value, size),
        DtypeKind::BrainFloat => match value {
            FillValue::String(text) => bits(text, size),
            _ => Some(Bf16::from_f64(real(value)?).0.to_le_bytes().to_vec()),
        },
        DtypeKind::Complex => {
            let [real, imaginary] = match value {
                FillValue::String(text) => complex_parts(text)?,
                real => [real.clone(), FillValue::Default],
            };
            let mut element = float(&real, size / 2)?;
            element.extend(float(&imaginary, size / 2)?);
            // An odd size has no two parts, so only zero is known.
            (size.is_multiple_of(2) || element.iter().all(|&byte| byte == 0)).then(|| {
                element.resize(size, 0);
                element
            })
        }
        DtypeKind::Bytes => match value {
            FillValue::String(text) => padded(base64(text)?, size),
            _ => None,
        },
        DtypeKind::Text => match value {
            // JSON has these floats as text, so the text can be one of them.
            FillValue::String(text) | FillValue::Float(text) => padded(
                text.chars()
                    .flat_map(|c| u32::from(c).to_le_bytes())
                    .collect(),
                size,
            ),
            _ => None,
        },
    }
}

/// `bytes` with zeros up to `size`, or `None` if they are more.
fn padded(mut bytes: Vec<u8>, size: usize) -> Option<Vec<u8>> {
    (bytes.len() <= size).then(|| {
        bytes.resize(size, 0);
        bytes
    })
}

/// The whole number that a value is.
fn whole(value: &FillValue) -> Option<i128> {
    match value {
        FillValue::Default | FillValue::Null => Some(0),
        FillValue::Bool(value) => Some((*value).into()),
        FillValue::Int(value) => Some((*value).into()),
        FillValue::Uint(value) => Some((*value).into()),
        FillValue::Float(_) => {
            let number = real(value)?;
            // An `i128` has every whole number that a 64-bit integer has.
            (number.is_finite() && number.abs() < 1e30 && number % 1.0 == 0.0)
                .then_some(number as i128)
        }
        FillValue::String(_) | FillValue::Bytes(_) => None,
    }
}

fn real(value: &FillValue) -> Option<f64> {
    match value {
        FillValue::Float(text) => text.parse().ok(),
        _ => whole(value).map(|whole| whole as f64),
    }
}

fn integer(value: i128, size: usize, signed: bool) -> Option<Vec<u8>> {
    let bits = u32::try_from(size.checked_mul(8)?).ok()?;
    // Wider ones have every number that a fill value can be.
    let fits = if signed {
        bits > 64 || (value >= -(1 << (bits - 1)) && value < 1 << (bits - 1))
    } else {
        value >= 0 && (bits > 64 || value < 1 << bits)
    };
    if !fits {
        return None;
    }
    let mut bytes = vec![if value < 0 { 0xFF } else { 0 }; size];
    let little_endian = value.to_le_bytes();
    let copied = size.min(little_endian.len());
    bytes[..copied].copy_from_slice(&little_endian[..copied]);
    Some(bytes)
}

fn float(value: &FillValue, size: usize) -> Option<Vec<u8>> {
    if let FillValue::String(text) = value {
        return bits(text, size);
    }
    let number = real(value)?;
    match size {
        2 => Some(F16::from_f64(number).0.to_le_bytes().to_vec()),
        4 => Some((number as f32).to_le_bytes().to_vec()),
        8 => Some(number.to_le_bytes().to_vec()),
        // Of the other sizes only zero is the same in every format.
        _ => (number.to_bits() == 0).then(|| vec![0; size]),
    }
}

/// The bits of a float, such as `0x7fc00000`, which has all its digits.
fn bits(text: &str, size: usize) -> Option<Vec<u8>> {
    let digits = text.strip_prefix("0x")?;
    if size > 8 || digits.len() != 2 * size || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let bits = u64::from_str_radix(digits, 16).ok()?;
    Some(bits.to_le_bytes()[..size].to_vec())
}

/// Decode base64 with the standard alphabet and its padding.
fn base64(text: &str) -> Option<Vec<u8>> {
    let digits = text.trim_end_matches('=');
    if !text.len().is_multiple_of(4) || text.len() - digits.len() > 2 {
        return None;
    }
    let mut bytes = Vec::with_capacity(text.len() / 4 * 3);
    let (mut buffer, mut bits) = (0_u32, 0);
    for digit in digits.bytes() {
        let value = match digit {
            b'A'..=b'Z' => digit - b'A',
            b'a'..=b'z' => digit - b'a' + 26,
            b'0'..=b'9' => digit - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        buffer = buffer << 6 | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Some(bytes)
}
