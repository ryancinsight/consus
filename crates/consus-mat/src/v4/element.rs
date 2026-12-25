//! MAT v4 variable element reader.
//!
//! Reads one variable record from a MAT v4 file byte slice and converts
//! it to the canonical [`MatArray`] representation.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

use consus_core::{ByteOrder, EndianScalar};

use crate::endian::{byte_order, decode_vec, swap_elements};
use crate::error::MatError;
use crate::model::{MatArray, MatCharArray, MatNumericArray, MatNumericClass};

use super::header::{V4Header, is_big_endian};

/// Map MAT v4 precision code to [`MatNumericClass`].
pub fn precision_to_class(precision: u8) -> MatNumericClass {
    match precision {
        0 => MatNumericClass::Double,
        1 => MatNumericClass::Single,
        2 => MatNumericClass::Int32,
        3 => MatNumericClass::Int16,
        4 => MatNumericClass::Uint16,
        5 => MatNumericClass::Uint8,
        _ => MatNumericClass::Double, // unreachable after header validation
    }
}

/// Decode the character codes of a text matrix stored with `precision`.
///
/// MATLAB 4 writes doubles, scipy writes bytes, and the format allows every
/// precision. The precision selects one loop that is compiled for it.
#[cfg(feature = "alloc")]
fn text_units(data: &[u8], precision: u8, order: ByteOrder) -> Result<Vec<u16>, MatError> {
    // Each closure returns the code unit and whether it equals the value.
    match precision {
        0 => code_units(data, order, |v: f64| (v as u16, f64::from(v as u16) == v)),
        1 => code_units(data, order, |v: f32| (v as u16, f32::from(v as u16) == v)),
        2 => code_units(data, order, |v: i32| (v as u16, i32::from(v as u16) == v)),
        3 => code_units(data, order, |v: i16| (v as u16, v >= 0)),
        4 => code_units(data, order, |v: u16| (v, true)),
        _ => code_units(data, order, |v: u8| (u16::from(v), true)),
    }
}

#[cfg(feature = "alloc")]
fn code_units<T: EndianScalar>(
    data: &[u8],
    order: ByteOrder,
    to_unit: impl Fn(T) -> (u16, bool),
) -> Result<Vec<u16>, MatError> {
    let mut exact = true;
    decode_vec(data, order, |value| {
        let (unit, is_unit) = to_unit(value);
        exact &= is_unit;
        unit
    })
    .filter(|_| exact)
    .ok_or_else(|| {
        MatError::InvalidFormat(String::from(
            "MAT v4 text matrix holds a value that is not a character code",
        ))
    })
}

/// Read one MAT v4 variable from `data` starting at `*pos`.
///
/// Returns `Ok(None)` when the slice is exhausted (EOF).
/// Advances `*pos` past the entire variable record on success.
#[cfg(feature = "alloc")]
pub fn read_v4_variable(
    data: &[u8],
    pos: &mut usize,
) -> Result<Option<(String, MatArray)>, MatError> {
    if *pos >= data.len() {
        return Ok(None);
    }
    let header_end = (*pos)
        .checked_add(20)
        .ok_or_else(|| MatError::InvalidFormat(String::from("MAT v4 header offset overflow")))?;
    if header_end > data.len() {
        return Err(MatError::InvalidFormat(String::from(
            "MAT v4 record truncated at header",
        )));
    }

    // Peek at the type code to determine byte order before full header parse.
    let big_endian = is_big_endian([data[*pos], data[*pos + 1], data[*pos + 2], data[*pos + 3]]);

    let hdr = V4Header::parse(data, pos, big_endian)?;
    let numel = hdr.mrows.checked_mul(hdr.ncols).ok_or_else(|| {
        MatError::InvalidFormat(alloc::format!(
            "MAT v4 dimensions overflow for variable '{}'",
            hdr.name
        ))
    })?;
    let data_len = numel.checked_mul(hdr.elem_size).ok_or_else(|| {
        MatError::InvalidFormat(alloc::format!(
            "MAT v4 data size overflow for variable '{}'",
            hdr.name
        ))
    })?;

    let real_end = (*pos).checked_add(data_len).ok_or_else(|| {
        MatError::InvalidFormat(alloc::format!(
            "MAT v4 real data range overflow for variable '{}'",
            hdr.name
        ))
    })?;
    if real_end > data.len() {
        return Err(MatError::InvalidFormat(alloc::format!(
            "MAT v4 real data truncated for variable '{}'",
            hdr.name
        )));
    }

    let real = &data[*pos..real_end];
    *pos = real_end;

    let imaginary = if hdr.imagf {
        let imag_end = (*pos).checked_add(data_len).ok_or_else(|| {
            MatError::InvalidFormat(alloc::format!(
                "MAT v4 imaginary data range overflow for variable '{}'",
                hdr.name
            ))
        })?;
        if imag_end > data.len() {
            return Err(MatError::InvalidFormat(alloc::format!(
                "MAT v4 imaginary data truncated for variable '{}'",
                hdr.name
            )));
        }
        let im = &data[*pos..imag_end];
        *pos = imag_end;
        Some(im)
    } else {
        None
    };

    let shape = alloc::vec![hdr.mrows, hdr.ncols];
    let array = match hdr.matrix_type {
        0 => {
            // Full numeric matrix (real or complex), normalized to little-endian.
            let normalize = |bytes: &[u8]| {
                let mut bytes = bytes.to_vec();
                if big_endian {
                    swap_elements(&mut bytes, hdr.elem_size);
                }
                bytes
            };
            MatArray::Numeric(MatNumericArray {
                class: precision_to_class(hdr.precision),
                shape,
                real_data: normalize(real),
                imag_data: imaginary.map(normalize),
            })
        }
        1 => {
            // Text matrix: each element is one character code (column-major).
            let units = text_units(real, hdr.precision, byte_order(big_endian))?;
            MatArray::Char(MatCharArray::new(shape, units)?)
        }
        2 => {
            return Err(MatError::UnsupportedFeature(String::from(
                "MAT v4 sparse matrices are not supported",
            )));
        }
        _ => {
            return Err(MatError::InvalidFormat(alloc::format!(
                "unknown MAT v4 matrix type {}",
                hdr.matrix_type
            )));
        }
    };

    Ok(Some((hdr.name, array)))
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    /// The hosted fuzz regression must return an error instead of overflowing
    /// while computing the MAT v4 real-data range.
    #[test]
    fn rejects_dimension_data_range_overflow() {
        let data = [
            0x02, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x41, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0xF0, 0x3F, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x32, 0x00, 0x02, 0x00, 0x00, 0x08, 0x4A,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x40, 0x00, 0x00, 0x00, 0x20, 0x00, 0x3F,
            0x14, 0x40, 0x00, 0x00, 0x00, 0x00, 0xAA, 0x00, 0x18, 0x40,
        ];
        let mut pos = 0;
        let err = read_v4_variable(&data, &mut pos).expect_err("hostile dimensions must fail");
        assert!(matches!(err, MatError::InvalidFormat(_)));
    }
}
