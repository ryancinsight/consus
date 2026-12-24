//! FITS table column value decoding.
//!
//! Authoritative decoder for FITS table column cell values.
//! - `FitsColumnValue`: decoded value for one column cell.
//! - `decode_binary_column`: decode one column from a binary table row buffer.
//! - `decode_ascii_column`: decode one column from an ASCII table row buffer.
//!
//! ## FITS Standard Reference
//!
//! Binary table encodings per FITS Standard 4.0 section 7.3.
//! - All multi-byte integers and floats are stored big-endian.
//! - Logical: b'T' = true, b'F' / 0x00 = false, other nonzero = true.
//! - Char: repeat ASCII bytes form one fixed-length string, which ends at the
//!   first NUL. `TDIMn` or an `rAw` format splits the field into strings that
//!   each end at their own NUL.
//! - Bit: repeat bits in ceil(repeat/8) bytes, MSB-first.
//! - A stored integer equal to `TNULLn` is undefined.
//!
//! ASCII table encodings per FITS Standard 4.0 section 7.2.
//! - A field equal to `TNULLn` is undefined. Any other blank numeric field is 0.
//! - `F`, `E`, and `D` fields read alike. The exponent letter is `E`, `D`, or
//!   absent before a sign.
//! - A real field without a decimal point has an implicit one before its last
//!   `d` digits, `d` from `Fw.d`.
//!
//! ## Invariants
//!
//! For `decode_binary_column`: `row.len() >= col.col_offset() + col.byte_width()`
//! For `decode_ascii_column`: `row.len() >= col.col_offset() + col.byte_width()`

#[cfg(feature = "alloc")]
use core::fmt::Write;

use consus_core::{Error, Result};

use crate::types::format::{AsciiFormatCode, BinaryFormatCode, binary_format_element_size};

use super::FitsTableColumn;

/// Decoded value for a single FITS table column cell.
///
/// Variants correspond to FITS binary table format codes (FITS Standard 4.0 section 7.3)
/// and ASCII table format categories (section 7.2). Multi-byte numeric values are decoded
/// to native byte order from the big-endian FITS file representation.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub enum FitsColumnValue {
    /// `L`: FITS logical. b'T' = true; b'F' or 0x00 = false; other nonzero = true.
    Logical(bool),
    /// `X`: Bit array. `bits` is the repeat count; `bytes` = ceil(bits/8) bytes, MSB-first.
    Bits {
        bits: usize,
        bytes: alloc::vec::Vec<u8>,
    },
    /// `B`: Unsigned byte.
    UInt8(u8),
    /// `I`: Big-endian signed 16-bit integer.
    Int16(i16),
    /// `J`: Big-endian signed 32-bit integer.
    Int32(i32),
    /// `K`: Big-endian signed 64-bit integer.
    Int64(i64),
    /// `A` / ASCII string: fixed-length ASCII string. In a binary table it ends
    /// at the first NUL. Trailing spaces stripped.
    Chars(alloc::string::String),
    /// `E`: Big-endian IEEE 754 f32.
    Float32(f32),
    /// `D`: Big-endian IEEE 754 f64.
    Float64(f64),
    /// `C`: Big-endian complex f32. 8 bytes = [real:f32 be][imag:f32 be].
    Complex32 { real: f32, imag: f32 },
    /// `M`: Big-endian complex f64. 16 bytes = [real:f64 be][imag:f64 be].
    Complex64 { real: f64, imag: f64 },
    /// `P`: 32-bit heap descriptor. 8 bytes = [count:i32 be][offset:i32 be].
    Descriptor32 { count: i32, offset: i32 },
    /// `Q`: 64-bit heap descriptor. 16 bytes = [count:i64 be][offset:i64 be].
    Descriptor64 { count: i64, offset: i64 },
    /// Array of repeat > 1 scalar values (L, B, I, J, K, E, D, C, M), or of the
    /// strings that `TDIMn` or an `rAw` format packs into one A field.
    /// Not used for X (Bits).
    Array(alloc::vec::Vec<FitsColumnValue>),
    /// The table marks this value as undefined: the field, or the stored B, I,
    /// J, or K element, equals `TNULLn`.
    Undefined,
}
/// Decode one column cell from a binary table row buffer.
///
/// Extracts `row[col.col_offset()..col.col_offset() + col.byte_width()]`
/// and decodes per FITS Standard 4.0 section 7.3.
///
/// ## Errors
/// - `BufferTooSmall` if `row` is shorter than `col_offset + byte_width`.
/// - `InvalidFormat` if `column.format()` is not a valid TFORM string, or if a
///   character field holds bytes that are not UTF-8.
#[cfg(feature = "alloc")]
pub fn decode_binary_column(row: &[u8], column: &FitsTableColumn) -> Result<FitsColumnValue> {
    let col_offset = column.col_offset();
    let byte_width = column.byte_width();
    let end = col_offset.checked_add(byte_width).ok_or(Error::Overflow)?;
    let cell = row.get(col_offset..end).ok_or(Error::BufferTooSmall {
        required: end,
        provided: row.len(),
    })?;
    let tform = column.binary_tform()?;
    let (repeat, code) = (tform.repeat(), tform.code());

    // Bit and Char have special repeat semantics not handled by the scalar path.
    match code {
        BinaryFormatCode::Bit => {
            return Ok(FitsColumnValue::Bits {
                bits: repeat,
                bytes: cell.to_vec(),
            });
        }
        BinaryFormatCode::Char => {
            return match column.string_array() {
                // Any characters after the last string are fill.
                Some(strings) if strings.count != 1 => cell
                    .chunks_exact(strings.width)
                    .take(strings.count)
                    .map(|chars| decode_chars(chars, column))
                    .collect::<Result<_>>()
                    .map(FitsColumnValue::Array),
                Some(strings) => decode_chars(&cell[..strings.width.min(cell.len())], column),
                None => decode_chars(cell, column),
            };
        }
        _ => {}
    }

    let null = column.null_integer();
    let elem_size = binary_format_element_size(code);
    if repeat == 1 {
        decode_scalar_binary(code, cell).map(|value| undefined_if_null(value, null))
    } else {
        // `repeat` is the count from the `TFORMn` card, bounded only by what a
        // 20-digit card can express. Each element must be backed by
        // `elem_size` real bytes inside `cell`, which is already materialized,
        // so the cell's own length is the exact bound on the reservation. The
        // loop below still reports the shortfall as `BufferTooSmall`; clamping
        // here only stops the count from choosing the allocation.
        let mut values = alloc::vec::Vec::with_capacity(repeat.min(cell.len() / elem_size.max(1)));
        for i in 0..repeat {
            let start = i.checked_mul(elem_size).ok_or(Error::Overflow)?;
            let stop = start.checked_add(elem_size).ok_or(Error::Overflow)?;
            let slice = cell.get(start..stop).ok_or(Error::BufferTooSmall {
                required: stop,
                provided: cell.len(),
            })?;
            values.push(undefined_if_null(decode_scalar_binary(code, slice)?, null));
        }
        Ok(FitsColumnValue::Array(values))
    }
}

/// Decode the bytes of one binary-table string.
///
/// The string ends at the first NUL, and what follows it is undefined (FITS 4.0
/// section 7.3.3.1). astropy fills short strings with NULs, and other writers
/// use spaces.
#[cfg(feature = "alloc")]
fn decode_chars(field: &[u8], column: &FitsTableColumn) -> Result<FitsColumnValue> {
    let end = field
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(field.len());
    let text = core::str::from_utf8(&field[..end]).map_err(|error| Error::InvalidFormat {
        message: alloc::format!(
            "character field of FITS table column {} is not ASCII: byte 0x{:02x}",
            column.index(),
            field[error.valid_up_to()]
        ),
    })?;
    Ok(FitsColumnValue::Chars(text.trim_end_matches(' ').into()))
}

/// Replace a stored integer that equals the `TNULLn` sentinel.
#[cfg(feature = "alloc")]
fn undefined_if_null(value: FitsColumnValue, null: Option<i64>) -> FitsColumnValue {
    let stored = match value {
        FitsColumnValue::UInt8(stored) => i64::from(stored),
        FitsColumnValue::Int16(stored) => i64::from(stored),
        FitsColumnValue::Int32(stored) => i64::from(stored),
        FitsColumnValue::Int64(stored) => stored,
        _ => return value,
    };
    if null == Some(stored) {
        FitsColumnValue::Undefined
    } else {
        value
    }
}

/// Decode one column cell from an ASCII table row buffer.
///
/// Extracts `row[col.col_offset()..col.col_offset() + col.byte_width()]`,
/// interprets as ASCII, trims whitespace, and parses per the column's
/// FITS Standard 4.0 section 7.2 format code. A field equal to `TNULLn` is
/// [`FitsColumnValue::Undefined`], and any other blank numeric field is 0.
///
/// ## Errors
/// - `BufferTooSmall` if `row` is shorter than `col_offset + byte_width`.
/// - `InvalidFormat` if the field content cannot be parsed for numeric types,
///   or if `column.format()` has no field width.
/// - `UnsupportedFeature` for unrecognised format codes.
#[cfg(feature = "alloc")]
pub fn decode_ascii_column(row: &[u8], column: &FitsTableColumn) -> Result<FitsColumnValue> {
    let col_offset = column.col_offset();
    let byte_width = column.byte_width();
    let end = col_offset.checked_add(byte_width).ok_or(Error::Overflow)?;
    let cell = row.get(col_offset..end).ok_or(Error::BufferTooSmall {
        required: end,
        provided: row.len(),
    })?;
    let trimmed = core::str::from_utf8(cell.trim_ascii()).map_err(|_| Error::InvalidFormat {
        #[cfg(feature = "alloc")]
        message: "ASCII table column contains non-UTF-8 bytes".into(),
    })?;

    let tform = column.ascii_tform()?;
    // `TNULLn` is space-filled to the field width, on either side: writers
    // differ on how they justify it.
    if column.null().is_some_and(|null| null.trim() == trimmed) {
        return Ok(FitsColumnValue::Undefined);
    }

    match tform.code {
        AsciiFormatCode::Char => Ok(FitsColumnValue::Chars(trimmed.into())),
        // "A blank field has value 0" (FITS 4.0 section 7.2.5).
        AsciiFormatCode::Integer if trimmed.is_empty() => Ok(FitsColumnValue::Int64(0)),
        AsciiFormatCode::Integer => {
            trimmed
                .parse()
                .map(FitsColumnValue::Int64)
                .map_err(|_| Error::InvalidFormat {
                    message: alloc::format!("cannot parse ASCII integer field: '{trimmed}'"),
                })
        }
        AsciiFormatCode::Real | AsciiFormatCode::DoubleReal if trimmed.is_empty() => {
            Ok(FitsColumnValue::Float64(0.0))
        }
        AsciiFormatCode::Real | AsciiFormatCode::DoubleReal => {
            parse_ascii_real(trimmed, tform.code, tform.decimals)
                .map(FitsColumnValue::Float64)
                .ok_or_else(|| Error::InvalidFormat {
                    message: alloc::format!("cannot parse ASCII real field: '{trimmed}'"),
                })
        }
    }
}

/// Parse an `Fw.d`, `Ew.d`, or `Dw.d` field without its surrounding spaces.
///
/// FITS 4.0 section 7.2.5: a decimal number, then an optional exponent written
/// as `E` or `D` and an integer, or as a signed integer alone. A number without
/// a decimal point has an implicit one before its last `decimals` digits,
/// whether or not an exponent follows.
#[cfg(feature = "alloc")]
fn parse_ascii_real(field: &str, format: AsciiFormatCode, decimals: usize) -> Option<f64> {
    // Rust reads a number with an `E` exponent or none. Only a missing point
    // can give that number another value here.
    if format != AsciiFormatCode::DoubleReal
        && let Ok(value) = field.parse()
        && (decimals == 0 || field.contains('.'))
    {
        return Some(value);
    }

    let mantissa_end = field
        .bytes()
        .enumerate()
        .position(|(index, byte)| match byte {
            b'E' | b'e' | b'D' | b'd' => true,
            b'+' | b'-' => index > 0,
            _ => false,
        })
        .unwrap_or(field.len());
    let (mantissa, exponent) = field.split_at(mantissa_end);
    let digits = mantissa.strip_prefix(['+', '-']).unwrap_or(mantissa);
    if !digits.starts_with(|c: char| c.is_ascii_digit() || c == '.') {
        // "nan" and "inf", which the standard forbids and astropy writes.
        return field.parse().ok();
    }

    let mut text = alloc::string::String::with_capacity(field.len() + 8);
    text.push_str(mantissa);
    text.push('e');
    let exponent = match exponent.strip_prefix(['E', 'e', 'D', 'd']) {
        Some(exponent) => exponent,
        None if exponent.is_empty() => "0",
        None => exponent,
    };
    if decimals == 0 || mantissa.contains('.') {
        text.push_str(exponent);
    } else {
        // Moving the point is an exponent shift, so the decimal-to-binary
        // conversion is the only rounding. Parsing and then dividing by 10^d
        // can round twice.
        let shifted = exponent
            .parse::<i64>()
            .ok()?
            .checked_sub(i64::try_from(decimals).ok()?)?;
        write!(text, "{shifted}").ok()?;
    }
    text.parse().ok()
}

/// Read one big-endian fixed-width scalar, or report a short buffer.
///
/// FITS stores every multi-byte integer and float big-endian (FITS Standard
/// 4.0 section 7.3); the order is named here rather than defaulted.
#[cfg(feature = "alloc")]
fn read_be<T: consus_core::EndianScalar>(bytes: &[u8]) -> Result<T> {
    consus_core::read_integer::<T>(bytes, consus_core::ByteOrder::BigEndian).ok_or(
        Error::BufferTooSmall {
            required: T::BYTE_WIDTH,
            provided: bytes.len(),
        },
    )
}

/// Decode exactly one scalar element for the given `BinaryFormatCode`.
///
/// `bytes` must be `binary_format_element_size(code)` bytes.
/// Callers must NOT pass `Bit` or `Char` -- those are handled in `decode_binary_column`.
#[cfg(feature = "alloc")]
fn decode_scalar_binary(code: BinaryFormatCode, bytes: &[u8]) -> Result<FitsColumnValue> {
    match code {
        BinaryFormatCode::Logical => {
            let b = *bytes.first().ok_or(Error::BufferTooSmall {
                required: 1,
                provided: 0,
            })?;
            // FITS: b'T' (0x54) = true, b'F' (0x46) = false, 0x00 = undefined/false.
            Ok(FitsColumnValue::Logical(b != 0 && b != b'F'))
        }
        BinaryFormatCode::UnsignedByte => {
            let b = *bytes.first().ok_or(Error::BufferTooSmall {
                required: 1,
                provided: 0,
            })?;
            Ok(FitsColumnValue::UInt8(b))
        }
        BinaryFormatCode::Int16 => Ok(FitsColumnValue::Int16(read_be::<i16>(bytes)?)),
        BinaryFormatCode::Int32 => Ok(FitsColumnValue::Int32(read_be::<i32>(bytes)?)),
        BinaryFormatCode::Int64 => Ok(FitsColumnValue::Int64(read_be::<i64>(bytes)?)),
        BinaryFormatCode::Float32 => Ok(FitsColumnValue::Float32(read_be::<f32>(bytes)?)),
        BinaryFormatCode::Float64 => Ok(FitsColumnValue::Float64(read_be::<f64>(bytes)?)),
        BinaryFormatCode::Complex32 => {
            if bytes.len() < 8 {
                return Err(Error::BufferTooSmall {
                    required: 8,
                    provided: bytes.len(),
                });
            }
            let real = f32::from_be_bytes(
                bytes[0..4]
                    .try_into()
                    .expect("4-byte slice for f32 deserialization"),
            );
            let imag = f32::from_be_bytes(
                bytes[4..8]
                    .try_into()
                    .expect("4-byte slice for f32 deserialization"),
            );
            Ok(FitsColumnValue::Complex32 { real, imag })
        }
        BinaryFormatCode::Complex64 => {
            if bytes.len() < 16 {
                return Err(Error::BufferTooSmall {
                    required: 16,
                    provided: bytes.len(),
                });
            }
            let real = f64::from_be_bytes(
                bytes[0..8]
                    .try_into()
                    .expect("8-byte slice for f64 deserialization"),
            );
            let imag = f64::from_be_bytes(
                bytes[8..16]
                    .try_into()
                    .expect("8-byte slice for f64 deserialization"),
            );
            Ok(FitsColumnValue::Complex64 { real, imag })
        }
        BinaryFormatCode::Descriptor32 => {
            if bytes.len() < 8 {
                return Err(Error::BufferTooSmall {
                    required: 8,
                    provided: bytes.len(),
                });
            }
            let count = i32::from_be_bytes(
                bytes[0..4]
                    .try_into()
                    .expect("4-byte slice for i32 deserialization"),
            );
            let offset = i32::from_be_bytes(
                bytes[4..8]
                    .try_into()
                    .expect("4-byte slice for i32 deserialization"),
            );
            Ok(FitsColumnValue::Descriptor32 { count, offset })
        }
        BinaryFormatCode::Descriptor64 => {
            if bytes.len() < 16 {
                return Err(Error::BufferTooSmall {
                    required: 16,
                    provided: bytes.len(),
                });
            }
            let count = i64::from_be_bytes(
                bytes[0..8]
                    .try_into()
                    .expect("8-byte slice for i64 deserialization"),
            );
            let offset = i64::from_be_bytes(
                bytes[8..16]
                    .try_into()
                    .expect("8-byte slice for i64 deserialization"),
            );
            Ok(FitsColumnValue::Descriptor64 { count, offset })
        }
        BinaryFormatCode::Bit | BinaryFormatCode::Char => Err(Error::UnsupportedFeature {
            #[cfg(feature = "alloc")]
            feature: "Bit/Char must be decoded via decode_binary_column".into(),
        }),
    }
}
#[cfg(all(test, feature = "alloc"))]
mod tests {
    use alloc::{borrow::ToOwned, vec::Vec};

    use super::*;
    use consus_core::Datatype;
    use consus_core::test_support::assert_rejects;

    fn col(format: &str, byte_width: usize, col_offset: usize) -> FitsTableColumn {
        col_with_null(format, byte_width, col_offset, None)
    }

    fn col_with_null(
        format: &str,
        byte_width: usize,
        col_offset: usize,
        null: Option<&str>,
    ) -> FitsTableColumn {
        use crate::unit::{ByteWidth, ColumnOffset, FitsScaling, FitsTableColumnParts};
        FitsTableColumn::from_parts(FitsTableColumnParts {
            index: 1,
            name: None,
            format: format.to_owned(),
            datatype: Datatype::Boolean,
            byte_width: ByteWidth::new(byte_width),
            column_offset: ColumnOffset::new(col_offset),
            unit: None,
            display: None,
            null_sentinel: null.map(Into::into),
            scaling: FitsScaling::identity(),
        })
    }

    #[test]
    fn binary_logical_t_is_true() {
        let row = vec![b'T'];
        assert_eq!(
            decode_binary_column(&row, &col("1L", 1, 0)).unwrap(),
            FitsColumnValue::Logical(true)
        );
    }

    #[test]
    fn binary_logical_f_is_false() {
        let row = vec![b'F'];
        assert_eq!(
            decode_binary_column(&row, &col("1L", 1, 0)).unwrap(),
            FitsColumnValue::Logical(false)
        );
    }

    #[test]
    fn binary_logical_zero_is_false() {
        let row = vec![0x00u8];
        assert_eq!(
            decode_binary_column(&row, &col("1L", 1, 0)).unwrap(),
            FitsColumnValue::Logical(false)
        );
    }

    #[test]
    fn binary_bit_array_8bits() {
        let row = vec![0b1010_1010u8];
        assert_eq!(
            decode_binary_column(&row, &col("8X", 1, 0)).unwrap(),
            FitsColumnValue::Bits {
                bits: 8,
                bytes: vec![0b1010_1010u8]
            }
        );
    }

    #[test]
    fn binary_bit_array_partial() {
        let row = vec![0b1110_0000u8];
        assert_eq!(
            decode_binary_column(&row, &col("3X", 1, 0)).unwrap(),
            FitsColumnValue::Bits {
                bits: 3,
                bytes: vec![0b1110_0000u8]
            }
        );
    }

    #[test]
    fn binary_uint8() {
        let row = vec![42u8];
        assert_eq!(
            decode_binary_column(&row, &col("1B", 1, 0)).unwrap(),
            FitsColumnValue::UInt8(42)
        );
    }

    #[test]
    fn binary_int16() {
        let row = 1000_i16.to_be_bytes().to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("1I", 2, 0)).unwrap(),
            FitsColumnValue::Int16(1000)
        );
    }

    #[test]
    fn binary_int16_negative() {
        let row = (-1_i16).to_be_bytes().to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("1I", 2, 0)).unwrap(),
            FitsColumnValue::Int16(-1)
        );
    }

    #[test]
    fn binary_int32() {
        let row = 70_000_i32.to_be_bytes().to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("1J", 4, 0)).unwrap(),
            FitsColumnValue::Int32(70_000)
        );
    }

    #[test]
    fn binary_int64() {
        let row = 1_000_000_000_i64.to_be_bytes().to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("1K", 8, 0)).unwrap(),
            FitsColumnValue::Int64(1_000_000_000)
        );
    }
    #[test]
    fn binary_char_three_bytes() {
        let row = b"ABC".to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("3A", 3, 0)).unwrap(),
            FitsColumnValue::Chars("ABC".to_owned())
        );
    }

    #[test]
    fn binary_char_trailing_spaces_stripped() {
        let row = b"HI  ".to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("4A", 4, 0)).unwrap(),
            FitsColumnValue::Chars("HI".to_owned())
        );
    }

    #[test]
    fn binary_char_ends_at_the_first_nul() {
        // FITS 4.0 section 7.3.3.1. A leading NUL is the null string, and the
        // bytes after a NUL are undefined, so they are not checked.
        for (row, expected) in [
            (&b"ok\0\0"[..], "ok"),
            (b"ab\0c", "ab"),
            (b"\0abc", ""),
            (b"a \0 ", "a"),
            (b"ab\0\xe9", "ab"),
        ] {
            assert_eq!(
                decode_binary_column(row, &col("4A", 4, 0)).unwrap(),
                FitsColumnValue::Chars(expected.to_owned()),
                "{row:?}"
            );
        }
    }

    #[test]
    fn binary_char_reports_bytes_that_are_not_text() {
        // Latin-1 "é". The error names it. The old result was an empty string.
        let result = decode_binary_column(b"a\xe9  ", &col("4A", 4, 0));
        assert_rejects(
            &result,
            "invalid format: character field of FITS table column 1 is not ASCII: byte 0xe9",
        );
    }

    #[test]
    fn binary_char_substrings_each_end_at_their_own_nul() {
        // `rAw`, with the NUL fill that astropy gives these four strings.
        let row = b"ab\0\0\0cd\0\0\0\0\0\0\0\0gh\0\0\0";
        assert_eq!(
            decode_binary_column(row, &col("20A5", 20, 0)).unwrap(),
            FitsColumnValue::Array(
                ["ab", "cd", "", "gh"]
                    .map(|text| FitsColumnValue::Chars(text.to_owned()))
                    .into()
            )
        );
    }

    #[test]
    fn binary_integers_equal_to_tnull_are_undefined() {
        use FitsColumnValue::{Array, Float32, Int16, Int32, Int64, UInt8, Undefined};

        let cases: [(&str, &str, Vec<u8>, FitsColumnValue); 8] = [
            ("B", "255", vec![255], Undefined),
            ("B", "255", vec![254], UInt8(254)),
            ("I", "-1", (-1_i16).to_be_bytes().into(), Undefined),
            ("I", "65535", (-1_i16).to_be_bytes().into(), Int16(-1)),
            ("J", "-999", (-999_i32).to_be_bytes().into(), Undefined),
            (
                "K",
                "-9223372036854775808",
                i64::MIN.to_be_bytes().into(),
                Undefined,
            ),
            (
                "3J",
                "0",
                [5_i32, 0, 7].map(i32::to_be_bytes).concat(),
                Array(vec![Int32(5), Undefined, Int32(7)]),
            ),
            // TNULLn applies to integers only (FITS 4.0 section 7.3.2).
            ("E", "0", 0_f32.to_be_bytes().into(), Float32(0.0)),
        ];
        for (format, null, row, expected) in cases {
            let column = col_with_null(format, row.len(), 0, Some(null));
            assert_eq!(
                decode_binary_column(&row, &column).unwrap(),
                expected,
                "{format} {null}"
            );
        }
        let text = col_with_null("K", 8, 0, Some("N/A"));
        assert_eq!(
            decode_binary_column(&7_i64.to_be_bytes(), &text).unwrap(),
            Int64(7)
        );
    }

    #[test]
    fn binary_float32() {
        let row = 1.5_f32.to_be_bytes().to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("1E", 4, 0)).unwrap(),
            FitsColumnValue::Float32(1.5)
        );
    }

    #[test]
    fn binary_float64() {
        let row = 3.125_f64.to_be_bytes().to_vec();
        assert_eq!(
            decode_binary_column(&row, &col("1D", 8, 0)).unwrap(),
            FitsColumnValue::Float64(3.125)
        );
    }

    #[test]
    fn binary_complex32() {
        let mut row = alloc::vec::Vec::new();
        row.extend_from_slice(&1.0_f32.to_be_bytes());
        row.extend_from_slice(&2.0_f32.to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("1C", 8, 0)).unwrap(),
            FitsColumnValue::Complex32 {
                real: 1.0,
                imag: 2.0
            }
        );
    }

    #[test]
    fn binary_complex64() {
        let mut row = alloc::vec::Vec::new();
        row.extend_from_slice(&3.125_f64.to_be_bytes());
        row.extend_from_slice(&1.41_f64.to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("1M", 16, 0)).unwrap(),
            FitsColumnValue::Complex64 {
                real: 3.125,
                imag: 1.41
            }
        );
    }

    #[test]
    fn binary_descriptor32() {
        let mut row = alloc::vec::Vec::new();
        row.extend_from_slice(&3_i32.to_be_bytes());
        row.extend_from_slice(&100_i32.to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("1P", 8, 0)).unwrap(),
            FitsColumnValue::Descriptor32 {
                count: 3,
                offset: 100
            }
        );
    }

    #[test]
    fn binary_descriptor64() {
        let mut row = alloc::vec::Vec::new();
        row.extend_from_slice(&5_i64.to_be_bytes());
        row.extend_from_slice(&200_i64.to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("1Q", 16, 0)).unwrap(),
            FitsColumnValue::Descriptor64 {
                count: 5,
                offset: 200
            }
        );
    }
    #[test]
    fn binary_array_of_int32() {
        let mut row = alloc::vec::Vec::new();
        row.extend_from_slice(&10_i32.to_be_bytes());
        row.extend_from_slice(&20_i32.to_be_bytes());
        row.extend_from_slice(&30_i32.to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("3J", 12, 0)).unwrap(),
            FitsColumnValue::Array(vec![
                FitsColumnValue::Int32(10),
                FitsColumnValue::Int32(20),
                FitsColumnValue::Int32(30),
            ])
        );
    }

    #[test]
    fn binary_array_of_float32() {
        let mut row = alloc::vec::Vec::new();
        row.extend_from_slice(&1.0_f32.to_be_bytes());
        row.extend_from_slice(&(-1.0_f32).to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("2E", 8, 0)).unwrap(),
            FitsColumnValue::Array(vec![
                FitsColumnValue::Float32(1.0),
                FitsColumnValue::Float32(-1.0),
            ])
        );
    }

    #[test]
    fn binary_array_of_logical() {
        let row = vec![b'T', b'F', b'T'];
        assert_eq!(
            decode_binary_column(&row, &col("3L", 3, 0)).unwrap(),
            FitsColumnValue::Array(vec![
                FitsColumnValue::Logical(true),
                FitsColumnValue::Logical(false),
                FitsColumnValue::Logical(true),
            ])
        );
    }

    #[test]
    fn binary_nonzero_col_offset() {
        let mut row = vec![0u8; 4];
        row.extend_from_slice(&42_i32.to_be_bytes());
        assert_eq!(
            decode_binary_column(&row, &col("1J", 4, 4)).unwrap(),
            FitsColumnValue::Int32(42)
        );
    }

    #[test]
    fn binary_buffer_too_small() {
        let row = vec![0u8; 2];
        let err = decode_binary_column(&row, &col("1J", 4, 0)).unwrap_err();
        assert!(matches!(
            err,
            Error::BufferTooSmall {
                required: 4,
                provided: 2
            }
        ));
    }

    #[test]
    fn binary_offset_past_end() {
        let row = vec![0u8; 4];
        let err = decode_binary_column(&row, &col("1J", 4, 4)).unwrap_err();
        assert!(matches!(err, Error::BufferTooSmall { .. }));
    }
    #[test]
    fn ascii_string_field() {
        let row = b"Hello   ".to_vec();
        assert_eq!(
            decode_ascii_column(&row, &col("A8", 8, 0)).unwrap(),
            FitsColumnValue::Chars("Hello".to_owned())
        );
    }

    #[test]
    fn ascii_string_all_spaces() {
        let row = b"    ".to_vec();
        assert_eq!(
            decode_ascii_column(&row, &col("A4", 4, 0)).unwrap(),
            FitsColumnValue::Chars("".to_owned())
        );
    }

    #[test]
    fn ascii_integer_field() {
        let row = b"       123".to_vec();
        assert_eq!(
            decode_ascii_column(&row, &col("I10", 10, 0)).unwrap(),
            FitsColumnValue::Int64(123)
        );
    }

    #[test]
    fn ascii_integer_negative() {
        let row = b"      -456".to_vec();
        assert_eq!(
            decode_ascii_column(&row, &col("I10", 10, 0)).unwrap(),
            FitsColumnValue::Int64(-456)
        );
    }

    #[test]
    fn ascii_float_f_format() {
        let row = b"  3.125000".to_vec();
        let val = decode_ascii_column(&row, &col("F10.5", 10, 0)).unwrap();
        if let FitsColumnValue::Float64(v) = val {
            assert_eq!(v, 3.125);
        } else {
            panic!("expected Float64");
        }
    }

    #[test]
    fn ascii_scientific_e_format() {
        let row = b"  1.5000000E+02".to_vec();
        assert_eq!(
            decode_ascii_column(&row, &col("E16.7", 15, 0)).unwrap(),
            FitsColumnValue::Float64(150.0)
        );
    }

    #[test]
    fn ascii_real_without_a_point_has_an_implicit_one() {
        // FITS 4.0 section 7.2.5. The point goes before the last `d` digits,
        // with or without an exponent, and an explicit point overrides `d`.
        // The expected values are the decimal literals that result. astropy
        // 8.0.3 is not a reference here: it ignores `d`.
        for (format, field, expected) in [
            ("F8.3", "   12345", 12.345),
            ("F8.3", "12345   ", 12.345),
            ("F8.3", "  12.345", 12.345),
            ("F8.3", "  -12345", -12.345),
            ("F8.3", "  +12345", 12.345),
            ("F8.3", "       7", 0.007),
            ("F8.3", "    5.  ", 5.0),
            ("F8.0", "   12345", 12345.0),
            ("F8", "   12345", 12345.0),
            ("E12.4", "       12345", 1.2345),
            ("E12.4", "     12345E2", 123.45),
            ("E12.4", "    12345E-2", 0.012345),
            ("E12.4", "  1.2345E+02", 123.45),
            ("E12.4", "     12345+2", 123.45),
            ("E12.4", "    1.2345-2", 0.012345),
            ("D12.4", "    12345D+2", 123.45),
            ("D12.4", "  1.2345d+02", 123.45),
            // Parsing these 20 digits and then dividing by 1e17 rounds twice and
            // lands on the neighbouring f64.
            ("D25.17", "     67515448340910453820", 675.1544834091045),
        ] {
            assert_eq!(
                decode_ascii_column(field.as_bytes(), &col(format, field.len(), 0)).unwrap(),
                FitsColumnValue::Float64(expected),
                "{format} {field:?}"
            );
        }
    }

    #[test]
    fn ascii_real_rejects_what_is_not_a_number() {
        for field in ["1.2.3", "12 34", "E5", "1E", "1D+", "1+", "-", "."] {
            let result = decode_ascii_column(field.as_bytes(), &col("E12.4", field.len(), 0));
            assert!(
                matches!(result, Err(Error::InvalidFormat { .. })),
                "{field:?}: {result:?}"
            );
        }
        // astropy writes NaN as this text.
        let nan = decode_ascii_column(b"     nan", &col("F8.3", 8, 0)).unwrap();
        assert!(matches!(nan, FitsColumnValue::Float64(value) if value.is_nan()));
    }

    #[test]
    fn ascii_blank_numeric_fields_are_zero_unless_tnull_is_blank() {
        use FitsColumnValue::{Float64, Int64, Undefined};

        // "A blank field has value 0" (FITS 4.0 section 7.2.5).
        for (format, null, field, expected) in [
            ("I8", None, "        ", Int64(0)),
            ("F8.3", None, "        ", Float64(0.0)),
            ("I8", Some("---"), "        ", Int64(0)),
            ("I8", Some(""), "        ", Undefined),
            ("I8", Some("---"), "     ---", Undefined),
            ("I8", Some("---"), "---     ", Undefined),
            ("F8.3", Some("-99.999"), " -99.999", Undefined),
            ("F8.3", Some("-99.999"), " -99.998", Float64(-99.998)),
            ("A8", Some("NULL"), "NULL    ", Undefined),
        ] {
            assert_eq!(
                decode_ascii_column(field.as_bytes(), &col_with_null(format, 8, 0, null)).unwrap(),
                expected,
                "{format} {null:?} {field:?}"
            );
        }
    }

    #[test]
    fn ascii_format_without_a_width_is_not_read_as_blank() {
        assert_rejects(
            &decode_ascii_column(b"12345", &col("E", 0, 0)),
            "invalid format: missing ASCII field width in TFORM: E",
        );
    }

    #[test]
    fn ascii_fortran_d_notation() {
        let row = b"  1.5000000D+02".to_vec();
        assert_eq!(
            decode_ascii_column(&row, &col("D16.7", 15, 0)).unwrap(),
            FitsColumnValue::Float64(150.0)
        );
    }

    #[test]
    fn ascii_nonzero_col_offset() {
        let mut row = b"SKIP".to_vec();
        row.extend_from_slice(b"World   ");
        assert_eq!(
            decode_ascii_column(&row, &col("A8", 8, 4)).unwrap(),
            FitsColumnValue::Chars("World".to_owned())
        );
    }

    #[test]
    fn ascii_buffer_too_small() {
        let row = b"Hi".to_vec();
        let err = decode_ascii_column(&row, &col("A8", 8, 0)).unwrap_err();
        assert!(matches!(
            err,
            Error::BufferTooSmall {
                required: 8,
                provided: 2
            }
        ));
    }

    #[test]
    fn ascii_integer_invalid() {
        let row = b"    notnum".to_vec();
        assert!(matches!(
            decode_ascii_column(&row, &col("I10", 10, 0)).unwrap_err(),
            Error::InvalidFormat { .. }
        ));
    }

    #[test]
    fn ascii_float_invalid() {
        let row = b"    notnum".to_vec();
        assert!(matches!(
            decode_ascii_column(&row, &col("F10.3", 10, 0)).unwrap_err(),
            Error::InvalidFormat { .. }
        ));
    }

    #[test]
    fn ascii_unsupported_format_code() {
        let row = b"  1234.0  ".to_vec();
        assert!(matches!(
            decode_ascii_column(&row, &col("G10.4", 10, 0)).unwrap_err(),
            Error::UnsupportedFeature { .. }
        ));
    }
}
