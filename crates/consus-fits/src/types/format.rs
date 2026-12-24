//! FITS binary table TFORM format code parsing and canonical Datatype mapping.
//!
//! ## Specification
//!
//! FITS Standard 4.0 defines binary table column format codes in the `TFORMn`
//! keywords. Each TFORM value has the form `rTa` where `r` is an optional
//! repeat count (defaults to 1), `T` is a single-character type code, and `a`
//! is optional further text. The variable-length array codes use `a` for the
//! element type and the longest array: `rPt(emax)` and `rQt(emax)`.
//! [`BinaryTform`] is the one parse of that grammar.
//!
//! ## Format Codes
//!
//! | Code | Meaning | Element bytes |
//! |------|---------|---------------|
//! | `L` | Logical (bool) | 1 |
//! | `X` | Bit (8 per byte, rounded up) | 1 |
//! | `B` | Unsigned byte | 1 |
//! | `I` | 16-bit integer | 2 |
//! | `J` | 32-bit integer | 4 |
//! | `K` | 64-bit integer | 8 |
//! | `A` | Character (fixed-length ASCII) | 1 |
//! | `E` | 32-bit IEEE float | 4 |
//! | `D` | 64-bit IEEE float | 8 |
//! | `C` | 32-bit complex | 8 |
//! | `M` | 64-bit complex | 16 |
//! | `P` | 32-bit array descriptor | 8 |
//! | `Q` | 64-bit array descriptor | 16 |
//!
//! ## Invariants
//!
//! - FITS stores all multi-byte numeric values in big-endian byte order.
//! - Every valid `TFORM` string maps to exactly one canonical `Datatype`.
//! - Invalid format codes produce `Error::InvalidFormat`.
//! - Repeat count defaults to 1 when absent.
//! - `A` type uses repeat count as string length, not array dimension.
//! - Scalar types with repeat > 1 wrap in `Datatype::Array`.
//! - `Compound` and `Array` variants require `alloc` feature.

#[cfg(feature = "alloc")]
use alloc::{boxed::Box, string::String, vec};

#[cfg(feature = "alloc")]
use core::num::NonZeroUsize;

use consus_core::{Error, Result};

#[cfg(feature = "alloc")]
use consus_core::{ByteOrder, Datatype, StringEncoding};

#[cfg(feature = "alloc")]
use consus_core::CompoundField;

/// FITS Standard 4.0 binary table column type code.
///
/// Each variant corresponds to exactly one TFORM format character.
/// FITS stores all multi-byte numeric values in big-endian byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryFormatCode {
    /// `L` — Logical (bool, 1 byte; 0 = false, nonzero = true).
    Logical,
    /// `X` — Bit array (unsigned, stored in 1-byte units).
    Bit,
    /// `B` — Unsigned byte (u8).
    UnsignedByte,
    /// `I` — 16-bit signed integer (i16, big-endian).
    Int16,
    /// `J` — 32-bit signed integer (i32, big-endian).
    Int32,
    /// `K` — 64-bit signed integer (i64, big-endian).
    Int64,
    /// `A` — Character (fixed-length ASCII string).
    Char,
    /// `E` — 32-bit IEEE 754 float (f32, big-endian).
    Float32,
    /// `D` — 64-bit IEEE 754 float (f64, big-endian).
    Float64,
    /// `C` — 32-bit complex (2 × f32, big-endian).
    Complex32,
    /// `M` — 64-bit complex (2 × f64, big-endian).
    Complex64,
    /// `P` — 32-bit array descriptor (count: i32 + offset: i32).
    Descriptor32,
    /// `Q` — 64-bit array descriptor (count: i64 + offset: i64).
    Descriptor64,
}

impl BinaryFormatCode {
    /// Return the single-character FITS format code for this variant.
    pub const fn to_char(self) -> char {
        match self {
            Self::Logical => 'L',
            Self::Bit => 'X',
            Self::UnsignedByte => 'B',
            Self::Int16 => 'I',
            Self::Int32 => 'J',
            Self::Int64 => 'K',
            Self::Char => 'A',
            Self::Float32 => 'E',
            Self::Float64 => 'D',
            Self::Complex32 => 'C',
            Self::Complex64 => 'M',
            Self::Descriptor32 => 'P',
            Self::Descriptor64 => 'Q',
        }
    }

    /// Classify a single FITS format character.
    const fn from_char(code: char) -> Option<Self> {
        Some(match code {
            'L' => Self::Logical,
            'X' => Self::Bit,
            'B' => Self::UnsignedByte,
            'I' => Self::Int16,
            'J' => Self::Int32,
            'K' => Self::Int64,
            'A' => Self::Char,
            'E' => Self::Float32,
            'D' => Self::Float64,
            'C' => Self::Complex32,
            'M' => Self::Complex64,
            'P' => Self::Descriptor32,
            'Q' => Self::Descriptor64,
            _ => return None,
        })
    }

    /// Whether this is a variable-length array descriptor (`P` or `Q`).
    const fn is_descriptor(self) -> bool {
        matches!(self, Self::Descriptor32 | Self::Descriptor64)
    }
}

/// A parsed binary-table `TFORMn` value.
///
/// ## Grammar
///
/// FITS 4.0 sections 7.3.1 and 7.3.5, read left to right:
///
/// ```text
/// r? T a?             20A   J   3X
/// r? (P|Q) t (emax)   1PJ(1800)   QD(2)
/// ```
///
/// The standard gives `a` no meaning except after `P` and `Q`, so other
/// trailing text is ignored. The `rAw` substring convention is the exception:
/// `w` is kept as [`BinaryTform::substring_len`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BinaryTform {
    repeat: usize,
    code: BinaryFormatCode,
    element_code: Option<BinaryFormatCode>,
    max_len: Option<usize>,
    substring_len: Option<usize>,
}

impl BinaryTform {
    /// Parse a `TFORMn` value.
    ///
    /// ## Errors
    ///
    /// Returns `Error::InvalidFormat` when:
    /// - the string is empty, or `T` is not a FITS binary table type code
    /// - the repeat count does not fit `usize`
    /// - a `P` or `Q` repeat count is above 1, or its element type is not a
    ///   type code that an array can hold
    ///
    /// `emax` only sizes read buffers. A missing or malformed one is `None`,
    /// not an error.
    pub fn parse(tform: &str) -> Result<Self> {
        let trimmed = tform.trim();
        if trimmed.is_empty() {
            return Err(Error::invalid_format("empty TFORM string"));
        }

        let (digits, rest) = split_digits(trimmed);
        let repeat = if digits.is_empty() {
            1
        } else {
            digits
                .parse()
                .map_err(|_| tform_error("invalid repeat count", tform))?
        };

        let (code, suffix) = split_code(rest, tform)?;
        let mut parsed = Self {
            repeat,
            code,
            element_code: None,
            max_len: None,
            substring_len: None,
        };

        if code.is_descriptor() {
            if repeat > 1 {
                return Err(tform_error(
                    "variable-length array repeat count above 1",
                    tform,
                ));
            }
            // A bare `P` omits the element type that the standard requires.
            // The descriptors stay readable without it.
            if !suffix.is_empty() {
                let (element, max) = split_code(suffix, tform)?;
                if element.is_descriptor() {
                    return Err(tform_error("nested variable-length array", tform));
                }
                parsed.element_code = Some(element);
                parsed.max_len = max
                    .strip_prefix('(')
                    .and_then(|text| text.split_once(')'))
                    .and_then(|(text, _)| text.trim().parse().ok());
            }
        } else if code == BinaryFormatCode::Char {
            parsed.substring_len = split_digits(suffix)
                .0
                .parse()
                .ok()
                .filter(|&width: &usize| width > 0 && width <= repeat);
        }

        Ok(parsed)
    }

    /// The repeat count `r`, 1 when omitted.
    ///
    /// For `X` this counts bits, and for `A` characters.
    pub const fn repeat(self) -> usize {
        self.repeat
    }

    /// The type code `T`.
    pub const fn code(self) -> BinaryFormatCode {
        self.code
    }

    /// The type `t` of the array elements that a `P` or `Q` descriptor points
    /// to in the heap.
    pub const fn element_code(self) -> Option<BinaryFormatCode> {
        self.element_code
    }

    /// `emax`: at least the length of the longest array in a `P` or `Q` column.
    pub const fn max_len(self) -> Option<usize> {
        self.max_len
    }

    /// The width `w` of each substring in an `rAw` character field.
    pub const fn substring_len(self) -> Option<usize> {
        self.substring_len
    }

    /// Bytes that one field occupies in a row.
    ///
    /// ## Errors
    ///
    /// Returns `Error::Overflow` when the width does not fit `usize`.
    pub fn byte_width(self) -> Result<usize> {
        binary_field_width(self.code, self.repeat).ok_or(Error::Overflow)
    }
}

/// Split `text` after its leading ASCII digits.
fn split_digits(text: &str) -> (&str, &str) {
    let end = text
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(text.len());
    text.split_at(end)
}

/// Split `text` after its first character, which must be a type code.
fn split_code<'a>(text: &'a str, tform: &str) -> Result<(BinaryFormatCode, &'a str)> {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return Err(tform_error("missing FITS binary table format code", tform));
    };
    match BinaryFormatCode::from_char(first) {
        Some(code) => Ok((code, chars.as_str())),
        None => {
            #[cfg(feature = "alloc")]
            {
                Err(Error::invalid_format(&alloc::format!(
                    "invalid FITS binary table format code: '{first}' in TFORM '{tform}'"
                )))
            }
            #[cfg(not(feature = "alloc"))]
            {
                Err(tform_error("invalid FITS binary table format code", tform))
            }
        }
    }
}

fn tform_error(what: &str, tform: &str) -> Error {
    #[cfg(feature = "alloc")]
    {
        Error::invalid_format(&alloc::format!("{what} in TFORM: {tform}"))
    }
    #[cfg(not(feature = "alloc"))]
    {
        let _ = tform;
        Error::invalid_format(what)
    }
}

/// Parse a FITS binary table TFORM string into (repeat_count, format_code).
///
/// This is [`BinaryTform::parse`] without the heap element type and lengths.
///
/// ## Errors
///
/// Returns `Error::InvalidFormat` if the string is not a FITS binary table
/// format, as [`BinaryTform::parse`] describes.
///
/// ## Examples
///
/// - `"1J"` → `(1, BinaryFormatCode::Int32)`
/// - `"20A"` → `(20, BinaryFormatCode::Char)`
/// - `"J"` → `(1, BinaryFormatCode::Int32)` (repeat defaults to 1)
/// - `"PJ(2)"` → `(1, BinaryFormatCode::Descriptor32)`
pub fn parse_binary_format(tform: &str) -> Result<(usize, BinaryFormatCode)> {
    BinaryTform::parse(tform).map(|parsed| (parsed.repeat, parsed.code))
}

/// ASCII-table `TFORMn` type code (FITS 4.0 Table 15).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AsciiFormatCode {
    /// `Aw`: character field.
    Char,
    /// `Iw`: decimal integer.
    Integer,
    /// `Fw.d`, `Ew.d`: real number.
    Real,
    /// `Dw.d`: real number. It reads like `Real`. Its exponent letter is
    /// usually `D`.
    DoubleReal,
}

/// A parsed ASCII-table `TFORMn` value: `Aw`, `Iw`, `Fw.d`, `Ew.d`, or `Dw.d`.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AsciiTform {
    pub(crate) code: AsciiFormatCode,
    /// `d`: digits after the implicit decimal point of a real field.
    pub(crate) decimals: usize,
}

#[cfg(feature = "alloc")]
impl AsciiTform {
    pub(crate) fn parse(tform: &str) -> Result<Self> {
        let (letter, width, decimals) = split_ascii_tform(tform);
        let code = match letter.map(|letter| letter.to_ascii_uppercase()) {
            Some('A') => AsciiFormatCode::Char,
            Some('I') => AsciiFormatCode::Integer,
            Some('F' | 'E') => AsciiFormatCode::Real,
            Some('D') => AsciiFormatCode::DoubleReal,
            Some(other) => {
                return Err(Error::UnsupportedFeature {
                    feature: alloc::format!("ASCII TFORM format code '{other}'"),
                });
            }
            None => return Err(tform_error("missing ASCII table format code", tform)),
        };
        // Without a width the field is empty, and an empty field reads as 0.
        if width == 0 {
            return Err(tform_error("missing ASCII field width", tform));
        }
        Ok(Self { code, decimals })
    }
}

/// The field width of an ASCII `TFORMn` value, 0 when it has none.
///
/// This accepts any type letter, so a column of an unsupported type still has
/// a position in the row and only its own decoding fails.
#[cfg(feature = "alloc")]
pub(crate) fn ascii_field_width(tform: &str) -> usize {
    split_ascii_tform(tform).1
}

/// Split an ASCII `TFORMn` value into its letter, `w`, and `d`.
#[cfg(feature = "alloc")]
fn split_ascii_tform(tform: &str) -> (Option<char>, usize, usize) {
    let mut chars = tform.trim().chars();
    let letter = chars.find(char::is_ascii_alphabetic);
    let (width, rest) = split_digits(chars.as_str());
    let decimals = rest
        .strip_prefix('.')
        .map_or("", |rest| split_digits(rest).0);
    (
        letter,
        width.parse().unwrap_or(0),
        decimals.parse().unwrap_or(0),
    )
}

/// Return the byte size of one element for the given format code.
///
/// A bit has no byte size of its own. `X` reports 1, the smallest `X` field.
/// Use [`binary_field_width`] for the width of a field.
///
/// ## Derivation
///
/// From FITS Standard 4.0 Table 7:
///
/// | Code | Bytes |
/// |------|-------|
/// | L | 1 |
/// | X | 1 |
/// | B | 1 |
/// | I | 2 |
/// | J | 4 |
/// | K | 8 |
/// | A | 1 |
/// | E | 4 |
/// | D | 8 |
/// | C | 8 |
/// | M | 16 |
/// | P | 8 |
/// | Q | 16 |
pub const fn binary_format_element_size(code: BinaryFormatCode) -> usize {
    match code {
        BinaryFormatCode::Logical => 1,
        BinaryFormatCode::Bit => 1,
        BinaryFormatCode::UnsignedByte => 1,
        BinaryFormatCode::Int16 => 2,
        BinaryFormatCode::Int32 => 4,
        BinaryFormatCode::Int64 => 8,
        BinaryFormatCode::Char => 1,
        BinaryFormatCode::Float32 => 4,
        BinaryFormatCode::Float64 => 8,
        BinaryFormatCode::Complex32 => 8,
        BinaryFormatCode::Complex64 => 16,
        BinaryFormatCode::Descriptor32 => 8,
        BinaryFormatCode::Descriptor64 => 16,
    }
}

/// Return the bytes that a field of `repeat` elements occupies in a row, or
/// `None` on overflow.
///
/// This is `repeat` times the element size, except that `X` packs 8 bits per
/// byte: an `rX` field is `ceil(r / 8)` bytes (FITS 4.0 section 7.3.3.1).
pub const fn binary_field_width(code: BinaryFormatCode, repeat: usize) -> Option<usize> {
    match code {
        BinaryFormatCode::Bit => Some(repeat.div_ceil(8)),
        _ => repeat.checked_mul(binary_format_element_size(code)),
    }
}

/// Map a `BinaryFormatCode` and repeat count to a canonical `Datatype`.
///
/// ## Mapping Specification
///
/// | Code | Datatype variant |
/// |------|-----------------|
/// | `L` | `Datatype::Boolean` |
/// | `X` | `Datatype::Opaque { size: ceil(repeat / 8), tag: Some("FITS_bit") }` |
/// | `B` | `Datatype::Integer { bits: 8, byte_order: BigEndian, signed: false }` |
/// | `I` | `Datatype::Integer { bits: 16, byte_order: BigEndian, signed: true }` |
/// | `J` | `Datatype::Integer { bits: 32, byte_order: BigEndian, signed: true }` |
/// | `K` | `Datatype::Integer { bits: 64, byte_order: BigEndian, signed: true }` |
/// | `A` | `Datatype::FixedString { length: repeat, encoding: Ascii }` |
/// | `E` | `Datatype::Float { bits: 32, byte_order: BigEndian }` |
/// | `D` | `Datatype::Float { bits: 64, byte_order: BigEndian }` |
/// | `C` | `Datatype::Complex { component_bits: 32, byte_order: BigEndian }` |
/// | `M` | `Datatype::Complex { component_bits: 64, byte_order: BigEndian }` |
/// | `P` | `Datatype::Compound { fields: [count(i32), offset(i32)], size: 8 }` |
/// | `Q` | `Datatype::Compound { fields: [count(i64), offset(i64)], size: 16 }` |
///
/// For `A`, the repeat count is the string length (not an array dimension).
/// For all other scalar types with `repeat > 1`, the result wraps in
/// `Datatype::Array { base, dims: [repeat] }`.
/// For `repeat == 1`, the scalar type is returned directly.
#[allow(clippy::result_large_err)]
#[cfg(feature = "alloc")]
pub fn binary_format_to_datatype(code: BinaryFormatCode, repeat: usize) -> Datatype {
    match code {
        BinaryFormatCode::Logical => Datatype::Boolean,
        BinaryFormatCode::Bit => Datatype::Opaque {
            size: repeat.div_ceil(8),
            #[cfg(feature = "alloc")]
            tag: Some(String::from("FITS_bit")),
        },
        BinaryFormatCode::UnsignedByte => Datatype::Integer {
            bits: nonzero(8),
            byte_order: ByteOrder::BigEndian,
            signed: false,
        },
        BinaryFormatCode::Int16 => Datatype::Integer {
            bits: nonzero(16),
            byte_order: ByteOrder::BigEndian,
            signed: true,
        },
        BinaryFormatCode::Int32 => Datatype::Integer {
            bits: nonzero(32),
            byte_order: ByteOrder::BigEndian,
            signed: true,
        },
        BinaryFormatCode::Int64 => Datatype::Integer {
            bits: nonzero(64),
            byte_order: ByteOrder::BigEndian,
            signed: true,
        },
        BinaryFormatCode::Char => Datatype::FixedString {
            length: repeat,
            encoding: StringEncoding::Ascii,
        },
        BinaryFormatCode::Float32 => Datatype::Float {
            bits: nonzero(32),
            byte_order: ByteOrder::BigEndian,
        },
        BinaryFormatCode::Float64 => Datatype::Float {
            bits: nonzero(64),
            byte_order: ByteOrder::BigEndian,
        },
        BinaryFormatCode::Complex32 => Datatype::Complex {
            component_bits: nonzero(32),
            byte_order: ByteOrder::BigEndian,
        },
        BinaryFormatCode::Complex64 => Datatype::Complex {
            component_bits: nonzero(64),
            byte_order: ByteOrder::BigEndian,
        },
        BinaryFormatCode::Descriptor32 => Datatype::Compound {
            fields: vec![
                CompoundField {
                    name: String::from("count"),
                    datatype: Datatype::Integer {
                        bits: nonzero(32),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    },
                    offset: 0,
                },
                CompoundField {
                    name: String::from("offset"),
                    datatype: Datatype::Integer {
                        bits: nonzero(32),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    },
                    offset: 4,
                },
            ],
            size: 8,
        },
        BinaryFormatCode::Descriptor64 => Datatype::Compound {
            fields: vec![
                CompoundField {
                    name: String::from("count"),
                    datatype: Datatype::Integer {
                        bits: nonzero(64),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    },
                    offset: 0,
                },
                CompoundField {
                    name: String::from("offset"),
                    datatype: Datatype::Integer {
                        bits: nonzero(64),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    },
                    offset: 8,
                },
            ],
            size: 16,
        },
    }
}

/// High-level function: parse a TFORM string and produce the canonical `Datatype`.
///
/// ## Semantics
///
/// - `A` type: repeat count becomes `FixedString { length: repeat }`.
/// - `X` type (bit): repeat count in bits becomes `Opaque { size }` in bytes,
///   `size = ceil(repeat / 8)`.
/// - `P` / `Q` types (descriptors): repeat count is not applied as array
///   dimension since descriptors are self-describing structures.
/// - All other scalar types with `repeat > 1`: wraps in
///   `Datatype::Array { base, dims: [repeat] }`.
/// - `repeat == 1`: returns the scalar type directly.
///
/// ## Errors
///
/// Returns `Error::InvalidFormat` for unrecognized format codes.
#[cfg(feature = "alloc")]
pub fn tform_to_datatype(tform: &str) -> Result<Datatype> {
    let (repeat, code) = parse_binary_format(tform)?;

    // Types that consume the repeat count internally (not as array dimension).
    let datatype = match code {
        // Character: repeat is the string length.
        BinaryFormatCode::Char => binary_format_to_datatype(code, repeat),
        // Bit: repeat bits pack into the opaque blob.
        BinaryFormatCode::Bit => binary_format_to_datatype(code, repeat),
        // Descriptors: structural types, repeat not used as array dim.
        BinaryFormatCode::Descriptor32 | BinaryFormatCode::Descriptor64 => {
            binary_format_to_datatype(code, repeat)
        }
        // All other types: wrap in Array if repeat > 1.
        _ => {
            let base = binary_format_to_datatype(code, 1);
            if repeat > 1 {
                Datatype::Array {
                    base: Box::new(base),
                    dims: vec![repeat],
                }
            } else {
                base
            }
        }
    };

    Ok(datatype)
}

/// Construct a `NonZeroUsize` guaranteed nonzero by construction.
///
/// ## Safety Contract
///
/// Callers must pass a nonzero `bits` value. Used only with FITS-mandated
/// bit widths (8, 16, 32, 64) which are all nonzero by specification.
#[cfg(feature = "alloc")]
const fn nonzero(bits: usize) -> NonZeroUsize {
    match NonZeroUsize::new(bits) {
        Some(v) => v,
        None => panic!("FITS format code mapping requires non-zero bit widths"),
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use consus_core::test_support::assert_rejects;

    // -----------------------------------------------------------------------
    // parse_binary_format tests
    // -----------------------------------------------------------------------

    #[test]
    fn parse_binary_format_all_codes() {
        let cases: &[(&str, usize, BinaryFormatCode)] = &[
            ("1L", 1, BinaryFormatCode::Logical),
            ("1X", 1, BinaryFormatCode::Bit),
            ("1B", 1, BinaryFormatCode::UnsignedByte),
            ("1I", 1, BinaryFormatCode::Int16),
            ("1J", 1, BinaryFormatCode::Int32),
            ("1K", 1, BinaryFormatCode::Int64),
            ("20A", 20, BinaryFormatCode::Char),
            ("1E", 1, BinaryFormatCode::Float32),
            ("1D", 1, BinaryFormatCode::Float64),
            ("1C", 1, BinaryFormatCode::Complex32),
            ("1M", 1, BinaryFormatCode::Complex64),
            ("1P", 1, BinaryFormatCode::Descriptor32),
            ("1Q", 1, BinaryFormatCode::Descriptor64),
        ];
        for (tform, expected_repeat, expected_code) in cases {
            let (repeat, code) = parse_binary_format(tform)
                .unwrap_or_else(|e| panic!("parse_binary_format(\"{tform}\") failed: {e:?}"));
            assert_eq!(
                repeat, *expected_repeat,
                "repeat count for TFORM \"{tform}\""
            );
            assert_eq!(code, *expected_code, "format code for TFORM \"{tform}\"");
        }
    }

    #[test]
    fn parse_binary_format_default_repeat() {
        let (repeat, code) = parse_binary_format("J").unwrap();
        assert_eq!(repeat, 1);
        assert_eq!(code, BinaryFormatCode::Int32);
    }

    #[test]
    fn parse_binary_format_multi_repeat() {
        let (repeat, code) = parse_binary_format("100E").unwrap();
        assert_eq!(repeat, 100);
        assert_eq!(code, BinaryFormatCode::Float32);
    }

    #[test]
    fn parse_binary_format_rejects_invalid_code() {
        let result = parse_binary_format("Z");
        assert_rejects(
            &result,
            "invalid format: invalid FITS binary table format code: 'Z' in TFORM 'Z'",
        );
    }

    #[test]
    fn binary_tform_reads_variable_length_arrays() {
        use BinaryFormatCode::{Char, Descriptor32, Descriptor64, Float32, Int32, Int64};

        // FITS 4.0 section 7.3.5. astropy writes "PJ(2)", cfitsio "1PJ(2)".
        let cases = [
            ("PJ(2)", 1, Descriptor32, Some(Int32), Some(2)),
            ("1PJ(2)", 1, Descriptor32, Some(Int32), Some(2)),
            (
                "QD(1800)",
                1,
                Descriptor64,
                Some(BinaryFormatCode::Float64),
                Some(1800),
            ),
            ("0PE(0)", 0, Descriptor32, Some(Float32), Some(0)),
            ("1QK", 1, Descriptor64, Some(Int64), None),
            ("1PA(7)x", 1, Descriptor32, Some(Char), Some(7)),
            // `emax` is a hint, so a malformed one does not cost the column.
            ("PJ()", 1, Descriptor32, Some(Int32), None),
            ("PJ(2", 1, Descriptor32, Some(Int32), None),
            ("1P", 1, Descriptor32, None, None),
        ];
        for (tform, repeat, code, element, max_len) in cases {
            let parsed = BinaryTform::parse(tform).unwrap();
            assert_eq!(parsed.repeat(), repeat, "{tform}");
            assert_eq!(parsed.code(), code, "{tform}");
            assert_eq!(parsed.element_code(), element, "{tform}");
            assert_eq!(parsed.max_len(), max_len, "{tform}");
            assert_eq!(parse_binary_format(tform).unwrap(), (repeat, code));
        }
    }

    #[test]
    fn binary_tform_rejects_malformed_variable_length_arrays() {
        assert_rejects(
            &BinaryTform::parse("2PJ(3)"),
            "invalid format: variable-length array repeat count above 1 in TFORM: 2PJ(3)",
        );
        assert_rejects(
            &BinaryTform::parse("PQ(3)"),
            "invalid format: nested variable-length array in TFORM: PQ(3)",
        );
        assert_rejects(
            &BinaryTform::parse("P(3)"),
            "invalid format: invalid FITS binary table format code: '(' in TFORM 'P(3)'",
        );
    }

    #[test]
    fn binary_tform_reads_the_text_after_a_type_code() {
        // `rAw`: `r` characters in substrings of `w`.
        let parsed = BinaryTform::parse("20A5").unwrap();
        assert_eq!(
            (parsed.repeat(), parsed.code()),
            (20, BinaryFormatCode::Char)
        );
        assert_eq!(parsed.substring_len(), Some(5));
        for tform in ["20A", "20A0", "4A5", "A8"] {
            let parsed = BinaryTform::parse(tform).unwrap();
            assert_eq!(parsed.substring_len(), None, "{tform}");
        }

        // The standard gives other trailing text no meaning.
        let parsed = BinaryTform::parse("3J9").unwrap();
        assert_eq!(
            (parsed.repeat(), parsed.code()),
            (3, BinaryFormatCode::Int32)
        );
        assert_eq!(parsed.substring_len(), None);
    }

    #[test]
    fn binary_tform_rejects_missing_or_oversized_parts() {
        assert_rejects(
            &BinaryTform::parse("12"),
            "invalid format: missing FITS binary table format code in TFORM: 12",
        );
        assert_rejects(
            &BinaryTform::parse("99999999999999999999J"),
            "invalid format: invalid repeat count in TFORM: 99999999999999999999J",
        );
        let huge = alloc::format!("{}K", usize::MAX);
        assert!(matches!(
            BinaryTform::parse(&huge).unwrap().byte_width(),
            Err(Error::Overflow)
        ));
    }

    #[test]
    fn bit_fields_round_up_to_whole_bytes() {
        // FITS 4.0 section 7.3.3.1: an rX field is ceil(r / 8) bytes.
        for (tform, width) in [
            ("0X", 0),
            ("X", 1),
            ("3X", 1),
            ("8X", 1),
            ("9X", 2),
            ("16X", 2),
            ("17X", 3),
        ] {
            assert_eq!(
                BinaryTform::parse(tform).unwrap().byte_width().unwrap(),
                width,
                "{tform}"
            );
            assert_eq!(
                tform_to_datatype(tform).unwrap(),
                Datatype::Opaque {
                    size: width,
                    tag: Some("FITS_bit".into()),
                },
                "{tform}"
            );
        }
        assert_eq!(binary_field_width(BinaryFormatCode::Int32, 3), Some(12));
        assert_eq!(
            binary_field_width(BinaryFormatCode::Int32, usize::MAX),
            None
        );
    }

    #[test]
    fn ascii_tform_reads_width_and_decimals() {
        for (tform, code, width, decimals) in [
            ("A8", AsciiFormatCode::Char, 8, 0),
            ("I10", AsciiFormatCode::Integer, 10, 0),
            ("F8.3", AsciiFormatCode::Real, 8, 3),
            ("E16.7", AsciiFormatCode::Real, 16, 7),
            ("D25.17 ", AsciiFormatCode::DoubleReal, 25, 17),
        ] {
            assert_eq!(
                AsciiTform::parse(tform).unwrap(),
                AsciiTform { code, decimals },
                "{tform}"
            );
            assert_eq!(ascii_field_width(tform), width, "{tform}");
        }

        // An unsupported type still has a width, so its neighbours decode.
        assert!(matches!(
            AsciiTform::parse("G10.4"),
            Err(Error::UnsupportedFeature { .. })
        ));
        assert_eq!(ascii_field_width("G10.4"), 10);
        assert_rejects(
            &AsciiTform::parse("E"),
            "invalid format: missing ASCII field width in TFORM: E",
        );
    }

    // -----------------------------------------------------------------------
    // tform_to_datatype tests
    // -----------------------------------------------------------------------

    #[test]
    fn tform_to_datatype_scalar_types() {
        // 1J → Integer(32, BigEndian, signed)
        let dt = tform_to_datatype("1J").unwrap();
        assert_eq!(
            dt,
            Datatype::Integer {
                bits: NonZeroUsize::new(32).unwrap(),
                byte_order: ByteOrder::BigEndian,
                signed: true,
            }
        );

        // 1D → Float(64, BigEndian)
        let dt = tform_to_datatype("1D").unwrap();
        assert_eq!(
            dt,
            Datatype::Float {
                bits: NonZeroUsize::new(64).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );

        // 1C → Complex(32, BigEndian)
        let dt = tform_to_datatype("1C").unwrap();
        assert_eq!(
            dt,
            Datatype::Complex {
                component_bits: NonZeroUsize::new(32).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );
    }

    #[test]
    fn tform_to_datatype_string_type() {
        let dt = tform_to_datatype("20A").unwrap();
        assert_eq!(
            dt,
            Datatype::FixedString {
                length: 20,
                encoding: StringEncoding::Ascii,
            }
        );
    }

    #[test]
    fn tform_to_datatype_array_type() {
        // 5J → Array { base: Integer(32, BigEndian, signed), dims: [5] }
        let dt = tform_to_datatype("5J").unwrap();
        match &dt {
            Datatype::Array { base, dims } => {
                assert_eq!(
                    &**base,
                    &Datatype::Integer {
                        bits: NonZeroUsize::new(32).unwrap(),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    }
                );
                assert_eq!(dims, &[5usize]);
            }
            _ => panic!("expected Array variant, got: {dt:?}"),
        }
    }

    #[test]
    fn tform_to_datatype_logical() {
        let dt = tform_to_datatype("1L").unwrap();
        assert_eq!(dt, Datatype::Boolean);
    }

    #[test]
    fn tform_to_datatype_complex_float32() {
        let dt = tform_to_datatype("1C").unwrap();
        assert_eq!(
            dt,
            Datatype::Complex {
                component_bits: NonZeroUsize::new(32).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );
    }

    #[test]
    fn tform_to_datatype_complex_float64() {
        let dt = tform_to_datatype("1M").unwrap();
        assert_eq!(
            dt,
            Datatype::Complex {
                component_bits: NonZeroUsize::new(64).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );
    }

    #[test]
    fn tform_to_datatype_bit_opaque() {
        let dt = tform_to_datatype("1X").unwrap();
        match &dt {
            Datatype::Opaque { size, tag } => {
                assert_eq!(*size, 1);
                assert_eq!(tag.as_deref(), Some("FITS_bit"));
            }
            _ => panic!("expected Opaque variant, got: {dt:?}"),
        }
    }

    #[test]
    fn tform_to_datatype_unsigned_byte() {
        let dt = tform_to_datatype("1B").unwrap();
        assert_eq!(
            dt,
            Datatype::Integer {
                bits: NonZeroUsize::new(8).unwrap(),
                byte_order: ByteOrder::BigEndian,
                signed: false,
            }
        );
    }

    #[test]
    fn tform_to_datatype_int16() {
        let dt = tform_to_datatype("1I").unwrap();
        assert_eq!(
            dt,
            Datatype::Integer {
                bits: NonZeroUsize::new(16).unwrap(),
                byte_order: ByteOrder::BigEndian,
                signed: true,
            }
        );
    }

    #[test]
    fn tform_to_datatype_int64() {
        let dt = tform_to_datatype("1K").unwrap();
        assert_eq!(
            dt,
            Datatype::Integer {
                bits: NonZeroUsize::new(64).unwrap(),
                byte_order: ByteOrder::BigEndian,
                signed: true,
            }
        );
    }

    #[test]
    fn tform_to_datatype_float32() {
        let dt = tform_to_datatype("1E").unwrap();
        assert_eq!(
            dt,
            Datatype::Float {
                bits: NonZeroUsize::new(32).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );
    }

    #[test]
    fn tform_to_datatype_descriptor32() {
        let dt = tform_to_datatype("1P").unwrap();
        match &dt {
            Datatype::Compound { fields, size } => {
                assert_eq!(*size, 8);
                assert_eq!(fields.len(), 2);
                assert_eq!(fields[0].name, "count");
                assert_eq!(fields[0].offset, 0);
                assert_eq!(
                    fields[0].datatype,
                    Datatype::Integer {
                        bits: NonZeroUsize::new(32).unwrap(),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    }
                );
                assert_eq!(fields[1].name, "offset");
                assert_eq!(fields[1].offset, 4);
                assert_eq!(
                    fields[1].datatype,
                    Datatype::Integer {
                        bits: NonZeroUsize::new(32).unwrap(),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    }
                );
            }
            _ => panic!("expected Compound variant for P descriptor, got: {dt:?}"),
        }
    }

    #[test]
    fn tform_to_datatype_descriptor64() {
        let dt = tform_to_datatype("1Q").unwrap();
        match &dt {
            Datatype::Compound { fields, size } => {
                assert_eq!(*size, 16);
                assert_eq!(fields.len(), 2);
                assert_eq!(fields[0].name, "count");
                assert_eq!(fields[0].offset, 0);
                assert_eq!(
                    fields[0].datatype,
                    Datatype::Integer {
                        bits: NonZeroUsize::new(64).unwrap(),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    }
                );
                assert_eq!(fields[1].name, "offset");
                assert_eq!(fields[1].offset, 8);
                assert_eq!(
                    fields[1].datatype,
                    Datatype::Integer {
                        bits: NonZeroUsize::new(64).unwrap(),
                        byte_order: ByteOrder::BigEndian,
                        signed: true,
                    }
                );
            }
            _ => panic!("expected Compound variant for Q descriptor, got: {dt:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // binary_format_element_size tests
    // -----------------------------------------------------------------------

    #[test]
    fn element_size_matches_standard() {
        let cases: &[(BinaryFormatCode, usize)] = &[
            (BinaryFormatCode::Logical, 1),
            (BinaryFormatCode::Bit, 1),
            (BinaryFormatCode::UnsignedByte, 1),
            (BinaryFormatCode::Int16, 2),
            (BinaryFormatCode::Int32, 4),
            (BinaryFormatCode::Int64, 8),
            (BinaryFormatCode::Char, 1),
            (BinaryFormatCode::Float32, 4),
            (BinaryFormatCode::Float64, 8),
            (BinaryFormatCode::Complex32, 8),
            (BinaryFormatCode::Complex64, 16),
            (BinaryFormatCode::Descriptor32, 8),
            (BinaryFormatCode::Descriptor64, 16),
        ];
        for (code, expected_size) in cases {
            let actual = binary_format_element_size(*code);
            assert_eq!(
                actual,
                *expected_size,
                "element size for {:?} ({})",
                code,
                code.to_char()
            );
        }
    }
}
