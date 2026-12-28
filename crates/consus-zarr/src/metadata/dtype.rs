/// Compute the element size in bytes for a given dtype string.
///
/// Returns `None` for variable-length types (vlen, unicode, bytes) and for a
/// type that is not known.
///
/// ## Supported dtypes
///
/// - Boolean: 1 byte
/// - Integer: 1, 2, 4, 8 bytes (signed and unsigned)
/// - Float: 2, 4, 8, 16 bytes, and `bfloat16`
/// - Complex: 8, 16 bytes (real+imag)
/// - String: fixed (size encoded in dtype) or variable (None). `S10` has 10 bytes,
///   and `U10` 10 characters of 4 bytes.
/// - Time: 8 bytes
/// - Reference: 8 bytes
/// - Opaque: size encoded in dtype
#[cfg(feature = "alloc")]
#[must_use]
pub fn dtype_to_element_size(dtype: &str) -> Option<usize> {
    widths(dtype).map(|widths| widths.element)
}

/// The size in bytes of what has a byte order in an element of this dtype: each
/// part of a complex number, and each character of a `U` string. It is 1 for bytes
/// and for a type that is not known.
#[cfg(feature = "alloc")]
pub(crate) fn dtype_to_order_width(dtype: &str) -> usize {
    widths(dtype).map_or(1, |widths| widths.ordered)
}

/// What the elements of a dtype are.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DtypeKind {
    Boolean,
    Signed,
    Unsigned,
    Float,
    /// `bfloat16`.
    BrainFloat,
    Complex,
    /// A date or a time span, stored as a signed integer.
    Time,
    /// Bytes: `S` and `V`.
    Bytes,
    /// `U`, stored as UTF-32.
    Text,
}

/// The kind of a dtype whose size [`dtype_to_element_size`] knows, if it is one of these.
#[cfg(feature = "alloc")]
pub(crate) fn dtype_kind(dtype: &str) -> Option<DtypeKind> {
    dtype_to_element_size(dtype)?;
    let dtype = dtype.trim();
    match dtype.to_lowercase().as_str() {
        "bool" | "bool_" | "bool8" => return Some(DtypeKind::Boolean),
        "int8" | "int16" | "int32" | "int64" => return Some(DtypeKind::Signed),
        "uint8" | "uint16" | "uint32" | "uint64" => return Some(DtypeKind::Unsigned),
        "float16" | "float32" | "float64" => return Some(DtypeKind::Float),
        "bfloat16" => return Some(DtypeKind::BrainFloat),
        "complex64" | "complex128" => return Some(DtypeKind::Complex),
        _ => {}
    }
    let kind = dtype.strip_prefix(['<', '>', '=', '|']).unwrap_or(dtype);
    Some(match kind.chars().next()? {
        'b' => DtypeKind::Boolean,
        'i' => DtypeKind::Signed,
        'u' => DtypeKind::Unsigned,
        'f' | 'e' => DtypeKind::Float,
        'c' => DtypeKind::Complex,
        'M' | 'm' => DtypeKind::Time,
        'S' | 'V' => DtypeKind::Bytes,
        'U' => DtypeKind::Text,
        _ => return None,
    })
}

/// The size of an element, and of the parts of it that have a byte order.
#[cfg(feature = "alloc")]
struct Widths {
    element: usize,
    ordered: usize,
}

#[cfg(feature = "alloc")]
fn widths(dtype: &str) -> Option<Widths> {
    let of = |element, ordered| Some(Widths { element, ordered });
    let dtype = dtype.trim();
    let unprefixed = dtype.strip_prefix(['<', '>', '=', '|']).unwrap_or(dtype);
    // `U` and `u` differ in case alone: characters and unsigned integers.
    if let Some(count) = unprefixed.strip_prefix('U')
        && let Ok(count) = count.parse::<usize>()
    {
        return of(count.checked_mul(4)?, 4);
    }

    let dtype = dtype.to_lowercase();
    match dtype.as_str() {
        "bool" | "bool_" | "int8" | "uint8" => return of(1, 1),
        "int16" | "uint16" | "float16" | "bfloat16" => return of(2, 2),
        "int32" | "uint32" | "float32" => return of(4, 4),
        "int64" | "uint64" | "float64" | "reference" | "object" => return of(8, 8),
        "complex64" => return of(8, 4),
        "complex128" => return of(16, 8),
        _ => {}
    }

    let unprefixed = dtype.strip_prefix(['<', '>', '=', '|']).unwrap_or(&dtype);
    let kind = unprefixed.chars().next()?;
    let digits = unprefixed[kind.len_utf8()..]
        .split(|character: char| !character.is_ascii_digit())
        .next()
        .and_then(|digits| digits.parse::<usize>().ok());
    match (kind, digits) {
        ('b', None | Some(1)) if matches!(unprefixed, "b" | "b1" | "bool8") => of(1, 1),
        ('i' | 'u' | 'f' | 'e', Some(size)) => of(size, size),
        ('c', Some(size)) => of(size, size / 2),
        ('s' | 'v', Some(size)) => of(size, 1),
        ('v', None) if unprefixed == "v" => of(1, 1),
        ('o' | 'm' | 't', _) => of(8, 8),
        _ => None,
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_to_element_size_v3_named() {
        assert_eq!(dtype_to_element_size("bool"), Some(1));
        assert_eq!(dtype_to_element_size("int8"), Some(1));
        assert_eq!(dtype_to_element_size("uint16"), Some(2));
        assert_eq!(dtype_to_element_size("int32"), Some(4));
        assert_eq!(dtype_to_element_size("uint64"), Some(8));
        assert_eq!(dtype_to_element_size("float32"), Some(4));
        assert_eq!(dtype_to_element_size("float64"), Some(8));
        assert_eq!(dtype_to_element_size("complex64"), Some(8));
        assert_eq!(dtype_to_element_size("complex128"), Some(16));
        assert_eq!(dtype_to_element_size("float16"), Some(2));
    }

    #[test]
    fn test_dtype_to_element_size_v2_numpy() {
        assert_eq!(dtype_to_element_size("<f8"), Some(8));
        assert_eq!(dtype_to_element_size("<i4"), Some(4));
        assert_eq!(dtype_to_element_size(">u2"), Some(2));
        assert_eq!(dtype_to_element_size("<c8"), Some(8));
        assert_eq!(dtype_to_element_size("|S10"), Some(10));
        assert_eq!(dtype_to_element_size("<V16"), Some(16));
    }

    /// `numpy.dtype(name).itemsize` of numpy 2.5, and the size of one number or
    /// character. `U` counts characters, and `u` bytes.
    #[test]
    fn widths_are_those_of_numpy() {
        for (dtype, element, ordered) in [
            ("|b1", 1, 1),
            ("bool8", 1, 1),
            ("|i1", 1, 1),
            ("<u4", 4, 4),
            (">f2", 2, 2),
            ("<f16", 16, 16),
            ("<c8", 8, 4),
            (">c16", 16, 8),
            ("complex64", 8, 4),
            ("complex128", 16, 8),
            ("bfloat16", 2, 2),
            ("<U5", 20, 4),
            (">U3", 12, 4),
            ("U4", 16, 4),
            ("u4", 4, 4),
            ("|S10", 10, 1),
            ("|V16", 16, 1),
            ("<M8[ns]", 8, 8),
            (">m8[s]", 8, 8),
        ] {
            assert_eq!(dtype_to_element_size(dtype), Some(element), "{dtype}");
            assert_eq!(dtype_to_order_width(dtype), ordered, "{dtype}");
            assert!(dtype_kind(dtype).is_some(), "{dtype}");
        }
        // A size that is not known is not guessed.
        for dtype in [
            "",
            "<",
            "<U",
            "int4",
            "float8_e4m3",
            "binary",
            "\u{e9}8",
            "[[\"a\",\"<i4\"]]",
        ] {
            assert_eq!(dtype_to_element_size(dtype), None, "{dtype}");
            assert_eq!(dtype_to_order_width(dtype), 1, "{dtype}");
        }
        assert_eq!(dtype_to_element_size(&format!("<U{}", usize::MAX)), None);
    }

    #[test]
    fn test_dtype_to_element_size_variable() {
        assert_eq!(dtype_to_element_size("string"), None);
        assert_eq!(dtype_to_element_size("utf8"), None);
        assert_eq!(dtype_to_element_size("vlen<unicode>"), None);
        assert_eq!(dtype_to_element_size("vlen<uint8>"), None);
        assert_eq!(dtype_to_element_size("bytes"), None);
    }
}
