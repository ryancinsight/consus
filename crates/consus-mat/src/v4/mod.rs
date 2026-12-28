//! MAT v4 file reader.
//!
//! Parses a complete MAT v4 byte stream into a vector of
//! `(name, MatArray)` pairs.

pub mod element;
pub mod header;

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

use crate::error::MatError;
use crate::model::MatArray;

/// Parse all variables from a MAT v4 byte stream.
///
/// MAT v4 files have no file-level header. The stream is a sequence of
/// variable records, each starting with a 20-byte header followed by the
/// variable name and data bytes.
#[cfg(feature = "alloc")]
pub fn read_mat_v4(data: &[u8]) -> Result<Vec<(String, MatArray)>, MatError> {
    let mut pos = 0usize;
    let mut variables = Vec::new();

    while pos < data.len() {
        match element::read_v4_variable(data, &mut pos)? {
            Some(var) => variables.push(var),
            None => break,
        }
    }

    Ok(variables)
}

/// Append a real, little-endian MAT v4 binary64 column to a stream.
/// A column of length zero is represented as 0 by 1.
///
/// # Errors
/// Invalid names and sizes are rejected before writing any bytes. Discard
/// the stream on I/O failure.
#[cfg(feature = "std")]
pub fn write_f64_column<W: std::io::Write>(
    out: &mut W,
    name: &str,
    values: &[f64],
) -> Result<(), MatError> {
    if name.is_empty() || name.contains('\0') || !name.is_ascii() {
        return Err(MatError::InvalidFormat("invalid MAT v4 column name".into()));
    }
    let size =
        |n| i32::try_from(n).map_err(|_| MatError::ShapeError("MAT v4 extent overflow".into()));
    let length = size(name.len().saturating_add(1))?;
    for field in [0, size(values.len())?, 1, 0, length] {
        out.write_all(&field.to_le_bytes()).map_err(MatError::Io)?;
    }
    out.write_all(name.as_bytes()).map_err(MatError::Io)?;
    out.write_all(&[0]).map_err(MatError::Io)?;
    for value in values {
        out.write_all(&value.to_le_bytes()).map_err(MatError::Io)?;
    }
    Ok(())
}

#[cfg(all(test, feature = "std"))]
#[test]
fn real_column_and_empty_companion() -> Result<(), MatError> {
    let mut buf = Vec::new();
    assert!(write_f64_column(&mut buf, "bad\0name", &[1.]).is_err());
    assert!(buf.is_empty());
    write_f64_column(&mut buf, "coords", &[-0., 1.25])?;
    write_f64_column(&mut buf, "fixed", &[])?;
    let vars = read_mat_v4(&buf)?;
    assert_eq!(vars.len(), 2);
    for (i, (name, n)) in [("coords", 2), ("fixed", 0)].into_iter().enumerate() {
        assert_eq!(vars[i].0, name);
        let MatArray::Numeric(a) = &vars[i].1 else {
            panic!("expected numeric")
        };
        assert_eq!(a.shape, [n, 1]);
        if i == 0 {
            assert_eq!(&a.real_data[..8], &(-0.0_f64).to_le_bytes());
        }
    }
    Ok(())
}
