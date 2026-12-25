//! Normalize a numeric payload from its MAT storage type and byte order.

use alloc::{format, vec::Vec};
use consus_core::{ByteOrder, EndianScalar, ParseBudget, decode_each};

use super::{element::normalize_endian, tag::MiType};
use crate::{MatError, MatNumericClass, MatSparseClass, endian::byte_order};

pub(super) fn normalize_payload(
    data: Vec<u8>,
    stored: MiType,
    class: MatNumericClass,
    count: usize,
    big_endian: bool,
    budget: &ParseBudget,
) -> Result<Vec<u8>, MatError> {
    if class != MatNumericClass::Double || stored == MiType::Double {
        let width = class.element_size();
        let expected = count.checked_mul(width).ok_or_else(|| {
            MatError::ShapeError("miMATRIX dimensions exceed the addressable byte count".into())
        })?;
        if data.len() != expected {
            return Err(MatError::ShapeError(format!(
                "numeric payload has {} bytes, expected {expected} for {count} elements",
                data.len()
            )));
        }
        return Ok(normalize_endian(data, width, big_endian));
    }
    widen(&data, stored, count, big_endian, budget, |value| value)
}

/// Normalize the values of the first `nnz` stored elements of a sparse matrix.
///
/// `data` may hold more: `nzmax` is a capacity, and a file may hold all of it.
/// `capacity` is the number of row indices in the file. A logical value becomes
/// 1.0 or 0.0.
pub(super) fn normalize_sparse_values(
    data: &[u8],
    stored: MiType,
    class: MatSparseClass,
    nnz: usize,
    capacity: usize,
    big_endian: bool,
    budget: &ParseBudget,
) -> Result<Vec<u8>, MatError> {
    // MATLAB tags the values of a logical matrix miDOUBLE and writes one byte
    // for each (scipy issue 3539). Eight bytes for each cannot be this short.
    let bytes_tagged_double = class == MatSparseClass::Logical
        && stored == MiType::Double
        && (data.len() == capacity || data.len() / size_of::<f64>() < nnz);
    let stored = if bytes_tagged_double {
        MiType::Uint8
    } else {
        stored
    };
    let values = nnz
        .checked_mul(stored.element_size())
        .and_then(|length| data.get(..length))
        .ok_or_else(|| {
            MatError::ShapeError(format!(
                "sparse: {} value bytes do not hold {nnz} elements of type {stored:?}",
                data.len()
            ))
        })?;
    match (class, stored) {
        (MatSparseClass::Logical, _) => widen(values, stored, nnz, big_endian, budget, |value| {
            f64::from(u8::from(value != 0.0))
        }),
        (MatSparseClass::Double, MiType::Double) => Ok(normalize_endian(
            values.to_vec(),
            size_of::<f64>(),
            big_endian,
        )),
        (MatSparseClass::Double, _) => {
            widen(values, stored, nnz, big_endian, budget, |value| value)
        }
    }
}

/// Convert `count` stored scalars to little-endian f64 bytes of `finish`'s
/// results.
///
/// The matrix class names the logical type. MATLAB may encode integral double
/// values in a narrower numeric sub-element (Level 5 MAT-File Format). The
/// storage type selects one loop that is compiled for it.
fn widen(
    data: &[u8],
    stored: MiType,
    count: usize,
    big_endian: bool,
    budget: &ParseBudget,
    finish: impl Fn(f64) -> f64,
) -> Result<Vec<u8>, MatError> {
    let count = u64::try_from(count).map_err(|_| consus_core::Error::Overflow)?;
    let count = budget.checked_elements(count, size_of::<f64>(), "MAT v5 double values")?;
    let order = byte_order(big_endian);
    match stored {
        MiType::Int8 => expand(data, count, order, |v: i8| finish(f64::from(v))),
        MiType::Uint8 => expand(data, count, order, |v: u8| finish(f64::from(v))),
        MiType::Int16 => expand(data, count, order, |v: i16| finish(f64::from(v))),
        MiType::Uint16 => expand(data, count, order, |v: u16| finish(f64::from(v))),
        MiType::Int32 => expand(data, count, order, |v: i32| finish(f64::from(v))),
        MiType::Uint32 => expand(data, count, order, |v: u32| finish(f64::from(v))),
        MiType::Single => expand(data, count, order, |v: f32| finish(f64::from(v))),
        MiType::Double => expand(data, count, order, finish),
        // A double array has binary64 precision. Integer values outside its
        // exactly representable set round to the nearest binary64 value.
        MiType::Int64 => expand(data, count, order, |v: i64| finish(v as f64)),
        MiType::Uint64 => expand(data, count, order, |v: u64| finish(v as f64)),
        _ => Err(MatError::InvalidFormat(format!(
            "invalid storage type {stored:?} for a double array"
        ))),
    }
}

fn expand<T: EndianScalar>(
    input: &[u8],
    count: usize,
    order: ByteOrder,
    to_double: impl Fn(T) -> f64,
) -> Result<Vec<u8>, MatError> {
    if count.checked_mul(T::BYTE_WIDTH) != Some(input.len()) {
        return Err(MatError::ShapeError(format!(
            "packed double payload has {} bytes for {count} elements of width {}",
            input.len(),
            T::BYTE_WIDTH
        )));
    }
    let mut output = Vec::new();
    output
        .try_reserve_exact(count * size_of::<f64>())
        .map_err(|error| MatError::ShapeError(format!("cannot allocate double values: {error}")))?;
    decode_each(input, order, |value| {
        output.extend_from_slice(&to_double(value).to_le_bytes())
    })
    .expect("validated input contains exactly the declared number of scalars");
    Ok(output)
}
