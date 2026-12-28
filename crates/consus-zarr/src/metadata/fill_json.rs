//! The fill values that are text in [`FillValue`]: strings, and the pair of a complex
//! number, which is there as its JSON.
//!
//! A document has the pair as an array, for a complex data type alone. So the metadata of
//! an array, which has the data type, is read and written with the functions here.

use alloc::{
    string::{String, ToString},
    vec::Vec,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::{DtypeKind, FillValue, dtype_kind};

/// The real and the imaginary part of a pair such as `[1.0,"NaN"]`, or `None` if `text`
/// is no pair.
pub(crate) fn complex_parts(text: &str) -> Option<[FillValue; 2]> {
    let [real, imaginary] = pair(text)?;
    Some([part(real)?, part(imaginary)?])
}

fn pair(text: &str) -> Option<[Value; 2]> {
    if !text.starts_with('[') {
        return None;
    }
    serde_json::from_str::<Vec<Value>>(text)
        .ok()?
        .try_into()
        .ok()
}

fn part(value: Value) -> Option<FillValue> {
    match value {
        Value::Number(number) => Some(if let Some(number) = number.as_i64() {
            FillValue::Int(number)
        } else if let Some(number) = number.as_u64() {
            FillValue::Uint(number)
        } else {
            FillValue::Float(number.to_string())
        }),
        Value::String(text) if matches!(text.as_str(), "NaN" | "Infinity" | "-Infinity") => {
            Some(FillValue::Float(text))
        }
        Value::String(text) if text.starts_with("0x") => Some(FillValue::String(text)),
        _ => None,
    }
}

/// Whether the fill value of this data type is a pair in a document.
pub(super) fn is_complex(dtype: &str) -> bool {
    dtype_kind(dtype) == Some(DtypeKind::Complex)
}

/// Write the document of a complex array, which `document` has with text for the pair.
pub(super) fn serialize_complex<S: Serializer>(
    serializer: S,
    document: impl FnOnce(serde_json::value::Serializer) -> serde_json::Result<Value>,
) -> Result<S::Ok, S::Error> {
    let mut document =
        document(serde_json::value::Serializer).map_err(serde::ser::Error::custom)?;
    if let Some(fill_value) = document.get_mut("fill_value")
        && let Some(parts) = fill_value.as_str().and_then(pair)
    {
        *fill_value = Value::from(parts.to_vec());
    }
    document.serialize(serializer)
}

/// Read a document, whose data type is at `dtype_key`, with `parse`.
///
/// # Errors
///
/// Those of `parse`, and one for a pair where the data type is not complex.
pub(super) fn deserialize_array<'de, D: Deserializer<'de>, T>(
    deserializer: D,
    dtype_key: &str,
    parse: impl FnOnce(Value) -> serde_json::Result<T>,
) -> Result<T, D::Error> {
    let document = Value::deserialize(deserializer)?;
    let dtype = document.get(dtype_key).and_then(Value::as_str);
    if document.get("fill_value").is_some_and(Value::is_array)
        && let Some(dtype) = dtype
        && !is_complex(dtype)
    {
        return Err(serde::de::Error::custom(alloc::format!(
            "the data type {dtype:?} cannot have a pair as its fill value"
        )));
    }
    parse(document).map_err(serde::de::Error::custom)
}

/// Read a string, or a pair as its JSON.
pub(super) fn text_or_pair<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    match Value::deserialize(deserializer)? {
        Value::String(text) => Ok(text),
        value => {
            let text = value.to_string();
            match complex_parts(&text) {
                Some(_) => Ok(text),
                None => Err(serde::de::Error::custom("unknown fill value")),
            }
        }
    }
}
