//! The fill values that are text in [`FillValue`]: strings, and the pair of a complex
//! number, which is there as its JSON.

use alloc::{
    string::{String, ToString},
    vec::Vec,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use super::FillValue;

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

/// Write a pair as an array, and other text as a string.
pub(super) fn serialize<S: Serializer>(text: &str, serializer: S) -> Result<S::Ok, S::Error> {
    match pair(text) {
        Some(parts) if complex_parts(text).is_some() => parts.serialize(serializer),
        _ => serializer.serialize_str(text),
    }
}

/// Read a string, or a pair as its JSON.
pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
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
