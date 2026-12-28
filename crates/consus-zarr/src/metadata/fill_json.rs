//! The fill values that are text in [`FillValue`]: strings, and the pair of a complex
//! number, which is there as its JSON.
//!
//! A document has the pair as an array, for a complex data type alone. So the document
//! types of `v2` and `v3`, which have the data type, convert it.

use alloc::{
    format,
    string::{String, ToString},
    vec::Vec,
};
use serde::{Deserialize, Serialize};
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

/// The fill value in a document: a pair, or what `T` reads and writes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged, expecting = "unknown fill value")]
pub(super) enum FillDocument<T> {
    Pair([Value; 2]),
    Fill(T),
}

impl<T: Default> Default for FillDocument<T> {
    fn default() -> Self {
        Self::Fill(T::default())
    }
}

impl<T> FillDocument<T> {
    /// The fill value, with a pair as `text`.
    ///
    /// # Errors
    ///
    /// For what is no pair of numbers, and for a pair if `dtype` is not complex.
    pub(super) fn into_fill(
        self,
        dtype: &str,
        text: impl FnOnce(String) -> T,
    ) -> Result<T, String> {
        let pair = match self {
            Self::Fill(fill) => return Ok(fill),
            Self::Pair(pair) => Value::from(pair.to_vec()).to_string(),
        };
        if dtype_kind(dtype) == Some(DtypeKind::Complex) && complex_parts(&pair).is_some() {
            Ok(text(pair))
        } else {
            Err(format!(
                "the data type {dtype:?} cannot have the fill value {pair}"
            ))
        }
    }

    /// The document of `fill`, whose text is `text` if it has one.
    pub(super) fn new(fill: T, dtype: &str, text: impl FnOnce(&T) -> Option<&str>) -> Self {
        let parts = if dtype_kind(dtype) == Some(DtypeKind::Complex) {
            text(&fill)
                .filter(|text| complex_parts(text).is_some())
                .and_then(pair)
        } else {
            None
        };
        parts.map_or(Self::Fill(fill), Self::Pair)
    }
}
