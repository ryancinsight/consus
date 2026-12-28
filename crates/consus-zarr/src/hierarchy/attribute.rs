//! Attributes as JSON values.

use alloc::{
    format,
    string::{String, ToString},
    vec::Vec,
};
use consus_core::StringEncoding::Utf8;
use consus_core::{Attribute, AttributeValue, Datatype, Error, NumericElement, Result};
use serde_json::{Value, value::RawValue};

fn unsupported(name: &str, what: &str) -> Error {
    Error::UnsupportedFeature {
        feature: format!("the value of the Zarr attribute {name:?}, which is {what}"),
    }
}

pub(super) fn from_json(name: &str, json: &RawValue) -> Result<Attribute> {
    let value: Value = serde_json::from_str(json.get()).map_err(|error| Error::InvalidFormat {
        message: format!("the attribute {name:?}: {error}"),
    })?;
    let text = Datatype::VariableString { encoding: Utf8 };
    let (datatype, value) = match value {
        Value::Null => return Err(unsupported(name, "null")),
        Value::Object(_) => return Err(unsupported(name, "an object")),
        Value::Bool(value) => (Datatype::Boolean, AttributeValue::Uint(value.into())),
        Value::Number(number) => {
            if let Some(number) = number.as_i64() {
                (i64::DATATYPE, number.into())
            } else if let Some(number) = number.as_u64() {
                (u64::DATATYPE, number.into())
            } else {
                let number = number
                    .as_f64()
                    .ok_or_else(|| unsupported(name, "a number"))?;
                (f64::DATATYPE, number.into())
            }
        }
        Value::String(value) => (text, value.into()),
        // An array without elements does not say what it has none of.
        Value::Array(values) if values.is_empty() => {
            (text, AttributeValue::StringArray(Vec::new()))
        }
        Value::Array(values) => {
            if let Some(values) = every(&values, Value::as_bool) {
                let values = values.into_iter().map(u64::from).collect();
                (Datatype::Boolean, AttributeValue::UintArray(values))
            } else if let Some(values) = every(&values, Value::as_i64) {
                (i64::DATATYPE, values.into())
            } else if let Some(values) = every(&values, Value::as_u64) {
                (u64::DATATYPE, values.into())
            } else if let Some(values) = every(&values, Value::as_f64) {
                (f64::DATATYPE, values.into())
            } else if let Some(values) = every(&values, |value| value.as_str().map(String::from)) {
                (text, values.into())
            } else {
                return Err(unsupported(name, "an array of different or nested values"));
            }
        }
    };
    Ok(Attribute {
        name: name.to_string(),
        datatype,
        value,
    })
}

fn every<T>(values: &[Value], convert: impl Fn(&Value) -> Option<T>) -> Option<Vec<T>> {
    values.iter().map(convert).collect()
}

pub(super) fn to_json(value: &AttributeValue) -> Result<alloc::boxed::Box<RawValue>> {
    let not_finite = |floats: &[f64]| !floats.iter().all(|float| float.is_finite());
    let problem = match value {
        AttributeValue::Bytes(_) => Some("bytes"),
        AttributeValue::Float(value) if not_finite(&[*value]) => Some("a float that is not finite"),
        AttributeValue::FloatArray(values) if not_finite(values) => {
            Some("floats that are not all finite")
        }
        _ => None,
    };
    if let Some(problem) = problem {
        return Err(Error::UnsupportedFeature {
            feature: format!("a Zarr attribute with {problem}"),
        });
    }
    match value {
        AttributeValue::Int(value) => super::raw(value),
        AttributeValue::Uint(value) => super::raw(value),
        AttributeValue::Float(value) => super::raw(value),
        AttributeValue::String(value) => super::raw(value),
        AttributeValue::Bytes(value) => super::raw(value),
        AttributeValue::IntArray(values) => super::raw(values),
        AttributeValue::UintArray(values) => super::raw(values),
        AttributeValue::FloatArray(values) => super::raw(values),
        AttributeValue::StringArray(values) => super::raw(values),
    }
}
