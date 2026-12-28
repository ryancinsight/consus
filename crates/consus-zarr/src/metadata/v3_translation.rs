//! What Zarr v3 calls that which a v2 array has.

use alloc::{
    borrow::ToOwned,
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

use super::codec::DeflateLevel;
use super::{ArrayMetadata, Codec, FillValue, ZarrVersion};

/// The byte order that the chunks have which this crate stores without a `bytes` codec.
const HOST: &str = if cfg!(target_endian = "big") {
    "big"
} else {
    "little"
};

/// Metadata in the terms of Zarr v3 for the chunks that `meta` describes.
///
/// # Errors
///
/// What has no such term, as a sentence.
pub(super) fn to_v3(meta: &ArrayMetadata) -> Result<ArrayMetadata, String> {
    let is_v2 = matches!(meta.version, ZarrVersion::V2);
    if is_v2 && meta.order == 'F' && meta.shape.len() > 1 {
        return Err(
            "zarr v3 needs a `transpose` codec for an array in Fortran order, \
             which is not supported"
                .to_owned(),
        );
    }
    let (dtype, order) = data_type(&meta.dtype, is_v2)?;
    let codecs = if is_v2 {
        v2_codecs(&meta.codecs)?
    } else {
        meta.codecs.clone()
    };
    Ok(ArrayMetadata {
        version: ZarrVersion::V3,
        codecs: chain(codecs, order.unwrap_or(HOST))?,
        fill_value: fill_value(&meta.fill_value, &dtype)?,
        dtype,
        order: 'C',
        ..meta.clone()
    })
}

/// The v3 name of a dtype, and the byte order that it states.
///
/// What does not look like a dtype of NumPy is taken for a name of v3, which `is_v2`
/// metadata has only if it is one of those here.
fn data_type(dtype: &str, is_v2: bool) -> Result<(String, Option<&'static str>), String> {
    let (order, kind) = match dtype.split_at_checked(1) {
        Some(("<", kind)) => (Some("little"), kind),
        Some((">", kind)) => (Some("big"), kind),
        Some(("=" | "|", kind)) => (None, kind),
        _ => (None, dtype),
    };
    let name = match kind {
        "b1" => "bool",
        "i1" => "int8",
        "i2" => "int16",
        "i4" => "int32",
        "i8" => "int64",
        "u1" => "uint8",
        "u2" => "uint16",
        "u4" => "uint32",
        "u8" => "uint64",
        "f2" => "float16",
        "f4" => "float32",
        "f8" => "float64",
        "c8" => "complex64",
        "c16" => "complex128",
        "bool" | "int8" | "int16" | "int32" | "int64" | "uint8" | "uint16" | "uint32"
        | "uint64" | "float16" | "float32" | "float64" | "complex64" | "complex128" => kind,
        _ if !is_v2 && kind.len() == dtype.len() => dtype,
        _ => return Err(format!("zarr v3 has no name for the data type {dtype:?}")),
    };
    Ok((name.to_owned(), order))
}

/// The filters and the compressor of a v2 array, if v3 has the same ones.
fn v2_codecs(codecs: &[Codec]) -> Result<Vec<Codec>, String> {
    // The `crc32` of numcodecs is another checksum than that of this crate.
    let unknown = codecs
        .iter()
        .find(|codec| !matches!(codec.name.as_str(), "gzip" | "zstd" | "crc32c"));
    match unknown {
        Some(codec) => Err(format!(
            "zarr v3 has no codec for the {:?} of a v2 array",
            codec.name
        )),
        None => Ok(codecs.to_vec()),
    }
}

/// A chain that has a codec which makes bytes from the elements, and the names and
/// values of Zarr v3. Without one, the elements are stored in the byte order `order`.
fn chain(mut codecs: Vec<Codec>, order: &str) -> Result<Vec<Codec>, String> {
    let makes_bytes = |codec: &Codec| {
        matches!(codec.name.as_str(), "bytes" | "sharding_indexed" | "vlen")
            || codec.name.starts_with("vlen-")
    };
    if !codecs.iter().any(makes_bytes) {
        codecs.insert(0, bytes(order));
    }
    for codec in &mut codecs {
        match codec.name.as_str() {
            "bytes" => {
                for (key, value) in &mut codec.configuration {
                    if key == "endian" && value == "native" {
                        HOST.clone_into(value);
                    }
                }
            }
            // The default of zlib, which `zarr-python` does not have.
            "gzip" => {
                for (key, value) in &mut codec.configuration {
                    if key == "level" && value == "-1" {
                        *value = DeflateLevel::DEFAULT.get().to_string();
                    }
                }
            }
            "crc32" => "crc32c".clone_into(&mut codec.name),
            "sharding_indexed" => {
                for key in ["codecs", "index_codecs"] {
                    let nested = match codec.config_value(key) {
                        None => Vec::new(),
                        Some(text) => codec.codec_array(key).ok_or_else(|| {
                            format!("the {key} of `sharding_indexed` are no list of codecs: {text}")
                        })?,
                    };
                    // An index without codecs is little-endian on every host.
                    let order = if key == "codecs" { order } else { "little" };
                    let nested = to_text(&chain(nested, order)?);
                    codec.configuration.retain(|(name, _)| name != key);
                    codec.configuration.push((key.to_owned(), nested));
                }
            }
            _ => {}
        }
    }
    Ok(codecs)
}

fn bytes(order: &str) -> Codec {
    Codec {
        name: "bytes".to_owned(),
        configuration: vec![("endian".to_owned(), order.to_owned())],
    }
}

/// The JSON of a nested chain, as the configuration of a codec has it.
fn to_text(codecs: &[Codec]) -> String {
    let specs: Vec<serde_json::Value> = codecs
        .iter()
        .map(super::v3::codec_to_spec)
        .map(|spec| {
            serde_json::json!({
                "name": spec.name,
                "configuration": spec.configuration,
            })
        })
        .collect();
    serde_json::Value::from(specs).to_string()
}

/// The fill value for a v3 data type: zero for a number that has none, which v3 does not
/// allow. That of a type which this crate does not know is as it was.
///
/// # Errors
///
/// For a value that the data type cannot have.
fn fill_value(value: &FillValue, dtype: &str) -> Result<FillValue, String> {
    let whole: Option<i128> = match value {
        FillValue::Default | FillValue::Null => Some(0),
        FillValue::Int(number) => Some((*number).into()),
        FillValue::Uint(number) => Some((*number).into()),
        FillValue::Float(text) => text
            .parse::<f64>()
            .ok()
            // Up to 2 to the 53, a float has every whole number.
            .filter(|number| number.fract() == 0.0 && number.abs() <= 9_007_199_254_740_992.0)
            .map(|number| number as i128),
        FillValue::Bool(_) | FillValue::String(_) | FillValue::Bytes(_) => None,
    };
    let number = |number: i128| {
        i64::try_from(number)
            .map(FillValue::Int)
            .or_else(|_| u64::try_from(number).map(FillValue::Uint))
            .ok()
    };
    let within = |least: i64, most: u64| {
        whole
            .filter(|whole| (least.into()..=most.into()).contains(whole))
            .and_then(number)
    };
    let translated = match (dtype, value) {
        ("bool", FillValue::Bool(_)) => Some(value.clone()),
        ("bool", _) => within(0, 1).map(|bit| FillValue::Bool(bit == FillValue::Int(1))),
        ("int8", _) => within(i8::MIN.into(), i8::MAX as u64),
        ("int16", _) => within(i16::MIN.into(), i16::MAX as u64),
        ("int32", _) => within(i32::MIN.into(), i32::MAX as u64),
        ("int64", _) => within(i64::MIN, i64::MAX as u64),
        ("uint8", _) => within(0, u8::MAX.into()),
        ("uint16", _) => within(0, u16::MAX.into()),
        ("uint32", _) => within(0, u32::MAX.into()),
        ("uint64", _) => within(0, u64::MAX),
        ("float16" | "float32" | "float64", FillValue::Float(text)) => {
            text.parse::<f64>().ok().map(|number| {
                FillValue::Float(match number {
                    f64::INFINITY => "Infinity".to_owned(),
                    f64::NEG_INFINITY => "-Infinity".to_owned(),
                    number if number.is_nan() => "NaN".to_owned(),
                    _ => text.clone(),
                })
            })
        }
        ("float16" | "float32" | "float64", FillValue::String(text)) => {
            is_float_bits(text, dtype).then(|| value.clone())
        }
        ("float16" | "float32" | "float64", _) => whole.and_then(number),
        ("complex64" | "complex128", value) => complex(value, dtype),
        _ => Some(value.clone()),
    };
    translated.ok_or_else(|| format!("the data type {dtype} cannot have the fill value {value:?}"))
}

/// The pair for a complex data type, as its JSON. A number is its real part.
fn complex(value: &FillValue, dtype: &str) -> Option<FillValue> {
    let parts = match value {
        FillValue::String(text) => super::complex_parts(text)?,
        real => [real.clone(), FillValue::Default],
    };
    let dtype = if dtype == "complex64" {
        "float32"
    } else {
        "float64"
    };
    let mut texts = Vec::new();
    for part in parts {
        let json = super::v3::fill_value_to_json_v3(&fill_value(&part, dtype).ok()?);
        texts.push(serde_json::to_string(&json).ok()?);
    }
    Some(FillValue::String(format!("[{}]", texts.join(","))))
}

/// Whether `text` is the bits of a number of the type `dtype`, as `"0x7fc00001"` is for
/// `float32`.
fn is_float_bits(text: &str, dtype: &str) -> bool {
    let digits = match dtype {
        "float16" => 4,
        "float32" => 8,
        _ => 16,
    };
    text.strip_prefix("0x")
        .is_some_and(|bits| bits.len() == digits && bits.bytes().all(|b| b.is_ascii_hexdigit()))
}
