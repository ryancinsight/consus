//! Zarr v3 metadata parsing and serialization.
//!
//! ## Zarr v3 Specification
//!
//! Zarr v3 stores all node metadata in a single `zarr.json` file per
//! directory. Unlike v2, there is no split between `.zarray`, `.zgroup`,
//! and `.zattrs` — attributes live directly in the `zarr.json` object.
//!
//! ## File Structure (v3)
//!
//! ```text
//! array.zarr/
//! ├── zarr.json        # All metadata (this module)
//! └── c/               # Chunk data directory
//!     ├── 0/0/0/0      # Chunk at grid coordinate (0, 0, 0, 0)
//!     └── ...
//! ```
//!
//! ## Codec Names (v3)
//!
//! | Name | Description |
//! |------|-------------|
//! | `"bytes"` | Raw byte transport with endianness |
//! | `"crc32c"` | CRC-32C checksum |
//! | `"gzip"` | Gzip compression |
//! | `"zstd"` | Zstandard compression |
//! | `"lz4"` | LZ4 compression |
//! | `"blosc"` | Blosc meta-compressor |
//! | `"sharding"` | Sharding codec (index + data in one chunk) |
//! | `"vlen"` | Variable-length encoding |
//!
//! ## Sharding
//!
//! When the sharding codec is present, the array is stored as a single
//! "shard" chunk per file. The shard contains an index chunk followed by
//! all data chunks. This enables efficient access to sparse data in
//! cloud object stores.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::{
    string::{String, ToString},
    vec::Vec,
};

#[cfg(feature = "alloc")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "alloc")]
use super::codec::config_text;
#[cfg(feature = "alloc")]
use super::{
    ArrayMetadata, ChunkKeyEncoding, Codec, FillValue, GroupMetadata, ZarrVersion,
    fill_json::FillDocument,
};

// ---------------------------------------------------------------------------
// Top-level zarr.json — array or group node
// ---------------------------------------------------------------------------

/// Root metadata document for a Zarr v3 array or group.
///
/// Parsed from the `zarr.json` file in the array or group directory.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Document", into = "Document")]
pub enum ZarrJson {
    /// An N-dimensional array node.
    Array {
        /// Must be 3 for Zarr v3.
        zarr_format: u32,
        /// Array shape as a list of dimension sizes.
        shape: Vec<usize>,
        /// Data type name (e.g., `"float64"`, `"Uint32"`, `"bool"`).
        data_type: String,
        /// Chunk grid configuration.
        chunk_grid: ChunkGrid,
        /// How chunk keys are encoded (separator, etc.).
        chunk_key_encoding: ChunkKeyEncodingV3,
        /// Codec chain applied to each chunk.
        codecs: Vec<CodecSpec>,
        /// Fill value when regions are uninitialized.
        fill_value: FillValueJsonV3,
        /// The memory order of the v2 array that the metadata is from. Zarr v3 has no
        /// such field, and `zarr-python` refuses a document that has it, so
        /// `"C"`, which is the order of every v3 chunk, is not written.
        order: char,
        /// Dimension names (optional, for CF conventions).
        dimension_names: Option<Vec<String>>,
    },
    /// A group node.
    Group {
        /// Must be 3 for Zarr v3.
        zarr_format: u32,
        /// Group codec chain (typically empty in current zarr-python).
        codecs: Vec<CodecSpec>,
        /// Custom attributes.
        attributes: Option<serde_json::Map<String, serde_json::Value>>,
    },
}

/// A `zarr.json` document, where the fill value can be a pair.
#[cfg(feature = "alloc")]
#[derive(Serialize, Deserialize)]
#[serde(rename = "ZarrJson", tag = "node_type", rename_all = "snake_case")]
enum Document {
    Array {
        zarr_format: u32,
        shape: Vec<usize>,
        data_type: String,
        chunk_grid: ChunkGrid,
        chunk_key_encoding: ChunkKeyEncodingV3,
        codecs: Vec<CodecSpec>,
        #[serde(default)]
        fill_value: FillDocument<FillValueJsonV3>,
        #[serde(default = "default_order", skip_serializing_if = "is_default_order")]
        order: char,
        #[serde(default)]
        dimension_names: Option<Vec<String>>,
    },
    Group {
        zarr_format: u32,
        // Zarr has no codecs of a group, and `zarr-python` refuses a document with them.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        codecs: Vec<CodecSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attributes: Option<serde_json::Map<String, serde_json::Value>>,
    },
}

#[cfg(feature = "alloc")]
impl TryFrom<Document> for ZarrJson {
    type Error = String;

    fn try_from(document: Document) -> Result<Self, String> {
        Ok(match document {
            Document::Array {
                zarr_format,
                shape,
                data_type,
                chunk_grid,
                chunk_key_encoding,
                codecs,
                fill_value,
                order,
                dimension_names,
            } => Self::Array {
                fill_value: fill_value.into_fill(&data_type, FillValueJsonV3::String)?,
                zarr_format,
                shape,
                data_type,
                chunk_grid,
                chunk_key_encoding,
                codecs,
                order,
                dimension_names,
            },
            Document::Group {
                zarr_format,
                codecs,
                attributes,
            } => Self::Group {
                zarr_format,
                codecs,
                attributes,
            },
        })
    }
}

#[cfg(feature = "alloc")]
impl From<ZarrJson> for Document {
    fn from(json: ZarrJson) -> Self {
        match json {
            ZarrJson::Array {
                zarr_format,
                shape,
                data_type,
                chunk_grid,
                chunk_key_encoding,
                codecs,
                fill_value,
                order,
                dimension_names,
            } => Self::Array {
                fill_value: FillDocument::new(fill_value, &data_type, |fill| match fill {
                    FillValueJsonV3::String(text) => Some(text),
                    _ => None,
                }),
                zarr_format,
                shape,
                data_type,
                chunk_grid,
                chunk_key_encoding,
                codecs,
                order,
                dimension_names,
            },
            ZarrJson::Group {
                zarr_format,
                codecs,
                attributes,
            } => Self::Group {
                zarr_format,
                codecs,
                attributes,
            },
        }
    }
}

fn default_order() -> char {
    'C'
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "the signature serde calls"
)]
fn is_default_order(order: &char) -> bool {
    *order == default_order()
}

// ---------------------------------------------------------------------------
// Chunk grid
// ---------------------------------------------------------------------------

/// Chunk grid configuration for v3 arrays.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkGrid {
    /// Grid type name. Currently only `"regular"` is defined.
    pub name: String,
    /// Grid configuration (e.g., `{"chunk_shape": [32, 32]}`).
    #[serde(default)]
    pub configuration: Option<ChunkGridConfiguration>,
}

/// Configuration for a regular chunk grid.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkGridConfiguration {
    /// Chunk shape per dimension.
    pub chunk_shape: Vec<usize>,
}

// ---------------------------------------------------------------------------
// Chunk key encoding
// ---------------------------------------------------------------------------

/// Chunk key encoding configuration for v3.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "ChunkKeyEncodingJson")]
pub struct ChunkKeyEncodingV3 {
    /// Encoding name: `"default"` (`c/0/1`) or `"v2"` (`0.1`).
    pub name: String,
    /// The separator. A document without one has that of the encoding.
    pub configuration: Option<ChunkKeyEncodingConfiguration>,
}

/// Configuration for a chunk key encoding.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkKeyEncodingConfiguration {
    /// Separator character: `"/"` or `"."`.
    #[serde(default = "slash")]
    pub separator: char,
}

fn slash() -> char {
    '/'
}

/// The separator of an encoding that states none.
fn default_separator(encoding: &str) -> char {
    if encoding == "v2" { '.' } else { '/' }
}

/// A chunk key encoding as a document has it: an object, or its name alone.
#[cfg(feature = "alloc")]
#[derive(Deserialize)]
#[serde(untagged)]
enum ChunkKeyEncodingJson {
    Name(String),
    Object {
        name: String,
        #[serde(default)]
        configuration: Option<StatedSeparator>,
    },
}

#[cfg(feature = "alloc")]
#[derive(Deserialize)]
struct StatedSeparator {
    separator: Option<char>,
}

#[cfg(feature = "alloc")]
impl TryFrom<ChunkKeyEncodingJson> for ChunkKeyEncodingV3 {
    type Error = String;

    /// Another encoding or separator is an error. Its chunks would not be found, and the
    /// array would read as fill values.
    fn try_from(json: ChunkKeyEncodingJson) -> Result<Self, String> {
        let (name, separator) = match json {
            ChunkKeyEncodingJson::Name(name) => (name, None),
            ChunkKeyEncodingJson::Object {
                name,
                configuration,
            } => (name, configuration.and_then(|stated| stated.separator)),
        };
        if !matches!(name.as_str(), "default" | "v2") {
            return Err(alloc::format!("unknown chunk key encoding {name:?}"));
        }
        let separator = separator.unwrap_or_else(|| default_separator(&name));
        if !matches!(separator, '/' | '.') {
            return Err(alloc::format!("unknown chunk key separator {separator:?}"));
        }
        Ok(Self {
            name,
            configuration: Some(ChunkKeyEncodingConfiguration { separator }),
        })
    }
}

// ---------------------------------------------------------------------------
// Codec specification
// ---------------------------------------------------------------------------

/// A codec entry in the v3 codec chain.
///
/// Each entry has a `name` and an optional `configuration` object.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodecSpec {
    /// Codec name (e.g., `"bytes"`, `"gzip"`, `"zstd"`).
    pub name: String,
    /// Optional codec configuration.
    #[serde(default)]
    pub configuration: Option<serde_json::Map<String, serde_json::Value>>,
}

// ---------------------------------------------------------------------------
// Fill value (v3)
// ---------------------------------------------------------------------------

/// Fill value representation in Zarr v3.
///
/// V3 uses a richer representation than v2, including an explicit
/// `NaN` member for floating-point types.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
#[derive(Default)]
pub enum FillValueJsonV3 {
    /// The default fill value (zero for numeric types).
    #[default]
    Default,
    /// Null / no fill value specified.
    Null,
    /// Boolean fill value.
    Bool(bool),
    /// Integer fill value.
    Int(i64),
    /// Unsigned integer fill value.
    Uint(u64),
    /// Float fill value (may be a JSON number or a string like `"NaN"`).
    Float(f64),
    /// Special floating-point values encoded as strings.
    ///
    /// Before `String`, which takes every string that an earlier variant does not.
    Special(V3SpecialFillValue),
    /// String fill value, or the JSON of the pair of a complex number.
    String(String),
}

/// Special floating-point fill values in Zarr v3.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum V3SpecialFillValue {
    #[serde(rename = "Infinity")]
    Infinity,
    #[serde(rename = "-Infinity")]
    NegInfinity,
    #[serde(rename = "NaN")]
    NaN,
}

impl FillValueJsonV3 {
    /// Convert to the canonical `FillValue` type.
    pub fn to_fill_value(&self) -> FillValue {
        match self {
            Self::Default => FillValue::Default,
            Self::Null => FillValue::Null,
            Self::Bool(b) => FillValue::Bool(*b),
            Self::Int(i) => FillValue::Int(*i),
            Self::Uint(u) => FillValue::Uint(*u),
            Self::Float(f) => {
                // Check if this is a special float value by examining the JSON
                // representation. Since we already have f64, we check for NaN/Infinity.
                if f.is_nan() {
                    FillValue::Float("NaN".to_string())
                } else if f.is_infinite() && f.is_sign_positive() {
                    FillValue::Float("Infinity".to_string())
                } else if f.is_infinite() && f.is_sign_negative() {
                    FillValue::Float("-Infinity".to_string())
                } else {
                    FillValue::Float(
                        serde_json::Number::from_f64(*f)
                            .map(|n| n.to_string())
                            .unwrap_or_else(|| "NaN".to_string()),
                    )
                }
            }
            Self::String(s) => FillValue::String(s.clone()),
            Self::Special(s) => FillValue::Float(match s {
                V3SpecialFillValue::Infinity => "Infinity".to_string(),
                V3SpecialFillValue::NegInfinity => "-Infinity".to_string(),
                V3SpecialFillValue::NaN => "NaN".to_string(),
            }),
        }
    }
}

// ---------------------------------------------------------------------------
// Shard metadata (v3 sharding codec)
// ---------------------------------------------------------------------------

/// Metadata for a sharded array.
///
/// When an array uses the sharding codec, all chunks are stored within
// ---------------------------------------------------------------------------
// ZarrJson conversions
// ---------------------------------------------------------------------------

impl ZarrJson {
    /// Parse a `zarr.json` document.
    #[cfg(feature = "std")]
    pub fn parse(text: &str) -> Result<Self, ParseError> {
        serde_json::from_str(text).map_err(ParseError::Json)
    }

    /// Serialize this metadata to a `zarr.json` document.
    #[cfg(feature = "std")]
    pub fn to_json(&self) -> Result<String, SerializeError> {
        serde_json::to_string_pretty(self).map_err(SerializeError::Json)
    }

    /// Convert to the canonical `ArrayMetadata` if this is an array node.
    pub fn to_array_canonical(&self) -> Option<ArrayMetadata> {
        match self {
            Self::Array {
                zarr_format: _,
                shape,
                data_type,
                chunk_grid,
                chunk_key_encoding,
                codecs,
                fill_value,
                order,
                dimension_names,
            } => {
                let chunks = chunk_grid
                    .configuration
                    .as_ref()
                    .map(|c| c.chunk_shape.clone())
                    .unwrap_or_else(|| shape.clone());

                let separator = chunk_key_encoding.configuration.as_ref().map_or_else(
                    || default_separator(&chunk_key_encoding.name),
                    |configuration| configuration.separator,
                );

                Some(ArrayMetadata {
                    version: ZarrVersion::V3,
                    shape: shape.clone(),
                    chunks,
                    dtype: data_type.clone(),
                    fill_value: fill_value.to_fill_value(),
                    order: *order,
                    codecs: codecs.iter().map(CodecSpec::to_codec).collect(),
                    chunk_key_encoding: ChunkKeyEncoding {
                        name: chunk_key_encoding.name.clone(),
                        separator,
                    },
                    dimension_names: dimension_names.clone(),
                })
            }
            Self::Group { .. } => None,
        }
    }

    /// Convert to the canonical `GroupMetadata` if this is a group node.
    pub fn to_group_canonical(&self) -> Option<GroupMetadata> {
        match self {
            Self::Array { .. } => None,
            Self::Group {
                zarr_format: _,
                codecs,
                attributes,
            } => {
                let attrs = attributes
                    .as_ref()
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| {
                                (
                                    k.clone(),
                                    super::super::metadata::v2::json_value_to_attribute(v.clone()),
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                Some(GroupMetadata {
                    version: ZarrVersion::V3,
                    attributes: attrs,
                    codecs: codecs.iter().map(CodecSpec::to_codec).collect(),
                })
            }
        }
    }
    /// Convert ArrayMetadata to its Zarr v3 JSON representation.
    ///
    /// ## Contract
    ///
    /// Inverse of to_array_canonical: round-tripping through
    /// from_array_metadata -> serialize -> parse -> to_array_canonical
    /// preserves shape, chunks, dtype, order, codecs, and
    /// chunk_key_encoding. Nothing is translated, so the result for the metadata of a
    /// v2 array is not valid Zarr v3. write_zarr_json translates it.
    pub fn from_array_metadata(meta: &ArrayMetadata) -> Self {
        ZarrJson::Array {
            zarr_format: 3,
            shape: meta.shape.clone(),
            data_type: meta.dtype.clone(),
            chunk_grid: ChunkGrid {
                name: String::from("regular"),
                configuration: Some(ChunkGridConfiguration {
                    chunk_shape: meta.chunks.clone(),
                }),
            },
            chunk_key_encoding: ChunkKeyEncodingV3 {
                name: meta.chunk_key_encoding.name.clone(),
                configuration: Some(ChunkKeyEncodingConfiguration {
                    separator: meta.chunk_key_encoding.separator,
                }),
            },
            codecs: meta.codecs.iter().map(codec_to_spec).collect(),
            fill_value: fill_value_to_json_v3(&meta.fill_value),
            order: meta.order,
            dimension_names: meta.dimension_names.clone(),
        }
    }

    /// Convert GroupMetadata to its Zarr v3 JSON representation.
    pub fn from_group_metadata(meta: &GroupMetadata) -> Self {
        let attributes = if meta.attributes.is_empty() {
            None
        } else {
            let mut map = serde_json::Map::new();
            for (key, value) in &meta.attributes {
                map.insert(key.clone(), attribute_value_to_json(value));
            }
            Some(map)
        };

        ZarrJson::Group {
            zarr_format: 3,
            codecs: meta.codecs.iter().map(codec_to_spec).collect(),
            attributes,
        }
    }
}

// ---------------------------------------------------------------------------
// CodecSpec conversion
// ---------------------------------------------------------------------------

impl CodecSpec {
    /// Convert to a canonical `Codec`.
    pub fn to_codec(&self) -> Codec {
        let configuration: Vec<(String, String)> = self
            .configuration
            .as_ref()
            .map(|cfg| {
                cfg.iter()
                    .map(|(k, v)| (k.clone(), config_text(v)))
                    .collect()
            })
            .unwrap_or_default();
        Codec {
            name: self.name.clone(),
            configuration,
        }
    }
}

// ---------------------------------------------------------------------------
// Write-direction helpers
// ---------------------------------------------------------------------------

/// Map a canonical attribute value to JSON.
#[cfg(feature = "alloc")]
fn attribute_value_to_json(value: &super::AttributeValue) -> serde_json::Value {
    match value {
        super::AttributeValue::Bool(v) => serde_json::Value::Bool(*v),
        super::AttributeValue::Int(v) => serde_json::Value::Number((*v).into()),
        super::AttributeValue::Uint(v) => serde_json::Value::Number((*v).into()),
        super::AttributeValue::Float(v) => serde_json::Number::from_f64(*v)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        super::AttributeValue::String(v) => serde_json::Value::String(v.clone()),
        super::AttributeValue::BoolArray(values) => serde_json::Value::Array(
            values
                .iter()
                .copied()
                .map(serde_json::Value::Bool)
                .collect(),
        ),
        super::AttributeValue::IntArray(values) => serde_json::Value::Array(
            values
                .iter()
                .copied()
                .map(|v| serde_json::Value::Number(v.into()))
                .collect(),
        ),
        super::AttributeValue::UintArray(values) => serde_json::Value::Array(
            values
                .iter()
                .copied()
                .map(|v| serde_json::Value::Number(v.into()))
                .collect(),
        ),
        super::AttributeValue::FloatArray(values) => serde_json::Value::Array(
            values
                .iter()
                .copied()
                .map(|v| {
                    serde_json::Number::from_f64(v)
                        .map(serde_json::Value::Number)
                        .unwrap_or(serde_json::Value::Null)
                })
                .collect(),
        ),
        super::AttributeValue::StringArray(values) => serde_json::Value::Array(
            values
                .iter()
                .cloned()
                .map(serde_json::Value::String)
                .collect(),
        ),
    }
}

/// Map a canonical FillValue to its Zarr v3 JSON representation.
#[cfg(feature = "alloc")]
pub(super) fn fill_value_to_json_v3(fv: &FillValue) -> FillValueJsonV3 {
    match fv {
        FillValue::Default => FillValueJsonV3::Default,
        FillValue::Null => FillValueJsonV3::Null,
        FillValue::Bool(b) => FillValueJsonV3::Bool(*b),
        FillValue::Int(i) => FillValueJsonV3::Int(*i),
        FillValue::Uint(u) => FillValueJsonV3::Uint(*u),
        FillValue::Float(s) => match s.as_str() {
            "NaN" => FillValueJsonV3::Special(V3SpecialFillValue::NaN),
            "Infinity" => FillValueJsonV3::Special(V3SpecialFillValue::Infinity),
            "-Infinity" => FillValueJsonV3::Special(V3SpecialFillValue::NegInfinity),
            other => {
                if let Ok(f) = other.parse::<f64>() {
                    FillValueJsonV3::Float(f)
                } else {
                    FillValueJsonV3::Default
                }
            }
        },
        FillValue::String(s) => FillValueJsonV3::String(s.clone()),
        FillValue::Bytes(_) => FillValueJsonV3::Default,
    }
}

/// Map a canonical Codec to its Zarr v3 JSON CodecSpec.
#[cfg(feature = "alloc")]
pub(super) fn codec_to_spec(codec: &Codec) -> CodecSpec {
    let configuration = codec
        .configuration
        .iter()
        .map(|(key, text)| (key.clone(), config_json(text)))
        .collect();
    CodecSpec {
        name: codec.name.clone(),
        // `zarr-python` refuses a `null`, and for some codecs an absent one.
        configuration: Some(configuration),
    }
}

/// The JSON value that [`config_text`] has made `text` from.
#[cfg(feature = "alloc")]
fn config_json(text: &str) -> serde_json::Value {
    if let Ok(n) = text.parse::<i64>() {
        return n.into();
    }
    if let Ok(f) = text.parse::<f64>() {
        return serde_json::Number::from_f64(f)
            .unwrap_or_else(|| serde_json::Number::from(0))
            .into();
    }
    let is_structure = text.starts_with(['[', '{']);
    match serde_json::from_str(text) {
        Ok(value) if is_structure => value,
        Ok(value @ serde_json::Value::Bool(_)) => value,
        _ => text.into(),
    }
}

// ---------------------------------------------------------------------------
// zarr.json persistence
// ---------------------------------------------------------------------------

/// Persist ArrayMetadata as zarr.json at {array_key}/zarr.json in store.
///
/// ## Contract
///
/// - array_key is the store-relative prefix (no trailing slash), and empty for the root.
/// - The written JSON is a Zarr v3 zarr.json for an array node, and describes the chunks
///   that write_array stores for `meta`. Metadata of a v2 array is translated: `"<f8"` is
///   `"float64"`, and its byte order is in a `bytes` codec. So is what earlier versions of
///   this crate accepted, such as the byte order `"native"`, the name `"crc32"` for
///   `crc32c`, and no `index_codecs` for a shard. Other names of data types and codecs in
///   v3 metadata are written as they are, so what reads the array has to know them.
/// - Returns WriteZarrJsonError::Serialize if serialization fails, or if there is no such
///   translation: for a fill value that the data type cannot have, and for a v2 array with
///   its elements in Fortran order, a dtype that v3 does not name, or a codec other than
///   gzip, zstd and crc32c.
/// - Returns WriteZarrJsonError::Store if the store write fails.
#[cfg(feature = "std")]
pub fn write_zarr_json<S: crate::store::Store>(
    store: &mut S,
    array_key: &str,
    meta: &ArrayMetadata,
) -> Result<(), WriteZarrJsonError> {
    let json = super::v3_translation::to_v3(meta)
        .map_err(|message| SerializeError::Json(serde::ser::Error::custom(message)))
        .and_then(|meta| ZarrJson::from_array_metadata(&meta).to_json())
        .map_err(WriteZarrJsonError::Serialize)?;
    let meta_key = document_key(array_key);
    store
        .set(&meta_key, json.as_bytes())
        .map_err(|e| WriteZarrJsonError::Store(e.to_string()))
}

/// The key of the document of a node. That of the root is empty or `.`, as for chunks.
#[cfg(feature = "std")]
fn document_key(node_key: &str) -> String {
    if matches!(node_key, "" | ".") {
        String::from("zarr.json")
    } else {
        alloc::format!("{node_key}/zarr.json")
    }
}

/// Persist GroupMetadata as zarr.json at {group_key}/zarr.json in store. The key of the
/// root group is empty.
#[cfg(feature = "std")]
pub fn write_group_json<S: crate::store::Store>(
    store: &mut S,
    group_key: &str,
    meta: &GroupMetadata,
) -> Result<(), WriteZarrJsonError> {
    let doc = ZarrJson::from_group_metadata(meta);
    let json = doc.to_json().map_err(WriteZarrJsonError::Serialize)?;
    let meta_key = document_key(group_key);
    store
        .set(&meta_key, json.as_bytes())
        .map_err(|e| WriteZarrJsonError::Store(e.to_string()))
}

/// Error returned by write_zarr_json and write_group_json.
#[cfg(feature = "std")]
#[derive(Debug)]
pub enum WriteZarrJsonError {
    /// JSON serialization failed.
    Serialize(SerializeError),
    /// Store write failed.
    Store(String),
}

#[cfg(feature = "std")]
impl core::fmt::Display for WriteZarrJsonError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Serialize(e) => write!(f, "serialize: {e}"),
            Self::Store(s) => write!(f, "store: {s}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for WriteZarrJsonError {}

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Errors that can occur when parsing Zarr v3 metadata.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub enum ParseError {
    Json(serde_json::Error),
}

#[cfg(feature = "std")]
impl core::fmt::Display for ParseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Json(e) => write!(f, "JSON parse error: {e}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ParseError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(e) => Some(e),
        }
    }
}

/// Errors that can occur when serializing Zarr v3 metadata.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub enum SerializeError {
    Json(serde_json::Error),
}

#[cfg(feature = "std")]
impl core::fmt::Display for SerializeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Json(e) => write!(f, "JSON serialize error: {e}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for SerializeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(e) => Some(e),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(feature = "std")]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_zarr_json_array() {
        let json = r#"{
  "zarr_format": 3,
  "node_type": "array",
  "shape": [100, 100],
  "data_type": "float64",
  "chunk_grid": {
    "name": "regular",
    "configuration": {
      "chunk_shape": [10, 10]
    }
  },
  "chunk_key_encoding": {
    "name": "default",
    "configuration": {
      "separator": "/"
    }
  },
  "codecs": [
    {"name": "bytes", "configuration": {"endian": "little"}},
    {"name": "gzip", "configuration": {"level": 1}}
  ],
  "fill_value": 0.0,
  "order": "C"
}"#;
        let meta = ZarrJson::parse(json).expect("must parse");
        match &meta {
            ZarrJson::Array {
                shape, data_type, ..
            } => {
                assert_eq!(shape, &[100, 100]);
                assert_eq!(data_type, "float64");
            }
            _ => panic!("expected Array node"),
        }
    }

    #[test]
    fn test_parse_zarr_json_group() {
        let json = r#"{
  "zarr_format": 3,
  "node_type": "group"
}"#;
        let meta = ZarrJson::parse(json).expect("must parse");
        assert!(matches!(meta, ZarrJson::Group { .. }));
    }

    #[test]
    fn test_array_to_canonical() {
        let json = r#"{
  "zarr_format": 3,
  "node_type": "array",
  "shape": [50, 50],
  "data_type": "int32",
  "chunk_grid": {
    "name": "regular",
    "configuration": {"chunk_shape": [10, 10]}
  },
  "chunk_key_encoding": {
    "name": "default",
    "configuration": {"separator": "/"}
  },
  "codecs": [{"name": "bytes", "configuration": {"endian": "native"}}],
  "fill_value": -1,
  "order": "C"
}"#;
        let v3 = ZarrJson::parse(json).expect("must parse");
        let canon = v3.to_array_canonical().expect("must be array");
        assert_eq!(canon.version, ZarrVersion::V3);
        assert_eq!(canon.shape, &[50, 50]);
        assert_eq!(canon.chunks, &[10, 10]);
        assert_eq!(canon.dtype, "int32");
        assert!(!canon.codecs.is_empty());
    }

    #[test]
    fn test_group_to_canonical() {
        let json = r#"{
  "zarr_format": 3,
  "node_type": "group",
  "codecs": []
}"#;
        let v3 = ZarrJson::parse(json).expect("must parse");
        let canon = v3.to_group_canonical().expect("must be group");
        assert_eq!(canon.version, ZarrVersion::V3);
    }

    #[test]
    fn test_codec_spec_to_codec() {
        let spec = CodecSpec {
            name: "gzip".to_string(),
            configuration: Some(serde_json::Map::from_iter([(
                "level".to_string(),
                serde_json::json!(3),
            )])),
        };
        let codec = spec.to_codec();
        assert_eq!(codec.name, "gzip");
        assert_eq!(codec.gzip_level(), Some(3));
    }

    #[test]
    fn test_fill_value_special_v3() {
        let json = r#"{
  "zarr_format": 3,
  "node_type": "array",
  "shape": [1],
  "data_type": "float64",
  "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1]}},
  "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
  "codecs": [],
  "fill_value": "NaN",
  "order": "C"
}"#;
        let v3 = ZarrJson::parse(json).expect("must parse");
        let canon = v3.to_array_canonical().expect("must be array");
        assert!(
            matches!(canon.fill_value, FillValue::Float(ref s) if s == "NaN")
                || matches!(canon.fill_value, FillValue::String(ref s) if s == "NaN"),
            "fill value NaN must parse to a NaN-compatible canonical value"
        );
    }

    #[test]
    fn test_sharded_array_total_chunks() {
        // A sharded array: 100x100 with 10x10 chunks -> 10x10 chunks total.
        let json = r#"{
  "zarr_format": 3,
  "node_type": "array",
  "shape": [100, 100],
  "data_type": "float32",
  "chunk_grid": {
    "name": "regular",
    "configuration": {"chunk_shape": [10, 10]}
  },
  "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
  "codecs": [
    {"name": "sharding", "configuration": {
      "index_codec": {"name": "crc32"},
      "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "gzip", "configuration": {"level": 1}}]
    }},
    {"name": "bytes", "configuration": {"endian": "little"}}
  ],
  "fill_value": 0.0,
  "order": "C"
}"#;
        let v3 = ZarrJson::parse(json).expect("must parse");
        let canon = v3.to_array_canonical().expect("must be array");
        assert_eq!(canon.total_chunks(), 100);
        assert_eq!(canon.dimension_names, None);
    }

    #[test]
    fn test_dimension_names_roundtrip() {
        let json = r#"{
  "zarr_format": 3,
  "node_type": "array",
  "shape": [3, 512, 512],
  "data_type": "float32",
  "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [1, 128, 128]}},
  "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
  "codecs": [],
  "fill_value": 0.0,
  "order": "C",
  "dimension_names": ["time", "y", "x"]
}"#;
        let v3 = ZarrJson::parse(json).expect("must parse");
        match &v3 {
            ZarrJson::Array {
                dimension_names, ..
            } => {
                assert_eq!(dimension_names.as_ref().unwrap(), &["time", "y", "x"]);
            }
            _ => panic!("expected Array"),
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn from_array_metadata_roundtrip() {
        // ArrayMetadata -> ZarrJson -> serialize -> parse -> to_array_canonical
        // Invariant: shape, chunks, dtype, order, and dimension names are preserved.
        use crate::metadata::{ArrayMetadata, ChunkKeyEncoding, Codec, FillValue, ZarrVersion};
        let meta = ArrayMetadata {
            version: ZarrVersion::V3,
            shape: vec![10, 20],
            chunks: vec![5, 5],
            dtype: String::from("float64"),
            fill_value: FillValue::Float(String::from("0")),
            order: 'C',
            codecs: vec![
                Codec {
                    name: String::from("bytes"),
                    configuration: vec![(String::from("endian"), String::from("little"))],
                },
                Codec {
                    name: String::from("gzip"),
                    configuration: vec![(String::from("level"), String::from("5"))],
                },
            ],
            chunk_key_encoding: ChunkKeyEncoding {
                name: String::from("default"),
                separator: '/',
            },
            dimension_names: Some(vec![String::from("time"), String::from("x")]),
        };
        let doc = ZarrJson::from_array_metadata(&meta);
        let json = doc.to_json().expect("must serialize");
        let parsed = ZarrJson::parse(&json).expect("must parse");
        let canonical = parsed.to_array_canonical().expect("must be array");
        assert_eq!(canonical.shape, meta.shape);
        assert_eq!(canonical.chunks, meta.chunks);
        assert_eq!(canonical.dtype, meta.dtype);
        assert_eq!(canonical.order, meta.order);
        assert_eq!(canonical.dimension_names, meta.dimension_names);
    }

    #[cfg(feature = "std")]
    #[test]
    fn from_group_metadata_roundtrip() {
        use crate::metadata::{AttributeValue, GroupMetadata, ZarrVersion};
        let meta = GroupMetadata {
            version: ZarrVersion::V3,
            attributes: vec![
                (
                    String::from("title"),
                    AttributeValue::String(String::from("example")),
                ),
                (String::from("version"), AttributeValue::Int(3)),
            ],
            codecs: vec![],
        };
        let doc = ZarrJson::from_group_metadata(&meta);
        let json = doc.to_json().expect("must serialize");
        let parsed = ZarrJson::parse(&json).expect("must parse");
        let canonical = parsed.to_group_canonical().expect("must be group");
        assert_eq!(canonical.codecs.len(), meta.codecs.len());
        assert_eq!(canonical.attributes, meta.attributes);
    }

    #[cfg(feature = "std")]
    #[test]
    fn write_zarr_json_persists_to_store() {
        use crate::metadata::{ArrayMetadata, ChunkKeyEncoding, Codec, FillValue, ZarrVersion};
        use crate::store::{InMemoryStore, Store};
        let mut store = InMemoryStore::new();
        let meta = ArrayMetadata {
            version: ZarrVersion::V3,
            shape: vec![4, 4],
            chunks: vec![2, 2],
            dtype: String::from("int32"),
            fill_value: FillValue::Int(0),
            order: 'C',
            codecs: vec![Codec {
                name: String::from("bytes"),
                configuration: vec![(String::from("endian"), String::from("little"))],
            }],
            chunk_key_encoding: ChunkKeyEncoding {
                name: String::from("default"),
                separator: '/',
            },
            dimension_names: Some(vec![String::from("y"), String::from("x")]),
        };
        write_zarr_json(&mut store, "my_array", &meta).expect("write must succeed");
        let data = store.get("my_array/zarr.json").expect("must exist");
        let text = std::str::from_utf8(&data).expect("utf8");
        let parsed = ZarrJson::parse(text).expect("must parse");
        let canonical = parsed.to_array_canonical().expect("must be array");
        assert_eq!(canonical.shape, vec![4, 4]);
        assert_eq!(canonical.chunks, vec![2, 2]);
        assert_eq!(canonical.dtype, "int32");
        assert_eq!(canonical.order, 'C');

        // `zarr-python` refuses a document with any other field.
        let json: serde_json::Value = serde_json::from_str(text).expect("json");
        let fields: Vec<&String> = json.as_object().expect("object").keys().collect();
        let of_the_specification = [
            "chunk_grid",
            "chunk_key_encoding",
            "codecs",
            "data_type",
            "dimension_names",
            "fill_value",
            "node_type",
            "shape",
            "zarr_format",
        ];
        assert!(
            fields
                .iter()
                .all(|field| of_the_specification.contains(&field.as_str())),
            "{fields:?}"
        );

        // The chunks of a v2 array in Fortran order are not those of a v3 array.
        let fortran = ArrayMetadata { order: 'F', ..meta };
        let text = ZarrJson::from_array_metadata(&fortran).to_json();
        let text = text.expect("json");
        assert!(text.contains("\"order\": \"F\""), "{text}");
        let parsed = ZarrJson::parse(&text).expect("must parse");
        assert_eq!(parsed.to_array_canonical().expect("array").order, 'F');
    }
}
