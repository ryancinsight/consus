//! Zarr v2 metadata parsing and serialization.
//!
//! ## Zarr v2 Specification
//!
//! Zarr v2 stores array metadata in `.zarray` files and group metadata
//! in `.zgroup` files. Both are JSON documents. Attributes are stored
//! separately in `.zattrs`.
//!
//! ## File Structure
//!
//! ```text
//! array.zarr/
//! ├── .zarray          # Array metadata (this module)
//! ├── .zattrs          # Custom attributes (JSON object)
//! ├── .zgroup          # Group metadata (this module)
//! └── c/               # Chunk data directory
//!     ├── 0.0.0        # Chunk at grid coordinate (0, 0)
//!     ├── 0.0.1
//!     └── ...
//! ```
//!
//! ## Compressor ID Mapping
//!
//! | `.zarray` compressor id | consus-compression codec |
//! |-------------------------|--------------------------|
//! | `"zlib"`                | zlib (RFC 1950)          |
//! | `"gzip"`                | gzip                     |
//! | `"blosc"`               | blosc (filter ID 32001)  |
//! | `"lz4"`                 | lz4 (filter ID 32004)    |
//! | `"zstd"`                | zstd (filter ID 32015)   |
//! | `null`                  | no compression           |
//!
//! ## Filters (deprecated in v3)
//!
//! Zarr v2 allowed a `filters` array in `.zarray`. Each filter entry has
//! an `id` field mapping to an HDF5-style filter number or a custom
//! codec name. This module handles the standard set used by zarr-python.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "alloc")]
use alloc::{
    collections::BTreeMap,
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

#[cfg(feature = "alloc")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "alloc")]
use super::codec::config_text;
#[cfg(feature = "alloc")]
use super::{
    ArrayMetadata, AttributeValue, ChunkKeyEncoding, Codec, DtypeKind, FillValue, GroupMetadata,
    ZarrVersion, dtype_kind, dtype_to_element_size, fill_json::FillDocument,
};

// ---------------------------------------------------------------------------
// .zarray — Array metadata
// ---------------------------------------------------------------------------

/// Root metadata for a Zarr v2 array.
///
/// Parsed from the `.zarray` JSON file in the array directory.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(try_from = "Document", into = "Document")]
pub struct ArrayMetadataV2 {
    /// Must be 2 for Zarr v2.
    pub zarr_format: u32,

    /// Array shape as a list of dimension sizes.
    pub shape: Vec<usize>,

    /// Chunk shape as a list of chunk sizes per dimension.
    pub chunks: Vec<usize>,

    /// NumPy dtype string (e.g., `"<f8"`, `"|S10"`).
    pub dtype: String,

    /// Fill value. May be a scalar, `null`, or a special JSON value.
    pub fill_value: FillValueJson,

    /// Memory layout order: `"C"` (row-major) or `"F"` (column-major).
    pub order: char,

    /// Compressor configuration. `null` means no compression.
    pub compressor: Option<CompressorConfig>,

    /// Deprecated filter list. `null` or empty in modern files.
    pub filters: Option<Vec<FilterConfig>>,

    /// Chunk dimension separator used by filesystem-backed stores.
    ///
    /// Zarr v2 commonly uses `"."` for keys like `"0.1"`, while some stores
    /// may use `"/"` for nested chunk paths.
    pub dimension_separator: String,
}

/// A `.zarray` document, where the fill value can be a pair.
#[cfg(feature = "alloc")]
#[derive(Serialize, Deserialize)]
#[serde(rename = "ArrayMetadataV2")]
struct Document {
    zarr_format: u32,
    shape: Vec<usize>,
    chunks: Vec<usize>,
    dtype: String,
    #[serde(default)]
    fill_value: FillDocument<FillValueJson>,
    #[serde(default = "default_order")]
    order: char,
    #[serde(default)]
    compressor: Option<CompressorConfig>,
    #[serde(default)]
    filters: Option<Vec<FilterConfig>>,
    #[serde(
        default = "default_dimension_separator",
        deserialize_with = "dimension_separator"
    )]
    dimension_separator: String,
}

#[cfg(feature = "alloc")]
impl TryFrom<Document> for ArrayMetadataV2 {
    type Error = String;

    fn try_from(document: Document) -> Result<Self, String> {
        let Document {
            zarr_format,
            shape,
            chunks,
            dtype,
            fill_value,
            order,
            compressor,
            filters,
            dimension_separator,
        } = document;
        Ok(Self {
            fill_value: fill_value.into_fill(&dtype, FillValueJson::String)?,
            zarr_format,
            shape,
            chunks,
            dtype,
            order,
            compressor,
            filters,
            dimension_separator,
        })
    }
}

#[cfg(feature = "alloc")]
impl From<ArrayMetadataV2> for Document {
    fn from(metadata: ArrayMetadataV2) -> Self {
        let ArrayMetadataV2 {
            zarr_format,
            shape,
            chunks,
            dtype,
            fill_value,
            order,
            compressor,
            filters,
            dimension_separator,
        } = metadata;
        let fill_value = FillDocument::new(fill_value, &dtype, |fill| match fill {
            FillValueJson::String(text) => Some(text),
            _ => None,
        });
        Self {
            zarr_format,
            shape,
            chunks,
            dtype,
            fill_value,
            order,
            compressor,
            filters,
            dimension_separator,
        }
    }
}

fn default_order() -> char {
    'C'
}

fn default_dimension_separator() -> String {
    ".".to_string()
}

/// Read a separator. The chunks of an array with another one than these would not be
/// found, and it would read as fill values.
fn dimension_separator<'de, D: serde::Deserializer<'de>>(json: D) -> Result<String, D::Error> {
    let separator = String::deserialize(json)?;
    if matches!(separator.as_str(), "." | "/") {
        Ok(separator)
    } else {
        Err(serde::de::Error::custom(format!(
            "unknown dimension separator {separator:?}"
        )))
    }
}

/// JSON representation of a fill value in `.zarray`.
/// Zarr v2 allows `null`, scalars, and the special JSON literals
/// `Infinity`, `-Infinity`, and `NaN` (written as a string).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
#[derive(Default)]
pub enum FillValueJson {
    /// The literal JSON `null` — means "use default fill value".
    #[default]
    Null,
    /// Boolean fill value.
    Bool(bool),
    /// Integer fill value.
    Int(i64),
    /// Unsigned integer fill value.
    Uint(u64),
    /// Float fill value (may be a JSON number or a string like `"NaN"`).
    Float(f64),
    /// Special floating-point values encoded as strings by zarr-python.
    /// Must precede String(String) in declaration order so that serde's
    /// untagged deserialization tries SpecialFillValue before falling through
    /// to the generic String variant (which matches any JSON string).
    Special(SpecialFillValue),
    /// String fill value, or the JSON of the pair of a complex number.
    String(String),
}

/// Special floating-point fill values serialized as strings by zarr-python.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SpecialFillValue {
    #[serde(rename = "Infinity")]
    Infinity,
    #[serde(rename = "-Infinity")]
    NegInfinity,
    #[serde(rename = "NaN")]
    NaN,
}

impl FillValueJson {
    /// Convert the JSON fill value to the canonical `FillValue` type.
    pub fn to_fill_value(&self) -> FillValue {
        match self {
            Self::Null => FillValue::Default,
            Self::Bool(b) => FillValue::Bool(*b),
            Self::Int(i) => FillValue::Int(*i),
            Self::Uint(u) => FillValue::Uint(*u),
            Self::Float(f) => FillValue::Float(
                serde_json::Number::from_f64(*f)
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "NaN".to_string()),
            ),
            Self::String(s) => FillValue::String(s.clone()),
            Self::Special(s) => FillValue::Float(match s {
                SpecialFillValue::Infinity => "Infinity".to_string(),
                SpecialFillValue::NegInfinity => "-Infinity".to_string(),
                SpecialFillValue::NaN => "NaN".to_string(),
            }),
        }
    }
}

/// Compressor configuration in Zarr v2.
///
/// Maps to a named codec in `consus-compression`. The `id` field
/// is either a string codec name (zarr-python style) or an HDF5 filter ID.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CompressorConfig {
    /// A compressor identified by a named string id (e.g., `"zlib"`, `"gzip"`).
    Named(CompressorNamed),
    /// An HDF5-style filter with an integer id.
    FilterId(FilterIdConfig),
    /// `null` means no compression.
    Null,
}

/// Named compressor with optional configuration.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(from = "CompressorNamedDocument", into = "CompressorNamedDocument")]
pub struct CompressorNamed {
    /// Codec identifier (e.g., `"zlib"`, `"gzip"`, `"blosc"`, `"lz4"`, `"zstd"`).
    pub id: String,

    /// Optional codec configuration object (level, blocksize, etc.).
    ///
    /// The members that the entry has beside `id`, such as `cname` and `shuffle` of
    /// numcodecs, are read into it, unless it has one of that name. They are written
    /// beside `id`, where numcodecs has all settings and takes no `configuration`.
    #[serde(default)]
    pub configuration: Option<CodecConfiguration>,

    /// Inline level used by zarr-python v2 metadata. When the
    /// `configuration` object also declares `level`, the two must agree or
    /// a write is rejected. `null`, which earlier versions of `ArrayMetadataV2::to_json`
    /// wrote for no level, reads as absent here; in a `configuration`
    /// object or on a filter entry it is the text "".
    #[serde(default)]
    pub level: Option<i32>,
}

/// The JSON members of a [`CompressorNamed`].
#[cfg(feature = "alloc")]
#[derive(Serialize, Deserialize)]
struct CompressorNamedDocument {
    id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    configuration: Option<CodecConfiguration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level: Option<i32>,
    #[serde(flatten)]
    members: BTreeMap<String, serde_json::Value>,
}

#[cfg(feature = "alloc")]
impl From<CompressorNamedDocument> for CompressorNamed {
    fn from(document: CompressorNamedDocument) -> Self {
        let mut configuration = document.configuration;
        if !document.members.is_empty() {
            let known = &mut configuration.get_or_insert_default().members;
            for (name, value) in document.members {
                known.entry(name).or_insert(value);
            }
        }
        Self {
            id: document.id,
            configuration,
            level: document.level,
        }
    }
}

#[cfg(feature = "alloc")]
impl From<CompressorNamed> for CompressorNamedDocument {
    fn from(compressor: CompressorNamed) -> Self {
        let CompressorNamed {
            id,
            mut configuration,
            level,
        } = compressor;
        let mut members = BTreeMap::new();
        // Beside `id`, a member cannot have the name of another one, and a level is an
        // `i32`. The pairs of `elements` have no other form.
        let has_place = |(name, value): (&String, &serde_json::Value)| match name.as_str() {
            "id" | "configuration" => false,
            "level" => {
                level.is_none()
                    && value
                        .as_i64()
                        .is_some_and(|value| i32::try_from(value).is_ok())
            }
            _ => true,
        };
        if let Some(settings) = &mut configuration
            && settings.elements.is_empty()
            && settings.members.iter().all(has_place)
        {
            members = core::mem::take(&mut settings.members);
            configuration = None;
        }
        Self {
            id,
            configuration,
            level,
            members,
        }
    }
}

/// An HDF5 filter referenced by its numeric filter ID.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterIdConfig {
    /// HDF5 filter ID (e.g., `1` = deflate, `32004` = lz4, `32015` = zstd).
    pub id: u16,

    /// Optional filter parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub configuration: Option<CodecConfiguration>,

    /// Every other member of the entry (`level`, ...), keyed by name.
    #[serde(flatten)]
    pub members: BTreeMap<String, serde_json::Value>,
}

/// A Zarr v2 codec `configuration` object.
///
/// Used by both compressors and filters. Every member of the JSON object is
/// carried into the canonical [`Codec`] configuration, so a declared
/// `{"level": 10}` reaches the codec that validates it instead of being
/// dropped. Members are listed in order: `elements` pairs, then the other
/// members sorted by key, then the members declared inline beside `id` (a
/// string-id compressor's `level`, the members of a numeric-id compressor or
/// of a filter entry). A value is rendered as
/// its JSON text, strings unquoted and `null` empty.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CodecConfiguration {
    /// Key-value configuration pairs held under the `elements` member.
    /// Each entry is a list `[key, value]`.
    #[serde(default)]
    pub elements: Vec<CodecConfigElement>,

    /// Every other member of the configuration object (`level`, `cname`,
    /// `clevel`, ...), keyed by name.
    #[serde(flatten)]
    pub members: BTreeMap<String, serde_json::Value>,
}

/// A single key-value pair in a codec configuration.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CodecConfigElement {
    /// A two-element list `[key_name, value]`.
    Pair([String; 2]),
    /// A bare integer value (used for level, etc.).
    Value(i32),
}

/// Legacy filter configuration (Zarr v2 `filters` array entry).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterConfig {
    /// Filter identifier (string name or integer HDF5 filter ID).
    pub id: FilterId,

    /// Optional filter parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub configuration: Option<CodecConfiguration>,

    /// Every other member of the entry (`level`, `elementsize`, ...), the
    /// numcodecs form `{"id": "zlib", "level": 1}`, keyed by name.
    #[serde(flatten)]
    pub members: BTreeMap<String, serde_json::Value>,
}

/// A filter identifier: either a string name or an integer HDF5 filter ID.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FilterId {
    Name(String),
    Number(u16),
}

impl ArrayMetadataV2 {
    /// Parse a `.zarray` JSON document into an `ArrayMetadataV2`.
    #[cfg(feature = "std")]
    pub fn parse(text: &str) -> Result<Self, ParseError> {
        serde_json::from_str(text).map_err(ParseError::Json)
    }

    /// Serialize this array metadata to a `.zarray` JSON document.
    #[cfg(feature = "std")]
    pub fn to_json(&self) -> Result<String, SerializeError> {
        serde_json::to_string_pretty(self).map_err(SerializeError::Json)
    }

    /// Convert to the canonical `ArrayMetadata` representation.
    pub fn to_canonical(&self) -> ArrayMetadata {
        // The shared pipeline stores stages in encoding order (Zarr v2, "Filters").
        let filters = self.filters.iter().flatten().map(FilterConfig::to_codec);
        let compressor = self
            .compressor
            .as_ref()
            .and_then(CompressorConfig::to_codec);
        let mut codecs: Vec<Codec> = filters.chain(compressor).collect();
        // Zarr v3 states the size of an element, and numcodecs takes that of the data.
        for codec in codecs.iter_mut().filter(|codec| codec.name == "blosc") {
            if let Some(size) = dtype_to_element_size(&self.dtype)
                && codec.config_value("typesize").is_none()
            {
                let typesize = (String::from("typesize"), size.to_string());
                codec.configuration.push(typesize);
            }
        }

        ArrayMetadata {
            version: ZarrVersion::V2,
            shape: self.shape.clone(),
            chunks: self.chunks.clone(),
            dtype: self.dtype.clone(),
            fill_value: match self.fill_value {
                // A date that was not written is "not a time", the least number.
                FillValueJson::Null if dtype_kind(&self.dtype) == Some(DtypeKind::Time) => {
                    FillValue::Int(i64::MIN)
                }
                _ => self.fill_value.to_fill_value(),
            },
            order: self.order,
            codecs,
            chunk_key_encoding: ChunkKeyEncoding {
                name: String::from("v2"),
                separator: self.dimension_separator.chars().next().unwrap_or('.'),
            },
            dimension_names: None,
        }
    }
}

impl CompressorConfig {
    /// Convert to a canonical `Codec` if this compressor is not null.
    fn to_codec(&self) -> Option<Codec> {
        match self {
            Self::Named(named) => Some(named.to_codec()),
            Self::FilterId(fid) => Some(fid.to_codec()),
            Self::Null => None,
        }
    }
}

impl CompressorNamed {
    /// Convert to a canonical `Codec`.
    fn to_codec(&self) -> Codec {
        let mut configuration = codec_configuration_pairs(self.configuration.as_ref());
        if let Some(level) = self.level {
            configuration.push((String::from("level"), level.to_string()));
        }
        Codec {
            name: self.id.clone(),
            configuration,
        }
    }
}

impl FilterIdConfig {
    /// Convert an HDF5 filter ID to a canonical codec name.
    fn to_codec(&self) -> Codec {
        let name = hdf5_filter_id_to_name(self.id);
        let mut configuration = codec_configuration_pairs(self.configuration.as_ref());
        configuration.extend(member_pairs(&self.members));
        Codec {
            name,
            configuration,
        }
    }
}

impl FilterConfig {
    /// Convert to a canonical `Codec`.
    fn to_codec(&self) -> Codec {
        let name = match &self.id {
            FilterId::Name(s) => s.clone(),
            FilterId::Number(n) => hdf5_filter_id_to_name(*n),
        };
        let mut configuration = codec_configuration_pairs(self.configuration.as_ref());
        configuration.extend(member_pairs(&self.members));
        Codec {
            name,
            configuration,
        }
    }
}

impl CodecConfigElement {
    /// Convert to an optional `(key, value)` string pair.
    fn to_pair(&self) -> Option<(String, String)> {
        match self {
            Self::Pair([k, v]) => Some((k.clone(), v.clone())),
            Self::Value(v) => Some(("level".to_string(), v.to_string())),
        }
    }
}

#[inline]
fn codec_configuration_pairs(configuration: Option<&CodecConfiguration>) -> Vec<(String, String)> {
    configuration
        .map(|cfg| {
            cfg.elements
                .iter()
                .filter_map(CodecConfigElement::to_pair)
                .chain(member_pairs(&cfg.members))
                .collect()
        })
        .unwrap_or_default()
}

/// The `(key, text)` pairs of JSON object members, sorted by key.
fn member_pairs(
    members: &BTreeMap<String, serde_json::Value>,
) -> impl Iterator<Item = (String, String)> + '_ {
    members
        .iter()
        .map(|(key, value)| (key.clone(), config_text(value)))
}

/// Map an HDF5 filter ID to a codec name string.
fn hdf5_filter_id_to_name(id: u16) -> String {
    match id {
        1 => String::from("deflate"),
        2 => String::from("shuffle"),
        3 => String::from("fletcher32"),
        4 => String::from("szip"),
        5 => String::from("nbit"),
        307 => String::from("scaleoffset"),
        32001 => String::from("blosc"),
        32004 => String::from("lz4"),
        32015 => String::from("zstd"),
        _ => format!("filter{}", id),
    }
}

// ---------------------------------------------------------------------------
// .zgroup — Group metadata
// ---------------------------------------------------------------------------

/// Root metadata for a Zarr v2 group.
///
/// Parsed from the `.zgroup` JSON file in the group directory.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroupMetadataV2 {
    /// Must be 2 for Zarr v2.
    pub zarr_format: u32,

    /// Custom attributes. Parsed separately from `.zattrs`.
    #[serde(default)]
    pub attributes: Option<serde_json::Map<String, serde_json::Value>>,
}

impl GroupMetadataV2 {
    /// Parse a `.zgroup` JSON document.
    #[cfg(feature = "std")]
    pub fn parse(text: &str) -> Result<Self, ParseError> {
        serde_json::from_str(text).map_err(ParseError::Json)
    }

    /// Serialize to a `.zgroup` JSON document.
    #[cfg(feature = "std")]
    pub fn to_json(&self) -> Result<String, SerializeError> {
        serde_json::to_string_pretty(self).map_err(SerializeError::Json)
    }

    /// Convert to the canonical `GroupMetadata` representation.
    pub fn to_canonical(&self) -> GroupMetadata {
        let attributes = self
            .attributes
            .as_ref()
            .map(|m| {
                m.iter()
                    .map(|(k, v)| (k.clone(), json_value_to_attribute(v.clone())))
                    .collect()
            })
            .unwrap_or_default();
        GroupMetadata {
            version: ZarrVersion::V2,
            attributes,
            codecs: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// .zattrs — Attribute parsing helpers
// ---------------------------------------------------------------------------

/// Parse a `.zattrs` JSON document into a list of `(name, value)` pairs.
#[cfg(feature = "alloc")]
pub fn parse_zattrs(text: &str) -> Result<Vec<(String, AttributeValue)>, ParseError> {
    let map: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(text).map_err(ParseError::Json)?;
    Ok(map
        .into_iter()
        .map(|(k, v)| (k, json_value_to_attribute(v)))
        .collect())
}

/// Convert a serde JSON value to an `AttributeValue`.
pub(crate) fn json_value_to_attribute(v: serde_json::Value) -> AttributeValue {
    match v {
        serde_json::Value::Bool(b) => AttributeValue::Bool(b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                AttributeValue::Int(i)
            } else if let Some(u) = n.as_u64() {
                AttributeValue::Uint(u)
            } else if let Some(f) = n.as_f64() {
                AttributeValue::Float(f)
            } else {
                AttributeValue::String(n.to_string())
            }
        }
        serde_json::Value::String(s) => AttributeValue::String(s),
        serde_json::Value::Array(arr) => {
            // Try to determine the array element type from the first element.
            let values: Vec<AttributeValue> =
                arr.into_iter().map(json_value_to_attribute).collect();
            if values.is_empty() {
                return AttributeValue::StringArray(vec![]);
            }
            match &values[0] {
                AttributeValue::Bool(_) => {
                    if let Ok(parsed) = values
                        .into_iter()
                        .map(|av| match av {
                            AttributeValue::Bool(b) => Ok(b),
                            _ => Err(()),
                        })
                        .collect()
                    {
                        AttributeValue::BoolArray(parsed)
                    } else {
                        AttributeValue::StringArray(vec![])
                    }
                }
                AttributeValue::Int(_) => {
                    if let Ok(parsed) = values
                        .into_iter()
                        .map(|av| match av {
                            AttributeValue::Int(i) => Ok(i),
                            AttributeValue::Uint(u) => Ok(i64::try_from(u).unwrap_or(i64::MAX)),
                            _ => Err(()),
                        })
                        .collect()
                    {
                        AttributeValue::IntArray(parsed)
                    } else {
                        AttributeValue::StringArray(vec![])
                    }
                }
                AttributeValue::Uint(_) => {
                    if let Ok(parsed) = values
                        .into_iter()
                        .map(|av| match av {
                            AttributeValue::Uint(u) => Ok(u),
                            AttributeValue::Int(i) => Ok(u64::try_from(i).unwrap_or(u64::MAX)),
                            _ => Err(()),
                        })
                        .collect()
                    {
                        AttributeValue::UintArray(parsed)
                    } else {
                        AttributeValue::StringArray(vec![])
                    }
                }
                AttributeValue::Float(_) => {
                    if let Ok(parsed) = values
                        .into_iter()
                        .map(|av| match av {
                            AttributeValue::Float(f) => Ok(f),
                            AttributeValue::Int(i) => Ok(i as f64),
                            AttributeValue::Uint(u) => Ok(u as f64),
                            _ => Err(()),
                        })
                        .collect()
                    {
                        AttributeValue::FloatArray(parsed)
                    } else {
                        AttributeValue::StringArray(vec![])
                    }
                }
                AttributeValue::String(_) => {
                    if let Ok(parsed) = values
                        .into_iter()
                        .map(|av| match av {
                            AttributeValue::String(s) => Ok(s),
                            _ => Err(()),
                        })
                        .collect()
                    {
                        AttributeValue::StringArray(parsed)
                    } else {
                        AttributeValue::StringArray(vec![])
                    }
                }
                _ => AttributeValue::StringArray(vec![]),
            }
        }
        _ => AttributeValue::String(v.to_string()),
    }
}

// ---------------------------------------------------------------------------
// Serialization helpers
// ---------------------------------------------------------------------------

/// Serialize a list of `(String, AttributeValue)` pairs to a `.zattrs` JSON document.
#[cfg(feature = "alloc")]
pub fn serialize_zattrs(attrs: &[(String, AttributeValue)]) -> Result<String, SerializeError> {
    let mut map = serde_json::Map::new();
    for (k, v) in attrs {
        map.insert(k.clone(), attribute_to_json_value(v));
    }
    serde_json::to_string_pretty(&map).map_err(SerializeError::Json)
}

/// Convert an `AttributeValue` to a serde JSON value.
fn attribute_to_json_value(av: &AttributeValue) -> serde_json::Value {
    match av {
        AttributeValue::Bool(b) => serde_json::Value::Bool(*b),
        AttributeValue::Int(i) => serde_json::json!(*i),
        AttributeValue::Uint(u) => serde_json::json!(*u),
        AttributeValue::Float(f) => serde_json::json!(*f),
        AttributeValue::String(s) => serde_json::Value::String(s.clone()),
        AttributeValue::BoolArray(arr) => {
            serde_json::Value::Array(arr.iter().map(|b| serde_json::Value::Bool(*b)).collect())
        }
        AttributeValue::IntArray(arr) => {
            serde_json::Value::Array(arr.iter().map(|i| serde_json::json!(i)).collect())
        }
        AttributeValue::UintArray(arr) => {
            serde_json::Value::Array(arr.iter().map(|u| serde_json::json!(u)).collect())
        }
        AttributeValue::FloatArray(arr) => {
            serde_json::Value::Array(arr.iter().map(|f| serde_json::json!(f)).collect())
        }
        AttributeValue::StringArray(arr) => serde_json::Value::Array(
            arr.iter()
                .map(|s| serde_json::Value::String(s.clone()))
                .collect(),
        ),
    }
}

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Errors that can occur when parsing Zarr v2 metadata.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub enum ParseError {
    Json(serde_json::Error),
}

#[cfg(feature = "std")]
impl std::fmt::Display for ParseError {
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

/// Errors that can occur when serializing Zarr v2 metadata.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub enum SerializeError {
    Json(serde_json::Error),
}

#[cfg(feature = "std")]
impl std::fmt::Display for SerializeError {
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
    fn test_parse_zarray_minimal() {
        let json = r#"{
            "zarr_format": 2,
            "shape": [10, 10],
            "chunks": [5, 5],
            "dtype": "<f8",
            "fill_value": 0.0,
            "order": "C",
            "compressor": null,
            "filters": null
        }"#;
        let meta = ArrayMetadataV2::parse(json).expect("must parse");
        assert_eq!(meta.zarr_format, 2);
        assert_eq!(meta.shape, &[10, 10]);
        assert_eq!(meta.chunks, &[5, 5]);
        assert_eq!(meta.dtype, "<f8");
        assert!(meta.compressor.is_none());
    }

    #[test]
    fn test_parse_zarray_with_gzip() {
        let json = r#"{
            "zarr_format": 2,
            "shape": [100],
            "chunks": [10],
            "dtype": "<i4",
            "fill_value": -999,
            "order": "C",
            "compressor": {"id": "gzip", "configuration": {"level": 1}},
            "filters": null
        }"#;
        let meta = ArrayMetadataV2::parse(json).expect("must parse");
        let comp = meta.compressor.expect("compressor must be present");
        match comp {
            CompressorConfig::Named(n) => {
                assert_eq!(n.id, "gzip");
                let cfg = n.configuration.as_ref().expect("gzip config must exist");
                assert!(cfg.elements.is_empty());
                assert_eq!(
                    cfg.members.iter().collect::<Vec<_>>(),
                    [(&String::from("level"), &serde_json::json!(1))]
                );
            }
            _ => panic!("expected Named compressor"),
        }
    }

    #[test]
    fn members_beside_id_reach_the_codec_configuration() {
        let json = r#"{
            "zarr_format": 2, "shape": [8], "chunks": [8], "dtype": "<f8",
            "fill_value": 0.0, "order": "C",
            "compressor": {"id": 32015, "level": 1, "configuration": {"level": 9}},
            "filters": [
                {"id": "shuffle", "elementsize": 8},
                {"id": 32008, "configuration": {"elements": [["a", "b"]], "z": 1, "s": "x"},
                 "level": 2, "clevel": null}
            ]
        }"#;
        let meta = ArrayMetadataV2::parse(json).expect("must parse");
        let codecs = meta.to_canonical().codecs;
        let codec = |name: &str, pairs: &[(&str, &str)]| Codec {
            name: name.into(),
            configuration: pairs
                .iter()
                .map(|(key, value)| ((*key).into(), (*value).into()))
                .collect(),
        };
        assert_eq!(
            codecs,
            [
                codec("shuffle", &[("elementsize", "8")]),
                codec(
                    "filter32008",
                    &[
                        ("a", "b"),
                        ("s", "x"),
                        ("z", "1"),
                        ("clevel", ""),
                        ("level", "2")
                    ]
                ),
                codec("zstd", &[("level", "9"), ("level", "1")]),
            ]
        );
        assert_eq!(
            serde_json::to_string(&meta.compressor).expect("serializes"),
            r#"{"id":32015,"configuration":{"elements":[],"level":9},"level":1}"#
        );
        let reparsed = ArrayMetadataV2::parse(&meta.to_json().expect("serializes"))
            .expect("serialized metadata parses");
        assert_eq!(reparsed.to_canonical().codecs, codecs);
    }

    #[test]
    fn compressors_are_written_in_the_form_of_numcodecs() {
        for (json, written) in [
            (r#"{"id":"zlib","level":1}"#, r#"{"id":"zlib","level":1}"#),
            (
                r#"{"id":"zlib","configuration":null,"level":null}"#,
                r#"{"id":"zlib"}"#,
            ),
            (
                r#"{"id":"zlib","configuration":{"level":1}}"#,
                r#"{"id":"zlib","level":1}"#,
            ),
            (
                r#"{"id":"blosc","cname":"lz4","shuffle":1}"#,
                r#"{"id":"blosc","cname":"lz4","shuffle":1}"#,
            ),
            // Two levels, which no writer accepts, and pairs stay as they are.
            (
                r#"{"id":"zlib","configuration":{"level":1},"level":2}"#,
                r#"{"id":"zlib","configuration":{"elements":[],"level":1},"level":2}"#,
            ),
            (
                r#"{"id":"zlib","configuration":{"elements":[["level","1"]]}}"#,
                r#"{"id":"zlib","configuration":{"elements":[["level","1"]]}}"#,
            ),
            (
                r#"{"id":"zlib","configuration":{"level":"1"}}"#,
                r#"{"id":"zlib","configuration":{"elements":[],"level":"1"}}"#,
            ),
            (
                r#"{"id":"zlib","configuration":{"id":"x"}}"#,
                r#"{"id":"zlib","configuration":{"elements":[],"id":"x"}}"#,
            ),
            (r#"{"id":32015,"configuration":null}"#, r#"{"id":32015}"#),
        ] {
            let entry: CompressorConfig = serde_json::from_str(json).expect("parses");
            assert_eq!(serde_json::to_string(&entry).expect("serializes"), written);
        }
    }

    #[test]
    fn test_parse_zgroup() {
        let json = r#"{"zarr_format": 2}"#;
        let meta = GroupMetadataV2::parse(json).expect("must parse");
        assert_eq!(meta.zarr_format, 2);
    }

    #[test]
    fn test_array_metadata_v2_to_canonical() {
        let json = r#"{
  "zarr_format": 2,
  "shape": [100, 100],
  "chunks": [10, 10],
  "dtype": "<f8",
  "fill_value": 0.0,
  "order": "C",
  "compressor": {"id": "gzip", "configuration": {"level": 1}},
  "filters": null
}"#;
        let v2 = ArrayMetadataV2::parse(json).unwrap();
        let canon = v2.to_canonical();
        assert_eq!(canon.version, ZarrVersion::V2);
        assert_eq!(canon.shape, vec![100, 100]);
        assert_eq!(canon.chunks, vec![10, 10]);
        assert_eq!(canon.dtype, "<f8");
        assert_eq!(canon.order, 'C');
        assert_eq!(canon.codecs.len(), 1);
        assert_eq!(canon.codecs[0].name, "gzip");
        assert_eq!(canon.codecs[0].config_value("level"), Some("1"));
        assert_eq!(canon.chunk_key_encoding.name, "v2");
        assert_eq!(canon.chunk_key_encoding.separator, '.');
    }

    #[test]
    fn test_array_metadata_v2_to_canonical_preserves_inline_gzip_level() {
        let json = r#"{
  "zarr_format": 2,
  "shape": [5, 4],
  "chunks": [2, 2],
  "dtype": "<f8",
  "fill_value": 0.0,
  "order": "C",
  "filters": null,
  "dimension_separator": ".",
  "compressor": {
    "id": "gzip",
    "level": 1
  }
}"#;
        let v2 = ArrayMetadataV2::parse(json).unwrap();
        let canon = v2.to_canonical();
        assert_eq!(canon.codecs.len(), 1);
        assert_eq!(canon.codecs[0].name, "gzip");
        assert_eq!(
            canon.codecs[0].configuration,
            vec![(String::from("level"), String::from("1"))]
        );
        assert_eq!(canon.chunk_key_encoding.name, "v2");
        assert_eq!(canon.chunk_key_encoding.separator, '.');
    }

    #[test]
    fn test_array_metadata_v2_to_canonical_preserves_dot_dimension_separator() {
        let json = r#"{
  "zarr_format": 2,
  "shape": [4, 6],
  "chunks": [2, 3],
  "dtype": "<i4",
  "fill_value": -1,
  "order": "C",
  "filters": null,
  "dimension_separator": "."
}"#;
        let v2 = ArrayMetadataV2::parse(json).unwrap();
        let canon = v2.to_canonical();
        assert_eq!(canon.chunk_key_encoding.name, "v2");
        assert_eq!(canon.chunk_key_encoding.separator, '.');
    }

    #[test]
    fn test_array_metadata_v2_to_canonical_preserves_slash_dimension_separator() {
        let json = r#"{
  "zarr_format": 2,
  "shape": [4, 6],
  "chunks": [2, 3],
  "dtype": "<i4",
  "fill_value": -1,
  "order": "C",
  "filters": null,
  "dimension_separator": "/"
}"#;
        let v2 = ArrayMetadataV2::parse(json).unwrap();
        let canon = v2.to_canonical();
        assert_eq!(canon.chunk_key_encoding.name, "v2");
        assert_eq!(canon.chunk_key_encoding.separator, '/');
    }

    #[test]
    fn an_unknown_dimension_separator_is_an_error() {
        for separator in ["", "-", "//"] {
            let json = format!(
                r#"{{"zarr_format": 2, "shape": [1], "chunks": [1], "dtype": "|u1",
                    "fill_value": 0, "order": "C", "compressor": null, "filters": null,
                    "dimension_separator": "{separator}"}}"#
            );
            assert!(ArrayMetadataV2::parse(&json).is_err(), "{separator:?}");
        }
    }

    #[test]
    fn test_fill_value_special() {
        let json = r#"{
            "zarr_format": 2,
            "shape": [1],
            "chunks": [1],
            "dtype": "<f8",
            "fill_value": "NaN",
            "order": "C",
            "compressor": null,
            "filters": null
        }"#;
        let meta = ArrayMetadataV2::parse(json).expect("must parse");
        let is_nan = match meta.fill_value {
            FillValueJson::Special(SpecialFillValue::NaN) => true,
            FillValueJson::String(ref s) if s == "NaN" => true,
            _ => false,
        };
        assert!(
            is_nan,
            "fill value NaN must parse to a NaN-compatible canonical value"
        );
    }

    #[test]
    fn test_zattrs_roundtrip() {
        let attrs = vec![
            ("temperature".to_string(), AttributeValue::Float(298.15)),
            (
                "dimensions".to_string(),
                AttributeValue::IntArray(vec![3, 512, 512]),
            ),
            (
                "name".to_string(),
                AttributeValue::String("run_001".to_string()),
            ),
        ];
        let json = serialize_zattrs(&attrs).expect("must serialize");
        let parsed = parse_zattrs(&json).expect("must parse");
        assert_eq!(parsed.len(), 3);
        assert!(parsed.iter().any(|(k, _)| k == "temperature"));
        assert!(parsed.iter().any(|(k, _)| k == "dimensions"));
        assert!(parsed.iter().any(|(k, _)| k == "name"));
    }

    #[test]
    fn test_hdf5_filter_id_mapping() {
        assert_eq!(hdf5_filter_id_to_name(1), "deflate");
        assert_eq!(hdf5_filter_id_to_name(32004), "lz4");
        assert_eq!(hdf5_filter_id_to_name(32015), "zstd");
        assert_eq!(hdf5_filter_id_to_name(32001), "blosc");
        assert_eq!(hdf5_filter_id_to_name(999), "filter999");
    }

    #[test]
    fn test_dtype_v2_numpy() {
        // Regression: ensure dtype parsing is not broken by v2 module
        let json = r#"{
            "zarr_format": 2,
            "shape": [5],
            "chunks": [5],
            "dtype": "|S32",
            "fill_value": "",
            "order": "C",
            "compressor": null,
            "filters": null
        }"#;
        let meta = ArrayMetadataV2::parse(json).expect("must parse");
        assert_eq!(meta.dtype, "|S32");
    }
}
