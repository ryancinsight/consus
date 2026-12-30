//! Borrowed ONNX document vocabulary.

use alloc::boxed::Box;
use alloc::vec::Vec;

/// ONNX tensor element type code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ElementType {
    /// IEEE binary32.
    Float,
    /// Unsigned 8-bit integer.
    Uint8,
    /// Signed 8-bit integer.
    Int8,
    /// Unsigned 16-bit integer.
    Uint16,
    /// Signed 16-bit integer.
    Int16,
    /// Signed 32-bit integer.
    Int32,
    /// Signed 64-bit integer.
    Int64,
    /// UTF-8 string.
    String,
    /// Boolean.
    Bool,
    /// IEEE binary16.
    Float16,
    /// IEEE binary64.
    Double,
    /// Unsigned 32-bit integer.
    Uint32,
    /// Unsigned 64-bit integer.
    Uint64,
    /// Complex binary64.
    Complex64,
    /// Complex binary128.
    Complex128,
    /// Brain floating point 16.
    Bfloat16,
    /// Unknown extension code retained from the document.
    Unknown(i32),
}

impl From<i32> for ElementType {
    fn from(value: i32) -> Self {
        match value {
            1 => Self::Float,
            2 => Self::Uint8,
            3 => Self::Int8,
            4 => Self::Uint16,
            5 => Self::Int16,
            6 => Self::Int32,
            7 => Self::Int64,
            8 => Self::String,
            9 => Self::Bool,
            10 => Self::Float16,
            11 => Self::Double,
            12 => Self::Uint32,
            13 => Self::Uint64,
            14 => Self::Complex64,
            15 => Self::Complex128,
            16 => Self::Bfloat16,
            code => Self::Unknown(code),
        }
    }
}

/// Tensor type and static dimensions exposed by ONNX metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Element representation.
    pub element_type: ElementType,
    /// Static dimensions. Symbolic or absent dimensions are represented by `None`.
    pub dimensions: Vec<Option<u64>>,
}

/// Named graph input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueInfo<'a> {
    /// Borrowed ONNX value name.
    pub name: &'a str,
    /// Optional tensor metadata.
    pub tensor: Option<TensorInfo>,
}

/// Graph computation node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node<'a> {
    /// Borrowed node name.
    pub name: &'a str,
    /// Borrowed operator name.
    pub operation: &'a str,
    /// Borrowed operator domain.
    pub domain: &'a str,
    /// Borrowed input names in declared order.
    pub inputs: Vec<&'a str>,
    /// Borrowed output names in declared order.
    pub outputs: Vec<&'a str>,
}

/// Static tensor initializer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Initializer<'a> {
    /// Borrowed tensor name.
    pub name: &'a str,
    /// Tensor element representation.
    pub element_type: ElementType,
    /// Static dimensions.
    pub dimensions: Vec<u64>,
    /// Borrowed raw little-endian payload, when encoded in `raw_data`.
    pub raw_data: &'a [u8],
}

/// Imported operator-set declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OperatorSet<'a> {
    /// Borrowed operator domain; empty denotes the standard ONNX domain.
    pub domain: &'a str,
    /// Operator-set version.
    pub version: i64,
}

/// Borrowed ONNX model document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDocument<'a> {
    /// ONNX IR version.
    pub ir_version: i64,
    /// Producer name.
    pub producer_name: &'a str,
    /// Producer version.
    pub producer_version: &'a str,
    /// Model domain.
    pub domain: &'a str,
    /// Model version.
    pub model_version: i64,
    /// Graph name.
    pub graph_name: &'a str,
    /// Declared graph inputs, including names that may also be initializers.
    pub inputs: Vec<ValueInfo<'a>>,
    /// Graph outputs.
    pub outputs: Vec<ValueInfo<'a>>,
    /// Topologically declared graph nodes.
    pub nodes: Vec<Node<'a>>,
    /// Static tensor initializers.
    pub initializers: Vec<Initializer<'a>>,
    /// Imported operator sets.
    pub operator_sets: Vec<OperatorSet<'a>>,
}

/// Complete tensor payload parsed from an ONNX `TensorProto`.
///
/// Supports both zero-copy little-endian `raw_data` (field 9) and typed repeated
/// protobuf fields (`float_data`, `int32_data`, `int64_data`, `double_data`,
/// `uint64_data`).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorData<'a> {
    /// Borrowed tensor name (empty for anonymous attribute tensors).
    pub name: &'a str,
    /// Tensor element representation.
    pub element_type: ElementType,
    /// Static tensor dimensions.
    pub dimensions: Vec<u64>,
    /// Borrowed raw little-endian payload, when encoded in `raw_data`.
    pub raw_data: &'a [u8],
    /// Inline IEEE binary32 elements (`float_data`, field 4).
    pub float_data: Vec<f32>,
    /// Inline 32-bit signed integer elements (`int32_data`, field 5).
    pub int32_data: Vec<i32>,
    /// Inline 64-bit signed integer elements (`int64_data`, field 7).
    pub int64_data: Vec<i64>,
    /// Inline IEEE binary64 elements (`double_data`, field 10).
    pub double_data: Vec<f64>,
    /// Inline 64-bit unsigned integer elements (`uint64_data`, field 11).
    pub uint64_data: Vec<u64>,
}

impl<'a> TensorData<'a> {
    /// Expected number of scalar elements (`1` for scalar rank-0 tensors), or
    /// `None` if the dimension product overflows `usize`.
    #[must_use]
    pub fn element_count(&self) -> Option<usize> {
        let mut count = 1usize;
        for &d in &self.dimensions {
            let dim = usize::try_from(d).ok()?;
            count = count.checked_mul(dim)?;
        }
        Some(count)
    }

    /// Decode `Float` tensor elements as `Vec<f32>` from either `raw_data` or `float_data`.
    #[must_use]
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        if self.element_type != ElementType::Float {
            return None;
        }
        if !self.raw_data.is_empty() {
            if !self.raw_data.len().is_multiple_of(4) {
                return None;
            }
            let out: Vec<f32> = self
                .raw_data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            return Some(out);
        }
        if !self.float_data.is_empty() || self.element_count() == Some(0) {
            return Some(self.float_data.clone());
        }
        None
    }

    /// Decode `Int64` or `Int32` tensor elements as `Vec<i64>` from `raw_data` or inline fields.
    #[must_use]
    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        match self.element_type {
            ElementType::Int64 => {
                if !self.raw_data.is_empty() {
                    if !self.raw_data.len().is_multiple_of(8) {
                        return None;
                    }
                    let out: Vec<i64> = self
                        .raw_data
                        .chunks_exact(8)
                        .map(|c| {
                            i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                        })
                        .collect();
                    return Some(out);
                }
                if !self.int64_data.is_empty() || self.element_count() == Some(0) {
                    return Some(self.int64_data.clone());
                }
                None
            }
            ElementType::Int32 => {
                if !self.raw_data.is_empty() {
                    if !self.raw_data.len().is_multiple_of(4) {
                        return None;
                    }
                    let out: Vec<i64> = self
                        .raw_data
                        .chunks_exact(4)
                        .map(|c| i64::from(i32::from_le_bytes([c[0], c[1], c[2], c[3]])))
                        .collect();
                    return Some(out);
                }
                if !self.int32_data.is_empty() || self.element_count() == Some(0) {
                    return Some(self.int32_data.iter().map(|&v| i64::from(v)).collect());
                }
                None
            }
            _ => None,
        }
    }

    /// Decode `Double` tensor elements as `Vec<f64>` from `raw_data` or `double_data`.
    #[must_use]
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        if self.element_type != ElementType::Double {
            return None;
        }
        if !self.raw_data.is_empty() {
            if !self.raw_data.len().is_multiple_of(8) {
                return None;
            }
            let out: Vec<f64> = self
                .raw_data
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                .collect();
            return Some(out);
        }
        if !self.double_data.is_empty() || self.element_count() == Some(0) {
            return Some(self.double_data.clone());
        }
        None
    }

    /// Decode `Bool` tensor elements as `Vec<bool>` from `raw_data` or `int32_data`.
    #[must_use]
    pub fn to_bool_vec(&self) -> Option<Vec<bool>> {
        if self.element_type != ElementType::Bool {
            return None;
        }
        if !self.raw_data.is_empty() {
            return Some(self.raw_data.iter().map(|&b| b != 0).collect());
        }
        if !self.int32_data.is_empty() || self.element_count() == Some(0) {
            return Some(self.int32_data.iter().map(|&v| v != 0).collect());
        }
        None
    }

    /// Convert into the lightweight metadata-only [`Initializer`] summary.
    #[must_use]
    pub fn to_initializer(&self) -> Initializer<'a> {
        Initializer {
            name: self.name,
            element_type: self.element_type,
            dimensions: self.dimensions.clone(),
            raw_data: self.raw_data,
        }
    }
}

/// Typed ONNX node attribute value parsed from `AttributeProto`.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum AttributeValue<'a> {
    /// 32-bit IEEE floating-point scalar (`f`, field 2).
    Float(f32),
    /// 64-bit signed integer scalar (`i`, field 3).
    Int(i64),
    /// Borrowed raw bytes / UTF-8 string (`s`, field 4).
    Bytes(&'a [u8]),
    /// Embedded tensor payload (`t`, field 5).
    Tensor(TensorData<'a>),
    /// Embedded subgraph (`g`, field 6) used by control-flow operators such as `If`.
    Graph(Box<ExecutableModel<'a>>),
    /// Sequence of 32-bit floats (`floats`, field 7).
    Floats(Vec<f32>),
    /// Sequence of 64-bit signed integers (`ints`, field 8).
    Ints(Vec<i64>),
    /// Sequence of borrowed byte strings (`strings`, field 9).
    ByteStrings(Vec<&'a [u8]>),
    /// Sequence of embedded tensors (`tensors`, field 10).
    Tensors(Vec<TensorData<'a>>),
    /// Unrecognized or unsupported `AttributeProto.type` code.
    Unknown(i32),
}

impl<'a> AttributeValue<'a> {
    /// Return the scalar `f32` value if this attribute is [`AttributeValue::Float`].
    #[must_use]
    pub const fn as_float(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            _ => None,
        }
    }

    /// Return the scalar `i64` value if this attribute is [`AttributeValue::Int`].
    #[must_use]
    pub const fn as_int(&self) -> Option<i64> {
        match *self {
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    /// Return the UTF-8 string value if this attribute is [`AttributeValue::Bytes`] containing valid UTF-8.
    #[must_use]
    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            Self::Bytes(b) => core::str::from_utf8(b).ok(),
            _ => None,
        }
    }

    /// Return the embedded tensor if this attribute is [`AttributeValue::Tensor`].
    #[must_use]
    pub const fn as_tensor(&self) -> Option<&TensorData<'a>> {
        match self {
            Self::Tensor(t) => Some(t),
            _ => None,
        }
    }

    /// Return the embedded subgraph if this attribute is [`AttributeValue::Graph`].
    #[must_use]
    pub fn as_graph(&self) -> Option<&ExecutableModel<'a>> {
        match self {
            Self::Graph(g) => Some(g.as_ref()),
            _ => None,
        }
    }

    /// Return the float slice if this attribute is [`AttributeValue::Floats`].
    #[must_use]
    pub fn as_floats(&self) -> Option<&[f32]> {
        match self {
            Self::Floats(v) => Some(v),
            _ => None,
        }
    }

    /// Return the integer slice if this attribute is [`AttributeValue::Ints`].
    #[must_use]
    pub fn as_ints(&self) -> Option<&[i64]> {
        match self {
            Self::Ints(v) => Some(v),
            _ => None,
        }
    }
}

/// Named ONNX node attribute parsed from `AttributeProto`.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute<'a> {
    /// Borrowed attribute name.
    pub name: &'a str,
    /// Decoded attribute payload.
    pub value: AttributeValue<'a>,
}

/// Graph computation node including decoded ONNX operator attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutableNode<'a> {
    /// Borrowed node name.
    pub name: &'a str,
    /// Borrowed operator name.
    pub operation: &'a str,
    /// Borrowed operator domain.
    pub domain: &'a str,
    /// Borrowed input names in declared order.
    pub inputs: Vec<&'a str>,
    /// Borrowed output names in declared order.
    pub outputs: Vec<&'a str>,
    /// Decoded node attributes in declared order.
    pub attributes: Vec<Attribute<'a>>,
}

impl<'a> ExecutableNode<'a> {
    /// Look up the first attribute with the given name.
    #[must_use]
    pub fn attribute(&self, name: &str) -> Option<&Attribute<'a>> {
        self.attributes.iter().find(|a| a.name == name)
    }

    /// Look up an `Int` attribute by name.
    #[must_use]
    pub fn attr_int(&self, name: &str) -> Option<i64> {
        self.attribute(name).and_then(|a| a.value.as_int())
    }

    /// Look up a `Float` attribute by name.
    #[must_use]
    pub fn attr_float(&self, name: &str) -> Option<f32> {
        self.attribute(name).and_then(|a| a.value.as_float())
    }

    /// Look up a UTF-8 `Bytes` attribute by name.
    #[must_use]
    pub fn attr_str(&self, name: &str) -> Option<&'a str> {
        self.attribute(name).and_then(|a| a.value.as_str())
    }

    /// Look up an `Ints` attribute by name.
    #[must_use]
    pub fn attr_ints(&self, name: &str) -> Option<&[i64]> {
        self.attribute(name).and_then(|a| a.value.as_ints())
    }

    /// Look up a `Floats` attribute by name.
    #[must_use]
    pub fn attr_floats(&self, name: &str) -> Option<&[f32]> {
        self.attribute(name).and_then(|a| a.value.as_floats())
    }

    /// Look up a `Tensor` attribute by name.
    #[must_use]
    pub fn attr_tensor(&self, name: &str) -> Option<&TensorData<'a>> {
        self.attribute(name).and_then(|a| a.value.as_tensor())
    }

    /// Look up a `Graph` attribute by name.
    #[must_use]
    pub fn attr_graph(&self, name: &str) -> Option<&ExecutableModel<'a>> {
        self.attribute(name).and_then(|a| a.value.as_graph())
    }
}

/// Complete executable ONNX model document with node attributes and typed tensor payloads.
#[derive(Debug, Clone, PartialEq)]
pub struct ExecutableModel<'a> {
    /// ONNX IR version.
    pub ir_version: i64,
    /// Producer name.
    pub producer_name: &'a str,
    /// Producer version.
    pub producer_version: &'a str,
    /// Model domain.
    pub domain: &'a str,
    /// Model version.
    pub model_version: i64,
    /// Graph name.
    pub graph_name: &'a str,
    /// Declared graph inputs, including names that may also be initializers.
    pub inputs: Vec<ValueInfo<'a>>,
    /// Graph outputs.
    pub outputs: Vec<ValueInfo<'a>>,
    /// Topologically declared graph nodes with attributes.
    pub nodes: Vec<ExecutableNode<'a>>,
    /// Static tensor initializers with raw and typed payload support.
    pub initializers: Vec<TensorData<'a>>,
    /// Imported operator sets.
    pub operator_sets: Vec<OperatorSet<'a>>,
}
