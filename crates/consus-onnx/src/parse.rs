//! ONNX ModelProto and GraphProto decoding.

use alloc::vec::Vec;
use core::fmt;

use crate::document::{
    Attribute, AttributeValue, ElementType, ExecutableModel, ExecutableNode, Initializer,
    ModelDocument, Node, OperatorSet, TensorData, TensorInfo, ValueInfo,
};
use crate::wire::{FIXED32, FIXED64, LENGTH_DELIMITED, Reader, VARINT};

/// Resource bounds enforced while parsing an untrusted ONNX document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLimits {
    /// Maximum complete document size.
    pub document_bytes: usize,
    /// Maximum one length-delimited protobuf field size.
    pub field_bytes: usize,
    /// Maximum graph node count.
    pub nodes: usize,
    /// Maximum input plus output value count.
    pub values: usize,
    /// Maximum initializer count.
    pub initializers: usize,
    /// Maximum inputs plus outputs on one node.
    pub node_names: usize,
    /// Maximum dimensions on one tensor.
    pub dimensions: usize,
    /// Maximum operator-set declarations.
    pub operator_sets: usize,
}

impl Default for ParseLimits {
    fn default() -> Self {
        Self {
            document_bytes: 1 << 30,
            field_bytes: 1 << 29,
            nodes: 1_000_000,
            values: 1_000_000,
            initializers: 1_000_000,
            node_names: 65_536,
            dimensions: 64,
            operator_sets: 256,
        }
    }
}

/// Failure while decoding an ONNX protobuf document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// Input ended within a protobuf value.
    Truncated {
        /// Byte offset of the incomplete value.
        offset: usize,
    },
    /// A protobuf varint exceeds 64 bits.
    VarintOverflow {
        /// Byte offset of the varint.
        offset: usize,
    },
    /// A length cannot be represented or added safely.
    LengthOverflow {
        /// Byte offset of the length prefix.
        offset: usize,
    },
    /// A protobuf field key is invalid.
    InvalidFieldKey {
        /// Offset after reading the key.
        offset: usize,
    },
    /// A string field is not UTF-8.
    InvalidUtf8 {
        /// Byte offset of the string field.
        offset: usize,
    },
    /// Deprecated protobuf group wire types are rejected.
    UnsupportedWireType {
        /// Wire type code.
        wire: u8,
        /// Byte offset after the key.
        offset: usize,
    },
    /// A configured resource bound was exceeded.
    LimitExceeded {
        /// Bounded resource.
        resource: &'static str,
        /// Configured maximum.
        limit: usize,
        /// Observed value.
        actual: usize,
    },
    /// ModelProto does not contain its required GraphProto.
    MissingGraph,
}

impl fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated { offset } => write!(formatter, "protobuf value truncated at {offset}"),
            Self::VarintOverflow { offset } => write!(formatter, "varint overflows at {offset}"),
            Self::LengthOverflow { offset } => write!(formatter, "length overflows at {offset}"),
            Self::InvalidFieldKey { offset } => write!(formatter, "invalid field key at {offset}"),
            Self::InvalidUtf8 { offset } => write!(formatter, "invalid UTF-8 at {offset}"),
            Self::UnsupportedWireType { wire, offset } => {
                write!(formatter, "unsupported wire type {wire} at {offset}")
            }
            Self::LimitExceeded {
                resource,
                limit,
                actual,
            } => write!(
                formatter,
                "{resource} limit exceeded: maximum {limit}, observed {actual}"
            ),
            Self::MissingGraph => formatter.write_str("ModelProto is missing GraphProto field 7"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ParseError {}

/// Parse one ONNX `ModelProto` while borrowing names and raw tensor data.
pub fn parse_model(bytes: &[u8], limits: ParseLimits) -> Result<ModelDocument<'_>, ParseError> {
    ensure_limit("document bytes", limits.document_bytes, bytes.len())?;
    let mut reader = Reader::new(bytes, limits.field_bytes);
    let mut document = ModelDocument {
        ir_version: 0,
        producer_name: "",
        producer_version: "",
        domain: "",
        model_version: 0,
        graph_name: "",
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
        initializers: Vec::new(),
        operator_sets: Vec::new(),
    };
    let mut graph_seen = false;
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, VARINT) => document.ir_version = reader.varint()? as i64,
            (2, LENGTH_DELIMITED) => document.producer_name = reader.string()?,
            (3, LENGTH_DELIMITED) => document.producer_version = reader.string()?,
            (4, LENGTH_DELIMITED) => document.domain = reader.string()?,
            (5, VARINT) => document.model_version = reader.varint()? as i64,
            (7, LENGTH_DELIMITED) => {
                parse_graph(reader.message()?, limits, &mut document)?;
                graph_seen = true;
            }
            (8, LENGTH_DELIMITED) => {
                ensure_push(
                    "operator sets",
                    limits.operator_sets,
                    document.operator_sets.len(),
                )?;
                document
                    .operator_sets
                    .push(parse_operator_set(reader.message()?)?);
            }
            _ => reader.skip(wire)?,
        }
    }
    if !graph_seen {
        return Err(ParseError::MissingGraph);
    }
    Ok(document)
}

/// Parse one ONNX `ModelProto` including node attributes and typed tensor payloads.
///
/// Like [`parse_model`], names and raw tensor payloads borrow the input slice
/// directly while all allocations stay within `limits`.
pub fn parse_executable_model(
    bytes: &[u8],
    limits: ParseLimits,
) -> Result<ExecutableModel<'_>, ParseError> {
    ensure_limit("document bytes", limits.document_bytes, bytes.len())?;
    let mut reader = Reader::new(bytes, limits.field_bytes);
    let mut model = ExecutableModel {
        ir_version: 0,
        producer_name: "",
        producer_version: "",
        domain: "",
        model_version: 0,
        graph_name: "",
        inputs: Vec::new(),
        outputs: Vec::new(),
        nodes: Vec::new(),
        initializers: Vec::new(),
        operator_sets: Vec::new(),
    };
    let mut graph_seen = false;
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, VARINT) => model.ir_version = reader.varint()? as i64,
            (2, LENGTH_DELIMITED) => model.producer_name = reader.string()?,
            (3, LENGTH_DELIMITED) => model.producer_version = reader.string()?,
            (4, LENGTH_DELIMITED) => model.domain = reader.string()?,
            (5, VARINT) => model.model_version = reader.varint()? as i64,
            (7, LENGTH_DELIMITED) => {
                parse_executable_graph(reader.message()?, limits, &mut model)?;
                graph_seen = true;
            }
            (8, LENGTH_DELIMITED) => {
                ensure_push(
                    "operator sets",
                    limits.operator_sets,
                    model.operator_sets.len(),
                )?;
                model
                    .operator_sets
                    .push(parse_operator_set(reader.message()?)?);
            }
            _ => reader.skip(wire)?,
        }
    }
    if !graph_seen {
        return Err(ParseError::MissingGraph);
    }
    Ok(model)
}

fn parse_executable_graph<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
    model: &mut ExecutableModel<'a>,
) -> Result<(), ParseError> {
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => {
                ensure_push("nodes", limits.nodes, model.nodes.len())?;
                model
                    .nodes
                    .push(parse_executable_node(reader.message()?, limits)?);
            }
            (2, LENGTH_DELIMITED) => model.graph_name = reader.string()?,
            (5, LENGTH_DELIMITED) => {
                ensure_push(
                    "initializers",
                    limits.initializers,
                    model.initializers.len(),
                )?;
                model
                    .initializers
                    .push(parse_tensor_data(reader.message()?, limits)?);
            }
            (11, LENGTH_DELIMITED) => {
                ensure_push(
                    "values",
                    limits.values,
                    model.inputs.len() + model.outputs.len(),
                )?;
                model.inputs.push(parse_value(reader.message()?, limits)?);
            }
            (12, LENGTH_DELIMITED) => {
                ensure_push(
                    "values",
                    limits.values,
                    model.inputs.len() + model.outputs.len(),
                )?;
                model.outputs.push(parse_value(reader.message()?, limits)?);
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(())
}

fn parse_executable_node<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
) -> Result<ExecutableNode<'a>, ParseError> {
    let mut node = ExecutableNode {
        name: "",
        operation: "",
        domain: "",
        inputs: Vec::new(),
        outputs: Vec::new(),
        attributes: Vec::new(),
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => {
                ensure_push(
                    "node names",
                    limits.node_names,
                    node.inputs.len() + node.outputs.len(),
                )?;
                node.inputs.push(reader.string()?);
            }
            (2, LENGTH_DELIMITED) => {
                ensure_push(
                    "node names",
                    limits.node_names,
                    node.inputs.len() + node.outputs.len(),
                )?;
                node.outputs.push(reader.string()?);
            }
            (3, LENGTH_DELIMITED) => node.name = reader.string()?,
            (4, LENGTH_DELIMITED) => node.operation = reader.string()?,
            (5, LENGTH_DELIMITED) => {
                ensure_push("node names", limits.node_names, node.attributes.len())?;
                node.attributes
                    .push(parse_attribute(reader.message()?, limits)?);
            }
            (7, LENGTH_DELIMITED) => node.domain = reader.string()?,
            _ => reader.skip(wire)?,
        }
    }
    Ok(node)
}

fn parse_attribute<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
) -> Result<Attribute<'a>, ParseError> {
    let mut name = "";
    let mut attr_type: Option<i32> = None;
    let mut f_val: Option<f32> = None;
    let mut i_val: Option<i64> = None;
    let mut s_val: Option<&'a [u8]> = None;
    let mut t_val: Option<TensorData<'a>> = None;
    let mut floats_val: Vec<f32> = Vec::new();
    let mut ints_val: Vec<i64> = Vec::new();
    let mut strings_val: Vec<&'a [u8]> = Vec::new();
    let mut tensors_val: Vec<TensorData<'a>> = Vec::new();

    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => name = reader.string()?,
            (2, FIXED32) => f_val = Some(f32::from_bits(reader.fixed32()?)),
            (3, VARINT) => i_val = Some(reader.varint()? as i64),
            (4, LENGTH_DELIMITED) => s_val = Some(reader.bytes()?),
            (5, LENGTH_DELIMITED) => t_val = Some(parse_tensor_data(reader.message()?, limits)?),
            (7, FIXED32) => {
                ensure_push("attribute values", limits.node_names, floats_val.len())?;
                floats_val.push(f32::from_bits(reader.fixed32()?));
            }
            (7, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_push("attribute values", limits.node_names, floats_val.len())?;
                    floats_val.push(f32::from_bits(packed.fixed32()?));
                }
            }
            (8, VARINT) => {
                ensure_push("attribute values", limits.node_names, ints_val.len())?;
                ints_val.push(reader.varint()? as i64);
            }
            (8, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_push("attribute values", limits.node_names, ints_val.len())?;
                    ints_val.push(packed.varint()? as i64);
                }
            }
            (9, LENGTH_DELIMITED) => {
                ensure_push("attribute values", limits.node_names, strings_val.len())?;
                strings_val.push(reader.bytes()?);
            }
            (10, LENGTH_DELIMITED) => {
                ensure_push("attribute values", limits.node_names, tensors_val.len())?;
                tensors_val.push(parse_tensor_data(reader.message()?, limits)?);
            }
            (20, VARINT) => attr_type = Some(reader.varint()? as i32),
            _ => reader.skip(wire)?,
        }
    }

    let value = match attr_type {
        Some(1) => AttributeValue::Float(f_val.unwrap_or(0.0)),
        Some(2) => AttributeValue::Int(i_val.unwrap_or(0)),
        Some(3) => AttributeValue::Bytes(s_val.unwrap_or(&[])),
        Some(4) => match t_val {
            Some(t) => AttributeValue::Tensor(t),
            None => AttributeValue::Unknown(4),
        },
        Some(6) => AttributeValue::Floats(floats_val),
        Some(7) => AttributeValue::Ints(ints_val),
        Some(8) => AttributeValue::ByteStrings(strings_val),
        Some(9) => AttributeValue::Tensors(tensors_val),
        Some(other) => AttributeValue::Unknown(other),
        None => {
            if let Some(v) = f_val {
                AttributeValue::Float(v)
            } else if let Some(v) = i_val {
                AttributeValue::Int(v)
            } else if let Some(v) = s_val {
                AttributeValue::Bytes(v)
            } else if let Some(t) = t_val {
                AttributeValue::Tensor(t)
            } else if !floats_val.is_empty() {
                AttributeValue::Floats(floats_val)
            } else if !ints_val.is_empty() {
                AttributeValue::Ints(ints_val)
            } else if !strings_val.is_empty() {
                AttributeValue::ByteStrings(strings_val)
            } else if !tensors_val.is_empty() {
                AttributeValue::Tensors(tensors_val)
            } else {
                AttributeValue::Unknown(0)
            }
        }
    };

    Ok(Attribute { name, value })
}

fn parse_tensor_data<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
) -> Result<TensorData<'a>, ParseError> {
    let mut tensor = TensorData {
        name: "",
        element_type: ElementType::Unknown(0),
        dimensions: Vec::new(),
        raw_data: &[],
        float_data: Vec::new(),
        int32_data: Vec::new(),
        int64_data: Vec::new(),
        double_data: Vec::new(),
        uint64_data: Vec::new(),
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, VARINT) => {
                ensure_push("dimensions", limits.dimensions, tensor.dimensions.len())?;
                tensor.dimensions.push(reader.varint()?);
            }
            (1, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_push("dimensions", limits.dimensions, tensor.dimensions.len())?;
                    tensor.dimensions.push(packed.varint()?);
                }
            }
            (2, VARINT) => tensor.element_type = ElementType::from(reader.varint()? as i32),
            (4, FIXED32) => {
                ensure_limit(
                    "field bytes",
                    limits.field_bytes,
                    (tensor.float_data.len() + 1) * 4,
                )?;
                tensor.float_data.push(f32::from_bits(reader.fixed32()?));
            }
            (4, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_limit(
                        "field bytes",
                        limits.field_bytes,
                        (tensor.float_data.len() + 1) * 4,
                    )?;
                    tensor.float_data.push(f32::from_bits(packed.fixed32()?));
                }
            }
            (5, VARINT) => {
                ensure_limit(
                    "field bytes",
                    limits.field_bytes,
                    (tensor.int32_data.len() + 1) * 4,
                )?;
                tensor.int32_data.push(reader.varint()? as i32);
            }
            (5, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_limit(
                        "field bytes",
                        limits.field_bytes,
                        (tensor.int32_data.len() + 1) * 4,
                    )?;
                    tensor.int32_data.push(packed.varint()? as i32);
                }
            }
            (7, VARINT) => {
                ensure_limit(
                    "field bytes",
                    limits.field_bytes,
                    (tensor.int64_data.len() + 1) * 8,
                )?;
                tensor.int64_data.push(reader.varint()? as i64);
            }
            (7, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_limit(
                        "field bytes",
                        limits.field_bytes,
                        (tensor.int64_data.len() + 1) * 8,
                    )?;
                    tensor.int64_data.push(packed.varint()? as i64);
                }
            }
            (8, LENGTH_DELIMITED) => tensor.name = reader.string()?,
            (9, LENGTH_DELIMITED) => tensor.raw_data = reader.bytes()?,
            (10, FIXED64) => {
                ensure_limit(
                    "field bytes",
                    limits.field_bytes,
                    (tensor.double_data.len() + 1) * 8,
                )?;
                tensor.double_data.push(f64::from_bits(reader.fixed64()?));
            }
            (10, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_limit(
                        "field bytes",
                        limits.field_bytes,
                        (tensor.double_data.len() + 1) * 8,
                    )?;
                    tensor.double_data.push(f64::from_bits(packed.fixed64()?));
                }
            }
            (11, VARINT) => {
                ensure_limit(
                    "field bytes",
                    limits.field_bytes,
                    (tensor.uint64_data.len() + 1) * 8,
                )?;
                tensor.uint64_data.push(reader.varint()?);
            }
            (11, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_limit(
                        "field bytes",
                        limits.field_bytes,
                        (tensor.uint64_data.len() + 1) * 8,
                    )?;
                    tensor.uint64_data.push(packed.varint()?);
                }
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(tensor)
}

fn parse_graph<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
    document: &mut ModelDocument<'a>,
) -> Result<(), ParseError> {
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => {
                ensure_push("nodes", limits.nodes, document.nodes.len())?;
                document.nodes.push(parse_node(reader.message()?, limits)?);
            }
            (2, LENGTH_DELIMITED) => document.graph_name = reader.string()?,
            (5, LENGTH_DELIMITED) => {
                ensure_push(
                    "initializers",
                    limits.initializers,
                    document.initializers.len(),
                )?;
                document
                    .initializers
                    .push(parse_initializer(reader.message()?, limits)?);
            }
            (11, LENGTH_DELIMITED) => {
                ensure_push(
                    "values",
                    limits.values,
                    document.inputs.len() + document.outputs.len(),
                )?;
                document
                    .inputs
                    .push(parse_value(reader.message()?, limits)?);
            }
            (12, LENGTH_DELIMITED) => {
                ensure_push(
                    "values",
                    limits.values,
                    document.inputs.len() + document.outputs.len(),
                )?;
                document
                    .outputs
                    .push(parse_value(reader.message()?, limits)?);
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(())
}

fn parse_node<'a>(mut reader: Reader<'a>, limits: ParseLimits) -> Result<Node<'a>, ParseError> {
    let mut node = Node {
        name: "",
        operation: "",
        domain: "",
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => {
                ensure_push(
                    "node names",
                    limits.node_names,
                    node.inputs.len() + node.outputs.len(),
                )?;
                node.inputs.push(reader.string()?);
            }
            (2, LENGTH_DELIMITED) => {
                ensure_push(
                    "node names",
                    limits.node_names,
                    node.inputs.len() + node.outputs.len(),
                )?;
                node.outputs.push(reader.string()?);
            }
            (3, LENGTH_DELIMITED) => node.name = reader.string()?,
            (4, LENGTH_DELIMITED) => node.operation = reader.string()?,
            (7, LENGTH_DELIMITED) => node.domain = reader.string()?,
            _ => reader.skip(wire)?,
        }
    }
    Ok(node)
}

fn parse_initializer<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
) -> Result<Initializer<'a>, ParseError> {
    let mut initializer = Initializer {
        name: "",
        element_type: ElementType::Unknown(0),
        dimensions: Vec::new(),
        raw_data: &[],
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, VARINT) => {
                ensure_push(
                    "dimensions",
                    limits.dimensions,
                    initializer.dimensions.len(),
                )?;
                initializer.dimensions.push(reader.varint()?);
            }
            (1, LENGTH_DELIMITED) => {
                let mut packed = reader.message()?;
                while !packed.is_empty() {
                    ensure_push(
                        "dimensions",
                        limits.dimensions,
                        initializer.dimensions.len(),
                    )?;
                    initializer.dimensions.push(packed.varint()?);
                }
            }
            (2, VARINT) => initializer.element_type = ElementType::from(reader.varint()? as i32),
            (8, LENGTH_DELIMITED) => initializer.name = reader.string()?,
            (9, LENGTH_DELIMITED) => initializer.raw_data = reader.bytes()?,
            _ => reader.skip(wire)?,
        }
    }
    Ok(initializer)
}

fn parse_value<'a>(
    mut reader: Reader<'a>,
    limits: ParseLimits,
) -> Result<ValueInfo<'a>, ParseError> {
    let mut value = ValueInfo {
        name: "",
        tensor: None,
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => value.name = reader.string()?,
            (2, LENGTH_DELIMITED) => value.tensor = parse_type(reader.message()?, limits)?,
            _ => reader.skip(wire)?,
        }
    }
    Ok(value)
}

fn parse_type(
    mut reader: Reader<'_>,
    limits: ParseLimits,
) -> Result<Option<TensorInfo>, ParseError> {
    while let Some((field, wire)) = reader.next()? {
        if (field, wire) == (1, LENGTH_DELIMITED) {
            return Ok(Some(parse_tensor_type(reader.message()?, limits)?));
        }
        reader.skip(wire)?;
    }
    Ok(None)
}

fn parse_tensor_type(
    mut reader: Reader<'_>,
    limits: ParseLimits,
) -> Result<TensorInfo, ParseError> {
    let mut tensor = TensorInfo {
        element_type: ElementType::Unknown(0),
        dimensions: Vec::new(),
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, VARINT) => tensor.element_type = ElementType::from(reader.varint()? as i32),
            (2, LENGTH_DELIMITED) => {
                tensor.dimensions = parse_shape(reader.message()?, limits)?;
            }
            _ => reader.skip(wire)?,
        }
    }
    Ok(tensor)
}

fn parse_shape(
    mut reader: Reader<'_>,
    limits: ParseLimits,
) -> Result<Vec<Option<u64>>, ParseError> {
    let mut dimensions = Vec::new();
    while let Some((field, wire)) = reader.next()? {
        if (field, wire) == (1, LENGTH_DELIMITED) {
            ensure_push("dimensions", limits.dimensions, dimensions.len())?;
            dimensions.push(parse_dimension(reader.message()?)?);
        } else {
            reader.skip(wire)?;
        }
    }
    Ok(dimensions)
}

fn parse_dimension(mut reader: Reader<'_>) -> Result<Option<u64>, ParseError> {
    let mut value = None;
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, VARINT) => value = Some(reader.varint()?),
            _ => reader.skip(wire)?,
        }
    }
    Ok(value)
}

fn parse_operator_set(mut reader: Reader<'_>) -> Result<OperatorSet<'_>, ParseError> {
    let mut operator_set = OperatorSet {
        domain: "",
        version: 0,
    };
    while let Some((field, wire)) = reader.next()? {
        match (field, wire) {
            (1, LENGTH_DELIMITED) => operator_set.domain = reader.string()?,
            (2, VARINT) => operator_set.version = reader.varint()? as i64,
            _ => reader.skip(wire)?,
        }
    }
    Ok(operator_set)
}

fn ensure_push(resource: &'static str, limit: usize, current: usize) -> Result<(), ParseError> {
    ensure_limit(resource, limit, current.saturating_add(1))
}

fn ensure_limit(resource: &'static str, limit: usize, actual: usize) -> Result<(), ParseError> {
    if actual > limit {
        Err(ParseError::LimitExceeded {
            resource,
            limit,
            actual,
        })
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn varint(mut value: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            bytes.push(byte);
            if value == 0 {
                return bytes;
            }
        }
    }

    fn key(field: u32, wire: u8) -> Vec<u8> {
        varint(u64::from(field) << 3 | u64::from(wire))
    }

    fn integer(field: u32, value: u64) -> Vec<u8> {
        let mut encoded = key(field, VARINT);
        encoded.extend(varint(value));
        encoded
    }

    fn bytes(field: u32, value: &[u8]) -> Vec<u8> {
        let mut encoded = key(field, LENGTH_DELIMITED);
        encoded.extend(varint(value.len() as u64));
        encoded.extend_from_slice(value);
        encoded
    }

    fn value_info(name: &str, dimensions: &[u64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &dimension in dimensions {
            shape.extend(bytes(1, &integer(1, dimension)));
        }
        let mut tensor = integer(1, 1);
        tensor.extend(bytes(2, &shape));
        let ty = bytes(1, &tensor);
        let mut value = bytes(1, name.as_bytes());
        value.extend(bytes(2, &ty));
        value
    }

    fn document() -> Vec<u8> {
        let mut node = bytes(1, b"x");
        node.extend(bytes(1, b"w"));
        node.extend(bytes(2, b"y"));
        node.extend(bytes(3, b"add"));
        node.extend(bytes(4, b"Add"));

        let raw = [0_u8, 0, 128, 63];
        let mut initializer = integer(1, 1);
        initializer.extend(integer(2, 1));
        initializer.extend(bytes(8, b"w"));
        initializer.extend(bytes(9, &raw));

        let mut graph = bytes(1, &node);
        graph.extend(bytes(2, b"registration"));
        graph.extend(bytes(5, &initializer));
        graph.extend(bytes(11, &value_info("x", &[1])));
        graph.extend(bytes(12, &value_info("y", &[1])));

        let mut operator_set = bytes(1, b"");
        operator_set.extend(integer(2, 17));

        let mut model = integer(1, 9);
        model.extend(bytes(2, b"consus-test"));
        model.extend(bytes(7, &graph));
        model.extend(bytes(8, &operator_set));
        model
    }

    #[test]
    fn parses_graph_metadata_and_borrows_payload() {
        let bytes = document();
        let parsed = parse_model(&bytes, ParseLimits::default()).expect("fixture is valid");

        assert_eq!(parsed.ir_version, 9);
        assert_eq!(parsed.producer_name, "consus-test");
        assert_eq!(parsed.graph_name, "registration");
        assert_eq!(parsed.nodes.len(), 1);
        assert_eq!(parsed.nodes[0].operation, "Add");
        assert_eq!(parsed.nodes[0].inputs, vec!["x", "w"]);
        assert_eq!(
            parsed.inputs[0].tensor.as_ref().unwrap().dimensions,
            vec![Some(1)]
        );
        assert_eq!(parsed.initializers[0].raw_data, &[0, 0, 128, 63]);
        let source = bytes.as_ptr_range();
        let payload = parsed.initializers[0].raw_data.as_ptr();
        assert!(payload >= source.start && payload < source.end);
        assert_eq!(parsed.operator_sets[0].version, 17);
    }

    #[test]
    fn rejects_document_and_node_bounds() {
        let bytes = document();
        let limits = ParseLimits {
            document_bytes: bytes.len() - 1,
            ..ParseLimits::default()
        };
        assert!(matches!(
            parse_model(&bytes, limits),
            Err(ParseError::LimitExceeded {
                resource: "document bytes",
                ..
            })
        ));

        let limits = ParseLimits {
            nodes: 0,
            ..ParseLimits::default()
        };
        assert!(matches!(
            parse_model(&bytes, limits),
            Err(ParseError::LimitExceeded {
                resource: "nodes",
                ..
            })
        ));
    }

    #[test]
    fn rejects_truncated_and_missing_graph_documents() {
        let mut bytes = document();
        bytes.pop();
        assert!(matches!(
            parse_model(&bytes, ParseLimits::default()),
            Err(ParseError::Truncated { .. })
        ));
        assert_eq!(
            parse_model(&integer(1, 9), ParseLimits::default()),
            Err(ParseError::MissingGraph)
        );
    }

    fn fixed32_field(field: u32, value: u32) -> Vec<u8> {
        let mut encoded = key(field, FIXED32);
        encoded.extend_from_slice(&value.to_le_bytes());
        encoded
    }

    fn fixed64_field(field: u32, value: u64) -> Vec<u8> {
        let mut encoded = key(field, FIXED64);
        encoded.extend_from_slice(&value.to_le_bytes());
        encoded
    }

    #[test]
    fn parses_executable_model_attributes_and_typed_tensors() {
        // Build Conv node with group=2, pads=[1,1,1,1] (packed), mode="constant",
        // alpha=0.25f32, ceil_mode=0 (default-omitted field 3, type=2), and Constant tensor.
        let mut attr_group = bytes(1, b"group");
        attr_group.extend(integer(3, 2));
        attr_group.extend(integer(20, 2));

        let mut packed_pads = Vec::new();
        for p in [1_u64, 1, 1, 1] {
            packed_pads.extend(varint(p));
        }
        let mut attr_pads = bytes(1, b"pads");
        attr_pads.extend(bytes(8, &packed_pads));
        attr_pads.extend(integer(20, 7));

        let mut attr_mode = bytes(1, b"mode");
        attr_mode.extend(bytes(4, b"constant"));
        attr_mode.extend(integer(20, 3));

        let mut attr_alpha = bytes(1, b"alpha");
        attr_alpha.extend(fixed32_field(2, 0.25_f32.to_bits()));
        attr_alpha.extend(integer(20, 1));

        let mut attr_ceil = bytes(1, b"ceil_mode");
        attr_ceil.extend(integer(20, 2)); // i omitted -> 0

        let mut const_tensor = integer(1, 2);
        const_tensor.extend(integer(2, 7)); // INT64
        const_tensor.extend(integer(7, (-1_i64) as u64));
        const_tensor.extend(integer(7, 4));
        let mut attr_val = bytes(1, b"value");
        attr_val.extend(bytes(5, &const_tensor));
        attr_val.extend(integer(20, 4));

        let mut node = bytes(1, b"x");
        node.extend(bytes(2, b"y"));
        node.extend(bytes(3, b"conv0"));
        node.extend(bytes(4, b"Conv"));
        for a in [
            &attr_group,
            &attr_pads,
            &attr_mode,
            &attr_alpha,
            &attr_ceil,
            &attr_val,
        ] {
            node.extend(bytes(5, a));
        }

        // Initializer with inline float_data and double_data
        let mut init_f = integer(1, 2);
        init_f.extend(integer(2, 1)); // FLOAT
        init_f.extend(bytes(8, b"w_inline"));
        init_f.extend(fixed32_field(4, 1.5_f32.to_bits()));
        init_f.extend(fixed32_field(4, (-2.5_f32).to_bits()));

        let mut init_d = integer(1, 1);
        init_d.extend(integer(2, 11)); // DOUBLE
        init_d.extend(bytes(8, b"d_inline"));
        init_d.extend(fixed64_field(10, 3.25_f64.to_bits()));

        let mut graph = bytes(1, &node);
        graph.extend(bytes(2, b"exec_test"));
        graph.extend(bytes(5, &init_f));
        graph.extend(bytes(5, &init_d));
        graph.extend(bytes(11, &value_info("x", &[1, 3, 8, 8])));
        graph.extend(bytes(12, &value_info("y", &[1, 3, 8, 8])));

        let mut model = integer(1, 8);
        model.extend(bytes(7, &graph));

        let parsed = parse_executable_model(&model, ParseLimits::default())
            .expect("executable model parses");
        assert_eq!(parsed.nodes.len(), 1);
        let n = &parsed.nodes[0];
        assert_eq!(n.operation, "Conv");
        assert_eq!(n.attr_int("group"), Some(2));
        assert_eq!(n.attr_ints("pads"), Some(&[1, 1, 1, 1][..]));
        assert_eq!(n.attr_str("mode"), Some("constant"));
        assert_eq!(n.attr_float("alpha"), Some(0.25));
        assert_eq!(n.attr_int("ceil_mode"), Some(0));
        let t = n.attr_tensor("value").expect("tensor attribute");
        assert_eq!(t.to_i64_vec(), Some(vec![-1, 4]));

        assert_eq!(parsed.initializers[0].to_f32_vec(), Some(vec![1.5, -2.5]));
        assert_eq!(parsed.initializers[1].to_f64_vec(), Some(vec![3.25]));
    }
}
