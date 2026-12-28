//! Dataset object-header assembly and contiguous data emission.

#[cfg(feature = "alloc")]
use super::{
    DatasetCreationProps, WriteState, check_message_sizes, dataset_filter_ids, encode_attribute_in,
    encode_compact, encode_contiguous, encode_dataset_layout, encode_dataspace_in, encode_datatype,
    encode_filter_pipeline, encode_layout, encode_messages, virtual_layout, write_chunked_data,
    write_encoded_header, write_object_header_v2,
};
#[cfg(feature = "alloc")]
use crate::address::ParseContext;
#[cfg(feature = "alloc")]
use crate::constants::UNDEFINED_ADDRESS;
#[cfg(feature = "alloc")]
use crate::object_header::message_types;
#[cfg(feature = "alloc")]
use crate::property_list::{AllocationTime, DatasetLayout, FillTime};
#[cfg(feature = "alloc")]
use alloc::{format, string::String, vec, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, Result, Shape};
#[cfg(feature = "alloc")]
use consus_io::{MemCursor, WriteAt};

// ---------------------------------------------------------------------------
// Dataset header
// ---------------------------------------------------------------------------

/// Write a v2 object header for a dataset.
///
/// Emits these header messages and the filter pipeline for filtered chunks:
/// 1. Datatype (0x0003)
/// 2. Dataspace (0x0001)
/// 3. Data Layout (0x0008)
///
/// Returns the file address of the written object header.
#[cfg(feature = "alloc")]
pub fn write_dataset_header<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    datatype: &Datatype,
    shape: &Shape,
    data_address: u64,
    props: &DatasetCreationProps,
) -> Result<u64> {
    props.validate_filter_layout()?;
    let dt_bytes = encode_datatype(datatype)?;
    let ds_bytes = encode_dataspace_in(shape, &state.ctx)?;
    let filter_ids = dataset_filter_ids(props);
    let layout_bytes = match props.layout {
        DatasetLayout::Chunked => {
            let element_size =
                datatype
                    .element_size()
                    .ok_or_else(|| Error::UnsupportedFeature {
                        feature: String::from("chunked write requires fixed-size element datatype"),
                    })?;
            encode_dataset_layout(data_address, props, &state.ctx, shape, element_size)?
        }
        DatasetLayout::Contiguous => {
            let size = shape
                .current_dims()
                .iter()
                .try_fold(datatype.element_size().unwrap_or(0), |size, &extent| {
                    size.checked_mul(extent)
                })
                .ok_or(Error::Overflow)?;
            encode_contiguous(data_address, size as u64, &state.ctx)
        }
        _ => encode_layout(data_address, props, &state.ctx)?,
    };

    let filter_bytes = if filter_ids.is_empty() {
        None
    } else {
        let element_size = datatype.element_size().unwrap_or(1);
        Some(encode_filter_pipeline(
            &filter_ids,
            &props.compression,
            element_size,
        )?)
    };

    let mut messages: Vec<(u16, Vec<u8>)> = vec![
        (message_types::DATATYPE, dt_bytes),
        (message_types::DATASPACE, ds_bytes),
        (message_types::DATA_LAYOUT, layout_bytes),
    ];

    if let Some(filter_bytes) = filter_bytes {
        messages.push((message_types::FILTER_PIPELINE, filter_bytes));
    }

    let msg_refs: Vec<(u16, &[u8])> = messages.iter().map(|(t, d)| (*t, d.as_slice())).collect();
    write_object_header_v2(sink, state, &msg_refs)
}

// ---------------------------------------------------------------------------
// Dataset with its data
// ---------------------------------------------------------------------------

/// Write the data of a dataset, and then its object header with `attributes`.
///
/// Each attribute is `(name, datatype, shape, raw_data)`. Returns the address of
/// the object header.
#[cfg(feature = "alloc")]
pub(crate) fn write_dataset<W: WriteAt>(
    sink: &mut super::builder::BuilderSink<W>,
    state: &mut WriteState,
    datatype: &Datatype,
    shape: &Shape,
    raw_data: &[u8],
    props: &DatasetCreationProps,
    attributes: &[(&str, &Datatype, &Shape, &[u8])],
) -> Result<u64> {
    let (messages, layout) =
        write_dataset_data(sink, state, datatype, shape, raw_data, props, attributes)?;
    finish_dataset(sink, state, messages, layout)
}

/// Write the data of a dataset. Returns the messages of its object header and the
/// layout message, which [`finish_dataset`] takes.
#[cfg(feature = "alloc")]
pub(super) fn write_dataset_data<W: WriteAt>(
    sink: &mut super::builder::BuilderSink<W>,
    state: &mut WriteState,
    datatype: &Datatype,
    shape: &Shape,
    raw_data: &[u8],
    props: &DatasetCreationProps,
    attributes: &[(&str, &Datatype, &Shape, &[u8])],
) -> Result<(Messages, Vec<u8>)> {
    let (messages, filter_ids) = prepare_dataset(state, datatype, shape, props, attributes)?;
    let ctx = state.ctx;
    let element_size = datatype.element_size();
    if let Some(element_size) = element_size {
        check_data_length(shape, element_size, raw_data)?;
    }

    let layout_bytes = match props.layout {
        DatasetLayout::Contiguous => {
            let data_addr = (sink.append)(&mut sink.inner, state, raw_data, &messages)?;
            encode_contiguous(data_addr, raw_data.len() as u64, &ctx)
        }
        DatasetLayout::Compact => encode_compact(raw_data)?,
        DatasetLayout::Chunked => {
            let element_size = element_size.ok_or_else(|| Error::UnsupportedFeature {
                feature: String::from("chunked write requires fixed-size element datatype"),
            })?;
            let index_addr = write_chunked_data(
                sink,
                state,
                element_size,
                shape,
                raw_data,
                props,
                &filter_ids,
            )?;
            encode_dataset_layout(index_addr, props, &ctx, shape, element_size)?
        }
        DatasetLayout::Virtual => return Err(virtual_layout()),
    };
    Ok((messages, layout_bytes))
}

#[cfg(feature = "alloc")]
pub(super) type Messages = Vec<(u16, Vec<u8>)>;

#[cfg(feature = "alloc")]
pub(super) fn prepare_dataset(
    state: &WriteState,
    datatype: &Datatype,
    shape: &Shape,
    props: &DatasetCreationProps,
    attributes: &[(&str, &Datatype, &Shape, &[u8])],
) -> Result<(Messages, Vec<u16>)> {
    props.validate_filter_layout()?;
    let ctx = state.ctx;
    let element_size = datatype.element_size();
    let mut messages: Vec<(u16, Vec<u8>)> = vec![
        (message_types::DATATYPE, encode_datatype(datatype)?),
        (message_types::DATASPACE, encode_dataspace_in(shape, &ctx)?),
    ];
    let filter_ids = dataset_filter_ids(props);
    if !filter_ids.is_empty() {
        messages.push((
            message_types::FILTER_PIPELINE,
            encode_filter_pipeline(&filter_ids, &props.compression, element_size.unwrap_or(1))?,
        ));
    }
    if props.fill_value.is_some() {
        messages.push((
            message_types::FILL_VALUE,
            encode_fill_value(props, element_size)?,
        ));
    }
    for (name, datatype, shape, raw_data) in attributes {
        messages.push((
            message_types::ATTRIBUTE,
            encode_attribute_in(name, datatype, shape, raw_data, &ctx)?,
        ));
    }

    // Nothing is written for a dataset that no object header can describe.
    check_message_sizes(messages.iter().map(|(kind, data)| (*kind, data.as_slice())))?;
    Ok((messages, filter_ids))
}

/// Encode a fill value message of version 3, with the default value if `props` has none.
///
/// libhdf5 reads a dataset without storage only if its header has the message.
#[cfg(feature = "alloc")]
pub(super) fn encode_fill_value(
    props: &DatasetCreationProps,
    element_size: Option<usize>,
) -> Result<Vec<u8>> {
    /// Bit 5 of the flags.
    const HAS_VALUE: u8 = 1 << 5;

    let allocation = match props.alloc_time {
        AllocationTime::Early => 1,
        AllocationTime::Late => 2,
        AllocationTime::Incremental => 3,
    };
    let write = match props.fill_time {
        FillTime::Always => 0,
        FillTime::Never => 1,
        FillTime::IfSet => 2,
    };
    let mut message = vec![3, allocation | write << 2];
    if let Some(value) = &props.fill_value {
        if element_size != Some(value.len()) {
            return Err(Error::ShapeError {
                message: String::from("chunk fill must contain one complete element"),
            });
        }
        let size = u32::try_from(value.len()).map_err(|_| Error::Overflow)?;
        message[1] |= HAS_VALUE;
        message.extend(size.to_le_bytes());
        message.extend(value);
    }
    Ok(message)
}

#[cfg(feature = "alloc")]
pub(super) fn finish_dataset(
    sink: &mut impl WriteAt,
    state: &mut WriteState,
    messages: Messages,
    layout_bytes: Vec<u8>,
) -> Result<u64> {
    let messages = encode_dataset(messages, layout_bytes, &state.ctx)?;
    write_encoded_header(sink, state, &messages)
}

/// The messages of an object header of a dataset, encoded with its layout.
#[cfg(feature = "alloc")]
pub(super) fn encode_dataset(
    mut messages: Messages,
    layout_bytes: Vec<u8>,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    messages.insert(2, (message_types::DATA_LAYOUT, layout_bytes));
    let messages = messages.iter().map(|(kind, data)| (*kind, data.as_slice()));
    encode_messages(messages, ctx)
}

/// Check that `raw_data` has the elements of `shape`. libhdf5 does not open a
/// dataset with less data.
#[cfg(feature = "alloc")]
pub(crate) fn check_data_length(shape: &Shape, element_size: usize, raw_data: &[u8]) -> Result<()> {
    let expected = payload_len(shape, element_size)?;
    if raw_data.len() != expected {
        return Err(Error::ShapeError {
            message: format!(
                "dataset payload byte length mismatch: expected {expected}, found {}",
                raw_data.len()
            ),
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Contiguous data write
// ---------------------------------------------------------------------------

/// Append to the builder's in-memory file. Only the superblock reservation
/// and alignment gap need zeroes. A positioned write would first zero all
/// the bytes we are about to copy, then often double capacity for the header.
#[cfg(feature = "alloc")]
pub(super) fn append_contiguous(
    sink: &mut MemCursor,
    state: &mut WriteState,
    data: &[u8],
    messages: &[(u16, Vec<u8>)],
) -> Result<u64> {
    if data.is_empty() {
        return Ok(UNDEFINED_ADDRESS);
    }
    // Reserve the encoded messages, plus room for the layout, alignment,
    // object framing and a typical root link. This is a capacity hint only.
    let tail = messages
        .iter()
        .try_fold(192usize, |size, (_, bytes)| {
            size.checked_add(4 + bytes.len())
        })
        .ok_or(Error::Overflow)?;
    let eof = usize::try_from(state.eof).map_err(|_| Error::Overflow)?;
    let additional = eof
        .checked_sub(sink.byte_len())
        .and_then(|gap| gap.checked_add(7))
        .and_then(|n| n.checked_add(data.len()))
        .and_then(|n| n.checked_add(tail))
        .ok_or(Error::Overflow)?;
    let mut bytes = core::mem::take(sink).into_bytes();
    if bytes.try_reserve(additional).is_err() {
        *sink = MemCursor::from_bytes(bytes);
        return Err(Error::CapacityExceeded {
            message: "cannot reserve contiguous dataset storage".into(),
        });
    }
    let addr = state.allocate_aligned(data.len() as u64);
    bytes.resize(addr as usize, 0);
    bytes.extend_from_slice(data);
    *sink = MemCursor::from_bytes(bytes);
    Ok(addr)
}

/// Write raw contiguous data to the file.
///
/// Allocates space at the current EOF and writes `data` verbatim.
/// Returns the file address where the data was written. Without data it is
/// [`UNDEFINED_ADDRESS`]: libhdf5 opens a dataset without elements only if it has
/// no storage.
#[cfg(feature = "alloc")]
pub fn write_contiguous_data<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    data: &[u8],
) -> Result<u64> {
    if data.is_empty() {
        return Ok(UNDEFINED_ADDRESS);
    }
    let addr = state.allocate_aligned(data.len() as u64);
    sink.write_at(addr, data)?;
    Ok(addr)
}

#[cfg(feature = "alloc")]
pub(super) fn payload_len(shape: &Shape, element_size: usize) -> Result<usize> {
    if shape.is_null() {
        return Ok(0);
    }
    shape
        .current_dims()
        .iter()
        .try_fold(element_size, |bytes, &extent| bytes.checked_mul(extent))
        .ok_or(Error::Overflow)
}
