//! Data layout message encoders: contiguous, compact, chunked v3, and the v4 chunked indices.

#[cfg(feature = "alloc")]
use super::{
    DatasetCreationProps, WrittenIndex,
    chunk_index::{TREE_MERGE_PERCENT, TREE_NODE_BYTES, TREE_SPLIT_PERCENT},
    write_offset,
};
#[cfg(feature = "alloc")]
use crate::address::ParseContext;
#[cfg(feature = "alloc")]
use crate::property_list::DatasetLayout;
#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};
#[cfg(feature = "alloc")]
use byteorder::{ByteOrder, LittleEndian};
#[cfg(feature = "alloc")]
use consus_core::{Error, Result, Shape};

// ---------------------------------------------------------------------------
// Layout encoding
// ---------------------------------------------------------------------------

/// Encode a data layout message (version 3).
///
/// ## Contiguous (class 1)
///
/// | 0 | 1 | Version (3) |
/// | 1 | 1 | Class (1) |
/// | 2 | S | Data address |
/// | 2+S | L | Data size |
///
/// ## Chunked (class 2)
///
/// | 0 | 1 | Version (3) |
/// | 1 | 1 | Class (2) |
/// | 2 | 1 | Dimensionality (rank + 1) |
/// | 3 | S | B-tree v1 address |
/// | 3+S | 4×(rank+1) | Chunk dimension sizes |
///
/// The data size of a contiguous layout depends on the shape and datatype, which
/// this function does not have, so it is 0. The builders write the size.
///
/// # Errors
///
/// [`Error::UnsupportedFeature`] for a compact layout, which has the data in it,
/// a virtual layout, or filters on contiguous data. The builders write compact datasets.
#[cfg(feature = "alloc")]
pub fn encode_layout(
    data_address: u64,
    props: &DatasetCreationProps,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    encode_layout_with_chunk_index(data_address, props, ctx, None, None)
}

/// Encode the data layout message of a contiguous dataset of `size` bytes.
#[cfg(feature = "alloc")]
pub(crate) fn encode_contiguous(data_address: u64, size: u64, ctx: &ParseContext) -> Vec<u8> {
    let offset_size = ctx.offset_bytes();
    let mut buf = vec![0u8; 2 + offset_size + ctx.length_bytes()];
    buf[0] = 3; // version 3
    buf[1] = 1; // contiguous
    write_offset(&mut buf[2..], offset_size, data_address);
    write_offset(&mut buf[2 + offset_size..], ctx.length_bytes(), size);
    buf
}

/// Encode the data layout message of a compact dataset, which has the data.
///
/// | 0 | 1 | Version (3) |
/// | 1 | 1 | Class (0) |
/// | 2 | 2 | Data size |
/// | 4 | N | Data |
#[cfg(feature = "alloc")]
pub(crate) fn encode_compact(data: &[u8]) -> Result<Vec<u8>> {
    /// The size of a header message has 16 bits, and the fields before the data
    /// take four bytes.
    const MOST: usize = u16::MAX as usize - 4;
    let size = u16::try_from(data.len())
        .ok()
        .filter(|_| data.len() <= MOST)
        .ok_or_else(|| Error::CapacityExceeded {
            message: alloc::format!(
                "compact dataset has {} bytes, and at most {MOST} fit in its object header",
                data.len()
            ),
        })?;
    let mut message = Vec::with_capacity(4 + data.len());
    message.extend_from_slice(&[3, 0]);
    message.extend_from_slice(&size.to_le_bytes());
    message.extend_from_slice(data);
    Ok(message)
}

/// The error for a virtual layout. Its message names the datasets that have the
/// data, which [`DatasetCreationProps`] does not.
#[cfg(feature = "alloc")]
pub(crate) fn virtual_layout() -> Error {
    Error::UnsupportedFeature {
        feature: String::from("write of a dataset with a virtual layout"),
    }
}

/// Encode a data layout message for a dataset with fixed dimensions.
///
/// A version 4 chunked layout names a fixed array at `chunk_index_address`.
#[cfg(feature = "alloc")]
pub fn encode_layout_with_chunk_index(
    data_address: u64,
    props: &DatasetCreationProps,
    ctx: &ParseContext,
    chunk_index_address: Option<u64>,
    chunk_element_size: Option<u32>,
) -> Result<Vec<u8>> {
    props.validate_filter_layout()?;
    encode_with_index(
        data_address,
        props,
        ctx,
        chunk_index_address,
        chunk_element_size,
        WrittenIndex::FixedArray,
    )
}

/// Encode the data layout message of a chunked dataset of this shape, with the
/// index that [`WrittenIndex::of`] selects at `index_address`.
#[cfg(feature = "alloc")]
pub(crate) fn encode_dataset_layout(
    index_address: u64,
    props: &DatasetCreationProps,
    ctx: &ParseContext,
    shape: &Shape,
    element_size: usize,
) -> Result<Vec<u8>> {
    encode_with_index(
        index_address,
        props,
        ctx,
        Some(index_address),
        Some(u32::try_from(element_size).map_err(|_| Error::Overflow)?),
        WrittenIndex::of(props, shape),
    )
}

#[cfg(feature = "alloc")]
fn encode_with_index(
    data_address: u64,
    props: &DatasetCreationProps,
    ctx: &ParseContext,
    chunk_index_address: Option<u64>,
    chunk_element_size: Option<u32>,
    index: WrittenIndex,
) -> Result<Vec<u8>> {
    let s = ctx.offset_bytes();

    match props.layout {
        DatasetLayout::Contiguous => Ok(encode_contiguous(data_address, 0, ctx)),
        DatasetLayout::Compact => Err(Error::UnsupportedFeature {
            feature: String::from("layout message of a compact dataset without its data"),
        }),
        DatasetLayout::Chunked => {
            let chunk_dims = props
                .chunk_dims
                .as_ref()
                .ok_or_else(|| Error::InvalidFormat {
                    message: String::from(
                        "chunked layout requires chunk_dims in DatasetCreationProps",
                    ),
                })?;
            if props.layout_version == Some(4) {
                let index_address = chunk_index_address.ok_or_else(|| Error::InvalidFormat {
                    message: String::from(
                        "v4 chunked layout requires a materialized chunk index address",
                    ),
                })?;
                let element_size = chunk_element_size.ok_or_else(|| Error::InvalidFormat {
                    message: String::from("v4 chunked layout requires a resolved element size"),
                })?;
                return encode_layout_v4_chunked(
                    chunk_dims,
                    element_size,
                    index_address,
                    index == WrittenIndex::BTreeV2,
                    ctx,
                );
            }
            let element_size = chunk_element_size.ok_or_else(|| Error::InvalidFormat {
                message: String::from(
                    "chunked layout requires a resolved element size in the terminal dimension",
                ),
            })?;
            let btree_address = chunk_index_address.ok_or_else(|| Error::InvalidFormat {
                message: String::from("chunked layout requires a materialized chunk index address"),
            })?;
            // Dimensionality = rank + 1 (extra element for type size)
            let ndims = chunk_dims.len() + 1;
            let total = 3 + s + 4 * ndims;
            let mut buf = vec![0u8; total];
            buf[0] = 3; // version 3
            buf[1] = 2; // chunked
            buf[2] = ndims as u8; // dimensionality
            write_offset(&mut buf[3..], s, btree_address);
            let mut pos = 3 + s;
            for &d in chunk_dims {
                LittleEndian::write_u32(&mut buf[pos..], d as u32);
                pos += 4;
            }
            LittleEndian::write_u32(&mut buf[pos..], element_size);
            Ok(buf)
        }
        DatasetLayout::Virtual => Err(virtual_layout()),
    }
}

/// Encode a v4 chunked layout message.
///
/// ## V4 Layout Message Format (HDF5 spec §IV.A.2.i)
///
/// | Field | Size | Value |
/// |-------|------|-------|
/// | Version | 1 | 4 |
/// | Layout class | 1 | 2 (chunked) |
/// | Flags | 1 | 0 |
/// | Dimensionality | 1 | rank + 1 (extra element-size dimension) |
/// | Encoded dim size | 1 | min bytes to hold max dim value (1–4) |
/// | Chunk dimensions | (rank+1) × enc_size | spatial dims ++ element_size |
/// | Chunk index type | 1 | 3 (fixed array) or 5 (B-tree v2) |
/// | Creation parameters | 1 or 6 | page bits, or node size, split and merge percent |
/// | Index address | offset_size | address of the index header |
#[cfg(feature = "alloc")]
fn encode_layout_v4_chunked(
    chunk_dims: &[usize],
    element_size: u32,
    index_address: u64,
    is_tree: bool,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    let s = ctx.offset_bytes();
    // ndims = rank + 1: spatial dimensions plus the trailing element-size dimension.
    let ndims = chunk_dims.len() + 1;
    // Encoded dim size: minimum bytes to represent the largest dimension value.
    let max_val = chunk_dims
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .max(element_size as usize);
    let enc_size: usize = if max_val < 256 {
        1
    } else if max_val < 65_536 {
        2
    } else if max_val < 16_777_216 {
        3
    } else {
        4
    };
    // One creation parameter byte for a fixed array, six for a B-tree.
    let parameters = if is_tree { 6 } else { 1 };
    let total = 6 + ndims * enc_size + parameters + s;
    let mut buf = vec![0u8; total];

    buf[0] = 4; // version 4
    buf[1] = 2; // layout class = chunked
    buf[2] = 0; // flags = 0
    buf[3] = ndims as u8;
    buf[4] = enc_size as u8;

    let mut pos = 5;
    // Spatial chunk dimensions.
    for &d in chunk_dims {
        let bytes = (d as u64).to_le_bytes();
        buf[pos..pos + enc_size].copy_from_slice(&bytes[..enc_size]);
        pos += enc_size;
    }
    // Trailing dimension = element size in bytes.
    let bytes = (element_size as u64).to_le_bytes();
    buf[pos..pos + enc_size].copy_from_slice(&bytes[..enc_size]);
    pos += enc_size;

    let (index, address) = buf[pos..].split_at_mut(1 + parameters);
    if is_tree {
        // Index type 5 (H5D_CHUNK_IDX_BT2). The node size is that of an index
        // that a library creates for this dataset. The header of an existing
        // index has its own.
        index[0] = 5;
        LittleEndian::write_u32(&mut index[1..5], TREE_NODE_BYTES as u32);
        index[5] = TREE_SPLIT_PERCENT;
        index[6] = TREE_MERGE_PERCENT;
    } else {
        // Index type 3 (H5D_CHUNK_IDX_FARRAY).
        index[0] = 3;
        index[1] = crate::file::chunk_index::PAGE_BITS;
    }
    write_offset(address, s, index_address);

    Ok(buf)
}
