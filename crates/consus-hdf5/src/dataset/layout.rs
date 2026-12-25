//! HDF5 data layout message parser (header message type 0x0008).
//!
//! ## Specification (HDF5 File Format Specification, Section IV.A.2.i)
//!
//! The data layout message describes how raw data for a dataset is
//! organized within the file. It specifies the storage strategy
//! (compact, contiguous, or chunked) and the associated addresses
//! and dimensions.
//!
//! ### Version 3 Layout (current standard)
//!
//! | Offset | Size | Field |
//! |--------|------|-------|
//! | 0      | 1    | Version (3) |
//! | 1      | 1    | Layout class (0=compact, 1=contiguous, 2=chunked) |
//! | 2      | var  | Class-specific data |
//!
//! #### Compact Layout (class 0)
//!
//! | Offset | Size      | Field |
//! |--------|-----------|-------|
//! | 2      | 2         | Data size (u16) |
//! | 4      | data_size | Raw data bytes |
//!
//! #### Contiguous Layout (class 1)
//!
//! | Offset | Size | Field |
//! |--------|------|-------|
//! | 2      | S    | Data address (offset_size bytes) |
//! | 2+S    | L    | Data size (length_size bytes) |
//!
//! #### Chunked Layout (class 2, version 3)
//!
//! | Offset | Size           | Field |
//! |--------|----------------|-------|
//! | 2      | 1              | Dimensionality (rank + 1) |
//! | 3      | S              | B-tree v1 address |
//! | 3+S    | 4 × dimensionality | Chunk dimension sizes (u32 each) |
//!
//! The extra dimension in chunked layout stores the dataset element
//! size as the innermost (fastest-varying) chunk dimension.
//!
//! ### Version 4 and 5 Layout
//!
//! | Offset | Size           | Field |
//! |--------|----------------|-------|
//! | 0      | 1              | Version (4 or 5) |
//! | 1      | 1              | Layout class |
//! | 2      | var            | Class-specific data |
//!
//! Compact and contiguous storage are encoded as in version 3.
//!
//! #### Chunked Layout (class 2, versions 4 and 5)
//!
//! | Offset | Size | Field |
//! |--------|------|-------|
//! | 2      | 1    | Flags: bit 0, partial edge chunks are not filtered; bit 1, a single chunk is filtered |
//! | 3      | 1    | Dimensionality (rank + 1) |
//! | 4      | 1    | Encoded size W of a chunk dimension (1 to 8 bytes) |
//! | 5      | W × dimensionality | Chunk dimension sizes, then the element size |
//! | var    | 1    | Chunk indexing type |
//! | var    | var  | Index creation parameters |
//! | var    | S    | Address of the index, or of the chunks when there is no index |
//!
//! | Type | Index | Creation parameters |
//! |------|-------|---------------------|
//! | 1 | Single chunk | filtered only: stored size (L), filter mask (4) |
//! | 2 | Implicit | none |
//! | 3 | Fixed array | page bits (1) |
//! | 4 | Extensible array | max bits, index elements, min pointers, min elements, page bits (1 each) |
//! | 5 | Version 2 B-tree | node size (4), split percent (1), merge percent (1) |
//!
//! The creation parameters are repeated in the header of the index, which is
//! what a reader uses. Version 5, written by HDF5 2.0, has the same encoding.
//! It differs in the index records, which store the size of a filtered chunk in
//! L bytes, where version 4 uses the fewest bytes for the size of the chunk,
//! and one more.

#[cfg(feature = "alloc")]
use alloc::{format, string::String, vec::Vec};

#[cfg(feature = "alloc")]
use byteorder::{ByteOrder, LittleEndian};

#[cfg(feature = "alloc")]
use consus_core::{Error, Result};

#[cfg(feature = "alloc")]
use crate::address::ParseContext;

#[cfg(feature = "alloc")]
use crate::dataset::StorageLayout;

/// Chunk indexing type constants for version 4 layout messages.
pub mod chunk_index_type {
    /// Single chunk — entire dataset is one chunk.
    pub const SINGLE_CHUNK: u8 = 1;
    /// Implicit — all chunks allocated sequentially, no index structure.
    pub const IMPLICIT: u8 = 2;
    /// Fixed array index.
    pub const FIXED_ARRAY: u8 = 3;
    /// Extensible array index.
    pub const EXTENSIBLE_ARRAY: u8 = 4;
    /// Version 2 B-tree index.
    pub const BTREE_V2: u8 = 5;
}

/// Parsed data layout from a data layout header message.
///
/// Consolidates all layout variants into a single struct. Fields that
/// are not applicable to the current layout class are `None`.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct DataLayout {
    /// Layout message version (3, 4 or 5).
    pub version: u8,
    /// Storage class.
    pub layout: StorageLayout,
    /// Data address for contiguous storage.
    ///
    /// Set to `Some(addr)` for contiguous layout. The value
    /// `u64::MAX` (undefined address) indicates unallocated storage.
    pub data_address: Option<u64>,
    /// Data size in bytes for contiguous or compact storage.
    pub data_size: Option<u64>,
    /// Compact data bytes (stored inline in the object header).
    ///
    /// Present only for compact layout (class 0).
    pub compact_data: Option<Vec<u8>>,
    /// B-tree address for chunked storage.
    ///
    /// For version 3: address of B-tree v1. Later versions use
    /// [`chunk_index_address`](Self::chunk_index_address).
    pub chunk_btree_address: Option<u64>,
    /// Chunk dimensions (one entry per dataset dimension).
    ///
    /// The dimensionality field includes an extra element for the dataset
    /// element size. For version 3 this field strips that extra element,
    /// returning only the spatial chunk dimensions. For later versions it is
    /// the last element.
    pub chunk_dims: Option<Vec<u32>>,
    /// Chunk indexing type (versions 4 and 5).
    ///
    /// See [`chunk_index_type`] module for constants.
    pub chunk_index_type: Option<u8>,
    /// Dataset element size extracted from the v3 chunked layout.
    ///
    /// The last dimension in the v3 chunked dimensionality encodes the
    /// element size. Stored here for downstream verification.
    pub chunk_element_size: Option<u32>,
    /// Stored size of the chunk, for a filtered single chunk.
    pub single_chunk_filtered_size: Option<u64>,
    /// Filter mask of the chunk, for a filtered single chunk.
    pub single_chunk_filter_mask: Option<u32>,
    /// Address of the chunk index for versions 4 and 5. A single chunk and an
    /// implicit index have no index structure: it is the address of the chunks.
    pub chunk_index_address: Option<u64>,
}

#[cfg(feature = "alloc")]
impl DataLayout {
    /// Parse a data layout from raw layout header message bytes.
    ///
    /// ## Arguments
    ///
    /// - `data`: Raw bytes of the data layout message payload.
    /// - `ctx`: Parsing context (offset/length sizes from superblock).
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`] if the version or layout class is invalid.
    /// - [`Error::InvalidFormat`] if the message is truncated.
    /// - [`Error::UnsupportedFeature`] for virtual dataset layout (class 3).
    pub fn parse(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        if data.len() < 2 {
            return Err(Error::InvalidFormat {
                message: String::from("data layout message too short"),
            });
        }

        let version = data[0];
        match version {
            3 => Self::parse_v3(data, ctx),
            4 | 5 => Self::parse_v4(data, ctx),
            _ => Err(Error::InvalidFormat {
                message: format!("unsupported data layout message version: {version}"),
            }),
        }
    }

    /// Parse version 3 layout message.
    fn parse_v3(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        let layout_class = data[1];

        match layout_class {
            // Compact
            0 => Self::parse_compact(data),
            // Contiguous
            1 => Self::parse_contiguous(data, ctx),
            // Chunked
            2 => Self::parse_chunked(data, ctx),
            // Virtual - return typed marker; consumers decide whether to reject.
            3 => Ok(Self {
                version: 3,
                layout: StorageLayout::Virtual,
                data_address: None,
                data_size: None,
                compact_data: None,
                chunk_btree_address: None,
                chunk_dims: None,
                chunk_index_type: None,
                chunk_element_size: None,
                single_chunk_filtered_size: None,
                single_chunk_filter_mask: None,
                chunk_index_address: None,
            }),
            _ => Err(Error::InvalidFormat {
                message: format!("unknown layout class: {layout_class}"),
            }),
        }
    }

    /// Parse a compact layout of version 3 or later.
    ///
    /// Data is stored inline in the layout message.
    fn parse_compact(data: &[u8]) -> Result<Self> {
        if data.len() < 4 {
            return Err(Error::InvalidFormat {
                message: String::from("compact layout message truncated at data size"),
            });
        }

        let data_size = LittleEndian::read_u16(&data[2..4]) as u64;
        let compact_data = if data_size > 0 {
            let end = 4 + data_size as usize;
            if data.len() < end {
                return Err(Error::InvalidFormat {
                    message: format!(
                        "compact layout data truncated: need {end} bytes, have {}",
                        data.len()
                    ),
                });
            }
            Some(Vec::from(&data[4..end]))
        } else {
            Some(Vec::new())
        };

        Ok(Self {
            version: data[0],
            layout: StorageLayout::Compact,
            data_address: None,
            data_size: Some(data_size),
            compact_data,
            chunk_btree_address: None,
            chunk_dims: None,
            chunk_index_type: None,
            chunk_element_size: None,
            single_chunk_filtered_size: None,
            single_chunk_filter_mask: None,
            chunk_index_address: None,
        })
    }

    /// Parse a contiguous layout of version 3 or later.
    fn parse_contiguous(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        let s = ctx.offset_bytes();
        let l = ctx.length_bytes();
        let min_size = 2 + s + l;

        if data.len() < min_size {
            return Err(Error::InvalidFormat {
                message: format!(
                    "contiguous layout message truncated: need {min_size} bytes, have {}",
                    data.len()
                ),
            });
        }

        let data_address = ctx.read_offset(&data[2..]);
        let data_size = ctx.read_length(&data[2 + s..]);

        Ok(Self {
            version: data[0],
            layout: StorageLayout::Contiguous,
            data_address: Some(data_address),
            data_size: Some(data_size),
            compact_data: None,
            chunk_btree_address: None,
            chunk_dims: None,
            chunk_index_type: None,
            chunk_element_size: None,
            single_chunk_filtered_size: None,
            single_chunk_filter_mask: None,
            chunk_index_address: None,
        })
    }

    /// Parse a chunked layout of any version.
    fn parse_chunked(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        let chunked = ChunkedLayout::parse(data, ctx)?;
        let mut layout = Self {
            version: chunked.version,
            layout: StorageLayout::Chunked,
            data_address: None,
            data_size: None,
            compact_data: None,
            chunk_btree_address: None,
            chunk_dims: None,
            chunk_index_type: None,
            chunk_element_size: None,
            single_chunk_filtered_size: None,
            single_chunk_filter_mask: None,
            chunk_index_address: None,
        };
        let mut dims = chunked.dims;
        layout.chunk_index_type = match chunked.index {
            ChunkIndex::BTreeV1 => {
                layout.chunk_element_size = dims.pop();
                layout.chunk_dims = Some(dims);
                layout.chunk_btree_address = Some(chunked.address);
                return Ok(layout);
            }
            ChunkIndex::Single { filtered } => {
                layout.single_chunk_filtered_size = filtered.map(|(size, _)| size);
                layout.single_chunk_filter_mask = filtered.map(|(_, mask)| mask);
                Some(chunk_index_type::SINGLE_CHUNK)
            }
            ChunkIndex::Implicit => Some(chunk_index_type::IMPLICIT),
            ChunkIndex::FixedArray => Some(chunk_index_type::FIXED_ARRAY),
            ChunkIndex::ExtensibleArray => Some(chunk_index_type::EXTENSIBLE_ARRAY),
            ChunkIndex::BTreeV2 => Some(chunk_index_type::BTREE_V2),
        };
        layout.chunk_dims = Some(dims);
        layout.chunk_index_address = Some(chunked.address);
        Ok(layout)
    }

    /// Parse a layout message of version 4 or 5.
    fn parse_v4(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        let layout_class = data[1];

        match layout_class {
            0 => Self::parse_compact(data),
            1 => Self::parse_contiguous(data, ctx),
            2 => Self::parse_chunked(data, ctx),
            3 => Ok(Self {
                version: data[0],
                layout: StorageLayout::Virtual,
                data_address: None,
                data_size: None,
                compact_data: None,
                chunk_btree_address: None,
                chunk_dims: None,
                chunk_index_type: None,
                chunk_element_size: None,
                single_chunk_filtered_size: None,
                single_chunk_filter_mask: None,
                chunk_index_address: None,
            }),
            _ => Err(Error::InvalidFormat {
                message: format!("unknown layout class: {layout_class}"),
            }),
        }
    }
}

/// The chunk index that a chunked layout message names.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkIndex {
    /// Version 1 B-tree, the only index of layout version 3.
    BTreeV1,
    /// No index: the one chunk is at the index address.
    Single {
        /// Stored size and filter mask of a filtered chunk.
        filtered: Option<(u64, u32)>,
    },
    /// No index: every chunk is stored, in order, from the index address.
    Implicit,
    FixedArray,
    ExtensibleArray,
    BTreeV2,
}

/// A chunked layout message of any version.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(crate) struct ChunkedLayout {
    pub(crate) version: u8,
    /// Chunk dimensions, then the element size. No dimension is zero.
    pub(crate) dims: Vec<u32>,
    pub(crate) index: ChunkIndex,
    /// Address of the index as stored, which may be undefined.
    pub(crate) address: u64,
    /// Whether a chunk that extends past the dataset is stored without filters.
    pub(crate) partial_unfiltered: bool,
}

#[cfg(feature = "alloc")]
impl ChunkedLayout {
    /// Flag bit 0: `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS`.
    const PARTIAL_UNFILTERED: u8 = 0x01;
    /// Flag bit 1: the single chunk has a stored size and a filter mask.
    const SINGLE_FILTERED: u8 = 0x02;

    /// Parse a message whose class is chunked.
    ///
    /// ## Errors
    ///
    /// [`Error::InvalidFormat`] if the message is truncated, or a field has a
    /// value that the format does not define.
    pub(crate) fn parse(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        let mut fields = Fields { data, position: 2 };
        match data[0] {
            3 => Self::parse_v3(&mut fields, ctx),
            4 | 5 => Self::parse_v4(&mut fields, ctx),
            version => Err(Error::InvalidFormat {
                message: format!("unsupported data layout message version: {version}"),
            }),
        }
    }

    fn parse_v3(fields: &mut Fields<'_>, ctx: &ParseContext) -> Result<Self> {
        let count = usize::from(fields.byte()?);
        let address = ctx.read_offset(fields.take(ctx.offset_bytes())?);
        Ok(Self {
            version: 3,
            dims: fields.dims(count, 4)?,
            index: ChunkIndex::BTreeV1,
            address,
            partial_unfiltered: false,
        })
    }

    fn parse_v4(fields: &mut Fields<'_>, ctx: &ParseContext) -> Result<Self> {
        let version = fields.data[0];
        let flags = fields.byte()?;
        if flags & !(Self::PARTIAL_UNFILTERED | Self::SINGLE_FILTERED) != 0 {
            return Err(Error::InvalidFormat {
                message: format!("unknown chunked layout flags: {flags:#04x}"),
            });
        }
        let count = usize::from(fields.byte()?);
        let width = usize::from(fields.byte()?);
        if !(1..=8).contains(&width) {
            return Err(Error::InvalidFormat {
                message: format!("chunk dimension size of {width} bytes, expected 1 to 8"),
            });
        }
        let dims = fields.dims(count, width)?;
        let index = match fields.byte()? {
            chunk_index_type::SINGLE_CHUNK => ChunkIndex::Single {
                filtered: if flags & Self::SINGLE_FILTERED == 0 {
                    None
                } else {
                    let size = ctx.read_length(fields.take(ctx.length_bytes())?);
                    Some((size, LittleEndian::read_u32(fields.take(4)?)))
                },
            },
            chunk_index_type::IMPLICIT => ChunkIndex::Implicit,
            chunk_index_type::FIXED_ARRAY => {
                fields.take(1)?;
                ChunkIndex::FixedArray
            }
            chunk_index_type::EXTENSIBLE_ARRAY => {
                fields.take(5)?;
                ChunkIndex::ExtensibleArray
            }
            chunk_index_type::BTREE_V2 => {
                // Consus up to 0.6.2 wrote the address without the parameters
                // that precede it, in a message of exactly that length. No
                // message with the parameters is that short.
                if fields.remaining() != ctx.offset_bytes() {
                    fields.take(6)?;
                }
                ChunkIndex::BTreeV2
            }
            other => {
                return Err(Error::InvalidFormat {
                    message: format!("unknown chunk indexing type: {other}"),
                });
            }
        };
        Ok(Self {
            version,
            dims,
            index,
            address: ctx.read_offset(fields.take(ctx.offset_bytes())?),
            partial_unfiltered: flags & Self::PARTIAL_UNFILTERED != 0,
        })
    }
}

/// The fields of a message, taken in order.
#[cfg(feature = "alloc")]
struct Fields<'a> {
    data: &'a [u8],
    position: usize,
}

#[cfg(feature = "alloc")]
impl<'a> Fields<'a> {
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.position)
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8]> {
        let field = self
            .data
            .get(self.position..)
            .and_then(|rest| rest.get(..length))
            .ok_or_else(|| Error::InvalidFormat {
                message: format!(
                    "chunked layout message truncated: need {length} bytes at offset {}, have {}",
                    self.position,
                    self.data.len()
                ),
            })?;
        self.position += length;
        Ok(field)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    /// Chunk dimensions and the element size, each `width` bytes.
    fn dims(&mut self, count: usize, width: usize) -> Result<Vec<u32>> {
        if count == 0 {
            return Err(Error::InvalidFormat {
                message: String::from("chunked layout dimensionality must be >= 1"),
            });
        }
        self.take(count * width)?
            .chunks_exact(width)
            .map(|dim| match LittleEndian::read_uint(dim, width) {
                0 => Err(Error::InvalidFormat {
                    message: String::from("chunk dimension must be strictly positive"),
                }),
                dim => u32::try_from(dim).map_err(|_| Error::Overflow),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "alloc")]
    mod alloc_tests {
        use super::*;

        fn ctx8() -> ParseContext {
            ParseContext::new(8, 8)
        }

        fn ctx4() -> ParseContext {
            ParseContext::new(4, 4)
        }

        #[test]
        fn parse_v3_compact_empty() {
            // version=3, class=0, size=0
            let data = [3u8, 0, 0, 0];
            let layout = DataLayout::parse(&data, &ctx8()).unwrap();
            assert_eq!(layout.version, 3);
            assert_eq!(layout.layout, StorageLayout::Compact);
            assert_eq!(layout.data_size, Some(0));
            assert!(layout.compact_data.as_ref().unwrap().is_empty());
        }

        #[test]
        fn parse_v3_compact_with_data() {
            // version=3, class=0, size=4, data=[0xDE, 0xAD, 0xBE, 0xEF]
            let data = [3u8, 0, 4, 0, 0xDE, 0xAD, 0xBE, 0xEF];
            let layout = DataLayout::parse(&data, &ctx8()).unwrap();
            assert_eq!(layout.layout, StorageLayout::Compact);
            assert_eq!(layout.data_size, Some(4));
            assert_eq!(
                layout.compact_data.as_ref().unwrap(),
                &[0xDE, 0xAD, 0xBE, 0xEF]
            );
        }

        #[test]
        fn parse_v3_contiguous_8byte_offsets() {
            // version=3, class=1, addr=0x1000 (LE 8 bytes), size=0x2000 (LE 8 bytes)
            let mut data = vec![3u8, 1];
            // Address = 0x1000
            data.extend_from_slice(&0x1000u64.to_le_bytes());
            // Size = 0x2000
            data.extend_from_slice(&0x2000u64.to_le_bytes());

            let layout = DataLayout::parse(&data, &ctx8()).unwrap();
            assert_eq!(layout.layout, StorageLayout::Contiguous);
            assert_eq!(layout.data_address, Some(0x1000));
            assert_eq!(layout.data_size, Some(0x2000));
        }

        #[test]
        fn parse_v3_contiguous_4byte_offsets() {
            // version=3, class=1, addr=0x100 (LE 4 bytes), size=0x200 (LE 4 bytes)
            let mut data = vec![3u8, 1];
            data.extend_from_slice(&0x100u32.to_le_bytes());
            data.extend_from_slice(&0x200u32.to_le_bytes());

            let layout = DataLayout::parse(&data, &ctx4()).unwrap();
            assert_eq!(layout.layout, StorageLayout::Contiguous);
            assert_eq!(layout.data_address, Some(0x100));
            assert_eq!(layout.data_size, Some(0x200));
        }

        #[test]
        fn parse_v3_chunked_2d() {
            // version=3, class=2, ndims=3 (rank 2 + 1 element size dim)
            // btree_addr=0x3000, chunk_dims=[10, 20], element_size=4
            let mut data = vec![3u8, 2, 3]; // version, class, ndims
            data.extend_from_slice(&0x3000u64.to_le_bytes()); // B-tree address (8 bytes)
            data.extend_from_slice(&10u32.to_le_bytes()); // dim 0
            data.extend_from_slice(&20u32.to_le_bytes()); // dim 1
            data.extend_from_slice(&4u32.to_le_bytes()); // element size

            let layout = DataLayout::parse(&data, &ctx8()).unwrap();
            assert_eq!(layout.layout, StorageLayout::Chunked);
            assert_eq!(layout.chunk_btree_address, Some(0x3000));
            assert_eq!(layout.chunk_dims.as_ref().unwrap(), &[10, 20]);
            assert_eq!(layout.chunk_element_size, Some(4));
            assert!(layout.chunk_index_type.is_none()); // v3 has no explicit index type
        }

        #[test]
        fn parse_v3_chunked_1d() {
            // ndims=2 (rank 1 + element size), btree=0x500, chunk=[100], elem_size=8
            let mut data = vec![3u8, 2, 2]; // version, class, ndims=2
            data.extend_from_slice(&0x500u64.to_le_bytes());
            data.extend_from_slice(&100u32.to_le_bytes());
            data.extend_from_slice(&8u32.to_le_bytes());

            let layout = DataLayout::parse(&data, &ctx8()).unwrap();
            assert_eq!(layout.chunk_dims.as_ref().unwrap(), &[100]);
            assert_eq!(layout.chunk_element_size, Some(8));
        }

        /// The chunked layout messages that h5py 3.16 / libhdf5 2.0.0 wrote for
        /// `create_dataset(shape, '<i4', chunks=..., maxshape=...)`, printed by
        /// `tests/data/generate_chunk_index_fixtures.py --layouts`.
        ///
        /// They replace messages without the creation parameters and without the
        /// element size, which no HDF5 library writes.
        #[test]
        fn parse_libhdf5_chunk_indexes() {
            use chunk_index_type::{
                BTREE_V2, EXTENSIBLE_ARRAY, FIXED_ARRAY, IMPLICIT, SINGLE_CHUNK,
            };
            // Message, index type, chunk dimensions, index address.
            let cases: [(&[u8], u8, &[u32], u64); 8] = [
                (
                    &[4, 2, 0, 3, 1, 4, 5, 4, 1, 0, 8, 0, 0, 0, 0, 0, 0],
                    SINGLE_CHUNK,
                    &[4, 5, 4],
                    0x800,
                ),
                (
                    &[
                        4, 2, 2, 3, 1, 4, 5, 4, 1, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0,
                        0, 0, 0, 0,
                    ],
                    SINGLE_CHUNK,
                    &[4, 5, 4],
                    0x800,
                ),
                (
                    &[4, 2, 0, 3, 1, 3, 2, 4, 2, 0, 8, 0, 0, 0, 0, 0, 0],
                    IMPLICIT,
                    &[3, 2, 4],
                    0x800,
                ),
                (
                    &[4, 2, 0, 3, 1, 3, 2, 4, 3, 10, 0xBF, 1, 0, 0, 0, 0, 0, 0],
                    FIXED_ARRAY,
                    &[3, 2, 4],
                    0x1BF,
                ),
                (
                    &[
                        4, 2, 0, 3, 1, 3, 2, 4, 4, 32, 4, 4, 16, 10, 0xBF, 1, 0, 0, 0, 0, 0, 0,
                    ],
                    EXTENSIBLE_ARRAY,
                    &[3, 2, 4],
                    0x1BF,
                ),
                (
                    &[
                        4, 2, 0, 3, 1, 3, 2, 4, 5, 0, 8, 0, 0, 100, 40, 0xBF, 1, 0, 0, 0, 0, 0, 0,
                    ],
                    BTREE_V2,
                    &[3, 2, 4],
                    0x1BF,
                ),
                (
                    &[
                        5, 2, 2, 3, 1, 4, 5, 4, 1, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0,
                        0, 0, 0, 0,
                    ],
                    SINGLE_CHUNK,
                    &[4, 5, 4],
                    0x800,
                ),
                (
                    &[
                        5, 2, 0, 3, 1, 3, 2, 4, 5, 0, 8, 0, 0, 100, 40, 0xBF, 1, 0, 0, 0, 0, 0, 0,
                    ],
                    BTREE_V2,
                    &[3, 2, 4],
                    0x1BF,
                ),
            ];
            for (data, index, dims, address) in cases {
                let layout = DataLayout::parse(data, &ctx8()).expect("libhdf5 layout");
                assert_eq!(layout.version, data[0]);
                assert_eq!(layout.layout, StorageLayout::Chunked);
                assert_eq!(layout.chunk_index_type, Some(index), "{data:02x?}");
                assert_eq!(layout.chunk_dims.as_deref(), Some(dims));
                assert_eq!(layout.chunk_index_address, Some(address), "{data:02x?}");
                assert_eq!(layout.chunk_btree_address, None);
                let filtered = index == SINGLE_CHUNK && data[2] == 2;
                assert_eq!(layout.single_chunk_filtered_size.is_some(), filtered);
                assert_eq!(layout.single_chunk_filter_mask, filtered.then_some(0));

                // No prefix of a message is a message.
                for length in 0..data.len() {
                    // One: the length that Consus gave a B-tree message.
                    if index == BTREE_V2 && length + 6 == data.len() {
                        continue;
                    }
                    assert!(
                        matches!(
                            DataLayout::parse(&data[..length], &ctx8()),
                            Err(Error::InvalidFormat { .. })
                        ),
                        "{length} of {data:02x?}"
                    );
                }
            }
        }

        /// Consus up to 0.6.2 left the node size, split percent, and merge
        /// percent of a B-tree index out.
        #[test]
        fn parse_btree_v2_without_parameters() {
            let mut data = vec![4u8, 2, 0, 3, 1, 5, 5, 4, chunk_index_type::BTREE_V2];
            data.extend_from_slice(&0x4000u64.to_le_bytes());
            let layout = DataLayout::parse(&data, &ctx8()).expect("legacy layout");
            assert_eq!(layout.chunk_index_address, Some(0x4000));
            for extra in 1..6 {
                data.push(0);
                assert!(
                    matches!(
                        DataLayout::parse(&data, &ctx8()),
                        Err(Error::InvalidFormat { .. })
                    ),
                    "{extra} bytes more"
                );
            }
        }

        #[test]
        fn reject_undefined_v4_fields() {
            let valid = [4u8, 2, 0, 2, 1, 3, 4, 2, 0, 1, 0, 0, 0, 0, 0, 0];
            DataLayout::parse(&valid, &ctx8()).expect("implicit index");
            // Unknown flag, no dimension, dimension widths of 0 and 9 bytes, a
            // zero dimension, and indexing types 0 and 6.
            for (offset, value) in [(2, 4), (3, 0), (4, 0), (4, 9), (5, 0), (7, 0), (7, 6)] {
                let mut data = valid;
                data[offset] = value;
                assert!(
                    matches!(
                        DataLayout::parse(&data, &ctx8()),
                        Err(Error::InvalidFormat { .. })
                    ),
                    "byte {offset} = {value}"
                );
            }
        }

        #[test]
        /// Virtual layout (class 3) must parse to StorageLayout::Virtual without error.
        /// Consumers are responsible for rejecting virtual layouts when unsupported.
        fn parse_virtual_layout_returns_virtual_storage() {
            let data = [3u8, 3]; // version=3, class=3 (virtual)
            let layout =
                DataLayout::parse(&data, &ctx8()).expect("virtual layout must parse without error");
            assert_eq!(
                layout.layout,
                StorageLayout::Virtual,
                "layout class must be Virtual"
            );
            assert_eq!(layout.version, 3, "layout version must be 3");
        }

        #[test]
        fn reject_unknown_version() {
            // Version 5 was here. HDF5 2.0 writes it.
            let data = [6u8, 0]; // version=6
            let err = DataLayout::parse(&data, &ctx8()).unwrap_err();
            match err {
                Error::InvalidFormat { .. } => {}
                other => panic!("expected InvalidFormat, got: {other:?}"),
            }
        }

        #[test]
        fn reject_truncated_message() {
            let data = [3u8]; // too short
            let err = DataLayout::parse(&data, &ctx8()).unwrap_err();
            match err {
                Error::InvalidFormat { .. } => {}
                other => panic!("expected InvalidFormat, got: {other:?}"),
            }
        }

        #[test]
        fn reject_truncated_contiguous() {
            // version=3, class=1, but no address/size data
            let data = [3u8, 1];
            let err = DataLayout::parse(&data, &ctx8()).unwrap_err();
            match err {
                Error::InvalidFormat { .. } => {}
                other => panic!("expected InvalidFormat, got: {other:?}"),
            }
        }

        #[test]
        fn reject_zero_dimensionality_chunked() {
            // version=3, class=2, ndims=0
            let data = [3u8, 2, 0];
            let err = DataLayout::parse(&data, &ctx8()).unwrap_err();
            match err {
                Error::InvalidFormat { .. } => {}
                other => panic!("expected InvalidFormat, got: {other:?}"),
            }
        }
    }
}
