//! Chunk index model and the v1/v2/fixed-array on-disk chunk index writers.

#[cfg(feature = "alloc")]
use super::{DatasetCreationProps, WriteState, write_offset};
#[cfg(feature = "alloc")]
use crate::constants::UNDEFINED_ADDRESS;
#[cfg(feature = "alloc")]
use crate::dataset::chunk::ChunkLocation;
#[cfg(feature = "alloc")]
use crate::file::{
    chunk_grid::ChunkGrid,
    chunk_index::{PAGE_BITS, RecordFormat},
};
#[cfg(feature = "alloc")]
use alloc::{string::String, vec};
#[cfg(feature = "alloc")]
use byteorder::{ByteOrder, LittleEndian};
#[cfg(feature = "alloc")]
use consus_compression::Checksum;
#[cfg(feature = "alloc")]
use consus_core::{Error, Result, Shape};
#[cfg(feature = "alloc")]
use consus_io::WriteAt;

/// The index that a chunked dataset is written with.
///
/// The layout message and the index have to agree, so both ask
/// [`WrittenIndex::of`].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WrittenIndex {
    /// Layout version 3.
    BTreeV1,
    /// Layout version 4 with fixed dimensions, filtered or not. It is what
    /// libhdf5 writes.
    FixedArray,
    /// Layout version 4 with an unlimited dimension, which an array for the
    /// current extent could not follow. libhdf5 writes an extensible array for
    /// one unlimited dimension, and reads and extends a B-tree as well.
    BTreeV2,
}

#[cfg(feature = "alloc")]
impl WrittenIndex {
    pub(crate) fn of(props: &DatasetCreationProps, shape: &Shape) -> Self {
        if props.layout_version != Some(4) {
            Self::BTreeV1
        } else if shape.has_unlimited() {
            Self::BTreeV2
        } else {
            Self::FixedArray
        }
    }
}

#[cfg(feature = "alloc")]
pub(super) const LEAF_CAPACITY: usize = 64;
#[cfg(feature = "alloc")]
pub(crate) fn write_chunk_btree_v1<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    grid: &ChunkGrid,
    chunks: &[ChunkLocation],
    element_size: usize,
) -> Result<u64> {
    let s = state.ctx.offset_bytes();
    let ndims = grid.shape().len() + 1;
    let key_size = 4 + 4 + 8 * ndims;
    let header_size = 8 + 2 * s;

    // HDF5 B-tree v1 nodes have a fixed capacity of 2*K entries where
    // K = btree_ik (32 by default, matching HDF5_BTREE_IK_DEF).
    // libhdf5 reads exactly (header + (2K+1)*key_size + 2K*s) bytes from the
    // node address, regardless of entries_used.  Writing a smaller buffer
    // causes an addr-overflow EOF error when the library reads the node.
    let max_entries = LEAF_CAPACITY;
    let node_size = header_size + (max_entries + 1) * key_size + max_entries * s;

    let addr = state.allocate_aligned(node_size as u64);
    let mut buf = vec![0u8; node_size];

    buf[0..4].copy_from_slice(b"TREE");
    buf[4] = 1;
    buf[5] = 0;
    LittleEndian::write_u16(&mut buf[6..8], chunks.len() as u16);
    write_offset(&mut buf[8..8 + s], s, UNDEFINED_ADDRESS);
    write_offset(&mut buf[8 + s..8 + 2 * s], s, UNDEFINED_ADDRESS);

    // Per HDF5 spec §IV.A.2.b: node layout is
    //   key[0] | addr[0] | key[1] | addr[1] | ... | key[N-1] | addr[N-1] | key[N]
    // where key[i] describes the chunk at addr[i], and key[N] is the sentinel.
    let mut pos = header_size;

    if chunks.len() > max_entries {
        return Err(Error::UnsupportedFeature {
            feature: "multi-level v1 chunk B-tree writes".into(),
        });
    }
    if chunks.is_empty() {
        return Err(Error::InvalidFormat {
            message: String::from("chunked dataset requires at least one chunk index entry"),
        });
    }

    for (cell, chunk) in chunks.iter().enumerate() {
        // Write key[i]: chunk_size, filter_mask, element offsets, extra-zero dim.
        let size = u32::try_from(chunk.size).map_err(|_| Error::Overflow)?;
        LittleEndian::write_u32(&mut buf[pos..pos + 4], size);
        pos += 4;
        LittleEndian::write_u32(&mut buf[pos..pos + 4], chunk.filter_mask);
        pos += 4;
        for offset in grid.offsets(cell) {
            LittleEndian::write_u64(&mut buf[pos..pos + 8], offset);
            pos += 8;
        }
        LittleEndian::write_u64(&mut buf[pos..pos + 8], 0);
        pos += 8;

        // Write addr[i].
        write_offset(&mut buf[pos..pos + s], s, chunk.address);
        pos += s;
    }

    // Write key[N]: sentinel key.
    // chunk_size = 0, filter_mask = 0 (buf already zero-initialised).
    // The last aligned coordinates followed by element_size sort strictly
    // after the last real key, whose terminal component is zero.
    // extra_dim = element_size (the size in bytes of one element).
    pos += 4; // chunk_size = 0
    pos += 4; // filter_mask = 0
    for offset in grid.offsets(chunks.len() - 1) {
        LittleEndian::write_u64(&mut buf[pos..pos + 8], offset);
        pos += 8;
    }
    LittleEndian::write_u64(&mut buf[pos..pos + 8], element_size as u64);
    // Remaining bytes in the full node stay zero (unused capacity slots).

    sink.write_at(addr, &buf)?;
    Ok(addr)
}

/// Node size of a version 2 B-tree, `H5D_BT2_NODE_SIZE` in libhdf5.
pub(super) const TREE_NODE_BYTES: usize = 2048;
/// `H5D_BT2_SPLIT_PERC`.
pub(super) const TREE_SPLIT_PERCENT: u8 = 100;
/// `H5D_BT2_MERGE_PERC`.
pub(super) const TREE_MERGE_PERCENT: u8 = 40;

/// Write a checksum over all but the last four bytes into these.
#[cfg(feature = "alloc")]
fn seal(block: &mut [u8]) {
    let (content, checksum) = block.split_at_mut(block.len() - 4);
    LittleEndian::write_u32(checksum, consus_compression::Lookup3::compute(content));
}

/// Write a B-tree v2 chunk index (BTHD header + BTLF leaf node).
///
/// ## B-tree v2 Structure (HDF5 spec III.A.2)
///
/// The B-tree v2 consists of a header (signature `BTHD`) and one or more
/// nodes. This writer emits a single leaf node (depth 0) with all chunk index
/// records, and gives the tree a node size with room for them. A library that
/// extends the dataset splits the leaf when it is full.
///
/// ### Record Types
///
/// | Type | Description | Record Layout |
/// |------|------------|---------------|
/// | 10 | Non-filtered chunks | address + scaled_offsets |
/// | 11 | Filtered chunks | address + chunk_size + filter_mask + scaled_offsets |
///
/// `chunk_size` has the width that [`RecordFormat::v4`] gives it. A scaled
/// offset is the position of the chunk in the grid.
///
/// ## Returns
///
/// The file address of the BTHD header. This address is stored in the
/// v4 layout message's index address field.
#[cfg(feature = "alloc")]
pub(crate) fn write_chunk_btree_v2<W: WriteAt>(
    sink: &mut W,
    state: &mut WriteState,
    grid: &ChunkGrid,
    format: RecordFormat,
    chunks: &[ChunkLocation],
    has_filters: bool,
) -> Result<u64> {
    let s = state.ctx.offset_bytes();
    let l = state.ctx.length_bytes();
    let record_type: u8 = if has_filters { 11 } else { 10 };
    // The number of records in a node is a 16-bit field.
    let count = u16::try_from(chunks.len()).map_err(|_| Error::UnsupportedFeature {
        feature: "multi-level v2 chunk B-tree writes".into(),
    })?;
    let record_size = format.length() + 8 * grid.shape().len();

    // Leaf node: signature(4) + version(1) + type(1) + records + checksum(4).
    // A library reads the whole node.
    let used = 10 + chunks.len() * record_size;
    let node_size = used.max(TREE_NODE_BYTES);
    let leaf_addr = state.allocate_aligned(node_size as u64);
    let mut leaf = vec![0u8; node_size];
    leaf[0..4].copy_from_slice(b"BTLF");
    leaf[5] = record_type;
    let records = leaf[6..].chunks_exact_mut(record_size);
    for ((cell, chunk), record) in chunks.iter().enumerate().zip(records) {
        format.encode(record, chunk.address, chunk.size, chunk.filter_mask)?;
        let scaled = record[format.length()..].chunks_exact_mut(8);
        for (field, (offset, &extent)) in scaled.zip(grid.offsets(cell).zip(grid.shape())) {
            LittleEndian::write_u64(field, offset / extent as u64);
        }
    }
    seal(&mut leaf[..used]);
    sink.write_at(leaf_addr, &leaf)?;

    // Header: signature(4) + version(1) + type(1) + node_size(4) + record_size(2)
    //       + depth(2) + split%(1) + merge%(1) + root_addr(s) + root_nrec(2)
    //       + total_records(l) + checksum(4)
    let mut header = vec![0u8; 22 + s + l];
    let header_addr = state.allocate_aligned(header.len() as u64);
    header[0..4].copy_from_slice(b"BTHD");
    header[5] = record_type;
    LittleEndian::write_u32(
        &mut header[6..10],
        u32::try_from(node_size).map_err(|_| Error::Overflow)?,
    );
    LittleEndian::write_u16(&mut header[10..12], record_size as u16);
    header[14] = TREE_SPLIT_PERCENT;
    header[15] = TREE_MERGE_PERCENT;
    write_offset(&mut header[16..], s, leaf_addr);
    LittleEndian::write_u16(&mut header[16 + s..], count);
    write_offset(&mut header[18 + s..], l, count.into());
    seal(&mut header);
    sink.write_at(header_addr, &header)?;
    Ok(header_addr)
}

/// Bytes of a fixed array of `count` elements, header and data block together.
#[cfg(feature = "alloc")]
pub(crate) fn fixed_array_length(
    state: &WriteState,
    format: RecordFormat,
    count: usize,
) -> Result<usize> {
    let page = 1usize << PAGE_BITS;
    let paging = if count <= page {
        0
    } else {
        // The bitmap, and a checksum for each page.
        let pages = count.div_ceil(page);
        pages.div_ceil(8) + 4 * pages
    };
    count
        .checked_mul(format.length())
        .and_then(|elements| elements.checked_add(fixed_header_length(state)))
        .and_then(|length| length.checked_add(10 + state.ctx.offset_bytes() + paging))
        .ok_or(Error::Overflow)
}

/// Bytes of the header of a fixed array.
#[cfg(feature = "alloc")]
fn fixed_header_length(state: &WriteState) -> usize {
    12 + state.ctx.length_bytes() + state.ctx.offset_bytes()
}

/// Write a Fixed Array (FARRAY) chunk index for a v4 layout.
///
/// Used for fixed-dimension datasets.  Writes a Fixed Array Header (FAHD)
/// immediately followed by a Fixed Array Data Block (FADB) with the storage of
/// each chunk in chunk-coordinate order. An array of more than `2^PAGE_BITS`
/// chunks is paged: the data block has a bitmap of the pages that are
/// initialised, here all, and the elements follow in pages, each with a
/// checksum.
///
/// `address` is the start of the [`fixed_array_length`] bytes allocated for the
/// index. It is the address in the v4 layout message.
#[cfg(feature = "alloc")]
pub(crate) fn write_chunk_farray<W: WriteAt>(
    sink: &mut W,
    state: &WriteState,
    address: u64,
    format: RecordFormat,
    has_filters: bool,
    chunks: impl ExactSizeIterator<Item = ChunkLocation>,
) -> Result<()> {
    let s = state.ctx.offset_bytes();
    let l = state.ctx.length_bytes();
    let count = chunks.len();
    let page = 1usize << PAGE_BITS;
    let mut index = state.ctx.budget.zeroed(
        fixed_array_length(state, format, count)? as u64,
        "fixed-array chunk index",
    )?;

    let (header, block) = index.split_at_mut(fixed_header_length(state));
    header[..4].copy_from_slice(b"FAHD");
    header[5] = u8::from(has_filters);
    // At most 20 bytes.
    header[6] = format.length() as u8;
    header[7] = PAGE_BITS;
    write_offset(&mut header[8..], l, count as u64);
    let block_address = address
        .checked_add(header.len() as u64)
        .ok_or(Error::Overflow)?;
    write_offset(&mut header[8 + l..], s, block_address);
    seal(header);

    block[..4].copy_from_slice(b"FADB");
    block[5] = u8::from(has_filters);
    write_offset(&mut block[6..], s, address);
    let mut chunks = chunks;
    let mut fill = |elements: &mut [u8]| {
        elements
            .chunks_exact_mut(format.length())
            .zip(&mut chunks)
            .try_for_each(|(element, chunk)| {
                format.encode(element, chunk.address, chunk.size, chunk.filter_mask)
            })
    };
    if count <= page {
        let end = block.len() - 4;
        fill(&mut block[6 + s..end])?;
        seal(block);
    } else {
        let pages = count.div_ceil(page);
        let (prefix, elements) = block.split_at_mut(10 + s + pages.div_ceil(8));
        for number in 0..pages {
            prefix[6 + s + number / 8] |= 0x80 >> (number % 8);
        }
        seal(prefix);
        for page in elements.chunks_mut(page * format.length() + 4) {
            let end = page.len() - 4;
            fill(&mut page[..end])?;
            seal(page);
        }
    }
    sink.write_at(address, &index)
}
