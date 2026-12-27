//! Chunk-level I/O for HDF5 chunked datasets.
//!
//! Coordinates B-tree lookup, decompression, and data extraction
//! for individual chunks in chunked datasets.
//!
//! ## Specification
//!
//! Chunked datasets store data in fixed-size blocks indexed by a B-tree.
//! Each chunk may be independently compressed via a filter pipeline.
//! The on-disk size of a chunk may differ from its uncompressed size
//! when filters are applied.
//!
//! ### Filter Mask
//!
//! Each chunk carries a 32-bit filter mask. Bit `i` set means filter `i`
//! in the pipeline was **not** applied to that chunk. This allows partial
//! filter application (e.g., when a filter fails on a particular chunk).
//!
//! ### Decompression Pipeline
//!
//! Filters are applied in forward order during writes and reversed during
//! reads. The pipeline is:
//!
//! ```text
//! Write: data → filter[0] → filter[1] → ... → filter[N-1] → disk
//! Read:  disk → filter[N-1]⁻¹ → ... → filter[1]⁻¹ → filter[0]⁻¹ → data
//! ```
//!
//! ### Standard Filter IDs
//!
//! | ID | Name | Action |
//! |----|------|--------|
//! | 1 | Deflate | zlib compression |
//! | 2 | Shuffle | Byte transposition by element size |
//! | 3 | Fletcher32 | Append 4-byte checksum |
//! | 4 | Szip | Entropy coding |
//! | 5 | Nbit | Bit packing |
//! | 6 | ScaleOffset | Integer/float scaling |

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use consus_core::{Compression, ParseBudget, Result};

#[cfg(feature = "alloc")]
use super::pipeline::{ChunkBuffers, FilterChain};

/// Address and size of a single chunk in the file.
///
/// Represents the on-disk location of chunk data, which may be
/// compressed. The `filter_mask` indicates which pipeline filters
/// were applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkLocation {
    /// File offset of the chunk data.
    pub address: u64,
    /// Size of the chunk data on disk in bytes.
    ///
    /// When filters are applied this may be smaller (compression)
    /// or larger (checksum appended) than the uncompressed size.
    pub size: u64,
    /// Filter mask: bit `i` set means filter `i` was **not** applied.
    ///
    /// A mask of 0 means all filters in the pipeline were applied.
    pub filter_mask: u32,
}

/// Read raw chunk data from the file, applying the decompression pipeline.
///
/// This resolves the filters and allocates for the one chunk.
/// [`Hdf5File::read_dataset_raw`](crate::file::Hdf5File::read_dataset_raw) does
/// so once for all chunks of a dataset.
///
/// # Arguments
///
/// - `source`: positioned I/O source.
/// - `location`: on-disk chunk address, size, and filter mask.
/// - `uncompressed_size`: byte count after full decompression. A chunk that
///   expands to more is an error.
/// - `filter_ids`: ordered filter IDs from the dataset's filter pipeline
///   message. Index 0 is the first filter applied during writes.
/// - `element_size`: size of one dataset element in bytes, required by the
///   shuffle filter to locate byte planes.
/// - `registry`: compression codec registry for decompression lookups.
///
/// # Algorithm
///
/// 1. Read `location.size` bytes from `location.address`.
/// 2. If `filter_ids` is empty, return the raw bytes.
/// 3. Apply filters in **reverse** order (last applied during write is
///    first reversed during read). For each filter:
///    - If the corresponding bit in `filter_mask` is set, skip it.
///    - Filter ID 2 (shuffle): inverse byte-plane transpose over
///      `element_size`-byte elements.
///    - Filter ID 3 (Fletcher32): verify and strip the trailing 4-byte
///      checksum.
///    - All other IDs: look up the codec by `FilterId` and decompress.
///
/// # Errors
///
/// - I/O errors from `source.read_at`.
/// - `Error::CompressionError` if decompression fails.
/// - `Error::UnsupportedFeature` if the codec is not found in the registry.
/// - `Error::Corrupted` if a Fletcher32 checksum does not match.
/// - `Error::ResourceLimit` if the chunk decompresses to more than
///   `uncompressed_size` bytes.
#[cfg(feature = "alloc")]
pub fn read_chunk_raw<R: consus_io::ReadAt>(
    source: &R,
    location: &ChunkLocation,
    uncompressed_size: usize,
    filter_ids: &[u16],
    element_size: usize,
    registry: &dyn consus_compression::CompressionRegistry,
    fill_value: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let budget = ParseBudget::DEFAULT;

    // Uninitialized chunk: address is undefined (chunk not yet written).
    if location.address == crate::constants::UNDEFINED_ADDRESS {
        return unallocated_chunk(uncompressed_size, fill_value, &budget);
    }

    // `location.size` comes from a chunk B-tree record, so the buffer grows only
    // as far as reads confirm.
    let data = consus_io::read_at_bounded(
        source,
        location.address,
        location.size,
        &budget,
        "chunk on-disk size",
    )?;
    let mut buffers = ChunkBuffers::holding(data);
    FilterChain::from_ids(filter_ids, element_size, registry)?.decode(
        location.filter_mask,
        uncompressed_size,
        &mut buffers,
    )?;
    Ok(buffers.data)
}

/// The content of a chunk that has no storage: the fill value, or zeros.
///
/// `uncompressed_size` is the product of the layout message's chunk dimensions,
/// all attacker-chosen. No read follows, so the budget is the only thing
/// standing between the header and the allocator.
#[cfg(feature = "alloc")]
fn unallocated_chunk(
    uncompressed_size: usize,
    fill_value: Option<&[u8]>,
    budget: &ParseBudget,
) -> Result<Vec<u8>> {
    let mut chunk = budget.zeroed(uncompressed_size as u64, "chunk uncompressed size")?;
    if let Some(value) = fill_value {
        tile(&mut chunk, value);
    }
    Ok(chunk)
}

/// Repeat `value` over the zeroed `output`. The last copy is cut at its end.
#[cfg(feature = "alloc")]
pub(crate) fn tile(output: &mut [u8], value: &[u8]) {
    /// Bytes of the block that is copied over the rest of the output.
    const BLOCK: usize = 16 * 1024;

    if output.is_empty() || value.iter().all(|&byte| byte == 0) {
        return;
    }
    // Copies of the value are doubled up to a block of whole values.
    let mut filled = value.len().min(output.len());
    output[..filled].copy_from_slice(&value[..filled]);
    while filled < BLOCK && filled < output.len() {
        let next = filled.min(output.len() - filled);
        output.copy_within(..next, filled);
        filled += next;
    }
    let (block, rest) = output.split_at_mut(filled);
    for copy in rest.chunks_mut(filled) {
        copy.copy_from_slice(&block[..copy.len()]);
    }
}

/// Read raw chunk data from the file asynchronously, applying the decompression pipeline.
///
/// Same semantics as [`read_chunk_raw`], but over an `AsyncReadAt` source.
#[cfg(all(feature = "async", feature = "alloc"))]
pub async fn async_read_chunk_raw<R: moirai_async::io::AsyncReadAt>(
    source: &R,
    location: &ChunkLocation,
    uncompressed_size: usize,
    filter_ids: &[u16],
    element_size: usize,
    registry: &dyn consus_compression::CompressionRegistry,
    fill_value: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let budget = ParseBudget::DEFAULT;

    if location.address == crate::constants::UNDEFINED_ADDRESS {
        return unallocated_chunk(uncompressed_size, fill_value, &budget);
    }

    let data = crate::file::async_reader::read_at_bounded(
        source,
        location.address,
        location.size,
        &budget,
        "chunk on-disk size",
    )
    .await?;
    let mut buffers = ChunkBuffers::holding(data);
    FilterChain::from_ids(filter_ids, element_size, registry)?.decode(
        location.filter_mask,
        uncompressed_size,
        &mut buffers,
    )?;
    Ok(buffers.data)
}

/// Write chunk data to the file, applying the compression pipeline.
///
/// # Arguments
///
/// - `sink`: positioned I/O sink.
/// - `offset`: file offset at which to write the chunk.
/// - `data`: uncompressed chunk data.
/// - `filter_ids`: ordered filter IDs from the dataset's filter pipeline.
/// - `element_size`: size of one data element in bytes (needed for shuffle).
/// - `registry`: compression codec registry.
///
/// # Returns
///
/// A [`ChunkLocation`] describing where and how the chunk was written.
/// If a non-optional filter fails, its bit is set in the `filter_mask`
/// and the data is written without that filter.
///
/// # Errors
///
/// - I/O errors from `sink.write_at`.
/// - `Error::CompressionError` if a mandatory compression step fails
///   and cannot be skipped.
#[cfg(feature = "alloc")]
pub fn write_chunk_raw<W: consus_io::WriteAt>(
    sink: &mut W,
    offset: u64,
    data: &[u8],
    filter_ids: &[u16],
    element_size: usize,
    registry: &dyn consus_compression::CompressionRegistry,
) -> Result<ChunkLocation> {
    if filter_ids.is_empty() {
        sink.write_at(offset, data)?;
        return Ok(ChunkLocation {
            address: offset,
            size: data.len() as u64,
            filter_mask: 0,
        });
    }

    let chain = FilterChain::from_ids(filter_ids, element_size, registry)?;
    let mut buffers = ChunkBuffers::holding(data.to_vec());
    write_filtered(sink, offset, &chain, &Compression::None, &mut buffers)
}

/// Filter the chunk in `buffers.data` and write it at `offset`.
///
/// Filter failures are recorded in the mask and the chunk is encoded with the
/// remaining filters only.
#[cfg(feature = "alloc")]
pub(crate) fn write_filtered<W: consus_io::WriteAt>(
    sink: &mut W,
    offset: u64,
    chain: &FilterChain<'_>,
    compression: &Compression,
    buffers: &mut ChunkBuffers,
) -> Result<ChunkLocation> {
    let filter_mask = chain.encode(compression, buffers);
    sink.write_at(offset, &buffers.data)?;
    Ok(ChunkLocation {
        address: offset,
        size: buffers.data.len() as u64,
        filter_mask,
    })
}

/// Compute the uncompressed size of a chunk in bytes.
///
/// # Formula
///
/// `uncompressed_chunk_bytes = element_size × ∏ chunk_dims[i]`
///
/// # Arguments
///
/// - `chunk_dims`: the chunk shape dimensions.
/// - `element_size`: the size of one dataset element in bytes.
///
/// # Returns
///
/// The total byte count for one full (non-edge) chunk.
pub fn chunk_uncompressed_size(chunk_dims: &[usize], element_size: usize) -> usize {
    chunk_dims.iter().product::<usize>() * element_size
}

/// Compute the actual element count for an edge chunk that may be
/// smaller than the full chunk shape along one or more dimensions.
///
/// # Arguments
///
/// - `chunk_coord`: N-dimensional chunk coordinate in the chunk grid.
/// - `chunk_dims`: the chunk shape dimensions.
/// - `dataset_dims`: the current dataset shape dimensions.
///
/// # Returns
///
/// Per-dimension element counts for this specific chunk, clamped to
/// the dataset boundary.
///
/// # Invariant
///
/// For all `d`: `result[d] = min(chunk_dims[d], dataset_dims[d] - chunk_coord[d] * chunk_dims[d])`
#[cfg(feature = "alloc")]
pub fn edge_chunk_dims(
    chunk_coord: &[usize],
    chunk_dims: &[usize],
    dataset_dims: &[usize],
) -> Vec<usize> {
    let rank = chunk_dims.len();
    let mut dims = Vec::with_capacity(rank);
    for d in 0..rank {
        let chunk_start = chunk_coord[d] * chunk_dims[d];
        let remaining = dataset_dims[d].saturating_sub(chunk_start);
        dims.push(remaining.min(chunk_dims[d]));
    }
    dims
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_uncompressed_size_basic() {
        // 10×20 chunk of 4-byte elements → 800 bytes.
        assert_eq!(chunk_uncompressed_size(&[10, 20], 4), 800);
    }

    #[test]
    fn chunk_uncompressed_size_scalar() {
        // Scalar (0-D) chunk: product of empty slice = 1.
        assert_eq!(chunk_uncompressed_size(&[], 8), 8);
    }

    #[test]
    fn chunk_uncompressed_size_1d() {
        assert_eq!(chunk_uncompressed_size(&[256], 2), 512);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn edge_chunk_dims_interior() {
        // Interior chunk: fully within dataset bounds.
        let coord = &[1, 1];
        let chunk = &[10, 10];
        let dataset = &[100, 100];
        let result = edge_chunk_dims(coord, chunk, dataset);
        assert_eq!(result, vec![10, 10]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn edge_chunk_dims_boundary() {
        // Edge chunk: dataset dimension 25 with chunk size 10.
        // Chunk at coord 2: starts at 20, remaining = 5.
        let coord = &[2, 0];
        let chunk = &[10, 10];
        let dataset = &[25, 10];
        let result = edge_chunk_dims(coord, chunk, dataset);
        assert_eq!(result, vec![5, 10]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn edge_chunk_dims_past_boundary() {
        // Chunk coordinate past the dataset: remaining = 0.
        let coord = &[10];
        let chunk = &[10];
        let dataset = &[95];
        let result = edge_chunk_dims(coord, chunk, dataset);
        assert_eq!(result, vec![0]);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn edge_chunk_dims_exact_fit() {
        // Dataset is an exact multiple of chunk size.
        let coord = &[2];
        let chunk = &[10];
        let dataset = &[30];
        let result = edge_chunk_dims(coord, chunk, dataset);
        assert_eq!(result, vec![10]);
    }

    #[test]
    fn chunk_location_debug() {
        let loc = ChunkLocation {
            address: 4096,
            size: 512,
            filter_mask: 0,
        };
        let s = alloc::format!("{:?}", loc);
        assert!(s.contains("4096"));
        assert!(s.contains("512"));
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn tile_repeats_the_value_and_cuts_the_last_copy() {
        for value in [&[7u8][..], &[1, 2, 3], &[0, 0, 5, 0], &[0; 4]] {
            for length in [0, 1, 2, 3, 4, 10, 100, 16_384, 40_000] {
                let mut output = vec![0u8; length];
                tile(&mut output, value);
                let expected: Vec<u8> = value.iter().copied().cycle().take(length).collect();
                assert_eq!(output, expected, "{value:?} over {length} bytes");
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn read_chunk_no_filters() {
        use consus_io::MemCursor;
        let data = b"uncompressed chunk data";
        let cursor = MemCursor::from_bytes(data.to_vec());
        let loc = ChunkLocation {
            address: 0,
            size: data.len() as u64,
            filter_mask: 0,
        };
        let registry = consus_compression::DefaultCodecRegistry::new();
        let result = read_chunk_raw(&cursor, &loc, data.len(), &[], 1, &registry, None).unwrap();
        assert_eq!(result, data);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn write_chunk_no_filters() {
        use consus_io::MemCursor;
        let data = b"chunk payload";
        // Pre-allocate space.
        let mut cursor = MemCursor::from_bytes(vec![0u8; 256]);
        let registry = consus_compression::DefaultCodecRegistry::new();
        let loc = write_chunk_raw(&mut cursor, 0, data, &[], 1, &registry).unwrap();
        assert_eq!(loc.address, 0);
        assert_eq!(loc.size, data.len() as u64);
        assert_eq!(loc.filter_mask, 0);
        assert_eq!(&cursor.as_bytes()[..data.len()], data);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn write_read_roundtrip_with_fletcher32() {
        use consus_io::MemCursor;
        let data = b"round trip test data for checksumming";
        let mut cursor = MemCursor::from_bytes(vec![0u8; 256]);
        let registry = consus_compression::DefaultCodecRegistry::new();

        let loc = write_chunk_raw(&mut cursor, 0, data, &[3], 1, &registry).unwrap();
        assert_eq!(loc.filter_mask, 0);
        // On-disk size should be original + 4 checksum bytes.
        assert_eq!(loc.size, data.len() as u64 + 4);

        let result = read_chunk_raw(&cursor, &loc, data.len(), &[3], 1, &registry, None).unwrap();
        assert_eq!(result, data);
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn filter_mask_skips_filter() {
        use consus_io::MemCursor;
        let data = b"no filter applied";
        let cursor = MemCursor::from_bytes(data.to_vec());
        let loc = ChunkLocation {
            address: 0,
            size: data.len() as u64,
            filter_mask: 0x01, // bit 0 set → filter 0 not applied
        };
        let registry = consus_compression::DefaultCodecRegistry::new();
        // Even though filter_ids has deflate(1), the mask says it wasn't applied.
        let result = read_chunk_raw(&cursor, &loc, data.len(), &[1], 1, &registry, None).unwrap();
        assert_eq!(result, data);
    }
    /// read_chunk_raw returns fill-value-tiled buffer for undefined address.
    ///
    /// Invariant: UNDEFINED_ADDRESS causes early return without I/O;
    /// the buffer is tiled with the fill value pattern.
    /// Also verifies that None fill value yields all-zero buffer.
    #[cfg(feature = "alloc")]
    #[test]
    fn read_chunk_fill_value_for_undefined_address() {
        use consus_io::MemCursor;
        // address = u64::MAX is UNDEFINED_ADDRESS per constants.
        let loc = ChunkLocation {
            address: u64::MAX,
            size: 0,
            filter_mask: 0,
        };
        let registry = consus_compression::DefaultCodecRegistry::new();
        let empty_source = MemCursor::from_bytes(vec![]);

        // With fill_value = Some(&[0xFF, 0x00]): buffer tiled with pattern.
        let fv: &[u8] = &[0xFF, 0x00];
        let result = read_chunk_raw(&empty_source, &loc, 8, &[], 1, &registry, Some(fv)).unwrap();
        assert_eq!(
            result,
            vec![0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00],
            "fill pattern must tile across buffer"
        );

        // With fill_value = None: buffer is all zeros.
        let zeros = read_chunk_raw(&empty_source, &loc, 8, &[], 1, &registry, None).unwrap();
        assert_eq!(
            zeros,
            vec![0u8; 8],
            "none fill value must yield zero buffer"
        );
    }

    /// Independent oracle for the HDF5 shuffle permutation.
    ///
    /// Re-derived from the specification rather than from the implementation:
    /// for `m = len / t` whole elements, `output[j * m + i] = input[i * t + j]`,
    /// and the trailing `len - m * t` bytes are copied verbatim.
    #[cfg(feature = "alloc")]
    fn analytical_shuffle(data: &[u8], element_size: usize) -> Vec<u8> {
        let m = data.len() / element_size;
        let aligned = m * element_size;
        let mut out = vec![0u8; data.len()];
        for i in 0..m {
            for j in 0..element_size {
                out[j * m + i] = data[i * element_size + j];
            }
        }
        out[aligned..].copy_from_slice(&data[aligned..]);
        out
    }

    #[cfg(feature = "alloc")]
    fn ramp(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| u8::try_from(i % 251).expect("i % 251 < 256"))
            .collect()
    }

    /// Reading a shuffled chunk (filter ID 2) restores the original bytes for
    /// every element size, including buffers whose length is not a whole
    /// multiple of the element size.
    ///
    /// The oracle is the analytical permutation, not the implementation's own
    /// forward pass, so a pass-through reverse filter cannot satisfy it.
    #[cfg(feature = "alloc")]
    #[test]
    fn read_chunk_inverts_shuffle_over_element_sizes() {
        use consus_io::MemCursor;
        let registry = consus_compression::DefaultCodecRegistry::new();

        for element_size in [1usize, 2, 4, 8] {
            // A whole number of elements, plus a length that leaves a partial
            // trailing element (no remainder is possible at element_size 1).
            for len in [5 * element_size, 5 * element_size + element_size - 1] {
                let original = ramp(len);
                let on_disk = analytical_shuffle(&original, element_size);

                let cursor = MemCursor::from_bytes(on_disk.clone());
                let loc = ChunkLocation {
                    address: 0,
                    size: on_disk.len() as u64,
                    filter_mask: 0,
                };
                let restored =
                    read_chunk_raw(&cursor, &loc, len, &[2], element_size, &registry, None)
                        .expect("shuffled chunk must decode");

                assert_eq!(
                    restored, original,
                    "element_size {element_size}, len {len}: reverse shuffle must \
                     restore the interleaved byte layout"
                );
            }
        }
    }

    /// Writing with filter ID 2 lays the byte planes out on disk exactly as
    /// the analytical permutation prescribes, and reading them back is an
    /// involution.
    #[cfg(feature = "alloc")]
    #[test]
    fn write_chunk_applies_shuffle_byte_planes() {
        use consus_io::MemCursor;
        let registry = consus_compression::DefaultCodecRegistry::new();

        for element_size in [1usize, 2, 4, 8] {
            for len in [5 * element_size, 5 * element_size + element_size - 1] {
                let original = ramp(len);
                let mut cursor = MemCursor::from_bytes(vec![0u8; len]);
                let loc = write_chunk_raw(&mut cursor, 0, &original, &[2], element_size, &registry)
                    .expect("shuffled write must succeed");

                assert_eq!(loc.filter_mask, 0, "shuffle must not be skipped");
                assert_eq!(
                    &cursor.as_bytes()[..len],
                    analytical_shuffle(&original, element_size).as_slice(),
                    "element_size {element_size}, len {len}: on-disk bytes must be \
                     the byte-plane transpose"
                );

                let restored =
                    read_chunk_raw(&cursor, &loc, len, &[2], element_size, &registry, None)
                        .expect("shuffled chunk must decode");
                assert_eq!(restored, original, "shuffle write/read must round-trip");
            }
        }
    }
}
