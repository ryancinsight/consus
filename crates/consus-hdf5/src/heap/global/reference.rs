//! Variable-length reference resolution.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use consus_core::{Error, Result};
use consus_io::ReadAt;

use crate::address::ParseContext;

#[cfg(feature = "alloc")]
use super::collection::GlobalHeapCollection;

#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
struct PendingReference {
    address: u64,
    output: usize,
    object: u16,
}

/// Raw on-disk fields of one variable-length reference, before resolution.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
struct ReferenceFields {
    sequence_length: u32,
    collection_address: u64,
    object_index: u32,
}

/// Parsed global-heap collection retained so each referenced object is read once.
#[cfg(feature = "alloc")]
struct CollectionSlot {
    address: u64,
    collection: GlobalHeapCollection,
}

/// Contiguous byte spans for a list of variable-length elements.
///
/// Replaces per-element heap allocation: all element payloads live in one
/// `data` buffer, and `offsets` (length `element_count + 1`) delimits them.
/// Element `i` is `data[offsets[i]..offsets[i + 1]]`; empty elements have
/// `offsets[i] == offsets[i + 1]`, and original element order is preserved.
#[cfg(feature = "alloc")]
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ByteSpans {
    /// Single contiguous payload buffer holding every element's bytes.
    pub data: Vec<u8>,
    /// Span boundaries; `offsets.len() == element_count + 1`, `offsets[0] == 0`,
    /// final entry equals `data.len()`, monotonic non-decreasing.
    pub offsets: Vec<usize>,
}

#[cfg(feature = "alloc")]
impl ByteSpans {
    /// Iterate element payloads in original order as borrowed byte slices.
    pub fn iter(&self) -> impl Iterator<Item = &[u8]> + '_ {
        self.offsets
            .windows(2)
            .filter_map(move |window| match window {
                [start, end] => self.data.get(*start..*end),
                _ => None,
            })
    }
}

/// Resolve variable-length data references from raw dataset bytes.
///
/// Each VL reference occupies `4 + offset_size + 4` bytes:
/// - 4-byte sequence length (u32 LE, number of elements in the VL object)
/// - `offset_size` bytes: file address of the GCOL collection
/// - 4-byte object index (u32 LE, 1-based)
///
/// The resolver groups references by collection address, parses each global
/// heap collection once, and returns every referenced object as a span in the
/// returned [`ByteSpans`] at its original element position. Element ordering
/// and error semantics are unchanged from the per-element form; output is a
/// single contiguous payload plus an offset table.
///
/// ## Undefined Address Sentinel
///
/// The sentinel is offset-size-dependent: all bits set within the
/// `offset_bytes`-wide address field.
///
/// | offset_bytes | sentinel value |
/// |---|---|
/// | 4 | `0xFFFF_FFFF` |
/// | 8 | `0xFFFF_FFFF_FFFF_FFFF` |
///
/// This matches the HDF5 specification and the `UNDEFINED_ADDRESS` constant
/// for 8-byte offset files.
///
/// ## Errors
///
/// - [`Error::InvalidFormat`] if `raw_data.len()` is not a multiple of `ref_size`.
/// - [`Error::InvalidFormat`] if `object_index` does not fit in `u16`.
/// - [`Error::InvalidFormat`] if the heap object is absent from the collection.
/// - Propagates I/O and format errors from [`GlobalHeapCollection::parse`].
#[cfg(feature = "alloc")]
pub fn resolve_vl_references<R: ReadAt>(
    source: &R,
    raw_data: &[u8],
    context: &ParseContext,
) -> Result<ByteSpans> {
    let offset_bytes = context.offset_bytes();
    let reference_size = 4 + offset_bytes + 4;

    if !raw_data.len().is_multiple_of(reference_size) {
        return Err(Error::InvalidFormat {
            message: alloc::format!(
                "VL raw data length {} is not a multiple of ref_size {} (offset_size={})",
                raw_data.len(),
                reference_size,
                offset_bytes,
            ),
        });
    }

    let element_count = raw_data.len() / reference_size;
    let element_count_u64 = u64::try_from(element_count).map_err(|_| Error::Overflow)?;

    // `element_count` per-element slots, then `element_count + 1` offsets;
    // order and reserved shapes match the element-list form.
    context.budget.checked_elements(
        element_count_u64,
        core::mem::size_of::<usize>(),
        "variable-length reference count",
    )?;
    let offsets_len = element_count.checked_add(1).ok_or(Error::Overflow)?;
    let mut offsets = context.budget.vec_with_capacity::<usize>(
        u64::try_from(offsets_len).map_err(|_| Error::Overflow)?,
        "variable-length reference offsets",
    )?;
    offsets.resize(offsets_len, 0);
    let mut pending = context.budget.vec_with_capacity::<PendingReference>(
        element_count_u64,
        "variable-length reference metadata",
    )?;

    let mut failure: Option<(usize, Error)> = None;
    for (output_index, chunk) in raw_data.chunks_exact(reference_size).enumerate() {
        let fields = read_reference_fields(chunk, offset_bytes, context);

        if !fields.is_populated(offset_bytes) {
            continue;
        }

        let Ok(object_index) = u16::try_from(fields.object_index) else {
            // Earlier references may still fail during collection lookup.
            // Keep this error as an upper bound on the failing element and
            // avoid collecting references that cannot change the result.
            failure = Some((
                output_index,
                Error::InvalidFormat {
                    message: alloc::format!(
                        "VL object index {} exceeds u16::MAX at element {} (heap addr {})",
                        fields.object_index,
                        output_index,
                        fields.collection_address,
                    ),
                },
            ));
            break;
        };

        pending.push(PendingReference {
            address: fields.collection_address,
            output: output_index,
            object: object_index,
        });
    }

    pending.sort_by_key(|reference| reference.address);

    // Pass 1 (collection order): parse each collection once, compute each
    // element's output length, record failures. No output payload yet.
    let mut collections: Vec<CollectionSlot> = Vec::new();
    let mut pending_offset = 0_usize;
    while pending_offset < pending.len() {
        let collection_address = pending.get(pending_offset).ok_or(Error::Overflow)?.address;
        let mut group_end = pending_offset.checked_add(1).ok_or(Error::Overflow)?;
        while pending
            .get(group_end)
            .is_some_and(|reference| reference.address == collection_address)
        {
            group_end = group_end.checked_add(1).ok_or(Error::Overflow)?;
        }

        let references = pending
            .get(pending_offset..group_end)
            .ok_or(Error::Overflow)?;
        match GlobalHeapCollection::parse(source, collection_address, context) {
            Ok(collection) => {
                for reference in references {
                    match collection.get_data(reference.object) {
                        Some(data) => {
                            let output_slot =
                                reference.output.checked_add(1).ok_or(Error::Overflow)?;
                            *offsets.get_mut(output_slot).ok_or(Error::Overflow)? = data.len();
                        }
                        None => {
                            let error = Error::InvalidFormat {
                                message: alloc::format!(
                                    "VL object index {} not found in heap collection at address {} (element {})",
                                    reference.object,
                                    collection_address,
                                    reference.output,
                                ),
                            };
                            record_failure(&mut failure, reference.output, error);
                        }
                    }
                }
                collections.push(CollectionSlot {
                    address: collection_address,
                    collection,
                });
            }
            Err(error) => {
                let first_output = references
                    .iter()
                    .map(|reference| reference.output)
                    .min()
                    .ok_or(Error::Overflow)?;
                record_failure(&mut failure, first_output, error);
            }
        }
        pending_offset = group_end;
    }

    if let Some((_, error)) = failure {
        return Err(error);
    }

    // Prefix-sum lengths into output-order span boundaries; total payload size.
    let mut total_len: usize = 0;
    for output in 0..element_count {
        let output_slot = output.checked_add(1).ok_or(Error::Overflow)?;
        let length = offsets.get(output_slot).copied().ok_or(Error::Overflow)?;
        total_len = total_len.checked_add(length).ok_or(Error::Overflow)?;
        *offsets.get_mut(output_slot).ok_or(Error::Overflow)? = total_len;
    }

    // Pass 2 (element order): one payload allocation, no per-element vectors.
    let mut data: Vec<u8> = Vec::with_capacity(total_len);
    for chunk in raw_data.chunks_exact(reference_size) {
        let fields = read_reference_fields(chunk, offset_bytes, context);

        if !fields.is_populated(offset_bytes) {
            continue;
        }

        let Ok(object_index) = u16::try_from(fields.object_index) else {
            // Unreachable: pass 1 already rejected oversized object indices.
            continue;
        };

        if let Some(collection) = find_collection(&collections, fields.collection_address)
            && let Some(bytes) = collection.get_data(object_index)
        {
            data.extend_from_slice(bytes);
        }
    }

    Ok(ByteSpans { data, offsets })
}

/// Read the raw fields of one fixed-width variable-length reference.
#[cfg(feature = "alloc")]
fn read_reference_fields(
    chunk: &[u8],
    offset_bytes: usize,
    context: &ParseContext,
) -> ReferenceFields {
    let sequence_length = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    let collection_address = context.read_offset(&chunk[4..]);
    let object_index_offset = 4 + offset_bytes;
    let object_index = u32::from_le_bytes([
        chunk[object_index_offset],
        chunk[object_index_offset + 1],
        chunk[object_index_offset + 2],
        chunk[object_index_offset + 3],
    ]);
    ReferenceFields {
        sequence_length,
        collection_address,
        object_index,
    }
}

#[cfg(feature = "alloc")]
impl ReferenceFields {
    /// A reference contributes an element only when it points at a real object.
    fn is_populated(&self, offset_bytes: usize) -> bool {
        self.collection_address != undefined_address(offset_bytes) && self.sequence_length != 0
    }
}

/// Find a parsed collection by file address.
#[cfg(feature = "alloc")]
fn find_collection(collections: &[CollectionSlot], address: u64) -> Option<&GlobalHeapCollection> {
    collections
        .iter()
        .find(|slot| slot.address == address)
        .map(|slot| &slot.collection)
}

/// Keep the failure belonging to the earliest element, matching element-order
/// resolution: the first invalid reference reports its own error.
#[cfg(feature = "alloc")]
fn record_failure(failure: &mut Option<(usize, Error)>, output: usize, error: Error) {
    match failure {
        Some((earliest, _)) if *earliest <= output => {}
        _ => *failure = Some((output, error)),
    }
}

#[cfg(feature = "alloc")]
const fn undefined_address(offset_bytes: usize) -> u64 {
    if offset_bytes == 8 {
        u64::MAX
    } else {
        (1_u64 << (offset_bytes * 8)).wrapping_sub(1)
    }
}
