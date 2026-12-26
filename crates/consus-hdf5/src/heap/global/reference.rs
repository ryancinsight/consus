//! Variable-length reference resolution.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use consus_core::{Error, Result};
use consus_io::ReadAt;

use crate::address::ParseContext;
#[cfg(feature = "alloc")]
use crate::constants::UNDEFINED_ADDRESS;
#[cfg(feature = "alloc")]
use crate::metered::Metered;

#[cfg(feature = "alloc")]
use super::collection::Collections;

/// A reference to an object of a global heap.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Reference<K> {
    /// Address of the collection.
    pub(crate) address: u64,
    /// Index in the collection.
    pub(crate) object: u16,
    /// What the value is for.
    pub(crate) key: K,
}

/// Bytes of an element of a variable-length type: the number of its elements
/// (4), the address of a collection (S), and the index of an object (4).
#[cfg(feature = "alloc")]
pub(crate) const fn element_size(ctx: &ParseContext) -> usize {
    4 + ctx.offset_bytes() + 4
}

/// The collection address and the object index in each element of `raw`, or
/// `None` for an empty value.
///
/// A value is empty if its length is 0 or its address is undefined.
#[cfg(feature = "alloc")]
pub(crate) fn elements<'a>(
    raw: &'a [u8],
    ctx: &'a ParseContext,
) -> impl Iterator<Item = Option<(u64, u32)>> + 'a {
    raw.chunks_exact(element_size(ctx)).map(|element| {
        let (length, rest) = element.split_at(4);
        let (address, index) = rest.split_at(ctx.offset_bytes());
        let address = ctx.read_offset(address);
        (address != UNDEFINED_ADDRESS && length != [0; 4]).then(|| {
            let index = [index[0], index[1], index[2], index[3]];
            (address, u32::from_le_bytes(index))
        })
    })
}

/// Find the objects of `references`, reading each collection once.
///
/// `visit` is called with one reference and its object, or `None` if the
/// collection does not have it, and with all references to a collection that
/// cannot be read. These are in their former order. An error that it returns
/// ends the search.
///
/// `fresh` is called with the size of each collection, less what an earlier one
/// covers.
///
/// The time is that of reading the collections and of `visit`. The reads count
/// against the limit of `source`, and so does an object that is visited again,
/// since its size in the file does not bound the copies of it.
#[cfg(feature = "alloc")]
pub(crate) fn read_objects<R: ReadAt, K>(
    source: &Metered<'_, R>,
    references: &mut [Reference<K>],
    ctx: &ParseContext,
    fresh: impl Fn(u64),
    mut visit: impl FnMut(&[Reference<K>], Result<Option<&[u8]>>) -> Result<()>,
) -> Result<()> {
    // The sort is stable, and fast for references that are in order already.
    references.sort_by_key(|reference| reference.address);
    let mut collections = Collections::new(source, ctx);
    for group in references.chunk_by(|a, b| a.address == b.address) {
        match collections.read(group[0].address) {
            Ok(bytes) => fresh(bytes),
            Err(error) => {
                visit(group, Err(error))?;
                continue;
            }
        }
        for reference in group {
            let object = match collections.find(reference.object) {
                Some(found) if found.again => {
                    source.charge(found.data.len()).map(|()| Some(found.data))
                }
                found => Ok(found.map(|found| found.data)),
            };
            visit(core::slice::from_ref(reference), object)?;
        }
    }
    Ok(())
}

/// Resolve variable-length data references from raw dataset bytes.
///
/// Each VL reference occupies `4 + offset_size + 4` bytes:
/// - 4-byte sequence length (u32 LE, number of elements in the VL object)
/// - `offset_size` bytes: file address of the GCOL collection
/// - 4-byte object index (u32 LE, 1-based)
///
/// The resolver groups references by collection address, reads each global
/// heap collection once, and copies each referenced object into the returned
/// value at its original element position.
///
/// A reference with the undefined address or length 0 is an empty value.
///
/// ## Errors
///
/// The error is that of the first element that has one:
///
/// - [`Error::InvalidFormat`] if `raw_data.len()` is not a multiple of `ref_size`.
/// - [`Error::InvalidFormat`] if `object_index` does not fit in `u16`.
/// - [`Error::InvalidFormat`] if the heap object is absent from the collection.
/// - [`Error::InvalidFormat`] if a collection is malformed.
/// - [`Error::ResourceLimit`] if a collection is over the byte budget, or if more
///   than four times the budget are copied and read again: objects that several
///   elements refer to, and what several collections cover. The size of valid
///   data has no other limit.
/// - I/O errors propagated from the source.
#[cfg(feature = "alloc")]
pub fn resolve_vl_references<R: ReadAt>(
    source: &R,
    raw_data: &[u8],
    context: &ParseContext,
) -> Result<Vec<Vec<u8>>> {
    let reference_size = element_size(context);
    if !raw_data.len().is_multiple_of(reference_size) {
        return Err(Error::InvalidFormat {
            message: alloc::format!(
                "VL raw data length {} is not a multiple of ref_size {} (offset_size={})",
                raw_data.len(),
                reference_size,
                context.offset_bytes(),
            ),
        });
    }

    let element_count = raw_data.len() / reference_size;
    let declared = u64::try_from(element_count).map_err(|_| Error::Overflow)?;
    let mut values = context
        .budget
        .vec_with_capacity::<Vec<u8>>(declared, "variable-length reference count")?;
    values.resize_with(element_count, Vec::new);
    let mut references = context
        .budget
        .vec_with_capacity::<Reference<usize>>(declared, "variable-length reference metadata")?;

    let mut failure: Option<(usize, Error)> = None;
    for (key, element) in elements(raw_data, context).enumerate() {
        let Some((address, index)) = element else {
            continue;
        };
        let Ok(object) = u16::try_from(index) else {
            // Earlier references may still fail during collection lookup.
            // Keep this error as an upper bound on the failing element and
            // avoid collecting references that cannot change the result.
            failure = Some((
                key,
                Error::InvalidFormat {
                    message: alloc::format!(
                        "VL object index {index} exceeds u16::MAX at element {key} (heap addr \
                         {address})"
                    ),
                },
            ));
            break;
        };
        references.push(Reference {
            address,
            object,
            key,
        });
    }

    // Only what is read in vain or twice stays counted.
    let source = Metered::new(source, &context.budget, "repeated variable-length values");
    read_objects(
        &source,
        &mut references,
        context,
        |bytes| source.credit(bytes),
        |references, object| {
            // The first of several references has the earliest element.
            let Reference {
                address,
                object: index,
                key,
            } = references[0];
            let error = match object {
                Ok(Some(data)) => {
                    values[key] = Vec::from(data);
                    return Ok(());
                }
                // An earlier element has another error.
                _ if failure
                    .as_ref()
                    .is_some_and(|(earliest, _)| *earliest <= key) =>
                {
                    return Ok(());
                }
                Ok(None) => Error::InvalidFormat {
                    message: alloc::format!(
                        "VL object index {index} not found in heap collection at address \
                         {address} (element {key})"
                    ),
                },
                Err(error) => error,
            };
            failure = Some((key, error));
            Ok(())
        },
    )?;

    match failure {
        Some((_, error)) => Err(error),
        None => Ok(values),
    }
}
