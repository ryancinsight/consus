#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};
#[cfg(feature = "alloc")]
use core::ops::Range;

use consus_core::{Error, Result};
use consus_io::ReadAt;

use crate::address::ParseContext;

/// Global heap collection signature.
pub const GLOBAL_HEAP_SIGNATURE: [u8; 4] = *b"GCOL";

/// A single object within a global heap collection.
#[derive(Debug, Clone)]
pub struct GlobalHeapObject {
    /// Object index (1-based; 0 is the free-space marker).
    pub index: u16,
    /// Reference count.
    pub reference_count: u32,
    /// Object data.
    #[cfg(feature = "alloc")]
    pub data: Vec<u8>,
}

/// Bytes of the header of a collection, and of an object in it.
///
/// Both are 8 bytes and a length, and libhdf5 aligns what follows to 8 bytes
/// (`H5HG_SIZEOF_HDR` and `H5HG_SIZEOF_OBJHDR`). The padding is only there with
/// lengths of 2 or 4 bytes.
#[cfg(feature = "alloc")]
const fn padded_header(ctx: &ParseContext) -> usize {
    (8 + ctx.length_bytes()).next_multiple_of(8)
}

/// A parsed global heap collection.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct GlobalHeapCollection {
    /// Total collection size in bytes (including header).
    pub collection_size: u64,
    /// Objects in the collection (index 0 / free-space marker excluded).
    pub objects: Vec<GlobalHeapObject>,
}

#[cfg(feature = "alloc")]
impl GlobalHeapCollection {
    /// Parse a global heap collection from the given file address.
    ///
    /// Reads the collection header, validates the signature and version,
    /// then iterates over heap objects until index 0 (free-space marker)
    /// is encountered or the collection size is exhausted.
    ///
    /// ## Arguments
    ///
    /// - `source`: positioned I/O source.
    /// - `address`: file offset of the collection header.
    /// - `ctx`: parsing context (offset/length sizes from superblock).
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`] if the signature is not "GCOL".
    /// - [`Error::InvalidFormat`] if the version is not 1.
    /// - [`Error::InvalidFormat`] if the collection is truncated.
    pub fn parse<R: ReadAt>(source: &R, address: u64, ctx: &ParseContext) -> Result<Self> {
        let mut body = Vec::new();
        let collection_size = read_header(source, address, ctx)?;
        let size = read_body(source, address, collection_size, ctx, &mut body)?;
        let body = &body[..size];
        let mut objects = Vec::new();
        for_each_object(body, ctx, |index, reference_count, data| {
            objects.push(GlobalHeapObject {
                index,
                reference_count: u32::from(reference_count),
                data: Vec::from(&body[data]),
            });
        })?;
        Ok(Self {
            collection_size,
            objects,
        })
    }

    /// Look up an object by its 1-based index.
    ///
    /// Returns `None` if no object with the given index exists.
    pub fn get(&self, index: u16) -> Option<&GlobalHeapObject> {
        self.objects.iter().find(|o| o.index == index)
    }

    /// Look up an object's data by its 1-based index.
    ///
    /// Returns `None` if no object with the given index exists.
    pub fn get_data(&self, index: u16) -> Option<&[u8]> {
        self.get(index).map(|o| o.data.as_slice())
    }
}

/// Read the size of the collection at `address`.
#[cfg(feature = "alloc")]
fn read_header<R: ReadAt>(source: &R, address: u64, ctx: &ParseContext) -> Result<u64> {
    // Header: signature(4) + version(1) + reserved(3) + collection_size(L),
    // padded like the objects.
    let mut header_buf = vec![0u8; padded_header(ctx)];
    source.read_at(address, &mut header_buf)?;

    if header_buf[0..4] != GLOBAL_HEAP_SIGNATURE {
        return Err(Error::InvalidFormat {
            message: String::from("invalid global heap collection signature"),
        });
    }
    let version = header_buf[4];
    if version != 1 {
        return Err(Error::InvalidFormat {
            message: alloc::format!("unsupported global heap version: {version}, expected 1"),
        });
    }
    Ok(ctx.read_length(&header_buf[8..]))
}

/// Read what follows the header of a collection to the start of `buffer`, and
/// return how many bytes these are.
///
/// The buffer grows to the largest collection that was read into it.
#[cfg(feature = "alloc")]
fn read_body<R: ReadAt>(
    source: &R,
    address: u64,
    collection_size: u64,
    ctx: &ParseContext,
    buffer: &mut Vec<u8>,
) -> Result<usize> {
    let header_size = padded_header(ctx);
    let body_size = ctx
        .budget
        .checked_bytes(collection_size, "global heap collection size")?
        .checked_sub(header_size)
        .ok_or_else(|| Error::InvalidFormat {
            message: alloc::format!(
                "global heap collection size {collection_size} is smaller than its \
                 {header_size}-byte header"
            ),
        })?;
    if buffer.len() < body_size {
        // At least twice the size, so that many growing collections do not zero
        // the buffer each time.
        let size = body_size.max(
            buffer
                .len()
                .saturating_mul(2)
                .min(ctx.budget.max_alloc_bytes),
        );
        *buffer = ctx
            .budget
            .zeroed(size as u64, "global heap collection body")?;
    }
    if body_size > 0 {
        let body_address = address
            .checked_add(header_size as u64)
            .ok_or(Error::Overflow)?;
        source.read_at(body_address, &mut buffer[..body_size])?;
    }
    Ok(body_size)
}

/// Call `visit` with the index, the reference count, and the place in `body` of
/// each object, up to the free space.
#[cfg(feature = "alloc")]
fn for_each_object(
    body: &[u8],
    ctx: &ParseContext,
    mut visit: impl FnMut(u16, u16, Range<usize>),
) -> Result<()> {
    // Object header: index(2) + ref_count(2) + reserved(4) + size(L), padded.
    let header_size = padded_header(ctx);
    let mut cursor = 0usize;
    while let Some(header) = body.get(cursor..).and_then(|rest| rest.get(..header_size)) {
        let index = u16::from_le_bytes([header[0], header[1]]);
        // Index 0 marks end of objects (free-space marker)
        if index == 0 {
            break;
        }
        let reference_count = u16::from_le_bytes([header[2], header[3]]);
        let size = ctx
            .budget
            .checked_bytes(ctx.read_length(&header[8..]), "global heap object size")?;
        let start = cursor + header_size;
        let end = start
            .checked_add(size)
            .filter(|&end| end <= body.len())
            .ok_or_else(|| Error::InvalidFormat {
                message: alloc::format!(
                    "global heap object {index} truncated: need {size} bytes at offset {start}, \
                     have {}",
                    body.len()
                ),
            })?;
        visit(index, reference_count, start..end);
        // Data is padded to 8 bytes.
        cursor = start
            .checked_add(size.checked_next_multiple_of(8).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
    }
    Ok(())
}

/// Reads collections one after another, and finds objects in the last one.
///
/// Both take constant time for each object and for each search. The buffers are
/// kept between collections.
#[cfg(feature = "alloc")]
pub(super) struct Collections<'a, R> {
    source: &'a R,
    ctx: &'a ParseContext,
    body: Vec<u8>,
    /// By index. An entry may be from an earlier collection, so that reading one
    /// does not take time for the highest index of all.
    objects: Vec<Place>,
    /// Number of the last collection, from 1.
    current: usize,
    /// End of the last collection in the file.
    end: u64,
}

/// Where an object is.
#[cfg(feature = "alloc")]
#[derive(Clone, Default)]
struct Place {
    /// Number of the collection, or 0.
    collection: usize,
    data: Range<usize>,
    /// Whether the object was asked for.
    used: bool,
}

/// An object in the last collection.
#[cfg(feature = "alloc")]
pub(super) struct Found<'a> {
    pub(super) data: &'a [u8],
    /// Whether this is not the first time.
    pub(super) again: bool,
}

#[cfg(feature = "alloc")]
impl<'a, R: ReadAt> Collections<'a, R> {
    pub(super) const fn new(source: &'a R, ctx: &'a ParseContext) -> Self {
        Self {
            source,
            ctx,
            body: Vec::new(),
            objects: Vec::new(),
            current: 0,
            end: 0,
        }
    }

    /// Read the collection at `address`, which is higher than for the last call.
    ///
    /// Collections do not overlap. If they could, a small file would have many
    /// large ones.
    pub(super) fn read(&mut self, address: u64) -> Result<()> {
        self.current += 1;
        if address < self.end {
            return Err(Error::InvalidFormat {
                message: alloc::format!(
                    "global heap collection at {address:#x} overlaps one that ends at {:#x}",
                    self.end
                ),
            });
        }
        let size = read_header(self.source, address, self.ctx)?;
        self.end = address.saturating_add(size);
        let size = read_body(self.source, address, size, self.ctx, &mut self.body)?;
        let (objects, current) = (&mut self.objects, self.current);
        for_each_object(&self.body[..size], self.ctx, |index, _, data| {
            let index = usize::from(index);
            if objects.len() <= index {
                objects.resize(index + 1, Place::default());
            }
            // The first object with an index counts, as in `GlobalHeapCollection::get`.
            if objects[index].collection != current {
                objects[index] = Place {
                    collection: current,
                    data,
                    used: false,
                };
            }
        })
    }

    /// The object with this index in the last collection.
    pub(super) fn find(&mut self, index: u16) -> Option<Found<'_>> {
        let place = self
            .objects
            .get_mut(usize::from(index))
            .filter(|place| place.collection == self.current)?;
        let again = core::mem::replace(&mut place.used, true);
        Some(Found {
            data: &self.body[place.data.clone()],
            again,
        })
    }
}
