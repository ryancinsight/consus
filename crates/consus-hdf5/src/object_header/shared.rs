//! Shared header messages.
//!
//! A message whose flags have bit 1 set does not hold its content. It refers to
//! a committed datatype, which is an object of its own, or to the heap of an
//! index of shared messages (SOHM), which a file has if its creator asked for it
//! (`H5Pset_shared_mesg_nindexes`).
//!
//! | Version | Reference |
//! |---------|-----------|
//! | 1 | version(1) unused(1) reserved(6) name offset(L) object header address(S) |
//! | 2 | version(1) unused(1) object header address(S) |
//! | 3 | version(1) type(1), then a heap ID(8) for type 1 or an object header address(S) |
//!
//! The specification does not have the name offset of version 1. That version
//! stores a symbol table entry, which starts with it, and `H5O__shared_decode`
//! of libhdf5 skips it.
//!
//! The superblock extension leads to the table with the indexes:
//!
//! ```text
//! message 0x000F  version(1) table(S) indexes(1)
//! SMTB            one entry per index, checksum(4)
//! entry           version(1) index type(1) message types(2) smallest size(4)
//!                 list and tree limits(2 each) messages(2) index(S) heap(S)
//! ```
//!
//! A reader needs the heap only. The list or B-tree of an index is for a writer,
//! which looks for a message that is already there.

use super::{HeaderMessage, ObjectHeader, message_types};
use crate::{
    address::ParseContext,
    block::{CHECKSUM, verify},
    constants::UNDEFINED_ADDRESS,
    file::reader::{find_message, read_unresolved_header},
    heap::fractal::{HeapObjects, Object},
    metered::Metered,
    superblock,
};
use alloc::{format, vec::Vec};
use byteorder::{ByteOrder, LittleEndian};
use consus_core::{Error, Result};
use consus_io::ReadAt;

/// Message flag: the message is a reference.
pub(crate) const SHARED: u8 = 0x02;

/// Messages that can be shared and describe a dataset or its elements.
pub(crate) const DATASET_MESSAGES: [u16; 5] = [
    message_types::DATASPACE,
    message_types::DATATYPE,
    message_types::FILL_VALUE_OLD,
    message_types::FILL_VALUE,
    message_types::FILTER_PIPELINE,
];

/// All messages that can be shared.
pub(crate) const SHARABLE_MESSAGES: [u16; 6] = [
    message_types::DATASPACE,
    message_types::DATATYPE,
    message_types::FILL_VALUE_OLD,
    message_types::FILL_VALUE,
    message_types::FILTER_PIPELINE,
    message_types::ATTRIBUTE,
];

const TABLE_SIGNATURE: [u8; 4] = *b"SMTB";

/// Bytes of a heap ID in a reference.
const HEAP_ID: usize = 8;

/// Where the content of a shared message is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reference {
    /// In the message of the same type of the object header at this address.
    Object(u64),
    /// In the shared message heap for this type.
    Heap([u8; HEAP_ID]),
}

impl Reference {
    pub(crate) fn parse(data: &[u8], ctx: &ParseContext) -> Result<Self> {
        /// Type of a version 3 reference to the heap. libhdf5 takes every other
        /// type for an object header address.
        const IN_HEAP: u8 = 1;

        let truncated = || Error::InvalidFormat {
            message: "shared message reference truncated".into(),
        };
        let &[version, kind, ref body @ ..] = data else {
            return Err(truncated());
        };
        let skipped = match version {
            1 => 6 + ctx.length_bytes(),
            2 => 0,
            3 if kind == IN_HEAP => {
                let id = body.first_chunk().ok_or_else(truncated)?;
                return Ok(Self::Heap(*id));
            }
            3 => 0,
            _ => {
                return Err(Error::InvalidFormat {
                    message: format!("unsupported shared message version: {version}"),
                });
            }
        };
        let address = body
            .get(skipped..skipped + ctx.offset_bytes())
            .ok_or_else(truncated)?;
        match ctx.read_offset(address) {
            UNDEFINED_ADDRESS => Err(Error::InvalidFormat {
                message: "shared message at the undefined address".into(),
            }),
            address => Ok(Self::Object(address)),
        }
    }
}

/// An index of shared messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Index {
    /// Bit `t` is set for messages of type `t`.
    types: u16,
    /// Address of the heap, which may be undefined.
    heap: u64,
}

impl Index {
    /// The heap with the messages of type `kind`.
    pub(crate) fn heap_for(indexes: &[Self], kind: u16) -> Result<(usize, u64)> {
        // Both fill value messages are in the index for the newer one.
        let kind = match kind {
            message_types::FILL_VALUE_OLD => message_types::FILL_VALUE,
            kind => kind,
        };
        let bit = 1u16.checked_shl(u32::from(kind)).unwrap_or(0);
        indexes
            .iter()
            .position(|index| index.types & bit != 0)
            .map(|position| (position, indexes[position].heap))
            .filter(|&(_, heap)| heap != UNDEFINED_ADDRESS)
            .ok_or_else(|| Error::InvalidFormat {
                message: format!("no shared message heap for messages of type {kind:#06x}"),
            })
    }

    /// The address and size of the table, from the superblock extension.
    pub(crate) fn table(extension: &ObjectHeader, ctx: &ParseContext) -> Result<(u64, usize)> {
        let invalid = |message: &str| Error::InvalidFormat {
            message: message.into(),
        };
        let message = find_message(extension, message_types::SHARED_MSG_TABLE)
            .ok_or_else(|| invalid("shared message in a file without a table of them"))?;
        match message.data.split_first() {
            Some((0, body)) if body.len() > ctx.offset_bytes() => {
                let count = usize::from(body[ctx.offset_bytes()]);
                let size = TABLE_SIGNATURE.len() + count * Self::size(ctx) + CHECKSUM;
                Ok((ctx.read_offset(body), size))
            }
            _ => Err(invalid("invalid shared message table message")),
        }
    }

    /// Decode the bytes of the table.
    pub(crate) fn decode_table(bytes: &[u8], ctx: &ParseContext) -> Result<Vec<Self>> {
        let content = verify(bytes, TABLE_SIGNATURE)?;
        let (signature, entries) = content.split_at(TABLE_SIGNATURE.len());
        let entries = entries.chunks_exact(Self::size(ctx));
        if signature != TABLE_SIGNATURE || entries.clone().any(|entry| entry[0] != 0) {
            return Err(Error::InvalidFormat {
                message: "expected a shared message table with indexes of version 0".into(),
            });
        }
        Ok(entries
            .map(|entry| Self {
                types: LittleEndian::read_u16(&entry[2..]),
                heap: ctx.read_offset(&entry[14 + ctx.offset_bytes()..]),
            })
            .collect())
    }

    const fn size(ctx: &ParseContext) -> usize {
        14 + 2 * ctx.offset_bytes()
    }
}

/// The content of the message of type `kind` in an object header that a
/// reference names.
pub(crate) fn referenced(header: &ObjectHeader, kind: u16, address: u64) -> Result<&[u8]> {
    find_message(header, kind)
        .ok_or_else(|| Error::InvalidFormat {
            message: format!(
                "shared message of type {kind:#06x} refers to the object at {address:#x}, which \
                 has none"
            ),
        })?
        .body()
}

/// Follows references. All that it reads counts against the limit of `source`.
pub(crate) struct SharedMessages<'a, R> {
    source: &'a Metered<'a, R>,
    ctx: &'a ParseContext,
    indexes: Option<Vec<Index>>,
    /// The heap of each index that was used.
    heaps: Vec<(usize, HeapObjects<'a, R>)>,
    /// The last reference with its content. Many attributes of an object often
    /// have the same datatype.
    last: Option<Resolved>,
}

struct Resolved {
    kind: u16,
    reference: Vec<u8>,
    content: Vec<u8>,
}

impl<'a, R: ReadAt> SharedMessages<'a, R> {
    pub(crate) const fn new(source: &'a Metered<'a, R>, ctx: &'a ParseContext) -> Self {
        Self {
            source,
            ctx,
            indexes: None,
            heaps: Vec::new(),
            last: None,
        }
    }

    /// The content of a message of type `kind` with the bytes `reference`.
    pub(crate) fn resolve(&mut self, kind: u16, reference: &[u8]) -> Result<Vec<u8>> {
        if let Some(last) = &self.last
            && last.kind == kind
            && last.reference == reference
        {
            self.source.charge(last.content.len())?;
            return Ok(last.content.clone());
        }
        let content = match Reference::parse(reference, self.ctx)? {
            Reference::Heap(id) => self.heap(kind)?.read(&id, 0)?,
            Reference::Object(address) => {
                let header = read_unresolved_header(self.source, address, self.ctx)?;
                referenced(&header, kind, address)?.to_vec()
            }
        };
        self.last = Some(Resolved {
            kind,
            reference: reference.to_vec(),
            content: content.clone(),
        });
        Ok(content)
    }

    /// The attribute message with the bytes `reference`, or its start as
    /// [`HeapObjects::read_or_start`] says.
    pub(crate) fn attribute(&mut self, reference: &[u8], cost: usize, most: u64) -> Result<Object> {
        const KIND: u16 = message_types::ATTRIBUTE;

        match Reference::parse(reference, self.ctx)? {
            Reference::Heap(id) => self.heap(KIND)?.read_or_start(&id, cost, most),
            Reference::Object(_) => self.resolve(KIND, reference).map(Object::whole),
        }
    }

    /// The heap with the shared messages of type `kind`.
    pub(crate) fn heap(&mut self, kind: u16) -> Result<&mut HeapObjects<'a, R>> {
        let indexes = match &self.indexes {
            Some(indexes) => indexes,
            None => self.indexes.insert(read_indexes(self.source, self.ctx)?),
        };
        let (index, address) = Index::heap_for(indexes, kind)?;
        let position = match self.heaps.iter().position(|(open, _)| *open == index) {
            Some(position) => position,
            None => {
                let heap = HeapObjects::open(self.source, address, self.ctx)?;
                self.heaps.push((index, heap));
                self.heaps.len() - 1
            }
        };
        Ok(&mut self.heaps[position].1)
    }
}

/// Read the table of indexes that the superblock extension names.
///
/// Addresses count from the superblock, so it is at address 0.
fn read_indexes<R: ReadAt>(source: &R, ctx: &ParseContext) -> Result<Vec<Index>> {
    let extension = superblock::extension_address(source, ctx)?;
    let extension = read_unresolved_header(source, extension, ctx)?;
    let (address, size) = Index::table(&extension, ctx)?;
    let mut table = alloc::vec![0; size];
    source.read_at(address, &mut table)?;
    Index::decode_table(&table, ctx)
}

/// The messages in `header` that are references and have a type in `kinds`.
pub(crate) fn references<'h>(
    header: &'h ObjectHeader,
    kinds: &'h [u16],
) -> impl Iterator<Item = (usize, &'h HeaderMessage)> {
    header
        .messages
        .iter()
        .enumerate()
        .filter(|(_, message)| message.is_shared() && kinds.contains(&message.message_type))
}

/// Put the content of the shared messages of the types in `kinds` in place of
/// the references.
pub(crate) fn resolve<R: ReadAt>(
    source: &R,
    header: &mut ObjectHeader,
    kinds: &[u16],
    ctx: &ParseContext,
) -> Result<()> {
    if references(header, kinds).next().is_none() {
        return Ok(());
    }
    let source = Metered::new(source, &ctx.budget, "shared message bytes");
    let mut shared = SharedMessages::new(&source, ctx);
    let contents = references(header, kinds)
        .map(|(position, message)| {
            Ok((
                position,
                shared.resolve(message.message_type, &message.data)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    for (position, content) in contents {
        header.messages[position].set_content(content)?;
    }
    Ok(())
}
