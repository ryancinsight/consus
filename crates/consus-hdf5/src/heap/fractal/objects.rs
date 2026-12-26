//! Reads of objects by heap ID.

use super::{FractalHeapHeader, huge, ids::ObjectId, table::DoublingTable};
use crate::{
    address::ParseContext, btree::v2::BTreeV2Header, constants::UNDEFINED_ADDRESS, metered::Metered,
};
use alloc::{collections::BTreeMap, format, vec::Vec};
use consus_core::{Error, Result};
use consus_io::ReadAt;

/// Signature of an indirect block.
const INDIRECT_BLOCK_SIGNATURE: [u8; 4] = *b"FHIB";

/// Bytes of the signature and version of a block.
const BLOCK_PREFIX: usize = 5;

/// What a managed object is called in an error.
const MANAGED: &str = "fractal heap managed object";

/// The objects of one fractal heap.
///
/// It keeps the indirect blocks and the header of the index of huge objects, so
/// a list of IDs costs about one read for each. The reads of all objects count
/// against the limit of `source`.
pub(crate) struct HeapObjects<'a, R> {
    source: &'a Metered<'a, R>,
    ctx: &'a ParseContext,
    header: FractalHeapHeader,
    /// Indirect blocks that were read, by address.
    blocks: BTreeMap<u64, Vec<u8>>,
    huge_index: Option<BTreeV2Header>,
}

/// Where an object is in the file.
struct Location {
    address: u64,
    length: u64,
    what: &'static str,
}

/// What a heap ID holds.
enum Located {
    /// The object itself.
    Id(Vec<u8>),
    File(Location),
}

/// An object, or the start of one that is too large.
pub(crate) struct Object {
    pub(crate) bytes: Vec<u8>,
    /// Bytes of the whole object.
    pub(crate) length: u64,
    /// The most bytes that it could have had.
    pub(crate) limit: u64,
}

impl Object {
    pub(crate) const fn whole(bytes: Vec<u8>) -> Self {
        let length = bytes.len() as u64;
        Self {
            bytes,
            length,
            limit: length,
        }
    }
}

/// What an indirect block entry leads to.
enum Child {
    /// File address of the object.
    Object(u64),
    Indirect {
        address: u64,
        rows: u32,
        offset: u64,
    },
}

impl<'a, R: ReadAt> HeapObjects<'a, R> {
    /// Read the header of the heap at `address`.
    pub(crate) fn open(
        source: &'a Metered<'a, R>,
        address: u64,
        ctx: &'a ParseContext,
    ) -> Result<Self> {
        Ok(Self::new(
            source,
            FractalHeapHeader::parse(source, address, ctx)?,
            ctx,
        ))
    }

    pub(super) const fn new(
        source: &'a Metered<'a, R>,
        header: FractalHeapHeader,
        ctx: &'a ParseContext,
    ) -> Self {
        Self {
            source,
            ctx,
            header,
            blocks: BTreeMap::new(),
            huge_index: None,
        }
    }

    /// Bytes of an ID in this heap.
    pub(crate) fn id_length(&self) -> usize {
        usize::from(self.header.heap_id_length)
    }

    /// Read the object that `id` names.
    ///
    /// `cost` is the memory that the caller keeps for each object besides its
    /// bytes. It counts against the limit of the heap.
    pub(crate) fn read(&mut self, id: &[u8], cost: usize) -> Result<Vec<u8>> {
        self.source.charge(cost)?;
        match self.locate(id)? {
            Located::Id(bytes) => Ok(bytes),
            Located::File(location) => self.load(&location),
        }
    }

    /// Read the object that `id` names, or at most its first `most` bytes if the
    /// whole object is over the limit of one buffer or of `source`.
    pub(crate) fn read_or_start(&mut self, id: &[u8], cost: usize, most: u64) -> Result<Object> {
        self.source.charge(cost)?;
        let mut location = match self.locate(id)? {
            Located::Id(bytes) => return Ok(Object::whole(bytes)),
            Located::File(location) => location,
        };
        let length = location.length;
        let limit = self.source.largest_read(&self.ctx.budget);
        if length > limit {
            location.length = limit.min(most);
        }
        Ok(Object {
            bytes: self.load(&location)?,
            length,
            limit,
        })
    }

    fn locate(&mut self, id: &[u8]) -> Result<Located> {
        Ok(match ObjectId::decode(id, &self.header)? {
            ObjectId::Tiny(data) => Located::Id(data.to_vec()),
            ObjectId::Managed { offset, length } => {
                Located::File(self.locate_managed(offset, length)?)
            }
            ObjectId::Huge(key) => Located::File(self.locate_huge(key)?),
        })
    }

    /// Read a huge object, given what follows the first byte of its ID.
    pub(super) fn huge(&mut self, key: &[u8]) -> Result<Vec<u8>> {
        let location = self.locate_huge(key)?;
        self.load(&location)
    }

    fn locate_huge(&mut self, key: &[u8]) -> Result<Location> {
        self.reject_filters()?;
        let (address, length) = if huge::is_direct(&self.header, self.ctx) {
            huge::direct_location(key, self.ctx)?
        } else {
            let index = match &self.huge_index {
                Some(index) => index,
                None => {
                    self.huge_index
                        .insert(huge::open_index(self.source, &self.header, self.ctx)?)
                }
            };
            huge::indexed_location(self.source, index, key, self.ctx)?
        };
        Ok(Location {
            address,
            length,
            what: "fractal heap huge object",
        })
    }

    /// Read a managed object.
    pub(super) fn managed(&mut self, offset: u64, length: u64) -> Result<Vec<u8>> {
        self.ctx.budget.checked_bytes(length, MANAGED)?;
        let location = self.locate_managed(offset, length)?;
        self.load(&location)
    }

    fn locate_managed(&mut self, offset: u64, length: u64) -> Result<Location> {
        let found = |address| {
            Ok(Location {
                address,
                length,
                what: MANAGED,
            })
        };

        self.reject_filters()?;
        if self.header.root_indirect_rows == 0 {
            // The root is the first direct block.
            self.within(offset, length, self.header.starting_block_size)?;
            let address = self
                .header
                .root_block_address
                .checked_add(offset)
                .ok_or(Error::Overflow)?;
            return found(address);
        }
        let mut block = Child::Indirect {
            address: self.header.root_block_address,
            rows: u32::from(self.header.root_indirect_rows),
            offset,
        };
        // An entry covers less than the block it is in, so the offsets get
        // smaller, and there are at most 64 levels.
        loop {
            match block {
                Child::Object(address) => return found(address),
                Child::Indirect {
                    address,
                    rows,
                    offset,
                } => block = self.follow(address, rows, offset, length)?,
            }
        }
    }

    /// Find where an indirect block of `rows` rows at `address` leads for
    /// `offset`, counted from the first byte that the block covers.
    fn follow(&mut self, address: u64, rows: u32, offset: u64, length: u64) -> Result<Child> {
        let offset_bytes = self.ctx.offset_bytes();
        let prefix =
            BLOCK_PREFIX + offset_bytes + usize::from(self.header.max_heap_size_bits).div_ceil(8);
        // The size is checked first, since it is what a hostile header can make
        // expensive.
        self.ctx.budget.checked_bytes(
            u64::from(rows) * u64::from(self.header.table_width) * offset_bytes as u64,
            "fractal heap indirect block",
        )?;
        let table = DoublingTable::new(&self.header)?;
        let entry = table.entry(offset);
        let entries = table.entries(rows);
        let not_found = || Error::InvalidFormat {
            message: format!(
                "managed offset {offset} is not in the indirect block of {rows} rows at \
                 {address:#x}"
            ),
        };
        if entry.index >= entries || address == UNDEFINED_ADDRESS {
            return Err(not_found());
        }
        // An entry is an address, since the heap has no filters.
        let position = |index| {
            usize::try_from(index)
                .ok()
                .and_then(|index: usize| index.checked_mul(offset_bytes))
                .and_then(|position| position.checked_add(prefix))
                .ok_or(Error::Overflow)
        };
        let (end, at) = (position(entries)?, position(entry.index)?);
        if !self.blocks.contains_key(&address) {
            let mut block = self
                .ctx
                .budget
                .zeroed(end as u64, "fractal heap indirect block")?;
            self.source.read_at(address, &mut block)?;
            if block[..4] != INDIRECT_BLOCK_SIGNATURE {
                return Err(Error::InvalidFormat {
                    message: format!("invalid indirect block signature at {address:#x}"),
                });
            }
            self.blocks.insert(address, block);
        }
        let child = self
            .blocks
            .get(&address)
            .and_then(|block| block.get(at..at + offset_bytes))
            .map(|field| self.ctx.read_offset(field))
            .filter(|&child| child != UNDEFINED_ADDRESS)
            .ok_or_else(not_found)?;
        if table.is_direct(&entry) {
            // The offset of an object counts from the start of the block, with
            // the header of the block.
            self.within(entry.offset, length, entry.size())?;
            return Ok(Child::Object(
                child.checked_add(entry.offset).ok_or(Error::Overflow)?,
            ));
        }
        Ok(Child::Indirect {
            address: child,
            rows: table.child_rows(&entry),
            offset: entry.offset,
        })
    }

    /// An object is in one direct block.
    fn within(&self, offset: u64, length: u64, block: u64) -> Result<()> {
        match offset.checked_add(length) {
            Some(end) if end <= block => Ok(()),
            _ => Err(Error::InvalidFormat {
                message: format!(
                    "managed object of {length} bytes at offset {offset} of a direct block of \
                     {block} bytes"
                ),
            }),
        }
    }

    /// The filters of a heap apply to its direct blocks and huge objects.
    fn reject_filters(&self) -> Result<()> {
        if self.header.io_filter_size == 0 {
            return Ok(());
        }
        Err(Error::UnsupportedFeature {
            feature: "fractal heap with I/O filters".into(),
        })
    }

    fn load(&self, location: &Location) -> Result<Vec<u8>> {
        let mut object = self.ctx.budget.zeroed(location.length, location.what)?;
        self.source.read_at(location.address, &mut object)?;
        Ok(object)
    }
}
