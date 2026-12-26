//! Async read coordination layer for HDF5.
//!
//! ## Design
//!
//! Each async function collects raw bytes by issuing positioned `AsyncReadAt`
//! reads, assembles them into a `MultiRegionBuffer`, then delegates format
//! parsing to the existing sync parsers that operate on [`ReadAt`].
//!
//! Format logic is not duplicated. Only the I/O coordination layer is async.
//!
//! ## Continuation Depth
//!
//! Each async header read issues a bounded number of `read_at` calls,
//! bounded by the continuation chain depth limit of 256 hops.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(all(feature = "async", feature = "alloc"))]
use {
    crate::{
        heap::fractal::HeapObjects,
        metered::Metered,
        object_header::{
            ObjectHeader,
            shared::{self, Index, Reference},
        },
    },
    alloc::collections::BTreeMap,
    core::cell::Cell,
};

#[cfg(feature = "alloc")]
use byteorder::{ByteOrder, LittleEndian};

use consus_core::{Error, Result};

#[cfg(feature = "async")]
use moirai_async::io::{AsyncLength, AsyncReadAt};

#[cfg(feature = "alloc")]
use consus_io::ReadAt;

#[cfg(feature = "alloc")]
use crate::address::ParseContext;

#[cfg(feature = "alloc")]
use crate::constants::{HDF5_MAGIC, UNDEFINED_ADDRESS};

#[cfg(feature = "alloc")]
use crate::object_header::{OCHK_SIGNATURE, OHDR_SIGNATURE};

#[cfg(feature = "alloc")]
use crate::object_header::message_types;

#[cfg(all(feature = "async", feature = "alloc"))]
use crate::superblock::{Superblock, superblock_offsets};

// ---------------------------------------------------------------------------
// MultiRegionBuffer
// ---------------------------------------------------------------------------

/// A [`ReadAt`] adapter over a sorted collection of `(file_offset, bytes)` pairs.
///
/// Assembles multiple positioned reads into a unified view suitable for
/// consumption by sync format parsers.
///
/// ## Invariant
///
/// Regions must be sorted by offset ascending before any `read_at` call
/// (call [`sort`] after all [`add_region`] calls). Each `read_at` request
/// must fall entirely within one region; reads spanning region boundaries
/// return an error.
///
/// [`sort`]: MultiRegionBuffer::sort
/// [`add_region`]: MultiRegionBuffer::add_region
#[cfg(feature = "alloc")]
pub(crate) struct MultiRegionBuffer {
    regions: Vec<(u64, Vec<u8>)>,
}

#[cfg(feature = "alloc")]
impl MultiRegionBuffer {
    /// Create an empty buffer with no regions.
    pub(crate) fn new() -> Self {
        Self {
            regions: Vec::new(),
        }
    }

    /// Append a region starting at `offset` with the given `data`.
    pub(crate) fn add_region(&mut self, offset: u64, data: Vec<u8>) {
        self.regions.push((offset, data));
    }

    /// Sort all regions by file offset ascending.
    ///
    /// Must be called before any `read_at` invocation when regions were
    /// added out of order.
    pub(crate) fn sort(&mut self) {
        self.regions.sort_unstable_by_key(|(off, _)| *off);
    }

    /// Construct from a single pre-fetched region.
    pub(crate) fn from_single(offset: u64, data: Vec<u8>) -> Self {
        Self {
            regions: vec![(offset, data)],
        }
    }
}

#[cfg(feature = "alloc")]
impl ReadAt for MultiRegionBuffer {
    /// Read `buf.len()` bytes at `pos` from the assembled buffer.
    ///
    /// Uses `partition_point` to locate the containing region in O(log n).
    /// Returns `Error::BufferTooSmall` if `pos` precedes all regions or if
    /// the read extends past the region end.
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        // Find the first region whose start offset is strictly greater than pos.
        // The containing region (if any) is at index `idx - 1`.
        let idx = self.regions.partition_point(|(off, _)| *off <= pos);
        if idx == 0 {
            return Err(Error::BufferTooSmall {
                required: buf.len(),
                provided: 0,
            });
        }
        let (region_offset, region_data) = &self.regions[idx - 1];
        let local = (pos - region_offset) as usize;
        let end = local + buf.len();
        if end > region_data.len() {
            return Err(Error::BufferTooSmall {
                required: end,
                provided: region_data.len().saturating_sub(local),
            });
        }
        buf.copy_from_slice(&region_data[local..end]);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// read_region helper
// ---------------------------------------------------------------------------

/// Read exactly `len` bytes from `source` at `offset`.
///
/// Returns `Ok(vec![])` immediately for `len == 0` without issuing I/O.
#[cfg(all(feature = "async", feature = "alloc"))]
pub(crate) async fn read_region<R: AsyncReadAt>(
    source: &R,
    offset: u64,
    len: usize,
    ctx: &ParseContext,
) -> Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut buf = ctx.budget.zeroed(
        u64::try_from(len).map_err(|_| Error::Overflow)?,
        "async HDF5 read region",
    )?;
    source
        .read_at(offset, &mut buf)
        .await
        .map_err(Error::from)?;
    Ok(buf)
}

/// Read a file-declared region in bounded chunks before allocating the next
/// portion. The async source contract is owned by Moirai; this helper only
/// applies HDF5's parser budget and maps the runtime I/O error.
#[cfg(all(feature = "async", feature = "alloc"))]
pub(crate) async fn read_at_bounded<R: AsyncReadAt>(
    source: &R,
    offset: u64,
    declared: u64,
    budget: &consus_core::ParseBudget,
    what: &'static str,
) -> Result<Vec<u8>> {
    const READ_CHUNK_BYTES: usize = 64 * 1024;

    let length = budget.checked_bytes(declared, what)?;
    let mut output = Vec::new();
    while output.len() < length {
        let chunk = (length - output.len()).min(READ_CHUNK_BYTES);
        output
            .try_reserve(chunk)
            .map_err(|_| Error::ResourceLimit {
                what,
                requested: declared,
                limit: output.len() as u64,
            })?;
        let start = output.len();
        output.resize(start + chunk, 0);
        let read_offset = offset.checked_add(start as u64).ok_or(Error::Overflow)?;
        source
            .read_at(read_offset, &mut output[start..start + chunk])
            .await
            .map_err(Error::from)?;
    }
    Ok(output)
}

// ---------------------------------------------------------------------------
// Continuation scanners
// ---------------------------------------------------------------------------

/// Find the CONTINUATION messages (type `0x0010`) in v2-format message bytes.
///
/// Returns `(address, length)` pairs for each valid continuation target.
/// Targets with `UNDEFINED_ADDRESS` or zero length are excluded, as the
/// synchronous parser skips them. That parser finds the messages here too.
///
/// ## Arguments
///
/// - `msg_data`: raw message bytes (chunk payload, excluding OHDR/OCHK
///   preamble and trailing checksum).
/// - `flags`: OHDR flags byte - bit 2 (`FLAG_CREATION_ORDER_TRACKED`) controls
///   whether each message header carries a 2-byte creation-order field.
/// - `ctx`: parsing context supplying offset/length field widths.
#[cfg(all(feature = "async", feature = "alloc"))]
pub(crate) fn scan_v2_continuations(
    msg_data: &[u8],
    flags: u8,
    ctx: &ParseContext,
) -> Result<Vec<(u64, u64)>> {
    use crate::object_header::v2::{FLAG_CREATION_ORDER_TRACKED, extract_messages};

    let track_co = flags & FLAG_CREATION_ORDER_TRACKED != 0;
    let mut continuations = Vec::new();
    extract_messages(msg_data, track_co, ctx, &mut Vec::new(), &mut continuations)?;
    Ok(continuations
        .into_iter()
        .filter(|&(address, length, _)| address != UNDEFINED_ADDRESS && length > 0)
        .map(|(address, length, _)| (address, length))
        .collect())
}

/// Scan v1-format message bytes for CONTINUATION messages (type `0x0010`).
///
/// Returns `(address, length)` pairs for each valid continuation target.
/// Messages are padded to 8-byte alignment boundaries per the HDF5 v1 spec.
///
/// ## Arguments
///
/// - `msg_data`: raw message bytes from the object header block (excluding
///   the 12-byte prefix header).
/// - `ctx`: parsing context supplying offset/length field widths.
#[cfg(feature = "alloc")]
pub(crate) fn scan_v1_continuations(
    msg_data: &[u8],
    ctx: &ParseContext,
) -> Result<Vec<(u64, u64)>> {
    // type(2) + data_size(2) + flags(1) + reserved(3) = 8
    const MSG_HDR: usize = 8;

    let mut continuations: Vec<(u64, u64)> = Vec::new();
    let mut pos: usize = 0;

    while pos + MSG_HDR <= msg_data.len() {
        let msg_type = LittleEndian::read_u16(&msg_data[pos..]);
        let data_size = LittleEndian::read_u16(&msg_data[pos + 2..]) as usize;
        pos += MSG_HDR;

        if pos + data_size > msg_data.len() {
            // Truncated message - stop scanning.
            break;
        }

        if msg_type == message_types::CONTINUATION
            && data_size >= ctx.offset_bytes() + ctx.length_bytes()
        {
            let cont_addr = ctx.read_offset(&msg_data[pos..]);
            let cont_len = ctx.read_length(&msg_data[pos + ctx.offset_bytes()..]);
            if cont_addr != UNDEFINED_ADDRESS && cont_len > 0 {
                continuations.push((cont_addr, cont_len));
            }
        }

        // Advance past data, then align to 8-byte boundary.
        pos += data_size;
        pos = (pos + 7) & !7;
    }

    Ok(continuations)
}

// ---------------------------------------------------------------------------
// Superblock
// ---------------------------------------------------------------------------

/// Last superblock position that the first read of
/// [`async_read_superblock`] covers.
#[cfg(all(feature = "async", feature = "alloc"))]
const LAST_WINDOW_OFFSET: u64 = 2048;

/// Bytes that a superblock parser reads: the version 0/1 parser takes the most.
#[cfg(all(feature = "async", feature = "alloc"))]
const SUPERBLOCK_READ_BYTES: u64 = 96;

/// Read and parse the HDF5 superblock from `source` asynchronously.
///
/// One read covers the superblock positions 0, 512, 1024, and 2048. Each later
/// position of [`superblock_offsets`] costs one read, up to the end of the
/// source.
///
/// ## Errors
///
/// - `Error::InvalidFormat` if `source` is empty or contains no valid
///   HDF5 superblock at any expected offset.
#[cfg(all(feature = "async", feature = "alloc"))]
pub async fn async_read_superblock<R: AsyncReadAt + AsyncLength>(source: &R) -> Result<Superblock> {
    let file_len = AsyncLength::len(source).await.map_err(Error::from)?;
    if file_len == 0 {
        return Err(Error::InvalidFormat {
            message: alloc::string::String::from("empty source"),
        });
    }
    let ctx = ParseContext::new(8, 8);
    // `len` is bounded by the constants above, not by the file.
    let region = async |offset: u64, len: u64| {
        let len = usize::try_from(len.min(file_len - offset)).map_err(|_| Error::Overflow)?;
        read_region(source, offset, len, &ctx).await
    };
    let window = region(0, LAST_WINDOW_OFFSET + SUPERBLOCK_READ_BYTES).await?;
    for offset in superblock_offsets().take_while(|&offset| offset < file_len) {
        let data = if offset <= LAST_WINDOW_OFFSET {
            let start = usize::try_from(offset).map_err(|_| Error::Overflow)?;
            window[start..].to_vec()
        } else {
            region(offset, SUPERBLOCK_READ_BYTES).await?
        };
        if data.starts_with(&HDF5_MAGIC) {
            return Superblock::parse_at(&MultiRegionBuffer::from_single(offset, data), offset);
        }
    }
    Err(crate::superblock::not_found())
}

// ---------------------------------------------------------------------------
// Object header - version 2
// ---------------------------------------------------------------------------

/// Read and parse a version 2 object header (OHDR) asynchronously.
///
/// Issues positioned reads to collect the initial OHDR chunk and any OCHK
/// continuation chunks, assembles all regions into a [`MultiRegionBuffer`],
/// then delegates to [`crate::object_header::v2::parse`].
///
/// ## Errors
///
/// - `Error::InvalidFormat` - signature mismatch, version mismatch, or
///   chunk data-size exceeds the 64 MiB safety limit.
/// - `Error::Corrupted` - continuation chain exceeds 256 hops.
#[cfg(all(feature = "async", feature = "alloc"))]
async fn async_read_ohdr_v2<R: AsyncReadAt>(
    source: &R,
    address: u64,
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    use crate::object_header::v2::{
        CHECKSUM_LEN, FLAG_ATTR_PHASE_CHANGE, FLAG_TIMESTAMPS, MAX_CHUNK_BYTES, OCHK_PREAMBLE_LEN,
        OHDR_PREAMBLE_LEN,
    };

    // -- Preamble: signature(4) + version(1) + flags(1) -------------------
    let preamble = read_region(source, address, OHDR_PREAMBLE_LEN, ctx).await?;
    if preamble[0..4] != OHDR_SIGNATURE {
        return Err(Error::InvalidFormat {
            #[cfg(feature = "alloc")]
            message: alloc::format!(
                "expected OHDR signature at offset {:#x}, found {:02x?}",
                address,
                &preamble[0..4]
            ),
        });
    }
    if preamble[4] != 2 {
        return Err(Error::InvalidFormat {
            #[cfg(feature = "alloc")]
            message: alloc::format!("expected object header version 2, found {}", preamble[4]),
        });
    }
    let flags = preamble[5];

    // -- Variable-length portion ------------------------------------------
    // Layout (present fields only): [timestamps(16)] [phase_change(4)] [chunk_size(W)]
    let size_width = crate::object_header::v2::chunk_data_size_width(flags)?;
    let mut vlen: usize = size_width;
    if flags & FLAG_TIMESTAMPS != 0 {
        vlen += 16;
    }
    if flags & FLAG_ATTR_PHASE_CHANGE != 0 {
        vlen += 4;
    }
    let variable_len = vlen;

    let var_data = read_region(
        source,
        address + OHDR_PREAMBLE_LEN as u64,
        variable_len,
        ctx,
    )
    .await?;
    // Chunk data-size field occupies the last `size_width` bytes of the variable region.
    let size_field_offset = variable_len - size_width;
    let chunk_data_size =
        crate::object_header::v2::read_chunk_data_size(&var_data[size_field_offset..], size_width)?;

    if chunk_data_size > MAX_CHUNK_BYTES as u64 {
        return Err(Error::InvalidFormat {
            #[cfg(feature = "alloc")]
            message: alloc::format!(
                "v2 OHDR chunk data size {} exceeds safety limit {}",
                chunk_data_size,
                MAX_CHUNK_BYTES
            ),
        });
    }
    let chunk_data_size = usize::try_from(chunk_data_size).map_err(|_| Error::Overflow)?;

    // -- Full first chunk -------------------------------------------------
    let total = OHDR_PREAMBLE_LEN + variable_len + chunk_data_size as usize + CHECKSUM_LEN;
    let ohdr_data = read_region(source, address, total, ctx).await?;

    // -- Scan initial continuations ---------------------------------------
    let msg_start = OHDR_PREAMBLE_LEN + variable_len;
    let msg_end = msg_start + chunk_data_size as usize;
    let initial_conts = scan_v2_continuations(&ohdr_data[msg_start..msg_end], flags, ctx)?;

    // -- Build multi-region buffer ----------------------------------------
    let mut multi_buf = MultiRegionBuffer::new();
    multi_buf.add_region(address, ohdr_data);

    // -- Follow continuation chain ----------------------------------------
    let mut pending = initial_conts;
    let mut depth: usize = 0;
    const MAX_DEPTH: usize = 256;

    while let Some((cont_addr, cont_len)) = pending.pop() {
        if cont_addr == UNDEFINED_ADDRESS || cont_len == 0 {
            continue;
        }
        depth += 1;
        if depth > MAX_DEPTH {
            return Err(Error::Corrupted {
                #[cfg(feature = "alloc")]
                message: alloc::string::String::from("continuation chain exceeded 256 hops"),
            });
        }
        let cont_len = ctx
            .budget
            .checked_bytes(cont_len, "async object-header continuation")?;
        let ochk_data = read_region(source, cont_addr, cont_len, ctx).await?;
        if ochk_data.len() >= 4 && ochk_data[0..4] == OCHK_SIGNATURE {
            let ochk_msg_start = OCHK_PREAMBLE_LEN;
            let ochk_msg_end = cont_len.saturating_sub(CHECKSUM_LEN);
            if ochk_msg_end > ochk_msg_start {
                let more =
                    scan_v2_continuations(&ochk_data[ochk_msg_start..ochk_msg_end], flags, ctx)?;
                pending.extend(more);
            }
        }
        multi_buf.add_region(cont_addr, ochk_data);
    }

    multi_buf.sort();
    crate::object_header::v2::parse(&multi_buf, address, ctx)
}

// ---------------------------------------------------------------------------
// Object header - version 1
// ---------------------------------------------------------------------------

/// Read and parse a version 1 object header asynchronously.
///
/// Issues positioned reads to collect the initial header block and any
/// continuation blocks, assembles all regions into a [`MultiRegionBuffer`],
/// then delegates to [`crate::object_header::v1::parse`].
///
/// ## Errors
///
/// - `Error::InvalidFormat` - version byte is not 1.
/// - `Error::Corrupted` - continuation chain exceeds 256 hops.
#[cfg(all(feature = "async", feature = "alloc"))]
async fn async_read_ohdr_v1<R: AsyncReadAt>(
    source: &R,
    address: u64,
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    // version(1) + reserved(1) + num_messages(2) + ref_count(4) + header_size(4) = 12
    // + 4 bytes of reserved padding = 16 bytes before the first message.
    const V1_HEADER_PREFIX_SIZE: usize = 12;
    const V1_HEADER_PADDING: usize = 4;
    const V1_MESSAGES_START: usize = V1_HEADER_PREFIX_SIZE + V1_HEADER_PADDING; // = 16

    let prefix = read_region(source, address, V1_HEADER_PREFIX_SIZE, ctx).await?;
    if prefix[0] != 1 {
        return Err(Error::InvalidFormat {
            #[cfg(feature = "alloc")]
            message: alloc::format!("expected object header version 1, found {}", prefix[0]),
        });
    }

    let header_data_size =
        usize::try_from(LittleEndian::read_u32(&prefix[8..12])).map_err(|_| Error::Overflow)?;
    let initial_len = V1_MESSAGES_START + header_data_size;
    let initial_data = read_region(source, address, initial_len, ctx).await?;

    let continuations = scan_v1_continuations(&initial_data[V1_MESSAGES_START..], ctx)?;

    let mut multi_buf = MultiRegionBuffer::new();
    multi_buf.add_region(address, initial_data);

    let mut pending = continuations;
    let mut depth: usize = 0;

    while let Some((cont_addr, cont_len)) = pending.pop() {
        depth += 1;
        if depth > 256 {
            return Err(Error::Corrupted {
                #[cfg(feature = "alloc")]
                message: alloc::string::String::from(
                    "v1 object header continuation chain exceeded 256 hops",
                ),
            });
        }
        let cont_len = ctx
            .budget
            .checked_bytes(cont_len, "async object-header continuation")?;
        let cont_data = read_region(source, cont_addr, cont_len, ctx).await?;
        let more = scan_v1_continuations(&cont_data, ctx)?;
        multi_buf.add_region(cont_addr, cont_data);
        pending.extend(more);
    }

    multi_buf.sort();
    crate::object_header::v1::parse(&multi_buf, address, ctx)
}

// ---------------------------------------------------------------------------
// Public dispatch
// ---------------------------------------------------------------------------

/// Read and parse the object header at `address` asynchronously.
///
/// Dispatches to the v1 or v2 parser based on a 4-byte signature peek:
/// - `OHDR` signature -> version 2.
/// - Anything else -> version 1 (first byte is the version number `1`).
///
/// Shared messages are resolved, as in
/// [`read_object_header`](super::reader::read_object_header).
///
/// ## Errors
///
/// Propagates errors from the selected v1 or v2 parser, and from following the
/// shared messages.
#[cfg(all(feature = "async", feature = "alloc"))]
pub async fn async_read_object_header<R: AsyncReadAt>(
    source: &R,
    address: u64,
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    async_read_header_with(source, address, &shared::SHARABLE_MESSAGES, ctx).await
}

/// Read an object header without following the shared messages in it.
#[cfg(all(feature = "async", feature = "alloc"))]
pub(crate) async fn async_read_unresolved_header<R: AsyncReadAt>(
    source: &R,
    address: u64,
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    let peek = read_region(source, address, 4, ctx).await?;
    if peek[0..4] == OHDR_SIGNATURE {
        async_read_ohdr_v2(source, address, ctx).await
    } else {
        async_read_ohdr_v1(source, address, ctx).await
    }
}

/// Read an object header with the content of the shared messages of the types in
/// `kinds`.
#[cfg(all(feature = "async", feature = "alloc"))]
pub(crate) async fn async_read_header_with<R: AsyncReadAt>(
    source: &R,
    address: u64,
    kinds: &[u16],
    ctx: &ParseContext,
) -> Result<ObjectHeader> {
    let mut header = async_read_unresolved_header(source, address, ctx).await?;
    let mut replay = Replay::new(ctx);
    let mut indexes = None;
    let mut contents = Vec::new();
    for (position, message) in shared::references(&header, kinds) {
        let kind = message.message_type;
        let content = match Reference::parse(&message.data, ctx)? {
            Reference::Object(address) => {
                let target = async_read_unresolved_header(source, address, ctx).await?;
                replay.charge(target.messages.iter().map(|m| m.data.len()).sum())?;
                shared::referenced(&target, kind, address)?.to_vec()
            }
            Reference::Heap(id) => {
                let indexes = match &indexes {
                    Some(indexes) => indexes,
                    None => &*indexes.insert(read_indexes(source, &mut replay, ctx).await?),
                };
                let (_, heap) = Index::heap_for(indexes, kind)?;
                replay
                    .run(source, ctx, |source| {
                        let source = Metered::new(source, &ctx.budget, "shared message bytes");
                        HeapObjects::open(&source, heap, ctx)?.read(&id, 0)
                    })
                    .await?
            }
        };
        contents.push((position, content));
    }
    for (position, content) in contents {
        header.messages[position].set_content(content)?;
    }
    Ok(header)
}

/// Read the table of shared message indexes.
#[cfg(all(feature = "async", feature = "alloc"))]
async fn read_indexes<R: AsyncReadAt>(
    source: &R,
    replay: &mut Replay,
    ctx: &ParseContext,
) -> Result<Vec<Index>> {
    let extension = replay
        .run(source, ctx, |source| {
            crate::superblock::extension_address(source, ctx)
        })
        .await?;
    let extension = async_read_unresolved_header(source, extension, ctx).await?;
    let (address, size) = Index::table(&extension, ctx)?;
    Index::decode_table(&read_region(source, address, size, ctx).await?, ctx)
}

// ---------------------------------------------------------------------------
// Synchronous parsers over an asynchronous source
// ---------------------------------------------------------------------------

/// The parts of an asynchronous source that a synchronous parser has read.
///
/// The parser runs again from its start after each part that it lacks. That is
/// for a parser with a few reads, such as that of one heap object, and not for a
/// walk over a tree. All bytes that it reads, again or not, count against one
/// limit.
#[cfg(all(feature = "async", feature = "alloc"))]
struct Replay {
    parts: BTreeMap<u64, Vec<u8>>,
    missing: Cell<Option<(u64, usize)>>,
    left: Cell<usize>,
}

#[cfg(all(feature = "async", feature = "alloc"))]
impl Replay {
    fn new(ctx: &ParseContext) -> Self {
        Self {
            parts: BTreeMap::new(),
            missing: Cell::new(None),
            // As for a `Metered` source.
            left: Cell::new(ctx.budget.max_alloc_bytes.saturating_mul(4)),
        }
    }

    fn charge(&self, bytes: usize) -> Result<()> {
        let left = self.left.get();
        self.left
            .set(left.checked_sub(bytes).ok_or(Error::ResourceLimit {
                what: "shared message bytes",
                requested: bytes as u64,
                limit: left as u64,
            })?);
        Ok(())
    }

    async fn run<R: AsyncReadAt, T>(
        &mut self,
        source: &R,
        ctx: &ParseContext,
        parse: impl Fn(&Self) -> Result<T>,
    ) -> Result<T> {
        loop {
            let result = parse(self);
            let Some((address, length)) = self.missing.take() else {
                return result;
            };
            drop(result);
            // It replaces a shorter part at the address, so a parser that
            // needs it again finds it.
            let part = read_region(source, address, length, ctx).await?;
            self.parts.insert(address, part);
        }
    }
}

#[cfg(all(feature = "async", feature = "alloc"))]
impl ReadAt for Replay {
    fn read_at(&self, address: u64, buf: &mut [u8]) -> Result<()> {
        self.charge(buf.len())?;
        let part = self
            .parts
            .range(..=address)
            .next_back()
            .and_then(|(&start, part)| {
                let start = usize::try_from(address - start).ok()?;
                part.get(start..start.checked_add(buf.len())?)
            });
        if let Some(part) = part {
            buf.copy_from_slice(part);
            return Ok(());
        }
        self.missing.set(Some((address, buf.len())));
        Err(Error::BufferTooSmall {
            required: buf.len(),
            provided: 0,
        })
    }
}
