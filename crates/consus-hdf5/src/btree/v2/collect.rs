//! The records of a whole B-tree v2.

use super::{BTreeV2Header, BTreeV2Record, node::NodeRef};
use crate::{address::ParseContext, constants::UNDEFINED_ADDRESS};
use alloc::vec::Vec;
use consus_core::{Error, Result};
use consus_io::ReadAt;
#[cfg(feature = "async")]
use moirai_async::io::AsyncReadAt;

/// Bytes that a walk may take, as a multiple of the byte budget.
///
/// Many pointers may lead to one node, so the size of the file does not bound
/// the walk.
const FACTOR: u64 = 4;

/// The records of a tree in one buffer, in tree order.
pub(crate) struct Records {
    bytes: Vec<u8>,
    size: usize,
}

impl Records {
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        self.bytes.chunks_exact(self.size)
    }
}

/// An internal node on the way to the current one.
struct Parent {
    records: Vec<u8>,
    children: Vec<NodeRef>,
    /// Children already visited.
    visited: usize,
}

/// An in-order walk over a tree.
///
/// It does no I/O. It names one node after another, and the caller reads each
/// and gives the bytes back.
struct Walk<'a> {
    header: &'a BTreeV2Header,
    ctx: &'a ParseContext,
    root: Option<NodeRef>,
    path: Vec<Parent>,
    left: u64,
    /// Memory for each record besides its bytes.
    cost: usize,
    records: Vec<u8>,
}

impl<'a> Walk<'a> {
    fn new(header: &'a BTreeV2Header, cost: usize, ctx: &'a ParseContext) -> Result<Self> {
        let empty = header.root_address == UNDEFINED_ADDRESS || header.total_records == 0;
        Ok(Self {
            header,
            ctx,
            root: if empty {
                None
            } else {
                Some(NodeRef::root(header, ctx)?)
            },
            path: Vec::new(),
            left: (ctx.budget.max_alloc_bytes as u64).saturating_mul(FACTOR),
            cost,
            records: Vec::new(),
        })
    }

    /// The next node to read, or `None` at the end of the tree.
    fn next(&mut self) -> Result<Option<NodeRef>> {
        let mut next = self.root.take();
        // In order: child 0, record 0, child 1, record 1, ..., child n.
        while next.is_none() {
            let Some(parent) = self.path.last_mut() else {
                return Ok(None);
            };
            let size = usize::from(self.header.record_size);
            if let Some(last) = parent.visited.checked_sub(1)
                && let Some(record) = parent.records.chunks_exact(size).nth(last)
            {
                self.records.extend_from_slice(record);
            }
            next = parent.children.get(parent.visited).copied();
            parent.visited += 1;
            if next.is_none() {
                self.path.pop();
            }
        }
        if let Some(node) = next {
            let length = node.length(self.header, self.ctx)?;
            let cost = length as u64 + u64::from(node.records) * self.cost as u64;
            self.left = self.left.checked_sub(cost).ok_or(Error::ResourceLimit {
                what: "b-tree v2 records",
                requested: cost,
                limit: self.left,
            })?;
        }
        Ok(next)
    }

    /// Take `bytes`, the content of `node`.
    fn accept(&mut self, node: NodeRef, bytes: &[u8]) -> Result<()> {
        let (records, pointers) = node.content(bytes, self.header)?;
        if node.depth == 0 {
            self.records.extend_from_slice(records);
        } else {
            self.path.push(Parent {
                records: records.to_vec(),
                children: node
                    .children(pointers, self.header, self.ctx)
                    .collect::<Result<_>>()?,
                visited: 0,
            });
        }
        Ok(())
    }

    fn finish(self) -> Records {
        Records {
            bytes: self.records,
            // Never 0, since a tree without records has no bytes here.
            size: usize::from(self.header.record_size).max(1),
        }
    }
}

/// Read the records of a tree. `cost` is the memory that the caller keeps for
/// each record besides its bytes.
pub(crate) fn read_records<R: ReadAt>(
    source: &R,
    header: &BTreeV2Header,
    cost: usize,
    ctx: &ParseContext,
) -> Result<Records> {
    let mut walk = Walk::new(header, cost, ctx)?;
    while let Some(node) = walk.next()? {
        let bytes = node.read(source, header, ctx)?;
        walk.accept(node, &bytes)?;
    }
    Ok(walk.finish())
}

fn to_vec(records: &Records) -> Vec<BTreeV2Record> {
    records
        .iter()
        .map(|record| BTreeV2Record {
            data: record.to_vec(),
        })
        .collect()
}

/// Collect all records from a B-tree v2.
///
/// Traverses the tree from the root, visiting all internal and leaf
/// nodes, and returns the raw records in tree order (left to right).
///
/// ## Arguments
///
/// - `source`: I/O source.
/// - `header`: the parsed B-tree v2 header.
/// - `ctx`: parsing context for variable-width addresses.
///
/// ## Returns
///
/// All records in the tree, in order. Returns an empty vector for
/// an empty tree (root_address == `u64::MAX`).
///
/// ## Errors
///
/// - [`Error::Corrupted`] if the checksum of a node does not match.
/// - [`Error::ResourceLimit`] if the tree takes more than four times the byte
///   budget.
/// - Propagates I/O and format errors from node parsing.
pub fn collect_all_records<R: ReadAt>(
    source: &R,
    header: &BTreeV2Header,
    ctx: &ParseContext,
) -> Result<Vec<BTreeV2Record>> {
    read_records(source, header, size_of::<BTreeV2Record>(), ctx).map(|records| to_vec(&records))
}

/// Collect all records from a B-tree v2, asynchronously.
///
/// The result and the errors are those of [`collect_all_records`].
#[cfg(feature = "async")]
pub async fn async_collect_all_records<R: AsyncReadAt>(
    source: &R,
    header: &BTreeV2Header,
    ctx: &ParseContext,
) -> Result<Vec<BTreeV2Record>> {
    let mut walk = Walk::new(header, size_of::<BTreeV2Record>(), ctx)?;
    while let Some(node) = walk.next()? {
        let bytes = node.async_read(source, header, ctx).await?;
        walk.accept(node, &bytes)?;
    }
    Ok(to_vec(&walk.finish()))
}
