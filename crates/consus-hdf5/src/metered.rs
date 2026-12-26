//! A bound on the bytes that one operation follows addresses to.
//!
//! The parse budget limits one allocation. It does not limit how often a file
//! leads to the same bytes: many heap IDs may name one object, and many nodes
//! of a B-tree one child. [`Metered`] counts the reads of such an operation.

use consus_core::{Error, ParseBudget, Result};
use consus_io::ReadAt;
use core::cell::Cell;

/// Bytes that one operation may read, as a multiple of the byte budget.
///
/// The results are at most a small multiple of what was read for them. The
/// chunk index has the same factor.
const FACTOR: u64 = 4;

/// A source that stops with [`Error::ResourceLimit`] after some bytes.
pub(crate) struct Metered<'a, R> {
    source: &'a R,
    what: &'static str,
    left: Cell<u64>,
}

impl<'a, R> Metered<'a, R> {
    pub(crate) fn new(source: &'a R, budget: &ParseBudget, what: &'static str) -> Self {
        Self {
            source,
            what,
            left: Cell::new((budget.max_alloc_bytes as u64).saturating_mul(FACTOR)),
        }
    }

    /// The largest read into one buffer that is within the limits.
    pub(crate) fn largest_read(&self, budget: &ParseBudget) -> u64 {
        self.left.get().min(budget.max_alloc_bytes as u64)
    }

    /// Count `bytes` that the operation uses without reading them.
    pub(crate) fn charge(&self, bytes: usize) -> Result<()> {
        let left = self.left.get();
        let bytes = bytes as u64;
        self.left
            .set(left.checked_sub(bytes).ok_or(Error::ResourceLimit {
                what: self.what,
                requested: bytes,
                limit: left,
            })?);
        Ok(())
    }
}

impl<R> Metered<'_, R> {
    /// Take back the count of `bytes` that turned out not to be read twice.
    pub(crate) fn credit(&self, bytes: u64) {
        self.left.set(self.left.get().saturating_add(bytes));
    }
}

impl<R: ReadAt> ReadAt for Metered<'_, R> {
    fn read_at(&self, address: u64, buf: &mut [u8]) -> Result<()> {
        self.charge(buf.len())?;
        self.source.read_at(address, buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use consus_io::SliceReader;

    #[test]
    fn reads_and_charges_share_one_limit() {
        let source = SliceReader::new(&[7; 16]);
        let metered = Metered::new(&source, &ParseBudget::new(4, 4, 4), "test");
        let mut buf = [0; 10];
        metered.read_at(3, &mut buf).expect("10 of 16 bytes");
        assert_eq!(buf, [7; 10]);
        metered.charge(6).expect("the rest");
        let error = metered.read_at(0, &mut [0]).expect_err("spent");
        assert!(
            matches!(
                error,
                Error::ResourceLimit {
                    what: "test",
                    requested: 1,
                    limit: 0
                }
            ),
            "{error:?}"
        );
    }
}
