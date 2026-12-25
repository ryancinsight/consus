//! Reads at HDF5 addresses, which count from the file's base address.
//!
//! An HDF5 file may start with a user block: 512 bytes or a larger power of
//! two that belong to the application. The superblock follows the block, and
//! every address in the file counts from the superblock, not from byte 0.
//! [`AddressedSource`] is the one place that adds the difference, so the
//! format parsers take file addresses as they are stored.

use consus_core::{Error, Result};
use consus_io::ReadAt;

/// An I/O source whose position 0 is the base address of an HDF5 file.
///
/// Pass this, not the raw source, together with an address read from the file
/// to a function such as
/// [`resolve_vl_references`](crate::heap::resolve_vl_references).
/// The two agree only when the file has no user block.
#[derive(Debug, Clone, Copy)]
pub struct AddressedSource<R> {
    inner: R,
    base: u64,
}

impl<R> AddressedSource<R> {
    /// Read `inner` from `base`, the byte offset of the superblock.
    #[must_use]
    pub const fn new(inner: R, base: u64) -> Self {
        Self { inner, base }
    }

    /// The source, addressed from its own byte 0.
    #[must_use]
    pub const fn get_ref(&self) -> &R {
        &self.inner
    }

    /// Byte offset in the source of HDF5 address 0.
    #[must_use]
    pub const fn base(&self) -> u64 {
        self.base
    }
}

impl<R: ReadAt> ReadAt for AddressedSource<R> {
    #[inline]
    fn read_at(&self, address: u64, buf: &mut [u8]) -> Result<()> {
        let position = self.base.checked_add(address).ok_or(Error::Overflow)?;
        self.inner.read_at(position, buf)
    }
}

#[cfg(feature = "async")]
impl<R: moirai_async::io::AsyncReadAt> moirai_async::io::AsyncReadAt for AddressedSource<R> {
    async fn read_at(&self, address: u64, buf: &mut [u8]) -> std::io::Result<()> {
        let position = self.base.checked_add(address).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "HDF5 address overflows the file offset",
            )
        })?;
        self.inner.read_at(position, buf).await
    }
}
