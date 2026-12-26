//! Metadata blocks that start with a signature and end with a checksum.
//!
//! The version 2 B-tree, the array chunk indexes, and the shared message table
//! have this form. The checksum is Jenkins lookup3 over all bytes before it.

use alloc::format;
use byteorder::{ByteOrder, LittleEndian};
use consus_compression::{Checksum, Lookup3};
use consus_core::{Error, Result};

/// Bytes of a checksum.
pub(crate) const CHECKSUM: usize = 4;

/// Signature(4), version(1), and class or type(1), which start most blocks.
pub(crate) const PREFIX: usize = 6;

/// Verify the signature, version 0, and checksum of a block. Returns its class
/// or type byte, and what is between that and the checksum.
///
/// `bytes` has room for at least the prefix and the checksum.
pub(crate) fn checked(bytes: &[u8], signature: [u8; 4]) -> Result<(u8, &[u8])> {
    let content = verify(bytes, signature)?;
    if content[..4] != signature || content[4] != 0 {
        return Err(Error::InvalidFormat {
            message: format!(
                "expected {} version 0, found {:02x?}",
                signature.escape_ascii(),
                &content[..5]
            ),
        });
    }
    Ok((content[5], &content[PREFIX..]))
}

/// Verify the lookup3 checksum in the last four bytes, and remove it.
pub(crate) fn verify(bytes: &[u8], signature: [u8; 4]) -> Result<&[u8]> {
    let (content, checksum) = bytes.split_at(bytes.len() - CHECKSUM);
    let (stored, computed) = (LittleEndian::read_u32(checksum), Lookup3::compute(content));
    if stored != computed {
        return Err(Error::Corrupted {
            message: format!(
                "{} checksum mismatch: stored {stored:#010x}, computed {computed:#010x}",
                signature.escape_ascii()
            ),
        });
    }
    Ok(content)
}
