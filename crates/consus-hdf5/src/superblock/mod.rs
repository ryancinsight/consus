//! HDF5 Superblock parsing and writing.
//!
//! ## Specification
//!
//! The superblock is the entry point of an HDF5 file. It begins with the 8-byte
//! magic `\x89HDF\r\n\x1a\n` and appears at offset 0, 512, 1024, 2048, or any
//! later power of two. The bytes before it are the user block.

mod v0_v1;
mod v2_v3;

use consus_core::{Error, Result};
use consus_io::ReadAt;

use crate::constants::HDF5_MAGIC;

/// Validate the variable-width fields before any parser slices a fixed read
/// buffer using them.
pub(super) fn validate_field_sizes(offset_size: u8, length_size: u8) -> Result<()> {
    if !matches!(offset_size, 2 | 4 | 8) {
        return Err(Error::invalid_format("unsupported HDF5 offset field size"));
    }
    if !matches!(length_size, 2 | 4 | 8) {
        return Err(Error::invalid_format("unsupported HDF5 length field size"));
    }
    Ok(())
}

/// Every offset at which an HDF5 superblock may start, in search order: 0,
/// then 512 and each doubling of it.
///
/// Reference: HDF5 File Format Specification version 3.0, section II.A.
pub fn superblock_offsets() -> impl Iterator<Item = u64> {
    core::iter::once(0).chain(core::iter::successors(Some(512u64), |offset| {
        offset.checked_mul(2)
    }))
}

/// Address of the object header with the superblock extension.
///
/// `source` counts from the superblock, as the addresses in the file do.
///
/// # Errors
///
/// [`Error::InvalidFormat`] if the file has no extension. Superblocks before
/// version 2 do not have one.
#[cfg(feature = "alloc")]
pub(crate) fn extension_address<R: ReadAt>(
    source: &R,
    ctx: &crate::address::ParseContext,
) -> Result<u64> {
    let mut version = [0; 9];
    source.read_at(0, &mut version)?;
    if version[..8] == HDF5_MAGIC && matches!(version[8], 2 | 3) {
        let mut address = [0; 8];
        let address = &mut address[..ctx.offset_bytes()];
        // It follows the base address.
        source.read_at(12 + address.len() as u64, address)?;
        let address = ctx.read_offset(address);
        if address != crate::constants::UNDEFINED_ADDRESS {
            return Ok(address);
        }
    }
    Err(Error::invalid_format("file without a superblock extension"))
}

/// The error for a source without a superblock.
pub(crate) fn not_found() -> Error {
    Error::invalid_format("no HDF5 superblock found at expected offsets")
}

/// Parsed HDF5 superblock.
///
/// Contains the structural parameters needed to navigate the file.
#[derive(Debug, Clone)]
pub struct Superblock {
    /// Byte offset of the superblock within the source.
    ///
    /// The addresses in the file count from here.
    pub offset: u64,
    /// Superblock format version (0, 1, 2, or 3).
    pub version: u8,
    /// Size of file offsets in bytes (typically 8).
    pub offset_size: u8,
    /// Size of file lengths in bytes (typically 8).
    pub length_size: u8,
    /// File consistency flags.
    pub consistency_flags: u32,
    /// Base address as stored.
    ///
    /// It equals [`Self::offset`] in a file as the HDF5 library writes it. In a
    /// file that gained or lost its user block afterwards the two differ, and
    /// the specification makes [`Self::offset`] the base address.
    pub base_address: u64,
    /// Address of the root group object header (v2/v3) or symbol table entry (v0/v1).
    pub root_group_address: u64,
    /// End-of-file address.
    pub eof_address: u64,
    /// Group leaf node K (v0/v1 only).
    pub group_leaf_k: u16,
    /// Group internal node K (v0/v1 only).
    pub group_internal_k: u16,
}

impl Superblock {
    /// Locate and parse the superblock from a source.
    ///
    /// Searches the offsets of [`superblock_offsets`] up to the end of the
    /// source.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidFormat` if no valid superblock is found.
    pub fn read_from<R: ReadAt>(source: &R) -> Result<Self> {
        let mut magic_buf = [0u8; 8];

        for offset in superblock_offsets() {
            // The offsets ascend, so nothing past an unreadable one exists.
            if source.read_at(offset, &mut magic_buf).is_err() {
                break;
            }
            if magic_buf == HDF5_MAGIC {
                return Self::parse_at(source, offset);
            }
        }

        Err(not_found())
    }

    /// Parse superblock at a known offset.
    pub(crate) fn parse_at<R: ReadAt>(source: &R, offset: u64) -> Result<Self> {
        // Read enough for version detection (byte 8 after magic)
        let mut header = [0u8; 12];
        source.read_at(offset, &mut header)?;

        let version = header[8];

        match version {
            0 | 1 => v0_v1::parse(source, offset),
            2 | 3 => v2_v3::parse(source, offset),
            _ => Err(Error::invalid_format("unsupported superblock version")),
        }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use byteorder::{ByteOrder, LittleEndian};
    use consus_core::test_support::assert_rejects;
    use consus_io::MemCursor;

    /// Construct a minimal valid v2 superblock and verify parsing.
    #[test]
    fn parse_v2_superblock() {
        let mut data = vec![0u8; 64];

        // Magic
        data[0..8].copy_from_slice(&HDF5_MAGIC);
        // Version 2
        data[8] = 2;
        // Offset size = 8
        data[9] = 8;
        // Length size = 8
        data[10] = 8;
        // Consistency flags = 0
        data[11] = 0;

        // Base address = 0
        LittleEndian::write_u64(&mut data[12..20], 0);
        // Extension address = UNDEF (0xFFFFFFFFFFFFFFFF)
        LittleEndian::write_u64(&mut data[20..28], u64::MAX);
        // EOF address = 4096
        LittleEndian::write_u64(&mut data[28..36], 4096);
        // Root group OH address = 96
        LittleEndian::write_u64(&mut data[36..44], 96);
        // Checksum placeholder
        LittleEndian::write_u32(&mut data[44..48], 0);

        let cursor = MemCursor::from_bytes(data);
        let sb = Superblock::read_from(&cursor).expect("must parse v2 superblock");

        assert_eq!(sb.version, 2);
        assert_eq!(sb.offset_size, 8);
        assert_eq!(sb.length_size, 8);
        assert_eq!(sb.base_address, 0);
        assert_eq!(sb.eof_address, 4096);
        assert_eq!(sb.root_group_address, 96);
    }

    /// Reject hostile field widths before variable-width reads can index past
    /// the fixed superblock buffer.
    #[test]
    fn reject_invalid_field_sizes() {
        let mut data = vec![0u8; 64];
        data[0..8].copy_from_slice(&HDF5_MAGIC);
        data[8] = 2;
        data[9] = u8::MAX;
        data[10] = u8::MAX;

        let err = Superblock::read_from(&MemCursor::from_bytes(data))
            .expect_err("invalid field widths must be rejected");
        assert!(matches!(err, Error::InvalidFormat { .. }));
    }

    /// Verify that absence of magic at all valid offsets yields InvalidFormat.
    #[test]
    fn no_magic_returns_error() {
        let cursor = MemCursor::from_bytes(vec![0u8; 4096]);
        let result = Superblock::read_from(&cursor);
        assert_rejects(
            &result,
            "invalid format: no HDF5 superblock found at expected offsets",
        );
    }
}
