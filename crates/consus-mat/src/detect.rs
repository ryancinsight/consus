//! MATLAB .mat file version detection.
//!
//! ## Algorithm
//!
//! 1. Bytes 0-7 == HDF5 magic -> [`MatVersion::V73`].
//! 2. Bytes 124-127 match MAT v5 header -> [`MatVersion::V5`].
//! 3. Bytes 0-127 match MAT v7.3 header -> [`MatVersion::V73`].
//! 4. HDF5 magic at byte 512, 1024, 2048, or a later power of two ->
//!    [`MatVersion::V73`].
//! 5. Fallback -> [`MatVersion::V4`].
//!
//! MATLAB writes a v7.3 file as an HDF5 file with a 512-byte user block, whose
//! first 128 bytes are a MAT header with version 0x0200.

/// MATLAB .mat file format version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatVersion {
    /// Level 4 format (MATLAB 4): plain binary variable records.
    V4,
    /// Level 5 format (MATLAB 5-7.2): structured binary with element tags.
    V5,
    /// Level 7.3 format (MATLAB 7.3+): HDF5-based.
    V73,
}

/// HDF5 file signature, which starts the superblock.
const HDF5_SIG: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// Whether the HDF5 signature is at a user-block size within `bytes`.
///
/// HDF5 File Format Specification version 3.0, section II.A: the superblock is
/// at byte 0, 512, or any doubling of 512.
fn has_hdf5_user_block(bytes: &[u8]) -> bool {
    core::iter::successors(Some(512usize), |offset| offset.checked_mul(2))
        .map_while(|offset| bytes.get(offset..))
        .any(|superblock| superblock.starts_with(HDF5_SIG))
}

/// Detect the MAT file version from the file's leading bytes.
///
/// The first 128 bytes identify each file that MATLAB writes. An HDF5 file with
/// another user block needs the bytes up to its superblock.
///
/// Returns `None` if `header_bytes` is empty.
pub fn detect_version(header_bytes: &[u8]) -> Option<MatVersion> {
    if header_bytes.is_empty() {
        return None;
    }

    // Check HDF5 magic -> v7.3.
    if header_bytes.len() >= 8 && header_bytes[..8] == *HDF5_SIG {
        return Some(MatVersion::V73);
    }

    // Check MAT v5 endian indicator at bytes 126-127.
    if header_bytes.len() >= 128 {
        let ver = [header_bytes[124], header_bytes[125]];
        let endian = [header_bytes[126], header_bytes[127]];
        // LE file: version = 0x0100 in LE = [0x00, 0x01], endian indicator = "IM"
        // BE file: version = 0x0100 in BE = [0x01, 0x00], endian indicator = "MI"
        if (ver == [0x00, 0x01] && endian == *b"IM") || (ver == [0x01, 0x00] && endian == *b"MI") {
            return Some(MatVersion::V5);
        }
        // Version 0x0200 of the same header, in either byte order.
        let v73 =
            (ver == [0x00, 0x02] && endian == *b"IM") || (ver == [0x02, 0x00] && endian == *b"MI");
        if v73 && header_bytes.starts_with(b"MATLAB 7.3 MAT-file") {
            return Some(MatVersion::V73);
        }
    }

    if has_hdf5_user_block(header_bytes) {
        return Some(MatVersion::V73);
    }

    // Default: treat as v4 (no magic header).
    Some(MatVersion::V4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_hdf5_magic_returns_v73() {
        let mut data = [0u8; 128];
        data[..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
        assert_eq!(detect_version(&data), Some(MatVersion::V73));
    }

    #[test]
    fn detect_hdf5_magic_after_a_user_block_returns_v73() {
        for size in [512, 1024, 2048, 4096, 1 << 16] {
            let mut data = vec![0u8; size + 8];
            data[size..].copy_from_slice(HDF5_SIG);
            assert_eq!(detect_version(&data), Some(MatVersion::V73), "{size}");
            data.pop();
            assert_eq!(detect_version(&data), Some(MatVersion::V4), "{size}");
        }
        let mut data = vec![0u8; 1024];
        data[768..776].copy_from_slice(HDF5_SIG);
        assert_eq!(detect_version(&data), Some(MatVersion::V4));
    }

    #[test]
    fn detect_v73_header_without_the_superblock() {
        let mut data = [b' '; 128];
        data[..19].copy_from_slice(b"MATLAB 7.3 MAT-file");
        data[124..].copy_from_slice(b"\x00\x02IM");
        assert_eq!(detect_version(&data), Some(MatVersion::V73));
        data[124..].copy_from_slice(b"\x02\x00MI");
        assert_eq!(detect_version(&data), Some(MatVersion::V73));
    }

    /// A v5 file may hold the bytes of an HDF5 file as data.
    #[test]
    fn detect_v5_header_before_hdf5_magic_in_the_data() {
        let mut data = [0u8; 520];
        data[124..128].copy_from_slice(b"\x00\x01IM");
        data[512..].copy_from_slice(HDF5_SIG);
        assert_eq!(detect_version(&data), Some(MatVersion::V5));
    }

    #[test]
    fn detect_v5_le_header() {
        let mut data = [0u8; 128];
        data[124] = 0x00;
        data[125] = 0x01;
        data[126] = b'I';
        data[127] = b'M';
        assert_eq!(detect_version(&data), Some(MatVersion::V5));
    }

    #[test]
    fn detect_v5_be_header() {
        let mut data = [0u8; 128];
        data[124] = 0x01;
        data[125] = 0x00;
        data[126] = b'M';
        data[127] = b'I';
        assert_eq!(detect_version(&data), Some(MatVersion::V5));
    }

    #[test]
    fn detect_unknown_falls_back_to_v4() {
        let data = [0u8; 128];
        assert_eq!(detect_version(&data), Some(MatVersion::V4));
    }

    #[test]
    fn detect_empty_returns_none() {
        assert_eq!(detect_version(&[]), None);
    }
}
