use crate::DecodeError;

use super::{OpticalExif, Orientation, tiff};

/// Parses a bounded TIFF payload and returns the primary EXIF orientation.
///
/// Missing orientation metadata resolves to [`Orientation::Normal`]. Unknown
/// metadata is ignored unless it changes presentation semantics; unsupported
/// color-space, density, interoperability, profile, or thumbnail encodings are
/// rejected rather than silently reinterpreted.
///
/// # Errors
///
/// Returns [`crate::DecodeErrorKind::Malformed`] for invalid TIFF structure or
/// field values, [`crate::DecodeErrorKind::Unsupported`] for recognized display
/// metadata outside this contract, and [`crate::DecodeErrorKind::TooLarge`]
/// when the bounded directory graph or an extent calculation exceeds its limit.
pub fn parse(tiff: &[u8]) -> Result<Orientation, DecodeError> {
    Ok(parse_presentation::<false>(tiff)?.orientation)
}

/// Parses a bounded TIFF payload and returns optical and camera EXIF metadata.
///
/// Traverses only IFD0 and its single ExifIFD (`0x8769`) subdirectory, ignoring
/// thumbnail chains, GPS/interoperability subdirectories, and display-only
/// presentation tags (such as uncalibrated color spaces, ICC profiles, display
/// resolution ratios, and thumbnail markers). Extracts `Make` (`0x010F`) and
/// `Model` (`0x0110`) from IFD0, and `FocalLength` (`0x920A`),
/// `FocalLengthIn35mmFilm` (`0xA405`), `FocalPlaneXResolution` (`0xA20E`),
/// `FocalPlaneYResolution` (`0xA20F`), and `FocalPlaneResolutionUnit`
/// (`0xA210`) from ExifIFD. All fields are independently optional; absent tags
/// yield `None`. ASCII strings are capped at 256 encoded bytes (including any
/// trailing NUL terminator).
///
/// # Errors
///
/// Returns [`crate::DecodeErrorKind::Malformed`] for invalid TIFF structure,
/// wrong tag types/counts, zero rational denominators, non-ASCII string bytes,
/// duplicate optical tags or ExifIFD pointers, cycles, or invalid field values;
/// and [`crate::DecodeErrorKind::TooLarge`] when an offset/size calculation or
/// an ASCII string exceeds its limit.
pub fn parse_optical(tiff: &[u8]) -> Result<OpticalExif, DecodeError> {
    tiff::parse_optical(tiff)
}

/// Reads typed camera metadata alongside the normal presentation checks.
/// Wrongly typed, duplicate or invalid optional values are omitted independently.
/// Use [`parse_optical`] for strict field validation without presentation checks.
///
/// # Errors
///
/// Returns the same structural and presentation errors as [`parse`].
pub fn parse_optics(tiff: &[u8]) -> Result<super::OpticalView<'_>, DecodeError> {
    Ok(parse_presentation::<true>(tiff)?.optics)
}

pub(crate) fn parse_presentation<const OPTICS: bool>(
    tiff: &[u8],
) -> Result<tiff::ParsedTiff<'_>, DecodeError> {
    tiff::parse::<OPTICS, false>(tiff)
}
