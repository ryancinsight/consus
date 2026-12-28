//! Bounded optical and camera identification EXIF metadata.

#![deny(clippy::indexing_slicing, clippy::arithmetic_side_effects)]

use super::geometry::{DensityUnit, Rational};

/// Maximum byte count (including any trailing NUL terminator) accepted for
/// ASCII optical EXIF strings such as `Make` and `Model`.
pub(super) const MAX_ASCII_BYTES: usize = 256;

/// Bounded optical and camera identification metadata extracted from EXIF.
///
/// Fields are independently optional because cameras and editors may emit any
/// subset of the tags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OpticalExif {
    /// Camera manufacturer from IFD0 tag `0x010F` (`Make`).
    pub make: Option<String>,
    /// Camera model from IFD0 tag `0x0110` (`Model`).
    pub model: Option<String>,
    /// Actual focal length from ExifIFD tag `0x920A` (`FocalLength`), in millimetres.
    pub focal_length: Option<Rational>,
    /// 35 mm equivalent focal length from ExifIFD tag `0xA405`
    /// (`FocalLengthIn35mmFilm`), in millimetres. A raw value of `0` denotes
    /// unknown per EXIF and maps to `None`.
    pub focal_length_35mm: Option<u16>,
    /// Horizontal focal-plane pixel density from ExifIFD tag `0xA20E`
    /// (`FocalPlaneXResolution`).
    pub focal_plane_x_resolution: Option<Rational>,
    /// Vertical focal-plane pixel density from ExifIFD tag `0xA20F`
    /// (`FocalPlaneYResolution`).
    pub focal_plane_y_resolution: Option<Rational>,
    /// Unit for focal-plane resolutions from ExifIFD tag `0xA210`
    /// (`FocalPlaneResolutionUnit`).
    pub focal_plane_resolution_unit: Option<DensityUnit>,
}
