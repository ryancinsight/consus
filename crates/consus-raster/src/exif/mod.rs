//! Bounded EXIF orientation and optical metadata parsing and coordinate mapping.
//!
//! [`parse`](crate::exif::parse) and [`parse_optical`](crate::exif::parse_optical)
//! accept the TIFF payload following an EXIF `Exif\0\0` signature. `parse`
//! traverses a bounded image-file-directory graph, validates presentation
//! metadata that affects display interpretation (including thumbnail extent and
//! JPEG boundary markers, without decoding the nested image), and returns the
//! primary image's orientation. `parse_optical` traverses only IFD0 and its
//! single ExifIFD subdirectory to extract bounded optical metadata without
//! rejecting unrelated presentation metadata. [`parse_optics`](crate::exif::parse_optics)
//! returns a borrowed view with the same presentation checks as
//! [`parse`](crate::exif::parse).

mod geometry;
mod optical;
mod orientation;
mod parser;
mod tiff;

pub use geometry::{Coord, DensityUnit, Extent, PixelDensity, Rational};
pub use optical::{OpticalExif, OpticalView};
pub use orientation::Orientation;
pub(crate) use parser::parse_presentation;

pub(crate) fn parse_camera(tiff: &[u8]) -> Result<tiff::ParsedTiff<'_>, crate::DecodeError> {
    tiff::parse::<true, true>(tiff)
}
pub use parser::{parse, parse_optical, parse_optics};

#[cfg(test)]
mod tests;
