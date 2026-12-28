//! Bounded EXIF orientation and optical metadata parsing and coordinate mapping.
//!
//! [`parse`](crate::exif::parse) and [`parse_optical`](crate::exif::parse_optical)
//! accept the TIFF payload following an EXIF `Exif\0\0` signature. They traverse
//! a bounded image-file-directory graph, validate presentation metadata that
//! affects display interpretation, and return either the primary image's
//! orientation or its bounded optical metadata. Embedded thumbnail metadata is
//! not presented: its declared extent and JPEG boundary markers are validated,
//! but the nested image is not decoded.

mod geometry;
mod optical;
mod orientation;
mod parser;
mod tiff;

pub use geometry::{Coord, DensityUnit, Extent, PixelDensity, Rational};
pub use optical::OpticalExif;
pub use orientation::Orientation;
pub(crate) use parser::parse_presentation;
pub use parser::{parse, parse_optical};

#[cfg(test)]
mod tests;
