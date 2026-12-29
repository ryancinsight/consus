//! Image extent, pixel coordinates, and resolution.
//!
//! `width`/`height` and `x`/`y` are different types, so
//! [`Orientation::source_coordinate`](super::Orientation::source_coordinate)
//! cannot swap them. Resolution is a rational count in an explicit unit.
//!
//! TODO(aequitas#212): a length-per-pixel quantity does not exist yet, so
//! density stays a count with a unit enum. The inch and centimetre scales
//! used to compare units are aequitas `LinearUnit::SCALE` values.

use aequitas::systems::si::{
    dimensions::Length,
    units::{Centimeter, Inch},
};
use aequitas::unit::LinearUnit;

use crate::{DecodeError, DecodeErrorKind};

/// Encoded image width and height, in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    /// Encoded columns.
    pub width: u32,
    /// Encoded rows.
    pub height: u32,
}

/// A pixel coordinate. `x` is the column and `y` is the row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Coord {
    /// Column.
    pub x: u32,
    /// Row.
    pub y: u32,
}

/// TIFF `RATIONAL`: an unsigned numerator and a non-zero denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    /// Numerator.
    pub numerator: u32,
    /// Denominator. Never zero.
    pub denominator: u32,
}

impl Rational {
    pub(super) fn as_f64(self) -> f64 {
        f64::from(self.numerator) / f64::from(self.denominator)
    }

    /// A rational `numerator/denominator`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeErrorKind::Malformed`] when `denominator` is zero.
    pub const fn new(numerator: u32, denominator: u32) -> Result<Self, DecodeError> {
        if denominator == 0 {
            return Err(DecodeError::new(DecodeErrorKind::Malformed));
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }
}

/// How a resolution rational is measured.
///
/// EXIF tag `0x0128` uses 1/2/3 and JFIF uses 0/1/2. The enum is the common
/// meaning, not either file's raw byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensityUnit {
    /// No physical unit. The rational is an aspect ratio only.
    AspectOnly,
    /// Pixels per inch.
    PerInch,
    /// Pixels per centimetre.
    PerCentimetre,
}

impl DensityUnit {
    pub(crate) const fn from_exif(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::AspectOnly),
            2 => Some(Self::PerInch),
            3 => Some(Self::PerCentimetre),
            _ => None,
        }
    }

    pub(crate) const fn from_jfif(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::AspectOnly),
            1 => Some(Self::PerInch),
            2 => Some(Self::PerCentimetre),
            _ => None,
        }
    }

    /// Inch or centimetre. Aspect-only densities have no physical spacing.
    pub(crate) const fn is_physical(self) -> bool {
        matches!(self, Self::PerInch | Self::PerCentimetre)
    }

    const fn length_scale(self) -> Option<f64> {
        match self {
            Self::AspectOnly => None,
            Self::PerInch => Some(<Inch as LinearUnit<Length>>::SCALE),
            Self::PerCentimetre => Some(<Centimeter as LinearUnit<Length>>::SCALE),
        }
    }
}

/// One axis of pixel density.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelDensity {
    /// Pixels per `unit`.
    pub value: Rational,
    /// The unit of `value`.
    pub unit: DensityUnit,
}

impl PixelDensity {
    /// Whether two densities name the same physical spacing.
    ///
    /// Aspect-only values are not physical and compare equal to each other
    /// only. A physical density and an aspect-only density do not agree.
    /// Inch and centimetre values are converted with aequitas length scales
    /// before the comparison.
    #[must_use]
    pub fn agrees_with(self, other: Self) -> bool {
        match (self.unit.length_scale(), other.unit.length_scale()) {
            (None, None) => self.same_count(other),
            (Some(left), Some(right)) => {
                let left = self.per_metre(left);
                let right = other.per_metre(right);
                let scale = left.abs().max(right.abs());
                (left - right).abs() <= scale * f64::EPSILON * 8.0
            }
            (None, Some(_)) | (Some(_), None) => false,
        }
    }

    /// Whether `other` matches this JFIF density within half of one integer count.
    ///
    /// JFIF stores density as an integer word, so 72 dpi is often written as
    /// 28 dots per centimetre. The allowance is half of one count of `self`,
    /// converted to dots per metre with that unit's aequitas length. Both
    /// sides must be physical.
    pub(crate) fn within_half_count(self, other: Self) -> bool {
        let (Some(jfif_metres), Some(other_metres)) =
            (self.unit.length_scale(), other.unit.length_scale())
        else {
            return false;
        };
        let jfif = self.per_metre(jfif_metres);
        let other = other.per_metre(other_metres);
        let half_count = 0.5 / jfif_metres;
        (jfif - other).abs() <= half_count
    }

    fn same_count(self, other: Self) -> bool {
        u64::from(self.value.numerator) * u64::from(other.value.denominator)
            == u64::from(other.value.numerator) * u64::from(self.value.denominator)
    }

    fn per_metre(self, metres_per_unit: f64) -> f64 {
        f64::from(self.value.numerator) / f64::from(self.value.denominator) / metres_per_unit
    }
}
