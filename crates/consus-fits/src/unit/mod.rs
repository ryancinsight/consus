//! FITS physical units and the stored-to-physical scaling.
//!
//! `BSCALE` is a dimensionless ratio. `BZERO` is an offset in the unit named
//! by `BUNIT` or `TUNITn`. Those are different quantities, so a constructor
//! cannot swap them. The stored-to-physical map is
//! `physical = BSCALE * stored + BZERO`, evaluated by [`FitsScaling::to_physical`].
//!
//! Parsed units carry an aequitas dimension and the aequitas scale to
//! coherent SI. Text that is not in that grammar is kept verbatim.
//!
//! WCS keywords (`CRVAL`, `CDELT`, `CRPIX`, `CUNIT`, `CTYPE`) are not modelled.
//! TODO(aequitas#212): pixel and sky positions need an affine length (or
//! angle) coordinate before those keywords can be quantities.
//!
//! `DATE-OBS` and `MJD-OBS` are epoch instants.
//! TODO(aequitas#248): horae `Instant` has no calendar epoch, so the card
//! stays the original string.

use alloc::string::String;

use aequitas::systems::si::{quantities::Dimensionless as DimensionlessQuantity, units::One};
use aequitas_runtime::{RuntimeDimension, RuntimeQuantity};
use eunomia::UnitScalar;

mod catalog;
mod parse;

use parse::parse_fits_unit;

#[cfg(test)]
mod tests;

/// Dimensionless `BSCALE` ratio (`physical = BSCALE * stored + BZERO`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bscale(f64);

impl Bscale {
    /// A ratio of `ratio` declared-unit per stored count.
    #[must_use]
    pub const fn new(ratio: f64) -> Self {
        Self(ratio)
    }

    /// The ratio as a bare `f64`, identical to the FITS keyword value.
    #[must_use]
    pub const fn ratio(self) -> f64 {
        self.0
    }

    /// The ratio as an aequitas dimensionless quantity.
    #[must_use]
    pub fn as_dimensionless(self) -> DimensionlessQuantity<f64> {
        DimensionlessQuantity::from_unit::<One>(self.0)
    }
}

/// `BZERO` offset in the declared data unit, not a dimensionless ratio.
///
/// ```compile_fail
/// use consus_fits::{Bscale, Bzero};
/// let _scale: Bscale = Bzero::new(32768.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bzero(f64);

impl Bzero {
    /// An offset of `offset` in the declared unit.
    #[must_use]
    pub const fn new(offset: f64) -> Self {
        Self(offset)
    }

    /// The offset as a bare `f64`, identical to the FITS keyword value.
    #[must_use]
    pub const fn offset(self) -> f64 {
        self.0
    }
}

/// `BSCALE` and `BZERO` together.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitsScaling {
    scale: Bscale,
    zero: Bzero,
    scale_specified: bool,
    zero_specified: bool,
}

impl FitsScaling {
    /// FITS default: scale 1, zero 0, neither keyword present.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            scale: Bscale::new(1.0),
            zero: Bzero::new(0.0),
            scale_specified: false,
            zero_specified: false,
        }
    }

    /// Build scaling from optional `TSCALn` / `TZEROn` (or `BSCALE` / `BZERO`) values.
    ///
    /// A missing keyword is the FITS default (1 or 0) and stays distinguishable
    /// from a keyword that was present with that same number.
    #[must_use]
    pub const fn from_keywords(scale: Option<f64>, zero: Option<f64>) -> Self {
        Self {
            scale: Bscale::new(match scale {
                Some(value) => value,
                None => 1.0,
            }),
            zero: Bzero::new(match zero {
                Some(value) => value,
                None => 0.0,
            }),
            scale_specified: scale.is_some(),
            zero_specified: zero.is_some(),
        }
    }

    /// Scale keyword, when the header carried one.
    #[must_use]
    pub const fn scale_keyword(self) -> Option<f64> {
        if self.scale_specified {
            Some(self.scale.ratio())
        } else {
            None
        }
    }

    /// Zero keyword, when the header carried one.
    #[must_use]
    pub const fn zero_keyword(self) -> Option<f64> {
        if self.zero_specified {
            Some(self.zero.offset())
        } else {
            None
        }
    }

    /// The dimensionless scale.
    #[must_use]
    pub const fn scale(self) -> Bscale {
        self.scale
    }

    /// The offset in the declared unit.
    #[must_use]
    pub const fn zero(self) -> Bzero {
        self.zero
    }

    /// `BSCALE * stored + BZERO`, in the declared unit.
    ///
    /// The arithmetic is the FITS definition. It does not convert to SI.
    #[must_use]
    pub const fn to_physical(self, stored: f64) -> f64 {
        self.scale.ratio() * stored + self.zero.offset()
    }
}

impl Default for FitsScaling {
    fn default() -> Self {
        Self::identity()
    }
}

/// A FITS unit string after parsing.
#[derive(Debug, Clone, PartialEq)]
pub enum FitsUnit {
    /// No unit keyword, or a blank unit string.
    Absent,
    /// The text matched an aequitas unit expression.
    ///
    /// Boxed so a column or image descriptor does not carry the runtime
    /// dimension inline.
    Parsed(alloc::boxed::Box<ParsedFitsUnit>),
    /// The text did not match. The original spelling is preserved.
    Unparsed(String),
}

impl FitsUnit {
    /// Blank or missing unit.
    #[must_use]
    pub const fn absent() -> Self {
        Self::Absent
    }

    /// Parse `text` with the FITS / UDUNITS subset backed by aequitas.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        parse_fits_unit(text)
    }

    /// Original unit text, when a keyword was present.
    #[must_use]
    pub fn source(&self) -> Option<&str> {
        match self {
            Self::Absent => None,
            Self::Parsed(unit) => Some(unit.source()),
            Self::Unparsed(text) => Some(text.as_str()),
        }
    }

    /// The parsed unit, when parsing succeeded.
    #[must_use]
    pub fn parsed(&self) -> Option<&ParsedFitsUnit> {
        match self {
            Self::Parsed(unit) => Some(unit.as_ref()),
            Self::Absent | Self::Unparsed(_) => None,
        }
    }

    /// `declared`, already in this unit, as a coherent-SI runtime quantity.
    ///
    /// `None` when the unit text did not parse. The conversion multiplies by
    /// the aequitas unit scale.
    #[must_use]
    pub fn si_quantity(&self, declared: f64) -> Option<RuntimeQuantity<f64>> {
        self.parsed().map(|unit| unit.si_quantity(declared))
    }
}

/// A unit expression reduced to an aequitas dimension and SI scale.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedFitsUnit {
    source: String,
    dimension: RuntimeDimension,
    scale_to_si: f64,
}

impl ParsedFitsUnit {
    pub(super) const fn new(source: String, dimension: RuntimeDimension, scale_to_si: f64) -> Self {
        Self {
            source,
            dimension,
            scale_to_si,
        }
    }

    /// The header text that parsed.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// SI base exponents of the expression.
    #[must_use]
    pub const fn dimension(&self) -> &RuntimeDimension {
        &self.dimension
    }

    /// Multiplier from the declared unit to coherent SI, from aequitas.
    #[must_use]
    pub const fn scale_to_si(&self) -> f64 {
        self.scale_to_si
    }

    /// `declared` in this unit, converted with [`eunomia::UnitScalar::scale_by_factor`].
    #[must_use]
    pub fn si_quantity(&self, declared: f64) -> RuntimeQuantity<f64> {
        RuntimeQuantity::from_base(
            declared.scale_by_factor(self.scale_to_si),
            self.dimension.clone(),
        )
    }
}

/// Image scaling keywords: dimensionless scale, declared-unit zero, blank sentinel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitsImageScaling {
    /// Multiplicative scale factor. Dimensionless.
    pub bscale: Bscale,
    /// Additive zero point, in the `BUNIT` of the image.
    pub bzero: Bzero,
    /// Optional integer blank sentinel for undefined pixels.
    pub blank: Option<i64>,
}

impl FitsImageScaling {
    /// Canonical identity scaling.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            bscale: Bscale::new(1.0),
            bzero: Bzero::new(0.0),
            blank: None,
        }
    }

    /// Whether the scaling is the FITS identity transform.
    #[must_use]
    pub fn is_identity(self) -> bool {
        self.bscale.ratio() == 1.0 && self.bzero.offset() == 0.0 && self.blank.is_none()
    }

    /// `BSCALE * stored + BZERO`.
    #[must_use]
    pub const fn to_physical(self, stored: f64) -> f64 {
        self.bscale.ratio() * stored + self.bzero.offset()
    }

    /// Scale and zero without the blank sentinel.
    #[must_use]
    pub const fn scaling(self) -> FitsScaling {
        FitsScaling {
            scale: self.bscale,
            zero: self.bzero,
            scale_specified: true,
            zero_specified: true,
        }
    }
}

impl Default for FitsImageScaling {
    fn default() -> Self {
        Self::identity()
    }
}

/// Column width in bytes. Not interchangeable with [`ColumnOffset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteWidth(usize);

impl ByteWidth {
    /// A width of `bytes` bytes.
    #[must_use]
    pub const fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    /// The width in bytes.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Byte offset of a column from the start of the row.
///
/// ```compile_fail
/// use consus_fits::{ByteWidth, ColumnOffset};
/// let _width: ByteWidth = ColumnOffset::new(4);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnOffset(usize);

impl ColumnOffset {
    /// An offset of `bytes` bytes.
    #[must_use]
    pub const fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    /// The offset in bytes.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Named fields of a table column. Positional swaps do not type-check.
#[derive(Debug, Clone, PartialEq)]
pub struct FitsTableColumnParts {
    /// 1-based FITS column index.
    pub index: usize,
    /// `TTYPEn`, when present.
    pub name: Option<String>,
    /// `TFORMn` text.
    pub format: String,
    /// Datatype derived from `format`.
    pub datatype: consus_core::Datatype,
    /// Byte width of one column value.
    pub byte_width: ByteWidth,
    /// Byte offset from the start of the row.
    pub column_offset: ColumnOffset,
    /// `TUNITn` text, parsed when it is an aequitas unit expression.
    pub unit: Option<String>,
    /// `TDISPn` text.
    pub display: Option<String>,
    /// `TNULLn` text.
    pub null_sentinel: Option<String>,
    /// `TSCALn` and `TZEROn`.
    pub scaling: FitsScaling,
}
