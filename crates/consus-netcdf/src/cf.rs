//! CF unit, time-axis, and packing accessors.
//!
//! Unit scales come from aequitas. A CF time coordinate is a count of a
//! time unit since an epoch. The count becomes an aequitas `Time` duration.
//!
//! TODO(aequitas#248): there is no epoch instant or calendar date, so
//! `days since 2000-01-01` is not converted to a horae `Instant`. The
//! calendar is recorded and checked, and the numeric count is a duration
//! of the named unit (`Day`, `Hour`, `Minute`, `Second`).
//!
//! TODO(aequitas#248): `scale_factor` is a counts-to-quantity calibration.
//! `unpack` keeps the CF formula `packed * scale_factor + add_offset`.

use alloc::string::String;

use aequitas::systems::si::{
    dimensions,
    quantities::Time,
    units::{Day, Hour, Kelvin, Kilogram, Meter, Minute, Second},
};
use aequitas::unit::LinearUnit;
use aequitas_runtime::{RuntimeDimension, RuntimeQuantity};

use crate::conventions::{ADD_OFFSET_ATTR, CALENDAR_ATTR, SCALE_FACTOR_ATTR, UNITS_ATTR};
use consus_core::AttributeValue;

/// A parsed CF/UDUNITS expression, or the original text.
#[derive(Debug, Clone, PartialEq)]
pub enum CfUnit {
    /// The text matched an aequitas unit.
    Parsed(alloc::boxed::Box<ParsedCfUnit>),
    /// The text did not match and is preserved.
    Unparsed(String),
}

/// Dimension and SI scale of a parsed unit.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedCfUnit {
    source: String,
    dimension: RuntimeDimension,
    scale_to_si: f64,
}

impl ParsedCfUnit {
    /// Header text that parsed.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// SI exponents.
    #[must_use]
    pub const fn dimension(&self) -> &RuntimeDimension {
        &self.dimension
    }

    /// `declared` in this unit, in coherent SI.
    #[must_use]
    pub fn si_quantity(&self, declared: f64) -> RuntimeQuantity<f64> {
        RuntimeQuantity::from_base(declared * self.scale_to_si, self.dimension.clone())
    }
}

impl CfUnit {
    /// Parse a CF unit string. A `since` clause is not part of the unit.
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let unit_text = text.split(" since ").next().unwrap_or(text).trim();
        match known(unit_text) {
            Some((dimension, scale)) => Self::Parsed(alloc::boxed::Box::new(ParsedCfUnit {
                source: unit_text.to_owned(),
                dimension,
                scale_to_si: scale,
            })),
            None => Self::Unparsed(text.trim().to_owned()),
        }
    }

    /// Parsed form, when the unit matched.
    #[must_use]
    pub fn parsed(&self) -> Option<&ParsedCfUnit> {
        match self {
            Self::Parsed(unit) => Some(unit.as_ref()),
            Self::Unparsed(_) => None,
        }
    }
}

/// CF calendar name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Calendar {
    /// `standard` or `gregorian`.
    Standard,
    /// `proleptic_gregorian`.
    ProlepticGregorian,
    /// `noleap` or `365_day`.
    NoLeap,
    /// `all_leap` or `366_day`.
    AllLeap,
    /// `360_day`.
    ThreeSixtyDay,
    /// `julian`.
    Julian,
    /// Any other token, preserved.
    Other(String),
}

impl Calendar {
    /// Parse a CF `calendar` attribute. Absent means `standard`.
    #[must_use]
    pub fn parse(text: Option<&str>) -> Self {
        match text.map(str::trim) {
            None | Some("standard" | "gregorian") => Self::Standard,
            Some("proleptic_gregorian") => Self::ProlepticGregorian,
            Some("noleap" | "365_day") => Self::NoLeap,
            Some("all_leap" | "366_day") => Self::AllLeap,
            Some("360_day") => Self::ThreeSixtyDay,
            Some("julian") => Self::Julian,
            Some(other) => Self::Other(other.to_owned()),
        }
    }
}

/// Which aequitas time unit a CF time coordinate counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfTimeUnit {
    /// `seconds` or `s`.
    Second,
    /// `minutes` or `min`.
    Minute,
    /// `hours` or `h`.
    Hour,
    /// `days` or `d`.
    Day,
}

/// A CF time coordinate: a count of [`CfTimeUnit`] since an epoch string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CfTimeAxis {
    unit: CfTimeUnit,
    epoch: String,
    calendar: Calendar,
}

impl CfTimeAxis {
    /// Parse `units` of the form `<unit> since <epoch>` plus an optional calendar.
    #[must_use]
    pub fn parse(units: &str, calendar: Option<&str>) -> Option<Self> {
        let (unit_text, epoch) = units.split_once(" since ")?;
        let unit = match unit_text.trim() {
            "s" | "sec" | "second" | "seconds" => CfTimeUnit::Second,
            "min" | "minute" | "minutes" => CfTimeUnit::Minute,
            "h" | "hr" | "hour" | "hours" => CfTimeUnit::Hour,
            "d" | "day" | "days" => CfTimeUnit::Day,
            _ => return None,
        };
        let epoch = epoch.trim();
        if epoch.is_empty() {
            return None;
        }
        Some(Self {
            unit,
            epoch: epoch.to_owned(),
            calendar: Calendar::parse(calendar),
        })
    }

    /// The counted unit.
    #[must_use]
    pub const fn unit(&self) -> CfTimeUnit {
        self.unit
    }

    /// Epoch text after `since`. Not an instant.
    #[must_use]
    pub fn epoch(&self) -> &str {
        &self.epoch
    }

    /// Calendar token.
    #[must_use]
    pub const fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// `count` of this unit as an aequitas duration.
    ///
    /// A day is aequitas `Day` for every calendar: CF's `days` unit is a
    /// fixed 86400 s day. Calendar arithmetic that turns the count into a
    /// date is TODO(aequitas#248).
    #[must_use]
    pub fn duration(&self, count: f64) -> Time<f64> {
        match self.unit {
            CfTimeUnit::Second => Time::from_unit::<Second>(count),
            CfTimeUnit::Minute => Time::from_unit::<Minute>(count),
            CfTimeUnit::Hour => Time::from_unit::<Hour>(count),
            CfTimeUnit::Day => Time::from_unit::<Day>(count),
        }
    }
}

/// CF `scale_factor` and `add_offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Packing {
    /// Multiplier applied to the stored value.
    pub scale_factor: f64,
    /// Offset added after scaling, in the unpacked unit.
    pub add_offset: f64,
}

impl Packing {
    /// `packed * scale_factor + add_offset`.
    ///
    /// TODO(aequitas#248): `scale_factor` is not a counts-to-quantity quantity.
    #[must_use]
    pub const fn unpack(self, packed: f64) -> f64 {
        packed * self.scale_factor + self.add_offset
    }
}

fn known(text: &str) -> Option<(RuntimeDimension, f64)> {
    let text = text.trim();
    if let Some(hit) = named(text) {
        return Some(hit);
    }
    if let Some((left, right)) = text.split_once('/') {
        let (left_dim, left_scale) = product(left)?;
        let (right_dim, right_scale) = product(right)?;
        let scale = left_scale / right_scale;
        return (scale.is_finite() && scale > 0.0)
            .then_some((left_dim.quotient(&right_dim), scale));
    }
    product(text)
}

fn product(text: &str) -> Option<(RuntimeDimension, f64)> {
    let mut dimension = RuntimeDimension::of::<dimensions::Dimensionless>();
    let mut scale = 1.0_f64;
    let mut saw = false;
    for token in text.split_whitespace() {
        let (symbol, exponent) = split_exponent(token)?;
        let (token_dim, token_scale) = named(symbol)?;
        let power = aequitas_runtime::Exponent::from(i64::from(exponent));
        dimension = dimension.product(&token_dim.power(&power));
        scale *= pow_scale(token_scale, exponent)?;
        saw = true;
    }
    saw.then_some((dimension, scale))
}

fn split_exponent(token: &str) -> Option<(&str, i32)> {
    let (body, exponent_text) = if let Some(index) = token.rfind('-') {
        let (symbol, rest) = token.split_at(index);
        if symbol.is_empty() {
            return None;
        }
        (symbol, Some(rest))
    } else {
        let digits = token
            .char_indices()
            .rev()
            .take_while(|(_, ch)| ch.is_ascii_digit())
            .count();
        if digits == 0 {
            (token, None)
        } else {
            let split = token.len() - digits;
            if split == 0 {
                return None;
            }
            (token.split_at(split).0, Some(token.split_at(split).1))
        }
    };
    let exponent = match exponent_text {
        None => 1,
        Some(text) => text.parse().ok()?,
    };
    Some((body, exponent))
}

fn pow_scale(scale: f64, exponent: i32) -> Option<f64> {
    if exponent == 0 {
        return Some(1.0);
    }
    let powered = scale.powi(exponent);
    (powered.is_finite() && powered > 0.0).then_some(powered)
}

fn named(symbol: &str) -> Option<(RuntimeDimension, f64)> {
    let entry = |dimension: RuntimeDimension, scale: f64| (dimension, scale);
    Some(match symbol {
        "m" | "meter" | "metre" | "meters" | "metres" => entry(
            RuntimeDimension::of::<dimensions::Length>(),
            <Meter as LinearUnit<dimensions::Length>>::SCALE,
        ),
        "s" | "sec" | "second" | "seconds" => entry(
            RuntimeDimension::of::<dimensions::Time>(),
            <Second as LinearUnit<dimensions::Time>>::SCALE,
        ),
        "kg" => entry(
            RuntimeDimension::of::<dimensions::Mass>(),
            <Kilogram as LinearUnit<dimensions::Mass>>::SCALE,
        ),
        "K" => entry(
            RuntimeDimension::of::<dimensions::ThermodynamicTemperature>(),
            <Kelvin as LinearUnit<dimensions::ThermodynamicTemperature>>::SCALE,
        ),
        "d" | "day" | "days" => entry(
            RuntimeDimension::of::<dimensions::Time>(),
            <Day as LinearUnit<dimensions::Time>>::SCALE,
        ),
        "h" | "hour" | "hours" => entry(
            RuntimeDimension::of::<dimensions::Time>(),
            <Hour as LinearUnit<dimensions::Time>>::SCALE,
        ),
        "min" | "minute" | "minutes" => entry(
            RuntimeDimension::of::<dimensions::Time>(),
            <Minute as LinearUnit<dimensions::Time>>::SCALE,
        ),
        _ => return None,
    })
}

/// Read a string attribute.
pub(crate) fn string_attr<'a>(
    attributes: &'a [(String, AttributeValue)],
    name: &str,
) -> Option<&'a str> {
    attributes.iter().find_map(|(key, value)| {
        (key == name)
            .then_some(value)
            .and_then(|value| match value {
                AttributeValue::String(text) => Some(text.as_str()),
                _ => None,
            })
    })
}

/// Read a numeric attribute as `f64`.
pub(crate) fn float_attr(attributes: &[(String, AttributeValue)], name: &str) -> Option<f64> {
    attributes.iter().find_map(|(key, value)| {
        (key == name)
            .then_some(value)
            .and_then(|value| match value {
                AttributeValue::Float(number) => Some(*number),
                AttributeValue::Int(number) => Some(*number as f64),
                AttributeValue::Uint(number) => Some(*number as f64),
                _ => None,
            })
    })
}

pub(crate) fn units_name() -> &'static str {
    UNITS_ATTR
}

pub(crate) fn calendar_name() -> &'static str {
    CALENDAR_ATTR
}

pub(crate) fn scale_name() -> &'static str {
    SCALE_FACTOR_ATTR
}

pub(crate) fn offset_name() -> &'static str {
    ADD_OFFSET_ATTR
}

#[cfg(test)]
mod tests {
    use aequitas::systems::si::{
        dimensions,
        quantities::{Length, SurfaceDensity, Time, Velocity},
        units::{Day, KilogramPerSquareMeter, Meter, MeterPerSecond},
    };
    use aequitas_runtime::RuntimeDimension;

    use super::*;

    #[test]
    fn metre_per_second_matches_aequitas() {
        for text in ["m/s", "m s-1"] {
            let unit = CfUnit::parse(text);
            let parsed = unit.parsed().unwrap_or_else(|| panic!("{text}"));
            assert_eq!(
                parsed.dimension(),
                &RuntimeDimension::of::<dimensions::Velocity>()
            );
            let quantity = parsed.si_quantity(3.0);
            assert_eq!(
                quantity.as_base().to_bits(),
                Velocity::<f64>::from_unit::<MeterPerSecond>(3.0)
                    .into_base()
                    .to_bits()
            );
        }
        let metres = CfUnit::parse("m");
        let metres = metres.parsed().expect("m");
        assert_eq!(
            metres.si_quantity(2.0).as_base().to_bits(),
            Length::<f64>::from_unit::<Meter>(2.0).into_base().to_bits()
        );
    }

    #[test]
    fn surface_density_matches_kilogram_per_square_metre() {
        let unit = CfUnit::parse("kg m-2");
        let parsed = unit.parsed().expect("kg m-2");
        assert_eq!(
            parsed.dimension(),
            &RuntimeDimension::of::<dimensions::SurfaceDensity>()
        );
        assert_eq!(
            parsed.si_quantity(4.0).as_base().to_bits(),
            SurfaceDensity::<f64>::from_unit::<KilogramPerSquareMeter>(4.0)
                .into_base()
                .to_bits()
        );
    }

    #[test]
    fn days_since_is_a_duration_not_an_instant() {
        let axis = CfTimeAxis::parse("days since 2000-01-01", Some("noleap")).expect("axis");
        assert_eq!(axis.epoch(), "2000-01-01");
        assert_eq!(axis.calendar(), &Calendar::NoLeap);
        let half_day = axis.duration(0.5);
        assert_eq!(
            half_day.into_base().to_bits(),
            Time::<f64>::from_unit::<Day>(0.5).into_base().to_bits()
        );
    }

    #[test]
    fn unparsed_units_are_kept() {
        let unit = CfUnit::parse("meters per second");
        assert!(unit.parsed().is_none());
        match unit {
            CfUnit::Unparsed(text) => assert_eq!(text, "meters per second"),
            CfUnit::Parsed(_) => panic!("expected the original text"),
        }
    }

    #[test]
    fn packing_uses_the_cf_formula() {
        let packing = Packing {
            scale_factor: 0.01,
            add_offset: 100.0,
        };
        assert_eq!(packing.unpack(5.0), 5.0 * 0.01 + 100.0);
    }
}
