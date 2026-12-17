//! FITS 4.0 §4.3 product parser.
//!
//! A token is an aequitas unit symbol (longest match) and an optional integer
//! exponent (`s-1`, `m2`, `m**2`, `m^2`). A product of several factors is
//! accepted only when the factors are separated by whitespace, `*` or `.`
//! (FITS 4.0 §4.3). Run-together letters such as `mag` or `mas` are not
//! split into symbols. One `/` divides the numerator from the denominator.
//! A string that is itself an aequitas symbol (`m/s`, `kg/m²`) is that unit,
//! not a split product. The dimensionless symbol `1` is accepted only as the
//! whole string, so a numeric scale (`10 m`, `100 km`, `10**3 m`) stays
//! unparsed. Text that does not match stays unparsed.

use super::catalog::{CatalogEntry, catalog};
use crate::unit::{FitsUnit, ParsedFitsUnit};

pub(super) fn parse_fits_unit(text: &str) -> FitsUnit {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return FitsUnit::Absent;
    }
    let entries = catalog();
    match parse_expression(trimmed, &entries) {
        Some(parsed) => FitsUnit::Parsed(alloc::boxed::Box::new(ParsedFitsUnit::new(
            alloc::string::String::from(trimmed),
            parsed.dimension,
            parsed.scale,
        ))),
        None => FitsUnit::Unparsed(alloc::string::String::from(trimmed)),
    }
}

struct Accumulator {
    dimension: aequitas_runtime::RuntimeDimension,
    scale: f64,
}

fn parse_expression(text: &str, entries: &[CatalogEntry]) -> Option<Accumulator> {
    if let Some(entry) = entries.iter().find(|entry| entry.symbol == text) {
        return Some(Accumulator {
            dimension: entry.dimension.clone(),
            scale: entry.scale,
        });
    }
    if text.matches('/').count() > 1 {
        return None;
    }
    if let Some((numerator, denominator)) = text.split_once('/') {
        let numerator = parse_product(numerator, entries)?;
        let denominator = parse_product(denominator, entries)?;
        return numerator.quotient(denominator);
    }
    parse_product(text, entries)
}

fn parse_product(text: &str, entries: &[CatalogEntry]) -> Option<Accumulator> {
    let mut rest = text.trim();
    if rest.is_empty() {
        return None;
    }
    let mut accumulated = Accumulator::dimensionless();
    loop {
        let (entry, after_symbol) = match_longest(rest, entries)?;
        let (exponent, after_exponent) = parse_exponent(after_symbol)?;
        accumulated.incorporate(entry, exponent)?;
        if after_exponent.trim().is_empty() {
            break;
        }
        // FITS multiplies with an explicit separator. A following letter is
        // another spelling, not another factor (`mag` is not metre·are·gram).
        if !has_explicit_separator(after_exponent) {
            return None;
        }
        let next = skip_separator(after_exponent);
        if next.is_empty() {
            return None;
        }
        rest = next;
    }
    Some(accumulated)
}

/// Whitespace, `*`, `.`, or `·` between factors.
fn has_explicit_separator(text: &str) -> bool {
    let trimmed = text.trim_start();
    trimmed.len() != text.len()
        || trimmed.starts_with('*')
        || trimmed.starts_with('.')
        || trimmed.starts_with('·')
}

fn match_longest<'a>(
    text: &'a str,
    entries: &'a [CatalogEntry],
) -> Option<(&'a CatalogEntry, &'a str)> {
    entries
        .iter()
        .filter(|entry| {
            // `1` is the dimensionless unit only when it is the entire string
            // (handled by the exact-symbol match). Inside a product it would
            // swallow a leading scale (`10 m` → 1^0 · m).
            !entry.symbol.is_empty()
                && !entry.symbol.bytes().all(|byte| byte.is_ascii_digit())
                && text.starts_with(entry.symbol)
        })
        .max_by_key(|entry| entry.symbol.len())
        .map(|entry| {
            let rest = text.get(entry.symbol.len()..).unwrap_or("");
            (entry, rest)
        })
}

fn parse_exponent(rest: &str) -> Option<(i32, &str)> {
    let (body, required) = if let Some(stripped) = rest.strip_prefix("**") {
        (stripped, true)
    } else if let Some(stripped) = rest.strip_prefix('^') {
        (stripped, true)
    } else {
        (rest, false)
    };
    let (body, negative, signed) = if let Some(stripped) = body.strip_prefix('-') {
        (stripped, true, true)
    } else if let Some(stripped) = body.strip_prefix('+') {
        (stripped, false, true)
    } else {
        (body, false, false)
    };
    let digits = body.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 {
        if required || signed {
            return None;
        }
        return Some((1, rest));
    }
    let (number, tail) = body.split_at(digits);
    let magnitude = number.parse::<i32>().ok()?;
    let exponent = if negative {
        magnitude.checked_neg()?
    } else {
        magnitude
    };
    Some((exponent, tail))
}

fn skip_separator(text: &str) -> &str {
    let trimmed = text.trim_start();
    let without_mark = trimmed
        .strip_prefix('*')
        .or_else(|| trimmed.strip_prefix('.'))
        .or_else(|| trimmed.strip_prefix('·'))
        .unwrap_or(trimmed);
    without_mark.trim_start()
}

impl Accumulator {
    fn dimensionless() -> Self {
        use aequitas::systems::si::{dimensions, units::One};
        use aequitas::unit::LinearUnit;
        Self {
            dimension: aequitas_runtime::RuntimeDimension::of::<dimensions::Dimensionless>(),
            scale: <One as LinearUnit<dimensions::Dimensionless>>::SCALE,
        }
    }

    fn incorporate(&mut self, entry: &CatalogEntry, exponent: i32) -> Option<()> {
        use aequitas_runtime::Exponent;
        let power = Exponent::from(i64::from(exponent));
        let dimension = entry.dimension.power(&power);
        let scale = powered_scale(entry.scale, exponent)?;
        self.dimension = self.dimension.product(&dimension);
        self.scale = combine_scales(self.scale, scale)?;
        Some(())
    }

    fn quotient(self, denominator: Self) -> Option<Self> {
        let scale = self.scale / denominator.scale;
        finite_positive(scale).map(|scale| Self {
            dimension: self.dimension.quotient(&denominator.dimension),
            scale,
        })
    }
}

fn powered_scale(scale: f64, exponent: i32) -> Option<f64> {
    use aequitas::systems::si::{dimensions, units::One};
    use aequitas::unit::LinearUnit;
    let one = <One as LinearUnit<dimensions::Dimensionless>>::SCALE;
    if exponent == 0 {
        return Some(one);
    }
    let negative = exponent < 0;
    let mut magnitude = exponent.unsigned_abs();
    let mut factor = one;
    let mut base = scale;
    while magnitude > 0 {
        if magnitude & 1 == 1 {
            factor = combine_scales(factor, base)?;
        }
        magnitude >>= 1;
        if magnitude > 0 {
            base = combine_scales(base, base)?;
        }
    }
    if negative {
        finite_positive(one / factor)
    } else {
        Some(factor)
    }
}

fn combine_scales(left: f64, right: f64) -> Option<f64> {
    finite_positive(left * right)
}

fn finite_positive(value: f64) -> Option<f64> {
    (value.is_finite() && value > 0.0).then_some(value)
}
