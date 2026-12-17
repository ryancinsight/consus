//! Named aequitas units that a FITS or UDUNITS token can name.
//!
//! Every scale is [`LinearUnit::SCALE`] (or the scale of an aequitas
//! [`Prefixed`] unit). ASCII spellings that are not the aequitas symbol
//! (`um`, `days`, `arcmin`) reuse that scale; they are not a second
//! conversion table.

use alloc::vec::Vec;

use aequitas::systems::si::{
    dimensions,
    units::{
        Ampere, Angstrom, Arcminute, Arcsecond, AstronomicalUnit, Bar, Becquerel, Candela,
        Centimeter, Coulomb, Day, Degree, ElectronVolt, Farad, Gram, Gray, Hectare, Hertz, Hour,
        Inch, Joule, Kelvin, Kilogram, KilogramPerSquareMeter, Kilohertz, Kilometer, Kilopascal,
        Liter, Megahertz, Megapascal, Meter, MeterPerSecond, Millimeter, Millisecond, Minute, Mole,
        Nanometer, Newton, Ohm, One, Pascal, Radian, Second, Siemens, Sievert, Steradian, Tesla,
        Tonne, Volt, Watt,
    },
};
use aequitas::unit::{LinearUnit, Prefixed, prefixes};
use aequitas_runtime::RuntimeDimension;

/// One catalog row: the token text, the SI dimension, and the multiplier
/// from that token to coherent SI.
#[derive(Clone)]
pub(super) struct CatalogEntry {
    pub(super) symbol: &'static str,
    pub(super) dimension: RuntimeDimension,
    pub(super) scale: f64,
}

pub(super) fn catalog() -> Vec<CatalogEntry> {
    let mut entries = Vec::new();
    let meter = push::<dimensions::Length, Meter>(&mut entries);
    push::<dimensions::Mass, Kilogram>(&mut entries);
    push::<dimensions::Time, Second>(&mut entries);
    push::<dimensions::ElectricCurrent, Ampere>(&mut entries);
    push::<dimensions::ThermodynamicTemperature, Kelvin>(&mut entries);
    push::<dimensions::AmountOfSubstance, Mole>(&mut entries);
    push::<dimensions::LuminousIntensity, Candela>(&mut entries);
    push::<dimensions::Angle, Radian>(&mut entries);
    push::<dimensions::Frequency, Hertz>(&mut entries);
    push::<dimensions::Force, Newton>(&mut entries);
    push::<dimensions::Pressure, Pascal>(&mut entries);
    push::<dimensions::Energy, Joule>(&mut entries);
    push::<dimensions::Power, Watt>(&mut entries);
    push::<dimensions::ElectricCharge, Coulomb>(&mut entries);
    push::<dimensions::ElectricPotential, Volt>(&mut entries);
    push::<dimensions::ElectricalImpedance, Ohm>(&mut entries);
    push::<dimensions::ElectricConductance, Siemens>(&mut entries);
    push::<dimensions::Capacitance, Farad>(&mut entries);
    push::<dimensions::MagneticFluxDensity, Tesla>(&mut entries);
    push::<dimensions::Length, Millimeter>(&mut entries);
    push::<dimensions::Length, Nanometer>(&mut entries);
    push::<dimensions::Length, Centimeter>(&mut entries);
    push::<dimensions::Length, Kilometer>(&mut entries);
    push::<dimensions::Time, Millisecond>(&mut entries);
    push::<dimensions::Time, Minute>(&mut entries);
    let hour = push::<dimensions::Time, Hour>(&mut entries);
    let day = push::<dimensions::Time, Day>(&mut entries);
    let degree = push::<dimensions::Angle, Degree>(&mut entries);
    let arcminute = push::<dimensions::Angle, Arcminute>(&mut entries);
    let arcsecond = push::<dimensions::Angle, Arcsecond>(&mut entries);
    // FITS 4.0 Table 28 uses `a` for the Julian year, not the are. The are's
    // symbol is that same letter, so it is omitted. `ha` (hectare) stays.
    push::<dimensions::Area, Hectare>(&mut entries);
    push::<dimensions::Volume, Liter>(&mut entries);
    push::<dimensions::Mass, Gram>(&mut entries);
    push::<dimensions::Mass, Tonne>(&mut entries);
    push::<dimensions::Length, Angstrom>(&mut entries);
    push::<dimensions::Length, Inch>(&mut entries);
    push::<dimensions::Length, AstronomicalUnit>(&mut entries);
    push::<dimensions::Frequency, Kilohertz>(&mut entries);
    push::<dimensions::Frequency, Megahertz>(&mut entries);
    push::<dimensions::Pressure, Kilopascal>(&mut entries);
    push::<dimensions::Pressure, Megapascal>(&mut entries);
    push::<dimensions::Pressure, Bar>(&mut entries);
    push::<dimensions::Dimensionless, One>(&mut entries);
    push::<dimensions::Velocity, MeterPerSecond>(&mut entries);
    push::<dimensions::SurfaceDensity, KilogramPerSquareMeter>(&mut entries);
    push::<dimensions::Energy, ElectronVolt>(&mut entries);
    push::<dimensions::Activity, Becquerel>(&mut entries);
    push::<dimensions::AbsorbedDose, Gray>(&mut entries);
    push::<dimensions::DoseEquivalent, Sievert>(&mut entries);
    push::<dimensions::SolidAngle, Steradian>(&mut entries);

    push_prefixed::<dimensions::Length, prefixes::Micro, Meter>(&mut entries);
    push_prefixed::<dimensions::Length, prefixes::Deci, Meter>(&mut entries);
    push_prefixed::<dimensions::Length, prefixes::Deca, Meter>(&mut entries);
    push_prefixed::<dimensions::Length, prefixes::Hecto, Meter>(&mut entries);
    push_prefixed::<dimensions::Length, prefixes::Pico, Meter>(&mut entries);
    push_prefixed::<dimensions::Frequency, prefixes::Giga, Hertz>(&mut entries);
    push_prefixed::<dimensions::Mass, prefixes::Milli, Gram>(&mut entries);
    push_prefixed::<dimensions::Mass, prefixes::Micro, Gram>(&mut entries);

    alias(&mut entries, "um", &prefixed_length::<prefixes::Micro>());
    alias(&mut entries, "degrees", &degree);
    alias(&mut entries, "degree", &degree);
    alias(&mut entries, "arcmin", &arcminute);
    alias(&mut entries, "arcsec", &arcsecond);
    alias(
        &mut entries,
        "angstrom",
        &entry_scale::<dimensions::Length, Angstrom>(),
    );
    alias(
        &mut entries,
        "Angstrom",
        &entry_scale::<dimensions::Length, Angstrom>(),
    );
    alias(
        &mut entries,
        "ohm",
        &entry_scale::<dimensions::ElectricalImpedance, Ohm>(),
    );
    alias(
        &mut entries,
        "Ohm",
        &entry_scale::<dimensions::ElectricalImpedance, Ohm>(),
    );
    alias(
        &mut entries,
        "sec",
        &entry_scale::<dimensions::Time, Second>(),
    );
    alias(
        &mut entries,
        "second",
        &entry_scale::<dimensions::Time, Second>(),
    );
    alias(
        &mut entries,
        "seconds",
        &entry_scale::<dimensions::Time, Second>(),
    );
    alias(&mut entries, "day", &day);
    alias(&mut entries, "days", &day);
    alias(&mut entries, "hour", &hour);
    alias(&mut entries, "hours", &hour);
    alias(&mut entries, "hr", &hour);
    alias(
        &mut entries,
        "minute",
        &entry_scale::<dimensions::Time, Minute>(),
    );
    alias(
        &mut entries,
        "minutes",
        &entry_scale::<dimensions::Time, Minute>(),
    );
    alias(
        &mut entries,
        "hertz",
        &entry_scale::<dimensions::Frequency, Hertz>(),
    );
    alias(&mut entries, "meter", &meter);
    alias(&mut entries, "meters", &meter);
    alias(&mut entries, "metre", &meter);
    alias(&mut entries, "metres", &meter);
    entries
}

fn push<D, U>(entries: &mut Vec<CatalogEntry>) -> CatalogEntry
where
    D: aequitas_runtime::StaticDimension,
    U: LinearUnit<D>,
{
    let entry = CatalogEntry {
        symbol: U::SYMBOL,
        dimension: RuntimeDimension::of::<D>(),
        scale: U::SCALE,
    };
    entries.push(entry.clone());
    entry
}

fn push_prefixed<D, P, U>(entries: &mut Vec<CatalogEntry>)
where
    D: aequitas_runtime::StaticDimension,
    Prefixed<P, U>: LinearUnit<D>,
{
    entries.push(CatalogEntry {
        symbol: <Prefixed<P, U> as LinearUnit<D>>::SYMBOL,
        dimension: RuntimeDimension::of::<D>(),
        scale: <Prefixed<P, U> as LinearUnit<D>>::SCALE,
    });
}

fn prefixed_length<P>() -> CatalogEntry
where
    P: aequitas::unit::prefixes::Prefix<Meter>,
    Prefixed<P, Meter>: LinearUnit<dimensions::Length>,
{
    CatalogEntry {
        symbol: <Prefixed<P, Meter> as LinearUnit<dimensions::Length>>::SYMBOL,
        dimension: RuntimeDimension::of::<dimensions::Length>(),
        scale: <Prefixed<P, Meter> as LinearUnit<dimensions::Length>>::SCALE,
    }
}

fn entry_scale<D, U>() -> CatalogEntry
where
    D: aequitas_runtime::StaticDimension,
    U: LinearUnit<D>,
{
    CatalogEntry {
        symbol: U::SYMBOL,
        dimension: RuntimeDimension::of::<D>(),
        scale: U::SCALE,
    }
}

fn alias(entries: &mut Vec<CatalogEntry>, symbol: &'static str, template: &CatalogEntry) {
    entries.push(CatalogEntry {
        symbol,
        dimension: template.dimension.clone(),
        scale: template.scale,
    });
}
