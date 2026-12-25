use aequitas::systems::si::{
    dimensions,
    quantities::{Length, SurfaceDensity, Time, Velocity},
    units::{Day, KilogramPerSquareMeter, Kilometer, Meter, MeterPerSecond},
};
use aequitas::unit::LinearUnit;
use aequitas_runtime::RuntimeDimension;

use super::{Bscale, Bzero, FitsScaling, FitsUnit};

#[test]
fn physical_value_matches_the_fits_formula() {
    let scaling = FitsScaling::from_keywords(Some(2.5), Some(-1.0));
    assert_eq!(scaling.to_physical(4.0), 2.5 * 4.0 + -1.0);
    assert_eq!(scaling.scale_keyword(), Some(2.5));
    assert_eq!(scaling.zero_keyword(), Some(-1.0));

    let identity = FitsScaling::identity();
    assert_eq!(identity.to_physical(-12.0), -12.0);
    assert_eq!(identity.scale_keyword(), None);
    assert_eq!(identity.zero_keyword(), None);
}

#[test]
fn unsigned_sixteen_convention_is_scale_one_zero_32768() {
    let scaling = FitsScaling::from_keywords(Some(1.0), Some(32768.0));
    let stored = -1.0_f64;
    assert_eq!(scaling.to_physical(stored), stored + 32768.0);
}

#[test]
fn unsigned_conventions_are_exact_in_integers() {
    // FITS 4.0 Table 11: BZERO and the range of the type it stands for.
    let cases = [
        (-128, i64::from(u8::MIN), -128, i64::from(u8::MAX), 127),
        (
            1 << 15,
            i64::from(i16::MIN),
            0,
            i64::from(i16::MAX),
            i128::from(u16::MAX),
        ),
        (
            1 << 31,
            i64::from(i32::MIN),
            0,
            i64::from(i32::MAX),
            i128::from(u32::MAX),
        ),
        (1_i128 << 63, i64::MIN, 0, i64::MAX, i128::from(u64::MAX)),
    ];
    for (zero, low, physical_low, high, physical_high) in cases {
        // The same offset reaches here as an integer card or a real card.
        for bzero in [
            u64::try_from(zero).map_or_else(|_| Bzero::from(zero as i64), Bzero::from),
            Bzero::new(zero as f64),
        ] {
            assert_eq!(bzero.integer(), Some(zero));
            let scaling = FitsScaling::from_typed_keywords(None, Some(bzero));
            assert_eq!(scaling.to_physical_integer(low), Some(physical_low));
            assert_eq!(scaling.to_physical_integer(high), Some(physical_high));
        }
    }
}

#[test]
fn integer_zero_above_the_f64_mantissa_is_not_rounded() {
    // 2^53 + 1 and 2^64 - 1 have no f64.
    for zero in [(1_u64 << 53) + 1, u64::MAX] {
        let bzero = Bzero::from(zero);
        assert_eq!(bzero.integer(), Some(i128::from(zero)));
        assert_eq!(bzero.offset(), zero as f64);
        assert_ne!(bzero, Bzero::new(zero as f64));
        let scaling = FitsScaling::from_typed_keywords(Some(Bscale::new(1.0)), Some(bzero));
        assert_eq!(scaling.to_physical_integer(1), Some(i128::from(zero) + 1));
    }
    assert_eq!(
        Bzero::from(i64::MIN + 1).integer(),
        Some(i128::from(i64::MIN) + 1)
    );
    assert_eq!(Bzero::from(32768_u64), Bzero::new(32768.0));
}

#[test]
fn integer_scaling_is_absent_when_the_result_is_not_an_integer() {
    for (scale, zero) in [
        (Some(2.0), Some(0.0)),
        (None, Some(0.5)),
        (None, Some(f64::NAN)),
        (None, Some(f64::INFINITY)),
        // Above 2^64 an integer card is only known to the nearest f64.
        (None, Some(1e30)),
    ] {
        let scaling = FitsScaling::from_keywords(scale, zero);
        assert_eq!(scaling.to_physical_integer(3), None, "{scale:?} {zero:?}");
    }
    assert_eq!(FitsScaling::identity().to_physical_integer(3), Some(3));
}

#[test]
fn metre_and_kilometre_use_aequitas_scales() {
    let metres = FitsUnit::parse("m");
    let parsed = metres.parsed().expect("metre");
    assert_eq!(
        parsed.dimension(),
        &RuntimeDimension::of::<dimensions::Length>()
    );
    assert_eq!(
        parsed.scale_to_si().to_bits(),
        <Meter as LinearUnit<dimensions::Length>>::SCALE.to_bits()
    );

    let declared = 2.5_f64;
    let si = metres.si_quantity(declared).expect("parsed metre");
    assert_eq!(
        si.as_base().to_bits(),
        Length::<f64>::from_unit::<Meter>(declared)
            .into_base()
            .to_bits()
    );

    let kilometres = FitsUnit::parse("km");
    let one_km = kilometres.si_quantity(1.0).expect("parsed kilometre");
    assert_eq!(
        one_km.as_base().to_bits(),
        Length::<f64>::from_unit::<Kilometer>(1.0)
            .into_base()
            .to_bits()
    );
}

#[test]
fn velocity_product_matches_metre_per_second() {
    for text in ["m/s", "m s-1", "m*s-1", "m.s-1"] {
        let unit = FitsUnit::parse(text);
        let parsed = unit
            .parsed()
            .unwrap_or_else(|| panic!("{text} should parse"));
        assert_eq!(
            parsed.dimension(),
            &RuntimeDimension::of::<dimensions::Velocity>(),
            "{text}"
        );
        let quantity = unit.si_quantity(3.0).expect(text);
        assert_eq!(
            quantity.as_base().to_bits(),
            Velocity::<f64>::from_unit::<MeterPerSecond>(3.0)
                .into_base()
                .to_bits(),
            "{text}"
        );
    }
}

#[test]
fn surface_density_product_matches_kilogram_per_square_metre() {
    for text in ["kg/m2", "kg m-2", "kg/m**2"] {
        let unit = FitsUnit::parse(text);
        let parsed = unit
            .parsed()
            .unwrap_or_else(|| panic!("{text} should parse"));
        assert_eq!(
            parsed.dimension(),
            &RuntimeDimension::of::<dimensions::SurfaceDensity>(),
            "{text}"
        );
        let quantity = unit.si_quantity(4.0).expect(text);
        assert_eq!(
            quantity.as_base().to_bits(),
            SurfaceDensity::<f64>::from_unit::<KilogramPerSquareMeter>(4.0)
                .into_base()
                .to_bits(),
            "{text}"
        );
    }
}

#[test]
fn day_alias_uses_the_aequitas_day() {
    let days = FitsUnit::parse("days").si_quantity(0.5).expect("days");
    assert_eq!(
        days.as_base().to_bits(),
        Time::<f64>::from_unit::<Day>(0.5).into_base().to_bits()
    );
}

#[test]
fn run_together_fits_units_stay_unparsed() {
    // FITS 4.0 §4.3 multiplies only with whitespace, `*` or `.`.
    // `a` is the Julian year in FITS Table 28, not the are.
    for text in [
        "mag", "mas", "a", "m2s-2", "yr", "Jy", "ct", "pix", "pc", "erg/s",
    ] {
        let unit = FitsUnit::parse(text);
        assert!(
            unit.parsed().is_none(),
            "{text} must stay unparsed, got a quantity"
        );
        assert!(unit.si_quantity(1.0).is_none(), "{text}");
        assert_eq!(unit.source(), Some(text), "{text}");
    }
}

#[test]
fn numeric_scale_prefixes_stay_unparsed() {
    for text in ["10 m", "100 km", "1000 s", "10", "m 10"] {
        assert!(
            FitsUnit::parse(text).parsed().is_none(),
            "{text} parsed as a quantity"
        );
    }
    assert!(
        FitsUnit::parse("1").parsed().is_some(),
        "bare 1 is the dimensionless unit"
    );
}

#[test]
fn unparsed_text_is_preserved_and_has_no_si_quantity() {
    let unit = FitsUnit::parse("not a unit");
    assert_eq!(unit.source(), Some("not a unit"));
    assert!(unit.parsed().is_none());
    assert!(unit.si_quantity(1.0).is_none());
    assert!(FitsUnit::parse("").source().is_none());
}

#[test]
fn bscale_is_not_a_bzero() {
    let scale = Bscale::new(1.0);
    let zero = Bzero::new(32768.0);
    assert_eq!(scale.ratio(), 1.0);
    assert_eq!(zero.offset(), 32768.0);
    assert_eq!(
        scale.as_dimensionless().into_base().to_bits(),
        1.0_f64.to_bits()
    );
}
