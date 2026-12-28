use super::*;
use consus_core::test_support::assert_rejects;
use consus_core::{Error, Selection};
use consus_io::MemCursor;

use crate::datastructure::{FitsBlockAlignment, FitsDataSpan};
use crate::header::parse_header_bytes;
use crate::types::Bitpix;

fn card(text: &str) -> [u8; 80] {
    assert!(text.len() <= 80);
    let mut raw = [b' '; 80];
    raw[..text.len()].copy_from_slice(text.as_bytes());
    raw
}

fn header_bytes(cards: &[&str]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for text in cards {
        bytes.extend_from_slice(&card(text));
    }
    let padded_len = FitsBlockAlignment::padded_len(bytes.len());
    bytes.resize(padded_len, b' ');
    bytes
}

#[test]
fn parses_standard_image_descriptor() {
    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    2",
        "NAXIS1  =                    3",
        "NAXIS2  =                    2",
        "END",
    ]);

    let header = parse_header_bytes(&bytes).unwrap();
    let descriptor = FitsImageDescriptor::from_header(&header).unwrap();

    assert_eq!(descriptor.bitpix(), Bitpix::I16);
    assert_eq!(descriptor.axis_lengths(), &[3, 2]);
    assert_eq!(descriptor.rank(), 2);
    assert_eq!(descriptor.num_image_elements(), 6);
    assert_eq!(descriptor.logical_data_len().unwrap(), 12);
    assert_eq!(descriptor.scaling(), FitsImageScaling::identity());
    assert!(!descriptor.is_random_groups());
}

#[test]
fn parses_scaling_keywords() {
    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                  -32",
        "NAXIS   =                    1",
        "NAXIS1  =                    4",
        "BSCALE  =                  2.5",
        "BZERO   =                 -1.0",
        "BLANK   =                 -999",
        "END",
    ]);

    let header = parse_header_bytes(&bytes).unwrap();
    let descriptor = FitsImageDescriptor::from_header(&header).unwrap();

    assert_eq!(descriptor.to_physical(4.0), 2.5 * 4.0 - 1.0);
    assert_eq!(descriptor.bitpix(), Bitpix::F32);
    assert_eq!(descriptor.logical_data_len().unwrap(), 16);
    assert_eq!(
        descriptor.scaling(),
        FitsImageScaling {
            bscale: crate::unit::Bscale::new(2.5),
            bzero: crate::unit::Bzero::new(-1.0),
            blank: Some(-999),
        }
    );
}

#[test]
fn parses_random_groups_descriptor() {
    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    3",
        "NAXIS1  =                    0",
        "NAXIS2  =                    5",
        "NAXIS3  =                    7",
        "GROUPS  =                    T",
        "PCOUNT  =                    2",
        "GCOUNT  =                    3",
        "END",
    ]);

    let header = parse_header_bytes(&bytes).unwrap();
    let descriptor = FitsImageDescriptor::from_header(&header).unwrap();

    assert!(descriptor.is_random_groups());
    assert_eq!(
        descriptor.random_groups(),
        Some(FitsRandomGroups {
            parameter_count: 2,
            group_count: 3,
        })
    );
    assert_eq!(descriptor.logical_data_len().unwrap(), (2 + 35) * 3 * 2);
}

#[test]
fn rejects_random_groups_without_zero_naxis1() {
    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                    2",
        "NAXIS1  =                    4",
        "NAXIS2  =                    5",
        "GROUPS  =                    T",
        "PCOUNT  =                    1",
        "GCOUNT  =                    2",
        "END",
    ]);

    let header = parse_header_bytes(&bytes).unwrap();
    let error = FitsImageDescriptor::from_header(&header).unwrap_err();
    assert!(matches!(error, Error::InvalidFormat { .. }));
}

#[test]
fn reads_full_raw_image_payload() {
    let descriptor =
        FitsImageDescriptor::new(Bitpix::U8, vec![4], FitsImageScaling::identity(), None);
    let span = FitsDataSpan::new(0, 4).unwrap();
    let image = FitsImageData::new(descriptor, span);

    let reader = MemCursor::from_bytes(vec![10, 20, 30, 40]);
    let mut buf = [0u8; 4];
    let read = image.read_all(&reader, &mut buf).unwrap();

    assert_eq!(read, 4);
    assert_eq!(buf, [10, 20, 30, 40]);
}

#[test]
fn read_selection_supports_all_and_none_only() {
    let descriptor =
        FitsImageDescriptor::new(Bitpix::U8, vec![2, 2], FitsImageScaling::identity(), None);
    let span = FitsDataSpan::new(0, 4).unwrap();
    let image = FitsImageData::new(descriptor, span);

    let reader = MemCursor::from_bytes(vec![1, 2, 3, 4]);
    let mut buf = [0u8; 4];

    let read = image
        .read_selection(&reader, &Selection::All, &mut buf)
        .unwrap();
    assert_eq!(read, 4);
    assert_eq!(buf, [1, 2, 3, 4]);

    let read_none = image
        .read_selection(&reader, &Selection::None, &mut buf)
        .unwrap();
    assert_eq!(read_none, 0);
}

#[test]
fn bunit_parses_and_exposure_is_a_duration() {
    use aequitas::systems::si::{quantities::Length, units::Kilometer};

    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                   16",
        "NAXIS   =                    1",
        "NAXIS1  =                    2",
        "BSCALE  =                  1.0",
        "BZERO   =              32768.0",
        "BUNIT   = 'km      '",
        "EXPTIME =                 12.5",
        "DATE-OBS= '2020-01-01'",
        "END",
    ]);
    let header = parse_header_bytes(&bytes).unwrap();
    let descriptor = FitsImageDescriptor::from_header(&header).unwrap();

    assert_eq!(descriptor.to_physical(-1.0), 32767.0);
    let si = descriptor.to_si(1.0).expect("kilometre parses");
    assert_eq!(
        si.as_base().to_bits(),
        Length::<f64>::from_unit::<Kilometer>(descriptor.to_physical(1.0))
            .into_base()
            .to_bits()
    );
    assert_eq!(
        descriptor
            .exposure_time()
            .map(|time| time.in_unit::<aequitas::systems::si::units::Second>()),
        Some(12.5)
    );
    assert_eq!(descriptor.observation_date(), Some("2020-01-01"));
}

#[test]
fn informational_keywords_with_odd_values_do_not_reject_the_image() {
    let cases: &[(&[&str], bool)] = &[
        (&["BUNIT   ="], false),
        (&["DATE-OBS="], false),
        (&["EXPTIME ="], false),
        (&["EXPTIME = 'unknown'"], false),
        (&["BUNIT   =                    1"], false),
        (&["BUNIT   = 'km      '", "EXPTIME =", "DATE-OBS="], true),
    ];
    for (extra, expect_kilometre) in cases {
        let mut cards = vec![
            "SIMPLE  =                    T",
            "BITPIX  =                   16",
            "NAXIS   =                    1",
            "NAXIS1  =                    2",
        ];
        cards.extend_from_slice(extra);
        cards.push("END");
        let header = parse_header_bytes(&header_bytes(&cards)).unwrap();
        let descriptor = FitsImageDescriptor::from_header(&header).unwrap_or_else(|error| {
            panic!("informational keywords must not reject the HDU ({extra:?}): {error}")
        });
        assert_eq!(descriptor.axis_lengths(), &[2]);
        assert!(descriptor.exposure_time().is_none(), "{extra:?}");
        assert!(descriptor.observation_date().is_none(), "{extra:?}");
        let parsed = descriptor
            .bunit()
            .is_some_and(|unit| unit.parsed().is_some());
        assert_eq!(parsed, *expect_kilometre, "{extra:?}");
    }
}

#[test]
fn integer_bzero_cards_of_any_size_parse() {
    // The card text, the nearest f64, and the exact value when it is known.
    let cases: &[(&str, f64, Option<i128>)] = &[
        (
            "BZERO   =  9223372036854775808",
            9_223_372_036_854_775_808.0,
            Some(1 << 63),
        ),
        (
            "BZERO   = 9.223372036854775808E+18",
            9_223_372_036_854_775_808.0,
            Some(1 << 63),
        ),
        ("BZERO   =                -128", -128.0, Some(-128)),
        (
            "BZERO   =     9007199254740993",
            9_007_199_254_740_992.0,
            Some(9_007_199_254_740_993),
        ),
        ("BZERO   = 100000000000000000000", 1e20, None),
    ];
    for &(bzero, nearest, exact) in cases {
        let bytes = header_bytes(&[
            "SIMPLE  =                    T",
            "BITPIX  =                   64",
            "NAXIS   =                    1",
            "NAXIS1  =                    2",
            "BSCALE  =                    1",
            bzero,
            "END",
        ]);
        let header = parse_header_bytes(&bytes).unwrap();
        let descriptor = FitsImageDescriptor::from_header(&header).unwrap();
        assert_eq!(descriptor.scaling().bzero.offset(), nearest, "{bzero}");
        assert_eq!(descriptor.scaling().bzero.integer(), exact, "{bzero}");
        assert_eq!(
            descriptor.to_physical_integer(5),
            exact.map(|zero| zero + 5),
            "{bzero}"
        );
    }
}

#[test]
fn naxis_zero_has_no_elements() {
    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                  -64",
        "NAXIS   =                    0",
        "END",
    ]);
    let header = parse_header_bytes(&bytes).unwrap();
    let descriptor = FitsImageDescriptor::from_header(&header).unwrap();
    assert_eq!(descriptor.rank(), 0);
    assert_eq!(descriptor.shape().num_elements(), 0);
    assert_eq!(descriptor.num_image_elements(), 0);
    assert_eq!(descriptor.logical_data_len().unwrap(), 0);
}

#[test]
fn an_overflowing_axis_product_is_an_error() {
    let descriptor = FitsImageDescriptor::new(
        Bitpix::U8,
        vec![usize::MAX, 2],
        FitsImageScaling::identity(),
        None,
    );
    assert!(matches!(
        descriptor.logical_data_len(),
        Err(Error::Overflow)
    ));
}

#[test]
fn naxis_outside_the_standard_range_is_rejected_before_allocating() {
    // FITS 4.0 section 4.4.1.1: 0 to 999. When the card sized the axis list
    // directly, the first value panicked and the second reserved 8 GB.
    for naxis in ["9223372036854775807", "1000000000", "1000", "-1"] {
        let card = alloc::format!("NAXIS   = {naxis:>20}");
        let bytes = header_bytes(&[
            "XTENSION= 'IMAGE   '",
            "BITPIX  =                    8",
            &card,
            "END",
        ]);
        let header = crate::file::types::parse_extension_header_bytes(&bytes).unwrap();
        assert_rejects(
            &FitsImageDescriptor::from_header(&header),
            "invalid format: NAXIS must be an integer from 0 to 999",
        );
    }

    // 999 is in range. This header fails on its missing axis cards instead.
    let bytes = header_bytes(&[
        "SIMPLE  =                    T",
        "BITPIX  =                    8",
        "NAXIS   =                  999",
        "END",
    ]);
    let header = parse_header_bytes(&bytes).unwrap();
    assert_rejects(
        &FitsImageDescriptor::from_header(&header),
        "invalid format: missing required FITS keyword: NAXIS1",
    );
}

#[test]
fn an_encoded_header_is_that_of_the_image() {
    use crate::{file::FitsFile, hdu::FitsHduPayload};

    for axes in [&[][..], &[3, 2], &[1, 2, 1, 2, 1, 2, 1, 2, 1]] {
        let mut file = Vec::new();
        for primary in [true, false] {
            let header = encode_image_header(Bitpix::F32, axes, primary).expect("header");
            assert_eq!(header.len(), 2880);
            file.extend(header);
            if !axes.is_empty() {
                file.extend([0; 2880]);
            }
        }
        let file = FitsFile::open(consus_io::MemCursor::from_bytes(file)).expect("open");
        assert_eq!(file.hdu_count(), 2);
        for index in 0..2 {
            let FitsHduPayload::Image(image) = file.hdu(index).expect("HDU").payload() else {
                panic!("not an image");
            };
            assert_eq!(image.bitpix(), Bitpix::F32);
            let expected = if axes.is_empty() { &[0][..] } else { axes };
            assert_eq!(image.shape().current_dims().as_slice(), expected);
        }
    }
    assert!(matches!(
        encode_image_header(Bitpix::U8, &[1; 10], true),
        Err(consus_core::Error::UnsupportedFeature { .. })
    ));
}
