use super::geometry::PixelDensity;
use super::{Coord, DensityUnit, Extent, OpticalExif, Orientation, Rational, parse, parse_optical};
use crate::DecodeErrorKind;

#[derive(Clone, Copy)]
enum FixtureOrder {
    Little,
    Big,
}

impl FixtureOrder {
    fn short_bytes(self, value: u16) -> [u8; 2] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }

    fn long_bytes(self, value: u32) -> [u8; 4] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }
}

fn tiff(orientation: u16, order: FixtureOrder) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(match order {
        FixtureOrder::Little => b"II",
        FixtureOrder::Big => b"MM",
    });
    bytes.extend_from_slice(&order.short_bytes(42));
    bytes.extend_from_slice(&order.long_bytes(8));
    bytes.extend_from_slice(&order.short_bytes(1));
    entry(&mut bytes, order, 0x0112, 3, short(order, orientation));
    bytes.extend_from_slice(&order.long_bytes(0));
    bytes
}

fn entry(bytes: &mut Vec<u8>, order: FixtureOrder, tag: u16, field_type: u16, value: [u8; 4]) {
    entry_with_count(bytes, order, tag, field_type, 1, value);
}

fn entry_with_count(
    bytes: &mut Vec<u8>,
    order: FixtureOrder,
    tag: u16,
    field_type: u16,
    count: u32,
    value: [u8; 4],
) {
    bytes.extend_from_slice(&order.short_bytes(tag));
    bytes.extend_from_slice(&order.short_bytes(field_type));
    bytes.extend_from_slice(&order.long_bytes(count));
    bytes.extend_from_slice(&value);
}

fn short(order: FixtureOrder, value: u16) -> [u8; 4] {
    let [first, second] = order.short_bytes(value);
    [first, second, 0, 0]
}

fn tiff_with_primary_and_thumbnail_density() -> Vec<u8> {
    let order = FixtureOrder::Little;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"II");
    bytes.extend_from_slice(&order.short_bytes(42));
    bytes.extend_from_slice(&order.long_bytes(8));
    bytes.extend_from_slice(&order.short_bytes(4));
    entry(&mut bytes, order, 0x0112, 3, short(order, 6));
    entry(&mut bytes, order, 0x011a, 5, order.long_bytes(62));
    entry(&mut bytes, order, 0x011b, 5, order.long_bytes(70));
    entry(&mut bytes, order, 0x0128, 3, short(order, 2));
    bytes.extend_from_slice(&order.long_bytes(78));
    bytes.extend_from_slice(&order.long_bytes(300));
    bytes.extend_from_slice(&order.long_bytes(1));
    bytes.extend_from_slice(&order.long_bytes(300));
    bytes.extend_from_slice(&order.long_bytes(1));
    bytes.extend_from_slice(&order.short_bytes(4));
    entry(&mut bytes, order, 0x0112, 3, short(order, 1));
    entry(&mut bytes, order, 0x011a, 5, order.long_bytes(132));
    entry(&mut bytes, order, 0x011b, 5, order.long_bytes(140));
    entry(&mut bytes, order, 0x0128, 3, short(order, 2));
    bytes.extend_from_slice(&order.long_bytes(0));
    bytes.extend_from_slice(&order.long_bytes(72));
    bytes.extend_from_slice(&order.long_bytes(1));
    bytes.extend_from_slice(&order.long_bytes(72));
    bytes.extend_from_slice(&order.long_bytes(1));
    bytes
}

fn tiff_with_thumbnail() -> Vec<u8> {
    let order = FixtureOrder::Little;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"II");
    bytes.extend_from_slice(&order.short_bytes(42));
    bytes.extend_from_slice(&order.long_bytes(8));
    bytes.extend_from_slice(&order.short_bytes(1));
    entry(&mut bytes, order, 0x0112, 3, short(order, 4));
    bytes.extend_from_slice(&order.long_bytes(26));
    bytes.extend_from_slice(&order.short_bytes(2));
    entry(&mut bytes, order, 0x0201, 4, order.long_bytes(56));
    entry(&mut bytes, order, 0x0202, 4, order.long_bytes(4));
    bytes.extend_from_slice(&order.long_bytes(0));
    bytes.extend_from_slice(&[0xff, 0xd8, 0xff, 0xd9]);
    bytes
}

fn big_endian_tiff_with_pointer_graph_and_density() -> Vec<u8> {
    let order = FixtureOrder::Big;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MM");
    bytes.extend_from_slice(&order.short_bytes(42));
    bytes.extend_from_slice(&order.long_bytes(8));
    bytes.extend_from_slice(&order.short_bytes(4));
    entry(&mut bytes, order, 0x0112, 3, short(order, 7));
    entry(&mut bytes, order, 0x011a, 5, order.long_bytes(62));
    entry(&mut bytes, order, 0x011b, 5, order.long_bytes(70));
    entry(&mut bytes, order, 0x8769, 4, order.long_bytes(78));
    bytes.extend_from_slice(&order.long_bytes(0));
    bytes.extend_from_slice(&order.long_bytes(300));
    bytes.extend_from_slice(&order.long_bytes(1));
    bytes.extend_from_slice(&order.long_bytes(300));
    bytes.extend_from_slice(&order.long_bytes(1));
    bytes.extend_from_slice(&order.short_bytes(2));
    entry(&mut bytes, order, 0xa001, 3, short(order, 1));
    entry(&mut bytes, order, 0xa005, 4, order.long_bytes(108));
    bytes.extend_from_slice(&order.long_bytes(0));
    bytes.extend_from_slice(&order.short_bytes(1));
    entry_with_count(&mut bytes, order, 0x0001, 2, 4, *b"R98\0");
    bytes.extend_from_slice(&order.long_bytes(0));
    bytes
}

#[test]
fn both_byte_orders_map_all_orientation_values() {
    let expected = [
        Orientation::Normal,
        Orientation::MirrorHorizontal,
        Orientation::RotateHalf,
        Orientation::MirrorVertical,
        Orientation::Transpose,
        Orientation::RotateClockwise,
        Orientation::Transverse,
        Orientation::RotateCounterClockwise,
    ];
    for order in [FixtureOrder::Little, FixtureOrder::Big] {
        for (index, orientation) in expected.into_iter().enumerate() {
            let value = u16::try_from(index + 1).expect("eight orientations fit u16");
            assert_eq!(parse(&tiff(value, order)), Ok(orientation));
        }
    }
}

#[test]
fn source_coordinates_match_all_eight_grid_orders() {
    const EXPECTED: [[(u32, u32); 6]; 8] = [
        [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)],
        [(1, 0), (0, 0), (1, 1), (0, 1), (1, 2), (0, 2)],
        [(1, 2), (0, 2), (1, 1), (0, 1), (1, 0), (0, 0)],
        [(0, 2), (1, 2), (0, 1), (1, 1), (0, 0), (1, 0)],
        [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)],
        [(0, 2), (0, 1), (0, 0), (1, 2), (1, 1), (1, 0)],
        [(1, 2), (1, 1), (1, 0), (0, 2), (0, 1), (0, 0)],
        [(1, 0), (1, 1), (1, 2), (0, 0), (0, 1), (0, 2)],
    ];
    let orientations = [
        Orientation::Normal,
        Orientation::MirrorHorizontal,
        Orientation::RotateHalf,
        Orientation::MirrorVertical,
        Orientation::Transpose,
        Orientation::RotateClockwise,
        Orientation::Transverse,
        Orientation::RotateCounterClockwise,
    ];
    let swaps_axes = [false, false, false, false, true, true, true, true];
    for ((orientation, expected), expected_swaps_axes) in
        orientations.into_iter().zip(EXPECTED).zip(swaps_axes)
    {
        assert_eq!(orientation.swaps_axes(), expected_swaps_axes);
        let (output_width, output_height) = if orientation.swaps_axes() {
            (3, 2)
        } else {
            (2, 3)
        };
        let actual: Vec<_> = (0..output_height)
            .flat_map(|y| (0..output_width).map(move |x| (x, y)))
            .map(|(x, y)| {
                orientation
                    .source_coordinate(
                        Extent {
                            width: 2,
                            height: 3,
                        },
                        Coord { x, y },
                    )
                    .map(|coord| (coord.x, coord.y))
            })
            .collect::<Result<_, _>>()
            .expect("fixture coordinates are in range");
        assert_eq!(actual.as_slice(), expected);
    }
}

#[test]
fn coordinate_mapping_rejects_zero_dimensions_and_output_overflow() {
    for orientation in [Orientation::Normal, Orientation::RotateClockwise] {
        assert_eq!(
            orientation
                .source_coordinate(
                    Extent {
                        width: 0,
                        height: 3
                    },
                    Coord { x: 0, y: 0 }
                )
                .map_err(|error| error.kind()),
            Err(DecodeErrorKind::Malformed)
        );
        assert_eq!(
            orientation
                .source_coordinate(
                    Extent {
                        width: 2,
                        height: 0
                    },
                    Coord { x: 0, y: 0 }
                )
                .map_err(|error| error.kind()),
            Err(DecodeErrorKind::Malformed)
        );
    }
    assert_eq!(
        Orientation::Normal
            .source_coordinate(
                Extent {
                    width: 2,
                    height: 3
                },
                Coord { x: 2, y: 0 }
            )
            .map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
    assert_eq!(
        Orientation::RotateClockwise
            .source_coordinate(
                Extent {
                    width: 2,
                    height: 3
                },
                Coord { x: 3, y: 0 }
            )
            .map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn primary_and_thumbnail_density_have_independent_square_resolutions() {
    assert_eq!(
        parse(&tiff_with_primary_and_thumbnail_density()),
        Ok(Orientation::RotateClockwise)
    );
}

#[test]
fn thumbnail_extent_and_markers_are_validated_without_nested_decoding() {
    let valid = tiff_with_thumbnail();
    assert_eq!(parse(&valid), Ok(Orientation::MirrorVertical));

    let mut dangling = valid.clone();
    dangling[40..42].copy_from_slice(&0x0100_u16.to_le_bytes());
    assert_eq!(
        parse(&dangling).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    let mut truncated = valid;
    truncated[48..52].copy_from_slice(&5_u32.to_le_bytes());
    assert_eq!(
        parse(&truncated).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn big_endian_rationals_and_pointer_graph_preserve_orientation() {
    assert_eq!(
        parse(&big_endian_tiff_with_pointer_graph_and_density()),
        Ok(Orientation::Transverse)
    );
}

#[test]
fn big_endian_rational_and_pointer_extents_are_bounded() {
    let valid = big_endian_tiff_with_pointer_graph_and_density();

    let mut zero_denominator = valid.clone();
    zero_denominator[66..70].copy_from_slice(&0_u32.to_be_bytes());
    assert_eq!(
        parse(&zero_denominator).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    let mut dangling_pointer = valid;
    dangling_pointer[54..58].copy_from_slice(&u32::MAX.to_be_bytes());
    assert_eq!(
        parse(&dangling_pointer).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn malformed_graph_fields_and_presentation_metadata_are_classified() {
    for malformed in [
        Vec::new(),
        b"II\x2a\0\xff\xff\xff\x7f".to_vec(),
        {
            let mut value = tiff(1, FixtureOrder::Little);
            value[12..14].copy_from_slice(&0_u16.to_le_bytes());
            value
        },
        {
            let mut value = tiff(1, FixtureOrder::Little);
            value[14..18].copy_from_slice(&u32::MAX.to_le_bytes());
            value
        },
        tiff(9, FixtureOrder::Little),
    ] {
        assert_eq!(
            parse(&malformed).map_err(|error| error.kind()),
            Err(DecodeErrorKind::Malformed)
        );
    }

    let mut cycle = Vec::new();
    cycle.extend_from_slice(b"II");
    cycle.extend_from_slice(&42_u16.to_le_bytes());
    cycle.extend_from_slice(&8_u32.to_le_bytes());
    cycle.extend_from_slice(&1_u16.to_le_bytes());
    entry(
        &mut cycle,
        FixtureOrder::Little,
        0x8769,
        4,
        8_u32.to_le_bytes(),
    );
    cycle.extend_from_slice(&0_u32.to_le_bytes());
    assert_eq!(
        parse(&cycle).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    let mut profile = tiff(1, FixtureOrder::Little);
    profile[10..12].copy_from_slice(&0x8773_u16.to_le_bytes());
    assert_eq!(
        parse(&profile).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Unsupported)
    );

    let unequal_resolution = [
        0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, 0x03, 0x00, 0x1a, 0x01, 0x05, 0x00, 0x01,
        0x00, 0x00, 0x00, 0x32, 0x00, 0x00, 0x00, 0x1b, 0x01, 0x05, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x3a, 0x00, 0x00, 0x00, 0x28, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x48, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x90, 0x00,
        0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    ];
    assert_eq!(
        parse(&unequal_resolution).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Unsupported)
    );

    let mut missing_vertical_density = unequal_resolution;
    missing_vertical_density[10..12].copy_from_slice(&0x0002_u16.to_le_bytes());
    assert_eq!(
        parse(&missing_vertical_density).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn directory_graph_is_limited_to_sixteen_nodes() {
    let mut graph = Vec::new();
    graph.extend_from_slice(b"II");
    graph.extend_from_slice(&42_u16.to_le_bytes());
    graph.extend_from_slice(&8_u32.to_le_bytes());
    for index in 0..17_u32 {
        graph.extend_from_slice(&1_u16.to_le_bytes());
        entry(
            &mut graph,
            FixtureOrder::Little,
            0x0100,
            4,
            1_u32.to_le_bytes(),
        );
        let next = if index == 16 { 0 } else { 8 + 18 * (index + 1) };
        graph.extend_from_slice(&next.to_le_bytes());
    }
    assert_eq!(
        parse(&graph).map_err(|error| error.kind()),
        Err(DecodeErrorKind::TooLarge)
    );
}

#[test]
fn inch_and_centimetre_densities_agree_through_aequitas_scales() {
    let per_inch = PixelDensity {
        value: Rational::new(254, 1).expect("denominator"),
        unit: DensityUnit::PerInch,
    };
    let per_cm = PixelDensity {
        value: Rational::new(100, 1).expect("denominator"),
        unit: DensityUnit::PerCentimetre,
    };
    assert!(per_inch.agrees_with(per_cm));
    let mismatched = PixelDensity {
        value: Rational::new(300, 1).expect("denominator"),
        unit: DensityUnit::PerCentimetre,
    };
    assert!(!per_inch.agrees_with(mismatched));
    assert!(!per_inch.agrees_with(PixelDensity {
        value: per_inch.value,
        unit: DensityUnit::AspectOnly,
    }));
}

struct TiffBuilder {
    order: FixtureOrder,
    bytes: Vec<u8>,
}

impl TiffBuilder {
    fn new(order: FixtureOrder) -> Self {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(match order {
            FixtureOrder::Little => b"II",
            FixtureOrder::Big => b"MM",
        });
        bytes.extend_from_slice(&order.short_bytes(42));
        bytes.extend_from_slice(&order.long_bytes(8));
        Self { order, bytes }
    }

    fn here(&self) -> u32 {
        u32::try_from(self.bytes.len()).expect("fixture fits u32")
    }

    fn align_even(&mut self) {
        if !self.bytes.len().is_multiple_of(2) {
            self.bytes.push(0);
        }
    }

    fn append_bytes(&mut self, data: &[u8]) -> u32 {
        self.align_even();
        let offset = self.here();
        self.bytes.extend_from_slice(data);
        offset
    }

    fn append_rational(&mut self, numerator: u32, denominator: u32) -> u32 {
        self.align_even();
        let offset = self.here();
        self.bytes
            .extend_from_slice(&self.order.long_bytes(numerator));
        self.bytes
            .extend_from_slice(&self.order.long_bytes(denominator));
        offset
    }

    fn patch_u32(&mut self, offset: usize, value: u32) {
        self.bytes[offset..offset + 4].copy_from_slice(&self.order.long_bytes(value));
    }

    fn write_entry(&mut self, tag: u16, field_type: u16, count: u32, value: [u8; 4]) {
        entry_with_count(&mut self.bytes, self.order, tag, field_type, count, value);
    }

    fn write_inline_ascii(&mut self, tag: u16, data: &[u8]) {
        assert!(data.len() <= 4);
        let mut value = [0_u8; 4];
        value[..data.len()].copy_from_slice(data);
        let count = u32::try_from(data.len()).expect("inline len fits u32");
        self.write_entry(tag, 2, count, value);
    }

    fn write_offset_ascii(&mut self, tag: u16, count: u32, offset: u32) {
        self.write_entry(tag, 2, count, self.order.long_bytes(offset));
    }

    fn write_short(&mut self, tag: u16, value: u16) {
        self.write_entry(tag, 3, 1, short(self.order, value));
    }

    fn write_long(&mut self, tag: u16, value: u32) {
        self.write_entry(tag, 4, 1, self.order.long_bytes(value));
    }

    fn write_rational(&mut self, tag: u16, offset: u32) {
        self.write_entry(tag, 5, 1, self.order.long_bytes(offset));
    }
}

fn build_full_optical_tiff(order: FixtureOrder) -> Vec<u8> {
    let mut b = TiffBuilder::new(order);
    let make_bytes = b"Canon\0";
    let model_bytes = b"EOS R5  \0";

    // IFD0 at offset 8 with 4 entries: Orientation, Make, Model, ExifIFD pointer.
    let ifd0_entries = 4_u16;
    b.bytes.extend_from_slice(&order.short_bytes(ifd0_entries));
    b.write_short(0x0112, 6);
    let make_patch = b.bytes.len() + 8;
    b.write_offset_ascii(0x010f, u32::try_from(make_bytes.len()).expect("len"), 0);
    let model_patch = b.bytes.len() + 8;
    b.write_offset_ascii(0x0110, u32::try_from(model_bytes.len()).expect("len"), 0);
    let exif_ptr_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    b.bytes.extend_from_slice(&order.long_bytes(0)); // next IFD

    let make_off = b.append_bytes(make_bytes);
    let model_off = b.append_bytes(model_bytes);
    b.patch_u32(make_patch, make_off);
    b.patch_u32(model_patch, model_off);

    b.align_even();
    let exif_off = b.here();
    b.patch_u32(exif_ptr_patch, exif_off);

    // ExifIFD with 5 entries.
    b.bytes.extend_from_slice(&order.short_bytes(5));
    let fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    b.write_short(0xa405, 50);
    let fpx_patch = b.bytes.len() + 8;
    b.write_rational(0xa20e, 0);
    let fpy_patch = b.bytes.len() + 8;
    b.write_rational(0xa20f, 0);
    b.write_short(0xa210, 3); // PerCentimetre
    b.bytes.extend_from_slice(&order.long_bytes(0));

    let fl_off = b.append_rational(350, 10);
    // Intentionally unequal X/Y focal-plane resolutions to ensure non-square sensors pass.
    let fpx_off = b.append_rational(22_720, 10);
    let fpy_off = b.append_rational(22_680, 10);
    b.patch_u32(fl_patch, fl_off);
    b.patch_u32(fpx_patch, fpx_off);
    b.patch_u32(fpy_patch, fpy_off);

    b.bytes
}

#[test]
fn optical_exif_parses_both_byte_orders() {
    let expected = OpticalExif {
        make: Some("Canon".to_owned()),
        model: Some("EOS R5".to_owned()),
        focal_length: Some(Rational::new(350, 10).expect("denominator")),
        focal_length_35mm: Some(50),
        focal_plane_x_resolution: Some(Rational::new(22_720, 10).expect("denominator")),
        focal_plane_y_resolution: Some(Rational::new(22_680, 10).expect("denominator")),
        focal_plane_resolution_unit: Some(DensityUnit::PerCentimetre),
    };
    for order in [FixtureOrder::Little, FixtureOrder::Big] {
        let payload = build_full_optical_tiff(order);
        assert_eq!(parse_optical(&payload), Ok(expected.clone()));
        assert_eq!(parse(&payload), Ok(Orientation::RotateClockwise));
    }
}

#[test]
fn optical_exif_handles_inline_ascii_and_trailing_padding() {
    for order in [FixtureOrder::Little, FixtureOrder::Big] {
        let mut b = TiffBuilder::new(order);
        b.bytes.extend_from_slice(&order.short_bytes(2));
        b.write_inline_ascii(0x010f, b"DJI\0");
        b.write_inline_ascii(0x0110, b"M3P\0");
        b.bytes.extend_from_slice(&order.long_bytes(0));
        assert_eq!(
            parse_optical(&b.bytes),
            Ok(OpticalExif {
                make: Some("DJI".to_owned()),
                model: Some("M3P".to_owned()),
                ..OpticalExif::default()
            })
        );

        let mut b = TiffBuilder::new(order);
        b.bytes.extend_from_slice(&order.short_bytes(2));
        b.write_inline_ascii(0x010f, b"SONY"); // 4-byte ASCII without trailing NUL
        b.write_inline_ascii(0x0110, b"A\0\xff\xff"); // non-ASCII after NUL is ignored
        b.bytes.extend_from_slice(&order.long_bytes(0));
        assert_eq!(
            parse_optical(&b.bytes),
            Ok(OpticalExif {
                make: Some("SONY".to_owned()),
                model: Some("A".to_owned()),
                ..OpticalExif::default()
            })
        );

        // Empty / whitespace-only ASCII strings map to None.
        let mut b = TiffBuilder::new(order);
        b.bytes.extend_from_slice(&order.short_bytes(2));
        b.write_inline_ascii(0x010f, b"\0");
        b.write_inline_ascii(0x0110, b"   \0");
        b.bytes.extend_from_slice(&order.long_bytes(0));
        assert_eq!(parse_optical(&b.bytes), Ok(OpticalExif::default()));
    }
}

#[test]
fn optical_exif_handles_missing_and_zero_exif_ifd() {
    // Orientation-only TIFF has all optical fields None.
    assert_eq!(
        parse_optical(&tiff(1, FixtureOrder::Little)),
        Ok(OpticalExif::default())
    );

    // IFD0 Make/Model with zero ExifIFD pointer leaves ExifIFD fields None.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    b.write_inline_ascii(0x010f, b"HP\0\0");
    b.write_long(0x8769, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes),
        Ok(OpticalExif {
            make: Some("HP".to_owned()),
            ..OpticalExif::default()
        })
    );
}

#[test]
fn optical_exif_enforces_ascii_length_cap() {
    let build_with_make_len = |len: usize| {
        let mut b = TiffBuilder::new(FixtureOrder::Little);
        let mut make = vec![b'A'; len];
        if let Some(last) = make.last_mut() {
            *last = 0;
        }
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        let make_patch = b.bytes.len() + 8;
        b.write_offset_ascii(0x010f, u32::try_from(make.len()).expect("len"), 0);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        let make_off = b.append_bytes(&make);
        b.patch_u32(make_patch, make_off);
        b.bytes
    };

    // Exactly 256 bytes (255 chars + NUL) succeeds.
    let at_cap = build_with_make_len(256);
    assert_eq!(
        parse_optical(&at_cap).map(|exif| exif.make.map(|s| s.len())),
        Ok(Some(255))
    );

    // 257 bytes fails with TooLarge in parse_optical, while orientation parse() still succeeds.
    let over_cap = build_with_make_len(257);
    assert_eq!(
        parse_optical(&over_cap).map_err(|error| error.kind()),
        Err(DecodeErrorKind::TooLarge)
    );
    assert_eq!(parse(&over_cap), Ok(Orientation::Normal));
}

#[test]
fn optical_exif_rejects_corrupt_truncated_and_invalid_fields() {
    // Empty / truncated header.
    assert_eq!(
        parse_optical(&[]).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
    assert_eq!(
        parse_optical(b"II\x2a\0\x08").map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Dangling Make offset.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_offset_ascii(0x010f, 10, 200);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Odd Make offset.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_offset_ascii(0x010f, 6, 27);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(b"\0Canon\0");
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Non-ASCII byte before NUL.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_inline_ascii(0x010f, b"A\x80\0");
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Wrong field type for Make.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_short(0x010f, 1);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Zero denominator in FocalLength.
    let mut b = TiffBuilder::new(FixtureOrder::Big);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_rational(0x920a, 44);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.append_rational(50, 0);
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Dangling ExifIFD pointer.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 999);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // FocalPlaneResolutionUnit rejects invalid codes (0, 4) and accepts 1, 2, 3.
    for (code, expected) in [
        (1, Some(DensityUnit::AspectOnly)),
        (2, Some(DensityUnit::PerInch)),
        (3, Some(DensityUnit::PerCentimetre)),
        (0, None),
        (4, None),
    ] {
        let mut b = TiffBuilder::new(FixtureOrder::Little);
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        b.write_long(0x8769, 26);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        b.write_short(0xa210, code);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        let result = parse_optical(&b.bytes);
        if let Some(unit) = expected {
            assert_eq!(
                result,
                Ok(OpticalExif {
                    focal_plane_resolution_unit: Some(unit),
                    ..OpticalExif::default()
                })
            );
        } else {
            assert_eq!(
                result.map_err(|error| error.kind()),
                Err(DecodeErrorKind::Malformed)
            );
        }
    }

    // Truncated FocalLength rational payload.
    let mut full = build_full_optical_tiff(FixtureOrder::Little);
    full.truncate(full.len() - 4);
    assert_eq!(
        parse_optical(&full).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn optical_exif_maps_zero_35mm_to_none_and_rejects_duplicates() {
    // FocalLengthIn35mmFilm == 0 maps to None.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_short(0xa405, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(parse_optical(&b.bytes), Ok(OpticalExif::default()));

    // Duplicate Make where the first is empty must still be rejected.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    b.write_inline_ascii(0x010f, b"\0");
    b.write_inline_ascii(0x010f, b"Fuji");
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Duplicate FocalLengthIn35mmFilm where the first is 0 must still be rejected.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    b.write_short(0xa405, 0);
    b.write_short(0xa405, 35);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Duplicate FocalLength rejected.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    let fl1_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    let fl2_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let off = b.append_rational(50, 1);
    b.patch_u32(fl1_patch, off);
    b.patch_u32(fl2_patch, off);
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Wrong field type for FocalLengthIn35mmFilm and FocalLength rejected.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0xa405, 50);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_short(0x920a, 50);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn optical_exif_ignores_tags_in_wrong_directories() {
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    // IFD0 has a misplaced FocalLength (should be ignored) and points to IFD1 (thumbnail).
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    let fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    let ifd1_patch = b.bytes.len();
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let fl_off = b.append_rational(50, 1);
    b.patch_u32(fl_patch, fl_off);

    b.align_even();
    let ifd1_off = b.here();
    b.patch_u32(ifd1_patch, ifd1_off);
    // IFD1 (Thumbnail) has Make/Model which must be ignored.
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    b.write_inline_ascii(0x010f, b"Fake");
    b.write_inline_ascii(0x0110, b"Bad\0");
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    assert_eq!(parse_optical(&b.bytes), Ok(OpticalExif::default()));
}

#[test]
fn optical_exif_ignores_presentation_metadata_rejections() {
    // Realistic camera payload with uncalibrated color space (AdobeRGB/Display P3),
    // embedded ICC profile, unequal display DPI, R03 interop, out-of-range
    // orientation, and strip-based/incomplete thumbnail IFD1.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    let make_bytes = b"Apple\0";
    let model_bytes = b"iPhone 15\0";

    b.bytes.extend_from_slice(&b.order.short_bytes(9));
    b.write_short(0x0112, 9); // invalid orientation ignored by parse_optical
    let make_patch = b.bytes.len() + 8;
    b.write_offset_ascii(0x010f, u32::try_from(make_bytes.len()).expect("len"), 0);
    let model_patch = b.bytes.len() + 8;
    b.write_offset_ascii(0x0110, u32::try_from(model_bytes.len()).expect("len"), 0);
    let xres_patch = b.bytes.len() + 8;
    b.write_rational(0x011a, 0);
    let yres_patch = b.bytes.len() + 8;
    b.write_rational(0x011b, 0);
    b.write_short(0x0128, 2);
    b.write_long(0x8773, 0x0102_0304); // ICC profile (inline 4 bytes)
    b.write_short(0xa001, 0xffff); // uncalibrated color space
    let exif_ptr_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    let ifd1_patch = b.bytes.len();
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    let make_off = b.append_bytes(make_bytes);
    let model_off = b.append_bytes(model_bytes);
    let xres_off = b.append_rational(72, 1);
    let yres_off = b.append_rational(144, 1);
    b.patch_u32(make_patch, make_off);
    b.patch_u32(model_patch, model_off);
    b.patch_u32(xres_patch, xres_off);
    b.patch_u32(yres_patch, yres_off);

    b.align_even();
    let exif_off = b.here();
    b.patch_u32(exif_ptr_patch, exif_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(6));
    b.write_short(0xa001, 0xffff); // uncalibrated in ExifIFD
    b.write_short(0xa500, 22); // gamma (unsupported in presentation parser)
    b.write_short(0x0211, 1); // YCbCrCoefficients (unsupported in presentation parser)
    let interop_patch = b.bytes.len() + 8;
    b.write_long(0xa005, 0);
    let fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    b.write_short(0xa405, 24);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    let fl_off = b.append_rational(6860, 1000);
    b.patch_u32(fl_patch, fl_off);

    b.align_even();
    let interop_off = b.here();
    b.patch_u32(interop_patch, interop_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_entry(0x0001, 2, 4, *b"R03\0"); // AdobeRGB interop
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let ifd1_off = b.here();
    b.patch_u32(ifd1_patch, ifd1_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(3));
    b.write_long(0x0111, 1); // StripOffsets
    b.write_long(0x0117, 1); // StripByteCounts
    b.write_long(0x0201, 0); // thumbnail offset without length
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    assert_eq!(
        parse_optical(&b.bytes),
        Ok(OpticalExif {
            make: Some("Apple".to_owned()),
            model: Some("iPhone 15".to_owned()),
            focal_length: Some(Rational::new(6860, 1000).expect("denominator")),
            focal_length_35mm: Some(24),
            ..OpticalExif::default()
        })
    );

    // Orientation/presentation parse() must still reject uncalibrated ColorSpace.
    let mut uncalibrated = TiffBuilder::new(FixtureOrder::Little);
    uncalibrated
        .bytes
        .extend_from_slice(&uncalibrated.order.short_bytes(1));
    uncalibrated.write_short(0xa001, 0xffff);
    uncalibrated
        .bytes
        .extend_from_slice(&uncalibrated.order.long_bytes(0));
    assert_eq!(
        parse(&uncalibrated.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Unsupported)
    );
    assert_eq!(
        parse_optical(&uncalibrated.bytes),
        Ok(OpticalExif::default())
    );
}

#[test]
fn optical_exif_scopes_exif_ifd_to_root_only() {
    // IFD0 has no ExifIFD; thumbnail IFD1 has its own 0x8769 which must be ignored.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_inline_ascii(0x010f, b"Cam\0");
    let ifd1_patch = b.bytes.len();
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let ifd1_off = b.here();
    b.patch_u32(ifd1_patch, ifd1_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    let thumb_exif_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let thumb_exif_off = b.here();
    b.patch_u32(thumb_exif_patch, thumb_exif_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    let fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let fl_off = b.append_rational(4, 1);
    b.patch_u32(fl_patch, fl_off);

    assert_eq!(
        parse_optical(&b.bytes),
        Ok(OpticalExif {
            make: Some("Cam".to_owned()),
            ..OpticalExif::default()
        })
    );

    // IFD0 has primary ExifIFD (50mm) whose `next` points to a chained directory
    // containing FocalLengthIn35mmFilm=35, plus IFD1 with its own 0x8769 (4mm).
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    let exif_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    let ifd1_patch = b.bytes.len();
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let exif_off = b.here();
    b.patch_u32(exif_patch, exif_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    let fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    let nested_exif_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    let exif_next_patch = b.bytes.len();
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let fl_off = b.append_rational(50, 1);
    b.patch_u32(fl_patch, fl_off);

    b.align_even();
    let chained_off = b.here();
    b.patch_u32(exif_next_patch, chained_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_short(0xa405, 35);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let nested_off = b.here();
    b.patch_u32(nested_exif_patch, nested_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_short(0xa405, 99);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let ifd1_off = b.here();
    b.patch_u32(ifd1_patch, ifd1_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    let thumb_exif_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));

    b.align_even();
    let thumb_exif_off = b.here();
    b.patch_u32(thumb_exif_patch, thumb_exif_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    let thumb_fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let thumb_fl_off = b.append_rational(4, 1);
    b.patch_u32(thumb_fl_patch, thumb_fl_off);

    assert_eq!(
        parse_optical(&b.bytes),
        Ok(OpticalExif {
            focal_length: Some(Rational::new(50, 1).expect("denominator")),
            ..OpticalExif::default()
        })
    );
}

#[test]
fn optical_exif_rejects_duplicate_and_cyclic_exif_ifd_pointers() {
    // Duplicate ExifIFD pointer where first is zero.
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    b.write_long(0x8769, 0);
    let exif_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.align_even();
    let exif_off = b.here();
    b.patch_u32(exif_patch, exif_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_short(0xa405, 35);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Cycle: IFD0 -> ExifIFD -> IFD0 (offset 8).
    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 8);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );
}

#[test]
fn optical_exif_validates_focal_plane_and_boundary_values() {
    // FocalPlaneXResolution / YResolution count != 1 rejected.
    for tag in [0xa20e, 0xa20f] {
        let mut b = TiffBuilder::new(FixtureOrder::Little);
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        b.write_long(0x8769, 26);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        let patch = b.bytes.len() + 8;
        b.write_entry(tag, 5, 2, [0; 4]);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        let off = b.append_rational(100, 1);
        b.append_rational(200, 1);
        b.patch_u32(patch, off);
        assert_eq!(
            parse_optical(&b.bytes).map_err(|error| error.kind()),
            Err(DecodeErrorKind::Malformed)
        );
    }

    // Duplicate FocalPlaneXResolution / YResolution / FocalPlaneResolutionUnit rejected.
    for tag in [0xa20e, 0xa20f] {
        let mut b = TiffBuilder::new(FixtureOrder::Little);
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        b.write_long(0x8769, 26);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        b.bytes.extend_from_slice(&b.order.short_bytes(2));
        let p1 = b.bytes.len() + 8;
        b.write_rational(tag, 0);
        let p2 = b.bytes.len() + 8;
        b.write_rational(tag, 0);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        let off = b.append_rational(100, 1);
        b.patch_u32(p1, off);
        b.patch_u32(p2, off);
        assert_eq!(
            parse_optical(&b.bytes).map_err(|error| error.kind()),
            Err(DecodeErrorKind::Malformed)
        );
    }

    let mut b = TiffBuilder::new(FixtureOrder::Little);
    b.bytes.extend_from_slice(&b.order.short_bytes(1));
    b.write_long(0x8769, 26);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    b.write_short(0xa210, 2);
    b.write_short(0xa210, 3);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    assert_eq!(
        parse_optical(&b.bytes).map_err(|error| error.kind()),
        Err(DecodeErrorKind::Malformed)
    );

    // Zero denominator in FocalPlaneXResolution / YResolution rejected.
    for tag in [0xa20e, 0xa20f] {
        let mut b = TiffBuilder::new(FixtureOrder::Little);
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        b.write_long(0x8769, 26);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        b.bytes.extend_from_slice(&b.order.short_bytes(1));
        let patch = b.bytes.len() + 8;
        b.write_rational(tag, 0);
        b.bytes.extend_from_slice(&b.order.long_bytes(0));
        let off = b.append_rational(100, 0);
        b.patch_u32(patch, off);
        assert_eq!(
            parse_optical(&b.bytes).map_err(|error| error.kind()),
            Err(DecodeErrorKind::Malformed)
        );
    }

    // Boundary values: FocalLength = 0/1, FocalLengthIn35mmFilm = u16::MAX,
    // exact 256-byte Make without NUL.
    let mut b = TiffBuilder::new(FixtureOrder::Big);
    let make = vec![b'M'; 256];
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    let make_patch = b.bytes.len() + 8;
    b.write_offset_ascii(0x010f, 256, 0);
    let exif_patch = b.bytes.len() + 8;
    b.write_long(0x8769, 0);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let make_off = b.append_bytes(&make);
    b.patch_u32(make_patch, make_off);
    b.align_even();
    let exif_off = b.here();
    b.patch_u32(exif_patch, exif_off);
    b.bytes.extend_from_slice(&b.order.short_bytes(2));
    let fl_patch = b.bytes.len() + 8;
    b.write_rational(0x920a, 0);
    b.write_short(0xa405, u16::MAX);
    b.bytes.extend_from_slice(&b.order.long_bytes(0));
    let fl_off = b.append_rational(0, 1);
    b.patch_u32(fl_patch, fl_off);
    assert_eq!(
        parse_optical(&b.bytes),
        Ok(OpticalExif {
            make: Some("M".repeat(256)),
            focal_length: Some(Rational::new(0, 1).expect("denominator")),
            focal_length_35mm: Some(u16::MAX),
            ..OpticalExif::default()
        })
    );
}

#[test]
fn thumbnail_compression_is_local_scalar_and_bounded() {
    for order in [FixtureOrder::Little, FixtureOrder::Big] {
        for ty in [3, 4] {
            let mut t = tiff(6, order);
            t[22..26].copy_from_slice(&order.long_bytes(26));
            t.extend(order.short_bytes(3));
            entry(
                &mut t,
                order,
                0x103,
                ty,
                if ty == 3 {
                    short(order, 6)
                } else {
                    order.long_bytes(6)
                },
            );
            entry(&mut t, order, 0x201, 4, order.long_bytes(68));
            entry(&mut t, order, 0x202, 4, order.long_bytes(4));
            t.extend([0, 0, 0, 0, 255, 216, 255, 217]);
            assert_eq!(parse(&t), Ok(Orientation::RotateClockwise));
            for (offset, value) in [
                (36, order.long_bytes(0)),
                (32, order.long_bytes(2)),
                (48, order.long_bytes(u32::MAX)),
                (60, order.long_bytes(3)),
                (64, order.long_bytes(26)),
                (68, [255, 216, 255, 218]),
            ] {
                let mut bad = t.clone();
                bad[offset..offset + 4].copy_from_slice(&value);
                assert!(super::parse_optics(&bad).is_err());
            }
            let mut duplicate = t.clone();
            duplicate[40..42].copy_from_slice(&order.short_bytes(0x103));
            assert_eq!(
                parse(&duplicate).unwrap_err().kind(),
                DecodeErrorKind::Malformed
            );
            t[40..42].copy_from_slice(&order.short_bytes(0x105));
            t[52..54].copy_from_slice(&order.short_bytes(0x106));
            assert_eq!(parse(&t).unwrap_err().kind(), DecodeErrorKind::Malformed);
        }
    }
}

#[test]
fn only_terminal_empty_exif_is_tolerated() {
    let le = FixtureOrder::Little;
    let mut t = tiff(1, le);
    t[10..12].copy_from_slice(&le.short_bytes(0x8769));
    t[12..14].copy_from_slice(&le.short_bytes(4));
    t[18..22].copy_from_slice(&le.long_bytes(26));
    t.extend([0; 6]);
    assert_eq!(parse(&t), Ok(Orientation::Normal));
    for end in 26..32 {
        assert!(parse(&t[..end]).is_err());
    }
    for tag in [0x8825, 0xa005] {
        let mut bad = t.clone();
        bad[10..12].copy_from_slice(&le.short_bytes(tag));
        assert!(parse(&bad).is_err());
    }
    t[28] = 8;
    assert!(parse(&t).is_err());
    assert!(parse_optical(&t).is_err());
    let mut empty = tiff(1, le);
    empty[22] = 26;
    empty.extend([0; 6]);
    assert!(parse(&empty).is_err());
    empty[8] = 0;
    assert!(parse(&empty).is_err());
}
