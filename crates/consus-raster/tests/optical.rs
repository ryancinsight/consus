//! Compare against fixed TIFF wire images without using a Consus writer.
use aequitas::systems::si::units::Millimeter;
use consus_raster::exif::{DensityUnit, Orientation, Rational, parse, parse_optics};
use consus_raster::{DecodeLimits, jpeg};

#[path = "optical/vectors.rs"]
mod vectors;
use vectors::{BE, LE, ROOT_BE, ROOT_LE};

#[test]
fn wire_values_and_strict_prefixes() {
    for t in [LE, BE, ROOT_LE, ROOT_BE] {
        for end in 0..t.len() {
            assert!(parse_optics(&t[..end]).is_err(), "prefix {end}");
        }
        let o = parse_optics(t).unwrap();
        if t.len() == 26 {
            assert_eq!(o.model, Some("Z12"));
            assert_eq!(o.focal_length, None);
            assert_eq!(o.equivalent_35mm, None);
            continue;
        }
        assert_eq!(parse(t).unwrap(), Orientation::RotateClockwise);
        assert_eq!(o.make, Some("ABC"));
        assert_eq!(o.model, Some("Model Z"));
        assert_eq!(o.model.unwrap().as_ptr(), t[128..].as_ptr());
        let f = o.focal_length.unwrap().in_unit::<Millimeter>();
        let eq = o.equivalent_35mm.unwrap().in_unit::<Millimeter>();
        assert!((f - 4.53).abs() < 1e-12 && (eq - 27.0).abs() < 1e-12);
        assert_eq!(o.focal_plane_x, Some(Rational::new(4001, 2).unwrap()));
        assert_eq!(o.focal_plane_y, Some(Rational::new(12001, 6).unwrap()));
        assert_eq!(o.focal_plane_unit, Some(DensityUnit::PerCentimetre));
    }
}

#[test]
fn local_defects_are_isolated() {
    for (i, byte) in [(114, 4), (116, 2), (120, 0)] {
        let mut t = LE.to_vec();
        t[i] = byte;
        let o = parse_optics(&t).unwrap();
        assert_eq!(o.model, Some("Model Z"));
        assert!(o.focal_length.is_some());
        assert!(o.equivalent_35mm.is_none());
        assert_eq!(parse(&t).unwrap(), Orientation::RotateClockwise);
    }
    for (i, byte) in [(115, 4), (119, 2), (121, 0)] {
        let mut t = BE.to_vec();
        t[i] = byte;
        assert!(parse_optics(&t).unwrap().equivalent_35mm.is_none());
    }
    let mut t = LE.to_vec();
    t[140] = 0;
    t[148] = 0;
    t[108] = 99;
    t[135] = b'!';
    let o = parse_optics(&t).unwrap();
    assert!(o.focal_length.is_none() && o.focal_plane_x.is_none());
    assert!(o.focal_plane_unit.is_none() && o.model.is_none());
    assert!(o.focal_plane_y.is_some() && o.equivalent_35mm.is_some());
    for change in [0, 1, 2] {
        let mut t = LE.to_vec();
        match change {
            0 => t[129] = 0,
            1 => t[129] = 255,
            _ => t[24] = 1,
        }
        assert!(parse_optics(&t).unwrap().model.is_none());
    }
    let mut t = LE.to_vec();
    t[100..102].copy_from_slice(&0xa405_u16.to_le_bytes());
    assert!(parse_optics(&t).unwrap().equivalent_35mm.is_none());
    let mut t = LE.to_vec();
    t[54] = 0;
    assert_eq!(parse_optics(&t).unwrap().model, Some("Model Z"));
    t[54] = 8;
    assert!(parse_optics(&t).is_err());
    t[54] = 62;
    t[72..76].fill(255);
    assert!(parse_optics(&t).is_err());
}

#[test]
fn names_are_bounded_and_counts_are_checked() {
    let mut t = LE.to_vec();
    t[30..34].copy_from_slice(&160_u32.to_le_bytes());
    t[26] = 128;
    t.extend_from_slice(&[b'x'; 127]);
    t.push(0);
    assert_eq!(parse_optics(&t).unwrap().model.unwrap().len(), 127);
    t.push(0);
    t[26] = 129;
    assert_eq!(parse_optics(&t).unwrap().model, None);
    assert_eq!(parse_optics(&t).unwrap().make, Some("ABC"));
    t[26..30].fill(255);
    assert!(parse_optics(&t).is_err());
    let mut t = LE.to_vec();
    t[116..120].fill(0);
    assert!(parse_optics(&t).is_err());
    t[116] = 1;
    t[108] = 2;
    assert_eq!(
        parse_optics(&t).unwrap().focal_plane_unit,
        Some(DensityUnit::PerInch)
    );
}

#[test]
fn only_the_direct_exif_pointer_qualifies() {
    let mut t = LE.to_vec();
    t[46..48].copy_from_slice(&0x8825_u16.to_le_bytes());
    assert!(parse_optics(&t).unwrap().focal_length.is_none());
    // Route the real subdirectory through a thumbnail's ExifIFD pointer.
    t[46..48].copy_from_slice(&0x1234_u16.to_le_bytes());
    t[58] = 160;
    t.extend_from_slice(&[1, 0]);
    t.extend_from_slice(&LE[46..58]);
    t.extend_from_slice(&[0; 4]);
    let o = parse_optics(&t).unwrap();
    assert!(o.focal_length.is_none());
    assert_eq!(o.model, Some("Model Z"));
}

#[test]
fn jpeg_paths_agree() {
    let base = jpeg::encode_gray(&[100; 256], 16, 16, 90).unwrap();
    let limits = DecodeLimits {
        max_encoded_bytes: 65536,
        max_dimension: 64,
        max_pixels: 4096,
        max_working_bytes: 1 << 20,
    };
    assert_eq!(
        jpeg::decode_with_optics(&base, limits).unwrap().1,
        consus_raster::exif::OpticalView::default()
    );
    for t in [LE, BE, ROOT_LE, ROOT_BE] {
        let mut j = vec![255, 216, 255, 225];
        j.extend_from_slice(&u16::try_from(t.len() + 8).unwrap().to_be_bytes());
        j.extend_from_slice(b"Exif\0\0");
        j.extend_from_slice(t);
        j.extend_from_slice(&base[2..]);
        let (image, optics) = jpeg::decode_with_optics(&j, limits).unwrap();
        let plain = jpeg::decode(&j, limits).unwrap();
        assert_eq!(optics, parse_optics(t).unwrap());
        assert_eq!(image.orientation(), plain.orientation());
        assert!(image.display_samples().eq(plain.display_samples()));
        let small = DecodeLimits {
            max_encoded_bytes: j.len() - 1,
            ..limits
        };
        assert!(jpeg::decode_with_optics(&j, small).is_err());
        let mut duplicate = j[..12 + t.len()].to_vec();
        duplicate.extend_from_slice(&j[2..]);
        assert!(jpeg::decode_with_optics(&duplicate, limits).is_err());
        assert!(jpeg::decode(&duplicate, limits).is_err());
    }
}
