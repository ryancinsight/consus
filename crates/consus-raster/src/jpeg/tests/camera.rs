use super::*;

// Independent, single-component SOF0. One-bit DC category 0 and AC EOB
// consume two bits per block. Four blocks end on a byte boundary.
fn flat(blocks: u8, entropy: &[u8]) -> Vec<u8> {
    let mut b = vec![255, 216, 255, 219, 0, 67, 0];
    b.extend([1; 64]);
    b.extend([255, 192, 0, 11, 8, 0, 8, 0, 8 * blocks, 1, 1, 17, 0]);
    for id in [0, 16] {
        b.extend([255, 196, 0, 20, id, 1]);
        b.extend([0; 16]);
    }
    b.extend([255, 218, 0, 8, 1, 1, 0, 0, 63, 0]);
    b.extend(entropy);
    b.extend([255, 217]);
    b
}

#[test]
fn camera_tail_needs_exact_alignment_and_final_eoi() {
    let expected = decode(&flat(4, &[0]), limits()).unwrap();
    let camera = flat(4, &[0, 255, 0]);
    assert_eq!(decode_camera(&camera, limits()).unwrap().0, expected);
    assert_eq!(
        decode_with_optics(&camera, limits()).unwrap_err().kind(),
        DecodeErrorKind::Malformed
    );
    assert_eq!(
        decode(&flat(4, &[0, 255, 255]), limits()).unwrap(),
        expected
    );
    assert!(decode(&flat(1, &[63]), limits()).is_ok());
    for bad in [
        flat(1, &[62]),
        flat(1, &[63, 255, 0]),
        flat(4, &[0, 255, 0, 255, 0]),
        flat(4, &[0, 255, 255, 0]),
        flat(4, &[0, 255, 0, 255, 254, 0, 2]),
        flat(4, &[0, 1]),
        flat(4, &[]),
        camera[..camera.len() - 2].to_vec(),
        [camera.as_slice(), &[0]].concat(),
    ] {
        assert_eq!(
            decode_camera(&bad, limits()).unwrap_err().kind(),
            DecodeErrorKind::Malformed
        );
    }
    let mut extended = camera;
    extended[72] = 193;
    assert_eq!(
        decode_camera(&extended, limits()).unwrap_err().kind(),
        DecodeErrorKind::Malformed
    );
}

#[test]
fn application_segments_are_borrowed_bounded_and_opt_in() {
    let plain = flat(4, &[0]);
    let expected = decode_with_optics(&plain, limits()).unwrap();
    for code in (226..=237).chain([239]) {
        let app = |p: &[u8]| {
            let len = u16::try_from(p.len() + 2).unwrap().to_be_bytes();
            [&plain[..2], &[255, code], &len, p, &plain[2..]].concat()
        };
        let marked = app(&[255, 217, 255, 218]);
        assert_eq!(
            decode(&marked, limits()).unwrap_err().kind(),
            DecodeErrorKind::Unsupported
        );
        assert_eq!(decode_camera(&marked, limits()).unwrap(), expected);
        for len in [0, 1, 65535u16] {
            let mut broken = marked.clone();
            broken[4..6].copy_from_slice(&len.to_be_bytes());
            assert_eq!(
                decode_camera(&broken, limits()).unwrap_err().kind(),
                DecodeErrorKind::Malformed
            );
        }
        if code == 226 {
            for signature in [b"ICC_PROFILE\0".as_slice(), b"MPF\0"] {
                assert_eq!(
                    decode_camera(&app(signature), limits()).unwrap_err().kind(),
                    DecodeErrorKind::Unsupported
                );
            }
        }
        let full = app(&vec![255; 65533]);
        assert_eq!(decode_camera(&full, limits()).unwrap(), expected);
        for cap in [
            DecodeLimits {
                max_encoded_bytes: full.len() - 1,
                ..limits()
            },
            DecodeLimits {
                max_pixels: 255,
                ..limits()
            },
            DecodeLimits {
                max_dimension: 31,
                ..limits()
            },
            DecodeLimits {
                max_working_bytes: 4095,
                ..limits()
            },
        ] {
            assert_eq!(
                decode_camera(&full, cap).unwrap_err().kind(),
                DecodeErrorKind::TooLarge
            );
        }
    }
}

#[test]
fn stuffed_byte_containing_real_data_must_be_consumed() {
    // DC 0, three ZRL codes (0), then run=14,size=9 (10) at k=63.
    // Seven magnitude bits and the single one-bit pad form the final FF.
    let mut b = flat(1, &[0b00001011, 255, 0]);
    let ac = b.windows(2).rposition(|x| x == [255, 196]).unwrap();
    b[ac + 3] = 21;
    b[ac + 6] = 1;
    b.splice(ac + 21..ac + 22, [0xf0, 0xe9]);
    let decoded = decode(&b, limits()).unwrap();
    assert_eq!(decode_camera(&b, limits()).unwrap().0, decoded);
    b.truncate(b.len() - 4);
    b.extend([255, 217]);
    assert!(decode_camera(&b, limits()).is_err());
}

#[test]
fn camera_working_storage_includes_planes() {
    let jpeg = encode_gray(&[128; 4096], 64, 64, 95).unwrap();
    let tiny = DecodeLimits {
        max_working_bytes: 4096,
        ..limits()
    };
    assert_eq!(
        decode_camera(&jpeg, tiny).unwrap_err().kind(),
        DecodeErrorKind::TooLarge
    );
}

#[test]
fn camera_does_not_skip_surplus_bytes_at_restart() {
    let mut bytes = flat(8, &[0, 255, 208, 0]);
    let sos = bytes.windows(2).position(|w| w == [255, 218]).unwrap();
    bytes.splice(sos..sos, [255, 221, 0, 4, 0, 4]);
    assert_eq!(
        decode_camera(&bytes, limits()).unwrap().0.pixels(),
        &[128; 512]
    );
    let rst = bytes.windows(2).position(|w| w == [255, 208]).unwrap();
    bytes.splice(rst..rst, [255, 0]);
    assert_eq!(
        decode_camera(&bytes, limits()).unwrap_err().kind(),
        DecodeErrorKind::Malformed
    );
    assert_eq!(
        decode(&bytes, limits()).unwrap_err().kind(),
        DecodeErrorKind::Malformed
    );
}

#[test]
fn camera_base_only_ignores_recognized_xmp() {
    let plain = flat(4, &[0]);
    let mut sample = plain.clone();
    let payload = b"http://ns.adobe.com/xap/1.0/\0<x/>";
    let n = u16::try_from(payload.len() + 2).unwrap().to_be_bytes();
    let segment = [&[255, 225][..], &n, payload].concat();
    sample.splice(2..2, segment.iter().copied());
    assert!(decode_camera(&sample, limits()).is_err());
    assert_eq!(
        decode_camera_base(&sample, limits()).unwrap(),
        decode_with_optics(&plain, limits()).unwrap()
    );
    sample.splice(2..2, segment);
    assert!(decode_camera_base(&sample, limits()).is_err());
}

fn app(marker: u8, payload: &[u8]) -> Vec<u8> {
    let size = u16::try_from(payload.len() + 2).unwrap().to_be_bytes();
    [&[255, marker][..], &size, payload].concat()
}

#[test]
fn camera_base_bounds_profile_and_mpf() {
    let plain = flat(4, &[0]);
    let mut icc = b"ICC_PROFILE\0\x01\x01".to_vec();
    let mut profile = [0; 132];
    profile[..4].copy_from_slice(&132u32.to_be_bytes());
    profile[16..20].copy_from_slice(b"RGB ");
    profile[36..40].copy_from_slice(b"acsp");
    icc.extend(profile);
    let mut single = plain.clone();
    single.splice(2..2, app(226, &icc));
    assert!(decode_camera(&single, limits()).is_err());
    assert!(decode_camera_base(&single, limits()).is_ok());
    single.splice(2..2, app(226, &icc));
    assert!(decode_camera_base(&single, limits()).is_err());
    for position in [12, 13, 17, 30, 50] {
        let mut bad = plain.clone();
        icc[position] ^= 1;
        bad.splice(2..2, app(226, &icc));
        assert!(decode_camera_base(&bad, limits()).is_err());
        icc[position] ^= 1;
    }

    let mut aux = flat(4, &[0]);
    aux.splice(
        2..2,
        app(
            225,
            b"http://ns.adobe.com/xap/1.0/\0http://ns.adobe.com/hdr-gain-map/1.0/",
        ),
    );
    let xmp = format!(
        "http://ns.adobe.com/xap/1.0/\0Item:Semantic=\"GainMap\" Item:Length=\"{}\"",
        aux.len()
    );
    let mut pair = plain.clone();
    pair.splice(2..2, app(225, xmp.as_bytes()));
    let mut index=b"MPF\0MM\0*\0\0\0\x08\0\x03\xb0\0\0\x07\0\0\0\x040100\xb0\x01\0\x04\0\0\0\x01\0\0\0\x02\xb0\x02\0\x07\0\0\0\x20\0\0\0\x32\0\0\0\0".to_vec();
    let end = u32::try_from(pair.len() + 90).unwrap();
    for field in [
        0x30000,
        end,
        0,
        0,
        0,
        u32::try_from(aux.len()).unwrap(),
        end - 10,
        0,
    ] {
        index.extend(field.to_be_bytes());
    }
    pair.splice(2..2, app(226, &index));
    pair.extend(aux);
    let expected = decode_with_optics(&plain, limits()).unwrap();
    assert_eq!(decode_camera_base(&pair, limits()).unwrap(), expected);
    assert!(decode_camera(&pair, limits()).is_err());
    let start = end as usize;
    for pos in [
        6 + 58,
        6 + 77,
        6 + 81,
        start - 1,
        start + 3,
        start + 4,
        start + 6,
        pair.len() - 1,
    ] {
        pair[pos] ^= 1;
        assert!(decode_camera_base(&pair, limits()).is_err(), "{pos}");
        pair[pos] ^= 1;
    }
    pair.extend([255, 217]);
    assert!(decode_camera_base(&pair, limits()).is_err());
}
