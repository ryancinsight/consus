//! Compound member parsing tests across layout versions.

use super::*;

#[test]
fn parse_compound_v3_two_members() {
    // Compound with 2 members, total size = 12:
    //   member "x": u32 LE at offset 0
    //   member "y": i64 LE at offset 4

    let num_members: u16 = 2;
    let compound_size: u32 = 12;
    let hdr = dt_header(
        COMPOUND,
        3,
        [
            num_members.to_le_bytes()[0],
            num_members.to_le_bytes()[1],
            0,
        ],
        compound_size,
    );
    let mut msg = hdr.to_vec();

    // Member "x": name, offset (1 byte for size<256), datatype
    msg.extend_from_slice(b"x\0");
    msg.push(0x00); // offset = 0 (1 byte since compound_size=12 < 256)
    msg.extend_from_slice(&int_msg(4, false, true));

    // Member "y": name, offset, datatype
    msg.extend_from_slice(b"y\0");
    msg.push(0x04); // offset = 4
    msg.extend_from_slice(&int_msg(8, true, true));

    let dt = parse_datatype(&msg, &ParseBudget::DEFAULT).unwrap();
    match dt {
        Datatype::Compound { ref fields, size } => {
            assert_eq!(size, 12);
            assert_eq!(fields.len(), 2);

            assert_eq!(fields[0].name, "x");
            assert_eq!(fields[0].offset, 0);
            assert!(matches!(
                fields[0].datatype,
                Datatype::Integer {
                    bits,
                    signed: false,
                    ..
                } if bits.get() == 32
            ));

            assert_eq!(fields[1].name, "y");
            assert_eq!(fields[1].offset, 4);
            assert!(matches!(
                fields[1].datatype,
                Datatype::Integer {
                    bits,
                    signed: true,
                    ..
                } if bits.get() == 64
            ));
        }
        other => panic!("expected Compound, got: {other:?}"),
    }
}

#[test]
fn parse_compound_v1_with_dimensionality() {
    // Version 1 compound with one scalar member (rank=0 dimensionality).
    let num_members: u16 = 1;
    let compound_size: u32 = 4;
    let hdr = dt_header(
        COMPOUND,
        1,
        [
            num_members.to_le_bytes()[0],
            num_members.to_le_bytes()[1],
            0,
        ],
        compound_size,
    );
    let mut msg = hdr.to_vec();

    // Member name "val" + null = 4 bytes, padded to 8.
    msg.extend_from_slice(b"val\0");
    msg.extend_from_slice(&[0u8; 4]); // padding to 8 bytes

    // Byte offset (4 bytes, u32 LE): 0
    msg.extend_from_slice(&0u32.to_le_bytes());

    // Dimensionality: rank(1) + reserved(3) + perm(4) + reserved(4) + 4×dim_sizes(16) = 28 bytes
    // HDF5 spec: always 4 dimension size slots regardless of rank.
    msg.push(0); // rank = 0
    msg.extend_from_slice(&[0u8; 3]); // reserved
    msg.extend_from_slice(&[0u8; 4]); // dimension permutation
    msg.extend_from_slice(&[0u8; 4]); // reserved
    msg.extend_from_slice(&[0u8; 16]); // 4 × u32 dim_sizes (always present)

    // Member datatype: u32 LE
    msg.extend_from_slice(&int_msg(4, false, true));

    let dt = parse_datatype(&msg, &ParseBudget::DEFAULT).unwrap();
    match dt {
        Datatype::Compound { ref fields, size } => {
            assert_eq!(size, 4);
            assert_eq!(fields.len(), 1);
            assert_eq!(fields[0].name, "val");
            assert_eq!(fields[0].offset, 0);
            assert!(matches!(
                fields[0].datatype,
                Datatype::Integer {
                    bits,
                    signed: false,
                    ..
                } if bits.get() == 32
            ));
        }
        other => panic!("expected Compound, got: {other:?}"),
    }
}

/// Version 1 compound of `a: i32` and `d: f32[rank dims]`, of 28 bytes.
///
/// It is what h5py 3.16 writes for the two members without dimensions. With a
/// rank of 2 and dimensions 2 and 3, h5py reads `("d", "<f4", (2, 3))`:
/// tests/data/generate_metadata_fixtures.py, `legacy_messages`.
fn v1_compound(rank: u8, dims: [u32; 4]) -> Vec<u8> {
    let mut msg = dt_header(COMPOUND, 1, [2, 0, 0], 28).to_vec();
    for (name, offset, rank) in [(b'a', 0u32, 0), (b'd', 4, rank)] {
        msg.extend_from_slice(&[name, 0, 0, 0, 0, 0, 0, 0]);
        msg.extend_from_slice(&offset.to_le_bytes());
        msg.extend_from_slice(&[rank, 0, 0, 0]);
        msg.extend_from_slice(&[0; 8]);
        for dim in dims {
            msg.extend_from_slice(&dim.to_le_bytes());
        }
        if name == b'a' {
            msg.extend_from_slice(&int_msg(4, true, true));
        } else {
            msg.extend_from_slice(&dt_header(FLOATING_POINT, 1, [0x20, 31, 0], 4));
            msg.extend_from_slice(&[0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0]);
        }
    }
    msg
}

#[test]
fn v1_member_dimensions_are_an_array() {
    let float = || Datatype::Float {
        bits: 32.try_into().unwrap(),
        byte_order: ByteOrder::LittleEndian,
    };
    for (rank, dims, expected) in [
        (0, [2, 3, 0, 0], float()),
        (
            2,
            [2, 3, 0, 0],
            Datatype::Array {
                base: Box::new(float()),
                dims: vec![2, 3],
            },
        ),
        (
            4,
            [1, 2, 1, 3],
            Datatype::Array {
                base: Box::new(float()),
                dims: vec![1, 2, 1, 3],
            },
        ),
    ] {
        let dt = parse_datatype(&v1_compound(rank, dims), &ParseBudget::DEFAULT).unwrap();
        let Datatype::Compound { fields, size: 28 } = dt else {
            panic!("expected Compound, got: {dt:?}");
        };
        assert_eq!(fields[1].datatype, expected);
        assert_eq!((fields[1].name.as_str(), fields[1].offset), ("d", 4));
    }
}

/// The field has room for 4 dimensions, and `H5O__dtype_decode_helper` rejects
/// a larger rank.
#[test]
fn v1_member_of_rank_5_is_a_format_error() {
    for rank in [5, 255] {
        let error = parse_datatype(&v1_compound(rank, [1; 4]), &ParseBudget::DEFAULT).unwrap_err();
        assert!(matches!(error, Error::InvalidFormat { .. }), "{error:?}");
    }
    let msg = v1_compound(1, [1; 4]);
    // Cut inside the dimensions of the first member.
    let error = parse_datatype(&msg[..40], &ParseBudget::DEFAULT).unwrap_err();
    assert!(matches!(error, Error::InvalidFormat { .. }), "{error:?}");
}

/// The datatype message that h5py 3.16 writes with `libver='earliest'` for
/// `[('a', '<i4'), ('d', '<f4', (2,))]`. Its compound and array have version 2.
#[test]
fn v2_members_have_no_dimensions_field() {
    let msg = [
        &[0x26, 2, 0, 0, 12, 0, 0, 0][..],
        b"a\0\0\0\0\0\0\0",
        &[0, 0, 0, 0],
        &[0x10, 8, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0],
        b"d\0\0\0\0\0\0\0",
        &[4, 0, 0, 0],
        &[0x2A, 0, 0, 0, 8, 0, 0, 0],
        &[1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0],
        &[0x11, 0x20, 31, 0, 4, 0, 0, 0],
        &[0, 0, 32, 0, 23, 8, 0, 23, 127, 0, 0, 0],
    ]
    .concat();
    let dt = parse_datatype(&msg, &ParseBudget::DEFAULT).unwrap();
    let Datatype::Compound { fields, size: 12 } = dt else {
        panic!("expected Compound, got: {dt:?}");
    };
    assert_eq!((fields[0].offset, fields[1].offset), (0, 4));
    assert!(
        matches!(&fields[1].datatype, Datatype::Array { base, dims }
            if dims == &[2] && base.element_size() == Some(4)),
        "{:?}",
        fields[1].datatype
    );
}

// -- Class 7: Reference --------------------------------------------------
