use super::*;
use crate::{
    decode::extend_encoded,
    test_support::assert_rejects,
    types::datatype::{EnumMember, StringEncoding},
};
use ByteOrder::{BigEndian, LittleEndian};
use alloc::{boxed::Box, vec};

fn integer(bits: usize, signed: bool, byte_order: ByteOrder) -> Datatype {
    Datatype::Integer {
        bits: NonZeroUsize::new(bits).unwrap(),
        byte_order,
        signed,
    }
}

fn float(bits: usize, byte_order: ByteOrder) -> Datatype {
    Datatype::Float {
        bits: NonZeroUsize::new(bits).unwrap(),
        byte_order,
    }
}

fn decode<T: NumericElement>(raw: &[u8], datatype: &Datatype) -> Result<Vec<T>> {
    let mut out = Vec::new();
    decode_exact(raw, datatype, &mut out).map(|()| out)
}

/// `value` as every integer type that holds it, in both byte orders.
fn stored(value: i128) -> impl Iterator<Item = (Datatype, Vec<u8>)> {
    [8, 16, 32, 64].into_iter().flat_map(move |bits| {
        let signed = (-(1 << (bits - 1))..1 << (bits - 1)).contains(&value);
        let unsigned = (0..1 << bits).contains(&value);
        let little: Vec<u8> = value.to_le_bytes()[..bits / 8].to_vec();
        let big: Vec<u8> = little.iter().rev().copied().collect();
        [(true, signed), (false, unsigned)]
            .into_iter()
            .filter_map(|(signed, holds)| holds.then_some(signed))
            .flat_map(move |signed| {
                [
                    (integer(bits, signed, LittleEndian), little.clone()),
                    (integer(bits, signed, BigEndian), big.clone()),
                ]
            })
            .collect::<Vec<_>>()
    })
}

/// Compare the conversion of `value` with one through `i128`, which holds every
/// stored integer. `expected` is `None` if `T` does not hold the value.
fn check<T: NumericElement + PartialEq + core::fmt::Debug>(value: i128, expected: Option<T>) {
    for (datatype, raw) in stored(value) {
        let found = decode::<T>(&raw, &datatype);
        let context = format!("{value} from {datatype:?}");
        match expected {
            Some(expected) => assert_eq!(found.expect(&context), [expected], "{context}"),
            None => assert_rejects(
                &found,
                &format!(
                    "datatype mismatch: expected {}, found {value} at element 0",
                    core::any::type_name::<T>()
                ),
            ),
        }
    }
}

#[test]
fn an_integer_converts_to_exactly_the_types_that_hold_it() {
    let mut edges = vec![0];
    for power in [7, 8, 15, 16, 24, 31, 32, 53, 63, 64] {
        for offset in -2..=2 {
            edges.push((1_i128 << power) + offset);
            edges.push(-(1_i128 << power) + offset);
        }
    }
    // One bit more than a significand holds, at either end of it.
    edges.extend([(1 << 25) + 2, (1 << 54) + 2, (1 << 60) + (1 << 7), 3 << 61]);

    let mut checked = 0;
    for value in edges {
        checked += stored(value).count();
        check::<u8>(value, value.try_into().ok());
        check::<i8>(value, value.try_into().ok());
        check::<u16>(value, value.try_into().ok());
        check::<i16>(value, value.try_into().ok());
        check::<u32>(value, value.try_into().ok());
        check::<i32>(value, value.try_into().ok());
        check::<u64>(value, value.try_into().ok());
        check::<i64>(value, value.try_into().ok());
        check::<f32>(
            value,
            (value as f32 as i128 == value).then_some(value as f32),
        );
        check::<f64>(
            value,
            (value as f64 as i128 == value).then_some(value as f64),
        );
    }
    assert!(checked > 400, "{checked}");
}

#[test]
fn a_float_keeps_its_bits_and_widens_exactly() {
    let values = [0.1_f32, -0.0, f32::MIN_POSITIVE / 8.0, f32::INFINITY];
    for order in [LittleEndian, BigEndian] {
        let mut raw = Vec::new();
        extend_encoded(&mut raw, values, order);
        let same: Vec<f32> = decode(&raw, &float(32, order)).unwrap();
        let wide: Vec<f64> = decode(&raw, &float(32, order)).unwrap();
        for ((value, same), wide) in values.iter().zip(same).zip(wide) {
            assert_eq!(value.to_bits(), same.to_bits());
            assert_eq!(f64::from(*value).to_bits(), wide.to_bits());
        }

        let mut raw = Vec::new();
        extend_encoded(&mut raw, [0.1_f64, f64::NAN], order);
        let same: Vec<f64> = decode(&raw, &float(64, order)).unwrap();
        assert_eq!(same[0].to_bits(), 0.1_f64.to_bits());
        assert!(same[1].is_nan());
    }
}

/// 2.0 fits every type, but the conversion is refused for its datatype.
#[test]
fn a_float_does_not_narrow_or_become_an_integer() {
    let narrow = decode::<f32>(&2.0_f64.to_le_bytes(), &float(64, LittleEndian));
    assert_rejects(
        &narrow,
        "datatype mismatch: expected f32, found Float { bits: 64, byte_order: LittleEndian }",
    );
    let integer = decode::<i64>(&2.0_f32.to_le_bytes(), &float(32, LittleEndian));
    assert_rejects(
        &integer,
        "datatype mismatch: expected i64, found Float { bits: 32, byte_order: LittleEndian }",
    );
}

#[test]
fn booleans_and_enumerations_have_the_numbers_that_are_stored() {
    let raw = [0, 1, 1];
    assert_eq!(
        decode::<u8>(&[0, 5, 1], &Datatype::Boolean).unwrap(),
        [0, 1, 1]
    );
    assert_eq!(
        decode::<f64>(&raw, &Datatype::Boolean).unwrap(),
        [0.0, 1.0, 1.0]
    );
    let flags = Datatype::Enum {
        base: Box::new(integer(8, true, LittleEndian)),
        members: ["FALSE", "TRUE"]
            .into_iter()
            .zip(0..)
            .map(|(name, value)| EnumMember {
                name: name.into(),
                value,
            })
            .collect(),
    };
    assert_eq!(decode::<u32>(&raw, &flags).unwrap(), [0, 1, 1]);
}

#[test]
fn other_datatypes_and_partial_elements_are_errors() {
    let text = Datatype::FixedString {
        length: 1,
        encoding: StringEncoding::Ascii,
    };
    assert!(matches!(
        decode::<u8>(b"7", &text),
        Err(Error::DatatypeMismatch { .. })
    ));
    for datatype in [float(16, LittleEndian), integer(128, true, LittleEndian)] {
        assert!(matches!(
            decode::<f64>(&[0; 16], &datatype),
            Err(Error::UnsupportedFeature { .. })
        ));
    }
    assert_rejects(
        &decode::<f64>(&[0; 5], &integer(16, true, LittleEndian)),
        "invalid format: 5 bytes are not a whole number of elements of 2 bytes",
    );
}

#[test]
fn an_error_names_the_position_in_the_output_and_leaves_it_unchanged() {
    let mut out = vec![10_u64, 11];
    decode_exact(&[1, 2], &integer(8, true, LittleEndian), &mut out).unwrap();
    let error = decode_exact(&[3, 0xFF, 0xFE], &integer(8, true, LittleEndian), &mut out);
    assert_rejects(
        &error,
        "datatype mismatch: expected u64, found -1 at element 5",
    );
    assert_eq!(out, [10, 11, 1, 2]);
}

/// In place, the values are those of a decode, bit for bit.
#[test]
fn an_element_that_is_stored_as_itself_converts_in_place() {
    fn check<T: NumericElement + PartialEq + core::fmt::Debug>(bits: usize, stored: Datatype) {
        let raw: Vec<u8> = (0..10 * bits / 8).map(|index| (37 * index) as u8).collect();
        let order = T::stored_order(&stored).expect("same type");
        let mut values = vec![T::default(); 10];
        decode_in_place(&mut values, order, |bytes| {
            bytes.copy_from_slice(&raw);
            Ok(())
        })
        .unwrap();
        let expected = decode::<T>(&raw, &stored).unwrap();
        assert_eq!(encode_elements(&values), encode_elements(&expected));
    }
    for order in [LittleEndian, BigEndian] {
        check::<i8>(8, integer(8, true, order));
        check::<u16>(16, integer(16, false, order));
        check::<i32>(32, integer(32, true, order));
        check::<u64>(64, integer(64, false, order));
        check::<f32>(32, float(32, order));
        check::<f64>(64, float(64, order));
    }
    for other in [
        integer(16, true, LittleEndian),
        integer(32, false, LittleEndian),
        float(16, LittleEndian),
        Datatype::Boolean,
    ] {
        assert_eq!(u16::stored_order(&other), None, "{other:?}");
    }
}

/// The datatype of a type stores and restores its extreme values.
#[test]
fn the_datatype_of_a_type_holds_all_of_it() {
    fn check<T: NumericElement + PartialEq + core::fmt::Debug>(extremes: [T; 2]) {
        let raw = encode_elements(&extremes);
        assert_eq!(decode::<T>(&raw, &T::DATATYPE).unwrap(), extremes);
        assert_eq!(T::DATATYPE.element_size(), Some(size_of::<T>()));
    }
    check([u8::MIN, u8::MAX]);
    check([i8::MIN, i8::MAX]);
    check([u16::MIN, u16::MAX]);
    check([i16::MIN, i16::MAX]);
    check([u32::MIN, u32::MAX]);
    check([i32::MIN, i32::MAX]);
    check([u64::MIN, u64::MAX]);
    check([i64::MIN, i64::MAX]);
    check([f32::MIN, f32::MAX]);
    check([f64::MIN, f64::MAX]);
}
