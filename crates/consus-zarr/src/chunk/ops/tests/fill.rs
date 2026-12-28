//! Fill value and checked size arithmetic tests.

use super::super::*;
use crate::chunk::error::ChunkError;
use crate::metadata::{ArrayMetadataV2, FillValue, dtype_to_element_size};
use consus_core::ParseBudget;

#[test]
fn expand_fill_value_test() {
    let fill = FillValue::Float("42.0".to_string());
    let dtype = "<f8";
    let expanded = expand_fill_value(&fill, dtype, 4);
    assert_eq!(expanded.len(), 32); // 4 * 8 bytes
}

#[test]
fn expand_fill_value_float32_one() {
    let fill = FillValue::Float("1.0".to_string());
    let expanded = expand_fill_value(&fill, "<f4", 1);
    assert_eq!(expanded, vec![0x00, 0x00, 0x80, 0x3f]);
}

#[test]
fn expand_fill_value_float64_one() {
    let fill = FillValue::Float("1.0".to_string());
    let expanded = expand_fill_value(&fill, "<f8", 1);
    assert_eq!(expanded, 1.0f64.to_le_bytes().to_vec());
}

/// A hostile element count must be a typed error, not an allocation abort
/// or a multiply-overflow panic: `num_elements × element_size` is bounded
/// by the parser byte ceiling.
#[test]
fn hostile_fill_value_element_count_is_a_typed_error() {
    let fill = FillValue::Float("42.0".to_string());
    let result = try_expand_fill_value(&fill, "<f8", u64::MAX, &ParseBudget::DEFAULT);
    assert!(
        matches!(result, Err(ChunkError::StoreError(_))),
        "a hostile element count must be rejected, got {result:?}"
    );
}

fn element(fill_value: &FillValue, dtype: &str) -> Result<Vec<u8>, ChunkError> {
    fill_element_bytes(fill_value, dtype, dtype_to_element_size(dtype).unwrap())
}

/// The bytes that `zarr-python` 3.5.0 gives an element that was not written, for the fill
/// value in `.zarray`.
#[test]
fn an_unwritten_element_is_that_of_zarr_python() {
    for (dtype, json, expected) in [
        ("<f2", "1.5", "003e"),
        ("<f4", "\"NaN\"", "0000c07f"),
        ("<f8", "\"-Infinity\"", "000000000000f0ff"),
        (">f4", "2.5", "40200000"),
        ("<c8", "[1.0, 2.0]", "0000803f00000040"),
        (
            ">c16",
            "[\"NaN\", \"Infinity\"]",
            "7ff80000000000007ff0000000000000",
        ),
        ("|S5", "\"YWI=\"", "6162000000"),
        ("<U3", "\"a\u{e9}\"", "61000000e900000000000000"),
        ("|V4", "\"YWJjZA==\"", "61626364"),
        ("<M8[ns]", "5", "0500000000000000"),
        ("<M8[s]", "-9223372036854775808", "0000000000000080"),
        (">i4", "-7", "fffffff9"),
        ("|b1", "true", "01"),
        ("<f8", "3", "0000000000000840"),
        ("<i4", "1.0", "01000000"),
        ("<u8", "18446744073709551615", "ffffffffffffffff"),
        ("<f8", "\"0x3ff0000000000000\"", "000000000000f03f"),
        (">i2", "null", "0000"),
        (">M8[ns]", "null", "8000000000000000"),
        ("|b1", "-0.0", "00"),
    ] {
        let document = format!(
            r#"{{"zarr_format": 2, "shape": [3], "chunks": [2], "dtype": "{dtype}",
                "fill_value": {json}, "order": "C", "compressor": null, "filters": null}}"#
        );
        let meta = ArrayMetadataV2::parse(&document)
            .expect(json)
            .to_canonical();
        let element = element(&meta.fill_value, dtype).expect(dtype);
        let expected: Vec<u8> = (0..expected.len() / 2)
            .map(|at| u8::from_str_radix(&expected[2 * at..2 * at + 2], 16).unwrap())
            .collect();
        assert_eq!(element, expected, "{dtype} {json}");
    }
}

#[test]
fn a_number_is_converted_to_the_type_of_the_element() {
    let float = |text: &str| FillValue::Float(text.into());
    let text = |text: &str| FillValue::String(text.into());
    let complex = [(-3.0_f64).to_be_bytes(), [0; 8]].concat();
    assert_eq!(element(&FillValue::Int(-3), ">c16"), Ok(complex));
    assert_eq!(
        element(&float("1.5"), "bfloat16"),
        Ok(0x3FC0_u16.to_ne_bytes().into())
    );
    assert_eq!(
        element(&text("0x7e01"), "float16"),
        Ok(0x7E01_u16.to_ne_bytes().into())
    );
    assert_eq!(
        element(&FillValue::Bool(true), "<f4"),
        Ok(1.0_f32.to_le_bytes().into())
    );
    assert_eq!(element(&FillValue::Int(1), "bool"), Ok(vec![1]));
    assert_eq!(
        element(&text("NaT"), "<m8[s]"),
        Ok(i64::MIN.to_le_bytes().into())
    );
    assert_eq!(
        element(&float("NaN"), "<U3").unwrap()[..8],
        *b"N\0\0\0a\0\0\0"
    );

    for (value, dtype) in [
        (FillValue::Int(300), "|u1"),
        (FillValue::Int(-1), "<u2"),
        (FillValue::Int(-129), "|i1"),
        (FillValue::Uint(u64::MAX), "<i8"),
        (float("0.5"), "<i4"),
        (float("NaN"), "<i4"),
        (FillValue::Int(2), "|b1"),
        (float("1.0"), "<f16"),
        (text("0x7e0"), "<f2"),
        (text("0x+7e00000"), "<f4"),
        (text("[1.0]"), "<c8"),
        (text("[1.0,\"x\"]"), "<c8"),
        (text("YWI"), "|S5"),
        (text("YWJjZA=="), "|S3"),
        (text("abcd"), "<U3"),
    ] {
        let refused = element(&value, dtype);
        assert!(
            matches!(refused, Err(ChunkError::UnsupportedFillValue(_))),
            "{dtype} {value:?}: {refused:?}"
        );
    }
    // Zero is known in every dtype.
    assert_eq!(element(&FillValue::Int(0), "<f16"), Ok(vec![0; 16]));
}

/// A document can state such a dtype, whose elements have no bytes to swap.
#[test]
fn a_dtype_without_bytes_does_not_panic() {
    for dtype in [">c0", ">c1", ">f0", "|i0", ">i0", "<u0", "|S0", "<U0"] {
        for value in [
            FillValue::Float("0.0".into()),
            FillValue::Int(5),
            FillValue::String("[0,0]".into()),
        ] {
            let size = dtype_to_element_size(dtype).unwrap();
            let element = element(&value, dtype);
            assert!(element.map_or(true, |bytes| bytes.len() == size), "{dtype}");
        }
    }
}
