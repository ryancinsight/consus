//! MAT v4 read tests.
use consus_core::test_support::assert_rejects;
use consus_mat::{MatArray, MatNumericClass, loadmat_bytes};

#[test]
fn v4_double_array_shape_and_values() {
    let data = include_bytes!("test_v4.mat");
    let mat = loadmat_bytes(data).expect("v4 parse failed");
    assert_eq!(mat.variables.len(), 1, "expected 1 variable");
    let (name, arr) = &mat.variables[0];
    assert_eq!(name, "A", "variable name");
    if let MatArray::Numeric(na) = arr {
        assert_eq!(na.class, MatNumericClass::Double);
        assert_eq!(na.shape, vec![2, 3]);
        assert_eq!(na.numel(), 6);
        assert_eq!(na.real_data.len(), 6 * 8);
        let vals: Vec<f64> = na
            .real_data
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect();
        assert_eq!(vals, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    } else {
        panic!("expected Numeric array, got {:?}", arr);
    }
}

#[test]
fn v4_empty_slice_returns_error() {
    // An empty byte slice has no MAT header: detect_version returns None -> error.
    let data = [0u8; 0];
    assert!(
        loadmat_bytes(&data).is_err(),
        "empty slice should return error"
    );
}

#[test]
fn v4_truncated_header_returns_error() {
    let data = [0u8; 10];
    let result = loadmat_bytes(&data);
    assert_rejects(
        &result,
        "invalid MAT format: MAT v4 record truncated at header",
    );
}

#[test]
fn v4_sparse_matrix_returns_unsupported_feature_error() {
    // Minimal synthetic v4 sparse record.
    // type_code = 2 (M=0, P=0, T=2 → sparse), mrows=0, ncols=0, imagf=0, namlen=3.
    // With mrows=0 and ncols=0 the parser reads zero data bytes before reaching
    // the matrix_type==2 match arm, which returns UnsupportedFeature.
    let mut data: Vec<u8> = Vec::new();
    data.extend_from_slice(&2u32.to_le_bytes()); // type_code = 2
    data.extend_from_slice(&0u32.to_le_bytes()); // mrows    = 0
    data.extend_from_slice(&0u32.to_le_bytes()); // ncols    = 0
    data.extend_from_slice(&0u32.to_le_bytes()); // imagf    = 0
    data.extend_from_slice(&3u32.to_le_bytes()); // namlen   = 3
    data.extend_from_slice(b"sp\0"); // name

    let err = consus_mat::loadmat_bytes(&data).expect_err("v4 sparse matrix must return Err");
    match err {
        consus_mat::MatError::UnsupportedFeature(message) => {
            assert_eq!(message, "MAT v4 sparse matrices are not supported");
        }
        other => panic!("expected UnsupportedFeature, got {:?}", other),
    }
}

/// One record in the byte order that `machine` (0 = little-endian, 1 =
/// big-endian) declares, with values that are stored as given.
fn v4_record(
    machine: u32,
    precision: u32,
    matrix_type: u32,
    shape: [u32; 2],
    name: &str,
    values: &[u8],
) -> Vec<u8> {
    let type_word = machine * 1000 + precision * 10 + matrix_type;
    let name_length = name.len() as u32 + 1;
    let mut record = Vec::new();
    for word in [type_word, shape[0], shape[1], 0, name_length] {
        record.extend(match machine {
            1 => word.to_be_bytes(),
            _ => word.to_le_bytes(),
        });
    }
    record.extend_from_slice(name.as_bytes());
    record.push(0);
    record.extend_from_slice(values);
    record
}

/// The little- and big-endian bytes of `values`, each converted by `$to`.
macro_rules! both_orders {
    ($values:expr, $to:ty) => {{
        let values = $values.map(|value| value as $to);
        [
            values.map(<$to>::to_le_bytes).concat(),
            values.map(<$to>::to_be_bytes).concat(),
        ]
    }};
}

/// `['abc'; 'XYZ']` in column-major order, in each of the six precisions and
/// both byte orders. scipy.io.loadmat reads the same text from each.
#[test]
fn v4_text_decodes_by_precision_and_byte_order() {
    let codes = [97u8, 88, 98, 89, 99, 90];
    let stored = [
        both_orders!(codes, f64),
        both_orders!(codes, f32),
        both_orders!(codes, i32),
        both_orders!(codes, i16),
        both_orders!(codes, u16),
        both_orders!(codes, u8),
    ];
    for (precision, orders) in stored.iter().enumerate() {
        for (machine, values) in orders.iter().enumerate() {
            let file = v4_record(machine as u32, precision as u32, 1, [2, 3], "t", values);
            let mat = loadmat_bytes(&file).expect("text record");
            let MatArray::Char(text) = &mat.variables[0].1 else {
                panic!("expected Char, got {:?}", mat.variables[0].1);
            };
            assert_eq!(text.shape, [2, 3], "M={machine} P={precision}");
            assert_eq!(text.row_to_string_lossy(0).as_deref(), Some("abc"));
            assert_eq!(text.row_to_string_lossy(1).as_deref(), Some("XYZ"));
        }
    }
}

#[test]
fn v4_text_with_a_value_that_is_no_character_code_returns_an_error() {
    let records = [
        (0, f64::NAN.to_le_bytes().to_vec()),
        (0, 72.5f64.to_le_bytes().to_vec()),
        (0, (-1.0f64).to_le_bytes().to_vec()),
        (0, 65536.0f64.to_le_bytes().to_vec()),
        (1, f32::INFINITY.to_le_bytes().to_vec()),
        (2, 65536i32.to_le_bytes().to_vec()),
        (3, (-1i16).to_le_bytes().to_vec()),
    ];
    for (precision, values) in records {
        assert_rejects(
            &loadmat_bytes(&v4_record(0, precision, 1, [1, 1], "t", &values)),
            "invalid MAT format: MAT v4 text matrix holds a value that is not a character code",
        );
    }
}

/// Every precision of a big-endian file, read to little-endian bytes. The
/// first record is that of issue 303, for which scipy reads `[1.5, -2, 3.25]`.
#[test]
fn v4_big_endian_numeric_records_load() {
    let [_, reals] = both_orders!([1.5, -2.0, 3.25], f64);
    let singles = both_orders!([1.5, -2.0, 3.25], f32);
    let words = both_orders!([-3, 300, 70_000], i32);
    let shorts = both_orders!([-3, 300, 5], i16);
    let unsigned = both_orders!([60_000, 300, 5], u16);
    let bytes = both_orders!([200, 0, 5], u8);
    let mut file = v4_record(1, 0, 0, [1, 3], "p0", &reals);
    for (precision, values) in (1..).zip([&singles, &words, &shorts, &unsigned, &bytes]) {
        let name = format!("p{precision}");
        file.extend(v4_record(1, precision, 0, [1, 3], &name, &values[1]));
    }

    let mat = loadmat_bytes(&file).expect("big-endian file");
    let expected = [
        (
            MatNumericClass::Double,
            both_orders!([1.5, -2.0, 3.25], f64)[0].clone(),
        ),
        (MatNumericClass::Single, singles[0].clone()),
        (MatNumericClass::Int32, words[0].clone()),
        (MatNumericClass::Int16, shorts[0].clone()),
        (MatNumericClass::Uint16, unsigned[0].clone()),
        (MatNumericClass::Uint8, bytes[0].clone()),
    ];
    assert_eq!(mat.variables.len(), expected.len());
    for (index, ((name, array), (class, data))) in mat.variables.iter().zip(expected).enumerate() {
        assert_eq!(name, &format!("p{index}"));
        let MatArray::Numeric(numeric) = array else {
            panic!("expected Numeric, got {array:?}");
        };
        assert_eq!((numeric.class, &numeric.shape[..]), (class, &[1, 3][..]));
        assert_eq!(numeric.real_data, data, "{name}");
    }
}

#[test]
fn v4_type_word_of_no_byte_order_returns_an_error() {
    // 5000 is out of range as written, and 0x88130000 is with its bytes swapped.
    for word in [5000u32, 0x0001_0001] {
        let mut file = word.to_le_bytes().to_vec();
        file.extend_from_slice(&[0; 16]);
        let error = loadmat_bytes(&file).expect_err("no machine has this type word");
        assert_eq!(
            error.to_string(),
            format!(
                "invalid MAT format: MAT v4 type word {} is not valid in either byte order",
                word.swap_bytes()
            )
        );
    }
}
