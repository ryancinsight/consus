#![cfg(feature = "alloc")]

//! Typed reads of whole datasets, from files that libhdf5 wrote.
//!
//! `data/generate_typed_array_fixtures.py` wrote the files. The expected values
//! are here and not read from it.

use consus_core::{Error, Layout, NumericElement, ParseBudget, test_support::assert_rejects};
use consus_hdf5::file::{Hdf5Array, Hdf5File};
use consus_io::{ReadAt, SliceReader};

const FILES: [&[u8]; 2] = [
    include_bytes!("data/typed_arrays_earliest.h5"),
    include_bytes!("data/typed_arrays_latest.h5"),
];

fn files() -> impl Iterator<Item = Hdf5File<SliceReader<'static>>> {
    FILES
        .map(|bytes| Hdf5File::open(SliceReader::new(bytes)).expect("file from libhdf5"))
        .into_iter()
}

fn values<T: NumericElement>(file: &Hdf5File<SliceReader<'_>>, path: &str) -> Vec<T> {
    file.read_array(path).expect(path).into_values()
}

#[test]
fn stored_numbers_of_every_size_and_byte_order_have_their_values() {
    const MAX: i64 = 1 << 53;
    for file in files() {
        assert_eq!(values::<i64>(&file, "numbers/i1"), [-128, 0, 127]);
        assert_eq!(values::<u8>(&file, "numbers/u1"), [0, 1, 255]);
        assert_eq!(
            values::<f32>(&file, "numbers/i2"),
            [-32768.0, -1.0, 32767.0]
        );
        assert_eq!(values::<u64>(&file, "numbers/u2"), [0, 1, 65535]);
        assert_eq!(values::<i32>(&file, "numbers/i4"), [i32::MIN, -1, i32::MAX]);
        assert_eq!(
            values::<i64>(&file, "numbers/u4"),
            [0, 1, i64::from(u32::MAX)]
        );
        assert_eq!(values::<i64>(&file, "numbers/i8"), [-MAX, 0, MAX]);
        assert_eq!(
            values::<f64>(&file, "numbers/i8"),
            [-9_007_199_254_740_992.0, 0.0, 9_007_199_254_740_992.0]
        );
        assert_eq!(values::<u64>(&file, "numbers/u8"), [0, 1, MAX as u64]);
        assert_eq!(values::<u8>(&file, "numbers/flags"), [1, 0, 1]);

        let single = [-0.0_f32, 0.1, f32::INFINITY];
        let bits = |values: Vec<f64>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(values(&file, "numbers/f4")),
            bits(single.map(f64::from).to_vec())
        );
        assert_eq!(
            bits(values(&file, "numbers/f8")),
            bits(vec![-0.0, 0.1, 2.0_f64.powi(60)])
        );
    }
}

#[test]
fn a_value_that_the_type_does_not_hold_is_named() {
    for file in files() {
        assert_rejects(
            &file.read_array::<u64>("numbers/i2"),
            "expected u64, found -32768 at element 0",
        );
        assert_rejects(
            &file.read_array::<f64>("numbers/past_f8"),
            "expected f64, found 9007199254740993 at element 1",
        );
        assert_rejects(
            &file.read_array::<i64>("numbers/past_i8"),
            "expected i64, found 9223372036854775808 at element 1",
        );
        assert_rejects(
            &file.read_array::<f32>("numbers/f8"),
            "expected f32, found Float",
        );
        assert_rejects(
            &file.read_array::<u64>("numbers/f8"),
            "expected u64, found Float",
        );
        assert_rejects(
            &file.read_array::<u8>("text"),
            "expected u8, found FixedString",
        );
        assert!(matches!(
            file.read_array::<f64>("numbers/f2"),
            Err(Error::UnsupportedFeature { .. })
        ));
        // A group is not a dataset.
        assert!(matches!(
            file.read_array::<f64>("numbers"),
            Err(Error::InvalidFormat { .. })
        ));
    }
}

/// Only the middle one of three chunks is stored. An `f32` is read in place, in
/// either byte order, and an `f64` is converted.
#[test]
fn missing_chunks_have_the_fill_value() {
    for file in files() {
        for name in ["sparse_le", "sparse_be"] {
            assert_eq!(values::<f32>(&file, name), [1.5, 1.5, 3.25, -4.0, 1.5]);
            assert_eq!(values::<f64>(&file, name), [1.5, 1.5, 3.25, -4.0, 1.5]);
        }
    }
}

/// A file does not say how large the reference to a variable-length element is.
/// Without a size from the caller, the dataset must not look empty.
#[test]
fn a_variable_length_dataset_is_not_read_without_an_element_size() {
    for file in files() {
        let address = file.open_path("ragged").expect("ragged");
        let dataset = file.dataset_at(address).expect("ragged");
        assert!(matches!(
            file.read_dataset_raw(&dataset, None),
            Err(Error::UnsupportedFeature { .. })
        ));
        // Two references: a length, an address of 8 bytes, and an index.
        let raw = file.read_dataset_raw(&dataset, Some(16)).expect("raw");
        assert_eq!((raw.len(), raw[0], raw[16]), (32, 2, 1));
        assert!(matches!(
            file.read_array::<i32>("ragged"),
            Err(Error::DatatypeMismatch { .. })
        ));
    }
}

/// Elements that have more bits than their number, or floats with another
/// exponent. h5py converts them, and a plain decode of 24-bit -1 gives 16777215.
#[test]
fn numbers_that_a_plain_decode_would_change_are_refused() {
    for file in files() {
        for name in ["i24", "u12", "bias", "enum"] {
            let path = format!("padded/{name}");
            assert_rejects(
                &file.read_array::<f64>(&path),
                "unsupported feature: numbers that are not stored as",
            );
        }
    }
}

/// Element (i, j, k) of the 2 x 3 x 4 array is 100 i + 10 j + k. It is stored in
/// chunks of 3 x 2 x 2 with its dimensions reversed.
#[test]
fn a_column_major_array_has_its_dimensions_and_elements() {
    for file in files() {
        let volume: Hdf5Array<f32> = file.read_array("volume").expect("volume");
        // Stored as f32, so this one is read in place and the other converted.
        let widened = volume.values().iter().copied().map(f64::from);
        assert_eq!(values::<f64>(&file, "volume"), widened.collect::<Vec<_>>());
        let [nx, ny, nz] = volume.dims(Layout::ColumnMajor).expect("rank 3");
        assert_eq!([nx, ny, nz], [2, 3, 4]);
        assert_eq!(volume.dims(Layout::RowMajor).expect("rank 3"), [4, 3, 2]);
        assert_eq!(volume.shape().current_dims().as_slice(), [4, 3, 2]);
        for (i, j, k) in
            (0..nx).flat_map(|i| (0..ny).flat_map(move |j| (0..nz).map(move |k| (i, j, k))))
        {
            let expected = (100 * i + 10 * j + k) as f32;
            assert_eq!(
                volume.values()[i + nx * (j + ny * k)],
                expected,
                "{i} {j} {k}"
            );
        }
        assert_rejects(
            &volume.dims::<2>(Layout::ColumnMajor),
            "shape error: expected rank 2, found the shape [4, 3, 2]",
        );
        assert_rejects(
            &volume.into_scalar(),
            "shape error: expected one element, found 24",
        );
    }
}

#[test]
fn scalars_empty_arrays_and_fill_values() {
    for file in files() {
        let steps: Hdf5Array<u64> = file.read_array("steps").expect("steps");
        assert_eq!(steps.dims(Layout::RowMajor).expect("rank 3"), [1, 1, 1]);
        assert_eq!(steps.into_scalar().expect("one"), 2500);

        let none: Hdf5Array<f64> = file.read_array("none").expect("none");
        assert_eq!(none.dims(Layout::RowMajor).expect("rank 2"), [0, 3]);
        assert_rejects(&none.into_scalar(), "expected one element, found 0");

        assert_eq!(values::<f64>(&file, "unwritten"), [1.5; 4]);
    }
}

#[test]
fn an_optional_dataset_is_none_only_if_nothing_is_there() {
    for file in files() {
        assert_eq!(file.find_array::<f64>("numbers/f16").expect("absent"), None);
        assert_eq!(file.find_array::<f64>("dangling").expect("absent"), None);
        let alias = file
            .find_array::<u8>("alias")
            .expect("alias")
            .expect("there");
        assert_eq!(alias.values(), [0, 1, 255]);
        assert!(matches!(
            file.find_array::<f32>("numbers/f8"),
            Err(Error::DatatypeMismatch { .. })
        ));
    }
}

/// A file of `f64` whose element `i` is `i`, without the memory for it.
struct Ramp {
    /// Everything before the data.
    head: Vec<u8>,
    data: u64,
    count: u64,
}

impl ReadAt for Ramp {
    fn read_at(&self, position: u64, buffer: &mut [u8]) -> consus_core::Result<()> {
        let end = position + buffer.len() as u64;
        if end <= self.head.len() as u64 {
            let start = position as usize;
            buffer.copy_from_slice(&self.head[start..start + buffer.len()]);
            return Ok(());
        }
        if position < self.data || end > self.data + 8 * self.count {
            return Err(Error::BufferTooSmall {
                required: buffer.len(),
                provided: 0,
            });
        }
        for (offset, byte) in (position - self.data..).zip(buffer) {
            *byte = ((offset / 8) as f64).to_le_bytes()[(offset % 8) as usize];
        }
        Ok(())
    }
}

/// The blocks of a contiguous read meet without a gap or an overlap, and a
/// dataset over the budget is read when the file has it.
#[test]
fn a_contiguous_dataset_is_read_in_blocks() {
    use consus_core::Shape;
    use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps, Hdf5FileBuilder};

    const COUNT: usize = 100_001;
    const DATA: u64 = 1 << 32;
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_virtual_dataset(
            "ramp",
            &f64::DATATYPE,
            &Shape::fixed(&[COUNT]),
            DATA,
            &DatasetCreationProps::default(),
        )
        .expect("dataset");
    let head = builder.finish().expect("image");

    let budget = ParseBudget::new(4096, 1024, 64);
    let open = |count| {
        let ramp = Ramp {
            head: head.clone(),
            data: DATA,
            count,
        };
        Hdf5File::open_with_budget(ramp, budget).expect("open")
    };
    let ramp = open(COUNT as u64).read_array::<f64>("ramp").expect("ramp");
    assert_eq!(ramp.values().len(), COUNT);
    assert!(
        ramp.values()
            .iter()
            .zip(0..)
            .all(|(&value, index)| value == f64::from(index))
    );

    // One element short.
    assert!(matches!(
        open(COUNT as u64 - 1).read_array::<f64>("ramp"),
        Err(Error::ResourceLimit { .. })
    ));
}
