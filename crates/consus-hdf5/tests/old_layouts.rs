#![cfg(feature = "alloc")]

//! Datasets with data layout messages of version 1 and 2, from HDF5 before 1.6.3.
//!
//! `data/generate_old_layout_fixtures.py` made the file and checked that libhdf5
//! reads these values from it. The groups `v1` and `v2` have the same datasets.

use consus_core::{Datatype, NumericElement};
use consus_hdf5::dataset::StorageLayout;
use consus_hdf5::file::Hdf5File;
use consus_io::SliceReader;

const FILE: &[u8] = include_bytes!("data/old_layouts.h5");

fn file() -> Hdf5File<SliceReader<'static>> {
    Hdf5File::open(SliceReader::new(FILE)).expect("old file")
}

fn check<T: NumericElement + PartialEq + core::fmt::Debug>(
    name: &str,
    layout: StorageLayout,
    dims: &[usize],
    values: &[T],
) {
    let file = file();
    for group in ["v1", "v2"] {
        let path = format!("{group}/{name}");
        let address = file.open_path(&path).expect(&path);
        let dataset = file.dataset_at(address).expect(&path);
        assert_eq!(dataset.layout, layout, "{path}");
        assert_eq!(dataset.shape.current_dims().as_slice(), dims, "{path}");
        let array = file.read_array::<T>(&path).expect(&path);
        assert_eq!(array.values(), values, "{path}");
        let raw = file.read_dataset_raw(&dataset, None).expect(&path);
        let element = dataset.datatype.element_size().expect("fixed size");
        assert_eq!(raw.len(), element * values.len(), "{path}");
    }
}

#[test]
fn contiguous_data_is_at_the_address_and_has_the_size_of_the_dataspace() {
    let quarters = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25];
    check("contiguous", StorageLayout::Contiguous, &[2, 3], &quarters);
    check("scalar", StorageLayout::Contiguous, &[], &[2.5_f32]);
    // Without an address the elements have the fill value.
    check(
        "unwritten",
        StorageLayout::Contiguous,
        &[2, 2],
        &[1.5_f32; 4],
    );
}

#[test]
fn chunks_are_in_a_version_1_tree() {
    let mut values: Vec<i32> = (0..35).collect();
    // The chunk of row 4 and columns 3 to 5 was never written.
    values[31..34].fill(-1);
    check("chunked", StorageLayout::Chunked, &[5, 7], &values);

    let file = file();
    let address = file.open_path("v1/chunked").expect("path");
    let dataset = file.dataset_at(address).expect("dataset");
    let chunk = dataset.chunk_shape.expect("chunks");
    assert_eq!(chunk.dims(), [2, 3]);
    assert_eq!(dataset.filters, [2, 1]);
    assert!(matches!(dataset.datatype, Datatype::Integer { .. }));
}

#[test]
fn compact_data_is_in_the_message() {
    check("compact", StorageLayout::Compact, &[3], &[-3, 0, 70_000]);
}
