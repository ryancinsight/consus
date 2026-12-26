#![cfg(feature = "alloc")]

//! What the byte budget of a file means for the data of its datasets.

use consus_core::{Error, NumericElement, ParseBudget, Shape, encode_elements};
use consus_hdf5::Hdf5FileBuilder;
use consus_hdf5::file::Hdf5File;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps};
use consus_hdf5::property_list::DatasetLayout;
use consus_io::SliceReader;

const COUNT: usize = 100;

/// Less than the 800 bytes and 100 elements of each dataset in [`image`].
const SMALL: ParseBudget = ParseBudget::new(512, 64, 64);

fn values() -> Vec<f64> {
    (0..COUNT).map(|index| index as f64 * 0.5).collect()
}

/// A file with a chunked and a contiguous dataset of the same values.
fn image() -> Vec<u8> {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let values = values();
    let raw = encode_elements(&values);
    let chunked = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(vec![50]),
        ..DatasetCreationProps::default()
    };
    let contiguous = DatasetCreationProps::default();
    for (name, props) in [("chunked", chunked), ("contiguous", contiguous)] {
        builder
            .add_dataset(name, &f64::DATATYPE, &Shape::fixed(&[COUNT]), &raw, &props)
            .expect(name);
    }
    builder.finish().expect("image")
}

fn read(file: &Hdf5File<SliceReader<'_>>, name: &str) -> consus_core::Result<Vec<u8>> {
    let dataset = file.dataset_at(file.open_path(name)?)?;
    file.read_dataset_raw(&dataset, None)
}

/// The file has the bytes of a contiguous dataset, and a chunk may expand.
#[test]
fn a_contiguous_dataset_may_exceed_the_budget_and_a_chunked_one_may_not() {
    let image = image();
    let file = Hdf5File::open_with_budget(SliceReader::new(&image), SMALL).expect("open");
    let raw = read(&file, "contiguous").expect("contiguous");
    assert_eq!(raw, encode_elements(&values()).as_ref());
    assert!(matches!(
        read(&file, "chunked"),
        Err(Error::ResourceLimit { requested: 100, .. })
    ));

    let file = Hdf5File::open(SliceReader::new(&image)).expect("open");
    assert_eq!(read(&file, "chunked").expect("chunked"), raw);
}

/// A size that only the metadata states is within the budget or refused before
/// anything is allocated.
#[test]
fn a_contiguous_dataset_past_the_end_of_the_file_stays_within_the_budget() {
    let image = image();
    let file = Hdf5File::open(SliceReader::new(&image)).expect("open");
    let address = file.open_path("contiguous").expect("path");
    let mut dataset = file.dataset_at(address).expect("dataset");
    assert_eq!(dataset.datatype, f64::DATATYPE);

    for extents in [&[1 << 40][..], &[1 << 30, 1 << 30]] {
        dataset.shape = Shape::fixed(extents);
        let error = file.read_dataset_raw(&dataset, None).expect_err("hostile");
        assert!(
            matches!(error, Error::ResourceLimit { .. }),
            "{extents:?}: {error:?}"
        );
    }
    dataset.shape = Shape::fixed(&[1 << 40, 1 << 40]);
    let error = file.read_dataset_raw(&dataset, None).expect_err("hostile");
    assert!(matches!(error, Error::Overflow), "{error:?}");
}
