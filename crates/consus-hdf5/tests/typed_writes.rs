#![cfg(feature = "alloc")]

//! Datasets and attributes written from Rust values, and read back.
//!
//! `roundtrip_consus_to_h5py.rs` reads the same file with h5py.

use consus_core::{
    AttributeValue, Datatype, Error, Layout, StringEncoding, test_support::assert_rejects,
};
use consus_hdf5::attribute::Hdf5Attribute;
use consus_hdf5::file::writer::{
    ArraySpec, AttributeSpec, DatasetCreationProps, FileCreationProps,
};
use consus_hdf5::property_list::DatasetLayout;
use consus_hdf5::{Hdf5File, Hdf5FileBuilder};
use consus_io::MemCursor;

fn build(
    write: impl FnOnce(&mut Hdf5FileBuilder) -> consus_core::Result<()>,
) -> Hdf5File<MemCursor> {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    write(&mut builder).expect("write");
    Hdf5File::open(MemCursor::from_bytes(builder.finish().expect("image"))).expect("open")
}

fn attributes(file: &Hdf5File<MemCursor>, path: &str) -> Vec<Hdf5Attribute> {
    let address = file.open_path(path).expect(path);
    file.attributes_at(address).expect(path)
}

#[test]
fn attributes_have_their_values_and_datatypes() {
    let file = build(|builder| {
        builder.add_root_attributes(&[
            AttributeSpec::text("kind", "input")?,
            AttributeSpec::text("place", "Z\u{fc}rich")?,
            AttributeSpec::text("empty", "")?,
            AttributeSpec::texts("axes", &["x", "time"])?,
            AttributeSpec::texts::<&str>("none", &[])?,
            AttributeSpec::number("steps", 2500_u64),
            AttributeSpec::numbers("spacing", &[0.5_f32, 0.25]),
        ])
    });
    let found = attributes(&file, "/");
    let expect = |name: &str, value: AttributeValue| {
        let attribute = found.iter().find(|found| found.name == name).expect(name);
        assert_eq!(attribute.decode_value().expect(name), value, "{name}");
        attribute.datatype.clone()
    };
    let text = |length, encoding| Datatype::FixedString { length, encoding };

    let kind = expect("kind", AttributeValue::String("input".into()));
    assert_eq!(kind, text(5, StringEncoding::Ascii));
    let place = expect("place", AttributeValue::String("Z\u{fc}rich".into()));
    assert_eq!(place, text(7, StringEncoding::Utf8));
    let empty = expect("empty", AttributeValue::String(String::new()));
    assert_eq!(empty, text(1, StringEncoding::Ascii));
    let axes = AttributeValue::StringArray(vec!["x".into(), "time".into()]);
    assert_eq!(expect("axes", axes), text(4, StringEncoding::Ascii));
    expect("none", AttributeValue::StringArray(Vec::new()));
    expect("steps", AttributeValue::Uint(2500));
    expect("spacing", AttributeValue::FloatArray(vec![0.5, 0.25]));
}

#[test]
fn a_text_that_a_reader_would_cut_is_refused() {
    assert_rejects(
        &AttributeSpec::text("note", "a\0b"),
        "the string \"a\\0b\" has a null character",
    );
    assert_rejects(
        &AttributeSpec::texts("note", &["a", "b\0"]),
        "the string \"b\\0\" has a null character",
    );
}

/// The chunks of the column-major array are 1 x 2 in its own order.
#[test]
fn arrays_have_their_values_shape_and_attributes() {
    let matrix = [11_i32, 21, 12, 22, 13, 23];
    let unit = [AttributeSpec::text("unit", "Pa").expect("ASCII")];
    let file = build(|builder| {
        builder.add_array(&ArraySpec::new("scalar", &[], &[2.5_f64]))?;
        builder.add_array(&ArraySpec::new("empty", &[0, 3], &[] as &[f32]))?;
        builder.add_array(&ArraySpec {
            attributes: &unit,
            ..ArraySpec::new("rows", &[3, 2], &matrix)
        })?;
        let mut group = builder.begin_group("group");
        group.add_array(&ArraySpec {
            layout: Layout::ColumnMajor,
            dcpl: DatasetCreationProps {
                layout: DatasetLayout::Chunked,
                chunk_dims: Some(vec![2, 1]),
                ..DatasetCreationProps::default()
            },
            attributes: &unit,
            ..ArraySpec::new("columns", &[2, 3], &matrix)
        })?;
        group.finish_with_attributes(&[unit[0].parts()])
    });

    let scalar = file.read_array::<f64>("scalar").expect("scalar");
    assert!(scalar.shape().is_scalar());
    assert_eq!(scalar.into_scalar().expect("one"), 2.5);
    let empty = file.read_array::<f32>("empty").expect("empty");
    assert_eq!(empty.dims(Layout::RowMajor).expect("rank 2"), [0, 3]);

    // Both programs made the same file from their own order.
    for path in ["rows", "group/columns"] {
        let read = file.read_array::<i32>(path).expect(path);
        assert_eq!(read.values(), matrix, "{path}");
        assert_eq!(read.dims(Layout::RowMajor).expect("rank 2"), [3, 2]);
        assert_eq!(read.dims(Layout::ColumnMajor).expect("rank 2"), [2, 3]);
        let unit = attributes(&file, path)[0].decode_value().expect("unit");
        assert_eq!(unit, AttributeValue::String("Pa".into()));
    }
    assert_eq!(attributes(&file, "group").len(), 1);
}

#[test]
fn an_array_that_does_not_fit_its_dimensions_or_layout_is_refused() {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    assert_rejects(
        &builder.add_array(&ArraySpec::new("a", &[2, 2], &[1.0_f64, 2.0, 3.0])),
        "shape error: dataset \"a\" of dimensions [2, 2] has 3 values",
    );
    let overflow = [usize::MAX, 2];
    assert!(matches!(
        builder.add_array(&ArraySpec::new("a", &overflow, &[1_u8])),
        Err(Error::ShapeError { .. })
    ));
    for layout in [DatasetLayout::Compact, DatasetLayout::Virtual] {
        let array = ArraySpec {
            dcpl: DatasetCreationProps {
                layout,
                ..DatasetCreationProps::default()
            },
            ..ArraySpec::new("a", &[1], &[1_u8])
        };
        assert!(matches!(
            builder.add_array(&array),
            Err(Error::UnsupportedFeature { .. })
        ));
    }
    // Nothing of the refused datasets is in the file.
    let image = builder.finish().expect("image");
    let file = Hdf5File::open(MemCursor::from_bytes(image)).expect("open");
    assert_eq!(file.list_root_group().expect("root"), []);
}

/// The size of a header message has 16 bits. A dataset with a larger attribute is
/// refused before its data is written, so it takes no space in the file.
#[test]
fn a_dataset_with_too_large_an_attribute_leaves_the_file_as_it_was() {
    let image = |refused: bool| {
        let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
        if refused {
            let array = ArraySpec {
                attributes: &[AttributeSpec::numbers("large", &vec![0_u8; 1 << 16])],
                ..ArraySpec::new("refused", &[1000], &[1.0_f64; 1000])
            };
            assert!(matches!(
                builder.add_array(&array),
                Err(Error::CapacityExceeded { .. })
            ));
        }
        builder
            .add_array(&ArraySpec::new("kept", &[2], &[1_u8, 2]))
            .expect("kept");
        builder.finish().expect("image")
    };
    assert_eq!(image(true), image(false));
}
