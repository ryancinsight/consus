#![cfg(feature = "alloc")]

//! Datasets and attributes written from Rust values, and read back.
//!
//! `roundtrip_consus_to_h5py.rs` reads the same file with h5py.

use consus_core::{
    AttributeValue, Compression, Datatype, Error, Extent, Layout, NumericElement, Shape,
    StringEncoding, test_support::assert_rejects,
};
use consus_hdf5::attribute::Hdf5Attribute;
use consus_hdf5::dataset::StorageLayout;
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
    let compact = DatasetCreationProps {
        layout: DatasetLayout::Compact,
        ..DatasetCreationProps::default()
    };
    let filtered = DatasetCreationProps {
        compression: Compression::Deflate { level: 4 },
        ..compact.clone()
    };
    let virtual_layout = DatasetCreationProps {
        layout: DatasetLayout::Virtual,
        ..DatasetCreationProps::default()
    };
    for dcpl in [filtered, virtual_layout.clone()] {
        let array = ArraySpec {
            dcpl,
            ..ArraySpec::new("a", &[1], &[1_u8])
        };
        assert!(matches!(
            builder.add_array(&array),
            Err(Error::UnsupportedFeature { .. })
        ));
    }
    let shape = Shape::fixed(&[1]);
    for dcpl in [&compact, &virtual_layout] {
        // The data of a compact dataset is not at an address.
        assert!(matches!(
            builder.add_virtual_dataset("a", &u8::DATATYPE, &shape, 512, dcpl),
            Err(Error::UnsupportedFeature { .. })
        ));
    }
    let too_many = vec![1_u8; 65_532];
    let large = ArraySpec {
        dcpl: compact.clone(),
        ..ArraySpec::new("a", &[65_532], &too_many)
    };
    assert_rejects(
        &builder.add_array(&large),
        "capacity exceeded: compact dataset has 65532 bytes, and at most 65531 fit in its \
         object header",
    );
    // The size of raw data is not that of the shape, for any layout.
    let chunked = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(vec![1]),
        ..DatasetCreationProps::default()
    };
    for dcpl in [DatasetCreationProps::default(), compact, chunked] {
        for length in [0, 3, 5, 8] {
            assert_rejects(
                &builder.add_dataset("a", &i32::DATATYPE, &shape, &vec![0; length], &dcpl),
                &format!(
                    "shape error: dataset payload byte length mismatch: expected 4, found {length}"
                ),
            );
        }
    }
    // The index of extendible chunks has one node here, for 65,535 of them.
    let extendible = Shape::new(&[Extent::Unlimited { current: 65_536 }]);
    let chunks = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(vec![1]),
        layout_version: Some(4),
        ..DatasetCreationProps::default()
    };
    assert_rejects(
        &builder.add_dataset("a", &u8::DATATYPE, &extendible, &vec![0; 65_536], &chunks),
        "unsupported feature: multi-level v2 chunk B-tree writes",
    );
    // Nothing of the refused datasets is in the file.
    let image = builder.finish().expect("image");
    let empty = Hdf5FileBuilder::new(FileCreationProps::default())
        .finish()
        .expect("empty file");
    assert_eq!(image, empty);
}

/// The data is in the object header, so nothing else is in the file.
#[test]
fn compact_datasets_read_back() {
    let dcpl = DatasetCreationProps {
        layout: DatasetLayout::Compact,
        ..DatasetCreationProps::default()
    };
    let largest: Vec<u8> = (0..65_531_u32).map(|index| (index % 251) as u8).collect();
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let numbers = ArraySpec {
        dcpl: dcpl.clone(),
        attributes: &[AttributeSpec::text("unit", "Pa").expect("text")],
        ..ArraySpec::new("numbers", &[2, 3], &[1.0_f64, -2.0, 3.5, 4.0, 5.0, 6.0])
    };
    builder.add_array(&numbers).expect("numbers");
    let largest_array = ArraySpec {
        dcpl: dcpl.clone(),
        ..ArraySpec::new("largest", &[65_531], &largest)
    };
    builder.add_array(&largest_array).expect("largest");
    let scalar = ArraySpec {
        dcpl: dcpl.clone(),
        ..ArraySpec::new("scalar", &[], &[7_i32])
    };
    builder.add_array(&scalar).expect("scalar");
    let empty = ArraySpec {
        dcpl,
        ..ArraySpec::new("empty", &[0, 3], &[] as &[f64])
    };
    builder.add_array(&empty).expect("empty");

    let image = builder.finish().expect("image");
    let file = Hdf5File::open(MemCursor::from_bytes(image)).expect("open");
    for name in ["numbers", "largest", "scalar", "empty"] {
        let address = file.open_path(name).expect(name);
        let dataset = file.dataset_at(address).expect(name);
        assert_eq!(dataset.layout, StorageLayout::Compact, "{name}");
        assert_eq!(dataset.data_address, None, "{name}");
    }
    let array = file.read_array::<f64>("numbers").expect("numbers");
    assert_eq!(array.values(), [1.0, -2.0, 3.5, 4.0, 5.0, 6.0]);
    assert_eq!(
        file.read_array::<u8>("largest").expect("largest").values(),
        largest
    );
    assert_eq!(
        file.read_array::<i64>("scalar").expect("scalar").values(),
        [7]
    );
    assert_eq!(
        file.read_array::<f64>("empty").expect("empty").values(),
        [] as [f64; 0]
    );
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

/// The most chunks that the index of an extendible dataset has room for. One more
/// is refused above.
#[test]
fn an_extendible_dataset_of_65_535_chunks_reads_back() {
    let values: Vec<u8> = (0..65_535_u32).map(|index| (index % 251) as u8).collect();
    let file = build(|builder| {
        let shape = Shape::new(&[Extent::Unlimited { current: 65_535 }]);
        let chunks = DatasetCreationProps {
            layout: DatasetLayout::Chunked,
            chunk_dims: Some(vec![1]),
            layout_version: Some(4),
            ..DatasetCreationProps::default()
        };
        builder.add_dataset("a", &u8::DATATYPE, &shape, &values, &chunks)?;
        Ok(())
    });
    assert_eq!(file.read_array::<u8>("a").expect("array").values(), values);
}

/// #407: the default layout has no chunks to filter. Neither a link nor
/// unreferenced bytes may survive a refused dataset.
#[test]
fn filters_require_chunks_before_any_write() {
    use consus_hdf5::file::writer::{WriteState, encode_layout, write_dataset_header};
    let shape = Shape::fixed(&[100]);
    let dt = f64::DATATYPE;
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let mut sink = MemCursor::new();
    let mut state = WriteState::new(FileCreationProps::default());
    state.eof = 512;
    for (compression, filters) in [
        (Compression::Deflate { level: 4 }, vec![]),
        (Compression::Gzip { level: 0 }, vec![]),
        (Compression::Zstd { level: 1 }, vec![]),
        (Compression::Lz4, vec![]),
        (Compression::None, vec![1]),
        (Compression::None, vec![2, 3]),
        (Compression::None, vec![32_000]),
    ] {
        let props = DatasetCreationProps {
            compression,
            filters,
            ..Default::default()
        };
        for result in [
            builder.add_dataset("gz", &dt, &shape, &[0; 800], &props),
            builder.add_virtual_dataset("gz", &dt, &shape, 128, &props),
            write_dataset_header(&mut sink, &mut state, &dt, &shape, 128, &props),
        ] {
            assert!(matches!(result, Err(Error::UnsupportedFeature { .. })));
        }
        assert!(matches!(
            encode_layout(128, &props, &state.ctx),
            Err(Error::UnsupportedFeature { .. })
        ));
    }
    assert_eq!(state.eof, 512);
    assert!(sink.is_empty());
    let mut group = builder.begin_group("g");
    let spec = ArraySpec {
        dcpl: DatasetCreationProps {
            chunk_dims: Some(vec![100]),
            filters: vec![3],
            ..Default::default()
        },
        ..ArraySpec::new("bad", &[100], &[0_f64; 100])
    };
    assert!(matches!(
        group.add_array(&spec),
        Err(Error::UnsupportedFeature { .. })
    ));
    group.finish_with_attributes(&[]).unwrap();

    let mut clean = Hdf5FileBuilder::new(FileCreationProps::default());
    clean.begin_group("g").finish_with_attributes(&[]).unwrap();
    let finish = |mut b: Hdf5FileBuilder| {
        b.add_array(&ArraySpec::new("gz", &[100], &[0_f64; 100]))
            .unwrap();
        b.finish().unwrap()
    };
    assert_eq!(finish(builder), finish(clean));
}

#[test]
fn out_of_range_deflate_levels_are_refused_before_writing() {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    for compression in [
        Compression::Gzip { level: 10 },
        Compression::Deflate { level: u32::MAX },
    ] {
        let dcpl = DatasetCreationProps {
            layout: DatasetLayout::Chunked,
            chunk_dims: Some(vec![1]),
            compression,
            ..Default::default()
        };
        assert!(matches!(
            builder.add_array(&ArraySpec {
                dcpl,
                ..ArraySpec::new("bad", &[1], &[0_u8])
            }),
            Err(Error::InvalidFormat { .. })
        ));
    }
    let clean = Hdf5FileBuilder::new(FileCreationProps::default());
    assert_eq!(builder.finish().unwrap(), clean.finish().unwrap());
}
