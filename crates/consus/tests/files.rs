#![cfg(all(feature = "std", feature = "hdf5"))]

//! `consus::File` with the backends of the default registry.

use consus::{
    AttributeValue, Compression, Dataset, Datatype, Error, File, FileBuilder, FileOptions,
    Hyperslab, NodeType, Result, Selection, Shape,
};

/// A folder for one test, and paths in it.
struct Folder(tempfile::TempDir);

impl Folder {
    fn new() -> Self {
        Self(tempfile::tempdir().expect("folder"))
    }

    fn path(&self, name: &str) -> String {
        self.0.path().join(name).to_str().expect("UTF-8").into()
    }
}

fn values(dataset: &Dataset) -> Vec<f64> {
    dataset.values(&Selection::All).expect("values")
}

fn is_unsupported<T>(result: &Result<T>) -> bool {
    matches!(result, Err(Error::UnsupportedFeature { .. }))
}

#[test]
fn a_new_hdf5_file_is_complete_after_a_flush_and_after_its_last_handle() {
    let folder = Folder::new();
    let path = folder.path("new.h5");
    let file = File::create(&path).expect("create");
    let group = file.create_group("/simulations/run_001").expect("group");
    let data = [1.0_f64, 2.0, 3.0, 4.0];
    let dataset = group
        .create_dataset("temperature")
        .shape(&[2, 2])
        .write(&data)
        .expect("write");
    file.flush().expect("flush");
    let read = File::open(&path).expect("open");
    let temperature = read
        .dataset("simulations/run_001/temperature")
        .expect("dataset");
    assert_eq!(values(&temperature), data);
    assert_eq!(temperature.shape().unwrap(), Shape::fixed(&[2, 2]));

    group
        .create_dataset("late")
        .shape(&[1])
        .write(&[7_i32])
        .expect("write");
    // A dataset still has the file.
    drop((file, group));
    assert_eq!(values(&dataset), data);
    assert!(
        !File::open(&path)
            .unwrap()
            .exists("/simulations/run_001/late")
            .unwrap()
    );
    drop(dataset);
    let read = File::open(&path).expect("open");
    let group = read.group("simulations/run_001").expect("group");
    assert_eq!(
        group.children().expect("children"),
        [
            ("late".into(), NodeType::Dataset),
            ("temperature".into(), NodeType::Dataset)
        ]
    );
    assert_eq!(values(&group.dataset("late").expect("late")), [7.0]);
}

#[test]
fn a_new_hdf5_file_can_be_read_as_it_is_written() {
    let folder = Folder::new();
    let file = File::create(folder.path("new.h5")).expect("create");
    assert_eq!(file.format(), "hdf5");
    let data: Vec<i16> = (0..600).collect();
    let dataset = file
        .create_dataset("a/chunked")
        .shape(&[20, 30])
        .chunks(&[7, 4])
        .compression(Compression::Deflate { level: 5 })
        .write(&data)
        .expect("write");
    let metadata = dataset.metadata().expect("metadata");
    assert_eq!(metadata.chunk_shape.unwrap().dims(), [7, 4]);
    assert_eq!(metadata.compression, Compression::Deflate { level: 5 });
    let column = Selection::Hyperslab(Hyperslab::contiguous(&[0, 29], &[20, 1]));
    let expected: Vec<i64> = (0..20).map(|row| row * 30 + 29).collect();
    assert_eq!(dataset.values::<i64>(&column).unwrap(), expected);

    assert!(file.exists("a").unwrap() && !file.exists("b").unwrap());
    assert_eq!(file.node_type_at("/a/chunked").unwrap(), NodeType::Dataset);
    assert_eq!(file.group("/").unwrap().num_children().unwrap(), 1);
    assert!(matches!(file.dataset("b"), Err(Error::NotFound { .. })));
    assert!(matches!(
        file.dataset("a"),
        Err(Error::InvalidFormat { .. })
    ));
    assert!(file.group("a/chunked").is_err());

    // The data can follow, and be written again.
    let later = file
        .create_dataset("later")
        .datatype(dataset.datatype().unwrap())
        .shape(&[3])
        .create()
        .expect("create");
    assert_eq!(values(&later), [0.0; 3]);
    for data in [[1_i16, 2, 3], [4, 5, 6]] {
        let bytes: Vec<u8> = data.iter().flat_map(|n| n.to_le_bytes()).collect();
        later.write_raw(&Selection::All, &bytes).expect("write");
        assert_eq!(later.values::<i16>(&Selection::All).unwrap(), data);
    }
    let part = Selection::Hyperslab(Hyperslab::contiguous(&[0], &[1]));
    assert!(is_unsupported(&later.write_raw(&part, &[0, 0])));
    assert!(matches!(
        later.write_raw(&Selection::All, &[0; 5]),
        Err(Error::BufferTooSmall { .. })
    ));
    let compressed = dataset.write_raw(&Selection::All, &[1; 1200]);
    compressed.expect("write");
    let metadata = dataset.metadata().expect("metadata");
    assert_eq!(metadata.compression, Compression::Deflate { level: 5 });
    assert_eq!(values(&dataset), [257.0; 600]);
}

#[test]
fn chunks_are_chosen_where_hdf5_needs_them() {
    let folder = Folder::new();
    let path = folder.path("chunks.h5");
    let file = File::create(&path).expect("create");
    let deflate = Compression::Deflate { level: 1 };
    // h5py takes these chunk shapes.
    for (name, shape, expected) in [
        ("small", vec![100], vec![100]),
        ("line", vec![1_000_000], vec![3907]),
        ("plane", vec![1000, 1000], vec![63, 63]),
        ("volume", vec![100, 200, 300], vec![7, 25, 38]),
    ] {
        let data = vec![1.5_f64; shape.iter().product()];
        let dataset = file
            .create_dataset(name)
            .shape(&shape)
            .compression(deflate.clone())
            .write(&data)
            .expect(name);
        let chunk = dataset.chunk_shape().unwrap().expect(name);
        assert_eq!(chunk.dims(), expected, "{name}");
    }
    let empty = file
        .create_dataset("empty")
        .shape(&[0, 4])
        .compression(deflate.clone())
        .write::<f64>(&[])
        .expect("empty");
    assert!(values(&empty).is_empty());
    let scalar = file.create_dataset("scalar").shape(&[]);
    assert!(is_unsupported(
        &scalar.clone().compression(deflate).write(&[1.0_f64])
    ));
    scalar.write(&[1.0_f64]).expect("scalar");
    drop((file, empty));
    let read = File::open(&path).expect("open");
    for name in ["small", "line", "plane", "volume"] {
        let dataset = read.dataset(name).expect(name);
        assert!(values(&dataset).iter().all(|&value| value == 1.5));
    }
    assert_eq!(values(&read.dataset("scalar").unwrap()), [1.0]);
}

/// The type of the values, the configured datatype and the bytes agree.
#[test]
fn a_write_checks_the_type_of_its_values() {
    let folder = Folder::new();
    let file = File::create(folder.path("types.h5")).expect("create");
    let with =
        |name: &str, datatype: Datatype| file.create_dataset(name).shape(&[2]).datatype(datatype);
    let datatype = |big: bool| Datatype::Float {
        bits: 64.try_into().unwrap(),
        byte_order: if big {
            consus::ByteOrder::BigEndian
        } else {
            consus::ByteOrder::LittleEndian
        },
    };
    for (name, big) in [("little", false), ("big", true)] {
        let dataset = with(name, datatype(big))
            .write(&[1.5_f64, -2.0])
            .expect(name);
        assert_eq!(dataset.datatype().unwrap(), datatype(big));
        assert_eq!(values(&dataset), [1.5, -2.0]);
    }
    let bytes: Vec<u8> = [1.5_f64, -2.0]
        .iter()
        .flat_map(|value| value.to_be_bytes())
        .collect();
    let raw = with("raw", datatype(true)).write(&bytes).expect("raw");
    assert_eq!(values(&raw), [1.5, -2.0]);

    assert!(matches!(
        with("other", datatype(false)).write(&[1_i64, 2]),
        Err(Error::DatatypeMismatch { .. })
    ));
    assert!(is_unsupported(
        &file
            .create_dataset("pair")
            .shape(&[1])
            .write(&[(1_u8, 2_u32)])
    ));
    assert!(matches!(
        file.create_dataset("short").shape(&[3]).write(&[1_u8]),
        Err(Error::ShapeError { .. })
    ));
    for name in ["other", "pair", "short"] {
        assert!(!file.exists(name).unwrap(), "{name}");
    }
    // The type of the caller does not have -2.
    assert!(matches!(
        raw.values::<u8>(&Selection::All),
        Err(Error::DatatypeMismatch { .. })
    ));
}

#[test]
fn an_hdf5_file_has_the_attributes_that_were_set() {
    let folder = Folder::new();
    let path = folder.path("attributes.h5");
    let file = File::create(&path).expect("create");
    let group = file.create_group("run").expect("group");
    let dataset = group.create_dataset("data").shape(&[2]).write(&[1_u8, 2]);
    let dataset = dataset.expect("dataset");
    file.flush().expect("flush");
    assert!(file.attributes().names().unwrap().is_empty());

    let values: [(&str, AttributeValue); 10] = [
        ("array", [1.5_f32, -2.5].into()),
        ("bytes", AttributeValue::Bytes(vec![0, 1, 255])),
        ("empty", "".into()),
        ("float", f64::MIN_POSITIVE.into()),
        ("int", i64::MIN.into()),
        ("ints", [-1_i8, 2].into()),
        ("none", AttributeValue::FloatArray(Vec::new())),
        ("text", "größer".into()),
        ("texts", ["a", "", "längst"].into()),
        ("uint", u64::MAX.into()),
    ];
    for (name, value) in &values {
        dataset.attributes().set(name, value.clone()).expect(name);
    }
    dataset.attributes().set("int", 0).expect("replace");
    dataset.attributes().set("int", i64::MIN).expect("again");
    file.attributes().set("title", "root").expect("root");
    group.attributes().set("number", 7_u32).expect("group");
    // Other data does not take them away.
    dataset.write_raw(&Selection::All, &[3, 4]).expect("write");

    let check = |file: &File| {
        assert_eq!(file.attributes().get("title").unwrap(), "root".into());
        let group = file.group("run").unwrap();
        assert_eq!(group.attributes().get("number").unwrap(), 7_u64.into());
        let dataset = group.dataset("data").unwrap();
        assert_eq!(dataset.values::<u8>(&Selection::All).unwrap(), [3, 4]);
        let read = dataset.attributes().read().unwrap();
        let read: Vec<_> = read
            .iter()
            .map(|attribute| (attribute.name.as_str(), attribute.value.clone()))
            .collect();
        assert_eq!(read, values);
        assert_eq!(
            dataset.attributes().names().unwrap(),
            values.each_ref().map(|(name, _)| *name)
        );
        assert!(matches!(
            dataset.attributes().get("other"),
            Err(Error::NotFound { .. })
        ));
    };
    check(&file);
    for (name, value) in [
        ("", AttributeValue::Int(1)),
        ("x", "a\0b".into()),
        ("x", vec![0.0; 9000].into()),
        ("x", AttributeValue::Bytes(Vec::new())),
    ] {
        assert!(dataset.attributes().set(name, value).is_err());
    }
    drop((file, group, dataset));
    let file = File::open(&path).expect("open");
    check(&file);
    assert!(matches!(
        file.attributes().set("title", "x"),
        Err(Error::ReadOnly)
    ));
}

#[test]
fn what_cannot_be_opened_or_created_is_an_error() {
    let folder = Folder::new();
    let missing = File::open(folder.path("missing.h5"));
    assert!(matches!(
        missing,
        Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::NotFound
    ));
    let other = folder.path("other.h5");
    std::fs::write(&other, "text, whatever its name says").unwrap();
    assert!(is_unsupported(&File::open(&other)));
    std::fs::write(&other, "").unwrap();
    assert!(is_unsupported(&File::open(&other)));
    assert!(is_unsupported(&File::create(folder.path("new.txt"))));
    assert!(!std::fs::exists(folder.path("new.txt")).unwrap());

    let path = folder.path("file.H5");
    drop(File::create(&path).expect("create"));
    let file = File::open(&path).expect("open");
    assert!(file.group("/").unwrap().children().unwrap().is_empty());
    assert!(matches!(file.create_group("a"), Err(Error::ReadOnly)));
    assert!(matches!(
        file.create_dataset("a").shape(&[1]).write(&[1_u8]),
        Err(Error::ReadOnly)
    ));
    assert!(matches!(file.flush(), Err(Error::ReadOnly)));
    assert!(is_unsupported(
        &FileBuilder::new().path(&path).write(true).open()
    ));
    // Without truncation, an existing file stays.
    let options = FileOptions::new().create(true).write(true);
    let registry = consus::default_backend_registry();
    let existing = File::create_with_registry(&path, &registry, options);
    assert!(matches!(
        existing,
        Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists
    ));
    assert!(File::open(&path).is_ok());
}

#[cfg(feature = "fits")]
mod fits {
    use super::*;
    use consus::{HyperslabDim, PointSelection};

    #[test]
    fn a_new_fits_file_has_its_images() {
        let folder = Folder::new();
        let path = folder.path("new.fits");
        let file = consus::fits::create(&path).expect("create");
        assert_eq!(file.format(), "fits");
        // It is a file without data before the first image.
        assert_eq!(
            File::open(&path)
                .unwrap()
                .group("/")
                .unwrap()
                .num_children()
                .unwrap(),
            1
        );

        let data: Vec<f32> = (0..6).map(|n| n as f32 / 2.0).collect();
        let image = file
            .create_dataset("/PRIMARY")
            .shape(&[2, 3])
            .write(&data)
            .expect("primary");
        assert_eq!(image.values::<f32>(&Selection::All).unwrap(), data);
        assert!(matches!(
            image.datatype().unwrap(),
            Datatype::Float {
                byte_order: consus::ByteOrder::BigEndian,
                ..
            }
        ));
        let zeros = file
            .create_dataset("/HDU/1")
            .datatype(image.datatype().unwrap())
            .shape(&[5])
            .create()
            .expect("extension");
        assert_eq!(values(&zeros), [0.0; 5]);
        for (path, unsupported) in [("/HDU/3", true), ("image", true), ("/PRIMARY", true)] {
            let other = file.create_dataset(path).shape(&[1]).write(&[1_u8]);
            assert_eq!(is_unsupported(&other), unsupported, "{path}");
        }
        assert!(is_unsupported(&file.create_group("a")));
        assert!(is_unsupported(
            &file.create_dataset("/HDU/2").shape(&[1]).write(&[1_u16])
        ));
        let compressed = file.create_dataset("/HDU/2").shape(&[1]).chunks(&[1]);
        assert!(is_unsupported(&compressed.write(&[1_u8])));
        file.flush().expect("flush");

        let file = consus::fits::open(&path).expect("open");
        assert_eq!(
            file.group("/").unwrap().children().unwrap(),
            [
                ("PRIMARY".into(), NodeType::Dataset),
                ("HDU/1".into(), NodeType::Dataset)
            ]
        );
        let image = file.dataset("/PRIMARY").expect("primary");
        assert_eq!(image.shape().unwrap(), Shape::fixed(&[2, 3]));
        let column = Selection::Hyperslab(Hyperslab::contiguous(&[0, 1], &[2, 1]));
        assert_eq!(image.values::<f64>(&column).unwrap(), [0.5, 2.0]);
        assert_eq!(image.metadata().unwrap().compression, Compression::None);
        assert!(matches!(
            image.write_raw(&Selection::All, &[0; 24]),
            Err(Error::ReadOnly)
        ));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 4 * 2880);
    }

    #[test]
    fn an_extension_can_be_the_first_image_and_a_file_be_changed() {
        let folder = Folder::new();
        let path = folder.path("change.fit");
        let file = File::create(&path).expect("create");
        file.create_dataset("/HDU/1")
            .shape(&[2, 3])
            .write(&[1_i16, 2, 3, 4, 5, 6])
            .expect("extension");
        drop(file);

        let options = FileBuilder::new().path(&path).write(true);
        let file = options.open().expect("open");
        assert!(values(&file.dataset("/PRIMARY").unwrap()).is_empty());
        let image = file.dataset("/HDU/1").expect("extension");
        let corners = Selection::Hyperslab(Hyperslab::new(&[
            HyperslabDim::range(0, 2),
            HyperslabDim {
                start: 0,
                stride: 2,
                count: 2,
                block: 1,
            },
        ]));
        image
            .write_raw(&corners, &[0, 10, 0, 30, 0, 40, 0, 60])
            .expect("write");
        let points = Selection::Points(PointSelection {
            rank: 2,
            coords: [1, 2, 0, 1].as_slice().into(),
        });
        assert_eq!(image.values::<u8>(&points).unwrap(), [60, 2]);
        file.create_dataset("/HDU/2")
            .shape(&[1])
            .write(&[9_u8])
            .expect("append");
        drop((file, image));
        let file = File::open(&path).expect("open");
        let image = file.dataset("/HDU/1").expect("extension");
        assert_eq!(values(&image), [10.0, 2.0, 30.0, 40.0, 5.0, 60.0]);
        assert_eq!(values(&file.dataset("/HDU/2").unwrap()), [9.0]);
    }

    #[test]
    fn an_append_starts_where_the_last_hdu_ends() {
        let folder = Folder::new();
        let path = folder.path("ends.fits");
        let file = File::create(&path).expect("create");
        file.create_dataset("/PRIMARY")
            .shape(&[3])
            .write(&[1_i16, 2, 3])
            .expect("primary");
        drop(file);
        let whole = std::fs::read(&path).expect("read");
        let open = || FileBuilder::new().path(&path).write(true).open();
        let data_end = 2880 + 6;
        // Zeros after the last record, and a last record without all of its padding.
        for length in [5760, 5860, 8640, 11_521, 20_000, data_end, 4000] {
            let mut bytes = whole.clone();
            bytes.resize(length, 0);
            std::fs::write(&path, bytes).expect("write");
            let file = open().expect("open");
            // The second starts at the end of the first.
            for (name, value) in [("/HDU/1", 7_u8), ("/HDU/2", 8)] {
                file.create_dataset(name)
                    .shape(&[2, 2])
                    .write(&[value; 4])
                    .expect("append");
            }
            drop(file);
            assert_eq!(std::fs::metadata(&path).unwrap().len(), 5 * 2880 + 2880);
            let file = File::open(&path).expect("open again");
            assert_eq!(file.group("/").unwrap().num_children().unwrap(), 3);
            for (name, expected) in [
                ("/PRIMARY", &[1.0, 2.0, 3.0][..]),
                ("/HDU/1", &[7.0; 4]),
                ("/HDU/2", &[8.0; 4]),
            ] {
                let dataset = file.dataset(name).expect(name);
                assert_eq!(values(&dataset), expected, "{length} {name}");
            }
        }

        // An image whose data is cut short stays as it is.
        let cut = &whole[..data_end - 1];
        std::fs::write(&path, cut).expect("write");
        let file = open().expect("open");
        let append = file.create_dataset("/HDU/1").shape(&[1]).write(&[1_u8]);
        assert!(matches!(append, Err(Error::InvalidFormat { .. })));
        drop(file);
        assert_eq!(std::fs::read(&path).unwrap(), cut);
    }

    #[test]
    fn the_keywords_of_a_fits_header_are_attributes() {
        let folder = Folder::new();
        let path = folder.path("keywords.fits");
        let file = File::create(&path).expect("create");
        for name in ["/PRIMARY", "/HDU/1"] {
            file.create_dataset(name)
                .shape(&[2, 3])
                .write(&[0_i16; 6])
                .expect(name);
        }
        let check = |file: &File| {
            assert!(file.attributes().names().unwrap().is_empty());
            let primary = file.dataset("/PRIMARY").unwrap();
            assert_eq!(
                primary.attributes().names().unwrap(),
                ["SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND"]
            );
            let extension = file.dataset("/HDU/1").unwrap();
            let get = |name| extension.attributes().get(name).unwrap();
            assert_eq!(get("XTENSION"), "IMAGE".into());
            assert_eq!(get("NAXIS1"), 3.into());
            assert!(matches!(
                extension.attributes().get("SIMPLE"),
                Err(Error::NotFound { .. })
            ));
        };
        check(&file);
        let set = file.dataset("/HDU/1").unwrap().attributes().set("A", 1);
        assert!(is_unsupported(&set));
        drop(file);
        let file = File::open(&path).expect("open");
        check(&file);
        let set = file.dataset("/HDU/1").unwrap().attributes().set("A", 1);
        assert!(matches!(set, Err(Error::ReadOnly)));
    }
}
