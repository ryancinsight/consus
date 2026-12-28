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

#[cfg(feature = "zarr")]
mod zarr {
    use super::*;

    fn open_to_write(path: &str) -> Result<File> {
        FileBuilder::new().path(path).write(true).open()
    }

    #[test]
    fn a_new_zarr_hierarchy_is_read_and_changed() {
        let folder = Folder::new();
        let path = folder.path("new.zarr");
        let file = File::create(&path).expect("create");
        assert_eq!(file.format(), "zarr");
        let group = file.create_group("simulations/run").expect("group");
        let data: Vec<f32> = (0..600_u16).map(f32::from).collect();
        let dataset = group
            .create_dataset("pressure")
            .shape(&[20, 30])
            .chunks(&[7, 4])
            .compression(Compression::Zstd { level: 3 })
            .write(&data)
            .expect("write");
        dataset.attributes().set("unit", "Pa").expect("attribute");
        file.attributes().set("title", "root").expect("attribute");

        // It is on the disk without a flush.
        let read = File::open(&path).expect("open");
        assert_eq!(read.attributes().get("title").unwrap(), "root".into());
        let group = read.group("simulations/run").expect("group");
        assert_eq!(
            group.children().unwrap(),
            [("pressure".into(), NodeType::Dataset)]
        );
        let pressure = group.dataset("pressure").expect("dataset");
        assert_eq!(pressure.attributes().get("unit").unwrap(), "Pa".into());
        assert_eq!(pressure.values::<f32>(&Selection::All).unwrap(), data);
        let metadata = pressure.metadata().expect("metadata");
        assert_eq!(metadata.chunk_shape.unwrap().dims(), [7, 4]);
        assert_eq!(metadata.compression, Compression::Zstd { level: 3 });
        let column = Selection::Hyperslab(Hyperslab::contiguous(&[0, 29], &[20, 1]));
        let expected: Vec<f32> = data[29..].iter().step_by(30).copied().collect();
        assert_eq!(pressure.values::<f32>(&column).unwrap(), expected);
        assert!(matches!(read.create_group("a"), Err(Error::ReadOnly)));
        assert!(matches!(
            read.create_dataset("a").shape(&[1]).write(&[1_u8]),
            Err(Error::ReadOnly)
        ));
        assert!(matches!(
            pressure.write_raw(&column, &[0; 80]),
            Err(Error::ReadOnly)
        ));
        assert!(matches!(read.flush(), Err(Error::ReadOnly)));

        // An existing hierarchy can be changed, also in part.
        let file = open_to_write(&path).expect("open");
        let pressure = file.dataset("simulations/run/pressure").expect("dataset");
        pressure.write_raw(&column, &[0; 80]).expect("write");
        let count = file.create_dataset("count").shape(&[]).write(&[7_u16]);
        count.expect("scalar");
        file.flush().expect("flush");
        assert_eq!(
            read.dataset("count")
                .unwrap()
                .values::<u16>(&Selection::All)
                .unwrap(),
            [7]
        );
        assert_eq!(
            group
                .dataset("pressure")
                .unwrap()
                .values::<f32>(&column)
                .unwrap(),
            [0.0; 20]
        );
        assert_eq!(values(&pressure)[1], 1.0);
    }

    #[test]
    fn elements_have_the_order_of_their_type() {
        let folder = Folder::new();
        let file = File::create(folder.path("types.zarr")).expect("create");
        let big = Datatype::Integer {
            bits: 32.try_into().unwrap(),
            byte_order: consus::ByteOrder::BigEndian,
            signed: true,
        };
        let numbers = [1_i32, -2, 300_000];
        let written = file
            .create_dataset("big")
            .shape(&[3])
            .datatype(big)
            .write(&numbers);
        assert_eq!(
            written.unwrap().values::<i32>(&Selection::All).unwrap(),
            numbers
        );
        let stored = std::fs::read(folder.path("types.zarr/big/c/0")).unwrap();
        assert_eq!(stored, numbers.map(i32::to_be_bytes).concat());
        let flags = file
            .create_dataset("flags")
            .shape(&[2])
            .write(&[true, false])
            .unwrap();
        assert_eq!(flags.datatype().unwrap(), Datatype::Boolean);
        assert_eq!(flags.read(&Selection::All).unwrap().as_slice(), [1, 0]);
    }

    #[test]
    fn what_zarr_does_not_have_is_an_error_and_makes_no_dataset() {
        let folder = Folder::new();
        let file = File::create(folder.path("a.zarr")).expect("create");
        let new = || file.create_dataset("a").shape(&[4]);
        assert!(is_unsupported(
            &new().compression(Compression::Lz4).write(&[1_u8; 4])
        ));
        let level = Compression::Gzip { level: 10 };
        assert!(is_unsupported(&new().compression(level).write(&[1_u8; 4])));
        assert!(new().chunks(&[2, 2]).write(&[1_u8; 4]).is_err());
        assert!(new().chunks(&[0]).write(&[1_u8; 4]).is_err());
        assert!(!file.exists("a").unwrap());
        new().write(&[1_u8; 4]).expect("write");
        assert!(new().write(&[1_u8; 4]).is_err());
        assert!(
            file.create_dataset("a/b")
                .shape(&[4])
                .write(&[1_u8; 4])
                .is_err()
        );
    }

    /// A hierarchy replaces another one, and no other files.
    #[test]
    fn a_directory_with_other_files_is_not_replaced() {
        let folder = Folder::new();
        let path = folder.path("a.zarr");
        std::fs::create_dir(&path).unwrap();
        std::fs::write(folder.path("a.zarr/notes.txt"), "notes").unwrap();
        assert!(matches!(
            File::create(&path),
            Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::AlreadyExists
        ));
        assert!(is_unsupported(&File::open(&path)));
        assert_eq!(
            std::fs::read(folder.path("a.zarr/notes.txt")).unwrap(),
            b"notes"
        );

        let path = folder.path("b.zarr");
        std::fs::create_dir(folder.path("outside")).unwrap();
        std::fs::write(folder.path("outside/file"), "").unwrap();
        let file = File::create(&path).expect("an empty path");
        file.create_dataset("old")
            .shape(&[1])
            .write(&[1_u8])
            .expect("write");
        #[cfg(unix)]
        std::os::unix::fs::symlink(folder.path("outside"), folder.path("b.zarr/link")).unwrap();
        let options = FileOptions::new().create(true).write(true);
        let registry = consus::default_backend_registry();
        assert!(File::create_with_registry(&path, &registry, options).is_err());
        let file = File::create(&path).expect("replace");
        assert!(file.group("/").unwrap().children().unwrap().is_empty());
        assert!(!std::fs::exists(folder.path("b.zarr/old")).unwrap());
        assert!(std::fs::exists(folder.path("outside/file")).unwrap());
    }

    /// Every file under `path`, with its content.
    fn files(path: &std::path::Path) -> std::collections::BTreeMap<std::path::PathBuf, Vec<u8>> {
        let mut files = std::collections::BTreeMap::new();
        for entry in std::fs::read_dir(path).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                files.extend(self::files(&path));
            } else {
                files.insert(path.clone(), std::fs::read(&path).unwrap());
            }
        }
        files
    }

    #[test]
    fn nothing_that_is_not_zarr_is_removed() {
        for other in [
            "notes.txt",
            "data/thesis.tex",
            "group/notes.txt",
            "group/array/notes.txt",
            "group/array/c/0/notes",
            "group/array/cover",
        ] {
            let folder = Folder::new();
            let path = folder.path("a.zarr");
            let file = File::create(&path).expect("create");
            let array = file.create_dataset("group/array").shape(&[4]).chunks(&[2]);
            array.write(&[1_u8; 4]).expect("write");
            let other = std::path::Path::new(&path).join(other);
            if other.parent().unwrap().is_file() {
                std::fs::remove_file(other.parent().unwrap()).unwrap();
            }
            std::fs::create_dir_all(other.parent().unwrap()).unwrap();
            std::fs::write(&other, "mine").unwrap();
            let before = files(path.as_ref());
            assert!(File::create(&path).is_err(), "{other:?}");
            assert_eq!(files(path.as_ref()), before);
            std::fs::remove_file(&other).unwrap();
            assert!(File::create(&path).is_ok(), "{other:?}");
            assert_eq!(files(path.as_ref()).len(), 1);
        }
        // A file with the name of a document is not enough.
        for document in [r#"{"name": "settings of a tool"}"#, "text"] {
            let folder = Folder::new();
            let path = folder.path("a.zarr");
            std::fs::create_dir(&path).unwrap();
            std::fs::write(folder.path("a.zarr/zarr.json"), document).unwrap();
            assert!(File::create(&path).is_err());
            let left = std::fs::read(folder.path("a.zarr/zarr.json")).unwrap();
            assert_eq!(left, document.as_bytes());
        }
    }

    #[test]
    fn a_v2_hierarchy_is_replaced() {
        let folder = Folder::new();
        let path = folder.path("a.zarr");
        std::fs::create_dir_all(folder.path("a.zarr/a/1")).unwrap();
        for (name, text) in [
            (".zgroup", r#"{"zarr_format": 2}"#),
            (".zattrs", "{}"),
            (".zmetadata", "{}"),
            ("a/.zarray", "{}"),
            ("a/.zattrs", "{}"),
            ("a/0.0", "chunk"),
            ("a/1/0", "chunk"),
        ] {
            std::fs::write(folder.path(&format!("a.zarr/{name}")), text).unwrap();
        }
        File::create(&path).expect("replace");
        assert_eq!(files(path.as_ref()).len(), 1);
    }

    #[test]
    fn a_write_that_fails_leaves_no_dataset() {
        let folder = Folder::new();
        let file = File::create(folder.path("a.zarr")).expect("create");
        // A file is where the directory of the second chunk has to be. What the directory of
        // the dataset had before stays, also if a link leads to it.
        let before = |name: &str| {
            std::fs::create_dir_all(folder.path(&format!("{name}/c"))).unwrap();
            std::fs::write(folder.path(&format!("{name}/c/1")), "mine").unwrap();
        };
        before("a.zarr/a");
        before("outside");
        #[cfg(unix)]
        std::os::unix::fs::symlink(folder.path("outside"), folder.path("a.zarr/link")).unwrap();
        for (name, directory) in [("a", "a.zarr/a"), ("link", "outside")] {
            if !std::fs::exists(folder.path(&format!("a.zarr/{name}"))).unwrap() {
                continue;
            }
            let new = || file.create_dataset(name).shape(&[2, 2]).chunks(&[1, 2]);
            assert!(new().write(&[1_u8; 4]).is_err());
            assert!(!file.exists(name).unwrap());
            let mine = folder.path(&format!("{directory}/c/1"));
            assert_eq!(std::fs::read(&mine).unwrap(), b"mine");
            std::fs::remove_file(&mine).unwrap();
            assert_eq!(values(&new().write(&[1_u8; 4]).expect("again")), [1.0; 4]);
        }
        // A chunk of more than 1 GiB.
        let huge = file.create_dataset("b").shape(&[4]).chunks(&[1 << 31]);
        assert!(huge.write(&[1_u8; 4]).is_err());
        assert!(!std::fs::exists(folder.path("a.zarr/b")).unwrap());
        let level = Compression::Zstd { level: 23 };
        let new = file.create_dataset("b").shape(&[4]).compression(level);
        assert!(is_unsupported(&new.write(&[1_u8; 4])));
    }

    #[test]
    fn a_v2_hierarchy_can_be_changed_and_a_damaged_child_is_an_error() {
        let folder = Folder::new();
        let path = folder.path("old");
        for name in ["old", "old/a", "old/b"] {
            std::fs::create_dir(folder.path(name)).unwrap();
        }
        std::fs::write(folder.path("old/.zgroup"), r#"{"zarr_format": 2}"#).unwrap();
        std::fs::write(
            folder.path("old/a/.zarray"),
            r#"{"zarr_format": 2, "shape": [4], "chunks": [3], "dtype": ">i2", "order": "C",
                "fill_value": 5, "filters": null, "compressor": {"id": "zlib", "level": 1}}"#,
        )
        .unwrap();
        let file = open_to_write(&path).expect("open");
        let dataset = file.dataset("a").expect("dataset");
        assert_eq!(values(&dataset), [5.0; 4]);
        let compression = dataset.metadata().unwrap().compression;
        assert_eq!(compression, Compression::Deflate { level: 1 });
        let last = Selection::Hyperslab(Hyperslab::contiguous(&[3], &[1]));
        dataset.write_raw(&last, &[1, 0]).expect("write");
        assert_eq!(values(&dataset), [5.0, 5.0, 5.0, 256.0]);
        file.attributes().set("n", 1).expect("attribute");
        file.create_group("c").expect("group");
        assert!(is_unsupported(
            &file.create_dataset("d").shape(&[1]).write(&[1_u8])
        ));

        std::fs::write(folder.path("old/b/.zgroup"), [0xFF]).unwrap();
        assert!(file.group("/").unwrap().children().is_err());
        assert_eq!(values(&file.dataset("a").unwrap())[0], 5.0);
    }
}
