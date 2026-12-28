#![cfg(feature = "alloc")]

//! Reads of a selection, compared with the elements of a read of the whole dataset,
//! and the format-neutral traits.

use consus_core::{
    Compression, Error, FileRead, HasAttributes, Hyperslab, HyperslabDim, NodeType, NumericElement,
    ParseBudget, PointSelection, Selection, Shape,
};
use consus_hdf5::Hdf5FileBuilder;
use consus_hdf5::dataset::{Hdf5Dataset, StorageLayout};
use consus_hdf5::file::Hdf5File;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps};
use consus_hdf5::property_list::DatasetLayout;
use consus_io::{ReadAt, SliceReader};
use std::sync::atomic::{AtomicUsize, Ordering};

type File<'a> = Hdf5File<SliceReader<'a>>;

/// Files of libhdf5 and earlier versions of Consus, with every layout and index.
const FILES: [(&str, &[u8]); 10] = [
    ("earliest", include_bytes!("data/chunk_index_earliest.h5")),
    ("v110", include_bytes!("data/chunk_index_v110.h5")),
    ("latest", include_bytes!("data/chunk_index_latest.h5")),
    ("edge tree", include_bytes!("data/edge_tree.h5")),
    ("edge array", include_bytes!("data/edge_array.h5")),
    // Chunks that are stored without their part past the dataset.
    ("legacy tree", include_bytes!("data/legacy_tree.h5")),
    ("legacy array", include_bytes!("data/legacy_array.h5")),
    ("old layouts", include_bytes!("data/old_layouts.h5")),
    ("typed", include_bytes!("data/typed_arrays_latest.h5")),
    ("metadata", include_bytes!("data/metadata_latest.h5")),
];

fn open(bytes: &[u8]) -> File<'_> {
    Hdf5File::open(SliceReader::new(bytes)).expect("open")
}

fn selections(dims: &[usize]) -> Vec<Selection> {
    let slab = |dim: &dyn Fn(usize) -> (usize, usize, usize, usize)| {
        let dims: Vec<_> = dims
            .iter()
            .map(|&extent| {
                let (start, stride, count, block) = dim(extent);
                HyperslabDim {
                    start,
                    stride,
                    count,
                    block,
                }
            })
            .collect();
        Selection::Hyperslab(Hyperslab::new(&dims))
    };
    let mut selections = vec![Selection::All, Selection::None];
    if dims.is_empty() || dims.contains(&0) {
        return selections;
    }
    selections.extend([
        slab(&|extent| (0, 1, extent, 1)),
        slab(&|extent| (extent - 1, 1, 1, 1)),
        slab(&|extent| (extent / 3, 1, extent - extent / 3, 1)),
        slab(&|extent| (0, 2, extent.div_ceil(2), 1)),
        slab(&|extent| (extent / 4, 3, (extent - extent / 4 + 1) / 3, 2)),
        slab(&|extent| (0, 1, extent / 2, 1)),
    ]);
    // The first dimension in part and the others complete, and the other way round.
    for part in 0..dims.len() {
        let axis = std::cell::Cell::new(0);
        selections.push(slab(&|extent| {
            let this = axis.replace(axis.get() + 1);
            if this == part {
                (extent / 2, 1, 1, 1)
            } else {
                (0, 1, extent, 1)
            }
        }));
    }
    let coords = (0..20)
        .flat_map(|n| dims.iter().map(move |extent| (n * 7919 + 13) % extent))
        .collect();
    selections.push(Selection::Points(PointSelection {
        rank: dims.len(),
        coords,
    }));
    selections
}

fn check(file: &File<'_>, dataset: &Hdf5Dataset, name: &str) -> usize {
    let Some(size) = dataset.datatype.element_size() else {
        let error = file.read_selection(dataset, &Selection::All);
        assert!(matches!(error, Err(Error::UnsupportedFeature { .. })));
        return 0;
    };
    let Ok(all) = file.read_dataset_raw(dataset, None) else {
        assert!(file.read_selection(dataset, &Selection::All).is_err());
        return 0;
    };
    let selections = selections(&dataset.shape.current_dims());
    for selection in &selections {
        let mut expected = Vec::new();
        selection
            .try_for_each_run(&dataset.shape, |first, length| {
                expected.extend_from_slice(&all[first * size..][..length * size]);
                Ok(())
            })
            .expect(name);
        let read = file.read_selection(dataset, selection).expect(name);
        assert_eq!(read, expected, "{name} {selection:?}");
        // What a caller has in the buffer does not matter.
        let mut buf = vec![0xEE; expected.len() + 1];
        let bytes = file.read_selection_into(dataset, selection, &mut buf);
        assert_eq!(bytes.expect(name), expected.len());
        assert_eq!(buf.pop(), Some(0xEE), "{name} {selection:?}");
        assert_eq!(buf, expected, "{name} {selection:?}");
    }
    selections.len()
}

fn walk(file: &File<'_>, path: &str, visit: &mut dyn FnMut(&str, &Hdf5Dataset)) {
    let read: &dyn FileRead = file;
    let mut children = Vec::new();
    read.for_each_child_at(path, &mut |name, kind| {
        children.push((format!("{path}/{name}"), kind));
        true
    })
    .expect(path);
    for (path, kind) in children {
        match kind {
            // A soft link can lead back to its group.
            NodeType::Group if path.len() < 40 => walk(file, &path, visit),
            NodeType::Dataset => {
                let address = file.open_path(&path).expect(&path);
                visit(&path, &file.dataset_at(address).expect(&path));
            }
            _ => {}
        }
    }
}

#[test]
fn a_selection_has_the_elements_of_the_dataset() {
    let mut checked = 0;
    for (name, bytes) in FILES {
        let file = open(bytes);
        walk(&file, "", &mut |path, dataset| {
            checked += check(&file, dataset, &format!("{name}{path}"));
        });
    }
    assert!(checked > 1000, "{checked}");
}

fn raw() -> Vec<u8> {
    (0..1000_u32).map(|n| n as u8).collect()
}

/// A file with 1000 bytes in chunks of 250, and the same without chunks.
fn image() -> Vec<u8> {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let raw = raw();
    let chunked = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(vec![250]),
        ..DatasetCreationProps::default()
    };
    for (name, props) in [
        ("chunked", chunked),
        ("plain", DatasetCreationProps::default()),
    ] {
        let shape = Shape::fixed(&[1000]);
        builder
            .add_dataset(name, &u8::DATATYPE, &shape, &raw, &props)
            .expect(name);
    }
    builder.finish().expect("image")
}

/// Counts the reads of its bytes.
struct Counted<'a>(&'a [u8], AtomicUsize);

impl ReadAt for Counted<'_> {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> consus_core::Result<()> {
        self.1.fetch_add(1, Ordering::Relaxed);
        SliceReader::new(self.0).read_at(pos, buf)
    }
}

/// The second read of a dataset does not read its index, and has its chunk only.
#[cfg(feature = "std")]
#[test]
fn the_index_of_a_dataset_is_read_once() {
    let image = include_bytes!("data/chunk_index_latest.h5");
    let file = Hdf5File::open(Counted(image, AtomicUsize::new(0))).expect("open");
    let mut compared = 0;
    for (name, address, _) in file.list_root_group().expect("root") {
        let Ok(dataset) = file.dataset_at(address) else {
            continue;
        };
        if dataset.layout != StorageLayout::Chunked || dataset.shape.current_dims().contains(&0) {
            continue;
        }
        let one = Selection::Hyperslab(Hyperslab::contiguous(
            &vec![0; dataset.shape.rank()],
            &vec![1; dataset.shape.rank()],
        ));
        let reads = || {
            let before = file.source().1.load(Ordering::Relaxed);
            let data = file.read_selection(&dataset, &one).expect(&name);
            (data, file.source().1.load(Ordering::Relaxed) - before)
        };
        let ((first, all), (second, without_index)) = (reads(), reads());
        assert_eq!(first, second, "{name}");
        assert!(without_index <= all, "{name}");
        compared += usize::from(without_index < all);
    }
    assert!(compared > 5, "{compared}");
}

/// Only what the file may not have is within the budget.
#[test]
fn the_budget_limits_what_the_file_does_not_have() {
    let image = image();
    let budget = ParseBudget::new(500, 500, 16);
    let file = Hdf5File::open_with_budget(SliceReader::new(&image), budget).expect("open");
    for name in ["chunked", "plain"] {
        let mut dataset = file
            .dataset_at(file.open_path(name).expect(name))
            .expect(name);
        assert_eq!(
            file.read_selection(&dataset, &Selection::All).expect(name),
            raw()
        );
        // This shape is not that of the file.
        dataset.shape = Shape::fixed(&[1 << 40]);
        let error = file.read_selection(&dataset, &Selection::All);
        assert!(
            matches!(error, Err(Error::ResourceLimit { .. })),
            "{name}: {error:?}"
        );
        dataset.shape = Shape::fixed(&[usize::MAX, 2]);
        let error = file.read_selection(&dataset, &Selection::All);
        assert!(matches!(error, Err(Error::Overflow)), "{name}: {error:?}");
    }
}

#[test]
fn errors_of_a_selection() {
    let image = image();
    let file = open(&image);
    for name in ["chunked", "plain"] {
        let read = |selection: &Selection, length: usize| {
            FileRead::read_dataset_raw(&file, name, selection, &mut vec![0; length])
        };
        let outside = Selection::Hyperslab(Hyperslab::contiguous(&[995], &[6]));
        assert!(matches!(
            read(&outside, 6),
            Err(Error::SelectionOutOfBounds)
        ));
        assert!(matches!(
            read(&Selection::All, 999),
            Err(Error::BufferTooSmall {
                required: 1000,
                provided: 999
            })
        ));
    }
}

#[test]
fn the_format_neutral_traits() {
    let bytes = include_bytes!("data/typed_arrays_latest.h5");
    let file = open(bytes);
    let read: &dyn FileRead = &file;
    assert_eq!(read.format(), "hdf5");
    assert!(read.exists("/numbers/f8").unwrap() && read.exists("alias").unwrap());
    assert!(!read.exists("dangling").unwrap());
    assert_eq!(read.node_type_at("/").unwrap(), NodeType::Group);
    assert_eq!(read.node_type_at("/volume").unwrap(), NodeType::Dataset);
    assert!(matches!(
        read.node_type_at("absent"),
        Err(Error::NotFound { .. })
    ));
    for result in [
        read.num_children_at("volume").map(drop),
        read.dataset_shape("numbers").map(drop),
        read.dataset_datatype("/").map(drop),
    ] {
        assert!(matches!(result, Err(Error::InvalidFormat { .. })));
    }

    // Links to nowhere, to themselves and to another file are counted, not visited.
    let mut names = Vec::new();
    read.for_each_child_at("/", &mut |name, _| {
        names.push(name.to_string());
        true
    })
    .unwrap();
    assert!(names.contains(&"alias".into()) && names.contains(&"volume".into()));
    assert!(!names.contains(&"dangling".into()) && !names.contains(&"cycle".into()));
    assert!(read.num_children_at("/").unwrap() > names.len());
    let mut calls = 0;
    read.for_each_child_at("/", &mut |_, _| {
        calls += 1;
        false
    })
    .unwrap();
    assert_eq!(calls, 1);
}

#[test]
fn the_attributes_of_the_root() {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let shape = Shape::fixed(&[2]);
    for (name, data) in [("one", [1, 2]), ("two", [3, 4])] {
        builder
            .add_root_attribute(name, &u8::DATATYPE, &shape, &data)
            .unwrap();
    }
    let image = builder.finish().unwrap();
    let file = open(&image);
    assert_eq!(file.num_attributes().unwrap(), 2);
    assert!(file.has_attribute("two").unwrap() && !file.has_attribute("three").unwrap());
    assert_eq!(file.attribute_datatype("two").unwrap(), u8::DATATYPE);
    let mut buf = [0; 3];
    assert_eq!(file.read_attribute_raw("two", &mut buf).unwrap(), 2);
    assert_eq!(buf, [3, 4, 0]);
    assert!(matches!(
        file.read_attribute_raw("two", &mut buf[..1]),
        Err(Error::BufferTooSmall {
            required: 2,
            provided: 1
        })
    ));
    assert!(matches!(
        file.read_attribute_raw("three", &mut buf),
        Err(Error::NotFound { .. })
    ));
    let mut names = Vec::new();
    file.for_each_attribute(&mut |name| {
        names.push(name.to_string());
        false
    })
    .unwrap();
    assert_eq!(names, ["one"]);
}

#[test]
fn the_compression_and_the_chunks_of_a_dataset() {
    let shape = Shape::fixed(&[4]);
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let mut expected = vec![("none", vec![], Compression::None)];
    expected.push(("shuffle", vec![2], Compression::None));
    #[cfg(feature = "deflate")]
    expected.push(("deflate", vec![2], Compression::Deflate { level: 3 }));
    #[cfg(feature = "zstd")]
    expected.push(("zstd", vec![], Compression::Zstd { level: -2 }));
    #[cfg(feature = "lz4")]
    expected.push(("lz4", vec![], Compression::Lz4));
    for (name, filters, compression) in &expected {
        let props = DatasetCreationProps {
            layout: DatasetLayout::Chunked,
            chunk_dims: Some(vec![3]),
            compression: compression.clone(),
            filters: filters.clone(),
            ..DatasetCreationProps::default()
        };
        builder
            .add_dataset(name, &u8::DATATYPE, &shape, &[1, 2, 3, 4], &props)
            .expect(name);
    }
    builder
        .add_dataset(
            "plain",
            &u8::DATATYPE,
            &shape,
            &[0; 4],
            &DatasetCreationProps::default(),
        )
        .unwrap();
    let image = builder.finish().unwrap();
    let file = open(&image);
    for (name, _, compression) in expected {
        assert_eq!(file.dataset_compression(name).expect(name), compression);
        let chunk = file.dataset_chunk_shape(name).expect(name).expect(name);
        assert_eq!(chunk.dims(), [3]);
    }
    assert_eq!(file.dataset_chunk_shape("plain").unwrap(), None);
    assert_eq!(
        file.dataset_compression("plain").unwrap(),
        Compression::None
    );
}
