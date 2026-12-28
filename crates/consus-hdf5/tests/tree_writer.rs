#![cfg(feature = "alloc")]

//! `Hdf5TreeWriter`: objects by path, and the file of each commit.

use consus_core::{
    AttributeValue, Datatype, Error, FileRead, NodeType, NumericElement, Result, Selection, Shape,
};
use consus_hdf5::attribute::Hdf5Attribute;
use consus_hdf5::file::Hdf5File;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps, Hdf5TreeWriter};
use consus_hdf5::property_list::DatasetLayout;
use consus_io::{MemCursor, SliceReader, WriteAt};

const U8: Datatype = u8::DATATYPE;

fn props() -> DatasetCreationProps {
    DatasetCreationProps::default()
}

fn tree() -> Hdf5TreeWriter<MemCursor> {
    Hdf5TreeWriter::create(FileCreationProps::default(), MemCursor::new()).expect("create")
}

fn add<W: WriteAt>(tree: &mut Hdf5TreeWriter<W>, path: &str, data: &[u8]) -> Result<u64> {
    let shape = Shape::fixed(&[data.len()]);
    tree.add_dataset(path, &U8, &shape, Some(data), &props())
}

fn names(file: &dyn FileRead, path: &str) -> Vec<(String, NodeType)> {
    let mut names = Vec::new();
    file.for_each_child_at(path, &mut |name, kind| {
        names.push((name.into(), kind));
        true
    })
    .expect(path);
    assert_eq!(file.num_children_at(path).expect(path), names.len());
    names
}

fn data(file: &dyn FileRead, path: &str) -> Vec<u8> {
    let shape = file.dataset_shape(path).expect(path);
    let mut data = vec![0xEE; shape.num_elements()];
    file.read_dataset_raw(path, &Selection::All, &mut data)
        .expect(path);
    data
}

#[test]
fn the_sink_has_the_file_of_the_last_commit() {
    let mut tree = tree();
    let open = |image: Vec<u8>| Hdf5File::open(MemCursor::from_bytes(image)).expect("open");
    let empty = open(tree.sink().as_bytes().to_vec());
    assert_eq!(names(&empty, "/"), []);

    add(&mut tree, "/a/b/one", &[1, 2]).expect("one");
    add(&mut tree, "two", &[3]).expect("two");
    assert_eq!(names(&open(tree.sink().as_bytes().to_vec()), "/"), []);
    tree.commit().expect("commit");

    let group = |name: &str| (name.to_string(), NodeType::Group);
    let dataset = |name: &str| (name.to_string(), NodeType::Dataset);
    let first = open(tree.sink().as_bytes().to_vec());
    assert_eq!(names(&first, "/"), [group("a"), dataset("two")]);
    assert_eq!(names(&first, "a"), [group("b")]);
    assert_eq!(data(&first, "a/b/one"), [1, 2]);

    // The other group is not written again.
    tree.create_group("c/d/").expect("group");
    let before = tree.sink().as_bytes().len();
    tree.commit().expect("commit");
    let after = tree.sink().as_bytes().len();
    assert!(after - before < 200, "{}", after - before);
    tree.commit().expect("nothing to write");
    assert_eq!(tree.sink().as_bytes().len(), after);

    add(&mut tree, "a/b/three", &[4]).expect("three");
    tree.commit().expect("commit");
    let last = open(tree.sink().as_bytes().to_vec());
    assert_eq!(names(&last, "/"), [group("a"), group("c"), dataset("two")]);
    assert_eq!(names(&last, "/a/b"), [dataset("one"), dataset("three")]);
    assert_eq!(names(&last, "/c"), [group("d")]);
    assert_eq!(data(&last, "/two"), [3]);
}

#[test]
fn the_tree_knows_its_objects_before_a_commit() {
    let mut tree = tree();
    let address = add(&mut tree, "a/one", &[1, 2]).expect("one");
    tree.create_group("a/b").expect("group");
    for (path, kind) in [
        ("/", Some(NodeType::Group)),
        ("", Some(NodeType::Group)),
        ("//a/.", Some(NodeType::Group)),
        ("/a/one", Some(NodeType::Dataset)),
        ("one", None),
        ("a/one/more", None),
    ] {
        assert_eq!(tree.node_type(path), kind, "{path}");
    }
    assert_eq!(tree.dataset_address("a/one"), Some(address));
    assert_eq!(tree.dataset_address("a"), None);
    let children: Vec<_> = tree.children("a").expect("a").collect();
    assert_eq!(
        children,
        [("b", NodeType::Group), ("one", NodeType::Dataset)]
    );
    assert_eq!(tree.children("/").expect("root").count(), 1);
    assert!(tree.children("a/one").is_none() && tree.children("b").is_none());

    // The dataset can be read through the reader of the first commit.
    let file = Hdf5File::open(SliceReader::new(tree.sink().as_bytes())).expect("open");
    let dataset = file.dataset_at(address).expect("dataset");
    let all = file
        .read_selection(&dataset, &Selection::All)
        .expect("data");
    assert_eq!(all, [1, 2]);
}

#[test]
fn what_is_refused_changes_nothing() {
    let mut tree = tree();
    add(&mut tree, "a/one", &[1]).expect("one");
    let invalid = |result: Result<u64>| {
        assert!(matches!(result, Err(Error::InvalidFormat { .. })));
    };
    invalid(add(&mut tree, "a/one", &[2]));
    invalid(add(&mut tree, "a", &[2]));
    invalid(add(&mut tree, "/", &[2]));
    invalid(add(&mut tree, "a/one/below", &[2]));
    invalid(tree.create_group("a/one/below").map(|()| 0));
    invalid(tree.create_group("a/one").map(|()| 0));

    // What a file could not have, or h5py would show as another name.
    let deep = "a/".repeat(1025);
    for path in ["a\0b", "new/a\0/b", &"n".repeat(65_001), &deep] {
        let dataset = add(&mut tree, path, &[1]).map(drop);
        for refused in [dataset, tree.create_group(path)] {
            assert!(matches!(refused, Err(Error::UnsupportedFeature { .. })));
        }
    }
    tree.create_group(&"n".repeat(65_000)).expect("long");
    tree.create_group(&deep[2..]).expect("deep");

    let shape = Shape::fixed(&[2]);
    let short = tree.add_dataset("new/short", &U8, &shape, Some(&[1]), &props());
    assert!(matches!(short, Err(Error::ShapeError { .. })));
    let compact = DatasetCreationProps {
        layout: DatasetLayout::Compact,
        ..props()
    };
    let compact = tree.add_dataset("new/compact", &U8, &shape, None, &compact);
    assert!(matches!(compact, Err(Error::UnsupportedFeature { .. })));
    // The groups on the way are not made for a dataset that is not.
    assert_eq!(tree.node_type("new"), None);

    tree.commit().expect("commit");
    for path in ["a", "none", "/"] {
        let other = tree.replace_dataset(path, &U8, &shape, None, &props());
        assert!(matches!(other, Err(Error::NotFound { .. })), "{path}");
    }
}

#[test]
fn a_dataset_can_be_replaced() {
    let mut tree = tree();
    let shape = Shape::fixed(&[2]);
    tree.add_dataset("a/one", &U8, &shape, None, &props())
        .expect("one");
    tree.commit().expect("commit");
    let file = Hdf5File::open(SliceReader::new(tree.sink().as_bytes())).expect("open");
    assert_eq!(data(&file, "a/one"), [0, 0]);

    let filled = DatasetCreationProps {
        fill_value: Some(vec![9]),
        ..props()
    };
    tree.replace_dataset("a/one", &U8, &shape, None, &filled)
        .expect("replace");
    tree.commit().expect("commit");
    let file = Hdf5File::open(SliceReader::new(tree.sink().as_bytes())).expect("open");
    assert_eq!(data(&file, "a/one"), [9, 9]);

    tree.replace_dataset("a/one", &U8, &shape, Some(&[5, 6]), &props())
        .expect("replace");
    tree.commit().expect("commit");
    let file = Hdf5File::open(SliceReader::new(tree.sink().as_bytes())).expect("open");
    assert_eq!(data(&file, "a/one"), [5, 6]);
    assert_eq!(names(&file, "a").len(), 1);
}

/// Fails after a number of writes.
struct Failing(MemCursor, usize);

impl WriteAt for Failing {
    fn write_at(&mut self, pos: u64, data: &[u8]) -> Result<()> {
        self.1 = self.1.checked_sub(1).ok_or(Error::ReadOnly)?;
        self.0.write_at(pos, data)
    }

    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A commit that fails can be tried again, and leaves the file before it.
#[test]
fn a_failed_commit_keeps_the_last_file() {
    for allowed in 0..8 {
        let sink = Failing(MemCursor::new(), 2 + allowed);
        let mut tree = Hdf5TreeWriter::create(FileCreationProps::default(), sink).expect("create");
        let done = add(&mut tree, "a/one", &[1])
            .and_then(|_| add(&mut tree, "two", &[2]))
            .and_then(|_| tree.commit());
        // Data and header of two datasets, two groups and the superblock.
        assert_eq!(done.is_ok(), allowed == 7, "{allowed}");
        let file = Hdf5File::open(SliceReader::new(tree.sink().0.as_bytes())).expect("open");
        assert_eq!(names(&file, "/").len(), if allowed == 7 { 2 } else { 0 });
    }
}

/// Memory that takes no byte at or after `limit`.
struct Limited {
    memory: MemCursor,
    limit: u64,
}

impl WriteAt for Limited {
    fn write_at(&mut self, position: u64, data: &[u8]) -> Result<()> {
        if position + data.len() as u64 > self.limit {
            return Err(Error::Overflow);
        }
        self.memory.write_at(position, data)
    }

    fn flush(&mut self) -> Result<()> {
        self.memory.flush()
    }
}

#[test]
fn a_dataset_that_was_not_written_takes_no_space() {
    let sink = Limited {
        memory: MemCursor::new(),
        limit: 4000,
    };
    let mut tree = Hdf5TreeWriter::create(FileCreationProps::default(), sink).expect("create");
    add(&mut tree, "first", &[1; 500]).expect("first");
    let chunked = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(vec![1000]),
        ..props()
    };
    // The first chunks fit, and the last does not.
    let shape = Shape::fixed(&[5000]);
    let failed = tree.add_dataset("large", &U8, &shape, Some(&[2; 5000]), &chunked);
    assert!(failed.is_err());
    assert!(add(&mut tree, "large", &[2; 5000]).is_err());
    add(&mut tree, "second", &[3; 1500]).expect("second");
    tree.commit().expect("commit");

    let image = tree.sink().memory.as_bytes().to_vec();
    let file = Hdf5File::open(MemCursor::from_bytes(image)).expect("open");
    assert_eq!(names(&file, "/").len(), 2);
    assert_eq!(data(&file, "first"), [1; 500]);
    assert_eq!(data(&file, "second"), [3; 1500]);
}

/// The attributes of the object at `path`, in the file and in the writer.
fn attributes(tree: &Hdf5TreeWriter<MemCursor>, path: &str) -> Vec<(String, AttributeValue)> {
    let values = |attributes: Vec<Hdf5Attribute>| -> Vec<_> {
        attributes
            .into_iter()
            .map(|attribute| (attribute.name.clone(), attribute.decode_value().unwrap()))
            .collect()
    };
    let image = tree.sink().as_bytes().to_vec();
    let file = Hdf5File::open(MemCursor::from_bytes(image)).expect("open");
    let address = file.open_path(path).expect(path);
    let stored = values(file.attributes_at(address).expect(path));
    assert_eq!(values(tree.attributes(path).expect(path)), stored);
    stored
}

#[test]
fn attributes_can_change_until_a_commit() {
    let mut tree = tree();
    tree.create_group("/a/b").expect("group");
    add(&mut tree, "/a/data", &[1, 2, 3]).expect("dataset");
    tree.commit().expect("commit");

    let set = |tree: &mut Hdf5TreeWriter<MemCursor>, path: &str, name: &str, value: i64| {
        let raw = value.to_le_bytes();
        tree.set_attribute(path, name, &i64::DATATYPE, &Shape::scalar(), &raw)
    };
    let int = |name: &str, value| (name.to_string(), AttributeValue::Int(value));
    for (path, value) in [("/", 1), ("/a", 2), ("/a/b", 3), ("/a/data", 4)] {
        set(&mut tree, path, "level", value).expect(path);
    }
    let check = |tree: &mut Hdf5TreeWriter<MemCursor>, expected: &[_]| {
        tree.commit().expect("commit");
        assert_eq!(attributes(tree, "/"), [int("level", 1)]);
        assert_eq!(attributes(tree, "/a"), [int("level", 2)]);
        assert_eq!(attributes(tree, "/a/b"), [int("level", 3)]);
        assert_eq!(attributes(tree, "/a/data"), expected);
    };
    check(&mut tree, &[int("level", 4)]);
    set(&mut tree, "/a/data", "level", 5).expect("replace");
    set(&mut tree, "/a/data", "größe", 6).expect("add");
    check(&mut tree, &[int("größe", 6), int("level", 5)]);

    // Other data does not take the attributes away.
    let shape = Shape::fixed(&[2]);
    tree.replace_dataset("/a/data", &U8, &shape, Some(&[8, 9]), &props())
        .expect("replace");
    check(&mut tree, &[int("größe", 6), int("level", 5)]);
    let image = tree.sink().as_bytes().to_vec();
    let file = Hdf5File::open(MemCursor::from_bytes(image)).expect("open");
    assert_eq!(data(&file, "/a/data"), [8, 9]);

    // What is refused changes nothing.
    let mut raw = |path: &str, name: &str, datatype: &Datatype, shape: &[usize], bytes: usize| {
        tree.set_attribute(path, name, datatype, &Shape::fixed(shape), &vec![1; bytes])
    };
    assert!(matches!(
        raw("/a/none", "x", &U8, &[1], 1),
        Err(Error::NotFound { .. })
    ));
    let text = Datatype::VariableString {
        encoding: consus_core::StringEncoding::Utf8,
    };
    for (name, datatype) in [("", &U8), ("a\0b", &U8), ("x", &text)] {
        assert!(matches!(
            raw("/a", name, datatype, &[1], 1),
            Err(Error::UnsupportedFeature { .. })
        ));
    }
    assert!(matches!(
        raw("/a", "x", &U8, &[2], 1),
        Err(Error::ShapeError { .. })
    ));
    assert!(matches!(
        raw("/a", "x", &U8, &[65_535], 65_535),
        Err(Error::CapacityExceeded { .. })
    ));
    check(&mut tree, &[int("größe", 6), int("level", 5)]);
}
