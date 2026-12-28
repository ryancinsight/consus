use super::*;
use crate::chunk::{Selection as Steps, read_array};
use crate::metadata::{ChunkKeyEncoding, Codec, FillValue};
use crate::store::{FsStore, InMemoryStore, PrefixedStore};
use alloc::vec;
use consus_core::{
    ByteOrder, Datatype, Hyperslab, HyperslabDim, NumericElement, PointSelection, Shape,
};
use proptest::prelude::*;

fn meta(shape: &[usize], chunks: &[usize], dtype: &str) -> ArrayMetadata {
    ArrayMetadata {
        version: ZarrVersion::V3,
        shape: shape.to_vec(),
        chunks: chunks.to_vec(),
        dtype: dtype.to_string(),
        fill_value: FillValue::Int(7),
        order: 'C',
        codecs: vec![],
        chunk_key_encoding: ChunkKeyEncoding::default(),
        dimension_names: None,
    }
}

fn v2_store(entries: &[(&str, &str)]) -> InMemoryStore {
    let entry = |&(key, value): &(&str, &str)| (key.to_string(), value.as_bytes().to_vec());
    InMemoryStore::from_entries(entries.iter().map(entry))
}

const V2_ARRAY_TEXT: &str = r#"{"zarr_format": 2, "shape": [2, 2], "chunks": [1, 2],
    "dtype": ">i2", "fill_value": 3, "order": "C", "compressor": null, "filters": null}"#;
const V2_GROUP_TEXT: &str = r#"{"zarr_format": 2}"#;

fn names(children: &[(&str, NodeType)]) -> Vec<(String, NodeType)> {
    children
        .iter()
        .map(|&(name, kind)| (name.to_string(), kind))
        .collect()
}

fn nodes_can_be_created_and_listed(store: impl Store) {
    let mut zarr = Hierarchy::create(store, ZarrVersion::V3).expect("create");
    assert_eq!(zarr.children("/").unwrap(), []);
    zarr.create_group("/a/b").expect("group");
    zarr.create_group("a").expect("it exists");
    zarr.create_group("/").expect("so does the root");
    zarr.create_array("/a/data", &meta(&[3], &[2], "uint8"))
        .expect("array");
    zarr.create_array("x/y", &meta(&[], &[], "uint8"))
        .expect("array in a new group");

    let (group, dataset) = (NodeType::Group, NodeType::Dataset);
    assert_eq!(
        zarr.children("").unwrap(),
        names(&[("a", group), ("x", group)])
    );
    assert_eq!(
        zarr.children("/a/").unwrap(),
        names(&[("b", group), ("data", dataset)])
    );
    assert_eq!(zarr.children("/a/b").unwrap(), []);

    // The chunks of an array are no nodes, and it has no children.
    zarr.write("a/data", &Selection::All, &[1, 2, 3])
        .expect("write");
    assert_eq!(zarr.read("a/data", &Selection::All).unwrap(), [1, 2, 3]);
    assert_eq!(zarr.read("x/y", &Selection::All).unwrap(), [7]);
    for path in [
        "a/data/c",
        "a/data/c/0",
        "a/data/c/0/x",
        "none",
        "..",
        "a/../a",
    ] {
        assert_eq!(zarr.node_type(path).unwrap(), None, "{path}");
    }
    assert!(matches!(
        zarr.children("a/data"),
        Err(Error::InvalidFormat { .. })
    ));
    assert!(matches!(zarr.children("c"), Err(Error::NotFound { .. })));
    assert!(matches!(zarr.array("a"), Err(Error::InvalidFormat { .. })));

    let array = meta(&[1], &[1], "uint8");
    for path in ["a/data", "a", "/", "a/data/below"] {
        let created = zarr.create_array(path, &array);
        assert!(
            matches!(created, Err(Error::InvalidFormat { .. })),
            "{path}"
        );
    }
    assert!(zarr.create_group("a/data").is_err());
    for path in ["..", "a/./b", "__x", "a/zarr.json", ".zgroup/b", "a\0b"] {
        let created = zarr.create_group(path);
        assert!(
            matches!(created, Err(Error::UnsupportedFeature { .. })),
            "{path}"
        );
    }

    let version = Hierarchy::open(zarr.store).expect("open");
    assert_eq!(version.version(), ZarrVersion::V3);
    let again = Hierarchy::create(version.store, ZarrVersion::V2);
    assert!(matches!(again, Err(Error::InvalidFormat { .. })));
}

#[test]
fn nodes_can_be_created_and_listed_in_every_store() {
    nodes_can_be_created_and_listed(InMemoryStore::new());
    nodes_can_be_created_and_listed(PrefixedStore::new(InMemoryStore::new(), "data"));
    let folder = tempfile::tempdir().unwrap();
    nodes_can_be_created_and_listed(FsStore::create(folder.path().join("new")).unwrap());
    let store = FsStore::create(folder.path().join("prefixed")).unwrap();
    nodes_can_be_created_and_listed(PrefixedStore::new(store, "a/b"));
}

#[test]
fn a_store_without_a_root_is_not_opened() {
    let opened = Hierarchy::open(InMemoryStore::new());
    assert!(matches!(opened, Err(Error::NotFound { .. })));
    for text in ["{", "{}", r#"{"node_type": "other"}"#, "\u{0}"] {
        let opened = Hierarchy::open(v2_store(&[("zarr.json", text)]));
        assert!(matches!(opened, Err(Error::InvalidFormat { .. })), "{text}");
    }
}

#[test]
fn a_v2_hierarchy_can_be_read_and_changed() {
    let mut zarr = Hierarchy::open(v2_store(&[
        (".zgroup", V2_GROUP_TEXT),
        (".zmetadata", "{}"),
        ("g/.zgroup", V2_GROUP_TEXT),
        ("g/a/.zarray", V2_ARRAY_TEXT),
        ("g/a/.zattrs", r#"{"unit": "K"}"#),
        ("g/a/1.0", "\u{0}\u{5}\u{0}\u{6}"),
    ]))
    .expect("open");
    assert_eq!(zarr.version(), ZarrVersion::V2);
    assert_eq!(
        zarr.children("g").unwrap(),
        names(&[("a", NodeType::Dataset)])
    );
    let array = zarr.array("g/a").unwrap();
    assert_eq!(
        array.datatype(),
        Some(Datatype::Integer {
            bits: 16.try_into().unwrap(),
            byte_order: ByteOrder::BigEndian,
            signed: true
        })
    );
    let all = zarr.read("g/a", &Selection::All).unwrap();
    assert_eq!(all, [0, 3, 0, 3, 0, 5, 0, 6]);
    zarr.write("g/a", &Selection::All, &[1; 8]).expect("write");
    assert!(zarr.store().contains(".zmetadata").unwrap());

    zarr.set_attribute("g/a", "n", &1.into())
        .expect("attribute");
    assert!(!zarr.store().contains(".zmetadata").unwrap());
    let attributes = zarr.attributes("g/a").unwrap();
    let found: Vec<_> = attributes
        .iter()
        .map(|(name, attribute)| (name.as_str(), attribute.as_ref().unwrap().value.clone()))
        .collect();
    assert_eq!(found, [("n", 1.into()), ("unit", "K".into())]);
    assert!(zarr.attributes("g").unwrap().is_empty());

    zarr.create_group("g/b/c").expect("group");
    assert_eq!(zarr.node_type("g/b").unwrap(), Some(NodeType::Group));
    assert!(matches!(
        zarr.create_array("new", &meta(&[1], &[1], "uint8")),
        Err(Error::UnsupportedFeature { .. })
    ));
}

/// `zarr-python` refuses members that the specification does not have.
#[test]
fn the_document_of_a_new_group_has_what_zarr_defines() {
    let zarr = Hierarchy::create(InMemoryStore::new(), ZarrVersion::V3).unwrap();
    let document = members(&zarr.text("zarr.json").unwrap().unwrap(), "").unwrap();
    let names: Vec<_> = document.keys().map(String::as_str).collect();
    assert_eq!(names, ["node_type", "zarr_format"]);
}

#[test]
fn an_unknown_codec_is_named_in_the_error() {
    let text = V2_ARRAY_TEXT.replace(r#""compressor": null"#, r#""compressor": {"id": "lzma"}"#);
    let store = v2_store(&[(".zarray", text.as_str()), ("0.0", "chunk")]);
    let read = Hierarchy::open(store).unwrap().read("/", &Selection::All);
    assert!(read.unwrap_err().to_string().contains("lzma"));
}

#[test]
fn a_root_can_be_an_array() {
    let store = v2_store(&[(".zarray", V2_ARRAY_TEXT)]);
    let zarr = Hierarchy::open(store).expect("open");
    assert_eq!(zarr.node_type("/").unwrap(), Some(NodeType::Dataset));
    assert_eq!(zarr.read("/", &Selection::All).unwrap(), [0, 3].repeat(4));
}

/// What a change does not concern stays as it was written, also what this crate does not
/// know and numbers that it could not write again.
#[test]
fn a_new_attribute_changes_nothing_else() {
    let text = r#"{"zarr_format": 3, "node_type": "group", "other": {"b": 1, "a": 1.10},
        "consolidated_metadata": {"kind": "inline"},
        "attributes": {"large": 123456789012345678901234567890, "null": null}}"#;
    let mut zarr = Hierarchy::open(v2_store(&[("zarr.json", text)])).expect("open");
    zarr.create_group("g").expect("group");
    let stored = |zarr: &Hierarchy<InMemoryStore>| {
        String::from_utf8(zarr.store().get("zarr.json").unwrap()).unwrap()
    };
    assert!(!stored(&zarr).contains("consolidated"));

    let values: [(&str, AttributeValue); 8] = [
        ("empty", AttributeValue::StringArray(vec![])),
        ("float", 2.0.into()),
        ("floats", [0.1, 1e300].into()),
        ("int", i64::MIN.into()),
        ("ints", [-1, 1].into()),
        ("text", "a \"b\" µ".into()),
        ("texts", ["", "b"].into()),
        ("uint", u64::MAX.into()),
    ];
    for (name, value) in &values {
        zarr.set_attribute("/", name, value).expect(name);
    }
    let after = stored(&zarr);
    for part in [r#"{"b": 1, "a": 1.10}"#, "123456789012345678901234567890"] {
        assert!(after.contains(part), "{after}");
    }
    let attributes = zarr.attributes("/").unwrap();
    assert_eq!(attributes.len(), values.len() + 2);
    for (name, value) in values {
        let (_, attribute) = attributes.iter().find(|(found, _)| found == name).unwrap();
        assert_eq!(attribute.as_ref().unwrap().value, value);
    }
    let null = &attributes
        .iter()
        .find(|(name, _)| name == "null")
        .unwrap()
        .1;
    assert!(matches!(null, Err(Error::UnsupportedFeature { .. })));

    for value in [
        AttributeValue::Bytes(vec![1]),
        f64::NAN.into(),
        [1.0, f64::INFINITY].into(),
    ] {
        let set = zarr.set_attribute("/", "x", &value);
        assert!(matches!(set, Err(Error::UnsupportedFeature { .. })));
    }
    assert_eq!(stored(&zarr), after);
}

#[test]
fn json_that_no_attribute_value_has_is_an_error_of_its_own() {
    let text = r#"{"zarr_format": 3, "node_type": "group", "attributes": {
        "bool": true, "bools": [true, false], "mixed": [1, "a"], "nested": [[1], [2]],
        "numbers": [1, 2.5], "object": {}, "wide": [1, 18446744073709551615]}}"#;
    let zarr = Hierarchy::open(v2_store(&[("zarr.json", text)])).expect("open");
    let attributes = zarr.attributes("/").unwrap();
    let values: Vec<_> = attributes
        .iter()
        .map(|(name, attribute)| (name.as_str(), attribute.as_ref().ok().map(|a| &a.value)))
        .collect();
    let bools = [1_u64, 0].into();
    let numbers = [1.0, 2.5].into();
    let wide = [1, u64::MAX].into();
    assert_eq!(
        values,
        [
            ("bool", Some(&AttributeValue::Uint(1))),
            ("bools", Some(&bools)),
            ("mixed", None),
            ("nested", None),
            ("numbers", Some(&numbers)),
            ("object", None),
            ("wide", Some(&wide)),
        ]
    );
}

#[test]
fn the_datatype_is_that_of_the_elements() {
    let datatype = |version, dtype: &str| {
        ArrayMetadata {
            version,
            ..meta(&[1], &[1], dtype)
        }
        .datatype()
    };
    assert_eq!(datatype(ZarrVersion::V3, "float32"), Some(f32::DATATYPE));
    assert_eq!(datatype(ZarrVersion::V3, "uint64"), Some(u64::DATATYPE));
    assert_eq!(datatype(ZarrVersion::V3, "bool"), Some(Datatype::Boolean));
    let element_size = |dtype| datatype(ZarrVersion::V2, dtype).unwrap().element_size();
    for (dtype, size) in [
        ("<c8", 8),
        (">c16", 16),
        ("|S5", 5),
        ("<U3", 12),
        ("|V4", 4),
        ("<M8[ns]", 8),
    ] {
        assert_eq!(element_size(dtype), Some(size), "{dtype}");
    }
    for dtype in ["string", "int4", "|S0", "<U0", "|V0", ">c0"] {
        assert_eq!(datatype(ZarrVersion::V2, dtype), None, "{dtype}");
    }
}

/// A chunk shape in the metadata does not decide how much memory a read takes.
#[test]
fn a_chunk_of_any_stated_size_is_not_allocated() {
    let huge = meta(&[1 << 40], &[1 << 40], "uint8");
    let mut zarr = Hierarchy::create(InMemoryStore::new(), ZarrVersion::V3).unwrap();
    zarr.create_array("a", &huge).unwrap();
    let one = Selection::Hyperslab(Hyperslab::contiguous(&[5], &[1]));
    assert_eq!(zarr.read("a", &one).unwrap(), [7]);
    assert!(zarr.write("a", &one, &[1]).is_err());
    assert_eq!(zarr.store().list("a").unwrap(), ["a/zarr.json"]);
}

/// Of one dimension: its extent, its chunk, and a selection of it.
fn dimension() -> impl Strategy<Value = (usize, usize, HyperslabDim)> {
    (
        1usize..=9,
        1usize..=4,
        0usize..9,
        1usize..=3,
        0usize..3,
        0usize..=3,
    )
        .prop_map(|(extent, chunk, start, block, gap, count)| {
            let start = start % extent;
            let block = block.min(extent - start);
            let stride = block + gap;
            let most = (extent - start - block) / stride + 1;
            let dim = HyperslabDim {
                start,
                stride,
                count: count.min(most),
                block,
            };
            (extent, chunk, dim)
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// Any selection reads and writes the elements that its runs have.
    #[test]
    fn a_selection_has_the_elements_of_its_runs(
        dims in prop::collection::vec(dimension(), 1..=3),
        points in prop::option::of(prop::collection::vec(any::<[u8; 3]>(), 0..12)),
        shards in prop::option::of(1usize..=2),
    ) {
        let shape: Vec<usize> = dims.iter().map(|dim| dim.0).collect();
        let chunks: Vec<usize> = dims.iter().map(|dim| dim.1).collect();
        let selection = match points {
            Some(points) => {
                let coords: Vec<usize> = points
                    .iter()
                    .flat_map(|point| shape.iter().zip(point).map(|(n, &at)| usize::from(at) % n))
                    .collect();
                Selection::Points(PointSelection {
                    rank: shape.len(),
                    coords: coords.as_slice().into(),
                })
            }
            None => Selection::Hyperslab(Hyperslab::new(
                &dims.iter().map(|dim| dim.2).collect::<Vec<_>>(),
            )),
        };
        let mut meta = meta(&shape, &chunks, "uint16");
        if let Some(per_shard) = shards {
            meta.chunks.iter_mut().for_each(|extent| *extent *= per_shard);
            meta.codecs = vec![Codec {
                name: "sharding_indexed".into(),
                configuration: vec![
                    ("chunk_shape".into(), format!("{chunks:?}")),
                    ("codecs".into(), r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#.into()),
                    ("index_codecs".into(), r#"[{"name":"bytes","configuration":{"endian":"little"}}]"#.into()),
                ],
            }];
        }
        let elements: usize = shape.iter().product();
        let mut data: Vec<[u8; 2]> = (0..elements as u16).map(u16::to_ne_bytes).collect();
        let mut zarr = Hierarchy::create(InMemoryStore::new(), ZarrVersion::V3).unwrap();
        zarr.create_array("a", &meta).unwrap();
        zarr.write("a", &Selection::All, data.as_flattened()).unwrap();

        let mut selected = Vec::new();
        selection
            .try_for_each_run(&Shape::fixed(&shape), |start, length| {
                selected.extend(start..start + length);
                Ok(())
            })
            .unwrap();
        let expected: Vec<_> = selected.iter().map(|&at| data[at]).collect();
        prop_assert_eq!(zarr.read("a", &selection).unwrap(), expected.as_flattened());

        let new: Vec<_> = (0..selected.len() as u16).map(|n| (n + 1000).to_ne_bytes()).collect();
        zarr.write("a", &selection, new.as_flattened()).unwrap();
        for (&at, &new) in selected.iter().zip(&new) {
            data[at] = new;
        }
        prop_assert_eq!(zarr.read("a", &Selection::All).unwrap(), data.as_flattened());
        let steps = Steps::full(shape.len());
        prop_assert_eq!(
            read_array(zarr.store(), "a", &steps, &zarr.array("a").unwrap()).unwrap(),
            data.as_flattened()
        );
    }
}
