//! Async HDF5 reader integration tests using Moirai's native async surface.

#![cfg(feature = "async")]

use core::future::Future;
use core::num::NonZeroUsize;

use consus_core::{ByteOrder, Datatype, Error, LinkType, NodeType, ParseBudget, Shape};
use consus_hdf5::dataset::StorageLayout;
use consus_hdf5::file::Hdf5File;
use consus_hdf5::file::async_file::AsyncHdf5File;
use consus_hdf5::file::async_reader::async_read_object_header;
use consus_hdf5::file::reader::read_object_header;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps, Hdf5FileBuilder};
use consus_hdf5::superblock::superblock_offsets;
use consus_io::MemCursor;
use moirai_async::{AsyncExecutor, AsyncMemReader};

fn run_async<F, T>(future: F) -> T
where
    F: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    AsyncExecutor::new()
        .expect("Moirai executor must initialize")
        .block_on(future)
}

fn build_scalar_hdf5() -> Vec<u8> {
    let dt = Datatype::Integer {
        bits: NonZeroUsize::new(32).unwrap(),
        byte_order: ByteOrder::LittleEndian,
        signed: true,
    };
    let shape = Shape::scalar();
    let raw = 42i32.to_le_bytes();
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    builder
        .add_dataset(
            "scalar_value",
            &dt,
            &shape,
            &raw,
            &DatasetCreationProps::default(),
        )
        .expect("add dataset");
    builder.finish().expect("finish")
}

fn dataset_addr_sync(bytes: &[u8], name: &str) -> u64 {
    let cursor = MemCursor::from_bytes(bytes.to_vec());
    let file = Hdf5File::open(cursor).expect("sync open");
    let children = file.list_root_group().expect("list root");
    children
        .iter()
        .find(|(child_name, _, _)| child_name == name)
        .map(|(_, address, _)| *address)
        .unwrap_or_else(|| panic!("dataset {name} not found"))
}

#[test]
fn async_open_reads_correct_superblock_version() {
    run_async(async {
        let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(build_scalar_hdf5()))
            .await
            .expect("must open");
        assert_eq!(file.superblock().version, 2);
        assert_eq!(file.superblock().offset_size, 8);
        assert_eq!(file.superblock().length_size, 8);
        assert!(file.superblock().eof_address > 0);
    });
}

#[test]
fn async_root_node_type_is_group() {
    run_async(async {
        let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(build_scalar_hdf5()))
            .await
            .expect("must open");
        assert_eq!(
            file.root_node_type().await.expect("root_node_type"),
            NodeType::Group
        );
        let root = file.superblock().root_group_address;
        assert_eq!(
            file.node_type_at(root).await.expect("node_type_at"),
            NodeType::Group
        );
    });
}

#[test]
fn async_read_bytes_returns_hdf5_magic() {
    run_async(async {
        let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(build_scalar_hdf5()))
            .await
            .expect("must open");
        assert_eq!(
            file.read_bytes(0, 8).await.expect("read_bytes"),
            b"\x89HDF\r\n\x1a\n"
        );
    });
}

#[test]
fn async_read_bytes_rejects_region_beyond_budget() {
    run_async(async {
        let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(build_scalar_hdf5()))
            .await
            .expect("must open");
        let result = file
            .read_bytes(0, ParseBudget::DEFAULT.max_alloc_bytes + 1)
            .await;
        assert!(matches!(
            result,
            Err(Error::ResourceLimit {
                what: "async HDF5 read region",
                ..
            })
        ));
    });
}

#[test]
fn async_dataset_at_matches_sync_path() {
    run_async(async {
        let bytes = build_scalar_hdf5();
        let address = dataset_addr_sync(&bytes, "scalar_value");
        let sync_file = Hdf5File::open(MemCursor::from_bytes(bytes.clone())).expect("sync open");
        let sync_dataset = sync_file.dataset_at(address).expect("sync dataset_at");
        let async_file = AsyncHdf5File::open(AsyncMemReader::from_bytes(bytes))
            .await
            .expect("async open");
        let async_dataset = async_file
            .dataset_at(address)
            .await
            .expect("async dataset_at");
        assert_eq!(
            async_dataset.object_header_address,
            sync_dataset.object_header_address
        );
        assert_eq!(async_dataset.layout, sync_dataset.layout);
        assert_eq!(
            async_dataset.shape.is_scalar(),
            sync_dataset.shape.is_scalar()
        );
        assert_eq!(
            async_dataset.shape.num_elements(),
            sync_dataset.shape.num_elements()
        );
        assert_eq!(async_dataset.layout, StorageLayout::Contiguous);
    });
}

#[test]
fn async_open_rejects_non_hdf5_and_empty_sources() {
    run_async(async {
        assert!(
            AsyncHdf5File::open(AsyncMemReader::from_bytes(vec![0; 4096]))
                .await
                .is_err()
        );
        assert!(AsyncHdf5File::open(AsyncMemReader::new()).await.is_err());
    });
}

/// The fixtures of tests/user_block.rs, and the same files after a user block
/// of each size up to 64 KiB, read alike through both readers.
#[test]
fn async_reads_past_a_user_block() {
    let fixtures: [(&[u8], usize); 2] = [
        (include_bytes!("data/user_block_v0.h5"), 512),
        (include_bytes!("data/user_block_v3.h5"), 4096),
    ];
    for (file, block) in fixtures {
        for offset in superblock_offsets().take_while(|&offset| offset <= 1 << 16) {
            let mut bytes = vec![0xA5; usize::try_from(offset).expect("small offset")];
            bytes.extend_from_slice(&file[block..]);
            let address = dataset_addr_sync(&bytes, "chunked");
            run_async(async move {
                let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(bytes))
                    .await
                    .expect("open past the user block");
                assert_eq!(file.superblock().offset, offset);
                assert_eq!(
                    file.read_bytes(0, 8).await.expect("signature"),
                    b"\x89HDF\r\n\x1a\n"
                );
                let raw = file
                    .read_chunked_dataset_all_bytes(address)
                    .await
                    .expect("chunks");
                assert_eq!(raw, [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0]);
            });
        }
    }
}

/// The budget is the one of the synchronous reader. A shared message heap is one of
/// the structures that it limits.
#[test]
fn async_open_with_a_budget() {
    let bytes = include_bytes!("data/shared_messages.h5").to_vec();
    run_async(async move {
        let sync = Hdf5File::open(MemCursor::from_bytes(bytes.clone())).expect("open");
        let plain = sync.open_path("plain_0").expect("path");
        for (limit, fits) in [(16, false), (1 << 16, true)] {
            let budget = ParseBudget {
                max_alloc_bytes: limit,
                ..ParseBudget::DEFAULT
            };
            let source = AsyncMemReader::from_bytes(bytes.clone());
            let file = AsyncHdf5File::open_with_budget(source, budget)
                .await
                .expect("open");
            assert_eq!(file.context().budget, budget);
            let dataset = file.dataset_at(plain).await;
            match dataset {
                Ok(dataset) if fits => assert_eq!(dataset.shape, Shape::fixed(&[5])),
                Err(Error::ResourceLimit { .. }) if !fits => {}
                other => panic!("{limit}: {other:?}"),
            }
        }
    });
}

/// Every object of the fixtures of tests/metadata.rs, which has the expected
/// values, reads alike through both readers: committed datatypes, shared message
/// heaps, null dataspaces, array members, and other offset and length sizes.
#[test]
fn async_metadata_matches_the_sync_reader() {
    let fixtures: [(&str, &[u8]); 17] = [
        ("earliest", include_bytes!("data/metadata_earliest.h5")),
        ("v110", include_bytes!("data/metadata_v110.h5")),
        ("latest", include_bytes!("data/metadata_latest.h5")),
        ("dense", include_bytes!("data/dense_attributes.h5")),
        ("shared", include_bytes!("data/shared_messages.h5")),
        ("legacy", include_bytes!("data/legacy_messages.h5")),
        ("22 v0", include_bytes!("data/sizes_22_v0.h5")),
        ("44 v0", include_bytes!("data/sizes_44_v0.h5")),
        ("48 v0", include_bytes!("data/sizes_48_v0.h5")),
        ("82 v0", include_bytes!("data/sizes_82_v0.h5")),
        ("44 v1", include_bytes!("data/sizes_44_v1.h5")),
        ("84 v1", include_bytes!("data/sizes_84_v1.h5")),
        ("22 v2", include_bytes!("data/sizes_22_v2.h5")),
        ("44 v2", include_bytes!("data/sizes_44_v2.h5")),
        ("28 v2", include_bytes!("data/sizes_28_v2.h5")),
        ("84 v2", include_bytes!("data/sizes_84_v2.h5")),
        ("44 v3", include_bytes!("data/sizes_44_v3.h5")),
    ];
    for (fixture, bytes) in fixtures {
        run_async(async move {
            let sync = Hdf5File::open(MemCursor::from_bytes(bytes.to_vec())).expect("open");
            let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(bytes.to_vec()))
                .await
                .expect("async open");
            let mut pending = vec![sync.superblock().root_group_address];
            let mut datasets = 0;
            while let Some(address) = pending.pop() {
                let kind = sync.node_type_at(address).expect("type");
                assert_eq!(file.node_type_at(address).await.expect("async type"), kind);

                let expected = read_object_header(sync.addressed_source(), address, sync.context())
                    .expect("header");
                let header =
                    async_read_object_header(file.addressed_source(), address, file.context())
                        .await
                        .unwrap_or_else(|error| panic!("{fixture} {address:#x}: {error:?}"));
                // The two readers follow continuation blocks alike.
                assert_eq!(
                    format!("{header:?}"),
                    format!("{expected:?}"),
                    "{fixture} {address:#x}"
                );
                assert!(header.messages.iter().all(|message| !message.is_shared()));

                match kind {
                    NodeType::Group => pending.extend(
                        sync.list_group_at(address)
                            .expect("links")
                            .into_iter()
                            .filter(|(_, _, link)| *link == LinkType::Hard)
                            .map(|(_, child, _)| child),
                    ),
                    NodeType::NamedDatatype => {}
                    NodeType::Dataset => {
                        datasets += 1;
                        let expected = sync.dataset_at(address).expect("dataset");
                        let dataset = file.dataset_at(address).await.expect("async dataset");
                        assert_eq!(dataset.datatype, expected.datatype, "{fixture}");
                        assert_eq!(dataset.shape, expected.shape, "{fixture}");
                        assert_eq!(dataset.data_address, expected.data_address, "{fixture}");
                        if expected.layout == StorageLayout::Chunked {
                            let values = sync.read_chunked_dataset_all_bytes(address);
                            let found = file.read_chunked_dataset_all_bytes(address).await;
                            assert_eq!(
                                found.map_err(|e| format!("{e:?}")),
                                values.map_err(|e| format!("{e:?}")),
                                "{fixture}"
                            );
                        }
                    }
                }
            }
            // The one dataset-free file has the attributes of one group.
            assert_eq!(datasets == 0, fixture == "dense", "{fixture}");
        });
    }
}

/// A shared message that leads nowhere, or whose table is damaged, is the same
/// kind of error in both readers.
#[test]
fn async_shared_message_errors_match_the_sync_reader() {
    let intact: &[u8] = include_bytes!("data/shared_messages.h5");
    let address = dataset_addr_sync(intact, "plain_1");
    let positions = [b"SMTB", b"FRHP"].map(|signature| {
        intact
            .windows(4)
            .position(|window| window == signature)
            .expect("block")
    });
    for position in positions {
        let mut bytes = intact.to_vec();
        bytes[position] ^= 0xFF;
        run_async(async move {
            let sync = Hdf5File::open(MemCursor::from_bytes(bytes.clone())).expect("open");
            let expected = sync.dataset_at(address).expect_err("damaged");
            let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(bytes))
                .await
                .expect("async open");
            let error = file.dataset_at(address).await.expect_err("damaged");
            assert_eq!(format!("{error:?}"), format!("{expected:?}"));
        });
    }
}
