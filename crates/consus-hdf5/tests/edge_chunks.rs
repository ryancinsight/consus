//! Cross-implementation checks for chunk storage versus logical extents.
#![cfg(feature = "std")]

use consus_core::{ByteOrder, Compression, Datatype, Shape};
use consus_hdf5::file::{
    Hdf5File,
    writer::{DatasetCreationProps, FileCreationProps, Hdf5FileBuilder},
};
use consus_hdf5::property_list::DatasetLayout;
use consus_io::MemCursor;
use std::{num::NonZeroUsize, path::PathBuf};
use tracing::{info_span, subscriber::DefaultGuard};
use tracing_subscriber::fmt::format::FmtSpan;

const TREE: &[u8] = include_bytes!("data/edge_tree.h5");
const ARRAY: &[u8] = include_bytes!("data/edge_array.h5");

fn trace() -> DefaultGuard {
    tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(FmtSpan::FULL)
            .finish(),
    )
}

fn expectations() -> [(&'static str, Vec<u8>); 3] {
    [
        ("plane", (1..=25_i32).flat_map(i32::to_le_bytes).collect()),
        ("volume", (1..=105_i16).flat_map(i16::to_be_bytes).collect()),
        ("line", (1..=10).collect()),
    ]
}

fn read(bytes: &[u8], name: &str) -> consus_core::Result<Vec<u8>> {
    let file = Hdf5File::open(MemCursor::from_bytes(bytes.to_vec()))?;
    let addr = file
        .list_root_group()?
        .iter()
        .find(|r| r.0 == name)
        .expect("fixture dataset")
        .1;
    file.read_dataset_raw(&file.dataset_at(addr)?, None)
}

fn compare(bytes: &[u8], suffix: &str) {
    let _trace = trace();
    let cases = info_span!("arrange").in_scope(expectations);
    for (name, want) in cases {
        let got = info_span!("act", name).in_scope(|| read(bytes, &format!("{name}{suffix}")));
        info_span!("assert", name).in_scope(|| assert_eq!(got.expect("decode"), want));
    }
}

#[test]
fn libhdf5_tree_edges() {
    compare(TREE, "");
}
#[test]
fn libhdf5_array_edges() {
    compare(ARRAY, "");
}
#[cfg(feature = "deflate")]
#[test]
fn libhdf5_filtered_edges() {
    compare(TREE, "_deflate");
    compare(ARRAY, "_deflate");
}

fn write(version: u8, compression: Compression, fill: Vec<u8>) -> consus_core::Result<Vec<u8>> {
    let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
    let dt = Datatype::Integer {
        bits: NonZeroUsize::new(32).expect("width"),
        byte_order: ByteOrder::LittleEndian,
        signed: true,
    };
    let dcpl = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(vec![4, 4]),
        layout_version: Some(version),
        compression,
        fill_value: Some(fill),
        ..Default::default()
    };
    builder.add_dataset(
        "values",
        &dt,
        &Shape::fixed(&[5, 5]),
        &expectations()[0].1,
        &dcpl,
    )?;
    builder.finish()
}

fn check_write(version: u8, compression: Compression, name: &str) {
    let _trace = trace();
    let fill = info_span!("arrange").in_scope(|| (-37_i32).to_le_bytes().to_vec());
    let file = info_span!("act")
        .in_scope(|| write(version, compression, fill))
        .expect("encode");
    if let Some(folder) = std::env::var_os("CONSUS_EDGE_OUTPUT") {
        std::fs::write(PathBuf::from(folder).join(format!("{name}.h5")), &file)
            .expect("emit h5py input");
    }
    info_span!("assert").in_scope(|| {
        assert_eq!(
            read(&file, "values").expect("round trip"),
            expectations()[0].1
        );
        if version == 3 {
            // Each of four rank-2 keys occupies 32 bytes, followed by an 8-byte pointer.
            let start = file
                .windows(4)
                .position(|w| w == b"TREE")
                .expect("raw data index")
                + 24;
            let end = start + 4 * 40;
            for offset in [end + 8, end + 16] {
                let coordinate =
                    u64::from_le_bytes(file[offset..offset + 8].try_into().expect("key"));
                assert_eq!(coordinate % 4, 0, "unaligned right delimiter");
            }
        }
        if name != "deflate" {
            // Independent complete right-hand chunk, row major. Valid cells
            // are one full stride apart. All other cells have the user fill.
            let padded: Vec<_> = [
                5_i32, -37, -37, -37, 10, -37, -37, -37, 15, -37, -37, -37, 20, -37, -37, -37,
            ]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
            assert!(
                file.windows(padded.len()).any(|w| w == padded),
                "full right edge with fill"
            );
        }
    });
}

#[test]
fn tree_write() {
    check_write(3, Compression::None, "tree");
}
#[test]
fn array_write() {
    check_write(4, Compression::None, "array");
}
#[cfg(feature = "deflate")]
#[test]
fn filtered_write() {
    check_write(3, Compression::Deflate { level: 6 }, "deflate");
}

#[test]
fn fill_requires_one_complete_element() {
    let _trace = trace();
    let bad = info_span!("arrange").in_scope(|| vec![1, 2, 3]);
    let output = info_span!("act").in_scope(|| write(3, Compression::None, bad));
    info_span!("assert").in_scope(|| {
        assert!(
            matches!(
                &output,
                Err(consus_core::Error::ShapeError { message })
                    if message == "chunk fill must contain one complete element"
            ),
            "a 3-byte fill for a 4-byte element is a shape error, got {output:?}"
        );
    });
}

// These two inputs are the original 0.6.1 writer output from tree_write
// and array_write on 8aaa0c9, before the full-stride fix.
const LEGACY: &[u8] = include_bytes!("data/legacy_tree.h5");

#[test]
fn explicit_legacy_lengths_recover_the_clipped_rows() {
    let _trace = trace();
    let want = info_span!("arrange").in_scope(expectations);
    let got = info_span!("act").in_scope(|| read(LEGACY, "values"));
    info_span!("assert").in_scope(|| assert_eq!(got.expect("legacy read"), want[0].1));
}

#[test]
fn implicit_size_cannot_cross_the_next_record() {
    let _trace = trace();
    let bytes = info_span!("arrange").in_scope(|| include_bytes!("data/legacy_array.h5"));
    let got = info_span!("act").in_scope(|| read(bytes, "values"));
    info_span!("assert")
        .in_scope(|| assert!(matches!(got, Err(consus_core::Error::InvalidFormat { .. }))));
}

#[cfg(feature = "async")]
#[test]
fn asynchronous_partial_rows_match_the_independent_values() {
    use consus_hdf5::file::async_file::AsyncHdf5File;
    use moirai_async::{AsyncExecutor, AsyncMemReader};
    let _trace = trace();
    let runtime = AsyncExecutor::new().expect("executor");
    for (bytes, name) in [
        (TREE, "plane"),
        (LEGACY, "values"),
        (ARRAY, "plane"),
        (ARRAY, "volume"),
    ] {
        let (address, want) = info_span!("arrange", name).in_scope(|| {
            let file = Hdf5File::open(MemCursor::from_bytes(bytes.to_vec())).expect("open");
            let addr = file
                .list_root_group()
                .expect("list")
                .iter()
                .find(|v| v.0 == name)
                .expect("lookup")
                .1;
            (
                addr,
                expectations()[usize::from(name == "volume")].1.clone(),
            )
        });
        let got = info_span!("act", name).in_scope(|| {
            runtime.block_on(async move {
                let file = AsyncHdf5File::open(AsyncMemReader::from_bytes(bytes.to_vec())).await?;
                file.read_chunked_dataset_all_bytes(address).await
            })
        });
        info_span!("assert", name).in_scope(|| assert_eq!(got.expect("async read"), want));
    }
}

fn byte_array(
    shape: &[usize],
    chunk: &[usize],
    version: u8,
    width: u8,
) -> consus_core::Result<Vec<u8>> {
    let mut writer = Hdf5FileBuilder::new(FileCreationProps {
        offset_size: width,
        length_size: width,
        ..Default::default()
    });
    let dims = Shape::fixed(shape);
    let data: Vec<_> = (1..=u8::MAX).cycle().take(dims.num_elements()).collect();
    let layout = DatasetCreationProps {
        layout: DatasetLayout::Chunked,
        chunk_dims: Some(chunk.to_vec()),
        layout_version: Some(version),
        ..Default::default()
    };
    let kind = Datatype::Integer {
        bits: NonZeroUsize::new(8).expect("width"),
        byte_order: ByteOrder::LittleEndian,
        signed: false,
    };
    writer.add_dataset("values", &kind, &dims, &data, &layout)?;
    writer.finish()
}

#[test]
fn aligned_gaps_do_not_prove_full_storage() {
    let _trace = trace();
    // The 0.6.1 writer stored clipped chunks at 48,52,58,66, then FAHD at 80.
    // Even the smallest gap has room for four bytes but the right edge contains two.
    let bytes = info_span!("arrange").in_scope(|| include_bytes!("data/legacy_small.h5"));
    let got = info_span!("act").in_scope(|| read(bytes, "values"));
    info_span!("assert")
        .in_scope(|| assert!(matches!(got, Err(consus_core::Error::InvalidFormat { .. }))));
}

#[test]
fn indexed_edge_addresses_follow_the_file_width() {
    let _trace = trace();
    let expected = info_span!("arrange").in_scope(|| (1..=9).collect::<Vec<u8>>());
    for width in [8, 4, 2] {
        let got = info_span!("act", width)
            .in_scope(|| byte_array(&[3, 3], &[2, 2], 4, width).and_then(|f| read(&f, "values")));
        info_span!("assert", width).in_scope(|| assert_eq!(got.expect("decode"), expected));
    }
}

// One B-tree leaf has 64 entries. A fixed array of more than 1024 is paged,
// which was not supported when this test was written.
#[test]
fn index_capacity_matches_the_emitted_format() {
    let _trace = trace();
    for (version, n) in [(3, 64), (4, 1024), (4, 1025)] {
        let expected = info_span!("arrange", version, n)
            .in_scope(|| (1..=u8::MAX).cycle().take(n).collect::<Vec<_>>());
        let full = info_span!("act", version, n).in_scope(|| byte_array(&[n], &[1], version, 8));
        info_span!("assert", version, n).in_scope(|| {
            assert_eq!(
                read(&full.expect("full index"), "values").expect("values"),
                expected
            );
        });
    }
    let oversize = info_span!("act").in_scope(|| byte_array(&[65], &[1], 3, 8));
    info_span!("assert").in_scope(|| {
        assert!(matches!(
            oversize,
            Err(consus_core::Error::UnsupportedFeature { .. })
        ));
    });
}

#[test]
fn writer_only_budgets_individual_chunks() {
    let _trace = trace();
    let shape = info_span!("arrange").in_scope(|| [256, 256, 257]);
    let file = info_span!("act").in_scope(|| byte_array(&shape, &[128; 3], 3, 8));
    info_span!("assert")
        .in_scope(|| assert!(file.expect("twelve chunks").len() >= 12 * 128_usize.pow(3)));
}

// Every positive extent and every contained chunk edge through four on
// each axis. At most 4³ entries fit the one-leaf writer. The dimension pairs
// cover aligned grids, short rows, truncated planes, and singleton axes.
#[test]
fn exact_small_grids() {
    let _trace = trace();
    let pairs: Vec<_> = info_span!("arrange")
        .in_scope(|| (1..=4).flat_map(|n| (1..=n).map(move |k| (n, k))).collect());
    for &(z, d) in &pairs {
        for &(y, h) in &pairs {
            for &(x, w) in &pairs {
                let expected: Vec<_> = (1..=u8::MAX).take(z * y * x).collect();
                for version in [3, 4] {
                    let raw = info_span!("act", z, y, x, d, h, w, version).in_scope(|| {
                        byte_array(&[z, y, x], &[d, h, w], version, 8)
                            .and_then(|bytes| read(&bytes, "values"))
                    });
                    info_span!("assert", z, y, x, d, h, w, version)
                        .in_scope(|| assert_eq!(raw.expect("small grid"), expected));
                }
            }
        }
    }
}

#[test]
fn padded_chunks_must_leave_room_for_final_headers() {
    let _trace = trace();
    // Two chunks and the index fit in two-byte offsets, the final headers do not.
    let shape = info_span!("arrange").in_scope(|| [32_737]);
    let file = info_span!("act").in_scope(|| byte_array(&shape, &[32_736], 4, 2));
    info_span!("assert").in_scope(|| assert!(matches!(file, Err(consus_core::Error::Overflow))));
}
