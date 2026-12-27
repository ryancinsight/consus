//! Criterion benchmark of the copy between chunks and a selection, through the
//! public reads and writes on an `InMemoryStore`.
//!
//! The two one-dimensional cases differ only in their number of chunks, so the
//! throughput of both is about the same. It fell by a factor of eight between them
//! while each chunk went through the whole selection.

use consus_zarr::chunk::{
    Selection, SelectionStep, read_array, write_array, write_array_selection,
};
use consus_zarr::metadata::{ArrayMetadata, ChunkKeyEncoding, FillValue, ZarrVersion};
use consus_zarr::store::InMemoryStore;
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

struct Case {
    name: &'static str,
    shape: &'static [usize],
    chunks: &'static [usize],
    order: char,
    /// The distance between the selected indices, in every dimension.
    stride: u64,
}

const CASES: &[Case] = &[
    Case {
        name: "1d_100_chunks",
        shape: &[100_000],
        chunks: &[1_000],
        order: 'C',
        stride: 1,
    },
    Case {
        name: "1d_800_chunks",
        shape: &[800_000],
        chunks: &[1_000],
        order: 'C',
        stride: 1,
    },
    Case {
        name: "2d_whole",
        shape: &[1024, 1024],
        chunks: &[128, 128],
        order: 'C',
        stride: 1,
    },
    Case {
        name: "2d_whole_fortran",
        shape: &[1024, 1024],
        chunks: &[128, 128],
        order: 'F',
        stride: 1,
    },
    Case {
        name: "2d_every_second",
        shape: &[1024, 1024],
        chunks: &[128, 128],
        order: 'C',
        stride: 2,
    },
    Case {
        name: "3d_every_second",
        shape: &[128, 128, 128],
        chunks: &[32, 32, 32],
        order: 'C',
        stride: 2,
    },
];

impl Case {
    fn meta(&self) -> ArrayMetadata {
        ArrayMetadata {
            version: ZarrVersion::V2,
            shape: self.shape.to_vec(),
            chunks: self.chunks.to_vec(),
            dtype: "<f8".to_string(),
            fill_value: FillValue::Float("NaN".to_string()),
            order: self.order,
            codecs: vec![],
            chunk_key_encoding: ChunkKeyEncoding::default(),
            dimension_names: None,
        }
    }

    fn selection(&self) -> Selection {
        let step = |&extent: &usize| SelectionStep {
            start: 0,
            count: (extent as u64).div_ceil(self.stride),
            stride: self.stride,
        };
        Selection::from_steps(self.shape.iter().map(step).collect())
    }
}

fn selection_copy_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("zarr_selection_copy");
    for case in CASES {
        let meta = case.meta();
        let elements: usize = case.shape.iter().product();
        let data: Vec<u8> = (0..elements)
            .flat_map(|i| (i as f64 * 0.5).to_le_bytes())
            .collect();
        let mut store = InMemoryStore::new();
        write_array(&mut store, "bench", &meta, &data).expect("write the array");
        let selection = case.selection();
        let selected = read_array(&store, "bench", &selection, &meta).expect("read");

        group.throughput(Throughput::Bytes(selected.len() as u64));
        group.bench_function(BenchmarkId::new("read", case.name), |b| {
            b.iter(|| black_box(read_array(&store, "bench", &selection, &meta)));
        });
        group.bench_function(BenchmarkId::new("write", case.name), |b| {
            b.iter(|| write_array_selection(&mut store, "bench", &selection, &meta, &selected));
        });
    }
    group.finish();
}

criterion_group!(benches, selection_copy_benchmarks);
criterion_main!(benches);
