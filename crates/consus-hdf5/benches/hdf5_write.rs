//! Time a complete in-memory write, including the dataset and root headers.
use consus_core::{NumericElement, Shape};
use consus_hdf5::Hdf5FileBuilder;
use consus_hdf5::file::writer::{DatasetCreationProps, FileCreationProps};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

fn contiguous(c: &mut Criterion) {
    let mut group = c.benchmark_group("hdf5_contiguous_write");
    for bytes in [800, 1 << 20, 8 << 20] {
        let data = vec![0u8; bytes];
        let shape = Shape::fixed(&[bytes / 8]);
        let props = DatasetCreationProps::default();
        group.throughput(Throughput::Bytes(bytes as u64));
        group.bench_function(BenchmarkId::from_parameter(bytes), |b| {
            b.iter(|| {
                let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
                builder
                    .add_dataset("values", &f64::DATATYPE, &shape, black_box(&data), &props)
                    .unwrap();
                black_box(builder.finish().unwrap())
            });
        });
    }
    group.finish();
}

criterion_group!(benches, contiguous);
criterion_main!(benches);
