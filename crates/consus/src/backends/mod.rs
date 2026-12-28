//! Backends of [`File`](crate::File) for the formats of this crate.
//!
//! [`default_backend_registry`](crate::default_backend_registry) has those whose feature
//! is on. An application can put them in a registry with its own.

#[cfg(feature = "fits")]
mod fits;
#[cfg(feature = "hdf5")]
mod hdf5;
#[cfg(feature = "zarr")]
mod zarr;

#[cfg(feature = "fits")]
pub use fits::FitsBackend;
#[cfg(feature = "hdf5")]
pub use hdf5::Hdf5Backend;
#[cfg(feature = "zarr")]
pub use zarr::ZarrBackend;

#[cfg(any(feature = "hdf5", feature = "fits"))]
use crate::highlevel::FileOptions;
#[cfg(any(feature = "hdf5", feature = "fits"))]
use consus_core::Result;
#[cfg(any(feature = "hdf5", feature = "fits"))]
use std::fs::{File, OpenOptions};
#[cfg(any(feature = "hdf5", feature = "zarr"))]
use {alloc::vec::Vec, consus_core::Shape};

#[cfg(any(feature = "hdf5", feature = "fits"))]
/// Create a file for reading and writing, as `options` say.
///
/// Without truncation, an existing file is an error, since no backend would continue it.
fn create_file(path: &str, options: &FileOptions) -> Result<File> {
    let mut open = OpenOptions::new();
    open.read(true).write(true);
    if options.is_truncate() {
        open.create(true).truncate(true);
    } else {
        open.create_new(true);
    }
    Ok(open.open(path)?)
}

/// Whether the name of a file has one of these extensions, in any case.
fn has_extension(path: &str, extensions: &[&str]) -> bool {
    std::path::Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|found| {
            extensions
                .iter()
                .any(|extension| found.eq_ignore_ascii_case(extension))
        })
}

/// How large the chunks of a dataset are if a caller gives no shape.
#[cfg(any(feature = "hdf5", feature = "zarr"))]
#[derive(Clone, Copy)]
struct ChunkGuess {
    /// The size for a dataset of 1 MiB, which grows with it.
    base: f64,
    least: f64,
    most: f64,
    /// What a dimension without elements is taken for.
    empty: usize,
}

#[cfg(any(feature = "hdf5", feature = "zarr"))]
impl ChunkGuess {
    /// That of h5py (`guess_chunk` in `h5py/_hl/filters.py`): 8 KiB to 1 MiB.
    #[cfg(any(feature = "hdf5", test))]
    const HDF5: Self = Self {
        base: 16.0 * 1024.0,
        least: 8.0 * 1024.0,
        most: 1024.0 * 1024.0,
        empty: 1024,
    };

    /// That of `zarr-python` (`_guess_regular_chunks` in `zarr/core/chunk_grids.py`): 128 KiB
    /// to 64 MiB, since each chunk is a file.
    #[cfg(any(feature = "zarr", test))]
    const ZARR: Self = Self {
        base: 256.0 * 1024.0,
        least: 128.0 * 1024.0,
        most: 64.0 * 1024.0 * 1024.0,
        empty: 1,
    };

    /// The extents are halved in turn until a chunk is near the size.
    fn shape(self, shape: &Shape, element_size: usize) -> Vec<usize> {
        let dims = shape.current_dims();
        let taken = |&extent: &usize| if extent == 0 { self.empty } else { extent };
        let mut dims: Vec<usize> = dims.iter().map(taken).collect();
        let bytes = |dims: &[usize]| {
            dims.iter()
                .fold(element_size as f64, |bytes, &extent| bytes * extent as f64)
        };
        let mebibytes = bytes(&dims) / (1024.0 * 1024.0);
        let target = (self.base * mebibytes.log10().exp2()).clamp(self.least, self.most);
        let rank = dims.len();
        for axis in (0..rank).cycle() {
            let size = bytes(&dims);
            let near = size < target || (size - target).abs() / target < 0.5;
            if (near && size < self.most) || dims.iter().all(|&extent| extent == 1) {
                break;
            }
            dims[axis] = dims[axis].div_ceil(2);
        }
        dims
    }
}

#[cfg(all(test, any(feature = "hdf5", feature = "zarr")))]
mod tests {
    use super::*;
    use consus_core::Extent;

    /// The values are those of h5py 3.16 and `zarr-python` 3.5.
    #[test]
    fn chunks_are_those_of_the_python_libraries() {
        for (shape, element_size, hdf5, zarr) in [
            (&[100][..], 8, &[100][..], &[100][..]),
            (&[1_000_000], 8, &[3907], &[62500]),
            (&[1000, 1000], 8, &[63, 63], &[250, 250]),
            (&[100, 200, 300], 8, &[7, 25, 38], &[25, 50, 75]),
            (&[], 8, &[], &[]),
            (&[1, 1, 1], 16, &[1, 1, 1], &[1, 1, 1]),
        ] {
            let shape = Shape::fixed(shape);
            assert_eq!(
                ChunkGuess::HDF5.shape(&shape, element_size),
                hdf5,
                "{shape:?}"
            );
            assert_eq!(
                ChunkGuess::ZARR.shape(&shape, element_size),
                zarr,
                "{shape:?}"
            );
        }
        let growing = Shape::new(&[Extent::Unlimited { current: 0 }, Extent::Fixed(3)]);
        assert_eq!(ChunkGuess::HDF5.shape(&growing, 8), [512, 2]);
        assert_eq!(ChunkGuess::ZARR.shape(&growing, 8), [1, 3]);
    }
}
