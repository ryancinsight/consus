//! Datasets with the Blosc filter, 32001.

#![cfg(all(feature = "blosc", feature = "deflate"))]

use consus_core::Selection;
use consus_hdf5::file::Hdf5File;
use consus_io::MemCursor;

/// `h5py` 3.16 with `hdf5plugin` 7.1 wrote the file. Each dataset is
/// `(np.arange(600) % 7).astype("<i4")` in chunks of 256. The name has the inner
/// compressor and the shuffle, 1 for bytes and 2 for bits.
#[test]
fn datasets_of_hdf5plugin_are_read() {
    let file = include_bytes!("data/blosc.h5");
    let file = Hdf5File::open(MemCursor::from_bytes(file.to_vec())).unwrap();
    let expected: Vec<u8> = (0..600_i32).flat_map(|i| (i % 7).to_le_bytes()).collect();
    for compressor in ["blosclz", "lz4", "zlib", "zstd"] {
        for shuffle in [1, 2] {
            let path = format!("/{compressor}_{shuffle}");
            let address = file.open_path(&path).unwrap();
            let dataset = file.dataset_at(address).unwrap();
            let read = file.read_selection(&dataset, &Selection::All);
            assert_eq!(read.unwrap(), expected, "{path}");
        }
    }
}
