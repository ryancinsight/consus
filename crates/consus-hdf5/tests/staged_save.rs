#![cfg(all(feature = "std", any(unix, windows)))]

use consus_hdf5::file::{Hdf5File, writer::Hdf5FileBuilder};
use consus_hdf5::property_list::FileCreationProps;
use consus_io::staged::{Mode, Published, StagedWrite};
use std::fs;

#[test]
fn save_only_after_the_final_superblock() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("array.h5");
    for (mode, value) in [(Mode::Create, 1u32), (Mode::Replace, 2)] {
        let stage = StagedWrite::new(&path, mode)?;
        let mut builder = Hdf5FileBuilder::with_sink(FileCreationProps::default(), stage);
        builder.add_contiguous_array("a", &[4], &[], |out| out.write_slice(&[value; 4]))?;
        let stage = builder.finish_into_sink()?;
        assert_eq!(path.exists(), mode == Mode::Replace);
        let outcome = stage.commit()?;
        assert!(matches!(outcome, Published::Synced | Published::FileOnly));
        let file = Hdf5File::open(fs::File::open(&path)?)?;
        assert_eq!(
            file.read_array_at::<u32>(file.open_path("a")?)?
                .into_values(),
            [value; 4]
        );
    }
    let before = fs::read(&path)?;
    let stage = StagedWrite::new(&path, Mode::Replace)?;
    let mut builder = Hdf5FileBuilder::with_sink(FileCreationProps::default(), stage);
    assert!(
        builder
            .add_contiguous_array("a", &[4], &[], |out| out.write_slice(&[9u32; 3]))
            .is_err()
    );
    drop(builder);
    assert_eq!(fs::read(&path)?, before);
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}
