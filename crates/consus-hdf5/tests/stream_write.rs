//! Positioned writes must work without reads or retaining the file.
#![cfg(feature = "alloc")]

use consus_core::{Compression, Error, Result};
use consus_hdf5::file::writer::{
    ArraySpec, AttributeSpec, DatasetCreationProps, FileCreationProps, Hdf5FileBuilder,
};
use consus_io::WriteAt;

#[derive(Default)]
struct Probe {
    large: usize,
    headers: usize,
    flushes: usize,
    fail_data: bool,
    fail_flush: bool,
    fail_header: bool,
}

impl WriteAt for Probe {
    fn write_at(&mut self, pos: u64, data: &[u8]) -> Result<()> {
        assert!(data.len() <= 1 << 20);
        if pos == 0 {
            self.headers += 1;
            if self.fail_header {
                return Err(Error::ReadOnly);
            }
        } else if data.len() == 1 << 20 {
            assert_eq!(pos, 48 + (self.large << 20) as u64);
            self.large += 1;
            if self.fail_data {
                return Err(Error::ReadOnly);
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.flushes += 1;
        if self.fail_flush {
            return Err(Error::ReadOnly);
        }
        Ok(())
    }
}

#[test]
fn bounded_blocks_and_one_final_superblock() -> Result<()> {
    let mut b = Hdf5FileBuilder::with_sink(FileCreationProps::default(), Probe::default());
    let block = vec![1.0_f32; 1 << 19];
    b.add_contiguous_array("volume", &[4, 1 << 18], &[], |out| {
        out.write_slice(&block)?;
        out.write_slice(&block)
    })?;
    let sink = b.finish_into_sink()?;
    assert_eq!((sink.large, sink.headers, sink.flushes), (4, 1, 1));
    Ok(())
}

#[test]
fn bytes_match_buffered_arrays_including_scalar_empty_and_tail() -> Result<()> {
    for (dims, count) in [(vec![], 1), (vec![2, 0], 0), (vec![3, 87383], 262149)] {
        let values: Vec<_> = (0..count).map(|i| f32::from_bits(0x7fc00000 + i)).collect();
        let attrs = [AttributeSpec::number("version", 2_u32)];
        let mut a = Hdf5FileBuilder::new(FileCreationProps::default());
        let mut b = Hdf5FileBuilder::new(FileCreationProps::default());
        let mut ga = a.begin_group("outer");
        let mut gb = b.begin_group("outer");
        let mut x = ga.begin_sub_group("nested");
        let mut y = gb.begin_sub_group("nested");
        x.add_array(&ArraySpec {
            attributes: &attrs,
            ..ArraySpec::new("x", &dims, &values)
        })?;
        y.add_contiguous_array("x", &dims, &attrs, |out| {
            out.write_iter(values.iter().copied())
        })?;
        x.finish_with_attributes(&[])?;
        y.finish_with_attributes(&[])?;
        ga.finish_with_attributes(&[])?;
        gb.finish_with_attributes(&[])?;
        assert_eq!(a.finish()?, b.finish()?);
    }
    Ok(())
}

#[test]
fn bad_lengths_overflow_and_filter_preflight() -> Result<()> {
    let mut b = Hdf5FileBuilder::new(FileCreationProps::default());
    for values in [vec![1_u8], vec![1, 2, 3]] {
        let r = b.add_contiguous_array("bad", &[2], &[], |out| out.write_slice(&values));
        assert!(matches!(r, Err(Error::ShapeError { .. })));
    }
    let bad = ArraySpec {
        dcpl: DatasetCreationProps {
            compression: Compression::Deflate { level: 4 },
            ..Default::default()
        },
        ..ArraySpec::new("filtered", &[2], &[1_u8, 2])
    };
    assert!(b.add_array(&bad).is_err());
    let mut file = Hdf5FileBuilder::new(FileCreationProps {
        length_size: 2,
        ..Default::default()
    });
    let r =
        file.add_contiguous_array::<f32>("big", &[256, 256], &[], |_| panic!("length overflow"));
    assert!(matches!(r, Err(Error::Overflow)));
    let r = b.add_contiguous_array::<u64>("big", &[usize::MAX / 2, 8], &[], |_| {
        panic!("size overflow")
    });
    assert!(matches!(r, Err(Error::Overflow)));
    b.add_contiguous_array("ok", &[2], &[], |out| out.write_slice(&[7_u8, 8]))?;
    let mut good = Hdf5FileBuilder::new(FileCreationProps::default());
    good.add_array(&ArraySpec::new("ok", &[2], &[7_u8, 8]))?;
    assert_eq!(b.finish()?, good.finish()?);
    Ok(())
}

#[test]
fn producer_write_superblock_and_flush_errors_propagate() {
    let mut b = Hdf5FileBuilder::with_sink(
        FileCreationProps::default(),
        Probe {
            fail_data: true,
            ..Probe::default()
        },
    );
    let r = b.add_contiguous_array("x", &[1 << 20], &[], |out| {
        out.write_slice(&vec![0_u8; 1 << 20])
    });
    assert!(matches!(r, Err(Error::ReadOnly)));
    let mut b = Hdf5FileBuilder::new(FileCreationProps::default());
    let r = b.add_contiguous_array::<u8>("x", &[1], &[], |_| Err(Error::ReadOnly));
    assert!(matches!(r, Err(Error::ReadOnly)));
    for fail_flush in [true, false] {
        let b = Hdf5FileBuilder::with_sink(
            FileCreationProps::default(),
            Probe {
                fail_header: !fail_flush,
                fail_flush,
                ..Probe::default()
            },
        );
        assert!(matches!(b.finish_into_sink(), Err(Error::ReadOnly)));
    }
}

#[test]
fn buffered_datasets_match_on_borrowed_positioned_output() -> Result<()> {
    use consus_core::{NumericElement, Shape};
    use consus_hdf5::file::writer::ChildDatasetSpec;
    use consus_io::MemCursor;

    struct Borrowed<'a>(&'a mut MemCursor);
    impl WriteAt for Borrowed<'_> {
        fn write_at(&mut self, pos: u64, data: &[u8]) -> Result<()> {
            self.0.write_at(pos, data)
        }

        fn flush(&mut self) -> Result<()> {
            self.0.flush()
        }
    }

    fn populate<W: WriteAt>(b: &mut Hdf5FileBuilder<W>) -> Result<()> {
        let values = [1_u8, 2, 3];
        let spec = ArraySpec::new("odd", &[3], &values);
        b.add_array(&spec)?;
        let mut group = b.begin_group("incremental");
        group.add_array(&spec)?;
        group.finish_with_attributes(&[])?;
        b.add_group_with_attributes(
            "tree",
            &[],
            &[ChildDatasetSpec {
                name: "odd",
                datatype: &u8::DATATYPE,
                shape: &Shape::fixed(&[3]),
                raw_data: &values,
                dcpl: DatasetCreationProps::default(),
                attributes: &[],
            }],
        )?;
        b.add_contiguous_array("tail", &[3], &[], |out| out.write_slice(&values))?;
        Ok(())
    }

    let mut memory = Hdf5FileBuilder::new(FileCreationProps::default());
    let mut image = MemCursor::new();
    let mut positioned =
        Hdf5FileBuilder::with_sink(FileCreationProps::default(), Borrowed(&mut image));
    populate(&mut memory)?;
    populate(&mut positioned)?;
    positioned.finish_into_sink()?;
    assert_eq!(memory.finish()?, image.into_bytes());
    Ok(())
}
