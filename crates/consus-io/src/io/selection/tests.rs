use super::*;
use crate::MemCursor;
use alloc::vec;
use consus_core::{Hyperslab, HyperslabDim, PointSelection};
use core::cell::Cell;

/// Counts the reads.
struct Counted(MemCursor, Cell<usize>);

impl ReadAt for Counted {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> Result<()> {
        self.1.set(self.1.get() + 1);
        self.0.read_at(pos, buf)
    }
}

const BEFORE: usize = 5;

/// An array of two-byte elements with their numbers, after other bytes.
fn stored(dims: &[usize]) -> Counted {
    let elements: usize = dims.iter().product();
    let mut bytes = vec![0xAA; BEFORE];
    bytes.extend((0..elements).flat_map(|n| (n as u16).to_le_bytes()));
    Counted(MemCursor::from_bytes(bytes), Cell::new(0))
}

fn array(shape: &Shape) -> StoredArray<'_> {
    StoredArray {
        position: BEFORE as u64,
        element_size: 2,
        shape,
    }
}

fn slab(dims: &[(usize, usize, usize, usize)]) -> Selection {
    let dims: Vec<_> = dims
        .iter()
        .map(|&(start, stride, count, block)| HyperslabDim {
            start,
            stride,
            count,
            block,
        })
        .collect();
    Selection::Hyperslab(Hyperslab::new(&dims))
}

fn read(source: &Counted, dims: &[usize], selection: &Selection) -> (Vec<usize>, usize) {
    let shape = Shape::fixed(dims);
    let mut buf = vec![0xFF; 2 * selection.num_elements(&shape) + 1];
    source.1.set(0);
    let bytes = array(&shape).read(source, selection, &mut buf).unwrap();
    assert_eq!(bytes, buf.len() - 1);
    assert_eq!(buf.pop(), Some(0xFF));
    let elements = buf
        .chunks(2)
        .map(|pair| usize::from(u16::from_le_bytes([pair[0], pair[1]])))
        .collect();
    (elements, source.1.get())
}

#[test]
fn a_selection_has_its_elements() {
    let source = stored(&[4, 6]);
    for selection in [
        Selection::All,
        Selection::None,
        slab(&[(1, 2, 2, 1), (0, 3, 2, 2)]),
        slab(&[(0, 1, 4, 1), (5, 1, 1, 1)]),
        slab(&[(2, 1, 0, 1), (0, 1, 6, 1)]),
        Selection::Points(PointSelection {
            rank: 2,
            coords: [3, 5, 0, 0, 0, 1, 3, 5].as_slice().into(),
        }),
    ] {
        let mut expected = Vec::new();
        selection
            .try_for_each_run(&Shape::fixed(&[4, 6]), |first, length| {
                expected.extend(first..first + length);
                Ok(())
            })
            .unwrap();
        let (elements, reads) = read(&source, &[4, 6], &selection);
        assert_eq!(elements, expected, "{selection:?}");
        assert!(reads <= 3, "{selection:?}: {reads}");
    }
}

/// A read for each run that is far from the others, and one for those of a window.
#[test]
fn near_runs_are_read_together() {
    let dims = [1000, 16];
    let source = stored(&dims);
    // 2 of 32 bytes.
    let (column, reads) = read(&source, &dims, &slab(&[(0, 1, 1000, 1), (3, 1, 1, 1)]));
    assert!(column.iter().enumerate().all(|(row, &n)| n == 16 * row + 3));
    assert_eq!(reads, 1);
    // 2 of 320 bytes.
    let (tenth, reads) = read(&source, &dims, &slab(&[(0, 10, 100, 1), (3, 1, 1, 1)]));
    assert!(tenth.iter().enumerate().all(|(n, &e)| e == 160 * n + 3));
    assert_eq!(reads, 100);

    // More than one window, of which none has more than its bytes.
    let dims = [30_000, 64];
    let elements: usize = dims.iter().product();
    let source = stored(&dims);
    let (column, reads) = read(&source, &dims, &slab(&[(0, 1, 30_000, 1), (0, 1, 2, 1)]));
    let expected = (0..elements).step_by(64).flat_map(|n| [n, n + 1]);
    assert!(column.into_iter().eq(expected.map(|n| n % 65_536)));
    assert_eq!(reads, (2 * elements).div_ceil(WINDOW as usize));
}

#[test]
fn a_write_changes_the_selection_only() {
    let shape = Shape::fixed(&[4, 6]);
    let selection = slab(&[(1, 2, 2, 1), (0, 3, 2, 2)]);
    let mut sink = stored(&[4, 6]).0;
    let mut expected = sink.clone().into_bytes();
    let data: Vec<u8> = (100..100 + 16).collect();
    // Bytes after those of the selection are not written.
    let longer = [&data[..], &[0; 7]].concat();
    array(&shape).write(&mut sink, &selection, &longer).unwrap();
    for (n, element) in [6, 7, 9, 10, 18, 19, 21, 22].into_iter().enumerate() {
        expected[BEFORE + 2 * element..][..2].copy_from_slice(&data[2 * n..][..2]);
    }
    assert_eq!(sink.clone().into_bytes(), expected);

    let short = array(&shape).write(&mut sink, &selection, &data[1..]);
    assert!(matches!(
        short,
        Err(Error::BufferTooSmall {
            required: 16,
            provided: 15
        })
    ));
    assert_eq!(sink.into_bytes(), expected);
}

#[test]
fn errors() {
    let source = stored(&[4]);
    let shape = Shape::fixed(&[4]);
    let mut buf = [0; 8];
    let outside = array(&shape).read(&source, &slab(&[(3, 1, 2, 1)]), &mut buf);
    assert!(matches!(outside, Err(Error::SelectionOutOfBounds)));
    let short = array(&shape).read(&source, &Selection::All, &mut buf[..7]);
    assert!(matches!(short, Err(Error::BufferTooSmall { .. })));
    // The file has less than the shape states.
    let longer = Shape::fixed(&[5]);
    assert!(
        array(&longer)
            .read(&source, &Selection::All, &mut [0; 10])
            .is_err()
    );

    let large = Shape::fixed(&[usize::MAX / 2, 3]);
    let overflow = array(&large).byte_len(&Selection::All);
    assert!(matches!(overflow, Err(Error::Overflow)));
    let end = StoredArray {
        position: u64::MAX - 3,
        ..array(&shape)
    };
    let overflow = end.read(&source, &Selection::All, &mut buf);
    assert!(matches!(overflow, Err(Error::Overflow)));

    let null = Shape::null();
    assert_eq!(array(&null).byte_len(&Selection::All).unwrap(), 0);
    let scalar = Shape::scalar();
    assert_eq!(array(&scalar).byte_len(&Selection::All).unwrap(), 2);
}
