use super::*;
use alloc::{vec, vec::Vec};
use proptest::prelude::*;

fn elements(selection: &Selection, shape: &Shape) -> Vec<usize> {
    let mut all = Vec::new();
    selection
        .try_for_each_run(shape, |first, length| {
            assert!(length > 0);
            all.extend(first..first + length);
            Ok(())
        })
        .unwrap();
    all
}

/// The definition of the module, element by element.
fn expected(hyperslab: &Hyperslab, dims: &[usize]) -> Vec<usize> {
    let mut all = vec![0];
    for (dim, &extent) in hyperslab.dims.iter().zip(dims) {
        all = all
            .into_iter()
            .flat_map(|before| {
                (0..dim.count).flat_map(move |n| {
                    (0..dim.block).map(move |b| before * extent + dim.start + n * dim.stride + b)
                })
            })
            .collect();
    }
    all
}

/// An extent with a valid selection of it.
fn dimension() -> impl Strategy<Value = (usize, HyperslabDim)> {
    (0..4usize, 0..4usize, 0..4usize, 1..4usize, 0..3usize).prop_map(
        |(start, gap, count, block, after)| {
            let dim = HyperslabDim {
                start,
                stride: block + gap,
                count,
                block,
            };
            (dim.max_index().map_or(0, |max| max + 1) + after, dim)
        },
    )
}

proptest! {
    #[test]
    fn runs_have_the_elements_in_order(dims in prop::collection::vec(dimension(), 1..5)) {
        let (extents, dims): (Vec<_>, Vec<_>) = dims.into_iter().unzip();
        let hyperslab = Hyperslab::new(&dims);
        let shape = Shape::fixed(&extents);
        let selection = Selection::Hyperslab(hyperslab.clone());
        prop_assert!(selection.is_valid_for_shape(&shape));
        let all = elements(&selection, &shape);
        prop_assert_eq!(all.len(), selection.num_elements(&shape));
        prop_assert_eq!(all, expected(&hyperslab, &extents));
    }

    #[test]
    fn positions_and_indices_agree((extent, dim) in dimension()) {
        let indices: Vec<usize> = (0..dim.num_elements())
            .map(|position| dim.index_at(position).unwrap())
            .collect();
        prop_assert_eq!(&indices, &expected(&Hyperslab::new(&[dim]), &[extent]));
        prop_assert_eq!(dim.index_at(indices.len()), None);
        for index in 0..extent + 5 {
            let before = indices.iter().filter(|&&selected| selected < index).count();
            prop_assert_eq!(dim.elements_before(index), before);
        }
    }

    #[test]
    fn any_values_are_checked_without_overflow(
        start in any::<usize>(), stride in any::<usize>(), count in any::<usize>(),
        block in any::<usize>(), extent in any::<usize>(),
    ) {
        let dim = HyperslabDim { start, stride, count, block };
        let (s, t, c, b) = (start as u128, stride as u128, count as u128, block as u128);
        let valid = c == 0
            || (b > 0
                && (c == 1 || t >= b)
                && (c - 1)
                    .checked_mul(t)
                    .is_some_and(|last| s + last + b - 1 < extent as u128));
        prop_assert_eq!(dim.is_valid_for_extent(extent), valid);
        prop_assert_eq!(dim.num_elements() as u128, (c * b).min(usize::MAX as u128));
    }
}

#[test]
fn what_libhdf5_refuses_is_not_valid() {
    for (start, stride, count, block) in [
        (usize::MAX, 1, 2, 1),
        (0, usize::MAX / 2 + 2, 3, 1),
        (0, 1, 4, 5),
        (0, 0, 5, 1),
        (0, 1, 1, 0),
        (10, 1, 1, 1),
    ] {
        let dim = HyperslabDim {
            start,
            stride,
            count,
            block,
        };
        assert!(!dim.is_valid_for_extent(10), "{dim:?}");
        let selection = Selection::Hyperslab(Hyperslab::new(&[dim]));
        let runs = selection.try_for_each_run(&Shape::fixed(&[10]), |_, _| Ok(()));
        assert!(matches!(runs, Err(Error::SelectionOutOfBounds)), "{dim:?}");
    }
    // One block has no stride, and no blocks are in every extent.
    for (stride, count) in [(0, 1), (0, 0)] {
        let dim = HyperslabDim {
            start: 2,
            stride,
            count,
            block: 3,
        };
        assert!(dim.is_valid_for_extent(5));
    }
}

#[test]
fn consecutive_elements_are_one_run() {
    let runs = |dims: &[HyperslabDim], shape: &[usize]| {
        let mut runs = Vec::new();
        Selection::Hyperslab(Hyperslab::new(dims))
            .try_for_each_run(&Shape::fixed(shape), |first, length| {
                runs.push((first, length));
                Ok(())
            })
            .unwrap();
        runs
    };
    let range = HyperslabDim::range;
    assert_eq!(runs(&[range(0, 4), range(0, 5)], &[4, 5]), [(0, 20)]);
    assert_eq!(runs(&[range(1, 2), range(0, 5)], &[4, 5]), [(5, 10)]);
    assert_eq!(
        runs(&[range(1, 2), range(1, 3)], &[4, 5]),
        [(6, 3), (11, 3)]
    );
    let blocks = HyperslabDim {
        start: 1,
        stride: 2,
        count: 2,
        block: 2,
    };
    assert_eq!(runs(&[blocks], &[5]), [(1, 4)]);
}

#[test]
fn other_selections() {
    let shape = Shape::fixed(&[2, 3]);
    assert_eq!(elements(&Selection::All, &shape), [0, 1, 2, 3, 4, 5]);
    assert!(elements(&Selection::None, &shape).is_empty());
    assert_eq!(elements(&Selection::All, &Shape::scalar()), [0]);
    assert!(elements(&Selection::All, &Shape::null()).is_empty());
    assert!(elements(&Selection::All, &Shape::fixed(&[3, 0])).is_empty());
    let no_dimensions = Selection::Hyperslab(Hyperslab::new(&[]));
    assert_eq!(elements(&no_dimensions, &Shape::scalar()), [0]);
    assert_eq!(no_dimensions.num_elements(&Shape::scalar()), 1);
    assert!(elements(&no_dimensions, &Shape::null()).is_empty());
    assert_eq!(no_dimensions.num_elements(&Shape::null()), 0);
    let points = |coords: &[usize]| {
        Selection::Points(PointSelection {
            rank: 2,
            coords: SmallVec::from_slice(coords),
        })
    };
    assert_eq!(elements(&points(&[1, 2, 0, 0, 1, 2]), &shape), [5, 0, 5]);
    let outside = points(&[0, 3]).try_for_each_run(&shape, |_, _| Ok(()));
    assert!(matches!(outside, Err(Error::SelectionOutOfBounds)));
    let large = Shape::fixed(&[usize::MAX, 2]);
    let overflow = Selection::All.try_for_each_run(&large, |_, _| Ok(()));
    assert!(matches!(overflow, Err(Error::Overflow)));
    // The first error of the caller ends the walk.
    let mut calls = 0;
    let failed = points(&[0, 0, 1, 1]).try_for_each_run(&shape, |_, _| {
        calls += 1;
        Err(Error::ReadOnly)
    });
    assert!(matches!(failed, Err(Error::ReadOnly)));
    assert_eq!(calls, 1);
}
