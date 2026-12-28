//! The part of a selection that lies in one chunk.

use super::chunk_grid::{Axes, ChunkGrid, MAX_RANK};
use alloc::vec::Vec;
use consus_core::{Error, HyperslabDim, PointSelection, Result, Selection};
use core::ops::Range;

/// A selection of some elements of a chunked dataset, which is valid for its shape.
pub(super) enum ChunkSelection<'a> {
    Slab(&'a [HyperslabDim]),
    /// The points, and the numbers of them in the order of their cells.
    Points(&'a PointSelection, Vec<(usize, usize)>),
}

/// Selected elements along one axis that are consecutive in the chunk and in the
/// output.
#[derive(Clone, Copy)]
struct Segment {
    chunk: usize,
    out: usize,
    length: usize,
}

impl<'a> ChunkSelection<'a> {
    /// `None` for a selection of all elements, or of none.
    pub(super) fn new(selection: &'a Selection, grid: &ChunkGrid) -> Result<Option<Self>> {
        Ok(match selection {
            Selection::All | Selection::None => None,
            Selection::Hyperslab(slab) => Some(Self::Slab(&slab.dims)),
            Selection::Points(points) if points.rank == 0 => None,
            Selection::Points(points) => {
                let mut cells = points
                    .coords
                    .chunks_exact(points.rank)
                    .enumerate()
                    .map(|(number, point)| {
                        let coordinate = point.iter().zip(grid.shape());
                        let cell =
                            grid.cell(coordinate.map(|(&index, &extent)| (index / extent) as u64))?;
                        Ok((cell, number))
                    })
                    .collect::<Result<Vec<_>>>()?;
                cells.sort_unstable();
                Some(Self::Points(points, cells))
            }
        })
    }

    /// Whether a chunk has selected elements.
    pub(super) fn touches(&self, grid: &ChunkGrid, cell: usize) -> bool {
        match self {
            Self::Slab(dims) => {
                let coordinate = grid.coordinate(cell);
                (0..dims.len()).all(|axis| {
                    let first = coordinate[axis] * grid.shape()[axis];
                    let end = first.saturating_add(grid.shape()[axis]);
                    dims[axis].elements_before(first) < dims[axis].elements_before(end)
                })
            }
            Self::Points(_, cells) => !points_in(cells, cell).is_empty(),
        }
    }

    /// Copy the selected elements of a decoded chunk into the output, which has all
    /// elements of the selection.
    pub(super) fn copy(
        &self,
        grid: &ChunkGrid,
        cell: usize,
        chunk: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        let [first, valid, stored] = grid.extents(cell, chunk.len())?;
        let width = grid.width();
        match self {
            Self::Slab(dims) => {
                copy_slab(dims, [&first, &valid, &stored], width, chunk, out);
            }
            Self::Points(points, cells) => {
                for &(_, number) in &cells[points_in(cells, cell)] {
                    let point = &points.coords[number * points.rank..][..points.rank];
                    let element = point.iter().enumerate().fold(0, |element, (axis, &index)| {
                        element * stored[axis] + index - first[axis]
                    });
                    out[number * width..][..width]
                        .copy_from_slice(&chunk[element * width..][..width]);
                }
            }
        }
        Ok(())
    }
}

fn points_in(cells: &[(usize, usize)], cell: usize) -> Range<usize> {
    let start = cells.partition_point(|&(other, _)| other < cell);
    let length = cells[start..].partition_point(|&(other, _)| other == cell);
    start..start + length
}

/// The segments of one axis, for a chunk with `valid` indices from `first`.
fn segments(dim: &HyperslabDim, first: usize, valid: usize) -> Vec<Segment> {
    let positions = dim.elements_before(first)..dim.elements_before(first + valid);
    let mut segments: Vec<Segment> = Vec::new();
    for out in positions {
        let Some(index) = dim.index_at(out) else {
            break;
        };
        let chunk = index - first;
        match segments.last_mut() {
            Some(last) if last.chunk + last.length == chunk => last.length += 1,
            _ => segments.push(Segment {
                chunk,
                out,
                length: 1,
            }),
        }
    }
    segments
}

fn copy_slab(
    dims: &[HyperslabDim],
    [first, valid, stored]: [&Axes; 3],
    width: usize,
    chunk: &[u8],
    out: &mut [u8],
) {
    let axes: Vec<Vec<Segment>> = dims
        .iter()
        .enumerate()
        .map(|(axis, dim)| segments(dim, first[axis], valid[axis]))
        .collect();
    if axes.iter().any(Vec::is_empty) {
        return;
    }
    // Axes that are complete in the chunk and in the output join the one before them.
    let mut last = axes.len() - 1;
    let mut run = width;
    let complete = |axis: usize| {
        axes[axis][0].length == stored[axis] && axes[axis][0].length == dims[axis].num_elements()
    };
    while last > 0 && complete(last) {
        run *= stored[last];
        last -= 1;
    }
    let mut strides = [(0, 0); MAX_RANK];
    let mut stride = (run, run);
    for axis in (0..=last).rev() {
        strides[axis] = stride;
        stride.0 *= stored[axis];
        stride.1 *= dims[axis].num_elements();
    }

    // The segment of each axis before the last, and the index in it.
    let mut at = [(0, 0); MAX_RANK];
    let place = |axis: usize, (segment, index): (usize, usize)| {
        let segment = axes[axis][segment];
        let (chunk, out) = strides[axis];
        ((segment.chunk + index) * chunk, (segment.out + index) * out)
    };
    loop {
        let (from, to) = (0..last).fold((0, 0), |(from, to), axis| {
            let (chunk, out) = place(axis, at[axis]);
            (from + chunk, to + out)
        });
        for segment in &axes[last] {
            let bytes = segment.length * run;
            let (from, to) = (from + segment.chunk * run, to + segment.out * run);
            out[to..to + bytes].copy_from_slice(&chunk[from..from + bytes]);
        }
        let mut axis = last;
        loop {
            let Some(next) = axis.checked_sub(1) else {
                return;
            };
            axis = next;
            let (segment, index) = &mut at[axis];
            *index += 1;
            if *index == axes[axis][*segment].length {
                *index = 0;
                *segment += 1;
            }
            if *segment < axes[axis].len() {
                break;
            }
            *segment = 0;
        }
    }
}

/// The error of a dataset whose elements have no fixed size.
pub(super) fn variable_elements() -> Error {
    Error::UnsupportedFeature {
        feature: "selection of elements of variable length".into(),
    }
}
