//! Physical chunk strides and the intersection with the logical dataset.
//!
//! For an axis of extent D and chunk size C, a grid coordinate k < ceil(D/C)
//! gives origin kC < D. Only min(C, D-kC) entries belong to the dataset.
//! [HDF5](https://support.hdfgroup.org/documentation/hdf5/latest/_l_b_dset_layout.html)
//! still stores the full rectangle.
//!
//! A chunk is identified by its cell, the row-major number of its grid
//! coordinate, so a chunk record holds one integer and needs no allocation.

use super::checked_element_payload_byte_count;
use crate::{address::ParseContext, dataset::chunk::tile};
use consus_core::{Error, Result};
use core::ops::Range;

/// Largest rank of a dataspace, `H5S_MAX_RANK`.
pub(super) const MAX_RANK: usize = 32;

/// One value for each axis. The values past the rank are unused.
pub(super) type Axes = [usize; MAX_RANK];

pub(crate) struct ChunkGrid {
    rank: usize,
    dataset: Axes,
    shape: Axes,
    counts: Axes,
    width: usize,
    /// Bytes of one full chunk.
    pub(super) bytes: usize,
    /// Chunks that the current extent of the dataset touches.
    pub(super) cells: usize,
}

/// Where the elements of one chunk lie in the dataset and in the chunk.
///
/// Trailing axes that are complete in both are joined with the axis before
/// them, so one copy moves a run of `run` bytes, and `outer` axes remain.
pub(super) struct Placement {
    valid: Axes,
    dataset_strides: Axes,
    chunk_strides: Axes,
    start: usize,
    run: usize,
    outer: usize,
}

impl Placement {
    /// The bytes of the dataset that the chunk holds, if they are one run. The
    /// run starts at the first byte of the chunk.
    pub(super) fn single_run(&self) -> Option<Range<usize>> {
        (self.outer == 0).then_some(self.start..self.start + self.run)
    }

    /// Call `copy` with the ranges of each run in the dataset and in the chunk.
    fn runs(&self, mut copy: impl FnMut(Range<usize>, Range<usize>)) {
        let (mut dataset, mut chunk) = (self.start, 0);
        let mut local = [0; MAX_RANK];
        loop {
            copy(dataset..dataset + self.run, chunk..chunk + self.run);
            let mut axis = self.outer;
            loop {
                let Some(next) = axis.checked_sub(1) else {
                    return;
                };
                axis = next;
                local[axis] += 1;
                dataset += self.dataset_strides[axis];
                chunk += self.chunk_strides[axis];
                if local[axis] < self.valid[axis] {
                    break;
                }
                dataset -= self.dataset_strides[axis] * local[axis];
                chunk -= self.chunk_strides[axis] * local[axis];
                local[axis] = 0;
            }
        }
    }
}

impl ChunkGrid {
    pub(super) fn new(
        ctx: &ParseContext,
        dataset: &[usize],
        shape: &[usize],
        width: usize,
    ) -> Result<Self> {
        let rank = dataset.len();
        if rank != shape.len() || rank > MAX_RANK || shape.contains(&0) || width == 0 {
            return Err(Error::ShapeError {
                message: "invalid chunk rank, extent or element size".into(),
            });
        }
        let bytes = checked_element_payload_byte_count(ctx, shape, width, "full chunk bytes")?;
        let mut grid = Self {
            rank,
            dataset: [0; MAX_RANK],
            shape: [0; MAX_RANK],
            counts: [0; MAX_RANK],
            width,
            bytes,
            cells: 1,
        };
        grid.dataset[..rank].copy_from_slice(dataset);
        grid.shape[..rank].copy_from_slice(shape);
        for axis in 0..rank {
            grid.counts[axis] = dataset[axis].div_ceil(shape[axis]);
            grid.cells = grid
                .cells
                .checked_mul(grid.counts[axis])
                .ok_or(Error::Overflow)?;
        }
        Ok(grid)
    }

    /// Extents of a chunk.
    pub(super) fn shape(&self) -> &[usize] {
        &self.shape[..self.rank]
    }

    /// Chunks along each axis.
    pub(super) fn counts(&self) -> &[usize] {
        &self.counts[..self.rank]
    }

    /// Cell of a grid coordinate read from the file.
    pub(super) fn cell(&self, coordinate: impl Iterator<Item = u64>) -> Result<usize> {
        self.counts()
            .iter()
            .zip(coordinate)
            .try_fold(0, |cell, (&count, value)| {
                let value = usize::try_from(value).map_err(|_| Error::Overflow)?;
                if value >= count {
                    return Err(Error::SelectionOutOfBounds);
                }
                Ok(cell * count + value)
            })
    }

    /// Cell of the chunk whose first element has these offsets in the dataset.
    pub(super) fn cell_at(&self, offsets: impl Iterator<Item = u64>) -> Result<usize> {
        let mut aligned = true;
        let cell = self.cell(self.shape().iter().zip(offsets).map(|(&extent, offset)| {
            let extent = extent as u64;
            aligned &= offset.is_multiple_of(extent);
            offset / extent
        }));
        if aligned {
            cell
        } else {
            Err(Error::InvalidFormat {
                message: "unaligned chunk element offset".into(),
            })
        }
    }

    /// Grid coordinate of a cell.
    pub(super) fn coordinate(&self, mut cell: usize) -> Axes {
        let mut coordinate = [0; MAX_RANK];
        for axis in (0..self.rank).rev() {
            coordinate[axis] = cell % self.counts[axis];
            cell /= self.counts[axis];
        }
        coordinate
    }

    /// Element offsets of the first element of a chunk.
    pub(super) fn offsets(&self, cell: usize) -> impl Iterator<Item = u64> + '_ {
        let coordinate = self.coordinate(cell);
        (0..self.rank).map(move |axis| (coordinate[axis] * self.shape[axis]) as u64)
    }

    /// Extents of the part of a chunk that lies in the dataset.
    fn valid(&self, coordinate: &Axes) -> Axes {
        let mut valid = [0; MAX_RANK];
        for axis in 0..self.rank {
            let start = coordinate[axis] * self.shape[axis];
            valid[axis] = (self.dataset[axis] - start).min(self.shape[axis]);
        }
        valid
    }

    /// Whether a chunk extends past the dataset.
    pub(super) fn is_partial(&self, cell: usize) -> bool {
        self.valid(&self.coordinate(cell))[..self.rank] != *self.shape()
    }

    /// Place a chunk that has `length` bytes before the filters.
    ///
    /// The partial products and the end of each run are bounded by the bytes of
    /// the dataset and of a chunk, which are both checked.
    ///
    /// Older Consus tree records stored only the intersection. Its exact size
    /// identifies that convention. An address-only index always has full chunks
    /// and must never infer a clipped stride.
    pub(super) fn place(&self, cell: usize, length: usize) -> Result<Placement> {
        let coordinate = self.coordinate(cell);
        let valid = self.valid(&coordinate);
        let stored = self.stored(&valid, length)?;

        let mut place = Placement {
            valid,
            dataset_strides: [0; MAX_RANK],
            chunk_strides: [0; MAX_RANK],
            start: 0,
            run: self.width,
            outer: self.rank,
        };
        let (mut dataset, mut chunk) = (self.width, self.width);
        let mut joined = true;
        for axis in (0..self.rank).rev() {
            place.dataset_strides[axis] = dataset;
            place.chunk_strides[axis] = chunk;
            place.start += coordinate[axis] * self.shape[axis] * dataset;
            dataset *= self.dataset[axis];
            chunk *= stored[axis];
            if joined {
                place.run *= valid[axis];
                place.outer = axis;
                joined = valid[axis] == stored[axis] && valid[axis] == self.dataset[axis];
            }
        }
        Ok(place)
    }

    /// Extents that a chunk of `length` bytes is stored with, as [`Self::place`] says.
    fn stored(&self, valid: &Axes, length: usize) -> Result<Axes> {
        let clipped = valid[..self.rank].iter().product::<usize>() * self.width;
        if length == self.bytes {
            Ok(self.shape)
        } else if length == clipped {
            Ok(*valid)
        } else {
            Err(Error::InvalidFormat {
                message: "decoded length does not match chunk storage".into(),
            })
        }
    }

    /// The first element of a chunk in the dataset, the extents of its part that lies
    /// in the dataset, and those that it is stored with if it has `length` bytes.
    pub(super) fn extents(&self, cell: usize, length: usize) -> Result<[Axes; 3]> {
        let coordinate = self.coordinate(cell);
        let valid = self.valid(&coordinate);
        let mut first = [0; MAX_RANK];
        for axis in 0..self.rank {
            first[axis] = coordinate[axis] * self.shape[axis];
        }
        let stored = self.stored(&valid, length)?;
        Ok([first, valid, stored])
    }

    /// Bytes of an element.
    pub(super) fn width(&self) -> usize {
        self.width
    }

    /// Copy a decoded chunk to the dataset.
    pub(super) fn read(&self, cell: usize, chunk: &[u8], out: &mut [u8]) -> Result<()> {
        self.place(cell, chunk.len())?.runs(|dataset, source| {
            out[dataset].copy_from_slice(&chunk[source]);
        });
        Ok(())
    }

    /// Fill `chunk`, which has the size of a full chunk, from the dataset.
    pub(super) fn write(
        &self,
        cell: usize,
        raw: &[u8],
        chunk: &mut [u8],
        fill: Option<&[u8]>,
    ) -> Result<()> {
        if self.is_partial(cell) {
            chunk.fill(0);
            if let Some(value) = fill {
                tile(chunk, value);
            }
        }
        self.place(cell, chunk.len())?.runs(|dataset, target| {
            chunk[target].copy_from_slice(&raw[dataset]);
        });
        Ok(())
    }

    /// Whether `addresses`, one for each cell in order, are those that Consus up
    /// to 0.6.1 gave to clipped chunks before an index at `end`, and the strides
    /// of a clipped chunk differ from those of a full one.
    pub(super) fn is_clipped_storage(
        &self,
        addresses: impl ExactSizeIterator<Item = u64>,
        end: u64,
    ) -> Result<bool> {
        if addresses.len() != self.cells {
            return Ok(false);
        }
        let mut changed = false;
        let mut previous: Option<u64> = None;
        for (cell, address) in addresses.enumerate() {
            if previous.is_some_and(|expected| expected != address) {
                return Ok(false);
            }
            let valid = self.valid(&self.coordinate(cell));
            // A shortened axis changes a used stride exactly when at least two
            // rows in its prefix are present.
            let mut multiple = false;
            for (&extent, &size) in valid.iter().zip(self.shape()) {
                changed |= multiple && extent < size;
                multiple |= extent > 1;
            }
            let length = (valid[..self.rank].iter().product::<usize>() * self.width) as u64;
            previous = Some(
                address
                    .checked_next_multiple_of(8)
                    .and_then(|start| start.checked_add(length))
                    .ok_or(Error::Overflow)?,
            );
        }
        Ok(changed && previous.and_then(|next| next.checked_next_multiple_of(8)) == Some(end))
    }
}
