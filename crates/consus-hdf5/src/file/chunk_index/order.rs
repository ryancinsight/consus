//! The number of each chunk in an array index.
//!
//! The arrays number the chunks in row-major order over the *maximum* extent of
//! the dataset, so that a chunk keeps its number when the dataset is resized. In
//! an extensible array the unlimited axis comes first, whatever its position,
//! because only the slowest axis can grow without renumbering the others
//! (`H5D__earray_idx_get_addr` and `H5VM_swizzle_coords` in libhdf5).

use super::{ChunkGrid, Limits, MAX_RANK};
use consus_core::{Error, Result};

pub(super) struct ArrayOrder {
    /// Axes from the slowest to the fastest.
    axes: [usize; MAX_RANK],
    /// Chunks along `axes[i]` over the maximum extent.
    extents: [u64; MAX_RANK],
    /// Difference of the numbers of neighbours along `axes[i]`.
    strides: [u64; MAX_RANK],
    /// Whether the number of a chunk is its cell.
    identity: bool,
    /// One more than the number of the last chunk of the current extent.
    pub(super) end: u64,
}

fn invalid(message: &str) -> Error {
    Error::InvalidFormat {
        message: message.into(),
    }
}

impl ArrayOrder {
    /// The order of an index that is not an array.
    pub(super) const fn none() -> Self {
        Self {
            axes: [0; MAX_RANK],
            extents: [0; MAX_RANK],
            strides: [0; MAX_RANK],
            identity: true,
            end: 0,
        }
    }

    /// The order of a fixed array or an implicit index.
    ///
    /// Every axis has a limit in a file from an HDF5 library. Consus up to 0.6.2
    /// wrote fixed arrays for unlimited axes too, over the current extent.
    pub(super) fn fixed(grid: &ChunkGrid, limits: &Limits) -> Result<Self> {
        let mut order = Self::none();
        for (axis, &count) in grid.counts().iter().enumerate() {
            order.axes[axis] = axis;
            order.extents[axis] = limits[axis].unwrap_or(count as u64);
        }
        order.complete(grid)
    }

    /// The order of an extensible array, which has exactly one unlimited axis.
    pub(super) fn extensible(grid: &ChunkGrid, limits: &Limits) -> Result<Self> {
        let rank = grid.counts().len();
        let mut unlimited = (0..rank).filter(|&axis| limits[axis].is_none());
        let (Some(first), None) = (unlimited.next(), unlimited.next()) else {
            return Err(invalid(
                "extensible array index without exactly one unlimited dimension",
            ));
        };
        let mut order = Self::none();
        let axes = core::iter::once(first).chain((0..rank).filter(|&axis| axis != first));
        for (position, axis) in axes.enumerate() {
            order.axes[position] = axis;
            order.extents[position] = limits[axis].unwrap_or(grid.counts()[axis] as u64);
        }
        order.complete(grid)
    }

    /// Derive the strides and the rest from the axes and extents.
    fn complete(mut self, grid: &ChunkGrid) -> Result<Self> {
        let counts = grid.counts();
        let mut stride = Some(1u64);
        for position in (0..counts.len()).rev() {
            let (axis, extent) = (self.axes[position], self.extents[position]);
            let count = counts[axis] as u64;
            if extent < count {
                return Err(invalid("dataset extent above its maximum"));
            }
            // An axis with one chunk needs no stride: its coordinate is 0.
            self.strides[position] = match stride {
                Some(stride) => stride,
                None if count <= 1 => 0,
                None => return Err(Error::Overflow),
            };
            self.end = count
                .saturating_sub(1)
                .checked_mul(self.strides[position])
                .and_then(|last| last.checked_add(self.end))
                .ok_or(Error::Overflow)?;
            self.identity &= axis == position && (position == 0 || extent == count);
            stride = stride.and_then(|stride| stride.checked_mul(extent));
        }
        self.end = self.end.checked_add(1).ok_or(Error::Overflow)?;
        Ok(self)
    }

    /// Elements of an array over the maximum extent.
    pub(super) fn elements(&self, grid: &ChunkGrid) -> Option<u64> {
        self.extents[..grid.counts().len()]
            .iter()
            .try_fold(1u64, |product, &extent| product.checked_mul(extent))
    }

    /// Cell of a chunk number, or `None` outside the current extent.
    pub(super) fn cell(&self, grid: &ChunkGrid, index: u64) -> Option<usize> {
        if index >= self.end {
            return None;
        }
        if self.identity {
            return usize::try_from(index).ok();
        }
        let counts = grid.counts();
        let mut coordinate = [0usize; MAX_RANK];
        let mut rest = index;
        for position in (0..counts.len()).rev() {
            let axis = self.axes[position];
            let value = if position == 0 {
                rest
            } else {
                // Not zero: at least the count of a grid that has chunks.
                let extent = self.extents[position];
                let value = rest % extent;
                rest /= extent;
                value
            };
            coordinate[axis] = usize::try_from(value)
                .ok()
                .filter(|&value| value < counts[axis])?;
        }
        Some(
            counts
                .iter()
                .zip(coordinate)
                .fold(0, |cell, (&count, value)| cell * count + value),
        )
    }

    /// Number of the chunk in a cell.
    pub(super) fn index(&self, grid: &ChunkGrid, mut cell: usize) -> Option<u64> {
        if self.identity {
            return Some(cell as u64);
        }
        let counts = grid.counts();
        let mut coordinate = [0u64; MAX_RANK];
        for (axis, &count) in counts.iter().enumerate().rev() {
            coordinate[axis] = (cell % count) as u64;
            cell /= count;
        }
        (0..counts.len()).try_fold(0u64, |index, position| {
            coordinate[self.axes[position]]
                .checked_mul(self.strides[position])?
                .checked_add(index)
        })
    }
}
