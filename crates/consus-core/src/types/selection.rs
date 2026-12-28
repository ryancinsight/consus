//! Hyperslab and point selections for partial I/O.
//!
//! ## Specification
//!
//! A selection identifies a subset of elements in an N-dimensional dataspace.
//! Selections are used for partial reads and writes.
//!
//! ### Hyperslab Definition
//!
//! A hyperslab is defined by `(start, stride, count, block)` per dimension:
//! - `start[i]`: starting index along dimension `i`
//! - `stride[i]`: step between blocks (≥ 1)
//! - `count[i]`: number of blocks
//! - `block[i]`: size of each block (≥ 1)
//!
//! Selected indices along dimension `i`:
//!   `{ start[i] + n × stride[i] + b : n ∈ [0, count[i]), b ∈ [0, block[i]) }`
//!
//! Total selected elements = `∏_i count[i] × block[i]`

use smallvec::SmallVec;

use super::dimension::Shape;
use crate::core::error::{Error, Result};

/// Hyperslab parameters for a single dimension.
///
/// ## Invariants
///
/// The fields are public, so [`Self::is_valid_for_extent`] checks these, as libhdf5
/// does:
///
/// - `block >= 1`
/// - `stride >= block` if `count > 1`, so that the blocks do not overlap
/// - `count >= 0` (0 selects nothing along this dimension)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HyperslabDim {
    /// Starting index.
    pub start: usize,
    /// Stride between blocks (≥ 1).
    pub stride: usize,
    /// Number of blocks.
    pub count: usize,
    /// Size of each block (≥ 1).
    pub block: usize,
}

impl HyperslabDim {
    /// Simple contiguous range: `start..start+count`.
    ///
    /// Equivalent to `stride = 1, block = 1`.
    pub fn range(start: usize, count: usize) -> Self {
        Self {
            start,
            stride: 1,
            count,
            block: 1,
        }
    }

    /// Number of elements selected along this dimension: `count × block`.
    ///
    /// It is `usize::MAX` where the product is larger, which no extent has.
    pub fn num_elements(&self) -> usize {
        self.count.saturating_mul(self.block)
    }

    /// The maximum index touched by this selection along this dimension.
    ///
    /// Returns `None` if `count == 0`.
    ///
    /// `max_index = start + (count - 1) × stride + block - 1`, or `usize::MAX` where
    /// that is larger.
    pub fn max_index(&self) -> Option<usize> {
        let last_block = self.count.checked_sub(1)?.saturating_mul(self.stride);
        Some(
            self.start
                .saturating_add(last_block)
                .saturating_add(self.block.saturating_sub(1)),
        )
    }

    /// Whether this selection is valid for a dimension of the given size.
    ///
    /// Valid iff `count == 0`, or the blocks have elements, do not overlap, and
    /// `max_index() < extent`.
    pub fn is_valid_for_extent(&self, extent: usize) -> bool {
        self.max_index().is_none_or(|max| {
            max < extent && self.block > 0 && (self.count == 1 || self.stride >= self.block)
        })
    }

    /// How many of the selected indices are less than `index`.
    ///
    /// The selected indices from `start` to before `end` are those at the positions
    /// `elements_before(start)..elements_before(end)`, which [`Self::index_at`] gives.
    /// It is right for a [valid](Self::is_valid_for_extent) selection.
    pub fn elements_before(&self, index: usize) -> usize {
        let Some(past) = index.checked_sub(self.start) else {
            return 0;
        };
        if self.count <= 1 || self.stride == 0 {
            return past.min(self.num_elements());
        }
        let blocks = past / self.stride;
        if blocks >= self.count {
            return self.num_elements();
        }
        blocks * self.block + (past % self.stride).min(self.block)
    }

    /// The selected index at `position`, which counts from the lowest, or `None` if
    /// there are not as many.
    ///
    /// It is right for a [valid](Self::is_valid_for_extent) selection.
    pub fn index_at(&self, position: usize) -> Option<usize> {
        (position < self.num_elements())
            .then(|| self.start + position / self.block * self.stride + position % self.block)
    }

    /// The selection as segments of consecutive indices.
    fn segments(&self) -> Segments {
        if self.count == 1 || self.stride == self.block {
            Segments {
                start: self.start,
                count: 1,
                step: 0,
                length: self.num_elements(),
            }
        } else {
            Segments {
                start: self.start,
                count: self.count,
                step: self.stride,
                length: self.block,
            }
        }
    }
}

/// Segments of consecutive indices along one dimension, without adjacent ones.
#[derive(Debug, Clone, Copy, Default)]
struct Segments {
    start: usize,
    count: usize,
    step: usize,
    length: usize,
}

impl Segments {
    /// The index that the selection has at `position`.
    fn index(&self, position: usize) -> usize {
        self.start + position / self.length * self.step + position % self.length
    }

    fn positions(&self) -> usize {
        self.count * self.length
    }
}

/// Regular strided subarray selection (hyperslab).
///
/// See module-level documentation for the mathematical definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hyperslab {
    /// Per-dimension selection parameters.
    pub dims: SmallVec<[HyperslabDim; 8]>,
}

impl Hyperslab {
    /// Create a hyperslab from per-dimension parameters.
    pub fn new(dims: &[HyperslabDim]) -> Self {
        Self {
            dims: SmallVec::from_slice(dims),
        }
    }

    /// Create a contiguous sub-array selection.
    ///
    /// Equivalent to `start[i]..start[i]+count[i]` per dimension.
    pub fn contiguous(start: &[usize], count: &[usize]) -> Self {
        let dims: SmallVec<[HyperslabDim; 8]> = start
            .iter()
            .zip(count.iter())
            .map(|(&s, &c)| HyperslabDim::range(s, c))
            .collect();
        Self { dims }
    }

    /// Total number of elements in this selection.
    ///
    /// `∏_i count[i] × block[i]`, or `usize::MAX` where that is larger.
    pub fn num_elements(&self) -> usize {
        if self.dims.is_empty() {
            return 0;
        }
        self.dims
            .iter()
            .map(HyperslabDim::num_elements)
            .fold(1, usize::saturating_mul)
    }

    /// Call `visit` with the first element and the length of each run.
    fn try_for_each_run(
        &self,
        dims: &[usize],
        mut visit: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        if self.num_elements() == 0 {
            return Ok(());
        }
        // Dimensions that are selected completely join the one before them.
        let mut axis = self.dims.len() - 1;
        let mut inner = 1;
        while axis > 0 && self.dims[axis].segments().length == dims[axis] {
            inner *= dims[axis];
            axis -= 1;
        }
        let run = self.dims[axis].segments();

        // Position, index and stride of each dimension before that.
        let mut outer: SmallVec<[(Segments, usize, usize); 8]> = SmallVec::new();
        let mut stride = inner * dims[axis];
        for (dim, &extent) in self.dims[..axis].iter().zip(dims).rev() {
            outer.push((dim.segments(), 0, stride));
            stride *= extent;
        }
        let mut base: usize = outer.iter().map(|(dim, _, by)| dim.start * by).sum();
        loop {
            for segment in 0..run.count {
                visit(
                    base + (run.start + segment * run.step) * inner,
                    run.length * inner,
                )?;
            }
            let mut advanced = false;
            for (dim, position, by) in &mut outer {
                base -= dim.index(*position) * *by;
                *position += 1;
                advanced = *position < dim.positions();
                if !advanced {
                    *position = 0;
                }
                base += dim.index(*position) * *by;
                if advanced {
                    break;
                }
            }
            if !advanced {
                return Ok(());
            }
        }
    }

    /// Rank of the selection.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Whether this hyperslab is valid for the given shape.
    ///
    /// Valid iff `rank == shape.rank()` and each dimension's selection
    /// fits within the corresponding extent.
    pub fn is_valid_for_shape(&self, shape: &Shape) -> bool {
        if self.rank() != shape.rank() {
            return false;
        }
        self.dims
            .iter()
            .zip(shape.extents().iter())
            .all(|(d, e)| d.is_valid_for_extent(e.current_size()))
    }
}

/// Point-based coordinate selection.
///
/// An explicit list of N-dimensional point coordinates for irregular
/// subsets of a dataspace.
///
/// ## Representation
///
/// Points are stored in a flat array: `coords[i*rank..(i+1)*rank]` is point `i`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointSelection {
    /// Rank of the dataspace.
    pub rank: usize,
    /// Flat coordinate array. Length must be a multiple of `rank`.
    pub coords: SmallVec<[usize; 64]>,
}

impl PointSelection {
    /// Number of selected points.
    pub fn num_points(&self) -> usize {
        self.coords.len().checked_div(self.rank).unwrap_or(0)
    }

    /// Whether this point selection is valid for the given shape.
    ///
    /// Valid iff `rank == shape.rank()` and all coordinates are within bounds.
    pub fn is_valid_for_shape(&self, shape: &Shape) -> bool {
        if self.rank != shape.rank() {
            return false;
        }
        if self.rank == 0 {
            return true;
        }
        let dims = shape.current_dims();
        self.coords
            .chunks_exact(self.rank)
            .all(|pt| pt.iter().zip(dims.iter()).all(|(&c, &d)| c < d))
    }
}

/// A selection within an N-dimensional dataspace.
///
/// Selections specify which elements to read or write during partial I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::large_enum_variant)]
pub enum Selection {
    /// Select all elements in the dataspace.
    All,

    /// Empty selection (no elements).
    None,

    /// Regular strided subarray.
    Hyperslab(Hyperslab),

    /// Explicit point coordinates.
    Points(PointSelection),
}

impl Selection {
    /// Total number of selected elements for a given dataspace shape.
    ///
    /// - `All` → `shape.num_elements()`
    /// - `None` → `0`
    /// - `Hyperslab(h)` → `h.num_elements()`, or that of `All` without dimensions
    /// - `Points(p)` → `p.num_points()`
    pub fn num_elements(&self, shape: &Shape) -> usize {
        match self {
            Self::All => shape.num_elements(),
            Self::None => 0,
            // Without dimensions there is nothing to leave out.
            Self::Hyperslab(h) if h.dims.is_empty() => shape.num_elements(),
            Self::Hyperslab(h) => h.num_elements(),
            Self::Points(p) => p.num_points(),
        }
    }

    /// Call `visit` with the first element and the length of each run of consecutive
    /// elements, in the order that a read has the elements.
    ///
    /// Elements are numbered in row-major order. A complete selection is one run, and
    /// a point is always a run of its own.
    ///
    /// # Errors
    ///
    /// - [`Error::SelectionOutOfBounds`] if the selection is not
    ///   [valid](Self::is_valid_for_shape) for `shape`.
    /// - [`Error::Overflow`] if `shape` has more elements than `usize` holds.
    /// - The first error of `visit`.
    pub fn try_for_each_run(
        &self,
        shape: &Shape,
        mut visit: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        if !self.is_valid_for_shape(shape) {
            return Err(Error::SelectionOutOfBounds);
        }
        if shape.is_null() {
            return Ok(());
        }
        let dims = shape.current_dims();
        let elements = dims
            .iter()
            .try_fold(1usize, |elements, &extent| elements.checked_mul(extent))
            .ok_or(Error::Overflow)?;
        match self {
            Self::None => Ok(()),
            Self::All if elements == 0 => Ok(()),
            Self::All => visit(0, elements),
            Self::Hyperslab(hyperslab) if hyperslab.dims.is_empty() => visit(0, elements),
            Self::Hyperslab(hyperslab) => hyperslab.try_for_each_run(&dims, visit),
            Self::Points(points) if points.rank == 0 => Ok(()),
            Self::Points(points) => points
                .coords
                .chunks_exact(points.rank)
                .try_for_each(|point| {
                    let element = point
                        .iter()
                        .zip(&dims)
                        .fold(0, |element, (&index, &extent)| element * extent + index);
                    visit(element, 1)
                }),
        }
    }

    /// Whether this selection is valid for the given shape.
    pub fn is_valid_for_shape(&self, shape: &Shape) -> bool {
        match self {
            Self::All | Self::None => true,
            Self::Hyperslab(h) => h.is_valid_for_shape(shape),
            Self::Points(p) => p.is_valid_for_shape(shape),
        }
    }
}

#[cfg(test)]
mod tests;
