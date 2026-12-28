//! What each chunk has of a selection, and the copy of that region between the
//! chunk and the buffer of the selection.
//!
//! [`SlabWalk`] is for the elements that are selected in each dimension by itself. Those
//! of a chunk follow from a few divisions, so it visits only the chunks that have a
//! selected element, and neither the rest of the array nor the length of the selection
//! adds to the time per chunk. [`PointWalk`] is for any elements, which it sorts by chunk.

#[cfg(feature = "alloc")]
use super::{chunk_elements, fill_element_bytes, fill_in_place, try_filled_buffer};
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::metadata::{ArrayMetadata, ZarrVersion};
#[cfg(feature = "alloc")]
use alloc::{rc::Rc, vec, vec::Vec};
#[cfg(feature = "alloc")]
use consus_core::HyperslabDim;

/// A chunk that has selected elements, along one dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Span {
    /// The position of the chunk in the grid.
    pub(crate) chunk: usize,
    /// The number of indices of the chunk that are in the array.
    pub(crate) extent: usize,
    /// The number of indices that are selected for each selected index of the other
    /// dimensions. It is 0 if it is not the same for all of them, or not known.
    pub(crate) selected: usize,
}

impl Span {
    /// Whether every index of the chunk that is in the array is selected.
    pub(crate) fn has_all(&self) -> bool {
        self.selected == self.extent
    }
}

/// Visits the chunks that have selected elements, and copies these elements.
#[cfg(feature = "alloc")]
pub(crate) trait ChunkRegions: Clone {
    /// Whether no element is selected.
    fn is_empty(&self) -> bool;

    /// Go to the next chunk, or to the first one. After the last chunk this is false,
    /// however often it is called.
    fn advance(&mut self) -> bool;

    /// The present chunk.
    fn spans(&self) -> &[Span];

    /// The parts of the present chunk that have selected elements, if the chunk is itself
    /// divided into chunks of the shape `inner`, as a shard is.
    ///
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if `inner` has another number of
    /// dimensions than the array, or a zero.
    fn inside(&self, inner: &[usize]) -> Result<Self, ChunkError>;

    /// Copies the selected elements from the present chunk, with its strides, to the
    /// buffer of the selection.
    ///
    /// # Errors
    ///
    /// [`ChunkError::UnexpectedLength`] if a buffer ends before the region does.
    fn gather(
        &mut self,
        element_size: usize,
        chunk: (&[u8], &[usize]),
        selected: &mut [u8],
    ) -> Result<(), ChunkError>;

    /// Copies the selected elements from the buffer of the selection to the present
    /// chunk, with its strides.
    ///
    /// # Errors
    ///
    /// [`ChunkError::UnexpectedLength`] if a buffer ends before the region does.
    fn scatter(
        &mut self,
        element_size: usize,
        selected: &[u8],
        chunk: (&mut [u8], &[usize]),
    ) -> Result<(), ChunkError>;
}

/// One dimension of a selection, and of the grid of chunks that it is taken from.
///
/// A position counts the selected indices of the whole selection.
#[derive(Debug, Clone)]
struct Axis {
    slab: HyperslabDim,
    /// The positions that are in the grid.
    first: usize,
    end: usize,
    /// The start of the grid in the array.
    origin: usize,
    /// The extent of the array.
    extent: usize,
    /// The extent of a chunk.
    chunk: usize,
    /// The elements between two positions in the buffer of the selection.
    stride: usize,
    /// The start of the present chunk in the array.
    chunk_start: usize,
    /// The first position in the present chunk.
    position: usize,
}

/// Blocks of a selection along one dimension that have the same length.
#[derive(Debug, Clone, Copy)]
struct Piece {
    position: usize,
    blocks: usize,
    length: usize,
}

impl Axis {
    fn index(&self, position: usize) -> usize {
        let HyperslabDim {
            start,
            stride,
            block,
            ..
        } = self.slab;
        start + position / block * stride + position % block
    }

    /// Go to the chunk that has `position`.
    fn go_to(&mut self, position: usize) -> Span {
        let chunk = (self.index(position) - self.origin) / self.chunk;
        self.position = position;
        self.chunk_start = self.origin + chunk * self.chunk;
        let extent = self.chunk.min(self.extent - self.chunk_start);
        let end = self.slab.elements_before(self.chunk_start + extent);
        Span {
            chunk,
            extent,
            selected: end.min(self.end) - position,
        }
    }

    /// The blocks in the present chunk, of which the first and the last can be cut off.
    fn pieces(&self, selected: usize) -> impl Iterator<Item = Piece> + Clone + use<> {
        let block = self.slab.block;
        let (start, end) = (self.position, self.position + selected);
        let first = (start.next_multiple_of(block)).min(end);
        let last = first + (end - first) / block * block;
        let piece = move |from: usize, to: usize, length: usize| Piece {
            position: from,
            blocks: (to - from) / length.max(1),
            length,
        };
        [
            piece(start, first, first - start),
            piece(first, last, block),
            piece(last, end, end - last),
        ]
        .into_iter()
        .filter(|piece| piece.blocks > 0)
    }
}

/// The chunks of a selection of blocks in each dimension, the last dimension first.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(crate) struct SlabWalk {
    axes: Vec<Axis>,
    /// Those of the present chunk. There are none before the first one.
    spans: Vec<Span>,
    done: bool,
    region: RegionCopy,
}

#[cfg(feature = "alloc")]
impl SlabWalk {
    /// The chunks of an array of `shape` that have elements of `slabs`.
    ///
    /// `slabs` have to be valid for the shape.
    ///
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if `chunks` has another number of
    /// dimensions than the array, or a zero.
    pub(crate) fn new(
        slabs: &[HyperslabDim],
        shape: &[usize],
        chunks: &[usize],
    ) -> Result<Self, ChunkError> {
        check_extents(chunks, shape.len())?;
        let strides = strides(slabs.iter().map(HyperslabDim::num_elements), 'C');
        let axes = slabs
            .iter()
            .zip(strides)
            .zip(shape.iter().zip(chunks))
            .map(|((slab, stride), (&extent, &chunk))| Axis {
                // Blocks without a gap are one, which is copied at once.
                slab: if slab.stride == slab.block {
                    HyperslabDim {
                        count: slab.num_elements().min(1),
                        block: slab.num_elements(),
                        ..*slab
                    }
                } else {
                    *slab
                },
                first: 0,
                end: slab.num_elements(),
                origin: 0,
                extent,
                chunk,
                stride,
                chunk_start: 0,
                position: 0,
            })
            .collect();
        Ok(Self::over(axes))
    }

    fn over(axes: Vec<Axis>) -> Self {
        Self {
            spans: Vec::with_capacity(axes.len()),
            done: axes.iter().any(|axis| axis.first == axis.end),
            axes,
            region: RegionCopy::default(),
        }
    }

    /// Copy each combination of the pieces of the dimensions. `copy` takes the bytes where
    /// one starts in the chunk and in the buffer of the selection.
    fn each_region(
        &mut self,
        element_size: usize,
        chunk_strides: &[usize],
        direct: impl Fn(usize, usize) -> (usize, usize),
        mut copy: impl FnMut(&mut RegionCopy, usize, usize) -> Result<(), ChunkError>,
    ) -> Result<(), ChunkError> {
        let all = || {
            let spans = self.axes.iter().zip(&self.spans);
            spans.map(|(axis, span)| axis.pieces(span.selected))
        };
        let combinations = all().map(Iterator::count).product();
        for combination in 0..combinations {
            let mut rest: usize = combination;
            self.region.start(element_size);
            for ((axis, pieces), &chunk_stride) in self.axes.iter().zip(all()).zip(chunk_strides) {
                let count = pieces.clone().count();
                let piece = pieces.clone().nth(rest % count);
                rest /= count;
                let Some(piece) = piece else { continue };
                let local = axis.index(piece.position) - axis.chunk_start;
                self.region
                    .offset((local, chunk_stride), (piece.position, axis.stride))?;
                for (count, in_chunk, in_selection) in [
                    (piece.blocks, axis.slab.stride, axis.slab.block),
                    (piece.length, 1, 1),
                ] {
                    self.region.push(
                        count,
                        (in_chunk, chunk_stride),
                        (in_selection, axis.stride),
                        &direct,
                    )?;
                }
            }
            let (chunk, selected) = self.region.starts;
            copy(&mut self.region, chunk, selected)?;
        }
        Ok(())
    }
}

#[cfg(feature = "alloc")]
impl ChunkRegions for SlabWalk {
    fn is_empty(&self) -> bool {
        self.axes.iter().any(|axis| axis.first == axis.end)
    }

    fn advance(&mut self) -> bool {
        if self.done {
            return false;
        }
        if self.spans.is_empty() {
            let first = |axis: &mut Axis| axis.go_to(axis.first);
            self.spans.extend(self.axes.iter_mut().map(first));
            // Without dimensions there is one chunk, and no span to say that it was here.
            self.done = self.axes.is_empty();
            return true;
        }
        let dims = self.axes.iter_mut().zip(&mut self.spans);
        let found = dims.rev().any(|(axis, span)| {
            let next = axis.position + span.selected;
            let more = next < axis.end;
            *span = axis.go_to(if more { next } else { axis.first });
            more
        });
        self.done = !found;
        found
    }

    fn spans(&self) -> &[Span] {
        &self.spans
    }

    fn inside(&self, inner: &[usize]) -> Result<Self, ChunkError> {
        check_extents(inner, self.axes.len())?;
        let axes = self
            .axes
            .iter()
            .zip(&self.spans)
            .zip(inner)
            .map(|((axis, span), &chunk)| Axis {
                first: axis.position,
                end: axis.position + span.selected,
                origin: axis.chunk_start,
                chunk,
                ..axis.clone()
            })
            .collect();
        Ok(Self::over(axes))
    }

    fn gather(
        &mut self,
        element_size: usize,
        (chunk, strides): (&[u8], &[usize]),
        selected: &mut [u8],
    ) -> Result<(), ChunkError> {
        self.each_region(
            element_size,
            strides,
            |chunk, selected| (chunk, selected),
            |region, from, to| region.copy((chunk, from), (selected, to)),
        )
    }

    fn scatter(
        &mut self,
        element_size: usize,
        selected: &[u8],
        (chunk, strides): (&mut [u8], &[usize]),
    ) -> Result<(), ChunkError> {
        self.each_region(
            element_size,
            strides,
            |chunk, selected| (selected, chunk),
            |region, to, from| region.copy((selected, from), (chunk, to)),
        )
    }
}

/// The chunks of a list of elements, in the order of the grid.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(crate) struct PointWalk<'a> {
    /// The indices of each element, one after the other.
    coords: &'a [usize],
    /// The extent of the array, the extent of a chunk, and the start of the grid.
    dims: Vec<PointAxis>,
    /// The number of the chunk of each element, and that of the element, sorted.
    order: Rc<[(usize, usize)]>,
    /// The elements of the present chunk in `order`.
    start: usize,
    end: usize,
    spans: Vec<Span>,
}

#[derive(Debug, Clone, Copy)]
struct PointAxis {
    extent: usize,
    chunk: usize,
    origin: usize,
}

#[cfg(feature = "alloc")]
impl<'a> PointWalk<'a> {
    /// The chunks of an array of `shape` with the elements at `coords`, which has an index
    /// for each dimension of each element. They have to be in the array.
    ///
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if `chunks` has another number of
    /// dimensions than the array, or a zero, and [`ChunkError::ChunkSizeOverflow`] if
    /// `usize` cannot count the elements of the array.
    pub(crate) fn new(
        coords: &'a [usize],
        shape: &[usize],
        chunks: &[usize],
    ) -> Result<Self, ChunkError> {
        check_extents(chunks, shape.len())?;
        shape
            .iter()
            .try_fold(1usize, |count, &extent| count.checked_mul(extent))
            .ok_or(ChunkError::ChunkSizeOverflow)?;
        let dims = shape.iter().zip(chunks);
        let dims = dims.map(|(&extent, &chunk)| PointAxis {
            extent,
            chunk,
            origin: 0,
        });
        let points = coords.len().checked_div(shape.len()).unwrap_or(0);
        Self::over(coords, dims.collect(), 0..points)
    }

    fn over(
        coords: &'a [usize],
        dims: Vec<PointAxis>,
        points: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Self, ChunkError> {
        let mut order = Vec::new();
        order
            .try_reserve_exact(points.len())
            .map_err(|_| ChunkError::AllocationFailed)?;
        order.extend(points.map(|point| {
            // At most the number of elements in the array.
            let number =
                dims.iter()
                    .zip(&coords[point * dims.len()..])
                    .fold(0, |number, (dim, &index)| {
                        let grid = (dim.extent - dim.origin).div_ceil(dim.chunk);
                        number * grid + (index - dim.origin) / dim.chunk
                    });
            (number, point)
        }));
        // Elements of a chunk keep their order, so the later one of two is written last.
        order.sort_unstable();
        Ok(Self {
            coords,
            spans: Vec::with_capacity(dims.len()),
            dims,
            order: order.into(),
            start: 0,
            end: 0,
        })
    }

    /// Call `copy` with the first byte of each element of the present chunk in the chunk
    /// and in the buffer of the selection.
    fn each_element(
        &self,
        element_size: usize,
        strides: &[usize],
        mut copy: impl FnMut(usize, usize) -> Option<()>,
    ) -> Result<(), ChunkError> {
        for &(_, point) in &self.order[self.start..self.end] {
            let indices = &self.coords[point * self.dims.len()..];
            let at: usize = self
                .dims
                .iter()
                .zip(&self.spans)
                .zip(indices.iter().zip(strides))
                .map(|((dim, span), (index, stride))| {
                    (index - dim.origin - span.chunk * dim.chunk) * stride
                })
                .sum();
            copy(at * element_size, point * element_size).ok_or(ChunkError::UnexpectedLength)?;
        }
        Ok(())
    }
}

#[cfg(feature = "alloc")]
impl ChunkRegions for PointWalk<'_> {
    fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    fn advance(&mut self) -> bool {
        self.start = self.end;
        self.spans.clear();
        let Some(&(chunk, point)) = self.order.get(self.start) else {
            return false;
        };
        self.end += self.order[self.start..].partition_point(|&(number, _)| number == chunk);
        let indices = &self.coords[point * self.dims.len()..];
        self.spans
            .extend(self.dims.iter().zip(indices).map(|(dim, &index)| {
                let chunk = (index - dim.origin) / dim.chunk;
                Span {
                    chunk,
                    extent: dim.chunk.min(dim.extent - dim.origin - chunk * dim.chunk),
                    selected: 0,
                }
            }));
        true
    }

    fn spans(&self) -> &[Span] {
        &self.spans
    }

    fn inside(&self, inner: &[usize]) -> Result<Self, ChunkError> {
        check_extents(inner, self.dims.len())?;
        let dims = self.dims.iter().zip(&self.spans).zip(inner);
        let dims = dims.map(|((dim, span), &chunk)| PointAxis {
            extent: dim.extent,
            chunk,
            origin: dim.origin + span.chunk * dim.chunk,
        });
        let points = self.order[self.start..self.end].iter();
        Self::over(self.coords, dims.collect(), points.map(|&(_, point)| point))
    }

    fn gather(
        &mut self,
        element_size: usize,
        (chunk, strides): (&[u8], &[usize]),
        selected: &mut [u8],
    ) -> Result<(), ChunkError> {
        self.each_element(element_size, strides, |in_chunk, in_selection| {
            let from = chunk.get(in_chunk..)?.get(..element_size)?;
            let to = selected.get_mut(in_selection..)?.get_mut(..element_size)?;
            to.copy_from_slice(from);
            Some(())
        })
    }

    fn scatter(
        &mut self,
        element_size: usize,
        selected: &[u8],
        (chunk, strides): (&mut [u8], &[usize]),
    ) -> Result<(), ChunkError> {
        self.each_element(element_size, strides, |in_chunk, in_selection| {
            let from = selected.get(in_selection..)?.get(..element_size)?;
            let to = chunk.get_mut(in_chunk..)?.get_mut(..element_size)?;
            to.copy_from_slice(from);
            Some(())
        })
    }
}

/// Checks that a chunk shape has a chunk for every index of an array of `rank`
/// dimensions.
///
/// # Errors
///
/// [`ChunkError::ChunkOutOfBounds`] if it has another number of dimensions, or a
/// zero.
#[cfg(feature = "alloc")]
pub(crate) fn check_extents(chunks: &[usize], rank: usize) -> Result<(), ChunkError> {
    if chunks.len() != rank || chunks.contains(&0) {
        return Err(ChunkError::ChunkOutOfBounds);
    }
    Ok(())
}

/// The order of the elements in the chunks of an array: `'F'` for column-major.
///
/// Only v2 has an order. In v3 a chunk is row-major unless a `transpose` codec says
/// otherwise, whatever `meta.order` is.
#[cfg(feature = "alloc")]
pub(crate) fn chunk_order(meta: &ArrayMetadata) -> char {
    match meta.version {
        ZarrVersion::V2 => meta.order,
        ZarrVersion::V3 => 'C',
    }
}

/// How the elements of a chunk are stored.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub(crate) struct ChunkLayout {
    order: char,
    element_size: usize,
    /// The number of elements in a chunk, with those outside the array.
    elements: usize,
    /// The size of these elements in bytes.
    bytes: usize,
    strides: Vec<usize>,
    /// The strides of the last chunk that was stored without them.
    clipped: Vec<usize>,
}

#[cfg(feature = "alloc")]
impl ChunkLayout {
    /// Chunks of the shape `chunks`, column-major if `order` is `'F'`, and
    /// otherwise row-major.
    ///
    /// # Errors
    ///
    /// [`ChunkError::ChunkSizeOverflow`] if `usize` cannot count its bytes.
    pub(crate) fn new(
        chunks: &[usize],
        order: char,
        element_size: usize,
    ) -> Result<Self, ChunkError> {
        let elements = chunk_elements(chunks)?;
        Ok(Self {
            order,
            element_size,
            elements,
            bytes: elements
                .checked_mul(element_size)
                .ok_or(ChunkError::ChunkSizeOverflow)?,
            strides: strides(chunks.iter().copied(), order),
            clipped: Vec::new(),
        })
    }

    /// The size of an element in bytes.
    pub(crate) fn element_size(&self) -> usize {
        self.element_size
    }

    /// The number of elements in a chunk, with those outside the array.
    pub(crate) fn elements(&self) -> usize {
        self.elements
    }

    /// The size of a chunk, with the elements outside the array.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }

    /// The strides of a chunk that is stored in `len` bytes.
    ///
    /// A chunk at the edge of the array may also have only the elements inside the
    /// array, as those of earlier versions do.
    ///
    /// # Errors
    ///
    /// [`ChunkError::UnexpectedLength`] for any other size.
    pub(crate) fn strides_in(
        &mut self,
        len: usize,
        spans: &[Span],
    ) -> Result<&[usize], ChunkError> {
        if len == self.bytes {
            return Ok(&self.strides);
        }
        // At most the size of a whole chunk, so neither product overflows.
        let extents = spans.iter().map(|span| span.extent);
        if len != extents.clone().product::<usize>() * self.element_size {
            return Err(ChunkError::UnexpectedLength);
        }
        self.clipped = strides(extents, self.order);
        Ok(&self.clipped)
    }
}

/// A chunk for a region that is not written into one from the store.
///
/// It keeps its buffer from one chunk to the next.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub(crate) struct PaddedChunk {
    bytes: usize,
    elements: usize,
    fill_element: Result<Vec<u8>, ChunkError>,
    buffer: Vec<u8>,
}

#[cfg(feature = "alloc")]
impl PaddedChunk {
    pub(crate) fn new(meta: &ArrayMetadata, layout: &ChunkLayout) -> Self {
        Self {
            bytes: layout.bytes,
            elements: layout.elements,
            fill_element: fill_element_bytes(&meta.fill_value, &meta.dtype, layout.element_size),
            buffer: Vec::new(),
        }
    }

    /// A whole chunk that has the fill value where the region of `spans` is not.
    /// Where the region is, it has what a chunk before it had.
    ///
    /// # Errors
    ///
    /// [`ChunkError::AllocationFailed`] if there is no memory for a chunk, and
    /// [`ChunkError::UnsupportedFillValue`] if the region is not all of it.
    pub(crate) fn for_region(&mut self, spans: &[Span]) -> Result<&mut [u8], ChunkError> {
        if self.buffer.len() != self.bytes {
            self.buffer = try_filled_buffer(&[], self.bytes)?;
        }
        if spans.iter().map(|span| span.selected).product::<usize>() != self.elements {
            fill_in_place(
                &mut self.buffer,
                self.fill_element.as_ref().map_err(Clone::clone)?,
            );
        }
        Ok(&mut self.buffer)
    }
}

/// The number of elements that `slabs` select, or `u64::MAX` if there are more.
#[cfg(feature = "alloc")]
pub(crate) fn selected_elements(slabs: &[HyperslabDim]) -> u64 {
    let counts = slabs.iter().map(|slab| slab.num_elements() as u64);
    if counts.clone().any(|count| count == 0) {
        return 0;
    }
    counts.fold(1, u64::saturating_mul)
}

/// The distance in elements between neighbours along each dimension, in a buffer
/// that is column-major if `order` is `'F'`, and otherwise row-major.
///
/// Where a shape has more elements than `usize` counts, they are wrong. Callers
/// check it, or take no element of it.
#[cfg(feature = "alloc")]
pub(crate) fn strides(
    shape: impl DoubleEndedIterator<Item = usize> + ExactSizeIterator,
    order: char,
) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    let mut next = 1usize;
    let mut assign = |(stride, extent): (&mut usize, usize)| {
        *stride = next;
        next = next.saturating_mul(extent);
    };
    if order == 'F' {
        strides.iter_mut().zip(shape).for_each(&mut assign);
    } else {
        strides.iter_mut().zip(shape).rev().for_each(&mut assign);
    }
    strides
}

/// One dimension of a region, with the distances between its elements in bytes.
#[derive(Debug, Clone, Copy)]
struct Dim {
    count: usize,
    from: usize,
    to: usize,
}

/// Copies elements that are at regular distances in two buffers.
///
/// It keeps its working memory from one region to the next.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Default)]
struct RegionCopy {
    element_size: usize,
    /// The first byte of the region in the chunk, and in the buffer of the selection.
    starts: (usize, usize),
    dims: Vec<Dim>,
    position: Vec<usize>,
}

#[cfg(feature = "alloc")]
impl RegionCopy {
    /// Begin with a region of one element at the start of the buffers.
    fn start(&mut self, element_size: usize) {
        self.element_size = element_size;
        self.starts = (0, 0);
        self.dims.clear();
    }

    fn bytes(&self, (count, stride): (usize, usize)) -> Result<usize, ChunkError> {
        count
            .checked_mul(stride)
            .and_then(|elements| elements.checked_mul(self.element_size))
            .ok_or(ChunkError::UnexpectedLength)
    }

    /// Move the region by a count of strides in the chunk, and in the selection.
    fn offset(
        &mut self,
        chunk: (usize, usize),
        selected: (usize, usize),
    ) -> Result<(), ChunkError> {
        let add = |at: usize, bytes: usize| at.checked_add(bytes);
        let chunk = add(self.starts.0, self.bytes(chunk)?);
        let selected = add(self.starts.1, self.bytes(selected)?);
        self.starts = chunk.zip(selected).ok_or(ChunkError::UnexpectedLength)?;
        Ok(())
    }

    /// Repeat the region `count` times, at a distance of a count of strides in the chunk,
    /// and in the selection. `direct` puts the two in the order of the copy.
    ///
    /// Dimensions that follow each other without a gap in both buffers become one.
    fn push(
        &mut self,
        count: usize,
        chunk: (usize, usize),
        selected: (usize, usize),
        direct: impl Fn(usize, usize) -> (usize, usize),
    ) -> Result<(), ChunkError> {
        if count == 1 {
            return Ok(());
        }
        let (from, to) = direct(self.bytes(chunk)?, self.bytes(selected)?);
        match self.dims.last_mut() {
            Some(outer) if outer.from == count * from && outer.to == count * to => {
                *outer = Dim {
                    count: outer.count * count,
                    from,
                    to,
                };
            }
            _ => self.dims.push(Dim { count, from, to }),
        }
        Ok(())
    }

    /// Copies the region of `dims` that starts at the given byte of each buffer.
    fn copy(
        &mut self,
        (from, from_start): (&[u8], usize),
        (to, to_start): (&mut [u8], usize),
    ) -> Result<(), ChunkError> {
        let size = self.element_size;
        if size == 0 {
            return Ok(());
        }
        let from = from.get(from_start..).ok_or(ChunkError::UnexpectedLength)?;
        let to = to.get_mut(to_start..).ok_or(ChunkError::UnexpectedLength)?;
        // The last element is the farthest one, so with it all are inside.
        let end = |distance: fn(&Dim) -> usize| {
            self.dims.iter().try_fold(size, |end, dim| {
                end.checked_add((dim.count - 1).checked_mul(distance(dim))?)
            })
        };
        if end(|dim| dim.from).is_none_or(|end| end > from.len())
            || end(|dim| dim.to).is_none_or(|end| end > to.len())
        {
            return Err(ChunkError::UnexpectedLength);
        }

        let (row, outer) = match self.dims.split_last() {
            Some((&row, outer)) => (row, outer),
            None => {
                to[..size].copy_from_slice(&from[..size]);
                return Ok(());
            }
        };
        let position = &mut self.position;
        if row.from == size && row.to == size {
            let bytes = row.count * size;
            each_row(outer, position, |from_row, to_row| {
                to[to_row..][..bytes].copy_from_slice(&from[from_row..][..bytes]);
            });
        } else {
            match size {
                1 => copy_apart::<1>(row, outer, position, from, to),
                2 => copy_apart::<2>(row, outer, position, from, to),
                4 => copy_apart::<4>(row, outer, position, from, to),
                8 => copy_apart::<8>(row, outer, position, from, to),
                16 => copy_apart::<16>(row, outer, position, from, to),
                _ => each_row(outer, position, |from_row, to_row| {
                    let from = from[from_row..].chunks(row.from);
                    let to = to[to_row..].chunks_mut(row.to);
                    for (to, from) in to.zip(from).take(row.count) {
                        to[..size].copy_from_slice(&from[..size]);
                    }
                }),
            }
        }
        Ok(())
    }
}

/// Copies rows of elements of `N` bytes that are apart from each other in one of
/// the buffers, or in both.
///
/// The size is a constant, so that an element is a load and a store.
#[cfg(feature = "alloc")]
fn copy_apart<const N: usize>(
    row: Dim,
    outer: &[Dim],
    position: &mut Vec<usize>,
    from: &[u8],
    to: &mut [u8],
) {
    each_row(outer, position, |from_row, to_row| {
        let from = from[from_row..].chunks(row.from);
        let to = to[to_row..].chunks_mut(row.to);
        for (to, from) in to.zip(from).take(row.count) {
            to[..N].copy_from_slice(&from[..N]);
        }
    });
}

/// Calls `row` with the first byte of each row in the two buffers. `outer` are the
/// dimensions of the region without the last one, which is the row.
#[cfg(feature = "alloc")]
fn each_row(outer: &[Dim], position: &mut Vec<usize>, mut row: impl FnMut(usize, usize)) {
    position.clear();
    position.resize(outer.len(), 0);
    let (mut from, mut to) = (0, 0);
    loop {
        row(from, to);
        let advanced = outer
            .iter()
            .zip(position.iter_mut())
            .rev()
            .any(|(dim, at)| {
                *at += 1;
                if *at < dim.count {
                    from += dim.from;
                    to += dim.to;
                    return true;
                }
                *at = 0;
                from -= (dim.count - 1) * dim.from;
                to -= (dim.count - 1) * dim.to;
                false
            });
        if !advanced {
            return;
        }
    }
}
