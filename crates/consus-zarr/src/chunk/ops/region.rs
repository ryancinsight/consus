//! What each chunk has of a selection, and the copy of that region between the
//! chunk and the buffer of the selection.
//!
//! A selection takes `count` indices of a dimension, `stride` apart. Those in one
//! chunk follow from two divisions, so a [`ChunkWalk`] visits only the chunks that
//! have a selected element, and a [`RegionCopy`] only those elements. Neither the
//! rest of the array nor the length of the selection adds to the time per chunk.

#[cfg(feature = "alloc")]
use super::{chunk_elements, fill_element_bytes, fill_in_place, try_filled_buffer};
#[cfg(feature = "alloc")]
use crate::chunk::error::ChunkError;
#[cfg(feature = "alloc")]
use crate::chunk::selection::SelectionStep;
#[cfg(feature = "alloc")]
use crate::metadata::{ArrayMetadata, ZarrVersion};
#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};

/// What a chunk has of a selection, along one dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Span {
    /// The position of the chunk in the grid.
    pub(crate) chunk: usize,
    /// The number of indices of the chunk that are in the array.
    pub(crate) extent: usize,
    /// The first selected index, counted from the start of the chunk.
    pub(crate) local: usize,
    /// The first selected index, counted in the selection.
    pub(crate) position: usize,
    /// The number of selected indices in the chunk.
    pub(crate) count: usize,
    /// The distance between selected indices.
    pub(crate) stride: usize,
}

impl Span {
    /// Whether every index of the chunk that is in the array is selected.
    pub(crate) fn has_all(&self) -> bool {
        self.count == self.extent
    }
}

/// One dimension of a selection, and of the grid of chunks that it is taken from.
#[derive(Debug, Clone)]
struct Axis {
    /// The end of the array, counted from the start of the grid.
    end: usize,
    /// The extent of a chunk.
    chunk: usize,
    /// The first selected index, counted from the start of the grid.
    start: usize,
    count: usize,
    stride: usize,
    /// The position of `start` in the selection.
    position: usize,
}

impl Axis {
    /// The part of the chunk that has the selected index number `done`.
    fn span(&self, done: usize) -> Span {
        let index = self.start + done * self.stride;
        let chunk = index / self.chunk;
        let local = index % self.chunk;
        Span {
            chunk,
            extent: (self.end - chunk * self.chunk).min(self.chunk),
            local,
            position: self.position + done,
            count: (self.chunk - local)
                .div_ceil(self.stride)
                .min(self.count - done),
            stride: self.stride,
        }
    }
}

/// Visits the chunks that a selection meets, the last dimension first.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub(crate) struct ChunkWalk {
    axes: Vec<Axis>,
    spans: Vec<Span>,
    progress: Progress,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    Start,
    AtChunk,
    End,
}

#[cfg(feature = "alloc")]
impl ChunkWalk {
    /// The chunks of an array of `shape` that `steps` meet.
    ///
    /// `steps` are from [`Selection::normalized_steps`](crate::chunk::Selection::normalized_steps)
    /// for the same shape, so they are inside the array.
    ///
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if `chunks` has another number of
    /// dimensions than the array, or a zero.
    pub(crate) fn new(
        steps: &[SelectionStep],
        shape: &[usize],
        chunks: &[usize],
    ) -> Result<Self, ChunkError> {
        check_extents(chunks, shape.len())?;
        let axes = steps
            .iter()
            .zip(shape.iter().zip(chunks))
            .map(|(step, (&end, &chunk))| {
                let index =
                    |value| usize::try_from(value).map_err(|_| ChunkError::ChunkOutOfBounds);
                Ok(Axis {
                    end,
                    chunk,
                    start: index(step.start)?,
                    count: index(step.count)?,
                    // One index has no distance to the next one, and any value here.
                    stride: if step.count > 1 {
                        index(step.stride)?
                    } else {
                        1
                    },
                    position: 0,
                })
            })
            .collect::<Result<_, ChunkError>>()?;
        Ok(Self::over(axes))
    }

    fn over(axes: Vec<Axis>) -> Self {
        Self {
            spans: Vec::with_capacity(axes.len()),
            axes,
            progress: Progress::Start,
        }
    }

    /// The parts of the present chunk that the selection meets, if the chunk is
    /// itself divided into chunks of the shape `inner`, as a shard is.
    ///
    /// # Errors
    ///
    /// [`ChunkError::ChunkOutOfBounds`] if `inner` has another number of
    /// dimensions than the array, or a zero.
    pub(crate) fn inside(&self, inner: &[usize]) -> Result<Self, ChunkError> {
        check_extents(inner, self.axes.len())?;
        let axes = self
            .axes
            .iter()
            .zip(&self.spans)
            .zip(inner)
            .map(|((axis, span), &chunk)| Axis {
                end: axis.end - span.chunk * axis.chunk,
                chunk,
                start: span.local,
                count: span.count,
                stride: span.stride,
                position: span.position,
            })
            .collect();
        Ok(Self::over(axes))
    }

    /// The next chunk that the selection meets, with a span for each dimension.
    /// After the last one there is none, however often this is called.
    pub(crate) fn next(&mut self) -> Option<&[Span]> {
        let found = match self.progress {
            Progress::Start => {
                self.spans.extend(self.axes.iter().map(|axis| axis.span(0)));
                self.axes.iter().all(|axis| axis.count > 0)
            }
            Progress::AtChunk => {
                let dims = self.axes.iter().zip(&mut self.spans);
                dims.rev().any(|(axis, span)| {
                    let done = span.position - axis.position + span.count;
                    let more = done < axis.count;
                    *span = axis.span(if more { done } else { 0 });
                    more
                })
            }
            Progress::End => false,
        };
        self.progress = if found {
            Progress::AtChunk
        } else {
            Progress::End
        };
        found.then_some(self.spans.as_slice())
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
        if spans.iter().map(|span| span.count).product::<usize>() != self.elements {
            fill_in_place(
                &mut self.buffer,
                self.fill_element.as_ref().map_err(Clone::clone)?,
            );
        }
        Ok(&mut self.buffer)
    }
}

/// The number of elements that `steps` select, or `u64::MAX` if there are more.
#[cfg(feature = "alloc")]
pub(crate) fn selected_elements(steps: &[SelectionStep]) -> u64 {
    if steps.iter().any(|step| step.count == 0) {
        return 0;
    }
    steps
        .iter()
        .fold(1, |elements, step| elements.saturating_mul(step.count))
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

/// Copies what a chunk has of a selection, from or to the buffer of the selection.
///
/// It keeps its working memory from one chunk to the next.
#[cfg(feature = "alloc")]
#[derive(Debug)]
pub(crate) struct RegionCopy {
    element_size: usize,
    dims: Vec<Dim>,
    position: Vec<usize>,
}

#[cfg(feature = "alloc")]
impl RegionCopy {
    pub(crate) fn new(element_size: usize) -> Self {
        Self {
            element_size,
            dims: Vec::new(),
            position: Vec::new(),
        }
    }

    /// Copies the region from the chunk to the buffer of the selection.
    ///
    /// # Errors
    ///
    /// [`ChunkError::UnexpectedLength`] if a buffer ends before the region does.
    pub(crate) fn gather(
        &mut self,
        spans: &[Span],
        (chunk, chunk_strides): (&[u8], &[usize]),
        (selected, selected_strides): (&mut [u8], &[usize]),
    ) -> Result<(), ChunkError> {
        let (from, to) =
            self.set_dims(spans, chunk_strides, selected_strides, |chunk, selected| {
                (chunk, selected)
            })?;
        self.copy((chunk, from), (selected, to))
    }

    /// Copies the region from the buffer of the selection to the chunk.
    ///
    /// # Errors
    ///
    /// [`ChunkError::UnexpectedLength`] if a buffer ends before the region does.
    pub(crate) fn scatter(
        &mut self,
        spans: &[Span],
        (selected, selected_strides): (&[u8], &[usize]),
        (chunk, chunk_strides): (&mut [u8], &[usize]),
    ) -> Result<(), ChunkError> {
        let (from, to) =
            self.set_dims(spans, chunk_strides, selected_strides, |chunk, selected| {
                (selected, chunk)
            })?;
        self.copy((selected, from), (chunk, to))
    }

    /// Sets the dimensions of the region, and returns where it starts in the two
    /// buffers. `direct` puts what is for the chunk and what is for the selection
    /// in the order of the copy.
    ///
    /// Dimensions that follow each other without a gap in both buffers become one.
    fn set_dims(
        &mut self,
        spans: &[Span],
        chunk_strides: &[usize],
        selected_strides: &[usize],
        direct: impl Fn(usize, usize) -> (usize, usize),
    ) -> Result<(usize, usize), ChunkError> {
        let size = self.element_size;
        let bytes = |elements: usize, stride: usize| {
            elements
                .checked_mul(stride)
                .and_then(|elements| elements.checked_mul(size))
                .ok_or(ChunkError::UnexpectedLength)
        };
        let (mut chunk_start, mut selected_start) = (0usize, 0usize);
        self.dims.clear();
        for ((span, &chunk_stride), &selected_stride) in
            spans.iter().zip(chunk_strides).zip(selected_strides)
        {
            chunk_start = chunk_start
                .checked_add(bytes(span.local, chunk_stride)?)
                .ok_or(ChunkError::UnexpectedLength)?;
            selected_start = selected_start
                .checked_add(bytes(span.position, selected_stride)?)
                .ok_or(ChunkError::UnexpectedLength)?;
            if span.count == 1 {
                continue;
            }
            let (from, to) = direct(
                bytes(span.stride, chunk_stride)?,
                bytes(1, selected_stride)?,
            );
            let count = span.count;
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
        }
        Ok(direct(chunk_start, selected_start))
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
