//! A read of all elements of a chunked dataset.
//!
//! [`ChunkedRead`] holds what is the same for every chunk: the layout, the grid,
//! the filters with their codecs, and the fill value. It is resolved once from
//! the object header. It does no I/O, so the synchronous and asynchronous
//! readers share it.

use super::{
    chunk_grid::{ChunkGrid, MAX_RANK},
    chunk_index::{ChunkList, ChunkRecord, IndexWalk, Limits},
    reader,
};
use crate::{
    address::ParseContext,
    dataset::{
        chunk::tile,
        layout::ChunkedLayout,
        pipeline::{ChunkBuffers, FilterChain},
    },
    dataspace::max_dims,
    filter::Hdf5FilterPipeline,
    object_header::{ObjectHeader, message_types},
};
use alloc::vec::Vec;
use consus_compression::CompressionRegistry;
use consus_core::{Error, Result, Shape};

/// Bytes that a read may allocate before it knows that the file has them.
pub(crate) const UNCONFIRMED_BYTES: usize = 64 * 1024;

pub(super) struct ChunkedRead<'a> {
    ctx: &'a ParseContext,
    layout: ChunkedLayout,
    grid: ChunkGrid,
    limits: Limits,
    filters: FilterChain<'a>,
    /// Value of an element without storage, or `None` for zeros.
    fill: Option<Vec<u8>>,
    element_size: usize,
    /// Bytes of the dataset.
    bytes: usize,
}

impl<'a> ChunkedRead<'a> {
    /// Resolve the object header of a chunked dataset.
    ///
    /// `variable_element_size` is the size of an element of variable length in
    /// the file, which its datatype does not have.
    pub(super) fn new(
        header: &ObjectHeader,
        ctx: &'a ParseContext,
        variable_element_size: Option<usize>,
        registry: &'a dyn CompressionRegistry,
    ) -> Result<Self> {
        let bytes = |shape: &Shape, size| super::checked_dataset_byte_count(ctx, shape, size);
        Self::resolve(header, ctx, variable_element_size, registry, bytes)
    }

    /// [`Self::new`] for a dataset of any size, of which the caller reads a part or
    /// has the memory for all.
    pub(super) fn for_selection(
        header: &ObjectHeader,
        ctx: &'a ParseContext,
        registry: &'a dyn CompressionRegistry,
    ) -> Result<Self> {
        Self::resolve(header, ctx, None, registry, |shape, size| {
            shape
                .current_dims()
                .iter()
                .try_fold(size, |bytes, &extent| bytes.checked_mul(extent))
                .ok_or(Error::Overflow)
        })
    }

    /// `byte_count` has the bytes of the dataset from its shape and element size.
    fn resolve(
        header: &ObjectHeader,
        ctx: &'a ParseContext,
        variable_element_size: Option<usize>,
        registry: &'a dyn CompressionRegistry,
        byte_count: impl FnOnce(&Shape, usize) -> Result<usize>,
    ) -> Result<Self> {
        let dataset = reader::read_dataset_metadata(header, ctx)?;
        if dataset.layout != crate::dataset::StorageLayout::Chunked || dataset.shape.is_null() {
            return Err(Error::InvalidFormat {
                message: "dataset is not chunked".into(),
            });
        }
        let message = |kind, name| {
            reader::find_message(header, kind).ok_or_else(|| Error::InvalidFormat {
                message: alloc::format!("dataset object header missing {name} message"),
            })
        };
        let layout =
            ChunkedLayout::parse(message(message_types::DATA_LAYOUT, "layout")?.body()?, ctx)?;
        let element_size = dataset
            .datatype
            .element_size()
            .or(variable_element_size)
            .ok_or_else(|| Error::UnsupportedFeature {
                feature: "chunked full read requires fixed-size element datatype".into(),
            })?;
        let bytes = byte_count(&dataset.shape, element_size)?;

        // The dimension after those of the dataset is the size of an element.
        let dims = dataset.shape.current_dims();
        let shape = layout
            .dims
            .iter()
            .take(dims.len())
            .map(|&extent| usize::try_from(extent).map_err(|_| Error::Overflow))
            .collect::<Result<Vec<_>>>()?;
        if layout.dims.len() != dims.len() + 1
            || layout.dims.last().map(|&size| u64::from(size)) != Some(element_size as u64)
        {
            return Err(Error::InvalidFormat {
                message: alloc::format!(
                    "chunk of {:?}, the last of which is the element size, for a dataset of rank \
                     {} with elements of {element_size} bytes",
                    layout.dims,
                    dims.len()
                ),
            });
        }
        let grid = ChunkGrid::new(ctx, &dims, &shape, element_size)?;

        let mut limits: Limits = [Some(1); MAX_RANK];
        let dataspace = message(message_types::DATASPACE, "dataspace")?;
        for ((limit, max), (&current, &extent)) in limits
            .iter_mut()
            .zip(max_dims(dataspace.body()?, ctx.length_size)?)
            .zip(dims.iter().zip(&shape))
        {
            if max.is_some_and(|max| max < current as u64) {
                return Err(Error::InvalidFormat {
                    message: "dataset extent above its maximum".into(),
                });
            }
            *limit = max.map(|max| max.div_ceil(extent as u64));
        }

        let filters = match reader::find_message(header, message_types::FILTER_PIPELINE) {
            Some(message) => FilterChain::new(
                &Hdf5FilterPipeline::parse(message.body()?)?,
                element_size,
                registry,
            )?,
            None => FilterChain::from_ids(&[], element_size, registry)?,
        };
        Ok(Self {
            ctx,
            layout,
            grid,
            limits,
            filters,
            fill: reader::unallocated_value(header),
            element_size,
            bytes,
        })
    }

    /// Start the walk over the chunk index.
    pub(super) fn index(&self) -> Result<IndexWalk<'_>> {
        IndexWalk::new(&self.layout, &self.grid, &self.limits, self.ctx)
    }

    pub(super) fn grid(&self) -> &ChunkGrid {
        &self.grid
    }

    /// Bytes of the dataset, which are within the budget after [`Self::new`].
    pub(super) fn byte_count(&self) -> usize {
        self.bytes
    }

    /// Write the dataset as it is without any chunk over a buffer of zeros.
    ///
    /// The fill value is written only if a chunk is missing.
    pub(super) fn fill_missing(&self, chunks: &ChunkList, out: &mut [u8]) -> Result<()> {
        if chunks.complete {
            return Ok(());
        }
        fill_elements(out, self.fill.as_deref(), self.element_size)
    }

    /// The dataset as it is without any chunk, in a new buffer.
    pub(super) fn output(&self, chunks: &ChunkList) -> Result<Vec<u8>> {
        let mut out = self
            .ctx
            .budget
            .zeroed(self.bytes as u64, "chunked dataset output")?;
        self.fill_missing(chunks, &mut out)?;
        Ok(out)
    }

    /// Whether a write applied no filter to a chunk.
    fn is_plain(&self, chunk: &ChunkRecord) -> bool {
        self.filters.skipped(chunk.mask)
            || (self.layout.partial_unfiltered && self.grid.is_partial(chunk.cell))
    }

    /// Where the bytes of a chunk belong, if they need neither a filter nor a
    /// rearrangement. The part of the chunk past the dataset is not included.
    pub(super) fn direct<'o>(
        &self,
        chunk: &ChunkRecord,
        out: &'o mut [u8],
    ) -> Result<Option<&'o mut [u8]>> {
        if !self.is_plain(chunk) {
            return Ok(None);
        }
        let size = usize::try_from(chunk.size).map_err(|_| Error::Overflow)?;
        let run = self.grid.place(chunk.cell, size)?.single_run();
        Ok(run.map(|run| &mut out[run]))
    }

    /// Bytes of a chunk in the file, checked against the budget.
    pub(super) fn stored_size(&self, chunk: &ChunkRecord) -> Result<usize> {
        self.ctx
            .budget
            .checked_bytes(chunk.size, "chunk on-disk size")
    }

    /// Reverse the filters of the chunk in `buffers`.
    pub(super) fn decode(&self, chunk: &ChunkRecord, buffers: &mut ChunkBuffers) -> Result<()> {
        if self.is_plain(chunk) {
            return Ok(());
        }
        self.filters.decode(chunk.mask, self.grid.bytes, buffers)
    }

    /// Copy a decoded chunk into the dataset.
    pub(super) fn copy(&self, chunk: &ChunkRecord, data: &[u8], out: &mut [u8]) -> Result<()> {
        self.grid.read(chunk.cell, data, out)
    }

    /// Decoded chunks that fit the byte budget together. At least one does.
    #[cfg(feature = "parallel-io")]
    pub(super) fn chunks_within_budget(&self) -> usize {
        (self.ctx.budget.max_alloc_bytes / self.grid.bytes).max(1)
    }

    /// Whether the chunks have filters, so that decoding them takes longer than
    /// moving them.
    #[cfg(feature = "parallel-io")]
    pub(super) fn is_filtered(&self) -> bool {
        !self.filters.is_empty()
    }
}

/// Write the value of elements without storage over a zeroed buffer.
///
/// # Errors
///
/// [`Error::InvalidFormat`] if the fill value is not one element.
pub(super) fn fill_elements(
    out: &mut [u8],
    fill: Option<&[u8]>,
    element_size: usize,
) -> Result<()> {
    if let Some(value) = fill {
        if value.len() != element_size {
            return Err(Error::InvalidFormat {
                message: alloc::format!(
                    "fill value of {} bytes for elements of {element_size} bytes",
                    value.len()
                ),
            });
        }
        tile(out, value);
    }
    Ok(())
}

/// Whether to read the last byte of a region before the region itself.
///
/// `length` comes from the file. The buffer already has the bytes that an
/// earlier read confirmed, and a read of [`UNCONFIRMED_BYTES`] may fail after
/// the allocation. Past both, the last byte shows that the file is long enough.
pub(super) fn needs_confirmation(length: usize, buffer: &Vec<u8>) -> bool {
    length > buffer.capacity().max(UNCONFIRMED_BYTES)
}

/// Set the length of a buffer whose content the next read replaces.
pub(super) fn resize(buffer: &mut Vec<u8>, length: usize) -> Result<()> {
    reserve(buffer, length)?;
    buffer.resize(length, 0);
    Ok(())
}

/// Allocate room for `length` elements in all, or fail without an abort.
pub(super) fn reserve<T>(buffer: &mut Vec<T>, length: usize) -> Result<()> {
    buffer
        .try_reserve_exact(length.saturating_sub(buffer.len()))
        .map_err(|_| Error::ResourceLimit {
            what: "dataset read buffer",
            requested: length as u64,
            limit: buffer.capacity() as u64,
        })
}
