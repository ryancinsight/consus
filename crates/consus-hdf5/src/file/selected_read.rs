//! Reads of a selection of a dataset.

use super::{
    Hdf5File,
    chunk_index::ChunkList,
    chunk_selection::{ChunkSelection, variable_elements},
    chunked_read::{ChunkedRead, resize},
    dataset_io::confirm_region,
};
use crate::{
    constants::UNDEFINED_ADDRESS,
    dataset::{Hdf5Dataset, StorageLayout},
};
use alloc::{string::String, sync::Arc, vec::Vec};
use consus_core::{Error, Result, Selection};
use consus_io::{ReadAt, SliceReader, StoredArray};

/// Most bytes that DEFLATE expands one stored byte to.
const MOST_EXPANSION: u64 = 1032;

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// Read the elements of `selection` into the start of `buf`, and return their
    /// bytes.
    ///
    /// The elements are in the order of the selection, which is row-major for a
    /// hyperslab, and in the byte order of the file. Only the chunks that have
    /// selected elements are read. Elements without storage have the fill value of
    /// the dataset, or are zero.
    ///
    /// The file keeps the chunk index of the last dataset, so a source that changes
    /// while it is open can have other chunks than those that are read.
    ///
    /// `buf` may be larger than the [budget](Self::open_with_budget), which limits one
    /// chunk and the index only, so this reads chunked datasets of any size.
    ///
    /// # Errors
    ///
    /// - [`Error::SelectionOutOfBounds`] if the selection is not valid for the shape.
    /// - [`Error::BufferTooSmall`] if `buf` has less than the bytes of the selection.
    /// - [`Error::UnsupportedFeature`] for elements of variable length, a virtual
    ///   layout, raw data in external files, or a filter that is not available.
    /// - The errors of a malformed or shorter file, and of the source.
    pub fn read_selection_into(
        &self,
        dataset: &Hdf5Dataset,
        selection: &Selection,
        buf: &mut [u8],
    ) -> Result<usize> {
        let array = stored_array(dataset)?;
        let bytes = array.byte_len(selection)?;
        if buf.len() < bytes {
            return Err(Error::BufferTooSmall {
                required: bytes,
                provided: buf.len(),
            });
        }
        let buf = &mut buf[..bytes];
        match dataset.layout {
            StorageLayout::Virtual => {
                return Err(Error::UnsupportedFeature {
                    feature: String::from("virtual dataset layout is not supported"),
                });
            }
            _ if bytes == 0 => {}
            StorageLayout::Contiguous if array.position == UNDEFINED_ADDRESS => {
                buf.fill(0);
                self.fill_unallocated(dataset.object_header_address, array.element_size, buf)?;
            }
            StorageLayout::Contiguous => {
                array.read(&self.source, selection, buf)?;
            }
            StorageLayout::Compact => {
                let data = self.read_compact(dataset, array.element_size)?;
                array.read(&SliceReader::new(&data), selection, buf)?;
            }
            StorageLayout::Chunked => self.read_chunked_selection(dataset, selection, buf)?,
        }
        Ok(bytes)
    }

    /// Read the elements of `selection` into a new buffer, as
    /// [`Self::read_selection_into`] does.
    ///
    /// # Errors
    ///
    /// Those of [`Self::read_selection_into`]. [`Error::ResourceLimit`] if the
    /// selection has more bytes than the [budget](Self::open_with_budget) allows, and
    /// the file does not have as many, or in chunks, less than one for each 1032,
    /// which is the most that DEFLATE compresses. Such a size can be a false one. Very
    /// regular data in Zstandard can be smaller, and [`Self::read_selection_into`] reads
    /// it.
    pub fn read_selection(&self, dataset: &Hdf5Dataset, selection: &Selection) -> Result<Vec<u8>> {
        let array = stored_array(dataset)?;
        let bytes = array.byte_len(selection)?;
        let budget = &self.ctx.budget;
        if bytes > budget.max_alloc_bytes && !self.has_storage_for(dataset, bytes)? {
            return Err(Error::ResourceLimit {
                what: "selection of a dataset with less storage",
                requested: bytes as u64,
                limit: budget.max_alloc_bytes as u64,
            });
        }
        let mut buf = Vec::new();
        resize(&mut buf, bytes)?;
        self.read_selection_into(dataset, selection, &mut buf)?;
        Ok(buf)
    }

    /// Whether the file has the data that `bytes` can come from.
    fn has_storage_for(&self, dataset: &Hdf5Dataset, bytes: usize) -> Result<bool> {
        match dataset.layout {
            StorageLayout::Contiguous => Ok(dataset
                .data_address
                .filter(|&address| address != UNDEFINED_ADDRESS)
                .is_some_and(|address| confirm_region(&self.source, address, bytes).is_ok())),
            StorageLayout::Chunked => {
                let header = self.dataset_header(dataset.object_header_address)?;
                let registry = consus_compression::DefaultCodecRegistry::new();
                let plan = ChunkedRead::for_selection(&header, &self.ctx, &registry)?;
                let list = self.sorted_chunks(dataset.object_header_address, &plan)?;
                let chunks = &list.records;
                // Chunks can state any size, but not more than the file has together.
                let stated = chunks
                    .iter()
                    .fold(0, |all: u64, chunk| all.saturating_add(chunk.size));
                let last = chunks.iter().max_by_key(|chunk| chunk.address);
                let Some(last) = last else {
                    return Ok(false);
                };
                let size = usize::try_from(last.size).map_err(|_| Error::Overflow)?;
                confirm_region(&self.source, last.address, size)?;
                let stored = stated.min(last.address + last.size);
                Ok(stored.saturating_mul(MOST_EXPANSION) >= bytes as u64)
            }
            StorageLayout::Compact | StorageLayout::Virtual => Ok(false),
        }
    }

    /// The chunks of the dataset at `address`, in the order of their cells.
    ///
    /// The last list is kept, since an index can be far larger than what a selection
    /// has, and the next one is often of the same dataset.
    fn sorted_chunks(&self, address: u64, plan: &ChunkedRead<'_>) -> Result<Arc<ChunkList>> {
        #[cfg(feature = "std")]
        let kept = || {
            self.chunks
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        };
        #[cfg(feature = "std")]
        if let Some((of, chunks)) = &*kept()
            && *of == address
        {
            return Ok(Arc::clone(chunks));
        }
        #[cfg(not(feature = "std"))]
        let _ = address;
        let mut chunks = self.chunk_list(plan)?;
        chunks.records.sort_by_key(|chunk| chunk.cell);
        let chunks = Arc::new(chunks);
        #[cfg(feature = "std")]
        {
            *kept() = Some((address, Arc::clone(&chunks)));
        }
        Ok(chunks)
    }

    fn read_chunked_selection(
        &self,
        dataset: &Hdf5Dataset,
        selection: &Selection,
        out: &mut [u8],
    ) -> Result<()> {
        let header = self.dataset_header(dataset.object_header_address)?;
        let registry = consus_compression::DefaultCodecRegistry::new();
        let plan = ChunkedRead::for_selection(&header, &self.ctx, &registry)?;
        let chunks = self.sorted_chunks(dataset.object_header_address, &plan)?;
        if !chunks.complete {
            out.fill(0);
            plan.fill_missing(&chunks, out)?;
        }
        let Some(selected) = ChunkSelection::new(selection, plan.grid())? else {
            return self.read_chunks(&plan, &chunks, out);
        };
        let records = selected.records(plan.grid(), &chunks.records);
        self.visit_chunks(&plan, &records, |chunk, data| {
            selected.copy(plan.grid(), chunk.cell, data, out)
        })
    }
}

/// The dataset as an array from its data address, which only a contiguous one has.
fn stored_array(dataset: &Hdf5Dataset) -> Result<StoredArray<'_>> {
    let element_size = dataset
        .datatype
        .element_size()
        .ok_or_else(variable_elements)?;
    let position = match (dataset.layout, dataset.data_address) {
        (StorageLayout::Contiguous, None) if !dataset.shape.current_dims().contains(&0) => {
            return Err(Error::InvalidFormat {
                message: String::from("contiguous dataset has no data address"),
            });
        }
        (StorageLayout::Contiguous, Some(address)) => address,
        _ => 0,
    };
    Ok(StoredArray {
        position,
        element_size,
        shape: &dataset.shape,
    })
}
