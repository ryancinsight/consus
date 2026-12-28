//! Dataset and attribute read paths for `Hdf5File`.

use super::{Hdf5File, checked_dataset_byte_count, reader};
#[cfg(feature = "alloc")]
use super::{
    chunk_index::{ChunkList, ChunkRecord},
    chunked_read::{ChunkedRead, fill_elements, needs_confirmation, resize},
};
use crate::attribute::Hdf5Attribute;
#[cfg(feature = "alloc")]
use crate::constants::UNDEFINED_ADDRESS;
use crate::dataset::{Hdf5Dataset, StorageLayout};
#[cfg(feature = "alloc")]
use crate::dataset::{layout::DataLayout, pipeline::ChunkBuffers};
use crate::object_header::message_types;
#[cfg(feature = "alloc")]
use crate::object_header::{ObjectHeader, shared::DATASET_MESSAGES};
#[cfg(feature = "alloc")]
use alloc::{format, string::String, vec::Vec};
use consus_core::{Error, Result};
use consus_io::ReadAt;

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// Read the object header of a dataset or a committed datatype.
    #[cfg(feature = "alloc")]
    pub(super) fn dataset_header(&self, address: u64) -> Result<ObjectHeader> {
        reader::read_header_with(&self.source, address, &DATASET_MESSAGES, &self.ctx)
    }
    /// Read dataset metadata from an object header address.
    #[cfg(feature = "alloc")]
    pub fn dataset_at(&self, object_header_address: u64) -> Result<Hdf5Dataset> {
        let header = self.dataset_header(object_header_address)?;
        let mut dataset = reader::read_dataset_metadata(&header, &self.ctx)?;
        dataset.object_header_address = object_header_address;
        Ok(dataset)
    }
    /// Read attributes attached to an object header address.
    ///
    /// [`reader::read_attributes`] says what is read and which errors there are.
    #[cfg(feature = "alloc")]
    pub fn attributes_at(&self, object_header_address: u64) -> Result<Vec<Hdf5Attribute>> {
        let header =
            reader::read_unresolved_header(&self.source, object_header_address, &self.ctx)?;
        reader::read_attributes(&self.source, &header, &self.ctx)
    }
    /// Read raw bytes from a contiguous dataset region.
    #[cfg(feature = "alloc")]
    pub fn read_contiguous_dataset_bytes(
        &self,
        data_address: u64,
        byte_offset: u64,
        buf: &mut [u8],
    ) -> Result<()> {
        reader::read_contiguous_raw(&self.source, data_address, byte_offset, buf)
    }
    /// Read the full raw byte payload of a chunked dataset.
    ///
    /// The layout may have version 3, 4 or 5 and any chunk index of these
    /// versions. A chunk without storage has the fill value of the dataset, or
    /// zeros if it has none.
    #[cfg(feature = "alloc")]
    pub fn read_chunked_dataset_all_bytes(&self, object_header_address: u64) -> Result<Vec<u8>> {
        self.read_chunked_dataset_bytes(object_header_address, None)
    }

    #[cfg(feature = "alloc")]
    fn read_chunked_dataset_bytes(
        &self,
        object_header_address: u64,
        variable_element_size: Option<usize>,
    ) -> Result<Vec<u8>> {
        let header = self.dataset_header(object_header_address)?;
        let registry = consus_compression::DefaultCodecRegistry::new();
        let plan = ChunkedRead::new(&header, &self.ctx, variable_element_size, &registry)?;

        let chunks = self.chunk_list(&plan)?;
        let mut out = plan.output(&chunks)?;
        self.read_chunks(&plan, &chunks, &mut out)?;
        Ok(out)
    }

    /// Walk the index of a chunked dataset.
    #[cfg(feature = "alloc")]
    pub(super) fn chunk_list(&self, plan: &ChunkedRead<'_>) -> Result<ChunkList> {
        let mut block_data = Vec::new();
        let mut index = plan.index()?;
        while let Some(block) = index.next_block()? {
            read_confirmed(&self.source, block.address, block.length, &mut block_data)?;
            index.accept(&block, &block_data)?;
        }
        Ok(index.finish())
    }

    /// Read every chunk into `out`, which is the whole dataset and has the value of
    /// the missing ones.
    #[cfg(feature = "alloc")]
    pub(super) fn read_chunks(
        &self,
        plan: &ChunkedRead<'_>,
        chunks: &ChunkList,
        out: &mut [u8],
    ) -> Result<()> {
        #[cfg(feature = "parallel-io")]
        if plan.is_filtered() {
            return self.read_chunks_in_parallel(plan, &chunks.records, |chunk, data| {
                plan.copy(chunk, data, out)
            });
        }
        // Only one chunk is in memory at a time.
        let mut buffers = ChunkBuffers::default();
        for chunk in &chunks.records {
            if let Some(target) = plan.direct(chunk, out)? {
                self.source.read_at(chunk.address, target)?;
            } else {
                self.read_chunk(plan, chunk, &mut buffers)?;
                plan.copy(chunk, &buffers.data, out)?;
            }
        }
        Ok(())
    }

    /// Read and decode one chunk into `buffers.data`.
    #[cfg(feature = "alloc")]
    fn read_chunk(
        &self,
        plan: &ChunkedRead<'_>,
        chunk: &ChunkRecord,
        buffers: &mut ChunkBuffers,
    ) -> Result<()> {
        let size = plan.stored_size(chunk)?;
        read_confirmed(&self.source, chunk.address, size, &mut buffers.data)?;
        plan.decode(chunk, buffers)
    }

    /// Decode chunks on the Moirai thread pool, and then visit them in order.
    ///
    /// The decoded chunks wait in memory for `visit`. They are taken in batches
    /// of the byte budget, which is one batch for a dataset of whole chunks. A
    /// chunk may be far larger than its part in the dataset.
    ///
    /// The regions of the chunks in the output are disjoint, but the borrow
    /// checker cannot see that for an arbitrary rank, so the copies are serial.
    #[cfg(feature = "parallel-io")]
    fn read_chunks_in_parallel(
        &self,
        plan: &ChunkedRead<'_>,
        chunks: &[ChunkRecord],
        mut visit: impl FnMut(&ChunkRecord, &[u8]) -> Result<()>,
    ) -> Result<()> {
        use moirai::ParallelSlice;

        for batch in chunks.chunks(plan.chunks_within_budget()) {
            let decoded: Vec<Result<Vec<u8>>> = batch.par().map_collect(|chunk| {
                let mut buffers = ChunkBuffers::default();
                self.read_chunk(plan, chunk, &mut buffers)?;
                Ok(buffers.data)
            });
            for (chunk, data) in batch.iter().zip(decoded) {
                visit(chunk, &data?)?;
            }
        }
        Ok(())
    }

    /// Call `visit` with each of `chunks` and its decoded bytes, in order.
    #[cfg(feature = "alloc")]
    pub(super) fn visit_chunks(
        &self,
        plan: &ChunkedRead<'_>,
        chunks: &[ChunkRecord],
        mut visit: impl FnMut(&ChunkRecord, &[u8]) -> Result<()>,
    ) -> Result<()> {
        #[cfg(feature = "parallel-io")]
        if plan.is_filtered() {
            return self.read_chunks_in_parallel(plan, chunks, visit);
        }
        let mut buffers = ChunkBuffers::default();
        for chunk in chunks {
            self.read_chunk(plan, chunk, &mut buffers)?;
            visit(chunk, &buffers.data)?;
        }
        Ok(())
    }

    /// Read the full raw byte payload of a dataset, dispatching on its
    /// storage layout.
    ///
    /// This is the single layout-dispatch point shared by the high-level
    /// format crates (HDMF, NWB, netCDF): contiguous datasets are read directly
    /// from their data address, compact ones from their object header, and chunked
    /// datasets delegate to [`Self::read_chunked_dataset_all_bytes`]. A virtual
    /// layout is [`Error::UnsupportedFeature`].
    ///
    /// A dataset that was created and never written may have no storage. Its
    /// elements have the fill value of the dataset, or are zero if it has none.
    /// A dataset with a null dataspace has no elements, so the result is empty.
    ///
    /// For variable-length element types (`VariableString`, `VarLen`) the
    /// element size is unknown; `variable_element_size` supplies the on-disk
    /// element width when the caller knows it (e.g. the fixed-size VL string
    /// reference layout), and is ignored for fixed-size datatypes.
    ///
    /// ## Errors
    ///
    /// - [`Error::InvalidFormat`] — contiguous dataset has no data address, or a
    ///   compact one has less data than its shape.
    /// - [`Error::UnsupportedFeature`] — virtual layout, raw data in
    ///   external files, or a variable-length element type without
    ///   `variable_element_size`.
    /// - [`Error::ResourceLimit`] — more bytes or elements than the
    ///   [budget](Self::open_with_budget) allows. A contiguous dataset may have
    ///   any size if the file has all its bytes. A chunked dataset may not, since
    ///   a few stored bytes can expand to many.
    /// - Propagates HDF5 I/O and chunk-index errors.
    #[cfg(feature = "alloc")]
    pub fn read_dataset_raw(
        &self,
        dataset: &Hdf5Dataset,
        variable_element_size: Option<usize>,
    ) -> Result<Vec<u8>> {
        if dataset.shape.is_null() {
            return Ok(Vec::new());
        }
        match dataset.layout {
            StorageLayout::Contiguous => {
                let element_size = stored_element_size(dataset, variable_element_size)?;
                let n_bytes = self.contiguous_byte_count(dataset, element_size)?;
                if n_bytes == 0 {
                    return Ok(Vec::new());
                }
                let data_addr = dataset.data_address.ok_or_else(|| Error::InvalidFormat {
                    message: String::from("contiguous dataset has no data address"),
                })?;
                let mut buf = Vec::new();
                resize(&mut buf, n_bytes)?;
                if data_addr == UNDEFINED_ADDRESS {
                    let address = dataset.object_header_address;
                    self.fill_unallocated(address, element_size, &mut buf)?;
                } else {
                    self.read_contiguous_dataset_bytes(data_addr, 0, &mut buf)?;
                }
                Ok(buf)
            }
            StorageLayout::Chunked => self
                .read_chunked_dataset_bytes(dataset.object_header_address, variable_element_size),
            StorageLayout::Compact => {
                let element_size = stored_element_size(dataset, variable_element_size)?;
                self.read_compact(dataset, element_size)
            }
            StorageLayout::Virtual => Err(Error::UnsupportedFeature {
                feature: String::from("virtual dataset layout is not supported"),
            }),
        }
    }

    /// The bytes of a compact dataset, which are in its layout message.
    #[cfg(feature = "alloc")]
    pub(super) fn read_compact(
        &self,
        dataset: &Hdf5Dataset,
        element_size: usize,
    ) -> Result<Vec<u8>> {
        let bytes = checked_dataset_byte_count(&self.ctx, &dataset.shape, element_size)?;
        let header = self.dataset_header(dataset.object_header_address)?;
        let message = reader::find_message(&header, message_types::DATA_LAYOUT)
            .map(|message| DataLayout::parse(message.body()?, &self.ctx))
            .transpose()?;
        let mut data = message
            .and_then(|layout| layout.compact_data)
            .ok_or_else(|| Error::InvalidFormat {
                message: String::from("compact dataset has no data in its object header"),
            })?;
        if data.len() < bytes {
            return Err(Error::InvalidFormat {
                message: format!(
                    "compact dataset of {bytes} bytes has {} in its object header",
                    data.len()
                ),
            });
        }
        data.truncate(bytes);
        Ok(data)
    }

    /// The bytes of a contiguous dataset, which may be allocated.
    ///
    /// The shape in the file is not to be trusted, so the count is within the
    /// budget, or the file has the last of the bytes.
    #[cfg(feature = "alloc")]
    pub(super) fn contiguous_byte_count(
        &self,
        dataset: &Hdf5Dataset,
        element_size: usize,
    ) -> Result<usize> {
        let within_budget = checked_dataset_byte_count(&self.ctx, &dataset.shape, element_size);
        if !matches!(within_budget, Err(Error::ResourceLimit { .. })) {
            return within_budget;
        }
        let bytes = dataset
            .shape
            .current_dims()
            .iter()
            .try_fold(element_size, |bytes, &extent| bytes.checked_mul(extent))
            .ok_or(Error::Overflow)?;
        match dataset.data_address {
            Some(address) if confirm_region(&self.source, address, bytes).is_ok() => Ok(bytes),
            _ => within_budget,
        }
    }

    /// Write the value of a contiguous dataset without storage over zeros.
    #[cfg(feature = "alloc")]
    pub(super) fn fill_unallocated(
        &self,
        object_header_address: u64,
        element_size: usize,
        out: &mut [u8],
    ) -> Result<()> {
        let header = self.dataset_header(object_header_address)?;
        // Without a data address, the data may be in other files.
        if reader::find_message(&header, message_types::EXTERNAL_FILES).is_some() {
            return Err(Error::UnsupportedFeature {
                feature: String::from("dataset with raw data in external files"),
            });
        }
        let value = reader::unallocated_value(&header);
        fill_elements(out, value.as_deref(), element_size)
    }

    /// Read raw bytes at a file address, which counts from the superblock.
    ///
    /// Low-level utility for format parsing code.
    pub fn read_bytes(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.source.read_at(offset, buf)
    }
}

/// The size of an element in the file, which the datatype has or the caller knows.
#[cfg(feature = "alloc")]
fn stored_element_size(
    dataset: &Hdf5Dataset,
    variable_element_size: Option<usize>,
) -> Result<usize> {
    dataset
        .datatype
        .element_size()
        .or(variable_element_size)
        .ok_or_else(|| Error::UnsupportedFeature {
            feature: String::from("read of variable-length elements needs their size"),
        })
}

/// Check that the source has `length` bytes at `address`, by reading the last.
#[cfg(feature = "alloc")]
pub(super) fn confirm_region<R: ReadAt>(source: &R, address: u64, length: usize) -> Result<()> {
    let Some(before_last) = length.checked_sub(1) else {
        return Ok(());
    };
    let last = address
        .checked_add(before_last as u64)
        .ok_or(Error::Overflow)?;
    source.read_at(last, &mut [0])
}

/// Read `length` bytes into `buffer`, replacing its content and reusing its
/// allocation.
///
/// `length` comes from the file and is within the byte budget. A buffer grows
/// past [`UNCONFIRMED_BYTES`](super::chunked_read::UNCONFIRMED_BYTES) only when
/// the source has that many bytes.
#[cfg(feature = "alloc")]
fn read_confirmed<R: ReadAt>(
    source: &R,
    address: u64,
    length: usize,
    buffer: &mut Vec<u8>,
) -> Result<()> {
    if needs_confirmation(length, buffer) {
        confirm_region(source, address, length)?;
    }
    resize(buffer, length)?;
    source.read_at(address, buffer)
}
