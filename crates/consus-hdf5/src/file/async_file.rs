//! Async HDF5 file reader.
//!
//! Provides [`AsyncHdf5File`], which mirrors the [`super::Hdf5File`] public API
//! over an [`AsyncReadAt`] + [`AsyncLength`] source.
//!
//! ## Design
//!
//! Async pre-fetching: each method issues one or more `await`-ed positioned
//! reads to collect the bytes needed by a structure, then delegates to the
//! existing sync parsers operating on a `MultiRegionBuffer`. Format logic
//! is not duplicated; only the I/O coordination layer is async.
//!
//! ## Invariant
//!
//! Every structure loaded by an async method fits within a finite number of
//! `AsyncReadAt::read_at` calls bounded by the continuation chain depth
//! limit (256 hops).

#![cfg(all(feature = "async", feature = "alloc"))]

use alloc::vec::Vec;

use consus_core::Result;
use moirai_async::io::{AsyncLength, AsyncReadAt};

use crate::address::ParseContext;
use crate::object_header::shared::DATASET_MESSAGES;
use crate::superblock::Superblock;

use super::AddressedSource;
use super::async_reader;
use super::chunked_read::{ChunkedRead, needs_confirmation, resize};
use super::reader;
use crate::dataset::pipeline::ChunkBuffers;
use consus_core::{Error, ParseBudget};

// ---------------------------------------------------------------------------
// AsyncHdf5File
// ---------------------------------------------------------------------------

/// An open HDF5 file for async reading.
///
/// Parameterized over the I/O source to support both file and object-store
/// backends. All read operations are async; format parsing is delegated to
/// the sync parsers via the internal `MultiRegionBuffer` representation.
#[cfg(feature = "async")]
#[cfg(feature = "alloc")]
pub struct AsyncHdf5File<R>
where
    R: moirai_async::io::AsyncReadAt + moirai_async::io::AsyncLength,
{
    /// Underlying I/O source, read at the addresses the file stores.
    source: AddressedSource<R>,
    /// Parsed superblock.
    superblock: Superblock,
    /// Parsing context derived from the superblock.
    ctx: ParseContext,
}

#[cfg(feature = "async")]
#[cfg(feature = "alloc")]
impl<R> AsyncHdf5File<R>
where
    R: AsyncReadAt + AsyncLength,
{
    /// Open an HDF5 file from an async positioned I/O source.
    ///
    /// Reads and parses the superblock, after a user block if the file has one.
    /// Returns an error if the source does not contain a valid HDF5 file.
    ///
    /// Every address that the methods of this type take or return is an HDF5
    /// address, which counts from the superblock.
    pub async fn open(source: R) -> Result<Self> {
        Self::open_with_budget(source, ParseBudget::DEFAULT).await
    }

    /// Open an HDF5 file with other limits on what its metadata may take, as
    /// [`Hdf5File::open_with_budget`](super::Hdf5File::open_with_budget) does.
    pub async fn open_with_budget(source: R, budget: ParseBudget) -> Result<Self> {
        let superblock = async_reader::async_read_superblock(&source).await?;
        let ctx = ParseContext::with_budget(superblock.offset_size, superblock.length_size, budget);
        Ok(Self {
            source: AddressedSource::new(source, superblock.offset),
            superblock,
            ctx,
        })
    }

    /// Access the parsed superblock.
    pub fn superblock(&self) -> &Superblock {
        &self.superblock
    }

    /// Access the underlying I/O source, positioned from its own byte 0.
    ///
    /// Use [`Self::addressed_source`] to read at an address from the file.
    pub fn source(&self) -> &R {
        self.source.get_ref()
    }

    /// Access the I/O source through the addresses that the file stores.
    pub fn addressed_source(&self) -> &AddressedSource<R> {
        &self.source
    }

    /// Access the parsing context derived from the superblock.
    pub fn context(&self) -> &ParseContext {
        &self.ctx
    }

    /// Read and parse the root object header.
    pub async fn root_object_header(&self) -> Result<crate::object_header::ObjectHeader> {
        async_reader::async_read_object_header(
            &self.source,
            self.superblock.root_group_address,
            &self.ctx,
        )
        .await
    }

    /// Classify the root object as Group, Dataset, or NamedDatatype.
    pub async fn root_node_type(&self) -> Result<consus_core::NodeType> {
        self.node_type_at(self.superblock.root_group_address).await
    }

    /// Read raw bytes at a file address, which counts from the superblock.
    pub async fn read_bytes(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        async_reader::read_region(&self.source, offset, len, &self.ctx).await
    }

    /// Classify the object at `address` as Group, Dataset, or NamedDatatype.
    pub async fn node_type_at(&self, address: u64) -> Result<consus_core::NodeType> {
        let header =
            async_reader::async_read_unresolved_header(&self.source, address, &self.ctx).await?;
        Ok(reader::classify_object(&header))
    }

    /// Read the object header of a dataset.
    async fn dataset_header(&self, address: u64) -> Result<crate::object_header::ObjectHeader> {
        async_reader::async_read_header_with(&self.source, address, &DATASET_MESSAGES, &self.ctx)
            .await
    }

    /// Read and resolve dataset metadata from the object header at `object_header_address`.
    pub async fn dataset_at(
        &self,
        object_header_address: u64,
    ) -> Result<crate::dataset::Hdf5Dataset> {
        let header = self.dataset_header(object_header_address).await?;
        let mut dataset = reader::read_dataset_metadata(&header, &self.ctx)?;
        dataset.object_header_address = object_header_address;
        Ok(dataset)
    }

    /// Read all bytes from a chunked dataset.
    ///
    /// The result is that of
    /// [`Hdf5File::read_chunked_dataset_all_bytes`](super::Hdf5File::read_chunked_dataset_all_bytes).
    pub async fn read_chunked_dataset_all_bytes(
        &self,
        object_header_address: u64,
    ) -> Result<Vec<u8>> {
        let header = self.dataset_header(object_header_address).await?;
        let registry = consus_compression::DefaultCodecRegistry::new();
        let plan = ChunkedRead::new(&header, &self.ctx, None, &registry)?;

        let mut buffers = ChunkBuffers::default();
        let mut index = plan.index()?;
        while let Some(block) = index.next_block()? {
            self.read_confirmed(block.address, block.length, &mut buffers.data)
                .await?;
            index.accept(&block, &buffers.data)?;
        }
        let chunks = index.finish();

        let mut out = plan.output(&chunks)?;
        for chunk in &chunks.records {
            if let Some(target) = plan.direct(chunk, &mut out)? {
                self.source
                    .read_at(chunk.address, target)
                    .await
                    .map_err(Error::from)?;
            } else {
                let size = plan.stored_size(chunk)?;
                self.read_confirmed(chunk.address, size, &mut buffers.data)
                    .await?;
                plan.decode(chunk, &mut buffers)?;
                plan.copy(chunk, &buffers.data, &mut out)?;
            }
        }
        Ok(out)
    }

    /// Read `length` bytes into `buffer`, replacing its content and reusing its
    /// allocation. The synchronous reader has the same function.
    async fn read_confirmed(
        &self,
        address: u64,
        length: usize,
        buffer: &mut Vec<u8>,
    ) -> Result<()> {
        if needs_confirmation(length, buffer) {
            let last = address
                .checked_add(length as u64 - 1)
                .ok_or(Error::Overflow)?;
            self.source
                .read_at(last, &mut [0])
                .await
                .map_err(Error::from)?;
        }
        resize(buffer, length)?;
        self.source
            .read_at(address, buffer)
            .await
            .map_err(Error::from)
    }
}
