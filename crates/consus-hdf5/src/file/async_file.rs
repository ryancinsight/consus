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
use crate::superblock::Superblock;

use super::AddressedSource;
use super::async_reader;
use super::reader;
use crate::btree::v1::{BTreeV1Header, BTreeV1Type};
use crate::btree::v2::{BTreeV2Header, async_collect_all_records};
use crate::file::ChunkIndexEntry;
use consus_core::Error;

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
        let superblock = async_reader::async_read_superblock(&source).await?;
        let ctx = ParseContext::new(superblock.offset_size, superblock.length_size);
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
        let header = self.root_object_header().await?;
        Ok(reader::classify_object(&header))
    }

    /// Read raw bytes at a file address, which counts from the superblock.
    pub async fn read_bytes(&self, offset: u64, len: usize) -> Result<Vec<u8>> {
        async_reader::read_region(&self.source, offset, len, &self.ctx).await
    }

    /// Classify the object at `address` as Group, Dataset, or NamedDatatype.
    pub async fn node_type_at(&self, address: u64) -> Result<consus_core::NodeType> {
        let header =
            async_reader::async_read_object_header(&self.source, address, &self.ctx).await?;
        Ok(reader::classify_object(&header))
    }

    /// Read and resolve dataset metadata from the object header at `object_header_address`.
    pub async fn dataset_at(
        &self,
        object_header_address: u64,
    ) -> Result<crate::dataset::Hdf5Dataset> {
        let header =
            async_reader::async_read_object_header(&self.source, object_header_address, &self.ctx)
                .await?;
        let mut dataset = reader::read_dataset_metadata(&header, &self.ctx)?;
        dataset.object_header_address = object_header_address;
        Ok(dataset)
    }

    /// Read all bytes from a chunked dataset.
    pub async fn read_chunked_dataset_all_bytes(
        &self,
        object_header_address: u64,
    ) -> Result<Vec<u8>> {
        let header =
            async_reader::async_read_object_header(&self.source, object_header_address, &self.ctx)
                .await?;
        let dataset = reader::read_dataset_metadata(&header, &self.ctx)?;

        if dataset.layout != crate::dataset::StorageLayout::Chunked {
            return Err(Error::InvalidFormat {
                message: alloc::string::String::from("dataset is not chunked"),
            });
        }

        let layout_msg =
            reader::find_message(&header, crate::object_header::message_types::DATA_LAYOUT)
                .ok_or_else(|| Error::InvalidFormat {
                    message: alloc::string::String::from(
                        "dataset object header missing layout message",
                    ),
                })?;
        let layout = crate::dataset::layout::DataLayout::parse(&layout_msg.data, &self.ctx)?;

        let chunk_dims_u32 = layout.chunk_dims.ok_or_else(|| Error::InvalidFormat {
            message: alloc::string::String::from("chunked dataset missing chunk dimensions"),
        })?;
        let chunk_dims: Vec<usize> = chunk_dims_u32
            .iter()
            .take(dataset.shape.rank())
            .map(|&d| usize::try_from(d).map_err(|_| Error::Overflow))
            .collect::<Result<Vec<_>>>()?;

        let element_size =
            dataset
                .datatype
                .element_size()
                .ok_or_else(|| Error::UnsupportedFeature {
                    feature: alloc::string::String::from(
                        "chunked full read requires fixed-size element datatype",
                    ),
                })?;
        let dataset_dims = dataset.shape.current_dims();
        let total_bytes =
            super::checked_dataset_byte_count(&self.ctx, &dataset.shape, element_size)?;
        let mut out = self.ctx.budget.zeroed(
            u64::try_from(total_bytes).map_err(|_| Error::Overflow)?,
            "async chunked dataset output",
        )?;

        let fill_value = reader::read_fill_value(&header);
        let filter_ids = dataset.filters;
        let registry = consus_compression::DefaultCodecRegistry::new();

        use crate::dataset::layout::chunk_index_type::{BTREE_V2, FIXED_ARRAY};
        let grid =
            super::chunk_grid::ChunkGrid::new(&self.ctx, &dataset_dims, &chunk_dims, element_size)?;
        let entries = match (
            layout.version,
            layout.chunk_btree_address,
            layout.chunk_index_type,
            layout.chunk_index_address,
        ) {
            (3, Some(address), _, _) => {
                self.async_read_v1_chunk_btree_leaf_entries(address, chunk_dims.len())
                    .await?
            }
            (4, _, Some(FIXED_ARRAY), Some(address)) => {
                let head = async_reader::read_region(
                    &self.source,
                    address,
                    12 + self.ctx.offset_bytes() + self.ctx.length_bytes(),
                    &self.ctx,
                )
                .await?;
                let index = super::fixed_array::FixedArray::header(&self.ctx, &head)?;
                let block =
                    async_reader::read_region(&self.source, index.address, index.length, &self.ctx)
                        .await?;
                let entries = index.entries(&self.ctx, &block, &grid.counts)?;
                super::fixed_array::check_extents(&entries, &grid, address, index.address)?;
                entries
            }
            (4, _, Some(BTREE_V2), Some(address)) => {
                let header = BTreeV2Header::async_parse(&self.source, address, &self.ctx).await?;
                let records = async_collect_all_records(&self.source, &header, &self.ctx).await?;
                super::chunk_read::parse_records(&self.ctx, &header, records, chunk_dims.len())?
            }
            _ => {
                return Err(Error::UnsupportedFeature {
                    feature: "unsupported chunk index".into(),
                });
            }
        };
        if dataset_dims.is_empty() && entries.len() != 1 {
            return Err(Error::InvalidFormat {
                message: "scalar requires exactly one chunk".into(),
            });
        }
        for entry in &entries {
            let task = grid.task(entry, layout.version)?;
            let chunk = crate::dataset::chunk::async_read_chunk_raw(
                &self.source,
                &task.location,
                task.uncompressed_size,
                &filter_ids,
                element_size,
                &registry,
                fill_value.as_deref(),
            )
            .await?;
            grid.read(&task.chunk_coord, &task.actual_chunk_dims, &chunk, &mut out)?;
        }
        Ok(out)
    }

    async fn async_read_v1_chunk_btree_leaf_entries(
        &self,
        btree_address: u64,
        rank: usize,
    ) -> Result<Vec<ChunkIndexEntry>> {
        let header = BTreeV1Header::async_parse(&self.source, btree_address, &self.ctx).await?;
        if header.node_type != BTreeV1Type::RawDataChunk {
            return Err(Error::InvalidFormat {
                message: alloc::string::String::from(
                    "chunk index B-tree is not a raw-data chunk tree",
                ),
            });
        }
        if header.level != 0 {
            return Err(Error::UnsupportedFeature {
                feature: alloc::string::String::from(
                    "chunked full read currently supports only leaf chunk B-trees",
                ),
            });
        }

        let s = self.ctx.offset_bytes();
        let header_size = 8usize
            .checked_add(s.checked_mul(2).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        let data_size =
            super::checked_v1_chunk_btree_data_size(&self.ctx, rank, header.entries_used)?;
        let read_offset = btree_address
            .checked_add(u64::try_from(header_size).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        let mut data = self.ctx.budget.zeroed(
            u64::try_from(data_size).map_err(|_| Error::Overflow)?,
            "HDF5 v1 chunk B-tree records",
        )?;
        self.source
            .read_at(read_offset, &mut data)
            .await
            .map_err(Error::from)?;

        super::chunk_read::parse_leaf(&self.ctx, &data, rank, &header)
    }
}
