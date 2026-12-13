//! v1/v4 chunk index leaf/record readers and chunk-coordinate decoding for `Hdf5File`.

use super::{ChunkIndexEntry, Hdf5File, checked_v1_chunk_btree_data_size};
use crate::btree::v1::{BTreeV1Header, BTreeV1Type};
#[cfg(feature = "alloc")]
use crate::btree::{BTreeV2Header, btree_v2_record_type, collect_all_btree_v2_records};
#[cfg(feature = "alloc")]
use alloc::string::String;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use byteorder::{ByteOrder, LittleEndian};
use consus_core::{Error, Result};
use consus_io::ReadAt;

impl<R: ReadAt + Sync> Hdf5File<R> {
    #[cfg(feature = "alloc")]
    pub(super) fn read_v1_chunk_btree_leaf_entries(
        &self,
        btree_address: u64,
        rank: usize,
    ) -> Result<Vec<ChunkIndexEntry>> {
        let header = BTreeV1Header::parse(&self.source, btree_address, &self.ctx)?;
        if header.node_type != BTreeV1Type::RawDataChunk {
            return Err(Error::InvalidFormat {
                message: String::from("chunk index B-tree is not a raw-data chunk tree"),
            });
        }
        if header.level != 0 {
            return Err(Error::UnsupportedFeature {
                feature: String::from(
                    "chunked full read currently supports only leaf chunk B-trees",
                ),
            });
        }

        let s = self.ctx.offset_bytes();
        let header_size = 8usize
            .checked_add(s.checked_mul(2).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        let data_size = checked_v1_chunk_btree_data_size(&self.ctx, rank, header.entries_used)?;
        let read_offset = btree_address
            .checked_add(u64::try_from(header_size).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        let mut data = self.ctx.budget.zeroed(
            u64::try_from(data_size).map_err(|_| Error::Overflow)?,
            "HDF5 v1 chunk B-tree records",
        )?;
        self.source.read_at(read_offset, &mut data)?;

        parse_leaf(&self.ctx, &data, rank, &header)
    }

    #[cfg(feature = "alloc")]
    pub(super) fn read_v4_chunk_farray_entries(
        &self,
        address: u64,
        grid: &super::chunk_grid::ChunkGrid<'_>,
    ) -> Result<Vec<ChunkIndexEntry>> {
        let mut head = [0; 28];
        self.source.read_at(
            address,
            &mut head[..12 + self.ctx.offset_bytes() + self.ctx.length_bytes()],
        )?;
        let index = super::fixed_array::FixedArray::header(&self.ctx, &head)?;
        let mut block = self.ctx.budget.zeroed(
            u64::try_from(index.length).map_err(|_| Error::Overflow)?,
            "fixed-array data block",
        )?;
        self.source.read_at(index.address, &mut block)?;
        let entries = index.entries(&self.ctx, &block, &grid.counts)?;
        super::fixed_array::check_extents(&entries, grid, address, index.address)?;
        Ok(entries)
    }

    #[cfg(feature = "alloc")]
    pub(super) fn read_v4_chunk_btree_entries(
        &self,
        address: u64,
        rank: usize,
    ) -> Result<Vec<ChunkIndexEntry>> {
        let header = BTreeV2Header::parse(&self.source, address, &self.ctx)?;
        let records = collect_all_btree_v2_records(&self.source, &header, &self.ctx)?;
        parse_records(&self.ctx, &header, records, rank)
    }
}

#[cfg(feature = "alloc")]
pub(super) fn parse_leaf(
    ctx: &crate::address::ParseContext,
    data: &[u8],
    rank: usize,
    header: &BTreeV1Header,
) -> Result<Vec<ChunkIndexEntry>> {
    let s = ctx.offset_bytes();
    let mut entries = ctx.budget.vec_with_capacity(
        u64::from(header.entries_used),
        "HDF5 v1 chunk B-tree entries",
    )?;
    // Per HDF5 spec §IV.A.2.b (B-tree v1 raw-data chunk leaf node):
    // The node layout is key[0] | addr[0] | key[1] | addr[1] | ... | key[N-1] | addr[N-1] | key[N]
    // where key[i] describes the chunk at addr[i].  Read key first, then address.
    let mut pos = 0;

    for _ in 0..header.entries_used as usize {
        let chunk_size = LittleEndian::read_u32(&data[pos..pos + 4]);
        pos += 4;
        let filter_mask = LittleEndian::read_u32(&data[pos..pos + 4]);
        pos += 4;
        let mut dimension_offsets = ctx.budget.vec_with_capacity(
            u64::try_from(rank).map_err(|_| Error::Overflow)?,
            "HDF5 v1 chunk rank",
        )?;
        for _ in 0..rank {
            dimension_offsets.push(LittleEndian::read_u64(&data[pos..pos + 8]));
            pos += 8;
        }
        pos += 8; // skip the extra +1 terminator dimension

        let chunk_address = ctx.read_offset(&data[pos..pos + s]);
        pos += s;

        entries.push(ChunkIndexEntry {
            dimension_offsets,
            filter_mask,
            chunk_size: Some(chunk_size),
            chunk_address,
        });
    }
    // key[N] (sentinel) is not read; pos lands at its start within `data`.

    Ok(entries)
}

#[cfg(feature = "alloc")]
pub(super) fn parse_records(
    ctx: &crate::address::ParseContext,
    header: &BTreeV2Header,
    records: Vec<crate::btree::v2::BTreeV2Record>,
    rank: usize,
) -> Result<Vec<ChunkIndexEntry>> {
    let offsets = ctx.offset_bytes();
    let length = usize::from(header.record_size);
    let prefix = length
        .checked_sub(rank.checked_mul(8).ok_or(Error::Overflow)?)
        .ok_or(Error::Overflow)?;
    let filtered = match header.record_type {
        btree_v2_record_type::CHUNK_V4_NON_FILTERED if prefix == offsets => false,
        btree_v2_record_type::CHUNK_V4_FILTERED
            if (offsets + 5..=offsets + 12).contains(&prefix) =>
        {
            true
        }
        _ => {
            return Err(Error::InvalidFormat {
                message: "unexpected v4 chunk record type or length".into(),
            });
        }
    };
    records
        .into_iter()
        .map(|record| {
            let data = record.data;
            if data.len() != length {
                return Err(Error::InvalidFormat {
                    message: "unexpected v4 chunk record length".into(),
                });
            }
            let chunk_address = ctx.read_offset(&data);
            let (chunk_size, filter_mask) = if filtered {
                let end = prefix - 4;
                let size = LittleEndian::read_uint(&data[offsets..end], end - offsets);
                (
                    Some(u32::try_from(size).map_err(|_| Error::Overflow)?),
                    LittleEndian::read_u32(&data[end..]),
                )
            } else {
                (None, 0)
            };
            let dimension_offsets = data[prefix..]
                .chunks_exact(8)
                .map(LittleEndian::read_u64)
                .collect();
            Ok(ChunkIndexEntry {
                dimension_offsets,
                filter_mask,
                chunk_size,
                chunk_address,
            })
        })
        .collect()
}
