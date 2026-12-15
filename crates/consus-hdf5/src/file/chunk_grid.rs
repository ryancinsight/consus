//! Physical chunk strides and the intersection with the logical dataset.
//!
//! For an axis of extent D and chunk size C, a grid coordinate k < ceil(D/C)
//! gives origin kC < D. Only min(C, D-kC) entries belong to the dataset.
//! [HDF5](https://support.hdfgroup.org/documentation/hdf5/latest/_l_b_dset_layout.html)
//! still stores the full rectangle. The last axis is contiguous in both
//! representations, so one copy per intersecting row suffices in either direction.

use super::{ChunkIndexEntry, checked_element_payload_byte_count};
use crate::{
    address::ParseContext,
    dataset::{
        chunk::{ChunkLocation, edge_chunk_dims},
        parallel::ChunkTask,
    },
};
use alloc::vec::Vec;
use consus_core::{Error, Result};
use core::ops::Range;

pub(super) struct ChunkGrid<'a> {
    dataset: &'a [usize],
    shape: &'a [usize],
    width: usize,
    pub counts: Vec<usize>,
    pub bytes: usize,
}

impl<'a> ChunkGrid<'a> {
    pub fn new(
        ctx: &ParseContext,
        dataset: &'a [usize],
        shape: &'a [usize],
        width: usize,
    ) -> Result<Self> {
        if dataset.len() != shape.len() || shape.contains(&0) || width == 0 {
            return Err(Error::ShapeError {
                message: "invalid chunk rank, extent or element size".into(),
            });
        }
        let bytes = checked_element_payload_byte_count(ctx, shape, width, "full chunk bytes")?;
        let counts = dataset
            .iter()
            .zip(shape)
            .map(|(&d, &c)| d.div_ceil(c))
            .collect();
        Ok(Self {
            dataset,
            shape,
            width,
            counts,
            bytes,
        })
    }

    /// v1 tree keys contain element offsets, v4 keys contain grid coordinates.
    pub fn task(&self, entry: &ChunkIndexEntry, layout_version: u8) -> Result<ChunkTask> {
        if entry.dimension_offsets.len() != self.shape.len() {
            return Err(Error::ShapeError {
                message: "chunk coordinate rank mismatch".into(),
            });
        }
        let mut chunk_coord = Vec::with_capacity(self.shape.len());
        for (axis, &value) in entry.dimension_offsets.iter().enumerate() {
            let mut i = usize::try_from(value).map_err(|_| Error::Overflow)?;
            if layout_version == 3 {
                if !i.is_multiple_of(self.shape[axis]) {
                    return Err(Error::InvalidFormat {
                        message: "unaligned chunk element offset".into(),
                    });
                }
                i /= self.shape[axis];
            }
            if i >= self.counts[axis] {
                return Err(Error::SelectionOutOfBounds);
            }
            chunk_coord.push(i);
        }
        let actual_chunk_dims = self.valid(&chunk_coord);
        let size = match entry.chunk_size {
            Some(size) => u64::from(size),
            None => u64::try_from(self.bytes).map_err(|_| Error::Overflow)?,
        };
        Ok(ChunkTask {
            chunk_coord,
            actual_chunk_dims,
            uncompressed_size: self.bytes,
            location: ChunkLocation {
                address: entry.chunk_address,
                size,
                filter_mask: entry.filter_mask,
            },
        })
    }

    pub fn ambiguous_array(&self, entries: &[ChunkIndexEntry], header: u64) -> Result<bool> {
        let mut changed = false;
        for (i, entry) in entries.iter().enumerate() {
            let task = self.task(entry, 4)?;
            let valid = task.actual_chunk_dims;
            // A shortened axis changes a used stride exactly when at least
            // two rows in its prefix are present.
            let mut multiple = false;
            for (&extent, &size) in valid.iter().zip(self.shape) {
                changed |= multiple && extent < size;
                multiple |= extent > 1;
            }
            let length = u64::try_from(valid.iter().product::<usize>() * self.width)
                .map_err(|_| Error::Overflow)?;
            let next = entry
                .chunk_address
                .checked_next_multiple_of(8)
                .and_then(|v| v.checked_add(length))
                .ok_or(Error::Overflow)?;
            if let Some(other) = entries.get(i + 1) {
                if other.chunk_address != next {
                    return Ok(false);
                }
            } else if next.checked_next_multiple_of(8) != Some(header) {
                return Ok(false);
            }
        }
        Ok(changed)
    }

    pub fn valid(&self, coord: &[usize]) -> Vec<usize> {
        edge_chunk_dims(coord, self.shape, self.dataset)
    }

    pub fn read(
        &self,
        coord: &[usize],
        valid: &[usize],
        chunk: &[u8],
        out: &mut [u8],
    ) -> Result<()> {
        self.rows(coord, valid, chunk.len(), |dataset, source| {
            out[dataset].copy_from_slice(&chunk[source]);
        })
    }

    pub fn write(
        &self,
        coord: &[usize],
        raw: &[u8],
        chunk: &mut [u8],
        fill: Option<&[u8]>,
    ) -> Result<()> {
        let valid = self.valid(coord);
        if valid != self.shape {
            if let Some(value) = fill {
                for slot in chunk.chunks_exact_mut(self.width) {
                    slot.copy_from_slice(value);
                }
            } else {
                chunk.fill(0);
            }
        }
        self.rows(coord, &valid, chunk.len(), |dataset, target| {
            chunk[target].copy_from_slice(&raw[dataset]);
        })
    }

    /// Full payload products are checked before allocation. Every partial
    /// product and every row end below is bounded by its respective payload.
    /// The Cartesian product of an empty prefix contains one row.
    fn rows(
        &self,
        coord: &[usize],
        valid: &[usize],
        length: usize,
        mut copy: impl FnMut(Range<usize>, Range<usize>),
    ) -> Result<()> {
        // Older Consus tree records stored only the intersection. Its exact
        // decoded size identifies that convention. An address-only index
        // always requests a full chunk and must never infer a clipped stride.
        let stored = if length == self.bytes {
            self.shape
        } else if length == valid.iter().product::<usize>() * self.width {
            valid
        } else {
            return Err(Error::InvalidFormat {
                message: "decoded length does not match chunk storage".into(),
            });
        };
        let Some((&last, prefix)) = valid.split_last() else {
            copy(0..self.width, 0..self.width);
            return Ok(());
        };
        let rank = prefix.len();
        let row_bytes = last * self.width;
        let mut local = vec![0; rank];
        loop {
            let (mut dataset, mut chunk) = (0, 0);
            for (i, &p) in local.iter().enumerate() {
                dataset = dataset * self.dataset[i] + coord[i] * self.shape[i] + p;
                chunk = chunk * stored[i] + p;
            }
            let start =
                (dataset * self.dataset[rank] + coord[rank] * self.shape[rank]) * self.width;
            let offset = chunk * stored[rank] * self.width;
            copy(start..start + row_bytes, offset..offset + row_bytes);
            let Some(axis) = (0..rank).rev().find(|&i| local[i] + 1 < prefix[i]) else {
                break;
            };
            local[axis] += 1;
            local[axis + 1..].fill(0);
        }
        Ok(())
    }
}
