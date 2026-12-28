//! Selections of `consus-core` on the chunks of an array.

use alloc::{format, vec::Vec};
use consus_core::{Error, HyperslabDim, ParseBudget, Result, Selection, Shape};

use crate::chunk::{
    ChunkError, Selection as Steps, SelectionStep, read_array_with_budget,
    write_array_selection_with_budget,
};
use crate::metadata::ArrayMetadata;
use crate::shard::extract_sharding_config;
use crate::store::Store;

/// The most bytes of a chunk, if the selection does not have more. A few stored bytes can
/// decode to a chunk of any size.
const MOST_CHUNK_BYTES: usize = 1 << 30;

pub(super) fn read<S: Store>(
    store: &S,
    key: &str,
    meta: &ArrayMetadata,
    selection: &Selection,
) -> Result<Vec<u8>> {
    let access = Access::new(meta, selection)?;
    match access.steps(selection) {
        Some(steps) => access.read(store, key, &steps),
        None => {
            let mut data = Vec::new();
            data.try_reserve_exact(access.bytes)
                .map_err(|_| out_of_memory(access.bytes))?;
            data.resize(access.bytes, 0);
            let chunks = match extract_sharding_config(&meta.codecs) {
                Some(shards) => shards.inner_chunk_shape,
                None => meta.chunks.clone(),
            };
            access.each_chunk(selection, &chunks, |region, elements| {
                let chunk = access.read(store, key, region)?;
                for &(_, at, element) in elements {
                    data[element * access.size..][..access.size]
                        .copy_from_slice(&chunk[at * access.size..][..access.size]);
                }
                Ok(())
            })?;
            Ok(data)
        }
    }
}

pub(super) fn write<S: Store>(
    store: &mut S,
    key: &str,
    meta: &ArrayMetadata,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    let access = Access::new(meta, selection)?;
    if data.len() != access.bytes {
        return Err(Error::ShapeError {
            message: format!(
                "the selection has {} bytes, and the data {}",
                access.bytes,
                data.len()
            ),
        });
    }
    if let Some(steps) = access.steps(selection) {
        return access.write(store, key, &steps, data);
    }
    access.each_chunk(selection, &meta.chunks, |region, elements| {
        let mut chunk = access.read(store, key, region)?;
        for &(_, at, element) in elements {
            chunk[at * access.size..][..access.size]
                .copy_from_slice(&data[element * access.size..][..access.size]);
        }
        access.write(store, key, region, &chunk)
    })
}

/// An array with the size of what is selected.
struct Access<'a> {
    meta: &'a ArrayMetadata,
    shape: Shape,
    /// The size of an element.
    size: usize,
    /// The size of the selection.
    bytes: usize,
    budget: ParseBudget,
}

impl<'a> Access<'a> {
    fn new(meta: &'a ArrayMetadata, selection: &Selection) -> Result<Self> {
        let size = meta
            .datatype()
            .and_then(|datatype| datatype.element_size())
            .ok_or_else(|| Error::UnsupportedFeature {
                feature: format!("the Zarr data type {:?}", meta.dtype),
            })?;
        let shape = Shape::fixed(&meta.shape);
        meta.shape
            .iter()
            .try_fold(size, |bytes, &extent| bytes.checked_mul(extent))
            .ok_or(Error::Overflow)?;
        if !selection.is_valid_for_shape(&shape) {
            return Err(Error::SelectionOutOfBounds);
        }
        let bytes = selection
            .num_elements(&shape)
            .checked_mul(size)
            .ok_or(Error::Overflow)?;
        let budget = ParseBudget {
            max_alloc_bytes: bytes.max(MOST_CHUNK_BYTES),
            ..ParseBudget::DEFAULT
        };
        Ok(Self {
            meta,
            shape,
            size,
            bytes,
            budget,
        })
    }

    /// The selection as one step for each dimension, or `None` if it has no such form.
    fn steps(&self, selection: &Selection) -> Option<Vec<SelectionStep>> {
        let whole = || self.meta.shape.iter().map(|&count| step(0, count, 1));
        match selection {
            Selection::All => Some(whole().collect()),
            Selection::Hyperslab(slab) if slab.dims.is_empty() => Some(whole().collect()),
            Selection::Hyperslab(slab) => slab.dims.iter().map(single_step).collect(),
            Selection::None => Some(self.meta.shape.iter().map(|_| step(0, 0, 1)).collect()),
            Selection::Points(_) => None,
        }
    }

    fn read<S: Store>(&self, store: &S, key: &str, steps: &[SelectionStep]) -> Result<Vec<u8>> {
        // The steps of a selection without elements are an error there.
        if self.bytes == 0 {
            return Ok(Vec::new());
        }
        let steps = Steps::from_steps(steps.to_vec());
        read_array_with_budget(store, key, &steps, self.meta, &self.budget).map_err(error)
    }

    fn write<S: Store>(
        &self,
        store: &mut S,
        key: &str,
        steps: &[SelectionStep],
        data: &[u8],
    ) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        let steps = Steps::from_steps(steps.to_vec());
        write_array_selection_with_budget(store, key, &steps, self.meta, data, &self.budget)
            .map_err(error)
    }

    /// Call `visit` once for each chunk of the shape `chunks` that has a selected element,
    /// with the region of the chunk in the array, and for each element the number of the
    /// chunk, its index in the region, and its index in the selection.
    fn each_chunk(
        &self,
        selection: &Selection,
        chunks: &[usize],
        mut visit: impl FnMut(&[SelectionStep], &[(usize, usize, usize)]) -> Result<()>,
    ) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        if chunks.len() != self.meta.shape.len() || chunks.contains(&0) {
            return Err(error(ChunkError::ChunkOutOfBounds));
        }
        let dims = || self.meta.shape.iter().zip(chunks);
        let count = self.bytes / self.size;
        let mut elements: Vec<(usize, usize, usize)> = Vec::new();
        elements
            .try_reserve_exact(count)
            .map_err(|_| out_of_memory(count.saturating_mul(size_of::<[usize; 3]>())))?;
        selection.try_for_each_run(&self.shape, |start, length| {
            for mut index in start..start + length {
                // From the last dimension, which varies fastest. Neither number is larger
                // than that of the elements of the array.
                let (mut chunk, mut chunks_after) = (0, 1);
                let (mut at, mut elements_after) = (0, 1);
                for (&extent, &size) in dims().rev() {
                    let position = index % extent;
                    index /= extent;
                    let number = position / size;
                    chunk += number * chunks_after;
                    chunks_after *= extent.div_ceil(size);
                    at += position % size * elements_after;
                    elements_after *= size.min(extent - number * size);
                }
                elements.push((chunk, at, elements.len()));
            }
            Ok(())
        })?;
        // The last part keeps the order of the selection, so a later value comes later.
        elements.sort_unstable();
        for elements in elements.chunk_by(|a, b| a.0 == b.0) {
            let mut chunk = elements[0].0;
            let mut region: Vec<SelectionStep> = dims()
                .rev()
                .map(|(&extent, &size)| {
                    let grid = extent.div_ceil(size);
                    let start = chunk % grid * size;
                    chunk /= grid;
                    step(start, size.min(extent - start), 1)
                })
                .collect();
            region.reverse();
            visit(&region, elements)?;
        }
        Ok(())
    }
}

fn step(start: usize, count: usize, stride: usize) -> SelectionStep {
    SelectionStep {
        start: start as u64,
        count: count as u64,
        stride: stride as u64,
    }
}

/// The dimension without blocks, or `None` if it has them with gaps between.
fn single_step(dim: &HyperslabDim) -> Option<SelectionStep> {
    let &HyperslabDim {
        start,
        stride,
        count,
        block,
    } = dim;
    if block == 1 {
        Some(step(start, count, stride.max(1)))
    } else if count <= 1 || stride == block {
        Some(step(start, count * block, 1))
    } else {
        None
    }
}

fn out_of_memory(bytes: usize) -> Error {
    Error::CapacityExceeded {
        message: format!("no memory for the {bytes} bytes of the selection"),
    }
}

fn error(error: ChunkError) -> Error {
    match error {
        ChunkError::AllocationFailed => Error::CapacityExceeded {
            message: "no memory for a chunk".into(),
        },
        ChunkError::UnsupportedFillValue(feature) => Error::UnsupportedFeature { feature },
        other => other.into(),
    }
}
