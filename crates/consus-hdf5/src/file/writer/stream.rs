//! Bounded writes of one contiguous numeric array, in storage order.

use super::dataset::{finish_dataset, payload_len, prepare_dataset};
use super::{
    AttributeSpec, DatasetCreationProps, Hdf5FileBuilder, SubGroupBuilder, WriteState,
    encode_contiguous,
};
use crate::{address::all_ones, constants::UNDEFINED_ADDRESS};
use alloc::{string::String, vec::Vec};
use consus_core::{Error, NumericElement, Result, Shape, encode_elements};
use consus_io::WriteAt;
use core::marker::PhantomData;

const BLOCK_BYTES: usize = 1024 * 1024;

/// Forward-only view of a single dataset. Each write appends values in
/// row-major order. A failed write invalidates the dataset.
pub struct ContiguousWriter<'a, T> {
    sink: &'a mut dyn WriteAt,
    next: u64,
    end: u64,
    failed: bool,
    element: PhantomData<T>,
}

fn wrong_length() -> Error {
    Error::ShapeError {
        message: "incomplete or oversized contiguous dataset".into(),
    }
}

impl<T: NumericElement> ContiguousWriter<'_, T> {
    /// Append numbers as little-endian blocks of at most 1 MiB. The original
    /// storage is borrowed on little-endian hosts.
    ///
    /// # Errors
    /// Fails on excess input, a previous failure, or an underlying write error.
    pub fn write_slice(&mut self, values: &[T]) -> Result<()> {
        if core::mem::replace(&mut self.failed, true)
            || core::mem::size_of_val(values) as u64 > self.end - self.next
        {
            return Err(wrong_length());
        }
        for block in values.chunks(BLOCK_BYTES / size_of::<T>()) {
            let bytes = encode_elements(block);
            self.sink.write_at(self.next, &bytes)?;
            self.next += bytes.len() as u64;
        }
        self.failed = false;
        Ok(())
    }

    /// Gather a strided or generated sequence in one reusable 1 MiB buffer.
    ///
    /// # Errors
    /// As for [`Self::write_slice`].
    pub fn write_iter(&mut self, values: impl IntoIterator<Item = T>) -> Result<()> {
        // On excess input at most one more element than needed is consumed.
        let remaining = (self.end - self.next) / size_of::<T>() as u64;
        let count = (BLOCK_BYTES / size_of::<T>()).min((remaining as usize).saturating_add(1));
        let mut input = values.into_iter();
        let mut block = Vec::with_capacity(count);
        loop {
            block.clear();
            let available = ((self.end - self.next) / size_of::<T>() as u64) as usize;
            block.extend(input.by_ref().take(count.min(available.saturating_add(1))));
            self.write_slice(&block)?;
            if block.len() < count {
                return Ok(());
            }
        }
    }
}

fn stream<T: NumericElement>(
    sink: &mut impl WriteAt,
    state: &mut WriteState,
    dims: &[usize],
    attributes: &[AttributeSpec<'_>],
    produce: impl FnOnce(&mut ContiguousWriter<'_, T>) -> Result<()>,
) -> Result<u64> {
    if !matches!(state.ctx.length_size, 2 | 4 | 8) {
        return Err(Error::InvalidFormat {
            message: "invalid length width".into(),
        });
    }
    let shape = Shape::fixed(dims);
    let attrs: Vec<_> = attributes.iter().map(AttributeSpec::parts).collect();
    let (messages, _) = prepare_dataset(
        state,
        &T::DATATYPE,
        &shape,
        &DatasetCreationProps::default(),
        &attrs,
    )?;
    let bytes = payload_len(&shape, size_of::<T>())? as u64;
    if bytes > all_ones(state.ctx.length_size) {
        return Err(Error::Overflow);
    }
    let start = state.eof.checked_add(7).ok_or(Error::Overflow)? & !7;
    let end = start.checked_add(bytes).ok_or(Error::Overflow)?;
    state.check_end(end)?;
    let mut output = ContiguousWriter {
        sink,
        next: start,
        end,
        failed: false,
        element: PhantomData,
    };
    produce(&mut output)?;
    if output.failed || output.next != end {
        return Err(wrong_length());
    }
    let address = if bytes == 0 {
        UNDEFINED_ADDRESS
    } else {
        state.eof = end;
        start
    };
    let layout = encode_contiguous(address, bytes, &state.ctx);
    finish_dataset(sink, state, messages, layout)
}

impl<W: WriteAt> Hdf5FileBuilder<W> {
    /// Stream one unfiltered, contiguous numeric dataset in row-major order.
    /// Only metadata and bounded conversion buffers are retained by the encoder.
    ///
    /// # Errors
    /// Returns preflight, producer, length or I/O errors. The link is registered
    /// only after success. Discard partial output on failure.
    pub fn add_contiguous_array<T: NumericElement>(
        &mut self,
        name: &str,
        dims: &[usize],
        attributes: &[AttributeSpec<'_>],
        produce: impl FnOnce(&mut ContiguousWriter<'_, T>) -> Result<()>,
    ) -> Result<u64> {
        let address = stream(&mut self.sink, &mut self.state, dims, attributes, produce)?;
        self.root_links.push((String::from(name), address));
        Ok(address)
    }
}

impl<W: WriteAt> SubGroupBuilder<'_, W> {
    /// Stream a numeric array as in [`Hdf5FileBuilder::add_contiguous_array`].
    ///
    /// # Errors
    /// As for [`Hdf5FileBuilder::add_contiguous_array`].
    pub fn add_contiguous_array<T: NumericElement>(
        &mut self,
        name: &str,
        dims: &[usize],
        attributes: &[AttributeSpec<'_>],
        produce: impl FnOnce(&mut ContiguousWriter<'_, T>) -> Result<()>,
    ) -> Result<u64> {
        let address = stream(self.sink, self.state, dims, attributes, produce)?;
        self.child_links.push((String::from(name), address));
        Ok(address)
    }
}
