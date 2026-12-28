//! Reads and writes of a selection of an array that is stored in row-major order,
//! without gaps, from one position.

use crate::{ReadAt, WriteAt};
use alloc::vec::Vec;
use consus_core::{Error, Result, Selection, Shape};

/// Most bytes that one read has for several runs.
const WINDOW: u64 = 256 * 1024;
/// Runs are read together if they are at least this part of the bytes from the first
/// to the last. Copying the others costs less than a system call for each run.
const LEAST_PART: u64 = 32;
/// Most runs that wait for one read.
const MOST_RUNS: usize = 16 * 1024;

/// Where an array of fixed-size elements is in a source or a sink.
#[derive(Debug, Clone, Copy)]
pub struct StoredArray<'a> {
    /// Position of the first element.
    pub position: u64,
    /// Bytes of an element.
    pub element_size: usize,
    /// Extents of the array.
    pub shape: &'a Shape,
}

impl StoredArray<'_> {
    /// Bytes that `selection` has.
    ///
    /// # Errors
    ///
    /// [`Error::SelectionOutOfBounds`] if the selection is not valid for the shape, and
    /// [`Error::Overflow`] if `usize` does not hold the bytes.
    pub fn byte_len(&self, selection: &Selection) -> Result<usize> {
        if !selection.is_valid_for_shape(self.shape) {
            return Err(Error::SelectionOutOfBounds);
        }
        let elements = match selection {
            Selection::All => self
                .shape
                .current_dims()
                .iter()
                .try_fold(usize::from(!self.shape.is_null()), |all, &extent| {
                    all.checked_mul(extent)
                })
                .ok_or(Error::Overflow)?,
            _ => selection.num_elements(self.shape),
        };
        elements
            .checked_mul(self.element_size)
            .ok_or(Error::Overflow)
    }

    /// Read the elements of `selection` into the start of `buf`, and return their
    /// bytes.
    ///
    /// Runs of elements that are near each other are read together, so a column of a
    /// matrix does not take a read for each row.
    ///
    /// # Errors
    ///
    /// Those of [`Self::byte_len`] and of `source`. [`Error::BufferTooSmall`] if `buf`
    /// has less than the bytes of the selection.
    pub fn read<R: ReadAt + ?Sized>(
        &self,
        source: &R,
        selection: &Selection,
        buf: &mut [u8],
    ) -> Result<usize> {
        let buf = self.checked(selection, buf.len()).map(|n| &mut buf[..n])?;
        let mut pending = Pending::default();
        let mut done = 0;
        self.runs(selection, |position, length| {
            if !pending.takes(position, length) {
                pending.read(source, buf)?;
            }
            pending.push(position, done, length);
            done += length;
            Ok(())
        })?;
        pending.read(source, buf)?;
        Ok(done)
    }

    /// Write the elements of `selection` from the start of `data`.
    ///
    /// # Errors
    ///
    /// Those of [`Self::byte_len`] and of `sink`. [`Error::BufferTooSmall`] if `data`
    /// has less than the bytes of the selection. Nothing is written then.
    pub fn write<W: WriteAt + ?Sized>(
        &self,
        sink: &mut W,
        selection: &Selection,
        data: &[u8],
    ) -> Result<()> {
        let mut data = &data[..self.checked(selection, data.len())?];
        self.runs(selection, |position, length| {
            let (run, rest) = data.split_at(length);
            data = rest;
            sink.write_at(position, run)
        })
    }

    fn checked(&self, selection: &Selection, provided: usize) -> Result<usize> {
        let required = self.byte_len(selection)?;
        if provided < required {
            return Err(Error::BufferTooSmall { required, provided });
        }
        Ok(required)
    }

    /// Call `visit` with the position and the bytes of each run.
    fn runs(
        &self,
        selection: &Selection,
        mut visit: impl FnMut(u64, usize) -> Result<()>,
    ) -> Result<()> {
        let size = self.element_size;
        selection.try_for_each_run(self.shape, |first, length| {
            let length = length.checked_mul(size).ok_or(Error::Overflow)?;
            let start = (first as u64)
                .checked_mul(size as u64)
                .and_then(|start| start.checked_add(self.position))
                .filter(|start| start.checked_add(length as u64).is_some())
                .ok_or(Error::Overflow)?;
            visit(start, length)
        })
    }
}

/// Runs with ascending positions within one window.
#[derive(Default)]
struct Pending {
    /// Position in the source, place in the buffer and bytes.
    runs: Vec<(u64, usize, usize)>,
    bytes: u64,
    window: Vec<u8>,
}

impl Pending {
    /// The position of the first byte, and that after the last one.
    fn span(&self) -> Option<(u64, u64)> {
        let (first, ..) = self.runs.first()?;
        let (last, _, length) = self.runs.last()?;
        Some((*first, last + *length as u64))
    }

    fn takes(&self, position: u64, length: usize) -> bool {
        self.span().is_none_or(|(start, end)| {
            position >= end
                && position + length as u64 - start <= WINDOW
                && self.runs.len() < MOST_RUNS
        })
    }

    fn push(&mut self, position: u64, place: usize, length: usize) {
        self.runs.push((position, place, length));
        self.bytes += length as u64;
    }

    fn read<R: ReadAt + ?Sized>(&mut self, source: &R, buf: &mut [u8]) -> Result<()> {
        let Some((start, end)) = self.span() else {
            return Ok(());
        };
        if self.runs.len() > 1 && self.bytes * LEAST_PART >= end - start {
            // The window is not longer than `WINDOW`.
            self.window.resize((end - start) as usize, 0);
            source.read_at(start, &mut self.window)?;
            for &(position, place, length) in &self.runs {
                let from = (position - start) as usize;
                buf[place..][..length].copy_from_slice(&self.window[from..][..length]);
            }
        } else {
            for &(position, place, length) in &self.runs {
                source.read_at(position, &mut buf[place..][..length])?;
            }
        }
        self.runs.clear();
        self.bytes = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
