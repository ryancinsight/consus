//! A single VL string in a rank-one dataset, using a private heap collection.
use super::{
    SubGroupBuilder, dataset::finish_dataset, encode_contiguous, encode_dataspace_in,
    encode_datatype, write_contiguous_data,
};
use crate::{
    file::Hdf5File,
    heap::{GLOBAL_HEAP_SIGNATURE, resolve_vl_references},
    object_header::message_types,
};
use alloc::{string::String, vec};
use consus_core::{Datatype, Error, NumericElement, Result, Shape};
use consus_io::{ReadAt, WriteAt};

fn invalid(message: &str) -> Error {
    Error::InvalidFormat {
        message: message.into(),
    }
}

impl<W: WriteAt> SubGroupBuilder<'_, W> {
    /// Write a one-element variable-length ASCII string array (HDF5 class 9).
    /// Uses one independent global heap collection and the default 64-bit widths.
    ///
    /// # Errors
    /// Rejects empty, non-ASCII and NUL-containing values, unsupported file
    /// widths and overflowing lengths. Discard the sink on I/O failure.
    pub fn add_variable_ascii(&mut self, name: &str, value: &str) -> Result<u64> {
        if value.is_empty() || !value.is_ascii() || value.contains('\0') {
            return Err(invalid("expected a nonempty ASCII string without NUL"));
        }
        let ctx = self.state.ctx;
        if ctx.offset_bytes() != 8 || ctx.length_bytes() != 8 {
            return Err(Error::UnsupportedFeature {
                feature: "VL writer needs 64-bit offsets and lengths".into(),
            });
        }
        let n = u32::try_from(value.len()).map_err(|_| Error::Overflow)?;
        // Each object starts on an 8-byte boundary. Reserve a final free
        // object (index zero), whose size includes its own header.
        let free = 32 + u64::from(n).next_multiple_of(8);
        let total = (free + 16).max(4096);
        self.state.check_end(
            self.state
                .eof
                .checked_add(total + 32)
                .ok_or(Error::Overflow)?,
        )?;
        let mut heap = vec![0; usize::try_from(total).map_err(|_| Error::Overflow)?];
        heap[..4].copy_from_slice(&GLOBAL_HEAP_SIGNATURE);
        heap[4] = 1;
        heap[8..16].copy_from_slice(&total.to_le_bytes());
        heap[16] = 1;
        heap[24..32].copy_from_slice(&u64::from(n).to_le_bytes());
        heap[32..32 + value.len()].copy_from_slice(value.as_bytes());
        let size_at = usize::try_from(free + 8).map_err(|_| Error::Overflow)?;
        heap[size_at..size_at + 8].copy_from_slice(&(total - free).to_le_bytes());

        // Class 9, version 1, string, null-terminated ASCII, base unsigned byte.
        let mut dtype = vec![0x19, 1, 0, 0, 8, 0, 0, 0];
        dtype.extend(encode_datatype(&u8::DATATYPE)?);
        let messages = vec![
            (message_types::DATATYPE, dtype),
            (
                message_types::DATASPACE,
                encode_dataspace_in(&Shape::fixed(&[1]), &ctx)?,
            ),
        ];
        let address = write_contiguous_data(self.sink, self.state, &heap)?;
        let mut reference = [0u8; 16];
        reference[..4].copy_from_slice(&n.to_le_bytes());
        reference[4..12].copy_from_slice(&address.to_le_bytes());
        reference[12] = 1;
        let data = write_contiguous_data(self.sink, self.state, &reference)?;
        let id = finish_dataset(
            self.sink,
            self.state,
            messages,
            encode_contiguous(data, 16, &ctx),
        )?;
        self.child_links.push((name.into(), id));
        Ok(id)
    }
}

impl<R: ReadAt + Sync> Hdf5File<R> {
    /// Read a single variable-length string from a rank-one array.
    ///
    /// # Errors
    /// Reports wrong shape or type, invalid text, storage and heap errors.
    pub fn read_variable_text(&self, path: &str) -> Result<String> {
        let ds = self.dataset_at(self.open_path(path)?)?;
        if ds.shape.current_dims().as_slice() != [1]
            || !matches!(ds.datatype, Datatype::VariableString { .. })
        {
            return Err(invalid("expected a single variable-length string"));
        }
        let size = self.context().offset_bytes() + 8;
        let raw = self.read_dataset_raw(&ds, Some(size))?;
        if raw.len() != size {
            return Err(invalid("invalid string reference size"));
        }
        let mut strings = resolve_vl_references(self.addressed_source(), &raw, self.context())?;
        let bytes = strings
            .pop()
            .ok_or_else(|| invalid("missing string reference"))?;
        String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::writer::{FileCreationProps, Hdf5FileBuilder};
    use consus_io::MemCursor;

    #[test]
    fn one_string_and_heap_boundary() -> Result<()> {
        let mut builder = Hdf5FileBuilder::new(FileCreationProps::default());
        let mut group = builder.begin_group("strings");
        for invalid in ["", "a\0b", "π"] {
            assert!(group.add_variable_ascii("bad", invalid).is_err());
        }
        for n in [1, 4048, 4049, 8193] {
            group.add_variable_ascii(&alloc::format!("s{n}"), &"x".repeat(n))?;
        }
        group.finish_with_attributes(&[])?;
        let file = Hdf5File::open(MemCursor::from_bytes(builder.finish()?))?;
        for n in [1, 4048, 4049, 8193] {
            assert_eq!(
                file.read_variable_text(&alloc::format!("strings/s{n}"))?,
                "x".repeat(n)
            );
        }
        Ok(())
    }
}
