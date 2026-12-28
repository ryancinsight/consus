use consus_core::{Error, FileWrite, Result, Selection, Shape};
use consus_io::{Length, ReadAt, StoredArray, WriteAt};

use crate::datastructure::{FITS_LOGICAL_RECORD_LEN, FitsDataSpan};
use crate::hdu::{FitsHdu, FitsHduPayload};
use crate::image::FitsImageDescriptor;
use crate::table::{FitsAsciiTableDescriptor, FitsBinaryTableDescriptor};

use super::types::FitsFile;

#[cfg(feature = "alloc")]
impl<IO> FileWrite for FitsFile<IO>
where
    IO: ReadAt + WriteAt + Length,
{
    fn flush(&mut self) -> Result<()> {
        self.io_mut().flush()
    }

    fn create_group(&mut self, path: &str) -> Result<()> {
        if path == "/" {
            return Ok(());
        }

        Err(Error::UnsupportedFeature {
            #[cfg(feature = "alloc")]
            feature: "FITS does not support hierarchical group creation".into(),
        })
    }

    fn write_dataset_raw(&mut self, path: &str, selection: &Selection, data: &[u8]) -> Result<()> {
        let hdu = self.hdu_at_path(path)?.clone();
        write_hdu_payload(self.io_mut(), &hdu, selection, data)
    }
}

#[cfg(feature = "alloc")]
pub(super) fn write_hdu_payload<IO: WriteAt>(
    io: &mut IO,
    hdu: &FitsHdu,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    match hdu.payload() {
        FitsHduPayload::Image(image) => {
            write_image_payload(io, image, hdu.data_span(), selection, data)
        }
        FitsHduPayload::AsciiTable(table) => {
            write_ascii_table_payload(io, table, hdu.data_span(), selection, data)
        }
        FitsHduPayload::BinaryTable(table) => {
            write_binary_table_payload(io, table, hdu.data_span(), selection, data)
        }
    }?;

    if matches!(selection, Selection::All) {
        write_fill(io, hdu.data_span(), hdu.kind().fill_byte())?;
    }
    Ok(())
}

#[cfg(feature = "alloc")]
fn write_image_payload<IO: WriteAt>(
    io: &mut IO,
    image: &FitsImageDescriptor,
    span: FitsDataSpan,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    let logical_len = image.logical_data_len()?;
    match selection {
        Selection::All => {
            if data.len() < logical_len {
                return Err(Error::BufferTooSmall {
                    required: logical_len,
                    provided: data.len(),
                });
            }
            io.write_at(span.offset(), &data[..logical_len])?;
            Ok(())
        }
        _ => image.write_part(io, span, selection, data),
    }
}

#[cfg(feature = "alloc")]
fn write_ascii_table_payload<IO: WriteAt>(
    io: &mut IO,
    table: &FitsAsciiTableDescriptor,
    span: FitsDataSpan,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    write_table_payload(io, table.row_len(), table.rows(), 0, span, selection, data)
}

#[cfg(feature = "alloc")]
fn write_binary_table_payload<IO: WriteAt>(
    io: &mut IO,
    table: &FitsBinaryTableDescriptor,
    span: FitsDataSpan,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    write_table_payload(
        io,
        table.row_len(),
        table.rows(),
        table.heap_size(),
        span,
        selection,
        data,
    )
}

#[cfg(feature = "alloc")]
fn write_table_payload<IO: WriteAt>(
    io: &mut IO,
    row_len: usize,
    rows: usize,
    heap_size: usize,
    span: FitsDataSpan,
    selection: &Selection,
    data: &[u8],
) -> Result<()> {
    let rows_bytes = row_len.checked_mul(rows).ok_or(Error::Overflow)?;
    let logical_len = rows_bytes.checked_add(heap_size).ok_or(Error::Overflow)?;

    match selection {
        Selection::All => {
            if data.len() < logical_len {
                return Err(Error::BufferTooSmall {
                    required: logical_len,
                    provided: data.len(),
                });
            }
            io.write_at(span.offset(), &data[..logical_len])?;
            Ok(())
        }
        Selection::None => Ok(()),
        _ if heap_size != 0 => Err(Error::UnsupportedFeature {
            #[cfg(feature = "alloc")]
            feature: "FITS binary table heap partial write is not implemented".into(),
        }),
        _ => StoredArray {
            position: span.offset(),
            element_size: row_len,
            shape: &Shape::fixed(&[rows]),
        }
        .write(io, selection, data),
    }
}

/// Fill the last data record after the logical payload with `fill`.
#[cfg(feature = "alloc")]
fn write_fill<IO: WriteAt>(io: &mut IO, span: FitsDataSpan, fill: u8) -> Result<()> {
    let padding_len = span.padding_len();
    if padding_len == 0 {
        return Ok(());
    }

    let padding_offset = span
        .offset()
        .checked_add(u64::try_from(span.logical_len()).map_err(|_| Error::Overflow)?)
        .ok_or(Error::Overflow)?;
    // The padding completes one record, so it is always shorter than a record.
    let record = [fill; FITS_LOGICAL_RECORD_LEN];
    io.write_at(padding_offset, &record[..padding_len])
}
