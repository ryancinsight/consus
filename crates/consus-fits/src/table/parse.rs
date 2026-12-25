//! FITS table parsing helpers.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, Result};

#[cfg(feature = "alloc")]
use crate::header::{FitsHeader, HeaderValue};
#[cfg(feature = "alloc")]
use crate::types::format::{BinaryFormatCode, ascii_field_width};
#[cfg(feature = "alloc")]
use crate::unit::{ByteWidth, ColumnOffset, FitsScaling, FitsTableColumnParts};

#[cfg(feature = "alloc")]
use super::types::{FitsTableColumn, FitsTableDescriptorCore, StringArray};

#[cfg(feature = "alloc")]
pub(super) fn parse_table_core(
    header: &FitsHeader,
    binary: bool,
) -> Result<FitsTableDescriptorCore> {
    let row_len = header.required_count("NAXIS1")?;
    let rows = header.required_count("NAXIS2")?;
    let fields = header.required_count("TFIELDS")?;
    let heap_size = if binary {
        header.optional_count("PCOUNT")?.unwrap_or(0)
    } else {
        0
    };
    // `TFIELDS` is a header card, so it is attacker-chosen: a 20-digit value
    // parses to a `usize` and would size this reservation before a single
    // column was read. The header itself supplies the exact bound — every
    // column requires its own `TFORMn` card (`parse_column` demands one), so a
    // header of `N` cards cannot describe more than `N` columns. A larger
    // `TFIELDS` is malformed, not merely large.
    let available_cards = header.len();
    if fields > available_cards {
        return Err(Error::ResourceLimit {
            what: "FITS TFIELDS column count",
            requested: fields as u64,
            limit: available_cards as u64,
        });
    }
    let mut columns = Vec::with_capacity(fields);
    for index in 1..=fields {
        columns.push(parse_column(header, index, binary)?);
    }
    if binary {
        let mut offset = 0usize;
        for col in &mut columns {
            col.set_col_offset(offset);
            offset = offset
                .checked_add(col.byte_width())
                .ok_or(Error::Overflow)?;
        }
    } else {
        let mut prefix_offset = 0usize;
        for (i, col) in columns.iter_mut().enumerate() {
            let keyword = indexed_keyword("TBCOL", i + 1)?;
            let tbcol_opt = header.optional_count(&keyword)?;
            let col_offset = match tbcol_opt {
                Some(tbcol) if tbcol > 0 => tbcol - 1,
                _ => prefix_offset,
            };
            col.set_col_offset(col_offset);
            prefix_offset = prefix_offset
                .checked_add(col.byte_width())
                .ok_or(Error::Overflow)?;
        }
    }
    Ok(FitsTableDescriptorCore::new(
        row_len, rows, columns, heap_size,
    ))
}

#[cfg(feature = "alloc")]
fn parse_column(header: &FitsHeader, index: usize, binary: bool) -> Result<FitsTableColumn> {
    let format = String::from(header.required_string(&indexed_keyword("TFORM", index)?)?);
    let text = |prefix| -> Result<Option<String>> {
        Ok(header
            .optional_string(&indexed_keyword(prefix, index)?)?
            .map(String::from))
    };
    let width = if binary {
        // `from_binary_tform` derives the width and the datatype.
        0
    } else {
        ascii_field_width(&format)
    };
    let parts = FitsTableColumnParts {
        index,
        name: text("TTYPE")?,
        format,
        datatype: Datatype::FixedString {
            length: width,
            encoding: consus_core::StringEncoding::Ascii,
        },
        byte_width: ByteWidth::new(width),
        column_offset: ColumnOffset::new(0),
        unit: text("TUNIT")?,
        display: text("TDISP")?,
        null_sentinel: header
            .optional_null_text(&indexed_keyword("TNULL", index)?)?
            .map(String::from),
        scaling: FitsScaling::from_header(
            header,
            &indexed_keyword("TSCAL", index)?,
            &indexed_keyword("TZERO", index)?,
        )?,
    };
    if !binary {
        return Ok(FitsTableColumn::from_parts(parts));
    }

    let mut column = FitsTableColumn::from_binary_tform(parts)?;
    if let Some(strings) = parse_string_array(header, index, &column)? {
        column.set_string_array(strings);
    }
    Ok(column)
}

/// The array of strings that `TDIMn` declares inside a binary `rA` field.
///
/// `TDIMn = '(w,n)'` on a character column splits the field into `n` strings
/// of `w` characters (FITS 4.0 section 7.3.2). Each string ends at its own NUL,
/// so the split has to be known before the field is decoded.
///
/// `None` when the column is not a character column, when `TDIMn` is absent or
/// has one axis, and when it does not describe a part of the field.
#[cfg(feature = "alloc")]
fn parse_string_array(
    header: &FitsHeader,
    index: usize,
    column: &FitsTableColumn,
) -> Result<Option<StringArray>> {
    let tform = column.binary_tform()?;
    if tform.code() != BinaryFormatCode::Char {
        return Ok(None);
    }
    let keyword = indexed_keyword("TDIM", index)?;
    let Some(HeaderValue::String(tdim)) =
        header.get_standard(&keyword).and_then(|card| card.value())
    else {
        return Ok(None);
    };
    Ok(StringArray::from_tdim(tdim, tform.repeat()))
}

#[cfg(feature = "alloc")]
pub(super) fn validate_xtension(header: &FitsHeader, expected: &str) -> Result<()> {
    if header.xtension()? == Some(expected) {
        Ok(())
    } else {
        invalid_format("unexpected FITS XTENSION value for table descriptor")
    }
}

#[cfg(feature = "alloc")]
fn indexed_keyword(prefix: &str, index: usize) -> Result<String> {
    if index == 0 {
        return invalid_format("FITS indexed keywords are 1-based");
    }
    Ok(alloc::format!("{prefix}{index}"))
}

#[cfg(feature = "alloc")]
pub(super) fn invalid_format<T>(message: &str) -> Result<T> {
    Err(Error::InvalidFormat {
        #[cfg(feature = "alloc")]
        message: message.into(),
    })
}
