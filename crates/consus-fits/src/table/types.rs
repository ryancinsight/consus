//! FITS table descriptors and column metadata.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

#[cfg(feature = "alloc")]
use aequitas_runtime::RuntimeQuantity;
#[cfg(feature = "alloc")]
use consus_core::{Datatype, Error, Result, Shape};

#[cfg(feature = "alloc")]
use crate::header::FitsHeader;
#[cfg(feature = "alloc")]
use crate::types::format::{AsciiTform, BinaryTform, tform_to_datatype};
#[cfg(feature = "alloc")]
use crate::unit::{ByteWidth, ColumnOffset, FitsScaling, FitsTableColumnParts, FitsUnit};

#[cfg(feature = "alloc")]
use super::parse::{invalid_format, parse_table_core, validate_xtension};

/// Strings packed into one binary `rA` field: `count` strings of `width` bytes.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StringArray {
    pub(super) width: usize,
    pub(super) count: usize,
}

#[cfg(feature = "alloc")]
impl StringArray {
    /// Split a field of `repeat` characters by the `TDIMn` text `(w,n,..)`.
    pub(super) fn from_tdim(tdim: &str, repeat: usize) -> Option<Self> {
        let mut axes = tdim
            .trim()
            .strip_prefix('(')?
            .strip_suffix(')')?
            .split(',')
            .map(|axis| axis.trim().parse::<usize>().ok());
        let width = axes.next()??;
        // One axis restates the string length and declares no array.
        let mut count = axes.next()??;
        for axis in axes {
            count = count.checked_mul(axis?)?;
        }
        let fits = width.checked_mul(count)? <= repeat;
        (fits && width > 0).then_some(Self { width, count })
    }

    /// Split a field of `repeat` characters by the `rAw` substring width.
    fn from_tform(tform: BinaryTform) -> Option<Self> {
        let width = tform.substring_len()?;
        let count = tform.repeat() / width;
        (count > 1).then_some(Self { width, count })
    }
}

/// FITS table column descriptor.
///
/// This type is the single source of truth for per-column metadata extracted
/// from `TTYPEn`, `TFORMn`, `TUNITn`, and related standard keywords.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct FitsTableColumn {
    index: usize,
    name: Option<String>,
    format: String,
    datatype: Datatype,
    byte_width: ByteWidth,
    col_offset: ColumnOffset,
    unit: FitsUnit,
    display: Option<String>,
    null: Option<String>,
    scaling: FitsScaling,
    // Everything below derives from the fields above, once per column, so that
    // decoding a cell does not parse text again.
    /// `TNULLn` as an integer, when it is one.
    null_integer: Option<i64>,
    /// `format` read as a binary-table and as an ASCII-table `TFORMn`.
    binary_tform: Option<BinaryTform>,
    ascii_tform: Option<AsciiTform>,
    /// The strings inside a character field, from `TDIMn` or `rAw`.
    string_array: Option<StringArray>,
}

#[cfg(feature = "alloc")]
impl FitsTableColumn {
    /// Construct a table column from named parts.
    ///
    /// `byte_width` and `column_offset` have distinct types, and scaling is a
    /// [`FitsScaling`] rather than two adjacent `f64`s, so the historical
    /// positional swaps do not compile.
    ///
    /// ```compile_fail
    /// use consus_fits::{ByteWidth, ColumnOffset};
    /// fn swap(width: ByteWidth, offset: ColumnOffset) {
    ///     let _width: ByteWidth = offset;
    ///     let _offset: ColumnOffset = width;
    /// }
    /// ```
    pub fn from_parts(parts: FitsTableColumnParts) -> Self {
        let binary_tform = BinaryTform::parse(&parts.format).ok();
        Self {
            null_integer: parts
                .null_sentinel
                .as_deref()
                .and_then(|text| text.trim().parse().ok()),
            binary_tform,
            ascii_tform: AsciiTform::parse(&parts.format).ok(),
            string_array: binary_tform.and_then(StringArray::from_tform),
            index: parts.index,
            name: parts.name,
            format: parts.format,
            datatype: parts.datatype,
            byte_width: parts.byte_width,
            col_offset: parts.column_offset,
            unit: parts
                .unit
                .map_or_else(FitsUnit::absent, |text| FitsUnit::parse(&text)),
            display: parts.display,
            null: parts.null_sentinel,
            scaling: parts.scaling,
        }
    }

    /// Construct a binary table column descriptor from a `TFORMn` value.
    ///
    /// Derives `datatype` via [`tform_to_datatype`] and `byte_width` via
    /// [`BinaryTform::byte_width`].
    ///
    /// ## Errors
    ///
    /// Returns `Error::InvalidFormat` if the TFORM string is not a valid
    /// FITS binary table format code.
    pub fn from_binary_tform(parts: FitsTableColumnParts) -> Result<Self> {
        let datatype = tform_to_datatype(&parts.format)?;
        let byte_width = BinaryTform::parse(&parts.format)?.byte_width()?;
        Ok(Self::from_parts(FitsTableColumnParts {
            datatype,
            byte_width: ByteWidth::new(byte_width),
            column_offset: ColumnOffset::new(0),
            ..parts
        }))
    }

    /// Return the 1-based FITS column index.
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Return the optional column name from `TTYPEn`.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Return the FITS column format token from `TFORMn`.
    pub fn format(&self) -> &str {
        &self.format
    }

    /// Return the canonical [`Datatype`] derived from `TFORMn`.
    pub fn datatype(&self) -> &Datatype {
        &self.datatype
    }

    /// Return the per-column byte width derived from `TFORMn`.
    pub const fn byte_width(&self) -> usize {
        self.byte_width.get()
    }

    /// Return the per-column byte offset from the start of the row.
    pub const fn col_offset(&self) -> usize {
        self.col_offset.get()
    }

    /// Set the per-column byte offset. Used during descriptor construction.
    pub(crate) fn set_col_offset(&mut self, offset: usize) {
        self.col_offset = ColumnOffset::new(offset);
    }

    /// Replace the string layout that `TFORMn` implies with that of `TDIMn`.
    pub(super) fn set_string_array(&mut self, strings: StringArray) {
        self.string_array = Some(strings);
    }

    pub(super) const fn string_array(&self) -> Option<StringArray> {
        self.string_array
    }

    /// `TFORMn` as a binary-table format, or the error that explains why not.
    pub(super) fn binary_tform(&self) -> Result<BinaryTform> {
        match self.binary_tform {
            Some(tform) => Ok(tform),
            None => BinaryTform::parse(&self.format),
        }
    }

    /// `TFORMn` as an ASCII-table format, or the error that explains why not.
    pub(super) fn ascii_tform(&self) -> Result<AsciiTform> {
        match self.ascii_tform {
            Some(tform) => Ok(tform),
            None => AsciiTform::parse(&self.format),
        }
    }

    /// Return the optional unit string from `TUNITn`.
    pub fn unit(&self) -> Option<&str> {
        self.unit.source()
    }

    /// Return the parsed `TUNITn`, including an unparsed original string.
    pub const fn parsed_unit(&self) -> &FitsUnit {
        &self.unit
    }

    /// Return the scale and zero.
    pub const fn scaling(&self) -> FitsScaling {
        self.scaling
    }

    /// `TSCAL * stored + TZERO` in the declared unit.
    #[must_use]
    pub const fn to_physical(&self, stored: f64) -> f64 {
        self.scaling.to_physical(stored)
    }

    /// `stored + TZERO` without rounding, for the unsigned-integer convention.
    /// See [`FitsScaling::to_physical_integer`].
    #[must_use]
    pub const fn to_physical_integer(&self, stored: i64) -> Option<i128> {
        self.scaling.to_physical_integer(stored)
    }

    /// The physical value in coherent SI when `TUNITn` parsed.
    #[must_use]
    pub fn to_si(&self, stored: f64) -> Option<RuntimeQuantity<f64>> {
        self.unit.si_quantity(self.to_physical(stored))
    }

    /// Return the optional display format from `TDISPn`.
    pub fn display(&self) -> Option<&str> {
        self.display.as_deref()
    }

    /// Return the text of the optional null sentinel from `TNULLn`.
    ///
    /// In an ASCII table this is the string that marks an undefined field. In a
    /// binary table it is the integer token, see
    /// [`FitsTableColumn::null_integer`].
    pub fn null(&self) -> Option<&str> {
        self.null.as_deref()
    }

    /// Return the `TNULLn` sentinel as an integer, when it is one.
    ///
    /// Binary tables compare it with the stored value of a `B`, `I`, `J`, or
    /// `K` element, before `TSCALn` and `TZEROn` (FITS 4.0 section 7.3.2). An
    /// equal element decodes as [`FitsColumnValue::Undefined`].
    ///
    /// [`FitsColumnValue::Undefined`]: super::FitsColumnValue::Undefined
    pub const fn null_integer(&self) -> Option<i64> {
        self.null_integer
    }

    /// Return the optional scale factor from `TSCALn`.
    pub const fn scale(&self) -> Option<f64> {
        self.scaling.scale_keyword()
    }

    /// Return the optional zero-point offset from `TZEROn`.
    pub const fn zero(&self) -> Option<f64> {
        self.scaling.zero_keyword()
    }
}

/// Common FITS table descriptor state shared by ASCII and binary tables.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub(super) struct FitsTableDescriptorCore {
    row_len: usize,
    rows: usize,
    columns: Vec<FitsTableColumn>,
    heap_size: usize,
}

#[cfg(feature = "alloc")]
impl FitsTableDescriptorCore {
    pub(super) fn new(
        row_len: usize,
        rows: usize,
        columns: Vec<FitsTableColumn>,
        heap_size: usize,
    ) -> Self {
        Self {
            row_len,
            rows,
            columns,
            heap_size,
        }
    }

    fn row_len(&self) -> usize {
        self.row_len
    }

    fn rows(&self) -> usize {
        self.rows
    }

    fn columns(&self) -> &[FitsTableColumn] {
        &self.columns
    }

    fn heap_size(&self) -> usize {
        self.heap_size
    }

    fn shape(&self) -> Shape {
        Shape::fixed(&[self.rows])
    }

    fn logical_data_len(&self) -> Result<usize> {
        self.row_len
            .checked_mul(self.rows)
            .and_then(|rows_bytes| rows_bytes.checked_add(self.heap_size))
            .ok_or(Error::Overflow)
    }

    fn is_empty(&self) -> bool {
        self.rows == 0 && self.heap_size == 0
    }
}

/// FITS ASCII table descriptor.
///
/// ASCII tables are identified by `XTENSION = 'TABLE'`.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct FitsAsciiTableDescriptor {
    core: FitsTableDescriptorCore,
}

#[cfg(feature = "alloc")]
impl FitsAsciiTableDescriptor {
    /// Parse an ASCII table descriptor from a FITS header.
    ///
    /// ## Errors
    ///
    /// Returns `Error::InvalidFormat` when required table keywords are missing
    /// or semantically invalid.
    pub fn from_header(header: &FitsHeader) -> Result<Self> {
        validate_xtension(header, "TABLE")?;
        let core = parse_table_core(header, false)?;
        Ok(Self { core })
    }

    /// Return the row length in bytes.
    pub fn row_len(&self) -> usize {
        self.core.row_len()
    }

    /// Return the number of rows.
    pub fn rows(&self) -> usize {
        self.core.rows()
    }

    /// Return the parsed column descriptors.
    pub fn columns(&self) -> &[FitsTableColumn] {
        self.core.columns()
    }

    /// Return the canonical dataset shape.
    pub fn shape(&self) -> Shape {
        self.core.shape()
    }

    /// Return the logical payload size in bytes.
    pub fn logical_data_len(&self) -> Result<usize> {
        self.core.logical_data_len()
    }

    /// Return whether the table payload is empty.
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }
}

/// FITS binary table descriptor.
///
/// Binary tables are identified by `XTENSION = 'BINTABLE'`.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct FitsBinaryTableDescriptor {
    core: FitsTableDescriptorCore,
}

#[cfg(feature = "alloc")]
impl FitsBinaryTableDescriptor {
    /// Parse a binary table descriptor from a FITS header.
    ///
    /// ## Errors
    ///
    /// Returns `Error::InvalidFormat` when required table keywords are missing,
    /// semantically invalid, or when the sum of per-column byte widths does
    /// not equal `NAXIS1`.
    pub fn from_header(header: &FitsHeader) -> Result<Self> {
        validate_xtension(header, "BINTABLE")?;
        let core = parse_table_core(header, true)?;
        let naxis1 = core.row_len();
        let computed_row_len: usize = core.columns().iter().map(|c| c.byte_width()).sum();
        if computed_row_len != naxis1 {
            return invalid_format("FITS BINTABLE column byte widths do not sum to NAXIS1");
        }
        Ok(Self { core })
    }

    /// Return the row length in bytes.
    pub fn row_len(&self) -> usize {
        self.core.row_len()
    }

    /// Return the number of rows.
    pub fn rows(&self) -> usize {
        self.core.rows()
    }

    /// Return the parsed column descriptors.
    pub fn columns(&self) -> &[FitsTableColumn] {
        self.core.columns()
    }

    /// Return the canonical dataset shape.
    pub fn shape(&self) -> Shape {
        self.core.shape()
    }

    /// Return the binary-table heap size in bytes from `PCOUNT`.
    pub fn heap_size(&self) -> usize {
        self.core.heap_size()
    }

    /// Return the logical payload size in bytes, including any heap.
    pub fn logical_data_len(&self) -> Result<usize> {
        self.core.logical_data_len()
    }

    /// Return whether the table payload is empty.
    pub fn is_empty(&self) -> bool {
        self.core.is_empty()
    }
}

/// Unified FITS table descriptor.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub enum FitsTableDescriptor {
    /// ASCII table extension descriptor.
    Ascii(FitsAsciiTableDescriptor),
    /// Binary table extension descriptor.
    Binary(FitsBinaryTableDescriptor),
}

#[cfg(feature = "alloc")]
impl FitsTableDescriptor {
    /// Parse a table descriptor from a FITS header by inspecting `XTENSION`.
    pub fn from_header(header: &FitsHeader) -> Result<Self> {
        match header.required_string("XTENSION")? {
            "TABLE" => FitsAsciiTableDescriptor::from_header(header).map(Self::Ascii),
            "BINTABLE" => FitsBinaryTableDescriptor::from_header(header).map(Self::Binary),
            _ => invalid_format("unsupported FITS table XTENSION value"),
        }
    }

    /// Return the row length in bytes.
    pub fn row_len(&self) -> usize {
        match self {
            Self::Ascii(value) => value.row_len(),
            Self::Binary(value) => value.row_len(),
        }
    }

    /// Return the number of rows.
    pub fn rows(&self) -> usize {
        match self {
            Self::Ascii(value) => value.rows(),
            Self::Binary(value) => value.rows(),
        }
    }

    /// Return the parsed column descriptors.
    pub fn columns(&self) -> &[FitsTableColumn] {
        match self {
            Self::Ascii(value) => value.columns(),
            Self::Binary(value) => value.columns(),
        }
    }

    /// Return the canonical dataset shape.
    pub fn shape(&self) -> Shape {
        match self {
            Self::Ascii(value) => value.shape(),
            Self::Binary(value) => value.shape(),
        }
    }

    /// Return the logical payload size in bytes.
    pub fn logical_data_len(&self) -> Result<usize> {
        match self {
            Self::Ascii(value) => value.logical_data_len(),
            Self::Binary(value) => value.logical_data_len(),
        }
    }

    /// Return whether this is an ASCII table descriptor.
    pub fn is_ascii(&self) -> bool {
        matches!(self, Self::Ascii(_))
    }

    /// Return whether this is a binary table descriptor.
    pub fn is_binary(&self) -> bool {
        matches!(self, Self::Binary(_))
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use alloc::vec::Vec;
    use consus_core::test_support::assert_rejects;

    use super::*;
    use crate::datastructure::FitsBlockAlignment;
    use crate::file::types::parse_extension_header_bytes;

    fn card(text: &str) -> [u8; 80] {
        assert!(text.len() <= 80);
        let mut raw = [b' '; 80];
        raw[..text.len()].copy_from_slice(text.as_bytes());
        raw
    }

    fn header_bytes(cards: &[&str]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for text in cards {
            bytes.extend_from_slice(&card(text));
        }
        let padded_len = FitsBlockAlignment::padded_len(bytes.len());
        bytes.resize(padded_len, b' ');
        bytes
    }

    /// A hostile `TFIELDS` must not size the column reservation.
    ///
    /// The value is a header card, so a 20-digit integer parses to a `usize`
    /// and reached `Vec::with_capacity` before a single `TFORMn` card was
    /// read. `FitsTableColumn` is on the order of 200 bytes, so this is an
    /// allocator abort for large values and a capacity-overflow panic for
    /// `usize::MAX`-scale ones. The header's own card count is the exact
    /// bound: every column needs a `TFORMn` card of its own.
    #[test]
    fn hostile_tfields_is_rejected_against_the_card_count() {
        let bytes = header_bytes(&[
            "XTENSION= 'TABLE   '",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 24",
            "NAXIS2  = 3",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            // 13 cards in this header; 2^62 columns are not describable by it.
            "TFIELDS = 4611686018427387904",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let err = FitsAsciiTableDescriptor::from_header(&header)
            .expect_err("a TFIELDS beyond the card count must be rejected");
        assert!(
            matches!(
                err,
                Error::ResourceLimit {
                    what: "FITS TFIELDS column count",
                    ..
                }
            ),
            "expected a ResourceLimit naming the violated invariant, got {err:?}"
        );
    }

    /// The card-count bound admits every honest table.
    ///
    /// A real header always carries more cards than columns, so the bound
    /// rejects hostile counts without constraining legitimate data.
    #[test]
    fn tfields_within_the_card_count_still_parses() {
        let bytes = header_bytes(&[
            "XTENSION= 'TABLE   '",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 24",
            "NAXIS2  = 3",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 2",
            "TTYPE1  = 'NAME    '",
            "TFORM1  = 'A8      '",
            "TTYPE2  = 'VALUE   '",
            "TFORM2  = 'E16.7   '",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsAsciiTableDescriptor::from_header(&header)
            .expect("an honest two-column table must parse");
        assert_eq!(descriptor.columns().len(), 2);
    }

    #[test]
    fn parses_ascii_table_descriptor() {
        let bytes = header_bytes(&[
            "XTENSION= 'TABLE   '",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 24",
            "NAXIS2  = 3",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 2",
            "TTYPE1  = 'NAME    '",
            "TFORM1  = 'A8      '",
            "TTYPE2  = 'VALUE   '",
            "TFORM2  = 'E16.7   '",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsAsciiTableDescriptor::from_header(&header).unwrap();

        assert_eq!(descriptor.row_len(), 24);
        assert_eq!(descriptor.rows(), 3);
        assert_eq!(descriptor.columns().len(), 2);
        assert_eq!(descriptor.columns()[0].name(), Some("NAME"));
        assert_eq!(descriptor.columns()[0].format(), "A8");
        assert_eq!(descriptor.columns()[1].name(), Some("VALUE"));
        assert_eq!(descriptor.columns()[1].format(), "E16.7");
        assert_eq!(descriptor.logical_data_len().unwrap(), 72);
    }

    #[test]
    fn parses_binary_table_descriptor_with_heap() {
        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 8",
            "NAXIS2  = 4",
            "PCOUNT  = 16",
            "GCOUNT  = 1",
            "TFIELDS = 2",
            "TTYPE1  = 'X       '",
            "TFORM1  = '1J      '",
            "TTYPE2  = 'Y       '",
            "TFORM2  = '1E      '",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsBinaryTableDescriptor::from_header(&header).unwrap();

        assert_eq!(descriptor.row_len(), 8);
        assert_eq!(descriptor.rows(), 4);
        assert_eq!(descriptor.heap_size(), 16);
        assert_eq!(descriptor.columns().len(), 2);
        assert_eq!(descriptor.columns()[0].format(), "1J");
        assert_eq!(descriptor.columns()[1].format(), "1E");
        assert_eq!(descriptor.logical_data_len().unwrap(), 48);
    }

    #[test]
    fn unified_descriptor_dispatches_on_xtension() {
        let ascii_bytes = header_bytes(&[
            "XTENSION= 'TABLE   '",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 8",
            "NAXIS2  = 2",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 1",
            "TFORM1  = 'A8      '",
            "END",
        ]);
        let ascii_header = parse_extension_header_bytes(&ascii_bytes).unwrap();
        let ascii = FitsTableDescriptor::from_header(&ascii_header).unwrap();
        assert!(ascii.is_ascii());
        assert!(!ascii.is_binary());

        let binary_bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 4",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 1",
            "TFORM1  = '1J      '",
            "END",
        ]);
        let binary_header = parse_extension_header_bytes(&binary_bytes).unwrap();
        let binary = FitsTableDescriptor::from_header(&binary_header).unwrap();
        assert!(binary.is_binary());
        assert!(!binary.is_ascii());
    }

    #[test]
    fn rejects_wrong_xtension_for_ascii_descriptor() {
        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 4",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 1",
            "TFORM1  = '1J      '",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let error = FitsAsciiTableDescriptor::from_header(&header).unwrap_err();
        assert!(matches!(error, Error::InvalidFormat { .. }));
    }

    #[test]
    fn binary_column_datatype_matches_tform() {
        use consus_core::ByteOrder;
        use core::num::NonZeroUsize;

        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 12",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 2",
            "TTYPE1  = 'X '   ",
            "TFORM1  = '1J ' ",
            "TTYPE2  = 'Y '   ",
            "TFORM2  = '1D ' ",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsBinaryTableDescriptor::from_header(&header).unwrap();
        let cols = descriptor.columns();

        assert_eq!(
            cols[0].datatype(),
            &Datatype::Integer {
                bits: NonZeroUsize::new(32).unwrap(),
                byte_order: ByteOrder::BigEndian,
                signed: true,
            }
        );
        assert_eq!(cols[0].byte_width(), 4);

        assert_eq!(
            cols[1].datatype(),
            &Datatype::Float {
                bits: NonZeroUsize::new(64).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );
        assert_eq!(cols[1].byte_width(), 8);
    }

    #[test]
    fn binary_column_array_tform_produces_array_datatype() {
        use consus_core::ByteOrder;
        use core::num::NonZeroUsize;

        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 12",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 1",
            "TTYPE1  = 'VEC ' ",
            "TFORM1  = '3E '   ",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsBinaryTableDescriptor::from_header(&header).unwrap();
        let col = &descriptor.columns()[0];

        match col.datatype() {
            Datatype::Array { base, dims } => {
                assert_eq!(
                    base.as_ref(),
                    &Datatype::Float {
                        bits: NonZeroUsize::new(32).unwrap(),
                        byte_order: ByteOrder::BigEndian,
                    }
                );
                assert_eq!(dims.as_slice(), &[3]);
            }
            other => panic!("expected Array datatype, got {other:?}"),
        }
        assert_eq!(col.byte_width(), 12);
    }

    #[test]
    fn binary_table_rejects_naxis1_mismatch() {
        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 99",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 1",
            "TTYPE1  = 'X '   ",
            "TFORM1  = '1J ' ",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let result = FitsBinaryTableDescriptor::from_header(&header);
        assert_rejects(
            &result,
            "invalid format: FITS BINTABLE column byte widths do not sum to NAXIS1",
        );
    }

    #[test]
    fn columns_after_a_bit_column_start_at_the_packed_width() {
        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 15",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 4",
            "TFORM1  = '3X      '",
            "TFORM2  = '16X     '",
            "TFORM3  = 'PJ(2)   '",
            "TFORM4  = 'J       '",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsBinaryTableDescriptor::from_header(&header).unwrap();
        let layout: Vec<_> = descriptor
            .columns()
            .iter()
            .map(|column| (column.col_offset(), column.byte_width()))
            .collect();
        assert_eq!(layout, [(0, 1), (1, 2), (3, 8), (11, 4)]);
    }

    #[test]
    fn tnull_of_any_scalar_type_does_not_reject_the_table() {
        // The card, `null()`, and `null_integer()`. astropy 8.0.3 opens a
        // binary table whose TNULLn is not an integer, with a warning.
        for (tnull, text, integer) in [
            ("TNULL1  =                 -999", "-999", Some(-999)),
            ("TNULL1  = '-999    '", "-999", Some(-999)),
            ("TNULL1  =               -999.5", "-999.5", None),
            ("TNULL1  = 'N/A     '", "N/A", None),
        ] {
            let binary = header_bytes(&[
                "XTENSION= 'BINTABLE'",
                "BITPIX  = 8",
                "NAXIS   = 2",
                "NAXIS1  = 4",
                "NAXIS2  = 1",
                "PCOUNT  = 0",
                "GCOUNT  = 1",
                "TFIELDS = 1",
                "TFORM1  = 'J       '",
                tnull,
                "END",
            ]);
            let ascii = header_bytes(&[
                "XTENSION= 'TABLE   '",
                "BITPIX  = 8",
                "NAXIS   = 2",
                "NAXIS1  = 6",
                "NAXIS2  = 1",
                "PCOUNT  = 0",
                "GCOUNT  = 1",
                "TFIELDS = 1",
                "TFORM1  = 'I6      '",
                tnull,
                "END",
            ]);
            for bytes in [binary, ascii] {
                let header = parse_extension_header_bytes(&bytes).unwrap();
                let descriptor = FitsTableDescriptor::from_header(&header).unwrap();
                let column = &descriptor.columns()[0];
                assert_eq!(column.null(), Some(text), "{tnull}");
                assert_eq!(column.null_integer(), integer, "{tnull}");
            }
        }
    }

    #[test]
    fn string_arrays_follow_tdim_and_raw_formats() {
        let array = |width, count| Some(StringArray { width, count });
        for (tdim, repeat, expected) in [
            ("(5,4)", 20, array(5, 4)),
            (" ( 5 , 2 , 2 ) ", 20, array(5, 4)),
            // Fewer elements than the field: the rest is undefined fill.
            ("(5,3)", 20, array(5, 3)),
            // One axis is the plain string.
            ("(20)", 20, None),
            // Not a part of the field, or not a shape.
            ("(5,5)", 20, None),
            ("(0,4)", 20, None),
            ("5,4", 20, None),
            ("(5,x)", 20, None),
            ("(9223372036854775807,9223372036854775807)", 20, None),
        ] {
            assert_eq!(StringArray::from_tdim(tdim, repeat), expected, "{tdim}");
        }
        for (tform, expected) in [("20A5", array(5, 4)), ("20A20", None), ("20A", None)] {
            let tform = BinaryTform::parse(tform).unwrap();
            assert_eq!(StringArray::from_tform(tform), expected, "{tform:?}");
        }
    }

    #[test]
    fn ascii_column_datatype_is_fixed_string() {
        let bytes = header_bytes(&[
            "XTENSION= 'TABLE '",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 24",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 2",
            "TTYPE1  = 'NAME ' ",
            "TFORM1  = 'A8 '    ",
            "TTYPE2  = 'VALUE '",
            "TFORM2  = 'E16.7 '",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsAsciiTableDescriptor::from_header(&header).unwrap();
        let cols = descriptor.columns();

        assert_eq!(
            cols[0].datatype(),
            &Datatype::FixedString {
                length: 8,
                encoding: consus_core::StringEncoding::Ascii,
            }
        );
        assert_eq!(cols[0].byte_width(), 8);

        assert_eq!(
            cols[1].datatype(),
            &Datatype::FixedString {
                length: 16,
                encoding: consus_core::StringEncoding::Ascii,
            }
        );
        assert_eq!(cols[1].byte_width(), 16);
    }

    #[test]
    fn binary_column_complex_and_descriptor_types() {
        use consus_core::ByteOrder;
        use core::num::NonZeroUsize;

        let bytes = header_bytes(&[
            "XTENSION= 'BINTABLE'",
            "BITPIX  = 8",
            "NAXIS   = 2",
            "NAXIS1  = 16",
            "NAXIS2  = 1",
            "PCOUNT  = 0",
            "GCOUNT  = 1",
            "TFIELDS = 2",
            "TTYPE1  = 'CPLX ' ",
            "TFORM1  = '1C '    ",
            "TTYPE2  = 'DESC ' ",
            "TFORM2  = '1P '    ",
            "END",
        ]);
        let header = parse_extension_header_bytes(&bytes).unwrap();
        let descriptor = FitsBinaryTableDescriptor::from_header(&header).unwrap();
        let cols = descriptor.columns();

        assert_eq!(
            cols[0].datatype(),
            &Datatype::Complex {
                component_bits: NonZeroUsize::new(32).unwrap(),
                byte_order: ByteOrder::BigEndian,
            }
        );
        assert_eq!(cols[0].byte_width(), 8);

        match cols[1].datatype() {
            Datatype::Compound { size, .. } => {
                assert_eq!(*size, 8);
            }
            other => panic!("expected Compound datatype for P descriptor, got {other:?}"),
        }
        assert_eq!(cols[1].byte_width(), 8);
    }
}
