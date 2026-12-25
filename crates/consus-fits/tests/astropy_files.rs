//! FITS files as astropy 8.0.3 writes them.
//!
//! The Rust test job has no astropy, so each file is assembled here from the
//! cards and data bytes that astropy produced. [`mission_file`] is byte for byte
//! the 25920-byte file that this program writes, and the expected values are
//! the arrays in it:
//!
//! ```python
//! import numpy as np
//! from astropy.io import fits
//! C = fits.Column
//! primary = fits.PrimaryHDU()
//! primary.header["OBSERVER"] = "consus"
//! primary.header.add_blank("instrument")
//! primary.header.add_blank()
//! sci = fits.ImageHDU(np.arange(6, dtype=">i2").reshape(2, 3), name="SCI")
//! spec = np.empty(2, dtype=object)
//! spec[0] = np.array([10, -20, 30], "i4")
//! spec[1] = np.array([40], "i4")
//! events = fits.BinTableHDU.from_columns([
//!     C("ID", "J", null=-999, array=np.array([7, -999], "i4")),
//!     C("FLAGS", "11X", array=np.array(
//!         [[1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1], [0] * 10 + [1]], bool)),
//!     C("SPEC", "PJ()", array=spec),
//!     C("NAME", "6A", array=["vega", "altair"]),
//!     C("BANDS", "6A", dim="(3,2)", array=np.array([["g", "r"], ["iz", "y"]])),
//!     C("COUNTS", "K", bzero=2**63, array=np.array([1, 2**63 + 5], "u8")),
//!     C("FLUX", "E", array=np.array([1.5, -0.25], "f4")),
//! ], name="EVENTS")
//! catalog = fits.TableHDU.from_columns([
//!     C("STAR", "A6", array=["vega", "altair"]),
//!     C("HITS", "I6", null="---", array=np.array([12, 345])),
//!     C("MAG", "F8.3", array=np.array([0.026, 0.77])),
//!     C("DIST", "E12.4", array=np.array([25.04, 16.73])),
//! ], name="CATALOG")
//! u64 = fits.ImageHDU(np.array([1, 2**63 + 5], "u8"), name="U64")
//! fits.HDUList([primary, sci, events, catalog, u64]).writeto("mission.fits")
//! ```
#![cfg(feature = "alloc")]

use consus_core::{FileRead, FileWrite, Selection, Shape};
use consus_fits::table::{FitsTableData, FitsTableDescriptor};
use consus_fits::{BinaryFormatCode, BinaryTform, FitsColumnValue, FitsFile, FitsHduKind};
use consus_io::MemCursor;

const RECORD: usize = 2880;

/// Append one HDU: cards, `END`, and data, each filled to a record.
fn push_hdu(file: &mut Vec<u8>, cards: &[&str], data: &[u8], fill: u8) {
    for card in cards.iter().chain(&["END"]) {
        assert!(card.len() <= 80, "{card}");
        file.extend_from_slice(card.as_bytes());
        file.resize(file.len() + 80 - card.len(), b' ');
    }
    file.resize(file.len().next_multiple_of(RECORD), b' ');
    file.extend_from_slice(data);
    file.resize(file.len().next_multiple_of(RECORD), fill);
}

/// `fits.PrimaryHDU()`: a header and no data array.
const EMPTY_PRIMARY: &[&str] = &[
    "SIMPLE  =                    T / conforms to FITS standard",
    "BITPIX  =                    8 / array data type",
    "NAXIS   =                    0 / number of array dimensions",
    "EXTEND  =                    T",
];

const EVENT_ROWS: &[u8] = b"\
    \x00\x00\x00\x07\xa0`\x00\x00\x00\x03\x00\x00\x00\x00vega\x00\x00g\x00\x00r\x00\x00\
    \x80\x00\x00\x00\x00\x00\x00\x01?\xc0\x00\x00\
    \xff\xff\xfc\x19\x00 \x00\x00\x00\x01\x00\x00\x00\x0caltairiz\x00y\x00\x00\
    \x00\x00\x00\x00\x00\x00\x00\x05\xbe\x80\x00\x00\
    \x00\x00\x00\n\xff\xff\xff\xec\x00\x00\x00\x1e\x00\x00\x00(";

const CATALOG_ROWS: &[u8] = b"\
    vega      12   0.026  2.5040E+01\
    altair   345   0.770  1.6730E+01";

const U64_PIXELS: &[u8] = b"\x80\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00\x05";

fn mission_file() -> Vec<u8> {
    let mut file = Vec::new();
    let mut primary = EMPTY_PRIMARY.to_vec();
    primary.extend(["OBSERVER= 'consus  '", "        instrument", ""]);
    push_hdu(&mut file, &primary, &[], 0);
    push_hdu(
        &mut file,
        &[
            "XTENSION= 'IMAGE   '           / Image extension",
            "BITPIX  =                   16 / array data type",
            "NAXIS   =                    2 / number of array dimensions",
            "NAXIS1  =                    3",
            "NAXIS2  =                    2",
            "PCOUNT  =                    0 / number of parameters",
            "GCOUNT  =                    1 / number of groups",
            "EXTNAME = 'SCI     '           / extension name",
        ],
        &[0, 0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5],
        0,
    );
    push_hdu(
        &mut file,
        &[
            "XTENSION= 'BINTABLE'           / binary table extension",
            "BITPIX  =                    8 / array data type",
            "NAXIS   =                    2 / number of array dimensions",
            "NAXIS1  =                   38 / length of dimension 1",
            "NAXIS2  =                    2 / length of dimension 2",
            "PCOUNT  =                   16 / number of group parameters",
            "GCOUNT  =                    1 / number of groups",
            "TFIELDS =                    7 / number of table fields",
            "TTYPE1  = 'ID      '",
            "TFORM1  = 'J       '",
            "TNULL1  =                 -999",
            "TTYPE2  = 'FLAGS   '",
            "TFORM2  = '11X     '",
            "TTYPE3  = 'SPEC    '",
            "TFORM3  = 'PJ(3)   '",
            "TTYPE4  = 'NAME    '",
            "TFORM4  = '6A      '",
            "TTYPE5  = 'BANDS   '",
            "TFORM5  = '6A      '",
            "TDIM5   = '(3,2)   '",
            "TTYPE6  = 'COUNTS  '",
            "TFORM6  = 'K       '",
            "TZERO6  =  9223372036854775808",
            "TTYPE7  = 'FLUX    '",
            "TFORM7  = 'E       '",
            "EXTNAME = 'EVENTS  '           / extension name",
        ],
        EVENT_ROWS,
        0,
    );
    push_hdu(
        &mut file,
        &[
            "XTENSION= 'TABLE   '           / ASCII table extension",
            "BITPIX  =                    8 / array data type",
            "NAXIS   =                    2 / number of array dimensions",
            "NAXIS1  =                   32 / length of dimension 1",
            "NAXIS2  =                    2 / length of dimension 2",
            "PCOUNT  =                    0 / number of group parameters",
            "GCOUNT  =                    1 / number of groups",
            "TFIELDS =                    4 / number of table fields",
            "TTYPE1  = 'STAR    '",
            "TFORM1  = 'A6      '",
            "TBCOL1  =                    1",
            "TTYPE2  = 'HITS    '",
            "TFORM2  = 'I6      '",
            "TNULL2  = '---     '",
            "TBCOL2  =                    7",
            "TTYPE3  = 'MAG     '",
            "TFORM3  = 'F8.3    '",
            "TBCOL3  =                   13",
            "TTYPE4  = 'DIST    '",
            "TFORM4  = 'E12.4   '",
            "TBCOL4  =                   21",
            "EXTNAME = 'CATALOG '           / extension name",
        ],
        CATALOG_ROWS,
        b' ',
    );
    push_hdu(
        &mut file,
        &[
            "XTENSION= 'IMAGE   '           / Image extension",
            "BITPIX  =                   64 / array data type",
            "NAXIS   =                    1 / number of array dimensions",
            "NAXIS1  =                    2",
            "PCOUNT  =                    0 / number of parameters",
            "GCOUNT  =                    1 / number of groups",
            "BSCALE  =                    1",
            "BZERO   =  9223372036854775808",
            "EXTNAME = 'U64     '           / extension name",
        ],
        U64_PIXELS,
        0,
    );
    file
}

fn open(bytes: Vec<u8>) -> FitsFile<MemCursor> {
    FitsFile::open(MemCursor::from_bytes(bytes)).expect("an astropy file must open")
}

fn read_all(file: &FitsFile<MemCursor>, path: &str) -> Vec<u8> {
    let shape = file.dataset_shape(path).unwrap();
    let datatype = file.dataset_datatype(path).unwrap();
    // A binary table adds its heap to the rows.
    let heap = file
        .hdu_at_path(path)
        .unwrap()
        .binary_table()
        .map_or(0, |table| table.heap_size());
    let mut payload = vec![0; shape.num_elements() * datatype.element_size().unwrap() + heap];
    let read = file
        .read_dataset_raw(path, &Selection::All, &mut payload)
        .unwrap();
    assert_eq!(read, payload.len());
    payload
}

fn table(file: &FitsFile<MemCursor>, hdu: usize) -> FitsTableData {
    let hdu = file.hdu(hdu).unwrap();
    FitsTableData::new(
        FitsTableDescriptor::from_header(hdu.header()).unwrap(),
        hdu.data_span(),
    )
}

fn chars(text: &str) -> FitsColumnValue {
    FitsColumnValue::Chars(text.into())
}

#[test]
fn mission_file_opens_with_every_hdu_in_place() {
    let bytes = mission_file();
    assert_eq!(bytes.len(), 25920);
    let file = open(bytes);

    // Kind and data offset, as `HDUList.fileinfo` reports `datLoc`.
    let layout: Vec<_> = file
        .hdus()
        .iter()
        .map(|hdu| (hdu.kind(), hdu.data_span().offset()))
        .collect();
    assert_eq!(
        layout,
        [
            (FitsHduKind::Primary, 2880),
            (FitsHduKind::ImageExtension, 5760),
            (FitsHduKind::BinaryTableExtension, 11520),
            (FitsHduKind::AsciiTableExtension, 17280),
            (FitsHduKind::ImageExtension, 23040),
        ]
    );
}

#[test]
fn mission_file_primary_has_no_elements_and_keeps_blank_cards() {
    let file = open(mission_file());
    let shape = file.dataset_shape("/PRIMARY").unwrap();
    assert_eq!(shape, Shape::fixed(&[0]));
    assert_eq!(shape.num_elements(), 0);
    assert_eq!(read_all(&file, "/PRIMARY"), []);

    let image = file.primary_hdu().unwrap().image().unwrap();
    assert_eq!(image.rank(), 0);
    assert!(image.is_empty().unwrap());

    let blank: Vec<_> = file
        .primary_hdu()
        .unwrap()
        .header()
        .cards()
        .iter()
        .filter(|card| card.keyword().is_blank())
        .map(|card| card.comment())
        .collect();
    assert_eq!(blank, [Some("instrument"), None]);
}

#[test]
fn mission_file_binary_table_decodes() {
    let file = open(mission_file());
    let events = table(&file, 2);
    let reader = file.io();

    let widths: Vec<_> = events
        .descriptor()
        .columns()
        .iter()
        .map(|column| (column.col_offset(), column.byte_width()))
        .collect();
    assert_eq!(
        widths,
        [(0, 4), (4, 2), (6, 8), (14, 6), (20, 6), (26, 8), (34, 4)]
    );

    assert_eq!(
        events.decode_row(reader, 0).unwrap(),
        [
            FitsColumnValue::Int32(7),
            FitsColumnValue::Bits {
                bits: 11,
                bytes: vec![0b1010_0000, 0b0110_0000],
            },
            FitsColumnValue::Descriptor32 {
                count: 3,
                offset: 0,
            },
            chars("vega"),
            FitsColumnValue::Array(vec![chars("g"), chars("r")]),
            FitsColumnValue::Int64(i64::MIN + 1),
            FitsColumnValue::Float32(1.5),
        ]
    );
    assert_eq!(
        events.decode_row(reader, 1).unwrap(),
        [
            FitsColumnValue::Undefined,
            FitsColumnValue::Bits {
                bits: 11,
                bytes: vec![0b0000_0000, 0b0010_0000],
            },
            FitsColumnValue::Descriptor32 {
                count: 1,
                offset: 12,
            },
            chars("altair"),
            FitsColumnValue::Array(vec![chars("iz"), chars("y")]),
            FitsColumnValue::Int64(5),
            FitsColumnValue::Float32(-0.25),
        ]
    );
}

#[test]
fn mission_file_variable_length_arrays_are_reachable() {
    let file = open(mission_file());
    let events = table(&file, 2);
    let descriptor = events.descriptor();
    let format = BinaryTform::parse(descriptor.columns()[2].format()).unwrap();
    assert_eq!(format.code(), BinaryFormatCode::Descriptor32);
    assert_eq!(format.element_code(), Some(BinaryFormatCode::Int32));
    assert_eq!(format.max_len(), Some(3));

    // The heap follows the rows when the header has no THEAP.
    let payload = read_all(&file, "/HDU/2");
    let heap = &payload[descriptor.row_len() * descriptor.rows()..];
    let arrays: Vec<Vec<i32>> = events
        .decode_column(file.io(), 2)
        .unwrap()
        .into_iter()
        .map(|cell| {
            let FitsColumnValue::Descriptor32 { count, offset } = cell else {
                panic!("expected a P descriptor, got {cell:?}");
            };
            heap[offset as usize..]
                .chunks_exact(4)
                .take(count as usize)
                .map(|element| i32::from_be_bytes(element.try_into().unwrap()))
                .collect()
        })
        .collect();
    assert_eq!(arrays, [vec![10, -20, 30], vec![40]]);
}

#[test]
fn mission_file_unsigned_64_bit_values_are_exact() {
    const VALUES: [i128; 2] = [1, (1 << 63) + 5];

    let file = open(mission_file());
    let counts = &table(&file, 2).descriptor().columns()[5].clone();
    let column: Vec<_> = table(&file, 2)
        .decode_column(file.io(), 5)
        .unwrap()
        .into_iter()
        .map(|cell| match cell {
            FitsColumnValue::Int64(stored) => counts.to_physical_integer(stored).unwrap(),
            other => panic!("expected a stored i64, got {other:?}"),
        })
        .collect();
    assert_eq!(column, VALUES);
    assert_eq!(counts.zero(), Some(9_223_372_036_854_775_808.0));

    let image = file.hdu(4).unwrap().image().unwrap().clone();
    let pixels: Vec<_> = read_all(&file, "/HDU/4")
        .chunks_exact(8)
        .map(|pixel| i64::from_be_bytes(pixel.try_into().unwrap()))
        .map(|stored| image.to_physical_integer(stored).unwrap())
        .collect();
    assert_eq!(pixels, VALUES);
}

#[test]
fn mission_file_ascii_table_decodes() {
    let file = open(mission_file());
    let catalog = table(&file, 3);
    assert_eq!(
        catalog.decode_row(file.io(), 0).unwrap(),
        [
            chars("vega"),
            FitsColumnValue::Int64(12),
            FitsColumnValue::Float64(0.026),
            FitsColumnValue::Float64(25.04),
        ]
    );
    assert_eq!(
        catalog.decode_row(file.io(), 1).unwrap(),
        [
            chars("altair"),
            FitsColumnValue::Int64(345),
            FitsColumnValue::Float64(0.77),
            FitsColumnValue::Float64(16.73),
        ]
    );
}

/// Writing back what was read must reproduce astropy's file, including the
/// fill after each data unit: spaces for the ASCII table, NULs elsewhere.
#[test]
fn rewriting_every_data_unit_reproduces_the_file() {
    let original = mission_file();
    // Damage every fill byte first, so that a writer that skips the fill fails.
    let mut damaged = original.clone();
    for hdu in open(original.clone()).hdus() {
        let span = hdu.data_span();
        let start = usize::try_from(span.offset()).unwrap();
        damaged[start + span.logical_len()..start + span.padded_len()].fill(b'!');
    }
    assert_ne!(damaged, original);

    let mut file = open(damaged);
    for hdu in 0..file.hdu_count() {
        let path = format!("/HDU/{hdu}");
        let payload = read_all(&file, &path);
        file.write_dataset_raw(&path, &Selection::All, &payload)
            .unwrap();
    }
    assert!(file.io().as_bytes() == original, "the rewrite differs");
}

#[test]
fn primary_without_data_opens_alone() {
    let mut bytes = Vec::new();
    push_hdu(&mut bytes, EMPTY_PRIMARY, &[], 0);
    assert_eq!(bytes.len(), RECORD);

    let mut file = open(bytes);
    assert_eq!(file.hdu_count(), 1);
    assert_eq!(read_all(&file, "/PRIMARY"), []);
    file.write_dataset_raw("/PRIMARY", &Selection::All, &[])
        .unwrap();
    assert_eq!(file.io().as_bytes().len(), RECORD);
}

/// Extensions after a primary that has data, which isolates the `XTENSION`
/// comparison from the empty-primary layout.
#[test]
fn blank_padded_xtension_values_open_after_a_primary_image() {
    let primary = [
        "SIMPLE  =                    T / conforms to FITS standard",
        "BITPIX  =                    8 / array data type",
        "NAXIS   =                    1 / number of array dimensions",
        "NAXIS1  =                    1",
        "EXTEND  =                    T",
    ];
    let mut bytes = Vec::new();
    push_hdu(&mut bytes, &primary, &[0], 0);
    push_hdu(
        &mut bytes,
        &[
            "XTENSION= 'IMAGE   '           / Image extension",
            "BITPIX  =                   16 / array data type",
            "NAXIS   =                    1 / number of array dimensions",
            "NAXIS1  =                    3",
            "PCOUNT  =                    0 / number of parameters",
            "GCOUNT  =                    1 / number of groups",
        ],
        &[0, 0, 0, 1, 0, 2],
        0,
    );
    push_hdu(
        &mut bytes,
        &[
            "XTENSION= 'TABLE   '           / ASCII table extension",
            "BITPIX  =                    8 / array data type",
            "NAXIS   =                    2 / number of array dimensions",
            "NAXIS1  =                    5 / length of dimension 1",
            "NAXIS2  =                    3 / length of dimension 2",
            "PCOUNT  =                    0 / number of group parameters",
            "GCOUNT  =                    1 / number of groups",
            "TFIELDS =                    1 / number of table fields",
            "TTYPE1  = 'a       '",
            "TFORM1  = 'I5      '",
            "TBCOL1  =                    1",
        ],
        b"    1    2    3",
        b' ',
    );

    let file = open(bytes);
    assert_eq!(file.hdu_count(), 3);
    assert_eq!(read_all(&file, "/HDU/1"), [0, 0, 0, 1, 0, 2]);
    assert_eq!(
        table(&file, 2).decode_column(file.io(), 0).unwrap(),
        [1, 2, 3].map(FitsColumnValue::Int64)
    );
}

/// astropy 8.0.3 opens each zero-padded file with the HDUs before the padding,
/// and rejects each file with a full record of anything else.
#[test]
fn zero_padding_after_the_last_hdu_is_ignored() {
    let mut empty = Vec::new();
    push_hdu(&mut empty, EMPTY_PRIMARY, &[], 0);
    let mut image = Vec::new();
    push_hdu(
        &mut image,
        &[
            "SIMPLE  =                    T / conforms to FITS standard",
            "BITPIX  =                    8 / array data type",
            "NAXIS   =                    1 / number of array dimensions",
            "NAXIS1  =                    4",
            "EXTEND  =                    T",
        ],
        &[1, 2, 3, 4],
        0,
    );
    let extension = &mission_file()[RECORD..3 * RECORD];

    for (base, hdus) in [(empty, 1), (image, 1), (mission_file(), 5)] {
        for zeros in [100, RECORD, 2 * RECORD, RECORD + 1] {
            let mut padded = base.clone();
            padded.resize(base.len() + zeros, 0);
            let file = open(padded);
            assert_eq!(file.hdu_count(), hdus, "{zeros} zero bytes");
        }

        // An extension after a zero record keeps a header without zero cards.
        let mut later = base.clone();
        later.resize(base.len() + RECORD, 0);
        later.extend_from_slice(extension);
        let file = open(later);
        assert_eq!(file.hdu_count(), hdus + 1);
        assert_eq!(file.hdu(hdus).unwrap().header().len(), 8);

        for tail in [b" ".repeat(RECORD), b"junk".repeat(RECORD / 4)] {
            let bytes = [base.clone(), tail].concat();
            assert!(FitsFile::open(MemCursor::from_bytes(bytes)).is_err());
        }
    }
}

#[test]
fn a_zero_file_has_no_primary() {
    for len in [100, RECORD, 3 * RECORD] {
        assert!(FitsFile::open(MemCursor::from_bytes(vec![0; len])).is_err());
    }
}
