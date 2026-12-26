//! The character set and the content of text that the builder writes.

use consus_core::{Datatype, Error, StringEncoding};
use consus_hdf5::Hdf5File;
use consus_hdmf::{ColumnData, ColumnDescription, ColumnName, HdmfFile, HdmfFileBuilder};
use consus_io::SliceReader;

fn build(text: [&str; 2]) -> consus_core::Result<Vec<u8>> {
    HdmfFileBuilder::new("t", "d")
        .add_column(
            ColumnName::new("s"),
            ColumnDescription::new("text"),
            ColumnData::Str(text.map(String::from).to_vec()),
        )
        .finish()
}

/// Text that is not ASCII was declared as ASCII.
#[test]
fn text_declares_the_character_set_that_it_needs() {
    for (text, encoding) in [
        (["hello", "b"], StringEncoding::Ascii),
        (["h\u{e9}llo", "b"], StringEncoding::Utf8),
    ] {
        let bytes = build(text).expect("build");
        let file = Hdf5File::open(SliceReader::new(&bytes)).expect("open");
        let dataset = file.dataset_at(file.open_path("s").expect("s")).expect("s");
        let length = text[0].len();
        assert_eq!(dataset.datatype, Datatype::FixedString { length, encoding });

        let table = HdmfFile::open(&bytes).expect("open").read_table();
        let ColumnData::Str(read) = &table.expect("table").columns[0].data else {
            panic!("a text column");
        };
        assert_eq!(*read, text);
    }
}

#[test]
fn text_with_a_null_character_is_refused() {
    assert!(matches!(
        build(["a\0b", ""]),
        Err(Error::InvalidFormat { .. })
    ));
}
