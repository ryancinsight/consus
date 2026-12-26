#![cfg(feature = "alloc")]

//! Path lookup in files from libhdf5, with version 1 and version 2 groups.
//!
//! `data/generate_typed_array_fixtures.py` wrote the files.

use consus_core::{Error, LinkType};
use consus_hdf5::constants::UNDEFINED_ADDRESS;
use consus_hdf5::file::Hdf5File;
use consus_io::SliceReader;

const EARLIEST: &[u8] = include_bytes!("data/typed_arrays_earliest.h5");
const LATEST: &[u8] = include_bytes!("data/typed_arrays_latest.h5");

fn open(bytes: &[u8]) -> Hdf5File<SliceReader<'_>> {
    Hdf5File::open(SliceReader::new(bytes)).expect("file from libhdf5")
}

/// Whether the root group has a symbol table, which only `EARLIEST` does.
fn has_symbol_table(file: &Hdf5File<SliceReader<'_>>) -> bool {
    file.root_object_header()
        .expect("root")
        .messages
        .iter()
        .any(|message| message.message_type == 0x0011)
}

#[test]
fn an_absent_object_is_none_and_a_present_one_its_address() {
    for (bytes, symbol_table) in [(EARLIEST, true), (LATEST, false)] {
        let file = open(bytes);
        assert_eq!(has_symbol_table(&file), symbol_table);

        for path in ["volume", "/volume", "numbers/f8", "//numbers//f8/"] {
            let address = file.open_path(path).expect(path);
            assert_eq!(file.find_path(path).expect(path), Some(address), "{path}");
        }
        for path in ["volumes", "/numbers/volume", "/nowhere/f8", "/volume/f8"] {
            assert_eq!(file.find_path(path).expect(path), None, "{path}");
            assert!(
                matches!(file.open_path(path), Err(Error::NotFound { .. })),
                "{path}"
            );
        }
    }
}

#[test]
fn soft_links_lead_to_their_target_in_both_group_formats() {
    for file in [open(EARLIEST), open(LATEST)] {
        for (link, target) in [("alias", "numbers/u1"), ("numbers/up", "volume")] {
            assert_eq!(
                file.open_path(link).expect(link),
                file.open_path(target).expect(target),
                "{link}"
            );
        }
        assert_eq!(file.find_path("dangling").expect("dangling"), None);
        assert!(matches!(
            file.find_path("cycle"),
            Err(Error::InvalidFormat { .. })
        ));
        assert!(matches!(
            file.find_path("other/data"),
            Err(Error::UnsupportedFeature { .. })
        ));

        let links = file.list_root_group().expect("root");
        let kind = |wanted: &str| {
            let (_, address, kind) = links
                .iter()
                .find(|(name, ..)| name == wanted)
                .expect(wanted);
            (*address == UNDEFINED_ADDRESS, *kind)
        };
        assert_eq!(kind("volume"), (false, LinkType::Hard));
        assert_eq!(kind("dangling"), (true, LinkType::Soft));
    }
}

/// A group that cannot be read must not look like one without the object.
#[test]
fn a_damaged_group_is_an_error_and_not_an_absent_object() {
    let mut bytes = EARLIEST.to_vec();
    let root_heap = bytes
        .windows(4)
        .position(|signature| signature == b"HEAP")
        .expect("local heap of the root group");
    bytes[root_heap..root_heap + 4].copy_from_slice(b"HEAR");

    let file = open(&bytes);
    assert!(matches!(
        file.find_path("volume"),
        Err(Error::InvalidFormat { .. })
    ));
}
