//! Files whose structures lead to the same bytes again and again.
//!
//! A checksum does not help against them, since their author can compute it. A
//! small budget shows the limit, which is four times the budget for one
//! operation.

use super::{assert_resource_limit, seal};
use consus_core::{Error, ParseBudget};
use consus_hdf5::{
    address::ParseContext,
    btree::v2::{BTreeV2Header, collect_all_records, record_type},
    file::reader::{read_attributes, read_dataset_metadata, read_object_header},
    object_header::{HeaderMessage, ObjectHeader, message_types},
};
use consus_io::MemCursor;

const SHARED: u8 = 0x02;

/// A budget of 4 KiB, so an operation may use 16 KiB.
fn small() -> ParseContext {
    ParseContext::with_budget(8, 8, ParseBudget::new(4096, 4096, 8))
}

/// A version 1 object header with these messages: type, flags, and body.
fn header_v1(messages: &[(u16, u8, &[u8])]) -> Vec<u8> {
    let mut blocks = Vec::new();
    for (kind, flags, body) in messages {
        blocks.extend_from_slice(&kind.to_le_bytes());
        blocks.extend_from_slice(&(body.len() as u16).to_le_bytes());
        blocks.extend_from_slice(&[*flags, 0, 0, 0]);
        blocks.extend_from_slice(body);
        blocks.resize(blocks.len().next_multiple_of(8), 0);
    }
    let mut header = vec![1, 0];
    header.extend_from_slice(&(messages.len() as u16).to_le_bytes());
    header.extend_from_slice(&1u32.to_le_bytes());
    header.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
    header.extend_from_slice(&[0; 4]);
    header.extend_from_slice(&blocks);
    header
}

/// A version 2 reference to the object header at `address`.
fn reference(address: u64) -> Vec<u8> {
    [&[2, 0][..], &address.to_le_bytes()].concat()
}

/// A datatype message for `u8`, in a message of `length` bytes.
fn byte_type(length: usize) -> Vec<u8> {
    let mut message = vec![0x10, 0, 0, 0, 1, 0, 0, 0, 0, 0, 8, 0];
    message.resize(length, 0);
    message
}

fn attribute_message(flags: u8, datatype: &[u8]) -> HeaderMessage {
    let mut data = vec![3, flags, 2, 0];
    data.extend_from_slice(&(datatype.len() as u16).to_le_bytes());
    data.extend_from_slice(&[4, 0, 0, b'a', 0]);
    data.extend_from_slice(datatype);
    // A scalar dataspace, and one byte of data.
    data.extend_from_slice(&[2, 0, 0, 0, 5]);
    HeaderMessage {
        message_type: message_types::ATTRIBUTE,
        data_size: data.len() as u16,
        flags: 0,
        data,
    }
}

/// Many attributes with committed datatypes. Two alternate, so that keeping the
/// last one does not help.
#[test]
fn references_to_a_large_committed_datatype_are_limited() {
    let ctx = small();
    let first = header_v1(&[(message_types::DATATYPE, 0, &byte_type(1024))]);
    let second = first.len() as u64;
    let source = MemCursor::from_bytes([first.clone(), first].concat());
    let object = |count: usize| ObjectHeader {
        version: 2,
        messages: (0..count)
            .map(|i| attribute_message(1, &reference(second * (i as u64 % 2))))
            .collect(),
    };
    let few = read_attributes(&source, &object(4), &ctx).expect("4 KiB of datatypes");
    assert_eq!(few.len(), 4);
    assert!(few.iter().all(|attribute| attribute.raw_data == [5]));
    let error = read_attributes(&source, &object(1000), &ctx).expect_err("1 MiB of datatypes");
    assert_resource_limit(&error, "attribute bytes");
}

/// The same for the messages of a header.
#[test]
fn references_in_a_header_are_limited() {
    let ctx = small();
    let target = header_v1(&[(message_types::DATATYPE, 0, &byte_type(1024))]);
    let reference = reference(0);
    let user = |count| {
        header_v1(&vec![
            (message_types::DATATYPE, SHARED, &reference[..]);
            count
        ])
    };
    for (count, fits) in [(4, true), (1000, false)] {
        let source = MemCursor::from_bytes([target.clone(), user(count)].concat());
        let header = read_object_header(&source, target.len() as u64, &ctx);
        if fits {
            let header = header.expect("4 KiB");
            assert!(header.messages.iter().all(|m| m.data == byte_type(1024)));
        } else {
            let error = header.expect_err("1 MiB");
            assert_resource_limit(&error, "shared message bytes");
        }
    }
}

/// An object header that refers to itself, and one that refers to an object
/// without a datatype.
#[test]
fn references_that_lead_to_no_content_are_errors() {
    let ctx = ParseContext::new(8, 8);
    let own = header_v1(&[(message_types::DATATYPE, SHARED, &reference(0))]);
    let error = read_object_header(&MemCursor::from_bytes(own), 0, &ctx)
        .expect_err("the reference is no datatype");
    assert!(
        matches!(error, Error::UnsupportedFeature { .. }),
        "{error:?}"
    );

    let empty = header_v1(&[(message_types::COMMENT, 0, b"nothing")]);
    let user = header_v1(&[(message_types::DATATYPE, SHARED, &reference(0))]);
    let source = MemCursor::from_bytes([empty.clone(), user].concat());
    let error = read_object_header(&source, empty.len() as u64, &ctx).expect_err("no datatype");
    assert!(matches!(error, Error::InvalidFormat { .. }), "{error:?}");

    for reference in [
        &[][..],
        &[2],
        &[2, 0, 0, 0],
        &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[3, 1, 0, 0],
        &[4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &[2, 0, 255, 255, 255, 255, 255, 255, 255, 255],
    ] {
        let user = header_v1(&[(message_types::DATATYPE, SHARED, reference)]);
        // Version 1 pads a message, so the header itself is intact.
        let error =
            read_object_header(&MemCursor::from_bytes(user), 0, &ctx).expect_err("not a reference");
        assert!(
            matches!(error, Error::InvalidFormat { .. }),
            "{reference:?}: {error:?}"
        );
    }
}

/// A caller that builds a header itself may leave a reference in it. No parser
/// takes the reference for the content.
#[test]
fn an_unresolved_reference_is_not_parsed() {
    let message = |message_type, flags, data: &[u8]| HeaderMessage {
        message_type,
        data_size: data.len() as u16,
        flags,
        data: data.to_vec(),
    };
    let header = ObjectHeader {
        version: 2,
        messages: vec![
            message(message_types::DATATYPE, SHARED, &reference(0)),
            message(message_types::DATASPACE, 0, &[2, 0, 0, 0]),
            message(message_types::DATA_LAYOUT, 0, &[3, 0, 0, 0]),
        ],
    };
    let error = read_dataset_metadata(&header, &ParseContext::new(8, 8)).expect_err("reference");
    assert!(
        matches!(error, Error::UnsupportedFeature { .. }),
        "{error:?}"
    );
}

/// A file with shared message flags, but without the table that they need.
#[test]
fn a_heap_reference_without_a_table_is_an_error() {
    let heap = [3, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let user = header_v1(&[(message_types::DATATYPE, SHARED, &heap)]);
    let mut file = vec![0; 64];
    file[..8].copy_from_slice(&consus_hdf5::constants::HDF5_MAGIC);
    for (version, extension) in [(0, 0), (2, u64::MAX), (3, u64::MAX), (2, 64)] {
        file[8..12].copy_from_slice(&[version, 8, 8, 0]);
        file[20..28].copy_from_slice(&extension.to_le_bytes());
        let source = MemCursor::from_bytes([file.clone(), user.clone()].concat());
        // In the last case the extension is the user itself, which has no table
        // message.
        let error = read_object_header(&source, 64, &ParseContext::new(8, 8))
            .expect_err("no shared message table");
        assert!(matches!(error, Error::InvalidFormat { .. }), "{error:?}");
    }
}

/// Every pointer of each level leads to the same node, so a tree of `n` levels
/// has `9^n` leaves in `n` nodes.
#[test]
fn a_tree_of_shared_nodes_is_limited() {
    const NODE: usize = 512;
    let ctx = small();
    let header = |depth| BTreeV2Header {
        record_type: record_type::LINK_NAME,
        node_size: NODE as u32,
        record_size: 11,
        depth,
        split_percent: 98,
        merge_percent: 40,
        root_address: u64::from(depth) * NODE as u64,
        root_num_records: 8,
        total_records: u64::MAX,
    };
    let mut file = vec![0u8; 4 * NODE];
    for depth in 0..4usize {
        let node = &mut file[depth * NODE..(depth + 1) * NODE];
        node[..4].copy_from_slice(if depth == 0 { b"BTLF" } else { b"BTIN" });
        node[5] = record_type::LINK_NAME;
        let mut end = 6 + 8 * 11;
        if depth > 0 {
            // 45 records fit a leaf, and a subtree of more levels has a count of
            // its own.
            let pointer = if depth == 1 { 9 } else { 11 };
            for _ in 0..9 {
                let child = ((depth - 1) * NODE) as u64;
                node[end..end + 8].copy_from_slice(&child.to_le_bytes());
                node[end + 8] = 8;
                end += pointer;
            }
        }
        seal(node, 0, end);
    }
    let source = MemCursor::from_bytes(file);
    let records = collect_all_records(&source, &header(1), &ctx).expect("81 + 8 records");
    assert_eq!(records.len(), 9 * 8 + 8);
    let error = collect_all_records(&source, &header(3), &ctx).expect_err("9^3 leaves");
    assert_resource_limit(&error, "b-tree v2 records");
}

/// 1000 references to one string of 1 KiB.
#[test]
fn references_to_one_string_are_limited() {
    let ctx = small();
    let mut heap = b"GCOL\x01\0\0\0".to_vec();
    heap.extend_from_slice(&2048u64.to_le_bytes());
    heap.extend_from_slice(&[1, 0, 1, 0, 0, 0, 0, 0]);
    heap.extend_from_slice(&1024u64.to_le_bytes());
    heap.resize(32 + 1024, b'x');
    heap.resize(2048, 0);
    let source = MemCursor::from_bytes(heap);

    let object = |count: usize| {
        let mut data = vec![3, 0, 2, 0, 20, 0, 12, 0, 0, b's', 0];
        data.extend_from_slice(&[0x19, 1, 0, 0, 16, 0, 0, 0]);
        data.extend_from_slice(&byte_type(12));
        data.extend_from_slice(&[2, 1, 0, 1]);
        data.extend_from_slice(&(count as u64).to_le_bytes());
        for _ in 0..count {
            data.extend_from_slice(&1024u32.to_le_bytes());
            data.extend_from_slice(&0u64.to_le_bytes());
            data.extend_from_slice(&1u32.to_le_bytes());
        }
        ObjectHeader {
            version: 2,
            messages: vec![HeaderMessage {
                message_type: message_types::ATTRIBUTE,
                data_size: data.len() as u16,
                flags: 0,
                data,
            }],
        }
    };
    let few = read_attributes(&source, &object(4), &ctx).expect("4 KiB");
    let strings = few[0].strings.as_ref().expect("strings");
    assert!(strings.len() == 4 && strings.iter().all(|s| *s == "x".repeat(1024)));
    let many = read_attributes(&source, &object(100), &ctx).expect("the other attributes");
    assert_eq!(many[0].strings, None);
    assert!(many[0].decode_value().is_err());
}
