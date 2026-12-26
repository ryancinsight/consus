//! Adversarial-input acceptance tests for the HDF5 parser trust boundary.
//!
//! Each test drives a hostile metadata value through a parser that a fuzzer
//! reaches from `Hdf5File::open` and asserts a **typed error**. The failure
//! mode each one guards against is uncatchable in Rust — a capacity-overflow
//! panic, an allocator abort, or a stack overflow — so a passing assertion
//! here is the only evidence that the bound is present.
//!
//! ## Why these values
//!
//! - `u64::MAX` record and byte counts overflow the `Layout` computation and
//!   panic deterministically on every host. Intermediate values (`1 << 40`,
//!   say) instead reach the allocator, return null, and `abort()` the whole
//!   process — a stronger failure that cannot be observed from inside a test
//!   harness. Both come from the same missing bound; the panicking value is
//!   the one a committed test can assert on.
//! - The nesting depth exceeds `ParseBudget::max_depth` by two orders of
//!   magnitude, so the rejection is unambiguous rather than borderline.

#![cfg(feature = "alloc")]

use consus_compression::{Checksum, Lookup3};
use consus_core::{Error, ParseBudget};
use consus_hdf5::address::ParseContext;
use consus_hdf5::btree::v2::{
    BTreeV2Header, collect_all_records, find_huge_object_record, record_type,
};
use consus_hdf5::dataset::chunk::{ChunkLocation, read_chunk_raw};
use consus_hdf5::file::Hdf5File;
use consus_hdf5::heap::fractal::{FractalHeapHeader, read_huge_object, read_managed_object};
use consus_hdf5::heap::global::GlobalHeapCollection;
use consus_io::MemCursor;
use std::path::Path;

/// A resource-limit rejection, as opposed to any other typed failure.
#[track_caller]
fn assert_resource_limit(error: &Error, what: &str) {
    assert!(
        matches!(error, Error::ResourceLimit { .. }),
        "{what}: expected Error::ResourceLimit, got {error:?}"
    );
}

/// Put the checksum of `block[start..end]` after it.
fn seal(block: &mut [u8], start: usize, end: usize) {
    let checksum = Lookup3::compute(&block[start..end]);
    block[end..end + 4].copy_from_slice(&checksum.to_le_bytes());
}

fn fractal_header(root_indirect_rows: u16, table_width: u16) -> FractalHeapHeader {
    FractalHeapHeader {
        heap_id_length: 7,
        io_filter_size: 0,
        flags: 0,
        max_managed_object_size: 1024,
        huge_object_btree_address: 0,
        free_managed_space: 0,
        free_space_manager_address: 0,
        managed_space: 256,
        allocated_managed_space: 256,
        managed_object_count: 1,
        huge_object_size: 0,
        huge_object_count: 0,
        tiny_object_size: 0,
        tiny_object_count: 0,
        table_width,
        starting_rows: 1,
        starting_block_size: 256,
        max_direct_block_size: 65_536,
        max_heap_size_bits: 16,
        root_block_address: 0,
        root_indirect_rows,
    }
}

// ---------------------------------------------------------------------------
// Fix 1 — length-field-driven unbounded allocation
// ---------------------------------------------------------------------------

/// `total_records = u64::MAX` must not reach `Vec::with_capacity`.
///
/// Before the bound, `collect_all_records` opened with
/// `Vec::with_capacity(header.total_records as usize)`, so an 8-byte header
/// field chose the allocation size with no reference to the file's real
/// extent. `usize::MAX * size_of::<BTreeV2Record>()` exceeds `isize::MAX`,
/// producing a capacity-overflow panic before a single record was read.
///
/// `total_records` is a *hint* the traversal then verifies, not a constraint
/// the format requires to be honest, so the fix clamps the reservation rather
/// than rejecting the file. The observable contract is therefore that the
/// parse proceeds and rejects the node on its own merits — here, a leaf whose
/// signature is not "BTLF". Reaching any `Err` at all is what distinguishes
/// the fixed code: on the parent commit this call panicked instead of
/// returning.
#[test]
fn btree_v2_total_records_u64_max_is_rejected() {
    let ctx = ParseContext::new(8, 8);
    let header = BTreeV2Header {
        record_type: record_type::LINK_NAME,
        node_size: 4096,
        record_size: 16,
        depth: 0,
        // A real root address, so the empty-tree short-circuit does not hide
        // the allocation.
        root_address: 0,
        root_num_records: 1,
        split_percent: 98,
        merge_percent: 40,
        total_records: u64::MAX,
    };
    // The source is far smaller than the declared record count: 4 KiB of file
    // cannot hold 2^64 records, which is exactly what the bound must notice.
    let source = MemCursor::from_bytes(vec![0u8; 4096]);

    let error = collect_all_records(&source, &header, &ctx)
        .expect_err("u64::MAX total_records must not be reserved");
    assert!(
        matches!(error, Error::InvalidFormat { .. }),
        "btree v2 total_records: expected the traversal to reject the node, got {error:?}"
    );
}

/// A node size larger than the budget must not be zero-filled.
///
/// `BTreeV2LeafNode::parse` and `BTreeV2InternalNode::parse` both open with
/// `vec![0u8; header.node_size as usize]`, a `u32` read straight from the
/// B-tree header.
#[test]
fn btree_v2_node_size_beyond_budget_is_rejected() {
    let ctx = ParseContext::new(8, 8);
    let header = BTreeV2Header {
        record_type: record_type::LINK_NAME,
        node_size: u32::MAX,
        record_size: 16,
        depth: 0,
        root_address: 0,
        root_num_records: 1,
        split_percent: 98,
        merge_percent: 40,
        total_records: 1,
    };
    let source = MemCursor::from_bytes(vec![0u8; 4096]);

    let error = collect_all_records(&source, &header, &ctx)
        .expect_err("u32::MAX node_size must not be zero-filled");
    assert_resource_limit(&error, "btree v2 node_size");
}

/// An oversized chunk `location.size` must not be zero-filled.
///
/// The value comes from a chunk B-tree record, so it is attacker-chosen in
/// any file that reaches `read_chunked_dataset_all_bytes`. The allocation
/// preceded the read that would have proved the bytes exist.
#[test]
fn chunk_disk_size_beyond_budget_is_rejected() {
    let source = MemCursor::from_bytes(vec![0u8; 64]);
    let location = ChunkLocation {
        address: 0,
        size: u64::MAX,
        filter_mask: 0,
    };
    let registry = consus_compression::DefaultCodecRegistry::new();

    let error = read_chunk_raw(&source, &location, 64, &[], 1, &registry, None)
        .expect_err("u64::MAX chunk size must not be zero-filled");
    assert_resource_limit(&error, "chunk location.size");
}

/// An oversized uncompressed size on the unwritten-chunk path is bounded too.
///
/// `uncompressed_size` derives from the layout message's chunk dimensions,
/// which are equally attacker-chosen; the undefined-address branch allocated
/// it before any read at all.
#[test]
fn chunk_uncompressed_size_beyond_budget_is_rejected() {
    let source = MemCursor::from_bytes(vec![0u8; 64]);
    let location = ChunkLocation {
        address: consus_hdf5::constants::UNDEFINED_ADDRESS,
        size: 0,
        filter_mask: 0,
    };
    let registry = consus_compression::DefaultCodecRegistry::new();

    let error = read_chunk_raw(&source, &location, usize::MAX, &[], 1, &registry, None)
        .expect_err("usize::MAX uncompressed size must not be zero-filled");
    assert_resource_limit(&error, "chunk uncompressed_size");
}

/// A global-heap collection size is a file-supplied byte count and must be
/// checked before the body allocation or address arithmetic.
#[test]
fn global_heap_collection_size_beyond_budget_is_rejected() {
    let mut image = vec![0u8; 16];
    image[0..4].copy_from_slice(b"GCOL");
    image[4] = 1;
    image[8..16].copy_from_slice(&u64::MAX.to_le_bytes());

    let error =
        GlobalHeapCollection::parse(&MemCursor::from_bytes(image), 0, &ParseContext::new(8, 8))
            .expect_err("u64::MAX global heap size must not be allocated");
    assert_resource_limit(&error, "global heap collection size");
}

/// A global-heap collection size *below* its own header size must be a typed
/// error, not a subtraction underflow.
///
/// This is the sibling of the case above and needs its own test: `u64::MAX`
/// is rejected by the byte-ceiling check before the subtraction is reached,
/// so that test cannot exercise this guard. A small value passes the ceiling
/// and reaches `collection_size - header_size`, which underflows to roughly
/// `usize::MAX` — a debug-build panic, and in release a colossal body length
/// fed straight into the allocation. `header_size` here is `8 + length_bytes`
/// = 16, so any declared size below 16 is the hostile case; 4 is
/// unambiguously below it.
#[test]
fn global_heap_collection_size_below_header_size_is_rejected() {
    let mut image = vec![0u8; 16];
    image[0..4].copy_from_slice(b"GCOL");
    image[4] = 1;
    image[8..16].copy_from_slice(&4u64.to_le_bytes());

    let error =
        GlobalHeapCollection::parse(&MemCursor::from_bytes(image), 0, &ParseContext::new(8, 8))
            .expect_err("a collection smaller than its header must not underflow");
    let Error::InvalidFormat { message } = &error else {
        panic!("expected Error::InvalidFormat naming the violated invariant, got {error:?}");
    };
    assert!(
        message.contains("smaller than its") && message.contains("header"),
        "the error must name the header-size violation and both operands, got {message:?}"
    );
}

/// A contiguous dataset shape must be checked before its output buffer is
/// allocated; the shape product itself must not overflow first.
#[test]
fn contiguous_dataset_shape_beyond_budget_is_rejected() {
    let mut image = vec![0u8; 4096];
    image[0..8].copy_from_slice(&consus_hdf5::constants::HDF5_MAGIC);
    image[8] = 2;
    image[9] = 8;
    image[10] = 8;
    image[28..36].copy_from_slice(&4096u64.to_le_bytes());
    image[36..44].copy_from_slice(&96u64.to_le_bytes());
    let file = consus_hdf5::file::Hdf5File::open(MemCursor::from_bytes(image))
        .expect("minimal superblock must parse");
    let dataset = consus_hdf5::dataset::Hdf5Dataset {
        path: String::from("/hostile"),
        object_header_address: 0,
        datatype: consus_core::Datatype::Boolean,
        shape: consus_core::Shape::fixed(&[ParseBudget::DEFAULT.max_elements + 1, 1]),
        layout: consus_hdf5::dataset::StorageLayout::Contiguous,
        chunk_shape: None,
        data_address: Some(0),
        filters: Vec::new(),
    };

    let error = file
        .read_dataset_raw(&dataset, None)
        .expect_err("hostile dataset shape must not be allocated");
    assert_resource_limit(&error, "dataset element count");
}

/// Managed fractal-heap object lengths are external input, not allocation
/// permissions.
#[test]
fn managed_heap_object_length_beyond_budget_is_rejected() {
    let error = read_managed_object(
        &MemCursor::from_bytes(Vec::new()),
        &fractal_header(0, 4),
        0,
        u64::MAX,
        &ParseContext::new(8, 8),
    )
    .expect_err("u64::MAX managed-object length must not be allocated");
    assert_resource_limit(&error, "fractal heap managed object");
}

/// Indirect-block dimensions must be bounded before the table buffer is
/// materialized; a hostile width/row pair must return a typed resource error.
#[test]
fn fractal_indirect_block_size_beyond_budget_is_rejected() {
    let error = read_managed_object(
        &MemCursor::from_bytes(Vec::new()),
        &fractal_header(u16::MAX, u16::MAX),
        0,
        1,
        &ParseContext::new(8, 8),
    )
    .expect_err("hostile indirect-block dimensions must not be allocated");
    assert_resource_limit(&error, "fractal heap indirect block");
}

/// A HUGE-object B-tree record can carry an arbitrary length; the final heap
/// read applies the same byte ceiling as managed objects.
///
/// The record has the layout of libhdf5, address, length, and key
/// (`H5HF__huge_bt2_indir_decode`), and the header and node have checksums.
#[test]
fn huge_heap_object_length_beyond_budget_is_rejected() {
    let mut image = vec![0u8; 128];
    image[0..4].copy_from_slice(b"BTHD");
    image[5] = record_type::HUGE_INDIRECT;
    image[6..10].copy_from_slice(&64u32.to_le_bytes());
    image[10..12].copy_from_slice(&24u16.to_le_bytes());
    image[16..24].copy_from_slice(&64u64.to_le_bytes());
    image[24..26].copy_from_slice(&1u16.to_le_bytes());
    image[26..34].copy_from_slice(&1u64.to_le_bytes());
    seal(&mut image, 0, 34);
    image[64..68].copy_from_slice(b"BTLF");
    image[69] = record_type::HUGE_INDIRECT;
    image[70..78].copy_from_slice(&96u64.to_le_bytes());
    image[78..86].copy_from_slice(&u64::MAX.to_le_bytes());
    image[86..94].copy_from_slice(&7u64.to_le_bytes());
    seal(&mut image, 64, 94);

    let error = read_huge_object(
        &MemCursor::from_bytes(image),
        &fractal_header(0, 4),
        7,
        &ParseContext::new(8, 8),
    )
    .expect_err("u64::MAX HUGE-object length must not be allocated");
    assert_resource_limit(&error, "fractal heap huge object");
}

#[path = "adversarial_input/nested_datatype.rs"]
mod nested_datatype;

/// An honest chunk read is unaffected by the byte ceiling.
#[test]
fn well_formed_chunk_read_is_unaffected() {
    let payload = b"uncompressed chunk data";
    let source = MemCursor::from_bytes(payload.to_vec());
    let location = ChunkLocation {
        address: 0,
        size: payload.len() as u64,
        filter_mask: 0,
    };
    let registry = consus_compression::DefaultCodecRegistry::new();

    let data = read_chunk_raw(&source, &location, payload.len(), &[], 1, &registry, None)
        .expect("a well-formed chunk read must succeed");
    assert_eq!(data, payload);
}

// ---------------------------------------------------------------------------
// Fix 3 — malformed HUGE-object B-tree descent
// ---------------------------------------------------------------------------

/// The B-tree of a heap with huge objects, whose root has no records.
fn huge_object_index(node_size: u32, depth: u16) -> BTreeV2Header {
    BTreeV2Header {
        record_type: record_type::HUGE_INDIRECT,
        node_size,
        record_size: 24,
        depth,
        root_address: 0,
        root_num_records: 0,
        split_percent: 98,
        merge_percent: 40,
        total_records: 1,
    }
}

/// A self-referential HUGE-object child must not lead to a recursion that
/// overflows the process stack. Each step goes one level down, so a node that
/// is its own child is read once more, as a leaf, which it is not.
#[test]
fn huge_object_search_rejects_self_referential_child() {
    let mut node = vec![0u8; 40];
    node[..4].copy_from_slice(b"BTIN");
    node[5] = record_type::HUGE_INDIRECT;
    // With zero records, the first child pointer starts immediately after the
    // six-byte internal-node header. It points back to this same node, and a
    // byte for the record count follows it.
    node[6..14].copy_from_slice(&0u64.to_le_bytes());
    seal(&mut node, 0, 15);
    let source = MemCursor::from_bytes(node);
    let ctx = ParseContext::new(8, 8);
    let error = find_huge_object_record(&source, 0, &huge_object_index(40, 1), 7, &ctx)
        .expect_err("a node cannot be its own leaf");
    assert!(
        matches!(&error, Error::InvalidFormat { message } if message.contains("BTLF")),
        "{error:?}"
    );

    let deep = huge_object_index(40, u16::MAX);
    let error = find_huge_object_record(&source, 0, &deep, 7, &ctx)
        .expect_err("65535 levels are above the budget");
    assert_resource_limit(&error, "depth of the HUGE-object index");
}

/// A truncated HUGE-object internal node with no child pointers must return a
/// format error rather than underflowing `len() - 1`.
#[test]
fn huge_object_search_rejects_empty_child_table() {
    let mut node = vec![0u8; 10];
    node[..4].copy_from_slice(b"BTIN");
    node[5] = record_type::HUGE_INDIRECT;
    seal(&mut node, 0, 6);
    let source = MemCursor::from_bytes(node);
    let index = huge_object_index(10, 1);
    let error = find_huge_object_record(&source, 0, &index, 7, &ParseContext::new(8, 8))
        .expect_err("empty child table must be rejected");
    assert!(
        matches!(error, Error::InvalidFormat { .. }),
        "empty HUGE-object child table: expected invalid format, got {error:?}"
    );
}

#[path = "adversarial_input/metadata.rs"]
mod metadata;

/// The retained `fuzz_hdf5_parser` crash replays without panicking.
///
/// `crash-c1d0c4d8fe81006f54b9c70923df027535377fbc`, found by CI run
/// 35558013774, reaches an array datatype whose extents multiply past
/// `usize` and panicked with "attempt to multiply with overflow" inside
/// `Datatype::element_size`. The bound belongs in the size computation
/// (asserted value-semantically in consus-core's `unit_datatype`); this
/// asserts the end-to-end property the fuzzer asserts -- that the whole
/// parser path over hostile bytes terminates by returning, not by panicking.
///
/// The input is committed as a named corpus seed, so the fuzzer replays it on
/// every run as well.
#[test]
fn retained_array_extent_overflow_crash_replays_without_panic() {
    let seed = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/corpus/fuzz_hdf5_parser/seed-array-extent-product-overflow");
    let data =
        std::fs::read(&seed).unwrap_or_else(|e| panic!("corpus seed {}: {e}", seed.display()));

    // The same sequence the fuzz target drives, with the same discards: only
    // a panic is a failure, and reaching the end is the assertion.
    let cursor = MemCursor::from_bytes(data);
    let Ok(file) = Hdf5File::open(cursor) else {
        panic!("the seed parses as HDF5; a rejection here would stop exercising the path")
    };
    let Ok(entries) = file.list_root_group() else {
        return;
    };
    for (_name, addr, _link_type) in &entries {
        let _ = file.dataset_at(*addr);
        let _ = file.attributes_at(*addr);
        let _ = file.read_chunked_dataset_all_bytes(*addr);
    }
}
