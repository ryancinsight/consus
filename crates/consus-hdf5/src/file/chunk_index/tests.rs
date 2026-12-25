//! Conditions on an index that a file from an HDF5 library does not meet.
//!
//! `tests/chunk_index.rs` reads the indexes that libhdf5 writes.

use super::*;
use crate::{btree::v2::record_type, dataset::layout::ChunkIndex};
use consus_core::ParseBudget;

const ROOT: u64 = 0x100;

fn layout(index: ChunkIndex) -> ChunkedLayout {
    ChunkedLayout {
        version: 4,
        dims: vec![1, 1],
        index,
        address: ROOT,
        partial_unfiltered: false,
    }
}

/// A block with its checksum.
fn block(signature: [u8; 4], content: &[u8]) -> Vec<u8> {
    let mut block = [&signature[..], &[0], content].concat();
    let checksum = Lookup3::compute(&block);
    block.extend_from_slice(&checksum.to_le_bytes());
    block
}

fn grid(ctx: &ParseContext, extents: &[usize]) -> ChunkGrid {
    ChunkGrid::new(ctx, extents, &vec![1; extents.len()], 1).expect("grid")
}

fn limits(values: &[Option<u64>]) -> Limits {
    let mut limits = [Some(1); MAX_RANK];
    limits[..values.len()].copy_from_slice(values);
    limits
}

/// Decode the first block of an index, which has to have this content.
fn first_block(
    index: ChunkIndex,
    ctx: &ParseContext,
    grid: &ChunkGrid,
    limits: &Limits,
    content: &[u8],
) -> Result<Option<Block>> {
    let mut walk = IndexWalk::new(&layout(index), grid, limits, ctx)?;
    let header = walk.next_block()?.expect("header");
    assert_eq!((header.address, header.length), (ROOT, content.len()));
    walk.accept(&header, content)?;
    walk.next_block()
}

fn fixed_header(count: u64) -> Vec<u8> {
    let fields = [
        &[0, 8, 10][..],
        &count.to_le_bytes(),
        &0x200u64.to_le_bytes(),
    ];
    block(*b"FAHD", &fields.concat())
}

/// An 8-byte entry size and a hostile element count: rejected before the data
/// block is asked for.
#[test]
fn fixed_array_with_another_element_count_is_rejected() {
    let ctx = ParseContext::new(8, 8);
    let grid = grid(&ctx, &[3]);
    let limits = limits(&[Some(3)]);
    let read = |count| {
        first_block(
            ChunkIndex::FixedArray,
            &ctx,
            &grid,
            &limits,
            &fixed_header(count),
        )
    };
    let data = read(3).expect("the grid").expect("data block");
    // Signature to class (6), header address, three elements, checksum.
    assert_eq!((data.address, data.length), (0x200, 6 + 8 + 3 * 8 + 4));
    for count in [0, 2, 4, u64::MAX] {
        assert!(
            matches!(read(count), Err(Error::InvalidFormat { .. })),
            "{count}"
        );
    }
}

/// A maximum extent that is consistent with a huge element count.
#[test]
fn a_block_above_the_budget_is_not_asked_for() {
    let ctx = ParseContext::new(8, 8);
    let grid = grid(&ctx, &[3]);
    for count in [1 << 40, u64::MAX - 1] {
        let next = first_block(
            ChunkIndex::FixedArray,
            &ctx,
            &grid,
            &limits(&[Some(count)]),
            &fixed_header(count),
        );
        assert!(
            matches!(next, Err(Error::ResourceLimit { .. })),
            "{count}: {next:?}"
        );
    }
}

#[test]
fn extensible_array_needs_one_unlimited_axis() {
    let ctx = ParseContext::new(8, 8);
    let grid = grid(&ctx, &[2, 2]);
    for (values, valid) in [
        ([Some(2), Some(2)], false),
        ([None, None], false),
        ([None, Some(2)], true),
        ([Some(2), None], true),
        // Below the current extent.
        ([Some(1), None], false),
    ] {
        let walk = IndexWalk::new(
            &layout(ChunkIndex::ExtensibleArray),
            &grid,
            &limits(&values),
            &ctx,
        );
        assert_eq!(walk.is_ok(), valid, "{values:?}");
    }
}

/// Header fields outside the conditions of `H5EA__hdr_create`.
#[test]
fn extensible_array_parameters_are_checked() {
    let ctx = ParseContext::new(8, 8);
    let grid = grid(&ctx, &[2]);
    let limits = limits(&[None]);
    let read = |parameters: [u8; 7]| {
        let fields = [&parameters[..], &[0; 48], &0x200u64.to_le_bytes()];
        first_block(
            ChunkIndex::ExtensibleArray,
            &ctx,
            &grid,
            &limits,
            &block(*b"EAHD", &fields.concat()),
        )
    };
    // Class, element size, max bits, index elements, min elements, min pointers,
    // page bits: the values of libhdf5.
    let valid = [0, 8, 32, 4, 16, 4, 10];
    let index = read(valid).expect("libhdf5 header").expect("index block");
    // Four elements, 2 (4 - 1) data blocks, and 1 + 32 - 4 - 4 super blocks.
    assert_eq!(index.length, 6 + 8 + 4 * 8 + (6 + 25) * 8 + 4);
    for (field, value) in [
        (0, 1),
        (0, 2),
        (1, 7),
        (2, 0),
        (2, 3),
        (2, 65),
        (4, 0),
        (4, 3),
        (5, 0),
        (5, 1),
        (5, 3),
        (6, 1),
        (6, 33),
    ] {
        let mut parameters = valid;
        parameters[field] = value;
        assert!(
            matches!(read(parameters), Err(Error::InvalidFormat { .. })),
            "field {field} = {value}"
        );
    }
}

/// A tree of 61 nodes, each the two children of the one above, has 2^60 paths.
/// The bytes read end the walk.
#[test]
fn tree_v2_with_shared_nodes_ends_at_the_byte_limit() {
    let budget = ParseBudget::new(4096, 1024, 64);
    let ctx = ParseContext::with_budget(8, 8, budget);
    let grid = grid(&ctx, &[2]);
    let record = [&0x1000u64.to_le_bytes()[..], &0u64.to_le_bytes()].concat();
    let header = |depth: u16| {
        let fields = [
            &[record_type::CHUNK_V4_NON_FILTERED][..],
            &2048u32.to_le_bytes(),
            &16u16.to_le_bytes(),
            &depth.to_le_bytes(),
            &[100, 40],
            &0x200u64.to_le_bytes(),
            &1u16.to_le_bytes(),
            &1u64.to_le_bytes(),
        ];
        block(*b"BTHD", &fields.concat())
    };

    let mut walk =
        IndexWalk::new(&layout(ChunkIndex::BTreeV2), &grid, &limits(&[None]), &ctx).expect("walk");
    let error = loop {
        let next = match walk.next_block() {
            Ok(Some(next)) => next,
            other => panic!("ended without an error: {other:?}"),
        };
        let leaf = 6 + 16 + 4;
        let content = if next.address == ROOT {
            header(60)
        } else if next.length == leaf {
            block(*b"BTLF", &[&[10][..], &record].concat())
        } else {
            // One record between two pointers to the node of the next level,
            // with one record in each. The second count has the other bytes.
            let mut pointer = 0x200u64.to_le_bytes().to_vec();
            pointer.push(1);
            pointer.resize((next.length - leaf) / 2, 0);
            let fields = [&[10][..], &record, &pointer, &pointer];
            block(*b"BTIN", &fields.concat())
        };
        assert_eq!(next.length, content.len());
        if let Err(error) = walk.accept(&next, &content) {
            break error;
        }
    };
    assert!(
        matches!(
            error,
            Error::ResourceLimit {
                what: "chunk index bytes",
                ..
            }
        ),
        "{error:?}"
    );

    let next = first_block(
        ChunkIndex::BTreeV2,
        &ctx,
        &grid,
        &limits(&[None]),
        &header(u16::MAX),
    );
    assert!(matches!(next, Err(Error::ResourceLimit { .. })), "{next:?}");
}

/// A record twice, in a tree or not in order, does not make up for a missing
/// chunk.
#[test]
fn a_repeated_key_does_not_complete_the_grid() {
    let ctx = ParseContext::new(8, 8);
    let grid = grid(&ctx, &[2]);
    let complete = |cells: &[usize]| {
        let index = layout(ChunkIndex::BTreeV1);
        let mut walk = IndexWalk::new(&index, &grid, &limits(&[None]), &ctx).expect("walk");
        for &cell in cells {
            walk.push_key(ChunkRecord {
                cell,
                address: 0,
                size: 1,
                mask: 0,
            })
            .expect("record");
        }
        walk.finish().complete
    };
    assert!(complete(&[0, 1]));
    for cells in [&[][..], &[0], &[1], &[0, 0], &[1, 1], &[0, 1, 1]] {
        assert!(!complete(cells), "{cells:?}");
    }
}

/// Every number and its cell, for an unlimited axis in each position, against
/// the definition: row-major over the maximum, with the unlimited axis first.
#[test]
fn array_numbers_are_row_major_over_the_maximum() {
    let ctx = ParseContext::new(8, 8);
    let counts = [2usize, 3, 4];
    let maximum = [5u64, 3, 6];
    let grid = grid(&ctx, &counts);
    for unlimited in [None, Some(0), Some(1), Some(2)] {
        let mut values = maximum.map(Some);
        let mut axes = vec![0usize, 1, 2];
        let order = if let Some(axis) = unlimited {
            values[axis] = None;
            axes.remove(axis);
            axes.insert(0, axis);
            ArrayOrder::extensible(&grid, &limits(&values)).expect("order")
        } else {
            ArrayOrder::fixed(&grid, &limits(&values)).expect("order")
        };
        let mut end = 0;
        let mut inside = 0;
        for cell in 0..grid.cells {
            let coordinate = [cell / 12, cell / 4 % 3, cell % 4];
            let number = axes.iter().fold(0, |number, &axis| {
                number * maximum[axis] + coordinate[axis] as u64
            });
            assert_eq!(order.index(&grid, cell), Some(number));
            assert_eq!(order.cell(&grid, number), Some(cell));
            end = end.max(number + 1);
        }
        assert_eq!(order.end, end);
        for number in 0..end + 10 {
            inside += usize::from(order.cell(&grid, number).is_some());
        }
        assert_eq!(inside, grid.cells, "numbers of other chunks have a cell");
    }
}
