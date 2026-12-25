//! Memory that text takes to load, against the size of the file.
//!
//! scipy counts characters in the shape of UTF-8 text, so a character outside
//! the Basic Multilingual Plane widens the matrix. That must not cost an
//! allocation for each row, of which a small compressed file can have millions.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use consus_mat::{MatArray, MatError, MatFile, loadmat_bytes};

thread_local! {
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, with the bytes and allocations of each thread counted.
struct Counting;

fn grow(bytes: usize) {
    CURRENT.set(CURRENT.get().wrapping_add(bytes));
    PEAK.set(PEAK.get().max(CURRENT.get()));
    COUNT.set(COUNT.get() + 1);
}

fn shrink(bytes: usize) {
    CURRENT.set(CURRENT.get().saturating_sub(bytes));
}

// SAFETY: each method forwards its arguments unchanged to `System`, which meets
// the contract of `GlobalAlloc`. The counters are plain thread-local cells that
// allocate nothing and have no destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grow(layout.size());
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        grow(layout.size());
        // SAFETY: the caller upholds `GlobalAlloc::alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Both blocks may exist while the contents move.
        grow(size);
        shrink(layout.size());
        // SAFETY: the caller upholds `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(pointer, layout, size) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        shrink(layout.size());
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

struct Cost {
    peak: usize,
    allocations: usize,
}

fn load(file: &[u8]) -> (Result<MatFile, MatError>, Cost) {
    let before = CURRENT.get();
    PEAK.set(before);
    COUNT.set(0);
    let loaded = loadmat_bytes(file);
    let cost = Cost {
        peak: PEAK.get() - before,
        allocations: COUNT.get(),
    };
    (loaded, cost)
}

/// A v5 file with one char array of `rows * columns` characters: U+1F600, then
/// `a`s, stored as miUTF8 with a shape that counts characters.
fn text_file(rows: usize, columns: usize) -> Vec<u8> {
    fn element(file: &mut Vec<u8>, mi_type: u32, parts: &[&[u8]]) {
        let length: usize = parts.iter().map(|part| part.len()).sum();
        file.extend(mi_type.to_le_bytes());
        file.extend((length as u32).to_le_bytes());
        for part in parts {
            file.extend_from_slice(part);
        }
        file.resize(file.len().next_multiple_of(8), 0);
    }
    let letters = vec![b'a'; rows * columns - 1];
    let mut file = vec![b' '; 128];
    file[124..].copy_from_slice(b"\x00\x01IM");
    let content = 16 + 16 + 16 + 8 + (4 + letters.len()).next_multiple_of(8);
    file.extend(14u32.to_le_bytes());
    file.extend((content as u32).to_le_bytes());
    let shape = [rows as i32, columns as i32].map(i32::to_le_bytes);
    element(&mut file, 6, &[&4u32.to_le_bytes(), &[0; 4]]);
    element(&mut file, 5, &[&shape[0], &shape[1]]);
    element(&mut file, 1, &[b"text"]);
    element(&mut file, 16, &["\u{1F600}".as_bytes(), &letters]);
    file
}

#[test]
fn widened_text_takes_a_fixed_number_of_allocations() {
    let mut allocations = Vec::new();
    for (rows, columns) in [(1000, 20), (200_000, 20), (1_000_000, 1)] {
        let (loaded, cost) = load(&text_file(rows, columns));
        let loaded = loaded.expect("text file");
        let MatArray::Char(text) = &loaded.variables[0].1 else {
            panic!("expected Char");
        };
        assert_eq!(text.shape, [rows, columns + 1]);
        let row = |row| text.row_to_string_lossy(row).expect("row");
        assert_eq!(row(0), "\u{1F600}".to_owned() + &"a".repeat(columns - 1));
        assert_eq!(row(rows - 1), "a".repeat(columns) + " ");

        // The result, and at most two numbers for each row beside it.
        let result = 2 * rows * (columns + 1);
        let bound = result + 8 * rows + 1024;
        assert!(cost.peak <= bound, "{} > {bound}", cost.peak);
        allocations.push(cost.allocations);
    }
    assert!(
        allocations.iter().all(|&count| count < 32),
        "{allocations:?}"
    );
}

/// The result would take 2^25 + 2 units, more than the 64 MiB of the budget.
#[test]
fn text_that_widens_past_the_budget_is_refused_before_it_is_allocated() {
    let (loaded, cost) = load(&text_file((1 << 24) + 1, 1));
    // Not `expect_err`, which would print 16 million elements.
    let Err(error) = loaded else {
        panic!("the padded matrix is over the budget");
    };
    assert!(matches!(error, MatError::InvalidFormat(_)), "{error:?}");
    assert!(error.to_string().contains("padded for surrogate pairs"));
    assert!(cost.peak < 4096, "{}", cost.peak);
}
