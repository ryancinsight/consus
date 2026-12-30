#![cfg(all(
    feature = "protected",
    any(target_os = "linux", target_os = "macos", windows)
))]
use consus_io::staged::{Mode, Source, StagedWrite};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Write;

thread_local! {
    static CURRENT: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
    static COUNT: Cell<usize> = const { Cell::new(0) };
    static REQUESTED: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, with the bytes and allocations of each thread counted.
struct Counting;

fn grow(bytes: usize) {
    REQUESTED.set(REQUESTED.get().wrapping_add(bytes));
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

#[test]
fn bounded_guard_scratch() -> std::io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("guard");
    for bytes in [4096, 1024 * 1024, 8 * 1024 * 1024] {
        let payload = vec![42; bytes];
        std::fs::write(&path, &payload)?;
        for protected in [false, true] {
            let base = CURRENT.get();
            PEAK.set(base);
            COUNT.set(0);
            REQUESTED.set(0);
            let source = Source::open(&path)?;
            let stage = if protected {
                StagedWrite::replace_preserving(&path)?
            } else {
                StagedWrite::new(&path, Mode::Replace)?
            };
            let mut write = stage.guard(source);
            write.stream().write_all(&payload)?;
            write.commit_visible()?;
            let peak = PEAK.get() - base;
            let attempts = COUNT.get();
            let requested = REQUESTED.get();
            eprintln!(
                "guard_bytes={bytes} protected={protected} attempts={attempts} requested={requested} peak={peak}"
            );
            // Typical synthetic descriptors and short paths. Payload storage
            // is outside this interval. Count both blocks during resize.
            assert!(peak < if bytes == 4096 { 64 * 1024 } else { 128 * 1024 });
            assert_eq!(std::fs::read(&path)?, payload);
        }
    }
    Ok(())
}
