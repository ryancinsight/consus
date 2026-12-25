//! Positioned reads of one `File` from many threads.
//!
//! `ReadAt::read_at` takes `&self`, and the HDF5 reader shares its source
//! between threads. A read must not depend on what the others do.

#![cfg(feature = "std")]

use consus_core::Error;
use consus_io::ReadAt;
use std::io::{ErrorKind, Write};

/// Numbers in the file, each 8 bytes and equal to its position.
const COUNT: u64 = 1 << 16;

fn numbered() -> std::fs::File {
    let mut file = tempfile::tempfile().expect("temporary file");
    let bytes: Vec<u8> = (0..COUNT).flat_map(u64::to_le_bytes).collect();
    file.write_all(&bytes).expect("write");
    file
}

/// Eight threads read numbers at random positions, alone and in runs longer than
/// a page. A read through a shared cursor gives the numbers of another thread in
/// most cases.
#[test]
fn concurrent_reads_are_independent() {
    const THREADS: u64 = 8;
    const READS: u64 = 5_000;

    let file = numbered();
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let file = &file;
            scope.spawn(move || {
                // Numerical Recipes, "Quick and Dirty" generator.
                let mut state = u32::try_from(thread).expect("small");
                let mut buffer = [0u8; 8 * 1000];
                for read in 0..READS {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let run = if read % 8 == 0 { 1000 } else { 1 };
                    let first = u64::from(state >> 8) % (COUNT - run);
                    let length = usize::try_from(8 * run).expect("small");
                    file.read_at(8 * first, &mut buffer[..length])
                        .unwrap_or_else(|e| panic!("thread {thread}, number {first}: {e:?}"));
                    for (number, bytes) in (first..).zip(buffer[..length].chunks_exact(8)) {
                        let value = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
                        assert_eq!(value, number, "thread {thread}");
                    }
                }
            });
        }
    });
}

/// A read that reaches past the end fails, also when it starts there, and also
/// at a position that no file has.
#[test]
fn a_read_past_the_end_is_an_error() {
    let file = numbered();
    let end = 8 * COUNT;
    let mut buffer = [0u8; 16];
    file.read_at(end - 16, &mut buffer).expect("the last bytes");
    assert_eq!(buffer[8..], (COUNT - 1).to_le_bytes());
    for position in [end - 15, end - 1, end, end + 1, 1 << 40] {
        let result = file.read_at(position, &mut buffer);
        assert!(
            matches!(&result, Err(Error::Io(e)) if e.kind() == ErrorKind::UnexpectedEof),
            "{position}: {result:?}"
        );
    }
    // Windows takes the offset as an `i64`, where -2 is the cursor of the file.
    for position in [1 << 63, u64::MAX - 4, u64::MAX - 1, u64::MAX] {
        let result = file.read_at(position, &mut buffer);
        assert!(
            matches!(result, Err(Error::Io(_))),
            "{position}: {result:?}"
        );
    }
    file.read_at(end + 1, &mut []).expect("no bytes");
}

/// On Unix a read leaves the cursor of the file where it was. On Windows
/// `seek_read` moves it.
#[cfg(unix)]
#[test]
fn a_read_leaves_the_cursor() {
    use std::io::{Read, Seek, SeekFrom};

    let mut file = numbered();
    file.seek(SeekFrom::Start(80)).expect("seek");
    file.read_at(8 * 1000, &mut [0; 24]).expect("read");
    let mut next = [0; 8];
    file.read_exact(&mut next).expect("read at the cursor");
    assert_eq!(u64::from_le_bytes(next), 10);
}
