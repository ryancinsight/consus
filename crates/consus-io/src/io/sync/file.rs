//! `std::fs::File` implementation of positioned I/O traits.
//!
//! ## Design
//!
//! Implements `ReadAt`, `WriteAt`, `Length`, and `Truncate` for
//! `std::fs::File`. `ReadAt` uses the positioned read of the platform:
//! `pread` on Unix and `ReadFile` with an offset on Windows. `WriteAt` seeks
//! and writes.
//!
//! ## Thread Safety
//!
//! `ReadAt::read_at` passes the position with each system call and does not
//! depend on the cursor of the file, so threads may read one `File` at the same
//! time. A `try_clone` of a file would not give that: the clones share one
//! cursor. `WriteAt` requires `&mut self` and is therefore single-threaded by
//! Rust's borrow rules.
//!
//! On Unix a read leaves the cursor in place. Elsewhere it moves the cursor,
//! which matters to code that uses the cursor of the same file at the same time:
//! [`std::io::Read`], or a `write_at` through a clone.

use std::fs::File;
use std::io::{Seek, Write};

use consus_core::{Error, Result};

use crate::io::traits::{Length, ReadAt, Truncate, WriteAt};

impl ReadAt for File {
    /// Read exactly `buf.len()` bytes at the given offset.
    ///
    /// The result does not depend on other reads of the same file, in this
    /// thread or another.
    ///
    /// # Errors
    ///
    /// [`Error::Io`], with the kind
    /// [`UnexpectedEof`](std::io::ErrorKind::UnexpectedEof) when the file ends
    /// before `buf` is full.
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        read_exact_at(self, pos, buf).map_err(Error::Io)
    }
}

/// Fill `buf` from `pos`, over as many `pread` calls as that takes.
#[cfg(unix)]
fn read_exact_at(file: &File, pos: u64, buf: &mut [u8]) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, pos)
}

/// Fill `buf` from `pos`. One call may return fewer bytes than asked for, and 0
/// at the end of the file.
///
/// Windows takes the offset as an `i64` and gives negative values meanings of
/// their own: -2 is the cursor. No file reaches past `i64::MAX`.
#[cfg(windows)]
fn read_exact_at(file: &File, mut pos: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::ErrorKind;
    use std::os::windows::fs::FileExt;

    while !buf.is_empty() {
        if i64::try_from(pos).is_err() {
            return Err(ErrorKind::InvalidInput.into());
        }
        match file.seek_read(buf, pos) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(read) => {
                buf = &mut buf[read..];
                pos = pos
                    .checked_add(read as u64)
                    .ok_or(ErrorKind::InvalidInput)?;
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Fill `buf` from `pos` where the standard library has no positioned read.
///
/// The cursor is shared, so only one thread at a time may move it and read.
#[cfg(not(any(unix, windows)))]
fn read_exact_at(mut file: &File, pos: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, SeekFrom};
    use std::sync::{Mutex, PoisonError};

    static CURSOR: Mutex<()> = Mutex::new(());
    let _cursor = CURSOR.lock().unwrap_or_else(PoisonError::into_inner);
    file.seek(SeekFrom::Start(pos))?;
    file.read_exact(buf)
}

impl WriteAt for File {
    fn write_at(&mut self, pos: u64, buf: &[u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        self.seek(std::io::SeekFrom::Start(pos))
            .map_err(Error::Io)?;
        self.write_all(buf).map_err(Error::Io)?;
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        Write::flush(self).map_err(Error::Io)?;
        Ok(())
    }
}

impl Length for File {
    fn len(&self) -> Result<u64> {
        let meta = self.metadata().map_err(Error::Io)?;
        Ok(meta.len())
    }
}

impl Truncate for File {
    fn set_len(&mut self, size: u64) -> Result<()> {
        File::set_len(self, size).map_err(Error::Io)?;
        Ok(())
    }
}

// File now satisfies RandomAccess via blanket impl.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::traits::RandomAccess;

    /// `File` satisfies `RandomAccess`.
    #[test]
    fn file_is_random_access() {
        fn _assert(_: &dyn RandomAccess) {}
    }

    /// Write-then-read round-trip via temp file.
    #[test]
    fn file_write_read_roundtrip() {
        let dir = std::env::temp_dir();
        let path = dir.join("consus_io_test_roundtrip.bin");
        // Ensure cleanup
        let _cleanup = scopeguard(&path);

        let mut file = File::create(&path).expect("create must succeed");
        let payload = b"consus file I/O test payload";
        file.write_at(0, payload).expect("write must succeed");
        WriteAt::flush(&mut file).expect("flush must succeed");

        let file_r = File::open(&path).expect("open must succeed");
        let mut buf = vec![0u8; payload.len()];
        file_r.read_at(0, &mut buf).expect("read must succeed");
        assert_eq!(&buf, payload);
    }

    /// `Length::len` returns file size.
    #[test]
    fn file_length() {
        let dir = std::env::temp_dir();
        let path = dir.join("consus_io_test_length.bin");
        let _cleanup = scopeguard(&path);

        let mut file = File::create(&path).expect("create must succeed");
        file.write_at(0, &[0u8; 128]).expect("write must succeed");
        WriteAt::flush(&mut file).expect("flush must succeed");

        assert_eq!(Length::len(&file).unwrap(), 128);
    }

    /// `Truncate::set_len` truncates file.
    #[test]
    fn file_truncate() {
        let dir = std::env::temp_dir();
        let path = dir.join("consus_io_test_truncate.bin");
        let _cleanup = scopeguard(&path);

        let mut file = File::create(&path).expect("create must succeed");
        file.write_at(0, &[0xAA; 100]).expect("write must succeed");
        WriteAt::flush(&mut file).expect("flush must succeed");

        file.set_len(50).expect("set_len must succeed");
        assert_eq!(Length::len(&file).unwrap(), 50);
    }

    /// Helper: remove a temp file on drop.
    fn scopeguard(path: &std::path::Path) -> impl Drop + '_ {
        struct Guard<'a>(&'a std::path::Path);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(self.0);
            }
        }
        Guard(path)
    }
}
