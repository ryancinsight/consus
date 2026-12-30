//! Publication for regular files in trusted, stable local directories.
//! All writers must cooperate. File locks cannot exclude arbitrary external
//! renames or writes in the last check-to-rename interval. See the README.
#![forbid(unsafe_code)]

#[cfg(feature = "protected")]
use crate::access::Policy;
#[cfg(all(windows, feature = "protected"))]
use crate::access::matches_name;
use crate::{ReadAt, WriteAt};
use same_file::Handle;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use tempfile::{Builder, NamedTempFile};

/// How to publish. Neither policy truncates, unlinks or follows a destination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Fail if another entry exists, including a late arrival.
    Create,
    /// Publish a new file, replacing a regular file if present.
    Replace,
}

/// The target is already visible in every variant. Do not retry blindly.
#[derive(Debug)]
#[must_use]
pub enum Published {
    /// Both file and parent directory synchronization succeeded.
    Synced,
    /// File synchronized. No portable parent sync on this platform.
    FileOnly,
    /// File synchronized, but parent sync failed after publication.
    DirectorySyncFailed(io::Error),
}

/// Read-only positioned access without exposing a cloneable writable handle.
#[derive(Clone, Copy)]
pub struct View<'a>(&'a File);

impl ReadAt for View<'_> {
    fn read_at(&self, pos: u64, buf: &mut [u8]) -> consus_core::Result<()> {
        self.0.read_at(pos, buf)
    }
}

impl<'a> View<'a> {
    /// Borrow an ordinary file for read-only inspection.
    pub fn from_file(file: &'a File) -> Self {
        Self(file)
    }

    /// Physical length in bytes.
    pub fn size(self) -> io::Result<u64> {
        Ok(self.0.metadata()?.len())
    }
}

fn absolute(path: &Path) -> io::Result<PathBuf> {
    let name = path.file_name().ok_or(ErrorKind::InvalidInput)?;
    let parent = path.parent().ok_or(ErrorKind::InvalidInput)?;
    let parent = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    Ok(parent.canonicalize()?.join(name))
}

fn regular(path: &Path) -> io::Result<Handle> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(ErrorKind::InvalidInput.into());
    }
    Handle::from_file(File::open(path)?)
}

/// Open only a regular file without following the final link or reparse point.
/// The parent directory must be trusted and stable. Missing files return NotFound.
#[cfg(feature = "protected")]
pub fn open_regular(path: impl AsRef<Path>) -> io::Result<File> {
    crate::access::open(path.as_ref(), false)
}

fn conflict() -> io::Error {
    io::Error::other("staged write conflict: source or destination changed")
}

#[derive(PartialEq, Eq)]
struct Stamp {
    size: u64,
    modified: SystemTime,
    digest: [u8; 32],
}

fn stamp(file: &File) -> io::Result<Stamp> {
    let before = file.metadata()?;
    let size = before.len();
    let modified = before.modified()?;
    let mut digest = Sha256::new();
    // Keep small amendments off the heap. Large files still stream in
    // bounded blocks, including the second digest under the source lock.
    let mut small = [0; 4096];
    let mut large;
    let scratch: &mut [u8] = if size <= small.len() as u64 {
        &mut small
    } else {
        large = vec![0; size.min(64 * 1024) as usize];
        &mut large
    };
    let mut pos = 0;
    while pos < size {
        let n = usize::try_from(size - pos)
            .unwrap_or(usize::MAX)
            .min(scratch.len());
        let block = &mut scratch[..n];
        file.read_at(pos, block).map_err(io::Error::other)?;
        digest.update(block);
        pos += n as u64;
    }
    let after = file.metadata()?;
    if after.len() != size || after.modified()? != modified {
        return Err(conflict());
    }
    Ok(Stamp {
        size,
        modified,
        digest: digest.finalize().into(),
    })
}

/// A source pinned before decoding. Read from its view, never reopen the
/// pathname to decode. In-place writes can affect reads until commit, so
/// consumers must verify the decoded format and discard on any error.
pub struct Source {
    path: PathBuf,
    handle: Handle,
    original: Stamp,
}

impl Source {
    /// Pin identity and fingerprint a regular file, before any edits.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = absolute(path.as_ref())?;
        let handle = regular(&path)?;
        let original = stamp(handle.as_file())?;
        Ok(Self {
            path,
            handle,
            original,
        })
    }

    /// Read through the original handle.
    pub fn view(&self) -> View<'_> {
        View(self.handle.as_file())
    }

    /// Stage a guarded rewrite of this exact path.
    pub fn amend(self) -> io::Result<StagedWrite> {
        let path = self.path.clone();
        StagedWrite::new(path, Mode::Replace).map(|stage| stage.guard(self))
    }

    fn lock_and_check(&self, checked_at_install: bool) -> io::Result<()> {
        let file = self.handle.as_file();
        file.try_lock()?;
        if stamp(file)? != self.original
            || (!checked_at_install && regular(&self.path)? != self.handle)
        {
            return Err(conflict());
        }
        Ok(())
    }
}

// Check a name against a live pinned file. On Unix an lstat and fstat
// suffice, since the open descriptor prevents inode reuse. Never follow
// a substituted final link or open a replacement device for this check.
#[cfg(all(unix, feature = "protected"))]
fn matches_name(path: &Path, pinned: &File) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let entry = fs::symlink_metadata(path)?;
    let expected = pinned.metadata()?;
    Ok(entry.is_file() && entry.dev() == expected.dev() && entry.ino() == expected.ino())
}

/// Owned positioned sink. Drop abandons the transaction. A failed write
/// poisons the sink. Discard it on any producer or validation error too.
pub struct StagedWrite {
    temp: NamedTempFile,
    target: PathBuf,
    mode: Mode,
    source: Option<Source>,
    failed: bool,
    #[cfg(feature = "protected")]
    protected: Option<(Handle, Policy)>,
}

impl WriteAt for StagedWrite {
    fn write_at(&mut self, pos: u64, buf: &[u8]) -> consus_core::Result<()> {
        let result = self.temp.as_file_mut().write_at(pos, buf);
        self.failed |= result.is_err();
        result
    }

    fn flush(&mut self) -> consus_core::Result<()> {
        let result = WriteAt::flush(self.temp.as_file_mut());
        self.failed |= result.is_err();
        result
    }
}

struct Stream<'a>(&'a mut StagedWrite);

impl Write for Stream<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let result = self.0.temp.as_file_mut().write(bytes);
        self.0.failed |= result
            .as_ref()
            .is_err_and(|e| e.kind() != ErrorKind::Interrupted)
            || (!bytes.is_empty() && matches!(result, Ok(0)));
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        let result = Write::flush(self.0.temp.as_file_mut());
        self.0.failed |= result.is_err();
        result
    }
}

impl StagedWrite {
    /// Allocate a dot-prefixed temporary in a trusted directory.
    pub fn new(path: impl AsRef<Path>, mode: Mode) -> io::Result<Self> {
        let target = absolute(path.as_ref())?;
        let temp = Self::sibling(&target, |builder, parent| {
            #[cfg(unix)]
            let temp = builder.tempfile_in(parent)?;
            #[cfg(windows)]
            let temp = builder.make_in(parent, |path| {
                use std::os::windows::fs::OpenOptionsExt;
                const HIDDEN: u32 = 2;
                File::options()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .attributes(HIDDEN)
                    .open(path)
            })?;
            Ok(temp)
        })?;
        Ok(Self {
            temp,
            target,
            mode,
            source: None,
            failed: false,
            #[cfg(feature = "protected")]
            protected: None,
        })
    }

    fn sibling(
        target: &Path,
        create: impl FnOnce(&Builder<'_, '_>, &Path) -> io::Result<NamedTempFile>,
    ) -> io::Result<NamedTempFile> {
        let parent = target.parent().ok_or(ErrorKind::InvalidInput)?;
        let mut builder = Builder::new();
        builder.prefix(".consus-").rand_bytes(16);
        create(&builder, parent)
    }

    /// Require an existing writable regular file and preserve its supported access
    /// policy. Failure never falls back to ordinary replacement or creation.
    /// See the platform limits in the crate README. Attach a Source guard for
    /// content-sensitive edits. Keep the directory and access policy stable.
    #[cfg(feature = "protected")]
    pub fn replace_preserving(path: impl AsRef<Path>) -> io::Result<Self> {
        let target = absolute(path.as_ref())?;
        let file = crate::access::open(&target, true)?;
        let policy = Policy::read(&file)?;
        let original = Handle::from_file(file)?;
        let temp = Self::sibling(&target, |builder, parent| policy.create(builder, parent))?;
        policy.verify(temp.as_file())?;
        if !matches_name(&target, original.as_file())? {
            return Err(conflict());
        }
        policy.verify(original.as_file())?;
        Ok(Self {
            temp,
            target,
            mode: Mode::Replace,
            source: None,
            failed: false,
            protected: Some((original, policy)),
        })
    }

    /// Sequential adapter at the current cursor. Use exclusively during encoding,
    /// as positioned operations can move the cursor. Flush any outer buffer and
    /// abandon the transaction on every producer error.
    pub fn stream(&mut self) -> impl Write + '_ {
        Stream(self)
    }

    /// Require the designated source to match its snapshot at commit.
    pub fn guard(mut self, source: Source) -> Self {
        self.source = Some(source);
        self
    }

    /// Inspect the unpublished output before committing.
    pub fn view(&self) -> View<'_> {
        View(self.temp.as_file())
    }

    /// Flush and sync, check the guard under lock, then publish once.
    /// An error means publication did not succeed on a supported local FS.
    pub fn commit(self) -> io::Result<Published> {
        self.publish(File::sync_all, File::sync_all)
    }

    /// Flush and publish without requesting file or directory synchronization.
    /// Provides process-interruption safety only. Use commit for durability.
    pub fn commit_visible(self) -> io::Result<()> {
        self.install(|_| Ok(()))
    }

    fn publish(
        self,
        sync_file: fn(&File) -> io::Result<()>,
        sync_dir: fn(&File) -> io::Result<()>,
    ) -> io::Result<Published> {
        #[cfg(unix)]
        let dir = File::open(self.target.parent().ok_or(ErrorKind::InvalidInput)?)?;
        self.install(sync_file)?;
        #[cfg(unix)]
        return Ok(match sync_dir(&dir) {
            Ok(()) => Published::Synced,
            Err(error) => Published::DirectorySyncFailed(error),
        });
        #[cfg(windows)]
        {
            let _ = sync_dir;
            Ok(Published::FileOnly)
        }
    }

    fn matches_entry(&self, path: &Path, pinned: &File) -> io::Result<bool> {
        #[cfg(feature = "protected")]
        if self.protected.is_some() {
            return matches_name(path, pinned);
        }
        Ok(Handle::from_file(pinned.try_clone()?)? == regular(path)?)
    }

    fn install(mut self, sync_file: fn(&File) -> io::Result<()>) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("staged sink had an earlier write failure"));
        }
        Write::flush(self.temp.as_file_mut())?;
        sync_file(self.temp.as_file())?;
        let opened = match self.mode {
            Mode::Create => None,
            #[cfg(feature = "protected")]
            Mode::Replace if self.protected.is_some() => None,
            Mode::Replace => match regular(&self.target) {
                Ok(handle) => Some(handle),
                Err(e) if e.kind() == ErrorKind::NotFound => None,
                Err(e) => return Err(e),
            },
        };
        // Protected writes already pin the exact writable target. Lock that
        // inode and revalidate its name immediately before the rename.
        let current = opened.as_ref();
        #[cfg(feature = "protected")]
        let current = current.or_else(|| self.protected.as_ref().map(|(old, _)| old));
        // Try, never wait on a second file (crossed source/destination pairs).
        // Lock the old inode through rename. A stale waiter must recheck identity.
        if let Some(old) = current
            && self.source.as_ref().is_none_or(|s| s.handle != *old)
        {
            old.as_file().try_lock()?;
        }
        if let Some(source) = &self.source {
            // Only a same-path, same-inode guard shares the final name
            // check. A distinct source (even a hard link) needs its own.
            let same = source.path == self.target && current == Some(&source.handle);
            source.lock_and_check(same)?;
        }
        match self.matches_entry(self.temp.path(), self.temp.as_file()) {
            Ok(true) => {}
            result => {
                // An inaccessible entry could also be a substitution.
                // Only unlink a sibling whose identity we could verify.
                self.temp.disable_cleanup(true);
                return Err(result.err().unwrap_or_else(conflict));
            }
        }
        #[cfg(feature = "protected")]
        if let Some((original, policy)) = &self.protected {
            policy.verify(original.as_file())?;
            policy.verify(self.temp.as_file())?;
        }
        if let Some(old) = current {
            #[cfg(feature = "protected")]
            let same = if self.protected.is_some() {
                matches_name(&self.target, old.as_file())?
            } else {
                regular(&self.target)? == *old
            };
            #[cfg(not(feature = "protected"))]
            let same = regular(&self.target)? == *old;
            if !same {
                return Err(conflict());
            }
            #[cfg(unix)]
            self.temp.persist(&self.target).map_err(|e| e.error)?;
            #[cfg(windows)]
            {
                // MoveFileExW alone cannot replace the pinned destination.
                // Keep normalizes the hidden attribute. std retries access
                // denied with FileRenameInfoEx and POSIX rename semantics.
                // Never close the old handles or unlink the destination.
                let (file, path) = self.temp.keep().map_err(|e| e.error)?;
                if let Err(error) = fs::rename(&path, &self.target) {
                    drop(file);
                    let _ = fs::remove_file(path);
                    return Err(error);
                }
            }
        } else {
            // Even replace must not bypass another writer's lock by racing
            // a concurrent create between the missing-file check and rename.
            self.temp
                .persist_noclobber(&self.target)
                .map_err(|e| e.error)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fail(_: &File) -> io::Result<()> {
        Err(io::Error::other("injected sync failure"))
    }

    #[test]
    fn visible_commit_still_checks_the_guard() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("visible");
        StagedWrite::new(&path, Mode::Create)?.commit_visible()?;
        let edit = Source::open(&path)?.amend()?;
        fs::write(&path, b"changed")?;
        assert!(edit.commit_visible().is_err());
        assert_eq!(fs::read(&path)?, b"changed");
        Ok(())
    }

    #[test]
    fn sync_errors_are_phase_specific() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("existing");
        fs::write(&path, b"old")?;
        let stage = StagedWrite::new(&path, Mode::Replace)?;
        assert!(stage.publish(fail, File::sync_all).is_err());
        assert_eq!(fs::read(&path)?, b"old");
        let stage = StagedWrite::new(&path, Mode::Replace)?;
        let outcome = stage.publish(File::sync_all, fail)?;
        #[cfg(unix)]
        assert!(matches!(outcome, Published::DirectorySyncFailed(_)));
        #[cfg(windows)]
        assert!(matches!(outcome, Published::FileOnly));
        assert!(fs::read(&path)?.is_empty());
        Ok(())
    }

    #[test]
    fn refused_and_abandoned_stages_are_removed() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("new");
        let mut stage = StagedWrite::new(&path, Mode::Create)?;
        assert!(stage.temp.path().starts_with(dir.path().canonicalize()?));
        assert!(!path.exists());
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            assert_ne!(stage.temp.as_file().metadata()?.file_attributes() & 2, 0);
        }
        assert!(stage.write_at(u64::MAX, b"x").is_err());
        assert!(stage.commit().is_err());
        drop(StagedWrite::new(&path, Mode::Replace)?);
        assert_eq!(fs::read_dir(dir.path())?.count(), 0);
        let late = StagedWrite::new(&path, Mode::Create)?;
        fs::write(&path, b"winner")?;
        assert_eq!(late.commit().unwrap_err().kind(), ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&path)?, b"winner");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn designated_source_checks_identity_and_bytes() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("source");
        let target = dir.path().join("output");
        for change in 0..3 {
            fs::write(&path, b"original")?;
            let original = path.metadata()?.modified()?;
            let stage = StagedWrite::new(&target, Mode::Create)?.guard(Source::open(&path)?);
            if change == 0 {
                fs::write(&path, b"modified")?;
            } else {
                fs::remove_file(&path)?;
                if change == 1 {
                    fs::write(&path, b"original")?;
                }
            }
            if path.exists() {
                File::options()
                    .write(true)
                    .open(&path)?
                    .set_modified(original)?;
            }
            assert!(stage.commit().is_err());
            assert!(!target.exists());
        }
        Ok(())
    }

    #[test]
    fn pinned_reader_keeps_the_previous_generation() -> io::Result<()> {
        use std::io::Read;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("file");
        fs::write(&path, b"first")?;
        let mut reader = File::open(&path)?;
        let mut stage = Source::open(&path)?.amend()?;
        stage.write_at(0, b"second").map_err(io::Error::other)?;
        let _published = stage.commit()?;
        let mut old = Vec::new();
        reader.read_to_end(&mut old)?;
        assert_eq!(old, b"first");
        assert_eq!(fs::read(&path)?, b"second");
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            assert_eq!(path.metadata()?.file_attributes() & 2, 0);
        }
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn sharing_violation_preserves_target_and_cleans_stage() -> io::Result<()> {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("file");
        fs::write(&path, b"first")?;
        // Permit reads and writes but deny delete sharing.
        let _reader = File::options().read(true).share_mode(3).open(&path)?;
        let stage = StagedWrite::new(&path, Mode::Replace)?;
        assert!(stage.commit().is_err());
        assert_eq!(fs::read(&path)?, b"first");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn two_amends_cannot_both_win() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let p = dir.path().join("file");
        fs::write(&p, b"initial")?;
        let a = Source::open(&p)?.amend()?;
        let b = Source::open(&p)?.amend()?;
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let commit = |mut s: StagedWrite, data: &[u8]| {
                s.write_at(0, data).unwrap();
                barrier.wait();
                s.commit().is_ok()
            };
            let first = scope.spawn(move || commit(a, b"left"));
            let second = commit(b, b"right");
            assert_ne!(first.join().unwrap(), second);
            assert_eq!(
                fs::read(p).unwrap(),
                if second { &b"right"[..] } else { b"left" }
            );
        });
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_are_never_followed() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let real = dir.path().join("data");
        let link = dir.path().join("alias");
        fs::write(&real, b"unchanged")?;
        std::os::unix::fs::symlink(&real, &link)?;
        assert!(Source::open(&link).is_err());
        assert!(StagedWrite::new(&link, Mode::Replace)?.commit().is_err());
        assert!(link.is_symlink());
        assert_eq!(fs::read(real)?, b"unchanged");
        Ok(())
    }
}
