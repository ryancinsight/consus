//! Narrow native access checks for protected replacement only.
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::path::Path;
use tempfile::{Builder, NamedTempFile};

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub(crate) use windows::{Policy, matches_name};

fn unsupported() -> io::Error {
    io::Error::new(
        ErrorKind::Unsupported,
        "unsupported staged file access policy",
    )
}

pub(crate) fn open(path: &Path, write: bool) -> io::Result<File> {
    #[cfg(windows)]
    windows::check_name(path)?;
    if !fs::symlink_metadata(path)?.is_file() {
        return Err(ErrorKind::InvalidInput.into());
    }
    let mut options = File::options();
    options.read(true).write(write);
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use rustix::fs::OFlags;
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(windows_sys::Win32::Storage::FileSystem::FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    if write {
        return Err(unsupported());
    }
    let file = options.open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(ErrorKind::InvalidInput.into());
    }
    #[cfg(windows)]
    windows::check_leaf(&meta)?;
    Ok(file)
}

impl Policy {
    pub(crate) fn verify(&self, file: &File) -> io::Result<()> {
        #[cfg(windows)]
        let actual = Self::snapshot(file)?;
        #[cfg(unix)]
        let actual = Self::read(file)?;
        if actual != *self {
            #[cfg(windows)]
            return Err(self.mismatch(&actual));
            #[cfg(unix)]
            return Err(io::Error::new(
                ErrorKind::PermissionDenied,
                "staged access mismatch",
            ));
        }
        Ok(())
    }
}

#[cfg(unix)]
#[derive(PartialEq, Eq)]
pub(crate) struct Policy {
    uid: u32,
    gid: u32,
    mode: u32,
}

#[cfg(unix)]
impl Policy {
    pub(crate) fn read(file: &File) -> io::Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let meta = file.metadata()?;
        let mode = meta.mode() & 0o7777;
        if !meta.is_file() || meta.nlink() != 1 || mode & 0o7600 != 0o600 {
            return Err(unsupported());
        }
        check_acl(file)?;
        Ok(Self {
            uid: meta.uid(),
            gid: meta.gid(),
            mode,
        })
    }

    pub(crate) fn create(
        &self,
        builder: &Builder<'_, '_>,
        parent: &Path,
    ) -> io::Result<NamedTempFile> {
        use std::os::unix::fs::PermissionsExt;
        let temp = builder.tempfile_in(parent)?;
        let file = temp.as_file();
        // In particular, never chmod an inherited POSIX ACL and unmask a
        // named entry. Check both the initial inode and the final result.
        let initial = Self::read(file)?;
        if (initial.uid, initial.gid) != (self.uid, self.gid) || initial.mode != 0o600 {
            return Err(unsupported());
        }
        if self.mode != initial.mode {
            file.set_permissions(fs::Permissions::from_mode(self.mode))?;
        }
        Ok(temp)
    }
}

#[cfg(target_os = "linux")]
fn check_acl(file: &File) -> io::Result<()> {
    // Linux exposes access ACLs as system.posix_acl_access. Conservatively
    // reject all visible xattrs, including security labels and capabilities.
    if rustix::fs::flistxattr_query(file)? != 0 {
        return Err(unsupported());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn check_acl(file: &File) -> io::Result<()> {
    use std::ffi::{c_int, c_void};
    use std::os::fd::AsRawFd;
    unsafe extern "C" {
        fn acl_get_fd(fd: c_int) -> *mut c_void;
        fn acl_free(acl: *mut c_void) -> c_int;
    }
    // SAFETY: the borrowed descriptor stays live. Darwin returns an owned
    // ACL or null with errno. Free a returned ACL exactly once, never inspect it.
    let acl = unsafe { acl_get_fd(file.as_raw_fd()) };
    if acl.is_null() {
        let error = io::Error::last_os_error();
        if error.kind() == ErrorKind::NotFound {
            return Ok(());
        }
        return Err(error);
    }
    // SAFETY: non-null allocation from acl_get_fd above.
    unsafe {
        acl_free(acl);
    }
    Err(unsupported())
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn check_acl(_: &File) -> io::Result<()> {
    Err(unsupported())
}
