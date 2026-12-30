//! Use the source descriptor at exclusive creation. Applying it to an
//! already-openable stage would leave previously acquired handles usable.
use super::{Builder, File, NamedTempFile, Path, fs, io, unsupported};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::ptr::null_mut;
use windows_sys::Win32::{
    Foundation::{ERROR_INSUFFICIENT_BUFFER, GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE},
    Security::{
        Authorization::{SE_FILE_OBJECT, SetSecurityInfo},
        DACL_SECURITY_INFORMATION, GROUP_SECURITY_INFORMATION, GetKernelObjectSecurity,
        GetSecurityDescriptorDacl, LABEL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION,
        PROTECTED_DACL_SECURITY_INFORMATION, SE_DACL_AUTO_INHERITED, SE_DACL_PRESENT,
        SE_DACL_PROTECTED, SECURITY_ATTRIBUTES,
    },
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CREATE_NEW, CreateFileW, FILE_ATTRIBUTE_DIRECTORY,
        FILE_ATTRIBUTE_ENCRYPTED, FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_READONLY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT, FILE_READ_ATTRIBUTES,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle,
        GetVolumeInformationByHandleW, WRITE_DAC,
    },
    System::SystemServices::FILE_PERSISTENT_ACLS,
};

pub(super) fn check_name(path: &Path) -> io::Result<()> {
    if path
        .file_name()
        .is_none_or(|s| s.encode_wide().any(|c| c == u16::from(b':')))
    {
        return Err(unsupported());
    }
    Ok(())
}

pub(super) fn check_leaf(meta: &fs::Metadata) -> io::Result<()> {
    if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(unsupported());
    }
    Ok(())
}

// Native self-relative descriptors have DWORD alignment. Compare the entire
// returned descriptor, including control bits and ordered ACEs. A harmless
// normalization can therefore cause refusal. Do not loosen this to ACE counts.
#[derive(PartialEq, Eq)]
pub(crate) struct Policy {
    descriptor: Vec<u32>,
    label: Vec<u32>,
}

fn descriptor(file: &File, info: u32) -> io::Result<Vec<u32>> {
    let mut size = 0;
    // Most descriptors fit in this stack buffer. Avoid two kernel
    // transitions for every policy and label on the common path.
    let mut short = [0u32; 128];
    // SAFETY: live handle and aligned writable storage of the given size.
    let result = unsafe {
        GetKernelObjectSecurity(
            file.as_raw_handle(),
            info,
            short.as_mut_ptr().cast(),
            size_of_val(&short) as u32,
            &raw mut size,
        )
    };
    if result == 0 {
        let error = io::Error::last_os_error();
        if error.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) {
            return Err(error);
        }
    }
    if !(20..=256 * 1024).contains(&size) || !size.is_multiple_of(4) {
        return Err(unsupported());
    }
    if result != 0 {
        return short
            .get(..(size / 4) as usize)
            .map(<[u32]>::to_vec)
            .ok_or_else(unsupported);
    }
    let mut words = vec![0; (size / 4) as usize];
    let mut written = 0;
    // SAFETY: live handle and aligned storage of exactly size bytes.
    if unsafe {
        GetKernelObjectSecurity(
            file.as_raw_handle(),
            info,
            words.as_mut_ptr().cast(),
            size,
            &raw mut written,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if written != size {
        return Err(unsupported());
    }
    Ok(words)
}

fn information(file: &File) -> io::Result<BY_HANDLE_FILE_INFORMATION> {
    let mut stat = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: borrowed live file handle and writable output.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &raw mut stat) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(stat)
}

// The pinned handle prevents ID reuse. An attributes-only reopen with
// OPEN_REPARSE_POINT inspects the entry itself, never its referent.
pub(crate) fn matches_name(path: &Path, pinned: &File) -> io::Result<bool> {
    check_name(path)?;
    let entry = File::options()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let actual = information(&entry)?;
    let expected = information(pinned)?;
    Ok(
        actual.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT) == 0
            && actual.dwVolumeSerialNumber == expected.dwVolumeSerialNumber
            && actual.nFileIndexHigh == expected.nFileIndexHigh
            && actual.nFileIndexLow == expected.nFileIndexLow,
    )
}

// A pinned local file cannot move between volumes. Check the filesystem
// capability once on each handle, but always reread mutable policy and
// link count both before writing and at publication.
fn require_persistent_acls(file: &File) -> io::Result<()> {
    let mut flags = 0;
    // SAFETY: live handle, writable flags and null optional buffers.
    if unsafe {
        GetVolumeInformationByHandleW(
            file.as_raw_handle(),
            null_mut(),
            0,
            null_mut(),
            null_mut(),
            &raw mut flags,
            null_mut(),
            0,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    if flags & FILE_PERSISTENT_ACLS == 0 {
        return Err(unsupported());
    }
    Ok(())
}

impl Policy {
    pub(super) fn mismatch(&self, actual: &Self) -> io::Error {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "staged access mismatch (control {:04x} -> {:04x}, descriptor words {} -> {}, label match {})",
                self.descriptor[0] >> 16,
                actual.descriptor[0] >> 16,
                self.descriptor.len(),
                actual.descriptor.len(),
                self.label == actual.label
            ),
        )
    }

    pub(crate) fn read(file: &File) -> io::Result<Self> {
        require_persistent_acls(file)?;
        Self::snapshot(file)
    }

    pub(super) fn snapshot(file: &File) -> io::Result<Self> {
        let stat = information(file)?;
        if stat.nNumberOfLinks != 1
            || stat.dwFileAttributes
                & (FILE_ATTRIBUTE_REPARSE_POINT
                    | FILE_ATTRIBUTE_ENCRYPTED
                    | FILE_ATTRIBUTE_READONLY)
                != 0
        {
            return Err(unsupported());
        }
        let sd = descriptor(
            file,
            OWNER_SECURITY_INFORMATION | GROUP_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
        )?;
        // SECURITY_DESCRIPTOR_RELATIVE begins with revision, reserved, control,
        // then the owner, group, SACL and DACL offsets. Reject absent/null DACLs.
        if (sd[0] >> 16) as u16 & SE_DACL_PRESENT == 0 || sd[1] == 0 || sd[2] == 0 || sd[4] == 0 {
            return Err(unsupported());
        }
        Ok(Self {
            descriptor: sd,
            label: descriptor(file, LABEL_SECURITY_INFORMATION)?,
        })
    }

    pub(crate) fn create(
        &self,
        builder: &Builder<'_, '_>,
        parent: &Path,
    ) -> io::Result<NamedTempFile> {
        let protected = (self.descriptor[0] >> 16) as u16 & SE_DACL_PROTECTED != 0;
        let auto = protected && (self.descriptor[0] >> 16) as u16 & SE_DACL_AUTO_INHERITED != 0;
        let mut requested = protected.then(|| self.descriptor.clone());
        let security = requested
            .as_mut()
            .map_or(null_mut(), |sd| sd.as_mut_ptr().cast());
        let attributes = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            // An unprotected file must exactly match ordinary inheritance.
            // Reject any mismatch while the stage is still empty.
            lpSecurityDescriptor: security,
            bInheritHandle: 0,
        };
        let temp = builder.make_in(parent, |path| {
            let name: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
            // SAFETY: name is NUL-terminated, both attributes and its optional
            // aligned, unmodified kernel descriptor live throughout CreateFileW.
            let handle = unsafe {
                CreateFileW(
                    name.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE | if auto { WRITE_DAC } else { 0 },
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    &raw const attributes,
                    CREATE_NEW,
                    FILE_ATTRIBUTE_HIDDEN,
                    null_mut(),
                )
            };
            if handle == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: transfer this fresh owned handle exactly once.
            Ok(unsafe { File::from_raw_handle(handle) })
        })?;
        require_persistent_acls(temp.as_file())?;
        if auto {
            // CREATE_NEW installs the protected DACL but can clear its
            // auto-inheritance bookkeeping. Reapply that same protected
            // DACL through the empty stage handle to retain the control bit.
            // Never apply anything to the destination. The caller compares
            // the full descriptor before returning the sink.
            let (mut present, mut defaulted, mut acl) = (0, 0, null_mut());
            // SAFETY: the live descriptor copy backs the returned ACL.
            if unsafe {
                GetSecurityDescriptorDacl(
                    security,
                    &raw mut present,
                    &raw mut acl,
                    &raw mut defaulted,
                )
            } == 0
            {
                return Err(io::Error::last_os_error());
            }
            if present == 0 || acl.is_null() {
                return Err(unsupported());
            }
            // SAFETY: owned empty file handle and validated ACL, with
            // owner, group and SACL left untouched.
            let result = unsafe {
                SetSecurityInfo(
                    temp.as_file().as_raw_handle(),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                    null_mut(),
                    null_mut(),
                    acl,
                    null_mut(),
                )
            };
            if result != 0 {
                return Err(io::Error::from_raw_os_error(result as i32));
            }
        }
        Ok(temp)
    }
}
