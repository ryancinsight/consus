//! Use the source descriptor at exclusive creation. Applying it to an
//! already-openable stage would leave previously acquired handles usable.
use super::{Builder, File, NamedTempFile, Path, fs, io, unsupported};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle};
use std::ptr::null_mut;
use windows_sys::Win32::{
    Foundation::{ERROR_INSUFFICIENT_BUFFER, GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE},
    Security::{
        DACL_SECURITY_INFORMATION, GROUP_SECURITY_INFORMATION, GetKernelObjectSecurity,
        LABEL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION, SE_DACL_AUTO_INHERIT_REQ,
        SE_DACL_AUTO_INHERITED, SE_DACL_PRESENT, SE_DACL_PROTECTED, SECURITY_ATTRIBUTES,
        SetSecurityDescriptorControl,
    },
    Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, CREATE_NEW, CreateFileW, FILE_ATTRIBUTE_ENCRYPTED,
        FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_READONLY, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, GetFileInformationByHandle,
        GetVolumeInformationByHandleW,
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
    // SAFETY: live borrowed handle, null size probe and writable length.
    let result = unsafe {
        GetKernelObjectSecurity(file.as_raw_handle(), info, null_mut(), 0, &raw mut size)
    };
    let error = io::Error::last_os_error();
    if result != 0 || error.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) {
        return Err(error);
    }
    if !(20..=256 * 1024).contains(&size) || !size.is_multiple_of(4) {
        return Err(unsupported());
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
        let meta = file.metadata()?;
        check_leaf(&meta)?;
        if meta.file_attributes() & (FILE_ATTRIBUTE_ENCRYPTED | FILE_ATTRIBUTE_READONLY) != 0 {
            return Err(unsupported());
        }
        let mut flags = 0;
        let mut stat = BY_HANDLE_FILE_INFORMATION::default();
        let handle = file.as_raw_handle();
        // SAFETY: live handle, writable outputs and null optional buffers.
        if unsafe {
            GetVolumeInformationByHandleW(
                handle,
                null_mut(),
                0,
                null_mut(),
                null_mut(),
                &raw mut flags,
                null_mut(),
                0,
            ) == 0
                || GetFileInformationByHandle(handle, &raw mut stat) == 0
        } {
            return Err(io::Error::last_os_error());
        }
        if flags & FILE_PERSISTENT_ACLS == 0 || stat.nNumberOfLinks != 1 {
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
        // Request automatic-inheritance bookkeeping when the original
        // has it. Keep SE_DACL_PROTECTED and every ACE intact, then
        // compare the actual resulting descriptor before exposing a sink.
        let mut requested;
        let security = if protected {
            requested = self.descriptor.clone();
            let sd = requested.as_mut_ptr().cast();
            if (requested[0] >> 16) as u16 & SE_DACL_AUTO_INHERITED != 0
                // SAFETY: owned writable copy of the aligned kernel descriptor.
                && unsafe { SetSecurityDescriptorControl(sd, SE_DACL_AUTO_INHERIT_REQ, SE_DACL_AUTO_INHERIT_REQ) } == 0
            {
                return Err(io::Error::last_os_error());
            }
            sd
        } else {
            null_mut()
        };
        let attributes = SECURITY_ATTRIBUTES {
            nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
            // An unprotected file must exactly match ordinary inheritance.
            // Reject any mismatch while the stage is still empty.
            lpSecurityDescriptor: security,
            bInheritHandle: 0,
        };
        builder.make_in(parent, |path| {
            let name: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
            // SAFETY: name is NUL-terminated, both attributes and its optional
            // aligned, unmodified kernel descriptor live throughout CreateFileW.
            let handle = unsafe {
                CreateFileW(
                    name.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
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
        })
    }
}
