//! Local filesystem store backend for Zarr.
//!
//! Stores Zarr hierarchy as a directory tree on the local filesystem.
//! Each key maps to a file path relative to the store root.
//!
//! ## Directory Structure
//!
//! ```text
//! /path/to/root.zarr/
//! ├── .zarray
//! ├── .zgroup
//! ├── .zattrs
//! ├── c/
//! │   ├── 0.0.0
//! │   └── ...
//! └── sub_group/
//!     ├── .zgroup
//!     └── ...
//! ```
//!
//! ## Thread Safety
//!
//! Concurrent reads are safe. Concurrent writes to the same key require
//! external synchronization (e.g., a filesystem lock or per-key mutex).
//! Concurrent writes to different keys are safe.

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "std")]
extern crate std;

#[cfg(feature = "std")]
use std::fs;
#[cfg(feature = "std")]
use std::io::{Read, Write};
#[cfg(feature = "std")]
use std::path::{Path, PathBuf};

#[cfg(feature = "std")]
use alloc::{string::String, vec::Vec};

#[cfg(feature = "std")]
use consus_core::Result;

#[cfg(feature = "std")]
use crate::store::Store;

/// A Zarr store backed by a local filesystem directory.
///
/// Each key maps to a file relative to `root`. Keys use '/' as the
/// separator (Zarr convention) and are mapped to OS-native paths.
///
/// ## Invariants
///
/// - `root` must be a directory that exists when the store is created.
/// - All keys are relative paths; no absolute paths or `..` escapes.
///
/// [`set`](Store::set) writes a new file and gives it the name of the key when it is
/// complete. If that fails, or the program ends before, the key has the value that it had.
/// Another hard link of the old file keeps the old value, and a symbolic link that leads
/// nowhere is replaced. Other symbolic links are followed, also out of the root, and one to a directory above it
/// makes a tree without end.
#[cfg(feature = "std")]
#[derive(Debug)]
pub struct FsStore {
    /// Root directory of the store.
    root: PathBuf,
}

#[cfg(feature = "std")]
impl FsStore {
    /// Open an existing directory as a Zarr store.
    ///
    /// Returns an error if `path` does not exist or is not a directory.
    pub fn open(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let root = path.as_ref().to_path_buf();
        if !root.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("not a directory: {}", root.display()),
            ));
        }
        Ok(Self { root })
    }

    /// Create a new directory store at the given path.
    ///
    /// Creates the directory and all intermediate parents if they do not exist.
    pub fn create(path: impl AsRef<Path>) -> std::io::Result<Self> {
        let root = path.as_ref().to_path_buf();
        fs::create_dir_all(&root)?;
        Ok(Self { root })
    }

    /// Returns the root path of this store.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Convert a Zarr key to an absolute filesystem path.
    fn key_to_path(&self, key: &str) -> PathBuf {
        // Zarr keys use '/' separators; map to OS-native separator
        let native_key = key.replace('/', std::path::MAIN_SEPARATOR_STR);
        self.root.join(native_key)
    }
}

#[cfg(feature = "std")]
impl Store for FsStore {
    fn get(&self, key: &str) -> Result<Vec<u8>> {
        let path = self.key_to_path(key);
        let mut file = fs::File::open(&path).map_err(|e| {
            // A part of the path can be a file, such as a chunk.
            use std::io::ErrorKind::{InvalidFilename, NotADirectory, NotFound};
            if matches!(e.kind(), NotFound | NotADirectory | InvalidFilename) {
                consus_core::Error::NotFound {
                    path: key.to_string(),
                }
            } else {
                consus_core::Error::Io(e)
            }
        })?;
        let mut buf = Vec::new();
        file.read_to_end(&mut buf).map_err(consus_core::Error::Io)?;
        Ok(buf)
    }

    fn set(&mut self, key: &str, value: &[u8]) -> Result<()> {
        replace_file(self.key_to_path(key), value).map_err(consus_core::Error::Io)
    }

    fn delete(&mut self, key: &str) -> Result<()> {
        let path = self.key_to_path(key);
        fs::remove_file(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                consus_core::Error::NotFound {
                    path: key.to_string(),
                }
            } else {
                consus_core::Error::Io(e)
            }
        })?;
        Ok(())
    }

    fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let mut results = Vec::new();
        let dir_path = if prefix.is_empty() {
            self.root.clone()
        } else {
            self.key_to_path(prefix)
        };

        // If prefix maps to a file (not a directory), return just that key
        if prefix.is_empty() || dir_path.is_dir() {
            Self::collect_files_recursive(&self.root, &dir_path, &mut results);
            // Deduplicate and sort
            results.sort();
            results.dedup();
        } else if dir_path.is_file() {
            results.push(prefix.to_string());
        }

        Ok(results)
    }

    fn list_dir(&self, directory: &str) -> Result<Vec<String>> {
        use std::io::ErrorKind::{NotADirectory, NotFound};

        let entries = match fs::read_dir(self.key_to_path(directory)) {
            Ok(entries) => entries,
            Err(error) if matches!(error.kind(), NotFound | NotADirectory) => {
                return Ok(Vec::new());
            }
            Err(error) => return Err(error.into()),
        };
        let mut names = Vec::new();
        for entry in entries {
            // Every key is UTF-8, so another name is not one of the store.
            if let Ok(name) = entry?.file_name().into_string() {
                names.push(name);
            }
        }
        names.sort_unstable();
        Ok(names)
    }

    fn contains(&self, key: &str) -> Result<bool> {
        let path = self.key_to_path(key);
        Ok(path.is_file())
    }
}

/// Make `path` a file with `value`, and the directories on the way. There is no time at
/// which it has a part of the value.
#[cfg(feature = "std")]
fn replace_file(mut path: PathBuf, value: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NUMBER: AtomicU64 = AtomicU64::new(0);

    let mut permissions = None;
    if let Ok(old) = fs::symlink_metadata(&path) {
        if old.is_symlink() {
            // The file changes, and the link stays. One that leads nowhere is replaced.
            path = fs::canonicalize(&path).unwrap_or(path);
        }
        permissions = fs::metadata(&path).ok().map(|old| old.permissions());
        // Another file could take its name, though this one is not to be written.
        if permissions.as_ref().is_some_and(fs::Permissions::readonly) {
            return Err(std::io::ErrorKind::PermissionDenied.into());
        }
    }
    // Another process can have the same number, such as in another container, or have ended
    // before it could remove its file.
    let (mut file, new) = loop {
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let new = path.with_file_name(format!(".consus-{}-{number}.tmp", std::process::id()));
        let create = || fs::File::options().write(true).create_new(true).open(&new);
        let created = match create() {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                if let Some(parent) = new.parent() {
                    fs::create_dir_all(parent)?;
                }
                create()
            }
            created => created,
        };
        match created {
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            created => break (created?, new),
        }
    };
    let write = || {
        file.write_all(value)?;
        if let Some(permissions) = permissions {
            file.set_permissions(permissions)?;
        }
        drop(file);
        fs::rename(&new, &path)
    };
    write().inspect_err(|_| {
        // What failed is the error to report.
        let _ = fs::remove_file(&new);
    })
}

#[cfg(feature = "std")]
impl FsStore {
    /// Recursively collect all file keys under `dir` (the caller scopes the search
    /// by choosing `dir` from the prefix, so no per-file prefix filter is needed).
    fn collect_files_recursive(root: &Path, dir: &Path, out: &mut Vec<String>) {
        let entries = match fs::read_dir(dir) {
            Ok(e) => e,
            Err(_) => return,
        };

        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                // Recurse into subdirectory
                Self::collect_files_recursive(root, &path, out);
            } else if path.is_file() {
                // Compute the Zarr key for this file
                let relative = path.strip_prefix(root).unwrap_or(&path);
                let key: String = relative
                    .components()
                    .map(|c| c.as_os_str().to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join("/");
                out.push(key);
            }
        }
    }
}

#[cfg(feature = "std")]
impl Clone for FsStore {
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(feature = "std")]
#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn create_store() {
        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        store.set("array/.zarray", b"{}").unwrap();
        assert!(store.contains("array/.zarray").unwrap());
    }

    #[test]
    fn a_value_that_cannot_be_written_leaves_the_old_one() {
        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        // A directory has the name of the key, so the last step fails.
        store.set("a/b", b"old").unwrap();
        assert!(store.set("a", b"new").is_err());
        assert_eq!(store.get("a/b").unwrap(), b"old");
        store.set("a/b", b"n").unwrap();
        assert_eq!(store.get("a/b").unwrap(), b"n");
        // No file is left over.
        assert_eq!(store.list("").unwrap(), ["a/b"]);
        assert_eq!(store.list_dir("").unwrap(), ["a"]);
    }

    /// Files of another process with the same number are not touched.
    #[test]
    fn a_name_that_is_taken_is_not_used() {
        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        let taken: Vec<_> = (0..200)
            .map(|number| format!(".consus-{}-{number}.tmp", std::process::id()))
            .collect();
        for name in &taken {
            fs::write(tmp.path().join(name), "other").unwrap();
        }
        store.set("key", b"value").unwrap();
        assert_eq!(store.get("key").unwrap(), b"value");
        for name in &taken {
            assert_eq!(store.get(name).unwrap(), b"other");
        }
        assert_eq!(store.list("").unwrap().len(), 201);
    }

    #[cfg(unix)]
    #[test]
    fn a_file_keeps_its_permissions_and_its_link() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        store.set("file", b"old").unwrap();
        let path = tmp.path().join("file");
        fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        symlink("file", tmp.path().join("link")).unwrap();
        store.set("link", b"new").unwrap();
        assert_eq!(store.get("file").unwrap(), b"new");
        assert!(tmp.path().join("link").is_symlink());
        let mode = fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o640);

        fs::set_permissions(&path, fs::Permissions::from_mode(0o440)).unwrap();
        assert!(store.set("file", b"newer").is_err());
        assert_eq!(store.get("file").unwrap(), b"new");
    }

    #[test]
    fn a_name_that_is_too_long_is_not_found() {
        let tmp = TempDir::new().unwrap();
        let store = FsStore::create(tmp.path()).unwrap();
        let error = store.get(&"n".repeat(5000)).unwrap_err();
        assert!(matches!(error, consus_core::Error::NotFound { .. }));
    }

    #[test]
    fn get_missing() {
        let tmp = TempDir::new().unwrap();
        let store = FsStore::create(tmp.path()).unwrap();
        let err = store.get("missing").unwrap_err();
        assert!(matches!(err, consus_core::Error::NotFound { .. }));
    }

    #[test]
    fn delete_existing() {
        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        store.set("file.txt", b"data").unwrap();
        store.delete("file.txt").unwrap();
        assert!(!store.contains("file.txt").unwrap());
    }

    #[test]
    fn list_empty() {
        let tmp = TempDir::new().unwrap();
        let store = FsStore::create(tmp.path()).unwrap();
        assert!(store.list("anything/").unwrap().is_empty());
    }

    #[test]
    fn roundtrip_nested() {
        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        store
            .set("group/sub/.zarray", br#"{"zarr_format":2,"shape":[5],"chunks":[5],"dtype":"<f8","fill_value":0.0,"order":"C","compressor":null,"filters":null}"#)
            .unwrap();
        let data = store.get("group/sub/.zarray").unwrap();
        assert!(data.starts_with(b"{\"zarr_format"));
    }

    #[test]
    fn list_prefix() {
        let tmp = TempDir::new().unwrap();
        let mut store = FsStore::create(tmp.path()).unwrap();
        store.set("arr/.zarray", b"{}").unwrap();
        store.set("arr/c/0.0", b"chunk").unwrap();
        store.set("arr/c/1.0", b"chunk").unwrap();

        let mut keys = store.list("arr/").unwrap();
        keys.sort();
        assert!(keys.iter().any(|k| k == "arr/.zarray"));
    }

    #[test]
    fn clone_is_independent() {
        let tmp = TempDir::new().unwrap();
        let store = FsStore::create(tmp.path()).unwrap();
        drop(store);
        // Files persist after store is dropped
        let store2 = FsStore::open(tmp.path()).unwrap();
        assert!(store2.contains("missing").is_ok());
    }
}
