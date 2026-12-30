#![cfg(all(
    feature = "protected",
    any(target_os = "linux", target_os = "macos", windows)
))]

use consus_io::staged::{Mode, Source, StagedWrite, open_regular};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

fn sibling(path: &Path) -> PathBuf {
    let files: Vec<_> = fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(".consus-")
        })
        .collect();
    assert_eq!(files.len(), 1);
    files[0].clone()
}

#[test]
fn required_existing_and_guarded_publication() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("graph.tmp");
    assert!(StagedWrite::replace_preserving(&path).is_err());
    let mut first = StagedWrite::new(&path, Mode::Create)?;
    first.stream().write_all(b"first")?;
    first.commit_visible()?;
    let source = Source::open(&path)?;
    let mut edit = StagedWrite::replace_preserving(&path)?.guard(source);
    edit.stream().write_all(b"never")?;
    fs::write(&path, b"other")?;
    assert!(edit.commit_visible().is_err());
    assert_eq!(fs::read(&path)?, b"other");
    let mut edit = StagedWrite::replace_preserving(&path)?.guard(Source::open(&path)?);
    edit.stream().write_all(b"ok")?;
    let _published = edit.commit()?;
    assert_eq!(fs::read(&path)?, b"ok");
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[test]
fn no_fallback_after_removal_or_replacement() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("file");
    for replace in [false, true] {
        fs::write(&path, b"old")?;
        let mut stage = StagedWrite::replace_preserving(&path)?;
        stage.stream().write_all(b"discard")?;
        let saved = dir.path().join("saved");
        fs::rename(&path, &saved)?;
        if replace {
            fs::write(&path, b"winner")?;
        }
        assert!(stage.commit_visible().is_err());
        assert_eq!(fs::read(&saved)?, b"old");
        fs::remove_file(&saved)?;
        if replace {
            assert_eq!(fs::read(&path)?, b"winner");
        }
        assert_eq!(fs::read_dir(dir.path())?.count(), usize::from(replace));
    }
    Ok(())
}

#[test]
fn reject_links_before_staging() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("file");
    fs::write(&path, b"original")?;
    fs::hard_link(&path, dir.path().join("alias"))?;
    assert!(StagedWrite::replace_preserving(&path).is_err());
    let link = dir.path().join("link");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&path, &link)?;
    #[cfg(windows)]
    {
        let real = dir.path().join("directory");
        fs::create_dir(&real)?;
        assert!(
            std::process::Command::new("cmd")
                .current_dir(dir.path())
                .args(["/D", "/C", "mklink", "/J", "link", "directory"])
                .status()?
                .success()
        );
    }
    assert!(open_regular(&link).is_err());
    assert!(StagedWrite::replace_preserving(&link).is_err());
    assert_eq!(fs::read(&path)?, b"original");
    assert!(fs::read_dir(dir.path())?.all(|e| {
        !e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".consus-")
    }));
    Ok(())
}

#[cfg(unix)]
#[test]
fn unix_access_before_during_and_after() -> io::Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("protected");
    let access = |p: &Path| {
        let meta = fs::metadata(p).unwrap();
        (meta.uid(), meta.gid(), meta.mode() & 0o7777)
    };
    for mode in [0o600, 0o640, 0o644] {
        fs::write(&path, b"old")?;
        fs::set_permissions(&path, fs::Permissions::from_mode(mode))?;
        let expected = access(&path);
        let mut stage = StagedWrite::replace_preserving(&path)?;
        let tmp = sibling(&path);
        assert_eq!(access(&tmp), expected);
        assert_eq!(fs::metadata(&tmp)?.len(), 0);
        stage.stream().write_all(b"private")?;
        assert_eq!(access(&tmp), expected);
        assert_eq!(fs::read(&path)?, b"old");
        stage.commit_visible()?;
        assert_eq!(access(&path), expected);
        assert_eq!(fs::read(&path)?, b"private");
    }
    for target in [true, false] {
        let mut stage = StagedWrite::replace_preserving(&path)?;
        stage.stream().write_all(b"discard")?;
        let changed = if target { path.clone() } else { sibling(&path) };
        fs::set_permissions(changed, fs::Permissions::from_mode(0o600))?;
        assert!(stage.commit().is_err());
        assert_eq!(fs::read(&path)?, b"private");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644))?;
    }
    fs::set_permissions(&path, fs::Permissions::from_mode(0o400))?;
    assert!(StagedWrite::replace_preserving(&path).is_err());
    assert_eq!(fs::read(&path)?, b"private");
    Ok(())
}

#[cfg(target_os = "linux")]
#[test]
fn refuse_access_acl_and_inherited_acl() -> io::Result<()> {
    use rustix::fs::{XattrFlags, setxattr};
    use std::os::unix::fs::MetadataExt;
    // Use an actually mapped principal even in a single-UID user namespace.
    // Cargo's test scratch area is on the build filesystem. A system
    // temporary directory can be an ACL-less tmpfs.
    let root = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR"))?;
    let uid = fs::metadata(root.path())?.uid();
    // Linux POSIX ACL xattr v2, named uid with a masked read permission.
    let mut acl = 2u32.to_le_bytes().to_vec();
    for (tag, perm, id) in [
        (1u16, 6u16, u32::MAX),
        (2, 4, uid),
        (4, 0, u32::MAX),
        (16, 0, u32::MAX),
        (32, 0, u32::MAX),
    ] {
        acl.extend(tag.to_le_bytes());
        acl.extend(perm.to_le_bytes());
        acl.extend(id.to_le_bytes());
    }
    for inherited in [false, true] {
        let dir = tempfile::tempdir_in(root.path())?;
        let path = dir.path().join("file");
        fs::write(&path, b"original")?;
        if inherited {
            setxattr(
                dir.path(),
                "system.posix_acl_default",
                &acl,
                XattrFlags::empty(),
            )?;
        } else {
            setxattr(&path, "system.posix_acl_access", &acl, XattrFlags::empty())?;
        }
        assert!(StagedWrite::replace_preserving(&path).is_err());
        assert_eq!(fs::read(&path)?, b"original");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    }
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn mac_extended_acl_is_refused() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("file");
    fs::write(&path, b"old")?;
    assert!(
        std::process::Command::new("/bin/chmod")
            .args(["+a", "everyone deny execute"])
            .arg(&path)
            .status()?
            .success()
    );
    assert!(StagedWrite::replace_preserving(&path).is_err());
    assert_eq!(fs::read(&path)?, b"old");
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    Ok(())
}

#[cfg(windows)]
fn acl(path: &Path, action: &str) -> String {
    let script = r#"
$ErrorActionPreference = 'Stop'
$p = $env:SYNTHETIC_FILE
$a = [IO.File]::GetAccessControl($p)
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
$rule = [Security.AccessControl.FileSystemAccessRule]::new($sid,'FullControl','Allow')
if ($env:STEP -eq 'protect') {
  $a.SetAccessRuleProtection($true,$false)
  $a.SetAccessRule($rule)
  [IO.File]::SetAccessControl($p,$a)
}
if ($env:STEP -eq 'inherit') {
  $a.SetAccessRuleProtection($false,$true)
  [IO.File]::SetAccessControl($p,$a)
}
$a = [IO.File]::GetAccessControl($p)
if ($env:STEP -ne 'inherit' -and (!$a.AreAccessRulesProtected -or $a.Access.Count -ne 1 -or $a.Access[0].IsInherited)) { throw 'ACL widened' }
$a.GetSecurityDescriptorSddlForm([Security.AccessControl.AccessControlSections]::Access -bor [Security.AccessControl.AccessControlSections]::Owner -bor [Security.AccessControl.AccessControlSections]::Group)
"#;
    let out = std::process::Command::new("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .env("SYNTHETIC_FILE", path)
        .env("STEP", action)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[cfg(windows)]
#[test]
fn windows_protected_dacl_and_mismatch() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("graph.tmp");
    fs::write(&path, b"old")?;
    let expected = acl(&path, "protect");
    let mut stage = StagedWrite::replace_preserving(&path)?;
    let tmp = sibling(&path);
    assert_eq!(fs::metadata(&tmp)?.len(), 0);
    assert_eq!(acl(&tmp, "check"), expected);
    stage.stream().write_all(b"private")?;
    assert_eq!(acl(&tmp, "check"), expected);
    stage.commit_visible()?;
    assert_eq!(acl(&path, "check"), expected);
    let mut refused = StagedWrite::replace_preserving(&path)?;
    refused.stream().write_all(b"discard")?;
    acl(&path, "inherit");
    assert!(refused.commit_visible().is_err());
    // Unprotected with a non-inherited explicit ACE differs from a default stage.
    assert!(StagedWrite::replace_preserving(&path).is_err());
    assert_eq!(fs::read(&path)?, b"private");
    assert_eq!(fs::read_dir(dir.path())?.count(), 1);
    assert!(open_regular(dir.path().join("graph.tmp:stream")).is_err());
    Ok(())
}

#[test]
fn interruption_child() -> io::Result<()> {
    let Some(phase) = std::env::var_os("CONSUS_SYNTHETIC_PHASE") else {
        return Ok(());
    };
    let path = Path::new("protected.tmp");
    let source = Source::open(path)?;
    let mut edit = StagedWrite::replace_preserving(path)?.guard(source);
    edit.stream().write_all(b"new")?;
    if phase == "installed" {
        edit.stream().write_all(b" complete")?;
        edit.commit_visible()?;
    }
    writeln!(io::stderr().lock(), "stopped")?;
    loop {
        std::thread::park();
    }
}

#[test]
fn kill_guarded_stream_before_and_after_visibility() -> io::Result<()> {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    use std::sync::mpsc;
    use std::time::Duration;
    for phase in ["partial", "installed"] {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("protected.tmp");
        fs::write(&path, b"old complete")?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        }
        #[cfg(windows)]
        let expected = acl(&path, "protect");
        let mut child = Command::new(std::env::current_exe()?)
            .current_dir(dir.path())
            .args(["--exact", "interruption_child", "--nocapture"])
            .env("CONSUS_SYNTHETIC_PHASE", phase)
            .stderr(Stdio::piped())
            .spawn()?;
        let err = child.stderr.take().unwrap();
        let (send, recv) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                if line == "stopped" {
                    let _ = send.send(());
                    break;
                }
            }
        });
        let ready = recv.recv_timeout(Duration::from_secs(30));
        let _ = child.kill();
        let status = child.wait()?;
        reader.join().unwrap();
        assert!(ready.is_ok() && !status.success(), "{phase} {status}");
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(status.signal(), Some(9));
        }
        let check = if phase == "partial" {
            assert_eq!(fs::read(&path)?, b"old complete");
            let stage = sibling(&path);
            assert_eq!(fs::read(&stage)?, b"new");
            stage
        } else {
            assert_eq!(fs::read(&path)?, b"new complete");
            path
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(check)?.permissions().mode() & 0o7777, 0o600);
        }
        #[cfg(windows)]
        assert_eq!(acl(&check, "check"), expected);
    }
    Ok(())
}

#[test]
fn protected_guard_rechecks_separate_source_and_same_size_bytes() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let target = dir.path().join("target");
    fs::write(&target, b"original")?;
    let other = dir.path().join("source");
    fs::write(&other, b"original")?;
    for source in [&other, &target] {
        let time = source.metadata()?.modified()?;
        let mut edit = StagedWrite::replace_preserving(&target)?.guard(Source::open(source)?);
        edit.stream().write_all(b"discard")?;
        fs::write(source, b"modified")?;
        fs::File::options()
            .write(true)
            .open(source)?
            .set_modified(time)?;
        assert!(edit.commit_visible().is_err());
        assert_eq!(fs::read(source)?, b"modified");
        assert_eq!(fs::read_dir(dir.path())?.count(), 2);
    }
    Ok(())
}

#[test]
fn refuse_substituted_stage_without_deleting_the_new_entry() -> io::Result<()> {
    let dir = tempfile::tempdir()?;
    let target = dir.path().join("target");
    fs::write(&target, b"original")?;
    let mut stage = StagedWrite::replace_preserving(&target)?;
    stage.stream().write_all(b"staged")?;
    let name = sibling(&target);
    let moved = dir.path().join("displaced");
    fs::rename(&name, &moved)?;
    fs::write(&name, b"unrelated")?;
    assert!(stage.commit_visible().is_err());
    assert_eq!(fs::read(name)?, b"unrelated");
    assert_eq!(fs::read(moved)?, b"staged");
    assert_eq!(fs::read(target)?, b"original");
    Ok(())
}
