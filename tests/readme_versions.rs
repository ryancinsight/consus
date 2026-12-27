//! The README of a crate is its page on crates.io, and can change only with a new
//! version. So the version that it tells users to install has to be right before.

use std::{fs, path::Path};

/// The version in a line such as `name = "0.7"` or `name = { version = "0.7", .. }`.
fn required<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let value = line.strip_prefix(name)?.trim_start().strip_prefix('=')?;
    value.split('"').nth(1)
}

fn field<'a>(manifest: &'a str, key: &str) -> Option<&'a str> {
    manifest.lines().find_map(|line| required(line, key))
}

#[test]
fn readmes_name_the_version_of_their_crate() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let workspace = fs::read_to_string(root.join("Cargo.toml")).expect("workspace manifest");
    let shared = field(&workspace, "version").expect("workspace version");

    let mut checked = 0;
    for entry in fs::read_dir(root.join("crates")).expect("crates") {
        let directory = entry.expect("entry").path();
        let Ok(readme) = fs::read_to_string(directory.join("README.md")) else {
            continue;
        };
        let manifest = fs::read_to_string(directory.join("Cargo.toml")).expect("manifest");
        let name = field(&manifest, "name").expect("name");
        let version = field(&manifest, "version").unwrap_or(shared);
        let (line, _patch) = version.rsplit_once('.').expect("three numbers");
        for stated in readme.lines().filter_map(|text| required(text, name)) {
            assert_eq!(stated, line, "crates/{name}/README.md, version {version}");
            checked += 1;
        }
    }
    assert!(checked >= 13, "only {checked} READMEs name a version");
}

/// The book and the README of the repository tell users to install `consus`.
#[test]
fn guides_name_the_version_of_consus() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let manifest = fs::read_to_string(root.join("crates/consus/Cargo.toml")).expect("manifest");
    let version = field(&manifest, "version").expect("version");
    let (line, _patch) = version.rsplit_once('.').expect("three numbers");
    let mut checked = 0;
    for page in ["README.md", "docs/book/formats.md"] {
        let text = fs::read_to_string(root.join(page)).expect(page);
        for stated in text.lines().filter_map(|text| required(text, "consus")) {
            assert_eq!(stated, line, "{page}, version {version}");
            checked += 1;
        }
    }
    assert!(checked >= 1, "no page names a version");
}
