# consus-io

Synchronous I/O abstractions for the [Consus](https://github.com/ryancinsight/consus)
scientific storage library.

This crate decouples format logic from physical I/O by defining position-aware
read/write traits. Format backends operate on `ReadAt`/`WriteAt` rather than on
`std::fs::File`, which makes in-memory buffers, memory maps, object stores, and
custom `no_std` transports interchangeable.

```toml
[dependencies]
consus-io = { version = "0.5", default-features = false }
```

## Contents

- `io::traits` — `ReadAt`, `WriteAt`, `Length`, `Truncate`, `Seekable`,
  `SeekFrom`, `RandomAccess`.
- `io::sync` — `MemCursor` (in-memory), `SliceReader` (`&[u8]`), `StreamReader`
  (sequential), the `std::fs::File` implementation, and `MmapReader`.
Asynchronous format reading is not defined in this crate. Consumers use the
positioned `moirai-async` contracts directly; network and object-storage
integrations remain outside Consus.

## Copy behavior

`ReadAt::read_at` fills a caller-provided buffer. `MmapReader::as_slice` returns
the mapping itself, so callers that want to avoid a copy can borrow from it
directly.

`MmapReader::from_file` calls `memmap2::Mmap::map` in an `unsafe` block.
The mapping is invalidated if
the backing file is truncated while the reader is alive. The safety contract is
documented at the call site and in the module docs.

- Documentation: <https://docs.rs/consus-io>

Licensed under MIT OR Apache-2.0.

## Staged publication on Unix and Windows

Enable the optional `staged` feature. In an existing, trusted directory,
pass a `staged::StagedWrite` by value to a positioned encoder. Finish the
encoder, verify its returned sink through `view()`, then consume it with
`commit()`. Propagate every encoder error. Drop removes the sibling on
ordinary abandonment, subject to filesystem permissions. After abrupt
termination a dot-prefixed `.consus-*` file may remain. It can contain sensitive
data. Restrict directory access and remove orphans only after excluding
active writers. No automatic replay or age-based deletion occurs.

* `Mode::Create` uses no-clobber publication. A hard-link fallback may leave
  the sibling linked to the complete output. `Mode::Replace` installs a new
  regular file. It can create an absent destination and refuses a conflicting
  late create. Readers with existing handles retain the previous generation.
  Windows replacement requires a filesystem that supports POSIX rename
  semantics for open files and handles that allow delete sharing. If the
  rename fails, the old target stays in place and the operation returns an error.
  Replacement does not inherit inode metadata, hard links, extended
  attributes or custom ACLs. Use a protected directory, especially on Windows.
* Open `Source` before decoding and read through its pinned `view()`.
  Use `source.amend()` for the same path, or attach a source via `guard`
  when publishing elsewhere. Open and commit each hash the source in
  64 KiB blocks. The guard checks identity, size, modification time and
  SHA-256. Concurrent publishers try to lock the old regular file and
  recheck path identity while holding the lock through publication. Treat
  contention as a refusal and reopen before editing again.
* These guarantees require stable local directories, reliable file identity,
  file locking and atomic same-directory publication. Exclude uncoordinated
  writers. No portable filesystem compare-and-swap excludes external changes
  between the final check and rename or transient changes restored before
  recheck. A pinned handle is not isolation against in-place mutation.
  This contract excludes hostile directory changes and network filesystems.
* For process interruption protection alone, `commit_visible()` flushes,
  checks guards and publishes without requesting either sync. This preserves
  the return-time contract of streaming exporters.
* Standard `commit()` publication follows flush and file sync. Unix also requests parent sync.
  A successful commit returns `Published`, including a distinct outcome for
  parent sync failure after visibility. Windows reports `FileOnly`.
  Neither return value certifies storage hardware against power loss.


### Opt-in access preservation

Enable `protected` for `staged::open_regular` and
`StagedWrite::replace_preserving`. Use the latter only for an existing,
readable and writable regular file. This rejects missing files, final links,
unsupported policies and mismatches. It never falls back to creation. For
an absent destination use ordinary `Mode::Create` in a trusted directory.
The directory must already provide appropriate protection for new files.

* Access is inspected before exposing the empty exclusive sibling. Publication
  checks the pinned target identity and rechecks both access policies under
  the normal commit protocol. Use `guard(source)` for content changes.
  Propagate every producer error and flush any buffer wrapping `stream()`
  before consuming the stage.
* Linux and macOS require matching owner and group, owner read/write,
  a single link and no special mode bits. The initial 0600 sibling must
  pass inspection before setting and checking the exact mode. Reject Linux
  files with listed xattrs (including access ACLs) and Darwin extended ACLs,
  including ACLs inherited on staging. Other Unix replacements fail closed.
* Windows requires persistent ACL support. Refuse reparse points, alternate
  stream names, multiple hard links, encrypted or read-only files and null
  DACLs. Pass a protected descriptor at CREATE_NEW. Unprotected targets must
  match ordinary inheritance. Compare owner, group, DACL, protection controls
  and integrity label on the handles. Descriptor normalization may cause a
  conservative refusal.
* Use stable local directories, a single cooperating writer and stable
  security policy throughout. Exclude hostile path changes, unrelated
  metadata, alternate stream contents, custom mandatory or central policies,
  audit SACLs, and arbitrary external writes. No repair after rename.
  The same visibility, orphan and durability limitations above apply.
