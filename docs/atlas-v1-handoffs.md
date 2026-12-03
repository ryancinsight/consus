# consus Atlas v1 release handoffs

Atlas audited [`a16d8b97`](https://github.com/ryancinsight/consus/commit/a16d8b9759a95398d9cb1283c6250d392e4f1fb3) on 2026-12-02. Default [`a16d8b97`](https://github.com/ryancinsight/consus/commit/a16d8b9759a95398d9cb1283c6250d392e4f1fb3) matched the audited gitlink. Start with **HDF5/Zarr 0.6.x, Raster and IO 0.5.x** and choose exact package candidate numbers through the local release plan.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F04, F09**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F11**. Replay Helios HDF5/IEEE admission, RITK and Metis raster, Kwavers MAT/NPY/HDF5, Gaia ZIP and Tyche Zarr against their declared lines.

## Release checklist

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for archive/filter semantics, bounded decode and file/format readback.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.3.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v03x--qualify-numerical-and-scientific-provider-increments) | Prove Apollo FFT, DCT/DST, NUFFT and SHT on enabled product features against references (F09). |
| [v0.4.0](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Select the Moirai runtime/parallel/sync and host/transport cohorts (F04/F05). |
| [v0.4.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Verify Consus archive filter order, format tolerance and malformed-input handling (F11). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`consus`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus/Cargo.toml) | 0.6.0 | publish permitted by manifest | `consus-compression`, `consus-core`, `consus-io` |
| [`consus-arrow`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-arrow/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core`, `consus-parquet` |
| [`consus-compression`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-compression/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core` |
| [`consus-core`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-core/Cargo.toml) | 0.5.0 | publish permitted by manifest | — |
| [`consus-fits`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-fits/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-compression`, `consus-core`, `consus-io` |
| [`consus-fuzz`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/fuzz/Cargo.toml) | 0.0.0 | publish=false | `consus-fits`, `consus-hdf5`, `consus-io`, `consus-mat`, `consus-npy`, `consus-parquet`, `consus-zip` |
| [`consus-hdf5`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-hdf5/Cargo.toml) | 0.6.1 | publish permitted by manifest | `consus-compression`, `consus-core`, `consus-io` |
| [`consus-hdmf`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-hdmf/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core`, `consus-hdf5`, `consus-io` |
| [`consus-integration-tests`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/tests/Cargo.toml) | 0.5.0 | publish=false | `consus-compression`, `consus-core`, `consus-io` |
| [`consus-io`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-io/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core` |
| [`consus-mat`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-mat/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core`, `consus-io` |
| [`consus-netcdf`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-netcdf/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core`, `consus-hdf5`, `consus-io` |
| [`consus-npy`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-npy/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-io`, `consus-zip` |
| [`consus-nwb`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-nwb/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core`, `consus-hdf5`, `consus-io` |
| [`consus-onnx`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-onnx/Cargo.toml) | 0.5.0 | publish permitted by manifest | — |
| [`consus-parquet`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-parquet/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-core` |
| [`consus-python`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-python/Cargo.toml) | 0.5.0 | publish=false | `consus-core`, `consus-hdf5`, `consus-hdmf`, `consus-io`, `consus-mat`, `consus-netcdf`, `consus-parquet`, `consus-zarr` |
| [`consus-raster`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-raster/Cargo.toml) | 0.5.1 | publish permitted by manifest | — |
| [`consus-zarr`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-zarr/Cargo.toml) | 0.6.0 | publish permitted by manifest | `consus-compression`, `consus-core`, `consus-io` |
| [`consus-zip`](https://github.com/ryancinsight/consus/blob/a16d8b9759a95398d9cb1283c6250d392e4f1fb3/crates/consus-zip/Cargo.toml) | 0.5.0 | publish permitted by manifest | `consus-compression`, `consus-core` |
