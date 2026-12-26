# ADR 0012: Typed reads and writes of whole HDF5 datasets

Status: Accepted

## Context

Kwavers, CFDrs, and Helios read and write HDF5 datasets of numbers through
`consus-hdf5`. The crate gave them raw bytes, so each had its own code to
tell contiguous from chunked storage, size a buffer, decode the stored
type, treat a missing dataset as optional, and encode attributes. Kwavers
had three copies, one of them a k-Wave reader of 1,180 lines. The copies
differed: some ignored fill values, some turned -1 into 2^64 - 1, and some
took a damaged file for one without an optional dataset. The HDMF, NWB, and
netCDF writers in this repository had three more copies of the encoding.

`read_dataset_raw` was not a replacement. It limited every dataset to the
parse budget, 64 MiB by default, which is half a volume of 256^3 doubles.
Helios avoided it for that reason.

## Decision

Consus owns the bytes, and a consumer gets numbers and dimensions.

- `Hdf5File::read_array::<T>` reads a whole dataset as the type that the
  caller names, `find_array` one that may be absent, and `find_path` finds an
  object that may be absent. Only an object that is not there is `None`.
- `consus_core::decode_exact` converts the numbers without loss, or fails
  with the value and its position. An integer converts if the type holds its
  value. A float converts to the same or a larger size, whatever its value, so
  that the types alone decide whether a file is readable.
- `Hdf5Array` keeps the order of the file. `dims(Layout::ColumnMajor)`
  reverses the dimensions, which is all that separates a column-major array
  from its HDF5 dataset. `ArraySpec::layout` is the same on the way out.
- `ArraySpec` and `AttributeSpec` take Rust values and derive the datatype,
  shape, and bytes from them. The raw writers stay for everything else.
- A contiguous dataset may exceed the parse budget if the file has its last
  byte. The budget is for sizes that the file only states. A chunked dataset
  stays within it, since a few stored bytes can expand to many, and
  `open_with_budget` changes it.

The consumer keeps what the numbers mean: names of datasets, units, the rank
that it needs, and the valid range. This is the division of
[ADR 0010](0010-mat-v5-variable-selection.md).

## Rejected alternatives

- Convert as `decode_to_f64` and `decode_to_u64` do. They round integers above
  2^53 and wrap negative ones, and a caller cannot tell. They stay, since the
  callers that they have accept that.
- Convert a 64-bit float to `f32` if its value fits. A file would be readable
  when its values are round and unreadable after a small change.
- Copy a column-major array to row-major order. It costs a second buffer, and a
  consumer with column-major arrays would copy it back.
- Return an `ndarray` or Leto array. The dimensions and a vector move into any
  array type without a copy, and Consus gets no dependency on one of them.
- Raise the default budget. Any fixed limit is too small for some real volume
  and too large for a hostile file of 100 bytes.
- Put the typed functions into the `consus` facade. The consumers use
  `consus-hdf5` alone.

## Consequences

The additions are compatible. Two errors changed: a damaged version 1 group is
no longer `NotFound`, and a contiguous dataset over the budget is read. Text that
is not ASCII is now declared as UTF-8 by the HDMF, NWB, and netCDF writers.

Not covered: compact and virtual layouts, 16-bit floats, partial reads, and
the asynchronous reader.

## Verification

`tests/typed_arrays.rs` and `tests/path_lookup.rs` read files from h5py with
version 1 and version 2 groups, every integer and float size in both byte
orders, a chunked column-major volume, a scalar of rank 3 as k-Wave writes it,
fill values, and soft, dangling, circular, and external links. h5py reads what
the typed writers make in `tests/roundtrip_consus_to_h5py.rs`, and CI fails if it
cannot. The conversion is compared with 128-bit integer arithmetic at the edges
of every type.

For 256^3 doubles, the raw read and `decode_to_f64` took 97 ms and 258 MiB,
and `read_array` takes 51 ms and 130 MiB.
