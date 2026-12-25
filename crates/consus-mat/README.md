# consus-mat

MATLAB `.mat` file reader for the [Consus](https://github.com/ryancinsight/consus)
scientific storage workspace. Supports format levels v4, v5, and v7.3 (HDF5-backed).

## Format coverage

| Version | Encoding | Feature gate | Status      |
|---------|----------|--------------|-------------|
| v4      | Binary   | always       | Implemented |
| v5      | Binary   | always       | Implemented |
| v7.3    | HDF5     | `v73`        | Implemented |

## Feature flags

| Flag       | Default | Description |
|------------|---------|-------------|
| `std`      | on      | Enables `loadmat` and standard I/O error propagation. |
| `alloc`    | on      | Enables heap-allocated model types and `loadmat_bytes`. |
| `v73`      | on      | Enables MAT v7.3 support via `consus-hdf5`. |
| `compress` | on      | Enables MAT v5 `miCOMPRESSED` zlib decompression via `flate2`, and deflated HDF5 chunks in MAT v7.3 files. |

## Quick start

```rust
use consus_mat::{loadmat_bytes, MatArray, MatNumericClass};

let bytes = std::fs::read("data.mat").unwrap();
let file = loadmat_bytes(&bytes).unwrap();

for (name, value) in &file.variables {
    match value {
        MatArray::Numeric(na) => {
            println!("{name}: {:?} {:?}", na.class, na.shape);
        }
        MatArray::Char(ca)    => println!("{name}: \"{}\"", ca.to_string_lossy()),
        MatArray::Logical(la) => println!("{name}: logical {:?}", la.shape),
        MatArray::Sparse(sa)  => println!("{name}: sparse {}x{}", sa.nrows, sa.ncols),
        MatArray::Cell(ca)    => println!("{name}: cell {:?}", ca.shape),
        MatArray::Struct(sa)  => {
            let fields: Vec<&str> = sa.field_names().collect();
            println!("{name}: struct {:?} fields={:?}", sa.shape, fields);
        }
    }
}
```

Use `consus_mat::v5::read_mat_v5_variable` to select a top-level Level-5
variable by name. It uses the same reader as `loadmat_bytes` and skips values
of unrelated variables. A dense double array may carry smaller storage types.
The reader normalizes those payloads to the declared double type while
retaining storage order. `MatNumericClass::datatype()` describes the
normalized bytes for `consus_core::decode_to_f64`.

## Canonical model

Every variable loaded from a `.mat` file is returned as a `MatArray` variant:

| MATLAB class              | Rust variant        |
|---------------------------|---------------------|
| double/single/intN/uintN  | `MatArray::Numeric` |
| char                      | `MatArray::Char`    |
| logical                   | `MatArray::Logical` |
| sparse                    | `MatArray::Sparse`  |
| cell                      | `MatArray::Cell`    |
| struct                    | `MatArray::Struct`  |

`MatCharArray::data` holds the UTF-16 code units that MATLAB stores, one per
element in column-major order, so its length equals the shape product and no
unit is lost. `to_string_lossy` decodes the characters in that order, and
`row_to_string_lossy` decodes one row of a character matrix. A text file whose
shape counts characters, as scipy writes it, gets a column for each code unit of
its longest row, and spaces after the shorter rows.

`MatSparseArray` holds the stored elements of the matrix as f64, whatever
numeric type the file uses. `class` tells `sparse double` from
`sparse logical`, whose values are 1.0 or 0.0.

## MAT v5 compression behavior

`miCOMPRESSED` payloads are handled by an explicit feature policy:

- **`compress` enabled** — zlib-compressed `miMATRIX` payloads are decompressed and parsed.
- **`compress` disabled** — encountering `miCOMPRESSED` returns `MatError::UnsupportedFeature`
  with a deterministic message.

## Rejection policies

The following format features are intentionally unsupported and return
`MatError::UnsupportedFeature`:

- MAT v4 sparse matrices
- MAT v4 VAX/Cray machine types (M=2..=4)
- MAT v5 `mxOBJECT_CLASS`
- MAT v7.3 sparse matrices
- MAT v7.3 empty arrays (`MATLAB_empty`)
- MAT v7.3 object references, which hold cell elements and the fields of struct
  arrays

Resource limits are errors too. Groups and cells nest up to 64 levels, and a
v7.3 walk lists no more links than the file has bytes, because HDF5 links may
form cycles. Text that must be widened may take 64 MiB.
- MAT v7.3 compact and virtual HDF5 dataset layouts

## Version-specific notes

### v4
Records begin at byte 0; there is no file-level header. Each record is a
20-byte header followed by the variable name and column-major data bytes.
Each record is in the byte order of its type word, big- or little-endian.
Character matrices store one character code per element in any of the six
precisions: MATLAB 4 writes f64, and scipy writes u8.

### v5
A 128-byte file header carries the endian indicator. Top-level elements with
unknown type codes are skipped after their declared payload is consumed.
Logical arrays are signalled by the `FLAG_LOGICAL` bit in the array flags
sub-element rather than a distinct class code. A struct array holds every field
of its first element, then every field of the second, in column-major element
order. `nzmax` of a sparse matrix is a capacity: `jc[ncols]` counts the elements.

### v7.3 (HDF5-backed)
MATLAB puts a 512-byte HDF5 user block before the superblock, with the MAT
header in it. Files with a user block of any size, or none, are detected.
MATLAB class is stored as the `MATLAB_class` HDF5 attribute. Root-group
children named `#refs#` or starting with `#` are treated as internal
references and excluded from the variable map. Character dataset byte order is
derived from the HDF5 dataset datatype rather than assumed to be little-endian.
Struct variables are stored as HDF5 groups; their shape is currently fixed to
`[1, 1]` (scalar struct). Cell array child element order is determined by
parsing child-group names as decimal integers.
