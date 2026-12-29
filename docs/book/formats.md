# Data Formats

Consus provides a unified facade over multiple scientific data formats. Each
format is a separate crate that can be used independently or through the
`consus` facade crate.

## Format Backends

| Crate | Format | Use Cases |
|-------|--------|-----------|
| `consus-hdf5` | HDF5 | Hierarchical scientific data, medical imaging (DICOM), neuroscience |
| `consus-zarr` | Zarr v2/v3 | Cloud-native chunked arrays, large-scale imaging |
| `consus-netcdf` | netCDF-4 | Climate, oceanographic, atmospheric data |
| `consus-parquet` | Apache Parquet | Columnar analytics, ML datasets |
| `consus-arrow` | Apache Arrow | In-memory columnar data interchange |
| `consus-fits` | FITS | Astronomical imaging and spectral data |
| `consus-npy` | NumPy NPY/NPZ | Python array interchange |
| `consus-zip` | ZIP container | NPZ and 3MF member storage |
| `consus-mat` | MATLAB MAT | MATLAB workspace files |
| `consus-nwb` | NWB | Neurodata Without Borders (neuroscience) |
| `consus-onnx` | ONNX | ML model interchange |

## Canonical Datatype System

All backends map their native types to the common `Datatype` enum defined in
`consus-core`. The canonicalization invariant ensures that two format-specific
types representing the same logical type produce identical `Datatype` values.

Key type groups:

| Group | Variants |
|-------|---------|
| Integers | `Int8`, `Int16`, `Int32`, `Int64`, `Uint8`, `Uint16`, `Uint32`, `Uint64` |
| Floats | `Float32`, `Float64` |
| Complex | `Complex64`, `Complex128` |
| Strings | `FixedString(n)`, `VariableString(enc)` |
| Structured | `Compound(Vec<CompoundField>)`, `Enum { base, members }` |
| N-D | `Array { datatype, shape }` |

`ByteOrder` (`LittleEndian` / `BigEndian`) qualifies all multi-byte scalar types.
`element_size()` returns `Some(n)` for fixed-size types and `None` for
variable-length types.

## Compression Codecs

The `consus-compression` crate registers codecs that are applied transparently
during chunked I/O:

| Codec | Feature |
|-------|---------|
| DEFLATE (zlib/gzip) | `deflate` (default) |
| Zstandard | `zstd` |
| Blosc, with `blosclz` (read only), LZ4, zlib or Zstandard inside | `blosc` |
| LZ4 | `lz4` |
| BZip2 | `bzip2` |
| SZIP | `szip` |

Codecs are selected per-dataset at creation time via `DatasetConfig`.

## Facade Feature Flags

```toml
[dependencies]
consus = { version = "0.8", features = ["hdf5", "zarr", "netcdf"] }
```

| Feature | Default | Enables |
|---------|---------|---------|
| `std` | yes | std I/O integration |
| `hdf5` | yes | HDF5 backend |
| `fits` | yes | FITS backend |
| `deflate` | yes | DEFLATE compression |
| `zarr` | no | Zarr v2/v3 backend, also of `File` |
| `netcdf` | no | netCDF-4 backend |
| `parquet` | no | Parquet backend |
| `arrow` | no | Arrow backend |

## Arrays in HDF5 Files

`Hdf5File::read_array::<T>(path)` reads a whole dataset of numbers, and
`Hdf5FileBuilder::add_array` writes one. The type `T` is an integer of 8 to 64
bits, `f32`, or `f64`. A stored number that `T` does not hold is an error that names
the number and its position.

HDF5 dimensions are row-major. A program with column-major arrays, such as MATLAB,
Fortran, or k-Wave, stores the values in the order that it has them and reverses the
dimensions. So a 2 x 3 x 4 array from MATLAB is a 4 x 3 x 2 dataset, and
`dims(Layout::ColumnMajor)` returns `[2, 3, 4]`. Element (i, j, k) is then
`values[i + 2 * (j + 3 * k)]`.

`find_array` returns `None` if nothing has the path. A dataset that is there and
cannot be read is an error.

## Python Interoperability

`consus_zarr::Hierarchy` finds the groups and arrays of a store by path, reads and writes
selections of an array, and has the attributes. New arrays are v3. Metadata with `NaN` as a
bare word, which `zarr-python` writes for such an attribute, is not JSON and an error.

Zarr metadata (`.zarray`, `.zgroup`, `.zattrs`, `zarr.json`, `.zmetadata`) is
byte-for-byte compatible with `zarr-python`. Chunk keys follow the canonical
Zarr convention. This allows Python tools to read arrays written by Consus and
vice versa without conversion.

Chunk compression follows the codec id in the metadata:

| Zarr codec id | Framing | Written by | Read by |
|---------------|---------|------------|---------|
| `zlib` | zlib, RFC 1950 (first byte `78`) | numcodecs `Zlib`, Consus | numcodecs `Zlib`, Consus |
| `gzip` | gzip, RFC 1952 (first bytes `1f 8b`) | numcodecs `GZip`, Consus | numcodecs `GZip`, Consus |

Earlier Consus versions registered the name `zlib` against the gzip codec, so
a caller that stored chunks through `CodecId::Name("zlib")` holds gzip streams
under that name; the Zarr pipeline itself looks codecs up by their own name and
could not resolve `zlib` at all. Consus keeps the gzip streams readable: when a
`zlib` chunk begins with the gzip magic `1f 8b`, it is decoded as gzip. No valid
zlib stream starts with `1f` (its low nibble `15` is the reserved compression
method of RFC 1950 section 2.2), so the test is unambiguous. The fallback is
decode-only; every chunk Consus writes under `zlib` is RFC 1950, which numcodecs
reads. A gzip-framed store is rewritten to be readable by numcodecs.

Edge chunks: `write_array` stores every chunk at the full `chunks` shape, and every
inner chunk of a shard at the full inner shape, and sets the cells past the array
shape to the array's fill value. The Zarr v3 regular chunk grid recommends that
padding and v2 leaves it undefined; `zarr-python` requires the full chunk shape when
it reads. An inner chunk that has no cell in the array is not stored, and one that
another writer left there, as `zarr-python` does when it shrinks an array, is not
read.

Fill values are converted to the data type of the array: a whole number in a float, the
real part of a complex number, base64 for `S` and `V`, the text of
`U`, and the bits of a float such as `0x7fc00000`. Elements of a v2 dtype are in its byte
order. A value that the data type cannot have, such as 300 in a `u1`, is
`ChunkError::UnsupportedFillValue` where an element needs it.

A store that earlier Consus versions wrote with clipped edge chunks stays readable by
Consus. `write_array` pads such a chunk, and so does `write_array_selection` if the
selection has every cell of the chunk that is in the array. A chunk that it changes
in part stays clipped, and `zarr-python` cannot read it.

Partial writes to shards: `write_array_selection` reads and writes every shard that the
selection has a part of. It decodes the inner chunks that the selection has in part, and
copies those that it does not touch as they are stored. A shard of which the selection has
every element in the array is replaced without reading it. Entries of an index that
overlap are an error for a partial write.

Shards: `read_array` and the functions that write store the index of a shard as the
`sharding_indexed` codec declares it. `index_codecs` can have a `bytes` codec of either
byte order and then any number of `crc32c` checksums, which a read verifies, and
`index_location` can be `start` or `end`. The defaults of `zarr-python` are among those.
Other index codecs, and a codec beside `sharding_indexed`, are an error. Versions up to
0.7.0 of `consus-zarr` ignored both keys. What they wrote for an array that
declares other than little-endian entries at the end without a checksum does not match
the declaration, and has to be written again. A declared checksum makes a read refuse
such a shard, as `zarr-python` does. Without one, a read nearly always does, but can
take data at the place of the index for entries.

`write_zarr_json` writes the metadata of a v2 array in the terms of v3: `<f8` is
`float64`, with its byte order in a `bytes` codec. Fortran order in more than one
dimension, a data type that v3 does not name, a fill value that the data type cannot
have, and filters or compressors other than `gzip`, `zstd` and `crc32c` are an error.

Memory order: the chunks of a v2 array with `"order": "F"` are column-major. What
`read_array` returns and `write_array` takes is row-major for both orders, and
`read_chunk` and `write_chunk` have the elements as they are stored. Earlier Consus
versions stored the chunks of such an array row-major, so what they wrote reads
differently now, and as `zarr-python` has always read it. Zarr v3 has no such field,
and the chunks of a v3 array are row-major.
