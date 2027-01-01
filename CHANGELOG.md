# Changelog

## `consus-fits 0.8.1`, `consus-hdmf 0.6.2`, `consus-netcdf 0.6.2`, `consus-nwb 0.6.2`, `consus-raster 0.8.2`, `consus-zarr 0.8.1` (unreleased)

- [patch] Six format crates share workspace requirements for Aequitas, its runtime and Eunomia where used. Package patch versions advance because Cargo archives include the original manifests.

## [Unreleased]

### Fixed

- [patch] Python binding: `attributes_at` returns the text of a variable-length
  string attribute, where it returned the reference to the global heap. An array
  of strings has a null byte between two of them. The bytes are those of the file,
  in any encoding. The value of an attribute that was not read is `None`
  ([#315](https://github.com/ryancinsight/consus/issues/315)).
- [patch] Python binding: `max_chunk_bytes` of `ZarrArray.from_store` is the most that
  a chunk may decode to, 64 MiB if it is not given
  ([#406](https://github.com/ryancinsight/consus/issues/406)).

## [consus-raster 0.7.0]

### Changed

- [major] `exif::OpticalView` and `exif::OpticalExif` are `#[non_exhaustive]`, so a later
  version can add tags without a breaking change. Code that reads their fields stays as it
  is. A pattern needs `..`, and a value of one's own starts from `Default::default()`.

## [consus-raster 0.6.3]

### Added

- [minor] `consus_raster::jpeg::decode_with_optics` decodes an image and gives the camera
  metadata of its EXIF segment as an `exif::OpticalView`: maker and model, the focal length
  and its 35 mm equivalent as lengths, and the density of the focal plane. A field that is
  wrong is left out, and the checks are those of `decode`. `exif::parse_optics` does the
  same for a TIFF payload ([#458](https://github.com/ryancinsight/consus/pull/458)).
- [minor] `exif::parse_optical` gives these fields as an owned `OpticalExif`. It has an
  error for a wrong field, and does not check the metadata for presentation
  ([#456](https://github.com/ryancinsight/consus/pull/456)).

## [consus-npy 0.6.0]

### Fixed

- [major] `NpzReader::by_name` and `NpzWriter::add_array` take the name of an array as
  `numpy.savez` does, and add `.npy` for the archive member in every case. A name that ended in `.npy`
  was the member itself, so `by_name("x.npy")` read the array `x`. **Take the suffix off
  such a name: `by_name("x")`.** An archive that an earlier version wrote with the name
  `x.npy` has the array `x`. `np.load` also
  finds an array by the name of its member, which `by_name` does not.

## [consus-mat 0.6.1]

### Added

- With the `std` feature, `v4::write_f64_column` writes a real double column to
  a stream. Empty fixed-parameter vectors retain their zero-by-one shape for
  ITK interchange ([#453](https://github.com/ryancinsight/consus/pull/453)).

## [consus-hdf5 0.7.4]

### Added

- `Hdf5File::read_variable_text` and `SubGroupBuilder::add_variable_ascii` read
  and write the one-element variable-length string datasets used for ITK
  transform names ([#453](https://github.com/ryancinsight/consus/pull/453)).

## [consus-io 0.5.3]

### Added

- [minor] `consus_io::staged::StagedWrite`, with the feature `staged`, writes a file beside
  its path, and creates or replaces the path when it is complete
  ([#452](https://github.com/ryancinsight/consus/pull/452)).

## [consus 0.7.1]

### Added

- [minor] `consus::File` opens and creates HDF5 and FITS files. `consus::backends` has
  `Hdf5Backend` and `FitsBackend`, and `default_backend_registry` has those whose feature
  is on. It was empty, so every `File::open` and `File::create` was `UnsupportedFeature`
  ([#340](https://github.com/ryancinsight/consus/issues/340)).
- [minor] `consus::Dataset::values` reads numbers, `Dataset::write_raw` writes to a
  dataset that exists, and `Group::children` lists a group. `UnifiedBackend` has
  `read_dataset` and `create_dataset_with_data`, with defaults for other backends.
- [minor] `File`, `Group` and `Dataset` of `consus` have `attributes`, to list, read and
  set them. HDF5 has both, and FITS gives the keywords of a header. `UnifiedBackend` has
  `for_each_attribute_at` and `set_attribute`, with defaults for other backends.
- [minor] `consus::File` opens, changes and creates Zarr hierarchies in a directory with the
  feature `zarr`: `consus::backends::ZarrBackend`, which `default_backend_registry` has.
  Groups, attributes, and any selection of a dataset can be read and written in v2 and v3.
  New datasets are v3, with gzip or Zstandard, and the chunk shape of `zarr-python` if none
  is given.
- [minor] The feature `blosc` reads HDF5 datasets that are compressed with Blosc.

### Fixed

- [patch] `consus::Dataset::chunk_shape` and `compression` are those of the dataset. They
  were always `None`. A backend that does not know them is `UnsupportedFeature`.
- [patch] `consus::DatasetBuilder::write` refuses values of another type than the
  configured datatype, and types that are neither numbers nor `bool`. It stored their
  bytes, which could include uninitialized padding. Numbers are stored in the configured
  byte order.
- [patch] `consus::Dataset::read` returns the error of a backend, where it tried another
  read for any error, and `read_parallel` does not copy the data a second time.
  `File::open` returns the error of the file system for a file that does not exist.

## [consus-zarr 0.7.2]

### Added

- [minor] `consus_zarr::Hierarchy` has the groups, arrays and attributes of a store by
  path. It reads and changes Zarr v2 and v3, and creates arrays in v3. It takes every
  `consus_core::Selection`, also points and blocks, and gives the elements in memory.
  `ArrayMetadata::datatype` is their datatype. `Store::list_dir` lists one directory, with
  a default for other stores.
- [minor] `consus-zarr` reads and writes chunks with the Blosc codec, with the `cname`,
  `clevel`, `shuffle`, `typesize` and `blocksize` of the metadata. It is the default of
  `Group.create_array` of `zarr-python` for Zarr v2. The inner compressor `blosclz` can
  only be read, and Snappy is not supported.

### Fixed

- [patch] `consus-zarr` uses the chunk keys that Zarr defines: `0/1` for v2 arrays with the
  dimension separator `/` and the v3 encoding `v2` with `/`, and `c.0.1` for the v3
  encoding `default` with a dot. It took `c/0/1`, `0.1` and `0.1` for them, so arrays of
  other programs read as fill values without an error, and other programs did not find the
  chunks that it wrote. An array without dimensions has the key `0` with `v2`. An
  encoding without a separator has that of its name, and an unknown encoding or separator
  is an error. **Arrays that an earlier version wrote with one of these encodings read as
  fill values, without an error.** Rename their chunks to the keys above, or write them
  again
  ([#342](https://github.com/ryancinsight/consus/issues/342)).
- [patch] `consus-zarr` converts the fill value to the data type of the array, so elements
  that were not written, and the padding of edge chunks, have the values that
  `zarr-python` gives them. Wrong before, without an error: `float16`, whole numbers in a
  float and `1.0` in an integer, the bits of a float (`"0x7fc00001"`), complex numbers,
  `S`, `U` and `V` strings, every big-endian v2 type, and v2 dates without a fill value,
  which are "not a time". A fill value that the data type cannot have is
  `ChunkError::UnsupportedFillValue` where an element needs it
  ([#426](https://github.com/ryancinsight/consus/issues/426)).
- [patch] `consus-zarr` reads the metadata of complex arrays, whose fill value is a pair, and
  `write_zarr_json` writes them. The pair is its JSON in `FillValue::String`.
- [patch] `consus-zarr`: `write_array_selection` writes to a part of a sharded array, which
  was an error. It decodes the inner chunks that the selection has in part, and copies those
  that it does not touch ([#424](https://github.com/ryancinsight/consus/issues/424)).
- [patch] `consus-zarr`: `write_zarr_json` and `write_group_json` with an empty key write the
  document of the root. On an `FsStore` they wrote to `/zarr.json`, outside of the store.
  The document of a group has no `codecs`, which `zarr-python` refuses.
  `FsStore::get` of a key below a chunk is `NotFound`, and not another I/O error.
- [patch] `consus_zarr::store::FsStore::set` replaces a file when the new one is complete. A
  full disk, or a program that ended, left a part of a chunk or of the metadata.
- [patch] `consus-zarr`: a codec, or a setting of one, that the crate does not have is
  `ChunkError::UnsupportedCodec` and `Error::UnsupportedFeature`, with its name. It was a
  chunk that could not be decoded.
- [patch] The settings that a Zarr v2 compressor has beside its `id`, such as `cname`, are
  in its `CompressorNamed::configuration`. They were dropped.
- [patch] `ArrayMetadataV2::to_json` writes the settings of a compressor beside its `id`,
  and no empty `configuration`. `zarr-python` refused the document.

## [consus-hdf5 0.7.3]

### Added

- [minor] `consus-hdf5`: `Hdf5File::read_selection` and `read_selection_into` read a part
  of a dataset, and only the chunks that have it. `read_selection_into` reads chunked
  datasets of any size, and the chunk index is read once for reads of the same dataset.
  `Hdf5File` implements `FileRead`, and `compression_at` is the
  compression of a dataset.
- [minor] `consus_hdf5::file::writer::Hdf5TreeWriter` takes groups and datasets by path in
  any order, and writes them to a file at once. Each commit makes the file complete.
- [minor] `consus_hdf5::file::writer::Hdf5TreeWriter` has `set_attribute` and
  `attributes`, and the writers take opaque datatypes.
- [minor] The feature `blosc` reads datasets with the Blosc filter, 32001.

### Fixed

- [patch] `consus-hdf5` writes the fill value of `DatasetCreationProps` to the file, and
  refuses one that is not one element in every layout. It filled the edge chunks with it
  only. The level of Zstandard is written, too, and link names that are not ASCII are
  marked as UTF-8.
- [patch] `consus-hdf5` reads compound datatypes that have an opaque member without a
  tag, such as NumPy's `V8`. It took the first bytes of the next member for the tag, so
  the dataset was an error.
- [patch] libhdf5 counts the attributes in files of `consus-hdf5`. The object headers had
  no attribute info message, so `len(dataset.attrs)` was 0 in h5py, although each
  attribute could be read.

## [consus-fits 0.7.1]

### Added

- [minor] `consus_fits::encode_image_header` is the header of a new image.
- [minor] `consus-fits` reads and writes any selection of the pixels of an image and of
  the rows of a table, where it took contiguous rows of a table only.
- [minor] `consus_fits::FitsHeader::attributes` gives the cards of a header as attributes.

## [consus-compression 0.6.2]

### Added

- [minor] `BloscCodec` of `consus-compression` writes compressed blocks, with LZ4, zlib or
  Zstandard inside, and shuffles bytes or bits: `with_compressor`, `with_shuffle` and
  `with_block_size`.

### Changed

- [patch] `Crc32` and `Crc32c` of `consus-compression` process 16 bytes at a time and not one,
  which is about four times as fast. Zarr chunks and shard indexes with a `crc32c` codec use
  the latter.

### Fixed

- [patch] `BloscCodec` reads and writes the format of C-Blosc
  ([#332](https://github.com/ryancinsight/consus/issues/332)). It read another header, so
  it had no container with compressed blocks. Data that it stored was shuffled, which
  C-Blosc does not undo, so C-Blosc read other values. **Shuffled data that an earlier
  version wrote with `do_shuffle` has to be written again.**

## [consus-core / consus-io 0.5.2]

### Added

- [minor] `consus-core`: `Selection::try_for_each_run` gives the runs of consecutive
  elements of a selection, and `HyperslabDim::elements_before` and `index_at` convert
  between indices and positions. `FileRead` has `for_each_child_at`,
  `dataset_chunk_shape` and `dataset_compression`, which are `UnsupportedFeature` for an
  implementation without them.
- [minor] `consus_io::StoredArray` reads and writes a selection of an array that is
  stored in row-major order. It reads runs that are near each other together.
- [minor] `consus_core::AttributeValue` is made from numbers, strings and arrays of them
  with `From`.

### Fixed

- [patch] `consus-core`: `HyperslabDim` and `Hyperslab` do not overflow for any values.
  `is_valid_for_extent` is false for blocks that overlap, are empty, or have a stride of
  zero, as in libhdf5. A selection past `usize::MAX` was valid in a release build
  ([#319](https://github.com/ryancinsight/consus/issues/319)).

## [consus-parquet 0.5.1]

### Fixed

- [patch] The Parquet GZIP reader reserves the smaller of the declared page
  size and 1032 times the stored bytes, where it reserved the declared size.
  Its errors are unchanged.
- [patch] Boolean columns with the encoding `RLE` are read, in data pages of version 1 and 2.
  They were an error.

## [consus 0.7.0]

### Breaking

- [minor] `consus` 0.7.0 has `consus-hdf5` 0.7.2, `consus-netcdf` 0.6.0, `consus-zarr`
  0.7.1, `consus-fits` 0.7.0 and `consus-compression` 0.6.1, whose types are in its API.
  Their sections have what changes with them. Zarr shards that earlier versions wrote
  for an array that declares `index_codecs` or `index_location` can need to be written
  again, as the section of `consus-zarr` 0.7.1 says.

### Fixed

- [patch] The example of the README works, and a test runs it. The earlier one used
  `consus::File`, which has no backend yet
  ([#340](https://github.com/ryancinsight/consus/issues/340)).
- [patch] `consus::hybrid` reads embedded Parquet data within the limits of
  `consus-hdf5`. It allocated the size that the file states, so a small file could end
  the process.

## [consus-zarr 0.7.1]

### Fixed

- [patch] `consus-zarr` states the version of `serde_json` that it is tested with, 1.0.154.
  It does not compile with those before 1.0.62.
- [patch] `consus_zarr::chunk::read_array` and `write_array` store the index of a shard
  with its `index_codecs` (`bytes` of either byte order, then `crc32c`) and at its
  `index_location`, which they ignored. They read the shards that `zarr-python` writes
  by default, and it reads theirs. A wrong checksum is `ChunkError::DecompressFailed`,
  and an index that is not supported is `ChunkError::InvalidCodecConfiguration`. Shards
  that earlier versions wrote for an array with such a declaration do not match it, and
  have to be written again. With a declared checksum they are refused, and without one
  nearly always
  ([#345](https://github.com/ryancinsight/consus/issues/345)).
- [patch] `consus_zarr::write_zarr_json` writes documents that `zarr-python` opens. The
  codecs of a shard are JSON lists, where they were text. The metadata of a v2 array is
  translated: its data type has the name of Zarr v3, the byte order is in a `bytes`
  codec, and a `null` fill value is zero. What has no translation is
  `WriteZarrJsonError::Serialize`: Fortran order in more than one dimension, the complex
  and other data types, and codecs other than `gzip`, `zstd` and `crc32c`. So is a fill
  value that the data type cannot have. Names of data types and codecs in v3 metadata
  that this crate does not translate are written as they are
  ([#418](https://github.com/ryancinsight/consus/issues/418)).
- [patch] `consus-zarr` reads and writes arrays of `int8`, `uint8` and `bool` whose
  `bytes` codec has no `endian`, as `zarr-python` leaves it
  ([#344](https://github.com/ryancinsight/consus/issues/344)).
- [patch] `consus-zarr` has the checksum codec under its name in Zarr v3, `crc32c`. The
  name `crc32`, which it had before, still works.
- [patch] `consus-zarr` reads the elements of v3 arrays that were not written as NaN,
  infinity or minus infinity if that is the fill value. They read as zero.
- [patch] `consus_zarr::shard::extract_sharding_config` returns `None` for a list of
  codecs with an entry that is not a codec, where it left the entry out.
- [patch] `consus-zarr` reads numbers in metadata exactly, with `float_roundtrip` of
  `serde_json`. Some floats came out as the one next to them, among them the default
  fill value of netCDF, 9.969209968386869e36, which a comparison for missing values
  then did not find.
- [patch] `consus_zarr::write_zarr_json` returns an error for a fill value that is not a
  number for a float, which it wrote as text or as `null`, and writes the names of
  Zarr v3 for NaN and the infinities.

## [consus-hdf5 0.7.2]

### Added

- [minor] `Hdf5FileBuilder::with_sink` writes a file to any sink with positioned writes,
  such as a file on disk, and `finish_into_sink` returns the sink.
- [minor] `add_contiguous_array` of `Hdf5FileBuilder` and `SubGroupBuilder` writes an
  array through a `ContiguousWriter`, which takes its values in parts, so they need not
  all be in memory.

### Fixed

- [patch] The in-memory HDF5 writer appends contiguous data without first
  zeroing the payload. It reserves space for the headers so a small header
  need not double the buffer for a large single-dataset file.

## [consus-zarr 0.7.0]

What an entry says about another crate comes with the next version of that crate.

### Breaking

- [minor] `consus-zarr` 0.7.0 needs `consus-compression` 0.6.1, whose codecs stop at a
  limit, where 0.6.0 needed 0.5. `CodecPipeline::compress` and `decompress` take a
  `CompressionRegistry` of that crate, so a program that passes one needs the same
  version. The other items of the API are as they were.

### Fixed

- [patch] `consus_zarr::chunk::write_array` stores every chunk of an unsharded
  array at the full `chunks` shape and sets the cells of an edge chunk past the
  array shape to the fill value, the layout `zarr-python` reads (it refuses a
  chunk at its clipped extent). It applies no byte ceiling to the chunk it
  writes. The fill element of a v2 big-endian dtype stays little-endian, and an
  integer fill value on a complex dtype fills the element with the integer's
  bytes.
- [minor] `ChunkError::ChunkSizeOverflow` and `ChunkError::AllocationFailed`:
  `write_array` returns them for a chunk shape that overflows `usize` and for a
  chunk buffer the allocator refuses; a zero chunk extent is
  `ChunkError::ChunkOutOfBounds`.
- [minor] `consus-zarr` decodes a chunk to at most the size that the array gives it,
  and that has to be within 64 MiB. A gzip chunk of 713 kB took 754 MB. A longer
  chunk is `ChunkError::UnexpectedLength`, also from `read_chunk` and for the inner
  chunks of a shard, which had no check of their length. `read_chunk` refuses a
  compressed chunk of more than 64 MiB, where it did so for `zstd` and `lz4` only.
  `CodecPipeline::decompress_within` and `CodecTrait::decompress_within` are new
  ([#402](https://github.com/ryancinsight/consus/issues/402)).
- [minor] `read_array_with_budget`, `read_chunk_with_budget` and
  `write_array_selection_with_budget` of `consus-zarr` have another limit than
  64 MiB. `write_array` writes larger arrays, which `read_array` cannot read. In the
  Python binding it is `max_chunk_bytes` of `ZarrArray.from_store`, and an array that
  is made there has no limit but its chunk shape
  ([#406](https://github.com/ryancinsight/consus/issues/406)).
- [patch] `dtype_to_element_size` of `consus-zarr` has 4 bytes for each character of
  `<U5`, where it had one, and 2 bytes for `bfloat16`. `read_array` can read both
  now. It has no size for a type that it does not know, where it had 1 for any name
  that starts with a `b`.
- [patch] The `bytes` codec of `consus-zarr` swaps the two parts of a complex number,
  and each character of a `U` string, as zarr-python does. It reversed the whole
  element, which exchanged the real and the imaginary part.
- [patch] `read_array` and `write_array_selection` of `consus-zarr` go through the
  elements that each chunk has of the selection, where every chunk went through the
  whole selection. The time grew with the square of the array: 64 MiB of bytes in
  chunks of 1 MiB took 16 s to read by an explicit selection, and take 0.05 s. They
  keep no list of indices, which took 8 bytes for each, and ask the store for about
  16 MiB of chunks at a time, and at most 4,096. A chunk that the selection replaces is not read
  first, and shards that it does not meet are not read
  ([#414](https://github.com/ryancinsight/consus/issues/414)).
- [patch] `read_array` with `Selection::full` returned wrong values for a sharded
  array with inner chunks outside its shape, as `zarr-python` leaves them when it
  shrinks an array. An inner chunk of the wrong size is
  `ChunkError::UnexpectedLength` for a full selection, too
  ([#378](https://github.com/ryancinsight/consus/issues/378)).
- [patch] `write_array` stores the inner chunks of a shard at the full inner shape,
  with the fill value outside the array, and none that is outside as a whole.
  `zarr-python` refuses a smaller one of two or more dimensions.
- [patch] The chunks of a Zarr v2 array with `"order": "F"` are read and written
  column-major. They were row-major, so an array from `zarr-python` had its values
  in the wrong places. An array that Consus wrote with this order has the wrong
  layout in its store, and has to be written again.
- [patch] `write_array` of an array with a dimension of zero stores nothing, where
  it returned `UnexpectedLength`. The size that the dtype states for an element is
  not allocated for it.
- [patch] `read_array`, `write_array_selection`, and both directions of a sharded
  array return `ChunkError::ChunkSizeOverflow` for a chunk shape that overflows
  `usize`, and `ChunkError::ChunkOutOfBounds` for one with a zero or with another
  number of dimensions than the array. They could panic. So could
  `SelectionStep::end` for a step past `u64::MAX`.
- [patch] Decoding or encoding a chunk that no codec changes does not copy it.
- [patch] `write_zarr_json` leaves out the field `order` of an array in row-major
  order. Zarr v3 does not have it, and `zarr-python` refused every document with it.
- [patch] `consus_zarr::shard::write_shard` builds a shard in one buffer, where it
  copied the chunks twice. `write_array` returns `ChunkError::AllocationFailed` for a
  shard that there is no memory for, where the process ended.
  `ShardingConfig::total_inner_chunks` is `usize::MAX` where it overflowed.

## [consus-hdf5 0.7.1]

It needs `consus-compression` 0.6.1. No item is removed or changed in the API. What an
entry says about another crate comes with the next version of that crate.

### Fixed

- [patch] The HDF5 writer rejects compression and explicit filters on contiguous
  datasets before writing anything for them. Chunked writes now use the
  configured DEFLATE or Zstandard level instead of always passing 6. In Python, pass
  `layout="chunked"` and `chunk_dims` with `compression="gzip"`
  ([#407](https://github.com/ryancinsight/consus/issues/407)).
- [minor] `consus-hdf5` reads datasets with a data layout message of version 1 or 2,
  which HDF5 wrote before 1.6.3, and so did MATLAB up to 7.4 for v7.3 files. They
  were `InvalidFormat`. `DataLayout::data_size` is `None` for contiguous data in
  them, since the message does not state it
  ([#404](https://github.com/ryancinsight/consus/issues/404)).
- [minor] `consus-hdf5` reads and writes compact datasets, which have their data in
  the object header, up to 65,531 bytes. The writer put them elsewhere and stated a
  size of 0, so the data was lost, and reads were `UnsupportedFeature`. `consus-mat`
  reads them too, where it had an error of its own
  ([#346](https://github.com/ryancinsight/consus/issues/346)).
- [patch] The writer of `consus-hdf5` refuses a dataset that libhdf5 cannot open,
  before anything is written: a virtual layout is `UnsupportedFeature`, where it
  wrote a layout message without the sources, and data that is not as long as the
  shape needs is `ShapeError` for a contiguous dataset, as it was for a chunked one.
  `encode_layout` and `add_virtual_dataset` refuse a virtual and a compact layout
  ([#405](https://github.com/ryancinsight/consus/issues/405)).
- [patch] `consus-hdf5` reads a chunk that `szip` made longer by more than an eighth
  before another filter. An unlimited dataset of more than 65,535 chunks is refused
  before its chunks are written.

## [consus-raster 0.6.2]

It needs `consus-compression` 0.6.1 and `aequitas` 0.14.2.

### Fixed

- [patch] `consus_raster::png::decode_rgba` stops inflating at the size of the
  image. A PNG of 4 by 4 pixels with 700 MiB of zeros took 754 MB to refuse, for
  any `max_working_bytes`
  ([#402](https://github.com/ryancinsight/consus/issues/402)).

## [consus-compression 0.6.1]

It needs `zrip` 0.8.38. No item is removed or changed in the API.

### Fixed

- [patch] `consus-compression` compiles with each codec alone. `blosc` and `szip`
  failed without `std`, and so did `gzip` together with `alloc`. `gzip` now enables
  `std`, as `deflate` does, and `zstd` and `lz4` enable `alloc`, without which they
  had a codec that could not decompress
  ([#403](https://github.com/ryancinsight/consus/issues/403)).
- [minor] `Codec::decompress_into` stops at its limit in every codec of
  `consus-compression`. Only `deflate` did. `gzip`, `zlib`, raw DEFLATE, `zstd` and
  `lz4` decoded the whole stream and then compared its length, and `szip` refused a
  result shorter than the limit. `zstd` and `lz4` keep the allocation of the buffer,
  as `deflate` does. `zstd` and `lz4` have no other limit there, so a
  chunk over 64 MiB decodes if the caller has room for it. `lz4` refuses a stated
  size above what the block can produce
  ([#402](https://github.com/ryancinsight/consus/issues/402)).

## [consus-mat 0.6.0]

It needs `consus-hdf5` 0.7.1.

### Breaking

- [minor] `consus-mat`: `MatCharArray::data` is `Vec<u16>`, the UTF-16 code units
  that MATLAB stores, where it was a `String`. `new` takes the units, `data()`
  returns `&[u16]`, and `to_string_lossy` gives the former string.
  `row_to_string_lossy` decodes one row of a character matrix, whose surrogate
  pairs column-major order splits. `shape` counts code units, so a character
  outside the Basic Multilingual Plane takes two elements, as in MATLAB. A file
  whose shape counts characters, as scipy writes it, gains columns, and shorter
  rows are padded with spaces. `to_string_lossy` then gives the former string
  followed by that padding
  ([#312](https://github.com/ryancinsight/consus/issues/312)).
- [minor] `consus-mat`: `MatSparseArray` has a new public field, `class`, that
  tells `sparse double` from `sparse logical`. `new` still builds a double
  matrix, and `new_logical` builds a logical one
  ([#299](https://github.com/ryancinsight/consus/issues/299)).

### Fixed

- [patch] `consus-mat` detects and loads MAT v7.3 files as MATLAB writes them, with
  the MAT header in a 512-byte HDF5 user block. They were taken for v4 files. The
  `compress` feature, on by default, now covers deflated HDF5 chunks, which
  needed another crate to enable them
  ([#301](https://github.com/ryancinsight/consus/issues/301)).
- [patch] `consus-mat` returns `UnsupportedFeature` for MAT v7.3 empty arrays,
  object references, and sparse groups. Read as plain datasets they gave the
  dimensions, the reference addresses, or a cell array of index vectors
  ([#302](https://github.com/ryancinsight/consus/issues/302) tracks reading the
  first two).
- [patch] `consus-mat` reads a MAT v5 struct array element by element. It read
  field by field, so an array with several elements and fields had its values in
  the wrong places ([#296](https://github.com/ryancinsight/consus/issues/296)).
- [patch] `consus-mat` decodes MAT v5 sparse values by their stored numeric type,
  which includes the bytes of a logical matrix. It took 8-byte doubles for
  granted, and failed the file or, for int64 storage, returned wrong values
  ([#299](https://github.com/ryancinsight/consus/issues/299)).
- [patch] `consus-mat` treats `nzmax` of a MAT v5 sparse matrix as a capacity. An
  all-zero matrix, or one with unused capacity, no longer fails the file
  ([#311](https://github.com/ryancinsight/consus/issues/311)).
- [patch] `consus-mat` decodes MAT v4 text by its precision. Text that scipy
  writes as bytes loaded as an empty string. A value that is not a character code
  is now an error ([#300](https://github.com/ryancinsight/consus/issues/300)).
- [patch] `consus-mat` detects big-endian MAT v4 records, none of which loaded
  ([#303](https://github.com/ryancinsight/consus/issues/303)).
- [patch] `consus-mat` keeps surrogate pairs in MAT v5 and v7.3 text, where each
  half became U+FFFD, and accepts UTF-8 text whose shape counts UTF-16 code units
  ([#312](https://github.com/ryancinsight/consus/issues/312)).
- [patch] `consus-mat` bounds the walk through the groups of a MAT v7.3 file. A
  group that links to itself overflowed the stack, and a chain of groups that
  link twice to the next had no practical end. Both are now errors.
- [minor] `consus-mat` reads compact datasets of a MAT v7.3 file, where it returned
  `UnsupportedFeature` ([#346](https://github.com/ryancinsight/consus/issues/346)).
- [patch] `consus-mat` copies each MAT v5 matrix once less, and decodes text,
  sparse indices, and big-endian values in loops compiled for the stored type. A
  dense array of 2 million doubles loads in half the time and memory, a sparse
  matrix of 2 million elements in a quarter of the time and half the memory, and
  UTF-16 text in a ninth of the time.

## [consus-fits 0.7.0]

### Breaking

- [minor] `consus-fits` needs `aequitas` 0.14.2 and `aequitas-runtime` 0.6, where 0.6.0
  needed 0.11 and 0.4. Their types are in its API, such as the `RuntimeQuantity` that
  `si_quantity` and `to_si` return, so a program that uses them needs the same versions.
- [minor] `consus-fits`: `FitsColumnValue` has a new variant, `Undefined`, for a
  value that `TNULLn` marks as undefined. Exhaustive matches need an arm for it.
  It covers a `B`, `I`, `J`, or `K` element equal to the integer sentinel, and
  an ASCII-table field equal to the sentinel text, which decoded as an ordinary
  value or failed the row before
  ([#280](https://github.com/ryancinsight/consus/issues/280),
  [#291](https://github.com/ryancinsight/consus/issues/291)).
- [minor] `consus-fits`: a binary-table character column whose `TDIMn` or `rAw`
  format declares an array of strings decodes to `FitsColumnValue::Array` of
  `Chars`. It was one string with the fill between the parts
  ([#292](https://github.com/ryancinsight/consus/issues/292)).

### Added

- [minor] `consus-fits`: `BinaryTform` is the parse of a binary-table `TFORMn`,
  with the element type and `emax` of a `P` or `Q` column, and
  `binary_field_width` is the width of a field in bytes.
  `FitsTableColumn::null_integer` is the typed `TNULLn`.
- [minor] `consus-fits`: `to_physical_integer` on `FitsScaling`,
  `FitsImageScaling`, `FitsImageDescriptor`, and `FitsTableColumn` applies the
  unsigned-integer convention (`BZERO = 2^15`, `2^31`, `2^63`) without `f64`
  rounding. `Bzero` converts from `i64` and `u64` exactly, `Bzero::integer`
  returns the exact offset, and `FitsScaling::from_typed_keywords` keeps it.
  `IntegerValue` gains `to_u64` and `to_f64`.
- [minor] `consus-fits`: `FitsKeyword::blank`, `is_blank`, and `is_commentary`
  for the blank commentary keyword, and `FitsHduKind::fill_byte`.

### Fixed

- [patch] `consus-fits` opens the multi-extension files that astropy writes, and
  decodes their tables. An HDU with `NAXIS = 0` has no data unit and the shape
  `[0]`, where it claimed one element and moved every later header by a record
  ([#278](https://github.com/ryancinsight/consus/issues/278)). The scanner
  accepts the blank-padded `XTENSION` values `'IMAGE   '` and `'TABLE   '`
  ([#279](https://github.com/ryancinsight/consus/issues/279)). These no longer
  fail the whole file: `TNULLn` in a binary table
  ([#280](https://github.com/ryancinsight/consus/issues/280)), the
  variable-length formats `PJ(2)` and `QD(2)`
  ([#282](https://github.com/ryancinsight/consus/issues/282)), a card with a
  blank keyword ([#285](https://github.com/ryancinsight/consus/issues/285)), and
  an integer `BZERO` or `TZEROn` above `i64::MAX`
  ([#290](https://github.com/ryancinsight/consus/issues/290)). A `P` or `Q`
  repeat count above 1 is rejected, as FITS 4.0 section 7.3 requires.
- [patch] `consus-fits`: a binary-table `rX` field is `ceil(r / 8)` bytes, and
  its `Datatype::Opaque` size counts those bytes. It was `r`, which rejected the
  table ([#281](https://github.com/ryancinsight/consus/issues/281)).
- [patch] `consus-fits`: an ASCII-table `Fw.d`, `Ew.d`, or `Dw.d` field without a
  decimal point has the implicit point of FITS 4.0 section 7.2.5, so `12345` in
  `F8.3` is 12.345 and not 12345. A blank numeric field is 0 where it failed the
  row, and an exponent may omit its letter
  ([#291](https://github.com/ryancinsight/consus/issues/291)).
- [patch] `consus-fits`: a binary-table string ends at its first NUL, and one
  with bytes that are not UTF-8 is `InvalidFormat` instead of an empty string
  ([#292](https://github.com/ryancinsight/consus/issues/292)).
- [patch] `consus-fits` ignores zero bytes after the last HDU, as astropy does.
  They failed the file, except for up to one record after an empty primary, which
  the phantom data unit of #278 hid along with any other content. Nonzero bytes
  there are now an error after every HDU.
- [patch] `consus-fits` rejects a `NAXIS` outside 0 to 999 (FITS 4.0 section
  4.4.1.1) before it sizes the axis list. `NAXIS = 9223372036854775807` panicked
  and `NAXIS = 1000000000` reserved 8 GB.
- [patch] `consus-fits` resolves the type code and the null sentinel of a binary
  table cell once, not per element. An array cell takes 35 to 75% fewer
  instructions than before.
- [patch] `consus-fits` fills the last record of an ASCII table with spaces, as
  FITS 4.0 section 7.2.3 requires
  ([#288](https://github.com/ryancinsight/consus/issues/288)).

## [consus-hdmf / consus-netcdf / consus-nwb 0.6.0]

They need `consus-hdf5` 0.7.1 and `aequitas` 0.14.2, whose types are in their API. What
an entry says about another crate comes with the next version of that crate.

### Breaking

- [minor] `consus-nwb` 0.6.0. `TimeSeries` timestamps and `starting_time`
  are aequitas `Time<f64>`. `rate` is `Frequency<f32>`, the NWB float32
  schema value, so it cannot be swapped with the start time. HDF5 still
  stores seconds as f64 and rate as f32. `with_timestamps_seconds`,
  `starting_time_seconds`, and `rate_hertz` expose those numbers.
  TODO(aequitas#248): `session_start_time` stays an ISO-8601 string because
  horae `Instant` has no calendar epoch, and conversion/offset calibration
  is not a counts-to-quantity map yet.
- [minor] `consus-hdmf` 0.6.0. `add_column` and `add_ragged_column` take
  `ColumnName` and `ColumnDescription`. Ragged indexes are `VectorIndex`
  and row ids are `RowId`. A column may carry `ColumnUnit`, written as an
  HDF5 `unit` attribute and read back into aequitas `Time`, `Frequency`,
  `Length`, `ElectricalImpedance`, or `ElectricPotential`.
  `HdmfFileBuilder::unit` returns `Result` and rejects a call made before
  any column. TODO(aequitas#212): electrode positions are still plain lengths.
  TODO(aequitas#248): `Column::times` offsets are not yet instants.

### Added

- [minor] `consus-hdmf`, `consus-netcdf`, and `consus-nwb` have the default feature
  `deflate`, with which they read data that is compressed with gzip. By themselves
  they returned `UnsupportedFeature` for it
  ([#366](https://github.com/ryancinsight/consus/issues/366)).
- [minor] `consus-netcdf` 0.6.0. `NetcdfVariable::unit`, `time_axis`, and
  `packing` parse CF metadata on demand. Units that match an aequitas
  quantity (`m`, `m s-1`, `kg m-2`, `K`, time units) carry that dimension
  and scale. Other strings are kept. A `days since` coordinate is an
  aequitas `Time` duration of the named unit plus the epoch text and
  calendar. TODO(aequitas#248): no epoch instant, and `scale_factor` is
  still the CF formula rather than a counts-to-quantity map. `NetcdfVariable::new`
  still takes a `String` name.

### Fixed

- [patch] `consus-netcdf`, `consus-python`, and the embedded Parquet reader of
  `consus` read contiguous data through `read_dataset_raw`. They allocated what the
  shape stated, so a file of a few hundred bytes could end the process.
- [patch] `consus-hdmf`, `consus-nwb`, and `consus-netcdf` declare text as UTF-8 if
  it is not ASCII, where they declared ASCII always. The namespace text of
  `consus-nwb` and the attributes of embedded Parquet data in `consus` are ASCII if
  they can be, where they were UTF-8 always. Text with a null character is
  `InvalidFormat`, since readers would cut it there. HDMF text columns and booleans
  still have other datatypes than those of hdmf
  ([#325](https://github.com/ryancinsight/consus/issues/325)).
- [patch] `consus-netcdf` writes a dimension without records as an empty scale. It was
  a scalar without data, whose value h5py could not read, and it came back with the
  size 1 (part of [#297](https://github.com/ryancinsight/consus/issues/297)).
- [minor] `read_string_dataset` of `consus-nwb` reads variable-length text from chunked
  and compact datasets, where it was `UnsupportedFeature`.

## [consus-hdf5 0.7.0]

This version follows 0.6.1, since 0.6.2 was not published. It needs `consus-core`
and `consus-io` 0.5.1, and `consus-compression` 0.6.0. What an entry says about
another crate comes with the next version of that crate.

### Breaking

- [minor] `consus-hdf5`: `Hdf5Attribute` and `OmittedData` are non-exhaustive, so
  that a new field is no breaking change after this version. `Hdf5Attribute::new`
  builds an attribute without a file, in place of a struct literal.
- [minor] `consus-hdf5`: `Hdf5Attribute` has a new public field, `strings`, with
  the values of a variable-length string attribute.
  `decode_value` gives them, as `String` or `StringArray`, where it gave `Bytes`
  with the references to the global heap. `raw_data` still has the references.
  `decode_attribute_value`, which has no file to look in, returns
  `UnsupportedFeature` for variable-length strings and sequences. A string that
  is not in the heap fails `decode_value` of its attribute, and not
  `attributes_at`. Bytes that are not UTF-8 become U+FFFD, as in strings of fixed
  length, and another new public field, `undecoded`, has the original ones
  ([#315](https://github.com/ryancinsight/consus/issues/315)).
- [minor] `consus-hdf5`: `Hdf5Attribute` has a new public field, `omitted`.
  Dense attributes could not be read before. One with
  more data than the byte budget allows, 64 MiB, is in the list without its value,
  and `decode_value` is `ResourceLimit`. The other attributes are not affected.
  `consus-netcdf` returns this error for the model, and `consus-hdmf` for the
  table, so that the attribute is not missing without notice.
- [minor] `consus-hdf5`: `Hdf5Attribute::raw_data` has the bytes of the elements,
  without the padding of the message. A message with less data than its elements
  need is `InvalidFormat`
  ([#314](https://github.com/ryancinsight/consus/issues/314)).
- [minor] `consus-hdf5`: a dataset or attribute with a null dataspace has the new
  shape `Shape::null()`, which is not a scalar. `read_dataset_raw` returns no
  bytes for it, and the attribute decodes to an empty array. In the Python
  binding, `dataset_at(path).shape` is `None`, as in h5py. `consus-mat` returns
  `UnsupportedFeature`
  ([#287](https://github.com/ryancinsight/consus/issues/287)).

### Added

- [minor] `consus-hdf5`: `deflate` is a default feature, so a dataset that h5py
  writes with `compression="gzip"` is readable without it being named
  ([#366](https://github.com/ryancinsight/consus/issues/366)). With
  `default-features = false` it has to be. It could be on by accident before, if
  another crate enabled it for the `consus-compression` that both used.
- [minor] `consus-hdf5` follows shared header messages: committed datatypes of
  datasets and attributes, and the shared message heaps that
  `H5Pset_shared_mesg_nindexes` creates, for dataspaces, datatypes, fill values,
  filter pipelines, and attributes. The asynchronous reader does too.
  `read_object_header` and `async_read_object_header` put the content in place of
  the reference. `HeaderMessage::is_shared` and `HeaderMessage::body` tell the two
  apart. `dataset_at_with_ieee_float_encoding` admits a committed datatype
  ([#339](https://github.com/ryancinsight/consus/issues/339)).
- [minor] `consus-hdf5`: `Hdf5File::open_with_budget` and
  `AsyncHdf5File::open_with_budget` set the limits on what the metadata of a file
  and a chunked dataset may take. In the Python binding, `Hdf5File.open_path` has the argument
  `max_alloc_bytes`.
- [minor] `consus-hdf5`: `encode_dataspace_in` and `encode_attribute_in` encode for
  the length size of a file. `encode_dataspace` and `encode_attribute` stay for
  lengths of 8 bytes.
- [minor] `consus-hdf5`: `btree::v2::record_type` has the names of types 1 to 4,
  which are huge objects of fractal heaps, and `SHARED_MSG` for type 7. The former
  names of these types, and `HUGE_OBJECT` for a type 48 that the format does not
  have, are deprecated.
- [minor] `consus-hdf5` reads every chunk index of data layout versions 3, 4, and
  5: a version 1 B-tree of any depth, a single chunk, an implicit index, a fixed
  array with or without pages, an extensible array, and a version 2 B-tree. HDF5
  2.0 writes version 5 for filtered datasets with `libver='latest'`. The arrays
  number the chunks over the maximum extent, so a dataset below it reads
  correctly too, and chunks that `H5D_CHUNK_DONT_FILTER_PARTIAL_CHUNKS` leaves
  without filters are read as such. The checksum of each index block is verified
  ([#275](https://github.com/ryancinsight/consus/issues/275),
  [#277](https://github.com/ryancinsight/consus/issues/277)).
- [minor] `consus-hdf5` writes fixed arrays of more than 1,024 chunks for layout
  version 4, in pages.
- [minor] `consus-hdf5`: `BTreeV2InternalNode::parse_at_depth` and
  `async_parse_at_depth` parse a node at any depth. `parse` and `async_parse`
  stay for a node whose children are leaves.
- [minor] `consus-hdf5`: `Hdf5File::addressed_source` and
  `AsyncHdf5File::addressed_source` read the source at the addresses that the
  file stores, which count from the superblock. Pass it to
  `heap::resolve_vl_references` and the functions of `file::reader` in place of
  `source()`, which stays positioned from byte 0. The two differ only for a file
  with a user block. `superblock::superblock_offsets` yields every offset at
  which a superblock may start.
- [minor] `consus-hdf5`: `Hdf5File::find_path` gives the address of an object that
  may be absent, or `None`. It is `open_path` with `None` for `NotFound`, so a
  group that cannot be read is still an error.
- [minor] `consus-hdf5`: `Hdf5File::read_array` reads a whole dataset as numbers of
  the type that the caller names, with the conversion of
  `consus_core::decode_exact`, and `find_array` one that may be absent.
  `Hdf5Array::dims` gives its dimensions for a row-major array, or for the
  column-major one that MATLAB, Fortran, and Julia store with its dimensions
  reversed. Numbers that take only some of the bits of an element, and floats that
  are not IEEE 754, are `UnsupportedFeature`. A volume of 256^3 doubles takes
  131 MiB and 61 ms, where the raw read and a decode take 258 MiB and 104 ms. In
  chunks of 64^3 it takes 133 MiB and 60 ms, not 260 MiB and 126 ms.
- [minor] `consus-hdf5` writes chunked datasets in groups too. `SubGroupBuilder`
  and `add_group_with_children` returned `InvalidFormat` for them.
- [minor] `consus-hdf5`: `file::writer::ArraySpec` and `AttributeSpec` describe a
  dataset and an attribute in Rust values, and `add_array` and
  `add_root_attributes` write them. The datatype comes from the values. Text is an
  ASCII string of fixed length, or a UTF-8 one if it has to be. The dimensions of a
  column-major array are stored reversed. `add_array` checks that the dimensions
  have as many elements as there are values. `AttributeSpec::parts` is the form
  that the other writers take, and `encode_fixed_strings` encodes a dataset of
  text.
- [minor] `consus-hdf5`: `datatype::charset_from_flags` and `datatype::map_string`
  are deprecated. The place of the character set depends on the kind of string,
  which they do not take into account, and nothing uses them.

### Fixed

- [patch] `consus-hdf5` reads files whose offsets or lengths have 2 or 4 bytes.
  Dimensions have the size of lengths, where 8 bytes were read, which gave a
  chunked dataset megabytes of zeros after its values. The undefined address of
  every offset size is read as `UNDEFINED_ADDRESS`, so a dataset without storage
  has its fill value, also through `consus-netcdf`, `consus-mat`, and the Python
  binding. The padding of global heap headers is skipped. The writer had the same
  dimension size, and libhdf5 opens the files that it writes now.
  `parse_dataspace` takes the length size, where it took the offset size and
  ignored it. The name offset in a symbol table entry has the size of a length, as
  libhdf5 writes it, so files of superblock versions 0 and 1 with two different
  sizes open, and `add_v1_group_with_children` writes such entries
  ([#367](https://github.com/ryancinsight/consus/issues/367)).
- [patch] `consus-hdf5` reads dense attributes, which is how HDF5 1.8 and later
  formats store more than 8 attributes of an object. The heap ID comes first in a
  record of their name index
  ([#283](https://github.com/ryancinsight/consus/issues/283)).
- [patch] `consus-hdf5` reads tiny and huge objects of fractal heaps. The type of
  a heap ID was read from the bits of its version, and the B-tree of huge objects
  with another record layout. An ID with room for the address and length of a huge
  object holds these. A heap with I/O filters is `UnsupportedFeature`, where it
  gave the filtered bytes
  ([#363](https://github.com/ryancinsight/consus/issues/363)).
- [patch] `consus-hdf5` locates the blocks of a fractal heap as libhdf5 does. The
  number of rows that the root block starts with does not change their sizes, and
  the rows of a nested indirect block follow from its size
  ([#364](https://github.com/ryancinsight/consus/issues/364)).
- [patch] `consus-hdf5` verifies the checksum of the header and each node of a
  version 2 B-tree, and returns `Corrupted` if it does not match
  ([#365](https://github.com/ryancinsight/consus/issues/365)).
- [patch] `consus-hdf5` reads compound datatypes of version 2, which h5py writes by
  default for a compound with an array member. In version 1, the dimensions of a
  member give it an array datatype
  ([#284](https://github.com/ryancinsight/consus/issues/284)).
- [patch] `consus-hdf5`: the asynchronous reader follows the continuation blocks of
  version 2 object headers. It looked for them with another message layout.
- [patch] `consus-hdf5` bounds a listing of links or attributes to four times the
  byte budget, 256 MiB. In a small file, many index records could name one large
  heap object, or many pointers one node.
- [patch] `consus-hdf5`: `resolve_vl_references` finds each object of a global heap
  collection in constant time, and copies only the objects that are referenced.
  100,000 references to a collection of 65,535 objects took seconds. What is copied
  or read more than once, as with many references to one object, is limited to four
  times the byte budget.
- [patch] `consus-hdf5` writes a dataset without data with an undefined address.
  libhdf5 did not open one with an extent of 0.
- [patch] `consus-hdf5` gives elements without storage the fill value of the
  dataset. In a partly written dataset with a version 1 B-tree they were zero
  ([#273](https://github.com/ryancinsight/consus/issues/273)), and a dataset that
  was never written failed with `Overflow`, also through `consus-netcdf`,
  `consus-mat`, and the Python binding
  ([#338](https://github.com/ryancinsight/consus/issues/338)). With the fill time
  "never" they are zero, as in h5py. A dataset with raw data in external files is
  `UnsupportedFeature`.
- [patch] `consus-hdf5` rejects a chunk B-tree whose keys do not increase. A node
  that several parents share gave the same chunks once for each parent, so a file
  of 84 kB kept a read busy for more than a minute
  ([#277](https://github.com/ryancinsight/consus/issues/277)).
- [patch] `consus-hdf5` reads the chunks that libhdf5 writes with the Fletcher-32
  filter, and writes the checksum of libhdf5. It rejected nearly all of them. Files
  of earlier versions stay readable
  ([#271](https://github.com/ryancinsight/consus/issues/271)).
- [patch] `consus-hdf5` stops a filtered chunk that expands past its declared
  size, with `ResourceLimit`. A deflate stream for a chunk of 100 bytes expanded to
  64 MiB before it was rejected. `read_chunk_raw` had returned such
  a chunk, and has the same limit now. With `parallel-io` the decoded chunks that
  wait for the copy stay within the byte budget, or are one chunk.
- [patch] `consus-hdf5`: `read_fill_value` and `fill_value_at` find the value in
  version 1 and 2 messages, which every file with `libver='earliest'` has, and in
  the old fill value message. They took a "defined" field of 2 for granted, where
  libhdf5 writes 1.
- [patch] `consus-hdf5` writes chunk indexes that libhdf5 reads. A filtered
  dataset with layout version 4 did not open, for a missing part of the layout
  message and records of the wrong size; it now has a fixed array, as libhdf5
  gives it. A dataset with an unlimited dimension has a version 2 B-tree, where a
  fixed array put the chunks in the wrong places. A shuffle filter has the
  element width as its parameter, without which libhdf5 fails to read a chunk.
  Files from earlier versions stay readable by Consus
  ([#275](https://github.com/ryancinsight/consus/issues/275),
  [#277](https://github.com/ryancinsight/consus/issues/277)).
- [patch] `consus-hdf5` reads version 2 B-trees with two or more levels of
  internal nodes. A group with more than about 1,150 links, or fewer with some
  insertion orders, failed to list with `BufferTooSmall`
  ([#362](https://github.com/ryancinsight/consus/issues/362)).
- [patch] `consus-hdf5` resolves the filters of a dataset once, and reuses two
  buffers for all chunks. An unfiltered chunk whose rows are adjacent in the
  dataset is read straight into the result. Of 48 MB datasets, one with deflate and
  shuffle reads in less than half the time, and unfiltered ones in about two
  thirds.
- [patch] `consus-hdf5` reads files with a user block. It found the superblock at
  512, 1024, or 2048 but then read every address from byte 0, so each such file
  failed at the root group. It also finds a superblock at any later power of two
  ([#301](https://github.com/ryancinsight/consus/issues/301)).
- [patch] `consus-hdf5` reads and writes the character set of a fixed-length
  string in bits 4 to 7 of the class bit field, as the specification and libhdf5
  do. It used a reserved byte, so UTF-8 strings from h5py were reported as ASCII,
  and those of Consus declared ASCII to other readers. UTF-8 strings written by
  0.6.1 and earlier still read as UTF-8. The padding type is not reported yet
  ([#374](https://github.com/ryancinsight/consus/issues/374)).
- [patch] `consus-hdf5` follows the soft links of a version 1 group, which is the
  format that h5py and MATLAB write by default. `open_path` had `NotFound` for
  such a link, and the listing of the group left it out. `open_path` also said
  that nothing was there if a version 1 group or the link
  information of a version 2 group was damaged. It returns the error now. The
  listing of an empty version 2 root group is empty, where it was an error.
  `consus-netcdf` and `consus-mat` leave out soft and external links, which failed
  the read of a file with version 2 groups. `.` in a path or a link is the group
  itself. A lookup follows at most 40 links in all, so a small file of links that
  name each other twice cannot take forever.
- [patch] `consus-hdf5`: `read_dataset_raw` reads a contiguous dataset of any size
  if the file has all its bytes. More than 64 MiB or 16 Mi elements were
  `ResourceLimit`, also through `consus-nwb` and `consus-hdmf`.
  The limits stay for a dataset that the file is too short for, and for a chunked
  one, whose bytes in the file can expand. `open_with_budget` changes them. A
  contiguous dataset of variable-length sequences is `UnsupportedFeature` unless the
  caller gives the size of an element. It was read as empty.
- [patch] `consus-hdf5` refuses an object header message of more than 65,535 bytes,
  such as an attribute with a large value, with `CapacityExceeded`. The builder
  returns it when the attribute or its dataset is added, and can go on without it. Its size wrapped, and the file had an object
  that no reader could open
  ([#368](https://github.com/ryancinsight/consus/issues/368)).
- [patch] `consus-hdf5` writes the size of the data in the layout of a contiguous
  dataset. It was 0, so `H5Dget_storage_size` and `h5dump -p` said that a dataset
  had no storage
  ([#346](https://github.com/ryancinsight/consus/issues/346)).
- [patch] Preserve full edge-chunk strides on HDF5 reads and writes,
  pad with the dataset fill value and align v1 tree delimiters. Decode
  predefined v2 filter messages and respect fixed-array offset widths.
  Reject ambiguous legacy layouts, unsupported index sizes and file
  addresses that cannot fit the selected offset width. [#272](https://github.com/ryancinsight/consus/issues/272)

## [consus-compression 0.6.0]

The first two changes reach the results of a caller, so the crates that need 0.5.0
stay on it.

### Breaking

- [minor] `consus-compression`: `Fletcher32` is the checksum of libhdf5. It sums
  big-endian words, puts an odd last byte in the high half of a word, and keeps
  `0xFFFF` for a multiple of 65535. It gave another value for nearly every input,
  so `consus-hdf5` rejected the chunks that libhdf5 writes with this filter.
  libhdf5 read those of Consus only through its fallback for HDF5 1.6.2, which
  does not cover a multiple of 65535. The result no longer depends on how the
  input is divided over `update` calls. `consus-hdf5` 0.7.0 accepts the values of
  both libraries, and those of its own earlier versions. 0.6.1 compares one value
  only, so with this version it would reject its own files
  ([#271](https://github.com/ryancinsight/consus/issues/271)).
- [minor] `DeflateCodec`, `ZlibCodec`, `GzipCodec` and `RawDeflateCodec`
  decode any stream its bytes can carry under any `expected_size`, 0 and
  `usize::MAX` included. `expected_size` is a capacity hint: the reservation
  is the smaller of it and 1032 times the compressed length, one the
  allocator cannot supply is dropped, and the result is shrunk to its length.
  Zlib held the output to 64 MiB and gzip and raw DEFLATE to `max(declared,
  64 MiB)`; all four now stop at 1032 times the compressed length.
  A caller that has to limit the result uses `Codec::decompress_into`.
  `consus-zip` still passes the member's declared size as its byte ceiling,
  so its errors are unchanged.

### Added

- [minor] `consus-compression`: `Codec::decompress_into` and
  `ShuffleFilter::apply_into` reuse the buffer of the caller. `decompress_into`
  takes the most bytes that the result may have, and a stream with more is
  `ResourceLimit`. The deflate codec decodes in one step and stops at that limit.
- [minor] `codec::flate::MAX_DEFLATE_EXPANSION` (1032): the most output one
  byte of DEFLATE can decode to (RFC 1951 sections 3.2.5 and 3.2.7).
- [minor] `FlateFraming::ceiling` has a default body, `max(expected_size,
  budget.max_alloc_bytes)`, and is `#[must_use]`; the three framings no longer
  implement it. `flate2_decompress::<ZlibFraming>` under a caller budget now
  admits a declaration above it, as the gzip and raw framings already did.

### Fixed

- [patch] `consus-compression` compiles without `alloc` if another crate enables
  that feature of `consus-core`.

## [consus-core / consus-io 0.5.1]

### Added

- [minor] `consus-core`: `Shape::null` and `Shape::is_null`, for an object that
  has a datatype and no elements.
- [minor] `consus-core`: `decode_exact` converts stored integers, floats, booleans
  and enumerations to any `NumericElement`, which is an integer of 8 to 64 bits,
  `f32` or `f64`. A value that the type does not hold is an error that names it
  and its position. `decode_to_u64` wraps a negative integer and `decode_to_f64`
  rounds a large one, and both stay as they are. `NumericElement::DATATYPE` is the
  datatype that stores a type, `encode_elements` gives its bytes, and
  `decode_in_place` reads them into a slice without a second buffer.
- [minor] `consus-core`: `ParseBudget::read_with_hint` reads a stream as
  `read_bounded` does, but takes the initial capacity as a hint. One above the
  budget is clamped to it, and one the allocator cannot supply is dropped and the
  buffer grows from the data. `read_bounded` still refuses both.
- [minor] `consus-core`: `Error::shape` builds a `ShapeError` in a crate that does
  not know whether `consus-core` has the `alloc` feature.

### Fixed

- [patch] `consus-io`: `ReadAt` for `std::fs::File` reads at the position with one
  system call on Unix and Windows. It moved the cursor that all users of the file
  share, so threads that read one file got the bytes of each other, or an end of
  file. `consus-hdf5` with `parallel-io` could return wrong values for that reason
  ([#320](https://github.com/ryancinsight/consus/issues/320)).

## [consus-raster 0.6.1]

- Added bounded pure-Rust RFC 2083 PNG encoding and decoding (`consus_raster::png`, #388).

## [consus-fits / consus-raster 0.6.0]

### Breaking

- [minor] `consus-fits` 0.6.0 types FITS scaling. `Bscale` is an aequitas
  dimensionless ratio and `Bzero` is an offset in the declared unit, so the
  two cannot be swapped. `FitsTableColumn::new` is replaced by
  `FitsTableColumn::from_parts` with named fields (`ByteWidth` and
  `ColumnOffset` are distinct). `BUNIT` and `TUNITn` parse to an aequitas
  unit when the grammar matches, and the original text is kept when it does
  not. `to_physical` applies `BSCALE * stored + BZERO`. The umbrella crate
  re-exports this API as `consus` 0.7.0. WCS keywords and `DATE-OBS` instants
  stay untyped until aequitas provides affine positions and an epoch instant
  (`aequitas#212`, `aequitas#248`).
- [minor] `consus-raster` 0.6.0. `Orientation::source_coordinate` takes
  `Extent { width, height }` and `Coord { x, y }`. JFIF APP0 units bytes
  other than 0, 1, and 2 are rejected. EXIF and JFIF densities are
  `PixelDensity` values. Decode compares them only when both are physical,
  in dots per metre using aequitas inch and centimetre scales, and allows
  half of one JFIF integer count. An aspect-only density is not a disagreement.
  TODO(aequitas#212): there is still no length-per-pixel quantity.

## [consus-raster 0.5.1]

- The lossless JPEG decoder accepts version 1 grayscale LJIF metadata with
  zero flags and mode and preserves the decoded samples.

## [consus / consus-zarr 0.6.0]

### Breaking

- [major] Zarr v2 writes apply filters in their declared order before the compressor.
  Reads decompress first and undo the filters in reverse. The `shuffle` filter
  now honors its `elementsize`. For stores written by an older Consus with both
  filters and a compressor, read the data with the original version and rewrite
  it with this version. The metadata does not distinguish the two byte layouts.

- [major] Zarr `gzip` and `zlib` writes reject a declared `level` outside
  `0..=9` instead of clamping it to 9 or replacing it with 6. `-1`, zlib's
  default-compression sentinel, selects level 6, and an absent level stays 6.
  A level in a Zarr v2 `configuration` object (`{"id":"zlib","configuration":
  {"level":10}}`) is no longer dropped: `CodecConfiguration` carries every
  member of the object (new public `members` field). A nested `level` now
  changes the bytes written by `gzip` and `zlib` (validated as above) and
  by `zstd` (applied after its clamp to -8..=4, 0 meaning 1; it was
  ignored and zstd wrote at 3). `lz4` and `blosc` ignore the level, and
  `deflate`, present only when another crate enables consus-compression's
  `deflate` feature, now applies it clamped to 0..=9. A `level` declared both
  inline beside `id` and in `configuration`, with different text, is rejected
  for every codec except `bytes` and `crc32`, on a compressor or a `filters`
  entry whose `id` is a name or an HDF5 filter number. Members declared
  inline beside `id` on a `filters` entry (`{"id":"zlib","level":10}`) or a
  numeric-id compressor (`{"id":32015,"level":1}`) are carried the same way
  (new public `members` field on `FilterConfig` and `FilterIdConfig`): a
  gzip/zlib filter level now reaches the encoder and an invalid one is
  rejected, where it was written at 6, and a numeric-id `zstd` compressor's
  inline level changes the written bytes, where zstd wrote at 3. A `null`
  level is rejected for gzip and zlib in a `configuration` object, on a
  filter entry and in Zarr v3; an inline `null` on a string-id compressor
  reads as absent for every codec, since `to_json` writes it for no level.
  The rejection is the new `ChunkError::InvalidCodecConfiguration` variant,
  and `ChunkError` is now `#[non_exhaustive]`: exhaustive downstream matches
  must add a wildcard arm. Reads never consult `level`. This reverses the
  0.5.0 entry below that oversized levels clamp to 9.

- The umbrella crate's opt-in `zarr` feature now re-exports `consus-zarr`
  0.6, including the non-exhaustive `ChunkError` contract.

## [consus-hdf5 0.6.1]

### Fixed

- Batch variable-length HDF5 references that share a global heap collection
  without changing result order or which invalid reference is reported first.

## [consus-hdf5 0.6.0] - 2026-11-21

### Added

- Opt-in exact IEEE binary16, binary32, and binary64 dataset admission in
  either byte order. The checked lookup compares the original HDF5 datatype
  fields before returning ordinary dataset metadata. See [ADR 0011](docs/adr/0011-exact-ieee-dataset-admission.md).
- This release covers `consus-hdf5`. Its Consus sibling dependencies continue
  to resolve from their published 0.5 series.

## [0.5.0] - Unreleased

### Breaking

- [major] Parquet column codec numbers now follow the specification.
  `CompressionCodec::Zlib` is removed, `Lzo` is added, and discriminants
  change. Exhaustive downstream matches must be updated. GZIP pages now
  use RFC 1952 rather than raw DEFLATE. Deprecated LZ4 (5) is unsupported;
  use LZ4_RAW (7) for new data. Existing Consus files using GZIP, ZSTD,
  LZ4_RAW, legacy LZ4 or ZLIB require provenance-aware migration;
  UNCOMPRESSED and SNAPPY files retain their codec interpretation.
  See [compatibility and migration](docs/parquet-compatibility.md) and ADR0009.
- [major] GZIP decoding reads all members and rejects trailing non-member
  bytes, including in Zarr chunks. Parquet readers reject mismatched decoded
  page lengths and V2 headers smaller than their level sections.
- [major] Public HDF5 async bounds use Moirai 0.12. Migrate custom
  positioned readers from the published HDF5 0.4.0/Moirai 0.10 identity.
- Provider coherence, normalized package verification, registry ownership
  and release approvals still gate publication.

### Added

- [minor] Select a named MATLAB Level-5 variable without decoding the values
  of unrelated matrices. `MatNumericClass::datatype` exposes the normalized
  scalar type for the shared Consus decoder.

### Fixed

- [patch] Decode packed MATLAB Level-5 double payloads using the stored
  scalar type, preserving the declared class and column-major order.
  Accept unpadded compressed elements emitted by SciPy and restore the
  alloc-only MAT build.

- [patch] Honor the configured Zarr `zlib` compression level when writing
  chunks. Keep default level 6, valid gzip levels, and framing unchanged.
  Clamp oversized unsigned gzip/zlib levels to 9 before signed conversion
  rather than wrapping negative. Existing release and registry holds still apply.

- [patch] Parse scalar NPY header dictionaries by structure. Accept either
  key quote delimiter and arbitrary key order, reject malformed boolean/tuple
  tokens, and consume the complete dictionary before reading payload values.
  Preserve parenthesized literals, comments and adjacent strings across all
  Python physical line endings. NPZ member reads use the same boundary.

## [0.4.0] - Unreleased

### Breaking

- [major] Public HDF5 async reader bounds use Moirai 0.10's nominal
  AsyncReadAt/AsyncLength traits. Published 0.3 used 0.9.3; callers crossing
  this boundary migrate provider identity. Workspace and internal versions
  advance together to 0.4. ADR0006 records the published baseline.
- [major] `consus_npy::Error::Zip` wraps `consus_zip::Error` instead of
  `zip::result::ZipError`, and `NpzWriter` needs only `Write`, not
  `Write + Seek`. ADR0007 records the first-party container.

### Added

- [minor] `consus-zip`: a bounded ZIP container for stored and DEFLATE
  members, with CRC-32 and ZIP64. No filesystem extraction exists. Every
  declared offset and length is checked against the region that holds it, and
  DEFLATE output against the 1032:1 expansion bound, before any read or
  allocation. A fuzz target covers malformed archives.
- [minor] `consus_compression::codec::raw_deflate::RawDeflateCodec`: unframed
  DEFLATE (RFC 1951), ZIP compression method 8.
- [minor] Support CPython 3.14 with PyO3/build-config 0.30.1, preserving the
  Python names, values and cloned class extraction contract. Retain the older
  wheel interpreters and run the actual format interoperability suite in CI.

### Fixed

- [patch] Refresh the provider lock onto the current cohort: Apollo DCT/DST
  core 0.17.2, Eunomia 0.12, Aequitas 0.3.2, Hephaestus 0.28, Moirai 0.11.3,
  and Hermes 0.9.2 at their fetched default heads. The previous lock pinned
  Apollo 0.17.1, whose Eunomia requirement excluded 0.12 and broke fresh
  resolution.
- [patch] Retain symbols in optimized release artifacts: Apple dyld rejects the
  stripped extension's misaligned LINKEDIT string pool. Preserve thin LTO,
  opt-level 3 and one codegen unit; CI now imports and tests the release wheel.
- [patch] Forward the caller-supplied variable element width through chunked
  HDF5 reads. Keep fixed-width dispatch and missing-width rejection; verify
  actual plain/compressed global-heap string references without weakening the
  existing HDMF string-column oracle.
- [patch] Remove the third-party `zip` crate (RUSTSEC-2026-0367/0368/0369):
  NPZ reads and writes through `consus-zip`. Refresh compatible root/fuzz
  dependencies through normal resolution.
- [patch] Compare the async provider regression with published HDF5 0.3 and
  Moirai 0.9.3, retaining the identical caller and two E0277 error assertions.

## [0.3.0] - 2026-10-15

### Breaking

- [major] Public HDF5 async readers require Moirai 0.9 positioned-reader
  traits. Published Consus HDF5 0.2.0 uses Moirai 0.7; identical trait text
  does not preserve identity across those package versions. Callers migrate
  their AsyncReadAt/AsyncLength bounds and reader implementations to the same
  Moirai 0.9 provider identity. ADR0005 records the uniform 0.3.0 boundary.
- The intermediate 0.2.1 patch-class claim and first-upload handoff are
  withdrawn. Its publisher is cancelled before publishing job steps execute.
  A comparison with current main alone did not cover the published baseline.

### Fixed

- Preserve Apollo core 0.17 admission, Moirai 0.9.3, real JPEG reconstruction,
  Rust 1.95, all existing production Rust/features and test budgets.
- [patch] Add the executed public generic-consumer regression: published
  0.2.0/Moirai0.7 passes; unchanged caller on current Consus fails exactly two
  E0277 errors; migrated Moirai0.9 caller passes. No adapter or source patch.

## [0.2.1] - 2026-10-15

### Fixed

- [patch] Admit Apollo DCT/DST core 0.17 in the private JPEG transform. The
  former 0.16 requirement rejects current Apollo main before compilation.
- [patch] Complete the approved Moirai update with 0.9.3 and canonical Git
  locks. Preserve every registry identity, public API, feature, and Rust 1.95
  minimum. The async public boundary already uses the Moirai 0.9 contract on
  main; this patch retains that contract.
- [patch] Add an overlay-free fresh-consumer regression that exercises real
  JPEG encode/decode, exact constant samples, and image metadata.
