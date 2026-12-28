//! Codec pipeline execution for Zarr chunks.
//!
//! ## Zarr v3 Codec Chain
//!
//! Zarr v3 stores a codec chain in `zarr.json`. Each codec in the chain
//! is applied in order when writing and reversed when reading. The chain
//! always starts with a bytes-level codec (for endianness) and may include
//! compression/decompression codecs.
//!
//! ## Codec Order
//!
//! For reading (decompress): chain is applied in reverse order.
//! For writing (compress): chain is applied in forward order.
//!
//! ## Supported Codecs
//!
//! | Name | Direction | Description |
//! |------|-----------|-------------|
//! | "bytes" | Both | Raw byte transport; swaps byte order when the stored endianness differs from the host |
//! | "crc32c" | Both | CRC-32C (Castagnoli) checksum: appended on write, verified and stripped on read; earlier versions had it as "crc32", which still works |
//! | "gzip" | Both | Gzip compression (RFC 1952) |
//! | "zlib" | Both | Zlib compression (RFC 1950), the Zarr v2 `zlib` compressor; a chunk that begins with the gzip magic `1f 8b` decodes as gzip |
//! | "shuffle" | Both | Byte shuffle using the configured element width |
//! | "zstd" | Both | Zstandard compression |
//! | "lz4" | Both | LZ4 block compression |
//! | "blosc" | Both | Blosc meta-compressor |

#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
mod blosc;

#[cfg(feature = "alloc")]
use alloc::borrow::Cow;
#[cfg(feature = "alloc")]
use alloc::boxed::Box;
#[cfg(feature = "alloc")]
use alloc::string::ToString;
#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use alloc::vec::Vec;

#[cfg(feature = "alloc")]
use consus_core::Result;

#[cfg(feature = "alloc")]
use consus_compression::{Filter, FilterDirection, ShuffleFilter, checksum::Crc32c};

#[cfg(feature = "alloc")]
use crate::metadata::Codec;

// ---------------------------------------------------------------------------
// Compression level
// ---------------------------------------------------------------------------

/// Compression level hint passed to codecs.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Copy)]
pub struct CompressionLevel(pub i32);

#[cfg(feature = "alloc")]
impl Default for CompressionLevel {
    fn default() -> Self {
        Self(6)
    }
}

// ---------------------------------------------------------------------------
// Endianness helpers
// ---------------------------------------------------------------------------

/// Whether `configured` matches the host byte order.
///
/// Zarr v3 admits exactly `"little"` and `"big"`. `"native"` is not a legal
/// specification but this crate writes it from its own pipeline constructors,
/// where it means the host order by definition, so it is accepted.
///
/// Anything else is an error rather than a no-swap. A typo or a value from a
/// future revision is data this codec cannot interpret, and answering "no
/// swap" to a question it did not understand returns wrong values with no
/// error — the defect this whole path exists to remove.
#[cfg(feature = "alloc")]
fn matches_host_endianness(configured: &str) -> Result<bool> {
    let host_is_little = cfg!(target_endian = "little");
    match configured {
        "little" => Ok(host_is_little),
        "big" => Ok(!host_is_little),
        "native" => Ok(true),
        other => Err(consus_core::Error::UnsupportedFeature {
            feature: alloc::format!(
                "zarr `bytes` codec endian={other:?}: expected \"little\" or \"big\""
            ),
        }),
    }
}

/// Byte-swap every `element_size`-byte word in `data`.
///
/// A length that is not a multiple of `element_size` is an error, not a
/// partial swap. Leaving the tail unreversed produces a buffer whose last
/// element is the opposite endianness from the rest — mixed-endianness data
/// returned as success, which is worse to diagnose than the corruption it
/// came from. The length disagreeing with the dtype means one of the two is
/// wrong, and the caller has to hear about it.
#[cfg(feature = "alloc")]
fn byte_swap_elements(data: &[u8], element_size: usize) -> Result<Vec<u8>> {
    // A zero element size is rejected outright: `is_multiple_of(0)` would
    // accept an empty buffer, and no element is zero bytes wide.
    if element_size == 0 || !data.len().is_multiple_of(element_size) {
        return Err(consus_core::Error::Corrupted {
            message: alloc::format!(
                "zarr `bytes` codec: {} bytes is not a whole number of \
                 {element_size}-byte elements",
                data.len()
            ),
        });
    }
    let mut out = data.to_vec();
    for element in out.chunks_exact_mut(element_size) {
        element.reverse();
    }
    Ok(out)
}

/// numcodecs Shuffle defaults to four-byte elements and treats widths <= 1 as identity.
#[cfg(feature = "alloc")]
fn apply_shuffle(codec: &Codec, direction: FilterDirection, data: &[u8]) -> Result<Vec<u8>> {
    let declared = codec.config_value("elementsize").unwrap_or("4");
    let width = declared
        .parse::<isize>()
        .map_err(|_| consus_core::Error::InvalidFormat {
            message: alloc::format!("zarr shuffle: invalid elementsize {declared:?}"),
        })?;
    if width <= 1 {
        return Ok(data.to_vec());
    }
    ShuffleFilter::new(width.unsigned_abs()).apply(direction, data)
}

// ---------------------------------------------------------------------------
// Checksum codec
// ---------------------------------------------------------------------------

/// The error for a chunk of `length` bytes that may have `limit`.
#[cfg(feature = "alloc")]
fn over_the_limit(length: usize, limit: usize) -> consus_core::Error {
    consus_core::Error::ResourceLimit {
        what: "decompressed chunk",
        requested: length as u64,
        limit: limit as u64,
    }
}

/// Whether a codec name is that of the checksum: `crc32c` in Zarr v3, and `crc32` in
/// earlier versions of this crate.
#[cfg(feature = "alloc")]
pub(crate) fn is_crc32c(name: &str) -> bool {
    matches!(name, "crc32c" | "crc32")
}

/// Width of the trailing checksum the `crc32c` codec appends.
#[cfg(feature = "alloc")]
pub(crate) const CRC32C_LEN: usize = 4;

/// The Zarr v3 checksum: CRC-32C of `data`, little-endian.
///
/// The algorithm is **crc32c** (Castagnoli), not CRC-32/IEEE. They share an
/// output width and agree on nothing else, so using the wrong one produces a
/// checksum a conformant reader rejects — or worse, that this crate's own
/// reader accepts while other implementations do not.
#[cfg(feature = "alloc")]
pub(crate) fn crc32c(data: &[u8]) -> [u8; CRC32C_LEN] {
    Crc32c::compute_slice(data).to_le_bytes()
}

/// Append the checksum to `data`.
#[cfg(feature = "alloc")]
fn append_crc32c(data: Cow<'_, [u8]>) -> Vec<u8> {
    let checksum = crc32c(&data);
    let mut out = match data {
        Cow::Owned(data) => data,
        Cow::Borrowed(data) => {
            let mut out = Vec::with_capacity(data.len() + CRC32C_LEN);
            out.extend_from_slice(data);
            out
        }
    };
    out.extend_from_slice(&checksum);
    out
}

/// Verify the trailing CRC-32C, returning the payload before it.
///
/// A mismatch is [`consus_core::Error::Corrupted`] — the entire purpose of
/// the codec is to convert silent corruption into a loud failure, so this is
/// the one arm that must never fall back to returning the bytes.
#[cfg(feature = "alloc")]
pub(crate) fn strip_crc32c(data: &[u8]) -> Result<&[u8]> {
    let Some(split) = data.len().checked_sub(CRC32C_LEN) else {
        return Err(consus_core::Error::Corrupted {
            message: alloc::format!(
                "zarr `crc32c` codec: chunk is {} bytes, too short to carry a \
                 {CRC32C_LEN}-byte checksum",
                data.len()
            ),
        });
    };
    let (payload, stored) = data.split_at(split);
    // `stored` is exactly CRC32C_LEN by construction of `split`.
    let expected = u32::from_le_bytes([stored[0], stored[1], stored[2], stored[3]]);
    let actual = Crc32c::compute_slice(payload);
    if actual != expected {
        return Err(consus_core::Error::Corrupted {
            message: alloc::format!(
                "zarr `crc32c` codec: checksum mismatch over {} bytes \
                 (stored {expected:#010x}, computed {actual:#010x})",
                payload.len()
            ),
        });
    }
    Ok(payload)
}

// ---------------------------------------------------------------------------
// Codec pipeline
// ---------------------------------------------------------------------------

/// A codec pipeline that applies a chain of codecs in sequence.
///
/// The pipeline maintains a registry reference for looking up codec
/// implementations by name. Codecs are applied in forward order for
/// compression and in reverse order for decompression.
///
/// ## Invariant
///
/// For any pipeline `p` and input data `d`:
/// `p.decompress(p.compress(d)?)? == d`
///
/// This is guaranteed when each registered codec satisfies the round-trip
/// invariant individually.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct CodecPipeline {
    /// Ordered list of codec configurations.
    codecs: Vec<Codec>,
    /// Element size in bytes, used for endianness conversion in the `bytes` codec.
    /// `1` disables byte-swapping (single-byte or variable-length types).
    element_size: usize,
}

#[cfg(feature = "alloc")]
impl CodecPipeline {
    /// Create a new pipeline from an ordered list of codec configurations.
    ///
    /// The codecs are applied in the order given for compression.
    pub fn new(codecs: Vec<Codec>) -> Self {
        Self {
            codecs,
            element_size: 1,
        }
    }

    /// Set the size in bytes of what the byte order applies to.
    ///
    /// This is used when the `"bytes"` codec specifies an endianness different
    /// from the host. It is the size of a number: that of an element, or of one part
    /// of a complex element. A value of `1` (the default) disables byte-swapping.
    pub fn with_element_size(mut self, element_size: usize) -> Self {
        self.element_size = element_size.max(1);
        self
    }

    /// Create a pipeline from a single codec.
    pub fn single(codec: Codec) -> Self {
        Self {
            codecs: vec![codec],
            element_size: 1,
        }
    }

    /// Create an empty (identity) pipeline.
    pub fn empty() -> Self {
        Self {
            codecs: Vec::new(),
            element_size: 1,
        }
    }

    /// Returns the number of codecs in this pipeline.
    pub fn len(&self) -> usize {
        self.codecs.len()
    }

    /// Returns true if this pipeline has no codecs.
    pub fn is_empty(&self) -> bool {
        self.codecs.is_empty()
    }

    /// Returns a slice of the codecs in this pipeline.
    pub fn codecs(&self) -> &[Codec] {
        &self.codecs
    }

    /// The `bytes` codec, shared by both directions. Data that is in the order of
    /// the host already is returned as it came.
    ///
    /// Byte-order conversion is its own inverse, so read and write are the
    /// same operation and must not be two copies that can drift apart.
    ///
    /// The endian key is required rather than defaulted for what has a byte order.
    /// Zarr v3 lets it be absent for data types of one byte, and `zarr-python` leaves
    /// it out there. Otherwise an absent key means the metadata is incomplete;
    /// assuming `"little"` silently produces host-order output on a
    /// little-endian machine and wrong output everywhere else, which is the
    /// class of defect this codec was just fixed for.
    fn apply_bytes_codec<'d>(&self, codec: &Codec, data: Cow<'d, [u8]>) -> Result<Cow<'d, [u8]>> {
        let Some(configured) = codec.bytes_endian() else {
            if self.element_size == 1 {
                return Ok(data);
            }
            return Err(consus_core::Error::InvalidFormat {
                message: alloc::string::String::from(
                    "zarr `bytes` codec has no `endian` configuration; \
                     Zarr v3 requires \"little\" or \"big\"",
                ),
            });
        };
        if matches_host_endianness(configured)? || self.element_size == 1 {
            return Ok(data);
        }
        byte_swap_elements(&data, self.element_size).map(Cow::Owned)
    }

    /// Compress data through the full codec chain.
    ///
    /// Codecs are applied in forward order: the first codec receives
    /// the raw chunk bytes, its output is passed to the second, and so on.
    ///
    /// # Errors
    ///
    /// Returns an error if any codec in the chain fails, including
    /// [`consus_core::Error::InvalidFormat`] when a `gzip` or `zlib` codec
    /// declares a `level` outside `0..=9` (`-1` selects the default 6).
    /// A declared level is never clamped or replaced. Decompression does not
    /// consult `level`.
    pub fn compress(
        &self,
        data: &[u8],
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Vec<u8>> {
        self.encode(data, registry).map(Cow::into_owned)
    }

    /// Apply the codecs to `data`, as [`compress`](Self::compress) does. If none of
    /// them changes it, it is not copied.
    pub(crate) fn encode<'d>(
        &self,
        data: &'d [u8],
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Cow<'d, [u8]>> {
        self.codecs
            .iter()
            .try_fold(Cow::Borrowed(data), |current, codec| {
                self.apply_compress(codec, current, registry)
            })
    }

    /// Decompress data through the full codec chain in reverse order.
    ///
    /// Codecs are applied in reverse: the last codec in the chain receives
    /// the compressed bytes first, its output is passed to the second-to-last,
    /// and so on until the raw chunk bytes are produced.
    ///
    /// The result can be far longer than `data`: a compressed chunk of zeros
    /// expands a thousand times and more. For a chunk whose size is known,
    /// [`decompress_within`](Self::decompress_within) stops at it.
    ///
    /// Returns an error if any codec in the chain fails.
    pub fn decompress(
        &self,
        data: &[u8],
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Vec<u8>> {
        self.decode(Cow::Borrowed(data), None, registry)
            .map(Cow::into_owned)
    }

    /// Decompress a chunk of at most `chunk_bytes` bytes, as
    /// [`decompress`](Self::decompress) does.
    ///
    /// No codec produces more than a chunk of that size can have after the codecs
    /// before it, so a small input cannot expand to a large buffer.
    ///
    /// # Errors
    ///
    /// Those of [`decompress`](Self::decompress), and
    /// [`consus_core::Error::ResourceLimit`] for a longer chunk.
    pub fn decompress_within(
        &self,
        data: &[u8],
        chunk_bytes: usize,
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Vec<u8>> {
        self.decode(Cow::Borrowed(data), Some(chunk_bytes), registry)
            .map(Cow::into_owned)
    }

    /// Apply the codecs to `data` in reverse, as
    /// [`decompress_within`](Self::decompress_within) does if there is a size, and
    /// otherwise as [`decompress`](Self::decompress). If none of them changes the
    /// data, it is not copied.
    pub(crate) fn decode<'d>(
        &self,
        data: Cow<'d, [u8]>,
        chunk_bytes: Option<usize>,
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Cow<'d, [u8]>> {
        let mut current = data;
        for (index, codec) in self.codecs.iter().enumerate().rev() {
            let limit = chunk_bytes.map(|size| self.encoded_limit(index, size));
            current = self.apply_decompress(codec, current, limit, registry)?;
        }
        match chunk_bytes {
            Some(size) if current.len() > size => Err(over_the_limit(current.len(), size)),
            _ => Ok(current),
        }
    }

    /// The most bytes that codec `index` can have had as input, for a chunk of
    /// `chunk_bytes` bytes.
    fn encoded_limit(&self, index: usize, chunk_bytes: usize) -> usize {
        self.codecs[..index]
            .iter()
            .fold(chunk_bytes, |size, codec| match codec.name.as_str() {
                "bytes" | "shuffle" => size,
                name if is_crc32c(name) => size.saturating_add(CRC32C_LEN),
                // A compressor makes data that it cannot compress longer: szip
                // by a byte for each block, which is at most the size of the
                // data, and the others by less than a hundredth. A header is
                // smaller than a page.
                _ => size.saturating_mul(2).saturating_add(4096),
            })
    }

    /// Apply a single codec in the compress direction.
    fn apply_compress<'d>(
        &self,
        codec: &Codec,
        data: Cow<'d, [u8]>,
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Cow<'d, [u8]>> {
        // Applies endian byte-swapping when the configured endianness differs from
        // the host byte order.
        if codec.name == "bytes" {
            return self.apply_bytes_codec(codec, data);
        }
        if is_crc32c(&codec.name) {
            return Ok(Cow::Owned(append_crc32c(data)));
        }
        let data = data.as_ref();
        // Zarr v2 can declare `level` inline and nested; the codecs read
        // the first, so differing declarations are rejected up front.
        codec.declared_level()?;
        let encoded = match codec.name.as_str() {
            "shuffle" => apply_shuffle(codec, FilterDirection::Forward, data),

            // Compression codecs. `zlib` resolves to the RFC 1950 codec, `gzip`
            // to the RFC 1952 codec; the registry owns the framing.
            "gzip" | "zlib" => {
                // Both framing codecs carry the same `level` configuration key.
                // The public gzip-only accessor intentionally excludes zlib.
                let level = codec.deflate_level()?;
                registry
                    .get_by_name(&codec.name)
                    .and_then(|c| c.compress(data, CompressionLevel(level.get())))
            }
            "zstd" => {
                let level = codec.zstd_level().unwrap_or(3);
                registry
                    .get_by_name(&codec.name)
                    .and_then(|c| c.compress(data, CompressionLevel(level)))
            }
            "lz4" => {
                let level = codec.lz4_level().unwrap_or(0);
                registry
                    .get_by_name(&codec.name)
                    .and_then(|c| c.compress(data, CompressionLevel(level)))
            }
            #[cfg(feature = "std")]
            "blosc" => blosc::compress(codec, self.element_size, data),
            // deflate, etc. — look up by name
            name => {
                let level = codec
                    .configuration
                    .iter()
                    .find(|(k, _)| k == "level")
                    .and_then(|(_, v)| v.parse::<i32>().ok())
                    .unwrap_or(6);
                registry
                    .get_by_name(name)
                    .and_then(|c| c.compress(data, CompressionLevel(level)))
            }
        };
        encoded.map(Cow::Owned)
    }

    /// Apply a single codec in the decompress direction.
    fn apply_decompress<'d>(
        &self,
        codec: &Codec,
        data: Cow<'d, [u8]>,
        limit: Option<usize>,
        registry: &dyn CompressionRegistryTrait,
    ) -> Result<Cow<'d, [u8]>> {
        // Reverse the byte-swap applied on compress (symmetric).
        if codec.name == "bytes" {
            return self.apply_bytes_codec(codec, data);
        }
        if is_crc32c(&codec.name) {
            return match data {
                Cow::Borrowed(data) => strip_crc32c(data).map(Cow::Borrowed),
                Cow::Owned(mut data) => {
                    let payload = strip_crc32c(&data)?.len();
                    data.truncate(payload);
                    Ok(Cow::Owned(data))
                }
            };
        }
        let data = data.as_ref();
        let decoded = match codec.name.as_str() {
            "shuffle" => apply_shuffle(codec, FilterDirection::Reverse, data),

            // All compression codecs use the same decompress interface
            name => {
                let codec = registry.get_by_name(name)?;
                match limit {
                    Some(limit) => codec.decompress_within(data, limit),
                    None => codec.decompress(data, 0),
                }
            }
        };
        decoded.map(Cow::Owned)
    }
}

// ---------------------------------------------------------------------------
// Trait for codec registry access
// ---------------------------------------------------------------------------

/// Trait for looking up codec implementations by name.
///
/// This abstracts over `consus_compression::CompressionRegistry` so the
/// pipeline does not need to depend on a concrete type.
#[cfg(feature = "alloc")]
pub trait CompressionRegistryTrait: Send + Sync {
    /// Look up a codec by name.
    fn get_by_name(&self, name: &str) -> Result<Box<dyn CodecTrait + '_>>;
    /// Look up a codec by HDF5 filter ID.
    fn get_by_filter_id(&self, _id: u16) -> Result<Box<dyn CodecTrait>> {
        Err(consus_core::Error::UnsupportedFeature {
            feature: "filter_id_lookup".to_string(),
        })
    }
}

// ---------------------------------------------------------------------------
// Adapter from consus-compression CompressionRegistry
// ---------------------------------------------------------------------------

#[cfg(feature = "alloc")]
impl<T: consus_compression::CompressionRegistry> CompressionRegistryTrait for T {
    fn get_by_name(&self, name: &str) -> Result<Box<dyn CodecTrait + '_>> {
        let codec = consus_compression::CompressionRegistry::get_by_name(self, name)?;
        Ok(Box::new(CodecAdapterWrapper(codec)))
    }
}

/// Wrapper type that owns a dynamically dispatched codec reference.
pub struct CodecAdapterWrapper<'a>(&'a dyn consus_compression::Codec);

impl CodecTrait for CodecAdapterWrapper<'_> {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn hdf5_filter_id(&self) -> Option<u16> {
        self.0.hdf5_filter_id()
    }
    fn compress(&self, input: &[u8], level: CompressionLevel) -> Result<Vec<u8>> {
        self.0
            .compress(input, consus_compression::CompressionLevel(level.0))
            .map_err(|e| consus_core::Error::CompressionError {
                message: alloc::format!("{:?}", e),
            })
    }
    fn decompress(&self, input: &[u8], expected_size: usize) -> Result<Vec<u8>> {
        self.0
            .decompress(input, expected_size)
            .map_err(|e| consus_core::Error::CompressionError {
                message: alloc::format!("{:?}", e),
            })
    }
    fn decompress_within(&self, input: &[u8], limit: usize) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        self.0.decompress_into(input, limit, &mut output)?;
        Ok(output)
    }
}

/// Unified codec trait used within the codec pipeline.
///
/// This is a thin wrapper around `consus_compression::Codec` that
/// normalizes the compression level type.
#[cfg(feature = "alloc")]
pub trait CodecTrait: Send + Sync {
    /// Human-readable name of this codec.
    fn name(&self) -> &str;

    /// HDF5 filter ID, if applicable.
    fn hdf5_filter_id(&self) -> Option<u16>;

    /// Compress input data.
    fn compress(&self, input: &[u8], level: CompressionLevel) -> Result<Vec<u8>>;

    /// Decompress input data.
    fn decompress(&self, input: &[u8], expected_size: usize) -> Result<Vec<u8>>;

    /// Decompress input data to at most `limit` bytes.
    ///
    /// The codecs of `consus-compression` stop at the limit. The provided method
    /// checks the length of what [`decompress`](Self::decompress) returns.
    ///
    /// # Errors
    ///
    /// Those of [`decompress`](Self::decompress), and
    /// [`consus_core::Error::ResourceLimit`] when there is more than that.
    fn decompress_within(&self, input: &[u8], limit: usize) -> Result<Vec<u8>> {
        let output = self.decompress(input, limit)?;
        if output.len() > limit {
            return Err(over_the_limit(output.len(), limit));
        }
        Ok(output)
    }
}

// ---------------------------------------------------------------------------
// Default registry (lazy static)
// ---------------------------------------------------------------------------

/// Returns the default compression registry.
///
/// The registry is initialized lazily on first access with all codecs
/// enabled by cargo features (deflate, gzip, zstd, lz4, blosc, szip).
#[cfg(feature = "std")]
pub fn default_registry() -> &'static impl CompressionRegistryTrait {
    static REGISTRY: std::sync::OnceLock<consus_compression::DefaultCodecRegistry> =
        std::sync::OnceLock::new();
    REGISTRY.get_or_init(consus_compression::DefaultCodecRegistry::new)
}

/// Look up a codec by name from the default registry.
/// This is a convenience wrapper for cases where a full registry
/// reference is not available.
#[cfg(feature = "std")]
pub fn get_codec_by_name(name: &str) -> Result<Box<dyn CodecTrait + 'static>> {
    default_registry().get_by_name(name)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(feature = "std")]
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_codec_pipeline_roundtrip() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("gzip"),
            configuration: vec![(String::from("level"), String::from("1"))],
        });

        let input = b"The quick brown fox jumps over the lazy dog";
        let compressed = pipeline
            .compress(input, registry)
            .expect("compress must succeed");
        let decompressed = pipeline
            .decompress(&compressed, registry)
            .expect("decompress must succeed");
        assert_eq!(&decompressed, input);
    }

    #[test]
    fn gzip_level_extraction() {
        let codec = Codec {
            name: String::from("gzip"),
            configuration: vec![(String::from("level"), String::from("9"))],
        };
        assert_eq!(codec.gzip_level(), Some(9));
    }

    #[test]
    fn zstd_level_extraction() {
        let codec = Codec {
            name: String::from("zstd"),
            configuration: vec![(String::from("level"), String::from("-3"))],
        };
        assert_eq!(codec.zstd_level(), Some(-3));
    }

    #[test]
    fn compression_level_default() {
        let level = CompressionLevel::default();
        assert_eq!(level.0, 6);
    }

    #[test]
    fn pipeline_len() {
        assert!(CodecPipeline::empty().is_empty());
        assert_eq!(CodecPipeline::empty().len(), 0);

        let pipeline = CodecPipeline::single(Codec {
            name: String::from("bytes"),
            configuration: vec![],
        });
        assert_eq!(pipeline.len(), 1);
        assert!(!pipeline.is_empty());
    }

    #[test]
    fn bytes_codec_is_identity() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from("native"))],
        });

        let input = b"raw bytes";
        let result = pipeline.compress(input, registry).unwrap();
        assert_eq!(&result, input);

        let decompressed = pipeline.decompress(&result, registry).unwrap();
        assert_eq!(&decompressed, input);
    }

    #[test]
    fn codec_is_identity_for_bytes_native() {
        let codec = Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from("native"))],
        };
        assert!(codec.is_identity());
    }

    #[test]
    fn zstd_roundtrip() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("zstd"),
            configuration: vec![(String::from("level"), String::from("1"))],
        });

        let input = b"Zstandard is a real-time compression algorithm";
        let compressed = pipeline
            .compress(input, registry)
            .expect("compress must succeed");
        let decompressed = pipeline
            .decompress(&compressed, registry)
            .expect("decompress must succeed");
        assert_eq!(&decompressed, input);
    }

    // ── Endianness (ATLAS-CONSUS-ZARR-BYTES-ENDIAN-206) ──────────────────────

    /// Native-endian `bytes` codec must not alter the data.
    #[test]
    fn bytes_codec_native_endian_is_identity() {
        let registry = default_registry();
        let codec = Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from("little"))],
        };
        let pipeline = CodecPipeline::single(codec).with_element_size(4);
        let input: Vec<u8> = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        #[cfg(target_endian = "little")]
        {
            let out = pipeline.compress(&input, registry).expect("compress");
            assert_eq!(out, input, "native endian: data must be unchanged");
            let back = pipeline.decompress(&input, registry).expect("decompress");
            assert_eq!(back, input, "native endian: data must be unchanged");
        }
    }

    /// Non-native-endian `bytes` codec must byte-swap each element.
    #[test]
    fn bytes_codec_non_native_endian_swaps_elements() {
        let registry = default_registry();
        #[cfg(target_endian = "little")]
        let endian = "big";
        #[cfg(target_endian = "big")]
        let endian = "little";
        let codec = Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from(endian))],
        };
        let pipeline = CodecPipeline::single(codec).with_element_size(4);
        let input: Vec<u8> = vec![0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let swapped: Vec<u8> = vec![0x04, 0x03, 0x02, 0x01, 0x08, 0x07, 0x06, 0x05];
        let compressed = pipeline.compress(&input, registry).expect("compress");
        assert_eq!(
            compressed, swapped,
            "non-native endian: 4-byte elements must be swapped"
        );
        let back = pipeline
            .decompress(&compressed, registry)
            .expect("decompress");
        assert_eq!(back, input, "round-trip must recover original");
    }

    /// Single-byte types must not be swapped regardless of endian config.
    #[test]
    fn bytes_codec_element_size_1_is_identity() {
        let registry = default_registry();
        let codec = Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from("big"))],
        };
        let pipeline = CodecPipeline::single(codec).with_element_size(1);
        let input: Vec<u8> = vec![0x01, 0x02, 0x03, 0x04];
        assert_eq!(
            pipeline.compress(&input, registry).expect("compress"),
            input
        );
    }

    /// Big-endian fixture: 1.0f32 must decode correctly on a little-endian host.
    #[test]
    fn bytes_codec_big_endian_f32_oracle() {
        let registry = default_registry();
        #[cfg(target_endian = "little")]
        {
            let codec = Codec {
                name: String::from("bytes"),
                configuration: vec![(String::from("endian"), String::from("big"))],
            };
            let pipeline = CodecPipeline::single(codec).with_element_size(4);
            // 1.0f32 in big-endian: 3F 80 00 00
            let on_disk: Vec<u8> = vec![0x3F, 0x80, 0x00, 0x00];
            let decoded = pipeline.decompress(&on_disk, registry).expect("decompress");
            // After swap: 00 00 80 3F = 1.0f32 on little-endian host
            assert_eq!(decoded, vec![0x00, 0x00, 0x80, 0x3F]);
            let val = f32::from_le_bytes([decoded[0], decoded[1], decoded[2], decoded[3]]);
            assert_eq!(val, 1.0f32);
        }
    }

    // -- CRC32C checksum codec (ATLAS-CONSUS-ZARR-CRC32-207) -----------------

    /// Round-trip: the checksum is appended on write and stripped on read.
    ///
    /// Replaces two tests that asserted the codec was rejected. It is now
    /// implemented, so asserting a refusal would pin the wrong contract.
    #[test]
    fn crc32_codec_round_trips() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("crc32"),
            configuration: vec![],
        });

        let input = b"chunk payload";
        let stored = pipeline.compress(input, registry).unwrap();
        assert_eq!(
            stored.len(),
            input.len() + 4,
            "the checksum must be appended, not folded in"
        );
        assert_eq!(&stored[..input.len()], input, "payload must be unchanged");
        assert_eq!(&pipeline.decompress(&stored, registry).unwrap(), input);
    }

    /// The appended bytes are CRC-32C, not CRC-32/IEEE.
    ///
    /// This is the assertion that distinguishes a conformant writer from one
    /// whose output no other Zarr implementation accepts. Both algorithms
    /// produce four bytes, so a length check cannot tell them apart.
    #[test]
    fn crc32_codec_appends_castagnoli_not_ieee() {
        let registry = default_registry();
        let input = b"123456789";
        let stored = CodecPipeline::single(Codec {
            name: String::from("crc32"),
            configuration: vec![],
        })
        .compress(input, registry)
        .unwrap();

        let appended = u32::from_le_bytes([
            stored[input.len()],
            stored[input.len() + 1],
            stored[input.len() + 2],
            stored[input.len() + 3],
        ]);
        assert_eq!(appended, 0xE306_9283, "RFC 3720 CRC-32C check value");
        assert_ne!(appended, 0xCBF4_3926, "must not be the IEEE check value");
    }

    /// A corrupted payload is an error, not a value.
    #[test]
    fn crc32_codec_rejects_a_corrupted_payload() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("crc32"),
            configuration: vec![],
        });

        let mut stored = pipeline.compress(b"chunk payload", registry).unwrap();
        stored[0] ^= 0x01;
        assert!(matches!(
            pipeline.decompress(&stored, registry),
            Err(consus_core::Error::Corrupted { .. })
        ));
    }

    /// A chunk too short to carry a checksum is an error, not a panic.
    ///
    /// The slicing here is input-driven, so the failure mode without the
    /// length guard is an out-of-bounds panic on hostile input.
    #[test]
    fn crc32_codec_rejects_a_truncated_chunk() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("crc32"),
            configuration: vec![],
        });
        for len in 0..4usize {
            assert!(matches!(
                pipeline.decompress(&vec![0u8; len], registry),
                Err(consus_core::Error::Corrupted { .. })
            ));
        }
    }

    // -- bytes codec hardening -----------------------------------------------

    /// An unrecognised endian value is an error, not a silent no-swap.
    #[test]
    fn bytes_codec_rejects_unknown_endianness() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from("middle"))],
        })
        .with_element_size(4);
        assert!(pipeline.decompress(&[1, 2, 3, 4], registry).is_err());
    }

    /// Zarr v3 requires an endian key for elements of more than one byte, and lets it
    /// be absent for those without a byte order.
    #[test]
    fn bytes_codec_requires_an_endian_key_for_a_byte_order() {
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("bytes"),
            configuration: vec![],
        });
        let data = [1, 2, 3, 4];
        for size in [2, 4, 8] {
            let pipeline = pipeline.clone().with_element_size(size);
            assert!(pipeline.decompress(&data, registry).is_err());
            assert!(pipeline.compress(&data, registry).is_err());
        }
        let pipeline = pipeline.with_element_size(1);
        assert_eq!(pipeline.decompress(&data, registry).unwrap(), data);
        assert_eq!(pipeline.compress(&data, registry).unwrap(), data);
    }

    /// `crc32c` is the name in Zarr v3, and `crc32` that of earlier versions, for the
    /// same checksum. The values are those of the check of CRC-32C in RFC 3720.
    #[test]
    fn crc32c_codec_has_two_names() {
        let registry = default_registry();
        for name in ["crc32c", "crc32"] {
            let checksum = Codec {
                name: String::from(name),
                configuration: vec![],
            };
            let once = CodecPipeline::single(checksum.clone());
            let stored = once.compress(b"123456789", registry).unwrap();
            assert_eq!(stored, b"123456789\x83\x92\x06\xe3", "{name}");
            assert_eq!(once.decompress(&stored, registry).unwrap(), b"123456789");

            // The second checksum has that of the first in it, on a buffer of its own.
            let twice = CodecPipeline::new(vec![checksum.clone(), checksum]);
            let stored = twice.compress(b"123456789", registry).unwrap();
            assert_eq!(stored.len(), 9 + 4 + 4);
            assert_eq!(twice.decompress(&stored, registry).unwrap(), b"123456789");
        }
    }

    /// A length that is not a whole number of elements is an error.
    ///
    /// Previously the trailing partial element was left unreversed, so the
    /// call returned success with a buffer whose last element had the
    /// opposite endianness from the rest.
    #[test]
    fn bytes_codec_rejects_a_partial_trailing_element() {
        let foreign = if cfg!(target_endian = "big") {
            "little"
        } else {
            "big"
        };
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from(foreign))],
        })
        .with_element_size(4);
        assert!(matches!(
            pipeline.decompress(&[1, 2, 3, 4, 5, 6], registry),
            Err(consus_core::Error::Corrupted { .. })
        ));
    }

    /// A foreign byte order really is swapped, per element.
    #[test]
    fn bytes_codec_swaps_foreign_endianness() {
        let foreign = if cfg!(target_endian = "big") {
            "little"
        } else {
            "big"
        };
        let registry = default_registry();
        let pipeline = CodecPipeline::single(Codec {
            name: String::from("bytes"),
            configuration: vec![(String::from("endian"), String::from(foreign))],
        })
        .with_element_size(4);
        let swapped = pipeline
            .decompress(&[1, 2, 3, 4, 5, 6, 7, 8], registry)
            .unwrap();
        assert_eq!(swapped, vec![4, 3, 2, 1, 8, 7, 6, 5]);
        // Its own inverse.
        assert_eq!(
            pipeline.compress(&swapped, registry).unwrap(),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
    }
}
