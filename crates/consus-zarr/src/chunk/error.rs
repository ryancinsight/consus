use core::fmt;

#[cfg(feature = "alloc")]
use alloc::string::{String, ToString};

/// Errors that can occur during chunk operations.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChunkError {
    /// The requested chunk is out of bounds of the array.
    ChunkOutOfBounds,
    /// The chunk has not been initialized (no data written yet).
    Uninitialized,
    /// Decompression of chunk data failed.
    DecompressFailed,
    /// Compression of chunk data failed.
    CompressFailed,
    /// A codec in the array metadata declares a configuration it cannot
    /// honor, such as a `gzip` or `zlib` level that is neither in `0..=9`
    /// nor `-1`, or that is declared twice with different values.
    ///
    /// `-1` is zlib's `Z_DEFAULT_COMPRESSION` and is accepted as level 6 for
    /// `gzip` and `zlib` in Zarr v2 and v3 metadata alike. For v3 `gzip` that
    /// is a deliberate leniency: zarr-python 3.2.1 rejects `-1` there.
    ///
    /// Carries the codec's own description of the rejected value.
    InvalidCodecConfiguration(String),
    /// Unexpected length when reading or writing data.
    UnexpectedLength,
    /// Store operation failed.
    StoreError(String),
    /// The declared chunk shape holds more elements, or bytes, than `usize` counts.
    ChunkSizeOverflow,
    /// The allocator refused the buffer for one chunk.
    AllocationFailed,
    /// The data type cannot have the fill value of the array, or this crate does not
    /// know how it is stored. Only what needs the fill value has this error.
    UnsupportedFillValue(String),
    /// A codec, or a setting of one, that this crate does not have. The chunk can be right.
    UnsupportedCodec(String),
}

impl fmt::Display for ChunkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChunkError::ChunkOutOfBounds => write!(f, "chunk is out of bounds"),
            ChunkError::Uninitialized => write!(f, "chunk is uninitialized"),
            ChunkError::DecompressFailed => write!(f, "failed to decompress chunk"),
            ChunkError::CompressFailed => write!(f, "failed to compress chunk"),
            ChunkError::InvalidCodecConfiguration(msg) => {
                write!(f, "invalid codec configuration: {}", msg)
            }
            ChunkError::UnexpectedLength => write!(f, "unexpected data length"),
            ChunkError::StoreError(msg) => write!(f, "store error: {}", msg),
            ChunkError::ChunkSizeOverflow => write!(f, "chunk size overflows the address space"),
            ChunkError::AllocationFailed => write!(f, "chunk buffer allocation failed"),
            ChunkError::UnsupportedFillValue(msg) | ChunkError::UnsupportedCodec(msg) => {
                write!(f, "{msg}")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ChunkError {}

#[cfg(all(feature = "std", feature = "alloc"))]
impl ChunkError {
    /// Classify a codec-pipeline compression failure.
    ///
    /// [`consus_core::Error::InvalidFormat`] is the pipeline's report that the
    /// declared codec configuration is unusable, so the message is kept;
    /// every other failure is an encoder failure.
    pub(crate) fn from_compression(error: consus_core::Error) -> Self {
        match error {
            consus_core::Error::InvalidFormat { message } => {
                Self::InvalidCodecConfiguration(message)
            }
            consus_core::Error::UnsupportedFeature { feature } => Self::UnsupportedCodec(feature),
            _ => Self::CompressFailed,
        }
    }

    /// Classify a failure to decode a chunk whose size is known.
    ///
    /// [`consus_core::Error::ResourceLimit`] is a chunk longer than that, or one
    /// that is not and that the allocator refused.
    pub(crate) fn from_decompression(error: consus_core::Error) -> Self {
        match error {
            consus_core::Error::ResourceLimit {
                requested, limit, ..
            } if requested > limit => Self::UnexpectedLength,
            consus_core::Error::ResourceLimit { .. } => Self::AllocationFailed,
            consus_core::Error::UnsupportedFeature { feature } => Self::UnsupportedCodec(feature),
            _ => Self::DecompressFailed,
        }
    }
}

#[cfg(feature = "alloc")]
impl From<ChunkError> for consus_core::Error {
    fn from(err: ChunkError) -> Self {
        match err {
            ChunkError::UnsupportedFillValue(feature) | ChunkError::UnsupportedCodec(feature) => {
                consus_core::Error::UnsupportedFeature { feature }
            }
            err => consus_core::Error::InvalidFormat {
                message: err.to_string(),
            },
        }
    }
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::ChunkError;
    use consus_core::Error;

    /// A chunk that is too long, one that is not and has no memory, and one that a
    /// codec cannot decode.
    #[test]
    fn failures_to_decode_have_their_own_errors() {
        let limited = |requested, limit| Error::ResourceLimit {
            what: "chunk",
            requested,
            limit,
        };
        assert!(matches!(
            ChunkError::from_decompression(limited(11, 10)),
            ChunkError::UnexpectedLength
        ));
        for requested in [10, 9] {
            assert!(matches!(
                ChunkError::from_decompression(limited(requested, 10)),
                ChunkError::AllocationFailed
            ));
        }
        assert!(matches!(
            ChunkError::from_decompression(Error::CompressionError {
                message: "checksum".into()
            }),
            ChunkError::DecompressFailed
        ));
    }
}
