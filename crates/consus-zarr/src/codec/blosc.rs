//! The settings of the Blosc codec in Zarr metadata.

use alloc::{format, vec::Vec};

use consus_compression::codec::blosc::{BloscCodec, BloscCompressor, BloscConfig, BloscShuffle};
use consus_compression::{Codec as _, CompressionLevel};
use consus_core::{Error, Result};

use crate::metadata::Codec;

/// Compress `data` as `codec` says.
///
/// Zarr v3 names the shuffle, and has the size of an element as `typesize`. numcodecs
/// has a number for the shuffle, of which -1 selects one by the size of an element. An
/// absent setting is the default of numcodecs, and an absent `typesize` is
/// `element_size`. The header of the result has all that is needed to read it.
///
/// # Errors
///
/// [`Error::UnsupportedFeature`] for the inner compressors `blosclz` and `snappy`,
/// which can only be read or not at all, and [`Error::InvalidFormat`] for a setting that
/// is none.
pub(super) fn compress(codec: &Codec, element_size: usize, data: &[u8]) -> Result<Vec<u8>> {
    let compressor = match codec.config_value("cname").unwrap_or("lz4") {
        // Both have the same format, which has one level here.
        "lz4" | "lz4hc" => BloscCompressor::Lz4,
        "zlib" => BloscCompressor::Zlib,
        "zstd" => BloscCompressor::Zstd,
        name @ ("blosclz" | "snappy") => {
            return Err(Error::UnsupportedFeature {
                feature: format!("writing with the Blosc compressor \"{name}\""),
            });
        }
        _ => return Err(invalid(codec, "cname")),
    };
    let level: i32 = number(codec, "clevel", 5)?;
    if !(0..=9).contains(&level) {
        return Err(invalid(codec, "clevel"));
    }
    let typesize = number(codec, "typesize", element_size)?;
    // Blosc has one byte for it, and takes larger elements as bytes.
    let typesize = u8::try_from(typesize).unwrap_or(1).max(1);
    let shuffle = match codec.config_value("shuffle").unwrap_or("1") {
        "0" | "noshuffle" => BloscShuffle::None,
        "1" | "shuffle" => BloscShuffle::Byte,
        "2" | "bitshuffle" => BloscShuffle::Bit,
        "-1" if typesize == 1 => BloscShuffle::Bit,
        "-1" => BloscShuffle::Byte,
        _ => return Err(invalid(codec, "shuffle")),
    };
    BloscCodec::new(BloscConfig {
        typesize,
        do_shuffle: false,
    })
    .with_shuffle(shuffle)
    .with_compressor(compressor)
    .with_block_size(number(codec, "blocksize", 0)?)
    .compress(data, CompressionLevel(level))
}

fn number<T: core::str::FromStr>(codec: &Codec, name: &str, default: T) -> Result<T> {
    codec.config_value(name).map_or(Ok(default), |value| {
        value.parse().map_err(|_| invalid(codec, name))
    })
}

fn invalid(codec: &Codec, name: &str) -> Error {
    let value = codec.config_value(name).unwrap_or_default();
    Error::InvalidFormat {
        message: format!("zarr `blosc` codec: {name} is {value:?}"),
    }
}
