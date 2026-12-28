//! The index of a shard: where it is, how it is encoded, and what it says.

use alloc::{format, string::String, vec::Vec};
use core::ops::Range;

use consus_core::{Error, Result};

use super::ShardError;
use crate::codec::{CRC32C_LEN, crc32c, is_crc32c, strip_crc32c};
use crate::metadata::Codec;

/// The size of an entry of the shard index: the offset and the length of a chunk.
const ENTRY: usize = 16;

/// The offset and the length of a chunk that is not in the shard.
const MISSING: u64 = u64::MAX;

/// How the index of the shards of an array is stored.
///
/// The codecs of an index have an output of a fixed size, since a reader has to know
/// where the index starts. Those are `bytes`, once and first, and `crc32c`. So the
/// index is encoded and decoded in the shard itself, without a buffer of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShardIndex {
    /// The number of inner chunks in a shard.
    chunks: usize,
    at_start: bool,
    big_endian: bool,
    /// The number of checksums after the entries.
    checksums: usize,
    /// The size of the encoded index.
    size: usize,
}

impl ShardIndex {
    /// Little-endian entries at the end of the shard, without a checksum.
    ///
    /// `None` if the index is larger than a buffer can be.
    pub(crate) fn raw(chunks: usize) -> Option<Self> {
        Self {
            chunks,
            at_start: false,
            big_endian: false,
            checksums: 0,
            size: 0,
        }
        .sized()
    }

    fn sized(mut self) -> Option<Self> {
        self.size = self
            .checksums
            .checked_mul(CRC32C_LEN)?
            .checked_add(self.chunks.checked_mul(ENTRY)?)
            .filter(|&size| isize::try_from(size).is_ok())?;
        Some(self)
    }

    /// The index that the `sharding_indexed` codec of the chain `codecs` declares,
    /// for shards of `chunks` inner chunks. `Ok(None)` if it is larger than a buffer
    /// can be.
    ///
    /// Without `index_codecs`, which the specification requires, the index is
    /// [`raw`](Self::raw).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidFormat`] for a codec beside `sharding_indexed`, for index codecs
    /// that this type does not have, and for an unknown `index_location`.
    pub(crate) fn declared(codecs: &[Codec], chunks: usize) -> Result<Option<Self>> {
        let [sharding] = codecs else {
            return Err(invalid(format!(
                "zarr `sharding_indexed` codec: {} codecs beside it are not supported",
                codecs.len().saturating_sub(1)
            )));
        };
        let at_start = match sharding.config_value("index_location") {
            None | Some("end") => false,
            Some("start") => true,
            Some(other) => {
                return Err(invalid(format!(
                    "zarr `sharding_indexed` codec: index_location {other:?} is not \"start\" or \"end\""
                )));
            }
        };
        let index_codecs = match sharding.config_value("index_codecs") {
            None => Vec::new(),
            Some(text) => sharding.codec_array("index_codecs").ok_or_else(|| {
                invalid(format!(
                    "zarr `sharding_indexed` codec: index_codecs {text} is not a list of codecs"
                ))
            })?,
        };
        let (big_endian, checksums) = match index_codecs.split_first() {
            None => (false, &[][..]),
            Some((bytes, checksums)) if bytes.name == "bytes" => (is_big_endian(bytes)?, checksums),
            Some((other, _)) => return Err(unsupported(other)),
        };
        if let Some(other) = checksums.iter().find(|codec| !is_crc32c(&codec.name)) {
            return Err(unsupported(other));
        }
        let index = Self {
            chunks,
            at_start,
            big_endian,
            checksums: checksums.len(),
            size: 0,
        };
        Ok(index.sized())
    }

    /// Reads the index of `shard`, and verifies its checksums.
    ///
    /// # Errors
    ///
    /// [`ShardError::ShardTooSmall`], and [`Error::Corrupted`] for a wrong checksum.
    pub(crate) fn open<'s>(&self, shard: &'s [u8]) -> Result<OpenShard<'s>> {
        let Some(data_size) = shard.len().checked_sub(self.size) else {
            return Err(ShardError::ShardTooSmall {
                shard_size: shard.len() as u64,
                index_size: self.size as u64,
            }
            .into());
        };
        let (mut entries, data) = if self.at_start {
            (&shard[..self.size], self.size..shard.len())
        } else {
            (&shard[data_size..], 0..data_size)
        };
        for _ in 0..self.checksums {
            entries = strip_crc32c(entries)?;
        }
        Ok(OpenShard {
            shard,
            entries,
            data,
            big_endian: self.big_endian,
        })
    }

    /// A shard of `inner_chunks`, each with its number, which is below that of the chunks
    /// in a shard. `None` if there is no memory for it.
    pub(crate) fn write<'c>(
        &self,
        inner_chunks: impl Iterator<Item = (usize, &'c [u8])> + Clone,
    ) -> Option<Vec<u8>> {
        let stored = || inner_chunks.clone();
        let data_size = stored().map(|(_, chunk)| chunk.len()).sum::<usize>();
        let mut shard = Vec::new();
        shard
            .try_reserve_exact(self.size.checked_add(data_size)?)
            .ok()?;
        if self.at_start {
            self.append_index(&mut shard, stored(), self.size);
        }
        for (_, chunk) in stored() {
            shard.extend_from_slice(chunk);
        }
        if !self.at_start {
            self.append_index(&mut shard, stored(), 0);
        }
        Some(shard)
    }

    /// Appends the index of `chunks`, whose first one is at `offset` of the shard.
    fn append_index<'c>(
        &self,
        shard: &mut Vec<u8>,
        chunks: impl Iterator<Item = (usize, &'c [u8])>,
        mut offset: usize,
    ) {
        let start = shard.len();
        // An entry of ones is a chunk that is not in the shard.
        shard.resize(start + self.chunks * ENTRY, 0xFF);
        for (number, chunk) in chunks {
            let entry = &mut shard[start + number * ENTRY..][..ENTRY];
            let (position, length) = entry.split_at_mut(ENTRY / 2);
            position.copy_from_slice(&self.word(offset));
            length.copy_from_slice(&self.word(chunk.len()));
            offset += chunk.len();
        }
        for _ in 0..self.checksums {
            let checksum = crc32c(&shard[start..]);
            shard.extend_from_slice(&checksum);
        }
    }

    fn word(&self, value: usize) -> [u8; 8] {
        if self.big_endian {
            (value as u64).to_be_bytes()
        } else {
            (value as u64).to_le_bytes()
        }
    }
}

/// A shard whose index has been verified.
#[derive(Debug)]
pub(crate) struct OpenShard<'s> {
    shard: &'s [u8],
    entries: &'s [u8],
    /// Where the inner chunks are, which is where the index is not.
    data: Range<usize>,
    big_endian: bool,
}

impl<'s> OpenShard<'s> {
    /// The size of what is not the index.
    pub(crate) fn data_size(&self) -> usize {
        self.data.len()
    }

    /// The stored bytes of every inner chunk in the shard, with their numbers.
    ///
    /// # Errors
    ///
    /// Those of [`Self::chunk`].
    pub(crate) fn chunks(&self) -> impl Iterator<Item = Result<(usize, &'s [u8])>> + '_ {
        (0..self.entries.len() / ENTRY).filter_map(|number| match self.chunk(number) {
            Ok(chunk) => chunk.map(|chunk| Ok((number, chunk))),
            Err(error) => Some(Err(error)),
        })
    }

    /// The stored bytes of inner chunk `number`, or `None` if it is not in the shard.
    ///
    /// # Errors
    ///
    /// [`ShardError::ChunkOutOfBounds`] for a number that the index does not have, and
    /// [`ShardError::InvalidChunkEntry`] for a chunk that is not among the data.
    pub(crate) fn chunk(&self, number: usize) -> Result<Option<&'s [u8]>> {
        let entry = number
            .checked_mul(ENTRY)
            .and_then(|start| self.entries.get(start..)?.first_chunk::<ENTRY>());
        let Some(entry) = entry else {
            return Err(ShardError::ChunkOutOfBounds {
                coords: [number].to_vec(),
                grid: [self.entries.len() / ENTRY].to_vec(),
            }
            .into());
        };
        let entry = if self.big_endian {
            u128::from_be_bytes(*entry)
        } else {
            u128::from_le_bytes(*entry).rotate_left(64)
        };
        let (offset, length) = ((entry >> 64) as u64, entry as u64);
        if (offset, length) == (MISSING, MISSING) {
            return Ok(None);
        }
        let chunk = usize::try_from(offset)
            .ok()
            .zip(usize::try_from(length).ok())
            .and_then(|(start, length)| Some(start..start.checked_add(length)?))
            .filter(|chunk| chunk.start >= self.data.start && chunk.end <= self.data.end)
            .ok_or_else(|| ShardError::InvalidChunkEntry {
                coords: [number].to_vec(),
                offset,
                length,
                shard_size: self.shard.len() as u64,
            })?;
        Ok(Some(&self.shard[chunk]))
    }
}

/// Whether the `bytes` codec of an index stores the high byte first.
fn is_big_endian(bytes: &Codec) -> Result<bool> {
    match bytes.bytes_endian() {
        Some("little") => Ok(false),
        Some("big") => Ok(true),
        Some("native") => Ok(cfg!(target_endian = "big")),
        other => Err(invalid(format!(
            "zarr `sharding_indexed` codec: the `bytes` codec of the index has endian {other:?}, \
             not \"little\" or \"big\""
        ))),
    }
}

fn unsupported(codec: &Codec) -> Error {
    invalid(format!(
        "zarr `sharding_indexed` codec: index codec {:?} is not supported; an index has `bytes`, \
         and then any `crc32c`",
        codec.name
    ))
}

fn invalid(message: String) -> Error {
    Error::InvalidFormat { message }
}
