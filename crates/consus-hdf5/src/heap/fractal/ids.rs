//! Fractal heap ID model and byte-order-aware decode.

use super::{FractalHeapHeader, read_uint_le};
use alloc::{format, vec::Vec};
use consus_core::{Error, Result};

// ---------------------------------------------------------------------------
// Heap ID
// ---------------------------------------------------------------------------

/// Decoded fractal heap object ID.
///
/// The encoding scheme is selected by bits 4-5 of the first byte of the raw
/// heap ID (see module-level documentation).
#[derive(Debug, Clone)]
pub enum FractalHeapId {
    /// Managed object: located at `offset` within the managed address space
    /// of the fractal heap, with the given `length` in bytes.
    Managed {
        /// Byte offset within the heap's managed space.
        offset: u64,
        /// Object length in bytes.
        length: u64,
    },

    /// Tiny object: the object data is stored inline in the heap ID bytes
    /// themselves (one byte less than the heap-ID length at most).
    Tiny {
        /// Inline object data.
        data: Vec<u8>,
    },

    /// Huge object: stored outside the managed space.
    Huge {
        /// The first 8 bytes of the ID after the first one, as a little-endian
        /// integer: the key of the object in the v2 B-tree of the heap. When an
        /// ID has room for the address and length of the object, it has those
        /// instead, and they start here.
        btree_key: u64,
    },
}

/// The same as [`FractalHeapId`], with the bytes still in the ID.
#[derive(Debug, Clone, Copy)]
pub(super) enum ObjectId<'a> {
    Managed {
        offset: u64,
        length: u64,
    },
    Tiny(&'a [u8]),
    /// What follows the first byte.
    Huge(&'a [u8]),
}

impl<'a> ObjectId<'a> {
    pub(super) fn decode(id: &'a [u8], header: &FractalHeapHeader) -> Result<Self> {
        /// Longest ID, after the first byte, whose tiny objects have a length
        /// of 4 bits. `H5HF_TINY_LEN_SHORT` is 16, and an ID with one byte more
        /// does not use that byte.
        const SHORT_TINY: usize = 17;

        let invalid = |message: &str| Error::InvalidFormat {
            message: message.into(),
        };
        let Some((&first, body)) = id.split_first() else {
            return Err(invalid("empty fractal heap ID"));
        };
        let version = first >> 6;
        if version != 0 {
            return Err(Error::InvalidFormat {
                message: format!("fractal heap ID of version {version}"),
            });
        }
        match first >> 4 & 0x03 {
            0 => {
                let (offset, rest) = body
                    .split_at_checked(usize::from(header.max_heap_size_bits).div_ceil(8))
                    .ok_or_else(|| invalid("managed heap ID too short"))?;
                let length = rest
                    .get(..header.managed_length_bytes())
                    .ok_or_else(|| invalid("managed heap ID too short"))?;
                Ok(Self::Managed {
                    offset: read_uint_le(offset, offset.len()),
                    length: read_uint_le(length, length.len()),
                })
            }
            1 if body.is_empty() => Err(invalid("huge heap ID has no key bytes")),
            1 => Ok(Self::Huge(body)),
            2 => {
                // The stored length is one less than the length.
                let short = usize::from(first & 0x0F);
                let (length, data) = match body.split_first() {
                    Some((&low, data)) if body.len() > SHORT_TINY => {
                        (short << 8 | usize::from(low), data)
                    }
                    _ => (short, body),
                };
                data.get(..=length)
                    .map(Self::Tiny)
                    .ok_or_else(|| invalid("tiny heap object longer than its ID"))
            }
            kind => Err(Error::InvalidFormat {
                message: format!("unknown fractal heap ID type: {kind}"),
            }),
        }
    }
}

/// Decode a raw heap ID according to the fractal heap header parameters.
///
/// # Encoding
///
/// ```text
/// byte 0:  bits 6-7 = version (must be 0)
///          bits 4-5 = type    (0 = managed, 1 = huge, 2 = tiny)
///          bits 0-3 = length of a tiny object
/// ```
///
/// **Managed (type 0)**
///
/// | Offset              | Size                                             | Field  |
/// |---------------------|--------------------------------------------------|--------|
/// | 1                   | ⌈max_heap_size_bits / 8⌉                         | Offset |
/// | 1 + offset_bytes    | enough for the largest managed object            | Length |
///
/// **Huge (type 1)**
///
/// The remaining bytes are the v2 B-tree key as a little-endian integer, or the
/// address and length of the object if an ID has room for both.
///
/// **Tiny (type 2)**
///
/// Bits 0-3 are the length of the object minus one, and its data follow. In an
/// ID of more than 18 bytes, byte 1 has the low 8 bits of that number and bits
/// 0-3 of byte 0 the high ones.
///
/// # Errors
///
/// - [`Error::InvalidFormat`] on empty input, unknown version or type, or
///   truncated ID.
pub fn decode_heap_id(id_bytes: &[u8], header: &FractalHeapHeader) -> Result<FractalHeapId> {
    Ok(match ObjectId::decode(id_bytes, header)? {
        ObjectId::Managed { offset, length } => FractalHeapId::Managed { offset, length },
        ObjectId::Tiny(data) => FractalHeapId::Tiny {
            data: data.to_vec(),
        },
        ObjectId::Huge(key) => FractalHeapId::Huge {
            btree_key: read_uint_le(key, key.len().min(8)),
        },
    })
}
