//! The datatype of the elements that a read returns.

use alloc::string::{String, ToString};
use consus_core::{ByteOrder, Datatype, StringEncoding};
use core::num::NonZeroUsize;

use crate::metadata::{ArrayMetadata, DtypeKind, ZarrVersion, dtype_kind, dtype_to_element_size};

impl ArrayMetadata {
    /// The datatype of the elements, as [`read_array`](crate::read_array) returns them and
    /// [`write_array`](crate::write_array) takes them.
    ///
    /// The elements of a v2 array are in the byte order of its dtype. Those of a v3 array
    /// are in that of this processor, whatever order the chunks have.
    ///
    /// Dates, time spans, `U` text and `bfloat16` are [`Datatype::Opaque`] with the dtype
    /// as the tag. `None` for a data type whose size is not known.
    #[must_use]
    pub fn datatype(&self) -> Option<Datatype> {
        let dtype = self.dtype.trim();
        let size = NonZeroUsize::new(dtype_to_element_size(dtype)?)?;
        let kind = dtype_kind(dtype)?;
        let byte_order = match (self.version, dtype.as_bytes().first()) {
            (ZarrVersion::V2, Some(b'>')) => ByteOrder::BigEndian,
            (ZarrVersion::V2, Some(b'<')) => ByteOrder::LittleEndian,
            _ if cfg!(target_endian = "big") => ByteOrder::BigEndian,
            _ => ByteOrder::LittleEndian,
        };
        let bits = size.checked_mul(const { NonZeroUsize::new(8).unwrap() })?;
        let opaque = |tag: Option<String>| Datatype::Opaque {
            size: size.get(),
            tag,
        };
        Some(match kind {
            DtypeKind::Boolean => Datatype::Boolean,
            DtypeKind::Signed | DtypeKind::Unsigned => Datatype::Integer {
                bits,
                byte_order,
                signed: kind == DtypeKind::Signed,
            },
            DtypeKind::Float => Datatype::Float { bits, byte_order },
            DtypeKind::Complex => Datatype::Complex {
                component_bits: NonZeroUsize::new(size.get().checked_mul(4)?)?,
                byte_order,
            },
            DtypeKind::Bytes if dtype.contains('S') => Datatype::FixedString {
                length: size.get(),
                encoding: StringEncoding::Ascii,
            },
            DtypeKind::Bytes => opaque(None),
            DtypeKind::BrainFloat | DtypeKind::Time | DtypeKind::Text => {
                opaque(Some(dtype.to_string()))
            }
        })
    }
}
