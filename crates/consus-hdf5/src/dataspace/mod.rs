//! HDF5 dataspace encoding and decoding.
//!
//! ## Specification
//!
//! A dataspace describes the shape of a dataset or attribute.
//! It is encoded as a header message (type 0x0001) with version,
//! rank, flags, and dimension sizes.
//!
//! ### Layout
//!
//! | Field | Size | Description |
//! |-------|------|-------------|
//! | Version | 1 | 1 or 2 |
//! | Dimensionality (rank) | 1 | 0-32 |
//! | Flags | 1 | bit 0: max dims present, bit 1: permutation present |
//! | (v1 only) Reserved | 5 | |
//! | (v2 only) Type | 1 | 0: scalar, 1: simple, 2: null |
//! | Dimension sizes | L x rank | Current dimension sizes |
//! | Max dimension sizes | L x rank | (if flag bit 0 set; all bits set = unlimited) |
//!
//! `L` is the size of lengths in the superblock. A null dataspace has no
//! elements. Version 1 cannot describe one.

use consus_core::{Extent, Shape};
#[cfg(feature = "alloc")]
use {
    crate::{address::all_ones, primitives::read_length},
    alloc::{format, vec::Vec},
    consus_core::{Error, Result},
};

/// Undefined dimension size sentinel (unlimited dimension).
///
/// A file with lengths of 2 or 4 bytes has the largest value of that size
/// instead, which [`parse_dataspace`] reads as unlimited too.
pub const UNLIMITED_DIM: u64 = u64::MAX;

/// Largest number of dimensions, `H5S_MAX_RANK`.
#[cfg(feature = "alloc")]
const MAX_RANK: usize = 32;

/// The fields of a dataspace message, with its sizes checked.
#[cfg(feature = "alloc")]
struct Message<'a> {
    null: bool,
    /// Current dimension sizes.
    current: &'a [u8],
    /// Maximum dimension sizes, if the message has them.
    maximum: Option<&'a [u8]>,
    /// Bytes of a dimension size.
    width: usize,
}

#[cfg(feature = "alloc")]
impl<'a> Message<'a> {
    fn split(data: &'a [u8], length_size: u8) -> Result<Self> {
        /// Values of the type field of version 2.
        const SIMPLE: u8 = 1;
        const NULL: u8 = 2;

        let invalid = |message: &str| Error::InvalidFormat {
            message: message.into(),
        };
        if !matches!(length_size, 2 | 4 | 8) {
            return Err(invalid("unsupported HDF5 length field size"));
        }
        let &[version, rank, flags, kind, ..] = data else {
            return Err(invalid("dataspace message too short"));
        };
        let (header, kind) = match version {
            1 => (8, SIMPLE),
            2 => (4, kind),
            _ => {
                return Err(Error::InvalidFormat {
                    message: format!("unsupported dataspace version: {version}"),
                });
            }
        };
        let rank = usize::from(rank);
        if rank > MAX_RANK || kind > NULL || (kind != SIMPLE && rank != 0) {
            return Err(Error::InvalidFormat {
                message: format!("dataspace of type {kind} and rank {rank}"),
            });
        }
        let width = usize::from(length_size);
        let field = |number: usize| {
            let start = header + number * rank * width;
            data.get(start..start + rank * width)
                .ok_or_else(|| invalid("dataspace truncated"))
        };
        Ok(Self {
            null: kind == NULL,
            current: field(0)?,
            maximum: (flags & 0x01 != 0).then(|| field(1)).transpose()?,
            width,
        })
    }

    /// The sizes in one field.
    fn sizes(&self, field: &'a [u8]) -> impl Iterator<Item = u64> + use<'a> {
        let width = self.width;
        field
            .chunks_exact(width)
            .map(move |size| read_length(size, width))
    }

    /// The maximum sizes, or `None` for an unlimited axis. Empty without them.
    fn maxima(&self) -> impl Iterator<Item = Option<u64>> + use<'a> {
        let unlimited = all_ones(self.width as u8);
        self.sizes(self.maximum.unwrap_or_default())
            .map(move |size| (size != unlimited).then_some(size))
    }
}

/// Parse a dataspace from raw message bytes.
///
/// `length_size` is the size of lengths from the superblock, which is the size
/// of a dimension in the message
/// ([`ParseContext::length_size`](crate::address::ParseContext::length_size)).
///
/// Returns the current shape with extent information (fixed vs. unlimited).
/// [`Shape::null`] is the shape of a null dataspace.
#[cfg(feature = "alloc")]
pub fn parse_dataspace(data: &[u8], length_size: u8) -> Result<Shape> {
    let message = Message::split(data, length_size)?;
    if message.null {
        return Ok(Shape::null());
    }
    let mut maxima = message.maxima();
    let extents = message
        .sizes(message.current)
        .map(|size| {
            let current = usize::try_from(size).map_err(|_| Error::Overflow)?;
            Ok(match maxima.next() {
                Some(None) => Extent::Unlimited { current },
                Some(Some(_)) | None => Extent::Fixed(current),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Shape::new(&extents))
}

/// The maximum extent of each axis in a dataspace message, or `None` for an
/// unlimited axis.
///
/// A [`Shape`] does not have the maximum of a fixed axis, which may be above the
/// current extent. The array chunk indexes number the chunks by it. A message
/// without maximum extents has the current ones.
#[cfg(feature = "alloc")]
pub(crate) fn max_dims(data: &[u8], length_size: u8) -> Result<Vec<Option<u64>>> {
    let message = Message::split(data, length_size)?;
    Ok(if message.maximum.is_some() {
        message.maxima().collect()
    } else {
        message.sizes(message.current).map(Some).collect()
    })
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;

    /// Messages that h5py 3.16 writes with `H5Pset_sizes`, for a dataset of
    /// shape (3, 4) with `maxshape=(None, 9)`.
    #[test]
    fn dimensions_have_the_size_of_lengths() {
        let expected = Shape::new(&[Extent::Unlimited { current: 3 }, Extent::Fixed(4)]);
        let v2: &[(u8, &[u8])] = &[
            (2, &[2, 2, 1, 1, 3, 0, 4, 0, 0xFF, 0xFF, 9, 0]),
            (
                4,
                &[
                    2, 2, 1, 1, 3, 0, 0, 0, 4, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 9, 0, 0, 0,
                ],
            ),
        ];
        for &(size, message) in v2 {
            assert_eq!(parse_dataspace(message, size).unwrap(), expected);
            assert_eq!(max_dims(message, size).unwrap(), [None, Some(9)]);
            let short = &message[..message.len() - 1];
            assert!(matches!(
                parse_dataspace(short, size),
                Err(Error::InvalidFormat { .. })
            ));
        }
        // Version 1, with 5 reserved bytes and lengths of 2 bytes.
        let v1 = [1, 1, 0, 0, 0, 0, 0, 0, 12, 0];
        assert_eq!(parse_dataspace(&v1, 2).unwrap(), Shape::fixed(&[12]));
        assert_eq!(max_dims(&v1, 2).unwrap(), [Some(12)]);
    }

    /// Specification version 3.0, section IV.A.2.b: type 0 is a scalar
    /// dataspace, 1 a simple one, and 2 a null one.
    #[test]
    fn type_field_of_version_2() {
        let scalar = [2, 0, 0, 0];
        let null = [2, 0, 0, 2];
        assert_eq!(parse_dataspace(&scalar, 8).unwrap(), Shape::scalar());
        assert_eq!(parse_dataspace(&null, 8).unwrap(), Shape::null());
        // Version 1 has a reserved byte there.
        let v1 = [1, 0, 0, 2, 0, 0, 0, 0];
        assert_eq!(parse_dataspace(&v1, 8).unwrap(), Shape::scalar());
    }

    /// libhdf5 2.0 rejects the type and rank combinations here with "invalid
    /// rank for scalar or NULL dataspace".
    #[test]
    fn hostile_messages_are_format_errors() {
        let messages: [&[u8]; 7] = [
            &[],
            &[2, 0, 0],
            &[3, 0, 0, 0],
            // Unknown type, null with a dimension, and rank 33.
            &[2, 0, 0, 3],
            &[2, 1, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0],
            &[2, 33, 0, 1],
            // The flags promise maximum sizes that are not there.
            &[2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        ];
        for message in messages {
            let error = parse_dataspace(message, 8);
            assert!(
                matches!(error, Err(Error::InvalidFormat { .. })),
                "{message:?}: {error:?}"
            );
        }
        let error = parse_dataspace(&[2, 0, 0, 0], 0);
        assert!(matches!(error, Err(Error::InvalidFormat { .. })));
    }
}
