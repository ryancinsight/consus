//! Byte-order helpers shared by the Level 4 and Level 5 readers.

use alloc::vec::Vec;
use consus_core::{ByteOrder, EndianScalar, decode_extend};

pub(crate) const fn byte_order(big_endian: bool) -> ByteOrder {
    if big_endian {
        ByteOrder::BigEndian
    } else {
        ByteOrder::LittleEndian
    }
}

/// Reverse the bytes of each `width`-byte element of `data` in place.
///
/// The width selects a loop compiled for it. A trailing partial element is
/// left unchanged.
pub(crate) fn swap_elements(data: &mut [u8], width: usize) {
    fn swap<const N: usize>(data: &mut [u8]) {
        let (elements, _) = data.as_chunks_mut::<N>();
        for element in elements {
            element.reverse();
        }
    }
    match width {
        0 | 1 => {}
        2 => swap::<2>(data),
        4 => swap::<4>(data),
        8 => swap::<8>(data),
        _ => data.chunks_exact_mut(width).for_each(<[u8]>::reverse),
    }
}

/// Decode every `T` in `bytes` into a vector of `map`'s results, one for each
/// `T` present.
///
/// Returns `None` when `bytes` is not a whole number of scalars.
pub(crate) fn decode_vec<T: EndianScalar, U>(
    bytes: &[u8],
    order: ByteOrder,
    map: impl FnMut(T) -> U,
) -> Option<Vec<U>> {
    let mut out = Vec::new();
    decode_extend(bytes, order, &mut out, map)?;
    Some(out)
}
