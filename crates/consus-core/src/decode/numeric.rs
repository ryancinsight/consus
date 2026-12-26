//! Lossless conversion between stored numbers and Rust number types.

use alloc::{borrow::Cow, format, vec, vec::Vec};
use core::{fmt::Display, num::NonZeroUsize};

use super::endian::{EndianScalar, decode_each, decode_extend};
use crate::{
    core::error::{Error, Result},
    types::datatype::{ByteOrder, Datatype},
};

mod sealed {
    use zerocopy::{FromBytes, Immutable, IntoBytes};

    /// Conversions from the widest type of each kind. `None` is a loss.
    pub trait Convert: Sized {
        const FROM_F32: Option<fn(f32) -> Self>;
        const FROM_F64: Option<fn(f64) -> Self>;
        fn from_unsigned(value: u64) -> Option<Self>;
        fn from_signed(value: i64) -> Option<Self>;
    }

    /// The memory of numbers as bytes. It is here so that zerocopy is no part of
    /// the public interface.
    pub trait Memory: Sized {
        fn bytes(values: &[Self]) -> &[u8];
        fn bytes_mut(values: &mut [Self]) -> &mut [u8];
    }

    impl<T: FromBytes + IntoBytes + Immutable> Memory for T {
        fn bytes(values: &[Self]) -> &[u8] {
            values.as_bytes()
        }

        fn bytes_mut(values: &mut [Self]) -> &mut [u8] {
            values.as_mut_bytes()
        }
    }
}

/// A Rust number type that stored numbers convert to: the integers of 8 to 64
/// bits, `f32`, and `f64`.
///
/// [`decode_exact`] has the rules of the conversion. The trait is sealed.
pub trait NumericElement:
    EndianScalar + sealed::Convert + sealed::Memory + Copy + Default + Display + Send + Sync + 'static
{
    /// The datatype that stores a value of this type, in little-endian order.
    const DATATYPE: Datatype;

    /// The byte order of `datatype` if it stores this type, or `None` if it stores
    /// another.
    #[must_use]
    fn stored_order(datatype: &Datatype) -> Option<ByteOrder> {
        match (datatype, Self::DATATYPE) {
            (
                Datatype::Integer {
                    bits,
                    byte_order,
                    signed,
                },
                Datatype::Integer {
                    bits: own_bits,
                    signed: own_signed,
                    ..
                },
            ) if *bits == own_bits && *signed == own_signed => Some(*byte_order),
            (Datatype::Float { bits, byte_order }, Datatype::Float { bits: own_bits, .. })
                if *bits == own_bits =>
            {
                Some(*byte_order)
            }
            _ => None,
        }
    }
}

/// The byte order of this processor.
const NATIVE_ORDER: ByteOrder = if cfg!(target_endian = "little") {
    ByteOrder::LittleEndian
} else {
    ByteOrder::BigEndian
};

const fn bits_of<T>() -> NonZeroUsize {
    NonZeroUsize::new(8 * size_of::<T>()).expect("a number type is not empty")
}

macro_rules! impl_integer {
    ($($ty:ty),+) => {$(
        impl sealed::Convert for $ty {
            const FROM_F32: Option<fn(f32) -> Self> = None;
            const FROM_F64: Option<fn(f64) -> Self> = None;

            #[inline(always)]
            fn from_unsigned(value: u64) -> Option<Self> {
                Self::try_from(value).ok()
            }

            #[inline(always)]
            fn from_signed(value: i64) -> Option<Self> {
                Self::try_from(value).ok()
            }
        }

        impl NumericElement for $ty {
            const DATATYPE: Datatype = Datatype::Integer {
                bits: bits_of::<$ty>(),
                byte_order: ByteOrder::LittleEndian,
                #[allow(unused_comparisons)]
                signed: <$ty>::MIN < 0,
            };
        }
    )+};
}

impl_integer!(u8, i8, u16, i16, u32, i32, u64, i64);

macro_rules! impl_float {
    ($ty:ty, $from_f64:expr) => {
        impl sealed::Convert for $ty {
            const FROM_F32: Option<fn(f32) -> Self> = Some(Self::from);
            const FROM_F64: Option<fn(f64) -> Self> = $from_f64;

            #[inline(always)]
            fn from_unsigned(value: u64) -> Option<Self> {
                fits_significand(value, Self::MANTISSA_DIGITS).then_some(value as Self)
            }

            #[inline(always)]
            fn from_signed(value: i64) -> Option<Self> {
                fits_significand(value.unsigned_abs(), Self::MANTISSA_DIGITS)
                    .then_some(value as Self)
            }
        }

        impl NumericElement for $ty {
            const DATATYPE: Datatype = Datatype::Float {
                bits: bits_of::<$ty>(),
                byte_order: ByteOrder::LittleEndian,
            };
        }
    };
}

impl_float!(f32, None);
impl_float!(f64, Some(Self::from));

/// Whether a float with a significand of `digits` bits holds `magnitude`.
#[inline(always)]
const fn fits_significand(magnitude: u64, digits: u32) -> bool {
    magnitude >> digits == 0
        || magnitude.leading_zeros() + magnitude.trailing_zeros() + digits >= u64::BITS
}

/// Decodes the elements of `raw` as `T` and appends them to `out`, or fails if a
/// value would change.
///
/// - An integer converts to every type that holds its value. `-1` is an error for
///   `u64`, and `2^53 + 1` for `f64`, where
///   [`decode_to_u64`](super::decode_to_u64) gives `2^64 - 1` and
///   [`decode_to_f64`](super::decode_to_f64) rounds.
/// - A float converts to a float of the same or a larger size, and never to an
///   integer. Only the types decide, so that a file of 64-bit floats does not
///   become readable as `f32` when its values happen to fit.
/// - A boolean is 0 or 1, and an enumeration has the integers that are stored,
///   which is how h5py writes booleans.
///
/// # Errors
///
/// `out` is unchanged after an error.
///
/// - [`Error::DatatypeMismatch`] if `T` does not hold a value, which the error
///   names together with its position in `out`, or if `datatype` does not convert
///   to `T`.
/// - [`Error::UnsupportedFeature`] for an integer or float of another size.
/// - [`Error::InvalidFormat`] if `raw` is not a whole number of elements.
///
/// # Examples
///
/// ```
/// use consus_core::{ByteOrder, Datatype, decode_exact};
/// use core::num::NonZeroUsize;
///
/// let stored = Datatype::Integer {
///     bits: NonZeroUsize::new(16).unwrap(),
///     byte_order: ByteOrder::BigEndian,
///     signed: true,
/// };
/// let raw = [0, 7, 0xFF, 0xFE];
///
/// let mut values: Vec<f64> = Vec::new();
/// decode_exact(&raw, &stored, &mut values)?;
/// assert_eq!(values, [7.0, -2.0]);
///
/// let error = decode_exact::<u64>(&raw, &stored, &mut Vec::new()).unwrap_err();
/// assert_eq!(
///     error.to_string(),
///     "datatype mismatch: expected u64, found -2 at element 1"
/// );
/// # Ok::<(), consus_core::Error>(())
/// ```
pub fn decode_exact<T: NumericElement>(
    raw: &[u8],
    datatype: &Datatype,
    out: &mut Vec<T>,
) -> Result<()> {
    match datatype {
        Datatype::Integer {
            bits,
            byte_order,
            signed,
        } => {
            let order = *byte_order;
            match (bits.get(), signed) {
                (8, false) => append(raw, order, out, |v: u8| T::from_unsigned(v.into())),
                (16, false) => append(raw, order, out, |v: u16| T::from_unsigned(v.into())),
                (32, false) => append(raw, order, out, |v: u32| T::from_unsigned(v.into())),
                (64, false) => append(raw, order, out, |v: u64| T::from_unsigned(v)),
                (8, true) => append(raw, order, out, |v: i8| T::from_signed(v.into())),
                (16, true) => append(raw, order, out, |v: i16| T::from_signed(v.into())),
                (32, true) => append(raw, order, out, |v: i32| T::from_signed(v.into())),
                (64, true) => append(raw, order, out, |v: i64| T::from_signed(v)),
                _ => Err(unsupported(datatype)),
            }
        }
        Datatype::Float { bits, byte_order } => match (bits.get(), T::FROM_F32, T::FROM_F64) {
            (32, Some(convert), _) => append(raw, *byte_order, out, |v| Some(convert(v))),
            (64, _, Some(convert)) => append(raw, *byte_order, out, |v| Some(convert(v))),
            (32 | 64, ..) => Err(mismatch::<T>(format!("{datatype:?}"))),
            _ => Err(unsupported(datatype)),
        },
        Datatype::Boolean => append(raw, ByteOrder::LittleEndian, out, |v: u8| {
            T::from_unsigned((v != 0).into())
        }),
        Datatype::Enum { base, .. } if matches!(**base, Datatype::Integer { .. }) => {
            decode_exact(raw, base, out)
        }
        _ => Err(mismatch::<T>(format!("{datatype:?}"))),
    }
}

/// The bytes of `values` as [`T::DATATYPE`](NumericElement::DATATYPE) stores
/// them, which [`decode_exact`] reads back.
///
/// These are the bytes in memory on a little-endian processor, so nothing is copied
/// there.
///
/// # Examples
///
/// ```
/// use consus_core::{NumericElement, decode_exact, encode_elements};
///
/// let stored = [1.5_f32, -2.0];
/// let raw = encode_elements(&stored);
/// assert_eq!(*raw, [0, 0, 0xC0, 0x3F, 0, 0, 0, 0xC0]);
///
/// let mut values: Vec<f64> = Vec::new();
/// decode_exact(&raw, &f32::DATATYPE, &mut values)?;
/// assert_eq!(values, [1.5, -2.0]);
/// # Ok::<(), consus_core::Error>(())
/// ```
#[must_use]
pub fn encode_elements<T: NumericElement>(values: &[T]) -> Cow<'_, [u8]> {
    if NATIVE_ORDER == ByteOrder::LittleEndian {
        return Cow::Borrowed(T::bytes(values));
    }
    let mut raw = vec![0; size_of_val(values)];
    for (bytes, value) in raw.chunks_exact_mut(T::BYTE_WIDTH).zip(values) {
        value
            .to_bytes(bytes, ByteOrder::LittleEndian)
            .expect("invariant: chunks_exact_mut yields BYTE_WIDTH bytes");
    }
    Cow::Owned(raw)
}

/// Let `read` write the stored bytes of `values`, and convert them in place from
/// `byte_order`.
///
/// It needs no second buffer, but the file must store `T` itself:
/// [`NumericElement::stored_order`] tells, and gives the byte order.
///
/// # Errors
///
/// Those of `read`. The values are unspecified then.
///
/// # Examples
///
/// ```
/// use consus_core::{ByteOrder, decode_in_place};
///
/// let mut values = [0_i16; 2];
/// decode_in_place(&mut values, ByteOrder::BigEndian, |bytes| {
///     bytes.copy_from_slice(&[0, 7, 0xFF, 0xFE]);
///     Ok(())
/// })?;
/// assert_eq!(values, [7, -2]);
/// # Ok::<(), consus_core::Error>(())
/// ```
pub fn decode_in_place<T: NumericElement>(
    values: &mut [T],
    byte_order: ByteOrder,
    read: impl FnOnce(&mut [u8]) -> Result<()>,
) -> Result<()> {
    read(T::bytes_mut(values))?;
    if byte_order != NATIVE_ORDER {
        for value in values {
            *value = T::from_bytes(T::bytes(core::slice::from_ref(value)), byte_order)
                .expect("invariant: a value has BYTE_WIDTH bytes");
        }
    }
    Ok(())
}

/// Decodes every `S` in `raw` and appends its conversion to `out`.
fn append<S: EndianScalar + Copy + Display, T: NumericElement>(
    raw: &[u8],
    byte_order: ByteOrder,
    out: &mut Vec<T>,
    convert: impl Fn(S) -> Option<T>,
) -> Result<()> {
    let start = out.len();
    // A loss is recorded and looked up afterwards, so that the loop has no exit
    // and is vectorized.
    let mut exact = true;
    decode_extend(raw, byte_order, out, |value: S| {
        convert(value).unwrap_or_else(|| {
            exact = false;
            T::default()
        })
    })
    .ok_or_else(|| partial_element(raw.len(), S::BYTE_WIDTH))?;
    if exact {
        return Ok(());
    }

    out.truncate(start);
    let mut position = start;
    let mut lost = None;
    decode_each(raw, byte_order, |value: S| {
        if lost.is_none() && convert(value).is_none() {
            lost = Some((position, value));
        }
        position += 1;
    });
    let (position, value) = lost.expect("invariant: the first pass found a loss");
    Err(mismatch::<T>(format!("{value} at element {position}")))
}

fn mismatch<T>(found: alloc::string::String) -> Error {
    Error::DatatypeMismatch {
        expected: core::any::type_name::<T>().into(),
        found,
    }
}

fn partial_element(bytes: usize, width: usize) -> Error {
    Error::InvalidFormat {
        message: format!("{bytes} bytes are not a whole number of elements of {width} bytes"),
    }
}

fn unsupported(datatype: &Datatype) -> Error {
    Error::UnsupportedFeature {
        feature: format!("numbers of datatype {datatype:?}"),
    }
}

#[cfg(test)]
mod tests;
