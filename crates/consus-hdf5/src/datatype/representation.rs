//! Whether a datatype message stores numbers as a processor does.
//!
//! [`Datatype`] has the size, byte order, and sign of a number. The message can say
//! more: that only some bits of an element are the number, or that a float has
//! another exponent. libhdf5 converts such elements, and a plain decode gives other
//! numbers.

use crate::file::writer::encode_datatype;
use consus_core::{Datatype, Result};

/// Bytes of a datatype message before its properties.
const HEADER_BYTES: usize = 8;

/// Whether every element of `message` is a whole IEEE float or a whole integer.
///
/// `datatype` is what the message was parsed to. An enumeration has the integers of
/// its base type.
///
/// # Errors
///
/// Those of [`encode_datatype`], for a datatype that is not a number.
pub(crate) fn is_plain_number(message: &[u8], datatype: &Datatype) -> Result<bool> {
    match datatype {
        // The message of the base type follows the header.
        Datatype::Enum { base, .. } => {
            is_plain_number(message.get(HEADER_BYTES..).unwrap_or_default(), base)
        }
        Datatype::Float { .. } => is_ieee_float(message, datatype),
        // Bit offset and precision. The parser keeps the rest.
        _ => Ok(message.get(8..12) == encode_datatype(datatype)?.get(8..12)),
    }
}

/// Whether `message` is a floating-point datatype with the layout of `expected`.
///
/// Byte order (with the VAX bit), mantissa normalization, sign location, size, bit
/// offset, precision, exponent and mantissa fields, and exponent bias must agree.
/// The padding of unused bits need not, since there are none.
///
/// # Errors
///
/// Those of [`encode_datatype`].
pub(crate) fn is_ieee_float(message: &[u8], expected: &Datatype) -> Result<bool> {
    let expected = encode_datatype(expected)?;
    Ok(message.first().map(|tag| tag & 0x0f) == Some(1)
        && message.get(1).map(|flags| flags & 0x71) == expected.get(1).copied()
        && message.get(2) == expected.get(2)
        && message.get(4..20) == expected.get(4..20))
}
