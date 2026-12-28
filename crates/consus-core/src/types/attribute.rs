//! Attribute value representation.
//!
//! Attributes are small named metadata values attached to nodes (groups,
//! datasets) in the storage hierarchy. Unlike datasets, attributes are
//! not chunked, compressed, or partially selectable.
//!
//! ## Specification
//!
//! An attribute has:
//! - A name (unique within the parent node).
//! - A datatype (from the canonical `Datatype` enum).
//! - A value (represented as `AttributeValue`).

#[cfg(feature = "alloc")]
use alloc::{string::String, vec::Vec};

#[cfg(feature = "alloc")]
use super::datatype::Datatype;

/// Attribute value representation.
///
/// Values are stored in a widened representation to avoid generic
/// proliferation. The original precision is recoverable from the
/// associated `Datatype`.
#[derive(Debug, Clone, PartialEq)]
pub enum AttributeValue {
    /// Scalar signed integer (widened to i64).
    Int(i64),
    /// Scalar unsigned integer (widened to u64).
    Uint(u64),
    /// Scalar IEEE 754 float (widened to f64).
    Float(f64),
    /// UTF-8 string value.
    #[cfg(feature = "alloc")]
    String(String),
    /// Raw byte array (opaque or binary).
    #[cfg(feature = "alloc")]
    Bytes(Vec<u8>),
    /// Array of signed integers.
    #[cfg(feature = "alloc")]
    IntArray(Vec<i64>),
    /// Array of unsigned integers.
    #[cfg(feature = "alloc")]
    UintArray(Vec<u64>),
    /// Array of floats.
    #[cfg(feature = "alloc")]
    FloatArray(Vec<f64>),
    /// Array of strings.
    #[cfg(feature = "alloc")]
    StringArray(Vec<String>),
}

/// Conversions from a number, and from arrays of numbers.
macro_rules! from_numbers {
    ($wide:ty: $scalar:ident, $array:ident: $($number:ty),*) => {$(
        impl From<$number> for AttributeValue {
            fn from(value: $number) -> Self {
                Self::$scalar(<$wide>::from(value))
            }
        }

        #[cfg(feature = "alloc")]
        impl From<&[$number]> for AttributeValue {
            fn from(values: &[$number]) -> Self {
                Self::$array(values.iter().copied().map(<$wide>::from).collect())
            }
        }

        #[cfg(feature = "alloc")]
        impl<const N: usize> From<[$number; N]> for AttributeValue {
            fn from(values: [$number; N]) -> Self {
                Self::from(values.as_slice())
            }
        }

        #[cfg(feature = "alloc")]
        impl From<Vec<$number>> for AttributeValue {
            fn from(values: Vec<$number>) -> Self {
                Self::$array(values.into_iter().map(<$wide>::from).collect())
            }
        }
    )*};
}

from_numbers!(i64: Int, IntArray: i8, i16, i32, i64);
from_numbers!(u64: Uint, UintArray: u8, u16, u32, u64);
from_numbers!(f64: Float, FloatArray: f32, f64);

#[cfg(feature = "alloc")]
impl From<&str> for AttributeValue {
    fn from(text: &str) -> Self {
        Self::String(text.into())
    }
}

#[cfg(feature = "alloc")]
impl From<String> for AttributeValue {
    fn from(text: String) -> Self {
        Self::String(text)
    }
}

#[cfg(feature = "alloc")]
impl From<&[&str]> for AttributeValue {
    fn from(texts: &[&str]) -> Self {
        Self::StringArray(texts.iter().map(|&text| text.into()).collect())
    }
}

#[cfg(feature = "alloc")]
impl<const N: usize> From<[&str; N]> for AttributeValue {
    fn from(texts: [&str; N]) -> Self {
        Self::from(texts.as_slice())
    }
}

#[cfg(feature = "alloc")]
impl From<Vec<String>> for AttributeValue {
    fn from(texts: Vec<String>) -> Self {
        Self::StringArray(texts)
    }
}

/// A named, typed attribute attached to a node.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    /// Attribute name (unique within the parent node).
    pub name: String,
    /// Datatype of the attribute value.
    pub datatype: Datatype,
    /// The attribute value.
    pub value: AttributeValue,
}

/// User-defined metadata block (ordered key-value pairs).
///
/// Used for format-specific metadata that does not map directly to the
/// canonical attribute model (e.g., HDF5 property lists, Zarr `.zattrs`).
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UserMetadata {
    /// Ordered key-value entries.
    pub entries: Vec<(String, AttributeValue)>,
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::AttributeValue;
    use alloc::{string::String, vec};

    #[test]
    fn a_value_has_the_kind_of_what_it_is_made_of() {
        assert_eq!(AttributeValue::from(-3_i8), AttributeValue::Int(-3));
        assert_eq!(AttributeValue::from(3_u16), AttributeValue::Uint(3));
        assert_eq!(AttributeValue::from(0.5_f32), AttributeValue::Float(0.5));
        assert_eq!(
            AttributeValue::from([1_u8, 2]),
            AttributeValue::UintArray(vec![1, 2])
        );
        assert_eq!(
            AttributeValue::from(vec![-1_i32]),
            AttributeValue::IntArray(vec![-1])
        );
        assert_eq!(
            AttributeValue::from(["a", "b"]),
            AttributeValue::from(vec![String::from("a"), String::from("b")])
        );
        assert_eq!(
            AttributeValue::from("a"),
            AttributeValue::from(String::from("a"))
        );
    }
}
