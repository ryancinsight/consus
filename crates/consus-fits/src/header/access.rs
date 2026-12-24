//! Typed keyword lookups shared by the image, table, and HDU descriptors.
//!
//! Every lookup separates "no such card" (`Ok(None)`) from "card of the wrong
//! type" (`InvalidFormat` naming the keyword), so descriptors do not each
//! reimplement that rule.

use consus_core::{Error, Result};

use super::parser::FitsHeader;
use super::value::HeaderValue;
use crate::unit::Bzero;

impl FitsHeader {
    /// The value of `keyword`, or `None` when no such card exists.
    fn lookup(&self, keyword: &str) -> Result<Option<&HeaderValue>> {
        match self.get_standard(keyword) {
            None => Ok(None),
            Some(card) => card
                .value()
                .map(Some)
                .ok_or_else(|| wrong_type(keyword, "a value")),
        }
    }

    pub(crate) fn optional_integer(&self, keyword: &str) -> Result<Option<i64>> {
        match self.lookup(keyword)? {
            None => Ok(None),
            Some(HeaderValue::Integer(value)) => value.to_i64().map(Some),
            Some(_) => Err(wrong_type(keyword, "an integer value")),
        }
    }

    pub(crate) fn required_integer(&self, keyword: &str) -> Result<i64> {
        self.optional_integer(keyword)?
            .ok_or_else(|| missing(keyword))
    }

    /// An integer keyword that counts something, so it cannot be negative.
    pub(crate) fn optional_count(&self, keyword: &str) -> Result<Option<usize>> {
        match self.optional_integer(keyword)? {
            None => Ok(None),
            Some(value) if value < 0 => Err(wrong_type(keyword, "a non-negative integer")),
            Some(value) => usize::try_from(value)
                .map(Some)
                .map_err(|_| Error::Overflow),
        }
    }

    pub(crate) fn required_count(&self, keyword: &str) -> Result<usize> {
        self.optional_count(keyword)?
            .ok_or_else(|| missing(keyword))
    }

    pub(crate) fn optional_logical(&self, keyword: &str) -> Result<Option<bool>> {
        match self.lookup(keyword)? {
            None => Ok(None),
            Some(HeaderValue::Logical(value)) => Ok(Some(*value)),
            Some(_) => Err(wrong_type(keyword, "a logical value")),
        }
    }

    pub(crate) fn optional_real(&self, keyword: &str) -> Result<Option<f64>> {
        match self.lookup(keyword)? {
            None => Ok(None),
            Some(HeaderValue::Integer(value)) => value.to_f64().map(Some),
            Some(HeaderValue::Real(value)) => value.to_f64().map(Some),
            Some(_) => Err(wrong_type(keyword, "a numeric value")),
        }
    }

    /// `BZERO` or `TZEROn`, keeping an integer card exact.
    pub(crate) fn optional_zero(&self, keyword: &str) -> Result<Option<Bzero>> {
        match self.lookup(keyword)? {
            None => Ok(None),
            Some(HeaderValue::Integer(value)) => {
                if let Ok(exact) = value.to_i64() {
                    Ok(Some(Bzero::from(exact)))
                } else if let Ok(exact) = value.to_u64() {
                    Ok(Some(Bzero::from(exact)))
                } else {
                    value.to_f64().map(Bzero::new).map(Some)
                }
            }
            Some(HeaderValue::Real(value)) => value.to_f64().map(Bzero::new).map(Some),
            Some(_) => Err(wrong_type(keyword, "a numeric value")),
        }
    }

    /// A string keyword without its trailing blanks, which FITS 4.0 section
    /// 4.2.1.1 makes insignificant.
    pub(crate) fn optional_string(&self, keyword: &str) -> Result<Option<&str>> {
        match self.lookup(keyword)? {
            None => Ok(None),
            Some(HeaderValue::String(value)) => Ok(Some(value.trim_end())),
            Some(_) => Err(wrong_type(keyword, "a string value")),
        }
    }

    pub(crate) fn required_string(&self, keyword: &str) -> Result<&str> {
        self.optional_string(keyword)?
            .ok_or_else(|| missing(keyword))
    }

    /// The `XTENSION` value, or `None` for a primary header.
    pub(crate) fn xtension(&self) -> Result<Option<&str>> {
        self.optional_string("XTENSION")
    }

    /// The text of `TNULLn`.
    ///
    /// The keyword is an integer in a binary table and a string in an ASCII
    /// table. A string or number is accepted in either table, as in astropy. A
    /// binary-table sentinel that is not an integer matches no stored value,
    /// which is no reason to reject the file.
    pub(crate) fn optional_null_text(&self, keyword: &str) -> Result<Option<&str>> {
        match self.lookup(keyword)? {
            None => Ok(None),
            Some(HeaderValue::String(value)) => Ok(Some(value.trim_end())),
            Some(HeaderValue::Integer(value)) => Ok(Some(value.raw.as_str())),
            Some(HeaderValue::Real(value)) => Ok(Some(value.raw.as_str())),
            Some(_) => Err(wrong_type(keyword, "a string or numeric value")),
        }
    }
}

fn missing(keyword: &str) -> Error {
    Error::InvalidFormat {
        message: alloc::format!("missing required FITS keyword: {keyword}"),
    }
}

fn wrong_type(keyword: &str, expected: &str) -> Error {
    Error::InvalidFormat {
        message: alloc::format!("FITS keyword {keyword} must contain {expected}"),
    }
}
