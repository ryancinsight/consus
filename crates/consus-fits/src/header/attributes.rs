//! The cards of a header as attributes.

use super::{FitsCard, FitsHeader, FitsKeyword, HeaderValue};
use alloc::{
    collections::BTreeMap,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use consus_core::{Attribute, AttributeValue, Datatype, NumericElement, Result, StringEncoding};
use core::num::NonZeroUsize;

impl FitsHeader {
    /// The keywords and their values, in the order of the header.
    ///
    /// The name of a hierarchical keyword does not have the `HIERARCH`.
    ///
    /// | Value | Attribute |
    /// | --- | --- |
    /// | string, with its `CONTINUE` cards | `String` without spaces at its end |
    /// | logical | `Uint`, 0 or 1, with the datatype `Boolean` |
    /// | integer | `Int`, or `Uint` or `Float` where it does not fit |
    /// | real | `Float` |
    /// | complex | `FloatArray` of the two parts |
    /// | undefined | `Bytes` without a byte |
    ///
    /// Cards without a value, such as `COMMENT` and `HISTORY`, are a `StringArray` with
    /// the text of all cards of that keyword. Cards without a keyword are left out. If
    /// another keyword is there twice, the first counts, as for [`Self::get`].
    ///
    /// # Errors
    ///
    /// Those of a number that cannot be read.
    pub fn attributes(&self) -> Result<Vec<Attribute>> {
        let mut attributes: Vec<Attribute> = Vec::new();
        let mut places = BTreeMap::new();
        for card in self
            .cards()
            .iter()
            .filter(|card| !card.keyword().is_blank())
        {
            let name = match card.keyword() {
                FitsKeyword::Standard(name) => name.clone(),
                FitsKeyword::Hierarchical(segments) => segments.join(" "),
            };
            let Some(&place) = places.get(&name) else {
                places.insert(name.clone(), attributes.len());
                attributes.push(first(name, card)?);
                continue;
            };
            let attribute = &mut attributes[place];
            if let (AttributeValue::StringArray(lines), None) = (&mut attribute.value, card.value())
            {
                lines.push(text(card));
            }
        }
        for attribute in &mut attributes {
            if let AttributeValue::StringArray(lines) = &attribute.value {
                attribute.datatype = string(lines.iter().map(String::len).max().unwrap_or(0));
            }
        }
        Ok(attributes)
    }
}

fn first(name: String, card: &FitsCard) -> Result<Attribute> {
    let (datatype, value) = match card.value() {
        None => (string(0), AttributeValue::StringArray(vec![text(card)])),
        Some(HeaderValue::String(text)) => {
            // Spaces at the end of a string mean nothing in FITS.
            let text = text.trim_end_matches(' ');
            (string(text.len()), AttributeValue::String(text.into()))
        }
        Some(&HeaderValue::Logical(value)) => {
            (Datatype::Boolean, AttributeValue::Uint(u64::from(value)))
        }
        Some(HeaderValue::Integer(value)) => {
            if let Ok(value) = value.to_i64() {
                (i64::DATATYPE, AttributeValue::Int(value))
            } else if let Ok(value) = value.to_u64() {
                (u64::DATATYPE, AttributeValue::Uint(value))
            } else {
                (f64::DATATYPE, AttributeValue::Float(value.to_f64()?))
            }
        }
        Some(HeaderValue::Real(value)) => (f64::DATATYPE, AttributeValue::Float(value.to_f64()?)),
        Some(HeaderValue::Complex(value)) => {
            let (real, imaginary) = value.to_f64_pair()?;
            let parts = AttributeValue::FloatArray(vec![real, imaginary]);
            (f64::DATATYPE, parts)
        }
        Some(HeaderValue::Undefined) => (
            Datatype::Opaque { size: 0, tag: None },
            AttributeValue::Bytes(Vec::new()),
        ),
    };
    Ok(Attribute {
        name,
        datatype,
        value,
    })
}

fn text(card: &FitsCard) -> String {
    card.comment().unwrap_or("").to_string()
}

fn string(length: usize) -> Datatype {
    Datatype::FixedString {
        length: NonZeroUsize::new(length).map_or(1, NonZeroUsize::get),
        encoding: StringEncoding::Ascii,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_of_card_is_an_attribute() {
        let cards = [
            "SIMPLE  =                    T / a file",
            "BITPIX  =                    8",
            "NAXIS   =                    0",
            "OBJECT  = 'M 31, with a long &'",
            "CONTINUE  'name' / a comment",
            "EXPTIME =              1.5D+02",
            "BZERO   = 9223372036854775808",
            "BIG     = 36893488147419103232",
            "Z       = (1.0, -2.5)",
            "NOTHING =",
            "HISTORY first",
            "EMPTY   = '        '",
            "        a card without a keyword",
            "HISTORY",
            "HISTORY   the third",
            "HIERARCH ESO DET GAIN = 2.25",
            "EXPTIME =                  7.0",
            "END",
        ];
        let mut bytes = Vec::new();
        for card in cards {
            bytes.extend_from_slice(alloc::format!("{card:<80}").as_bytes());
        }
        let header = crate::header::parse_header_bytes(&bytes).expect("header");
        let attributes = header.attributes().expect("attributes");
        let found: Vec<_> = attributes
            .iter()
            .map(|attribute| (attribute.name.as_str(), attribute.value.clone()))
            .collect();
        assert_eq!(
            found,
            [
                ("SIMPLE", AttributeValue::Uint(1)),
                ("BITPIX", AttributeValue::Int(8)),
                ("NAXIS", AttributeValue::Int(0)),
                ("OBJECT", "M 31, with a long name".into()),
                ("EXPTIME", 150.0.into()),
                ("BZERO", AttributeValue::Uint(1 << 63)),
                ("BIG", 36_893_488_147_419_103_232.0.into()),
                ("Z", [1.0, -2.5].into()),
                ("NOTHING", AttributeValue::Bytes(Vec::new())),
                ("HISTORY", ["first", "", "the third"].into()),
                ("EMPTY", "".into()),
                ("ESO DET GAIN", 2.25.into()),
            ]
        );
        assert_eq!(attributes[0].datatype, Datatype::Boolean);
        assert_eq!(attributes[9].datatype, string(9));
    }
}
