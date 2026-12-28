//! The header of a new image HDU.

use crate::{datastructure::FITS_LOGICAL_RECORD_LEN, header::card::FITS_CARD_LEN, types::Bitpix};
use alloc::{format, string::String, vec::Vec};
use consus_core::{Error, Result};

/// The mandatory keywords of an image HDU, in records of 2880 bytes.
///
/// `axes` are the lengths `NAXIS1`, `NAXIS2` and so on, the first of which varies
/// fastest in the data. Without axes, the HDU has no data. A primary HDU states that
/// extensions may follow.
///
/// The data after it is big-endian, and zeros complete its last record.
///
/// # Errors
///
/// [`Error::UnsupportedFeature`] for more than 9 axes, which
/// [`FitsImageDescriptor`](super::FitsImageDescriptor) does not read.
pub fn encode_image_header(bitpix: Bitpix, axes: &[usize], primary: bool) -> Result<Vec<u8>> {
    const MOST_AXES: usize = 9;

    if axes.len() > MOST_AXES {
        return Err(Error::UnsupportedFeature {
            feature: "FITS image of more than 9 axes".into(),
        });
    }
    let mut header = Vec::new();
    let mut card = |text: String| {
        let end = header.len() + FITS_CARD_LEN;
        header.extend(text.into_bytes());
        header.resize(end, b' ');
    };
    // A value ends in column 30, except text, which starts in column 11.
    let number = |keyword: &str, value: i64| format!("{keyword:<8}= {value:>20}");
    if primary {
        card(format!("SIMPLE  = {:>20}", "T"));
    } else {
        card("XTENSION= 'IMAGE   '".into());
    }
    card(number("BITPIX", bitpix.to_i64()));
    card(number("NAXIS", axes.len() as i64));
    for (axis, &length) in axes.iter().enumerate() {
        let length = i64::try_from(length).map_err(|_| Error::Overflow)?;
        card(number(&format!("NAXIS{}", axis + 1), length));
    }
    if primary {
        card(format!("EXTEND  = {:>20}", "T"));
    } else {
        card(number("PCOUNT", 0));
        card(number("GCOUNT", 1));
    }
    card("END".into());
    header.resize(header.len().next_multiple_of(FITS_LOGICAL_RECORD_LEN), b' ');
    Ok(header)
}
