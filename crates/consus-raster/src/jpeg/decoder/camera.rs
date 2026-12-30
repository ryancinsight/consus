//! Bounded primary-image extraction for the two-entry Android Ultra HDR layout.
//! This API neither interprets XML nor decodes the indexed secondary image.
use super::{malformed, too_large, unsupported};
use crate::DecodeError;

pub(super) const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

fn word(buf: &[u8], offset: usize) -> Result<usize, DecodeError> {
    let value = buf
        .get(offset..)
        .and_then(|s| s.get(..4))
        .ok_or_else(malformed)?;
    usize::try_from(u32::from_be_bytes(
        value.try_into().map_err(|_| malformed())?,
    ))
    .map_err(|_| too_large())
}

pub(super) fn rgb_profile(payload: &[u8]) -> Result<(), DecodeError> {
    let profile = payload
        .strip_prefix(b"ICC_PROFILE\0\x01\x01")
        .ok_or_else(unsupported)?;
    if profile.len() < 132 || word(profile, 0)? != profile.len() {
        return Err(malformed());
    }
    if profile.get(16..20) != Some(b"RGB ") || profile.get(36..40) != Some(b"acsp") {
        return Err(unsupported());
    }
    Ok(())
}

fn after<'a>(buf: &'a [u8], needle: &[u8]) -> Option<&'a [u8]> {
    let start = buf.windows(needle.len()).position(|x| x == needle)?;
    buf.get(start..)?.strip_prefix(needle)
}

pub(super) fn declares_gain_map(packet: &[u8], len: usize) -> bool {
    // Corroborate the binary index. No allocation, external XML resources
    // or file offsets derived from text.
    let Some(raw) =
        after(packet, b"Item:Semantic=\"GainMap\"").and_then(|p| after(p, b"Item:Length=\""))
    else {
        return false;
    };
    let Some(end) = raw.iter().position(|&x| x == b'"') else {
        return false;
    };
    raw.get(..end)
        .and_then(|s| str::from_utf8(s).ok())
        .and_then(|s| s.parse::<usize>().ok())
        == Some(len)
}

pub(super) fn gain_map(
    bytes: &[u8],
    cursor: usize,
    payload: &[u8],
) -> Result<(usize, usize), DecodeError> {
    // Restrict support to the big-endian MP index with two 16-byte entries.
    // Entry one starts at SOI. Entry two is relative to the TIFF byte order.
    const HEADER: &[u8] = b"MPF\0MM\0*\0\0\0\x08\0\x03\xb0\0\0\x07\0\0\0\x040100\xb0\x01\0\x04\0\0\0\x01\0\0\0\x02\xb0\x02\0\x07\0\0\0\x20\0\0\0\x32\0\0\0\0";
    let entries = payload.strip_prefix(HEADER).ok_or_else(unsupported)?;
    if entries.len() != 32
        || word(entries, 0)? != 0x30000
        || word(entries, 8)? != 0
        || word(entries, 12)? != 0
        || word(entries, 16)? != 0
        || word(entries, 28)? != 0
    {
        return Err(unsupported());
    }
    let first = word(entries, 4)?;
    let len = word(entries, 20)?;
    let offset = word(entries, 24)?;
    let start = cursor
        .checked_sub(payload.len())
        .and_then(|p| p.checked_add(4))
        .and_then(|p| p.checked_add(offset))
        .ok_or_else(malformed)?;
    let secondary = bytes.get(start..).ok_or_else(malformed)?;
    // Metadata editors can leave the first size stale. It never addresses bytes.
    // The physical EOI, secondary offset and exact file extent must agree.
    if first < 4
        || first > start
        || start <= cursor
        || start - first > cursor
        || len != secondary.len()
        || !secondary.starts_with(&[255, 216])
        || !secondary.ends_with(&[255, 217])
    {
        return Err(malformed());
    }
    // Inspect only length-delimited APP segments before the auxiliary SOS.
    // No recursive JPEG decode, XML interpretation or entropy scan.
    let header = secondary.get(..65536).unwrap_or(secondary);
    let mut next = 2;
    let mut saw_gain = false;
    loop {
        let (marker, end) = super::container::read_marker(header, next)?;
        next = end;
        if !matches!(marker, 0xe0..=0xef | 0xdb | 0xc0 | 0xc4 | 0xda) {
            return Err(unsupported());
        }
        let data = super::container::segment(header, &mut next)?;
        if marker == 0xda {
            if !saw_gain || data.len() < 6 || next >= secondary.len() - 2 {
                return Err(malformed());
            }
            break;
        }
        if marker == 0xe1
            && let Some(packet) = data.strip_prefix(XMP)
        {
            if saw_gain || after(packet, b"http://ns.adobe.com/hdr-gain-map/1.0/").is_none() {
                return Err(unsupported());
            }
            saw_gain = true;
        }
    }
    Ok((start, len))
}
