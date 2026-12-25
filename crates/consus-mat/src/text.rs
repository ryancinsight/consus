//! Conversions between the UTF-8 and UTF-16 forms of character data.

use alloc::{string::String, vec, vec::Vec};

/// Units that the scans below test at once. A block of this size vectorizes,
/// and a scan still stops soon after what it looks for.
const BLOCK: usize = 64;

pub(crate) const fn is_high_surrogate(unit: u16) -> bool {
    unit & 0xFC00 == 0xD800
}

pub(crate) const fn is_low_surrogate(unit: u16) -> bool {
    unit & 0xFC00 == 0xDC00
}

const fn is_surrogate(unit: u16) -> bool {
    unit & 0xF800 == 0xD800
}

/// Index and value of each surrogate in `units`.
pub(crate) fn surrogates(units: &[u16]) -> impl Iterator<Item = (usize, u16)> {
    units
        .chunks(BLOCK)
        .enumerate()
        .filter(|(_, block)| block.iter().fold(false, |any, &u| any | is_surrogate(u)))
        .flat_map(|(index, block)| (index * BLOCK..).zip(block.iter().copied()))
        .filter(|&(_, unit)| is_surrogate(unit))
}

/// Characters, and those of them outside the Basic Multilingual Plane, in valid
/// UTF-8. The numbers mean nothing for other bytes.
pub(crate) fn count_utf8(text: &[u8]) -> (usize, usize) {
    let (mut characters, mut pairs) = (0, 0);
    // A byte-wide sum of 255 flags cannot overflow, and vectorizes best.
    for block in text.chunks(255) {
        let (starts, longest) = block.iter().fold((0u8, 0u8), |(starts, longest), &byte| {
            (
                starts + u8::from(byte & 0xC0 != 0x80),
                longest + u8::from(byte >= 0xF0),
            )
        });
        characters += usize::from(starts);
        pairs += usize::from(longest);
    }
    (characters, pairs)
}

/// Transcode UTF-8 to UTF-16 at the start of `units`, and return the number of
/// units, or `None` when `text` is not valid UTF-8 (RFC 3629 section 4).
///
/// `units` must have an element for each character of `text`. `put_pair` stores
/// the surrogate pair of a character outside the Basic Multilingual Plane at an
/// index of `units`, and returns how many elements it used there.
///
/// Validating with `str::from_utf8` first would read the text twice.
pub(crate) fn transcode_utf8(
    text: &[u8],
    units: &mut [u16],
    mut put_pair: impl FnMut(&mut [u16], usize, [u16; 2]) -> usize,
) -> Option<usize> {
    fn copy_ascii(units: &mut [u16], bytes: &[u8]) {
        for (unit, &byte) in units.iter_mut().zip(bytes) {
            *unit = u16::from(byte);
        }
    }
    let low_bits = |byte: u8| u16::from(byte & 0x3F);
    let two_byte_unit = |a: u8, b: u8| u16::from(a & 0x1F) << 6 | low_bits(b);
    let mut rest = text;
    let mut at = 0;
    loop {
        while let Some((block, after)) = rest.split_first_chunk::<32>()
            && block.is_ascii()
        {
            copy_ascii(&mut units[at..at + 32], block);
            at += 32;
            rest = after;
        }
        // Copy eight bytes, and keep those before the first that is not ASCII.
        while let Some(block) = rest.first_chunk::<8>()
            && let Some(target) = units.get_mut(at..at + 8)
        {
            copy_ascii(target, block);
            let others = u64::from_le_bytes(*block) & 0x8080_8080_8080_8080;
            let ascii = others.trailing_zeros() as usize / 8;
            at += ascii;
            rest = &rest[ascii..];
            if ascii < 8 {
                break;
            }
        }
        // Decode single characters up to the next two that are ASCII.
        loop {
            match *rest {
                [] => return Some(at),
                [a @ 0x00..=0x7F, ref after @ ..] => {
                    units[at] = u16::from(a);
                    at += 1;
                    rest = after;
                    if after.first().is_some_and(u8::is_ascii) {
                        break;
                    }
                }
                [a @ 0xC2..=0xDF, b @ 0x80..=0xBF, ref after @ ..] => {
                    units[at] = two_byte_unit(a, b);
                    at += 1;
                    rest = after;
                    // Words of an alphabet with two bytes to a letter.
                    while let Some((block, after)) = rest.split_first_chunk::<8>()
                        && let (letters, []) = block.as_chunks::<2>()
                        && letters
                            .iter()
                            .all(|&[a, b]| matches!((a, b), (0xC2..=0xDF, 0x80..=0xBF)))
                    {
                        for (unit, &[a, b]) in units[at..at + 4].iter_mut().zip(letters) {
                            *unit = two_byte_unit(a, b);
                        }
                        at += 4;
                        rest = after;
                    }
                }
                [
                    a @ 0xE0..=0xEF,
                    b @ 0x80..=0xBF,
                    c @ 0x80..=0xBF,
                    ref after @ ..,
                ] => {
                    let unit = u16::from(a & 0x0F) << 12 | low_bits(b) << 6 | low_bits(c);
                    // Longer than it need be, or half of a surrogate pair.
                    if unit < 0x800 || is_surrogate(unit) {
                        return None;
                    }
                    units[at] = unit;
                    at += 1;
                    rest = after;
                }
                [
                    a @ 0xF0..=0xF4,
                    b @ 0x80..=0xBF,
                    c @ 0x80..=0xBF,
                    d @ 0x80..=0xBF,
                    ref after @ ..,
                ] => {
                    let high = u32::from(u16::from(a & 0x07) << 6 | low_bits(b)) << 12;
                    let scalar = high | u32::from(low_bits(c) << 6 | low_bits(d));
                    // Longer than it need be, or past the last character.
                    if !(0x1_0000..=0x10_FFFF).contains(&scalar) {
                        return None;
                    }
                    let offset = scalar - 0x1_0000;
                    let pair = [
                        0xD800 | (offset >> 10) as u16,
                        0xDC00 | (offset & 0x3FF) as u16,
                    ];
                    at += put_pair(units, at, pair);
                    rest = after;
                }
                _ => return None,
            }
        }
    }
}

/// Append the text of `units`, with U+FFFD for each unpaired surrogate.
///
/// The result is that of `String::from_utf16_lossy`. Blocks of ASCII take a
/// fifth of its time.
pub(crate) fn push_utf16_lossy(text: &mut String, units: &[u16]) {
    let mut rest = units;
    while !rest.is_empty() {
        let mut length = rest.len().min(BLOCK);
        let block = &rest[..length];
        let mut bytes = [0; BLOCK];
        for (byte, &unit) in bytes.iter_mut().zip(block) {
            *byte = unit as u8;
        }
        if block.iter().fold(0, |bits, unit| bits | unit) < 0x80
            && let Ok(ascii) = core::str::from_utf8(&bytes[..length])
        {
            text.push_str(ascii);
        } else {
            // Keep a pair that lies across the end of the block together.
            if is_high_surrogate(rest[length - 1])
                && rest.get(length).copied().is_some_and(is_low_surrogate)
            {
                length += 1;
            }
            for character in char::decode_utf16(rest[..length].iter().copied()) {
                text.push(character.unwrap_or(char::REPLACEMENT_CHARACTER));
            }
        }
        rest = &rest[length..];
    }
}

/// Append the first character of each line to `units`, then the second of each,
/// and so on.
///
/// Line `n` is the units of `page` at `n`, `n + stride`, `n + 2 * stride`, and so
/// on. The halves of a pair in a line become neighbours. An unpaired surrogate
/// becomes U+FFFD, so that it cannot form a pair with one of another line.
pub(crate) fn extend_by_character(units: &mut Vec<u16>, page: &[u16], stride: usize) {
    let mut has_surrogate = vec![false; stride.min(page.len())];
    for column in page.chunks(stride) {
        for (line, _) in surrogates(column) {
            has_surrogate[line] = true;
        }
    }
    // A line without a surrogate has one character for each unit, so its next
    // one is always in the current column, and whole runs of lines are copied.
    // With many short runs it costs less to keep a position for every line.
    let few = has_surrogate.iter().filter(|&&has| has).count() <= stride / 16;
    if few {
        let mut lines: Vec<(usize, usize)> = (0..)
            .zip(has_surrogate)
            .filter_map(|(line, has)| has.then_some((line, line)))
            .collect();
        for column in page.chunks(stride) {
            let mut done = 0;
            for (line, next) in &mut lines {
                units.extend_from_slice(column.get(done..*line).unwrap_or_default());
                done = *line + 1;
                push_next_character(units, page, next, stride);
            }
            units.extend_from_slice(column.get(done..).unwrap_or_default());
        }
    } else {
        let mut positions: Vec<usize> = (0..has_surrogate.len()).collect();
        // Every unit of the page gives one unit.
        let end = units.len() + page.len();
        while units.len() < end {
            for next in &mut positions {
                push_next_character(units, page, next, stride);
            }
        }
    }
}

/// Append the character of a line at `next`, and move `next` past it. At the end
/// of the line there is none.
fn push_next_character(units: &mut Vec<u16>, page: &[u16], next: &mut usize, stride: usize) {
    const REPLACEMENT: u16 = 0xFFFD;
    let Some(&unit) = page.get(*next) else {
        return;
    };
    *next += stride;
    if !is_surrogate(unit) {
        units.push(unit);
        return;
    }
    match page.get(*next) {
        Some(&low) if is_high_surrogate(unit) && is_low_surrogate(low) => {
            units.extend([unit, low]);
            *next += stride;
        }
        _ => units.push(REPLACEMENT),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transcode(text: &[u8]) -> Option<Vec<u16>> {
        let (characters, pairs) = count_utf8(text);
        let mut units = vec![0; characters + pairs];
        let length = transcode_utf8(text, &mut units, |units, at, pair| {
            units[at..at + 2].copy_from_slice(&pair);
            2
        })?;
        assert_eq!(length, units.len(), "{text:02X?}");
        Some(units)
    }

    fn assert_transcodes_as_std(text: &[u8]) {
        let expected = core::str::from_utf8(text).ok();
        let expected = expected.map(|text| text.encode_utf16().collect::<Vec<_>>());
        assert_eq!(transcode(text), expected, "{text:02X?}");
    }

    #[test]
    fn transcode_utf8_agrees_with_std_on_every_character() {
        for character in '\0'..=char::MAX {
            assert_transcodes_as_std(character.encode_utf8(&mut [0; 4]).as_bytes());
        }
    }

    /// Each way that characters can fall on the blocks of 8 and 32 bytes.
    #[test]
    fn transcode_utf8_agrees_with_std_on_mixed_text() {
        let long = "é😀終 and ASCII after, for longer than a block of 32 bytes é";
        for prefix in 0..70 {
            for tail in ["", "é", "😀", "aé", "é a é bc é def é", long] {
                let text = "a".repeat(prefix) + tail;
                assert_transcodes_as_std(text.as_bytes());
                assert_transcodes_as_std((text + &"b".repeat(9)).as_bytes());
            }
        }
    }

    /// Every sequence of up to four bytes from both ends of each range in the
    /// table of RFC 3629 section 4 and Unicode table 3-7.
    #[test]
    fn transcode_utf8_agrees_with_std_on_invalid_sequences() {
        const BYTES: [u8; 21] = [
            0x00, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xC1, 0xC2, 0xDF, 0xE0, 0xE1,
            0xED, 0xEF, 0xF0, 0xF1, 0xF4, 0xF5, 0xFF,
        ];
        for a in BYTES {
            assert_transcodes_as_std(&[a]);
            for b in BYTES {
                assert_transcodes_as_std(&[a, b]);
                for c in BYTES {
                    assert_transcodes_as_std(&[a, b, c]);
                    for d in BYTES {
                        assert_transcodes_as_std(&[a, b, c, d]);
                    }
                }
            }
        }
    }

    /// Each place of one unit, and of a pair, in and across blocks of 64.
    #[test]
    fn blocks_do_not_change_what_a_scan_finds() {
        for length in [1, 63, 64, 65, 200] {
            let ascii: Vec<u16> = (0..128).cycle().take(length).collect();
            assert_eq!(surrogates(&ascii).count(), 0);
            for index in 0..length {
                for unit in [0x7F, 0x80, 0x100, 0xD7FF, 0xD800, 0xDFFF, 0xE000] {
                    let mut units = ascii.clone();
                    units[index] = unit;
                    let found: Vec<_> = surrogates(&units).collect();
                    let expected = (0xD800..0xE000).contains(&unit);
                    assert_eq!(found, Vec::from_iter(expected.then_some((index, unit))));
                    assert_decodes_as_std(&units);
                    if let Some(next) = units.get_mut(index + 1) {
                        *next = 0xDC00;
                        assert_decodes_as_std(&units);
                    }
                }
            }
        }
    }

    fn assert_decodes_as_std(units: &[u16]) {
        let mut text = String::from("kept ");
        push_utf16_lossy(&mut text, units);
        assert_eq!(
            text,
            String::from("kept ") + &String::from_utf16_lossy(units)
        );
    }
}
