//! MATLAB character array model.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};

#[cfg(feature = "alloc")]
use crate::error::MatError;

/// MATLAB character array (string or character matrix).
///
/// A MATLAB character is one UTF-16 code unit. A character outside the Basic
/// Multilingual Plane is a surrogate pair, which takes two elements, as
/// `length` reports in MATLAB. `data` keeps the units themselves, so an
/// unpaired surrogate survives, and so does a pair in one row of a matrix,
/// whose halves are not adjacent in column-major order.
///
/// ## Invariants
///
/// - For a row vector string of `n` code units: `shape == [1, n]`.
/// - `shape` product == `data.len()`.
///
/// ## Example
///
/// ```
/// use consus_mat::MatCharArray;
///
/// let smile = MatCharArray::row_vector("\u{1F600}");
/// assert_eq!(smile.shape(), &[1, 2]);
/// assert_eq!(smile.data(), &[0xD83D, 0xDE00]);
/// assert_eq!(smile.to_string_lossy(), "\u{1F600}");
/// ```
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq)]
pub struct MatCharArray {
    /// MATLAB shape `[nrows, ncols, ...]`.
    pub shape: Vec<usize>,
    /// UTF-16 code units in MATLAB column-major order, one per element.
    pub data: Vec<u16>,
}

#[cfg(feature = "alloc")]
impl MatCharArray {
    /// Construct a character array after validating shape/data consistency.
    pub fn new(shape: Vec<usize>, data: Vec<u16>) -> Result<Self, MatError> {
        let expected = element_count(&shape);
        if expected != data.len() {
            return Err(MatError::ShapeError(alloc::format!(
                "char array element count {} != shape product {}",
                data.len(),
                expected
            )));
        }
        Ok(Self { shape, data })
    }

    /// Construct a row-vector MATLAB string with shape `[1, n]`, where `n` is
    /// the number of UTF-16 code units in `text`.
    pub fn row_vector(text: impl AsRef<str>) -> Self {
        let data: Vec<u16> = text.as_ref().encode_utf16().collect();
        Self {
            shape: vec![1, data.len()],
            data,
        }
    }

    /// Construct an array from UTF-8 text in column-major order, with U+FFFD for
    /// each invalid sequence.
    ///
    /// MATLAB counts UTF-16 code units in the shape. Writers that count
    /// characters, as scipy does for UTF-8 data, give a character outside the
    /// Basic Multilingual Plane one element. Its row then grows along the last
    /// dimension, and the other rows are padded with spaces, as MATLAB's
    /// `char` function pads rows of unequal length.
    pub(crate) fn from_utf8_lossy(mut shape: Vec<usize>, text: &[u8]) -> Result<Self, MatError> {
        let data = utf16_from_utf8(text)
            .unwrap_or_else(|| String::from_utf8_lossy(text).encode_utf16().collect());
        let expected = element_count(&shape);
        let characters = || data.iter().filter(|&&unit| !is_low_surrogate(unit)).count();
        if data.len() == expected || characters() != expected {
            return Self::new(shape, data);
        }
        let Some(columns) = shape.last_mut() else {
            return Self::new(shape, data);
        };
        // The text has a character, so no dimension is 0.
        let row_count = expected / *columns;
        let mut rows = vec![Vec::new(); row_count];
        let characters = char::decode_utf16(data).flatten();
        for (index, character) in characters.enumerate() {
            rows[index % row_count].extend_from_slice(character.encode_utf16(&mut [0; 2]));
        }
        *columns = rows.iter().map(Vec::len).max().unwrap_or(0);
        let data = (0..*columns)
            .flat_map(|column| {
                rows.iter()
                    .map(move |row| row.get(column).copied().unwrap_or(u16::from(b' ')))
            })
            .collect();
        Self::new(shape, data)
    }

    /// Total number of character elements, which is the number of code units.
    pub fn numel(&self) -> usize {
        element_count(&self.shape)
    }

    /// Borrow the MATLAB shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Borrow the UTF-16 code units in column-major order.
    pub fn data(&self) -> &[u16] {
        &self.data
    }

    /// Decode the characters in column-major order.
    ///
    /// For a row vector this is the text. Use [`Self::row_to_string_lossy`] for
    /// the rows of a character matrix. A surrogate pair, whose halves are
    /// neighbours in a row, decodes to one character at the place of the first.
    /// An unpaired surrogate decodes to U+FFFD.
    pub fn to_string_lossy(&self) -> String {
        let rows = self.shape.first().copied().unwrap_or(1);
        if rows == 1 {
            return string_from_utf16_lossy(&self.data);
        }
        let mut text = String::with_capacity(self.data.len());
        for (index, &unit) in self.data.iter().enumerate() {
            let before = index.checked_sub(rows).map(|before| self.data[before]);
            if is_low_surrogate(unit) && before.is_some_and(is_high_surrogate) {
                continue;
            }
            // Any unit but the first half of a pair decodes alone.
            let after = self.data.get(index + rows).copied();
            let pair = after.filter(|&after| is_high_surrogate(unit) && is_low_surrogate(after));
            text.extend(
                char::decode_utf16(core::iter::once(unit).chain(pair))
                    .map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER)),
            );
        }
        text
    }

    /// Decode row `row`, counted from 0, or return `None` past the last row.
    ///
    /// The row is MATLAB's `c(row + 1, :)`, padding included. An unpaired
    /// surrogate decodes to U+FFFD.
    pub fn row_to_string_lossy(&self, row: usize) -> Option<String> {
        let rows = self.shape.first().copied().unwrap_or(1);
        if row >= rows {
            return None;
        }
        let units = self.data.iter().skip(row).step_by(rows).copied();
        Some(
            char::decode_utf16(units)
                .map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER))
                .collect(),
        )
    }
}

#[cfg(feature = "alloc")]
fn element_count(shape: &[usize]) -> usize {
    // The product of no dimensions is 1, a scalar.
    shape.iter().product()
}

#[cfg(feature = "alloc")]
fn is_high_surrogate(unit: u16) -> bool {
    (0xD800..0xDC00).contains(&unit)
}

#[cfg(feature = "alloc")]
fn is_low_surrogate(unit: u16) -> bool {
    (0xDC00..0xE000).contains(&unit)
}

/// `String::from_utf16_lossy` with a path for ASCII that takes a fifth of the
/// time.
#[cfg(feature = "alloc")]
fn string_from_utf16_lossy(units: &[u16]) -> String {
    // The check vectorizes within a block and stops at the first that fails.
    let is_ascii = units
        .chunks(64)
        .all(|block| block.iter().fold(0, |bits, unit| bits | unit) < 0x80);
    if is_ascii && let Ok(text) = String::from_utf8(units.iter().map(|&unit| unit as u8).collect())
    {
        return text;
    }
    String::from_utf16_lossy(units)
}

/// Transcode UTF-8 to UTF-16, or return `None` when `text` is not valid UTF-8
/// (RFC 3629 section 4).
///
/// `str::from_utf8` followed by `str::encode_utf16` gives the same result in
/// two passes, and takes up to twice the time on text that mixes ASCII with
/// other characters.
#[cfg(feature = "alloc")]
fn utf16_from_utf8(text: &[u8]) -> Option<Vec<u16>> {
    if text.is_ascii() {
        return Some(text.iter().copied().map(u16::from).collect());
    }
    const ASCII_MASK: u64 = 0x8080_8080_8080_8080;
    let low_bits = |byte: u8| u16::from(byte & 0x3F);
    // No character takes more units than bytes.
    let mut units = Vec::with_capacity(text.len());
    let mut rest = text;
    loop {
        while let Some((block, after)) = rest.split_first_chunk::<8>()
            && u64::from_ne_bytes(*block) & ASCII_MASK == 0
        {
            units.extend(block.map(u16::from));
            rest = after;
        }
        match *rest {
            [] => break,
            [a @ 0x00..=0x7F, ref after @ ..] => {
                units.push(u16::from(a));
                rest = after;
            }
            [a @ 0xC2..=0xDF, b @ 0x80..=0xBF, ref after @ ..] => {
                units.push(u16::from(a & 0x1F) << 6 | low_bits(b));
                rest = after;
            }
            [
                a @ 0xE0..=0xEF,
                b @ 0x80..=0xBF,
                c @ 0x80..=0xBF,
                ref after @ ..,
            ] => {
                let unit = u16::from(a & 0x0F) << 12 | low_bits(b) << 6 | low_bits(c);
                // Longer than it need be, or half of a surrogate pair.
                if unit < 0x800 || is_high_surrogate(unit) || is_low_surrogate(unit) {
                    return None;
                }
                units.push(unit);
                rest = after;
            }
            [0xF0..=0xF4, _, _, _, ref after @ ..] => {
                let (character, _) = rest.split_at(4);
                let character = core::str::from_utf8(character).ok()?;
                units.extend(character.encode_utf16());
                rest = after;
            }
            _ => return None,
        }
    }
    units.shrink_to_fit();
    Some(units)
}

#[cfg(feature = "alloc")]
#[cfg(test)]
mod tests {
    use super::*;
    use consus_core::test_support::assert_rejects;

    /// UTF-16 of U+1F600 (RFC 2781 section 2.1).
    const SMILE: [u16; 2] = [0xD83D, 0xDE00];

    fn units(text: &str) -> Vec<u16> {
        text.encode_utf16().collect()
    }

    #[test]
    fn new_valid_char_array() {
        let ca = MatCharArray::new(vec![1, 5], units("hello")).unwrap();
        assert_eq!(ca.numel(), 5);
        assert_eq!(ca.shape(), &[1, 5]);
        assert_eq!(ca.data(), units("hello"));
        assert_eq!(ca.to_string_lossy(), "hello");
    }

    #[test]
    fn new_element_count_mismatch_returns_error() {
        let err = MatCharArray::new(vec![1, 3], units("hello"));
        assert_rejects(
            &err,
            "shape error: char array element count 5 != shape product 3",
        );
    }

    #[test]
    fn row_vector_sets_shape_1_n() {
        let ca = MatCharArray::row_vector("abc");
        assert_eq!(ca.shape(), &[1, 3]);
        assert_eq!(ca.to_string_lossy(), "abc");
    }

    #[test]
    fn row_vector_counts_code_units() {
        let ca = MatCharArray::row_vector("a\u{1F600}é");
        assert_eq!(ca.shape(), &[1, 4]);
        assert_eq!(ca.data(), [0x61, 0xD83D, 0xDE00, 0xE9]);
        assert_eq!(ca.to_string_lossy(), "a\u{1F600}é");
    }

    #[test]
    fn numel_empty_shape_returns_one() {
        let ca = MatCharArray::new(vec![], units("x")).unwrap();
        assert_eq!(ca.numel(), 1);
        assert_eq!(ca.row_to_string_lossy(0).as_deref(), Some("x"));
    }

    /// The path for ASCII works on blocks of 64 units.
    #[test]
    fn to_string_lossy_agrees_with_std_around_block_ends() {
        for length in [0, 1, 63, 64, 65, 200] {
            let ascii: Vec<u16> = (0..128).cycle().take(length).collect();
            let decode = |data: &[u16]| {
                let ca = MatCharArray::new(vec![1, data.len()], data.to_vec()).unwrap();
                assert_eq!(ca.to_string_lossy(), String::from_utf16_lossy(data));
            };
            decode(&ascii);
            for index in 0..length {
                for unit in [0x80, 0x100, 0xD83D] {
                    let mut data = ascii.clone();
                    data[index] = unit;
                    decode(&data);
                }
            }
        }
    }

    #[test]
    fn unpaired_surrogate_is_kept_in_the_data() {
        let ca = MatCharArray::new(vec![1, 3], vec![0x41, 0xD83D, 0x42]).unwrap();
        assert_eq!(ca.data(), [0x41, 0xD83D, 0x42]);
        assert_eq!(ca.to_string_lossy(), "A\u{FFFD}B");
    }

    /// The halves of a pair in a matrix row are `nrows` apart in the data.
    #[test]
    fn rows_of_a_matrix_decode_pairs_split_by_column_order() {
        let [high, low] = SMILE;
        let ca = MatCharArray::new(vec![2, 2], vec![high, 0x61, low, 0x62]).unwrap();
        assert_eq!(ca.row_to_string_lossy(0).as_deref(), Some("\u{1F600}"));
        assert_eq!(ca.row_to_string_lossy(1).as_deref(), Some("ab"));
        assert_eq!(ca.row_to_string_lossy(2), None);
        assert_eq!(ca.to_string_lossy(), "\u{1F600}ab");
    }

    /// In each row, a low surrogate belongs to the high one just before it.
    #[test]
    fn unpaired_surrogates_in_a_matrix_decode_alone() {
        let [high, low] = SMILE;
        // Rows: high high low, and low high 'a'.
        let units = vec![high, low, high, high, low, 0x61];
        let ca = MatCharArray::new(vec![2, 3], units).unwrap();
        assert_eq!(
            ca.row_to_string_lossy(0).as_deref(),
            Some("\u{FFFD}\u{1F600}")
        );
        assert_eq!(
            ca.row_to_string_lossy(1).as_deref(),
            Some("\u{FFFD}\u{FFFD}a")
        );
        assert_eq!(ca.to_string_lossy(), "\u{FFFD}\u{FFFD}\u{1F600}\u{FFFD}a");
    }

    #[test]
    fn column_vector_decodes_each_element_alone() {
        let ca = MatCharArray::new(vec![3, 1], units("abc")).unwrap();
        assert_eq!(ca.to_string_lossy(), "abc");
        assert_eq!(ca.row_to_string_lossy(2).as_deref(), Some("c"));
    }

    #[test]
    fn from_utf8_accepts_shapes_that_count_units_or_characters() {
        for shape in [vec![1, 2], vec![1, 1]] {
            let ca = MatCharArray::from_utf8_lossy(shape, "\u{1F600}".as_bytes()).unwrap();
            assert_eq!((ca.shape(), ca.data()), (&[1, 2][..], &SMILE[..]));
        }
        let err = MatCharArray::from_utf8_lossy(vec![1, 3], "\u{1F600}".as_bytes());
        assert_rejects(
            &err,
            "shape error: char array element count 2 != shape product 3",
        );
    }

    #[test]
    fn from_utf8_replaces_invalid_sequences() {
        let ca = MatCharArray::from_utf8_lossy(vec![1, 3], b"a\xFFb").unwrap();
        assert_eq!(ca.to_string_lossy(), "a\u{FFFD}b");
    }

    fn assert_transcodes_as_std(text: &[u8]) {
        let expected = core::str::from_utf8(text).ok();
        assert_eq!(utf16_from_utf8(text), expected.map(units), "{text:02X?}");
    }

    #[test]
    fn utf16_from_utf8_agrees_with_std_on_every_character() {
        for character in '\0'..=char::MAX {
            assert_transcodes_as_std(character.encode_utf8(&mut [0; 4]).as_bytes());
        }
        for prefix in 0..10 {
            let text = "a".repeat(prefix) + "é😀終 and ASCII after";
            assert_transcodes_as_std(text.as_bytes());
        }
    }

    /// Every sequence of up to four bytes from both ends of each range in the
    /// table of RFC 3629 section 4 and Unicode table 3-7.
    #[test]
    fn utf16_from_utf8_agrees_with_std_on_invalid_sequences() {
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

    /// `['😀a'; 'bc']` counted in characters is 2x2; in code units, 2x3.
    #[test]
    fn from_utf8_pads_the_rows_beside_a_widened_one() {
        let ca = MatCharArray::from_utf8_lossy(vec![2, 2], "\u{1F600}bac".as_bytes()).unwrap();
        assert_eq!(ca.shape(), &[2, 3]);
        assert_eq!(ca.row_to_string_lossy(0).as_deref(), Some("\u{1F600}a"));
        assert_eq!(ca.row_to_string_lossy(1).as_deref(), Some("bc "));
    }
}
