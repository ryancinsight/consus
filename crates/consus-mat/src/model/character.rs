//! MATLAB character array model.

#[cfg(feature = "alloc")]
use alloc::{string::String, vec, vec::Vec};

#[cfg(feature = "alloc")]
use consus_core::ParseBudget;

#[cfg(feature = "alloc")]
use crate::error::MatError;
#[cfg(feature = "alloc")]
use crate::text::{
    count_utf8, extend_by_character, is_high_surrogate, is_low_surrogate, push_utf16_lossy,
    surrogates, transcode_utf8,
};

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
    /// `char` function pads rows of unequal length. The padded matrix counts
    /// against `budget`.
    pub(crate) fn from_utf8_lossy(
        shape: Vec<usize>,
        text: &[u8],
        budget: &ParseBudget,
    ) -> Result<Self, MatError> {
        if let Some(array) = Self::from_utf8(shape.clone(), text, budget)? {
            return Ok(array);
        }
        let text = String::from_utf8_lossy(text);
        Self::from_utf8(shape, text.as_bytes(), budget)?
            .ok_or_else(|| MatError::InvalidFormat(String::from("char data is not valid UTF-8")))
    }

    /// The array of `text`, or `None` when `text` is not valid UTF-8.
    fn from_utf8(
        mut shape: Vec<usize>,
        text: &[u8],
        budget: &ParseBudget,
    ) -> Result<Option<Self>, MatError> {
        if text.is_ascii() {
            let data = text.iter().copied().map(u16::from).collect();
            return Self::new(shape, data).map(Some);
        }
        let (characters, pairs) = count_utf8(text);
        let counts_characters = pairs > 0 && characters == element_count(&shape);
        if counts_characters && let Some(columns) = shape.last_mut() {
            // The text has a character, so no dimension is 0.
            let rows = characters / *columns;
            if rows > 1 {
                return Self::widen(shape, rows, text, pairs, budget);
            }
            *columns = characters + pairs;
        }
        // Valid text has no more units than bytes.
        let mut data = vec![0; (characters + pairs).min(text.len())];
        let put_pair = |data: &mut [u16], at: usize, pair: [u16; 2]| {
            data[at..at + 2].copy_from_slice(&pair);
            2
        };
        if transcode_utf8(text, &mut data, put_pair).is_none() {
            return Ok(None);
        }
        Self::new(shape, data).map(Some)
    }

    /// The matrix of `text`, whose shape counts characters, with a column for
    /// each code unit of its longest row.
    ///
    /// The work is done in the buffer of the result. Beside it there are at most
    /// two numbers for each row and a unit for each pair.
    fn widen(
        mut shape: Vec<usize>,
        rows: usize,
        text: &[u8],
        pairs: usize,
        budget: &ParseBudget,
    ) -> Result<Option<Self>, MatError> {
        const WHAT: &str = "MAT char matrix padded for surrogate pairs";
        let Some(columns) = shape.last_mut() else {
            return Ok(None);
        };
        let checked_length = |columns: usize| {
            let length = rows.checked_mul(columns);
            let bytes = length.and_then(|length| length.checked_mul(size_of::<u16>()));
            budget.checked_bytes(bytes.ok_or(consus_core::Error::Overflow)? as u64, WHAT)?;
            length.ok_or(consus_core::Error::Overflow)
        };

        // One element for each character, with only the high half of a pair. At
        // least one row has a pair, so the result has one more column or more.
        // `row_pairs`, and later `moving`, take no more bytes than that.
        let mut data = vec![0; checked_length(*columns + 1)?];
        let mut row_pairs = vec![0u32; rows];
        let mut widest = 0;
        let mut column_start = 0;
        let mut lows = Vec::with_capacity(pairs.min(text.len() / 4));
        let put_pair = |data: &mut [u16], at: usize, [high, low]: [u16; 2]| {
            data[at] = high;
            lows.push(low);
            // `at` only grows, so this finds its row without a division.
            while at - column_start >= rows {
                column_start += rows;
            }
            let pairs = &mut row_pairs[at - column_start];
            *pairs += 1;
            widest = widest.max(*pairs as usize);
            1
        };
        if transcode_utf8(text, &mut data, put_pair).is_none() {
            return Ok(None);
        }
        data.resize(checked_length(*columns + widest)?, 0);
        data[rows * *columns..].fill(u16::from(b' '));

        // Move the characters after a pair to the right, last one first, so that
        // none lands on one that has not moved. `row_pairs` counts the pairs to
        // the left of the current column.
        let mut moving: Vec<u32> = Vec::with_capacity(lows.len().min(rows));
        let numbered = (0..).zip(&row_pairs);
        moving.extend(numbered.filter_map(|(row, &pairs)| (pairs > 0).then_some(row)));
        for column in (0..*columns).rev() {
            if lows.is_empty() {
                break;
            }
            for row in moving.iter().rev().map(|&row| row as usize) {
                let unit = data[row + rows * column];
                let mut low = None;
                if is_high_surrogate(unit) {
                    row_pairs[row] -= 1;
                    low = lows.pop();
                }
                let target = row + rows * (column + row_pairs[row] as usize);
                data[target] = unit;
                if let Some(low) = low {
                    data[target + rows] = low;
                }
            }
        }
        *columns += widest;
        Self::new(shape, data).map(Some)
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

    /// Decode the characters in column-major order: the first character of each
    /// row, then the second of each, and so on.
    ///
    /// For a row vector this is the text. Use [`Self::row_to_string_lossy`] for
    /// the rows of a character matrix.
    ///
    /// The halves of a surrogate pair are neighbours in a row, and a row runs
    /// along the second dimension, as in MATLAB. In an array of three or more
    /// dimensions it may run along a later one, as in the arrays of strings that
    /// scipy writes. It is the dimension that leaves the fewest surrogates
    /// unpaired: at most one leaves none, and the second wins a tie. An unpaired
    /// surrogate decodes to U+FFFD.
    pub fn to_string_lossy(&self) -> String {
        let mut text = String::with_capacity(self.data.len());
        if surrogates(&self.data).next().is_none() {
            // Each unit is a character, so the order needs no shape.
            push_utf16_lossy(&mut text, &self.data);
            return text;
        }
        let (stride, length) = self.row_stride_and_length();
        if stride == 1 && length == self.data.len() {
            push_utf16_lossy(&mut text, &self.data);
            return text;
        }
        let mut units = Vec::with_capacity(self.data.len());
        for page in self.data.chunks(stride.saturating_mul(length).max(1)) {
            extend_by_character(&mut units, page, stride);
        }
        push_utf16_lossy(&mut text, &units);
        text
    }

    /// Decode row `row`, counted from 0, or return `None` past the last row.
    ///
    /// The row is MATLAB's `c(row + 1, :)`, padding included. An unpaired
    /// surrogate decodes to U+FFFD. In an array of three or more dimensions this
    /// is every character with that first index, in the order of
    /// [`Self::to_string_lossy`].
    pub fn row_to_string_lossy(&self, row: usize) -> Option<String> {
        let rows = self.shape.first().copied().unwrap_or(1);
        if row >= rows {
            return None;
        }
        let mut shape = self.shape.clone();
        if let Some(first) = shape.first_mut() {
            *first = 1;
        }
        let data = self.data.iter().skip(row).step_by(rows).copied().collect();
        Some(Self { shape, data }.to_string_lossy())
    }

    /// Distance between neighbours in a row of text, and the length of the row.
    fn row_stride_and_length(&self) -> (usize, usize) {
        let mut stride = self.shape.first().copied().unwrap_or(1).max(1);
        let mut candidates = Vec::new();
        for &length in self.shape.iter().skip(1) {
            if length > 1 {
                candidates.push((stride, length));
            }
            stride = stride.saturating_mul(length.max(1));
        }
        match candidates[..] {
            [] => (self.data.len().max(1), 1),
            [only] => only,
            _ => candidates
                .iter()
                .copied()
                .min_by_key(|&(stride, length)| self.unpaired_surrogates(stride, length))
                .unwrap_or((1, 1)),
        }
    }

    /// Surrogates that are not half of a pair along rows of this stride and
    /// length.
    fn unpaired_surrogates(&self, stride: usize, length: usize) -> usize {
        surrogates(&self.data)
            .filter(|&(index, unit)| {
                let column = index / stride % length;
                let paired = if is_high_surrogate(unit) {
                    let next = self.data.get(index.saturating_add(stride)).copied();
                    column + 1 < length && next.is_some_and(is_low_surrogate)
                } else {
                    column > 0 && is_high_surrogate(self.data[index - stride])
                };
                !paired
            })
            .count()
    }
}

#[cfg(feature = "alloc")]
fn element_count(shape: &[usize]) -> usize {
    // The product of no dimensions is 1, a scalar.
    shape.iter().product()
}

#[cfg(feature = "alloc")]
#[cfg(test)]
mod tests {
    use super::*;
    use consus_core::test_support::assert_rejects;

    /// UTF-16 of U+1F600 (RFC 2781 section 2.1).
    const SMILE: [u16; 2] = [0xD83D, 0xDE00];
    const BUDGET: ParseBudget = ParseBudget::DEFAULT;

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

    /// MATLAB's `cat(3, ['a' '😀'], ['b' '😀'])` has its rows along the second
    /// dimension. The strings `a😀` and `b😀` from scipy have them along the third.
    #[test]
    fn rows_run_along_the_dimension_that_pairs_every_surrogate() {
        let [high, low] = SMILE;
        let matlab = vec![0x61, high, low, 0x62, high, low];
        let ca = MatCharArray::new(vec![1, 3, 2], matlab).unwrap();
        assert_eq!(ca.to_string_lossy(), "a\u{1F600}b\u{1F600}");
        let scipy = vec![0x61, 0x62, high, high, low, low];
        let ca = MatCharArray::new(vec![1, 2, 3], scipy).unwrap();
        assert_eq!(ca.to_string_lossy(), "ab\u{1F600}\u{1F600}");
        assert_eq!(ca.row_to_string_lossy(0), Some(ca.to_string_lossy()));
    }

    /// Text in a shape that counts characters, against rows encoded one by one.
    #[test]
    fn widened_rows_equal_the_rows_encoded_alone() {
        let alphabet = ['a', 'é', '終', '\u{1F600}', '\u{10FFFF}'];
        let mut state = 1u32;
        for (rows, columns) in (1..49).map(|size| (size / 7 + 1, size % 7 + 1)) {
            for sparse in [1, 2, 9] {
                let mut lines = vec![String::new(); rows];
                let mut text = String::new();
                for index in 0..rows * columns {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let random = (state >> 16) as usize;
                    let pick = if random.is_multiple_of(sparse) {
                        random / 9 % 5
                    } else {
                        0
                    };
                    lines[index % rows].push(alphabet[pick]);
                    text.push(alphabet[pick]);
                }
                let shape = vec![rows, columns];
                let ca = MatCharArray::from_utf8_lossy(shape, text.as_bytes(), &BUDGET).unwrap();
                let width = lines.iter().map(|line| units(line).len()).max().unwrap();
                assert_eq!(ca.shape(), &[rows, width], "{lines:?}");
                let mut padding = 0;
                for (row, line) in lines.iter().enumerate() {
                    let spaces = width - units(line).len();
                    padding += spaces;
                    let expected = line.clone() + &" ".repeat(spaces);
                    assert_eq!(ca.row_to_string_lossy(row), Some(expected));
                }
                assert_eq!(ca.to_string_lossy(), text + &" ".repeat(padding));
            }
        }
    }

    #[test]
    fn widened_matrix_counts_against_the_budget() {
        // 4 rows of 2 characters widen to 4 rows of 3 units: 24 bytes.
        let text = "\u{1F600}abcdefg";
        let load = |bytes| {
            let budget = ParseBudget::new(bytes, 100, 4);
            MatCharArray::from_utf8_lossy(vec![4, 2], text.as_bytes(), &budget)
        };
        assert_eq!(load(24).unwrap().shape(), &[4, 3]);
        let error = load(23).expect_err("one byte too few").to_string();
        assert!(error.contains("padded for surrogate pairs"), "{error}");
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
            let ca = MatCharArray::from_utf8_lossy(shape, "\u{1F600}".as_bytes(), &BUDGET).unwrap();
            assert_eq!((ca.shape(), ca.data()), (&[1, 2][..], &SMILE[..]));
        }
        let err = MatCharArray::from_utf8_lossy(vec![1, 3], "\u{1F600}".as_bytes(), &BUDGET);
        assert_rejects(
            &err,
            "shape error: char array element count 2 != shape product 3",
        );
    }

    #[test]
    fn from_utf8_replaces_invalid_sequences() {
        let ca = MatCharArray::from_utf8_lossy(vec![1, 3], b"a\xFFb", &BUDGET).unwrap();
        assert_eq!(ca.to_string_lossy(), "a\u{FFFD}b");
    }

    /// `['😀a'; 'bc']` counted in characters is 2x2; in code units, 2x3.
    #[test]
    fn from_utf8_pads_the_rows_beside_a_widened_one() {
        let ca =
            MatCharArray::from_utf8_lossy(vec![2, 2], "\u{1F600}bac".as_bytes(), &BUDGET).unwrap();
        assert_eq!(ca.shape(), &[2, 3]);
        assert_eq!(ca.row_to_string_lossy(0).as_deref(), Some("\u{1F600}a"));
        assert_eq!(ca.row_to_string_lossy(1).as_deref(), Some("bc "));
    }
}
