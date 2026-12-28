//! Bit shuffle of the elements of a Blosc block.
//!
//! For `n` elements, a multiple of 8, there is a row of `n / 8` bytes for each bit of
//! an element, from the lowest bit of its first byte on. Bit `k` of byte `g` in a row
//! is that of element `8 * g + k`.

use super::traits::FilterDirection as Direction;

/// Put the bits with the same position in an element of `typesize` bytes together.
///
/// If the number of whole elements is not a multiple of 8, `output` is `data`, as in
/// C-Blosc. Otherwise, the bytes after the last whole element are copied.
pub(crate) fn bit_shuffle(typesize: usize, data: &[u8], output: &mut [u8]) {
    each_width(typesize, data, output, Direction::Forward);
}

/// The inverse of [`bit_shuffle`].
pub(crate) fn bit_unshuffle(typesize: usize, data: &[u8], output: &mut [u8]) {
    each_width(typesize, data, output, Direction::Reverse);
}

/// Run a kernel. With a constant width, the compiler drops most bounds checks.
fn each_width(typesize: usize, data: &[u8], output: &mut [u8], direction: Direction) {
    let Some((rows, whole)) = rows(typesize, data.len()) else {
        output.copy_from_slice(data);
        return;
    };
    let (data, rest) = data.split_at(whole);
    let (output, output_rest) = output.split_at_mut(whole);
    output_rest.copy_from_slice(rest);
    match direction {
        Direction::Forward => match typesize {
            1 => forward(1, rows, data, output),
            2 => forward(2, rows, data, output),
            4 => forward(4, rows, data, output),
            8 => forward(8, rows, data, output),
            _ => forward(typesize, rows, data, output),
        },
        Direction::Reverse => match typesize {
            1 => reverse(1, rows, data, output),
            2 => reverse(2, rows, data, output),
            4 => reverse(4, rows, data, output),
            8 => reverse(8, rows, data, output),
            _ => reverse(typesize, rows, data, output),
        },
    }
}

#[inline(always)]
fn forward(typesize: usize, rows: usize, data: &[u8], output: &mut [u8]) {
    for (byte, planes) in output.chunks_exact_mut(8 * rows).enumerate() {
        let mut planes = planes.chunks_exact_mut(rows);
        let mut planes: [&mut [u8]; 8] =
            core::array::from_fn(|_| planes.next().unwrap_or_default());
        for (group, elements) in data.chunks_exact(8 * typesize).enumerate() {
            let column = core::array::from_fn(|element| elements[element * typesize + byte]);
            let bits = transpose(u64::from_le_bytes(column)).to_le_bytes();
            for (plane, value) in planes.iter_mut().zip(bits) {
                plane[group] = value;
            }
        }
    }
}

#[inline(always)]
fn reverse(typesize: usize, rows: usize, data: &[u8], output: &mut [u8]) {
    for (byte, planes) in data.chunks_exact(8 * rows).enumerate() {
        let planes: [&[u8]; 8] = core::array::from_fn(|bit| &planes[bit * rows..][..rows]);
        for (group, elements) in output.chunks_exact_mut(8 * typesize).enumerate() {
            let bits = core::array::from_fn(|bit| planes[bit][group]);
            let column = transpose(u64::from_le_bytes(bits)).to_le_bytes();
            for (element, value) in column.into_iter().enumerate() {
                elements[element * typesize + byte] = value;
            }
        }
    }
}

/// The bytes of a row, and those of the whole elements. `None` if there is no
/// multiple of 8 elements.
fn rows(typesize: usize, length: usize) -> Option<(usize, usize)> {
    let elements = length / typesize;
    (elements > 0 && elements.is_multiple_of(8)).then_some((elements / 8, elements * typesize))
}

/// Exchange bit `i` of byte `j` with bit `j` of byte `i`, for all of them.
fn transpose(mut bits: u64) -> u64 {
    for (shift, mask) in [
        (7, 0x00AA_00AA_00AA_00AA),
        (14, 0x0000_CCCC_0000_CCCC),
        (28, 0x0000_0000_F0F0_F0F0),
    ] {
        let changed = (bits ^ (bits >> shift)) & mask;
        bits ^= changed ^ (changed << shift);
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, one bit at a time.
    fn by_definition(typesize: usize, data: &[u8]) -> Vec<u8> {
        let elements = data.len() / typesize;
        let mut output = vec![0; elements * typesize];
        for (at, byte) in data[..elements * typesize].iter().enumerate() {
            let (element, position) = (at / typesize, at % typesize);
            for bit in 0..8 {
                let row = (8 * position + bit) * (elements / 8);
                output[row + element / 8] |= (byte >> bit & 1) << (element % 8);
            }
        }
        output.extend_from_slice(&data[elements * typesize..]);
        output
    }

    #[test]
    fn it_is_its_definition_and_has_an_inverse() {
        for typesize in [1, 2, 3, 4, 8, 16, 17] {
            for length in [8 * typesize, 40 * typesize, 40 * typesize + typesize - 1] {
                let data: Vec<u8> = (0..length).map(|i| ((i * i * 31) >> 3) as u8).collect();
                let mut shuffled = vec![0; length];
                bit_shuffle(typesize, &data, &mut shuffled);
                assert_eq!(shuffled, by_definition(typesize, &data), "{typesize}");
                let mut output = vec![0; length];
                bit_unshuffle(typesize, &shuffled, &mut output);
                assert_eq!(output, data, "{typesize}");
            }
        }
    }

    #[test]
    fn other_numbers_of_elements_are_copied() {
        for length in [0, 3, 36, 63] {
            let data: Vec<u8> = (0..length).collect();
            let mut output = vec![0; data.len()];
            bit_shuffle(4, &data, &mut output);
            assert_eq!(output, data);
            bit_unshuffle(4, &data, &mut output);
            assert_eq!(output, data);
        }
    }
}
