//! Decoder of `blosclz`, the FastLZ derivative of C-Blosc.
//!
//! A stream is a sequence of runs. The first byte of a run says what it is:
//!
//! - below 32, `n + 1` literal bytes follow. The first run is always one of these, and
//!   only the lower five bits of its byte count.
//! - otherwise, a match. The upper three bits are the length less 2, and 7 of them is
//!   followed by bytes to add, up to the first that is not 255. The lower five bits are
//!   the upper part of the distance less 1, and the next byte is the lower part. If all
//!   thirteen bits are set, a big-endian `u16` follows, to add to the distance.

/// The largest distance less 1 of the short form.
const SHORT_DISTANCE: usize = 0x1FFF;

/// Decode `input`, which has to fill `output`. `None` if it is malformed.
pub(super) fn decode(input: &[u8], output: &mut [u8]) -> Option<()> {
    let mut input = input.iter();
    let mut next = || input.next().map(|byte| usize::from(*byte));
    let mut control = next()? & 31;
    let mut at = 0;
    loop {
        if control < 32 {
            let literals = control + 1;
            let (run, rest) = input.as_slice().split_at_checked(literals)?;
            output.get_mut(at..at + literals)?.copy_from_slice(run);
            at += literals;
            input = rest.iter();
        } else {
            let mut length = (control >> 5) + 2;
            if length == 9 {
                loop {
                    let more = usize::from(*input.next()?);
                    length += more;
                    if more != 255 {
                        break;
                    }
                }
            }
            let mut distance = ((control & 31) << 8) + usize::from(*input.next()?);
            if distance == SHORT_DISTANCE {
                distance += (usize::from(*input.next()?) << 8) + usize::from(*input.next()?);
            }
            copy_match(output, at, distance + 1, length)?;
            at += length;
        }
        match input.next() {
            Some(byte) => control = usize::from(*byte),
            None => return (at == output.len()).then_some(()),
        }
    }
}

/// Repeat the `distance` bytes before `at` for `length` bytes.
fn copy_match(output: &mut [u8], at: usize, distance: usize, length: usize) -> Option<()> {
    let start = at.checked_sub(distance)?;
    if length > output.len() - at {
        return None;
    }
    if distance == 1 {
        let byte = output[start];
        output[at..at + length].fill(byte);
        return Some(());
    }
    // What is copied is a whole number of periods until the last step, so each one can
    // copy all that there is.
    let mut done = 0;
    while done < length {
        let part = (distance + done).min(length - done);
        output.copy_within(start..start + part, at + done);
        done += part;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoded(input: &[u8], size: usize) -> Option<Vec<u8>> {
        let mut output = vec![0; size];
        decode(input, &mut output).map(|()| output)
    }

    #[test]
    fn literals_and_matches() {
        assert_eq!(decoded(&[2, 7, 8, 9], 3).unwrap(), [7, 8, 9]);
        // The upper bits of the first byte do not count.
        assert_eq!(decoded(&[0xE2, 7, 8, 9], 3).unwrap(), [7, 8, 9]);
        // Three bytes at a distance of two, which overlap.
        assert_eq!(decoded(&[1, 1, 2, 1 << 5, 1], 5).unwrap(), [1, 2, 1, 2, 1]);
        // 9 + 255 + 1 bytes at a distance of one.
        assert_eq!(decoded(&[0, 5, 7 << 5, 255, 1, 0], 266).unwrap(), [5; 266]);
    }

    #[test]
    fn a_far_match() {
        let mut data: Vec<u8> = (0..10_000_u32).map(|i| ((i * i) >> 7) as u8).collect();
        let mut stream = Vec::new();
        for run in data.chunks(32) {
            stream.push(run.len() as u8 - 1);
            stream.extend_from_slice(run);
        }
        let more = (9_000 - 1 - SHORT_DISTANCE) as u16;
        stream.extend_from_slice(&[(2 << 5) | 31, 255]);
        stream.extend_from_slice(&more.to_be_bytes());
        data.extend_from_within(1_000..1_004);
        assert_eq!(decoded(&stream, data.len()).unwrap(), data);
    }

    #[test]
    fn malformed_streams() {
        for (stream, size) in [
            (&[][..], 0),
            (&[2, 7, 8], 3),             // literals that are cut off
            (&[2, 7, 8, 9], 2),          // more than there is room for
            (&[2, 7, 8, 9], 4),          // less than there has to be
            (&[0, 7, 1 << 5, 1], 4),     // a match before the start
            (&[0, 7, 1 << 5], 4),        // no distance
            (&[0, 7, 7 << 5, 255], 300), // no end of the length
            (&[0, 7, 1 << 5, 0], 3),     // a match past the end
            (&[0, 7, 0x3F, 255, 0], 4),  // no far distance
        ] {
            assert_eq!(decoded(stream, size), None, "{stream:?}");
        }
    }
}
