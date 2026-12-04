//! Integer to IEEE 754 float conversion, the one place `u64` magnitudes become
//! binary32 and binary64 values: built from the integer's bits, with no `as`
//! cast and no text round trip.

/// A float built from a sign and a `u64` magnitude.
pub trait FromSignMagnitude: Sized {
    /// `-magnitude` when `negative`, else `magnitude`, rounded to nearest with
    /// ties to even (IEEE 754-2019 section 4.3.1). A zero magnitude is positive
    /// zero. Every `u64` is below the largest finite value of both formats.
    ///
    /// # Examples
    ///
    /// ```
    /// use consus_core::numeric::FromSignMagnitude;
    ///
    /// assert_eq!(f32::from_sign_magnitude(true, 3), -3.0);
    /// // 2^24 + 1 is half way between two binary32 values; the even one wins.
    /// assert_eq!(f32::from_sign_magnitude(false, (1 << 24) + 1), 16_777_216.0);
    /// ```
    fn from_sign_magnitude(negative: bool, magnitude: u64) -> Self;
}

impl FromSignMagnitude for f32 {
    fn from_sign_magnitude(negative: bool, magnitude: u64) -> Self {
        f32::from_bits(
            u32::try_from(encode::<8, 23>(negative, magnitude))
                .expect("invariant: a binary32 pattern has 32 bits"),
        )
    }
}

impl FromSignMagnitude for f64 {
    fn from_sign_magnitude(negative: bool, magnitude: u64) -> Self {
        f64::from_bits(encode::<11, 52>(negative, magnitude))
    }
}

/// Bit pattern of the integer in the binary format with `EXPONENT` exponent
/// bits and `FRACTION` fraction bits. An integer is never subnormal, and a
/// `u64` never reaches the format's all-ones exponent.
fn encode<const EXPONENT: u32, const FRACTION: u32>(negative: bool, magnitude: u64) -> u64 {
    if magnitude == 0 {
        return 0;
    }
    let mut top = u64::BITS - 1 - magnitude.leading_zeros();
    let mut significand = if top <= FRACTION {
        magnitude << (FRACTION - top)
    } else {
        let dropped = top - FRACTION;
        let kept = magnitude >> dropped;
        let remainder = magnitude & ((1 << dropped) - 1);
        let half = 1 << (dropped - 1);
        if remainder > half || (remainder == half && kept & 1 == 1) {
            kept + 1
        } else {
            kept
        }
    };
    if significand >> FRACTION > 1 {
        significand >>= 1;
        top += 1;
    }
    let bias = (1u64 << (EXPONENT - 1)) - 1;
    (u64::from(negative) << (EXPONENT + FRACTION))
        | ((u64::from(top) + bias) << FRACTION)
        | (significand & ((1 << FRACTION) - 1))
}

#[cfg(test)]
mod tests {
    use super::FromSignMagnitude;
    use core::fmt::Debug;
    use core::str::FromStr;

    /// Magnitudes at every binade edge and at the half-way points where a
    /// format with `fraction_bits` fraction bits rounds.
    fn rounding_cases(fraction_bits: u32) -> Vec<u64> {
        let mut cases = vec![0, 1, 2, 3, u64::MAX, u64::MAX - 1];
        for top in 1..u64::BITS {
            let base = 1u64 << top;
            cases.extend([base - 1, base, base + 1]);
            if let Some(exponent) = top.checked_sub(fraction_bits + 1) {
                for tie in [base + (1 << exponent), base + 3 * (1 << exponent)] {
                    cases.extend([tie - 1, tie, tie + 1]);
                }
            }
        }
        cases
    }

    /// Compares each case with the correctly rounded decimal parse of its text.
    fn assert_matches_decimal_parse<T: FromSignMagnitude + FromStr>(
        fraction_bits: u32,
        bits: impl Fn(T) -> u64,
    ) where
        T::Err: Debug,
    {
        for magnitude in rounding_cases(fraction_bits) {
            for (negative, sign) in [(false, ""), (true, "-")] {
                let parsed: T = format!("{sign}{magnitude}").parse().unwrap();
                // A zero magnitude is positive zero whatever the sign.
                let expected = if magnitude == 0 { 0 } else { bits(parsed) };
                let actual = bits(T::from_sign_magnitude(negative, magnitude));
                assert_eq!(actual, expected, "{sign}{magnitude}");
            }
        }
    }

    #[test]
    fn binary32_matches_the_decimal_parse() {
        assert_matches_decimal_parse::<f32>(23, |value| u64::from(value.to_bits()));
    }

    #[test]
    fn binary64_matches_the_decimal_parse() {
        assert_matches_decimal_parse::<f64>(52, f64::to_bits);
    }
}
