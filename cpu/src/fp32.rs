//! Integer-only IEEE 754 binary32 multiply for the original Rust CPU.
//!
//! `mul_s` takes two raw binary32 words and returns the raw word of their
//! product rounded to nearest, ties to even. It uses only integer
//! operations, so the result is the same on every host and in Wasm.
//!
//! Scope is deliberately narrow. Only normal finite numbers and signed
//! zeros are accepted. Everything else returns `None` so the caller can
//! decide what to do:
//!
//! - either operand is NaN, infinity or subnormal;
//! - the rounded product overflows the largest finite value;
//! - the exact product of two nonzero operands is below the minimum
//!   normal (2^-126), even when rounding would carry it up to 2^-126.
//!
//! A zero operand times a normal (or zero) operand gives a zero whose
//! sign is the XOR of the operand signs. No exception flags, FCSR state
//! or VR4300-specific behaviour is modelled or claimed.

const SIGN_MASK: u32 = 0x8000_0000;
const EXP_MASK: u32 = 0xFF;
const FRAC_MASK: u32 = 0x007F_FFFF;
const HIDDEN_BIT: u32 = 0x0080_0000;

/// Multiply two raw binary32 words; see the module docs for which inputs
/// and results are refused with `None`.
pub fn mul_s(left: u32, right: u32) -> Option<u32> {
    let sign = (left ^ right) & SIGN_MASK;
    let (left_exp, left_frac) = ((left >> 23) & EXP_MASK, left & FRAC_MASK);
    let (right_exp, right_frac) = ((right >> 23) & EXP_MASK, right & FRAC_MASK);

    // NaN or infinity.
    if left_exp == EXP_MASK || right_exp == EXP_MASK {
        return None;
    }
    // Subnormal.
    if (left_exp == 0 && left_frac != 0) || (right_exp == 0 && right_frac != 0) {
        return None;
    }
    // Signed zero.
    if left_exp == 0 || right_exp == 0 {
        return Some(sign);
    }

    // Both normal: 24-bit significands, product in [2^46, 2^48).
    let product = u64::from(left_frac | HIDDEN_BIT) * u64::from(right_frac | HIDDEN_BIT);
    // value = product * 2^(left_exp + right_exp - 300)
    let (shift, mut biased) = if product >> 47 != 0 {
        (24u32, i32::try_from(left_exp + right_exp).ok()? - 126)
    } else {
        (23u32, i32::try_from(left_exp + right_exp).ok()? - 127)
    };
    // Exact product below the minimum normal.
    if biased <= 0 {
        return None;
    }

    let mut significand = product >> shift;
    let remainder = product & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if remainder > half || (remainder == half && significand & 1 == 1) {
        significand += 1;
        if significand == 1u64 << 24 {
            significand >>= 1;
            biased += 1;
        }
    }
    if biased >= EXP_MASK as i32 {
        return None;
    }
    let frac = u32::try_from(significand).ok()? & FRAC_MASK;
    Some(sign | (biased as u32) << 23 | frac)
}

#[cfg(test)]
mod tests {
    use super::mul_s;

    /// Independent oracle: the host's f64 multiply of two f32 values is exact
    /// (48-bit product, in range), and its single rounding to f32 is
    /// round-to-nearest-even. Classification follows the module contract.
    fn oracle(left: u32, right: u32) -> Option<u32> {
        let (a, b) = (f32::from_bits(left), f32::from_bits(right));
        if !a.is_finite() || !b.is_finite() || a.is_subnormal() || b.is_subnormal() {
            return None;
        }
        let exact = f64::from(a) * f64::from(b);
        if exact != 0.0 && exact.abs() < f64::from(f32::MIN_POSITIVE) {
            return None;
        }
        let rounded = exact as f32;
        assert_eq!(
            rounded.to_bits(),
            (a * b).to_bits(),
            "host f32 vs f64 rounding"
        );
        if rounded.is_infinite() {
            return None;
        }
        Some(rounded.to_bits())
    }

    #[test]
    fn edges() {
        let one = 1.0f32.to_bits();
        assert_eq!(mul_s(one, one), Some(one));
        assert_eq!(
            mul_s(2.0f32.to_bits(), 3.0f32.to_bits()),
            Some(6.0f32.to_bits())
        );
        assert_eq!(
            mul_s((-2.0f32).to_bits(), 3.0f32.to_bits()),
            Some((-6.0f32).to_bits())
        );
        // Signed zeros.
        assert_eq!(mul_s(0, 5.0f32.to_bits()), Some(0));
        assert_eq!(mul_s(0x8000_0000, 5.0f32.to_bits()), Some(0x8000_0000));
        assert_eq!(mul_s(0, (-5.0f32).to_bits()), Some(0x8000_0000));
        assert_eq!(mul_s(0x8000_0000, 0x8000_0000), Some(0));
        assert_eq!(mul_s(0, 0x8000_0000), Some(0x8000_0000));
        assert_eq!(mul_s(0, f32::MAX.to_bits()), Some(0));
        // Refused inputs.
        assert_eq!(mul_s(f32::NAN.to_bits(), one), None);
        assert_eq!(mul_s(one, 0x7FC0_0001), None);
        assert_eq!(mul_s(f32::INFINITY.to_bits(), one), None);
        assert_eq!(mul_s(0, f32::INFINITY.to_bits()), None);
        assert_eq!(mul_s(0x0000_0001, one), None);
        assert_eq!(mul_s(0, 0x8000_0001), None);
        // Range limits.
        assert_eq!(mul_s(f32::MAX.to_bits(), one), Some(f32::MAX.to_bits()));
        assert_eq!(mul_s(f32::MAX.to_bits(), 2.0f32.to_bits()), None);
        let min = f32::MIN_POSITIVE.to_bits();
        assert_eq!(mul_s(min, one), Some(min));
        assert_eq!(mul_s(min, 0.5f32.to_bits()), None);
        assert_eq!(mul_s(0x3F80_0001, 0x3F7F_FFFF), Some(one)); // carry-free near 1
                                                                // Ties: (1 + 2^-23) * 1.5 sits halfway, odd -> rounds up.
        assert_eq!(mul_s(0x3F80_0001, 0x3FC0_0000), Some(0x3FC0_0002));
        // (1 + 3*2^-23) * 1.5 sits halfway, even -> stays.
        assert_eq!(mul_s(0x3F80_0003, 0x3FC0_0000), Some(0x3FC0_0004));
        // Largest finite after rounding vs overflow by rounding.
        assert_eq!(
            mul_s(0x7F7F_FFFF, 0x3F7F_FFFF),
            oracle(0x7F7F_FFFF, 0x3F7F_FFFF)
        );
        assert_eq!(mul_s(0x7F7F_FFFF, 0x3F80_0001), None);
    }

    #[test]
    fn rounding_carry_and_underflow_round_up() {
        // Find significands whose product rounds up to 2^24 (carry into the
        // exponent). Placed at the bottom of the range, the exact product is
        // just below 2^-126 but would round to the minimum normal.
        let mut found = 0;
        let low = (1u64 << 47) - (1 << 22);
        for ma in (0x00B5_0000u32..0x00FF_FFFF).step_by(997) {
            let mb = u32::try_from(low.div_ceil(u64::from(ma))).unwrap();
            {
                let p = u64::from(ma) * u64::from(mb);
                if p < (1 << 47) && mb < (1 << 24) {
                    let (fa, fb) = (ma & 0x7F_FFFF, mb & 0x7F_FFFF);
                    // Normal range: carry bumps the exponent.
                    let (a, b) = (0x3F80_0000 | fa, 0x3F80_0000 | fb);
                    assert_eq!(mul_s(a, b), Some(0x4000_0000));
                    assert_eq!(mul_s(a, b), oracle(a, b));
                    // exp 63 + 64 - 127 = 0 before rounding: refused.
                    let (a, b) = (63 << 23 | fa, 64 << 23 | fb);
                    assert_eq!(mul_s(a, b), None);
                    assert_eq!(oracle(a, b), None);
                    assert_eq!(
                        (f32::from_bits(a) * f32::from_bits(b)).to_bits(),
                        0x0080_0000
                    );
                    found += 1;
                }
            }
        }
        assert!(found > 0);
    }

    /// splitmix64
    fn next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn seeded_differential() {
        let mut state = 0x0C0F_FEE5_EED5_u64;
        let mut accepted = 0u32;
        for i in 0..400_000u32 {
            let r = next(&mut state);
            let (mut left, mut right) = (r as u32, (r >> 32) as u32);
            match i % 4 {
                // Raw bits: every class.
                0 => {}
                // Exponent sum near the underflow boundary.
                1 => {
                    let e = (next(&mut state) % 140) as u32 + 1;
                    let f = (127 + 2 - e as i32 + (next(&mut state) % 5) as i32 - 2).clamp(1, 254);
                    left = (left & 0x807F_FFFF) | e << 23;
                    right = (right & 0x807F_FFFF) | (f as u32) << 23;
                }
                // Exponent sum near the overflow boundary.
                2 => {
                    let e = (next(&mut state) % 127) as u32 + 128;
                    let f =
                        (127 + 254 - e as i32 + (next(&mut state) % 5) as i32 - 2).clamp(1, 254);
                    left = (left & 0x807F_FFFF) | e << 23;
                    right = (right & 0x807F_FFFF) | (f as u32) << 23;
                }
                // Ordinary magnitudes, sparse fractions to hit ties.
                _ => {
                    let e = (next(&mut state) % 40) as u32 + 107;
                    let f = (next(&mut state) % 40) as u32 + 107;
                    let mask = 0x8000_0000 | (0x007F_FFFF << (next(&mut state) % 23) & 0x007F_FFFF);
                    left = (left & mask) | e << 23;
                    right = (right & 0x807F_FFFF) | f << 23;
                }
            }
            let got = mul_s(left, right);
            assert_eq!(got, oracle(left, right), "{left:#010x} * {right:#010x}");
            accepted += u32::from(got.is_some());
        }
        assert!(accepted > 100_000);
    }
}
