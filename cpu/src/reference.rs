//! A second, deliberately different implementation of the multiply/divide
//! rules, for differential tests and the diagnostic's expected values.
//!
//! The interpreter ([`crate::muldiv`]) uses native 128-bit and signed integer
//! operations. This module never does: products come from 32-bit limbs with
//! explicit carries, and quotients from restoring shift-and-subtract division
//! on magnitudes, with signs applied afterwards. Corner cases are written out
//! as the rules they implement, not as wrapping arithmetic.

const MASK32: u64 = 0xFFFF_FFFF;

/// 32-bit value to its 64-bit register form.
pub fn sign_extend_word(v: u64) -> u64 {
    let low = v & MASK32;
    if low & 0x8000_0000 != 0 {
        low | !MASK32
    } else {
        low
    }
}

fn negative(v: u64) -> bool {
    v >> 63 == 1
}

/// Two's complement negation, written as invert-and-add-one.
fn negate(v: u64) -> u64 {
    (!v).wrapping_add(1)
}

/// Unsigned 64 × 64 → 128 as (high, low), from four 32 × 32 limb products.
pub fn multiply_unsigned(a: u64, b: u64) -> (u64, u64) {
    let (a0, a1, b0, b1) = (a & MASK32, a >> 32, b & MASK32, b >> 32);
    let (p00, p01, p10, p11) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    // Each term is < 2^32, so the middle column cannot overflow 64 bits.
    let middle = (p00 >> 32) + (p01 & MASK32) + (p10 & MASK32);
    let low = (p00 & MASK32) | (middle << 32);
    let high = p11 + (p01 >> 32) + (p10 >> 32) + (middle >> 32);
    (high, low)
}

/// Signed 64 × 64 → 128: the unsigned product, then subtract each operand
/// from the high half when the other one is negative.
pub fn multiply_signed(a: u64, b: u64) -> (u64, u64) {
    let (mut high, low) = multiply_unsigned(a, b);
    if negative(a) {
        high = high.wrapping_sub(b);
    }
    if negative(b) {
        high = high.wrapping_sub(a);
    }
    (high, low)
}

/// Restoring binary long division of `width`-bit magnitudes. `d` must be non-zero.
fn divide_magnitudes(n: u64, d: u64, width: u32) -> (u64, u64) {
    let (mut quotient, mut remainder) = (0u64, 0u128);
    for bit in (0..width).rev() {
        remainder = remainder << 1 | (n >> bit & 1) as u128;
        if remainder >= d as u128 {
            remainder -= d as u128;
            quotient |= 1 << bit;
        }
    }
    (quotient, remainder as u64)
}

/// Signed division on `width`-bit two's complement values held in u64
/// (already sign-extended). Quotient truncates toward zero; the remainder
/// takes the dividend's sign. `MIN / -1` yields `MIN` remainder 0 because the
/// magnitude 2^(width-1) does not fit and wraps back to `MIN`.
fn divide_signed(n: u64, d: u64, width: u32) -> (u64, u64) {
    let magnitude = |v: u64| if negative(v) { negate(v) } else { v };
    let (q, r) = divide_magnitudes(magnitude(n), magnitude(d), width);
    let q = if negative(n) != negative(d) {
        negate(q)
    } else {
        q
    };
    let r = if negative(n) { negate(r) } else { r };
    (q, r)
}

/// `(hi, lo)` after one of MULT..DDIVU, named by its mnemonic. Panics on any other name.
///
/// Divide-by-zero rule (all four divides): HI = the dividend (as a register
/// value, sign-extended for the 32-bit forms); LO = all ones, except that a
/// *signed* divide of a negative dividend gives LO = 1.
pub fn hilo(op: &str, s: u64, t: u64) -> (u64, u64) {
    let word = sign_extend_word;
    match op {
        "MULT" => {
            let (_, p) = multiply_signed(word(s), word(t));
            (word(p >> 32), word(p))
        }
        "MULTU" => {
            let (_, p) = multiply_unsigned(s & MASK32, t & MASK32);
            (word(p >> 32), word(p))
        }
        "DIV" => {
            let (n, d) = (word(s), word(t));
            if d == 0 {
                (n, if negative(n) { 1 } else { u64::MAX })
            } else {
                let (q, r) = divide_signed(n, d, 64);
                (word(r), word(q))
            }
        }
        "DIVU" => {
            let (n, d) = (s & MASK32, t & MASK32);
            if d == 0 {
                (word(n), u64::MAX)
            } else {
                let (q, r) = divide_magnitudes(n, d, 32);
                (word(r), word(q))
            }
        }
        "DMULT" => multiply_signed(s, t),
        "DMULTU" => multiply_unsigned(s, t),
        "DDIV" => {
            if t == 0 {
                (s, if negative(s) { 1 } else { u64::MAX })
            } else {
                let (q, r) = divide_signed(s, t, 64);
                (r, q)
            }
        }
        "DDIVU" => {
            if t == 0 {
                (s, u64::MAX)
            } else {
                let (q, r) = divide_magnitudes(s, t, 64);
                (r, q)
            }
        }
        _ => panic!("not a multiply/divide: {op}"),
    }
}

/// The eight multiply/divide mnemonics in SPECIAL funct order (24..=31).
pub const MULDIV: [&str; 8] = [
    "MULT", "MULTU", "DIV", "DIVU", "DMULT", "DMULTU", "DDIV", "DDIVU",
];
