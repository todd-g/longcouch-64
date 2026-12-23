//! An original multiply/divide diagnostic, plus a model of what it must leave
//! in RAM built on [`crate::reference`] rather than on the interpreter.
//!
//! Each frame it:
//!
//! - reads the pad latch and advances a 64-bit seed, `seed = seed * K + pad`,
//!   with DMULTU, MFLO and DADDU, kept in RAM with LD/SD;
//! - derives operands: the seed `a`, its low and high words sign-extended
//!   with `SLL rd, rt, 0`, the signed stick X and Y, and `!a` from NOR;
//! - when A is held, swaps the dividends for `i32::MIN` and `i64::MIN`, behind
//!   a BEQ whose delay slot sets the default on both paths. Stick Y covers
//!   -5..=5 in the demo script, so `MIN / -1` and division by zero both occur;
//! - round-trips the seed and the pad through MTHI/MTLO;
//! - runs MULT, MULTU, DIV, DIVU, DMULT, DMULTU, DDIV and DDIVU, reading every
//!   HI and LO from a JAL delay slot (`jal fold; mflo t6`). The subroutine
//!   stores each value to a results table and folds it into a 64-bit
//!   accumulator (`acc = acc * 33 ^ v`), XORing in its JR delay slot;
//! - stores the accumulator and a doubleword frame counter, then ends the frame.

use crate::asm::*;
use crate::reference::{hilo, sign_extend_word};
use crate::{Machine, Pad};

pub const LOAD: u32 = 0x8000_0400;
pub const STATE: u32 = 0x8000_1000;
pub const SEED: u32 = STATE;
pub const ACC: u32 = STATE + 8;
pub const FRAMES: u32 = STATE + 16;
/// 18 doublewords: MTHI/MTLO round trip (HI, LO) then LO, HI of each of the eight operations.
pub const RESULTS: u32 = STATE + 24;
pub const RESULT_COUNT: usize = 18;
/// Seed multiplier, an odd 64-bit constant (the PCG default multiplier).
pub const K: u64 = 0x5851_F42D_4C95_7F2D;
/// Per-frame bound; a frame retires a fixed count plus 2 when A is held.
pub const BUDGET: u64 = 1_000;

pub fn image() -> Vec<u32> {
    let mut a = vec![
        lui(S0, 0x8000),
        ori(S0, S0, 0x1000),
        lui(S1, 0xBFF0),
        lui(S4, (K >> 48) as u16),
        ori(S4, S4, (K >> 32) as u16),
        dsll(S4, S4, 16),
        ori(S4, S4, (K >> 16) as u16),
        dsll(S4, S4, 16),
        ori(S4, S4, K as u16),
    ];
    let top = a.len();
    a.extend([
        lw(T0, 0, S1), // pad, sign-extended
        ld(T1, 0, S0),
        dmultu(T1, S4),
        mflo(T1),
        daddu(T1, T1, T0),
        sd(T1, 0, S0), // a = seed * K + pad
        dsrl32(T2, T1, 0),
        sll(A1, T2, 0), // high word of a, sign-extended
        sll(A0, T1, 0), // low word of a, sign-extended
        sll(T3, T0, 16),
        sra(A2, T3, 24), // stick X
        sll(T3, T0, 24),
        sra(A3, T3, 24), // stick Y: the divisor
        nor(T4, T1, ZERO),
        daddiu(S3, S0, 24), // results cursor
        srl(T5, T0, 16),
        andi(T5, T5, Pad::A),
        sll(V0, T1, 0), // 32-bit dividend
    ]);
    let beq_at = a.len();
    a.extend([
        NOP,               // patched: beq t5, zero, plain
        or(V1, T1, ZERO),  // delay slot: 64-bit dividend
        lui(V0, 0x8000),   // i32::MIN
        dsll32(V1, V0, 0), // i64::MIN
    ]);
    let plain = a.len();
    a[beq_at] = beq(T5, ZERO, (plain - beq_at - 1) as i16);
    a.extend([mthi(T1), mtlo(T0)]);
    let mut folds = vec![a.len(), a.len() + 2];
    a.extend([NOP, mfhi(T6), NOP, mflo(T6)]);
    for op in [
        mult(A0, A1),
        multu(A0, A2),
        div(V0, A3),
        divu(V0, A3),
        dmult(T1, A2),
        dmultu(T1, T4),
        ddiv(V1, A3),
        ddivu(V1, A3),
    ] {
        a.push(op);
        folds.extend([a.len(), a.len() + 2]);
        a.extend([NOP, mflo(T6), NOP, mfhi(T6)]);
    }
    a.extend([
        sd(S2, 8, S0),
        ld(T7, 16, S0),
        daddiu(T7, T7, 1),
        sd(T7, 16, S0),
        sw(ZERO, 4, S1), // frame done
        j(LOAD + 4 * top as u32),
        NOP,
    ]);
    let fold = LOAD + 4 * a.len() as u32;
    for at in folds {
        a[at] = jal(fold);
    }
    a.extend([
        sd(T6, 0, S3),
        daddiu(S3, S3, 8),
        dsll(T9, S2, 5),
        daddu(S2, S2, T9),
        jr(RA),
        xor(S2, S2, T6), // delay slot
    ]);
    a
}

pub fn machine() -> Machine {
    Machine::new(&image(), LOAD)
}

/// Values the program must leave in RAM after running `pads`, one per frame.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Expected {
    pub seed: u64,
    pub acc: u64,
    pub frames: u64,
    pub results: [u64; RESULT_COUNT],
}

/// Reference model. Uses [`crate::reference`] for every product and quotient,
/// and plain wrapping arithmetic only for the seed's add and the fold.
pub fn expect(pads: &[Pad]) -> Expected {
    let mut e = Expected::default();
    for p in pads {
        let pad = sign_extend_word(p.word() as u64);
        let (_, product) = crate::reference::multiply_unsigned(e.seed, K);
        let a = product.wrapping_add(pad);
        let (a32, b32) = (sign_extend_word(a), sign_extend_word(a >> 32));
        let (x, y) = (p.x as i64 as u64, p.y as i64 as u64);
        let pressed = p.buttons & Pad::A != 0;
        let (n32, n64) = if pressed {
            (sign_extend_word(0x8000_0000), 1 << 63)
        } else {
            (a32, a)
        };
        let mut values = vec![a, pad]; // MTHI a, MTLO pad, read back HI then LO
        for (op, s, t) in [
            ("MULT", a32, b32),
            ("MULTU", a32, x),
            ("DIV", n32, y),
            ("DIVU", n32, y),
            ("DMULT", a, x),
            ("DMULTU", a, !a),
            ("DDIV", n64, y),
            ("DDIVU", n64, y),
        ] {
            let (hi, lo) = hilo(op, s, t);
            values.extend([lo, hi]);
        }
        for &v in &values {
            e.acc = e.acc.wrapping_mul(33) ^ v;
        }
        e.results.copy_from_slice(&values);
        e.seed = a;
        e.frames += 1;
    }
    e
}

pub fn observed(m: &Machine) -> Expected {
    let d = |addr| m.peek64(addr).expect("state doubleword mapped");
    Expected {
        seed: d(SEED),
        acc: d(ACC),
        frames: d(FRAMES),
        results: std::array::from_fn(|i| d(RESULTS + 8 * i as u32)),
    }
}

/// Instructions frame `f` retires. From the loop head to the frame-done
/// store: 18 setup, BEQ and its slot (+2 when A swaps the dividends), 2 MT*,
/// 8 multiply/divides, 18 reads of 8 (JAL, MF* slot, 6 in the subroutine) and
/// 5 to store the accumulator, bump the counter and end the frame. Frame 0 adds the 9-instruction preamble; later frames add the
/// previous frame's J and its slot.
pub fn frame_steps(f: usize, p: Pad) -> u64 {
    let body = 18 + 2 + 2 + 8 + RESULT_COUNT as u64 * 8 + 5;
    body + 2 * (p.buttons & Pad::A != 0) as u64 + if f == 0 { 9 } else { 2 }
}
