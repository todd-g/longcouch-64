//! An original synthetic diagnostic program, plus an independent Rust model of
//! what it must leave in RAM. Each frame it:
//!
//! - reads the pad latch and counts frames;
//! - counts frames with A held, behind a BEQ whose delay slot adds 3 to a
//!   register tally on both paths (so the tally proves the slot always ran
//!   and the counter proves the fall-through was skipped when taken);
//! - adds the signed stick X to a position;
//! - folds the pad word into a hash in a JAL subroutine whose JAL and JR delay
//!   slots load and store that hash;
//! - stores to the frame-done register.

use crate::asm::*;
use crate::{Machine, Pad};

pub const LOAD: u32 = 0x8000_0400;
pub const STATE: u32 = 0x8000_1000;
pub const FRAMES: u32 = STATE;
pub const PRESSES: u32 = STATE + 4;
pub const TALLY: u32 = STATE + 8;
pub const X: u32 = STATE + 12;
pub const HASH: u32 = STATE + 16;
/// Generous per-frame bound; a frame retires 24 to 28 instructions.
pub const BUDGET: u64 = 1_000;

pub fn image() -> Vec<u32> {
    let mut a = vec![lui(S0, 0x8000), ori(S0, S0, 0x1000), lui(S1, 0xBFF0)];
    let top = a.len();
    a.extend([
        lw(T0, 0, S1),
        lw(T1, 0, S0),
        addiu(T1, T1, 1),
        sw(T1, 0, S0),
        srl(T2, T0, 16),
        andi(T2, T2, Pad::A),
    ]);
    let beq_at = a.len();
    a.extend([
        NOP,              // patched: beq t2, zero, no_a
        addiu(T5, T5, 3), // delay slot
        lw(T3, 4, S0),
        addiu(T3, T3, 1),
        sw(T3, 4, S0),
    ]);
    let no_a = a.len();
    a[beq_at] = beq(T2, ZERO, (no_a - beq_at - 1) as i16);
    a.extend([
        sw(T5, 8, S0),
        lw(T4, 12, S0),
        sll(T8, T0, 16),
        sra(T8, T8, 24),
        addu(T4, T4, T8),
        sw(T4, 12, S0),
    ]);
    let jal_at = a.len();
    a.extend([
        NOP,             // patched: jal hash
        lw(T7, 16, S0),  // delay slot: load hash before the call body runs
        sw(ZERO, 4, S1), // frame done
        j(LOAD + 4 * top as u32),
        NOP,
    ]);
    let hash = a.len();
    a[jal_at] = jal(LOAD + 4 * hash as u32);
    a.extend([
        sll(T6, T7, 5),
        addu(T6, T6, T7),
        xor(T7, T6, T0),
        jr(RA),
        sw(T7, 16, S0),
    ]);
    a
}

pub fn machine() -> Machine {
    Machine::new(&image(), LOAD)
}

/// Values the program must leave in RAM after running `pads`, one per frame.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Expected {
    pub frames: u32,
    pub presses: u32,
    pub tally: u32,
    pub x: u32,
    pub hash: u32,
}

pub fn expect(pads: &[Pad]) -> Expected {
    pads.iter().fold(Expected::default(), |e, p| Expected {
        frames: e.frames + 1,
        presses: e.presses + (p.buttons & Pad::A != 0) as u32,
        tally: e.tally + 3,
        x: e.x.wrapping_add(p.x as i32 as u32),
        hash: (e.hash << 5).wrapping_add(e.hash) ^ p.word(),
    })
}

pub fn observed(m: &Machine) -> Expected {
    let w = |a| m.peek(a).expect("state word mapped");
    Expected {
        frames: w(FRAMES),
        presses: w(PRESSES),
        tally: w(TALLY),
        x: w(X),
        hash: w(HASH),
    }
}

/// A fixed, varied input script: A pressed on some frames, stick swinging both ways.
pub fn script(frames: usize) -> Vec<Pad> {
    (0..frames)
        .map(|f| Pad {
            buttons: if f % 3 == 0 || f % 7 == 0 { Pad::A } else { 0 },
            x: ((f as i32 * 37) % 255 - 127) as i8,
            y: (f as i32 % 11 - 5) as i8,
        })
        .collect()
}
