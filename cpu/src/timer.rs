//! An original system-control diagnostic: timer interrupts that land inside a
//! busy loop's delay slots, a SYSCALL every frame and an overflow exception on
//! frames with A held. Runs on a [`Machine::new_system`] machine.
//!
//! Start-up sets Count close to wrapping (`COUNT_START`), schedules Compare
//! `PERIOD` ticks later and enables only the timer interrupt (IM7, IE), which
//! also clears the reset BEV and ERL bits. Each frame the main program:
//!
//! - reads the pad latch and counts frames;
//! - spins `(pad & 31) + 8` times in a BNE loop whose delay slot adds 3 to a
//!   tally. An interrupt taken in that slot must return to the BNE: resuming
//!   at the slot would skip the branch and leave the loop early, and resuming
//!   after it would drop an add. Either way the tally would miss the model;
//! - passes the pad word to a SYSCALL in V0;
//! - executes `add t6, MAX, (pad & A)`, which overflows exactly when A is held;
//!   the handler skips it, so t6 keeps the pad word it was preset to;
//! - stores the results and ends the frame.
//!
//! The handler at 0x80000180 saves T9, dispatches on Cause.ExcCode and returns
//! with ERET. For SYSCALL it folds V0 into an accumulator, for overflow it
//! counts; both step EPC past the instruction. For the timer it counts the
//! tick, counts ticks whose Cause.BD was set, hashes the interrupted EPC, and
//! advances Compare by `PERIOD`, which clears IP7.
//!
//! [`expect`] models only what must not depend on where interrupts land.
//! Ticks, delay-slot hits and the EPC hash depend on exact timing; tests check
//! them against invariants of the clock and against other engines instead.

use crate::asm::*;
use crate::cop0::{CAUSE, COMPARE, COUNT, EPC, STATUS};
use crate::{Machine, Pad};

/// Where the image loads: the general exception vector.
pub const LOAD: u32 = 0x8000_0180;
/// Where execution starts.
pub const ENTRY: u32 = 0x8000_0400;
pub const STATE: u32 = 0x8000_1000;
pub const FRAMES: u32 = STATE;
pub const TALLY: u32 = STATE + 4;
pub const SYSCALLS: u32 = STATE + 8;
pub const OVERFLOW_RESULT: u32 = STATE + 12;
pub const OVERFLOWS: u32 = STATE + 16;
pub const TICKS: u32 = STATE + 20;
pub const DELAY_SLOT_TICKS: u32 = STATE + 24;
pub const EPC_HASH: u32 = STATE + 28;
/// Doubleword where the handler saves T9.
pub const SAVE: u32 = STATE + 32;
/// Count ticks between timer interrupts.
pub const PERIOD: u16 = 23;
/// Count after start-up: it wraps 256 ticks later, in the first frames.
pub const COUNT_START: u32 = 0xFFFF_FF00;
/// Generous per-frame bound: at most 39 loop passes, a SYSCALL and a few interrupts.
pub const BUDGET: u64 = 1_000;

const STATUS_RUN: u16 = 0x8001; // IM7 | IE; BEV, ERL and EXL clear

fn off(addr: u32) -> i16 {
    (addr - 0x8000_0000) as i16
}

/// The handler, placed at the vector.
fn handler() -> Vec<u32> {
    let mut a = vec![
        lui(K1, 0x8000),
        sd(T9, off(SAVE), K1),
        mfc0(K0, CAUSE),
        andi(K0, K0, 0x7C),
        NOP,                      // patched: beq k0, zero, irq
        addiu(K0, K0, -(8 << 2)), // delay slot: zero for SYSCALL
        NOP,                      // patched: beq k0, zero, sys
        NOP,
        // Anything else is the overflow.
        lw(K0, off(OVERFLOWS), K1),
        addiu(K0, K0, 1),
        NOP, // patched: beq zero, zero, skip
        sw(K0, off(OVERFLOWS), K1),
    ];
    let sys = a.len();
    a.extend([
        lw(K0, off(SYSCALLS), K1),
        sll(T9, K0, 5),
        addu(K0, K0, T9),
        xor(K0, K0, V0),
        sw(K0, off(SYSCALLS), K1),
    ]);
    let skip = a.len();
    a.extend([
        mfc0(K0, EPC),
        addiu(K0, K0, 4),
        mtc0(K0, EPC),
        NOP, // patched: beq zero, zero, done
        NOP,
    ]);
    let irq = a.len();
    a.extend([
        lw(K0, off(TICKS), K1),
        addiu(K0, K0, 1),
        sw(K0, off(TICKS), K1),
        mfc0(K0, CAUSE),
        srl(K0, K0, 31), // BD
        lw(T9, off(DELAY_SLOT_TICKS), K1),
        addu(T9, T9, K0),
        sw(T9, off(DELAY_SLOT_TICKS), K1),
        mfc0(K0, EPC),
        lw(T9, off(EPC_HASH), K1),
        xor(T9, T9, K0),
        sll(K0, T9, 5),
        addu(T9, T9, K0),
        sw(T9, off(EPC_HASH), K1),
        mfc0(K0, COMPARE),
        addiu(K0, K0, PERIOD as i16),
        mtc0(K0, COMPARE), // clears IP7
    ]);
    let done = a.len();
    a.extend([ld(T9, off(SAVE), K1), ERET]);
    let to = |from: usize, to: usize| (to as i32 - from as i32 - 1) as i16;
    a[4] = beq(K0, ZERO, to(4, irq));
    a[6] = beq(K0, ZERO, to(6, sys));
    a[10] = beq(ZERO, ZERO, to(10, skip));
    a[skip + 3] = beq(ZERO, ZERO, to(skip + 3, done));
    a
}

fn main_program() -> Vec<u32> {
    let mut a = vec![
        lui(S0, 0x8000),
        ori(S0, S0, 0x1000),
        lui(S1, 0xBFF0),
        lui(T0, (COUNT_START >> 16) as u16),
        ori(T0, T0, COUNT_START as u16),
        mtc0(T0, COUNT),
        addiu(T0, T0, PERIOD as i16),
        mtc0(T0, COMPARE),
        ori(T0, ZERO, STATUS_RUN),
        mtc0(T0, STATUS),
    ];
    let top = a.len();
    a.extend([
        lw(T0, 0, S1), // pad
        lw(T1, 0, S0),
        addiu(T1, T1, 1),
        sw(T1, 0, S0),
        andi(T3, T0, 0x1F),
        addiu(T3, T3, 8), // n
        or(T4, ZERO, ZERO),
        lw(T2, 4, S0),
    ]);
    let head = a.len();
    a.extend([
        addiu(T4, T4, 1),
        bne(T4, T3, -2),  // back to head
        addiu(T2, T2, 3), // delay slot, runs n times
        sw(T2, 4, S0),
        or(V0, T0, ZERO),
        syscall(0),
        srl(T5, T0, 16),
        andi(T5, T5, Pad::A),
        or(T6, T0, ZERO),
        lui(T7, 0x7FFF),
        ori(T7, T7, 0xFFFF),
        add(T6, T7, T5), // overflows exactly when A is held
        sw(T6, 12, S0),
        sw(ZERO, 4, S1), // frame done
        j(ENTRY + 4 * top as u32),
        NOP,
    ]);
    debug_assert_eq!(a[head + 1], bne(T4, T3, -2));
    a
}

pub fn image() -> Vec<u32> {
    let mut a = handler();
    let main_at = ((ENTRY - LOAD) / 4) as usize;
    assert!(a.len() <= main_at, "handler overruns the entry point");
    a.resize(main_at, NOP);
    a.extend(main_program());
    a
}

pub fn machine() -> Machine {
    Machine::new_system(&image(), LOAD, ENTRY)
}

/// Results that must not depend on where interrupts land.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Expected {
    pub frames: u32,
    pub tally: u32,
    pub syscalls: u32,
    pub overflow_result: u32,
    pub overflows: u32,
}

pub fn expect(pads: &[Pad]) -> Expected {
    pads.iter().fold(Expected::default(), |e, p| {
        let word = p.word();
        let pressed = p.buttons & Pad::A != 0;
        Expected {
            frames: e.frames + 1,
            tally: e.tally.wrapping_add(3 * ((word & 31) + 8)),
            syscalls: e.syscalls.wrapping_mul(33) ^ word,
            overflow_result: if pressed { word } else { 0x7FFF_FFFF },
            overflows: e.overflows + pressed as u32,
        }
    })
}

pub fn observed(m: &Machine) -> Expected {
    let w = |a| m.peek(a).expect("state word mapped");
    Expected {
        frames: w(FRAMES),
        tally: w(TALLY),
        syscalls: w(SYSCALLS),
        overflow_result: w(OVERFLOW_RESULT),
        overflows: w(OVERFLOWS),
    }
}

/// Timing-dependent handler counters: (ticks, ticks taken in a delay slot, EPC hash).
pub fn timing(m: &Machine) -> (u32, u32, u32) {
    let w = |a| m.peek(a).expect("state word mapped");
    (w(TICKS), w(DELAY_SLOT_TICKS), w(EPC_HASH))
}
