//! An original video diagnostic: guest code draws a colour pattern into a
//! framebuffer in RAM and the VI scans it out. Runs on a [`Machine::new_video`]
//! machine with no synthetic frame-done store: the VI's scanout ends frames.
//!
//! Start-up programs the VI for a 32 x 24 RGBA5551 framebuffer at physical
//! `FB`, shown 4x in each direction through `X_SCALE` and `Y_SCALE` (0.25 in
//! 2.10 fixed point) in a 128 x 96 window, with no resampling (AA_MODE 3). A
//! line lasts `LINE_STEPS` steps (`H_SYNC`) and a field `FIELD_LINES` lines
//! (`V_SYNC`). The VI interrupt is set at the window's last half-line, the
//! same tick that scans the picture out. It unmasks the VI in MI_MASK, enables
//! only IM2 and IE in Status, and writes `V_SYNC` last, which starts the beam.
//!
//! The handler at 0x80000180 checks that the exception is an interrupt and that
//! MI_INTERRUPT names the VI (anything else stores to address 0, which halts),
//! acknowledges it by writing `V_CURRENT`, counts it and returns with ERET.
//!
//! The main loop waits for the count to change, reads the pad latch and draws
//! frame `f` (the count), after folding the pad word into a hash: for each pixel
//! `r = (x + f + stick_x) & 31`, `g = (y + f / 2) & 31`,
//! `b = (x ^ y ^ (A held ? 31 : 0)) & 31`, alpha 1. The first frame draws
//! before any interrupt. [`expect_picture`] is an independent model of the
//! scanned picture.

use crate::asm::*;
use crate::cop0::{CAUSE, STATUS};
use crate::vi::*;
use crate::{Machine, Pad};

pub const LOAD: u32 = 0x8000_0180;
pub const ENTRY: u32 = 0x8000_0400;
pub const STATE: u32 = 0x8000_1000;
/// VI interrupts the handler has counted.
pub const VBLANKS: u32 = STATE;
/// The last frame number the main loop finished drawing.
pub const DRAWN: u32 = STATE + 4;
/// The pad word that frame read.
pub const PAD_SEEN: u32 = STATE + 8;
/// Every pad word read, folded as `hash * 33 ^ pad`, so input history stays in state.
pub const PAD_HASH: u32 = STATE + 12;
/// Physical address of the framebuffer.
pub const FB: u32 = 0x2000;
pub const FB_WIDTH: u32 = 32;
pub const FB_HEIGHT: u32 = 24;
/// Steps per line; H_SYNC holds one less.
pub const LINE_STEPS: u32 = 128;
/// Lines per field; V_SYNC holds `2 * FIELD_LINES - 1` half-lines.
pub const FIELD_LINES: u32 = 130;
pub const H_START: u32 = 128;
pub const H_END: u32 = 256;
pub const V_START: u32 = 16;
pub const V_END: u32 = 208;
pub const OUT_WIDTH: u32 = H_END - H_START;
pub const OUT_HEIGHT: u32 = (V_END - V_START) / 2;
/// Steps in every frame after the first: one field.
pub const FRAME_STEPS: u64 = (LINE_STEPS * FIELD_LINES) as u64;
/// Generous per-frame bound: a field plus interrupt entries.
pub const BUDGET: u64 = 40_000;

fn off(addr: u32) -> i16 {
    (addr - 0x8000_0000) as i16
}
fn rel(from: usize, to: usize) -> i16 {
    (to as i32 - from as i32 - 1) as i16
}

pub(crate) fn handler() -> Vec<u32> {
    let mut a = vec![
        mfc0(K0, CAUSE),
        andi(K0, K0, 0x7C),
        NOP, // patched: bne k0, zero, trap (not an interrupt)
        lui(K1, (MI_BASE >> 16 | 0xA000) as u16),
        lw(K0, (MI_INTERRUPT - MI_BASE) as i16, K1),
        andi(K0, K0, MI_VI as u16),
        NOP, // patched: beq k0, zero, trap (not the VI)
        lui(K1, (VI_BASE >> 16 | 0xA000) as u16),
        sw(ZERO, (VI_V_CURRENT - VI_BASE) as i16, K1), // acknowledge
        lui(K1, 0x8000),
        lw(K0, off(VBLANKS), K1),
        addiu(K0, K0, 1),
        sw(K0, off(VBLANKS), K1),
        ERET,
    ];
    let trap = a.len();
    a.extend([sw(ZERO, 0, ZERO), NOP]); // address 0 is unmapped: halt
    a[2] = bne(K0, ZERO, rel(2, trap));
    a[6] = beq(K0, ZERO, rel(6, trap));
    a
}

pub(crate) fn main_program(poll: Option<&[u32]>) -> Vec<u32> {
    let vi = |r: u32| (r - VI_BASE) as i16;
    let mut a = vec![
        lui(S0, 0x8000),
        ori(S0, S0, (STATE & 0xFFFF) as u16),
        if poll.is_some() { NOP } else { lui(S1, 0xBFF0) },
        lui(S5, (VI_BASE >> 16 | 0xA000) as u16),
        lui(S6, (MI_BASE >> 16 | 0xA000) as u16),
        ori(T0, ZERO, (AA_REPLICATE | TYPE_RGBA5551) as u16),
        sw(T0, vi(VI_CTRL), S5),
        ori(T0, ZERO, FB as u16),
        sw(T0, vi(VI_ORIGIN), S5),
        ori(T0, ZERO, FB_WIDTH as u16),
        sw(T0, vi(VI_WIDTH), S5),
        ori(T0, ZERO, V_END as u16),
        sw(T0, vi(VI_V_INTR), S5),
        lui(T0, H_START as u16),
        ori(T0, T0, H_END as u16),
        sw(T0, vi(VI_H_VIDEO), S5),
        lui(T0, V_START as u16),
        ori(T0, T0, V_END as u16),
        sw(T0, vi(VI_V_VIDEO), S5),
        ori(T0, ZERO, 0x100),
        sw(T0, vi(VI_X_SCALE), S5),
        sw(T0, vi(VI_Y_SCALE), S5),
        ori(T0, ZERO, (LINE_STEPS - 1) as u16),
        sw(T0, vi(VI_H_SYNC), S5),
        ori(T0, ZERO, MI_MASK_SET_VI as u16),
        sw(T0, (MI_MASK - MI_BASE) as i16, S6),
        ori(T0, ZERO, (IP2 | 1) as u16), // IM2 | IE; clears BEV and ERL
        mtc0(T0, STATUS),
        ori(T0, ZERO, (2 * FIELD_LINES - 1) as u16),
        sw(T0, vi(VI_V_SYNC), S5), // the beam starts here
        addiu(T1, ZERO, -1),
    ];
    let wait = a.len();
    a.extend([lw(T0, 0, S0), beq(T0, T1, -2), NOP, or(T1, T0, ZERO)]);
    a.extend_from_slice(poll.unwrap_or(&[lw(T2, 0, S1)]));
    a.extend([
        sw(T2, 8, S0),
        lw(T3, 12, S0),
        sll(T5, T3, 5),
        addu(T3, T3, T5),
        xor(T3, T3, T2),
        sw(T3, 12, S0),
        srl(T3, T2, 8),
        andi(T3, T3, 255),
        addu(S4, T0, T3), // f + stick x
        srl(T4, T2, 31),
        subu(T4, ZERO, T4),
        andi(T4, T4, 31), // 31 when A is held
        srl(T6, T0, 1),
        lui(S2, 0x8000),
        ori(S2, S2, FB as u16),
        or(A0, ZERO, ZERO),
        ori(A2, ZERO, FB_HEIGHT as u16),
        ori(A3, ZERO, FB_WIDTH as u16),
    ]);
    let row = a.len();
    a.extend([
        addu(T7, A0, T6),
        andi(T7, T7, 31),
        sll(T7, T7, 6),
        ori(S3, T7, 1), // green and alpha for the row
        xor(T9, A0, T4),
        or(A1, ZERO, ZERO),
    ]);
    let pixel = a.len();
    a.extend([
        addu(T3, A1, S4),
        andi(T3, T3, 31),
        sll(T3, T3, 11),
        xor(T5, A1, T9),
        andi(T5, T5, 31),
        sll(T5, T5, 1),
        or(T3, T3, T5),
        or(T3, T3, S3),
        sh(T3, 0, S2),
        addiu(A1, A1, 1),
        NOP, // patched: bne a1, a3, pixel
        addiu(S2, S2, 2),
        addiu(A0, A0, 1),
        NOP, // patched: bne a0, a2, row
        NOP,
        sw(T1, 4, S0),
        j(ENTRY + 4 * wait as u32),
        NOP,
    ]);
    let at = pixel + 10;
    a[at] = bne(A1, A3, rel(at, pixel));
    a[at + 3] = bne(A0, A2, rel(at + 3, row));
    debug_assert_eq!(a[wait + 1], beq(T0, T1, rel(wait + 1, wait)));
    a
}

pub fn image() -> Vec<u32> {
    let mut a = handler();
    let main_at = ((ENTRY - LOAD) / 4) as usize;
    assert!(a.len() <= main_at, "handler overruns the entry point");
    a.resize(main_at, NOP);
    a.extend(main_program(None));
    a
}

pub fn machine() -> Machine {
    Machine::new_video(&image(), LOAD, ENTRY)
}

/// One framebuffer pixel of frame `f` read with `pad`, as RGBA5551.
pub fn pixel(x: u32, y: u32, f: u32, pad: Pad) -> u16 {
    let w = pad.word();
    let r = (x + f + (w >> 8 & 255)) & 31;
    let g = (y + (f >> 1)) & 31;
    let b = (x ^ y ^ if w >> 31 != 0 { 31 } else { 0 }) & 31;
    (r << 11 | g << 6 | b << 1 | 1) as u16
}

/// The picture the VI must scan out for frame `f`: `OUT_WIDTH x OUT_HEIGHT`
/// RGBA8888, every framebuffer pixel repeated 4 x 4, 5-bit channels widened
/// by repeating their top bits.
pub fn expect_picture(f: u32, pad: Pad) -> Vec<u8> {
    let widen = |c: u16| ((c & 31) as u8) << 3 | ((c & 31) as u8) >> 2;
    let mut out = Vec::with_capacity((OUT_WIDTH * OUT_HEIGHT * 4) as usize);
    for oy in 0..OUT_HEIGHT {
        for ox in 0..OUT_WIDTH {
            let p = pixel(ox / 4, oy / 4, f, pad);
            out.extend([widen(p >> 11), widen(p >> 6), widen(p >> 1), 255]);
        }
    }
    out
}

/// (VI interrupts counted, last frame drawn, pad word it read, pad hash).
pub fn observed(m: &Machine) -> (u32, u32, u32, u32) {
    let w = |a| m.peek(a).expect("state word mapped");
    (w(VBLANKS), w(DRAWN), w(PAD_SEEN), w(PAD_HASH))
}

/// The pad hash after drawing frames for `pads`.
pub fn expect_pad_hash(pads: &[Pad]) -> u32 {
    pads.iter().fold(0u32, |h, p| h.wrapping_mul(33) ^ p.word())
}
