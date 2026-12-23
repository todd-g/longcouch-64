//! The VI clock against a plain per-step reference.
//!
//! The machine only touches VI state beyond `phase` on the step that ends a
//! line, and drives Cause.IP2 only when the MI line can change (a line
//! boundary, an MI_MASK or V_CURRENT store). This file checks that shortcut
//! against the simplest clock there is: every executed step adds one to
//! `phase`, wraps lines and half-lines, raises the VI flag at `V_INTR`, and
//! sets IP2 from `MI_INTERRUPT & MI_MASK`, after every step. Guest programs
//! are generated from fixed seeds and reprogram H_SYNC, V_SYNC, V_INTR and
//! MI_MASK mid-line, acknowledge through V_CURRENT, and run with the
//! interrupt masked or taken by a handler, so early, late and masked
//! interrupts and pending MI transitions all occur. Snapshots taken on many
//! step boundaries must resume to the same digests.
use longcouch_64::asm::*;
use longcouch_64::cop0::STATUS;
use longcouch_64::vi::*;
use longcouch_64::Machine;

const VECTOR_ADDR: u32 = 0x8000_0180;
const ENTRY: u32 = 0x8000_0400;

fn hi(phys: u32) -> u16 {
    (phys >> 16 | 0xA000) as u16
}
fn lo(phys: u32) -> i16 {
    (phys & 0xFFFF) as i16
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, n: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % n as u64) as u32
    }
}

/// A program and the addresses of its V_CURRENT stores (acknowledgements).
struct Program {
    image: Vec<u32>,
    acks: Vec<u64>,
}

fn program(seed: u64) -> Program {
    let mut rng = Lcg(seed.wrapping_mul(0x9E37_79B9) | 1);
    let mut acks = vec![];
    // Handler: acknowledge at a random delay, sometimes not at all on the
    // first pass (it then re-enters at once: an early interrupt).
    let mut handler = vec![lui(K1, hi(VI_BASE))];
    for _ in 0..rng.next(4) {
        handler.push(NOP);
    }
    acks.push(0xFFFF_FFFF_0000_0000 | (VECTOR_ADDR + 4 * handler.len() as u32) as u64);
    handler.push(sw(ZERO, lo(VI_V_CURRENT), K1));
    handler.push(ERET);
    let mut image = handler;
    image.resize(((ENTRY - VECTOR_ADDR) / 4) as usize, NOP);

    let mut main = vec![lui(S5, hi(VI_BASE)), lui(S6, hi(MI_BASE))];
    if seed % 2 == 1 {
        // Interrupts taken: IE and IM2. Even seeds leave them masked in Status.
        main.extend([ori(T0, ZERO, (IP2 | 1) as u16), mtc0(T0, STATUS)]);
    }
    let reg = |main: &mut Vec<u32>, reg: u32, v: u32| {
        let base = if reg >= VI_BASE { S5 } else { S6 };
        main.extend([ori(T0, ZERO, v as u16), sw(T0, lo(reg), base)]);
    };
    reg(&mut main, VI_H_SYNC, rng.next(5));
    reg(&mut main, VI_V_SYNC, 2 * rng.next(6) + 1);
    for _ in 0..120 {
        match rng.next(9) {
            0 => reg(&mut main, VI_H_SYNC, rng.next(7)),
            1 => reg(&mut main, VI_V_SYNC, 2 * rng.next(7) + 1),
            2 => reg(&mut main, VI_V_INTR, 2 * rng.next(7)),
            3 => reg(&mut main, MI_MASK, MI_MASK_SET_VI),
            4 => reg(&mut main, MI_MASK, MI_MASK_CLEAR_VI),
            5 => {
                main.push(ori(T0, ZERO, 0));
                acks.push(0xFFFF_FFFF_0000_0000 | (ENTRY + 4 * main.len() as u32) as u64);
                main.push(sw(T0, lo(VI_V_CURRENT), S5));
            }
            6 => main.push(lw(T1, lo(VI_V_CURRENT), S5)),
            7 => main.push(lw(T2, lo(MI_INTERRUPT), S6)),
            _ => main.extend((0..rng.next(6)).map(|_| NOP)),
        }
    }
    let at = ENTRY + 4 * main.len() as u32;
    main.extend([j(at), NOP]);
    image.extend(main);
    Program { image, acks }
}

/// The plain clock: one step of the beam after the instruction's stores.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Beam {
    v_current: u32,
    phase: u32,
    flag: bool,
}

fn reference_step(b: &mut Beam, regs: &ViState, ack: bool) {
    // Stores land before the clock; their side effects on the beam:
    if regs.v_sync != 0 && b.v_current > regs.v_sync {
        b.v_current = 0;
    }
    if b.phase >= (regs.h_sync & 0xFFF) + 1 {
        b.phase = 0;
    }
    if ack {
        b.flag = false;
    }
    if regs.v_sync == 0 {
        return;
    }
    b.phase += 1;
    if b.phase == (regs.h_sync & 0xFFF) + 1 {
        b.phase = 0;
        b.v_current += 2;
        if b.v_current > regs.v_sync {
            b.v_current = 0;
        }
        if b.v_current == regs.v_intr {
            b.flag = true;
        }
    }
}

fn check(m: &Machine, b: &Beam, at: usize) {
    let s = m.vi().unwrap();
    assert_eq!(
        (s.v_current, s.phase, s.mi_interrupt == MI_VI),
        (b.v_current, b.phase, b.flag),
        "beam at step {at}"
    );
    let line = b.flag && s.mi_mask & MI_VI != 0;
    let cause = m.cop0().unwrap().cause;
    assert_eq!(cause & IP2 != 0, line, "IP2 at step {at}");
    assert_eq!(
        cause & 0x7C00 & !IP2,
        0,
        "no other external line at step {at}"
    );
}

#[test]
fn vi_clock_matches_a_plain_per_step_reference() {
    let (mut entries, mut lines, mut acked) = (0u32, 0u32, 0u32);
    for seed in 0..48u64 {
        let p = program(seed);
        let mut m = Machine::new_video(&p.image, VECTOR_ADDR, ENTRY);
        let mut b = Beam {
            v_current: 0,
            phase: 0,
            flag: false,
        };
        check(&m, &b, 0);
        for at in 1..=4000 {
            let (pc, steps) = (m.cpu().pc, m.cpu().steps);
            let before = m.snapshot();
            m.step().unwrap();
            if m.cpu().steps == steps {
                entries += 1; // interrupt entry: executes nothing, beam holds
            } else {
                let ack = p.acks.contains(&pc);
                acked += ack as u32;
                let old = b.v_current;
                reference_step(&mut b, m.vi().unwrap(), ack);
                lines += (b.v_current != old) as u32;
            }
            check(&m, &b, at);
            // Resume from many boundaries: the restored machine must agree.
            if at % 37 == 0 {
                let mut r = Machine::new_video(&p.image, VECTOR_ADDR, ENTRY);
                r.restore(&before).unwrap();
                let mut bytes = vec![0; r.checkpoint_size()];
                r.write_checkpoint(&mut bytes).unwrap();
                let mut r2 = Machine::new_video(&p.image, VECTOR_ADDR, ENTRY);
                r2.restore_checkpoint(&bytes).unwrap();
                r2.step().unwrap();
                assert_eq!(r2.digest(), m.digest(), "resume at step {at} seed {seed}");
            }
        }
    }
    // The generated programs reach every case the shortcut has to get right.
    assert!(entries > 100, "interrupts taken: {entries}");
    assert!(lines > 10_000, "line boundaries: {lines}");
    assert!(acked > 100, "acknowledgements: {acked}");
}
