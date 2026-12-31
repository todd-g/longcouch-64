use longcouch_64::{
    arith,
    asm::*,
    cop0::{COMPARE, COUNT, IE, IP_TIMER, STATUS},
    elf, ffi, joypad, pattern, program, si, timer,
    vi::*,
    Fault, Machine, Pad,
};
use std::path::PathBuf;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn u32(&mut self) -> u32 {
        self.next() as u32
    }
    fn range(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn pad(&mut self) -> Pad {
        let w = self.u32();
        Pad {
            buttons: (w >> 16) as u16,
            x: (w >> 8) as i8,
            y: w as i8,
        }
    }
}

fn assert_identical(a: &Machine, b: &Machine, ctx: &str) {
    assert_eq!(a.fault(), b.fault(), "fault mismatch: {ctx}");
    assert_eq!(
        a.unsupported(),
        b.unsupported(),
        "unsupported mismatch: {ctx}"
    );
    assert_eq!(a.digest(), b.digest(), "digest mismatch: {ctx}");
    assert_eq!(a.snapshot(), b.snapshot(), "snapshot mismatch: {ctx}");
    let pa = a.picture().map(|p| (p.width, p.height, p.hash()));
    let pb = b.picture().map(|p| (p.width, p.height, p.hash()));
    assert_eq!(pa, pb, "picture mismatch: {ctx}");
    let mut ca = vec![0u8; a.checkpoint_size()];
    let mut cb = vec![0u8; b.checkpoint_size()];
    a.write_checkpoint(&mut ca).unwrap();
    b.write_checkpoint(&mut cb).unwrap();
    assert_eq!(ca, cb, "checkpoint bytes mismatch: {ctx}");
}

fn diff_frames(
    mut ref_m: Machine,
    mut fast_m: Machine,
    frames: usize,
    budget: u64,
    four_player: bool,
    seed: u64,
    label: &str,
) {
    let mut rng = Rng(seed);
    for f in 0..frames {
        let pads = [rng.pad(), rng.pad(), rng.pad(), rng.pad()];
        if four_player {
            assert_eq!(ref_m.latch_four(pads), fast_m.latch_four(pads));
        }
        let r_ref = ref_m.step_frame(pads[0], budget);
        let r_fast = fast_m.step_frame_fast(pads[0], budget);
        assert_eq!(r_ref, r_fast, "{label} frame {f} result mismatch");
        assert_identical(&ref_m, &fast_m, &format!("{label} frame {f}"));
        if r_ref.is_err() {
            break;
        }
    }
}

const AT: u32 = 1;

fn sltiu(rt: u32, rs: u32, imm: u16) -> u32 {
    11 << 26 | rs << 21 | rt << 16 | imm as u32
}

fn rel(from: usize, to: usize) -> i16 {
    (to as i32 - from as i32 - 1) as i16
}

fn j_to(addr: u32) -> u32 {
    j(addr)
}

fn bne_likely(rs: u32, rt: u32, off: i16) -> u32 {
    21 << 26 | rs << 21 | rt << 16 | (off as u16 as u32)
}

fn blez(rs: u32, off: i16) -> u32 {
    6 << 26 | rs << 21 | (off as u16 as u32)
}

fn bgtz(rs: u32, off: i16) -> u32 {
    7 << 26 | rs << 21 | (off as u16 as u32)
}

fn bltz(rs: u32, off: i16) -> u32 {
    1 << 26 | rs << 21 | (off as u16 as u32)
}

fn bgez(rs: u32, off: i16) -> u32 {
    1 << 26 | rs << 21 | 1 << 16 | (off as u16 as u32)
}

fn bgezl(rs: u32, off: i16) -> u32 {
    1 << 26 | rs << 21 | 3 << 16 | (off as u16 as u32)
}

#[test]
fn builtin_machines_match_reference_on_full_and_partial_frames() {
    diff_frames(
        program::machine(),
        program::machine(),
        40,
        1_000,
        false,
        1,
        "demo",
    );
    diff_frames(
        arith::machine(),
        arith::machine(),
        40,
        1_000,
        false,
        2,
        "arith",
    );
    diff_frames(
        timer::machine(),
        timer::machine(),
        40,
        timer::BUDGET,
        false,
        3,
        "timer",
    );
    diff_frames(
        pattern::machine(),
        pattern::machine(),
        20,
        pattern::BUDGET,
        false,
        4,
        "video",
    );
    diff_frames(
        joypad::machine(),
        joypad::machine(),
        20,
        pattern::BUDGET,
        true,
        5,
        "controller",
    );
    diff_frames(
        joypad::float_machine(),
        joypad::float_machine(),
        20,
        pattern::BUDGET,
        true,
        6,
        "float",
    );

    // Partial-frame resumes and tight budgets on video + controller + timer.
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for case in 0..24 {
        let mut ref_m = if case % 3 == 0 {
            pattern::machine()
        } else if case % 3 == 1 {
            joypad::machine()
        } else {
            timer::machine()
        };
        let mut fast_m = if case % 3 == 0 {
            pattern::machine()
        } else if case % 3 == 1 {
            joypad::machine()
        } else {
            timer::machine()
        };
        let warmup = (rng.range(3) + 1) as usize;
        for _ in 0..warmup {
            let p = rng.pad();
            ref_m.step_frame(p, pattern::BUDGET).unwrap();
            fast_m.step_frame_fast(p, pattern::BUDGET).unwrap();
        }
        // Single-step an arbitrary count into the next frame (lands in body, delay slot, handler, etc.)
        let pre = rng.range(1200) + 1;
        let pad = rng.pad();
        ref_m.latch(pad);
        fast_m.latch(pad);
        for _ in 0..pre {
            let _ = ref_m.step();
            let _ = fast_m.step();
        }
        let budget = match case % 6 {
            0 => 0,
            1 => 1,
            2 => 5,
            3 => 37,
            4 => 1_000,
            _ => pattern::BUDGET,
        };
        let r_ref = ref_m.step_frame(pad, budget);
        let r_fast = fast_m.step_frame_fast(pad, budget);
        assert_eq!(
            r_ref, r_fast,
            "partial case {case} pre={pre} budget={budget}"
        );
        assert_identical(&ref_m, &fast_m, &format!("partial case {case}"));
    }
}

/// Build a synthetic video/controller/system program with configurable VI/SI/timer
/// parameters and a chosen spin loop variant.
fn build_spin_program(
    entry: u32,
    h_sync: u32,
    v_sync: u32,
    v_intr: u32,
    v_start: u32,
    v_end: u32,
    origin: u32,
    mi_mask_bits: u32,
    status_val: u32,
    compare_delta: Option<u32>,
    issue_si: bool,
    loop_kind: u32,
) -> (Vec<u32>, u32) {
    const LOAD: u32 = 0x8000_0180;
    const STATE: u32 = 0x8000_1800;
    const PKT: u32 = 0x8000_1900;

    // Minimal exception handler at 0x8000_0180: acknowledges VI, SI, and timer,
    // increments a RAM counter at STATE, and returns with ERET.
    let mut h = vec![
        lui(K1, 0xA440),
        sw(ZERO, 0x10, K1), // ack VI
        lui(K1, 0xA480),
        if issue_si { sw(ZERO, 0x18, K1) } else { NOP }, // ack SI if controller machine
        mfc0(K0, COMPARE),
        addiu(K0, K0, 1000),
        mtc0(K0, COMPARE), // clear IP7 and move compare away
        lui(K1, 0x8000),
        lw(K0, (STATE - 0x8000_0000) as i16, K1),
        addiu(K0, K0, 1),
        sw(K0, (STATE - 0x8000_0000) as i16, K1),
        ERET,
    ];
    let entry_off = ((entry & 0x1FFF_FFFF) - (LOAD & 0x1FFF_FFFF)) as usize / 4;
    assert!(h.len() <= entry_off);
    h.resize(entry_off, NOP);

    let vi_off = |r: u32| (r - VI_BASE) as i16;
    let mut m = vec![
        lui(S0, 0x8000),
        ori(S0, S0, (STATE & 0xFFFF) as u16),
        lui(S5, 0xA440),
        lui(S6, 0xA430),
        ori(T0, ZERO, (AA_REPLICATE | TYPE_RGBA5551) as u16),
        sw(T0, vi_off(VI_CTRL), S5),
        ori(T0, ZERO, (origin & 0xFFFF) as u16),
        sw(T0, vi_off(VI_ORIGIN), S5),
        ori(T0, ZERO, 4),
        sw(T0, vi_off(VI_WIDTH), S5),
        ori(T0, ZERO, v_intr as u16),
        sw(T0, vi_off(VI_V_INTR), S5),
        lui(T0, 16),
        ori(T0, T0, 20),
        sw(T0, vi_off(VI_H_VIDEO), S5),
        lui(T0, v_start as u16),
        ori(T0, T0, v_end as u16),
        sw(T0, vi_off(VI_V_VIDEO), S5),
        ori(T0, ZERO, 0x400),
        sw(T0, vi_off(VI_X_SCALE), S5),
        sw(T0, vi_off(VI_Y_SCALE), S5),
        ori(T0, ZERO, h_sync as u16),
        sw(T0, vi_off(VI_H_SYNC), S5),
        ori(T0, ZERO, mi_mask_bits as u16),
        sw(T0, 0x0C, S6),
    ];

    if let Some(delta) = compare_delta {
        m.extend([
            mfc0(T0, COUNT),
            ori(T1, ZERO, delta as u16),
            addu(T0, T0, T1),
            mtc0(T0, COMPARE),
        ]);
    }
    m.extend([
        ori(T0, ZERO, (status_val & 0xFFFF) as u16),
        mtc0(T0, STATUS),
        ori(T0, ZERO, v_sync as u16),
        sw(T0, vi_off(VI_V_SYNC), S5),
    ]);

    if issue_si {
        m.extend([
            lui(S1, 0xA480),
            lui(T3, 0xFF01),
            ori(T3, T3, 0x0401),
            sw(T3, 0x100, S0),
            sw(T3, 0x108, S0),
            sw(T3, 0x110, S0),
            sw(T3, 0x118, S0),
            lui(T3, 0xFE00),
            sw(T3, 0x120, S0),
            ori(T3, ZERO, 1),
            sw(T3, 0x13C, S0),
            ori(T3, ZERO, (PKT & 0xFFFF) as u16),
            sw(T3, 0, S1),
            lui(T4, 0x1FC0),
            ori(T4, T4, 0x07C0),
            sw(T4, 0x10, S1),
        ]);
    }

    let loop_start = m.len();
    let loop_pc = entry + 4 * loop_start as u32;
    match loop_kind {
        // 0: Exact sunset.elf MI[2] & 8 poll
        0 => {
            m.extend([
                ori(V0, S6, 8),
                lw(AT, 0, V0),
                andi(AT, AT, MI_VI as u16),
                beq(AT, ZERO, -3),
                NOP,
                sw(ZERO, 0x10, S5),
            ]);
        }
        // 1: Reloading MI address inside the loop (6 instrs)
        1 => {
            m.extend([
                lui(T0, 0xA430),
                lw(T0, 8, T0),
                andi(T0, T0, MI_VI as u16),
                sltiu(T0, T0, 1),
                bne_likely(T0, ZERO, -5),
                NOP,
                sw(ZERO, 0x10, S5),
            ]);
        }
        // 2: Poll SI_STATUS busy bit (then fall into MI poll)
        2 => {
            m.extend([
                lui(V0, 0xA480),
                ori(V0, V0, 0x18),
                lw(AT, 0, V0),
                andi(AT, AT, 1),
                bne(AT, ZERO, -3),
                NOP,
                ori(V0, S6, 8),
                lw(AT, 0, V0),
                andi(AT, AT, MI_VI as u16),
                beq(AT, ZERO, -3),
                NOP,
                sw(ZERO, 0x10, S5),
            ]);
        }
        // 3: Poll VI_V_CURRENT until it equals a target line
        3 => {
            let target_line = if v_sync >= 4 { 4 } else { 0 };
            m.extend([
                ori(T1, ZERO, target_line as u16),
                lw(T0, 0x10, S5),
                bne(T0, T1, -2),
                NOP,
                // Then wait for MI_VI
                lw(T0, 8, S6),
                andi(T0, T0, MI_VI as u16),
                beq(T0, ZERO, -3),
                NOP,
                sw(ZERO, 0x10, S5),
            ]);
        }
        // 4: RAM poll waiting for interrupt handler (pattern.rs style)
        4 => {
            m.extend([lw(T1, 0, S0), lw(T0, 0, S0), beq(T0, T1, -2), NOP]);
        }
        // 5: Delay-slot clobber-and-restore fixed-point loop
        5 => {
            m.extend([
                ori(V0, S6, 8),
                lw(T0, 0, V0),
                andi(T0, T0, MI_VI as u16),
                beq(T0, ZERO, -3),
                ori(T0, ZERO, 0x55), // delay slot overwrites T0, lw restores it next iter
                sw(ZERO, 0x10, S5),
            ]);
        }
        // 6: Unconditional J loop (exits only on scanout, IRQ or budget)
        6 => {
            m.extend([j_to(loop_pc), NOP]);
        }
        // 7: Signed branch family (BLEZ/BGTZ/BLTZ/BGEZ/BGEZL)
        _ => {
            m.extend([
                lw(T0, 8, S6),
                andi(T0, T0, MI_VI as u16),
                subu(T0, ZERO, T0), // 0 when MI_VI=0, -8 when MI_VI=8
                bgezl(T0, -4),
                NOP,
                sw(ZERO, 0x10, S5),
            ]);
        }
    }
    // Loop back to the spin after acknowledging
    let back_idx = m.len();
    m.push(beq(ZERO, ZERO, rel(back_idx, loop_start)));
    m.push(NOP);

    h.extend(m);
    (h, LOAD)
}

#[test]
fn randomized_differential_spin_loops_and_edges() {
    let mut rng = Rng(0x1234_5678_9abc_def0);
    for trial in 0..96 {
        let kseg1 = trial % 7 == 0;
        let entry = if kseg1 { 0xA000_0400 } else { 0x8000_0400 };
        let h_sync = match trial % 6 {
            0 => 0,  // 1 step per line!
            1 => 3,  // 4 steps per line
            2 => 15, // 16 steps per line
            3 => 63,
            4 => 255,
            _ => (rng.u32() & 0x7F) + 7,
        };
        let v_sync = match trial % 8 {
            0 => 0, // beam stopped
            1 => 1, // 1-line field
            2 => 5,
            _ => ((rng.u32() % 20) * 2 + 7) | 1,
        };
        let v_intr = match trial % 5 {
            0 => v_sync.saturating_sub(1), // even, reachable
            1 => 3,                        // odd, unreachable
            2 => v_sync + 4,               // past v_sync
            _ => (rng.u32() % (v_sync.max(2))) & !1,
        };
        let (v_start, v_end) = match trial % 9 {
            0 => (2, 0),          // v_end == 0 (no scanout)
            1 => (2, v_sync + 3), // v_end > v_sync (fault at line 0)
            2 => (2, 4),          // normal small window
            _ => {
                let end = if v_sync >= 4 {
                    ((rng.u32() % (v_sync / 2)) + 1) * 2
                } else {
                    0
                };
                (0, end)
            }
        };
        let origin = if trial % 17 == 0 {
            0x0000_FFF0 // bad scanout origin (out of RAM)
        } else {
            0x2000
        };
        let issue_si = trial % 3 == 0;
        let loop_kind = if issue_si && trial % 6 == 0 {
            2
        } else {
            (trial as u32) % 8
        };
        let enable_vi_irq = loop_kind == 4 || trial % 4 == 1;
        let mi_mask_bits = if enable_vi_irq { MI_MASK_SET_VI } else { 0 }
            | if issue_si && trial % 2 == 0 {
                si::MI_MASK_SET_SI
            } else {
                0
            };
        let enable_timer = trial % 5 == 2;
        let status_val = if enable_vi_irq || enable_timer {
            (if enable_vi_irq { IP2 } else { 0 })
                | (if enable_timer { IP_TIMER } else { 0 })
                | if trial % 11 == 0 { 0 } else { IE }
        } else {
            0
        };
        let compare_delta = if enable_timer || trial % 7 == 3 {
            Some((rng.u32() % 60) + 1)
        } else {
            None
        };

        let (img, load) = build_spin_program(
            entry,
            h_sync,
            v_sync,
            v_intr,
            v_start,
            v_end,
            origin,
            mi_mask_bits,
            status_val,
            compare_delta,
            issue_si,
            loop_kind,
        );

        let make = || {
            if issue_si {
                Machine::new_controller(&img, load, entry)
            } else {
                Machine::new_video(&img, load, entry)
            }
        };
        let mut ref_m = make();
        let mut fast_m = make();

        // Optional random single-step prefix (partial frame / delay slot / mid-loop).
        let pre = rng.range(45);
        for _ in 0..pre {
            let r1 = ref_m.step();
            let r2 = fast_m.step();
            assert_eq!(r1, r2, "trial {trial} pre-step");
            if r1.is_err() {
                break;
            }
        }
        if ref_m.fault().is_some() {
            continue;
        }

        for f in 0..3 {
            let pads = [rng.pad(), rng.pad(), rng.pad(), rng.pad()];
            if issue_si {
                ref_m.latch_four(pads);
                fast_m.latch_four(pads);
            }
            let budget = match (trial + f) % 7 {
                0 => 0,
                1 => 1,
                2 => 9,
                3 => 43,
                4 => 300,
                _ => 12_000,
            };
            let r_ref = ref_m.step_frame(pads[0], budget);
            let r_fast = fast_m.step_frame_fast(pads[0], budget);
            assert_eq!(
                r_ref, r_fast,
                "trial {trial} frame {f} (loop={loop_kind}, h_sync={h_sync}, v_sync={v_sync}, v_intr={v_intr}, v_end={v_end}, budget={budget})"
            );
            assert_identical(&ref_m, &fast_m, &format!("trial {trial} frame {f}"));
            if r_ref.is_err() {
                break;
            }
        }
    }
}

#[test]
fn non_foldable_and_tricky_loops_remain_exact() {
    const ENTRY: u32 = 0x8000_0400;

    // 1. Register-modifying counter loop (must NOT fold)
    let counter_loop = [
        ori(T0, ZERO, 100),
        ori(T1, ZERO, 0),
        addiu(T1, T1, 1),
        bne(T1, T0, -2),
        addiu(T2, T2, 3),
        lui(T3, 0xBFF0),
        sw(ZERO, 4, T3),
        beq(ZERO, ZERO, -8),
        NOP,
    ];
    diff_frames(
        Machine::new(&counter_loop, ENTRY),
        Machine::new(&counter_loop, ENTRY),
        5,
        2_000,
        false,
        10,
        "counter_loop",
    );

    // 2. Register rotation (period 2, not fixed point after 1 iter)
    let rotate_loop = [
        ori(T0, ZERO, 1),
        ori(T1, ZERO, 2),
        ori(T2, ZERO, 10),
        xor(T0, T0, T1),
        xor(T1, T0, T1),
        xor(T0, T0, T1),
        beq(ZERO, ZERO, -4),
        NOP,
    ];
    diff_frames(
        Machine::new(&rotate_loop, ENTRY),
        Machine::new(&rotate_loop, ENTRY),
        1,
        51,
        false,
        11,
        "rotate_loop",
    );

    // 3. MFC0 Count polling loop (time-dependent register read, must NOT fold)
    let count_loop = [
        mtc0(ZERO, STATUS),
        mtc0(ZERO, COUNT),
        ori(T1, ZERO, 30),
        mfc0(T0, COUNT),
        sltu(T2, T0, T1),
        bne(T2, ZERO, -3),
        NOP,
        lui(T3, 0xBFF0),
        sw(ZERO, 4, T3),
        beq(ZERO, ZERO, -9),
        NOP,
    ];
    diff_frames(
        Machine::new_system(&count_loop, ENTRY, ENTRY),
        Machine::new_system(&count_loop, ENTRY, ENTRY),
        5,
        2_000,
        false,
        12,
        "mfc0_count_loop",
    );

    // 4. Loop with overflow trap (ADD) on non-system machine -> must halt identically
    let overflow_loop = [
        lui(T0, 0x7FFF),
        ori(T0, T0, 0xFFFF),
        ori(T1, ZERO, 1),
        add(T2, T0, T1),
        beq(ZERO, ZERO, -2),
        NOP,
    ];
    diff_frames(
        Machine::new(&overflow_loop, ENTRY),
        Machine::new(&overflow_loop, ENTRY),
        1,
        100,
        false,
        13,
        "overflow_loop",
    );

    // 5. Loop reading unsupported VI register (VI_CTRL) -> must set Unsupported::Read
    let bad_read_loop = [lui(T0, 0xA440), lw(T1, 0, T0), beq(T1, ZERO, -2), NOP];
    diff_frames(
        Machine::new_video(&bad_read_loop, ENTRY, ENTRY),
        Machine::new_video(&bad_read_loop, ENTRY, ENTRY),
        1,
        100,
        false,
        14,
        "bad_read_loop",
    );

    // 6. Infinite pure loop on non-system machine -> exact Fault::Budget at every mod
    let inf_loop = [ori(T0, ZERO, 42), andi(T1, T0, 0xFF), beq(T1, T0, -2), NOP];
    for budget in [0u64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99, 100, 101, 102] {
        let mut r = Machine::new(&inf_loop, ENTRY);
        let mut f = Machine::new(&inf_loop, ENTRY);
        assert_eq!(
            r.step_frame(Pad::default(), budget),
            f.step_frame_fast(Pad::default(), budget),
            "inf_loop budget {budget}"
        );
        assert_identical(&r, &f, &format!("inf_loop budget {budget}"));
    }

    // 7. Loop with BLEZ/BGTZ/BLTZ/BGEZ + branch in delay slot or store in loop
    let store_loop = [
        lui(S0, 0x8000),
        ori(S0, S0, 0x2000),
        lw(T0, 0, S0),
        sw(T0, 0, S0),
        blez(T0, -3),
        NOP,
    ];
    diff_frames(
        Machine::new(&store_loop, ENTRY),
        Machine::new(&store_loop, ENTRY),
        1,
        73,
        false,
        15,
        "store_loop",
    );

    // 8. Loop with BGTZ / BLTZ / BGEZ
    let signed_loop = [addiu(T0, ZERO, -5), bltz(T0, -1), NOP];
    diff_frames(
        Machine::new(&signed_loop, ENTRY),
        Machine::new(&signed_loop, ENTRY),
        1,
        131,
        false,
        16,
        "bltz_loop",
    );
    let bgtz_loop = [ori(T0, ZERO, 5), bgtz(T0, -1), NOP];
    diff_frames(
        Machine::new(&bgtz_loop, ENTRY),
        Machine::new(&bgtz_loop, ENTRY),
        1,
        131,
        false,
        17,
        "bgtz_loop",
    );
    let bgez_loop = [ori(T0, ZERO, 0), bgez(T0, -1), NOP];
    diff_frames(
        Machine::new(&bgez_loop, ENTRY),
        Machine::new(&bgez_loop, ENTRY),
        1,
        131,
        false,
        18,
        "bgez_loop",
    );
}

fn patch_checkpoint_steps_and_count(
    buf: &mut [u8],
    steps: u64,
    count: u32,
    compare: u32,
    cause: u32,
) {
    // Checkpoint v2+ layout (see src/checkpoint.rs):
    // 0..4 magic, 4..8 format, 8..16 program, 16..272 gpr[32],
    // 272..280 hi, 280..288 lo, 288..296 pc, 296..304 next_pc,
    // 304..312 steps, 312..316 pad,
    // 316..352 cop0 (count, compare, status, cause, ...),
    // tail 8 bytes: FNV-1a checksum over everything before it.
    buf[304..312].copy_from_slice(&steps.to_be_bytes());
    buf[316..320].copy_from_slice(&count.to_be_bytes());
    buf[320..324].copy_from_slice(&compare.to_be_bytes());
    buf[328..332].copy_from_slice(&cause.to_be_bytes());
    let body_len = buf.len() - 8;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in &buf[..body_len] {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    buf[body_len..].copy_from_slice(&h.to_be_bytes());
}

#[test]
fn u64_steps_and_u32_count_wraparound_are_bit_identical() {
    let (img, load) = build_spin_program(
        0x8000_0400,
        31,
        15,
        12,
        2,
        12,
        0x2000,
        0,
        0, // interrupts disabled, so IP_TIMER still latches into Cause!
        None,
        false,
        0,
    );
    let mut base = Machine::new_video(&img, load, 0x8000_0400);
    // Advance past VI setup into the MI poll loop
    for _ in 0..40 {
        base.step().unwrap();
    }
    let mut ckpt = vec![0u8; base.checkpoint_size()];
    base.write_checkpoint(&mut ckpt).unwrap();

    let cases = [
        (u64::MAX - 5, u32::MAX - 2, 1u32, 0u32),
        (u64::MAX - 4, u32::MAX - 1, 0u32, 0u32),
        (u64::MAX - 1, 0u32, 0u32, 0u32),
        (u64::MAX, 100u32, 105u32, 0u32),
        (1000u64, u32::MAX - 3, 2u32, IP_TIMER), // IP_TIMER already set
        (1001u64, 50u32, 51u32, 0u32),           // match in 1 tick (1 step!)
        (1000u64, 50u32, 51u32, 0u32),           // match in 1 tick (2 steps!)
    ];
    for (i, &(steps, count, compare, cause)) in cases.iter().enumerate() {
        let mut patched = ckpt.clone();
        patch_checkpoint_steps_and_count(&mut patched, steps, count, compare, cause);
        let mut r = Machine::new_video(&img, load, 0x8000_0400);
        let mut f = Machine::new_video(&img, load, 0x8000_0400);
        r.restore_checkpoint(&patched).unwrap();
        f.restore_checkpoint(&patched).unwrap();
        let rr = r.step_frame(Pad::default(), 20_000);
        let rf = f.step_frame_fast(Pad::default(), 20_000);
        assert_eq!(rr, rf, "wrap case {i} result");
        assert_identical(&r, &f, &format!("wrap case {i}"));
    }
}

#[test]
fn ffi_oc_step_frame_fast_matches_oc_step_frame() {
    unsafe {
        let constructors: [(&str, extern "C" fn() -> *mut Machine, u32); 6] = [
            ("demo", ffi::oc_new_demo, 1_000),
            ("arith", ffi::oc_new_arith, 1_000),
            ("timer", ffi::oc_new_timer, 1_000),
            ("video", ffi::oc_new_video, 40_000),
            ("controller", ffi::oc_new_controller, 40_000),
            ("float", ffi::oc_new_float, 40_000),
        ];
        for (name, make, budget) in constructors {
            let a = make();
            let b = make();
            for frame in 0..8u32 {
                let pad = (frame.wrapping_mul(0x9e37_79b1)) ^ 0x8000_1234;
                if name == "controller" || name == "float" {
                    assert_eq!(
                        ffi::oc_latch_four(a, pad, pad.rotate_left(3), pad.rotate_left(7), pad ^ 1),
                        0
                    );
                    assert_eq!(
                        ffi::oc_latch_four(b, pad, pad.rotate_left(3), pad.rotate_left(7), pad ^ 1),
                        0
                    );
                }
                let sa = ffi::oc_step_frame(a, pad, budget);
                let sb = ffi::oc_step_frame_fast(b, pad, budget);
                assert_eq!(sa, sb, "ffi {name} frame {frame} steps");
                assert!(sa > 0);
                assert_eq!(
                    ffi::oc_digest(a),
                    ffi::oc_digest(b),
                    "ffi {name} frame {frame} digest"
                );
                assert_eq!(
                    ffi::oc_video_picture_hash(a),
                    ffi::oc_video_picture_hash(b),
                    "ffi {name} frame {frame} picture"
                );
            }
            // Also verify halted / zero-budget fault parity (-1).
            assert_eq!(ffi::oc_step_frame(a, 0, 0), -1);
            assert_eq!(ffi::oc_step_frame_fast(b, 0, 0), -1);
            assert_eq!(ffi::oc_digest(a), ffi::oc_digest(b));
            assert_eq!(ffi::oc_step_frame(a, 0, budget), -1);
            assert_eq!(ffi::oc_step_frame_fast(b, 0, budget), -1);
            ffi::oc_free(a);
            ffi::oc_free(b);
        }
    }
}

#[test]
fn sunset_elf_bit_identical_when_present() {
    let elf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sunset/out/sunset.elf");
    let Ok(bytes) = std::fs::read(&elf_path) else {
        return;
    };

    let mut ref_m = elf::load(&bytes).expect("load sunset.elf");
    let mut fast_m = elf::load(&bytes).expect("load sunset.elf");
    let mut rng = Rng(0x504e_5345_5400_0001);

    // 1. Full frames with varied 4-player inputs (including A/start/steering)
    for f in 0..30 {
        let pads = [rng.pad(), rng.pad(), rng.pad(), rng.pad()];
        assert!(ref_m.latch_four(pads));
        assert!(fast_m.latch_four(pads));
        let r_ref = ref_m.step_frame(pads[0], 400_000);
        let r_fast = fast_m.step_frame_fast(pads[0], 400_000);
        assert_eq!(r_ref, r_fast, "sunset frame {f} steps");
        assert!(r_ref.is_ok());
        assert_identical(&ref_m, &fast_m, &format!("sunset frame {f}"));
    }

    // 2. Partial-frame resumes (landing inside play, SI poll, MI poll, delay slots, and scanout edge)
    let base_snap = ref_m.snapshot();
    for (idx, &(pre_steps, budget)) in [
        (0u64, 0u64),
        (1, 1),
        (50, 100),
        (500, 400_000),
        (40_000, 10_000),
        (120_000, 10_000),
        (120_001, 400_000),
        (120_002, 400_000),
        (120_003, 400_000),
        (232_955, 400_000),
        (232_959, 400_000),
        (0, 232_959),
        (0, 232_960),
    ]
    .iter()
    .enumerate()
    {
        ref_m.restore(&base_snap).unwrap();
        fast_m.restore(&base_snap).unwrap();
        let pad = rng.pad();
        ref_m.latch(pad);
        fast_m.latch(pad);
        for _ in 0..pre_steps {
            ref_m.step().unwrap();
            fast_m.step().unwrap();
        }
        let r_ref = ref_m.step_frame(pad, budget);
        let r_fast = fast_m.step_frame_fast(pad, budget);
        assert_eq!(
            r_ref, r_fast,
            "sunset partial {idx} pre={pre_steps} budget={budget}"
        );
        assert_identical(&ref_m, &fast_m, &format!("sunset partial {idx}"));
    }

    // 3. FFI oc_load_elf + oc_step_frame_fast parity
    unsafe {
        let a = ffi::oc_load_elf(bytes.as_ptr(), bytes.len());
        let b = ffi::oc_load_elf(bytes.as_ptr(), bytes.len());
        assert!(!a.is_null() && !b.is_null());
        for f in 0..6u32 {
            let p = f.wrapping_mul(0x1020_3040) ^ 0x8000_0000;
            assert_eq!(
                ffi::oc_step_frame(a, p, 400_000),
                ffi::oc_step_frame_fast(b, p, 400_000)
            );
            assert_eq!(ffi::oc_digest(a), ffi::oc_digest(b));
            assert_eq!(ffi::oc_video_picture_hash(a), ffi::oc_video_picture_hash(b));
        }
        ffi::oc_free(a);
        ffi::oc_free(b);
    }

    // 4. Verify Fault::Halted parity after budget exhaustion
    ref_m.restore(&base_snap).unwrap();
    fast_m.restore(&base_snap).unwrap();
    assert_eq!(
        ref_m.step_frame(Pad::default(), 5),
        Err(Fault::Budget { steps: 5 })
    );
    assert_eq!(
        fast_m.step_frame_fast(Pad::default(), 5),
        Err(Fault::Budget { steps: 5 })
    );
    assert_eq!(
        ref_m.step_frame(Pad::default(), 400_000),
        Err(Fault::Halted)
    );
    assert_eq!(
        fast_m.step_frame_fast(Pad::default(), 400_000),
        Err(Fault::Halted)
    );
}

#[test]
fn four_player_elf_bit_identical_when_present() {
    let elf_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sunset/out/four.elf");
    let Ok(bytes) = std::fs::read(&elf_path) else {
        return;
    };

    let mut ref_m = elf::load(&bytes).expect("load four.elf");
    let mut fast_m = elf::load(&bytes).expect("load four.elf");
    let mut rng = Rng(0x464f_5552_0000_0001);

    for f in 0..24 {
        let pads = [rng.pad(), rng.pad(), rng.pad(), rng.pad()];
        assert!(ref_m.latch_four(pads));
        assert!(fast_m.latch_four(pads));
        let r_ref = ref_m.step_frame(pads[0], 400_000);
        let r_fast = fast_m.step_frame_fast(pads[0], 400_000);
        assert_eq!(r_ref, r_fast, "four.elf frame {f} steps");
        assert!(r_ref.is_ok());
        assert_identical(&ref_m, &fast_m, &format!("four.elf frame {f}"));
    }

    // Also check 4 MiB RDRAM machine parity (ensures idle folding uses ram.len()).
    let mut r4 = elf::load_ram(&bytes, 4).expect("load four.elf 4 MiB");
    let mut f4 = elf::load_ram(&bytes, 4).expect("load four.elf 4 MiB");
    for f in 0..4 {
        let pads = [rng.pad(), rng.pad(), rng.pad(), rng.pad()];
        assert!(r4.latch_four(pads));
        assert!(f4.latch_four(pads));
        assert_eq!(
            r4.step_frame(pads[0], 400_000),
            f4.step_frame_fast(pads[0], 400_000),
            "four.elf 4MiB frame {f}"
        );
        assert_eq!(r4.digest(), f4.digest(), "four.elf 4MiB digest {f}");
        assert_eq!(
            r4.picture().map(|p| p.hash()),
            f4.picture().map(|p| p.hash()),
            "four.elf 4MiB pic {f}"
        );
    }

    // Partial-frame resumes on four.elf too
    let base_snap = ref_m.snapshot();
    for (idx, &(pre_steps, budget)) in [
        (0u64, 0u64),
        (1, 1),
        (100, 400_000),
        (60_000, 15_000),
        (140_001, 400_000),
        (232_958, 400_000),
        (0, 232_959),
    ]
    .iter()
    .enumerate()
    {
        ref_m.restore(&base_snap).unwrap();
        fast_m.restore(&base_snap).unwrap();
        let pads = [rng.pad(), rng.pad(), rng.pad(), rng.pad()];
        ref_m.latch_four(pads);
        fast_m.latch_four(pads);
        for _ in 0..pre_steps {
            ref_m.step().unwrap();
            fast_m.step().unwrap();
        }
        let r_ref = ref_m.step_frame(pads[0], budget);
        let r_fast = fast_m.step_frame_fast(pads[0], budget);
        assert_eq!(r_ref, r_fast, "four.elf partial {idx}");
        assert_identical(&ref_m, &fast_m, &format!("four.elf partial {idx}"));
    }
}

#[test]
#[ignore]
fn measure_native_speedup() {
    use std::time::Instant;

    let bench = |name: &str, make: &dyn Fn() -> Machine, frames: usize, budget: u64, four: bool| {
        let mut r = make();
        let mut f = make();
        let pad_at = |i: usize| -> [Pad; 4] {
            let mk = |k: usize| {
                let w = ((i.wrapping_mul(37 + k * 13) & 0xFFFF) as u32)
                    | if (i + k) % 3 == 0 { 0x8000_0000 } else { 0 };
                Pad {
                    buttons: (w >> 16) as u16,
                    x: (w >> 8) as i8,
                    y: w as i8,
                }
            };
            [mk(0), mk(1), mk(2), mk(3)]
        };
        // Warmup
        for i in 0..5 {
            let p = pad_at(i);
            if four {
                r.latch_four(p);
                f.latch_four(p);
            }
            assert_eq!(r.step_frame(p[0], budget), f.step_frame_fast(p[0], budget));
        }

        let t0 = Instant::now();
        let mut ref_steps = 0u64;
        for i in 0..frames {
            let p = pad_at(i + 5);
            if four {
                r.latch_four(p);
            }
            ref_steps += r.step_frame(p[0], budget).unwrap();
        }
        let dt_ref = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut fast_steps = 0u64;
        for i in 0..frames {
            let p = pad_at(i + 5);
            if four {
                f.latch_four(p);
            }
            fast_steps += f.step_frame_fast(p[0], budget).unwrap();
        }
        let dt_fast = t1.elapsed().as_secs_f64();

        assert_eq!(ref_steps, fast_steps, "{name} step count mismatch");
        assert_identical(&r, &f, name);
        let ref_ms = dt_ref * 1000.0 / frames as f64;
        let fast_ms = dt_fast * 1000.0 / frames as f64;
        let speedup = dt_ref / dt_fast;
        println!(
            "native {name:<12}: ref={ref_ms:6.3} ms/f ({:7.1} fps) | fast={fast_ms:6.3} ms/f ({:7.1} fps) | speedup={speedup:5.2}x | steps/f={}",
            frames as f64 / dt_ref,
            frames as f64 / dt_fast,
            ref_steps / frames as u64,
        );
    };

    bench("demo", &program::machine, 20_000, 1_000, false);
    bench("arith", &arith::machine, 10_000, 1_000, false);
    bench("timer", &timer::machine, 10_000, timer::BUDGET, false);
    bench("video", &pattern::machine, 400, pattern::BUDGET, false);
    bench("controller", &joypad::machine, 400, pattern::BUDGET, true);

    for (label, rel_path) in [
        ("sunset.elf", "../sunset/out/sunset.elf"),
        ("four.elf", "../sunset/out/four.elf"),
    ] {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel_path);
        if let Ok(bytes) = std::fs::read(&path) {
            bench(label, &|| elf::load(&bytes).unwrap(), 240, 400_000, true);
        }
    }
}

#[test]
fn linear_counter_delay_loops_fold_bit_identically() {
    use longcouch_64::asm::*;
    use longcouch_64::cartridge;

    fn make_cart(loop_setup: &[u32], loop_body: &[u32]) -> Vec<u8> {
        let mut c = vec![
            lui(T0, 0xA440),
            ori(T1, ZERO, 0x0002),
            sw(T1, 0x00, T0), // VI_CTRL
            lui(T1, 0x0010),
            sw(T1, 0x04, T0), // VI_ORIGIN
            ori(T1, ZERO, 320),
            sw(T1, 0x08, T0), // VI_WIDTH
            ori(T1, ZERO, 0x0200),
            sw(T1, 0x0C, T0), // VI_INTR
            ori(T1, ZERO, 525),
            sw(T1, 0x18, T0), // VI_V_SYNC
            ori(T1, ZERO, 60),
            sw(T1, 0x1C, T0), // VI_H_SYNC
            ori(T1, ZERO, 320),
            sw(T1, 0x24, T0), // VI_H_VIDEO
            ori(T1, ZERO, 480),
            sw(T1, 0x28, T0), // VI_V_VIDEO
            ori(T1, ZERO, 0x0400),
            sw(T1, 0x30, T0), // VI_X_SCALE
            sw(T1, 0x34, T0), // VI_Y_SCALE
        ];
        c.extend_from_slice(loop_setup);
        c.extend_from_slice(loop_body);
        // After the counter loop exits, increment S0 and spin forever.
        c.extend([addiu(S0, S0, 1), beq(ZERO, ZERO, -1), 0]);
        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
        for (i, w) in c.iter().enumerate() {
            rom[0x1000 + i * 4..0x1000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        rom
    }

    let bnel = |rs: u32, rt: u32, off: i16| (21 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let bgtz = |rs: u32, off: i16| (7 << 26) | (rs << 21) | (off as u16 as u32);
    let bgez = |rs: u32, off: i16| (1 << 26) | (rs << 21) | (1 << 16) | (off as u16 as u32);

    let cases: Vec<(&str, Vec<u32>, Vec<u32>, u64)> = vec![
        // 1. DKR's exact pattern: addiu v0, v0, 4; bne v0, v1, -2; nop
        (
            "dkr_addiu_bne_nop",
            vec![ori(V0, ZERO, 0), lui(V1, 0x0002), ori(V1, V1, 0x0000)],
            vec![addiu(V0, V0, 4), bne(V0, V1, -2), 0],
            1,
        ),
        // 2. Delay-slot increment: bne v0, v1, -1; addiu v0, v0, 4
        (
            "delay_slot_addiu_bne",
            vec![ori(V0, ZERO, 0), ori(V1, ZERO, 4000)],
            vec![bne(V0, V1, -1), addiu(V0, V0, 4)],
            1,
        ),
        // 3. Branch-likely BNEL with odd negative step and 32-bit wrap-around across 0
        (
            "bnel_wrap_negative",
            vec![ori(V0, ZERO, 300), addiu(V1, ZERO, -300)],
            vec![addiu(V0, V0, -3), bnel(V0, V1, -2), 0],
            1,
        ),
        // 4. Non-divisible step (even step from 0 toward odd target -> infinite until VI frame ends)
        (
            "non_divisible_infinite",
            vec![ori(V0, ZERO, 0), ori(V1, ZERO, 5)],
            vec![addiu(V0, V0, 4), bne(V0, V1, -2), 0],
            0,
        ),
        // 5. BGTZ countdown
        (
            "bgtz_countdown",
            vec![ori(V0, ZERO, 2001)],
            vec![addiu(V0, V0, -2), bgtz(V0, -2), 0],
            1,
        ),
        // 6. BGEZ delay-slot countdown
        (
            "bgez_delay_countdown",
            vec![ori(V0, ZERO, 2000)],
            vec![bgez(V0, -1), addiu(V0, V0, -3)],
            1,
        ),
    ];

    for (name, setup, body, expect_s0) in cases {
        let rom = make_cart(&setup, &body);
        let mut fast = cartridge::load(&rom, 4).unwrap();
        let mut slow = cartridge::load(&rom, 4).unwrap();
        let mut folded = 0u64;
        for f in 0..8 {
            let rf = fast.step_frame_fast(Pad::default(), 200_000).unwrap();
            let rs = slow.step_frame(Pad::default(), 200_000).unwrap();
            assert_eq!(rf, rs, "{name} frame {f} steps");
            assert_identical(&slow, &fast, &format!("{name} frame {f}"));
            folded += fast.frame_profile().idle_steps;
        }
        assert!(folded > 500, "{name}: expected folding, got {folded}");
        assert_eq!(fast.cpu().gpr[S0 as usize], expect_s0, "{name}: exit marker");
    }
}

#[test]
fn interlaced_even_vsync_idle_loops_fold_bit_identically() {
    use longcouch_64::asm::*;
    use longcouch_64::cartridge;

    fn make_interlaced_cart(v_sync: u16, v_intr: u16, v_video: u16, poll_vcurrent: bool) -> Vec<u8> {
        let mut c = vec![
            lui(T0, 0xA440),
            ori(T1, ZERO, 0x0002),
            sw(T1, 0x00, T0), // VI_CTRL
            lui(T1, 0x0010),
            sw(T1, 0x04, T0), // VI_ORIGIN
            ori(T1, ZERO, 320),
            sw(T1, 0x08, T0), // VI_WIDTH
            ori(T1, ZERO, v_intr),
            sw(T1, 0x0C, T0), // VI_INTR
            ori(T1, ZERO, v_sync),
            sw(T1, 0x18, T0), // VI_V_SYNC (even -> interlaced)
            ori(T1, ZERO, 60),
            sw(T1, 0x1C, T0), // VI_H_SYNC
            ori(T1, ZERO, 320),
            sw(T1, 0x24, T0), // VI_H_VIDEO
            ori(T1, ZERO, v_video),
            sw(T1, 0x28, T0), // VI_V_VIDEO
            ori(T1, ZERO, 0x0400),
            sw(T1, 0x30, T0), // VI_X_SCALE
            sw(T1, 0x34, T0), // VI_Y_SCALE
        ];
        if poll_vcurrent {
            // Poll VI_V_CURRENT until it equals 0x100, then spin forever.
            c.extend([
                ori(T2, ZERO, 0x0100),
                lw(V0, 0x10, T0),
                bne(V0, T2, -2),
                0,
                addiu(S0, S0, 1),
                beq(ZERO, ZERO, -1),
                0,
            ]);
        } else {
            // Pure infinite idle loop across multiple interlaced fields.
            c.extend([beq(ZERO, ZERO, -1), 0]);
        }
        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
        for (i, w) in c.iter().enumerate() {
            rom[0x1000 + i * 4..0x1000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        rom
    }

    let cases = [
        ("pd_even_intr", 0x020C, 0x0200, 0x01E0, false),
        ("pd_odd_intr", 0x020C, 0x0201, 0x01E0, false),
        ("wrap_line_intr", 0x020C, 0x020C, 0x020C, false),
        ("zero_intr", 0x020C, 0x0000, 0x01E0, false),
        ("small_even_vsync", 0x0008, 0x0006, 0x0008, false),
        ("poll_vcurrent_interlaced", 0x020C, 0x0200, 0x01E0, true),
    ];

    for (name, v_sync, v_intr, v_video, poll_vc) in cases {
        let rom = make_interlaced_cart(v_sync, v_intr, v_video, poll_vc);
        let mut fast = cartridge::load(&rom, 4).unwrap();
        let mut slow = cartridge::load(&rom, 4).unwrap();
        let mut folded = 0u64;
        for f in 0..8 {
            let rf = fast.step_frame_fast(Pad::default(), 200_000).unwrap();
            let rs = slow.step_frame(Pad::default(), 200_000).unwrap();
            assert_eq!(rf, rs, "{name} frame {f} steps");
            assert_identical(&slow, &fast, &format!("{name} frame {f}"));
            folded += fast.frame_profile().idle_steps;
        }
        assert!(folded > 500, "{name}: expected folding, got {folded}");
        if poll_vc {
            assert_eq!(fast.cpu().gpr[S0 as usize], 1, "{name}: exit marker");
        }
    }
}

#[test]
fn rsp_delay_slot_guaranteed_quiet_steps_matches_single_stepping() {
    use longcouch_64::rsp::{Rsp, CLR_HALT};

    // RSP program exercising a branch + safe delay slot (loop) ending in BREAK.
    let mut rsp_fast = Rsp::new();
    let prog: [u32; 7] = [
        0x2401_000A, // 0x00: addiu $1, $0, 10
        0x2402_0000, // 0x04: addiu $2, $0, 0
        0x1420_FFFE, // 0x08: bne   $1, $0, 0x04 (delay slot at 0x0C)
        0x2421_FFFF, // 0x0C: addiu $1, $1, -1  (safe non-branch delay slot)
        0x2442_0005, // 0x10: addiu $2, $2, 5
        0x0000_000D, // 0x14: break
        0x0000_0000, // 0x18: nop
    ];
    for (i, w) in prog.iter().enumerate() {
        rsp_fast.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    let mut mi_f = 0u32;
    rsp_fast.write_reg(longcouch_64::rsp::SP_STATUS, CLR_HALT, 4096, &mut mi_f).unwrap();
    let mut rsp_slow = rsp_fast.clone();

    // Advance both into the delay slot (3 ticks: 0x00, 0x04, 0x08 -> pc=0x0C, next_pc=0x04).
    let mut ram_f = vec![0u8; 4096];
    let mut ram_s = vec![0u8; 4096];
    let mut mi_s = mi_f;
    for _ in 0..3 {
        rsp_fast.tick(&mut ram_f, &mut mi_f).unwrap();
        rsp_slow.tick(&mut ram_s, &mut mi_s).unwrap();
    }
    assert_eq!(rsp_fast.pc, 0x0C);
    assert_eq!(rsp_fast.next_pc, 0x04);

    // Must report exact 5 safe quiet steps directly from the delay slot (1 delay + 4 from 0x04
    // before the fallthrough path can reach BREAK at 0x14) and match single-stepping bit-for-bit.
    let safe = rsp_fast.guaranteed_quiet_steps();
    assert_eq!(safe, 5);
    rsp_fast.run_quiet_unchecked(u64::from(safe));
    for _ in 0..safe {
        rsp_slow.tick(&mut ram_s, &mut mi_s).unwrap();
    }
    assert_eq!(rsp_fast, rsp_slow);
    assert_eq!(mi_f, mi_s);
}

#[test]
fn libultra_cache_and_compare_counter_loops_fold_bit_exact() {
    use longcouch_64::cartridge;

    let cache_op = |base: u32, op_code: u32, off: i16| -> u32 {
        (47 << 26) | (base << 21) | (op_code << 16) | (off as u16 as u32)
    };
    let sltu_op = |rd: u32, rs: u32, rt: u32| -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 43 };
    let slt_op = |rd: u32, rs: u32, rt: u32| -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 42 };
    let slti_op = |rt: u32, rs: u32, imm: i16| -> u32 {
        (10 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
    };
    let beql_op = |rs: u32, rt: u32, off: i16| -> u32 {
        (20 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32)
    };

    let make_cart = |body: &[u32]| -> Vec<u8> {
        let mut c = vec![
            lui(T0, 0xA440),
            ori(T1, ZERO, 0x0302),
            sw(T1, 0x00, T0),
            lui(T1, 0x0010),
            sw(T1, 0x04, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x08, T0),
            ori(T1, ZERO, 0x0200),
            sw(T1, 0x0C, T0),
            ori(T1, ZERO, 0x020D),
            sw(T1, 0x18, T0),
            ori(T1, ZERO, 60),
            sw(T1, 0x1C, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x24, T0),
            ori(T1, ZERO, 0x01E0),
            sw(T1, 0x28, T0),
            ori(T1, ZERO, 0x0400),
            sw(T1, 0x30, T0),
            sw(T1, 0x34, T0),
        ];
        c.extend_from_slice(body);
        c.extend([addiu(S7, S7, 1), beq(ZERO, ZERO, -1), 0]);
        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
        for (i, w) in c.iter().enumerate() {
            rom[0x1000 + i * 4..0x1000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        rom
    };

    // 1. Exact libultra osWritebackDCacheAll pattern in KSEG0 (0x8000_0000..0x8000_2000, +16)
    let kseg0_cache = [
        lui(T0, 0x8000),
        lui(T1, 0x8000),
        ori(T1, T1, 0x2000),
        cache_op(T0, 1, 0),
        sltu_op(AT, T0, T1),
        bne(AT, ZERO, -3),
        addiu(T0, T0, 16),
    ];
    // 2. KUSEG unsigned wrap boundary: 0x7FFF_F800 -> crosses 0x8000_0000!
    let kuseg_wrap = [
        lui(T0, 0x7FFF),
        ori(T0, T0, 0xF800),
        lui(T1, 0x8000),
        ori(T1, T1, 0x0400),
        cache_op(T0, 0x19, 0),
        sltu_op(AT, T0, T1),
        bne(AT, ZERO, -3),
        addiu(T0, T0, 16),
    ];
    // 3. KSEG1 wrap past 0xFFFF_FFFF -> 0x0000_0000 with SLTU + BNEL!
    let kseg1_wrap = [
        lui(T0, 0xFFFF),
        ori(T0, T0, 0xF800),
        lui(T1, 0xFFFF),
        ori(T1, T1, 0xFFF0),
        cache_op(T0, 1, 0),
        sltu_op(AT, T0, T1),
        bne_likely(AT, ZERO, -3),
        addiu(T0, T0, 16),
    ];
    // 4. Signed countdown: ADDIU before SLT, BEQL (v >= lim, negative delta)
    let signed_down = [
        ori(T0, ZERO, 400),
        ori(T1, ZERO, 12),
        addiu(T0, T0, -7),
        slt_op(AT, T0, T1),
        beql_op(AT, ZERO, -3),
        0,
    ];
    // 5. SLTI immediate upper bound with positive delta (+3)
    let slti_up = [
        addiu(T0, ZERO, -300),
        slti_op(AT, T0, 300),
        bne(AT, ZERO, -2),
        addiu(T0, T0, 3),
    ];
    // 6. Unsigned <= (SLTU lim, r + BEQ) in KSEG0 with positive delta (+32, osInvalICache)
    let icache_le = [
        lui(T0, 0x8001),
        lui(T1, 0x8001),
        ori(T1, T1, 0x3FE0),
        cache_op(T0, 0x10, 0),
        sltu_op(AT, T1, T0),
        beq(AT, ZERO, -3),
        addiu(T0, T0, 32),
    ];

    for (name, prog) in [
        ("kseg0_cache", &kseg0_cache[..]),
        ("kuseg_wrap", &kuseg_wrap[..]),
        ("kseg1_wrap", &kseg1_wrap[..]),
        ("signed_down", &signed_down[..]),
        ("slti_up", &slti_up[..]),
        ("icache_le", &icache_le[..]),
    ] {
        let rom = make_cart(prog);
        let mut fast = cartridge::load(&rom, 4).unwrap();
        let mut slow = cartridge::load(&rom, 4).unwrap();
        // Run frame 0 with tight partial steps AND full frame to test boundary exactness.
        let rf = fast.step_frame_fast(Pad::default(), 200_000).unwrap();
        let rs = slow.step_frame(Pad::default(), 200_000).unwrap();
        assert_eq!(rf, rs, "{name} frame 0 steps");
        assert_identical(&slow, &fast, &format!("{name} frame 0"));
        assert_eq!(fast.cpu().gpr[S7 as usize], 1, "{name} did not exit loop");
        assert!(
            fast.frame_profile().idle_steps > 200,
            "{name} expected idle folding, got {}",
            fast.frame_profile().idle_steps
        );
    }
}

#[test]
fn branching_polling_mfc0_count_and_status_loops_fold_bit_exact() {
    use longcouch_64::cartridge;

    let sltu_op = |rd: u32, rs: u32, rt: u32| -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 43 };
    let lbu_op = |rt: u32, off: i16, rs: u32| -> u32 {
        (36 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32)
    };
    let make_cart = |body: &[u32]| -> Vec<u8> {
        let mut c = vec![
            lui(T0, 0xA440),
            ori(T1, ZERO, 0x0302),
            sw(T1, 0x00, T0),
            lui(T1, 0x0010),
            sw(T1, 0x04, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x08, T0),
            ori(T1, ZERO, 0x0200),
            sw(T1, 0x0C, T0),
            ori(T1, ZERO, 0x020D),
            sw(T1, 0x18, T0),
            ori(T1, ZERO, 120),
            sw(T1, 0x1C, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x24, T0),
            ori(T1, ZERO, 0x01E0),
            sw(T1, 0x28, T0),
            ori(T1, ZERO, 0x0400),
            sw(T1, 0x30, T0),
            sw(T1, 0x34, T0),
        ];
        c.extend_from_slice(body);
        c.extend([addiu(S7, S7, 1), beq(ZERO, ZERO, -1), 0]);
        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
        for (i, w) in c.iter().enumerate() {
            rom[0x1000 + i * 4..0x1000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        rom
    };

    // 1. Multi-flag forward-branching polling loop (16 words, 12 dynamic steps skipping 2 JALs).
    let branching_poll = [
        lui(S0, 0x8002),
        sw(ZERO, 0, S0),
        ori(S1, ZERO, 1),
        sw(S1, 4, S0),
        // Loop start (16 words -> back_bytes = 60):
        lw(A0, 0, S0),
        beq(A0, ZERO, 3), // taken -> skips JAL
        NOP,
        jal(0x8000_1000),
        NOP,
        lbu_op(V0, 7, S0), // reads 1
        bne(V0, ZERO, 3),  // taken -> skips JAL
        NOP,
        jal(0x8000_1000),
        NOP,
        lw(V0, 0, S0),
        beq(V0, ZERO, -12),
        NOP,
    ];

    // 2. Cartridge `osGetCount()` delta poll: `while ((COUNT - start) < 4000) {}`
    let count_delta_poll = [
        ori(S2, ZERO, 4000),
        mfc0(S1, COUNT),
        mfc0(T0, COUNT),
        subu(T1, T0, S1),
        sltu_op(AT, T1, S2),
        bne(AT, ZERO, -4),
        NOP,
    ];

    // 3. Cartridge `MFC0 COUNT` crossing 0x7FFF_FFFF -> 0x8000_0000 sign half-interval!
    let count_half_wrap = [
        lui(T0, 0x7FFF),
        ori(T0, T0, 0xFC00),
        mtc0(T0, COUNT),
        ori(S2, ZERO, 3000),
        mfc0(S1, COUNT),
        mfc0(T0, COUNT),
        subu(T1, T0, S1),
        sltu_op(AT, T1, S2),
        bne(AT, ZERO, -4),
        NOP,
    ];

    // 4. Balanced `osSetIntMask()` (`MFC0 STATUS` -> mask -> `MTC0 STATUS` -> restore) poll.
    let status_balanced_poll = [
        lui(T0, 0x2400),
        ori(T0, T0, 0xFF01),
        mtc0(T0, STATUS),
        lui(S0, 0x8002),
        sw(ZERO, 0, S0),
        // Loop: save STATUS, mask IE, load flag, restore STATUS, branch back
        mfc0(T1, STATUS),
        addiu(T2, ZERO, -2), // 0xFFFF_FFFE
        and(T2, T1, T2),
        mtc0(T2, STATUS),
        lw(T3, 0, S0),
        mtc0(T1, STATUS),
        beq(T3, ZERO, -7),
        NOP,
    ];

    for (name, prog, expect_exit) in [
        ("branching_poll", &branching_poll[..], false),
        ("count_delta_poll", &count_delta_poll[..], true),
        ("count_half_wrap", &count_half_wrap[..], true),
        ("status_balanced_poll", &status_balanced_poll[..], false),
    ] {
        let rom = make_cart(prog);
        let mut fast = cartridge::load(&rom, 4).unwrap();
        let mut slow = cartridge::load(&rom, 4).unwrap();
        for f in 0..3 {
            let rf = fast.step_frame_fast(Pad::default(), 200_000).unwrap();
            let rs = slow.step_frame(Pad::default(), 200_000).unwrap();
            assert_eq!(rf, rs, "{name} frame {f} steps");
            assert_identical(&slow, &fast, &format!("{name} frame {f}"));
        }
        if expect_exit {
            assert_eq!(fast.cpu().gpr[S7 as usize], 1, "{name} did not exit loop");
        }
        assert!(
            fast.frame_profile().idle_steps > 500,
            "{name} expected idle folding, got {}",
            fast.frame_profile().idle_steps
        );
    }
}

#[test]
fn os_get_count_leaf_callee_polling_folds_bit_exact() {
    use longcouch_64::cartridge;

    let sltu_op = |rd: u32, rs: u32, rt: u32| -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 43 };
    let slt_op = |rd: u32, rs: u32, rt: u32| -> u32 { (rs << 21) | (rt << 16) | (rd << 11) | 42 };
    const JR_RA: u32 = 0x03E0_0008;
    const ENTRY: u32 = 0x8000_1000;
    const CALLEE_3W: u32 = 0x8000_1400; // mfc0 $v0, COUNT; jr $ra; nop
    const CALLEE_2W: u32 = 0x8000_1420; // jr $ra; mfc0 $v0, COUNT
    const CALLEE_BAD: u32 = 0x8000_1440; // mfc0 $v0, COUNT; jr $ra; addiu $t7, $t7, 1 (impure!)
    const HANDLER: u32 = 0x8000_0180;

    let build_rom = |body: &[u32], install_timer_irq: bool| -> Vec<u8> {
        let mut c = vec![
            lui(T0, 0xA440),
            ori(T1, ZERO, 0x0302),
            sw(T1, 0x00, T0),
            lui(T1, 0x0010),
            sw(T1, 0x04, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x08, T0),
            ori(T1, ZERO, 0x0200),
            sw(T1, 0x0C, T0),
            ori(T1, ZERO, 0x020D),
            sw(T1, 0x18, T0),
            ori(T1, ZERO, 120),
            sw(T1, 0x1C, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x24, T0),
            ori(T1, ZERO, 0x01E0),
            sw(T1, 0x28, T0),
            ori(T1, ZERO, 0x0400),
            sw(T1, 0x30, T0),
            sw(T1, 0x34, T0),
        ];
        if install_timer_irq {
            // Install minimal timer handler at 0x8000_0180 that bumps S6 and moves COMPARE far away.
            let handler_words = [
                addiu(S6, S6, 1),
                mfc0(K0, COMPARE),
                lui(K1, 0x0010),
                addu(K0, K0, K1),
                mtc0(K0, COMPARE),
                ERET,
            ];
            c.push(lui(T8, 0x8000));
            for (idx, &w) in handler_words.iter().enumerate() {
                c.push(lui(T9, (w >> 16) as u16));
                c.push(ori(T9, T9, w as u16));
                c.push(sw(T9, (HANDLER - 0x8000_0000) as i16 + (idx as i16) * 4, T8));
            }
        }
        c.extend_from_slice(body);
        c.extend([addiu(S7, S7, 1), beq(ZERO, ZERO, -1), NOP]);

        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&ENTRY.to_be_bytes());
        let put = |rom: &mut [u8], addr: u32, words: &[u32]| {
            let base = 0x1000 + (addr - ENTRY) as usize;
            for (i, &w) in words.iter().enumerate() {
                rom[base + i * 4..base + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            }
        };
        put(&mut rom, ENTRY, &c);
        put(&mut rom, CALLEE_3W, &[mfc0(V0, COUNT), JR_RA, NOP]);
        put(&mut rom, CALLEE_2W, &[JR_RA, mfc0(V0, COUNT)]);
        put(&mut rom, CALLEE_BAD, &[mfc0(V0, COUNT), JR_RA, addiu(T7, T7, 1)]);
        rom
    };

    // 1. Canonical 3-word LibUltra `osGetCount` (`mfc0 v0, COUNT; jr ra; nop`), delta < 4000.
    let prog_3w = [
        ori(S2, ZERO, 4000),
        jal(CALLEE_3W),
        NOP,
        or(S1, V0, ZERO),
        // Loop (6 caller words + 3 callee steps = 9 steps/iter):
        jal(CALLEE_3W),
        NOP,
        subu(V0, V0, S1), // clobbers V0 in place (common GCC/IDO output)
        sltu_op(AT, V0, S2),
        bne(AT, ZERO, -5),
        NOP,
    ];

    // 2. Scheduled 2-word `osGetCount` (`jr ra; mfc0 v0, COUNT`), sltu clobbers V0 too.
    let prog_2w = [
        ori(S2, ZERO, 3500),
        jal(CALLEE_2W),
        NOP,
        or(S1, V0, ZERO),
        jal(CALLEE_2W),
        NOP,
        subu(V0, V0, S1),
        sltu_op(V0, V0, S2),
        bne(V0, ZERO, -5),
        NOP,
    ];

    // 3. Direct signed `BLTZ` wait loop: `while ((s32)(osGetCount() - target) < 0) {}`
    let prog_bltz = [
        jal(CALLEE_3W),
        NOP,
        addiu(S1, V0, 2700),
        jal(CALLEE_3W),
        NOP,
        subu(T0, V0, S1),
        bltz(T0, -4),
        NOP,
    ];

    // 4. Signed `SLT` wait loop crossing 0x7FFF_FFFF -> 0x8000_0000 and u32::MAX -> 0 wrap!
    let prog_wrap = [
        lui(T0, 0xFFFF),
        ori(T0, T0, 0xF800),
        mtc0(T0, COUNT),
        ori(S2, ZERO, 5000),
        jal(CALLEE_2W),
        NOP,
        or(S1, V0, ZERO),
        jal(CALLEE_2W),
        NOP,
        subu(T1, V0, S1),
        slt_op(AT, T1, S2),
        bne(AT, ZERO, -5),
        NOP,
    ];

    // 5. COP0 COMPARE interrupt fires mid-spin -> must wake up at exact cycle, run handler, finish spin!
    let prog_timer_irq = [
        mfc0(T0, COUNT),
        addiu(T0, T0, 1200),
        mtc0(T0, COMPARE),
        ori(T0, ZERO, (IP_TIMER | IE) as u16),
        mtc0(T0, STATUS),
        ori(S2, ZERO, 4500),
        jal(CALLEE_3W),
        NOP,
        or(S1, V0, ZERO),
        jal(CALLEE_3W),
        NOP,
        subu(T1, V0, S1),
        sltu_op(AT, T1, S2),
        bne(AT, ZERO, -5),
        NOP,
    ];

    // 6. Negative test: callee with impure delay slot (`addiu t7, t7, 1`) must NOT fold, still bit-exact!
    let prog_bad_callee = [
        ori(S2, ZERO, 600),
        jal(CALLEE_3W),
        NOP,
        or(S1, V0, ZERO),
        jal(CALLEE_BAD),
        NOP,
        subu(T1, V0, S1),
        sltu_op(AT, T1, S2),
        bne(AT, ZERO, -5),
        NOP,
    ];

    for (name, prog, irq, expect_fold) in [
        ("osGetCount_3w", &prog_3w[..], false, true),
        ("osGetCount_2w", &prog_2w[..], false, true),
        ("osGetCount_bltz", &prog_bltz[..], false, true),
        ("osGetCount_wrap", &prog_wrap[..], false, true),
        ("osGetCount_timer_irq", &prog_timer_irq[..], true, true),
        ("osGetCount_impure_reject", &prog_bad_callee[..], false, false),
    ] {
        let rom = build_rom(prog, irq);
        // Test across tight partial budgets AND full frame budgets to verify wakeup at every boundary.
        for budget in [17u64, 53, 500, 200_000] {
            let mut fast = cartridge::load(&rom, 4).unwrap();
            let mut slow = cartridge::load(&rom, 4).unwrap();
            let frames = if budget < 1000 { 1 } else { 2 };
            for f in 0..frames {
                let rf = fast.step_frame_fast(Pad::default(), budget);
                let rs = slow.step_frame(Pad::default(), budget);
                assert_eq!(rf, rs, "{name} budget={budget} frame {f} result");
                assert_identical(&slow, &fast, &format!("{name} budget={budget} frame {f}"));
            }
            if budget == 200_000 {
                assert_eq!(fast.cpu().gpr[S7 as usize], 1, "{name} did not exit spin loop");
                if irq {
                    assert_eq!(fast.cpu().gpr[S6 as usize], 1, "{name} timer IRQ did not fire");
                }
                if !expect_fold {
                    assert!(
                        fast.cpu().gpr[T7 as usize] > 50,
                        "{name} impure callee side effect missing"
                    );
                }
            }
        }
        if expect_fold {
            // Confirm folding actually happens DURING the spin loop (before the trailing `b .; nop`).
            let mut fast = cartridge::load(&rom, 4).unwrap();
            let _ = fast.step_frame_fast(Pad::default(), 2_000);
            assert!(
                fast.frame_profile().idle_steps > 800,
                "{name} expected osGetCount spin to fold, got idle_steps={}",
                fast.frame_profile().idle_steps
            );
        }
    }
}
