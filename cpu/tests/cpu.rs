use longcouch_64::asm::*;
use longcouch_64::program::{self, BUDGET};
use longcouch_64::{ffi, Fault, Machine, Pad, RestoreError};

const BASE: u32 = 0x8000_0000;

/// Run raw instructions from BASE for `n` steps.
fn run(code: &[u32], n: usize) -> Machine {
    let mut m = Machine::new(code, BASE);
    for _ in 0..n {
        m.step().unwrap();
    }
    m
}

#[test]
fn arithmetic_sign_extends_32_bit_results() {
    let m = run(
        &[
            lui(T0, 0x8000),
            addiu(T1, ZERO, -1),
            addu(T2, T0, T1),
            sra(T3, T0, 4),
            srl(T4, T0, 4),
        ],
        5,
    );
    let g = m.cpu().gpr;
    assert_eq!(g[T0 as usize], 0xFFFF_FFFF_8000_0000);
    assert_eq!(g[T1 as usize], u64::MAX);
    assert_eq!(g[T2 as usize], 0x7FFF_FFFF); // 32-bit wrap, then sign-extend (positive)
    assert_eq!(g[T3 as usize], 0xFFFF_FFFF_F800_0000);
    assert_eq!(g[T4 as usize], 0x0800_0000);
    assert_eq!(m.cpu().steps, 5);
}

#[test]
fn register_zero_stays_zero() {
    let m = run(&[addiu(ZERO, ZERO, 5), or(T0, ZERO, ZERO)], 2);
    assert_eq!(m.cpu().gpr[0], 0);
}

#[test]
fn taken_branch_runs_delay_slot_and_skips_fall_through() {
    // beq zero,zero,+3 (counted from the slot) ; addiu t0 (slot) ; addiu t1 x2 (skipped) ; addiu t2 (target)
    let code = [
        beq(ZERO, ZERO, 3),
        addiu(T0, T0, 1),
        addiu(T1, T1, 1),
        addiu(T1, T1, 1),
        addiu(T2, T2, 1),
    ];
    let m = run(&code, 3);
    let g = m.cpu().gpr;
    assert_eq!((g[T0 as usize], g[T1 as usize], g[T2 as usize]), (1, 0, 1));
    assert_eq!(m.cpu().pc, (BASE + 20) as i32 as i64 as u64);
}

#[test]
fn untaken_branch_still_runs_delay_slot() {
    let code = [bne(ZERO, ZERO, 2), addiu(T0, T0, 1), addiu(T1, T1, 1)];
    let g = run(&code, 3).cpu().gpr;
    assert_eq!((g[T0 as usize], g[T1 as usize]), (1, 1));
}

#[test]
fn jal_links_past_its_delay_slot() {
    let code = [
        jal(BASE + 12),
        addiu(T0, ZERO, 7),
        NOP,
        jr(RA),
        addiu(T1, ZERO, 9),
    ];
    let m = run(&code, 4);
    let g = m.cpu().gpr;
    assert_eq!(g[RA as usize], (BASE + 8) as i32 as i64 as u64);
    assert_eq!((g[T0 as usize], g[T1 as usize]), (7, 9));
    assert_eq!(m.cpu().pc, g[RA as usize]);
}

#[test]
fn byte_and_word_memory_are_big_endian() {
    let code = [
        lui(S0, 0x8000),
        ori(T0, ZERO, 0x1234),
        sw(T0, 0x100, S0),
        lbu(T1, 0x102, S0),
        sb(T1, 0x104, S0),
    ];
    let m = run(&code, 5);
    assert_eq!(m.cpu().gpr[T1 as usize], 0x12);
    assert_eq!(m.peek(BASE + 0x100), Some(0x1234));
    assert_eq!(m.peek(BASE + 0x104), Some(0x1200_0000));
}

#[test]
fn faults_stop_without_side_effects() {
    // Unaligned store, then an unmapped (KUSEG/TLB) load, then an unimplemented opcode (SYSCALL).
    for bad in [sw(T0, 2, S0), lw(T0, 0, ZERO), 0x0000_000C] {
        let mut m = Machine::new(&[lui(S0, 0x8000), bad], BASE);
        m.step().unwrap();
        let before = m.digest();
        let f = m.step().unwrap_err();
        assert!(
            matches!(
                f,
                Fault::Unaligned { .. } | Fault::Unmapped { .. } | Fault::Unimplemented { .. }
            ),
            "{f:?}"
        );
        assert_eq!(m.digest(), before);
        assert_eq!(m.step(), Err(Fault::Halted));
    }
}

#[test]
fn frame_without_completion_hits_budget() {
    let mut m = Machine::new(&[j(BASE), NOP], BASE);
    assert_eq!(
        m.step_frame(Pad::default(), 100),
        Err(Fault::Budget { steps: 100 })
    );
    assert_eq!(m.cpu().steps, 100);
}

#[test]
fn hosts_can_read_why_the_machine_halted() {
    let mut m = Machine::new(&[lui(S0, 0x8000), sw(T0, 2, S0)], BASE);
    assert_eq!(m.fault_words(), [0; 4]);
    m.step().unwrap();
    let f = m.step().unwrap_err();
    let Fault::Unaligned { pc, addr } = f else {
        panic!("{f:?}")
    };
    assert_eq!(m.fault_words(), [3, pc, addr, 0]);
    // Stepping again reports Halted but keeps the first fault for the host.
    assert_eq!(m.step(), Err(Fault::Halted));
    assert_eq!(m.fault_words(), [3, pc, addr, 0]);
    assert_eq!(unsafe { ffi::oc_fault(&m, 0) }, 3);
    assert_eq!(unsafe { ffi::oc_fault(&m, 1) }, pc);
    assert_eq!(unsafe { ffi::oc_fault(&m, 2) }, addr);
    assert_eq!(unsafe { ffi::oc_fault(&m, 9) }, 0);

    let mut m = Machine::new(&[0x0000_000C], BASE);
    m.step().unwrap_err();
    assert_eq!(m.fault_words()[0], 1);
    assert_eq!(m.fault_words()[2], 0x0000_000C);

    let mut m = Machine::new(&[j(BASE), NOP], BASE);
    m.step_frame(Pad::default(), 100).unwrap_err();
    assert_eq!(m.fault_words()[0], 5);
    assert_eq!(m.fault_words()[2], 100);
}

#[test]
fn synthetic_program_matches_reference_model() {
    let pads = program::script(240);
    let mut m = program::machine();
    for (f, &p) in pads.iter().enumerate() {
        let n = m.step_frame(p, BUDGET).unwrap();
        let want = if f == 0 { 25 } else { 24 } + 3 * (p.buttons & Pad::A != 0) as u64;
        assert_eq!(n, want, "frame {f} instructions");
        assert_eq!(
            program::observed(&m),
            program::expect(&pads[..=f]),
            "frame {f}"
        );
    }
    let e = program::expect(&pads);
    assert_eq!(e.tally, 3 * 240);
    assert!(e.presses > 0 && e.presses < 240);
}

#[test]
fn rewind_replays_identically_and_changed_input_diverges() {
    let pads = program::script(120);
    let mut m = program::machine();
    let mut digests = Vec::new();
    let mut snap = None;
    for (f, &p) in pads.iter().enumerate() {
        if f == 60 {
            snap = Some(m.snapshot());
        }
        m.step_frame(p, BUDGET).unwrap();
        digests.push(m.digest());
    }
    let snap = snap.unwrap();

    m.restore(&snap).unwrap();
    for (f, &p) in pads.iter().enumerate().skip(60) {
        m.step_frame(p, BUDGET).unwrap();
        assert_eq!(m.digest(), digests[f], "replay frame {f}");
    }

    m.restore(&snap).unwrap();
    let mut changed = pads.clone();
    changed[60].buttons ^= Pad::A;
    for &p in &changed[60..] {
        m.step_frame(p, BUDGET).unwrap();
    }
    assert_ne!(m.digest(), digests[119]);
    assert_eq!(program::observed(&m), program::expect(&changed));
}

#[test]
fn restore_recovers_from_fault_and_rejects_other_programs() {
    let mut m = program::machine();
    let snap = m.snapshot();
    assert!(m.step_frame(Pad::default(), 3).is_err());
    assert_eq!(m.step_frame(Pad::default(), BUDGET), Err(Fault::Halted));
    m.restore(&snap).unwrap();
    m.step_frame(Pad::default(), BUDGET).unwrap();

    let mut other = Machine::new(&[NOP], BASE);
    assert_eq!(
        other.restore(&snap),
        Err(RestoreError::Program(snap.program))
    );
    let mut bad = snap.clone();
    bad.format += 1;
    assert_eq!(m.restore(&bad), Err(RestoreError::Format(bad.format)));
}

#[test]
fn c_abi_round_trip() {
    unsafe {
        let m = ffi::oc_new_demo();
        let pad = Pad {
            buttons: Pad::A,
            x: -3,
            y: 0,
        };
        assert!(ffi::oc_step_frame(m, pad.word(), 1000) > 0);
        let s = ffi::oc_snapshot(m);
        let d = ffi::oc_digest(m);
        ffi::oc_step_frame(m, 0, 1000);
        assert_eq!(ffi::oc_restore(m, s), 0);
        assert_eq!(ffi::oc_digest(m), d);
        assert_eq!(ffi::oc_peek(m, program::X), (-3i32) as u32);
        ffi::oc_snapshot_free(s);
        ffi::oc_free(m);
    }
}

#[test]
fn halted_frame_does_not_latch_new_input_or_lose_the_original_fault() {
    let mut m = program::machine();
    let first = m.step_frame(Pad::default(), 1).unwrap_err();
    let digest = m.digest();
    let input = Pad {
        buttons: Pad::A,
        x: -80,
        y: 80,
    };
    assert_eq!(m.step_frame(input, 0), Err(Fault::Halted));
    assert_eq!(m.fault(), Some(first));
    assert_eq!(m.digest(), digest);
}

#[test]
fn rewind_in_delay_slot_preserves_branch_target() {
    let mut m = run(
        &[
            beq(ZERO, ZERO, 2),
            addiu(T1, ZERO, 9),
            NOP,
            addiu(T0, T1, 3),
        ],
        1,
    );
    let slot = m.snapshot();
    m.step().unwrap();
    m.step().unwrap();
    assert_eq!(m.cpu().gpr[T0 as usize], 12);
    let expected = m.digest();
    m.restore(&slot).unwrap();
    m.step().unwrap();
    m.step().unwrap();
    assert_eq!(m.digest(), expected);
}

#[test]
fn ram_burst_matches_step_on_noncanonical_alu_biased_offsets_zero_loads_and_likely_branches() {
    // Exercises:
    // 1. 32-bit ALU ops (ADDIU, ADDU, SUBU, SLL, SRL, SLLV, SRLV) with non-canonical 64-bit upper bits.
    // 2. Pre-biased load/store offsets (-32768, -4, 0, +4, +32767) and `rt == 0` load bailout (`LW $0`).
    // 3. Untaken likely-branch annulment (BEQL, BNEL, BLEZL, BGTZL, BLTZL, BGEZL) without `annul` flag.
    let i_op = |op: u32, rs: u32, rt: u32, imm: i16| -> u32 {
        (op << 26) | (rs << 21) | (rt << 16) | u32::from(imm as u16)
    };
    let r_op = |rs: u32, rt: u32, rd: u32, sa: u32, funct: u32| -> u32 {
        (rs << 21) | (rt << 16) | (rd << 11) | (sa << 6) | funct
    };
    let dsll32 = |rd: u32, rt: u32, sa: u32| r_op(0, rt, rd, sa, 60);
    let prog = vec![
        // Construct non-canonical 64-bit value in T0 = 0x1234_0000_8000_0005, T1 = 0xABCD_0000_7FFF_FFFB
        ori(T0, ZERO, 0x1234),
        dsll32(T0, T0, 16),
        lui(T2, 0x8000),
        r_op(T2, ZERO, T2, 0, 37), // OR (sign-ext -> 0xFFFF_FFFF_8000_0000)
        // Clear upper 32 of T2 via DSLL32+DSRL32 so we can OR cleanly
        dsll32(T2, T2, 0),
        r_op(0, T2, T2, 0, 62), // DSRL32
        r_op(T0, T2, T0, 0, 37),
        ori(T0, T0, 5),
        ori(T1, ZERO, 0xABCD),
        dsll32(T1, T1, 16),
        lui(T3, 0x7FFF),
        ori(T3, T3, 0xFFFB),
        r_op(T1, T3, T1, 0, 37),
        ori(S0, ZERO, 3), // shift count
        // 32-bit ALU ops on non-canonical sources
        addiu(S1, T0, -10),
        r_op(T0, T1, S2, 0, 33), // ADDU
        r_op(T0, T1, S3, 0, 35), // SUBU
        r_op(0, T0, S4, 5, 0),   // SLL
        r_op(0, T0, S5, 4, 2),   // SRL
        r_op(S0, T0, S6, 0, 4),  // SLLV
        r_op(S0, T0, S7, 0, 6),  // SRLV
        // Biased load/store offsets around 0x8000_9000 (code sits at 0x8000_0000..0x8000_0200;
        // -32768 -> 0x8000_1000 and +28671 -> 0x8000_FFFF, plus +32767 on KSEG1 0xA000_8000 -> 0xA000_FFFF).
        lui(A0, 0x8000),
        ori(A0, A0, 0x9000),
        sw(S1, -4, A0),
        sw(S2, 4, A0),
        i_op(40, A0, S3, -32768), // SB -32768(A0) -> 0x8000_1000
        lui(T7, 0xA000),
        ori(T7, T7, 0x8000),
        i_op(40, T7, S4, 32767),  // SB +32767(T7) -> 0xA000_FFFF (KSEG1)
        lw(A1, -4, A0),
        lw(A2, 4, A0),
        i_op(36, A0, A3, -32768), // LBU -32768(A0)
        i_op(32, T7, T4, 32767),  // LB  +32767(T7)
        // `rt == 0` load must not corrupt $zero (bails to `step`)
        lw(ZERO, -4, A0),
        // Untaken likely branches: delay slots MUST be annulled!
        i_op(20, T0, T1, 2), // BEQL (untaken)
        ori(T5, ZERO, 0x1111), // annulled
        i_op(21, T0, T0, 2), // BNEL (untaken)
        ori(T5, ZERO, 0x2222), // annulled
        i_op(22, S0, ZERO, 2), // BLEZL (untaken since S0=3 > 0)
        ori(T5, ZERO, 0x3333), // annulled
        i_op(23, ZERO, ZERO, 2), // BGTZL (untaken since 0 <= 0)
        ori(T5, ZERO, 0x4444), // annulled
        i_op(1, S0, 2, 2), // BLTZL (untaken since S0=3 >= 0)
        ori(T5, ZERO, 0x5555), // annulled
        addiu(T8, ZERO, -1),
        i_op(1, T8, 3, 2), // BGEZL (untaken since T8=-1 < 0)
        ori(T6, ZERO, 1), // annulled
        // Done: write FRAME_DONE_ADDR (0xBFF0_0004) so step_frame finishes cleanly.
        lui(T7, 0xBFF0),
        sw(T5, 4, T7),
    ];

    let mut fast = Machine::new(&prog, BASE);
    let mut slow = Machine::new(&prog, BASE);
    let n = fast.step_frame(Pad::default(), 200).unwrap();
    for _ in 0..n {
        slow.step().unwrap();
    }
    assert_eq!(fast.cpu().gpr[ZERO as usize], 0);
    assert_eq!(fast.cpu().gpr[T5 as usize], 0);
    assert_eq!(fast.cpu().gpr[T6 as usize], 0);
    assert_eq!(fast.cpu().gpr, slow.cpu().gpr);
    assert_eq!(fast.digest(), slow.digest());
}
