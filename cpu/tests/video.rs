//! Opt-in MI/VI video machines: register subset, beam clock, interrupt
//! gating through MI_MASK and Cause.IP2, scanout, missing-feature halts and
//! version 4 checkpoints.
//!
//! Expected values are worked out by hand from the rules in the README (one
//! line per `H_SYNC + 1` steps, two half-lines per line, `V_SYNC + 1`
//! half-lines per field), not taken from the device code.
use longcouch_64::asm::*;
use longcouch_64::cop0::{CAUSE, EPC, EXC_CODE, EXL, STATUS};
use longcouch_64::vi::*;
use longcouch_64::{
    ffi, pattern, program, timer, Fault, Machine, Pad, RestoreError, CHECKPOINT_CAPACITY,
    SYSTEM_CHECKPOINT_SIZE, VIDEO_CHECKPOINT_SIZE,
};

const VECTOR_ADDR: u32 = 0x8000_0180;
const ENTRY: u32 = 0x8000_0400;
const VECTOR: u64 = 0xFFFF_FFFF_8000_0180;

/// KSEG1 upper half of a device register, for `lui`.
fn hi(phys: u32) -> u16 {
    (phys >> 16 | 0xA000) as u16
}
fn lo(phys: u32) -> i16 {
    (phys & 0xFFFF) as i16
}

fn video(handler: &[u32], main: &[u32]) -> Machine {
    let mut image = handler.to_vec();
    image.resize(((ENTRY - VECTOR_ADDR) / 4) as usize, NOP);
    image.extend_from_slice(main);
    Machine::new_video(&image, VECTOR_ADDR, ENTRY)
}

/// `sw` of a 16-bit value to a device register, through T0 and base S5/S6.
fn store(reg: u32, v: u16) -> [u32; 2] {
    let base = if reg >= VI_BASE { S5 } else { S6 };
    [ori(T0, ZERO, v), sw(T0, lo(reg), base)]
}

fn bases() -> Vec<u32> {
    vec![lui(S5, hi(VI_BASE)), lui(S6, hi(MI_BASE))]
}

fn steps(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

fn cause(m: &Machine) -> u32 {
    m.cop0().unwrap().cause
}

/// A spin loop after `setup`: `j` to itself with a NOP slot.
fn spin_after(setup: Vec<u32>) -> Vec<u32> {
    let mut a = setup;
    let at = ENTRY + 4 * a.len() as u32;
    a.extend([j(at), NOP]);
    a
}

#[test]
fn other_machines_keep_their_formats_and_do_not_decode_devices() {
    for (mut m, format) in [(program::machine(), 2), (timer::machine(), 3)] {
        assert!(m.vi().is_none() && m.picture().is_none());
        assert_eq!(m.format(), format);
        assert_eq!(m.device_peek(VI_V_CURRENT), None);
        assert_eq!(m.peek(0xA440_0010), None);
        assert_eq!(m.unsupported(), None);
        // A synthetic frame still ends the demo on its frame-done store.
        m.step_frame(Pad::default(), 1_000).unwrap();
    }
    // A store to the VI on a system machine without video is still unmapped.
    let mut m = Machine::new_system(&[lui(S5, hi(VI_BASE)), sw(ZERO, 0, S5)], ENTRY, ENTRY);
    m.step().unwrap();
    assert!(matches!(
        m.step(),
        Err(Fault::Unmapped {
            addr: 0xFFFF_FFFF_A440_0000,
            ..
        })
    ));
    assert_eq!(m.unsupported(), None);
}

#[test]
fn reset_state_and_the_beam_clock() {
    let m = video(&[], &[NOP]);
    assert_eq!(m.format(), 4);
    assert_eq!(m.checkpoint_size(), VIDEO_CHECKPOINT_SIZE);
    assert_eq!(m.vi(), Some(&ViState::default()));
    assert_ne!(
        m.program_id(),
        Machine::new_system(&[NOP], VECTOR_ADDR, ENTRY).program_id()
    );

    // H_SYNC 2: a line every 3 steps. V_SYNC 5: half-lines 0, 2, 4, then 0.
    let mut main = bases();
    main.extend(store(VI_H_SYNC, 2));
    main.extend(store(VI_V_SYNC, 5)); // the beam starts after this store retires
    main.push(lw(T1, lo(VI_V_CURRENT), S5));
    let mut m = video(&[], &spin_after(main));
    // Effects land before the clock, so the V_SYNC store's own step is the
    // beam's first.
    steps(&mut m, 6);
    let s = m.vi().unwrap();
    assert_eq!((s.v_sync, s.v_current, s.phase), (5, 0, 1));
    let mut seen = vec![];
    for _ in 0..12 {
        m.step().unwrap();
        let s = m.vi().unwrap();
        seen.push((s.v_current, s.phase));
    }
    assert_eq!(
        seen,
        [
            (0, 2),
            (2, 0),
            (2, 1),
            (2, 2),
            (4, 0),
            (4, 1),
            (4, 2),
            (0, 0),
            (0, 1),
            (0, 2),
            (2, 0),
            (2, 1)
        ]
    );
    // The guest read V_CURRENT before the second beam step: half-line 0.
    assert_eq!(m.cpu().gpr[T1 as usize], 0);
    // No window was programmed, so no frame and no picture.
    assert!(m.picture().is_none());
}

#[test]
fn vi_interrupt_is_gated_by_mi_mask_and_reaches_cause_ip2() {
    // H_SYNC 0 (one step per line), V_SYNC 9 (5 lines), V_INTR 4.
    let mut main = bases();
    main.extend(store(VI_V_INTR, 4));
    main.extend(store(VI_V_SYNC, 9));
    let mut m = video(&[], &spin_after(main));
    steps(&mut m, 6); // one line per step, starting with the V_SYNC store's
    assert_eq!(m.vi().unwrap().v_current, 2);
    m.step().unwrap();
    let s = m.vi().unwrap();
    assert_eq!((s.v_current, s.mi_interrupt), (4, MI_VI));
    // Masked: flag set, line low, IP2 clear.
    assert_eq!(s.mi_mask, 0);
    assert_eq!(cause(&m) & IP2, 0);
    assert_eq!(m.device_peek(MI_INTERRUPT), Some(MI_VI));
    // The flag stays through later lines and the next field.
    steps(&mut m, 5);
    assert_eq!(m.vi().unwrap().mi_interrupt, MI_VI);
}

#[test]
fn unmasked_vi_interrupt_is_taken_and_acknowledged_by_v_current() {
    let handler = vec![
        mfc0(S0, CAUSE),
        lui(K1, hi(MI_BASE)),
        lw(S1, lo(MI_INTERRUPT), K1),
        mfc0(S2, EPC),
        lui(K1, hi(VI_BASE)),
        sw(ZERO, lo(VI_V_CURRENT), K1), // acknowledge
        mfc0(S3, CAUSE),                // IP2 already low
        lw(S4, lo(VI_V_CURRENT), K1),
        ERET,
    ];
    let mut main = bases();
    main.extend(store(MI_MASK, MI_MASK_SET_VI as u16));
    main.extend([ori(T0, ZERO, (IP2 | 1) as u16), mtc0(T0, STATUS)]);
    main.extend(store(VI_H_SYNC, 3)); // 4 steps per line
    main.extend(store(VI_V_INTR, 2));
    main.extend(store(VI_V_SYNC, 7));
    let mut m = video(&handler, &spin_after(main));
    // 2 bases + 2 mask + 2 status + 2 + 2 + 2 = 12 instructions; the beam
    // starts with the V_SYNC store's own retirement.
    steps(&mut m, 12);
    assert_eq!(m.vi().unwrap().mi_mask, MI_VI);
    assert_eq!(m.device_peek(MI_MASK), Some(MI_VI));
    steps(&mut m, 2);
    assert_eq!(cause(&m) & IP2, 0);
    m.step().unwrap(); // fourth beam step: half-line 2
    assert_eq!(m.vi().unwrap().v_current, 2);
    assert_eq!(cause(&m) & IP2, IP2);
    let before = m.cpu().steps;
    m.step().unwrap(); // interrupt entry: executes nothing
    assert_eq!(m.cpu().steps, before);
    assert_eq!(m.cpu().pc, VECTOR);
    let c = m.cop0().unwrap();
    assert_eq!(c.status & EXL, EXL);
    assert_eq!(c.cause & EXC_CODE, 0);
    steps(&mut m, 9);
    let r = |x: u32| m.cpu().gpr[x as usize] as u32;
    assert_eq!(r(S0) & (IP2 | EXC_CODE), IP2);
    // Steps 13 and 15 ran the spin's J (index 12): the slot was interrupted.
    assert_eq!(r(S0) >> 31, 1, "BD");
    assert_eq!(r(S1), MI_VI);
    assert_eq!(r(S2), 0x8000_0400 + 4 * 12);
    assert_eq!(r(S3) & IP2, 0, "V_CURRENT write drops IP2 at once");
    assert_eq!(r(S4) % 2, 0, "V_CURRENT reads half-lines");
    assert_eq!(m.vi().unwrap().mi_interrupt, 0);
    assert_eq!(m.cop0().unwrap().status & EXL, 0, "ERET returned");

    // Clearing the mask leaves later interrupts flagged but not taken.
    let mut main = bases();
    main.extend(store(MI_MASK, MI_MASK_SET_VI as u16));
    main.extend(store(MI_MASK, MI_MASK_CLEAR_VI as u16));
    main.extend([ori(T0, ZERO, (IP2 | 1) as u16), mtc0(T0, STATUS)]);
    main.extend(store(VI_V_SYNC, 3));
    let mut m = video(&handler, &spin_after(main));
    steps(&mut m, 30);
    let s = m.vi().unwrap();
    assert_eq!((s.mi_mask, s.mi_interrupt), (0, MI_VI));
    assert_eq!(cause(&m) & IP2, 0);
    assert!(
        m.cpu().pc >= 0xFFFF_FFFF_8000_0400,
        "never entered the handler"
    );
}

/// A program that draws a 2 x 2 RGBA8888 framebuffer at 0x3000 and shows it
/// in a 4 x 2 window with X_SCALE 0.5 and Y_SCALE 1.
fn rgba32_program() -> Vec<u32> {
    let mut fixed = bases();
    fixed.push(lui(S7, 0x8000));
    for (i, px) in [0x1122_3344u32, 0x5566_7788, 0x99AA_BBCC, 0xDDEE_FF00]
        .iter()
        .enumerate()
    {
        fixed.extend([
            lui(T1, (px >> 16) as u16),
            ori(T1, T1, *px as u16),
            sw(T1, 0x3000 + 4 * i as i16, S7),
        ]);
    }
    fixed.extend(store(VI_CTRL, (AA_REPLICATE | TYPE_RGBA8888) as u16));
    fixed.extend(store(VI_ORIGIN, 0x3000));
    fixed.extend(store(VI_WIDTH, 2));
    fixed.extend([lui(T0, 200), ori(T0, T0, 204), sw(T0, lo(VI_H_VIDEO), S5)]);
    fixed.extend([lui(T0, 2), ori(T0, T0, 6), sw(T0, lo(VI_V_VIDEO), S5)]);
    fixed.extend(store(VI_X_SCALE, 0x200));
    fixed.extend(store(VI_Y_SCALE, 0x400));
    fixed.extend(store(VI_V_SYNC, 9));
    spin_after(fixed)
}

#[test]
fn rgba8888_scanout_ends_the_frame_with_the_window_and_scales() {
    let mut m = video(&[], &rgba32_program());
    let n = m.step_frame(Pad::default(), 200).unwrap();
    let p = m.picture().unwrap();
    assert_eq!((p.width, p.height), (4, 2));
    #[rustfmt::skip]
    let want = [
        0x11, 0x22, 0x33, 255, 0x11, 0x22, 0x33, 255, 0x55, 0x66, 0x77, 255, 0x55, 0x66, 0x77, 255,
        0x99, 0xAA, 0xBB, 255, 0x99, 0xAA, 0xBB, 255, 0xDD, 0xEE, 0xFF, 255, 0xDD, 0xEE, 0xFF, 255,
    ];
    assert_eq!(p.rgba, want);
    // H_SYNC 0: one line per step. The window ends at half-line 6, three
    // lines after the beam starts with the V_SYNC store.
    let s = m.vi().unwrap();
    assert_eq!((s.v_current, s.fields), (6, 1));
    let setup = rgba32_program().len() as u64 - 2;
    assert_eq!(n, setup + 2);
    // Every later frame is one field: V_SYNC + 1 = 10 half-lines = 5 steps.
    for _ in 0..3 {
        assert_eq!(m.step_frame(Pad::default(), 200).unwrap(), 5);
    }
    assert_eq!(m.vi().unwrap().fields, 4);
}

#[test]
fn blank_type_scans_out_black() {
    let mut main = bases();
    main.extend([lui(T0, 0), ori(T0, T0, 3), sw(T0, lo(VI_H_VIDEO), S5)]);
    main.extend([lui(T0, 0), ori(T0, T0, 2), sw(T0, lo(VI_V_VIDEO), S5)]);
    main.extend(store(VI_V_SYNC, 3));
    let mut m = video(&[], &spin_after(main));
    m.step_frame(Pad::default(), 100).unwrap();
    let p = m.picture().unwrap();
    assert_eq!((p.width, p.height), (3, 1));
    assert_eq!(p.rgba, [0, 0, 0, 255].repeat(3));
}

fn halts_with(main: Vec<u32>, n: usize, why: Unsupported) {
    let mut m = video(&[], &spin_after(main));
    steps(&mut m, n - 1);
    let before = m.digest();
    let err = m.step().unwrap_err();
    assert!(matches!(err, Fault::Unmapped { .. }), "{err:?}");
    assert_eq!(m.unsupported(), Some(why));
    assert_eq!(m.step(), Err(Fault::Halted));
    // A refused load or store changes nothing.
    if !matches!(why, Unsupported::Scanout { .. }) {
        assert_eq!(m.digest(), before);
    }
}

#[test]
fn missing_features_halt_with_a_reason() {
    let read = |reg: u32| {
        let mut a = bases();
        a.push(lw(T1, lo(reg), if reg >= VI_BASE { S5 } else { S6 }));
        a
    };
    for reg in [VI_CTRL, VI_ORIGIN, VI_H_SYNC, MI_MODE, MI_VERSION, VI_BURST] {
        halts_with(read(reg), 3, Unsupported::Read { addr: reg });
    }
    let mut byte = bases();
    byte.push(lbu(T1, lo(VI_V_CURRENT) + 3, S5));
    halts_with(
        byte,
        3,
        Unsupported::Read {
            addr: VI_V_CURRENT + 3,
        },
    );

    for reg in [VI_BURST, VI_H_SYNC_LEAP, VI_V_BURST, MI_MODE, MI_INTERRUPT] {
        let mut a = bases();
        a.extend(store(reg, 0));
        halts_with(a, 4, Unsupported::Write { addr: reg });
    }
    let mut half = bases();
    half.push(sh(ZERO, lo(VI_V_INTR) + 2, S5));
    halts_with(
        half,
        3,
        Unsupported::Write {
            addr: VI_V_INTR + 2,
        },
    );

    for (reg, v) in [
        (VI_CTRL, 1u16),                 // reserved type
        (VI_CTRL, TYPE_RGBA5551 as u16), // resampling (AA_MODE 0)
        (VI_CTRL, 0x0302 | 1 << 3),      // gamma
        (VI_V_SYNC, 524),                // even: interlaced
        (MI_MASK, 0xC0),                 // set and clear the VI mask at once
        (VI_H_VIDEO, 0xFC00),            // bits between the fields
    ] {
        let mut a = bases();
        a.extend(store(reg, v));
        halts_with(
            a,
            4,
            Unsupported::Value {
                addr: reg,
                value: v as u32,
            },
        );
    }
    // Scale offsets and H_SYNC leap bits.
    for (reg, v) in [(VI_X_SCALE, 0x0001_0200u32), (VI_H_SYNC, 0x0001_0000)] {
        let mut a = bases();
        a.extend([
            lui(T0, (v >> 16) as u16),
            ori(T0, T0, v as u16),
            sw(T0, lo(reg), S5),
        ]);
        halts_with(
            a,
            5,
            Unsupported::Value {
                addr: reg,
                value: v,
            },
        );
    }

    // The synthetic frame-done register does not exist on a video machine.
    let mut m = video(&[], &[lui(S1, 0xBFF0), sw(ZERO, 4, S1)]);
    m.step().unwrap();
    assert!(matches!(
        m.step(),
        Err(Fault::Unmapped {
            addr: 0xFFFF_FFFF_BFF0_0004,
            ..
        })
    ));
    assert_eq!(m.unsupported(), None);
    // The pad latch still reads.
    let mut m = video(&[], &[lui(S1, 0xBFF0), lw(T1, 0, S1), NOP]);
    m.latch(Pad {
        buttons: 0x8000,
        x: 1,
        y: 2,
    });
    steps(&mut m, 2);
    assert_eq!(m.cpu().gpr[T1 as usize] as u32, 0x8000_0102);
}

#[test]
fn scanouts_it_cannot_produce_halt_at_the_boundary() {
    // A window ending past the field.
    let mut a = bases();
    a.extend([lui(T0, 0), ori(T0, T0, 8), sw(T0, lo(VI_V_VIDEO), S5)]);
    a.extend(store(VI_V_SYNC, 5));
    let mut m = video(&[], &spin_after(a));
    assert!(m.step_frame(Pad::default(), 100).is_err());
    assert_eq!(
        m.unsupported(),
        Some(Unsupported::Scanout { addr: VI_V_VIDEO })
    );

    // A framebuffer running past RAM.
    let mut a = bases();
    a.extend(store(VI_CTRL, (AA_REPLICATE | TYPE_RGBA5551) as u16));
    a.extend([lui(T0, 0), ori(T0, T0, 0xFFFE), sw(T0, lo(VI_ORIGIN), S5)]);
    a.extend(store(VI_WIDTH, 4));
    a.extend([lui(T0, 0), ori(T0, T0, 2), sw(T0, lo(VI_H_VIDEO), S5)]);
    a.extend([lui(T0, 0), ori(T0, T0, 2), sw(T0, lo(VI_V_VIDEO), S5)]);
    a.extend(store(VI_X_SCALE, 0x400));
    a.extend(store(VI_Y_SCALE, 0x400));
    a.extend(store(VI_V_SYNC, 3));
    let mut m = video(&[], &spin_after(a));
    assert!(m.step_frame(Pad::default(), 100).is_err());
    assert_eq!(
        m.unsupported(),
        Some(Unsupported::Scanout { addr: 0x1_0000 })
    );

    // A zero scale.
    let mut a = bases();
    a.extend(store(VI_CTRL, (AA_REPLICATE | TYPE_RGBA5551) as u16));
    a.extend([lui(T0, 0), ori(T0, T0, 2), sw(T0, lo(VI_H_VIDEO), S5)]);
    a.extend([lui(T0, 0), ori(T0, T0, 2), sw(T0, lo(VI_V_VIDEO), S5)]);
    a.extend(store(VI_V_SYNC, 3));
    let mut m = video(&[], &spin_after(a));
    assert!(m.step_frame(Pad::default(), 100).is_err());
    assert_eq!(
        m.unsupported(),
        Some(Unsupported::Scanout { addr: VI_X_SCALE })
    );
}

fn script(frames: usize) -> Vec<Pad> {
    program::script(frames)
}

#[test]
fn pattern_diagnostic_scans_out_its_model_every_frame() {
    let pads = script(120);
    let mut m = pattern::machine();
    for (f, &p) in pads.iter().enumerate() {
        let n = m.step_frame(p, pattern::BUDGET).unwrap();
        if f > 0 {
            assert_eq!(n, pattern::FRAME_STEPS, "frame {f} is one field");
        }
        let pic = m.picture().expect("a picture every frame");
        assert_eq!(
            (pic.width, pic.height),
            (pattern::OUT_WIDTH, pattern::OUT_HEIGHT)
        );
        assert!(
            pic.rgba == pattern::expect_picture(f as u32, p),
            "picture {f}"
        );
        let s = m.vi().unwrap();
        assert_eq!(s.fields, f as u32 + 1);
        // Every boundary is a pending VI: flagged, unmasked, IP2 up, not yet taken.
        assert_eq!(s.v_current, pattern::V_END);
        assert_eq!(s.mi_interrupt, MI_VI);
        assert_eq!(cause(&m) & IP2, IP2);
        assert_eq!(m.cop0().unwrap().status & EXL, 0);
        let hash = pattern::expect_pad_hash(&pads[..=f]);
        assert_eq!(pattern::observed(&m), (f as u32, f as u32, p.word(), hash));
    }
}

#[test]
fn pattern_pictures_depend_on_input_and_frame() {
    let a = pattern::expect_picture(5, Pad::default());
    assert_ne!(a, pattern::expect_picture(6, Pad::default()));
    assert_ne!(
        a,
        pattern::expect_picture(
            5,
            Pad {
                buttons: Pad::A,
                x: 0,
                y: 0
            }
        )
    );
    assert_ne!(
        a,
        pattern::expect_picture(
            5,
            Pad {
                buttons: 0,
                x: 3,
                y: 0
            }
        )
    );
    assert_eq!(
        a,
        pattern::expect_picture(
            5,
            Pad {
                buttons: 0,
                x: 0,
                y: 9
            }
        )
    );
}

fn encode(m: &Machine) -> Vec<u8> {
    let mut b = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut b).unwrap();
    b
}

fn reseal(bytes: &mut [u8]) {
    // FNV-1a 64, written independently of the crate's helper.
    let n = bytes.len() - 8;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &bytes[..n] {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    bytes[n..].copy_from_slice(&h.to_be_bytes());
}

/// Run `pads` from `m`, returning each frame's digest and picture hash.
fn run(m: &mut Machine, pads: &[Pad]) -> Vec<(u64, u64)> {
    pads.iter()
        .map(|&p| {
            m.step_frame(p, pattern::BUDGET).unwrap();
            (m.digest(), m.picture().unwrap().hash())
        })
        .collect()
}

#[test]
fn version_four_checkpoints_resume_with_a_pending_vi_and_inside_the_handler() {
    let pads = script(40);
    let mut m = pattern::machine();
    let reference = run(&mut m, &pads);

    // At the boundary after frame 9: the VI is pending (IP2 up), not yet taken.
    let mut m = pattern::machine();
    run(&mut m, &pads[..10]);
    let pending = encode(&m);
    assert_eq!(pending.len(), VIDEO_CHECKPOINT_SIZE);
    let mut fresh = pattern::machine();
    fresh.restore_checkpoint(&pending).unwrap();
    assert!(
        fresh.picture().is_none(),
        "the picture is output, not state"
    );
    assert_eq!(fresh.digest(), m.digest());
    assert_eq!(run(&mut fresh, &pads[10..]), reference[10..]);

    // Inside the handler, after entry and before the V_CURRENT acknowledge.
    m.latch(pads[10]);
    steps(&mut m, 4); // entry, MFC0, ANDI, BNE
    assert_eq!(m.cpu().pc, VECTOR + 12);
    assert_eq!(m.cop0().unwrap().status & EXL, EXL);
    assert_eq!(cause(&m) & IP2, IP2);
    let inside = encode(&m);
    let mut fresh = pattern::machine();
    fresh.restore_checkpoint(&inside).unwrap();
    assert_eq!(run(&mut fresh, &pads[10..]), reference[10..]);

    // Mid-draw, at every 997th step call of frame 20, and in-memory snapshots.
    let mut m = pattern::machine();
    run(&mut m, &pads[..20]);
    let start = m.snapshot();
    m.latch(pads[20]);
    let mut calls = 0;
    while calls < pattern::FRAME_STEPS as usize {
        let bytes = encode(&m);
        let mut fresh = pattern::machine();
        fresh.restore_checkpoint(&bytes).unwrap();
        assert_eq!(
            run(&mut fresh, &pads[20..24]),
            reference[20..24],
            "call {calls}"
        );
        steps(&mut m, 997);
        calls += 997;
    }
    assert!(m.picture().is_some());
    m.restore(&start).unwrap();
    assert!(
        m.picture().is_none(),
        "a restore clears the picture until the next scanout"
    );
    assert_eq!(run(&mut m, &pads[20..]), reference[20..]);
    // A changed input diverges in state and picture, and still matches the model.
    m.restore(&start).unwrap();
    let mut changed = pads.clone();
    changed[20].buttons ^= Pad::A;
    let diverged = run(&mut m, &changed[20..]);
    assert_ne!(diverged[0], reference[20]);
    m.restore(&start).unwrap();
    m.step_frame(changed[20], pattern::BUDGET).unwrap();
    assert!(m.picture().unwrap().rgba == pattern::expect_picture(20, changed[20]));
}

#[test]
fn version_four_wire_layout_and_rejections() {
    let pads = script(12);
    let mut m = pattern::machine();
    run(&mut m, &pads);
    let bytes = encode(&m);
    assert_eq!(VIDEO_CHECKPOINT_SIZE, SYSTEM_CHECKPOINT_SIZE + 60);
    assert_eq!(ffi::oc_checkpoint_capacity(), CHECKPOINT_CAPACITY);
    assert_eq!(&bytes[..8], b"OC64\0\0\0\x04");
    let word = |o: usize| u32::from_be_bytes(bytes[o..o + 4].try_into().unwrap());
    // COP0 at 316 as in version 3: Cause carries IP2.
    assert_eq!(word(328) & IP2, IP2);
    assert_eq!(word(324), IP2 | 1, "Status IM2 | IE");
    // MI/VI block at 352.
    let vi = [
        AA_REPLICATE | TYPE_RGBA5551,
        pattern::FB,
        pattern::FB_WIDTH,
        pattern::V_END,
        pattern::V_END, // V_CURRENT at the boundary
        2 * pattern::FIELD_LINES - 1,
        pattern::LINE_STEPS - 1,
        pattern::H_START << 16 | pattern::H_END,
        pattern::V_START << 16 | pattern::V_END,
        0x100,
        0x100,
        0,  // phase
        12, // fields
        MI_VI,
        MI_VI,
    ];
    for (i, v) in vi.iter().enumerate() {
        assert_eq!(word(352 + 4 * i), *v, "VI word {i}");
    }
    // RAM at 412: the frame counter the handler keeps.
    assert_eq!(word(412 + 0x1000), 11);

    // Cross-kind: a version 3 machine refuses version 4 bytes and vice versa.
    let mut t = timer::machine();
    assert_eq!(t.restore_checkpoint(&bytes), Err(RestoreError::Format(4)));
    let mut v3 = vec![0; SYSTEM_CHECKPOINT_SIZE];
    t.write_checkpoint(&mut v3).unwrap();
    let mut fresh = pattern::machine();
    assert_eq!(fresh.restore_checkpoint(&v3), Err(RestoreError::Format(3)));
    assert!(fresh.restore(&t.snapshot()).is_err());

    // Forged device state, resealed so only the meaning is wrong.
    let before = fresh.digest();
    for (offset, value, why) in [
        (
            328usize,
            word(328) & !IP2,
            "IP2 low while the MI line is up",
        ),
        (328, word(328) | 1 << 11, "IP3 has no source"),
        (352, 0x0002, "resampling CTRL"),
        (352 + 16, 3, "odd V_CURRENT"),
        (352 + 16, 300, "V_CURRENT past V_SYNC"),
        (352 + 20, 258, "interlaced V_SYNC"),
        (352 + 44, pattern::LINE_STEPS, "phase past the line"),
        (352 + 52, 1 << 6, "MI mask bit 6"),
        (352 + 56, 1, "an SP interrupt"),
    ] {
        let mut forged = bytes.clone();
        forged[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
        reseal(&mut forged);
        assert_eq!(
            fresh.restore_checkpoint(&forged),
            Err(RestoreError::Cop0),
            "{why}"
        );
        assert_eq!(fresh.digest(), before, "{why}: untouched");
    }
    // The digest covers the MI/VI block: a valid but different field count.
    let mut other = bytes.clone();
    other[352 + 48..352 + 52].copy_from_slice(&99u32.to_be_bytes());
    reseal(&mut other);
    fresh.restore_checkpoint(&other).unwrap();
    assert_eq!(fresh.vi().unwrap().fields, 99);
    assert_ne!(fresh.digest(), m.digest());
    let mut damaged = bytes.clone();
    damaged[360] ^= 1;
    assert_eq!(
        fresh.restore_checkpoint(&damaged),
        Err(RestoreError::Checksum)
    );
    fresh.restore_checkpoint(&bytes).unwrap();
    assert_eq!(fresh.digest(), m.digest());
}

#[test]
fn c_abi_for_video_machines() {
    unsafe {
        let m = ffi::oc_new_video();
        assert_eq!(ffi::oc_video_width(m), 0);
        assert!(ffi::oc_video_picture(m).is_null());
        let pads = script(3);
        for p in &pads {
            assert_eq!(
                ffi::oc_step_frame(m, p.word(), pattern::BUDGET as u32) > 0,
                true
            );
        }
        assert_eq!(ffi::oc_video_width(m), pattern::OUT_WIDTH);
        assert_eq!(ffi::oc_video_height(m), pattern::OUT_HEIGHT);
        assert_eq!(ffi::oc_video_fields(m), 3);
        let len = (pattern::OUT_WIDTH * pattern::OUT_HEIGHT * 4) as usize;
        let pic = std::slice::from_raw_parts(ffi::oc_video_picture(m), len);
        assert!(pic == pattern::expect_picture(2, pads[2]));
        assert_ne!(ffi::oc_video_picture_hash(m), 0);
        assert_eq!(ffi::oc_device_peek(m, VI_V_CURRENT), pattern::V_END as u64);
        assert_eq!(ffi::oc_device_peek(m, VI_BURST), u64::MAX);
        assert_eq!(ffi::oc_cop0(m, 13) as u32 & IP2, IP2);
        assert_eq!(ffi::oc_machine_checkpoint_size(m), VIDEO_CHECKPOINT_SIZE);
        assert!(ffi::oc_checkpoint_capacity() >= VIDEO_CHECKPOINT_SIZE);
        assert_eq!(ffi::oc_unsupported(m), 0);
        let ptr = ffi::oc_checkpoint_alloc();
        assert_eq!(ffi::oc_write_checkpoint(m, ptr), 0);
        let other = ffi::oc_new_video();
        assert_eq!(
            ffi::oc_restore_checkpoint(other, ptr, VIDEO_CHECKPOINT_SIZE),
            0
        );
        assert_eq!(ffi::oc_digest(other), ffi::oc_digest(m));
        assert!(ffi::oc_video_picture(other).is_null());
        // A timer machine refuses version 4 bytes.
        let t = ffi::oc_new_timer();
        assert_eq!(ffi::oc_restore_checkpoint(t, ptr, VIDEO_CHECKPOINT_SIZE), 1);
        assert_eq!(ffi::oc_video_fields(t), u32::MAX);
        assert_eq!(ffi::oc_device_peek(t, VI_V_CURRENT), u64::MAX);
        ffi::oc_checkpoint_free(ptr);
        ffi::oc_free(t);
        ffi::oc_free(other);
        ffi::oc_free(m);

        // A missing-feature halt reports its kind and address.
        let mut image = vec![NOP; ((ENTRY - VECTOR_ADDR) / 4) as usize];
        image.extend([lui(S5, hi(VI_BASE)), sw(ZERO, lo(VI_BURST), S5)]);
        let m = Box::into_raw(Box::new(Machine::new_video(&image, VECTOR_ADDR, ENTRY)));
        assert_eq!(ffi::oc_step(m), 0);
        assert_eq!(ffi::oc_step(m), 1);
        assert_eq!(ffi::oc_unsupported(m), 2 << 32 | VI_BURST as u64);
        ffi::oc_free(m);
    }
}

/// Cartridge-mode interlaced hi-res VI (`VI_CTRL.SERRATE`, even `VI_V_SYNC`) reports
/// alternating field parity in `VI_V_CURRENT & 1` (`osViGetCurrentField()`), matches across
/// plain/fast/yielding steppers, and preserves V14 checkpoint compatibility.
/// @ref LLP 0004#d10
#[test]
fn cartridge_interlaced_v_current_alternates_fields_and_checkpoints_cleanly() {
    const LOG_BASE: u16 = 0x2000;
    let handler: Vec<u32> = vec![
        lui(K0, hi(VI_BASE)),
        lw(K1, lo(VI_V_CURRENT), K0), // read interlaced V_CURRENT (bit 0 = field)
        sw(ZERO, lo(VI_V_CURRENT), K0), // acknowledge VI interrupt
        lui(T8, 0x8000),
        lw(T9, LOG_BASE as i16, T8), // count
        sll(T2, T9, 2),
        addu(T2, T8, T2),
        sw(K1, (LOG_BASE + 4) as i16, T2),
        addiu(T9, T9, 1),
        sw(T9, LOG_BASE as i16, T8),
        ERET,
    ];
    let mut main = bases();
    // Copy exception handler to 0x8000_0180 (general exception vector, BEV=0).
    main.push(lui(T8, 0x8000));
    for (i, &w) in handler.iter().enumerate() {
        main.extend([
            lui(T0, (w >> 16) as u16),
            ori(T0, T0, w as u16),
            sw(T0, (0x0180 + i * 4) as i16, T8),
        ]);
    }
    main.extend(store(MI_MASK, MI_MASK_SET_VI as u16));
    main.extend([ori(T0, ZERO, (IP2 | 1) as u16), mtc0(T0, STATUS)]);
    main.extend(store(VI_CTRL, 0x3246)); // SERRATE | RGBA5551 (like NRSE hi-res flight)
    main.extend(store(VI_ORIGIN, 0x4000));
    main.extend(store(VI_WIDTH, 512));
    main.extend([lui(T0, 0x006C), ori(T0, T0, 0x02EC), sw(T0, lo(VI_H_VIDEO), S5)]);
    main.extend([lui(T0, 0x0023), ori(T0, T0, 0x01FD), sw(T0, lo(VI_V_VIDEO), S5)]);
    main.extend(store(VI_X_SCALE, 0x400));
    main.extend([lui(T0, 0x0200), ori(T0, T0, 0x0800), sw(T0, lo(VI_Y_SCALE), S5)]);
    main.extend(store(VI_V_INTR, 2));
    main.extend(store(VI_H_SYNC, 7)); // 8 steps per line
    main.extend(store(VI_V_SYNC, 0x020C)); // even: interlaced
    let spin_pc = ENTRY + 4 * main.len() as u32;
    main.extend([j(spin_pc), NOP]);

    let mut rom = vec![0u8; 0x10_1000];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&ENTRY.to_be_bytes());
    for (i, w) in main.iter().enumerate() {
        rom[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&w.to_be_bytes());
    }

    let mut slow = longcouch_64::cartridge::load(&rom, 4).unwrap();
    let mut fast = longcouch_64::cartridge::load(&rom, 4).unwrap();
    let mut yield_m = longcouch_64::cartridge::load(&rom, 4).unwrap();
    for frame in 0..6 {
        slow.step_frame(Pad::default(), 50_000).unwrap();
        fast.step_frame_fast(Pad::default(), 50_000).unwrap();
        assert!(yield_m.rdp_begin_frame(Pad::default(), 50_000, true));
        assert_eq!(yield_m.rdp_step_chunk(), longcouch_64::RDP_CHUNK_DONE);
        assert_eq!(slow.digest(), fast.digest(), "frame {frame}");
        assert_eq!(slow.digest(), yield_m.digest(), "yield frame {frame}");
        if frame == 2 {
            // Checkpoint on an odd field boundary and resume cleanly.
            assert_eq!(slow.vi().unwrap().fields, 3);
            let mut cp = vec![0u8; slow.checkpoint_size()];
            slow.write_checkpoint(&mut cp).unwrap();
            let mut restored = longcouch_64::cartridge::load(&rom, 4).unwrap();
            restored.restore_checkpoint(&cp).unwrap();
            assert_eq!(restored.digest(), slow.digest());
            slow = restored;
        }
    }
    let count = slow.peek(0x8000_2000).unwrap();
    assert!(count >= 5, "expected >= 5 VI interrupts, got {count}");
    let observed: Vec<u32> = (0..5)
        .map(|i| slow.peek(0x8000_2004 + i * 4).unwrap() & 1)
        .collect();
    assert_eq!(observed, vec![0, 1, 0, 1, 0]);
}
