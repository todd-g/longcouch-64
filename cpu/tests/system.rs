//! Opt-in system control: COP0 timer, exceptions, ERET and version 3 checkpoints.
//!
//! The small programs below were worked out by hand: which step ticks Count,
//! which boundary takes the interrupt and what EPC must hold. They do not
//! consult the interpreter's own helpers for expected values.
use longcouch_64::asm::*;
use longcouch_64::cop0::{
    BD, CAUSE, COMPARE, COUNT, EPC, ERL, ERROR_EPC, EXC_CODE, EXL, IP_TIMER, STATUS,
};
use longcouch_64::{
    ffi, program, timer, Fault, Machine, Pad, RestoreError, CHECKPOINT_CAPACITY, CHECKPOINT_SIZE,
    SYSTEM_CHECKPOINT_SIZE,
};

const VECTOR_ADDR: u32 = 0x8000_0180;
const ENTRY: u32 = 0x8000_0400;
const VECTOR: u64 = 0xFFFF_FFFF_8000_0180;

fn addr(a: u32) -> u64 {
    a as i32 as i64 as u64
}

/// A system machine with `handler` at the vector and `main` at ENTRY.
fn system(handler: &[u32], main: &[u32]) -> Machine {
    let mut image = handler.to_vec();
    image.resize(((ENTRY - VECTOR_ADDR) / 4) as usize, NOP);
    image.extend_from_slice(main);
    Machine::new_system(&image, VECTOR_ADDR, ENTRY)
}

fn steps(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

fn reg(m: &Machine, r: u32) -> u64 {
    m.cpu().gpr[r as usize]
}

fn cop0(m: &Machine) -> longcouch_64::cop0::Cop0 {
    m.cop0().unwrap().clone()
}

fn exc_code(m: &Machine) -> u32 {
    (cop0(m).cause & EXC_CODE) >> 2
}

#[test]
fn machines_without_system_control_still_halt_on_system_instructions() {
    for word in [mfc0(T0, COUNT), mtc0(T0, STATUS), ERET, syscall(0), brk(0)] {
        let mut m = Machine::new(&[word], ENTRY);
        let before = m.digest();
        assert!(
            matches!(m.step(), Err(Fault::Unimplemented { .. })),
            "{word:#x}"
        );
        assert_eq!(m.digest(), before);
        assert!(m.cop0().is_none());
        assert_eq!(m.format(), 2);
    }
    // Overflow keeps halting there too (tests/muldiv.rs covers every form).
    let mut m = Machine::new(
        &[lui(T0, 0x7FFF), ori(T0, T0, 0xFFFF), addi(T1, T0, 1)],
        ENTRY,
    );
    steps(&mut m, 2);
    assert!(matches!(m.step(), Err(Fault::Overflow { .. })));
}

#[test]
fn reset_state_and_count_ticks_every_second_instruction() {
    let mut m = system(
        &[],
        &[NOP, NOP, NOP, mfc0(T0, COUNT), NOP, mfc0(T1, STATUS)],
    );
    let c = cop0(&m);
    assert_eq!((c.count, c.compare, c.cause), (0, 0, 0));
    assert_eq!(c.status, 1 << 22 | ERL); // BEV | ERL
    steps(&mut m, 3);
    assert_eq!(cop0(&m).count, 1); // ticked at step 2
    m.step().unwrap(); // MFC0 reads before its own tick (step 4)
    assert_eq!(reg(&m, T0), 1);
    assert_eq!(cop0(&m).count, 2);
    steps(&mut m, 2);
    assert_eq!(reg(&m, T1), 0x0040_0004);
    assert_eq!(cop0(&m).count, 3);
}

#[test]
fn count_wraps_into_compare_and_a_compare_write_clears_the_timer_bit() {
    let main = [
        lui(T0, 0xFFFF),
        ori(T0, T0, 0xFFFE),
        mtc0(T0, COUNT), // step 3, no tick: Count = FFFFFFFE
        NOP,             // step 4: FFFFFFFF
        ori(T1, ZERO, 1),
        mtc0(T1, COMPARE), // step 6: tick to 0, then Compare = 1
        NOP,
        NOP,               // step 8: Count 1 == Compare
        mtc0(T1, COMPARE), // step 9: clears IP7
        NOP,
        NOP,
    ];
    let mut m = system(&[], &main);
    steps(&mut m, 7);
    assert_eq!((cop0(&m).count, cop0(&m).cause), (0, 0));
    m.step().unwrap();
    assert_eq!((cop0(&m).count, cop0(&m).cause), (1, IP_TIMER));
    // ERL from reset masks it: execution continues in line.
    assert_eq!(m.cpu().pc, addr(ENTRY + 32));
    m.step().unwrap(); // Compare = 1 == Count: clears IP7 and does not re-raise it
    assert_eq!((cop0(&m).count, cop0(&m).cause), (1, 0));
    steps(&mut m, 2);
    assert_eq!((cop0(&m).count, cop0(&m).cause), (2, 0));
}

/// Zero Count at step 3, set Compare = 3 and enable IM7|IE, so the timer
/// fires on the tick of step 8 (ticks at 4, 6, 8): the branch at index 7. Indices 5 and 6 are
/// free for setup. The slot (index 8) adds to S2, index 9 is the fall-through
/// and index 10 the target, followed by a spin.
fn delay_slot_program(setup: [u32; 2], branch: u32) -> Machine {
    let handler = [
        ori(K0, ZERO, 100),
        mtc0(K0, COMPARE), // far away; clears IP7
        addiu(S5, S5, 1),
        ERET,
    ];
    let main = [
        ori(T0, ZERO, 0x8001),
        ori(T1, ZERO, 3),
        mtc0(ZERO, COUNT), // step 3
        mtc0(T1, COMPARE), // step 4 ticks Count to 1 first
        mtc0(T0, STATUS),
        setup[0],
        setup[1],
        branch, // step 8 ticks Count to 3
        addiu(S2, S2, 1),
        addiu(S3, S3, 1),
        addiu(S4, S4, 1),
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    system(&handler, &main)
}

#[test]
fn interrupt_in_a_delay_slot_saves_the_branch_and_replays_it_once() {
    let target = ENTRY + 40;
    let cases = [
        ("beq taken", [NOP, NOP], beq(ZERO, ZERO, 2), (0, 0)),
        ("bne untaken", [NOP, NOP], bne(ZERO, ZERO, 2), (1, 0)),
        (
            "jr",
            [lui(T2, (target >> 16) as u16), ori(T2, T2, target as u16)],
            jr(T2),
            (0, 0),
        ),
        ("jal", [NOP, NOP], jal(target), (0, addr(ENTRY + 36))),
    ];
    for (name, setup, branch, (fell_through, link)) in cases {
        let mut m = delay_slot_program(setup, branch);
        let branch_at = addr(ENTRY + 28);
        steps(&mut m, 8);
        assert_eq!(m.cpu().pc, addr(ENTRY + 32), "{name}: at the slot");
        assert_eq!(cop0(&m).cause, IP_TIMER, "{name}");
        // Entering the interrupt executes nothing: no step, no tick.
        let (before_steps, before_count) = (m.cpu().steps, cop0(&m).count);
        m.step().unwrap();
        let c = cop0(&m);
        assert_eq!(m.cpu().pc, VECTOR, "{name}");
        assert_eq!(m.cpu().next_pc, VECTOR + 4, "{name}");
        assert_eq!(c.epc, branch_at, "{name}: EPC names the branch");
        assert_eq!(c.cause, BD | IP_TIMER, "{name}: BD set, ExcCode 0");
        assert_eq!(c.status & (EXL | 0x8001), EXL | 0x8001, "{name}");
        assert_eq!((m.cpu().steps, c.count), (before_steps, before_count));
        assert_eq!(reg(&m, S2), 0, "{name}: slot not yet run");
        steps(&mut m, 4); // handler through ERET
        assert_eq!(m.cpu().pc, branch_at, "{name}: ERET returns to the branch");
        assert_eq!(cop0(&m).status & EXL, 0);
        steps(&mut m, 4); // branch, slot, then the target (or fall-through and target)
        let g = |r| reg(&m, r);
        assert_eq!(g(S2), 1, "{name}: slot ran exactly once");
        assert_eq!(g(S3), fell_through, "{name}");
        assert_eq!(g(S4), 1, "{name}");
        assert_eq!(g(S5), 1, "{name}: one interrupt");
        if link != 0 {
            assert_eq!(g(RA), link, "{name}");
        }
    }
}

#[test]
fn interrupt_outside_a_delay_slot_saves_the_instruction_itself() {
    // Same timing, but the instruction at step 8 is a plain add.
    let mut m = delay_slot_program([NOP, NOP], addiu(S6, S6, 1));
    steps(&mut m, 9);
    let c = cop0(&m);
    assert_eq!(m.cpu().pc, VECTOR);
    assert_eq!(c.epc, addr(ENTRY + 32));
    assert_eq!(c.cause, IP_TIMER);
    steps(&mut m, 5);
    assert_eq!((reg(&m, S6), reg(&m, S2), reg(&m, S5)), (1, 1, 1));
}

#[test]
fn masked_interrupts_stay_pending_and_only_ip0_ip1_are_writable() {
    let main = [
        mtc0(ZERO, STATUS), // clears ERL and BEV; IE still off
        addiu(T0, ZERO, -1),
        mtc0(T0, CAUSE),       // only IP0 and IP1 take
        ori(T1, ZERO, 0x0201), // IM1 | IE: IP0 still masked
        mtc0(T1, STATUS),
        NOP,
    ];
    let mut m = system(&[NOP], &main);
    steps(&mut m, 3);
    assert_eq!(cop0(&m).cause, 0x300);
    steps(&mut m, 2);
    // IP1 is set too, and IM1 is enabled: taken at once.
    m.step().unwrap();
    assert_eq!(m.cpu().pc, VECTOR);
    assert_eq!(cop0(&m).epc, addr(ENTRY + 20));
    assert_eq!(exc_code(&m), 0);
    // EXL masks everything while the handler runs.
    m.step().unwrap();
    assert_eq!(m.cpu().pc, VECTOR + 4);
}

#[test]
fn syscall_break_and_overflow_take_exceptions_with_the_right_epc() {
    for (word, code) in [(syscall(0x1234), 8), (brk(7), 9)] {
        let mut m = system(&[], &[mtc0(ZERO, STATUS), ori(T0, ZERO, 5), word]);
        steps(&mut m, 3);
        let c = cop0(&m);
        assert_eq!(m.cpu().pc, VECTOR);
        assert_eq!(
            (c.epc, c.cause & BD, exc_code(&m)),
            (addr(ENTRY + 8), 0, code)
        );
        assert_eq!(c.status & EXL, EXL);
        assert_eq!(
            m.cpu().steps,
            3,
            "the excepting instruction occupies a step"
        );
        assert_eq!(c.count, 1);
    }
    // In a delay slot: EPC is the branch, BD is set.
    let mut m = system(&[], &[mtc0(ZERO, STATUS), beq(ZERO, ZERO, 5), syscall(0)]);
    steps(&mut m, 3);
    assert_eq!(cop0(&m).epc, addr(ENTRY + 4));
    assert_eq!(cop0(&m).cause, BD | 8 << 2);

    let max = [lui(T0, 0x7FFF), ori(T0, T0, 0xFFFF), daddiu(T1, ZERO, 1)];
    for op in [
        add(T2, T0, T1),
        addi(T2, T0, 1),
        sub(T2, T3, T0),  // t3 = MIN32 below
        dadd(T2, T4, T1), // t4 = i64::MAX below
        daddi(T2, T4, 1),
        dsub(T2, T5, T1), // t5 = i64::MIN below
    ] {
        let mut main = vec![mtc0(ZERO, STATUS)];
        main.extend(max);
        main.extend([
            lui(T3, 0x8000),
            daddiu(T4, ZERO, -1),
            dsrl(T4, T4, 1),
            daddiu(T5, T4, 1),
            ori(T2, ZERO, 77),
            op,
        ]);
        let n = main.len();
        let mut m = system(&[], &main);
        steps(&mut m, n);
        assert_eq!(m.cpu().pc, VECTOR, "{op:#x}");
        assert_eq!(exc_code(&m), 12, "{op:#x}");
        assert_eq!(cop0(&m).epc, addr(ENTRY + 4 * (n as u32 - 1)), "{op:#x}");
        assert_eq!(reg(&m, T2), 77, "{op:#x}: destination untouched");
    }
}

#[test]
fn nested_exception_keeps_the_outer_epc_and_bd() {
    // The handler itself raises BREAK with EXL set.
    let mut m = system(
        &[brk(0)],
        &[mtc0(ZERO, STATUS), beq(ZERO, ZERO, 5), syscall(0)],
    );
    steps(&mut m, 3);
    assert_eq!(cop0(&m).cause, BD | 8 << 2);
    m.step().unwrap();
    let c = cop0(&m);
    assert_eq!(m.cpu().pc, VECTOR);
    assert_eq!(c.epc, addr(ENTRY + 4), "outer EPC kept");
    assert_eq!(c.cause, BD | 9 << 2, "outer BD kept, ExcCode updated");
}

#[test]
fn reset_bev_vectors_to_the_unmapped_boot_rom_and_halts_there() {
    let mut m = system(&[], &[syscall(0)]);
    m.step().unwrap();
    assert_eq!(m.cpu().pc, 0xFFFF_FFFF_BFC0_0380);
    assert_eq!(
        m.step(),
        Err(Fault::Unmapped {
            pc: 0xFFFF_FFFF_BFC0_0380,
            addr: 0xFFFF_FFFF_BFC0_0380
        })
    );
}

#[test]
fn eret_returns_through_error_epc_while_erl_is_set() {
    let back = ENTRY + 16;
    let mut m = system(
        &[],
        &[
            lui(T0, (back >> 16) as u16),
            ori(T0, T0, back as u16),
            mtc0(T0, ERROR_EPC),
            ERET,
            addiu(S2, S2, 1), // skipped: ERET has no delay slot
        ],
    );
    steps(&mut m, 4);
    assert_eq!(m.cpu().pc, addr(back));
    assert_eq!(m.cpu().next_pc, addr(back + 4));
    assert_eq!(cop0(&m).status, 1 << 22, "ERL cleared, BEV kept");
    assert_eq!(reg(&m, S2), 0);
}

#[test]
fn unsupported_system_operations_halt_without_side_effects() {
    let dmfc0 = 16 << 26 | 1 << 21 | T0 << 16 | EPC << 11;
    let tlbwi = 0x4200_0002;
    for (prefix, word) in [
        (vec![ori(T0, ZERO, 0x10)], mtc0(T0, STATUS)), // KSU: user mode
        (vec![lui(T0, 0x0200)], mtc0(T0, STATUS)),     // RE
        (vec![], mfc0(T0, 8)),                         // BadVAddr
        (vec![], mtc0(T0, 16)),                        // Config
        (vec![], dmfc0),
        (vec![], tlbwi),
        (vec![beq(ZERO, ZERO, 3)], ERET), // ERET in a delay slot
    ] {
        let n = prefix.len();
        let mut main = prefix;
        main.push(word);
        let mut m = system(&[], &main);
        steps(&mut m, n);
        let before = m.digest();
        assert!(
            matches!(m.step(), Err(Fault::Unimplemented { .. })),
            "{word:#x}"
        );
        assert_eq!(m.digest(), before, "{word:#x}");
    }
}

#[test]
fn timer_diagnostic_matches_its_model_and_the_clock() {
    let pads = program::script(600);
    let mut m = timer::machine();
    for (f, &p) in pads.iter().enumerate() {
        m.step_frame(p, timer::BUDGET).unwrap();
        if f % 97 == 0 {
            assert_eq!(timer::observed(&m), timer::expect(&pads[..=f]), "frame {f}");
        }
    }
    assert_eq!(timer::observed(&m), timer::expect(&pads));
    let c = cop0(&m);
    let (ticks, slot_ticks, _) = timer::timing(&m);
    // Count: set to COUNT_START by the 6th instruction, then one tick per even step.
    let s = m.cpu().steps;
    assert_eq!(c.count, timer::COUNT_START.wrapping_add((s / 2 - 3) as u32));
    assert!(c.count < timer::COUNT_START, "Count wrapped");
    // Every handled tick advanced Compare by PERIOD from its first value.
    let period = timer::PERIOD as u32;
    let first = timer::COUNT_START.wrapping_add(period);
    assert_eq!(c.compare, first.wrapping_add(period * ticks));
    // The last handled compare value has been reached, the next one not
    // (unless its interrupt is pending right now).
    let since = c.count.wrapping_sub(c.compare.wrapping_sub(period));
    assert!(since < period || c.cause & IP_TIMER != 0, "{since}");
    // Interrupts landed both in and out of delay slots.
    assert!(
        slot_ticks > 50 && slot_ticks < ticks / 2,
        "{slot_ticks} of {ticks}"
    );
    // Interrupts are transparent: same model without the timer at all.
    let mut quiet = timer::machine();
    let mut image = timer::image();
    let status = image
        .iter()
        .position(|&w| w == ori(T0, ZERO, 0x8001))
        .unwrap();
    image[status] = ori(T0, ZERO, 0x8000); // IM7 without IE: the timer never interrupts
    let mut silent = Machine::new_system(&image, timer::LOAD, timer::ENTRY);
    for &p in &pads {
        silent.step_frame(p, timer::BUDGET).unwrap();
        quiet.step_frame(p, timer::BUDGET).unwrap();
    }
    assert_eq!(timer::timing(&silent).0, 0);
    assert_eq!(timer::observed(&silent), timer::expect(&pads));
    assert_ne!(silent.digest(), quiet.digest());
}

fn encode(m: &Machine) -> Vec<u8> {
    let mut b = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut b).unwrap();
    b
}

fn seal(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let mut hash = 14695981039346656037u64;
    for &byte in &bytes[..n] {
        hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
    }
    bytes[n..].copy_from_slice(&hash.to_be_bytes());
}

#[test]
fn version_three_checkpoints_resume_at_every_boundary_including_interrupt_entry() {
    let pads = program::script(40);
    let mut source = timer::machine();
    for &p in &pads[..4] {
        source.step_frame(p, timer::BUDGET).unwrap();
    }
    // Single-step frames 4..8 call by call, covering interrupt entries,
    // handler bodies with IP7 pending and delay slots.
    let (mut entries, mut pending_in_handler) = (0, 0);
    for f in 4..8 {
        source.latch(pads[f]);
        let done = source.cpu().steps + source_frame_len(&pads, f);
        while source.cpu().steps < done {
            let bytes = encode(&source);
            assert_eq!(bytes.len(), SYSTEM_CHECKPOINT_SIZE);
            let mut target = timer::machine();
            target.restore_checkpoint(&bytes).unwrap();
            assert_eq!(target.snapshot(), source.snapshot());
            assert_eq!(encode(&target), bytes);
            let c = cop0(&source);
            pending_in_handler += (c.status & EXL != 0 && c.cause & IP_TIMER != 0) as u32;
            let pc = source.cpu().pc;
            source.step().unwrap();
            target.step().unwrap();
            entries += (source.cpu().pc == VECTOR && pc != VECTOR) as u32;
            assert_eq!(target.digest(), source.digest());
            // Finish the frame and two more in the copy.
            if source.cpu().steps % 7 == 0 {
                let mut copy = timer::machine();
                copy.restore_checkpoint(&encode(&source)).unwrap();
                let mut check = timer::machine();
                check.restore(&source.snapshot()).unwrap();
                for &p in &pads[f..f + 3] {
                    copy.step_frame(p, timer::BUDGET).unwrap();
                    check.step_frame(p, timer::BUDGET).unwrap();
                }
                assert_eq!(copy.digest(), check.digest());
            }
        }
    }
    assert!(entries >= 2, "{entries}");
    assert!(pending_in_handler > 10, "{pending_in_handler}");
}

/// Instructions frame `f` executes, measured on a separate machine.
fn source_frame_len(pads: &[Pad], f: usize) -> u64 {
    let mut m = timer::machine();
    for &p in &pads[..f] {
        m.step_frame(p, timer::BUDGET).unwrap();
    }
    m.step_frame(pads[f], timer::BUDGET).unwrap()
}

#[test]
fn version_three_wire_layout_and_rejections() {
    let mut m = timer::machine();
    for &p in &program::script(9) {
        m.step_frame(p, timer::BUDGET).unwrap();
    }
    let bytes = encode(&m);
    let c = cop0(&m);
    assert_eq!(bytes.len(), 65896);
    assert_eq!(&bytes[..8], b"OC64\x00\x00\x00\x03");
    let word = |i: usize| u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap());
    let double = |i: usize| u64::from_be_bytes(bytes[i..i + 8].try_into().unwrap());
    assert_eq!(double(32), m.cpu().steps);
    assert_eq!(word(312), program::script(9)[8].word());
    assert_eq!(
        (word(316), word(320), word(324), word(328)),
        (c.count, c.compare, c.status, c.cause)
    );
    assert_eq!(
        (double(332), double(340), word(348)),
        (c.epc, c.error_epc, c.delay as u32)
    );
    assert_eq!(word(352 + 0x1000), 9, "frame counter at RAM offset 0x1000");

    // Each kind of machine accepts only its own kind.
    let mut demo = program::machine();
    assert_eq!(
        demo.restore_checkpoint(&bytes),
        Err(RestoreError::Format(3))
    );
    assert_eq!(demo.restore(&m.snapshot()), Err(RestoreError::Format(3)));
    let demo_bytes = encode(&demo);
    assert_eq!(demo_bytes.len(), CHECKPOINT_SIZE);
    let mut other = timer::machine();
    assert_eq!(
        other.restore_checkpoint(&demo_bytes),
        Err(RestoreError::Format(2))
    );
    assert_eq!(
        other.restore(&demo.snapshot()),
        Err(RestoreError::Format(2))
    );

    let before = other.snapshot();
    for (offset, value) in [(351, 2u8), (319, 0), (325, 0x80), (327, 0x18), (328, 0x40)] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1; // unsealed: checksum
        assert_eq!(other.restore_checkpoint(&bad), Err(RestoreError::Checksum));
        if value != 0 {
            let mut forged = bytes.clone();
            forged[offset] |= value;
            seal(&mut forged);
            // flags = 2, reserved Status bit 23, KSU, Cause bit 30
            assert_eq!(
                other.restore_checkpoint(&forged),
                Err(RestoreError::Cop0),
                "{offset}"
            );
        }
        assert_eq!(other.snapshot(), before);
    }
    other.restore_checkpoint(&bytes).unwrap();
    assert_eq!(other.digest(), m.digest());
}

#[test]
fn rewind_inside_a_handler_replays_and_changed_input_diverges() {
    let pads = program::script(80);
    let mut m = timer::machine();
    for &p in &pads[..40] {
        m.step_frame(p, timer::BUDGET).unwrap();
    }
    m.latch(pads[40]);
    while cop0(&m).status & EXL == 0 || m.cpu().pc == VECTOR {
        m.step().unwrap();
    }
    let inside = m.snapshot();
    let digests: Vec<_> = pads[40..]
        .iter()
        .map(|&p| {
            m.step_frame(p, timer::BUDGET).unwrap();
            m.digest()
        })
        .collect();
    m.restore(&inside).unwrap();
    for (i, &p) in pads[40..].iter().enumerate() {
        m.step_frame(p, timer::BUDGET).unwrap();
        assert_eq!(m.digest(), digests[i], "replay {i}");
    }
    m.restore(&inside).unwrap();
    let mut changed = pads.clone();
    changed[41].y += 1;
    for &p in &changed[40..] {
        m.step_frame(p, timer::BUDGET).unwrap();
    }
    assert_ne!(m.digest(), *digests.last().unwrap());
    assert_eq!(timer::observed(&m), timer::expect(&changed));
}

#[test]
fn c_abi_for_system_machines() {
    unsafe {
        let m = ffi::oc_new_timer();
        assert_eq!(ffi::oc_machine_checkpoint_size(m), SYSTEM_CHECKPOINT_SIZE);
        // Room for any version: version 4 (video) is the largest.
        assert_eq!(ffi::oc_checkpoint_capacity(), CHECKPOINT_CAPACITY);
        assert!(CHECKPOINT_CAPACITY > SYSTEM_CHECKPOINT_SIZE);
        for f in 0..12u32 {
            assert!(ffi::oc_step_frame(m, f << 8, 1000) > 0);
        }
        assert_eq!(ffi::oc_cop0(m, STATUS), 0x8001);
        assert_eq!(ffi::oc_cop0(m, 8), u64::MAX);
        let count = ffi::oc_cop0(m, COUNT);
        let buf = ffi::oc_checkpoint_alloc();
        assert_eq!(ffi::oc_write_checkpoint(m, buf), 0);
        let d = ffi::oc_digest(m);
        ffi::oc_free(m);

        let demo = ffi::oc_new_demo();
        assert_eq!(ffi::oc_cop0(demo, COUNT), u64::MAX);
        assert_ne!(
            ffi::oc_restore_checkpoint(demo, buf, SYSTEM_CHECKPOINT_SIZE),
            0
        );
        let b = ffi::oc_new_timer();
        assert_ne!(
            ffi::oc_restore_checkpoint(b, buf, SYSTEM_CHECKPOINT_SIZE - 1),
            0
        );
        assert_eq!(
            ffi::oc_restore_checkpoint(b, buf, SYSTEM_CHECKPOINT_SIZE),
            0
        );
        assert_eq!((ffi::oc_digest(b), ffi::oc_cop0(b, COUNT)), (d, count));

        // The same buffer still carries a version 2 demo checkpoint.
        assert_eq!(ffi::oc_step_frame(demo, 0, 1000), 25);
        assert_eq!(ffi::oc_write_checkpoint(demo, buf), 0);
        let other = ffi::oc_new_demo();
        assert_eq!(ffi::oc_restore_checkpoint(other, buf, CHECKPOINT_SIZE), 0);
        assert_eq!(ffi::oc_digest(other), ffi::oc_digest(demo));
        ffi::oc_checkpoint_free(buf);
        for h in [demo, b, other] {
            ffi::oc_free(h);
        }
    }
}

#[test]
fn cop0_count_wraps_to_zero_compare_and_status_masks_reserved_bits() {
    // 1) Writing COUNT = 0xFFFF_FFFF with COMPARE = 0 fires IP_TIMER on the next Count tick
    //    (32-bit wraparound 0xFFFF_FFFF -> 0x0000_0000).
    // 2) Writing COUNT equal to COMPARE does not spuriously fire IP_TIMER immediately.
    // 3) Writing reserved/read-only Status bits (19, 21/TS, 23) masks them to 0 while keeping
    //    valid writable bits.
    let main = [
        mtc0(ZERO, COMPARE),             // step 1: Compare = 0
        addiu(T0, ZERO, -1),             // step 2: T0 = 0xFFFF_FFFF (Count ticks to 1)
        mtc0(T0, COUNT),                 // step 3: Count = 0xFFFF_FFFF
        NOP,                             // step 4: Count wraps 0xFFFF_FFFF -> 0 == Compare -> IP7!
        mtc0(ZERO, COMPARE),             // step 5: clears IP7
        mtc0(ZERO, COUNT),               // step 6: ticks Count to 1, then sets Count = 0 (== Compare, must NOT raise IP7)
        lui(T1, 0x00AA),                 // step 7: bits 23, 21, 19, 17 set
        mtc0(T1, STATUS),                // step 8: masks out bits 23, 21, 19 -> leaves bit 17 (0x0002_0000)
        mfc0(S0, STATUS),                // step 9
    ];
    let mut m = system(&[], &main);
    steps(&mut m, 4);
    assert_eq!(cop0(&m).count, 0);
    assert_eq!(cop0(&m).cause & IP_TIMER, IP_TIMER);
    steps(&mut m, 2);
    assert_eq!(cop0(&m).count, 0);
    assert_eq!(cop0(&m).cause & IP_TIMER, 0);
    steps(&mut m, 3);
    assert_eq!(reg(&m, S0), 0x0002_0000);
    // Checkpoint round-trip validates the masked Status register cleanly.
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();
    let mut restored = system(&[], &main);
    restored.restore_checkpoint(&cp).unwrap();
    assert_eq!(restored.digest(), m.digest());
}
