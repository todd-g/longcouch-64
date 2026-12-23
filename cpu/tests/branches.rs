//! The integer branch families: BEQ/BNE/BLEZ/BGTZ, their likely forms, and
//! REGIMM BLTZ/BGEZ with likely and linking variants.
//!
//! Instruction words below are hand-encoded hex (not built with `asm`), and
//! every taken/untaken expectation is written out by hand per input value.
use longcouch_64::asm::*;
use longcouch_64::cop0::{BD, COMPARE, COUNT, EXL, IP_TIMER, STATUS};
use longcouch_64::{Fault, Machine};

const BASE: u32 = 0x8000_0000;
const VECTOR_ADDR: u32 = 0x8000_0180;
const ENTRY: u32 = 0x8000_0400;
const VECTOR: u64 = 0xFFFF_FFFF_8000_0180;

fn addr(a: u32) -> u64 {
    a as i32 as i64 as u64
}

fn steps(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

fn reg(m: &Machine, r: u32) -> u64 {
    m.cpu().gpr[r as usize]
}

// Raw words used for setup: lui s0,0x8000 ; ori s0,zero,1 ; dsll32 s0,s0,0.
const LUI_S0_8000: u32 = 0x3C10_8000;
const ORI_S0_1: u32 = 0x3410_0001;
const DSLL32_S0: u32 = 0x0010_803C;

/// S0 values: negative (sign-extended 0x8000_0000), zero, one, and 1 << 32
/// (positive, with a zero low word: catches 32-bit-only compares).
const VALUES: [(&str, [u32; 2]); 4] = [
    ("neg", [LUI_S0_8000, 0]),
    ("zero", [0, 0]),
    ("one", [ORI_S0_1, 0]),
    ("2^32", [ORI_S0_1, DSLL32_S0]),
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Plain,
    Likely,
}

/// (name, word with rs = s0 (and rt = zero where used), offset +2, kind,
/// links, taken for [neg, zero, one, 2^32]).
const CASES: [(&str, u32, Kind, bool, [bool; 4]); 16] = [
    (
        "beq",
        0x1200_0002,
        Kind::Plain,
        false,
        [false, true, false, false],
    ),
    (
        "bne",
        0x1600_0002,
        Kind::Plain,
        false,
        [true, false, true, true],
    ),
    (
        "blez",
        0x1A00_0002,
        Kind::Plain,
        false,
        [true, true, false, false],
    ),
    (
        "bgtz",
        0x1E00_0002,
        Kind::Plain,
        false,
        [false, false, true, true],
    ),
    (
        "beql",
        0x5200_0002,
        Kind::Likely,
        false,
        [false, true, false, false],
    ),
    (
        "bnel",
        0x5600_0002,
        Kind::Likely,
        false,
        [true, false, true, true],
    ),
    (
        "blezl",
        0x5A00_0002,
        Kind::Likely,
        false,
        [true, true, false, false],
    ),
    (
        "bgtzl",
        0x5E00_0002,
        Kind::Likely,
        false,
        [false, false, true, true],
    ),
    (
        "bltz",
        0x0600_0002,
        Kind::Plain,
        false,
        [true, false, false, false],
    ),
    (
        "bgez",
        0x0601_0002,
        Kind::Plain,
        false,
        [false, true, true, true],
    ),
    (
        "bltzl",
        0x0602_0002,
        Kind::Likely,
        false,
        [true, false, false, false],
    ),
    (
        "bgezl",
        0x0603_0002,
        Kind::Likely,
        false,
        [false, true, true, true],
    ),
    (
        "bltzal",
        0x0610_0002,
        Kind::Plain,
        true,
        [true, false, false, false],
    ),
    (
        "bgezal",
        0x0611_0002,
        Kind::Plain,
        true,
        [false, true, true, true],
    ),
    (
        "bltzall",
        0x0612_0002,
        Kind::Likely,
        true,
        [true, false, false, false],
    ),
    (
        "bgezall",
        0x0613_0002,
        Kind::Likely,
        true,
        [false, true, true, true],
    ),
];

/// Layout: [setup0, setup1, branch, slot (T0++), fall-through (T1++), target (T2++), spin].
/// Five steps: setup, setup, branch, then two of slot/fall-through/target.
#[test]
fn every_branch_taken_untaken_and_annulled() {
    const ADDIU_T0: u32 = 0x2508_0001; // addiu t0,t0,1
    const ADDIU_T1: u32 = 0x2529_0001; // addiu t1,t1,1
    const ADDIU_T2: u32 = 0x254A_0001; // addiu t2,t2,1
    const SPIN: u32 = 0x1000_FFFF; // beq zero,zero,-1
    for (name, word, kind, links, taken) in CASES {
        for (vi, (vname, setup)) in VALUES.iter().enumerate() {
            let code = [
                setup[0], setup[1], word, ADDIU_T0, ADDIU_T1, ADDIU_T2, SPIN, 0,
            ];
            let mut m = Machine::new(&code, BASE);
            steps(&mut m, 5);
            let got = (reg(&m, T0), reg(&m, T1), reg(&m, T2));
            let (want, pc) = match (taken[vi], kind) {
                (true, _) => ((1, 0, 1), BASE + 24),             // slot, target
                (false, Kind::Plain) => ((1, 1, 0), BASE + 20),  // slot, fall-through
                (false, Kind::Likely) => ((0, 1, 1), BASE + 24), // annulled slot
            };
            assert_eq!(got, want, "{name} {vname}");
            assert_eq!(m.cpu().pc, addr(pc), "{name} {vname}: pc");
            // The link is the address after the slot, taken or not.
            let ra = if links { addr(BASE + 16) } else { 0 };
            assert_eq!(reg(&m, RA), ra, "{name} {vname}: ra");
            assert_eq!(m.cpu().steps, 5);
        }
    }
}

#[test]
fn encoders_match_hand_encoded_words() {
    let pairs = [
        (blez(T2, 5), 0x1940_0005),
        (bgtz(S0, -1), 0x1E00_FFFF),
        (beql(T0, T1, 4), 0x5109_0004),
        (bnel(A0, ZERO, -3), 0x5480_FFFD),
        (blezl(V0, 1), 0x5840_0001),
        (bgtzl(S0, 1), 0x5E00_0001),
        (bltz(A1, 7), 0x04A0_0007),
        (bgez(T9, -8), 0x0721_FFF8),
        (bltzl(T3, 2), 0x0562_0002),
        (bgezl(S7, 2), 0x06E3_0002),
        (bltzal(A0, 3), 0x0490_0003),
        (bgezal(ZERO, 6), 0x0411_0006),
        (bltzall(T4, -2), 0x0592_FFFE),
        (bgezall(ZERO, -1), 0x0413_FFFF),
    ];
    for (i, (got, want)) in pairs.into_iter().enumerate() {
        assert_eq!(got, want, "pair {i}: {got:#010x} != {want:#010x}");
    }
}

#[test]
fn backward_likely_loop_counts_down() {
    // Hand trace: the slot runs on every taken pass (3, 2, 1 -> 0), then the
    // untaken pass at s0 = 0 annuls it, so s0 ends at 0 and t0 counts 3.
    let code = [
        0x3410_0003, // ori s0,zero,3
        0x5E00_FFFF, // L: bgtzl s0,L (offset -1 from the slot)
        0x2610_FFFF, // addiu s0,s0,-1 (slot)
        0x2508_0001, // addiu t0,t0,1
    ];
    let mut m = Machine::new(&code, BASE);
    // ori; three (branch, slot) pairs; the annulled branch; then addiu t0.
    steps(&mut m, 1 + 6 + 1 + 1);
    assert_eq!((reg(&m, S0), reg(&m, T0)), (0, 1));
    assert_eq!(m.cpu().pc, addr(BASE + 16));
}

#[test]
fn reserved_encodings_still_fault() {
    // REGIMM selector 8 (TGEI) and BLEZ/BGTZL with a nonzero rt field.
    for bad in [0x0608_0000u32, 0x1A01_0002, 0x5E11_0002] {
        let mut m = Machine::new(&[bad], BASE);
        let before = m.digest();
        assert!(
            matches!(m.step(), Err(Fault::Unimplemented { .. })),
            "{bad:#010x}"
        );
        assert_eq!(m.digest(), before);
    }
}

/// Same shape as tests/system.rs: the timer fires on the tick of step 8 (the
/// branch at index 7). Slot (index 8) bumps S2, fall-through (9) S3, target (10) S4.
fn delay_slot_program(branch: u32) -> Machine {
    let handler = [
        ori(K0, ZERO, 100),
        mtc0(K0, COMPARE),
        addiu(S5, S5, 1),
        ERET,
    ];
    let main = [
        ori(T0, ZERO, 0x8001),
        ori(T1, ZERO, 3),
        mtc0(ZERO, COUNT),
        mtc0(T1, COMPARE),
        mtc0(T0, STATUS),
        NOP,
        NOP,
        branch,
        addiu(S2, S2, 1),
        addiu(S3, S3, 1),
        addiu(S4, S4, 1),
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    let mut image = handler.to_vec();
    image.resize(((ENTRY - VECTOR_ADDR) / 4) as usize, NOP);
    image.extend_from_slice(&main);
    Machine::new_system(&image, VECTOR_ADDR, ENTRY)
}

#[test]
fn interrupt_in_a_likely_or_linking_slot_replays_the_branch() {
    // beql zero,zero,+2 ; bgezall zero,+2 ; bltzal zero,+2 (untaken, links).
    let cases = [
        ("beql taken", 0x5000_0002u32, (0, 1), 0),
        ("bgezall taken", 0x0413_0002, (0, 1), addr(ENTRY + 36)),
        ("bltzal untaken", 0x0410_0002, (1, 1), addr(ENTRY + 36)),
    ];
    for (name, branch, (fell_through, target), link) in cases {
        let mut m = delay_slot_program(branch);
        let branch_at = addr(ENTRY + 28);
        steps(&mut m, 8);
        assert_eq!(m.cpu().pc, addr(ENTRY + 32), "{name}: at the slot");
        m.step().unwrap();
        let c = m.cop0().unwrap().clone();
        assert_eq!(m.cpu().pc, VECTOR, "{name}");
        assert_eq!(c.epc, branch_at, "{name}: EPC names the branch");
        assert_eq!(c.cause, BD | IP_TIMER, "{name}");
        assert_eq!(c.status & EXL, EXL);
        steps(&mut m, 4);
        assert_eq!(m.cpu().pc, branch_at, "{name}: ERET returns to the branch");
        steps(&mut m, 4);
        assert_eq!(reg(&m, S2), 1, "{name}: slot ran once");
        assert_eq!((reg(&m, S3), reg(&m, S4)), (fell_through, target), "{name}");
        assert_eq!(reg(&m, S5), 1, "{name}");
        assert_eq!(reg(&m, RA), link, "{name}: link");
    }
}

#[test]
fn interrupt_after_an_annulled_likely_branch_is_not_in_a_slot() {
    // bnel zero,zero,+2: untaken, so the slot is skipped and the instruction
    // at ENTRY + 36 (fall-through) is the one the interrupt interrupts.
    let mut m = delay_slot_program(0x5400_0002);
    steps(&mut m, 8);
    assert_eq!(m.cpu().pc, addr(ENTRY + 36), "slot annulled");
    m.step().unwrap();
    let c = m.cop0().unwrap().clone();
    assert_eq!(m.cpu().pc, VECTOR);
    assert_eq!(c.epc, addr(ENTRY + 36), "EPC names the fall-through");
    assert_eq!(c.cause, IP_TIMER, "BD clear");
    steps(&mut m, 4);
    assert_eq!(m.cpu().pc, addr(ENTRY + 36));
    steps(&mut m, 2);
    assert_eq!((reg(&m, S2), reg(&m, S3), reg(&m, S4)), (0, 1, 1));
}
