//! HI/LO, multiply/divide and 64-bit integer instructions.
//!
//! Three independent sources of truth: a hand-written corner table (values
//! worked out by hand, not by either implementation), `reference` (limb
//! multiply and shift-subtract division), and small naive models below for
//! the adds and shifts. Every operation runs through the interpreter, not only
//! through the `muldiv` helper.
use longcouch_64::asm::*;
use longcouch_64::reference::{self, MULDIV};
use longcouch_64::{
    arith, ffi, muldiv, program, Fault, Machine, Pad, RestoreError, CHECKPOINT_SIZE,
    CHECKPOINT_SIZE_V1,
};

const BASE: u32 = 0x8000_0000;
const DATA: u32 = 0x4000; // physical offset of operand pairs in batch programs
const MIN32: u64 = 0xFFFF_FFFF_8000_0000;
const MIN64: u64 = 1 << 63;
const MAX: u64 = u64::MAX;

/// Deterministic splitmix64.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Mostly the shapes real code produces: sign-extended words, small
    /// values, boundaries, and some raw 64-bit noise.
    fn operand(&mut self) -> u64 {
        let r = self.next();
        match r % 6 {
            0 => BOUNDARY[(r >> 8) as usize % BOUNDARY.len()],
            1 => (r >> 8) as u32 as i32 as i64 as u64,
            2 => ((r >> 8) as i8) as i64 as u64,
            3 => (r >> 8) as u32 as u64,
            _ => self.next(),
        }
    }
}

const BOUNDARY: [u64; 18] = [
    0,
    1,
    2,
    3,
    MAX,
    MAX - 1,
    0x7FFF_FFFF,
    MIN32,
    0x8000_0000, // not sign-extended
    0xFFFF_FFFF, // not sign-extended
    0x7FFF_FFFF_FFFF_FFFF,
    MIN64,
    0x1_0000_0000,
    0xFFFF_FFFF_0000_0000,
    0x1_FFFF_FFFF,
    0xAAAA_AAAA_5555_5555,
    0xFFFF_FFFF_FFFF_FFFB, // -5
    5,
];

fn pairs(seed: u64, random: usize) -> Vec<(u64, u64)> {
    let mut v: Vec<_> = BOUNDARY
        .iter()
        .flat_map(|&a| BOUNDARY.iter().map(move |&b| (a, b)))
        .collect();
    let mut rng = Rng(seed);
    v.extend((0..random).map(|_| (rng.operand(), rng.operand())));
    v
}

/// Run `body` (reading t0, t1; leaving results in t2, t3) once per pair
/// through the interpreter, and return (t2, t3) for each.
fn batch(body: &[u32], input: &[(u64, u64)]) -> Vec<(u64, u64)> {
    assert!(DATA as usize + input.len() * 16 <= longcouch_64::RAM_SIZE);
    let mut code = vec![
        lui(S0, 0x8000),
        ori(S0, S0, DATA as u16),
        ori(S1, ZERO, input.len() as u16),
        lui(S2, 0xBFF0),
        ld(T0, 0, S0),
        ld(T1, 8, S0),
    ];
    let top = 4;
    code.extend(body);
    code.extend([sd(T2, 0, S0), sd(T3, 8, S0), addiu(S1, S1, -1)]);
    let back = top as i16 - code.len() as i16 - 1;
    code.extend([
        bne(S1, ZERO, back),
        daddiu(S0, S0, 16),
        sw(ZERO, 4, S2),
        NOP,
    ]);
    assert!(code.len() * 4 <= DATA as usize);
    code.resize(DATA as usize / 4, NOP);
    for &(a, b) in input {
        code.extend([(a >> 32) as u32, a as u32, (b >> 32) as u32, b as u32]);
    }
    let mut m = Machine::new(&code, BASE);
    let steps = m
        .step_frame(Pad::default(), 100 + 32 * input.len() as u64)
        .unwrap();
    assert_eq!(steps, 5 + (body.len() as u64 + 7) * input.len() as u64);
    (0..input.len() as u32)
        .map(|i| {
            let at = BASE + DATA + 16 * i;
            (m.peek64(at).unwrap(), m.peek64(at + 8).unwrap())
        })
        .collect()
}

fn word(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

#[test]
fn corner_cases_match_hand_worked_values() {
    // (op, rs, rt, hi, lo), each derived by hand from the rules in the README.
    let table: &[(&str, u64, u64, u64, u64)] = &[
        ("MULT", MAX, MAX, 0, 1),
        ("MULT", MIN32, MIN32, 0x4000_0000, 0),
        ("MULT", MIN32, MAX, 0, MIN32), // +2^31 wraps the low word negative
        ("MULT", 0x1_0000_0002, 3, 0, 6), // upper halves are ignored
        ("MULTU", MAX, MAX, MAX - 1, 1), // 0xFFFFFFFE sign-extends
        ("MULTU", 0x8000_0000, 2, 1, 0),
        ("DIV", 7, 0xFFFF_FFFF_FFFF_FFFE, 1, word(-3i64 as u64)),
        ("DIV", word(-7i64 as u64), 2, MAX, word(-3i64 as u64)),
        ("DIV", MIN32, MAX, 0, MIN32),     // i32::MIN / -1
        ("DIV", 5, 0, 5, MAX),             // by zero, positive dividend
        ("DIV", 0, 0, 0, MAX),             // zero counts as non-negative
        ("DIV", MIN32, 0, MIN32, 1),       // by zero, negative dividend
        ("DIV", 0x8000_0000, 0, MIN32, 1), // low word is what divides
        ("DIVU", 0x8000_0000, 0, MIN32, MAX),
        ("DIVU", MAX, 2, 1, 0x7FFF_FFFF),
        ("DIVU", 7, MAX, 7, 0), // divisor is 0xFFFFFFFF unsigned
        ("DMULT", MIN64, MIN64, 0x4000_0000_0000_0000, 0),
        ("DMULT", MIN64, MAX, 0, MIN64),
        ("DMULT", MAX, 5, MAX, MAX - 4),
        ("DMULTU", MAX, MAX, MAX - 1, 1),
        ("DMULTU", 1 << 32, 1 << 32, 1, 0),
        ("DDIV", MIN64, MAX, 0, MIN64),     // i64::MIN / -1
        ("DDIV", MAX - 6, 2, MAX, MAX - 2), // -7 / 2 = -3 rem -1
        ("DDIV", 9, 0, 9, MAX),
        ("DDIV", MIN64, 0, MIN64, 1),
        ("DDIVU", MIN64, 0, MIN64, MAX),
        ("DDIVU", MAX, 0x1_0000_0000, 0xFFFF_FFFF, 0xFFFF_FFFF),
        ("DDIVU", 5, MAX, 5, 0),
    ];
    for &(op, s, t, hi, lo) in table {
        let funct = 24 + MULDIV.iter().position(|&m| m == op).unwrap() as u32;
        assert_eq!(
            reference::hilo(op, s, t),
            (hi, lo),
            "reference {op} {s:x} {t:x}"
        );
        assert_eq!(
            muldiv(funct, s, t),
            (hi, lo),
            "interpreter {op} {s:x} {t:x}"
        );
        let body = [muldiv_word(funct), mfhi(T2), mflo(T3)];
        assert_eq!(batch(&body, &[(s, t)]), [(hi, lo)], "executed {op}");
    }
}

fn muldiv_word(funct: u32) -> u32 {
    longcouch_64::asm::muldiv(funct, T0, T1)
}

#[test]
fn muldiv_helper_agrees_with_reference_on_random_and_boundary_operands() {
    for (i, op) in MULDIV.iter().enumerate() {
        for (s, t) in pairs(0x5EED + i as u64, 20_000) {
            assert_eq!(
                muldiv(24 + i as u32, s, t),
                reference::hilo(op, s, t),
                "{op} {s:#x} {t:#x}"
            );
        }
    }
}

#[test]
fn executed_muldiv_agrees_with_reference() {
    for (i, op) in MULDIV.iter().enumerate() {
        let input = pairs(0xD1CE + i as u64, 2_000);
        let body = [muldiv_word(24 + i as u32), mfhi(T2), mflo(T3)];
        for (&(s, t), got) in input.iter().zip(batch(&body, &input)) {
            assert_eq!(got, reference::hilo(op, s, t), "{op} {s:#x} {t:#x}");
        }
    }
}

/// Naive models for the 64-bit and register-shift ALU, written with i128/u128
/// so they share no code path with the interpreter's shifts.
fn alu(name: &str, v: u64, n: u64) -> Option<u64> {
    let (wide, signed) = (v as u128, v as i64 as i128);
    Some(match name {
        "DADDU" => (wide + n as u128) as u64,
        "DSUBU" => (wide + (1u128 << 64) - n as u128) as u64,
        "DADD" => {
            let r = signed + n as i64 as i128;
            if r < i64::MIN as i128 || r > i64::MAX as i128 {
                return None;
            }
            r as u64
        }
        "DSUB" => {
            let r = signed - n as i64 as i128;
            if r < i64::MIN as i128 || r > i64::MAX as i128 {
                return None;
            }
            r as u64
        }
        "ADD" | "SUB" => {
            let (a, b) = (v as i32 as i128, n as i32 as i128);
            let r = if name == "ADD" { a + b } else { a - b };
            if r < i32::MIN as i128 || r > i32::MAX as i128 {
                return None;
            }
            r as i64 as u64
        }
        "DSLLV" => (wide << (n % 64)) as u64,
        "DSRLV" => (wide >> (n % 64)) as u64,
        "DSRAV" => (signed >> (n % 64)) as u64,
        "SLLV" => word((wide << (n % 32)) as u64),
        "SRLV" => word(((v & 0xFFFF_FFFF) >> (n % 32)) as u64),
        // Arithmetic right shift of the whole register, keeping the low word.
        "SRAV" => word((signed >> (n % 32)) as u64),
        _ => unreachable!(),
    })
}

#[test]
fn executed_64_bit_and_variable_shift_alu_agrees_with_naive_model() {
    type Enc = fn(u32, u32, u32) -> u32;
    let ops: [(&str, Enc); 12] = [
        ("DADDU", daddu),
        ("DSUBU", dsubu),
        ("DADD", dadd),
        ("DSUB", dsub),
        ("ADD", add),
        ("SUB", sub),
        ("DSLLV", dsllv),
        ("DSRLV", dsrlv),
        ("DSRAV", dsrav),
        ("SLLV", sllv),
        ("SRLV", srlv),
        ("SRAV", srav),
    ];
    for (i, (name, enc)) in ops.into_iter().enumerate() {
        // Shifts encode (rd, rt = value, rs = amount); the others (rd, rs, rt).
        let body = [enc(T2, T0, T1), or(T3, ZERO, ZERO)];
        let input: Vec<_> = pairs(0xA1 + i as u64, 1_500)
            .into_iter()
            .filter(|&(v, n)| alu(name, v, n).is_some())
            .collect();
        for (&(v, n), (got, _)) in input.iter().zip(batch(&body, &input)) {
            assert_eq!(Some(got), alu(name, v, n), "{name} {v:#x} {n:#x}");
        }
    }
}

#[test]
fn immediate_shifts_and_adds_agree_with_naive_model() {
    let mut rng = Rng(77);
    let values: Vec<_> = BOUNDARY
        .iter()
        .copied()
        .chain((0..46).map(|_| rng.operand()))
        .collect();
    let input: Vec<_> = values.iter().map(|&v| (v, 0)).collect();
    type Enc = fn(u32, u32, u32) -> u32;
    let shifts: [(&str, Enc, u32); 9] = [
        ("SLL", sll, 0),
        ("SRL", srl, 0),
        ("SRA", sra, 0),
        ("DSLL", dsll, 0),
        ("DSRL", dsrl, 0),
        ("DSRA", dsra, 0),
        ("DSLL32", dsll32, 32),
        ("DSRL32", dsrl32, 32),
        ("DSRA32", dsra32, 32),
    ];
    for (name, enc, extra) in shifts {
        for sa in 0..32 {
            let body = [enc(T2, T0, sa), or(T3, ZERO, ZERO)];
            for (&v, (got, _)) in values.iter().zip(batch(&body, &input)) {
                let n = (sa + extra) as u64;
                let want = match name {
                    "SLL" => alu("SLLV", v, n).unwrap(),
                    "SRL" => alu("SRLV", v, n).unwrap(),
                    "SRA" => alu("SRAV", v, n).unwrap(),
                    "DSLL" | "DSLL32" => alu("DSLLV", v, n).unwrap(),
                    "DSRL" | "DSRL32" => alu("DSRLV", v, n).unwrap(),
                    _ => alu("DSRAV", v, n).unwrap(),
                };
                assert_eq!(got, want, "{name} {v:#x} by {sa}");
            }
        }
    }
    for imm in [0i16, 1, -1, 0x7FFF, -0x8000, 1234, -4321] {
        let body = [daddiu(T2, T0, imm), addiu(T3, T0, imm)];
        for (&v, (d, w)) in values.iter().zip(batch(&body, &input)) {
            assert_eq!(d, alu("DADDU", v, imm as i64 as u64).unwrap(), "DADDIU");
            assert_eq!(w, word(v.wrapping_add(imm as i64 as u64)), "ADDIU");
        }
        let ok: Vec<_> = input
            .iter()
            .copied()
            .filter(|&(v, _)| {
                alu("DADD", v, imm as i64 as u64).is_some()
                    && alu("ADD", v, imm as i64 as u64).is_some()
            })
            .collect();
        let body = [daddi(T2, T0, imm), addi(T3, T0, imm)];
        for (&(v, _), (d, w)) in ok.iter().zip(batch(&body, &ok)) {
            assert_eq!(Some(d), alu("DADD", v, imm as i64 as u64), "DADDI");
            assert_eq!(Some(w), alu("ADD", v, imm as i64 as u64), "ADDI");
        }
    }
}

/// Load `values` from RAM into t0, t1 with LD, then run `tail`.
fn with_operands(a: u64, b: u64, tail: &[u32]) -> Machine {
    let mut code = vec![lui(S0, 0x8000), ld(T0, 0x100, S0), ld(T1, 0x108, S0)];
    code.extend(tail);
    code.resize(0x40, NOP);
    code.extend([(a >> 32) as u32, a as u32, (b >> 32) as u32, b as u32]);
    let mut m = Machine::new(&code, BASE);
    for _ in 0..3 {
        m.step().unwrap();
    }
    m
}

#[test]
fn overflowing_trap_arithmetic_halts_before_writeback() {
    let max = 0x7FFF_FFFF_FFFF_FFFF;
    for (a, b, op) in [
        (0x7FFF_FFFF, 1, add(T2, T0, T1)),
        (MIN32, 1, sub(T2, T0, T1)),
        (max, 1, dadd(T2, T0, T1)),
        (MIN64, 1, dsub(T2, T0, T1)),
        (0x7FFF_FFFF, 0, addi(T2, T0, 1)),
        (max, 0, daddi(T2, T0, 1)),
        // ADD sees only the low words: 0x1_7FFFFFFF + 1 still overflows.
        (0x1_7FFF_FFFF, 1, add(T2, T0, T1)),
    ] {
        let mut m = with_operands(a, b, &[op]);
        let before = m.digest();
        let pc = m.cpu().pc;
        assert_eq!(m.step(), Err(Fault::Overflow { pc }), "{op:#x}");
        assert_eq!(m.digest(), before);
        assert_eq!(m.cpu().gpr[T2 as usize], 0);
    }
    // One less does not trap.
    let mut m = with_operands(0x7FFF_FFFE, 1, &[add(T2, T0, T1)]);
    m.step().unwrap();
    assert_eq!(m.cpu().gpr[T2 as usize], 0x7FFF_FFFF);
}

#[test]
fn hi_lo_moves_and_reads_in_delay_slots() {
    let mut m = with_operands(
        0x1234_5678_9ABC_DEF0,
        MAX,
        &[
            mthi(T0),
            mtlo(T1),
            beq(ZERO, ZERO, 2),
            mfhi(T2), // delay slot of a taken branch
            mflo(T2), // skipped
            jal(BASE + 4 * 12),
            mflo(T3), // delay slot of JAL
            NOP,
            NOP,
            dmultu(T0, T1), // the subroutine
            jr(RA),
            mfhi(T4), // reads the product in JR's slot
        ],
    );
    for _ in 0..9 {
        m.step().unwrap();
    }
    let g = m.cpu().gpr;
    assert_eq!(g[T2 as usize], 0x1234_5678_9ABC_DEF0);
    assert_eq!(g[T3 as usize], MAX);
    let (hi, lo) = reference::hilo("DMULTU", g[T0 as usize], MAX);
    assert_eq!((m.cpu().hi, m.cpu().lo), (hi, lo));
    assert_eq!(g[T4 as usize], hi);
    assert_eq!(m.cpu().pc, (BASE + 4 * 10) as i32 as i64 as u64); // JAL's return
                                                                  // MTHI leaves LO alone and vice versa; MFHI to $zero writes nothing.
    let mut m = with_operands(7, 9, &[mtlo(T0), mthi(T1), mtlo(T1), mfhi(ZERO)]);
    for _ in 0..4 {
        m.step().unwrap();
    }
    assert_eq!((m.cpu().hi, m.cpu().lo, m.cpu().gpr[0]), (9, 9, 0));
}

#[test]
fn hi_and_lo_are_part_of_the_digest() {
    let mut m = with_operands(0x55, 0, &[mthi(T0), mtlo(T0)]);
    let before = m.digest();
    m.step().unwrap();
    assert_ne!(m.digest(), before);
    m.step().unwrap();
    // Forge each register alone in the bytes: the digest must notice.
    let bytes = encode(&m);
    for offset in [303, 311] {
        let mut forged = bytes.clone();
        forged[offset] ^= 1;
        reseal(&mut forged);
        let mut other = with_operands(0x55, 0, &[mthi(T0), mtlo(T0)]);
        other.restore_checkpoint(&forged).unwrap();
        assert_ne!(other.digest(), m.digest(), "offset {offset}");
    }
}

fn reseal(bytes: &mut [u8]) {
    let n = bytes.len() - 8;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in &bytes[..n] {
        hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    bytes[n..].copy_from_slice(&hash.to_be_bytes());
}

#[test]
fn narrow_and_wide_loads_extend_correctly() {
    let mut m = with_operands(
        0x8081_8283_8485_8687,
        0,
        &[
            lb(T2, 0x100, S0),
            lbu(T3, 0x101, S0),
            lh(T4, 0x102, S0),
            lhu(T5, 0x104, S0),
            lwu(T6, 0x100, S0),
            lw(T7, 0x104, S0),
            sh(T0, 0x112, S0),
            sd(T0, 0x118, S0),
        ],
    );
    for _ in 0..8 {
        m.step().unwrap();
    }
    let g = m.cpu().gpr;
    assert_eq!(g[T2 as usize], 0xFFFF_FFFF_FFFF_FF80);
    assert_eq!(g[T3 as usize], 0x81);
    assert_eq!(g[T4 as usize], 0xFFFF_FFFF_FFFF_8283);
    assert_eq!(g[T5 as usize], 0x8485);
    assert_eq!(g[T6 as usize], 0x8081_8283);
    assert_eq!(g[T7 as usize], 0xFFFF_FFFF_8485_8687);
    assert_eq!(m.peek(BASE + 0x110), Some(0x0000_8687));
    assert_eq!(m.peek64(BASE + 0x118), Some(0x8081_8283_8485_8687));
    // Doublewords need 8-byte alignment, and the pad latch is word-only.
    for bad in [ld(T2, 0x104, S0), sd(T0, 0x10C, S0)] {
        let mut m = with_operands(0, 0, &[bad]);
        assert!(matches!(m.step(), Err(Fault::Unaligned { .. })));
    }
    let mut m = with_operands(0, 0, &[lui(S1, 0xBFF0), ld(T2, 0, S1)]);
    m.step().unwrap();
    assert!(matches!(m.step(), Err(Fault::Unmapped { .. })));
}

#[test]
fn arithmetic_diagnostic_matches_reference_model_frame_by_frame() {
    let pads = program::script(240);
    let mut m = arith::machine();
    for (f, &p) in pads.iter().enumerate() {
        let n = m.step_frame(p, arith::BUDGET).unwrap();
        assert_eq!(n, arith::frame_steps(f, p), "frame {f} instructions");
        assert_eq!(arith::observed(&m), arith::expect(&pads[..=f]), "frame {f}");
    }
    // The script reaches both division corners with A held.
    let corner = |y: i8| pads.iter().any(|p| p.y == y && p.buttons & Pad::A != 0);
    assert!(corner(-1) && corner(0));
}

fn encode(m: &Machine) -> Vec<u8> {
    let mut bytes = vec![0; CHECKPOINT_SIZE];
    m.write_checkpoint(&mut bytes).unwrap();
    bytes
}

#[test]
fn checkpoint_at_every_boundary_of_a_multiply_divide_frame_resumes_exactly() {
    let pads = program::script(24);
    let mut source = arith::machine();
    for &p in &pads[..15] {
        source.step_frame(p, BUDGET_ARITH).unwrap();
    }
    // Frame 15 holds A with stick Y = -1: i32::MIN / -1 and i64::MIN / -1.
    let p = pads[15];
    assert_eq!((p.buttons & Pad::A, p.y), (Pad::A, -1));
    let start = source.snapshot();
    let finish = |m: &mut Machine| {
        for &p in &pads[15..] {
            m.step_frame(p, BUDGET_ARITH).unwrap();
        }
        m.digest()
    };
    let want = finish(&mut source);
    source.restore(&start).unwrap();
    source.latch(p);
    let total = arith::frame_steps(15, p);
    let mut seen_pending_product = 0;
    for i in 0..total {
        // Every instruction boundary: a fresh machine resumes from the bytes.
        let mut resumed = arith::machine();
        resumed.restore_checkpoint(&encode(&source)).unwrap();
        assert_eq!(resumed.snapshot(), source.snapshot(), "boundary {i}");
        assert_eq!(finish(&mut resumed), want, "boundary {i}");
        let next = source.peek(source.cpu().pc as u32).unwrap();
        if next == jal_fold() && source.cpu().hi | source.cpu().lo != 0 {
            seen_pending_product += 1;
        }
        source.step().unwrap();
    }
    // Every multiply/divide and MTHI/MTLO pair left a value pending at a JAL.
    assert!(seen_pending_product >= 16);
}

const BUDGET_ARITH: u64 = arith::BUDGET;

fn jal_fold() -> u32 {
    let image = arith::image();
    let fold = arith::LOAD + 4 * (image.len() as u32 - 6);
    jal(fold)
}

#[test]
fn rewind_mid_computation_replays_and_changed_input_diverges() {
    let pads = program::script(90);
    let mut m = arith::machine();
    for &p in &pads[..40] {
        m.step_frame(p, BUDGET_ARITH).unwrap();
    }
    m.latch(pads[40]);
    let dmult = dmult(T1, A2);
    while m.peek(m.cpu().pc as u32) != Some(dmult) {
        m.step().unwrap();
    }
    m.step().unwrap(); // the product sits in HI/LO, unread
    let snap = m.snapshot();
    let mut digests = Vec::new();
    for &p in &pads[40..] {
        m.step_frame(p, BUDGET_ARITH).unwrap();
        digests.push(m.digest());
    }
    m.restore(&snap).unwrap();
    for (i, &p) in pads[40..].iter().enumerate() {
        m.step_frame(p, BUDGET_ARITH).unwrap();
        assert_eq!(m.digest(), digests[i], "replay frame {}", 40 + i);
    }
    assert_eq!(arith::observed(&m), arith::expect(&pads));
    m.restore(&snap).unwrap();
    let mut changed = pads.clone();
    changed[41].y = 0; // a later frame divides by zero instead
    for &p in &changed[40..] {
        m.step_frame(p, BUDGET_ARITH).unwrap();
    }
    assert_ne!(m.digest(), *digests.last().unwrap());
    assert_eq!(arith::observed(&m), arith::expect(&changed));
}

/// Independent version 1 encoder: no HI/LO, pad at 296, RAM at 300.
fn encode_v1(m: &Machine) -> Vec<u8> {
    let v2 = encode(m);
    let mut v1 = Vec::with_capacity(CHECKPOINT_SIZE_V1);
    v1.extend_from_slice(b"OC64");
    v1.extend_from_slice(&1u32.to_be_bytes());
    v1.extend_from_slice(&v2[8..296]);
    v1.extend_from_slice(&v2[312..CHECKPOINT_SIZE - 8]);
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for &b in &v1 {
        hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    v1.extend_from_slice(&hash.to_be_bytes());
    v1
}

#[test]
fn version_one_checkpoints_still_restore_with_clear_hi_lo() {
    let mut source = program::machine();
    for &p in &program::script(10) {
        source.step_frame(p, program::BUDGET).unwrap();
    }
    source.step().unwrap();
    let v1 = encode_v1(&source);
    assert_eq!(v1.len(), 65844);
    let mut target = program::machine();
    let mut junk = with_operands(3, 4, &[mthi(T0), mtlo(T1)]);
    junk.step().unwrap();
    target.restore_checkpoint(&v1).unwrap();
    assert_eq!(target.digest(), source.digest());
    assert_eq!((target.cpu().hi, target.cpu().lo), (0, 0));
    unsafe {
        let m = ffi::oc_new_demo();
        assert_eq!(ffi::oc_restore_checkpoint(m, v1.as_ptr(), v1.len()), 0);
        assert_eq!(ffi::oc_digest(m), source.digest());
        assert_eq!(ffi::oc_snapshot_format(), 2);
        ffi::oc_free(m);
    }

    // The length picks the layout, and the stored version must agree with it.
    let before = target.snapshot();
    let mut wrong = v1.clone();
    wrong[7] = 2;
    assert_eq!(
        target.restore_checkpoint(&wrong),
        Err(RestoreError::Format(2))
    );
    let v2 = encode(&source);
    assert_eq!(
        target.restore_checkpoint(&v2[..CHECKPOINT_SIZE_V1]),
        Err(RestoreError::Format(2))
    );
    let mut wrong = v2.clone();
    wrong[7] = 1;
    assert_eq!(
        target.restore_checkpoint(&wrong),
        Err(RestoreError::Format(1))
    );
    let mut damaged = v1.clone();
    damaged[400] ^= 1;
    assert_eq!(
        target.restore_checkpoint(&damaged),
        Err(RestoreError::Checksum)
    );
    assert_eq!(target.snapshot(), before);
}

#[test]
fn checkpoint_carries_hi_and_lo_at_fixed_offsets() {
    let mut m = with_operands(
        0x0102_0304_0506_0708,
        0x1112_1314_1516_1718,
        &[mthi(T0), mtlo(T1)],
    );
    m.step().unwrap();
    m.step().unwrap();
    let bytes = encode(&m);
    assert_eq!(&bytes[296..304], &0x0102_0304_0506_0708u64.to_be_bytes());
    assert_eq!(&bytes[304..312], &0x1112_1314_1516_1718u64.to_be_bytes());
    let mut other = with_operands(
        0x0102_0304_0506_0708,
        0x1112_1314_1516_1718,
        &[mthi(T0), mtlo(T1)],
    );
    other.restore_checkpoint(&bytes).unwrap();
    assert_eq!(other.snapshot(), m.snapshot());
}

#[test]
fn ffi_runs_the_arithmetic_diagnostic() {
    let pads = program::script(30);
    let mut native = arith::machine();
    unsafe {
        let m = ffi::oc_new_arith();
        for &p in &pads {
            native.step_frame(p, arith::BUDGET).unwrap();
            assert!(ffi::oc_step_frame(m, p.word(), 1000) > 0);
        }
        assert_eq!(ffi::oc_digest(m), native.digest());
        assert_eq!(ffi::oc_peek64(m, arith::SEED), arith::expect(&pads).seed);
        ffi::oc_latch(m, 0x8000_0000);
        assert_eq!(ffi::oc_step(m), 0);
        native.latch(Pad {
            buttons: Pad::A,
            x: 0,
            y: 0,
        });
        native.step().unwrap();
        assert_eq!(ffi::oc_digest(m), native.digest());
        ffi::oc_free(m);
    }
}
