//! LWL, LWR, SWL and SWR against an independent byte-by-byte model.
use longcouch_64::asm::*;
use longcouch_64::{Fault, Machine};

const BASE: u32 = 0x8000_0000;
const DATA: u32 = 0x8000_1000;
const LWL: u32 = 34;
const LWR: u32 = 38;
const SWL: u32 = 42;
const SWR: u32 = 46;

fn op(o: u32, rt: u32, off: i16, base: u32) -> u32 {
    o << 26 | base << 21 | rt << 16 | off as u16 as u32
}

fn li(r: u32, v: u32) -> [u32; 2] {
    [lui(r, (v >> 16) as u16), ori(r, r, v as u16)]
}

/// Code that stores `words` at DATA, points T1 at DATA and loads T0 = `reg`
/// (a 32-bit value, sign-extended by LUI). Then `tail`.
fn program(words: &[u32], reg: u32, tail: &[u32]) -> Vec<u32> {
    let mut c = Vec::new();
    c.extend(li(T1, DATA));
    for (i, &w) in words.iter().enumerate() {
        c.extend(li(T2, w));
        c.push(sw(T2, 4 * i as i16, T1));
    }
    c.extend(li(T0, reg));
    c.extend_from_slice(tail);
    c
}

fn run(code: &[u32]) -> Machine {
    let mut m = Machine::new(code, BASE);
    for _ in 0..code.len() {
        m.step().unwrap();
    }
    m
}

fn mem_bytes(m: &Machine, n: usize) -> Vec<u8> {
    (0..n / 4)
        .flat_map(|i| m.peek(DATA + 4 * i as u32).unwrap().to_be_bytes())
        .collect()
}

const MEM: [u32; 2] = [0x8899_AABB, 0xCCDD_EEFF];
const REGS: [u32; 3] = [0x1122_3344, 0xF1E2_D3C4, 0x0000_0000];

/// Model of a 64-bit register after LWL/LWR: bytes of the low word are
/// replaced one at a time; the result is sign-extended from the low word
/// when byte 0 (bit 31) was loaded, otherwise the upper half stays.
fn model_load(o: u32, reg: u64, mem: &[u8; 4], k: usize) -> u64 {
    let mut b = (reg as u32).to_be_bytes();
    let mut loaded_top = false;
    if o == LWL {
        for i in k..4 {
            b[i - k] = mem[i];
            loaded_top |= i - k == 0;
        }
    } else {
        for i in 0..=k {
            b[3 - k + i] = mem[i];
            loaded_top |= 3 - k + i == 0;
        }
    }
    let low = u32::from_be_bytes(b);
    if loaded_top {
        low as i32 as i64 as u64
    } else {
        (reg & 0xFFFF_FFFF_0000_0000) | low as u64
    }
}

fn model_store(o: u32, reg: u64, mem: &mut [u8], k: usize) {
    let b = (reg as u32).to_be_bytes();
    if o == SWL {
        for i in 0..4 - k {
            mem[k + i] = b[i];
        }
    } else {
        for i in 0..=k {
            mem[i] = b[3 - k + i];
        }
    }
}

#[test]
fn loads_match_byte_model_at_every_offset() {
    for o in [LWL, LWR] {
        for reg in REGS {
            for k in 0..4 {
                let m = run(&program(&MEM, reg, &[op(o, T0, k as i16, T1)]));
                let before = reg as i32 as i64 as u64;
                let want = model_load(o, before, &MEM[0].to_be_bytes(), k);
                assert_eq!(m.cpu().gpr[T0 as usize], want, "op {o} reg {reg:x} k {k}");
                assert_eq!(
                    mem_bytes(&m, 8),
                    [MEM[0].to_be_bytes(), MEM[1].to_be_bytes()].concat()
                );
            }
        }
    }
}

#[test]
fn lwr_keeps_a_non_sign_extended_upper_half() {
    // T0 = 0x00000001_11223344 (upper half not a sign extension of the low).
    let mut tail = vec![dsll32(T0, T0, 0)];
    tail.extend(li(T3, 0x1122_3344));
    tail.push(or(T0, T0, T3));
    let reg = 0x0000_0001_1122_3344u64;
    for k in 0..3 {
        let mut t = tail.clone();
        t.push(op(LWR, T0, k as i16, T1));
        let m = run(&program(&MEM, 1, &t));
        assert_eq!(
            m.cpu().gpr[T0 as usize],
            model_load(LWR, reg, &MEM[0].to_be_bytes(), k)
        );
        assert_eq!(m.cpu().gpr[T0 as usize] >> 32, 1);
    }
    let mut t = tail.clone();
    t.push(op(LWR, T0, 3, T1));
    let m = run(&program(&MEM, 1, &t));
    assert_eq!(m.cpu().gpr[T0 as usize], 0xFFFF_FFFF_8899_AABB);
}

#[test]
fn stores_match_byte_model_and_preserve_other_bytes() {
    for o in [SWL, SWR] {
        for reg in REGS {
            for k in 0..4 {
                let m = run(&program(&MEM, reg, &[op(o, T0, k as i16, T1)]));
                let mut want = [MEM[0].to_be_bytes(), MEM[1].to_be_bytes()].concat();
                model_store(o, reg as i32 as i64 as u64, &mut want[..4], k);
                assert_eq!(mem_bytes(&m, 8), want, "op {o} reg {reg:x} k {k}");
                assert_eq!(m.cpu().gpr[T0 as usize], reg as i32 as i64 as u64);
            }
        }
    }
}

#[test]
fn pairs_move_a_word_across_an_aligned_boundary() {
    for a in 1..4i16 {
        // ulw: lwl a ; lwr a+3
        let m = run(&program(
            &MEM,
            0,
            &[op(LWL, T0, a, T1), op(LWR, T0, a + 3, T1)],
        ));
        let bytes = [MEM[0].to_be_bytes(), MEM[1].to_be_bytes()].concat();
        let a = a as usize;
        let want = u32::from_be_bytes(bytes[a..a + 4].try_into().unwrap());
        assert_eq!(m.cpu().gpr[T0 as usize], want as i32 as i64 as u64);

        // usw: swl a ; swr a+3
        let v = 0x0102_0304u32;
        let m = run(&program(
            &MEM,
            v,
            &[op(SWL, T0, a as i16, T1), op(SWR, T0, a as i16 + 3, T1)],
        ));
        let mut want = bytes.clone();
        want[a..a + 4].copy_from_slice(&v.to_be_bytes());
        assert_eq!(mem_bytes(&m, 8), want);
    }
}

#[test]
fn aligned_halves_are_plain_words() {
    let m = run(&program(
        &MEM,
        0x1122_3344,
        &[op(LWL, T0, 0, T1), op(LWR, T3, 3, T1)],
    ));
    assert_eq!(m.cpu().gpr[T0 as usize], 0xFFFF_FFFF_8899_AABB);
    assert_eq!(m.cpu().gpr[T3 as usize], 0xFFFF_FFFF_8899_AABB);
}

#[test]
fn faults_are_precise_and_devices_stay_closed() {
    // (base address, offset): KUSEG, past the end of RAM, the pad latch, frame-done.
    let cases: [(u32, i16); 4] = [
        (0x0000_1000, 1),
        (0x8001_0000, 2),
        (0xBFF0_0000, 1),
        (0xBFF0_0004, 3),
    ];
    for (base, off) in cases {
        for o in [LWL, LWR, SWL, SWR] {
            let mut code = program(&MEM, 0x1122_3344, &li(T1, base));
            let fault_pc = BASE as u64 + 4 * code.len() as u64;
            code.push(op(o, T0, off, T1));
            let mut m = Machine::new(&code, BASE);
            for _ in 0..code.len() - 1 {
                m.step().unwrap();
            }
            let (cpu, mem) = (m.cpu().clone(), mem_bytes_at(&m));
            let addr = (base as i32 as i64 as u64).wrapping_add(off as u64);
            let pc = fault_pc as u32 as i32 as i64 as u64;
            assert_eq!(
                m.step(),
                Err(Fault::Unmapped { pc, addr }),
                "op {o} base {base:x}"
            );
            assert_eq!(m.cpu(), &cpu, "nothing retired");
            assert_eq!(mem_bytes_at(&m), mem);
            assert_eq!(m.fault(), Some(Fault::Unmapped { pc, addr }));
            assert_eq!(m.step(), Err(Fault::Halted));
        }
    }
}

fn mem_bytes_at(m: &Machine) -> Vec<u8> {
    mem_bytes(m, 8)
}

#[test]
fn snapshot_replay_is_deterministic() {
    let tail = [
        op(SWL, T0, 1, T1),
        op(SWR, T0, 4, T1),
        op(LWL, T3, 2, T1),
        op(LWR, T3, 5, T1),
        op(SWR, T3, 6, T1),
    ];
    let code = program(&MEM, 0xDEAD_BEEF, &tail);
    let mut m = Machine::new(&code, BASE);
    let head = code.len() - tail.len();
    for _ in 0..head {
        m.step().unwrap();
    }
    let snap = m.snapshot();
    for _ in 0..tail.len() {
        m.step().unwrap();
    }
    let (digest, cpu, mem) = (m.digest(), m.cpu().clone(), mem_bytes(&m, 8));
    m.restore(&snap).unwrap();
    for _ in 0..tail.len() {
        m.step().unwrap();
    }
    assert_eq!(
        (m.digest(), m.cpu(), mem_bytes(&m, 8)),
        (digest, &cpu, mem.clone())
    );

    // Byte model of the same sequence.
    let mut want = [MEM[0].to_be_bytes(), MEM[1].to_be_bytes()].concat();
    let reg = 0xDEAD_BEEFu32 as i32 as i64 as u64;
    model_store(SWL, reg, &mut want[0..4], 1);
    model_store(SWR, reg, &mut want[4..8], 0);
    let mut t3 = 0;
    t3 = model_load(LWL, t3, &want[0..4].try_into().unwrap(), 2);
    t3 = model_load(LWR, t3, &want[4..8].try_into().unwrap(), 1);
    model_store(SWR, t3, &mut want[4..8], 2);
    assert_eq!(mem, want);
    assert_eq!(cpu.gpr[T3 as usize], t3);
}
