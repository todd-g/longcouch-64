//! Coprocessor Unusable (ExcCode 11, Cause.CE = 1) for COP1 with Status.CU1 = 0.
//! libultra's lazy FPU context depends on it: the first FPU instruction of a
//! thread traps, the handler marks the thread as an FPU user and sets CU1 in its
//! saved Status, and the instruction runs again. (VR4300 User's Manual, ch. 6
//! "Coprocessor Unusable exception"; ares n64/cpu, ISC.)
use longcouch_64::{asm::*, cartridge, cop0, Machine};

const START: usize = 0x1000;
const HANDLER: u32 = 0x8000_1200;
const CU1: u32 = cop0::CU1;
const K1: u32 = 27;
const AT: u32 = 1;
const ERET: u32 = 0x4200_0018;
const SYSCALL: u32 = 0x0000_000C;

fn mtc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (4 << 21) | (rt << 16) | (fs << 11)
}
fn lwc1(ft: u32, off: i16, base: u32) -> u32 {
    (49 << 26) | (base << 21) | (ft << 16) | (off as u16 as u32)
}
fn swc1(ft: u32, off: i16, base: u32) -> u32 {
    (57 << 26) | (base << 21) | (ft << 16) | (off as u16 as u32)
}

/// Program at 0x80001000: install `j HANDLER; nop` at the general vector, then `body`.
/// `handler` is placed at HANDLER.
fn cart(body: &[u32], handler: &[u32]) -> Vec<u8> {
    let jump = j(HANDLER);
    let mut code = vec![
        lui(T9, 0x8000),
        lui(T8, (jump >> 16) as u16),
        ori(T8, T8, jump as u16),
        sw(T8, 0x180, T9),
        sw(ZERO, 0x184, T9),
    ];
    code.extend_from_slice(body);
    let mut bytes = vec![0u8; START + (1 << 20)];
    bytes[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    bytes[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
    let put = |bytes: &mut Vec<u8>, at: usize, words: &[u32]| {
        for (i, w) in words.iter().enumerate() {
            bytes[at + i * 4..at + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
    };
    put(&mut bytes, START, &code);
    put(&mut bytes, START + (HANDLER as usize & 0xFFF), handler);
    bytes
}

fn step_until(m: &mut Machine, pc: u32, max: usize) {
    for _ in 0..max {
        if m.cpu().pc as u32 == pc {
            return;
        }
        m.step().unwrap();
    }
    panic!("never reached {pc:08x}; at {:08x}", m.cpu().pc as u32);
}

fn code(m: &Machine) -> u32 {
    (m.cop0().unwrap().cause & cop0::EXC_CODE) >> 2
}
fn ce(m: &Machine) -> u32 {
    (m.cop0().unwrap().cause >> 28) & 3
}

#[test]
fn cop1_with_cu1_clear_traps_then_runs_once_the_os_enables_cu1() {
    // Handler (the libultra pattern): set CU1 in Status, ERET to the same instruction.
    let handler = [
        mfc0(K1, cop0::STATUS),
        lui(AT, (CU1 >> 16) as u16),
        or(K1, K1, AT),
        mtc0(K1, cop0::STATUS),
        NOP,
        ERET,
    ];
    let body = [
        mtc0(ZERO, cop0::STATUS), // 0x80001014: BEV=0 ERL=0 CU1=0
        lui(T0, 0x3F80),          // 0x80001018: 1.0f
        mtc1(T0, 2),              // 0x8000101C: CpU, then retried
        swc1(2, 0x2000, T9),      // 0x80001020
        NOP,                      // 0x80001024
    ];
    let bytes = cart(&body, &handler);
    let mut m = cartridge::load(&bytes, 4).unwrap();
    step_until(&mut m, cop0::VECTOR as u32, 64);
    assert_eq!(code(&m), cop0::EXC_CPU);
    assert_eq!(ce(&m), 1);
    assert_eq!(m.cop0().unwrap().epc, 0xFFFF_FFFF_8000_101C);
    assert_eq!(m.cop0().unwrap().cause & cop0::BD, 0);

    // A V14 checkpoint holding CE = 1 restores and replays exactly.
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();
    let mut other = cartridge::load(&bytes, 4).unwrap();
    other.restore_checkpoint(&cp).unwrap();
    step_until(&mut m, 0x8000_1024, 64);
    step_until(&mut other, 0x8000_1024, 64);
    assert_eq!(m.digest(), other.digest());
    assert_eq!(m.peek(0x8000_2000), Some(0x3F80_0000));
    assert_ne!(m.cop0().unwrap().status & CU1, 0);
}

#[test]
fn cop1_unusable_beats_a_tlb_miss_and_the_next_exception_writes_ce_zero() {
    // Handler: skip the trapping instruction.
    let handler = [
        mfc0(K1, cop0::EPC),
        addiu(K1, K1, 4),
        mtc0(K1, cop0::EPC),
        NOP,
        ERET,
    ];
    let body = [
        mtc0(ZERO, cop0::STATUS), // 0x80001014
        lui(T0, 0x1000),          // 0x80001018: KUSEG 0x10000000, no TLB entry
        lwc1(4, 0, T0),           // 0x8000101C: CpU, not a TLB refill
        SYSCALL,                  // 0x80001020
        NOP,
    ];
    let bytes = cart(&body, &handler);
    let mut m = cartridge::load(&bytes, 4).unwrap();
    step_until(&mut m, cop0::VECTOR as u32, 64);
    assert_eq!(code(&m), cop0::EXC_CPU);
    assert_eq!(ce(&m), 1);
    assert_eq!(m.cop0().unwrap().epc, 0xFFFF_FFFF_8000_101C);
    m.step().unwrap();
    step_until(&mut m, cop0::VECTOR as u32, 64);
    assert_eq!(code(&m), cop0::EXC_SYSCALL);
    assert_eq!(ce(&m), 0);
    assert_eq!(m.cop0().unwrap().epc, 0xFFFF_FFFF_8000_1020);
}
