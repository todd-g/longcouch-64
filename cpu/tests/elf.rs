use longcouch_64::{
    asm::*,
    cop0::{BD, EXC_CODE, EXC_TRAP, STATUS},
    elf::{load, LoadError},
    vi::Unsupported,
    Machine,
};
const ENTRY: u32 = 0x8000_0400;
fn set(bytes: &mut [u8], off: usize, w: u32) {
    bytes[off..off + 4].copy_from_slice(&w.to_be_bytes());
}
fn valid() -> Vec<u8> {
    let mut bytes = vec![0; 139];
    bytes[..7].copy_from_slice(b"\x7fELF\x01\x02\x01");
    for (i, w) in [
        (16, 0x00020008),
        (20, 1),
        (24, ENTRY),
        (28, 52),
        (40, 0x00340020),
        (44, 2 << 16),
        (52, 1),
        (56, 128),
        (60, ENTRY),
        (68, 8),
        (72, 8),
        (76, 5),
        (84, 1),
        (88, 136),
        (92, 0x8000_fffc),
        (100, 3),
        (104, 4),
        (108, 6),
        (128, 0x3c088001),
        (132, 0x8d09fffc),
    ] {
        set(&mut bytes, i, w);
    }
    bytes[136..].copy_from_slice(&[0xab, 0xcd, 0xef]);
    bytes
}
#[test]
fn linked_data_zero_tail_and_program_identity() {
    let mut bytes = valid();
    let mut m = load(&bytes).unwrap();
    m.step().unwrap();
    m.step().unwrap();
    assert_eq!(m.cpu().gpr[9], 0xffff_ffff_abcd_ef00);
    let saved = m.snapshot();
    bytes[136] = 0;
    assert!(load(&bytes).unwrap().restore(&saved).is_err());
}
#[test]
fn truncated_overlapping_dynamic_and_non_executable_programs_are_refused() {
    let bytes = valid();
    for len in 0..bytes.len() {
        assert!(load(&bytes[..len]).is_err());
    }
    use LoadError::*;
    for (off, w, err) in [
        (4, 0x01010100, Header),
        (16, 0x0002003e, Header),
        (20, 2, Header),
        (28, u32::MAX, Segments),
        (44, 33 << 16, Segments),
        (52, 2, Segments),
        (84, 3, Segments),
        (56, u32::MAX, Range),
        (68, 9, Range),
        (92, ENTRY + 7, Overlap),
        (92, 0x8000_fffd, Range),
        (92, 0xa000_1000, Range),
        (104, u32::MAX, Range),
        (24, ENTRY + 1, Entry),
        (24, ENTRY + 8, Entry),
        (68, 3, Entry),
        (76, 4, Entry),
    ] {
        let mut bad = bytes.clone();
        set(&mut bad, off, w);
        assert_eq!(load(&bad).err(), Some(err), "at {off}");
    }
}
#[test]
fn compiler_division_guard_traps_only_on_equal_full_registers() {
    // Literal TEQ r3,zero,7 from a compiled integer division.
    let code = [
        mtc0(ZERO, STATUS),
        ori(3, ZERO, 1),
        dsll32(3, 3, 0),
        0x006001f4,
        beq(ZERO, ZERO, 2),
        0x000001f4,
    ];
    let mut m = Machine::new_system(&code, ENTRY, ENTRY);
    for _ in 0..5 {
        m.step().unwrap();
    }
    assert_eq!(m.cpu().gpr[3], 1u64 << 32);
    let snap = m.snapshot();
    m.step().unwrap();
    let state = m.cop0().unwrap();
    assert_eq!(state.cause & (BD | EXC_CODE), BD | (EXC_TRAP << 2));
    assert_eq!(state.epc, 0xffff_ffff_8000_0410);
    assert_eq!(m.cpu().pc, 0xffff_ffff_8000_0180);
    let digest = m.digest();
    m.restore(&snap).unwrap();
    m.step().unwrap();
    assert_eq!(digest, m.digest());
}
#[test]
fn device_merge_fault_identifies_the_operation() {
    for op in [34, 38, 42, 46] {
        let code = [lui(T0, 0xa440), op << 26 | T0 << 21 | T1 << 16 | 1];
        let mut m = Machine::new_video(&code, ENTRY, ENTRY);
        m.step().unwrap();
        assert!(m.step().is_err());
        let addr = 0x0440_0001;
        assert_eq!(
            m.unsupported(),
            Some(if op >= 42 {
                Unsupported::Write { addr }
            } else {
                Unsupported::Read { addr }
            })
        );
    }
}
