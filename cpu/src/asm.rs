//! Minimal encoders for the implemented subset (MIPS III field layout).
#![allow(missing_docs)]

pub const ZERO: u32 = 0;
pub const V0: u32 = 2;
pub const V1: u32 = 3;
pub const A0: u32 = 4;
pub const A1: u32 = 5;
pub const A2: u32 = 6;
pub const A3: u32 = 7;
pub const T0: u32 = 8;
pub const T1: u32 = 9;
pub const T2: u32 = 10;
pub const T3: u32 = 11;
pub const T4: u32 = 12;
pub const T5: u32 = 13;
pub const T6: u32 = 14;
pub const T7: u32 = 15;
pub const S0: u32 = 16;
pub const S1: u32 = 17;
pub const S2: u32 = 18;
pub const S3: u32 = 19;
pub const S4: u32 = 20;
pub const S5: u32 = 21;
pub const S6: u32 = 22;
pub const S7: u32 = 23;
pub const T8: u32 = 24;
pub const T9: u32 = 25;
pub const RA: u32 = 31;

fn r(rs: u32, rt: u32, rd: u32, sa: u32, funct: u32) -> u32 {
    rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct
}
fn i(op: u32, rs: u32, rt: u32, imm: u16) -> u32 {
    op << 26 | rs << 21 | rt << 16 | imm as u32
}

pub const NOP: u32 = 0;
pub fn sll(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 0)
}
pub fn srl(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 2)
}
pub fn sra(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 3)
}
pub fn jr(rs: u32) -> u32 {
    r(rs, 0, 0, 0, 8)
}
pub fn addu(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 33)
}
pub fn subu(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 35)
}
pub fn or(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 37)
}
pub fn xor(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 38)
}
pub fn slt(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 42)
}
/// `target` is the absolute byte address; only its low 28 bits are encoded.
pub fn j(target: u32) -> u32 {
    2 << 26 | (target >> 2 & 0x03FF_FFFF)
}
pub fn jal(target: u32) -> u32 {
    3 << 26 | (target >> 2 & 0x03FF_FFFF)
}
/// `off` counts instructions from the delay slot.
pub fn beq(rs: u32, rt: u32, off: i16) -> u32 {
    i(4, rs, rt, off as u16)
}
pub fn bne(rs: u32, rt: u32, off: i16) -> u32 {
    i(5, rs, rt, off as u16)
}
pub fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    i(9, rs, rt, imm as u16)
}
pub fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
    i(12, rs, rt, imm)
}
pub fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
    i(13, rs, rt, imm)
}
pub fn lui(rt: u32, imm: u16) -> u32 {
    i(15, 0, rt, imm)
}
pub fn lw(rt: u32, off: i16, base: u32) -> u32 {
    i(35, base, rt, off as u16)
}
pub fn lbu(rt: u32, off: i16, base: u32) -> u32 {
    i(36, base, rt, off as u16)
}
pub fn sb(rt: u32, off: i16, base: u32) -> u32 {
    i(40, base, rt, off as u16)
}
pub fn sw(rt: u32, off: i16, base: u32) -> u32 {
    i(43, base, rt, off as u16)
}

// SPECIAL register shifts, HI/LO moves, multiply/divide and 64-bit arithmetic.
pub fn sllv(rd: u32, rt: u32, rs: u32) -> u32 {
    r(rs, rt, rd, 0, 4)
}
pub fn srlv(rd: u32, rt: u32, rs: u32) -> u32 {
    r(rs, rt, rd, 0, 6)
}
pub fn srav(rd: u32, rt: u32, rs: u32) -> u32 {
    r(rs, rt, rd, 0, 7)
}
pub fn mfhi(rd: u32) -> u32 {
    r(0, 0, rd, 0, 16)
}
pub fn mthi(rs: u32) -> u32 {
    r(rs, 0, 0, 0, 17)
}
pub fn mflo(rd: u32) -> u32 {
    r(0, 0, rd, 0, 18)
}
pub fn mtlo(rs: u32) -> u32 {
    r(rs, 0, 0, 0, 19)
}
pub fn dsllv(rd: u32, rt: u32, rs: u32) -> u32 {
    r(rs, rt, rd, 0, 20)
}
pub fn dsrlv(rd: u32, rt: u32, rs: u32) -> u32 {
    r(rs, rt, rd, 0, 22)
}
pub fn dsrav(rd: u32, rt: u32, rs: u32) -> u32 {
    r(rs, rt, rd, 0, 23)
}
/// MULT..DDIVU by SPECIAL funct (24..=31).
pub fn muldiv(funct: u32, rs: u32, rt: u32) -> u32 {
    assert!((24..=31).contains(&funct));
    r(rs, rt, 0, 0, funct)
}
pub fn mult(rs: u32, rt: u32) -> u32 {
    muldiv(24, rs, rt)
}
pub fn multu(rs: u32, rt: u32) -> u32 {
    muldiv(25, rs, rt)
}
pub fn div(rs: u32, rt: u32) -> u32 {
    muldiv(26, rs, rt)
}
pub fn divu(rs: u32, rt: u32) -> u32 {
    muldiv(27, rs, rt)
}
pub fn dmult(rs: u32, rt: u32) -> u32 {
    muldiv(28, rs, rt)
}
pub fn dmultu(rs: u32, rt: u32) -> u32 {
    muldiv(29, rs, rt)
}
pub fn ddiv(rs: u32, rt: u32) -> u32 {
    muldiv(30, rs, rt)
}
pub fn ddivu(rs: u32, rt: u32) -> u32 {
    muldiv(31, rs, rt)
}
pub fn add(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 32)
}
pub fn sub(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 34)
}
pub fn and(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 36)
}
pub fn nor(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 39)
}
pub fn sltu(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 43)
}
pub fn dadd(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 44)
}
pub fn daddu(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 45)
}
pub fn dsub(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 46)
}
pub fn dsubu(rd: u32, rs: u32, rt: u32) -> u32 {
    r(rs, rt, rd, 0, 47)
}
pub fn dsll(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 56)
}
pub fn dsrl(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 58)
}
pub fn dsra(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 59)
}
pub fn dsll32(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 60)
}
pub fn dsrl32(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 62)
}
pub fn dsra32(rd: u32, rt: u32, sa: u32) -> u32 {
    r(0, rt, rd, sa, 63)
}
pub fn jalr(rd: u32, rs: u32) -> u32 {
    r(rs, 0, rd, 0, 9)
}

// Immediate arithmetic and the remaining loads/stores.
pub fn addi(rt: u32, rs: u32, imm: i16) -> u32 {
    i(8, rs, rt, imm as u16)
}
pub fn daddi(rt: u32, rs: u32, imm: i16) -> u32 {
    i(24, rs, rt, imm as u16)
}
pub fn daddiu(rt: u32, rs: u32, imm: i16) -> u32 {
    i(25, rs, rt, imm as u16)
}
pub fn lb(rt: u32, off: i16, base: u32) -> u32 {
    i(32, base, rt, off as u16)
}
pub fn lh(rt: u32, off: i16, base: u32) -> u32 {
    i(33, base, rt, off as u16)
}
pub fn lhu(rt: u32, off: i16, base: u32) -> u32 {
    i(37, base, rt, off as u16)
}
pub fn lwu(rt: u32, off: i16, base: u32) -> u32 {
    i(39, base, rt, off as u16)
}
pub fn ld(rt: u32, off: i16, base: u32) -> u32 {
    i(55, base, rt, off as u16)
}
pub fn sh(rt: u32, off: i16, base: u32) -> u32 {
    i(41, base, rt, off as u16)
}
pub fn sd(rt: u32, off: i16, base: u32) -> u32 {
    i(63, base, rt, off as u16)
}

// System control (COP0), exceptions and the handler's scratch registers.
pub const K0: u32 = 26;
pub const K1: u32 = 27;
pub fn mfc0(rt: u32, rd: u32) -> u32 {
    16 << 26 | rt << 16 | rd << 11
}
pub fn mtc0(rt: u32, rd: u32) -> u32 {
    16 << 26 | 4 << 21 | rt << 16 | rd << 11
}
pub const ERET: u32 = 0x4200_0018;
pub fn syscall(code: u32) -> u32 {
    (code & 0xF_FFFF) << 6 | 12
}
pub fn brk(code: u32) -> u32 {
    (code & 0xF_FFFF) << 6 | 13
}

// The remaining integer branches. `off` counts instructions from the delay slot.
pub fn blez(rs: u32, off: i16) -> u32 {
    i(6, rs, 0, off as u16)
}
pub fn bgtz(rs: u32, off: i16) -> u32 {
    i(7, rs, 0, off as u16)
}
pub fn beql(rs: u32, rt: u32, off: i16) -> u32 {
    i(20, rs, rt, off as u16)
}
pub fn bnel(rs: u32, rt: u32, off: i16) -> u32 {
    i(21, rs, rt, off as u16)
}
pub fn blezl(rs: u32, off: i16) -> u32 {
    i(22, rs, 0, off as u16)
}
pub fn bgtzl(rs: u32, off: i16) -> u32 {
    i(23, rs, 0, off as u16)
}
/// REGIMM branch by its rt selector (0..=3, 16..=19).
pub fn regimm(sel: u32, rs: u32, off: i16) -> u32 {
    i(1, rs, sel, off as u16)
}
pub fn bltz(rs: u32, off: i16) -> u32 {
    regimm(0, rs, off)
}
pub fn bgez(rs: u32, off: i16) -> u32 {
    regimm(1, rs, off)
}
pub fn bltzl(rs: u32, off: i16) -> u32 {
    regimm(2, rs, off)
}
pub fn bgezl(rs: u32, off: i16) -> u32 {
    regimm(3, rs, off)
}
pub fn bltzal(rs: u32, off: i16) -> u32 {
    regimm(16, rs, off)
}
pub fn bgezal(rs: u32, off: i16) -> u32 {
    regimm(17, rs, off)
}
pub fn bltzall(rs: u32, off: i16) -> u32 {
    regimm(18, rs, off)
}
pub fn bgezall(rs: u32, off: i16) -> u32 {
    regimm(19, rs, off)
}

pub fn lwc1(ft: u32, off: i16, base: u32) -> u32 {
    i(49, base, ft, off as u16)
}
pub fn swc1(ft: u32, off: i16, base: u32) -> u32 {
    i(57, base, ft, off as u16)
}
pub fn mul_s(fd: u32, fs: u32, ft: u32) -> u32 {
    (17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 2
}
