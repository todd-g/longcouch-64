//! VR4300 COP1: the floating-point unit, in integer-only Rust.
//!
//! Every result comes from integer arithmetic (`u128` significands and one
//! rounding routine), never from the host FPU, so all four FCSR rounding
//! modes work the same on every host and in Wasm, where there is no
//! `fesetround`.
//!
//! # What this module owns
//!
//! The 32 FPRs, FCR31 (FCSR) and the computational and compare instructions
//! (`exec_op`). The CPU keeps loads, stores, moves and branches and calls the
//! helpers here: `read_f32`/`write_f32`/`read_f64`/`write_f64` for
//! `LWC1`/`SWC1`/`LDC1`/`SDC1`, `mfc1`/`mtc1`/`dmfc1`/`dmtc1`, `cfc1`/`ctc1`,
//! and `condition` for `BC1F`/`BC1T`/`BC1FL`/`BC1TL`. The `FR` argument is
//! COP0 Status bit 26 (IPL3 boots with it set).
//!
//! # VR4300 rules modelled (after ares, which runs the commercial library)
//!
//! - **Cause, Flags, Enables.** Every decoded `exec_op` clears FCSR Cause
//!   first. The bits an instruction raises go to Cause. If any of them is
//!   enabled, or is E (Unimplemented Operation, which cannot be masked), the
//!   instruction traps: the destination and condition bit are left alone,
//!   Flags are not touched, and `exec_op` returns `FpuFault::Exception`. The
//!   CPU then takes COP0 exception code 15 (FPE). Otherwise the raised bits
//!   (other than E) are or-ed into Flags and the result is written.
//! - **Denormals are not implemented in hardware.** A subnormal operand of an
//!   arithmetic instruction raises E. A result that is tiny (rounds to a
//!   subnormal or to zero from a nonzero exact value) raises E unless FS is
//!   set and neither Underflow nor Inexact is enabled; then it raises U and
//!   I and is flushed: to +-0 in RN and RZ, to the smallest normal of the
//!   result's sign when RP (positive) or RM (negative) points away from zero,
//!   else to +-0. (ares tests the host result for "subnormal"; here an exact
//!   nonzero value that rounds all the way to zero counts as tiny too.)
//! - **NaNs.** MIPS legacy encoding: the top fraction bit set means
//!   *signaling*. A signaling NaN operand raises E. A quiet NaN operand
//!   raises V (Invalid). A new NaN (from a quiet NaN operand, `inf - inf`,
//!   `0 * inf`, `0 / 0`, `inf / inf`, `sqrt(-x)`) is the VR4300 default
//!   quiet NaN `0x7FBF_FFFF` / `0x7FF7_FFFF_FFFF_FFFF`.
//! - **ABS, NEG** are arithmetic on the VR4300: they check their operand like
//!   ADD does (so `abs(qNaN)` raises V and gives the default NaN), and
//!   otherwise clear or flip the sign bit. **MOV** copies raw bits and never
//!   raises anything.
//! - **Float to integer** (`ROUND`/`TRUNC`/`CEIL`/`FLOOR`/`CVT.W`/`CVT.L`).
//!   NaN, infinity, a subnormal operand, or a rounded result outside the
//!   target range raise E. For `.W` the range is `i32`; for `.L` the VR4300
//!   only converts magnitudes below 2^53. So the generic MIPS "invalid gives
//!   `0x7FFF_FFFF` / `i64::MAX`" result is never written on this CPU: E
//!   cannot be masked, the instruction always traps and the OS emulates it.
//!   An inexact conversion raises I.
//! - **Integer to float.** `CVT.S.L`/`CVT.D.L` raise E for a source outside
//!   [-2^55, 2^55). `CVT.D.W` is exact; the others round by FCSR RM.
//! - **Compares** never write an FPR. A NaN operand makes the comparison
//!   unordered; it raises V when the predicate is signaling (`cond & 8`) or
//!   an operand is a signaling NaN. Subnormal operands compare normally.
//!   `-0 == +0`.
//! - **FR=0.** Single-precision register `n` is the low half of FPR `n & !1`
//!   when `n` is even and the high half when it is odd. Double-precision
//!   register `n` is FPR `n & !1`. With FR=1 a single write keeps the upper
//!   32 bits of the FPR (as ares and mupen64plus do).
//!
//! Anything `exec_op` does not decode returns `FpuFault::Unimplemented`
//! before any state changes, so the caller decides (the hardware raises E).

/// FCR0 as the VR4300 reports it: implementation 0x0B, revision 0.
pub const FCR0_VR4300: u32 = 0x0000_0B00;
/// FCSR condition bit, set by `C.cond.fmt` and tested by `BC1F`/`BC1T`.
pub const FCSR_C: u32 = 1 << 23;
/// FCSR "flush subnormal results" bit.
pub const FCSR_FS: u32 = 1 << 24;
/// FCSR rounding mode field: 0 nearest-even, 1 toward zero, 2 up, 3 down.
pub const FCSR_RM: u32 = 0b11;
/// FCSR bits that exist on the VR4300; the rest always read as zero.
pub const FCSR_WRITABLE: u32 = 0x0183_FFFF;
/// Bytes in `to_bytes`: 32 FPRs then FCSR, big-endian.
pub const STATE_BYTES: usize = 32 * 8 + 4;

/// Exception bits, in the order FCSR stores them. Flags hold the low five at
/// bit 2, Enables at bit 7, Cause holds all six at bit 12.
pub const EXC_INEXACT: u32 = 1 << 0;
pub const EXC_UNDERFLOW: u32 = 1 << 1;
pub const EXC_OVERFLOW: u32 = 1 << 2;
pub const EXC_DIV_ZERO: u32 = 1 << 3;
pub const EXC_INVALID: u32 = 1 << 4;
/// Unimplemented Operation: Cause only, cannot be masked.
pub const EXC_UNIMPLEMENTED: u32 = 1 << 5;

const FLAGS_SHIFT: u32 = 2;
const ENABLES_SHIFT: u32 = 7;
const CAUSE_SHIFT: u32 = 12;
const CAUSE_MASK: u32 = 0x3F << CAUSE_SHIFT;

/// Why `exec_op` did not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpuFault {
    /// Not a COP1 computational or compare instruction this module decodes.
    /// Nothing changed, not even FCSR Cause.
    Unimplemented { word: u32 },
    /// A floating-point exception trapped. `cause` (the `EXC_*` bits) is also
    /// in FCSR Cause; no FPR, condition bit or flag was written. The CPU
    /// raises COP0 exception code 15.
    Exception { cause: u32 },
}

/// The VR4300 floating-point unit's architectural state.
#[repr(C)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fpu {
    pub fpr: [u64; 32],
    pub fcsr: u32,
}

impl Fpu {
    pub const OFF_FPR: u32 = core::mem::offset_of!(Self, fpr) as u32;
    pub const OFF_FCSR: u32 = core::mem::offset_of!(Self, fcsr) as u32;

    pub fn new() -> Self {
        Self::default()
    }

    // ---- Register access (FR=0 pairs, FR=1 flat) ----

    #[inline(always)]
    pub fn read_f32(&self, reg: usize, fr: bool) -> u32 {
        let r = reg & 31;
        #[cfg(target_endian = "little")]
        {
            let idx = (r << 1) - (usize::from(!fr) & r & 1);
            unsafe { *(self.fpr.as_ptr() as *const u32).add(idx) }
        }
        #[cfg(not(target_endian = "little"))]
        if fr || r & 1 == 0 {
            self.fpr[r] as u32
        } else {
            (self.fpr[r & !1] >> 32) as u32
        }
    }

    #[inline(always)]
    pub fn write_f32(&mut self, reg: usize, val: u32, fr: bool) {
        let r = reg & 31;
        #[cfg(target_endian = "little")]
        {
            let idx = (r << 1) - (usize::from(!fr) & r & 1);
            unsafe {
                *(self.fpr.as_mut_ptr() as *mut u32).add(idx) = val;
            }
        }
        #[cfg(not(target_endian = "little"))]
        if fr || r & 1 == 0 {
            self.fpr[r] = (self.fpr[r] & !0xFFFF_FFFF) | u64::from(val);
        } else {
            let pair = &mut self.fpr[r & !1];
            *pair = (*pair & 0xFFFF_FFFF) | u64::from(val) << 32;
        }
    }

    #[inline(always)]
    pub fn read_f64(&self, reg: usize, fr: bool) -> u64 {
        self.fpr[if fr { reg & 31 } else { reg & 30 }]
    }

    #[inline(always)]
    pub fn write_f64(&mut self, reg: usize, val: u64, fr: bool) {
        self.fpr[if fr { reg & 31 } else { reg & 30 }] = val;
    }

    // ---- Moves and control registers ----

    /// FCSR condition bit, for `BC1F`/`BC1T`/`BC1FL`/`BC1TL`.
    pub fn condition(&self) -> bool {
        self.fcsr & FCSR_C != 0
    }

    pub fn cfc1(&self, fs: usize) -> u32 {
        match fs {
            0 => FCR0_VR4300,
            31 => self.fcsr,
            _ => 0,
        }
    }

    /// Writes FCR31 (other control registers ignore writes). If the written
    /// Cause has an enabled bit or E, the hardware traps right after the
    /// write: check `exception_pending` and raise COP0 code 15.
    pub fn ctc1(&mut self, fs: usize, val: u32) {
        if fs == 31 {
            self.fcsr = val & FCSR_WRITABLE;
        }
    }

    /// FCSR Cause has a bit that is enabled, or E.
    pub fn exception_pending(&self) -> bool {
        let cause = (self.fcsr >> CAUSE_SHIFT) & 0x3F;
        let enables = (self.fcsr >> ENABLES_SHIFT) & 0x1F;
        cause & (enables | EXC_UNIMPLEMENTED) != 0
    }

    /// Zero-`sret` boolean commit for `exec_op_burst` (`true` = ok, `false` = trapped, `fcsr` unchanged).
    #[inline(always)]
    fn commit_fast_s_burst_fcsr<const FR: bool>(
        &mut self,
        fd: usize,
        fcsr: u32,
        packed: u64,
    ) -> bool {
        let bits = packed as u32;
        let inx_bit = ((packed >> 32) as u32) & 1;
        if (fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 && inx_bit != 0 {
            return false;
        }
        let inx_flags = inx_bit * ((EXC_INEXACT << CAUSE_SHIFT) | (EXC_INEXACT << FLAGS_SHIFT));
        self.fcsr = (fcsr & !CAUSE_MASK) | inx_flags;
        self.write_f32(fd, bits, FR);
        true
    }

    #[inline(always)]
    fn commit_fast_s_burst(&mut self, fd: usize, fr: bool, packed: u64) -> bool {
        let bits = packed as u32;
        let inx_bit = ((packed >> 32) as u32) & 1;
        let fcsr = self.fcsr;
        if (fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 && inx_bit != 0 {
            return false;
        }
        let inx_flags = inx_bit * ((EXC_INEXACT << CAUSE_SHIFT) | (EXC_INEXACT << FLAGS_SHIFT));
        self.fcsr = (fcsr & !CAUSE_MASK) | inx_flags;
        self.write_f32(fd, bits, fr);
        true
    }

    #[inline(always)]
    fn commit_fast_d_burst(&mut self, fd: usize, fr: bool, bits: u64, inexact: bool) -> bool {
        let inx_bit = u32::from(inexact);
        let fcsr = self.fcsr;
        if (fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 && inx_bit != 0 {
            return false;
        }
        let inx_flags = inx_bit * ((EXC_INEXACT << CAUSE_SHIFT) | (EXC_INEXACT << FLAGS_SHIFT));
        self.fcsr = (fcsr & !CAUSE_MASK) | inx_flags;
        self.write_f64(fd, bits, fr);
        true
    }

    /// Fast-path commit for `SINGLE` fast-path results (skips `finish()` on 99.9% non-tiny/non-overflow).
    #[inline(always)]
    fn commit_val_s(&mut self, fd: usize, fr: bool, val: Val) -> Result<(), FpuFault> {
        let p = match val {
            Val::Exact(b) => {
                self.fcsr &= !CAUSE_MASK;
                self.write_f32(fd, b as u32, fr);
                return Ok(());
            }
            Val::Rounded(p) => p,
            _ => unreachable!(),
        };
        if !p.tiny && !p.overflow {
            let mut fcsr = self.fcsr & !CAUSE_MASK;
            if p.inexact {
                fcsr |= EXC_INEXACT << CAUSE_SHIFT;
                if (fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 {
                    self.fcsr = fcsr;
                    return Err(FpuFault::Exception { cause: EXC_INEXACT });
                }
                fcsr |= EXC_INEXACT << FLAGS_SHIFT;
            }
            self.fcsr = fcsr;
            self.write_f32(fd, p.bits as u32, fr);
            return Ok(());
        }
        self.commit_packed_slow(fd, fr, SINGLE, p)
    }

    /// Fast-path commit for `DOUBLE` fast-path results (skips `finish()` on 99.9% non-tiny/non-overflow).
    #[inline(always)]
    fn commit_val_d(&mut self, fd: usize, fr: bool, val: Val) -> Result<(), FpuFault> {
        let p = match val {
            Val::Exact(b) => {
                self.fcsr &= !CAUSE_MASK;
                self.write_f64(fd, b, fr);
                return Ok(());
            }
            Val::Rounded(p) => p,
            _ => unreachable!(),
        };
        if !p.tiny && !p.overflow {
            let mut fcsr = self.fcsr & !CAUSE_MASK;
            if p.inexact {
                fcsr |= EXC_INEXACT << CAUSE_SHIFT;
                if (fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 {
                    self.fcsr = fcsr;
                    return Err(FpuFault::Exception { cause: EXC_INEXACT });
                }
                fcsr |= EXC_INEXACT << FLAGS_SHIFT;
            }
            self.fcsr = fcsr;
            self.write_f64(fd, p.bits, fr);
            return Ok(());
        }
        self.commit_packed_slow(fd, fr, DOUBLE, p)
    }

    #[cold]
    #[inline(never)]
    fn commit_packed_slow(
        &mut self,
        fd: usize,
        fr: bool,
        fmt: Fmt,
        p: Packed,
    ) -> Result<(), FpuFault> {
        self.fcsr &= !CAUSE_MASK;
        let env = Env {
            rm: self.fcsr & FCSR_RM,
            flush: self.fcsr & FCSR_FS != 0,
            enables: (self.fcsr >> ENABLES_SHIFT) & 0x1F,
        };
        let mut cause = 0u32;
        let bits = finish(env, fmt, p, &mut cause);
        self.fcsr |= cause << CAUSE_SHIFT;
        if env.traps(cause) {
            return Err(FpuFault::Exception { cause });
        }
        self.fcsr |= (cause & 0x1F) << FLAGS_SHIFT;
        match fmt.kind {
            Kind::S => self.write_f32(fd, bits as u32, fr),
            Kind::D => self.write_f64(fd, bits, fr),
        }
        Ok(())
    }

    /// `MFC1`: the single-precision register, sign-extended.
    pub fn mfc1(&self, fs: usize, fr: bool) -> u64 {
        self.read_f32(fs, fr) as i32 as i64 as u64
    }

    /// `MTC1`: the low 32 bits of the GPR.
    pub fn mtc1(&mut self, fs: usize, val: u64, fr: bool) {
        self.write_f32(fs, val as u32, fr);
    }

    pub fn dmfc1(&self, fs: usize, fr: bool) -> u64 {
        self.read_f64(fs, fr)
    }

    pub fn dmtc1(&mut self, fs: usize, val: u64, fr: bool) {
        self.write_f64(fs, val, fr);
    }

    // ---- Computational and compare instructions ----

    /// Zero-`sret` COP1 fast path for `Machine::ram_burst`.
    /// Returns `true` if retired cleanly, or `false` (with `self.fcsr` restored unchanged) on trap.
    /// Commercial N64 games (LibUltra O32) run overwhelmingly with `FR = 0`, so `FR = false` is
    /// specialized inline and `FR = true` is outlined.
    #[inline(never)]
    pub(crate) fn exec_op_burst(&mut self, word: u32, fr: bool) -> bool {
        if !fr {
            self.exec_op_burst_inner::<false>(word)
        } else {
            self.exec_op_burst_fr1(word)
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_op_burst_fr1(&mut self, word: u32) -> bool {
        self.exec_op_burst_inner::<true>(word)
    }

    #[inline(always)]
    fn exec_op_burst_inner<const FR: bool>(&mut self, word: u32) -> bool {
        let funct = word & 63;
        if (word & 0x03E0_0000) == (16 << 21) {
            if funct <= 3 {
                let fs = ((word >> 11) & 31) as usize;
                let ft = ((word >> 16) & 31) as usize;
                let x = self.read_f32(fs, FR);
                let y = self.read_f32(ft, FR);
                let ex = (x >> 23) & 0xFF;
                let ey = (y >> 23) & 0xFF;
                if ex.wrapping_sub(1) < 254 && ey.wrapping_sub(1) < 254 {
                    let fd = ((word >> 6) & 31) as usize;
                    let fcsr = self.fcsr;
                    if !FR && (fcsr & ((EXC_INEXACT << ENABLES_SHIFT) | FCSR_RM)) == 0 {
                        if funct == 2 {
                            // MUL.S, RM=RN, Inexact unmasked (most frequent N64 FPU op).
                            let ma = u64::from((x & 0x7F_FFFF) | 0x80_0000);
                            let mb = u64::from((y & 0x7F_FFFF) | 0x80_0000);
                            let prod = ma * mb;
                            let top48 = (prod >> 47) as u32;
                            let biased = ex as i32 + ey as i32 - 127 + top48 as i32;
                            if (biased - 1) as u32 <= 252 {
                                let norm = prod << (top48 ^ 1);
                                let k = (norm >> 24) as u32;
                                let rem = (norm as u32) & 0xFF_FFFF;
                                let up = u32::from(rem + (k & 1) > 0x80_0000);
                                let bits = ((x ^ y) & 0x8000_0000)
                                    | ((((biased - 1) as u32) << 23) + k + up);
                                let inx_flags = u32::from(rem != 0)
                                    * ((EXC_INEXACT << CAUSE_SHIFT)
                                        | (EXC_INEXACT << FLAGS_SHIFT));
                                self.fcsr = (fcsr & !CAUSE_MASK) | inx_flags;
                                self.write_f32(fd, bits, FR);
                                return true;
                            }
                            return self.exec_op_burst_slow(word, FR);
                        } else if funct <= 1 {
                            // ADD.S / SUB.S, RM=RN, Inexact unmasked.
                            let mut ax = x;
                            let mut ay = y ^ (funct << 31);
                            let mut ea = ex as i32;
                            let mut eb = ey as i32;
                            if ea < eb {
                                std::mem::swap(&mut ax, &mut ay);
                                std::mem::swap(&mut ea, &mut eb);
                            }
                            let d = (ea - eb) as u32;
                            let ma = ((ax & 0x7F_FFFF) | 0x80_0000) << 6;
                            let mb = ((ay & 0x7F_FFFF) | 0x80_0000) << 6;
                            let mb_al = if d == 0 {
                                mb
                            } else if d < 30 {
                                (mb >> d) | u32::from((mb << (32 - d)) != 0)
                            } else {
                                1u32
                            };
                            let (sign, biased, norm) = if ((ax ^ ay) >> 31) == 0 {
                                let sum = ma + mb_al;
                                let carry = sum >> 30;
                                let biased = ea + carry as i32;
                                if biased > 253 {
                                    return self.exec_op_burst_slow(word, FR);
                                }
                                (ax & 0x8000_0000, biased, (sum >> carry) | (sum & carry))
                            } else {
                                if ma == mb_al {
                                    self.fcsr = fcsr & !CAUSE_MASK;
                                    self.write_f32(fd, 0, FR);
                                    return true;
                                }
                                let (sign, diff) = if ma > mb_al {
                                    (ax & 0x8000_0000, ma - mb_al)
                                } else {
                                    (ay & 0x8000_0000, mb_al - ma)
                                };
                                let lz = diff.leading_zeros() as i32 - 2;
                                let biased = ea - lz;
                                if (biased - 1) as u32 > 252 {
                                    return self.exec_op_burst_slow(word, FR);
                                }
                                (sign, biased, diff << (lz as u32))
                            };
                            let k = norm >> 6;
                            let rem = norm & 0x3F;
                            let up = u32::from(rem + (k & 1) > 0x20);
                            let bits = sign | ((((biased - 1) as u32) << 23) + k + up);
                            let inx_flags = u32::from(rem != 0)
                                * ((EXC_INEXACT << CAUSE_SHIFT) | (EXC_INEXACT << FLAGS_SHIFT));
                            self.fcsr = (fcsr & !CAUSE_MASK) | inx_flags;
                            self.write_f32(fd, bits, FR);
                            return true;
                        }
                    }
                    let rm = fcsr & FCSR_RM;
                    let packed = if funct == 2 {
                        mul_s_fast_exp(x, y, ex as i32, ey as i32, rm)
                    } else if funct <= 1 {
                        add_s_fast_exp(x, y ^ (funct << 31), ex as i32, ey as i32, rm)
                    } else {
                        div_s_fast(x, y, rm)
                    };
                    if (packed >> 33) == 0 {
                        return self.commit_fast_s_burst_fcsr::<FR>(fd, fcsr, packed);
                    }
                    return self.exec_op_burst_slow(word, FR);
                }
                if ex != 0xFF && ey != 0xFF {
                    let xz = (x & 0x7FFF_FFFF) == 0;
                    let yz = (y & 0x7FFF_FFFF) == 0;
                    if (ex != 0 || xz) && (ey != 0 || yz) {
                        let fd = ((word >> 6) & 31) as usize;
                        let exact = match funct {
                            0 | 1 => {
                                let yy = if funct == 1 { y ^ 0x8000_0000 } else { y };
                                if xz && yz {
                                    if (x ^ yy) >> 31 == 0 {
                                        Some(x)
                                    } else {
                                        Some(if (self.fcsr & FCSR_RM) == 3 {
                                            0x8000_0000
                                        } else {
                                            0
                                        })
                                    }
                                } else if xz {
                                    Some(yy)
                                } else {
                                    Some(x)
                                }
                            }
                            2 => Some((x ^ y) & 0x8000_0000),
                            _ => if !yz { Some((x ^ y) & 0x8000_0000) } else { None },
                        };
                        if let Some(res) = exact {
                            self.fcsr &= !CAUSE_MASK;
                            self.write_f32(fd, res, FR);
                            return true;
                        }
                    }
                }
                return self.exec_op_burst_slow(word, FR);
            } else if funct >= 48 {
                let fs = ((word >> 11) & 31) as usize;
                let ft = ((word >> 16) & 31) as usize;
                let x = self.read_f32(fs, FR);
                let y = self.read_f32(ft, FR);
                if (x & 0x7F80_0000) != 0x7F80_0000 && (y & 0x7F80_0000) != 0x7F80_0000 {
                    let cond = funct & 15;
                    let ox = if (x as i32) < 0 { -((x & 0x7FFF_FFFF) as i32) } else { x as i32 };
                    let oy = if (y as i32) < 0 { -((y & 0x7FFF_FFFF) as i32) } else { y as i32 };
                    let res = ((cond & 2 != 0) && (ox == oy)) || ((cond & 4 != 0) && (ox < oy));
                    self.fcsr = (self.fcsr & !(CAUSE_MASK | FCSR_C)) | (u32::from(res) << 23);
                    return true;
                }
                return self.exec_op_burst_slow(word, FR);
            } else if funct == 13 {
                // TRUNC.W.S
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, FR);
                let fd = ((word >> 6) & 31) as usize;
                if (x & 0x7FFF_FFFF) == 0 {
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f32(fd, 0, FR);
                    return true;
                }
                let ex = (x >> 23) & 0xFF;
                if ex != 0 && ex < 158 {
                    let fcsr = self.fcsr;
                    let (val, inexact) = if ex < 127 {
                        (0u32, true)
                    } else {
                        let m = (x & 0x7F_FFFF) | 0x80_0000;
                        let e = ex as i32 - 150;
                        let (mag, inx) = if e >= 0 {
                            (m << (e as u32), false)
                        } else {
                            let sh = (-e) as u32;
                            (m >> sh, (m & ((1u32 << sh) - 1)) != 0)
                        };
                        (if (x >> 31) != 0 { mag.wrapping_neg() } else { mag }, inx)
                    };
                    return self.commit_fast_s_burst_fcsr::<FR>(
                        fd,
                        fcsr,
                        u64::from(val) | (u64::from(inexact) << 32),
                    );
                }
            } else if funct == 6 {
                let fs = ((word >> 11) & 31) as usize;
                let fd = ((word >> 6) & 31) as usize;
                self.fcsr &= !CAUSE_MASK;
                let v = self.read_f32(fs, FR);
                self.write_f32(fd, v, FR);
                return true;
            } else if funct == 5 || funct == 7 {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, FR);
                let ex = (x >> 23) & 0xFF;
                if (ex != 0 && ex != 0xFF) || (x & 0x7FFF_FFFF) == 0 {
                    let fd = ((word >> 6) & 31) as usize;
                    self.fcsr &= !CAUSE_MASK;
                    let res = if funct == 5 { x & 0x7FFF_FFFF } else { x ^ 0x8000_0000 };
                    self.write_f32(fd, res, FR);
                    return true;
                }
            } else if matches!(funct, 12 | 14 | 15 | 36) {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, FR);
                if (x & 0x7FFF_FFFF) == 0 {
                    let fd = ((word >> 6) & 31) as usize;
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f32(fd, 0, FR);
                    return true;
                }
            }
        } else if (word & 0x03E0_003F) == ((20 << 21) | 32) {
            // CVT.S.W (pure integer IEEE-754 conversion).
            // @ref LLP 0001#d1
            // @ref LLP 0002#d4
            let fs = ((word >> 11) & 31) as usize;
            let fd = ((word >> 6) & 31) as usize;
            let v = self.read_f32(fs, FR) as i32;
            if v == 0 {
                self.fcsr &= !CAUSE_MASK;
                self.write_f32(fd, 0, FR);
                return true;
            }
            let neg = v < 0;
            let mag = v.unsigned_abs();
            if mag < (1u32 << 24) {
                let width = 32 - mag.leading_zeros();
                let exp = 126 + width;
                let frac = (mag << (24 - width)) & 0x7F_FFFF;
                let bits = (u32::from(neg) << 31) | (exp << 23) | frac;
                self.fcsr &= !CAUSE_MASK;
                self.write_f32(fd, bits, FR);
                return true;
            }
            let fcsr = self.fcsr;
            let width = 32 - mag.leading_zeros();
            let shift = width - 24;
            let (mut kept, inexact) =
                shift_round_u64_inner(u64::from(mag), shift, false, neg, fcsr & FCSR_RM);
            let mut biased = 126 + width;
            if (kept >> 24) != 0 {
                kept >>= 1;
                biased += 1;
            }
            let bits = (u32::from(neg) << 31) | (biased << 23) | ((kept as u32) & 0x7F_FFFF);
            return self.commit_fast_s_burst_fcsr::<FR>(
                fd,
                fcsr,
                u64::from(bits) | (u64::from(inexact) << 32),
            );
        }
        self.exec_op_burst_other(word, FR)
    }

    #[inline(never)]
    fn exec_op_burst_other(&mut self, word: u32, fr: bool) -> bool {
        let fmt_bits = (word >> 21) & 31;
        let funct = word & 63;
        if fmt_bits == 16 {
            if matches!(funct, 12 | 14 | 15 | 36) {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, fr);
                let fd = ((word >> 6) & 31) as usize;
                let ex = (x >> 23) & 0xFF;
                if ex != 0 && ex < 158 {
                    let neg = (x >> 31) != 0;
                    let rm = if funct == 36 { self.fcsr & FCSR_RM } else { funct & 3 };
                    let (mag, inexact) = if ex < 127 {
                        let up = match rm {
                            0 => ex == 126 && (x & 0x7F_FFFF) != 0,
                            1 => false,
                            2 => !neg,
                            _ => neg,
                        };
                        (u64::from(up), true)
                    } else {
                        let m = u64::from((x & 0x7F_FFFF) | 0x80_0000);
                        let e = ex as i32 - 150;
                        if e >= 0 {
                            (m << (e as u32), false)
                        } else {
                            shift_round_u64_inner(m, (-e) as u32, false, neg, rm)
                        }
                    };
                    let fits = if neg { mag <= (1u64 << 31) } else { mag < (1u64 << 31) };
                    if fits {
                        let val = if neg { (-(mag as i64)) as u32 } else { mag as u32 };
                        return self.commit_fast_s_burst(fd, fr, u64::from(val) | (u64::from(inexact) << 32));
                    }
                }
            } else if funct == 9 {
                // TRUNC.L.S
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, fr);
                let fd = ((word >> 6) & 31) as usize;
                if (x & 0x7FFF_FFFF) == 0 {
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f64(fd, 0, fr);
                    return true;
                }
                let ex = (x >> 23) & 0xFF;
                if ex != 0 && ex < 180 {
                    let (val, inexact) = if ex < 127 {
                        (0u64, true)
                    } else {
                        let m = u64::from((x & 0x7F_FFFF) | 0x80_0000);
                        let e = ex as i32 - 150;
                        let (mag, inx) = if e >= 0 {
                            (m << (e as u32), false)
                        } else {
                            let sh = (-e) as u32;
                            (m >> sh, (m & ((1u64 << sh) - 1)) != 0)
                        };
                        (if (x >> 31) != 0 { mag.wrapping_neg() } else { mag }, inx)
                    };
                    return self.commit_fast_d_burst(fd, fr, val, inexact);
                }
            } else if funct == 4 {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, fr);
                let fd = ((word >> 6) & 31) as usize;
                if (x & 0x7FFF_FFFF) == 0 {
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f32(fd, x, fr);
                    return true;
                }
                let ex = (x >> 23) & 0xFF;
                if (x >> 31) == 0 && ex != 0 && ex != 0xFF {
                    let packed = sqrt_s_fast(x, self.fcsr & FCSR_RM);
                    return self.commit_fast_s_burst(fd, fr, packed);
                }
            } else if funct == 33 {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f32(fs, fr);
                let ex = (x >> 23) & 0xFF;
                if ex != 0 && ex != 0xFF {
                    let fd = ((word >> 6) & 31) as usize;
                    let bits = (u64::from(x >> 31) << 63)
                        | (u64::from(ex + 896) << 52)
                        | (u64::from(x & 0x7F_FFFF) << 29);
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f64(fd, bits, fr);
                    return true;
                } else if (x & 0x7FFF_FFFF) == 0 {
                    let fd = ((word >> 6) & 31) as usize;
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f64(fd, u64::from(x >> 31) << 63, fr);
                    return true;
                }
            }
        } else if fmt_bits == 20 {
            if funct == 33 {
                let fs = ((word >> 11) & 31) as usize;
                let fd = ((word >> 6) & 31) as usize;
                let v = self.read_f32(fs, fr) as i32;
                self.fcsr &= !CAUSE_MASK;
                let bits = if v == 0 {
                    0u64
                } else {
                    let neg = v < 0;
                    let mag = i64::from(v).unsigned_abs();
                    let width = 64 - mag.leading_zeros();
                    let exp = u64::from(1022 + width);
                    let frac = (mag << (53 - width)) & 0xF_FFFF_FFFF_FFFF;
                    (u64::from(neg) << 63) | (exp << 52) | frac
                };
                self.write_f64(fd, bits, fr);
                return true;
            }
        } else if fmt_bits == 17 {
            if funct <= 3 {
                let fs = ((word >> 11) & 31) as usize;
                let ft = ((word >> 16) & 31) as usize;
                let x = self.read_f64(fs, fr);
                let y = self.read_f64(ft, fr);
                let ex = ((x >> 52) & 0x7FF) as u32;
                let ey = ((y >> 52) & 0x7FF) as u32;
                if ex.wrapping_sub(1) < 2046 && ey.wrapping_sub(1) < 2046 {
                    let fd = ((word >> 6) & 31) as usize;
                    let rm = self.fcsr & FCSR_RM;
                    let res = if funct == 2 {
                        mul_d_fast(x, y, rm)
                    } else if funct <= 1 {
                        add_d_fast(x, y ^ (u64::from(funct) << 63), rm)
                    } else {
                        div_d_fast(x, y, rm)
                    };
                    if let Some((bits, inexact)) = res {
                        return self.commit_fast_d_burst(fd, fr, bits, inexact);
                    }
                    return self.exec_op_burst_slow(word, fr);
                }
                if ex != 0x7FF && ey != 0x7FF {
                    let xz = (x & 0x7FFF_FFFF_FFFF_FFFF) == 0;
                    let yz = (y & 0x7FFF_FFFF_FFFF_FFFF) == 0;
                    if (ex != 0 || xz) && (ey != 0 || yz) {
                        let fd = ((word >> 6) & 31) as usize;
                        let exact = match funct {
                            0 | 1 => {
                                let yy = if funct == 1 {
                                    y ^ 0x8000_0000_0000_0000
                                } else {
                                    y
                                };
                                if xz && yz {
                                    if (x ^ yy) >> 63 == 0 {
                                        Some(x)
                                    } else {
                                        Some(if (self.fcsr & FCSR_RM) == 3 {
                                            0x8000_0000_0000_0000
                                        } else {
                                            0
                                        })
                                    }
                                } else if xz {
                                    Some(yy)
                                } else {
                                    Some(x)
                                }
                            }
                            2 => Some((x ^ y) & 0x8000_0000_0000_0000),
                            _ => {
                                if !yz {
                                    Some((x ^ y) & 0x8000_0000_0000_0000)
                                } else {
                                    None
                                }
                            }
                        };
                        if let Some(res) = exact {
                            self.fcsr &= !CAUSE_MASK;
                            self.write_f64(fd, res, fr);
                            return true;
                        }
                    }
                }
                return self.exec_op_burst_slow(word, fr);
            } else if funct == 32 {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f64(fs, fr);
                let ex = ((x >> 52) & 0x7FF) as u32;
                let fd = ((word >> 6) & 31) as usize;
                if (x & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f32(fd, ((x >> 32) as u32) & 0x8000_0000, fr);
                    return true;
                } else if (897..=1149).contains(&ex) {
                    let neg = (x >> 63) != 0;
                    let m = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
                    let rm = self.fcsr & FCSR_RM;
                    let mut k = (m >> 29) as u32;
                    let rem = (m as u32) & 0x1FFF_FFFF;
                    let inexact = rem != 0;
                    let up = if rm == 0 {
                        (rem > 0x1000_0000) | ((rem == 0x1000_0000) & ((k & 1) != 0))
                    } else {
                        inexact && ((rm == 2 && !neg) || (rm == 3 && neg))
                    };
                    k += u32::from(up);
                    let mut biased = ex - 896;
                    if (k >> 24) != 0 {
                        k >>= 1;
                        biased += 1;
                    }
                    let bits = (u32::from(neg) << 31) | (biased << 23) | (k & 0x7F_FFFF);
                    return self.commit_fast_s_burst(fd, fr, u64::from(bits) | (u64::from(inexact) << 32));
                }
            } else if funct == 6 {
                let fs = ((word >> 11) & 31) as usize;
                let fd = ((word >> 6) & 31) as usize;
                self.fcsr &= !CAUSE_MASK;
                let v = self.read_f64(fs, fr);
                self.write_f64(fd, v, fr);
                return true;
            } else if funct == 5 || funct == 7 {
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f64(fs, fr);
                let ex = ((x >> 52) & 0x7FF) as u32;
                if (ex != 0 && ex != 0x7FF) || (x & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                    let fd = ((word >> 6) & 31) as usize;
                    self.fcsr &= !CAUSE_MASK;
                    let res = if funct == 5 {
                        x & 0x7FFF_FFFF_FFFF_FFFF
                    } else {
                        x ^ 0x8000_0000_0000_0000
                    };
                    self.write_f64(fd, res, fr);
                    return true;
                }
            } else if funct == 9 {
                // TRUNC.L.D
                let fs = ((word >> 11) & 31) as usize;
                let x = self.read_f64(fs, fr);
                let fd = ((word >> 6) & 31) as usize;
                if (x & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                    self.fcsr &= !CAUSE_MASK;
                    self.write_f64(fd, 0, fr);
                    return true;
                }
                let ex = ((x >> 52) & 0x7FF) as u32;
                if ex != 0 && ex < 1076 {
                    let (val, inexact) = if ex < 1023 {
                        (0u64, true)
                    } else {
                        let m = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
                        let sh = (1075 - ex as i32) as u32;
                        let mag = m >> sh;
                        let inx = sh != 0 && (m & ((1u64 << sh) - 1)) != 0;
                        (if (x >> 63) != 0 { mag.wrapping_neg() } else { mag }, inx)
                    };
                    return self.commit_fast_d_burst(fd, fr, val, inexact);
                }
            } else if funct >= 48 {
                let fs = ((word >> 11) & 31) as usize;
                let ft = ((word >> 16) & 31) as usize;
                let x = self.read_f64(fs, fr);
                let y = self.read_f64(ft, fr);
                if ((x >> 52) & 0x7FF) != 0x7FF && ((y >> 52) & 0x7FF) != 0x7FF {
                    let cond = funct & 15;
                    let ox = if (x as i64) < 0 { -((x & 0x7FFF_FFFF_FFFF_FFFF) as i64) } else { x as i64 };
                    let oy = if (y as i64) < 0 { -((y & 0x7FFF_FFFF_FFFF_FFFF) as i64) } else { y as i64 };
                    let res = ((cond & 2 != 0) && (ox == oy)) || ((cond & 4 != 0) && (ox < oy));
                    self.fcsr = (self.fcsr & !(CAUSE_MASK | FCSR_C)) | (u32::from(res) << 23);
                    return true;
                }
            }
        } else if fmt_bits == 21 {
            // CVT.S.L / CVT.D.L
            if funct == 32 || funct == 33 {
                const LIMIT: i64 = 1 << 55;
                let fs = ((word >> 11) & 31) as usize;
                let v = self.read_f64(fs, fr) as i64;
                if (-LIMIT..LIMIT).contains(&v) {
                    let fd = ((word >> 6) & 31) as usize;
                    if v == 0 {
                        self.fcsr &= !CAUSE_MASK;
                        if funct == 32 {
                            self.write_f32(fd, 0, fr);
                        } else {
                            self.write_f64(fd, 0, fr);
                        }
                        return true;
                    }
                    let neg = v < 0;
                    let mag = v.unsigned_abs();
                    let width = 64 - mag.leading_zeros();
                    if funct == 32 {
                        if width <= 24 {
                            let exp = 126 + width;
                            let frac = ((mag as u32) << (24 - width)) & 0x7F_FFFF;
                            let bits = (u32::from(neg) << 31) | (exp << 23) | frac;
                            self.fcsr &= !CAUSE_MASK;
                            self.write_f32(fd, bits, fr);
                            return true;
                        }
                        let (mut kept, inexact) = shift_round_u64_inner(
                            mag,
                            width - 24,
                            false,
                            neg,
                            self.fcsr & FCSR_RM,
                        );
                        let mut biased = 126 + width;
                        if (kept >> 24) != 0 {
                            kept >>= 1;
                            biased += 1;
                        }
                        let bits = (u32::from(neg) << 31) | (biased << 23) | ((kept as u32) & 0x7F_FFFF);
                        return self.commit_fast_s_burst(fd, fr, u64::from(bits) | (u64::from(inexact) << 32));
                    } else if width <= 53 {
                        let exp = u64::from(1022 + width);
                        let frac = (mag << (53 - width)) & 0xF_FFFF_FFFF_FFFF;
                        let bits = (u64::from(neg) << 63) | (exp << 52) | frac;
                        self.fcsr &= !CAUSE_MASK;
                        self.write_f64(fd, bits, fr);
                        return true;
                    } else {
                        let (mut kept, inexact) = shift_round_u64_inner(
                            mag,
                            width - 53,
                            false,
                            neg,
                            self.fcsr & FCSR_RM,
                        );
                        let mut biased = u64::from(1022 + width);
                        if (kept >> 53) != 0 {
                            kept >>= 1;
                            biased += 1;
                        }
                        let bits = (u64::from(neg) << 63) | (biased << 52) | (kept & 0xF_FFFF_FFFF_FFFF);
                        return self.commit_fast_d_burst(fd, fr, bits, inexact);
                    }
                }
            }
        }
        self.exec_op_burst_slow(word, fr)
    }

    #[cold]
    #[inline(never)]
    fn exec_op_burst_slow(&mut self, word: u32, fr: bool) -> bool {
        let old_fcsr = self.fcsr;
        if self.exec_op_rare(word, fr).is_err() {
            self.fcsr = old_fcsr;
            false
        } else {
            true
        }
    }

    // @ref LLP 0001#d1 [constrained-by] — no host floating point, even where it looks safe
    /// Executes a COP1 computational (`fmt` S, D, W, L) or compare word.
    pub fn exec_op(&mut self, word: u32, fr: bool) -> Result<(), FpuFault> {
        if (word >> 26) == 17 && self.exec_op_burst(word, fr) {
            return Ok(());
        }
        self.exec_op_rare(word, fr)
    }

    #[cold]
    #[inline(never)]
    fn exec_op_rare(&mut self, word: u32, fr: bool) -> Result<(), FpuFault> {
        if (word >> 26) == 17 {
            let fmt_bits = (word >> 21) & 31;
            let funct = word & 63;
            if fmt_bits == 16 {
                if funct <= 3 {
                    let fs = ((word >> 11) & 31) as usize;
                    let ft = ((word >> 16) & 31) as usize;
                    let x = self.read_f32(fs, fr);
                    let y = self.read_f32(ft, fr);
                    let ex = (x >> 23) & 0xFF;
                    let ey = (y >> 23) & 0xFF;
                    if ex.wrapping_sub(1) < 254 && ey.wrapping_sub(1) < 254 {
                        let fd = ((word >> 6) & 31) as usize;
                        let rm = self.fcsr & FCSR_RM;
                        let val = match funct {
                            0 => add_s_normal(x, y, rm),
                            1 => add_s_normal(x, y ^ 0x8000_0000, rm),
                            2 => mul_s_normal(x, y, rm),
                            _ => div_s_normal(x, y, rm),
                        };
                        return self.commit_val_s(fd, fr, val);
                    }
                } else if matches!(funct, 12..=15 | 36) {
                    let fs = ((word >> 11) & 31) as usize;
                    let x = self.read_f32(fs, fr);
                    let fd = ((word >> 6) & 31) as usize;
                    if (x & 0x7FFF_FFFF) == 0 {
                        self.fcsr &= !CAUSE_MASK;
                        self.write_f32(fd, 0, fr);
                        return Ok(());
                    }
                    let ex = (x >> 23) & 0xFF;
                    if ex != 0 && ex != 0xFF {
                        let neg = (x >> 31) != 0;
                        let m = u64::from((x & 0x7F_FFFF) | 0x80_0000);
                        let e = ex as i32 - 150;
                        if e <= 8 {
                            let rm = if funct == 36 {
                                self.fcsr & FCSR_RM
                            } else {
                                funct & 3
                            };
                            let (mag, inexact) = if e >= 0 {
                                (m << (e as u32), false)
                            } else {
                                let (kept, tail) = shift_right_u64(m, (-e) as u32, false);
                                (
                                    kept + u64::from(rounds_up_u64(kept, tail, neg, rm)),
                                    tail != Tail::Exact,
                                )
                            };
                            let fits = if neg {
                                mag <= (1u64 << 31)
                            } else {
                                mag < (1u64 << 31)
                            };
                            if fits {
                                self.fcsr &= !CAUSE_MASK;
                                if inexact {
                                    self.fcsr |= EXC_INEXACT << CAUSE_SHIFT;
                                    if (self.fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 {
                                        return Err(FpuFault::Exception { cause: EXC_INEXACT });
                                    }
                                    self.fcsr |= EXC_INEXACT << FLAGS_SHIFT;
                                }
                                let val = if neg {
                                    (-(mag as i64)) as u32
                                } else {
                                    mag as u32
                                };
                                self.write_f32(fd, val, fr);
                                return Ok(());
                            }
                        }
                    }
                }
            } else if fmt_bits == 17 {
                if funct <= 3 {
                    let fs = ((word >> 11) & 31) as usize;
                    let ft = ((word >> 16) & 31) as usize;
                    let x = self.read_f64(fs, fr);
                    let y = self.read_f64(ft, fr);
                    let ex = ((x >> 52) & 0x7FF) as u32;
                    let ey = ((y >> 52) & 0x7FF) as u32;
                    if ex != 0x7FF && ey != 0x7FF {
                        let xz = (x & 0x7FFF_FFFF_FFFF_FFFF) == 0;
                        let yz = (y & 0x7FFF_FFFF_FFFF_FFFF) == 0;
                        if (ex != 0 || xz) && (ey != 0 || yz) {
                            let fd = ((word >> 6) & 31) as usize;
                            if xz || yz {
                                let exact = match funct {
                                    0 | 1 => {
                                        let yy = if funct == 1 {
                                            y ^ 0x8000_0000_0000_0000
                                        } else {
                                            y
                                        };
                                        if xz && yz {
                                            if (x ^ yy) >> 63 == 0 {
                                                Some(x)
                                            } else if (self.fcsr & FCSR_RM) == 3 {
                                                Some(0x8000_0000_0000_0000)
                                            } else {
                                                Some(0)
                                            }
                                        } else if xz {
                                            Some(yy)
                                        } else {
                                            Some(x)
                                        }
                                    }
                                    2 => Some((x ^ y) & 0x8000_0000_0000_0000),
                                    _ => {
                                        if !yz {
                                            Some((x ^ y) & 0x8000_0000_0000_0000)
                                        } else {
                                            None
                                        }
                                    }
                                };
                                if let Some(res) = exact {
                                    self.fcsr &= !CAUSE_MASK;
                                    self.write_f64(fd, res, fr);
                                    return Ok(());
                                }
                            } else {
                                let rm = self.fcsr & FCSR_RM;
                                let val = match funct {
                                    0 => add_d_normal(x, y, rm),
                                    1 => add_d_normal(x, y ^ 0x8000_0000_0000_0000, rm),
                                    2 => mul_d_normal(x, y, rm),
                                    _ => div_d_normal(x, y, rm),
                                };
                                return self.commit_val_d(fd, fr, val);
                            }
                        }
                    }
                } else if funct == 4 {
                    let fs = ((word >> 11) & 31) as usize;
                    let x = self.read_f64(fs, fr);
                    let fd = ((word >> 6) & 31) as usize;
                    if (x & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                        self.fcsr &= !CAUSE_MASK;
                        self.write_f64(fd, x, fr);
                        return Ok(());
                    }
                    let ex = ((x >> 52) & 0x7FF) as u32;
                    if (x >> 63) == 0 && ex != 0 && ex != 0x7FF {
                        let rm = self.fcsr & FCSR_RM;
                        let val = sqrt_d_normal(x, rm);
                        return self.commit_val_d(fd, fr, val);
                    }
                } else if funct == 32 {
                    let fs = ((word >> 11) & 31) as usize;
                    let x = self.read_f64(fs, fr);
                    let ex = ((x >> 52) & 0x7FF) as u32;
                    if ex != 0 && ex != 0x7FF {
                        let fd = ((word >> 6) & 31) as usize;
                        let neg = (x >> 63) != 0;
                        let m = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
                        let e = ex as i32 - 1075;
                        let p = round_pack_s(neg, m, e, false, self.fcsr & FCSR_RM);
                        return self.commit_val_s(fd, fr, Val::Rounded(p));
                    }
                } else if matches!(funct, 12..=15 | 36) {
                    // ROUND.W.D / TRUNC.W.D / CEIL.W.D / FLOOR.W.D / CVT.W.D
                    let fs = ((word >> 11) & 31) as usize;
                    let x = self.read_f64(fs, fr);
                    let fd = ((word >> 6) & 31) as usize;
                    if (x & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                        self.fcsr &= !CAUSE_MASK;
                        self.write_f32(fd, 0, fr);
                        return Ok(());
                    }
                    let ex = ((x >> 52) & 0x7FF) as u32;
                    if ex != 0 && ex < 1055 {
                        let neg = (x >> 63) != 0;
                        let m = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
                        let shift = (1075 - ex as i32) as u32;
                        let rm = if funct == 36 {
                            self.fcsr & FCSR_RM
                        } else {
                            funct & 3
                        };
                        let (mag, inexact) = if shift < 64 {
                            shift_round_u64_inner(m, shift, false, neg, rm)
                        } else {
                            let up = match rm {
                                2 => !neg,
                                3 => neg,
                                _ => false,
                            };
                            (u64::from(up), true)
                        };
                        let fits = if neg {
                            mag <= (1u64 << 31)
                        } else {
                            mag < (1u64 << 31)
                        };
                        if fits {
                            let mut fcsr = self.fcsr & !CAUSE_MASK;
                            if inexact {
                                fcsr |= EXC_INEXACT << CAUSE_SHIFT;
                                if (fcsr & (EXC_INEXACT << ENABLES_SHIFT)) != 0 {
                                    self.fcsr = fcsr;
                                    return Err(FpuFault::Exception { cause: EXC_INEXACT });
                                }
                                fcsr |= EXC_INEXACT << FLAGS_SHIFT;
                            }
                            self.fcsr = fcsr;
                            let val = if neg {
                                (-(mag as i64)) as u32
                            } else {
                                mag as u32
                            };
                            self.write_f32(fd, val, fr);
                            return Ok(());
                        }
                    }
                } else if funct == 6 {
                    // MOV.D
                    let fs = ((word >> 11) & 31) as usize;
                    let fd = ((word >> 6) & 31) as usize;
                    self.fcsr &= !CAUSE_MASK;
                    let v = self.read_f64(fs, fr);
                    self.write_f64(fd, v, fr);
                    return Ok(());
                } else if funct == 5 || funct == 7 {
                    // ABS.D / NEG.D on normal or zero operand.
                    let fs = ((word >> 11) & 31) as usize;
                    let x = self.read_f64(fs, fr);
                    let ex = ((x >> 52) & 0x7FF) as u32;
                    if (ex != 0 && ex != 0x7FF) || (x & 0x7FFF_FFFF_FFFF_FFFF) == 0 {
                        let fd = ((word >> 6) & 31) as usize;
                        self.fcsr &= !CAUSE_MASK;
                        let res = if funct == 5 {
                            x & 0x7FFF_FFFF_FFFF_FFFF
                        } else {
                            x ^ 0x8000_0000_0000_0000
                        };
                        self.write_f64(fd, res, fr);
                        return Ok(());
                    }
                }
            }
        }
        self.exec_op_slow(word, fr)
    }

    #[cold]
    #[inline(never)]
    fn exec_op_slow(&mut self, word: u32, fr: bool) -> Result<(), FpuFault> {
        let op = decode(word).ok_or(FpuFault::Unimplemented { word })?;
        let fs = ((word >> 11) & 31) as usize;
        let ft = ((word >> 16) & 31) as usize;
        let fd = ((word >> 6) & 31) as usize;

        self.fcsr &= !CAUSE_MASK;
        let env = Env {
            rm: self.fcsr & FCSR_RM,
            flush: self.fcsr & FCSR_FS != 0,
            enables: (self.fcsr >> ENABLES_SHIFT) & 0x1F,
        };
        let read = |fpu: &Fpu, fmt: Fmt, reg: usize| match fmt.kind {
            Kind::S => u64::from(fpu.read_f32(reg, fr)),
            Kind::D => fpu.read_f64(reg, fr),
        };

        let (cause, out) = match op {
            Op::Arith(f, a) => {
                let x = read(self, f, fs);
                let y = read(self, f, ft);
                let (c, v) = arith(env, f, a, x, y);
                (c, v.map(|v| Out::Float(f, v)))
            }
            Op::Mov(f) => (0, Some(Out::Float(f, read(self, f, fs)))),
            Op::ToInt(f, mode, long) => {
                let rm = mode.unwrap_or(env.rm);
                let (c, v) = to_int(f, read(self, f, fs), rm, long);
                (c, v.map(|v| if long { Out::Long(v) } else { Out::Word(v as u32) }))
            }
            Op::FloatToFloat(src, dst) => {
                let (c, v) = float_to_float(env, src, dst, read(self, src, fs));
                (c, v.map(|v| Out::Float(dst, v)))
            }
            Op::IntToFloat(long, dst) => {
                let value = if long {
                    self.read_f64(fs, fr) as i64
                } else {
                    i64::from(self.read_f32(fs, fr) as i32)
                };
                let (c, v) = int_to_float(env, value, long, dst);
                (c, v.map(|v| Out::Float(dst, v)))
            }
            Op::Compare(f, cond) => {
                let (c, v) = compare(env, f, read(self, f, fs), read(self, f, ft), cond);
                (c, v.map(Out::Cond))
            }
        };

        self.fcsr |= cause << CAUSE_SHIFT;
        let out = match out {
            Some(out) if !env.traps(cause) => out,
            _ => return Err(FpuFault::Exception { cause }),
        };
        self.fcsr |= (cause & 0x1F) << FLAGS_SHIFT;
        match out {
            Out::Float(Fmt { kind: Kind::S, .. }, v) => self.write_f32(fd, v as u32, fr),
            Out::Float(_, v) | Out::Long(v) => self.write_f64(fd, v, fr),
            Out::Word(v) => self.write_f32(fd, v, fr),
            Out::Cond(c) => {
                if c {
                    self.fcsr |= FCSR_C;
                } else {
                    self.fcsr &= !FCSR_C;
                }
            }
        }
        Ok(())
    }

    // ---- Checkpoint ----

    #[inline(never)]
    pub fn to_bytes(&self) -> [u8; STATE_BYTES] {
        let mut out = [0u8; STATE_BYTES];
        crate::checkpoint::write_be_u64s(&mut out[..32 * 8], &self.fpr);
        out[32 * 8..].copy_from_slice(&self.fcsr.to_be_bytes());
        out
    }

    /// Rejects a wrong length and FCSR bits the VR4300 does not have.
    #[inline(never)]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != STATE_BYTES {
            return None;
        }
        let mut fpu = Fpu::new();
        crate::checkpoint::read_be_u64s(&bytes[..32 * 8], &mut fpu.fpr);
        fpu.fcsr = u32::from_be_bytes(bytes[32 * 8..].try_into().ok()?);
        if fpu.fcsr & !FCSR_WRITABLE != 0 {
            return None;
        }
        Some(fpu)
    }

    /// FNV-1a 64 over `to_bytes`, starting from `seed`.
    #[inline(never)]
    pub fn hash_into(&self, seed: u64) -> u64 {
        crate::fnv(seed, &self.to_bytes())
    }
}

// ---------------------------------------------------------------------------
// Decoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    S,
    D,
}

/// An IEEE binary format: fraction and exponent widths.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Fmt {
    kind: Kind,
    frac: u32,
    exp: u32,
}

const SINGLE: Fmt = Fmt {
    kind: Kind::S,
    frac: 23,
    exp: 8,
};
const DOUBLE: Fmt = Fmt {
    kind: Kind::D,
    frac: 52,
    exp: 11,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Arith {
    Add,
    Sub,
    Mul,
    Div,
    Sqrt,
    Abs,
    Neg,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Arith(Fmt, Arith),
    Mov(Fmt),
    /// Source format, fixed rounding mode (`None` = FCSR RM), `.L` target.
    ToInt(Fmt, Option<u32>, bool),
    FloatToFloat(Fmt, Fmt),
    /// `.L` source, destination format.
    IntToFloat(bool, Fmt),
    Compare(Fmt, u32),
}

#[derive(Clone, Copy)]
enum Out {
    Float(Fmt, u64),
    Word(u32),
    Long(u64),
    Cond(bool),
}

fn decode(word: u32) -> Option<Op> {
    if word >> 26 != 17 {
        return None;
    }
    let funct = word & 63;
    match (word >> 21) & 31 {
        fmt_code @ (16 | 17) => {
            let f = if fmt_code == 16 { SINGLE } else { DOUBLE };
            Some(match funct {
                0 => Op::Arith(f, Arith::Add),
                1 => Op::Arith(f, Arith::Sub),
                2 => Op::Arith(f, Arith::Mul),
                3 => Op::Arith(f, Arith::Div),
                4 => Op::Arith(f, Arith::Sqrt),
                5 => Op::Arith(f, Arith::Abs),
                6 => Op::Mov(f),
                7 => Op::Arith(f, Arith::Neg),
                8..=15 => Op::ToInt(f, Some([0, 1, 2, 3][(funct & 3) as usize]), funct < 12),
                32 if f.kind == Kind::D => Op::FloatToFloat(DOUBLE, SINGLE),
                33 if f.kind == Kind::S => Op::FloatToFloat(SINGLE, DOUBLE),
                36 => Op::ToInt(f, None, false),
                37 => Op::ToInt(f, None, true),
                48..=63 => Op::Compare(f, funct & 15),
                _ => return None,
            })
        }
        fmt_code @ (20 | 21) => {
            let long = fmt_code == 21;
            match funct {
                32 => Some(Op::IntToFloat(long, SINGLE)),
                33 => Some(Op::IntToFloat(long, DOUBLE)),
                _ => None,
            }
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Soft-float core
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Env {
    rm: u32,
    flush: bool,
    enables: u32,
}

impl Env {
    fn traps(self, cause: u32) -> bool {
        cause & (self.enables | EXC_UNIMPLEMENTED) != 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Zero,
    Subnormal,
    Normal,
    Inf,
    QNaN,
    SNaN,
}

impl Fmt {
    fn bias(self) -> i32 {
        (1 << (self.exp - 1)) - 1
    }
    fn exp_max(self) -> u64 {
        (1 << self.exp) - 1
    }
    fn frac_mask(self) -> u64 {
        (1 << self.frac) - 1
    }
    fn sign(self) -> u64 {
        1 << (self.frac + self.exp)
    }
    fn inf(self, neg: bool) -> u64 {
        self.exp_max() << self.frac | if neg { self.sign() } else { 0 }
    }
    fn zero(self, neg: bool) -> u64 {
        if neg {
            self.sign()
        } else {
            0
        }
    }
    /// The VR4300's default quiet NaN (MIPS legacy: quiet = top fraction bit clear).
    fn qnan(self) -> u64 {
        self.exp_max() << self.frac | self.frac_mask() >> 1
    }
    fn is_neg(self, bits: u64) -> bool {
        bits & self.sign() != 0
    }
    fn classify(self, bits: u64) -> Class {
        let exp = (bits >> self.frac) & self.exp_max();
        let frac = bits & self.frac_mask();
        match (exp, frac) {
            (0, 0) => Class::Zero,
            (0, _) => Class::Subnormal,
            (e, 0) if e == self.exp_max() => Class::Inf,
            (e, f) if e == self.exp_max() => {
                if f >> (self.frac - 1) != 0 {
                    Class::SNaN
                } else {
                    Class::QNaN
                }
            }
            _ => Class::Normal,
        }
    }
    /// A normal number as `(negative, significand, exponent)`: value =
    /// significand * 2^exponent, significand with its hidden bit.
    fn unpack(self, bits: u64) -> (bool, u128, i32) {
        let biased = ((bits >> self.frac) & self.exp_max()) as i32;
        let sig = (bits & self.frac_mask()) | 1 << self.frac;
        (
            self.is_neg(bits),
            u128::from(sig),
            biased - self.bias() - self.frac as i32,
        )
    }
}

/// Where the discarded bits sit relative to half a unit in the last place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Tail {
    Exact,
    Below,
    Half,
    Above,
}

/// `sig >> shift`, with `sticky` meaning the true value is a little above
/// `sig` (by less than one unit of `sig`).
fn shift_right(sig: u128, shift: u32, sticky: bool) -> (u128, Tail) {
    if shift == 0 {
        return (sig, if sticky { Tail::Below } else { Tail::Exact });
    }
    if shift > 128 {
        let any = sig != 0 || sticky;
        return (0, if any { Tail::Below } else { Tail::Exact });
    }
    let kept = if shift == 128 { 0 } else { sig >> shift };
    let mask = if shift == 128 {
        u128::MAX
    } else {
        (1u128 << shift) - 1
    };
    let rem = sig & mask;
    let half = 1u128 << (shift - 1);
    let tail = if rem == 0 && !sticky {
        Tail::Exact
    } else if rem < half {
        Tail::Below
    } else if rem == half {
        if sticky {
            Tail::Above
        } else {
            Tail::Half
        }
    } else {
        Tail::Above
    };
    (kept, tail)
}

fn rounds_up(kept: u128, tail: Tail, neg: bool, rm: u32) -> bool {
    match rm {
        0 => tail == Tail::Above || (tail == Tail::Half && kept & 1 == 1),
        1 => false,
        2 => tail != Tail::Exact && !neg,
        _ => tail != Tail::Exact && neg,
    }
}

/// A rounded result before the VR4300 output check.
#[derive(Clone, Copy, Debug)]
struct Packed {
    bits: u64,
    neg: bool,
    inexact: bool,
    overflow: bool,
    tiny: bool,
}

/// Rounds the nonzero value `(sig + sticky) * 2^e` to format `f` by `rm`.
fn round_pack(f: Fmt, neg: bool, sig: u128, e: i32, sticky: bool, rm: u32) -> Packed {
    debug_assert!(sig != 0);
    let width = 128 - sig.leading_zeros() as i32;
    let top = e + width - 1;
    let emin = 1 - f.bias();
    let quantum = top.max(emin) - f.frac as i32;
    let shift = quantum - e;
    let (kept, tail) = if shift <= 0 {
        (
            sig << (-shift) as u32,
            if sticky { Tail::Below } else { Tail::Exact },
        )
    } else {
        shift_right(sig, shift as u32, sticky)
    };
    let mut kept = kept + u128::from(rounds_up(kept, tail, neg, rm));
    let mut quantum = quantum;
    if kept >> (f.frac + 1) != 0 {
        kept >>= 1;
        quantum += 1;
    }
    let sign = f.zero(neg);
    let inexact = tail != Tail::Exact;
    if kept < 1 << f.frac {
        // Zero or subnormal after rounding.
        return Packed {
            bits: sign | kept as u64,
            neg,
            inexact,
            overflow: false,
            tiny: true,
        };
    }
    let biased = quantum + f.frac as i32 + f.bias();
    if biased as i64 >= f.exp_max() as i64 {
        let max_finite = (f.exp_max() - 1) << f.frac | f.frac_mask();
        let to_inf = match rm {
            0 => true,
            1 => false,
            2 => !neg,
            _ => neg,
        };
        return Packed {
            bits: sign | if to_inf { f.inf(false) } else { max_finite },
            neg,
            inexact: true,
            overflow: true,
            tiny: false,
        };
    }
    Packed {
        bits: sign | (biased as u64) << f.frac | (kept as u64 & f.frac_mask()),
        neg,
        inexact,
        overflow: false,
        tiny: false,
    }
}

/// `sig >> shift` on `u64`, for single-precision fast paths.
#[inline]
fn shift_right_u64(sig: u64, shift: u32, sticky: bool) -> (u64, Tail) {
    if shift == 0 {
        return (sig, if sticky { Tail::Below } else { Tail::Exact });
    }
    if shift >= 64 {
        if shift == 64 {
            let half = 1u64 << 63;
            let tail = if sig == 0 && !sticky {
                Tail::Exact
            } else if sig < half {
                Tail::Below
            } else if sig == half {
                if sticky { Tail::Above } else { Tail::Half }
            } else {
                Tail::Above
            };
            return (0, tail);
        }
        let any = sig != 0 || sticky;
        return (0, if any { Tail::Below } else { Tail::Exact });
    }
    let kept = sig >> shift;
    let mask = (1u64 << shift) - 1;
    let rem = sig & mask;
    let half = 1u64 << (shift - 1);
    let tail = if rem == 0 && !sticky {
        Tail::Exact
    } else if rem < half {
        Tail::Below
    } else if rem == half {
        if sticky { Tail::Above } else { Tail::Half }
    } else {
        Tail::Above
    };
    (kept, tail)
}

#[inline]
fn rounds_up_u64(kept: u64, tail: Tail, neg: bool, rm: u32) -> bool {
    match rm {
        0 => tail == Tail::Above || (tail == Tail::Half && kept & 1 == 1),
        1 => false,
        2 => tail != Tail::Exact && !neg,
        _ => tail != Tail::Exact && neg,
    }
}

/// Shift `sig` right by `shift` (`0 < shift < 64`) and round in one step without `Tail` branching.
#[inline(always)]
fn shift_round_u64_inner(sig: u64, shift: u32, sticky: bool, neg: bool, rm: u32) -> (u64, bool) {
    let kept = sig >> shift;
    let rem = sig & ((1u64 << shift) - 1);
    let inexact = rem != 0 || sticky;
    let up = if rm == 0 {
        let half = 1u64 << (shift - 1);
        rem + u64::from(sticky || (kept & 1) != 0) > half
    } else if rm == 1 {
        false
    } else if rm == 2 {
        inexact && !neg
    } else {
        inexact && neg
    };
    (kept + u64::from(up), inexact)
}

/// Pure-u64 equivalent of `round_pack` for `SINGLE` (`frac = 23`, `bias = 127`).
#[inline]
fn round_pack_s(neg: bool, sig: u64, e: i32, sticky: bool, rm: u32) -> Packed {
    debug_assert!(sig != 0);
    let width = 64 - sig.leading_zeros() as i32;
    let top = e + width - 1;
    let mut quantum = top.max(-126) - 23;
    let shift = quantum - e;
    let (mut kept, inexact) = if shift > 0 && shift < 64 {
        shift_round_u64_inner(sig, shift as u32, sticky, neg, rm)
    } else {
        let (k, tail) = if shift <= 0 {
            (
                sig << (-shift) as u32,
                if sticky { Tail::Below } else { Tail::Exact },
            )
        } else {
            shift_right_u64(sig, shift as u32, sticky)
        };
        (k + u64::from(rounds_up_u64(k, tail, neg, rm)), tail != Tail::Exact)
    };
    if (kept >> 24) != 0 {
        kept >>= 1;
        quantum += 1;
    }
    let sign = if neg { 1u64 << 31 } else { 0 };
    if kept < (1u64 << 23) {
        return Packed {
            bits: sign | kept,
            neg,
            inexact,
            overflow: false,
            tiny: true,
        };
    }
    let biased = quantum + 150;
    if biased >= 255 {
        let to_inf = match rm {
            0 => true,
            1 => false,
            2 => !neg,
            _ => neg,
        };
        return Packed {
            bits: sign | if to_inf { 0x7F80_0000 } else { 0x7F7F_FFFF },
            neg,
            inexact: true,
            overflow: true,
            tiny: false,
        };
    }
    Packed {
        bits: sign | ((biased as u64) << 23) | (kept & 0x7F_FFFF),
        neg,
        inexact,
        overflow: false,
        tiny: false,
    }
}

const FAST_S_SLOW: u64 = 1u64 << 33;

/// Zero-`sret` pure 32-bit integer single-precision fast add for normal operands.
/// Uses 30-bit (`<< 6`) sticky-jammed alignment so all 4 rounding modes and all exponent
/// differences run in 32-bit integer arithmetic with zero `u64` shifts or `clz`.
/// Returns `bits | (inexact << 32)` for normal non-tiny/non-overflow results, or `FAST_S_SLOW`.
#[inline(always)]
fn add_s_fast_exp(mut x: u32, mut y: u32, mut ea: i32, mut eb: i32, rm: u32) -> u64 {
    if ea < eb {
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut ea, &mut eb);
    }
    let d = (ea - eb) as u32;
    let ma = ((x & 0x7F_FFFF) | 0x80_0000) << 6;
    let mb = ((y & 0x7F_FFFF) | 0x80_0000) << 6;
    let mb_al = if d == 0 {
        mb
    } else if d < 30 {
        let sticky = u32::from((mb << (32 - d)) != 0);
        (mb >> d) | sticky
    } else {
        1u32
    };
    let (sign, biased, norm) = if ((x ^ y) >> 31) == 0 {
        let sum = ma + mb_al;
        let carry = sum >> 30;
        let biased = ea + carry as i32;
        if biased > 253 {
            return FAST_S_SLOW;
        }
        let norm = (sum >> carry) | (sum & carry);
        (x & 0x8000_0000, biased, norm)
    } else {
        let (sign, diff) = if ma == mb_al {
            return if rm == 3 { 0x8000_0000 } else { 0 };
        } else if ma > mb_al {
            (x & 0x8000_0000, ma - mb_al)
        } else {
            (y & 0x8000_0000, mb_al - ma)
        };
        let lz = diff.leading_zeros() as i32 - 2;
        let biased = ea - lz;
        if (biased - 1) as u32 > 252 {
            return FAST_S_SLOW;
        }
        (sign, biased, diff << (lz as u32))
    };
    let k = norm >> 6;
    let rem = norm & 0x3F;
    let inexact = rem != 0;
    let up = if rm == 0 {
        rem + (k & 1) > 0x20
    } else {
        inexact && ((rm == 2 && sign == 0) || (rm == 3 && sign != 0))
    };
    let kept = k + u32::from(up);
    let bits = sign | ((((biased - 1) as u32) << 23) + kept);
    u64::from(bits) | (u64::from(inexact) << 32)
}

/// Zero-`sret` single-precision integer-only fast multiply for normal operands.
/// Returns `bits | (inexact << 32)` for normal non-tiny/non-overflow results, or `FAST_S_SLOW`.
#[inline(always)]
fn mul_s_fast_exp(x: u32, y: u32, ex: i32, ey: i32, rm: u32) -> u64 {
    let ma = u64::from((x & 0x7F_FFFF) | 0x80_0000);
    let mb = u64::from((y & 0x7F_FFFF) | 0x80_0000);
    let prod = ma * mb;
    let top48 = (prod >> 47) as u32;
    let biased = ex + ey - 127 + top48 as i32;
    if (biased - 1) as u32 > 252 {
        return FAST_S_SLOW;
    }
    let norm = prod << (top48 ^ 1);
    let sign_u32 = (x ^ y) & 0x8000_0000;
    let k = (norm >> 24) as u32;
    let rem = (norm as u32) & 0xFF_FFFF;
    let inexact = rem != 0;
    let up = if rm == 0 {
        rem + (k & 1) > 0x80_0000
    } else {
        inexact && ((rm == 2 && sign_u32 == 0) || (rm == 3 && sign_u32 != 0))
    };
    let kept = k + u32::from(up);
    let bits = sign_u32 | ((((biased - 1) as u32) << 23) + kept);
    u64::from(bits) | (u64::from(inexact) << 32)
}

#[inline(never)]
fn div_s_fast(x: u32, y: u32, rm: u32) -> u64 {
    let ma = u64::from((x & 0x7F_FFFF) | 0x80_0000);
    let mb = u64::from((y & 0x7F_FFFF) | 0x80_0000);
    let lt = ma < mb;
    let biased = ((x >> 23) & 0xFF) as i32 - ((y >> 23) & 0xFF) as i32 + 127 - i32::from(lt);
    if (biased - 1) as u32 > 252 {
        return FAST_S_SLOW;
    }
    let num = ma << (24 + u32::from(lt));
    let q = num / mb;
    let r = num - q * mb;
    let k = (q >> 1) as u32;
    let half = (q & 1) != 0;
    let sticky = r != 0;
    let inexact = half | sticky;
    let sign_u32 = (x ^ y) & 0x8000_0000;
    let up = if rm == 0 {
        half & (sticky | ((k & 1) != 0))
    } else {
        inexact && ((rm == 2 && sign_u32 == 0) || (rm == 3 && sign_u32 != 0))
    };
    let kept = k + u32::from(up);
    let bits = sign_u32 | ((((biased - 1) as u32) << 23) + kept);
    u64::from(bits) | (u64::from(inexact) << 32)
}

#[cold]
#[inline(never)]
fn add_s_normal(x: u32, y: u32, rm: u32) -> Val {
    let mut sa = (x >> 31) != 0;
    let mut ma = u64::from((x & 0x7F_FFFF) | 0x80_0000);
    let mut ea = ((x >> 23) & 0xFF) as i32 - 150;
    let mut sb = (y >> 31) != 0;
    let mut mb = u64::from((y & 0x7F_FFFF) | 0x80_0000);
    let mut eb = ((y >> 23) & 0xFF) as i32 - 150;
    if ea < eb {
        std::mem::swap(&mut sa, &mut sb);
        std::mem::swap(&mut ma, &mut mb);
        std::mem::swap(&mut ea, &mut eb);
    }
    let d = (ea - eb) as u32;
    if d > 30 {
        let big = ma << 3;
        let sig = if sa == sb { big } else { big - 1 };
        return Val::Rounded(round_pack_s(sa, sig, ea - 3, true, rm));
    }
    let big = ma << d;
    let (res_neg, sig) = if sa == sb {
        (sa, big + mb)
    } else if big == mb {
        return Val::Exact(if rm == 3 { 0x8000_0000 } else { 0 });
    } else if big > mb {
        (sa, big - mb)
    } else {
        (sb, mb - big)
    };
    let width = 64 - sig.leading_zeros() as i32;
    let top = eb + width - 1;
    // Fast normal range: top in [-126, 126] cannot be tiny and cannot overflow even after +1 carry.
    if (top + 126) as u32 <= 252 {
        let sign = if res_neg { 1u64 << 31 } else { 0 };
        let shift = width - 24;
        if shift <= 0 {
            let kept = sig << (-shift) as u32;
            let biased = (top + 127) as u64;
            return Val::Exact(sign | (biased << 23) | (kept & 0x7F_FFFF));
        }
        let (mut kept, inexact) = shift_round_u64_inner(sig, shift as u32, false, res_neg, rm);
        let mut biased = top + 127;
        if (kept >> 24) != 0 {
            kept >>= 1;
            biased += 1;
        }
        return Val::Rounded(Packed {
            bits: sign | ((biased as u64) << 23) | (kept & 0x7F_FFFF),
            neg: res_neg,
            inexact,
            overflow: false,
            tiny: false,
        });
    }
    Val::Rounded(round_pack_s(res_neg, sig, eb, false, rm))
}

#[cold]
#[inline(never)]
fn mul_s_normal(x: u32, y: u32, rm: u32) -> Val {
    let neg = ((x ^ y) >> 31) != 0;
    let ma = u64::from((x & 0x7F_FFFF) | 0x80_0000);
    let mb = u64::from((y & 0x7F_FFFF) | 0x80_0000);
    let ex = ((x >> 23) & 0xFF) as i32;
    let ey = ((y >> 23) & 0xFF) as i32;
    let prod = ma * mb;
    let top48 = (prod >> 47) as u32;
    let mut biased = ex + ey - 127 + top48 as i32;
    if biased >= 1 && biased <= 253 {
        let (mut kept, inexact) = shift_round_u64_inner(prod, 23 + top48, false, neg, rm);
        if (kept >> 24) != 0 {
            kept >>= 1;
            biased += 1;
        }
        let sign = u64::from((x ^ y) & 0x8000_0000);
        return Val::Rounded(Packed {
            bits: sign | ((biased as u64) << 23) | (kept & 0x7F_FFFF),
            neg,
            inexact,
            overflow: false,
            tiny: false,
        });
    }
    Val::Rounded(round_pack_s(neg, prod, ex + ey - 300, false, rm))
}

#[inline(never)]
fn div_s_normal(x: u32, y: u32, rm: u32) -> Val {
    let neg = ((x ^ y) >> 31) != 0;
    let ma = u64::from((x & 0x7F_FFFF) | 0x80_0000);
    let ea = ((x >> 23) & 0xFF) as i32 - 150;
    let mb = u64::from((y & 0x7F_FFFF) | 0x80_0000);
    let eb = ((y >> 23) & 0xFF) as i32 - 150;
    let num = ma << 32;
    let q = num / mb;
    let r = num - q * mb;
    Val::Rounded(round_pack_s(neg, q, ea - eb - 32, r != 0, rm))
}

/// Zero-`sret` exact integer `SQRT.S` for positive normal singles (`ex in 1..=254`).
/// Always produces a normal single (`res_ex in 64..=190`, never overflows or underflows).
/// Returns `bits | (inexact << 32)`.
#[inline(never)]
fn sqrt_s_fast(x: u32, rm: u32) -> u64 {
    let m = u64::from((x & 0x7F_FFFF) | 0x80_0000);
    let e = ((x >> 23) & 0xFF) as i32 - 127;
    let n = if (e & 1) == 0 { m << 25 } else { m << 26 };
    let root = n.isqrt();
    let rem = n - root * root;
    let guard = (root & 1) != 0;
    let inexact = guard || (rem != 0);
    // When `guard` is 1, `rem` cannot be 0 (since `n` is even, an exact square root must be even),
    // so `guard == 1` is strictly > 0.5 ULP and `guard == 0` is strictly < 0.5 ULP.
    let up = match rm {
        0 => guard,
        2 => inexact,
        _ => false,
    };
    let k = (root >> 1) as u32 + u32::from(up);
    let biased = ((e >> 1) + 127) as u32;
    let bits = ((biased - 1) << 23) + k;
    u64::from(bits) | (u64::from(inexact) << 32)
}

/// Pure-u64 equivalent of `round_pack` for `DOUBLE` (`frac = 52`, `bias = 1023`).
#[inline]
fn round_pack_d(neg: bool, sig: u64, e: i32, sticky: bool, rm: u32) -> Packed {
    debug_assert!(sig != 0);
    let width = 64 - sig.leading_zeros() as i32;
    let top = e + width - 1;
    let mut quantum = top.max(-1022) - 52;
    let shift = quantum - e;
    let (mut kept, inexact) = if shift > 0 && shift < 64 {
        shift_round_u64_inner(sig, shift as u32, sticky, neg, rm)
    } else {
        let (k, tail) = if shift <= 0 {
            (
                sig << (-shift) as u32,
                if sticky { Tail::Below } else { Tail::Exact },
            )
        } else {
            shift_right_u64(sig, shift as u32, sticky)
        };
        (k + u64::from(rounds_up_u64(k, tail, neg, rm)), tail != Tail::Exact)
    };
    if (kept >> 53) != 0 {
        kept >>= 1;
        quantum += 1;
    }
    let sign = if neg { 1u64 << 63 } else { 0 };
    if kept < (1u64 << 52) {
        return Packed {
            bits: sign | kept,
            neg,
            inexact,
            overflow: false,
            tiny: true,
        };
    }
    let biased = quantum + 1075;
    if biased >= 2047 {
        let to_inf = match rm {
            0 => true,
            1 => false,
            2 => !neg,
            _ => neg,
        };
        return Packed {
            bits: sign
                | if to_inf {
                    0x7FF0_0000_0000_0000
                } else {
                    0x7FEF_FFFF_FFFF_FFFF
                },
            neg,
            inexact: true,
            overflow: true,
            tiny: false,
        };
    }
    Packed {
        bits: sign | ((biased as u64) << 52) | (kept & 0xF_FFFF_FFFF_FFFF),
        neg,
        inexact,
        overflow: false,
        tiny: false,
    }
}

/// Pure 64-bit integer double-precision fast add for normal operands (ZERO host FP).
/// Uses 59-bit (`<< 6`) sticky-jammed alignment matching `add_s_fast`.
/// Returns `Some((bits, inexact))` for normal non-tiny/non-overflow results, or `None`.
#[inline]
fn add_d_fast(mut x: u64, mut y: u64, rm: u32) -> Option<(u64, bool)> {
    let mut ea = ((x >> 52) & 0x7FF) as i32;
    let mut eb = ((y >> 52) & 0x7FF) as i32;
    if ea < eb {
        std::mem::swap(&mut x, &mut y);
        std::mem::swap(&mut ea, &mut eb);
    }
    let d = (ea - eb) as u32;
    let ma = ((x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52)) << 6;
    let mb = ((y & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52)) << 6;
    let mb_al = if d == 0 {
        mb
    } else if d < 59 {
        let sticky = u64::from((mb << (64 - d)) != 0);
        (mb >> d) | sticky
    } else {
        1u64
    };
    let (sign, biased, norm) = if ((x ^ y) as i64) >= 0 {
        let sum = ma + mb_al;
        let carry = (sum >> 59) as u32;
        let biased = ea + carry as i32;
        if biased > 2045 {
            return None;
        }
        let norm = (sum >> carry) | (sum & u64::from(carry));
        (x & 0x8000_0000_0000_0000, biased, norm)
    } else {
        let (sign, diff) = if ma == mb_al {
            return Some((if rm == 3 { 0x8000_0000_0000_0000 } else { 0 }, false));
        } else if ma > mb_al {
            (x & 0x8000_0000_0000_0000, ma - mb_al)
        } else {
            (y & 0x8000_0000_0000_0000, mb_al - ma)
        };
        let lz = diff.leading_zeros() as i32 - 5;
        let biased = ea - lz;
        if (biased - 1) as u32 > 2044 {
            return None;
        }
        (sign, biased, diff << (lz as u32))
    };
    let k = norm >> 6;
    let rem = (norm as u32) & 0x3F;
    let inexact = rem != 0;
    let up = if rm == 0 {
        rem + ((k as u32) & 1) > 0x20
    } else {
        inexact && ((rm == 2 && sign == 0) || (rm == 3 && sign != 0))
    };
    let bits = sign | ((((biased - 1) as u64) << 52) + k + u64::from(up));
    Some((bits, inexact))
}

/// Pure 64-bit integer double-precision fast multiply for normal operands (ZERO host FP).
/// Uses 2x2 32-bit partial products matching the Wasm JIT `FN_FPU_MUL_D` helper.
#[inline]
fn mul_d_fast(x: u64, y: u64, rm: u32) -> Option<(u64, bool)> {
    let ma = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let mb = (y & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let ex = ((x >> 52) & 0x7FF) as i32;
    let ey = ((y >> 52) & 0x7FF) as i32;
    let a_lo = ma & 0xFFFF_FFFF;
    let a_hi = ma >> 32;
    let b_lo = mb & 0xFFFF_FFFF;
    let b_hi = mb >> 32;
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 32) + (p1 & 0xFFFF_FFFF) + (p2 & 0xFFFF_FFFF);
    let prod_lo = (p0 & 0xFFFF_FFFF) | (mid << 32);
    let prod_hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    let top106 = (prod_hi >> 41) as u32;
    let biased = ex + ey - 1023 + top106 as i32;
    if (biased - 1) as u32 > 2044 {
        return None;
    }
    let sh = 52 + top106;
    let rsh = 12 - top106;
    let k = (prod_hi << rsh) | (prod_lo >> sh);
    let rem_s = prod_lo << rsh;
    let inexact = rem_s != 0;
    let sign = (x ^ y) & 0x8000_0000_0000_0000;
    let up = if rm == 0 {
        rem_s > 0x8000_0000_0000_0000
            || (rem_s == 0x8000_0000_0000_0000 && (k & 1) != 0)
    } else {
        inexact && ((rm == 2 && sign == 0) || (rm == 3 && sign != 0))
    };
    let bits = sign | ((((biased - 1) as u64) << 52) + k + u64::from(up));
    Some((bits, inexact))
}

/// Pure 64-bit integer double-precision fast divide for normal operands (ZERO host FP,
/// zero `u128` libcalls). Computes the exact 54-bit quotient + sticky remainder in two
/// 64-bit divisions (`27 + 26 = 53` quotient bits after the leading `1`).
#[inline]
fn div_d_fast(x: u64, y: u64, rm: u32) -> Option<(u64, bool)> {
    let ma = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let mb = (y & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let lt = u32::from(ma < mb);
    let ex = ((x >> 52) & 0x7FF) as i32;
    let ey = ((y >> 52) & 0x7FF) as i32;
    let biased = ex - ey + 1023 - lt as i32;
    if (biased - 1) as u32 > 2044 {
        return None;
    }
    let mut r = (ma << lt) - mb;
    let mb_hi = (mb >> 21) + 1;
    let mut q_hi = (r << 6) / mb_hi;
    r = (r << 27).wrapping_sub(q_hi.wrapping_mul(mb));
    if r >= mb {
        r -= mb;
        q_hi += 1;
    }
    let mut q_lo = (r << 5) / mb_hi;
    r = (r << 26).wrapping_sub(q_lo.wrapping_mul(mb));
    if r >= mb {
        r -= mb;
        q_lo += 1;
    }
    let q = (1u64 << 53) | (q_hi << 26) | q_lo;
    let k = q >> 1;
    let half = (q & 1) != 0;
    let sticky = r != 0;
    let inexact = half | sticky;
    let sign = (x ^ y) & 0x8000_0000_0000_0000;
    let up = if rm == 0 {
        half & (sticky | ((k & 1) != 0))
    } else {
        inexact && ((rm == 2 && sign == 0) || (rm == 3 && sign != 0))
    };
    let bits = sign | ((((biased - 1) as u64) << 52) + k + u64::from(up));
    Some((bits, inexact))
}

#[inline]
fn add_d_normal(x: u64, y: u64, rm: u32) -> Val {
    let mut sa = (x >> 63) != 0;
    let mut ma = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let mut ea = ((x >> 52) & 0x7FF) as i32 - 1075;
    let mut sb = (y >> 63) != 0;
    let mut mb = (y & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let mut eb = ((y >> 52) & 0x7FF) as i32 - 1075;
    if ea < eb {
        std::mem::swap(&mut sa, &mut sb);
        std::mem::swap(&mut ma, &mut mb);
        std::mem::swap(&mut ea, &mut eb);
    }
    let d = (ea - eb) as u32;
    if d <= 10 {
        let (big, small) = (ma << d, mb);
        if sa == sb {
            Val::Rounded(round_pack_d(sa, big + small, eb, false, rm))
        } else if big == small {
            Val::Exact(if rm == 3 { 0x8000_0000_0000_0000 } else { 0 })
        } else if big > small {
            Val::Rounded(round_pack_d(sa, big - small, eb, false, rm))
        } else {
            Val::Rounded(round_pack_d(sb, small - big, eb, false, rm))
        }
    } else if d > 56 {
        let big = ma << 3;
        let sig = if sa == sb { big } else { big - 1 };
        Val::Rounded(round_pack_d(sa, sig, ea - 3, true, rm))
    } else {
        let big = ma << 3;
        let s = d - 3;
        let small = mb >> s;
        let rem = mb & ((1u64 << s) - 1);
        if sa == sb {
            Val::Rounded(round_pack_d(sa, big + small, ea - 3, rem != 0, rm))
        } else if rem == 0 {
            Val::Rounded(round_pack_d(sa, big - small, ea - 3, false, rm))
        } else {
            Val::Rounded(round_pack_d(sa, big - small - 1, ea - 3, true, rm))
        }
    }
}

#[inline]
fn mul_d_normal(x: u64, y: u64, rm: u32) -> Val {
    let neg = ((x ^ y) >> 63) != 0;
    let ma = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let ea = ((x >> 52) & 0x7FF) as i32 - 1075;
    let mb = (y & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let eb = ((y >> 52) & 0x7FF) as i32 - 1075;
    let prod = u128::from(ma) * u128::from(mb);
    let sig = (prod >> 50) as u64;
    let sticky = (prod as u64 & ((1u64 << 50) - 1)) != 0;
    Val::Rounded(round_pack_d(neg, sig, ea + eb + 50, sticky, rm))
}

#[inline(never)]
fn div_d_normal(x: u64, y: u64, rm: u32) -> Val {
    let neg = ((x ^ y) >> 63) != 0;
    let ma = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let ea = ((x >> 52) & 0x7FF) as i32 - 1075;
    let mb = (y & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let eb = ((y >> 52) & 0x7FF) as i32 - 1075;
    let num = u128::from(ma) << 56;
    let den = u128::from(mb);
    let q = (num / den) as u64;
    let rem = num % den;
    Val::Rounded(round_pack_d(neg, q, ea - eb - 56, rem != 0, rm))
}

#[inline(never)]
fn sqrt_d_normal(x: u64, rm: u32) -> Val {
    let ma = (x & 0xF_FFFF_FFFF_FFFF) | (1u64 << 52);
    let e_unb = ((x >> 52) & 0x7FF) as i32 - 1023;
    let odd = (e_unb & 1) as u32;
    let rad = u128::from(ma) << (58 + odd);
    let root = rad.isqrt();
    let sticky = (root * root) != rad;
    let quantum = ((e_unb - odd as i32) >> 1) - 55;
    Val::Rounded(round_pack_d(false, root as u64, quantum, sticky, rm))
}

/// The VR4300 output check: denormal results, overflow and inexact.
fn finish(env: Env, f: Fmt, p: Packed, cause: &mut u32) -> u64 {
    if p.tiny {
        if !env.flush || env.enables & (EXC_UNDERFLOW | EXC_INEXACT) != 0 {
            *cause |= EXC_UNIMPLEMENTED;
            return p.bits;
        }
        *cause |= EXC_UNDERFLOW | EXC_INEXACT;
        let min_normal = 1u64 << f.frac;
        return match (env.rm, p.neg) {
            (2, false) => min_normal,
            (3, true) => f.sign() | min_normal,
            _ => f.zero(p.neg),
        };
    }
    if p.overflow {
        *cause |= EXC_OVERFLOW | EXC_INEXACT;
    } else if p.inexact {
        *cause |= EXC_INEXACT;
    }
    p.bits
}

/// Operand checks in order; stops at the first operand that traps.
/// Returns the cause and whether a quiet NaN was seen.
fn check_inputs(env: Env, f: Fmt, ops: &[u64]) -> (u32, bool) {
    let mut cause = 0;
    let mut nan = false;
    for &x in ops {
        match f.classify(x) {
            Class::Subnormal | Class::SNaN => cause |= EXC_UNIMPLEMENTED,
            Class::QNaN => {
                cause |= EXC_INVALID;
                nan = true;
            }
            _ => {}
        }
        if env.traps(cause) {
            break;
        }
    }
    (cause, nan)
}

/// An arithmetic value before the output check.
enum Val {
    Exact(u64),
    Invalid,
    DivZero(u64),
    Rounded(Packed),
}

fn arith(env: Env, f: Fmt, op: Arith, x: u64, y: u64) -> (u32, Option<u64>) {
    let binary = matches!(op, Arith::Add | Arith::Sub | Arith::Mul | Arith::Div);
    let operands = [x, y];
    let (mut cause, nan) = check_inputs(env, f, &operands[..if binary { 2 } else { 1 }]);
    if env.traps(cause) {
        return (cause, None);
    }
    if nan {
        return (cause, Some(f.qnan()));
    }
    let val = match op {
        Arith::Add => add(f, x, y, env.rm),
        Arith::Sub => add(f, x, y ^ f.sign(), env.rm),
        Arith::Mul => mul(f, x, y, env.rm),
        Arith::Div => div(f, x, y, env.rm),
        Arith::Sqrt => sqrt(f, x, env.rm),
        Arith::Abs => Val::Exact(x & !f.sign()),
        Arith::Neg => Val::Exact(x ^ f.sign()),
    };
    let bits = match val {
        Val::Exact(bits) => bits,
        Val::Invalid => {
            cause |= EXC_INVALID;
            f.qnan()
        }
        Val::DivZero(bits) => {
            cause |= EXC_DIV_ZERO;
            bits
        }
        Val::Rounded(p) => finish(env, f, p, &mut cause),
    };
    (cause, Some(bits))
}

fn add(f: Fmt, x: u64, y: u64, rm: u32) -> Val {
    let (sx, sy) = (f.is_neg(x), f.is_neg(y));
    match (f.classify(x), f.classify(y)) {
        (Class::Inf, Class::Inf) => {
            if sx == sy {
                Val::Exact(x)
            } else {
                Val::Invalid
            }
        }
        (Class::Inf, _) => Val::Exact(x),
        (_, Class::Inf) => Val::Exact(y),
        (Class::Zero, Class::Zero) => Val::Exact(f.zero(if sx == sy { sx } else { rm == 3 })),
        (Class::Zero, _) => Val::Exact(y),
        (_, Class::Zero) => Val::Exact(x),
        _ => {
            let (mut a, mut b) = (f.unpack(x), f.unpack(y));
            if a.2 < b.2 {
                std::mem::swap(&mut a, &mut b);
            }
            let ((sa, ma, ea), (sb, mb, eb)) = (a, b);
            let d = (ea - eb) as u32;
            if d > 70 {
                // b is below every bit that can matter: a sticky epsilon.
                let big = ma << 3;
                let sig = if sa == sb { big } else { big - 1 };
                return Val::Rounded(round_pack(f, sa, sig, ea - 3, true, rm));
            }
            let (big, small) = (ma << d, mb);
            if sa == sb {
                Val::Rounded(round_pack(f, sa, big + small, eb, false, rm))
            } else if big == small {
                Val::Exact(f.zero(rm == 3))
            } else if big > small {
                Val::Rounded(round_pack(f, sa, big - small, eb, false, rm))
            } else {
                Val::Rounded(round_pack(f, sb, small - big, eb, false, rm))
            }
        }
    }
}

fn mul(f: Fmt, x: u64, y: u64, rm: u32) -> Val {
    let neg = f.is_neg(x) != f.is_neg(y);
    match (f.classify(x), f.classify(y)) {
        (Class::Inf, Class::Zero) | (Class::Zero, Class::Inf) => Val::Invalid,
        (Class::Inf, _) | (_, Class::Inf) => Val::Exact(f.inf(neg)),
        (Class::Zero, _) | (_, Class::Zero) => Val::Exact(f.zero(neg)),
        _ => {
            let ((_, ma, ea), (_, mb, eb)) = (f.unpack(x), f.unpack(y));
            Val::Rounded(round_pack(f, neg, ma * mb, ea + eb, false, rm))
        }
    }
}

fn div(f: Fmt, x: u64, y: u64, rm: u32) -> Val {
    let neg = f.is_neg(x) != f.is_neg(y);
    match (f.classify(x), f.classify(y)) {
        (Class::Inf, Class::Inf) | (Class::Zero, Class::Zero) => Val::Invalid,
        (Class::Inf, _) => Val::Exact(f.inf(neg)),
        (_, Class::Inf) | (Class::Zero, _) => Val::Exact(f.zero(neg)),
        (_, Class::Zero) => Val::DivZero(f.inf(neg)),
        _ => {
            let ((_, ma, ea), (_, mb, eb)) = (f.unpack(x), f.unpack(y));
            // ma < 2^53, so ma << 74 < 2^127; the quotient keeps > 70 bits.
            let num = ma << 74;
            let (q, r) = (num / mb, num % mb);
            Val::Rounded(round_pack(f, neg, q, ea - eb - 74, r != 0, rm))
        }
    }
}

fn sqrt(f: Fmt, x: u64, rm: u32) -> Val {
    match f.classify(x) {
        Class::Zero => Val::Exact(x),
        _ if f.is_neg(x) => Val::Invalid,
        Class::Inf => Val::Exact(x),
        _ => {
            let (_, mut m, mut e) = f.unpack(x);
            if e.rem_euclid(2) != 0 {
                m <<= 1;
                e -= 1;
            }
            // m < 2^54, so m << 72 < 2^126; the root keeps > 60 bits.
            let n = m << 72;
            let r = isqrt(n);
            Val::Rounded(round_pack(f, false, r, (e - 72) / 2, r * r != n, rm))
        }
    }
}

/// Floor of the square root, digit by digit.
fn isqrt(n: u128) -> u128 {
    let mut x = n;
    let mut root = 0u128;
    let mut bit = 1u128 << 126;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= root + bit {
            x -= root + bit;
            root = (root >> 1) + bit;
        } else {
            root >>= 1;
        }
        bit >>= 2;
    }
    root
}

fn float_to_float(env: Env, src: Fmt, dst: Fmt, x: u64) -> (u32, Option<u64>) {
    let (mut cause, nan) = check_inputs(env, src, &[x]);
    if env.traps(cause) {
        return (cause, None);
    }
    if nan {
        return (cause, Some(dst.qnan()));
    }
    let neg = src.is_neg(x);
    let bits = match src.classify(x) {
        Class::Zero => dst.zero(neg),
        Class::Inf => dst.inf(neg),
        _ => {
            let (_, m, e) = src.unpack(x);
            finish(env, dst, round_pack(dst, neg, m, e, false, env.rm), &mut cause)
        }
    };
    (cause, Some(bits))
}

fn int_to_float(env: Env, value: i64, long: bool, dst: Fmt) -> (u32, Option<u64>) {
    const LIMIT: i64 = 1 << 55;
    if long && !(-LIMIT..LIMIT).contains(&value) {
        return (EXC_UNIMPLEMENTED, None);
    }
    if value == 0 {
        return (0, Some(0));
    }
    let mut cause = 0;
    let mag = u128::from(value.unsigned_abs());
    let p = round_pack(dst, value < 0, mag, 0, false, env.rm);
    let bits = finish(env, dst, p, &mut cause);
    (cause, Some(bits))
}

fn to_int(f: Fmt, x: u64, rm: u32, long: bool) -> (u32, Option<u64>) {
    let neg = f.is_neg(x);
    let (mag, inexact) = match f.classify(x) {
        Class::Zero => (0u128, false),
        Class::Normal => {
            let (_, m, e) = f.unpack(x);
            if e >= 0 {
                if e > 62 {
                    return (EXC_UNIMPLEMENTED, None);
                }
                (m << e as u32, false)
            } else {
                let (kept, tail) = shift_right(m, (-e) as u32, false);
                (
                    kept + u128::from(rounds_up(kept, tail, neg, rm)),
                    tail != Tail::Exact,
                )
            }
        }
        _ => return (EXC_UNIMPLEMENTED, None),
    };
    let fits = if long {
        mag < 1 << 53
    } else if neg {
        mag <= 1 << 31
    } else {
        mag < 1 << 31
    };
    if !fits {
        return (EXC_UNIMPLEMENTED, None);
    }
    let value = if neg { -(mag as i64) } else { mag as i64 };
    let cause = if inexact { EXC_INEXACT } else { 0 };
    (cause, Some(value as u64))
}

fn compare(env: Env, f: Fmt, x: u64, y: u64, cond: u32) -> (u32, Option<bool>) {
    let (cx, cy) = (f.classify(x), f.classify(y));
    let nan = |c| matches!(c, Class::QNaN | Class::SNaN);
    let unordered = nan(cx) || nan(cy);
    let signaling = cx == Class::SNaN || cy == Class::SNaN;
    let cause = if unordered && (cond & 8 != 0 || signaling) {
        EXC_INVALID
    } else {
        0
    };
    if env.traps(cause) {
        return (cause, None);
    }
    if unordered {
        return (cause, Some(cond & 1 != 0));
    }
    let key = |bits: u64| {
        let mag = i128::from(bits & !f.sign());
        if f.is_neg(bits) {
            -mag
        } else {
            mag
        }
    };
    let (kx, ky) = (key(x), key(y));
    let result = (cond & 4 != 0 && kx < ky) || (cond & 2 != 0 && kx == ky);
    (cause, Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u32 = 16;
    const D: u32 = 17;
    const W: u32 = 20;
    const L: u32 = 21;

    const ADD: u32 = 0;
    const SUB: u32 = 1;
    const MUL: u32 = 2;
    const DIV: u32 = 3;
    const SQRT: u32 = 4;
    const ABS: u32 = 5;
    const MOV: u32 = 6;
    const NEG: u32 = 7;
    const CVT_S: u32 = 32;
    const CVT_D: u32 = 33;
    const CVT_W: u32 = 36;
    const CVT_L: u32 = 37;
    const C_EQ: u32 = 50;
    const C_LE: u32 = 62;

    const QNAN_S: u32 = 0x7FBF_FFFF;
    const QNAN_D: u64 = 0x7FF7_FFFF_FFFF_FFFF;
    /// Host `f32::NAN` has the top fraction bit set: signaling on MIPS.
    const SNAN_S: u32 = 0x7FC0_0000;

    fn enc(fmt: u32, ft: usize, fs: usize, fd: usize, funct: u32) -> u32 {
        17 << 26 | fmt << 21 | (ft as u32) << 16 | (fs as u32) << 11 | (fd as u32) << 6 | funct
    }

    fn with_rm(rm: u32) -> Fpu {
        let mut fpu = Fpu::new();
        fpu.ctc1(31, rm);
        fpu
    }

    fn cause(fpu: &Fpu) -> u32 {
        (fpu.fcsr >> 12) & 0x3F
    }

    fn flags(fpu: &Fpu) -> u32 {
        (fpu.fcsr >> 2) & 0x1F
    }

    /// `fd = fs op ft` in single precision (FR=1, f1, f2 -> f3).
    fn op_s(fpu: &mut Fpu, funct: u32, a: u32, b: u32) -> Result<u32, FpuFault> {
        fpu.write_f32(1, a, true);
        fpu.write_f32(2, b, true);
        fpu.exec_op(enc(S, 2, 1, 3, funct), true)?;
        Ok(fpu.read_f32(3, true))
    }

    fn op_d(fpu: &mut Fpu, funct: u32, a: u64, b: u64) -> Result<u64, FpuFault> {
        fpu.write_f64(1, a, true);
        fpu.write_f64(2, b, true);
        fpu.exec_op(enc(D, 2, 1, 3, funct), true)?;
        Ok(fpu.read_f64(3, true))
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A normal single with unbiased exponent in [lo, hi].
        fn f32_in(&mut self, lo: i32, hi: i32) -> u32 {
            let r = self.next();
            let span = (hi - lo + 1) as u64;
            let exp = (lo + (r % span) as i32 + 127) as u32;
            let sign = ((r >> 40) & 1) as u32;
            sign << 31 | exp << 23 | (r >> 9) as u32 & 0x7F_FFFF
        }
        fn f64_in(&mut self, lo: i32, hi: i32) -> u64 {
            let r = self.next();
            let span = (hi - lo + 1) as u64;
            let exp = (lo + (r % span) as i32 + 1023) as u64;
            let sign = self.next() >> 63;
            sign << 63 | exp << 52 | self.next() & 0xF_FFFF_FFFF_FFFF
        }
    }

    fn next_up_f32(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits(if b >> 31 == 0 { b + 1 } else { b - 1 })
    }
    fn next_down_f32(x: f32) -> f32 {
        -next_up_f32(-x)
    }

    /// Rounds `x` to single by `rm`. Correct whenever `x` is the exact value,
    /// or is close enough that it sits on the same side of every single.
    fn round_s(x: f64, rm: u32) -> u32 {
        let r = x as f32;
        let rf = f64::from(r);
        let out = match rm {
            0 => r,
            _ if rf == x => r,
            1 => {
                if (x > 0.0) == (rf > x) {
                    if x > 0.0 {
                        next_down_f32(r)
                    } else {
                        next_up_f32(r)
                    }
                } else {
                    r
                }
            }
            2 => {
                if rf < x {
                    next_up_f32(r)
                } else {
                    r
                }
            }
            _ => {
                if rf > x {
                    next_down_f32(r)
                } else {
                    r
                }
            }
        };
        out.to_bits()
    }

    // ---- Register files ----

    #[test]
    fn fr1_registers_are_flat() {
        let mut fpu = Fpu::new();
        fpu.fpr[5] = 0xAAAA_AAAA_BBBB_BBBB;
        assert_eq!(fpu.read_f32(5, true), 0xBBBB_BBBB);
        fpu.write_f32(5, 0x1234_5678, true);
        assert_eq!(fpu.fpr[5], 0xAAAA_AAAA_1234_5678, "upper half kept");
        fpu.write_f64(5, 0x0102_0304_0506_0708, true);
        assert_eq!(fpu.fpr[5], 0x0102_0304_0506_0708);
        assert_eq!(fpu.read_f64(5, true), 0x0102_0304_0506_0708);
        assert_eq!(fpu.fpr[4], 0);
    }

    #[test]
    fn fr0_registers_pair_up() {
        let mut fpu = Fpu::new();
        fpu.write_f32(6, 0x1111_1111, false);
        fpu.write_f32(7, 0x2222_2222, false);
        assert_eq!(fpu.fpr[6], 0x2222_2222_1111_1111);
        assert_eq!(fpu.fpr[7], 0, "odd FPR untouched in FR=0");
        assert_eq!(fpu.read_f32(6, false), 0x1111_1111);
        assert_eq!(fpu.read_f32(7, false), 0x2222_2222);
        assert_eq!(fpu.read_f64(7, false), 0x2222_2222_1111_1111);
        fpu.write_f64(9, 0xDEAD_BEEF_CAFE_F00D, false);
        assert_eq!(fpu.fpr[8], 0xDEAD_BEEF_CAFE_F00D);
        assert_eq!(fpu.fpr[9], 0);
        // A double built from two singles, then read as one.
        let one = 1.0f64.to_bits();
        fpu.write_f32(2, one as u32, false);
        fpu.write_f32(3, (one >> 32) as u32, false);
        assert_eq!(fpu.read_f64(2, false), one);
    }

    #[test]
    fn moves_between_cpu_and_fpu() {
        let mut fpu = Fpu::new();
        fpu.mtc1(3, 0xFFFF_FFFF_8000_0001, true);
        assert_eq!(fpu.mfc1(3, true), 0xFFFF_FFFF_8000_0001);
        fpu.mtc1(4, 0x7FFF_FFFF, true);
        assert_eq!(fpu.mfc1(4, true), 0x7FFF_FFFF);
        fpu.mtc1(5, 0x8000_0000, false); // high half of f4 in FR=0
        assert_eq!(fpu.fpr[4] >> 32, 0x8000_0000);
        assert_eq!(fpu.mfc1(5, false), 0xFFFF_FFFF_8000_0000);
        fpu.dmtc1(10, 0x0123_4567_89AB_CDEF, true);
        assert_eq!(fpu.dmfc1(10, true), 0x0123_4567_89AB_CDEF);
        fpu.dmtc1(11, 7, false);
        assert_eq!(fpu.fpr[10], 7);
        assert_eq!(fpu.dmfc1(11, false), 7);
    }

    #[test]
    fn control_registers() {
        let mut fpu = Fpu::new();
        assert_eq!(fpu.cfc1(0), FCR0_VR4300);
        assert_eq!(fpu.cfc1(31), 0);
        assert_eq!(fpu.cfc1(5), 0);
        fpu.ctc1(31, 0xFFFF_FFFF);
        assert_eq!(fpu.cfc1(31), 0x0183_FFFF, "reserved bits read as zero");
        assert!(fpu.condition());
        assert!(fpu.exception_pending(), "Cause E set by the write");
        fpu.ctc1(0, 0x1234);
        assert_eq!(fpu.cfc1(0), FCR0_VR4300, "FCR0 is read-only");
        fpu.ctc1(31, FCSR_FS | 3);
        assert_eq!(fpu.cfc1(31), FCSR_FS | 3);
        assert!(!fpu.condition());
        assert!(!fpu.exception_pending());
        // Cause V with V enabled traps; Cause I alone without enable does not.
        fpu.ctc1(31, EXC_INVALID << 12 | EXC_INVALID << 7);
        assert!(fpu.exception_pending());
        fpu.ctc1(31, EXC_INEXACT << 12);
        assert!(!fpu.exception_pending());
    }

    // ---- Arithmetic against the host (round to nearest) ----

    fn check_s_against_host(rng: &mut Rng, lo: i32, hi: i32, rounds: usize) {
        for _ in 0..rounds {
            let (a, b) = (rng.f32_in(lo, hi), rng.f32_in(lo, hi));
            let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
            for (funct, host) in [
                (ADD, fa + fb),
                (SUB, fa - fb),
                (MUL, fa * fb),
                (DIV, fa / fb),
                (SQRT, fa.abs().sqrt()),
            ] {
                let a = if funct == SQRT { a & 0x7FFF_FFFF } else { a };
                let mut fpu = Fpu::new();
                let got = op_s(&mut fpu, funct, a, b);
                let underflow = host.is_subnormal()
                    || (host == 0.0 && matches!(funct, MUL | DIV));
                if underflow {
                    assert_eq!(got, Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED }));
                    assert_eq!(fpu.read_f32(3, true), 0, "dest untouched");
                } else if host.is_infinite() {
                    assert_eq!(got, Ok(host.to_bits()));
                    assert_eq!(flags(&fpu), EXC_OVERFLOW | EXC_INEXACT);
                } else {
                    assert_eq!(got, Ok(host.to_bits()), "funct {funct} {a:08x} {b:08x}");
                }
            }
        }
    }

    #[test]
    fn single_round_nearest_matches_host() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        check_s_against_host(&mut rng, -60, 60, 4000);
        check_s_against_host(&mut rng, -126, 127, 4000);
    }

    #[test]
    fn double_round_nearest_matches_host_and_brackets() {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        for round in 0..6000 {
            let (lo, hi) = if round % 2 == 0 { (-200, 200) } else { (-1022, 1023) };
            let (a, b) = (rng.f64_in(lo, hi), rng.f64_in(lo, hi));
            let (fa, fb) = (f64::from_bits(a), f64::from_bits(b));
            for (funct, host) in [
                (ADD, fa + fb),
                (SUB, fa - fb),
                (MUL, fa * fb),
                (DIV, fa / fb),
                (SQRT, fa.abs().sqrt()),
            ] {
                let a = if funct == SQRT { a & !(1 << 63) } else { a };
                let mut results = [0u64; 4];
                let mut inexact = [false; 4];
                for rm in 0..4 {
                    let mut fpu = with_rm(rm);
                    let got = op_d(&mut fpu, funct, a, b);
                    let underflow = host.is_subnormal()
                        || (host == 0.0 && matches!(funct, MUL | DIV));
                    if underflow {
                        assert_eq!(got, Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED }));
                        results[rm as usize] = u64::MAX;
                        continue;
                    }
                    results[rm as usize] = got.expect("no trap");
                    inexact[rm as usize] = flags(&fpu) & EXC_INEXACT != 0;
                }
                if results[0] == u64::MAX || host.is_infinite() {
                    continue;
                }
                assert_eq!(results[0], host.to_bits(), "funct {funct} {a:016x} {b:016x}");
                let [rn, rz, rp, rm] = results.map(f64::from_bits);
                assert!(rm <= rn && rn <= rp);
                if rp == rm {
                    assert!(inexact.iter().all(|&i| !i));
                } else {
                    assert!(inexact.iter().all(|&i| i));
                    assert_eq!(rp.to_bits(), next_up_f64(rm).to_bits());
                }
                assert_eq!(rz, if rn > 0.0 { rm } else { rp });
            }
        }
    }

    fn next_up_f64(x: f64) -> f64 {
        let b = x.to_bits();
        f64::from_bits(if b >> 63 == 0 { b + 1 } else { b - 1 })
    }

    // ---- Directed rounding ----

    #[test]
    fn single_directed_rounding_matches_exact_oracle() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        for _ in 0..4000 {
            // Exponents within 14 of each other: f64 holds every sum exactly,
            // every product exactly, and a quotient or root close enough.
            let (a, b) = (rng.f32_in(-14, 14), rng.f32_in(-14, 14));
            let (fa, fb) = (f64::from(f32::from_bits(a)), f64::from(f32::from_bits(b)));
            for rm in 0..4 {
                for (funct, exact) in [
                    (ADD, fa + fb),
                    (SUB, fa - fb),
                    (MUL, fa * fb),
                    (DIV, fa / fb),
                    (SQRT, fa.abs().sqrt()),
                ] {
                    let a = if funct == SQRT { a & 0x7FFF_FFFF } else { a };
                    if exact == 0.0 {
                        continue;
                    }
                    let mut fpu = with_rm(rm);
                    let got = op_s(&mut fpu, funct, a, b).expect("in range");
                    assert_eq!(got, round_s(exact, rm), "rm {rm} funct {funct} {a:08x} {b:08x}");
                    let inexact = f64::from(f32::from_bits(got)) != exact;
                    assert_eq!(flags(&fpu) & EXC_INEXACT != 0, inexact);
                }
            }
        }
    }

    #[test]
    fn double_directed_rounding_cases() {
        let one = 1.0f64.to_bits();
        let tiny = 2f64.powi(-60).to_bits();
        let next_one = one + 1;
        // 1 + 2^-60: far below the last place (sticky path).
        let add = |rm| op_d(&mut with_rm(rm), ADD, one, tiny).unwrap();
        assert_eq!([add(0), add(1), add(2), add(3)], [one, one, next_one, one]);
        // -1 - 2^-60.
        let neg_one = (-1.0f64).to_bits();
        let sub = |rm| op_d(&mut with_rm(rm), SUB, neg_one, tiny).unwrap();
        assert_eq!(
            [sub(0), sub(1), sub(2), sub(3)],
            [neg_one, neg_one, neg_one, neg_one + 1]
        );
        // 1 - 2^-60 lands just below 1.
        let below = |rm| op_d(&mut with_rm(rm), SUB, one, tiny).unwrap();
        let prev_one = one - 1;
        assert_eq!(
            [below(0), below(1), below(2), below(3)],
            [one, prev_one, one, prev_one]
        );
        // 1 -+ 2^-80: exponents more than 70 apart (the sticky-borrow path).
        let far = 2f64.powi(-80).to_bits();
        let below_far = |rm| op_d(&mut with_rm(rm), SUB, one, far).unwrap();
        assert_eq!(
            [below_far(0), below_far(1), below_far(2), below_far(3)],
            [one, prev_one, one, prev_one]
        );
        let above_far = |rm| op_d(&mut with_rm(rm), ADD, one, far).unwrap();
        assert_eq!(
            [above_far(0), above_far(1), above_far(2), above_far(3)],
            [one, one, next_one, one]
        );
        let s_one = 1.0f32.to_bits();
        let s_far = 2f32.powi(-80).to_bits();
        assert_eq!(op_s(&mut with_rm(1), SUB, s_one, s_far), Ok(s_one - 1));
        assert_eq!(op_s(&mut with_rm(2), ADD, s_one, s_far), Ok(s_one + 1));
        // 1 / (1 + 2^-52) = (1 - 2^-52) + ~2^-104: the quotient's kept bits
        // are exact and only the remainder says the value is above.
        let quotient = |rm| {
            let mut fpu = with_rm(rm);
            let q = op_d(&mut fpu, DIV, one, next_one).unwrap();
            assert_eq!(flags(&fpu), EXC_INEXACT, "rm {rm}");
            q
        };
        assert_eq!(quotient(0), (1.0f64 / f64::from_bits(next_one)).to_bits());
        assert_eq!(
            [quotient(0), quotient(1), quotient(2), quotient(3)],
            [
                0x3FEF_FFFF_FFFF_FFFE,
                0x3FEF_FFFF_FFFF_FFFE,
                0x3FEF_FFFF_FFFF_FFFF,
                0x3FEF_FFFF_FFFF_FFFE
            ]
        );
        // 1/3.
        let three = 3.0f64.to_bits();
        let third = |rm| op_d(&mut with_rm(rm), DIV, one, three).unwrap();
        assert_eq!(third(0), 0x3FD5_5555_5555_5555);
        assert_eq!(third(1), 0x3FD5_5555_5555_5555);
        assert_eq!(third(2), 0x3FD5_5555_5555_5556);
        assert_eq!(third(3), 0x3FD5_5555_5555_5555);
        let neg_third = |rm| op_d(&mut with_rm(rm), DIV, neg_one, three).unwrap();
        assert_eq!(neg_third(2), 0xBFD5_5555_5555_5555);
        assert_eq!(neg_third(3), 0xBFD5_5555_5555_5556);
        // sqrt(2) rounds up to nearest.
        let two = 2.0f64.to_bits();
        let root = |rm| op_d(&mut with_rm(rm), SQRT, two, 0).unwrap();
        assert_eq!(root(0), 0x3FF6_A09E_667F_3BCD);
        assert_eq!(root(1), 0x3FF6_A09E_667F_3BCC);
        assert_eq!(root(2), 0x3FF6_A09E_667F_3BCD);
        assert_eq!(root(3), 0x3FF6_A09E_667F_3BCC);
        // Ties to even: 1 + 2^-53 is halfway between 1 and next_one.
        let half_ulp = 2f64.powi(-53).to_bits();
        assert_eq!(op_d(&mut Fpu::new(), ADD, one, half_ulp), Ok(one));
        assert_eq!(op_d(&mut Fpu::new(), ADD, next_one, half_ulp), Ok(next_one + 1));
    }

    #[test]
    fn exact_zero_sign_depends_on_mode() {
        let x = 1.5f32.to_bits();
        let nx = (-1.5f32).to_bits();
        for rm in 0..3 {
            assert_eq!(op_s(&mut with_rm(rm), ADD, x, nx), Ok(0));
            assert_eq!(op_s(&mut with_rm(rm), SUB, x, x), Ok(0));
        }
        assert_eq!(op_s(&mut with_rm(3), ADD, x, nx), Ok(0x8000_0000));
        assert_eq!(op_s(&mut with_rm(3), SUB, x, x), Ok(0x8000_0000));
        assert_eq!(op_s(&mut Fpu::new(), ADD, 0x8000_0000, 0x8000_0000), Ok(0x8000_0000));
        assert_eq!(op_s(&mut Fpu::new(), ADD, 0x8000_0000, 0), Ok(0));
        assert_eq!(op_s(&mut with_rm(3), ADD, 0x8000_0000, 0), Ok(0x8000_0000));
        assert_eq!(op_s(&mut Fpu::new(), MUL, nx, 0), Ok(0x8000_0000));
        assert_eq!(op_s(&mut Fpu::new(), SQRT, 0x8000_0000, 0), Ok(0x8000_0000));
    }

    #[test]
    fn overflow_follows_rounding_mode() {
        let max = f32::MAX.to_bits();
        let two = 2.0f32.to_bits();
        let inf = f32::INFINITY.to_bits();
        let cases = [(0, inf, inf | 1 << 31), (1, max, max | 1 << 31), (2, inf, max | 1 << 31), (3, max, inf | 1 << 31)];
        for (rm, pos, neg) in cases {
            let mut fpu = with_rm(rm);
            assert_eq!(op_s(&mut fpu, MUL, max, two), Ok(pos), "rm {rm}");
            assert_eq!(flags(&fpu), EXC_OVERFLOW | EXC_INEXACT);
            assert_eq!(op_s(&mut with_rm(rm), MUL, max | 1 << 31, two), Ok(neg));
        }
        // With Overflow enabled the instruction traps and writes nothing.
        let mut fpu = Fpu::new();
        fpu.ctc1(31, EXC_OVERFLOW << 7);
        fpu.fpr[3] = 0x55;
        assert_eq!(
            op_s(&mut fpu, MUL, max, two),
            Err(FpuFault::Exception { cause: EXC_OVERFLOW | EXC_INEXACT })
        );
        assert_eq!(fpu.fpr[3], 0x55);
        assert_eq!(flags(&fpu), 0, "trapping exceptions set no flags");
        assert_eq!(cause(&fpu), EXC_OVERFLOW | EXC_INEXACT);
    }

    #[test]
    fn denormals_trap_or_flush() {
        let min = f32::MIN_POSITIVE.to_bits();
        let half = 0.5f32.to_bits();
        // Subnormal result without FS: Unimplemented Operation.
        let mut fpu = Fpu::new();
        assert_eq!(
            op_s(&mut fpu, MUL, min, half),
            Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
        );
        assert!(fpu.exception_pending());
        // Subnormal operand always traps, FS or not.
        let mut fpu = Fpu::new();
        fpu.ctc1(31, FCSR_FS);
        assert_eq!(
            op_s(&mut fpu, ADD, 1, half),
            Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
        );
        // FS flushes by rounding mode and raises U and I.
        let neg_min = min | 1 << 31;
        for (rm, pos, neg) in [(0, 0, 1 << 31), (1, 0, 1 << 31), (2, min, 1 << 31), (3, 0, neg_min)] {
            let mut fpu = Fpu::new();
            fpu.ctc1(31, FCSR_FS | rm);
            assert_eq!(op_s(&mut fpu, MUL, min, half), Ok(pos), "rm {rm}");
            assert_eq!(flags(&fpu), EXC_UNDERFLOW | EXC_INEXACT);
            assert_eq!(op_s(&mut fpu, MUL, neg_min, half), Ok(neg), "rm {rm}");
        }
        // Underflow far past the subnormal range still counts.
        let mut fpu = Fpu::new();
        fpu.ctc1(31, FCSR_FS);
        assert_eq!(op_s(&mut fpu, MUL, min, min), Ok(0));
        assert_eq!(cause(&fpu), EXC_UNDERFLOW | EXC_INEXACT);
        // FS with Underflow or Inexact enabled traps as Unimplemented.
        for enable in [EXC_UNDERFLOW, EXC_INEXACT] {
            let mut fpu = Fpu::new();
            fpu.ctc1(31, FCSR_FS | enable << 7);
            assert_eq!(
                op_s(&mut fpu, MUL, min, half),
                Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
            );
        }
        // A result that rounds up to the smallest normal is not tiny.
        let just_below = f32::from_bits(min) * (1.0 - f32::EPSILON / 2.0);
        assert_eq!(just_below.to_bits(), min, "host check of the setup");
        let a = (1.0f32 - f32::EPSILON / 2.0).to_bits();
        assert_eq!(op_s(&mut Fpu::new(), MUL, min, a), Ok(min));
        // Double: subnormal results trap too.
        let dmin = f64::MIN_POSITIVE.to_bits();
        assert_eq!(
            op_d(&mut Fpu::new(), DIV, dmin, 2.0f64.to_bits()),
            Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
        );
    }

    // ---- NaN, infinity, division by zero ----

    #[test]
    fn nans_and_invalid_operations() {
        let one = 1.0f32.to_bits();
        let inf = f32::INFINITY.to_bits();
        // Quiet NaN operand: V, default NaN.
        let mut fpu = Fpu::new();
        assert_eq!(op_s(&mut fpu, ADD, one, 0x7F80_0001), Ok(QNAN_S));
        assert_eq!(flags(&fpu), EXC_INVALID);
        // Signaling NaN operand: E.
        let mut fpu = Fpu::new();
        fpu.fpr[3] = 0x77;
        assert_eq!(
            op_s(&mut fpu, MUL, SNAN_S, one),
            Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
        );
        assert_eq!(fpu.fpr[3], 0x77);
        // Invalid operations produce the default NaN.
        for (funct, a, b) in [
            (SUB, inf, inf),
            (ADD, inf, inf | 1 << 31),
            (MUL, 0, inf),
            (DIV, 0, 0),
            (DIV, inf, inf),
            (SQRT, (-4.0f32).to_bits(), 0),
            (SQRT, inf | 1 << 31, 0),
        ] {
            let mut fpu = Fpu::new();
            assert_eq!(op_s(&mut fpu, funct, a, b), Ok(QNAN_S), "funct {funct}");
            assert_eq!(cause(&fpu), EXC_INVALID);
        }
        let mut fpu = Fpu::new();
        let dinf = f64::INFINITY.to_bits();
        assert_eq!(op_d(&mut fpu, SUB, dinf, dinf), Ok(QNAN_D));
        // Invalid enabled: trap.
        let mut fpu = Fpu::new();
        fpu.ctc1(31, EXC_INVALID << 7);
        assert_eq!(
            op_s(&mut fpu, SUB, inf, inf),
            Err(FpuFault::Exception { cause: EXC_INVALID })
        );
        // Division by zero.
        let mut fpu = Fpu::new();
        assert_eq!(op_s(&mut fpu, DIV, (-3.0f32).to_bits(), 0), Ok(inf | 1 << 31));
        assert_eq!(flags(&fpu), EXC_DIV_ZERO);
        assert_eq!(op_s(&mut Fpu::new(), DIV, inf, 0), Ok(inf));
        // Infinity arithmetic that is valid.
        assert_eq!(op_s(&mut Fpu::new(), ADD, inf, one), Ok(inf));
        assert_eq!(op_s(&mut Fpu::new(), DIV, one, inf), Ok(0));
        assert_eq!(op_s(&mut Fpu::new(), SQRT, inf, 0), Ok(inf));
        // Flags are sticky; Cause is per instruction.
        let mut fpu = Fpu::new();
        op_s(&mut fpu, DIV, one, 0).unwrap();
        op_s(&mut fpu, ADD, one, one).unwrap();
        assert_eq!(cause(&fpu), 0);
        assert_eq!(flags(&fpu), EXC_DIV_ZERO);
    }

    #[test]
    fn abs_neg_mov() {
        let x = (-2.5f32).to_bits();
        assert_eq!(op_s(&mut Fpu::new(), ABS, x, 0), Ok(2.5f32.to_bits()));
        assert_eq!(op_s(&mut Fpu::new(), NEG, x, 0), Ok(2.5f32.to_bits()));
        assert_eq!(op_s(&mut Fpu::new(), NEG, 0, 0), Ok(0x8000_0000));
        assert_eq!(op_s(&mut Fpu::new(), ABS, 0x8000_0000, 0), Ok(0));
        assert_eq!(op_s(&mut Fpu::new(), NEG, 0xFF80_0000, 0), Ok(0x7F80_0000));
        // ABS/NEG are arithmetic: NaN in, V and the default NaN out.
        let mut fpu = Fpu::new();
        assert_eq!(op_s(&mut fpu, NEG, 0xFF80_1234, 0), Ok(QNAN_S));
        assert_eq!(flags(&fpu), EXC_INVALID);
        assert_eq!(
            op_s(&mut Fpu::new(), ABS, 1, 0),
            Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
        );
        // MOV copies anything, raises nothing.
        for bits in [SNAN_S, 0x7F80_0001, 1, x] {
            let mut fpu = Fpu::new();
            assert_eq!(op_s(&mut fpu, MOV, bits, 0), Ok(bits));
            assert_eq!(fpu.fcsr, 0);
        }
        let d = (-7.25f64).to_bits();
        assert_eq!(op_d(&mut Fpu::new(), ABS, d, 0), Ok(7.25f64.to_bits()));
        assert_eq!(op_d(&mut Fpu::new(), NEG, d, 0), Ok(7.25f64.to_bits()));
        assert_eq!(op_d(&mut Fpu::new(), MOV, 0x7FF8_0000_0000_0001, 0), Ok(0x7FF8_0000_0000_0001));
        // MOV.S in FR=0 moves halves of pairs.
        let mut fpu = Fpu::new();
        fpu.fpr[0] = 0xAAAA_AAAA_1111_1111;
        fpu.exec_op(enc(S, 0, 1, 2, MOV), false).unwrap();
        assert_eq!(fpu.fpr[2], 0xAAAA_AAAA);
        fpu.exec_op(enc(S, 0, 0, 3, MOV), false).unwrap();
        assert_eq!(fpu.fpr[2], 0x1111_1111_AAAA_AAAA);
    }

    // ---- Conversions ----

    fn cvt(fpu: &mut Fpu, fmt: u32, funct: u32, src: u64) -> Result<u64, FpuFault> {
        if fmt == S || fmt == W {
            fpu.write_f32(1, src as u32, true);
        } else {
            fpu.write_f64(1, src, true);
        }
        fpu.fpr[3] = 0;
        fpu.exec_op(enc(fmt, 0, 1, 3, funct), true)?;
        Ok(fpu.fpr[3])
    }

    #[test]
    fn round_trunc_ceil_floor() {
        // funct base 8 = .L, 12 = .W; +0 round, +1 trunc, +2 ceil, +3 floor.
        let cases: [(f64, [i64; 4]); 9] = [
            (2.5, [2, 2, 3, 2]),
            (3.5, [4, 3, 4, 3]),
            (-2.5, [-2, -2, -2, -3]),
            (-3.5, [-4, -3, -3, -4]),
            (1.25, [1, 1, 2, 1]),
            (-1.75, [-2, -1, -1, -2]),
            (0.4, [0, 0, 1, 0]),
            (-0.4, [0, 0, 0, -1]),
            (7.0, [7, 7, 7, 7]),
        ];
        for (x, want) in cases {
            for k in 0..4u32 {
                for (fmt, src) in [(S, u64::from((x as f32).to_bits())), (D, x.to_bits())] {
                    let mut fpu = Fpu::new();
                    let w = cvt(&mut fpu, fmt, 12 + k, src).unwrap();
                    assert_eq!(w, want[k as usize] as i32 as u32 as u64, "{x} w k{k}");
                    assert_eq!(flags(&fpu) != 0, x.fract() != 0.0);
                    let l = cvt(&mut Fpu::new(), fmt, 8 + k, src).unwrap();
                    assert_eq!(l, want[k as usize] as u64, "{x} l k{k}");
                }
            }
        }
        // CVT.W / CVT.L use FCSR RM.
        for rm in 0..4 {
            let src = (-2.5f64).to_bits();
            let want = cases[2].1[rm as usize];
            assert_eq!(cvt(&mut with_rm(rm), D, CVT_W, src), Ok(want as i32 as u32 as u64));
            assert_eq!(cvt(&mut with_rm(rm), D, CVT_L, src), Ok(want as u64));
        }
        // Range edges.
        let w = |x: f64| cvt(&mut Fpu::new(), D, CVT_W, x.to_bits());
        assert_eq!(w(2147483647.0), Ok(0x7FFF_FFFF));
        assert_eq!(w(-2147483648.0), Ok(0x8000_0000));
        let e = Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED });
        assert_eq!(w(2147483648.0), e);
        assert_eq!(w(-2147483649.0), e);
        assert_eq!(w(2147483647.5), e, "rounds to 2^31");
        let l = |x: f64| cvt(&mut Fpu::new(), D, CVT_L, x.to_bits());
        assert_eq!(l(9007199254740991.0), Ok(9007199254740991));
        assert_eq!(l(-9007199254740991.0), Ok((-9007199254740991i64) as u64));
        assert_eq!(l(9007199254740992.0), e, "VR4300 converts below 2^53 only");
        assert_eq!(l(1e300), e);
        // NaN, infinity and subnormals never convert.
        for bits in [QNAN_D, f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits(), 1] {
            let mut fpu = Fpu::new();
            fpu.fpr[3] = 0x99;
            fpu.fpr[1] = bits;
            assert_eq!(
                fpu.exec_op(enc(D, 0, 1, 3, 13), true),
                Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
            );
            assert_eq!(fpu.fpr[3], 0x99);
        }
        assert_eq!(cvt(&mut Fpu::new(), S, 13, 0x8000_0000), Ok(0), "-0 truncates to 0");
    }

    #[test]
    fn float_and_integer_conversions() {
        let s = |x: f32| u64::from(x.to_bits());
        let d = |x: f64| x.to_bits();
        // S <-> D.
        assert_eq!(cvt(&mut Fpu::new(), S, CVT_D, s(1.1)), Ok(d(f64::from(1.1f32))));
        assert_eq!(cvt(&mut Fpu::new(), D, CVT_S, d(1.1)), Ok(s(1.1)));
        assert_eq!(cvt(&mut Fpu::new(), S, CVT_D, s(-0.0)), Ok(d(-0.0)));
        assert_eq!(cvt(&mut Fpu::new(), S, CVT_D, s(f32::INFINITY)), Ok(d(f64::INFINITY)));
        assert_eq!(cvt(&mut Fpu::new(), S, CVT_D, 0x7F80_0001), Ok(QNAN_D));
        assert_eq!(cvt(&mut Fpu::new(), D, CVT_S, 0x7FF0_0000_0000_0001), Ok(u64::from(QNAN_S)));
        let third = 1.0f64 / 3.0;
        for rm in 0..4 {
            let got = cvt(&mut with_rm(rm), D, CVT_S, d(third)).unwrap();
            assert_eq!(got as u32, round_s(third, rm), "rm {rm}");
        }
        let mut fpu = Fpu::new();
        assert_eq!(cvt(&mut fpu, D, CVT_S, d(1e300)), Ok(s(f32::INFINITY)));
        assert_eq!(flags(&fpu), EXC_OVERFLOW | EXC_INEXACT);
        assert_eq!(
            cvt(&mut Fpu::new(), D, CVT_S, d(1e-40)),
            Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED })
        );
        // W -> S/D.
        assert_eq!(cvt(&mut Fpu::new(), W, CVT_S, (-7i32) as u32 as u64), Ok(s(-7.0)));
        assert_eq!(cvt(&mut Fpu::new(), W, CVT_D, i32::MIN as u32 as u64), Ok(d(-2147483648.0)));
        assert_eq!(cvt(&mut Fpu::new(), W, CVT_S, 0), Ok(0));
        let big = 16_777_217u64; // 2^24 + 1: a tie in single precision.
        for (rm, want) in [(0, 16_777_216.0f32), (1, 16_777_216.0), (2, 16_777_218.0), (3, 16_777_216.0)] {
            let mut fpu = with_rm(rm);
            assert_eq!(cvt(&mut fpu, W, CVT_S, big), Ok(s(want)), "rm {rm}");
            assert_eq!(flags(&fpu), EXC_INEXACT);
        }
        // L -> S/D, with the VR4300's 2^55 source limit.
        let l = |v: i64| v as u64;
        assert_eq!(cvt(&mut Fpu::new(), L, CVT_D, l(-123_456_789_012)), Ok(d(-123_456_789_012.0)));
        assert_eq!(cvt(&mut Fpu::new(), L, CVT_S, l(1 << 40)), Ok(s(2f32.powi(40))));
        let limit = 1i64 << 55;
        assert!(cvt(&mut Fpu::new(), L, CVT_D, l(limit - 1)).is_ok());
        assert!(cvt(&mut Fpu::new(), L, CVT_D, l(-limit)).is_ok());
        let e = Err(FpuFault::Exception { cause: EXC_UNIMPLEMENTED });
        assert_eq!(cvt(&mut Fpu::new(), L, CVT_D, l(limit)), e);
        assert_eq!(cvt(&mut Fpu::new(), L, CVT_S, l(i64::MIN)), e);
        // (2^53 + 1) as a double: tie, rounds by mode.
        let odd = (1i64 << 53) + 1;
        assert_eq!(cvt(&mut with_rm(0), L, CVT_D, l(odd)), Ok(d(9007199254740992.0)));
        assert_eq!(cvt(&mut with_rm(2), L, CVT_D, l(odd)), Ok(d(9007199254740994.0)));
        assert_eq!(cvt(&mut with_rm(3), L, CVT_D, l(-odd)), Ok(d(-9007199254740994.0)));
        // CVT.W.S writes the low word only (FR=1 keeps the upper half).
        let mut fpu = Fpu::new();
        fpu.fpr[3] = 0xFFFF_FFFF_0000_0000;
        fpu.fpr[1] = u64::from(5.0f32.to_bits());
        fpu.exec_op(enc(S, 0, 1, 3, CVT_W), true).unwrap();
        assert_eq!(fpu.fpr[3], 0xFFFF_FFFF_0000_0005);
    }

    // ---- Compares ----

    fn cmp_s(fpu: &mut Fpu, cond: u32, a: u32, b: u32) -> Result<bool, FpuFault> {
        fpu.write_f32(1, a, true);
        fpu.write_f32(2, b, true);
        let before = fpu.fpr;
        fpu.exec_op(enc(S, 2, 1, 0, 48 + cond), true)?;
        assert_eq!(fpu.fpr, before, "compares never write FPRs");
        Ok(fpu.condition())
    }

    fn cmp_d(fpu: &mut Fpu, cond: u32, a: u64, b: u64) -> Result<bool, FpuFault> {
        fpu.write_f64(1, a, true);
        fpu.write_f64(2, b, true);
        let before = fpu.fpr;
        fpu.exec_op(enc(D, 2, 1, 0, 48 + cond), true)?;
        assert_eq!(fpu.fpr, before);
        Ok(fpu.condition())
    }

    #[test]
    fn all_sixteen_predicates() {
        // (a, b, less, equal, unordered)
        let s = |x: f32| x.to_bits();
        let pairs = [
            (s(1.0), s(2.0), true, false, false),
            (s(2.0), s(1.0), false, false, false),
            (s(3.0), s(3.0), false, true, false),
            (s(-0.0), s(0.0), false, true, false),
            (s(0.0), s(-0.0), false, true, false),
            (s(-5.0), s(-4.0), true, false, false),
            (s(f32::NEG_INFINITY), s(f32::MAX), true, false, false),
            (1, 0, false, false, false), // subnormal vs zero: ordered, no trap
            (QNAN_S, s(1.0), false, false, true),
            (s(1.0), QNAN_S, false, false, true),
        ];
        for (a, b, lt, eq, un) in pairs {
            for cond in 0..16u32 {
                let want = (cond & 4 != 0 && lt) || (cond & 2 != 0 && eq) || (cond & 1 != 0 && un);
                for start_c in [false, true] {
                    let mut fpu = Fpu::new();
                    fpu.ctc1(31, if start_c { FCSR_C } else { 0 });
                    assert_eq!(cmp_s(&mut fpu, cond, a, b), Ok(want), "cond {cond} {a:08x} {b:08x}");
                    let raised = un && cond & 8 != 0;
                    assert_eq!(flags(&fpu), if raised { EXC_INVALID } else { 0 });
                    let (da, db) = (
                        cvt_bits_s_to_d(a),
                        cvt_bits_s_to_d(b),
                    );
                    let mut fpu = Fpu::new();
                    assert_eq!(cmp_d(&mut fpu, cond, da, db), Ok(want), "d cond {cond}");
                }
            }
        }
        // Signaling NaN raises V even for a quiet predicate.
        let mut fpu = Fpu::new();
        assert_eq!(cmp_s(&mut fpu, 2, SNAN_S, s(1.0)), Ok(false));
        assert_eq!(flags(&fpu), EXC_INVALID);
        // With V enabled, a signaling compare on NaN traps and leaves C alone.
        let mut fpu = Fpu::new();
        fpu.ctc1(31, FCSR_C | EXC_INVALID << 7);
        assert_eq!(
            cmp_s(&mut fpu, 8, QNAN_S, s(1.0)),
            Err(FpuFault::Exception { cause: EXC_INVALID })
        );
        assert!(fpu.condition());
        // The quiet version does not.
        assert_eq!(cmp_s(&mut fpu, 0, QNAN_S, s(1.0)), Ok(false));
    }

    /// Single bits to double bits, NaN payloads included (for compare tests).
    fn cvt_bits_s_to_d(bits: u32) -> u64 {
        match bits {
            QNAN_S => QNAN_D,
            1 => 1,
            0 => 0,
            _ => f64::from(f32::from_bits(bits)).to_bits(),
        }
    }

    // ---- Decoding ----

    #[test]
    fn unknown_words_change_nothing() {
        let mut fpu = Fpu::new();
        fpu.ctc1(31, EXC_INEXACT << 12 | 2);
        fpu.fpr[3] = 0x1234;
        let before = fpu.clone();
        let bad = [
            enc(S, 0, 1, 3, 16),
            enc(S, 0, 1, 3, 32), // CVT.S.S
            enc(D, 0, 1, 3, 33), // CVT.D.D
            enc(S, 0, 1, 3, 38),
            enc(W, 0, 1, 3, 0),
            enc(W, 0, 1, 3, 36),
            enc(L, 0, 1, 3, 48),
            enc(18, 0, 1, 3, 0),
            enc(0, 0, 1, 3, 0),  // MFC1 is the CPU's
            enc(8, 0, 1, 3, 0),  // BC1
            1 << 26 | 16 << 21,  // not COP1
        ];
        for word in bad {
            assert_eq!(fpu.exec_op(word, true), Err(FpuFault::Unimplemented { word }));
            assert_eq!(fpu, before, "{word:08x}");
        }
    }

    // ---- Checkpoint ----

    #[test]
    fn checkpoint_round_trip_and_rejection() {
        let mut fpu = Fpu::new();
        for (i, r) in fpu.fpr.iter_mut().enumerate() {
            *r = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        fpu.ctc1(31, FCSR_FS | FCSR_C | 0x3_1F0F);
        let bytes = fpu.to_bytes();
        assert_eq!(bytes.len(), 260);
        assert_eq!(&bytes[8..16], &fpu.fpr[1].to_be_bytes());
        assert_eq!(&bytes[256..], &fpu.fcsr.to_be_bytes());
        assert_eq!(Fpu::from_bytes(&bytes), Some(fpu.clone()));
        assert_eq!(Fpu::from_bytes(&bytes[..259]), None);
        let mut long = bytes.to_vec();
        long.push(0);
        assert_eq!(Fpu::from_bytes(&long), None);
        for bit in [18, 22, 25, 31] {
            let mut bad = bytes;
            bad[256..].copy_from_slice(&(fpu.fcsr | 1 << bit).to_be_bytes());
            assert_eq!(Fpu::from_bytes(&bad), None, "bit {bit}");
        }
        let h = fpu.hash_into(0xcbf2_9ce4_8422_2325);
        assert_eq!(h, fpu.clone().hash_into(0xcbf2_9ce4_8422_2325));
        assert_ne!(h, fpu.hash_into(1));
        let mut other = fpu.clone();
        other.fpr[31] ^= 1;
        assert_ne!(h, other.hash_into(0xcbf2_9ce4_8422_2325));
        // FNV-1a of the empty-ish state matches a direct fold.
        let zero = Fpu::new();
        let direct = [0u8; 260]
            .iter()
            .fold(7u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01B3));
        assert_eq!(zero.hash_into(7), direct);
    }

    // ---- Fractal kernels (krom's CP1 Mandelbrot/Julia demos) ----

    /// The FP machine the kernels drive: `fd = fs op ft`, then `C`.
    trait Machine {
        fn op(&mut self, funct: u32, fd: usize, fs: usize, ft: usize);
        fn cond(&self) -> bool;
        fn set(&mut self, reg: usize, value: f64);
        fn bits(&self, reg: usize) -> u64;
    }

    struct Soft {
        fpu: Fpu,
        fmt: u32,
        fr: bool,
    }

    impl Machine for Soft {
        fn op(&mut self, funct: u32, fd: usize, fs: usize, ft: usize) {
            let word = enc(self.fmt, ft, fs, fd, funct);
            self.fpu.exec_op(word, self.fr).expect("kernel op");
        }
        fn cond(&self) -> bool {
            self.fpu.condition()
        }
        fn set(&mut self, reg: usize, value: f64) {
            if self.fmt == S {
                self.fpu.write_f32(reg, (value as f32).to_bits(), self.fr);
            } else {
                self.fpu.write_f64(reg, value.to_bits(), self.fr);
            }
        }
        fn bits(&self, reg: usize) -> u64 {
            if self.fmt == S {
                u64::from(self.fpu.read_f32(reg, self.fr))
            } else {
                self.fpu.read_f64(reg, self.fr)
            }
        }
    }

    /// The host FPU in one precision: the reference.
    struct Host<T> {
        r: [T; 32],
        c: bool,
    }

    macro_rules! host_machine {
        ($t:ty) => {
            impl Machine for Host<$t> {
                fn op(&mut self, funct: u32, fd: usize, fs: usize, ft: usize) {
                    let (a, b) = (self.r[fs], self.r[ft]);
                    match funct {
                        ADD => self.r[fd] = a + b,
                        SUB => self.r[fd] = a - b,
                        MUL => self.r[fd] = a * b,
                        DIV => self.r[fd] = a / b,
                        MOV => self.r[fd] = a,
                        C_LE => self.c = a <= b,
                        C_EQ => self.c = a == b,
                        _ => unreachable!(),
                    }
                }
                fn cond(&self) -> bool {
                    self.c
                }
                fn set(&mut self, reg: usize, value: f64) {
                    self.r[reg] = value as $t;
                }
                fn bits(&self, reg: usize) -> u64 {
                    u64::from(self.r[reg].to_bits())
                }
            }
        };
    }
    host_machine!(f32);
    host_machine!(f64);

    /// Mandelbrot32BPP320X240.asm on a `sx` x `sy` screen; returns pixels.
    fn mandelbrot(m: &mut impl Machine, sx: f64, sy: f64) -> Vec<u32> {
        let data = [sx, sy, sx, sy, 1.0, 1.0, -2.0, -1.0, 4.0, 1.0];
        for (reg, v) in data.iter().enumerate() {
            m.set(reg, *v);
        }
        m.set(16, 0.0);
        m.op(SUB, 17, 4, 6);
        m.op(SUB, 18, 5, 7);
        m.op(DIV, 19, 9, 2);
        m.op(DIV, 20, 9, 3);
        let mut pixels = Vec::new();
        loop {
            m.op(MOV, 0, 2, 0);
            loop {
                m.op(MUL, 10, 0, 17);
                m.op(MUL, 10, 10, 19);
                m.op(ADD, 10, 10, 6);
                m.op(MUL, 11, 1, 18);
                m.op(MUL, 11, 11, 20);
                m.op(ADD, 11, 11, 7);
                let mut it: i32 = 192;
                m.op(SUB, 12, 12, 12);
                m.op(SUB, 13, 13, 13);
                iterate(m, &mut it, (10, 11), (12, 13));
                pixels.push((it as u32).wrapping_mul(0x231A_F900));
                assert!(pixels.len() <= (sx * sy) as usize, "X%/Y% never reached 0");
                m.op(SUB, 0, 0, 9);
                m.op(C_EQ, 0, 0, 16);
                if m.cond() {
                    break;
                }
            }
            m.op(SUB, 1, 1, 9);
            m.op(C_EQ, 0, 1, 16);
            if m.cond() {
                break;
            }
        }
        pixels
    }

    /// The shared Iterate loop: z = z^2 + c until |z|^2 > 4 or 193 rounds.
    fn iterate(m: &mut impl Machine, it: &mut i32, c: (usize, usize), z: (usize, usize)) {
        let ((cx, cy), (zx, zy)) = (c, z);
        loop {
            m.op(MUL, 14, zx, zx);
            m.op(MUL, 15, zy, zy);
            m.op(SUB, 14, 14, 15);
            m.op(ADD, 14, 14, cx);
            m.op(MUL, 15, zx, zy);
            m.op(ADD, 15, 15, 15);
            m.op(ADD, 15, 15, cy);
            m.op(MOV, zx, 14, 0);
            m.op(MOV, zy, 15, 0);
            m.op(MUL, 14, zx, zx);
            m.op(MUL, 15, zy, zy);
            m.op(ADD, 14, 14, 15);
            m.op(C_LE, 0, 14, 8);
            if !m.cond() {
                break;
            }
            let was = *it;
            *it -= 1; // delay slot runs either way
            if was == 0 {
                break;
            }
        }
    }

    /// Julia32BPP320X240.asm on a small screen for `frames` refreshes.
    fn julia(m: &mut impl Machine, sx: f64, sy: f64, frames: usize) -> Vec<u32> {
        let data = [sx, sy, sx, sy, 3.0, 2.0, -3.0, -2.0, 4.0, 1.0];
        for (reg, v) in data.iter().enumerate() {
            m.set(reg, *v);
        }
        m.set(16, 0.0);
        m.set(17, 0.001);
        m.op(SUB, 18, 4, 6);
        m.op(SUB, 19, 5, 7);
        m.op(DIV, 20, 9, 2);
        m.op(DIV, 21, 9, 3);
        m.op(MOV, 12, 9, 0);
        m.op(MOV, 13, 7, 0);
        let mut pixels = Vec::new();
        for _ in 0..frames {
            m.op(MOV, 1, 3, 0);
            for _ in 0..sy as usize {
                m.op(MOV, 0, 2, 0);
                loop {
                    m.op(MUL, 10, 0, 18);
                    m.op(MUL, 10, 10, 20);
                    m.op(ADD, 10, 10, 6);
                    m.op(MUL, 11, 1, 19);
                    m.op(MUL, 11, 11, 21);
                    m.op(ADD, 11, 11, 7);
                    let mut it = 192;
                    iterate(m, &mut it, (12, 13), (10, 11));
                    pixels.push((it as u32).wrapping_mul(0x231A_F900));
                    assert!(pixels.len() <= (sx * sy) as usize * frames, "X% never reached 0");
                    m.op(SUB, 0, 0, 9);
                    m.op(C_EQ, 0, 0, 16);
                    if m.cond() {
                        break;
                    }
                }
                m.op(SUB, 1, 1, 9);
            }
            m.op(SUB, 12, 12, 17);
            m.op(ADD, 13, 13, 17);
        }
        pixels
    }

    fn assert_same_registers(soft: &Soft, host: &impl Machine) {
        for reg in 0..22 {
            assert_eq!(soft.bits(reg), host.bits(reg), "f{reg}");
        }
    }

    fn assert_interesting(pixels: &[u32]) {
        let inside = 0xFFFF_FFFFu32.wrapping_mul(0x231A_F900);
        let first_round = 192u32.wrapping_mul(0x231A_F900);
        assert!(pixels.contains(&inside), "some pixels never escape");
        assert!(pixels.contains(&first_round), "some escape at once");
        assert!(pixels.iter().any(|&p| p != inside && p != first_round));
    }

    #[test]
    fn mandelbrot_single_matches_host_in_both_fr_modes() {
        let mut host = Host::<f32> { r: [0.0; 32], c: false };
        let want = mandelbrot(&mut host, 40.0, 30.0);
        assert_eq!(want.len(), 40 * 30);
        assert_interesting(&want);
        for fr in [true, false] {
            let mut soft = Soft { fpu: Fpu::new(), fmt: S, fr };
            assert_eq!(mandelbrot(&mut soft, 40.0, 30.0), want, "fr {fr}");
            assert_same_registers(&soft, &host);
            assert_eq!(flags(&soft.fpu) & !EXC_INEXACT, 0);
        }
    }

    #[test]
    fn mandelbrot_double_matches_host() {
        let mut host = Host::<f64> { r: [0.0; 32], c: false };
        let want = mandelbrot(&mut host, 40.0, 30.0);
        assert_interesting(&want);
        // krom's double demo runs with FR=1 (IPL3 sets Status.FR).
        let mut soft = Soft { fpu: Fpu::new(), fmt: D, fr: true };
        assert_eq!(mandelbrot(&mut soft, 40.0, 30.0), want);
        assert_same_registers(&soft, &host);
        // Single and double pictures differ somewhere: precision matters.
        let mut single = Host::<f32> { r: [0.0; 32], c: false };
        assert_ne!(mandelbrot(&mut single, 40.0, 30.0), want);
    }

    #[test]
    fn julia_single_and_double_match_host() {
        let mut host = Host::<f32> { r: [0.0; 32], c: false };
        let want = julia(&mut host, 24.0, 16.0, 3);
        let mut soft = Soft { fpu: Fpu::new(), fmt: S, fr: true };
        assert_eq!(julia(&mut soft, 24.0, 16.0, 3), want);
        assert_same_registers(&soft, &host);

        let mut host = Host::<f64> { r: [0.0; 32], c: false };
        let want = julia(&mut host, 24.0, 16.0, 3);
        let mut soft = Soft { fpu: Fpu::new(), fmt: D, fr: true };
        assert_eq!(julia(&mut soft, 24.0, 16.0, 3), want);
        assert_same_registers(&soft, &host);
    }

    #[test]
    fn fast_paths_match_reference_across_rounding_modes_and_edges() {
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let s_edges: [u32; 14] = [
            0x0000_0000, // +0
            0x8000_0000, // -0
            0x0080_0000, // min normal
            0x8080_0000, // -min normal
            0x3F80_0000, // 1.0
            0xBF80_0000, // -1.0
            0x3F00_0000, // 0.5
            0xBF00_0000, // -0.5
            0x4F00_0000, // 2^31
            0xCF00_0000, // -2^31
            0x4EFF_FFFF, // max < 2^31
            0x7F7F_FFFF, // max normal
            0x0000_0001, // subnormal
            0x7F80_0000, // +inf
        ];
        let d_edges: [u64; 14] = [
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x0010_0000_0000_0000, // min normal
            0x8010_0000_0000_0000,
            0x3FF0_0000_0000_0000, // 1.0
            0xBFF0_0000_0000_0000, // -1.0
            0x380F_FFFF_FFFF_FFFF, // just below min f32 normal
            0x3810_0000_0000_0000, // min f32 normal
            0x47EF_FFFF_F000_0000, // near max f32 normal
            0x7FEF_FFFF_FFFF_FFFF, // max double normal
            0x4009_21FB_5444_2D18, // pi
            0xC009_21FB_5444_2D18, // -pi
            0x0000_0000_0000_0001, // subnormal
            0x7FF0_0000_0000_0000, // +inf
        ];
        for rm in 0..4u32 {
            for flush in [false, true] {
                let env = Env { rm, flush, enables: 0 };
                let fcsr = rm | if flush { FCSR_FS } else { 0 };

                // ADD/SUB/MUL/DIV.S with zeros and normal pairs
                for &x in &s_edges {
                    for &y in &s_edges {
                        for (funct, op) in [
                            (ADD, Arith::Add),
                            (SUB, Arith::Sub),
                            (MUL, Arith::Mul),
                            (DIV, Arith::Div),
                        ] {
                            let mut fpu = Fpu::new();
                            fpu.ctc1(31, fcsr);
                            let got = op_s(&mut fpu, funct, x, y);
                            let (c, ref_v) = arith(env, SINGLE, op, u64::from(x), u64::from(y));
                            if env.traps(c) {
                                assert_eq!(got, Err(FpuFault::Exception { cause: c }));
                            } else {
                                assert_eq!(got.unwrap(), ref_v.unwrap() as u32);
                                assert_eq!(cause(&fpu), c);
                            }
                        }
                    }
                }

                // ADD/SUB/MUL.D across edge pairs and exponent differences d = 0..70
                let mut d_pairs: Vec<(u64, u64)> = Vec::new();
                for &x in &d_edges {
                    for &y in &d_edges {
                        d_pairs.push((x, y));
                    }
                }
                for d in 0..=64i32 {
                    let a = rng.f64_in(0, 100);
                    let ea = ((a >> 52) & 0x7FF) as i32 - 1023;
                    let b = rng.f64_in(ea - d, ea - d);
                    d_pairs.push((a, b));
                    d_pairs.push((a, b ^ 0x8000_0000_0000_0000));
                    d_pairs.push((b, a));
                }
                for _ in 0..200 {
                    d_pairs.push((rng.f64_in(-1022, 1023), rng.f64_in(-1022, 1023)));
                }
                for &(x, y) in &d_pairs {
                    for (funct, op) in [
                        (ADD, Arith::Add),
                        (SUB, Arith::Sub),
                        (MUL, Arith::Mul),
                        (DIV, Arith::Div),
                    ] {
                        let mut fpu = Fpu::new();
                        fpu.ctc1(31, fcsr);
                        let got = op_d(&mut fpu, funct, x, y);
                        let (c, ref_v) = arith(env, DOUBLE, op, x, y);
                        if env.traps(c) {
                            assert_eq!(
                                got,
                                Err(FpuFault::Exception { cause: c }),
                                "D op {funct} rm={rm} flush={flush} x={x:#x} y={y:#x}"
                            );
                        } else {
                            assert_eq!(
                                got.unwrap(),
                                ref_v.unwrap(),
                                "D op {funct} rm={rm} flush={flush} x={x:#x} y={y:#x}"
                            );
                            assert_eq!(cause(&fpu), c);
                        }
                    }
                }

                // CVT.D.S, CVT.S.D, ROUND/TRUNC/CEIL/FLOOR/CVT.W.S, CVT.D.W
                let mut s_vals: Vec<u32> = s_edges.to_vec();
                for _ in 0..200 {
                    s_vals.push(rng.f32_in(-126, 40));
                }
                for &x in &s_vals {
                    // SQRT.S
                    let mut fpu = Fpu::new();
                    fpu.ctc1(31, fcsr);
                    fpu.write_f32(1, x, true);
                    let got = fpu.exec_op(enc(S, 0, 1, 3, SQRT), true);
                    let (c, ref_v) = arith(env, SINGLE, Arith::Sqrt, u64::from(x), 0);
                    if env.traps(c) {
                        assert_eq!(got, Err(FpuFault::Exception { cause: c }), "SQRT.S x={x:#x} rm={rm}");
                    } else {
                        assert_eq!(got, Ok(()));
                        assert_eq!(fpu.read_f32(3, true), ref_v.unwrap() as u32, "SQRT.S x={x:#x} rm={rm}");
                        assert_eq!(cause(&fpu), c, "SQRT.S cause x={x:#x} rm={rm}");
                    }
                    // CVT.D.S
                    let mut fpu = Fpu::new();
                    fpu.ctc1(31, fcsr);
                    fpu.write_f32(1, x, true);
                    let got = fpu.exec_op(enc(S, 0, 1, 3, CVT_D), true);
                    let (c, ref_v) = float_to_float(env, SINGLE, DOUBLE, u64::from(x));
                    if env.traps(c) {
                        assert_eq!(got, Err(FpuFault::Exception { cause: c }));
                    } else {
                        assert_eq!(got, Ok(()));
                        assert_eq!(fpu.read_f64(3, true), ref_v.unwrap());
                        assert_eq!(cause(&fpu), c);
                    }
                    // ToInt.W.S (12..=15, 36)
                    for (funct, mode) in [
                        (12, Some(0)),
                        (13, Some(1)),
                        (14, Some(2)),
                        (15, Some(3)),
                        (CVT_W, None),
                    ] {
                        let mut fpu = Fpu::new();
                        fpu.ctc1(31, fcsr);
                        fpu.write_f32(1, x, true);
                        let got = fpu.exec_op(enc(S, 0, 1, 3, funct), true);
                        let (c, ref_v) = to_int(SINGLE, u64::from(x), mode.unwrap_or(rm), false);
                        if ref_v.is_none() || env.traps(c) {
                            assert_eq!(got, Err(FpuFault::Exception { cause: c }));
                        } else {
                            assert_eq!(got, Ok(()));
                            assert_eq!(fpu.read_f32(3, true), ref_v.unwrap() as u32);
                            assert_eq!(cause(&fpu), c);
                        }
                    }
                }

                // CVT.S.D and ROUND/TRUNC/CEIL/FLOOR/CVT.W.D
                let mut d_vals: Vec<u64> = d_edges.to_vec();
                d_vals.extend_from_slice(&[
                    0x41DF_FFFF_FFC0_0000, // 2^31 - 1
                    0x41DF_FFFF_FFE0_0000, // 2^31 - 0.5
                    0x41E0_0000_0000_0000, // 2^31
                    0xC1E0_0000_0000_0000, // -2^31
                    0xC1E0_0000_0010_0000, // -2^31 - 0.5
                    0xC1E0_0000_0020_0000, // -2^31 - 1
                    0x3FE0_0000_0000_0000, // 0.5
                    0xBFE0_0000_0000_0000, // -0.5
                    0x3FF8_0000_0000_0000, // 1.5
                    0xBFF8_0000_0000_0000, // -1.5
                ]);
                for _ in 0..200 {
                    d_vals.push(rng.f64_in(-160, 140));
                }
                for _ in 0..200 {
                    d_vals.push(rng.f64_in(-10, 35));
                }
                for &x in &d_vals {
                    // SQRT.D
                    let mut fpu = Fpu::new();
                    fpu.ctc1(31, fcsr);
                    fpu.write_f64(1, x, true);
                    let got = fpu.exec_op(enc(D, 0, 1, 3, SQRT), true);
                    let (c, ref_v) = arith(env, DOUBLE, Arith::Sqrt, x, 0);
                    if env.traps(c) {
                        assert_eq!(got, Err(FpuFault::Exception { cause: c }), "SQRT.D x={x:#x} rm={rm}");
                    } else {
                        assert_eq!(got, Ok(()));
                        assert_eq!(fpu.read_f64(3, true), ref_v.unwrap(), "SQRT.D x={x:#x} rm={rm}");
                        assert_eq!(cause(&fpu), c, "SQRT.D cause x={x:#x} rm={rm}");
                    }
                    let mut fpu = Fpu::new();
                    fpu.ctc1(31, fcsr);
                    fpu.write_f64(1, x, true);
                    let got = fpu.exec_op(enc(D, 0, 1, 3, CVT_S), true);
                    let (c, ref_v) = float_to_float(env, DOUBLE, SINGLE, x);
                    if env.traps(c) {
                        assert_eq!(got, Err(FpuFault::Exception { cause: c }));
                    } else {
                        assert_eq!(got, Ok(()));
                        assert_eq!(fpu.read_f32(3, true), ref_v.unwrap() as u32);
                        assert_eq!(cause(&fpu), c);
                    }
                    // ToInt.W.D (12..=15, 36)
                    for (funct, mode) in [
                        (12, Some(0)),
                        (13, Some(1)),
                        (14, Some(2)),
                        (15, Some(3)),
                        (CVT_W, None),
                    ] {
                        let mut fpu = Fpu::new();
                        fpu.ctc1(31, fcsr);
                        fpu.write_f64(1, x, true);
                        let got = fpu.exec_op(enc(D, 0, 1, 3, funct), true);
                        let (c, ref_v) = to_int(DOUBLE, x, mode.unwrap_or(rm), false);
                        if ref_v.is_none() || env.traps(c) {
                            assert_eq!(got, Err(FpuFault::Exception { cause: c }), "W.D funct={funct} x={x:#x} rm={rm}");
                        } else {
                            assert_eq!(got, Ok(()));
                            assert_eq!(fpu.read_f32(3, true), ref_v.unwrap() as u32, "W.D funct={funct} x={x:#x} rm={rm}");
                            assert_eq!(cause(&fpu), c, "W.D cause funct={funct} x={x:#x} rm={rm}");
                        }
                    }
                }

                // CVT.D.W
                for v in [0i32, 1, -1, 2, -2, 3, -3, 1234567, -1234567, i32::MAX, i32::MIN] {
                    let mut fpu = Fpu::new();
                    fpu.ctc1(31, fcsr);
                    fpu.write_f32(1, v as u32, true);
                    fpu.exec_op(enc(W, 0, 1, 3, CVT_D), true).unwrap();
                    let (c, ref_v) = int_to_float(env, i64::from(v), false, DOUBLE);
                    assert_eq!(c, 0);
                    assert_eq!(fpu.read_f64(3, true), ref_v.unwrap());
                    assert_eq!(cause(&fpu), 0);
                }
            }
        }
    }

    #[test]
    fn exec_op_burst_cvt_s_w_matches_exec_op_all_modes() {
        let vals = [
            0i32,
            1,
            -1,
            2,
            -2,
            (1 << 24) - 1,
            -(1 << 24) + 1,
            1 << 24,
            -(1 << 24),
            (1 << 24) + 1,
            -(1 << 24) - 1,
            (1 << 24) + 2,
            (1 << 24) + 3,
            0x7FFF_FF80,
            0x7FFF_FFBF,
            0x7FFF_FFC0,
            i32::MAX,
            i32::MIN,
            i32::MIN + 1,
            -0x0100_0001,
            0x1234_5678,
            -0x1234_5678,
        ];
        let word = (17u32 << 26) | (20 << 21) | (1 << 11) | (3 << 6) | 32; // CVT.S.W $f3, $f1
        for fr in [false, true] {
            for rm in 0u32..4 {
                for inx_en in [0u32, 1 << 7] {
                    let fcsr = rm | inx_en;
                    for &v in &vals {
                        let mut burst = Fpu::new();
                        let mut reference = Fpu::new();
                        burst.ctc1(31, fcsr);
                        reference.ctc1(31, fcsr);
                        burst.write_f32(1, v as u32, fr);
                        reference.write_f32(1, v as u32, fr);

                        let ok_burst = burst.exec_op_burst(word, fr);
                        let res_ref = reference.exec_op(word, fr);
                        match res_ref {
                            Ok(()) => {
                                assert!(ok_burst, "burst bailed unexpectedly for v={v} rm={rm} inx={inx_en}");
                                assert_eq!(burst.read_f32(3, fr), reference.read_f32(3, fr), "v={v} rm={rm}");
                                assert_eq!(burst.fcsr, reference.fcsr, "fcsr v={v} rm={rm}");
                            }
                            Err(_) => {
                                assert!(!ok_burst, "burst failed to bail on inexact trap v={v} rm={rm}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn double_fast_paths_match_exec_op_slow_exhaustively() {
        let edge_vals: &[u64] = &[
            0x0000_0000_0000_0000, // +0
            0x8000_0000_0000_0000, // -0
            0x0000_0000_0000_0001, // smallest subnorm
            0x000F_FFFF_FFFF_FFFF, // largest subnorm
            0x0010_0000_0000_0000, // smallest normal
            0x0010_0000_0000_0001,
            0x3FF0_0000_0000_0000, // 1.0
            0xBFF0_0000_0000_0000, // -1.0
            0x3FF0_0000_0000_0001, // 1 + 2^-52
            0x3FEF_FFFF_FFFF_FFFF, // 1 - 2^-53
            0x3FE0_0000_0000_0000, // 0.5
            0x3FD5_5555_5555_5555, // 1/3
            0x3FF8_0000_0000_0000, // 1.5
            0x4330_0000_0000_0000, // 2^52
            0x4330_0000_0000_0001, // 2^52 + 1
            0x3CA0_0000_0000_0000, // 2^-53
            0x3C90_0000_0000_0000, // 2^-54
            0x3C80_0000_0000_0001, // 2^-55 + eps
            0x7FEF_FFFF_FFFF_FFFF, // max normal
            0xFFEF_FFFF_FFFF_FFFF, // -max normal
            0x7FD0_0000_0000_0000, // near-overflow boundary
            0x7FF0_0000_0000_0000, // +Inf
            0xFFF0_0000_0000_0000, // -Inf
            QNAN_D,                // qNaN
            0x7FF8_0000_0000_0001, // sNaN
        ];
        // Test all edge_vals pairs across ADD.D, SUB.D, MUL.D, DIV.D and all 4 rounding modes + FS/enables!
        for &funct in &[ADD, SUB, MUL, DIV] {
            let word = enc(D, 4, 2, 6, funct);
            for rm in 0u32..4 {
                for extra in [0u32, FCSR_FS, EXC_INEXACT << ENABLES_SHIFT] {
                    let fcsr = rm | extra;
                    for &a in edge_vals {
                        for &b in edge_vals {
                            let mut fast = Fpu::new();
                            let mut slow = Fpu::new();
                            fast.ctc1(31, fcsr);
                            slow.ctc1(31, fcsr);
                            fast.write_f64(2, a, true);
                            fast.write_f64(4, b, true);
                            slow.write_f64(2, a, true);
                            slow.write_f64(4, b, true);

                            let ok = fast.exec_op_burst(word, true);
                            let slow_res = slow.exec_op_slow(word, true);
                            match slow_res {
                                Ok(()) => {
                                    assert!(ok, "burst bailed unexpectedly funct={funct} rm={rm} a={a:#x} b={b:#x}");
                                    assert_eq!(
                                        fast.read_f64(6, true),
                                        slow.read_f64(6, true),
                                        "bits mismatch funct={funct} rm={rm} fcsr={fcsr:#x} a={a:#x} b={b:#x}"
                                    );
                                    assert_eq!(
                                        fast.fcsr, slow.fcsr,
                                        "fcsr mismatch funct={funct} rm={rm} fcsr={fcsr:#x} a={a:#x} b={b:#x}"
                                    );
                                }
                                Err(_) => {
                                    assert!(!ok, "burst failed to bail on trap funct={funct} rm={rm} a={a:#x} b={b:#x}");
                                    assert_eq!(fast.fcsr, fcsr, "burst mutated fcsr on trap");
                                }
                            }
                        }
                    }
                }
            }
        }

        // Randomized stress across exponent differences (0..70), boundary significands, and all 4 rounding modes!
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        for &funct in &[ADD, SUB, MUL, DIV] {
            let word = enc(D, 4, 2, 6, funct);
            for rm in 0u32..4 {
                for _ in 0..4000 {
                    let a = rng.f64_in(-20, 20);
                    let b = if (rng.next() & 3) == 0 {
                        // Force close exponents (including d=0,1,2,52,53,58,59,60) and boundary mantissas!
                        let ea = ((a >> 52) & 0x7FF) as i32 - 1023;
                        let delta = ((rng.next() % 130) as i32) - 65;
                        let eb = (ea + delta).clamp(-1022, 1023);
                        let sign = rng.next() >> 63;
                        let frac = match rng.next() & 7 {
                            0 => 0,
                            1 => 0xF_FFFF_FFFF_FFFF,
                            2 => 1,
                            _ => rng.next() & 0xF_FFFF_FFFF_FFFF,
                        };
                        (sign << 63) | (((eb + 1023) as u64) << 52) | frac
                    } else {
                        rng.f64_in(-20, 20)
                    };
                    let mut fast = Fpu::new();
                    let mut slow = Fpu::new();
                    fast.ctc1(31, rm);
                    slow.ctc1(31, rm);
                    fast.write_f64(2, a, true);
                    fast.write_f64(4, b, true);
                    slow.write_f64(2, a, true);
                    slow.write_f64(4, b, true);

                    let ok = fast.exec_op_burst(word, true);
                    let slow_res = slow.exec_op_slow(word, true);
                    assert_eq!(ok, slow_res.is_ok(), "ok mismatch funct={funct} rm={rm} a={a:#x} b={b:#x}");
                    if ok {
                        assert_eq!(fast.read_f64(6, true), slow.read_f64(6, true), "bits funct={funct} rm={rm} a={a:#x} b={b:#x}");
                        assert_eq!(fast.fcsr, slow.fcsr, "fcsr funct={funct} rm={rm} a={a:#x} b={b:#x}");
                    }
                }
            }
        }
    }
}
