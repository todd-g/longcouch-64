//! Opt-in system control: the few COP0 registers a timer diagnostic needs.
//!
//! Only machines built with [`crate::Machine::new_system`] have this state.
//! It models Count, Compare, Status, Cause, EPC and ErrorEPC, the timer
//! interrupt (IP7), the two software interrupts (IP0, IP1) and the general
//! exception entry and ERET. Everything is kernel mode. See the README for the
//! exact clock rule and what is deliberately left out.

/// COP0 register numbers this core implements.
pub const COUNT: u32 = 9;
pub const COMPARE: u32 = 11;
pub const STATUS: u32 = 12;
pub const CAUSE: u32 = 13;
pub const EPC: u32 = 14;
pub const ERROR_EPC: u32 = 30;

/// Status bits.
pub const IE: u32 = 1 << 0;
pub const EXL: u32 = 1 << 1;
pub const ERL: u32 = 1 << 2;
pub const KSU: u32 = 3 << 3;
/// Kernel 64-bit addressing (enables XKPHYS direct physical mapping).
pub const KX: u32 = 1 << 7;
pub const BEV: u32 = 1 << 22;
pub const RE: u32 = 1 << 25;
/// FPU register mode: 1 = 32 x 64-bit FPRs (IPL3 default), 0 = 16 even-odd pairs.
pub const FR: u32 = 1 << 26;
/// Coprocessor 1 (FPU) usable bit.
pub const CU1: u32 = 1 << 29;
/// Status bits a write keeps. Bits 19 and 23 are reserved and TS (21) is read-only.
pub const STATUS_WRITABLE: u32 = !(1 << 19 | 1 << 21 | 1 << 23);
/// Status after reset: BEV and ERL set, as on hardware.
pub const STATUS_RESET: u32 = BEV | ERL;

/// Cause bits.
pub const BD: u32 = 1 << 31;
/// Coprocessor Error (Cause bits 29..=28), written on every exception (1 for COP1 CpU, 0 otherwise).
pub const CE: u32 = 3 << 28;
pub const IP_TIMER: u32 = 1 << 15;
/// IP0 and IP1, the only Cause bits software can write.
pub const IP_SOFTWARE: u32 = 3 << 8;
pub const EXC_CODE: u32 = 0x7C;
/// Every Cause bit this core can set.
pub const CAUSE_DEFINED: u32 = BD | CE | 0xFF00 | EXC_CODE;

/// Exception codes (Cause bits 2..=6).
pub const EXC_INTERRUPT: u32 = 0;
pub const EXC_SYSCALL: u32 = 8;
pub const EXC_BREAK: u32 = 9;
pub const EXC_CPU: u32 = 11;
pub const EXC_OVERFLOW: u32 = 12;
pub const EXC_TRAP: u32 = 13;
pub const EXC_FPE: u32 = 15;

/// General exception vectors, sign-extended. BEV selects the second.
pub const VECTOR: u64 = 0xFFFF_FFFF_8000_0180;
pub const VECTOR_BEV: u64 = 0xFFFF_FFFF_BFC0_0380;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cop0 {
    pub count: u32,
    pub compare: u32,
    pub status: u32,
    pub cause: u32,
    pub epc: u64,
    pub error_epc: u64,
    /// The instruction at `pc` sits in a branch or jump delay slot. Exceptions
    /// taken there save the branch's address and set Cause.BD.
    pub delay: bool,
}

impl Default for Cop0 {
    fn default() -> Cop0 {
        Cop0 {
            count: 0,
            compare: 0,
            status: STATUS_RESET,
            cause: 0,
            epc: 0,
            error_epc: 0,
            delay: false,
        }
    }
}

/// A COP0 side effect applied after the instruction's clock tick.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SysOp {
    Write(u32, u64),
    Eret,
}

impl Cop0 {
    pub fn read(&self, reg: u32) -> Option<u64> {
        Some(match reg {
            COUNT => self.count as u64,
            COMPARE => self.compare as u64,
            STATUS => self.status as u64,
            CAUSE => self.cause as u64,
            EPC => self.epc,
            ERROR_EPC => self.error_epc,
            _ => return None,
        })
    }

    /// Whether an MTC0 to `reg` with `v` is something this core models.
    /// User and supervisor mode (KSU) and reverse endianness (RE) are not.
    pub(crate) fn writable(reg: u32, v: u64) -> bool {
        match reg {
            STATUS => v as u32 & (KSU | RE) == 0,
            COUNT | COMPARE | CAUSE | EPC | ERROR_EPC => true,
            _ => false,
        }
    }

    /// MTC0/DMTC0: 32-bit registers take the low word; EPC and ErrorEPC store the
    /// caller-prepared 64-bit value (sign-extended for MTC0, full 64-bit for DMTC0).
    pub(crate) fn write(&mut self, reg: u32, v: u64) {
        match reg {
            COUNT => self.count = v as u32,
            COMPARE => {
                self.compare = v as u32;
                self.cause &= !IP_TIMER;
            }
            STATUS => self.status = v as u32 & STATUS_WRITABLE,
            CAUSE => self.cause = self.cause & !IP_SOFTWARE | v as u32 & IP_SOFTWARE,
            EPC => self.epc = v,
            ERROR_EPC => self.error_epc = v,
            _ => unreachable!("checked by writable()"),
        }
    }

    /// Count runs at half the rate of executed instructions: it advances when
    /// the executed-instruction counter reaches an even value. Reaching Compare
    /// raises IP7.
    pub(crate) fn tick(&mut self, steps: u64) {
        if steps % 2 == 0 {
            self.tick_one();
        }
    }

    /// Cartridge-mode Count tick: advances once per retired instruction so
    /// Count (~48.68 MHz against NTSC VI_H_SYNC) matches real N64's 46.875 MHz
    /// `osGetCount()` rate (~781,250 ticks/VI) instead of half-speed.
    #[inline(always)]
    pub(crate) fn tick_one(&mut self) {
        self.count = self.count.wrapping_add(1);
        if self.count == self.compare {
            self.cause |= IP_TIMER;
        }
    }

    /// A maskable interrupt is requested and enabled.
    pub fn interrupt_pending(&self) -> bool {
        self.status & (IE | EXL | ERL) == IE && self.cause & self.status & 0xFF00 != 0
    }

    /// Enter the general exception vector from `pc`. With EXL already set,
    /// EPC and BD keep the outer exception's values. Returns the vector.
    pub(crate) fn enter(&mut self, code: u32, pc: u64) -> u64 {
        if self.status & EXL == 0 {
            let (epc, bd) = if self.delay {
                (pc.wrapping_sub(4), BD)
            } else {
                (pc, 0)
            };
            self.epc = epc;
            self.cause = self.cause & !BD | bd;
            self.status |= EXL;
        }
        // VR4300 User's Manual ch. 6 / ares n64/cpu/exceptions.cpp (ISC):
        // Cause.CE is written on every exception (1 for COP1 CpU, 0 otherwise), even when EXL is set.
        let ce = if code == EXC_CPU { 1 << 28 } else { 0 };
        self.cause = self.cause & !(EXC_CODE | CE) | code << 2 | ce;
        self.delay = false;
        if self.status & BEV != 0 {
            VECTOR_BEV
        } else {
            VECTOR
        }
    }

    /// Enter a TLB exception: uses the TLB Refill vector when `refill && EXL == 0`,
    /// otherwise the general exception vector.
    pub(crate) fn enter_tlb(&mut self, code: u32, pc: u64, refill: bool) -> u64 {
        let was_exl = self.status & EXL != 0;
        let general = self.enter(code, pc);
        if refill && !was_exl {
            if self.status & BEV != 0 {
                crate::tlb::REFILL_VECTOR_BEV
            } else {
                crate::tlb::REFILL_VECTOR
            }
        } else {
            general
        }
    }

    /// ERET: return through ErrorEPC when ERL is set, otherwise through EPC.
    pub(crate) fn eret(&mut self) -> u64 {
        if self.status & ERL != 0 {
            self.status &= !ERL;
            self.error_epc
        } else {
            self.status &= !EXL;
            self.epc
        }
    }

    /// State a checkpoint may carry: no bits this core never sets, and nothing
    /// a strict MTC0 would have refused.
    pub(crate) fn valid(&self) -> bool {
        self.status & !STATUS_WRITABLE == 0
            && self.status & (KSU | RE) == 0
            && self.cause & !CAUSE_DEFINED == 0
    }

    #[inline(never)]
    pub(crate) fn bytes(&self) -> [u8; 36] {
        let mut b = [0; 36];
        b[0..4].copy_from_slice(&self.count.to_be_bytes());
        b[4..8].copy_from_slice(&self.compare.to_be_bytes());
        b[8..12].copy_from_slice(&self.status.to_be_bytes());
        b[12..16].copy_from_slice(&self.cause.to_be_bytes());
        b[16..24].copy_from_slice(&self.epc.to_be_bytes());
        b[24..32].copy_from_slice(&self.error_epc.to_be_bytes());
        b[32..36].copy_from_slice(&(self.delay as u32).to_be_bytes());
        b
    }

    /// Inverse of [`Cop0::bytes`]; `None` for an unknown flag bit.
    #[inline(never)]
    pub(crate) fn from_bytes(b: &[u8]) -> Option<Cop0> {
        let word = |i: usize| u32::from_be_bytes(b[i..i + 4].try_into().unwrap());
        let double = |i: usize| u64::from_be_bytes(b[i..i + 8].try_into().unwrap());
        let flags = word(32);
        if flags > 1 {
            return None;
        }
        Some(Cop0 {
            count: word(0),
            compare: word(4),
            status: word(8),
            cause: word(12),
            epc: double(16),
            error_epc: double(24),
            delay: flags == 1,
        })
    }
}
