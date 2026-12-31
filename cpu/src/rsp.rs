//! The Reality Signal Processor: 4 KiB DMEM, 4 KiB IMEM, the SP registers,
//! timed SP DMA, the scalar unit and the vector-unit subset listed on
//! `Rsp::step`. Everything else is a precise `RspFault` raised before any
//! state changes, so an unsupported microcode stops the machine instead of
//! drifting.
//!
//! Self-contained on purpose (no `crate::` imports): the MI interrupt word is
//! passed in directly, and the tests run with a bare `rustc --test`.
//!
//! SP DMA is double-buffered like the hardware (n64brew "RSP Interface",
//! "Double buffering"; ares `n64/rsp/{io,dma}.cpp`): one active transfer
//! plus one queued transfer.
//! - Writes to SP_MEM_ADDR / SP_DRAM_ADDR only set the latch
//!   (`latch_mem_addr`, `latch_dram_addr`), busy or idle. Reads of c0..c3
//!   always return the active transfer, or the last finished one: a value
//!   just written cannot be read back until a length write starts it.
//! - Writing SP_RD_LEN / SP_WR_LEN starts a transfer from the latch at once
//!   when idle, or queues it in the pending slot while one is in flight.
//!   DMA_BUSY = a transfer is active; DMA_FULL = one is also queued. The
//!   queued transfer starts the moment the active one completes.
//! - The latch keeps its value: completing a transfer advances the readable
//!   registers but not the latch, so a second length write without new
//!   addresses repeats the latched start (ares behaviour).
//!
//! Modeling choices, each a deterministic simplification of the hardware:
//! - Writing any of c0..c3 while DMA_FULL is set is refused. On hardware it
//!   overwrites the queued transfer; no correct software does that.
//! - A transfer lands atomically when its countdown reaches zero
//!   (`1 + bytes / 8` ticks, rounded up), like the PI and SI paths. Until
//!   then the address and length registers read their start values. DMA_FULL
//!   clears on that same tick (hardware drops it a few cycles early).
//! - CPU byte and halfword stores to DMEM/IMEM are refused: the RCP bus is
//!   32 bits wide and those writes are not modeled. Reads of every size work.

pub const DMEM_BASE: u32 = 0x0400_0000;
pub const IMEM_BASE: u32 = 0x0400_1000;
pub const MEM_END: u32 = 0x0400_2000;

pub const SP_BASE: u32 = 0x0404_0000;
pub const SP_MEM_ADDR: u32 = SP_BASE;
pub const SP_DRAM_ADDR: u32 = SP_BASE + 0x04;
pub const SP_RD_LEN: u32 = SP_BASE + 0x08;
pub const SP_WR_LEN: u32 = SP_BASE + 0x0C;
pub const SP_STATUS: u32 = SP_BASE + 0x10;
pub const SP_DMA_FULL: u32 = SP_BASE + 0x14;
pub const SP_DMA_BUSY: u32 = SP_BASE + 0x18;
pub const SP_SEMAPHORE: u32 = SP_BASE + 0x1C;
pub const SP_PC: u32 = 0x0408_0000;

/// MI_INTERRUPT bit 0.
pub const MI_SP: u32 = 1;

// SP_STATUS read bits.
pub const HALT: u32 = 1 << 0;
pub const BROKE: u32 = 1 << 1;
pub const DMA_BUSY: u32 = 1 << 2;
pub const DMA_FULL: u32 = 1 << 3;
pub const IO_FULL: u32 = 1 << 4;
pub const SINGLE_STEP: u32 = 1 << 5;
pub const INT_ON_BREAK: u32 = 1 << 6;
pub const SIG0: u32 = 1 << 7;
pub const SIG1: u32 = 1 << 8;
pub const SIG2: u32 = 1 << 9;
pub const SIG3: u32 = 1 << 10;
pub const SIG4: u32 = 1 << 11;
pub const SIG5: u32 = 1 << 12;
pub const SIG6: u32 = 1 << 13;
pub const SIG7: u32 = 1 << 14;

// SP_STATUS write bits. Signal n is cleared by bit 9 + 2n, set by bit 10 + 2n.
pub const CLR_HALT: u32 = 1 << 0;
pub const SET_HALT: u32 = 1 << 1;
pub const CLR_BROKE: u32 = 1 << 2;
pub const CLR_INTR: u32 = 1 << 3;
pub const SET_INTR: u32 = 1 << 4;
pub const CLR_SSTEP: u32 = 1 << 5;
pub const SET_SSTEP: u32 = 1 << 6;
pub const CLR_INTBREAK: u32 = 1 << 7;
pub const SET_INTBREAK: u32 = 1 << 8;
pub const fn clr_sig(n: u32) -> u32 {
    1 << (9 + 2 * n)
}
pub const fn set_sig(n: u32) -> u32 {
    1 << (10 + 2 * n)
}
const STATUS_WRITE_BITS: u32 = (1 << 25) - 1;
/// Status bits kept in state; BUSY/FULL derive from the DMA, IO_FULL is 0.
const STORED_STATUS: u32 = HALT | BROKE | SINGLE_STEP | INT_ON_BREAK | 0x7F80;

const MEM_ADDR_BITS: u32 = 0x1FF8;
const DRAM_ADDR_BITS: u32 = 0x00FF_FFF8;
/// Length register as stored: the skip field keeps only its 8-byte part.
const LEN_BITS: u32 = 0xFF8F_FFFF;

/// Fixed big-endian checkpoint layout: twelve u32 words (pc, next_pc,
/// status, semaphore, mem_addr, dram_addr, dma_len, dma_dir, dma_remaining,
/// vco, vcc, vce), then gpr, vpr, acc_hi, acc_md, acc_lo, dmem, imem, and
/// three u32 words for divider state (div_in, div_out, div_dp), then six u32
/// words for the DMA queue (latch_mem_addr, latch_dram_addr,
/// pending_mem_addr, pending_dram_addr, pending_len, pending_dir).
pub const STATE_BYTES: usize = LEGACY_STATE_BYTES + 6 * 4;
/// The layout before the DMA queue: everything up to the divider words.
/// `from_bytes` still reads it (latch = current addresses, nothing queued),
/// so older checkpoint formats can keep their fixed RSP block size.
pub const LEGACY_STATE_BYTES: usize = 48 + 32 * 4 + 32 * 16 + 3 * 16 + 4096 + 4096 + 12;

#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DmaDir {
    #[default]
    Idle = 0,
    ToRsp = 1,
    ToDram = 2,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd {
    //! Safe 128-bit Wasm SIMD (`i16x8` / `i32x4`) fast paths for RSP vector ops.
    //! Zero `unsafe`, integer-only, bit-identical to the scalar reference in `Rsp`.
    use std::arch::wasm32::*;

    #[inline(always)]
    pub(super) fn load(a: &[u16; 8]) -> v128 {
        // SAFETY: `[u16; 8]` is 16 contiguous initialized bytes; Wasm `v128.load` accepts any alignment.
        unsafe { v128_load(a.as_ptr().cast()) }
    }

    #[inline(always)]
    pub(super) fn store(v: v128) -> [u16; 8] {
        let mut out = [0u16; 8];
        // SAFETY: `[u16; 8]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
        unsafe { v128_store(out.as_mut_ptr().cast(), v) };
        out
    }

    #[inline(always)]
    pub(super) fn store_to(dst: &mut [u16; 8], v: v128) {
        // SAFETY: `[u16; 8]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
        unsafe { v128_store(dst.as_mut_ptr().cast(), v) };
    }

    #[inline(always)]
    pub(super) fn load_i32x4(v: &[i32; 4]) -> v128 {
        // SAFETY: `[i32; 4]` is 16 contiguous initialized bytes; Wasm `v128.load` accepts any alignment.
        unsafe { v128_load(v.as_ptr().cast()) }
    }

    #[inline(always)]
    pub(super) fn store_i32x4_to(dst: &mut [i32; 4], v: v128) {
        // SAFETY: `[i32; 4]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
        unsafe { v128_store(dst.as_mut_ptr().cast(), v) };
    }

    #[inline(always)]
    pub(super) fn pack_lo16(lo4: v128, hi4: v128) -> v128 {
        u16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(lo4, hi4)
    }

    #[inline(always)]
    pub(super) fn pack_hi16(lo4: v128, hi4: v128) -> v128 {
        u16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(lo4, hi4)
    }

    #[inline(always)]
    fn mask_from_u8(bits: u8) -> v128 {
        let b = u16x8_splat(bits as u16);
        let bit_pos = u16x8(1, 2, 4, 8, 16, 32, 64, 128);
        i16x8_ne(v128_and(b, bit_pos), i16x8_splat(0))
    }

    #[inline(always)]
    pub(super) fn load_be16_to(bytes: &[u8; 16], dst: &mut [u16; 8]) {
        // SAFETY: `[u8; 16]` and `[u16; 8]` are 16 contiguous bytes each; Wasm `v128.load/store` accept any alignment.
        unsafe {
            let v = v128_load(bytes.as_ptr().cast());
            let sw = u8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v);
            v128_store(dst.as_mut_ptr().cast(), sw);
        }
    }

    #[inline(always)]
    pub(super) fn load_be16_4_to(bytes: &[u8; 8], dst: &mut [u16; 4]) {
        // SAFETY: `[u8; 8]` and `[u16; 4]` are 8 contiguous bytes each.
        unsafe {
            let v = v128_load64_zero(bytes.as_ptr().cast());
            let sw = u8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15>(v, v);
            v128_store64_lane::<0>(sw, dst.as_mut_ptr().cast());
        }
    }

    #[inline(always)]
    pub(super) fn store_be16(lanes: &[u16; 8], out: &mut [u8; 16]) {
        let v = load(lanes);
        let sw = u8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v);
        // SAFETY: `[u8; 16]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
        unsafe { v128_store(out.as_mut_ptr().cast(), sw) };
    }

    #[inline(always)]
    pub(super) fn store_be16_4(lanes: &[u16; 4], out: &mut [u8; 8]) {
        // SAFETY: `[u16; 4]` and `[u8; 8]` are 8 contiguous bytes each.
        unsafe {
            let v = v128_load64_zero(lanes.as_ptr().cast());
            let sw = u8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 8, 9, 10, 11, 12, 13, 14, 15>(v, v);
            v128_store64_lane::<0>(sw, out.as_mut_ptr().cast());
        }
    }

    #[inline(always)]
    pub(super) fn vte(v: &[u16; 8], e: usize) -> v128 {
        let e = e & 15;
        if e < 2 {
            return load(v);
        }
        if e >= 8 {
            return u16x8_splat(v[e & 7]);
        }
        let vv = load(v);
        match e {
            2 => u16x8_shuffle::<0, 0, 2, 2, 4, 4, 6, 6>(vv, vv),
            3 => u16x8_shuffle::<1, 1, 3, 3, 5, 5, 7, 7>(vv, vv),
            4 => u16x8_shuffle::<0, 0, 0, 0, 4, 4, 4, 4>(vv, vv),
            5 => u16x8_shuffle::<1, 1, 1, 1, 5, 5, 5, 5>(vv, vv),
            6 => u16x8_shuffle::<2, 2, 2, 2, 6, 6, 6, 6>(vv, vv),
            _ => u16x8_shuffle::<3, 3, 3, 3, 7, 7, 7, 7>(vv, vv),
        }
    }

    /// Exact 48-bit multiply / multiply-accumulate operating directly on
    /// `acc_hi_md: [[i32; 4]; 2]` + `acc_lo: [u16; 8]` with zero pack/unpack shuffles.
    #[inline(always)]
    pub(super) fn multiply<const F: u32>(
        acc_hi_md: &mut [[i32; 4]; 2],
        acc_lo: &mut [u16; 8],
        vs: v128,
        vt: v128,
    ) -> v128 {
        if F & 8 == 0 {
            return match F {
                0x00 => {
                    let p_lo4 = i32x4_extmul_low_i16x8(vs, vt);
                    let p_hi4 = i32x4_extmul_high_i16x8(vs, vt);
                    let lo = i16x8_add(i16x8_shl(pack_lo16(p_lo4, p_hi4), 1), u16x8_splat(0x8000));
                    let r = i32x4_splat(0x4000);
                    let m_lo4 = i32x4_shr(i32x4_add(p_lo4, r), 15);
                    let m_hi4 = i32x4_shr(i32x4_add(p_hi4, r), 15);
                    store_i32x4_to(&mut acc_hi_md[0], m_lo4);
                    store_i32x4_to(&mut acc_hi_md[1], m_hi4);
                    store_to(acc_lo, lo);
                    i16x8_narrow_i32x4(m_lo4, m_hi4)
                }
                0x01 => {
                    let p_lo4 = i32x4_extmul_low_i16x8(vs, vt);
                    let p_hi4 = i32x4_extmul_high_i16x8(vs, vt);
                    let lo = i16x8_add(i16x8_shl(pack_lo16(p_lo4, p_hi4), 1), u16x8_splat(0x8000));
                    let r = i32x4_splat(0x4000);
                    let m_lo4 = i32x4_shr(i32x4_add(p_lo4, r), 15);
                    let m_hi4 = i32x4_shr(i32x4_add(p_hi4, r), 15);
                    store_i32x4_to(&mut acc_hi_md[0], m_lo4);
                    store_i32x4_to(&mut acc_hi_md[1], m_hi4);
                    store_to(acc_lo, lo);
                    let c = u16x8_narrow_i32x4(m_lo4, m_hi4);
                    v128_or(c, i16x8_shr(c, 15))
                }
                0x04 => {
                    let p_lo4 = u32x4_extmul_low_u16x8(vs, vt);
                    let p_hi4 = u32x4_extmul_high_u16x8(vs, vt);
                    let out = pack_hi16(p_lo4, p_hi4);
                    let z = i32x4_splat(0);
                    store_i32x4_to(&mut acc_hi_md[0], z);
                    store_i32x4_to(&mut acc_hi_md[1], z);
                    store_to(acc_lo, out);
                    out
                }
                0x05 => {
                    let p_lo4 = i32x4_mul(i32x4_extend_low_i16x8(vs), u32x4_extend_low_u16x8(vt));
                    let p_hi4 = i32x4_mul(i32x4_extend_high_i16x8(vs), u32x4_extend_high_u16x8(vt));
                    store_i32x4_to(&mut acc_hi_md[0], i32x4_shr(p_lo4, 16));
                    store_i32x4_to(&mut acc_hi_md[1], i32x4_shr(p_hi4, 16));
                    store_to(acc_lo, pack_lo16(p_lo4, p_hi4));
                    pack_hi16(p_lo4, p_hi4)
                }
                0x06 => {
                    let p_lo4 = i32x4_mul(u32x4_extend_low_u16x8(vs), i32x4_extend_low_i16x8(vt));
                    let p_hi4 = i32x4_mul(u32x4_extend_high_u16x8(vs), i32x4_extend_high_i16x8(vt));
                    let lo = pack_lo16(p_lo4, p_hi4);
                    store_i32x4_to(&mut acc_hi_md[0], i32x4_shr(p_lo4, 16));
                    store_i32x4_to(&mut acc_hi_md[1], i32x4_shr(p_hi4, 16));
                    store_to(acc_lo, lo);
                    lo
                }
                _ => {
                    let p_lo4 = i32x4_extmul_low_i16x8(vs, vt);
                    let p_hi4 = i32x4_extmul_high_i16x8(vs, vt);
                    store_i32x4_to(&mut acc_hi_md[0], p_lo4);
                    store_i32x4_to(&mut acc_hi_md[1], p_hi4);
                    store_to(acc_lo, i16x8_splat(0));
                    i16x8_narrow_i32x4(p_lo4, p_hi4)
                }
            };
        }

        let a_lo4 = load_i32x4(&acc_hi_md[0]);
        let a_hi4 = load_i32x4(&acc_hi_md[1]);
        if F == 0x0F {
            let s_lo4 = i32x4_add(a_lo4, i32x4_extmul_low_i16x8(vs, vt));
            let s_hi4 = i32x4_add(a_hi4, i32x4_extmul_high_i16x8(vs, vt));
            store_i32x4_to(&mut acc_hi_md[0], s_lo4);
            store_i32x4_to(&mut acc_hi_md[1], s_hi4);
            return i16x8_narrow_i32x4(s_lo4, s_hi4);
        }

        let alo = load(acc_lo);
        let (sum_lo4, sum_hi4, new_lo) = match F & 7 {
            0 | 1 => {
                let p_lo4 = i32x4_extmul_low_i16x8(vs, vt);
                let p_hi4 = i32x4_extmul_high_i16x8(vs, vt);
                let a_hi = u16x8_shr(alo, 1);
                let t_lo4 = i32x4_add(p_lo4, u32x4_extend_low_u16x8(a_hi));
                let t_hi4 = i32x4_add(p_hi4, u32x4_extend_high_u16x8(a_hi));
                let p_lo = i16x8_shl(pack_lo16(p_lo4, p_hi4), 1);
                let lo = i16x8_add(alo, p_lo);
                (
                    i32x4_add(a_lo4, i32x4_shr(t_lo4, 15)),
                    i32x4_add(a_hi4, i32x4_shr(t_hi4, 15)),
                    lo,
                )
            }
            4 => {
                let p_lo4 = u32x4_extmul_low_u16x8(vs, vt);
                let p_hi4 = u32x4_extmul_high_u16x8(vs, vt);
                let lo = i16x8_add(alo, pack_hi16(p_lo4, p_hi4));
                let c1 = u16x8_lt(lo, alo);
                (
                    i32x4_sub(a_lo4, i32x4_extend_low_i16x8(c1)),
                    i32x4_sub(a_hi4, i32x4_extend_high_i16x8(c1)),
                    lo,
                )
            }
            5 => {
                let p_lo4 = i32x4_mul(i32x4_extend_low_i16x8(vs), u32x4_extend_low_u16x8(vt));
                let p_hi4 = i32x4_mul(i32x4_extend_high_i16x8(vs), u32x4_extend_high_u16x8(vt));
                let t_lo4 = i32x4_add(p_lo4, u32x4_extend_low_u16x8(alo));
                let t_hi4 = i32x4_add(p_hi4, u32x4_extend_high_u16x8(alo));
                (
                    i32x4_add(a_lo4, i32x4_shr(t_lo4, 16)),
                    i32x4_add(a_hi4, i32x4_shr(t_hi4, 16)),
                    pack_lo16(t_lo4, t_hi4),
                )
            }
            _ => {
                let p_lo4 = i32x4_mul(u32x4_extend_low_u16x8(vs), i32x4_extend_low_i16x8(vt));
                let p_hi4 = i32x4_mul(u32x4_extend_high_u16x8(vs), i32x4_extend_high_i16x8(vt));
                let t_lo4 = i32x4_add(p_lo4, u32x4_extend_low_u16x8(alo));
                let t_hi4 = i32x4_add(p_hi4, u32x4_extend_high_u16x8(alo));
                (
                    i32x4_add(a_lo4, i32x4_shr(t_lo4, 16)),
                    i32x4_add(a_hi4, i32x4_shr(t_hi4, 16)),
                    pack_lo16(t_lo4, t_hi4),
                )
            }
        };

        store_i32x4_to(&mut acc_hi_md[0], sum_lo4);
        store_i32x4_to(&mut acc_hi_md[1], sum_hi4);
        store_to(acc_lo, new_lo);

        match F & 7 {
            0 | 5 => i16x8_narrow_i32x4(sum_lo4, sum_hi4),
            1 => {
                let c = u16x8_narrow_i32x4(sum_lo4, sum_hi4);
                v128_or(c, i16x8_shr(c, 15))
            }
            _ => {
                let hi_lim = i32x4_splat(0x7FFF);
                let lo_lim = i32x4_splat(-0x8000);
                let pos_ov = i16x8_narrow_i32x4(i32x4_gt(sum_lo4, hi_lim), i32x4_gt(sum_hi4, hi_lim));
                let neg_ov = i16x8_narrow_i32x4(i32x4_lt(sum_lo4, lo_lim), i32x4_lt(sum_hi4, lo_lim));
                v128_or(v128_andnot(new_lo, neg_ov), pos_ov)
            }
        }
    }

    #[inline(always)]
    pub(super) fn vadd_vsub(
        acc_lo: &mut [u16; 8],
        vs: v128,
        vt: v128,
        vco: u16,
        is_add: bool,
    ) -> v128 {
        if vco & 0xFF == 0 {
            if is_add {
                store_to(acc_lo, i16x8_add(vs, vt));
                return i16x8_add_sat(vs, vt);
            } else {
                store_to(acc_lo, i16x8_sub(vs, vt));
                return i16x8_sub_sat(vs, vt);
            }
        }
        let carry_mask = mask_from_u8(vco as u8);
        if is_add {
            store_to(acc_lo, i16x8_sub(i16x8_add(vs, vt), carry_mask));
            let lo = i16x8_min(vs, vt);
            let hi = i16x8_max(vs, vt);
            i16x8_add_sat(i16x8_sub_sat(lo, carry_mask), hi)
        } else {
            store_to(acc_lo, i16x8_add(i16x8_sub(vs, vt), carry_mask));
            let is_min = i16x8_eq(vs, i16x8_splat(i16::MIN));
            let vs1 = i16x8_add(vs, v128_andnot(carry_mask, is_min));
            let vt1 = i16x8_sub_sat(vt, v128_and(carry_mask, is_min));
            i16x8_sub_sat(vs1, vt1)
        }
    }

    #[inline(always)]
    pub(super) fn vabs(acc_lo: &mut [u16; 8], vs: v128, vt: v128) -> v128 {
        let zero = i16x8_splat(0);
        let s_neg = i16x8_lt(vs, zero);
        let s_zero = i16x8_eq(vs, zero);
        let neg_t = i16x8_neg(vt);
        let acc = v128_andnot(v128_bitselect(neg_t, vt, s_neg), s_zero);
        let clamped_neg_t = i16x8_sub_sat(zero, vt);
        let vd = v128_andnot(v128_bitselect(clamped_neg_t, vt, s_neg), s_zero);
        store_to(acc_lo, acc);
        vd
    }

    #[inline(always)]
    pub(super) fn vcmp(
        acc_lo: &mut [u16; 8],
        vs: v128,
        vt: v128,
        vco: u16,
        funct: u32,
    ) -> (v128, u16) {
        let take = if vco == 0 {
            match funct {
                0x20 => i16x8_lt(vs, vt),
                0x21 => i16x8_eq(vs, vt),
                0x22 => i16x8_ne(vs, vt),
                _ => i16x8_ge(vs, vt),
            }
        } else {
            let eq = i16x8_eq(vs, vt);
            let sign = mask_from_u8(vco as u8);
            let ne = mask_from_u8((vco >> 8) as u8);
            match funct {
                0x20 => v128_or(v128_and(v128_and(sign, ne), eq), i16x8_lt(vs, vt)),
                0x21 => v128_andnot(eq, ne),
                0x22 => v128_or(ne, v128_not(eq)),
                _ => v128_or(v128_andnot(eq, v128_and(sign, ne)), i16x8_gt(vs, vt)),
            }
        };
        let cc = i16x8_bitmask(take) as u16;
        let out = v128_bitselect(vs, vt, take);
        store_to(acc_lo, out);
        (out, cc)
    }

    #[inline(never)]
    pub(super) fn vcl(
        acc_lo: &mut [u16; 8],
        vs: v128,
        vt: v128,
        vco: u16,
        vcc: u16,
        vce: u8,
    ) -> (v128, u16) {
        let zero = i16x8_splat(0);
        let sign = mask_from_u8(vco as u8);
        let ne = mask_from_u8((vco >> 8) as u8);
        let ce = mask_from_u8(vce);
        let cc_lo = mask_from_u8(vcc as u8);
        let cc_hi = mask_from_u8((vcc >> 8) as u8);
        let sum = i16x8_add(vs, vt);
        let zero_sum = i16x8_eq(sum, zero);
        let no_carry = u16x8_ge(sum, vs);
        let le_calc = v128_bitselect(
            v128_or(zero_sum, no_carry),
            v128_and(zero_sum, no_carry),
            ce,
        );
        let new_cc_lo = v128_bitselect(le_calc, cc_lo, v128_andnot(sign, ne));
        let ge_calc = u16x8_ge(vs, vt);
        let new_cc_hi = v128_bitselect(ge_calc, cc_hi, v128_andnot(v128_not(sign), ne));
        let v_s = v128_bitselect(i16x8_neg(vt), vs, new_cc_lo);
        let v_u = v128_bitselect(vt, vs, new_cc_hi);
        let out = v128_bitselect(v_s, v_u, sign);
        let new_vcc = (i16x8_bitmask(new_cc_lo) as u16) | ((i16x8_bitmask(new_cc_hi) as u16) << 8);
        store_to(acc_lo, out);
        (out, new_vcc)
    }

    #[inline(never)]
    pub(super) fn vch(acc_lo: &mut [u16; 8], vs: v128, vt: v128) -> (v128, u16, u16, u8) {
        let zero = i16x8_splat(0);
        let sign = i16x8_lt(v128_xor(vs, vt), zero);
        let t_neg = i16x8_lt(vt, zero);
        let not_t = v128_not(vt);
        let s_ne_not_t = i16x8_ne(vs, not_t);
        // Opposite signs: x + y fits in signed i16 with no overflow.
        let r_add = i16x8_add(vs, vt);
        let le_s = i16x8_le(r_add, zero);
        let ce_m = v128_and(sign, i16x8_eq(r_add, i16x8_splat(-1)));
        let ne_s = v128_and(i16x8_ne(r_add, zero), s_ne_not_t);
        let v_s = v128_bitselect(i16x8_neg(vt), vs, le_s);
        // Same signs: x - y fits in signed i16 with no overflow.
        let r_sub = i16x8_sub(vs, vt);
        let ge_u = i16x8_ge(r_sub, zero);
        let ne_u = v128_and(i16x8_ne(r_sub, zero), s_ne_not_t);
        let v_u = v128_bitselect(vt, vs, ge_u);

        let le = v128_bitselect(le_s, t_neg, sign);
        let ge = v128_bitselect(t_neg, ge_u, sign);
        let ne = v128_bitselect(ne_s, ne_u, sign);
        let out = v128_bitselect(v_s, v_u, sign);
        let vco = (i16x8_bitmask(sign) as u16) | ((i16x8_bitmask(ne) as u16) << 8);
        let vcc = (i16x8_bitmask(le) as u16) | ((i16x8_bitmask(ge) as u16) << 8);
        let vce = i16x8_bitmask(ce_m) as u8;
        store_to(acc_lo, out);
        (out, vco, vcc, vce)
    }

    #[inline(never)]
    pub(super) fn vcr(acc_lo: &mut [u16; 8], vs: v128, vt: v128) -> (v128, u16) {
        let zero = i16x8_splat(0);
        let sign = i16x8_lt(v128_xor(vs, vt), zero);
        let t_neg = i16x8_lt(vt, zero);
        // Opposite signs: x + y + 1 <= 0 iff x + y < 0 (exact in i16).
        let le_s = i16x8_lt(i16x8_add(vs, vt), zero);
        let v_s = v128_bitselect(v128_not(vt), vs, le_s);
        // Same signs: x - y >= 0 (exact in i16).
        let ge_u = i16x8_ge(i16x8_sub(vs, vt), zero);
        let v_u = v128_bitselect(vt, vs, ge_u);
        let le = v128_bitselect(le_s, t_neg, sign);
        let ge = v128_bitselect(t_neg, ge_u, sign);
        let out = v128_bitselect(v_s, v_u, sign);
        let vcc = (i16x8_bitmask(le) as u16) | ((i16x8_bitmask(ge) as u16) << 8);
        store_to(acc_lo, out);
        (out, vcc)
    }

    #[inline(always)]
    pub(super) fn vaddc_vsubc(
        acc_lo: &mut [u16; 8],
        vs: v128,
        vt: v128,
        is_add: bool,
    ) -> (v128, u16) {
        if is_add {
            let sum = i16x8_add(vs, vt);
            let carry = i16x8_bitmask(u16x8_lt(sum, vs)) as u16;
            store_to(acc_lo, sum);
            (sum, carry)
        } else {
            let diff = i16x8_sub(vs, vt);
            let borrow = i16x8_bitmask(u16x8_lt(vs, vt)) as u16;
            let ne = i16x8_bitmask(i16x8_ne(vs, vt)) as u16;
            store_to(acc_lo, diff);
            (diff, borrow | (ne << 8))
        }
    }

    #[inline(always)]
    pub(super) fn vmrg(acc_lo: &mut [u16; 8], vs: v128, vt: v128, vcc: u16) -> v128 {
        let out = v128_bitselect(vs, vt, mask_from_u8(vcc as u8));
        store_to(acc_lo, out);
        out
    }

    #[inline(always)]
    pub(super) fn bitwise(acc_lo: &mut [u16; 8], vs: v128, vt: v128, funct: u32) -> v128 {
        let v = match funct {
            0x28 => v128_and(vs, vt),
            0x29 => v128_not(v128_and(vs, vt)),
            0x2A => v128_or(vs, vt),
            0x2B => v128_not(v128_or(vs, vt)),
            0x2C => v128_xor(vs, vt),
            _ => v128_not(v128_xor(vs, vt)),
        };
        store_to(acc_lo, v);
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RspFault {
    /// An instruction outside the supported set. Nothing changed.
    Unimplemented { pc: u16, instr: u32 },
    /// MTC0 with a value the register refuses (full DMA queue, conflicting status
    /// bits, read-only register). Nothing changed.
    BadRegisterWrite { pc: u16, reg: u8, value: u32 },
    /// An in-flight DMA no longer fits the RAM it was validated against.
    DmaOutOfRange,
}

/// The result of [`Rsp::run_quiet`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuietBatch {
    /// Quiet ticks completed.
    pub ticks: u64,
    /// RSP instructions those ticks executed.
    pub instrs: u64,
    /// Tick `ticks + 1` faulted. As in [`Rsp::tick_with_dpc`], its DMA
    /// countdown has advanced and its instruction changed nothing.
    pub fault: Option<RspFault>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TickOutcome {
    /// The MI interrupt word changed (BREAK with INT_ON_BREAK, MTC0 c4, or XBUS Sync_Full).
    pub mi_changed: bool,
    /// RDRAM bytes `[start, end)` a completed SP-to-DRAM transfer or XBUS RDP draw spans.
    pub dram_written: Option<(usize, usize)>,
    /// True when an RSP instruction executed on this tick.
    pub executed_instr: bool,
    /// True when an SP DMA transfer completed on this tick.
    pub dma_completed: bool,
}

/// Optional DPC (RDP command interface) bridge for RSP `MFC0`/`MTC0 c8..c15`.
pub trait DpcBus {
    /// Read DPC register `reg` (`0..8` for `c8..c15`).
    fn read_dpc(&self, reg: u32) -> Option<u32>;
    /// Write DPC register `reg` (`0..8`). `None` means no DPC bus attached (unimplemented);
    /// `Some(Err(()))` means a rejected register write; `Some(Ok(dirty))` succeeded.
    fn write_dpc(
        &mut self,
        reg: u32,
        value: u32,
        ram: &mut [u8],
        dmem: &[u8; 4096],
        mi_interrupt: &mut u32,
    ) -> Option<Result<Option<(usize, usize)>, ()>>;
}

struct NoDpc;
impl DpcBus for NoDpc {
    fn read_dpc(&self, _reg: u32) -> Option<u32> {
        None
    }
    fn write_dpc(
        &mut self,
        _reg: u32,
        _value: u32,
        _ram: &mut [u8],
        _dmem: &[u8; 4096],
        _mi_interrupt: &mut u32,
    ) -> Option<Result<Option<(usize, usize)>, ()>> {
        None
    }
}

const DRAM_SPACE: usize = 0x0100_0000;

/// One 2D transfer across the 24-bit SP_DRAM_ADDR space and a 4 KiB SP bank.
#[derive(Clone, Copy)]
struct Plan {
    bank: u32,
    off: usize,
    dram: usize,
    len: usize,
    count: usize,
    skip: usize,
}

impl Plan {
    fn new(mem_addr: u32, dram_addr: u32, reg: u32) -> Self {
        let len = ((reg & 0xFFF) | 7) as usize + 1;
        let count = ((reg >> 12) & 0xFF) as usize + 1;
        let skip = ((reg >> 20) & 0xFF8) as usize;
        let dram = (dram_addr & DRAM_ADDR_BITS) as usize;
        Self {
            bank: mem_addr & 0x1000,
            off: (mem_addr & 0xFF8) as usize,
            dram,
            len,
            count,
            skip,
        }
    }
    fn steps(&self) -> u32 {
        1 + (self.len * self.count).div_ceil(8) as u32
    }
    fn last_end(&self) -> usize {
        self.dram + (self.count - 1) * (self.len + self.skip) + self.len
    }
    /// Conservative in-RDRAM `[start, len)` span covered by this transfer,
    /// or `None` if every byte falls outside `[0, ram_len)`.
    fn dram_range(&self, ram_len: usize) -> Option<(usize, usize)> {
        if ram_len == 0 {
            return None;
        }
        let end = self.last_end();
        if end <= ram_len {
            Some((self.dram, end - self.dram))
        } else if end > DRAM_SPACE {
            // Transfer spans at most ~2.1 MiB (< DRAM_SPACE - 8 MiB), so wrapping
            // starts past installed RDRAM and lands at 0x0000_0000..wrap_end.
            let wrap_end = (end - DRAM_SPACE).min(ram_len);
            (wrap_end > 0).then_some((0, wrap_end))
        } else if self.dram < ram_len {
            Some((self.dram, ram_len - self.dram))
        } else {
            None
        }
    }
}

const SAFE_CAP: u16 = 4096;

#[derive(Debug)]
pub(crate) struct ImemCache {
    raw: Box<[u8; 4096]>,
    pub(crate) words: [u32; 1024],
    /// Pre-decoded compact 64-bit instructions:
    /// bits 0..8 = dense op tag (`0..=53`), 8..16 = `a`, 16..24 = `b`, 24..32 = `c`, 32..64 = `imm`.
    ops: [u64; 1024],
    /// Guaranteed lower bound on consecutive non-faulting quiet ticks starting at
    /// `pc = idx * 4` when not in a delay slot (`next_pc == (pc + 4) & 0xFFC`).
    pub(crate) safe_steps: [u16; 1024],
    /// Bitset of PCs where `safe_steps[idx]` is an exact upper bound (no dynamic path can
    /// execute more quiet steps than `safe_steps[idx]`), so speculative RSP-lead is pointless.
    exact_safe: [u64; 16],
    /// Guaranteed safe ticks before any unsafe op, conflicting indirect jump, or `jr_reg` write
    /// (treating leaf `JR rK` as returning to `gpr[jr_reg]`).
    jr_safe: [u16; 1024],
    /// Minimum ticks until a leaf `JR rK` (+ delay slot) is reached without overwriting `rK`
    /// (`SAFE_CAP` if unreachable).
    jr_dist: [u16; 1024],
    /// Unique GPR (`1..=31`) used by reachable leaf `JR rK`, or `0` if none/mixed.
    jr_reg: [u8; 1024],
    /// Full 4 KiB FNV-1a fingerprint of raw IMEM (used by LRU lookup).
    pub(crate) imem_hash: u64,
    /// FNV-1a fingerprint of executable (`0..jit_end`) IMEM words only (always non-zero).
    /// Two IMEMs with identical executable words and `jit_lut` emit byte-identical JIT Wasm
    /// and safely share the same compiled `jit_fn` even when trailing `.data`/`.bss` words differ.
    pub(crate) jit_code_hash: u64,
    /// Upper word bound (`<= 1024`) included in `jit_lut` and `jit_code_hash`.
    pub(crate) jit_end: usize,
    /// Map from word PC (`0..1023`) to JIT basic-block index (`-1` if not a block start).
    pub(crate) jit_lut: Box<[i16; 1024]>,
    /// Exact instruction count of the JIT basic block starting at word PC (`0` if not a valid
    /// compiled leader or `bid >= MAX_JIT_BLOCKS`). Lets callers test `rem >= blen` before
    /// entering `jit_fn`, eliminating wasted 0-step JIT entries and bail-PC tracking.
    pub(crate) jit_blen: [u8; 1024],
    /// Optional wasm32 `__indirect_function_table` index for the compiled JIT module (`0` = none).
    pub(crate) jit_fn: std::sync::atomic::AtomicU32,
    /// Quiet ticks executed on this microcode before JIT attachment (hotness filter).
    pub(crate) jit_hits: std::sync::atomic::AtomicU32,
    /// Static block leaders bitset (branches/jumps + long-run splits).
    base_leaders: [u64; 16],
    /// Dynamic `JR`/`JALR` leaders already baked into `jit_lut` / `jit_blen` / `jit_fn`.
    baked_leaders: [u64; 16],
    /// Newly observed safe non-leader PCs jumped to dynamically before/after JIT compile.
    extra_leaders: [std::sync::atomic::AtomicU64; 16],
    /// Count of post-JIT unmapped dynamic `JR` exits (triggers bounded recompile at threshold).
    extra_misses: std::sync::atomic::AtomicU16,
    /// Number of post-JIT leader recompiles performed for this microcode (capped at 2).
    recompiles: std::sync::atomic::AtomicU8,
    /// `1` when enough post-JIT dynamic leaders have been collected to request one recompile.
    recompile_ready: std::sync::atomic::AtomicU8,
    /// Per-PC adaptive cooldown skipping speculative RSP-lead when recent lead chunks gained
    /// fewer than 48 extra steps beyond `safe_steps` or rolled back early (purely transient
    /// deterministic heuristic, zero guest impact, cleared on IMEM reload / checkpoint restore).
    lead_skip: Box<[std::sync::atomic::AtomicU8; 1024]>,
    /// `1` while a speculative `run_quiet_lead` chunk is in flight; cleared on rollback.
    lead_pending: std::sync::atomic::AtomicU8,
    /// Leaky-bucket rollback-pressure counter (`0..=32`: `+2` on rollback, `-1` on commit).
    /// Backoff only engages when `>= 20` (sustained rollback storm), leaving normal real-game
    /// interrupts at full 768-step speculative horizons.
    lead_rb_credit: std::sync::atomic::AtomicU8,
    /// Global cooldown across arbitrary PCs under sustained early-exit rollbacks.
    lead_global_skip: std::sync::atomic::AtomicU8,
    /// `1` if any `lead_*` heuristic field has been mutated since creation/reset, allowing
    /// `reset_lead_heuristics` to return in O(1) on `restore_from` when untouched.
    lead_dirty: std::sync::atomic::AtomicU8,
    /// Adaptive speculative lead horizon (`192..=768`), shrunk under sustained rollback storms
    /// and regrown on committed leads.
    lead_cap: std::sync::atomic::AtomicU16,
}

impl Clone for ImemCache {
    fn clone(&self) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        Self {
            raw: self.raw.clone(),
            words: self.words,
            ops: self.ops,
            safe_steps: self.safe_steps,
            exact_safe: self.exact_safe,
            jr_safe: self.jr_safe,
            jr_dist: self.jr_dist,
            jr_reg: self.jr_reg,
            imem_hash: self.imem_hash,
            jit_code_hash: self.jit_code_hash,
            jit_end: self.jit_end,
            jit_lut: self.jit_lut.clone(),
            jit_blen: self.jit_blen,
            jit_fn: std::sync::atomic::AtomicU32::new(self.jit_fn.load(Relaxed)),
            jit_hits: std::sync::atomic::AtomicU32::new(self.jit_hits.load(Relaxed)),
            base_leaders: self.base_leaders,
            baked_leaders: self.baked_leaders,
            extra_leaders: std::array::from_fn(|i| {
                std::sync::atomic::AtomicU64::new(self.extra_leaders[i].load(Relaxed))
            }),
            extra_misses: std::sync::atomic::AtomicU16::new(self.extra_misses.load(Relaxed)),
            recompiles: std::sync::atomic::AtomicU8::new(self.recompiles.load(Relaxed)),
            recompile_ready: std::sync::atomic::AtomicU8::new(self.recompile_ready.load(Relaxed)),
            lead_skip: Box::new(std::array::from_fn(|_| std::sync::atomic::AtomicU8::new(0))),
            lead_pending: std::sync::atomic::AtomicU8::new(0),
            lead_rb_credit: std::sync::atomic::AtomicU8::new(0),
            lead_global_skip: std::sync::atomic::AtomicU8::new(0),
            lead_dirty: std::sync::atomic::AtomicU8::new(0),
            lead_cap: std::sync::atomic::AtomicU16::new(768),
        }
    }
}

impl ImemCache {
    #[inline]
    pub(crate) fn is_branch_or_jump(instr: u32) -> bool {
        match instr >> 26 {
            0 => matches!(instr & 63, 0x08 | 0x09),
            1..=7 => true,
            _ => false,
        }
    }

    /// Classify conditional-branch opcodes (`op` in `1 | 4..=7`) that are statically
    /// unconditional: `0` = conditional, `1` = always taken (`B`/`BGEZ $0`/`BLEZ $0`),
    /// `2` = never taken (`BNE $r,$r`/`BGTZ $0`/`BLTZ $0`), `3` = unconditional call (`BGEZAL $0`).
    /// @ref LLP 0003#d4
    #[inline]
    fn cond_branch_kind(w: u32) -> u8 {
        let op = w >> 26;
        let rs = (w >> 21) & 31;
        let rt = (w >> 16) & 31;
        match op {
            4 if rs == rt => 1,
            5 if rs == rt => 2,
            6 if rs == 0 => 1,
            7 if rs == 0 => 2,
            1 if rs == 0 => {
                if (rt & 1) == 0 {
                    2
                } else if (rt & 0x10) != 0 {
                    3
                } else {
                    1
                }
            }
            _ => 0,
        }
    }

    /// Returns `Some(rs)` (`1..=31`) if `instr` is `JR rs` (`op == 0, funct == 8, rs != 0`).
    #[inline]
    fn jr_src_reg(instr: u32) -> u8 {
        if (instr >> 26) == 0 && (instr & 63) == 8 {
            ((instr >> 21) & 31) as u8
        } else {
            0
        }
    }

    /// Conservatively true if `instr` can modify scalar GPR `reg` (`1..=31`).
    #[inline]
    fn writes_reg(instr: u32, reg: u8) -> bool {
        let r = u32::from(reg);
        match instr >> 26 {
            0 => match instr & 63 {
                0x08 => false, // JR
                _ => ((instr >> 11) & 31) == r, // SPECIAL ALU / shifts / JALR write rd
            },
            1 => r == 31 && matches!((instr >> 16) & 31, 16 | 17), // BLTZAL / BGEZAL
            2 | 4..=7 | 40..=47 | 50 | 58 => false, // J, cond branches, stores, LWC2/SWC2
            3 => r == 31, // JAL
            8..=15 | 32..=39 => ((instr >> 16) & 31) == r, // imm ALU, LUI, loads write rt
            16 => ((instr >> 21) & 31) == 0 && ((instr >> 16) & 31) == r, // MFC0 writes rt
            18 => matches!((instr >> 21) & 31, 0 | 2) && ((instr >> 16) & 31) == r, // MFC2/CFC2
            _ => true,
        }
    }

    /// True if `instr` is a defined RSP instruction (including non-quiet ops like
    /// `BREAK`, `MFC0`/`MTC0`, `LWC2`/`SWC2`, `COP2`). Words returning `false` are
    /// undefined opcodes (e.g. `.data`/`.bss` copied past the end of a `< 4 KiB` ucode).
    #[inline]
    fn is_defined_rsp_instr(instr: u32) -> bool {
        if Self::is_safe_quiet_instr(instr) {
            return true;
        }
        match instr >> 26 {
            0 => (instr & 63) == 0x0D, // BREAK
            0x10 => matches!((instr >> 21) & 31, 0 | 4) && ((instr >> 11) & 31) < 16,
            0x12 | 0x32 | 0x3A => true,
            _ => false,
        }
    }

    #[inline]
    fn is_safe_quiet_instr(instr: u32) -> bool {
        match instr >> 26 {
            0 => matches!(
                instr & 63,
                0x00 | 0x02 | 0x03 | 0x04 | 0x06 | 0x07 | 0x08 | 0x09 | 0x20..=0x27 | 0x2A | 0x2B
            ),
            1 => matches!((instr >> 16) & 31, 0x00 | 0x01 | 0x10 | 0x11),
            2..=15 => true,
            0x10 => {
                let rs = (instr >> 21) & 31;
                let rd = (instr >> 11) & 31;
                (rs == 0 && rd < 16) || (rs == 4 && matches!(rd, 0 | 1 | 7))
            }
            0x12 => {
                if instr & (1 << 25) != 0 {
                    matches!(
                        instr & 63,
                        0x00 | 0x01
                            | 0x04..=0x09
                            | 0x0C..=0x0F
                            | 0x10
                            | 0x11
                            | 0x13..=0x15
                            | 0x1D
                            | 0x20..=0x2D
                            | 0x30..=0x37
                            | 0x3F
                    )
                } else {
                    let rs = (instr >> 21) & 31;
                    let rd = (instr >> 11) & 31;
                    matches!(rs, 0 | 4) || (matches!(rs, 2 | 6) && rd <= 2)
                }
            }
            0x20 | 0x21 | 0x23 | 0x24 | 0x25 | 0x28 | 0x29 | 0x2B => true,
            0x32 => matches!((instr >> 11) & 31, 0..=9 | 11),
            0x3A => matches!((instr >> 11) & 31, 0..=11),
            _ => false,
        }
    }

    #[inline]
    fn pack_op(op: u8, a: u8, b: u8, c: u8, imm: u32) -> u64 {
        u64::from(op)
            | (u64::from(a) << 8)
            | (u64::from(b) << 16)
            | (u64::from(c) << 24)
            | (u64::from(imm) << 32)
    }

    fn decode_op(idx: usize, instr: u32) -> u64 {
        if instr == 0 {
            return 0;
        }
        if (instr >> 25) == 0x25 {
            return Self::pack_op(1, 0, 0, 0, instr);
        }
        let rs = ((instr >> 21) & 31) as u8;
        let rt = ((instr >> 16) & 31) as u8;
        let rd = ((instr >> 11) & 31) as u8;
        let simm = instr as i16 as i32 as u32;
        let uimm = instr & 0xFFFF;
        let br_target = (((idx as i32 + 1).wrapping_add(instr as i16 as i32) as usize) & 1023) as u32;
        let link = (((idx + 2) & 1023) << 2) as u32;
        match instr >> 26 {
            0 => {
                let funct = instr & 63;
                match funct {
                    0x08 => Self::pack_op(50, 0, rs, 0, 0), // JR
                    0x09 => Self::pack_op(51, rd, rs, 0, link), // JALR
                    _ if rd == 0 => 0,
                    0x00 => Self::pack_op(15, rd, rt, ((instr >> 6) & 31) as u8, 0), // SLL
                    0x02 => Self::pack_op(16, rd, rt, ((instr >> 6) & 31) as u8, 0), // SRL
                    0x03 => Self::pack_op(17, rd, rt, ((instr >> 6) & 31) as u8, 0), // SRA
                    0x04 => Self::pack_op(18, rd, rt, rs, 0), // SLLV
                    0x06 => Self::pack_op(19, rd, rt, rs, 0), // SRLV
                    0x07 => Self::pack_op(20, rd, rt, rs, 0), // SRAV
                    0x20 | 0x21 => Self::pack_op(13, rd, rs, rt, 0), // ADDU
                    0x22 | 0x23 => Self::pack_op(14, rd, rs, rt, 0), // SUBU
                    0x24 => Self::pack_op(21, rd, rs, rt, 0), // AND
                    0x25 => Self::pack_op(22, rd, rs, rt, 0), // OR
                    0x26 => Self::pack_op(23, rd, rs, rt, 0), // XOR
                    0x27 => Self::pack_op(24, rd, rs, rt, 0), // NOR
                    0x2A => Self::pack_op(25, rd, rs, rt, 0), // SLT
                    0x2B => Self::pack_op(26, rd, rs, rt, 0), // SLTU
                    _ => 0,
                }
            }
            1 => match rt {
                0x00 => Self::pack_op(45, rs, 0, 0, br_target), // BLTZ
                0x01 => Self::pack_op(46, rs, 0, 0, br_target), // BGEZ
                0x10 | 0x11 => Self::pack_op(47, rs, 0, rt & 1, br_target | (link << 16)),
                _ => 0,
            },
            2 => Self::pack_op(48, 0, 0, 0, instr & 1023), // J
            3 => Self::pack_op(49, 0, 0, 0, (instr & 1023) | (link << 16)), // JAL
            4 => Self::pack_op(41, rs, rt, 0, br_target), // BEQ
            5 => Self::pack_op(42, rs, rt, 0, br_target), // BNE
            6 => Self::pack_op(43, rs, 0, 0, br_target), // BLEZ
            7 => Self::pack_op(44, rs, 0, 0, br_target), // BGTZ
            8 | 9 => if rt == 0 { 0 } else { Self::pack_op(12, rt, rs, 0, simm) },
            0x0A => if rt == 0 { 0 } else { Self::pack_op(31, rt, rs, 0, simm) },
            0x0B => if rt == 0 { 0 } else { Self::pack_op(32, rt, rs, 0, simm) },
            0x0C => if rt == 0 { 0 } else { Self::pack_op(27, rt, rs, 0, uimm) },
            0x0D => if rt == 0 { 0 } else { Self::pack_op(28, rt, rs, 0, uimm) },
            0x0E => if rt == 0 { 0 } else { Self::pack_op(29, rt, rs, 0, uimm) },
            0x0F => if rt == 0 { 0 } else { Self::pack_op(30, rt, 0, 0, uimm << 16) },
            0x10 => {
                if rs == 0 {
                    if rd == 7 {
                        Self::pack_op(52, rt, 0, 7, 0)
                    } else if rt == 0 {
                        0
                    } else {
                        Self::pack_op(52, rt, 0, rd, 0)
                    }
                } else {
                    Self::pack_op(52, rt, 4, rd, 0)
                }
            }
            0x12 => Self::pack_op(53, rt, 0, 0, instr),
            0x20 => if rt == 0 { 0 } else { Self::pack_op(33, rt, rs, 0, simm) },
            0x21 => if rt == 0 { 0 } else { Self::pack_op(35, rt, rs, 0, simm) },
            0x23 => if rt == 0 { 0 } else { Self::pack_op(37, rt, rs, 0, simm) },
            0x24 => if rt == 0 { 0 } else { Self::pack_op(34, rt, rs, 0, simm) },
            0x25 => if rt == 0 { 0 } else { Self::pack_op(36, rt, rs, 0, simm) },
            0x28 => Self::pack_op(38, rt, rs, 0, simm),
            0x29 => Self::pack_op(39, rt, rs, 0, simm),
            0x2B => Self::pack_op(40, rt, rs, 0, simm),
            0x32 => {
                let lop = rd;
                let e = ((instr >> 7) & 15) as u8;
                let off = ((instr as i32) << 25 >> 25) as u32;
                let size = match lop { 0 => 1, 1 => 2, 2 => 4, 3 | 6 | 7 => 8, _ => 16 };
                let byte_off = off.wrapping_mul(size);
                if lop == 4 && e == 0 {
                    Self::pack_op(2, rt, rs, 0, byte_off)
                } else if lop == 3 && (e & 1) == 0 && e <= 8 {
                    Self::pack_op(4, rt, rs, e >> 1, byte_off)
                } else if lop == 2 && (e & 1) == 0 && e <= 12 {
                    Self::pack_op(6, rt, rs, e >> 1, byte_off)
                } else if lop == 1 && (e & 1) == 0 && e <= 14 {
                    Self::pack_op(8, rt, rs, e >> 1, byte_off)
                } else {
                    Self::pack_op(10, 0, rs, 0, instr)
                }
            }
            0x3A => {
                let sop = rd;
                let e = ((instr >> 7) & 15) as u8;
                let off = ((instr as i32) << 25 >> 25) as u32;
                let size = match sop { 0 => 1, 1 => 2, 2 => 4, 3 | 6 | 7 => 8, _ => 16 };
                let byte_off = off.wrapping_mul(size);
                if sop == 4 && e == 0 {
                    Self::pack_op(3, rt, rs, 0, byte_off)
                } else if sop == 3 && (e & 1) == 0 && e <= 8 {
                    Self::pack_op(5, rt, rs, e >> 1, byte_off)
                } else if sop == 2 && (e & 1) == 0 && e <= 12 {
                    Self::pack_op(7, rt, rs, e >> 1, byte_off)
                } else if sop == 1 && (e & 1) == 0 && e <= 14 {
                    Self::pack_op(9, rt, rs, e >> 1, byte_off)
                } else {
                    Self::pack_op(11, 0, rs, 0, instr)
                }
            }
            _ => 0,
        }
    }

    fn build(imem: &[u8; 4096]) -> Self {
        let mut words = [0u32; 1024];
        let mut ops = [0u64; 1024];
        let mut safe = [0u16; 1024];
        let mut valid = [false; 1024];
        let mut branch = [false; 1024];
        for i in 0..1024 {
            let a = i * 4;
            let w = u32::from_be_bytes([imem[a], imem[a + 1], imem[a + 2], imem[a + 3]]);
            words[i] = w;
            let ok = Self::is_safe_quiet_instr(w);
            valid[i] = ok;
            if ok {
                ops[i] = Self::decode_op(i, w);
                safe[i] = SAFE_CAP;
                branch[i] = Self::is_branch_or_jump(w);
            }
        }
        let mut first_ill = 1024usize;
        let mut ill_count = 0usize;
        for i in 0..1024 {
            if !valid[i] && !Self::is_defined_rsp_instr(words[i]) {
                if first_ill == 1024 {
                    first_ill = i;
                }
                ill_count += 1;
            }
        }
        let mut jit_end = 1024usize;
        if ill_count >= 2 && first_ill >= 64 {
            let mut jumps_past = false;
            let mut static_target = [false; 1024];
            for i in 0..first_ill {
                if valid[i] && branch[i] {
                    let w = words[i];
                    let target = match w >> 26 {
                        2 | 3 => Some((w as usize) & 1023),
                        1 | 4..=7 => {
                            let d = (i + 1) & 1023;
                            Some(((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023)
                        }
                        _ => None,
                    };
                    if let Some(t) = target {
                        if t >= first_ill {
                            jumps_past = true;
                            break;
                        }
                        static_target[t] = true;
                    }
                }
            }
            if !jumps_past {
                jit_end = first_ill;
                // @ref LLP 0003#d4 [implements]
                // A tail that looks like instructions can change on the next DMA.
                // Stop before static targets and preserve every branch delay slot.
                while jit_end > 64 {
                    let prev = jit_end - 1;
                    if !valid[prev] || branch[prev - 1] || static_target[prev] {
                        break;
                    }
                    jit_end = prev;
                }
            }
        }
        // Only the prefix is validated on cache reuse. Cut *all* paths into the
        // mutable tail before computing straight-line, branch and JR safe lengths.
        valid[jit_end..].fill(false);
        safe[jit_end..].fill(0);
        // Pass 1: Monotone backward fixed-point propagation (stopping at JR/JALR).
        loop {
            let mut changed = false;
            for i in (0..1024).rev() {
                if !valid[i] {
                    continue;
                }
                let d = (i + 1) & 1023;
                let w = words[i];
                let new_val = if !branch[i] {
                    safe[d].saturating_add(1).min(SAFE_CAP)
                } else if !valid[d] || branch[d] {
                    // Delay slot is unsafe or itself a branch: stop before it.
                    1
                } else {
                    match w >> 26 {
                        0 => 2, // JR / JALR: dynamic target after delay slot
                        2 | 3 => {
                            let target = (w as usize) & 1023;
                            safe[target].saturating_add(2).min(SAFE_CAP)
                        }
                        _ => {
                            // Conditional branch (REGIMM, BEQ..BGTZ)
                            let target = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                            let fall = (i + 2) & 1023;
                            let next_safe = match Self::cond_branch_kind(w) {
                                1 | 3 => safe[target],
                                2 => safe[fall],
                                _ => safe[target].min(safe[fall]),
                            };
                            next_safe.saturating_add(2).min(SAFE_CAP)
                        }
                    }
                };
                if new_val < safe[i] {
                    safe[i] = new_val;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let safe_raw = safe;
        // Pass 2a: Discover unique target GPR (`1..=31`) for leaf `JR rK` regions
        // (lattice: 0 = none, 1..=31 = unique reg, 255 = conflict/mixed).
        let mut jr_reg_lat = [0u8; 1024];
        for i in 0..1024 {
            if valid[i] && valid[(i + 1) & 1023] && !branch[(i + 1) & 1023] {
                let rs = Self::jr_src_reg(words[i]);
                if rs != 0 {
                    jr_reg_lat[i] = rs;
                }
            }
        }
        let merge_reg = |a: u8, b: u8| -> u8 {
            if a == 0 {
                b
            } else if b == 0 || a == b {
                a
            } else {
                255
            }
        };
        loop {
            let mut changed = false;
            for i in (0..1024).rev() {
                if !valid[i] || jr_reg_lat[i] == 255 {
                    continue;
                }
                let d = (i + 1) & 1023;
                let w = words[i];
                if Self::jr_src_reg(w) != 0 {
                    continue;
                }
                let prop = if !branch[i] {
                    let r = jr_reg_lat[d];
                    if r == 0 || r == 255 || Self::writes_reg(w, r) {
                        0
                    } else {
                        r
                    }
                } else if !valid[d] || branch[d] {
                    0
                } else {
                    match w >> 26 {
                        0 | 3 => 0, // non-JR indirect jump or JAL
                        2 => {
                            let r = jr_reg_lat[(w as usize) & 1023];
                            if r == 0 || r == 255 || Self::writes_reg(words[d], r) {
                                0
                            } else {
                                r
                            }
                        }
                        _ => {
                            let target = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                            let fall = (i + 2) & 1023;
                            let r = match Self::cond_branch_kind(w) {
                                1 => jr_reg_lat[target],
                                2 => jr_reg_lat[fall],
                                3 => 0, // BGEZAL $0 writes $ra like JAL
                                _ => merge_reg(jr_reg_lat[target], jr_reg_lat[fall]),
                            };
                            if r == 0 || r == 255 || Self::writes_reg(w, r) || Self::writes_reg(words[d], r) {
                                0
                            } else {
                                r
                            }
                        }
                    }
                };
                if prop != 0 {
                    let merged = merge_reg(jr_reg_lat[i], prop);
                    if merged != jr_reg_lat[i] {
                        jr_reg_lat[i] = merged;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut jr_reg = [0u8; 1024];
        for i in 0..1024 {
            if jr_reg_lat[i] >= 1 && jr_reg_lat[i] <= 31 {
                jr_reg[i] = jr_reg_lat[i];
            }
        }
        // Pass 2b: Monotone downward fixed-point for `(jr_safe, jr_dist)` along paths using `jr_reg[i]`.
        let mut jr_safe = [SAFE_CAP; 1024];
        let mut jr_dist = [SAFE_CAP; 1024];
        for i in 0..1024 {
            if !valid[i] {
                jr_safe[i] = 0;
            } else if jr_reg[i] == 0 {
                jr_safe[i] = safe_raw[i];
            } else if Self::jr_src_reg(words[i]) == jr_reg[i]
                && valid[(i + 1) & 1023]
                && !branch[(i + 1) & 1023]
            {
                jr_dist[i] = 2;
            }
        }
        loop {
            let mut changed = false;
            for i in (0..1024).rev() {
                let reg = jr_reg[i];
                if !valid[i] || reg == 0 {
                    continue;
                }
                let d = (i + 1) & 1023;
                let w = words[i];
                let (ns, nd) = if Self::jr_src_reg(w) == reg && valid[d] && !branch[d] {
                    (SAFE_CAP, 2)
                } else if Self::writes_reg(w, reg) {
                    (safe_raw[i], SAFE_CAP)
                } else if !branch[i] {
                    if jr_reg[d] == reg {
                        (
                            jr_safe[d].saturating_add(1).min(SAFE_CAP),
                            jr_dist[d].saturating_add(1).min(SAFE_CAP),
                        )
                    } else {
                        (safe_raw[d].saturating_add(1).min(SAFE_CAP), SAFE_CAP)
                    }
                } else if !valid[d] || branch[d] {
                    (1, SAFE_CAP)
                } else if Self::writes_reg(words[d], reg) {
                    (safe_raw[i], SAFE_CAP)
                } else {
                    match w >> 26 {
                        0 => (2, SAFE_CAP),
                        2 => {
                            let target = (w as usize) & 1023;
                            if jr_reg[target] == reg {
                                (
                                    jr_safe[target].saturating_add(2).min(SAFE_CAP),
                                    jr_dist[target].saturating_add(2).min(SAFE_CAP),
                                )
                            } else {
                                (safe_raw[target].saturating_add(2).min(SAFE_CAP), SAFE_CAP)
                            }
                        }
                        _ => {
                            let target = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                            let fall = (i + 2) & 1023;
                            match Self::cond_branch_kind(w) {
                                1 => {
                                    if jr_reg[target] == reg {
                                        (
                                            jr_safe[target].saturating_add(2).min(SAFE_CAP),
                                            jr_dist[target].saturating_add(2).min(SAFE_CAP),
                                        )
                                    } else {
                                        (safe_raw[target].saturating_add(2).min(SAFE_CAP), SAFE_CAP)
                                    }
                                }
                                2 => {
                                    if jr_reg[fall] == reg {
                                        (
                                            jr_safe[fall].saturating_add(2).min(SAFE_CAP),
                                            jr_dist[fall].saturating_add(2).min(SAFE_CAP),
                                        )
                                    } else {
                                        (safe_raw[fall].saturating_add(2).min(SAFE_CAP), SAFE_CAP)
                                    }
                                }
                                3 => (safe_raw[target].saturating_add(2).min(SAFE_CAP), SAFE_CAP),
                                _ => {
                                    let (ts, td) = if jr_reg[target] == reg {
                                        (jr_safe[target], jr_dist[target])
                                    } else {
                                        (safe_raw[target], SAFE_CAP)
                                    };
                                    let (fs, fd) = if jr_reg[fall] == reg {
                                        (jr_safe[fall], jr_dist[fall])
                                    } else {
                                        (safe_raw[fall], SAFE_CAP)
                                    };
                                    (
                                        ts.min(fs).saturating_add(2).min(SAFE_CAP),
                                        td.min(fd).saturating_add(2).min(SAFE_CAP),
                                    )
                                }
                            }
                        }
                    }
                };
                if ns < jr_safe[i] {
                    jr_safe[i] = ns;
                    changed = true;
                }
                if nd < jr_dist[i] {
                    jr_dist[i] = nd;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Pass 3: Re-propagate `safe` allowing `JAL` to see through leaf subroutines (`JR $ra`)
        // straight back to `fall = (i + 2) & 1023` when the delay slot does not overwrite `$ra`.
        let mut safe = [SAFE_CAP; 1024];
        for i in 0..1024 {
            if !valid[i] {
                safe[i] = 0;
            }
        }
        loop {
            let mut changed = false;
            for i in (0..1024).rev() {
                if !valid[i] {
                    continue;
                }
                let d = (i + 1) & 1023;
                let w = words[i];
                let new_val = if !branch[i] {
                    safe[d].saturating_add(1).min(SAFE_CAP)
                } else if !valid[d] || branch[d] {
                    1
                } else {
                    match w >> 26 {
                        0 => 2,
                        2 => {
                            let target = (w as usize) & 1023;
                            safe[target].saturating_add(2).min(SAFE_CAP)
                        }
                        3 => {
                            let target = (w as usize) & 1023;
                            let base = safe[target];
                            let fall = (i + 2) & 1023;
                            let best = if !Self::writes_reg(words[d], 31)
                                && jr_reg[target] == 31
                                && jr_dist[target] < SAFE_CAP
                            {
                                let through_leaf =
                                    jr_safe[target].min(jr_dist[target].saturating_add(safe[fall]));
                                base.max(through_leaf)
                            } else {
                                base
                            };
                            best.saturating_add(2).min(SAFE_CAP)
                        }
                        _ => {
                            let target = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                            let fall = (i + 2) & 1023;
                            let next_safe = match Self::cond_branch_kind(w) {
                                1 => safe[target],
                                2 => safe[fall],
                                3 => {
                                    let base = safe[target];
                                    if !Self::writes_reg(words[d], 31)
                                        && jr_reg[target] == 31
                                        && jr_dist[target] < SAFE_CAP
                                    {
                                        let through_leaf = jr_safe[target]
                                            .min(jr_dist[target].saturating_add(safe[fall]));
                                        base.max(through_leaf)
                                    } else {
                                        base
                                    }
                                }
                                _ => safe[target].min(safe[fall]),
                            };
                            next_safe.saturating_add(2).min(SAFE_CAP)
                        }
                    }
                };
                if new_val < safe[i] {
                    safe[i] = new_val;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Pass 4: Identify PCs where `safe[i]` is already an exact upper bound (every path
        // unconditionally hits an unsafe op in `safe[i]` steps, or `safe[i] == SAFE_CAP`).
        let mut exact = [false; 1024];
        for i in 0..1024 {
            if !valid[i] || safe[i] == SAFE_CAP {
                exact[i] = true;
            }
        }
        for _ in 0..64 {
            let mut changed = false;
            for i in (0..1024).rev() {
                if !valid[i] || safe[i] == SAFE_CAP {
                    continue;
                }
                let d = (i + 1) & 1023;
                let w = words[i];
                let ex = if !branch[i] {
                    exact[d]
                } else if !valid[d] || branch[d] {
                    true
                } else {
                    match w >> 26 {
                        0 => false, // JR / JALR
                        2 => exact[(w as usize) & 1023],
                        3 => {
                            let target = (w as usize) & 1023;
                            if jr_reg[target] == 0 {
                                exact[target]
                            } else {
                                false
                            }
                        }
                        _ => {
                            let target = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                            let fall = (i + 2) & 1023;
                            match Self::cond_branch_kind(w) {
                                1 => exact[target],
                                2 => exact[fall],
                                3 => false,
                                _ => safe[target] == safe[fall] && exact[target] && exact[fall],
                            }
                        }
                    }
                };
                if ex != exact[i] {
                    exact[i] = ex;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut exact_safe = [0u64; 16];
        for i in 0..1024 {
            if exact[i] {
                exact_safe[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let mut is_leader = [false; 1024];
        is_leader[0] = true;
        for i in 0..1024 {
            if !valid[i] {
                is_leader[(i + 1) & 1023] = true;
                continue;
            }
            if branch[i] {
                let d = (i + 1) & 1023;
                let fall = (i + 2) & 1023;
                is_leader[fall] = true;
                let w = words[i];
                match w >> 26 {
                    2 | 3 => {
                        is_leader[(w as usize) & 1023] = true;
                    }
                    1 | 4..=7 => {
                        let target = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                        is_leader[target] = true;
                    }
                    _ => {}
                }
            }
        }
        // Also mark word-aligned `0x1000..=0x1FFC` constants (any reg) and `0x0004..=0x0FFC`
        // constants loaded into `$ra` (`rt == 31`) via `ADDIU`/`ORI $r, $zero, imm` as block
        // leaders: RSP microcodes commonly load return/jump-table IMEM addresses this way.
        for i in 0..1024 {
            if !valid[i] {
                continue;
            }
            let w = words[i];
            let op = w >> 26;
            let rs = (w >> 21) & 31;
            if rs == 0 && (op == 9 || op == 13) {
                let rt = (w >> 16) & 31;
                let imm = w & 0xFFFF;
                let is_imem_imm = (imm & 3) == 0
                    && ((0x1000..=0x1FFC).contains(&imm)
                        || (rt == 31 && (0x0004..=0x0FFC).contains(&imm)));
                if is_imem_imm {
                    let t = ((imm >> 2) & 1023) as usize;
                    if valid[t] {
                        is_leader[t] = true;
                    }
                }
            }
        }
        // Straight-line splitting is handled in `compute_lut_and_blen`: self-loops stay intact
        // up to 32 instructions (preserving `loop $self` + mutable GPR/VPR pinning), while
        // non-loop straight-line runs split at 24 instructions to minimize `rem < blen` fallbacks
        // into `run_quiet_core`.
        let mut base_leaders = [0u64; 16];
        for i in 0..jit_end {
            if is_leader[i] {
                base_leaders[i >> 6] |= 1u64 << (i & 63);
            }
        }
        let (jit_lut, jit_blen) = Self::compute_lut_and_blen(&words, &safe, jit_end, &base_leaders);
        let imem_hash = Self::hash_imem(imem);
        let mut ch = (0xcbf2_9ce4_8422_2325u64 ^ (jit_end as u64)).wrapping_mul(0x100_0000_01b3);
        for i in 0..jit_end {
            let v = if safe[i] > 0 { u64::from(words[i]) | (1u64 << 32) } else { 0 };
            ch = (ch ^ v ^ ((jit_lut[i] as u16 as u64) << 40)).wrapping_mul(0x100_0000_01b3);
        }
        let jit_code_hash = if ch == 0 { 1 } else { ch };
        Self {
            raw: Box::new(*imem),
            words,
            ops,
            safe_steps: safe,
            exact_safe,
            jr_safe,
            jr_dist,
            jr_reg,
            imem_hash,
            jit_code_hash,
            jit_end,
            jit_lut,
            jit_blen,
            jit_fn: std::sync::atomic::AtomicU32::new(0),
            jit_hits: std::sync::atomic::AtomicU32::new(0),
            base_leaders,
            baked_leaders: [0u64; 16],
            extra_leaders: std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0)),
            extra_misses: std::sync::atomic::AtomicU16::new(0),
            recompiles: std::sync::atomic::AtomicU8::new(0),
            recompile_ready: std::sync::atomic::AtomicU8::new(0),
            lead_skip: Box::new(std::array::from_fn(|_| std::sync::atomic::AtomicU8::new(0))),
            lead_pending: std::sync::atomic::AtomicU8::new(0),
            lead_rb_credit: std::sync::atomic::AtomicU8::new(0),
            lead_global_skip: std::sync::atomic::AtomicU8::new(0),
            lead_dirty: std::sync::atomic::AtomicU8::new(0),
            lead_cap: std::sync::atomic::AtomicU16::new(768),
        }
    }

    fn is_self_loop_start(
        words: &[u32; 1024],
        safe: &[u16; 1024],
        jit_end: usize,
        leaders: &[u64; 16],
        start_pc: usize,
    ) -> bool {
        let mut cur = start_pc;
        let mut body = 0usize;
        loop {
            let w = words[cur];
            if Self::is_branch_or_jump(w) {
                let bop = w >> 26;
                if matches!(bop, 1 | 4..=7) {
                    let d = (cur + 1) & 1023;
                    if safe[d] > 0 && !Self::is_branch_or_jump(words[d]) {
                        let tgt = ((d as i32).wrapping_add(w as i16 as i32) as usize) & 1023;
                        return tgt == start_pc;
                    }
                }
                return false;
            }
            body += 1;
            let next = (cur + 1) & 1023;
            if next == 0 || next >= jit_end || safe[next] == 0 || body >= 32 {
                return false;
            }
            if ((leaders[next >> 6] >> (next & 63)) & 1) != 0 {
                return false;
            }
            cur = next;
        }
    }

    fn compute_lut_and_blen(
        words: &[u32; 1024],
        safe: &[u16; 1024],
        jit_end: usize,
        leaders: &[u64; 16],
    ) -> (Box<[i16; 1024]>, [u8; 1024]) {
        // Keep tight self-loops intact up to 32 body instructions so `rsp_jit` emits `loop $self`
        // with pinned mutable GPRs/VPRs, while splitting non-loop straight-line runs at 24
        // instructions so short RSP chunks rarely fall into `run_quiet_core` (`rem < blen`).
        let mut eff_leaders = *leaders;
        let mut i = 0usize;
        while i < jit_end {
            if ((eff_leaders[i >> 6] >> (i & 63)) & 1) == 0 || safe[i] == 0 {
                i += 1;
                continue;
            }
            if Self::is_branch_or_jump(words[i]) {
                i += 1;
                continue;
            }
            let cap = if Self::is_self_loop_start(words, safe, jit_end, &eff_leaders, i) {
                32
            } else {
                24
            };
            let mut cur = i;
            let mut body_len = 0usize;
            loop {
                if Self::is_branch_or_jump(words[cur]) {
                    break;
                }
                body_len += 1;
                let next = (cur + 1) & 1023;
                if next == 0 || next >= jit_end || safe[next] == 0 {
                    break;
                }
                if ((eff_leaders[next >> 6] >> (next & 63)) & 1) != 0 {
                    break;
                }
                if body_len >= cap {
                    eff_leaders[next >> 6] |= 1u64 << (next & 63);
                    break;
                }
                cur = next;
            }
            i += 1;
        }
        let mut jit_lut = Box::new([-1i16; 1024]);
        let mut blk_id = 0i16;
        for i in 0..jit_end {
            if ((eff_leaders[i >> 6] >> (i & 63)) & 1) != 0 && safe[i] > 0 {
                jit_lut[i] = blk_id;
                blk_id += 1;
            }
        }
        let mut jit_blen = [0u8; 1024];
        for start_pc in 0..jit_end {
            let bid = jit_lut[start_pc];
            if bid < 0 || (bid as usize) >= 600 {
                continue;
            }
            let mut body_len = 0usize;
            let mut cur = start_pc;
            let blen = loop {
                if Self::is_branch_or_jump(words[cur]) {
                    let d = (cur + 1) & 1023;
                    if safe[d] > 0 && !Self::is_branch_or_jump(words[d]) {
                        break body_len + 2;
                    }
                    break body_len + 1;
                }
                body_len += 1;
                let next = (cur + 1) & 1023;
                if next == 0
                    || next >= jit_end
                    || jit_lut[next] >= 0
                    || safe[next] == 0
                    || body_len >= 32
                {
                    break body_len;
                }
                cur = next;
            };
            jit_blen[start_pc] = blen as u8;
        }
        (jit_lut, jit_blen)
    }

    #[allow(dead_code)]
    #[inline(always)]
    fn record_extra_leader(&self, pc_i: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if pc_i >= self.jit_end || self.safe_steps[pc_i] == 0 {
            return;
        }
        if Self::is_branch_or_jump(self.words[pc_i]) {
            let d = (pc_i + 1) & 1023;
            if self.safe_steps[d] == 0 || Self::is_branch_or_jump(self.words[d]) {
                return;
            }
        }
        let bit = 1u64 << (pc_i & 63);
        let word = &self.extra_leaders[pc_i >> 6];
        let prev = word.load(Relaxed);
        if (prev & bit) == 0 {
            word.store(prev | bit, Relaxed);
        }
    }

    #[allow(dead_code)]
    #[inline]
    fn merged_extra_leaders(&self) -> [u64; 16] {
        use std::sync::atomic::Ordering::Relaxed;
        std::array::from_fn(|i| self.baked_leaders[i] | self.extra_leaders[i].load(Relaxed))
    }

    #[allow(dead_code)]
    #[inline]
    fn has_unbaked_leaders(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        for i in 0..16 {
            if (self.extra_leaders[i].load(Relaxed) & !self.baked_leaders[i]) != 0 {
                return true;
            }
        }
        false
    }

    #[allow(dead_code)]
    #[cold]
    #[inline(never)]
    fn record_post_jit_leader(&self, pc_i: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        let rc = self.recompiles.load(Relaxed);
        if rc >= 2 {
            return;
        }
        self.record_extra_leader(pc_i);
        let m = self.extra_misses.load(Relaxed).saturating_add(1);
        self.extra_misses.store(m, Relaxed);
        let thresh = if rc == 0 { 8 } else { 32 };
        if m >= thresh && self.has_unbaked_leaders() {
            self.recompile_ready.store(1, Relaxed);
        }
    }

    #[allow(dead_code)]
    #[inline]
    fn needs_jit_compile(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        (self.jit_fn.load(Relaxed) == 0 && self.jit_hits.load(Relaxed) >= Rsp::JIT_HOT_THRESHOLD)
            || self.recompile_ready.load(Relaxed) != 0
    }

    #[allow(dead_code)]
    fn pending_jit_hash(&self) -> u64 {
        let merged = self.merged_extra_leaders();
        let mut any = 0u64;
        for &m in &merged {
            any |= m;
        }
        if any == 0 {
            return self.jit_code_hash;
        }
        let mut h = self.jit_code_hash;
        for &m in &merged {
            h = (h ^ m).wrapping_mul(0x100_0000_01b3);
        }
        if h == 0 { 1 } else { h }
    }

    #[allow(dead_code)]
    fn rebuild_with_extra_leaders(&self) -> Self {
        let merged = self.merged_extra_leaders();
        let leaders: [u64; 16] = std::array::from_fn(|i| self.base_leaders[i] | merged[i]);
        let (jit_lut, jit_blen) =
            Self::compute_lut_and_blen(&self.words, &self.safe_steps, self.jit_end, &leaders);
        Self {
            raw: self.raw.clone(),
            words: self.words,
            ops: self.ops,
            safe_steps: self.safe_steps,
            exact_safe: self.exact_safe,
            jr_safe: self.jr_safe,
            jr_dist: self.jr_dist,
            jr_reg: self.jr_reg,
            imem_hash: self.imem_hash,
            jit_code_hash: self.jit_code_hash,
            jit_end: self.jit_end,
            jit_lut,
            jit_blen,
            jit_fn: std::sync::atomic::AtomicU32::new(0),
            jit_hits: std::sync::atomic::AtomicU32::new(Rsp::JIT_HOT_THRESHOLD),
            base_leaders: self.base_leaders,
            baked_leaders: merged,
            extra_leaders: std::array::from_fn(|i| std::sync::atomic::AtomicU64::new(merged[i])),
            extra_misses: std::sync::atomic::AtomicU16::new(0),
            recompiles: std::sync::atomic::AtomicU8::new(
                self.recompiles
                    .load(std::sync::atomic::Ordering::Relaxed)
                    .saturating_add(u8::from(
                        self.jit_fn.load(std::sync::atomic::Ordering::Relaxed) != 0,
                    )),
            ),
            recompile_ready: std::sync::atomic::AtomicU8::new(0),
            lead_skip: Box::new(std::array::from_fn(|_| std::sync::atomic::AtomicU8::new(0))),
            lead_pending: std::sync::atomic::AtomicU8::new(0),
            lead_rb_credit: std::sync::atomic::AtomicU8::new(0),
            lead_global_skip: std::sync::atomic::AtomicU8::new(0),
            lead_dirty: std::sync::atomic::AtomicU8::new(0),
            lead_cap: std::sync::atomic::AtomicU16::new(768),
        }
    }

    /// Clear transient speculative-lead backoff heuristics (called on checkpoint/rollback restore).
    #[inline]
    pub(crate) fn reset_lead_heuristics(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.lead_pending.store(0, Relaxed);
        if self.lead_dirty.swap(0, Relaxed) == 0 {
            return;
        }
        self.lead_rb_credit.store(0, Relaxed);
        self.lead_global_skip.store(0, Relaxed);
        self.lead_cap.store(768, Relaxed);
        for slot in self.lead_skip.iter() {
            if slot.load(Relaxed) != 0 {
                slot.store(0, Relaxed);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn lead_diag(&self) -> (u8, u8) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.lead_rb_credit.load(Relaxed), self.lead_dirty.load(Relaxed))
    }

    /// Exact equality of all executable instructions & base layout (independent of dynamic
    /// `baked_leaders` so newly populated caches can inherit an existing compiled JIT + layout).
    fn base_code_eq(&self, other: &Self) -> bool {
        if self.jit_code_hash != other.jit_code_hash || self.jit_end != other.jit_end {
            return false;
        }
        for i in 0..self.jit_end {
            let a = self.safe_steps[i] > 0;
            let b = other.safe_steps[i] > 0;
            if a != b || (a && self.words[i] != other.words[i]) {
                return false;
            }
        }
        true
    }

    /// Exact equality of all executable instructions & block layout relevant to `rsp_jit::emit_wasm`.
    fn jit_code_eq(&self, other: &Self) -> bool {
        self.base_code_eq(other) && *self.jit_lut == *other.jit_lut
    }

    #[inline]
    fn eq_imem_prefix(a: &[u8; 4096], b: &[u8; 4096], bytes: usize) -> bool {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let vecs = bytes >> 4;
            let pa = a.as_ptr() as *const v128;
            let pb = b.as_ptr() as *const v128;
            let mut diff = u32x4_splat(0);
            let mut i = 0usize;
            while i + 4 <= vecs {
                unsafe {
                    let d0 = v128_xor(v128_load(pa.add(i)), v128_load(pb.add(i)));
                    let d1 = v128_xor(v128_load(pa.add(i + 1)), v128_load(pb.add(i + 1)));
                    let d2 = v128_xor(v128_load(pa.add(i + 2)), v128_load(pb.add(i + 2)));
                    let d3 = v128_xor(v128_load(pa.add(i + 3)), v128_load(pb.add(i + 3)));
                    diff = v128_or(diff, v128_or(v128_or(d0, d1), v128_or(d2, d3)));
                }
                i += 4;
            }
            while i < vecs {
                unsafe {
                    diff = v128_or(diff, v128_xor(v128_load(pa.add(i)), v128_load(pb.add(i))));
                }
                i += 1;
            }
            if v128_any_true(diff) {
                return false;
            }
            let tail = vecs << 4;
            a[tail..bytes] == b[tail..bytes]
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            a[..bytes] == b[..bytes]
        }
    }

    #[inline]
    fn eq_imem(a: &[u8; 4096], b: &[u8; 4096]) -> bool {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let pa = a.as_ptr() as *const v128;
            let pb = b.as_ptr() as *const v128;
            let mut diff = u32x4_splat(0);
            let mut i = 0usize;
            while i < 256 {
                unsafe {
                    let d0 = v128_xor(v128_load(pa.add(i)), v128_load(pb.add(i)));
                    let d1 = v128_xor(v128_load(pa.add(i + 1)), v128_load(pb.add(i + 1)));
                    let d2 = v128_xor(v128_load(pa.add(i + 2)), v128_load(pb.add(i + 2)));
                    let d3 = v128_xor(v128_load(pa.add(i + 3)), v128_load(pb.add(i + 3)));
                    diff = v128_or(diff, v128_or(v128_or(d0, d1), v128_or(d2, d3)));
                }
                i += 4;
            }
            !v128_any_true(diff)
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            *a == *b
        }
    }

    #[inline]
    fn hash_imem(imem: &[u8; 4096]) -> u64 {
        // Full 4 KiB 4-lane unrolled fingerprint (never 0); exact byte equality is checked on hit.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let p = imem.as_ptr() as *const v128;
            let k0 = i32x4_splat(0x9e37_79b1u32 as i32);
            let k1 = i32x4_splat(0x85eb_ca77u32 as i32);
            let mut h0 = i32x4(0x243f_6a88, 0x85a3_08d3u32 as i32, 0x1319_8a2e, 0x0370_7344);
            let mut h1 = i32x4(0xa409_3822u32 as i32, 0x299f_31d0, 0x082e_fa98, 0xec4e_6c89u32 as i32);
            let mut i = 0usize;
            while i < 256 {
                unsafe {
                    let v0 = v128_load(p.add(i));
                    let v1 = v128_load(p.add(i + 1));
                    let v2 = v128_load(p.add(i + 2));
                    let v3 = v128_load(p.add(i + 3));
                    h0 = i32x4_add(i32x4_mul(v128_xor(h0, v0), k0), v2);
                    h1 = i32x4_add(i32x4_mul(v128_xor(h1, v1), k1), v3);
                }
                i += 4;
            }
            let mix = v128_xor(h0, i32x4_shl(h1, 7));
            let lo = u64x2_extract_lane::<0>(mix);
            let hi = u64x2_extract_lane::<1>(mix);
            let h = lo ^ hi.rotate_left(29).wrapping_mul(0x100_0000_01b3);
            if h == 0 { 1 } else { h }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            const P: u64 = 0x100_0000_01b3;
            let mut h0 = 0xcbf2_9ce4_8422_2325u64;
            let mut h1 = 0x8422_2325_cbf2_9ce4u64;
            let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
            let mut h3 = 0x517c_c1b7_2722_0a95u64;
            let (chunks, _) = imem.as_chunks::<32>();
            for c in chunks {
                let w0 = u64::from_ne_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                let w1 = u64::from_ne_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
                let w2 = u64::from_ne_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
                let w3 = u64::from_ne_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
                h0 = (h0 ^ w0).wrapping_mul(P);
                h1 = (h1 ^ w1).wrapping_mul(P);
                h2 = (h2 ^ w2).wrapping_mul(P);
                h3 = (h3 ^ w3).wrapping_mul(P);
            }
            let h = ((h0 ^ h1.rotate_left(13)).wrapping_mul(P)) ^ ((h2 ^ h3.rotate_left(29)).wrapping_mul(P));
            if h == 0 { 1 } else { h }
        }
    }

    #[allow(dead_code)]
    #[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline(always)]
    pub(crate) fn is_exact_safe(&self, pc: u16, next_pc: u16) -> bool {
        if next_pc != (pc.wrapping_add(4) & 0xFFC) {
            return false;
        }
        let idx = (pc as usize >> 2) & 1023;
        (self.exact_safe[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Lower bound on consecutive non-faulting quiet ticks from `(pc, next_pc)`.
    /// Handles both sequential flow and a safe non-branch delay slot.
    #[inline]
    fn safe_steps_from(&self, pc: u16, next_pc: u16) -> u16 {
        let idx = (pc as usize >> 2) & 1023;
        if next_pc == (pc.wrapping_add(4) & 0xFFC) {
            return self.safe_steps[idx];
        }
        if self.safe_steps[idx] > 0 && !Self::is_branch_or_jump(self.words[idx]) {
            let target_idx = (next_pc as usize >> 2) & 1023;
            return self.safe_steps[target_idx].saturating_add(1).min(SAFE_CAP);
        }
        0
    }
}

pub(crate) struct ImemCacheSlot {
    active: Option<std::sync::Arc<ImemCache>>,
    lru: Option<Box<[Option<(u64, std::sync::Arc<ImemCache>)>; 64]>>,
    staged_jit: Option<std::sync::Arc<ImemCache>>,
}

impl Clone for ImemCacheSlot {
    #[inline]
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl Default for ImemCacheSlot {
    #[inline]
    fn default() -> Self {
        Self {
            active: None,
            lru: None,
            staged_jit: None,
        }
    }
}

impl ImemCacheSlot {
    #[inline]
    fn invalidate(&mut self) {
        self.active = None;
    }

    #[inline(never)]
    fn populate(&mut self, imem: &[u8; 4096]) -> &std::sync::Arc<ImemCache> {
        let lru = self
            .lru
            .get_or_insert_with(|| Box::new(std::array::from_fn(|_| None)));
        let h = ImemCache::hash_imem(imem);
        if let Some((eh, ref c)) = lru[0] {
            if eh == h && ImemCache::eq_imem(&c.raw, imem) {
                self.active = Some(c.clone());
                return self.active.as_ref().unwrap();
            }
        }
        for i in 1..lru.len() {
            let Some((eh, ref c)) = lru[i] else {
                break;
            };
            if eh == h && ImemCache::eq_imem(&c.raw, imem) {
                let hit = lru[i].take().unwrap();
                for j in (1..=i).rev() {
                    lru[j] = lru[j - 1].take();
                }
                self.active = Some(hit.1.clone());
                lru[0] = Some(hit);
                return self.active.as_ref().unwrap();
            }
        }
        // Fast prefix match for `<4 KiB` microcodes whose trailing non-code bytes changed in RDRAM.
        for i in 0..lru.len() {
            let Some((_, ref c)) = lru[i] else {
                break;
            };
            if c.jit_end < 1024 && ImemCache::eq_imem_prefix(&c.raw, imem, c.jit_end * 4) {
                let hit = lru[i].take().unwrap();
                for j in (1..=i).rev() {
                    lru[j] = lru[j - 1].take();
                }
                self.active = Some(hit.1.clone());
                lru[0] = Some(hit);
                return self.active.as_ref().unwrap();
            }
        }
        let mut built_raw = ImemCache::build(imem);
        let mut replace_slot = None;
        for (i, slot) in lru.iter().enumerate() {
            if let Some((_, ref existing)) = slot {
                if built_raw.base_code_eq(existing) {
                    if existing.baked_leaders != [0u64; 16] {
                        built_raw.jit_lut = existing.jit_lut.clone();
                        built_raw.jit_blen = existing.jit_blen;
                        built_raw.baked_leaders = existing.baked_leaders;
                        for k in 0..16 {
                            built_raw.extra_leaders[k].store(
                                existing.extra_leaders[k]
                                    .load(std::sync::atomic::Ordering::Relaxed),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                        }
                    }
                    let fn_idx = existing.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
                    if fn_idx != 0 {
                        built_raw
                            .jit_fn
                            .store(fn_idx, std::sync::atomic::Ordering::Relaxed);
                    } else {
                        let hits = existing.jit_hits.load(std::sync::atomic::Ordering::Relaxed);
                        built_raw
                            .jit_hits
                            .store(hits, std::sync::atomic::Ordering::Relaxed);
                    }
                    if built_raw.jit_end < 1024 {
                        replace_slot = Some(i);
                    }
                    break;
                }
            }
        }
        let built = std::sync::Arc::new(built_raw);
        let shift_end = replace_slot.unwrap_or(lru.len() - 1);
        for j in (1..=shift_end).rev() {
            lru[j] = lru[j - 1].take();
        }
        lru[0] = Some((h, built.clone()));
        self.active = Some(built);
        self.active.as_ref().unwrap()
    }

    #[inline]
    fn get_or_build(&mut self, imem: &[u8; 4096]) -> &std::sync::Arc<ImemCache> {
        if self.active.is_some() {
            return self.active.as_ref().unwrap();
        }
        self.populate(imem)
    }
}

impl PartialEq for ImemCacheSlot {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for ImemCacheSlot {}
impl std::fmt::Debug for ImemCacheSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ImemCacheSlot")
    }
}

/// Cached read-only snapshot of DPC registers (`START`, `END`, `CURRENT`, `STATUS|END_VALID`)
/// refreshed before quiet RSP bursts. Transient: ignored by `PartialEq` and checkpoints.
#[repr(transparent)]
#[derive(Clone, Default)]
struct DpcRegsCache([u32; 4]);

impl PartialEq for DpcRegsCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for DpcRegsCache {}
impl std::fmt::Debug for DpcRegsCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DpcRegsCache")
    }
}

#[derive(Clone)]
pub(crate) struct RspQuietSnap {
    dmem: [u8; 4096],
    gpr: [u32; 32],
    vpr: [[u16; 8]; 32],
    acc_hi_md: [[i32; 4]; 2],
    acc_lo: [u16; 8],
    pc: u16,
    next_pc: u16,
    vco: u16,
    vcc: u16,
    vce: u8,
    semaphore: bool,
    latch_mem_addr: u32,
    latch_dram_addr: u32,
    div_in: i32,
    div_out: i32,
    div_dp: bool,
}

impl Default for RspQuietSnap {
    fn default() -> Self {
        Self {
            dmem: [0u8; 4096],
            gpr: [0u32; 32],
            vpr: [[0u16; 8]; 32],
            acc_hi_md: [[0i32; 4]; 2],
            acc_lo: [0u16; 8],
            pc: 0,
            next_pc: 0,
            vco: 0,
            vcc: 0,
            vce: 0,
            semaphore: false,
            latch_mem_addr: 0,
            latch_dram_addr: 0,
            div_in: 0,
            div_out: 0,
            div_dp: false,
        }
    }
}

impl RspQuietSnap {
    #[inline(always)]
    pub(crate) fn pc(&self) -> u16 {
        self.pc
    }
}

/// Full RSP state snapshot for an RSP-ahead window (quiet state + active DMA registers).
/// `pending_*` always remain `Idle` while a window is open (`LLP 0003#d4`).
#[allow(dead_code)]
#[derive(Clone, Default)]
pub(crate) struct RspAheadSnap {
    pub(crate) quiet: RspQuietSnap,
    pub(crate) mem_addr: u32,
    pub(crate) dram_addr: u32,
    pub(crate) dma_len: u32,
    pub(crate) dma_dir: DmaDir,
    pub(crate) dma_remaining: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AheadStop {
    Cap,
    Barrier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AheadRun {
    pub ticks: u32,
    pub landings: u32,
    pub stop: AheadStop,
}

/// Transient DMA-snapshot + landing metadata for the interpreter's in-burst ahead window.
/// Never serialized, hashed, or compared by `PartialEq`.
#[derive(Default)]
pub(crate) struct BurstAheadMeta {
    pub(crate) mem_addr: u32,
    pub(crate) dram_addr: u32,
    pub(crate) dma_len: u32,
    pub(crate) dma_dir: DmaDir,
    pub(crate) dma_remaining: u32,
    pub(crate) landings: u32,
}

impl Clone for BurstAheadMeta {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self::default()
    }
}
impl PartialEq for BurstAheadMeta {
    #[inline(always)]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for BurstAheadMeta {}
impl std::fmt::Debug for BurstAheadMeta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BurstAheadMeta")
    }
}

const MAX_RSP_MEM_POOL: usize = 32;

struct ImemBuf {
    bytes: [u8; 4096],
    sync_hash: std::cell::Cell<Option<u64>>,
}

thread_local! {
    static DMEM_POOL: std::cell::RefCell<Vec<Box<[u8; 4096]>>> = const { std::cell::RefCell::new(Vec::new()) };
    static IMEM_POOL: std::cell::RefCell<Vec<std::rc::Rc<ImemBuf>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Uniquely-owned 4 KiB RSP DMEM buffer recycled through a bounded thread-local pool
/// to eliminate per-snapshot heap malloc/free churn during rollback ring saves.
pub struct RspDmem(core::mem::ManuallyDrop<Box<[u8; 4096]>>);

impl RspDmem {
    #[inline(never)]
    fn new_zeroed() -> Self {
        let mut buf = DMEM_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten()
            .unwrap_or_else(|| vec![0u8; 4096].into_boxed_slice().try_into().unwrap());
        buf.fill(0);
        Self(core::mem::ManuallyDrop::new(buf))
    }

    #[inline(never)]
    fn from_slice(src: &[u8]) -> Self {
        let mut buf = DMEM_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten()
            .unwrap_or_else(|| vec![0u8; 4096].into_boxed_slice().try_into().unwrap());
        buf.copy_from_slice(src);
        Self(core::mem::ManuallyDrop::new(buf))
    }
}

impl Clone for RspDmem {
    #[inline(never)]
    fn clone(&self) -> Self {
        let recycled = DMEM_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten();
        let buf = if let Some(mut b) = recycled {
            b.copy_from_slice(&self.0[..]);
            b
        } else {
            (*self.0).clone()
        };
        Self(core::mem::ManuallyDrop::new(buf))
    }
}

impl Drop for RspDmem {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `drop` runs exactly once and `self.0` is never read again.
        let b = unsafe { core::mem::ManuallyDrop::take(&mut self.0) };
        let _ = DMEM_POOL.try_with(|pool| {
            if let Ok(mut p) = pool.try_borrow_mut() {
                if p.len() < MAX_RSP_MEM_POOL {
                    p.push(b);
                }
            }
        });
    }
}

impl core::ops::Deref for RspDmem {
    type Target = [u8; 4096];
    #[inline(always)]
    fn deref(&self) -> &[u8; 4096] {
        &self.0
    }
}

impl core::ops::DerefMut for RspDmem {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [u8; 4096] {
        &mut self.0
    }
}

impl PartialEq for RspDmem {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        ImemCache::eq_imem(&self.0, &other.0)
    }
}
impl Eq for RspDmem {}
impl std::fmt::Debug for RspDmem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

/// Copy-on-write, pooled 4 KiB RSP IMEM buffer with a lazily cached 4 KiB sync digest.
/// Clones in O(1) across rollback snapshots and restores in O(1) via pointer equality
/// whenever IMEM has not changed since the target snapshot.
pub struct RspImem(core::mem::ManuallyDrop<std::rc::Rc<ImemBuf>>);

impl RspImem {
    #[inline(never)]
    fn new_zeroed() -> Self {
        let recycled = IMEM_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten();
        let rc = if let Some(mut r) = recycled {
            if let Some(inner) = std::rc::Rc::get_mut(&mut r) {
                inner.bytes.fill(0);
                inner.sync_hash.set(None);
                r
            } else {
                std::rc::Rc::new(ImemBuf {
                    bytes: [0u8; 4096],
                    sync_hash: std::cell::Cell::new(None),
                })
            }
        } else {
            std::rc::Rc::new(ImemBuf {
                bytes: [0u8; 4096],
                sync_hash: std::cell::Cell::new(None),
            })
        };
        Self(core::mem::ManuallyDrop::new(rc))
    }

    #[inline(never)]
    fn from_slice(src: &[u8]) -> Self {
        let recycled = IMEM_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten();
        let rc = if let Some(mut r) = recycled {
            if let Some(inner) = std::rc::Rc::get_mut(&mut r) {
                inner.bytes.copy_from_slice(src);
                inner.sync_hash.set(None);
                r
            } else {
                let mut bytes = [0u8; 4096];
                bytes.copy_from_slice(src);
                std::rc::Rc::new(ImemBuf {
                    bytes,
                    sync_hash: std::cell::Cell::new(None),
                })
            }
        } else {
            let mut bytes = [0u8; 4096];
            bytes.copy_from_slice(src);
            std::rc::Rc::new(ImemBuf {
                bytes,
                sync_hash: std::cell::Cell::new(None),
            })
        };
        Self(core::mem::ManuallyDrop::new(rc))
    }

    #[cold]
    #[inline(never)]
    fn detach_mut(&mut self) -> &mut [u8; 4096] {
        let recycled = IMEM_POOL
            .try_with(|p| p.borrow_mut().pop())
            .ok()
            .flatten();
        let mut next = if let Some(mut r) = recycled {
            if let Some(inner) = std::rc::Rc::get_mut(&mut r) {
                inner.bytes.copy_from_slice(&self.0.bytes);
                inner.sync_hash.set(None);
                r
            } else {
                std::rc::Rc::new(ImemBuf {
                    bytes: self.0.bytes,
                    sync_hash: std::cell::Cell::new(None),
                })
            }
        } else {
            std::rc::Rc::new(ImemBuf {
                bytes: self.0.bytes,
                sync_hash: std::cell::Cell::new(None),
            })
        };
        core::mem::swap(&mut *self.0, &mut next);
        drop(next);
        let inner = std::rc::Rc::get_mut(&mut self.0).expect("unique imem");
        inner.sync_hash.set(None);
        &mut inner.bytes
    }

    #[inline(always)]
    fn ptr_eq(&self, other: &Self) -> bool {
        std::rc::Rc::ptr_eq(&self.0, &other.0)
    }

    #[inline(always)]
    fn cached_sync_hash(&self) -> Option<u64> {
        self.0.sync_hash.get()
    }

    #[inline(always)]
    fn set_cached_sync_hash(&self, h: u64) {
        self.0.sync_hash.set(Some(h));
    }
}

impl Clone for RspImem {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self(core::mem::ManuallyDrop::new(std::rc::Rc::clone(&self.0)))
    }
}

impl Drop for RspImem {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `drop` runs exactly once and `self.0` is never read again.
        let rc = unsafe { core::mem::ManuallyDrop::take(&mut self.0) };
        if std::rc::Rc::strong_count(&rc) == 1 && std::rc::Rc::weak_count(&rc) == 0 {
            let _ = IMEM_POOL.try_with(|pool| {
                if let Ok(mut p) = pool.try_borrow_mut() {
                    if p.len() < MAX_RSP_MEM_POOL {
                        p.push(rc);
                    }
                }
            });
        }
    }
}

impl core::ops::Deref for RspImem {
    type Target = [u8; 4096];
    #[inline(always)]
    fn deref(&self) -> &[u8; 4096] {
        &self.0.bytes
    }
}

impl core::ops::DerefMut for RspImem {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8; 4096] {
        if std::rc::Rc::strong_count(&self.0) > 1 || std::rc::Rc::weak_count(&self.0) > 0 {
            return self.detach_mut();
        }
        let inner = std::rc::Rc::get_mut(&mut self.0).expect("unique imem");
        inner.sync_hash.set(None);
        &mut inner.bytes
    }
}

impl PartialEq for RspImem {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.ptr_eq(other) || ImemCache::eq_imem(&self.0.bytes, &other.0.bytes)
    }
}
impl Eq for RspImem {}
impl std::fmt::Debug for RspImem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.bytes.fmt(f)
    }
}

#[derive(Clone, Debug)]
pub struct Rsp {
    pub dmem: RspDmem,
    pub imem: RspImem,
    imem_cache: ImemCacheSlot,
    dpc_regs: DpcRegsCache,
    pub gpr: [u32; 32],
    pub pc: u16,
    pub next_pc: u16,
    pub status: u32,
    pub semaphore: bool,
    pub vpr: [[u16; 8]; 32],
    /// Upper 32 bits of each 48-bit accumulator lane (`(acc_hi << 16) | acc_md`),
    /// stored as two 4-lane `i32` halves so Wasm SIMD loads/stores directly with
    /// zero pack/unpack shuffles.
    pub acc_hi_md: [[i32; 4]; 2],
    pub acc_lo: [u16; 8],
    pub vco: u16,
    pub vcc: u16,
    pub vce: u8,
    /// The active transfer, or the last finished one (what c0..c3 read).
    pub mem_addr: u32,
    pub dram_addr: u32,
    pub dma_len: u32,
    pub dma_dir: DmaDir,
    /// Ticks until the active transfer lands; nonzero is DMA_BUSY.
    pub dma_remaining: u32,
    /// SP_MEM_ADDR / SP_DRAM_ADDR as last written: the next transfer's start.
    pub latch_mem_addr: u32,
    pub latch_dram_addr: u32,
    /// The queued transfer; a direction other than Idle is DMA_FULL. Always
    /// all zero when nothing is queued.
    pub pending_mem_addr: u32,
    pub pending_dram_addr: u32,
    pub pending_len: u32,
    pub pending_dir: DmaDir,
    pub div_in: i32,
    pub div_out: i32,
    pub div_dp: bool,
    /// Transient RDRAM store-guard ranges `(dram_lo, byte_len)` for active RSP-ahead windows.
    /// Never serialized, hashed, or compared by `PartialEq`; cleared on commit, abort, and `restore_from`.
    pub(crate) pace_guards: [(u32, u32); 4],
    pub(crate) pace_guard_n: u8,
    pub(crate) burst_ahead: BurstAheadMeta,
}

impl PartialEq for Rsp {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            pc,
            next_pc,
            status,
            semaphore,
            vco,
            vcc,
            vce,
            mem_addr,
            dram_addr,
            dma_len,
            dma_dir,
            dma_remaining,
            latch_mem_addr,
            latch_dram_addr,
            pending_mem_addr,
            pending_dram_addr,
            pending_len,
            pending_dir,
            div_in,
            div_out,
            div_dp,
            gpr,
            acc_hi_md,
            acc_lo,
            vpr,
            dmem,
            imem,
            // Transient host-only caches and RSP-ahead pacing state; never serialized or compared.
            imem_cache: _,
            dpc_regs: _,
            pace_guards: _,
            pace_guard_n: _,
            burst_ahead: _,
        } = self;
        *pc == other.pc
            && *next_pc == other.next_pc
            && *status == other.status
            && *semaphore == other.semaphore
            && *vco == other.vco
            && *vcc == other.vcc
            && *vce == other.vce
            && *mem_addr == other.mem_addr
            && *dram_addr == other.dram_addr
            && *dma_len == other.dma_len
            && *dma_dir == other.dma_dir
            && *dma_remaining == other.dma_remaining
            && *latch_mem_addr == other.latch_mem_addr
            && *latch_dram_addr == other.latch_dram_addr
            && *pending_mem_addr == other.pending_mem_addr
            && *pending_dram_addr == other.pending_dram_addr
            && *pending_len == other.pending_len
            && *pending_dir == other.pending_dir
            && *div_in == other.div_in
            && *div_out == other.div_out
            && *div_dp == other.div_dp
            && *gpr == other.gpr
            && *acc_hi_md == other.acc_hi_md
            && *acc_lo == other.acc_lo
            && *vpr == other.vpr
            && *dmem == other.dmem
            && *imem == other.imem
    }
}
impl Eq for Rsp {}

impl Default for Rsp {
    fn default() -> Self {
        Self::new()
    }
}

/// Lane `i` of the source vector element field `e` selects: whole vector
/// (0, 1), pairs (2, 3), quarters (4..7), one lane broadcast (8..15).
#[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
const VTE_LANES: [[u8; 8]; 16] = {
    let mut t = [[0u8; 8]; 16];
    let mut e = 0;
    while e < 16 {
        let mut i = 0;
        while i < 8 {
            t[e][i] = match e {
                0 | 1 => i,
                2 | 3 => (i & !1) | (e & 1),
                4..=7 => (i & !3) | (e & 3),
                _ => e & 7,
            } as u8;
            i += 1;
        }
        e += 1;
    }
    t
};

#[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
fn bit(word: u16, n: usize) -> bool {
    (word >> n) & 1 != 0
}

#[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
fn sclamp(v: i64) -> u16 {
    v.clamp(-32768, 32767) as i16 as u16
}

const fn isqrt64(n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            return x;
        }
        x = next;
    }
}

/// RSP hardware reciprocal ROM (512 entries, bit-exact with CXD4 `div_ROM[0..512]`).
const fn rcp_rom_entry(idx: u32) -> u16 {
    if idx == 0 {
        0xFFFF
    } else {
        ((((1u64 << 34) / (512 + idx as u64)) + 1) >> 8) as u16
    }
}

/// RSP hardware inverse square-root ROM (512 entries, bit-exact with CXD4 `div_ROM[512..1024]`).
const fn rsq_rom_entry(idx: u32) -> u16 {
    if idx == 1 {
        0xFFFF
    } else {
        let a = if idx & 1 != 0 { 256 + (idx >> 1) } else { 512 + (idx & !1) };
        isqrt64((1u64 << 42) / (a as u64)) as u16
    }
}

static RCP_ROM: [u16; 512] = {
    let mut t = [0u16; 512];
    let mut i = 0;
    while i < 512 {
        t[i] = rcp_rom_entry(i as u32);
        i += 1;
    }
    t
};

static RSQ_ROM: [u16; 512] = {
    let mut t = [0u16; 512];
    let mut i = 0;
    while i < 512 {
        t[i] = rsq_rom_entry(i as u32);
        i += 1;
    }
    t
};

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn rcp_rom_ptr() -> u32 {
    RCP_ROM.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn rsq_rom_ptr() -> u32 {
    RSQ_ROM.as_ptr() as usize as u32
}

/// 17x16 byte mask table for inline Wasm SIMD unaligned LQV/LRV/SQV/SRV.
/// Row `r` (`0..=16`) has `0xFF` in lanes `0..(16 - r)` and `0x00` in lanes `(16 - r)..16`.
#[repr(align(16))]
struct Align16<const N: usize>([[u8; 16]; N]);

static LQV_MASK_TABLE: Align16<17> = {
    let mut t = [[0u8; 16]; 17];
    let mut r = 0;
    while r <= 16 {
        let mut j = 0;
        while j < 16 {
            t[r][j] = if j < 16 - r { 0xFF } else { 0x00 };
            j += 1;
        }
        r += 1;
    }
    Align16(t)
};

/// 16x16 swizzle table for inline Wasm SIMD LRV (`e == 0`).
/// Row `m` maps lane `j >= 16 - m` to source byte `j - (16 - m)` and earlier lanes to `0x80`.
static LRV_SWIZ_TABLE: Align16<16> = {
    let mut t = [[0x80u8; 16]; 16];
    let mut m = 1;
    while m < 16 {
        let mut j = 16 - m;
        while j < 16 {
            t[m][j] = (j - (16 - m)) as u8;
            j += 1;
        }
        m += 1;
    }
    Align16(t)
};

/// 16x16 swizzle table for inline Wasm SIMD SRV (`e == 0`).
/// Row `m` maps lane `j < m` to source byte `16 - m + j` and later lanes to `0x80`.
static SRV_SWIZ_TABLE: Align16<16> = {
    let mut t = [[0x80u8; 16]; 16];
    let mut m = 1;
    while m < 16 {
        let mut j = 0;
        while j < m {
            t[m][j] = (16 - m + j) as u8;
            j += 1;
        }
        m += 1;
    }
    Align16(t)
};

/// 16x16 swizzle table for inline Wasm SIMD LPV/LUV (any `e`):
/// row `idx` places bytes `(idx + i) & 15` into low bytes of 16-bit lanes `i = 0..8`.
static LPV_SWIZ_TABLE: Align16<16> = {
    let mut t = [[0x80u8; 16]; 16];
    let mut idx = 0;
    while idx < 16 {
        let mut i = 0;
        while i < 8 {
            t[idx][i * 2] = ((idx + i) & 15) as u8;
            i += 1;
        }
        idx += 1;
    }
    Align16(t)
};

/// 16x16 swizzle table for inline Wasm SIMD LHV (any `e`):
/// row `idx` places bytes `(idx + 2*i) & 15` into low bytes of 16-bit lanes `i = 0..8`.
static LHV_SWIZ_TABLE: Align16<16> = {
    let mut t = [[0x80u8; 16]; 16];
    let mut idx = 0;
    while idx < 16 {
        let mut i = 0;
        while i < 8 {
            t[idx][i * 2] = ((idx + i * 2) & 15) as u8;
            i += 1;
        }
        idx += 1;
    }
    Align16(t)
};

/// 16x16 swizzle table for inline Wasm SIMD LFV (any `e`):
/// row `idx` places bytes `(idx + 4*i) & 15` into low bytes of lanes `0..4`
/// and `(idx + 4*i + 8) & 15` into low bytes of lanes `4..8`.
static LFV_SWIZ_TABLE: Align16<16> = {
    let mut t = [[0x80u8; 16]; 16];
    let mut idx = 0;
    while idx < 16 {
        let mut i = 0;
        while i < 4 {
            t[idx][i * 2] = ((idx + i * 4) & 15) as u8;
            t[idx][8 + i * 2] = ((idx + i * 4 + 8) & 15) as u8;
            i += 1;
        }
        idx += 1;
    }
    Align16(t)
};

/// 8x16 swizzle table for inline Wasm SIMD SHV (any `e` and any `da & 7`):
/// row `idx` scatters the 8 high bytes (`2*i + 1`) into offsets `(idx + 2*i) & 15`.
static SHV_SWIZ_TABLE: Align16<8> = {
    let mut t = [[0x80u8; 16]; 8];
    let mut idx = 0;
    while idx < 8 {
        let mut j = 0;
        while j < 16 {
            if (j & 1) == (idx & 1) {
                let i = ((j + 16 - idx) & 15) >> 1;
                t[idx][j] = (i * 2 + 1) as u8;
            }
            j += 1;
        }
        idx += 1;
    }
    Align16(t)
};

/// 8x16 right-rotation swizzle table for inline Wasm SIMD SWV and unaligned STV:
/// row `r` (`0..8`) maps output lane `j` to source byte `(j - r) & 15`.
static ROT_RIGHT_TABLE: Align16<8> = {
    let mut t = [[0u8; 16]; 8];
    let mut r = 0;
    while r < 8 {
        let mut j = 0;
        while j < 16 {
            t[r][j] = ((j + 16 - r) & 15) as u8;
            j += 1;
        }
        r += 1;
    }
    Align16(t)
};

/// Static 256x16 byte table mapping an 8-bit flag byte (`VCO`/`VCC`/`VCE`)
/// directly to a 128-bit `i16x8` lane mask (`0xFFFF` for set bit, `0x0000` for clear).
/// Constant linear-memory address across all Wasm instances sharing compiled RSP JIT modules.
#[allow(dead_code)]
static MASK8_TABLE: Align16<256> = {
    let mut t = [[0u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let mut lane = 0usize;
        while lane < 8 {
            if ((m >> lane) & 1) != 0 {
                t[m][lane * 2] = 0xFF;
                t[m][lane * 2 + 1] = 0xFF;
            }
            lane += 1;
        }
        m += 1;
    }
    Align16(t)
};

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn mask8_table_ptr() -> u32 {
    MASK8_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn shv_swiz_table_ptr() -> u32 {
    SHV_SWIZ_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn rot_right_table_ptr() -> u32 {
    ROT_RIGHT_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn lqv_mask_table_ptr() -> u32 {
    LQV_MASK_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn lrv_swiz_table_ptr() -> u32 {
    LRV_SWIZ_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn srv_swiz_table_ptr() -> u32 {
    SRV_SWIZ_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn lpv_swiz_table_ptr() -> u32 {
    LPV_SWIZ_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn lhv_swiz_table_ptr() -> u32 {
    LHV_SWIZ_TABLE.0.as_ptr() as usize as u32
}

#[allow(dead_code)]
#[inline(always)]
pub(crate) fn lfv_swiz_table_ptr() -> u32 {
    LFV_SWIZ_TABLE.0.as_ptr() as usize as u32
}

#[inline(always)]
fn rcp_rom(idx: u32) -> u16 {
    RCP_ROM[(idx & 0x1FF) as usize]
}

#[inline(always)]
fn rsq_rom(idx: u32) -> u16 {
    RSQ_ROM[(idx & 0x1FF) as usize]
}

/// Hardware RSP reciprocal / inverse square-root ALU (`VRCP*` / `VRSQ*`, ported from CXD4 `do_div`).
fn rsp_div_calc(div_in: i32, sqrt: bool, dp: bool) -> i32 {
    if div_in == 0 {
        return 0x7FFF_FFFF;
    }
    if div_in == -32768 {
        return -0x0001_0000;
    }
    let data: u32 = if !dp {
        div_in.unsigned_abs()
    } else if div_in < 0 {
        if div_in >= -32768 { (-div_in) as u32 } else { (!div_in) as u32 }
    } else {
        div_in as u32
    };
    let shift = data.leading_zeros();
    let shifted = data << shift;
    let mut idx = (shifted >> 22) & 0x1FF;
    let rom = if sqrt {
        idx = (idx & 0x1FE) | (shift & 1);
        rsq_rom(idx)
    } else {
        rcp_rom(idx)
    };
    let rshift = (shift ^ 31) >> u32::from(sqrt);
    let mut out = ((0x4000_0000u32 | (u32::from(rom) << 14)) >> rshift) as i32;
    if div_in < 0 {
        out = !out;
    }
    out
}

fn sp_index(phys: u32) -> Option<u32> {
    (phys >= SP_BASE && phys < SP_BASE + 0x20 && phys % 4 == 0).then(|| (phys - SP_BASE) / 4)
}

impl Rsp {
    // Byte offsets for the wasm32 RSP JIT (`rsp_jit.rs`), computed at compile time.
    #[allow(dead_code)]
    pub(crate) const OFF_GPR: u32 = core::mem::offset_of!(Rsp, gpr) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_PC: u32 = core::mem::offset_of!(Rsp, pc) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_NEXT_PC: u32 = core::mem::offset_of!(Rsp, next_pc) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_VPR: u32 = core::mem::offset_of!(Rsp, vpr) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_ACC_HI_MD: u32 = core::mem::offset_of!(Rsp, acc_hi_md) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_ACC_LO: u32 = core::mem::offset_of!(Rsp, acc_lo) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_VCO: u32 = core::mem::offset_of!(Rsp, vco) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_VCC: u32 = core::mem::offset_of!(Rsp, vcc) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_VCE: u32 = core::mem::offset_of!(Rsp, vce) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_MEM_ADDR: u32 = core::mem::offset_of!(Rsp, mem_addr) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DRAM_ADDR: u32 = core::mem::offset_of!(Rsp, dram_addr) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DMA_LEN: u32 = core::mem::offset_of!(Rsp, dma_len) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_STATUS: u32 = core::mem::offset_of!(Rsp, status) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DMA_REMAINING: u32 = core::mem::offset_of!(Rsp, dma_remaining) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_PENDING_DIR: u32 = core::mem::offset_of!(Rsp, pending_dir) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DIV_IN: u32 = core::mem::offset_of!(Rsp, div_in) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DIV_OUT: u32 = core::mem::offset_of!(Rsp, div_out) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DIV_DP: u32 = core::mem::offset_of!(Rsp, div_dp) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_SEMAPHORE: u32 = core::mem::offset_of!(Rsp, semaphore) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_LATCH_MEM_ADDR: u32 = core::mem::offset_of!(Rsp, latch_mem_addr) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_LATCH_DRAM_ADDR: u32 = core::mem::offset_of!(Rsp, latch_dram_addr) as u32;
    #[allow(dead_code)]
    pub(crate) const OFF_DPC_REGS: u32 = core::mem::offset_of!(Rsp, dpc_regs) as u32;

    /// Execute one guaranteed-safe-quiet non-inlined RSP instruction on behalf of the wasm32 JIT.
    #[allow(dead_code)]
    pub(crate) fn exec_jit_helper(&mut self, instr: u32) {
        match instr >> 26 {
            0x10 => {
                let rs = (instr >> 21) & 31;
                let rt = ((instr >> 16) & 31) as usize;
                let rd = (instr >> 11) & 31;
                if rs == 0 {
                    let v = match rd {
                        0..=6 => self.reg(rd),
                        7 => {
                            let old = u32::from(self.semaphore);
                            self.semaphore = true;
                            old
                        }
                        8..=11 => self.dpc_regs.0[(rd - 8) as usize],
                        _ => 0,
                    };
                    if rt != 0 {
                        self.gpr[rt] = v;
                    }
                } else {
                    match rd {
                        0 => self.latch_mem_addr = self.gpr[rt] & MEM_ADDR_BITS,
                        1 => self.latch_dram_addr = self.gpr[rt] & DRAM_ADDR_BITS,
                        7 => self.semaphore = false,
                        _ => {}
                    }
                }
            }
            0x12 => {
                if instr & (1 << 25) != 0 {
                    let _ = self.vector_op_inner(instr);
                } else {
                    let rt = ((instr >> 16) & 31) as usize;
                    if let Ok(Some((reg, v))) = self.cop2_move(instr, self.gpr[rt]) {
                        if reg != 0 {
                            self.gpr[reg] = v;
                        }
                    }
                }
            }
            0x23 => {
                // LW (wrap fallback)
                let rs = ((instr >> 21) & 31) as usize;
                let rt = ((instr >> 16) & 31) as usize;
                if rt != 0 {
                    let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                    self.gpr[rt] = self.dm_read(addr, 4);
                }
            }
            0x2B => {
                // SW (wrap fallback)
                let rs = ((instr >> 21) & 31) as usize;
                let rt = ((instr >> 16) & 31) as usize;
                let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                self.dm_write(addr, 4, self.gpr[rt]);
            }
            0x32 => {
                let rs = ((instr >> 21) & 31) as usize;
                let _ = self.lwc2(instr, self.gpr[rs]);
            }
            0x3A => {
                let rs = ((instr >> 21) & 31) as usize;
                let _ = self.swc2(instr, self.gpr[rs]);
            }
            _ => {}
        }
    }

    /// Minimum quiet RSP instructions executed on an IMEM image before requesting Wasm JIT compilation.
    const JIT_HOT_THRESHOLD: u32 = 4_000;

    /// Return the first hot, uncompiled (or dynamic-leader-dirty) IMEM cache in `active` or `lru`.
    #[allow(dead_code)]
    fn find_pending_jit_cache(&self) -> Option<&std::sync::Arc<ImemCache>> {
        if let Some(ref c) = self.imem_cache.active {
            if c.needs_jit_compile() {
                return Some(c);
            }
        }
        if let Some(ref lru) = self.imem_cache.lru {
            for slot in lru.iter() {
                if let Some((_, ref c)) = slot {
                    if c.needs_jit_compile() {
                        return Some(c);
                    }
                }
            }
        }
        None
    }

    /// Return the non-zero code hash of the first hot IMEM cache needing JIT compilation (`0` if none).
    #[allow(dead_code)]
    pub(crate) fn jit_pending_hash(&self) -> u64 {
        self.find_pending_jit_cache().map_or(0, |c| c.pending_jit_hash())
    }

    /// Return a clone of the pending hot `ImemCache` (rebuilt with observed dynamic `JR` leaders
    /// when present) for JIT compilation.
    #[allow(dead_code)]
    pub(crate) fn jit_active_cache(&mut self) -> std::sync::Arc<ImemCache> {
        if let Some(c) = self.find_pending_jit_cache().cloned() {
            if c.has_unbaked_leaders() {
                let rebuilt = std::sync::Arc::new(c.rebuild_with_extra_leaders());
                self.imem_cache.staged_jit = Some(rebuilt.clone());
                return rebuilt;
            }
            self.imem_cache.staged_jit = None;
            return c;
        }
        self.imem_cache.staged_jit = None;
        self.imem_cache.get_or_build(&self.imem).clone()
    }

    /// Attach a compiled wasm32 `__indirect_function_table` index to the pending hot `ImemCache`
    /// (swapping in the rebuilt cache when dynamic `JR` leaders were baked in).
    #[allow(dead_code)]
    pub(crate) fn jit_attach(&mut self, table_idx: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let target = if let Some(c) = self.find_pending_jit_cache().cloned() {
            c
        } else if let Some(ref c) = self.imem_cache.active {
            c.clone()
        } else {
            return;
        };
        if target.has_unbaked_leaders() {
            let merged = target.merged_extra_leaders();
            let rebuilt = match self.imem_cache.staged_jit.take() {
                Some(s) if s.jit_code_hash == target.jit_code_hash && s.baked_leaders == merged => {
                    s
                }
                _ => std::sync::Arc::new(target.rebuild_with_extra_leaders()),
            };
            rebuilt.jit_fn.store(table_idx, Relaxed);
            if let Some(ref mut a) = self.imem_cache.active {
                if std::sync::Arc::ptr_eq(a, &target) || a.jit_code_eq(&target) {
                    *a = rebuilt.clone();
                }
            }
            if let Some(ref mut lru) = self.imem_cache.lru {
                for slot in lru.iter_mut() {
                    if let Some((_, ref mut c)) = slot {
                        if std::sync::Arc::ptr_eq(c, &target) || c.jit_code_eq(&target) {
                            *c = rebuilt.clone();
                        }
                    }
                }
            }
            return;
        }
        self.imem_cache.staged_jit = None;
        target.jit_fn.store(table_idx, Relaxed);
        if let Some(ref c) = self.imem_cache.active {
            if c.jit_fn.load(Relaxed) == 0 && c.jit_code_eq(&target) {
                c.jit_fn.store(table_idx, Relaxed);
            }
        }
        if let Some(ref lru) = self.imem_cache.lru {
            for slot in lru.iter() {
                if let Some((_, ref c)) = slot {
                    if c.jit_fn.load(Relaxed) == 0 && c.jit_code_eq(&target) {
                        c.jit_fn.store(table_idx, Relaxed);
                    }
                }
            }
        }
    }

    pub fn new() -> Self {
        Self {
            dmem: RspDmem::new_zeroed(),
            imem: RspImem::new_zeroed(),
            imem_cache: ImemCacheSlot::default(),
            dpc_regs: DpcRegsCache::default(),
            gpr: [0; 32],
            pc: 0,
            next_pc: 4,
            status: HALT,
            semaphore: false,
            vpr: [[0; 8]; 32],
            acc_hi_md: [[0; 4]; 2],
            acc_lo: [0; 8],
            vco: 0,
            vcc: 0,
            vce: 0,
            mem_addr: 0,
            dram_addr: 0,
            dma_len: 0,
            dma_dir: DmaDir::Idle,
            dma_remaining: 0,
            latch_mem_addr: 0,
            latch_dram_addr: 0,
            pending_mem_addr: 0,
            pending_dram_addr: 0,
            pending_len: 0,
            pending_dir: DmaDir::Idle,
            div_in: 0,
            div_out: 0,
            div_dp: false,
            pace_guards: [(0, 0); 4],
            pace_guard_n: 0,
            burst_ahead: BurstAheadMeta::default(),
        }
    }

    #[inline]
    pub fn halted(&self) -> bool {
        self.status & HALT != 0
    }
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.halted() || self.dma_remaining > 0
    }
    #[inline]
    pub fn dma_remaining(&self) -> u32 {
        self.dma_remaining
    }
    #[inline(always)]
    pub(crate) fn is_dma_full(&self) -> bool {
        self.dma_full()
    }
    #[inline(always)]
    pub(crate) fn set_dpc_regs(&mut self, regs: [u32; 4]) {
        self.dpc_regs.0 = regs;
    }

    /// Conservative RDRAM byte range `(start, len)` accessed by the active SP DMA, if any.
    #[inline]
    pub fn dma_dram_range(&self, ram_len: usize) -> Option<(usize, usize)> {
        if self.dma_remaining == 0 {
            return None;
        }
        Plan::new(self.mem_addr, self.dram_addr, self.dma_len).dram_range(ram_len)
    }

    // ---- CPU-side SP memory ----

    fn bank(&self, phys: u32) -> Option<(&[u8; 4096], usize)> {
        match phys {
            DMEM_BASE..IMEM_BASE => Some((&self.dmem, (phys - DMEM_BASE) as usize)),
            IMEM_BASE..MEM_END => Some((&self.imem, (phys - IMEM_BASE) as usize)),
            _ => None,
        }
    }

    /// Aligned big-endian reads of 1, 2, 4 or 8 bytes inside one bank.
    pub fn read_mem(&self, phys: u32, size: u32) -> Option<u64> {
        if !matches!(size, 1 | 2 | 4 | 8) || phys % size != 0 {
            return None;
        }
        let (mem, at) = self.bank(phys)?;
        Some(mem[at..at + size as usize].iter().fold(0, |n, &b| (n << 8) | b as u64))
    }

    /// Aligned 4- or 8-byte stores. Narrower stores are refused (module docs).
    pub fn write_mem(&mut self, phys: u32, size: u32, value: u64) -> Result<(), ()> {
        if !matches!(size, 4 | 8) || phys % size != 0 {
            return Err(());
        }
        let (mem, at, is_imem): (&mut [u8; 4096], usize, bool) = match phys {
            DMEM_BASE..IMEM_BASE => (&mut self.dmem, (phys - DMEM_BASE) as usize, false),
            IMEM_BASE..MEM_END => (&mut self.imem, (phys - IMEM_BASE) as usize, true),
            _ => return Err(()),
        };
        let bytes = value.to_be_bytes();
        mem[at..at + size as usize].copy_from_slice(&bytes[8 - size as usize..]);
        if is_imem {
            self.imem_cache.invalidate();
        }
        Ok(())
    }

    // ---- SP registers (CPU side and RSP COP0 c0..c7) ----

    #[inline]
    fn dma_full(&self) -> bool {
        self.pending_dir != DmaDir::Idle
    }

    fn reg(&self, idx: u32) -> u32 {
        let busy = self.dma_remaining != 0;
        let full = self.dma_full();
        match idx {
            0 => self.mem_addr,
            1 => self.dram_addr,
            2 | 3 => self.dma_len,
            4 => self.status | if busy { DMA_BUSY } else { 0 } | if full { DMA_FULL } else { 0 },
            5 => full as u32,
            6 => busy as u32,
            _ => self.semaphore as u32,
        }
    }

    /// Side-effect-free readback for host tools.
    pub fn peek_reg(&self, phys: u32) -> Option<u32> {
        if phys == SP_PC {
            return Some(self.pc as u32);
        }
        sp_index(phys).map(|i| self.reg(i))
    }

    /// Guest read: SP_SEMAPHORE returns its value and then reads as taken.
    pub fn read_reg(&mut self, phys: u32) -> Option<u32> {
        let v = self.peek_reg(phys)?;
        if phys == SP_SEMAPHORE {
            self.semaphore = true;
        }
        Some(v)
    }

    pub fn write_reg(
        &mut self,
        phys: u32,
        value: u32,
        ram_len: usize,
        mi_interrupt: &mut u32,
    ) -> Result<(), ()> {
        if phys == SP_PC {
            // Moving the PC under a running RSP is a race; require a halt.
            if !self.halted() {
                return Err(());
            }
            self.pc = (value & 0xFFC) as u16;
            self.next_pc = (self.pc + 4) & 0xFFC;
            return Ok(());
        }
        let idx = sp_index(phys).ok_or(())?;
        self.write_cop0(idx, value, ram_len, mi_interrupt)
    }

    fn write_cop0(&mut self, idx: u32, v: u32, ram_len: usize, mi: &mut u32) -> Result<(), ()> {
        match idx {
            0..=3 if self.dma_full() => Err(()),
            0 => {
                self.latch_mem_addr = v & MEM_ADDR_BITS;
                Ok(())
            }
            1 => {
                self.latch_dram_addr = v & DRAM_ADDR_BITS;
                Ok(())
            }
            2 => self.queue_dma(v, DmaDir::ToRsp, ram_len),
            3 => self.queue_dma(v, DmaDir::ToDram, ram_len),
            4 => self.write_status(v, mi),
            7 => {
                self.semaphore = false;
                Ok(())
            }
            _ => Err(()), // DMA_FULL and DMA_BUSY are read-only.
        }
    }

    /// Clear/set pairs. Upper bits (25..31) are ignored as on hardware (libdragon's
    /// rspq packs command tags there and writes the word directly to SP_STATUS).
    /// Setting both bits of one pair refuses the write.
    fn write_status(&mut self, v: u32, mi: &mut u32) -> Result<(), ()> {
        let v = v & STATUS_WRITE_BITS;
        let pair = |clr: u32, set: u32| match (v & clr != 0, v & set != 0) {
            (true, true) => Err(()),
            (true, false) => Ok(Some(false)),
            (false, true) => Ok(Some(true)),
            (false, false) => Ok(None),
        };
        fn apply(word: &mut u32, flag: u32, op: Option<bool>) {
            match op {
                Some(true) => *word |= flag,
                Some(false) => *word &= !flag,
                None => {}
            }
        }
        let mut status = self.status;
        let mut line = *mi;
        apply(&mut status, HALT, pair(CLR_HALT, SET_HALT)?);
        if v & CLR_BROKE != 0 {
            status &= !BROKE;
        }
        apply(&mut line, MI_SP, pair(CLR_INTR, SET_INTR)?);
        apply(&mut status, SINGLE_STEP, pair(CLR_SSTEP, SET_SSTEP)?);
        apply(&mut status, INT_ON_BREAK, pair(CLR_INTBREAK, SET_INTBREAK)?);
        for n in 0..8 {
            apply(&mut status, SIG0 << n, pair(clr_sig(n), set_sig(n))?);
        }
        self.status = status;
        *mi = line;
        Ok(())
    }

    /// A length write: start from the latch when idle, else queue (the
    /// caller refuses it while the queue is already full).
    fn queue_dma(&mut self, reg: u32, dir: DmaDir, _ram_len: usize) -> Result<(), ()> {
        let reg = reg & LEN_BITS;
        let plan = Plan::new(self.latch_mem_addr, self.latch_dram_addr, reg);
        if self.dma_remaining == 0 {
            self.mem_addr = self.latch_mem_addr;
            self.dram_addr = self.latch_dram_addr;
            self.dma_len = reg;
            self.dma_dir = dir;
            self.dma_remaining = plan.steps();
        } else {
            self.pending_mem_addr = self.latch_mem_addr;
            self.pending_dram_addr = self.latch_dram_addr;
            self.pending_len = reg;
            self.pending_dir = dir;
        }
        Ok(())
    }

    // @ref LLP 0003#d3 [implements] — a copy lands all at once
    /// Move every row, then leave the registers where the hardware leaves
    /// them: SP address past the last byte (wrapping in its bank), DRAM
    /// address past the last row's skip, length 0xFF8 with count 0. A queued
    /// transfer then becomes the active one on the same tick.
    fn complete_dma(&mut self, ram: &mut [u8]) -> Result<Option<(usize, usize)>, RspFault> {
        let dir = self.dma_dir;
        // Fast path for the 98%+ common case: single-row non-wrapping DMEM DMA with no queued next DMA.
        if self.pending_dir == DmaDir::Idle
            && (self.dma_len & 0x000F_F000) == 0
            && (self.mem_addr & 0x1000) == 0
        {
            let off = (self.mem_addr & 0xFF8) as usize;
            let len = ((self.dma_len & 0xFFF) | 7) as usize + 1;
            let dram = (self.dram_addr & DRAM_ADDR_BITS) as usize;
            if off + len <= 4096 && dram + len <= ram.len() {
                match dir {
                    DmaDir::ToRsp => {
                        self.dmem[off..off + len].copy_from_slice(&ram[dram..dram + len]);
                    }
                    DmaDir::ToDram => {
                        ram[dram..dram + len].copy_from_slice(&self.dmem[off..off + len]);
                    }
                    DmaDir::Idle => unreachable!("validated on start and restore"),
                }
                let skip = ((self.dma_len >> 20) & 0xFF8) as usize;
                self.mem_addr = ((off + len) & 0xFFF) as u32;
                self.dram_addr = (dram + len + skip) as u32 & DRAM_ADDR_BITS;
                self.dma_len = (self.dma_len & 0xFF80_0000) | 0xFF8;
                self.dma_dir = DmaDir::Idle;
                self.dma_remaining = 0;
                return Ok((dir == DmaDir::ToDram).then_some((dram, dram + len)));
            }
        }
        let plan = Plan::new(self.mem_addr, self.dram_addr, self.dma_len);
        let next = match self.pending_dir {
            DmaDir::Idle => None,
            _ => Some(Plan::new(
                self.pending_mem_addr,
                self.pending_dram_addr,
                self.pending_len,
            )),
        };
        let mut off = plan.off;
        let mut imem_changed = false;
        let ram_len = ram.len();
        let in_bounds = plan.last_end() <= ram_len;
        let mut write_lo = usize::MAX;
        let mut write_hi = 0usize;
        match dir {
            DmaDir::ToRsp => {
                if plan.count == 1 && off + plan.len <= 4096 && in_bounds {
                    let src_slice = &ram[plan.dram..plan.dram + plan.len];
                    if plan.bank != 0 {
                        let code_bytes = self
                            .imem_cache
                            .active
                            .as_ref()
                            .map_or(4096, |c| c.jit_end * 4);
                        let check_end = (off + plan.len).min(code_bytes);
                        let prefix_n = check_end.saturating_sub(off);
                        let cur_slice = &self.imem[off..off + plan.len];
                        if prefix_n > 0 && cur_slice[..prefix_n] != src_slice[..prefix_n] {
                            imem_changed = true;
                            self.imem[off..off + plan.len].copy_from_slice(src_slice);
                        } else if prefix_n < plan.len
                            && cur_slice[prefix_n..] != src_slice[prefix_n..]
                        {
                            self.imem[off + prefix_n..off + plan.len]
                                .copy_from_slice(&src_slice[prefix_n..]);
                        }
                    } else {
                        self.dmem[off..off + plan.len].copy_from_slice(src_slice);
                    }
                    off = (off + plan.len) & 0xFFF;
                } else {
                    imem_changed = plan.bank != 0;
                    let mem: &mut [u8; 4096] = if plan.bank != 0 {
                        &mut self.imem
                    } else {
                        &mut self.dmem
                    };
                    for row in 0..plan.count {
                        let mut src = (plan.dram + row * (plan.len + plan.skip)) & (DRAM_SPACE - 1);
                        let mut rem = plan.len;
                        while rem > 0 {
                            let dram_avail = if src < ram_len {
                                ram_len - src
                            } else {
                                DRAM_SPACE - src
                            };
                            let chunk = rem.min(4096 - off).min(dram_avail);
                            if src < ram_len {
                                mem[off..off + chunk].copy_from_slice(&ram[src..src + chunk]);
                            } else {
                                // Unmapped RDRAM reads as zero on hardware (used by libdragon IPL3 to zero IMEM/DMEM).
                                mem[off..off + chunk].fill(0);
                            }
                            off = (off + chunk) & 0xFFF;
                            src = (src + chunk) & (DRAM_SPACE - 1);
                            rem -= chunk;
                        }
                    }
                }
            }
            DmaDir::ToDram => {
                let mem: &[u8; 4096] = if plan.bank != 0 {
                    &self.imem
                } else {
                    &self.dmem
                };
                if plan.count == 1 && off + plan.len <= 4096 && in_bounds {
                    ram[plan.dram..plan.dram + plan.len].copy_from_slice(&mem[off..off + plan.len]);
                    write_lo = plan.dram;
                    write_hi = plan.dram + plan.len;
                    off = (off + plan.len) & 0xFFF;
                } else {
                    for row in 0..plan.count {
                        let mut dst = (plan.dram + row * (plan.len + plan.skip)) & (DRAM_SPACE - 1);
                        let mut rem = plan.len;
                        while rem > 0 {
                            let dram_avail = if dst < ram_len {
                                ram_len - dst
                            } else {
                                DRAM_SPACE - dst
                            };
                            let chunk = rem.min(4096 - off).min(dram_avail);
                            if dst < ram_len {
                                ram[dst..dst + chunk].copy_from_slice(&mem[off..off + chunk]);
                                write_lo = write_lo.min(dst);
                                write_hi = write_hi.max(dst + chunk);
                            }
                            // Writes past installed RDRAM are dropped on hardware.
                            off = (off + chunk) & 0xFFF;
                            dst = (dst + chunk) & (DRAM_SPACE - 1);
                            rem -= chunk;
                        }
                    }
                }
            }
            DmaDir::Idle => unreachable!("validated on start and restore"),
        }
        if imem_changed {
            self.imem_cache.invalidate();
        }
        self.mem_addr = plan.bank | off as u32;
        self.dram_addr = (plan.dram + plan.count * (plan.len + plan.skip)) as u32 & DRAM_ADDR_BITS;
        self.dma_len = (plan.skip as u32) << 20 | 0xFF8;
        self.dma_dir = DmaDir::Idle;
        self.dma_remaining = 0;
        if let Some(next) = next {
            self.mem_addr = self.pending_mem_addr;
            self.dram_addr = self.pending_dram_addr;
            self.dma_len = self.pending_len;
            self.dma_dir = self.pending_dir;
            self.dma_remaining = next.steps();
            self.pending_mem_addr = 0;
            self.pending_dram_addr = 0;
            self.pending_len = 0;
            self.pending_dir = DmaDir::Idle;
        }
        Ok((dir == DmaDir::ToDram && write_lo < write_hi).then_some((write_lo, write_hi)))
    }

    /// Read-only view of 4 KiB DMEM (for RDP XBUS command fetches).
    pub fn dmem_slice(&self) -> &[u8; 4096] {
        &self.dmem
    }

    /// One step: advance the DMA (it may complete), then run one instruction
    /// unless halted. With SINGLE_STEP the RSP halts after that instruction.
    pub fn tick(&mut self, ram: &mut [u8], mi_interrupt: &mut u32) -> Result<TickOutcome, RspFault> {
        self.tick_with_dpc(ram, mi_interrupt, &mut NoDpc)
    }

    /// Like [`Rsp::tick`], with an attached DPC/RDP bridge for `MFC0`/`MTC0 c8..c15`.
    pub fn tick_with_dpc(
        &mut self,
        ram: &mut [u8],
        mi_interrupt: &mut u32,
        dpc: &mut impl DpcBus,
    ) -> Result<TickOutcome, RspFault> {
        let mut out = TickOutcome::default();
        if self.dma_remaining == 1 {
            out.dram_written = self.complete_dma(ram)?;
            out.dma_completed = true;
        } else if self.dma_remaining > 1 {
            self.dma_remaining -= 1;
        }
        if !self.halted() {
            let before = *mi_interrupt;
            if let Some((a, b)) = self.step(ram, mi_interrupt, dpc)? {
                out.dram_written = Some(match out.dram_written {
                    Some((x, y)) => (x.min(a), y.max(b)),
                    None => (a, b),
                });
            }
            out.executed_instr = true;
            out.mi_changed = *mi_interrupt != before;
        }
        Ok(out)
    }

    /// Shared Class B check: if `dma_remaining == 1` is a single-row non-wrapping DMEM `ToRsp`
    /// landing on a quiet instruction with in-bounds RDRAM source, returns `Some((off, dram, len))`.
    #[inline(never)]
    fn class_b_params(&self, ram_len: usize, cache: &ImemCache) -> Option<(usize, usize, usize)> {
        if self.dma_dir != DmaDir::ToRsp
            || (self.dma_len & 0x000F_F000) != 0
            || (self.mem_addr & 0x1000) != 0
            || cache.safe_steps_from(self.pc, self.next_pc) == 0
        {
            return None;
        }
        let off = (self.mem_addr & 0xFF8) as usize;
        let len = ((self.dma_len & 0xFFF) | 7) as usize + 1;
        let dram = (self.dram_addr & DRAM_ADDR_BITS) as usize;
        if off + len <= 4096 && dram + len <= ram_len {
            Some((off, dram, len))
        } else {
            None
        }
    }

    /// Shared Class A check: if `dma_remaining == 0` and the current instruction is a single-row
    /// `MTC0 c2/c3` with in-bounds RDRAM address, returns `Some((dir, reg, len))`.
    #[inline(never)]
    fn class_a_params(&self, ram_len: usize, cache: &ImemCache) -> Option<(DmaDir, u32, usize)> {
        if self.dma_remaining != 0 {
            return None;
        }
        let pc_i = (self.pc as usize >> 2) & 1023;
        if pc_i >= cache.jit_end {
            return None;
        }
        let instr = cache.words[pc_i];
        if (instr >> 21) != 0x204 {
            return None;
        }
        let rd = (instr >> 11) & 31;
        if rd != 2 && rd != 3 {
            return None;
        }
        let rt = ((instr >> 16) & 31) as usize;
        let reg = self.gpr[rt] & LEN_BITS;
        if (reg & 0x000F_F000) != 0 {
            return None;
        }
        let len = ((reg & 0xFFF) | 7) as usize + 1;
        let dram = (self.latch_dram_addr & DRAM_ADDR_BITS) as usize;
        if dram + len <= ram_len {
            let dir = if rd == 2 { DmaDir::ToRsp } else { DmaDir::ToDram };
            Some((dir, reg, len))
        } else {
            None
        }
    }

    /// Classify the upcoming non-quiet RSP tick for profiling/diagnostics:
    /// 0 = Class A (idle single-row DMA start MTC0 c2/c3),
    /// 1 = Class B (single-row non-wrapping DMEM ToRsp landing with quiet instr),
    /// 2 = ToDram landing,
    /// 3 = DPC_END (MTC0 c9),
    /// 4 = Other Class C (DPC_START, SP_STATUS, BREAK, busy-DMA queue, multi-row/IMEM DMA, etc.).
    #[inline(never)]
    pub(crate) fn classify_nonquiet(&self, ram_len: usize, cache: &ImemCache) -> u8 {
        if self.dma_remaining == 1 {
            if self.dma_dir == DmaDir::ToDram {
                return 2;
            }
            if !self.halted()
                && !self.single_step()
                && self.pending_dir == DmaDir::Idle
                && self.class_b_params(ram_len, cache).is_some()
            {
                return 1;
            }
            return 4;
        }
        if !self.halted() && !self.single_step() {
            if self.pending_dir == DmaDir::Idle && self.class_a_params(ram_len, cache).is_some() {
                return 0;
            }
            let pc_i = (self.pc as usize >> 2) & 1023;
            let instr = if pc_i < cache.jit_end {
                cache.words[pc_i]
            } else {
                self.fetch()
            };
            if (instr >> 21) == 0x204 && ((instr >> 11) & 31) == 9 {
                return 3;
            }
        }
        4
    }

    #[inline]
    pub(crate) fn tick_nonquiet_fast(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        cache: &ImemCache,
    ) -> u32 {
        if self.halted() || self.single_step() || self.pending_dir != DmaDir::Idle {
            return 0;
        }
        let pc_i = (self.pc as usize >> 2) & 1023;
        if self.dma_remaining == 1 {
            if (self.dma_len & 0x000F_F000) != 0
                || (self.mem_addr & 0x1000) != 0
                || cache.safe_steps_from(self.pc, self.next_pc) == 0
            {
                return 0;
            }
            let off = (self.mem_addr & 0xFF8) as usize;
            let len = ((self.dma_len & 0xFFF) | 7) as usize + 1;
            let dram = (self.dram_addr & DRAM_ADDR_BITS) as usize;
            if off + len > 4096 || dram + len > ram.len() {
                return 0;
            }
            let dir = self.dma_dir;
            match dir {
                DmaDir::ToRsp => {
                    Self::copy_aligned8(&mut self.dmem[off..off + len], &ram[dram..dram + len]);
                }
                DmaDir::ToDram => {
                    Self::copy_aligned8(&mut ram[dram..dram + len], &self.dmem[off..off + len]);
                    dirty.mark_range(dram, len);
                }
                DmaDir::Idle => return 0,
            }
            let skip = ((self.dma_len >> 20) & 0xFF8) as usize;
            self.mem_addr = ((off + len) & 0xFFF) as u32;
            self.dram_addr = (dram + len + skip) as u32 & DRAM_ADDR_BITS;
            self.dma_len = (self.dma_len & 0xFF80_0000) | 0xFF8;
            self.dma_dir = DmaDir::Idle;
            self.dma_remaining = 0;
            return if dir == DmaDir::ToDram { 3 } else { 2 };
        }
        if pc_i >= cache.jit_end {
            return 0;
        }
        let instr = cache.words[pc_i];
        if (instr >> 21) == 0x204 {
            let rd = (instr >> 11) & 31;
            if rd == 2 || rd == 3 {
                let rt = ((instr >> 16) & 31) as usize;
                let reg = self.gpr[rt] & LEN_BITS;
                if (reg & 0x000F_F000) == 0 {
                    let len = ((reg & 0xFFF) | 7) as usize + 1;
                    let dram = (self.latch_dram_addr & DRAM_ADDR_BITS) as usize;
                    if dram + len <= ram.len() {
                        let dir = if rd == 2 { DmaDir::ToRsp } else { DmaDir::ToDram };
                        if self.dma_remaining > 1 {
                            self.dma_remaining -= 1;
                            self.pending_mem_addr = self.latch_mem_addr;
                            self.pending_dram_addr = self.latch_dram_addr;
                            self.pending_len = reg;
                            self.pending_dir = dir;
                        } else {
                            self.mem_addr = self.latch_mem_addr;
                            self.dram_addr = self.latch_dram_addr;
                            self.dma_len = reg;
                            self.dma_dir = dir;
                            self.dma_remaining = 1 + (len >> 3) as u32;
                        }
                        let delay = self.next_pc;
                        self.pc = delay;
                        self.next_pc = (delay + 4) & 0xFFC;
                        return 1;
                    }
                }
            }
        }
        0
    }

    // ---- Quiet ticks ----
    //
    // A quiet tick changes nothing another part of the machine can observe:
    // no DMA lands (the countdown stays above zero), the MI word, SP status,
    // SP DMA registers, semaphore and DPC registers keep their values, and
    // RDRAM is untouched. Only RSP-private state moves (registers, vector
    // unit, PC, the DMA countdown), plus DMEM when `dmem_observed` is false.
    // A quiet tick therefore commutes with any VR4300 instruction that does
    // not read SP_PC or (when observed) DMEM, which lets the machine run
    // stretches of them without per-step device clocking.

    /// Whether `instr` executed by a running RSP can be part of a quiet tick.
    /// BREAK, every MTC0, MFC0 c7 (takes the semaphore) and anything else
    /// in COP0 are not. DMEM stores are not when `dmem_observed`.
    /// Unsupported instructions count as quiet: they fault without changing
    /// anything, which the batch reports.
    #[inline(always)]
    pub(crate) fn instr_quiet(instr: u32, dmem_observed: bool) -> bool {
        match instr >> 26 {
            0 => instr & 63 != 0x0D,
            0x10 => {
                let (rs, rd) = ((instr >> 21) & 31, (instr >> 11) & 31);
                rs == 0 && rd < 16 && rd != 7
            }
            0x28 | 0x29 | 0x2B | 0x3A => !dmem_observed,
            _ => true,
        }
    }

    /// Like `instr_quiet(..., false)`, plus `MFC0 c7..c15` and `MTC0 c0/c1/c7`
    /// (requires `!is_dma_full()` and fresh `dpc_regs` snapshot).
    #[inline(always)]
    pub fn instr_quiet_no_dpc(instr: u32) -> bool {
        match instr >> 26 {
            0 => instr & 63 != 0x0D,
            0x10 => {
                let (rs, rd) = ((instr >> 21) & 31, (instr >> 11) & 31);
                (rs == 0 && rd < 16) || (rs == 4 && matches!(rd, 0 | 1 | 7))
            }
            _ => true,
        }
    }

    #[inline(always)]
    pub fn single_step(&self) -> bool {
        self.status & SINGLE_STEP != 0
    }

    #[inline(always)]
    pub fn advance_dma_countdown(&mut self, ticks: u32) {
        if self.dma_remaining > 1 {
            self.dma_remaining -= ticks;
        }
    }

    #[inline]
    pub fn invalidate_imem(&mut self) {
        self.imem_cache.invalidate();
    }

    #[cfg(test)]
    fn ensure_imem_cache(&mut self) -> std::sync::Arc<ImemCache> {
        self.imem_cache.get_or_build(&self.imem).clone()
    }

    /// Lower bound on consecutive non-faulting quiet ticks starting right now
    /// (DMEM unobserved), valid when `!halted()` and `!single_step()`.
    /// Handles both normal sequential flow and safe non-branch delay slots.
    #[inline]
    pub fn guaranteed_quiet_steps(&mut self) -> u16 {
        if self.halted() || (self.status & SINGLE_STEP != 0) {
            return 0;
        }
        self.imem_cache
            .get_or_build(&self.imem)
            .safe_steps_from(self.pc, self.next_pc)
    }

    /// Return the active IMEM cache (building if needed) and take ownership temporarily
    /// so a caller looping over multiple RSP chunks avoids per-chunk `Arc` / `Option` churn.
    #[inline]
    pub(crate) fn take_imem_cache(&mut self) -> std::sync::Arc<ImemCache> {
        if self.imem_cache.active.is_none() {
            self.imem_cache.populate(&self.imem);
        }
        self.imem_cache.active.take().unwrap()
    }

    #[inline]
    pub(crate) fn put_imem_cache(&mut self, cache: std::sync::Arc<ImemCache>) {
        self.imem_cache.active = Some(cache);
    }

    /// Lower bound on consecutive non-faulting quiet ticks from current `(pc, next_pc)`
    /// using an already-taken [`ImemCache`]. Resolves `JR`/`JALR` target dynamically
    /// when `pc` sits directly on an indirect jump with a safe non-branch delay slot.
    #[inline(always)]
    pub(crate) fn safe_steps_with(&self, cache: &ImemCache) -> u16 {
        if self.halted() || (self.status & SINGLE_STEP != 0) || self.dma_full() {
            return 0;
        }
        let idx = (self.pc as usize >> 2) & 1023;
        if self.next_pc == (self.pc.wrapping_add(4) & 0xFFC) {
            let mut s = cache.safe_steps[idx];
            let reg = cache.jr_reg[idx] as usize;
            if reg != 0 && cache.jr_dist[idx] < SAFE_CAP {
                let target = (self.gpr[reg] as usize >> 2) & 1023;
                let via_jr = cache.jr_safe[idx]
                    .min(cache.jr_dist[idx].saturating_add(cache.safe_steps[target]));
                if via_jr > s {
                    s = via_jr;
                }
            }
            if s == 2 {
                let w = cache.words[idx];
                if (w >> 26) == 0 && ((w & 63) == 8 || (w & 63) == 9) {
                    let rs = ((w >> 21) & 31) as usize;
                    let target = (self.gpr[rs] as usize >> 2) & 1023;
                    return cache.safe_steps[target].saturating_add(2).min(SAFE_CAP);
                }
            }
            return s;
        }
        cache.safe_steps_from(self.pc, self.next_pc)
    }

    /// Invoke a compiled wasm32 RSP JIT function.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(always)]
    fn run_jit_inner(&mut self, jit_fn_idx: u32, run_cap: u32, cache: &ImemCache) -> u32 {
        let pc_i = (self.pc as usize >> 2) & 1023;
        let start_blk = cache.jit_lut[pc_i];
        if start_blk < 0 {
            return run_cap;
        }
        let rsp_ptr = self as *mut Rsp as usize as u32;
        let dmem_ptr = self.dmem.as_mut_ptr() as usize as u32;
        let lut_ptr = cache.jit_lut.as_ptr() as usize as u32;
        let jit_fn: extern "C" fn(u32, u32, u32, u32, u32) -> u32 =
            unsafe { core::mem::transmute(jit_fn_idx as usize) };
        let new_rem = jit_fn(rsp_ptr, dmem_ptr, run_cap, lut_ptr, start_blk as u32);
        if new_rem >= 16 && self.next_pc == (self.pc.wrapping_add(4) & 0xFFC) {
            let exit_i = (self.pc as usize >> 2) & 1023;
            if cache.jit_blen[exit_i] == 0 && cache.safe_steps[exit_i] > 0 {
                cache.record_post_jit_leader(exit_i);
            }
        }
        new_rem
    }

    /// Execute one already-proven-safe scalar/memory/branch op from `cache.ops[pc_i]`.
    /// Caller must guarantee `cache.safe_steps_from(self.pc, self.next_pc) > 0` (so `pc_i` is
    /// proven safe quiet and not a branch in a delay slot). Returns `true` if handled (updating
    /// `self.pc`/`self.next_pc`), else `false` so the caller falls through to `run_quiet_core`.
    #[cfg(any(test, all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline(always)]
    fn try_step_one_fast_op(&mut self, cache: &ImemCache, pc_i: usize, next_i: usize) -> bool {
        let raw = cache.ops[pc_i & 1023];
        let lo = raw as u32;
        let tag = lo & 0xFF;
        let mut after = (next_i + 1) & 1023;
        if tag != 0 {
            let a = ((lo >> 8) & 31) as usize;
            let b = ((lo >> 16) & 31) as usize;
            let c = ((lo >> 24) & 31) as usize;
            let imm = (raw >> 32) as u32;
            match tag {
                12 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b].wrapping_add(imm);
                    }
                }
                13 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b].wrapping_add(self.gpr[c]);
                    }
                }
                14 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b].wrapping_sub(self.gpr[c]);
                    }
                }
                15 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] << c;
                    }
                }
                16 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] >> c;
                    }
                }
                17 => {
                    if a != 0 {
                        self.gpr[a] = ((self.gpr[b] as i32) >> c) as u32;
                    }
                }
                21 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] & self.gpr[c];
                    }
                }
                22 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] | self.gpr[c];
                    }
                }
                23 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] ^ self.gpr[c];
                    }
                }
                27 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] & imm;
                    }
                }
                28 => {
                    if a != 0 {
                        self.gpr[a] = self.gpr[b] | imm;
                    }
                }
                30 => {
                    if a != 0 {
                        self.gpr[a] = imm;
                    }
                }
                34 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    if a != 0 {
                        self.gpr[a] = u32::from(self.dmem[(addr & 0xFFF) as usize]);
                    }
                }
                35 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    if a != 0 {
                        self.gpr[a] = self.dm_read(addr, 2) as u16 as i16 as i32 as u32;
                    }
                }
                36 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    if a != 0 {
                        self.gpr[a] = self.dm_read(addr, 2);
                    }
                }
                37 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    if a != 0 {
                        self.gpr[a] = self.dm_read(addr, 4);
                    }
                }
                38 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    self.dmem[(addr & 0xFFF) as usize] = self.gpr[a] as u8;
                }
                39 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    self.dm_write(addr, 2, self.gpr[a]);
                }
                40 => {
                    let addr = self.gpr[b].wrapping_add(imm);
                    self.dm_write(addr, 4, self.gpr[a]);
                }
                41 => {
                    if self.gpr[a] == self.gpr[b] {
                        after = imm as usize;
                    }
                }
                42 => {
                    if self.gpr[a] != self.gpr[b] {
                        after = imm as usize;
                    }
                }
                48 => after = imm as usize,
                49 => {
                    self.gpr[31] = imm >> 16;
                    after = (imm & 1023) as usize;
                }
                50 => after = (self.gpr[b] as usize >> 2) & 1023,
                52 => {
                    if b == 0 {
                        let v = match c {
                            0..=6 => self.reg(c as u32),
                            7 => {
                                let old = u32::from(self.semaphore);
                                self.semaphore = true;
                                old
                            }
                            8..=11 => self.dpc_regs.0[c - 8],
                            _ => 0,
                        };
                        if a != 0 {
                            self.gpr[a] = v;
                        }
                    } else {
                        match c {
                            0 => self.latch_mem_addr = self.gpr[a] & MEM_ADDR_BITS,
                            1 => self.latch_dram_addr = self.gpr[a] & DRAM_ADDR_BITS,
                            7 => self.semaphore = false,
                            _ => {}
                        }
                    }
                }
                _ => return false,
            }
        }
        self.pc = (next_i << 2) as u16;
        self.next_pc = (after << 2) as u16;
        true
    }

    /// Step up to 3 fast scalar/memory/branch ops to reach an executable JIT block leader
    /// (e.g. `JR`/`BNE` + delay slot, or a 1..3-tick tail) without entering `run_quiet_core`.
    /// Kept out-of-line with `try_step_one_fast_op` inlined inside so only one copy of the
    /// fast-op switch exists in the binary and the direct JIT-leader path pays zero overhead.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline(never)]
    fn step_fast_to_jit(
        &mut self,
        cache: &ImemCache,
        cap: u32,
        check_safe: bool,
        stop_at_any_leader: bool,
    ) -> u32 {
        let mut stepped = 0u32;
        let max_fast = cap.min(3);
        while stepped < max_fast {
            let pc_i = (self.pc as usize >> 2) & 1023;
            let next_i = (self.next_pc as usize >> 2) & 1023;
            if next_i == ((pc_i + 1) & 1023) {
                let bl = u32::from(cache.jit_blen[pc_i]);
                if bl != 0 && (stop_at_any_leader || bl <= cap - stepped) {
                    break;
                }
            }
            if check_safe && cache.safe_steps_from(self.pc, self.next_pc) == 0 {
                break;
            }
            if !self.try_step_one_fast_op(cache, pc_i, next_i) {
                break;
            }
            stepped += 1;
        }
        stepped
    }

    /// Execute `steps` ticks already proven safe & quiet by [`Rsp::safe_steps_with`].
    #[inline(never)]
    pub(crate) fn run_quiet_unchecked_with_cache(&mut self, steps: u64, cache: &ImemCache) {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let jit_fn_idx = cache.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
            if jit_fn_idx != 0 && steps > 0 {
                let run_cap = steps.min(u64::from(u32::MAX)) as u32;
                let pc_i = (self.pc as usize >> 2) & 1023;
                let next_i = (self.next_pc as usize >> 2) & 1023;
                let mut ran;
                // Direct JIT-leader fast path (zero helper call on the ~90% common case).
                if next_i == ((pc_i + 1) & 1023)
                    && u32::from(cache.jit_blen[pc_i]).wrapping_sub(1) < run_cap
                {
                    let new_rem = self.run_jit_inner(jit_fn_idx, run_cap, cache);
                    ran = run_cap - new_rem;
                    if ran < run_cap && run_cap - ran <= 3 {
                        ran += self.step_fast_to_jit(cache, run_cap - ran, false, false);
                    }
                } else {
                    ran = self.step_fast_to_jit(cache, run_cap, false, false);
                    if ran < run_cap {
                        let rem = run_cap - ran;
                        let p2 = (self.pc as usize >> 2) & 1023;
                        let n2 = (self.next_pc as usize >> 2) & 1023;
                        if n2 == ((p2 + 1) & 1023)
                            && u32::from(cache.jit_blen[p2]).wrapping_sub(1) < rem
                        {
                            let new_rem = self.run_jit_inner(jit_fn_idx, rem, cache);
                            ran += rem - new_rem;
                            if ran < run_cap && run_cap - ran <= 3 {
                                ran += self.step_fast_to_jit(cache, run_cap - ran, false, false);
                            }
                        }
                    }
                }
                let rem_total = steps - u64::from(ran);
                if rem_total == 0 {
                    return;
                }
                self.run_quiet_core(rem_total, cache, false, false);
                return;
            }
        }
        self.run_quiet_core(steps, cache, false, false);
    }

    /// Fast inline Wasm SIMD128 non-overlapping copy for 8-byte-multiple slices (`dmem`, `gpr`,
    /// `vpr`, SP DMA). Uses 128-byte (8x `v128`) unrolled batches to maximize ARM64/x86 SIMD
    /// load/store pipelining while avoiding V8's out-of-line `WasmMemoryCopy` C++ runtime call.
    #[inline(never)]
    fn copy_aligned8(dst: &mut [u8], src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::{v128, v128_load, v128_store};
            let mut d = dst.as_mut_ptr();
            let mut s = src.as_ptr();
            let mut rem = dst.len();
            while rem >= 128 {
                let v0 = v128_load(s as *const v128);
                let v1 = v128_load(s.add(16) as *const v128);
                let v2 = v128_load(s.add(32) as *const v128);
                let v3 = v128_load(s.add(48) as *const v128);
                let v4 = v128_load(s.add(64) as *const v128);
                let v5 = v128_load(s.add(80) as *const v128);
                let v6 = v128_load(s.add(96) as *const v128);
                let v7 = v128_load(s.add(112) as *const v128);
                v128_store(d as *mut v128, v0);
                v128_store(d.add(16) as *mut v128, v1);
                v128_store(d.add(32) as *mut v128, v2);
                v128_store(d.add(48) as *mut v128, v3);
                v128_store(d.add(64) as *mut v128, v4);
                v128_store(d.add(80) as *mut v128, v5);
                v128_store(d.add(96) as *mut v128, v6);
                v128_store(d.add(112) as *mut v128, v7);
                // Prevent LLVM LoopIdiomRecognize from folding back into Wasm `memory.copy`.
                core::hint::black_box(());
                s = s.add(128);
                d = d.add(128);
                rem -= 128;
            }
            if rem >= 64 {
                let v0 = v128_load(s as *const v128);
                let v1 = v128_load(s.add(16) as *const v128);
                let v2 = v128_load(s.add(32) as *const v128);
                let v3 = v128_load(s.add(48) as *const v128);
                v128_store(d as *mut v128, v0);
                v128_store(d.add(16) as *mut v128, v1);
                v128_store(d.add(32) as *mut v128, v2);
                v128_store(d.add(48) as *mut v128, v3);
                s = s.add(64);
                d = d.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                v128_store(d as *mut v128, v128_load(s as *const v128));
                s = s.add(16);
                d = d.add(16);
                rem -= 16;
            }
            if rem >= 8 {
                (d as *mut u64).write_unaligned((s as *const u64).read_unaligned());
            }
            return;
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        dst.copy_from_slice(src);
    }

    /// Snapshot all RSP state that quiet instructions (`rsp_jit`) can modify.
    /// @ref LLP 0003#d4
    #[allow(dead_code)]
    #[inline(never)]
    pub(crate) fn save_quiet_snap(&self, snap: &mut RspQuietSnap) {
        Self::copy_aligned8(&mut snap.dmem, &*self.dmem);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            Self::copy_aligned8(
                core::slice::from_raw_parts_mut(snap.gpr.as_mut_ptr() as *mut u8, 128),
                core::slice::from_raw_parts(self.gpr.as_ptr() as *const u8, 128),
            );
            Self::copy_aligned8(
                core::slice::from_raw_parts_mut(snap.vpr.as_mut_ptr() as *mut u8, 512),
                core::slice::from_raw_parts(self.vpr.as_ptr() as *const u8, 512),
            );
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            snap.gpr = self.gpr;
            snap.vpr = self.vpr;
        }
        snap.acc_hi_md = self.acc_hi_md;
        snap.acc_lo = self.acc_lo;
        snap.pc = self.pc;
        snap.next_pc = self.next_pc;
        snap.vco = self.vco;
        snap.vcc = self.vcc;
        snap.vce = self.vce;
        snap.semaphore = self.semaphore;
        snap.latch_mem_addr = self.latch_mem_addr;
        snap.latch_dram_addr = self.latch_dram_addr;
        snap.div_in = self.div_in;
        snap.div_out = self.div_out;
        snap.div_dp = self.div_dp;
    }

    /// Restore RSP state saved by [`Rsp::save_quiet_snap`].
    #[inline(never)]
    pub(crate) fn restore_quiet_snap(&mut self, snap: &RspQuietSnap) {
        Self::copy_aligned8(&mut *self.dmem, &snap.dmem);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            Self::copy_aligned8(
                core::slice::from_raw_parts_mut(self.gpr.as_mut_ptr() as *mut u8, 128),
                core::slice::from_raw_parts(snap.gpr.as_ptr() as *const u8, 128),
            );
            Self::copy_aligned8(
                core::slice::from_raw_parts_mut(self.vpr.as_mut_ptr() as *mut u8, 512),
                core::slice::from_raw_parts(snap.vpr.as_ptr() as *const u8, 512),
            );
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            self.gpr = snap.gpr;
            self.vpr = snap.vpr;
        }
        self.acc_hi_md = snap.acc_hi_md;
        self.acc_lo = snap.acc_lo;
        self.pc = snap.pc;
        self.next_pc = snap.next_pc;
        self.vco = snap.vco;
        self.vcc = snap.vcc;
        self.vce = snap.vce;
        self.semaphore = snap.semaphore;
        self.latch_mem_addr = snap.latch_mem_addr;
        self.latch_dram_addr = snap.latch_dram_addr;
        self.div_in = snap.div_in;
        self.div_out = snap.div_out;
        self.div_dp = snap.div_dp;
    }

    /// Roll back a speculative quiet RSP lead chunk and replay the exact `actual_steps` retired by CPU.
    #[cfg(test)]
    #[inline(never)]
    pub(crate) fn rollback_quiet_lead(
        &mut self,
        actual_steps: u32,
        cache: &ImemCache,
        snap: &RspQuietSnap,
    ) {
        self.note_ahead_abort(cache, snap.pc, actual_steps);
        self.restore_quiet_snap(snap);
        if actual_steps > 0 {
            self.run_quiet_unchecked_with_cache(u64::from(actual_steps), cache);
            self.advance_dma_countdown(actual_steps);
        }
    }

    // ---- RSP-ahead window engine (LLP 0003#d4) ----

    #[inline(always)]
    pub(crate) fn clear_pace_guards(&mut self) {
        if self.pace_guard_n != 0 {
            self.pace_guard_n = 0;
            self.pace_guards = [(0, 0); 4];
        }
    }

    /// True if physical address `p` falls inside any active RSP-ahead RDRAM store guard.
    /// Guards are 8-byte aligned and CPU stores are size-aligned, so checking `p` is exact.
    #[inline(always)]
    pub(crate) fn pace_guard_hits(&self, p: usize) -> bool {
        let n = self.pace_guard_n as usize;
        if n == 0 {
            return false;
        }
        self.pace_guard_hits_cold(p, n)
    }

    #[cold]
    #[inline(never)]
    fn pace_guard_hits_cold(&self, p: usize, n: usize) -> bool {
        for &(lo, len) in &self.pace_guards[..n] {
            if p.wrapping_sub(lo as usize) < len as usize {
                return true;
            }
        }
        false
    }

    /// True if 4 KiB physical page `pg` overlaps any active RSP-ahead RDRAM store guard.
    #[inline(always)]
    pub(crate) fn pace_guard_overlaps_page(&self, pg: usize) -> bool {
        let n = self.pace_guard_n as usize;
        if n == 0 {
            return false;
        }
        self.pace_guard_overlaps_page_cold(pg, n)
    }

    #[cold]
    #[inline(never)]
    fn pace_guard_overlaps_page_cold(&self, pg: usize, n: usize) -> bool {
        let pp = pg << 12;
        for &(lo, len) in &self.pace_guards[..n] {
            let lo = lo as usize;
            let len = len as usize;
            if pp < lo + len && lo < pp + 4096 {
                return true;
            }
        }
        false
    }

    /// Snapshot all RSP state modified by an RSP-ahead window (`Q`/`A`/`B` ticks).
    /// @ref LLP 0003#d4 [implements]
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn save_ahead_snap(&self, s: &mut RspAheadSnap) {
        debug_assert_eq!(self.pending_dir, DmaDir::Idle);
        self.save_quiet_snap(&mut s.quiet);
        s.mem_addr = self.mem_addr;
        s.dram_addr = self.dram_addr;
        s.dma_len = self.dma_len;
        s.dma_dir = self.dma_dir;
        s.dma_remaining = self.dma_remaining;
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn restore_ahead_snap(&mut self, s: &RspAheadSnap) {
        self.restore_quiet_snap(&s.quiet);
        self.mem_addr = s.mem_addr;
        self.dram_addr = s.dram_addr;
        self.dma_len = s.dma_len;
        self.dma_dir = s.dma_dir;
        self.dma_remaining = s.dma_remaining;
    }

    #[inline]
    pub(crate) fn save_burst_ahead_meta(&mut self) {
        debug_assert_eq!(self.pending_dir, DmaDir::Idle);
        self.burst_ahead.mem_addr = self.mem_addr;
        self.burst_ahead.dram_addr = self.dram_addr;
        self.burst_ahead.dma_len = self.dma_len;
        self.burst_ahead.dma_dir = self.dma_dir;
        self.burst_ahead.dma_remaining = self.dma_remaining;
        self.burst_ahead.landings = 0;
    }

    #[inline]
    pub(crate) fn restore_burst_ahead_meta(&mut self) {
        self.mem_addr = self.burst_ahead.mem_addr;
        self.dram_addr = self.burst_ahead.dram_addr;
        self.dma_len = self.burst_ahead.dma_len;
        self.dma_dir = self.burst_ahead.dma_dir;
        self.dma_remaining = self.burst_ahead.dma_remaining;
        self.burst_ahead.landings = 0;
    }

    /// Cheap pre-check before taking a snapshot: true iff the very next RSP tick is class Q, A, or B
    /// (so `run_ahead` will retire at least 1 tick without immediately stopping at a Class C barrier).
    #[inline]
    pub(crate) fn can_start_ahead_tick(
        &self,
        ram_len: usize,
        cache: &ImemCache,
        landing_ok: impl Fn(usize, usize) -> bool,
    ) -> bool {
        if self.halted() || self.single_step() || self.pending_dir != DmaDir::Idle {
            return false;
        }
        if self.dma_remaining == 1 {
            if self.pace_guard_n as usize >= self.pace_guards.len() {
                return false;
            }
            return self
                .class_b_params(ram_len, cache)
                .is_some_and(|(_, dram, len)| landing_ok(dram, len));
        }
        cache.safe_steps_from(self.pc, self.next_pc) > 0
            || self.class_a_params(ram_len, cache).is_some()
    }

    /// Cache-free barrier check used by `Machine::pace_at_barrier` when in step.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn next_tick_is_barrier(
        &self,
        ram_len: usize,
        landing_ok: impl Fn(usize, usize) -> bool,
    ) -> bool {
        if self.halted() || self.single_step() || self.pending_dir != DmaDir::Idle {
            return true;
        }
        let instr = self.fetch();
        let instr_quiet = ImemCache::is_safe_quiet_instr(instr)
            && (self.next_pc == (self.pc.wrapping_add(4) & 0xFFC)
                || !ImemCache::is_branch_or_jump(instr));
        if self.dma_remaining == 1 {
            if !instr_quiet
                || self.dma_dir != DmaDir::ToRsp
                || (self.dma_len & 0x000F_F000) != 0
                || (self.mem_addr & 0x1000) != 0
                || self.pace_guard_n as usize >= self.pace_guards.len()
            {
                return true;
            }
            let off = (self.mem_addr & 0xFF8) as usize;
            let len = ((self.dma_len & 0xFFF) | 7) as usize + 1;
            let dram = (self.dram_addr & DRAM_ADDR_BITS) as usize;
            return !(off + len <= 4096 && dram + len <= ram_len && landing_ok(dram, len));
        }
        if instr_quiet {
            return false;
        }
        if self.dma_remaining == 0 && (instr >> 21) == 0x204 {
            let rd = (instr >> 11) & 31;
            if rd == 2 || rd == 3 {
                let rt = ((instr >> 16) & 31) as usize;
                let reg = self.gpr[rt] & LEN_BITS;
                if (reg & 0x000F_F000) == 0 {
                    let len = ((reg & 0xFFF) | 7) as usize + 1;
                    let dram = (self.latch_dram_addr & DRAM_ADDR_BITS) as usize;
                    if dram + len <= ram_len {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Run up to `max` ticks of class Q/A/B from the current state with exact per-tick
    /// DMA countdown. Stops cleanly before any Class C tick or when `max` ticks are reached.
    /// Callers must zero `safe_store_map` for any new entries pushed to `self.pace_guards`.
    /// @ref LLP 0003#d4 [implements]
    #[inline]
    pub(crate) fn run_ahead(
        &mut self,
        max: u32,
        ram: &[u8],
        cache: &ImemCache,
        landing_ok: impl Fn(usize, usize) -> bool,
    ) -> AheadRun {
        self.run_ahead_dyn(max, ram, cache, &landing_ok, false)
    }

    #[inline(never)]
    fn run_ahead_dyn(
        &mut self,
        max: u32,
        ram: &[u8],
        cache: &ImemCache,
        landing_ok: &dyn Fn(usize, usize) -> bool,
        exact_cap: bool,
    ) -> AheadRun {
        let _ = exact_cap;
        if max == 0 {
            return AheadRun {
                ticks: 0,
                landings: 0,
                stop: AheadStop::Cap,
            };
        }
        if self.halted() || self.single_step() || self.pending_dir != DmaDir::Idle {
            return AheadRun {
                ticks: 0,
                landings: 0,
                stop: AheadStop::Barrier,
            };
        }
        let mut ticks = 0u32;
        let mut landings = 0u32;
        while ticks < max {
            let mut landed_this_iter = false;
            // Step 1: Class B guarded landing when `dma_remaining == 1`.
            if self.dma_remaining == 1 {
                // If a soft-cap stop would immediately decline the JIT block at `self.pc`,
                // stop BEFORE landing the DMA so the landing and its paired instruction remain
                // strictly atomic (never committing a DMA one tick early).
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if !exact_cap && ticks >= 32 {
                    let jit_fn_idx = cache.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
                    if jit_fn_idx != 0 {
                        let pc_i = (self.pc as usize >> 2) & 1023;
                        let next_i = (self.next_pc as usize >> 2) & 1023;
                        if next_i == ((pc_i + 1) & 1023)
                            && u32::from(cache.jit_blen[pc_i]) > max - ticks
                        {
                            return AheadRun {
                                ticks,
                                landings,
                                stop: AheadStop::Cap,
                            };
                        }
                    }
                }
                let Some((off, dram, len)) = self.class_b_params(ram.len(), cache) else {
                    return AheadRun {
                        ticks,
                        landings,
                        stop: AheadStop::Barrier,
                    };
                };
                if !landing_ok(dram, len) {
                    return AheadRun {
                        ticks,
                        landings,
                        stop: AheadStop::Barrier,
                    };
                }
                let lo_u32 = dram as u32;
                let len_u32 = len as u32;
                let cur_n = self.pace_guard_n as usize;
                let mut dup = false;
                for &(glo, glen) in &self.pace_guards[..cur_n] {
                    if glo == lo_u32 && glen == len_u32 {
                        dup = true;
                        break;
                    }
                }
                if !dup && cur_n >= self.pace_guards.len() {
                    return AheadRun {
                        ticks,
                        landings,
                        stop: AheadStop::Barrier,
                    };
                }
                Self::copy_aligned8(&mut self.dmem[off..off + len], &ram[dram..dram + len]);
                let skip = ((self.dma_len >> 20) & 0xFF8) as usize;
                self.mem_addr = ((off + len) & 0xFFF) as u32;
                self.dram_addr = (dram + len + skip) as u32 & DRAM_ADDR_BITS;
                self.dma_len = (self.dma_len & 0xFF80_0000) | 0xFF8;
                self.dma_dir = DmaDir::Idle;
                self.dma_remaining = 0;
                if !dup {
                    self.pace_guards[cur_n] = (lo_u32, len_u32);
                    self.pace_guard_n = (cur_n + 1) as u8;
                }
                landings += 1;
                landed_this_iter = true;
                // The landing tick's own quiet instruction MUST execute immediately in Step 2;
                // no soft-cap exit may return with `n == 0` while `landed_this_iter` is true.
            }

            // Step 2: Quiet stretch up to remaining budget or `dma_remaining - 1`.
            let rem = max - ticks;
            let q = if self.dma_remaining > 1 {
                rem.min(self.dma_remaining - 1)
            } else {
                rem
            };
            let mut n = 0u32;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let jit_fn_idx = cache.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if jit_fn_idx != 0 {
                let pc_i = (self.pc as usize >> 2) & 1023;
                let next_i = (self.next_pc as usize >> 2) & 1023;
                if next_i == ((pc_i + 1) & 1023) {
                    let bl = u32::from(cache.jit_blen[pc_i]);
                    if bl != 0 {
                        if bl <= q {
                            let new_rem = self.run_jit_inner(jit_fn_idx, q, cache);
                            n = q - new_rem;
                        } else if !landed_this_iter && !exact_cap && q == rem && ticks >= 32 {
                            return AheadRun {
                                ticks,
                                landings,
                                stop: AheadStop::Cap,
                            };
                        }
                    }
                }
                if n == 0 {
                    let soft_stop = !landed_this_iter && !exact_cap && q == rem && ticks >= 32;
                    n = self.step_fast_to_jit(cache, q, true, soft_stop);
                    if n < q {
                        let tail = q - n;
                        let p2 = (self.pc as usize >> 2) & 1023;
                        let n2 = (self.next_pc as usize >> 2) & 1023;
                        if n2 == ((p2 + 1) & 1023) {
                            let bl = u32::from(cache.jit_blen[p2]);
                            if bl != 0 {
                                if bl <= tail {
                                    let new_rem = self.run_jit_inner(jit_fn_idx, tail, cache);
                                    n += tail - new_rem;
                                } else if (!landed_this_iter || n > 0)
                                    && !exact_cap
                                    && q == rem
                                    && ticks + n >= 32
                                {
                                    if n > 0 {
                                        self.advance_dma_countdown(n);
                                        ticks += n;
                                    }
                                    return AheadRun {
                                        ticks,
                                        landings,
                                        stop: AheadStop::Cap,
                                    };
                                }
                            }
                        }
                    }
                }
            }
            if n < q && cache.safe_steps_from(self.pc, self.next_pc) > 0 {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if jit_fn_idx != 0 {
                    let pc_i = (self.pc as usize >> 2) & 1023;
                    let next_i = (self.next_pc as usize >> 2) & 1023;
                    let tail = q - n;
                    if (!landed_this_iter || n > 0)
                        && !exact_cap
                        && q == rem
                        && ticks + n >= 32
                        && next_i == ((pc_i + 1) & 1023)
                        && u32::from(cache.jit_blen[pc_i]) > tail
                    {
                        if n > 0 {
                            self.advance_dma_countdown(n);
                            ticks += n;
                        }
                        return AheadRun {
                            ticks,
                            landings,
                            stop: AheadStop::Cap,
                        };
                    } else if tail <= 3 {
                        n += self.step_fast_to_jit(cache, tail, true, false);
                    }
                }
                if n < q && cache.safe_steps_from(self.pc, self.next_pc) > 0 {
                    n += self.run_quiet_core(u64::from(q - n), cache, true, false) as u32;
                }
            }
            debug_assert!(!landed_this_iter || n > 0, "Class B DMA landing must charge at least 1 tick");
            if n > 0 {
                self.advance_dma_countdown(n);
                ticks += n;
                if ticks >= max {
                    return AheadRun {
                        ticks,
                        landings,
                        stop: AheadStop::Cap,
                    };
                }
                if n == q {
                    // Reached `dma_remaining == 1`; loop to Step 1.
                    continue;
                }
            }

            // Step 3: Quiet stretch stopped early at a statically unsafe instruction.
            // Execute Class A (idle single-row DMA start `MTC0 c2/c3`), else stop at Barrier.
            if let Some((dir, reg, len)) = self.class_a_params(ram.len(), cache) {
                self.mem_addr = self.latch_mem_addr;
                self.dram_addr = self.latch_dram_addr;
                self.dma_len = reg;
                self.dma_dir = dir;
                self.dma_remaining = 1 + (len >> 3) as u32;
                let delay = self.next_pc;
                self.pc = delay;
                self.next_pc = (delay + 4) & 0xFFC;
                ticks += 1;
                continue;
            }
            return AheadRun {
                ticks,
                landings,
                stop: AheadStop::Barrier,
            };
        }
        AheadRun {
            ticks,
            landings,
            stop: AheadStop::Cap,
        }
    }

    /// Restore `s`, clear guards, and replay exactly `consumed` ticks via `run_ahead`.
    /// Returns the number of Class B landings replayed so the caller can update `profile.sp_dmas`.
    /// Leaves `pace_guards` empty on return (`W4`/`W5`).
    /// @ref LLP 0003#d4 [implements]
    #[allow(dead_code)]
    #[inline(never)]
    pub(crate) fn rollback_ahead(
        &mut self,
        consumed: u32,
        ram: &[u8],
        cache: &ImemCache,
        s: &RspAheadSnap,
    ) -> u32 {
        self.restore_ahead_snap(s);
        self.clear_pace_guards();
        if consumed == 0 {
            return 0;
        }
        let r = self.run_ahead_dyn(consumed, ram, cache, &|_, _| true, true);
        debug_assert_eq!(r.ticks, consumed);
        self.clear_pace_guards();
        r.landings
    }

    /// Rollback for the interpreter's in-burst ahead window (quiet snap + `burst_ahead` DMA meta).
    #[inline(never)]
    pub(crate) fn rollback_burst_ahead(
        &mut self,
        consumed: u32,
        ram: &[u8],
        cache: &ImemCache,
        snap: &RspQuietSnap,
    ) -> u32 {
        self.note_ahead_abort(cache, snap.pc, consumed);
        self.restore_quiet_snap(snap);
        self.restore_burst_ahead_meta();
        self.clear_pace_guards();
        if consumed == 0 {
            return 0;
        }
        let r = self.run_ahead_dyn(consumed, ram, cache, &|_, _| true, true);
        debug_assert_eq!(r.ticks, consumed);
        self.clear_pace_guards();
        r.landings
    }

    // ---- Deterministic leaky-bucket ahead heuristics (W6) ----

    #[inline(always)]
    pub(crate) fn lead_cap(&self, cache: &ImemCache) -> u16 {
        cache.lead_cap.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Check and decrement per-PC and global backoff skip counters. Returns `true` if skipped.
    #[inline]
    pub(crate) fn check_ahead_skip(&self, cache: &ImemCache) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let gskip = cache.lead_global_skip.load(Relaxed);
        if gskip > 0 {
            cache.lead_global_skip.store(gskip - 1, Relaxed);
            return true;
        }
        let pc_i = (self.pc as usize >> 2) & 1023;
        let skip = cache.lead_skip[pc_i].load(Relaxed);
        if skip > 0 {
            cache.lead_skip[pc_i].store(skip - 1, Relaxed);
            return true;
        }
        false
    }

    #[inline]
    pub(crate) fn note_short_ahead(&self, cache: &ImemCache, start_pc: u16) {
        use std::sync::atomic::Ordering::Relaxed;
        let pc_i = (start_pc as usize >> 2) & 1023;
        cache.lead_skip[pc_i].store(32, Relaxed);
        cache.lead_dirty.store(1, Relaxed);
    }

    #[inline]
    pub(crate) fn note_ahead_commit(&self, cache: &ImemCache) {
        use std::sync::atomic::Ordering::Relaxed;
        let credit = cache.lead_rb_credit.load(Relaxed);
        if credit > 0 {
            cache.lead_rb_credit.store(credit - 1, Relaxed);
        }
        let cur_cap = cache.lead_cap.load(Relaxed);
        if cur_cap < 768 {
            cache
                .lead_cap
                .store(cur_cap.saturating_add(48).min(768), Relaxed);
        }
    }

    #[inline]
    pub(crate) fn note_ahead_abort(&self, cache: &ImemCache, start_pc: u16, actual_steps: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        cache.lead_pending.store(0, Relaxed);
        let credit = cache.lead_rb_credit.load(Relaxed).saturating_add(2).min(32);
        cache.lead_rb_credit.store(credit, Relaxed);
        cache.lead_dirty.store(1, Relaxed);
        let cur_cap = cache.lead_cap.load(Relaxed);
        let target_cap = actual_steps.clamp(192, 768) as u16;
        if target_cap < cur_cap {
            let next_cap = ((u32::from(cur_cap) + u32::from(target_cap)) / 2) as u16;
            cache.lead_cap.store(next_cap.max(192), Relaxed);
        }
        if credit >= 20 {
            let pc_i = (start_pc as usize >> 2) & 1023;
            let cur_skip = cache.lead_skip[pc_i].load(Relaxed);
            cache.lead_skip[pc_i].store(cur_skip.saturating_add(16).min(64), Relaxed);
            let cur_gskip = cache.lead_global_skip.load(Relaxed);
            let gskip_add = if credit >= 28 { 16 } else { 4 };
            cache
                .lead_global_skip
                .store(cur_gskip.saturating_add(gskip_add).min(24), Relaxed);
        }
    }

    /// Execute up to `max_steps` quiet ticks, preferring to stop cleanly at a JIT block leader
    /// rather than interpreting a trailing `rem < blen` tail in Rust when the caller intends
    /// to continue stepping. Returns `0` when already positioned at a compiled JIT block leader
    /// whose length exceeds `max_steps`, allowing the caller to accumulate debt until the full
    /// block can run in `rsp_jit` without stepping mid-block into `run_quiet_core`.
    #[inline(never)]
    pub(crate) fn run_quiet_jit_prefer(&mut self, max_steps: u64, cache: &ImemCache) -> u64 {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let jit_fn_idx = cache.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
            if jit_fn_idx != 0 && max_steps >= 1 {
                let run_cap = max_steps.min(u64::from(u32::MAX)) as u32;
                let pc_i = (self.pc as usize >> 2) & 1023;
                let next_i = (self.next_pc as usize >> 2) & 1023;
                let bl = u32::from(cache.jit_blen[pc_i]);
                if next_i == ((pc_i + 1) & 1023) && bl != 0 {
                    if bl <= run_cap {
                        let new_rem = self.run_jit_inner(jit_fn_idx, run_cap, cache);
                        let ran = u64::from(run_cap - new_rem);
                        if ran > 0 {
                            return ran;
                        }
                    } else {
                        return 0;
                    }
                }
                let stepped = self.step_fast_to_jit(cache, run_cap, false, true);
                let rem = run_cap - stepped;
                if rem == 0 {
                    return u64::from(stepped);
                }
                if stepped > 0 {
                    let p2 = (self.pc as usize >> 2) & 1023;
                    let n2 = (self.next_pc as usize >> 2) & 1023;
                    let bl2 = u32::from(cache.jit_blen[p2]);
                    if n2 == ((p2 + 1) & 1023) && bl2 != 0 {
                        if bl2 <= rem {
                            let new_rem = self.run_jit_inner(jit_fn_idx, rem, cache);
                            return u64::from(stepped + (rem - new_rem));
                        } else {
                            return u64::from(stepped);
                        }
                    }
                    return u64::from(stepped)
                        + self.run_quiet_core(max_steps - u64::from(stepped), cache, false, true);
                }
            }
        }
        self.run_quiet_core(max_steps, cache, false, true)
    }

    /// Execute `steps` ticks already proven safe & quiet by `guaranteed_quiet_steps`.
    /// Caller settles `dma_remaining` and profiles/counts `steps`.
    #[inline(never)]
    pub fn run_quiet_unchecked(&mut self, steps: u64) {
        let cache = self.take_imem_cache();
        self.run_quiet_unchecked_with_cache(steps, &cache);
        self.put_imem_cache(cache);
    }

    #[inline(always)]
    pub fn acc_hi(&self) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return simd::store(simd::pack_hi16(
                simd::load_i32x4(&self.acc_hi_md[0]),
                simd::load_i32x4(&self.acc_hi_md[1]),
            ));
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let a = &self.acc_hi_md;
            [
                (a[0][0] >> 16) as u16,
                (a[0][1] >> 16) as u16,
                (a[0][2] >> 16) as u16,
                (a[0][3] >> 16) as u16,
                (a[1][0] >> 16) as u16,
                (a[1][1] >> 16) as u16,
                (a[1][2] >> 16) as u16,
                (a[1][3] >> 16) as u16,
            ]
        }
    }

    #[inline(always)]
    pub fn acc_md(&self) -> [u16; 8] {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            return simd::store(simd::pack_lo16(
                simd::load_i32x4(&self.acc_hi_md[0]),
                simd::load_i32x4(&self.acc_hi_md[1]),
            ));
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let a = &self.acc_hi_md;
            [
                a[0][0] as u16,
                a[0][1] as u16,
                a[0][2] as u16,
                a[0][3] as u16,
                a[1][0] as u16,
                a[1][1] as u16,
                a[1][2] as u16,
                a[1][3] as u16,
            ]
        }
    }

    #[inline(never)]
    fn run_quiet_core(
        &mut self,
        max_steps: u64,
        cache: &ImemCache,
        until_unsafe: bool,
        prefer_jit_stop: bool,
    ) -> u64 {
        let _ = prefer_jit_stop;
        let words = &cache.words;
        let ops = &cache.ops;
        let mut pc_i = (self.pc as usize >> 2) & 1023;
        let mut next_i = (self.next_pc as usize >> 2) & 1023;
        let mut done = 0u64;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let jit_fn_idx = cache.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
        let mut target = if until_unsafe {
            let s = cache.safe_steps_from((pc_i << 2) as u16, (next_i << 2) as u16);
            if s == 0 {
                self.pc = (pc_i << 2) as u16;
                self.next_pc = (next_i << 2) as u16;
                return done;
            }
            max_steps.min(done + u64::from(s))
        } else {
            max_steps
        };
        loop {
            let mut rem = (target - done) as u32;
            done = target;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if jit_fn_idx == 0 {
                let prev = cache.jit_hits.load(std::sync::atomic::Ordering::Relaxed);
                if prev < Self::JIT_HOT_THRESHOLD {
                    cache
                        .jit_hits
                        .store(prev.saturating_add(rem), std::sync::atomic::Ordering::Relaxed);
                }
            }
            while rem != 0 {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if jit_fn_idx != 0 && (until_unsafe || rem > 1) && next_i == ((pc_i + 1) & 1023) {
                    let bl = u32::from(cache.jit_blen[pc_i & 1023]);
                    if bl != 0 {
                        if until_unsafe {
                            let cur_done = done - u64::from(rem);
                            let full_rem = max_steps - cur_done;
                            let run_cap = full_rem.min(u64::from(u32::MAX)) as u32;
                            if bl <= run_cap {
                                self.pc = (pc_i << 2) as u16;
                                self.next_pc = (next_i << 2) as u16;
                                let new_rem = self.run_jit_inner(jit_fn_idx, run_cap, cache);
                                let ran = run_cap - new_rem;
                                pc_i = (self.pc as usize >> 2) & 1023;
                                next_i = (self.next_pc as usize >> 2) & 1023;
                                if ran > 0 {
                                    done = cur_done + u64::from(ran);
                                    if prefer_jit_stop
                                        && (new_rem < 32
                                            || cache.safe_steps_from(self.pc, self.next_pc) == 0)
                                    {
                                        return done;
                                    }
                                    break;
                                }
                            } else if prefer_jit_stop && cur_done > 0 {
                                self.pc = (pc_i << 2) as u16;
                                self.next_pc = (next_i << 2) as u16;
                                return cur_done;
                            }
                        } else if bl <= rem {
                            self.pc = (pc_i << 2) as u16;
                            self.next_pc = (next_i << 2) as u16;
                            let new_rem = self.run_jit_inner(jit_fn_idx, rem, cache);
                            pc_i = (self.pc as usize >> 2) & 1023;
                            next_i = (self.next_pc as usize >> 2) & 1023;
                            if new_rem == 0 {
                                break;
                            }
                            if prefer_jit_stop {
                                let cur_done = done - u64::from(new_rem);
                                if cur_done > 0 {
                                    done = cur_done;
                                    break;
                                }
                            }
                            rem = new_rem;
                        } else if prefer_jit_stop && done > u64::from(rem) {
                            done -= u64::from(rem);
                            break;
                        }
                    }
                }
                rem -= 1;
                let raw = ops[pc_i & 1023];
                let lo = raw as u32;
                let tag = lo & 0xFF;
                let delay = next_i;
                let mut after = (delay + 1) & 1023;
                if tag == 1 {
                    let res = self.vector_op_inner((raw >> 32) as u32);
                    debug_assert!(res.is_ok(), "guaranteed-safe RSP vector op faulted");
                } else if tag != 0 {
                    let a = ((lo >> 8) & 31) as usize;
                    let b = ((lo >> 16) & 31) as usize;
                    let c = ((lo >> 24) & 31) as usize;
                    let imm = (raw >> 32) as u32;
                    match tag {
                    2 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        let da = (addr & 0xFFF) as usize;
                        if (da & 15) == 0 {
                            let bytes: &[u8; 16] = self.dmem[da..da + 16].try_into().unwrap();
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            simd::load_be16_to(bytes, &mut self.vpr[a]);
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            {
                                self.vpr[a] = [
                                    u16::from_be_bytes([bytes[0], bytes[1]]),
                                    u16::from_be_bytes([bytes[2], bytes[3]]),
                                    u16::from_be_bytes([bytes[4], bytes[5]]),
                                    u16::from_be_bytes([bytes[6], bytes[7]]),
                                    u16::from_be_bytes([bytes[8], bytes[9]]),
                                    u16::from_be_bytes([bytes[10], bytes[11]]),
                                    u16::from_be_bytes([bytes[12], bytes[13]]),
                                    u16::from_be_bytes([bytes[14], bytes[15]]),
                                ];
                            }
                        } else {
                            let _ = self.lwc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    3 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        let da = (addr & 0xFFF) as usize;
                        if (da & 15) == 0 {
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            {
                                let out: &mut [u8; 16] = (&mut self.dmem[da..da + 16]).try_into().unwrap();
                                simd::store_be16(&self.vpr[a], out);
                            }
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            {
                                let v = self.vbytes(a);
                                self.dmem[da..da + 16].copy_from_slice(&v);
                            }
                        } else {
                            let _ = self.swc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    4 => {
                        let da = (self.gpr[b].wrapping_add(imm) & 0xFFF) as usize;
                        if da <= 4088 {
                            let lane = c.min(4);
                            let bytes: &[u8; 8] = self.dmem[da..da + 8].try_into().unwrap();
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            {
                                let dst: &mut [u16; 4] = (&mut self.vpr[a][lane..lane + 4]).try_into().unwrap();
                                simd::load_be16_4_to(bytes, dst);
                            }
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            {
                                let v = &mut self.vpr[a];
                                v[lane] = u16::from_be_bytes([bytes[0], bytes[1]]);
                                v[lane + 1] = u16::from_be_bytes([bytes[2], bytes[3]]);
                                v[lane + 2] = u16::from_be_bytes([bytes[4], bytes[5]]);
                                v[lane + 3] = u16::from_be_bytes([bytes[6], bytes[7]]);
                            }
                        } else {
                            let _ = self.lwc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    5 => {
                        let da = (self.gpr[b].wrapping_add(imm) & 0xFFF) as usize;
                        if da <= 4088 {
                            let lane = c.min(4);
                            let out: &mut [u8; 8] = (&mut self.dmem[da..da + 8]).try_into().unwrap();
                            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                            {
                                let src: &[u16; 4] = (&self.vpr[a][lane..lane + 4]).try_into().unwrap();
                                simd::store_be16_4(src, out);
                            }
                            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                            {
                                let v = &self.vpr[a];
                                let b0 = v[lane].to_be_bytes();
                                let b1 = v[lane + 1].to_be_bytes();
                                let b2 = v[lane + 2].to_be_bytes();
                                let b3 = v[lane + 3].to_be_bytes();
                                *out = [b0[0], b0[1], b1[0], b1[1], b2[0], b2[1], b3[0], b3[1]];
                            }
                        } else {
                            let _ = self.swc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    6 => {
                        let da = (self.gpr[b].wrapping_add(imm) & 0xFFF) as usize;
                        if da <= 4092 {
                            let lane = c.min(6);
                            let bytes: &[u8; 4] = self.dmem[da..da + 4].try_into().unwrap();
                            self.vpr[a][lane] = u16::from_be_bytes([bytes[0], bytes[1]]);
                            self.vpr[a][lane + 1] = u16::from_be_bytes([bytes[2], bytes[3]]);
                        } else {
                            let _ = self.lwc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    7 => {
                        let da = (self.gpr[b].wrapping_add(imm) & 0xFFF) as usize;
                        if da <= 4092 {
                            let lane = c.min(6);
                            let b0 = self.vpr[a][lane].to_be_bytes();
                            let b1 = self.vpr[a][lane + 1].to_be_bytes();
                            let out: &mut [u8; 4] = (&mut self.dmem[da..da + 4]).try_into().unwrap();
                            *out = [b0[0], b0[1], b1[0], b1[1]];
                        } else {
                            let _ = self.swc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    8 => {
                        let da = (self.gpr[b].wrapping_add(imm) & 0xFFF) as usize;
                        if da <= 4094 {
                            self.vpr[a][c & 7] = u16::from_be_bytes([self.dmem[da], self.dmem[da + 1]]);
                        } else {
                            let _ = self.lwc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    9 => {
                        let da = (self.gpr[b].wrapping_add(imm) & 0xFFF) as usize;
                        if da <= 4094 {
                            let bytes = self.vpr[a][c & 7].to_be_bytes();
                            self.dmem[da] = bytes[0];
                            self.dmem[da + 1] = bytes[1];
                        } else {
                            let _ = self.swc2(words[pc_i & 1023], self.gpr[b]);
                        }
                    }
                    10 => {
                        let _ = self.lwc2(imm, self.gpr[b]);
                    }
                    11 => {
                        let _ = self.swc2(imm, self.gpr[b]);
                    }
                    12 => self.gpr[a] = self.gpr[b].wrapping_add(imm),
                    13 => self.gpr[a] = self.gpr[b].wrapping_add(self.gpr[c]),
                    14 => self.gpr[a] = self.gpr[b].wrapping_sub(self.gpr[c]),
                    15 => self.gpr[a] = self.gpr[b] << c,
                    16 => self.gpr[a] = self.gpr[b] >> c,
                    17 => self.gpr[a] = ((self.gpr[b] as i32) >> c) as u32,
                    18 => self.gpr[a] = self.gpr[b] << (self.gpr[c] & 31),
                    19 => self.gpr[a] = self.gpr[b] >> (self.gpr[c] & 31),
                    20 => self.gpr[a] = ((self.gpr[b] as i32) >> (self.gpr[c] & 31)) as u32,
                    21 => self.gpr[a] = self.gpr[b] & self.gpr[c],
                    22 => self.gpr[a] = self.gpr[b] | self.gpr[c],
                    23 => self.gpr[a] = self.gpr[b] ^ self.gpr[c],
                    24 => self.gpr[a] = !(self.gpr[b] | self.gpr[c]),
                    25 => self.gpr[a] = ((self.gpr[b] as i32) < (self.gpr[c] as i32)) as u32,
                    26 => self.gpr[a] = (self.gpr[b] < self.gpr[c]) as u32,
                    27 => self.gpr[a] = self.gpr[b] & imm,
                    28 => self.gpr[a] = self.gpr[b] | imm,
                    29 => self.gpr[a] = self.gpr[b] ^ imm,
                    30 => self.gpr[a] = imm,
                    31 => self.gpr[a] = ((self.gpr[b] as i32) < (imm as i32)) as u32,
                    32 => self.gpr[a] = (self.gpr[b] < imm) as u32,
                    33 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.gpr[a] = self.dmem[(addr & 0xFFF) as usize] as i8 as i32 as u32;
                    }
                    34 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.gpr[a] = u32::from(self.dmem[(addr & 0xFFF) as usize]);
                    }
                    35 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.gpr[a] = self.dm_read(addr, 2) as u16 as i16 as i32 as u32;
                    }
                    36 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.gpr[a] = self.dm_read(addr, 2);
                    }
                    37 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.gpr[a] = self.dm_read(addr, 4);
                    }
                    38 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.dmem[(addr & 0xFFF) as usize] = self.gpr[a] as u8;
                    }
                    39 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.dm_write(addr, 2, self.gpr[a]);
                    }
                    40 => {
                        let addr = self.gpr[b].wrapping_add(imm);
                        self.dm_write(addr, 4, self.gpr[a]);
                    }
                    41 => {
                        if self.gpr[a] == self.gpr[b] {
                            after = imm as usize;
                        }
                    }
                    42 => {
                        if self.gpr[a] != self.gpr[b] {
                            after = imm as usize;
                        }
                    }
                    43 => {
                        if (self.gpr[a] as i32) <= 0 {
                            after = imm as usize;
                        }
                    }
                    44 => {
                        if (self.gpr[a] as i32) > 0 {
                            after = imm as usize;
                        }
                    }
                    45 => {
                        if (self.gpr[a] as i32) < 0 {
                            after = imm as usize;
                        }
                    }
                    46 => {
                        if (self.gpr[a] as i32) >= 0 {
                            after = imm as usize;
                        }
                    }
                    47 => {
                        let val = self.gpr[a] as i32;
                        self.gpr[31] = imm >> 16;
                        if (val >= 0) == (c != 0) {
                            after = (imm & 1023) as usize;
                        }
                    }
                    48 => after = imm as usize,
                    49 => {
                        self.gpr[31] = imm >> 16;
                        after = (imm & 1023) as usize;
                    }
                    50 => {
                        after = (self.gpr[b] as usize >> 2) & 1023;
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        if jit_fn_idx == 0 && cache.jit_blen[after] == 0 {
                            cache.record_extra_leader(after);
                        }
                    }
                    51 => {
                        after = (self.gpr[b] as usize >> 2) & 1023;
                        if a != 0 {
                            self.gpr[a] = imm;
                        }
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        if jit_fn_idx == 0 && cache.jit_blen[after] == 0 {
                            cache.record_extra_leader(after);
                        }
                    }
                    52 => {
                        if b == 0 {
                            let v = match c {
                                0..=6 => self.reg(c as u32),
                                7 => {
                                    let old = u32::from(self.semaphore);
                                    self.semaphore = true;
                                    old
                                }
                                8..=11 => self.dpc_regs.0[c - 8],
                                _ => 0,
                            };
                            if a != 0 {
                                self.gpr[a] = v;
                            }
                        } else {
                            match c {
                                0 => self.latch_mem_addr = self.gpr[a] & MEM_ADDR_BITS,
                                1 => self.latch_dram_addr = self.gpr[a] & DRAM_ADDR_BITS,
                                _ => self.semaphore = false,
                            }
                        }
                    }
                    _ => {
                        if let Ok(Some((reg, v))) = self.cop2_move(imm, self.gpr[a]) {
                            if reg != 0 {
                                self.gpr[reg] = v;
                            }
                        }
                    }
                    }
                }
                pc_i = delay;
                next_i = after;
            }
            if !until_unsafe || done >= max_steps {
                break;
            }
            let s = if next_i == ((pc_i + 1) & 1023) {
                let idx = pc_i & 1023;
                let s = cache.safe_steps[idx];
                if s == 2 {
                    let w = words[idx];
                    if (w >> 26) == 0 && ((w & 63) == 8 || (w & 63) == 9) {
                        let rs = ((w >> 21) & 31) as usize;
                        let tgt = (self.gpr[rs] as usize >> 2) & 1023;
                        cache.safe_steps[tgt].saturating_add(2).min(SAFE_CAP)
                    } else {
                        s
                    }
                } else {
                    s
                }
            } else {
                cache.safe_steps_from((pc_i << 2) as u16, (next_i << 2) as u16)
            };
            if s == 0 {
                break;
            }
            target = max_steps.min(done + u64::from(s));
        }
        self.pc = (pc_i << 2) as u16;
        self.next_pc = (next_i << 2) as u16;
        done
    }

    #[inline(always)]
    pub fn fetch_pc(&self) -> u32 {
        self.fetch()
    }

    /// Execute one already-fetched quiet instruction checked by `instr_quiet_no_dpc`.
    /// Kept out-of-line so `ram_burst::<true, _>` does not inline the entire RSP
    /// decoder into the VR4300 CPU loop.
    #[inline(always)]
    fn exec_quiet_inner<const CHECKED: bool>(&mut self, instr: u32, pc_ref: &mut u16, next_pc_ref: &mut u16) -> Result<(), RspFault> {
        let pc = *pc_ref;
        let delay = *next_pc_ref;
        let mut after = (delay + 4) & 0xFFC;
        let rs = ((instr >> 21) & 31) as usize;
        let rt = ((instr >> 16) & 31) as usize;
        match instr >> 26 {
            0 => {
                let rd = ((instr >> 11) & 31) as usize;
                let funct = instr & 63;
                match funct {
                    0x00 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rt] << ((instr >> 6) & 31);
                        }
                    }
                    0x02 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rt] >> ((instr >> 6) & 31);
                        }
                    }
                    0x03 => {
                        if rd != 0 {
                            self.gpr[rd] = ((self.gpr[rt] as i32) >> ((instr >> 6) & 31)) as u32;
                        }
                    }
                    0x04 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rt] << (self.gpr[rs] & 31);
                        }
                    }
                    0x06 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rt] >> (self.gpr[rs] & 31);
                        }
                    }
                    0x07 => {
                        if rd != 0 {
                            self.gpr[rd] = ((self.gpr[rt] as i32) >> (self.gpr[rs] & 31)) as u32;
                        }
                    }
                    0x08 => after = self.gpr[rs] as u16 & 0xFFC,
                    0x09 => {
                        after = self.gpr[rs] as u16 & 0xFFC;
                        if rd != 0 {
                            self.gpr[rd] = (pc as u32 + 8) & 0xFFC;
                        }
                    }
                    0x20 | 0x21 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rs].wrapping_add(self.gpr[rt]);
                        }
                    }
                    0x22 | 0x23 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rs].wrapping_sub(self.gpr[rt]);
                        }
                    }
                    0x24 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rs] & self.gpr[rt];
                        }
                    }
                    0x25 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rs] | self.gpr[rt];
                        }
                    }
                    0x26 => {
                        if rd != 0 {
                            self.gpr[rd] = self.gpr[rs] ^ self.gpr[rt];
                        }
                    }
                    0x27 => {
                        if rd != 0 {
                            self.gpr[rd] = !(self.gpr[rs] | self.gpr[rt]);
                        }
                    }
                    0x2A => {
                        if rd != 0 {
                            self.gpr[rd] = ((self.gpr[rs] as i32) < (self.gpr[rt] as i32)) as u32;
                        }
                    }
                    0x2B => {
                        if rd != 0 {
                            self.gpr[rd] = (self.gpr[rs] < self.gpr[rt]) as u32;
                        }
                    }
                    _ if CHECKED => return Err(RspFault::Unimplemented { pc, instr }),
                    _ => {}
                }
            }
            1 => {
                let a = self.gpr[rs] as i32;
                let taken = match rt {
                    0x00 | 0x10 => a < 0,
                    0x01 | 0x11 => a >= 0,
                    _ if CHECKED => return Err(RspFault::Unimplemented { pc, instr }),
                    _ => false,
                };
                if rt & 0x10 != 0 {
                    self.gpr[31] = (pc as u32 + 8) & 0xFFC;
                }
                if taken {
                    let simm = instr as i16 as i32 as u32;
                    after = (delay as u32).wrapping_add(simm << 2) as u16 & 0xFFC;
                }
            }
            2 => after = (instr << 2) as u16 & 0xFFC,
            3 => {
                after = (instr << 2) as u16 & 0xFFC;
                self.gpr[31] = (pc as u32 + 8) & 0xFFC;
            }
            4 => {
                if self.gpr[rs] == self.gpr[rt] {
                    let simm = instr as i16 as i32 as u32;
                    after = (delay as u32).wrapping_add(simm << 2) as u16 & 0xFFC;
                }
            }
            5 => {
                if self.gpr[rs] != self.gpr[rt] {
                    let simm = instr as i16 as i32 as u32;
                    after = (delay as u32).wrapping_add(simm << 2) as u16 & 0xFFC;
                }
            }
            6 => {
                if (self.gpr[rs] as i32) <= 0 {
                    let simm = instr as i16 as i32 as u32;
                    after = (delay as u32).wrapping_add(simm << 2) as u16 & 0xFFC;
                }
            }
            7 => {
                if (self.gpr[rs] as i32) > 0 {
                    let simm = instr as i16 as i32 as u32;
                    after = (delay as u32).wrapping_add(simm << 2) as u16 & 0xFFC;
                }
            }
            8 | 9 => {
                if rt != 0 {
                    self.gpr[rt] = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                }
            }
            0x0A => {
                if rt != 0 {
                    self.gpr[rt] = ((self.gpr[rs] as i32) < (instr as i16 as i32)) as u32;
                }
            }
            0x0B => {
                if rt != 0 {
                    self.gpr[rt] = (self.gpr[rs] < (instr as i16 as i32 as u32)) as u32;
                }
            }
            0x0C => {
                if rt != 0 {
                    self.gpr[rt] = self.gpr[rs] & (instr & 0xFFFF);
                }
            }
            0x0D => {
                if rt != 0 {
                    self.gpr[rt] = self.gpr[rs] | (instr & 0xFFFF);
                }
            }
            0x0E => {
                if rt != 0 {
                    self.gpr[rt] = self.gpr[rs] ^ (instr & 0xFFFF);
                }
            }
            0x0F => {
                if rt != 0 {
                    self.gpr[rt] = (instr & 0xFFFF) << 16;
                }
            }
            0x10 => {
                let rd = (instr >> 11) & 31;
                if rs == 0 {
                    let v = match rd {
                        0..=6 => self.reg(rd),
                        7 => {
                            let old = u32::from(self.semaphore);
                            self.semaphore = true;
                            old
                        }
                        8..=11 => self.dpc_regs.0[(rd - 8) as usize],
                        _ => 0,
                    };
                    if rt != 0 {
                        self.gpr[rt] = v;
                    }
                } else {
                    match rd {
                        0 => self.latch_mem_addr = self.gpr[rt] & MEM_ADDR_BITS,
                        1 => self.latch_dram_addr = self.gpr[rt] & DRAM_ADDR_BITS,
                        7 => self.semaphore = false,
                        _ => {}
                    }
                }
            }
            0x12 if CHECKED && instr & (1 << 25) != 0 => self
                .vector_op(instr)
                .map_err(|()| RspFault::Unimplemented { pc, instr })?,
            0x12 => {
                let r = self.cop2_move(instr, self.gpr[rt]);
                if CHECKED {
                    if let Some((reg, v)) = r.map_err(|()| RspFault::Unimplemented { pc, instr })? {
                        if reg != 0 {
                            self.gpr[reg] = v;
                        }
                    }
                } else if let Ok(Some((reg, v))) = r {
                    if reg != 0 {
                        self.gpr[reg] = v;
                    }
                }
            }
            0x20 => {
                let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                if rt != 0 {
                    self.gpr[rt] = self.dm(addr) as i8 as i32 as u32;
                }
            }
            0x21 => {
                let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                if rt != 0 {
                    self.gpr[rt] = self.dm_read(addr, 2) as u16 as i16 as i32 as u32;
                }
            }
            0x23 => {
                let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                if rt != 0 {
                    self.gpr[rt] = self.dm_read(addr, 4);
                }
            }
            0x24 => {
                let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                if rt != 0 {
                    self.gpr[rt] = self.dm(addr) as u32;
                }
            }
            0x25 => {
                let addr = self.gpr[rs].wrapping_add(instr as i16 as i32 as u32);
                if rt != 0 {
                    self.gpr[rt] = self.dm_read(addr, 2);
                }
            }
            0x28 => self.dm_write(self.gpr[rs].wrapping_add(instr as i16 as i32 as u32), 1, self.gpr[rt]),
            0x29 => self.dm_write(self.gpr[rs].wrapping_add(instr as i16 as i32 as u32), 2, self.gpr[rt]),
            0x2B => self.dm_write(self.gpr[rs].wrapping_add(instr as i16 as i32 as u32), 4, self.gpr[rt]),
            0x32 => {
                let r = self.lwc2_fast(instr, self.gpr[rs]);
                if CHECKED {
                    r.map_err(|()| RspFault::Unimplemented { pc, instr })?;
                }
            }
            0x3A => {
                let r = self.swc2_fast(instr, self.gpr[rs]);
                if CHECKED {
                    r.map_err(|()| RspFault::Unimplemented { pc, instr })?;
                }
            }
            _ if CHECKED => return Err(RspFault::Unimplemented { pc, instr }),
            _ => {}
        }
        *pc_ref = delay;
        *next_pc_ref = after;
        Ok(())
    }

    /// Execute one already-fetched quiet instruction checked by `instr_quiet_no_dpc`.
    /// Kept out-of-line so `ram_burst::<true, _>` does not inline the entire RSP
    /// decoder into the VR4300 CPU loop.
    #[inline(never)]
    pub fn exec_quiet_no_dpc(&mut self, instr: u32) -> Result<(), RspFault> {
        let mut pc = self.pc;
        let mut next_pc = self.next_pc;
        let r = self.exec_quiet_inner::<true>(instr, &mut pc, &mut next_pc);
        self.pc = pc;
        self.next_pc = next_pc;
        r
    }

    /// Whether the next tick is quiet (see the section comment).
    #[inline(always)]
    pub fn next_tick_quiet(&self, dmem_observed: bool) -> bool {
        if self.dma_remaining == 1 {
            return false;
        }
        if self.halted() {
            return true;
        }
        self.status & SINGLE_STEP == 0 && Self::instr_quiet(self.fetch(), dmem_observed)
    }

    /// Run one tick the caller has checked with [`Rsp::next_tick_quiet`].
    /// Exactly [`Rsp::tick_with_dpc`] for such a tick, including a fault:
    /// the countdown has then advanced and the instruction changed nothing.
    /// Returns whether an instruction ran.
    #[inline(always)]
    pub fn quiet_tick(
        &mut self,
        ram: &mut [u8],
        mi_interrupt: &mut u32,
        dpc: &mut impl DpcBus,
    ) -> Result<bool, RspFault> {
        debug_assert!(self.next_tick_quiet(false));
        if self.dma_remaining > 1 {
            self.dma_remaining -= 1;
        }
        if self.halted() {
            return Ok(false);
        }
        let dirty = self.exec(self.fetch(), ram, mi_interrupt, dpc)?;
        debug_assert!(dirty.is_none());
        Ok(true)
    }

    /// True if the active DMA (about to land when `dma_remaining == 1`) writes into IMEM.
    #[inline(always)]
    pub(crate) fn dma_writes_imem(&self) -> bool {
        self.dma_dir == DmaDir::ToRsp && (self.mem_addr & 0x1000) != 0
    }

    /// Fast cached quiet-batch runner for `fold_trivial_spin`: runs up to `limit` quiet
    /// ticks (caller clamps `limit` before `dma_remaining == 1`, guarantees `!halted`,
    /// `!single_step`, `!dma_full`, and fresh `dpc_regs`), returning executed ticks.
    #[inline(never)]
    pub(crate) fn run_quiet_cached(&mut self, limit: u64, c: &ImemCache) -> u64 {
        let mut ticks = 0u64;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let jit_fn_idx = c.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
            if jit_fn_idx != 0 && limit > 0 {
                let run_cap = limit.min(u64::from(u32::MAX)) as u32;
                let pc_i = (self.pc as usize >> 2) & 1023;
                let next_i = (self.next_pc as usize >> 2) & 1023;
                let mut ran;
                if next_i == ((pc_i + 1) & 1023)
                    && u32::from(c.jit_blen[pc_i]).wrapping_sub(1) < run_cap
                {
                    let new_rem = self.run_jit_inner(jit_fn_idx, run_cap, c);
                    ran = run_cap - new_rem;
                    if ran < run_cap && run_cap - ran <= 3 {
                        ran += self.step_fast_to_jit(c, run_cap - ran, true, false);
                    }
                } else {
                    ran = self.step_fast_to_jit(c, run_cap, true, false);
                    if ran < run_cap {
                        let rem = run_cap - ran;
                        let p2 = (self.pc as usize >> 2) & 1023;
                        let n2 = (self.next_pc as usize >> 2) & 1023;
                        if n2 == ((p2 + 1) & 1023)
                            && u32::from(c.jit_blen[p2]).wrapping_sub(1) < rem
                        {
                            let new_rem = self.run_jit_inner(jit_fn_idx, rem, c);
                            ran += rem - new_rem;
                            if ran < run_cap && run_cap - ran <= 3 {
                                ran += self.step_fast_to_jit(c, run_cap - ran, true, false);
                            }
                        }
                    }
                }
                ticks = u64::from(ran);
            }
        }
        if ticks < limit && c.safe_steps_from(self.pc, self.next_pc) > 0 {
            ticks += self.run_quiet_core(limit - ticks, c, true, false);
        }
        if ticks > 0 && self.dma_remaining > 1 {
            self.dma_remaining -= ticks as u32;
        }
        ticks
    }

    /// Run up to `max` consecutive quiet ticks, stopping before the first
    /// one that is not. Each tick is exactly [`Rsp::tick_with_dpc`]; a tick
    /// whose instruction faults ends the batch the way `tick_with_dpc`
    /// would leave it (see [`QuietBatch::fault`]).
    pub fn run_quiet(
        &mut self,
        max: u64,
        dmem_observed: bool,
        ram: &mut [u8],
        mi_interrupt: &mut u32,
        dpc: &mut impl DpcBus,
    ) -> QuietBatch {
        // Ticks before the countdown reaches 1 (the landing tick is not quiet).
        let limit = match self.dma_remaining {
            0 => max,
            n => max.min(u64::from(n - 1)),
        };
        if self.halted() {
            if self.dma_remaining > 1 {
                self.dma_remaining -= limit as u32;
            }
            return QuietBatch {
                ticks: limit,
                instrs: 0,
                fault: None,
            };
        }
        let mut out = QuietBatch::default();
        if self.status & SINGLE_STEP == 0 {
            let has_dpc = if let (Some(r0), Some(r1), Some(r2), Some(r3)) = (
                dpc.read_dpc(0),
                dpc.read_dpc(1),
                dpc.read_dpc(2),
                dpc.read_dpc(3),
            ) {
                self.dpc_regs.0 = [r0, r1, r2, r3];
                true
            } else {
                false
            };
            let use_cache = !dmem_observed && has_dpc && !self.dma_full() && out.ticks < limit;
            let cache = if use_cache {
                Some(self.take_imem_cache())
            } else {
                None
            };
            // A quiet instruction never halts or touches the countdown, and
            // nothing it can read depends on the countdown beyond "nonzero",
            // which holds until `limit`: settle the countdown afterwards.
            if let Some(c) = cache.as_deref() {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    let jit_fn_idx = c.jit_fn.load(std::sync::atomic::Ordering::Relaxed);
                    if jit_fn_idx != 0 && limit >= 2 {
                        let pc_i = (self.pc as usize >> 2) & 1023;
                        let next_i = (self.next_pc as usize >> 2) & 1023;
                        let run_cap = limit.min(u64::from(u32::MAX)) as u32;
                        if next_i == ((pc_i + 1) & 1023)
                            && u32::from(c.jit_blen[pc_i]).wrapping_sub(1) < run_cap
                        {
                            let new_rem = self.run_jit_inner(jit_fn_idx, run_cap, c);
                            out.ticks = u64::from(run_cap - new_rem);
                        }
                    }
                }
                if out.ticks < limit && c.safe_steps_from(self.pc, self.next_pc) > 0 {
                    out.ticks += self.run_quiet_core(limit - out.ticks, c, true, false);
                }
            }
            while out.ticks < limit {
                let instr = match cache.as_deref() {
                    Some(c) if (self.pc as usize >> 2) < c.jit_end => c.words[self.pc as usize >> 2],
                    _ => self.fetch(),
                };
                if !Self::instr_quiet(instr, dmem_observed) {
                    break;
                }
                let res = if has_dpc && !self.dma_full() && Self::instr_quiet_no_dpc(instr) {
                    let mut pc = self.pc;
                    let mut next_pc = self.next_pc;
                    let r = self.exec_quiet_inner::<true>(instr, &mut pc, &mut next_pc);
                    self.pc = pc;
                    self.next_pc = next_pc;
                    r
                } else {
                    self.exec(instr, ram, mi_interrupt, dpc).map(|_| ())
                };
                if let Err(f) = res {
                    out.fault = Some(f);
                    break;
                }
                out.ticks += 1;
                if let Some(c) = cache.as_deref() {
                    if out.ticks < limit && c.safe_steps_from(self.pc, self.next_pc) > 0 {
                        out.ticks += self.run_quiet_core(limit - out.ticks, c, true, false);
                    }
                }
            }
            if let Some(c) = cache {
                self.put_imem_cache(c);
            }
        }
        out.instrs = out.ticks;
        if self.dma_remaining > 1 {
            self.dma_remaining -= (out.ticks + u64::from(out.fault.is_some())) as u32;
        }
        out
    }

    // ---- Scalar unit ----

    #[inline(always)]
    fn fetch(&self) -> u32 {
        let at = self.pc as usize & 0xFFC;
        u32::from_be_bytes([self.imem[at], self.imem[at + 1], self.imem[at + 2], self.imem[at + 3]])
    }

    #[inline(always)]
    fn dm(&self, addr: u32) -> u8 {
        self.dmem[(addr & 0xFFF) as usize]
    }
    /// Big-endian `n`-byte (1, 2 or 4) read at any alignment, wrapping in DMEM.
    #[cold]
    #[inline(never)]
    fn dm_read_wrap(&self, addr: u32, n: u32) -> u32 {
        (0..n).fold(0, |v, i| (v << 8) | self.dm(addr.wrapping_add(i)) as u32)
    }

    #[inline(always)]
    fn dm_read(&self, addr: u32, n: u32) -> u32 {
        let a = (addr & 0xFFF) as usize;
        if a + n as usize <= 4096 {
            let m = &self.dmem;
            return match n {
                1 => u32::from(m[a]),
                2 => u32::from(u16::from_be_bytes([m[a], m[a + 1]])),
                _ => u32::from_be_bytes([m[a], m[a + 1], m[a + 2], m[a + 3]]),
            };
        }
        self.dm_read_wrap(addr, n)
    }

    #[cold]
    #[inline(never)]
    fn dm_write_wrap(&mut self, addr: u32, n: u32, v: u32) {
        for i in 0..n {
            self.dmem[(addr.wrapping_add(i) & 0xFFF) as usize] = (v >> (8 * (n - 1 - i))) as u8;
        }
    }

    #[inline(always)]
    fn dm_write(&mut self, addr: u32, n: u32, v: u32) {
        let a = (addr & 0xFFF) as usize;
        if a + n as usize <= 4096 {
            let m = &mut self.dmem;
            match n {
                1 => m[a] = v as u8,
                2 => {
                    m[a] = (v >> 8) as u8;
                    m[a + 1] = v as u8;
                }
                _ => {
                    m[a] = (v >> 24) as u8;
                    m[a + 1] = (v >> 16) as u8;
                    m[a + 2] = (v >> 8) as u8;
                    m[a + 3] = v as u8;
                }
            }
            return;
        }
        self.dm_write_wrap(addr, n, v);
    }

    /// Supported: SPECIAL SLL SRL SRA SLLV SRLV SRAV JR JALR BREAK ADD ADDU SUB
    /// SUBU AND OR XOR NOR SLT SLTU; REGIMM BLTZ BGEZ BLTZAL BGEZAL; J JAL BEQ
    /// BNE BLEZ BGTZ ADDI ADDIU SLTI SLTIU ANDI ORI XORI LUI LB LH LW LBU LHU SB
    /// SH SW; MFC0/MTC0 c0..c7; MFC2 MTC2 CFC2 CTC2; LWC2 L{B,S,L,D,Q,R}V;
    /// SWC2 S{B,S,L,D,Q,R}V; the vector ops in `vector_op`.
    /// ADD/SUB/ADDI never trap on the RSP. Scalar loads and stores address
    /// DMEM byte by byte, so unaligned and wrapping accesses work.
    fn step(
        &mut self,
        ram: &mut [u8],
        mi: &mut u32,
        dpc: &mut impl DpcBus,
    ) -> Result<Option<(usize, usize)>, RspFault> {
        self.exec(self.fetch(), ram, mi, dpc)
    }

    /// Execute `instr`, the word at `pc` (see [`Rsp::step`]).
    #[inline(always)]
    fn exec(
        &mut self,
        instr: u32,
        ram: &mut [u8],
        mi: &mut u32,
        dpc: &mut impl DpcBus,
    ) -> Result<Option<(usize, usize)>, RspFault> {
        let pc = self.pc;
        let fault = RspFault::Unimplemented { pc, instr };
        let delay = self.next_pc;
        let mut after = (delay + 4) & 0xFFC;
        let rs = ((instr >> 21) & 31) as usize;
        let rt = ((instr >> 16) & 31) as usize;
        let rd = ((instr >> 11) & 31) as usize;
        let sa = (instr >> 6) & 31;
        let imm = instr & 0xFFFF;
        let simm = imm as u16 as i16 as i32 as u32;
        let (a, b) = (self.gpr[rs], self.gpr[rt]);
        let target = (delay as u32).wrapping_add(simm << 2) as u16 & 0xFFC;
        let link = (pc as u32 + 8) & 0xFFC;
        let addr = a.wrapping_add(simm);
        let mut write: Option<(usize, u32)> = None;
        let mut dpc_dirty: Option<(usize, usize)> = None;
        match instr >> 26 {
            0 => {
                let v = match instr & 63 {
                    0x00 => b << sa,
                    0x02 => b >> sa,
                    0x03 => ((b as i32) >> sa) as u32,
                    0x04 => b << (a & 31),
                    0x06 => b >> (a & 31),
                    0x07 => ((b as i32) >> (a & 31)) as u32,
                    0x08 => {
                        after = a as u16 & 0xFFC;
                        0
                    }
                    0x09 => {
                        after = a as u16 & 0xFFC;
                        link
                    }
                    0x0D => {
                        self.status |= HALT | BROKE;
                        if self.status & INT_ON_BREAK != 0 {
                            *mi |= MI_SP;
                        }
                        0
                    }
                    0x20 | 0x21 => a.wrapping_add(b),
                    0x22 | 0x23 => a.wrapping_sub(b),
                    0x24 => a & b,
                    0x25 => a | b,
                    0x26 => a ^ b,
                    0x27 => !(a | b),
                    0x2A => ((a as i32) < (b as i32)) as u32,
                    0x2B => (a < b) as u32,
                    _ => return Err(fault),
                };
                if !matches!(instr & 63, 0x08 | 0x0D) {
                    write = Some((rd, v));
                }
            }
            1 => {
                let taken = match rt {
                    0x00 | 0x10 => (a as i32) < 0,
                    0x01 | 0x11 => (a as i32) >= 0,
                    _ => return Err(fault),
                };
                if rt & 0x10 != 0 {
                    write = Some((31, link));
                }
                if taken {
                    after = target;
                }
            }
            2 => after = (instr << 2) as u16 & 0xFFC,
            3 => {
                after = (instr << 2) as u16 & 0xFFC;
                write = Some((31, link));
            }
            4 if a == b => after = target,
            5 if a != b => after = target,
            6 if (a as i32) <= 0 => after = target,
            7 if (a as i32) > 0 => after = target,
            4..=7 => {}
            8 | 9 => write = Some((rt, a.wrapping_add(simm))),
            0x0A => write = Some((rt, ((a as i32) < (simm as i32)) as u32)),
            0x0B => write = Some((rt, (a < simm) as u32)),
            0x0C => write = Some((rt, a & imm)),
            0x0D => write = Some((rt, a | imm)),
            0x0E => write = Some((rt, a ^ imm)),
            0x0F => write = Some((rt, imm << 16)),
            0x10 => match rs {
                0 if rd < 8 => {
                    let v = self.reg(rd as u32);
                    if rd == 7 {
                        self.semaphore = true;
                    }
                    write = Some((rt, v));
                }
                0 if rd < 16 => {
                    let v = dpc.read_dpc((rd - 8) as u32).ok_or(fault)?;
                    write = Some((rt, v));
                }
                4 if rd < 8 => {
                    self.write_cop0(rd as u32, b, ram.len(), mi).map_err(|()| {
                        RspFault::BadRegisterWrite { pc, reg: rd as u8, value: b }
                    })?;
                }
                4 if rd < 16 => {
                    let res = dpc
                        .write_dpc((rd - 8) as u32, b, ram, &self.dmem, mi)
                        .ok_or(fault)?;
                    dpc_dirty = res.map_err(|()| RspFault::BadRegisterWrite {
                        pc,
                        reg: rd as u8,
                        value: b,
                    })?;
                }
                _ => return Err(fault),
            },
            0x12 if instr & (1 << 25) != 0 => self.vector_op(instr).map_err(|()| fault)?,
            0x12 => write = self.cop2_move(instr, b).map_err(|()| fault)?,
            0x20 => write = Some((rt, self.dm(addr) as i8 as i32 as u32)),
            0x21 => write = Some((rt, self.dm_read(addr, 2) as u16 as i16 as i32 as u32)),
            0x23 => write = Some((rt, self.dm_read(addr, 4))),
            0x24 => write = Some((rt, self.dm(addr) as u32)),
            0x25 => write = Some((rt, self.dm_read(addr, 2))),
            0x28 => self.dm_write(addr, 1, b),
            0x29 => self.dm_write(addr, 2, b),
            0x2B => self.dm_write(addr, 4, b),
            0x32 => self.lwc2_fast(instr, a).map_err(|()| fault)?,
            0x3A => self.swc2_fast(instr, a).map_err(|()| fault)?,
            _ => return Err(fault),
        }
        if let Some((r, v)) = write {
            if r != 0 {
                self.gpr[r] = v;
            }
        }
        self.pc = delay;
        self.next_pc = after;
        if self.status & SINGLE_STEP != 0 {
            self.status |= HALT;
        }
        Ok(dpc_dirty)
    }

    // ---- Vector unit ----

    /// Vector register `v` as its 16 big-endian bytes (byte `i` is `vbyte(v, i)`).
    #[inline(always)]
    fn vbytes(&self, v: usize) -> [u8; 16] {
        let mut b = [0u8; 16];
        for n in 0..8 {
            let lane = self.vpr[v][n];
            b[2 * n] = (lane >> 8) as u8;
            b[2 * n + 1] = lane as u8;
        }
        b
    }
    #[inline(always)]
    fn set_vbytes(&mut self, v: usize, b: [u8; 16]) {
        for n in 0..8 {
            self.vpr[v][n] = u16::from(b[2 * n]) << 8 | u16::from(b[2 * n + 1]);
        }
    }

    fn vbyte(&self, v: usize, i: usize) -> u8 {
        let w = self.vpr[v][(i & 15) >> 1];
        if i & 1 == 0 {
            (w >> 8) as u8
        } else {
            w as u8
        }
    }
    fn set_vbyte(&mut self, v: usize, i: usize, b: u8) {
        let w = &mut self.vpr[v][(i & 15) >> 1];
        *w = if i & 1 == 0 {
            (*w & 0x00FF) | (b as u16) << 8
        } else {
            (*w & 0xFF00) | b as u16
        };
    }

    /// MFC2 / CFC2 / MTC2 / CTC2. Returns the GPR write, if any.
    fn cop2_move(&mut self, instr: u32, rt_val: u32) -> Result<Option<(usize, u32)>, ()> {
        let rt = ((instr >> 16) & 31) as usize;
        let rd = ((instr >> 11) & 31) as usize;
        let e = ((instr >> 7) & 15) as usize;
        match (instr >> 21) & 31 {
            0 => {
                let v = (self.vbyte(rd, e) as u16) << 8 | self.vbyte(rd, (e + 1) & 15) as u16;
                Ok(Some((rt, v as i16 as i32 as u32)))
            }
            2 => Ok(Some((
                rt,
                match rd {
                    0 => self.vco as i16 as i32 as u32,
                    1 => self.vcc as i16 as i32 as u32,
                    2 => self.vce as u32,
                    _ => return Err(()),
                },
            ))),
            4 => {
                self.set_vbyte(rd, e, (rt_val >> 8) as u8);
                if e != 15 {
                    self.set_vbyte(rd, e + 1, rt_val as u8);
                }
                Ok(None)
            }
            6 => {
                match rd {
                    0 => self.vco = rt_val as u16,
                    1 => self.vcc = rt_val as u16,
                    2 => self.vce = rt_val as u8,
                    _ => return Err(()),
                }
                Ok(None)
            }
            _ => Err(()),
        }
    }

    fn ls_fields(instr: u32, base: u32) -> (usize, u32, usize, u32) {
        let vt = ((instr >> 16) & 31) as usize;
        let op = (instr >> 11) & 31;
        let e = ((instr >> 7) & 15) as usize;
        let off = ((instr as i32) << 25 >> 25) as u32;
        let size = match op {
            0 => 1,
            1 => 2,
            2 => 4,
            3 | 6 | 7 => 8,
            _ => 16,
        };
        (vt, op, e, base.wrapping_add(off.wrapping_mul(size)))
    }

    /// LBV LSV LLV LDV fill bytes e.. but stop at byte 15. LQV stops at the
    /// next 16-byte DMEM boundary; LRV loads the part before it into the
    /// vector's tail.
    #[inline(always)]
    fn lwc2_fast(&mut self, instr: u32, base: u32) -> Result<(), ()> {
        let (vt, op, e, addr) = Self::ls_fields(instr, base);
        let a = (addr & 0xFFF) as usize;
        if op == 4 && e == 0 && (a & 15) == 0 {
            let d: &[u8; 16] = self.dmem[a..a + 16].try_into().unwrap();
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                simd::load_be16_to(d, &mut self.vpr[vt]);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                self.vpr[vt] = [
                    u16::from_be_bytes([d[0], d[1]]),
                    u16::from_be_bytes([d[2], d[3]]),
                    u16::from_be_bytes([d[4], d[5]]),
                    u16::from_be_bytes([d[6], d[7]]),
                    u16::from_be_bytes([d[8], d[9]]),
                    u16::from_be_bytes([d[10], d[11]]),
                    u16::from_be_bytes([d[12], d[13]]),
                    u16::from_be_bytes([d[14], d[15]]),
                ];
            }
            return Ok(());
        }
        if matches!(op, 1..=3) && (e & 1) == 0 {
            let len = 1usize << op;
            if e + len <= 16 && a + len <= 4096 {
                let lane = e >> 1;
                let v = &mut self.vpr[vt];
                match op {
                    1 => {
                        let d: &[u8; 2] = self.dmem[a..a + 2].try_into().unwrap();
                        v[lane] = u16::from_be_bytes(*d);
                    }
                    2 => {
                        let d: &[u8; 4] = self.dmem[a..a + 4].try_into().unwrap();
                        v[lane] = u16::from_be_bytes([d[0], d[1]]);
                        v[lane + 1] = u16::from_be_bytes([d[2], d[3]]);
                    }
                    _ => {
                        let d: &[u8; 8] = self.dmem[a..a + 8].try_into().unwrap();
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            let dst: &mut [u16; 4] = (&mut v[lane..lane + 4]).try_into().unwrap();
                            simd::load_be16_4_to(d, dst);
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        {
                            v[lane] = u16::from_be_bytes([d[0], d[1]]);
                            v[lane + 1] = u16::from_be_bytes([d[2], d[3]]);
                            v[lane + 2] = u16::from_be_bytes([d[4], d[5]]);
                            v[lane + 3] = u16::from_be_bytes([d[6], d[7]]);
                        }
                    }
                }
                return Ok(());
            }
        }
        self.lwc2(instr, base)
    }

    #[inline(never)]
    fn lwc2(&mut self, instr: u32, base: u32) -> Result<(), ()> {
        let (vt, op, e, addr) = Self::ls_fields(instr, base);
        let misalign = (addr & 15) as usize;
        // Fast path for aligned 16-byte LQV (e == 0, addr & 15 == 0): overwrites all 8 lanes.
        if op == 4 && e == 0 && misalign == 0 {
            let a = (addr & 0xFFF) as usize;
            let d: &[u8; 16] = self.dmem[a..a + 16].try_into().unwrap();
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                simd::load_be16_to(d, &mut self.vpr[vt]);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                self.vpr[vt] = [
                    u16::from_be_bytes([d[0], d[1]]),
                    u16::from_be_bytes([d[2], d[3]]),
                    u16::from_be_bytes([d[4], d[5]]),
                    u16::from_be_bytes([d[6], d[7]]),
                    u16::from_be_bytes([d[8], d[9]]),
                    u16::from_be_bytes([d[10], d[11]]),
                    u16::from_be_bytes([d[12], d[13]]),
                    u16::from_be_bytes([d[14], d[15]]),
                ];
            }
            return Ok(());
        }
        // Fast path for even-element LSV/LLV/LDV that stay inside DMEM and the 16-byte vector.
        if matches!(op, 1..=3) && (e & 1) == 0 {
            let len = 1usize << op;
            let a = (addr & 0xFFF) as usize;
            if e + len <= 16 && a + len <= 4096 {
                let lane = e >> 1;
                let v = &mut self.vpr[vt];
                match op {
                    1 => {
                        let d: &[u8; 2] = self.dmem[a..a + 2].try_into().unwrap();
                        v[lane] = u16::from_be_bytes(*d);
                    }
                    2 => {
                        let d: &[u8; 4] = self.dmem[a..a + 4].try_into().unwrap();
                        v[lane] = u16::from_be_bytes([d[0], d[1]]);
                        v[lane + 1] = u16::from_be_bytes([d[2], d[3]]);
                    }
                    _ => {
                        let d: &[u8; 8] = self.dmem[a..a + 8].try_into().unwrap();
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            let dst: &mut [u16; 4] = (&mut v[lane..lane + 4]).try_into().unwrap();
                            simd::load_be16_4_to(d, dst);
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        {
                            v[lane] = u16::from_be_bytes([d[0], d[1]]);
                            v[lane + 1] = u16::from_be_bytes([d[2], d[3]]);
                            v[lane + 2] = u16::from_be_bytes([d[4], d[5]]);
                            v[lane + 3] = u16::from_be_bytes([d[6], d[7]]);
                        }
                    }
                }
                return Ok(());
            }
        }
        let (start, end, from) = match op {
            0..=3 => (e, (e + (1 << op)).min(16), addr),
            4 => (e, (16 + e - misalign).min(16), addr),
            5 => (16 + e - misalign, 16, addr & !15),
            6 | 7 => {
                // LPV (<< 8) / LUV (<< 7): load 8 bytes into high bits of all 8 lanes.
                let shift = if op == 6 { 8 } else { 7 };
                let aligned = addr & !7;
                let index = (addr & 7).wrapping_sub(e as u32);
                for i in 0..8 {
                    let b = self.dm(aligned.wrapping_add((index.wrapping_add(i as u32)) & 15));
                    self.vpr[vt][i] = u16::from(b) << shift;
                }
                return Ok(());
            }
            8 => {
                // LHV: load 8 strided (every other) bytes shifted << 7.
                let aligned = addr & !7;
                let index = (addr & 7).wrapping_sub(e as u32);
                for i in 0..8 {
                    let b = self.dm(aligned.wrapping_add((index.wrapping_add((i * 2) as u32)) & 15));
                    self.vpr[vt][i] = u16::from(b) << 7;
                }
                return Ok(());
            }
            9 => {
                // LFV: load 4th-byte strided bytes into bytes e..min(e+8, 16).
                let aligned = addr & !7;
                let index = (addr & 7).wrapping_sub(e as u32);
                let end = if e > 8 { 16 } else { e + 8 };
                let mut temp = [0u16; 8];
                for i in 0..4 {
                    temp[i] = u16::from(
                        self.dm(aligned.wrapping_add((index.wrapping_add((i * 4) as u32)) & 15)),
                    ) << 7;
                    temp[i + 4] = u16::from(
                        self.dm(
                            aligned.wrapping_add((index.wrapping_add((i * 4 + 8) as u32)) & 15),
                        ),
                    ) << 7;
                }
                for i in e..end {
                    let w = temp[i >> 1];
                    let b = if i & 1 == 0 { (w >> 8) as u8 } else { w as u8 };
                    self.set_vbyte(vt, i, b);
                }
                return Ok(());
            }
            11 => {
                // LTV: transpose-load 8 halfwords into 8 consecutive vectors (vt & !7)..+7
                let base_start = addr & !7;
                let vt0 = vt & !7;
                let mut cur = base_start.wrapping_add(((e as u32 + (addr & 8)) & 15) as u32);
                let mut j = e >> 1;
                let mut i = 0usize;
                while i < 16 {
                    j &= 7;
                    let b0 = self.dm(cur);
                    cur = cur.wrapping_add(1);
                    if cur == base_start.wrapping_add(16) {
                        cur = base_start;
                    }
                    self.set_vbyte(vt0 + j, i, b0);
                    i += 1;
                    let b1 = self.dm(cur);
                    cur = cur.wrapping_add(1);
                    if cur == base_start.wrapping_add(16) {
                        cur = base_start;
                    }
                    self.set_vbyte(vt0 + j, i, b1);
                    i += 1;
                    j += 1;
                }
                return Ok(());
            }
            _ => return Err(()),
        };
        if start < end {
            let mut v = self.vbytes(vt);
            let (a, len) = ((from & 0xFFF) as usize, end - start);
            if a + len <= 4096 {
                v[start..end].copy_from_slice(&self.dmem[a..a + len]);
            } else {
                for (k, b) in v[start..end].iter_mut().enumerate() {
                    *b = self.dm(from.wrapping_add(k as u32));
                }
            }
            self.set_vbytes(vt, v);
        }
        Ok(())
    }

    #[inline(always)]
    fn swc2_fast(&mut self, instr: u32, base: u32) -> Result<(), ()> {
        let (vt, op, e, addr) = Self::ls_fields(instr, base);
        let a = (addr & 0xFFF) as usize;
        if op == 4 && e == 0 && (a & 15) == 0 {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let out: &mut [u8; 16] = (&mut self.dmem[a..a + 16]).try_into().unwrap();
                simd::store_be16(&self.vpr[vt], out);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let v = self.vbytes(vt);
                self.dmem[a..a + 16].copy_from_slice(&v);
            }
            return Ok(());
        }
        if matches!(op, 1..=3) && (e & 1) == 0 {
            let len = 1usize << op;
            if e + len <= 16 && a + len <= 4096 {
                let lane = e >> 1;
                let v = &self.vpr[vt];
                match op {
                    1 => {
                        let out: &mut [u8; 2] = (&mut self.dmem[a..a + 2]).try_into().unwrap();
                        *out = v[lane].to_be_bytes();
                    }
                    2 => {
                        let b0 = v[lane].to_be_bytes();
                        let b1 = v[lane + 1].to_be_bytes();
                        let out: &mut [u8; 4] = (&mut self.dmem[a..a + 4]).try_into().unwrap();
                        *out = [b0[0], b0[1], b1[0], b1[1]];
                    }
                    _ => {
                        let out: &mut [u8; 8] = (&mut self.dmem[a..a + 8]).try_into().unwrap();
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            let src: &[u16; 4] = (&v[lane..lane + 4]).try_into().unwrap();
                            simd::store_be16_4(src, out);
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        {
                            let b0 = v[lane].to_be_bytes();
                            let b1 = v[lane + 1].to_be_bytes();
                            let b2 = v[lane + 2].to_be_bytes();
                            let b3 = v[lane + 3].to_be_bytes();
                            *out = [b0[0], b0[1], b1[0], b1[1], b2[0], b2[1], b3[0], b3[1]];
                        }
                    }
                }
                return Ok(());
            }
        }
        self.swc2(instr, base)
    }

    /// SBV SSV SLV SDV store bytes e.. wrapping the element index. SQV stores
    /// up to the next 16-byte DMEM boundary; SRV stores the part before it.
    #[inline(never)]
    fn swc2(&mut self, instr: u32, base: u32) -> Result<(), ()> {
        let (vt, op, e, addr) = Self::ls_fields(instr, base);
        let misalign = addr as usize & 15;
        // Fast path for aligned 16-byte SQV (e == 0, addr & 15 == 0).
        if op == 4 && e == 0 && misalign == 0 {
            let a = (addr & 0xFFF) as usize;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let out: &mut [u8; 16] = (&mut self.dmem[a..a + 16]).try_into().unwrap();
                simd::store_be16(&self.vpr[vt], out);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let v = self.vbytes(vt);
                self.dmem[a..a + 16].copy_from_slice(&v);
            }
            return Ok(());
        }
        // Fast path for even-element SSV/SLV/SDV that stay inside DMEM and the 16-byte vector.
        if matches!(op, 1..=3) && (e & 1) == 0 {
            let len = 1usize << op;
            let a = (addr & 0xFFF) as usize;
            if e + len <= 16 && a + len <= 4096 {
                let lane = e >> 1;
                let v = &self.vpr[vt];
                match op {
                    1 => {
                        let out: &mut [u8; 2] = (&mut self.dmem[a..a + 2]).try_into().unwrap();
                        *out = v[lane].to_be_bytes();
                    }
                    2 => {
                        let b0 = v[lane].to_be_bytes();
                        let b1 = v[lane + 1].to_be_bytes();
                        let out: &mut [u8; 4] = (&mut self.dmem[a..a + 4]).try_into().unwrap();
                        *out = [b0[0], b0[1], b1[0], b1[1]];
                    }
                    _ => {
                        let out: &mut [u8; 8] = (&mut self.dmem[a..a + 8]).try_into().unwrap();
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            let src: &[u16; 4] = (&v[lane..lane + 4]).try_into().unwrap();
                            simd::store_be16_4(src, out);
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        {
                            let b0 = v[lane].to_be_bytes();
                            let b1 = v[lane + 1].to_be_bytes();
                            let b2 = v[lane + 2].to_be_bytes();
                            let b3 = v[lane + 3].to_be_bytes();
                            *out = [b0[0], b0[1], b1[0], b1[1], b2[0], b2[1], b3[0], b3[1]];
                        }
                    }
                }
                return Ok(());
            }
        }
        let (count, first, to) = match op {
            0..=3 => (1usize << op, e, addr),
            4 => (16 - misalign, e, addr),
            5 => (misalign, e + 16 - misalign, addr & !15),
            6 | 7 => {
                // SPV / SUV: store 8 packed bytes from vector lanes.
                for k in 0..8 {
                    let i = e + k;
                    let shift = if ((i & 15) < 8) == (op == 6) { 8 } else { 7 };
                    let b = ((self.vpr[vt][i & 7] as i16) >> shift) as u8;
                    self.dmem[(addr.wrapping_add(k as u32) & 0xFFF) as usize] = b;
                }
                return Ok(());
            }
            8 => {
                // SHV: store 8 packed half-shifted bytes at stride 2.
                let aligned = addr & !7;
                let index = addr & 7;
                for i in 0..8 {
                    let b = e + (i << 1);
                    let byte = (self.vbyte(vt, b & 15) << 1) | (self.vbyte(vt, (b + 1) & 15) >> 7);
                    self.dmem[(aligned.wrapping_add((index + (i as u32) * 2) & 15) & 0xFFF) as usize] =
                        byte;
                }
                return Ok(());
            }
            9 => {
                // SFV: store 4 strided bytes according to element selector e.
                let aligned = addr & !7;
                let base_off = addr & 7;
                let lanes: Option<[usize; 4]> = match e {
                    0 | 15 => Some([0, 1, 2, 3]),
                    1 => Some([6, 7, 4, 5]),
                    4 => Some([1, 2, 3, 0]),
                    5 => Some([7, 4, 5, 6]),
                    8 => Some([4, 5, 6, 7]),
                    11 => Some([3, 0, 1, 2]),
                    12 => Some([5, 6, 7, 4]),
                    _ => None,
                };
                for (k, step) in [0u32, 4, 8, 12].into_iter().enumerate() {
                    let byte = match lanes {
                        Some(l) => ((self.vpr[vt][l[k]] as i16) >> 7) as u8,
                        None => 0,
                    };
                    self.dmem[(aligned.wrapping_add((base_off + step) & 15) & 0xFFF) as usize] =
                        byte;
                }
                return Ok(());
            }
            10 => {
                // SWV: store 16 wrapped bytes starting at element e into the 16-byte aligned band.
                let aligned = addr & !7;
                let mut b_off = addr & 7;
                for i in e..e + 16 {
                    let b = self.vbyte(vt, i & 15);
                    self.dmem[(aligned.wrapping_add(b_off & 15) & 0xFFF) as usize] = b;
                    b_off = b_off.wrapping_add(1);
                }
                return Ok(());
            }
            11 => {
                // STV: transpose-store 8 halfwords from 8 consecutive vectors (vt & !7)..+7
                let e = e & !1;
                let vt0 = vt & !7;
                let addr = addr & 0xFFF;
                let mut elem = 16usize.wrapping_sub(e);
                let mut b_off = (addr & 7).wrapping_sub(e as u32);
                let aligned = addr & !7;
                for v in vt0..vt0 + 8 {
                    let b0 = self.vbyte(v, elem & 15);
                    elem = elem.wrapping_add(1);
                    self.dmem[(aligned.wrapping_add(b_off & 15) & 0xFFF) as usize] = b0;
                    b_off = b_off.wrapping_add(1);
                    let b1 = self.vbyte(v, elem & 15);
                    elem = elem.wrapping_add(1);
                    self.dmem[(aligned.wrapping_add(b_off & 15) & 0xFFF) as usize] = b1;
                    b_off = b_off.wrapping_add(1);
                }
                return Ok(());
            }
            _ => return Err(()),
        };
        let v = self.vbytes(vt);
        let a = (to & 0xFFF) as usize;
        if a + count <= 4096 && first + count <= 16 {
            self.dmem[a..a + count].copy_from_slice(&v[first..first + count]);
        } else {
            for k in 0..count {
                self.dmem[(to.wrapping_add(k as u32) & 0xFFF) as usize] = v[(first + k) & 15];
            }
        }
        Ok(())
    }

    /// The source vector `vt` as element field `e` broadcasts it.
    #[inline(always)]
    #[cfg(any(test, not(all(target_arch = "wasm32", target_feature = "simd128"))))]
    fn vte(&self, vt: usize, e: usize) -> [u16; 8] {
        let (v, lanes) = (&self.vpr[vt], &VTE_LANES[e & 15]);
        let mut t = [0u16; 8];
        for i in 0..8 {
            t[i] = v[lanes[i] as usize];
        }
        t
    }

    /// VMULF VMULU VMUDL VMUDM VMUDN VMUDH and their accumulating forms,
    /// one instantiation per function so the lane loop has no dispatch.
    /// The result clamps the 48-bit accumulator `a`: bits 31..16 saturate
    /// to 16 bits signed; VMUDL/VMUDN keep bits 15..0 while bits 47..16 fit
    /// 16 bits signed (else 0 or 0xFFFF); VMULU/VMACU give 0 below zero and
    /// 0xFFFF at or above 2^31.
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    #[inline(always)]
    fn multiply<const F: u32>(&mut self, s: &[u16; 8], t: &[u16; 8]) -> [u16; 8] {
        let (mut hi_md, mut lo) = (self.acc_hi_md, self.acc_lo);
        let mut out = [0u16; 8];
        for n in 0..8 {
            let (si, ti) = (s[n] as i16 as i64, t[n] as i16 as i64);
            let (su, tu) = (s[n] as i64, t[n] as i64);
            let base = if F & 8 != 0 {
                ((hi_md[n >> 2][n & 3] as i64) << 16) | (lo[n] as i64)
            } else {
                0
            };
            let product = match F & 7 {
                0 | 1 => si * ti * 2 + if F & 8 == 0 { 0x8000 } else { 0 },
                4 => (su * tu) >> 16,
                5 => si * tu,
                6 => su * ti,
                _ => (si * ti) << 16,
            };
            let a = ((base + product) << 16) >> 16;
            hi_md[n >> 2][n & 3] = (a >> 16) as i32;
            lo[n] = a as u16;
            const MIN: i64 = -(1 << 31);
            const MAX: i64 = (1 << 31) - 1;
            out[n] = match F & 7 {
                1 if a < 0 => 0,
                1 if a > MAX => 0xFFFF,
                4 | 6 if a < MIN => 0,
                4 | 6 if a > MAX => 0xFFFF,
                4 | 6 => a as u16,
                _ => (a >> 16).clamp(-0x8000, 0x7FFF) as u16,
            };
        }
        self.acc_hi_md = hi_md;
        self.acc_lo = lo;
        out
    }

    #[cold]
    #[inline(never)]
    fn vector_op_misc(&mut self, funct: u32, e: usize, vt: usize, vs: usize, vd: usize) -> Result<(), ()> {
        match funct {
            0x1D => {
                self.vpr[vd] = match e {
                    8 => self.acc_hi(),
                    9 => self.acc_md(),
                    10 => self.acc_lo,
                    _ => [0; 8],
                };
                Ok(())
            }
            0x30 | 0x31 | 0x32 | 0x34 | 0x35 | 0x36 => {
                let de = vs & 7;
                let se = e & 7;
                let lane = self.vpr[vt][se];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    self.acc_lo = simd::store(simd::vte(&self.vpr[vt], e));
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    self.acc_lo = self.vte(vt, e);
                }
                match funct {
                    0x32 | 0x36 => {
                        self.div_in = (lane as u32 as i32) << 16;
                        self.vpr[vd][de] = ((self.div_out as u32) >> 16) as u16;
                        self.div_dp = true;
                    }
                    _ => {
                        let sqrt = funct >= 0x34;
                        let is_low = funct == 0x31 || funct == 0x35;
                        let dp = is_low && self.div_dp;
                        self.div_in = if dp {
                            (self.div_in & !0xFFFF) | (lane as i32)
                        } else {
                            lane as i16 as i32
                        };
                        self.div_out = rsp_div_calc(self.div_in, sqrt, dp);
                        self.vpr[vd][de] = self.div_out as u16;
                        self.div_dp = false;
                    }
                }
                Ok(())
            }
            0x33 => {
                let de = vs & 7;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                let tv = simd::store(simd::vte(&self.vpr[vt], e));
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                let tv = self.vte(vt, e);
                self.vpr[vd][de] = tv[de];
                self.acc_lo = tv;
                Ok(())
            }
            0x37 | 0x3F => Ok(()),
            _ => Err(()),
        }
    }

    /// VMULF VMULU VMUDL VMUDM VMUDN VMUDH VMACF VMACU VMADL VMADM VMADN VMADH
    /// VADD VSUB VABS VADDC VSUBC VSAR VLT VEQ VNE VGE VCL VCH VCR VMRG VAND
    /// VNAND VOR VNOR VXOR VNXOR VRCP VRCPL VRCPH VRSQ VRSQL VRSQH VMOV VNOP
    /// VNULL. Anything else (VRND*, VMULQ/VMACQ, reserved) refuses before touching state.
    #[inline(never)]
    fn vector_op(&mut self, instr: u32) -> Result<(), ()> {
        self.vector_op_inner(instr)
    }

    #[inline(always)]
    fn vector_op_inner(&mut self, instr: u32) -> Result<(), ()> {
        let funct = instr & 63;
        let e = ((instr >> 21) & 15) as usize;
        let vt = ((instr >> 16) & 31) as usize;
        let vs = ((instr >> 11) & 31) as usize;
        let vd = ((instr >> 6) & 31) as usize;

        if funct >= 0x30 || funct == 0x1D {
            return self.vector_op_misc(funct, e, vt, vs, vd);
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let sv = simd::load(&self.vpr[vs]);
            let tv = simd::vte(&self.vpr[vt], e);
            let out = match funct {
                0x00 => simd::multiply::<0x00>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x01 => simd::multiply::<0x01>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x04 => simd::multiply::<0x04>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x05 => simd::multiply::<0x05>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x06 => simd::multiply::<0x06>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x07 => simd::multiply::<0x07>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x08 => simd::multiply::<0x08>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x09 => simd::multiply::<0x09>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x0C => simd::multiply::<0x0C>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x0D => simd::multiply::<0x0D>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x0E => simd::multiply::<0x0E>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x0F => simd::multiply::<0x0F>(&mut self.acc_hi_md, &mut self.acc_lo, sv, tv),
                0x10 | 0x11 => {
                    let r = simd::vadd_vsub(&mut self.acc_lo, sv, tv, self.vco, funct == 0x10);
                    self.vco = 0;
                    r
                }
                0x13 => simd::vabs(&mut self.acc_lo, sv, tv),
                0x14 | 0x15 => {
                    let (r, flags) = simd::vaddc_vsubc(&mut self.acc_lo, sv, tv, funct == 0x14);
                    self.vco = flags;
                    r
                }
                0x20..=0x23 => {
                    let (r, cc) = simd::vcmp(&mut self.acc_lo, sv, tv, self.vco, funct);
                    self.vcc = cc;
                    self.vco = 0;
                    r
                }
                0x24 => {
                    let (r, cc) = simd::vcl(&mut self.acc_lo, sv, tv, self.vco, self.vcc, self.vce);
                    self.vcc = cc;
                    self.vco = 0;
                    self.vce = 0;
                    r
                }
                0x25 => {
                    let (r, co, cc, ce) = simd::vch(&mut self.acc_lo, sv, tv);
                    self.vco = co;
                    self.vcc = cc;
                    self.vce = ce;
                    r
                }
                0x26 => {
                    let (r, cc) = simd::vcr(&mut self.acc_lo, sv, tv);
                    self.vcc = cc;
                    self.vco = 0;
                    self.vce = 0;
                    r
                }
                0x27 => {
                    let r = simd::vmrg(&mut self.acc_lo, sv, tv, self.vcc);
                    self.vco = 0;
                    r
                }
                0x28..=0x2D => simd::bitwise(&mut self.acc_lo, sv, tv, funct),
                _ => return Err(()),
            };
            simd::store_to(&mut self.vpr[vd], out);
            return Ok(());
        }

        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
        let s = self.vpr[vs];
        let t = self.vte(vt, e);
        let (vco, vcc, vce) = (self.vco, self.vcc, self.vce as u16);
        let (si, ti) = (|n: usize| s[n] as i16 as i64, |n: usize| t[n] as i16 as i64);
        let (su, tu) = (|n: usize| s[n] as i64, |n: usize| t[n] as i64);
        let mut out = [0u16; 8];
        match funct {
            0x00 => out = self.multiply::<0x00>(&s, &t),
            0x01 => out = self.multiply::<0x01>(&s, &t),
            0x04 => out = self.multiply::<0x04>(&s, &t),
            0x05 => out = self.multiply::<0x05>(&s, &t),
            0x06 => out = self.multiply::<0x06>(&s, &t),
            0x07 => out = self.multiply::<0x07>(&s, &t),
            0x08 => out = self.multiply::<0x08>(&s, &t),
            0x09 => out = self.multiply::<0x09>(&s, &t),
            0x0C => out = self.multiply::<0x0C>(&s, &t),
            0x0D => out = self.multiply::<0x0D>(&s, &t),
            0x0E => out = self.multiply::<0x0E>(&s, &t),
            0x0F => out = self.multiply::<0x0F>(&s, &t),
            0x10 | 0x11 => {
                for n in 0..8 {
                    let carry = bit(vco, n) as i64;
                    let r = if funct == 0x10 {
                        si(n) + ti(n) + carry
                    } else {
                        si(n) - ti(n) - carry
                    };
                    self.acc_lo[n] = r as u16;
                    out[n] = sclamp(r);
                }
                self.vco = 0;
            }
            0x13 => {
                for n in 0..8 {
                    let v = match si(n) {
                        0 => 0,
                        x if x > 0 => t[n],
                        _ => t[n].wrapping_neg(),
                    };
                    self.acc_lo[n] = v;
                    // -(-32768) wraps in the accumulator but clamps in vd.
                    out[n] = if si(n) < 0 && t[n] == 0x8000 { 0x7FFF } else { v };
                }
            }
            0x14 | 0x15 => {
                let mut flags = 0u16;
                for n in 0..8 {
                    let r = if funct == 0x14 { su(n) + tu(n) } else { su(n) - tu(n) };
                    self.acc_lo[n] = r as u16;
                    out[n] = r as u16;
                    let carry = if funct == 0x14 { r > 0xFFFF } else { r < 0 };
                    flags |= (carry as u16) << n;
                    if funct == 0x15 && r != 0 {
                        flags |= 1 << (8 + n);
                    }
                }
                self.vco = flags;
            }
            0x1D => {
                out = match e {
                    8 => self.acc_hi(),
                    9 => self.acc_md(),
                    10 => self.acc_lo,
                    _ => [0; 8],
                };
            }
            0x20..=0x23 => {
                let mut cc = 0u16;
                for n in 0..8 {
                    let (sign, ne) = (bit(vco, n), bit(vco, 8 + n));
                    let eq = s[n] == t[n];
                    let take = match funct {
                        0x20 => (sign && ne && eq) || si(n) < ti(n),
                        0x21 => !ne && eq,
                        0x22 => ne || !eq,
                        _ => (!(sign && ne) && eq) || si(n) > ti(n),
                    };
                    cc |= (take as u16) << n;
                    self.acc_lo[n] = if take { s[n] } else { t[n] };
                    out[n] = self.acc_lo[n];
                }
                self.vcc = cc;
                self.vco = 0;
            }
            0x24 => {
                let mut cc = vcc;
                for n in 0..8 {
                    let (sign, ne) = (bit(vco, n), bit(vco, 8 + n));
                    let v = if sign {
                        if !ne {
                            let sum = su(n) + tu(n);
                            let (zero, carry) = (sum & 0xFFFF == 0, sum > 0xFFFF);
                            let le = if bit(vce, n) { zero || !carry } else { zero && !carry };
                            cc = (cc & !(1 << n)) | (le as u16) << n;
                        }
                        if bit(cc, n) {
                            t[n].wrapping_neg()
                        } else {
                            s[n]
                        }
                    } else {
                        if !ne {
                            let ge = su(n) - tu(n) >= 0;
                            cc = (cc & !(1 << (8 + n))) | (ge as u16) << (8 + n);
                        }
                        if bit(cc, 8 + n) {
                            t[n]
                        } else {
                            s[n]
                        }
                    };
                    self.acc_lo[n] = v;
                    out[n] = v;
                }
                self.vcc = cc;
                self.vco = 0;
                self.vce = 0;
            }
            0x25 => {
                let (mut co, mut cc, mut ce) = (0u16, 0u16, 0u8);
                for n in 0..8 {
                    let (x, y) = (si(n), ti(n));
                    let not_eq = |r: i64| r != 0 && s[n] != !t[n];
                    let (le, ge, v) = if (x ^ y) < 0 {
                        let r = x + y;
                        co |= 1 << n | (not_eq(r) as u16) << (8 + n);
                        ce |= ((r == -1) as u8) << n;
                        (r <= 0, y < 0, if r <= 0 { t[n].wrapping_neg() } else { s[n] })
                    } else {
                        let r = x - y;
                        co |= (not_eq(r) as u16) << (8 + n);
                        (y < 0, r >= 0, if r >= 0 { t[n] } else { s[n] })
                    };
                    cc |= (le as u16) << n | (ge as u16) << (8 + n);
                    self.acc_lo[n] = v;
                    out[n] = v;
                }
                self.vco = co;
                self.vcc = cc;
                self.vce = ce;
            }
            0x26 => {
                let mut cc = 0u16;
                for n in 0..8 {
                    let (x, y) = (si(n), ti(n));
                    let (le, ge, v) = if (x ^ y) < 0 {
                        let le = x + y + 1 <= 0;
                        (le, y < 0, if le { !t[n] } else { s[n] })
                    } else {
                        let ge = x - y >= 0;
                        (y < 0, ge, if ge { t[n] } else { s[n] })
                    };
                    cc |= (le as u16) << n | (ge as u16) << (8 + n);
                    self.acc_lo[n] = v;
                    out[n] = v;
                }
                self.vcc = cc;
                self.vco = 0;
                self.vce = 0;
            }
            0x27 => {
                for n in 0..8 {
                    self.acc_lo[n] = if bit(vcc, n) { s[n] } else { t[n] };
                    out[n] = self.acc_lo[n];
                }
                self.vco = 0;
            }
            0x28..=0x2D => {
                for n in 0..8 {
                    let v = match funct {
                        0x28 => s[n] & t[n],
                        0x29 => !(s[n] & t[n]),
                        0x2A => s[n] | t[n],
                        0x2B => !(s[n] | t[n]),
                        0x2C => s[n] ^ t[n],
                        _ => !(s[n] ^ t[n]),
                    };
                    self.acc_lo[n] = v;
                    out[n] = v;
                }
            }
            0x30 | 0x31 | 0x32 | 0x34 | 0x35 | 0x36 => {
                // VRCP (0x30), VRCPL (0x31), VRCPH (0x32), VRSQ (0x34), VRSQL (0x35), VRSQH (0x36)
                let de = vs & 7;
                let se = e & 7;
                let lane = self.vpr[vt][se];
                self.acc_lo = t;
                match funct {
                    0x32 | 0x36 => {
                        self.div_in = (lane as u32 as i32) << 16;
                        self.vpr[vd][de] = ((self.div_out as u32) >> 16) as u16;
                        self.div_dp = true;
                    }
                    _ => {
                        let sqrt = funct >= 0x34;
                        let is_low = funct == 0x31 || funct == 0x35;
                        let dp = is_low && self.div_dp;
                        self.div_in = if dp {
                            (self.div_in & !0xFFFF) | (lane as i32)
                        } else {
                            lane as i16 as i32
                        };
                        self.div_out = rsp_div_calc(self.div_in, sqrt, dp);
                        self.vpr[vd][de] = self.div_out as u16;
                        self.div_dp = false;
                    }
                }
                return Ok(());
            }
            0x33 => {
                // VMOV vd[de], vt[e]: de sits in the vs field.
                let de = vs & 7;
                self.vpr[vd][de] = t[de];
                self.acc_lo = t;
                return Ok(());
            }
            0x37 | 0x3F => return Ok(()),
            _ => return Err(()),
        }
        self.vpr[vd] = out;
        Ok(())
        }
    }

    // ---- Checkpoints & zero-allocation snapshot restore ----

    /// Restore all architectural RSP state from `src` in-place, reusing `dmem`/`imem`
    /// heap buffers and preserving `self.imem_cache` across rollback restores.
    pub(crate) fn restore_from(&mut self, src: &Rsp) {
        self.dmem.copy_from_slice(&src.dmem[..]);
        if !self.imem.ptr_eq(&src.imem) {
            if !ImemCache::eq_imem(&self.imem, &src.imem) {
                self.imem_cache.invalidate();
            }
            self.imem = src.imem.clone();
        }
        if let Some(ref c) = self.imem_cache.active {
            c.reset_lead_heuristics();
        }
        self.dpc_regs = src.dpc_regs.clone();
        self.gpr = src.gpr;
        self.pc = src.pc;
        self.next_pc = src.next_pc;
        self.status = src.status;
        self.semaphore = src.semaphore;
        self.vpr = src.vpr;
        self.acc_hi_md = src.acc_hi_md;
        self.acc_lo = src.acc_lo;
        self.vco = src.vco;
        self.vcc = src.vcc;
        self.vce = src.vce;
        self.mem_addr = src.mem_addr;
        self.dram_addr = src.dram_addr;
        self.dma_len = src.dma_len;
        self.dma_dir = src.dma_dir;
        self.dma_remaining = src.dma_remaining;
        self.latch_mem_addr = src.latch_mem_addr;
        self.latch_dram_addr = src.latch_dram_addr;
        self.pending_mem_addr = src.pending_mem_addr;
        self.pending_dram_addr = src.pending_dram_addr;
        self.pending_len = src.pending_len;
        self.pending_dir = src.pending_dir;
        self.div_in = src.div_in;
        self.div_out = src.div_out;
        self.div_dp = src.div_dp;
        self.clear_pace_guards();
        self.burst_ahead = BurstAheadMeta::default();
    }

    /// Write [`STATE_BYTES`] directly into `out` without temporary heap allocations.
    pub fn write_bytes(&self, out: &mut [u8]) {
        assert_eq!(out.len(), STATE_BYTES);
        let mut pos = 0usize;
        for w in [
            self.pc as u32,
            self.next_pc as u32,
            self.status,
            self.semaphore as u32,
            self.mem_addr,
            self.dram_addr,
            self.dma_len,
            self.dma_dir as u32,
            self.dma_remaining,
            self.vco as u32,
            self.vcc as u32,
            self.vce as u32,
        ]
        .into_iter()
        .chain(self.gpr)
        {
            out[pos..pos + 4].copy_from_slice(&w.to_be_bytes());
            pos += 4;
        }
        let acc_hi = self.acc_hi();
        let acc_md = self.acc_md();
        for lane in self.vpr.iter().flatten().chain(&acc_hi).chain(&acc_md).chain(&self.acc_lo) {
            out[pos..pos + 2].copy_from_slice(&lane.to_be_bytes());
            pos += 2;
        }
        out[pos..pos + 4096].copy_from_slice(&self.dmem[..]);
        pos += 4096;
        out[pos..pos + 4096].copy_from_slice(&self.imem[..]);
        pos += 4096;
        for w in [
            self.div_in as u32,
            self.div_out as u32,
            self.div_dp as u32,
            self.latch_mem_addr,
            self.latch_dram_addr,
            self.pending_mem_addr,
            self.pending_dram_addr,
            self.pending_len,
            self.pending_dir as u32,
        ] {
            out[pos..pos + 4].copy_from_slice(&w.to_be_bytes());
            pos += 4;
        }
        debug_assert_eq!(pos, STATE_BYTES);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; STATE_BYTES];
        self.write_bytes(&mut out);
        out
    }

    /// Restores a checkpoint, refusing any state the model cannot reach.
    /// Also reads the [`LEGACY_STATE_BYTES`] layout, from before the DMA
    /// queue: the latch then takes the current addresses (the old model
    /// started a transfer from them) and nothing is queued.
    pub fn from_bytes(bytes: &[u8], _ram_len: usize) -> Option<Self> {
        if bytes.len() != STATE_BYTES && bytes.len() != LEGACY_STATE_BYTES {
            return None;
        }
        let word = |i: usize| u32::from_be_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
        let half = |at: usize| u16::from_be_bytes([bytes[at], bytes[at + 1]]);
        let lanes = |at: usize| -> [u16; 8] { std::array::from_fn(|n| half(at + 2 * n)) };
        let (pc, next_pc, status, sem) = (word(0), word(1), word(2), word(3));
        let (mem_addr, dram_addr, dma_len, dir, remaining) = (word(4), word(5), word(6), word(7), word(8));
        let (vco, vcc, vce) = (word(9), word(10), word(11));
        if [pc, next_pc].iter().any(|p| p % 4 != 0 || *p >= 0x1000)
            || status & !STORED_STATUS != 0
            || sem > 1
            || vco > 0xFFFF
            || vcc > 0xFFFF
            || vce > 0xFF
            || mem_addr & !MEM_ADDR_BITS != 0
            || dram_addr & !DRAM_ADDR_BITS != 0
            || dma_len & !LEN_BITS != 0
        {
            return None;
        }
        let dma_dir = match (dir, remaining) {
            // Idle: power-on zero, or what a completed transfer leaves.
            (0, 0) if dma_len == 0 || dma_len & 0x000F_FFFF == 0xFF8 => DmaDir::Idle,
            (1 | 2, 1..) => {
                let plan = Plan::new(mem_addr, dram_addr, dma_len);
                if remaining > plan.steps() {
                    return None;
                }
                if dir == 1 {
                    DmaDir::ToRsp
                } else {
                    DmaDir::ToDram
                }
            }
            _ => return None,
        };
        let gpr: [u32; 32] = std::array::from_fn(|i| word(12 + i));
        if gpr[0] != 0 {
            return None;
        }
        let vpr_at = 48 + 128;
        let acc_at = vpr_at + 512;
        let mem_at = acc_at + 48;
        let div_at = mem_at + 8192;
        let div_in = u32::from_be_bytes(bytes[div_at..div_at + 4].try_into().unwrap()) as i32;
        let div_out = u32::from_be_bytes(bytes[div_at + 4..div_at + 8].try_into().unwrap()) as i32;
        let div_dp_raw = u32::from_be_bytes(bytes[div_at + 8..div_at + 12].try_into().unwrap());
        if div_dp_raw > 1 {
            return None;
        }
        let queue_word = |k: usize| word(LEGACY_STATE_BYTES / 4 + k);
        let [latch_mem_addr, latch_dram_addr, pending_mem_addr, pending_dram_addr, pending_len, pdir] =
            if bytes.len() == LEGACY_STATE_BYTES {
                [mem_addr, dram_addr, 0, 0, 0, 0]
            } else {
                std::array::from_fn(queue_word)
            };
        if latch_mem_addr & !MEM_ADDR_BITS != 0 || latch_dram_addr & !DRAM_ADDR_BITS != 0 {
            return None;
        }
        let pending_dir = match pdir {
            0 if pending_mem_addr == 0 && pending_dram_addr == 0 && pending_len == 0 => DmaDir::Idle,
            // Queued only behind an active transfer, from the latch (which
            // can't change while full), with a length that was accepted.
            1 | 2
                if dma_dir != DmaDir::Idle
                    && pending_mem_addr == latch_mem_addr
                    && pending_dram_addr == latch_dram_addr
                    && pending_len & !LEN_BITS == 0 =>
            {
                if pdir == 1 {
                    DmaDir::ToRsp
                } else {
                    DmaDir::ToDram
                }
            }
            _ => return None,
        };
        Some(Self {
            dmem: RspDmem::from_slice(&bytes[mem_at..mem_at + 4096]),
            imem: RspImem::from_slice(&bytes[mem_at + 4096..div_at]),
            imem_cache: ImemCacheSlot::default(),
            dpc_regs: DpcRegsCache::default(),
            gpr,
            pc: pc as u16,
            next_pc: next_pc as u16,
            status,
            semaphore: sem == 1,
            vpr: std::array::from_fn(|v| lanes(vpr_at + 16 * v)),
            acc_hi_md: {
                let hi = lanes(acc_at);
                let md = lanes(acc_at + 16);
                [
                    std::array::from_fn(|k| ((hi[k] as i32) << 16) | (md[k] as i32)),
                    std::array::from_fn(|k| ((hi[k + 4] as i32) << 16) | (md[k + 4] as i32)),
                ]
            },
            acc_lo: lanes(acc_at + 32),
            vco: vco as u16,
            vcc: vcc as u16,
            vce: vce as u8,
            mem_addr,
            dram_addr,
            dma_len,
            dma_dir,
            dma_remaining: remaining,
            latch_mem_addr,
            latch_dram_addr,
            pending_mem_addr,
            pending_dram_addr,
            pending_len,
            pending_dir,
            div_in,
            div_out,
            div_dp: div_dp_raw == 1,
            pace_guards: [(0, 0); 4],
            pace_guard_n: 0,
            burst_ahead: BurstAheadMeta::default(),
        })
    }

    /// FNV-1a over the checkpoint bytes.
    pub fn hash_into(&self, seed: u64) -> u64 {
        self.to_bytes()
            .iter()
            .fold(seed, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }

    /// Allocation-free, 4-lane word-hashed state digest for `Machine::sync_digest`.
    pub fn sync_hash_into(&self, mut h: u64) -> u64 {
        const P1: u64 = 0x9E37_79B1_85EB_CA87;
        const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
        const ZERO_HASH4K: u64 = {
            let mut h0 = 0x243F_6A88_85A3_08D3u64;
            let mut h1 = 0x1319_8A2E_0370_7344u64;
            let mut h2 = 0xA409_3822_299F_31D0u64;
            let mut h3 = 0x082E_FA98_EC4E_6C89u64;
            let mut i = 0;
            while i < 128 {
                h0 = h0.rotate_left(31).wrapping_mul(P1);
                h1 = h1.rotate_left(31).wrapping_mul(P1);
                h2 = h2.rotate_left(31).wrapping_mul(P1);
                h3 = h3.rotate_left(31).wrapping_mul(P1);
                i += 1;
            }
            h0.rotate_left(1)
                .wrapping_add(h1.rotate_left(7))
                .wrapping_add(h2.rotate_left(12))
                .wrapping_add(h3.rotate_left(18))
        };
        #[inline(always)]
        fn mix(mut h: u64, v: u64) -> u64 {
            h ^= v.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
            h.rotate_left(27).wrapping_mul(P1).wrapping_add(0x85EB_CA77_C2B2_AE63)
        }
        #[inline]
        fn is_zero_4k(bytes: &[u8; 4096]) -> bool {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use core::arch::wasm32::*;
                let ptr = bytes.as_ptr();
                let mut i = 0usize;
                while i < 4096 {
                    unsafe {
                        let a = v128_load(ptr.add(i).cast::<v128>());
                        let b = v128_load(ptr.add(i + 16).cast::<v128>());
                        let c = v128_load(ptr.add(i + 32).cast::<v128>());
                        let d = v128_load(ptr.add(i + 48).cast::<v128>());
                        if v128_any_true(v128_or(v128_or(a, b), v128_or(c, d))) {
                            return false;
                        }
                    }
                    i += 64;
                }
                true
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let (blocks, _) = bytes.as_chunks::<64>();
                blocks.iter().all(|block| {
                    let (w, _) = block.as_chunks::<8>();
                    (u64::from_ne_bytes(w[0])
                        | u64::from_ne_bytes(w[1])
                        | u64::from_ne_bytes(w[2])
                        | u64::from_ne_bytes(w[3])
                        | u64::from_ne_bytes(w[4])
                        | u64::from_ne_bytes(w[5])
                        | u64::from_ne_bytes(w[6])
                        | u64::from_ne_bytes(w[7]))
                        == 0
                })
            }
        }
        #[inline]
        fn hash4k(bytes: &[u8; 4096]) -> u64 {
            let ptr = bytes.as_ptr();
            unsafe {
                let w0 = u64::from_le(ptr.cast::<u64>().read_unaligned());
                let w1 = u64::from_le(ptr.add(8).cast::<u64>().read_unaligned());
                let w2 = u64::from_le(ptr.add(16).cast::<u64>().read_unaligned());
                let w3 = u64::from_le(ptr.add(24).cast::<u64>().read_unaligned());
                if (w0 | w1 | w2 | w3) == 0 && is_zero_4k(bytes) {
                    return ZERO_HASH4K;
                }
                let mut h0 = 0x243F_6A88_85A3_08D3u64
                    .wrapping_add(w0.wrapping_mul(P2))
                    .rotate_left(31)
                    .wrapping_mul(P1);
                let mut h1 = 0x1319_8A2E_0370_7344u64
                    .wrapping_add(w1.wrapping_mul(P2))
                    .rotate_left(31)
                    .wrapping_mul(P1);
                let mut h2 = 0xA409_3822_299F_31D0u64
                    .wrapping_add(w2.wrapping_mul(P2))
                    .rotate_left(31)
                    .wrapping_mul(P1);
                let mut h3 = 0x082E_FA98_EC4E_6C89u64
                    .wrapping_add(w3.wrapping_mul(P2))
                    .rotate_left(31)
                    .wrapping_mul(P1);
                let mut p = ptr.add(32);
                let end = ptr.add(4096);
                while p < end {
                    let w0 = u64::from_le(p.cast::<u64>().read_unaligned());
                    let w1 = u64::from_le(p.add(8).cast::<u64>().read_unaligned());
                    let w2 = u64::from_le(p.add(16).cast::<u64>().read_unaligned());
                    let w3 = u64::from_le(p.add(24).cast::<u64>().read_unaligned());
                    h0 = h0.wrapping_add(w0.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
                    h1 = h1.wrapping_add(w1.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
                    h2 = h2.wrapping_add(w2.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
                    h3 = h3.wrapping_add(w3.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
                    p = p.add(32);
                }
                h0.rotate_left(1)
                    .wrapping_add(h1.rotate_left(7))
                    .wrapping_add(h2.rotate_left(12))
                    .wrapping_add(h3.rotate_left(18))
            }
        }
        h = mix(h, (u64::from(self.pc) << 16) | u64::from(self.next_pc) | (u64::from(self.status) << 32));
        h = mix(h, u64::from(self.semaphore) | (u64::from(self.mem_addr) << 32));
        h = mix(h, u64::from(self.dram_addr) | (u64::from(self.dma_len) << 32));
        h = mix(h, (self.dma_dir as u64) | (u64::from(self.dma_remaining) << 32));
        h = mix(h, u64::from(self.vco) | (u64::from(self.vcc) << 16) | (u64::from(self.vce) << 32) | (u64::from(self.div_dp) << 40));
        h = mix(h, u64::from(self.div_in as u32) | (u64::from(self.div_out as u32) << 32));
        h = mix(h, u64::from(self.latch_mem_addr) | (u64::from(self.latch_dram_addr) << 32));
        h = mix(h, u64::from(self.pending_mem_addr) | (u64::from(self.pending_dram_addr) << 32));
        h = mix(h, u64::from(self.pending_len) | ((self.pending_dir as u64) << 32));
        for pair in self.gpr.chunks_exact(2) {
            h = mix(h, u64::from(pair[0]) | (u64::from(pair[1]) << 32));
        }
        for v in &self.vpr {
            let lo = u64::from(v[0]) | (u64::from(v[1]) << 16) | (u64::from(v[2]) << 32) | (u64::from(v[3]) << 48);
            let hi = u64::from(v[4]) | (u64::from(v[5]) << 16) | (u64::from(v[6]) << 32) | (u64::from(v[7]) << 48);
            h = mix(h, lo);
            h = mix(h, hi);
        }
        for half in &self.acc_hi_md {
            h = mix(h, u64::from(half[0] as u32) | (u64::from(half[1] as u32) << 32));
            h = mix(h, u64::from(half[2] as u32) | (u64::from(half[3] as u32) << 32));
        }
        let al = u64::from(self.acc_lo[0]) | (u64::from(self.acc_lo[1]) << 16) | (u64::from(self.acc_lo[2]) << 32) | (u64::from(self.acc_lo[3]) << 48);
        let ah = u64::from(self.acc_lo[4]) | (u64::from(self.acc_lo[5]) << 16) | (u64::from(self.acc_lo[6]) << 32) | (u64::from(self.acc_lo[7]) << 48);
        h = mix(h, al);
        h = mix(h, ah);
        h = mix(h, hash4k(&self.dmem));
        let imem_h = match self.imem.cached_sync_hash() {
            Some(v) => v,
            None => {
                let v = hash4k(&self.imem);
                self.imem.set_cached_sync_hash(v);
                v
            }
        };
        mix(h, imem_h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- A tiny assembler ----
    const R0: u32 = 0;
    const A0: u32 = 4;
    const A1: u32 = 5;
    const A2: u32 = 6;
    const A3: u32 = 7;
    const T0: u32 = 8;
    const T1: u32 = 9;
    const T2: u32 = 10;
    const T3: u32 = 11;
    const T4: u32 = 12;
    const RA: u32 = 31;
    const NOP: u32 = 0;
    const BREAK: u32 = 0x0D;
    const START: u32 = CLR_HALT | CLR_BROKE | CLR_INTR | CLR_SSTEP | CLR_INTBREAK;

    fn r(funct: u32, rs: u32, rt: u32, rd: u32, sa: u32) -> u32 {
        rs << 21 | rt << 16 | rd << 11 | sa << 6 | funct
    }
    fn i(op: u32, rs: u32, rt: u32, imm: i32) -> u32 {
        op << 26 | rs << 21 | rt << 16 | (imm as u32 & 0xFFFF)
    }
    fn ori(rt: u32, rs: u32, imm: i32) -> u32 {
        i(0x0D, rs, rt, imm)
    }
    fn lui(rt: u32, imm: i32) -> u32 {
        i(0x0F, 0, rt, imm)
    }
    fn addi(rt: u32, rs: u32, imm: i32) -> u32 {
        i(8, rs, rt, imm)
    }
    fn andi(rt: u32, rs: u32, imm: i32) -> u32 {
        i(0x0C, rs, rt, imm)
    }
    fn beq(rs: u32, rt: u32, off: i32) -> u32 {
        i(4, rs, rt, off)
    }
    fn bne(rs: u32, rt: u32, off: i32) -> u32 {
        i(5, rs, rt, off)
    }
    fn lw(rt: u32, off: i32, base: u32) -> u32 {
        i(0x23, base, rt, off)
    }
    fn sw(rt: u32, off: i32, base: u32) -> u32 {
        i(0x2B, base, rt, off)
    }
    fn mtc0(rt: u32, rd: u32) -> u32 {
        0x10 << 26 | 4 << 21 | rt << 16 | rd << 11
    }
    fn mfc0(rt: u32, rd: u32) -> u32 {
        0x10 << 26 | rt << 16 | rd << 11
    }
    fn lv(op: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
        0x32 << 26 | base << 21 | vt << 16 | op << 11 | e << 7 | (off as u32 & 0x7F)
    }
    fn sv(op: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
        0x3A << 26 | base << 21 | vt << 16 | op << 11 | e << 7 | (off as u32 & 0x7F)
    }
    fn vop(funct: u32, vd: u32, vs: u32, vt: u32, e: u32) -> u32 {
        0x12 << 26 | 1 << 25 | e << 21 | vt << 16 | vs << 11 | vd << 6 | funct
    }
    fn cop2(kind: u32, rt: u32, rd: u32, e: u32) -> u32 {
        0x12 << 26 | kind << 21 | rt << 16 | rd << 11 | e << 7
    }

    fn load(rsp: &mut Rsp, code: &[u32]) {
        for (k, w) in code.iter().enumerate() {
            rsp.write_mem(IMEM_BASE + 4 * k as u32, 4, *w as u64).unwrap();
        }
    }
    fn boot(code: &[u32]) -> Rsp {
        let mut rsp = Rsp::new();
        load(&mut rsp, code);
        let mut mi = 0;
        rsp.write_reg(SP_PC, 0, 0, &mut mi).unwrap();
        rsp.write_reg(SP_STATUS, START, 0, &mut mi).unwrap();
        rsp
    }
    fn run(rsp: &mut Rsp, ram: &mut [u8], mi: &mut u32) -> usize {
        let mut n = 0;
        while rsp.is_active() {
            rsp.tick(ram, mi).unwrap();
            n += 1;
            assert!(n < 1_000_000, "runaway");
        }
        n
    }
    /// The DMASPRD macro plus DMASPWait, from the CPU side.
    fn cpu_dma_read(rsp: &mut Rsp, mem: u32, dram: u32, len: u32, ram: &mut [u8]) {
        let mut mi = 0;
        rsp.write_reg(SP_MEM_ADDR, mem, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, dram, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, len - 1, ram.len(), &mut mi).unwrap();
        while rsp.dma_remaining() > 0 {
            rsp.tick(ram, &mut mi).unwrap();
        }
    }
    fn set_v(rsp: &mut Rsp, v: usize, lanes: [i32; 8]) {
        rsp.vpr[v] = lanes.map(|x| x as u16);
    }
    /// Run a single instruction on a halted RSP at pc 0.
    fn exec(rsp: &mut Rsp, instr: u32) -> Result<(), RspFault> {
        load(rsp, &[instr]);
        rsp.pc = 0;
        rsp.next_pc = 4;
        rsp.status &= !HALT;
        rsp.status |= SINGLE_STEP;
        let mut mi = 0;
        let res = rsp.tick(&mut [], &mut mi).map(|_| ());
        rsp.status &= !SINGLE_STEP;
        rsp.status |= HALT;
        res
    }

    /// The vector unit and DMEM access exactly as they were before the
    /// fast paths, kept to check the current code against bit for bit.
    mod legacy {
        use super::super::*;
        pub struct L(pub Rsp);
        impl std::ops::Deref for L {
            type Target = Rsp;
            fn deref(&self) -> &Rsp {
                &self.0
            }
        }
        impl std::ops::DerefMut for L {
            fn deref_mut(&mut self) -> &mut Rsp {
                &mut self.0
            }
        }
        #[allow(clippy::all)]
        impl L {
            pub fn dm(&self, addr: u32) -> u8 {
                self.dmem[(addr & 0xFFF) as usize]
            }
            pub fn dm_read(&self, addr: u32, n: u32) -> u32 {
                (0..n).fold(0, |v, i| (v << 8) | self.dm(addr.wrapping_add(i)) as u32)
            }
            pub fn dm_write(&mut self, addr: u32, n: u32, v: u32) {
                for i in 0..n {
                    self.dmem[(addr.wrapping_add(i) & 0xFFF) as usize] = (v >> (8 * (n - 1 - i))) as u8;
                }
            }
            pub fn vbyte(&self, v: usize, i: usize) -> u8 {
                let w = self.vpr[v][(i & 15) >> 1];
                if i & 1 == 0 {
                    (w >> 8) as u8
                } else {
                    w as u8
                }
            }
            pub fn set_vbyte(&mut self, v: usize, i: usize, b: u8) {
                let w = &mut self.vpr[v][(i & 15) >> 1];
                *w = if i & 1 == 0 {
                    (*w & 0x00FF) | (b as u16) << 8
                } else {
                    (*w & 0xFF00) | b as u16
                };
            }
            pub fn cop2_move(&mut self, instr: u32, rt_val: u32) -> Result<Option<(usize, u32)>, ()> {
                let rt = ((instr >> 16) & 31) as usize;
                let rd = ((instr >> 11) & 31) as usize;
                let e = ((instr >> 7) & 15) as usize;
                match (instr >> 21) & 31 {
                    0 => {
                        let v = (self.vbyte(rd, e) as u16) << 8 | self.vbyte(rd, (e + 1) & 15) as u16;
                        Ok(Some((rt, v as i16 as i32 as u32)))
                    }
                    2 => Ok(Some((
                        rt,
                        match rd {
                            0 => self.vco as i16 as i32 as u32,
                            1 => self.vcc as i16 as i32 as u32,
                            2 => self.vce as u32,
                            _ => return Err(()),
                        },
                    ))),
                    4 => {
                        self.set_vbyte(rd, e, (rt_val >> 8) as u8);
                        if e != 15 {
                            self.set_vbyte(rd, e + 1, rt_val as u8);
                        }
                        Ok(None)
                    }
                    6 => {
                        match rd {
                            0 => self.vco = rt_val as u16,
                            1 => self.vcc = rt_val as u16,
                            2 => self.vce = rt_val as u8,
                            _ => return Err(()),
                        }
                        Ok(None)
                    }
                    _ => Err(()),
                }
            }
            pub fn ls_fields(instr: u32, base: u32) -> (usize, u32, usize, u32) {
                let vt = ((instr >> 16) & 31) as usize;
                let op = (instr >> 11) & 31;
                let e = ((instr >> 7) & 15) as usize;
                let off = ((instr as i32) << 25 >> 25) as u32;
                let size = match op {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    3 | 6 | 7 => 8,
                    _ => 16,
                };
                (vt, op, e, base.wrapping_add(off.wrapping_mul(size)))
            }
            pub fn lwc2(&mut self, instr: u32, base: u32) -> Result<(), ()> {
                let (vt, op, e, addr) = Self::ls_fields(instr, base);
                let misalign = (addr & 15) as usize;
                let (start, end, from) = match op {
                    0..=3 => (e, (e + (1 << op)).min(16), addr),
                    4 => (e, (16 + e - misalign).min(16), addr),
                    5 => (16 + e - misalign, 16, addr & !15),
                    6 | 7 => {
                        // LPV (<< 8) / LUV (<< 7): load 8 bytes into high bits of all 8 lanes.
                        let shift = if op == 6 { 8 } else { 7 };
                        let aligned = addr & !7;
                        let index = (addr & 7).wrapping_sub(e as u32);
                        for i in 0..8 {
                            let b = self.dm(aligned.wrapping_add((index.wrapping_add(i as u32)) & 15));
                            self.vpr[vt][i] = u16::from(b) << shift;
                        }
                        return Ok(());
                    }
                    8 => {
                        // LHV: load 8 strided (every other) bytes shifted << 7.
                        let aligned = addr & !7;
                        let index = (addr & 7).wrapping_sub(e as u32);
                        for i in 0..8 {
                            let b = self.dm(aligned.wrapping_add((index.wrapping_add((i * 2) as u32)) & 15));
                            self.vpr[vt][i] = u16::from(b) << 7;
                        }
                        return Ok(());
                    }
                    9 => {
                        // LFV: load 4th-byte strided bytes into bytes e..min(e+8, 16).
                        let aligned = addr & !7;
                        let index = (addr & 7).wrapping_sub(e as u32);
                        let end = if e > 8 { 16 } else { e + 8 };
                        let mut temp = [0u16; 8];
                        for i in 0..4 {
                            temp[i] = u16::from(
                                self.dm(aligned.wrapping_add((index.wrapping_add((i * 4) as u32)) & 15)),
                            ) << 7;
                            temp[i + 4] = u16::from(
                                self.dm(
                                    aligned.wrapping_add((index.wrapping_add((i * 4 + 8) as u32)) & 15),
                                ),
                            ) << 7;
                        }
                        for i in e..end {
                            let w = temp[i >> 1];
                            let b = if i & 1 == 0 { (w >> 8) as u8 } else { w as u8 };
                            self.set_vbyte(vt, i, b);
                        }
                        return Ok(());
                    }
                    11 => {
                        // LTV: transpose-load 8 halfwords into 8 consecutive vectors (vt & !7)..+7
                        let base_start = addr & !7;
                        let vt0 = vt & !7;
                        let mut cur = base_start.wrapping_add(((e as u32 + (addr & 8)) & 15) as u32);
                        let mut j = e >> 1;
                        let mut i = 0usize;
                        while i < 16 {
                            j &= 7;
                            let b0 = self.dm(cur);
                            cur = cur.wrapping_add(1);
                            if cur == base_start.wrapping_add(16) {
                                cur = base_start;
                            }
                            self.set_vbyte(vt0 + j, i, b0);
                            i += 1;
                            let b1 = self.dm(cur);
                            cur = cur.wrapping_add(1);
                            if cur == base_start.wrapping_add(16) {
                                cur = base_start;
                            }
                            self.set_vbyte(vt0 + j, i, b1);
                            i += 1;
                            j += 1;
                        }
                        return Ok(());
                    }
                    _ => return Err(()),
                };
                for (k, i) in (start..end).enumerate() {
                    let b = self.dm(from.wrapping_add(k as u32));
                    self.set_vbyte(vt, i, b);
                }
                Ok(())
            }
            pub fn swc2(&mut self, instr: u32, base: u32) -> Result<(), ()> {
                let (vt, op, e, addr) = Self::ls_fields(instr, base);
                let misalign = addr as usize & 15;
                let (count, first, to) = match op {
                    0..=3 => (1usize << op, e, addr),
                    4 => (16 - misalign, e, addr),
                    5 => (misalign, e + 16 - misalign, addr & !15),
                    6 | 7 => {
                        // SPV / SUV: store 8 packed bytes from vector lanes.
                        for k in 0..8 {
                            let i = e + k;
                            let shift = if ((i & 15) < 8) == (op == 6) { 8 } else { 7 };
                            let b = ((self.vpr[vt][i & 7] as i16) >> shift) as u8;
                            self.dmem[(addr.wrapping_add(k as u32) & 0xFFF) as usize] = b;
                        }
                        return Ok(());
                    }
                    8 => {
                        // SHV: store 8 packed half-shifted bytes at stride 2.
                        let aligned = addr & !7;
                        let index = addr & 7;
                        for i in 0..8 {
                            let b = e + (i << 1);
                            let byte = (self.vbyte(vt, b & 15) << 1) | (self.vbyte(vt, (b + 1) & 15) >> 7);
                            self.dmem[(aligned.wrapping_add((index + (i as u32) * 2) & 15) & 0xFFF) as usize] =
                                byte;
                        }
                        return Ok(());
                    }
                    9 => {
                        // SFV: store 4 strided bytes according to element selector e.
                        let aligned = addr & !7;
                        let base_off = addr & 7;
                        let lanes: Option<[usize; 4]> = match e {
                            0 | 15 => Some([0, 1, 2, 3]),
                            1 => Some([6, 7, 4, 5]),
                            4 => Some([1, 2, 3, 0]),
                            5 => Some([7, 4, 5, 6]),
                            8 => Some([4, 5, 6, 7]),
                            11 => Some([3, 0, 1, 2]),
                            12 => Some([5, 6, 7, 4]),
                            _ => None,
                        };
                        for (k, step) in [0u32, 4, 8, 12].into_iter().enumerate() {
                            let byte = match lanes {
                                Some(l) => ((self.vpr[vt][l[k]] as i16) >> 7) as u8,
                                None => 0,
                            };
                            self.dmem[(aligned.wrapping_add((base_off + step) & 15) & 0xFFF) as usize] =
                                byte;
                        }
                        return Ok(());
                    }
                    10 => {
                        // SWV: store 16 wrapped bytes starting at element e into the 16-byte aligned band.
                        let aligned = addr & !7;
                        let mut b_off = addr & 7;
                        for i in e..e + 16 {
                            let b = self.vbyte(vt, i & 15);
                            self.dmem[(aligned.wrapping_add(b_off & 15) & 0xFFF) as usize] = b;
                            b_off = b_off.wrapping_add(1);
                        }
                        return Ok(());
                    }
                    11 => {
                        // STV: transpose-store 8 halfwords from 8 consecutive vectors (vt & !7)..+7
                        let e = e & !1;
                        let vt0 = vt & !7;
                        let addr = addr & 0xFFF;
                        let mut elem = 16usize.wrapping_sub(e);
                        let mut b_off = (addr & 7).wrapping_sub(e as u32);
                        let aligned = addr & !7;
                        for v in vt0..vt0 + 8 {
                            let b0 = self.vbyte(v, elem & 15);
                            elem = elem.wrapping_add(1);
                            self.dmem[(aligned.wrapping_add(b_off & 15) & 0xFFF) as usize] = b0;
                            b_off = b_off.wrapping_add(1);
                            let b1 = self.vbyte(v, elem & 15);
                            elem = elem.wrapping_add(1);
                            self.dmem[(aligned.wrapping_add(b_off & 15) & 0xFFF) as usize] = b1;
                            b_off = b_off.wrapping_add(1);
                        }
                        return Ok(());
                    }
                    _ => return Err(()),
                };
                for k in 0..count {
                    let b = self.vbyte(vt, (first + k) & 15);
                    self.dmem[(to.wrapping_add(k as u32) & 0xFFF) as usize] = b;
                }
                Ok(())
            }
            pub fn vte(&self, vt: usize, e: usize) -> [u16; 8] {
                let v = self.vpr[vt];
                std::array::from_fn(|i| {
                    v[match e {
                        0 | 1 => i,
                        2 | 3 => (i & !1) | (e & 1),
                        4..=7 => (i & !3) | (e & 3),
                        _ => e & 7,
                    }]
                })
            }
            pub fn acc(&self, n: usize) -> i64 {
                ((self.acc_hi_md[n >> 2][n & 3] as i64) << 16) | (self.acc_lo[n] as i64)
            }
            pub fn set_acc(&mut self, n: usize, v: i64) {
                self.acc_hi_md[n >> 2][n & 3] = (v >> 16) as i32;
                self.acc_lo[n] = v as u16;
            }
            pub fn sat(&self, n: usize, high: bool, neg: u16, pos: u16) -> u16 {
                let hm = self.acc_hi_md[n >> 2][n & 3];
                let (hi, md) = ((hm >> 16) as u16, hm as u16 as i16);
                if (hi as i16) < 0 {
                    if hi != 0xFFFF || md >= 0 {
                        return neg;
                    }
                } else if hi != 0 || md < 0 {
                    return pos;
                }
                if high {
                    md as u16
                } else {
                    self.acc_lo[n]
                }
            }
            pub fn uclamp(&self, n: usize) -> u16 {
                let hm = self.acc_hi_md[n >> 2][n & 3];
                let (hi, md) = ((hm >> 16) as u16, hm as u16);
                if (hi as i16) < 0 {
                    0
                } else if hi ^ ((md as i16 >> 15) as u16) != 0 {
                    0xFFFF
                } else {
                    md
                }
            }
            pub fn vector_op(&mut self, instr: u32) -> Result<(), ()> {
                let funct = instr & 63;
                let e = ((instr >> 21) & 15) as usize;
                let vt = ((instr >> 16) & 31) as usize;
                let vs = ((instr >> 11) & 31) as usize;
                let vd = ((instr >> 6) & 31) as usize;
                let s = self.vpr[vs];
                let t = self.vte(vt, e);
                let (vco, vcc, vce) = (self.vco, self.vcc, self.vce as u16);
                let (si, ti) = (|n: usize| s[n] as i16 as i64, |n: usize| t[n] as i16 as i64);
                let (su, tu) = (|n: usize| s[n] as i64, |n: usize| t[n] as i64);
                let mut out = [0u16; 8];
                match funct {
                    // Multiplies and multiply-accumulates.
                    0x00 | 0x01 | 0x04..=0x09 | 0x0C..=0x0F => {
                        for n in 0..8 {
                            let base = if funct & 8 != 0 { self.acc(n) } else { 0 };
                            let product = match funct & 7 {
                                0 | 1 => si(n) * ti(n) * 2 + if funct & 8 == 0 { 0x8000 } else { 0 },
                                4 => (su(n) * tu(n)) >> 16,
                                5 => si(n) * tu(n),
                                6 => su(n) * ti(n),
                                _ => (si(n) * ti(n)) << 16,
                            };
                            self.set_acc(n, base + product);
                            out[n] = match funct & 7 {
                                0 => self.sat(n, true, 0x8000, 0x7FFF),
                                1 => self.uclamp(n),
                                4 | 6 => self.sat(n, false, 0x0000, 0xFFFF),
                                _ => self.sat(n, true, 0x8000, 0x7FFF),
                            };
                        }
                    }
                    0x10 | 0x11 => {
                        for n in 0..8 {
                            let carry = bit(vco, n) as i64;
                            let r = if funct == 0x10 {
                                si(n) + ti(n) + carry
                            } else {
                                si(n) - ti(n) - carry
                            };
                            self.acc_lo[n] = r as u16;
                            out[n] = sclamp(r);
                        }
                        self.vco = 0;
                    }
                    0x13 => {
                        for n in 0..8 {
                            let v = match si(n) {
                                0 => 0,
                                x if x > 0 => t[n],
                                _ => t[n].wrapping_neg(),
                            };
                            self.acc_lo[n] = v;
                            // -(-32768) wraps in the accumulator but clamps in vd.
                            out[n] = if si(n) < 0 && t[n] == 0x8000 { 0x7FFF } else { v };
                        }
                    }
                    0x14 | 0x15 => {
                        let mut flags = 0u16;
                        for n in 0..8 {
                            let r = if funct == 0x14 { su(n) + tu(n) } else { su(n) - tu(n) };
                            self.acc_lo[n] = r as u16;
                            out[n] = r as u16;
                            let carry = if funct == 0x14 { r > 0xFFFF } else { r < 0 };
                            flags |= (carry as u16) << n;
                            if funct == 0x15 && r != 0 {
                                flags |= 1 << (8 + n);
                            }
                        }
                        self.vco = flags;
                    }
                    0x1D => {
                        out = match e {
                            8 => self.acc_hi(),
                            9 => self.acc_md(),
                            10 => self.acc_lo,
                            _ => [0; 8],
                        };
                    }
                    0x20..=0x23 => {
                        let mut cc = 0u16;
                        for n in 0..8 {
                            let (sign, ne) = (bit(vco, n), bit(vco, 8 + n));
                            let eq = s[n] == t[n];
                            let take = match funct {
                                0x20 => (sign && ne && eq) || si(n) < ti(n),
                                0x21 => !ne && eq,
                                0x22 => ne || !eq,
                                _ => (!(sign && ne) && eq) || si(n) > ti(n),
                            };
                            cc |= (take as u16) << n;
                            self.acc_lo[n] = if take { s[n] } else { t[n] };
                            out[n] = self.acc_lo[n];
                        }
                        self.vcc = cc;
                        self.vco = 0;
                    }
                    0x24 => {
                        let mut cc = vcc;
                        for n in 0..8 {
                            let (sign, ne) = (bit(vco, n), bit(vco, 8 + n));
                            let v = if sign {
                                if !ne {
                                    let sum = su(n) + tu(n);
                                    let (zero, carry) = (sum & 0xFFFF == 0, sum > 0xFFFF);
                                    let le = if bit(vce, n) { zero || !carry } else { zero && !carry };
                                    cc = (cc & !(1 << n)) | (le as u16) << n;
                                }
                                if bit(cc, n) {
                                    t[n].wrapping_neg()
                                } else {
                                    s[n]
                                }
                            } else {
                                if !ne {
                                    let ge = su(n) - tu(n) >= 0;
                                    cc = (cc & !(1 << (8 + n))) | (ge as u16) << (8 + n);
                                }
                                if bit(cc, 8 + n) {
                                    t[n]
                                } else {
                                    s[n]
                                }
                            };
                            self.acc_lo[n] = v;
                            out[n] = v;
                        }
                        self.vcc = cc;
                        self.vco = 0;
                        self.vce = 0;
                    }
                    0x25 => {
                        let (mut co, mut cc, mut ce) = (0u16, 0u16, 0u8);
                        for n in 0..8 {
                            let (x, y) = (si(n), ti(n));
                            let not_eq = |r: i64| r != 0 && s[n] != !t[n];
                            let (le, ge, v) = if (x ^ y) < 0 {
                                let r = x + y;
                                co |= 1 << n | (not_eq(r) as u16) << (8 + n);
                                ce |= ((r == -1) as u8) << n;
                                (r <= 0, y < 0, if r <= 0 { t[n].wrapping_neg() } else { s[n] })
                            } else {
                                let r = x - y;
                                co |= (not_eq(r) as u16) << (8 + n);
                                (y < 0, r >= 0, if r >= 0 { t[n] } else { s[n] })
                            };
                            cc |= (le as u16) << n | (ge as u16) << (8 + n);
                            self.acc_lo[n] = v;
                            out[n] = v;
                        }
                        self.vco = co;
                        self.vcc = cc;
                        self.vce = ce;
                    }
                    0x26 => {
                        let mut cc = 0u16;
                        for n in 0..8 {
                            let (x, y) = (si(n), ti(n));
                            let (le, ge, v) = if (x ^ y) < 0 {
                                let le = x + y + 1 <= 0;
                                (le, y < 0, if le { !t[n] } else { s[n] })
                            } else {
                                let ge = x - y >= 0;
                                (y < 0, ge, if ge { t[n] } else { s[n] })
                            };
                            cc |= (le as u16) << n | (ge as u16) << (8 + n);
                            self.acc_lo[n] = v;
                            out[n] = v;
                        }
                        self.vcc = cc;
                        self.vco = 0;
                        self.vce = 0;
                    }
                    0x27 => {
                        for n in 0..8 {
                            self.acc_lo[n] = if bit(vcc, n) { s[n] } else { t[n] };
                            out[n] = self.acc_lo[n];
                        }
                        self.vco = 0;
                    }
                    0x28..=0x2D => {
                        for n in 0..8 {
                            let v = match funct {
                                0x28 => s[n] & t[n],
                                0x29 => !(s[n] & t[n]),
                                0x2A => s[n] | t[n],
                                0x2B => !(s[n] | t[n]),
                                0x2C => s[n] ^ t[n],
                                _ => !(s[n] ^ t[n]),
                            };
                            self.acc_lo[n] = v;
                            out[n] = v;
                        }
                    }
                    0x30 | 0x31 | 0x32 | 0x34 | 0x35 | 0x36 => {
                        // VRCP (0x30), VRCPL (0x31), VRCPH (0x32), VRSQ (0x34), VRSQL (0x35), VRSQH (0x36)
                        let de = vs & 7;
                        let se = e & 7;
                        let lane = self.vpr[vt][se];
                        self.acc_lo = t;
                        match funct {
                            0x32 | 0x36 => {
                                self.div_in = (lane as u32 as i32) << 16;
                                self.vpr[vd][de] = ((self.div_out as u32) >> 16) as u16;
                                self.div_dp = true;
                            }
                            _ => {
                                let sqrt = funct >= 0x34;
                                let is_low = funct == 0x31 || funct == 0x35;
                                let dp = is_low && self.div_dp;
                                self.div_in = if dp {
                                    (self.div_in & !0xFFFF) | (lane as i32)
                                } else {
                                    lane as i16 as i32
                                };
                                self.div_out = rsp_div_calc(self.div_in, sqrt, dp);
                                self.vpr[vd][de] = self.div_out as u16;
                                self.div_dp = false;
                            }
                        }
                        return Ok(());
                    }
                    0x33 => {
                        // VMOV vd[de], vt[e]: de sits in the vs field.
                        let de = vs & 7;
                        self.vpr[vd][de] = t[de];
                        self.acc_lo = t;
                        return Ok(());
                    }
                    0x37 | 0x3F => return Ok(()),
                    _ => return Err(()),
                }
                self.vpr[vd] = out;
                Ok(())
            }
        }
    }

    /// Random state that reaches every saturation, clamp, carry and flag case.
    fn scramble(r: &mut Rsp, g: &mut Lcg) {
        let half = |g: &mut Lcg| -> u16 {
            match g.next(8) {
                0 => [0, 0xFFFF, 0x8000, 0x7FFF, 1][g.next(5) as usize],
                _ => g.next(0x10000) as u16,
            }
        };
        for v in 0..32 {
            for n in 0..8 {
                r.vpr[v][n] = half(g);
            }
        }
        // Accumulators on and around every clamp boundary, or anything.
        const EDGES: [i64; 12] = [
            0,
            -1,
            1,
            (1 << 31) - 1,
            1 << 31,
            -(1 << 31),
            -(1 << 31) - 1,
            (1 << 15) - 1,
            -(1 << 15),
            (1 << 47) - 1,
            -(1 << 47),
            1 << 32,
        ];
        for n in 0..8 {
            if g.next(2) == 0 {
                let a = EDGES[g.next(12) as usize] + i64::from(g.next(3)) - 1;
                r.acc_hi_md[n >> 2][n & 3] = (a >> 16) as i32;
                r.acc_lo[n] = a as u16;
            } else {
                r.acc_hi_md[n >> 2][n & 3] = ((half(g) as i32) << 16) | (half(g) as i32);
                r.acc_lo[n] = half(g);
            }
        }
        r.vco = half(g);
        r.vcc = half(g);
        r.vce = g.next(256) as u8;
        for b in r.dmem.iter_mut() {
            *b = g.next(256) as u8;
        }
        r.div_in = (g.next(0x10000) << 16 | g.next(0x10000)) as i32;
        r.div_out = (g.next(0x10000) << 16 | g.next(0x10000)) as i32;
        r.div_dp = g.next(2) == 1;
    }

    #[test]
    fn vector_unit_and_dmem_match_the_reference() {
        let mut g = Lcg(0x5EED);
        let mut now = Rsp::new();
        for round in 0..400_000u32 {
            if round % 32 == 0 {
                scramble(&mut now, &mut g);
            }
            let mut before = legacy::L(now.clone());
            let base = match g.next(4) {
                0 => g.next(0x10000) << 16 | g.next(0x10000),
                _ => g.next(0x1000),
            };
            let (a, b) = match g.next(5) {
                0 | 1 => {
                    let instr = vop(g.next(64), g.next(32), g.next(32), g.next(32), g.next(16));
                    (now.vector_op(instr), before.vector_op(instr))
                }
                2 => {
                    let instr = lv(g.next(32), g.next(32), g.next(16), g.next(128) as i32, 0);
                    (now.lwc2(instr, base), before.lwc2(instr, base))
                }
                3 => {
                    let instr = sv(g.next(32), g.next(32), g.next(16), g.next(128) as i32, 0);
                    (now.swc2(instr, base), before.swc2(instr, base))
                }
                4 if g.next(2) == 0 => {
                    let instr = cop2([0, 2, 4, 6][g.next(4) as usize], 1 + g.next(31), g.next(32), g.next(16));
                    let rt = g.next(0x10000) << 16 | g.next(0x10000);
                    let (x, y) = (now.cop2_move(instr, rt), before.cop2_move(instr, rt));
                    assert_eq!(x, y, "round {round}");
                    (Ok(()), Ok(()))
                }
                _ => {
                    let n = [1, 2, 4][g.next(3) as usize];
                    if g.next(2) == 0 {
                        assert_eq!(now.dm_read(base, n), before.dm_read(base, n), "dm_read {base:#x} {n}");
                    } else {
                        let v = g.next(0x10000) << 16 | g.next(0x10000);
                        now.dm_write(base, n, v);
                        before.dm_write(base, n, v);
                    }
                    (Ok(()), Ok(()))
                }
            };
            assert_eq!(a, b, "round {round}");
            assert!(now == before.0, "round {round}: {}", diff(&now, &before.0));
        }
    }

    // ---- Quiet batches ----

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: u32) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 33) % u64::from(n)) as u32
        }
    }

    /// A random instruction: mostly quiet work, sometimes DMA, status and
    /// semaphore writes, BREAK, DPC access (a fault without a DPC bus) and
    /// unsupported vector ops.
    fn random_instr(g: &mut Lcg) -> u32 {
        let reg = |g: &mut Lcg| 1 + g.next(12);
        let vreg = |g: &mut Lcg| g.next(8);
        match g.next(40) {
            0..=5 => i([8, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E][g.next(6) as usize], reg(g), reg(g), g.next(0x10000) as i32),
            6..=9 => r([0x00, 0x02, 0x03, 0x04, 0x07, 0x20, 0x22, 0x24, 0x25, 0x26, 0x27, 0x2A, 0x2B][g.next(13) as usize], reg(g), reg(g), reg(g), g.next(32)),
            10..=12 => i([0x20, 0x21, 0x23, 0x24, 0x25][g.next(5) as usize], R0, reg(g), g.next(0x1000) as i32),
            13..=15 => i([0x28, 0x29, 0x2B][g.next(3) as usize], R0, reg(g), g.next(0x1000) as i32),
            16..=22 => vop([0x00, 0x01, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x13, 0x14, 0x15, 0x1D, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2C, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36][g.next(35) as usize], vreg(g), vreg(g), vreg(g), g.next(16)),
            23..=25 => lv(g.next(12), vreg(g), g.next(16), g.next(128) as i32, R0),
            26..=27 => sv(g.next(12), vreg(g), g.next(16), g.next(128) as i32, R0),
            28 => cop2([0, 2, 4, 6][g.next(4) as usize], reg(g), g.next(3), g.next(16)),
            29 => {
                let off = g.next(12) as i32 - 6;
                [beq, bne][g.next(2) as usize](reg(g), reg(g), off)
            }
            30..=31 => mfc0(reg(g), g.next(8)),
            32 => mfc0(reg(g), 8 + g.next(8)),
            33 => mtc0(reg(g), g.next(2)),
            34 => mtc0(reg(g), 2 + g.next(2)),
            35 => mtc0(reg(g), 4),
            36 => mtc0(reg(g), 7),
            37 => [BREAK, vop(0x0A, 1, 2, 3, 0)][g.next(2) as usize],
            _ => NOP,
        }
    }

    /// The fields where `a` and `b` differ, for failure messages.
    fn diff(a: &Rsp, b: &Rsp) -> String {
        let mut out = vec![];
        macro_rules! cmp {
            ($($f:ident),*) => {$(if a.$f != b.$f { out.push(format!("{}: {:?} vs {:?}", stringify!($f), a.$f, b.$f)); })*};
        }
        cmp!(gpr, pc, next_pc, status, semaphore, vpr, acc_hi_md, acc_lo, vco, vcc, vce, mem_addr, dram_addr, dma_len, dma_dir, dma_remaining, latch_mem_addr, latch_dram_addr, pending_mem_addr, pending_dram_addr, pending_len, pending_dir, div_in, div_out, div_dp);
        if a.dmem != b.dmem {
            out.push("dmem".into());
        }
        if a.imem != b.imem {
            out.push("imem".into());
        }
        out.join("; ")
    }

    #[test]
    fn quiet_batches_match_ticking_one_at_a_time() {
        let mut faults = 0;
        let mut batched = 0u64;
        for seed in 0..2000u64 {
            let mut g = Lcg(seed * 0x9E37_79B9 + 1);
            let code: Vec<u32> = (0..1024).map(|_| random_instr(&mut g)).collect();
            let mut slow = boot(&code);
            for (k, b) in slow.dmem.iter_mut().enumerate() {
                *b = (k * 7 + seed as usize) as u8;
            }
            // Small DMA lengths: shrink the registers DMA writes see.
            for r in 1..13 {
                slow.gpr[r] = g.next(0x400) & !7;
            }
            let mut fast = slow.clone();
            let mut ram_s = vec![0u8; 0x2000];
            let mut ram_f = ram_s.clone();
            let (mut mi_s, mut mi_f) = (0u32, 0u32);
            let mut ticks = 0u64;
            while ticks < 4000 && fast.is_active() {
                let dmem_observed = g.next(2) == 0;
                if fast.next_tick_quiet(dmem_observed) {
                    let want = 1 + u64::from(g.next(200));
                    let single = g.next(4) == 0;
                    let b = if single {
                        // One tick through the burst's entry point.
                        match fast.quiet_tick(&mut ram_f, &mut mi_f, &mut NoDpc) {
                            Ok(ran) => QuietBatch { ticks: 1, instrs: u64::from(ran), fault: None },
                            Err(f) => QuietBatch { ticks: 0, instrs: 0, fault: Some(f) },
                        }
                    } else {
                        fast.run_quiet(want, dmem_observed, &mut ram_f, &mut mi_f, &mut NoDpc)
                    };
                    assert!(b.ticks <= want);
                    // What the CPU can see of the SP: registers and DMEM.
                    let seen = |r: &Rsp| ((0..8).map(|i| r.reg(i)).collect::<Vec<_>>(), dmem_observed.then(|| r.dmem.clone()));
                    for _ in 0..b.ticks {
                        let before = seen(&slow);
                        let out = slow.tick(&mut ram_s, &mut mi_s).unwrap();
                        assert!(!out.mi_changed && out.dram_written.is_none() && !out.dma_completed);
                        assert!(seen(&slow) == before, "seed {seed}: a quiet tick changed what the CPU sees");
                    }
                    batched += b.ticks;
                    ticks += b.ticks;
                    if let Some(f) = b.fault {
                        assert_eq!(slow.tick(&mut ram_s, &mut mi_s), Err(f), "seed {seed}");
                        assert!(fast == slow, "seed {seed} at the fault: {}", diff(&fast, &slow));
                        faults += 1;
                        break;
                    }
                    if !single && b.ticks < want {
                        // A batch ends early only at a tick that is not quiet.
                        assert!(!fast.next_tick_quiet(dmem_observed), "seed {seed}");
                    }
                } else {
                    let (a, b) = (slow.tick(&mut ram_s, &mut mi_s), fast.tick(&mut ram_f, &mut mi_f));
                    assert_eq!(a, b, "seed {seed}");
                    ticks += 1;
                    if a.is_err() {
                        faults += 1;
                        break;
                    }
                }
                assert!(fast == slow, "seed {seed} after {ticks} ticks: {}", diff(&fast, &slow));
                assert_eq!((mi_f, &ram_f), (mi_s, &ram_s), "seed {seed}");
            }
        }
        assert!(faults > 50, "faults {faults}");
        assert!(batched > 100_000, "batched {batched}");
    }

    // ---- SP DMA ----

    #[test]
    fn strided_read_wraps_inside_imem_and_leaves_hardware_registers() {
        let mut ram: Vec<u8> = (0..0x400).map(|x| x as u8).collect();
        let mut rsp = Rsp::new();
        let mut mi = 0;
        let len = ram.len();
        rsp.write_reg(SP_MEM_ADDR, 0x1FF8, len, &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x100, len, &mut mi).unwrap();
        // 16-byte rows, 2 rows, skip 8.
        rsp.write_reg(SP_RD_LEN, 15 | 1 << 12 | 8 << 20, len, &mut mi).unwrap();
        assert_eq!(rsp.dma_remaining(), 1 + 4);
        for _ in 0..4 {
            assert_eq!(rsp.peek_reg(SP_STATUS).unwrap() & (DMA_BUSY | DMA_FULL), DMA_BUSY);
            assert_eq!(rsp.peek_reg(SP_DMA_BUSY), Some(1));
            assert_eq!(rsp.peek_reg(SP_DMA_FULL), Some(0), "one transfer leaves the queue empty");
            assert_eq!(rsp.tick(&mut ram, &mut mi).unwrap(), TickOutcome::default());
            assert_eq!(rsp.imem[0xFF8], 0, "nothing lands early");
        }
        assert_eq!(rsp.tick(&mut ram, &mut mi).unwrap().dram_written, None);
        assert_eq!(&rsp.imem[0xFF8..], &ram[0x100..0x108]);
        assert_eq!(&rsp.imem[..8], &ram[0x108..0x110]);
        assert_eq!(&rsp.imem[8..0x18], &ram[0x118..0x128]);
        assert!(rsp.dmem.iter().all(|b| *b == 0), "IMEM wrap stays in IMEM");
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x1018));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x130));
        assert_eq!(rsp.peek_reg(SP_RD_LEN), Some(8 << 20 | 0xFF8));
        assert_eq!(rsp.peek_reg(SP_WR_LEN), Some(8 << 20 | 0xFF8));
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT));
        assert!(!rsp.is_active());
    }

    #[test]
    fn strided_write_reports_its_dram_span_and_keeps_the_gaps() {
        let mut ram = vec![0xAA; 0x200];
        let mut rsp = Rsp::new();
        rsp.dmem[0xFF0..].copy_from_slice(&[7; 16]);
        rsp.dmem[..16].copy_from_slice(&[9; 16]);
        let mut mi = 0;
        rsp.write_reg(SP_MEM_ADDR, 0xFF0, 0x200, &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x40, 0x200, &mut mi).unwrap();
        rsp.write_reg(SP_WR_LEN, 9 | 1 << 12 | 16 << 20, 0x200, &mut mi).unwrap(); // 16 bytes ×2
        let mut written = None;
        while rsp.dma_remaining() > 0 {
            written = rsp.tick(&mut ram, &mut mi).unwrap().dram_written.or(written);
        }
        assert_eq!(written, Some((0x40, 0x40 + 16 + 16 + 16)));
        assert_eq!(&ram[0x40..0x50], &[7; 16]);
        assert_eq!(&ram[0x50..0x60], &[0xAA; 16]);
        assert_eq!(&ram[0x60..0x70], &[9; 16]);
        assert!(ram[..0x40].iter().chain(&ram[0x70..]).all(|b| *b == 0xAA));
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x010));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x40 + 2 * 32));
        assert_eq!(mi, 0, "SP DMA raises no interrupt");
    }

    #[test]
    fn dma_while_full_or_read_only_is_refused_without_change() {
        let mut rsp = Rsp::new();
        let mut mi = 0;
        rsp.write_reg(SP_DRAM_ADDR, 0x1F8, 0x200, &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 0, 0x200, &mut mi).unwrap(); // 8 bytes fit exactly
        assert_eq!(rsp.dma_remaining(), 2);
        // Busy but not full: the status registers are still read-only.
        let busy = rsp.clone();
        for reg in [SP_DMA_FULL, SP_DMA_BUSY] {
            assert_eq!(rsp.write_reg(reg, 0, 0x200, &mut mi), Err(()));
        }
        assert_eq!(rsp, busy);
        rsp.write_reg(SP_DRAM_ADDR, 0, 0x200, &mut mi).unwrap();
        rsp.write_reg(SP_WR_LEN, 15, 0x200, &mut mi).unwrap();
        assert_eq!(rsp.peek_reg(SP_DMA_FULL), Some(1));
        let full = rsp.clone();
        for reg in [SP_MEM_ADDR, SP_DRAM_ADDR, SP_RD_LEN, SP_WR_LEN, SP_DMA_FULL, SP_DMA_BUSY] {
            assert_eq!(rsp.write_reg(reg, 0, 0x200, &mut mi), Err(()));
        }
        assert_eq!(rsp, full);
    }

    #[test]
    fn dma_past_ram_reads_zero_drops_writes_and_wraps_24bit() {
        let mut ram = vec![0x5Au8; 0x200];
        let mut rsp = Rsp::new();
        let mut mi = 0;

        // 1. Libdragon IPL3 pattern: DMA 4 KiB from unmapped RDRAM 0x0080_2000 -> IMEM 0x1000
        //    to zero-fill IMEM. Must read zeros, touch no RDRAM, and update registers cleanly.
        rsp.imem.fill(0xCC);
        rsp.write_reg(SP_MEM_ADDR, 0x1000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x0080_2000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 0x0FFF, ram.len(), &mut mi).unwrap();
        assert_eq!(rsp.dma_dram_range(ram.len()), None);
        // Checkpoint round-trip mid-flight on an out-of-RAM DMA must succeed.
        let mid_bytes = rsp.to_bytes();
        assert_eq!(Rsp::from_bytes(&mid_bytes, ram.len()), Some(rsp.clone()));
        let mut written = None;
        while rsp.dma_remaining() > 0 {
            written = rsp.tick(&mut ram, &mut mi).unwrap().dram_written.or(written);
        }
        assert_eq!(written, None);
        assert!(rsp.imem.iter().all(|&b| b == 0), "OOB SP DMA read fills IMEM with zeros");
        assert!(ram.iter().all(|&b| b == 0x5A), "RDRAM untouched");
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x1000));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x0080_3000));
        assert_eq!(rsp.peek_reg(SP_RD_LEN), Some(0xFF8));

        // 2. Completely out-of-bounds ToDram write is dropped without modifying RDRAM.
        rsp.dmem[0..16].fill(0xEE);
        rsp.write_reg(SP_MEM_ADDR, 0x0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x0080_0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_WR_LEN, 15, ram.len(), &mut mi).unwrap();
        assert_eq!(rsp.dma_dram_range(ram.len()), None);
        while rsp.dma_remaining() > 0 {
            assert_eq!(rsp.tick(&mut ram, &mut mi).unwrap().dram_written, None);
        }
        assert!(ram.iter().all(|&b| b == 0x5A));

        // 3. Partial-OOB strided ToRsp read: row 0 crosses ram.len() (8 in-RAM + 8 OOB),
        //    row 1 is completely OOB.
        ram[0x1F8..0x200].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        rsp.dmem[0..32].fill(0xFF);
        rsp.write_reg(SP_MEM_ADDR, 0x0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x01F8, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 15 | (1 << 12) | (8 << 20), ram.len(), &mut mi).unwrap();
        assert_eq!(rsp.dma_dram_range(ram.len()), Some((0x1F8, 8)));
        while rsp.dma_remaining() > 0 {
            rsp.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(&rsp.dmem[0..8], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(&rsp.dmem[8..32], &[0u8; 24]);

        // 4. Partial-OOB ToDram write: writes in-bounds bytes, drops OOB bytes,
        //    and clamps `dram_written` to installed RDRAM.
        rsp.dmem[0..16].copy_from_slice(&[0x11; 16]);
        rsp.write_reg(SP_MEM_ADDR, 0x0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x01F8, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_WR_LEN, 15, ram.len(), &mut mi).unwrap();
        let mut written = None;
        while rsp.dma_remaining() > 0 {
            written = rsp.tick(&mut ram, &mut mi).unwrap().dram_written.or(written);
        }
        assert_eq!(written, Some((0x1F8, 0x200)));
        assert_eq!(&ram[0x1F8..0x200], &[0x11; 8]);

        // 5. 24-bit SP_DRAM_ADDR wraparound at 0x0100_0000 -> 0x0000_0000.
        ram[0..16].copy_from_slice(&[
            0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
            0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
        ]);
        rsp.dmem[0..32].fill(0x99);
        rsp.write_reg(SP_MEM_ADDR, 0x0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x00FF_FFF0, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 31, ram.len(), &mut mi).unwrap();
        assert_eq!(rsp.dma_dram_range(ram.len()), Some((0, 16)));
        while rsp.dma_remaining() > 0 {
            rsp.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(&rsp.dmem[0..16], &[0u8; 16], "0x00FF_FFF0..0x0100_0000 reads as zero");
        assert_eq!(&rsp.dmem[16..32], &ram[0..16], "wrapped 0x0000_0000..0x0000_0010 reads RAM");
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x0000_0010));

        // 6. 24-bit SP_DRAM_ADDR wraparound on ToDram write: drops 0x00FF_FFF0..0x0100_0000,
        //    writes wrapped 0x0000_0000..0x0000_0010, and reports exact in-RAM `dram_written`.
        ram[0..32].fill(0x33);
        rsp.dmem[0..16].fill(0x77);
        rsp.dmem[16..32].fill(0x88);
        rsp.write_reg(SP_MEM_ADDR, 0x0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x00FF_FFF0, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_WR_LEN, 31, ram.len(), &mut mi).unwrap();
        let mut written = None;
        while rsp.dma_remaining() > 0 {
            written = rsp.tick(&mut ram, &mut mi).unwrap().dram_written.or(written);
        }
        assert_eq!(written, Some((0, 16)));
        assert_eq!(&ram[0..16], &[0x88; 16]);
        assert_eq!(&ram[16..32], &[0x33; 16]);
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x0000_0010));

        // 7. Queued OOB DMA behind an active OOB DMA completes and round-trips cleanly.
        rsp.imem[0..16].fill(0xDD);
        rsp.dmem[0..16].fill(0xEE);
        rsp.write_reg(SP_MEM_ADDR, 0x1000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x0080_2000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 15, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_MEM_ADDR, 0x0000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x0080_4000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 15, ram.len(), &mut mi).unwrap();
        assert_eq!(rsp.peek_reg(SP_DMA_FULL), Some(1));
        assert_eq!(Rsp::from_bytes(&rsp.to_bytes(), ram.len()), Some(rsp.clone()));
        while rsp.dma_remaining() > 0 {
            assert_eq!(rsp.tick(&mut ram, &mut mi).unwrap().dram_written, None);
        }
        assert_eq!(&rsp.imem[0..16], &[0u8; 16]);
        assert_eq!(&rsp.dmem[0..16], &[0u8; 16]);
    }

    /// CPU-side DMASPRD with no waiting.
    fn cpu_dma(rsp: &mut Rsp, mem: u32, dram: u32, reg: u32, len_reg: u32, ram_len: usize) -> Result<(), ()> {
        let mut mi = 0;
        rsp.write_reg(SP_MEM_ADDR, mem, ram_len, &mut mi)?;
        rsp.write_reg(SP_DRAM_ADDR, dram, ram_len, &mut mi)?;
        rsp.write_reg(len_reg, reg, ram_len, &mut mi)
    }
    fn busy_full(rsp: &Rsp) -> (u32, u32, u32) {
        let st = rsp.peek_reg(SP_STATUS).unwrap() & (DMA_BUSY | DMA_FULL);
        (st, rsp.peek_reg(SP_DMA_BUSY).unwrap(), rsp.peek_reg(SP_DMA_FULL).unwrap())
    }

    #[test]
    fn address_writes_go_to_the_latch_and_reads_show_the_current_transfer() {
        let mut ram: Vec<u8> = (0..0x400).map(|x| x as u8).collect();
        let mut rsp = Rsp::new();
        let mut mi = 0;
        // Idle: a written address is pending until a length write starts it.
        rsp.write_reg(SP_MEM_ADDR, 0x0123_4567, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0xFFFF_FFFF, ram.len(), &mut mi).unwrap();
        assert_eq!((rsp.latch_mem_addr, rsp.latch_dram_addr), (0x0560, 0x00FF_FFF8));
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0));
        cpu_dma(&mut rsp, 0x10, 0x200, 15, SP_RD_LEN, ram.len()).unwrap();
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x10), "visible once the transfer starts");
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x200));
        assert_eq!(busy_full(&rsp), (DMA_BUSY, 1, 0));
        run(&mut rsp, &mut ram, &mut mi);
        assert_eq!(&rsp.dmem[0x10..0x20], &ram[0x200..0x210]);
        // Completion advances the readable registers, not the latch.
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x20));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x210));
        assert_eq!((rsp.latch_mem_addr, rsp.latch_dram_addr), (0x10, 0x200));
        // So a bare length write repeats the latched start (ares behaviour).
        rsp.dmem[0x10..0x20].fill(0);
        rsp.write_reg(SP_RD_LEN, 15, ram.len(), &mut mi).unwrap();
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x10));
        run(&mut rsp, &mut ram, &mut mi);
        assert_eq!(&rsp.dmem[0x10..0x20], &ram[0x200..0x210]);
        assert!(rsp.dmem[0x20..0x30].iter().all(|b| *b == 0));
    }

    #[test]
    fn second_transfer_queues_behind_the_first_and_starts_when_it_lands() {
        let mut ram: Vec<u8> = (0..0x800).map(|x| (x * 7) as u8).collect();
        let len = ram.len();
        let mut rsp = Rsp::new();
        rsp.imem[0x100..0x110].copy_from_slice(&[0xA5; 16]);
        rsp.imem[0x110..0x120].copy_from_slice(&[0x5A; 16]);
        let mut mi = 0;
        // A: 64 bytes RDRAM 0x100 -> DMEM 0x40 (9 ticks).
        cpu_dma(&mut rsp, 0x40, 0x100, 63, SP_RD_LEN, len).unwrap();
        assert_eq!(rsp.dma_remaining(), 9);
        rsp.tick(&mut ram, &mut mi).unwrap();
        // B: IMEM 0x100 -> RDRAM 0x600, two 16-byte rows with skip 16 (5 ticks).
        let b_reg = 15 | 1 << 12 | 16 << 20;
        cpu_dma(&mut rsp, 0x1100, 0x600, b_reg, SP_WR_LEN, len).unwrap();
        assert_eq!(busy_full(&rsp), (DMA_BUSY | DMA_FULL, 1, 1));
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x40), "reads still show A");
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x100));
        assert_eq!(rsp.peek_reg(SP_RD_LEN), Some(63));
        assert_eq!(rsp.peek_reg(SP_WR_LEN), Some(63));
        // A third transfer is refused, and so is retargeting the queued one.
        let full = rsp.clone();
        assert_eq!(cpu_dma(&mut rsp, 0x800, 0x300, 7, SP_RD_LEN, len), Err(()));
        assert_eq!(rsp, full);
        // A lands; B takes over on the same tick.
        let mut ticks = 1;
        loop {
            let out = rsp.tick(&mut ram, &mut mi).unwrap();
            ticks += 1;
            if rsp.pending_dir == DmaDir::Idle {
                assert_eq!(out.dram_written, None, "A wrote only DMEM");
                break;
            }
            assert_eq!(busy_full(&rsp), (DMA_BUSY | DMA_FULL, 1, 1));
        }
        assert_eq!(ticks, 9);
        assert_eq!(&rsp.dmem[0x40..0x80], &ram[0x100..0x140]);
        assert_eq!(busy_full(&rsp), (DMA_BUSY, 1, 0));
        assert_eq!(rsp.dma_remaining(), 5);
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x1100));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x600));
        assert_eq!(rsp.peek_reg(SP_WR_LEN), Some(b_reg));
        assert_eq!(ram[0x600], (0x600 * 7) as u8, "B has not landed yet");
        assert_eq!((rsp.pending_dir, rsp.pending_len), (DmaDir::Idle, 0));
        // B lands.
        let mut written = None;
        while rsp.dma_remaining() > 0 {
            written = rsp.tick(&mut ram, &mut mi).unwrap().dram_written.or(written);
        }
        assert_eq!(written, Some((0x600, 0x600 + 48)));
        assert_eq!(&ram[0x600..0x610], &[0xA5; 16]);
        assert_eq!(&ram[0x620..0x630], &[0x5A; 16]);
        assert!(ram[0x610..0x620].iter().enumerate().all(|(i, b)| *b == ((0x610 + i) * 7) as u8));
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x1120));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x640));
        assert_eq!(rsp.peek_reg(SP_RD_LEN), Some(16 << 20 | 0xFF8));
        assert_eq!(busy_full(&rsp), (0, 0, 0));
        assert_eq!(mi, 0);
    }

    /// Microcode that starts one DMA and queues the next without waiting
    /// (the overlay pattern), records DMA_FULL, waits on c6, then breaks.
    fn queueing_rsp(ram: &mut [u8]) -> Rsp {
        let code = [
            ori(T0, R0, 0x100),  // 0: DMEM 0x100
            ori(T1, R0, 0x400),  // 4: RDRAM 0x400
            ori(T2, R0, 0x1FF),  // 8: 512 bytes
            mtc0(T0, 0),         // 12
            mtc0(T1, 1),         // 16
            mtc0(T2, 2),         // 20: start A (RDRAM -> DMEM)
            ori(T0, R0, 0x800),  // 24: DMEM 0x800
            ori(T1, R0, 0x1000), // 28: RDRAM 0x1000
            ori(T2, R0, 0x100F), // 32: two 16-byte rows, skip 0
            NOP,                 // 36
            NOP,                 // 40
            mtc0(T0, 0),         // 44
            mtc0(T1, 1),         // 48
            mtc0(T2, 3),         // 52: queue B (DMEM -> RDRAM)
            mfc0(A0, 5),         // 56: DMA_FULL
            mfc0(A1, 4),         // 60: SP_STATUS
            mfc0(A2, 0),         // 64: SP_MEM_ADDR (still A)
            mfc0(T4, 6),         // 68: wait for DMA_BUSY to clear
            bne(T4, R0, -2),     // 72
            NOP,                 // 76
            BREAK,               // 80
            NOP,
        ];
        let mut rsp = boot(&code);
        rsp.dmem[0x800..0x820].copy_from_slice(&[0xC3; 32]);
        for (k, b) in ram[0x400..0x600].iter_mut().enumerate() {
            *b = k as u8 ^ 0x3C;
        }
        rsp
    }

    #[test]
    fn microcode_queues_a_second_dma_while_the_first_runs() {
        let mut ram = vec![0u8; 0x2000];
        let mut rsp = queueing_rsp(&mut ram);
        let mut mi = 0;
        run(&mut rsp, &mut ram, &mut mi);
        assert_eq!(rsp.gpr[A0 as usize], 1, "MFC0 c5 saw the queued transfer");
        assert_eq!(rsp.gpr[A1 as usize] & (DMA_BUSY | DMA_FULL), DMA_BUSY | DMA_FULL);
        assert_eq!(rsp.gpr[A2 as usize], 0x100);
        assert_eq!(&rsp.dmem[0x100..0x300], &ram[0x400..0x600]);
        assert_eq!(&ram[0x1000..0x1020], &[0xC3; 32]);
        assert!(ram[0x1020..].iter().all(|b| *b == 0));
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0x820));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some(0x1020));
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT | BROKE));
    }

    #[test]
    fn checkpoint_with_a_queued_dma_resumes_identically() {
        let mut ram = vec![0u8; 0x2000];
        let mut rsp = queueing_rsp(&mut ram);
        let mut mi = 0;
        while rsp.pending_dir == DmaDir::Idle {
            rsp.tick(&mut ram, &mut mi).unwrap();
        }
        for _ in 0..10 {
            rsp.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(rsp.pending_dir, DmaDir::ToDram);
        let bytes = rsp.to_bytes();
        assert_eq!(bytes.len(), STATE_BYTES);
        let mut copy = Rsp::from_bytes(&bytes, ram.len()).unwrap();
        assert_eq!(copy, rsp);
        assert_eq!(copy.hash_into(1), rsp.hash_into(1));
        let mut ram2 = ram.clone();
        run(&mut rsp, &mut ram, &mut mi);
        let mut mi2 = 0;
        run(&mut copy, &mut ram2, &mut mi2);
        assert_eq!(copy, rsp);
        assert!(ram == ram2);
        assert_eq!(&ram2[0x1000..0x1020], &[0xC3; 32]);

        // The queue is part of the hash.
        let mut other = Rsp::from_bytes(&bytes, 0x2000).unwrap();
        other.pending_len ^= 8;
        assert_ne!(other.hash_into(1), Rsp::from_bytes(&bytes, 0x2000).unwrap().hash_into(1));

        // Corrupt queue words are refused.
        let q = LEGACY_STATE_BYTES / 4;
        let word = |i: usize, v: u32| {
            let mut b = bytes.clone();
            b[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
            b
        };
        for (i, v) in [
            (q, 0x2000),          // latch_mem_addr bits
            (q + 1, 0x0100_0000), // latch_dram_addr bits
            (q + 2, 0x900),       // queued from somewhere other than the latch
            (q + 3, 0x1008),
            (q + 4, 0x0070_000F), // pending skip low bits
            (q + 5, 0),           // idle queue with leftover fields
            (q + 5, 3),           // unknown direction
        ] {
            assert!(Rsp::from_bytes(&word(i, v), 0x2000).is_none(), "word {i} = {v:#x}");
        }
        // A queued DMA whose range extends past installed RAM is valid hardware state.
        assert!(Rsp::from_bytes(&bytes, 0x1010).is_some());
        // Queued with nothing active (the same queue behind a transfer loads).
        let mut idle = rsp.clone();
        idle.pending_mem_addr = idle.latch_mem_addr;
        idle.pending_dram_addr = idle.latch_dram_addr;
        idle.pending_len = 7;
        idle.pending_dir = DmaDir::ToRsp;
        assert!(Rsp::from_bytes(&idle.to_bytes(), 0x2000).is_none());
        idle.dma_len = 7;
        idle.dma_dir = DmaDir::ToRsp;
        idle.dma_remaining = 2;
        assert_eq!(Rsp::from_bytes(&idle.to_bytes(), 0x2000), Some(idle));
        // An empty queue must be all zero.
        let mut stale = Rsp::new();
        stale.pending_len = 7;
        assert!(Rsp::from_bytes(&stale.to_bytes(), 0x2000).is_none());
    }

    #[test]
    fn legacy_checkpoints_load_with_the_latch_on_the_current_addresses() {
        let mut rsp = Rsp::new();
        rsp.mem_addr = 0x1040;
        rsp.dram_addr = 0x100;
        rsp.dma_len = 7;
        rsp.dma_dir = DmaDir::ToRsp;
        rsp.dma_remaining = 2;
        let legacy = &rsp.to_bytes()[..LEGACY_STATE_BYTES];
        let back = Rsp::from_bytes(legacy, 0x200).unwrap();
        assert_eq!((back.latch_mem_addr, back.latch_dram_addr), (0x1040, 0x100));
        assert_eq!(back.pending_dir, DmaDir::Idle);
        assert_eq!(back.to_bytes().len(), STATE_BYTES);
        assert!(Rsp::from_bytes(&legacy[..LEGACY_STATE_BYTES - 4], 0x200).is_none());
    }

    // ---- Status, interrupts, semaphore ----

    #[test]
    fn status_pairs_apply_together_and_conflicts_refuse() {
        let mut rsp = Rsp::new();
        let mut mi = 0;
        for bad in [CLR_HALT | SET_HALT, CLR_INTR | SET_INTR, clr_sig(7) | set_sig(7)] {
            let before = rsp.clone();
            assert_eq!(rsp.write_reg(SP_STATUS, bad | SET_SSTEP, 0, &mut mi), Err(()));
            assert_eq!(rsp, before);
        }
        // Upper reserved bits (25..31) are ignored on hardware (e.g. libdragon rspq command tags).
        rsp.write_reg(SP_STATUS, (1 << 27) | (1 << 31) | SET_INTR | set_sig(2), 0, &mut mi).unwrap();
        assert_eq!(mi, MI_SP);
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT | SIG2));
        rsp.write_reg(SP_STATUS, CLR_INTR | clr_sig(2), 0, &mut mi).unwrap();
        assert_eq!(mi, 0);
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT));
        rsp.write_reg(SP_STATUS, SET_INTR | SET_SSTEP | SET_INTBREAK | set_sig(0) | set_sig(7), 0, &mut mi).unwrap();
        assert_eq!(mi, MI_SP);
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT | SINGLE_STEP | INT_ON_BREAK | SIG0 | SIG7));
        rsp.write_reg(SP_STATUS, CLR_INTR | CLR_HALT | clr_sig(0) | set_sig(3), 0, &mut mi).unwrap();
        assert_eq!(mi, 0);
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(SINGLE_STEP | INT_ON_BREAK | SIG3 | SIG7));
    }

    #[test]
    fn break_halts_and_interrupts_only_when_asked() {
        let mut ram = [];
        for (int_on_break, want) in [(false, 0), (true, MI_SP)] {
            let mut rsp = boot(&[ori(T0, R0, 5), BREAK, ori(T1, R0, 6)]);
            let mut mi = 0;
            if int_on_break {
                rsp.write_reg(SP_STATUS, SET_INTBREAK, 0, &mut mi).unwrap();
            }
            assert!(!rsp.tick(&mut ram, &mut mi).unwrap().mi_changed);
            assert_eq!(rsp.tick(&mut ram, &mut mi).unwrap().mi_changed, int_on_break);
            assert_eq!(mi, want);
            assert_eq!(rsp.peek_reg(SP_STATUS).unwrap() & (HALT | BROKE), HALT | BROKE);
            assert_eq!((rsp.gpr[8], rsp.gpr[9], rsp.pc), (5, 0, 8));
            rsp.tick(&mut ram, &mut mi).unwrap();
            assert_eq!(rsp.gpr[9], 0, "halted after BREAK");
        }
    }

    #[test]
    fn single_step_runs_one_instruction_per_release() {
        let mut rsp = boot(&[ori(T0, R0, 1), ori(T1, R0, 2), BREAK]);
        let mut mi = 0;
        rsp.status |= SINGLE_STEP;
        rsp.tick(&mut [], &mut mi).unwrap();
        assert!(rsp.halted());
        assert_eq!((rsp.gpr[8], rsp.gpr[9]), (1, 0));
        rsp.tick(&mut [], &mut mi).unwrap();
        assert_eq!(rsp.gpr[9], 0);
        rsp.write_reg(SP_STATUS, CLR_HALT, 0, &mut mi).unwrap();
        rsp.tick(&mut [], &mut mi).unwrap();
        assert_eq!((rsp.gpr[9], rsp.halted()), (2, true));
    }

    #[test]
    fn semaphore_is_test_and_set_and_peek_is_pure() {
        let mut rsp = Rsp::new();
        let mut mi = 0;
        assert_eq!(rsp.peek_reg(SP_SEMAPHORE), Some(0));
        assert_eq!(rsp.peek_reg(SP_SEMAPHORE), Some(0));
        assert_eq!(rsp.read_reg(SP_SEMAPHORE), Some(0));
        assert_eq!(rsp.read_reg(SP_SEMAPHORE), Some(1));
        rsp.write_reg(SP_SEMAPHORE, 0x1234, 0, &mut mi).unwrap();
        assert_eq!(rsp.peek_reg(SP_SEMAPHORE), Some(0));
        // The RSP side takes it too, then the CPU sees it held.
        let mut rsp = boot(&[mfc0(T0, 7), mfc0(T1, 7), BREAK]);
        run(&mut rsp, &mut [], &mut mi);
        assert_eq!((rsp.gpr[8], rsp.gpr[9]), (0, 1));
        assert_eq!(rsp.read_reg(SP_SEMAPHORE), Some(1));
        assert_eq!(rsp.read_reg(0x0404_0020), None);
        assert_eq!(rsp.read_reg(SP_BASE + 2), None);
    }

    #[test]
    fn pc_write_needs_a_halted_rsp() {
        let mut rsp = boot(&[BREAK]);
        let mut mi = 0;
        assert_eq!(rsp.write_reg(SP_PC, 0x40, 0, &mut mi), Err(()));
        rsp.tick(&mut [], &mut mi).unwrap();
        rsp.write_reg(SP_PC, 0x0400_1043, 0, &mut mi).unwrap();
        assert_eq!((rsp.pc, rsp.next_pc, rsp.peek_reg(SP_PC)), (0x40, 0x44, Some(0x40)));
    }

    #[test]
    fn cpu_memory_access_sizes() {
        let mut rsp = Rsp::new();
        rsp.write_mem(DMEM_BASE + 8, 8, 0x0102_0304_0506_0708).unwrap();
        rsp.write_mem(IMEM_BASE + 0xFFC, 4, 0xAABB_CCDD).unwrap();
        assert_eq!(rsp.read_mem(DMEM_BASE + 8, 8), Some(0x0102_0304_0506_0708));
        assert_eq!(rsp.read_mem(DMEM_BASE + 0xA, 2), Some(0x0304));
        assert_eq!(rsp.read_mem(DMEM_BASE + 0xF, 1), Some(0x08));
        assert_eq!(rsp.read_mem(IMEM_BASE + 0xFFC, 4), Some(0xAABB_CCDD));
        assert_eq!(rsp.read_mem(DMEM_BASE + 2, 4), None);
        assert_eq!(rsp.read_mem(MEM_END, 4), None);
        assert_eq!(rsp.read_mem(DMEM_BASE, 3), None);
        assert_eq!(rsp.write_mem(DMEM_BASE, 1, 0), Err(()));
        assert_eq!(rsp.write_mem(DMEM_BASE, 2, 0), Err(()));
        assert_eq!(rsp.write_mem(MEM_END - 4 + 4, 4, 0), Err(()));
    }

    // ---- Scalar unit ----

    #[test]
    fn delay_slots_links_and_jumps() {
        let mut rsp = boot(&[
            ori(T0, R0, 1),
            beq(R0, R0, 2), // to 16
            ori(T1, R0, 2), // delay slot runs
            ori(T2, R0, 3), // skipped
            3 << 26 | 32 >> 2, // jal 32
            ori(T3, R0, 4),
            BREAK, // 24
            NOP,
            r(0x08, RA, 0, 0, 0), // 32: jr ra
            ori(T4, R0, 5),
        ]);
        let mut mi = 0;
        run(&mut rsp, &mut [], &mut mi);
        assert_eq!(&rsp.gpr[8..13], &[1, 2, 0, 4, 5]);
        assert_eq!((rsp.gpr[31], rsp.pc), (24, 28));
    }

    #[test]
    fn regimm_links_and_imem_wraps() {
        let mut rsp = Rsp::new();
        let mut code = vec![NOP; 1024];
        code[1023] = i(1, R0, 0x11, 2); // 0xFFC: bgezal r0, +2 → 0x008, link 0x004
        code[0] = ori(T0, R0, 7); // delay slot after the wrap
        code[1] = ori(T1, R0, 8); // skipped
        code[2] = i(1, T2, 0x10, 1); // bltzal t2 (=0): not taken, still links
        code[3] = NOP;
        code[4] = BREAK;
        load(&mut rsp, &code);
        let mut mi = 0;
        rsp.write_reg(SP_PC, 0xFFC, 0, &mut mi).unwrap();
        rsp.write_reg(SP_STATUS, CLR_HALT, 0, &mut mi).unwrap();
        run(&mut rsp, &mut [], &mut mi);
        assert_eq!((rsp.gpr[8], rsp.gpr[9]), (7, 0));
        assert_eq!(rsp.gpr[31], 0x010, "BLTZAL links even when not taken");
    }

    #[test]
    fn add_sub_never_trap_and_alu_matches_mips() {
        let mut rsp = boot(&[
            lui(T0, 0x7FFF),
            ori(T0, T0, 0xFFFF),
            addi(T1, T0, 1),
            r(0x20, T1, T1, T2, 0), // add t2 = 0x8000_0000 * 2 → 0
            r(0x22, R0, T0, T3, 0), // sub t3 = -0x7FFF_FFFF
            r(0x2A, T3, T0, T4, 0), // slt t4 = 1
            r(0x2B, T3, T0, 13, 0), // sltu → 0
            i(0x0B, R0, 14, -1),    // sltiu: 0 < 0xFFFF_FFFF → 1
            r(0x03, 0, T1, 15, 4),  // sra
            r(0x02, 0, T1, 16, 4),  // srl
            ori(17, R0, 36),
            r(0x04, 17, T0, 18, 0), // sllv by 36 & 31 = 4
            r(0x27, T0, R0, 19, 0), // nor
            r(0x20, T0, T0, R0, 0), // writes to r0 vanish
            BREAK,
        ]);
        run(&mut rsp, &mut [], &mut 0);
        assert_eq!(rsp.gpr[9], 0x8000_0000);
        assert_eq!(rsp.gpr[10], 0);
        assert_eq!(rsp.gpr[11], 0x8000_0001);
        assert_eq!((rsp.gpr[12], rsp.gpr[13], rsp.gpr[14]), (1, 0, 1));
        assert_eq!((rsp.gpr[15], rsp.gpr[16]), (0xF800_0000, 0x0800_0000));
        assert_eq!((rsp.gpr[18], rsp.gpr[19], rsp.gpr[0]), (0xFFFF_FFF0, 0x8000_0000, 0));
    }

    #[test]
    fn krom_rspcpuadd_kernels() {
        // RSPCPUADD.asm: lw t0,0; lw t1,4; add t0,t1; sw t0,0; break.
        let words: [i32; 7] = [0, 123456789, 123456, 123451234, -123451234, -123456, -123456789];
        let add_checks = [0x075BCD15u32, 0x075DAF55, 0x075D99A2, 0, 0xF8A2665E, 0xF8A250AB];
        for (k, want) in add_checks.iter().enumerate() {
            let mut rsp = boot(&[ori(A0, R0, 0), lw(T0, 0, A0), lw(T1, 4, A0), r(0x20, T0, T1, T0, 0), sw(T0, 0, A0), BREAK]);
            rsp.write_mem(DMEM_BASE, 4, words[k] as u32 as u64).unwrap();
            rsp.write_mem(DMEM_BASE + 4, 4, words[k + 1] as u32 as u64).unwrap();
            run(&mut rsp, &mut [], &mut 0);
            assert_eq!(rsp.read_mem(DMEM_BASE, 4), Some(*want as u64), "ADD {k}");
        }
        // The ADDI kernels: lw t0,0; addi t0,imm; sw t0,0.
        for (word, imm, want) in [
            (0, 12345, 0x00003039u32),
            (123456789, 1234, 0x075BD1E7),
            (123456, 12341, 0x00021275),
            (-123451234, -1234, 0xF8A443CC),
            (-123456, -12345, 0xFFFDED87),
            (0, -12345, 0xFFFFCFC7),
        ] {
            let mut rsp = boot(&[ori(A0, R0, 0), lw(T0, 0, A0), addi(T0, T0, imm), sw(T0, 0, A0), BREAK]);
            rsp.write_mem(DMEM_BASE, 4, word as u32 as u64).unwrap();
            run(&mut rsp, &mut [], &mut 0);
            assert_eq!(rsp.read_mem(DMEM_BASE, 4), Some(want as u64));
        }
    }

    #[test]
    fn scalar_loads_and_stores_are_bytewise_and_wrap_dmem() {
        let mut rsp = boot(&[
            ori(A0, R0, 0xFFE),
            lw(T0, 0, A0),
            i(0x21, A0, T1, 1), // lh 0xFFF: bytes FFF, 000
            i(0x25, A0, T2, 1), // lhu
            i(0x20, A0, T3, 1), // lb 0xFFF
            i(0x24, A0, T4, 1), // lbu
            sw(T0, 0x13, A0),   // 0x1011 → 0x011, unaligned
            i(0x29, A0, T0, 3), // sh 0x1001 → 0x001
            BREAK,
        ]);
        rsp.dmem[0xFFE] = 0x81;
        rsp.dmem[0xFFF] = 0x92;
        rsp.dmem[0] = 0xA3;
        rsp.dmem[1] = 0xB4;
        run(&mut rsp, &mut [], &mut 0);
        assert_eq!(rsp.gpr[8], 0x8192_A3B4);
        assert_eq!((rsp.gpr[9], rsp.gpr[10]), (0xFFFF_92A3, 0x92A3));
        assert_eq!((rsp.gpr[11], rsp.gpr[12]), (0xFFFF_FF92, 0x92));
        assert_eq!(&rsp.dmem[0x11..0x15], &[0x81, 0x92, 0xA3, 0xB4]);
        assert_eq!(&rsp.dmem[1..3], &[0xA3, 0xB4]);
    }

    #[test]
    fn unsupported_instructions_fault_before_any_change() {
        for instr in [
            0x0000_0018,             // MULT
            0x0000_000C,             // SYSCALL
            i(0x37, 0, T0, 0),       // LD
            mfc0(T0, 8),             // DP CP0
            mtc0(T0, 9),
            lv(12, 1, 0, 0, 0),      // reserved LWC2 op 12
            sv(12, 1, 0, 0, 0),      // reserved SWC2 op 12
            vop(0x02, 1, 2, 3, 0),   // VRNDP
            vop(0x03, 1, 2, 3, 0),   // VMULQ
            cop2(2, T0, 3, 0),       // CFC2 $3
            i(1, T0, 2, 0),          // REGIMM BLTZL
        ] {
            let mut rsp = Rsp::new();
            rsp.gpr[8] = 0x1234;
            rsp.vpr[2] = [9; 8];
            load(&mut rsp, &[instr]);
            let mut before = rsp.clone();
            before.status &= !HALT;
            before.status |= SINGLE_STEP;
            assert_eq!(exec(&mut rsp, instr), Err(RspFault::Unimplemented { pc: 0, instr }));
            assert_eq!(rsp.gpr, before.gpr);
            assert_eq!(rsp.vpr, before.vpr);
            assert_eq!((rsp.pc, rsp.next_pc), (0, 4), "{instr:08x}");
        }
        // A refused MTC0 names the register and value.
        let mut rsp = Rsp::new();
        rsp.gpr[8] = CLR_HALT | SET_HALT;
        assert_eq!(
            exec(&mut rsp, mtc0(T0, 4)),
            Err(RspFault::BadRegisterWrite { pc: 0, reg: 4, value: 3 })
        );
    }

    // ---- Vector unit ----

    #[test]
    fn element_broadcasts() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 3, [10, 11, 12, 13, 14, 15, 16, 17]);
        for (e, want) in [
            (0, [10, 11, 12, 13, 14, 15, 16, 17]),
            (1, [10, 11, 12, 13, 14, 15, 16, 17]),
            (2, [10, 10, 12, 12, 14, 14, 16, 16]),
            (3, [11, 11, 13, 13, 15, 15, 17, 17]),
            (4, [10, 10, 10, 10, 14, 14, 14, 14]),
            (7, [13, 13, 13, 13, 17, 17, 17, 17]),
            (13, [15; 8]),
        ] {
            exec(&mut rsp, vop(0x2A, 4, 0, 3, e)).unwrap(); // vor v4, v0, v3[e]
            assert_eq!(rsp.vpr[4], want, "e={e}");
            assert_eq!(rsp.acc_lo, want);
        }
    }

    #[test]
    fn vsubc_wraps_and_sets_borrow_and_not_equal() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 1, [0, 1, 0x1111, 0xFFFF, 0x8000, 5, 0x1110, 0x1112]);
        set_v(&mut rsp, 2, [0x1111; 8]);
        exec(&mut rsp, vop(0x15, 3, 1, 2, 0)).unwrap();
        let want = [0xEEEF, 0xEEF0, 0, 0xEEEE, 0x6EEF, 0xEEF4, 0xFFFF, 1];
        assert_eq!(rsp.vpr[3], want);
        assert_eq!(rsp.acc_lo, want);
        assert_eq!(rsp.vco, 0xFB63);
        // VADDC: carry out, no not-equal half.
        exec(&mut rsp, vop(0x14, 4, 1, 2, 0)).unwrap();
        assert_eq!(rsp.vpr[4][3], 0x1110);
        assert_eq!(rsp.vco, 1 << 3);
    }

    #[test]
    fn vadd_vsub_consume_carry_clamp_vd_and_wrap_acc() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 1, [0x7FFF, 0x8000, 5, -3, 0, 0, 0, 0]);
        set_v(&mut rsp, 2, [1, 1, 5, 4, 0, 0, 0, 0]);
        rsp.gpr[8] = 0x00FF;
        exec(&mut rsp, cop2(6, T0, 0, 0)).unwrap(); // ctc2 t0, vco
        exec(&mut rsp, vop(0x10, 3, 1, 2, 0)).unwrap();
        assert_eq!(rsp.vpr[3][..4], [0x7FFF, 0x8002, 11, 2]);
        assert_eq!(rsp.acc_lo[0], 0x8001);
        assert_eq!(rsp.vco, 0);
        exec(&mut rsp, vop(0x11, 3, 1, 2, 0)).unwrap();
        assert_eq!(rsp.vpr[3][..4], [0x7FFE, 0x8000, 0, 0xFFF9]);
        assert_eq!(rsp.acc_lo[1], 0x7FFF, "unclamped low accumulator");
        // VABS: sign of vs picks vt, -vt, or 0; -(-32768) clamps in vd only.
        set_v(&mut rsp, 1, [-1, -1, 0, 3, 0, 0, 0, 0]);
        set_v(&mut rsp, 2, [5, -32768, 9, -7, 0, 0, 0, 0]);
        exec(&mut rsp, vop(0x13, 3, 1, 2, 0)).unwrap();
        assert_eq!(rsp.vpr[3][..4], [0xFFFB, 0x7FFF, 0, 0xFFF9]);
        assert_eq!(rsp.acc_lo[1], 0x8000);
    }

    #[test]
    fn multiplies_round_saturate_and_accumulate() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 1, [0x4000, 0x8000, 0x8000, 0x7FFF, 0, 0, 0, 0]);
        set_v(&mut rsp, 2, [0x4000, 0x8000, 0x4000, 0x7FFF, 0, 0, 0, 0]);
        exec(&mut rsp, vop(0x00, 3, 1, 2, 0)).unwrap(); // VMULF
        assert_eq!(rsp.vpr[3][..4], [0x2000, 0x7FFF, 0xC000, 0x7FFE]);
        assert_eq!((rsp.acc_hi()[0], rsp.acc_md()[0], rsp.acc_lo[0]), (0, 0x2000, 0x8000));
        assert_eq!((rsp.acc_hi()[1], rsp.acc_md()[1], rsp.acc_lo[1]), (0, 0x8000, 0x8000));
        exec(&mut rsp, vop(0x08, 4, 1, 2, 0)).unwrap(); // VMACF, no rounding
        assert_eq!(rsp.vpr[4][0], 0x4000);
        assert_eq!(rsp.acc_lo[0], 0x8000);
        exec(&mut rsp, vop(0x01, 3, 1, 2, 0)).unwrap(); // VMULU
        assert_eq!(rsp.vpr[3][..4], [0x2000, 0xFFFF, 0, 0x7FFE]);
        // 16.16 × integer: 1.5 × 3 = 4.5 through VMUDN + VMADH.
        set_v(&mut rsp, 5, [0x8000; 8]); // fraction
        set_v(&mut rsp, 6, [1; 8]); // integer
        set_v(&mut rsp, 7, [3; 8]);
        exec(&mut rsp, vop(0x06, 8, 5, 7, 0)).unwrap();
        exec(&mut rsp, vop(0x0F, 9, 6, 7, 0)).unwrap();
        assert_eq!((rsp.vpr[9][0], rsp.acc_lo[0]), (4, 0x8000));
        // VMUDL / VMUDM / VMUDH and VMADN saturation.
        set_v(&mut rsp, 1, [0xFFFF; 8]);
        exec(&mut rsp, vop(0x04, 3, 1, 1, 0)).unwrap();
        assert_eq!((rsp.vpr[3][0], rsp.acc_md()[0]), (0xFFFE, 0));
        exec(&mut rsp, vop(0x05, 3, 1, 1, 0)).unwrap(); // -1 × 65535
        assert_eq!((rsp.vpr[3][0], rsp.acc_hi()[0], rsp.acc_lo[0]), (0xFFFF, 0xFFFF, 1));
        set_v(&mut rsp, 1, [0x7FFF; 8]);
        exec(&mut rsp, vop(0x07, 3, 1, 1, 0)).unwrap();
        assert_eq!((rsp.vpr[3][0], rsp.acc_hi()[0], rsp.acc_md()[0]), (0x7FFF, 0x3FFF, 1));
        exec(&mut rsp, vop(0x0E, 3, 1, 1, 0)).unwrap(); // VMADN: way past s16 → 0xFFFF
        assert_eq!(rsp.vpr[3][0], 0xFFFF);
        exec(&mut rsp, vop(0x1D, 10, 0, 0, 8)).unwrap(); // VSAR hi
        assert_eq!(rsp.vpr[10][0], rsp.acc_hi()[0]);
    }

    #[test]
    fn compares_select_and_set_vcc() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 1, [1, 2, 3, -1, 2, 0, 0, 0]);
        set_v(&mut rsp, 2, [2, 2, 2, 0, 2, 0, 0, 0]);
        rsp.vco = 1 << 4 | 1 << 12; // lane 4: carry and not-equal
        exec(&mut rsp, vop(0x20, 3, 1, 2, 0)).unwrap(); // VLT
        assert_eq!(rsp.vcc, 0b1_1001);
        assert_eq!(rsp.vpr[3][..5], [1, 2, 2, 0xFFFF, 2]);
        assert_eq!(rsp.vco, 0);
        exec(&mut rsp, vop(0x21, 3, 1, 2, 0)).unwrap(); // VEQ
        assert_eq!(rsp.vcc, 0b1111_0010);
        exec(&mut rsp, vop(0x22, 3, 1, 2, 0)).unwrap(); // VNE
        assert_eq!(rsp.vcc, 0b0000_1101);
        exec(&mut rsp, vop(0x23, 3, 1, 2, 0)).unwrap(); // VGE
        assert_eq!(rsp.vcc, 0b1111_0110);
        // VMRG follows VCC low and clears VCO.
        rsp.vcc = 0b0000_0001;
        rsp.vco = 0xFFFF;
        exec(&mut rsp, vop(0x27, 3, 1, 2, 0)).unwrap();
        assert_eq!(rsp.vpr[3][..2], [1, 2]);
        assert_eq!(rsp.vco, 0);
    }

    #[test]
    fn clip_compares_vch_then_vcl_and_vcr() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 1, [5, 5, -5, -3, 2, 0, 0, 0]);
        set_v(&mut rsp, 2, [3, -3, 4, 3, 7, 0, 0, 0]);
        exec(&mut rsp, vop(0x25, 3, 1, 2, 0)).unwrap(); // VCH
        assert_eq!(rsp.vpr[3], [3, 5, 0xFFFC, 0xFFFD, 2, 0, 0, 0]);
        assert_eq!((rsp.vcc, rsp.vco, rsp.vce), (0xE30C, 0x130E, 0x04));
        set_v(&mut rsp, 1, [100, 7, 1, 5, 11, 0x8000, 1, 0]);
        set_v(&mut rsp, 2, [200, 9, 0xFFFF, 3, 22, 0x7FFF, 2, 0]);
        exec(&mut rsp, vop(0x24, 3, 1, 2, 0)).unwrap(); // VCL
        assert_eq!(rsp.vpr[3], [200, 7, 1, 5, 11, 0x7FFF, 1, 0]);
        assert_eq!((rsp.vcc, rsp.vco, rsp.vce), (0xA304, 0, 0));
        set_v(&mut rsp, 1, [5, 5, -5, 2, 0, 0, 0, 0]);
        set_v(&mut rsp, 2, [3, -3, 4, 7, 0, 0, 0, 0]);
        rsp.vco = 0xFFFF;
        exec(&mut rsp, vop(0x26, 3, 1, 2, 0)).unwrap(); // VCR
        assert_eq!(rsp.vpr[3], [3, 5, 0xFFFB, 2, 0, 0, 0, 0]);
        assert_eq!((rsp.vcc, rsp.vco, rsp.vce), (0xF304, 0, 0));
    }

    #[test]
    fn logic_vmov_and_moves() {
        let mut rsp = Rsp::new();
        set_v(&mut rsp, 1, [0xF0F0; 8]);
        set_v(&mut rsp, 2, [0xFF00, 1, 2, 3, 4, 5, 6, 7]);
        for (f, want) in [(0x28, 0xF000), (0x29, 0x0FFF), (0x2A, 0xFFF0), (0x2B, 0x000F), (0x2C, 0x0FF0), (0x2D, 0xF00F)] {
            exec(&mut rsp, vop(f, 3, 1, 2, 0)).unwrap();
            assert_eq!(rsp.vpr[3][0], want, "{f:x}");
        }
        set_v(&mut rsp, 4, [0; 8]);
        exec(&mut rsp, vop(0x33, 4, 5, 2, 8 + 3)).unwrap(); // vmov v4[5], v2[3]
        assert_eq!(rsp.vpr[4], [0, 0, 0, 0, 0, 3, 0, 0]);
        assert_eq!(rsp.acc_lo, [3; 8]);
        // MTC2/MFC2 address bytes, wrapping at element 15.
        rsp.gpr[8] = 0xABCD;
        exec(&mut rsp, cop2(4, T0, 6, 15)).unwrap();
        assert_eq!((rsp.vpr[6][7], rsp.vpr[6][0]), (0x00AB, 0));
        exec(&mut rsp, cop2(4, T0, 6, 3)).unwrap();
        assert_eq!(rsp.vpr[6][1..3], [0x00AB, 0xCD00]);
        exec(&mut rsp, cop2(0, T1, 6, 3)).unwrap();
        assert_eq!(rsp.gpr[9], 0xFFFF_ABCD);
        exec(&mut rsp, cop2(0, T1, 6, 15)).unwrap();
        assert_eq!(rsp.gpr[9], 0xFFFF_AB00);
        rsp.vco = 0x8001;
        rsp.vce = 0x80;
        exec(&mut rsp, cop2(2, T1, 0, 0)).unwrap();
        assert_eq!(rsp.gpr[9], 0xFFFF_8001);
        exec(&mut rsp, cop2(2, T1, 2, 0)).unwrap();
        assert_eq!(rsp.gpr[9], 0x80);
        rsp.gpr[8] = 0x1_2345;
        exec(&mut rsp, cop2(6, T0, 2, 0)).unwrap();
        assert_eq!(rsp.vce, 0x45);
    }

    #[test]
    fn vector_loads_and_stores_follow_alignment_rules() {
        let mut rsp = Rsp::new();
        for (k, b) in rsp.dmem.iter_mut().enumerate() {
            *b = k as u8;
        }
        let pre = [0xAAAAu16; 8];
        rsp.vpr[2] = pre;
        rsp.gpr[8] = 0x13;
        exec(&mut rsp, lv(4, 2, 0, 0, T0)).unwrap(); // lqv: 0x13..0x20 only
        let bytes: Vec<u8> = (0..16).map(|i| rsp.vbyte(2, i)).collect();
        assert_eq!(&bytes[..13], &(0x13..0x20).collect::<Vec<u8>>()[..]);
        assert_eq!(&bytes[13..], &[0xAA; 3]);
        rsp.vpr[2] = pre;
        exec(&mut rsp, lv(5, 2, 0, 0, T0)).unwrap(); // lrv: 0x10..0x13 into bytes 13..16
        let bytes: Vec<u8> = (0..16).map(|i| rsp.vbyte(2, i)).collect();
        assert_eq!(&bytes[13..], &[0x10, 0x11, 0x12]);
        assert_eq!(&bytes[..13], &[0xAA; 13]);
        rsp.vpr[2] = pre;
        rsp.gpr[8] = 0x10;
        exec(&mut rsp, lv(4, 2, 4, 0, T0)).unwrap(); // lqv e=4 from an aligned address
        let bytes: Vec<u8> = (0..16).map(|i| rsp.vbyte(2, i)).collect();
        assert_eq!(&bytes[4..], &(0x10..0x1C).collect::<Vec<u8>>()[..]);
        // LDV wraps DMEM; LSV with e=15 stops at byte 15.
        rsp.vpr[2] = pre;
        rsp.gpr[8] = 0xFF8;
        exec(&mut rsp, lv(3, 2, 0, 1, T0)).unwrap(); // ldv offset 1×8 → 0x1000 → 0x000
        assert_eq!(rsp.vpr[2][..4], [0x0001, 0x0203, 0x0405, 0x0607]);
        rsp.gpr[8] = 0xFFC;
        exec(&mut rsp, lv(3, 2, 0, 0, T0)).unwrap();
        assert_eq!(rsp.vpr[2][..4], [0xFCFD, 0xFEFF, 0x0001, 0x0203]);
        rsp.vpr[2] = pre;
        exec(&mut rsp, lv(1, 2, 15, 0, R0)).unwrap();
        assert_eq!(rsp.vpr[2][7], 0xAA00);
        // Stores.
        set_v(&mut rsp, 1, [0x0001, 0x0203, 0x0405, 0x0607, 0x0809, 0x0A0B, 0x0C0D, 0x0E0F]);
        rsp.dmem[0x100..0x140].fill(0xEE);
        rsp.gpr[8] = 0x11A;
        exec(&mut rsp, sv(4, 1, 0, 0, T0)).unwrap(); // sqv: 6 bytes to the boundary
        assert_eq!(&rsp.dmem[0x118..0x122], &[0xEE, 0xEE, 0, 1, 2, 3, 4, 5, 0xEE, 0xEE]);
        rsp.gpr[8] = 0x120;
        exec(&mut rsp, sv(4, 1, 12, 0, T0)).unwrap(); // sqv e=12 wraps the element
        assert_eq!(&rsp.dmem[0x120..0x130], &[12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        rsp.gpr[8] = 0x133;
        exec(&mut rsp, sv(5, 1, 0, 0, T0)).unwrap(); // srv: the tail before 0x133
        assert_eq!(&rsp.dmem[0x130..0x134], &[13, 14, 15, 0xEE]);
        rsp.gpr[8] = 0xFFE;
        exec(&mut rsp, sv(2, 1, 14, 0, T0)).unwrap(); // slv: elements and DMEM both wrap
        assert_eq!((rsp.dmem[0xFFE], rsp.dmem[0xFFF], rsp.dmem[0], rsp.dmem[1]), (14, 15, 0, 1));
        exec(&mut rsp, sv(0, 1, 7, -2, T0)).unwrap(); // sbv offset -2
        assert_eq!(rsp.dmem[0xFFC], 7);
    }

    // ---- End-to-end kernels from krom's tests ----

    /// RSPDMAStride.asm: 32 rows of 128 bytes from DMEM into a 320-wide
    /// 32-bit framebuffer at (144, 104), skipping (320-32)*4 bytes per row.
    #[test]
    fn krom_rsp_dma_stride() {
        let mut ram = vec![0x55u8; 0x20_0000];
        for (k, b) in ram[0x1000..0x2000].iter_mut().enumerate() {
            *b = (k * 7 + k / 128) as u8;
        }
        let code = [
            lui(T0, 0x4801),
            ori(T0, T0, 0xF07F),
            ori(A0, R0, 0),
            lui(A1, 0x12),
            ori(A1, A1, 0x0A40),
            mtc0(A0, 0),
            mtc0(A1, 1),
            mtc0(T0, 3),
            BREAK,
            NOP,
        ];
        let mut rsp = Rsp::new();
        for (k, w) in code.iter().enumerate() {
            ram[0x3000 + 4 * k..0x3004 + 4 * k].copy_from_slice(&w.to_be_bytes());
        }
        cpu_dma_read(&mut rsp, 0x1000, 0x3000, 40, &mut ram);
        cpu_dma_read(&mut rsp, 0x0000, 0x1000, 4096, &mut ram);
        let mut mi = 0;
        rsp.write_reg(SP_PC, 0, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_STATUS, START, ram.len(), &mut mi).unwrap();
        let mut written = None;
        while rsp.is_active() {
            written = rsp.tick(&mut ram, &mut mi).unwrap().dram_written.or(written);
        }
        let base = 0x10_0000 + 1280 * 104 + 576;
        assert_eq!(written, Some((base, base + 31 * 1280 + 128)));
        for row in 0..32 {
            let at = base + row * 1280;
            assert_eq!(&ram[at..at + 128], &rsp.dmem[row * 128..row * 128 + 128], "row {row}");
            assert!(ram[at + 128..at + 1280].iter().all(|b| *b == 0x55), "gap after row {row}");
        }
        assert_eq!(rsp.peek_reg(SP_MEM_ADDR), Some(0));
        assert_eq!(rsp.peek_reg(SP_DRAM_ADDR), Some((base + 32 * 1280) as u32));
        assert_eq!(rsp.peek_reg(SP_WR_LEN), Some(0x480 << 20 | 0xFF8));
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT | BROKE));
        assert_eq!(mi, 0);
    }

    fn gradient_rsp(ram: &mut Vec<u8>) -> Rsp {
        // RSPGradient.asm, assembled by hand.
        let code = [
            lv(4, 1, 0, 0, R0),     // 0: lqv v1[e0],$00(r0)
            ori(T0, R0, 3840 - 16), // 4
            ori(T1, R0, 3839),      // 8
            ori(A1, R0, 16),        // 12: SP_DMEM+16
            lui(A2, 0x10),          // 16
            lui(A3, 0x14),          // 20: li a3,$14A100
            ori(A3, A3, 0xA100),    // 24
            r(0x25, R0, R0, A0, 0), // 28 LoopVRAM: move a0,r0
            lv(4, 0, 0, 1, A0),     // 32 LoopScanline: lqv v0[e0],$10(a0)
            vop(0x15, 0, 0, 1, 0),  // 36: vsubc v0,v1[e0]
            sv(4, 0, 0, 1, A0),     // 40: sqv v0[e0],$10(a0)
            bne(A0, T0, -4),        // 44
            addi(A0, A0, 16),       // 48
            mtc0(A1, 0),            // 52
            mtc0(A2, 1),            // 56
            mtc0(T1, 3),            // 60
            mfc0(T2, 4),            // 64 DMABusy
            andi(T2, T2, 0xC),      // 68
            bne(T2, R0, -3),        // 72
            NOP,                    // 76
            bne(A2, A3, -14),       // 80
            addi(A2, A2, 3840),     // 84
            BREAK,                  // 88
            NOP,
        ];
        ram[0x1000..0x1010].fill(0x11);
        ram[0x1010..0x1010 + 3840].fill(0xFF);
        for (k, w) in code.iter().enumerate() {
            ram[0x3000 + 4 * k..0x3004 + 4 * k].copy_from_slice(&w.to_be_bytes());
        }
        let mut rsp = Rsp::new();
        cpu_dma_read(&mut rsp, 0x1000, 0x3000, 4 * code.len() as u32, ram);
        cpu_dma_read(&mut rsp, 0x0000, 0x1000, 16 + 3840, ram);
        let mut mi = 0;
        rsp.write_reg(SP_PC, 0, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_STATUS, START, ram.len(), &mut mi).unwrap();
        rsp
    }

    fn check_gradient(ram: &[u8]) {
        for k in 0..80 {
            let want = 0xFFFFu16.wrapping_sub((k as u16 + 1).wrapping_mul(0x1111));
            let at = 0x10_0000 + k * 3840;
            assert!(
                ram[at..at + 3840].chunks_exact(2).all(|h| u16::from_be_bytes([h[0], h[1]]) == want),
                "band {k}"
            );
        }
        assert!(ram[0x10_0000 + 80 * 3840..].iter().all(|b| *b == 0));
    }

    /// RSPGradient.asm: 80 bands of 3 scanlines, each 0x1111 darker per lane
    /// (VSUBC wraps instead of clamping), each written by an RSP DMA that the
    /// microcode polls through MFC0 c4.
    #[test]
    fn krom_rsp_gradient() {
        let mut ram = vec![0u8; 0x20_0000];
        let mut rsp = gradient_rsp(&mut ram);
        let mut mi = 0;
        let mut polls_busy = 0;
        while rsp.is_active() {
            rsp.tick(&mut ram, &mut mi).unwrap();
            if rsp.pc == 68 && rsp.gpr[10] & DMA_BUSY != 0 {
                polls_busy += 1;
            }
        }
        check_gradient(&ram);
        assert!(polls_busy >= 80 * 100, "each DMA was observed busy ({polls_busy})");
        assert_eq!(rsp.gpr[6], 0x10_0000 + 80 * 3840);
        assert_eq!(rsp.peek_reg(SP_STATUS), Some(HALT | BROKE));
        // The last pass subtracted 0x1111 from 0x0000 (lane value after 79 passes + 1).
        assert_eq!(rsp.vpr[0][0], 0xFFFFu16.wrapping_sub(80u16.wrapping_mul(0x1111)));
    }

    #[test]
    fn checkpoint_mid_dma_resumes_identically() {
        let mut ram = vec![0u8; 0x20_0000];
        let mut rsp = gradient_rsp(&mut ram);
        let mut mi = 0;
        let mut ticks = 0;
        while !(rsp.dma_remaining() == 200 && ticks > 5000) {
            rsp.tick(&mut ram, &mut mi).unwrap();
            ticks += 1;
        }
        let bytes = rsp.to_bytes();
        assert_eq!(bytes.len(), STATE_BYTES);
        let mut copy = Rsp::from_bytes(&bytes, ram.len()).unwrap();
        assert_eq!(copy, rsp);
        assert_eq!(copy.hash_into(7), rsp.hash_into(7));
        assert_ne!(copy.hash_into(7), rsp.hash_into(8));
        let mut ram2 = ram.clone();
        run(&mut rsp, &mut ram, &mut mi);
        let mut mi2 = 0;
        run(&mut copy, &mut ram2, &mut mi2);
        assert_eq!(copy, rsp);
        assert!(ram == ram2);
        check_gradient(&ram2);
        let fresh = Rsp::new();
        assert_eq!(Rsp::from_bytes(&fresh.to_bytes(), 0), Some(fresh));
    }

    #[test]
    fn invalid_checkpoints_are_refused() {
        let mut rsp = Rsp::new();
        let mut mi = 0;
        rsp.write_reg(SP_DRAM_ADDR, 0x100, 0x200, &mut mi).unwrap();
        rsp.write_reg(SP_RD_LEN, 0x7F, 0x200, &mut mi).unwrap(); // 128 bytes, 17 steps
        let good = rsp.to_bytes();
        assert!(Rsp::from_bytes(&good, 0x200).is_some());
        assert!(Rsp::from_bytes(&good, 0x17F).is_some(), "in-flight DMA past RAM is valid hardware state");
        assert!(Rsp::from_bytes(&good[1..], 0x200).is_none());
        let word = |i: usize, v: u32| {
            let mut b = good.clone();
            b[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
            b
        };
        for (i, v) in [
            (0, 2),             // pc unaligned
            (0, 0x1000),        // pc out of IMEM
            (1, 0x1002),        // next_pc
            (2, HALT | DMA_BUSY), // derived status bit
            (2, 1 << 15),
            (3, 2),             // semaphore
            (4, 0x2000),        // mem_addr bits
            (5, 0x0100_0000),   // dram_addr bits
            (6, 0x0070_007F),   // skip low bits
            (7, 0),             // idle with a countdown
            (7, 3),             // unknown direction
            (8, 0),             // busy without a countdown
            (8, 18),            // longer than the transfer
            (9, 0x1_0000),      // vco
            (11, 0x100),        // vce
            (12, 1),            // gpr[0]
        ] {
            assert!(Rsp::from_bytes(&word(i, v), 0x200).is_none(), "word {i} = {v:#x}");
        }
        // Idle needs a length register the hardware can leave behind.
        let mut idle = Rsp::new().to_bytes();
        idle[24..28].copy_from_slice(&0x0000_1234u32.to_be_bytes());
        assert!(Rsp::from_bytes(&idle, 0x200).is_none());
        idle[24..28].copy_from_slice(&(0x480 << 20 | 0xFF8u32).to_be_bytes());
        assert!(Rsp::from_bytes(&idle, 0x200).is_some());
        // Invalid div_dp boolean at the end of the checkpoint is refused.
        let mut bad_dp = good.clone();
        bad_dp[LEGACY_STATE_BYTES - 4..LEGACY_STATE_BYTES].copy_from_slice(&2u32.to_be_bytes());
        assert!(Rsp::from_bytes(&bad_dp, 0x200).is_none());
    }

    #[test]
    fn ltv_and_stv_transpose_8x8_matrix() {
        let mut prog = vec![ori(A0, R0, 0), ori(A1, R0, 0x100)];
        for row in 0..8u32 {
            prog.push(lv(11, 0, row * 2, row as i32, A0));
        }
        for col in 0..8u32 {
            prog.push(sv(11, 0, col * 2, col as i32, A1));
        }
        prog.push(BREAK);
        let mut rsp = boot(&prog);
        for r in 0..8usize {
            for c in 0..8usize {
                let val = (((r + 1) << 8) | (c + 1)) as u16;
                let off = (r * 8 + c) * 2;
                rsp.dmem[off..off + 2].copy_from_slice(&val.to_be_bytes());
            }
        }
        let mut ram = vec![0u8; 64];
        let mut mi = 0;
        run(&mut rsp, &mut ram, &mut mi);
        // Hardware LTV stores element k of row r into vpr[(r + k) & 7][k] with memory byte
        // rotation by e = 2*r, so vpr[c][k] == mat[(c + 8 - k) & 7][c].
        for c in 0..8usize {
            for k in 0..8usize {
                let r = (c + 8 - k) & 7;
                let want = (((r + 1) << 8) | (c + 1)) as u16;
                assert_eq!(rsp.vpr[c][k], want, "vpr[{c}][{k}]");
            }
        }
        // STV with e = 2*row reads VR[(row + i) & 7][i] = mat[row][(row + i) & 7] (hardware quirk).
        for r in 0..8usize {
            for c in 0..8usize {
                let off = 0x100 + (r * 8 + c) * 2;
                let got = u16::from_be_bytes([rsp.dmem[off], rsp.dmem[off + 1]]);
                let want = (((r + 1) << 8) | (((r + c) & 7) + 1)) as u16;
                assert_eq!(got, want, "stv row {r} col {c}");
            }
        }
    }

    #[test]
    fn vrcp_and_vrsq_match_hardware_cases() {
        // Direct unit checks against CXD4 reference values.
        assert_eq!(rsp_div_calc(0, false, false), 0x7FFF_FFFF);
        assert_eq!(rsp_div_calc(-32768, false, false), -0x0001_0000);
        assert_eq!(rsp_div_calc(1, false, false), 0x7FFF_C000);
        assert_eq!(rsp_div_calc(2, false, false), 0x3FFF_E000);
        assert_eq!(rsp_div_calc(-1, false, false), !0x7FFF_C000);
        assert_eq!(rsp_div_calc(1, true, false), 0x7FFF_C000);
        assert_eq!(rsp_div_calc(4, true, false), 0x3FFF_E000);
        assert_eq!(rcp_rom(0), 0xFFFF);
        assert_eq!(rcp_rom(511), 0x0040);
        assert_eq!(rsq_rom(0), 0x6A09);
        assert_eq!(rsq_rom(1), 0xFFFF);
        assert_eq!(rsq_rom(2), 0x6955);
        assert_eq!(rsq_rom(3), 0xFF00);

        // Execute VRCP -> VRCPH -> VRCPL -> VRCPH sequence in the RSP vector unit.
        let mut rsp = boot(&[
            // Single-precision VRCP v2[0], v1[1] (input = 4 => 0x1FFF_F000 -> lo=0xF000, hi=0x1FFF)
            vop(0x30, 2, 0, 1, 1),
            // Read hi via VRCPH v2[1], v1[2] (also latches div_in high = 0x0001_0000, dp=true)
            vop(0x32, 2, 1, 1, 2),
            // Double-precision VRCPL v2[2], v1[0] (input = 0x0001_0000 = 65536 => 0x0000_FFFF)
            vop(0x31, 2, 2, 1, 0),
            // Read hi via VRCPH v2[3], v1[0]
            vop(0x32, 2, 3, 1, 0),
            BREAK,
        ]);
        rsp.vpr[1] = [0x0000, 0x0004, 0x0001, 0x0000, 0, 0, 0, 0];
        let mut ram = vec![0u8; 64];
        let mut mi = 0;
        run(&mut rsp, &mut ram, &mut mi);
        assert_eq!(rsp.vpr[2][0], 0xF000);
        assert_eq!(rsp.vpr[2][1], 0x1FFF);
        assert_eq!(rsp.vpr[2][2], 0x7FFF);
        assert_eq!(rsp.vpr[2][3], 0x0000);
    }

    #[test]
    fn packed_half_and_fourth_vector_loads_and_stores() {
        let mut rsp = boot(&[
            ori(A0, R0, 0x00),
            ori(A1, R0, 0x40),
            lv(6, 1, 0, 0, A0),  // LPV v1[0], 0(a0)
            lv(7, 2, 0, 1, A0),  // LUV v2[0], 8(a0) (offset scale = 8!)
            lv(8, 3, 0, 0, A0),  // LHV v3[0], 0(a0)
            lv(9, 4, 0, 0, A0),  // LFV v4[0], 0(a0) (bytes 0..8 -> lanes 0..3)
            lv(9, 4, 8, 0, A0),  // LFV v4[8], 0(a0) (bytes 8..16 -> lanes 4..7)
            sv(6, 1, 0, 0, A1),  // SPV v1[0], 0(a1) -> 0x40..0x48
            sv(7, 2, 0, 1, A1),  // SUV v2[0], 8(a1) -> 0x48..0x50
            sv(8, 3, 0, 1, A1),  // SHV v3[0], 16(a1) -> 0x50..0x60 even bytes
            sv(9, 4, 0, 2, A1),  // SFV v4[0], 32(a1) -> 0x60, 0x64, 0x68, 0x6C
            BREAK,
        ]);
        for i in 0..16usize {
            rsp.dmem[i] = (0x10 + i * 7) as u8;
        }
        let mut ram = vec![0u8; 64];
        let mut mi = 0;
        run(&mut rsp, &mut ram, &mut mi);

        // LPV loads bytes 0..8 into bits 15..8; LUV loads bytes 8..16 into bits 14..7.
        for i in 0..8usize {
            assert_eq!(rsp.vpr[1][i], u16::from(rsp.dmem[i]) << 8);
            assert_eq!(rsp.vpr[2][i], u16::from(rsp.dmem[8 + i]) << 7);
            assert_eq!(rsp.vpr[3][i], u16::from(rsp.dmem[i * 2]) << 7);
        }
        // SPV/SUV round-trip the exact 8 bytes back to DMEM.
        assert_eq!(&rsp.dmem[0x40..0x48], &rsp.dmem[0x00..0x08]);
        assert_eq!(&rsp.dmem[0x48..0x50], &rsp.dmem[0x08..0x10]);
        // SHV writes every other byte from v3 (shifted back down by 7).
        for i in 0..8usize {
            assert_eq!(rsp.dmem[0x50 + i * 2], rsp.dmem[i * 2]);
        }
        // LFV/SFV round-trip the 4 fourth-strided bytes.
        for i in 0..4usize {
            assert_eq!(rsp.dmem[0x60 + i * 4], rsp.dmem[i * 4]);
        }
    }

    #[test]
    fn imem_lru_cache_and_wrapping_dma_match_reference() {
        let mut rsp = Rsp::new();
        let mut ram = vec![0u8; 0x8000];
        for (i, b) in ram.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        // 1) Multi-row wrapping DMA ToRsp into DMEM across 0x1000 boundary, then ToDram back.
        let mut mi = 0u32;
        rsp.write_reg(SP_MEM_ADDR, 0x0FF0, ram.len(), &mut mi).unwrap(); // DMEM offset 0xFF0
        rsp.write_reg(SP_DRAM_ADDR, 0x0100, ram.len(), &mut mi).unwrap();
        // 3 rows of 24 bytes (len=23), skip=16 bytes between DRAM rows
        rsp.write_reg(SP_RD_LEN, (16 << 20) | (2 << 12) | 23, ram.len(), &mut mi).unwrap();
        while rsp.dma_remaining > 0 {
            rsp.tick(&mut ram, &mut mi).unwrap();
        }
        for row in 0..3usize {
            for i in 0..24usize {
                let m = (0x0FF0 + row * 24 + i) & 0xFFF;
                let d = 0x0100 + row * (24 + 16) + i;
                assert_eq!(rsp.dmem[m], ram[d], "ToRsp wrap mismatch row={row} i={i}");
            }
        }
        // DMA ToDram wrapping across 0x1000 boundary to DRAM 0x1000.
        rsp.write_reg(SP_MEM_ADDR, 0x0FE8, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_DRAM_ADDR, 0x1000, ram.len(), &mut mi).unwrap();
        rsp.write_reg(SP_WR_LEN, (8 << 20) | (1 << 12) | 31, ram.len(), &mut mi).unwrap();
        while rsp.dma_remaining > 0 {
            rsp.tick(&mut ram, &mut mi).unwrap();
        }
        for row in 0..2usize {
            for i in 0..32usize {
                let m = (0x0FE8 + row * 32 + i) & 0xFFF;
                let d = 0x1000 + row * (32 + 8) + i;
                assert_eq!(ram[d], rsp.dmem[m], "ToDram wrap mismatch row={row} i={i}");
            }
        }

        // 2) IMEM 8-entry LRU cache hit/eviction across 9 distinct programs + re-load of hit.
        let mut progs: Vec<[u8; 4096]> = Vec::new();
        for p in 0..9u32 {
            let mut img = [0u8; 4096];
            let insns = [ori(A0, R0, (p as i32) + 1), ori(A1, A0, 0x20), BREAK];
            for (idx, w) in insns.iter().enumerate() {
                img[idx * 4..idx * 4 + 4].copy_from_slice(&w.to_be_bytes());
            }
            progs.push(img);
        }
        let mut check_prog = |img: &[u8; 4096]| {
            *rsp.imem = *img;
            rsp.invalidate_imem();
            rsp.pc = 0;
            rsp.next_pc = 4;
            rsp.status &= !HALT;
            let safe = rsp.guaranteed_quiet_steps();
            assert_eq!(safe, 2);
            let cache_ptr = std::sync::Arc::as_ptr(&rsp.ensure_imem_cache());
            rsp.run_quiet_unchecked(u64::from(safe));
            assert_eq!(rsp.pc, 8);
            cache_ptr
        };
        let p0 = check_prog(&progs[0]);
        let p1 = check_prog(&progs[1]);
        // Re-loading progs[0] must hit the LRU cache and return the exact same Arc allocation.
        assert_eq!(check_prog(&progs[0]), p0);
        assert_eq!(check_prog(&progs[1]), p1);
        // Load 7 more distinct programs so progs[0] is evicted from the 8-entry LRU.
        for prog in &progs[2..9] {
            let _ = check_prog(prog);
        }
        // Re-loading progs[1] hits (still in 8-entry LRU), progs[0] rebuilds cleanly.
        assert_eq!(check_prog(&progs[1]), p1);
        let _p0_rebuilt = check_prog(&progs[0]);
        assert_eq!(rsp.gpr[A0 as usize], 1);
        assert_eq!(rsp.gpr[A1 as usize], 0x21);
    }

    #[test]
    fn div_rom_tables_and_vu_boundary_cases_match_reference() {
        for i in 0..512u32 {
            assert_eq!(RCP_ROM[i as usize], rcp_rom_entry(i), "RCP_ROM[{i}]");
            assert_eq!(RSQ_ROM[i as usize], rsq_rom_entry(i), "RSQ_ROM[{i}]");
        }
        // Exhaustively check boundary lanes across all multiply, add/sub, abs, compare, and clip ops.
        let edges: [u16; 8] = [0x0000, 0x0001, 0x7FFE, 0x7FFF, 0x8000, 0x8001, 0xFFFE, 0xFFFF];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u16 = || {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 48) as u16
        };
        let functs: &[u32] = &[
            0x00, 0x01, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0C, 0x0D, 0x0E, 0x0F,
            0x10, 0x11, 0x13, 0x14, 0x15, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27,
            0x28, 0x29, 0x2A, 0x2B, 0x2C, 0x2D,
        ];
        for round in 0..128usize {
            let mut a = Rsp::new();
            let vs = if round < 16 { edges } else { std::array::from_fn(|_| next_u16()) };
            let vt = if round < 16 {
                std::array::from_fn(|i| edges[(i + round) & 7])
            } else {
                std::array::from_fn(|_| next_u16())
            };
            let acc_hi: [u16; 8] = if round < 16 {
                std::array::from_fn(|i| edges[(i + round * 3) & 7])
            } else {
                std::array::from_fn(|_| next_u16())
            };
            let acc_md: [u16; 8] = std::array::from_fn(|_| next_u16());
            let acc_lo = std::array::from_fn(|_| next_u16());
            let vco = next_u16();
            let vcc = next_u16();
            let vce = next_u16() as u8;
            for &funct in functs {
                let e = (next_u16() & 15) as usize;
                a.vpr[1] = vs;
                a.vpr[2] = vt;
                a.acc_hi_md = [
                    std::array::from_fn(|k| ((acc_hi[k] as i32) << 16) | (acc_md[k] as i32)),
                    std::array::from_fn(|k| ((acc_hi[k + 4] as i32) << 16) | (acc_md[k + 4] as i32)),
                ];
                a.acc_lo = acc_lo;
                a.vco = vco;
                a.vcc = vcc;
                a.vce = vce;
                let mut b = legacy::L(a.clone());
                let instr = (0x12u32 << 26)
                    | (1u32 << 25)
                    | ((e as u32) << 21)
                    | (2u32 << 16)
                    | (1u32 << 11)
                    | (3u32 << 6)
                    | funct;
                a.vector_op(instr).unwrap();
                b.vector_op(instr).unwrap();
                assert_eq!(a.vpr[3], b.0.vpr[3], "vd mismatch funct=0x{funct:02x} round={round}");
                assert_eq!(a.acc_hi_md, b.0.acc_hi_md, "acc_hi_md mismatch funct=0x{funct:02x} round={round}");
                assert_eq!(a.acc_lo, b.0.acc_lo, "acc_lo mismatch funct=0x{funct:02x} round={round}");
                assert_eq!(a.vco, b.0.vco, "vco mismatch funct=0x{funct:02x} round={round}");
                assert_eq!(a.vcc, b.0.vcc, "vcc mismatch funct=0x{funct:02x} round={round}");
                assert_eq!(a.vce, b.0.vce, "vce mismatch funct=0x{funct:02x} round={round}");
            }
        }
    }

    #[test]
    fn jr_and_jal_lookahead_safe_steps_match_single_step() {
        let jal = |byte_addr: u32| (3u32 << 26) | ((byte_addr >> 2) & 0x3FF);
        let jr = |rs: u32| (rs << 21) | 8; // SPECIAL funct 0x08

        // Case 1: JAL to leaf JR $ra subroutine + non-$ra JR $t9 (r25) dispatch.
        // 0x00: ori a0, r0, 10
        // 0x04: jal 0x20       (sets r31 = 0x0C)
        // 0x08: addiu a0, a0, 1 (delay slot, does not clobber r31)
        // 0x0C: ori r25, r0, 0x40
        // 0x10: jr r25
        // 0x14: addiu a0, a0, 2 (delay slot)
        // 0x18: break
        // 0x20: addiu a0, a0, 5
        // 0x24: jr r31
        // 0x28: addiu a0, a0, 3 (delay slot)
        // 0x40: addiu a0, a0, 7
        // 0x44: addiu a0, a0, 9
        // 0x48: break
        let mut imem = [0u8; 4096];
        let mut put = |addr: usize, w: u32| {
            imem[addr..addr + 4].copy_from_slice(&w.to_be_bytes());
        };
        put(0x00, ori(A0, R0, 10));
        put(0x04, jal(0x20));
        put(0x08, i(9, A0, A0, 1));
        put(0x0C, ori(25, R0, 0x40));
        put(0x10, jr(25));
        put(0x14, i(9, A0, A0, 2));
        put(0x18, BREAK);
        put(0x20, i(9, A0, A0, 5));
        put(0x24, jr(31));
        put(0x28, i(9, A0, A0, 3));
        put(0x40, i(9, A0, A0, 7));
        put(0x44, i(9, A0, A0, 9));
        put(0x48, BREAK);

        let mut fast = Rsp::new();
        *fast.imem = imem;
        fast.status &= !HALT;
        let mut slow = fast.clone();

        // From 0x00, JAL lookahead sees straight through 0x20..0x28 back to 0x0C,
        // and continues through `0x0C: ori r25`, `0x10: jr r25`, `0x14: delay` (9 steps -> pc=0x40).
        let s0 = fast.guaranteed_quiet_steps();
        assert_eq!(s0, 9, "expected JAL+JR($ra) lookahead == 9, got {s0}");
        fast.run_quiet_unchecked(u64::from(s0));
        let mut ram = [0u8; 64];
        let mut mi = 0u32;
        for _ in 0..s0 {
            slow.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(fast.pc, 0x40);
        assert_eq!(fast.pc, slow.pc);
        assert_eq!(fast.next_pc, slow.next_pc);
        assert_eq!(fast.gpr, slow.gpr);

        // Now test generalized JR(r25) runtime lookahead directly at `0x10: jr r25` with r25 == 0x40:
        // sees `jr r25` + delay slot + `0x40` + `0x44` = 4 quiet steps right up to `0x48: break`.
        let mut fast_jr = Rsp::new();
        *fast_jr.imem = imem;
        fast_jr.status &= !HALT;
        fast_jr.pc = 0x10;
        fast_jr.next_pc = 0x14;
        fast_jr.gpr[A0 as usize] = 19;
        fast_jr.gpr[25] = 0x40;
        let mut slow_jr = fast_jr.clone();
        let cache = fast_jr.take_imem_cache();
        let s1 = fast_jr.safe_steps_with(&cache);
        assert_eq!(s1, 4, "expected JR(r25) lookahead == 4, got {s1}");
        fast_jr.run_quiet_unchecked_with_cache(u64::from(s1), &cache);
        for _ in 0..s1 {
            slow_jr.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(fast_jr.pc, 0x48);
        assert_eq!(fast_jr.pc, slow_jr.pc);
        assert_eq!(fast_jr.gpr[A0 as usize], 19 + 2 + 7 + 9);
        assert_eq!(fast_jr.gpr, slow_jr.gpr);

        // If r25 instead points directly at `0x18: break`, lookahead must stop after delay slot (2).
        fast_jr.pc = 0x10;
        fast_jr.next_pc = 0x14;
        fast_jr.gpr[25] = 0x18;
        assert_eq!(fast_jr.safe_steps_with(&cache), 2);
        fast_jr.put_imem_cache(cache);

        // Multi-instruction `jr_reg`/`jr_dist` lookahead before `jr r25` (no write to r25):
        // 0x2C: addiu a0, a0, 4 -> 0x30: jr r25 -> 0x34: nop -> 0x40: addiu -> 0x44: addiu -> 0x48: break
        imem[0x2C..0x30].copy_from_slice(&i(9, A0, A0, 4).to_be_bytes());
        imem[0x30..0x34].copy_from_slice(&jr(25).to_be_bytes());
        imem[0x34..0x38].copy_from_slice(&0u32.to_be_bytes());
        let mut fast_pre = Rsp::new();
        *fast_pre.imem = imem;
        fast_pre.status &= !HALT;
        fast_pre.pc = 0x2C;
        fast_pre.next_pc = 0x30;
        fast_pre.gpr[25] = 0x40;
        let cache2 = fast_pre.take_imem_cache();
        assert_eq!(cache2.jr_reg[0x2C >> 2], 25);
        assert_eq!(fast_pre.safe_steps_with(&cache2), 5);
        fast_pre.gpr[25] = 0x18; // BREAK
        assert_eq!(fast_pre.safe_steps_with(&cache2), 3);
        fast_pre.put_imem_cache(cache2);

        // Case 2: JAL whose delay slot overwrites $ra must NOT look through to fallthrough.
        let mut imem2 = [0u8; 4096];
        imem2[0x00..0x04].copy_from_slice(&jal(0x10).to_be_bytes());
        imem2[0x04..0x08].copy_from_slice(&ori(31, R0, 0x20).to_be_bytes()); // clobbers $ra
        imem2[0x08..0x0C].copy_from_slice(&ori(A0, R0, 1).to_be_bytes());
        imem2[0x0C..0x10].copy_from_slice(&ori(A0, R0, 2).to_be_bytes());
        imem2[0x10..0x14].copy_from_slice(&jr(31).to_be_bytes());
        imem2[0x14..0x18].copy_from_slice(&0u32.to_be_bytes());
        imem2[0x20..0x24].copy_from_slice(&BREAK.to_be_bytes());
        let mut r2 = Rsp::new();
        *r2.imem = imem2;
        r2.status &= !HALT;
        // Static `safe_steps` at 0x00 must be capped at 4 (jal, delay, jr, delay) — never entering 0x20 BREAK!
        let s2 = r2.guaranteed_quiet_steps();
        assert_eq!(s2, 4, "clobbered-$ra JAL must cap at 4, got {s2}");
        r2.run_quiet_unchecked(u64::from(s2));
        assert_eq!(r2.pc, 0x20);
        assert_eq!(r2.guaranteed_quiet_steps(), 0);
    }

    #[test]
    fn imem_cache_cond_branch_kind_ignores_dead_edges() {
        // Every statically unconditional branch/call must ignore its dead path so
        // unreachable BREAK instructions do not clamp `safe_steps`, and batched
        // execution must match single-step `tick` bit-for-bit.
        let mut imem = [0u8; 4096];
        let mut put = |addr: usize, w: u32| {
            imem[addr..addr + 4].copy_from_slice(&w.to_be_bytes());
        };
        let b_always = |op: u32, rs: u32, rt: u32, off: i16| {
            (op << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32)
        };
        // 0x00: BEQ $r1,$r1, +2 (always -> 0x0C); 0x04: addiu a0,a0,1; 0x08: BREAK (dead!)
        put(0x00, b_always(4, 1, 1, 2));
        put(0x04, i(9, A0, A0, 1));
        put(0x08, BREAK);
        // 0x0C: BNE $r2,$r2, -2 (never -> falls to 0x14, target 0x08 is BREAK!)
        put(0x0C, b_always(5, 2, 2, -2));
        put(0x10, i(9, A0, A0, 2));
        // 0x14: BLEZ $0, +2 (always -> 0x20); 0x18: addiu a0,a0,4; 0x1C: BREAK (dead!)
        put(0x14, b_always(6, 0, 0, 2));
        put(0x18, i(9, A0, A0, 4));
        put(0x1C, BREAK);
        // 0x20: BGTZ $0, -2 (never -> falls to 0x28, target 0x1C is BREAK!)
        put(0x20, b_always(7, 0, 0, -2));
        put(0x24, i(9, A0, A0, 8));
        // 0x28: BGEZ $0, +2 (always -> 0x34); 0x2C: addiu a0,a0,16; 0x30: BREAK (dead!)
        put(0x28, b_always(1, 0, 1, 2));
        put(0x2C, i(9, A0, A0, 16));
        put(0x30, BREAK);
        // 0x34: BLTZ $0, -2 (never -> falls to 0x3C, target 0x30 is BREAK!)
        put(0x34, b_always(1, 0, 0, -2));
        put(0x38, i(9, A0, A0, 32));
        // 0x3C: BGEZAL $0, +4 (always calls leaf at 0x50, returns to 0x44); 0x40: addiu a0,a0,64
        put(0x3C, b_always(1, 0, 17, 4));
        put(0x40, i(9, A0, A0, 64));
        // 0x44: addiu a0,a0,128; 0x48: BREAK (real stop!)
        put(0x44, i(9, A0, A0, 128));
        put(0x48, BREAK);
        // 0x50: leaf subroutine: addiu a0,a0,256; jr $ra; addiu a0,a0,512
        put(0x50, i(9, A0, A0, 256));
        put(0x54, r(8, 31, 0, 0, 0));
        put(0x58, i(9, A0, A0, 512));

        let mut fast = Rsp::new();
        *fast.imem = imem;
        fast.status &= !HALT;
        let mut slow = fast.clone();

        // 6 branches*2 + BGEZAL*2 + leaf(3) + 0x44(1) = 18 guaranteed quiet steps straight to 0x48 BREAK!
        let s = fast.guaranteed_quiet_steps();
        assert_eq!(s, 18, "expected 18 quiet steps ignoring all dead edges, got {s}");
        fast.run_quiet_unchecked(u64::from(s));
        let mut ram = [0u8; 64];
        let mut mi = 0u32;
        for _ in 0..s {
            slow.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(fast.pc, 0x48);
        assert_eq!(fast.pc, slow.pc);
        assert_eq!(fast.next_pc, slow.next_pc);
        assert_eq!(fast.gpr, slow.gpr);
        assert_eq!(fast.gpr[A0 as usize], 1 + 2 + 4 + 8 + 16 + 32 + 64 + 128 + 256 + 512);
    }

    #[test]
    fn quiet_lead_snapshot_rollback_and_exact_safe_match_single_step() {
        // Loop with a conditional exit to BREAK (`exact_safe == false` at loop head because
        // the loop arm is longer than the exit arm), followed by a straight-line sequence to
        // BREAK (`exact_safe == true`). Verifies that snapshotting, running ahead, rolling back
        // to an earlier step count, and replaying matches single-step `tick` bit-for-bit across
        // DMEM, GPR, VPR, accumulator, flags, semaphore, latches, and divider state.
        let mut imem = [0u8; 4096];
        let mut put = |addr: usize, w: u32| {
            imem[addr..addr + 4].copy_from_slice(&w.to_be_bytes());
        };
        let bne = |rs: u32, rt: u32, off: i16| (5 << 26) | (rs << 21) | (rt << 16) | ((off as u16) as u32);
        // 0x00: addiu r1, r1, -1
        put(0x00, i(9, 1, 1, -1));
        // 0x04: sw r1, 0(r2)   (mutates DMEM)
        put(0x04, i(0x2B, 2, 1, 0));
        // 0x08: addiu r2, r2, 4
        put(0x08, i(9, 2, 2, 4));
        // 0x0C: bne r1, r0, -4 (back to 0x00; asymmetric: taken loops, fallthrough hits 0x14 -> 0x18 BREAK)
        put(0x0C, bne(1, 0, -4));
        // 0x10: addiu r3, r3, 7 (delay slot)
        put(0x10, i(9, 3, 3, 7));
        // 0x14: addiu r3, r3, 1 (straight-line -> BREAK: exact_safe == true)
        put(0x14, i(9, 3, 3, 1));
        // 0x18: BREAK
        put(0x18, BREAK);

        let mut fast = Rsp::new();
        *fast.imem = imem;
        fast.status &= !HALT;
        fast.gpr[1] = 8;
        fast.gpr[2] = 0x40;
        fast.gpr[3] = 5;
        fast.vpr[1] = [1, 2, 3, 4, 5, 6, 7, 8];
        fast.acc_hi_md = [[10, 20, 30, 40], [-1, -2, -3, -4]];
        fast.acc_lo = [9, 8, 7, 6, 5, 4, 3, 2];
        fast.semaphore = true;
        fast.latch_mem_addr = 0x120;
        fast.latch_dram_addr = 0x3400;
        fast.div_in = 1234;
        fast.div_out = 5678;
        fast.div_dp = true;
        fast.dma_remaining = 50;

        let mut slow = fast.clone();
        let cache = fast.take_imem_cache();
        // Loop head at 0x00 has asymmetric conditional exit -> exact_safe == false; 0x14 -> BREAK is exact.
        assert!(!cache.is_exact_safe(0x00, 0x04));
        assert!(cache.is_exact_safe(0x14, 0x18));
        assert!(cache.is_exact_safe(0x18, 0x1C));

        // Snapshot, run 25 steps ahead (mutating DMEM/GPR/PC), then roll back and replay only 13 steps.
        let mut snap = RspQuietSnap::default();
        fast.save_quiet_snap(&mut snap);
        fast.run_quiet_unchecked_with_cache(25, &cache);
        fast.rollback_quiet_lead(13, &cache, &snap);
        fast.put_imem_cache(cache);

        let mut ram = [0u8; 64];
        let mut mi = 0u32;
        for _ in 0..13 {
            slow.tick(&mut ram, &mut mi).unwrap();
        }
        assert_eq!(fast, slow);
        assert_eq!(*fast.dmem, *slow.dmem);
    }

    #[test]
    fn cached_prefix_stops_before_replaced_imem_tail() {
        let mut fast = Rsp::new();
        for (n, word) in fast.imem.chunks_exact_mut(4).enumerate() {
            let instr = if n < 66 { i(9, 1, 1, 1) } else { 0xfc00_0000 };
            word.copy_from_slice(&instr.to_be_bytes());
        }
        fast.status &= !HALT;
        fast.pc = 63 * 4;
        fast.next_pc = 64 * 4;
        let cache = fast.take_imem_cache();
        assert_eq!(cache.jit_end, 64);
        fast.put_imem_cache(cache);
        // An eight-byte replacement outside the cached prefix changes both instructions.
        fast.imem[256..260].copy_from_slice(&i(9, 1, 1, 7).to_be_bytes());
        fast.imem[260..264].copy_from_slice(&BREAK.to_be_bytes());
        let mut slow = fast.clone();
        let mut ram = [0u8; 64];
        let mut mi = 0;
        for _ in 0..2 {
            slow.tick(&mut ram, &mut mi).unwrap();
        }
        // Supplying DPC registers enables the cached dispatch path.
        struct IdleDpc;
        impl DpcBus for IdleDpc {
            fn read_dpc(&self, _: u32) -> Option<u32> { Some(0) }
            fn write_dpc(
                &mut self, _: u32, _: u32, _: &mut [u8], _: &[u8; 4096], _: &mut u32,
            ) -> Option<Result<Option<(usize, usize)>, ()>> { unreachable!() }
        }
        let out = fast.run_quiet(3, false, &mut ram, &mut mi, &mut IdleDpc);
        assert_eq!(out.ticks, 2);
        assert_eq!(fast.gpr[1], 8);
        assert_eq!(fast, slow);
    }

    #[test]
    fn imem_cache_peels_trailing_non_code_before_first_illegal() {
        // A <4 KiB microcode ending at a JR + delay slot (word 80..81), followed by changing
        // trailing non-code bytes where the first word may accidentally decode as a valid op
        // before hitting illegal opcodes. Both images must peel to the exact same `jit_end` (82)
        // and reuse the cached `ImemCache` entry.
        let mut imem_a = [0u8; 4096];
        let jr_ra = (31u32 << 21) | 8;
        let ill = 0xFC00_0000u32; // undefined opcode 63
        for idx in 0..80 {
            let w = i(9, 1, 1, 1);
            imem_a[idx * 4..idx * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        imem_a[80 * 4..80 * 4 + 4].copy_from_slice(&jr_ra.to_be_bytes());
        imem_a[81 * 4..81 * 4 + 4].copy_from_slice(&0u32.to_be_bytes()); // delay slot
        for idx in 82..1024 {
            imem_a[idx * 4..idx * 4 + 4].copy_from_slice(&ill.to_be_bytes());
        }

        let mut imem_b = imem_a;
        // Trailing data word 82 and 83 happen to decode as valid ADDIU/ORI ops before illegal word 84.
        imem_b[82 * 4..82 * 4 + 4].copy_from_slice(&i(9, 2, 2, 7).to_be_bytes());
        imem_b[83 * 4..83 * 4 + 4].copy_from_slice(&i(13, 3, 3, 9).to_be_bytes());

        let mut slot = ImemCacheSlot::default();
        let ca = slot.get_or_build(&imem_a).clone();
        assert_eq!(ca.jit_end, 82);
        slot.invalidate();
        let cb = slot.get_or_build(&imem_b).clone();
        assert_eq!(cb.jit_end, 82);
        assert!(std::sync::Arc::ptr_eq(&ca, &cb));
    }

    #[test]
    fn rsp_dmem_imem_cow_and_sync_hash_cache_invalidation() {
        let mut a = Rsp::new();
        for idx in 0..4096 {
            a.dmem[idx] = (idx.wrapping_mul(37) ^ 0xA5) as u8;
            a.imem[idx] = (idx.wrapping_mul(53) ^ 0x5A) as u8;
        }
        let h_a1 = a.sync_hash_into(0x1234_5678);
        assert!(a.imem.cached_sync_hash().is_some(), "sync_hash_into must cache IMEM hash");
        assert_eq!(a.sync_hash_into(0x1234_5678), h_a1);

        // Clone shares IMEM (O(1) CoW) and keeps DMEM independent.
        let snap = a.clone();
        assert!(a.imem.ptr_eq(&snap.imem));
        assert_eq!(snap.sync_hash_into(0x1234_5678), h_a1);

        // Mutating live IMEM detaches CoW and invalidates cached IMEM sync hash.
        a.imem[128] ^= 0xFF;
        assert!(!a.imem.ptr_eq(&snap.imem));
        assert!(a.imem.cached_sync_hash().is_none());
        let h_a2 = a.sync_hash_into(0x1234_5678);
        assert_ne!(h_a2, h_a1);
        assert_eq!(snap.sync_hash_into(0x1234_5678), h_a1);

        // restore_from restores DMEM/IMEM and re-shares snapshot IMEM via ptr_eq.
        a.dmem[0] ^= 0xFF;
        a.restore_from(&snap);
        assert!(a.imem.ptr_eq(&snap.imem));
        assert_eq!(a.sync_hash_into(0x1234_5678), h_a1);
        assert_eq!(a, snap);
    }

    #[test]
    fn carry_free_mac_and_16bit_vadd_vsub_match_reference_extremes() {
        // Exhaustively verify extreme lane combinations for VMADM/VMADN/VMACF/VMACU and
        // VADD/VSUB (with carry/borrow in {0, 1}) across all 8 lanes against exact 48-bit arithmetic.
        let vals: [i16; 8] = [-32768, 32767, -1, 0, 1, -32767, 32766, 16384];
        let acc_lo_seeds: [u16; 6] = [0x0000, 0x0001, 0x7FFF, 0x8000, 0xFFFE, 0xFFFF];
        let mut ram = [0u8; 64];
        let mut mi = 0u32;

        // Reference 48-bit multiply-accumulate oracle.
        let ref_mac = |funct: u32, vs: i16, vt: i16, hi: u16, md: u16, lo: u16| -> (u16, u16, u16, u16) {
            let acc: i64 = ((hi as i16 as i64) << 32) | ((md as i64) << 16) | (lo as i64);
            let res: i64 = match funct {
                0x08 | 0x09 => acc + (i64::from(vs) * i64::from(vt) * 2),
                0x0D => acc + (i64::from(vs) * i64::from(vt as u16)),
                0x0E => acc + (i64::from(vs as u16) * i64::from(vt)),
                _ => unreachable!(),
            };
            let n_hi = ((res >> 32) & 0xFFFF) as u16;
            let n_md = ((res >> 16) & 0xFFFF) as u16;
            let n_lo = (res & 0xFFFF) as u16;
            let acc_s32 = ((n_hi as i16 as i32) << 16) | (n_md as i32);
            let vd: u16 = match funct {
                0x08 | 0x0D => acc_s32.clamp(-32768, 32767) as i16 as u16,
                0x09 => {
                    if acc_s32 < 0 {
                        0
                    } else if acc_s32 >= 0x8000 {
                        0xFFFF
                    } else {
                        acc_s32 as u16
                    }
                }
                0x0E => {
                    if acc_s32 > 32767 {
                        0xFFFF
                    } else if acc_s32 < -32768 {
                        0x0000
                    } else {
                        n_lo
                    }
                }
                _ => unreachable!(),
            };
            (vd, n_hi, n_md, n_lo)
        };

        for funct in [0x08u32, 0x09, 0x0D, 0x0E] {
            for &alo in &acc_lo_seeds {
                for &amd in &[0x0000u16, 0x7FFF, 0x8000, 0xFFFF] {
                    for &ahi in &[0x0000u16, 0x7FFF, 0x8000, 0xFFFF] {
                        for rot in 0..8 {
                            let mut rsp = Rsp::new();
                            let vop = (0x12 << 26) | (1 << 25) | (2 << 16) | (1 << 11) | (3 << 6) | funct;
                            rsp.imem[0..4].copy_from_slice(&vop.to_be_bytes());
                            rsp.imem[4..8].copy_from_slice(&BREAK.to_be_bytes());
                            rsp.status &= !HALT;
                            rsp.pc = 0;
                            rsp.next_pc = 4;
                            for lane in 0..8 {
                                rsp.vpr[1][lane] = vals[lane] as u16;
                                rsp.vpr[2][lane] = vals[(lane + rot) & 7] as u16;
                                rsp.acc_lo[lane] = alo;
                                let hm = ((ahi as i16 as i32) << 16) | (amd as i32);
                                rsp.acc_hi_md[lane >> 2][lane & 3] = hm;
                            }
                            rsp.tick(&mut ram, &mut mi).unwrap();
                            let got_hi = rsp.acc_hi();
                            let got_md = rsp.acc_md();
                            for lane in 0..8 {
                                let (evd, ehi, emd, elo) = ref_mac(
                                    funct,
                                    vals[lane],
                                    vals[(lane + rot) & 7],
                                    ahi,
                                    amd,
                                    alo,
                                );
                                assert_eq!(
                                    (rsp.vpr[3][lane], got_hi[lane], got_md[lane], rsp.acc_lo[lane]),
                                    (evd, ehi, emd, elo),
                                    "funct={funct:#x} lane={lane} rot={rot}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // VADD / VSUB with carry/borrow in {0, 1} across all extreme pairs.
        for funct in [0x10u32, 0x11] {
            for carry_mask in [0x00u16, 0x55, 0xAA, 0xFF] {
                for rot in 0..8 {
                    let mut rsp = Rsp::new();
                    let vop = (0x12 << 26) | (1 << 25) | (2 << 16) | (1 << 11) | (3 << 6) | funct;
                    rsp.imem[0..4].copy_from_slice(&vop.to_be_bytes());
                    rsp.imem[4..8].copy_from_slice(&BREAK.to_be_bytes());
                    rsp.status &= !HALT;
                    rsp.pc = 0;
                    rsp.next_pc = 4;
                    rsp.vco = carry_mask | 0xA500;
                    for lane in 0..8 {
                        rsp.vpr[1][lane] = vals[lane] as u16;
                        rsp.vpr[2][lane] = vals[(lane + rot) & 7] as u16;
                    }
                    rsp.tick(&mut ram, &mut mi).unwrap();
                    assert_eq!(rsp.vco, 0);
                    for lane in 0..8 {
                        let s = i32::from(vals[lane]);
                        let t = i32::from(vals[(lane + rot) & 7]);
                        let c = i32::from((carry_mask >> lane) & 1);
                        let sum = if funct == 0x10 { s + t + c } else { s - t - c };
                        let exp_vd = sum.clamp(-32768, 32767) as i16 as u16;
                        let exp_lo = sum as u16;
                        assert_eq!(
                            (rsp.vpr[3][lane], rsp.acc_lo[lane]),
                            (exp_vd, exp_lo),
                            "funct={funct:#x} carry={carry_mask:#x} lane={lane} rot={rot}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rollback_quiet_lead_adaptive_backoff_and_restore_from_reset() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut rsp = Rsp::new();
        // Simple countdown loop in IMEM
        let prog = [
            i(9, A0, A0, 1), // 0x00: addiu a0, a0, 1
            i(9, A1, A1, -1), // 0x04: addiu a1, a1, -1
            (5u32 << 26) | ((A1 as u32) << 21) | 0xFFFD, // 0x08: bne a1, r0, -3 (0x00)
            0, // 0x0C: nop
            BREAK,
        ];
        for (idx, w) in prog.iter().enumerate() {
            rsp.imem[idx * 4..idx * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        rsp.status &= !HALT;
        rsp.pc = 0;
        rsp.next_pc = 4;
        rsp.gpr[A1 as usize] = 200;

        let saved = rsp.clone();
        let cache = rsp.take_imem_cache();
        let mut snap = RspQuietSnap::default();
        rsp.save_quiet_snap(&mut snap);

        // 1) Isolated rollbacks (< 10 consecutive, credit < 20) smoothly shrink lead_cap
        //    toward actual_steps.clamp(192, 768) without engaging per-PC or global skip.
        let mut expected_cap = 768u16;
        for step in 1..=9u8 {
            rsp.rollback_quiet_lead(12, &cache, &snap);
            expected_cap = ((u32::from(expected_cap) + 192) / 2) as u16;
            assert_eq!(cache.lead_rb_credit.load(Relaxed), step * 2);
            assert_eq!(cache.lead_cap.load(Relaxed), expected_cap);
            assert_eq!(cache.lead_global_skip.load(Relaxed), 0);
            assert_eq!(cache.lead_skip[0].load(Relaxed), 0);
            assert_eq!(cache.lead_dirty.load(Relaxed), 1);
        }

        // 2) Sustained rollback storm (10th consecutive rollback, credit = 20 >= 20) engages
        //    per-PC skip and global skip while keeping lead_cap clamped at >= 192.
        rsp.rollback_quiet_lead(12, &cache, &snap);
        expected_cap = ((u32::from(expected_cap) + 192) / 2) as u16;
        assert_eq!(cache.lead_rb_credit.load(Relaxed), 20);
        assert_eq!(cache.lead_cap.load(Relaxed), expected_cap.max(192));
        assert_eq!(cache.lead_global_skip.load(Relaxed), 4);
        assert_eq!(cache.lead_skip[0].load(Relaxed), 16);

        // 3) Commits recover lead_cap smoothly (+48/commit up to 768) and decay credit (-1),
        //    then a subsequent abort with medium actual_steps converges lead_cap toward actual_steps.
        for _ in 0..8 {
            rsp.note_ahead_commit(&cache);
        }
        let recovered_cap = cache.lead_cap.load(Relaxed);
        assert_eq!(recovered_cap, (expected_cap.max(192) + 8 * 48).min(768));
        assert_eq!(cache.lead_rb_credit.load(Relaxed), 12);
        rsp.rollback_quiet_lead(240, &cache, &snap);
        assert_eq!(cache.lead_rb_credit.load(Relaxed), 14);
        assert_eq!(
            cache.lead_cap.load(Relaxed),
            ((u32::from(recovered_cap) + 240) / 2) as u16
        );

        // 4) Restoring via Rsp::restore_from clears all transient lead heuristics in O(1) once dirty.
        rsp.put_imem_cache(cache);
        rsp.restore_from(&saved);
        let cache2 = rsp.take_imem_cache();
        assert_eq!(cache2.lead_dirty.load(Relaxed), 0);
        assert_eq!(cache2.lead_rb_credit.load(Relaxed), 0);
        assert_eq!(cache2.lead_cap.load(Relaxed), 768);
        assert_eq!(cache2.lead_global_skip.load(Relaxed), 0);
        assert_eq!(cache2.lead_skip[0].load(Relaxed), 0);
        rsp.put_imem_cache(cache2);
        assert_eq!(rsp.gpr[A0 as usize], saved.gpr[A0 as usize]);
        assert_eq!(rsp.gpr[A1 as usize], saved.gpr[A1 as usize]);
    }

    #[test]
    fn post_jit_dynamic_leader_recompile_is_bounded() {
        use std::sync::atomic::Ordering::Relaxed;
        let mut rsp = Rsp::new();
        // Straight-line safe instructions so word index 2 is mid-block (`jit_blen[2] == 0`).
        let prog = [
            i(9, A0, A0, 1),
            i(9, A0, A0, 1),
            i(9, A0, A0, 1),
            i(9, A0, A0, 1),
            BREAK,
        ];
        for (idx, w) in prog.iter().enumerate() {
            rsp.imem[idx * 4..idx * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.take_imem_cache();
        assert_eq!(cache.jit_blen[2], 0);
        cache.jit_fn.store(1, Relaxed);
        for _ in 0..7 {
            cache.record_post_jit_leader(2);
            assert_eq!(cache.recompile_ready.load(Relaxed), 0);
        }
        cache.record_post_jit_leader(2);
        assert_eq!(cache.recompile_ready.load(Relaxed), 1);

        let r1 = cache.rebuild_with_extra_leaders();
        assert_eq!(r1.recompiles.load(Relaxed), 1);
        assert_ne!(r1.jit_blen[2], 0, "recompiled cache must bake dynamic leader 2");
        r1.jit_fn.store(2, Relaxed);
        for _ in 0..32 {
            r1.record_post_jit_leader(3);
        }
        assert_eq!(r1.recompile_ready.load(Relaxed), 1);

        let r2 = r1.rebuild_with_extra_leaders();
        assert_eq!(r2.recompiles.load(Relaxed), 2);
        assert_ne!(r2.jit_blen[3], 0);
        r2.jit_fn.store(3, Relaxed);
        for _ in 0..64 {
            r2.record_post_jit_leader(1);
        }
        assert_eq!(
            r2.recompile_ready.load(Relaxed),
            0,
            "recompiles must stay capped at 2"
        );
        rsp.put_imem_cache(cache);
    }

    #[test]
    fn try_step_one_fast_op_matches_tick_and_guards_zero_reg() {
        struct MockDpc([u32; 4]);
        impl DpcBus for MockDpc {
            fn read_dpc(&self, reg: u32) -> Option<u32> {
                self.0.get(reg as usize).copied()
            }
            fn write_dpc(
                &mut self,
                _reg: u32,
                _v: u32,
                _ram: &mut [u8],
                _dmem: &[u8; 4096],
                _mi: &mut u32,
            ) -> Option<Result<Option<(usize, usize)>, ()>> {
                None
            }
        }
        let dpc_vals = [0x1111_0000, 0x2222_0000, 0x3333_0000, 0x0000_0055];
        let mfc0 = |rt: u32, rd: u32| (0x10u32 << 26) | (rt << 16) | (rd << 11);
        let mtc0 = |rt: u32, rd: u32| (0x10u32 << 26) | (4 << 21) | (rt << 16) | (rd << 11);
        let jmp = |idx: u32| (2u32 << 26) | (idx & 1023);
        let jal = |idx: u32| (3u32 << 26) | (idx & 1023);

        // Every handled fast op (including $zero-dest variants, wraparound DMEM, negative LH,
        // shifts, logic, branches, J/JAL/JR, MFC0/MTC0 semaphore & latches, and delay-slot
        // handoffs) plus one unhandled op (SLTIU) to confirm fallback leaves state untouched.
        let cases: &[(&str, u32, u16, u16, bool)] = &[
            ("nop", NOP, 0x000, 0x004, true),
            ("addiu_pos", i(9, A1, A0, 123), 0x004, 0x008, true),
            ("addiu_neg", i(9, A1, A0, -45), 0x008, 0x00C, true),
            ("addiu_zero", i(9, A1, R0, 77), 0x00C, 0x010, true),
            ("addu", r(0x21, A1, A2, A0, 0), 0x010, 0x014, true),
            ("addu_zero", r(0x21, A1, A2, R0, 0), 0x014, 0x018, true),
            ("subu", r(0x23, A1, A2, A0, 0), 0x018, 0x01C, true),
            ("subu_zero", r(0x23, A1, A2, R0, 0), 0x01C, 0x020, true),
            ("sll_7", r(0x00, R0, A1, A0, 7), 0x020, 0x024, true),
            ("srl_5", r(0x02, R0, A1, A0, 5), 0x024, 0x028, true),
            ("srl_31", r(0x02, R0, A2, A0, 31), 0x028, 0x02C, true),
            ("srl_zero", r(0x02, R0, A1, R0, 3), 0x02C, 0x030, true),
            ("sra_neg", r(0x03, R0, A2, A0, 4), 0x030, 0x034, true),
            ("and_op", r(0x24, A1, A2, A0, 0), 0x034, 0x038, true),
            ("or_op", r(0x25, A1, A2, A0, 0), 0x038, 0x03C, true),
            ("xor_op", r(0x26, A1, A2, A0, 0), 0x03C, 0x040, true),
            ("andi_op", i(0x0C, A1, A0, 0x0FF0), 0x040, 0x044, true),
            ("ori_op", ori(A0, A1, 0x1234), 0x044, 0x048, true),
            ("lui_op", lui(A0, 0xABCD), 0x048, 0x04C, true),
            ("lbu_op", i(0x24, R0, A0, 0x012), 0x04C, 0x050, true),
            ("lh_pos", i(0x21, R0, A0, 0x010), 0x050, 0x054, true),
            ("lh_neg", i(0x21, R0, A0, 0x012), 0x054, 0x058, true),
            ("lh_wrap", i(0x21, R0, A0, 0x0FFF), 0x058, 0x05C, true),
            ("lh_zero", i(0x21, R0, R0, 0x012), 0x05C, 0x060, true),
            ("lhu_neg", i(0x25, R0, A0, 0x012), 0x060, 0x064, true),
            ("lw_norm", i(0x23, R0, A0, 0x010), 0x064, 0x068, true),
            ("lw_wrap", i(0x23, R0, A0, 0x0FFE), 0x068, 0x06C, true),
            ("lw_zero", i(0x23, R0, R0, 0x010), 0x06C, 0x070, true),
            ("sb_op", i(0x28, R0, A1, 0x041), 0x070, 0x074, true),
            ("sh_wrap", i(0x29, R0, A1, 0x0FFF), 0x074, 0x078, true),
            ("sw_norm", i(0x2B, R0, A1, 0x040), 0x078, 0x07C, true),
            ("sw_wrap", i(0x2B, R0, A2, 0x0FFD), 0x07C, 0x080, true),
            ("beq_taken", i(4, A1, A1, 5), 0x080, 0x084, true),
            ("beq_nottaken", i(4, A1, A2, 5), 0x084, 0x088, true),
            ("bne_taken", i(5, A1, A2, -3), 0x088, 0x08C, true),
            ("bne_nottaken", i(5, A1, A1, -3), 0x08C, 0x090, true),
            ("j_norm", jmp(0x0AB), 0x090, 0x094, true),
            ("jal_norm", jal(0x123), 0x094, 0x098, true),
            ("jal_wrap", jal(0x005), 0xFF8, 0xFFC, true),
            ("jr_reg", r(0x08, A3, R0, R0, 0), 0x098, 0x09C, true),
            ("mfc0_status", mfc0(A0, 4), 0x0A0, 0x0A4, true),
            ("mfc0_sem_acquire", mfc0(A0, 7), 0x0A4, 0x0A8, true),
            ("mfc0_sem_zero_sets", mfc0(R0, 7), 0x0A8, 0x0AC, true),
            ("mfc0_dpc_status", mfc0(A0, 11), 0x0AC, 0x0B0, true),
            ("mtc0_mem_addr", mtc0(A1, 0), 0x0B0, 0x0B4, true),
            ("mtc0_dram_addr", mtc0(A2, 1), 0x0B4, 0x0B8, true),
            ("mtc0_sem_clear", mtc0(A1, 7), 0x0B8, 0x0BC, true),
            // Delay-slot handoff (`next_pc != pc + 4`) into a target PC (e.g. JIT leader 0x164)
            ("delay_slot_addiu", i(9, A1, A0, -7), 0x1EC, 0x164, true),
            ("delay_slot_lh_neg", i(0x21, R0, A0, 0x012), 0x1F0, 0x164, true),
            ("delay_slot_sw", i(0x2B, R0, A1, 0x080), 0x1F4, 0x164, true),
            ("unhandled_sltiu", i(0x0B, A1, A0, 42), 0x0C0, 0x0C4, false),
        ];

        for &(name, instr, pc, next_pc, expect_handled) in cases {
            let mut base = Rsp::new();
            base.status &= !HALT;
            base.pc = pc;
            base.next_pc = next_pc;
            base.gpr[A1 as usize] = 0x8765_4321;
            base.gpr[A2 as usize] = 0xFEDC_BA98;
            base.gpr[A3 as usize] = 0x0000_0234;
            base.mem_addr = 0x123;
            base.dram_addr = 0x0004_5678;
            base.semaphore = name == "mtc0_sem_clear";
            base.dpc_regs = DpcRegsCache(dpc_vals);
            base.dmem[0x010..0x014].copy_from_slice(&[0x12, 0x34, 0x80, 0x01]);
            base.dmem[0xFFD..0x1000].copy_from_slice(&[0xAA, 0xBB, 0xCC]);
            base.dmem[0x000..0x004].copy_from_slice(&[0xDD, 0xEE, 0x11, 0x22]);
            let idx = (pc as usize >> 2) & 1023;
            base.imem[idx * 4..idx * 4 + 4].copy_from_slice(&instr.to_be_bytes());
            let cache = base.take_imem_cache();

            let mut fast = base.clone();
            fast.dpc_regs = DpcRegsCache(dpc_vals);
            let handled = fast.try_step_one_fast_op(&cache, idx, (next_pc as usize >> 2) & 1023);
            assert_eq!(handled, expect_handled, "case {name}: handled mismatch");
            assert_eq!(fast.gpr[0], 0, "case {name}: $zero corrupted");

            if expect_handled {
                let mut ref_rsp = base.clone();
                let mut ram = vec![0u8; 4096];
                let mut mi = 0u32;
                let mut dpc = MockDpc(dpc_vals);
                ref_rsp.tick_with_dpc(&mut ram, &mut mi, &mut dpc).unwrap();
                assert_eq!(
                    fast.to_bytes(),
                    ref_rsp.to_bytes(),
                    "case {name}: state mismatch vs tick_with_dpc"
                );
            } else {
                assert_eq!(
                    fast.to_bytes(),
                    base.to_bytes(),
                    "case {name}: unhandled op mutated state"
                );
            }
            base.put_imem_cache(cache);
        }

        // Direct defensive guard check: even if raw packed ops had a == 0 for any GPR-writing
        // fast-op tag, try_step_one_fast_op must never write self.gpr[0].
        let mut rsp = Rsp::new();
        rsp.status &= !HALT;
        rsp.gpr[A1 as usize] = 0x1234_5678;
        rsp.gpr[A2 as usize] = 0x0000_0004;
        rsp.dmem[0x000..0x004].copy_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
        let mut cache = ImemCache::build(&rsp.imem);
        for (slot, raw) in [
            ImemCache::pack_op(12, 0, A1 as u8, 0, 99),
            ImemCache::pack_op(13, 0, A1 as u8, A2 as u8, 0),
            ImemCache::pack_op(14, 0, A1 as u8, A2 as u8, 0),
            ImemCache::pack_op(15, 0, A1 as u8, 3, 0),
            ImemCache::pack_op(16, 0, A1 as u8, 4, 0),
            ImemCache::pack_op(17, 0, A1 as u8, 2, 0),
            ImemCache::pack_op(21, 0, A1 as u8, A2 as u8, 0),
            ImemCache::pack_op(22, 0, A1 as u8, A2 as u8, 0),
            ImemCache::pack_op(23, 0, A1 as u8, A2 as u8, 0),
            ImemCache::pack_op(27, 0, A1 as u8, 0, 0xFF),
            ImemCache::pack_op(28, 0, A1 as u8, 0, 0xFF),
            ImemCache::pack_op(30, 0, 0, 0, 0xABCD_0000),
            ImemCache::pack_op(34, 0, 0, 0, 0),
            ImemCache::pack_op(35, 0, 0, 0, 0),
            ImemCache::pack_op(36, 0, 0, 0, 0),
            ImemCache::pack_op(37, 0, 0, 0, 0),
        ]
        .into_iter()
        .enumerate()
        {
            cache.ops[slot] = raw;
            rsp.pc = (slot << 2) as u16;
            rsp.next_pc = ((slot + 1) << 2) as u16;
            assert!(rsp.try_step_one_fast_op(&cache, slot, slot + 1));
            assert_eq!(rsp.gpr[0], 0, "synthetic a==0 slot {slot} corrupted $zero");
        }
    }
}
