//! Deterministic RSP-to-Wasm (`+simd128`) microcode compiler.
//!
//! Compiles the 4 KiB RSP IMEM (`ImemCache`) into a small, self-contained Wasm 1.0
//! + fixed-width SIMD module that operates directly on `Rsp` and its 4 KiB `dmem`
//! inside the host module's shared linear memory. Zero host floating point; 100%
//! bit-exact with `Rsp::run_quiet_core`.
//!
//! Imported ABI (from the host `longcouch_64.wasm` instance):
//! - `e.m`: shared linear `WebAssembly.Memory`
//! - `e.h`: `oc_rsp_jit_helper(rsp: i32, instr: i32)` for rare safe-quiet ops
//!
//! Exported function:
//! - `run(rsp: i32, dmem: i32, rem: i32, lut: i32, start_blk: i32) -> i32` (returns remaining ticks)

use crate::rsp::{ImemCache, Rsp};

// Parameter & local indices shared identically by `run(rsp, dmem, rem, lut, start_blk) -> i32`
// and extracted loop functions `loop_m(rsp, dmem, rem, lut, _blk, acc0, acc1, accl) -> (i32, i32, v128, v128, v128)`.
const L_RSP: u32 = 0;
const L_DMEM: u32 = 1;
const L_REM: u32 = 2;
const L_LUT: u32 = 3;
const L_BLK: u32 = 4;
// Accumulator v128 slots: locals 5..8 in `run`, params 5..8 in extracted `$loop_m` functions.
const L_ACC0: u32 = 5;
const L_ACC1: u32 = 6;
const L_ACCL: u32 = 7;
// Extra i32 locals (7 scratch + GC_SLOTS GPR cache/pin slots)
const L_PC: u32 = 8;
const L_T0: u32 = 9;
const L_T1: u32 = 10;
const L_T2: u32 = 11;
/// Dedicated branch-condition / `JR` target / `$exit_delay` `next_pc` local;
/// never written by any delay-slot instruction emitter.
const L_BR_TMP: u32 = 12;
const L_DIV_IN: u32 = 13;
const L_DIV_OUT: u32 = 14;
const L_GC_BASE: u32 = 15;
const GC_SLOTS: usize = 8;
// Extra v128 locals (5 scratch + VC_SLOTS intra-block/loop-pinned VPR cache + 5 flag masks)
const L_VS: u32 = L_GC_BASE + GC_SLOTS as u32;
const L_VT: u32 = L_VS + 1;
const L_VP0: u32 = L_VS + 2;
const L_VP1: u32 = L_VS + 3;
const L_VM0: u32 = L_VS + 4;
const L_VC_BASE: u32 = L_VS + 5;
const VC_SLOTS: usize = 16;
// Block-local SIMD flag mask cache (VCO lo/hi, VCC lo/hi, VCE) for VCH->VCL & VCMP->VMRG.
const L_F_VCO_LO: u32 = L_VC_BASE + VC_SLOTS as u32;
const L_F_VCO_HI: u32 = L_F_VCO_LO + 1;
const L_F_VCC_LO: u32 = L_F_VCO_LO + 2;
const L_F_VCC_HI: u32 = L_F_VCO_LO + 3;
const L_F_VCE: u32 = L_F_VCO_LO + 4;

// Fixed type-section indices inside the generated multi-function Wasm module.
const TY_E_H: u32 = 0; // (i32, i32) -> ()
const TY_RUN: u32 = 1; // (i32, i32, i32, i32, i32) -> (i32)
const TY_LOOP: u32 = 2; // (i32, i32, i32, i32, i32, v128, v128, v128) -> (i32, i32, v128, v128, v128)

/// Pool of extracted hot loop Wasm functions (starting at func index 2, all `TY_LOOP`).
struct LoopPool {
    funcs: Vec<Vec<u8>>,
}

impl LoopPool {
    fn new() -> Self {
        Self { funcs: Vec::new() }
    }

    fn push_loop(&mut self, body: Vec<u8>) -> u32 {
        let fn_id = 2 + self.funcs.len() as u32;
        self.funcs.push(body);
        fn_id
    }
}

/// Cap on basic blocks emitted into one Wasm module so nested `block` depth stays
/// comfortably below all browser Wasm validator limits (typically 80..220 blocks).
const MAX_JIT_BLOCKS: usize = 600;

const SHUF_PACK_LO16: [u8; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
const SHUF_PACK_HI16: [u8; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
const SHUF_BSWAP16: [u8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];

#[derive(Clone, Debug)]
enum Term {
    Fallthrough {
        next_pc: usize,
    },
    Branch {
        branch_pc: usize,
        branch_word: u32,
        delay_word: u32,
    },
    /// Safe branch/jump whose delay slot `(branch_pc + 1) & 1023` is non-quiet or another
    /// branch/jump: retire the branch inside JIT and exit directly with
    /// `(pc = d, next_pc = target_or_fall)` so the caller immediately executes the non-quiet
    /// delay slot (e.g. Fast3D/F3DEX `JR $ra; MTC0 SP_RD_LEN/DP_END`) without bouncing
    /// through `run_quiet_core`.
    /// @ref LLP 0003#d4 [implements]
    /// @ref LLP 0003#d5 [implements]
    BranchUnsafeDelay {
        branch_pc: usize,
        branch_word: u32,
    },
}

#[derive(Clone, Debug)]
struct Block {
    start_pc: usize,
    body: Vec<u32>,
    term: Term,
}

impl Block {
    fn len(&self) -> usize {
        match self.term {
            Term::Fallthrough { .. } => self.body.len(),
            Term::Branch { .. } => self.body.len() + 2,
            Term::BranchUnsafeDelay { .. } => self.body.len() + 1,
        }
    }
}

struct WasmBuf {
    b: Vec<u8>,
    vcache: [u8; VC_SLOTS],
    vcache_dirty: [bool; VC_SLOTS],
    vcache_mut: [bool; VC_SLOTS],
    vcache_pin: usize,
    vcache_rr: usize,
    read_later: u32,
    vpr_overwritten_later: u32,
    gcache: [u8; GC_SLOTS],
    gcache_dirty: [bool; GC_SLOTS],
    gcache_mut: [bool; GC_SLOTS],
    gcache_pin: usize,
    gcache_rr: usize,
    gpr_read_later: u32,
    gpr_overwritten_later: u32,
    vcc_lo_cached: bool,
    vcc_hi_cached: bool,
    vch_co_ce_cached: bool,
    vco_lo_cached: bool,
    vco_mem_zero: bool,
    vce_mem_zero: bool,
    div_dp_state: Option<bool>,
    div_in_hi_cached: bool,
    div_out_cached: bool,
}

impl WasmBuf {
    fn new(cap: usize) -> Self {
        Self {
            b: Vec::with_capacity(cap),
            vcache: [0xFF; VC_SLOTS],
            vcache_dirty: [false; VC_SLOTS],
            vcache_mut: [false; VC_SLOTS],
            vcache_pin: 0,
            vcache_rr: 0,
            read_later: 0,
            vpr_overwritten_later: 0,
            gcache: [0xFF; GC_SLOTS],
            gcache_dirty: [false; GC_SLOTS],
            gcache_mut: [false; GC_SLOTS],
            gcache_pin: 0,
            gcache_rr: 0,
            gpr_read_later: 0,
            gpr_overwritten_later: 0,
            vcc_lo_cached: false,
            vcc_hi_cached: false,
            vch_co_ce_cached: false,
            vco_lo_cached: false,
            vco_mem_zero: false,
            vce_mem_zero: false,
            div_dp_state: None,
            div_in_hi_cached: false,
            div_out_cached: false,
        }
    }

    #[inline(never)]
    fn emit_lhu_wrap(&mut self, dmem: u32) {
        self.local_get(dmem);
        self.i32_load8_u(4095);
        self.i32_const(8);
        self.op(0x74);
        self.local_get(dmem);
        self.i32_load8_u(0);
        self.op(0x72);
    }

    #[inline(never)]
    fn emit_sh_wrap(&mut self, dmem: u32, val: u32) {
        self.local_get(dmem);
        self.local_get(val);
        self.i32_const(8);
        self.op(0x76);
        self.i32_store8(4095);
        self.local_get(dmem);
        self.local_get(val);
        self.i32_store8(0);
    }

    /// Compact SIMD wraparound 8-byte DMEM load for `da in 4089..=4095`:
    /// loads `[dmem[4088..4096], dmem[0..8]]` and swizzles via `SRV_SWIZ_TABLE[4104 - da]`
    /// (~32 B of Wasm vs ~136 B byte loop, zero scratch locals, zero calls).
    #[inline(never)]
    fn emit_ld_wrap_core(&mut self, dmem: u32, da: u32) {
        let shl_ptr = crate::rsp::srv_swiz_table_ptr();
        self.local_get(dmem);
        self.local_get(dmem);
        self.v128_load64_zero(0, 4088);
        self.simd(0x57); // v128.load64_lane lane=1
        self.memarg(0, 0);
        self.op(1);
        self.i32_const(4104);
        self.local_get(da);
        self.op(0x6B); // 16 - m (in 9..=15)
        self.i32_const(4);
        self.op(0x74);
        self.v128_load(4, shl_ptr);
        self.simd(0x0E); // i8x16.swizzle -> bytes 0..8 = dmem[(da+0..8)&4095]
    }

    /// Compact SIMD wraparound 8-byte DMEM store for `da in 4089..=4095`:
    /// rotates `val` & `[0xFF; 8, 0; 8]` right by `m = da - 4088` via `ROT_RIGHT_TABLE[m]`,
    /// bitselects into `[dmem[4088..4096], dmem[0..8]]`, and writes both 64-bit halves back.
    #[inline(never)]
    fn emit_sd_wrap_core(&mut self, dmem: u32, da: u32, val: u32, tmp_rot: u32, tmp_m: u32) {
        let rot_ptr = crate::rsp::rot_right_table_ptr();
        self.local_get(da);
        self.i32_const(4088);
        self.op(0x6B); // m = da - 4088 (in 1..=7)
        self.i32_const(4);
        self.op(0x74);
        self.v128_load(4, rot_ptr);
        self.local_set(tmp_rot);

        self.local_get(val);
        self.local_get(tmp_rot);
        self.simd(0x0E); // rot_val

        self.local_get(dmem);
        self.local_get(dmem);
        self.v128_load64_zero(0, 4088);
        self.simd(0x57); // v128.load64_lane lane=1
        self.memarg(0, 0);
        self.op(1);

        self.v128_const([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0]);
        self.local_get(tmp_rot);
        self.simd(0x0E); // mask
        self.simd(0x52); // v128.bitselect(rot_val, cur, mask)
        self.local_set(tmp_m);

        self.local_get(dmem);
        self.local_get(tmp_m);
        self.v128_store64_lane0(0, 4088);

        self.local_get(dmem);
        self.local_get(tmp_m);
        self.simd(0x5B); // v128.store64_lane lane=1
        self.memarg(0, 0);
        self.op(1);
    }

    #[inline(never)]
    fn emit_lw_wrap(&mut self, dmem: u32, da: u32) {
        self.emit_lw_wrap_core(dmem, da);
    }

    #[inline(never)]
    fn emit_sw_wrap(&mut self, dmem: u32, da: u32, val: u32) {
        self.emit_sw_wrap_core(dmem, da, val);
    }

    #[inline(never)]
    fn emit_ld_wrap(&mut self, dmem: u32, da: u32) {
        self.emit_ld_wrap_core(dmem, da);
    }

    #[inline(never)]
    fn emit_sd_wrap(&mut self, dmem: u32, da: u32, val: u32) {
        self.emit_sd_wrap_core(dmem, da, val, L_VT, L_VP0);
    }

    // ---- Call-free inline cold/wrap core emitters ----

    #[inline(never)]
    fn emit_lqv_unalign_core(&mut self, dmem: u32, da: u32, old_vpr: Option<u32>, vpr_off: u32, tmp_i: u32, tmp_v: u32) {
        let mask_ptr = crate::rsp::lqv_mask_table_ptr();
        let shl_ptr = crate::rsp::srv_swiz_table_ptr();
        self.local_get(dmem);
        self.local_get(da);
        self.i32_const(!15i32);
        self.op(0x71);
        self.op(0x6A);
        self.v128_load(0, 0);
        self.i32_const(256);
        self.local_get(da);
        self.i32_const(15);
        self.op(0x71);
        self.i32_const(4);
        self.op(0x74);
        self.local_tee(tmp_i); // m << 4
        self.op(0x6B); // (16 - m) << 4
        self.v128_load(4, shl_ptr);
        self.simd(0x0E); // i8x16.swizzle
        if let Some(ov) = old_vpr {
            self.local_get(ov);
            self.local_get(ov);
        } else {
            self.local_get(L_RSP);
            self.v128_load(2, vpr_off);
            self.local_tee(tmp_v);
            self.local_get(tmp_v);
        }
        self.i8x16_shuffle(SHUF_BSWAP16);
        self.local_get(tmp_i);
        self.v128_load(4, mask_ptr);
        self.simd(0x52); // v128.bitselect
        self.local_tee(tmp_v);
        self.local_get(tmp_v);
        self.i8x16_shuffle(SHUF_BSWAP16);
    }

    #[inline(never)]
    fn emit_sqv_unalign_core(&mut self, dmem: u32, da: u32, val: u32, tmp_addr: u32, tmp_rem: u32) {
        let mask_ptr = crate::rsp::lqv_mask_table_ptr();
        let shr_ptr = crate::rsp::lrv_swiz_table_ptr();
        self.local_get(dmem);
        self.local_get(da);
        self.i32_const(!15i32);
        self.op(0x71);
        self.op(0x6A);
        self.local_tee(tmp_addr);
        self.local_get(tmp_addr);
        self.v128_load(0, 0);
        self.local_get(val);
        self.local_get(val);
        self.i8x16_shuffle(SHUF_BSWAP16);
        self.i32_const(16);
        self.local_get(da);
        self.i32_const(15);
        self.op(0x71);
        self.op(0x6B);
        self.i32_const(4);
        self.op(0x74);
        self.local_tee(tmp_rem); // (16 - m) << 4
        self.v128_load(4, shr_ptr);
        self.simd(0x0E); // i8x16.swizzle
        self.local_get(tmp_rem);
        self.v128_load(4, mask_ptr);
        self.simd(0x52); // v128.bitselect
        self.v128_store(0, 0);
    }

    #[inline(never)]
    fn emit_lrv_core(&mut self, dmem: u32, da: u32, e_loc_or_const: Result<u32, i32>, old_vpr: Option<u32>, vpr_off: u32, tmp_m: u32, tmp_v: u32) {
        let mask_ptr = crate::rsp::lqv_mask_table_ptr();
        let swiz_ptr = crate::rsp::lrv_swiz_table_ptr();
        self.local_get(da);
        self.i32_const(15);
        self.op(0x71);
        match e_loc_or_const {
            Ok(eloc) => {
                self.local_get(eloc);
                self.op(0x6B);
            }
            Err(ec) if ec != 0 => {
                self.i32_const(ec);
                self.op(0x6B);
            }
            _ => {}
        }
        self.local_tee(tmp_m);
        self.i32_const(0);
        self.op(0x4A); // gt_s (m_eff > 0)
        self.op(0x04);
        self.op(0x7B); // if (result v128)
        self.local_get(tmp_m);
        self.i32_const(4);
        self.op(0x74);
        self.local_set(tmp_m); // m_eff << 4
        if let Some(ov) = old_vpr {
            self.local_get(ov);
            self.local_get(ov);
        } else {
            self.local_get(L_RSP);
            self.v128_load(2, vpr_off);
            self.local_tee(tmp_v);
            self.local_get(tmp_v);
        }
        self.i8x16_shuffle(SHUF_BSWAP16);
        self.local_get(dmem);
        self.local_get(da);
        self.i32_const(!15i32);
        self.op(0x71);
        self.op(0x6A);
        self.v128_load(0, 0);
        self.local_get(tmp_m);
        self.v128_load(4, swiz_ptr);
        self.simd(0x0E); // i8x16.swizzle
        self.local_get(tmp_m);
        self.v128_load(4, mask_ptr);
        self.simd(0x52); // v128.bitselect
        self.local_tee(tmp_v);
        self.local_get(tmp_v);
        self.i8x16_shuffle(SHUF_BSWAP16);
        self.op(0x05);
        if let Some(ov) = old_vpr {
            self.local_get(ov);
        } else {
            self.local_get(L_RSP);
            self.v128_load(2, vpr_off);
        }
        self.op(0x0B);
    }

    #[inline(never)]
    fn emit_lw_wrap_core(&mut self, dmem: u32, da: u32) {
        self.local_get(dmem);
        self.local_get(da);
        self.op(0x6A);
        self.i32_load8_u(0);
        self.i32_const(24);
        self.op(0x74);
        for (k, sh) in [(1i32, 16i32), (2, 8), (3, 0)] {
            self.local_get(dmem);
            self.local_get(da);
            self.i32_const(k);
            self.op(0x6A);
            self.i32_const(0xFFF);
            self.op(0x71);
            self.op(0x6A);
            self.i32_load8_u(0);
            if sh != 0 {
                self.i32_const(sh);
                self.op(0x74);
            }
            self.op(0x72);
        }
    }

    #[inline(never)]
    fn emit_sw_wrap_core(&mut self, dmem: u32, da: u32, val: u32) {
        for (k, sh) in [(0i32, 24i32), (1, 16), (2, 8), (3, 0)] {
            self.local_get(dmem);
            self.local_get(da);
            if k != 0 {
                self.i32_const(k);
                self.op(0x6A);
                self.i32_const(0xFFF);
                self.op(0x71);
            }
            self.op(0x6A);
            self.local_get(val);
            if sh != 0 {
                self.i32_const(sh);
                self.op(0x76);
            }
            self.i32_store8(0);
        }
    }

    #[inline(never)]
    fn emit_div_calc_core(&mut self, div_in: u32, flags: Option<u32>, known_sqrt: bool, known_dp: Option<bool>, data: u32, shift: u32) {
        let rcp_ptr = crate::rsp::rcp_rom_ptr();
        let rsq_ptr = crate::rsp::rsq_rom_ptr();
        self.local_get(div_in);
        self.i32_const(0x8000);
        self.op(0x6A);
        self.i32_const(!0x8000i32);
        self.op(0x71);
        self.op(0x45); // eqz
        self.op(0x04);
        self.op(0x7F);
        self.i32_const(0x7FFF_FFFF);
        self.i32_const(-0x0001_0000);
        self.local_get(div_in);
        self.op(0x45);
        self.op(0x1B);
        self.op(0x05);
        // Branchless `data`
        match (flags, known_dp) {
            (None, Some(false)) => {
                self.i32_const(0);
                self.local_get(div_in);
                self.op(0x6B);
                self.local_get(div_in);
                self.local_get(div_in);
                self.i32_const(0);
                self.op(0x48);
                self.op(0x1B);
            }
            _ => {
                self.local_get(div_in);
                self.i32_const(-1);
                self.op(0x73); // !div_in
                self.i32_const(0);
                self.local_get(div_in);
                self.op(0x6B); // -div_in
                self.local_get(div_in);
                self.local_get(div_in);
                self.i32_const(0);
                self.op(0x48);
                self.op(0x1B); // abs(div_in)
                if let Some(fl) = flags {
                    self.local_get(fl);
                    self.i32_const(1);
                    self.op(0x71);
                    self.local_get(div_in);
                    self.i32_const(-32768);
                    self.op(0x48);
                    self.op(0x71);
                } else if known_dp == Some(true) {
                    self.local_get(div_in);
                    self.i32_const(-32768);
                    self.op(0x48);
                } else {
                    // dynamic dp currently in `shift` (caller's L_T2)
                    self.local_get(shift);
                    self.local_get(div_in);
                    self.i32_const(-32768);
                    self.op(0x48);
                    self.op(0x71);
                }
                self.op(0x1B);
            }
        }
        self.local_tee(data);
        self.op(0x67); // i32.clz
        self.local_set(shift);

        let emit_lookup = |w: &mut Self, is_sqrt: bool| {
            w.local_get(data);
            w.local_get(shift);
            w.op(0x74);
            w.i32_const(21);
            w.op(0x76);
            if is_sqrt {
                w.i32_const(0x3FC);
                w.op(0x71);
                w.local_get(shift);
                w.i32_const(1);
                w.op(0x71);
                w.i32_const(1);
                w.op(0x74);
                w.op(0x72);
                w.i32_load16_u(1, rsq_ptr);
            } else {
                w.i32_const(0x3FE);
                w.op(0x71);
                w.i32_load16_u(1, rcp_ptr);
            }
            w.i32_const(14);
            w.op(0x74);
            w.i32_const(0x4000_0000);
            w.op(0x72);
            w.local_get(shift);
            w.i32_const(31);
            w.op(0x73);
            if is_sqrt {
                w.i32_const(1);
                w.op(0x76);
            }
            w.op(0x76);
        };
        if let Some(fl) = flags {
            self.local_get(fl);
            self.i32_const(2);
            self.op(0x71);
            self.op(0x04);
            self.op(0x7F);
            emit_lookup(self, true);
            self.op(0x05);
            emit_lookup(self, false);
            self.op(0x0B);
        } else {
            emit_lookup(self, known_sqrt);
        }
        self.local_get(div_in);
        self.i32_const(31);
        self.op(0x75);
        self.op(0x73);
        self.op(0x0B);
    }

    #[inline(never)]
    fn emit_vadd_sub_carry_vd_core(&mut self, is_add: bool, vs: u32, vt: u32, mask: u32, tmp_vp0: u32) {
        if is_add {
            self.local_get(vs);
            self.local_get(vt);
            self.simd(0x96); // min_s
            self.local_get(mask);
            self.simd(0x92); // sub_sat_s
            self.local_get(vs);
            self.local_get(vt);
            self.simd(0x98); // max_s
            self.simd(0x8F); // add_sat_s
        } else {
            self.local_get(vs);
            self.i16x8_splat_const(-32768);
            self.simd(0x2D);
            self.local_set(tmp_vp0);
            self.local_get(vs);
            self.local_get(mask);
            self.local_get(tmp_vp0);
            self.simd(0x4F);
            self.simd(0x8E);
            self.local_get(vt);
            self.local_get(mask);
            self.local_get(tmp_vp0);
            self.simd(0x4E);
            self.simd(0x92);
            self.simd(0x92);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_vcl_core(
        &mut self,
        vs: u32,
        vt: u32,
        vco_lo: u32,
        vco_hi: u32,
        vce: u32,
        vcc_lo: u32,
        vcc_hi: u32,
        t_sum: u32,
        t_zsum: u32,
        t_nocarry: u32,
    ) {
        self.local_get(vs);
        self.local_get(vt);
        self.simd(0x8E);
        self.local_set(t_sum);

        self.local_get(t_sum);
        self.i16x8_splat_const(0);
        self.simd(0x2D);
        self.local_set(t_zsum);

        self.local_get(t_sum);
        self.local_get(vs);
        self.simd(0x36); // ge_u = no_carry
        self.local_set(t_nocarry);

        // new_cc_lo
        self.local_get(vce);
        self.local_get(t_zsum);
        self.local_get(t_zsum);
        self.local_get(t_nocarry);
        self.simd(0x51);
        self.simd(0x52);
        self.local_get(vcc_lo);
        self.local_get(vco_lo);
        self.local_get(vco_hi);
        self.simd(0x4F);
        self.simd(0x52);
        self.local_set(vcc_lo);

        // new_cc_hi
        self.local_get(vs);
        self.local_get(vt);
        self.simd(0x36);
        self.local_get(vcc_hi);
        self.local_get(vco_lo);
        self.local_get(vco_hi);
        self.simd(0x50);
        self.simd(0x4D);
        self.simd(0x52);
        self.local_set(vcc_hi);
    }

    #[inline(always)]
    fn flags_clear(&mut self) {
        self.vcc_lo_cached = false;
        self.vcc_hi_cached = false;
        self.vch_co_ce_cached = false;
        self.vco_lo_cached = false;
        self.vco_mem_zero = false;
        self.vce_mem_zero = false;
        self.div_dp_state = None;
        self.div_in_hi_cached = false;
        self.div_out_cached = false;
    }

    #[inline(always)]
    fn vcache_invalidate_nonpinned(&mut self) {
        for i in self.vcache_pin..VC_SLOTS {
            self.vcache[i] = 0xFF;
            self.vcache_dirty[i] = false;
        }
    }

    #[inline(always)]
    fn vcache_clear(&mut self) {
        self.vcache = [0xFF; VC_SLOTS];
        self.vcache_dirty = [false; VC_SLOTS];
        self.vcache_mut = [false; VC_SLOTS];
        self.vcache_pin = 0;
        self.vcache_rr = 0;
        self.read_later = 0;
        self.vpr_overwritten_later = 0;
        self.flags_clear();
    }

    #[inline(always)]
    fn vcache_mut_find(&self, v: usize) -> Option<u32> {
        let target = v as u8;
        for i in 0..self.vcache_pin {
            if self.vcache_mut[i] && self.vcache[i] == target {
                return Some(L_VC_BASE + i as u32);
            }
        }
        None
    }

    fn vcache_flush_mut(&mut self) {
        for i in 0..self.vcache_pin {
            if self.vcache_mut[i] {
                let v = self.vcache[i] as u32;
                self.local_get(L_RSP);
                self.local_get(L_VC_BASE + i as u32);
                self.v128_store(2, Rsp::OFF_VPR + v * 16);
            }
        }
    }

    fn vcache_reload_mut(&mut self) {
        for i in 0..self.vcache_pin {
            if self.vcache_mut[i] {
                let v = self.vcache[i] as u32;
                self.local_get(L_RSP);
                self.v128_load(2, Rsp::OFF_VPR + v * 16);
                self.local_set(L_VC_BASE + i as u32);
            }
        }
    }

    #[inline(always)]
    fn gcache_clear(&mut self) {
        self.gcache = [0xFF; GC_SLOTS];
        self.gcache_dirty = [false; GC_SLOTS];
        self.gcache_mut = [false; GC_SLOTS];
        self.gcache_pin = 0;
        self.gcache_rr = 0;
        self.gpr_read_later = 0;
        self.gpr_overwritten_later = 0;
    }

    #[inline(always)]
    fn gcache_invalidate_nonpinned(&mut self) {
        for i in self.gcache_pin..GC_SLOTS {
            self.gcache[i] = 0xFF;
            self.gcache_dirty[i] = false;
        }
    }

    #[inline(always)]
    fn gcache_mut_find(&self, r: usize) -> Option<u32> {
        let target = r as u8;
        for i in 0..self.gcache_pin {
            if self.gcache_mut[i] && self.gcache[i] == target {
                return Some(L_GC_BASE + i as u32);
            }
        }
        None
    }

    fn gcache_flush_mut(&mut self) {
        for i in 0..self.gcache_pin {
            if self.gcache_mut[i] {
                let r = self.gcache[i] as u32;
                self.local_get(L_RSP);
                self.local_get(L_GC_BASE + i as u32);
                self.i32_store(2, Rsp::OFF_GPR + r * 4);
            }
        }
    }

    fn gcache_reload_mut(&mut self) {
        for i in 0..self.gcache_pin {
            if self.gcache_mut[i] {
                let r = self.gcache[i] as u32;
                self.local_get(L_RSP);
                self.i32_load(2, Rsp::OFF_GPR + r * 4);
                self.local_set(L_GC_BASE + i as u32);
            }
        }
    }

    fn vcache_flush_slot(&mut self, i: usize) {
        if self.vcache_dirty[i] {
            let v = self.vcache[i] as u32;
            self.local_get(L_RSP);
            self.local_get(L_VC_BASE + i as u32);
            self.v128_store(2, Rsp::OFF_VPR + v * 16);
            self.vcache_dirty[i] = false;
        }
    }

    #[inline(never)]
    fn vcache_flush_one(&mut self, v: usize) {
        let target = v as u8;
        for i in self.vcache_pin..VC_SLOTS {
            if self.vcache[i] == target {
                self.vcache_flush_slot(i);
            }
        }
    }

    /// Spill `v` to memory if currently dirty, WITHOUT clearing `vcache_dirty`
    /// (safe inside cold `else` branches so control-flow merge keeps identical cache state).
    fn vcache_spill_cold_one(&mut self, v: usize) {
        let target = v as u8;
        for i in self.vcache_pin..VC_SLOTS {
            if self.vcache[i] == target && self.vcache_dirty[i] {
                self.local_get(L_RSP);
                self.local_get(L_VC_BASE + i as u32);
                self.v128_store(2, Rsp::OFF_VPR + (v as u32) * 16);
            }
        }
    }

    fn vcache_flush_all(&mut self) {
        for i in self.vcache_pin..VC_SLOTS {
            self.vcache_flush_slot(i);
        }
    }

    fn gcache_flush_slot(&mut self, i: usize) {
        if self.gcache_dirty[i] {
            let r = self.gcache[i] as u32;
            self.local_get(L_RSP);
            self.local_get(L_GC_BASE + i as u32);
            self.i32_store(2, Rsp::OFF_GPR + r * 4);
            self.gcache_dirty[i] = false;
        }
    }

    fn gcache_flush_all(&mut self) {
        for i in self.gcache_pin..GC_SLOTS {
            self.gcache_flush_slot(i);
        }
    }

    #[inline(always)]
    fn gcache_want(&self, r: usize) -> bool {
        r != 0 && self.gcache_pin < GC_SLOTS && (self.gpr_read_later & (1u32 << r)) != 0
    }

    #[inline(always)]
    fn gcache_can_defer(&self, r: usize) -> bool {
        self.gcache_want(r) && (self.gpr_overwritten_later & (1u32 << r)) != 0
    }

    #[inline(always)]
    fn gcache_find(&self, r: usize) -> Option<u32> {
        let target = r as u8;
        for i in 0..GC_SLOTS {
            if self.gcache[i] == target {
                return Some(L_GC_BASE + i as u32);
            }
        }
        None
    }

    #[inline(always)]
    fn gcache_invalidate(&mut self, r: usize) {
        let target = r as u8;
        for i in self.gcache_pin..GC_SLOTS {
            if self.gcache[i] == target {
                self.gcache[i] = 0xFF;
                self.gcache_dirty[i] = false;
            }
        }
    }

    #[inline(never)]
    fn gcache_alloc_inner(&mut self, r: usize, dirty: bool) -> u32 {
        let target = r as u8;
        for i in 0..GC_SLOTS {
            if self.gcache[i] == target {
                if i >= self.gcache_pin {
                    self.gcache_dirty[i] = dirty;
                }
                return L_GC_BASE + i as u32;
            }
        }
        let pin = self.gcache_pin;
        for i in pin..GC_SLOTS {
            if self.gcache[i] == 0xFF {
                self.gcache[i] = target;
                self.gcache_dirty[i] = dirty;
                return L_GC_BASE + i as u32;
            }
        }
        // Prefer evicting a dead register (not read later in this block) over a live one.
        for i in pin..GC_SLOTS {
            let prev = self.gcache[i];
            if prev < 32 && (self.gpr_read_later & (1u32 << prev)) == 0 {
                self.gcache_flush_slot(i);
                self.gcache[i] = target;
                self.gcache_dirty[i] = dirty;
                return L_GC_BASE + i as u32;
            }
        }
        let span = GC_SLOTS - pin;
        let off = self.gcache_rr % span;
        self.gcache_rr = (off + 1) % span;
        let i = pin + off;
        self.gcache_flush_slot(i);
        self.gcache[i] = target;
        self.gcache_dirty[i] = dirty;
        L_GC_BASE + i as u32
    }

    fn gcache_alloc(&mut self, r: usize) -> u32 {
        self.gcache_alloc_inner(r, false)
    }

    #[inline(always)]
    fn vcache_want(&self, v: usize) -> bool {
        self.vcache_pin < VC_SLOTS && (self.read_later & (1u32 << v)) != 0
    }

    #[inline(always)]
    fn vcache_can_defer(&self, v: usize) -> bool {
        self.vcache_want(v) && (self.vpr_overwritten_later & (1u32 << v)) != 0
    }

    #[inline(never)]
    fn vcache_find(&self, v: usize) -> Option<u32> {
        let target = v as u8;
        for i in 0..VC_SLOTS {
            if self.vcache[i] == target {
                return Some(L_VC_BASE + i as u32);
            }
        }
        None
    }

    #[inline(never)]
    fn vcache_invalidate(&mut self, v: usize) {
        let target = v as u8;
        for i in self.vcache_pin..VC_SLOTS {
            if self.vcache[i] == target {
                self.vcache[i] = 0xFF;
                self.vcache_dirty[i] = false;
            }
        }
    }

    #[inline(never)]
    fn vcache_alloc_inner(&mut self, v: usize, dirty: bool) -> u32 {
        let target = v as u8;
        for i in 0..VC_SLOTS {
            if self.vcache[i] == target {
                if i >= self.vcache_pin {
                    self.vcache_dirty[i] = dirty;
                }
                return L_VC_BASE + i as u32;
            }
        }
        let pin = self.vcache_pin;
        for i in pin..VC_SLOTS {
            if self.vcache[i] == 0xFF {
                self.vcache[i] = target;
                self.vcache_dirty[i] = dirty;
                return L_VC_BASE + i as u32;
            }
        }
        // Prefer evicting a dead clean/dirty register (not read later in this block) over a live one.
        for i in pin..VC_SLOTS {
            let prev = self.vcache[i];
            if prev < 32 && (self.read_later & (1u32 << prev)) == 0 {
                self.vcache_flush_slot(i);
                self.vcache[i] = target;
                self.vcache_dirty[i] = dirty;
                return L_VC_BASE + i as u32;
            }
        }
        let span = VC_SLOTS - pin;
        let off = self.vcache_rr % span;
        self.vcache_rr = (off + 1) % span;
        let i = pin + off;
        self.vcache_flush_slot(i);
        self.vcache[i] = target;
        self.vcache_dirty[i] = dirty;
        L_VC_BASE + i as u32
    }

    fn vcache_alloc(&mut self, v: usize) -> u32 {
        self.vcache_alloc_inner(v, false)
    }

    #[inline(never)]
    fn op(&mut self, byte: u8) {
        self.b.push(byte);
    }

    #[inline(never)]
    fn uleb(&mut self, mut v: u32) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.b.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    #[inline(never)]
    fn sleb(&mut self, mut v: i32) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
            if !done {
                byte |= 0x80;
            }
            self.b.push(byte);
            if done {
                break;
            }
        }
    }

    #[inline(never)]
    fn i32_const(&mut self, v: i32) {
        self.op(0x41);
        self.sleb(v);
    }

    #[inline(never)]
    fn local_get(&mut self, idx: u32) {
        self.op(0x20);
        self.uleb(idx);
    }

    #[inline(never)]
    fn local_set(&mut self, idx: u32) {
        self.op(0x21);
        self.uleb(idx);
    }

    #[inline(never)]
    fn local_tee(&mut self, idx: u32) {
        self.op(0x22);
        self.uleb(idx);
    }

    #[inline(never)]
    fn memarg(&mut self, align: u32, offset: u32) {
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_load(&mut self, align: u32, offset: u32) {
        self.op(0x28);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn i32_load8_s(&mut self, offset: u32) {
        self.op(0x2C);
        self.memarg(0, offset);
    }

    #[inline(never)]
    fn i32_load8_u(&mut self, offset: u32) {
        self.op(0x2D);
        self.memarg(0, offset);
    }

    #[inline(never)]
    fn i32_load16_s(&mut self, align: u32, offset: u32) {
        self.op(0x2E);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn i32_load16_u(&mut self, align: u32, offset: u32) {
        self.op(0x2F);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn i32_store(&mut self, align: u32, offset: u32) {
        self.op(0x36);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn i32_store8(&mut self, offset: u32) {
        self.op(0x3A);
        self.memarg(0, offset);
    }

    #[inline(never)]
    fn i32_store16(&mut self, align: u32, offset: u32) {
        self.op(0x3B);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn simd(&mut self, subop: u32) {
        self.op(0xFD);
        self.uleb(subop);
    }

    #[inline(never)]
    fn v128_load(&mut self, align: u32, offset: u32) {
        self.simd(0x00);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn v128_load16_splat(&mut self, align: u32, offset: u32) {
        self.simd(0x08);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn v128_store(&mut self, align: u32, offset: u32) {
        self.simd(0x0B);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn v128_const(&mut self, bytes: [u8; 16]) {
        self.simd(0x0C);
        self.b.extend_from_slice(&bytes);
    }

    #[inline(never)]
    fn i8x16_shuffle(&mut self, lanes: [u8; 16]) {
        self.simd(0x0D);
        self.b.extend_from_slice(&lanes);
    }

    #[inline(never)]
    fn v128_load64_zero(&mut self, align: u32, offset: u32) {
        self.simd(0x5D);
        self.memarg(align, offset);
    }

    #[inline(never)]
    fn v128_store64_lane0(&mut self, align: u32, offset: u32) {
        self.simd(0x5B);
        self.memarg(align, offset);
        self.op(0);
    }

    #[inline(never)]
    fn i16x8_splat_const(&mut self, v: i16) {
        let [lo, hi] = v.to_le_bytes();
        self.v128_const([lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi, lo, hi]);
    }

    #[inline(never)]
    fn i32x4_splat_const(&mut self, v: i32) {
        let [b0, b1, b2, b3] = v.to_le_bytes();
        self.v128_const([b0, b1, b2, b3, b0, b1, b2, b3, b0, b1, b2, b3, b0, b1, b2, b3]);
    }

    #[inline(never)]
    fn br(&mut self, depth: u32) {
        self.op(0x0C);
        self.uleb(depth);
    }

    #[inline(never)]
    fn br_if(&mut self, depth: u32) {
        self.op(0x0D);
        self.uleb(depth);
    }

    /// Call helper for memory-only instructions (`LWC2`/`SWC2`) that never touch
    /// `VCO`/`VCC`/`VCE` or `div_dp`, preserving block-local SIMD flag caches.
    #[inline(never)]
    fn call_helper_mem(&mut self, instr: u32) {
        self.gcache_flush_all();
        self.gcache_flush_mut();
        self.vcache_flush_mut();
        self.local_get(L_RSP);
        self.i32_const(instr as i32);
        self.op(0x10);
        self.uleb(0); // imported func 0 = e.h
        self.vcache_reload_mut();
        self.gcache_reload_mut();
    }

    #[inline(never)]
    fn call_helper(&mut self, instr: u32) {
        self.call_helper_mem(instr);
        self.flags_clear();
    }

    // ---- RSP state helpers ----

    #[inline(never)]
    fn load_gpr(&mut self, r: usize) {
        if r == 0 {
            self.i32_const(0);
        } else if let Some(loc) = self.gcache_find(r) {
            self.local_get(loc);
        } else if self.gcache_want(r) {
            let loc = self.gcache_alloc(r);
            self.local_get(L_RSP);
            self.i32_load(2, Rsp::OFF_GPR + (r as u32) * 4);
            self.local_tee(loc);
        } else {
            self.local_get(L_RSP);
            self.i32_load(2, Rsp::OFF_GPR + (r as u32) * 4);
        }
    }

    #[inline(never)]
    fn store_gpr_begin(&mut self, r: usize) -> u8 {
        if self.gcache_mut_find(r).is_some() {
            return 1;
        }
        if self.gcache_can_defer(r) {
            return 2;
        }
        if (self.gpr_overwritten_later & (1u32 << r)) != 0
            && (self.gpr_read_later & (1u32 << r)) == 0
        {
            self.gcache_invalidate(r);
            return 0;
        }
        self.local_get(L_RSP);
        3
    }

    #[inline(never)]
    fn store_gpr_end(&mut self, r: usize, kind: u8) {
        match kind {
            1 => {
                if let Some(loc) = self.gcache_mut_find(r) {
                    self.local_set(loc);
                }
            }
            2 => {
                let loc = self.gcache_alloc_inner(r, true);
                self.local_set(loc);
            }
            _ => {
                if self.gcache_want(r) {
                    let loc = self.gcache_alloc(r);
                    self.local_tee(loc);
                } else {
                    self.gcache_invalidate(r);
                }
                self.i32_store(2, Rsp::OFF_GPR + (r as u32) * 4);
            }
        }
    }

    /// Emit code that stores the value computed by `f` into `gpr[r]` (no-op if `r == 0`).
    fn store_gpr<F: FnOnce(&mut Self)>(&mut self, r: usize, f: F) {
        if r == 0 {
            return;
        }
        let kind = self.store_gpr_begin(r);
        if kind == 0 {
            return;
        }
        f(self);
        self.store_gpr_end(r, kind);
    }

    #[inline(never)]
    fn load_vpr(&mut self, v: usize) {
        if let Some(loc) = self.vcache_find(v) {
            self.local_get(loc);
        } else if self.vcache_want(v) {
            let loc = self.vcache_alloc(v);
            self.local_get(L_RSP);
            self.v128_load(2, Rsp::OFF_VPR + (v as u32) * 16);
            self.local_tee(loc);
        } else {
            self.local_get(L_RSP);
            self.v128_load(2, Rsp::OFF_VPR + (v as u32) * 16);
        }
    }

    /// Read `vpr[v]` from cache if hit, or from linear memory without mutating `vcache`
    /// (safe inside conditional Wasm branches).
    #[inline(never)]
    fn load_vpr_noalloc(&mut self, v: usize) {
        if let Some(loc) = self.vcache_find(v) {
            self.local_get(loc);
        } else {
            self.local_get(L_RSP);
            self.v128_load(2, Rsp::OFF_VPR + (v as u32) * 16);
        }
    }

    /// Store of the `v128` on top of stack (with `L_RSP` beneath it) to `vpr[vd]`.
    /// When `vd` is read later AND proven overwritten later in the same basic block before
    /// any helper call or memory-only VPR access, keeps `vd` strictly in its Wasm SIMD local
    /// and skips the 16-byte memory store (`write-back` deferred store).
    #[inline(never)]
    fn store_vpr_tos(&mut self, vd: usize) {
        if let Some(loc) = self.vcache_mut_find(vd) {
            self.local_set(loc);
            self.op(0x1A); // drop L_RSP
            return;
        }
        if self.vcache_can_defer(vd) {
            let loc = self.vcache_alloc_inner(vd, true);
            self.local_set(loc);
            self.op(0x1A); // drop L_RSP
            return;
        }
        if self.vcache_want(vd) {
            let loc = self.vcache_alloc(vd);
            self.local_tee(loc);
        } else {
            self.vcache_invalidate(vd);
        }
        self.v128_store(2, Rsp::OFF_VPR + (vd as u32) * 16);
    }

    #[inline(never)]
    fn load_vte(&mut self, vt: usize, e: usize) {
        let base = Rsp::OFF_VPR + (vt as u32) * 16;
        let e = e & 15;
        if e < 2 {
            self.load_vpr(vt);
        } else if e >= 8 {
            if let Some(loc) = self.vcache_find(vt) {
                let b0 = ((e & 7) * 2) as u8;
                let b1 = b0 + 1;
                self.local_get(loc);
                self.local_get(loc);
                self.i8x16_shuffle([
                    b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1, b0, b1,
                ]);
            } else {
                self.local_get(L_RSP);
                self.v128_load16_splat(1, base + ((e & 7) as u32) * 2);
            }
        } else {
            if let Some(loc) = self.vcache_find(vt) {
                self.local_get(loc);
                self.local_get(loc);
            } else if self.vcache_want(vt) {
                let loc = self.vcache_alloc(vt);
                self.local_get(L_RSP);
                self.v128_load(2, base);
                self.local_tee(loc);
                self.local_get(loc);
            } else {
                self.local_get(L_RSP);
                self.v128_load(2, base);
                self.local_tee(L_VT);
                self.local_get(L_VT);
            }
            let lanes = match e {
                2 => [0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13],
                3 => [2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15],
                4 => [0, 1, 0, 1, 0, 1, 0, 1, 8, 9, 8, 9, 8, 9, 8, 9],
                5 => [2, 3, 2, 3, 2, 3, 2, 3, 10, 11, 10, 11, 10, 11, 10, 11],
                6 => [4, 5, 4, 5, 4, 5, 4, 5, 12, 13, 12, 13, 12, 13, 12, 13],
                _ => [6, 7, 6, 7, 6, 7, 6, 7, 14, 15, 14, 15, 14, 15, 14, 15],
            };
            self.i8x16_shuffle(lanes);
        }
    }

    /// Write scalar 16-bit lane `val_loc` into `vpr[vd][lane]` without invalidating
    /// pinned or cached SIMD locals (`i16x8.replace_lane`).
    #[inline(never)]
    fn store_vpr_lane(&mut self, vd: usize, lane: usize, val_loc: u32) {
        if let Some(loc) = self.vcache_mut_find(vd) {
            self.local_get(loc);
            self.local_get(val_loc);
            self.simd(0x1A); // i16x8.replace_lane
            self.op(lane as u8);
            self.local_set(loc);
            return;
        }
        let target = vd as u8;
        for i in self.vcache_pin..VC_SLOTS {
            if self.vcache[i] == target {
                let loc = L_VC_BASE + i as u32;
                self.local_get(loc);
                self.local_get(val_loc);
                self.simd(0x1A); // i16x8.replace_lane
                self.op(lane as u8);
                self.local_set(loc);
                if !self.vcache_dirty[i] {
                    self.local_get(L_RSP);
                    self.local_get(val_loc);
                    self.i32_store16(1, Rsp::OFF_VPR + (vd as u32) * 16 + (lane as u32) * 2);
                }
                return;
            }
        }
        self.local_get(L_RSP);
        self.local_get(val_loc);
        self.i32_store16(1, Rsp::OFF_VPR + (vd as u32) * 16 + (lane as u32) * 2);
    }

    /// Write packed 32-bit lane `val_loc` (`[be16(b0,b1), be16(b2,b3)]`) into `vpr[vd]`
    /// at 4-byte-aligned `lane32` (`e = 0, 4, 8, 12`) without invalidating pinned/cached VPRs.
    #[inline(never)]
    fn store_vpr_lane32(&mut self, vd: usize, lane32: usize, val_loc: u32) {
        if let Some(loc) = self.vcache_mut_find(vd) {
            self.local_get(loc);
            self.local_get(val_loc);
            self.simd(0x1C); // i32x4.replace_lane
            self.op(lane32 as u8);
            self.local_set(loc);
            return;
        }
        let target = vd as u8;
        for i in self.vcache_pin..VC_SLOTS {
            if self.vcache[i] == target {
                let loc = L_VC_BASE + i as u32;
                self.local_get(loc);
                self.local_get(val_loc);
                self.simd(0x1C); // i32x4.replace_lane
                self.op(lane32 as u8);
                self.local_set(loc);
                if !self.vcache_dirty[i] {
                    self.local_get(L_RSP);
                    self.local_get(val_loc);
                    self.i32_store(1, Rsp::OFF_VPR + (vd as u32) * 16 + (lane32 as u32) * 4);
                }
                return;
            }
        }
        self.local_get(L_RSP);
        self.local_get(val_loc);
        self.i32_store(1, Rsp::OFF_VPR + (vd as u32) * 16 + (lane32 as u32) * 4);
    }

    /// Push a `v128` 8x16-bit lane mask from the 8-bit integer (`0..255`) on top of stack.
    #[inline(never)]
    fn emit_mask_from_u8_tos(&mut self) {
        // stack: [bits_u8: i32] -> [mask: v128] via 256x16 static table (2 ops vs 5 SIMD ops)
        let tbl = crate::rsp::mask8_table_ptr();
        self.i32_const(4);
        self.op(0x74); // i32.shl 4
        self.v128_load(4, tbl);
    }

    /// Compute `(gpr[rs] + simm) & 0xFFF` into `L_T0`.
    #[inline(never)]
    fn emit_dmem_addr(&mut self, rs: usize, simm: i32) {
        self.load_gpr(rs);
        if simm != 0 {
            self.i32_const(simm);
            self.op(0x6A); // i32.add
        }
        self.i32_const(0xFFF);
        self.op(0x71); // i32.and
        self.local_set(L_T0);
    }

    /// Byte-swap `i32` in `loc` (big-endian <-> little-endian), leaving result on stack.
    #[inline(never)]
    fn emit_bswap32_local(&mut self, loc: u32) {
        // (rotl(x, 8) & 0x00FF00FF) | (rotl(x, 24) & 0xFF00FF00)
        self.local_get(loc);
        self.i32_const(8);
        self.op(0x77); // i32.rotl
        self.i32_const(0x00FF_00FF);
        self.op(0x71); // i32.and

        self.local_get(loc);
        self.i32_const(24);
        self.op(0x77); // i32.rotl
        self.i32_const(0xFF00_FF00u32 as i32);
        self.op(0x71); // i32.and
        self.op(0x72); // i32.or
    }

    /// Emit one guaranteed-safe, non-branch RSP instruction.
    /// `dead_vd`: caller proved `vpr[vd]` is overwritten later in this basic block before any read.
    /// `dead_accl`: caller proved `L_ACCL` is overwritten later in this basic block before any read.
    /// `vco_zero`: caller proved `rsp.vco == 0` on entry to this instruction.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_instr(
        &mut self,
        instr: u32,
        dead_vd: bool,
        dead_accl: bool,
        dead_acchm: bool,
        vco_zero: bool,
        accl_zero: bool,
        dead_vco_vce: bool,
        dead_vcc: bool,
    ) {
        if instr == 0 {
            return;
        }
        let op = instr >> 26;
        let rs = ((instr >> 21) & 31) as usize;
        let rt = ((instr >> 16) & 31) as usize;
        let rd = ((instr >> 11) & 31) as usize;
        let simm = instr as i16 as i32;
        let uimm = (instr & 0xFFFF) as i32;

        match op {
            0 => {
                if rd == 0 {
                    return;
                }
                let sa = ((instr >> 6) & 31) as i32;
                let funct = instr & 63;
                self.store_gpr(rd, |w| match funct {
                    0x00 => {
                        w.load_gpr(rt);
                        w.i32_const(sa);
                        w.op(0x74); // shl
                    }
                    0x02 => {
                        w.load_gpr(rt);
                        w.i32_const(sa);
                        w.op(0x76); // shr_u
                    }
                    0x03 => {
                        w.load_gpr(rt);
                        w.i32_const(sa);
                        w.op(0x75); // shr_s
                    }
                    0x04 => {
                        w.load_gpr(rt);
                        w.load_gpr(rs);
                        w.op(0x74); // Wasm i32.shl masks shift by 31
                    }
                    0x06 => {
                        w.load_gpr(rt);
                        w.load_gpr(rs);
                        w.op(0x76);
                    }
                    0x07 => {
                        w.load_gpr(rt);
                        w.load_gpr(rs);
                        w.op(0x75);
                    }
                    0x20 | 0x21 => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x6A);
                    }
                    0x22 | 0x23 => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x6B);
                    }
                    0x24 => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x71);
                    }
                    0x25 => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x72);
                    }
                    0x26 => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x73);
                    }
                    0x27 => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x72);
                        w.i32_const(-1);
                        w.op(0x73);
                    }
                    0x2A => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x48); // lt_s
                    }
                    0x2B => {
                        w.load_gpr(rs);
                        w.load_gpr(rt);
                        w.op(0x49); // lt_u
                    }
                    _ => w.i32_const(0),
                });
            }
            8 | 9 => self.store_gpr(rt, |w| {
                w.load_gpr(rs);
                if simm != 0 {
                    w.i32_const(simm);
                    w.op(0x6A);
                }
            }),
            0x0A => self.store_gpr(rt, |w| {
                w.load_gpr(rs);
                w.i32_const(simm);
                w.op(0x48); // lt_s
            }),
            0x0B => self.store_gpr(rt, |w| {
                w.load_gpr(rs);
                w.i32_const(simm);
                w.op(0x49); // lt_u
            }),
            0x0C => self.store_gpr(rt, |w| {
                w.load_gpr(rs);
                w.i32_const(uimm);
                w.op(0x71);
            }),
            0x0D => self.store_gpr(rt, |w| {
                w.load_gpr(rs);
                w.i32_const(uimm);
                w.op(0x72);
            }),
            0x0E => self.store_gpr(rt, |w| {
                w.load_gpr(rs);
                w.i32_const(uimm);
                w.op(0x73);
            }),
            0x0F => self.store_gpr(rt, |w| {
                w.i32_const(((uimm as u32) << 16) as i32);
            }),
            0x10 => {
                // MFC0 c0..c15 and MTC0 c0/c1/c7 (does not touch accumulator)
                let rd = (instr >> 11) & 31;
                if rs == 0 {
                    if rd == 7 {
                        // SP_SEMAPHORE: returns previous value and sets semaphore = true even if rt == 0.
                        if rt != 0 {
                            self.local_get(L_RSP);
                            self.i32_load8_u(Rsp::OFF_SEMAPHORE);
                            self.local_set(L_T0);
                        }
                        self.local_get(L_RSP);
                        self.i32_const(1);
                        self.i32_store8(Rsp::OFF_SEMAPHORE);
                        if rt != 0 {
                            self.store_gpr(rt, |w| w.local_get(L_T0));
                        }
                    } else if rt != 0 {
                        match rd {
                            0 => self.store_gpr(rt, |w| {
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_MEM_ADDR);
                            }),
                            1 => self.store_gpr(rt, |w| {
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_DRAM_ADDR);
                            }),
                            2 | 3 => self.store_gpr(rt, |w| {
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_DMA_LEN);
                            }),
                            4 => self.store_gpr(rt, |w| {
                                // status | ((dma_remaining != 0) << 2) | ((pending_dir != 0) << 3)
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_STATUS);
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_DMA_REMAINING);
                                w.i32_const(0);
                                w.op(0x47); // ne
                                w.i32_const(2);
                                w.op(0x74); // shl 2
                                w.op(0x72); // or
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_PENDING_DIR);
                                w.i32_const(0);
                                w.op(0x47); // ne
                                w.i32_const(3);
                                w.op(0x74); // shl 3
                                w.op(0x72); // or
                            }),
                            5 => self.store_gpr(rt, |w| {
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_PENDING_DIR);
                                w.i32_const(0);
                                w.op(0x47);
                            }),
                            6 => self.store_gpr(rt, |w| {
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_DMA_REMAINING);
                                w.i32_const(0);
                                w.op(0x47);
                            }),
                            8..=11 => self.store_gpr(rt, |w| {
                                w.local_get(L_RSP);
                                w.i32_load(2, Rsp::OFF_DPC_REGS + (rd - 8) * 4);
                            }),
                            12..=15 => self.store_gpr(rt, |w| {
                                w.i32_const(0);
                            }),
                            _ => self.call_helper(instr),
                        }
                    }
                } else if rs == 4 {
                    match rd {
                        0 => {
                            self.local_get(L_RSP);
                            self.load_gpr(rt);
                            self.i32_const(0x1FF8);
                            self.op(0x71); // i32.and
                            self.i32_store(2, Rsp::OFF_LATCH_MEM_ADDR);
                        }
                        1 => {
                            self.local_get(L_RSP);
                            self.load_gpr(rt);
                            self.i32_const(0x00FF_FFF8);
                            self.op(0x71); // i32.and
                            self.i32_store(2, Rsp::OFF_LATCH_DRAM_ADDR);
                        }
                        7 => {
                            self.local_get(L_RSP);
                            self.i32_const(0);
                            self.i32_store8(Rsp::OFF_SEMAPHORE);
                        }
                        _ => self.call_helper(instr),
                    }
                } else {
                    self.call_helper(instr);
                }
            }
            0x12 => {
                if instr & (1 << 25) != 0 {
                    self.emit_vector_op(
                        instr,
                        dead_vd,
                        dead_accl,
                        dead_acchm,
                        vco_zero,
                        accl_zero,
                        dead_vco_vce,
                        dead_vcc,
                    );
                } else {
                    // MFC2 / CFC2 / MTC2 / CTC2 (does not touch accumulator)
                    let mv = (instr >> 21) & 31;
                    let rd = ((instr >> 11) & 31) as usize;
                    let e = ((instr >> 7) & 15) as usize;
                    let vpr_base = Rsp::OFF_VPR + (rd as u32) * 16;
                    match mv {
                        0 => {
                            // MFC2 rt, rd[e]
                            if rt != 0 {
                                let cached = if (e & 1) == 0 {
                                    self.vcache_find(rd)
                                } else {
                                    self.vcache_flush_one(rd);
                                    None
                                };
                                self.store_gpr(rt, |w| {
                                    if let Some(loc) = cached {
                                        w.local_get(loc);
                                        w.simd(0x18); // i16x8.extract_lane_s
                                        w.op((e >> 1) as u8);
                                    } else if (e & 1) == 0 {
                                        w.local_get(L_RSP);
                                        w.i32_load16_s(1, vpr_base + (e as u32));
                                    } else {
                                        let b0 = (e ^ 1) as u32;
                                        let b1 = (((e + 1) & 15) ^ 1) as u32;
                                        w.local_get(L_RSP);
                                        w.i32_load8_u(vpr_base + b0);
                                        w.i32_const(8);
                                        w.op(0x74);
                                        w.local_get(L_RSP);
                                        w.i32_load8_u(vpr_base + b1);
                                        w.op(0x72);
                                        w.i32_const(16);
                                        w.op(0x74);
                                        w.i32_const(16);
                                        w.op(0x75);
                                    }
                                });
                            }
                        }
                        2 => {
                            // CFC2 rt, rd (0=vco, 1=vcc, 2=vce)
                            if rt != 0 {
                                match rd {
                                    0 => self.store_gpr(rt, |w| {
                                        w.local_get(L_RSP);
                                        w.i32_load16_s(1, Rsp::OFF_VCO);
                                    }),
                                    1 => self.store_gpr(rt, |w| {
                                        w.local_get(L_RSP);
                                        w.i32_load16_s(1, Rsp::OFF_VCC);
                                    }),
                                    2 => self.store_gpr(rt, |w| {
                                        w.local_get(L_RSP);
                                        w.i32_load8_u(Rsp::OFF_VCE);
                                    }),
                                    _ => self.call_helper(instr),
                                }
                            }
                        }
                        4 => {
                            // MTC2 rt, rd[e]
                            if (e & 1) == 0 {
                                self.load_gpr(rt);
                                self.local_set(L_T0);
                                self.store_vpr_lane(rd, e >> 1, L_T0);
                            } else {
                                self.vcache_flush_one(rd);
                                self.load_gpr(rt);
                                self.local_set(L_T0);
                                self.local_get(L_RSP);
                                self.local_get(L_T0);
                                self.i32_const(8);
                                self.op(0x76);
                                self.i32_store8(vpr_base + ((e ^ 1) as u32));
                                if e != 15 {
                                    self.local_get(L_RSP);
                                    self.local_get(L_T0);
                                    self.i32_store8(vpr_base + (((e + 1) ^ 1) as u32));
                                }
                                self.vcache_invalidate(rd);
                            }
                        }
                        6 => {
                            // CTC2 rt, rd (0=vco, 1=vcc, 2=vce)
                            match rd {
                                0 => {
                                    self.local_get(L_RSP);
                                    self.load_gpr(rt);
                                    self.i32_store16(1, Rsp::OFF_VCO);
                                    self.vch_co_ce_cached = false;
                                    self.vco_lo_cached = false;
                                    self.vco_mem_zero = false;
                                }
                                1 => {
                                    self.local_get(L_RSP);
                                    self.load_gpr(rt);
                                    self.i32_store16(1, Rsp::OFF_VCC);
                                    self.vcc_lo_cached = false;
                                    self.vcc_hi_cached = false;
                                }
                                2 => {
                                    self.local_get(L_RSP);
                                    self.load_gpr(rt);
                                    self.i32_store8(Rsp::OFF_VCE);
                                    self.vch_co_ce_cached = false;
                                    self.vce_mem_zero = false;
                                }
                                _ => self.call_helper(instr),
                            }
                        }
                        _ => {
                            self.vcache_flush_all();
                            self.call_helper(instr);
                            self.vcache_clear();
                        }
                    }
                }
            }
            0x20 => {
                // LB
                if rt != 0 {
                    if rs == 0 {
                        let da = (simm & 0xFFF) as u32;
                        self.store_gpr(rt, |w| {
                            w.local_get(L_DMEM);
                            w.i32_load8_s(da);
                        });
                    } else {
                        self.emit_dmem_addr(rs, simm);
                        self.store_gpr(rt, |w| {
                            w.local_get(L_DMEM);
                            w.local_get(L_T0);
                            w.op(0x6A);
                            w.i32_load8_s(0);
                        });
                    }
                }
            }
            0x24 => {
                // LBU
                if rt != 0 {
                    if rs == 0 {
                        let da = (simm & 0xFFF) as u32;
                        self.store_gpr(rt, |w| {
                            w.local_get(L_DMEM);
                            w.i32_load8_u(da);
                        });
                    } else {
                        self.emit_dmem_addr(rs, simm);
                        self.store_gpr(rt, |w| {
                            w.local_get(L_DMEM);
                            w.local_get(L_T0);
                            w.op(0x6A);
                            w.i32_load8_u(0);
                        });
                    }
                }
            }
            0x21 | 0x25 => {
                // LH / LHU: single 16-bit load + byte-swap for non-wrapping da <= 4094.
                if rt != 0 {
                    let signed = op == 0x21;
                    if rs == 0 && (simm & 0xFFF) <= 4094 {
                        let da = (simm & 0xFFF) as u32;
                        self.store_gpr(rt, |w| {
                            w.local_get(L_DMEM);
                            w.i32_load16_u(0, da);
                            w.local_tee(L_T1);
                            if signed {
                                w.i32_const(24);
                                w.op(0x74);
                                w.i32_const(16);
                                w.op(0x75);
                            } else {
                                w.i32_const(0xFF);
                                w.op(0x71);
                                w.i32_const(8);
                                w.op(0x74);
                            }
                            w.local_get(L_T1);
                            w.i32_const(8);
                            w.op(0x76);
                            w.op(0x72);
                        });
                    } else {
                        self.emit_dmem_addr(rs, simm);
                        self.store_gpr(rt, |w| {
                            w.local_get(L_T0);
                            w.i32_const(4094);
                            w.op(0x4D); // le_u
                            w.op(0x04);
                            w.op(0x7F); // if (result i32)
                            w.local_get(L_DMEM);
                            w.local_get(L_T0);
                            w.op(0x6A);
                            w.i32_load16_u(0, 0);
                            w.local_tee(L_T1);
                            if signed {
                                w.i32_const(24);
                                w.op(0x74); // shl 24
                                w.i32_const(16);
                                w.op(0x75); // shr_s 16
                            } else {
                                w.i32_const(0xFF);
                                w.op(0x71);
                                w.i32_const(8);
                                w.op(0x74);
                            }
                            w.local_get(L_T1);
                            w.i32_const(8);
                            w.op(0x76); // shr_u 8
                            w.op(0x72); // or
                            w.op(0x05); // else da == 4095 wrap
                            w.emit_lhu_wrap(L_DMEM);
                            if signed {
                                w.i32_const(16);
                                w.op(0x74);
                                w.i32_const(16);
                                w.op(0x75);
                            }
                            w.op(0x0B);
                        });
                    }
                }
            }
            0x23 => {
                // LW
                if rt != 0 {
                    if rs == 0 && (simm & 0xFFF) <= 4092 {
                        let da = (simm & 0xFFF) as u32;
                        self.store_gpr(rt, |w| {
                            w.local_get(L_DMEM);
                            w.i32_load(0, da);
                            w.local_set(L_T1);
                            w.emit_bswap32_local(L_T1);
                        });
                    } else {
                        self.emit_dmem_addr(rs, simm);
                        self.store_gpr(rt, |w| {
                            w.local_get(L_T0);
                            w.i32_const(4092);
                            w.op(0x4D); // le_u
                            w.op(0x04);
                            w.op(0x7F); // if (result i32)
                            w.local_get(L_DMEM);
                            w.local_get(L_T0);
                            w.op(0x6A);
                            w.i32_load(0, 0);
                            w.local_set(L_T1);
                            w.emit_bswap32_local(L_T1);
                            w.op(0x05); // else rare wrap
                            w.emit_lw_wrap(L_DMEM, L_T0);
                            w.op(0x0B);
                        });
                    }
                }
            }
            0x28 => {
                // SB
                if rs == 0 {
                    let da = (simm & 0xFFF) as u32;
                    self.local_get(L_DMEM);
                    self.load_gpr(rt);
                    self.i32_store8(da);
                } else {
                    self.emit_dmem_addr(rs, simm);
                    self.local_get(L_DMEM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.load_gpr(rt);
                    self.i32_store8(0);
                }
            }
            0x29 => {
                // SH: single 16-bit byte-swapped store for non-wrapping da <= 4094.
                if rs == 0 && (simm & 0xFFF) <= 4094 {
                    let da = (simm & 0xFFF) as u32;
                    self.load_gpr(rt);
                    self.local_set(L_T1);
                    self.local_get(L_DMEM);
                    self.local_get(L_T1);
                    self.i32_const(8);
                    self.op(0x74);
                    self.local_get(L_T1);
                    self.i32_const(8);
                    self.op(0x76);
                    self.i32_const(0xFF);
                    self.op(0x71);
                    self.op(0x72);
                    self.i32_store16(0, da);
                } else {
                    self.emit_dmem_addr(rs, simm);
                    self.load_gpr(rt);
                    self.local_set(L_T1);
                    self.local_get(L_T0);
                    self.i32_const(4094);
                    self.op(0x4D); // le_u
                    self.op(0x04);
                    self.op(0x40);
                    self.local_get(L_DMEM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.local_get(L_T1);
                    self.i32_const(8);
                    self.op(0x74);
                    self.local_get(L_T1);
                    self.i32_const(8);
                    self.op(0x76);
                    self.i32_const(0xFF);
                    self.op(0x71);
                    self.op(0x72);
                    self.i32_store16(0, 0);
                    self.op(0x05); // else da == 4095 wrap
                    self.emit_sh_wrap(L_DMEM, L_T1);
                    self.op(0x0B);
                }
            }
            0x2B => {
                // SW
                if rs == 0 && (simm & 0xFFF) <= 4092 {
                    let da = (simm & 0xFFF) as u32;
                    self.load_gpr(rt);
                    self.local_set(L_T1);
                    self.local_get(L_DMEM);
                    self.emit_bswap32_local(L_T1);
                    self.i32_store(0, da);
                } else {
                    self.emit_dmem_addr(rs, simm);
                    self.load_gpr(rt);
                    self.local_set(L_T1);
                    self.local_get(L_T0);
                    self.i32_const(4092);
                    self.op(0x4D); // le_u
                    self.op(0x04);
                    self.op(0x40);
                    self.local_get(L_DMEM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.emit_bswap32_local(L_T1);
                    self.i32_store(0, 0);
                    self.op(0x05); // else rare wrap
                    self.emit_sw_wrap(L_DMEM, L_T0, L_T1);
                    self.op(0x0B);
                }
            }
            0x32 => self.emit_lwc2(instr),
            0x3A => self.emit_swc2(instr),
            _ => {}
        }
    }

    #[inline(never)]
    fn emit_lwc2(&mut self, instr: u32) {
        let rs = ((instr >> 21) & 31) as usize;
        let vt = ((instr >> 16) & 31) as usize;
        let lop = (instr >> 11) & 31;
        let e = ((instr >> 7) & 15) as usize;
        let off = (instr as i32) << 25 >> 25;
        let size = match lop {
            0 => 1,
            1 => 2,
            2 => 4,
            3 | 6 | 7 => 8,
            _ => 16,
        };
        let byte_off = off.wrapping_mul(size);

        if lop == 4 && e == 0 {
            // LQV (e == 0): compile-time aligned constant fast path when rs == 0, else runtime check.
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let mut_slot = self.vcache_mut_find(vt);
            if mut_slot.is_none() {
                self.vcache_flush_one(vt);
            }
            let old_slot = mut_slot.or_else(|| self.vcache_find(vt));
            let defer = mut_slot.is_some() || self.vcache_can_defer(vt);
            let slot_opt = if let Some(slot) = mut_slot {
                Some(slot)
            } else if defer {
                Some(self.vcache_alloc_inner(vt, true))
            } else if self.vcache_want(vt) {
                Some(self.vcache_alloc(vt))
            } else {
                self.vcache_invalidate(vt);
                None
            };
            if rs == 0 && (byte_off & 15) == 0 {
                let da = (byte_off & 0xFFF) as u32;
                if !defer {
                    self.local_get(L_RSP);
                }
                self.local_get(L_DMEM);
                self.v128_load(0, da);
                self.local_tee(L_VS);
                self.local_get(L_VS);
                self.i8x16_shuffle(SHUF_BSWAP16);
            } else {
                self.emit_dmem_addr(rs, byte_off);
                if !defer {
                    self.local_get(L_RSP);
                }
                self.local_get(L_T0);
                self.i32_const(15);
                self.op(0x71);
                self.op(0x45); // eqz (16-byte aligned)
                self.op(0x04);
                self.op(0x7B); // if (result v128)
                self.local_get(L_DMEM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.v128_load(0, 0);
                self.local_tee(L_VS);
                self.local_get(L_VS);
                self.i8x16_shuffle(SHUF_BSWAP16);
                self.op(0x05);
                self.emit_lqv_unalign_core(L_DMEM, L_T0, old_slot, vpr_off, L_T2, L_VS);
                self.op(0x0B);
            }
            if defer {
                self.local_set(slot_opt.unwrap());
            } else {
                if let Some(slot) = slot_opt {
                    self.local_tee(slot);
                }
                self.v128_store(2, vpr_off);
            }
        } else if lop == 4 && e > 0 {
            // Inline SIMD LQV for any e != 0 across ALL 4096 DMEM addresses (zero call_helper_mem!).
            let mask_ptr = crate::rsp::lqv_mask_table_ptr();
            let shl_ptr = crate::rsp::srv_swiz_table_ptr();
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let mut shuf = [16u8; 16];
            for j in e..16 {
                shuf[j] = (j - e) as u8;
            }
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            // Load aligned line and shift left by m = da & 15 when m != 0 -> L_VS
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.i32_const(!15i32);
            self.op(0x71);
            self.op(0x6A);
            self.v128_load(0, 0);
            self.local_set(L_VS);
            self.local_get(L_T0);
            self.i32_const(15);
            self.op(0x71);
            self.local_tee(L_T1); // m
            self.op(0x04); // if m != 0
            self.op(0x40);
            self.local_get(L_VS);
            self.i32_const(16);
            self.local_get(L_T1);
            self.op(0x6B);
            self.i32_const(4);
            self.op(0x74);
            self.v128_load(4, shl_ptr);
            self.simd(0x0E); // i8x16.swizzle
            self.local_set(L_VS);
            self.op(0x0B);

            // row = max(m, e) -> count = min(16 - m, 16 - e)
            self.local_get(L_T1);
            self.i32_const(e as i32);
            self.local_get(L_T1);
            self.i32_const(e as i32);
            self.op(0x4A); // gt_s
            self.op(0x1B); // select -> max(m, e)
            self.i32_const(4);
            self.op(0x74); // row << 4
            self.local_set(L_T1);

            self.local_get(L_RSP);
            // Shifted dmem bytes: [0; e, dmem[0..16-e]]
            self.local_get(L_VS);
            self.v128_const([0; 16]);
            self.i8x16_shuffle(shuf);
            // Old vpr in big-endian byte order
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VT);
            self.local_get(L_VT);
            self.i8x16_shuffle(SHUF_BSWAP16);
            // Shifted mask: [0x00; e, 0xFF; count, 0x00..]
            self.local_get(L_T1);
            self.v128_load(4, mask_ptr);
            self.v128_const([0; 16]);
            self.i8x16_shuffle(shuf);
            self.simd(0x52); // v128.bitselect(dmem_shifted, old_vpr_be, mask)
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.v128_store(2, vpr_off);
            self.vcache_invalidate(vt);
        } else if lop == 5 {
            // LRV (any e): call-free inline SIMD.
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let mut_slot = self.vcache_mut_find(vt);
            let old_slot = mut_slot.or_else(|| self.vcache_find(vt));
            self.emit_dmem_addr(rs, byte_off);
            if mut_slot.is_none() {
                self.local_get(L_RSP);
            }
            self.emit_lrv_core(L_DMEM, L_T0, Err(e as i32), old_slot, vpr_off, L_T1, L_VS);
            if let Some(slot) = mut_slot {
                self.local_set(slot);
            } else {
                self.store_vpr_tos(vt);
            }
        } else if lop == 3 && (e & 1) == 0 && e <= 8 {
            // LDV (even e <= 8): 100% inline+internal-wrap, fused 1-shuffle bswap+merge for
            // pinned/cached e==0|8, and $zero-base constant DMEM fast path.
            let lane_byte = (e as u32).min(8);
            let mut_loc = if lane_byte == 0 || lane_byte == 8 {
                self.vcache_mut_find(vt)
            } else {
                None
            };
            let cached_idx = if mut_loc.is_none() && (lane_byte == 0 || lane_byte == 8) {
                (self.vcache_pin..VC_SLOTS).find(|&i| self.vcache[i] == vt as u8)
            } else {
                None
            };
            if mut_loc.is_none() && cached_idx.is_none() {
                self.vcache_flush_one(vt);
            }
            if rs == 0 && (byte_off & 0xFFF) <= 4088 {
                let da = (byte_off & 0xFFF) as u32;
                self.local_get(L_DMEM);
                self.v128_load64_zero(0, da);
            } else {
                self.emit_dmem_addr(rs, byte_off);
                self.local_get(L_T0);
                self.i32_const(4088);
                self.op(0x4D);
                self.op(0x04);
                self.op(0x7B); // if (result v128)
                self.local_get(L_DMEM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.v128_load64_zero(0, 0);
                self.op(0x05);
                self.emit_ld_wrap(L_DMEM, L_T0);
                self.op(0x0B);
            }
            if let Some(loc) = mut_loc {
                if lane_byte == 0 {
                    self.local_get(loc);
                    self.i8x16_shuffle([1, 0, 3, 2, 5, 4, 7, 6, 24, 25, 26, 27, 28, 29, 30, 31]);
                } else {
                    self.local_set(L_VS);
                    self.local_get(loc);
                    self.local_get(L_VS);
                    self.i8x16_shuffle([0, 1, 2, 3, 4, 5, 6, 7, 17, 16, 19, 18, 21, 20, 23, 22]);
                }
                self.local_set(loc);
            } else if let Some(ci) = cached_idx {
                let loc = L_VC_BASE + ci as u32;
                if lane_byte == 0 {
                    self.local_get(loc);
                    self.i8x16_shuffle([1, 0, 3, 2, 5, 4, 7, 6, 24, 25, 26, 27, 28, 29, 30, 31]);
                } else {
                    self.local_set(L_VS);
                    self.local_get(loc);
                    self.local_get(L_VS);
                    self.i8x16_shuffle([0, 1, 2, 3, 4, 5, 6, 7, 17, 16, 19, 18, 21, 20, 23, 22]);
                }
                self.local_set(loc);
                if !self.vcache_dirty[ci] {
                    self.local_get(L_RSP);
                    self.local_get(loc);
                    self.simd(0x5B); // v128.store64_lane
                    self.memarg(1, Rsp::OFF_VPR + (vt as u32) * 16 + lane_byte);
                    self.op((lane_byte >> 3) as u8);
                }
            } else {
                self.local_tee(L_VS);
                self.local_get(L_VS);
                self.i8x16_shuffle(SHUF_BSWAP16);
                self.local_set(L_VS);
                self.local_get(L_RSP);
                self.local_get(L_VS);
                self.v128_store64_lane0(1, Rsp::OFF_VPR + (vt as u32) * 16 + lane_byte);
                self.vcache_invalidate(vt);
            }
        } else if lop == 3 && (e & 1) == 1 && e <= 8 {
            // Odd-element LDV (e in {1, 3, 5, 7}): 100% inline+internal-wrap (zero call_helper_mem!).
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let mut shuf = [0u8; 16];
            for j in 0..16 {
                shuf[j] = if j >= e && j < e + 8 {
                    (16 + j - e) as u8
                } else {
                    j as u8
                };
            }
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_RSP);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VT);
            self.local_get(L_VT);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.local_get(L_T0);
            self.i32_const(4088);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x7B); // if (result v128)
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.v128_load64_zero(0, 0);
            self.op(0x05);
            self.emit_ld_wrap(L_DMEM, L_T0);
            self.op(0x0B);
            self.i8x16_shuffle(shuf);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.v128_store(2, vpr_off);
            self.vcache_invalidate(vt);
        } else if lop == 2 && (e & 1) == 0 && e <= 12 {
            // LLV (even e <= 12): 100% inline+internal-wrap, preserves pinned/cached VPRs
            // (eliminating STLF stalls) and uses $zero-base constant DMEM fast path.
            let lane_byte = (e as u32).min(12);
            if rs == 0 && (byte_off & 0xFFF) <= 4092 {
                let da = (byte_off & 0xFFF) as u32;
                self.local_get(L_DMEM);
                self.i32_load(0, da);
                self.local_set(L_T1);
                self.local_get(L_T1);
                self.i32_const(0x00FF_00FF);
                self.op(0x71);
                self.i32_const(8);
                self.op(0x74);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x76);
                self.i32_const(0x00FF_00FF);
                self.op(0x71);
                self.op(0x72);
            } else {
                self.emit_dmem_addr(rs, byte_off);
                self.local_get(L_T0);
                self.i32_const(4092);
                self.op(0x4D);
                self.op(0x04);
                self.op(0x7F); // if (result i32)
                self.local_get(L_DMEM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.i32_load(0, 0);
                self.local_set(L_T1);
                // Swap bytes within each 16-bit halfword
                self.local_get(L_T1);
                self.i32_const(0x00FF_00FF);
                self.op(0x71);
                self.i32_const(8);
                self.op(0x74);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x76);
                self.i32_const(0x00FF_00FF);
                self.op(0x71);
                self.op(0x72);
                self.op(0x05);
                self.emit_lw_wrap(L_DMEM, L_T0);
                self.i32_const(16);
                self.op(0x77); // rotl 16: BE32 -> [be16(b0,b1), be16(b2,b3)] as LE32
                self.op(0x0B);
            }
            self.local_set(L_T1);
            if (lane_byte & 3) == 0 {
                self.store_vpr_lane32(vt, (lane_byte >> 2) as usize, L_T1);
            } else {
                self.store_vpr_lane(vt, (lane_byte >> 1) as usize, L_T1);
                self.local_get(L_T1);
                self.i32_const(16);
                self.op(0x76);
                self.local_set(L_T1);
                self.store_vpr_lane(vt, ((lane_byte >> 1) + 1) as usize, L_T1);
            }
        } else if lop == 2 && (e & 1) == 1 && e <= 12 {
            // Odd-element LLV (4 bytes): 100% inline+internal-wrap (zero call_helper_mem!).
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let mut shuf = [0u8; 16];
            for j in 0..16 {
                shuf[j] = if j >= e && j < e + 4 {
                    (16 + j - e) as u8
                } else {
                    j as u8
                };
            }
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_RSP);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VT);
            self.local_get(L_VT);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.local_get(L_T0);
            self.i32_const(4092);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x7B); // if (result v128)
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.simd(0x5C); // v128.load32_zero
            self.memarg(0, 0);
            self.op(0x05);
            self.emit_lw_wrap(L_DMEM, L_T0);
            self.local_set(L_T1);
            self.v128_const([0; 16]);
            self.emit_bswap32_local(L_T1);
            self.simd(0x1C); // i32x4.replace_lane
            self.op(0);
            self.op(0x0B);
            self.i8x16_shuffle(shuf);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.v128_store(2, vpr_off);
            self.vcache_invalidate(vt);
        } else if lop == 1 && (e & 1) == 0 && e <= 14 {
            // LSV (even e <= 14): 100% inline, preserves pinned/cached VPRs via `store_vpr_lane`
            // (eliminating STLF stalls), with $zero-base constant DMEM fast path.
            let lane = (e >> 1) & 7;
            if rs == 0 && (byte_off & 0xFFF) <= 4094 {
                let da = (byte_off & 0xFFF) as u32;
                self.local_get(L_DMEM);
                self.i32_load16_u(0, da);
                self.local_set(L_T1);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x74);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x76);
                self.op(0x72);
            } else {
                self.emit_dmem_addr(rs, byte_off);
                self.local_get(L_T0);
                self.i32_const(4094);
                self.op(0x4D);
                self.op(0x04);
                self.op(0x7F); // if (result i32)
                self.local_get(L_DMEM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.i32_load16_u(0, 0);
                self.local_set(L_T1);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x74);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x76);
                self.op(0x72);
                self.op(0x05);
                self.emit_lhu_wrap(L_DMEM);
                self.op(0x0B);
            }
            self.local_set(L_T1);
            self.store_vpr_lane(vt, lane, L_T1);
        } else if lop == 1 && (e & 1) == 1 && e <= 14 {
            // Odd-element LSV (2 bytes): 100% inline (zero calls!).
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(4094);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x7F); // if (result i32): b0 | (b1 << 8)
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.i32_load16_u(0, 0);
            self.op(0x05);
            self.local_get(L_DMEM);
            self.i32_load8_u(4095);
            self.local_get(L_DMEM);
            self.i32_load8_u(0);
            self.i32_const(8);
            self.op(0x74);
            self.op(0x72);
            self.op(0x0B);
            self.local_set(L_T1);
            self.local_get(L_RSP);
            self.local_get(L_T1);
            self.i32_store8(vpr_off + ((e ^ 1) as u32));
            self.local_get(L_RSP);
            self.local_get(L_T1);
            self.i32_const(8);
            self.op(0x76);
            self.i32_store8(vpr_off + (((e + 1) ^ 1) as u32));
            self.vcache_invalidate(vt);
        } else if (lop == 6 || lop == 7) && e == 0 {
            // LPV (<< 8) / LUV (<< 7) e == 0: 100% inline+internal-wrap (zero call_helper_mem!).
            let shift = if lop == 6 { 8 } else { 7 };
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let mut_slot = self.vcache_mut_find(vt);
            let slot_opt = if let Some(slot) = mut_slot {
                Some(slot)
            } else if self.vcache_want(vt) {
                Some(self.vcache_alloc(vt))
            } else {
                self.vcache_invalidate(vt);
                None
            };
            self.emit_dmem_addr(rs, byte_off);
            if mut_slot.is_none() {
                self.local_get(L_RSP);
            }
            self.local_get(L_T0);
            self.i32_const(4088);
            self.op(0x4D); // le_u
            self.op(0x04);
            self.op(0x7B); // if (result v128)
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.simd(0x02); // v128.load8x8_u
            self.memarg(0, 0);
            self.op(0x05);
            self.emit_ld_wrap(L_DMEM, L_T0);
            self.simd(0x89); // i16x8.extend_low_i8x16_u
            self.op(0x0B);
            self.i32_const(shift);
            self.simd(0x8B); // i16x8.shl
            if let Some(slot) = mut_slot {
                self.local_set(slot);
            } else {
                if let Some(slot) = slot_opt {
                    self.local_tee(slot);
                }
                self.v128_store(2, vpr_off);
            }
        } else if (lop == 6 || lop == 7) && e != 0 {
            // Inline SIMD LPV (<< 8) / LUV (<< 7) for ANY e != 0 when (da & !7) <= 4080.
            let shift = if lop == 6 { 8 } else { 7 };
            let swiz_ptr = crate::rsp::lpv_swiz_table_ptr();
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1); // aligned = da & !7
            self.i32_const(4080);
            self.op(0x4D); // le_u
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_RSP);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.v128_load(0, 0);
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            self.i32_const(e as i32);
            self.op(0x6B); // (da & 7) - e
            self.i32_const(15);
            self.op(0x71);
            self.i32_const(4);
            self.op(0x74); // idx << 4
            self.v128_load(4, swiz_ptr);
            self.simd(0x0E); // i8x16.swizzle
            self.i32_const(shift);
            self.simd(0x8B); // i16x8.shl
            self.v128_store(2, vpr_off);
            self.op(0x05);
            self.call_helper_mem(instr);
            self.op(0x0B);
            self.vcache_invalidate(vt);
        } else if lop == 8 {
            // Inline SIMD LHV (any e) when (da & !7) <= 4080.
            let swiz_ptr = crate::rsp::lhv_swiz_table_ptr();
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1);
            self.i32_const(4080);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_RSP);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.v128_load(0, 0);
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            if e != 0 {
                self.i32_const(e as i32);
                self.op(0x6B);
            }
            self.i32_const(15);
            self.op(0x71);
            self.i32_const(4);
            self.op(0x74);
            self.v128_load(4, swiz_ptr);
            self.simd(0x0E); // i8x16.swizzle
            self.i32_const(7);
            self.simd(0x8B); // i16x8.shl 7
            self.v128_store(2, vpr_off);
            self.op(0x05);
            self.call_helper_mem(instr);
            self.op(0x0B);
            self.vcache_invalidate(vt);
        } else if lop == 9 {
            // Inline SIMD LFV for ANY e (0..15) when (da & !7) <= 4080.
            let swiz_ptr = crate::rsp::lfv_swiz_table_ptr();
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            let end = if e > 8 { 16 } else { e + 8 };
            let mut merge = [0u8; 16];
            for j in 0..16 {
                let be = j ^ 1;
                merge[j] = if be >= e && be < end {
                    (16 + j) as u8
                } else {
                    j as u8
                };
            }
            let mut_loc = self.vcache_mut_find(vt);
            if mut_loc.is_none() {
                self.vcache_flush_one(vt);
            }
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1);
            self.i32_const(4080);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            if mut_loc.is_none() {
                self.local_get(L_RSP);
            }
            self.load_vpr_noalloc(vt);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.v128_load(0, 0);
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            if e != 0 {
                self.i32_const(e as i32);
                self.op(0x6B);
            }
            self.i32_const(15);
            self.op(0x71);
            self.i32_const(4);
            self.op(0x74);
            self.v128_load(4, swiz_ptr);
            self.simd(0x0E); // i8x16.swizzle -> 8 lanes of temp[0..8] before << 7
            self.i32_const(7);
            self.simd(0x8B); // i16x8.shl 7
            self.i8x16_shuffle(merge);
            if let Some(loc) = mut_loc {
                self.local_set(loc);
            } else {
                self.v128_store(2, vpr_off);
            }
            self.op(0x05);
            if let Some(loc) = mut_loc {
                self.local_get(L_RSP);
                self.local_get(loc);
                self.v128_store(2, vpr_off);
            }
            self.call_helper_mem(instr);
            if let Some(loc) = mut_loc {
                self.local_get(L_RSP);
                self.v128_load(2, vpr_off);
                self.local_set(loc);
            }
            self.op(0x0B);
            if mut_loc.is_none() {
                self.vcache_invalidate(vt);
            }
        } else if lop == 11 && (e & 1) == 0 {
            // Inline SIMD LTV (any even e) when (da & !7) <= 4080:
            // 1 v128.load + SHUF_BSWAP16 + optional 64-bit half-swap + 8 v128.store16_lane!
            let vt0 = vt & !7;
            self.vcache_flush_all();
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1); // aligned = da & !7
            self.i32_const(4080);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.v128_load(0, 0);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.local_set(L_VS);
            // If (da & 8) != 0, rotate L_VS by 8 bytes (4 halfword lanes).
            self.local_get(L_T0);
            self.i32_const(8);
            self.op(0x71);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle([8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]);
            self.local_set(L_VS);
            self.op(0x0B);
            for k in 0..8usize {
                let lane = ((e >> 1) + k) & 7;
                let dst_v = vt0 + lane;
                self.local_get(L_RSP);
                self.local_get(L_VS);
                self.simd(0x59); // v128.store16_lane
                self.memarg(1, Rsp::OFF_VPR + (dst_v as u32) * 16 + (k as u32) * 2);
                self.op(lane as u8);
            }
            self.op(0x05);
            self.call_helper_mem(instr);
            self.op(0x0B);
            for v in vt0..vt0 + 8 {
                self.vcache_invalidate(v);
            }
        } else if lop == 0 {
            // LBV: single byte into vbyte(vt, e)
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_RSP);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.i32_load8_u(0);
            self.i32_store8(Rsp::OFF_VPR + (vt as u32) * 16 + ((e ^ 1) as u32));
            self.vcache_invalidate(vt);
        } else {
            self.vcache_flush_all();
            self.call_helper_mem(instr);
            self.vcache_invalidate_nonpinned();
        }
    }

    #[inline(never)]
    fn emit_swc2(&mut self, instr: u32) {
        let rs = ((instr >> 21) & 31) as usize;
        let vt = ((instr >> 16) & 31) as usize;
        let sop = (instr >> 11) & 31;
        let e = ((instr >> 7) & 15) as usize;
        let off = (instr as i32) << 25 >> 25;
        let size = match sop {
            0 => 1,
            1 => 2,
            2 => 4,
            3 | 6 | 7 => 8,
            _ => 16,
        };
        let byte_off = off.wrapping_mul(size);

        if sop == 4 && e == 0 {
            // SQV (e == 0): compile-time aligned constant fast path when rs == 0, else inline check.
            if rs == 0 && (byte_off & 15) == 0 {
                let da = (byte_off & 0xFFF) as u32;
                self.local_get(L_DMEM);
                self.load_vpr_noalloc(vt);
                self.local_tee(L_VS);
                self.local_get(L_VS);
                self.i8x16_shuffle(SHUF_BSWAP16);
                self.v128_store(0, da);
            } else {
                self.emit_dmem_addr(rs, byte_off);
                self.local_get(L_T0);
                self.i32_const(15);
                self.op(0x71);
                self.op(0x45); // eqz
                self.op(0x04);
                self.op(0x40);
                self.local_get(L_DMEM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.load_vpr_noalloc(vt);
                self.local_tee(L_VS);
                self.local_get(L_VS);
                self.i8x16_shuffle(SHUF_BSWAP16);
                self.v128_store(0, 0);
                self.op(0x05);
                self.load_vpr_noalloc(vt);
                self.local_set(L_VS);
                self.emit_sqv_unalign_core(L_DMEM, L_T0, L_VS, L_T2, L_T1);
                self.op(0x0B);
            }
        } else if sop == 4 && e > 0 {
            // Inline SIMD SQV for any e != 0 across ALL 4096 DMEM addresses (zero call_helper_mem!).
            let mask_ptr = crate::rsp::lqv_mask_table_ptr();
            let shr_ptr = crate::rsp::lrv_swiz_table_ptr();
            let mut shuf = [0u8; 16];
            for j in 0..16 {
                shuf[j] = (((e + j) & 15) ^ 1) as u8;
            }
            self.emit_dmem_addr(rs, byte_off);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.local_set(L_VS);
            self.local_get(L_T0);
            self.i32_const(15);
            self.op(0x71);
            self.local_tee(L_T1);
            self.op(0x45); // eqz
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_VS);
            self.v128_store(0, 0);
            self.op(0x05);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.i32_const(!15i32);
            self.op(0x71);
            self.op(0x6A);
            self.local_tee(L_T2);
            self.local_get(L_T2);
            self.v128_load(0, 0);
            self.local_get(L_VS);
            self.i32_const(16);
            self.local_get(L_T1);
            self.op(0x6B);
            self.i32_const(4);
            self.op(0x74);
            self.local_tee(L_T1);
            self.v128_load(4, shr_ptr);
            self.simd(0x0E);
            self.local_get(L_T1);
            self.v128_load(4, mask_ptr);
            self.simd(0x52);
            self.v128_store(0, 0);
            self.op(0x0B);
        } else if sop == 5 {
            // SRV (any e): 100% inline SIMD for all 4096 DMEM addresses (aligned = no-op).
            let mask_ptr = crate::rsp::lqv_mask_table_ptr();
            let swiz_ptr = crate::rsp::srv_swiz_table_ptr();
            let mut shuf = [0u8; 16];
            for j in 0..16 {
                shuf[j] = (((e + j) & 15) ^ 1) as u8;
            }
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(15);
            self.op(0x71);
            self.local_tee(L_T1);
            self.op(0x04); // if misalign != 0
            self.op(0x40);
            self.local_get(L_T1);
            self.i32_const(4);
            self.op(0x74);
            self.local_set(L_T2); // m << 4
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.i32_const(!15i32);
            self.op(0x71);
            self.op(0x6A);
            self.local_tee(L_T0);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.local_get(L_T2);
            self.v128_load(4, swiz_ptr);
            self.simd(0x0E);
            self.local_get(L_T0);
            self.v128_load(0, 0);
            self.i32_const(256);
            self.local_get(L_T2);
            self.op(0x6B);
            self.v128_load(4, mask_ptr);
            self.simd(0x52);
            self.v128_store(0, 0);
            self.op(0x0B);
        } else if sop == 3 && (e == 0 || e == 8) {
            // SDV (e == 0 || e == 8): 100% inline+internal-wrap (zero call_helper_mem!).
            let lane_byte = e as u32;
            let cached = self.vcache_find(vt);
            let const_da = (rs == 0 && (byte_off & 0xFFF) <= 4088).then_some((byte_off & 0xFFF) as u32);
            if const_da.is_none() {
                self.emit_dmem_addr(rs, byte_off);
            }
            if let Some(loc) = cached {
                self.local_get(loc);
                self.local_get(loc);
                self.i8x16_shuffle(SHUF_BSWAP16);
                self.local_set(L_VS);
            } else {
                self.local_get(L_RSP);
                self.v128_load64_zero(1, Rsp::OFF_VPR + (vt as u32) * 16 + lane_byte);
                self.local_tee(L_VS);
                self.local_get(L_VS);
                self.i8x16_shuffle(SHUF_BSWAP16);
                self.local_set(L_VS);
            }
            let lane = if cached.is_some() { (lane_byte >> 3) as u8 } else { 0 };
            if let Some(da) = const_da {
                self.local_get(L_DMEM);
                self.local_get(L_VS);
                self.simd(0x5B); // v128.store64_lane
                self.memarg(0, da);
                self.op(lane);
            } else {
                self.local_get(L_T0);
                self.i32_const(4088);
                self.op(0x4D);
                self.op(0x04);
                self.op(0x40);
                self.local_get(L_DMEM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.local_get(L_VS);
                self.simd(0x5B); // v128.store64_lane
                self.memarg(0, 0);
                self.op(lane);
                self.op(0x05);
                if lane == 1 {
                    self.local_get(L_VS);
                    self.local_get(L_VS);
                    self.i8x16_shuffle([8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]);
                    self.local_set(L_VS);
                }
                self.emit_sd_wrap(L_DMEM, L_T0, L_VS);
                self.op(0x0B);
            }
        } else if sop == 3 && e < 8 {
            // SDV (e = 1..=7): 100% inline+internal-wrap (zero call_helper_mem!).
            let mut shuf = [0u8; 16];
            for j in 0..8 {
                shuf[j] = ((e + j) ^ 1) as u8;
            }
            self.emit_dmem_addr(rs, byte_off);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.local_set(L_VS);
            self.local_get(L_T0);
            self.i32_const(4088);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_VS);
            self.v128_store64_lane0(0, 0);
            self.op(0x05);
            self.emit_sd_wrap(L_DMEM, L_T0, L_VS);
            self.op(0x0B);
        } else if sop == 2 && (e & 1) == 0 && e <= 12 {
            // SLV (even e <= 12): 100% inline+internal-wrap (zero call_helper_mem!).
            let lane_byte = (e as u32).min(12);
            let cached = if (lane_byte & 3) == 0 {
                self.vcache_find(vt)
            } else {
                self.vcache_flush_one(vt);
                None
            };
            self.emit_dmem_addr(rs, byte_off);
            if let Some(loc) = cached {
                self.local_get(loc);
                self.simd(0x1B); // i32x4.extract_lane
                self.op((lane_byte >> 2) as u8);
            } else {
                self.local_get(L_RSP);
                self.i32_load(1, Rsp::OFF_VPR + (vt as u32) * 16 + lane_byte);
            }
            self.local_set(L_T1);
            self.local_get(L_T0);
            self.i32_const(4092);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_T1);
            self.i32_const(0x00FF_00FF);
            self.op(0x71);
            self.i32_const(8);
            self.op(0x74);
            self.local_get(L_T1);
            self.i32_const(8);
            self.op(0x76);
            self.i32_const(0x00FF_00FF);
            self.op(0x71);
            self.op(0x72);
            self.i32_store(0, 0);
            self.op(0x05);
            self.local_get(L_T1);
            self.i32_const(16);
            self.op(0x77); // rotl 16: [be16(b0,b1), be16(b2,b3)] -> BE32
            self.local_set(L_T1);
            self.emit_sw_wrap(L_DMEM, L_T0, L_T1);
            self.op(0x0B);
        } else if sop == 2 && (e & 1) == 1 && e <= 12 {
            // Odd-element SLV (4 bytes): 100% inline+internal-wrap (zero call_helper_mem!).
            let mut shuf = [0u8; 16];
            for j in 0..4 {
                shuf[j] = ((e + j) ^ 1) as u8;
            }
            self.emit_dmem_addr(rs, byte_off);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.local_set(L_VS);
            self.local_get(L_T0);
            self.i32_const(4092);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_VS);
            self.simd(0x5A); // v128.store32_lane
            self.memarg(0, 0);
            self.op(0);
            self.op(0x05);
            self.local_get(L_VS);
            self.simd(0x1B); // i32x4.extract_lane 0
            self.op(0);
            self.local_set(L_T1);
            self.emit_bswap32_local(L_T1);
            self.local_set(L_T1);
            self.emit_sw_wrap(L_DMEM, L_T0, L_T1);
            self.op(0x0B);
        } else if sop == 1 && (e & 1) == 0 && e <= 14 {
            // SSV (even e <= 14): 100% inline (zero calls!).
            let lane_byte = (e as u32) & 14;
            let cached = self.vcache_find(vt);
            self.emit_dmem_addr(rs, byte_off);
            if let Some(loc) = cached {
                self.local_get(loc);
                self.simd(0x19); // i16x8.extract_lane_u
                self.op((lane_byte >> 1) as u8);
            } else {
                self.local_get(L_RSP);
                self.i32_load16_u(1, Rsp::OFF_VPR + (vt as u32) * 16 + lane_byte);
            }
            self.local_set(L_T1);
            self.local_get(L_T0);
            self.i32_const(4094);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_T1);
            self.i32_const(8);
            self.op(0x74);
            self.local_get(L_T1);
            self.i32_const(8);
            self.op(0x76);
            self.op(0x72);
            self.i32_store16(0, 0);
            self.op(0x05);
            self.emit_sh_wrap(L_DMEM, L_T1);
            self.op(0x0B);
        } else if sop == 1 && (e & 1) == 1 && e <= 14 {
            // Odd-element SSV (2 bytes): 100% inline (zero calls!).
            let vpr_off = Rsp::OFF_VPR + (vt as u32) * 16;
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(4094);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_RSP);
            self.i32_load8_u(vpr_off + ((e ^ 1) as u32));
            self.local_get(L_RSP);
            self.i32_load8_u(vpr_off + (((e + 1) ^ 1) as u32));
            self.i32_const(8);
            self.op(0x74);
            self.op(0x72);
            self.i32_store16(0, 0);
            self.op(0x05);
            self.local_get(L_DMEM);
            self.local_get(L_RSP);
            self.i32_load8_u(vpr_off + ((e ^ 1) as u32));
            self.i32_store8(4095);
            self.local_get(L_DMEM);
            self.local_get(L_RSP);
            self.i32_load8_u(vpr_off + (((e + 1) ^ 1) as u32));
            self.i32_store8(0);
            self.op(0x0B);
        } else if (sop == 6 || sop == 7) && e == 0 {
            // SPV (>> 8) / SUV (>> 7) e == 0: 100% inline+internal-wrap (zero call_helper_mem!).
            let shift = if sop == 6 { 8 } else { 7 };
            self.emit_dmem_addr(rs, byte_off);
            self.load_vpr_noalloc(vt);
            self.i32_const(shift);
            self.simd(0x8D); // i16x8.shr_u
            if sop == 7 {
                self.i16x8_splat_const(0x00FF);
                self.simd(0x4E); // v128.and -> 0..=255
            }
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.simd(0x66); // i8x16.narrow_i16x8_u
            self.local_set(L_VS);
            self.local_get(L_T0);
            self.i32_const(4088);
            self.op(0x4D); // le_u
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_VS);
            self.v128_store64_lane0(0, 0);
            self.op(0x05);
            self.emit_sd_wrap(L_DMEM, L_T0, L_VS);
            self.op(0x0B);
        } else if (sop == 6 || sop == 7) && e != 0 {
            // SPV / SUV (e != 0): 100% inline+internal-wrap (zero call_helper_mem!).
            let mut shuf = [0u8; 16];
            let mut sel_mask = [0u8; 16];
            for k in 0..8 {
                let src = (e + k) & 7;
                shuf[k * 2] = (src * 2) as u8;
                shuf[k * 2 + 1] = (src * 2 + 1) as u8;
                let use_sh8 = (((e + k) & 15) < 8) == (sop == 6);
                if use_sh8 {
                    sel_mask[k * 2] = 0xFF;
                    sel_mask[k * 2 + 1] = 0xFF;
                }
            }
            self.emit_dmem_addr(rs, byte_off);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.local_tee(L_VS);
            self.i32_const(8);
            self.simd(0x8C); // i16x8.shr_s 8
            self.local_get(L_VS);
            self.i32_const(7);
            self.simd(0x8C); // i16x8.shr_s 7
            self.v128_const(sel_mask);
            self.simd(0x52); // v128.bitselect(sh8, sh7, mask)
            self.i16x8_splat_const(0x00FF);
            self.simd(0x4E);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.simd(0x66); // i8x16.narrow_i16x8_u
            self.local_set(L_VS);
            self.local_get(L_T0);
            self.i32_const(4088);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_VS);
            self.v128_store64_lane0(0, 0);
            self.op(0x05);
            self.emit_sd_wrap(L_DMEM, L_T0, L_VS);
            self.op(0x0B);
        } else if sop == 8 {
            // Inline SIMD SHV (any e, any da & 7) when (da & !7) <= 4080.
            let swiz_ptr = crate::rsp::shv_swiz_table_ptr();
            let mut shuf = [0u8; 16];
            for i in 0..8 {
                let b0 = ((e + i * 2) & 15) ^ 1;
                let b1 = ((e + i * 2 + 1) & 15) ^ 1;
                shuf[i * 2] = b1 as u8;
                shuf[i * 2 + 1] = b0 as u8;
            }
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1); // aligned = da & !7
            self.i32_const(4080);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.local_tee(L_T1); // dmem + aligned
            // Build 8 shifted bytes in odd lanes of L_VS: ((b0 << 8 | b1) << 1) >> 8
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.i32_const(1);
            self.simd(0x8B); // i16x8.shl 1
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            self.local_tee(L_T2); // idx = da & 7
            self.i32_const(4);
            self.op(0x74);
            self.v128_load(4, swiz_ptr);
            self.simd(0x0E); // i8x16.swizzle -> scattered bytes
            self.local_get(L_T1);
            self.v128_load(0, 0); // old dmem[aligned..+16]
            // Mask: 0x00FF per lane if idx even, 0xFF00 per lane if idx odd
            self.i16x8_splat_const(0x00FF);
            self.local_get(L_T2);
            self.i32_const(1);
            self.op(0x71);
            self.i32_const(3);
            self.op(0x74); // (idx & 1) << 3 -> 0 or 8
            self.simd(0x8B); // i16x8.shl
            self.simd(0x52); // v128.bitselect(scattered, old_dmem, mask)
            self.v128_store(0, 0);
            self.op(0x05);
            self.vcache_spill_cold_one(vt);
            self.call_helper_mem(instr);
            self.op(0x0B);
        } else if sop == 9 {
            // Inline SFV (any e) when (da & !7) <= 4080.
            let lanes: Option<[u8; 4]> = match e {
                0 | 15 => Some([0, 1, 2, 3]),
                1 => Some([6, 7, 4, 5]),
                4 => Some([1, 2, 3, 0]),
                5 => Some([7, 4, 5, 6]),
                8 => Some([4, 5, 6, 7]),
                11 => Some([3, 0, 1, 2]),
                12 => Some([5, 6, 7, 4]),
                _ => None,
            };
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1); // aligned = da & !7
            self.i32_const(4080);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            if lanes.is_some() {
                self.load_vpr_noalloc(vt);
                self.i32_const(7);
                self.simd(0x8C); // i16x8.shr_s 7
                self.local_set(L_VS);
            }
            // L_T2 = da & 7; L_T1 = dmem + aligned
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            self.local_set(L_T2);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.local_set(L_T1);
            for (k, step) in [0i32, 4, 8, 12].into_iter().enumerate() {
                self.local_get(L_T1);
                self.local_get(L_T2);
                if step != 0 {
                    self.i32_const(step);
                    self.op(0x6A);
                    self.i32_const(15);
                    self.op(0x71);
                }
                self.op(0x6A);
                if let Some(l) = lanes {
                    self.local_get(L_VS);
                    self.simd(0x19); // i16x8.extract_lane_u
                    self.op(l[k]);
                } else {
                    self.i32_const(0);
                }
                self.i32_store8(0);
            }
            self.op(0x05);
            self.vcache_spill_cold_one(vt);
            self.call_helper_mem(instr);
            self.op(0x0B);
        } else if sop == 10 {
            // Inline SIMD SWV (any e, any da & 7) when (da & !7) <= 4080.
            let rot_ptr = crate::rsp::rot_right_table_ptr();
            let mut shuf = [0u8; 16];
            for k in 0..16 {
                shuf[k] = (((e + k) & 15) ^ 1) as u8;
            }
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1);
            self.i32_const(4080);
            self.op(0x4D);
            self.op(0x04);
            self.op(0x40);
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.load_vpr_noalloc(vt);
            self.local_tee(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(shuf);
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            self.i32_const(4);
            self.op(0x74);
            self.v128_load(4, rot_ptr);
            self.simd(0x0E); // i8x16.swizzle -> right-rotate by da & 7
            self.v128_store(0, 0);
            self.op(0x05);
            self.vcache_spill_cold_one(vt);
            self.call_helper_mem(instr);
            self.op(0x0B);
        } else if sop == 11 {
            // Inline SIMD STV (any e, ANY da & 7!) when (da & !7) <= 4080.
            let rot_ptr = crate::rsp::rot_right_table_ptr();
            let e_even = e & !1;
            let vt0 = vt & !7;
            self.vcache_flush_all();
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_T0);
            self.i32_const(!7i32);
            self.op(0x71);
            self.local_tee(L_T1); // aligned = da & !7
            self.i32_const(4080);
            self.op(0x4D); // le_u
            self.op(0x04);
            self.op(0x40);
            self.v128_const([0; 16]);
            self.local_set(L_VS);
            for k in 0..8usize {
                let lane = (8 - (e_even >> 1) + k) & 7;
                let src_v = vt0 + k;
                if let Some(loc) = self.vcache_mut_find(src_v) {
                    self.local_get(L_VS);
                    self.local_get(loc);
                    self.simd(0x19); // i16x8.extract_lane_u
                    self.op(lane as u8);
                    self.simd(0x1A); // i16x8.replace_lane
                    self.op(lane as u8);
                } else {
                    self.local_get(L_RSP);
                    self.local_get(L_VS);
                    self.simd(0x55); // v128.load16_lane
                    self.memarg(1, Rsp::OFF_VPR + (src_v as u32) * 16 + (lane as u32) * 2);
                    self.op(lane as u8);
                }
                self.local_set(L_VS);
            }
            self.local_get(L_DMEM);
            self.local_get(L_T1);
            self.op(0x6A);
            self.local_get(L_VS);
            self.local_get(L_VS);
            self.i8x16_shuffle(SHUF_BSWAP16);
            self.local_set(L_VS);
            // If (da & 7) != 0, right-rotate by da & 7 via ROT_RIGHT_TABLE.
            self.local_get(L_T0);
            self.i32_const(7);
            self.op(0x71);
            self.local_tee(L_T2);
            self.op(0x04);
            self.op(0x7B); // if (result v128)
            self.local_get(L_VS);
            self.local_get(L_T2);
            self.i32_const(4);
            self.op(0x74);
            self.v128_load(4, rot_ptr);
            self.simd(0x0E); // i8x16.swizzle
            self.op(0x05);
            self.local_get(L_VS);
            self.op(0x0B);
            self.v128_store(0, 0);
            self.op(0x05);
            self.call_helper_mem(instr);
            self.op(0x0B);
        } else if sop == 0 {
            // SBV: single byte from vbyte(vt, e)
            self.vcache_flush_one(vt);
            self.emit_dmem_addr(rs, byte_off);
            self.local_get(L_DMEM);
            self.local_get(L_T0);
            self.op(0x6A);
            self.local_get(L_RSP);
            self.i32_load8_u(Rsp::OFF_VPR + (vt as u32) * 16 + ((e ^ 1) as u32));
            self.i32_store8(0);
        } else {
            self.vcache_flush_all();
            self.call_helper_mem(instr);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_vector_op(
        &mut self,
        instr: u32,
        dead_vd: bool,
        dead_accl: bool,
        dead_acchm: bool,
        vco_zero: bool,
        accl_zero: bool,
        dead_vco_vce: bool,
        dead_vcc: bool,
    ) {
        let funct = instr & 63;
        let e = ((instr >> 21) & 15) as usize;
        let vt = ((instr >> 16) & 31) as usize;
        let vs = ((instr >> 11) & 31) as usize;
        let vd = ((instr >> 6) & 31) as usize;

        match funct {
            0x37 | 0x3F => {} // VNOP / VNULL
            0x1D => {
                // VSAR
                self.local_get(L_RSP);
                match e {
                    8 => {
                        self.local_get(L_ACC0);
                        self.local_get(L_ACC1);
                        self.i8x16_shuffle(SHUF_PACK_HI16);
                    }
                    9 => {
                        self.local_get(L_ACC0);
                        self.local_get(L_ACC1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                    }
                    10 => {
                        self.local_get(L_ACCL);
                    }
                    _ => {
                        self.v128_const([0; 16]);
                    }
                }
                self.store_vpr_tos(vd);
            }
            0x33 => {
                // VMOV vd[de], vt[e]
                let de = vs & 7;
                if dead_accl {
                    let se = if e < 2 {
                        de
                    } else if e < 4 {
                        (de & 6) | (e & 1)
                    } else if e < 8 {
                        (de & 4) | (e & 3)
                    } else {
                        e & 7
                    };
                    if let Some(loc) = self.vcache_find(vt) {
                        self.local_get(loc);
                        self.simd(0x19); // i16x8.extract_lane_u
                        self.op(se as u8);
                    } else {
                        self.local_get(L_RSP);
                        self.i32_load16_u(1, Rsp::OFF_VPR + (vt as u32) * 16 + (se as u32) * 2);
                    }
                    self.local_set(L_T0);
                } else {
                    self.load_vte(vt, e);
                    self.local_tee(L_ACCL);
                    self.simd(0x19); // i16x8.extract_lane_u
                    self.op(de as u8);
                    self.local_set(L_T0);
                }
                self.store_vpr_lane(vd, de, L_T0);
            }
            0x32 | 0x36 => {
                // VRCPH / VRSQH: store high 16-bit input, read high 16-bit output, set div_dp = 1.
                // Caches pre-shifted high `div_in` in L_DIV_IN and reuses L_DIV_OUT from prior VRCP/VRSQ.
                let de = vs & 7;
                let se = e & 7;
                if !dead_accl {
                    self.load_vte(vt, e);
                    self.local_set(L_ACCL);
                }
                // Read lane BEFORE storing vd[de] (handles vt == vd!)
                if let Some(loc) = self.vcache_find(vt) {
                    self.local_get(loc);
                    self.simd(0x19); // i16x8.extract_lane_u
                    self.op(se as u8);
                } else {
                    self.local_get(L_RSP);
                    self.i32_load16_u(1, Rsp::OFF_VPR + (vt as u32) * 16 + (se as u32) * 2);
                }
                self.i32_const(16);
                self.op(0x74); // shl 16
                self.local_set(L_DIV_IN);
                self.div_in_hi_cached = true;

                self.local_get(L_RSP);
                self.local_get(L_DIV_IN);
                self.i32_store(2, Rsp::OFF_DIV_IN);

                if self.div_out_cached {
                    self.local_get(L_DIV_OUT);
                } else {
                    self.local_get(L_RSP);
                    self.i32_load(2, Rsp::OFF_DIV_OUT);
                    self.local_tee(L_DIV_OUT);
                    self.div_out_cached = true;
                }
                self.i32_const(16);
                self.op(0x76); // shr_u 16
                self.local_set(L_T1);
                self.store_vpr_lane(vd, de, L_T1);

                if self.div_dp_state != Some(true) {
                    self.local_get(L_RSP);
                    self.i32_const(1);
                    self.i32_store8(Rsp::OFF_DIV_DP);
                    self.div_dp_state = Some(true);
                }
            }
            0x24 => {
                // VCL: full inline +simd128 with 3 fast tiers:
                // 1) vco_zero == true -> 6-op u16x8.min + high-byte VCC store!
                // 2) cached VCH->VCL flags in L_F_* -> zero flag loads/mask expansions!
                // 3) general fallback via 256x16 static mask LUT + algebraic le_calc!
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);

                if vco_zero {
                    // sign = 0, ne = 0 -> new_cc_hi = ge_u(vs, vt), new_cc_lo unchanged,
                    // out = bitselect(vt, vs, ge_u(vs, vt)) == u16x8.min(vs, vt).
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0x36); // i16x8.ge_u
                    self.local_set(L_F_VCC_HI);
                    self.vcc_hi_cached = true;
                    self.vch_co_ce_cached = false;
                    self.vco_lo_cached = false;

                    if !dead_vcc {
                        self.local_get(L_RSP);
                        self.local_get(L_F_VCC_HI);
                        self.simd(0x84); // i16x8.bitmask
                        self.i32_store8(Rsp::OFF_VCC + 1);
                    }
                    // vco is already 0; clear vce = 0 only if not already zero in memory
                    if !self.vce_mem_zero {
                        self.local_get(L_RSP);
                        self.i32_const(0);
                        self.i32_store8(Rsp::OFF_VCE);
                        self.vce_mem_zero = true;
                    }

                    if !dead_vd || !dead_accl {
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(0x97); // i16x8.min_u
                        if !dead_accl {
                            self.local_set(L_ACCL);
                            if !dead_vd {
                                self.local_get(L_RSP);
                                self.local_get(L_ACCL);
                                self.store_vpr_tos(vd);
                            } else {
                                self.vcache_invalidate(vd);
                            }
                        } else {
                            self.local_set(L_VM0);
                            self.local_get(L_RSP);
                            self.local_get(L_VM0);
                            self.store_vpr_tos(vd);
                        }
                    } else {
                        self.vcache_invalidate(vd);
                    }
                } else {
                    let cached_all = self.vch_co_ce_cached && self.vcc_lo_cached && self.vcc_hi_cached;
                    if !cached_all {
                        self.local_get(L_RSP);
                        self.i32_load16_u(1, Rsp::OFF_VCO);
                        self.local_set(L_T0);
                        self.local_get(L_RSP);
                        self.i32_load16_u(1, Rsp::OFF_VCC);
                        self.local_set(L_T1);
                        self.local_get(L_T0);
                        self.i32_const(0xFF);
                        self.op(0x71);
                        self.emit_mask_from_u8_tos();
                        self.local_set(L_F_VCO_LO);
                        self.local_get(L_T0);
                        self.i32_const(8);
                        self.op(0x76);
                        self.emit_mask_from_u8_tos();
                        self.local_set(L_F_VCO_HI);
                        self.local_get(L_RSP);
                        self.i32_load8_u(Rsp::OFF_VCE);
                        self.emit_mask_from_u8_tos();
                        self.local_set(L_F_VCE);
                        if !self.vcc_lo_cached {
                            self.local_get(L_T1);
                            self.i32_const(0xFF);
                            self.op(0x71);
                            self.emit_mask_from_u8_tos();
                            self.local_set(L_F_VCC_LO);
                        }
                        if !self.vcc_hi_cached {
                            self.local_get(L_T1);
                            self.i32_const(8);
                            self.op(0x76);
                            self.emit_mask_from_u8_tos();
                            self.local_set(L_F_VCC_HI);
                        }
                    }
                    self.emit_vcl_core(
                        L_VS, L_VT, L_F_VCO_LO, L_F_VCO_HI, L_F_VCE, L_F_VCC_LO, L_F_VCC_HI,
                        L_VP1, L_VP0, L_VM0,
                    );
                    self.vcc_lo_cached = true;
                    self.vcc_hi_cached = true;
                    self.vch_co_ce_cached = false;
                    self.vco_lo_cached = false;

                    if !dead_vcc {
                        self.local_get(L_RSP);
                        self.local_get(L_F_VCC_LO);
                        self.simd(0x84);
                        self.local_get(L_F_VCC_HI);
                        self.simd(0x84);
                        self.i32_const(8);
                        self.op(0x74);
                        self.op(0x72);
                        self.i32_store16(1, Rsp::OFF_VCC);
                    }

                    if !self.vco_mem_zero {
                        self.local_get(L_RSP);
                        self.i32_const(0);
                        self.i32_store16(1, Rsp::OFF_VCO);
                        self.vco_mem_zero = true;
                    }
                    if !self.vce_mem_zero {
                        self.local_get(L_RSP);
                        self.i32_const(0);
                        self.i32_store8(Rsp::OFF_VCE);
                        self.vce_mem_zero = true;
                    }

                    if !dead_vd || !dead_accl {
                        self.local_get(L_VT);
                        self.simd(0x81); // i16x8.neg
                        self.local_get(L_VS);
                        self.local_get(L_F_VCC_LO);
                        self.simd(0x52);
                        self.local_get(L_VT);
                        self.local_get(L_VS);
                        self.local_get(L_F_VCC_HI);
                        self.simd(0x52);
                        self.local_get(L_F_VCO_LO);
                        self.simd(0x52);
                        if !dead_accl {
                            self.local_set(L_ACCL);
                            if !dead_vd {
                                self.local_get(L_RSP);
                                self.local_get(L_ACCL);
                                self.store_vpr_tos(vd);
                            } else {
                                self.vcache_invalidate(vd);
                            }
                        } else {
                            self.local_set(L_VM0);
                            self.local_get(L_RSP);
                            self.local_get(L_VM0);
                            self.store_vpr_tos(vd);
                        }
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
            }
            0x25 => {
                // VCH: full inline +simd128; caches all 5 flag masks in L_F_* for VCL/VMRG
                // and elides bitmask + memory stores when a following VCL consumes them in-block.
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);

                // L_F_VCO_LO = sign = lt_s(xor(vs, vt), 0)
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x51); // xor
                self.i16x8_splat_const(0);
                self.simd(0x2F); // lt_s
                self.local_set(L_F_VCO_LO);

                // L_VP0 = r_add = add(vs, vt), L_VP1 = r_sub = sub(vs, vt)
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x8E);
                self.local_set(L_VP0);
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x91);
                self.local_set(L_VP1);

                // L_VM0 = eq_m1 = eq(r_add, -1)  (algebraically identical to vs == !vt)
                self.local_get(L_VP0);
                self.i16x8_splat_const(-1);
                self.simd(0x2D);
                self.local_set(L_VM0);

                // L_F_VCE = and(sign, eq_m1)
                self.local_get(L_F_VCO_LO);
                self.local_get(L_VM0);
                self.simd(0x4E);
                self.local_set(L_F_VCE);

                // L_F_VCO_HI = ne = andnot(ne(bitselect(r_add, r_sub, sign), 0), eq_m1)
                self.local_get(L_VP0);
                self.local_get(L_VP1);
                self.local_get(L_F_VCO_LO);
                self.simd(0x52); // bitselect(r_add, r_sub, sign)
                self.i16x8_splat_const(0);
                self.simd(0x2E); // ne(..., 0)
                self.local_get(L_VM0);
                self.simd(0x4F); // andnot(..., eq_m1)
                self.local_set(L_F_VCO_HI);

                if !dead_vco_vce {
                    self.local_get(L_RSP);
                    self.local_get(L_F_VCE);
                    self.simd(0x84);
                    self.i32_store8(Rsp::OFF_VCE);

                    self.local_get(L_RSP);
                    self.local_get(L_F_VCO_LO);
                    self.simd(0x84);
                    self.local_get(L_F_VCO_HI);
                    self.simd(0x84);
                    self.i32_const(8);
                    self.op(0x74);
                    self.op(0x72);
                    self.i32_store16(1, Rsp::OFF_VCO);
                    self.vco_mem_zero = false;
                    self.vce_mem_zero = false;
                }

                // L_VP0 = le_s = le_s(r_add, 0), L_VP1 = ge_u = ge_s(r_sub, 0)
                self.local_get(L_VP0);
                self.i16x8_splat_const(0);
                self.simd(0x33); // i16x8.le_s
                self.local_set(L_VP0);
                self.local_get(L_VP1);
                self.i16x8_splat_const(0);
                self.simd(0x35); // i16x8.ge_s
                self.local_set(L_VP1);

                if !dead_vd || !dead_accl {
                    // out = bitselect(bitselect(neg(vt), vs, le_s), bitselect(vt, vs, ge_u), sign)
                    self.local_get(L_VT);
                    self.simd(0x81);
                    self.local_get(L_VS);
                    self.local_get(L_VP0);
                    self.simd(0x52);
                    self.local_get(L_VT);
                    self.local_get(L_VS);
                    self.local_get(L_VP1);
                    self.simd(0x52);
                    self.local_get(L_F_VCO_LO);
                    self.simd(0x52);
                    if !dead_accl {
                        self.local_set(L_ACCL);
                        if !dead_vd {
                            self.local_get(L_RSP);
                            self.local_get(L_ACCL);
                            self.store_vpr_tos(vd);
                        } else {
                            self.vcache_invalidate(vd);
                        }
                    } else {
                        self.local_set(L_VS);
                        self.local_get(L_RSP);
                        self.local_get(L_VS);
                        self.store_vpr_tos(vd);
                    }
                } else {
                    self.vcache_invalidate(vd);
                }

                // L_VT = t_neg = lt_s(vt, 0)
                self.local_get(L_VT);
                self.i16x8_splat_const(0);
                self.simd(0x2F);
                self.local_set(L_VT);

                // L_F_VCC_LO = bitselect(le_s, t_neg, sign), L_F_VCC_HI = bitselect(t_neg, ge_u, sign)
                self.local_get(L_VP0);
                self.local_get(L_VT);
                self.local_get(L_F_VCO_LO);
                self.simd(0x52);
                self.local_set(L_F_VCC_LO);

                self.local_get(L_VT);
                self.local_get(L_VP1);
                self.local_get(L_F_VCO_LO);
                self.simd(0x52);
                self.local_set(L_F_VCC_HI);

                self.vch_co_ce_cached = true;
                self.vco_lo_cached = true;
                self.vcc_lo_cached = true;
                self.vcc_hi_cached = true;

                if !dead_vcc {
                    self.local_get(L_RSP);
                    self.local_get(L_F_VCC_LO);
                    self.simd(0x84);
                    self.local_get(L_F_VCC_HI);
                    self.simd(0x84);
                    self.i32_const(8);
                    self.op(0x74);
                    self.op(0x72);
                    self.i32_store16(1, Rsp::OFF_VCC);
                }
            }
            0x26 => {
                // VCR: full inline +simd128; caches L_F_VCC_LO/HI for VMRG.
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);

                // L_VM0 = sign = lt_s(xor(vs, vt), 0)
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x51);
                self.i16x8_splat_const(0);
                self.simd(0x2F);
                self.local_set(L_VM0);

                // L_VP0 = le_s = lt_s(add(vs, vt), 0), L_VP1 = ge_u = ge_s(sub(vs, vt), 0)
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x8E);
                self.i16x8_splat_const(0);
                self.simd(0x2F);
                self.local_set(L_VP0);

                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x91);
                self.i16x8_splat_const(0);
                self.simd(0x35);
                self.local_set(L_VP1);

                if !dead_vd || !dead_accl {
                    // out = bitselect(bitselect(not(vt), vs, le_s), bitselect(vt, vs, ge_u), sign)
                    self.local_get(L_VT);
                    self.simd(0x4D); // not(vt)
                    self.local_get(L_VS);
                    self.local_get(L_VP0);
                    self.simd(0x52);
                    self.local_get(L_VT);
                    self.local_get(L_VS);
                    self.local_get(L_VP1);
                    self.simd(0x52);
                    self.local_get(L_VM0);
                    self.simd(0x52);
                    if !dead_accl {
                        self.local_set(L_ACCL);
                        if !dead_vd {
                            self.local_get(L_RSP);
                            self.local_get(L_ACCL);
                            self.store_vpr_tos(vd);
                        } else {
                            self.vcache_invalidate(vd);
                        }
                    } else {
                        self.local_set(L_VS);
                        self.local_get(L_RSP);
                        self.local_get(L_VS);
                        self.store_vpr_tos(vd);
                    }
                } else {
                    self.vcache_invalidate(vd);
                }

                // L_VT = t_neg = lt_s(vt, 0)
                self.local_get(L_VT);
                self.i16x8_splat_const(0);
                self.simd(0x2F);
                self.local_set(L_VT);

                self.local_get(L_VP0);
                self.local_get(L_VT);
                self.local_get(L_VM0);
                self.simd(0x52);
                self.local_set(L_F_VCC_LO);

                self.local_get(L_VT);
                self.local_get(L_VP1);
                self.local_get(L_VM0);
                self.simd(0x52);
                self.local_set(L_F_VCC_HI);

                self.vcc_lo_cached = true;
                self.vcc_hi_cached = true;
                self.vch_co_ce_cached = false;
                self.vco_lo_cached = false;

                if !dead_vcc {
                    self.local_get(L_RSP);
                    self.local_get(L_F_VCC_LO);
                    self.simd(0x84);
                    self.local_get(L_F_VCC_HI);
                    self.simd(0x84);
                    self.i32_const(8);
                    self.op(0x74);
                    self.op(0x72);
                    self.i32_store16(1, Rsp::OFF_VCC);
                }

                if !vco_zero && !self.vco_mem_zero {
                    self.local_get(L_RSP);
                    self.i32_const(0);
                    self.i32_store16(1, Rsp::OFF_VCO);
                }
                self.vco_mem_zero = true;
                if !self.vce_mem_zero {
                    self.local_get(L_RSP);
                    self.i32_const(0);
                    self.i32_store8(Rsp::OFF_VCE);
                    self.vce_mem_zero = true;
                }
            }
            0x30 | 0x31 | 0x34 | 0x35 => {
                // VRCP / VRCPL / VRSQ / VRSQL: full inline integer + ROM lookup with
                // static div_dp specialization, L_DIV_IN/L_DIV_OUT local caching, single
                // zero/-32768 guard, branchless data abs, and shift-fused ROM indexing.
                let de = vs & 7;
                let se = e & 7;
                let sqrt = funct >= 0x34;
                let is_low = funct == 0x31 || funct == 0x35;
                let known_dp = if is_low { self.div_dp_state } else { Some(false) };
                let lane_off = Rsp::OFF_VPR + (vt as u32) * 16 + (se as u32) * 2;

                // 1. Update ACC_LO directly in SIMD local.
                if !dead_accl {
                    self.load_vte(vt, e);
                    self.local_set(L_ACCL);
                }

                // 2. Compute `div_in` into L_T0 (and `dp` into L_T2 only when dynamic).
                let cached_vt = self.vcache_find(vt);
                match known_dp {
                    Some(true) => {
                        if self.div_in_hi_cached {
                            self.local_get(L_DIV_IN);
                        } else {
                            self.local_get(L_RSP);
                            self.i32_load(2, Rsp::OFF_DIV_IN);
                            self.i32_const(!0xFFFFi32);
                            self.op(0x71); // and
                        }
                        if let Some(loc) = cached_vt {
                            self.local_get(loc);
                            self.simd(0x19); // i16x8.extract_lane_u
                            self.op(se as u8);
                        } else {
                            self.local_get(L_RSP);
                            self.i32_load16_u(1, lane_off);
                        }
                        self.op(0x72); // or
                        self.local_set(L_T0);
                    }
                    Some(false) => {
                        if let Some(loc) = cached_vt {
                            self.local_get(loc);
                            self.simd(0x18); // i16x8.extract_lane_s
                            self.op(se as u8);
                        } else {
                            self.local_get(L_RSP);
                            self.i32_load16_s(1, lane_off);
                        }
                        self.local_set(L_T0);
                    }
                    None => {
                        self.local_get(L_RSP);
                        self.i32_load8_u(Rsp::OFF_DIV_DP);
                        self.local_tee(L_T2);
                        self.op(0x04);
                        self.op(0x7F); // if (result i32)
                        if self.div_in_hi_cached {
                            self.local_get(L_DIV_IN);
                        } else {
                            self.local_get(L_RSP);
                            self.i32_load(2, Rsp::OFF_DIV_IN);
                            self.i32_const(!0xFFFFi32);
                            self.op(0x71); // and
                        }
                        if let Some(loc) = cached_vt {
                            self.local_get(loc);
                            self.simd(0x19); // i16x8.extract_lane_u
                            self.op(se as u8);
                        } else {
                            self.local_get(L_RSP);
                            self.i32_load16_u(1, lane_off);
                        }
                        self.op(0x72); // or
                        self.op(0x05); // else
                        if let Some(loc) = cached_vt {
                            self.local_get(loc);
                            self.simd(0x18); // i16x8.extract_lane_s
                            self.op(se as u8);
                        } else {
                            self.local_get(L_RSP);
                            self.i32_load16_s(1, lane_off);
                        }
                        self.op(0x0B); // end
                        self.local_set(L_T0);
                    }
                }
                self.div_in_hi_cached = false;

                // Store `div_in` and clear `div_dp = 0` (skipping redundant store when already 0).
                self.local_get(L_RSP);
                self.local_get(L_T0);
                self.i32_store(2, Rsp::OFF_DIV_IN);
                if self.div_dp_state != Some(false) {
                    self.local_get(L_RSP);
                    self.i32_const(0);
                    self.i32_store8(Rsp::OFF_DIV_DP);
                    self.div_dp_state = Some(false);
                }

                // 3. Compute `div_out`: call-free inline (zero ARM64 NEON clobber!).
                self.emit_div_calc_core(L_T0, None, sqrt, known_dp, L_T1, L_T2);
                self.local_set(L_DIV_OUT);
                self.div_out_cached = true;

                // 4. Store `div_out` and `vpr[vd][de] = div_out as u16`.
                self.local_get(L_RSP);
                self.local_get(L_DIV_OUT);
                self.i32_store(2, Rsp::OFF_DIV_OUT);
                self.store_vpr_lane(vd, de, L_DIV_OUT);
            }
            0x00 | 0x01 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x0C | 0x0D | 0x0E | 0x0F => {
                self.emit_vmul(
                    funct, vs, vt, e, vd, dead_vd, dead_accl, dead_acchm, accl_zero,
                );
            }
            0x10 | 0x11 => {
                // VADD / VSUB:
                // 1) vco_zero == true -> 2-op i16x8.add/sub + add_sat_s/sub_sat_s!
                // 2) vco_lo_cached (from VADDC/VSUBC/VCH) -> branchless 16-bit SIMD using L_F_VCO_LO!
                // 3) general -> branchless 16-bit SIMD via MASK8_TABLE (zero i32x4 widen, zero branch!).
                let was_vco_lo_cached = self.vco_lo_cached;
                self.vch_co_ce_cached = false;
                self.vco_lo_cached = false;
                let is_add = funct == 0x10;
                if vco_zero {
                    if dead_vd && dead_accl {
                        self.vcache_invalidate(vd);
                        return;
                    }
                    self.load_vpr(vs);
                    self.local_set(L_VS);
                    if vs == vt && e == 0 {
                        self.local_get(L_VS);
                    } else {
                        self.load_vte(vt, e);
                    }
                    self.local_set(L_VT);
                    if !dead_accl {
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(if is_add { 0x8E } else { 0x91 }); // i16x8.add / sub
                        self.local_set(L_ACCL);
                    }
                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(if is_add { 0x8F } else { 0x92 }); // i16x8.add_sat_s / sub_sat_s
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                } else if was_vco_lo_cached {
                    // Consumes L_F_VCO_LO directly from preceding VADDC/VSUBC/VCH (zero load, zero branch!).
                    if !dead_vd || !dead_accl {
                        self.load_vpr(vs);
                        self.local_set(L_VS);
                        if vs == vt && e == 0 {
                            self.local_get(L_VS);
                        } else {
                            self.load_vte(vt, e);
                        }
                        self.local_set(L_VT);

                        if !dead_accl {
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(if is_add { 0x8E } else { 0x91 });
                            self.local_get(L_F_VCO_LO);
                            self.simd(if is_add { 0x91 } else { 0x8E });
                            self.local_set(L_ACCL);
                        }
                        if !dead_vd {
                            self.local_get(L_RSP);
                            self.emit_vadd_sub_carry_vd_core(is_add, L_VS, L_VT, L_F_VCO_LO, L_VP0);
                            self.store_vpr_tos(vd);
                        } else {
                            self.vcache_invalidate(vd);
                        }
                    } else {
                        self.vcache_invalidate(vd);
                    }
                    if !self.vco_mem_zero {
                        self.local_get(L_RSP);
                        self.i32_const(0);
                        self.i32_store16(1, Rsp::OFF_VCO);
                        self.vco_mem_zero = true;
                    }
                } else {
                    self.load_vpr(vs);
                    self.local_set(L_VS);
                    if vs == vt && e == 0 {
                        self.local_get(L_VS);
                    } else {
                        self.load_vte(vt, e);
                    }
                    self.local_set(L_VT);

                    self.local_get(L_RSP);
                    self.i32_load16_u(1, Rsp::OFF_VCO);
                    self.local_tee(L_T0);
                    self.op(0x45); // vco == 0 fast path (zero MASK8 lookup, zero store)
                    self.op(0x04);
                    self.op(0x40);
                    if !dead_accl {
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(if is_add { 0x8E } else { 0x91 });
                        self.local_set(L_ACCL);
                    }
                    if !dead_vd {
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(if is_add { 0x8F } else { 0x92 });
                        self.local_set(L_VM0);
                    }
                    self.op(0x05);
                    if !dead_vd || !dead_accl {
                        self.local_get(L_T0);
                        self.i32_const(0xFF);
                        self.op(0x71);
                        self.emit_mask_from_u8_tos();
                        self.local_set(L_VM0);
                        if !dead_accl {
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(if is_add { 0x8E } else { 0x91 });
                            self.local_get(L_VM0);
                            self.simd(if is_add { 0x91 } else { 0x8E });
                            self.local_set(L_ACCL);
                        }
                        if !dead_vd {
                            self.emit_vadd_sub_carry_vd_core(is_add, L_VS, L_VT, L_VM0, L_VP0);
                            self.local_set(L_VM0);
                        }
                    }
                    self.local_get(L_RSP);
                    self.i32_const(0);
                    self.i32_store16(1, Rsp::OFF_VCO);
                    self.op(0x0B);
                    self.vco_mem_zero = true;

                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_VM0);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
            }
            0x13 => {
                // VABS
                if dead_vd && dead_accl {
                    self.vcache_invalidate(vd);
                    return;
                }
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);
                // s_neg -> L_VP0, s_zero -> L_VP1
                self.local_get(L_VS);
                self.i16x8_splat_const(0);
                self.simd(0x2F); // i16x8.lt_s
                self.local_set(L_VP0);

                self.local_get(L_VS);
                self.i16x8_splat_const(0);
                self.simd(0x2D); // i16x8.eq
                self.local_set(L_VP1);

                if !dead_accl {
                    // acc = andnot(bitselect(neg(vt), vt, s_neg), s_zero)
                    self.local_get(L_VT);
                    self.simd(0x81); // i16x8.neg
                    self.local_get(L_VT);
                    self.local_get(L_VP0);
                    self.simd(0x52); // v128.bitselect
                    self.local_get(L_VP1);
                    self.simd(0x4F); // v128.andnot
                    self.local_set(L_ACCL);
                }

                if !dead_vd {
                    // vd = andnot(bitselect(sub_sat_s(0, vt), vt, s_neg), s_zero)
                    self.local_get(L_RSP);
                    self.i16x8_splat_const(0);
                    self.local_get(L_VT);
                    self.simd(0x92); // i16x8.sub_sat_s
                    self.local_get(L_VT);
                    self.local_get(L_VP0);
                    self.simd(0x52);
                    self.local_get(L_VP1);
                    self.simd(0x4F);
                    self.store_vpr_tos(vd);
                } else {
                    self.vcache_invalidate(vd);
                }
            }
            0x14 => {
                // VADDC: caches carry mask directly in L_F_VCO_LO for following VADD/VSUB
                // and elides bitmask + memory store when VADD/VSUB consumes VCO in-block.
                self.vch_co_ce_cached = false;
                self.vco_lo_cached = true;
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x8E); // i16x8.add
                let res_loc = if !dead_accl { L_ACCL } else { L_VM0 };
                self.local_tee(res_loc);
                self.local_get(L_VS);
                self.simd(0x30); // i16x8.lt_u
                if !dead_vco_vce {
                    self.local_tee(L_F_VCO_LO);
                    self.simd(0x84); // i16x8.bitmask
                    self.local_set(L_T0);
                    self.local_get(L_RSP);
                    self.local_get(L_T0);
                    self.i32_store16(1, Rsp::OFF_VCO);
                    self.vco_mem_zero = false;
                } else {
                    self.local_set(L_F_VCO_LO);
                }
                if !dead_vd {
                    self.local_get(L_RSP);
                    self.local_get(res_loc);
                    self.store_vpr_tos(vd);
                } else {
                    self.vcache_invalidate(vd);
                }
            }
            0x15 => {
                // VSUBC: caches borrow mask directly in L_F_VCO_LO for following VSUB/VADD
                // and elides bitmask + memory store when VSUB/VADD consumes VCO in-block.
                self.vch_co_ce_cached = false;
                self.vco_lo_cached = true;
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);
                let res_loc = if !dead_accl { L_ACCL } else { L_VM0 };
                if !dead_vd || !dead_accl {
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0x91); // i16x8.sub
                    self.local_set(res_loc);
                }

                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x30); // i16x8.lt_u -> borrow
                self.local_set(L_F_VCO_LO);

                if !dead_vco_vce {
                    self.local_get(L_RSP);
                    self.local_get(L_F_VCO_LO);
                    self.simd(0x84); // i16x8.bitmask
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0x2E); // i16x8.ne
                    self.simd(0x84); // i16x8.bitmask
                    self.i32_const(8);
                    self.op(0x74);
                    self.op(0x72);
                    self.i32_store16(1, Rsp::OFF_VCO);
                    self.vco_mem_zero = false;
                }

                if !dead_vd {
                    self.local_get(L_RSP);
                    self.local_get(res_loc);
                    self.store_vpr_tos(vd);
                } else {
                    self.vcache_invalidate(vd);
                }
            }
            0x20..=0x23 => {
                // VLT / VEQ / VNE / VGE — 100% inline Wasm SIMD128 for BOTH vco == 0 and vco != 0!
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);
                if vco_zero {
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(match funct {
                        0x20 => 0x2F, // i16x8.lt_s
                        0x21 => 0x2D, // i16x8.eq
                        0x22 => 0x2E, // i16x8.ne
                        _ => 0x35,    // i16x8.ge_s
                    });
                    self.local_tee(L_F_VCC_LO);
                } else {
                    // Load vco (lo=sign, hi=ne), clear vco = 0
                    self.local_get(L_RSP);
                    self.i32_load16_u(1, Rsp::OFF_VCO);
                    self.local_set(L_T0);
                    self.local_get(L_RSP);
                    self.i32_const(0);
                    self.i32_store16(1, Rsp::OFF_VCO);
                    // ne mask -> L_VP0
                    self.local_get(L_T0);
                    self.i32_const(8);
                    self.op(0x76); // shr_u 8
                    self.emit_mask_from_u8_tos();
                    self.local_set(L_VP0);
                    match funct {
                        0x20 => {
                            // VLT: ((sign & ne) & eq) | (vs <s vt)
                            self.local_get(L_T0);
                            self.i32_const(0xFF);
                            self.op(0x71);
                            self.emit_mask_from_u8_tos();
                            self.local_get(L_VP0);
                            self.simd(0x4E); // sign & ne
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(0x2D); // eq
                            self.simd(0x4E); // (sign & ne) & eq
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(0x2F); // lt_s
                            self.simd(0x50); // or
                        }
                        0x21 => {
                            // VEQ: eq & !ne
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(0x2D); // eq
                            self.local_get(L_VP0);
                            self.simd(0x4F); // v128.andnot(eq, ne)
                        }
                        0x22 => {
                            // VNE: ne | (vs != vt)
                            self.local_get(L_VP0);
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(0x2E); // ne
                            self.simd(0x50); // or
                        }
                        _ => {
                            // VGE: (eq & !(sign & ne)) | (vs >s vt)
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(0x2D); // eq
                            self.local_get(L_T0);
                            self.i32_const(0xFF);
                            self.op(0x71);
                            self.emit_mask_from_u8_tos();
                            self.local_get(L_VP0);
                            self.simd(0x4E); // sign & ne
                            self.simd(0x4F); // v128.andnot(eq, sign & ne)
                            self.local_get(L_VS);
                            self.local_get(L_VT);
                            self.simd(0x31); // i16x8.gt_s
                            self.simd(0x50); // or
                        }
                    }
                    self.local_tee(L_F_VCC_LO);
                }
                self.vcc_lo_cached = true;
                self.vcc_hi_cached = false;
                self.vch_co_ce_cached = false;
                self.vco_lo_cached = false;
                self.vco_mem_zero = true;
                if !dead_vcc {
                    self.simd(0x84); // i16x8.bitmask -> cc
                    self.local_set(L_T0);
                    self.local_get(L_RSP);
                    self.local_get(L_T0);
                    self.i32_store16(1, Rsp::OFF_VCC);
                } else {
                    self.op(0x1A); // drop L_F_VCC_LO
                }
                if !dead_vd || !dead_accl {
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    if vco_zero && (funct == 0x20 || funct == 0x23) {
                        // Parallel min_s / max_s avoids serial dependency on L_F_VCC_LO.
                        self.simd(if funct == 0x20 { 0x96 } else { 0x98 });
                    } else {
                        self.local_get(L_F_VCC_LO);
                        self.simd(0x52); // bitselect
                    }
                    if !dead_accl {
                        self.local_set(L_ACCL);
                        if !dead_vd {
                            self.local_get(L_RSP);
                            self.local_get(L_ACCL);
                            self.store_vpr_tos(vd);
                        } else {
                            self.vcache_invalidate(vd);
                        }
                    } else {
                        self.local_set(L_VM0);
                        self.local_get(L_RSP);
                        self.local_get(L_VM0);
                        self.store_vpr_tos(vd);
                    }
                } else {
                    self.vcache_invalidate(vd);
                }
            }
            0x27 => {
                // VMRG: 1-op SIMD bitselect when L_F_VCC_LO is cached from VLT..VGE/VCH/VCL/VCR!
                self.vch_co_ce_cached = false;
                self.vco_lo_cached = false;
                if !vco_zero && !self.vco_mem_zero {
                    self.local_get(L_RSP);
                    self.i32_const(0);
                    self.i32_store16(1, Rsp::OFF_VCO);
                }
                self.vco_mem_zero = true;
                if dead_vd && dead_accl {
                    self.vcache_invalidate(vd);
                    return;
                }
                self.load_vpr(vs);
                self.local_set(L_VS);
                self.load_vte(vt, e);
                self.local_set(L_VT);
                self.local_get(L_VS);
                self.local_get(L_VT);
                if self.vcc_lo_cached {
                    self.local_get(L_F_VCC_LO);
                } else {
                    self.local_get(L_RSP);
                    self.i32_load8_u(Rsp::OFF_VCC);
                    self.emit_mask_from_u8_tos();
                    self.local_tee(L_F_VCC_LO);
                    self.vcc_lo_cached = true;
                }
                self.simd(0x52); // bitselect
                if !dead_accl {
                    self.local_set(L_ACCL);
                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_ACCL);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                } else {
                    self.local_set(L_VM0);
                    self.local_get(L_RSP);
                    self.local_get(L_VM0);
                    self.store_vpr_tos(vd);
                }
            }
            0x28..=0x2D => {
                // VAND / VNAND / VOR / VNOR / VXOR / VNXOR
                if dead_vd && dead_accl {
                    self.vcache_invalidate(vd);
                    return;
                }
                if dead_accl {
                    self.local_get(L_RSP);
                }
                if vs == vt && e == 0 {
                    match funct {
                        0x2C => self.v128_const([0; 16]),       // VXOR v, v -> 0
                        0x2D => self.v128_const([0xFF; 16]),    // VNXOR v, v -> ~0
                        0x28 | 0x2A => self.load_vpr(vs),       // VAND/VOR v, v -> v
                        _ => {
                            self.load_vpr(vs);
                            self.simd(0x4D); // VNAND/VNOR v, v -> !v
                        }
                    }
                } else {
                    self.load_vpr(vs);
                    self.load_vte(vt, e);
                    match funct {
                        0x28 => self.simd(0x4E), // and
                        0x29 => {
                            self.simd(0x4E);
                            self.simd(0x4D);
                        }
                        0x2A => self.simd(0x50), // or
                        0x2B => {
                            self.simd(0x50);
                            self.simd(0x4D);
                        }
                        0x2C => self.simd(0x51), // xor
                        _ => {
                            self.simd(0x51);
                            self.simd(0x4D);
                        }
                    }
                }
                if dead_accl {
                    self.store_vpr_tos(vd);
                } else {
                    self.local_set(L_ACCL);
                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_ACCL);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
            }
            _ => {
                // Unreachable for safe ops, defensive helper fallback
                self.local_get(L_RSP);
                self.local_get(L_ACC0);
                self.v128_store(2, Rsp::OFF_ACC_HI_MD);
                self.local_get(L_RSP);
                self.local_get(L_ACC1);
                self.v128_store(2, Rsp::OFF_ACC_HI_MD + 16);
                self.local_get(L_RSP);
                self.local_get(L_ACCL);
                self.v128_store(2, Rsp::OFF_ACC_LO);
                self.vcache_flush_all();
                self.call_helper(instr);
                self.vcache_clear();
                self.local_get(L_RSP);
                self.v128_load(2, Rsp::OFF_ACC_HI_MD);
                self.local_set(L_ACC0);
                self.local_get(L_RSP);
                self.v128_load(2, Rsp::OFF_ACC_HI_MD + 16);
                self.local_set(L_ACC1);
                self.local_get(L_RSP);
                self.v128_load(2, Rsp::OFF_ACC_LO);
                self.local_set(L_ACCL);
            }
        }
    }

    /// Exact 48-bit SIMD multiply / MAC operating directly on Wasm locals `$acc0`, `$acc1`, `$accl`.
    /// When `dead_vd` is true, `vpr[vd]` is overwritten later in the same basic block before any read.
    /// When `dead_accl` is true, `L_ACCL` is overwritten later in the same block before any read.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn emit_vmul(
        &mut self,
        funct: u32,
        vs: usize,
        vt: usize,
        e: usize,
        vd: usize,
        dead_vd: bool,
        dead_accl: bool,
        dead_acchm: bool,
        accl_zero: bool,
    ) {
        let e = e & 15;
        // Ultra-fast 1-op SIMD128 paths when acc_hi_md is dead:
        // - VMULF (0x00): `i16x8.q15mulr_sat_s` (ARM64 `SQRDMULH`) is 100% bit-exact for all 2^32 pairs!
        // - VMUDN (0x06): low 16 bits of (vs_u16 * vt_s16) is exact `i16x8.mul`.
        if funct == 0x00 && dead_acchm {
            if dead_accl && dead_vd {
                self.vcache_invalidate(vd);
                return;
            }
            if dead_accl {
                self.local_get(L_RSP);
                self.load_vpr(vs);
                if vs == vt && e == 0 {
                    self.local_tee(L_VS);
                    self.local_get(L_VS);
                } else {
                    self.load_vte(vt, e);
                }
                self.simd(0x82); // i16x8.q15mulr_sat_s
                self.store_vpr_tos(vd);
                return;
            }
            self.load_vpr(vs);
            self.local_set(L_VS);
            if vs == vt && e == 0 {
                self.local_get(L_VS);
            } else {
                self.load_vte(vt, e);
            }
            self.local_set(L_VT);
            self.local_get(L_VS);
            self.local_get(L_VT);
            self.simd(0x95); // i16x8.mul
            self.i32_const(1);
            self.simd(0x8B); // i16x8.shl
            self.i16x8_splat_const(-32768);
            self.simd(0x8E); // i16x8.add
            self.local_set(L_ACCL);
            if !dead_vd {
                self.local_get(L_RSP);
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0x82); // i16x8.q15mulr_sat_s
                self.store_vpr_tos(vd);
            } else {
                self.vcache_invalidate(vd);
            }
            return;
        }
        if funct == 0x06 && dead_acchm {
            if dead_accl && dead_vd {
                self.vcache_invalidate(vd);
                return;
            }
            self.load_vpr(vs);
            if vs == vt && e == 0 {
                self.local_tee(L_VS);
                self.local_get(L_VS);
            } else {
                self.load_vte(vt, e);
            }
            self.simd(0x95); // i16x8.mul
            if !dead_accl && !dead_vd {
                self.local_set(L_ACCL);
                self.local_get(L_RSP);
                self.local_get(L_ACCL);
                self.store_vpr_tos(vd);
            } else if !dead_accl {
                self.local_set(L_ACCL);
                self.vcache_invalidate(vd);
            } else {
                self.local_set(L_VM0);
                self.local_get(L_RSP);
                self.local_get(L_VM0);
                self.store_vpr_tos(vd);
            }
            return;
        }

        self.load_vpr(vs);
        self.local_set(L_VS);
        if vs == vt && e == 0 {
            self.local_get(L_VS);
        } else {
            self.load_vte(vt, e);
        }
        self.local_set(L_VT);

        if funct & 8 == 0 {
            // Non-accumulating: VMULF, VMULU, VMUDL, VMUDM, VMUDN, VMUDH
            match funct {
                0x00 | 0x01 => {
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0xBC);
                    self.local_set(L_VP0);
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0xBD);
                    self.local_set(L_VP1);

                    if !dead_accl {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.i32_const(1);
                        self.simd(0x8B); // i16x8.shl
                        self.i16x8_splat_const(-32768); // 0x8000
                        self.simd(0x8E); // i16x8.add
                        self.local_set(L_ACCL);
                    }

                    self.local_get(L_VP0);
                    self.i32x4_splat_const(0x4000);
                    self.simd(0xAE);
                    self.i32_const(15);
                    self.simd(0xAC); // i32x4.shr_s
                    self.local_set(L_ACC0);

                    self.local_get(L_VP1);
                    self.i32x4_splat_const(0x4000);
                    self.simd(0xAE);
                    self.i32_const(15);
                    self.simd(0xAC);
                    self.local_set(L_ACC1);

                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_ACC0);
                        self.local_get(L_ACC1);
                        if funct == 0x00 {
                            self.simd(0x85); // narrow_i32x4_s
                        } else {
                            self.simd(0x86); // narrow_i32x4_u
                            self.local_tee(L_VM0);
                            self.local_get(L_VM0);
                            self.i32_const(15);
                            self.simd(0x8C); // i16x8.shr_s
                            self.simd(0x50); // v128.or
                        }
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
                0x04 => {
                    // VMUDL
                    if !dead_accl || !dead_vd {
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(0xBE); // extmul_low_u
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(0xBF); // extmul_high_u
                        self.i8x16_shuffle(SHUF_PACK_HI16);
                        self.local_set(L_ACCL);
                    }
                    if !dead_acchm {
                        self.v128_const([0; 16]);
                        self.local_tee(L_ACC0);
                        self.local_set(L_ACC1);
                    }
                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_ACCL);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
                0x05 => {
                    // VMUDM: s signed * t unsigned
                    if e >= 8 {
                        self.local_get(L_VT);
                        self.simd(0xA9); // extend_low_u (all 8 lanes identical!)
                        self.local_set(L_VT);
                        self.local_get(L_VS);
                        self.simd(0xA7);
                        self.local_get(L_VT);
                        self.simd(0xB5);
                        self.local_set(L_VP0);
                        self.local_get(L_VS);
                        self.simd(0xA8);
                        self.local_get(L_VT);
                        self.simd(0xB5);
                        self.local_set(L_VP1);
                    } else {
                        self.local_get(L_VS);
                        self.simd(0xA7); // extend_low_s
                        self.local_get(L_VT);
                        self.simd(0xA9); // extend_low_u
                        self.simd(0xB5); // i32x4.mul
                        self.local_set(L_VP0);

                        self.local_get(L_VS);
                        self.simd(0xA8); // extend_high_s
                        self.local_get(L_VT);
                        self.simd(0xAA); // extend_high_u
                        self.simd(0xB5);
                        self.local_set(L_VP1);
                    }

                    if !dead_acchm {
                        self.local_get(L_VP0);
                        self.i32_const(16);
                        self.simd(0xAC);
                        self.local_set(L_ACC0);

                        self.local_get(L_VP1);
                        self.i32_const(16);
                        self.simd(0xAC);
                        self.local_set(L_ACC1);
                    }

                    if !dead_accl {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.local_set(L_ACCL);
                    }

                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_HI16);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
                0x06 => {
                    // VMUDN: s unsigned * t signed
                    if e >= 8 {
                        self.local_get(L_VT);
                        self.simd(0xA7); // extend_low_s (all 8 lanes identical!)
                        self.local_set(L_VT);
                        self.local_get(L_VS);
                        self.simd(0xA9);
                        self.local_get(L_VT);
                        self.simd(0xB5);
                        self.local_set(L_VP0);
                        self.local_get(L_VS);
                        self.simd(0xAA);
                        self.local_get(L_VT);
                        self.simd(0xB5);
                        self.local_set(L_VP1);
                    } else {
                        self.local_get(L_VS);
                        self.simd(0xA9); // extend_low_u
                        self.local_get(L_VT);
                        self.simd(0xA7); // extend_low_s
                        self.simd(0xB5);
                        self.local_set(L_VP0);

                        self.local_get(L_VS);
                        self.simd(0xAA); // extend_high_u
                        self.local_get(L_VT);
                        self.simd(0xA8); // extend_high_s
                        self.simd(0xB5);
                        self.local_set(L_VP1);
                    }

                    if !dead_acchm {
                        self.local_get(L_VP0);
                        self.i32_const(16);
                        self.simd(0xAC);
                        self.local_set(L_ACC0);

                        self.local_get(L_VP1);
                        self.i32_const(16);
                        self.simd(0xAC);
                        self.local_set(L_ACC1);
                    }

                    if !dead_accl || !dead_vd {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.local_set(L_ACCL);
                    }

                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_ACCL);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
                _ => {
                    // 0x07 VMUDH
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0xBC);
                    self.local_set(L_ACC0);
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0xBD);
                    self.local_set(L_ACC1);
                    if !dead_accl {
                        self.v128_const([0; 16]);
                        self.local_set(L_ACCL);
                    }
                    if !dead_vd {
                        self.local_get(L_RSP);
                        self.local_get(L_ACC0);
                        self.local_get(L_ACC1);
                        self.simd(0x85);
                        self.store_vpr_tos(vd);
                    } else {
                        self.vcache_invalidate(vd);
                    }
                }
            }
            return;
        }

        // Accumulating: VMADH (0x0F) fast path (does not touch acc_lo!)
        if funct == 0x0F {
            self.local_get(L_ACC0);
            self.local_get(L_VS);
            self.local_get(L_VT);
            self.simd(0xBC);
            self.simd(0xAE);
            self.local_set(L_ACC0);

            self.local_get(L_ACC1);
            self.local_get(L_VS);
            self.local_get(L_VT);
            self.simd(0xBD);
            self.simd(0xAE);
            self.local_set(L_ACC1);

            if !dead_vd {
                self.local_get(L_RSP);
                self.local_get(L_ACC0);
                self.local_get(L_ACC1);
                self.simd(0x85);
                self.store_vpr_tos(vd);
            } else {
                self.vcache_invalidate(vd);
            }
            return;
        }

        // Accumulating ops that update acc_lo + carry into acc_hi_md
        match funct & 7 {
            0 | 1 => {
                // VMACF / VMACU
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0xBC);
                self.local_set(L_VP0);
                self.local_get(L_VS);
                self.local_get(L_VT);
                self.simd(0xBD);
                self.local_set(L_VP1);

                if accl_zero {
                    if !dead_accl {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.i32_const(1);
                        self.simd(0x8B); // shl
                        self.local_set(L_ACCL);
                    }
                    self.local_get(L_ACC0);
                    self.local_get(L_VP0);
                    self.i32_const(15);
                    self.simd(0xAC);
                    self.simd(0xAE);
                    self.local_set(L_ACC0);

                    self.local_get(L_ACC1);
                    self.local_get(L_VP1);
                    self.i32_const(15);
                    self.simd(0xAC);
                    self.simd(0xAE);
                    self.local_set(L_ACC1);
                } else {
                    // Algebraic carry-free 48-bit VMACF/VMACU:
                    // (p + (accl >>u 1)) never overflows i32 ([-0x3FFF_8000, 0x4000_7FFF])
                    // and ((p + (accl >>u 1)) >>s 15) == (p >>s 15) + carry(accl + 2*p_lo).
                    self.local_get(L_ACCL);
                    self.i32_const(1);
                    self.simd(0x8D); // i16x8.shr_u 1 -> a_hi
                    self.local_set(L_VS);

                    self.local_get(L_ACC0);
                    self.local_get(L_VP0);
                    self.local_get(L_VS);
                    self.simd(0xA9); // i32x4.extend_low_i16x8_u
                    self.simd(0xAE); // i32x4.add
                    self.i32_const(15);
                    self.simd(0xAC); // i32x4.shr_s 15
                    self.simd(0xAE); // i32x4.add
                    self.local_set(L_ACC0);

                    self.local_get(L_ACC1);
                    self.local_get(L_VP1);
                    self.local_get(L_VS);
                    self.simd(0xAA); // i32x4.extend_high_i16x8_u
                    self.simd(0xAE); // i32x4.add
                    self.i32_const(15);
                    self.simd(0xAC); // i32x4.shr_s 15
                    self.simd(0xAE); // i32x4.add
                    self.local_set(L_ACC1);

                    if !dead_accl {
                        self.local_get(L_ACCL);
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.i32_const(1);
                        self.simd(0x8B); // shl 1
                        self.simd(0x8E); // i16x8.add
                        self.local_set(L_ACCL);
                    }
                }
            }
            4 => {
                // VMADL
                if accl_zero {
                    if !dead_accl || !dead_vd {
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(0xBE);
                        self.local_get(L_VS);
                        self.local_get(L_VT);
                        self.simd(0xBF);
                        self.i8x16_shuffle(SHUF_PACK_HI16);
                        self.local_set(L_ACCL);
                    }
                } else {
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0xBE);
                    self.local_get(L_VS);
                    self.local_get(L_VT);
                    self.simd(0xBF);
                    self.i8x16_shuffle(SHUF_PACK_HI16);
                    self.local_get(L_ACCL);
                    self.simd(0x8E);
                    self.local_tee(L_VM0);
                    self.local_get(L_ACCL);
                    self.simd(0x30); // c1
                    self.local_set(L_VS);
                    self.local_get(L_VM0);
                    self.local_set(L_ACCL);

                    self.local_get(L_ACC0);
                    self.local_get(L_VS);
                    self.simd(0xA7);
                    self.simd(0xB1);
                    self.local_set(L_ACC0);

                    self.local_get(L_ACC1);
                    self.local_get(L_VS);
                    self.simd(0xA8);
                    self.simd(0xB1);
                    self.local_set(L_ACC1);
                }
            }
            5 => {
                // VMADM: s signed * t unsigned
                if e >= 8 {
                    self.local_get(L_VT);
                    self.simd(0xA9); // extend_low_u (all 8 lanes identical!)
                    self.local_set(L_VT);
                    self.local_get(L_VS);
                    self.simd(0xA7);
                    self.local_get(L_VT);
                    self.simd(0xB5);
                    self.local_set(L_VP0);
                    self.local_get(L_VS);
                    self.simd(0xA8);
                    self.local_get(L_VT);
                    self.simd(0xB5);
                    self.local_set(L_VP1);
                } else {
                    self.local_get(L_VS);
                    self.simd(0xA7);
                    self.local_get(L_VT);
                    self.simd(0xA9);
                    self.simd(0xB5);
                    self.local_set(L_VP0);

                    self.local_get(L_VS);
                    self.simd(0xA8);
                    self.local_get(L_VT);
                    self.simd(0xAA);
                    self.simd(0xB5);
                    self.local_set(L_VP1);
                }

                if accl_zero {
                    if !dead_accl {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.local_set(L_ACCL);
                    }
                    self.local_get(L_ACC0);
                    self.local_get(L_VP0);
                    self.i32_const(16);
                    self.simd(0xAC);
                    self.simd(0xAE);
                    self.local_set(L_ACC0);

                    self.local_get(L_ACC1);
                    self.local_get(L_VP1);
                    self.i32_const(16);
                    self.simd(0xAC);
                    self.simd(0xAE);
                    self.local_set(L_ACC1);
                } else {
                    // Algebraic carry-free 48-bit VMADM:
                    // (vp + u32(accl)) is in [-0x7FFF_8000, +0x7FFF_8000] (never overflows i32),
                    // so (t >>s 16) == (vp >>s 16) + carry and pack_lo16(t0, t1) == new_accl.
                    self.local_get(L_VP0);
                    self.local_get(L_ACCL);
                    self.simd(0xA9); // i32x4.extend_low_i16x8_u
                    self.simd(0xAE); // i32x4.add -> t0
                    self.local_tee(L_VP0);
                    self.i32_const(16);
                    self.simd(0xAC); // i32x4.shr_s 16
                    self.local_get(L_ACC0);
                    self.simd(0xAE); // i32x4.add
                    self.local_set(L_ACC0);

                    self.local_get(L_VP1);
                    self.local_get(L_ACCL);
                    self.simd(0xAA); // i32x4.extend_high_i16x8_u
                    self.simd(0xAE); // i32x4.add -> t1
                    self.local_tee(L_VP1);
                    self.i32_const(16);
                    self.simd(0xAC); // i32x4.shr_s 16
                    self.local_get(L_ACC1);
                    self.simd(0xAE); // i32x4.add
                    self.local_set(L_ACC1);

                    if !dead_accl {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.local_set(L_ACCL);
                    }
                }
            }
            _ => {
                // 6 VMADN: s unsigned * t signed
                if e >= 8 {
                    self.local_get(L_VT);
                    self.simd(0xA7); // extend_low_s (all 8 lanes identical!)
                    self.local_set(L_VT);
                    self.local_get(L_VS);
                    self.simd(0xA9);
                    self.local_get(L_VT);
                    self.simd(0xB5);
                    self.local_set(L_VP0);
                    self.local_get(L_VS);
                    self.simd(0xAA);
                    self.local_get(L_VT);
                    self.simd(0xB5);
                    self.local_set(L_VP1);
                } else {
                    self.local_get(L_VS);
                    self.simd(0xA9);
                    self.local_get(L_VT);
                    self.simd(0xA7);
                    self.simd(0xB5);
                    self.local_set(L_VP0);

                    self.local_get(L_VS);
                    self.simd(0xAA);
                    self.local_get(L_VT);
                    self.simd(0xA8);
                    self.simd(0xB5);
                    self.local_set(L_VP1);
                }

                if accl_zero {
                    if !dead_accl || !dead_vd {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.local_set(L_ACCL);
                    }
                    self.local_get(L_ACC0);
                    self.local_get(L_VP0);
                    self.i32_const(16);
                    self.simd(0xAC);
                    self.simd(0xAE);
                    self.local_set(L_ACC0);

                    self.local_get(L_ACC1);
                    self.local_get(L_VP1);
                    self.i32_const(16);
                    self.simd(0xAC);
                    self.simd(0xAE);
                    self.local_set(L_ACC1);
                } else {
                    // Algebraic carry-free 48-bit VMADN (symmetric to VMADM).
                    self.local_get(L_VP0);
                    self.local_get(L_ACCL);
                    self.simd(0xA9); // i32x4.extend_low_i16x8_u
                    self.simd(0xAE); // i32x4.add -> t0
                    self.local_tee(L_VP0);
                    self.i32_const(16);
                    self.simd(0xAC); // i32x4.shr_s 16
                    self.local_get(L_ACC0);
                    self.simd(0xAE); // i32x4.add
                    self.local_set(L_ACC0);

                    self.local_get(L_VP1);
                    self.local_get(L_ACCL);
                    self.simd(0xAA); // i32x4.extend_high_i16x8_u
                    self.simd(0xAE); // i32x4.add -> t1
                    self.local_tee(L_VP1);
                    self.i32_const(16);
                    self.simd(0xAC); // i32x4.shr_s 16
                    self.local_get(L_ACC1);
                    self.simd(0xAE); // i32x4.add
                    self.local_set(L_ACC1);

                    if !dead_accl || !dead_vd {
                        self.local_get(L_VP0);
                        self.local_get(L_VP1);
                        self.i8x16_shuffle(SHUF_PACK_LO16);
                        self.local_set(L_ACCL);
                    }
                }
            }
        }

        // Write clamped result to vpr[vd] (skipped when vd is proven overwritten before any read)
        if dead_vd {
            self.vcache_invalidate(vd);
            return;
        }
        self.local_get(L_RSP);
        match funct & 7 {
            0 | 5 => {
                self.local_get(L_ACC0);
                self.local_get(L_ACC1);
                self.simd(0x85);
            }
            1 => {
                self.local_get(L_ACC0);
                self.local_get(L_ACC1);
                self.simd(0x86);
                self.local_tee(L_VM0);
                self.local_get(L_VM0);
                self.i32_const(15);
                self.simd(0x8C);
                self.simd(0x50);
            }
            _ => {
                // VMADL / VMADN clamp
                self.local_get(L_ACCL);
                // neg_ov = narrow_s(acc0 < -0x8000, acc1 < -0x8000)
                self.local_get(L_ACC0);
                self.i32x4_splat_const(-0x8000);
                self.simd(0x39); // i32x4.lt_s
                self.local_get(L_ACC1);
                self.i32x4_splat_const(-0x8000);
                self.simd(0x39);
                self.simd(0x85);
                self.simd(0x4F); // andnot(accl, neg_ov)
                // pos_ov = narrow_s(acc0 > 0x7FFF, acc1 > 0x7FFF)
                self.local_get(L_ACC0);
                self.i32x4_splat_const(0x7FFF);
                self.simd(0x3B); // i32x4.gt_s
                self.local_get(L_ACC1);
                self.i32x4_splat_const(0x7FFF);
                self.simd(0x3B);
                self.simd(0x85);
                self.simd(0x50); // or
            }
        }
        self.store_vpr_tos(vd);
    }
}

/// Tiny shared insertion sort for <= 32 register pinning candidates
/// (descending by score, ascending by reg index), avoiding `slice::sort_unstable_by` Wasm bloat.
fn sort_reg_cands(cands: &mut [(u16, u8, bool)]) {
    for i in 1..cands.len() {
        let key = cands[i];
        let mut j = i;
        while j > 0
            && (cands[j - 1].0 < key.0 || (cands[j - 1].0 == key.0 && cands[j - 1].1 > key.1))
        {
            cands[j] = cands[j - 1];
            j -= 1;
        }
        cands[j] = key;
    }
}

fn push_section(out: &mut Vec<u8>, id: u8, body: &[u8]) {
    out.push(id);
    let mut len = body.len() as u32;
    loop {
        let mut byte = (len & 0x7F) as u8;
        len >>= 7;
        if len != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if len == 0 {
            break;
        }
    }
    out.extend_from_slice(body);
}

fn build_blocks(cache: &ImemCache) -> Vec<Block> {
    let words = &cache.words;
    let safe = &cache.safe_steps;
    let lut = &*cache.jit_lut;
    let mut blocks: Vec<Block> = Vec::new();
    for start_pc in 0..1024 {
        let bid = lut[start_pc];
        if bid < 0 || (bid as usize) >= MAX_JIT_BLOCKS {
            continue;
        }
        debug_assert_eq!(bid as usize, blocks.len());
        let mut body = Vec::new();
        let mut cur = start_pc;
        let term = loop {
            let w = words[cur];
            if ImemCache::is_branch_or_jump(w) {
                let d = (cur + 1) & 1023;
                if safe[d] > 0 && !ImemCache::is_branch_or_jump(words[d]) {
                    break Term::Branch {
                        branch_pc: cur,
                        branch_word: w,
                        delay_word: words[d],
                    };
                }
                break Term::BranchUnsafeDelay {
                    branch_pc: cur,
                    branch_word: w,
                };
            }
            body.push(w);
            let next = (cur + 1) & 1023;
            if next == 0 || next >= cache.jit_end || lut[next] >= 0 || safe[next] == 0 || body.len() >= 32 {
                break Term::Fallthrough { next_pc: next };
            }
            cur = next;
        };
        blocks.push(Block {
            start_pc,
            body,
            term,
        });
    }
    blocks
}

fn gpr_rw(instr: u32) -> (u32, u32) {
    if instr == 0 {
        return (0, 0);
    }
    let op = instr >> 26;
    let rs = (instr >> 21) & 31;
    let rt = (instr >> 16) & 31;
    let rd = (instr >> 11) & 31;
    let (r, wr) = match op {
        0 => {
            let f = instr & 63;
            let r = if matches!(f, 0 | 2 | 3) {
                1u32 << rt
            } else {
                (1u32 << rs) | (1u32 << rt)
            };
            (r, 1u32 << rd)
        }
        8..=14 => (1u32 << rs, 1u32 << rt),
        15 => (0, 1u32 << rt),
        0x10 => {
            if rs == 0 {
                (0, 1u32 << rt)
            } else if rs == 4 {
                (1u32 << rt, 0)
            } else {
                (0, 0)
            }
        }
        0x12 if instr & (1 << 25) == 0 => {
            if rs == 0 || rs == 2 {
                (0, 1u32 << rt)
            } else if rs == 4 || rs == 6 {
                (1u32 << rt, 0)
            } else {
                (0, 0)
            }
        }
        0x20..=0x25 => (1u32 << rs, 1u32 << rt),
        0x28..=0x2B => ((1u32 << rs) | (1u32 << rt), 0),
        0x32 | 0x3A => (1u32 << rs, 0),
        _ => (0, 0),
    };
    (r & !1u32, wr & !1u32)
}

/// Forward dataflow state propagated across basic blocks inside `$mloop` and across inlined
/// leaf `JAL` calls. All fields are conservative lower bounds: `true` / `Some(b)` means proven
/// across every reaching path; `false` / `None` falls back to general runtime loads/checks.
#[derive(Clone, Copy, Default)]
struct FlowState {
    reached: bool,
    vco_zero: bool,
    vco_mem_zero: bool,
    vce_mem_zero: bool,
    accl_zero: bool,
    div_dp: Option<bool>,
}

impl FlowState {
    #[inline]
    fn cold() -> Self {
        Self {
            reached: true,
            vco_zero: false,
            vco_mem_zero: false,
            vce_mem_zero: false,
            accl_zero: false,
            div_dp: None,
        }
    }

    #[inline]
    fn merge(&mut self, other: FlowState) {
        if !other.reached {
            return;
        }
        if !self.reached {
            *self = other;
        } else {
            self.vco_zero &= other.vco_zero;
            self.vco_mem_zero &= other.vco_mem_zero;
            self.vce_mem_zero &= other.vce_mem_zero;
            self.accl_zero &= other.accl_zero;
            if self.div_dp != other.div_dp {
                self.div_dp = None;
            }
        }
    }
}

#[inline]
fn update_flags_word(instr: u32, vco_z: &mut bool, accl_z: &mut bool) {
    if (instr >> 26) == 0x12 {
        if instr & (1 << 25) != 0 {
            let f = instr & 63;
            match f {
                0x10 | 0x11 | 0x20..=0x24 | 0x26 | 0x27 => *vco_z = true,
                0x14 | 0x15 | 0x25 => *vco_z = false,
                0x00 | 0x01 | 0x04..=0x09 | 0x0C..=0x0F | 0x13 | 0x1D
                | 0x28..=0x2D | 0x30..=0x37 => {}
                _ => *vco_z = false,
            }
            match f {
                0x07 => *accl_z = true,
                0x2C => {
                    let vs = (instr >> 11) & 31;
                    let vt = (instr >> 16) & 31;
                    let e = (instr >> 21) & 15;
                    *accl_z = vs == vt && e == 0;
                }
                0x0F | 0x1D | 0x37 => {}
                _ => *accl_z = false,
            }
        } else if ((instr >> 21) & 31) == 6 {
            *vco_z = false;
        }
    }
}

#[inline]
fn is_known_gpr_op(instr: u32) -> bool {
    instr == 0
        || matches!(
            instr >> 26,
            0 | 8..=15 | 0x10 | 0x12 | 0x20..=0x25 | 0x28..=0x2B | 0x32 | 0x3A
        )
}

/// If `JAL target_pc; delay_word` invokes a single-block straight-line leaf subroutine
/// ending in `JR $ra` (`r31`) without modifying `$ra` in `delay_word` or `callee.body`,
/// return `Some(callee_blk_idx)`. Safe to inline directly at the `JAL` call site while
/// preserving exact `r31 = link`, exact budget checks, and exact `callee.delay_word`.
fn inline_leaf_callee(
    blocks: &[Block],
    lut: &[i16; 1024],
    cur_k: usize,
    branch_word: u32,
    delay_word: u32,
) -> Option<usize> {
    if (branch_word >> 26) != 3 {
        return None;
    }
    if !is_known_gpr_op(delay_word) || (gpr_rw(delay_word).1 & (1u32 << 31)) != 0 {
        return None;
    }
    let target_pc = (branch_word as usize) & 1023;
    let tb = lut[target_pc];
    if tb < 0 || (tb as usize) >= blocks.len() || (tb as usize) == cur_k {
        return None;
    }
    let callee = &blocks[tb as usize];
    let clen = callee.len();
    if clen == 0 || clen > 40 {
        return None;
    }
    match callee.term {
        Term::Branch { branch_word: cw, .. }
            if (cw >> 26) == 0 && (cw & 63) == 8 && ((cw >> 21) & 31) == 31 => {}
        _ => return None,
    }
    for &w in &callee.body {
        if !is_known_gpr_op(w) || (gpr_rw(w).1 & (1u32 << 31)) != 0 {
            return None;
        }
    }
    Some(tb as usize)
}

const MAX_MLOOP_BLOCKS: usize = 12;

/// Detect a contiguous single-header multi-block vector compute loop `k0..=k1`
/// (`2..=3` blocks: `<= 80` instrs & `>= 6` vec ops; `4..=5` blocks: `<= 128` instrs & `>= 20`
/// vec ops; `6..=12` blocks: `<= 128` instrs & `>= 18` vec ops or `<= 200` instrs & `>= 36`
/// vec ops, targeting heavy 3D lit vertex and audio compute loops extracted into dedicated
/// Wasm functions) with no internal back-edges to `k0+1..=k1`, no `JR`/`JALR`, and only
/// inlinable leaf `JAL` subroutines (e.g. Fast3D / F3DEX / F3DEX2 / Factor5 `mtx_mul`)
/// inside the loop body.
fn find_multi_loop_end(blocks: &[Block], lut: &[i16; 1024], k0: usize) -> Option<(usize, usize)> {
    let n = blocks.len();
    if blocks[k0].len() == 0 {
        return None;
    }
    let blk_of = |pc: usize| -> i32 {
        let b = lut[pc & 1023];
        if b >= 0 && (b as usize) < n {
            b as i32
        } else {
            -1
        }
    };
    let max_k1 = (k0 + MAX_MLOOP_BLOCKS - 1).min(n - 1);
    for k1 in (k0 + 1..=max_k1).rev() {
        let n_blks = k1 - k0 + 1;
        let max_len = if n_blks >= 6 {
            200
        } else if n_blks >= 4 {
            128
        } else {
            80
        };
        let mut total_len = 0usize;
        let mut vec_ops = 0usize;
        let mut k1_backs_to_k0 = false;
        let mut ok = true;
        for j in k0..=k1 {
            let blk = &blocks[j];
            let bl = blk.len();
            if bl == 0 {
                ok = false;
                break;
            }
            total_len += bl;
            if total_len > max_len {
                ok = false;
                break;
            }
            for &instr in &blk.body {
                let op = instr >> 26;
                if op == 0x12 || op == 0x32 || op == 0x3A {
                    vec_ops += 1;
                }
            }
            match blk.term {
                Term::Fallthrough { next_pc } => {
                    let nb = blk_of(next_pc);
                    if nb == k0 as i32 {
                        if j == k1 { k1_backs_to_k0 = true; }
                    } else if nb > k0 as i32 && nb <= j as i32 {
                        ok = false;
                        break;
                    }
                }
                Term::Branch {
                    branch_pc,
                    branch_word,
                    delay_word,
                } => {
                    let dop = delay_word >> 26;
                    if dop == 0x12 || dop == 0x32 || dop == 0x3A {
                        vec_ops += 1;
                    }
                    let bop = branch_word >> 26;
                    let d = (branch_pc + 1) & 1023;
                    let fall_pc = (branch_pc + 2) & 1023;
                    if bop == 0 {
                        // Allow clean `JR $ra` early-exit returns from extracted loops;
                        // reject indirect jump tables (`JR $rx`, `JALR`).
                        if (branch_word & 63) != 8 || ((branch_word >> 21) & 31) != 31 {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    if bop == 3 {
                        if let Some(cb) = inline_leaf_callee(blocks, lut, j, branch_word, delay_word)
                        {
                            let callee = &blocks[cb];
                            total_len += callee.len();
                            if total_len > max_len {
                                ok = false;
                                break;
                            }
                            for &cw in &callee.body {
                                let cop = cw >> 26;
                                if cop == 0x12 || cop == 0x32 || cop == 0x3A {
                                    vec_ops += 1;
                                }
                            }
                            if let Term::Branch { delay_word: cdw, .. } = callee.term {
                                let cdop = cdw >> 26;
                                if cdop == 0x12 || cdop == 0x32 || cdop == 0x3A {
                                    vec_ops += 1;
                                }
                            }
                            let fb = blk_of(fall_pc);
                            if fb == k0 as i32 {
                                if j == k1 { k1_backs_to_k0 = true; }
                            } else if fb > k0 as i32 && fb <= j as i32 {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    let target_pc = if bop == 2 {
                        (branch_word as usize) & 1023
                    } else {
                        ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023
                    };
                    let tb = blk_of(target_pc);
                    if tb == k0 as i32 {
                        if j == k1 { k1_backs_to_k0 = true; }
                    } else if tb > k0 as i32 && tb <= j as i32 {
                        ok = false;
                        break;
                    }
                    if bop != 2
                        && !(bop == 4 && ((branch_word >> 21) & 31) == ((branch_word >> 16) & 31))
                    {
                        let fb = blk_of(fall_pc);
                        if fb == k0 as i32 {
                            if j == k1 { k1_backs_to_k0 = true; }
                        } else if fb > k0 as i32 && fb <= j as i32 {
                            ok = false;
                            break;
                        }
                    }
                }
                Term::BranchUnsafeDelay { .. } => {}
            }
        }
        let min_vec_ops = if n_blks >= 6 {
            if total_len <= 128 { 18 } else { 36 }
        } else if n_blks >= 4 {
            20
        } else {
            6
        };
        if ok && k1_backs_to_k0 && vec_ops >= min_vec_ops {
            return Some((k1, vec_ops));
        }
    }
    None
}

/// Pass-2 detector for dense non-loop straight-line / forward-DAG vector pipelines
/// (e.g. unrolled 24-instr-split triangle setup chains). Runs strictly outside all
/// detected natural loops (`!in_any_loop[j]`) and always uses `direct_mid_entry = true`
/// so `run()` shrinks with zero code duplication while the pipeline runs with pinned VPRs/GPRs.
fn find_dense_vec_pipeline(
    blocks: &[Block],
    lut: &[i16; 1024],
    in_any_loop: &[bool],
    k0: usize,
) -> Option<usize> {
    let n = blocks.len();
    if in_any_loop[k0] || blocks[k0].len() == 0 {
        return None;
    }
    let blk_of = |pc: usize| -> i32 {
        let b = lut[pc & 1023];
        if b >= 0 && (b as usize) < n {
            b as i32
        } else {
            -1
        }
    };
    let max_k1 = (k0 + MAX_MLOOP_BLOCKS - 1).min(n - 1);
    if max_k1 < k0 + 5 {
        return None;
    }
    for k1 in (k0 + 5..=max_k1).rev() {
        let mut total_len = 0usize;
        let mut vec_ops = 0usize;
        let mut ok = true;
        for j in k0..=k1 {
            if in_any_loop[j] {
                ok = false;
                break;
            }
            let blk = &blocks[j];
            let bl = blk.len();
            if bl == 0 {
                ok = false;
                break;
            }
            total_len += bl;
            if total_len > 280 {
                ok = false;
                break;
            }
            vec_ops += blk_vec_ops(blk);
            let mut has_fwd_in = false;
            let mut check_edge = |dst: i32| -> bool {
                if dst >= k0 as i32 && dst <= j as i32 {
                    return false;
                }
                if dst > j as i32 && dst <= k1 as i32 {
                    has_fwd_in = true;
                }
                true
            };
            match blk.term {
                Term::Fallthrough { next_pc } => {
                    if !check_edge(blk_of(next_pc)) {
                        ok = false;
                        break;
                    }
                }
                Term::Branch {
                    branch_pc,
                    branch_word,
                    delay_word,
                } => {
                    let bop = branch_word >> 26;
                    let d = (branch_pc + 1) & 1023;
                    let fall_pc = (branch_pc + 2) & 1023;
                    if bop == 0 {
                        if (branch_word & 63) != 8 || ((branch_word >> 21) & 31) != 31 {
                            ok = false;
                            break;
                        }
                    } else if bop == 3 {
                        if let Some(cb) = inline_leaf_callee(blocks, lut, j, branch_word, delay_word) {
                            let callee = &blocks[cb];
                            total_len += callee.len();
                            if total_len > 280 {
                                ok = false;
                                break;
                            }
                            vec_ops += blk_vec_ops(callee);
                            if !check_edge(blk_of(fall_pc)) {
                                ok = false;
                                break;
                            }
                        } else if j == k1 {
                            let tb = blk_of((branch_word as usize) & 1023);
                            if tb >= k0 as i32 && tb <= k1 as i32 {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    } else {
                        let target_pc = if bop == 2 {
                            (branch_word as usize) & 1023
                        } else {
                            ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023
                        };
                        if !check_edge(blk_of(target_pc)) {
                            ok = false;
                            break;
                        }
                        if bop != 2
                            && !(bop == 4 && ((branch_word >> 21) & 31) == ((branch_word >> 16) & 31))
                        {
                            if !check_edge(blk_of(fall_pc)) {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                Term::BranchUnsafeDelay { .. } => {}
            }
            if j < k1 && !has_fwd_in {
                ok = false;
                break;
            }
        }
        if ok && total_len >= 120 && vec_ops >= 70 {
            return Some(k1);
        }
    }
    None
}

/// Static analysis for `JR $ra` direct-target forward fast paths.
/// Returns `jr_targets[k]` holding up to 2 candidate `(target_word_pc, target_blk)` pairs
/// (`-1` = empty) for `blocks[k]` when it ends in `JR $ra`.
#[inline(never)]
fn analyze_cfg_jr(blocks: &[Block], lut: &[i16; 1024]) -> Vec<[(i32, i32); 2]> {
    let n = blocks.len();
    let blk_of = |pc: usize| -> i32 {
        let b = lut[pc & 1023];
        if b >= 0 && (b as usize) < n {
            b as i32
        } else {
            -1
        }
    };
    // Flat outgoing edge lists (at most 2 intra-proc successors per block) + call sites
    let mut succ = vec![[-1i16; 2]; n];
    let mut calls: Vec<(u16, u16, i16)> = Vec::new();
    let mut blk_writes_ra = vec![false; n];

    for (k, blk) in blocks.iter().enumerate() {
        let mut w_ra = false;
        for &w in &blk.body {
            if !is_known_gpr_op(w) || (gpr_rw(w).1 & (1u32 << 31)) != 0 {
                w_ra = true;
            }
        }
        match blk.term {
            Term::Fallthrough { next_pc } => {
                succ[k][0] = blk_of(next_pc) as i16;
            }
            Term::Branch {
                branch_pc,
                branch_word,
                delay_word,
            } => {
                if !is_known_gpr_op(delay_word) || (gpr_rw(delay_word).1 & (1u32 << 31)) != 0 {
                    w_ra = true;
                }
                let bop = branch_word >> 26;
                let rt = (branch_word >> 16) & 31;
                let d = (branch_pc + 1) & 1023;
                let fall_pc = (branch_pc + 2) & 1023;
                if bop == 3 {
                    let tb = blk_of((branch_word as usize) & 1023);
                    let fb = blk_of(fall_pc);
                    if tb >= 0 && fb >= 0 {
                        calls.push((tb as u16, fall_pc as u16, fb as i16));
                    }
                    w_ra = true;
                } else if bop == 1 && (rt & 0x10) != 0 {
                    let target_pc =
                        ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023;
                    let tb = blk_of(target_pc);
                    let fb = blk_of(fall_pc);
                    if tb >= 0 && fb >= 0 {
                        calls.push((tb as u16, fall_pc as u16, fb as i16));
                    }
                    succ[k][0] = fb as i16;
                    w_ra = true;
                } else if bop != 0 {
                    let target_pc = if bop == 2 {
                        (branch_word as usize) & 1023
                    } else {
                        ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023
                    };
                    succ[k][0] = blk_of(target_pc) as i16;
                    if bop != 2
                        && !(bop == 4 && ((branch_word >> 21) & 31) == rt)
                    {
                        succ[k][1] = blk_of(fall_pc) as i16;
                    }
                }
            }
            Term::BranchUnsafeDelay { .. } => {
                w_ra = true;
            }
        }
        blk_writes_ra[k] = w_ra;
    }

    let mut jr_targets = vec![[(-1i32, -1i32); 2]; n];
    if calls.is_empty() {
        return jr_targets;
    }
    let mut visited = vec![false; n];
    for (k, blk) in blocks.iter().enumerate() {
        let Term::Branch { branch_word, .. } = blk.term else {
            continue;
        };
        if (branch_word >> 26) != 0 || (branch_word & 63) != 8 || ((branch_word >> 21) & 31) != 31 {
            continue;
        }
        // Reverse fixed-point reachability over blocks that don't clobber `$ra`
        visited.fill(false);
        visited[k] = true;
        loop {
            let mut changed = false;
            for p in 0..n {
                if !visited[p] && !blk_writes_ra[p] {
                    let s0 = succ[p][0];
                    let s1 = succ[p][1];
                    if (s0 >= 0 && visited[s0 as usize]) || (s1 >= 0 && visited[s1 as usize]) {
                        visited[p] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut cands = [(-1i32, -1i32); 2];
        let mut cnt = 0usize;
        let mut too_many = false;
        for &(callee_blk, ret_pc, ret_blk) in &calls {
            if visited[callee_blk as usize] {
                let pair = (i32::from(ret_pc), i32::from(ret_blk));
                if cands[..cnt].contains(&pair) {
                    continue;
                }
                if cnt < 2 {
                    cands[cnt] = pair;
                    cnt += 1;
                } else {
                    too_many = true;
                    break;
                }
            }
        }
        if !too_many && cnt > 0 {
            jr_targets[k] = cands;
        }
    }
    jr_targets
}

/// Analyze VPR & GPR accesses across all blocks of a 1-to-12 block natural loop (plus any
/// inlined leaf `JAL` callees) and hoist the hottest read-only and mutable registers into
/// pinned Wasm locals before `loop`.
#[inline(never)]
fn pin_loop_regs(
    w: &mut WasmBuf,
    all_blocks: &[Block],
    lut: &[i16; 1024],
    k0: usize,
    k1: usize,
    is_pipe: bool,
) {
    let mut vpr_reads = [0u16; 32];
    let mut vpr_writes = [0u16; 32];
    let mut gpr_reads = [0u16; 32];
    let mut gpr_writes = [0u16; 32];
    let mut vpr_written = 0u32;
    let mut vpr_mut_blocked = 0u32;
    let mut gpr_written = 0u32;

    // Collect loop blocks + any inlined leaf callees into a flat stack list so the scan body
    // compiles once (no closure duplication in Wasm).
    let mut to_scan = [(0usize, false); MAX_MLOOP_BLOCKS * 2];
    let mut n_scan = 0usize;
    for j in k0..=k1 {
        to_scan[n_scan] = (j, true);
        n_scan += 1;
        if let Term::Branch { branch_word, delay_word, .. } = all_blocks[j].term {
            if let Some(cb) = inline_leaf_callee(all_blocks, lut, j, branch_word, delay_word) {
                if n_scan < to_scan.len() {
                    to_scan[n_scan] = (cb, false);
                    n_scan += 1;
                }
            }
        }
    }

    for &(bi, scan_term_branch) in &to_scan[..n_scan] {
        let blk = &all_blocks[bi];
        let delay_word_opt = match blk.term {
            Term::Branch { branch_word, delay_word, .. } => {
                if scan_term_branch {
                    let bop = branch_word >> 26;
                    let rs = ((branch_word >> 21) & 31) as usize;
                    let rt = ((branch_word >> 16) & 31) as usize;
                    let rd = ((branch_word >> 11) & 31) as usize;
                    match bop {
                        0 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if (branch_word & 63) == 9 && rd != 0 {
                                gpr_written |= 1u32 << rd;
                                gpr_writes[rd] += 1;
                            }
                        }
                        1 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if (rt & 0x10) != 0 {
                                gpr_written |= 1u32 << 31;
                                gpr_writes[31] += 1;
                            }
                        }
                        3 => {
                            gpr_written |= 1u32 << 31;
                            gpr_writes[31] += 1;
                        }
                        4 if rs != rt => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if rt != 0 { gpr_reads[rt] += 1; }
                        }
                        5 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if rt != 0 { gpr_reads[rt] += 1; }
                        }
                        6 | 7 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                        }
                        _ => {}
                    }
                }
                Some(delay_word)
            }
            Term::BranchUnsafeDelay { branch_word, .. } => {
                if scan_term_branch {
                    let bop = branch_word >> 26;
                    let rs = ((branch_word >> 21) & 31) as usize;
                    let rt = ((branch_word >> 16) & 31) as usize;
                    let rd = ((branch_word >> 11) & 31) as usize;
                    match bop {
                        0 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if (branch_word & 63) == 9 && rd != 0 {
                                gpr_written |= 1u32 << rd;
                                gpr_writes[rd] += 1;
                            }
                        }
                        1 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if (rt & 0x10) != 0 {
                                gpr_written |= 1u32 << 31;
                                gpr_writes[31] += 1;
                            }
                        }
                        3 => {
                            gpr_written |= 1u32 << 31;
                            gpr_writes[31] += 1;
                        }
                        4 if rs != rt => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if rt != 0 { gpr_reads[rt] += 1; }
                        }
                        5 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                            if rt != 0 { gpr_reads[rt] += 1; }
                        }
                        6 | 7 => {
                            if rs != 0 { gpr_reads[rs] += 1; }
                        }
                        _ => {}
                    }
                }
                None
            }
            Term::Fallthrough { .. } => None,
        };
        for &instr in blk.body.iter().chain(delay_word_opt.iter()) {
            if instr == 0 {
                continue;
            }
            let op = instr >> 26;
            let (gr, gw) = gpr_rw(instr);
            gpr_written |= gw;
            let mut wm = gw;
            while wm != 0 {
                let r = wm.trailing_zeros() as usize;
                gpr_writes[r] += 1;
                wm &= wm - 1;
            }
            if !matches!(op, 0 | 8..=15 | 0x10 | 0x12 | 0x20..=0x25 | 0x28..=0x2B | 0x32 | 0x3A) {
                gpr_written = u32::MAX;
                vpr_written = u32::MAX;
                vpr_mut_blocked = u32::MAX;
            }
            let mut m = gr;
            while m != 0 {
                let r = m.trailing_zeros() as usize;
                gpr_reads[r] += 1;
                m &= m - 1;
            }
            match op {
                0x12 => {
                    if instr & (1 << 25) != 0 {
                        let funct = instr & 63;
                        let vd = ((instr >> 6) & 31) as usize;
                        let vs = ((instr >> 11) & 31) as usize;
                        let vt = ((instr >> 16) & 31) as usize;
                        match funct {
                            0x00 | 0x01 | 0x04..=0x09 | 0x0C..=0x11 | 0x13..=0x15
                            | 0x20..=0x2D => {
                                vpr_written |= 1u32 << vd;
                                vpr_writes[vd] += 1;
                                vpr_reads[vs] += 1;
                                vpr_reads[vt] += 1;
                            }
                            0x1D => {
                                vpr_written |= 1u32 << vd;
                                vpr_writes[vd] += 1;
                            }
                            0x30..=0x36 => {
                                vpr_written |= 1u32 << vd;
                                vpr_writes[vd] += 1;
                                vpr_reads[vt] += 1;
                            }
                            0x37 | 0x3F => {}
                            _ => {
                                vpr_written = u32::MAX;
                                vpr_mut_blocked = u32::MAX;
                            }
                        }
                    } else {
                        let mv = (instr >> 21) & 31;
                        let rd = ((instr >> 11) & 31) as usize;
                        let e = (instr >> 7) & 15;
                        match mv {
                            0 => {
                                vpr_reads[rd] += 1;
                                if (e & 1) != 0 {
                                    vpr_mut_blocked |= 1u32 << rd;
                                }
                            }
                            4 => {
                                vpr_written |= 1u32 << rd;
                                vpr_writes[rd] += 1;
                                if (e & 1) != 0 {
                                    vpr_mut_blocked |= 1u32 << rd;
                                }
                            }
                            2 | 6 => {}
                            _ => {
                                vpr_written = u32::MAX;
                                vpr_mut_blocked = u32::MAX;
                                gpr_written = u32::MAX;
                            }
                        }
                    }
                }
                0x32 => {
                    let rd = (instr >> 11) & 31;
                    let vt = ((instr >> 16) & 31) as usize;
                    let e = (instr >> 7) & 15;
                    if rd == 11 {
                        vpr_written = u32::MAX;
                        vpr_mut_blocked = u32::MAX;
                    } else {
                        vpr_written |= 1u32 << vt;
                        vpr_writes[vt] += 1;
                        let mut_ok = ((rd == 4 || rd == 6 || rd == 7) && e == 0)
                            || (rd == 3 && (e == 0 || e == 8))
                            || (rd == 2 && (e & 1) == 0 && e <= 12)
                            || (rd == 1 && (e & 1) == 0 && e <= 14)
                            || rd == 5
                            || rd == 9;
                        if !mut_ok {
                            vpr_mut_blocked |= 1u32 << vt;
                        }
                    }
                }
                0x3A => {
                    let rd = (instr >> 11) & 31;
                    let vt = ((instr >> 16) & 31) as usize;
                    let e = (instr >> 7) & 15;
                    if rd == 11 {
                        vpr_mut_blocked = u32::MAX;
                    } else {
                        vpr_reads[vt] += 1;
                        let mut_ok = matches!(rd, 4..=10)
                            || (rd == 3 && e <= 8)
                            || (rd == 2 && e <= 12 && ((e & 1) == 1 || (e & 3) == 0))
                            || (rd == 1 && (e & 1) == 0 && e <= 14);
                        if !mut_ok {
                            vpr_mut_blocked |= 1u32 << vt;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let min_ro: u16 = if is_pipe { 3 } else { 1 };
    let mut v_cands: [(u16, u8, bool); 32] = [(0, 0, false); 32];
    let mut nv = 0usize;
    for v in 0..32 {
        let is_mut = (vpr_written & (1u32 << v)) != 0;
        if !is_mut && vpr_reads[v] >= min_ro {
            v_cands[nv] = (vpr_reads[v], v as u8, false);
            nv += 1;
        } else if is_mut
            && (vpr_mut_blocked & (1u32 << v)) == 0
            && if is_pipe {
                vpr_reads[v].saturating_add(vpr_writes[v]) >= 4
            } else {
                vpr_reads[v] > 0 || vpr_writes[v] >= 2
            }
        {
            let score = vpr_reads[v].saturating_add(vpr_writes[v].saturating_mul(2));
            v_cands[nv] = (score, v as u8, true);
            nv += 1;
        }
    }
    sort_reg_cands(&mut v_cands[..nv]);
    let has_unpinned_hot_vpr = (0..32).any(|v| {
        (vpr_reads[v] > 0)
            && !v_cands[..nv.min(VC_SLOTS)].iter().any(|&(_, rv, _)| rv as usize == v)
    });
    let max_vpin = if has_unpinned_hot_vpr { VC_SLOTS - 1 } else { VC_SLOTS };
    let n_vpin = nv.min(max_vpin);
    for i in 0..n_vpin {
        let (_, v_u8, is_mut) = v_cands[i];
        let v = v_u8 as usize;
        w.local_get(L_RSP);
        w.v128_load(2, Rsp::OFF_VPR + (v as u32) * 16);
        w.local_set(L_VC_BASE + i as u32);
        w.vcache[i] = v_u8;
        w.vcache_mut[i] = is_mut;
    }
    w.vcache_pin = n_vpin;

    let allow_mut_gpr = gpr_written != u32::MAX;
    let mut g_cands: [(u16, u8, bool); 32] = [(0, 0, false); 32];
    let mut ng = 0usize;
    for r in 1..32 {
        let is_mut = (gpr_written & (1u32 << r)) != 0;
        if !is_mut && gpr_reads[r] >= min_ro {
            g_cands[ng] = (gpr_reads[r], r as u8, false);
            ng += 1;
        } else if allow_mut_gpr
            && is_mut
            && if is_pipe {
                gpr_reads[r].saturating_add(gpr_writes[r]) >= 4
            } else {
                gpr_reads[r] > 0 || gpr_writes[r] >= 2
            }
        {
            let score = gpr_reads[r].saturating_add(gpr_writes[r].saturating_mul(2));
            g_cands[ng] = (score, r as u8, true);
            ng += 1;
        }
    }
    sort_reg_cands(&mut g_cands[..ng]);
    let n_gpin = ng.min(GC_SLOTS);
    for i in 0..n_gpin {
        let (_, r_u8, is_mut) = g_cands[i];
        let r = r_u8 as usize;
        w.local_get(L_RSP);
        w.i32_load(2, Rsp::OFF_GPR + (r as u32) * 4);
        w.local_set(L_GC_BASE + i as u32);
        w.gcache[i] = r_u8;
        w.gcache_mut[i] = is_mut;
    }
    w.gcache_pin = n_gpin;
}

struct BlockLiveness {
    dead_vd: [bool; 36],
    dead_accl: [bool; 36],
    dead_acchm: [bool; 36],
    dead_vco_vce: [bool; 36],
    dead_vcc: [bool; 36],
    read_later: [u32; 36],
    gpr_read_later: [u32; 36],
    gpr_overwritten_later: [u32; 36],
    vpr_overwritten_later: [u32; 36],
}

/// Backward intra-block liveness pass shared by `emit_block_body` and `emit_inlined_leaf_callee`.
#[inline(never)]
fn analyze_block_liveness(
    body: &[u32],
    delay_opt: Option<u32>,
    term_branch_word: Option<u32>,
    init_live_gpr: u32,
) -> BlockLiveness {
    let n_inst = body.len() + usize::from(delay_opt.is_some());
    let mut lv = BlockLiveness {
        dead_vd: [false; 36],
        dead_accl: [false; 36],
        dead_acchm: [false; 36],
        dead_vco_vce: [false; 36],
        dead_vcc: [false; 36],
        read_later: [0u32; 36],
        gpr_read_later: [0u32; 36],
        gpr_overwritten_later: [0u32; 36],
        vpr_overwritten_later: [0u32; 36],
    };
    let mut dead_vpr = 0u32;
    let mut live_read_vpr = 0u32;
    let mut live_read_gpr = init_live_gpr;
    let mut overwritten_gpr = 0u32;
    let mut overwritten_vpr = 0u32;
    let mut dead_accl = false;
    let mut dead_acchm = false;
    let mut dead_vcc_mem = false;
    let mut next_is_vcl_consuming_vch = false;
    let mut next_consumes_vco_lo_only = false;

    for i in (0..n_inst).rev() {
        lv.read_later[i] = live_read_vpr;
        let instr = if i < body.len() {
            body[i]
        } else {
            delay_opt.unwrap()
        };
        if i == body.len() && term_branch_word.is_some() {
            lv.gpr_read_later[i] = 0;
            lv.gpr_overwritten_later[i] = 0;
            lv.vpr_overwritten_later[i] = 0;
            let (gr, gw) = gpr_rw(instr);
            let iop = instr >> 26;
            let may_call_helper = !is_known_gpr_op(instr)
                || iop == 0x10
                || iop == 0x32
                || iop == 0x3A
                || (iop == 0x12
                    && (instr & (1 << 25)) == 0
                    && !matches!((instr >> 21) & 31, 0 | 2 | 4 | 6));
            overwritten_gpr = if may_call_helper { 0 } else { gw };
            live_read_gpr = gr;
            let branch_word = term_branch_word.unwrap();
            let bop = branch_word >> 26;
            let rs = (branch_word >> 21) & 31;
            let rt = (branch_word >> 16) & 31;
            let rd = (branch_word >> 11) & 31;
            match bop {
                0 => {
                    if (branch_word & 63) == 9 && rd != 0 {
                        live_read_gpr &= !(1u32 << rd);
                        overwritten_gpr |= 1u32 << rd;
                    }
                    live_read_gpr |= 1u32 << rs;
                }
                1 => {
                    if (rt & 0x10) != 0 {
                        live_read_gpr &= !(1u32 << 31);
                        overwritten_gpr |= 1u32 << 31;
                    }
                    live_read_gpr |= 1u32 << rs;
                }
                3 => {
                    live_read_gpr &= !(1u32 << 31);
                    overwritten_gpr |= 1u32 << 31;
                }
                4 if rs != rt => live_read_gpr |= (1u32 << rs) | (1u32 << rt),
                5 => live_read_gpr |= (1u32 << rs) | (1u32 << rt),
                6 | 7 => live_read_gpr |= 1u32 << rs,
                _ => {}
            }
            live_read_gpr &= !1u32;
            overwritten_gpr &= !1u32;
        } else {
            lv.gpr_read_later[i] = live_read_gpr;
            lv.gpr_overwritten_later[i] = overwritten_gpr;
            lv.vpr_overwritten_later[i] = overwritten_vpr;
            let (gr, gw) = gpr_rw(instr);
            live_read_gpr = (live_read_gpr & !gw) | gr;
            let iop = instr >> 26;
            let may_call_helper = !is_known_gpr_op(instr)
                || iop == 0x10
                || iop == 0x32
                || iop == 0x3A
                || (iop == 0x12 && (instr & (1 << 25)) == 0 && !matches!((instr >> 21) & 31, 0 | 2 | 4 | 6));
            if may_call_helper {
                overwritten_gpr = 0;
            } else {
                overwritten_gpr |= gw;
            }
        }
        if instr == 0 {
            continue;
        }
        match instr >> 26 {
            0x12 => {
                if instr & (1 << 25) != 0 {
                    let funct = instr & 63;
                    let vd = ((instr >> 6) & 31) as usize;
                    let vs = ((instr >> 11) & 31) as usize;
                    let vt = ((instr >> 16) & 31) as usize;
                    match funct {
                        0x00 | 0x01 | 0x04..=0x07 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            lv.dead_acchm[i] = dead_acchm;
                            dead_accl = true;
                            dead_acchm = true;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x10 | 0x11 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            dead_accl = true;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = true;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x20..=0x23 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            lv.dead_vcc[i] = dead_vcc_mem;
                            dead_accl = true;
                            dead_vcc_mem = true;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x27 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            dead_accl = true;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x13 | 0x28..=0x2D => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            dead_accl = true;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x0F => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            dead_acchm = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x08 | 0x09 | 0x0C..=0x0E => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            dead_accl = false;
                            dead_acchm = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x14 | 0x15 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            lv.dead_vco_vce[i] = next_consumes_vco_lo_only;
                            dead_accl = true;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x24 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            lv.dead_vcc[i] = dead_vcc_mem;
                            dead_accl = true;
                            dead_vcc_mem = false;
                            next_is_vcl_consuming_vch = true;
                            next_consumes_vco_lo_only = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x25 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            lv.dead_vco_vce[i] = next_is_vcl_consuming_vch;
                            lv.dead_vcc[i] = dead_vcc_mem || next_is_vcl_consuming_vch;
                            dead_accl = true;
                            dead_vcc_mem = true;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x26 => {
                            lv.dead_vd[i] = (dead_vpr & (1u32 << vd)) != 0;
                            lv.dead_accl[i] = dead_accl;
                            lv.dead_vcc[i] = dead_vcc_mem;
                            dead_accl = true;
                            dead_vcc_mem = true;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = false;
                            dead_vpr |= 1u32 << vd;
                            dead_vpr &= !((1u32 << vs) | (1u32 << vt));
                            live_read_vpr &= !(1u32 << vd);
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x1D => {
                            dead_accl = false;
                            dead_acchm = false;
                            dead_vpr |= 1u32 << vd;
                            live_read_vpr &= !(1u32 << vd);
                            overwritten_vpr |= 1u32 << vd;
                        }
                        0x30..=0x36 => {
                            lv.dead_accl[i] = dead_accl;
                            dead_accl = true;
                            dead_vpr &= !((1u32 << vd) | (1u32 << vs) | (1u32 << vt));
                            live_read_vpr |= 1u32 << vt;
                        }
                        0x37 | 0x3F => {}
                        _ => {
                            dead_accl = false;
                            dead_acchm = false;
                            dead_vcc_mem = false;
                            next_is_vcl_consuming_vch = false;
                            next_consumes_vco_lo_only = false;
                            dead_vpr &= !((1u32 << vd) | (1u32 << vs) | (1u32 << vt));
                            live_read_vpr |= (1u32 << vs) | (1u32 << vt);
                            overwritten_vpr = 0;
                        }
                    }
                } else {
                    let mv = (instr >> 21) & 31;
                    let rd = ((instr >> 11) & 31) as usize;
                    if mv == 0 || mv == 4 {
                        dead_vpr &= !(1u32 << rd);
                        if mv == 0 {
                            live_read_vpr |= 1u32 << rd;
                        }
                    } else {
                        dead_vcc_mem = false;
                        next_is_vcl_consuming_vch = false;
                        next_consumes_vco_lo_only = false;
                    }
                }
            }
            0x10 => {
                dead_vcc_mem = false;
                next_is_vcl_consuming_vch = false;
                next_consumes_vco_lo_only = false;
            }
            0x32 => {
                let rd = (instr >> 11) & 31;
                let vt = ((instr >> 16) & 31) as usize;
                let e = (instr >> 7) & 15;
                if rd == 11 {
                    dead_vpr = 0;
                    live_read_vpr = 0;
                    overwritten_vpr = 0;
                } else {
                    dead_vpr &= !(1u32 << vt);
                    if (rd == 4 || rd == 6 || rd == 7) && e == 0 {
                        live_read_vpr &= !(1u32 << vt);
                        if rd == 6 || rd == 7 {
                            overwritten_vpr |= 1u32 << vt;
                        }
                    }
                }
            }
            0x3A => {
                let rd = (instr >> 11) & 31;
                let vt = ((instr >> 16) & 31) as usize;
                if rd == 11 {
                    dead_vpr = 0;
                    live_read_vpr = u32::MAX;
                    overwritten_vpr = 0;
                } else {
                    dead_vpr &= !(1u32 << vt);
                    live_read_vpr |= 1u32 << vt;
                }
            }
            _ => {}
        }
    }
    lv
}

/// Emit an inlined straight-line leaf subroutine (`callee.body` + `callee.delay_word`)
/// after its caller's `JAL` + delay slot inside `$mloop`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_inlined_leaf_callee(
    w: &mut WasmBuf,
    callee: &Block,
    target_pc: usize,
    in_loop: bool,
    exit_d: u32,
    vco_zero: &mut bool,
    accl_zero: &mut bool,
) {
    let clen = callee.len() as i32;
    let callee_delay = match callee.term {
        Term::Branch { delay_word, .. } => delay_word,
        _ => unreachable!(),
    };
    w.local_get(L_REM);
    w.i32_const(clen);
    w.op(0x49); // lt_u
    w.op(0x04); // if
    w.op(0x40);
    if in_loop {
        w.vcache_flush_mut();
        w.gcache_flush_mut();
    }
    w.i32_const(target_pc as i32);
    w.local_set(L_PC);
    w.br(exit_d + 1);
    w.op(0x0B); // end if

    w.local_get(L_REM);
    w.i32_const(clen);
    w.op(0x6B); // sub
    w.local_set(L_REM);

    let lv = analyze_block_liveness(&callee.body, Some(callee_delay), None, 0);
    let n_inst = callee.body.len() + 1;
    for i in 0..n_inst {
        let instr = if i < callee.body.len() {
            callee.body[i]
        } else {
            callee_delay
        };
        w.read_later = lv.read_later[i];
        w.gpr_read_later = lv.gpr_read_later[i];
        w.gpr_overwritten_later = lv.gpr_overwritten_later[i];
        w.vpr_overwritten_later = lv.vpr_overwritten_later[i];
        w.emit_instr(
            instr,
            lv.dead_vd[i],
            lv.dead_accl[i],
            lv.dead_acchm[i],
            *vco_zero,
            *accl_zero,
            lv.dead_vco_vce[i],
            lv.dead_vcc[i],
        );
        update_flags_word(instr, vco_zero, accl_zero);
    }
    w.read_later = 0;
    w.vpr_overwritten_later = 0;
    w.gpr_read_later = 0;
    w.gpr_overwritten_later = 0;
    w.gcache_flush_all();
    w.vcache_flush_all();
}

/// Count vector / COP2 / LWC2 / SWC2 instructions inside one block (body + delay slot).
fn blk_vec_ops(blk: &Block) -> usize {
    let mut v = 0usize;
    for &w in &blk.body {
        if matches!(w >> 26, 0x12 | 0x32 | 0x3A) {
            v += 1;
        }
    }
    if let Term::Branch { delay_word, .. } = blk.term {
        if matches!(delay_word >> 26, 0x12 | 0x32 | 0x3A) {
            v += 1;
        }
    }
    v
}

/// Emit one basic block `blk` (index `cur_k`) inside outer `case_{outer_k}` (or inside an
/// extracted loop function when `extracted == true`) and optional natural loop
/// `loop_range = Some((k0, k1))`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_block_body(
    w: &mut WasmBuf,
    all_blocks: &[Block],
    cur_k: usize,
    outer_k: usize,
    lut: &[i16; 1024],
    loop_range: Option<(usize, usize)>,
    extracted: bool,
    in_flow: FlowState,
    mloop_flows: Option<&mut [FlowState; MAX_MLOOP_BLOCKS]>,
    jr_targets: &[[(i32, i32); 2]],
    spin_desc: u32,
) {
    let blk = &all_blocks[cur_k];
    let n = all_blocks.len();
    let blk_of = |pc: usize| -> i32 {
        let b = lut[pc & 1023];
        if b >= 0 && (b as usize) < n {
            b as i32
        } else {
            -1
        }
    };
    let in_loop = loop_range.is_some();
    let rem_inner = loop_range.map_or(0u32, |(_, k1)| (k1 - cur_k) as u32);
    let outer_extra = if in_loop { rem_inner + 1 } else { 0 };
    let (dispatch_d, exit_d) = if extracted {
        (rem_inner + 1, rem_inner + 2)
    } else {
        let base_dispatch = (n - 1 - outer_k) as u32;
        let base_exit = (n - outer_k) as u32;
        (base_dispatch + outer_extra, base_exit + outer_extra)
    };
    let fwd_slot_dist = |target_blk: i32| -> Option<u32> {
        if !extracted && target_blk > outer_k as i32 {
            Some((target_blk as usize - outer_k - 1) as u32)
        } else {
            None
        }
    };
    let blen = blk.len() as i32;

    if in_loop {
        w.vcache_invalidate_nonpinned();
        w.gcache_invalidate_nonpinned();
        w.flags_clear();
        w.read_later = 0;
        w.vpr_overwritten_later = 0;
        w.gpr_read_later = 0;
        w.gpr_overwritten_later = 0;
    }
    let eff_flow = if in_flow.reached {
        in_flow
    } else {
        FlowState::cold()
    };
    w.vco_mem_zero = eff_flow.vco_mem_zero;
    w.vce_mem_zero = eff_flow.vce_mem_zero;
    w.div_dp_state = eff_flow.div_dp;

    if blen == 0 {
        if in_loop {
            w.vcache_flush_mut();
            w.gcache_flush_mut();
        }
        w.i32_const(blk.start_pc as i32);
        w.local_set(L_PC);
        w.br(exit_d);
        return;
    }

    // Budget check: if rem < blen { flush mutables; pc = start_pc; br $exit }
    w.local_get(L_REM);
    w.i32_const(blen);
    w.op(0x49); // lt_u
    w.op(0x04);
    w.op(0x40);
    if in_loop {
        w.vcache_flush_mut();
        w.gcache_flush_mut();
    }
    w.i32_const(blk.start_pc as i32);
    w.local_set(L_PC);
    w.br(exit_d + 1);
    w.op(0x0B);

    w.local_get(L_REM);
    w.i32_const(blen);
    w.op(0x6B); // sub
    w.local_set(L_REM);

    let (delay_opt, term_branch_word, init_live_gpr) = match blk.term {
        Term::Branch { branch_word, delay_word, .. } => (Some(delay_word), Some(branch_word), 0),
        Term::BranchUnsafeDelay { branch_word, .. } => {
            let bop = branch_word >> 26;
            let rs = (branch_word >> 21) & 31;
            let rt = (branch_word >> 16) & 31;
            let r = match bop {
                0 | 1 | 6 | 7 => 1u32 << rs,
                4 if rs != rt => (1u32 << rs) | (1u32 << rt),
                5 => (1u32 << rs) | (1u32 << rt),
                _ => 0,
            };
            (None, None, r & !1u32)
        }
        Term::Fallthrough { .. } => (None, None, 0),
    };
    let lv = analyze_block_liveness(&blk.body, delay_opt, term_branch_word, init_live_gpr);
    let mut vco_zero = eff_flow.vco_zero;
    let mut accl_zero = eff_flow.accl_zero;
    for (i, &instr) in blk.body.iter().enumerate() {
        w.read_later = lv.read_later[i];
        w.gpr_read_later = lv.gpr_read_later[i];
        w.gpr_overwritten_later = lv.gpr_overwritten_later[i];
        w.vpr_overwritten_later = lv.vpr_overwritten_later[i];
        w.emit_instr(
            instr,
            lv.dead_vd[i],
            lv.dead_accl[i],
            lv.dead_acchm[i],
            vco_zero,
            accl_zero,
            lv.dead_vco_vce[i],
            lv.dead_vcc[i],
        );
        update_flags_word(instr, &mut vco_zero, &mut accl_zero);
    }
    w.read_later = 0;
    w.vpr_overwritten_later = 0;
    w.gpr_overwritten_later = 0;
    w.gpr_read_later = delay_opt.map_or(0, |dw| gpr_rw(dw).0);

    // Helper: propagate post-block `FlowState` to any forward inner block `dst` in `cur_k+1..=k1`.
    let prop_flow = |dst_blk: i32, out_flow: FlowState, flows: &mut Option<&mut [FlowState; MAX_MLOOP_BLOCKS]>| {
        if let (Some((k0, k1)), Some(farr)) = (loop_range, flows.as_deref_mut()) {
            if dst_blk > cur_k as i32 && dst_blk <= k1 as i32 {
                farr[dst_blk as usize - k0].merge(out_flow);
            }
        }
    };
    let make_out_flow = |w: &WasmBuf, vco_z: bool, accl_z: bool| FlowState {
        reached: true,
        vco_zero: vco_z && w.vco_mem_zero,
        vco_mem_zero: w.vco_mem_zero,
        vce_mem_zero: w.vce_mem_zero,
        accl_zero: accl_z,
        div_dp: w.div_dp_state,
    };
    let mut mloop_flows = mloop_flows;

    // Returns `Some(depth)` if `target_blk` stays inside `loop_range` (zero register flush!).
    let inner_depth = |target_blk: i32| -> Option<u32> {
        let (k0, k1) = loop_range?;
        if target_blk == k0 as i32 {
            Some(rem_inner)
        } else if target_blk > cur_k as i32 && target_blk <= k1 as i32 {
            Some((target_blk as usize - cur_k - 1) as u32)
        } else {
            None
        }
    };

    // Emit an unconditional jump to `(target_blk, target_pc)` (handling inner vs outer & flushing mutables on exit).
    let emit_target = |w: &mut WasmBuf, target_blk: i32, target_pc: usize, extra_d: u32, already_flushed: bool| {
        if let Some(id) = inner_depth(target_blk) {
            if id != 0 || extra_d != 0 || target_blk == loop_range.unwrap().0 as i32 {
                w.br(id + extra_d);
            }
            return;
        }
        if in_loop && !already_flushed {
            w.vcache_flush_mut();
            w.gcache_flush_mut();
        }
        if let Some(fd) = fwd_slot_dist(target_blk) {
            let fwd_d = fd + outer_extra + extra_d;
            if fwd_d != 0 || extra_d != 0 || in_loop {
                w.br(fwd_d);
            }
        } else if target_blk >= 0 {
            w.i32_const(target_blk);
            w.local_set(L_BLK);
            w.br(dispatch_d + extra_d);
        } else {
            w.i32_const(target_pc as i32);
            w.local_set(L_PC);
            w.br(exit_d + extra_d);
        }
    };

    match blk.term {
        Term::Fallthrough { next_pc } => {
            w.gcache_flush_all();
            w.vcache_flush_all();
            let nb = blk_of(next_pc);
            prop_flow(nb, make_out_flow(w, vco_zero, accl_zero), &mut mloop_flows);
            emit_target(w, nb, next_pc, 0, false);
        }
        Term::BranchUnsafeDelay {
            branch_pc,
            branch_word,
        } => {
            w.gcache_flush_all();
            w.vcache_flush_all();
            let bop = branch_word >> 26;
            let rs = ((branch_word >> 21) & 31) as usize;
            let rt = ((branch_word >> 16) & 31) as usize;
            let rd = ((branch_word >> 11) & 31) as usize;
            let d = (branch_pc + 1) & 1023;
            let fall_pc = (branch_pc + 2) & 1023;
            let link = ((fall_pc << 2) & 0xFFC) as i32;
            w.gpr_read_later = 0;
            match bop {
                0 => {
                    let funct = branch_word & 63;
                    w.load_gpr(rs);
                    w.i32_const(2);
                    w.op(0x76);
                    w.i32_const(1023);
                    w.op(0x71);
                    w.local_set(L_BR_TMP);
                    if funct == 0x09 && rd != 0 {
                        w.store_gpr(rd, |b| b.i32_const(link));
                    }
                }
                2 | 3 => {
                    let target_pc = (branch_word as usize) & 1023;
                    if bop == 3 {
                        w.store_gpr(31, |b| b.i32_const(link));
                    }
                    w.i32_const(target_pc as i32);
                    w.local_set(L_BR_TMP);
                }
                _ => {
                    let target_pc =
                        ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023;
                    if bop == 4 && rs == rt {
                        w.i32_const(target_pc as i32);
                        w.local_set(L_BR_TMP);
                    } else {
                        w.i32_const(target_pc as i32);
                        w.i32_const(fall_pc as i32);
                        match bop {
                            1 => {
                                w.load_gpr(rs);
                                w.i32_const(0);
                                w.op(if rt & 1 != 0 { 0x4E } else { 0x48 });
                            }
                            4 => {
                                if rs == 0 {
                                    w.load_gpr(rt);
                                    w.op(0x45);
                                } else if rt == 0 {
                                    w.load_gpr(rs);
                                    w.op(0x45);
                                } else {
                                    w.load_gpr(rs);
                                    w.load_gpr(rt);
                                    w.op(0x46);
                                }
                            }
                            5 => {
                                if rs == 0 {
                                    w.load_gpr(rt);
                                } else if rt == 0 {
                                    w.load_gpr(rs);
                                } else {
                                    w.load_gpr(rs);
                                    w.load_gpr(rt);
                                    w.op(0x47);
                                }
                            }
                            6 => {
                                w.load_gpr(rs);
                                w.i32_const(0);
                                w.op(0x4C);
                            }
                            _ => {
                                w.load_gpr(rs);
                                w.i32_const(0);
                                w.op(0x4A);
                            }
                        }
                        w.op(0x1B); // select(target_pc, fall_pc, cond)
                        w.local_set(L_BR_TMP);
                        if bop == 1 && (rt & 0x10) != 0 {
                            w.store_gpr(31, |b| b.i32_const(link));
                        }
                    }
                }
            }
            if in_loop {
                w.vcache_flush_mut();
                w.gcache_flush_mut();
            }
            w.i32_const(d as i32);
            w.local_set(L_PC);
            w.br(exit_d + 1); // -> $exit_delay
        }
        Term::Branch {
            branch_pc,
            branch_word,
            delay_word,
        } => {
            let bop = branch_word >> 26;
            let rs = ((branch_word >> 21) & 31) as usize;
            let rt = ((branch_word >> 16) & 31) as usize;
            let rd = ((branch_word >> 11) & 31) as usize;
            let d = (branch_pc + 1) & 1023;
            let fall_pc = (branch_pc + 2) & 1023;
            let link = ((fall_pc << 2) & 0xFFC) as i32;

            match bop {
                0 => {
                    // JR / JALR
                    let funct = branch_word & 63;
                    w.load_gpr(rs);
                    w.i32_const(2);
                    w.op(0x76);
                    w.i32_const(1023);
                    w.op(0x71);
                    w.local_set(L_BR_TMP);
                    if funct == 0x09 && rd != 0 {
                        w.store_gpr(rd, |b| b.i32_const(link));
                    }
                    w.gpr_read_later = 0;
                    w.emit_instr(delay_word, false, false, false, vco_zero, accl_zero, false, false);
                    w.gcache_flush_all();
                    w.vcache_flush_all();
                    if in_loop {
                        w.vcache_flush_mut();
                        w.gcache_flush_mut();
                    }
                    // Direct forward fast path for statically known `JR $ra` return targets
                    // (skips L_LUT memory load, `$dispatch`, and `br_table` indirect dispatch).
                    if !extracted && funct == 0x08 {
                        for &(cand_pc, cand_blk) in &jr_targets[cur_k] {
                            if cand_pc >= 0 {
                                if let Some(fd) = fwd_slot_dist(cand_blk) {
                                    let fwd_d = fd + outer_extra;
                                    w.local_get(L_BR_TMP);
                                    w.i32_const(cand_pc);
                                    w.op(0x46); // i32.eq
                                    w.br_if(fwd_d);
                                }
                            }
                        }
                    }
                    w.local_get(L_BR_TMP);
                    w.i32_const(1);
                    w.op(0x74);
                    w.local_get(L_LUT);
                    w.op(0x6A);
                    w.i32_load16_s(1, 0);
                    w.local_tee(L_BLK);
                    w.i32_const(n as i32);
                    w.op(0x4F); // ge_u -> exit
                    w.op(0x04);
                    w.op(0x40);
                    w.local_get(L_BR_TMP);
                    w.local_set(L_PC);
                    w.br(exit_d + 1);
                    w.op(0x0B);
                    w.br(dispatch_d);
                }
                2 | 3 => {
                    // J / JAL
                    let target_pc = (branch_word as usize) & 1023;
                    if bop == 3 {
                        w.store_gpr(31, |b| b.i32_const(link));
                    }
                    w.gpr_read_later = 0;
                    w.emit_instr(delay_word, false, false, false, vco_zero, accl_zero, false, false);
                    update_flags_word(delay_word, &mut vco_zero, &mut accl_zero);
                    w.gcache_flush_all();
                    w.vcache_flush_all();
                    // Inline single-block straight-line leaf `JAL` subroutines: up to 40 instrs
                    // inside loops (keeping inner vertex loops pinned), and up to 16 instrs in
                    // `run()` (eliminating `JAL` + `JR $ra` `L_LUT` & `br_table` round-trips).
                    let inline_cb = if bop == 3 {
                        inline_leaf_callee(all_blocks, lut, cur_k, branch_word, delay_word)
                            .filter(|&cb| in_loop || all_blocks[cb].len() <= 16)
                    } else {
                        None
                    };
                    if let Some(cb) = inline_cb {
                        emit_inlined_leaf_callee(
                            w,
                            &all_blocks[cb],
                            target_pc,
                            in_loop,
                            exit_d,
                            &mut vco_zero,
                            &mut accl_zero,
                        );
                        let fb = blk_of(fall_pc);
                        prop_flow(fb, make_out_flow(w, vco_zero, accl_zero), &mut mloop_flows);
                        emit_target(w, fb, fall_pc, 0, false);
                    } else {
                        let tb = blk_of(target_pc);
                        prop_flow(tb, make_out_flow(w, vco_zero, accl_zero), &mut mloop_flows);
                        emit_target(w, tb, target_pc, 0, false);
                    }
                }
                _ => {
                    let target_pc =
                        ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023;
                    if bop == 4 && rs == rt {
                        w.gpr_read_later = 0;
                        w.emit_instr(delay_word, false, false, false, vco_zero, accl_zero, false, false);
                        update_flags_word(delay_word, &mut vco_zero, &mut accl_zero);
                        w.gcache_flush_all();
                        w.vcache_flush_all();
                        if spin_desc != 0 && (spin_desc & 7) == 5 {
                            w.local_get(L_REM);
                            w.i32_const(1);
                            w.op(0x71);
                            w.local_set(L_REM);
                            w.i32_const(blk.start_pc as i32);
                            w.local_set(L_PC);
                            w.br(exit_d);
                        } else {
                            let tb = blk_of(target_pc);
                            prop_flow(tb, make_out_flow(w, vco_zero, accl_zero), &mut mloop_flows);
                            emit_target(w, tb, target_pc, 0, false);
                        }
                    } else {
                        match bop {
                            1 => {
                                w.load_gpr(rs);
                                w.i32_const(0);
                                w.op(if rt & 1 != 0 { 0x4E } else { 0x48 });
                                w.local_set(L_BR_TMP);
                                if rt & 0x10 != 0 {
                                    w.store_gpr(31, |b| b.i32_const(link));
                                }
                            }
                            4 => {
                                if rs == 0 {
                                    w.load_gpr(rt);
                                    w.op(0x45);
                                } else if rt == 0 {
                                    w.load_gpr(rs);
                                    w.op(0x45);
                                } else {
                                    w.load_gpr(rs);
                                    w.load_gpr(rt);
                                    w.op(0x46);
                                }
                                w.local_set(L_BR_TMP);
                            }
                            5 => {
                                if rs == 0 {
                                    w.load_gpr(rt);
                                } else if rt == 0 {
                                    w.load_gpr(rs);
                                } else {
                                    w.load_gpr(rs);
                                    w.load_gpr(rt);
                                    w.op(0x47);
                                }
                                w.local_set(L_BR_TMP);
                            }
                            6 => {
                                w.load_gpr(rs);
                                w.i32_const(0);
                                w.op(0x4C);
                                w.local_set(L_BR_TMP);
                            }
                            _ => {
                                w.load_gpr(rs);
                                w.i32_const(0);
                                w.op(0x4A);
                                w.local_set(L_BR_TMP);
                            }
                        }
                        w.gpr_read_later = 0;
                        w.emit_instr(delay_word, false, false, false, vco_zero, accl_zero, false, false);
                        update_flags_word(delay_word, &mut vco_zero, &mut accl_zero);
                        w.gcache_flush_all();
                        w.vcache_flush_all();

                        let tb = blk_of(target_pc);
                        let fb = blk_of(fall_pc);
                        let out_flow = make_out_flow(w, vco_zero, accl_zero);
                        prop_flow(tb, out_flow, &mut mloop_flows);
                        prop_flow(fb, out_flow, &mut mloop_flows);
                        if let Some(tid) = inner_depth(tb) {
                            if spin_desc != 0 {
                                // O(1) invariant polling-loop fold inside JIT: fold all remaining
                                // full iterations (`rem % len`) and exit immediately.
                                let kind = spin_desc & 7;
                                w.local_get(L_BR_TMP);
                                w.op(0x04); // if taken
                                w.op(0x40);
                                if kind == 2 {
                                    w.load_gpr(((spin_desc >> 4) & 31) as usize);
                                    w.op(0x04); // if newly-loaded MFC0 value != 0
                                    w.op(0x40);
                                    w.local_get(L_REM);
                                    w.i32_const(1);
                                    w.op(0x71); // i32.and
                                    w.local_set(L_REM);
                                    w.i32_const(blk.start_pc as i32);
                                    w.local_set(L_PC);
                                    w.br(exit_d + 2);
                                    w.op(0x0B);
                                    w.br(tid + 1);
                                } else {
                                    w.local_get(L_REM);
                                    if kind == 4 {
                                        w.i32_const(3);
                                        w.op(0x71); // i32.and (rem % 4)
                                    } else {
                                        w.i32_const(3);
                                        w.op(0x70); // i32.rem_u (rem % 3)
                                    }
                                    w.local_set(L_REM);
                                    w.i32_const(blk.start_pc as i32);
                                    w.local_set(L_PC);
                                    w.br(exit_d + 1);
                                }
                                w.op(0x0B);
                            } else {
                                // Taken stays inside loop (zero flush!)
                                w.local_get(L_BR_TMP);
                                w.br_if(tid);
                            }
                            emit_target(w, fb, fall_pc, 0, false);
                        } else if inner_depth(fb).is_some() {
                            // Taken exits loop; fallthrough stays inside loop (zero flush!)
                            w.local_get(L_BR_TMP);
                            w.op(0x04);
                            w.op(0x40);
                            emit_target(w, tb, target_pc, 1, false);
                            w.op(0x0B);
                            emit_target(w, fb, fall_pc, 0, false);
                        } else {
                            // Both targets exit loop (or not in a loop): flush mutables once up front.
                            if in_loop {
                                w.vcache_flush_mut();
                                w.gcache_flush_mut();
                            }
                            let tb_fwd = if !in_loop { fwd_slot_dist(tb) } else { None };
                            let fb_fwd = if !in_loop { fwd_slot_dist(fb) } else { None };
                            if let Some(fd) = tb_fwd {
                                w.local_get(L_BR_TMP);
                                w.br_if(fd);
                                emit_target(w, fb, fall_pc, 0, true);
                            } else if fb_fwd.is_some() {
                                w.local_get(L_BR_TMP);
                                w.op(0x04);
                                w.op(0x40);
                                emit_target(w, tb, target_pc, 1, true);
                                w.op(0x0B);
                                emit_target(w, fb, fall_pc, 0, true);
                            } else if tb >= 0
                                && fb >= 0
                                && (extracted || (fwd_slot_dist(tb).is_none() && fwd_slot_dist(fb).is_none()))
                            {
                                w.i32_const(tb);
                                w.i32_const(fb);
                                w.local_get(L_BR_TMP);
                                w.op(0x1B); // select
                                w.local_set(L_BLK);
                                w.br(dispatch_d);
                            } else {
                                w.local_get(L_BR_TMP);
                                w.op(0x04);
                                w.op(0x40);
                                emit_target(w, tb, target_pc, 1, true);
                                w.op(0x05);
                                emit_target(w, fb, fall_pc, 1, true);
                                w.op(0x0B);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Emit the shared exit epilogue storing `ACC0`, `ACC1`, `ACCL`, `PC`, and `NEXT_PC` into `Rsp`.
#[inline(never)]
fn emit_exit_stores(w: &mut WasmBuf) {
    w.local_get(L_RSP);
    w.local_get(L_ACC0);
    w.v128_store(2, Rsp::OFF_ACC_HI_MD);
    w.local_get(L_RSP);
    w.local_get(L_ACC1);
    w.v128_store(2, Rsp::OFF_ACC_HI_MD + 16);
    w.local_get(L_RSP);
    w.local_get(L_ACCL);
    w.v128_store(2, Rsp::OFF_ACC_LO);
    w.local_get(L_RSP);
    w.local_get(L_PC);
    w.i32_const(2);
    w.op(0x74);
    w.i32_store16(1, Rsp::OFF_PC);
    w.local_get(L_RSP);
    w.local_get(L_BR_TMP);
    w.i32_const(2);
    w.op(0x74);
    w.i32_store16(1, Rsp::OFF_NEXT_PC);
}

/// Detect an O(1)-foldable quiet invariant polling self-loop directly from `blk` at JIT
/// compile time (zero runtime overhead on non-spin blocks).
fn detect_block_spin(blk: &Block) -> u32 {
    let Term::Branch {
        branch_pc,
        branch_word,
        delay_word,
    } = blk.term
    else {
        return 0;
    };
    let is_mfc0 = |w: u32| -> Option<(u32, u32)> {
        if (w >> 21) == 0x200 {
            let rt = (w >> 16) & 31;
            let rd = (w >> 11) & 31;
            if rt != 0 {
                return Some((rt, rd));
            }
        }
        None
    };
    let is_nz_br = |w: u32, reg: u32| -> bool {
        let op = w >> 26;
        let rs = (w >> 21) & 31;
        let rt = (w >> 16) & 31;
        (op == 5 && ((rs == reg && rt == 0) || (rs == 0 && rt == reg))) || (op == 7 && rs == reg)
    };
    // Callers only invoke `detect_block_spin` on proven self-loop blocks (`target_pc == blk.start_pc`).
    debug_assert_eq!(
        ((branch_pc + 1) as i32 + ((branch_word as i16) as i32)) & 1023,
        blk.start_pc as i32
    );
    match blk.body.len() {
        0 => {
            // Pattern 5: BEQ $0, $0 -> self; NOP
            if (branch_word >> 26) == 4
                && ((branch_word >> 21) & 31) == 0
                && ((branch_word >> 16) & 31) == 0
                && delay_word == 0
            {
                return 5;
            }
            // Pattern 2: BNE/BGTZ rt,$0 -> self; MFC0 rt, SP_DMA_FULL|SP_DMA_BUSY
            if let Some((rt, rd)) = is_mfc0(delay_word) {
                if (rd == 5 || rd == 6) && is_nz_br(branch_word, rt) {
                    return 2 | (rt << 4) | (rd << 9);
                }
            }
            0
        }
        1 if delay_word == 0 => {
            if let Some((rt, rd)) = is_mfc0(blk.body[0]) {
                // Pattern 1: MFC0 rt, SP_DMA_FULL|SP_DMA_BUSY; BNE/BGTZ rt -> self; NOP
                if (rd == 5 || rd == 6) && is_nz_br(branch_word, rt) {
                    return 1 | (rt << 4) | (rd << 9);
                }
                // Pattern 3: MFC0 rt, DPC_*; BEQ/BNE rt, rs -> self (rs != rt); NOP
                if (8..=11).contains(&rd) {
                    let op = branch_word >> 26;
                    if op == 4 || op == 5 {
                        let rs1 = (branch_word >> 21) & 31;
                        let rt1 = (branch_word >> 16) & 31;
                        if (rs1 == rt && rt1 != rt) || (rt1 == rt && rs1 != rt) {
                            return 3 | (rt << 4) | (rd << 9);
                        }
                    }
                }
            }
            0
        }
        2 if delay_word == 0 => {
            // Pattern 4: MFC0 rt, DPC_*; ANDI rt, rt, imm; BNE/BGTZ rt -> self; NOP
            if let Some((rt, rd)) = is_mfc0(blk.body[0]) {
                let w1 = blk.body[1];
                if (8..=11).contains(&rd)
                    && (w1 >> 26) == 12
                    && ((w1 >> 21) & 31) == rt
                    && ((w1 >> 16) & 31) == rt
                    && is_nz_br(branch_word, rt)
                {
                    return 4 | (rt << 4) | (rd << 9);
                }
            }
            0
        }
        _ => 0,
    }
}

/// True if any block in `k0+1..=k1` has a double-precision reciprocal/rsqrt low-half op
/// (`VRCPL`/`VRSQL`) whose cross-block `div_dp` state avoids a runtime branch.
fn loop_uses_cross_flow(blocks: &[Block], k0: usize, k1: usize) -> bool {
    for blk in &blocks[(k0 + 1)..=k1] {
        for &w in &blk.body {
            if (w >> 26) == 0x12 && (w & (1 << 25)) != 0 && matches!(w & 63, 0x31 | 0x35) {
                return true;
            }
        }
    }
    false
}

/// True if any block outside `k0..=k1` has a direct static edge into `k0+1..=k1`.
/// When true, `emit_extracted_loop` enables direct mid-loop entry via `L_BLK` (avoiding
/// unpinned resume round-trips); when false, `emit_extracted_loop` omits the `L_BLK` branch
/// inside `loop $mloop` and propagates full cross-block `FlowState` (`vco_zero`/`accl_zero`/`div_dp`).
fn loop_has_ext_in(blocks: &[Block], lut: &[i16; 1024], k0: usize, k1: usize) -> bool {
    if k0 >= k1 {
        return false;
    }
    let n = blocks.len();
    let in_tail = |pc: usize| -> bool {
        let b = lut[pc & 1023];
        b > k0 as i16 && (b as usize) <= k1 && (b as usize) < n
    };
    for (src, blk) in blocks.iter().enumerate() {
        if src >= k0 && src <= k1 {
            continue;
        }
        match blk.term {
            Term::Fallthrough { next_pc } => {
                if in_tail(next_pc) {
                    return true;
                }
            }
            Term::Branch {
                branch_pc,
                branch_word,
                ..
            } => {
                let bop = branch_word >> 26;
                let d = (branch_pc + 1) & 1023;
                let fall_pc = (branch_pc + 2) & 1023;
                if bop == 2 || bop == 3 {
                    if in_tail((branch_word as usize) & 1023)
                        || (bop == 3 && in_tail(fall_pc))
                    {
                        return true;
                    }
                } else if bop != 0 {
                    let target_pc =
                        ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023;
                    if in_tail(target_pc) || in_tail(fall_pc) {
                        return true;
                    }
                }
            }
            Term::BranchUnsafeDelay { .. } => {}
        }
    }
    false
}

/// Emit a dedicated internal Wasm function for a hot 1-to-12 block compute loop `k0..=k1`
/// so V8 TurboFan compiles it independently with full register pinning and zero internal
/// helper calls on hot paths. When `direct_mid_entry` is true, `blk` (`0` = header `k0`,
/// `1..=m` = `k0+blk`) enters mid-loop directly with pinned registers; when false, the loop
/// body omits the `L_BLK` dispatch check and propagates full cross-block `FlowState`.
/// Signature (`TY_LOOP`):
/// `(rsp, dmem, rem, lut, blk, acc0, acc1, accl) -> (next_blk_or_neg1, rem, acc0, acc1, accl)`
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_extracted_loop(
    pool: &mut LoopPool,
    blocks: &[Block],
    lut: &[i16; 1024],
    k0: usize,
    k1: usize,
    direct_mid_entry: bool,
    is_pipe: bool,
    jr_targets: &[[(i32, i32); 2]],
) -> u32 {
    let mut lw = WasmBuf::new((k1 - k0 + 1) * 256 + 256);
    // Local declarations: params 0..8 are (5 x i32, 3 x v128), so locals start at 8 (L_PC).
    lw.uleb(2);
    lw.uleb(7 + GC_SLOTS as u32);
    lw.op(0x7F);
    lw.uleb(10 + VC_SLOTS as u32);
    lw.op(0x7B);

    pin_loop_regs(&mut lw, blocks, lut, k0, k1, is_pipe);

    // block $exit_delay (rem_inner + 3)
    lw.op(0x02);
    lw.op(0x40);
    // block $exit (rem_inner + 2)
    lw.op(0x02);
    lw.op(0x40);
    // block $dispatch (rem_inner + 1): L_BLK >= 0
    lw.op(0x02);
    lw.op(0x40);
    // loop $mloop (rem_inner)
    lw.op(0x03);
    lw.op(0x40);
    for _ in (k0 + 1)..=k1 {
        lw.op(0x02); // inner forward block $mb_j
        lw.op(0x40);
    }
    if direct_mid_entry && k0 < k1 {
        // Direct mid-loop entry when `L_BLK != 0` (`1..=k1-k0`): clears `L_BLK = 0` so
        // back-edges fall directly into `k0`, and enters `$mb_{k0 + L_BLK}` with full
        // pinned registers intact (eliminating `$cold_resume` entirely).
        let m = k1 - k0;
        lw.local_get(L_BLK);
        lw.op(0x04); // if (L_BLK != 0)
        lw.op(0x40);
        lw.local_get(L_BLK);
        lw.i32_const(1);
        lw.op(0x6B); // L_BLK - 1
        lw.local_set(L_T0);
        lw.i32_const(0);
        lw.local_set(L_BLK);
        lw.local_get(L_T0);
        lw.op(0x0E); // br_table
        lw.uleb(m as u32);
        for idx in 0..m {
            lw.uleb((idx + 1) as u32);
        }
        lw.uleb(0);
        lw.op(0x0B); // end if
    }
    let mut mloop_flows = [FlowState::default(); MAX_MLOOP_BLOCKS];
    mloop_flows[0] = FlowState::cold();
    for j in k0..=k1 {
        if j > k0 {
            lw.op(0x0B); // end $mb_j -> body of block j
        }
        let spin_desc = if k0 == k1 {
            detect_block_spin(&blocks[j])
        } else {
            0
        };
        let (cur_flow, flows_opt) = if direct_mid_entry {
            (FlowState::cold(), None)
        } else {
            (mloop_flows[j - k0], Some(&mut mloop_flows))
        };
        emit_block_body(
            &mut lw,
            blocks,
            j,
            k0,
            lut,
            Some((k0, k1)),
            true,
            cur_flow,
            flows_opt,
            jr_targets,
            spin_desc,
        );
    }
    lw.op(0x0B); // end loop $mloop
    lw.op(0x00); // unreachable (all blocks branch/exit)
    lw.op(0x0B); // end block $dispatch -> normal exit to JIT block L_BLK >= 0!

    // Return (L_BLK, L_REM, L_ACC0, L_ACC1, L_ACCL) in registers (zero Rsp memory writes!)
    lw.local_get(L_BLK);
    lw.local_get(L_REM);
    lw.local_get(L_ACC0);
    lw.local_get(L_ACC1);
    lw.local_get(L_ACCL);
    lw.op(0x0F); // return

    lw.op(0x0B); // end block $exit -> sequential next_pc = (L_PC + 1) & 1023
    lw.local_get(L_PC);
    lw.i32_const(1);
    lw.op(0x6A);
    lw.i32_const(1023);
    lw.op(0x71);
    lw.local_set(L_BR_TMP);

    lw.op(0x0B); // end block $exit_delay -> store ACC, PC, NEXT_PC into Rsp directly!
    emit_exit_stores(&mut lw);

    // Return (-1, L_REM, L_ACC0, L_ACC1, L_ACCL) -> caller returns L_REM immediately.
    lw.i32_const(-1);
    lw.local_get(L_REM);
    lw.local_get(L_ACC0);
    lw.local_get(L_ACC1);
    lw.local_get(L_ACCL);
    lw.op(0x0B); // end function

    pool.push_loop(lw.b)
}

#[inline(never)]
fn emit_call_ty_loop(w: &mut WasmBuf, fn_id: u32, blk_arg: i32, dispatch_d: u32) {
    w.local_get(L_RSP);
    w.local_get(L_DMEM);
    w.local_get(L_REM);
    w.local_get(L_LUT);
    w.i32_const(blk_arg);
    w.local_get(L_ACC0);
    w.local_get(L_ACC1);
    w.local_get(L_ACCL);
    w.op(0x10);
    w.uleb(fn_id);
    w.local_set(L_ACCL);
    w.local_set(L_ACC1);
    w.local_set(L_ACC0);
    w.local_set(L_REM);
    w.local_tee(L_BLK);
    w.i32_const(0);
    w.op(0x48); // i32.lt_s -> callee already wrote ACC/PC/NEXT_PC to Rsp!
    w.op(0x04);
    w.op(0x40);
    w.local_get(L_REM);
    w.op(0x0F); // return
    w.op(0x0B);
    w.br(dispatch_d);
}

fn push_uleb_vec(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Emit a complete valid multi-function Wasm 1.0 + `simd128` (+ multi-value) module for `cache` into `out`.
pub(crate) fn emit_wasm(cache: &ImemCache, out: &mut Vec<u8>) {
    out.clear();
    let blocks = build_blocks(cache);
    let n = blocks.len();
    let lut = &*cache.jit_lut;

    // Magic + version 1
    out.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Section 1: Type section (3 fixed types: TY_E_H, TY_RUN, TY_LOOP)
    #[rustfmt::skip]
    let type_sec: &[u8] = &[
        3,
        0x60, 2, 0x7F, 0x7F, 0,
        0x60, 5, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        0x60, 8, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7B, 0x7B, 0x7B, 5, 0x7F, 0x7F, 0x7B, 0x7B, 0x7B,
    ];
    push_section(out, 1, type_sec);

    // Section 2: Import section
    let import_sec = [
        2,
        1, b'e', 1, b'm', 0x02, 0x00, 1,
        1, b'e', 1, b'h', 0x00, TY_E_H as u8,
    ];
    push_section(out, 2, &import_sec);

    let mut pool = LoopPool::new();
    let run_body = if n == 0 {
        let mut w = WasmBuf::new(32);
        w.uleb(0);
        w.local_get(L_REM);
        w.op(0x0B);
        w.b
    } else {
        let jr_targets = analyze_cfg_jr(&blocks, lut);
        let extract_loops = n > 32;
        let blk_of = |pc: usize| -> i32 {
            let b = lut[pc & 1023];
            if b >= 0 && (b as usize) < n {
                b as i32
            } else {
                -1
            }
        };

        let mut mloop_end_at = vec![0u16; n];
        let mut is_self_loop = vec![false; n];
        let mut is_extracted = vec![false; n];
        let mut is_vec_pipe = vec![false; n];
        let mut in_any_loop = vec![false; n];
        let mut covered_until = 0usize;
        for (k, blk) in blocks.iter().enumerate() {
            let sl = match blk.term {
                Term::Branch { branch_pc, branch_word, .. } => {
                    let bop = branch_word >> 26;
                    if matches!(bop, 1 | 4..=7) {
                        let d = (branch_pc + 1) & 1023;
                        let target = ((d as i32).wrapping_add(branch_word as i16 as i32) as usize) & 1023;
                        blk_of(target) == k as i32
                    } else {
                        false
                    }
                }
                _ => false,
            };
            is_self_loop[k] = sl;
            if sl {
                in_any_loop[k] = true;
            }
            if !sl && k >= covered_until {
                if let Some((k1, vops)) = find_multi_loop_end(&blocks, lut, k) {
                    mloop_end_at[k] = k1 as u16;
                    covered_until = k1 + 1;
                    for j in k..=k1 {
                        in_any_loop[j] = true;
                    }
                    if extract_loops && vops >= 6 {
                        is_extracted[k] = true;
                    }
                }
            } else if extract_loops && sl && k >= covered_until && blk.len() > 0 && detect_block_spin(blk) == 0 {
                if blk_vec_ops(blk) >= 4 {
                    is_extracted[k] = true;
                }
            }
        }
        // Pass 2: extract ultra-dense non-loop vector pipelines (strictly outside all loops)
        // with `direct_mid_entry = true` so `run()` shrinks with zero code duplication.
        if extract_loops {
            let mut pipe_until = 0usize;
            for k in 0..n {
                if k < pipe_until || in_any_loop[k] {
                    continue;
                }
                if let Some(k1) = find_dense_vec_pipeline(&blocks, lut, &in_any_loop, k) {
                    mloop_end_at[k] = k1 as u16;
                    is_extracted[k] = true;
                    is_vec_pipe[k] = true;
                    pipe_until = k1 + 1;
                }
            }
        }

        let mut tail_loop: Vec<(u32, i32)> = vec![(0, 0); n];
        let mut w = WasmBuf::new(n * 140 + 512);
        w.uleb(3);
        w.uleb(3);
        w.op(0x7B);
        w.uleb(7 + GC_SLOTS as u32);
        w.op(0x7F);
        w.uleb(10 + VC_SLOTS as u32);
        w.op(0x7B);

        w.local_get(L_RSP);
        w.v128_load(2, Rsp::OFF_ACC_HI_MD);
        w.local_set(L_ACC0);
        w.local_get(L_RSP);
        w.v128_load(2, Rsp::OFF_ACC_HI_MD + 16);
        w.local_set(L_ACC1);
        w.local_get(L_RSP);
        w.v128_load(2, Rsp::OFF_ACC_LO);
        w.local_set(L_ACCL);

        // block $exit_delay / block $exit / loop $dispatch / cases
        w.op(0x02);
        w.op(0x40);
        w.op(0x02);
        w.op(0x40);
        w.op(0x03);
        w.op(0x40);
        for _ in 0..n {
            w.op(0x02);
            w.op(0x40);
        }
        w.local_get(L_BLK);
        w.op(0x0E);
        w.uleb(n as u32);
        for k in 0..n {
            w.uleb(k as u32);
        }
        w.uleb((n + 1) as u32);

        for (k, blk) in blocks.iter().enumerate() {
            w.op(0x0B); // end case_k
            w.vcache_clear();
            w.gcache_clear();

            if tail_loop[k].0 != 0 {
                emit_call_ty_loop(&mut w, tail_loop[k].0, tail_loop[k].1, (n - 1 - k) as u32);
                continue;
            }

            let sl = is_self_loop[k];
            let mloop_k1 = mloop_end_at[k] as usize;
            let extract_range = if extract_loops && is_extracted[k] {
                if mloop_k1 > k { Some((k, mloop_k1)) } else { Some((k, k)) }
            } else {
                None
            };

            if let Some((k0, k1)) = extract_range {
                let direct_mid_entry = is_vec_pipe[k]
                    || loop_has_ext_in(&blocks, lut, k0, k1)
                    || (k0 < k1 && !loop_uses_cross_flow(&blocks, k0, k1));
                let loop_fn = emit_extracted_loop(
                    &mut pool,
                    &blocks,
                    lut,
                    k0,
                    k1,
                    direct_mid_entry,
                    is_vec_pipe[k],
                    &jr_targets,
                );
                if direct_mid_entry {
                    for j in (k0 + 1)..=k1 {
                        tail_loop[j] = (loop_fn, (j - k0) as i32);
                    }
                }
                emit_call_ty_loop(&mut w, loop_fn, 0, (n - 1 - k) as u32);
            } else if sl && blk.len() > 0 {
                let spin_desc = detect_block_spin(blk);
                if spin_desc == 0 {
                    pin_loop_regs(&mut w, &blocks, lut, k, k, false);
                }
                w.op(0x03); // loop $self
                w.op(0x40);
                emit_block_body(
                    &mut w,
                    &blocks,
                    k,
                    k,
                    lut,
                    Some((k, k)),
                    false,
                    FlowState::cold(),
                    None,
                    &jr_targets,
                    spin_desc,
                );
                w.op(0x0B); // end loop $self
            } else if mloop_k1 > k {
                pin_loop_regs(&mut w, &blocks, lut, k, mloop_k1, false);
                let mut mloop_flows = [FlowState::default(); MAX_MLOOP_BLOCKS];
                mloop_flows[0] = FlowState::cold();
                w.op(0x03); // loop $mloop
                w.op(0x40);
                for _ in (k + 1)..=mloop_k1 {
                    w.op(0x02);
                    w.op(0x40);
                }
                for j in k..=mloop_k1 {
                    if j > k {
                        w.op(0x0B);
                    }
                    let cur_flow = mloop_flows[j - k];
                    emit_block_body(
                        &mut w,
                        &blocks,
                        j,
                        k,
                        lut,
                        Some((k, mloop_k1)),
                        false,
                        cur_flow,
                        Some(&mut mloop_flows),
                        &jr_targets,
                        0,
                    );
                }
                w.op(0x0B); // end loop $mloop
            } else {
                emit_block_body(
                    &mut w,
                    &blocks,
                    k,
                    k,
                    lut,
                    None,
                    false,
                    FlowState::cold(),
                    None,
                    &jr_targets,
                    0,
                );
            }
        }

        w.op(0x0B); // end loop $dispatch
        w.op(0x0B); // end block $exit

        w.local_get(L_PC);
        w.i32_const(1);
        w.op(0x6A);
        w.i32_const(1023);
        w.op(0x71);
        w.local_set(L_BR_TMP);

        w.op(0x0B); // end block $exit_delay
        emit_exit_stores(&mut w);
        w.local_get(L_REM);
        w.op(0x0B);
        w.b
    };

    // Section 3: Function section (func 1 = TY_RUN, rest = TY_LOOP)
    let total_funcs = 1 + pool.funcs.len();
    let mut fn_sec = Vec::with_capacity(total_funcs + 4);
    push_uleb_vec(&mut fn_sec, total_funcs as u32);
    push_uleb_vec(&mut fn_sec, TY_RUN);
    for _ in 0..pool.funcs.len() {
        push_uleb_vec(&mut fn_sec, TY_LOOP);
    }
    push_section(out, 3, &fn_sec);

    // Section 7: Export section ("run" -> func 1)
    push_section(out, 7, &[1, 3, b'r', b'u', b'n', 0x00, 1]);

    // Section 10: Code section
    let total_body_bytes: usize =
        run_body.len() + pool.funcs.iter().map(|b| b.len() + 5).sum::<usize>();
    let mut code_sec = Vec::with_capacity(total_body_bytes + 16);
    push_uleb_vec(&mut code_sec, total_funcs as u32);
    push_uleb_vec(&mut code_sec, run_body.len() as u32);
    code_sec.extend_from_slice(&run_body);
    for body in &pool.funcs {
        push_uleb_vec(&mut code_sec, body.len() as u32);
        code_sec.extend_from_slice(body);
    }
    push_section(out, 10, &code_sec);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_valid_wasm_header_for_simple_loop() {
        let mut rsp = Rsp::new();
        // Simple countdown loop in IMEM:
        // 0: ADDIU r1, r1, -1
        // 1: BNE r1, r0, -2 (target 0)
        // 2: NOP
        // 3: BREAK
        let prog: [u32; 4] = [0x2421_FFFF, 0x1420_FFFE, 0x0000_0000, 0x0000_000D];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 64);
        assert_eq!(cache.jit_lut[0], 0);
    }

    #[test]
    fn emits_inline_cop0_and_clip_ops() {
        let mut rsp = Rsp::new();
        // MFC0 r1, c7 (SEMA); MFC0 r2, c10 (DP_CURR); MTC0 r1, c0 (MEM_ADDR);
        // MTC0 r2, c1 (DRAM_ADDR); MTC0 r0, c7 (SEMA); VCH v1, v2, v3; VCL v4, v2, v3;
        // VCR v5, v2, v3; BREAK
        let prog: [u32; 9] = [
            (0x10 << 26) | (1 << 16) | (7 << 11),
            (0x10 << 26) | (2 << 16) | (10 << 11),
            (0x10 << 26) | (4 << 21) | (1 << 16) | (0 << 11),
            (0x10 << 26) | (4 << 21) | (2 << 16) | (1 << 11),
            (0x10 << 26) | (4 << 21) | (0 << 16) | (7 << 11),
            (0x12 << 26) | (1 << 25) | (3 << 16) | (2 << 11) | (1 << 6) | 0x25,
            (0x12 << 26) | (1 << 25) | (3 << 16) | (2 << 11) | (4 << 6) | 0x24,
            (0x12 << 26) | (1 << 25) | (3 << 16) | (2 << 11) | (5 << 6) | 0x26,
            0x0000_000D,
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        assert_eq!(cache.safe_steps[0], 8);
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 256);
    }

    #[test]
    fn emits_inline_packed_vector_loads_and_stores() {
        let mut rsp = Rsp::new();
        // LPV v1[0], 0(r1); LUV v2[0], 8(r1); SPV v1[0], 16(r1); SUV v2[0], 24(r1); BREAK
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let prog: [u32; 5] = [
            lwc2(6, 1, 1, 0, 0),
            lwc2(7, 1, 2, 0, 1),
            swc2(6, 1, 1, 0, 2),
            swc2(7, 1, 2, 0, 3),
            0x0000_000D,
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        assert_eq!(cache.safe_steps[0], 4);
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 160);
    }

    #[test]
    fn emits_inline_div_rcp_and_rsq_ops() {
        let mut rsp = Rsp::new();
        // VRCP, VRCPL, VRCPH, VRSQ, VRSQL, VRSQH, BREAK
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        let prog: [u32; 7] = [
            vop(0x30, 1, 2, 3, 4), // VRCP
            vop(0x32, 4, 1, 2, 3), // VRCPH
            vop(0x31, 5, 1, 2, 3), // VRCPL
            vop(0x34, 6, 0, 7, 1), // VRSQ
            vop(0x36, 7, 3, 8, 2), // VRSQH
            vop(0x35, 8, 3, 8, 2), // VRSQL
            0x0000_000D,
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        assert_eq!(cache.safe_steps[0], 6);
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 256);
    }

    #[test]
    fn emits_unsafe_delay_slot_branch_and_24_instr_block() {
        // 1. Fast3D/F3DEX idiom: ADDIU r1, r0, 1; JR $ra; MTC0 r1, DP_END (non-quiet delay slot).
        //    Block 0 must include the JR $ra (blen == 2) instead of exiting before it.
        let mut rsp = Rsp::new();
        let mtc0_dp_end = (0x10 << 26) | (4 << 21) | (1 << 16) | (9 << 11);
        let prog: [u32; 4] = [0x2401_0001, 0x03E0_0008, mtc0_dp_end, 0x0000_000D];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        assert_eq!(cache.jit_lut[0], 0);
        assert_eq!(cache.jit_blen[0], 2);
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 96);

        // 2. Straight-line 25-instruction run splits cleanly at 24 instructions.
        let mut rsp2 = Rsp::new();
        for i in 0..25 {
            let addiu = 0x2421_0001u32; // ADDIU r1, r1, 1
            rsp2.imem[i * 4..i * 4 + 4].copy_from_slice(&addiu.to_be_bytes());
        }
        rsp2.imem[25 * 4..26 * 4].copy_from_slice(&0x0000_000Du32.to_be_bytes()); // BREAK
        let cache2 = rsp2.jit_active_cache();
        assert_eq!(cache2.jit_blen[0], 24);
        assert_eq!(cache2.jit_blen[24], 1);
        emit_wasm(&cache2, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // 3. Tight 28-instruction self-loop stays unsplit up to 32 body instructions.
        let mut rsp3 = Rsp::new();
        for i in 0..28 {
            let addiu = 0x2421_0001u32; // ADDIU r1, r1, 1
            rsp3.imem[i * 4..i * 4 + 4].copy_from_slice(&addiu.to_be_bytes());
        }
        // 28: BNE r1, r2, -29 (target 0), 29: NOP, 30: BREAK
        let bne = (0x05u32 << 26) | (1 << 21) | (2 << 16) | ((-29i16 as u16) as u32);
        rsp3.imem[28 * 4..29 * 4].copy_from_slice(&bne.to_be_bytes());
        rsp3.imem[30 * 4..31 * 4].copy_from_slice(&0x0000_000Du32.to_be_bytes());
        let cache3 = rsp3.jit_active_cache();
        assert_eq!(cache3.jit_blen[0], 30);
        emit_wasm(&cache3, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn emits_self_loop_with_mutable_gpr_pinning_and_direct_start_blk() {
        let mut rsp = Rsp::new();
        // Self-loop updating pointer r1 and loading r2 via LW:
        // 0: LW r2, 0(r1)
        // 1: ADDIU r1, r1, 4
        // 2: BNE r1, r3, -3 (target 0)
        // 3: ADDU r4, r4, r2
        // 4: BREAK
        let prog: [u32; 5] = [
            (0x23 << 26) | (1 << 21) | (2 << 16),
            (0x09 << 26) | (1 << 21) | (1 << 16) | 4,
            (0x05 << 26) | (1 << 21) | (3 << 16) | 0xFFFD,
            (4 << 21) | (2 << 16) | (4 << 11) | 0x21,
            0x0000_000D,
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        // Type section carries 5-arg `run(rsp, dmem, rem, lut, start_blk) -> i32`.
        assert!(wasm.windows(8).any(|w| w == [0x60, 5, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1]));
    }

    #[test]
    fn emits_self_loop_with_mutable_vpr_pinning() {
        let mut rsp = Rsp::new();
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        // Self-loop loading v1 via LDV e=0 + e=8, accumulating into v2 via VADD, storing v2 via SQV:
        let prog: [u32; 8] = [
            lwc2(3, 1, 1, 0, 0),            // LDV v1[0], 0(r1)
            lwc2(3, 1, 1, 8, 1),            // LDV v1[8], 8(r1)
            vop(0x10, 2, 2, 1, 0),          // VADD v2, v2, v1
            swc2(4, 2, 2, 0, 0),            // SQV v2[0], 0(r2)
            (0x09 << 26) | (1 << 21) | (1 << 16) | 16, // ADDIU r1, r1, 16
            (0x05 << 26) | (1 << 21) | (3 << 16) | 0xFFFA, // BNE r1, r3, -6 (target 0)
            (0x09 << 26) | (2 << 21) | (2 << 16) | 16, // ADDIU r2, r2, 16
            0x0000_000D,                    // BREAK
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 256);
    }

    #[test]
    fn emits_inline_transpose_packed_and_vco_compare_ops() {
        let mut rsp = Rsp::new();
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        let prog: [u32; 16] = [
            lwc2(11, 1, 8, 2, 0),   // LTV
            swc2(11, 1, 8, 2, 1),   // STV
            lwc2(8, 1, 16, 3, 0),   // LHV
            lwc2(9, 1, 17, 0, 0),   // LFV e=0
            swc2(9, 1, 17, 0, 1),   // SFV e=0
            lwc2(4, 1, 18, 4, 0),   // LQV e=4
            swc2(4, 1, 18, 4, 1),   // SQV e=4
            lwc2(6, 1, 19, 2, 0),   // LPV e=2
            swc2(6, 1, 19, 2, 1),   // SPV e=2
            lwc2(3, 1, 20, 1, 0),   // LDV odd e=1
            swc2(3, 1, 20, 1, 1),   // SDV odd e=1
            vop(0x20, 21, 16, 17, 0), // VLT (vco unknown)
            vop(0x21, 22, 16, 17, 0), // VEQ (vco unknown)
            vop(0x22, 23, 16, 17, 0), // VNE (vco unknown)
            vop(0x23, 24, 16, 17, 0), // VGE (vco unknown)
            0x0000_000D,              // BREAK
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 512);
    }

    #[test]
    fn emits_vch_vcl_vmrg_flag_cache_and_extended_lwc2_swc2_and_sorts_cands() {
        let mut cands = [
            (3u16, 5u8, true),
            (7, 2, false),
            (7, 1, true),
            (1, 9, false),
            (3, 4, false),
        ];
        let mut expected = cands;
        sort_reg_cands(&mut cands);
        expected.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(cands, expected);

        let mut rsp = Rsp::new();
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        let prog: [u32; 16] = [
            lwc2(9, 1, 2, 4, 0),      // LFV e=4
            lwc2(5, 1, 3, 5, 0),      // LRV e=5
            swc2(5, 1, 3, 5, 1),      // SRV e=5
            swc2(8, 1, 2, 3, 1),      // SHV e=3
            swc2(10, 1, 2, 7, 1),     // SWV e=7
            swc2(11, 1, 8, 4, 1),     // STV unaligned
            vop(0x25, 4, 2, 3, 0),    // VCH -> caches L_F_* + dead flag store elision
            vop(0x24, 5, 2, 3, 0),    // VCL consumes L_F_*
            vop(0x24, 6, 4, 5, 0),    // VCL vco_zero fast path
            vop(0x26, 7, 5, 6, 0),    // VCR
            vop(0x27, 8, 6, 7, 0),    // VMRG consumes L_F_VCC_LO
            vop(0x20, 9, 7, 8, 0),    // VLT
            vop(0x27, 10, 8, 9, 0),   // VMRG consumes L_F_VCC_LO
            vop(0x32, 11, 0, 9, 0),   // VRCPH (sets div_dp = true)
            vop(0x31, 12, 1, 10, 1),  // VRCPL (known_dp = Some(true))
            0x0000_000D,              // BREAK
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 256);
    }

    #[test]
    fn static_mask8_table_delay_slot_br_tmp_and_pinned_sdv_emit_valid_wasm() {
        // Verify static MASK8_TABLE pointer is stable and contents match every 8-bit mask.
        let p0 = crate::rsp::mask8_table_ptr();
        let p1 = crate::rsp::mask8_table_ptr();
        assert_eq!(p0, p1);
        assert_ne!(p0, 0);

        let mut rsp = Rsp::new();
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        let mut prog = vec![
            // Tight self-loop mutating pinned v2 and storing SDV e=0..8
            lwc2(4, 1, 1, 0, 0),                           // 0: LQV v1, 0(r1)
            vop(0x2C, 2, 2, 1, 0),                         // 1: VXOR v2, v2, v1
            vop(0x10, 2, 2, 1, 0),                         // 2: VADD v2, v2, v1
        ];
        for e in 0..=8u32 {
            prog.push(swc2(3, 2, 2, e, e as i32));         // 3..=11: SDV v2[e]
        }
        prog.push((0x09 << 26) | (3 << 21) | (3 << 16) | 0xFFFF); // 12: ADDIU r3, r3, -1
        prog.push((0x05 << 26) | (3 << 21) | (0 << 16) | 0xFFF2); // 13: BNE r3, r0, -14 (target 0)
        prog.push(swc2(8, 2, 2, 3, 1));                           // 14: delay slot SHV (uses L_T2, must not clobber L_BR_TMP)
        // JR with unaligned STV in delay slot
        prog.push((4 << 21) | 8);                                 // 15: JR r4
        prog.push(swc2(11, 2, 8, 4, 2));                          // 16: delay slot STV
        prog.push(0x0000_000D);                                   // 17: BREAK
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 256);
    }

    #[test]
    fn emits_multi_block_vector_loop_and_inline_lqv_sqv_div_clip() {
        let mut rsp = Rsp::new();
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        // 2-block natural vector compute loop (blocks 0 and 1, >= 6 vector ops, back-edge to 0)
        // exercising inline LQV/SQV (e=0 and e=4), VRCPH->VRCPL->VRCPH, VCH->VCL->VCR, VLT->VMRG.
        let prog = [
            lwc2(4, 1, 1, 0, 0),                                   // 0: LQV v1, 0(r1)
            lwc2(4, 1, 2, 4, 1),                                   // 1: LQV v2[4], 16(r1)
            vop(0x32, 5, 0, 1, 0),                                 // 2: VRCPH v5[0], v1[0]
            vop(0x31, 6, 0, 2, 0),                                 // 3: VRCPL v6[0], v2[0]
            vop(0x32, 5, 1, 1, 1),                                 // 4: VRCPH v5[1], v1[1]
            (0x04 << 26) | (2 << 21) | (0 << 16) | 2,              // 5: BEQ r2, r0, +2 (target 8 = block 1)
            vop(0x25, 7, 1, 2, 0),                                 // 6: delay VCH v7, v1, v2
            vop(0x24, 8, 5, 6, 0),                                 // 7: VCL v8, v5, v6 (block 1)
            vop(0x26, 9, 7, 8, 0),                                 // 8: VCR v9, v7, v8 (block 2)
            vop(0x20, 10, 9, 1, 0),                                // 9: VLT v10, v9, v1
            vop(0x27, 11, 10, 2, 0),                               // 10: VMRG v11, v10, v2
            swc2(4, 1, 11, 0, 2),                                  // 11: SQV v11, 32(r1)
            swc2(4, 1, 11, 4, 3),                                  // 12: SQV v11[4], 48(r1)
            (0x09 << 26) | (3 << 21) | (3 << 16) | 0xFFFF,         // 13: ADDIU r3, r3, -1
            (0x05 << 26) | (3 << 21) | (0 << 16) | 0xFFF1,         // 14: BNE r3, r0, -15 (target 0)
            vop(0x0D, 11, 1, 2, 0),                                // 15: delay VMADM v11, v1, v2
            0x0000_000D,                                           // 16: BREAK
        ];
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(cache.jit_lut[0] >= 0);
        assert!(cache.jit_lut[8] >= 0);
        assert!(wasm.len() > 256);
    }

    #[test]
    fn emits_inlined_leaf_jal_mloop_flow_propagation_and_jr_ra_fast_path() {
        let mut rsp = Rsp::new();
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };
        // Word 0..1: J main (word 16); NOP
        // Word 2..15: leaf subroutine `mtx_mul` (12 vector ops + JR $ra + delay VMADH)
        // Word 16..: 4-block heavy vector loop (>= 40 vec ops) calling JAL 2 (inlined!) +
        //            cross-block VCO=0 / div_dp=1 propagation + non-inlined JAL to a 2-block helper.
        let mut prog = Vec::new();
        prog.push((2 << 26) | 16); // 0: J 16
        prog.push(0); // 1: NOP
        // 2..15: leaf subroutine `mtx_mul`
        for k in 0..10u32 {
            prog.push(vop(0x0D, 28 + (k & 1), 20 + (k & 3), 5 + (k & 1), 8 + (k & 3)));
        }
        prog.push(vop(0x10, 30, 28, 29, 0)); // 12: VADD (clears VCO)
        prog.push(vop(0x32, 7, 0, 30, 3)); // 13: VRCPH (sets div_dp = true)
        prog.push((31 << 21) | 8); // 14: JR $ra
        prog.push(vop(0x0F, 28, 30, 20, 0)); // 15: delay VMADH
        assert_eq!(prog.len(), 16);

        // 16..: 4-block heavy vector compute loop
        let loop_start = prog.len();
        for k in 0..10u32 {
            prog.push(vop(0x00, 10 + (k & 3), 5, 20 + (k & 3), 0));
        }
        prog.push((3 << 26) | 2); // JAL 2 (inlined inside $mloop!)
        prog.push(vop(0x2C, 6, 6, 20, 0)); // delay VXOR (does not touch r31)
        // Block 1: inherits VCO=0 and div_dp=true from inlined leaf callee
        prog.push(vop(0x31, 8, 0, 29, 3)); // VRCPL (static div_dp=true)
        for k in 0..10u32 {
            prog.push(vop(0x10, 14 + (k & 1), 28, 29, 0)); // VADD (vco_zero=true)
        }
        let beq_idx = prog.len();
        prog.push((4 << 26) | (2 << 21) | 0); // BEQ r2, r0, skip (patched)
        prog.push(vop(0x20, 12, 14, 15, 0)); // delay VLT
        // Block 2: optional fog block
        for _ in 0..6 {
            prog.push(vop(0x11, 15, 15, 14, 0)); // VSUB (vco_zero=true)
        }
        let merge_pc = prog.len();
        prog[beq_idx] = (4 << 26) | (2 << 21) | ((merge_pc - beq_idx - 1) as u32 & 0xFFFF);
        // Block 3: merge + loop back-edge to loop_start
        for _ in 0..6 {
            prog.push(vop(0x24, 16, 15, 14, 0)); // VCL (vco_zero=true)
        }
        prog.push((9 << 26) | (3 << 21) | (3 << 16) | 0xFFFF); // ADDIU r3, r3, -1
        let bne_pc = prog.len();
        let rel = (loop_start as i32) - (bne_pc as i32 + 1);
        prog.push((5 << 26) | (3 << 21) | ((rel as u16) as u32)); // BNE r3, r0, loop_start
        prog.push(vop(0x10, 5, 5, 16, 0)); // delay VADD
        prog.push(0x0000_000D); // BREAK

        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let blocks = build_blocks(&cache);
        let loop_blk = cache.jit_lut[loop_start] as usize;
        // Must detect the 4-block heavy vector loop with inlined leaf JAL!
        let (k1, _) = find_multi_loop_end(&blocks, &cache.jit_lut, loop_blk)
            .expect("expected 4-block leaf-JAL vertex loop to form $mloop");
        assert!(k1 >= loop_blk + 3);
        // Must also find the forward JR $ra return target via analyze_cfg_jr!
        let jr_targets = analyze_cfg_jr(&blocks, &cache.jit_lut);
        let leaf_blk = cache.jit_lut[2] as usize;
        assert!(
            jr_targets[leaf_blk].iter().any(|&(pc, blk)| pc >= 0 && blk > leaf_blk as i32),
            "expected analyze_cfg_jr to discover forward return target for leaf JR $ra"
        );
        // Verify valid Wasm emission
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(wasm.len() > 512);

        // Verify a JAL whose delay slot clobbers $ra is NEVER inlined!
        let clobber_delay = (9u32 << 26) | (31 << 16) | 0x10; // ADDIU $ra, $0, 0x10
        assert_eq!(
            inline_leaf_callee(&blocks, &cache.jit_lut, loop_blk, (3 << 26) | 2, clobber_delay),
            None
        );
    }

    #[test]
    fn emits_multifunction_module_with_extracted_7block_loop_cold_resume_and_lazy_helpers() {
        let mut rsp = Rsp::new();
        let lwc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let swc2 = |op: u32, base: u32, vt: u32, e: u32, off: i32| {
            (0x3A << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | ((off as u32) & 0x7F)
        };
        let vop = |funct: u32, vd: u32, vs: u32, vt: u32, e: u32| {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
        };

        let mut prog = Vec::new();
        // 36 small non-loop dispatch blocks so `blocks.len() > 32` triggers multi-function extraction
        // and outer cold ops trigger lazy internal helpers (LqvUnalign, LdWrap, SdWrap, DivCalc).
        for i in 0..34u32 {
            prog.push(lwc2(4, 1, 1, 0, i as i32 & 3)); // LQV (triggers LqvUnalign outside loop)
            prog.push(lwc2(3, 1, 2, 0, i as i32 & 3)); // LDV (triggers LdWrap outside loop)
            prog.push(swc2(3, 1, 2, 0, i as i32 & 3)); // SDV (triggers SdWrap outside loop)
            prog.push((4 << 26) | (4 << 21) | (0 << 16) | 1); // BEQ r4, r0, +1 (next block)
            prog.push(0); // delay NOP
        }
        prog.push(0); // clean separator before leaf subroutine
        // Leaf subroutine `mtx_mul` (10 vec ops + JR $ra)
        let leaf_pc = prog.len();
        for k in 0..8u32 {
            prog.push(vop(0x0D, 28 + (k & 1), 20 + (k & 3), 5 + (k & 1), 8 + (k & 3)));
        }
        prog.push(vop(0x32, 7, 0, 28, 3)); // VRCPH
        prog.push((31 << 21) | 8); // JR $ra
        prog.push(vop(0x0F, 29, 28, 20, 0)); // delay VMADH

        // 7-block lit vertex loop (>= 40 vec ops) with inlined leaf JAL, LDV/SDV/LSV/SSV/LQV/SQV,
        // VRCPL, VADD, and 3 conditional diamond stages (1 + 3*2 = 7 blocks: 0..=6)!
        let loop_pc = prog.len();
        // Block 0: load + JAL leaf
        prog.push(lwc2(4, 1, 5, 0, 0)); // LQV
        prog.push(lwc2(3, 1, 6, 0, 1)); // LDV
        prog.push(lwc2(1, 1, 7, 0, 2)); // LSV
        prog.push((3 << 26) | (leaf_pc as u32)); // JAL leaf
        prog.push(vop(0x10, 5, 5, 6, 0)); // delay VADD
        // 3 stages of (branch block -> optional skipped block) = 6 blocks? Wait:
        // Stage s: block A (6 vec ops + BEQ over block B) -> block B (4 vec ops, falls through to next stage).
        // 3 stages * 2 = 6 blocks (1..=6? No: block 0 = header, stages 0..2 = blocks 1..=5, block 6 = latch).
        for stage in 0..2usize {
            for k in 0..6u32 {
                prog.push(vop(0x00, 10 + (k & 3), 5, 20 + (k & 3), 0));
            }
            if stage == 0 {
                prog.push(vop(0x31, 8, 0, 29, 3)); // VRCPL (inline inside extracted loop!)
            }
            let beq_idx = prog.len();
            prog.push((4 << 26) | ((5 + stage as u32) << 21) | 0); // patched below
            prog.push(vop(0x10, 12, 10, 11, 0)); // delay VADD
            // Skipped block (4 vec ops)
            for k in 0..4u32 {
                prog.push(vop(0x11, 12, 12, 10 + (k & 1), 0));
            }
            let after = prog.len();
            prog[beq_idx] = (4 << 26) | ((5 + stage as u32) << 21) | ((after - beq_idx - 1) as u32 & 0xFFFF);
        }
        // Final conditional branch stage before latch (blocks 5 and 6 -> total 7 blocks: 0..=6)
        for k in 0..4u32 {
            prog.push(vop(0x00, 14, 12, 20 + (k & 3), 0));
        }
        let beq_last = prog.len();
        prog.push((4 << 26) | (7 << 21) | 0);
        prog.push(vop(0x10, 12, 14, 12, 0));
        prog.push(vop(0x10, 12, 12, 14, 0)); // block 6 (optional)
        let latch_pc = prog.len();
        prog[beq_last] = (4 << 26) | (7 << 21) | ((latch_pc - beq_last - 1) as u32 & 0xFFFF);
        // Latch block: store + loop back-edge to loop_pc
        prog.push(swc2(3, 1, 12, 0, 3)); // SDV
        prog.push(swc2(1, 1, 12, 0, 4)); // SSV
        prog.push(swc2(4, 1, 12, 0, 2)); // SQV
        prog.push((9 << 26) | (3 << 21) | (3 << 16) | 0xFFFF); // ADDIU r3, r3, -1
        let bne_pc = prog.len();
        let rel = (loop_pc as i32) - (bne_pc as i32 + 1);
        prog.push((5 << 26) | (3 << 21) | ((rel as u16) as u32)); // BNE r3, r0, loop_pc
        prog.push(vop(0x10, 5, 5, 12, 0)); // delay VADD
        prog.push(0x0000_000D); // BREAK

        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let blocks = build_blocks(&cache);
        assert!(blocks.len() > 32, "expected > 32 blocks, got {}", blocks.len());
        let loop_blk = cache.jit_lut[loop_pc] as usize;
        let (k1, _) = find_multi_loop_end(&blocks, &cache.jit_lut, loop_blk)
            .expect("expected 7-block lit vertex loop to be detected");
        assert!(k1 >= loop_blk + 6, "expected >= 7 blocks, got {}", k1 - loop_blk + 1);

        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // Parse Function (3) & Code (10) sections to verify multi-function emission
        let read_uleb = |buf: &[u8], off: &mut usize| -> u32 {
            let mut r = 0u32;
            let mut s = 0u32;
            loop {
                let b = buf[*off];
                *off += 1;
                r |= u32::from(b & 0x7F) << s;
                if (b & 0x80) == 0 {
                    return r;
                }
                s += 7;
            }
        };
        let mut off = 8usize;
        let mut fn_types = Vec::new();
        let mut fn_sizes = Vec::new();
        while off < wasm.len() {
            let id = wasm[off];
            off += 1;
            let len = read_uleb(&wasm, &mut off) as usize;
            let end = off + len;
            if id == 3 {
                let cnt = read_uleb(&wasm, &mut off) as usize;
                for _ in 0..cnt {
                    fn_types.push(read_uleb(&wasm, &mut off));
                }
            } else if id == 10 {
                let cnt = read_uleb(&wasm, &mut off) as usize;
                for _ in 0..cnt {
                    let sz = read_uleb(&wasm, &mut off) as usize;
                    fn_sizes.push(sz);
                    off += sz;
                }
            }
            off = end;
        }
        assert_eq!(fn_types.len(), fn_sizes.len());
        assert_eq!(fn_types[0], TY_RUN);
        // Call-free run() + extracted TY_LOOP function(s), zero out-of-line cold helpers or $cold_resume!
        let loop_fns = fn_types.iter().filter(|&&t| t == TY_LOOP).count();
        assert_eq!(loop_fns, 1, "expected 1 extracted TY_LOOP function, got {loop_fns}");
        assert_eq!(fn_types.len(), 2, "expected only run + extracted loop (no cold helpers), got {}", fn_types.len());
        let total_code: usize = fn_sizes.iter().sum();
        assert!(fn_sizes[0] < total_code, "run() must be smaller than total multi-function code");
        assert!(!loop_has_ext_in(&blocks, &cache.jit_lut, loop_blk, k1));
    }

    #[test]
    fn detects_polling_spin_patterns_and_direct_mid_entry_loops() {
        // Pattern 1: MFC0 r11, SP_DMA_BUSY(c6); BNE r11, r0, -2; NOP
        let p1 = Block {
            start_pc: 0x10,
            body: vec![(0x10 << 26) | (11 << 16) | (6 << 11)],
            term: Term::Branch {
                branch_pc: 0x11,
                branch_word: (5 << 26) | (11 << 21) | 0xFFFE,
                delay_word: 0,
            },
        };
        assert_eq!(detect_block_spin(&p1) & 7, 1);

        // Pattern 2: BNE r1, r0, -1; MFC0 r1, SP_DMA_BUSY(c6)
        let p2 = Block {
            start_pc: 0x20,
            body: vec![],
            term: Term::Branch {
                branch_pc: 0x20,
                branch_word: (5 << 26) | (1 << 21) | 0xFFFF,
                delay_word: (0x10 << 26) | (1 << 16) | (6 << 11),
            },
        };
        assert_eq!(detect_block_spin(&p2) & 7, 2);

        // Pattern 3: MFC0 r23, DPC_CUR(c10); BEQ r23, r19, -2; NOP
        let p3 = Block {
            start_pc: 0x30,
            body: vec![(0x10 << 26) | (23 << 16) | (10 << 11)],
            term: Term::Branch {
                branch_pc: 0x31,
                branch_word: (4 << 26) | (23 << 21) | (19 << 16) | 0xFFFE,
                delay_word: 0,
            },
        };
        assert_eq!(detect_block_spin(&p3) & 7, 3);

        // Pattern 4: MFC0 r20, DPC_STATUS(c11); ANDI r20, r20, 0x100; BNE r20, r0, -3; NOP
        let p4 = Block {
            start_pc: 0x40,
            body: vec![
                (0x10 << 26) | (20 << 16) | (11 << 11),
                (12 << 26) | (20 << 21) | (20 << 16) | 0x100,
            ],
            term: Term::Branch {
                branch_pc: 0x42,
                branch_word: (5 << 26) | (20 << 21) | 0xFFFD,
                delay_word: 0,
            },
        };
        assert_eq!(detect_block_spin(&p4) & 7, 4);

        // Pattern 5: BEQ r0, r0, -1; NOP
        let p5 = Block {
            start_pc: 0x50,
            body: vec![],
            term: Term::Branch {
                branch_pc: 0x50,
                branch_word: (4 << 26) | 0xFFFF,
                delay_word: 0,
            },
        };
        assert_eq!(detect_block_spin(&p5) & 7, 5);

        // Non-spin loop: ADDIU r1, r1, -1; BNE r1, r0, -2; NOP
        let non_spin = Block {
            start_pc: 0x60,
            body: vec![0x2421_FFFF],
            term: Term::Branch {
                branch_pc: 0x61,
                branch_word: (5 << 26) | (1 << 21) | 0xFFFE,
                delay_word: 0,
            },
        };
        assert_eq!(detect_block_spin(&non_spin), 0);

        // Multi-entry >32-block module with an external branch directly into the middle of an
        // extracted 2-block loop + $zero-base constant DMEM ops + tiny leaf JAL in run().
        let mut rsp = Rsp::new();
        let vop = |f: u32, vd: u32, vs: u32, vt: u32, e: u32| -> u32 {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | f
        };
        let mut prog = Vec::new();
        // Placeholder external jump into loop's second block (patched below)
        prog.push(0); // 0: J loop_mid (patched)
        prog.push(0); // 1: delay NOP
        // Tiny leaf subroutine (3 instrs <= 16 -> inlined in run())
        let leaf_pc = prog.len();
        prog.push((0x23 << 26) | (2 << 16) | 0x10); // LW r2, 0x10(r0)
        prog.push((31 << 21) | 8); // JR $ra
        prog.push((0x2B << 26) | (2 << 16) | 0x20); // delay SW r2, 0x20(r0)
        for i in 0..34u32 {
            if i == 0 {
                prog.push((3 << 26) | (leaf_pc as u32)); // JAL leaf (inlined in run!)
                prog.push(0);
            } else {
                prog.push((4 << 26) | (4 << 21) | 1);
                prog.push(0);
            }
        }
        let loop_k0_pc = prog.len();
        for _ in 0..4 {
            prog.push(vop(0x10, 5, 5, 6, 0));
        }
        prog.push((4 << 26) | (5 << 21) | 1); // BEQ r5, r0, +1 -> loop_mid
        prog.push(0);
        let loop_mid_pc = prog.len();
        for _ in 0..4 {
            prog.push(vop(0x00, 6, 5, 6, 0));
        }
        prog.push((9 << 26) | (3 << 21) | (3 << 16) | 0xFFFF);
        let bne_pc = prog.len();
        let rel = (loop_k0_pc as i32) - (bne_pc as i32 + 1);
        prog.push((5 << 26) | (3 << 21) | ((rel as u16) as u32));
        prog.push(0);
        prog.push(0x0000_000D);
        prog[0] = (2 << 26) | (loop_mid_pc as u32);
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let blocks = build_blocks(&cache);
        let k0 = cache.jit_lut[loop_k0_pc] as usize;
        let (k1, _) = find_multi_loop_end(&blocks, &cache.jit_lut, k0).expect("2-block loop");
        assert!(loop_has_ext_in(&blocks, &cache.jit_lut, k0, k1));
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn defers_dead_gpr_stores_pins_lsv_llv_and_extracts_dense_pipelines() {
        // 1. Delay-slot overwrite propagation: LH r2, 0(r1); JR r2; SRL r2, r2, 16
        let lh_r2 = (0x21 << 26) | (1 << 21) | (2 << 16);
        let jr_r2 = (2 << 21) | 8;
        let srl_r2 = (2 << 16) | (2 << 11) | (16 << 6) | 2;
        let lv = analyze_block_liveness(&[lh_r2], Some(srl_r2), Some(jr_r2), 0);
        assert_ne!(lv.gpr_read_later[0] & (1u32 << 2), 0);
        assert_ne!(lv.gpr_overwritten_later[0] & (1u32 << 2), 0);

        // 2. Mutable VPR pinning across even LSV / LLV / LDV / MTC2 in a self-loop
        let lsv_v5 = (0x32 << 26) | (1 << 21) | (5 << 16) | (1 << 11) | (4 << 7);
        let llv_v5 = (0x32 << 26) | (1 << 21) | (5 << 16) | (2 << 11) | (8 << 7);
        let mtc2_v5 = (0x12 << 26) | (4 << 21) | (2 << 16) | (5 << 11) | (2 << 7);
        let vadd_v5 = (0x12 << 26) | (1 << 25) | (5 << 16) | (5 << 11) | (5 << 6) | 0x10;
        let loop_blk = Block {
            start_pc: 0,
            body: vec![lsv_v5, llv_v5, mtc2_v5, vadd_v5, 0x2421_FFFF],
            term: Term::Branch {
                branch_pc: 5,
                branch_word: (5 << 26) | (1 << 21) | 0xFFFA,
                delay_word: 0,
            },
        };
        let mut lut = [-1i16; 1024];
        lut[0] = 0;
        let mut wb = WasmBuf::new(256);
        pin_loop_regs(&mut wb, &[loop_blk], &lut, 0, 0, false);
        assert!(wb.vcache_mut_find(5).is_some(), "v5 must be mutably pinned across LSV/LLV/MTC2");

        // 3. Exact k1_backs_to_k0 + Pass-2 dense straight-line vector pipeline extraction
        let mut rsp = Rsp::new();
        let vop = |f: u32, vd: u32, vs: u32, vt: u32, e: u32| -> u32 {
            (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | f
        };
        let mut prog = Vec::new();
        for _ in 0..34 {
            prog.push((4 << 26) | (4 << 21) | 1);
            prog.push(0);
        }
        // 2-block loop followed by an unrelated dense straight-line pipeline
        let loop_pc = prog.len();
        for _ in 0..4 {
            prog.push(vop(0x00, 5, 5, 6, 0));
        }
        prog.push((4 << 26) | (5 << 21) | 1);
        prog.push(0);
        for _ in 0..4 {
            prog.push(vop(0x10, 6, 5, 6, 0));
        }
        let bne_pc = prog.len();
        let rel = (loop_pc as i32) - (bne_pc as i32 + 1);
        prog.push((5 << 26) | (3 << 21) | ((rel as u16) as u32));
        prog.push(0);
        // 6 straight-line 24-instr vector blocks (= 144 instrs, 144 vec ops)
        let pipe_pc = prog.len();
        for i in 0..144u32 {
            prog.push(vop(0x0E, 10 + (i & 3), 10 + ((i + 1) & 3), 14, 8));
        }
        prog.push(0x0000_000D);
        for (i, w) in prog.iter().enumerate() {
            rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let cache = rsp.jit_active_cache();
        let blocks = build_blocks(&cache);
        let lk0 = cache.jit_lut[loop_pc] as usize;
        let (lk1, _) = find_multi_loop_end(&blocks, &cache.jit_lut, lk0).expect("2-block loop");
        assert_eq!(lk1, lk0 + 1, "k1_backs_to_k0 must stop at the 2-block loop latch");
        let mut in_any_loop = vec![false; blocks.len()];
        in_any_loop[lk0] = true;
        in_any_loop[lk1] = true;
        let pk0 = cache.jit_lut[pipe_pc] as usize;
        let pk1 = find_dense_vec_pipeline(&blocks, &cache.jit_lut, &in_any_loop, pk0)
            .expect("dense straight-line vector pipeline must be detected");
        assert!(pk1 >= pk0 + 5);
        let mut wasm = Vec::new();
        emit_wasm(&cache, &mut wasm);
        assert_eq!(&wasm[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }
}
