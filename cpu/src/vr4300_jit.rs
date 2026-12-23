//! Clean-room deterministic single-module VR4300-to-Wasm hot-loop JIT compiler (v5).
//!
//! Uniformly samples VR4300 PCs over a short profiling window (~6 frames, zero
//! overhead after profiling), selects complete closed hot loops (including
//! cross-page loops up to 2 KiB) up to `MAX_JIT_BLOCKS` across up to
//! `MAX_JIT_PAGES` (<= 64) virtual 4 KiB pages (both KSEG0 and TLB-mapped KUSEG),
//! and emits **one** compact Wasm 1.0 module containing:
//! - One exported `"run"` dispatch loop (`br_table` + `loop $self` self-loops)
//!   with permanent top-10 pinned MIPS GPRs in Wasm locals (loaded once on entry,
//!   stored once in a single unified epilogue — zero per-block flush/reload!).
//! - 2 KiB per-page `safe_store_map` byte table so stores to ANY data page inline
//!   in 2 Wasm ops with zero cross-instance calls.
//! - Compile-time `oob_mask` and zero-cost `RDP_GUARD` elision in GPU-RDP mode.
//! - In-Wasm RSP chunk refill (`e.r`) so active RSP chunks never bounce out of
//!   `run()` or spill pinned GPRs.
//! - Inline 32-bit `MULT`/`MULTU`/`DIV`/`DIVU` and pure-integer in-module IEEE-754
//!   single-precision `MUL.S`/`ADD.S`/`SUB.S`/`C.cond.S`/`ABS.S`/`NEG.S`/`MOV.S`
//!   (ZERO host floating point per `LLP 0001#d1`!).
//! - 100% bit-exact cycle accounting, delay slots, branch-likely annulment,
//!   idle-loop detection, KUSEG TLB validity (`tlb_mask: u64`), dirty-page
//!   tracking, self-modifying code invalidation, and `RDP_GUARD` barriers.

use crate::fpu::{Fpu, FCSR_C};
use crate::idle;
use crate::pages::decode_vr4300;
use std::collections::{HashMap, HashSet};

/// Maximum distinct 4 KiB virtual pages referenced by one compiled module (`<= 64` so
/// KUSEG TLB validity fits in a single `u64` `tlb_mask`).
pub const MAX_JIT_PAGES: usize = 64;

/// Maximum hot basic blocks compiled into one L1i-resident Wasm module (`<= 64` blocks = ~20-35 KB).
const MAX_JIT_BLOCKS: usize = 64;

/// Number of basic blocks per Wasm chunk function (`2^CHUNK_SHIFT` = 64 blocks).
const CHUNK_SHIFT: usize = 6;
const CHUNK_BLOCKS: usize = 1 << CHUNK_SHIFT;

/// Maximum straight-line body instructions per block.
const MAX_BLOCK_BODY: usize = 32;

/// Number of hottest MIPS GPRs pinned permanently in Wasm `i64` locals across `run()`.
const PIN_SLOTS: usize = 10;

/// Direct-mapped virtual-PC -> packed `(is_loop_hdr << 31) | (page_idx << 10) | blk_idx` LUT.
pub const LUT_SIZE: usize = 8192;
pub const LUT_MASK: usize = LUT_SIZE - 1;

/// Per-page safe-store byte table size (covers up to 8 MiB RDRAM = 2048 4 KiB pages).
pub const SAFE_MAP_PAGES: usize = 2048;

/// Profiling hash table size (distinct sampled PCs).
const PROF_PC_TABLE_SIZE: usize = 4096;

/// Number of frames to uniformly sample PCs before compiling a hot-loop module.
const PROFILE_FRAMES: u32 = 6;

/// Shared context struct passed to compiled Wasm functions via linear memory.
/// Never serialized into snapshots or checkpoints.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuJitCtx {
    pub pc: u64,
    pub next_pc: u64,
    pub prev_pc: u64,
    pub hi: u64,
    pub lo: u64,
    pub skip_idle_pc: u64,
    pub machine: u32,
    pub rdp_c_lo: u32,
    pub rdp_c_len: u32,
    pub rdp_z_lo: u32,
    pub rdp_z_len: u32,
    pub stop_on_back: u32,
    pub in_delay: u32,
    pub self_mod: u32,
    pub fpu_flags: u32,
    pub exit_reason: u32,
}

impl Default for CpuJitCtx {
    fn default() -> Self {
        Self {
            pc: 0,
            next_pc: 0,
            prev_pc: 0,
            hi: 0,
            lo: 0,
            skip_idle_pc: u64::MAX,
            machine: 0,
            rdp_c_lo: 0,
            rdp_c_len: 0,
            rdp_z_lo: 0,
            rdp_z_len: 0,
            stop_on_back: 0,
            in_delay: 0,
            self_mod: 0,
            fpu_flags: 0,
            exit_reason: 0,
        }
    }
}

impl CpuJitCtx {
    pub const OFF_PC: u32 = core::mem::offset_of!(Self, pc) as u32;
    pub const OFF_NEXT_PC: u32 = core::mem::offset_of!(Self, next_pc) as u32;
    pub const OFF_PREV_PC: u32 = core::mem::offset_of!(Self, prev_pc) as u32;
    pub const OFF_HI: u32 = core::mem::offset_of!(Self, hi) as u32;
    pub const OFF_LO: u32 = core::mem::offset_of!(Self, lo) as u32;
    pub const OFF_SKIP_IDLE_PC: u32 = core::mem::offset_of!(Self, skip_idle_pc) as u32;
    pub const OFF_MACHINE: u32 = core::mem::offset_of!(Self, machine) as u32;
    pub const OFF_RDP_C_LO: u32 = core::mem::offset_of!(Self, rdp_c_lo) as u32;
    pub const OFF_RDP_C_LEN: u32 = core::mem::offset_of!(Self, rdp_c_len) as u32;
    pub const OFF_RDP_Z_LO: u32 = core::mem::offset_of!(Self, rdp_z_lo) as u32;
    pub const OFF_RDP_Z_LEN: u32 = core::mem::offset_of!(Self, rdp_z_len) as u32;
    pub const OFF_STOP_ON_BACK: u32 = core::mem::offset_of!(Self, stop_on_back) as u32;
    pub const OFF_IN_DELAY: u32 = core::mem::offset_of!(Self, in_delay) as u32;
    pub const OFF_SELF_MOD: u32 = core::mem::offset_of!(Self, self_mod) as u32;
    pub const OFF_FPU_FLAGS: u32 = core::mem::offset_of!(Self, fpu_flags) as u32;
    pub const OFF_EXIT_REASON: u32 = core::mem::offset_of!(Self, exit_reason) as u32;
}

/// One 4 KiB virtual code page referenced by the compiled hot-loop module.
#[derive(Clone, Copy, Debug)]
pub struct JitPageMeta {
    pub vpage: u64,
    pub ppage: usize,
    pub is_kuseg: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct ProfPcSlot {
    vpc: u64,
    ppage: usize,
    hits: u32,
}

#[derive(Clone, Debug)]
struct PendingPlan {
    fpu_fr: bool,
    has_rdp_guard: bool,
    oob_mask: u64,
    pages: Vec<JitPageMeta>,
    block_vpcs: Vec<u64>,
}

/// Transient VR4300 JIT profiler + active module state on `Machine`.
/// Never serialized into snapshots or checkpoints.
pub struct Vr4300Jit {
    pub collecting: bool,
    prof_frames_left: u32,
    prof_total: u32,
    prof_tick: u32,
    prof_slots: Box<[ProfPcSlot; PROF_PC_TABLE_SIZE]>,
    pub pending_hash: u64,
    pending_plan: Option<PendingPlan>,
    /// Active attached Wasm `__indirect_function_table` index (`0` = none).
    pub fn_idx: u32,
    pub active_hash: u64,
    pub active_fpu_fr: bool,
    pub active_has_rdp_guard: bool,
    pub rdp_guard_seen: bool,
    pub active_pages: Vec<JitPageMeta>,
    pub jit_traps: Vec<(usize, usize)>,
    pub dirty_check_epoch: u32,
    /// Per-page safe-store byte table (`1` = safe inline store: already dirty, not code_clean,
    /// not in `active_pages`, not overlapping `rdp_guard`).
    pub safe_store_map: Box<[u8; SAFE_MAP_PAGES]>,
    pub safe_map_key: (u32, usize, usize, usize, usize, usize, usize),
    /// Cached bitmask of active pages NOT overlapping active RDP_GUARD buffers.
    pub rdp_page_mask: u64,
    pub rdp_mask_key: (usize, usize, usize, usize),
    pub tlb_mask: u64,
    pub tlb_mask_gen: u32,
    /// Transient in-Wasm RSP chunk refill state (valid strictly during one `jit_fn` call).
    pub rsp_cache_ptr: usize,
    pub rsp_rem_cap: u32,
    pub rsp_total_done: u32,
    pub rsp_debt: u32,
    pub rsp_ran: u32,
    pub rsp_chunk_rem: u32,
    /// Direct-mapped virtual-PC lookup table: low 32 bits = `vpc as u32`
    /// (`0xFFFF_FFFF` = empty), high 32 bits = `(is_loop_hdr << 31) | (page_idx << 10) | blk_idx`.
    pub lut: Box<[u64; LUT_SIZE]>,
    pub buf: Vec<u8>,
    pub hits: u32,
    pub misses: u32,
    pub recompiles: u32,
    pub jit_steps: u64,
    pub active_blocks: u32,
    pub exit_counts: [u32; 8],
    pub ctx: CpuJitCtx,
}

impl Default for Vr4300Jit {
    fn default() -> Self {
        Self::new()
    }
}

impl Vr4300Jit {
    pub fn new() -> Self {
        Self {
            collecting: true,
            prof_frames_left: PROFILE_FRAMES,
            prof_total: 0,
            prof_tick: 0,
            prof_slots: Box::new([ProfPcSlot::default(); PROF_PC_TABLE_SIZE]),
            pending_hash: 0,
            pending_plan: None,
            fn_idx: 0,
            active_hash: 0,
            active_fpu_fr: true,
            active_has_rdp_guard: false,
            rdp_guard_seen: false,
            active_pages: Vec::new(),
            jit_traps: Vec::new(),
            dirty_check_epoch: 0,
            safe_store_map: Box::new([0u8; SAFE_MAP_PAGES]),
            safe_map_key: (u32::MAX, usize::MAX, 0, 0, 0, 0, 0),
            rdp_page_mask: u64::MAX,
            rdp_mask_key: (usize::MAX, 0, 0, 0),
            tlb_mask: 0,
            tlb_mask_gen: u32::MAX,
            rsp_cache_ptr: 0,
            rsp_rem_cap: 0,
            rsp_total_done: 0,
            rsp_debt: 0,
            rsp_ran: 0,
            rsp_chunk_rem: 0,
            lut: Box::new([0xFFFF_FFFFu64; LUT_SIZE]),
            buf: Vec::new(),
            hits: 0,
            misses: 0,
            recompiles: 0,
            jit_steps: 0,
            active_blocks: 0,
            exit_counts: [0; 8],
            ctx: CpuJitCtx::default(),
        }
    }

    pub fn invalidate(&mut self) {
        self.fn_idx = 0;
        self.active_hash = 0;
        self.active_pages.clear();
        self.pending_hash = 0;
        self.pending_plan = None;
        self.lut.fill(0xFFFF_FFFFu64);
        self.tlb_mask = 0;
        self.tlb_mask_gen = u32::MAX;
        self.safe_store_map.fill(0);
        self.safe_map_key = (u32::MAX, usize::MAX, 0, 0, 0, 0, 0);
        self.rdp_page_mask = u64::MAX;
        self.rdp_mask_key = (usize::MAX, 0, 0, 0);
        self.hits = 0;
        self.misses = 0;
        self.active_blocks = 0;
        self.reset_profiler();
    }

    /// True if any active or pending JIT code page overlaps `changed_mask`.
    #[inline]
    pub fn overlaps_mask(&self, changed_mask: &[u64; crate::pages::MAX_DIRTY_WORDS]) -> bool {
        for ap in &self.active_pages {
            let pg = ap.ppage >> 12;
            let wi = pg >> 6;
            if wi < changed_mask.len() && (changed_mask[wi] & (1u64 << (pg & 63))) != 0 {
                return true;
            }
        }
        if let Some(plan) = &self.pending_plan {
            for ap in &plan.pages {
                let pg = ap.ppage >> 12;
                let wi = pg >> 6;
                if wi < changed_mask.len() && (changed_mask[wi] & (1u64 << (pg & 63))) != 0 {
                    return true;
                }
            }
        }
        false
    }

    /// Refresh transient derived caches after a delta snapshot restore that preserved code pages.
    #[inline]
    pub fn on_delta_restore(&mut self) {
        // An earlier write may still need validation even if the restore touched
        // only unrelated data. Only check_pages_clean can acknowledge that epoch.
        self.tlb_mask = 0;
        self.tlb_mask_gen = u32::MAX;
        self.safe_store_map.fill(0);
        self.safe_map_key = (u32::MAX, usize::MAX, 0, 0, 0, 0, 0);
        self.rdp_page_mask = u64::MAX;
        self.rdp_mask_key = (usize::MAX, 0, 0, 0);
    }

    pub fn reset_profiler(&mut self) {
        self.collecting = true;
        self.prof_frames_left = PROFILE_FRAMES;
        self.prof_total = 0;
        self.prof_tick = 0;
        for s in self.prof_slots.iter_mut() {
            s.vpc = 0;
            s.ppage = 0;
            s.hits = 0;
        }
    }

    /// Ensure `safe_store_map` is synchronized with `dirty.safe_store_gen()` and `rdp_guard`.
    #[inline]
    pub fn sync_safe_store_map(
        &mut self,
        safe_gen: u32,
        c_lo: usize,
        c_len: usize,
        z_lo: usize,
        z_len: usize,
        ai_lo: usize,
        ai_len: usize,
    ) {
        let key = (safe_gen, c_lo, c_len, z_lo, z_len, ai_lo, ai_len);
        if key != self.safe_map_key {
            self.safe_store_map.fill(0);
            self.safe_map_key = key;
        }
    }

    /// Uniformly sample PC `(vpc, ppage)` across all `PROFILE_FRAMES`.
    #[inline]
    pub fn sample_pc(&mut self, vpc: u64, ppage: usize) {
        if !self.collecting {
            return;
        }
        self.prof_tick = self.prof_tick.wrapping_add(1);
        let h = (((vpc >> 2) ^ (vpc >> 13)) as usize) & (PROF_PC_TABLE_SIZE - 1);
        for probe in 0..8 {
            let slot = &mut self.prof_slots[(h + probe) & (PROF_PC_TABLE_SIZE - 1)];
            if slot.hits == 0 {
                slot.vpc = vpc;
                slot.ppage = ppage;
                slot.hits = 1;
                break;
            } else if slot.vpc == vpc && slot.ppage == ppage {
                slot.hits = slot.hits.saturating_add(1);
                break;
            }
        }
        self.prof_total = self.prof_total.saturating_add(1);
    }

    /// Fast O(1) LUT probe for a canonical 32-bit virtual PC.
    /// Returns `Some(packed_target)` where `page = (t >> 10) & 63`, `blk = t & 1023`.
    #[inline(always)]
    pub fn lookup_vpc(&self, vpc: u64) -> Option<u32> {
        let lo = vpc as u32;
        if lo as i32 as i64 as u64 != vpc {
            return None;
        }
        let slot = (((lo >> 2) ^ (lo >> 13)) as usize) & LUT_MASK;
        let entry = self.lut[slot];
        if (entry as u32) == lo {
            Some(((entry >> 32) as u32) & 0x7FFF_FFFF)
        } else {
            None
        }
    }

    /// Fast O(1) check whether `vpc` is a compiled hot loop header (bit 63 set in LUT entry).
    #[inline(always)]
    pub fn is_loop_header(&self, vpc: u64) -> bool {
        let lo = vpc as u32;
        let slot = (((lo >> 2) ^ (lo >> 13)) as usize) & LUT_MASK;
        let entry = self.lut[slot];
        (entry as u32) == lo && (entry >> 63) != 0 && lo as i32 as i64 as u64 == vpc
    }

    /// Cached bitmask of active pages safe from active RDP_GUARD framebuffer overlap.
    #[cfg(target_arch = "wasm32")]
    #[inline]
    pub fn rdp_safe_mask(&mut self, c_lo: usize, c_len: usize, z_lo: usize, z_len: usize) -> u64 {
        let key = (c_lo, c_len, z_lo, z_len);
        if key == self.rdp_mask_key {
            return self.rdp_page_mask;
        }
        let c_end = c_lo + c_len;
        let z_end = z_lo + z_len;
        let mut mask = u64::MAX;
        for (i, ap) in self.active_pages.iter().enumerate() {
            let pp = ap.ppage;
            if (pp < c_end && c_lo < pp + 4096) || (z_len != 0 && pp < z_end && z_lo < pp + 4096) {
                mask &= !(1u64 << i);
            }
        }
        self.rdp_mask_key = key;
        self.rdp_page_mask = mask;
        mask
    }

    /// Called once per frame at frame start (`rdp_begin_frame` / `run_frame`).
    /// Returns the updated `collecting` flag so `Machine` can mirror it cheaply.
    pub fn on_frame_begin(&mut self, ram: &[u8], fpu_fr: bool, rdp_guard_now: bool) -> bool {
        if rdp_guard_now {
            self.rdp_guard_seen = true;
        }
        if !self.collecting
            && self.pending_hash == 0
            && self.fn_idx != 0
            && self.recompiles < 10
            && self.misses >= 12_000
            && self.misses > self.hits.saturating_mul(3)
        {
            self.hits = 0;
            self.misses = 0;
            self.reset_profiler();
            return self.collecting;
        }
        if !self.collecting {
            return false;
        }
        if self.prof_frames_left > 0 {
            self.prof_frames_left -= 1;
            if self.prof_frames_left > 0 {
                return true;
            }
        }
        if self.prof_total < 200 {
            self.prof_frames_left = 2;
            return true;
        }
        self.collecting = false;
        let Some(plan) = select_hot_blocks(
            ram,
            &self.prof_slots[..],
            fpu_fr,
            self.rdp_guard_seen,
        ) else {
            return false;
        };
        let hash = hash_plan(ram, &plan);
        if hash == self.active_hash && self.fn_idx != 0 {
            self.hits = 0;
            self.misses = 0;
            return false;
        }
        self.pending_plan = Some(plan);
        self.pending_hash = hash;
        false
    }

    pub fn emit_pending(&mut self, ram: &[u8]) -> usize {
        let Some(plan) = &self.pending_plan else {
            self.buf.clear();
            return 0;
        };
        let mut tmp_lut = [0xFFFF_FFFFu64; LUT_SIZE];
        if !emit_module_for_plan(ram, plan, &mut tmp_lut, &mut self.buf) {
            self.buf.clear();
            self.pending_hash = 0;
            self.pending_plan = None;
            return 0;
        }
        self.buf.len()
    }

    pub(crate) fn attach(
        &mut self,
        table_idx: u32,
        ram: &[u8],
        dirty: &crate::pages::DirtyPages,
        icache: &mut crate::pages::ICache,
    ) -> bool {
        if table_idx == 0 || self.pending_hash == 0 {
            return false;
        }
        let Some(plan) = self.pending_plan.take() else {
            return false;
        };
        let cur_hash = hash_plan(ram, &plan);
        if cur_hash != self.pending_hash {
            self.pending_hash = 0;
            self.reset_profiler();
            return false;
        }
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let (blocks, vpc_to_target) = build_selected_blocks(ram, &plan);
        fill_lut(&vpc_to_target, &mut lut);
        let ensure_pgs: Vec<usize> = plan.pages.iter().map(|p| p.ppage >> 12).collect();
        let mut traps: Vec<(usize, usize)> = Vec::new();
        for (&vpc, &target) in &vpc_to_target {
            if (target & 0x8000_0000) != 0 {
                let pi = ((target >> 10) & 63) as usize;
                let pg = plan.pages[pi].ppage >> 12;
                let wi = ((vpc as usize) >> 2) & 1023;
                traps.push((pg, wi));
            }
        }
        traps.sort_unstable();
        traps.dedup();
        icache.set_jit_traps(&ensure_pgs, traps, &mut self.jit_traps, ram, dirty);
        *self.lut = lut;
        self.active_pages = plan.pages;
        self.active_blocks = blocks.len() as u32;
        self.active_fpu_fr = plan.fpu_fr;
        self.active_has_rdp_guard = plan.has_rdp_guard;
        self.active_hash = self.pending_hash;
        self.pending_hash = 0;
        self.fn_idx = table_idx;
        self.dirty_check_epoch = dirty.code_epoch();
        self.safe_store_map.fill(0);
        self.safe_map_key = (u32::MAX, usize::MAX, 0, 0, 0, 0, 0);
        self.rdp_mask_key = (usize::MAX, 0, 0, 0);
        self.tlb_mask_gen = u32::MAX;
        self.hits = 0;
        self.misses = 0;
        self.recompiles = self.recompiles.saturating_add(1);
        true
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn check_pages_clean(&mut self, dirty: &crate::pages::DirtyPages) -> bool {
        let ep = dirty.code_epoch();
        if ep == self.dirty_check_epoch {
            return true;
        }
        for p in &self.active_pages {
            if !dirty.is_code_clean(p.ppage >> 12) {
                self.invalidate();
                return false;
            }
        }
        self.dirty_check_epoch = ep;
        true
    }

    #[inline]
    pub fn refresh_tlb_mask(&mut self, tlb: Option<&crate::tlb::Tlb>) -> u64 {
        let Some(tlb) = tlb else {
            let mut m = 0u64;
            for (i, p) in self.active_pages.iter().enumerate() {
                if !p.is_kuseg {
                    m |= 1u64 << i;
                }
            }
            self.tlb_mask = m;
            return m;
        };
        let gen = tlb.cache_gen();
        if gen == self.tlb_mask_gen {
            return self.tlb_mask;
        }
        let mut mask = 0u64;
        for (i, p) in self.active_pages.iter().enumerate() {
            if !p.is_kuseg {
                mask |= 1u64 << i;
            } else if tlb.translate(p.vpage, false) == Ok(p.ppage as u32) {
                mask |= 1u64 << i;
            }
        }
        self.tlb_mask = mask;
        self.tlb_mask_gen = gen;
        mask
    }
}

#[inline]
fn fnv64_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

#[inline]
fn fnv64_bytes(mut h: u64, bytes: &[u8]) -> u64 {
    for chunk in bytes.chunks_exact(8) {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        h = fnv64_u64(h, v);
    }
    h
}

fn hash_plan(ram: &[u8], plan: &PendingPlan) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325
        ^ u64::from(plan.fpu_fr)
        ^ (u64::from(plan.has_rdp_guard) << 1);
    h = fnv64_u64(h, plan.oob_mask);
    for p in &plan.pages {
        if p.ppage + 4096 > ram.len() {
            return 0;
        }
        h = fnv64_u64(h, p.vpage);
        h = fnv64_u64(h, p.ppage as u64);
        h = fnv64_bytes(h, &ram[p.ppage..p.ppage + 4096]);
    }
    for &vpc in &plan.block_vpcs {
        h = fnv64_u64(h, vpc);
    }
    if h == 0 { 1 } else { h }
}

// ---------------------------------------------------------------------------
// Instruction classification & hot-loop basic block selection
// ---------------------------------------------------------------------------

#[inline]
fn is_branch_tag(tag: u8) -> bool {
    matches!(tag, 62..=75)
}

#[inline]
fn is_supported_body_tag(tag: u8) -> bool {
    matches!(tag, 0..=49 | 52..=61 | 76..=80)
}

#[inline]
fn is_impure_tag(tag: u8) -> bool {
    matches!(tag, 2 | 22 | 23 | 26..=32 | 41..=43 | 75..=80)
}

/// True iff `blk` is a 1-block backward self-loop that `idle::try_fold_idle_loop` could
/// actually fold (pure non-trapping ALU/load body + delay slot, `back <= MAX_BACK_BYTES`,
/// non-linking integer branch/jump back to `start_vpc`). Multi-block loops, loops with
/// stores/FPU/muldiv/COP0, or loops `> 8` instructions can NEVER be folded by `idle.rs`.
#[inline]
fn is_block_idle_foldable(blk: &HotBlock) -> bool {
    let BlockTerm::Branch { br_vpc, br, delay } = blk.term else {
        return false;
    };
    let Some(tgt) = static_branch_target(br_vpc, br) else {
        return false;
    };
    if tgt != blk.start_vpc {
        return false;
    }
    let back = br_vpc.wrapping_add(4).wrapping_sub(tgt);
    if back.wrapping_sub(4) > idle::MAX_BACK_BYTES - 4 {
        return false;
    }
    if !matches!(br.tag, 62 | 63 | 66 | 68..=73) && !(br.tag == 74 && (br.c & 16) == 0) {
        return false;
    }
    // `idle::is_pure_body_op` rejects all stores, FPU, mul/div, trapping ADD/SUB, COP0, LWL/LWR.
    let pure_idle_tag = |t: u8| !matches!(t, 2 | 22 | 23 | 26..=32 | 38..=43 | 50 | 51 | 75..=80);
    pure_idle_tag(delay.tag) && blk.body.iter().all(|ins| pure_idle_tag(ins.tag))
}

#[derive(Clone, Copy, Debug)]
struct DecodedInsn {
    raw: u64,
    tag: u8,
    a: u8,
    b: u8,
    c: u8,
    imm: u32,
}

impl DecodedInsn {
    #[inline]
    fn from_word(word: u32) -> Self {
        let raw = decode_vr4300(word);
        let lo = raw as u32;
        let tag = (lo & 0xFF) as u8;
        let mut imm = (raw >> 32) as u32;
        if matches!(tag, 1 | 2 | 18..=30) {
            imm = imm.wrapping_sub(0x8000_0000);
        }
        Self {
            raw,
            tag,
            a: ((lo >> 8) & 31) as u8,
            b: ((lo >> 16) & 31) as u8,
            c: ((lo >> 24) & 31) as u8,
            imm,
        }
    }
}

#[derive(Clone, Debug)]
enum BlockTerm {
    Fallthrough { next_vpc: u64 },
    Branch { br_vpc: u64, br: DecodedInsn, delay: DecodedInsn },
    Bail { exit_vpc: u64 },
}

#[derive(Clone, Debug)]
struct HotBlock {
    page_idx: usize,
    start_vpc: u64,
    end_vpc: u64,
    body: Vec<DecodedInsn>,
    term: BlockTerm,
}

impl HotBlock {
    fn max_steps(&self) -> usize {
        match self.term {
            BlockTerm::Fallthrough { .. } => self.body.len(),
            BlockTerm::Branch { .. } => self.body.len() + 2,
            BlockTerm::Bail { .. } => self.body.len(),
        }
    }
}

fn static_branch_target(br_vpc: u64, br: DecodedInsn) -> Option<u64> {
    let delay = br_vpc.wrapping_add(4);
    match br.tag {
        64 | 66 => Some((delay & !0x0FFF_FFFF) | u64::from(br.imm)),
        62 | 63 | 68..=75 => Some(delay.wrapping_add(br.imm as i32 as i64 as u64)),
        _ => None,
    }
}

fn discover_all_blocks(ram: &[u8], pages: &[JitPageMeta]) -> Vec<HotBlock> {
    let mut page_words: Vec<Vec<DecodedInsn>> = Vec::with_capacity(pages.len());
    let mut page_by_vpage: HashMap<u64, usize> = HashMap::with_capacity(pages.len() * 2);
    for (pi, p) in pages.iter().enumerate() {
        page_by_vpage.insert(p.vpage, pi);
        let mut insns = Vec::with_capacity(1024);
        let slice = &ram[p.ppage..p.ppage + 4096];
        for i in 0..1024 {
            let b = &slice[i * 4..i * 4 + 4];
            insns.push(DecodedInsn::from_word(u32::from_be_bytes([b[0], b[1], b[2], b[3]])));
        }
        page_words.push(insns);
    }

    let mut leaders: Vec<[bool; 1024]> = vec![[false; 1024]; pages.len()];
    for (pi, p) in pages.iter().enumerate() {
        leaders[pi][0] = true;
        let insns = &page_words[pi];
        for i in 0..1024 {
            let ins = insns[i];
            if is_branch_tag(ins.tag) {
                let br_vpc = p.vpage.wrapping_add((i as u64) * 4);
                if let Some(tgt) = static_branch_target(br_vpc, ins) {
                    if let Some(&dst_pi) = page_by_vpage.get(&(tgt & !0xFFF)) {
                        leaders[dst_pi][((tgt as usize) >> 2) & 1023] = true;
                    }
                }
                if i + 2 < 1024 {
                    leaders[pi][i + 2] = true;
                }
            } else if !is_supported_body_tag(ins.tag) && i + 1 < 1024 {
                leaders[pi][i + 1] = true;
            }
        }
    }

    let mut out = Vec::with_capacity(pages.len() * 80);
    for (pi, p) in pages.iter().enumerate() {
        let insns = &page_words[pi];
        let lds = &leaders[pi];
        for start in 0..1024 {
            if !lds[start] {
                continue;
            }
            let first = insns[start];
            if is_branch_tag(first.tag) {
                if start == 1023 {
                    continue;
                }
            } else if !is_supported_body_tag(first.tag) {
                continue;
            }

            let mut body = Vec::with_capacity(12);
            let mut cur = start;
            let term = loop {
                if cur >= 1024 {
                    break BlockTerm::Fallthrough {
                        next_vpc: p.vpage.wrapping_add(4096),
                    };
                }
                if cur > start && lds[cur] {
                    break BlockTerm::Fallthrough {
                        next_vpc: p.vpage.wrapping_add((cur as u64) * 4),
                    };
                }
                if body.len() >= MAX_BLOCK_BODY {
                    break BlockTerm::Fallthrough {
                        next_vpc: p.vpage.wrapping_add((cur as u64) * 4),
                    };
                }
                let ins = insns[cur];
                if is_branch_tag(ins.tag) {
                    if cur == 1023 {
                        break BlockTerm::Bail {
                            exit_vpc: p.vpage.wrapping_add((cur as u64) * 4),
                        };
                    }
                    let delay = insns[cur + 1];
                    if is_branch_tag(delay.tag) || !is_supported_body_tag(delay.tag) {
                        break BlockTerm::Bail {
                            exit_vpc: p.vpage.wrapping_add((cur as u64) * 4),
                        };
                    }
                    break BlockTerm::Branch {
                        br_vpc: p.vpage.wrapping_add((cur as u64) * 4),
                        br: ins,
                        delay,
                    };
                }
                if !is_supported_body_tag(ins.tag) {
                    break BlockTerm::Bail {
                        exit_vpc: p.vpage.wrapping_add((cur as u64) * 4),
                    };
                }
                body.push(ins);
                cur += 1;
            };
            if body.is_empty() && matches!(term, BlockTerm::Bail { .. }) {
                continue;
            }
            let start_vpc = p.vpage.wrapping_add((start as u64) * 4);
            let end_vpc = start_vpc.wrapping_add(
                (match term {
                    BlockTerm::Fallthrough { .. } | BlockTerm::Bail { .. } => body.len(),
                    BlockTerm::Branch { .. } => body.len() + 2,
                } as u64)
                    * 4,
            );
            out.push(HotBlock {
                page_idx: pi,
                start_vpc,
                end_vpc,
                body,
                term,
            });
        }
    }
    out
}

fn select_hot_blocks(
    ram: &[u8],
    samples: &[ProfPcSlot],
    fpu_fr: bool,
    has_rdp_guard: bool,
) -> Option<PendingPlan> {
    let mut page_hits: HashMap<(u64, usize), u32> = HashMap::new();
    for s in samples {
        if s.hits > 0 && s.ppage + 4096 <= ram.len() {
            let vp = s.vpc & !0xFFF;
            *page_hits.entry((vp, s.ppage)).or_insert(0) += s.hits;
        }
    }
    let mut ranked_pages: Vec<(u32, u64, usize)> = page_hits
        .into_iter()
        .map(|((vp, pp), h)| (h, vp, pp))
        .collect();
    if ranked_pages.is_empty() {
        return None;
    }
    ranked_pages.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked_pages.truncate(MAX_JIT_PAGES);
    ranked_pages.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
    ranked_pages.dedup_by(|a, b| a.1 == b.1);

    let cand_pages: Vec<JitPageMeta> = ranked_pages
        .into_iter()
        .map(|(_, vpage, ppage)| JitPageMeta {
            vpage,
            ppage,
            is_kuseg: vpage.wrapping_sub(0xFFFF_FFFF_8000_0000) >= 0x4000_0000,
        })
        .collect();

    let all_blocks = discover_all_blocks(ram, &cand_pages);
    if all_blocks.is_empty() {
        return None;
    }

    let mut blk_weights = vec![0u64; all_blocks.len()];
    let mut page_blks: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, b) in all_blocks.iter().enumerate() {
        page_blks.entry(b.start_vpc & !0xFFF).or_default().push(i);
    }
    for s in samples {
        if s.hits == 0 {
            continue;
        }
        let vp = s.vpc & !0xFFF;
        if let Some(list) = page_blks.get(&vp) {
            let pos = list.partition_point(|&idx| all_blocks[idx].start_vpc <= s.vpc);
            if pos > 0 {
                let idx = list[pos - 1];
                if s.vpc < all_blocks[idx].end_vpc {
                    blk_weights[idx] += u64::from(s.hits) * 16;
                }
            }
        }
    }

    // Never select blocks ending in `BlockTerm::Bail` (unsupported opcodes like CACHE/MTC0/TLBWR)
    // or containing calls/indirect jumps inside an inner loop (which cause ping-pong exits & L1i thrash!).
    let is_clean_loop_blk = |idx: usize| match all_blocks[idx].term {
        BlockTerm::Bail { .. } => false,
        BlockTerm::Branch { br, .. } => !matches!(br.tag, 64 | 65 | 67),
        BlockTerm::Fallthrough { .. } => true,
    };
    let total_weight: u64 = blk_weights.iter().copied().sum();
    let min_loop_w = (total_weight / 100).max(16); // >= 1% of sampled execution!
    // Select ONLY complete, closed, clean, high-weight inner loops (`<= 1 KiB`, `<= 20` blocks)
    // so the compiled module stays tiny (< 30 KB -> L1i-resident alongside ram_burst & RSP JIT!).
    let mut loop_spans: Vec<(u64, u64, u64)> = Vec::new();
    for b in &all_blocks {
        if let BlockTerm::Branch { br_vpc, br, .. } = b.term {
            if let Some(dst) = static_branch_target(br_vpc, br) {
                if dst <= br_vpc && br_vpc - dst <= 1024 {
                    let vp0 = dst & !0xFFF;
                    let vp1 = br_vpc & !0xFFF;
                    let mut span_w = 0u64;
                    let mut span_cnt = 0usize;
                    let mut clean = true;
                    let mut pages_ok = page_blks.contains_key(&vp0);
                    if vp1 != vp0 {
                        pages_ok &= page_blks.contains_key(&vp1);
                    }
                    if pages_ok {
                        for vp in [vp0, vp1] {
                            if let Some(list) = page_blks.get(&vp) {
                                for &idx in list {
                                    let sv = all_blocks[idx].start_vpc;
                                    if sv >= dst && sv <= br_vpc + 4 {
                                        if !is_clean_loop_blk(idx) {
                                            clean = false;
                                        }
                                        span_w += blk_weights[idx];
                                        span_cnt += 1;
                                    }
                                }
                            }
                            if vp1 == vp0 {
                                break;
                            }
                        }
                        if clean && span_w >= min_loop_w && span_cnt > 0 && span_cnt <= 20 {
                            loop_spans.push((span_w, dst, br_vpc + 4));
                        }
                    }
                }
            }
        }
    }
    loop_spans.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen_set: HashSet<usize> = HashSet::new();
    let mut chosen_list: Vec<usize> = Vec::with_capacity(MAX_JIT_BLOCKS);
    for &(_w, dst, end_v) in &loop_spans {
        if chosen_list.len() >= MAX_JIT_BLOCKS {
            break;
        }
        let vp0 = dst & !0xFFF;
        let vp1 = end_v & !0xFFF;
        let mut to_add = Vec::new();
        for vp in [vp0, vp1] {
            if let Some(list) = page_blks.get(&vp) {
                for &idx in list {
                    let sv = all_blocks[idx].start_vpc;
                    if sv >= dst && sv <= end_v && !chosen_set.contains(&idx) {
                        to_add.push(idx);
                    }
                }
            }
            if vp1 == vp0 {
                break;
            }
        }
        if chosen_list.len() + to_add.len() <= MAX_JIT_BLOCKS {
            for idx in to_add {
                chosen_set.insert(idx);
                chosen_list.push(idx);
            }
        }
    }
    if chosen_list.is_empty() {
        return None;
    }

    let mut used_page = vec![false; cand_pages.len()];
    for &bi in &chosen_list {
        used_page[all_blocks[bi].page_idx] = true;
    }
    let pages: Vec<JitPageMeta> = cand_pages
        .into_iter()
        .enumerate()
        .filter(|&(pi, _)| used_page[pi])
        .map(|(_, p)| p)
        .collect();

    let mut block_vpcs: Vec<u64> = chosen_list
        .into_iter()
        .map(|bi| all_blocks[bi].start_vpc)
        .collect();
    block_vpcs.sort_unstable();
    block_vpcs.dedup();

    Some(PendingPlan {
        fpu_fr,
        has_rdp_guard,
        oob_mask: !(ram.len() as u64 - 1),
        pages,
        block_vpcs,
    })
}

fn build_selected_blocks(ram: &[u8], plan: &PendingPlan) -> (Vec<HotBlock>, HashMap<u64, u32>) {
    let all = discover_all_blocks(ram, &plan.pages);
    let mut by_vpc: HashMap<u64, HotBlock> = HashMap::with_capacity(all.len() * 2);
    for b in all {
        by_vpc.insert(b.start_vpc, b);
    }
    let mut selected = Vec::with_capacity(plan.block_vpcs.len());
    let mut vpc_to_target = HashMap::with_capacity(plan.block_vpcs.len() * 2);
    for &vpc in &plan.block_vpcs {
        if let Some(b) = by_vpc.remove(&vpc) {
            let bid = selected.len();
            let min_steps = (b.max_steps().min(255)) as u32;
            let packed = (min_steps << 16) | ((b.page_idx as u32) << 10) | (bid as u32);
            vpc_to_target.insert(vpc, packed);
            selected.push(b);
        }
    }
    // Mark compiled loop headers (backward branch <= 4 KiB) as trap entry points (`0x8000_0000` -> `tag = 82`).
    let mut entry_targets = Vec::new();
    for b in &selected {
        if let BlockTerm::Branch { br_vpc, br, .. } = b.term {
            if let Some(dst) = static_branch_target(br_vpc, br) {
                if dst <= br_vpc && br_vpc - dst <= 4096 {
                    entry_targets.push(dst);
                }
            }
        }
    }
    for dst in entry_targets {
        if let Some(v) = vpc_to_target.get_mut(&dst) {
            *v |= 0x8000_0000;
        }
    }
    (selected, vpc_to_target)
}

fn fill_lut(vpc_to_target: &HashMap<u64, u32>, lut: &mut [u64; LUT_SIZE]) {
    lut.fill(0xFFFF_FFFFu64);
    let mut entries: Vec<(u64, u32)> = vpc_to_target.iter().map(|(&k, &v)| (k, v)).collect();
    entries.sort_unstable_by_key(|&(k, _)| k);
    for (vpc, target) in entries {
        let lo = vpc as u32;
        let slot = (((lo >> 2) ^ (lo >> 13)) as usize) & LUT_MASK;
        if (lut[slot] as u32) == 0xFFFF_FFFF {
            lut[slot] = u64::from(lo) | (u64::from(target) << 32);
        }
    }
}

/// Analyze GPR read/write frequencies across all selected blocks and pick top `PIN_SLOTS` GPRs.
struct PinPlan {
    regs: Vec<u8>,
    written: Vec<bool>,
    reg_to_local: [u32; 32],
}

fn analyze_pinned_gprs(blocks: &[HotBlock]) -> PinPlan {
    let mut reads = [0u32; 32];
    let mut writes = [0u32; 32];

    let mut count_insn = |ins: DecodedInsn| {
        let (a, b, c) = (ins.a as usize, ins.b as usize, ins.c as usize);
        match ins.tag {
            0 | 61 => {}
            // Loads: write a, read b
            1 | 18..=21 | 24 | 25 => {
                writes[a] += 1;
                reads[b] += 1;
            }
            // Stores: read a, read b
            2 | 22 | 23 | 26 => {
                reads[a] += 1;
                reads[b] += 1;
            }
            // Reg-imm ALU: write a, read b
            3 | 6 | 8..=11 | 16 | 17 | 37 | 46 | 49 | 52..=57 => {
                writes[a] += 1;
                reads[b] += 1;
            }
            // LUI / MFLO / MFHI: write a
            5 | 39 | 40 => {
                writes[a] += 1;
            }
            // Reg-reg ALU: write a, read b, read c
            4 | 7 | 12..=15 | 33..=36 | 38 | 44 | 45 | 47 | 48 | 58..=60 => {
                writes[a] += 1;
                reads[b] += 1;
                reads[c] += 1;
            }
            // MTLO / MTHI: read b
            41 | 42 => {
                reads[b] += 1;
            }
            // MULDIV: read b, read c
            43 => {
                reads[b] += 1;
                reads[c] += 1;
            }
            // LWC1 / SWC1 / LDC1 / SDC1: read base b
            27..=30 => {
                reads[b] += 1;
            }
            31 => {}
            // COP1 moves: MFC1/DMFC1/CFC1 write a; MTC1/DMTC1/CTC1 read a
            32 => match b {
                0 | 1 | 2 => writes[a] += 1,
                4 | 5 | 6 => reads[a] += 1,
                _ => {}
            },
            // Branches
            62 | 63 | 70 | 71 => {
                reads[a] += 1;
                reads[b] += 1;
            }
            64 => {
                writes[31] += 1;
            }
            65 => {
                reads[b] += 1;
            }
            66 | 75 => {}
            67 => {
                reads[b] += 1;
                writes[a] += 1;
            }
            68 | 69 | 72 | 73 => {
                reads[b] += 1;
            }
            74 => {
                reads[b] += 1;
                if (ins.c & 16) != 0 {
                    writes[31] += 1;
                }
            }
            76 => {
                if c == 0 {
                    writes[a] += 1;
                } else {
                    reads[a] += 1;
                }
            }
            77 | 78 => {
                reads[a] += 1;
                writes[a] += 1;
                reads[b] += 1;
            }
            79 | 80 => {
                reads[a] += 1;
                reads[b] += 1;
            }
            _ => {}
        }
    };

    for blk in blocks {
        for &ins in &blk.body {
            count_insn(ins);
        }
        if let BlockTerm::Branch { br, delay, .. } = blk.term {
            count_insn(br);
            count_insn(delay);
        }
    }

    let mut ranked: Vec<(u32, u8)> = (1u8..=31)
        .filter_map(|r| {
            let tot = reads[r as usize] + writes[r as usize];
            (tot > 0).then_some((tot, r))
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    ranked.truncate(PIN_SLOTS);

    let mut regs = Vec::with_capacity(ranked.len());
    let mut written = Vec::with_capacity(ranked.len());
    let mut reg_to_local = [0u32; 32];
    for (slot, &(_, r)) in ranked.iter().enumerate() {
        regs.push(r);
        written.push(writes[r as usize] > 0);
        reg_to_local[r as usize] = L_PR0 + slot as u32;
    }
    PinPlan {
        regs,
        written,
        reg_to_local,
    }
}

// ---------------------------------------------------------------------------
// Compact Wasm 1.0 binary encoder + single-function VR4300 block emitter (v5)
// ---------------------------------------------------------------------------

// Function indices in the emitted Wasm module:
const FN_IMP_FPU: u32 = 0; // (ctx, word) -> i32
const FN_IMP_MULDIV: u32 = 1; // (ctx, funct, rs, rt) -> ()
const FN_IMP_STORE: u32 = 2; // (ctx, phys, bytes, val) -> i32
const FN_IMP_MISC: u32 = 3; // (ctx, raw_lo, raw_hi, done) -> i32
const FN_IMP_RSP: u32 = 4; // (ctx, cur_rem) -> i32
const FN_BSWAP32: u32 = 5; // (x) -> i32
const FN_FPU_MUL_S: u32 = 6; // (ctx, fpu, word, fs_off, ft_off, fd_off) -> i32
const FN_FPU_ADD_S: u32 = 7; // (ctx, fpu, word, fs_off, ft_off, fd_off, xor_y) -> i32
const FN_FPU_CMP_S: u32 = 8; // (ctx, fpu, word, fs_off, ft_off, cond) -> i32
const FN_RUN: u32 = 9; // exported "run" trampoline
const FN_CHUNK_BASE: u32 = 10; // chunk functions 10..10+num_chunks

// Mutable i32 Wasm globals for zero-overhead cross-chunk handoff:
const G_BLK: u32 = 0;
const G_REM: u32 = 1;
const G_DONE: u32 = 2;
const G_LAST_ST: u32 = 3;
const G_PREV_PC: u32 = 4;

// Params of `run(ctx, gpr, ram, lut, fpu, safe_map, blk, rem, tlb, has_rsp) -> i32`:
const L_CTX: u32 = 0;
const L_GPR: u32 = 1;
const L_RAM: u32 = 2;
const L_LUT: u32 = 3;
const L_FPU: u32 = 4;
const L_SAFE_MAP: u32 = 5;
const L_BLK: u32 = 6;
const L_REM: u32 = 7;
const L_TLB: u32 = 8;
const L_HAS_RSP: u32 = 9;

// Extra i32 locals (10..=21; last 4 only used when `has_rdp_guard` is true):
const L_DONE: u32 = 10;
const L_LAST_ST: u32 = 11;
const L_PREV_PC32: u32 = 12;
const L_T0: u32 = 13;
const L_T1: u32 = 14;
const L_BR_TAKEN: u32 = 15;
const L_EXIT_IN_DELAY: u32 = 16;
const L_EXIT_REASON: u32 = 17;
const L_RDP_C_LO: u32 = 18;
const L_RDP_C_LEN: u32 = 19;
const L_RDP_Z_LO: u32 = 20;
const L_RDP_Z_LEN: u32 = 21;

// Extra i64 locals (22..=36):
const L_X0: u32 = 22;
const L_X1: u32 = 23;
const L_BR_TGT: u32 = 24;
const L_EXIT_PC: u32 = 25;
const L_EXIT_NEXT: u32 = 26;
const L_PR0: u32 = 27; // L_PR0..L_PR9 = 27..=36

struct WasmBuf {
    b: Vec<u8>,
    fpu_fr: bool,
    has_rdp_guard: bool,
    oob_mask: u64,
    pin_regs: Vec<u8>,
    pin_written: Vec<bool>,
    reg_to_local: [u32; 32],
    chunk_start: usize,
    chunk_len: usize,
    multi_chunk: bool,
    depth: u32,
}

#[derive(Clone, Copy)]
enum SideExitInfo {
    Body { pc: u64, prev_pc: Option<u64>, retired: u32 },
    DelayConst { br_vpc: u64, next_pc: u64, retired: u32 },
    DelayDyn { br_vpc: u64, retired: u32 },
}

#[derive(Clone, Copy)]
enum SelfModExitInfo {
    Body { cur_pc: u64, retired_after: u32 },
    DelayConst { delay_pc: u64, target_pc: u64, retired_after: u32 },
    DelayDyn { delay_pc: u64, retired_after: u32 },
}

impl WasmBuf {
    fn new(
        cap: usize,
        fpu_fr: bool,
        has_rdp_guard: bool,
        oob_mask: u64,
        pin: PinPlan,
        chunk_start: usize,
        chunk_len: usize,
        multi_chunk: bool,
    ) -> Self {
        Self {
            b: Vec::with_capacity(cap),
            fpu_fr,
            has_rdp_guard,
            oob_mask,
            pin_regs: pin.regs,
            pin_written: pin.written,
            reg_to_local: pin.reg_to_local,
            chunk_start,
            chunk_len,
            multi_chunk,
            depth: 0,
        }
    }

    fn new_helper(cap: usize) -> Self {
        Self {
            b: Vec::with_capacity(cap),
            fpu_fr: true,
            has_rdp_guard: false,
            oob_mask: 0,
            pin_regs: Vec::new(),
            pin_written: Vec::new(),
            reg_to_local: [0; 32],
            chunk_start: 0,
            chunk_len: 0,
            multi_chunk: false,
            depth: 0,
        }
    }

    #[inline]
    fn op(&mut self, opcode: u8) {
        self.b.push(opcode);
    }

    #[inline]
    fn block(&mut self) {
        self.b.push(0x02);
        self.b.push(0x40);
        self.depth += 1;
    }

    #[inline]
    fn loop_(&mut self) {
        self.b.push(0x03);
        self.b.push(0x40);
        self.depth += 1;
    }

    #[inline]
    fn if_(&mut self) {
        self.b.push(0x04);
        self.b.push(0x40);
        self.depth += 1;
    }

    #[inline]
    fn else_(&mut self) {
        self.b.push(0x05);
    }

    #[inline]
    fn end(&mut self) {
        self.b.push(0x0B);
        self.depth -= 1;
    }

    #[inline]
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

    #[inline]
    fn sleb32(&mut self, mut v: i32) {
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

    #[inline]
    fn sleb64(&mut self, mut v: i64) {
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

    #[inline]
    fn local_get(&mut self, idx: u32) {
        self.op(0x20);
        self.uleb(idx);
    }

    #[inline]
    fn local_set(&mut self, idx: u32) {
        self.op(0x21);
        self.uleb(idx);
    }

    #[inline]
    fn local_tee(&mut self, idx: u32) {
        self.op(0x22);
        self.uleb(idx);
    }

    #[inline]
    fn i32_const(&mut self, v: i32) {
        self.op(0x41);
        self.sleb32(v);
    }

    #[inline]
    fn i64_const(&mut self, v: i64) {
        self.op(0x42);
        self.sleb64(v);
    }

    #[inline]
    fn i32_load(&mut self, align: u32, offset: u32) {
        self.op(0x28);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline]
    fn i64_load(&mut self, align: u32, offset: u32) {
        self.op(0x29);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline]
    fn i32_load8_s(&mut self, offset: u32) {
        self.op(0x2C);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline]
    fn i32_load8_u(&mut self, offset: u32) {
        self.op(0x2D);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline]
    fn i32_load16_u(&mut self, align: u32, offset: u32) {
        self.op(0x2F);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline]
    fn i32_store(&mut self, align: u32, offset: u32) {
        self.op(0x36);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline]
    fn i64_store(&mut self, align: u32, offset: u32) {
        self.op(0x37);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline]
    fn i32_store8(&mut self, offset: u32) {
        self.op(0x3A);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline]
    fn i32_store16(&mut self, align: u32, offset: u32) {
        self.op(0x3B);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline]
    fn call(&mut self, fn_idx: u32) {
        self.op(0x10);
        self.uleb(fn_idx);
    }

    #[inline]
    fn global_get(&mut self, idx: u32) {
        self.op(0x23);
        self.uleb(idx);
    }

    #[inline]
    fn global_set(&mut self, idx: u32) {
        self.op(0x24);
        self.uleb(idx);
    }

    #[inline]
    fn br(&mut self, rel_depth: u32) {
        self.op(0x0C);
        self.uleb(rel_depth);
    }

    /// Jump to `block $exit` (outermost block at depth 1) -> unified exit-to-Rust epilogue!
    #[inline]
    fn br_exit(&mut self) {
        debug_assert!(self.depth >= 1);
        self.br(self.depth - 1);
    }

    // Jump to `block $hop` (at depth 2) -> cross-chunk handoff epilogue (multi-chunk only).
    #[inline]
    fn br_hop(&mut self) {
        debug_assert!(self.multi_chunk && self.depth >= 2);
        self.br(self.depth - 2);
    }

    /// Jump to `loop $dispatch` (depth 2 in single-chunk, depth 3 in multi-chunk).
    #[inline]
    fn br_dispatch(&mut self) {
        let target_depth = if self.multi_chunk { 3 } else { 2 };
        debug_assert!(self.depth >= target_depth);
        self.br(self.depth - target_depth);
    }

    #[inline]
    fn fpr32_off(&self, reg: u8) -> u32 {
        let r = (reg & 31) as u32;
        if self.fpu_fr || (r & 1) == 0 {
            Fpu::OFF_FPR + r * 8
        } else {
            Fpu::OFF_FPR + (r & !1) * 8 + 4
        }
    }

    #[inline]
    fn fpr64_off(&self, reg: u8) -> u32 {
        let r = if self.fpu_fr { (reg & 31) as u32 } else { (reg & 30) as u32 };
        Fpu::OFF_FPR + r * 8
    }

    /// Push `gpr[reg]` (i64): instant `local.get` for pinned GPRs, 1 load for others.
    #[inline]
    fn get_gpr(&mut self, reg: u8) {
        if reg == 0 {
            self.i64_const(0);
            return;
        }
        let loc = self.reg_to_local[reg as usize];
        if loc != 0 {
            self.local_get(loc);
        } else {
            self.local_get(L_GPR);
            self.i64_load(3, u32::from(reg) * 8);
        }
    }

    /// Pop i64 value from stack and store into `gpr[reg]`.
    #[inline]
    fn set_gpr(&mut self, reg: u8) {
        if reg == 0 {
            self.op(0x1A); // drop
            return;
        }
        let loc = self.reg_to_local[reg as usize];
        if loc != 0 {
            self.local_set(loc);
        } else {
            self.local_set(L_X0);
            self.local_get(L_GPR);
            self.local_get(L_X0);
            self.i64_store(3, u32::from(reg) * 8);
        }
    }

    /// Flush all written pinned GPRs to `gpr[]` (used only by rare `FN_IMP_MISC` / `$exit`).
    fn flush_pinned_written(&mut self) {
        for i in 0..self.pin_regs.len() {
            if self.pin_written[i] {
                let r = self.pin_regs[i];
                self.local_get(L_GPR);
                self.local_get(L_PR0 + i as u32);
                self.i64_store(3, u32::from(r) * 8);
            }
        }
    }

    /// Reload all pinned GPRs from `gpr[]` (used at prologue and after rare `FN_IMP_MISC`).
    fn load_all_pinned(&mut self) {
        for i in 0..self.pin_regs.len() {
            let r = self.pin_regs[i];
            self.local_get(L_GPR);
            self.i64_load(3, u32::from(r) * 8);
            self.local_set(L_PR0 + i as u32);
        }
    }

    /// Emit compact exit to unified `$exit` epilogue (body/non-delay).
    fn emit_exit_body(&mut self, pc: u64, prev_pc: Option<u64>, sub_rem: u32, reason: i32) {
        self.i64_const(pc as i64);
        self.local_set(L_EXIT_PC);
        self.i64_const(pc.wrapping_add(4) as i64);
        self.local_set(L_EXIT_NEXT);
        if let Some(p) = prev_pc {
            self.i32_const(p as i32);
            self.local_set(L_PREV_PC32);
        }
        self.i32_const(0);
        self.local_set(L_EXIT_IN_DELAY);
        if sub_rem != 0 {
            self.local_get(L_REM);
            self.i32_const(sub_rem as i32);
            self.op(0x6B);
            self.local_set(L_REM);
        }
        self.i32_const(reason);
        self.local_set(L_EXIT_REASON);
        self.br_exit();
    }

    /// Emit compact exit to unified `$exit` epilogue with dynamic `pc` in `L_BR_TGT`.
    fn emit_exit_dyn_pc(&mut self, prev_pc: u64, sub_rem: u32, reason: i32) {
        self.local_get(L_BR_TGT);
        self.local_set(L_EXIT_PC);
        self.local_get(L_BR_TGT);
        self.i64_const(4);
        self.op(0x7C);
        self.local_set(L_EXIT_NEXT);
        self.i32_const(prev_pc as i32);
        self.local_set(L_PREV_PC32);
        self.i32_const(0);
        self.local_set(L_EXIT_IN_DELAY);
        if sub_rem != 0 {
            self.local_get(L_REM);
            self.i32_const(sub_rem as i32);
            self.op(0x6B);
            self.local_set(L_REM);
        }
        self.i32_const(reason);
        self.local_set(L_EXIT_REASON);
        self.br_exit();
    }

    /// Emit compact delay-slot exit (`in_delay = 1`) to unified `$exit` epilogue.
    fn emit_exit_delay(&mut self, br_vpc: u64, next_const: Option<u64>, sub_rem: u32, reason: i32) {
        self.i64_const(br_vpc.wrapping_add(4) as i64);
        self.local_set(L_EXIT_PC);
        if let Some(npc) = next_const {
            self.i64_const(npc as i64);
        } else {
            self.local_get(L_BR_TGT);
        }
        self.local_set(L_EXIT_NEXT);
        self.i32_const(br_vpc as i32);
        self.local_set(L_PREV_PC32);
        self.i32_const(1);
        self.local_set(L_EXIT_IN_DELAY);
        if sub_rem != 0 {
            self.local_get(L_REM);
            self.i32_const(sub_rem as i32);
            self.op(0x6B);
            self.local_set(L_REM);
        }
        self.i32_const(reason);
        self.local_set(L_EXIT_REASON);
        self.br_exit();
    }

    /// Fast KSEG0/KSEG1 RDRAM address resolution with compile-time `OOB_MASK | align_mask`
    /// and zero-cost `RDP_GUARD` elision in GPU-RDP mode!
    fn emit_resolve_kseg0(
        &mut self,
        base_reg: u8,
        imm: u32,
        align_mask: u64,
        is_load: bool,
        side_exit: &SideExitInfo,
    ) {
        self.get_gpr(base_reg);
        let simm = imm as i32 as i64;
        if simm != 0 {
            self.i64_const(simm);
            self.op(0x7C);
        }
        self.i64_const(0xFFFF_FFFF_8000_0000u64 as i64);
        self.op(0x7D);
        self.i64_const(!0x2000_0000u64 as i64);
        self.op(0x83);
        self.local_tee(L_X0);
        self.i64_const((self.oob_mask | align_mask) as i64);
        self.op(0x83);
        self.i64_const(0);
        self.op(0x52); // != 0
        if is_load && self.has_rdp_guard {
            self.local_get(L_X0);
            self.op(0xA7);
            self.local_tee(L_T0);
            self.local_get(L_RDP_C_LO);
            self.op(0x6B);
            self.local_get(L_RDP_C_LEN);
            self.op(0x49);
            self.op(0x72);
            self.local_get(L_T0);
            self.local_get(L_RDP_Z_LO);
            self.op(0x6B);
            self.local_get(L_RDP_Z_LEN);
            self.op(0x49);
            self.op(0x72);
        }
        self.if_();
        side_exit.emit(self, 4);
        self.end();
        if !(is_load && self.has_rdp_guard) {
            self.local_get(L_X0);
            self.op(0xA7);
            self.local_set(L_T0);
        }
    }

    /// Fast per-page `safe_store_map[phys >> 12]` store commit (2 Wasm ops on hit!).
    fn emit_commit_store(
        &mut self,
        bytes: u32,
        side_exit: &SideExitInfo,
        self_mod_exit: &SelfModExitInfo,
    ) {
        self.local_get(L_SAFE_MAP);
        self.local_get(L_T0);
        self.i32_const(12);
        self.op(0x76); // shr_u
        self.op(0x6A); // add
        self.i32_load8_u(0);
        self.if_();
        match bytes {
            1 => {
                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.local_get(L_X1);
                self.op(0xA7);
                self.i32_store8(0);
            }
            2 => {
                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.local_get(L_X1);
                self.op(0xA7);
                self.local_tee(L_T1);
                self.i32_const(8);
                self.op(0x74);
                self.local_get(L_T1);
                self.i32_const(8);
                self.op(0x76);
                self.i32_const(0xFF);
                self.op(0x71);
                self.op(0x72);
                self.i32_store16(1, 0);
            }
            4 => {
                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.local_get(L_X1);
                self.op(0xA7);
                self.call(FN_BSWAP32);
                self.i32_store(2, 0);
            }
            8 => {
                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.local_get(L_X1);
                self.i64_const(32);
                self.op(0x88);
                self.op(0xA7);
                self.call(FN_BSWAP32);
                self.i32_store(2, 0);

                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.local_get(L_X1);
                self.op(0xA7);
                self.call(FN_BSWAP32);
                self.i32_store(2, 4);
            }
            _ => unreachable!(),
        }
        self.else_();
        self.local_get(L_CTX);
        self.local_get(L_T0);
        self.i32_const(bytes as i32);
        self.local_get(L_X1);
        self.call(FN_IMP_STORE);
        self.local_tee(L_T1);
        self.if_();
        self.local_get(L_T1);
        self.i32_const(1);
        self.op(0x46);
        self.if_();
        side_exit.emit(self, 6);
        self.else_();
        self.local_get(L_CTX);
        self.i32_const(1);
        self.i32_store(2, CpuJitCtx::OFF_SELF_MOD);
        self_mod_exit.emit(self);
        self.end();
        self.end();
        self.end();
    }

    fn emit_insn(
        &mut self,
        ins: DecodedInsn,
        step_idx: u32,
        side_exit: &SideExitInfo,
        self_mod_exit: &SelfModExitInfo,
    ) {
        let a = ins.a;
        let b = ins.b;
        let c = ins.c;
        let imm = ins.imm;
        match ins.tag {
            0 | 61 => {}
            1 => {
                self.emit_resolve_kseg0(b, imm, 3, true, side_exit);
                if a != 0 {
                    self.local_get(L_RAM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.i32_load(2, 0);
                    self.call(FN_BSWAP32);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            24 => {
                self.emit_resolve_kseg0(b, imm, 3, true, side_exit);
                if a != 0 {
                    self.local_get(L_RAM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.i32_load(2, 0);
                    self.call(FN_BSWAP32);
                    self.op(0xAD);
                    self.set_gpr(a);
                }
            }
            18 | 19 => {
                self.emit_resolve_kseg0(b, imm, 1, true, side_exit);
                if a != 0 {
                    self.local_get(L_RAM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.i32_load16_u(1, 0);
                    self.local_tee(L_T0);
                    self.i32_const(8);
                    self.op(0x74);
                    self.local_get(L_T0);
                    self.i32_const(8);
                    self.op(0x76);
                    self.op(0x72);
                    if ins.tag == 19 {
                        self.i32_const(16);
                        self.op(0x74);
                        self.i32_const(16);
                        self.op(0x75);
                        self.op(0xAC);
                    } else {
                        self.i32_const(0xFFFF);
                        self.op(0x71);
                        self.op(0xAD);
                    }
                    self.set_gpr(a);
                }
            }
            20 | 21 => {
                self.emit_resolve_kseg0(b, imm, 0, true, side_exit);
                if a != 0 {
                    self.local_get(L_RAM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    if ins.tag == 21 {
                        self.i32_load8_s(0);
                        self.op(0xAC);
                    } else {
                        self.i32_load8_u(0);
                        self.op(0xAD);
                    }
                    self.set_gpr(a);
                }
            }
            25 => {
                self.emit_resolve_kseg0(b, imm, 7, true, side_exit);
                if a != 0 {
                    self.local_get(L_T0);
                    self.local_set(L_T1);
                    self.local_get(L_RAM);
                    self.local_get(L_T1);
                    self.op(0x6A);
                    self.i32_load(2, 0);
                    self.call(FN_BSWAP32);
                    self.op(0xAD);
                    self.i64_const(32);
                    self.op(0x86);
                    self.local_get(L_RAM);
                    self.local_get(L_T1);
                    self.op(0x6A);
                    self.i32_load(2, 4);
                    self.call(FN_BSWAP32);
                    self.op(0xAD);
                    self.op(0x84);
                    self.set_gpr(a);
                }
            }
            2 => {
                self.emit_resolve_kseg0(b, imm, 3, false, side_exit);
                self.get_gpr(a);
                self.local_set(L_X1);
                self.emit_commit_store(4, side_exit, self_mod_exit);
            }
            22 => {
                self.emit_resolve_kseg0(b, imm, 1, false, side_exit);
                self.get_gpr(a);
                self.local_set(L_X1);
                self.emit_commit_store(2, side_exit, self_mod_exit);
            }
            23 => {
                self.emit_resolve_kseg0(b, imm, 0, false, side_exit);
                self.get_gpr(a);
                self.local_set(L_X1);
                self.emit_commit_store(1, side_exit, self_mod_exit);
            }
            26 => {
                self.emit_resolve_kseg0(b, imm, 7, false, side_exit);
                self.get_gpr(a);
                self.local_set(L_X1);
                self.emit_commit_store(8, side_exit, self_mod_exit);
            }
            3 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.i32_const(imm as i32);
                    self.op(0x6A);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            4 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.op(0x6A);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            13 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.op(0x6B);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            5 => {
                if a != 0 {
                    self.i64_const(imm as i32 as i64);
                    self.set_gpr(a);
                }
            }
            6 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(imm));
                    self.op(0x84);
                    self.set_gpr(a);
                }
            }
            7 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x84);
                    self.set_gpr(a);
                }
            }
            8 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.i32_const(i32::from(c));
                    self.op(0x74);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            9 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.i32_const(i32::from(c));
                    self.op(0x76);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            10 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.i32_const(i32::from(c));
                    self.op(0x75);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            11 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(imm));
                    self.op(0x83);
                    self.set_gpr(a);
                }
            }
            12 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x83);
                    self.set_gpr(a);
                }
            }
            14 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x53);
                    self.op(0xAD);
                    self.set_gpr(a);
                }
            }
            15 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x54);
                    self.op(0xAD);
                    self.set_gpr(a);
                }
            }
            16 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(imm as i32 as i64);
                    self.op(0x53);
                    self.op(0xAD);
                    self.set_gpr(a);
                }
            }
            17 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(imm as i32 as i64);
                    self.op(0x54);
                    self.op(0xAD);
                    self.set_gpr(a);
                }
            }
            33 => {
                if a != 0 {
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.op(0x74);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            34 => {
                if a != 0 {
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.op(0x76);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            35 => {
                if a != 0 {
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.op(0x75);
                    self.op(0xAC);
                    self.set_gpr(a);
                }
            }
            36 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x85);
                    self.set_gpr(a);
                }
            }
            37 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(imm));
                    self.op(0x85);
                    self.set_gpr(a);
                }
            }
            38 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x84);
                    self.i64_const(-1);
                    self.op(0x85);
                    self.set_gpr(a);
                }
            }
            39 => {
                if a != 0 {
                    self.local_get(L_CTX);
                    self.i64_load(3, CpuJitCtx::OFF_LO);
                    self.set_gpr(a);
                }
            }
            40 => {
                if a != 0 {
                    self.local_get(L_CTX);
                    self.i64_load(3, CpuJitCtx::OFF_HI);
                    self.set_gpr(a);
                }
            }
            41 => {
                self.local_get(L_CTX);
                self.get_gpr(b);
                self.i64_store(3, CpuJitCtx::OFF_LO);
            }
            42 => {
                self.local_get(L_CTX);
                self.get_gpr(b);
                self.i64_store(3, CpuJitCtx::OFF_HI);
            }
            // MULT / MULTU / DIV / DIVU inline in Wasm (zero cross-instance calls!);
            // 64-bit DMULT/DMULTU/DDIV/DDIVU fall back to `FN_IMP_MULDIV`.
            43 => match imm & 7 {
                0 => {
                    // MULT
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.op(0xAC);
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.op(0xAC);
                    self.op(0x7E); // i64.mul
                    self.local_set(L_X0);
                    self.local_get(L_CTX);
                    self.local_get(L_X0);
                    self.op(0xA7);
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.local_get(L_CTX);
                    self.local_get(L_X0);
                    self.i64_const(32);
                    self.op(0x88);
                    self.op(0xA7);
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                }
                1 => {
                    // MULTU
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.op(0xAD);
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.op(0xAD);
                    self.op(0x7E);
                    self.local_set(L_X0);
                    self.local_get(L_CTX);
                    self.local_get(L_X0);
                    self.op(0xA7);
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.local_get(L_CTX);
                    self.local_get(L_X0);
                    self.i64_const(32);
                    self.op(0x88);
                    self.op(0xA7);
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                }
                2 => {
                    // DIV (signed 32-bit, exact on d==0 and MIN/-1)
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.local_set(L_T0); // n
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.local_tee(L_T1); // d
                    self.if_();
                    // d != 0: check n == i32::MIN && d == -1
                    self.local_get(L_T0);
                    self.i32_const(i32::MIN);
                    self.op(0x46);
                    self.local_get(L_T1);
                    self.i32_const(-1);
                    self.op(0x46);
                    self.op(0x71);
                    self.if_();
                    self.local_get(L_CTX);
                    self.i64_const(i32::MIN as i64);
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.local_get(L_CTX);
                    self.i64_const(0);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                    self.else_();
                    self.local_get(L_CTX);
                    self.local_get(L_T0);
                    self.local_get(L_T1);
                    self.op(0x6D); // i32.div_s
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.local_get(L_CTX);
                    self.local_get(L_T0);
                    self.local_get(L_T1);
                    self.op(0x6F); // i32.rem_s
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                    self.end();
                    self.else_();
                    // d == 0: hi = sext32(n), lo = if n < 0 { 1 } else { -1 }
                    self.local_get(L_CTX);
                    self.local_get(L_T0);
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                    self.local_get(L_CTX);
                    self.i64_const(1);
                    self.i64_const(-1);
                    self.local_get(L_T0);
                    self.i32_const(0);
                    self.op(0x48); // i32.lt_s
                    self.op(0x1B); // select
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.end();
                }
                3 => {
                    // DIVU (unsigned 32-bit, exact on d==0)
                    self.get_gpr(b);
                    self.op(0xA7);
                    self.local_set(L_T0);
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.local_tee(L_T1);
                    self.if_();
                    self.local_get(L_CTX);
                    self.local_get(L_T0);
                    self.local_get(L_T1);
                    self.op(0x6E); // i32.div_u
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.local_get(L_CTX);
                    self.local_get(L_T0);
                    self.local_get(L_T1);
                    self.op(0x70); // i32.rem_u
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                    self.else_();
                    self.local_get(L_CTX);
                    self.local_get(L_T0);
                    self.op(0xAC);
                    self.i64_store(3, CpuJitCtx::OFF_HI);
                    self.local_get(L_CTX);
                    self.i64_const(-1);
                    self.i64_store(3, CpuJitCtx::OFF_LO);
                    self.end();
                }
                _ => {
                    // 64-bit DMULT/DMULTU/DDIV/DDIVU: sync b/c if pinned, call host helper.
                    for r in [b, c] {
                        if r != 0 {
                            let loc = self.reg_to_local[r as usize];
                            if loc != 0 {
                                self.local_get(L_GPR);
                                self.local_get(loc);
                                self.i64_store(3, u32::from(r) * 8);
                            }
                        }
                    }
                    self.local_get(L_CTX);
                    self.i32_const(imm as i32);
                    self.i32_const(i32::from(b));
                    self.i32_const(i32::from(c));
                    self.call(FN_IMP_MULDIV);
                }
            },
            44..=46 => {
                self.get_gpr(b);
                self.op(0xA7);
                self.op(0xAC);
                if ins.tag == 46 {
                    self.i64_const(imm as i32 as i64);
                } else {
                    self.get_gpr(c);
                    self.op(0xA7);
                    self.op(0xAC);
                }
                self.op(if ins.tag == 45 { 0x7D } else { 0x7C });
                self.local_tee(L_X0);
                self.local_get(L_X0);
                self.op(0xA7);
                self.op(0xAC);
                self.op(0x52);
                self.if_();
                side_exit.emit(self, 6);
                self.end();
                if a != 0 {
                    self.local_get(L_X0);
                    self.set_gpr(a);
                }
            }
            47 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x7C);
                    self.set_gpr(a);
                }
            }
            48 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.get_gpr(c);
                    self.op(0x7D);
                    self.set_gpr(a);
                }
            }
            49 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(imm as i32 as i64);
                    self.op(0x7C);
                    self.set_gpr(a);
                }
            }
            52 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(c));
                    self.op(0x86);
                    self.set_gpr(a);
                }
            }
            53 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(c));
                    self.op(0x88);
                    self.set_gpr(a);
                }
            }
            54 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(c));
                    self.op(0x87);
                    self.set_gpr(a);
                }
            }
            55 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(c) + 32);
                    self.op(0x86);
                    self.set_gpr(a);
                }
            }
            56 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(c) + 32);
                    self.op(0x88);
                    self.set_gpr(a);
                }
            }
            57 => {
                if a != 0 {
                    self.get_gpr(b);
                    self.i64_const(i64::from(c) + 32);
                    self.op(0x87);
                    self.set_gpr(a);
                }
            }
            58 => {
                if a != 0 {
                    self.get_gpr(c);
                    self.get_gpr(b);
                    self.op(0x86);
                    self.set_gpr(a);
                }
            }
            59 => {
                if a != 0 {
                    self.get_gpr(c);
                    self.get_gpr(b);
                    self.op(0x88);
                    self.set_gpr(a);
                }
            }
            60 => {
                if a != 0 {
                    self.get_gpr(c);
                    self.get_gpr(b);
                    self.op(0x87);
                    self.set_gpr(a);
                }
            }
            27 => {
                self.emit_resolve_kseg0(b, imm, 3, true, side_exit);
                self.local_get(L_FPU);
                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.i32_load(2, 0);
                self.call(FN_BSWAP32);
                self.i32_store(2, self.fpr32_off(a));
            }
            28 => {
                self.emit_resolve_kseg0(b, imm, 3, false, side_exit);
                self.local_get(L_FPU);
                self.i32_load(2, self.fpr32_off(a));
                self.op(0xAD);
                self.local_set(L_X1);
                self.emit_commit_store(4, side_exit, self_mod_exit);
            }
            29 => {
                self.emit_resolve_kseg0(b, imm, 7, true, side_exit);
                self.local_get(L_T0);
                self.local_set(L_T1);
                self.local_get(L_FPU);
                self.local_get(L_RAM);
                self.local_get(L_T1);
                self.op(0x6A);
                self.i32_load(2, 0);
                self.call(FN_BSWAP32);
                self.op(0xAD);
                self.i64_const(32);
                self.op(0x86);
                self.local_get(L_RAM);
                self.local_get(L_T1);
                self.op(0x6A);
                self.i32_load(2, 4);
                self.call(FN_BSWAP32);
                self.op(0xAD);
                self.op(0x84);
                self.i64_store(3, self.fpr64_off(a));
            }
            30 => {
                self.emit_resolve_kseg0(b, imm, 7, false, side_exit);
                self.local_get(L_FPU);
                self.i64_load(3, self.fpr64_off(a));
                self.local_set(L_X1);
                self.emit_commit_store(8, side_exit, self_mod_exit);
            }
            // COP1 arithmetic / compare / move — pure-integer in-module fast paths!
            31 => {
                let fmt = (imm >> 21) & 31;
                let funct = imm & 63;
                let ft = ((imm >> 16) & 31) as u8;
                let fs = ((imm >> 11) & 31) as u8;
                let fd = ((imm >> 6) & 31) as u8;
                if fmt == 16 && funct == 6 && ft == 0 {
                    // MOV.S
                    self.local_get(L_FPU);
                    self.local_get(L_FPU);
                    self.i32_load(2, Fpu::OFF_FCSR);
                    self.i32_const(!(0x3F << 12));
                    self.op(0x71);
                    self.i32_store(2, Fpu::OFF_FCSR);
                    self.local_get(L_FPU);
                    self.local_get(L_FPU);
                    self.i32_load(2, self.fpr32_off(fs));
                    self.i32_store(2, self.fpr32_off(fd));
                } else if fmt == 17 && funct == 6 && ft == 0 {
                    // MOV.D
                    self.local_get(L_FPU);
                    self.local_get(L_FPU);
                    self.i32_load(2, Fpu::OFF_FCSR);
                    self.i32_const(!(0x3F << 12));
                    self.op(0x71);
                    self.i32_store(2, Fpu::OFF_FCSR);
                    self.local_get(L_FPU);
                    self.local_get(L_FPU);
                    self.i64_load(3, self.fpr64_off(fs));
                    self.i64_store(3, self.fpr64_off(fd));
                } else if fmt == 16 && (funct == 5 || funct == 7) && ft == 0 {
                    // ABS.S (5) / NEG.S (7) pure-integer fast path
                    self.local_get(L_FPU);
                    self.i32_load(2, self.fpr32_off(fs));
                    self.local_tee(L_T0);
                    self.i32_const(23);
                    self.op(0x76);
                    self.i32_const(0xFF);
                    self.op(0x71);
                    self.local_tee(L_T1);
                    self.i32_const(1);
                    self.op(0x6B);
                    self.i32_const(254);
                    self.op(0x49); // (ex - 1) <u 254 (normal)
                    self.local_get(L_T0);
                    self.i32_const(0x7FFF_FFFF);
                    self.op(0x71);
                    self.op(0x45); // == 0 (±0)
                    self.op(0x72);
                    self.if_();
                    self.local_get(L_FPU);
                    self.local_get(L_FPU);
                    self.i32_load(2, Fpu::OFF_FCSR);
                    self.i32_const(!(0x3F << 12));
                    self.op(0x71);
                    self.i32_store(2, Fpu::OFF_FCSR);
                    self.local_get(L_FPU);
                    self.local_get(L_T0);
                    if funct == 5 {
                        self.i32_const(0x7FFF_FFFF);
                        self.op(0x71);
                    } else {
                        self.i32_const(0x8000_0000u32 as i32);
                        self.op(0x73);
                    }
                    self.i32_store(2, self.fpr32_off(fd));
                    self.else_();
                    self.local_get(L_CTX);
                    self.i32_const(imm as i32);
                    self.call(FN_IMP_FPU);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                    self.end();
                } else if fmt == 16 && funct == 2 {
                    // MUL.S in-module pure-integer helper!
                    self.local_get(L_CTX);
                    self.local_get(L_FPU);
                    self.i32_const(imm as i32);
                    self.i32_const(self.fpr32_off(fs) as i32);
                    self.i32_const(self.fpr32_off(ft) as i32);
                    self.i32_const(self.fpr32_off(fd) as i32);
                    self.call(FN_FPU_MUL_S);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                } else if fmt == 16 && (funct == 0 || funct == 1) {
                    // ADD.S (0) / SUB.S (1) in-module pure-integer helper!
                    self.local_get(L_CTX);
                    self.local_get(L_FPU);
                    self.i32_const(imm as i32);
                    self.i32_const(self.fpr32_off(fs) as i32);
                    self.i32_const(self.fpr32_off(ft) as i32);
                    self.i32_const(self.fpr32_off(fd) as i32);
                    self.i32_const(if funct == 1 { 0x8000_0000u32 as i32 } else { 0 });
                    self.call(FN_FPU_ADD_S);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                } else if fmt == 16 && funct >= 48 && fd == 0 {
                    // C.cond.S in-module pure-integer helper!
                    self.local_get(L_CTX);
                    self.local_get(L_FPU);
                    self.i32_const(imm as i32);
                    self.i32_const(self.fpr32_off(fs) as i32);
                    self.i32_const(self.fpr32_off(ft) as i32);
                    self.i32_const((funct & 15) as i32);
                    self.call(FN_FPU_CMP_S);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                } else {
                    self.local_get(L_CTX);
                    self.i32_const(imm as i32);
                    self.call(FN_IMP_FPU);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                }
            }
            32 if matches!(b, 0 | 1 | 4 | 5) => match b {
                0 => {
                    if a != 0 {
                        self.local_get(L_FPU);
                        self.i32_load(2, self.fpr32_off(c));
                        self.op(0xAC);
                        self.set_gpr(a);
                    }
                }
                1 => {
                    if a != 0 {
                        self.local_get(L_FPU);
                        self.i64_load(3, self.fpr64_off(c));
                        self.set_gpr(a);
                    }
                }
                4 => {
                    self.local_get(L_FPU);
                    self.get_gpr(a);
                    self.op(0xA7);
                    self.i32_store(2, self.fpr32_off(c));
                }
                5 => {
                    self.local_get(L_FPU);
                    self.get_gpr(a);
                    self.i64_store(3, self.fpr64_off(c));
                }
                _ => unreachable!(),
            },
            32 | 76..=80 => {
                // Rare burst-safe ops via `oc_cpu_jit_misc`: sync pinned GPRs around call.
                self.flush_pinned_written();
                self.local_get(L_CTX);
                self.i32_const(ins.raw as u32 as i32);
                self.i32_const((ins.raw >> 32) as u32 as i32);
                self.local_get(L_DONE);
                self.i32_const(step_idx as i32);
                self.op(0x6A);
                self.call(FN_IMP_MISC);
                self.local_tee(L_T1);
                self.if_();
                self.local_get(L_T1);
                self.i32_const(1);
                self.op(0x46);
                self.if_();
                // Side exit: pinned regs already match memory (we haven't modified them).
                side_exit.emit(self, 6);
                self.else_();
                self.load_all_pinned();
                self.local_get(L_CTX);
                self.i32_const(1);
                self.i32_store(2, CpuJitCtx::OFF_SELF_MOD);
                self_mod_exit.emit(self);
                self.end();
                self.end();
                self.load_all_pinned();
            }
            _ => unreachable!("unsupported tag {} reached emit_insn", ins.tag),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_jump_static(
        &mut self,
        target_vpc: u64,
        prev_pc: u64,
        cur_page_idx: usize,
        cur_blk_idx: usize,
        is_self_loop: bool,
        self_loop_depth_target: u32,
        is_taken_branch: bool,
        pages: &[JitPageMeta],
        vpc_to_target: &HashMap<u64, u32>,
    ) {
        if is_taken_branch {
            let back = prev_pc.wrapping_sub(target_vpc);
            if back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 {
                let loop_len = ((back >> 2) + 1) as i32;
                self.local_get(L_CTX);
                self.i32_load(2, CpuJitCtx::OFF_STOP_ON_BACK);
                self.if_();
                self.i64_const(target_vpc as i64);
                self.local_get(L_CTX);
                self.i64_load(3, CpuJitCtx::OFF_SKIP_IDLE_PC);
                self.op(0x52);
                self.if_();
                self.local_get(L_DONE);
                self.i32_const(loop_len);
                self.op(0x49);
                self.local_get(L_LAST_ST);
                self.local_get(L_DONE);
                self.i32_const(loop_len);
                self.op(0x6B);
                self.op(0x4D);
                self.op(0x72);
                self.if_();
                self.emit_exit_body(target_vpc, Some(prev_pc), 0, 5);
                self.end();
                self.end();
                self.end();
            }
        }

        let Some(&packed) = vpc_to_target.get(&target_vpc) else {
            self.emit_exit_body(target_vpc, Some(prev_pc), 0, 1);
            return;
        };
        let dst_page = ((packed >> 10) & 63) as usize;
        let dst_blk = (packed & 1023) as usize;

        if dst_page != cur_page_idx && pages[dst_page].is_kuseg {
            self.local_get(L_TLB);
            self.i64_const(1i64 << dst_page);
            self.op(0x83);
            self.op(0x50);
            self.if_();
            self.emit_exit_body(target_vpc, Some(prev_pc), 0, 3);
            self.end();
        }

        self.i32_const(prev_pc as i32);
        self.local_set(L_PREV_PC32);
        if dst_blk >= self.chunk_start && dst_blk < self.chunk_start + self.chunk_len {
            if is_self_loop && dst_blk == cur_blk_idx {
                self.br(self.depth - self_loop_depth_target);
            } else {
                self.i32_const((dst_blk - self.chunk_start) as i32);
                self.local_set(L_BLK);
                self.br_dispatch();
            }
        } else {
            self.i32_const(dst_blk as i32);
            self.global_set(G_BLK);
            self.br_hop();
        }
    }

    fn emit_jump_dynamic(&mut self, prev_pc: u64) {
        self.local_get(L_BR_TGT);
        self.op(0xA7);
        self.local_tee(L_T0);
        self.op(0xAC);
        self.local_get(L_BR_TGT);
        self.op(0x52);
        self.if_();
        self.emit_exit_dyn_pc(prev_pc, 0, 2);
        self.end();

        self.local_get(L_LUT);
        self.local_get(L_T0);
        self.i32_const(2);
        self.op(0x76);
        self.local_get(L_T0);
        self.i32_const(13);
        self.op(0x76);
        self.op(0x73);
        self.i32_const(LUT_MASK as i32);
        self.op(0x71);
        self.i32_const(3);
        self.op(0x74);
        self.op(0x6A);
        self.i64_load(3, 0);
        self.local_tee(L_X0);
        self.op(0xA7);
        self.local_get(L_T0);
        self.op(0x47);
        self.if_();
        self.emit_exit_dyn_pc(prev_pc, 0, 2);
        self.end();

        self.local_get(L_X0);
        self.i64_const(32);
        self.op(0x88);
        self.op(0xA7);
        self.local_tee(L_T1);
        self.i32_const(10);
        self.op(0x76);
        self.i32_const(63);
        self.op(0x71);
        self.op(0xAD);
        self.local_set(L_X1);
        self.local_get(L_TLB);
        self.local_get(L_X1);
        self.op(0x88);
        self.i64_const(1);
        self.op(0x83);
        self.op(0x50);
        self.if_();
        self.emit_exit_dyn_pc(prev_pc, 0, 3);
        self.end();

        self.i32_const(prev_pc as i32);
        self.local_set(L_PREV_PC32);
        if !self.multi_chunk {
            self.local_get(L_T1);
            self.i32_const(1023);
            self.op(0x71);
            self.local_set(L_BLK);
            self.br_dispatch();
        } else {
            self.local_get(L_T1);
            self.i32_const(1023);
            self.op(0x71);
            self.local_tee(L_T0); // global dst_blk
            self.i32_const(self.chunk_start as i32);
            self.op(0x6B); // rel = dst_blk - chunk_start
            self.local_tee(L_T1);
            self.i32_const(self.chunk_len as i32);
            self.op(0x49); // lt_u -> intra-chunk!
            self.if_();
            self.local_get(L_T1);
            self.local_set(L_BLK);
            self.br_dispatch();
            self.end();
            self.local_get(L_T0);
            self.global_set(G_BLK);
            self.br_hop();
        }
    }
}

impl SideExitInfo {
    fn emit(&self, w: &mut WasmBuf, reason: i32) {
        match *self {
            SideExitInfo::Body { pc, prev_pc, retired } => {
                w.emit_exit_body(pc, prev_pc, retired, reason);
            }
            SideExitInfo::DelayConst { br_vpc, next_pc, retired } => {
                w.emit_exit_delay(br_vpc, Some(next_pc), retired, reason);
            }
            SideExitInfo::DelayDyn { br_vpc, retired } => {
                w.emit_exit_delay(br_vpc, None, retired, reason);
            }
        }
    }
}

impl SelfModExitInfo {
    fn emit(&self, w: &mut WasmBuf) {
        match *self {
            SelfModExitInfo::Body { cur_pc, retired_after } => {
                w.emit_exit_body(cur_pc.wrapping_add(4), Some(cur_pc), retired_after, 6);
            }
            SelfModExitInfo::DelayConst { delay_pc, target_pc, retired_after } => {
                w.emit_exit_body(target_pc, Some(delay_pc), retired_after, 6);
            }
            SelfModExitInfo::DelayDyn { delay_pc, retired_after } => {
                w.emit_exit_dyn_pc(delay_pc, retired_after, 6);
            }
        }
    }
}

fn emit_branch_cond(w: &mut WasmBuf, br: DecodedInsn) {
    let (a, b, c) = (br.a, br.b, br.c);
    match br.tag {
        62 | 70 => {
            w.get_gpr(b);
            w.get_gpr(a);
            w.op(0x51);
        }
        63 | 71 => {
            w.get_gpr(b);
            w.get_gpr(a);
            w.op(0x52);
        }
        68 | 72 => {
            w.get_gpr(b);
            w.i64_const(0);
            w.op(0x57);
        }
        69 | 73 => {
            w.get_gpr(b);
            w.i64_const(0);
            w.op(0x55);
        }
        74 => {
            w.get_gpr(b);
            w.i64_const(0);
            w.op(if (c & 1) == 1 { 0x59 } else { 0x53 });
        }
        75 => {
            w.local_get(L_FPU);
            w.i32_load(2, Fpu::OFF_FCSR);
            w.i32_const(FCSR_C as i32);
            w.op(0x71);
            w.i32_const(0);
            w.op(if (a & 1) != 0 { 0x47 } else { 0x46 });
        }
        _ => unreachable!(),
    }
}

fn is_likely_branch(br: DecodedInsn) -> bool {
    match br.tag {
        70..=73 => true,
        74 => (br.c & 2) != 0,
        75 => (br.a & 2) != 0,
        _ => false,
    }
}

/// Tiny internal `bswap32(x: i32) -> i32`.
fn emit_fn_bswap32() -> Vec<u8> {
    let mut w = WasmBuf::new_helper(32);
    w.uleb(0);
    w.local_get(0);
    w.i32_const(0x00FF_00FF);
    w.op(0x71);
    w.i32_const(8);
    w.op(0x78);
    w.local_get(0);
    w.i32_const(0xFF00_FF00u32 as i32);
    w.op(0x71);
    w.i32_const(8);
    w.op(0x77);
    w.op(0x72);
    w.op(0x0B);
    w.b
}

/// Pure-integer single-precision `MUL.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::mul_s_fast` + exact-zero fast path).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off) -> i32`.
fn emit_fn_fpu_mul_s() -> Vec<u8> {
    let mut w = WasmBuf::new_helper(320);
    // Extra locals: 10 i32 (6..=15) + 1 i64 (16)
    const X: u32 = 6;
    const Y: u32 = 7;
    const EX: u32 = 8;
    const EY: u32 = 9;
    const TOP48: u32 = 10;
    const BIASED: u32 = 11;
    const K: u32 = 12;
    const REM: u32 = 13;
    const FCSR: u32 = 14;
    const SIGN: u32 = 15;
    const PROD: u32 = 16;

    w.uleb(2);
    w.uleb(10);
    w.op(0x7F);
    w.uleb(1);
    w.op(0x7E);

    // x = fpu[fs_off], y = fpu[ft_off]
    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(X);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.local_set(EX);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(Y);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.local_set(EY);

    // if (ex - 1) <u 254 && (ey - 1) <u 254
    w.local_get(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49);
    w.op(0x71);
    w.if_();
    // prod = u64((x & 0x7FFFFF) | 0x800000) * u64((y & 0x7FFFFF) | 0x800000)
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.op(0xAD);
    w.local_get(Y);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.op(0xAD);
    w.op(0x7E);
    w.local_tee(PROD);
    w.i64_const(47);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(TOP48);

    // biased = ex + ey - 127 + top48
    w.local_get(EX);
    w.local_get(EY);
    w.op(0x6A);
    w.i32_const(127);
    w.op(0x6B);
    w.local_get(TOP48);
    w.op(0x6A);
    w.local_tee(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(252);
    w.op(0x4D); // (biased - 1) <=u 252
    w.if_();
    // norm = prod << (top48 ^ 1)
    w.local_get(PROD);
    w.local_get(TOP48);
    w.i32_const(1);
    w.op(0x73);
    w.op(0xAD);
    w.op(0x86);
    w.local_tee(PROD);
    w.i64_const(24);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(K);

    w.local_get(PROD);
    w.op(0xA7);
    w.i32_const(0xFF_FFFF);
    w.op(0x71);
    w.local_set(REM);

    // fcsr = fpu.fcsr
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if !((fcsr & 0x80) != 0 && rem != 0)
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.op(0x45); // == 0
    w.if_();
    // sign = (x ^ y) & 0x8000_0000
    w.local_get(X);
    w.local_get(Y);
    w.op(0x73);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.local_set(SIGN);

    // up -> TOP48 (reuse)
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(TOP48); // rm
    w.op(0x45); // rm == 0
    w.if_();
    w.local_get(REM);
    w.local_get(K);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.i32_const(0x80_0000);
    w.op(0x4B); // gt_u
    w.local_set(TOP48);
    w.else_();
    // inexact && ((rm == 2 && sign == 0) || (rm == 3 && sign != 0))
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(TOP48);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x45);
    w.op(0x71);
    w.local_get(TOP48);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(TOP48);
    w.end();

    // fpu.fcsr = (fcsr & !0x3F000) | ((rem != 0) * 0x1004)
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.i32_const(0x1004);
    w.op(0x6C);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);

    // fpu[fd_off] = sign | (((biased - 1) << 23) + k + up)
    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.local_get(SIGN);
    w.local_get(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(23);
    w.op(0x74);
    w.local_get(K);
    w.op(0x6A);
    w.local_get(TOP48);
    w.op(0x6A);
    w.op(0x72);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F); // return 0
    w.end();
    w.end();
    w.else_();
    // Exact zero fast path: ex != 0xFF && ey != 0xFF && (ex != 0 || xz) && (ey != 0 || yz)
    w.local_get(EX);
    w.i32_const(0xFF);
    w.op(0x47);
    w.local_get(EY);
    w.i32_const(0xFF);
    w.op(0x47);
    w.op(0x71);
    w.if_();
    w.local_get(EX);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45);
    w.op(0x72);
    w.local_get(EY);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(Y);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45);
    w.op(0x72);
    w.op(0x71);
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.local_get(X);
    w.local_get(Y);
    w.op(0x73);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.end();

    // Fallback to host `FN_IMP_FPU(ctx, word)`
    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w.b
}

/// Pure-integer single-precision `ADD.S` / `SUB.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::add_s_fast` + exact-zero fast path).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off, 6: xor_y) -> i32`.
fn emit_fn_fpu_add_s() -> Vec<u8> {
    let mut w = WasmBuf::new_helper(512);
    // Extra i32 locals (7..=20): 14 i32
    const X: u32 = 7;
    const Y: u32 = 8;
    const EX: u32 = 9;
    const EY: u32 = 10;
    const MA: u32 = 11;
    const MB: u32 = 12;
    const D: u32 = 13;
    const SIGN: u32 = 14;
    const BIASED: u32 = 15;
    const NORM: u32 = 16;
    const K: u32 = 17;
    const REM: u32 = 18;
    const FCSR: u32 = 19;
    const TMP: u32 = 20;

    w.uleb(1);
    w.uleb(14);
    w.op(0x7F);

    // x = fpu[fs_off], y = fpu[ft_off] ^ xor_y
    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(X);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.local_set(EX);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_get(6);
    w.op(0x73);
    w.local_tee(Y);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.local_set(EY);

    // if (ex - 1) <u 254 && (ey - 1) <u 254
    w.local_get(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49);
    w.op(0x71);
    w.if_();

    // block $slow_fallback (exit out on overflow/underflow/trap)
    w.block();
    // if ex <u ey: swap(x, y); swap(ex, ey);
    w.local_get(EX);
    w.local_get(EY);
    w.op(0x49);
    w.if_();
    w.local_get(X);
    w.local_set(TMP);
    w.local_get(Y);
    w.local_set(X);
    w.local_get(TMP);
    w.local_set(Y);
    w.local_get(EX);
    w.local_set(TMP);
    w.local_get(EY);
    w.local_set(EX);
    w.local_get(TMP);
    w.local_set(EY);
    w.end();

    // d = ex - ey
    w.local_get(EX);
    w.local_get(EY);
    w.op(0x6B);
    w.local_set(D);

    // ma = ((x & 0x7FFFFF) | 0x800000) << 6
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.i32_const(6);
    w.op(0x74);
    w.local_set(MA);

    // mb = ((y & 0x7FFFFF) | 0x800000) << 6
    w.local_get(Y);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.i32_const(6);
    w.op(0x74);
    w.local_set(MB);

    // align mb -> MB
    w.local_get(D);
    w.if_();
    w.local_get(D);
    w.i32_const(30);
    w.op(0x49);
    w.if_();
    w.local_get(MB);
    w.local_get(D);
    w.op(0x76);
    w.local_get(MB);
    w.i32_const(32);
    w.local_get(D);
    w.op(0x6B);
    w.op(0x74);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x72);
    w.local_set(MB);
    w.else_();
    w.i32_const(1);
    w.local_set(MB);
    w.end();
    w.end();

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if ((x ^ y) >>u 31) == 0 (same sign)
    w.local_get(X);
    w.local_get(Y);
    w.op(0x73);
    w.i32_const(0);
    w.op(0x4E); // >=s 0 (MSB == 0)
    w.if_();
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x6A);
    w.local_tee(TMP); // sum
    w.i32_const(30);
    w.op(0x76);
    w.local_set(D); // reuse D = carry
    w.local_get(EX);
    w.local_get(D);
    w.op(0x6A);
    w.local_tee(BIASED);
    w.i32_const(253);
    w.op(0x4A); // >s 253
    w.if_();
    w.br(2); // break $slow_fallback
    w.end();
    // norm = (sum >> carry) | (sum & carry)
    w.local_get(TMP);
    w.local_get(D);
    w.op(0x76);
    w.local_get(TMP);
    w.local_get(D);
    w.op(0x71);
    w.op(0x72);
    w.local_set(NORM);
    w.local_get(X);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.local_set(SIGN);
    w.else_();
    // opposite sign
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x46);
    w.if_();
    // exact zero cancellation
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.i32_const(0x8000_0000u32 as i32);
    w.i32_const(0);
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.i32_const(3);
    w.op(0x46);
    w.op(0x1B);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(MA);
    w.local_get(MB);
    w.op(0x4B); // gt_u
    w.if_();
    w.local_get(X);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.local_set(SIGN);
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x6B);
    w.local_set(TMP); // diff
    w.else_();
    w.local_get(Y);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.local_set(SIGN);
    w.local_get(MB);
    w.local_get(MA);
    w.op(0x6B);
    w.local_set(TMP); // diff
    w.end();

    // lz = clz(diff) - 2
    w.local_get(TMP);
    w.op(0x67); // i32.clz
    w.i32_const(2);
    w.op(0x6B);
    w.local_set(D); // lz
    w.local_get(EX);
    w.local_get(D);
    w.op(0x6B);
    w.local_tee(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(252);
    w.op(0x4B); // (biased - 1) >u 252
    w.if_();
    w.br(2); // break $slow_fallback
    w.end();
    w.local_get(TMP);
    w.local_get(D);
    w.op(0x74);
    w.local_set(NORM);
    w.end();

    // k = norm >> 6, rem = norm & 0x3F
    w.local_get(NORM);
    w.i32_const(6);
    w.op(0x76);
    w.local_set(K);
    w.local_get(NORM);
    w.i32_const(0x3F);
    w.op(0x71);
    w.local_set(REM);

    // Check inexact trap
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.if_();
    w.br(1); // break $slow_fallback
    w.end();

    // up -> TMP
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(TMP);
    w.op(0x45);
    w.if_();
    w.local_get(REM);
    w.local_get(K);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.i32_const(0x20);
    w.op(0x4B);
    w.local_set(TMP);
    w.else_();
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(TMP);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x45);
    w.op(0x71);
    w.local_get(TMP);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(TMP);
    w.end();

    // commit fcsr & fd
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.i32_const(0x1004);
    w.op(0x6C);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);

    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.local_get(SIGN);
    w.local_get(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(23);
    w.op(0x74);
    w.local_get(K);
    w.op(0x6A);
    w.local_get(TMP);
    w.op(0x6A);
    w.op(0x72);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end(); // end $slow_fallback

    w.else_();
    // Exact zero fast path: ex != 0xFF && ey != 0xFF && (ex != 0 || xz) && (ey != 0 || yz)
    w.local_get(EX);
    w.i32_const(0xFF);
    w.op(0x47);
    w.local_get(EY);
    w.i32_const(0xFF);
    w.op(0x47);
    w.op(0x71);
    w.if_();
    w.local_get(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45);
    w.local_set(MA); // xz
    w.local_get(Y);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45);
    w.local_set(MB); // yz
    w.local_get(EX);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(MA);
    w.op(0x72);
    w.local_get(EY);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(MB);
    w.op(0x72);
    w.op(0x71);
    w.if_();
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x71);
    w.if_();
    // both zero
    w.local_get(X);
    w.local_get(Y);
    w.op(0x73);
    w.i32_const(0);
    w.op(0x4E);
    w.if_();
    w.local_get(X);
    w.local_set(TMP);
    w.else_();
    w.i32_const(0x8000_0000u32 as i32);
    w.i32_const(0);
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.i32_const(3);
    w.op(0x46);
    w.op(0x1B);
    w.local_set(TMP);
    w.end();
    w.else_();
    w.local_get(Y);
    w.local_get(X);
    w.local_get(MA);
    w.op(0x1B);
    w.local_set(TMP);
    w.end();

    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.local_get(TMP);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.end();

    // Fallback to host `FN_IMP_FPU(ctx, word)`
    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w.b
}

/// Pure-integer single-precision `C.cond.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs:389-401`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: cond) -> i32`.
fn emit_fn_fpu_cmp_s() -> Vec<u8> {
    let mut w = WasmBuf::new_helper(160);
    // Extra i32 locals: X=6, Y=7, OX=8, OY=9
    const X: u32 = 6;
    const Y: u32 = 7;
    const OX: u32 = 8;
    const OY: u32 = 9;
    w.uleb(1);
    w.uleb(4);
    w.op(0x7F);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(X);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.i32_const(0xFF);
    w.op(0x47);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(Y);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.i32_const(0xFF);
    w.op(0x47);
    w.op(0x71);
    w.if_();

    // ox = if x <s 0 { -(x & 0x7FFF_FFFF) } else { x }
    w.i32_const(0);
    w.local_get(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x6B);
    w.local_get(X);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x48); // lt_s
    w.op(0x1B);
    w.local_set(OX);

    w.i32_const(0);
    w.local_get(Y);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x6B);
    w.local_get(Y);
    w.local_get(Y);
    w.i32_const(0);
    w.op(0x48);
    w.op(0x1B);
    w.local_set(OY);

    // fpu.fcsr = (fpu.fcsr & !0x0083_F000) | (res << 23)
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x0083_F000u32 as i32));
    w.op(0x71);

    // res = ((cond & 2) != 0 && ox == oy) | ((cond & 4) != 0 && ox <s oy)
    w.local_get(5);
    w.i32_const(2);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(OX);
    w.local_get(OY);
    w.op(0x46);
    w.op(0x71);
    w.local_get(5);
    w.i32_const(4);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(OX);
    w.local_get(OY);
    w.op(0x48);
    w.op(0x71);
    w.op(0x72);
    w.i32_const(23);
    w.op(0x74);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);

    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w.b
}

fn emit_run_trampoline(num_chunks: usize) -> Vec<u8> {
    let mut w = WasmBuf::new_helper(128 + num_chunks * 32);
    // 0 extra locals!
    w.uleb(0);

    // Initialize shared globals from params & ctx
    w.local_get(L_BLK);
    w.i32_const(1023);
    w.op(0x71);
    w.global_set(G_BLK);
    w.local_get(L_REM);
    w.global_set(G_REM);
    w.i32_const(0);
    w.global_set(G_DONE);
    w.i32_const(0);
    w.global_set(G_LAST_ST);
    w.local_get(L_CTX);
    w.i32_load(2, CpuJitCtx::OFF_PREV_PC);
    w.global_set(G_PREV_PC);

    w.block(); // $done (depth 1)
    w.loop_(); // $hop_loop (depth 2)

    if num_chunks == 1 {
        w.local_get(L_CTX);
        w.local_get(L_GPR);
        w.local_get(L_RAM);
        w.local_get(L_LUT);
        w.local_get(L_FPU);
        w.local_get(L_SAFE_MAP);
        w.global_get(G_BLK);
        w.global_get(G_REM);
        w.local_get(L_TLB);
        w.local_get(L_HAS_RSP);
        w.call(FN_CHUNK_BASE);
        w.op(0x0D); // br_if $hop_loop (rel 0)
        w.uleb(0);
    } else {
        for _ in 0..num_chunks {
            w.block();
        }
        w.global_get(G_BLK);
        w.i32_const(CHUNK_SHIFT as i32);
        w.op(0x76); // shr_u
        w.op(0x0E); // br_table
        w.uleb(num_chunks as u32);
        for c in 0..num_chunks {
            w.uleb(c as u32);
        }
        w.uleb(0);

        for c in 0..num_chunks {
            w.end(); // end block $c
            w.local_get(L_CTX);
            w.local_get(L_GPR);
            w.local_get(L_RAM);
            w.local_get(L_LUT);
            w.local_get(L_FPU);
            w.local_get(L_SAFE_MAP);
            w.global_get(G_BLK);
            w.global_get(G_REM);
            w.local_get(L_TLB);
            w.local_get(L_HAS_RSP);
            w.call(FN_CHUNK_BASE + c as u32);
            w.op(0x0D); // br_if $hop_loop
            w.uleb(w.depth - 2);
            w.br(w.depth - 1); // br $done
        }
    }

    w.end(); // end loop $hop_loop
    w.end(); // end block $done
    debug_assert_eq!(w.depth, 0);
    w.global_get(G_REM);
    w.op(0x0B); // end function
    w.b
}

fn emit_chunk_function(
    blocks: &[HotBlock],
    chunk_start: usize,
    pages: &[JitPageMeta],
    vpc_to_target: &HashMap<u64, u32>,
    plan: &PendingPlan,
    has_tiny_back: bool,
    multi_chunk: bool,
) -> Vec<u8> {
    let n = blocks.len();
    let pin = analyze_pinned_gprs(blocks);
    let mut w = WasmBuf::new(
        n * 110 + 384,
        plan.fpu_fr,
        plan.has_rdp_guard,
        plan.oob_mask,
        pin,
        chunk_start,
        n,
        multi_chunk,
    );

    // Extra locals: 12 i32 (10..=21) + 15 i64 (22..=36)
    w.uleb(2);
    w.uleb(12);
    w.op(0x7F);
    w.uleb(15);
    w.op(0x7E);

    // Prologue: load handoff state, optional RDP guard bounds, and this chunk's top-10 pinned GPRs!
    if multi_chunk {
        if has_tiny_back {
            w.global_get(G_DONE);
            w.local_set(L_DONE);
            w.global_get(G_LAST_ST);
            w.local_set(L_LAST_ST);
        }
        w.global_get(G_PREV_PC);
        w.local_set(L_PREV_PC32);
    } else {
        w.local_get(L_CTX);
        w.i32_load(2, CpuJitCtx::OFF_PREV_PC);
        w.local_set(L_PREV_PC32);
    }
    if plan.has_rdp_guard {
        w.local_get(L_CTX);
        w.i32_load(2, CpuJitCtx::OFF_RDP_C_LO);
        w.local_set(L_RDP_C_LO);
        w.local_get(L_CTX);
        w.i32_load(2, CpuJitCtx::OFF_RDP_C_LEN);
        w.local_set(L_RDP_C_LEN);
        w.local_get(L_CTX);
        w.i32_load(2, CpuJitCtx::OFF_RDP_Z_LO);
        w.local_set(L_RDP_Z_LO);
        w.local_get(L_CTX);
        w.i32_load(2, CpuJitCtx::OFF_RDP_Z_LEN);
        w.local_set(L_RDP_Z_LEN);
    }
    w.load_all_pinned();

    if !multi_chunk {
        w.local_get(L_BLK);
        w.i32_const(1023);
        w.op(0x71);
        w.local_set(L_BLK);
    } else if chunk_start > 0 {
        w.local_get(L_BLK);
        w.i32_const(chunk_start as i32);
        w.op(0x6B);
        w.local_set(L_BLK);
    }

    w.block(); // $exit (depth 1)
    if multi_chunk {
        w.block(); // $hop (depth 2)
    }
    w.loop_(); // $dispatch (depth 2 if single, 3 if multi)

    for _ in 0..n {
        w.block();
    }
    w.local_get(L_BLK);
    w.op(0x0E); // br_table
    w.uleb(n as u32);
    for i in 0..n {
        w.uleb(i as u32);
    }
    w.uleb(0);

    for (local_bi, blk) in blocks.iter().enumerate() {
        let bi = chunk_start + local_bi;
        w.end(); // end block $b_{local_bi}

        let max_steps = blk.max_steps() as u32;
        let is_self_loop = match blk.term {
            BlockTerm::Branch { br_vpc, br, .. } => {
                static_branch_target(br_vpc, br) == Some(blk.start_vpc)
            }
            _ => false,
        };

        let self_loop_depth = if is_self_loop {
            w.loop_(); // $self
            w.depth
        } else {
            0
        };

        // Step budget check + in-Wasm RSP chunk refill (zero overhead when L_REM >= max_steps!).
        w.local_get(L_REM);
        w.i32_const(max_steps as i32);
        w.op(0x49); // lt_u
        w.if_();
        w.local_get(L_HAS_RSP);
        w.if_();
        w.local_get(L_CTX);
        w.local_get(L_REM);
        w.i32_const(max_steps as i32);
        w.call(FN_IMP_RSP);
        w.local_set(L_REM);
        w.end();
        w.local_get(L_REM);
        w.i32_const(max_steps as i32);
        w.op(0x49);
        w.if_();
        w.emit_exit_body(blk.start_vpc, None, 0, 0);
        w.end();
        w.end();

        let body_impure = has_tiny_back && blk.body.iter().any(|ins| is_impure_tag(ins.tag));

        for (k, &ins) in blk.body.iter().enumerate() {
            let cur_pc = blk.start_vpc.wrapping_add((k as u64) * 4);
            let prev_pc = if k > 0 {
                Some(blk.start_vpc.wrapping_add(((k - 1) as u64) * 4))
            } else {
                None
            };
            let se = SideExitInfo::Body {
                pc: cur_pc,
                prev_pc,
                retired: k as u32,
            };
            let sme = SelfModExitInfo::Body {
                cur_pc,
                retired_after: (k as u32) + 1,
            };
            w.emit_insn(ins, k as u32, &se, &sme);
        }

        let body_len = blk.body.len() as u32;
        match blk.term {
            BlockTerm::Fallthrough { next_vpc } => {
                let last_pc = blk.start_vpc.wrapping_add(((blk.body.len() - 1) as u64) * 4);
                w.local_get(L_REM);
                w.i32_const(body_len as i32);
                w.op(0x6B);
                w.local_set(L_REM);
                if has_tiny_back {
                    w.local_get(L_DONE);
                    w.i32_const(body_len as i32);
                    w.op(0x6A);
                    w.local_set(L_DONE);
                    if body_impure {
                        w.local_get(L_DONE);
                        w.local_set(L_LAST_ST);
                    }
                }
                w.emit_jump_static(
                    next_vpc,
                    last_pc,
                    blk.page_idx,
                    bi,
                    is_self_loop,
                    self_loop_depth,
                    false,
                    pages,
                    vpc_to_target,
                );
            }
            BlockTerm::Bail { exit_vpc } => {
                let last_pc = if blk.body.is_empty() {
                    None
                } else {
                    Some(blk.start_vpc.wrapping_add(((blk.body.len() - 1) as u64) * 4))
                };
                w.emit_exit_body(exit_vpc, last_pc, body_len, 6);
            }
            BlockTerm::Branch { br_vpc, br, delay } => {
                let delay_vpc = br_vpc.wrapping_add(4);
                let fall_vpc = br_vpc.wrapping_add(8);
                let delay_impure = has_tiny_back && (is_impure_tag(delay.tag) || br.tag == 75);

                match br.tag {
                    64 | 66 => {
                        let tgt = static_branch_target(br_vpc, br).unwrap();
                        if br.tag == 64 {
                            w.i64_const(fall_vpc as i64);
                            w.set_gpr(31);
                        }
                        let delay_se = SideExitInfo::DelayConst {
                            br_vpc,
                            next_pc: tgt,
                            retired: body_len + 1,
                        };
                        let delay_sme = SelfModExitInfo::DelayConst {
                            delay_pc: delay_vpc,
                            target_pc: tgt,
                            retired_after: body_len + 2,
                        };
                        w.emit_insn(delay, body_len + 1, &delay_se, &delay_sme);
                        w.local_get(L_REM);
                        w.i32_const((body_len + 2) as i32);
                        w.op(0x6B);
                        w.local_set(L_REM);
                        if has_tiny_back {
                            w.local_get(L_DONE);
                            w.i32_const((body_len + 2) as i32);
                            w.op(0x6A);
                            w.local_set(L_DONE);
                            if body_impure || delay_impure {
                                w.local_get(L_DONE);
                                w.local_set(L_LAST_ST);
                            }
                        }
                        w.emit_jump_static(
                            tgt,
                            delay_vpc,
                            blk.page_idx,
                            bi,
                            is_self_loop,
                            self_loop_depth,
                            is_block_idle_foldable(blk),
                            pages,
                            vpc_to_target,
                        );
                    }
                    65 | 67 => {
                        w.get_gpr(br.b);
                        w.local_set(L_BR_TGT);
                        if br.tag == 67 && br.a != 0 {
                            w.i64_const(fall_vpc as i64);
                            w.set_gpr(br.a);
                        }
                        let delay_se = SideExitInfo::DelayDyn {
                            br_vpc,
                            retired: body_len + 1,
                        };
                        let delay_sme = SelfModExitInfo::DelayDyn {
                            delay_pc: delay_vpc,
                            retired_after: body_len + 2,
                        };
                        w.emit_insn(delay, body_len + 1, &delay_se, &delay_sme);
                        w.local_get(L_REM);
                        w.i32_const((body_len + 2) as i32);
                        w.op(0x6B);
                        w.local_set(L_REM);
                        if has_tiny_back {
                            w.local_get(L_DONE);
                            w.i32_const((body_len + 2) as i32);
                            w.op(0x6A);
                            w.local_set(L_DONE);
                            if body_impure || delay_impure {
                                w.local_get(L_DONE);
                                w.local_set(L_LAST_ST);
                            }
                        }
                        w.emit_jump_dynamic(delay_vpc);
                    }
                    _ => {
                        let tgt = static_branch_target(br_vpc, br).unwrap();
                        let likely = is_likely_branch(br);
                        emit_branch_cond(&mut w, br);
                        w.local_set(L_BR_TAKEN);
                        if br.tag == 74 && (br.c & 16) != 0 {
                            w.i64_const(fall_vpc as i64);
                            w.set_gpr(31);
                        }
                        if likely {
                            w.local_get(L_BR_TAKEN);
                            w.if_();
                            let delay_se = SideExitInfo::DelayConst {
                                br_vpc,
                                next_pc: tgt,
                                retired: body_len + 1,
                            };
                            let delay_sme = SelfModExitInfo::DelayConst {
                                delay_pc: delay_vpc,
                                target_pc: tgt,
                                retired_after: body_len + 2,
                            };
                            w.emit_insn(delay, body_len + 1, &delay_se, &delay_sme);
                            w.local_get(L_REM);
                            w.i32_const((body_len + 2) as i32);
                            w.op(0x6B);
                            w.local_set(L_REM);
                            if has_tiny_back {
                                w.local_get(L_DONE);
                                w.i32_const((body_len + 2) as i32);
                                w.op(0x6A);
                                w.local_set(L_DONE);
                                if body_impure || delay_impure {
                                    w.local_get(L_DONE);
                                    w.local_set(L_LAST_ST);
                                }
                            }
                            w.emit_jump_static(
                                tgt,
                                delay_vpc,
                                blk.page_idx,
                                bi,
                                is_self_loop,
                                self_loop_depth,
                                is_block_idle_foldable(blk),
                                pages,
                                vpc_to_target,
                            );
                            w.else_();
                            w.local_get(L_REM);
                            w.i32_const((body_len + 1) as i32);
                            w.op(0x6B);
                            w.local_set(L_REM);
                            if has_tiny_back {
                                w.local_get(L_DONE);
                                w.i32_const((body_len + 1) as i32);
                                w.op(0x6A);
                                w.local_set(L_DONE);
                                if body_impure || br.tag == 75 {
                                    w.local_get(L_DONE);
                                    w.local_set(L_LAST_ST);
                                }
                            }
                            w.emit_jump_static(
                                fall_vpc,
                                br_vpc,
                                blk.page_idx,
                                bi,
                                is_self_loop,
                                self_loop_depth,
                                false,
                                pages,
                                vpc_to_target,
                            );
                            w.end();
                        } else {
                            w.i64_const(tgt as i64);
                            w.i64_const(fall_vpc as i64);
                            w.local_get(L_BR_TAKEN);
                            w.op(0x1B);
                            w.local_set(L_BR_TGT);

                            let delay_se = SideExitInfo::DelayDyn {
                                br_vpc,
                                retired: body_len + 1,
                            };
                            let delay_sme = SelfModExitInfo::DelayDyn {
                                delay_pc: delay_vpc,
                                retired_after: body_len + 2,
                            };
                            w.emit_insn(delay, body_len + 1, &delay_se, &delay_sme);

                            w.local_get(L_REM);
                            w.i32_const((body_len + 2) as i32);
                            w.op(0x6B);
                            w.local_set(L_REM);
                            if has_tiny_back {
                                w.local_get(L_DONE);
                                w.i32_const((body_len + 2) as i32);
                                w.op(0x6A);
                                w.local_set(L_DONE);
                                if body_impure || delay_impure {
                                    w.local_get(L_DONE);
                                    w.local_set(L_LAST_ST);
                                }
                            }

                            w.local_get(L_BR_TAKEN);
                            w.if_();
                            w.emit_jump_static(
                                tgt,
                                delay_vpc,
                                blk.page_idx,
                                bi,
                                is_self_loop,
                                self_loop_depth,
                                is_block_idle_foldable(blk),
                                pages,
                                vpc_to_target,
                            );
                            w.else_();
                            w.emit_jump_static(
                                fall_vpc,
                                delay_vpc,
                                blk.page_idx,
                                bi,
                                is_self_loop,
                                self_loop_depth,
                                false,
                                pages,
                                vpc_to_target,
                            );
                            w.end();
                        }
                    }
                }
            }
        }

        if is_self_loop {
            w.end();
        }
    }

    w.end(); // end loop $dispatch
    if multi_chunk {
        w.end(); // end block $hop

        // Cross-chunk handoff epilogue: flush this chunk's written GPRs, save globals, return 1!
        w.flush_pinned_written();
        w.local_get(L_REM);
        w.global_set(G_REM);
        if has_tiny_back {
            w.local_get(L_DONE);
            w.global_set(G_DONE);
            w.local_get(L_LAST_ST);
            w.global_set(G_LAST_ST);
        }
        w.local_get(L_PREV_PC32);
        w.global_set(G_PREV_PC);
        w.i32_const(1);
        w.op(0x0F); // return 1 (continue in target chunk)
    }

    w.end(); // end block $exit
    debug_assert_eq!(w.depth, 0);

    // Unified exit-to-Rust epilogue: store written pinned GPRs ONCE, store exit ctx, return!
    w.flush_pinned_written();
    w.local_get(L_CTX);
    w.local_get(L_EXIT_PC);
    w.i64_store(3, CpuJitCtx::OFF_PC);
    w.local_get(L_CTX);
    w.local_get(L_EXIT_NEXT);
    w.i64_store(3, CpuJitCtx::OFF_NEXT_PC);
    w.local_get(L_CTX);
    w.local_get(L_PREV_PC32);
    w.op(0xAC);
    w.i64_store(3, CpuJitCtx::OFF_PREV_PC);
    w.local_get(L_CTX);
    w.local_get(L_EXIT_IN_DELAY);
    w.i32_store(2, CpuJitCtx::OFF_IN_DELAY);
    w.local_get(L_CTX);
    w.local_get(L_EXIT_REASON);
    w.i32_store(2, CpuJitCtx::OFF_EXIT_REASON);
    if multi_chunk {
        w.local_get(L_REM);
        w.global_set(G_REM);
        w.i32_const(0);
    } else {
        w.local_get(L_REM);
    }
    w.op(0x0B); // end function
    w.b
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    let mut len = payload.len() as u32;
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
    out.extend_from_slice(payload);
}

fn push_uleb(buf: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        buf.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_uleb(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

fn emit_module_for_plan(
    ram: &[u8],
    plan: &PendingPlan,
    lut: &mut [u64; LUT_SIZE],
    out: &mut Vec<u8>,
) -> bool {
    if plan.pages.is_empty() || plan.pages.len() > MAX_JIT_PAGES || plan.block_vpcs.is_empty() {
        return false;
    }
    let (blocks, vpc_to_target) = build_selected_blocks(ram, plan);
    if blocks.is_empty() {
        return false;
    }
    fill_lut(&vpc_to_target, lut);

    out.clear();
    out.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Types (9):
    // 0: fpu:            (i32, i32) -> (i32)
    // 1: muldiv:         (i32, i32, i32, i32) -> ()
    // 2: store:          (i32, i32, i32, i64) -> (i32)
    // 3: misc:           (i32, i32, i32, i32) -> (i32)
    // 4: bswap32:        (i32) -> (i32)
    // 5: fpu_mul/cmp:    (i32, i32, i32, i32, i32, i32) -> (i32)
    // 6: fpu_add:        (i32, i32, i32, i32, i32, i32, i32) -> (i32)
    // 7: run:            (i32*8, i64, i32) -> (i32)
    // 8: rsp_refill:     (i32, i32, i32) -> (i32)
    let mut type_sec = Vec::with_capacity(104);
    push_uleb(&mut type_sec, 9);
    type_sec.extend_from_slice(&[0x60, 2, 0x7F, 0x7F, 1, 0x7F]);
    type_sec.extend_from_slice(&[0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 0]);
    type_sec.extend_from_slice(&[0x60, 4, 0x7F, 0x7F, 0x7F, 0x7E, 1, 0x7F]);
    type_sec.extend_from_slice(&[0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
    type_sec.extend_from_slice(&[0x60, 1, 0x7F, 1, 0x7F]);
    type_sec.extend_from_slice(&[0x60, 6, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
    type_sec.extend_from_slice(&[0x60, 7, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
    type_sec.extend_from_slice(&[
        0x60, 10, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7E, 0x7F, 1, 0x7F,
    ]);
    type_sec.extend_from_slice(&[0x60, 3, 0x7F, 0x7F, 0x7F, 1, 0x7F]);
    push_section(out, 1, &type_sec);

    // Imports (memory + f, d, s, x, r)
    let mut imp_sec = Vec::with_capacity(96);
    push_uleb(&mut imp_sec, 6);
    push_str(&mut imp_sec, "e");
    push_str(&mut imp_sec, "m");
    imp_sec.extend_from_slice(&[0x02, 0x00, 0x01]);
    push_str(&mut imp_sec, "e");
    push_str(&mut imp_sec, "f");
    imp_sec.extend_from_slice(&[0x00, 0]);
    push_str(&mut imp_sec, "e");
    push_str(&mut imp_sec, "d");
    imp_sec.extend_from_slice(&[0x00, 1]);
    push_str(&mut imp_sec, "e");
    push_str(&mut imp_sec, "s");
    imp_sec.extend_from_slice(&[0x00, 2]);
    push_str(&mut imp_sec, "e");
    push_str(&mut imp_sec, "x");
    imp_sec.extend_from_slice(&[0x00, 3]);
    push_str(&mut imp_sec, "e");
    push_str(&mut imp_sec, "r");
    imp_sec.extend_from_slice(&[0x00, 8]);
    push_section(out, 2, &imp_sec);

    let num_chunks = blocks.len().div_ceil(CHUNK_BLOCKS);
    let multi_chunk = num_chunks > 1;
    let defined_fns = if multi_chunk { 5 + num_chunks } else { 5 };
    // Functions: bswap32, mul_s, add_s, cmp_s, run[, chunk_0..chunk_{K-1}]
    let mut fn_sec = Vec::with_capacity(8 + num_chunks);
    push_uleb(&mut fn_sec, defined_fns as u32);
    fn_sec.extend_from_slice(&[4, 5, 6, 5, 7]);
    if multi_chunk {
        for _ in 0..num_chunks {
            fn_sec.push(7);
        }
    }
    push_section(out, 3, &fn_sec);

    // Globals (Section 6: only needed when multi_chunk)
    if multi_chunk {
        let mut glob_sec = Vec::with_capacity(32);
        push_uleb(&mut glob_sec, 5);
        for _ in 0..5 {
            glob_sec.extend_from_slice(&[0x7F, 0x01, 0x41, 0x00, 0x0B]);
        }
        push_section(out, 6, &glob_sec);
    }

    // Export "run" -> FN_RUN (9)
    let mut exp_sec = Vec::with_capacity(16);
    push_uleb(&mut exp_sec, 1);
    push_str(&mut exp_sec, "run");
    exp_sec.push(0x00);
    push_uleb(&mut exp_sec, FN_RUN);
    push_section(out, 7, &exp_sec);

    // Code
    let has_tiny_back = blocks.iter().any(is_block_idle_foldable)
        || blocks.iter().any(|blk| {
            blk.body.iter().any(|i| matches!(i.tag, 76))
                || matches!(blk.term, BlockTerm::Branch { delay, .. } if delay.tag == 76)
        });

    let b_bswap32 = emit_fn_bswap32();
    let b_mul_s = emit_fn_fpu_mul_s();
    let b_add_s = emit_fn_fpu_add_s();
    let b_cmp_s = emit_fn_fpu_cmp_s();
    if !multi_chunk {
        let b_run = emit_chunk_function(
            &blocks,
            0,
            &plan.pages,
            &vpc_to_target,
            plan,
            has_tiny_back,
            false,
        );
        let mut code_sec = Vec::with_capacity(
            b_bswap32.len() + b_mul_s.len() + b_add_s.len() + b_cmp_s.len() + b_run.len() + 32,
        );
        push_uleb(&mut code_sec, 5);
        for body in [&b_bswap32, &b_mul_s, &b_add_s, &b_cmp_s, &b_run] {
            push_uleb(&mut code_sec, body.len() as u32);
            code_sec.extend_from_slice(body);
        }
        push_section(out, 10, &code_sec);
    } else {
        let b_run = emit_run_trampoline(num_chunks);
        let mut chunk_bodies: Vec<Vec<u8>> = Vec::with_capacity(num_chunks);
        for c in 0..num_chunks {
            let cs = c * CHUNK_BLOCKS;
            let ce = (cs + CHUNK_BLOCKS).min(blocks.len());
            chunk_bodies.push(emit_chunk_function(
                &blocks[cs..ce],
                cs,
                &plan.pages,
                &vpc_to_target,
                plan,
                has_tiny_back,
                true,
            ));
        }
        let total_chunk_bytes: usize = chunk_bodies.iter().map(|b| b.len() + 5).sum();
        let mut code_sec = Vec::with_capacity(
            b_bswap32.len() + b_mul_s.len() + b_add_s.len() + b_cmp_s.len() + b_run.len() + total_chunk_bytes + 64,
        );
        push_uleb(&mut code_sec, defined_fns as u32);
        for body in [&b_bswap32, &b_mul_s, &b_add_s, &b_cmp_s, &b_run] {
            push_uleb(&mut code_sec, body.len() as u32);
            code_sec.extend_from_slice(body);
        }
        for body in &chunk_bodies {
            push_uleb(&mut code_sec, body.len() as u32);
            code_sec.extend_from_slice(body);
        }
        push_section(out, 10, &code_sec);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_restore_keeps_unchecked_code_writes_visible() {
        let dirty = crate::pages::DirtyPages::new(8192);
        let mut jit = Vr4300Jit::new();
        jit.active_pages.push(JitPageMeta {
            vpage: 0xFFFF_FFFF_8000_0000,
            ppage: 0,
            is_kuseg: false,
        });
        dirty.set_code_clean(0);
        assert!(jit.check_pages_clean(&dirty));
        // An overlay changed code before the target snapshot. Only data changed since.
        dirty.mark_range(0, 4);
        let mut changed = [0; crate::pages::MAX_DIRTY_WORDS];
        changed[0] = 1 << 1;
        assert!(!jit.overlaps_mask(&changed));
        dirty.sync_delta_restore(1, &changed);
        jit.on_delta_restore();
        assert!(!jit.check_pages_clean(&dirty));
    }

    #[test]
    fn emits_compact_single_function_module_for_vr4300_loop() {
        let mut ram = vec![0u8; 4096];
        let prog: [u32; 6] = [
            0x2421_FFFF,
            0xAC41_0000,
            0x1420_FFFD,
            0x2442_0004,
            0x03E0_0008,
            0x0000_0000,
        ];
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let plan = PendingPlan {
            fpu_fr: true,
            has_rdp_guard: false,
            oob_mask: !0xFFF,
            pages: vec![JitPageMeta {
                vpage: 0xFFFF_FFFF_8000_0000,
                ppage: 0,
                is_kuseg: false,
            }],
            block_vpcs: vec![0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_0010],
        };
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(out.len() < 2500, "compact module unexpectedly large: {}", out.len());
    }
}
