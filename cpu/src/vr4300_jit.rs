//! Deterministic single-module VR4300-to-Wasm hot-loop JIT compiler (v5).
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
//! - In-Wasm RSP refill and an interpreter bridge share `e.r`. Only the bridge
//!   spills pinned GPRs to cross an exact device boundary.
//! - Inline 32-bit `MULT`/`MULTU`/`DIV`/`DIVU` and pure-integer in-module IEEE-754
//!   single-precision `MUL.S`/`ADD.S`/`SUB.S`/`C.cond.S`/`ABS.S`/`NEG.S`/`MOV.S`
//!   (ZERO host floating point per `LLP 0001#d1`!).
//! - 100% bit-exact cycle accounting, delay slots, branch-likely annulment,
//!   idle-loop detection, KUSEG TLB validity (`tlb_mask: u64`), dirty-page
//!   tracking, self-modifying code invalidation, and `RDP_GUARD` barriers.

use crate::fpu::{Fpu, FCSR_C, FCSR_WRITABLE};
use crate::idle;
use crate::pages::decode_vr4300;
use core::cell::Cell;

/// Maximum distinct 4 KiB virtual pages referenced by one compiled module (`<= 64` so
/// KUSEG TLB validity fits in a single `u64` `tlb_mask`).
pub const MAX_JIT_PAGES: usize = 64;

/// Maximum hot basic blocks compiled into one L1i-resident Wasm module (`<= 256` blocks;
/// `<= 128` emits a single dispatch function, `129..=256` uses 2 chunks + trampoline).
const MAX_JIT_BLOCKS: usize = 256;

/// Number of basic blocks per Wasm chunk function (`2^CHUNK_SHIFT` = 128 blocks -> single function).
const CHUNK_SHIFT: usize = 7;
const CHUNK_BLOCKS: usize = 1 << CHUNK_SHIFT;

/// Maximum straight-line body instructions per block.
const MAX_BLOCK_BODY: usize = 32;

/// Number of hottest MIPS GPRs pinned permanently in Wasm `i64` locals across `run()`.
const PIN_SLOTS: usize = 10;

/// Direct-mapped virtual-PC -> packed `(is_loop_hdr << 31) | (page_idx << 10) | blk_idx` LUT.
pub const LUT_SIZE: usize = 8192;
pub const LUT_MASK: usize = LUT_SIZE - 1;

/// Direct-mapped 4 KiB L1 data-TLB cache slots appended to `JitLutBlock` (4 KiB).
pub const DATA_TLB_CACHE_SLOTS: usize = 512;
pub const DATA_TLB_CACHE_MASK: usize = DATA_TLB_CACHE_SLOTS - 1;
pub const DATA_TLB_MAX_ENTRIES: usize = crate::tlb::ENTRIES;

/// Compact active-ASID canonical TLB entry scanned in-Wasm on L1 data-TLB miss.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct JitTlbEntry {
    pub cmp_mask: u32,
    pub cmp_key: u32,
    pub offset_mask: u32,
    /// Valid: `(pfn_base & !offset_mask) | dirty_bit(0)`. Invalid (`V == 0`): `2`.
    pub lo0: u32,
    pub lo1: u32,
    pub _pad: u32,
}

/// Contiguous linear-memory block addressed via `L_LUT`: virtual-PC jump LUT followed by
/// the L1 512-slot 4 KiB data-TLB cache and L2 active-ASID compact TLB entry table.
/// Refreshed lazily in `Vr4300Jit::refresh_tlb_mask` whenever `tlb.cache_gen()` changes.
#[repr(C)]
pub struct JitLutBlock {
    pub lut: [u64; LUT_SIZE],
    pub data_tlb_cache: [u64; DATA_TLB_CACHE_SLOTS],
    pub data_tlb_count: u32,
    pub _pad: u32,
    pub data_tlb_entries: [JitTlbEntry; DATA_TLB_MAX_ENTRIES],
}

impl JitLutBlock {
    pub const OFF_DTLB_CACHE: u32 = core::mem::offset_of!(Self, data_tlb_cache) as u32;
    pub const OFF_DTLB_COUNT: u32 = core::mem::offset_of!(Self, data_tlb_count) as u32;
    pub const OFF_DTLB_ENTRIES: u32 = core::mem::offset_of!(Self, data_tlb_entries) as u32;
    pub const ENTRY_STRIDE: u32 = core::mem::size_of::<JitTlbEntry>() as u32;

    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            lut: [0xFFFF_FFFFu64; LUT_SIZE],
            data_tlb_cache: [0xFFFF_FFFFu64; DATA_TLB_CACHE_SLOTS],
            data_tlb_count: 0,
            _pad: 0,
            data_tlb_entries: [JitTlbEntry::default(); DATA_TLB_MAX_ENTRIES],
        })
    }

    /// Writable base pointer with provenance over the entire `JitLutBlock` (LUT + L1/L2
    /// data-TLB tables). Compiled Wasm reads `lut` and `data_tlb_entries` and writes L1
    /// fills into `data_tlb_cache` strictly during one `jit_fn` invocation while Rust holds
    /// no live references into `JitLutBlock` (and host `oc_cpu_jit_*` helpers never touch
    /// `self.cpu_jit.lut`).
    #[inline(always)]
    pub fn as_ptr(&mut self) -> *mut u64 {
        core::ptr::addr_of_mut!(*self) as *mut u64
    }
}

/// Per-page safe-store table coverage (up to 8 MiB RDRAM = 2048 4 KiB pages).
pub const SAFE_MAP_PAGES: usize = 2048;
/// Fine-grained 1 KiB sub-block shift (`1 << 10 = 1024` bytes = 256 MIPS instructions =
/// 4 `u64` words of each page's 1024-bit compiled-code bitmap; 4 KiB table for 4 MiB RDRAM).
pub const SAFE_MAP_SHIFT: usize = 10;
/// Number of 1 KiB sub-blocks per 4 KiB page (`4`).
pub const SAFE_MAP_SUBS_PER_PAGE: usize = 1 << (12 - SAFE_MAP_SHIFT);
/// Total byte length of `safe_store_map` (`2048 * 4 = 8 KiB` covering 8 MiB RDRAM).
pub const SAFE_MAP_LEN: usize = SAFE_MAP_PAGES * SAFE_MAP_SUBS_PER_PAGE;

/// Profiling hash table size (distinct sampled PCs).
const PROF_PC_TABLE_SIZE: usize = 4096;

/// Number of frames to uniformly sample PCs before compiling the initial hot-loop module.
const PROFILE_FRAMES: u32 = 6;
/// Single-frame profiling window used for deterministic phase-change re-profiling
/// (extends automatically if the frame is quiet and collects fewer than 200 samples).
const REPROFILE_FRAMES: u32 = 1;
/// Maximum deterministic phase-change re-profile attempts per session (allows boot ->
/// logo -> title -> gameplay transitions while bounding compile churn via backoff).
const MAX_REPROFILE_ATTEMPTS: u32 = 5;
/// Initial cooldown in emulated frames between dead-module phase-change re-profiles.
const INIT_REPROFILE_COOLDOWN: u32 = 24;
/// Initial cooldown in emulated frames after detaching an unprofitable early-phase module.
#[cfg(any(test, target_arch = "wasm32"))]
const PAUSE_INIT_COOLDOWN: u32 = 120;
/// Maximum backed-off cooldown in emulated frames when re-profiling finds no better module.
const MAX_REPROFILE_COOLDOWN: u32 = 720;
/// Cold-module miss threshold over a cooldown window (when active module has gone cold
/// after a boot/decompression/overlay transition).
const DEAD_REPROFILE_MISSES: u32 = 4_000;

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
    pub cop0_status: u32,
    pub cop0_cause: u32,
    pub cop0_compare: u32,
    pub cop0_count: u32,
    pub cop0_epc: u32,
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
            cop0_status: 0,
            cop0_cause: 0,
            cop0_compare: 0,
            cop0_count: 0,
            cop0_epc: 0,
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
    pub const OFF_COP0_STATUS: u32 = core::mem::offset_of!(Self, cop0_status) as u32;
    pub const OFF_COP0_CAUSE: u32 = core::mem::offset_of!(Self, cop0_cause) as u32;
    pub const OFF_COP0_COMPARE: u32 = core::mem::offset_of!(Self, cop0_compare) as u32;
    pub const OFF_COP0_COUNT: u32 = core::mem::offset_of!(Self, cop0_count) as u32;
    pub const OFF_COP0_EPC: u32 = core::mem::offset_of!(Self, cop0_epc) as u32;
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
    idle_hits: u32,
}

#[derive(Clone, Debug)]
struct PendingPlan {
    fpu_fr: bool,
    has_rdp_guard: bool,
    has_tlb: bool,
    prefer_idle: bool,
    oob_mask: u64,
    pages: Vec<JitPageMeta>,
    /// Exact 1024-bit compiled-instruction word bitmap per page in `pages`.
    page_word_masks: Vec<[u64; 16]>,
    block_vpcs: Vec<u64>,
    blocks: Vec<HotBlock>,
}

fn compute_page_word_masks(page_count: usize, blocks: &[HotBlock]) -> Vec<[u64; 16]> {
    let mut masks = vec![[0u64; 16]; page_count];
    for b in blocks {
        let start_wi = ((b.start_vpc as usize) >> 2) & 1023;
        let end_wi = (start_wi + b.max_steps()).min(1024);
        let m = &mut masks[b.page_idx];
        for wi in start_wi..end_wi {
            m[wi >> 6] |= 1u64 << (wi & 63);
        }
    }
    masks
}

/// Merge surviving unmodified blocks from `prev` into `plan` (keeping a single-chunk
/// plan within `CHUNK_BLOCKS` so merging never introduces multi-chunk trampoline overhead,
/// and capping multi-chunk plans at `MAX_JIT_BLOCKS`) so intermittent hot loops are preserved
/// across phase transitions.
fn merge_surviving_plan(plan: &mut PendingPlan, prev: &PendingPlan) {
    let cap = if plan.blocks.len() <= CHUNK_BLOCKS {
        CHUNK_BLOCKS
    } else {
        MAX_JIT_BLOCKS
    };
    if plan.blocks.len() >= cap {
        return;
    }
    let mut added = false;
    for blk in &prev.blocks {
        if plan.blocks.len() >= cap {
            break;
        }
        if plan.blocks.iter().any(|b| b.start_vpc == blk.start_vpc) {
            continue;
        }
        let pm = prev.pages[blk.page_idx];
        let dst_pi = match plan.pages.iter().position(|p| p.vpage == pm.vpage) {
            Some(pi) => {
                if plan.pages[pi].ppage != pm.ppage {
                    continue;
                }
                pi
            }
            None => {
                if plan.pages.len() >= MAX_JIT_PAGES {
                    continue;
                }
                let pi = plan.pages.len();
                plan.pages.push(pm);
                pi
            }
        };
        let mut nb = blk.clone();
        nb.page_idx = dst_pi;
        plan.blocks.push(nb);
        added = true;
    }
    if added {
        plan.has_tlb |= plan.pages.iter().any(|p| p.is_kuseg);
        shell_sort_by(&mut plan.blocks, |a, b| a.start_vpc < b.start_vpc);
        plan.blocks.dedup_by_key(|b| b.start_vpc);
        plan.block_vpcs = plan.blocks.iter().map(|b| b.start_vpc).collect();
        plan.page_word_masks = compute_page_word_masks(plan.pages.len(), &plan.blocks);
    }
}

/// Cumulative host diagnostics. The governor compares deltas over 512 entries.
#[derive(Clone, Copy, Default)]
pub(crate) struct Residency {
    pub entries: u64,
    pub refills: u64,
    pub bridges: u64,
    pub bridge_steps: u64,
    pub aborts: u64,
    pub parks: u64,
    pub resumes: u64,
    pub cross_chunk: u64,
}

/// Transient VR4300 JIT profiler + active module state on `Machine`.
/// Never serialized into snapshots or checkpoints.
pub struct Vr4300Jit {
    pub collecting: bool,
    prof_frames_left: u32,
    prof_total: u32,
    prof_weight: u64,
    prof_idle_weight: u64,
    prof_tick: u32,
    prof_slots: Box<[ProfPcSlot; PROF_PC_TABLE_SIZE]>,
    pub pending_hash: u64,
    pending_plan: Option<PendingPlan>,
    /// Most recently attached plan + hash, preserved across restore-driven invalidations
    /// so rollback replay re-offers it from host cache if live RAM still matches.
    last_plan: Option<(PendingPlan, u64)>,
    /// Most recent module that passed a 512-entry profitability check, so a
    /// speculative phase-change re-profile that fails profitability rolls back instantly
    /// from the host's Wasm cache instead of detaching JIT for a long cooldown.
    prev_profitable: Option<(PendingPlan, u64)>,
    /// Deterministic history of unprofitable/rejected module hashes and sorted code-page
    /// sets so cooldown re-profiles never recompile the same unprofitable gameplay code
    /// mid-game (cleared on SMC invalidation; never serialized).
    rejected_hashes: Vec<u64>,
    rejected_pages: Vec<Vec<(u64, usize)>>,
    /// True during initial boot or post-SMC profiling when dense 64-step burst sampling is
    /// desired; cleared once a module attaches or enters cooldown so mid-game re-profiles
    /// never choke `max_burst` to 64 steps.
    dense_profile: bool,
    /// Active attached Wasm `__indirect_function_table` index (`0` = none).
    pub fn_idx: u32,
    pub active_hash: u64,
    pub active_fpu_fr: bool,
    pub active_has_rdp_guard: bool,
    pub active_has_tlb: bool,
    pub active_prefer_idle: bool,
    pub rdp_guard_seen: bool,
    pub tlb_seen: bool,
    pub active_pages: Vec<JitPageMeta>,
    /// Merged 1024-bit compiled-instruction word masks per watched physical 4 KiB page.
    /// Every 4 `u64` words cover one 1 KiB sub-block (`SAFE_MAP_SHIFT = 10`), so non-compiled
    /// 1 KiB `.data` regions on mixed `.text+.data` pages stay on the fast inline store
    /// path (`safe_store_map[phys >> 10] == 1`) with zero extra Wasm branches while any store
    /// into a sub-block containing compiled instructions hits `oc_cpu_jit_store_slow`.
    pub watched_phys_masks: Vec<(usize, [u64; 16])>,
    pub jit_traps: Vec<(usize, usize)>,
    pub jit_check_epoch: u32,
    /// Fine-grained 1 KiB safe-store byte table (`1` = safe inline store: page already
    /// dirty, `!code_clean`, zero compiled instructions in this 1 KiB sub-block, and
    /// no overlapping RDP/AI hazard).
    pub safe_store_map: Box<[u8; SAFE_MAP_LEN]>,
    pub safe_map_key: (u32, usize, usize, usize, usize, usize, usize),
    /// Fast-path generation: equals `safe_gen` whenever `c_len == 0 && z_len == 0` and
    /// `safe_map_ai_lo..=safe_map_ai_hi` bounds the cleared AI hazard range (`0..0` when
    /// no AI hazard is active). Keeps `sync_safe_store_map` inline check to 4 ops.
    safe_map_fast_gen: u32,
    safe_map_ai_lo: usize,
    safe_map_ai_hi: usize,
    /// True if `safe_store_map` may contain any non-zero byte (avoids redundant wipes across
    /// back-to-back invalidations/restores).
    safe_map_nonempty: bool,
    /// Cached bitmask of active pages NOT overlapping active RDP_GUARD buffers.
    pub rdp_page_mask: u64,
    pub rdp_mask_key: (usize, usize, usize, usize),
    pub tlb_mask: u64,
    pub tlb_mask_gen: u32,
    /// Transient in-Wasm RSP chunk refill state (valid strictly during one `jit_fn` call).
    pub rsp_cache_ptr: usize,
    pub rsp_rem_cap: u32,
    pub wasm_done: u32,
    pub wasm_committed: u32,
    pub rsp_chunk_rem: u32,
    pub bridge_done: u32,
    pub bridge_mask: u64,
    tlb_reprofile_tried: bool,
    /// Direct-mapped virtual-PC lookup table + inline KUSEG data-TLB cache block.
    pub lut: Box<JitLutBlock>,
    pub buf: Vec<u8>,
    pub hits: u32,
    pub misses: u32,
    pub(crate) residency: Residency,
    cost_base: Residency,
    steps_base: u64,
    park_left: u32,
    parks: u8,
    /// Per-burst `lookup_vpc` miss counter accumulated deterministically between frames.
    lookup_misses: Cell<u32>,
    /// Rolling-window counters for deterministic phase-change re-profiling.
    win_misses: u32,
    win_hits_base: u32,
    win_steps_base: u64,
    attach_steps_base: u64,
    frames_since_reprofile: u32,
    reprofile_cooldown: u32,
    reprofile_attempts: u32,
    no_plan_cooldown: u32,
    no_plan_wait: u32,
    pause_cooldown: u32,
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
            prof_weight: 0,
            prof_idle_weight: 0,
            prof_tick: 0,
            prof_slots: Box::new([ProfPcSlot::default(); PROF_PC_TABLE_SIZE]),
            pending_hash: 0,
            pending_plan: None,
            last_plan: None,
            prev_profitable: None,
            rejected_hashes: Vec::new(),
            rejected_pages: Vec::new(),
            dense_profile: true,
            fn_idx: 0,
            active_hash: 0,
            active_fpu_fr: true,
            active_has_rdp_guard: false,
            active_has_tlb: false,
            active_prefer_idle: false,
            rdp_guard_seen: false,
            tlb_seen: false,
            active_pages: Vec::new(),
            watched_phys_masks: Vec::new(),
            jit_traps: Vec::new(),
            jit_check_epoch: 0,
            safe_store_map: Box::new([0u8; SAFE_MAP_LEN]),
            safe_map_key: (u32::MAX, usize::MAX, 0, usize::MAX, 0, usize::MAX, 0),
            safe_map_fast_gen: 0,
            safe_map_ai_lo: 0,
            safe_map_ai_hi: 0,
            safe_map_nonempty: false,
            rdp_page_mask: u64::MAX,
            rdp_mask_key: (usize::MAX, 0, 0, 0),
            tlb_mask: 0,
            tlb_mask_gen: 0,
            rsp_cache_ptr: 0,
            rsp_rem_cap: 0,
            wasm_done: 0,
            wasm_committed: 0,
            rsp_chunk_rem: 0,
            bridge_done: 0,
            bridge_mask: 0,
            tlb_reprofile_tried: false,
            lut: JitLutBlock::new_boxed(),
            buf: Vec::new(),
            hits: 0,
            misses: 0,
            residency: Residency::default(),
            cost_base: Residency::default(),
            steps_base: 0,
            park_left: 0,
            parks: 0,
            lookup_misses: Cell::new(0),
            win_misses: 0,
            win_hits_base: 0,
            win_steps_base: 0,
            attach_steps_base: 0,
            frames_since_reprofile: 0,
            reprofile_cooldown: INIT_REPROFILE_COOLDOWN,
            reprofile_attempts: 0,
            no_plan_cooldown: 0,
            no_plan_wait: 0,
            pause_cooldown: 0,
            recompiles: 0,
            jit_steps: 0,
            active_blocks: 0,
            exit_counts: [0; 8],
            ctx: CpuJitCtx::default(),
        }
    }

    fn detach_active(&mut self, dirty: &crate::pages::DirtyPages) {
        self.fn_idx = 0;
        self.active_hash = 0;
        self.active_pages.clear();
        self.watched_phys_masks.clear();
        self.pending_hash = 0;
        self.pending_plan = None;
        self.lut.lut.fill(0xFFFF_FFFFu64);
        if self.lut.data_tlb_count != 0 {
            self.lut.data_tlb_cache.fill(0xFFFF_FFFFu64);
            self.lut.data_tlb_count = 0;
        }
        self.tlb_mask = 0;
        self.tlb_mask_gen = 0;
        if self.safe_map_nonempty {
            self.safe_store_map.fill(0);
            self.safe_map_nonempty = false;
        }
        self.safe_map_key = (u32::MAX, usize::MAX, 0, usize::MAX, 0, usize::MAX, 0);
        self.safe_map_fast_gen = 0;
        self.safe_map_ai_lo = 0;
        self.safe_map_ai_hi = 0;
        self.rdp_page_mask = u64::MAX;
        self.rdp_mask_key = (usize::MAX, 0, 0, 0);
        self.hits = 0;
        self.misses = 0;
        self.cost_base = self.residency;
        self.steps_base = self.jit_steps;
        self.park_left = 0;
        self.parks = 0;
        self.lookup_misses.set(0);
        self.win_misses = 0;
        self.win_hits_base = 0;
        self.win_steps_base = self.jit_steps;
        self.attach_steps_base = self.jit_steps;
        self.frames_since_reprofile = 0;
        self.active_blocks = 0;
        self.active_prefer_idle = false;
        dirty.clear_jit_watched();
    }

    pub(crate) fn invalidate(&mut self, dirty: &crate::pages::DirtyPages) {
        self.last_plan = None;
        self.prev_profitable = None;
        self.rejected_hashes.clear();
        self.rejected_pages.clear();
        self.dense_profile = true;
        self.no_plan_wait = 0;
        self.no_plan_cooldown = 0;
        self.pause_cooldown = 0;
        self.reprofile_cooldown = INIT_REPROFILE_COOLDOWN;
        self.reprofile_attempts = 0;
        self.tlb_reprofile_tried = false;
        self.detach_active(dirty);
        self.reset_profiler();
    }

    /// True only during initial boot or post-SMC profiling before any module attaches or
    /// enters cooldown backoff. Mid-game re-profiles avoid capping `max_burst` to 64 steps
    /// so steady gameplay frames never suffer profiler-induced slowdowns.
    #[inline(always)]
    pub(crate) fn is_initial_profile(&self) -> bool {
        self.dense_profile
    }

    /// Restore-driven invalidation: detaches active Wasm code and clears watched pages,
    /// but preserves `last_plan` so the next `on_frame_begin` can immediately re-offer it
    /// from the host's module cache if live RAM still matches its hash (avoiding 64-step
    /// profiler throttling during 4-tick rollback replay).
    pub(crate) fn invalidate_for_restore(&mut self, dirty: &crate::pages::DirtyPages) {
        self.detach_active(dirty);
        if self.last_plan.is_some() {
            self.collecting = false;
        } else {
            self.reset_profiler();
        }
    }

    fn record_rejected_page_sig(&mut self, mut sig: Vec<(u64, usize)>) {
        if sig.is_empty() {
            return;
        }
        shell_sort_by(&mut sig, |a, b| a < b);
        sig.dedup();
        if !self.rejected_pages.iter().any(|p| p == &sig) {
            if self.rejected_pages.len() >= 8 {
                self.rejected_pages.remove(0);
            }
            self.rejected_pages.push(sig);
        }
    }

    fn record_rejected_plan(&mut self, hash: u64, pages: &[JitPageMeta]) {
        if hash != 0 && !self.rejected_hashes.contains(&hash) {
            if self.rejected_hashes.len() >= 16 {
                self.rejected_hashes.remove(0);
            }
            self.rejected_hashes.push(hash);
        }
        if !pages.is_empty() {
            let sig: Vec<(u64, usize)> = pages.iter().map(|p| (p.vpage, p.ppage)).collect();
            self.record_rejected_page_sig(sig);
        }
    }

    fn matches_rejected_sig(&self, sig: &[(u64, usize)]) -> bool {
        if sig.is_empty() || self.rejected_pages.is_empty() {
            return false;
        }
        let denom = sig.len().max(1);
        for rej in &self.rejected_pages {
            let mut shared = 0usize;
            let mut i = 0usize;
            let mut j = 0usize;
            while i < sig.len() && j < rej.len() {
                if sig[i] == rej[j] {
                    shared += 1;
                    i += 1;
                    j += 1;
                } else if sig[i] < rej[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            if shared * 2 >= denom {
                return true;
            }
        }
        false
    }

    fn matches_rejected_plan(&self, hash: u64, pages: &[JitPageMeta]) -> bool {
        if hash != 0 && self.rejected_hashes.contains(&hash) {
            return true;
        }
        if pages.is_empty() || self.rejected_pages.is_empty() {
            return false;
        }
        let mut sig: Vec<(u64, usize)> = pages.iter().map(|p| (p.vpage, p.ppage)).collect();
        shell_sort_by(&mut sig, |a, b| a < b);
        sig.dedup();
        self.matches_rejected_sig(&sig)
    }

    /// Extract the top sampled `(vpage, ppage)` pages (up to 16) in deterministic sorted order
    /// for cheap O(samples) phase-fingerprint comparison before running `select_hot_blocks`.
    fn top_sampled_page_sig(&self, ram_len: usize, cap: usize) -> Vec<(u64, usize)> {
        let mut counts: Vec<(u32, u64, usize)> = Vec::new();
        for s in self.prof_slots.iter() {
            if s.hits == 0 || s.ppage + 4096 > ram_len {
                continue;
            }
            let vp = s.vpc & !0xFFF;
            if let Some(e) = counts.iter_mut().find(|e| e.1 == vp && e.2 == s.ppage) {
                e.0 = e.0.saturating_add(s.hits);
            } else {
                counts.push((s.hits, vp, s.ppage));
            }
        }
        shell_sort_by(&mut counts, |a, b| {
            a.0 > b.0 || (a.0 == b.0 && (a.1 < b.1 || (a.1 == b.1 && a.2 < b.2)))
        });
        counts.truncate(cap);
        let mut sig: Vec<(u64, usize)> = counts.into_iter().map(|(_, vp, pp)| (vp, pp)).collect();
        shell_sort_by(&mut sig, |a, b| a < b);
        sig.dedup();
        sig
    }

    #[inline(never)]
    fn copy_last_plan(&self) -> Option<(PendingPlan, u64)> {
        self.last_plan.clone()
    }

    // @ref LLP 0002#d1 — fixed emulated costs, independent of host speed.
    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn check_profitability(&mut self) -> bool {
        if self.hits == 0 || self.hits & 511 != 0 {
            return false;
        }
        let old = self.cost_base;
        let now = self.residency;
        let d_refills = now.refills - old.refills;
        let d_bridges = now.bridges - old.bridges;
        let d_aborts = now.aborts - old.aborts;
        let entry_cost = if self.active_prefer_idle && (d_refills | d_bridges | d_aborts) == 0 {
            64
        } else {
            150
        };
        let cost = entry_cost * 512
            + 30 * d_refills
            + 100 * d_bridges
            + (now.bridge_steps - old.bridge_steps)
            + 100 * d_aborts;
        let steps = self.jit_steps - self.steps_base;
        self.steps_base = self.jit_steps;
        self.cost_base = now;
        if steps < cost + cost / 4 {
            return true;
        }
        self.parks = 0;
        self.pause_cooldown = 0;
        if self.prev_profitable.as_ref().map(|p| p.1) != Some(self.active_hash) {
            self.prev_profitable = self.copy_last_plan();
        }
        false
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn park(
        &mut self,
        ram: &[u8],
        dirty: &crate::pages::DirtyPages,
        icache: &mut crate::pages::ICache,
    ) {
        icache.invalidate_v2s();
        if self.parks >= 3 {
            icache.clear_jit_traps(&mut self.jit_traps, ram);
            // A once-profitable module can itself go cold. Never re-offer it to itself.
            if self.prev_profitable.as_ref().map(|p| p.1) == Some(self.active_hash) {
                self.prev_profitable = None;
            }
            self.pause_for_cooldown(dirty);
            return;
        }
        // clear_jit_traps consumes its list. Keep the original for rearm_traps.
        icache.clear_jit_traps(&mut self.jit_traps.clone(), ram);
        self.park_left = (30 << self.parks).min(480);
        self.parks += 1;
        self.residency.parks += 1;
        self.collecting = false;
    }

    /// Check the watched epoch *before* rearm_traps acknowledges it.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn tick_park(
        &mut self,
        ram: &[u8],
        dirty: &crate::pages::DirtyPages,
        icache: &mut crate::pages::ICache,
    ) -> bool {
        if self.park_left != 0 {
            self.park_left -= 1;
            if self.park_left == 0 {
                if self.check_pages_clean(dirty) {
                    self.rearm_traps(ram, dirty, icache);
                } else {
                    self.jit_traps.clear();
                }
            }
        }
        self.park_left == 0 && self.fn_idx != 0
    }

    /// Detach an unprofitable early-phase module and schedule a deterministic frame-counted
    /// cooldown + re-profile cycle (never permanently disabling JIT for the session and never
    /// consulting wall-clock time, per `LLP 0001#d2` and `LLP 0002#d1`). If this module
    /// replaced an earlier proven-profitable module, restore that module from host cache
    /// instead of blacking out JIT for a cooldown window.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn pause_for_cooldown(&mut self, dirty: &crate::pages::DirtyPages) {
        let rej_hash = self.active_hash;
        let rej_pages = self.active_pages.clone();
        self.record_rejected_plan(rej_hash, &rej_pages);
        if let Some(prev) = self.prev_profitable.take() {
            self.detach_active(dirty);
            self.last_plan = Some(prev);
            self.collecting = false;
            self.reprofile_cooldown = self
                .reprofile_cooldown
                .max(120)
                .saturating_mul(2)
                .min(MAX_REPROFILE_COOLDOWN);
            return;
        }
        self.last_plan = None;
        self.detach_active(dirty);
        self.collecting = false;
        let next = if self.pause_cooldown == 0 {
            PAUSE_INIT_COOLDOWN
        } else {
            self.pause_cooldown
                .saturating_mul(2)
                .min(MAX_REPROFILE_COOLDOWN)
        };
        self.pause_cooldown = next;
        self.no_plan_wait = next;
    }

    /// Return the merged 1024-bit compiled-instruction word mask for watched physical page `pg`.
    #[inline]
    pub(crate) fn watched_phys_mask(&self, pg: usize) -> Option<&[u64; 16]> {
        self.watched_phys_masks
            .iter()
            .find_map(|(p, m)| (*p == pg).then_some(m))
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

    /// True if live RAM matches every compiled instruction word of the active attached plan.
    #[inline]
    pub(crate) fn active_code_unchanged(&self, ram: &[u8]) -> bool {
        if self.fn_idx == 0 || self.active_hash == 0 {
            return false;
        }
        let Some((ref plan, saved_hash)) = self.last_plan else {
            return false;
        };
        saved_hash == self.active_hash && hash_plan(ram, plan) == self.active_hash
    }

    /// Re-arm `ICache` JIT loop-header traps after a delta restore touched a shared
    /// `.text+.data` page whose compiled instruction words remained identical.
    #[inline]
    pub(crate) fn rearm_traps(
        &mut self,
        ram: &[u8],
        dirty: &crate::pages::DirtyPages,
        icache: &mut crate::pages::ICache,
    ) {
        if self.jit_traps.is_empty() {
            return;
        }
        let ensure_pgs: Vec<usize> = self.active_pages.iter().map(|p| p.ppage >> 12).collect();
        let traps = core::mem::take(&mut self.jit_traps);
        icache.set_jit_traps(&ensure_pgs, traps, &mut self.jit_traps, ram, dirty);
        self.jit_check_epoch = dirty.jit_epoch();
    }

    /// Refresh transient derived caches after a delta snapshot restore that preserved code pages.
    #[inline]
    pub fn on_delta_restore(&mut self) {
        // An earlier write may still need validation even if the restore touched
        // only unrelated data. Only check_pages_clean can acknowledge that epoch.
        self.tlb_mask = 0;
        self.tlb_mask_gen = 0;
        if self.lut.data_tlb_count != 0 {
            self.lut.data_tlb_cache.fill(0xFFFF_FFFFu64);
            self.lut.data_tlb_count = 0;
        }
        // Defer the `safe_store_map` clear to the next `sync_safe_store_map`, which
        // clears only the active `ram_len >> SAFE_MAP_SHIFT` prefix once (avoiding an
        // eager 8 KiB wipe followed immediately by another 4 KiB wipe).
        self.safe_map_key = (u32::MAX, usize::MAX, 0, usize::MAX, 0, usize::MAX, 0);
        self.safe_map_fast_gen = 0;
        self.safe_map_ai_lo = 0;
        self.safe_map_ai_hi = 0;
        self.rdp_page_mask = u64::MAX;
        self.rdp_mask_key = (usize::MAX, 0, 0, 0);
    }

    pub fn reset_profiler(&mut self) {
        self.reset_profiler_with(PROFILE_FRAMES);
    }

    fn reset_profiler_with(&mut self, frames: u32) {
        self.collecting = true;
        self.prof_frames_left = frames;
        self.prof_total = 0;
        self.prof_weight = 0;
        self.prof_idle_weight = 0;
        self.prof_tick = 0;
        for s in self.prof_slots.iter_mut() {
            s.vpc = 0;
            s.ppage = 0;
            s.hits = 0;
            s.idle_hits = 0;
        }
    }

    /// Ensure `safe_store_map` is synchronized with `dirty.safe_store_gen()`, `rdp_guard`,
    /// and the active AI DMA buffer. Quantizes hazard bounds to 4 KiB page ranges and clears
    /// only newly overlapping hazard pages when `safe_gen` is unchanged, avoiding full-map
    /// wipes as AI DMA advances by 4 bytes per audio sample.
    #[inline(always)]
    pub fn sync_safe_store_map(
        &mut self,
        safe_gen: u32,
        ram_len: usize,
        c_lo: usize,
        c_len: usize,
        z_lo: usize,
        z_len: usize,
        ai_lo: usize,
        ai_len: usize,
    ) {
        if safe_gen != 0
            && safe_gen == self.safe_map_fast_gen
            && (c_len | z_len) == 0
            && if ai_len == 0 {
                self.safe_map_ai_hi == 0
            } else {
                (ai_lo & !7) >= self.safe_map_ai_lo
                    && (ai_lo.saturating_add(ai_len).saturating_add(7) & !7) <= self.safe_map_ai_hi
            }
        {
            return;
        }
        self.sync_safe_store_map_slow(safe_gen, ram_len, c_lo, c_len, z_lo, z_len, ai_lo, ai_len);
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn sync_safe_store_map_slow(
        &mut self,
        safe_gen: u32,
        ram_len: usize,
        c_lo: usize,
        c_len: usize,
        z_lo: usize,
        z_len: usize,
        ai_lo: usize,
        ai_len: usize,
    ) {
        let page_range = |lo: usize, len: usize| -> (usize, usize) {
            if len == 0 {
                (usize::MAX, 0)
            } else {
                let p0 = lo >> 12;
                let p1 = ((lo + len - 1) >> 12).min(SAFE_MAP_PAGES - 1);
                if p0 <= p1 { (p0, p1) } else { (usize::MAX, 0) }
            }
        };
        let (c0, c1) = page_range(c_lo, c_len);
        let (z0, z1) = page_range(z_lo, z_len);
        let (a0, a1) = if ai_len == 0 {
            (usize::MAX, 0)
        } else {
            let lo = ai_lo & !7;
            let hi = (ai_lo + ai_len + 7) & !7;
            let p0 = lo >> 12;
            let p1 = ((hi - 1) >> 12).min(SAFE_MAP_PAGES - 1);
            if p0 <= p1 { (p0, p1) } else { (usize::MAX, 0) }
        };
        let key = (safe_gen, c0, c1, z0, z1, a0, a1);
        if key == self.safe_map_key {
            return;
        }
        if safe_gen != self.safe_map_key.0 {
            if self.safe_map_nonempty {
                let active_subs = (ram_len >> SAFE_MAP_SHIFT).min(SAFE_MAP_LEN);
                self.safe_store_map[..active_subs].fill(0);
            }
        } else if self.safe_map_nonempty {
            // `safe_gen` is unchanged, so every `1` entry already satisfies
            // `!code_clean && non_compiled_subblock && dirty`; only clear pages overlapping
            // the newly active RDP/AI hazard ranges.
            for (p0, p1) in [(c0, c1), (z0, z1), (a0, a1)] {
                if p0 <= p1 {
                    let s0 = p0 * SAFE_MAP_SUBS_PER_PAGE;
                    let s1 = (p1 + 1) * SAFE_MAP_SUBS_PER_PAGE;
                    self.safe_store_map[s0..s1].fill(0);
                }
            }
        }
        // Any subsequent burst may populate entries via `safe_map_ptr` directly.
        self.safe_map_nonempty = true;
        self.safe_map_key = key;
        if (c_len | z_len) == 0 && (ai_len == 0 || (a0 <= a1 && a1 < SAFE_MAP_PAGES)) {
            self.safe_map_fast_gen = safe_gen;
            if ai_len == 0 {
                self.safe_map_ai_lo = 0;
                self.safe_map_ai_hi = 0;
            } else {
                self.safe_map_ai_lo = a0 << 12;
                self.safe_map_ai_hi = (a1 + 1) << 12;
            }
        } else {
            self.safe_map_fast_gen = 0;
            self.safe_map_ai_lo = 0;
            self.safe_map_ai_hi = 0;
        }
    }

    /// Sample PC `(vpc, ppage)` weighted by retired burst instructions `weight`.
    #[inline]
    pub fn sample_pc(&mut self, vpc: u64, ppage: usize, weight: u32, rsp_idle: bool) {
        if !self.collecting {
            return;
        }
        let w = weight.max(1);
        let iw = if rsp_idle { w } else { 0 };
        self.prof_tick = self.prof_tick.wrapping_add(1);
        let h = (((vpc >> 2) ^ (vpc >> 13)) as usize) & (PROF_PC_TABLE_SIZE - 1);
        for probe in 0..8 {
            let slot = &mut self.prof_slots[(h + probe) & (PROF_PC_TABLE_SIZE - 1)];
            if slot.hits == 0 {
                slot.vpc = vpc;
                slot.ppage = ppage;
                slot.hits = w;
                slot.idle_hits = iw;
                break;
            } else if slot.vpc == vpc && slot.ppage == ppage {
                slot.hits = slot.hits.saturating_add(w);
                slot.idle_hits = slot.idle_hits.saturating_add(iw);
                break;
            }
        }
        self.prof_total = self.prof_total.saturating_add(1);
        self.prof_weight = self.prof_weight.saturating_add(u64::from(w));
        self.prof_idle_weight = self.prof_idle_weight.saturating_add(u64::from(iw));
    }

    /// Fast O(1) LUT probe for a canonical, 4-byte-aligned 32-bit virtual PC.
    /// Returns `Some(packed_target)` where `page = (t >> 10) & 63`, `blk = t & 1023`.
    #[inline(always)]
    pub fn lookup_vpc(&self, vpc: u64) -> Option<u32> {
        let lo = vpc as u32;
        if (lo & 3) != 0 || lo as i32 as i64 as u64 != vpc {
            self.lookup_misses.set(self.lookup_misses.get().saturating_add(1));
            return None;
        }
        let slot = (((lo >> 2) ^ (lo >> 13)) as usize) & LUT_MASK;
        let entry = self.lut.lut[slot];
        if (entry as u32) == lo {
            let hi = (entry >> 32) as u32;
            if (hi & 0x4000_0000) != 0 {
                return Some(hi & 0x3FFF_FFFF);
            }
        }
        self.lookup_misses.set(self.lookup_misses.get().saturating_add(1));
        None
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn record_resume(&mut self, start: u64, target: u32) {
        self.residency.resumes += 1;
        if self.active_blocks > CHUNK_BLOCKS as u32 {
            let lo = start as u32;
            let entry = self.lut.lut[(((lo >> 2) ^ (lo >> 13)) as usize) & LUT_MASK];
            let chunk = |packed: u32| (packed & 1023) >> CHUNK_SHIFT;
            if entry as u32 == lo && chunk((entry >> 32) as u32) != chunk(target) {
                self.residency.cross_chunk += 1;
            }
        }
    }

    /// Fast O(1) check whether `vpc` is a compiled hot loop header (bit 63 set in LUT entry).
    #[inline(always)]
    pub fn is_loop_header(&self, vpc: u64) -> bool {
        let lo = vpc as u32;
        if (lo & 3) != 0 || lo as i32 as i64 as u64 != vpc {
            return false;
        }
        let slot = (((lo >> 2) ^ (lo >> 13)) as usize) & LUT_MASK;
        let entry = self.lut.lut[slot];
        (entry as u32) == lo && (entry >> 63) != 0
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
        if self.park_left != 0 {
            return false;
        }
        if rdp_guard_now {
            self.rdp_guard_seen = true;
        }
        let new_misses = self.lookup_misses.replace(0);
        if new_misses != 0 {
            self.misses = self.misses.saturating_add(new_misses);
            self.win_misses = self.win_misses.saturating_add(new_misses);
        }
        // Re-offer preserved plan immediately after a restore-driven invalidation if live RAM
        // and execution mode still match its hash; otherwise fall back to normal profiling.
        if self.fn_idx == 0 && self.pending_hash == 0 {
            if let Some((plan, saved_hash)) = self.copy_last_plan() {
                if plan.fpu_fr == fpu_fr
                    && (!self.rdp_guard_seen || plan.has_rdp_guard)
                    && (!self.tlb_seen || plan.has_tlb)
                    && hash_plan(ram, &plan) == saved_hash
                {
                    self.pending_plan = Some(plan);
                    self.pending_hash = saved_hash;
                    self.collecting = false;
                    return false;
                }
                self.last_plan = None;
                self.reset_profiler();
                return true;
            }
            if !self.collecting && self.no_plan_wait > 0 {
                self.no_plan_wait -= 1;
                if self.no_plan_wait == 0 {
                    self.reset_profiler_with(REPROFILE_FRAMES);
                    return true;
                }
                return false;
            }
        }
        // Deterministic multi-phase re-profiling (strictly driven by emulated frame, hit,
        // step, and burst-miss counters — never wall-clock time):
        // 1. Fast zero-hit boot escape: if a freshly attached module has NEVER been entered
        //    (`self.hits == 0`) after 4 emulated frames with >= 8,000 misses, re-profile immediately.
        // 2. Dead-module phase-change detection: even after early boot (`jit_steps >= 50_000`),
        //    if the active module goes completely cold over a full cooldown window (`win_hits == 0`
        //    with >= `DEAD_REPROFILE_MISSES`, or `>= 24_000` misses over a >= 120-frame
        //    confirmation window once `jit_steps >= 50_000` so 1-second logo/title transitions
        //    never evict a proven module), re-profile and merge surviving loops.
        if !self.collecting && self.pending_hash == 0 && self.fn_idx != 0 {
            self.frames_since_reprofile = self.frames_since_reprofile.saturating_add(1);
            // Late TLB activation: a module compiled without TLB guards cannot execute once
            // TLB mappings appear (and `can_enter_cpu_jit` skips `lookup_vpc`, so miss-based
            // detection would never fire). Always allow the first mandatory TLB re-profile
            // even if ordinary `reprofile_attempts` are exhausted; gate subsequent retries
            // on both `reprofile_attempts < MAX_REPROFILE_ATTEMPTS` and `reprofile_cooldown`.
            if self.tlb_seen
                && !self.active_has_tlb
                && (!self.tlb_reprofile_tried
                    || (self.reprofile_attempts < MAX_REPROFILE_ATTEMPTS
                        && self.frames_since_reprofile >= self.reprofile_cooldown))
            {
                let first_try = !self.tlb_reprofile_tried;
                self.tlb_reprofile_tried = true;
                self.win_misses = 0;
                self.win_hits_base = self.hits;
                self.win_steps_base = self.jit_steps;
                self.frames_since_reprofile = 0;
                if !first_try {
                    self.reprofile_attempts = self.reprofile_attempts.saturating_add(1);
                }
                self.reset_profiler_with(REPROFILE_FRAMES);
                return self.collecting;
            }
            if self.reprofile_attempts < MAX_REPROFILE_ATTEMPTS {
                if self.hits == 0
                    && self.frames_since_reprofile >= 4
                    && self.win_misses >= 8_000
                {
                    self.win_misses = 0;
                    self.win_hits_base = 0;
                    self.win_steps_base = self.jit_steps;
                    self.frames_since_reprofile = 0;
                    self.reprofile_attempts = self.reprofile_attempts.saturating_add(1);
                    self.reset_profiler_with(REPROFILE_FRAMES);
                    return self.collecting;
                }
                // Allow a short settle window after initial compile, and require a sustained
                // confirmation window (>= 120 frames, >= 24k misses) once a module has already
                // done >= 50k steps so 1-second logo/title transitions never evict a proven module.
                let wait = if self.recompiles == 1 && self.reprofile_cooldown == INIT_REPROFILE_COOLDOWN {
                    48
                } else if self.jit_steps >= 50_000 {
                    self.reprofile_cooldown.max(120)
                } else {
                    self.reprofile_cooldown
                };
                if self.frames_since_reprofile >= wait {
                    let win_hits = self.hits.saturating_sub(self.win_hits_base);
                    let win_steps = self.jit_steps.saturating_sub(self.win_steps_base);
                    let is_grace_end = self.recompiles == 1
                        && self.reprofile_cooldown == INIT_REPROFILE_COOLDOWN;
                    let min_misses = if self.jit_steps >= 50_000 {
                        DEAD_REPROFILE_MISSES * 6
                    } else {
                        DEAD_REPROFILE_MISSES
                    };
                    let is_dead = !is_grace_end
                        && self.win_misses >= min_misses
                        && (win_hits == 0
                            || (self.win_misses >= win_hits.saturating_mul(3)
                                && win_steps < u64::from(self.win_misses) * 4));
                    self.win_misses = 0;
                    self.win_hits_base = self.hits;
                    self.win_steps_base = self.jit_steps;
                    self.frames_since_reprofile = 0;
                    if is_grace_end {
                        self.reprofile_cooldown = INIT_REPROFILE_COOLDOWN + 1;
                    } else if is_dead {
                        self.reprofile_attempts = self.reprofile_attempts.saturating_add(1);
                        self.reset_profiler_with(REPROFILE_FRAMES);
                        return self.collecting;
                    }
                }
            }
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
        self.dense_profile = false;
        // Cheap pre-check before decoding up to 64 code pages in `select_hot_blocks`:
        // if no module is active and the top sampled pages already match a previously
        // rejected unprofitable gameplay phase, skip block discovery completely (zero spike!).
        let sampled_sig = if self.fn_idx == 0 {
            self.top_sampled_page_sig(ram.len(), 16)
        } else {
            Vec::new()
        };
        if self.fn_idx == 0 && self.matches_rejected_sig(&sampled_sig) {
            let next = if self.pause_cooldown != 0 {
                self.pause_cooldown
                    .saturating_mul(2)
                    .min(MAX_REPROFILE_COOLDOWN)
            } else {
                self.no_plan_cooldown
                    .saturating_mul(2)
                    .clamp(120, MAX_REPROFILE_COOLDOWN)
            };
            self.pause_cooldown = next;
            self.no_plan_cooldown = next;
            self.no_plan_wait = next;
            return false;
        }
        // Prefer RSP-idle execution when a substantial share (>= 20%) of active CPU runs
        // with RSP idle/halted, avoiding RSP handoff/bridge/drain overhead on mixed workloads.
        let prefer_idle = self.prof_idle_weight.saturating_mul(5) >= self.prof_weight
            && self.prof_idle_weight > 0;
        let Some(mut plan) = select_hot_blocks(
            ram,
            &self.prof_slots[..],
            fpu_fr,
            self.rdp_guard_seen,
            self.tlb_seen,
            prefer_idle,
        ) else {
            if self.fn_idx != 0 {
                self.reprofile_cooldown =
                    self.reprofile_cooldown.saturating_mul(2).min(MAX_REPROFILE_COOLDOWN);
                self.win_misses = 0;
                self.win_hits_base = self.hits;
                self.win_steps_base = self.jit_steps;
                self.frames_since_reprofile = 0;
            } else {
                self.record_rejected_page_sig(self.top_sampled_page_sig(ram.len(), 48));
                self.no_plan_cooldown =
                    self.no_plan_cooldown.saturating_mul(2).clamp(120, MAX_REPROFILE_COOLDOWN);
                self.no_plan_wait = self.no_plan_cooldown;
            }
            return false;
        };
        // Compute sampled-PC coverage of the selected plan before merging.
        // Flat gameplay profiles spread across 100+ pages get <25% loop coverage; emitting a
        // 50-200 KB Wasm module for them causes compile spikes and slows down the remaining
        // 75%+ of execution via JIT-trap burst splits and watched-page checks.
        let covered_hits = {
            let mut covered = 0u64;
            for slot in self.prof_slots.iter() {
                let w = if prefer_idle { slot.idle_hits } else { slot.hits };
                if w == 0 {
                    continue;
                }
                let vpage = slot.vpc & !0xFFF;
                if let Some(pi) = plan
                    .pages
                    .iter()
                    .position(|p| p.vpage == vpage && p.ppage == slot.ppage)
                {
                    let wi = ((slot.vpc as usize) >> 2) & 1023;
                    if (plan.page_word_masks[pi][wi >> 6] & (1u64 << (wi & 63))) != 0 {
                        covered += u64::from(w);
                    }
                }
            }
            covered
        };
        let pre_hash = hash_plan(ram, &plan);
        let total_w = if prefer_idle {
            self.prof_idle_weight.max(1)
        } else {
            self.prof_weight.max(1)
        };
        let low_base_coverage = covered_hits.saturating_mul(4) < total_w;
        let already_rejected = self.matches_rejected_plan(pre_hash, &plan.pages);
        if low_base_coverage || already_rejected {
            if low_base_coverage {
                self.record_rejected_plan(pre_hash, &plan.pages);
                self.record_rejected_page_sig(self.top_sampled_page_sig(ram.len(), 48));
            }
            if self.fn_idx != 0 {
                let base_cd = if self.jit_steps >= 50_000 {
                    self.reprofile_cooldown.max(120)
                } else {
                    self.reprofile_cooldown
                };
                self.reprofile_cooldown =
                    base_cd.saturating_mul(2).min(MAX_REPROFILE_COOLDOWN);
                self.win_misses = 0;
                self.win_hits_base = self.hits;
                self.win_steps_base = self.jit_steps;
                self.frames_since_reprofile = 0;
            } else {
                let next = if self.pause_cooldown != 0 {
                    self.pause_cooldown
                        .saturating_mul(2)
                        .min(MAX_REPROFILE_COOLDOWN)
                } else {
                    self.no_plan_cooldown
                        .saturating_mul(2)
                        .clamp(120, MAX_REPROFILE_COOLDOWN)
                };
                self.pause_cooldown = next;
                self.no_plan_cooldown = next;
                self.no_plan_wait = next;
            }
            return false;
        }
        // Check BEFORE merging whether the newly profiled phase's blocks are already mostly
        // covered by the currently active plan (avoiding false similarity after merging `cur`
        // into `plan` when `cur` has many blocks from an earlier boot/intro phase!).
        // Also, when replacing an already-proven (`jit_steps >= 50_000`) module, require a
        // high-concentration phase (`>= 50%` of sampled PCs inside compiled instruction words)
        // so flat RSP-bound 3D profiles never churn Wasm compilation or watch transient overlays.
        if self.fn_idx != 0 {
            let already_covered = self.last_plan.as_ref().is_some_and(|(cur, _)| {
                if cur.has_tlb != plan.has_tlb
                    || cur.has_rdp_guard != plan.has_rdp_guard
                    || cur.fpu_fr != plan.fpu_fr
                {
                    return false;
                }
                let mut shared = 0usize;
                let mut i = 0usize;
                let mut j = 0usize;
                let a = &cur.block_vpcs;
                let b = &plan.block_vpcs;
                while i < a.len() && j < b.len() {
                    if a[i] == b[j] {
                        shared += 1;
                        i += 1;
                        j += 1;
                    } else if a[i] < b[j] {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                let denom = b.len().max(1);
                shared * 10 >= denom * 7
            });
            let low_phase_coverage = !already_covered
                && self.jit_steps >= 50_000
                && covered_hits * 2 < total_w;
            if already_covered || low_phase_coverage {
                let base_cd = if self.jit_steps >= 50_000 {
                    self.reprofile_cooldown.max(120)
                } else {
                    self.reprofile_cooldown
                };
                self.reprofile_cooldown =
                    base_cd.saturating_mul(2).min(MAX_REPROFILE_COOLDOWN);
                self.win_misses = 0;
                self.win_hits_base = self.hits;
                self.win_steps_base = self.jit_steps;
                self.frames_since_reprofile = 0;
                return false;
            }
        }
        // If the active module's instruction words are still unchanged in live RAM and it
        // wasn't a low-trip-count dud, preserve its compiled loops alongside the newly
        // discovered phase loops (so intermittent decompression/audio/render loops are never lost).
        let cur_steps = self.jit_steps.saturating_sub(self.attach_steps_base);
        let cur_worth_keeping = self.hits < 64 || cur_steps >= u64::from(self.hits) * 128;
        if self.fn_idx != 0 && cur_worth_keeping {
            if cur_steps >= 50_000
                && cur_steps >= u64::from(self.hits) * 128
                && self.last_plan.is_some()
            {
                self.prev_profitable = self.copy_last_plan();
            }
            if let Some((ref cur, cur_hash)) = self.last_plan {
                if cur.fpu_fr == plan.fpu_fr
                    && cur.oob_mask == plan.oob_mask
                    && hash_plan(ram, cur) == cur_hash
                {
                    merge_surviving_plan(&mut plan, cur);
                }
            }
        }
        let hash = hash_plan(ram, &plan);
        if self.fn_idx != 0 && hash == self.active_hash {
            self.reprofile_cooldown =
                self.reprofile_cooldown.saturating_mul(2).min(MAX_REPROFILE_COOLDOWN);
            self.win_misses = 0;
            self.win_hits_base = self.hits;
            self.win_steps_base = self.jit_steps;
            self.frames_since_reprofile = 0;
            return false;
        }
        self.pending_plan = Some(plan);
        self.pending_hash = hash;
        false
    }

#[cold]
#[inline(never)]
pub fn emit_pending(&mut self, ram: &[u8]) -> usize {
        let Some(plan) = &self.pending_plan else {
            self.buf.clear();
            return 0;
        };
        // Re-verify live RAM against `pending_hash` before emitting so mid-frame self-mod
        // never lets the host cache newly compiled Wasm under the pre-frame hash.
        if self.pending_hash == 0 || hash_plan(ram, plan) != self.pending_hash {
            self.buf.clear();
            self.pending_hash = 0;
            self.pending_plan = None;
            self.last_plan = None;
            self.reset_profiler();
            return 0;
        }
        let mut tmp_lut = [0xFFFF_FFFFu64; LUT_SIZE];
        if !emit_module_for_plan(ram, plan, &mut tmp_lut, &mut self.buf) {
            self.buf.clear();
            self.pending_hash = 0;
            self.pending_plan = None;
            return 0;
        }
        self.buf.len()
    }

#[cold]
#[inline(never)]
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
            self.last_plan = None;
            self.reset_profiler();
            return false;
        }
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let (blocks, vpc_to_target) = build_selected_blocks(ram, &plan);
        fill_lut(&vpc_to_target, &mut lut);
        let ensure_pgs: Vec<usize> = plan.pages.iter().map(|p| p.ppage >> 12).collect();
        let mut watched_entries: Vec<(usize, [u64; 16])> = Vec::with_capacity(plan.pages.len());
        for (p, &m) in plan.pages.iter().zip(plan.page_word_masks.iter()) {
            let pg = p.ppage >> 12;
            if let Some((_, existing)) = watched_entries.iter_mut().find(|(epg, _)| *epg == pg) {
                for (dst, src) in existing.iter_mut().zip(m.iter()) {
                    *dst |= *src;
                }
            } else {
                watched_entries.push((pg, m));
            }
        }
        let mut traps: Vec<(usize, usize)> = Vec::new();
        for &(vpc, target) in &vpc_to_target {
            if (target & 0x8000_0000) != 0 {
                let pi = ((target >> 10) & 63) as usize;
                let pg = plan.pages[pi].ppage >> 12;
                let wi = ((vpc as usize) >> 2) & 1023;
                traps.push((pg, wi));
            }
        }
        shell_sort_by(&mut traps, |a, b| a < b);
        traps.dedup();
        icache.set_jit_traps(&ensure_pgs, traps, &mut self.jit_traps, ram, dirty);
        dirty.set_jit_watched(&watched_entries);
        self.watched_phys_masks = watched_entries;
        let saved_hash = self.pending_hash;
        self.last_plan = Some((plan.clone(), saved_hash));
        self.lut.lut = lut;
        if self.lut.data_tlb_count != 0 {
            self.lut.data_tlb_cache.fill(0xFFFF_FFFFu64);
            self.lut.data_tlb_count = 0;
        }
        let any_kuseg = plan.pages.iter().any(|p| p.is_kuseg);
        debug_assert!(
            plan.has_tlb || !any_kuseg,
            "VR4300 JIT plan has KUSEG pages without has_tlb"
        );
        self.active_pages = plan.pages;
        self.active_blocks = blocks.len() as u32;
        self.active_fpu_fr = plan.fpu_fr;
        self.active_has_rdp_guard = plan.has_rdp_guard;
        self.active_has_tlb = plan.has_tlb || any_kuseg;
        self.tlb_reprofile_tried = false;
        self.active_prefer_idle = plan.prefer_idle;
        self.active_hash = saved_hash;
        self.pending_hash = 0;
        self.collecting = false;
        self.dense_profile = false;
        self.fn_idx = table_idx;
        self.jit_check_epoch = dirty.jit_epoch();
        if self.safe_map_nonempty {
            self.safe_store_map.fill(0);
            self.safe_map_nonempty = false;
        }
        self.safe_map_key = (u32::MAX, usize::MAX, 0, usize::MAX, 0, usize::MAX, 0);
        self.safe_map_fast_gen = 0;
        self.safe_map_ai_lo = 0;
        self.safe_map_ai_hi = 0;
        self.rdp_mask_key = (usize::MAX, 0, 0, 0);
        self.tlb_mask_gen = 0;
        self.hits = 0;
        self.misses = 0;
        self.cost_base = self.residency;
        self.steps_base = self.jit_steps;
        self.park_left = 0;
        self.parks = 0;
        self.lookup_misses.set(0);
        self.win_misses = 0;
        self.win_hits_base = 0;
        self.win_steps_base = self.jit_steps;
        self.attach_steps_base = self.jit_steps;
        self.frames_since_reprofile = 0;
        self.reprofile_cooldown = if self.recompiles == 0 {
            INIT_REPROFILE_COOLDOWN
        } else {
            self.reprofile_cooldown
                .saturating_add(INIT_REPROFILE_COOLDOWN)
                .min(MAX_REPROFILE_COOLDOWN)
        };
        self.no_plan_wait = 0;
        self.no_plan_cooldown = 0;
        self.recompiles = self.recompiles.saturating_add(1);
        true
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline]
    pub(crate) fn check_pages_clean(&mut self, dirty: &crate::pages::DirtyPages) -> bool {
        if dirty.jit_epoch() == self.jit_check_epoch {
            return true;
        }
        self.invalidate(dirty);
        false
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
            if self.lut.data_tlb_count != 0 {
                self.lut.data_tlb_count = 0;
                self.lut.data_tlb_cache.fill(0xFFFF_FFFFu64);
            }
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

        // Rebuild the compact active-ASID canonical data-TLB table and flush the 4 KiB L1 cache.
        self.lut.data_tlb_cache.fill(0xFFFF_FFFFu64);
        let cur_asid = tlb.entry_hi & crate::tlb::ENTRY_HI_ASID;
        let mut count = 0usize;
        let mut any_valid = false;
        let mut saw_zero_invalid = false;
        for e in &tlb.entries {
            if !e.global && (e.entry_hi & crate::tlb::ENTRY_HI_ASID) != cur_asid {
                continue;
            }
            let canon_hi = ((e.entry_hi as i32 as i64) as u64) & crate::tlb::ENTRY_HI_MASK;
            if e.entry_hi != canon_hi {
                continue;
            }
            let v0 = (e.entry_lo0 & crate::tlb::LO_V) != 0;
            let v1 = (e.entry_lo1 & crate::tlb::LO_V) != 0;
            if v0 || v1 {
                any_valid = true;
            } else if e.page_mask == 0 && (e.entry_hi & !0xFF) == 0 {
                if saw_zero_invalid {
                    continue;
                }
                saw_zero_invalid = true;
            }
            let cmp_mask = !e.page_mask & 0xFFFF_E000;
            let cmp_key = (e.entry_hi as u32) & cmp_mask;
            let offset_mask = (e.page_mask >> 1) | 0xFFF;
            let encode_lo = |lo: u64| -> u32 {
                if (lo & crate::tlb::LO_V) == 0 {
                    2
                } else {
                    let base = (((lo >> 6) as u32) << 12) & !offset_mask;
                    let dirty = ((lo as u32) >> 2) & 1;
                    base | dirty
                }
            };
            self.lut.data_tlb_entries[count] = JitTlbEntry {
                cmp_mask,
                cmp_key,
                offset_mask,
                lo0: encode_lo(e.entry_lo0),
                lo1: encode_lo(e.entry_lo1),
                _pad: 0,
            };
            count += 1;
        }
        self.lut.data_tlb_count = if any_valid { count as u32 } else { 0 };
        mask
    }
}

#[inline]
fn fnv64_u64(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0000_0100_0000_01B3)
}

fn hash_plan(ram: &[u8], plan: &PendingPlan) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325
        ^ 0x4252_4944_4745_0001 // bridge ABI v1
        ^ u64::from(plan.fpu_fr)
        ^ (u64::from(plan.has_rdp_guard) << 1)
        ^ (u64::from(plan.has_tlb) << 2);
    h = fnv64_u64(h, plan.oob_mask);
    for (p, word_mask) in plan.pages.iter().zip(plan.page_word_masks.iter()) {
        if p.ppage + 4096 > ram.len() {
            return 0;
        }
        h = fnv64_u64(h, p.vpage);
        h = fnv64_u64(h, p.ppage as u64);
        let page = &ram[p.ppage..p.ppage + 4096];
        for (w_idx, &mask_word) in word_mask.iter().enumerate() {
            h = fnv64_u64(h, mask_word);
            let mut bits = mask_word;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let off = (w_idx * 64 + bit) * 4;
                let word = u32::from_le_bytes([
                    page[off],
                    page[off + 1],
                    page[off + 2],
                    page[off + 3],
                ]);
                h = fnv64_u64(h, u64::from(word));
            }
        }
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
fn is_supported_body_insn(ins: DecodedInsn) -> bool {
    matches!(ins.tag, 0..=61 | 76..=80 | 83)
}

#[inline]
fn is_impure_tag(tag: u8) -> bool {
    matches!(tag, 2 | 22 | 23 | 26..=32 | 41..=43 | 75..=80 | 83)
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
    if back.wrapping_sub(4) > idle::MAX_STRAIGHT_BACK_BYTES - 4 {
        return false;
    }
    if !matches!(br.tag, 62 | 63 | 66 | 68..=73) && !(br.tag == 74 && (br.c & 16) == 0) {
        return false;
    }
    // `idle::is_pure_body_op` rejects all stores, FPU, mul/div, trapping ADD/SUB, COP0, LWL/LWR, traps.
    let pure_idle_tag = |t: u8| !matches!(t, 2 | 22 | 23 | 26..=32 | 38..=43 | 50 | 51 | 75..=80 | 83);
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
        if tag == 81 {
            let op = word >> 26;
            let rs = ((word >> 21) & 31) as u8;
            let rt = ((word >> 16) & 31) as u8;
            if op == 0 {
                let fn_code = word & 63;
                if matches!(fn_code, 48..=52 | 54) {
                    // SPECIAL trap: TGE(48), TGEU(49), TLT(50), TLTU(51), TEQ(52), TNE(54)
                    return Self { raw, tag: 83, a: (fn_code - 48) as u8, b: rs, c: rt, imm: 0 };
                }
            } else if op == 1 && matches!(rt, 8..=12 | 14) {
                // REGIMM immediate trap: TGEI(8)..TEQI(12), TNEI(14)
                return Self {
                    raw,
                    tag: 83,
                    a: (rt - 8) | 0x80,
                    b: rs,
                    c: 0,
                    imm: (word as i16 as i32) as u32,
                };
            }
        }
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
    /// True for blocks belonging to hot loops (eligible for direct Rust->Wasm `lookup_vpc`
    /// entry); false for indirect-only `hot_extra` callees (reachable via in-Wasm `JALR`/`JR`).
    direct_entry: bool,
    /// True when this block is a direct function-entry trap target (`tag = 82` in `ICache`)
    /// in addition to loop headers discovered by backward branches.
    trap_entry: bool,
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

#[cold]
#[inline(never)]
fn discover_all_blocks(ram: &[u8], pages: &[JitPageMeta]) -> Vec<HotBlock> {
    let mut page_words: Vec<Vec<DecodedInsn>> = Vec::with_capacity(pages.len());
    for p in pages {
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
                    let vp = tgt & !0xFFF;
                    if let Some(dst_pi) = pages.iter().position(|q| q.vpage == vp) {
                        leaders[dst_pi][((tgt as usize) >> 2) & 1023] = true;
                    }
                }
                if i + 2 < 1024 {
                    leaders[pi][i + 2] = true;
                    // GCC/LLVM pads functions and aligned switch arms with NOPs after JR/J/JALR.
                    if matches!(ins.tag, 65 | 66 | 67) {
                        let mut k = i + 2;
                        while k < 1024 && insns[k].tag == 0 {
                            k += 1;
                        }
                        if k < 1024 {
                            leaders[pi][k] = true;
                        }
                    }
                }
            } else if !is_supported_body_insn(ins) && i + 1 < 1024 {
                leaders[pi][i + 1] = true;
                let mut k = i + 1;
                while k < 1024 && insns[k].tag == 0 {
                    k += 1;
                }
                if k < 1024 {
                    leaders[pi][k] = true;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(pages.len() * 80);
    for (pi, p) in pages.iter().enumerate() {
        let insns = &page_words[pi];
        let lds = &mut leaders[pi];
        for start in 0..1024 {
            if !lds[start] {
                continue;
            }
            let first = insns[start];
            if is_branch_tag(first.tag) {
                if start == 1023 {
                    continue;
                }
            } else if !is_supported_body_insn(first) {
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
                    // Mark the split point as a leader so the continuation block is emitted
                    // and long (>32-insn) loop bodies stay 100% inside compiled Wasm!
                    lds[cur] = true;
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
                    if is_branch_tag(delay.tag) || !is_supported_body_insn(delay) {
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
                if !is_supported_body_insn(ins) {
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
                direct_entry: true,
                trap_entry: false,
            });
        }
    }
    out
}

/// Compact Shell sort for small compile-time JIT slices (avoids ~25 KB of
/// `core::slice::sort_unstable` monomorphizations in Wasm).
fn shell_sort_by<T, F: FnMut(&T, &T) -> bool>(s: &mut [T], mut lt: F) {
    let n = s.len();
    let mut gap = 1usize;
    while gap < n / 3 {
        gap = gap * 3 + 1;
    }
    while gap >= 1 {
        for i in gap..n {
            let mut j = i;
            while j >= gap && lt(&s[j], &s[j - gap]) {
                s.swap(j, j - gap);
                j -= gap;
            }
        }
        gap /= 3;
    }
}

#[cold]
#[inline(never)]
fn select_hot_blocks(
    ram: &[u8],
    samples: &[ProfPcSlot],
    fpu_fr: bool,
    has_rdp_guard: bool,
    has_tlb: bool,
    prefer_idle: bool,
) -> Option<PendingPlan> {
    let slot_w = |s: &ProfPcSlot| -> u32 { if prefer_idle { s.idle_hits } else { s.hits } };
    let mut ranked_pages: Vec<(u32, u64, usize)> = Vec::new();
    for s in samples {
        let w = slot_w(s);
        if w > 0 && s.ppage + 4096 <= ram.len() {
            let vp = s.vpc & !0xFFF;
            if let Some(e) = ranked_pages.iter_mut().find(|e| e.1 == vp && e.2 == s.ppage) {
                e.0 = e.0.saturating_add(w);
            } else {
                ranked_pages.push((w, vp, s.ppage));
            }
        }
    }
    if ranked_pages.is_empty() {
        return None;
    }
    shell_sort_by(&mut ranked_pages, |a, b| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1));
    ranked_pages.truncate(MAX_JIT_PAGES);
    shell_sort_by(&mut ranked_pages, |a, b| a.1 < b.1 || (a.1 == b.1 && a.2 < b.2));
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

    let n_blks = all_blocks.len();
    let mut blk_weights = vec![0u64; n_blks];
    let mut page_ranges = vec![(0usize, 0usize); cand_pages.len()];
    {
        let mut bi = 0usize;
        for pi in 0..cand_pages.len() {
            let start = bi;
            while bi < n_blks && all_blocks[bi].page_idx == pi {
                bi += 1;
            }
            page_ranges[pi] = (start, bi);
        }
    }
    let find_page = |vp: u64| -> Option<usize> {
        cand_pages.binary_search_by_key(&vp, |p| p.vpage).ok()
    };
    let find_blk = |vpc: u64| -> Option<usize> {
        all_blocks.binary_search_by_key(&vpc, |b| b.start_vpc).ok()
    };
    for s in samples {
        let w = slot_w(s);
        if w == 0 {
            continue;
        }
        if let Some(pi) = find_page(s.vpc & !0xFFF) {
            let (lo, hi) = page_ranges[pi];
            let pos = all_blocks[lo..hi].partition_point(|b| b.start_vpc <= s.vpc);
            if pos > 0 {
                let idx = lo + pos - 1;
                if s.vpc < all_blocks[idx].end_vpc {
                    blk_weights[idx] += u64::from(w) * 16;
                }
            }
        }
    }

    let mut visit_mark = vec![0u32; n_blks];
    let mut visit_gen = 0u32;
    let mut collect_clean_fn =
        |entry_vpc: u64, max_blks: usize, follow_jals: bool| -> Option<Vec<usize>> {
            let first_idx = find_blk(entry_vpc)?;
            visit_gen = visit_gen.wrapping_add(1);
            let gen = visit_gen;
            let mut visited: Vec<usize> = Vec::with_capacity(16);
            let mut stack = vec![first_idx];
            visit_mark[first_idx] = gen;
            while let Some(ci) = stack.pop() {
                let cb = &all_blocks[ci];
                match cb.term {
                    BlockTerm::Bail { .. } => {
                        if blk_weights[ci] > 0 {
                            return None;
                        }
                        continue;
                    }
                    _ => {
                        visited.push(ci);
                        if visited.len() > max_blks {
                            return None;
                        }
                    }
                }
                match cb.term {
                    BlockTerm::Bail { .. } => unreachable!(),
                    BlockTerm::Fallthrough { next_vpc } => {
                        if let Some(ni) = find_blk(next_vpc) {
                            if visit_mark[ni] != gen {
                                visit_mark[ni] = gen;
                                stack.push(ni);
                            }
                        }
                    }
                    BlockTerm::Branch { br_vpc, br, .. } => {
                        if br.tag == 65 {
                            continue;
                        }
                        if br.tag != 66 {
                            let fall_vpc = br_vpc.wrapping_add(8);
                            if let Some(ni) = find_blk(fall_vpc) {
                                if visit_mark[ni] != gen {
                                    visit_mark[ni] = gen;
                                    stack.push(ni);
                                }
                            }
                        }
                        if let Some(tgt) = static_branch_target(br_vpc, br) {
                            if br.tag == 64 && !follow_jals {
                                continue;
                            }
                            if let Some(ti) = find_blk(tgt) {
                                if visit_mark[ti] != gen {
                                    visit_mark[ti] = gen;
                                    stack.push(ti);
                                }
                            } else if br.tag == 64 && follow_jals && blk_weights[ci] > 0 {
                                return None;
                            }
                        }
                    }
                }
            }
            if visited.is_empty() {
                None
            } else {
                Some(visited)
            }
        };

    struct HotCand {
        tier: u8,
        is_fn: bool,
        weight: u64,
        entry: usize,
        key_vpc: u64,
        blks: Vec<usize>,
        jals: Vec<usize>,
    }

    let total_weight: u64 = blk_weights.iter().copied().sum();
    let min_loop_w = (total_weight / 100).max(16);
    let mut cands: Vec<HotCand> = Vec::new();
    for b in &all_blocks {
        let BlockTerm::Branch { br_vpc, br, .. } = b.term else {
            continue;
        };
        let Some(dst) = static_branch_target(br_vpc, br) else {
            continue;
        };
        if dst > br_vpc || br_vpc - dst > 4096 {
            continue;
        }
        let vp0 = dst & !0xFFF;
        let vp1 = (br_vpc + 4) & !0xFFF;
        let mut pages_ok = true;
        let mut vp_cur = vp0;
        loop {
            if find_page(vp_cur).is_none() {
                pages_ok = false;
                break;
            }
            if vp_cur == vp1 {
                break;
            }
            vp_cur = vp_cur.wrapping_add(4096);
        }
        if !pages_ok {
            continue;
        }
        let mut span_w = 0u64;
        let mut span_cnt = 0usize;
        let mut clean = true;
        let mut has_indirect = false;
        let mut has_jal = false;
        let mut blks: Vec<usize> = Vec::new();
        let mut callee_blks: Vec<usize> = Vec::new();
        let mut vp_cur = vp0;
        loop {
            if let Some(pi) = find_page(vp_cur) {
                let (lo, hi) = page_ranges[pi];
                for idx in lo..hi {
                    let sv = all_blocks[idx].start_vpc;
                    if sv >= dst && sv <= br_vpc + 4 {
                        match all_blocks[idx].term {
                            BlockTerm::Bail { .. } => {
                                if blk_weights[idx] > 0 {
                                    clean = false;
                                }
                                continue;
                            }
                            BlockTerm::Branch { br_vpc: bv, br: b2, .. } => {
                                if b2.tag == 67 || (b2.tag == 65 && b2.b != 31) {
                                    if blk_weights[idx] > 0 {
                                        has_indirect = true;
                                    }
                                } else if b2.tag == 64 {
                                    if let Some(tgt) = static_branch_target(bv, b2) {
                                        if tgt < dst || tgt > br_vpc + 4 {
                                            if let Some(cb) = collect_clean_fn(tgt, 64, true) {
                                                has_jal = true;
                                                callee_blks.extend(cb);
                                            } else if blk_weights[idx] > 0 {
                                                clean = false;
                                            }
                                        }
                                    } else if blk_weights[idx] > 0 {
                                        clean = false;
                                    }
                                }
                            }
                            BlockTerm::Fallthrough { .. } => {}
                        }
                        span_w += blk_weights[idx];
                        span_cnt += 1;
                        blks.push(idx);
                    }
                }
            }
            if vp_cur == vp1 {
                break;
            }
            vp_cur = vp_cur.wrapping_add(4096);
        }
        if !clean || span_w < min_loop_w || span_cnt == 0 || span_cnt > 80 {
            continue;
        }
        shell_sort_by(&mut callee_blks, |a, b| a < b);
        callee_blks.dedup();
        let callee_has_indirect = callee_blks.iter().any(|&ci| {
            matches!(all_blocks[ci].term, BlockTerm::Branch { br: b2, .. } if b2.tag == 67 || (b2.tag == 65 && b2.b != 31))
        });
        for &ci in &callee_blks {
            let sv = all_blocks[ci].start_vpc;
            if sv < dst || sv > br_vpc + 4 {
                span_w += blk_weights[ci];
            }
            if !blks.contains(&ci) {
                blks.push(ci);
            }
        }
        let is_tier_a = !has_indirect
            && !callee_has_indirect
            && span_cnt <= 64
            && (!has_jal || callee_blks.len() <= 64);
        let is_tier_b = span_w.saturating_mul(100) >= total_weight.saturating_mul(5);
        if is_tier_a || is_tier_b {
            let tier = if is_tier_a && !has_jal {
                0u8
            } else if is_tier_a {
                1u8
            } else {
                2u8
            };
            cands.push(HotCand {
                tier,
                is_fn: false,
                weight: span_w,
                entry: 0,
                key_vpc: dst,
                blks,
                jals: Vec::new(),
            });
        }
    }

    // Also discover hot, long, clean leaf/near-leaf straight-line functions (e.g., unrolled
    // math kernels >= 64 instructions without backward branches). Only the function entry
    // block gets an ICache trap (`trap_entry = true`) so short internal blocks never thrash.
    let mut fn_entry_seen = vec![false; n_blks];
    let mut fn_entries: Vec<usize> = Vec::new();
    for (idx, b) in all_blocks.iter().enumerate() {
        if let BlockTerm::Branch { br_vpc, br, .. } = b.term {
            if br.tag == 64 {
                if let Some(tgt) = static_branch_target(br_vpc, br) {
                    if let Some(ti) = find_blk(tgt) {
                        if !fn_entry_seen[ti] {
                            fn_entry_seen[ti] = true;
                            fn_entries.push(ti);
                        }
                    }
                }
            }
        }
        if let Some(first) = b.body.first() {
            if first.tag == 3 && first.a == 29 && first.b == 29 && (first.imm as i32) < 0 {
                if !fn_entry_seen[idx] {
                    fn_entry_seen[idx] = true;
                    fn_entries.push(idx);
                }
            }
        }
    }
    let min_fn_w = (total_weight / 50).max(32);
    for entry_idx in fn_entries {
        let Some(mut cb) = collect_clean_fn(all_blocks[entry_idx].start_vpc, 64, false) else {
            continue;
        };
        shell_sort_by(&mut cb, |a, b| a < b);
        cb.dedup();
        let fn_w: u64 = cb.iter().map(|&ci| blk_weights[ci]).sum();
        let fn_insns: usize = cb.iter().map(|&ci| all_blocks[ci].max_steps()).sum();
        let entry_steps = all_blocks[entry_idx].max_steps();
        if fn_w < min_fn_w || fn_insns < 64 {
            continue;
        }
        let entry_is_ret = matches!(all_blocks[entry_idx].term, BlockTerm::Branch { br, .. } if br.tag == 65 || br.tag == 67);
        if entry_is_ret && entry_steps < 48 {
            continue;
        }
        if cb.iter().any(|&ci| matches!(all_blocks[ci].term, BlockTerm::Branch { br, .. } if br.tag == 67)) {
            continue;
        }
        let mut hot_jals: Vec<usize> = Vec::new();
        let mut bad_jal = false;
        for &ci in &cb {
            if let BlockTerm::Branch { br_vpc, br, .. } = all_blocks[ci].term {
                if br.tag == 64 && blk_weights[ci] > 0 {
                    if let Some(tgt) = static_branch_target(br_vpc, br) {
                        if let Some(ti) = find_blk(tgt) {
                            if !cb.contains(&ti) {
                                hot_jals.push(ti);
                            }
                        } else {
                            bad_jal = true;
                        }
                    } else {
                        bad_jal = true;
                    }
                }
            }
        }
        if bad_jal {
            continue;
        }
        let key_vpc = all_blocks[entry_idx].start_vpc;
        if hot_jals.is_empty() {
            if entry_steps >= 24 || fn_w >= blk_weights[entry_idx].saturating_mul(5) {
                cands.push(HotCand {
                    tier: 0,
                    is_fn: true,
                    weight: fn_w,
                    entry: entry_idx,
                    key_vpc,
                    blks: cb,
                    jals: Vec::new(),
                });
            }
        } else if entry_steps >= 16 || fn_w >= blk_weights[entry_idx].saturating_mul(4) {
            cands.push(HotCand {
                tier: 3, // Pass 2 closed caller
                is_fn: true,
                weight: fn_w,
                entry: entry_idx,
                key_vpc,
                blks: cb,
                jals: hot_jals,
            });
        }
    }

    let mut chosen = vec![false; n_blks];
    let mut trap_entry = vec![false; n_blks];
    let mut chosen_list: Vec<usize> = Vec::with_capacity(MAX_JIT_BLOCKS);
    let mut used_cand = vec![false; cands.len()];

    // Pass 1: greedy marginal selection scored by `new_w^2 / new_blks` in pure `u64`
    // (balancing uncovered weight and compactness; pure closed loops and `prefer_idle`
    // plans may use up to `MAX_JIT_BLOCKS`, other active-RSP candidates stay single-chunk).
    loop {
        let mut best_i: Option<usize> = None;
        let mut best_score = 0u64;
        let mut best_vpc = u64::MAX;
        for (ci, cand) in cands.iter().enumerate() {
            if used_cand[ci] || cand.tier == 3 {
                continue;
            }
            let mut new_cnt = 0usize;
            let mut new_w = 0u64;
            for &idx in &cand.blks {
                if !chosen[idx] {
                    new_cnt += 1;
                    new_w += blk_weights[idx];
                }
            }
            if new_cnt == 0 {
                used_cand[ci] = true;
                continue;
            }
            let cap = if prefer_idle || (cand.tier == 0 && !cand.is_fn) {
                MAX_JIT_BLOCKS
            } else {
                CHUNK_BLOCKS
            };
            let next_len = chosen_list.len() + new_cnt;
            let fits = next_len <= cap
                || (!cand.is_fn
                    && cand.tier == 2
                    && next_len <= MAX_JIT_BLOCKS
                    && cand.weight.saturating_mul(2) >= total_weight);
            if !fits {
                continue;
            }
            let nw = (new_w >> 4).clamp(1, 2_000_000);
            let tier_mul = if cand.tier == 2 { 3u64 } else { 4u64 };
            let score = (nw * nw * tier_mul) / (new_cnt as u64);
            if score > best_score || (score == best_score && cand.key_vpc < best_vpc) {
                best_score = score;
                best_vpc = cand.key_vpc;
                best_i = Some(ci);
            }
        }
        let Some(ci) = best_i else {
            break;
        };
        used_cand[ci] = true;
        for &idx in &cands[ci].blks {
            if !chosen[idx] {
                chosen[idx] = true;
                chosen_list.push(idx);
            }
        }
        if cands[ci].is_fn {
            trap_entry[cands[ci].entry] = true;
        }
        if chosen_list.len() >= MAX_JIT_BLOCKS {
            break;
        }
    }

    // Pass 2: admit hot callers whose hot JAL targets are ALREADY compiled in `chosen`,
    // eliminating `JR $ra` exits between hot caller/callee pairs with zero uncompiled JAL exits.
    let pass2_cap = if prefer_idle { MAX_JIT_BLOCKS } else { CHUNK_BLOCKS };
    for _ in 0..2 {
        let mut best_i: Option<usize> = None;
        let mut best_w = 0u64;
        let mut best_vpc = u64::MAX;
        for (ci, cand) in cands.iter().enumerate() {
            if used_cand[ci] || cand.tier != 3 {
                continue;
            }
            if !cand.jals.iter().all(|&ti| chosen[ti]) {
                continue;
            }
            let new_cnt = cand.blks.iter().filter(|&&idx| !chosen[idx]).count();
            if new_cnt == 0 {
                used_cand[ci] = true;
                continue;
            }
            if chosen_list.len() + new_cnt <= pass2_cap
                && (cand.weight > best_w || (cand.weight == best_w && cand.key_vpc < best_vpc))
            {
                best_w = cand.weight;
                best_vpc = cand.key_vpc;
                best_i = Some(ci);
            }
        }
        let Some(ci) = best_i else {
            break;
        };
        used_cand[ci] = true;
        for &idx in &cands[ci].blks {
            if !chosen[idx] {
                chosen[idx] = true;
                chosen_list.push(idx);
            }
        }
        trap_entry[cands[ci].entry] = true;
    }

    if chosen_list.is_empty() {
        return None;
    }

    // If any selected loop uses `JALR` (tag 67) or non-`$ra` `JR` (tag 65, jump table),
    // pull in hot sampled clean indirect callees / switch targets from `cand_pages` so
    // `emit_jump_dynamic` stays inside `run()` instead of exiting to the interpreter.
    let direct_count = chosen_list.len();
    let has_indirect = chosen_list.iter().any(|&bi| {
        matches!(
            all_blocks[bi].term,
            BlockTerm::Branch { br, .. } if br.tag == 67 || (br.tag == 65 && br.b != 31)
        )
    });
    let extra_cap = if chosen_list.len() <= CHUNK_BLOCKS {
        CHUNK_BLOCKS
    } else {
        MAX_JIT_BLOCKS
    };
    if has_indirect && chosen_list.len() < extra_cap {
        let min_callee_w = (total_weight / 200).max(32);
        let mut hot_extra: Vec<(u64, usize)> = all_blocks
            .iter()
            .enumerate()
            .filter_map(|(idx, b)| {
                let w = blk_weights[idx];
                if w >= min_callee_w && !chosen[idx] && !matches!(b.term, BlockTerm::Bail { .. }) {
                    Some((w, idx))
                } else {
                    None
                }
            })
            .collect();
        shell_sort_by(&mut hot_extra, |a, b| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1));
        for &(_, idx) in &hot_extra {
            if chosen_list.len() >= extra_cap {
                break;
            }
            if chosen[idx] {
                continue;
            }
            if let Some(cb) = collect_clean_fn(all_blocks[idx].start_vpc, 24, true) {
                let new_cnt = cb.iter().filter(|&&ci| !chosen[ci]).count();
                if new_cnt > 0 && chosen_list.len() + new_cnt <= extra_cap {
                    for ci in cb {
                        if !chosen[ci] {
                            chosen[ci] = true;
                            chosen_list.push(ci);
                        }
                    }
                }
            }
        }
    }

    let mut old_to_new = vec![usize::MAX; cand_pages.len()];
    let mut pages: Vec<JitPageMeta> = Vec::new();
    for &bi in &chosen_list {
        let old_pi = all_blocks[bi].page_idx;
        if old_to_new[old_pi] == usize::MAX {
            old_to_new[old_pi] = pages.len();
            pages.push(cand_pages[old_pi]);
        }
    }

    let mut blocks: Vec<HotBlock> = chosen_list
        .into_iter()
        .enumerate()
        .map(|(pos, bi)| {
            let mut b = all_blocks[bi].clone();
            b.page_idx = old_to_new[b.page_idx];
            b.direct_entry = pos < direct_count;
            b.trap_entry = trap_entry[bi];
            b
        })
        .collect();
    shell_sort_by(&mut blocks, |a, b| a.start_vpc < b.start_vpc);
    blocks.dedup_by_key(|b| b.start_vpc);
    let block_vpcs: Vec<u64> = blocks.iter().map(|b| b.start_vpc).collect();
    let page_word_masks = compute_page_word_masks(pages.len(), &blocks);

    let any_kuseg = pages.iter().any(|p| p.is_kuseg);
    Some(PendingPlan {
        fpu_fr,
        has_rdp_guard,
        has_tlb: has_tlb || any_kuseg,
        prefer_idle,
        oob_mask: !(ram.len() as u64 - 1),
        pages,
        page_word_masks,
        block_vpcs,
        blocks,
    })
}

#[cold]
#[inline(never)]
fn build_selected_blocks(ram: &[u8], plan: &PendingPlan) -> (Vec<HotBlock>, Vec<(u64, u32)>) {
    let selected: Vec<HotBlock> = if !plan.blocks.is_empty() {
        plan.blocks.clone()
    } else {
        let all = discover_all_blocks(ram, &plan.pages);
        let mut s = Vec::with_capacity(plan.block_vpcs.len());
        for &vpc in &plan.block_vpcs {
            if let Some(b) = all.iter().find(|b| b.start_vpc == vpc) {
                s.push(b.clone());
            }
        }
        s
    };
    let mut vpc_to_target: Vec<(u64, u32)> = Vec::with_capacity(selected.len());
    for (bid, b) in selected.iter().enumerate() {
        let min_steps = (b.max_steps().min(255)) as u32;
        let direct_bit = if b.direct_entry { 0x4000_0000 } else { 0 };
        let trap_bit = if b.trap_entry { 0x8000_0000 } else { 0 };
        let packed = trap_bit | direct_bit | (min_steps << 16) | ((b.page_idx as u32) << 10) | (bid as u32);
        vpc_to_target.push((b.start_vpc, packed));
    }
    shell_sort_by(&mut vpc_to_target, |a, b| a.0 < b.0);
    // Mark compiled loop headers (backward branch <= 8 KiB) as trap entry points (`0x8000_0000` -> `tag = 82`).
    for b in &selected {
        if let BlockTerm::Branch { br_vpc, br, .. } = b.term {
            if let Some(dst) = static_branch_target(br_vpc, br) {
                if dst <= br_vpc && br_vpc - dst <= 8192 {
                    if let Ok(pos) = vpc_to_target.binary_search_by_key(&dst, |e| e.0) {
                        vpc_to_target[pos].1 |= 0x8000_0000;
                    }
                }
            }
        }
    }
    (selected, vpc_to_target)
}

fn fill_lut(vpc_to_target: &[(u64, u32)], lut: &mut [u64; LUT_SIZE]) {
    lut.fill(0xFFFF_FFFFu64);
    for &(vpc, target) in vpc_to_target {
        let lo = vpc as u32;
        debug_assert_eq!(lo & 3, 0, "LUT entry PC must be 4-byte aligned");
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

#[cold]
#[inline(never)]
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
            4 | 7 | 12..=15 | 33..=36 | 38 | 44 | 45 | 47 | 48 | 50 | 51 | 58..=60 => {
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
            83 => {
                reads[b] += 1;
                if (a & 0x80) == 0 {
                    reads[c] += 1;
                }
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
    shell_sort_by(&mut ranked, |a, b| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1));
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
const FN_FPU_DIV_S: u32 = 9; // (ctx, fpu, word, fs_off, ft_off, fd_off) -> i32
const FN_FPU_CVT_S_W: u32 = 10; // (ctx, fpu, word, fs_off, fd_off) -> i32
const FN_FPU_TO_W_S: u32 = 11; // (ctx, fpu, word, fs_off, fd_off, rm_arg) -> i32
const FN_FPU_MUL_D: u32 = 12; // (ctx, fpu, word, fs_off, ft_off, fd_off) -> i32
const FN_FPU_ADD_D: u32 = 13; // (ctx, fpu, word, fs_off, ft_off, fd_off, is_sub) -> i32
const FN_FPU_CMP_D: u32 = 14; // (ctx, fpu, word, fs_off, ft_off, cond) -> i32
const FN_FPU_DIV_D: u32 = 15; // (ctx, fpu, word, fs_off, ft_off, fd_off) -> i32
const FN_FPU_CVT_S_D: u32 = 16; // (ctx, fpu, word, fs_off, fd_off) -> i32
const FN_FPU_CVT_D_S: u32 = 17; // (ctx, fpu, word, fs_off, fd_off) -> i32
const FN_FPU_CVT_D_W: u32 = 18; // (ctx, fpu, word, fs_off, fd_off) -> i32
const FN_FPU_TRUNC_W_D: u32 = 19; // (ctx, fpu, word, fs_off, fd_off) -> i32
const FN_FPU_SQRT_S: u32 = 20; // (ctx, fpu, word, fs_off, fd_off) -> i32
const FN_TLB_RESOLVE: u32 = 21; // (lut, va64, align_mask, is_write) -> i32 (inline L1 fast path)
const FN_TLB_SLOW: u32 = 22; // (lut, va32, vpn, slot_addr, is_write) -> i32 (cold L2 walker)
const FN_RUN: u32 = 23; // exported "run" trampoline
const FN_CHUNK_BASE: u32 = 24; // chunk functions 24..24+num_chunks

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
    has_tlb: bool,
    any_kuseg_page: bool,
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
    #[allow(clippy::too_many_arguments)]
    fn new(
        cap: usize,
        fpu_fr: bool,
        has_rdp_guard: bool,
        has_tlb: bool,
        any_kuseg_page: bool,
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
            has_tlb,
            any_kuseg_page,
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
            has_tlb: false,
            any_kuseg_page: false,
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

    #[inline(never)]
    fn op(&mut self, opcode: u8) {
        self.b.push(opcode);
    }

    #[inline(never)]
    fn block(&mut self) {
        self.b.push(0x02);
        self.b.push(0x40);
        self.depth += 1;
    }

    #[inline(never)]
    fn loop_(&mut self) {
        self.b.push(0x03);
        self.b.push(0x40);
        self.depth += 1;
    }

    #[inline(never)]
    fn if_(&mut self) {
        self.b.push(0x04);
        self.b.push(0x40);
        self.depth += 1;
    }

    fn if_i64(&mut self) {
        self.b.push(0x04);
        self.b.push(0x7E);
        self.depth += 1;
    }

    #[inline(never)]
    fn else_(&mut self) {
        self.b.push(0x05);
    }

    #[inline(never)]
    fn end(&mut self) {
        self.b.push(0x0B);
        self.depth -= 1;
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

    #[inline(never)]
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
    fn i32_const(&mut self, v: i32) {
        self.op(0x41);
        self.sleb32(v);
    }

    #[inline(never)]
    fn i64_const(&mut self, v: i64) {
        self.op(0x42);
        self.sleb64(v);
    }

    #[inline(never)]
    fn i32_load(&mut self, align: u32, offset: u32) {
        self.op(0x28);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i64_load(&mut self, align: u32, offset: u32) {
        self.op(0x29);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_load8_s(&mut self, offset: u32) {
        self.op(0x2C);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_load8_u(&mut self, offset: u32) {
        self.op(0x2D);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_load16_u(&mut self, align: u32, offset: u32) {
        self.op(0x2F);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_store(&mut self, align: u32, offset: u32) {
        self.op(0x36);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i64_store(&mut self, align: u32, offset: u32) {
        self.op(0x37);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_store8(&mut self, offset: u32) {
        self.op(0x3A);
        self.uleb(0);
        self.uleb(offset);
    }

    #[inline(never)]
    fn i32_store16(&mut self, align: u32, offset: u32) {
        self.op(0x3B);
        self.uleb(align);
        self.uleb(offset);
    }

    #[inline(never)]
    fn call(&mut self, fn_idx: u32) {
        self.op(0x10);
        self.uleb(fn_idx);
    }

    #[inline(never)]
    fn global_get(&mut self, idx: u32) {
        self.op(0x23);
        self.uleb(idx);
    }

    #[inline(never)]
    fn global_set(&mut self, idx: u32) {
        self.op(0x24);
        self.uleb(idx);
    }

    #[inline(never)]
    fn br(&mut self, rel_depth: u32) {
        self.op(0x0C);
        self.uleb(rel_depth);
    }

    /// Jump to `block $exit` (outermost block at depth 1) -> unified exit-to-Rust epilogue!
    #[inline(never)]
    fn br_exit(&mut self) {
        debug_assert!(self.depth >= 1);
        self.br(self.depth - 1);
    }

    // Jump to `block $hop` (at depth 2) -> cross-chunk handoff epilogue (multi-chunk only).
    #[inline(never)]
    fn br_hop(&mut self) {
        debug_assert!(self.multi_chunk && self.depth >= 2);
        self.br(self.depth - 2);
    }

    /// Jump to `loop $dispatch` (depth 2 in single-chunk, depth 3 in multi-chunk).
    #[inline(never)]
    fn br_dispatch(&mut self) {
        let target_depth = if self.multi_chunk { 3 } else { 2 };
        debug_assert!(self.depth >= target_depth);
        self.br(self.depth - target_depth);
    }

    #[inline(never)]
    fn fpr32_off(&self, reg: u8) -> u32 {
        let r = (reg & 31) as u32;
        if self.fpu_fr || (r & 1) == 0 {
            Fpu::OFF_FPR + r * 8
        } else {
            Fpu::OFF_FPR + (r & !1) * 8 + 4
        }
    }

    #[inline(never)]
    fn fpr64_off(&self, reg: u8) -> u32 {
        let r = if self.fpu_fr { (reg & 31) as u32 } else { (reg & 30) as u32 };
        Fpu::OFF_FPR + r * 8
    }

    /// Push `gpr[reg]` (i64): instant `local.get` for pinned GPRs, 1 load for others.
    #[inline(never)]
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
    #[inline(never)]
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
    #[inline(never)]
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
    #[inline(never)]
    fn load_all_pinned(&mut self) {
        for i in 0..self.pin_regs.len() {
            let r = self.pin_regs[i];
            self.local_get(L_GPR);
            self.i64_load(3, u32::from(r) * 8);
            self.local_set(L_PR0 + i as u32);
        }
    }

    /// Emit compact exit to unified `$exit` epilogue (body/non-delay).
    #[inline(never)]
    fn emit_exit_body(&mut self, pc: u64, prev_pc: Option<u64>, sub_rem: u32, reason: i32) {
        self.i64_const(pc as i64);
        self.local_set(L_EXIT_PC);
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
    #[inline(never)]
    fn emit_exit_dyn_pc(&mut self, prev_pc: Option<u64>, sub_rem: u32, reason: i32) {
        self.local_get(L_BR_TGT);
        self.local_set(L_EXIT_PC);
        if let Some(pc) = prev_pc {
            self.i32_const(pc as i32);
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

    /// Emit compact delay-slot exit (`in_delay = 1`) to unified `$exit` epilogue.
    #[inline(never)]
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

    /// Fast KSEG0/KSEG1 RDRAM address resolution with compile-time `OOB_MASK | align_mask`,
    /// inline KUSEG/KSSEG/KSEG3 TLB fallback (`FN_TLB_RESOLVE`), and zero-cost `RDP_GUARD`
    /// elision in GPU-RDP mode!
    #[inline(never)]
    fn emit_resolve_kseg0(
        &mut self,
        base_reg: u8,
        imm: u32,
        align_mask: u64,
        is_load: bool,
        side_exit: &SideExitInfo,
    ) {
        if !self.has_tlb && !self.any_kuseg_page {
            // Compact KSEG0/KSEG1-only fast path (zero TLB fallback code when no TLB is active):
            // `rel = gpr[b] + u64::from(imm.wrapping_add(0x8000_0000))` folds `-0xFFFFFFFF80000000`.
            let adj = imm.wrapping_add(0x8000_0000);
            let kseg_mask = (self.oob_mask & !0x2000_0000) | align_mask;
            self.get_gpr(base_reg);
            self.i64_const(u64::from(adj) as i64);
            self.op(0x7C); // i64.add
            self.local_tee(L_X0);
            self.i64_const(kseg_mask as i64);
            self.op(0x83); // i64.and
            self.i64_const(0);
            self.op(0x52); // i64.ne
            self.if_();
            side_exit.emit(self, 4);
            self.end();
            self.local_get(L_X0);
            self.op(0xA7); // i32.wrap_i64
            self.i32_const(!0x2000_0000i32);
            self.op(0x71); // i32.and
            self.local_set(L_T0);
        } else {
            self.get_gpr(base_reg);
            let simm = imm as i32 as i64;
            if simm != 0 {
                self.i64_const(simm);
                self.op(0x7C);
            }
            self.local_tee(L_X1); // save original virtual address for KUSEG TLB fallback
            self.i64_const(0xFFFF_FFFF_8000_0000u64 as i64);
            self.op(0x7D);
            self.i64_const(!0x2000_0000u64 as i64);
            self.op(0x83);
            self.local_tee(L_X0);
            self.i64_const((self.oob_mask | align_mask) as i64);
            self.op(0x83);
            self.i64_const(0);
            self.op(0x52); // != 0 (not in-bounds aligned KSEG0/KSEG1)
            self.if_();
            self.local_get(L_LUT);
            self.local_get(L_X1);
            self.i32_const(align_mask as i32);
            self.i32_const(if is_load { 0 } else { 1 });
            self.call(FN_TLB_RESOLVE);
            self.local_tee(L_T0);
            self.i32_const(0);
            self.op(0x48); // <s 0 (-1 = miss/fault/OOB)
            self.if_();
            side_exit.emit(self, 4);
            self.end();
            self.else_();
            self.local_get(L_X0);
            self.op(0xA7);
            self.local_set(L_T0);
            self.end();
        }
        if is_load && self.has_rdp_guard {
            self.local_get(L_T0);
            self.local_get(L_RDP_C_LO);
            self.op(0x6B);
            self.local_get(L_RDP_C_LEN);
            self.op(0x49);
            self.local_get(L_T0);
            self.local_get(L_RDP_Z_LO);
            self.op(0x6B);
            self.local_get(L_RDP_Z_LEN);
            self.op(0x49);
            self.op(0x72);
            self.if_();
            side_exit.emit(self, 4);
            self.end();
        }
    }

    /// Resolve unaligned KSEG0/KSEG1 RDRAM word address (`LWL`/`LWR`/`SWL`/`SWR`):
    /// stores 4-byte-aligned physical offset into `L_T0` and byte offset `addr & 3` into `L_T1`.
    #[inline(never)]
    fn emit_resolve_kseg0_unaligned(
        &mut self,
        base_reg: u8,
        imm: u32,
        is_load: bool,
        side_exit: &SideExitInfo,
    ) {
        self.get_gpr(base_reg);
        let simm = imm as i32 as i64;
        if simm != 0 {
            self.i64_const(simm);
            self.op(0x7C);
        }
        self.local_tee(L_X0); // full virtual addr
        self.i64_const(!3i64);
        self.op(0x83); // aligned = addr & !3
        self.i64_const(0xFFFF_FFFF_8000_0000u64 as i64);
        self.op(0x7D);
        self.i64_const(!0x2000_0000u64 as i64);
        self.op(0x83);
        self.local_tee(L_X1); // masked aligned phys
        self.i64_const((self.oob_mask | 3) as i64);
        self.op(0x83);
        self.i64_const(0);
        self.op(0x52); // != 0
        if is_load && self.has_rdp_guard {
            self.local_get(L_X1);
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
            self.local_get(L_X1);
            self.op(0xA7);
            self.local_set(L_T0);
        }
        self.local_get(L_X0);
        self.op(0xA7);
        self.i32_const(3);
        self.op(0x71);
        self.local_set(L_T1); // k = addr & 3
    }

    /// Fast 1 KiB sub-block `safe_store_map[phys >> 10]` store commit (2 Wasm ops on hit,
    /// keeping non-compiled `.data` regions on mixed `.text+.data` pages inline at zero extra cost!).
    #[inline(never)]
    fn emit_commit_store(
        &mut self,
        bytes: u32,
        side_exit: &SideExitInfo,
        self_mod_exit: &SelfModExitInfo,
    ) {
        self.local_get(L_SAFE_MAP);
        self.local_get(L_T0);
        self.i32_const(SAFE_MAP_SHIFT as i32);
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

    /// Emit a call to an in-module pure-integer FPU helper `(ctx, fpu, word, args...) -> i32`,
    /// side-exiting on non-zero return when `check_trap` is true.
    #[inline(never)]
    fn emit_fpu_call(
        &mut self,
        imm: u32,
        fn_idx: u32,
        args: &[i32],
        check_trap: bool,
        side_exit: &SideExitInfo,
    ) {
        self.local_get(L_CTX);
        self.local_get(L_FPU);
        self.i32_const(imm as i32);
        for &arg in args {
            self.i32_const(arg);
        }
        self.call(fn_idx);
        if check_trap {
            self.if_();
            side_exit.emit(self, 6);
            self.end();
        } else {
            self.op(0x1A); // drop
        }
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
            // DADD (50) / DSUB (51): 64-bit signed-overflow-trapping add/sub.
            50 | 51 => {
                self.get_gpr(b);
                self.local_set(L_X0);
                self.get_gpr(c);
                self.local_set(L_X1);
                // DADD overflow: (~(a ^ b) & (a ^ res)) <s 0
                // DSUB overflow: ((a ^ b) & (a ^ res)) <s 0
                self.local_get(L_X0);
                self.local_get(L_X1);
                self.op(0x85); // i64.xor
                if ins.tag == 50 {
                    self.i64_const(-1);
                    self.op(0x85); // bitwise not
                }
                self.local_get(L_X0);
                self.local_get(L_X1);
                self.op(if ins.tag == 50 { 0x7C } else { 0x7D }); // i64.add / i64.sub
                self.local_tee(L_X1); // L_X1 = res
                self.local_get(L_X0);
                self.op(0x85); // res ^ a
                self.op(0x83); // i64.and
                self.i64_const(0);
                self.op(0x53); // i64.lt_s
                self.if_();
                side_exit.emit(self, 6);
                self.end();
                if a != 0 {
                    self.local_get(L_X1);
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
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_MUL_S,
                        &[self.fpr32_off(fs) as i32, self.fpr32_off(ft) as i32, self.fpr32_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 16 && (funct == 0 || funct == 1) {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_ADD_S,
                        &[
                            self.fpr32_off(fs) as i32,
                            self.fpr32_off(ft) as i32,
                            self.fpr32_off(fd) as i32,
                            if funct == 1 { 0x8000_0000u32 as i32 } else { 0 },
                        ],
                        true,
                        side_exit,
                    );
                } else if fmt == 16 && funct == 3 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_DIV_S,
                        &[self.fpr32_off(fs) as i32, self.fpr32_off(ft) as i32, self.fpr32_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 16 && funct == 4 && ft == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_SQRT_S,
                        &[self.fpr32_off(fs) as i32, self.fpr32_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 20 && funct == 32 && ft == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_CVT_S_W,
                        &[self.fpr32_off(fs) as i32, self.fpr32_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 16 && matches!(funct, 12..=15 | 36) && ft == 0 {
                    let rm_arg = if funct == 36 { 4 } else { (funct & 3) as i32 };
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_TO_W_S,
                        &[self.fpr32_off(fs) as i32, self.fpr32_off(fd) as i32, rm_arg],
                        true,
                        side_exit,
                    );
                } else if fmt == 16 && funct >= 48 && fd == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_CMP_S,
                        &[self.fpr32_off(fs) as i32, self.fpr32_off(ft) as i32, (funct & 15) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 17 && (funct == 5 || funct == 7) && ft == 0 {
                    // ABS.D (5) / NEG.D (7) pure-integer fast path
                    self.local_get(L_FPU);
                    self.i64_load(3, self.fpr64_off(fs));
                    self.local_tee(L_X0);
                    self.i64_const(52);
                    self.op(0x88);
                    self.op(0xA7);
                    self.i32_const(0x7FF);
                    self.op(0x71);
                    self.i32_const(1);
                    self.op(0x6B);
                    self.i32_const(2046);
                    self.op(0x49); // (ex - 1) <u 2046 (normal)
                    self.local_get(L_X0);
                    self.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
                    self.op(0x83);
                    self.op(0x50); // == 0 (±0)
                    self.op(0x72);
                    self.if_();
                    self.local_get(L_FPU);
                    self.local_get(L_FPU);
                    self.i32_load(2, Fpu::OFF_FCSR);
                    self.i32_const(!(0x3F << 12));
                    self.op(0x71);
                    self.i32_store(2, Fpu::OFF_FCSR);
                    self.local_get(L_FPU);
                    self.local_get(L_X0);
                    if funct == 5 {
                        self.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
                        self.op(0x83);
                    } else {
                        self.i64_const(0x8000_0000_0000_0000u64 as i64);
                        self.op(0x85);
                    }
                    self.i64_store(3, self.fpr64_off(fd));
                    self.else_();
                    self.local_get(L_CTX);
                    self.i32_const(imm as i32);
                    self.call(FN_IMP_FPU);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                    self.end();
                } else if fmt == 17 && funct == 2 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_MUL_D,
                        &[self.fpr64_off(fs) as i32, self.fpr64_off(ft) as i32, self.fpr64_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 17 && (funct == 0 || funct == 1) {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_ADD_D,
                        &[
                            self.fpr64_off(fs) as i32,
                            self.fpr64_off(ft) as i32,
                            self.fpr64_off(fd) as i32,
                            if funct == 1 { 1 } else { 0 },
                        ],
                        true,
                        side_exit,
                    );
                } else if fmt == 17 && funct == 3 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_DIV_D,
                        &[self.fpr64_off(fs) as i32, self.fpr64_off(ft) as i32, self.fpr64_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 17 && funct == 32 && ft == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_CVT_S_D,
                        &[self.fpr64_off(fs) as i32, self.fpr32_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 16 && funct == 33 && ft == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_CVT_D_S,
                        &[self.fpr32_off(fs) as i32, self.fpr64_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 20 && funct == 33 && ft == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_CVT_D_W,
                        &[self.fpr32_off(fs) as i32, self.fpr64_off(fd) as i32],
                        false,
                        side_exit,
                    );
                } else if fmt == 17 && funct == 13 && ft == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_TRUNC_W_D,
                        &[self.fpr64_off(fs) as i32, self.fpr32_off(fd) as i32],
                        true,
                        side_exit,
                    );
                } else if fmt == 17 && funct >= 48 && fd == 0 {
                    self.emit_fpu_call(
                        imm,
                        FN_FPU_CMP_D,
                        &[self.fpr64_off(fs) as i32, self.fpr64_off(ft) as i32, (funct & 15) as i32],
                        true,
                        side_exit,
                    );
                } else {
                    self.local_get(L_CTX);
                    self.i32_const(imm as i32);
                    self.call(FN_IMP_FPU);
                    self.if_();
                    side_exit.emit(self, 6);
                    self.end();
                }
            }
            32 if matches!(b, 0 | 1 | 2 | 4 | 5 | 6) => match b {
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
                2 => {
                    // CFC1: FCR0 (0x0000_0B00), FCR31 (FCSR), else 0
                    if a != 0 {
                        match c {
                            0 => self.i64_const(i64::from(crate::fpu::FCR0_VR4300)),
                            31 => {
                                self.local_get(L_FPU);
                                self.i32_load(2, Fpu::OFF_FCSR);
                                self.op(0xAC);
                            }
                            _ => self.i64_const(0),
                        }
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
                6 => {
                    // CTC1: only FCR31 (FCSR) is writable; traps iff written Cause enables an FPE.
                    if c == 31 {
                        self.get_gpr(a);
                        self.op(0xA7);
                        self.i32_const(FCSR_WRITABLE as i32);
                        self.op(0x71);
                        self.local_tee(L_T0);
                        // cause = (new_fcsr >> 12) & 0x3F; enables = (new_fcsr >> 7) & 0x1F
                        self.i32_const(12);
                        self.op(0x76);
                        self.i32_const(0x3F);
                        self.op(0x71);
                        self.local_get(L_T0);
                        self.i32_const(7);
                        self.op(0x76);
                        self.i32_const(0x1F);
                        self.op(0x71);
                        self.i32_const(0x20); // EXC_UNIMPLEMENTED
                        self.op(0x72);
                        self.op(0x71); // cause & (enables | EXC_UNIMPLEMENTED)
                        self.if_();
                        side_exit.emit(self, 6);
                        self.end();
                        self.local_get(L_FPU);
                        self.local_get(L_T0);
                        self.i32_store(2, Fpu::OFF_FCSR);
                    }
                }
                _ => unreachable!(),
            },
            77 => {
                // LWL inline fast path (zero pinned-GPR flush / zero host call!)
                self.emit_resolve_kseg0_unaligned(b, imm, true, side_exit);
                if a != 0 {
                    // m = bswap32(ram[L_T0]), sh = L_T1 << 3
                    self.local_get(L_RAM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.i32_load(2, 0);
                    self.call(FN_BSWAP32);
                    self.local_get(L_T1);
                    self.i32_const(3);
                    self.op(0x74);
                    self.local_tee(L_T1); // sh = 8 * k
                    self.op(0x74); // m << sh
                    self.get_gpr(a);
                    self.op(0xA7);
                    self.i32_const(1);
                    self.local_get(L_T1);
                    self.op(0x74);
                    self.i32_const(1);
                    self.op(0x6B); // keep = (1 << sh) - 1
                    self.op(0x71); // (t as u32) & keep
                    self.op(0x72); // or
                    self.op(0xAC); // sext32
                    self.set_gpr(a);
                }
            }
            78 => {
                // LWR inline fast path (zero pinned-GPR flush / zero host call!)
                self.emit_resolve_kseg0_unaligned(b, imm, true, side_exit);
                if a != 0 {
                    self.local_get(L_RAM);
                    self.local_get(L_T0);
                    self.op(0x6A);
                    self.i32_load(2, 0);
                    self.call(FN_BSWAP32);
                    self.local_set(L_T0); // m
                    self.local_get(L_T1);
                    self.i32_const(3);
                    self.op(0x46); // k == 3?
                    self.if_();
                    self.local_get(L_T0);
                    self.op(0xAC); // sext32(m)
                    self.set_gpr(a);
                    self.else_();
                    // shift = (3 - k) << 3
                    self.i32_const(3);
                    self.local_get(L_T1);
                    self.op(0x6B);
                    self.i32_const(3);
                    self.op(0x74);
                    self.local_set(L_T1); // shift
                    self.get_gpr(a);
                    self.i32_const(-1);
                    self.local_get(L_T1);
                    self.op(0x76); // mask = u32::MAX >> shift
                    self.op(0xAD); // zext64(mask)
                    self.i64_const(-1);
                    self.op(0x85); // !zext64(mask)
                    self.op(0x83); // t & !mask
                    self.local_get(L_T0);
                    self.local_get(L_T1);
                    self.op(0x76); // m >> shift
                    self.op(0xAD); // zext64
                    self.op(0x84); // or
                    self.set_gpr(a);
                    self.end();
                }
            }
            79 | 80 => {
                // SWL (79) / SWR (80) inline fast path via emit_commit_store(4)!
                self.emit_resolve_kseg0_unaligned(b, imm, false, side_exit);
                // Compute shift amount into L_T1 first, keeping phys in L_T0.
                if ins.tag == 79 {
                    self.local_get(L_T1);
                    self.i32_const(3);
                    self.op(0x74); // sh = k << 3
                    self.local_set(L_T1);
                } else {
                    self.i32_const(3);
                    self.local_get(L_T1);
                    self.op(0x6B);
                    self.i32_const(3);
                    self.op(0x74); // sh = (3 - k) << 3
                    self.local_set(L_T1);
                }
                // m = bswap32(ram[L_T0])
                self.local_get(L_RAM);
                self.local_get(L_T0);
                self.op(0x6A);
                self.i32_load(2, 0);
                self.call(FN_BSWAP32);
                // !mask
                self.i32_const(-1);
                self.local_get(L_T1);
                self.op(if ins.tag == 79 { 0x76 } else { 0x74 }); // shr_u / shl
                self.i32_const(-1);
                self.op(0x73); // xor -1
                self.op(0x71); // m & !mask
                // (t as u32) >> sh  (SWL)  or  (t as u32) << sh  (SWR)
                self.get_gpr(a);
                self.op(0xA7);
                self.local_get(L_T1);
                self.op(if ins.tag == 79 { 0x76 } else { 0x74 });
                self.op(0x72); // or
                self.op(0xAD); // zext64
                self.local_set(L_X1);
                self.emit_commit_store(4, side_exit, self_mod_exit);
            }
            76 if c == 0 && matches!(b, 9 | 11 | 12 | 13 | 14) => {
                // Inline read-only MFC0 COUNT/COMPARE/STATUS/CAUSE/EPC (zero GPR flush / host call!).
                if a != 0 {
                    match b {
                        9 => {
                            self.local_get(L_CTX);
                            self.i32_load(2, CpuJitCtx::OFF_COP0_COUNT);
                            self.local_get(L_DONE);
                            self.op(0x6A);
                            if step_idx != 0 {
                                self.i32_const(step_idx as i32);
                                self.op(0x6A);
                            }
                            self.op(0xAC);
                        }
                        11 => {
                            self.local_get(L_CTX);
                            self.i32_load(2, CpuJitCtx::OFF_COP0_COMPARE);
                            self.op(0xAC);
                        }
                        12 => {
                            self.local_get(L_CTX);
                            self.i32_load(2, CpuJitCtx::OFF_COP0_STATUS);
                            self.op(0xAC);
                        }
                        13 => {
                            self.local_get(L_CTX);
                            self.i32_load(2, CpuJitCtx::OFF_COP0_CAUSE);
                            self.op(0xAC);
                        }
                        14 => {
                            self.local_get(L_CTX);
                            self.i32_load(2, CpuJitCtx::OFF_COP0_EPC);
                            self.op(0xAC);
                        }
                        _ => unreachable!(),
                    }
                    self.set_gpr(a);
                }
            }
            76 if c == 1 && b == 12 => {
                // Inline MTC0 STATUS (e.g. `osSetIntMask()` inside hot loops): side-exits on
                // KSU/RE, CU1/FR toggle, STATUS_RESET, or newly-enabled pending interrupt.
                self.get_gpr(a);
                self.op(0xA7);
                self.local_tee(L_T0);
                self.i32_const((crate::cop0::KSU | crate::cop0::RE) as i32);
                self.op(0x71);
                self.if_();
                side_exit.emit(self, 6);
                self.end();

                self.local_get(L_T0);
                self.i32_const(crate::cop0::STATUS_WRITABLE as i32);
                self.op(0x71);
                self.local_tee(L_T0);

                // ((ns ^ cop0_status) & (CU1 | FR)) != 0
                self.local_get(L_CTX);
                self.i32_load(2, CpuJitCtx::OFF_COP0_STATUS);
                self.op(0x73);
                self.i32_const((crate::cop0::CU1 | crate::cop0::FR) as i32);
                self.op(0x71);
                // || ns == STATUS_RESET
                self.local_get(L_T0);
                self.i32_const(crate::cop0::STATUS_RESET as i32);
                self.op(0x46);
                self.op(0x72);
                // || (((ns & (IE | EXL | ERL)) == IE) && ((cop0_cause & ns & 0xFF00) != 0))
                self.local_get(L_T0);
                self.i32_const((crate::cop0::IE | crate::cop0::EXL | crate::cop0::ERL) as i32);
                self.op(0x71);
                self.i32_const(crate::cop0::IE as i32);
                self.op(0x46);
                self.local_get(L_CTX);
                self.i32_load(2, CpuJitCtx::OFF_COP0_CAUSE);
                self.local_get(L_T0);
                self.op(0x71);
                self.i32_const(0xFF00);
                self.op(0x71);
                self.i32_const(0);
                self.op(0x47);
                self.op(0x71);
                self.op(0x72);
                self.if_();
                side_exit.emit(self, 6);
                self.end();

                self.local_get(L_CTX);
                self.local_get(L_T0);
                self.i32_store(2, CpuJitCtx::OFF_COP0_STATUS);
            }
            32 | 76 => {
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
            83 => {
                // Inline MIPS trap check (`TGE`/`TGEU`/`TLT`/`TLTU`/`TEQ`/`TNE` & immediate
                // variants, e.g. LLVM/Zig `TEQ rt, $0, 7` after `DIV`/`DIVU`): zero-cost fallthrough
                // when not triggered, clean side-exit to interpreter on trap.
                self.get_gpr(b);
                if (a & 0x80) != 0 {
                    self.i64_const(imm as i32 as i64);
                } else {
                    self.get_gpr(c);
                }
                let cmp_op = match a & 7 {
                    0 => 0x57, // i64.ge_s (TGE/TGEI)
                    1 => 0x58, // i64.ge_u (TGEU/TGEIU)
                    2 => 0x53, // i64.lt_s (TLT/TLTI)
                    3 => 0x54, // i64.lt_u (TLTU/TLTIU)
                    4 => 0x51, // i64.eq   (TEQ/TEQI)
                    _ => 0x52, // i64.ne   (TNE/TNEI)
                };
                self.op(cmp_op);
                self.if_();
                side_exit.emit(self, 6);
                self.end();
            }
            _ => unreachable!("unsupported tag {} reached emit_insn", ins.tag),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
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
        vpc_to_target: &[(u64, u32)],
    ) {
        if is_taken_branch {
            let back = prev_pc.wrapping_sub(target_vpc);
            if back.wrapping_sub(4) <= idle::MAX_STRAIGHT_BACK_BYTES - 4 {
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

        let Ok(tpos) = vpc_to_target.binary_search_by_key(&target_vpc, |e| e.0) else {
            self.emit_exit_body(target_vpc, Some(prev_pc), 0, 1);
            return;
        };
        let packed = vpc_to_target[tpos].1;
        let dst_page = ((packed >> 10) & 63) as usize;
        let dst_blk = (packed & 1023) as usize;

        if dst_page != cur_page_idx && (pages[dst_page].is_kuseg || self.has_rdp_guard) {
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

    #[inline(never)]
    fn emit_jump_dynamic(&mut self, prev_pc: Option<u64>) {
        // Reject non-canonical 64-bit targets OR misaligned targets (`lo & 3 != 0`),
        // which also prevents `-1` (`0xFFFF_FFFF_FFFF_FFFF`) from colliding with the
        // empty LUT sentinel `0x0000_0000_FFFF_FFFF`.
        self.local_get(L_BR_TGT);
        self.op(0xA7);
        self.local_tee(L_T0);
        self.op(0xAC);
        self.local_get(L_BR_TGT);
        self.op(0x52);
        self.local_get(L_T0);
        self.i32_const(3);
        self.op(0x71);
        self.op(0x72);
        self.if_();
        self.emit_exit_dyn_pc(prev_pc, 0, 2);
        self.end();

        // Fused LUT byte offset: (((lo >> 2) ^ (lo >> 13)) & LUT_MASK) << 3
        // == ((lo << 1) ^ (lo >> 10)) & (LUT_MASK << 3) because `lo & 3 == 0` above.
        self.local_get(L_LUT);
        self.local_get(L_T0);
        self.i32_const(1);
        self.op(0x74);
        self.local_get(L_T0);
        self.i32_const(10);
        self.op(0x76);
        self.op(0x73);
        self.i32_const((LUT_MASK << 3) as i32);
        self.op(0x71);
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
        self.local_set(L_T1);
        if self.any_kuseg_page || self.has_rdp_guard {
            self.local_get(L_TLB);
            self.local_get(L_T1);
            self.i32_const(10);
            self.op(0x76);
            self.i32_const(63);
            self.op(0x71);
            self.op(0xAD);
            self.op(0x88);
            self.i64_const(1);
            self.op(0x83);
            self.op(0x50);
            self.if_();
            self.emit_exit_dyn_pc(prev_pc, 0, 3);
            self.end();
        }

        if let Some(pc) = prev_pc {
            self.i32_const(pc as i32);
            self.local_set(L_PREV_PC32);
        }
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
    #[inline(never)]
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
    #[inline(never)]
    fn emit(&self, w: &mut WasmBuf) {
        match *self {
            SelfModExitInfo::Body { cur_pc, retired_after } => {
                w.emit_exit_body(cur_pc.wrapping_add(4), Some(cur_pc), retired_after, 6);
            }
            SelfModExitInfo::DelayConst { delay_pc, target_pc, retired_after } => {
                w.emit_exit_body(target_pc, Some(delay_pc), retired_after, 6);
            }
            SelfModExitInfo::DelayDyn { delay_pc, retired_after } => {
                w.emit_exit_dyn_pc(Some(delay_pc), retired_after, 6);
            }
        }
    }
}

#[inline(never)]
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

/// Compile-time Wasm bytecode buffer for static in-module FPU/TLB helpers.
/// Evaluates entirely at Rust compile time so the 17 static helper functions occupy
/// ~3.5 KiB of `.rodata` instead of ~50 KiB of runtime builder code in `longcouch_64.wasm`.
struct ConstWasmBuf<const N: usize> {
    b: [u8; N],
    len: usize,
}

impl<const N: usize> ConstWasmBuf<N> {
    const fn new() -> Self {
        Self { b: [0u8; N], len: 0 }
    }

    const fn op(&mut self, opcode: u8) {
        self.b[self.len] = opcode;
        self.len += 1;
    }

    const fn block(&mut self) {
        self.op(0x02);
        self.op(0x40);
    }

    const fn if_(&mut self) {
        self.op(0x04);
        self.op(0x40);
    }

    const fn else_(&mut self) {
        self.op(0x05);
    }

    const fn end(&mut self) {
        self.op(0x0B);
    }

    const fn uleb(&mut self, mut v: u32) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            self.op(byte);
            if v == 0 {
                break;
            }
        }
    }

    const fn sleb32(&mut self, mut v: i32) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
            if !done {
                byte |= 0x80;
            }
            self.op(byte);
            if done {
                break;
            }
        }
    }

    const fn sleb64(&mut self, mut v: i64) {
        loop {
            let mut byte = (v & 0x7F) as u8;
            v >>= 7;
            let done = (v == 0 && (byte & 0x40) == 0) || (v == -1 && (byte & 0x40) != 0);
            if !done {
                byte |= 0x80;
            }
            self.op(byte);
            if done {
                break;
            }
        }
    }

    const fn local_get(&mut self, idx: u32) {
        self.op(0x20);
        self.uleb(idx);
    }

    const fn local_set(&mut self, idx: u32) {
        self.op(0x21);
        self.uleb(idx);
    }

    const fn local_tee(&mut self, idx: u32) {
        self.op(0x22);
        self.uleb(idx);
    }

    const fn i32_const(&mut self, v: i32) {
        self.op(0x41);
        self.sleb32(v);
    }

    const fn i64_const(&mut self, v: i64) {
        self.op(0x42);
        self.sleb64(v);
    }

    const fn i32_load(&mut self, align: u32, offset: u32) {
        self.op(0x28);
        self.uleb(align);
        self.uleb(offset);
    }

    const fn i64_load(&mut self, align: u32, offset: u32) {
        self.op(0x29);
        self.uleb(align);
        self.uleb(offset);
    }

    const fn i32_store(&mut self, align: u32, offset: u32) {
        self.op(0x36);
        self.uleb(align);
        self.uleb(offset);
    }

    const fn i64_store(&mut self, align: u32, offset: u32) {
        self.op(0x37);
        self.uleb(align);
        self.uleb(offset);
    }

    const fn call(&mut self, fn_idx: u32) {
        self.op(0x10);
        self.uleb(fn_idx);
    }

    const fn br(&mut self, rel_depth: u32) {
        self.op(0x0C);
        self.uleb(rel_depth);
    }
}

macro_rules! const_wasm_fn {
    ($name:ident, $builder:expr) => {
        const $name: &[u8] = {
            const RAW: ConstWasmBuf<768> = $builder;
            const LEN: usize = RAW.len;
            const TRIMMED: [u8; LEN] = {
                let mut out = [0u8; LEN];
                let mut i = 0;
                while i < LEN {
                    out[i] = RAW.b[i];
                    i += 1;
                }
                out
            };
            &TRIMMED
        };
    };
}

/// Tiny internal `bswap32(x: i32) -> i32`.
const fn emit_fn_bswap32() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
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
    w
}

/// Pure-integer single-precision `MUL.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::mul_s_fast` + exact-zero fast path).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off) -> i32`.
const fn emit_fn_fpu_mul_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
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
    w
}

/// Pure-integer single-precision `ADD.S` / `SUB.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::add_s_fast` + exact-zero fast path).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off, 6: xor_y) -> i32`.
const fn emit_fn_fpu_add_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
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
    w
}

/// Pure-integer single-precision `C.cond.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs:389-401`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: cond) -> i32`.
const fn emit_fn_fpu_cmp_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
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
    w
}

/// Pure-integer single-precision `DIV.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::div_s_fast`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off) -> i32`.
const fn emit_fn_fpu_div_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 11 i32 (6..=16) + 3 i64 (17..=19)
    const X: u32 = 6;
    const Y: u32 = 7;
    const EX: u32 = 8;
    const EY: u32 = 9;
    const LT: u32 = 10;
    const BIASED: u32 = 11;
    const K: u32 = 12;
    const HALF: u32 = 13;
    const STICKY: u32 = 14;
    const FCSR: u32 = 15;
    const SIGN: u32 = 16;
    const MA: u32 = 17;
    const MB: u32 = 18;
    const Q: u32 = 19;

    w.uleb(2);
    w.uleb(11);
    w.op(0x7F);
    w.uleb(3);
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

    // ma = u64((x & 0x7FFFFF) | 0x800000), mb = u64((y & 0x7FFFFF) | 0x800000)
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.op(0xAD);
    w.local_tee(MA);
    w.local_get(Y);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.op(0xAD);
    w.local_tee(MB);
    w.op(0x54); // i64.lt_u
    w.local_set(LT);

    // biased = ex - ey + 127 - lt
    w.local_get(EX);
    w.local_get(EY);
    w.op(0x6B);
    w.i32_const(127);
    w.op(0x6A);
    w.local_get(LT);
    w.op(0x6B);
    w.local_tee(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(252);
    w.op(0x4D); // (biased - 1) <=u 252
    w.if_();

    // num = ma << (24 + lt) -> overwrite MA
    w.local_get(MA);
    w.i32_const(24);
    w.local_get(LT);
    w.op(0x6A);
    w.op(0xAD);
    w.op(0x86); // i64.shl
    w.local_tee(MA); // MA = num
    w.local_get(MB);
    w.op(0x80); // i64.div_u
    w.local_tee(Q);
    w.i64_const(1);
    w.op(0x88); // shr_u 1
    w.op(0xA7);
    w.local_set(K);

    w.local_get(Q);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x71);
    w.local_set(HALF);

    // sticky = (num - q * mb) != 0
    w.local_get(MA);
    w.local_get(Q);
    w.local_get(MB);
    w.op(0x7E); // i64.mul
    w.op(0x52); // i64.ne
    w.local_set(STICKY);

    // inexact -> LT (reuse)
    w.local_get(HALF);
    w.local_get(STICKY);
    w.op(0x72);
    w.local_set(LT);

    // fcsr = fpu.fcsr
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if !((fcsr & 0x80) != 0 && inexact != 0)
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(LT);
    w.op(0x71);
    w.op(0x45);
    w.if_();

    w.local_get(X);
    w.local_get(Y);
    w.op(0x73);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.local_set(SIGN);

    // up -> EX (reuse)
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(EX); // rm
    w.op(0x45); // rm == 0
    w.if_();
    // half & (sticky | (k & 1))
    w.local_get(HALF);
    w.local_get(STICKY);
    w.local_get(K);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(EX);
    w.else_();
    // inexact & (((rm == 2) & (sign == 0)) | ((rm == 3) & (sign != 0)))
    w.local_get(LT);
    w.local_get(EX);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x45);
    w.op(0x71);
    w.local_get(EX);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(EX);
    w.end();

    // fpu.fcsr = (fcsr & !0x3F000) | (inexact * 0x1004)
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(LT);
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
    w.local_get(EX);
    w.op(0x6A);
    w.op(0x72);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.else_();
    // 0 / normal exact zero fast path
    w.local_get(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49);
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

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer `CVT.S.W` fast path (ZERO host FP per `LLP 0001#d1`, full 32-bit `i32`
/// range, 100% bit-exact with `fpu.rs:455-486`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off) -> i32`.
const fn emit_fn_fpu_cvt_s_w() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra i32 locals: V=5, MAG=6, WIDTH=7, SH=8, KEPT=9, REM=10, FCSR=11, UP=12
    const V: u32 = 5;
    const MAG: u32 = 6;
    const WIDTH: u32 = 7;
    const SH: u32 = 8;
    const KEPT: u32 = 9;
    const REM: u32 = 10;
    const FCSR: u32 = 11;
    const UP: u32 = 12;

    w.uleb(1);
    w.uleb(8);
    w.op(0x7F);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(V);
    w.op(0x45); // v == 0
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i32_const(0);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    // mag = if v <s 0 { 0 - v } else { v } (works for i32::MIN too: 0 - 0x80000000 = 0x80000000)
    w.i32_const(0);
    w.local_get(V);
    w.op(0x6B);
    w.local_get(V);
    w.local_get(V);
    w.i32_const(0);
    w.op(0x48); // lt_s
    w.op(0x1B); // select
    w.local_tee(MAG);
    // width = 32 - clz(mag)
    w.i32_const(32);
    w.local_get(MAG);
    w.op(0x67); // i32.clz
    w.op(0x6B);
    w.local_set(WIDTH);

    w.i32_const(1 << 24);
    w.op(0x49); // mag <u (1 << 24)
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);

    // fpu[fd_off] = (v & 0x8000_0000) | ((126 + width) << 23) | ((mag << (24 - width)) & 0x7F_FFFF)
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(V);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.i32_const(126);
    w.local_get(WIDTH);
    w.op(0x6A);
    w.i32_const(23);
    w.op(0x74);
    w.op(0x72);
    w.local_get(MAG);
    w.i32_const(24);
    w.local_get(WIDTH);
    w.op(0x6B);
    w.op(0x74);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.op(0x72);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();

    // mag >= (1 << 24): shift = width - 24 (1..=8)
    w.local_get(WIDTH);
    w.i32_const(24);
    w.op(0x6B);
    w.local_set(SH);
    w.local_get(MAG);
    w.local_get(SH);
    w.op(0x76); // mag >>u sh
    w.local_set(KEPT);
    // rem = mag & ((1 << sh) - 1)
    w.i32_const(1);
    w.local_get(SH);
    w.op(0x74);
    w.i32_const(1);
    w.op(0x6B);
    w.local_get(MAG);
    w.op(0x71);
    w.local_set(REM);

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
    w.op(0x45);
    w.if_();
    // rm -> UP (temp)
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(UP);
    w.op(0x45); // rm == 0 (RN)
    w.if_();
    // (rem + (kept & 1)) >u (1 << (sh - 1))
    w.local_get(REM);
    w.local_get(KEPT);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.i32_const(1);
    w.local_get(SH);
    w.i32_const(1);
    w.op(0x6B);
    w.op(0x74);
    w.op(0x4B); // gt_u
    w.local_set(UP);
    w.else_();
    // (rem != 0) & (((rm == 2) & (v >=s 0)) | ((rm == 3) & (v <s 0)))
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(UP);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(V);
    w.i32_const(0);
    w.op(0x4E); // ge_s
    w.op(0x71);
    w.local_get(UP);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(V);
    w.i32_const(0);
    w.op(0x48); // lt_s
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(UP);
    w.end();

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

    // bits = (v & 0x8000_0000) | (((125 + width) << 23) + kept + up)
    // (Note: when kept + up == 1 << 24, the addition carries +1 into exponent automatically.)
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(V);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.i32_const(125);
    w.local_get(WIDTH);
    w.op(0x6A);
    w.i32_const(23);
    w.op(0x74);
    w.local_get(KEPT);
    w.op(0x6A);
    w.local_get(UP);
    w.op(0x6A);
    w.op(0x72);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer `ROUND.W.S`/`TRUNC.W.S`/`CEIL.W.S`/`FLOOR.W.S`/`CVT.W.S` fast path
/// (ZERO host FP per `LLP 0001#d1`, 100% bit-exact with `fpu.rs`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off, 5: rm_arg) -> i32`.
/// `rm_arg`: 0=RN, 1=RZ, 2=RP, 3=RM, 4=use `fcsr & 3`.
const fn emit_fn_fpu_to_w_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra i32 locals: X=6, EX=7, VAL=8, INEXACT=9, M=10, E=11, FCSR=12, RM=13, REM=14
    const X: u32 = 6;
    const EX: u32 = 7;
    const VAL: u32 = 8;
    const INEXACT: u32 = 9;
    const M: u32 = 10;
    const E: u32 = 11;
    const FCSR: u32 = 12;
    const RM: u32 = 13;
    const REM: u32 = 14;

    w.uleb(1);
    w.uleb(9);
    w.op(0x7F);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45); // == 0 (±0)
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i32_const(0);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    // ex = (x >> 23) & 0xFF; fast iff 1 <= ex <= 157 (result magnitude strictly < 2^31 always)
    w.local_get(X);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.local_tee(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(157);
    w.op(0x49);
    w.if_();

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // rm = if rm_arg == 4 { fcsr & 3 } else { rm_arg }
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_get(5);
    w.local_get(5);
    w.i32_const(4);
    w.op(0x46);
    w.op(0x1B);
    w.local_set(RM);

    w.local_get(EX);
    w.i32_const(127);
    w.op(0x49); // ex <u 127 (0 < |x| < 1)
    w.if_();
    w.i32_const(1);
    w.local_set(INEXACT);
    w.local_get(RM);
    w.i32_const(1);
    w.op(0x46); // RZ
    w.if_();
    w.i32_const(0);
    w.local_set(VAL);
    w.else_();
    w.local_get(RM);
    w.op(0x45); // RN
    w.if_();
    // ex == 126 && (x & 0x7F_FFFF) != 0 (strictly > 0.5; exact 0.5 rounds to even 0)
    w.local_get(EX);
    w.i32_const(126);
    w.op(0x46);
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.local_set(VAL);
    w.else_();
    // RP (2): !neg; RM (3): neg
    w.local_get(RM);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x4E); // >=s 0 (!neg)
    w.op(0x71);
    w.local_get(RM);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x48); // <s 0 (neg)
    w.op(0x71);
    w.op(0x72);
    w.local_set(VAL);
    w.end();
    w.end();
    w.else_();
    // m = (x & 0x7F_FFFF) | 0x80_0000
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.local_set(M);
    // e = ex - 150
    w.local_get(EX);
    w.i32_const(150);
    w.op(0x6B);
    w.local_tee(E);
    w.i32_const(0);
    w.op(0x4E); // e >=s 0
    w.if_();
    w.local_get(M);
    w.local_get(E);
    w.op(0x74); // m << e
    w.local_set(VAL);
    w.i32_const(0);
    w.local_set(INEXACT);
    w.else_();
    // sh = 0 - e (1..=23) -> E
    w.i32_const(0);
    w.local_get(E);
    w.op(0x6B);
    w.local_set(E);
    w.local_get(M);
    w.local_get(E);
    w.op(0x76); // kept = m >>u sh
    w.local_set(VAL);
    // rem = m & ((1 << sh) - 1)
    w.local_get(M);
    w.i32_const(1);
    w.local_get(E);
    w.op(0x74);
    w.i32_const(1);
    w.op(0x6B);
    w.op(0x71);
    w.local_tee(REM);
    w.i32_const(0);
    w.op(0x47);
    w.local_tee(INEXACT);
    w.if_();
    w.local_get(RM);
    w.op(0x45); // RN
    w.if_();
    w.local_get(VAL);
    w.local_get(REM);
    w.local_get(VAL);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.i32_const(1);
    w.local_get(E);
    w.i32_const(1);
    w.op(0x6B);
    w.op(0x74);
    w.op(0x4B); // (rem + (kept & 1)) >u (1 << (sh - 1))
    w.op(0x6A);
    w.local_set(VAL);
    w.else_();
    w.local_get(VAL);
    w.local_get(RM);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x4E);
    w.op(0x71);
    w.local_get(RM);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x48);
    w.op(0x71);
    w.op(0x72);
    w.op(0x6A);
    w.local_set(VAL);
    w.end();
    w.end();
    w.end();
    w.end();

    // if x <s 0: val = 0 - val
    w.i32_const(0);
    w.local_get(VAL);
    w.op(0x6B);
    w.local_get(VAL);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x48); // lt_s
    w.op(0x1B);
    w.local_set(VAL);

    // if !((fcsr & 0x80) != 0 && inexact != 0)
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(INEXACT);
    w.op(0x71);
    w.op(0x45);
    w.if_();
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(INEXACT);
    w.i32_const(0x1004);
    w.op(0x6C);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(VAL);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer single-precision `SQRT.S` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::sqrt_s_fast` using 5 exact integer Newton steps).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off) -> i32`.
const fn emit_fn_fpu_sqrt_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 7 i32 (5..=11) + 2 i64 (12..=13)
    const X: u32 = 5;
    const EX: u32 = 6;
    const E: u32 = 7;
    const GUARD: u32 = 8;
    const INX: u32 = 9;
    const FCSR: u32 = 10;
    const UP: u32 = 11;
    const N: u32 = 12;
    const R: u32 = 13;

    w.uleb(2);
    w.uleb(7);
    w.op(0x7F);
    w.uleb(2);
    w.op(0x7E);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45); // ±0
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(X); // preserves -0.0
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    // Positive normal: (x >=s 0) && ((ex - 1) <u 254)
    w.local_get(X);
    w.i32_const(23);
    w.op(0x76);
    w.i32_const(0xFF);
    w.op(0x71);
    w.local_tee(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49);
    w.local_get(X);
    w.i32_const(0);
    w.op(0x4E); // >=s 0
    w.op(0x71);
    w.if_();

    // e = ex - 127
    w.local_get(EX);
    w.i32_const(127);
    w.op(0x6B);
    w.local_set(E);

    // n = u64((x & 0x7F_FFFF) | 0x80_0000) << (25 + (e & 1))
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.i32_const(0x80_0000);
    w.op(0x72);
    w.op(0xAD);
    w.i32_const(25);
    w.local_get(E);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.op(0xAD);
    w.op(0x86);
    w.local_set(N);

    // Exact integer isqrt(n) for n in [2^48, 2^50) via 5 Newton steps from r = 1 << 25
    w.i64_const(1i64 << 25);
    w.local_set(R);
    let mut newton_i = 0;
    while newton_i < 5 {
        w.local_get(R);
        w.local_get(N);
        w.local_get(R);
        w.op(0x80); // i64.div_u
        w.op(0x7C);
        w.i64_const(1);
        w.op(0x88);
        w.local_set(R);
        newton_i += 1;
    }
    w.local_get(R);
    w.local_get(R);
    w.op(0x7E);
    w.local_get(N);
    w.op(0x56); // r * r >u n
    w.if_();
    w.local_get(R);
    w.i64_const(1);
    w.op(0x7D);
    w.local_set(R);
    w.end();

    // guard = (r as i32) & 1; inexact = guard | ((n - r*r) != 0)
    w.local_get(R);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x71);
    w.local_tee(GUARD);
    w.local_get(N);
    w.local_get(R);
    w.local_get(R);
    w.op(0x7E);
    w.op(0x52); // n != r*r
    w.op(0x72);
    w.local_set(INX);

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if !((fcsr & 0x80) != 0 && inx != 0)
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(INX);
    w.op(0x71);
    w.op(0x45);
    w.if_();
    // rm -> UP (temp): 0 => guard, 2 => inx, else 0
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(UP);
    w.op(0x45); // rm == 0
    w.if_();
    w.local_get(GUARD);
    w.local_set(UP);
    w.else_();
    w.local_get(INX);
    w.i32_const(0);
    w.local_get(UP);
    w.i32_const(2);
    w.op(0x46);
    w.op(0x1B);
    w.local_set(UP);
    w.end();

    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(INX);
    w.i32_const(0x1004);
    w.op(0x6C);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);

    // bits = (((e >>s 1) + 126) << 23) + ((r as i32) >>u 1) + up
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(E);
    w.i32_const(1);
    w.op(0x75); // i32.shr_s
    w.i32_const(126);
    w.op(0x6A);
    w.i32_const(23);
    w.op(0x74);
    w.local_get(R);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x76);
    w.op(0x6A);
    w.local_get(UP);
    w.op(0x6A);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer double-precision `MUL.D` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::mul_d_fast` + exact-zero fast path).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off) -> i32`.
const fn emit_fn_fpu_mul_d() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 7 i32 (6..=12) + 14 i64 (13..=26)
    const EX: u32 = 6;
    const EY: u32 = 7;
    const TOP106: u32 = 8;
    const BIASED: u32 = 9;
    const FCSR: u32 = 10;
    const INX: u32 = 11;
    const UP: u32 = 12;
    const X: u32 = 13;
    const Y: u32 = 14;
    const A_LO: u32 = 15;
    const B_LO: u32 = 16;
    const P0: u32 = 17;
    const P1: u32 = 18;
    const P2: u32 = 19;
    const MID: u32 = 20;
    const PLO: u32 = 21;
    const PHI: u32 = 22;
    const K: u32 = 23;
    const SIGN: u32 = 24;
    const A_HI: u32 = 25;
    const B_HI: u32 = 26;

    w.uleb(2);
    w.uleb(7);
    w.op(0x7F);
    w.uleb(14);
    w.op(0x7E);

    // x = fpu64[fs_off], y = fpu64[ft_off]
    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(X);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_set(EX);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(Y);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_set(EY);

    // if (ex - 1) <u 2046 && (ey - 1) <u 2046
    w.local_get(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
    w.op(0x71);
    w.if_();

    // Split ma, mb directly into 32-bit low / 21-bit high halves (saves 4 redundant masks/shifts)
    w.local_get(X);
    w.i64_const(0xFFFF_FFFFi64);
    w.op(0x83);
    w.local_set(A_LO);
    w.local_get(X);
    w.i64_const(32);
    w.op(0x88);
    w.i64_const(0xF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 20);
    w.op(0x84);
    w.local_set(A_HI);

    w.local_get(Y);
    w.i64_const(0xFFFF_FFFFi64);
    w.op(0x83);
    w.local_set(B_LO);
    w.local_get(Y);
    w.i64_const(32);
    w.op(0x88);
    w.i64_const(0xF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 20);
    w.op(0x84);
    w.local_set(B_HI);

    // 2x2 partial products -> (PHI, PLO)
    w.local_get(A_LO);
    w.local_get(B_LO);
    w.op(0x7E);
    w.local_set(P0);

    w.local_get(A_LO);
    w.local_get(B_HI);
    w.op(0x7E);
    w.local_set(P1);

    w.local_get(A_HI);
    w.local_get(B_LO);
    w.op(0x7E);
    w.local_set(P2);

    // mid = (p0 >> 32) + (p1 & 0xFFFFFFFF) + (p2 & 0xFFFFFFFF)
    w.local_get(P0);
    w.i64_const(32);
    w.op(0x88);
    w.local_get(P1);
    w.i64_const(0xFFFF_FFFFi64);
    w.op(0x83);
    w.op(0x7C);
    w.local_get(P2);
    w.i64_const(0xFFFF_FFFFi64);
    w.op(0x83);
    w.op(0x7C);
    w.local_set(MID);

    // prod_lo = (p0 & 0xFFFFFFFF) | (mid << 32)
    w.local_get(P0);
    w.i64_const(0xFFFF_FFFFi64);
    w.op(0x83);
    w.local_get(MID);
    w.i64_const(32);
    w.op(0x86);
    w.op(0x84);
    w.local_set(PLO);

    // prod_hi = (a_hi * b_hi) + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
    w.local_get(A_HI);
    w.local_get(B_HI);
    w.op(0x7E);
    w.local_get(P1);
    w.i64_const(32);
    w.op(0x88);
    w.op(0x7C);
    w.local_get(P2);
    w.i64_const(32);
    w.op(0x88);
    w.op(0x7C);
    w.local_get(MID);
    w.i64_const(32);
    w.op(0x88);
    w.op(0x7C);
    w.local_tee(PHI);
    w.i64_const(41);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(TOP106);

    // biased = ex + ey - 1023 + top106
    w.local_get(EX);
    w.local_get(EY);
    w.op(0x6A);
    w.i32_const(1023);
    w.op(0x6B);
    w.local_get(TOP106);
    w.op(0x6A);
    w.local_tee(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2044);
    w.op(0x4D); // (biased - 1) <=u 2044
    w.if_();

    // rsh = 12 - top106 -> reuse P0 as i64(rsh), P1 as rem_s
    w.i32_const(12);
    w.local_get(TOP106);
    w.op(0x6B);
    w.op(0xAD);
    w.local_set(P0); // rsh

    // k = (phi << rsh) | (plo >> (52 + top106))
    w.local_get(PHI);
    w.local_get(P0);
    w.op(0x86);
    w.local_get(PLO);
    w.i32_const(52);
    w.local_get(TOP106);
    w.op(0x6A);
    w.op(0xAD);
    w.op(0x88);
    w.op(0x84);
    w.local_set(K);

    // rem_s = plo << rsh -> P1; inexact = (rem_s != 0) -> INX
    w.local_get(PLO);
    w.local_get(P0);
    w.op(0x86);
    w.local_tee(P1);
    w.i64_const(0);
    w.op(0x52);
    w.local_set(INX);

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if !((fcsr & 0x80) != 0 && inexact != 0)
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(INX);
    w.op(0x71);
    w.op(0x45);
    w.if_();

    w.local_get(X);
    w.local_get(Y);
    w.op(0x85);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.local_set(SIGN);

    // rm -> TOP106
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(TOP106);
    w.op(0x45); // rm == 0
    w.if_();
    // (rem_s >u 0x8000..0) | ((rem_s == 0x8000..0) & (k & 1))
    w.local_get(P1);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x56); // i64.gt_u
    w.local_get(P1);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x51); // i64.eq
    w.local_get(K);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x71);
    w.op(0x72);
    w.local_set(UP);
    w.else_();
    // inx & (((rm == 2) & (sign == 0)) | ((rm == 3) & (sign != 0)))
    w.local_get(INX);
    w.local_get(TOP106);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x50); // eqz
    w.op(0x71);
    w.local_get(TOP106);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i64_const(0);
    w.op(0x52); // ne
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(UP);
    w.end();

    // fpu.fcsr = (fcsr & !0x3F000) | (inx * 0x1004)
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(INX);
    w.i32_const(0x1004);
    w.op(0x6C);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);

    // fpu64[fd_off] = sign | ((((biased - 1) as u64) << 52) + k + up)
    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.local_get(SIGN);
    w.local_get(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.op(0xAD);
    w.i64_const(52);
    w.op(0x86);
    w.local_get(K);
    w.op(0x7C);
    w.local_get(UP);
    w.op(0xAD);
    w.op(0x7C);
    w.op(0x84);
    w.i64_store(3, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.else_();
    // Exact zero fast path: ex != 0x7FF && ey != 0x7FF && (ex != 0 || xz) && (ey != 0 || yz)
    w.local_get(EX);
    w.i32_const(0x7FF);
    w.op(0x47);
    w.local_get(EY);
    w.i32_const(0x7FF);
    w.op(0x47);
    w.op(0x71);
    w.if_();
    w.local_get(EX);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(X);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50);
    w.op(0x72);
    w.local_get(EY);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(Y);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50);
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
    w.op(0x85);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer double-precision `ADD.D` / `SUB.D` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::add_d_fast` + exact-zero fast path).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off, 6: is_sub) -> i32`.
const fn emit_fn_fpu_add_d() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 8 i32 (7..=14) + 8 i64 (15..=22)
    const EX: u32 = 7;
    const EY: u32 = 8;
    const D: u32 = 9;
    const BIASED: u32 = 10;
    const REM: u32 = 11;
    const FCSR: u32 = 12;
    const TMP32: u32 = 13;
    const TMP32B: u32 = 14;
    const X: u32 = 15;
    const Y: u32 = 16;
    const MA: u32 = 17;
    const MB: u32 = 18;
    const SIGN: u32 = 19;
    const NORM: u32 = 20;
    const K: u32 = 21;
    const TMP64: u32 = 22;

    w.uleb(2);
    w.uleb(8);
    w.op(0x7F);
    w.uleb(8);
    w.op(0x7E);

    // x = fpu64[fs_off], y = fpu64[ft_off] ^ (u64(is_sub) << 63)
    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(X);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_set(EX);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_get(6);
    w.op(0xAD);
    w.i64_const(63);
    w.op(0x86);
    w.op(0x85);
    w.local_tee(Y);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_set(EY);

    // if (ex - 1) <u 2046 && (ey - 1) <u 2046
    w.local_get(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
    w.op(0x71);
    w.if_();

    w.block(); // $slow_fallback
    // if ex <u ey: swap(x, y); swap(ex, ey);
    w.local_get(EX);
    w.local_get(EY);
    w.op(0x49);
    w.if_();
    w.local_get(X);
    w.local_set(TMP64);
    w.local_get(Y);
    w.local_set(X);
    w.local_get(TMP64);
    w.local_set(Y);
    w.local_get(EX);
    w.local_set(TMP32);
    w.local_get(EY);
    w.local_set(EX);
    w.local_get(TMP32);
    w.local_set(EY);
    w.end();

    w.local_get(EX);
    w.local_get(EY);
    w.op(0x6B);
    w.local_set(D);

    // ma = ((x & 0xF_FFFF_FFFF_FFFF) | (1 << 52)) << 6
    w.local_get(X);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 52);
    w.op(0x84);
    w.i64_const(6);
    w.op(0x86);
    w.local_set(MA);

    w.local_get(Y);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 52);
    w.op(0x84);
    w.i64_const(6);
    w.op(0x86);
    w.local_set(MB);

    // align mb -> MB
    w.local_get(D);
    w.if_();
    w.local_get(D);
    w.i32_const(59);
    w.op(0x49);
    w.if_();
    w.local_get(MB);
    w.local_get(D);
    w.op(0xAD);
    w.op(0x88); // mb >> d
    w.local_get(MB);
    w.i32_const(64);
    w.local_get(D);
    w.op(0x6B);
    w.op(0xAD);
    w.op(0x86); // mb << (64 - d)
    w.i64_const(0);
    w.op(0x52); // != 0 (i32)
    w.op(0xAD); // i64
    w.op(0x84); // or
    w.local_set(MB);
    w.else_();
    w.i64_const(1);
    w.local_set(MB);
    w.end();
    w.end();

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if ((x ^ y) >=s 0) (same sign)
    w.local_get(X);
    w.local_get(Y);
    w.op(0x85);
    w.i64_const(0);
    w.op(0x59); // i64.ge_s
    w.if_();
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x7C);
    w.local_tee(TMP64); // sum
    w.i64_const(59);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(D); // carry (0 or 1)
    w.local_get(EX);
    w.local_get(D);
    w.op(0x6A);
    w.local_tee(BIASED);
    w.i32_const(2045);
    w.op(0x4A); // >s 2045
    w.if_();
    w.br(2); // break $slow_fallback
    w.end();
    // norm = (sum >> carry) | (sum & carry)
    w.local_get(TMP64);
    w.local_get(D);
    w.op(0xAD);
    w.op(0x88);
    w.local_get(TMP64);
    w.local_get(D);
    w.op(0xAD);
    w.op(0x83);
    w.op(0x84);
    w.local_set(NORM);
    w.local_get(X);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.local_set(SIGN);
    w.else_();
    // opposite sign
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x51); // eq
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
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.i64_const(0);
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.i32_const(3);
    w.op(0x46);
    w.op(0x1B);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(MA);
    w.local_get(MB);
    w.op(0x56); // i64.gt_u
    w.if_();
    w.local_get(X);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.local_set(SIGN);
    w.local_get(MA);
    w.local_get(MB);
    w.op(0x7D);
    w.local_set(TMP64);
    w.else_();
    w.local_get(Y);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.local_set(SIGN);
    w.local_get(MB);
    w.local_get(MA);
    w.op(0x7D);
    w.local_set(TMP64);
    w.end();

    // lz = i64.clz(diff) - 5
    w.local_get(TMP64);
    w.op(0x79); // i64.clz
    w.op(0xA7);
    w.i32_const(5);
    w.op(0x6B);
    w.local_set(D); // lz
    w.local_get(EX);
    w.local_get(D);
    w.op(0x6B);
    w.local_tee(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2044);
    w.op(0x4B); // (biased - 1) >u 2044
    w.if_();
    w.br(2); // break $slow_fallback
    w.end();
    w.local_get(TMP64);
    w.local_get(D);
    w.op(0xAD);
    w.op(0x86);
    w.local_set(NORM);
    w.end();

    // k = norm >> 6, rem = (norm as u32) & 0x3F
    w.local_get(NORM);
    w.i64_const(6);
    w.op(0x88);
    w.local_set(K);
    w.local_get(NORM);
    w.op(0xA7);
    w.i32_const(0x3F);
    w.op(0x71);
    w.local_set(REM);

    // inexact trap check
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

    // up -> TMP32
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(TMP32);
    w.op(0x45);
    w.if_();
    w.local_get(REM);
    w.local_get(K);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.i32_const(0x20);
    w.op(0x4B);
    w.local_set(TMP32);
    w.else_();
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(TMP32);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x50);
    w.op(0x71);
    w.local_get(TMP32);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i64_const(0);
    w.op(0x52);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(TMP32);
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
    w.op(0xAD);
    w.i64_const(52);
    w.op(0x86);
    w.local_get(K);
    w.op(0x7C);
    w.local_get(TMP32);
    w.op(0xAD);
    w.op(0x7C);
    w.op(0x84);
    w.i64_store(3, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end(); // end $slow_fallback

    w.else_();
    // Exact zero fast path
    w.local_get(EX);
    w.i32_const(0x7FF);
    w.op(0x47);
    w.local_get(EY);
    w.i32_const(0x7FF);
    w.op(0x47);
    w.op(0x71);
    w.if_();
    w.local_get(X);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50);
    w.local_set(TMP32); // xz
    w.local_get(Y);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50);
    w.local_set(TMP32B); // yz
    w.local_get(EX);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(TMP32);
    w.op(0x72);
    w.local_get(EY);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(TMP32B);
    w.op(0x72);
    w.op(0x71);
    w.if_();
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);
    w.local_get(TMP32);
    w.local_get(TMP32B);
    w.op(0x71);
    w.if_();
    // both zero
    w.local_get(X);
    w.local_get(Y);
    w.op(0x85);
    w.i64_const(0);
    w.op(0x59);
    w.if_();
    w.local_get(X);
    w.local_set(TMP64);
    w.else_();
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.i64_const(0);
    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.i32_const(3);
    w.op(0x46);
    w.op(0x1B);
    w.local_set(TMP64);
    w.end();
    w.else_();
    w.local_get(Y);
    w.local_get(X);
    w.local_get(TMP32);
    w.op(0x1B);
    w.local_set(TMP64);
    w.end();

    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(5);
    w.op(0x6A);
    w.local_get(TMP64);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer double-precision `C.cond.D` fast path (ZERO host FP per `LLP 0001#d1`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: cond) -> i32`.
const fn emit_fn_fpu_cmp_d() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    const X: u32 = 6;
    const Y: u32 = 7;
    const OX: u32 = 8;
    const OY: u32 = 9;
    w.uleb(1);
    w.uleb(4);
    w.op(0x7E);

    // Reuse `ax = x & 0x7FFF_FFFF_FFFF_FFFF` for both finite check (`<u 0x7FF0..0`) and `ox`.
    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(X);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.local_tee(OX);
    w.i64_const(0x7FF0_0000_0000_0000i64);
    w.op(0x54); // lt_u (exp != 0x7FF)

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(Y);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.local_tee(OY);
    w.i64_const(0x7FF0_0000_0000_0000i64);
    w.op(0x54); // lt_u
    w.op(0x71);
    w.if_();

    // ox = if x <s 0 { -ox } else { ox }
    w.i64_const(0);
    w.local_get(OX);
    w.op(0x7D);
    w.local_get(OX);
    w.local_get(X);
    w.i64_const(0);
    w.op(0x53); // lt_s
    w.op(0x1B);
    w.local_set(OX);

    w.i64_const(0);
    w.local_get(OY);
    w.op(0x7D);
    w.local_get(OY);
    w.local_get(Y);
    w.i64_const(0);
    w.op(0x53);
    w.op(0x1B);
    w.local_set(OY);

    // fpu.fcsr = (fpu.fcsr & !0x0083_F000) | (res << 23)
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x0083_F000u32 as i32));
    w.op(0x71);

    w.local_get(5);
    w.i32_const(2);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(OX);
    w.local_get(OY);
    w.op(0x51); // i64.eq
    w.op(0x71);
    w.local_get(5);
    w.i32_const(4);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(OX);
    w.local_get(OY);
    w.op(0x53); // i64.lt_s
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
    w
}

/// Pure-integer double-precision `DIV.D` fast path (ZERO host FP per `LLP 0001#d1`,
/// 100% bit-exact with `fpu.rs::div_d_fast` — two 64-bit divisions, zero u128 libcalls).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: ft_off, 5: fd_off) -> i32`.
const fn emit_fn_fpu_div_d() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 8 i32 (6..=13) + 9 i64 (14..=22)
    const EX: u32 = 6;
    const EY: u32 = 7;
    const LT: u32 = 8;
    const BIASED: u32 = 9;
    const HALF: u32 = 10;
    const STICKY: u32 = 11;
    const FCSR: u32 = 12;
    const UP: u32 = 13;
    const X: u32 = 14;
    const Y: u32 = 15;
    const MA: u32 = 16;
    const MB: u32 = 17;
    const REM: u32 = 18;
    const MB_HI: u32 = 19;
    const QHI: u32 = 20;
    const QLO: u32 = 21;
    const SIGN: u32 = 22;

    w.uleb(2);
    w.uleb(8);
    w.op(0x7F);
    w.uleb(9);
    w.op(0x7E);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(X);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_set(EX);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(Y);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_set(EY);

    // if (ex - 1) <u 2046 && (ey - 1) <u 2046
    w.local_get(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
    w.op(0x71);
    w.if_();

    w.local_get(X);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 52);
    w.op(0x84);
    w.local_tee(MA);
    w.local_get(Y);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 52);
    w.op(0x84);
    w.local_tee(MB);
    w.op(0x54); // i64.lt_u
    w.local_set(LT);

    w.local_get(EX);
    w.local_get(EY);
    w.op(0x6B);
    w.i32_const(1023);
    w.op(0x6A);
    w.local_get(LT);
    w.op(0x6B);
    w.local_tee(BIASED);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2044);
    w.op(0x4D);
    w.if_();

    // rem = (ma << lt) - mb
    w.local_get(MA);
    w.local_get(LT);
    w.op(0xAD);
    w.op(0x86);
    w.local_get(MB);
    w.op(0x7D);
    w.local_set(REM);

    // mb_hi = (mb >> 21) + 1
    w.local_get(MB);
    w.i64_const(21);
    w.op(0x88);
    w.i64_const(1);
    w.op(0x7C);
    w.local_set(MB_HI);

    // Step 1 (27 bits): q_hi = (rem << 6) / mb_hi; rem = (rem << 27) - q_hi * mb; if rem >= mb { rem -= mb; q_hi += 1 }
    w.local_get(REM);
    w.i64_const(6);
    w.op(0x86);
    w.local_get(MB_HI);
    w.op(0x80); // i64.div_u
    w.local_set(QHI);

    w.local_get(REM);
    w.i64_const(27);
    w.op(0x86);
    w.local_get(QHI);
    w.local_get(MB);
    w.op(0x7E);
    w.op(0x7D);
    w.local_tee(REM);
    w.local_get(MB);
    w.op(0x5A); // i64.ge_u
    w.if_();
    w.local_get(REM);
    w.local_get(MB);
    w.op(0x7D);
    w.local_set(REM);
    w.local_get(QHI);
    w.i64_const(1);
    w.op(0x7C);
    w.local_set(QHI);
    w.end();

    // Step 2 (26 bits): q_lo = (rem << 5) / mb_hi; rem = (rem << 26) - q_lo * mb; if rem >= mb { rem -= mb; q_lo += 1 }
    w.local_get(REM);
    w.i64_const(5);
    w.op(0x86);
    w.local_get(MB_HI);
    w.op(0x80);
    w.local_set(QLO);

    w.local_get(REM);
    w.i64_const(26);
    w.op(0x86);
    w.local_get(QLO);
    w.local_get(MB);
    w.op(0x7E);
    w.op(0x7D);
    w.local_tee(REM);
    w.local_get(MB);
    w.op(0x5A);
    w.if_();
    w.local_get(REM);
    w.local_get(MB);
    w.op(0x7D);
    w.local_set(REM);
    w.local_get(QLO);
    w.i64_const(1);
    w.op(0x7C);
    w.local_set(QLO);
    w.end();

    // q = (1 << 53) | (q_hi << 26) | q_lo -> store k = q >> 1 into MA
    w.i64_const(1i64 << 53);
    w.local_get(QHI);
    w.i64_const(26);
    w.op(0x86);
    w.op(0x84);
    w.local_get(QLO);
    w.op(0x84);
    w.local_tee(QHI); // q
    w.i64_const(1);
    w.op(0x88);
    w.local_set(MA); // k

    w.local_get(QHI);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x71);
    w.local_set(HALF);

    w.local_get(REM);
    w.i64_const(0);
    w.op(0x52);
    w.local_set(STICKY);

    // inexact -> LT
    w.local_get(HALF);
    w.local_get(STICKY);
    w.op(0x72);
    w.local_set(LT);

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    // if !((fcsr & 0x80) != 0 && inexact != 0)
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(LT);
    w.op(0x71);
    w.op(0x45);
    w.if_();

    w.local_get(X);
    w.local_get(Y);
    w.op(0x85);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.local_set(SIGN);

    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(EX); // rm
    w.op(0x45);
    w.if_();
    w.local_get(HALF);
    w.local_get(STICKY);
    w.local_get(MA);
    w.op(0xA7);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(UP);
    w.else_();
    w.local_get(LT);
    w.local_get(EX);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x50);
    w.op(0x71);
    w.local_get(EX);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i64_const(0);
    w.op(0x52);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(UP);
    w.end();

    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(LT);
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
    w.op(0xAD);
    w.i64_const(52);
    w.op(0x86);
    w.local_get(MA);
    w.op(0x7C);
    w.local_get(UP);
    w.op(0xAD);
    w.op(0x7C);
    w.op(0x84);
    w.i64_store(3, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();
    w.else_();
    // 0 / normal exact zero fast path
    w.local_get(X);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50);
    w.local_get(EY);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(2046);
    w.op(0x49);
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
    w.op(0x85);
    w.i64_const(0x8000_0000_0000_0000u64 as i64);
    w.op(0x83);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer `CVT.S.D` fast path (ZERO host FP per `LLP 0001#d1`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off) -> i32`.
const fn emit_fn_fpu_cvt_s_d() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 7 i32 (5..=11) + 2 i64 (12..=13)
    const EX: u32 = 5;
    const K: u32 = 6;
    const REM: u32 = 7;
    const FCSR: u32 = 8;
    const SIGN: u32 = 9;
    const RM: u32 = 10;
    const UP: u32 = 11;
    const X: u32 = 12;
    const M: u32 = 13;

    w.uleb(2);
    w.uleb(7);
    w.op(0x7F);
    w.uleb(2);
    w.op(0x7E);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(X);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50); // ±0
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(X);
    w.i64_const(32);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(X);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_tee(EX);
    w.i32_const(897);
    w.op(0x6B);
    w.i32_const(252);
    w.op(0x4D); // (ex - 897) <=u 252 (ex in 897..=1149)
    w.if_();

    w.local_get(X);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 52);
    w.op(0x84);
    w.local_tee(M);
    w.i64_const(29);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(K);

    w.local_get(M);
    w.op(0xA7);
    w.i32_const(0x1FFF_FFFF);
    w.op(0x71);
    w.local_set(REM);

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);

    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.op(0x45);
    w.if_();

    w.local_get(X);
    w.i64_const(32);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x71);
    w.local_set(SIGN);

    w.local_get(FCSR);
    w.i32_const(3);
    w.op(0x71);
    w.local_tee(RM);
    w.op(0x45);
    w.if_();
    w.local_get(REM);
    w.local_get(K);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x6A);
    w.i32_const(0x1000_0000);
    w.op(0x4B); // gt_u
    w.local_set(UP);
    w.else_();
    w.local_get(REM);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(RM);
    w.i32_const(2);
    w.op(0x46);
    w.local_get(SIGN);
    w.op(0x45);
    w.op(0x71);
    w.local_get(RM);
    w.i32_const(3);
    w.op(0x46);
    w.local_get(SIGN);
    w.i32_const(0);
    w.op(0x47);
    w.op(0x71);
    w.op(0x72);
    w.op(0x71);
    w.local_set(UP);
    w.end();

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

    // bits = sign | (((ex - 897) << 23) + k + up)
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(SIGN);
    w.local_get(EX);
    w.i32_const(897);
    w.op(0x6B);
    w.i32_const(23);
    w.op(0x74);
    w.local_get(K);
    w.op(0x6A);
    w.local_get(UP);
    w.op(0x6A);
    w.op(0x72);
    w.i32_store(2, 0);

    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer `CVT.D.S` fast path (ZERO host FP per `LLP 0001#d1`, always exact for normal/±0).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off) -> i32`.
const fn emit_fn_fpu_cvt_d_s() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    const X: u32 = 5;
    const EX: u32 = 6;
    w.uleb(1);
    w.uleb(2);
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
    w.local_tee(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(254);
    w.op(0x49); // normal
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(X);
    w.i32_const(31);
    w.op(0x76);
    w.op(0xAD);
    w.i64_const(63);
    w.op(0x86);
    w.local_get(EX);
    w.i32_const(896);
    w.op(0x6A);
    w.op(0xAD);
    w.i64_const(52);
    w.op(0x86);
    w.op(0x84);
    w.local_get(X);
    w.i32_const(0x7F_FFFF);
    w.op(0x71);
    w.op(0xAD);
    w.i64_const(29);
    w.op(0x86);
    w.op(0x84);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(X);
    w.i32_const(0x7FFF_FFFF);
    w.op(0x71);
    w.op(0x45); // ±0
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(X);
    w.i32_const(31);
    w.op(0x76);
    w.op(0xAD);
    w.i64_const(63);
    w.op(0x86);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// Pure-integer `CVT.D.W` (ZERO host FP per `LLP 0001#d1`, always exact for all `i32`, never traps).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off) -> i32`.
const fn emit_fn_fpu_cvt_d_w() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    const V: u32 = 5;
    const WIDTH: u32 = 6;
    const MAG: u32 = 7;
    w.uleb(2);
    w.uleb(2);
    w.op(0x7F);
    w.uleb(1);
    w.op(0x7E);

    // Always clears Cause
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i32_load(2, 0);
    w.local_tee(V);
    w.op(0x45); // v == 0
    w.if_();
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i64_const(0);
    w.i64_store(3, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    // mag = zext64(if v <s 0 { 0 - v } else { v }) (handles i32::MIN = 0x8000_0000 cleanly!)
    w.i32_const(0);
    w.local_get(V);
    w.op(0x6B);
    w.local_get(V);
    w.local_get(V);
    w.i32_const(0);
    w.op(0x48);
    w.op(0x1B);
    w.op(0xAD);
    w.local_tee(MAG);
    w.op(0x79); // i64.clz
    w.op(0xA7);
    w.local_set(WIDTH); // clz
    w.i32_const(64);
    w.local_get(WIDTH);
    w.op(0x6B);
    w.local_set(WIDTH); // width = 64 - clz

    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    // sign = (u64(v >>u 31) << 63)
    w.local_get(V);
    w.i32_const(31);
    w.op(0x76);
    w.op(0xAD);
    w.i64_const(63);
    w.op(0x86);
    // exp = u64(1022 + width) << 52
    w.i32_const(1022);
    w.local_get(WIDTH);
    w.op(0x6A);
    w.op(0xAD);
    w.i64_const(52);
    w.op(0x86);
    w.op(0x84);
    // frac = (mag << (53 - width)) & 0xF_FFFF_FFFF_FFFF
    w.local_get(MAG);
    w.i32_const(53);
    w.local_get(WIDTH);
    w.op(0x6B);
    w.op(0xAD);
    w.op(0x86);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x84);
    w.i64_store(3, 0);

    w.i32_const(0);
    w.op(0x0B);
    w
}

/// Pure-integer `TRUNC.W.D` fast path (ZERO host FP per `LLP 0001#d1`).
/// Params: `(0: ctx, 1: fpu, 2: word, 3: fs_off, 4: fd_off) -> i32`.
const fn emit_fn_fpu_trunc_w_d() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    const EX: u32 = 5;
    const VAL: u32 = 6;
    const INEXACT: u32 = 7;
    const SH: u32 = 8;
    const FCSR: u32 = 9;
    const X: u32 = 10;
    const M: u32 = 11;

    w.uleb(2);
    w.uleb(5);
    w.op(0x7F);
    w.uleb(2);
    w.op(0x7E);

    w.local_get(1);
    w.local_get(3);
    w.op(0x6A);
    w.i64_load(3, 0);
    w.local_tee(X);
    w.i64_const(0x7FFF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.op(0x50); // ±0
    w.if_();
    w.local_get(1);
    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.i32_const(0);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();

    w.local_get(X);
    w.i64_const(52);
    w.op(0x88);
    w.op(0xA7);
    w.i32_const(0x7FF);
    w.op(0x71);
    w.local_tee(EX);
    w.i32_const(1);
    w.op(0x6B);
    w.i32_const(1053);
    w.op(0x49); // 1 <= ex <= 1053 (|x| < 2^31)
    w.if_();

    w.local_get(EX);
    w.i32_const(1023);
    w.op(0x49);
    w.if_();
    w.i32_const(0);
    w.local_set(VAL);
    w.i32_const(1);
    w.local_set(INEXACT);
    w.else_();
    w.local_get(X);
    w.i64_const(0xF_FFFF_FFFF_FFFFi64);
    w.op(0x83);
    w.i64_const(1i64 << 52);
    w.op(0x84);
    w.local_set(M);
    // sh = 1075 - ex (22..=52)
    w.i32_const(1075);
    w.local_get(EX);
    w.op(0x6B);
    w.local_set(SH);
    w.local_get(M);
    w.local_get(SH);
    w.op(0xAD);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(VAL);
    w.local_get(M);
    w.i32_const(64);
    w.local_get(SH);
    w.op(0x6B);
    w.op(0xAD);
    w.op(0x86);
    w.i64_const(0);
    w.op(0x52);
    w.local_set(INEXACT);
    // if x <s 0: val = 0 - val
    w.i32_const(0);
    w.local_get(VAL);
    w.op(0x6B);
    w.local_get(VAL);
    w.local_get(X);
    w.i64_const(0);
    w.op(0x53);
    w.op(0x1B);
    w.local_set(VAL);
    w.end();

    w.local_get(1);
    w.i32_load(2, Fpu::OFF_FCSR);
    w.local_set(FCSR);
    w.local_get(FCSR);
    w.i32_const(0x80);
    w.op(0x71);
    w.i32_const(0);
    w.op(0x47);
    w.local_get(INEXACT);
    w.op(0x71);
    w.op(0x45);
    w.if_();
    w.local_get(1);
    w.local_get(FCSR);
    w.i32_const(!(0x3F << 12));
    w.op(0x71);
    w.local_get(INEXACT);
    w.i32_const(0x1004);
    w.op(0x6C);
    w.op(0x72);
    w.i32_store(2, Fpu::OFF_FCSR);
    w.local_get(1);
    w.local_get(4);
    w.op(0x6A);
    w.local_get(VAL);
    w.i32_store(2, 0);
    w.i32_const(0);
    w.op(0x0F);
    w.end();
    w.end();

    w.local_get(0);
    w.local_get(2);
    w.call(FN_IMP_FPU);
    w.op(0x0B);
    w
}

/// In-module KUSEG/KSSEG/KSEG3 data-TLB translator (L1 512-slot 4 KiB direct-mapped cache +
/// L2 compact active-ASID canonical TLB table scan in `JitLutBlock`).
/// Returns physical RDRAM offset (`>= 0`) or `-1` on miss/invalid/modified/OOB/unaligned.
/// Params: `(0: lut_ptr, 1: va64, 2: align_mask, 3: is_write) -> i32`.
/// Tiny loop-free L1 data-TLB probe (`FN_TLB_RESOLVE`) designed for V8 TurboFan inlining:
/// constant-folds `align_mask` and `is_write` at every KUSEG load/store site and delegates
/// only L1 misses to the cold L2 walker (`FN_TLB_SLOW`).
/// Params: `(0: lut, 1: va64, 2: align_mask, 3: is_write) -> i32` (phys or -1).
const fn emit_fn_tlb_resolve() -> ConstWasmBuf<768> {
    let mut w = ConstWasmBuf::new();
    // Extra locals: 4 i32 (4..=7) + 1 i64 (8)
    const VA32: u32 = 4;
    const VPN: u32 = 5;
    const SLOT_ADDR: u32 = 6;
    const HI: u32 = 7;
    const ENTRY: u32 = 8;

    w.uleb(2);
    w.uleb(4);
    w.op(0x7F);
    w.uleb(1);
    w.op(0x7E);

    // 1. Canonical 32-bit and alignment check (KSEG0/KSEG1 VPNs are never cached in L1,
    //    so defer the KSEG0/KSEG1 range check to `FN_TLB_SLOW`).
    w.local_get(1);
    w.op(0xA7);
    w.local_tee(VA32);
    w.op(0xAC);
    w.local_get(1);
    w.op(0x52); // sext32(va32) != va64
    w.local_get(VA32);
    w.local_get(2);
    w.op(0x71); // va32 & align_mask
    w.op(0x72);
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    // 2. L1 512-slot direct-mapped 4 KiB cache probe with fused byte-offset hash:
    //    (((va32 >> 9) ^ (va32 >> 18)) & (DATA_TLB_CACHE_MASK << 3))
    w.local_get(VA32);
    w.i32_const(12);
    w.op(0x76);
    w.local_set(VPN);

    w.local_get(VA32);
    w.i32_const(9);
    w.op(0x76);
    w.local_get(VA32);
    w.i32_const(18);
    w.op(0x76);
    w.op(0x73);
    w.i32_const((DATA_TLB_CACHE_MASK << 3) as i32);
    w.op(0x71);
    w.local_get(0);
    w.op(0x6A);
    w.local_tee(SLOT_ADDR);
    w.i64_load(3, JitLutBlock::OFF_DTLB_CACHE);
    w.local_tee(ENTRY);
    w.op(0xA7);
    w.local_get(VPN);
    w.op(0x46); // tag == vpn (L1 hit!)
    w.if_();
    w.local_get(ENTRY);
    w.i64_const(32);
    w.op(0x88);
    w.op(0xA7);
    w.local_set(HI);
    // if is_write >u (hi & 1) -> Modified (-1)
    w.local_get(3);
    w.local_get(HI);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x4B); // gt_u
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();
    w.local_get(HI);
    w.i32_const(!0xFFF);
    w.op(0x71);
    w.local_get(VA32);
    w.i32_const(0xFFF);
    w.op(0x71);
    w.op(0x72);
    w.op(0x0F);
    w.end();

    // 3. L1 miss -> cold L2 walker
    w.local_get(0);
    w.local_get(VA32);
    w.local_get(VPN);
    w.local_get(SLOT_ADDR);
    w.local_get(3);
    w.call(FN_TLB_SLOW);
    w.op(0x0B);
    w
}

const_wasm_fn!(WASM_FN_BSWAP32, emit_fn_bswap32());
const_wasm_fn!(WASM_FN_FPU_MUL_S, emit_fn_fpu_mul_s());
const_wasm_fn!(WASM_FN_FPU_ADD_S, emit_fn_fpu_add_s());
const_wasm_fn!(WASM_FN_FPU_CMP_S, emit_fn_fpu_cmp_s());
const_wasm_fn!(WASM_FN_FPU_DIV_S, emit_fn_fpu_div_s());
const_wasm_fn!(WASM_FN_FPU_CVT_S_W, emit_fn_fpu_cvt_s_w());
const_wasm_fn!(WASM_FN_FPU_TO_W_S, emit_fn_fpu_to_w_s());
const_wasm_fn!(WASM_FN_FPU_SQRT_S, emit_fn_fpu_sqrt_s());
const_wasm_fn!(WASM_FN_FPU_MUL_D, emit_fn_fpu_mul_d());
const_wasm_fn!(WASM_FN_FPU_ADD_D, emit_fn_fpu_add_d());
const_wasm_fn!(WASM_FN_FPU_CMP_D, emit_fn_fpu_cmp_d());
const_wasm_fn!(WASM_FN_FPU_DIV_D, emit_fn_fpu_div_d());
const_wasm_fn!(WASM_FN_FPU_CVT_S_D, emit_fn_fpu_cvt_s_d());
const_wasm_fn!(WASM_FN_FPU_CVT_D_S, emit_fn_fpu_cvt_d_s());
const_wasm_fn!(WASM_FN_FPU_CVT_D_W, emit_fn_fpu_cvt_d_w());
const_wasm_fn!(WASM_FN_FPU_TRUNC_W_D, emit_fn_fpu_trunc_w_d());
const_wasm_fn!(WASM_FN_TLB_RESOLVE, emit_fn_tlb_resolve());

/// Cold L2 data-TLB active-ASID entry walker + L1 cache fill (`FN_TLB_SLOW`).
/// Params: `(0: lut, 1: va32, 2: vpn, 3: slot_addr, 4: is_write) -> i32` (phys or -1).
fn emit_fn_tlb_slow(oob_mask32: u32) -> Vec<u8> {
    let mut w = WasmBuf::new_helper(256);
    // Extra locals: 6 i32 (5..=10)
    const CNT: u32 = 5;
    const HI: u32 = 6;
    const PTR: u32 = 7;
    const END_PTR: u32 = 8;
    const OFF_MASK: u32 = 9;
    const LO: u32 = 10;

    w.uleb(1);
    w.uleb(6);
    w.op(0x7F);

    // Reject KSEG0/KSEG1 on L1 miss (OOB KSEG0/KSEG1 MMIO must not consult TLB)
    w.local_get(1);
    w.i32_const(0x8000_0000u32 as i32);
    w.op(0x6B);
    w.i32_const(0x4000_0000);
    w.op(0x49); // (va32 - 0x8000_0000) <u 0x4000_0000
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    // Quick exit if no valid TLB entries exist
    w.local_get(0);
    w.i32_load(2, JitLutBlock::OFF_DTLB_COUNT);
    w.local_tee(CNT);
    w.op(0x45);
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    w.local_get(0);
    w.i32_const(JitLutBlock::OFF_DTLB_ENTRIES as i32);
    w.op(0x6A);
    w.local_tee(PTR);
    w.local_get(CNT);
    w.i32_const(JitLutBlock::ENTRY_STRIDE as i32);
    w.op(0x6C);
    w.op(0x6A);
    w.local_set(END_PTR);

    w.loop_();
    w.local_get(PTR);
    w.local_get(END_PTR);
    w.op(0x4F); // ptr >=u end_ptr
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    // (va32 & cmp_mask) == cmp_key
    w.local_get(1);
    w.local_get(PTR);
    w.i32_load(2, 0);
    w.op(0x71);
    w.local_get(PTR);
    w.i32_load(2, 4);
    w.op(0x46);
    w.if_();
    w.local_get(PTR);
    w.i32_load(2, 8);
    w.local_set(OFF_MASK);
    // lo = (va32 & (off_mask + 1)) != 0 ? lo1 : lo0
    w.local_get(PTR);
    w.i32_load(2, 16);
    w.local_get(PTR);
    w.i32_load(2, 12);
    w.local_get(1);
    w.local_get(OFF_MASK);
    w.i32_const(1);
    w.op(0x6A);
    w.op(0x71);
    w.op(0x1B); // select(lo1, lo0, odd)
    w.local_tee(LO);
    w.i32_const(2);
    w.op(0x71); // invalid (V == 0)?
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    // phys = (lo & !0xFFF) | (va32 & off_mask) -> store in HI
    w.local_get(LO);
    w.i32_const(!0xFFF);
    w.op(0x71);
    w.local_get(1);
    w.local_get(OFF_MASK);
    w.op(0x71);
    w.op(0x72);
    w.local_tee(HI);
    w.i32_const(oob_mask32 as i32);
    w.op(0x71);
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    // Fill L1 slot: low 32 = vpn, high 32 = (phys & !0xFFF) | (lo & 1)
    w.local_get(3);
    w.local_get(2);
    w.op(0xAD);
    w.local_get(HI);
    w.i32_const(!0xFFF);
    w.op(0x71);
    w.local_get(LO);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x72);
    w.op(0xAD);
    w.i64_const(32);
    w.op(0x86);
    w.op(0x84);
    w.i64_store(3, JitLutBlock::OFF_DTLB_CACHE);

    // Check dirty on write: if is_write >u (lo & 1) -> -1
    w.local_get(4);
    w.local_get(LO);
    w.i32_const(1);
    w.op(0x71);
    w.op(0x4B);
    w.if_();
    w.i32_const(-1);
    w.op(0x0F);
    w.end();

    w.local_get(HI);
    w.op(0x0F);
    w.end();

    w.local_get(PTR);
    w.i32_const(JitLutBlock::ENTRY_STRIDE as i32);
    w.op(0x6A);
    w.local_set(PTR);
    w.br(0);
    w.end();

    w.i32_const(-1);
    w.op(0x0B);
    w.b
}

#[cold]
fn emit_run_trampoline(num_chunks: usize) -> Vec<u8> {
    debug_assert!(num_chunks > 1);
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
    vpc_to_target: &[(u64, u32)],
    plan: &PendingPlan,
    has_tiny_back: bool,
    multi_chunk: bool,
) -> Vec<u8> {
    let n = blocks.len();
    let pin = analyze_pinned_gprs(blocks);
    let any_kuseg_page = pages.iter().any(|p| p.is_kuseg);
    let mut w = WasmBuf::new(
        n * 110 + 384,
        plan.fpu_fr,
        plan.has_rdp_guard,
        plan.has_tlb,
        any_kuseg_page,
        plan.oob_mask,
        pin,
        chunk_start,
        n,
        multi_chunk,
    );

    // Extra locals: 12 i32 (10..=21) + (5 + pin_regs.len()) i64 (22..27+pin)
    w.uleb(2);
    w.uleb(12);
    w.op(0x7F);
    w.uleb((5 + w.pin_regs.len()) as u32);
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

    let bridge_depth = w.depth + 1;
    for _ in 0..=n {
        w.block();
    }
    w.local_get(L_BLK);
    w.op(0x0E); // br_table
    w.uleb(n as u32 + 1); // index n is the shared RSP bridge
    for i in 0..=n {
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
        w.local_tee(L_REM);
        w.i32_const(max_steps as i32);
        w.op(0x49);
        w.if_();
        w.local_get(L_CTX);
        w.i64_const(blk.start_vpc as i64);
        w.i64_store(3, CpuJitCtx::OFF_PC);
        // Index n is statically known here. Branch straight to its label
        // so this cold edge doesn't add a backedge to every hot block.
        w.br(w.depth - bridge_depth);
        w.end();
        w.else_();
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
                        w.emit_jump_dynamic(Some(delay_vpc));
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

    // Only the cold, short-grant path spills registers. The bridge may change
    // even read-only pinned registers and may resume in a different chunk.
    w.end(); // $bridge
    w.flush_pinned_written();
    w.local_get(L_CTX);
    w.local_get(L_PREV_PC32);
    w.op(0xAC);
    w.i64_store(3, CpuJitCtx::OFF_PREV_PC);
    w.local_get(L_CTX);
    w.local_get(L_REM);
    w.i32_const(i32::MIN);
    w.call(FN_IMP_RSP);
    w.local_set(L_REM);
    w.load_all_pinned();
    if has_tiny_back {
        w.local_get(L_DONE);
        w.local_set(L_LAST_ST);
    }
    w.local_get(L_CTX);
    w.i32_load(2, CpuJitCtx::OFF_PREV_PC);
    w.local_set(L_PREV_PC32);
    w.local_get(L_CTX);
    w.i64_load(3, CpuJitCtx::OFF_PC);
    w.local_set(L_BR_TGT);
    w.local_get(L_REM);
    w.op(0x45);
    w.if_();
    w.local_get(L_BR_TGT);
    w.local_set(L_EXIT_PC);
    w.local_get(L_CTX);
    w.i64_load(3, CpuJitCtx::OFF_NEXT_PC);
    w.local_set(L_EXIT_NEXT);
    w.local_get(L_CTX);
    w.i32_load(2, CpuJitCtx::OFF_IN_DELAY);
    w.local_set(L_EXIT_IN_DELAY);
    w.i32_const(7);
    w.local_set(L_EXIT_REASON);
    w.br_exit();
    w.end();
    w.emit_jump_dynamic(None);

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
    w.local_get(L_EXIT_IN_DELAY);
    w.if_i64();
    w.local_get(L_EXIT_NEXT);
    w.else_();
    w.local_get(L_EXIT_PC);
    w.i64_const(4);
    w.op(0x7C);
    w.end();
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

#[inline(never)]
fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_uleb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

#[inline(never)]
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

    // Types (11):
    // 0: fpu:            (i32, i32) -> (i32)
    // 1: muldiv:         (i32, i32, i32, i32) -> ()
    // 2: store:          (i32, i32, i32, i64) -> (i32)
    // 3: misc:           (i32, i32, i32, i32) -> (i32)
    // 4: bswap32:        (i32) -> (i32)
    // 5: fpu_mul/cmp/div:(i32, i32, i32, i32, i32, i32) -> (i32)
    // 6: fpu_add:        (i32, i32, i32, i32, i32, i32, i32) -> (i32)
    // 7: run:            (i32*8, i64, i32) -> (i32)
    // 8: rsp_refill:     (i32, i32, i32) -> (i32)
    // 9: fpu_unary:      (i32, i32, i32, i32, i32) -> (i32)
    // 10: tlb_resolve:   (i32, i64, i32, i32) -> (i32)
    // Fixed ABI: embed the unchanged sections once instead of assembling
    // identical vectors for every new plan. Bridge requests still use e.r.
    push_section(out, 1, &[
        11,
        0x60, 2, 0x7F, 0x7F, 1, 0x7F,
        0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 0,
        0x60, 4, 0x7F, 0x7F, 0x7F, 0x7E, 1, 0x7F,
        0x60, 4, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        0x60, 1, 0x7F, 1, 0x7F,
        0x60, 6, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        0x60, 7, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        0x60, 10, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 0x7E, 0x7F, 1, 0x7F,
        0x60, 3, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        0x60, 5, 0x7F, 0x7F, 0x7F, 0x7F, 0x7F, 1, 0x7F,
        0x60, 4, 0x7F, 0x7E, 0x7F, 0x7F, 1, 0x7F,
    ]);
    push_section(out, 2, &[
        6,
        1, b'e', 1, b'm', 2, 0, 1, // memory
        1, b'e', 1, b'f', 0, 0,
        1, b'e', 1, b'd', 0, 1,
        1, b'e', 1, b's', 0, 2,
        1, b'e', 1, b'x', 0, 3,
        1, b'e', 1, b'r', 0, 8,
    ]);

    let num_chunks = blocks.len().div_ceil(CHUNK_BLOCKS);
    let multi_chunk = num_chunks > 1;
    let defined_fns = if multi_chunk { 19 + num_chunks } else { 19 };
    // Functions: bswap32, mul_s, add_s, cmp_s, div_s, cvt_s_w, to_w_s,
    //            mul_d, add_d, cmp_d, div_d, cvt_s_d, cvt_d_s, cvt_d_w, trunc_w_d,
    //            sqrt_s, tlb_resolve, tlb_slow, run[, chunk_0..chunk_{K-1}]
    let mut fn_sec = Vec::with_capacity(24 + num_chunks);
    push_uleb(&mut fn_sec, defined_fns as u32);
    fn_sec.extend_from_slice(&[4, 5, 6, 5, 5, 9, 5, 5, 6, 5, 5, 9, 9, 9, 9, 9, 10, 9, 7]);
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

    // Export "run" -> FN_RUN
    const _: () = assert!(FN_RUN < 128);
    push_section(out, 7, &[1, 3, b'r', b'u', b'n', 0, FN_RUN as u8]);

    // Code
    let has_tiny_back = blocks.iter().any(is_block_idle_foldable)
        || blocks.iter().any(|blk| {
            blk.body.iter().any(|i| i.tag == 76 && i.c == 0 && i.b == 9)
                || matches!(blk.term, BlockTerm::Branch { delay, .. } if delay.tag == 76 && delay.c == 0 && delay.b == 9)
        });

    // Only emit in-module FPU helper bodies that are actually called by `blocks`;
    // unused helpers emit a 4-byte stub (`0 locals; i32.const 0; end`) to keep
    // integer-only JIT modules tiny and fast for V8 to compile.
    let mut used_fpu = [false; 15];
    let mut scan_fpu = |ins: DecodedInsn| {
        if ins.tag == 31 {
            let fmt = (ins.imm >> 21) & 31;
            let funct = ins.imm & 63;
            let ft = (ins.imm >> 16) & 31;
            let fd = (ins.imm >> 6) & 31;
            if fmt == 16 && funct == 2 {
                used_fpu[0] = true;
            } else if fmt == 16 && (funct == 0 || funct == 1) {
                used_fpu[1] = true;
            } else if fmt == 16 && funct >= 48 && fd == 0 {
                used_fpu[2] = true;
            } else if fmt == 16 && funct == 3 {
                used_fpu[3] = true;
            } else if fmt == 20 && funct == 32 && ft == 0 {
                used_fpu[4] = true;
            } else if fmt == 16 && matches!(funct, 12..=15 | 36) && ft == 0 {
                used_fpu[5] = true;
            } else if fmt == 17 && funct == 2 {
                used_fpu[6] = true;
            } else if fmt == 17 && (funct == 0 || funct == 1) {
                used_fpu[7] = true;
            } else if fmt == 17 && funct >= 48 && fd == 0 {
                used_fpu[8] = true;
            } else if fmt == 17 && funct == 3 {
                used_fpu[9] = true;
            } else if fmt == 17 && funct == 32 && ft == 0 {
                used_fpu[10] = true;
            } else if fmt == 16 && funct == 33 && ft == 0 {
                used_fpu[11] = true;
            } else if fmt == 20 && funct == 33 && ft == 0 {
                used_fpu[12] = true;
            } else if fmt == 17 && funct == 13 && ft == 0 {
                used_fpu[13] = true;
            } else if fmt == 16 && funct == 4 && ft == 0 {
                used_fpu[14] = true;
            }
        }
    };
    for blk in &blocks {
        for &ins in &blk.body {
            scan_fpu(ins);
        }
        if let BlockTerm::Branch { delay, .. } = blk.term {
            scan_fpu(delay);
        }
    }
    const STUB: &[u8] = &[0x00u8, 0x41, 0x00, 0x0B];
    let emit_tlb = plan.has_tlb || plan.pages.iter().any(|p| p.is_kuseg);
    let tlb_slow = if emit_tlb {
        emit_fn_tlb_slow(plan.oob_mask as u32)
    } else {
        Vec::new()
    };
    let helpers: [&[u8]; 18] = [
        WASM_FN_BSWAP32,
        if used_fpu[0] { WASM_FN_FPU_MUL_S } else { STUB },
        if used_fpu[1] { WASM_FN_FPU_ADD_S } else { STUB },
        if used_fpu[2] { WASM_FN_FPU_CMP_S } else { STUB },
        if used_fpu[3] { WASM_FN_FPU_DIV_S } else { STUB },
        if used_fpu[4] { WASM_FN_FPU_CVT_S_W } else { STUB },
        if used_fpu[5] { WASM_FN_FPU_TO_W_S } else { STUB },
        if used_fpu[6] { WASM_FN_FPU_MUL_D } else { STUB },
        if used_fpu[7] { WASM_FN_FPU_ADD_D } else { STUB },
        if used_fpu[8] { WASM_FN_FPU_CMP_D } else { STUB },
        if used_fpu[9] { WASM_FN_FPU_DIV_D } else { STUB },
        if used_fpu[10] { WASM_FN_FPU_CVT_S_D } else { STUB },
        if used_fpu[11] { WASM_FN_FPU_CVT_D_S } else { STUB },
        if used_fpu[12] { WASM_FN_FPU_CVT_D_W } else { STUB },
        if used_fpu[13] { WASM_FN_FPU_TRUNC_W_D } else { STUB },
        if used_fpu[14] { WASM_FN_FPU_SQRT_S } else { STUB },
        if emit_tlb { WASM_FN_TLB_RESOLVE } else { STUB },
        if emit_tlb { &tlb_slow } else { STUB },
    ];
    // Single- and multi-chunk modules share one code section. Append each
    // generated body in dispatch order and drop it before building the next.
    #[inline(never)]
    fn push_body(section: &mut Vec<u8>, body: &[u8]) {
        push_uleb(section, body.len() as u32);
        section.extend_from_slice(body);
    }
    let helpers_bytes: usize = helpers.iter().map(|b| b.len() + 5).sum();
    let mut code = Vec::with_capacity(helpers_bytes + blocks.len() * 110 + 512);
    push_uleb(&mut code, defined_fns as u32);
    for body in helpers {
        push_body(&mut code, body);
    }
    if multi_chunk {
        push_body(&mut code, &emit_run_trampoline(num_chunks));
    }
    for (i, chunk) in blocks.chunks(CHUNK_BLOCKS).enumerate() {
        let body = emit_chunk_function(
            chunk,
            i * CHUNK_BLOCKS,
            &plan.pages,
            &vpc_to_target,
            plan,
            has_tiny_back,
            multi_chunk,
        );
        push_body(&mut code, &body);
    }
    push_section(out, 10, &code);
    true
}

// A running cartridge for bridge tests. Keep the Arc alive until the last
// imported helper returns, just as step_cpu_jit_burst does.
#[cfg(test)]
pub(crate) fn bridge_fixture(
    cpu: &[u32],
    sp: &[u32],
) -> (crate::Machine, std::sync::Arc<crate::rsp::ImemCache>) {
    use crate::rsp::*;
    let mut rom = vec![0u8; 0x101000];
    rom[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
    for (word, bytes) in cpu.iter().zip(rom[4096..].chunks_exact_mut(4)) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    let mut m = crate::cartridge::load(&rom, 4).unwrap();
    let cart = m.cartridge.as_deref_mut().unwrap();
    for (i, word) in sp.iter().enumerate() {
        cart.rsp.write_mem(IMEM_BASE + i as u32 * 4, 4, u64::from(*word)).unwrap();
    }
    cart.rsp.write_reg(SP_STATUS, CLR_HALT, m.ram.len(), &mut 0).unwrap();
    cart.sync_rsp_dpc_regs();
    let cache = cart.rsp.take_imem_cache();
    let sys = m.system.as_mut().unwrap();
    sys.status = 0x2400_0000;
    m.cpu_jit.active_fpu_fr = true;
    m.cpu_jit.fn_idx = 7;
    m.cpu_jit_active = true;
    m.cpu_jit.jit_check_epoch = m.dirty.jit_epoch();
    m.cpu_jit.ctx = CpuJitCtx {
        pc: m.cpu.pc, prev_pc: m.cpu.pc, next_pc: m.cpu.next_pc,
        hi: m.cpu.hi, lo: m.cpu.lo, cop0_status: sys.status, cop0_count: sys.count,
        ..CpuJitCtx::default()
    };
    m.cpu_jit.rsp_cache_ptr = std::sync::Arc::as_ptr(&cache) as usize;
    m.cpu_jit.rsp_rem_cap = 128;
    m.cpu_jit.bridge_mask = 1;
    (m, cache)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn compare_steps(m: &crate::Machine, reference: &mut crate::Machine, start: u64) {
        let n = m.cpu.steps - start;
        for i in 0..n {
            reference.step().unwrap_or_else(|e| panic!("step {i}: {e:?}"));
        }
        assert_eq!(m.cpu(), reference.cpu(), "CPU after {n} steps");
        assert_eq!(m.digest(), reference.digest(), "state after {n} steps");
        assert!(m.ram == reference.ram, "RAM after {n} steps");
        assert!(m.pace_in_step());
    }

    #[test]
    fn bridge_count_refill_delay_slot_and_compare_horizon() {
        // With the timer on the slot the bridge must return in delay. With
        // two extra ticks it may interpret the slot and the next Count read.
        for horizon in [3, 5] {
            let cpu = [0, 0, 0x1000_0001, 0x4009_4800, 0x400a_4800];
            let sp = [0, 0, 0, 0x4080_2000];
            let (mut m, cache) = bridge_fixture(&cpu, &sp);
            let (mut reference, _other) = bridge_fixture(&cpu, &sp);
            let start = m.cpu.steps;
            let count = m.cpu_jit.ctx.cop0_count;
            for x in [&mut m, &mut reference] {
                let sys = x.system.as_mut().unwrap();
                sys.compare = count.wrapping_add(horizon + 1);
                sys.status |= 0x8001;
                x.cpu_jit.ctx.cop0_status = sys.status;
            }
            m.cpu_jit.rsp_rem_cap = m.safe_burst_steps(128) as u32;
            assert_eq!(m.cpu_jit.rsp_rem_cap, horizon);
            m.cpu_jit.rsp_chunk_rem = 2;
            let read = 76 | (8 << 8) | (9 << 16);
            assert_eq!(m.cpu_jit_misc(read, 0, 0), 0);
            assert_eq!(m.cpu.gpr[8] as u32, count);
            m.cpu.gpr[8] = reference.cpu.gpr[8];
            let grant = m.cpu_jit_rsp_refill(0, 2);
            assert!(grant < 2);
            m.cpu_jit.ctx.pc += 8;
            assert_eq!(m.cpu_jit_bridge(grant), 0);
            let prev = m.cpu_jit.ctx.prev_pc;
            assert_eq!(m.cpu_jit_drain(&cache, prev), (0, prev));
            assert_eq!(m.cpu_jit.wasm_committed, 2);
            if horizon == 3 {
                assert_eq!(m.cpu_jit.bridge_done, 1);
                assert_eq!(m.cpu_jit.ctx.in_delay, 1, "short credit stops on the branch");
            } else {
                assert_eq!(m.cpu_jit.ctx.in_delay, 0);
                assert_eq!(m.cpu.gpr[9] as u32, count.wrapping_add(3));
            }
            assert_eq!(m.cpu_jit.ctx.cop0_count, count.wrapping_add(m.cpu_jit.bridge_done));
            assert_eq!(m.cpu_jit_misc(read, 0, 2), 0);
            assert_eq!(m.cpu.gpr[8] as u32, m.system.as_ref().unwrap().count);
            m.cpu.gpr[8] = reference.cpu.gpr[8];
            compare_steps(&m, &mut reference, start);
            while m.cpu.steps - start < u64::from(horizon + 1) {
                m.step().unwrap();
                reference.step().unwrap();
                assert_eq!(m.digest(), reference.digest(), "step {}", m.cpu.steps - start);
            }
            assert_eq!(m.cpu.gpr[9] as u32, count.wrapping_add(3));
            if horizon == 5 {
                assert_eq!(m.cpu.gpr[10] as u32, count.wrapping_add(4));
            }
            assert_ne!(m.system.as_ref().unwrap().cause & 0x8000, 0);
            m.step().unwrap();
            reference.step().unwrap();
            assert_eq!(m.cpu(), reference.cpu(), "Compare interrupt entry");
            assert_eq!(m.digest(), reference.digest());
        }
    }

    #[test]
    fn bridge_exits_on_smc_tlbwr_interrupt_sync_guard_or_horizon() {
        for reason in ["smc", "tlbwr", "interrupt", "sync", "guard", "horizon"] {
            let first = match reason {
                "smc" => 0xad00_0000, // SW zero, 0(t0)
                "tlbwr" => 0x4200_0006,
                _ => 0x2529_0001,
            };
            let sp = if reason == "interrupt" { 0x0000_000d } else { 0x4080_2000 };
            let (mut m, _cache) = bridge_fixture(&[first], &[sp]);
            let (mut reference, _other) = bridge_fixture(&[first], &[sp]);
            let start = m.cpu.steps;
            let generation = m.cartridge.as_ref().unwrap().tlb.cache_gen();
            for x in [&mut m, &mut reference] {
                x.cpu.gpr[8] = x.cpu.pc;
                if reason == "interrupt" {
                    let cart = x.cartridge.as_mut().unwrap();
                    cart.rsp.write_reg(crate::rsp::SP_STATUS, crate::rsp::SET_INTBREAK, x.ram.len(), &mut 0).unwrap();
                    x.video.as_mut().unwrap().state.mi_mask |= 1;
                    x.system.as_mut().unwrap().status |= 0x401;
                    x.cpu_jit.ctx.cop0_status |= 0x401;
                }
            }
            let q = &mut m.cartridge.as_mut().unwrap().rdp_queue;
            match reason {
                "smc" => m.dirty.set_jit_watched(&[(1, [u64::MAX; 16])]),
                "sync" => q.need_sync = true,
                "guard" => {
                    m.rdp_guard_active = true;
                    q.active = true;
                    q.guard_c_lo = 0x20000;
                    q.guard_c_len = 4096;
                }
                "horizon" => m.cpu_jit.rsp_rem_cap = 1,
                _ => {}
            }
            assert_eq!(m.cpu_jit_bridge(0), 0, "{reason}");
            assert_eq!(m.cpu_jit.bridge_done, 1, "{reason}");
            assert_eq!(m.cpu_jit.fn_idx, 7, "must never detach inside bridge");
            compare_steps(&m, &mut reference, start);
            match reason {
                "smc" => {
                    assert!(!m.cpu_jit.check_pages_clean(&m.dirty));
                    assert_eq!(m.cpu_jit.fn_idx, 0);
                }
                "tlbwr" => assert_ne!(m.cartridge.as_ref().unwrap().tlb.cache_gen(), generation),
                "interrupt" => assert!(m.system.as_ref().unwrap().interrupt_pending()),
                _ => {}
            }
        }
    }

    #[test]
    fn bridge_fault_stops_before_vi_si_and_audio() {
        let (mut m, _cache) = bridge_fixture(&[0], &[0x4081_2000]);
        let (mut reference, _other) = bridge_fixture(&[0], &[0x4081_2000]);
        for x in [&mut m, &mut reference] {
            let cart = x.cartridge.as_mut().unwrap();
            // Setting both halves of a clear/set pair is a refused write.
            cart.rsp.gpr[1] = crate::rsp::CLR_HALT | crate::rsp::SET_HALT;
            let vi = &mut x.video.as_mut().unwrap().state;
            vi.v_sync = 512;
            x.serial.as_mut().unwrap().write(crate::si::PIF_RD64B, crate::si::PIF_RAM, &x.ram, 0, vi, true).unwrap();
            cart.audio.write(crate::ai::AI_LEN, 32, x.ram.len(), &mut 0).unwrap();
            cart.audio.write(crate::ai::AI_CONTROL, 1, x.ram.len(), &mut 0).unwrap();
        }
        assert_eq!(m.cpu_jit_bridge(0), 0);
        assert_eq!(m.fault, Some(reference.step().unwrap_err()));
        assert_eq!(m.cpu(), reference.cpu());
        assert_eq!(m.digest(), reference.digest());
    }

    #[test]
    fn parks_rearm_without_recompile_and_never_acknowledge_stale_code() {
        fn sequence(smc: bool) -> Vec<u32> {
            let (mut m, _cache) = bridge_fixture(&[0x2529_0001, 0x1000_fffe, 0], &[]);
            let jit = &mut m.cpu_jit;
            let samples = [ProfPcSlot { vpc: m.cpu.pc, ppage: 4096, hits: 500, idle_hits: 0 }];
            let plan = select_hot_blocks(&m.ram, &samples, true, false, false, false).unwrap();
            jit.pending_hash = hash_plan(&m.ram, &plan);
            jit.pending_plan = Some(plan);
            assert!(jit.attach(7, &m.ram, &m.dirty, &mut m.icache));
            let mut waits = Vec::new();
            for n in 1..=4 {
                jit.hits = n * 512;
                jit.jit_steps += 512 * 128;
                assert!(jit.check_profitability());
                jit.park(&m.ram, &m.dirty, &mut m.icache);
                if n == 4 {
                    assert_eq!(jit.fn_idx, 0);
                    break;
                }
                assert!(m.dirty.is_jit_watched(1));
                assert_eq!(jit.fn_idx, 7);
                waits.push(jit.park_left);
                if smc {
                    m.dirty.mark_range(4096, 4);
                }
                while jit.park_left > 1 {
                    assert!(!jit.tick_park(&m.ram, &m.dirty, &mut m.icache));
                }
                assert_eq!(jit.tick_park(&m.ram, &m.dirty, &mut m.icache), !smc);
                assert_eq!(jit.recompiles, 1);
                if smc {
                    assert_eq!(jit.fn_idx, 0);
                    break;
                }
                assert!(jit.lookup_vpc(m.cpu.pc).is_some());
                assert!(!jit.jit_traps.is_empty());
            }
            waits
        }
        let waits = sequence(false);
        assert_eq!(waits, [30, 60, 120]);
        assert_eq!(sequence(false), waits);
        assert_eq!(sequence(true), [30]);
    }

    fn plan_for_test(
        ram: &[u8],
        fpu_fr: bool,
        has_rdp_guard: bool,
        oob_mask: u64,
        pages: Vec<JitPageMeta>,
        block_vpcs: Vec<u64>,
    ) -> PendingPlan {
        let all = discover_all_blocks(ram, &pages);
        let mut by_vpc: HashMap<u64, HotBlock> = all.into_iter().map(|b| (b.start_vpc, b)).collect();
        let blocks: Vec<HotBlock> = block_vpcs
            .iter()
            .filter_map(|vpc| by_vpc.remove(vpc))
            .collect();
        let page_word_masks = compute_page_word_masks(pages.len(), &blocks);
        let any_kuseg = pages.iter().any(|p| p.is_kuseg);
        PendingPlan {
            fpu_fr,
            has_rdp_guard,
            has_tlb: any_kuseg,
            prefer_idle: false,
            oob_mask,
            pages,
            page_word_masks,
            block_vpcs,
            blocks,
        }
    }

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
        let mut wm = [0u64; 16];
        wm[0] = 0b1111; // words 0..4 are compiled instructions
        dirty.set_jit_watched(&[(0, wm)]);
        jit.jit_check_epoch = dirty.jit_epoch();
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
    fn self_mod_store_invalidates_jit_independently_of_code_clean() {
        let dirty = crate::pages::DirtyPages::new(8192);
        let mut jit = Vr4300Jit::new();
        jit.active_pages.push(JitPageMeta {
            vpage: 0xFFFF_FFFF_8000_0000,
            ppage: 0,
            is_kuseg: false,
        });
        dirty.set_code_clean(0);
        let mut wm = [0u64; 16];
        wm[0] = 1u64 << 4; // word 4 (byte offset 16) is a compiled instruction
        dirty.set_jit_watched(&[(0, wm)]);
        jit.jit_check_epoch = dirty.jit_epoch();
        assert!(jit.check_pages_clean(&dirty));

        // Store to a `.data` word on the same 4 KiB page (word 100, offset 400) does NOT kill JIT.
        let (not_cc, hit_jit) = dirty.mark_store_if_not_code(400, 1);
        assert!(!not_cc);
        assert!(!hit_jit);
        assert!(jit.check_pages_clean(&dirty));

        // Guest SW/SWL on compiled instruction word 4 calls mark_store_if_not_code + sync_store,
        // intentionally leaving `code_clean` set; `jit_word_masks` must still bump `jit_epoch`.
        let (not_cc2, hit_jit2) = dirty.mark_store_if_not_code(16, 1);
        assert!(!not_cc2);
        assert!(hit_jit2);
        assert!(dirty.is_code_clean(0));
        assert!(!jit.check_pages_clean(&dirty));
    }

    #[test]
    fn emit_pending_rejects_mid_frame_ram_mutation() {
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
        let plan = plan_for_test(
            &ram,
            true,
            false,
            !0xFFF,
            vec![JitPageMeta {
                vpage: 0xFFFF_FFFF_8000_0000,
                ppage: 0,
                is_kuseg: false,
            }],
            vec![0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_0010],
        );
        let mut jit = Vr4300Jit::new();
        let h = hash_plan(&ram, &plan);
        jit.pending_plan = Some(plan);
        jit.pending_hash = h;
        jit.collecting = false;

        // Mutate a `.data` word on the same page: hash must still match!
        ram[2048..2052].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
        assert_eq!(hash_plan(&ram, jit.pending_plan.as_ref().unwrap()), h);

        // Mutate an instruction word mid-frame before emit_pending runs: must reject & reset.
        ram[0..4].copy_from_slice(&0x2421_FFFEu32.to_be_bytes());
        assert_eq!(jit.emit_pending(&ram), 0);
        assert_eq!(jit.pending_hash, 0);
        assert!(jit.pending_plan.is_none());
        assert!(jit.collecting);
    }

    #[test]
    fn restore_invalidation_preserves_and_reoffers_matching_plan() {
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
        let plan = plan_for_test(
            &ram,
            true,
            false,
            !0xFFF,
            vec![JitPageMeta {
                vpage: 0xFFFF_FFFF_8000_0000,
                ppage: 0,
                is_kuseg: false,
            }],
            vec![0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_0010],
        );
        let dirty = crate::pages::DirtyPages::new(4096);
        let mut icache = crate::pages::ICache::new();
        let mut jit = Vr4300Jit::new();
        let h = hash_plan(&ram, &plan);
        jit.pending_plan = Some(plan);
        jit.pending_hash = h;
        assert!(jit.attach(7, &ram, &dirty, &mut icache));
        assert_eq!(jit.fn_idx, 7);

        // Restore-driven invalidation detaches without re-entering profiler.
        jit.invalidate_for_restore(&dirty);
        assert_eq!(jit.fn_idx, 0);
        assert!(!jit.collecting);
        assert!(!dirty.is_jit_watched(0));

        // Next frame begin with identical instruction words re-offers immediately with the same hash.
        assert!(!jit.on_frame_begin(&ram, true, false));
        assert_eq!(jit.pending_hash, h);
        assert!(jit.pending_plan.is_some());

        // If restored instruction words differ from saved hash, on_frame_begin falls back to profiling.
        jit.invalidate_for_restore(&dirty);
        ram[0] ^= 0xFF;
        assert!(jit.on_frame_begin(&ram, true, false));
        assert_eq!(jit.pending_hash, 0);
        assert!(jit.collecting);
    }

    #[test]
    fn cross_page_kseg_jal_emits_guard_check_when_rdp_guard_enabled() {
        let mut ram = vec![0u8; 8192];
        // Page 0 (0x8000_0000): JAL 0x8000_1000; NOP; ADDIU t0, t0, -1; BNE t0, zero, -3; NOP
        let p0: [u32; 5] = [
            (3 << 26) | (0x0000_1000 >> 2),
            0,
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF,
            (5 << 26) | (8 << 21) | 0xFFFC,
            0,
        ];
        for (i, w) in p0.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        // Page 1 (0x8000_1000): ADDIU v0, v0, 1; JR ra; NOP
        let p1: [u32; 3] = [
            (9 << 26) | (2 << 21) | (2 << 16) | 1,
            (31 << 21) | 8,
            0,
        ];
        for (i, w) in p1.iter().enumerate() {
            ram[4096 + i * 4..4096 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let mk_plan = |has_rdp_guard: bool| {
            plan_for_test(
                &ram,
                true,
                has_rdp_guard,
                !0x1FFF,
                vec![
                    JitPageMeta { vpage: 0xFFFF_FFFF_8000_0000, ppage: 0, is_kuseg: false },
                    JitPageMeta { vpage: 0xFFFF_FFFF_8000_1000, ppage: 4096, is_kuseg: false },
                ],
                vec![
                    0xFFFF_FFFF_8000_0000,
                    0xFFFF_FFFF_8000_0008,
                    0xFFFF_FFFF_8000_1000,
                ],
            )
        };
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out_no_guard = Vec::new();
        let mut out_guard = Vec::new();
        assert!(emit_module_for_plan(&ram, &mk_plan(false), &mut lut, &mut out_no_guard));
        assert!(emit_module_for_plan(&ram, &mk_plan(true), &mut lut, &mut out_guard));
        // The RDP-guarded module must emit the cross-page L_TLB check for the KSEG JAL target.
        assert!(
            out_guard.len() > out_no_guard.len(),
            "expected cross-page KSEG guard check in guarded module ({} vs {})",
            out_guard.len(),
            out_no_guard.len()
        );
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
        let plan = plan_for_test(
            &ram,
            true,
            false,
            !0xFFF,
            vec![JitPageMeta {
                vpage: 0xFFFF_FFFF_8000_0000,
                ppage: 0,
                is_kuseg: false,
            }],
            vec![0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_0010],
        );
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(out.len() < 2500, "compact module unexpectedly large: {}", out.len());
    }

    #[test]
    fn selects_loop_with_dadd_dsub_and_clean_jal_callee() {
        let mut ram = vec![0u8; 4096];
        // Helper at 0x8000_0000: DADD v0, a0, a1; DSUB v0, v0, s1; JR ra; NOP
        // Loop at 0x8000_0010: JAL 0x8000_0000; NOP; ADDIU t0, t0, -1; BNE t0, zero, -3; NOP
        let prog: [u32; 9] = [
            (4 << 21) | (5 << 16) | (2 << 11) | 44, // DADD v0, a0, a1
            (2 << 21) | (17 << 16) | (2 << 11) | 46, // DSUB v0, v0, s1
            (31 << 21) | 8,                          // JR ra
            0,                                       // NOP
            (3 << 26) | (0x0000_0000 >> 2),          // JAL 0x8000_0000
            0,                                       // NOP
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF, // ADDIU t0, t0, -1
            (5 << 26) | (8 << 21) | 0xFFFC,          // BNE t0, zero, 0x8000_0010
            0,                                       // NOP
        ];
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let samples = [
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0000, ppage: 0, hits: 100, idle_hits: 100 },
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0010, ppage: 0, hits: 100, idle_hits: 100 },
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0018, ppage: 0, hits: 100, idle_hits: 100 },
        ];
        let plan = select_hot_blocks(&ram, &samples, true, false, false, false)
            .expect("loop with DADD/DSUB and clean JAL callee should be selected");
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0000));
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0010));
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn selects_loop_with_jalr_indirect_callees_and_jr_jump_table() {
        let mut ram = vec![0u8; 4096];
        // 0x8000_0000: callee0: ADDU v0, a0, a1; JR ra; ADDIU v0, v0, 1; NOP; NOP
        // 0x8000_0014: callee1: XOR v0, a0, a1; JR ra; ADDIU v0, v0, 2; NOP
        // 0x8000_0024: loop: JALR ra, t9; NOP; JR t5; NOP; ADDIU t0, t0, -1; BNE t0, zero, loop; NOP
        let prog: [u32; 16] = [
            (4 << 21) | (5 << 16) | (2 << 11) | 33, // ADDU v0, a0, a1
            (31 << 21) | 8,                          // JR ra
            (9 << 26) | (2 << 21) | (2 << 16) | 1,   // ADDIU v0, v0, 1
            0,                                       // NOP padding
            0,                                       // NOP padding
            (4 << 21) | (5 << 16) | (2 << 11) | 38, // XOR v0, a0, a1
            (31 << 21) | 8,                          // JR ra
            (9 << 26) | (2 << 21) | (2 << 16) | 2,   // ADDIU v0, v0, 2
            0,                                       // NOP padding
            (25 << 21) | (31 << 11) | 9,             // JALR ra, t9
            0,                                       // NOP
            (13 << 21) | 8,                          // JR t5
            0,                                       // NOP
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF, // ADDIU t0, t0, -1
            (5 << 26) | (8 << 21) | 0xFFFA,          // BNE t0, zero, 0x8000_0024
            0,                                       // NOP
        ];
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let samples = [
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0000, ppage: 0, hits: 80, idle_hits: 80 },
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0014, ppage: 0, hits: 80, idle_hits: 80 },
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0024, ppage: 0, hits: 100, idle_hits: 100 },
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0034, ppage: 0, hits: 100, idle_hits: 100 },
        ];
        let plan = select_hot_blocks(&ram, &samples, true, false, false, false)
            .expect("JALR + JR loop and NOP-padded indirect callees must be selected");
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0000));
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0014));
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0024));
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn splits_long_block_exceeding_max_block_body() {
        let mut ram = vec![0u8; 4096];
        // 40 straight-line ADDIU instructions followed by BNE back to 0x8000_0000 + NOP
        let mut prog = Vec::new();
        for _ in 0..40 {
            prog.push((9 << 26) | (2 << 21) | (2 << 16) | 1);
        }
        prog.push((9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF); // ADDIU t0, t0, -1
        let back_off = (-(prog.len() as i32) - 1) as u16;
        prog.push((5 << 26) | (8 << 21) | u32::from(back_off)); // BNE t0, zero, 0x8000_0000
        prog.push(0);
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let samples = [
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0000, ppage: 0, hits: 100, idle_hits: 100 },
            ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0080, ppage: 0, hits: 100, idle_hits: 100 },
        ];
        let plan = select_hot_blocks(&ram, &samples, true, false, false, false)
            .expect("long >32-insn loop body must split into continuation block and be selected");
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0000));
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0080));
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn refresh_tlb_mask_populates_and_invalidates_data_tlb_cache() {
        let mut tlb = crate::tlb::Tlb::new();
        let mut jit = Vr4300Jit::new();
        // Initially no valid entries -> data_tlb_count == 0
        jit.refresh_tlb_mask(Some(&tlb));
        assert_eq!(jit.lut.data_tlb_count, 0);

        // Entry 0: 4 KiB pair, global=1, lo0 writable (V=1, D=1), lo1 read-only (V=1, D=0)
        tlb.write_reg(crate::tlb::INDEX, 0);
        tlb.write_reg(crate::tlb::PAGE_MASK, crate::tlb::PAGE_4K as u64);
        tlb.write_reg(crate::tlb::ENTRY_HI, 0x0010_0000);
        tlb.write_reg(crate::tlb::ENTRY_LO0, ((0x30 << 6) | 0x1F) as u64); // phys 0x30000, D=1, V=1, G=1
        tlb.write_reg(crate::tlb::ENTRY_LO1, ((0x31 << 6) | 0x1B) as u64); // phys 0x31000, D=0, V=1, G=1
        tlb.tlbwi();

        // Entry 1: 64 KiB pair, ASID=5 (non-global), lo0 valid+dirty, lo1 invalid (V=0)
        tlb.write_reg(crate::tlb::INDEX, 1);
        tlb.write_reg(crate::tlb::PAGE_MASK, crate::tlb::PAGE_64K as u64);
        tlb.write_reg(crate::tlb::ENTRY_HI, 0x0020_0005);
        tlb.write_reg(crate::tlb::ENTRY_LO0, ((0x40 << 6) | 0x1E) as u64); // phys 0x40000, D=1, V=1, G=0
        tlb.write_reg(crate::tlb::ENTRY_LO1, 0); // V=0
        tlb.tlbwi();

        // Current ASID is 5 (from last EntryHi write): both Entry 0 (global) and Entry 1 (ASID 5) match!
        jit.lut.data_tlb_cache[0] = 0x1234_5678;
        jit.refresh_tlb_mask(Some(&tlb));
        assert_eq!(jit.lut.data_tlb_cache[0], 0xFFFF_FFFF); // L1 cache flushed on TLB change
        assert_eq!(jit.lut.data_tlb_count, 2);
        assert_eq!(jit.lut.data_tlb_entries[0].cmp_key, 0x0010_0000);
        assert_eq!(jit.lut.data_tlb_entries[0].lo0, 0x0003_0001); // writable
        assert_eq!(jit.lut.data_tlb_entries[0].lo1, 0x0003_1000); // read-only (D=0)
        assert_eq!(jit.lut.data_tlb_entries[1].cmp_key, 0x0020_0000);
        assert_eq!(jit.lut.data_tlb_entries[1].offset_mask, 0xFFFF);
        assert_eq!(jit.lut.data_tlb_entries[1].lo0, 0x0004_0001);
        assert_eq!(jit.lut.data_tlb_entries[1].lo1, 2); // V=0 invalid sentinel

        // Switch ASID to 7: Entry 1 is excluded, only Entry 0 (global) remains!
        tlb.write_reg(crate::tlb::ENTRY_HI, 7);
        jit.refresh_tlb_mask(Some(&tlb));
        assert_eq!(jit.lut.data_tlb_count, 1);
        assert_eq!(jit.lut.data_tlb_entries[0].cmp_key, 0x0010_0000);

        // Delta restore must clear data_tlb_cache and force rebuild on next refresh.
        jit.lut.data_tlb_cache[7] = 0xCAFE_BABE;
        jit.on_delta_restore();
        assert_eq!(jit.lut.data_tlb_count, 0);
        assert_eq!(jit.lut.data_tlb_cache[7], 0xFFFF_FFFF);
        jit.refresh_tlb_mask(Some(&tlb));
        assert_eq!(jit.lut.data_tlb_count, 1);
    }

    #[test]
    fn emits_multichunk_module_and_double_fpu_helpers_on_demand() {
        let mut ram = vec![0u8; 8192];
        // Build 135 small blocks across 5 loops -> triggers 2-chunk trampoline (CHUNK_BLOCKS = 128).
        let mut prog: Vec<u32> = Vec::new();
        let mut samples = Vec::new();
        for _ in 0..5 {
            let hdr = prog.len();
            for d in 0..14 {
                prog.push((12 << 26) | (16 << 21) | (9 << 16) | (1 << (d & 7))); // ANDI t1, s0, mask
                prog.push((4 << 26) | (9 << 21) | 2); // BEQ t1, zero, +2 (creates 2 blocks per diamond!)
                prog.push((9 << 26) | (16 << 21) | (16 << 16) | 1); // delay: ADDIU s0, s0, 1
                prog.push((9 << 26) | (17 << 21) | (17 << 16) | 1); // ADDIU s1, s1, 1
                prog.push((9 << 26) | (17 << 21) | (17 << 16) | 2); // ADDIU s1, s1, 2
            }
            let back = (hdr as i32 - prog.len() as i32 - 1) as u16;
            prog.push((5 << 26) | (8 << 21) | u32::from(back)); // BNE t0, zero, hdr
            prog.push((9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF); // ADDIU t0, t0, -1
            samples.push(ProfPcSlot {
                vpc: 0xFFFF_FFFF_8000_0000 + (hdr as u64) * 4,
                ppage: 0,
                hits: 100,
                idle_hits: 100,
            });
        }
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let plan = select_hot_blocks(&ram, &samples, true, false, false, false)
            .expect("multi-chunk >128-block plan must be selected");
        assert!(plan.block_vpcs.len() > CHUNK_BLOCKS, "got {} blocks", plan.block_vpcs.len());
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out_int = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out_int));
        assert_eq!(&out_int[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

        // Also check double-precision FPU loop emits larger module than integer-only stubs.
        let mut fpu_ram = vec![0u8; 4096];
        let fpu_prog: [u32; 8] = [
            (17 << 26) | (17 << 21) | (4 << 16) | (2 << 11) | (6 << 6) | 0, // ADD.D
            (17 << 26) | (17 << 21) | (4 << 16) | (2 << 11) | (6 << 6) | 2, // MUL.D
            (17 << 26) | (17 << 21) | (4 << 16) | (2 << 11) | (6 << 6) | 3, // DIV.D
            (17 << 26) | (17 << 21) | (2 << 11) | (6 << 6) | 32,            // CVT.S.D
            (17 << 26) | (17 << 21) | (4 << 16) | (2 << 11) | 0x34,         // C.LT.D
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF,
            (5 << 26) | (8 << 21) | 0xFFF9,
            0,
        ];
        for (i, w) in fpu_prog.iter().enumerate() {
            fpu_ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let fpu_plan = plan_for_test(
            &fpu_ram,
            true,
            false,
            !0xFFF,
            vec![JitPageMeta { vpage: 0xFFFF_FFFF_8000_0000, ppage: 0, is_kuseg: false }],
            vec![0xFFFF_FFFF_8000_0000],
        );
        let mut out_fpu = Vec::new();
        assert!(emit_module_for_plan(&fpu_ram, &fpu_plan, &mut lut, &mut out_fpu));
        assert_eq!(&out_fpu[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(out_fpu.len() > 1200, "expected pure-integer FPU.D helpers to be emitted");
    }

    #[test]
    fn lookup_vpc_rejects_misaligned_sentinel_minus_one_and_minus_three() {
        let jit = Vr4300Jit::new();
        // Empty LUT entries hold 0x0000_0000_FFFF_FFFF; misaligned canonical PCs
        // -1 (0xFFFF_FFFF_FFFF_FFFF) and -3 (0xFFFF_FFFF_FFFF_FFFD) must never hit.
        assert_eq!(jit.lookup_vpc(u64::MAX), None);
        assert_eq!(jit.lookup_vpc(0xFFFF_FFFF_FFFF_FFFD), None);
        assert_eq!(jit.lookup_vpc(0xFFFF_FFFF_8000_0001), None);
        assert_eq!(jit.lookup_vpc(0xFFFF_FFFF_8000_0002), None);
        assert!(!jit.is_loop_header(u64::MAX));
        assert!(!jit.is_loop_header(0xFFFF_FFFF_FFFF_FFFD));
    }

    #[test]
    fn sync_safe_store_map_quantizes_pages_and_clears_hazards_surgically() {
        let mut jit = Vr4300Jit::new();
        let ram_len = 4 << 20;
        let sub = |pg: usize, s: usize| pg * SAFE_MAP_SUBS_PER_PAGE + s;
        // Initial sync with safe_gen=1, AI DMA on page 10 (0x0A000..0x0A100).
        jit.sync_safe_store_map(1, ram_len, 0, 0, 0, 0, 0x0A000, 0x100);
        jit.safe_store_map[sub(5, 0)] = 1;
        jit.safe_store_map[sub(11, 1)] = 1;
        jit.safe_store_map[sub(20, 3)] = 1;

        // Advancing AI DMA by 4 bytes within page 10 must NOT clear safe_store_map.
        jit.sync_safe_store_map(1, ram_len, 0, 0, 0, 0, 0x0A004, 0xFC);
        assert_eq!(jit.safe_store_map[sub(5, 0)], 1);
        assert_eq!(jit.safe_store_map[sub(11, 1)], 1);
        assert_eq!(jit.safe_store_map[sub(20, 3)], 1);

        // New RDP color buffer overlapping page 11 clears ONLY page 11's sub-blocks when safe_gen is unchanged.
        jit.sync_safe_store_map(1, ram_len, 0x0B000, 0x800, 0, 0, 0x0A004, 0xFC);
        assert_eq!(jit.safe_store_map[sub(5, 0)], 1);
        assert_eq!(jit.safe_store_map[sub(11, 1)], 0);
        assert_eq!(jit.safe_store_map[sub(20, 3)], 1);

        // Bumping safe_gen wipes the active map range.
        jit.sync_safe_store_map(2, ram_len, 0x0B000, 0x800, 0, 0, 0x0A004, 0xFC);
        assert_eq!(jit.safe_store_map[sub(5, 0)], 0);
        assert_eq!(jit.safe_store_map[sub(20, 3)], 0);

        // Delta restore defers clearing to the next sync_safe_store_map (single wipe)
        // and re-enables the inline AI-window fast path afterward.
        jit.sync_safe_store_map(2, ram_len, 0, 0, 0, 0, 0x0A000, 0x100);
        jit.safe_store_map[sub(7, 2)] = 1;
        jit.on_delta_restore();
        assert_eq!(jit.safe_map_fast_gen, 0);
        jit.sync_safe_store_map(2, ram_len, 0, 0, 0, 0, 0x0A000, 0x100);
        assert_eq!(jit.safe_store_map[sub(7, 2)], 0);
        assert_eq!(jit.safe_map_fast_gen, 2);
        assert_eq!(jit.safe_map_ai_lo, 0x0A000);
        assert_eq!(jit.safe_map_ai_hi, 0x0B000);
        // Inline fast path keeps populated entries intact while AI stays in page 10.
        jit.safe_store_map[sub(7, 2)] = 1;
        jit.sync_safe_store_map(2, ram_len, 0, 0, 0, 0, 0x0A080, 0x80);
        assert_eq!(jit.safe_store_map[sub(7, 2)], 1);

        // When AI DMA finishes (`ai_len == 0`) with a non-zero `ai_lo`, the inline fast path
        // must still hit on subsequent bursts and miss safely if `ai_len` becomes non-zero again.
        jit.sync_safe_store_map(2, ram_len, 0, 0, 0, 0, 0x0A100, 0);
        assert_eq!(jit.safe_map_fast_gen, 2);
        assert_eq!(jit.safe_map_ai_hi, 0);
        jit.safe_store_map[sub(12, 0)] = 1;
        jit.sync_safe_store_map(2, ram_len, 0, 0, 0, 0, 0x0A100, 0);
        assert_eq!(jit.safe_store_map[sub(12, 0)], 1);
        jit.sync_safe_store_map(2, ram_len, 0, 0, 0, 0, 0x0C000, 0x80);
        assert_eq!(jit.safe_store_map[sub(12, 0)], 0);
    }

    #[test]
    fn multiphase_reprofile_escapes_post_50k_dead_module_and_rolls_back_on_unprofitable_plan() {
        let mut ram = vec![0u8; 8192];
        let loop_words: [u32; 4] = [
            (9 << 26) | (8 << 21) | (8 << 16) | 1,   // ADDIU t0, t0, 1
            (5 << 26) | (8 << 21) | 0xFFFE,          // BNE t0, zero, loop_start
            0,                                       // NOP
            0,
        ];
        for (i, w) in loop_words.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            ram[4096 + i * 4..4096 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let dirty = crate::pages::DirtyPages::new(ram.len());
        let mut icache = crate::pages::ICache::new();
        let mut jit = Vr4300Jit::new();

        // Attach a proven Phase-1 module with >= 50k steps even though `hits < 512`.
        let plan_a = plan_for_test(
            &ram,
            true,
            false,
            !0x1FFF,
            vec![JitPageMeta { vpage: 0xFFFF_FFFF_8000_0000, ppage: 0, is_kuseg: false }],
            vec![0xFFFF_FFFF_8000_0000],
        );
        let hash_a = hash_plan(&ram, &plan_a);
        jit.pending_hash = hash_a;
        jit.pending_plan = Some(plan_a.clone());
        assert!(jit.attach(1, &ram, &dirty, &mut icache));
        jit.hits = 300;
        jit.win_hits_base = 300;
        jit.jit_steps = 600_000;
        jit.reprofile_cooldown = INIT_REPROFILE_COOLDOWN + 1;

        // Module goes completely cold (`win_hits == 0`, high misses): requires 120-frame
        // sustained confirmation once `jit_steps >= 50_000`.
        for _ in 0..119 {
            for _ in 0..250 {
                let _ = jit.lookup_vpc(0xFFFF_FFFF_8000_1000);
            }
            assert!(!jit.on_frame_begin(&ram, true, false));
        }
        for _ in 0..250 {
            let _ = jit.lookup_vpc(0xFFFF_FFFF_8000_1000);
        }
        assert!(
            jit.on_frame_begin(&ram, true, false),
            "post-50k dead module must trigger re-profile after 120-frame confirmation"
        );

        // First verify a low-coverage post-50k sample (< 50% of sampled PCs inside the new
        // plan's compiled words) is rejected cleanly without replacing Phase-1.
        for _ in 0..100 {
            jit.sample_pc(0xFFFF_FFFF_8000_1000, 4096, 1, true);
        }
        for k in 0..200u64 {
            // Uncompiled cold PCs elsewhere on page 1 -> plan covers only 100/300 = 33.3% < 50%.
            jit.sample_pc(0xFFFF_FFFF_8000_1800 + (k & 63) * 4, 4096, 1, true);
        }
        assert!(!jit.on_frame_begin(&ram, true, false));
        assert!(
            jit.pending_plan.is_none(),
            "low-coverage (<50%) post-50k reprofile must not replace a proven module"
        );

        // Now trigger a second post-50k reprofile with high Phase-2 coverage (100% >= 50%):
        // pre-merge `already_covered` accepts it, saves Phase-1 into `prev_profitable`,
        // and merges surviving Phase-1 into the new plan.
        jit.reprofile_cooldown = 120;
        for _ in 0..120 {
            for _ in 0..250 {
                let _ = jit.lookup_vpc(0xFFFF_FFFF_8000_1000);
            }
            let _ = jit.on_frame_begin(&ram, true, false);
        }
        assert!(jit.collecting);
        for _ in 0..300 {
            jit.sample_pc(0xFFFF_FFFF_8000_1000, 4096, 1, true);
        }
        assert!(!jit.on_frame_begin(&ram, true, false));
        assert!(jit.pending_plan.is_some());
        assert_eq!(
            jit.prev_profitable.as_ref().map(|(_, h)| *h),
            Some(hash_a),
            "proven Phase-1 module must be saved in prev_profitable before replacement"
        );
        let merged = jit.pending_plan.as_ref().unwrap();
        assert_eq!(merged.block_vpcs, vec![0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_1000]);

        // Attach the speculative Phase-2 plan and simulate an unprofitable 512-hit run:
        // `pause_for_cooldown` must roll back immediately to Phase-1 instead of blacking out JIT.
        assert!(jit.attach(2, &ram, &dirty, &mut icache));
        jit.hits = 512;
        jit.jit_steps = jit.attach_steps_base + 512 * 24;
        assert!(jit.check_profitability());
        jit.pause_for_cooldown(&dirty);
        assert_eq!(jit.fn_idx, 0);
        assert!(!jit.collecting);
        assert_eq!(jit.last_plan.as_ref().map(|(_, h)| *h), Some(hash_a));
        // Next frame immediately re-offers Phase-1 from host cache.
        assert!(!jit.on_frame_begin(&ram, true, false));
        assert_eq!(jit.pending_hash, hash_a);
    }

    #[test]
    fn pause_for_cooldown_recovers_deterministically_across_emulated_frames() {
        let ram = vec![0u8; 4096];
        let dirty = crate::pages::DirtyPages::new(ram.len());
        let mut jit = Vr4300Jit::new();
        jit.fn_idx = 7;
        jit.hits = 512;
        jit.jit_steps = 512 * 32; // < 64 steps/entry -> unprofitable early phase
        assert!(jit.check_profitability());

        jit.pause_for_cooldown(&dirty);
        assert_eq!(jit.fn_idx, 0);
        assert!(!jit.collecting);

        // Stays paused for PAUSE_INIT_COOLDOWN - 1 emulated frames, then re-enables profiling.
        for _ in 0..PAUSE_INIT_COOLDOWN - 1 {
            assert!(!jit.on_frame_begin(&ram, true, false));
        }
        assert!(
            jit.on_frame_begin(&ram, true, false),
            "must deterministically resume profiling after emulated-frame cooldown"
        );

        // A profitable 512-entry window resets pause_cooldown backoff.
        jit.fn_idx = 9;
        jit.attach_steps_base = 100_000;
        jit.steps_base = jit.attach_steps_base;
        jit.jit_steps = 100_000 + 512 * 188;
        jit.hits = 512;
        assert!(!jit.check_profitability());
        assert_eq!(jit.pause_cooldown, 0);
    }

    #[test]
    fn boot_escape_reprofile_is_deterministic_and_merges_surviving_plan() {
        let mut ram = vec![0u8; 8192];
        // Page 0 (0x8000_0000): loop A + indirect callee (hot_extra, direct_entry=false)
        // Page 1 (0x8000_1000): loop B (second phase)
        let loop_a: [u32; 4] = [
            (9 << 26) | (8 << 21) | (8 << 16) | 1,   // ADDIU t0, t0, 1
            (5 << 26) | (8 << 21) | 0xFFFE,          // BNE t0, zero, 0x8000_0000
            0,                                       // NOP
            0,
        ];
        for (i, w) in loop_a.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
            ram[4096 + i * 4..4096 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }

        // Verify `merge_surviving_plan` preserves unmodified blocks from `prev` without duplicates
        // and skips pages whose physical mapping changed.
        let plan_a = plan_for_test(
            &ram,
            true,
            false,
            !0x1FFF,
            vec![JitPageMeta { vpage: 0xFFFF_FFFF_8000_0000, ppage: 0, is_kuseg: false }],
            vec![0xFFFF_FFFF_8000_0000],
        );
        let mut plan_b = plan_for_test(
            &ram,
            true,
            false,
            !0x1FFF,
            vec![JitPageMeta { vpage: 0xFFFF_FFFF_8000_1000, ppage: 4096, is_kuseg: false }],
            vec![0xFFFF_FFFF_8000_1000],
        );
        merge_surviving_plan(&mut plan_b, &plan_a);
        assert_eq!(plan_b.pages.len(), 2);
        assert_eq!(plan_b.block_vpcs, vec![0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_1000]);

        // Regression (P0-2): merging a surviving KUSEG page into a KSEG0-only plan MUST set
        // `has_tlb = true` so the re-emitted module never executes unmapped KUSEG code.
        let plan_kuseg = plan_for_test(
            &ram,
            true,
            false,
            !0x1FFF,
            vec![JitPageMeta { vpage: 0x0000_0000_0010_0000, ppage: 0, is_kuseg: true }],
            vec![0x0000_0000_0010_0000],
        );
        let mut plan_kseg_only = plan_for_test(
            &ram,
            true,
            false,
            !0x1FFF,
            vec![JitPageMeta { vpage: 0xFFFF_FFFF_8000_1000, ppage: 4096, is_kuseg: false }],
            vec![0xFFFF_FFFF_8000_1000],
        );
        assert!(!plan_kseg_only.has_tlb);
        merge_surviving_plan(&mut plan_kseg_only, &plan_kuseg);
        assert!(plan_kseg_only.has_tlb, "merged KUSEG page must propagate has_tlb");
        assert!(plan_kseg_only.pages.iter().any(|p| p.is_kuseg));

        // Regression (P1-1): late TLB activation on an attached non-TLB module must trigger
        // re-profiling immediately once — even after ordinary `reprofile_attempts` are exhausted —
        // and reset `tlb_reprofile_tried` on invalidation.
        {
            let mut tlb_jit = Vr4300Jit::new();
            let d = crate::pages::DirtyPages::new(ram.len());
            let mut ic = crate::pages::ICache::new();
            tlb_jit.pending_hash = hash_plan(&ram, &plan_a);
            tlb_jit.pending_plan = Some(plan_a.clone());
            assert!(tlb_jit.attach(2, &ram, &d, &mut ic));
            assert!(!tlb_jit.active_has_tlb);
            tlb_jit.reprofile_attempts = MAX_REPROFILE_ATTEMPTS;
            assert!(!tlb_jit.on_frame_begin(&ram, true, false));
            tlb_jit.tlb_seen = true;
            assert!(
                tlb_jit.on_frame_begin(&ram, true, false),
                "first mandatory late-TLB re-profile must fire even when reprofile_attempts is exhausted"
            );
            assert!(tlb_jit.collecting);
            tlb_jit.invalidate(&d);
            assert!(!tlb_jit.tlb_reprofile_tried, "invalidate must clear tlb_reprofile_tried");
        }

        // Verify direct_entry gating in lookup_vpc + deterministic miss accumulation + boot grace.
        let mut jit = Vr4300Jit::new();
        let dirty = crate::pages::DirtyPages::new(ram.len());
        let mut icache = crate::pages::ICache::new();
        let mut gated_plan = plan_a.clone();
        gated_plan.blocks[0].direct_entry = false;
        jit.pending_hash = hash_plan(&ram, &gated_plan);
        jit.pending_plan = Some(gated_plan);
        assert!(jit.attach(1, &ram, &dirty, &mut icache));
        // Indirect-only block is in `lut.lut` for Wasm JALR/JR, but rejected by Rust `lookup_vpc`.
        assert_eq!(jit.lookup_vpc(0xFFFF_FFFF_8000_0000), None);
        assert_eq!(jit.lookup_misses.get(), 1);

        // First 48 frames are boot grace (even with >= DEAD_REPROFILE_MISSES, no re-profile yet).
        for _ in 0..48 {
            for _ in 0..100 {
                let _ = jit.lookup_vpc(0xFFFF_FFFF_8000_1000);
            }
            assert!(!jit.on_frame_begin(&ram, true, false));
        }
        // Next 25 frames with zero hits and >= DEAD_REPROFILE_MISSES trigger 1-frame re-profile.
        let mut triggered = false;
        for _ in 0..25 {
            for _ in 0..200 {
                let _ = jit.lookup_vpc(0xFFFF_FFFF_8000_1000);
            }
            if jit.on_frame_begin(&ram, true, false) {
                triggered = true;
                break;
            }
        }
        assert!(triggered, "dead boot module must deterministically trigger re-profiling");
    }

    #[test]
    fn emits_single_fpu_sqrt_cvt_to_w_and_ctc1_on_demand() {
        let mut ram = vec![0u8; 4096];
        let prog: [u32; 12] = [
            (17 << 26) | (16 << 21) | (2 << 11) | (4 << 6) | 4,  // SQRT.S f4, f2
            (17 << 26) | (16 << 21) | (4 << 16) | (2 << 11) | (6 << 6) | 3, // DIV.S f6, f2, f4
            (17 << 26) | (20 << 21) | (6 << 11) | (8 << 6) | 32, // CVT.S.W f8, f6
            (17 << 26) | (16 << 21) | (8 << 11) | (10 << 6) | 12, // ROUND.W.S f10, f8
            (17 << 26) | (16 << 21) | (8 << 11) | (10 << 6) | 13, // TRUNC.W.S f10, f8
            (17 << 26) | (16 << 21) | (8 << 11) | (10 << 6) | 14, // CEIL.W.S f10, f8
            (17 << 26) | (16 << 21) | (8 << 11) | (10 << 6) | 15, // FLOOR.W.S f10, f8
            (17 << 26) | (16 << 21) | (8 << 11) | (10 << 6) | 36, // CVT.W.S f10, f8
            (17 << 26) | (6 << 21) | (8 << 16) | (31 << 11),      // CTC1 t0, $31
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF,           // ADDIU t0, t0, -1
            (5 << 26) | (8 << 21) | 0xFFF5,                       // BNE t0, zero, 0x8000_0000
            0,
        ];
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let plan = plan_for_test(
            &ram,
            true,
            false,
            !0xFFF,
            vec![JitPageMeta { vpage: 0xFFFF_FFFF_8000_0000, ppage: 0, is_kuseg: false }],
            vec![0xFFFF_FFFF_8000_0000],
        );
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
        assert!(out.len() > 1400, "expected SQRT.S/DIV.S/CVT.S.W/TO_W_S helpers to be emitted");
    }

    #[test]
    fn pure_integer_newton_isqrt_matches_exact_sqrt_s_mantissas() {
        // Mirrors the exact 5-step Newton `isqrt` + 1-step correction emitted in `emit_fn_fpu_sqrt_s`.
        let newton_isqrt = |n: u64| -> u64 {
            let mut r = 1u64 << ((64 - n.leading_zeros()) >> 1);
            for _ in 0..5 {
                r = (r + n / r) >> 1;
            }
            if r * r > n {
                r -= 1;
            }
            if (r + 1) * (r + 1) <= n {
                r += 1;
            }
            r
        };
        // Check all edge mantissas + strided coverage across the full 24-bit mantissa space
        // for both even (n = m << 25) and odd (n = m << 26) exponents.
        let mut samples: Vec<u64> = vec![
            0x80_0000,
            0x80_0001,
            0x80_0002,
            0x90_0000,
            0xB5_04F3,
            0xB5_04F4,
            0xC0_0000,
            0xFF_FFFE,
            0xFF_FFFF,
        ];
        for k in 0..=4096u64 {
            samples.push(0x80_0000 + (k * 0x7F_FFFF) / 4096);
        }
        for &m in &samples {
            for sh in [25u32, 26u32] {
                let n = m << sh;
                let got = newton_isqrt(n);
                let exact = n.isqrt();
                assert_eq!(got, exact, "isqrt mismatch for m={m:#x} sh={sh}");
                assert!(got * got <= n && (got + 1) * (got + 1) > n);
            }
        }
    }

    #[test]
    fn selects_and_emits_inline_traps_and_cold_bail_loops() {
        let mut ram = vec![0u8; 4096];
        // Hot loop with DIVU + TEQ $a1, $zero, 7 + MFLO + cold branch to BREAK (Bail).
        let prog: [u32; 12] = [
            (0 << 26) | (4 << 21) | (5 << 16) | 27,        // 0x00: DIVU a0, a1
            (0 << 26) | (5 << 21) | (0 << 16) | (7 << 6) | 52, // 0x04: TEQ a1, zero, 7
            (0 << 26) | (2 << 11) | 18,                    // 0x08: MFLO v0
            (4 << 26) | (4 << 21) | (0 << 16) | 4,         // 0x0C: BEQ a0, zero, 0x20 (cold bail)
            0,                                             // 0x10: NOP
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF,    // 0x14: ADDIU t0, t0, -1
            (5 << 26) | (8 << 21) | 0xFFF9,                // 0x18: BNE t0, zero, 0x00
            0,                                             // 0x1C: NOP
            0x0000_000D,                                   // 0x20: BREAK (cold Bail!)
            0,                                             // 0x24: NOP
            (1 << 26) | (4 << 21) | (12 << 16) | 0,        // 0x28: TEQI a0, 0
            0,                                             // 0x2C: NOP
        ];
        for (i, w) in prog.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        // Verify TEQ and TEQI decode to inline trap tag 83.
        let teq = DecodedInsn::from_word(prog[1]);
        assert_eq!(teq.tag, 83);
        assert_eq!(teq.a, 4);
        let teqi = DecodedInsn::from_word(prog[10]);
        assert_eq!(teqi.tag, 83);
        assert_eq!(teqi.a, 4 | 0x80);

        // Profile only the hot path (cold BREAK at 0x20 has 0 samples): loop must be selected
        // and emitted into a valid Wasm module without being disqualified by the cold BREAK.
        let mut slots = [ProfPcSlot::default(); 8];
        slots[0] = ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0000, ppage: 0, hits: 500, idle_hits: 500 };
        slots[1] = ProfPcSlot { vpc: 0xFFFF_FFFF_8000_0014, ppage: 0, hits: 500, idle_hits: 500 };
        let plan = select_hot_blocks(&ram, &slots, true, false, false, false)
            .expect("hot loop with inline TEQ and cold BREAK must be selected");
        assert!(plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0000));
        assert!(!plan.block_vpcs.contains(&0xFFFF_FFFF_8000_0020));
        let mut lut = [0xFFFF_FFFFu64; LUT_SIZE];
        let mut out = Vec::new();
        assert!(emit_module_for_plan(&ram, &plan, &mut lut, &mut out));
        assert_eq!(&out[0..8], &[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);
    }

    #[test]
    fn rejects_low_coverage_plans_and_skips_repeat_unprofitable_phases() {
        // 32 pages of flat code where a tiny 3-insn loop gets only 10% of samples while
        // 90% are spread across 24 other pages (< 25% coverage gate).
        let mut ram = vec![0u8; 4096 * 32];
        let loop_words: [u32; 4] = [
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF, // ADDIU t0, t0, -1
            (5 << 26) | (8 << 21) | 0xFFFE,             // BNE t0, zero, -4
            0,                                           // NOP
            0,
        ];
        for (i, w) in loop_words.iter().enumerate() {
            ram[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        let mut jit = Vr4300Jit::new();
        assert!(jit.is_initial_profile(), "initial boot profile must allow dense sampling");
        // Drive past warmup frames (4 frames) into collecting, then sample 10% on page 0
        // and 90% across pages 1..=24 (no loops on pages 1..=24).
        for _ in 0..5 {
            let _ = jit.on_frame_begin(&ram, false, false);
        }
        for _ in 0..24 {
            jit.sample_pc(0xFFFF_FFFF_8000_0000, 0, 1, true);
        }
        for pg in 1..=24usize {
            for _ in 0..9 {
                jit.sample_pc(0xFFFF_FFFF_8000_0000 + (pg as u64) * 4096, pg * 4096, 1, true);
            }
        }
        // Complete profile window (PROFILE_FRAMES = 4) -> must reject due to < 25% coverage
        // and record the page signature without queuing a pending module.
        for _ in 0..4 {
            let _ = jit.on_frame_begin(&ram, false, false);
        }
        assert!(jit.pending_plan.is_none(), "flat < 25% coverage workload must not compile a JIT module");
        assert!(!jit.is_initial_profile(), "post-initial re-profiles must not throttle max_burst");
        assert!(!jit.rejected_pages.is_empty(), "rejected page signature must be recorded");

        // After SMC invalidation, rejected history clears and dense_profile re-enables.
        let dirty = crate::pages::DirtyPages::new(ram.len());
        jit.invalidate(&dirty);
        assert!(jit.is_initial_profile());
        assert!(jit.rejected_pages.is_empty());
        assert!(jit.rejected_hashes.is_empty());
    }
}
