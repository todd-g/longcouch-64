//! N64 emulation for native Rust and WebAssembly hosts.
//!
//! Use [`cartridge::load`] for a big-endian cartridge image or [`elf`] for
//! a static MIPS program. The cartridge path starts after IPL3 and models
//! the VR4300, address translation ([`tlb`]), floating point ([`fpu`]),
//! the signal processor ([`rsp`]), graphics ([`rdp`]) and I/O devices.
//!
//! Small diagnostics can use [`program::machine`] with synthetic input and
//! frame registers. The system, video and controller constructors expose
//! progressively more hardware for focused tests.
//!
//! Hosts supply controller values and a finite step budget. They decide
//! when to advance the machine and when to show a picture or play sound.
//! For a local rewind, save pages before stepping and keep the accepted
//! inputs. For a transfer between instances, serialize a checkpoint and
//! carry the frame number and input history separately.
//!
//! Unsupported operations can halt with a [`Fault`]. A successful step
//! establishes an emulated boundary, not hardware accuracy.
//! The instruction counter and device timers provide deterministic
//! ordering. They do not model every cycle of physical hardware.

pub mod ai;
pub mod arith;
pub mod asm;
pub mod cartridge;
mod checkpoint;
pub use checkpoint::{
    CHECKPOINT_CAPACITY, CHECKPOINT_SIZE, CHECKPOINT_SIZE_V1, CONTROLLER_CHECKPOINT_SIZE,
    FLOAT_CHECKPOINT_SIZE, SYSTEM_CHECKPOINT_SIZE, VIDEO_CHECKPOINT_SIZE,
};
pub mod cop0;
pub mod elf;
pub mod ffi;
pub mod flashram;
pub mod fp32;
pub mod fpu;
mod idle;
mod memory_digest;
mod pace;
mod pages;
pub use pages::{PageDigest, PageSnapshot};
pub mod joypad;
pub mod pattern;
pub mod profile;
pub use profile::FrameProfile;
mod rsp_jit;
pub mod vr4300_jit;
pub mod program;
pub mod rdp;
pub mod reference;
pub mod rsp;
pub mod si;
pub mod timer;
pub mod tlb;
pub mod vi;
use cop0::{Cop0, SysOp};
use vi::{Picture, Tick, Unsupported, ViState, Video};

/// Default bytes of RAM, mapped at physical address 0.
pub const RAM_SIZE: usize = 64 * 1024;
/// Opt-in RDRAM capacities for freestanding ELF programs.
pub const RDRAM_SIZE: usize = 4 * 1024 * 1024;
pub const EXPANDED_RDRAM_SIZE: usize = 8 * 1024 * 1024;

/// Overflow-safe check that `[phys, phys + size)` lies within `[0, ram_len)`
/// on both 32-bit (wasm32) and 64-bit targets.
#[inline(always)]
pub(crate) fn in_ram(phys: usize, size: usize, ram_len: usize) -> bool {
    size <= ram_len && phys <= ram_len - size
}
/// Physical address of the synthetic pad latch (read-only word). Not N64 hardware.
pub const PAD_ADDR: u32 = 0x1FF0_0000;
/// Physical address of the synthetic frame-done register (any word store ends the frame).
pub const FRAME_DONE_ADDR: u32 = 0x1FF0_0004;
/// Snapshot layout version; bump when `Cpu` or `Machine` state changes.
/// Version 2 added HI and LO. Version 1 checkpoints still restore (HI = LO = 0).
pub const SNAPSHOT_FORMAT: u32 = 2;
/// Snapshot layout of machines with system control: version 2 plus COP0 state.
pub const SYSTEM_SNAPSHOT_FORMAT: u32 = 3;
/// Snapshot layout of video machines: version 3 plus MI/VI state.
pub const VIDEO_SNAPSHOT_FORMAT: u32 = 4;
/// Version 4 plus SI controller transfer state.
pub const CONTROLLER_SNAPSHOT_FORMAT: u32 = 5;
pub const FLOAT_SNAPSHOT_FORMAT: u32 = 6;
/// Version 6 with a full 4 or 8 MiB RAM payload.
pub const RDRAM_SNAPSHOT_FORMAT: u32 = 7;
/// Cartridge machines: RAM, CPU, COP0, VI, SI, COP1, cartridge and PI/DP state (with a DPC_END
/// held by FREEZE), RSP, AI, TLB and the RDP with TMEM and hidden RDRAM bits (LLP 0006 D3).
pub const CART_SNAPSHOT_FORMAT: u32 = 14;

/// One controller sample. `buttons` uses bit 15 for A; the stick is signed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pad {
    pub buttons: u16,
    pub x: i8,
    pub y: i8,
}

impl Pad {
    pub const A: u16 = 0x8000;
    pub fn word(self) -> u32 {
        (self.buttons as u32) << 16 | (self.x as u8 as u32) << 8 | self.y as u8 as u32
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cpu {
    pub gpr: [u64; 32],
    /// Address of the instruction about to execute.
    pub pc: u64,
    /// Address that executes after it; differs from `pc + 4` while a branch's delay slot is pending.
    pub next_pc: u64,
    /// Executed instructions, including one that raises an exception.
    /// Entering an interrupt executes nothing and leaves it unchanged.
    pub steps: u64,
    /// Multiply/divide results. Written whole when the instruction retires.
    pub hi: u64,
    pub lo: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Unimplemented {
        pc: u64,
        word: u32,
    },
    Unmapped {
        pc: u64,
        addr: u64,
    },
    Unaligned {
        pc: u64,
        addr: u64,
    },
    /// ADD, ADDI, SUB, DADD, DADDI or DSUB overflowed on a machine without
    /// system control. Hardware would take an integer overflow exception;
    /// without COP0 the machine halts instead, before the destination changes.
    Overflow {
        pc: u64,
    },
    /// The frame did not signal completion within its step budget.
    Budget {
        steps: u64,
    },
    /// The RSP halted on an unsupported instruction, DMA error, or DPC fault.
    Rsp {
        pc: u64,
        fault: rsp::RspFault,
    },
    /// An earlier fault stopped the machine; restore a snapshot to continue.
    Halted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreError {
    Size(usize),
    Magic,
    Checksum,
    ZeroRegister,
    Format(u32),
    Program(u64),
    /// COP0 state with bits this core never sets or refuses to model.
    Cop0,
}

/// State needed to resume execution. Restore clears transient halt and completion flags.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot<R = Vec<u8>> {
    pub format: u32,
    pub program: u64,
    cpu: Cpu,
    ram: R,
    pad: u32,
    system: Option<Cop0>,
    video: Option<ViState>,
    cart_state: Option<cartridge::CartState>,
    rsp: Option<Box<rsp::Rsp>>,
    fpu: Option<Box<fpu::Fpu>>,
    audio: Option<ai::AiState>,
    tlb: Option<Box<tlb::Tlb>>,
    rdp: Option<Box<rdp::RdpState>>,
    flash: Option<Box<flashram::FlashRam>>,
    serial: Option<si::Serial>,
    fpr: Option<Box<[u32; 32]>>,
}

/// Return codes for [`Machine::rdp_step_chunk`].
pub const RDP_CHUNK_DONE: i32 = 0;
pub const RDP_CHUNK_PUSH: i32 = 1;
pub const RDP_CHUNK_SYNC: i32 = 2;
pub const RDP_CHUNK_FAULT: i32 = -1;

/// Transient frame-stepper state used by the yielding parallel-RDP frame loop.
/// Never serialized into snapshots or checkpoints.
#[derive(Default)]
struct ParallelFrameState {
    in_frame: bool,
    fold_idle: bool,
    budget: u64,
    start_steps: u64,
    calls: u64,
    skip_idle_pc: u64,
    pending_clock_devices: Option<u64>,
    last_retired: u64,
    rsp_jit_buf: Vec<u8>,
}

pub struct Machine {
    cartridge: Option<Box<cartridge::Cartridge>>,
    cpu: Cpu,
    ram: Vec<u8>,
    dirty: pages::DirtyPages,
    icache: pages::ICache,
    pad: u32,
    frame_done: bool,
    program: u64,
    fault: Option<Fault>,
    rsp_fault: Option<rsp::RspFault>,
    system: Option<Cop0>,
    /// MI and VI, on machines made with [`Machine::new_video`] (always with `system`).
    video: Option<Video>,
    serial: Option<si::Serial>,
    fpr: Option<Box<[u32; 32]>>,
    profile: FrameProfile,
    profiling: bool,
    /// Hot mirror of `cart.rdp_queue.active` and its bounding `[guard_lo, guard_hi)` span,
    /// kept in `Machine`'s primary cache line so `load_fast`/`store_fast` do zero pointer chases.
    rdp_guard_active: bool,
    rdp_guard_lo: usize,
    rdp_guard_hi: usize,
    /// Transient cache of a verified `b .; nop` or `j .; nop` idle spin loop.
    /// Automatically invalidated whenever `dirty.code_epoch()` or `tlb.cache_gen()` advances.
    pub(crate) trivial_spin_pc: u64,
    pub(crate) trivial_spin_phys: usize,
    pub(crate) trivial_spin_epoch: u32,
    pub(crate) trivial_spin_tlb_gen: u32,
    par_frame: ParallelFrameState,
    cpu_jit_active: bool,
    cpu_jit_collecting: bool,
    cpu_jit: Box<vr4300_jit::Vr4300Jit>,
    rsp_snap: Box<rsp::RspQuietSnap>,
    rsp_pace: Box<pace::RspPace>,
    burst_slow: BurstSlowCtx,
}

/// Transient cold-store & in-burst non-quiet RSP context populated once per
/// `ram_burst` call so all cold paths share a single scalar pointer with zero
/// Wasm shadow-stack frame in `ram_burst`.
struct BurstSlowCtx {
    dirty: *const pages::DirtyPages,
    ic_p2s: *mut [u16; pages::MAX_CODE_PAGES],
    ic_s2p: *mut [u16; pages::ICACHE_SLOTS],
    ic_next: *mut usize,
    ic_pages: *mut [[u64; 1024]; pages::ICACHE_SLOTS],
    ic_v2s_vpage: *mut [u64; pages::PC_V2S_SLOTS],
    ic_v2s_pp_slot: *mut [u64; pages::PC_V2S_SLOTS],
    ic_v2s_gen: *mut u64,
    safe_map: *mut u8,
    ram_ptr: *mut u8,
    ram_len: usize,
    wlen: usize,
    wmask: usize,
    kseg_mask: u64,
    tlb_gen: u64,
    pc_vpage: u64,
    pc_ppage: usize,
    hi: u64,
    lo: u64,
    skip_idle_pc: u64,
    uncached_raw: u64,
    slow_arg0: u64,
    slow_arg1: u64,
    slow_aux: u32,
    fpu_fr: bool,
    can_enter_jit: bool,
    ai_lo: usize,
    ai_len: usize,
    ai_pg_lo: usize,
    ai_pg_cnt: usize,
    rdp_c_lo: usize,
    rdp_c_len: usize,
    rdp_z_lo: usize,
    rdp_z_len: usize,
    cart_ptr: *mut cartridge::Cartridge,
    video_ptr: *mut Video,
    sys_ptr: *mut cop0::Cop0,
    profile_ptr: *mut FrameProfile,
    rsp_snap: *mut rsp::RspQuietSnap,
    base_steps: u64,
    profiling: bool,
    stop_on_back: bool,
    rsp_mode: u8,
    rsp_chunk_start: u32,
    rsp_chunk_end: u32,
    rsp_instrs: u32,
    rsp_fault_out: Option<(u64, rsp::RspFault)>,
}

impl Default for BurstSlowCtx {
    fn default() -> Self {
        Self {
            dirty: core::ptr::null(),
            ic_p2s: core::ptr::null_mut(),
            ic_s2p: core::ptr::null_mut(),
            ic_next: core::ptr::null_mut(),
            ic_pages: core::ptr::null_mut(),
            ic_v2s_vpage: core::ptr::null_mut(),
            ic_v2s_pp_slot: core::ptr::null_mut(),
            ic_v2s_gen: core::ptr::null_mut(),
            safe_map: core::ptr::null_mut(),
            ram_ptr: core::ptr::null_mut(),
            ram_len: 0,
            wlen: 0,
            wmask: 0,
            kseg_mask: 0,
            tlb_gen: 0,
            pc_vpage: u64::MAX,
            pc_ppage: 0,
            hi: 0,
            lo: 0,
            skip_idle_pc: u64::MAX,
            uncached_raw: 0,
            slow_arg0: 0,
            slow_arg1: 0,
            slow_aux: 0,
            fpu_fr: false,
            can_enter_jit: false,
            ai_lo: 0,
            ai_len: 0,
            ai_pg_lo: 0,
            ai_pg_cnt: 0,
            rdp_c_lo: 0,
            rdp_c_len: 0,
            rdp_z_lo: 0,
            rdp_z_len: 0,
            cart_ptr: core::ptr::null_mut(),
            video_ptr: core::ptr::null_mut(),
            sys_ptr: core::ptr::null_mut(),
            profile_ptr: core::ptr::null_mut(),
            rsp_snap: core::ptr::null_mut(),
            base_steps: 0,
            profiling: false,
            stop_on_back: false,
            rsp_mode: 0,
            rsp_chunk_start: 0,
            rsp_chunk_end: 0,
            rsp_instrs: 0,
            rsp_fault_out: None,
        }
    }
}

/// Why an instruction did not complete: a diagnostic halt, or (system
/// machines only) an architectural exception with its Cause code.
enum Trap {
    Fault(Fault),
    Exception(u32),
    TlbRefill(u32),
    /// Active parallel RDP batch owns the RDRAM range this instruction accesses;
    /// yield to host JS to sync workers, then re-execute the instruction unchanged.
    RdpSyncBarrier,
}

impl From<Fault> for Trap {
    fn from(f: Fault) -> Trap {
        Trap::Fault(f)
    }
}

/// Out-of-line `MFC0` helper for `ram_burst` tag 76 (`c == 0`).
/// Returns `u64::MAX` on bail, otherwise the zero-extended 32-bit register value (`<= u32::MAX`).
/// @ref LLP 0002#d2 [implements]
#[cold]
#[inline(never)]
fn ram_burst_cop0_mfc0(ctx_ptr: *mut BurstSlowCtx, b: usize, done: u32) -> u64 {
    let ctx = unsafe { &*ctx_ptr };
    if ctx.sys_ptr.is_null() || ctx.cart_ptr.is_null() {
        return u64::MAX;
    }
    let sys = unsafe { &*ctx.sys_ptr };
    let v = match b {
        4 => unsafe { (*ctx.cart_ptr).tlb.context as u32 },
        9 => sys.count.wrapping_add(done),
        11 => sys.compare,
        12 => sys.status,
        13 => sys.cause,
        _ => sys.epc as u32,
    };
    u64::from(v)
}

/// Out-of-line `MTC0` / `TLBWR` / `ERET` helper for `ram_burst` tag 76 (`c != 0`).
/// Takes `val` by value so `gpr` never escapes to an out-of-line callee.
/// Returns `0` (bail), `1` (ok sequential / selective TLBWR), `2` (TLBWR with full flush),
/// or a non-zero 4-byte-aligned `ERET` target.
#[cold]
#[inline(never)]
fn ram_burst_cop0_mut(
    ctx_ptr: *mut BurstSlowCtx,
    val: u64,
    b: usize,
    c: usize,
    done: u32,
    in_delay: bool,
) -> u64 {
    let ctx = unsafe { &*ctx_ptr };
    if ctx.sys_ptr.is_null() || ctx.cart_ptr.is_null() {
        return 0;
    }
    let sys = unsafe { &mut *ctx.sys_ptr };
    let tlb = unsafe { &mut (*ctx.cart_ptr).tlb };
    if c == 1 {
        // MTC0 ENTRY_LO0/ENTRY_LO1/PAGE_MASK/STATUS/EPC
        match b {
            2 => tlb.entry_lo0 = val & tlb::ENTRY_LO_MASK,
            3 => tlb.entry_lo1 = val & tlb::ENTRY_LO_MASK,
            5 => tlb.page_mask = (val as u32) & tlb::PAGE_MASK_BITS,
            14 => sys.epc = sext32(val),
            _ => {
                // MTC0 STATUS (non-interrupting, CU1/FR-preserving fast path)
                let v = val as u32;
                if (v & (cop0::KSU | cop0::RE)) != 0 {
                    return 0;
                }
                let ns = v & cop0::STATUS_WRITABLE;
                if ((ns ^ sys.status) & (cop0::CU1 | cop0::FR)) != 0
                    || ns == cop0::STATUS_RESET
                    || ((ns & (cop0::IE | cop0::EXL | cop0::ERL)) == cop0::IE
                        && (sys.cause & ns & 0xFF00) != 0)
                {
                    return 0;
                }
                sys.status = ns;
            }
        }
        1
    } else if c == 2 {
        // TLBWR (in-burst TLB refill handler fast path, safe in both KSEG0 and TLB bursts).
        if let Some(ev) = tlb.tlbwr_selective(ctx.base_steps.wrapping_add(u64::from(done))) {
            if !ctx.ic_v2s_vpage.is_null() {
                pages::ICache::evict_v2s_pages(unsafe { &mut *ctx.ic_v2s_vpage }, ev);
            }
            1
        } else {
            2
        }
    } else {
        // ERET (EXL -> EPC fast path when no interrupt becomes pending)
        let target = sys.epc;
        if in_delay
            || (sys.status & cop0::ERL) != 0
            || target == 0
            || (target & 3) != 0
        {
            return 0;
        }
        let ns = sys.status & !cop0::EXL;
        if (ns & cop0::IE) != 0 && (sys.cause & ns & 0xFF00) != 0 {
            return 0;
        }
        sys.status = ns;
        tlb.ll_bit = false;
        target
    }
}

#[inline(never)]
fn ram_burst_can_step_nonquiet(ctx: &BurstSlowCtx, rdp_guard: bool) -> bool {
    if ctx.cart_ptr.is_null() || ctx.video_ptr.is_null() || ctx.sys_ptr.is_null() {
        return false;
    }
    let cart = unsafe { &*ctx.cart_ptr };
    if cart.rsp.single_step() || cart.rsp_starts_timed_draw() {
        return false;
    }
    if cart.rsp.dma_remaining() == 1 {
        if cart.rsp.dma_writes_imem() {
            return false;
        }
        if let Some((da, dl)) = cart.rsp.dma_dram_range(ctx.ram_len) {
            if rdp_guard
                && ((ctx.rdp_c_len != 0
                    && da < ctx.rdp_c_lo + ctx.rdp_c_len
                    && ctx.rdp_c_lo < da + dl)
                    || (ctx.rdp_z_len != 0
                        && da < ctx.rdp_z_lo + ctx.rdp_z_len
                        && ctx.rdp_z_lo < da + dl))
            {
                return false;
            }
            if ctx.ai_len != 0 && da < ctx.ai_lo + ctx.ai_len && ctx.ai_lo < da + dl {
                return false;
            }
        }
    }
    true
}

#[inline(always)]
fn ram_burst_landing_ok(ctx: &BurstSlowCtx, da: usize, dl: usize) -> bool {
    if (ctx.rdp_c_len != 0 && da < ctx.rdp_c_lo + ctx.rdp_c_len && ctx.rdp_c_lo < da + dl)
        || (ctx.rdp_z_len != 0 && da < ctx.rdp_z_lo + ctx.rdp_z_len && ctx.rdp_z_lo < da + dl)
    {
        return false;
    }
    if ctx.ai_len != 0 && da < ctx.ai_lo + ctx.ai_len && ctx.ai_lo < da + dl {
        return false;
    }
    true
}

#[inline(never)]
fn ram_burst_rsp_lead(
    ctx: &mut BurstSlowCtx,
    cache: &rsp::ImemCache,
    cap: u32,
    safe: u32,
) -> u32 {
    // Skip speculative lead at `ram_burst` entry (`rsp_chunk_start == 0`): short bursts
    // that bail immediately on MMIO, TLB miss, idle-loop back-branch, or JIT trap pay zero
    // snapshot/rollback cost on the first CPU-first chunk, then open ahead windows mid-burst.
    if ctx.rsp_chunk_start == 0 {
        return 0;
    }
    let cart = unsafe { &mut *ctx.cart_ptr };
    let rsp = &mut *cart.rsp;
    if !rsp.can_start_ahead_tick(ctx.ram_len, cache, |da, dl| {
        ram_burst_landing_ok(ctx, da, dl)
    }) {
        return 0;
    }
    let eff_cap = cap.min(u32::from(rsp.lead_cap(cache)));
    let dma_rem = rsp.dma_remaining();
    let static_avail = if dma_rem > 1 {
        safe.min(dma_rem - 1)
    } else if dma_rem == 1 {
        0
    } else {
        safe
    };
    if eff_cap <= static_avail || (static_avail > 0 && eff_cap < 24) {
        return 0;
    }
    if rsp.check_ahead_skip(cache) {
        return 0;
    }
    let snap = unsafe { &mut *ctx.rsp_snap };
    rsp.save_quiet_snap(snap);
    rsp.save_burst_ahead_meta();
    let ram = unsafe { core::slice::from_raw_parts(ctx.ram_ptr, ctx.ram_len) };
    let prev_n = rsp.pace_guard_n as usize;
    let run = rsp.run_ahead(eff_cap, ram, cache, |da, dl| {
        ram_burst_landing_ok(ctx, da, dl)
    });
    let new_n = rsp.pace_guard_n as usize;
    if new_n > prev_n {
        for &(lo, len) in &rsp.pace_guards[prev_n..new_n] {
            pace::zero_safe_store_map_range(ctx.safe_map, lo as usize, len as usize);
        }
    }
    if run.ticks == 0 {
        rsp.clear_pace_guards();
        return 0;
    }
    rsp.burst_ahead.landings = run.landings;
    if run.landings == 0 && run.ticks < 32 && run.ticks <= static_avail.saturating_add(12) {
        rsp.note_short_ahead(cache, snap.pc());
    }
    ctx.rsp_mode = if run.stop == rsp::AheadStop::Barrier { 3 } else { 2 };
    unsafe { (*ctx.profile_ptr).rsp_pace_windows += 1 };
    run.ticks
}

#[inline(never)]
fn ram_burst_plan_next(
    ctx: &mut BurstSlowCtx,
    cache: &rsp::ImemCache,
    rdp_guard: bool,
    done: u32,
    max_steps: u32,
    safe: u32,
    dma_rem: u32,
) -> u32 {
    let rem_b = max_steps - done;
    let dma_cap = if dma_rem > 1 {
        rem_b.min(dma_rem - 1)
    } else if dma_rem == 1 {
        0
    } else {
        rem_b
    };
    let static_avail = safe.min(dma_cap);
    // Large static bound (>= 96) or covers the entire remaining burst: CPU-first, zero snapshot.
    if static_avail >= 96 || (static_avail > 0 && static_avail == rem_b) {
        ctx.rsp_chunk_end = done + static_avail;
        return ctx.rsp_chunk_end;
    }
    // Try an RSP-ahead window across Q, A (idle DMA start), and B (guarded DMEM ToRsp landing).
    if safe < 96 || dma_cap < 96 {
        let ran = ram_burst_rsp_lead(ctx, cache, rem_b.min(768), safe);
        if ran > 0 {
            ctx.rsp_chunk_end = done + ran;
            return ctx.rsp_chunk_end;
        }
    }
    if static_avail > 0 {
        ctx.rsp_chunk_end = done + static_avail;
        return ctx.rsp_chunk_end;
    }
    if ram_burst_can_step_nonquiet(ctx, rdp_guard) {
        ctx.rsp_mode = 1;
        ctx.rsp_chunk_end = done + 1;
        return ctx.rsp_chunk_end;
    }
    0
}

/// Out-of-line RSP chunk-boundary orchestration for `ram_burst<_, _, true, _>`.
/// Runs at each RSP chunk boundary (1 instruction in non-quiet mode, up to 768 in
/// RSP-ahead windows, or up to `SAFE_CAP` = 4096 in ordinary quiet chunks), keeping
/// all `RSP_CHUNKED` monomorphizations compact without adding a shadow-stack frame to `ram_burst`.
/// Returns the next `rsp_chunk_end` (> 0) to continue, or 0 to break out of the burst.
/// @ref LLP 0002#d2 [implements]
#[inline(never)]
fn ram_burst_rsp_chunk_step(
    ctx: &mut BurstSlowCtx,
    cache: &rsp::ImemCache,
    rdp_guard: bool,
    done: u32,
    max_steps: u32,
    prev_pc: u64,
    stop_outer: bool,
) -> u32 {
    let profile = unsafe { &mut *ctx.profile_ptr };
    profile.rsp_chunk_steps += 1;
    profile.rsp_chunk_instrs += u64::from(done - ctx.rsp_chunk_start);
    if ctx.rsp_mode == 2 || ctx.rsp_mode == 3 {
        let was_barrier = ctx.rsp_mode == 3;
        ctx.rsp_mode = 0;
        let chunk_done = done - ctx.rsp_chunk_start;
        if done == ctx.rsp_chunk_end {
            let (safe, dma_rem) = {
                let rsp = unsafe { &mut *(*ctx.cart_ptr).rsp };
                let landings = rsp.burst_ahead.landings;
                rsp.burst_ahead.landings = 0;
                rsp.clear_pace_guards();
                rsp.note_ahead_commit(cache);
                profile.sp_dmas += u64::from(landings);
                ctx.rsp_instrs += chunk_done;
                ctx.rsp_chunk_start = done;
                if stop_outer || done >= max_steps {
                    return 0;
                }
                (u32::from(rsp.safe_steps_with(cache)), rsp.dma_remaining())
            };
            return ram_burst_plan_next(ctx, cache, rdp_guard, done, max_steps, safe, dma_rem);
        } else if ctx.can_enter_jit {
            // Defer rollback/A4 handoff to the chunked burst wrapper where `self.cpu.pc`
            // and `self.rsp_pace` are in scope (without touching `ram_burst` body).
            ctx.rsp_mode = if was_barrier { 5 } else { 4 };
            return 0;
        } else {
            let replayed_landings = ram_burst_rsp_rollback(ctx, cache, chunk_done);
            ctx.rsp_instrs += chunk_done;
            profile.sp_dmas += u64::from(replayed_landings);
            profile.rsp_pace_aborts += 1;
            profile.rsp_pace_replayed += u64::from(chunk_done);
            return 0;
        }
    }
    if ctx.rsp_mode == 1 {
        ctx.rsp_mode = 0;
        if done == ctx.rsp_chunk_start {
            return 0;
        }
        let rc = ram_burst_step_rsp_nonquiet(ctx, prev_pc, rdp_guard, cache);
        if rc == 0 {
            return 0;
        }
        if rc == 1 {
            ctx.rsp_chunk_start = done;
        }
        let debt = done - ctx.rsp_chunk_start;
        if !stop_outer && done < max_steps {
            let (safe, dma_rem) = {
                let rsp = unsafe { &*(*ctx.cart_ptr).rsp };
                (u32::from(rsp.safe_steps_with(cache)), rsp.dma_remaining())
            };
            if debt == 0 {
                return ram_burst_plan_next(ctx, cache, rdp_guard, done, max_steps, safe, dma_rem);
            }
            let cap = if dma_rem > 1 {
                safe.min(dma_rem - 1)
            } else if dma_rem == 1 {
                0
            } else {
                safe
            };
            if cap >= 96 && cap > debt {
                ctx.rsp_chunk_end = max_steps.min(ctx.rsp_chunk_start.saturating_add(cap));
                return ctx.rsp_chunk_end;
            }
            let (safe2, dma_rem2) = {
                let rsp = unsafe { &mut *(*ctx.cart_ptr).rsp };
                rsp.run_quiet_unchecked_with_cache(u64::from(debt), cache);
                ctx.rsp_instrs += debt;
                ctx.rsp_chunk_start = done;
                (u32::from(rsp.safe_steps_with(cache)), rsp.dma_remaining())
            };
            return ram_burst_plan_next(ctx, cache, rdp_guard, done, max_steps, safe2, dma_rem2);
        }
        if debt > 0 {
            let rsp = unsafe { &mut *(*ctx.cart_ptr).rsp };
            rsp.run_quiet_unchecked_with_cache(u64::from(debt), cache);
            ctx.rsp_instrs += debt;
        }
        return 0;
    }
    let chunk_done = done - ctx.rsp_chunk_start;
    let may_continue = !stop_outer && done == ctx.rsp_chunk_end && done < max_steps;
    if may_continue && chunk_done > 0 {
        let (debt, safe, dma_rem) = {
            let rsp = unsafe { &mut *(*ctx.cart_ptr).rsp };
            let ran = rsp.run_quiet_jit_prefer(u64::from(chunk_done), cache) as u32;
            rsp.advance_dma_countdown(ran);
            ctx.rsp_instrs += ran;
            ctx.rsp_chunk_start += ran;
            let debt = done - ctx.rsp_chunk_start;
            (debt, u32::from(rsp.safe_steps_with(cache)), rsp.dma_remaining())
        };
        if debt == 0 {
            return ram_burst_plan_next(ctx, cache, rdp_guard, done, max_steps, safe, dma_rem);
        }
        let cap = if dma_rem > 1 {
            safe.min(dma_rem - 1)
        } else if dma_rem == 1 {
            0
        } else {
            safe
        };
        if cap >= 96 && cap > debt {
            ctx.rsp_chunk_end = max_steps.min(ctx.rsp_chunk_start.saturating_add(cap));
            return ctx.rsp_chunk_end;
        }
        let (safe2, dma_rem2) = {
            let rsp = unsafe { &mut *(*ctx.cart_ptr).rsp };
            rsp.run_quiet_unchecked_with_cache(u64::from(debt), cache);
            rsp.advance_dma_countdown(debt);
            ctx.rsp_instrs += debt;
            ctx.rsp_chunk_start = done;
            (u32::from(rsp.safe_steps_with(cache)), rsp.dma_remaining())
        };
        return ram_burst_plan_next(ctx, cache, rdp_guard, done, max_steps, safe2, dma_rem2);
    }
    if chunk_done > 0 {
        let rsp = unsafe { &mut *(*ctx.cart_ptr).rsp };
        rsp.run_quiet_unchecked_with_cache(u64::from(chunk_done), cache);
        rsp.advance_dma_countdown(chunk_done);
        ctx.rsp_instrs += chunk_done;
        ctx.rsp_chunk_start = done;
    }
    if stop_outer || done < ctx.rsp_chunk_end || done >= max_steps {
        return 0;
    }
    let (safe, dma_rem) = {
        let rsp = unsafe { &*(*ctx.cart_ptr).rsp };
        (u32::from(rsp.safe_steps_with(cache)), rsp.dma_remaining())
    };
    ram_burst_plan_next(ctx, cache, rdp_guard, done, max_steps, safe, dma_rem)
}

#[cold]
#[inline(never)]
fn ram_burst_rsp_rollback(ctx: &mut BurstSlowCtx, cache: &rsp::ImemCache, actual_steps: u32) -> u32 {
    let cart = unsafe { &mut *ctx.cart_ptr };
    let snap = unsafe { &*ctx.rsp_snap };
    let ram = unsafe { core::slice::from_raw_parts(ctx.ram_ptr, ctx.ram_len) };
    cart.rsp.rollback_burst_ahead(actual_steps, ram, cache, snap)
}

/// Returns:
/// - `0`: tick retired (or fault recorded), exit `ram_burst`
/// - `1`: tick retired, continue `ram_burst` (`rsp_chunk_start = done`)
/// - `2`: single-row DMEM DMA completed cleanly, quiet RSP tick deferred (`debt = 1`) so it
///        coalesces into the next RSP JIT chunk without stepping off-leader!
#[inline(never)]
fn ram_burst_step_rsp_nonquiet(
    ctx: &mut BurstSlowCtx,
    prev_pc: u64,
    rdp_guard: bool,
    cache: &rsp::ImemCache,
) -> u32 {
    let cart = unsafe { &mut *ctx.cart_ptr };
    let dirty = unsafe { &*ctx.dirty };
    let profile = unsafe { &mut *ctx.profile_ptr };
    let ram = unsafe { core::slice::from_raw_parts_mut(ctx.ram_ptr, ctx.ram_len) };
    match cart.rsp.classify_nonquiet(ctx.ram_len, cache) {
        0 => profile.rsp_class_a += 1,
        1 => profile.rsp_class_b += 1,
        2 => profile.rsp_todram += 1,
        3 => profile.rsp_dpc_end += 1,
        _ => profile.rsp_other_c += 1,
    }
    let pre_epoch = dirty.code_epoch();
    if !ctx.profiling {
        let fast = cart.rsp.tick_nonquiet_fast(ram, dirty, cache);
        if fast == 1 {
            profile.rsp_steps += 1;
            return 1;
        }
        if fast >= 2 {
            profile.sp_dmas += 1;
            if fast == 3 && dirty.code_epoch() != pre_epoch {
                cart.rsp.run_quiet_unchecked_with_cache(1, cache);
                profile.rsp_steps += 1;
                return 0;
            }
            return 2;
        }
        if let Some(res) = cart.tick_rsp_dpc_fast(
            ram,
            dirty,
            &mut unsafe { &mut *ctx.video_ptr }.state,
            profile,
            prev_pc,
            cache,
            rdp_guard,
        ) {
            return match res {
                Err(rf) => {
                    ctx.rsp_fault_out = Some((prev_pc, rf));
                    0
                }
                Ok(mi_changed) => {
                    // Always refresh cached RSP DPC registers before any early exit so
                    // subsequent quiet RSP bursts (`MFC0 c8..c11`) never read stale values.
                    cart.sync_rsp_dpc_regs();
                    if mi_changed {
                        let v = unsafe { &mut *ctx.video_ptr };
                        let sys = unsafe { &mut *ctx.sys_ptr };
                        drive_ip2(v, sys);
                        if sys.interrupt_pending() {
                            return 0;
                        }
                    }
                    if cart.rdp_queue.active != rdp_guard
                        || cart.rdp_queue.need_sync
                        || cart.rdp_queue.want_push
                        || dirty.code_epoch() != pre_epoch
                        || (rdp_guard
                            && (cart.rdp_queue.guard_c_lo != ctx.rdp_c_lo
                                || cart.rdp_queue.guard_c_len != ctx.rdp_c_len
                                || cart.rdp_queue.guard_z_lo != ctx.rdp_z_lo
                                || cart.rdp_queue.guard_z_len != ctx.rdp_z_len))
                    {
                        return 0;
                    }
                    1
                }
            };
        }
    }
    let v = unsafe { &mut *ctx.video_ptr };
    let sys = unsafe { &mut *ctx.sys_ptr };
    let dma_landing = cart.rsp.dma_remaining() == 1;
    let suppress = dma_landing && (!rdp_guard || !cart.rdp_queue.gpu_mode);
    if suppress {
        cart.rdp_queue.no_new_batch = true;
    }
    let tick_res = cart.tick_rsp_only(
        ram,
        dirty,
        &mut v.state,
        profile,
        ctx.profiling,
        prev_pc,
    );
    if suppress {
        cart.rdp_queue.no_new_batch = false;
    }
    match tick_res {
        Err(rf) => {
            ctx.rsp_fault_out = Some((prev_pc, rf));
            0
        }
        Ok(mi_changed) => {
            // Always refresh cached RSP DPC registers before any early exit so
            // subsequent quiet RSP bursts (`MFC0 c8..c11`) never read stale values.
            cart.sync_rsp_dpc_regs();
            if mi_changed {
                drive_ip2(v, sys);
                if sys.interrupt_pending() {
                    return 0;
                }
            }
            if cart.rdp_queue.active != rdp_guard
                || cart.rdp_queue.need_sync
                || cart.rdp_queue.want_push
                || !cart.rsp.is_active()
                || cart.rsp.halted()
                || cart.rsp.single_step()
                || dirty.code_epoch() != pre_epoch
                || (rdp_guard
                    && (cart.rdp_queue.guard_c_lo != ctx.rdp_c_lo
                        || cart.rdp_queue.guard_c_len != ctx.rdp_c_len
                        || cart.rdp_queue.guard_z_lo != ctx.rdp_z_lo
                        || cart.rdp_queue.guard_z_len != ctx.rdp_z_len))
            {
                return 0;
            }
            1
        }
    }
}

#[cold]
#[inline(never)]
fn ram_burst_store_slow(ctx_ptr: *mut BurstSlowCtx, p: usize, val: u64, size_tag: u32) -> bool {
    let ctx = unsafe { &*ctx_ptr };
    if p.wrapping_sub(ctx.ai_lo) < ctx.ai_len {
        return false;
    }
    if (ctx.rdp_c_len != 0 && p.wrapping_sub(ctx.rdp_c_lo) < ctx.rdp_c_len)
        || (ctx.rdp_z_len != 0 && p.wrapping_sub(ctx.rdp_z_lo) < ctx.rdp_z_len)
    {
        return false;
    }
    if !ctx.cart_ptr.is_null() && unsafe { (*ctx.cart_ptr).rsp.pace_guard_hits(p) } {
        return false;
    }
    let words = match size_tag {
        0 => {
            unsafe { *ctx.ram_ptr.add(p) = val as u8 };
            1
        }
        1 => {
            unsafe { *(ctx.ram_ptr.add(p) as *mut [u8; 2]) = (val as u16).to_be_bytes() };
            1
        }
        2 => {
            unsafe { *(ctx.ram_ptr.add(p) as *mut [u8; 4]) = (val as u32).to_be_bytes() };
            1
        }
        _ => {
            unsafe { *(ctx.ram_ptr.add(p) as *mut [u8; 8]) = val.to_be_bytes() };
            2
        }
    };
    let pg = p >> 12;
    let dirty = unsafe { &*ctx.dirty };
    let (not_code_clean, _) = dirty.mark_store_if_not_code(p, words);
    if not_code_clean {
        let pp = pg << 12;
        if !dirty.is_jit_watched(pg)
            && pg < vr4300_jit::SAFE_MAP_PAGES
            && pg.wrapping_sub(ctx.ai_pg_lo) >= ctx.ai_pg_cnt
            && (ctx.rdp_c_len == 0 || pp >= ctx.rdp_c_lo + ctx.rdp_c_len || ctx.rdp_c_lo >= pp + 4096)
            && (ctx.rdp_z_len == 0 || pp >= ctx.rdp_z_lo + ctx.rdp_z_len || ctx.rdp_z_lo >= pp + 4096)
            && (ctx.cart_ptr.is_null()
                || !unsafe { (*ctx.cart_ptr).rsp.pace_guard_overlaps_page(pg) })
        {
            unsafe {
                core::ptr::write_bytes(
                    ctx.safe_map.add(pg * vr4300_jit::SAFE_MAP_SUBS_PER_PAGE),
                    1,
                    vr4300_jit::SAFE_MAP_SUBS_PER_PAGE,
                );
            }
        }
    } else {
        let ic_p2s = unsafe { &*ctx.ic_p2s };
        let ic_pages = unsafe { &mut *ctx.ic_pages };
        let ram4 = unsafe { core::slice::from_raw_parts(ctx.ram_ptr as *const [u8; 4], ctx.wlen) };
        pages::ICache::sync_store(ic_p2s, ic_pages, p, words, ram4, ctx.wmask);
    }
    true
}

/// Out-of-line code-page resolver for `ram_burst`: handles cold ICache page refills and TLB
/// code-page misses outside the call-free inner interpreter loop.
/// Returns a valid `ic_pages[slot]` pointer, `null()` on bail, or `1 as *const u64` when the
/// single decoded instruction was stored in `ctx.uncached_raw`.
#[inline(never)]
fn ram_burst_fetch_page<const TLB: bool, const RDP_GUARD: bool>(
    ctx_ptr: *mut BurstSlowCtx,
    pc: u64,
) -> *const u64 {
    let ctx = unsafe { &mut *ctx_ptr };
    let ic_pages = unsafe { &mut *ctx.ic_pages };
    let (vp, h) = if TLB {
        let vp = pc & (!0xFFF | 3);
        let h = pages::ICache::v2s_slot(pc);
        let ic_v2s_vpage = unsafe { &*ctx.ic_v2s_vpage };
        if ic_v2s_vpage[h] == vp {
            let packed = unsafe { (*ctx.ic_v2s_pp_slot)[h] };
            let pp = (packed >> 16) as usize;
            if RDP_GUARD
                && ((ctx.rdp_c_len != 0
                    && pp < ctx.rdp_c_lo + ctx.rdp_c_len
                    && ctx.rdp_c_lo < pp + 4096)
                    || (ctx.rdp_z_len != 0
                        && pp < ctx.rdp_z_lo + ctx.rdp_z_len
                        && ctx.rdp_z_lo < pp + 4096))
            {
                return core::ptr::null();
            }
            let slot = (packed & 0xFFFF) as usize & (pages::ICACHE_SLOTS - 1);
            return ic_pages[slot].as_ptr();
        }
        (vp, h)
    } else {
        (0u64, 0usize)
    };
    let rel = pc.wrapping_sub(0xFFFF_FFFF_8000_0000);
    let p_pc = if (rel & (ctx.kseg_mask | 3)) == 0 {
        (rel as usize) & !0x2000_0000
    } else if TLB {
        if vp == ctx.pc_vpage {
            ctx.pc_ppage | (pc as usize & 0xFFF)
        } else {
            let tlb_opt = if ctx.cart_ptr.is_null() {
                None
            } else {
                Some(unsafe { &*(*ctx.cart_ptr).tlb })
            };
            let p = resolve_tlb_ram(tlb_opt, pc, 3, 4, false, ctx.ram_len);
            if p == u32::MAX {
                return core::ptr::null();
            }
            let p = p as usize;
            ctx.pc_vpage = pc & !0xFFF;
            ctx.pc_ppage = p & !0xFFF;
            p
        }
    } else {
        return core::ptr::null();
    };
    let pp = p_pc & !0xFFF;
    let pg = p_pc >> 12;
    if RDP_GUARD
        && ((ctx.rdp_c_len != 0 && pp < ctx.rdp_c_lo + ctx.rdp_c_len && ctx.rdp_c_lo < pp + 4096)
            || (ctx.rdp_z_len != 0 && pp < ctx.rdp_z_lo + ctx.rdp_z_len && ctx.rdp_z_lo < pp + 4096))
    {
        return core::ptr::null();
    }
    let ram4 = unsafe { core::slice::from_raw_parts(ctx.ram_ptr as *const [u8; 4], ctx.wlen) };
    if pp + 4096 <= ctx.ram_len && pg < pages::MAX_CODE_PAGES {
        let dirty = unsafe { &*ctx.dirty };
        let ic_v2s_vpage = unsafe { &mut *ctx.ic_v2s_vpage };
        let (slot, refilled) = pages::ICache::ensure_page(
            unsafe { &mut *ctx.ic_p2s },
            unsafe { &mut *ctx.ic_s2p },
            unsafe { &mut *ctx.ic_next },
            ic_pages,
            ic_v2s_vpage,
            pg,
            ram4,
            dirty,
        );
        if refilled {
            if pg < vr4300_jit::SAFE_MAP_PAGES {
                unsafe {
                    core::ptr::write_bytes(
                        ctx.safe_map.add(pg * vr4300_jit::SAFE_MAP_SUBS_PER_PAGE),
                        0,
                        vr4300_jit::SAFE_MAP_SUBS_PER_PAGE,
                    );
                }
            }
            if TLB {
                unsafe { *ctx.ic_v2s_gen = (ctx.tlb_gen << 32) | u64::from(dirty.code_epoch()) };
            }
        }
        if TLB {
            ic_v2s_vpage[h] = vp;
            unsafe { (*ctx.ic_v2s_pp_slot)[h] = ((pp as u64) << 16) | (slot as u64) };
        }
        ic_pages[slot].as_ptr()
    } else {
        ctx.uncached_raw = pages::decode_vr4300(u32::from_be_bytes(ram4[p_pc >> 2]));
        1usize as *const u64
    }
}

#[cold]
#[inline(never)]
fn ram_burst_decode_trap_pc<const TLB: bool>(ctx_ptr: *mut BurstSlowCtx, pc: u64) -> u64 {
    let ctx = unsafe { &mut *ctx_ptr };
    let rel = pc.wrapping_sub(0xFFFF_FFFF_8000_0000);
    let p_pc = if (rel & (ctx.kseg_mask | 3)) == 0 {
        (rel as usize) & !0x2000_0000
    } else if TLB {
        if (pc & (!0xFFF | 3)) == ctx.pc_vpage {
            ctx.pc_ppage | (pc as usize & 0xFFF)
        } else {
            let tlb_opt = if ctx.cart_ptr.is_null() {
                None
            } else {
                Some(unsafe { &*(*ctx.cart_ptr).tlb })
            };
            let p = resolve_tlb_ram(tlb_opt, pc, 3, 4, false, ctx.ram_len);
            if p == u32::MAX {
                return u64::MAX;
            }
            let p = p as usize;
            ctx.pc_vpage = pc & !0xFFF;
            ctx.pc_ppage = p & !0xFFF;
            p
        }
    } else {
        return u64::MAX;
    };
    let ram4 = unsafe { core::slice::from_raw_parts(ctx.ram_ptr as *const [u8; 4], ctx.wlen) };
    pages::decode_vr4300(u32::from_be_bytes(ram4[p_pc >> 2]))
}

/// Translate a non-KSEG0/KSEG1 aligned RAM address via the cartridge TLB.
/// Returns the physical address (or `u32::MAX` on miss/fault/out-of-RAM).
/// A single-scalar return with no `&mut` arguments avoids allocating a Wasm
/// shadow stack frame in `ram_burst`.
#[inline(never)]
fn resolve_tlb_ram(
    tlb: Option<&tlb::Tlb>,
    addr: u64,
    align_mask: u64,
    size: usize,
    is_write: bool,
    ram_len: usize,
) -> u32 {
    if (addr & align_mask) != 0 || sext32(addr) != addr {
        return u32::MAX;
    }
    let Some(tlb) = tlb else {
        return u32::MAX;
    };
    let Ok(phys) = (if addr.wrapping_sub(0xFFFF_FFFF_8000_0000) < 0x4000_0000 {
        Ok(addr as u32 & 0x1FFF_FFFF)
    } else {
        tlb.translate_mapped_canonical(addr, is_write)
    }) else {
        return u32::MAX;
    };
    if (phys as usize)
        .checked_add(size)
        .is_some_and(|end| end <= ram_len)
    {
        phys
    } else {
        u32::MAX
    }
}

enum UnalignedRam {
    Ram(usize, u32),
    UnmappedRdram(u32),
}

// Big-endian unaligned word halves. `t` is the register, `m` the aligned
// memory word, `k` the address's byte within it (0 = most significant).

/// LWL: memory bytes k..=3 become the register's high bytes; the low bytes
/// stay. The 32-bit result is sign-extended.
fn lwl(t: u64, m: u32, k: u32) -> u64 {
    let keep = (1u32 << (8 * k)).wrapping_sub(1); // k = 0 keeps nothing
    sext32(((m << (8 * k)) | (t as u32 & keep)) as u64)
}

/// LWR: memory bytes 0..=k become the register's low bytes. Only k = 3 loads
/// bit 31, so only it sign-extends; otherwise bits 63..32 are unchanged.
fn lwr(t: u64, m: u32, k: u32) -> u64 {
    if k == 3 {
        return sext32(m as u64);
    }
    let shift = 8 * (3 - k);
    let mask = u32::MAX >> shift;
    (t & !(mask as u64)) | (m >> shift) as u64
}

/// SWL: the register's high bytes go to memory bytes k..=3.
fn swl(t: u64, m: u32, k: u32) -> u32 {
    let mask = u32::MAX >> (8 * k);
    (m & !mask) | (t as u32 >> (8 * k))
}

/// SWR: the register's low bytes go to memory bytes 0..=k.
fn swr(t: u64, m: u32, k: u32) -> u32 {
    let shift = 8 * (3 - k);
    let mask = u32::MAX << shift;
    (m & !mask) | ((t as u32) << shift)
}

/// LDL: memory bytes k..=7 become the register's high bytes; low k bytes stay.
fn ldl(t: u64, m: u64, k: u32) -> u64 {
    let shift = 8 * k;
    let keep = if k == 0 { 0 } else { u64::MAX >> (64 - shift) };
    (m << shift) | (t & keep)
}

/// LDR: memory bytes 0..=k become the register's low bytes; high 7-k bytes stay.
fn ldr(t: u64, m: u64, k: u32) -> u64 {
    let shift = 8 * (7 - k);
    let keep = if k == 7 { 0 } else { u64::MAX << (64 - shift) };
    (t & keep) | (m >> shift)
}

/// SDL: the register's high 8-k bytes go to memory bytes k..=7.
fn sdl(t: u64, m: u64, k: u32) -> u64 {
    let shift = 8 * k;
    let mask = u64::MAX >> shift;
    (m & !mask) | (t >> shift)
}

/// SDR: the register's low k+1 bytes go to memory bytes 0..=k.
fn sdr(t: u64, m: u64, k: u32) -> u64 {
    let shift = 8 * (7 - k);
    let mask = u64::MAX << shift;
    (m & !mask) | (t << shift)
}

const FNV_PRIME: u64 = 0x100_0000_01b3;
const FNV_ZERO_8: u64 = FNV_PRIME.wrapping_pow(8);
const FNV_ZERO_64: u64 = FNV_PRIME.wrapping_pow(64);

#[inline(always)]
fn fnv_word(mut h: u64, w: u64) -> u64 {
    if w == 0 {
        return h.wrapping_mul(FNV_ZERO_8);
    }
    h = (h ^ (w & 0xff)).wrapping_mul(FNV_PRIME);
    h = (h ^ ((w >> 8) & 0xff)).wrapping_mul(FNV_PRIME);
    h = (h ^ ((w >> 16) & 0xff)).wrapping_mul(FNV_PRIME);
    h = (h ^ ((w >> 24) & 0xff)).wrapping_mul(FNV_PRIME);
    h = (h ^ ((w >> 32) & 0xff)).wrapping_mul(FNV_PRIME);
    h = (h ^ ((w >> 40) & 0xff)).wrapping_mul(FNV_PRIME);
    h = (h ^ ((w >> 48) & 0xff)).wrapping_mul(FNV_PRIME);
    (h ^ (w >> 56)).wrapping_mul(FNV_PRIME)
}

/// Bit-exact FNV-1a 64-bit hash with 64-byte and 8-byte zero-run fast-forwarding
/// (`(h ^ 0) * P == h * P` in `Z / 2^64 Z`) and 8x unrolled word loads.
#[inline(never)]
pub(crate) fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    let (blocks, rest) = bytes.as_chunks::<64>();
    for block in blocks {
        let (words, _) = block.as_chunks::<8>();
        let w0 = u64::from_le_bytes(words[0]);
        let w1 = u64::from_le_bytes(words[1]);
        let w2 = u64::from_le_bytes(words[2]);
        let w3 = u64::from_le_bytes(words[3]);
        let w4 = u64::from_le_bytes(words[4]);
        let w5 = u64::from_le_bytes(words[5]);
        let w6 = u64::from_le_bytes(words[6]);
        let w7 = u64::from_le_bytes(words[7]);
        if (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) == 0 {
            h = h.wrapping_mul(FNV_ZERO_64);
        } else {
            h = fnv_word(h, w0);
            h = fnv_word(h, w1);
            h = fnv_word(h, w2);
            h = fnv_word(h, w3);
            h = fnv_word(h, w4);
            h = fnv_word(h, w5);
            h = fnv_word(h, w6);
            h = fnv_word(h, w7);
        }
    }
    let (words, tail) = rest.as_chunks::<8>();
    for word in words {
        h = fnv_word(h, u64::from_le_bytes(*word));
    }
    for &b in tail {
        h = (h ^ b as u64).wrapping_mul(FNV_PRIME);
    }
    h
}
const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

fn sext32(v: u64) -> u64 {
    v as u32 as i32 as i64 as u64
}

/// MULT..DDIVU (SPECIAL funct 24..=31) as `(hi, lo)`. 32-bit forms read the
/// low word of each operand and sign-extend both results. Division by zero
/// and the signed `MIN / -1` overflow have defined results (see README).
pub fn muldiv(funct: u32, s: u64, t: u64) -> (u64, u64) {
    match funct & 7 {
        0 => {
            let p = (s as i32 as i64).wrapping_mul(t as i32 as i64) as u64;
            (sext32(p >> 32), sext32(p))
        } // MULT
        1 => {
            let p = (s as u32 as u64) * (t as u32 as u64);
            (sext32(p >> 32), sext32(p))
        } // MULTU
        2 => {
            let (n, d) = (s as i32, t as i32);
            if d == 0 {
                (n as i64 as u64, if n < 0 { 1 } else { u64::MAX })
            } else {
                (
                    n.wrapping_rem(d) as i64 as u64,
                    n.wrapping_div(d) as i64 as u64,
                )
            }
        } // DIV
        3 => {
            let (n, d) = (s as u32, t as u32);
            match d {
                0 => (sext32(n as u64), u64::MAX),
                _ => (sext32((n % d) as u64), sext32((n / d) as u64)),
            }
        } // DIVU
        4 => {
            let p = (s as i64 as i128) * (t as i64 as i128);
            ((p >> 64) as u64, p as u64)
        } // DMULT
        5 => {
            let p = s as u128 * t as u128;
            ((p >> 64) as u64, p as u64)
        } // DMULTU
        6 => {
            let (n, d) = (s as i64, t as i64);
            if d == 0 {
                (s, if n < 0 { 1 } else { u64::MAX })
            } else {
                (n.wrapping_rem(d) as u64, n.wrapping_div(d) as u64)
            }
        } // DDIV
        _ => match t {
            0 => (s, u64::MAX),
            _ => (s % t, s / t),
        }, // DDIVU
    }
}

impl Machine {
    /// Load `image` (big-endian words) at KSEG0/KSEG1 address `load` and start there.
    pub fn new(image: &[u32], load: u32) -> Machine {
        Machine::build(image, load, None, false)
    }

    /// A machine with system control (COP0 timer, exceptions, ERET), starting
    /// at `entry` in reset state: Status has BEV and ERL set, so interrupts are
    /// off and exceptions vector to the unmapped boot ROM until the program
    /// clears them. `image` loads at `load`; put the handler at 0x80000180.
    pub fn new_system(image: &[u32], load: u32, entry: u32) -> Machine {
        Machine::build(image, load, Some(entry), false)
    }

    /// A system machine (as [`Machine::new_system`]) that also decodes the MI
    /// and VI registers at physical 0x04300000 and 0x04400000. Its frames end
    /// when the VI scans a picture out, not on a store: the synthetic
    /// frame-done register is absent and storing to it halts. The synthetic
    /// pad latch remains the only input.
    pub fn new_video(image: &[u32], load: u32, entry: u32) -> Machine {
        Machine::build(image, load, Some(entry), true)
    }

    /// Video machine with timed SI transfers. The guest can no longer reach
    /// the synthetic pad latch. Only the four-controller packet is supported.
    pub fn new_controller(image: &[u32], load: u32, entry: u32) -> Machine {
        Self::new_video(image, load, entry).with_controller()
    }

    fn with_controller(mut self) -> Self {
        self.program = fnv(self.program, b"SI64");
        self.serial = Some(si::Serial::default());
        self
    }

    /// Controller machine with 32 independent raw single-precision registers.
    /// Fixed nearest-even rounding. No register pairing, CU1 gate or FCSR.
    pub fn new_float(image: &[u32], load: u32, entry: u32) -> Machine {
        Self::new_controller(image, load, entry).with_float()
    }

    fn with_float(mut self) -> Self {
        self.program = fnv(self.program, b"FP32");
        self.fpr = Some(Box::new([0; 32]));
        self
    }

    /// Change the next SI sample. Already-issued reads keep their old words.
    pub fn latch_four(&mut self, pads: [Pad; 4]) -> bool {
        let Some(si) = self.serial.as_mut() else {
            return false;
        };
        if self.fault.is_some() {
            return false;
        }
        self.pad = pads[0].word();
        si.others = [pads[1].word(), pads[2].word(), pads[3].word()];
        true
    }

    /// Configure which controller ports (bits 0..=3) have a Rumble Pak attached.
    /// Clearing a port's bit also clears its active motor state. Only cartridge
    /// machines run Joybus Controller Pak commands; non-cartridge machines ignore this call.
    pub fn set_rumble_pak_mask(&mut self, mask: u8) {
        if self.cartridge.is_some() {
            if let Some(si) = self.serial.as_mut() {
                si.set_rumble_pak_mask(mask);
            }
        }
    }

    /// 4-bit bitmask of controller ports with a Rumble Pak attached.
    pub fn rumble_pak_mask(&self) -> u8 {
        self.serial.as_ref().map_or(0, si::Serial::rumble_pak_mask)
    }

    /// 4-bit bitmask of controller ports whose Rumble Pak motor is currently spinning.
    pub fn rumble_state(&self) -> u8 {
        self.serial.as_ref().map_or(0, si::Serial::rumble_state)
    }

    fn build(image: &[u32], load: u32, entry: Option<u32>, video: bool) -> Machine {
        let phys = (load & 0x1FFF_FFFF) as usize;
        assert!(
            phys % 4 == 0 && phys + image.len() * 4 <= RAM_SIZE,
            "image does not fit RAM"
        );
        let mut ram = vec![0; RAM_SIZE];
        for (i, w) in image.iter().enumerate() {
            ram[phys + i * 4..phys + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        Self::from_ram(ram, phys..phys + image.len() * 4, load, entry, video)
    }

    // Word-based diagnostics hash only their image. ELF identities include
    // the entire zero-filled address space, as in the original 64 KiB loader.
    fn from_ram(
        ram: Vec<u8>,
        image: std::ops::Range<usize>,
        load: u32,
        entry: Option<u32>,
        video: bool,
    ) -> Machine {
        let mut program = fnv(FNV_SEED, &load.to_be_bytes());
        program = fnv(program, &ram[image]);
        if let Some(entry) = entry {
            program = fnv(program, b"COP0");
            program = fnv(program, &entry.to_be_bytes());
        }
        if video {
            program = fnv(program, b"MIVI");
        }
        let pc = sext32(entry.unwrap_or(load) as u64);
        let dirty = pages::DirtyPages::new(ram.len());
        Machine {
            cpu: Cpu {
                gpr: [0; 32],
                pc,
                next_pc: pc.wrapping_add(4),
                steps: 0,
                hi: 0,
                lo: 0,
            },
            ram,
            dirty,
            icache: pages::ICache::new(),
            pad: 0,
            frame_done: false,
            program,
            fault: None,
            rsp_fault: None,
            system: entry.map(|_| Cop0::default()),
            video: video.then(Video::default),
            serial: None,
            cartridge: None,
            fpr: None,
            profile: FrameProfile::default(),
            profiling: false,
            rdp_guard_active: false,
            rdp_guard_lo: 0,
            rdp_guard_hi: 0,
            trivial_spin_pc: u64::MAX,
            trivial_spin_phys: 0,
            trivial_spin_epoch: 0,
            trivial_spin_tlb_gen: 0,
            par_frame: ParallelFrameState::default(),
            cpu_jit_active: false,
            cpu_jit_collecting: true,
            cpu_jit: Box::new(vr4300_jit::Vr4300Jit::new()),
            rsp_snap: Box::new(rsp::RspQuietSnap::default()),
            rsp_pace: Box::new(pace::RspPace::default()),
            burst_slow: BurstSlowCtx::default(),
        }
    }

    pub fn cpu(&self) -> &Cpu {
        &self.cpu
    }
    /// Apply a physical byte or big-endian halfword between frames.
    /// @ref LLP 0006#d5
    pub fn patch_ram(&mut self, address: usize, width: usize, value: u16) -> bool {
        if !matches!(width, 1 | 2) {
            return false;
        }
        let Some(dst) = self.ram.get_mut(address..address.saturating_add(width)) else {
            return false;
        };
        let bytes = value.to_be_bytes();
        let src = &bytes[2 - width..];
        // A room can reapply the same fix on every tick.
        if dst != src {
            dst.copy_from_slice(src);
            let epoch = self.dirty.code_epoch();
            let jit_ep = self.dirty.jit_epoch();
            self.dirty.mark_range(address, width);
            if let Some(cart) = self.cartridge.as_deref_mut() {
                cart.rdp_queue.invalidate_gpu_fb_range(address, width);
            }
            if self.dirty.jit_epoch() != jit_ep || self.dirty.code_epoch() != epoch {
                self.invalidate_cpu_jit();
            }
        }
        true
    }

    fn invalidate_cpu_jit(&mut self) {
        self.cpu_jit.invalidate(&self.dirty);
        self.icache.clear_jit_traps(&mut self.cpu_jit.jit_traps, &self.ram);
        self.cpu_jit_active = false;
        self.cpu_jit_collecting = true;
    }

    fn invalidate_cpu_jit_for_restore(&mut self) {
        self.cpu_jit.invalidate_for_restore(&self.dirty);
        self.icache.clear_jit_traps(&mut self.cpu_jit.jit_traps, &self.ram);
        self.cpu_jit_active = false;
        self.cpu_jit_collecting = self.cpu_jit.collecting;
    }

    /// Byte capacity of physical RAM, including any expansion.
    pub fn ram_bytes(&self) -> usize {
        self.ram.len()
    }
    /// Read-only base pointer to physical RAM (valid until this machine is freed).
    pub fn ram_ptr(&self) -> *const u8 {
        self.ram.as_ptr()
    }
    /// Mutable base pointer to physical RAM (for parallel RDP strip merge).
    pub fn ram_ptr_mut(&mut self) -> *mut u8 {
        self.ram.as_mut_ptr()
    }
    /// True if an active parallel RDP batch owns any byte in `[addr, addr + len)`.
    #[inline(always)]
    pub(crate) fn rdp_guard_overlaps(&self, addr: usize, len: usize) -> bool {
        if !self.rdp_guard_active || addr >= self.rdp_guard_hi || addr.wrapping_add(len) <= self.rdp_guard_lo {
            return false;
        }
        self.rdp_guard_overlaps_slow(addr, len)
    }

    #[cold]
    #[inline(never)]
    fn rdp_guard_overlaps_slow(&self, addr: usize, len: usize) -> bool {
        self.cartridge
            .as_deref()
            .is_some_and(|c| c.rdp_queue.overlaps(addr, len))
    }

    #[inline(always)]
    pub(crate) fn sync_rdp_guard_bounds(&mut self) {
        if let Some(c) = self.cartridge.as_deref() {
            let q = &c.rdp_queue;
            if q.active {
                self.rdp_guard_active = true;
                let c_hi = q.guard_c_lo + q.guard_c_len;
                if q.guard_z_len != 0 {
                    let z_hi = q.guard_z_lo + q.guard_z_len;
                    self.rdp_guard_lo = q.guard_c_lo.min(q.guard_z_lo);
                    self.rdp_guard_hi = c_hi.max(z_hi);
                } else {
                    self.rdp_guard_lo = q.guard_c_lo;
                    self.rdp_guard_hi = c_hi;
                }
                return;
            }
        }
        self.rdp_guard_active = false;
        self.rdp_guard_lo = 0;
        self.rdp_guard_hi = 0;
    }

    #[inline(always)]
    fn sync_rdp_guard_flag(&mut self) {
        self.sync_rdp_guard_bounds();
        if !self.rdp_guard_active {
            self.trivial_spin_pc = u64::MAX;
        }
    }

    /// Enable or disable the host-side deferred RDP queue for parallel worker rasterization.
    pub fn rdp_parallel_enable(&mut self, enabled: bool) -> bool {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rdp_queue.enabled = enabled;
            cart.rdp_queue.gpu_mode = false;
            cart.rdp_queue.invalidate();
            self.par_frame.in_frame = false;
            self.rdp_guard_active = false;
            self.rdp_guard_lo = 0;
            self.rdp_guard_hi = 0;
            self.trivial_spin_pc = u64::MAX;
            true
        } else {
            false
        }
    }

    /// Enable or disable deterministic WebGL2 GPU-assisted RDP batching.
    pub fn rdp_gpu_enable(&mut self, enabled: bool) -> bool {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rdp_queue.enabled = enabled;
            cart.rdp_queue.gpu_mode = enabled;
            cart.rdp_queue.gpu_readback_count = 0;
            cart.rdp_queue.gpu_batches_flushed = 0;
            cart.rdp_queue.invalidate();
            self.par_frame.in_frame = false;
            self.rdp_guard_active = false;
            self.rdp_guard_lo = 0;
            self.rdp_guard_hi = 0;
            self.trivial_spin_pc = u64::MAX;
            true
        } else {
            false
        }
    }

    /// Mark GPU worker TMEM stale so the next batch sends full 4 KiB TMEM (used when resuming
    /// GPU submission mid-rollback).
    pub fn rdp_reset_worker_tmem(&mut self) {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rdp_queue.worker_tmem_valid = false;
        }
    }

    /// Poll one GPU presentation color target base invalidated by a full host RDRAM overwrite
    /// (`u32::MAX` when empty). Presentation-only: never mutates emulation state.
    pub fn rdp_gpu_poll_invalidated(&mut self) -> u32 {
        let Some(cart) = self.cartridge.as_deref_mut() else {
            return u32::MAX;
        };
        cart.rdp_queue.poll_gpu_invalidated(&self.dirty)
    }

    /// Replay the currently queued unpushed GPU batch synchronously on Host software RDP
    /// into RDRAM (used when `sync_is_readback == true`). Returns `true` on success.
    pub fn rdp_replay_on_host(&mut self) -> bool {
        let Some(cart) = self.cartridge.as_deref_mut() else {
            return false;
        };
        if !cart.rdp_queue.active {
            return true;
        }
        let ok = cart
            .rdp_queue
            .cancel_on_host_with_dirty(&mut cart.rdp, &mut self.ram, &self.dirty)
            .is_ok();
        self.rdp_guard_active = false;
        self.trivial_spin_pc = u64::MAX;
        ok
    }

    /// Toggle skipping VI software RGBA scanout during frame ticks (100% bit-exact with
    /// emulation state; used for rollback replay frames and GPU-FBO-presented frames).
    pub fn set_skip_vi(&mut self, skip: bool) {
        if let Some(v) = self.video.as_mut() {
            v.skip_scanout = skip;
        }
    }

    /// Immediately perform one VI RGBA scanout from current RDRAM into the picture buffer.
    pub fn vi_scan_now(&mut self) {
        if let Some(v) = self.video.as_mut() {
            v.scan_now(&self.ram);
        }
    }

    /// Query VI register metadata (`0=origin, 1=width, 2=ctrl, 3=h_video, 4=v_video, 5=x_scale, 6=y_scale`).
    pub fn vi_meta(&self, field: u32) -> u32 {
        self.video.as_ref().map_or(0, |v| v.meta(field))
    }

    /// Begin a yielding parallel-RDP frame. Returns `true` on success, `false` if halted.
    pub fn rdp_begin_frame(&mut self, pad: Pad, budget: u64, fold_idle: bool) -> bool {
        if self.fault.is_some() {
            return false;
        }
        self.pad = pad.word();
        self.frame_done = false;
        self.profile.reset();
        if let Some(cart) = &mut self.cartridge {
            cart.audio.clear_output();
            let init_status = self.system.as_ref().map_or(0, |s| s.status);
            let fpu_fr = (init_status & cop0::FR != 0) || (init_status == cop0::STATUS_RESET);
            #[cfg(target_arch = "wasm32")]
            {
                self.cpu_jit_active = self.cpu_jit.tick_park(&self.ram, &self.dirty, &mut self.icache);
            }
            self.cpu_jit.tlb_seen |= cart.tlb.has_active_mappings();
            self.cpu_jit_collecting = self.cpu_jit.on_frame_begin(
                &self.ram,
                fpu_fr,
                self.rdp_guard_active || cart.rdp_queue.enabled,
            );
        }
        let rsp_jit_buf = core::mem::take(&mut self.par_frame.rsp_jit_buf);
        self.par_frame = ParallelFrameState {
            in_frame: true,
            fold_idle,
            budget,
            start_steps: self.cpu.steps,
            calls: 0,
            skip_idle_pc: u64::MAX,
            pending_clock_devices: None,
            last_retired: 0,
            rsp_jit_buf,
        };
        true
    }

    /// Retired instructions from the last frame completed via [`Machine::rdp_step_chunk`].
    pub fn rdp_frame_steps(&self) -> u64 {
        self.par_frame.last_retired
    }

    pub fn rdp_queue_ptr(&self) -> *const u8 {
        self.cartridge
            .as_deref()
            .map_or(core::ptr::null(), |c| c.rdp_queue.cmds_ptr())
    }

    pub fn rdp_queue_len(&self) -> usize {
        self.cartridge
            .as_deref()
            .map_or(0, |c| c.rdp_queue.cmds_byte_len())
    }

    pub fn rdp_queue_clear(&mut self) {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rdp_queue.clear_staged_cmds();
        }
    }

    /// Query active batch metadata:
    /// `0=c_base, 1=z_base, 2=has_z, 3=fb_w, 4=batch_rows, 5=need_init_fb,
    ///  6=sync_is_readback, 7=queued_draws, 8=color_image_hi, 9=gpu_readbacks, 10=gpu_batches`.
    pub fn rdp_batch_meta(&self, field: u32) -> u32 {
        let Some(cart) = self.cartridge.as_deref() else {
            return 0;
        };
        let q = &cart.rdp_queue;
        match field {
            0 => q.c_base as u32,
            1 => q.z_base as u32,
            2 => u32::from(q.has_z),
            3 => q.fb_w,
            4 => q.batch_rows,
            5 => u32::from(q.need_init_fb),
            6 => u32::from(q.sync_is_readback),
            7 => q.queued_draws,
            8 => (q.color_image >> 32) as u32,
            9 => q.gpu_readback_count,
            10 => q.gpu_batches_flushed,
            _ => 0,
        }
    }

    pub fn rdp_hidden_tmp_ptr(&mut self, min_bytes: usize) -> *mut u8 {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rdp_queue.hidden_tmp_ptr_mut(min_bytes)
        } else {
            core::ptr::null_mut()
        }
    }

    /// True if all `count` unpacked hidden bytes from Host `rdp.hidden` starting at `base_word`
    /// are default `3` (all sparse pages `None`).
    pub fn rdp_hidden_is_default(&self, base_word: usize, count: usize) -> bool {
        self.cartridge
            .as_deref()
            .is_none_or(|c| c.rdp.hidden.is_all_default(base_word, count))
    }

    /// True if `[byte_base, byte_base + byte_len)` in RDRAM consists of a single repeated
    /// 4-byte pattern (e.g., cleared Z-buffer `0xFFFC_FFFC` or `FillRect`-cleared framebuffer).
    pub fn rdp_ram_is_uniform_u32(&self, byte_base: usize, byte_len: usize) -> bool {
        if byte_len < 4 || (byte_len & 3) != 0 {
            return false;
        }
        let Some(slice) = self.ram.get(byte_base..byte_base.saturating_add(byte_len)) else {
            return false;
        };
        let first = u32::from_ne_bytes([slice[0], slice[1], slice[2], slice[3]]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let pat = u32x4_splat(first);
            let chunks16 = slice.len() / 16;
            let ptr = slice.as_ptr();
            for i in 0..chunks16 {
                let v = unsafe { v128_load(ptr.add(i * 16).cast::<v128>()) };
                if !i8x16_all_true(i32x4_eq(v, pat)) {
                    return false;
                }
            }
            for c in slice[chunks16 * 16..].chunks_exact(4) {
                if u32::from_ne_bytes([c[0], c[1], c[2], c[3]]) != first {
                    return false;
                }
            }
            true
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let pat64 = u64::from(first) | (u64::from(first) << 32);
            let mut it = slice.chunks_exact(8);
            for c in &mut it {
                if u64::from_ne_bytes(c.try_into().unwrap()) != pat64 {
                    return false;
                }
            }
            for c in it.remainder().chunks_exact(4) {
                if u32::from_ne_bytes(c.try_into().unwrap()) != first {
                    return false;
                }
            }
            true
        }
    }

    /// Copy `count` unpacked hidden bytes from Host `rdp.hidden` starting at `base_word` into `hidden_tmp`.
    pub fn rdp_copy_hidden_out(&mut self, base_word: usize, count: usize) {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            if count > 0 {
                if cart.rdp_queue.hidden_tmp.len() < count {
                    cart.rdp_queue.hidden_tmp.resize(count, 3);
                }
                cart.rdp
                    .hidden
                    .copy_out(base_word, &mut cart.rdp_queue.hidden_tmp[..count]);
            }
        }
    }

    /// Copy `count` unpacked hidden bytes from `hidden_tmp[..count]` into Host `rdp.hidden` at `base_word`.
    pub fn rdp_copy_hidden_in(&mut self, base_word: usize, count: usize) {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            if count > 0 && count <= cart.rdp_queue.hidden_tmp.len() {
                cart.rdp
                    .hidden
                    .copy_in(base_word, &cart.rdp_queue.hidden_tmp[..count]);
            }
        }
    }

    /// Complete a `RDP_CHUNK_SYNC` barrier after workers have merged dirty strips back into Host RDRAM/hidden.
    pub fn rdp_sync_done(&mut self, c_lo: usize, c_hi: usize, z_lo: usize, z_hi: usize) {
        if c_hi > c_lo && c_hi <= self.ram.len() {
            self.dirty.mark_range(c_lo, c_hi - c_lo);
        }
        if z_hi > z_lo && z_hi <= self.ram.len() {
            self.dirty.mark_range(z_lo, z_hi - z_lo);
        }
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rdp_queue.finish_sync_with_host(&self.dirty, self.ram.len());
        }
        self.rdp_guard_active = false;
        self.trivial_spin_pc = u64::MAX;
    }

    /// Returns `(has_hazard, is_dma_readback)` if any device event landing on the very next
    /// `clock_devices` step would read or write RDRAM overlapping the active parallel RDP batch.
    /// VI scanout alone is a display flush (`is_dma_readback == false`) in `gpu_mode`.
    #[inline(never)]
    fn step_device_rdp_hazard(&self) -> (bool, bool) {
        if !self.rdp_guard_active {
            return (false, false);
        }
        let Some(cart) = self.cartridge.as_deref() else {
            return (false, false);
        };
        let mut dma = false;
        if cart.state.remaining == 1
            && cart
                .pi_dma_range()
                .is_some_and(|(a, l)| self.rdp_guard_overlaps(a, l))
        {
            dma = true;
        } else if cart.rsp.dma_remaining() == 1
            && cart
                .rsp
                .dma_dram_range(self.ram.len())
                .is_some_and(|(a, l)| self.rdp_guard_overlaps(a, l))
        {
            dma = true;
        } else if let Some(si) = self.serial.as_ref() {
            if si.remaining() == 1
                && si
                    .dma_dram_range()
                    .is_some_and(|(a, l)| self.rdp_guard_overlaps(a, l))
            {
                dma = true;
            }
        }
        if !dma
            && cart.audio.state.is_clocking()
            && cart.audio.state.steps_to_next_sample() == 1
            && cart
                .audio
                .state
                .dma_dram_range()
                .is_some_and(|(a, l)| self.rdp_guard_overlaps(a, l))
        {
            dma = true;
        }
        if dma {
            return (true, true);
        }
        if self.video.as_ref().is_some_and(|v| v.will_scanout_on_next_tick()) {
            return (true, false);
        }
        (false, false)
    }

    /// True if any DMA completion or VI scanout will land on the very next `clock_devices` step,
    /// so `CartDpc::run` should not open a brand-new deferred batch during this step.
    #[inline]
    fn step_suppresses_new_rdp_batch(&self) -> bool {
        if self.video.as_ref().is_some_and(|v| v.will_scanout_on_next_tick()) {
            return true;
        }
        if self.serial.as_ref().is_some_and(|s| s.remaining() == 1) {
            return true;
        }
        if let Some(cart) = self.cartridge.as_deref() {
            if cart.state.remaining == 1 || cart.rsp.dma_remaining() == 1 {
                return true;
            }
        }
        false
    }

    /// If the active batch is tiny and hasn't been pushed to workers yet, replay it synchronously
    /// on Host and return `Ok(true)` (no JS sync barrier needed!). Otherwise return `Ok(false)`.
    fn try_cancel_tiny_rdp_batch(&mut self) -> Result<bool, ()> {
        let can = self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rdp_queue.can_cancel_on_host());
        if !can {
            return Ok(false);
        }
        let cart = self.cartridge.as_deref_mut().unwrap();
        cart.rdp_queue
            .cancel_on_host_with_dirty(&mut cart.rdp, &mut self.ram, &self.dirty)?;
        self.rdp_guard_active = false;
        self.trivial_spin_pc = u64::MAX;
        Ok(true)
    }

    /// Advance the active frame started by [`Machine::rdp_begin_frame`] until it finishes
    /// (`RDP_CHUNK_DONE`), stages a chunk for workers (`RDP_CHUNK_PUSH`), hits a sync barrier
    /// (`RDP_CHUNK_SYNC`), or faults (`RDP_CHUNK_FAULT`).
    pub fn rdp_step_chunk(&mut self) -> i32 {
        if !self.par_frame.in_frame || self.fault.is_some() {
            return RDP_CHUNK_FAULT;
        }

        // Phase A: Resume any paused RDP display list after a completed sync barrier or mid-list push.
        while self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rdp_queue.has_pending())
        {
            if let Some(cart) = self.cartridge.as_deref() {
                if cart.rdp_queue.need_sync {
                    return RDP_CHUNK_SYNC;
                }
                if cart.rdp_queue.want_push {
                    return RDP_CHUNK_PUSH;
                }
            }
            let (from_rsp, pc) = {
                let q = &self.cartridge.as_deref().unwrap().rdp_queue;
                (q.pending_from_rsp, q.pending_pc)
            };
            let res = {
                let cart = self.cartridge.as_deref_mut().unwrap();
                let v = self.video.as_mut().unwrap();
                cart.resume_rdp_pending(
                    &mut self.ram,
                    &self.dirty,
                    &mut v.state,
                    &mut self.profile,
                    self.profiling,
                )
            };
            self.sync_rdp_guard_flag();
            match res {
                Ok(true) => {
                    if let (Some(v), Some(sys)) = (&self.video, &mut self.system) {
                        drive_ip2(v, sys);
                    }
                }
                Ok(false) => {}
                Err(()) => {
                    let f = if from_rsp {
                        let rf = rsp::RspFault::BadRegisterWrite {
                            pc: 0,
                            reg: 9,
                            value: 0,
                        };
                        self.rsp_fault = Some(rf);
                        rsp_fault_to_fault(rf, pc)
                    } else {
                        Fault::Unmapped { pc, addr: 0 }
                    };
                    self.halt(f);
                    self.par_frame.in_frame = false;
                    return RDP_CHUNK_FAULT;
                }
            }
            if let Some(cart) = self.cartridge.as_deref() {
                if cart.rdp_queue.need_sync {
                    return RDP_CHUNK_SYNC;
                }
                if cart.rdp_queue.want_push {
                    return RDP_CHUNK_PUSH;
                }
            }
        }
        if self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rdp_queue.want_push)
        {
            return RDP_CHUNK_PUSH;
        }

        // Phase B: Complete `clock_devices` deferred from a CPU DPC_END write that hit a barrier.
        if let Some(pc) = self.par_frame.pending_clock_devices.take() {
            let (has_hazard, is_dma) = self.step_device_rdp_hazard();
            if has_hazard {
                if self.try_cancel_tiny_rdp_batch().is_err() {
                    self.halt(Fault::Unmapped { pc, addr: 0 });
                    self.par_frame.in_frame = false;
                    return RDP_CHUNK_FAULT;
                }
                if self.rdp_guard_active {
                    self.par_frame.pending_clock_devices = Some(pc);
                    if let Some(cart) = self.cartridge.as_deref_mut() {
                        if is_dma {
                            cart.rdp_queue.sync_is_readback = true;
                        }
                        cart.rdp_queue.need_sync = true;
                    }
                    return RDP_CHUNK_SYNC;
                }
            }
            let suppress = self.step_suppresses_new_rdp_batch();
            if let Some(cart) = self.cartridge.as_deref_mut() {
                cart.rdp_queue.no_new_batch = suppress;
            }
            let res = if let (Some(v), Some(sys)) = (&mut self.video, &mut self.system) {
                clock_devices(
                    v,
                    &mut self.cartridge,
                    &mut self.serial,
                    sys,
                    &mut self.ram,
                    &self.dirty,
                    &mut self.frame_done,
                    &mut self.profile,
                    self.profiling,
                    &mut self.rsp_fault,
                    pc,
                )
            } else {
                Ok(())
            };
            if let Some(cart) = self.cartridge.as_deref_mut() {
                cart.rdp_queue.no_new_batch = false;
            }
            self.sync_rdp_guard_flag();
            if let Err(f) = res {
                self.halt(f);
                self.par_frame.in_frame = false;
                return RDP_CHUNK_FAULT;
            }
            if let Some(cart) = self.cartridge.as_deref() {
                if cart.rdp_queue.need_sync {
                    return RDP_CHUNK_SYNC;
                }
                if cart.rdp_queue.want_push {
                    return RDP_CHUNK_PUSH;
                }
            }
        }

        // Phase C: Main frame execution loop.
        let fold_idle = self.par_frame.fold_idle;
        let budget = self.par_frame.budget;
        while !self.frame_done {
            if let Some(cart) = self.cartridge.as_deref() {
                if cart.rdp_queue.need_sync {
                    return RDP_CHUNK_SYNC;
                }
                if cart.rdp_queue.want_push {
                    return RDP_CHUNK_PUSH;
                }
            }
            if self.par_frame.calls == budget {
                let f = Fault::Budget { steps: budget };
                self.fault = Some(f);
                self.par_frame.in_frame = false;
                return RDP_CHUNK_FAULT;
            }
            // Classify RSP state once per loop iteration:
            // 0 = inactive, 1 = halted with DMA countdown, 2 = running & quiet, 3 = blocked.
            let (rsp_mode, rsp_dma_rem): (u8, u32) = match self.cartridge.as_deref() {
                Some(c) if c.rsp.is_active() => {
                    let dr = c.rsp.dma_remaining();
                    if dr == 1 {
                        (3, 1)
                    } else if c.rsp.halted() {
                        (1, dr)
                    } else if c.rsp.single_step()
                        || c.rsp.is_dma_full()
                        || !rsp::Rsp::instr_quiet_no_dpc(c.rsp.fetch_pc())
                    {
                        (3, dr)
                    } else {
                        (2, dr)
                    }
                }
                _ => (0, 0),
            };
            let rsp_blocks_burst = rsp_mode == 3;
            // Direct re-entry into verified `b .; nop` idle spin loop (both `pc_0` and its
            // delay-slot `pc_0 + 4`!). When RSP is quiet, fold straight into `fold_trivial_spin`;
            // when RSP hits a non-quiet op (SP DMA / DPC_END), retire `b .` or `nop` directly
            // without entering `ram_burst` or `step_for_parallel` (`fetch`/`exec`).
            if fold_idle
                && self.trivial_spin_pc != u64::MAX
                && (self.cpu.pc.wrapping_sub(self.trivial_spin_pc) & !4) == 0
                && self.dirty.code_epoch() == self.trivial_spin_epoch
                && self.cartridge.as_deref().map_or(0, |c| c.tlb.cache_gen()) == self.trivial_spin_tlb_gen
                && self.system.as_ref().is_some_and(|s| !s.interrupt_pending())
            {
                let pc_0 = self.trivial_spin_pc;
                let sys_delay = self.system.as_ref().unwrap().delay;
                let at0 = !sys_delay && self.cpu.pc == pc_0 && self.cpu.next_pc == pc_0.wrapping_add(4);
                let at1 = sys_delay && self.cpu.pc == pc_0.wrapping_add(4) && self.cpu.next_pc == pc_0;
                if at0 || at1 {
                    match self.fold_trivial_spin(budget - self.par_frame.calls) {
                        Ok(folded) if folded > 0 => {
                            self.profile.idle_steps += folded;
                            self.par_frame.calls += folded;
                            self.par_frame.skip_idle_pc = u64::MAX;
                            continue;
                        }
                        Ok(_) => {}
                        Err(_) => {
                            self.par_frame.in_frame = false;
                            return RDP_CHUNK_FAULT;
                        }
                    }
                    if rsp_blocks_burst
                        && self.cartridge.is_some()
                        && self.video.is_some()
                        && !self.rdp_guard_overlaps(self.trivial_spin_phys, 8)
                    {
                        let (has_hazard, is_dma) = if self.rdp_guard_active {
                            self.step_device_rdp_hazard()
                        } else {
                            (false, false)
                        };
                        if !has_hazard {
                            let suppress = if !self.rdp_guard_active
                                || self.cartridge.as_deref().is_some_and(|c| !c.rdp_queue.gpu_mode)
                            {
                                self.step_suppresses_new_rdp_batch()
                            } else {
                                false
                            };
                            if suppress {
                                if let Some(cart) = self.cartridge.as_deref_mut() {
                                    cart.rdp_queue.no_new_batch = true;
                                }
                            }
                            let cur_pc = self.cpu.pc;
                            if at0 {
                                self.cpu.pc = pc_0.wrapping_add(4);
                                self.cpu.next_pc = pc_0;
                            } else {
                                self.cpu.pc = pc_0;
                                self.cpu.next_pc = pc_0.wrapping_add(4);
                            }
                            self.cpu.steps = self.cpu.steps.wrapping_add(1);
                            let sys = self.system.as_mut().unwrap();
                            sys.delay = at0;
                            sys.tick_one();
                            let v = self.video.as_mut().unwrap();
                            let clk_res = clock_devices(
                                v,
                                &mut self.cartridge,
                                &mut self.serial,
                                sys,
                                &mut self.ram,
                                &self.dirty,
                                &mut self.frame_done,
                                &mut self.profile,
                                self.profiling,
                                &mut self.rsp_fault,
                                cur_pc,
                            );
                            if suppress {
                                if let Some(cart) = self.cartridge.as_deref_mut() {
                                    cart.rdp_queue.no_new_batch = false;
                                }
                            }
                            self.sync_rdp_guard_flag();
                            if let Err(f) = clk_res {
                                self.halt(f);
                                self.par_frame.in_frame = false;
                                return RDP_CHUNK_FAULT;
                            }
                            self.par_frame.skip_idle_pc = u64::MAX;
                            self.par_frame.calls += 1;
                            continue;
                        }
                        let _ = is_dma;
                    }
                }
            }
            // Skip `safe_burst_steps` + `ram_burst` prologue/epilogue when the next instruction
            // is a bailout COP0 op (e.g. back-to-back `MTC0` TLB/`TLBWR`/`ERET` in GoldenEye's
            // TLB refill handler), which `ram_burst` always rejects with `done=0`.
            let skip_for_cop0 = if !rsp_blocks_burst && (self.cpu.pc & 3) == 0 {
                let pc = self.cpu.pc;
                let rel = pc.wrapping_sub(0xFFFF_FFFF_8000_0000);
                let phys_opt = if rel < 0x4000_0000 {
                    Some((rel as usize) & 0x1FFF_FFFF)
                } else if let Some(c) = self.cartridge.as_deref() {
                    let (pc_vpage, pc_ppage) = c.tlb.pc_burst_page();
                    if (pc & !0xFFF) == pc_vpage {
                        Some(pc_ppage | (pc as usize & 0xFFF))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(p) = phys_opt {
                    if p + 4 <= self.ram.len() && (self.ram[p] >> 2) == 0x10 {
                        let w = u32::from_be_bytes([
                            self.ram[p],
                            self.ram[p + 1],
                            self.ram[p + 2],
                            self.ram[p + 3],
                        ]);
                        let rs = (w >> 21) & 31;
                        let rd = (w >> 11) & 31;
                        let in_burst = ((w & 0x7FF) == 0
                            && ((rs == 0 && matches!(rd, 4 | 9 | 11 | 12 | 13 | 14))
                                || (rs == 4 && matches!(rd, 2 | 3 | 5 | 12 | 14))))
                            || (rs == 16
                                && (w & 0x01FF_FFC0) == 0
                                && matches!(w & 63, 6 | 24));
                        !in_burst
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };
            let mut max_burst = if rsp_blocks_burst || skip_for_cop0 {
                0
            } else {
                self.safe_burst_steps(budget - self.par_frame.calls)
            };
            if max_burst > 0 {
                if self.cpu_jit_collecting
                    && self.cartridge.is_some()
                    && (self.cpu_jit.is_initial_profile()
                        || (self.cpu_jit.tlb_seen && !self.cpu_jit.active_has_tlb))
                {
                    max_burst = max_burst.min(64);
                }
                #[cfg(target_arch = "wasm32")]
                if self.cpu_jit_active
                    && max_burst >= 2
                    && !(rsp_mode == 2 && self.cpu_jit.active_prefer_idle)
                    && self.can_enter_cpu_jit()
                {
                    if let Some(cur_target) = self.cpu_jit.lookup_vpc(self.cpu.pc) {
                        match self.step_cpu_jit_burst(
                            cur_target,
                            max_burst,
                            rsp_mode,
                            rsp_dma_rem,
                            fold_idle,
                            budget,
                        ) {
                            1 => continue,
                            2 => return RDP_CHUNK_FAULT,
                            _ => {}
                        }
                    }
                }
                let burst_start_pc = self.cpu.pc;
                let kuseg = self.cartridge.as_deref().is_some_and(|c| {
                    c.tlb.has_active_mappings()
                        || self.cpu.pc.wrapping_sub(0xFFFF_FFFF_8000_0000) >= 0x4000_0000
                });
                let rdp_active = self.rdp_guard_active;
                let (done, prev_pc) = if rsp_mode == 0 {
                    match (rdp_active, kuseg) {
                        (true, _) => self.run_ram_burst_guarded(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                        ),
                        (false, false) => self.run_ram_burst(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                        ),
                        (false, true) => self.run_ram_burst_tlb(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                        ),
                    }
                } else if rsp_mode == 1 {
                    let dma_cap = if rsp_dma_rem > 1 {
                        max_burst.min(u64::from(rsp_dma_rem - 1))
                    } else {
                        max_burst
                    };
                    let (done, prev_pc) = match (rdp_active, kuseg) {
                        (true, _) => self.run_ram_burst_guarded(
                            dma_cap,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                        ),
                        (false, false) => self.run_ram_burst(
                            dma_cap,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                        ),
                        (false, true) => self.run_ram_burst_tlb(
                            dma_cap,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                        ),
                    };
                    if done > 0 {
                        self.cartridge
                            .as_deref_mut()
                            .unwrap()
                            .rsp
                            .advance_dma_countdown(done as u32);
                    }
                    (done, prev_pc)
                } else {
                    let use_tlb = kuseg;
                    let (cache, mut tlb_regs) = {
                        let cart = self.cartridge.as_deref_mut().unwrap();
                        cart.sync_rsp_dpc_regs();
                        let cache = cart.rsp.take_imem_cache();
                        let tlb_regs = if use_tlb {
                            cart.tlb.burst_regs()
                        } else {
                            tlb::BurstTlbRegs::empty()
                        };
                        (cache, tlb_regs)
                    };
                    let saved_jit_active = self.cpu_jit_active;
                    let allow_handoff = !self.cpu_jit.active_prefer_idle;
                    if !allow_handoff {
                        self.cpu_jit_active = false;
                    }
                    let (mut done, mut prev_pc, rsp_fault) = match (rdp_active, kuseg) {
                        (true, true) => self.run_ram_burst_rsp_guarded_chunked(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                            &mut tlb_regs,
                            &cache,
                            allow_handoff,
                        ),
                        (true, false) => self.run_ram_burst_rsp_guarded_kseg0_chunked(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                            &cache,
                            allow_handoff,
                        ),
                        (false, false) => self.run_ram_burst_rsp_chunked(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                            &cache,
                            allow_handoff,
                        ),
                        (false, true) => self.run_ram_burst_rsp_tlb_chunked(
                            max_burst,
                            fold_idle,
                            self.par_frame.skip_idle_pc,
                            &mut tlb_regs,
                            &cache,
                            allow_handoff,
                        ),
                    };
                    if !allow_handoff {
                        self.cpu_jit_active = saved_jit_active;
                    }
                    if use_tlb && done > 0 {
                        self.cartridge.as_deref_mut().unwrap().tlb.set_burst_regs(tlb_regs);
                    }
                    self.sync_rdp_guard_flag();
                    // A4 handoff: if `ram_burst` stopped at a compiled JIT loop header mid-ahead-window,
                    // adopt the open window directly into `try_run_cpu_jit` with zero rollback/re-snapshot!
                    let mut handoff_exit7 = false;
                    if !self.pace_in_step() {
                        let (jit_done, jit_prev, e7) = self.adopt_rdp_burst_jit_handoff(
                            &cache,
                            rdp_active,
                            rsp_fault.is_none(),
                            fold_idle,
                            max_burst.saturating_sub(done),
                        );
                        if jit_done > 0 {
                            done += jit_done;
                            prev_pc = jit_prev;
                            handoff_exit7 = e7;
                        }
                    }
                    debug_assert!(self.pace_in_step());
                    let cart = self.cartridge.as_deref_mut().unwrap();
                    cart.rsp.put_imem_cache(cache);
                    if rsp_fault.is_some() || self.fault.is_some() {
                        self.par_frame.in_frame = false;
                        return RDP_CHUNK_FAULT;
                    }
                    if handoff_exit7 {
                        self.par_frame.calls += done;
                        continue;
                    }
                    (done, prev_pc)
                };
                self.par_frame.calls += done;
                if done > 0 {
                    if self.cpu_jit_collecting && self.cartridge.is_some() {
                        let sample_pc = if done == max_burst { self.cpu.pc } else { burst_start_pc };
                        self.sample_cpu_jit_pc(sample_pc, done.min(256) as u32, rsp_mode <= 1);
                    }
                    if rsp_mode == 2 {
                        let cart = self.cartridge.as_deref().unwrap();
                        if self.rdp_guard_active != rdp_active
                            || cart.rdp_queue.need_sync
                            || cart.rdp_queue.want_push
                            || !cart.rsp.is_active()
                            || cart.rsp.dma_remaining() == 1
                            || self.system.as_ref().is_some_and(|s| s.interrupt_pending())
                        {
                            continue;
                        }
                    }
                    if fold_idle {
                        let pc = self.cpu.pc;
                        let back = prev_pc.wrapping_sub(pc);
                        if pc != self.par_frame.skip_idle_pc
                            && back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4
                        {
                            match self.try_fold_idle_loop(pc, back, budget - self.par_frame.calls) {
                                Ok(folded) => {
                                    if folded > 0 {
                                        self.profile.idle_steps += folded;
                                        self.par_frame.calls += folded;
                                        self.par_frame.skip_idle_pc = u64::MAX;
                                    } else {
                                        self.par_frame.skip_idle_pc = pc;
                                    }
                                }
                                Err(_) => {
                                    self.par_frame.in_frame = false;
                                    return RDP_CHUNK_FAULT;
                                }
                            }
                            continue;
                        }
                    }
                    // If the burst stopped strictly before `max_burst` (and `dma_cap`) without a
                    // backward-branch idle check, and either RSP isn't chunked-running or RSP has
                    // already reached a non-quiet op / isn't just mid-debt, fall straight into
                    // `step_for_parallel` instead of looping back for a wasted `done=0` burst!
                    let capped_by_dma = rsp_mode != 0 && rsp_dma_rem > 1 && done == u64::from(rsp_dma_rem - 1);
                    if done == max_burst
                        || capped_by_dma
                        || (self.cpu_jit_active && self.cpu_jit.is_loop_header(self.cpu.pc))
                    {
                        continue;
                    }
                    if rsp_mode == 2 {
                        let cart = self.cartridge.as_deref().unwrap();
                        if rsp::Rsp::instr_quiet_no_dpc(cart.rsp.fetch_pc())
                            && self.cpu.pc.wrapping_sub(0xFFFF_FFFF_8000_0000) < 0x4000_0000
                        {
                            // Could be either an instruction bailout OR `safe <= debt`; check if
                            // RSP still has safe steps after debt — if not, fall through to step!
                            let p = (self.cpu.pc as usize) & 0x1FFF_FFFF;
                            if p + 4 <= self.ram.len() {
                                let w = u32::from_be_bytes([
                                    self.ram[p],
                                    self.ram[p + 1],
                                    self.ram[p + 2],
                                    self.ram[p + 3],
                                ]);
                                let op = w >> 26;
                                // Only skip falling through if next PC looks like a plain RAM op
                                // (i.e. burst exited at RSP `safe <= debt` boundary).
                                if op != 0x10 && !(0x20..=0x2E).contains(&op) && !(0x30..=0x3F).contains(&op) {
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            // When `max_burst > 0` and no non-quiet RSP burst ran, `safe_burst_steps()` +
            // `!rsp_blocks_burst` already proved no PI/SP/SI/AI DMA lands and no VI scanout
            // occurs on this tick. Re-check if `rsp_mode == 2` ran and may have switched batches.
            let (has_hazard, is_dma) = if (max_burst == 0 || rsp_mode == 2) && self.rdp_guard_active
            {
                self.step_device_rdp_hazard()
            } else {
                (false, false)
            };
            if has_hazard {
                match self.try_cancel_tiny_rdp_batch() {
                    Ok(true) => continue,
                    Ok(false) => {
                        if let Some(cart) = self.cartridge.as_deref_mut() {
                            if is_dma {
                                cart.rdp_queue.sync_is_readback = true;
                            }
                            cart.rdp_queue.need_sync = true;
                        }
                        return RDP_CHUNK_SYNC;
                    }
                    Err(()) => {
                        self.halt(Fault::Unmapped { pc: self.cpu.pc, addr: 0 });
                        self.par_frame.in_frame = false;
                        return RDP_CHUNK_FAULT;
                    }
                }
            }
            let suppress = if max_burst == 0
                && (!self.rdp_guard_active
                    || self.cartridge.as_deref().is_some_and(|c| !c.rdp_queue.gpu_mode))
            {
                self.step_suppresses_new_rdp_batch()
            } else {
                false
            };
            if suppress {
                if let Some(cart) = self.cartridge.as_deref_mut() {
                    cart.rdp_queue.no_new_batch = true;
                }
            }
            let prev_pc = self.cpu.pc;
            let step_res = self.step_for_parallel();
            if suppress {
                if let Some(cart) = self.cartridge.as_deref_mut() {
                    cart.rdp_queue.no_new_batch = false;
                }
            }
            self.sync_rdp_guard_flag();
            match step_res {
                Ok(true) => {
                    // Instruction hit `Trap::RdpSyncBarrier` before mutating state.
                    match self.try_cancel_tiny_rdp_batch() {
                        Ok(true) => continue,
                        Ok(false) => {
                            if let Some(cart) = self.cartridge.as_deref_mut() {
                                cart.rdp_queue.sync_is_readback = true;
                                cart.rdp_queue.need_sync = true;
                            }
                            return RDP_CHUNK_SYNC;
                        }
                        Err(()) => {
                            self.halt(Fault::Unmapped { pc: self.cpu.pc, addr: 0 });
                            self.par_frame.in_frame = false;
                            return RDP_CHUNK_FAULT;
                        }
                    }
                }
                Ok(false) => {
                    self.par_frame.skip_idle_pc = u64::MAX;
                    self.par_frame.calls += 1;
                    if self.par_frame.pending_clock_devices.is_some() {
                        if self
                            .cartridge
                            .as_deref()
                            .is_some_and(|c| c.rdp_queue.need_sync)
                        {
                            return RDP_CHUNK_SYNC;
                        }
                        return RDP_CHUNK_PUSH;
                    }
                    if let Some(cart) = self.cartridge.as_deref() {
                        if cart.rdp_queue.need_sync {
                            return RDP_CHUNK_SYNC;
                        }
                        if cart.rdp_queue.want_push {
                            return RDP_CHUNK_PUSH;
                        }
                    }
                    if fold_idle && !self.frame_done {
                        let pc = self.cpu.pc;
                        let back = prev_pc.wrapping_sub(pc);
                        if back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 {
                            match self.try_fold_idle_loop(pc, back, budget - self.par_frame.calls) {
                                Ok(folded) => {
                                    self.profile.idle_steps += folded;
                                    self.par_frame.calls += folded;
                                }
                                Err(_) => {
                                    self.par_frame.in_frame = false;
                                    return RDP_CHUNK_FAULT;
                                }
                            }
                        }
                    }
                }
                Err(_) => {
                    self.par_frame.in_frame = false;
                    return RDP_CHUNK_FAULT;
                }
            }
        }

        // Phase D: Frame finished — ensure any active worker batch is merged before returning.
        if self.rdp_guard_active {
            match self.try_cancel_tiny_rdp_batch() {
                Ok(true) => {}
                Ok(false) => {
                    if let Some(cart) = self.cartridge.as_deref_mut() {
                        cart.rdp_queue.need_sync = true;
                    }
                    return RDP_CHUNK_SYNC;
                }
                Err(()) => {
                    self.halt(Fault::Unmapped { pc: self.cpu.pc, addr: 0 });
                    self.par_frame.in_frame = false;
                    return RDP_CHUNK_FAULT;
                }
            }
        }
        let retired = self.cpu.steps.wrapping_sub(self.par_frame.start_steps);
        self.profile.cpu_steps = retired;
        self.par_frame.last_retired = retired;
        self.par_frame.in_frame = false;
        RDP_CHUNK_DONE
    }

    pub fn program_id(&self) -> u64 {
        self.program
    }
    pub fn fault(&self) -> Option<Fault> {
        self.fault
    }
    pub fn rsp_fault(&self) -> Option<rsp::RspFault> {
        self.rsp_fault
    }
    /// Return the active RSP IMEM hash if it has no attached wasm32 JIT module yet (`0` otherwise).
    pub fn rsp_jit_pending_hash(&self) -> u64 {
        self.cartridge
            .as_deref()
            .map_or(0, |c| c.rsp.jit_pending_hash())
    }

    /// Emit a valid wasm32 (`+simd128`) JIT module for the active RSP IMEM into an internal buffer
    /// and return its byte length (`0` if no cartridge is loaded).
    pub fn rsp_jit_emit(&mut self) -> usize {
        let Some(cart) = self.cartridge.as_deref_mut() else {
            return 0;
        };
        let cache = cart.rsp.jit_active_cache();
        rsp_jit::emit_wasm(&cache, &mut self.par_frame.rsp_jit_buf);
        self.par_frame.rsp_jit_buf.len()
    }

    /// Pointer to the Wasm module bytes emitted by the last [`Machine::rsp_jit_emit`] call.
    pub fn rsp_jit_buf_ptr(&self) -> *const u8 {
        self.par_frame.rsp_jit_buf.as_ptr()
    }

    /// Attach a compiled wasm32 `__indirect_function_table` index to the active RSP `ImemCache`.
    pub fn rsp_jit_attach(&mut self, table_idx: u32) {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.rsp.jit_attach(table_idx);
        }
    }

    /// Non-zero 64-bit content hash if a hot-region VR4300 Wasm JIT module is ready to compile.
    pub fn cpu_jit_pending_hash(&self) -> u64 {
        self.cpu_jit.pending_hash
    }

    /// Emit the pending single-module VR4300 Wasm JIT into an internal buffer and return byte len.
    pub fn cpu_jit_emit(&mut self) -> usize {
        self.cpu_jit.emit_pending(&self.ram)
    }

    /// Pointer to the Wasm module bytes emitted by the last [`Machine::cpu_jit_emit`] call.
    pub fn cpu_jit_buf_ptr(&self) -> *const u8 {
        self.cpu_jit.buf.as_ptr()
    }

    /// Attach a compiled wasm32 `__indirect_function_table` index for the VR4300 JIT module.
    pub fn cpu_jit_attach(&mut self, table_idx: u32) -> bool {
        let ok = self
            .cpu_jit
            .attach(table_idx, &self.ram, &self.dirty, &mut self.icache);
        if ok {
            self.cpu_jit_active = true;
        }
        ok
    }

    /// Diagnostic counters for the VR4300 JIT. Fields 0–6 are module hits,
    /// misses, Wasm steps, interpreter steps, pages, blocks and recompiles.
    /// 7–14 count exit reasons. 15–22 are lifetime entries, refills, bridges,
    /// bridge steps, aborts, parks, resumes and cross-chunk resumes.
    pub fn cpu_jit_diag(&self, field: u32) -> u64 {
        match field {
            0 => u64::from(self.cpu_jit.hits),
            1 => u64::from(self.cpu_jit.misses),
            2 => self.cpu_jit.jit_steps,
            3 => self.cpu.steps.saturating_sub(self.cpu_jit.jit_steps),
            4 => self.cpu_jit.active_pages.len() as u64,
            5 => u64::from(self.cpu_jit.active_blocks),
            6 => u64::from(self.cpu_jit.recompiles),
            7..=14 => u64::from(self.cpu_jit.exit_counts[(field - 7) as usize]),
            15 => self.cpu_jit.residency.entries,
            16 => self.cpu_jit.residency.refills,
            17 => self.cpu_jit.residency.bridges,
            18 => self.cpu_jit.residency.bridge_steps,
            19 => self.cpu_jit.residency.aborts,
            20 => self.cpu_jit.residency.parks,
            21 => self.cpu_jit.residency.resumes,
            22 => self.cpu_jit.residency.cross_chunk,
            _ => 0,
        }
    }

    /// Runtime helper imported by compiled VR4300 JIT modules (`e.f`): execute one COP1 op.
    /// Returns `0` on success, `1` on exception/unimplemented (triggers clean side-exit).
    #[cold]
    #[inline(never)]
    pub(crate) fn cpu_jit_fpu(&mut self, word: u32, fr: bool) -> i32 {
        let Some(cart) = self.cartridge.as_deref_mut() else {
            return 1;
        };
        if cart.fpu.exec_op_burst(word, fr) { 0 } else { 1 }
    }

    /// Runtime helper imported by compiled VR4300 JIT modules (`e.d`): execute 64-bit `DMULT..DDIVU`.
    #[cold]
    #[inline(never)]
    pub(crate) fn cpu_jit_muldiv(&self, funct: u32, rs: usize, rt: usize) -> (u64, u64) {
        muldiv(funct, self.cpu.gpr[rs & 31], self.cpu.gpr[rt & 31])
    }

    /// Runtime helper imported by compiled VR4300 JIT modules (`e.s`): slow-path RAM store
    /// when `safe_store_map[phys >> SAFE_MAP_SHIFT] == 0`. Returns `0` = committed, `1` = hazard BEFORE store
    /// (side-exit), `2` = committed to a compiled code page (exit cleanly at next PC).
    #[cold]
    #[inline(never)]
    pub(crate) fn cpu_jit_store_slow(&mut self, phys: u32, bytes: u32, val: u64) -> i32 {
        let p = phys as usize;
        let pg = p >> 12;
        if let Some(cart) = self.cartridge.as_deref() {
            if cart.rsp.pace_guard_hits(p) {
                return 1;
            }
            if let Some((a, l)) = cart.audio.state.dma_dram_range() {
                let lo = a & !7;
                let hi = (a + l + 7) & !7;
                if p.wrapping_sub(lo) < (hi - lo) {
                    return 1;
                }
            }
            if self.rdp_guard_active {
                let q = &cart.rdp_queue;
                if p.wrapping_sub(q.guard_c_lo) < q.guard_c_len
                    || (q.guard_z_len != 0 && p.wrapping_sub(q.guard_z_lo) < q.guard_z_len)
                {
                    return 1;
                }
            }
        }
        match bytes {
            1 => self.ram[p] = val as u8,
            2 => self.ram[p..p + 2].copy_from_slice(&(val as u16).to_be_bytes()),
            4 => self.ram[p..p + 4].copy_from_slice(&(val as u32).to_be_bytes()),
            8 => self.ram[p..p + 8].copy_from_slice(&val.to_be_bytes()),
            _ => return 1,
        }
        let words = if bytes == 8 { 2 } else { 1 };
        let jit_watched = self.dirty.is_jit_watched(pg);
        let (not_code_clean, hit_jit) = self.dirty.mark_store_if_not_code(p, words);
        if hit_jit {
            if !not_code_clean {
                let wlen = self.ram.len() >> 2;
                let wmask = wlen - 1;
                let ram4 = unsafe {
                    core::slice::from_raw_parts(self.ram.as_ptr() as *const [u8; 4], wlen)
                };
                let (ic_p2s, _, _, ic_pages, _, _, _) = self.icache.split_mut();
                pages::ICache::sync_store(ic_p2s, ic_pages, p, words, ram4, wmask);
            }
            return 2;
        }
        // Safe to clear `code_clean` from Wasm JIT (never inside `ram_burst`), eliminating
        // repeated host calls when decompressing/writing into former ICache pages or mixed
        // `.text+.data` pages; any future `ram_burst` fetch on `pg` refills from live RAM.
        if !not_code_clean {
            self.dirty.clear_code_clean(pg);
            self.dirty.bump_code_epoch();
        }
        let mut hazard_free = true;
        if let Some(cart) = self.cartridge.as_deref() {
            if cart.rsp.pace_guard_overlaps_page(pg) {
                hazard_free = false;
            }
            if hazard_free {
                if let Some((a, l)) = cart.audio.state.dma_dram_range() {
                    let lo = a & !7;
                    let hi = (a + l + 7) & !7;
                    let ai_pg_lo = lo >> 12;
                    let ai_pg_hi = (hi - 1) >> 12;
                    if pg >= ai_pg_lo && pg <= ai_pg_hi {
                        hazard_free = false;
                    }
                }
            }
            if hazard_free && self.rdp_guard_active {
                let q = &cart.rdp_queue;
                let pp = pg << 12;
                if (pp < q.guard_c_lo + q.guard_c_len && q.guard_c_lo < pp + 4096)
                    || (q.guard_z_len != 0
                        && pp < q.guard_z_lo + q.guard_z_len
                        && q.guard_z_lo < pp + 4096)
                {
                    hazard_free = false;
                }
            }
        }
        if hazard_free && pg < vr4300_jit::SAFE_MAP_PAGES {
            let base_sub = pg * vr4300_jit::SAFE_MAP_SUBS_PER_PAGE;
            if !jit_watched {
                self.cpu_jit.safe_store_map[base_sub..base_sub + vr4300_jit::SAFE_MAP_SUBS_PER_PAGE]
                    .fill(1);
            } else if let Some(&mask) = self.cpu_jit.watched_phys_mask(pg) {
                let words_per_sub = 16 / vr4300_jit::SAFE_MAP_SUBS_PER_PAGE;
                for sub in 0..vr4300_jit::SAFE_MAP_SUBS_PER_PAGE {
                    let mut bits = 0u64;
                    for k in 0..words_per_sub {
                        bits |= mask[sub * words_per_sub + k];
                    }
                    if bits == 0 {
                        self.cpu_jit.safe_store_map[base_sub + sub] = 1;
                    }
                }
            }
        }
        0
    }

    /// Tier 1 never observes pinned GPRs. Only Wasm work consumes this grant,
    /// even after several interpreter bridges in the same invocation.
    #[cfg(any(test, target_arch = "wasm32"))]
    pub(crate) fn cpu_jit_rsp_refill(&mut self, cur_rem: u32, need: u32) -> u32 {
        let jit = &mut self.cpu_jit;
        // SAFETY: try_run_cpu_jit holds the taken Arc across the synchronous
        // Wasm call. Neither tier may replace IMEM or retain the borrow.
        let Some(cache) = (unsafe { (jit.rsp_cache_ptr as *const rsp::ImemCache).as_ref() }) else {
            return cur_rem;
        };
        jit.residency.refills += 1;
        let retired = jit.rsp_chunk_rem - cur_rem;
        jit.wasm_done += retired;
        let horizon = jit.rsp_rem_cap - jit.wasm_done - jit.bridge_done;
        let grant = if horizon >= need {
            self.pace_refill(cache, retired, need, horizon)
        } else {
            self.pace_note(retired);
            0
        };
        self.cpu_jit.rsp_chunk_rem = grant;
        grant
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline(never)]
    fn cpu_jit_cpu_only(&mut self, steps: u32, suppress_traps: bool) -> (u32, u64) {
        let saved_jit = self.cpu_jit_active;
        if suppress_traps {
            self.cpu_jit_active = false;
        }
        let n = u64::from(steps);
        let (done, prev) = if self.rdp_guard_active {
            self.run_ram_burst_guarded(n, false, u64::MAX)
        } else if self.cartridge.as_deref().unwrap().tlb.has_active_mappings()
            || self.cpu.pc.wrapping_sub(0xFFFF_FFFF_8000_0000) >= 0x4000_0000
        {
            self.run_ram_burst_tlb(n, false, u64::MAX)
        } else {
            self.run_ram_burst(n, false, u64::MAX)
        };
        if suppress_traps {
            self.cpu_jit_active = saved_jit;
        }
        (done as u32, prev)
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    #[cold]
    #[inline(never)]
    fn cpu_jit_abort(&mut self, cache: &rsp::ImemCache, done: u32) {
        self.cpu_jit.residency.aborts += 1;
        self.pace_abort(cache, done);
    }

    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline(never)]
    fn cpu_jit_drain(&mut self, cache: &rsp::ImemCache, prev: u64) -> (u32, u64) {
        if self.pace_lag() != 0 {
            let lag = self.pace_lag();
            let (done, last) = self.cpu_jit_cpu_only(lag, true);
            if done == lag {
                self.pace_note(done);
                self.pace_commit(cache);
            } else {
                self.cpu_jit_abort(cache, done);
            }
            return (done, if done == 0 { prev } else { last });
        }
        self.pace_commit(cache);
        (0, prev)
    }

    /// Run `lag` CPU-only steps plus an optional paired barrier tick (saving/restoring
    /// VI/SI/AI clocks if the barrier RSP tick faults). Returns `(done, last_pc, ok_to_continue)`.
    #[cfg(any(test, target_arch = "wasm32"))]
    #[cold]
    #[inline(never)]
    fn cpu_jit_bridge_barrier_step(
        &mut self,
        cache: &rsp::ImemCache,
        lag: u32,
        pair: bool,
        guard: bool,
    ) -> (u32, u64, bool) {
        // A faulting tick commits Count, PI and DP but skips AI, SI and VI.
        // Keep just the latter clocks, never a copy of RAM or PCM.
        let clocks = pair.then(|| {
            let vi = &self.video.as_ref().unwrap().state;
            let si = self.serial.as_ref().filter(|s| s.remaining() > 0).cloned();
            let ai = &self.cartridge.as_ref().unwrap().audio;
            (vi.phase, vi.v_current, si, ai.state.clone(), ai.pcm.len(), ai.pcm_rate)
        });
        let (done, last) = self.cpu_jit_cpu_only(lag + u32::from(pair), true);
        if done < lag {
            if done == 0
                || !self.can_enter_cpu_jit()
                || self.cpu_jit.lookup_vpc(self.cpu.pc).is_none()
            {
                self.cpu_jit_abort(cache, done);
                return (done, last, false);
            }
            self.pace_note(done);
            return (done, last, true);
        }
        if lag != 0 {
            self.pace_note(lag);
            self.pace_commit(cache);
        }
        if done > lag {
            let outcome = self.pace_barrier_tick(cache, last, guard);
            if matches!(outcome, pace::BarrierOutcome::Fault) {
                let (phase, line, si, audio, len, rate) = clocks.unwrap();
                let v = self.video.as_mut().unwrap();
                v.state.phase = phase;
                v.state.v_current = line;
                if lag != 0 {
                    v.advance_lines(u64::from(lag));
                }
                if let Some(mut si) = si {
                    if lag != 0 {
                        si.advance_idle(lag);
                    }
                    self.serial = Some(si);
                }
                let ai = &mut self.cartridge.as_mut().unwrap().audio;
                ai.state = audio;
                ai.pcm.truncate(len);
                ai.pcm_rate = rate;
                if lag != 0 {
                    ai.advance(u64::from(lag), &self.ram, &mut 0);
                }
            }
            if !matches!(outcome, pace::BarrierOutcome::Continue) {
                return (done, last, false);
            }
        }
        (done, last, done != 0)
    }

    /// Tier 2 is called only at an atomic block boundary, immediately after a
    /// short Tier 1 grant. No detach, LUT rebuild or cache replacement is
    /// legal while the generated function still holds its pointers.
    // @ref LLP 0002#d1
    #[cfg(any(test, target_arch = "wasm32"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn cpu_jit_bridge(&mut self, cur_rem: u32) -> u32 {
        let jit = &mut self.cpu_jit;
        // SAFETY: same synchronous taken-cache lifetime as cpu_jit_rsp_refill.
        let Some(cache) = (unsafe { (jit.rsp_cache_ptr as *const rsp::ImemCache).as_ref() }) else {
            return 0;
        };
        debug_assert_eq!(cur_rem, jit.rsp_chunk_rem);
        jit.residency.bridges += 1;
        let ctx = jit.ctx;
        self.cpu.pc = ctx.pc;
        self.cpu.next_pc = ctx.pc.wrapping_add(4);
        self.cpu.hi = ctx.hi;
        self.cpu.lo = ctx.lo;
        self.system.as_mut().unwrap().status = ctx.cop0_status;
        let pending = jit.wasm_done - jit.wasm_committed;
        jit.wasm_committed = jit.wasm_done;
        let mut horizon = jit.rsp_rem_cap - jit.wasm_done - jit.bridge_done;
        self.commit_burst_clocks(u64::from(pending), false);
        let steps0 = self.cpu.steps;
        let mut prev = ctx.prev_pc;
        let guard = self.rdp_guard_active;
        let generation = self.cartridge.as_deref().unwrap().tlb.cache_gen();
        let mut resume = 0;
        for _ in 0..6 {
            if horizon == 0 {
                break;
            }
            let lag = self.pace_lag();
            if lag == 0 && !self.pace_in_step() {
                self.pace_commit(cache);
            }
            let barrier = self.pace_at_barrier();
            let (done, last) = if lag != 0 || barrier {
                let pair = lag < horizon && barrier && self.pace_can_barrier_step(guard);
                if lag == 0 && !pair {
                    break;
                }
                let (done, last, ok) = self.cpu_jit_bridge_barrier_step(cache, lag, pair, guard);
                if !ok {
                    if done != 0 {
                        prev = last;
                    }
                    break;
                }
                (done, last)
            } else {
                // Fast zero-handoff quiet stretch: plan ONE grant directly in `self.rsp_pace`,
                // then run plain `cpu_jit_cpu_only(grant, false)` so `ram_burst` stops
                // immediately at the next compiled loop header with zero extra snapshot copy!
                let grant = self.pace_refill(cache, 0, 16, horizon);
                if grant == 0 {
                    if !self.pace_can_barrier_step(guard) {
                        break;
                    }
                    let (done, last, ok) = self.cpu_jit_bridge_barrier_step(cache, 0, true, guard);
                    if !ok {
                        if done != 0 {
                            prev = last;
                        }
                        break;
                    }
                    (done, last)
                } else {
                    let (done, last) = self.cpu_jit_cpu_only(grant, false);
                    if done == 0 {
                        if self.pace_lag() != 0 {
                            self.cpu_jit_abort(cache, 0);
                        } else {
                            self.pace_commit(cache);
                        }
                        break;
                    }
                    if done < grant {
                        if self.can_enter_cpu_jit()
                            && self.cpu_jit.lookup_vpc(self.cpu.pc).is_some()
                        {
                            self.pace_note(done);
                        } else {
                            self.cpu_jit_abort(cache, done);
                            prev = last;
                            break;
                        }
                    } else {
                        self.pace_note(done);
                        self.pace_commit(cache);
                    }
                    (done, last)
                }
            };
            if done == 0 {
                break;
            }
            prev = last;
            horizon -= done;
            let cart = self.cartridge.as_deref().unwrap();
            let q = &cart.rdp_queue;
            if q.active != guard || q.need_sync || q.want_push || horizon < 24 || cart.tlb.cache_gen() != generation {
                break;
            }
            if self.frame_done || self.fault.is_some()
                || !cart.rsp.is_active() || cart.rsp.halted() || cart.rsp.single_step()
                || self.system.as_ref().unwrap().interrupt_pending()
                || self.dirty.jit_epoch() != self.cpu_jit.jit_check_epoch
                || (guard && (q.guard_c_lo as u32 != ctx.rdp_c_lo
                    || q.guard_c_len as u32 != ctx.rdp_c_len
                    || q.guard_z_lo as u32 != ctx.rdp_z_lo
                    || q.guard_z_len as u32 != ctx.rdp_z_len))
            {
                break;
            }
            // A paired tick can leave the CPU between a branch and its slot.
            // Interpret through the slot, never dispatch it as a new block.
            if self.system.as_ref().unwrap().delay {
                continue;
            }
            if !self.can_enter_cpu_jit() {
                break;
            }
            if let Some(target) = self.cpu_jit.lookup_vpc(self.cpu.pc) {
                if self.cpu_jit.bridge_mask & (1 << ((target >> 10) & 63)) == 0 {
                    break;
                }
                let need = ((target >> 16) & 255).max(2);
                let grant = self.pace_refill(cache, 0, need, horizon);
                if grant >= need.max(24) {
                    resume = grant;
                    self.cpu_jit.record_resume(ctx.pc, target);
                    break;
                }
            }
        }
        if resume == 0 {
            self.sync_rdp_guard_flag();
            let lag = self.pace_lag();
            if lag != 0 {
                let can_drain = lag <= horizon
                    && !self.frame_done
                    && self.fault.is_none()
                    && !self.system.as_ref().unwrap().interrupt_pending()
                    && {
                        let cart = self.cartridge.as_deref().unwrap();
                        let q = &cart.rdp_queue;
                        q.active == guard
                            && !q.need_sync
                            && !q.want_push
                            && cart.rsp.is_active()
                            && !cart.rsp.halted()
                            && !cart.rsp.single_step()
                    };
                if can_drain {
                    let (drained, last) = self.cpu_jit_drain(cache, prev);
                    if drained != 0 {
                        prev = last;
                    }
                } else {
                    self.cpu_jit_abort(cache, 0);
                }
            } else {
                self.pace_commit(cache);
            }
        }
        let delta = self.cpu.steps.wrapping_sub(steps0) as u32;
        let jit = &mut self.cpu_jit;
        jit.bridge_done += delta;
        jit.residency.bridge_steps += u64::from(delta);
        jit.rsp_chunk_rem = resume;
        let sys = self.system.as_ref().unwrap();
        jit.ctx.pc = self.cpu.pc;
        jit.ctx.next_pc = self.cpu.next_pc;
        jit.ctx.in_delay = u32::from(sys.delay);
        jit.ctx.prev_pc = prev;
        jit.ctx.hi = self.cpu.hi;
        jit.ctx.lo = self.cpu.lo;
        jit.ctx.cop0_status = sys.status;
        jit.ctx.cop0_cause = sys.cause;
        jit.ctx.cop0_compare = sys.compare;
        jit.ctx.cop0_epc = sys.epc as u32;
        jit.ctx.cop0_count = ctx.cop0_count.wrapping_add(delta);
        resume
    }

    /// Runtime helper imported by compiled VR4300 JIT modules (`e.x`): execute rare burst-safe ops
    /// (`CFC1`/`CTC1`, `MFC0`/`MTC0 STATUS`, `LWL`/`LWR`/`SWL`/`SWR`).
    /// Returns `0` = ok, `1` = bailout BEFORE side-effects, `2` = self-mod code store committed.
    #[cold]
    #[inline(never)]
    pub(crate) fn cpu_jit_misc(&mut self, raw_lo: u32, raw_hi: u32, cur_done: u32) -> i32 {
        let tag = raw_lo & 0xFF;
        let a = ((raw_lo >> 8) & 31) as usize;
        let b = ((raw_lo >> 16) & 31) as usize;
        let c = ((raw_lo >> 24) & 31) as usize;
        let imm = raw_hi;
        match tag {
            32 => {
                // CFC1 (b=2) / CTC1 (b=6)
                let Some(cart) = self.cartridge.as_deref_mut() else {
                    return 1;
                };
                if b == 2 {
                    if a != 0 {
                        self.cpu.gpr[a] = sext32(u64::from(cart.fpu.cfc1(c)));
                    }
                    0
                } else {
                    let old_fcsr = cart.fpu.fcsr;
                    cart.fpu.ctc1(c, self.cpu.gpr[a] as u32);
                    if cart.fpu.exception_pending() {
                        cart.fpu.fcsr = old_fcsr;
                        1
                    } else {
                        0
                    }
                }
            }
            76 => {
                // MFC0 CONTEXT/COUNT/COMPARE/STATUS/CAUSE/EPC (c==0) or MTC0 STATUS (c==1, b==12);
                // other COP0 mutations (MTC0 != STATUS, TLBWR, ERET) side-exit to the interpreter.
                let Some(sys) = self.system.as_mut() else {
                    return 1;
                };
                if c == 0 {
                    let v = match b {
                        4 => {
                            let Some(cart) = self.cartridge.as_deref() else {
                                return 1;
                            };
                            cart.tlb.context as u32
                        }
                        9 => self.cpu_jit.ctx.cop0_count.wrapping_add(cur_done),
                        11 => sys.compare,
                        12 => sys.status,
                        13 => sys.cause,
                        14 => sys.epc as u32,
                        _ => return 1,
                    };
                    if a != 0 {
                        self.cpu.gpr[a] = sext32(u64::from(v));
                    }
                    0
                } else {
                    1
                }
            }
            77 | 78 => {
                // LWL (77) / LWR (78)
                let addr = self.cpu.gpr[b].wrapping_add(imm as i32 as i64 as u64);
                let aligned = addr & !3;
                let rel = aligned.wrapping_sub(0xFFFF_FFFF_8000_0000);
                let masked = rel & !0x2000_0000;
                let ram_len = self.ram.len();
                if (masked & (!(ram_len as u64 - 1) | 3)) != 0 {
                    return 1;
                }
                let p = masked as usize;
                if self.rdp_guard_active {
                    let q = &self.cartridge.as_deref().unwrap().rdp_queue;
                    if p.wrapping_sub(q.guard_c_lo) < q.guard_c_len
                        || (q.guard_z_len != 0 && p.wrapping_sub(q.guard_z_lo) < q.guard_z_len)
                    {
                        return 1;
                    }
                }
                if a != 0 {
                    let m = u32::from_be_bytes([
                        self.ram[p],
                        self.ram[p + 1],
                        self.ram[p + 2],
                        self.ram[p + 3],
                    ]);
                    self.cpu.gpr[a] = if tag == 77 {
                        lwl(self.cpu.gpr[a], m, addr as u32 & 3)
                    } else {
                        lwr(self.cpu.gpr[a], m, addr as u32 & 3)
                    };
                }
                0
            }
            79 | 80 => {
                // SWL (79) / SWR (80)
                let addr = self.cpu.gpr[b].wrapping_add(imm as i32 as i64 as u64);
                let aligned = addr & !3;
                let rel = aligned.wrapping_sub(0xFFFF_FFFF_8000_0000);
                let masked = rel & !0x2000_0000;
                let ram_len = self.ram.len();
                if (masked & (!(ram_len as u64 - 1) | 3)) != 0 {
                    return 1;
                }
                let p = masked as usize;
                let m = u32::from_be_bytes([
                    self.ram[p],
                    self.ram[p + 1],
                    self.ram[p + 2],
                    self.ram[p + 3],
                ]);
                let v = if tag == 79 {
                    swl(self.cpu.gpr[a], m, addr as u32 & 3)
                } else {
                    swr(self.cpu.gpr[a], m, addr as u32 & 3)
                };
                self.cpu_jit_store_slow(p as u32, 4, u64::from(v))
            }
            _ => 1,
        }
    }

    #[inline(never)]
    fn sample_cpu_jit_pc(&mut self, pc: u64, weight: u32, rsp_idle: bool) {
        if let Some(p) = self.translate_readonly(pc, 4) {
            let pp = (p as usize) & !0xFFF;
            if pp + 4096 <= self.ram.len() {
                self.cpu_jit.sample_pc(pc, pp, weight, rsp_idle);
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn step_cpu_jit_burst(
        &mut self,
        cur_target: u32,
        max_burst: u64,
        rsp_mode: u8,
        rsp_dma_rem: u32,
        fold_idle: bool,
        budget: u64,
    ) -> u8 {
        if self.cartridge.is_none() {
            return 0;
        }
        let jit_cap = if rsp_mode == 1 {
            if rsp_dma_rem > 1 {
                max_burst.min(u64::from(rsp_dma_rem - 1))
            } else {
                max_burst
            }
        } else {
            max_burst
        };
        let (jit_done, jit_prev_pc) = if rsp_mode == 2 {
            let cache = {
                let cart = self.cartridge.as_deref_mut().unwrap();
                cart.sync_rsp_dpc_regs();
                cart.rsp.take_imem_cache()
            };
            let res = self.try_run_cpu_jit(
                cur_target,
                jit_cap,
                fold_idle,
                self.par_frame.skip_idle_pc,
                self.rdp_guard_active,
                Some(&cache),
            );
            if res.0 == 0 && !self.pace_in_step() {
                self.cpu_jit_abort(&cache, 0);
            }
            self.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(cache);
            res
        } else {
            let res = self.try_run_cpu_jit(
                cur_target,
                jit_cap,
                fold_idle,
                self.par_frame.skip_idle_pc,
                self.rdp_guard_active,
                None,
            );
            if rsp_mode == 1 && res.0 > 0 {
                self.cartridge
                    .as_deref_mut()
                    .unwrap()
                    .rsp
                    .advance_dma_countdown(res.0 as u32);
            }
            res
        };
        if jit_done == 0 {
            return 0;
        }
        self.par_frame.calls += jit_done;
        if self.fault.is_some() {
            self.par_frame.in_frame = false;
            return 2;
        }
        if rsp_mode == 2 && self.cpu_jit.ctx.exit_reason == 7 {
            return 1;
        }
        if fold_idle {
            let pc = self.cpu.pc;
            let back = jit_prev_pc.wrapping_sub(pc);
            if pc != self.par_frame.skip_idle_pc
                && back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4
            {
                match self.try_fold_idle_loop(pc, back, budget - self.par_frame.calls) {
                    Ok(folded) => {
                        if folded > 0 {
                            self.profile.idle_steps += folded;
                            self.par_frame.calls += folded;
                            self.par_frame.skip_idle_pc = u64::MAX;
                        } else {
                            self.par_frame.skip_idle_pc = pc;
                        }
                    }
                    Err(_) => {
                        self.par_frame.in_frame = false;
                        return 2;
                    }
                }
            }
        }
        1
    }

    /// Cheap pre-check matching `try_run_cpu_jit`'s delay/COP0 status gates so callers
    /// skip `lookup_vpc` (and false miss accounting) when `CU1=0`, `FR` mismatches, or
    /// `delay` is set (preserving `rdp_guard_seen` inside `try_run_cpu_jit`).
    #[cfg(any(test, target_arch = "wasm32"))]
    #[inline(always)]
    fn can_enter_cpu_jit(&self) -> bool {
        if self.system.as_ref().is_some_and(|s| s.delay) {
            return false;
        }
        let init_status = self.system.as_ref().map_or(0, |s| s.status);
        let cu1_init = (init_status & cop0::CU1 != 0) || (init_status == cop0::STATUS_RESET);
        let fpu_fr = (init_status & cop0::FR != 0) || (init_status == cop0::STATUS_RESET);
        cu1_init
            && self.cpu_jit.active_fpu_fr == fpu_fr
            && (self.cpu_jit.active_has_tlb
                || !self.cartridge.as_deref().is_some_and(|c| c.tlb.has_active_mappings()))
    }

    /// Execute up to `max_steps` through the attached single-module VR4300 Wasm JIT when
    /// `self.cpu.pc` matches a compiled hot-loop leader. When `rsp_cache` is `Some`,
    /// refills RSP chunks in-place via `e.r` (`oc_cpu_jit_rsp_refill`) without exiting Wasm!
    #[cfg(target_arch = "wasm32")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn try_run_cpu_jit(
        &mut self,
        cur_target: u32,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        rdp_guard: bool,
        rsp_cache: Option<&rsp::ImemCache>,
    ) -> (u64, u64) {
        let fn_idx = self.cpu_jit.fn_idx;
        if fn_idx == 0 || max_steps < 2 {
            return (0, self.cpu.pc);
        }
        if rdp_guard && !self.cpu_jit.active_has_rdp_guard {
            self.cpu_jit.rdp_guard_seen = true;
            return (0, self.cpu.pc);
        }
        if self.system.as_ref().is_some_and(|s| s.delay) {
            return (0, self.cpu.pc);
        }
        let init_status = self.system.as_ref().map_or(0, |s| s.status);
        let cu1_init = (init_status & cop0::CU1 != 0) || (init_status == cop0::STATUS_RESET);
        let fpu_fr = (init_status & cop0::FR != 0) || (init_status == cop0::STATUS_RESET);
        if !cu1_init
            || self.cpu_jit.active_fpu_fr != fpu_fr
            || (!self.cpu_jit.active_has_tlb
                && self.cartridge.as_deref().is_some_and(|c| c.tlb.has_active_mappings()))
        {
            return (0, self.cpu.pc);
        }
        if !self.cpu_jit.check_pages_clean(&self.dirty) {
            self.icache.clear_jit_traps(&mut self.cpu_jit.jit_traps, &self.ram);
            self.icache.invalidate_v2s();
            self.cpu_jit_active = false;
            self.cpu_jit_collecting = self.cpu_jit.collecting;
            return (0, self.cpu.pc);
        }
        let pc = self.cpu.pc;
        let mut tlb_mask = if !self.cpu_jit.active_has_tlb {
            u64::MAX
        } else {
            let tlb_opt = self.cartridge.as_deref().map(|c| &*c.tlb);
            self.cpu_jit.refresh_tlb_mask(tlb_opt)
        };

        let (rdp_c_lo, rdp_c_len, rdp_z_lo, rdp_z_len) = if rdp_guard {
            let (c_lo, c_len, z_lo, z_len) = {
                let q = &self.cartridge.as_deref().unwrap().rdp_queue;
                (q.guard_c_lo, q.guard_c_len, q.guard_z_lo, q.guard_z_len)
            };
            tlb_mask &= self.cpu_jit.rdp_safe_mask(c_lo, c_len, z_lo, z_len);
            (c_lo, c_len, z_lo, z_len)
        } else {
            (0usize, 0usize, 0usize, 0usize)
        };

        let start_page = ((cur_target >> 10) & 63) as usize;
        if ((tlb_mask >> start_page) & 1) == 0 {
            return (0, pc);
        }

        let (ai_lo, ai_len) = self
            .cartridge
            .as_deref()
            .and_then(|c| c.audio.state.dma_dram_range())
            .unwrap_or((0, 0));
        self.cpu_jit.sync_safe_store_map(
            self.dirty.safe_store_gen(),
            self.ram.len(),
            rdp_c_lo,
            rdp_c_len,
            rdp_z_lo,
            rdp_z_len,
            ai_lo,
            ai_len,
        );

        let rem_cap = max_steps.min(u32::MAX as u64 - 1) as u32;
        let min_steps = ((cur_target >> 16) & 0xFF).max(2);
        if rem_cap < min_steps {
            return (0, pc);
        }
        self.cpu_jit.wasm_done = 0;
        self.cpu_jit.wasm_committed = 0;
        self.cpu_jit.bridge_done = 0;
        let (init_rem, has_rsp) = if let Some(cache) = rsp_cache {
            let chunk = self.pace_refill(cache, 0, min_steps, rem_cap);
            if chunk < min_steps {
                let lag = self.pace_lag();
                if lag != 0 {
                    let (drained, prev) = self.cpu_jit_drain(cache, pc);
                    self.cpu_jit.ctx.exit_reason = 0;
                    return (u64::from(drained), prev);
                }
                if !self.pace_in_step() {
                    self.pace_commit(cache);
                }
                return (0, pc);
            }
            self.cpu_jit.rsp_cache_ptr = cache as *const rsp::ImemCache as usize;
            self.cpu_jit.rsp_rem_cap = rem_cap;
            self.cpu_jit.rsp_chunk_rem = chunk;
            self.cpu_jit.bridge_mask = tlb_mask;
            (chunk, 1u32)
        } else {
            (rem_cap, 0u32)
        };

        let machine_ptr = self as *mut Machine as usize as u32;
        let gpr_ptr = self.cpu.gpr.as_mut_ptr() as usize as u32;
        let ram_ptr = self.ram.as_mut_ptr() as usize as u32;
        let fpu_ptr = self
            .cartridge
            .as_deref_mut()
            .map_or(0u32, |c| (&mut c.fpu as *mut fpu::Fpu) as usize as u32);
        if fpu_ptr == 0 {
            return (0, pc);
        }

        let (cop0_cause, cop0_compare, cop0_count, cop0_epc) = self
            .system
            .as_ref()
            .map_or((0, 0, 0, 0), |s| (s.cause, s.compare, s.count, s.epc as u32));
        let jit = &mut *self.cpu_jit;
        jit.ctx = vr4300_jit::CpuJitCtx {
            pc,
            next_pc: self.cpu.next_pc,
            prev_pc: pc,
            hi: self.cpu.hi,
            lo: self.cpu.lo,
            skip_idle_pc,
            machine: machine_ptr,
            rdp_c_lo: rdp_c_lo as u32,
            rdp_c_len: rdp_c_len as u32,
            rdp_z_lo: rdp_z_lo as u32,
            rdp_z_len: rdp_z_len as u32,
            stop_on_back: u32::from(stop_on_back_branch),
            in_delay: 0,
            self_mod: 0,
            fpu_flags: 1 | (u32::from(fpu_fr) << 1),
            exit_reason: 7,
            cop0_status: init_status,
            cop0_cause,
            cop0_compare,
            cop0_count,
            cop0_epc,
        };
        let ctx_ptr = (&mut jit.ctx as *mut vr4300_jit::CpuJitCtx) as usize as u32;
        let lut_ptr = jit.lut.as_ptr() as usize as u32;
        let safe_map_ptr = jit.safe_store_map.as_ptr() as usize as u32;
        let jit_fn: extern "C" fn(u32, u32, u32, u32, u32, u32, u32, u32, u64, u32) -> u32 =
            unsafe { core::mem::transmute(fn_idx as usize) };

        let new_rem = jit_fn(
            ctx_ptr,
            gpr_ptr,
            ram_ptr,
            lut_ptr,
            fpu_ptr,
            safe_map_ptr,
            cur_target,
            init_rem,
            tlb_mask,
            has_rsp,
        );

        let wasm_done = if rsp_cache.is_some() {
            self.cpu_jit.rsp_cache_ptr = 0;
            let retired = self.cpu_jit.rsp_chunk_rem - new_rem;
            self.pace_note(retired);
            self.cpu_jit.wasm_done + retired
        } else {
            init_rem - new_rem
        };
        let ctx = self.cpu_jit.ctx;
        let er = (ctx.exit_reason as usize).min(7);
        self.cpu_jit.exit_counts[er] = self.cpu_jit.exit_counts[er].saturating_add(1);
        self.cpu.hi = ctx.hi;
        self.cpu.lo = ctx.lo;
        self.cpu.pc = ctx.pc;
        self.cpu.next_pc = ctx.next_pc;
        if let Some(sys) = self.system.as_mut() {
            sys.status = ctx.cop0_status;
        }
        let pending = wasm_done - self.cpu_jit.wasm_committed;
        self.commit_burst_clocks(u64::from(pending), ctx.in_delay != 0);
        let (drained, prev) = if let Some(cache) = rsp_cache {
            self.cpu_jit_drain(cache, ctx.prev_pc)
        } else {
            (0, ctx.prev_pc)
        };
        let total = wasm_done + self.cpu_jit.bridge_done + drained;
        self.cpu_jit.hits = self.cpu_jit.hits.saturating_add(1);
        self.cpu_jit.residency.entries += 1;
        self.cpu_jit.jit_steps = self.cpu_jit.jit_steps.wrapping_add(u64::from(wasm_done));
        if ctx.self_mod != 0 {
            self.invalidate_cpu_jit();
            self.icache.invalidate_v2s();
        } else if self.cpu_jit.check_profitability() {
            self.cpu_jit.park(&self.ram, &self.dirty, &mut self.icache);
            self.cpu_jit_active = false;
            self.cpu_jit_collecting = false;
        }
        (u64::from(total), prev)
    }

    /// Enable or disable native nanosecond wall-clock subsystem profiling.
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
    }
    /// Whether wall-clock subsystem profiling is enabled.
    pub fn profiling(&self) -> bool {
        self.profiling
    }
    /// Per-subsystem counters and (when enabled on native) wall-clock timings from the last frame.
    pub fn frame_profile(&self) -> &FrameProfile {
        &self.profile
    }
    /// COP0 state, on machines made with [`Machine::new_system`].
    pub fn cop0(&self) -> Option<&Cop0> {
        self.system.as_ref()
    }
    /// Snapshot layout this machine writes: 2, 3 with system control, 4 with video, 5 with controllers, 6 with FP32, 7 with full RDRAM, 14 ([`CART_SNAPSHOT_FORMAT`]) with cartridge, RSP, COP1 FPU, AI, TLB and full RDP/TMEM.
    pub fn format(&self) -> u32 {
        if self.cartridge.is_some() {
            return CART_SNAPSHOT_FORMAT;
        }
        if self.ram.len() != RAM_SIZE {
            return RDRAM_SNAPSHOT_FORMAT;
        }
        if self.fpr.is_some() {
            return FLOAT_SNAPSHOT_FORMAT;
        }
        if self.serial.is_some() {
            return CONTROLLER_SNAPSHOT_FORMAT;
        }
        match (&self.system, &self.video) {
            (_, Some(_)) => VIDEO_SNAPSHOT_FORMAT,
            (Some(_), None) => SYSTEM_SNAPSHOT_FORMAT,
            (None, None) => SNAPSHOT_FORMAT,
        }
    }
    /// MI and VI state, on machines made with [`Machine::new_video`].
    pub fn vi(&self) -> Option<&ViState> {
        self.video.as_ref().map(|v| &v.state)
    }
    /// The picture the VI scanned out most recently. Output, not state: a
    /// restore clears it until the next scanout.
    pub fn picture(&self) -> Option<Picture<'_>> {
        self.video.as_ref().and_then(|v| v.picture())
    }
    /// Why the machine is halted, as host words `[kind, pc, detail, rsp]`.
    /// Kind: 0 running, 1 unimplemented instruction (detail = the word),
    /// 2 unmapped address, 3 unaligned address (detail = the address),
    /// 4 integer overflow, 5 frame step budget spent (pc = where it stopped,
    /// detail = the budget), 6 RSP fault, 7 stepped while already halted.
    /// `rsp` is zero or `kind << 56 | reg << 48 | pc << 32 | word`, with
    /// kind 1 unimplemented RSP instruction, 2 refused register write,
    /// 3 DMA out of range. Diagnostics only: never part of machine state.
    pub fn fault_words(&self) -> [u64; 4] {
        let rsp_word = |rf: rsp::RspFault| match rf {
            rsp::RspFault::Unimplemented { pc, instr } => {
                1 << 56 | u64::from(pc) << 32 | u64::from(instr)
            }
            rsp::RspFault::BadRegisterWrite { pc, reg, value } => {
                2 << 56 | u64::from(reg) << 48 | u64::from(pc) << 32 | u64::from(value)
            }
            rsp::RspFault::DmaOutOfRange => 3 << 56,
        };
        let pending = self.rsp_fault.map_or(0, rsp_word);
        match self.fault {
            None => [0, 0, 0, pending],
            Some(Fault::Unimplemented { pc, word }) => [1, pc, u64::from(word), pending],
            Some(Fault::Unmapped { pc, addr }) => [2, pc, addr, pending],
            Some(Fault::Unaligned { pc, addr }) => [3, pc, addr, pending],
            Some(Fault::Overflow { pc }) => [4, pc, 0, pending],
            Some(Fault::Budget { steps }) => [5, self.cpu.pc, steps, pending],
            Some(Fault::Rsp { pc, fault }) => [6, pc, 0, rsp_word(fault)],
            Some(Fault::Halted) => [7, self.cpu.pc, 0, pending],
        }
    }
    /// Why a video machine halted on something it does not model, while halted.
    pub fn unsupported(&self) -> Option<Unsupported> {
        self.fault?;
        self.video.as_ref().and_then(|v| v.unsupported)
    }
    /// Interleaved 16-bit signed stereo PCM emitted during the current frame.
    /// Output, not state: cleared on restore and at the start of each `step_frame`.
    pub fn audio_pcm(&self) -> &[i16] {
        self.cartridge
            .as_ref()
            .map_or(&[], |c| c.audio.pcm.as_slice())
    }
    /// Sample rate in Hz of [`Machine::audio_pcm`], or 0 when unconfigured.
    pub fn audio_rate(&self) -> u32 {
        self.cartridge.as_ref().map_or(0, |c| c.audio.pcm_rate)
    }
    /// True when COP1 is unusable on a cartridge machine (`Status.CU1 == 0`).
    /// Zero-IPL3 test cartridges remain at `STATUS_RESET` and stay exempt, matching `fpu_fr`.
    /// (VR4300 User's Manual ch. 6 "Coprocessor Unusable exception"; ares n64/cpu, ISC.)
    #[inline]
    fn cu1_unusable(&self) -> bool {
        let status = self.system.as_ref().map_or(0, |s| s.status);
        status & cop0::CU1 == 0 && status != cop0::STATUS_RESET
    }
    /// Effective COP0 Status.FR bit for VR4300 COP1 register addressing.
    /// Post-IPL3 cartridges default to FR=1 until guest code writes COP0 Status.
    #[inline]
    fn fpu_fr(&self) -> bool {
        let status = self.system.as_ref().map_or(0, |s| s.status);
        (status & cop0::FR != 0) || (status == cop0::STATUS_RESET)
    }
    /// Host readback of a modeled MI, VI, SI, PI, SP or AI register by physical address, with
    /// no side effects. Unlike the guest, the host may read every one of them.
    pub fn device_peek(&self, phys: u32) -> Option<u32> {
        let video = self.video.as_ref()?;
        if let Some(cart) = &self.cartridge {
            if let Some(v) = cart.rsp.peek_reg(phys) {
                return Some(v);
            }
            if let Some(v) = cart.audio.peek_reg(phys) {
                return Some(v);
            }
            if ((cartridge::PI_DRAM..cartridge::PI_DRAM + 0x40).contains(&phys) && phys % 4 == 0)
                || phys == vi::MI_MODE
                || ((rdp::START..=rdp::TMEM).contains(&phys) && phys % 4 == 0)
            {
                return cart.read(phys, 4, &video.state).map(|v| v as u32);
            }
        }
        video
            .read(phys, 4, true)
            .ok()
            .or_else(|| self.serial.as_ref()?.read(phys, &video.state))
    }

    /// Latch `pad` without running, for hosts that single-step into a frame.
    /// `step_frame` latches its own pad again, so pass the same one.
    pub fn latch(&mut self, pad: Pad) {
        self.pad = pad.word();
    }

    /// Latch `pad`, then run until the program stores to the frame-done register.
    /// Returns the instructions executed. More than `budget` step calls
    /// (instructions plus interrupt entries) faults the machine.
    pub fn step_frame(&mut self, pad: Pad, budget: u64) -> Result<u64, Fault> {
        self.run_frame(pad, budget, false)
    }

    /// Like [`Machine::step_frame`], with an optional exact idle-loop fast path
    /// that folds provably bit-identical side-effect-free spin iterations strictly
    /// before the next budget, timer, SI or VI event. Falls back to single stepping.
    pub fn step_frame_fast(&mut self, pad: Pad, budget: u64) -> Result<u64, Fault> {
        self.run_frame(pad, budget, true)
    }

    // @ref LLP 0001#d4 [constrained-by] — fast and plain paths must give identical results
    fn run_frame(&mut self, pad: Pad, budget: u64, fold_idle: bool) -> Result<u64, Fault> {
        if self.fault.is_some() {
            return Err(Fault::Halted);
        }
        self.pad = pad.word();
        self.frame_done = false;
        self.profile.reset();
        if let Some(cart) = &mut self.cartridge {
            cart.audio.clear_output();
            let init_status = self.system.as_ref().map_or(0, |s| s.status);
            let fpu_fr = (init_status & cop0::FR != 0) || (init_status == cop0::STATUS_RESET);
            #[cfg(target_arch = "wasm32")]
            {
                self.cpu_jit_active = self.cpu_jit.tick_park(&self.ram, &self.dirty, &mut self.icache);
            }
            self.cpu_jit.tlb_seen |= cart.tlb.has_active_mappings();
            self.cpu_jit_collecting = self.cpu_jit.on_frame_begin(
                &self.ram,
                fpu_fr,
                self.rdp_guard_active || cart.rdp_queue.enabled,
            );
        }
        let t_frame = self.profiling.then(profile::Stamp::now);
        let start = self.cpu.steps;
        let mut calls = 0u64;
        let mut skip_idle_pc = u64::MAX;
        while !self.frame_done {
            if calls == budget {
                let f = Fault::Budget { steps: budget };
                self.fault = Some(f);
                return Err(f);
            }
            let rsp_blocks_burst = self.cartridge.as_deref().is_some_and(|c| {
                c.rsp.is_active()
                    && (c.rsp.dma_remaining() == 1
                        || (!c.rsp.halted()
                            && (c.rsp.single_step()
                                || c.rsp.is_dma_full()
                                || !rsp::Rsp::instr_quiet_no_dpc(c.rsp.fetch_pc()))))
            });
            // Direct re-entry into verified `b .; nop` idle spin loop: avoids entering `ram_burst`
            // (taking/returning `ImemCache`, loading/saving TLB regs, committing 2-step burst) on
            // every single SP DMA / DPC_END wake while the CPU is sitting in the OS idle thread.
            if fold_idle
                && self.trivial_spin_pc != u64::MAX
                && self.dirty.code_epoch() == self.trivial_spin_epoch
                && self.cartridge.as_deref().map_or(0, |c| c.tlb.cache_gen()) == self.trivial_spin_tlb_gen
                && self.system.as_ref().is_some_and(|s| !s.interrupt_pending())
            {
                let pc_0 = self.trivial_spin_pc;
                let sys_delay = self.system.as_ref().unwrap().delay;
                let at0 = !sys_delay && self.cpu.pc == pc_0 && self.cpu.next_pc == pc_0.wrapping_add(4);
                let at1 = sys_delay && self.cpu.pc == pc_0.wrapping_add(4) && self.cpu.next_pc == pc_0;
                if at0 || at1 {
                    let folded = self.fold_trivial_spin(budget - calls)?;
                    if folded > 0 {
                        self.profile.idle_steps += folded;
                        calls += folded;
                        skip_idle_pc = u64::MAX;
                        continue;
                    }
                    if rsp_blocks_burst
                        && self.cartridge.is_some()
                        && self.video.is_some()
                        && !self.rdp_guard_overlaps(self.trivial_spin_phys, 8)
                    {
                        let cur_pc = self.cpu.pc;
                        if at0 {
                            self.cpu.pc = pc_0.wrapping_add(4);
                            self.cpu.next_pc = pc_0;
                        } else {
                            self.cpu.pc = pc_0;
                            self.cpu.next_pc = pc_0.wrapping_add(4);
                        }
                        self.cpu.steps = self.cpu.steps.wrapping_add(1);
                        let sys = self.system.as_mut().unwrap();
                        sys.delay = at0;
                        sys.tick_one();
                        let v = self.video.as_mut().unwrap();
                        if let Err(f) = clock_devices(
                            v,
                            &mut self.cartridge,
                            &mut self.serial,
                            sys,
                            &mut self.ram,
                            &self.dirty,
                            &mut self.frame_done,
                            &mut self.profile,
                            self.profiling,
                            &mut self.rsp_fault,
                            cur_pc,
                        ) {
                            self.halt(f);
                            return Err(f);
                        }
                        skip_idle_pc = u64::MAX;
                        calls += 1;
                        continue;
                    }
                }
            }
            let mut max_burst = if rsp_blocks_burst {
                0
            } else {
                self.safe_burst_steps(budget - calls)
            };
            if max_burst > 0 {
                if self.cpu_jit_collecting
                    && self.cartridge.is_some()
                    && (self.cpu_jit.is_initial_profile()
                        || (self.cpu_jit.tlb_seen && !self.cpu_jit.active_has_tlb))
                {
                    max_burst = max_burst.min(64);
                }
                #[cfg(target_arch = "wasm32")]
                if self.cpu_jit_active && max_burst >= 2 && self.can_enter_cpu_jit() {
                    if let Some(cur_target) = self.cpu_jit.lookup_vpc(self.cpu.pc) {
                        let (rsp_mode, rsp_dma_rem) = match self.cartridge.as_deref() {
                            Some(c) if c.rsp.is_active() => {
                                let rem = c.rsp.dma_remaining();
                                if !c.rsp.halted() {
                                    (2u8, rem)
                                } else {
                                    (1u8, rem)
                                }
                            }
                            _ => (0u8, 0u32),
                        };
                        if !(rsp_mode == 2 && self.cpu_jit.active_prefer_idle) {
                        let jit_cap = if rsp_mode == 1 && rsp_dma_rem > 1 {
                            max_burst.min(u64::from(rsp_dma_rem - 1))
                        } else {
                            max_burst
                        };
                        let (jit_done, jit_prev_pc) = if rsp_mode == 2 {
                            let cache = {
                                let cart = self.cartridge.as_deref_mut().unwrap();
                                cart.sync_rsp_dpc_regs();
                                cart.rsp.take_imem_cache()
                            };
                            let res = self.try_run_cpu_jit(
                                cur_target,
                                jit_cap,
                                fold_idle,
                                skip_idle_pc,
                                false,
                                Some(&cache),
                            );
                            if res.0 == 0 && !self.pace_in_step() {
                                self.cpu_jit_abort(&cache, 0);
                            }
                            self.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(cache);
                            res
                        } else {
                            let res = self.try_run_cpu_jit(
                                cur_target,
                                jit_cap,
                                fold_idle,
                                skip_idle_pc,
                                false,
                                None,
                            );
                            if rsp_mode == 1 && res.0 > 0 {
                                self.cartridge
                                    .as_deref_mut()
                                    .unwrap()
                                    .rsp
                                    .advance_dma_countdown(res.0 as u32);
                            }
                            res
                        };
                        if jit_done > 0 {
                            calls += jit_done;
                            if let Some(fault) = self.fault {
                                return Err(fault);
                            }
                            if rsp_mode == 2 && self.cpu_jit.ctx.exit_reason == 7 {
                                continue;
                            }
                            if fold_idle {
                                let pc = self.cpu.pc;
                                let back = jit_prev_pc.wrapping_sub(pc);
                                if pc != skip_idle_pc
                                    && back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4
                                {
                                    let folded = self.try_fold_idle_loop(pc, back, budget - calls)?;
                                    if folded > 0 {
                                        self.profile.idle_steps += folded;
                                        calls += folded;
                                        skip_idle_pc = u64::MAX;
                                    } else {
                                        skip_idle_pc = pc;
                                    }
                                }
                            }
                            continue;
                        }
                        }
                    }
                }
                let rsp_active = self.cartridge.as_ref().is_some_and(|c| c.rsp.is_active());
                let rsp_running = self.cartridge.as_ref().is_some_and(|c| c.rsp.is_active() && !c.rsp.halted());
                let burst_start_pc = self.cpu.pc;
                let kuseg = self.cartridge.as_deref().is_some_and(|c| {
                    c.tlb.has_active_mappings()
                        || self.cpu.pc.wrapping_sub(0xFFFF_FFFF_8000_0000) >= 0x4000_0000
                });
                let saved_jit_active = self.cpu_jit_active;
                if rsp_running && self.cpu_jit.active_prefer_idle {
                    self.cpu_jit_active = false;
                }
                let (done, prev_pc) = match (rsp_active, kuseg) {
                    (false, false) => self.run_ram_burst(max_burst, fold_idle, skip_idle_pc),
                    (true, false) => self.run_ram_burst_rsp(max_burst, fold_idle, skip_idle_pc)?,
                    (false, true) => self.run_ram_burst_tlb(max_burst, fold_idle, skip_idle_pc),
                    (true, true) => self.run_ram_burst_rsp_tlb(max_burst, fold_idle, skip_idle_pc)?,
                };
                if rsp_running && self.cpu_jit.active_prefer_idle {
                    self.cpu_jit_active = saved_jit_active;
                }
                calls += done;
                if done > 0 {
                    if self.cpu_jit_collecting && self.cartridge.is_some() {
                        let sample_pc = if done == max_burst { self.cpu.pc } else { burst_start_pc };
                        self.sample_cpu_jit_pc(sample_pc, done.min(256) as u32, !rsp_running);
                    }
                    if fold_idle {
                        let pc = self.cpu.pc;
                        let back = prev_pc.wrapping_sub(pc);
                        if pc != skip_idle_pc && back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 {
                            let folded = self.try_fold_idle_loop(pc, back, budget - calls)?;
                            if folded > 0 {
                                self.profile.idle_steps += folded;
                                calls += folded;
                                skip_idle_pc = u64::MAX;
                            } else {
                                // Non-foldable read-only loop: avoid breaking on every iteration
                                // until the next device/exception step resets `skip_idle_pc`.
                                skip_idle_pc = pc;
                            }
                        }
                    }
                    continue;
                }
            }
            skip_idle_pc = u64::MAX;
            calls += 1;
            let prev_pc = self.cpu.pc;
            self.step()?;
            if fold_idle && !self.frame_done {
                let pc = self.cpu.pc;
                let back = prev_pc.wrapping_sub(pc);
                if back.wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 {
                    let folded = self.try_fold_idle_loop(pc, back, budget - calls)?;
                    self.profile.idle_steps += folded;
                    calls += folded;
                }
            }
        }
        let retired = self.cpu.steps.wrapping_sub(start);
        self.profile.cpu_steps = retired;
        if let Some(t) = t_frame {
            self.profile.total_ns = t.elapsed_ns();
            self.profile.settle_rsp();
        }
        Ok(retired)
    }

    // @ref LLP 0002#d2 [implements] — too many steps is a bug, too few is only slower
    /// Strict upper bound of consecutive instructions guaranteed to encounter no
    /// interrupt entry, timer match, PI/SI DMA completion, AI sample, or VI line
    /// boundary. A running RSP is the burst's to check, tick by tick.
    #[inline]
    fn safe_burst_steps(&self, remaining_budget: u64) -> u64 {
        let mut limit = remaining_budget;
        if let Some(sys) = &self.system {
            if sys.interrupt_pending() {
                return 0;
            }
            let diff = sys.compare.wrapping_sub(sys.count) as u64;
            let ticks = if diff == 0 { 1u64 << 32 } else { diff };
            let steps_to_match = if self.cartridge.is_some() {
                ticks
            } else {
                ticks * 2 - (self.cpu.steps & 1)
            };
            limit = limit.min(steps_to_match - 1);
        }
        if let Some(cart) = &self.cartridge {
            if cart.state.remaining > 0 {
                limit = limit.min(u64::from(cart.state.remaining - 1));
            }
            if cart.flash.busy_steps > 0 {
                limit = limit.min(u64::from(cart.flash.busy_steps - 1));
            }
            if let Some(n) = cart.state.dp_steps_to_irq() {
                limit = limit.min(u64::from(n - 1));
            }
            if cart.audio.state.is_clocking() {
                let mut ai_limit = cart.audio.state.steps_to_fifo_empty() - 1;
                if self.rdp_guard_active {
                    if let Some((a, l)) = cart.audio.state.dma_dram_range() {
                        if self.rdp_guard_overlaps(a, l) {
                            ai_limit = u64::from(cart.audio.state.steps_to_next_sample() - 1);
                        }
                    }
                }
                limit = limit.min(ai_limit);
            }
        }
        if let Some(si) = &self.serial {
            let rem = si.remaining();
            if rem > 0 {
                limit = limit.min(u64::from(rem - 1));
            }
        }
        if let Some(v) = &self.video {
            if let Some(ev) = v.steps_to_next_event() {
                limit = limit.min(ev - 1);
            }
        }
        limit
    }

    /// Execute up to `max_steps` common pure-RAM integer/branch instructions
    /// with deferred clock accounting, stopping cleanly before any fault, device
    /// access, COP0/FPU/rare op, or (when `stop_on_back_branch`) backward loop edge.
    /// Returns `(retired_steps, pc_of_last_retired_instruction)`.
    #[inline(never)]
    fn run_ram_burst(&mut self, max_steps: u64, stop_on_back_branch: bool, skip_idle_pc: u64) -> (u64, u64) {
        let mut tlb_regs = tlb::BurstTlbRegs::empty();
        let (done, prev_pc, fault) =
            self.ram_burst::<false, false, false>(max_steps, stop_on_back_branch, skip_idle_pc, &mut tlb_regs, None, false);
        debug_assert!(fault.is_none());
        (done, prev_pc)
    }

    #[inline(never)]
    fn run_ram_burst_tlb(&mut self, max_steps: u64, stop_on_back_branch: bool, skip_idle_pc: u64) -> (u64, u64) {
        self.run_ram_burst_guarded_inner(max_steps, stop_on_back_branch, skip_idle_pc, false)
    }

    #[inline(never)]
    fn run_ram_burst_guarded(&mut self, max_steps: u64, stop_on_back_branch: bool, skip_idle_pc: u64) -> (u64, u64) {
        self.run_ram_burst_guarded_inner(max_steps, stop_on_back_branch, skip_idle_pc, true)
    }

    #[inline(never)]
    fn run_ram_burst_guarded_inner(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        rdp_active: bool,
    ) -> (u64, u64) {
        let mut tlb_regs = self.cartridge.as_deref().map_or(tlb::BurstTlbRegs::empty(), |c| c.tlb.burst_regs());
        let (done, prev_pc, fault) =
            self.ram_burst::<true, false, true>(max_steps, stop_on_back_branch, skip_idle_pc, &mut tlb_regs, None, rdp_active);
        debug_assert!(fault.is_none());
        if let Some(cart) = self.cartridge.as_deref_mut() {
            cart.tlb.set_burst_regs(tlb_regs);
        }
        (done, prev_pc)
    }

    #[cfg(target_arch = "wasm32")]
    #[cold]
    #[inline(never)]
    fn adopt_rdp_burst_jit_handoff(
        &mut self,
        cache: &rsp::ImemCache,
        rdp_active: bool,
        rsp_fault_none: bool,
        fold_idle: bool,
        rem_burst: u64,
    ) -> (u64, u64, bool) {
        let can_adopt = rsp_fault_none
            && self.rdp_guard_active == rdp_active
            && {
                let c = self.cartridge.as_deref().unwrap();
                !c.rdp_queue.need_sync
                    && !c.rdp_queue.want_push
                    && c.rsp.is_active()
                    && c.rsp.dma_remaining() != 1
            }
            && !self.system.as_ref().is_some_and(|s| s.interrupt_pending());
        let mut res = (0u64, self.cpu.pc, false);
        if can_adopt && rem_burst >= 2 && self.can_enter_cpu_jit() {
            if let Some(cur_target) = self.cpu_jit.lookup_vpc(self.cpu.pc) {
                let (jit_done, jit_prev) = self.try_run_cpu_jit(
                    cur_target,
                    rem_burst,
                    fold_idle,
                    self.par_frame.skip_idle_pc,
                    self.rdp_guard_active,
                    Some(cache),
                );
                if jit_done > 0 {
                    res = (jit_done, jit_prev, self.cpu_jit.ctx.exit_reason == 7);
                }
            }
        }
        if !self.pace_in_step() {
            self.pace_abort(cache, 0);
        }
        res
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[cold]
    #[inline(never)]
    fn adopt_rdp_burst_jit_handoff(
        &mut self,
        cache: &rsp::ImemCache,
        _rdp_active: bool,
        _rsp_fault_none: bool,
        _fold_idle: bool,
        _rem_burst: u64,
    ) -> (u64, u64, bool) {
        if !self.pace_in_step() {
            self.pace_abort(cache, 0);
        }
        (0, self.cpu.pc, false)
    }

    #[cold]
    #[inline(never)]
    fn finish_burst_ahead_handoff(
        &mut self,
        cache: &rsp::ImemCache,
        done: u64,
        handoff: bool,
    ) {
        let mode = self.burst_slow.rsp_mode;
        if mode < 4 {
            return;
        }
        self.burst_slow.rsp_mode = 0;
        let was_barrier = mode == 5;
        let chunk_done = (done as u32) - self.burst_slow.rsp_chunk_start;
        let win_total = self.burst_slow.rsp_chunk_end - self.burst_slow.rsp_chunk_start;
        #[cfg(any(test, target_arch = "wasm32"))]
        if handoff
            && self.fault.is_none()
            && self.can_enter_cpu_jit()
            && self.cpu_jit.lookup_vpc(self.cpu.pc).is_some()
        {
            let cart = self.cartridge.as_deref_mut().unwrap();
            let meta = &mut cart.rsp.burst_ahead;
            let landings = meta.landings;
            meta.landings = 0;
            let pace = &mut *self.rsp_pace;
            unsafe {
                core::ptr::copy_nonoverlapping(&*self.rsp_snap, &mut pace.snap.quiet, 1);
            }
            pace.snap.mem_addr = meta.mem_addr;
            pace.snap.dram_addr = meta.dram_addr;
            pace.snap.dma_len = meta.dma_len;
            pace.snap.dma_dir = meta.dma_dir;
            pace.snap.dma_remaining = meta.dma_remaining;
            pace.mode = pace::PaceMode::Ahead;
            pace.debt = 0;
            pace.win_total = win_total;
            pace.win_consumed = chunk_done;
            pace.win_landings = landings;
            pace.win_at_barrier = was_barrier;
            return;
        }
        let _ = (handoff, was_barrier, win_total);
        let replayed_landings = ram_burst_rsp_rollback(&mut self.burst_slow, cache, chunk_done);
        self.profile.rsp_steps += u64::from(chunk_done);
        self.profile.sp_dmas += u64::from(replayed_landings);
        self.profile.rsp_pace_aborts += 1;
        self.profile.rsp_pace_replayed += u64::from(chunk_done);
    }

    #[inline(never)]
    fn run_ram_burst_rsp_chunked(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        cache: &rsp::ImemCache,
        handoff: bool,
    ) -> (u64, u64, Option<Fault>) {
        let mut tlb_regs = tlb::BurstTlbRegs::empty();
        let res = self.ram_burst::<false, true, false>(max_steps, stop_on_back_branch, skip_idle_pc, &mut tlb_regs, Some(cache), false);
        if self.burst_slow.rsp_mode >= 4 {
            self.finish_burst_ahead_handoff(cache, res.0, handoff);
        }
        res
    }

    #[inline(never)]
    fn run_ram_burst_rsp_tlb_chunked(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        tlb_regs: &mut tlb::BurstTlbRegs,
        cache: &rsp::ImemCache,
        handoff: bool,
    ) -> (u64, u64, Option<Fault>) {
        let res = self.ram_burst::<true, true, false>(max_steps, stop_on_back_branch, skip_idle_pc, tlb_regs, Some(cache), false);
        if self.burst_slow.rsp_mode >= 4 {
            self.finish_burst_ahead_handoff(cache, res.0, handoff);
        }
        res
    }

    #[inline(never)]
    fn run_ram_burst_rsp_guarded_chunked(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        tlb_regs: &mut tlb::BurstTlbRegs,
        cache: &rsp::ImemCache,
        handoff: bool,
    ) -> (u64, u64, Option<Fault>) {
        let res = self.ram_burst::<true, true, true>(max_steps, stop_on_back_branch, skip_idle_pc, tlb_regs, Some(cache), true);
        if self.burst_slow.rsp_mode >= 4 {
            self.finish_burst_ahead_handoff(cache, res.0, handoff);
        }
        res
    }

    #[inline(never)]
    fn run_ram_burst_rsp_guarded_kseg0_chunked(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        cache: &rsp::ImemCache,
        handoff: bool,
    ) -> (u64, u64, Option<Fault>) {
        let mut tlb_regs = tlb::BurstTlbRegs::empty();
        let res = self.ram_burst::<false, true, true>(max_steps, stop_on_back_branch, skip_idle_pc, &mut tlb_regs, Some(cache), true);
        if self.burst_slow.rsp_mode >= 4 {
            self.finish_burst_ahead_handoff(cache, res.0, handoff);
        }
        res
    }

    #[inline(never)]
    fn commit_burst_clocks(&mut self, full: u64, in_delay: bool) {
        let old_steps = self.cpu.steps;
        self.cpu.steps = old_steps.wrapping_add(full);
        if let Some(sys) = &mut self.system {
            sys.delay = in_delay;
            let ticks = if self.cartridge.is_some() {
                full
            } else {
                (full + (old_steps & 1)) >> 1
            };
            sys.count = sys.count.wrapping_add(ticks as u32);
            if let Some(v) = &mut self.video {
                v.advance_lines(full);
            }
            if let Some(si) = &mut self.serial {
                if si.remaining() > 0 {
                    si.advance_idle(full as u32);
                }
            }
            if let Some(cart) = &mut self.cartridge {
                if cart.state.remaining > 0 {
                    cart.state.remaining -= full as u32;
                }
                if cart.flash.busy_steps > 0 {
                    cart.flash.busy_steps -= full as u32;
                }
                cart.state.dp_advance(full as u32);
                if cart.audio.state.is_clocking() {
                    let mut dummy_mi = 0u32;
                    let mi_changed = cart.audio.advance(full, &self.ram, &mut dummy_mi);
                    debug_assert!(!mi_changed);
                }
            }
        }
    }

    /// [`Machine::run_ram_burst`] beside a running RSP: each retired
    /// instruction is followed by one RSP tick, as in [`Machine::step`], and
    /// the burst also stops before any tick that is not quiet
    /// (`Rsp::next_tick_quiet`). Quiet ticks touch neither RDRAM nor anything
    /// a pure-RAM instruction reads, so the only device work left per step is
    /// the deferred clock the plain burst already does. If an RSP instruction
    /// faults, its step is completed and the fault returned as `step` would.
    #[inline(never)]
    fn run_ram_burst_rsp(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
    ) -> Result<(u64, u64), Fault> {
        // Decoupled fast path: when RSP is halted (DMA countdown only) or proven
        // quiet & non-faulting for `safe` steps from its current IMEM PC, run CPU
        // and RSP in separate tight loops with zero per-step interleaving.
        if let Some(cart) = self.cartridge.as_deref_mut() {
            let dma_rem = cart.rsp.dma_remaining();
            if dma_rem == 1 {
                return Ok((0, self.cpu.pc));
            }
            let dma_cap = if dma_rem > 1 {
                max_steps.min(u64::from(dma_rem - 1))
            } else {
                max_steps
            };
            if cart.rsp.halted() {
                let (done, prev_pc) = self.run_ram_burst(dma_cap, stop_on_back_branch, skip_idle_pc);
                if done > 0 {
                    self.cartridge
                        .as_deref_mut()
                        .unwrap()
                        .rsp
                        .advance_dma_countdown(done as u32);
                }
                return Ok((done, prev_pc));
            }
            if cart.rsp.single_step()
                || cart.rsp.is_dma_full()
                || !rsp::Rsp::instr_quiet_no_dpc(cart.rsp.fetch_pc())
            {
                return Ok((0, self.cpu.pc));
            }
            cart.sync_rsp_dpc_regs();
            let cache = cart.rsp.take_imem_cache();
            let (total_done, last_prev_pc, fault) =
                self.run_ram_burst_rsp_chunked(dma_cap, stop_on_back_branch, skip_idle_pc, &cache, false);
            self.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(cache);
            self.sync_rdp_guard_flag();
            if let Some(f) = fault {
                return Err(f);
            }
            return Ok((total_done, last_prev_pc));
        }
        Ok((0, self.cpu.pc))
    }

    #[inline(never)]
    fn run_ram_burst_rsp_tlb(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
    ) -> Result<(u64, u64), Fault> {
        if let Some(cart) = self.cartridge.as_deref_mut() {
            let dma_rem = cart.rsp.dma_remaining();
            if dma_rem == 1 {
                return Ok((0, self.cpu.pc));
            }
            let dma_cap = if dma_rem > 1 {
                max_steps.min(u64::from(dma_rem - 1))
            } else {
                max_steps
            };
            if cart.rsp.halted() {
                let (done, prev_pc) = self.run_ram_burst_tlb(dma_cap, stop_on_back_branch, skip_idle_pc);
                if done > 0 {
                    self.cartridge
                        .as_deref_mut()
                        .unwrap()
                        .rsp
                        .advance_dma_countdown(done as u32);
                }
                return Ok((done, prev_pc));
            }
            if cart.rsp.single_step()
                || cart.rsp.is_dma_full()
                || !rsp::Rsp::instr_quiet_no_dpc(cart.rsp.fetch_pc())
            {
                return Ok((0, self.cpu.pc));
            }
            cart.sync_rsp_dpc_regs();
            let cache = cart.rsp.take_imem_cache();
            let mut tlb_regs = cart.tlb.burst_regs();
            let (total_done, last_prev_pc, fault) = self.run_ram_burst_rsp_tlb_chunked(
                dma_cap,
                stop_on_back_branch,
                skip_idle_pc,
                &mut tlb_regs,
                &cache,
                false,
            );
            let cart = self.cartridge.as_deref_mut().unwrap();
            cart.rsp.put_imem_cache(cache);
            cart.tlb.set_burst_regs(tlb_regs);
            self.sync_rdp_guard_flag();
            if let Some(f) = fault {
                return Err(f);
            }
            return Ok((total_done, last_prev_pc));
        }
        Ok((0, self.cpu.pc))
    }

    #[inline(always)]
    fn ram_burst<const TLB: bool, const RSP_CHUNKED: bool, const RDP_GUARD: bool>(
        &mut self,
        max_steps: u64,
        stop_on_back_branch: bool,
        skip_idle_pc: u64,
        tlb_regs: &mut tlb::BurstTlbRegs,
        rsp_cache: Option<&rsp::ImemCache>,
        rdp_active: bool,
    ) -> (u64, u64, Option<Fault>) {
        let ram_len = self.ram.len();
        let wlen = ram_len >> 2;
        if !wlen.is_power_of_two() || ram_len != wlen * 4 || ram_len < 8 {
            return (0, self.cpu.pc, None);
        }
        let wmask = wlen - 1;
        let kseg_mask = (!(ram_len as u64 - 1)) & !0x2000_0000;
        let kseg_mask4 = kseg_mask | 3;
        let ram_ptr = self.ram.as_mut_ptr();
        let gpr = &mut self.cpu.gpr;
        let dirty = &self.dirty;
        let (
            ic_p2s,
            ic_s2p,
            ic_next,
            ic_pages,
            ic_v2s_vpage,
            ic_v2s_pp_slot,
            ic_v2s_gen,
        ) = self.icache.split_mut();
        let mut pc = self.cpu.pc;
        let mut next_pc = self.cpu.next_pc;
        let mut prev_pc = pc;
        let mut in_delay: u32 = if self.system.as_ref().is_some_and(|s| s.delay) { 2 } else { 0 };
        let mut done = 0u32;
        let mut rsp_instrs = 0u32;
        let mut rsp_fault: Option<(u64, rsp::RspFault)> = None;
        let sys_opt = self.system.as_mut();
        let init_status = sys_opt.as_deref().map_or(0, |s| s.status);
        let cu1_init = (init_status & cop0::CU1 != 0) || (init_status == cop0::STATUS_RESET);
        let fpu_fr = (init_status & cop0::FR != 0) || (init_status == cop0::STATUS_RESET);
        let cart_ref = self.cartridge.as_deref_mut();
        let can_enter_jit = self.cpu_jit_active
            && cu1_init
            && self.cpu_jit.active_fpu_fr == fpu_fr
            && (!(RDP_GUARD && rdp_active) || self.cpu_jit.active_has_rdp_guard)
            && (self.cpu_jit.active_has_tlb
                || !cart_ref.as_deref().is_some_and(|c| c.tlb.has_active_mappings()));
        let max_steps = max_steps.min(u32::MAX as u64 - 1) as u32;
        if (TLB || RSP_CHUNKED) && cart_ref.is_none() {
            return (0, pc, None);
        }
        let mut rsp_chunk_end = if RSP_CHUNKED {
            let rsp_r = &cart_ref.as_deref().unwrap().rsp;
            let safe = u32::from(rsp_r.safe_steps_with(rsp_cache.unwrap()));
            let dma_rem = rsp_r.dma_remaining();
            if safe == 0 || dma_rem == 1 {
                return (0, pc, None);
            }
            let cap = if dma_rem > 1 { safe.min(dma_rem - 1) } else { safe };
            max_steps.min(cap)
        } else {
            max_steps
        };
        let mut stop_outer = false;
        let mut ld_vpage = tlb_regs.ld_vpage;
        let mut ld_ppage = tlb_regs.ld_ppage;
        let mut st_vpage = tlb_regs.st_vpage;
        let mut st_ppage = tlb_regs.st_ppage;
        let (rdp_c_lo, rdp_c_len, rdp_z_lo, rdp_z_len) = if RDP_GUARD && rdp_active {
            let q = &cart_ref.as_deref().unwrap().rdp_queue;
            (q.guard_c_lo, q.guard_c_len, q.guard_z_lo, q.guard_z_len)
        } else {
            (0, 0, 0, 0)
        };
        let (ai_lo, ai_len, ai_pg_lo, ai_pg_cnt) = cart_ref
            .as_deref()
            .and_then(|c| c.audio.state.dma_dram_range())
            .map_or((0usize, 0usize, 0usize, 0usize), |(a, l)| {
                let lo = a & !7;
                let hi = (a + l + 7) & !7;
                let pg_lo = lo >> 12;
                let pg_hi = (hi - 1) >> 12;
                (lo, hi - lo, pg_lo, pg_hi - pg_lo + 1)
            });
        self.cpu_jit.sync_safe_store_map(
            dirty.safe_store_gen(),
            ram_len,
            rdp_c_lo,
            rdp_c_len,
            rdp_z_lo,
            rdp_z_len,
            ai_lo,
            ai_len,
        );
        let safe_map_ptr = self.cpu_jit.safe_store_map.as_mut_ptr();
        let tlb_gen = if TLB {
            u64::from(cart_ref.as_deref().unwrap().tlb.v2s_flush_gen())
        } else {
            0
        };
        let cart_ptr: *mut cartridge::Cartridge = match cart_ref {
            Some(c) => c as *mut cartridge::Cartridge,
            None => core::ptr::null_mut(),
        };
        let (fpu_ptr, rsp_ptr) = if !cart_ptr.is_null() {
            unsafe {
                (
                    if cu1_init {
                        &mut (*cart_ptr).fpu as *mut fpu::Fpu
                    } else {
                        core::ptr::null_mut()
                    },
                    &mut *(*cart_ptr).rsp as *mut rsp::Rsp,
                )
            }
        } else {
            (core::ptr::null_mut(), core::ptr::null_mut())
        };
        let sys_ptr: *mut cop0::Cop0 = match sys_opt {
            Some(s) => s as *mut cop0::Cop0,
            None => core::ptr::null_mut(),
        };
        let video_ptr: *mut Video = match self.video.as_mut() {
            Some(v) => v as *mut Video,
            None => core::ptr::null_mut(),
        };
        let profile_ptr: *mut FrameProfile = &mut self.profile as *mut FrameProfile;
        if TLB {
            let cur_v2s_gen = (tlb_gen << 32) | u64::from(dirty.code_epoch());
            if *ic_v2s_gen != cur_v2s_gen {
                ic_v2s_vpage.fill(u64::MAX);
                *ic_v2s_gen = cur_v2s_gen;
            }
        }
        let mut pc_page_ptr: *const u64 = ic_pages[0].as_ptr();
        self.burst_slow = BurstSlowCtx {
            dirty: dirty as *const pages::DirtyPages,
            ic_p2s: ic_p2s as *mut [u16; pages::MAX_CODE_PAGES],
            ic_s2p: ic_s2p as *mut [u16; pages::ICACHE_SLOTS],
            ic_next: ic_next as *mut usize,
            ic_pages: ic_pages as *mut [[u64; 1024]; pages::ICACHE_SLOTS],
            ic_v2s_vpage: ic_v2s_vpage as *mut [u64; pages::PC_V2S_SLOTS],
            ic_v2s_pp_slot: ic_v2s_pp_slot as *mut [u64; pages::PC_V2S_SLOTS],
            ic_v2s_gen: ic_v2s_gen as *mut u64,
            safe_map: safe_map_ptr,
            ram_ptr,
            ram_len,
            wlen,
            wmask,
            kseg_mask,
            tlb_gen,
            pc_vpage: tlb_regs.pc_vpage,
            pc_ppage: tlb_regs.pc_ppage,
            hi: self.cpu.hi,
            lo: self.cpu.lo,
            skip_idle_pc,
            uncached_raw: 0,
            slow_arg0: 0,
            slow_arg1: 0,
            slow_aux: 0,
            fpu_fr,
            can_enter_jit,
            ai_lo,
            ai_len,
            ai_pg_lo,
            ai_pg_cnt,
            rdp_c_lo,
            rdp_c_len,
            rdp_z_lo,
            rdp_z_len,
            cart_ptr,
            video_ptr,
            sys_ptr,
            profile_ptr,
            rsp_snap: &mut *self.rsp_snap as *mut rsp::RspQuietSnap,
            base_steps: self.cpu.steps,
            profiling: self.profiling,
            stop_on_back: stop_on_back_branch,
            rsp_mode: 0,
            rsp_chunk_start: 0,
            rsp_chunk_end,
            rsp_instrs: 0,
            rsp_fault_out: None,
        };
        let slow_ctx = &mut self.burst_slow as *mut BurstSlowCtx;
        let mut last_store_done = 0u32;
        let mut pc_ic_vpage = u64::MAX;

        // Slow-path opcodes handled in `'outer` so `'inner` contains ZERO function calls
        // (eliminating all V8 TurboFan caller-saved register spills across the dispatch loop).
        const SLOW_NONE: u32 = 0;
        const SLOW_BAIL: u32 = 1;
        const SLOW_FETCH_PAGE: u32 = 2;
        const SLOW_TLB_LD: u32 = 3;
        const SLOW_TLB_ST: u32 = 4;
        const SLOW_STORE_B: u32 = 5;
        const SLOW_STORE_H: u32 = 6;
        const SLOW_STORE_W: u32 = 7;
        const SLOW_STORE_D: u32 = 8;
        const SLOW_FPU_OP: u32 = 9;
        const SLOW_MULDIV: u32 = 10;
        const SLOW_COP0: u32 = 11;
        const SLOW_JIT_TRAP: u32 = 12;

        let mut slow_op: u32;

        macro_rules! resolve_ram_ld_rel {
            ($rel:expr, $mask:expr, $align_mask:expr, $size:expr) => {{
                let rel: u64 = $rel;
                let p = if (rel & $mask) == 0 {
                    (rel as usize) & !0x2000_0000
                } else if TLB {
                    let a = rel.wrapping_sub(0x8000_0000);
                    if (a & (!0xFFF | $align_mask)) == ld_vpage {
                        ld_ppage | (a as usize & 0xFFF)
                    } else {
                        unsafe {
                            (*slow_ctx).slow_arg0 = a;
                            (*slow_ctx).slow_aux = ($align_mask as u32) | (($size as u32) << 8);
                        }
                        slow_op = SLOW_TLB_LD;
                        break;
                    }
                } else {
                    slow_op = SLOW_BAIL;
                    break;
                };
                if RDP_GUARD
                    && ((p.wrapping_sub(rdp_c_lo) < rdp_c_len)
                        | (p.wrapping_sub(rdp_z_lo) < rdp_z_len))
                {
                    slow_op = SLOW_BAIL;
                    break;
                }
                p
            }};
        }

        macro_rules! resolve_ram_st_rel {
            ($rel:expr, $mask:expr, $align_mask:expr, $size:expr) => {{
                let rel: u64 = $rel;
                if (rel & $mask) == 0 {
                    (rel as usize) & !0x2000_0000
                } else if TLB {
                    let a = rel.wrapping_sub(0x8000_0000);
                    if (a & (!0xFFF | $align_mask)) == st_vpage {
                        st_ppage | (a as usize & 0xFFF)
                    } else {
                        unsafe {
                            (*slow_ctx).slow_arg0 = a;
                            (*slow_ctx).slow_aux = ($align_mask as u32) | (($size as u32) << 8);
                        }
                        slow_op = SLOW_TLB_ST;
                        break;
                    }
                } else {
                    slow_op = SLOW_BAIL;
                    break;
                }
            }};
        }

        macro_rules! commit_ram_st {
            ($p:expr, $slow_kind:expr, $val:expr, $write_op:expr) => {{
                let p = $p;
                if unsafe { *safe_map_ptr.add(p >> vr4300_jit::SAFE_MAP_SHIFT) } != 0 {
                    $write_op;
                } else {
                    unsafe {
                        (*slow_ctx).slow_aux = p as u32;
                        (*slow_ctx).slow_arg0 = $val;
                    }
                    slow_op = $slow_kind;
                    break;
                }
                last_store_done = done + 1;
            }};
        }

        macro_rules! check_idle_after_step {
            ($was_delay:expr) => {{
                if $was_delay > 1 && (done < 8 || done.wrapping_sub(last_store_done) >= 2) {
                    let ctx = unsafe { &*slow_ctx };
                    if ctx.stop_on_back && pc != ctx.skip_idle_pc {
                        let back = prev_pc.wrapping_sub(pc);
                        let hit = if back.wrapping_sub(4) <= idle::MAX_STRAIGHT_BACK_BYTES - 4 {
                            let loop_len = ((back >> 2) + 1) as u32;
                            done < loop_len || last_store_done <= done - loop_len
                        } else {
                            back <= idle::MAX_BACK_BYTES
                                && done >= 128
                                && last_store_done <= done - 128
                        };
                        if hit {
                            stop_outer = true;
                        }
                    }
                }
            }};
        }

        if RSP_CHUNKED {
            let dma_rem = unsafe { (*rsp_ptr).dma_remaining() };
            let dma_cap = if dma_rem > 1 { max_steps.min(dma_rem - 1) } else { max_steps };
            if rsp_chunk_end + 24 <= dma_cap && rsp_chunk_end < 96 {
                let ctx = unsafe { &mut *slow_ctx };
                let ran = ram_burst_rsp_lead(ctx, rsp_cache.unwrap(), dma_cap.min(768), rsp_chunk_end);
                if ran > 0 {
                    rsp_chunk_end = ran;
                    ctx.rsp_chunk_end = ran;
                    ctx.rsp_mode = 2;
                }
            }
        }

        'outer: loop {
        slow_op = SLOW_NONE;
        'inner: while done < rsp_chunk_end {
            let raw = if (pc & (!0xFFF | 3)) == pc_ic_vpage {
                unsafe { *pc_page_ptr.add((pc as usize >> 2) & 1023) }
            } else if pc_ic_vpage == 4 {
                pc_ic_vpage = u64::MAX;
                unsafe { (*slow_ctx).uncached_raw }
            } else {
                let vp = pc & (!0xFFF | 3);
                let hit_ptr: *const u64 = if TLB {
                    let ctx = unsafe { &*slow_ctx };
                    let h = pages::ICache::v2s_slot(pc);
                    if unsafe { (*ctx.ic_v2s_vpage)[h] } == vp {
                        let packed = unsafe { (*ctx.ic_v2s_pp_slot)[h] };
                        let pp = (packed >> 16) as usize;
                        if RDP_GUARD
                            && ((rdp_c_len != 0 && pp < rdp_c_lo + rdp_c_len && rdp_c_lo < pp + 4096)
                                || (rdp_z_len != 0 && pp < rdp_z_lo + rdp_z_len && rdp_z_lo < pp + 4096))
                        {
                            core::ptr::null()
                        } else {
                            let slot = (packed & 0xFFFF) as usize & (pages::ICACHE_SLOTS - 1);
                            unsafe { (*ctx.ic_pages)[slot].as_ptr() }
                        }
                    } else {
                        core::ptr::null()
                    }
                } else {
                    let rel = pc.wrapping_sub(0xFFFF_FFFF_8000_0000);
                    if (rel & kseg_mask4) == 0 {
                        let p_pc = (rel as usize) & !0x2000_0000;
                        let pp = p_pc & !0xFFF;
                        let pg = p_pc >> 12;
                        let ctx = unsafe { &*slow_ctx };
                        if (!RDP_GUARD
                            || ((rdp_c_len == 0 || pp >= rdp_c_lo + rdp_c_len || rdp_c_lo >= pp + 4096)
                                && (rdp_z_len == 0 || pp >= rdp_z_lo + rdp_z_len || rdp_z_lo >= pp + 4096)))
                            && pg < pages::MAX_CODE_PAGES
                            && unsafe { (*ctx.dirty).is_code_clean(pg) }
                        {
                            let slot = unsafe { (*ctx.ic_p2s)[pg] as usize };
                            unsafe { (*ctx.ic_pages)[slot].as_ptr() }
                        } else {
                            core::ptr::null()
                        }
                    } else {
                        core::ptr::null()
                    }
                };
                if hit_ptr.is_null() {
                    slow_op = SLOW_FETCH_PAGE;
                    break 'inner;
                }
                pc_page_ptr = hit_ptr;
                pc_ic_vpage = vp;
                unsafe { *hit_ptr.add((pc as usize >> 2) & 1023) }
            };
            let lo_w = raw as u32;
            let tag = lo_w & 0xFF;
            let mut delay = next_pc;
            let mut next = delay.wrapping_add(4);
            let mut is_branch = 0u32;

            let a = ((lo_w >> 8) & 31) as usize;
            let b = ((lo_w >> 16) & 31) as usize;
            let c = ((lo_w >> 24) & 31) as usize;
            let imm = (raw >> 32) as u32;

            match tag {
                0 => {} // NOP
                1 => {
                    // LW (a != 0 guaranteed by decode_vr4300)
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask4, 3, 4);
                    gpr[a] = u32::from_be_bytes(unsafe {
                        *(ram_ptr.add(p) as *const [u8; 4])
                    }) as i32 as i64 as u64;
                }
                2 => {
                    // SW
                    let p = resolve_ram_st_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask4, 3, 4);
                    let v = gpr[a] as u32;
                    commit_ram_st!(p, SLOW_STORE_W, u64::from(v), {
                        unsafe {
                            *(ram_ptr.add(p) as *mut [u8; 4]) = v.to_be_bytes();
                        }
                    });
                }
                3 => gpr[a] = ((gpr[b] as i32).wrapping_add(imm as i32)) as i64 as u64, // ADDIU
                4 => gpr[a] = ((gpr[b] as i32).wrapping_add(gpr[c] as i32)) as i64 as u64, // ADDU
                5 => gpr[a] = imm as i32 as i64 as u64, // LUI
                6 => gpr[a] = gpr[b] | u64::from(imm), // ORI
                7 => gpr[a] = gpr[b] | gpr[c], // OR
                8 => gpr[a] = ((gpr[b] as i32) << c) as i64 as u64, // SLL
                9 => gpr[a] = ((gpr[b] as u32) >> c) as i32 as i64 as u64, // SRL
                10 => gpr[a] = sext32(((gpr[b] as i64) >> c) as u64), // SRA
                11 => gpr[a] = gpr[b] & u64::from(imm), // ANDI
                12 => gpr[a] = gpr[b] & gpr[c], // AND
                13 => gpr[a] = ((gpr[b] as i32).wrapping_sub(gpr[c] as i32)) as i64 as u64, // SUBU
                14 => gpr[a] = ((gpr[b] as i64) < (gpr[c] as i64)) as u64, // SLT
                15 => gpr[a] = (gpr[b] < gpr[c]) as u64, // SLTU
                16 => gpr[a] = ((gpr[b] as i64) < (imm as i32 as i64)) as u64, // SLTI
                17 => gpr[a] = (gpr[b] < (imm as i32 as i64 as u64)) as u64, // SLTIU
                18 => {
                    // LHU
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 1, 1, 2);
                    gpr[a] = u16::from_be_bytes(unsafe {
                        *(ram_ptr.add(p) as *const [u8; 2])
                    }) as u64;
                }
                19 => {
                    // LH
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 1, 1, 2);
                    gpr[a] = u16::from_be_bytes(unsafe {
                        *(ram_ptr.add(p) as *const [u8; 2])
                    }) as i16 as i64 as u64;
                }
                20 => {
                    // LBU
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask, 0, 1);
                    gpr[a] = unsafe { *ram_ptr.add(p) } as u64;
                }
                21 => {
                    // LB
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask, 0, 1);
                    gpr[a] = unsafe { *ram_ptr.add(p) } as i8 as i64 as u64;
                }
                22 => {
                    // SH
                    let p = resolve_ram_st_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 1, 1, 2);
                    let v = gpr[a] as u16;
                    commit_ram_st!(p, SLOW_STORE_H, u64::from(v), {
                        unsafe {
                            *(ram_ptr.add(p) as *mut [u8; 2]) = v.to_be_bytes();
                        }
                    });
                }
                23 => {
                    // SB
                    let p = resolve_ram_st_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask, 0, 1);
                    let v = gpr[a] as u8;
                    commit_ram_st!(p, SLOW_STORE_B, u64::from(v), {
                        unsafe {
                            *ram_ptr.add(p) = v;
                        }
                    });
                }
                24 => {
                    // LWU
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask4, 3, 4);
                    gpr[a] = u32::from_be_bytes(unsafe {
                        *(ram_ptr.add(p) as *const [u8; 4])
                    }) as u64;
                }
                25 => {
                    // LD
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 7, 7, 8);
                    gpr[a] = u64::from_be_bytes(unsafe {
                        *(ram_ptr.add(p) as *const [u8; 8])
                    });
                }
                26 => {
                    // SD
                    let p = resolve_ram_st_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 7, 7, 8);
                    let v = gpr[a];
                    commit_ram_st!(p, SLOW_STORE_D, v, {
                        unsafe {
                            *(ram_ptr.add(p) as *mut [u8; 8]) = v.to_be_bytes();
                        }
                    });
                }
                27 if !fpu_ptr.is_null() => {
                    // LWC1
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask4, 3, 4);
                    let v = u32::from_be_bytes(unsafe { *(ram_ptr.add(p) as *const [u8; 4]) });
                    unsafe { (*fpu_ptr).write_f32(a, v, (*slow_ctx).fpu_fr) };
                    last_store_done = done + 1;
                }
                28 if !fpu_ptr.is_null() => {
                    // SWC1
                    let p = resolve_ram_st_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask4, 3, 4);
                    let v = unsafe { (*fpu_ptr).read_f32(a, (*slow_ctx).fpu_fr) };
                    commit_ram_st!(p, SLOW_STORE_W, u64::from(v), {
                        unsafe {
                            *(ram_ptr.add(p) as *mut [u8; 4]) = v.to_be_bytes();
                        }
                    });
                }
                29 if !fpu_ptr.is_null() => {
                    // LDC1
                    let p = resolve_ram_ld_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 7, 7, 8);
                    let v = u64::from_be_bytes(unsafe { *(ram_ptr.add(p) as *const [u8; 8]) });
                    unsafe { (*fpu_ptr).write_f64(a, v, (*slow_ctx).fpu_fr) };
                    last_store_done = done + 1;
                }
                30 if !fpu_ptr.is_null() => {
                    // SDC1
                    let p = resolve_ram_st_rel!(gpr[b].wrapping_add(u64::from(imm)), kseg_mask | 7, 7, 8);
                    let v = unsafe { (*fpu_ptr).read_f64(a, (*slow_ctx).fpu_fr) };
                    commit_ram_st!(p, SLOW_STORE_D, v, {
                        unsafe {
                            *(ram_ptr.add(p) as *mut [u8; 8]) = v.to_be_bytes();
                        }
                    });
                }
                31 if !fpu_ptr.is_null() => {
                    unsafe { (*slow_ctx).slow_aux = imm };
                    slow_op = SLOW_FPU_OP;
                    break 'inner;
                }
                32 if !fpu_ptr.is_null() => {
                    let fpu = unsafe { &mut *fpu_ptr };
                    let fr = unsafe { (*slow_ctx).fpu_fr };
                    match b {
                        0 => if a != 0 { gpr[a] = fpu.mfc1(c, fr); }
                        1 => if a != 0 { gpr[a] = fpu.dmfc1(c, fr); }
                        2 => if a != 0 { gpr[a] = sext32(u64::from(fpu.cfc1(c))); }
                        4 => fpu.mtc1(c, gpr[a], fr),
                        5 => fpu.dmtc1(c, gpr[a], fr),
                        _ => {
                            let old_fcsr = fpu.fcsr;
                            fpu.ctc1(c, gpr[a] as u32);
                            if fpu.exception_pending() {
                                fpu.fcsr = old_fcsr;
                                slow_op = SLOW_BAIL;
                                break 'inner;
                            }
                        }
                    }
                    last_store_done = done + 1;
                }
                33 => gpr[a] = ((gpr[c] as i32) << (gpr[b] as u32 & 31)) as i64 as u64, // SLLV
                34 => gpr[a] = ((gpr[c] as u32) >> (gpr[b] as u32 & 31)) as i32 as i64 as u64, // SRLV
                35 => gpr[a] = sext32(((gpr[c] as i64) >> (gpr[b] & 31)) as u64), // SRAV
                36 => gpr[a] = gpr[b] ^ gpr[c], // XOR
                37 => gpr[a] = gpr[b] ^ u64::from(imm), // XORI
                38 => gpr[a] = !(gpr[b] | gpr[c]), // NOR
                39 => gpr[a] = unsafe { (*slow_ctx).lo }, // MFLO
                40 => gpr[a] = unsafe { (*slow_ctx).hi }, // MFHI
                41 => {
                    unsafe { (*slow_ctx).lo = gpr[b] };
                    last_store_done = done + 1;
                } // MTLO
                42 => {
                    unsafe { (*slow_ctx).hi = gpr[b] };
                    last_store_done = done + 1;
                } // MTHI
                43 => {
                    unsafe {
                        (*slow_ctx).slow_aux = imm;
                        (*slow_ctx).slow_arg0 = gpr[b];
                        (*slow_ctx).slow_arg1 = gpr[c];
                    }
                    slow_op = SLOW_MULDIV;
                    break 'inner;
                } // MULT..DDIVU
                44 => {
                    let Some(v) = (gpr[b] as i32).checked_add(gpr[c] as i32) else {
                        slow_op = SLOW_BAIL;
                        break 'inner;
                    };
                    if a != 0 {
                        gpr[a] = v as i64 as u64;
                    }
                } // ADD
                45 => {
                    let Some(v) = (gpr[b] as i32).checked_sub(gpr[c] as i32) else {
                        slow_op = SLOW_BAIL;
                        break 'inner;
                    };
                    if a != 0 {
                        gpr[a] = v as i64 as u64;
                    }
                } // SUB
                46 => {
                    let Some(v) = (gpr[b] as i32).checked_add(imm as i32) else {
                        slow_op = SLOW_BAIL;
                        break 'inner;
                    };
                    if a != 0 {
                        gpr[a] = v as i64 as u64;
                    }
                } // ADDI
                47 => gpr[a] = gpr[b].wrapping_add(gpr[c]), // DADDU
                48 => gpr[a] = gpr[b].wrapping_sub(gpr[c]), // DSUBU
                49 => gpr[a] = gpr[b].wrapping_add(imm as i32 as i64 as u64), // DADDIU
                50 => {
                    let Some(v) = (gpr[b] as i64).checked_add(gpr[c] as i64) else {
                        slow_op = SLOW_BAIL;
                        break 'inner;
                    };
                    if a != 0 {
                        gpr[a] = v as u64;
                    }
                } // DADD
                51 => {
                    let Some(v) = (gpr[b] as i64).checked_sub(gpr[c] as i64) else {
                        slow_op = SLOW_BAIL;
                        break 'inner;
                    };
                    if a != 0 {
                        gpr[a] = v as u64;
                    }
                } // DSUB
                52 => gpr[a] = gpr[b] << c, // DSLL
                53 => gpr[a] = gpr[b] >> c, // DSRL
                54 => gpr[a] = ((gpr[b] as i64) >> c) as u64, // DSRA
                55 => gpr[a] = gpr[b] << (c + 32), // DSLL32
                56 => gpr[a] = gpr[b] >> (c + 32), // DSRL32
                57 => gpr[a] = ((gpr[b] as i64) >> (c + 32)) as u64, // DSRA32
                58 => gpr[a] = gpr[c] << (gpr[b] & 63), // DSLLV
                59 => gpr[a] = gpr[c] >> (gpr[b] & 63), // DSRLV
                60 => gpr[a] = ((gpr[c] as i64) >> (gpr[b] & 63)) as u64, // DSRAV
                61 if unsafe { !(*slow_ctx).cart_ptr.is_null() } => {} // CACHE
                62 => {
                    is_branch = if gpr[b] == gpr[a] {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                } // BEQ
                63 => {
                    is_branch = if gpr[b] != gpr[a] {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                } // BNE
                64 => {
                    next = (delay & !0x0FFF_FFFF) | u64::from(imm);
                    is_branch = if delay.wrapping_sub(next).wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 { 2 } else { 1 };
                    gpr[31] = pc.wrapping_add(8);
                } // JAL
                65 => {
                    next = gpr[b];
                    is_branch = if delay.wrapping_sub(next).wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 { 2 } else { 1 };
                } // JR
                66 => {
                    next = (delay & !0x0FFF_FFFF) | u64::from(imm);
                    is_branch = if delay.wrapping_sub(next).wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 { 2 } else { 1 };
                } // J
                67 => {
                    next = gpr[b];
                    is_branch = if delay.wrapping_sub(next).wrapping_sub(4) <= idle::MAX_BACK_BYTES - 4 { 2 } else { 1 };
                    if a != 0 {
                        gpr[a] = pc.wrapping_add(8);
                    }
                } // JALR
                68 => {
                    is_branch = if (gpr[b] as i64) <= 0 {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                } // BLEZ
                69 => {
                    is_branch = if (gpr[b] as i64) > 0 {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        }
                    } else {
                        1
                    };
                } // BGTZ
                70 => {
                    if gpr[b] == gpr[a] {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        is_branch = if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        };
                    } else {
                        delay = next;
                        next = delay.wrapping_add(4);
                    }
                } // BEQL
                71 => {
                    if gpr[b] != gpr[a] {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        is_branch = if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        };
                    } else {
                        delay = next;
                        next = delay.wrapping_add(4);
                    }
                } // BNEL
                72 => {
                    if (gpr[b] as i64) <= 0 {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        is_branch = if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        };
                    } else {
                        delay = next;
                        next = delay.wrapping_add(4);
                    }
                } // BLEZL
                73 => {
                    if (gpr[b] as i64) > 0 {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        is_branch = if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        };
                    } else {
                        delay = next;
                        next = delay.wrapping_add(4);
                    }
                } // BGTZL
                74 => {
                    if (gpr[b] as i64 >= 0) == (c & 1 == 1) {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        is_branch = if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        };
                    } else if c & 2 != 0 {
                        delay = next;
                        next = delay.wrapping_add(4);
                    } else {
                        is_branch = 1;
                    }
                    if c & 16 != 0 {
                        gpr[31] = pc.wrapping_add(8);
                    }
                } // REGIMM
                75 if !fpu_ptr.is_null() => {
                    let taken = unsafe { (*fpu_ptr).condition() } == (a & 1 != 0);
                    if taken {
                        let s = imm as i32;
                        next = delay.wrapping_add(s as i64 as u64);
                        is_branch = if (s.wrapping_add(idle::MAX_BACK_BYTES as i32) as u32)
                            <= (idle::MAX_BACK_BYTES as u32 - 4)
                        {
                            2
                        } else {
                            1
                        };
                    } else if a & 2 != 0 {
                        delay = next;
                        next = delay.wrapping_add(4);
                    } else {
                        is_branch = 1;
                    }
                    last_store_done = done + 1;
                } // BC1*
                76 if unsafe { !(*slow_ctx).cart_ptr.is_null() } => {
                    unsafe { (*slow_ctx).slow_aux = lo_w };
                    slow_op = SLOW_COP0;
                    break 'inner;
                }
                77 => {
                    // LWL
                    let addr = gpr[b].wrapping_add(imm as i32 as i64 as u64);
                    let p = resolve_ram_ld_rel!(
                        (addr & !3).wrapping_sub(0xFFFF_FFFF_8000_0000),
                        kseg_mask4,
                        3,
                        4
                    );
                    if a != 0 {
                        let m = u32::from_be_bytes(unsafe { *(ram_ptr.add(p) as *const [u8; 4]) });
                        gpr[a] = lwl(gpr[a], m, addr as u32 & 3);
                    }
                }
                78 => {
                    // LWR
                    let addr = gpr[b].wrapping_add(imm as i32 as i64 as u64);
                    let p = resolve_ram_ld_rel!(
                        (addr & !3).wrapping_sub(0xFFFF_FFFF_8000_0000),
                        kseg_mask4,
                        3,
                        4
                    );
                    if a != 0 {
                        let m = u32::from_be_bytes(unsafe { *(ram_ptr.add(p) as *const [u8; 4]) });
                        gpr[a] = lwr(gpr[a], m, addr as u32 & 3);
                    }
                }
                79 => {
                    // SWL
                    let addr = gpr[b].wrapping_add(imm as i32 as i64 as u64);
                    let p = resolve_ram_st_rel!(
                        (addr & !3).wrapping_sub(0xFFFF_FFFF_8000_0000),
                        kseg_mask4,
                        3,
                        4
                    );
                    let m = u32::from_be_bytes(unsafe { *(ram_ptr.add(p) as *const [u8; 4]) });
                    let v = swl(gpr[a], m, addr as u32 & 3);
                    commit_ram_st!(p, SLOW_STORE_W, u64::from(v), {
                        unsafe { *(ram_ptr.add(p) as *mut [u8; 4]) = v.to_be_bytes() };
                    });
                }
                80 => {
                    // SWR
                    let addr = gpr[b].wrapping_add(imm as i32 as i64 as u64);
                    let p = resolve_ram_st_rel!(
                        (addr & !3).wrapping_sub(0xFFFF_FFFF_8000_0000),
                        kseg_mask4,
                        3,
                        4
                    );
                    let m = u32::from_be_bytes(unsafe { *(ram_ptr.add(p) as *const [u8; 4]) });
                    let v = swr(gpr[a], m, addr as u32 & 3);
                    commit_ram_st!(p, SLOW_STORE_W, u64::from(v), {
                        unsafe { *(ram_ptr.add(p) as *mut [u8; 4]) = v.to_be_bytes() };
                    });
                }
                _ => {
                    slow_op = if tag == 82 { SLOW_JIT_TRAP } else { SLOW_BAIL };
                    break 'inner;
                }
            }

            let was_delay = in_delay;
            prev_pc = pc;
            pc = delay;
            next_pc = next;
            in_delay = is_branch;
            done += 1;
            if was_delay > 1 && (done < 8 || done.wrapping_sub(last_store_done) >= 2) {
                let ctx = unsafe { &*slow_ctx };
                if ctx.stop_on_back && pc != ctx.skip_idle_pc {
                    let back = prev_pc.wrapping_sub(pc);
                    let hit = if back.wrapping_sub(4) <= idle::MAX_STRAIGHT_BACK_BYTES - 4 {
                        let loop_len = ((back >> 2) + 1) as u32;
                        done < loop_len || last_store_done <= done - loop_len
                    } else {
                        back <= idle::MAX_BACK_BYTES
                            && done >= 128
                            && last_store_done <= done - 128
                    };
                    if hit {
                        slow_op = SLOW_BAIL;
                        break 'inner;
                    }
                }
            }
        }
        if slow_op != SLOW_NONE {
            match slow_op {
                SLOW_FPU_OP => {
                    let (word, fr) = unsafe { ((*slow_ctx).slow_aux, (*slow_ctx).fpu_fr) };
                    if !unsafe { (*fpu_ptr).exec_op_burst(word, fr) } {
                        stop_outer = true;
                    } else {
                        let was_delay = in_delay;
                        prev_pc = pc;
                        pc = next_pc;
                        next_pc = pc.wrapping_add(4);
                        in_delay = 0;
                        done += 1;
                        last_store_done = done;
                        check_idle_after_step!(was_delay);
                        if !stop_outer && done < rsp_chunk_end {
                            continue 'outer;
                        }
                    }
                }
                SLOW_FETCH_PAGE => {
                    let ptr = ram_burst_fetch_page::<TLB, RDP_GUARD>(slow_ctx, pc);
                    if ptr.is_null() {
                        stop_outer = true;
                    } else if (ptr as usize) == 1 {
                        pc_ic_vpage = 4;
                        continue 'outer;
                    } else {
                        pc_page_ptr = ptr;
                        pc_ic_vpage = pc & (!0xFFF | 3);
                        continue 'outer;
                    }
                }
                SLOW_JIT_TRAP => {
                    if unsafe { (*slow_ctx).can_enter_jit } && done > 0 && in_delay == 0 {
                        stop_outer = true;
                    } else {
                        let decoded = ram_burst_decode_trap_pc::<TLB>(slow_ctx, pc);
                        if decoded == u64::MAX {
                            stop_outer = true;
                        } else {
                            unsafe { (*slow_ctx).uncached_raw = decoded };
                            pc_ic_vpage = 4;
                            continue 'outer;
                        }
                    }
                }
                SLOW_TLB_LD | SLOW_TLB_ST if TLB => {
                    let is_write = slow_op == SLOW_TLB_ST;
                    let (a, aux) = unsafe { ((*slow_ctx).slow_arg0, (*slow_ctx).slow_aux) };
                    let align_mask = u64::from(aux & 0xFF);
                    let size = (aux >> 8) as usize;
                    let c_ptr = unsafe { (*slow_ctx).cart_ptr };
                    let p = resolve_tlb_ram(
                        if c_ptr.is_null() { None } else { Some(unsafe { &*(*c_ptr).tlb }) },
                        a,
                        align_mask,
                        size,
                        is_write,
                        unsafe { (*slow_ctx).ram_len },
                    );
                    if p == u32::MAX {
                        stop_outer = true;
                    } else {
                        let p = p as usize;
                        if is_write {
                            st_vpage = a & !0xFFF;
                            st_ppage = p & !0xFFF;
                        } else {
                            ld_vpage = a & !0xFFF;
                            ld_ppage = p & !0xFFF;
                        }
                        continue 'outer;
                    }
                }
                SLOW_STORE_B..=SLOW_STORE_D => {
                    let size_tag = slow_op - SLOW_STORE_B;
                    let (p, val) = unsafe { ((*slow_ctx).slow_aux as usize, (*slow_ctx).slow_arg0) };
                    if !ram_burst_store_slow(slow_ctx, p, val, size_tag) {
                        stop_outer = true;
                    } else {
                        let was_delay = in_delay;
                        prev_pc = pc;
                        pc = next_pc;
                        next_pc = pc.wrapping_add(4);
                        in_delay = 0;
                        done += 1;
                        last_store_done = done;
                        check_idle_after_step!(was_delay);
                        if !stop_outer && done < rsp_chunk_end {
                            continue 'outer;
                        }
                    }
                }
                SLOW_MULDIV => {
                    let (imm, s, t) = unsafe {
                        ((*slow_ctx).slow_aux, (*slow_ctx).slow_arg0, (*slow_ctx).slow_arg1)
                    };
                    let (h, l) = muldiv(imm, s, t);
                    unsafe {
                        (*slow_ctx).hi = h;
                        (*slow_ctx).lo = l;
                    }
                    let was_delay = in_delay;
                    prev_pc = pc;
                    pc = next_pc;
                    next_pc = pc.wrapping_add(4);
                    in_delay = 0;
                    done += 1;
                    last_store_done = done;
                    check_idle_after_step!(was_delay);
                    if !stop_outer && done < rsp_chunk_end {
                        continue 'outer;
                    }
                }
                SLOW_COP0 => {
                    let lo_w = unsafe { (*slow_ctx).slow_aux };
                    let a = ((lo_w >> 8) & 31) as usize;
                    let b = ((lo_w >> 16) & 31) as usize;
                    let c = ((lo_w >> 24) & 31) as usize;
                    let mut delay = next_pc;
                    let mut next = delay.wrapping_add(4);
                    let mut ok = true;
                    let mut touch_store = false;
                    if c == 0 {
                        let v = ram_burst_cop0_mfc0(slow_ctx, b, done);
                        if v == u64::MAX {
                            ok = false;
                        } else if a != 0 {
                            gpr[a] = sext32(v);
                        }
                    } else {
                        let r = ram_burst_cop0_mut(slow_ctx, gpr[a], b, c, done, in_delay != 0);
                        if r == 0 {
                            ok = false;
                        } else {
                            if c == 2 {
                                if TLB {
                                    unsafe { (*slow_ctx).pc_vpage = u64::MAX };
                                    ld_vpage = u64::MAX;
                                    st_vpage = u64::MAX;
                                    pc_ic_vpage = u64::MAX;
                                    if r == 2 {
                                        unsafe {
                                            let ctx = &mut *slow_ctx;
                                            let tg = u64::from((*(*ctx.cart_ptr).tlb).v2s_flush_gen());
                                            ctx.tlb_gen = tg;
                                            (*ctx.ic_v2s_vpage).fill(u64::MAX);
                                            *ctx.ic_v2s_gen = (tg << 32) | u64::from((*ctx.dirty).code_epoch());
                                        }
                                    }
                                }
                            } else if r != 1 {
                                delay = r;
                                next = r.wrapping_add(4);
                            }
                            if !(c == 1 && b == 12) {
                                touch_store = true;
                            }
                        }
                    }
                    if !ok {
                        stop_outer = true;
                    } else {
                        let was_delay = in_delay;
                        prev_pc = pc;
                        pc = delay;
                        next_pc = next;
                        in_delay = 0;
                        done += 1;
                        if touch_store {
                            last_store_done = done;
                        }
                        check_idle_after_step!(was_delay);
                        if !stop_outer && done < rsp_chunk_end {
                            continue 'outer;
                        }
                    }
                }
                _ => {
                    stop_outer = true;
                }
            }
        }
            if !RSP_CHUNKED {
                break 'outer;
            }
            let next_end = ram_burst_rsp_chunk_step(
                unsafe { &mut *slow_ctx },
                rsp_cache.unwrap(),
                RDP_GUARD,
                done,
                max_steps,
                prev_pc,
                stop_outer,
            );
            if next_end == 0 {
                break 'outer;
            }
            rsp_chunk_end = next_end;
        }

        if TLB {
            tlb_regs.pc_vpage = self.burst_slow.pc_vpage;
            tlb_regs.pc_ppage = self.burst_slow.pc_ppage;
            tlb_regs.ld_vpage = ld_vpage;
            tlb_regs.ld_ppage = ld_ppage;
            tlb_regs.st_vpage = st_vpage;
            tlb_regs.st_ppage = st_ppage;
        }
        if RSP_CHUNKED {
            rsp_instrs = self.burst_slow.rsp_instrs;
            if let Some(f) = self.burst_slow.rsp_fault_out.take() {
                rsp_fault = Some(f);
            }
        }
        let _ = (fpu_ptr, rsp_ptr, sys_ptr, video_ptr, profile_ptr);
        if RSP_CHUNKED {
            self.profile.rsp_steps += u64::from(rsp_instrs);
        }
        // A faulting RSP tick ends its step early (see `finish_rsp_fault_step`).
        let full = u64::from(done - u32::from(rsp_fault.is_some()));
        if done > 0 {
            self.cpu.hi = self.burst_slow.hi;
            self.cpu.lo = self.burst_slow.lo;
            self.cpu.pc = pc;
            self.cpu.next_pc = next_pc;
            self.commit_burst_clocks(full, in_delay != 0);
        }
        let fault = rsp_fault.map(|(pc, rf)| self.finish_rsp_fault_step(pc, rf));
        (u64::from(done), prev_pc, fault)
    }

    /// [`Cartridge::run_quiet_rsp`] for this machine (see `try_fold_idle_loop`).
    pub(crate) fn run_quiet_rsp(&mut self, max: u64, dmem_observed: bool) -> rsp::QuietBatch {
        match (self.cartridge.as_deref_mut(), self.video.as_mut()) {
            (Some(cart), Some(v)) => cart.run_quiet_rsp(
                max,
                dmem_observed,
                &mut self.ram,
                &self.dirty,
                &mut v.state,
                &mut self.profile,
                self.profiling,
            ),
            _ => rsp::QuietBatch::default(),
        }
    }

    /// Finish a step whose CPU instruction (at `pc`) a fast path has retired
    /// and whose RSP tick then faulted with `rf`, leaving the machine as
    /// [`Machine::step`] leaves it: the step counts and ticks COP0, the PI
    /// countdown has moved (it ticks before the RSP), and AI, SI and VI have
    /// not. The fast paths keep PI from landing within their span.
    #[cold]
    #[inline(never)]
    pub(crate) fn finish_rsp_fault_step(&mut self, pc: u64, rf: rsp::RspFault) -> Fault {
        self.cpu.steps = self.cpu.steps.wrapping_add(1);
        if let Some(sys) = &mut self.system {
            if self.cartridge.is_some() {
                sys.tick_one();
            } else {
                sys.tick(self.cpu.steps);
            }
        }
        if let Some(cart) = &mut self.cartridge {
            debug_assert_ne!(cart.state.remaining, 1, "PI would land on a fast-path step");
            if cart.state.remaining > 0 {
                cart.state.remaining -= 1;
            }
            debug_assert_ne!(
                cart.flash.busy_steps, 1,
                "FlashRAM would finish on a fast-path step"
            );
            if cart.flash.busy_steps > 0 {
                cart.flash.busy_steps -= 1;
            }
            cart.state.dp_advance(1);
        }
        self.rsp_fault = Some(rf);
        let f = rsp_fault_to_fault(rf, pc);
        self.halt(f);
        f
    }

    /// Execute one instruction. A fault leaves registers, RAM and pc untouched,
    /// except a video scanout halt, raised after the instruction that brought
    /// the beam to the window's end has committed.
    ///
    /// On a system machine, a step that finds an enabled interrupt pending
    /// enters the exception vector instead and executes nothing; the handler's
    /// first instruction runs on the next step.
    pub fn step(&mut self) -> Result<(), Fault> {
        let sync = self.step_for_parallel()?;
        debug_assert!(!sync, "Trap::RdpSyncBarrier in synchronous Machine::step");
        Ok(())
    }

    /// Execute one step for [`Machine::rdp_step_chunk`]. Returns `Ok(true)` if the instruction
    /// hit `Trap::RdpSyncBarrier` without mutating state (caller must sync workers and retry).
    fn step_for_parallel(&mut self) -> Result<bool, Fault> {
        if self.fault.is_some() {
            return Err(Fault::Halted);
        }
        if let Some(sys) = &mut self.system {
            if sys.interrupt_pending() {
                let vector = sys.enter(cop0::EXC_INTERRUPT, self.cpu.pc);
                self.jump_to(vector);
                return Ok(false);
            }
        }
        let (code, refill) = match self.exec() {
            Ok(()) => return Ok(false),
            Err(Trap::RdpSyncBarrier) => return Ok(true),
            Err(Trap::Fault(Fault::Overflow { .. })) if self.system.is_some() => {
                (cop0::EXC_OVERFLOW, false)
            }
            Err(Trap::Exception(code)) => (code, false),
            Err(Trap::TlbRefill(code)) => (code, true),
            Err(Trap::Fault(f)) => {
                self.halt(f);
                return Err(f);
            }
        };
        // A synchronous exception: nothing the instruction would have written
        // has changed. It still occupies its slot on the clock.
        let sys = self
            .system
            .as_mut()
            .expect("exceptions need system control");
        let pc = self.cpu.pc;
        let vector = if refill {
            sys.enter_tlb(code, pc, true)
        } else {
            sys.enter(code, pc)
        };
        self.cpu.steps = self.cpu.steps.wrapping_add(1);
        if self.cartridge.is_some() {
            sys.tick_one();
        } else {
            sys.tick(self.cpu.steps);
        }
        if let Some(v) = &mut self.video {
            if let Err(f) = clock_devices(
                v,
                &mut self.cartridge,
                &mut self.serial,
                sys,
                &mut self.ram,
                &self.dirty,
                &mut self.frame_done,
                &mut self.profile,
                self.profiling,
                &mut self.rsp_fault,
                pc,
            ) {
                self.halt(f);
                return Err(f);
            }
        }
        self.jump_to(vector);
        Ok(false)
    }

    /// Stop with `f`. On a video machine, a guest load from a device register
    /// it does not read back is explained here (stores and scanouts already were).
    fn halt(&mut self, f: Fault) {
        self.fault = Some(f);
        if let (Some(v), Fault::Unmapped { addr, .. }) = (&mut self.video, f) {
            let phys = addr as u32 & 0x1FFF_FFFF;
            if v.unsupported.is_none() && sext32(addr) == addr && Video::decodes(phys) {
                v.unsupported = Some(Unsupported::Read { addr: phys });
            }
        }
    }

    fn jump_to(&mut self, target: u64) {
        self.cpu.pc = target;
        self.cpu.next_pc = target.wrapping_add(4);
    }

    /// SYSCALL or BREAK: an exception on a system machine, otherwise a halt.
    fn exception(&self, code: u32, unimpl: Fault) -> Trap {
        match self.system {
            Some(_) => Trap::Exception(code),
            None => Trap::Fault(unimpl),
        }
    }

    #[inline(always)]
    fn ram_offset(&self, addr: u64, align_mask: u64, size: usize) -> Option<usize> {
        let rel = addr.wrapping_sub(0xFFFF_FFFF_8000_0000);
        if rel < 0x4000_0000 && (rel & align_mask) == 0 {
            let p = (rel as usize) & 0x1FFF_FFFF;
            if p + size <= self.ram.len() {
                return Some(p);
            }
        }
        None
    }

    fn load_fast(&mut self, addr: u64, size: u32) -> Result<u64, Trap> {
        let rel = addr.wrapping_sub(0xFFFF_FFFF_8000_0000);
        if rel < 0x4000_0000 && (rel & (size as u64 - 1)) == 0 {
            let p = (rel as usize) & 0x1FFF_FFFF;
            if p + size as usize <= self.ram.len() {
                if self.rdp_guard_overlaps(p, size as usize) {
                    return Err(Trap::RdpSyncBarrier);
                }
                return Ok(match size {
                    1 => self.ram[p] as u64,
                    2 => u16::from_be_bytes([self.ram[p], self.ram[p + 1]]) as u64,
                    4 => u32::from_be_bytes(self.ram[p..p + 4].try_into().unwrap()) as u64,
                    _ => u64::from_be_bytes(self.ram[p..p + 8].try_into().unwrap()),
                });
            }
        }
        self.load_data_slow(addr, size)
    }

    fn store_fast(&mut self, addr: u64, size: u32, v: u64) -> Result<(), Trap> {
        let rel = addr.wrapping_sub(0xFFFF_FFFF_8000_0000);
        if rel < 0x4000_0000 && (rel & (size as u64 - 1)) == 0 {
            let p = (rel as usize) & 0x1FFF_FFFF;
            if p + size as usize <= self.ram.len() {
                if self.rdp_guard_overlaps(p, size as usize) {
                    return Err(Trap::RdpSyncBarrier);
                }
                match size {
                    1 => self.ram[p] = v as u8,
                    2 => self.ram[p..p + 2].copy_from_slice(&(v as u16).to_be_bytes()),
                    4 => self.ram[p..p + 4].copy_from_slice(&(v as u32).to_be_bytes()),
                    _ => self.ram[p..p + 8].copy_from_slice(&v.to_be_bytes()),
                }
                let words = if size == 8 { 2 } else { 1 };
                if !self.dirty.mark_store_if_not_code(p, words).0 {
                    self.icache.sync_step_store(p, words, &self.ram);
                }
                return Ok(());
            }
        }
        self.write_slow(addr, size, v)
    }

    #[inline(never)]
    fn fetch_slow(&mut self, pc: u64) -> Result<u32, Trap> {
        if (pc & 3) == 0 {
            if let Some(cart) = self.cartridge.as_deref() {
                let (pc_vpage, pc_ppage) = cart.tlb.pc_burst_page();
                if pc_vpage == (pc & !0xFFF) {
                    let p = pc_ppage | (pc as usize & 0xFFF);
                    if in_ram(p, 4, self.ram.len()) {
                        if self.rdp_guard_overlaps(p, 4) {
                            return Err(Trap::RdpSyncBarrier);
                        }
                        return Ok(u32::from_be_bytes([
                            self.ram[p],
                            self.ram[p + 1],
                            self.ram[p + 2],
                            self.ram[p + 3],
                        ]));
                    }
                }
            }
        }
        let phys = self.translate_mapped(pc, 4, false)?;
        if in_ram(phys as usize, 4, self.ram.len()) && self.rdp_guard_overlaps(phys as usize, 4) {
            return Err(Trap::RdpSyncBarrier);
        }
        Ok(self.read_phys(phys, pc, 4)? as u32)
    }

    fn exec(&mut self) -> Result<(), Trap> {
        let pc = self.cpu.pc;
        // Instruction fetch dominates the interpreter. Load the entire word
        // directly from current RAM, including self-modifying code. Keep
        // non-RAM fetches on the same bus as data reads (and TLB on cartridges).
        let word = match self.ram_offset(pc, 3, 4) {
            Some(p) => {
                if self.rdp_guard_overlaps(p, 4) {
                    return Err(Trap::RdpSyncBarrier);
                }
                u32::from_be_bytes(self.ram[p..p + 4].try_into().unwrap())
            }
            None => self.fetch_slow(pc)?,
        };
        let (op, rs, rt) = (
            word >> 26,
            (word >> 21 & 31) as usize,
            (word >> 16 & 31) as usize,
        );
        let (rd, sa, funct) = ((word >> 11 & 31) as usize, word >> 6 & 31, word & 63);
        let imm = word as u16;
        let simm = imm as i16 as i64 as u64;
        let (s, t) = (self.cpu.gpr[rs], self.cpu.gpr[rt]);
        let delay = self.cpu.next_pc;
        let mut next = delay.wrapping_add(4);
        let mut annul = false;
        let mut wb_reg: usize = 0;
        let mut wb_val: u64 = 0;
        let mut sys_op: Option<SysOp> = None;
        match op {
            0 => match funct {
                0 => {
                    wb_reg = rd;
                    wb_val = sext32(t << sa);
                } // SLL (and NOP)
                2 => {
                    wb_reg = rd;
                    wb_val = sext32((t as u32 >> sa) as u64);
                } // SRL
                3 => {
                    wb_reg = rd;
                    wb_val = sext32(((t as i64) >> sa) as u64);
                } // SRA
                4 => {
                    wb_reg = rd;
                    wb_val = sext32(t << (s & 31));
                } // SLLV
                6 => {
                    wb_reg = rd;
                    wb_val = sext32((t as u32 >> (s & 31)) as u64);
                } // SRLV
                7 => {
                    wb_reg = rd;
                    wb_val = sext32(((t as i64) >> (s & 31)) as u64);
                } // SRAV
                8 => next = s, // JR
                9 => {
                    next = s;
                    wb_reg = rd;
                    wb_val = pc.wrapping_add(8);
                } // JALR
                12 => {
                    return Err(
                        self.exception(cop0::EXC_SYSCALL, Fault::Unimplemented { pc, word })
                    )
                } // SYSCALL
                13 => {
                    return Err(self.exception(cop0::EXC_BREAK, Fault::Unimplemented { pc, word }))
                } // BREAK
                15 if word == 15 => {} // SYNC, all CPU accesses are ordered
                16 => {
                    wb_reg = rd;
                    wb_val = self.cpu.hi;
                } // MFHI
                17 => self.cpu.hi = s, // MTHI
                18 => {
                    wb_reg = rd;
                    wb_val = self.cpu.lo;
                } // MFLO
                19 => self.cpu.lo = s, // MTLO
                20 => {
                    wb_reg = rd;
                    wb_val = t << (s & 63);
                } // DSLLV
                22 => {
                    wb_reg = rd;
                    wb_val = t >> (s & 63);
                } // DSRLV
                23 => {
                    wb_reg = rd;
                    wb_val = ((t as i64) >> (s & 63)) as u64;
                } // DSRAV
                24..=31 => {
                    let (hi, lo) = muldiv(funct, s, t);
                    self.cpu.hi = hi;
                    self.cpu.lo = lo;
                } // MULT..DDIVU
                32 => {
                    let v = (s as i32)
                        .checked_add(t as i32)
                        .ok_or(Fault::Overflow { pc })?;
                    wb_reg = rd;
                    wb_val = v as i64 as u64;
                } // ADD
                33 => {
                    wb_reg = rd;
                    wb_val = sext32(s.wrapping_add(t));
                } // ADDU
                34 => {
                    let v = (s as i32)
                        .checked_sub(t as i32)
                        .ok_or(Fault::Overflow { pc })?;
                    wb_reg = rd;
                    wb_val = v as i64 as u64;
                } // SUB
                35 => {
                    wb_reg = rd;
                    wb_val = sext32(s.wrapping_sub(t));
                } // SUBU
                36 => {
                    wb_reg = rd;
                    wb_val = s & t;
                } // AND
                37 => {
                    wb_reg = rd;
                    wb_val = s | t;
                } // OR
                38 => {
                    wb_reg = rd;
                    wb_val = s ^ t;
                } // XOR
                39 => {
                    wb_reg = rd;
                    wb_val = !(s | t);
                } // NOR
                42 => {
                    wb_reg = rd;
                    wb_val = ((s as i64) < (t as i64)) as u64;
                } // SLT
                43 => {
                    wb_reg = rd;
                    wb_val = (s < t) as u64;
                } // SLTU
                44 => {
                    let v = (s as i64)
                        .checked_add(t as i64)
                        .ok_or(Fault::Overflow { pc })?;
                    wb_reg = rd;
                    wb_val = v as u64;
                } // DADD
                45 => {
                    wb_reg = rd;
                    wb_val = s.wrapping_add(t);
                } // DADDU
                46 => {
                    let v = (s as i64)
                        .checked_sub(t as i64)
                        .ok_or(Fault::Overflow { pc })?;
                    wb_reg = rd;
                    wb_val = v as u64;
                } // DSUB
                47 => {
                    wb_reg = rd;
                    wb_val = s.wrapping_sub(t);
                } // DSUBU
                56 => {
                    wb_reg = rd;
                    wb_val = t << sa;
                } // DSLL
                58 => {
                    wb_reg = rd;
                    wb_val = t >> sa;
                } // DSRL
                59 => {
                    wb_reg = rd;
                    wb_val = ((t as i64) >> sa) as u64;
                } // DSRA
                48..=52 | 54 => self.exec_trap(pc, word, funct, s, t)?,
                60 => {
                    wb_reg = rd;
                    wb_val = t << (sa + 32);
                } // DSLL32
                62 => {
                    wb_reg = rd;
                    wb_val = t >> (sa + 32);
                } // DSRL32
                63 => {
                    wb_reg = rd;
                    wb_val = ((t as i64) >> (sa + 32)) as u64;
                } // DSRA32
                _ => return Err(Fault::Unimplemented { pc, word }.into()),
            },
            2 | 3 => {
                next = (delay & !0x0FFF_FFFF) | ((word as u64 & 0x03FF_FFFF) << 2); // J, JAL
                if op == 3 {
                    wb_reg = 31;
                    wb_val = pc.wrapping_add(8);
                }
            }
            // BEQ, BNE, BLEZ, BGTZ and their likely forms (BEQL..BGTZL). A
            // likely branch that falls through skips (annuls) its delay slot.
            4..=7 | 20..=23 => {
                let taken = match op & 3 {
                    0 => s == t,
                    1 => s != t,
                    _ if rt != 0 => return Err(Fault::Unimplemented { pc, word }.into()),
                    2 => s as i64 <= 0,
                    _ => s as i64 > 0,
                };
                if taken {
                    next = delay.wrapping_add(simm << 2);
                } else if op >= 20 {
                    annul = true;
                }
            }
            // REGIMM: BLTZ, BGEZ, BLTZL, BGEZL and the linking AL/ALL forms.
            // The link is written whether or not the branch is taken.
            1 if matches!(rt, 0..=3 | 16..=19) => {
                if (s as i64 >= 0) == (rt & 1 == 1) {
                    next = delay.wrapping_add(simm << 2);
                } else if rt & 2 != 0 {
                    annul = true;
                }
                if rt & 16 != 0 {
                    wb_reg = 31;
                    wb_val = pc.wrapping_add(8);
                }
            }
            // REGIMM traps: TGEI, TGEIU, TLTI, TLTIU, TEQI, TNEI
            1 if matches!(rt, 8..=12 | 14) => self.exec_trap(pc, word, 40 + rt as u32, s, simm)?,
            8 => {
                let v = (s as i32)
                    .checked_add(simm as i32)
                    .ok_or(Fault::Overflow { pc })?;
                wb_reg = rt;
                wb_val = v as i64 as u64;
            } // ADDI
            9 => {
                wb_reg = rt;
                wb_val = sext32(s.wrapping_add(simm));
            } // ADDIU
            10 => {
                wb_reg = rt;
                wb_val = ((s as i64) < simm as i64) as u64;
            } // SLTI
            11 => {
                wb_reg = rt;
                wb_val = (s < simm) as u64;
            } // SLTIU
            12 => {
                wb_reg = rt;
                wb_val = s & imm as u64;
            } // ANDI
            13 => {
                wb_reg = rt;
                wb_val = s | imm as u64;
            } // ORI
            14 => {
                wb_reg = rt;
                wb_val = s ^ imm as u64;
            } // XORI
            15 => {
                wb_reg = rt;
                wb_val = sext32((imm as u64) << 16);
            } // LUI
            24 => {
                let v = (s as i64)
                    .checked_add(simm as i64)
                    .ok_or(Fault::Overflow { pc })?;
                wb_reg = rt;
                wb_val = v as u64;
            } // DADDI
            25 => {
                wb_reg = rt;
                wb_val = s.wrapping_add(simm);
            } // DADDIU
            16 => {
                (wb_reg, wb_val, sys_op) = self.exec_cop0(pc, word, rs, rt, rd, t, funct)?;
            }
            17 if self.cartridge.is_some() => {
                if self.cu1_unusable() {
                    return Err(Trap::Exception(cop0::EXC_CPU));
                }
                let unimpl = Fault::Unimplemented { pc, word };
                let fr = self.fpu_fr();
                let fpu = &mut self.cartridge.as_mut().unwrap().fpu;
                match rs {
                    0 if word & 0x7FF == 0 => {
                        wb_reg = rt;
                        wb_val = fpu.mfc1(rd, fr);
                    } // MFC1
                    1 if word & 0x7FF == 0 => {
                        wb_reg = rt;
                        wb_val = fpu.dmfc1(rd, fr);
                    } // DMFC1
                    2 if word & 0x7FF == 0 => {
                        wb_reg = rt;
                        wb_val = sext32(u64::from(fpu.cfc1(rd)));
                    } // CFC1
                    4 if word & 0x7FF == 0 => fpu.mtc1(rd, t, fr), // MTC1
                    5 if word & 0x7FF == 0 => fpu.dmtc1(rd, t, fr), // DMTC1
                    6 if word & 0x7FF == 0 => {
                        fpu.ctc1(rd, t as u32);
                        if fpu.exception_pending() {
                            return Err(Trap::Exception(cop0::EXC_FPE));
                        }
                    } // CTC1
                    8 if rt <= 3 => {
                        let taken = fpu.condition() == (rt & 1 != 0);
                        if taken {
                            next = delay.wrapping_add(simm << 2);
                        } else if rt & 2 != 0 {
                            annul = true;
                        }
                    } // BC1F, BC1T, BC1FL, BC1TL
                    16 | 17 | 20 | 21 => match fpu.exec_op(word, fr) {
                        Ok(()) => {}
                        Err(fpu::FpuFault::Exception { .. }) => {
                            return Err(Trap::Exception(cop0::EXC_FPE));
                        }
                        Err(fpu::FpuFault::Unimplemented { .. }) => return Err(unimpl.into()),
                    },
                    _ => return Err(unimpl.into()),
                }
            }
            17 if rs == 16 && funct == 2 => {
                // MUL.S fd,fs,ft. Both sources precede any destination write.
                let unimpl = Fault::Unimplemented { pc, word };
                let regs = self.fpr.as_mut().ok_or(unimpl)?;
                regs[sa as usize] = fp32::mul_s(regs[rd], regs[rt]).ok_or(unimpl)?;
            }
            49 if self.cartridge.is_some() => {
                if self.cu1_unusable() {
                    return Err(Trap::Exception(cop0::EXC_CPU));
                }
                let fr = self.fpu_fr();
                let bits = self.load_fast(s.wrapping_add(simm), 4)? as u32; // LWC1
                self.cartridge.as_mut().unwrap().fpu.write_f32(rt, bits, fr);
            }
            49 if self.fpr.is_some() => {
                let bits = self.load_fast(s.wrapping_add(simm), 4)? as u32; // LWC1
                self.fpr.as_mut().unwrap()[rt] = bits;
            }
            53 if self.cartridge.is_some() => {
                if self.cu1_unusable() {
                    return Err(Trap::Exception(cop0::EXC_CPU));
                }
                let fr = self.fpu_fr();
                let bits = self.load_fast(s.wrapping_add(simm), 8)?; // LDC1
                self.cartridge.as_mut().unwrap().fpu.write_f64(rt, bits, fr);
            }
            57 if self.cartridge.is_some() => {
                if self.cu1_unusable() {
                    return Err(Trap::Exception(cop0::EXC_CPU));
                }
                let fr = self.fpu_fr();
                let bits = self.cartridge.as_ref().unwrap().fpu.read_f32(rt, fr);
                self.store_fast(s.wrapping_add(simm), 4, u64::from(bits))?; // SWC1
            }
            57 if self.fpr.is_some() => {
                let bits = self.fpr.as_ref().unwrap()[rt];
                self.store_fast(s.wrapping_add(simm), 4, bits as u64)?; // SWC1
            }
            61 if self.cartridge.is_some() => {
                if self.cu1_unusable() {
                    return Err(Trap::Exception(cop0::EXC_CPU));
                }
                let fr = self.fpu_fr();
                let bits = self.cartridge.as_ref().unwrap().fpu.read_f64(rt, fr);
                self.store_fast(s.wrapping_add(simm), 8, bits)?; // SDC1
            }
            32 => {
                wb_reg = rt;
                wb_val = self.load_fast(s.wrapping_add(simm), 1)? as i8 as i64 as u64;
            } // LB
            33 => {
                wb_reg = rt;
                wb_val = self.load_fast(s.wrapping_add(simm), 2)? as i16 as i64 as u64;
            } // LH
            35 => {
                wb_reg = rt;
                wb_val = sext32(self.load_fast(s.wrapping_add(simm), 4)?);
            } // LW
            36 => {
                wb_reg = rt;
                wb_val = self.load_fast(s.wrapping_add(simm), 1)?;
            } // LBU
            37 => {
                wb_reg = rt;
                wb_val = self.load_fast(s.wrapping_add(simm), 2)?;
            } // LHU
            39 => {
                wb_reg = rt;
                wb_val = self.load_fast(s.wrapping_add(simm), 4)?;
            } // LWU
            55 => {
                wb_reg = rt;
                wb_val = self.load_fast(s.wrapping_add(simm), 8)?;
            } // LD
            40 => self.store_fast(s.wrapping_add(simm), 1, t)?, // SB
            41 => self.store_fast(s.wrapping_add(simm), 2, t)?, // SH
            43 => self.store_fast(s.wrapping_add(simm), 4, t)?, // SW
            63 => self.store_fast(s.wrapping_add(simm), 8, t)?, // SD
            47 if self.cartridge.is_some() => {} // CACHE: coherent uncached RDRAM no-op
            48 | 52 | 56 | 60 if self.cartridge.is_some() => {
                (wb_reg, wb_val) = self.exec_ll_sc(op, rt, s.wrapping_add(simm), t)?;
            }
            // Unaligned 64-bit doubleword halves: big-endian, RAM only.
            26 | 27 | 44 | 45 => {
                (wb_reg, wb_val) = self.exec_unaligned_dword(op, rt, s.wrapping_add(simm), t)?;
            }
            // Unaligned word halves: big-endian, RAM / unmapped RDRAM only (see `unaligned_ram`).
            34 | 38 => {
                let (m, k) = match self.unaligned_ram::<4>(s.wrapping_add(simm), false)? {
                    UnalignedRam::Ram(p, k) => {
                        if self.rdp_guard_overlaps(p, 4) {
                            return Err(Trap::RdpSyncBarrier);
                        }
                        (u32::from_be_bytes(self.ram[p..p + 4].try_into().unwrap()), k)
                    }
                    UnalignedRam::UnmappedRdram(k) => (0, k),
                };
                wb_reg = rt;
                wb_val = if op == 34 { lwl(t, m, k) } else { lwr(t, m, k) };
            }
            42 | 46 => {
                let addr = s.wrapping_add(simm);
                if let UnalignedRam::Ram(p, k) = self.unaligned_ram::<4>(addr, true)? {
                    if self.rdp_guard_overlaps(p, 4) {
                        return Err(Trap::RdpSyncBarrier);
                    }
                    let m = u32::from_be_bytes(self.ram[p..p + 4].try_into().unwrap());
                    let v = if op == 42 { swl(t, m, k) } else { swr(t, m, k) };
                    // Checked above: nothing has changed if the address faults.
                    self.ram[p..p + 4].copy_from_slice(&v.to_be_bytes());
                    if !self.dirty.mark_byte_if_not_code(p) {
                        self.icache.sync_step_store(p, 1, &self.ram);
                    }
                }
            }
            _ => return Err(Fault::Unimplemented { pc, word }.into()),
        }
        if wb_reg != 0 {
            self.cpu.gpr[wb_reg] = wb_val;
        }
        if annul {
            // Untaken likely branch: the slot never executes.
            self.cpu.pc = next;
            self.cpu.next_pc = next.wrapping_add(4);
        } else {
            self.cpu.pc = delay;
            self.cpu.next_pc = next;
        }
        // Portable checkpoints can resume at any value of the counter.
        self.cpu.steps = self.cpu.steps.wrapping_add(1);
        if let Some(sys) = &mut self.system {
            sys.delay = !annul
                && (matches!(op, 1..=7 | 20..=23)
                    || op == 0 && matches!(funct, 8 | 9)
                    || op == 17 && rs == 8);
            // The clock ticks first, so an MTC0 to Count or Compare in this
            // instruction has the last word.
            if self.cartridge.is_some() {
                sys.tick_one();
            } else {
                sys.tick(self.cpu.steps);
            }
            if self.rdp_guard_active
                && self
                    .cartridge
                    .as_deref()
                    .is_some_and(|c| c.rdp_queue.needs_yield())
            {
                debug_assert!(sys_op.is_none());
                self.par_frame.pending_clock_devices = Some(pc);
                return Ok(());
            }
            if let Some(v) = &mut self.video {
                clock_devices(
                    v,
                    &mut self.cartridge,
                    &mut self.serial,
                    sys,
                    &mut self.ram,
                    &self.dirty,
                    &mut self.frame_done,
                    &mut self.profile,
                    self.profiling,
                    &mut self.rsp_fault,
                    pc,
                )?;
            }
            if let Some(op) = sys_op {
                match op {
                    SysOp::Write(reg, v) => sys.write(reg, v),
                    SysOp::Eret => {
                        let target = sys.eret();
                        if let Some(cart) = &mut self.cartridge {
                            cart.tlb.ll_bit = false;
                        }
                        self.jump_to(target);
                    }
                }
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn exec_trap(&self, pc: u64, word: u32, funct: u32, a: u64, b: u64) -> Result<(), Trap> {
        let trap = match funct {
            48 => (a as i64) >= (b as i64),
            49 => a >= b,
            50 => (a as i64) < (b as i64),
            51 => a < b,
            52 => a == b,
            _ => a != b,
        };
        if trap {
            return Err(self.exception(cop0::EXC_TRAP, Fault::Unimplemented { pc, word }));
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn exec_cop0(
        &mut self,
        pc: u64,
        word: u32,
        rs: usize,
        rt: usize,
        rd: usize,
        t: u64,
        funct: u32,
    ) -> Result<(usize, u64, Option<SysOp>), Trap> {
        let unimpl = Fault::Unimplemented { pc, word };
        let Some(sys) = &self.system else {
            return Err(unimpl.into());
        };
        let reg = rd as u32;
        let steps = self.cpu.steps;
        let mut wb_reg = 0;
        let mut wb_val = 0;
        let mut sys_op = None;
        match (rs, funct) {
            (0, _) if word & 0x7FF == 0 => {
                let v = sys
                    .read(reg)
                    .or_else(|| self.cartridge.as_ref()?.tlb.read_reg(reg, steps))
                    .ok_or(unimpl)?;
                wb_reg = rt;
                wb_val = sext32(v);
            }
            (1, _) if word & 0x7FF == 0 && self.cartridge.is_some() => {
                let v = sys
                    .read(reg)
                    .or_else(|| self.cartridge.as_ref()?.tlb.read_reg(reg, steps))
                    .ok_or(unimpl)?;
                wb_reg = rt;
                wb_val = v;
            }
            (4, _) | (5, _) if word & 0x7FF == 0 && (rs == 4 || self.cartridge.is_some()) => {
                let val = if rs == 4 { sext32(t) } else { t };
                if Cop0::writable(reg, val) {
                    sys_op = Some(SysOp::Write(reg, val));
                } else if let Some(cart) = &mut self.cartridge {
                    if !cart.tlb.write_reg(reg, val) {
                        return Err(unimpl.into());
                    }
                } else {
                    return Err(unimpl.into());
                }
            }
            (16, 1) if word & 0x01FF_FFC0 == 0 && self.cartridge.is_some() => {
                self.cartridge.as_mut().unwrap().tlb.tlbr();
            }
            (16, 2) if word & 0x01FF_FFC0 == 0 && self.cartridge.is_some() => {
                if let Some(ev) = self.cartridge.as_mut().unwrap().tlb.tlbwi_selective() {
                    self.icache.evict_v2s(ev);
                }
            }
            (16, 6) if word & 0x01FF_FFC0 == 0 && self.cartridge.is_some() => {
                if let Some(ev) = self.cartridge.as_mut().unwrap().tlb.tlbwr_selective(steps) {
                    self.icache.evict_v2s(ev);
                }
            }
            (16, 8) if word & 0x01FF_FFC0 == 0 && self.cartridge.is_some() => {
                self.cartridge.as_mut().unwrap().tlb.tlbp();
            }
            (16, 24) if word & 0x01FF_FFC0 == 0 && !sys.delay => sys_op = Some(SysOp::Eret),
            _ => return Err(unimpl.into()),
        }
        Ok((wb_reg, wb_val, sys_op))
    }

    #[cold]
    #[inline(never)]
    fn exec_ll_sc(&mut self, op: u32, rt: usize, addr: u64, t: u64) -> Result<(usize, u64), Trap> {
        let size = if op == 48 || op == 56 { 4 } else { 8 };
        let is_store = op >= 56;
        let phys = self.translate_mapped(addr, size, is_store)?;
        if !is_store {
            let v = self.load_phys_guest(phys, addr, size)?;
            let tlb = &mut self.cartridge.as_mut().unwrap().tlb;
            tlb.ll_addr = phys >> 4;
            tlb.ll_bit = true;
            Ok((rt, if size == 4 { sext32(v) } else { v }))
        } else {
            let ok = self.cartridge.as_ref().unwrap().tlb.ll_bit;
            if ok {
                self.write_phys(phys, addr, size, t)?;
            }
            Ok((rt, u64::from(ok)))
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_unaligned_dword(
        &mut self,
        op: u32,
        rt: usize,
        addr: u64,
        t: u64,
    ) -> Result<(usize, u64), Trap> {
        let is_write = op >= 44;
        match self.unaligned_ram::<8>(addr, is_write)? {
            UnalignedRam::Ram(p, k) => {
                if self.rdp_guard_overlaps(p, 8) {
                    return Err(Trap::RdpSyncBarrier);
                }
                let m = u64::from_be_bytes(self.ram[p..p + 8].try_into().unwrap());
                match op {
                    26 => Ok((rt, ldl(t, m, k))),
                    27 => Ok((rt, ldr(t, m, k))),
                    44 | 45 => {
                        let v = if op == 44 { sdl(t, m, k) } else { sdr(t, m, k) };
                        self.ram[p..p + 8].copy_from_slice(&v.to_be_bytes());
                        if !self.dirty.mark_store_if_not_code(p, 2).0 {
                            self.icache.sync_step_store(p, 2, &self.ram);
                        }
                        Ok((0, 0))
                    }
                    _ => unreachable!(),
                }
            }
            UnalignedRam::UnmappedRdram(k) => match op {
                26 => Ok((rt, ldl(t, 0, k))),
                27 => Ok((rt, ldr(t, 0, k))),
                44 | 45 => Ok((0, 0)),
                _ => unreachable!(),
            },
        }
    }

    /// Decode a 64-bit kernel XKPHYS address (`bits 63..62 == 0b10`, `bits 58..32 == 0`)
    /// to its 32-bit physical address when `COP0 Status.KX` is set.
    #[cold]
    #[inline(never)]
    fn xkphys(&self, addr: u64) -> Option<u32> {
        if (addr >> 62) == 2
            && (addr & 0x07FF_FFFF_0000_0000) == 0
            && self.system.as_ref().is_some_and(|s| s.status & cop0::KX != 0)
        {
            Some(addr as u32)
        } else {
            None
        }
    }

    /// Read-only virtual-to-physical translation for `idle.rs`: supports KSEG0/KSEG1
    /// and (on cartridge machines) TLB-mapped KUSEG/KSSEG/KSEG3 without mutating TLB
    /// miss registers. Non-canonical addresses (including XKPHYS) return `None` so
    /// cached idle folding never bypasses code-page tracking or `Status.KX` changes.
    pub(crate) fn translate_readonly(&self, addr: u64, size: u32) -> Option<u32> {
        if addr % size as u64 != 0 || sext32(addr) != addr {
            return None;
        }
        if (0x8000_0000..=0xBFFF_FFFF).contains(&(addr as u32)) {
            return Some(addr as u32 & 0x1FFF_FFFF);
        }
        self.cartridge.as_ref()?.tlb.translate(addr, false).ok()
    }

    fn translate(&self, addr: u64, size: u32) -> Result<u32, Fault> {
        let pc = self.cpu.pc;
        if addr % size as u64 != 0 {
            return Err(Fault::Unaligned { pc, addr });
        }
        match addr as u32 {
            a @ 0x8000_0000..=0xBFFF_FFFF if sext32(addr) == addr => Ok(a & 0x1FFF_FFFF),
            _ => Err(Fault::Unmapped { pc, addr }), // KUSEG/KSSEG/KSEG3 need the TLB
        }
    }

    /// Translate `addr` for a guest access, consulting the VR4300 TLB on cartridge
    /// machines for KUSEG/KSSEG/KSEG3 and raising architectural TLB exceptions on miss.
    #[inline(always)]
    fn translate_mapped(&mut self, addr: u64, size: u32, is_write: bool) -> Result<u32, Trap> {
        let pc = self.cpu.pc;
        if addr % size as u64 != 0 {
            return Err(Fault::Unaligned { pc, addr }.into());
        }
        if sext32(addr) == addr && (0x8000_0000..=0xBFFF_FFFF).contains(&(addr as u32)) {
            return Ok(addr as u32 & 0x1FFF_FFFF);
        }
        self.translate_tlb(addr, is_write)
    }

    #[cold]
    #[inline(never)]
    fn translate_tlb(&mut self, addr: u64, is_write: bool) -> Result<u32, Trap> {
        let pc = self.cpu.pc;
        if sext32(addr) == addr {
            if let Some(cart) = &mut self.cartridge {
                return match cart.tlb.translate(addr, is_write) {
                    Ok(phys) => Ok(phys),
                    Err(err) => {
                        cart.tlb.populate_miss_regs(addr);
                        let exl = self
                            .system
                            .as_ref()
                            .is_some_and(|s| s.status & cop0::EXL != 0);
                        let code = err.exc_code();
                        Err(if err.uses_refill_vector(exl) {
                            Trap::TlbRefill(code)
                        } else {
                            Trap::Exception(code)
                        })
                    }
                };
            }
        } else if let Some(phys) = self.xkphys(addr) {
            return Ok(phys);
        }
        Err(Fault::Unmapped { pc, addr }.into())
    }

    /// Translate the effective address for a partial load or store before
    /// aligning it, so BadVAddr preserves the offset. An aligned word or
    /// doubleword fits in one TLB page. Unmapped RDRAM (`ram.len()..0x03F0_0000`)
    /// reads zero and drops writes on cartridge machines, matching aligned
    /// accesses; refuse device/ROM accesses since they need semantics beyond a
    /// RAM merge. @ref LLP 0002#d1 @ref LLP 0005#d1
    fn unaligned_ram<const WIDTH: u32>(
        &mut self,
        addr: u64,
        is_write: bool,
    ) -> Result<UnalignedRam, Trap> {
        let phys = self.translate_mapped(addr, 1, is_write)?;
        let mask = WIDTH - 1;
        let p_u32 = phys & !mask;
        let p = p_u32 as usize;
        let k = phys & mask;
        if p.checked_add(WIDTH as usize)
            .is_some_and(|end| end <= self.ram.len())
        {
            return Ok(UnalignedRam::Ram(p, k));
        }
        if self.cartridge.is_some()
            && p >= self.ram.len()
            && p_u32 < 0x03F0_0000
            && p_u32.saturating_add(WIDTH) <= 0x03F0_0000
        {
            return Ok(UnalignedRam::UnmappedRdram(k));
        }
        if Video::decodes(phys) {
            if let Some(v) = &mut self.video {
                v.unsupported = Some(if is_write {
                    Unsupported::Write { addr: phys }
                } else {
                    Unsupported::Read { addr: phys }
                });
            }
        }
        Err(Fault::Unmapped {
            pc: self.cpu.pc,
            addr,
        }
        .into())
    }

    // Host peeks and instruction decoding must not drain the SI or take SP_SEMAPHORE.
    #[cold]
    #[inline(never)]
    fn load_data_slow(&mut self, addr: u64, size: u32) -> Result<u64, Trap> {
        let p = self.translate_mapped(addr, size, false)?;
        self.load_phys_guest(p, addr, size)
    }

    fn load_phys_guest(&mut self, p: u32, addr: u64, size: u32) -> Result<u64, Trap> {
        if in_ram(p as usize, size as usize, self.ram.len())
            && self.rdp_guard_overlaps(p as usize, size as usize)
        {
            return Err(Trap::RdpSyncBarrier);
        }
        if self.cartridge.is_some() {
            // Unmapped RDRAM space above installed RAM up to 0x03EF_FFFF reads as 0 on hardware
            // (N64brew RDRAM_Interface / Memory_map; ares n64/rdram/rdram.hpp, ISC). Used by
            // libultra `osGetMemSize` on 4 MiB consoles. Instruction fetch stays strict.
            if (p as usize) >= self.ram.len()
                && p < 0x03F0_0000
                && p.saturating_add(size) <= 0x03F0_0000
            {
                return Ok(0);
            }
            if (si::PIF_START..si::PIF_END).contains(&p) && (p & 0x7FF) >= 0x7C0 {
                let si_overlap = self
                    .serial
                    .as_ref()
                    .and_then(|s| s.dma_dram_range())
                    .is_some_and(|(a, l)| self.rdp_guard_overlaps(a, l));
                if si_overlap {
                    return Err(Trap::RdpSyncBarrier);
                }
                let serial = self.serial.as_mut().unwrap();
                if serial.remaining() != 0 {
                    let v = self.video.as_mut().unwrap();
                    if let Some((at, len)) = serial.finish(&mut self.ram, &self.dirty, &mut v.state) {
                        if let Some(cart) = self.cartridge.as_deref_mut() {
                            cart.rdp_queue.invalidate_gpu_fb_range(at, len);
                        }
                    }
                    drive_ip2(v, self.system.as_mut().unwrap());
                }
            } else if (p == rsp::SP_SEMAPHORE && size == 4)
                || ((flashram::BASE..flashram::END).contains(&p)
                    && self
                        .cartridge
                        .as_ref()
                        .is_some_and(|c| c.flash.is_present()))
            {
                let v = self.video.as_ref().unwrap();
                return self
                    .cartridge
                    .as_mut()
                    .unwrap()
                    .read_guest(p, size, &v.state)
                    .ok_or_else(|| {
                        Trap::Fault(Fault::Unmapped {
                            pc: self.cpu.pc,
                            addr,
                        })
                    });
            }
        }
        self.read_phys(p, addr, size).map_err(Trap::Fault)
    }

    /// Zero-extended big-endian load of 1, 2, 4 or 8 bytes.
    fn read(&self, addr: u64, size: u32) -> Result<u64, Fault> {
        let p = self.translate(addr, size)?;
        self.read_phys(p, addr, size)
    }

    pub(crate) fn read_phys(&self, p: u32, addr: u64, size: u32) -> Result<u64, Fault> {
        if in_ram(p as usize, size as usize, self.ram.len()) {
            let b = &self.ram[p as usize..p as usize + size as usize];
            return Ok(b.iter().fold(0, |v, &x| v << 8 | x as u64));
        }
        match (p, size) {
            (PAD_ADDR, 4) if self.serial.is_none() => Ok(self.pad as u64),
            (si::STATUS | si::DRAM_ADDR, 4) if self.serial.is_some() => {
                self.device_peek(p).map(u64::from).ok_or(Fault::Unmapped {
                    pc: self.cpu.pc,
                    addr,
                })
            }
            _ if self.cartridge.is_some() && (!Video::decodes(p) || p == vi::MI_MODE) => self
                .serial
                .as_ref()
                .and_then(|si| si.pif_read(p, size))
                .or_else(|| {
                    self.cartridge
                        .as_ref()?
                        .read(p, size, &self.video.as_ref()?.state)
                })
                .ok_or(Fault::Unmapped {
                    pc: self.cpu.pc,
                    addr,
                }),
            _ if self.video.is_some() && Video::decodes(p) => {
                let v = self.video.as_ref().unwrap();
                v.read(p, size, false)
                    .map(u64::from)
                    .map_err(|_| Fault::Unmapped {
                        pc: self.cpu.pc,
                        addr,
                    })
            }
            _ => Err(Fault::Unmapped {
                pc: self.cpu.pc,
                addr,
            }),
        }
    }

    /// Big-endian store of the low 1, 2, 4 or 8 bytes of `v` (device/fault path).
    #[cold]
    #[inline(never)]
    fn write_slow(&mut self, addr: u64, size: u32, v: u64) -> Result<(), Trap> {
        let p = self.translate_mapped(addr, size, true)?;
        self.write_phys(p, addr, size, v)
    }

    fn write_phys(&mut self, phys: u32, addr: u64, size: u32, v: u64) -> Result<(), Trap> {
        let p = phys as usize;
        if in_ram(p, size as usize, self.ram.len()) {
            if self.rdp_guard_overlaps(p, size as usize) {
                return Err(Trap::RdpSyncBarrier);
            }
            let bytes = v.to_be_bytes();
            self.ram[p..p + size as usize].copy_from_slice(&bytes[8 - size as usize..]);
            let words = if size == 8 { 2 } else { 1 };
            if !self.dirty.mark_store_if_not_code(p, words).0 {
                self.icache.sync_step_store(p, words, &self.ram);
            }
            return Ok(());
        }
        // Unmapped RDRAM space above installed RAM up to 0x03EF_FFFF drops writes silently on
        // hardware (N64brew RDRAM_Interface; ares n64/rdram/rdram.hpp, ISC).
        if self.cartridge.is_some()
            && p >= self.ram.len()
            && phys < 0x03F0_0000
            && phys.saturating_add(size) <= 0x03F0_0000
        {
            return Ok(());
        }
        let fault = Fault::Unmapped {
            pc: self.cpu.pc,
            addr,
        };
        if let Some(video) = &mut self.video {
            let mut v = v;
            if let Some(device) = &mut self.cartridge {
                let phys = p as u32;
                if let Some(serial) = self.serial.as_mut() {
                    if (si::PIF_START..si::PIF_END).contains(&phys) && (phys & 0x7FF) >= 0x7C0 {
                        if serial
                            .dma_dram_range()
                            .is_some_and(|(a, l)| device.rdp_queue.overlaps(a, l))
                        {
                            return Err(Trap::RdpSyncBarrier);
                        }
                        // A CPU access on the PIF bus serializes with a pending transfer.
                        if serial.remaining() != 0 {
                            if let Some((at, len)) =
                                serial.finish(&mut self.ram, &self.dirty, &mut video.state)
                            {
                                if let Some(cart) = self.cartridge.as_deref_mut() {
                                    cart.rdp_queue.invalidate_gpu_fb_range(at, len);
                                }
                            }
                            drive_ip2(video, self.system.as_mut().unwrap());
                        }
                        let result = serial.pif_write(phys, size, v).unwrap();
                        return result.map_err(|_| Trap::Fault(fault));
                    }
                }
                if let Some(result) = device.write_mem(phys, size, v) {
                    result.map_err(|_| Trap::Fault(fault))?;
                    return Ok(());
                }
                if size == 4 {
                    if let Some(result) = device.write_register(
                        phys,
                        v as u32,
                        &mut self.ram,
                        &self.dirty,
                        &mut video.state,
                        &mut self.profile,
                        self.profiling,
                        self.cpu.pc,
                    ) {
                        result.map_err(|_| Trap::Fault(fault))?;
                        let q = &device.rdp_queue;
                        self.rdp_guard_active = q.active;
                        if q.active {
                            let c_hi = q.guard_c_lo + q.guard_c_len;
                            if q.guard_z_len != 0 {
                                self.rdp_guard_lo = q.guard_c_lo.min(q.guard_z_lo);
                                self.rdp_guard_hi = c_hi.max(q.guard_z_lo + q.guard_z_len);
                            } else {
                                self.rdp_guard_lo = q.guard_c_lo;
                                self.rdp_guard_hi = c_hi;
                            }
                        }
                        drive_ip2(video, self.system.as_mut().unwrap());
                        return Ok(());
                    }
                    match phys {
                        si::DRAM_ADDR => v &= 0xffffff,
                        si::PIF_RD64B | si::PIF_WR64B => v &= 0x1fff_ffff,
                        _ => {}
                    }
                }
            }
            if let Some(serial) = &mut self.serial {
                if size == 4 && (si::SI_BASE..=si::STATUS).contains(&(p as u32)) {
                    if (p as u32) == si::PIF_WR64B
                        && self
                            .cartridge
                            .as_deref()
                            .is_some_and(|d| d.rdp_queue.overlaps(serial.dram_addr() as usize, 64))
                    {
                        return Err(Trap::RdpSyncBarrier);
                    }
                    match self.cartridge.as_mut() {
                        Some(device) => serial.write_cart(
                            p as u32,
                            v as u32,
                            &self.ram,
                            self.pad,
                            &mut video.state,
                            &mut device.state.eeprom,
                        ),
                        None => serial.write(
                            p as u32,
                            v as u32,
                            &self.ram,
                            self.pad,
                            &mut video.state,
                            false,
                        ),
                    }
                    .map_err(|_| Trap::Fault(fault))?;
                    drive_ip2(video, self.system.as_mut().unwrap());
                    return Ok(());
                }
            }
            // No synthetic frame-done register here: the VI ends frames.
            if !Video::decodes(p as u32) {
                return Err(Trap::Fault(fault));
            }
            if let Err(why) = video.check_write(p as u32, size, v as u32) {
                video.unsupported = Some(why);
                return Err(Trap::Fault(fault));
            }
            video.write(p as u32, v as u32);
            // MI_MASK and V_CURRENT stores move the MI line: drive IP2 now,
            // as the clock no longer does on steps that stay on a line.
            if let Some(sys) = &mut self.system {
                drive_ip2(video, sys);
            }
            return Ok(());
        }
        match (p as u32, size) {
            (FRAME_DONE_ADDR, 4) => Ok(self.frame_done = true),
            _ => Err(Trap::Fault(Fault::Unmapped {
                pc: self.cpu.pc,
                addr,
            })),
        }
    }

    /// Read a RAM word for checks (host access, no side effects).
    pub fn peek(&self, addr: u32) -> Option<u32> {
        self.read(sext32(addr as u64), 4).ok().map(|v| v as u32)
    }

    /// Read an aligned RAM doubleword for checks (host access, no side effects).
    pub fn peek64(&self, addr: u32) -> Option<u64> {
        self.read(sext32(addr as u64), 8).ok()
    }

    /// FNV-1a over everything a snapshot holds.
    pub fn digest(&self) -> u64 {
        let h = self.digest_header();
        if self.ram.len() == RAM_SIZE {
            fnv(h, &self.ram)
        } else {
            memory_digest::hash(h, &self.ram)
        }
    }

    /// Fast deterministic 64-bit sync checksum for live multiplayer frame verification.
    /// Uses dirty-page-cached 4-lane word hashing (`~0.05-0.15 ms` vs `20-35 ms` byte-wise
    /// FNV-1a on mobile ARM) while remaining 100% bit-exact with from-scratch computation.
    pub fn sync_digest(&self) -> u64 {
        let h = self.digest_header_with(true);
        self.dirty.sync_hash(h, &self.ram)
    }

    fn digest_header(&self) -> u64 {
        self.digest_header_with(false)
    }

    #[inline(never)]
    fn digest_header_with(&self, fast_rdp: bool) -> u64 {
        let mut h = hash_cpu_header(self.program, &self.cpu, self.pad);
        if let Some(sys) = &self.system {
            h = fnv(h, &sys.bytes());
        }
        if let Some(v) = &self.video {
            h = fnv(h, &v.state.bytes());
        }
        if let Some(serial) = &self.serial {
            h = fnv(h, &serial.bytes());
        }
        if let Some(cart) = &self.cartridge {
            if fast_rdp {
                h = cart.state.sync_hash_into(h);
                h = cart.rsp.sync_hash_into(h);
                h = cart.fpu.hash_into(h);
                h = cart.audio.state.hash_into(h);
                h = cart.tlb.hash_into(h);
                h = cart.rdp.sync_hash_into(h);
                h = cart.flash.sync_hash_into(h);
            } else {
                h = cart.state.hash_into(h);
                h = cart.rsp.hash_into(h);
                h = cart.fpu.hash_into(h);
                h = cart.audio.state.hash_into(h);
                h = cart.tlb.hash_into(h);
                h = cart.rdp.hash_into(h);
                h = cart.flash.hash_into(h);
            }
        } else if let Some(regs) = &self.fpr {
            for bits in regs.iter() {
                h = fnv(h, &bits.to_be_bytes());
            }
        }
        h
    }
}

#[inline(never)]
fn hash_cpu_header(program: u64, c: &Cpu, pad: u32) -> u64 {
    let mut h = fnv(FNV_SEED, &program.to_le_bytes());
    for v in &c.gpr {
        h = fnv(h, &v.to_le_bytes());
    }
    for v in [c.hi, c.lo, c.pc, c.next_pc, c.steps, pad as u64] {
        h = fnv(h, &v.to_le_bytes());
    }
    h
}

impl<R> Snapshot<R> {
    pub(crate) fn digest_header(&self) -> u64 {
        digest_snapshot_header_parts(
            self.program,
            &self.cpu,
            self.pad,
            self.system.as_ref(),
            self.video.as_ref(),
            self.serial.as_ref(),
            self.cart_state.as_ref(),
            self.rsp.as_deref(),
            self.fpu.as_deref(),
            self.audio.as_ref(),
            self.tlb.as_deref(),
            self.rdp.as_deref(),
            self.flash.as_deref(),
            self.fpr.as_deref(),
        )
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn digest_snapshot_header_parts(
    program: u64,
    cpu: &Cpu,
    pad: u32,
    system: Option<&Cop0>,
    video: Option<&ViState>,
    serial: Option<&si::Serial>,
    cart_state: Option<&cartridge::CartState>,
    rsp: Option<&rsp::Rsp>,
    fpu: Option<&fpu::Fpu>,
    audio: Option<&ai::AiState>,
    tlb: Option<&tlb::Tlb>,
    rdp: Option<&rdp::RdpState>,
    flash: Option<&flashram::FlashRam>,
    fpr: Option<&[u32; 32]>,
) -> u64 {
    let mut h = hash_cpu_header(program, cpu, pad);
    if let Some(sys) = system {
        h = fnv(h, &sys.bytes());
    }
    if let Some(v) = video {
        h = fnv(h, &v.bytes());
    }
    if let Some(serial) = serial {
        h = fnv(h, &serial.bytes());
    }
    if let (
        Some(cart_state),
        Some(rsp),
        Some(fpu),
        Some(audio),
        Some(tlb),
        Some(rdp),
        Some(flash),
    ) = (cart_state, rsp, fpu, audio, tlb, rdp, flash)
    {
        h = cart_state.hash_into(h);
        h = rsp.hash_into(h);
        h = fpu.hash_into(h);
        h = audio.hash_into(h);
        h = tlb.hash_into(h);
        h = rdp.hash_into(h);
        h = flash.hash_into(h);
    } else if let Some(regs) = fpr {
        for bits in regs.iter() {
            h = fnv(h, &bits.to_be_bytes());
        }
    }
    h
}

impl Machine {

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot_with(self.ram.clone())
    }

    #[inline(never)]
    fn snapshot_header(&self) -> Snapshot<()> {
        Snapshot {
            format: self.format(),
            program: self.program,
            cpu: self.cpu.clone(),
            ram: (),
            pad: self.pad,
            system: self.system.clone(),
            video: self.video.as_ref().map(|v| v.state.clone()),
            cart_state: self.cartridge.as_ref().map(|c| c.state.clone()),
            rsp: self.cartridge.as_ref().map(|c| c.rsp.clone()),
            fpu: self.cartridge.as_ref().map(|c| Box::new(c.fpu.clone())),
            audio: self.cartridge.as_ref().map(|c| c.audio.state.clone()),
            tlb: self.cartridge.as_ref().map(|c| c.tlb.clone()),
            rdp: self.cartridge.as_ref().map(|c| c.rdp.clone()),
            flash: self.cartridge.as_ref().map(|c| c.flash.clone()),
            serial: self.serial.clone(),
            fpr: self.fpr.clone(),
        }
    }

    fn snapshot_with<R>(&self, ram: R) -> Snapshot<R> {
        let h = self.snapshot_header();
        Snapshot {
            format: h.format,
            program: h.program,
            cpu: h.cpu,
            ram,
            pad: h.pad,
            system: h.system,
            video: h.video,
            cart_state: h.cart_state,
            rsp: h.rsp,
            fpu: h.fpu,
            audio: h.audio,
            tlb: h.tlb,
            rdp: h.rdp,
            flash: h.flash,
            serial: h.serial,
            fpr: h.fpr,
        }
    }

    /// Restore a snapshot from the same snapshot format and program image. Clears any fault.
    pub fn restore(&mut self, s: &Snapshot) -> Result<(), RestoreError> {
        self.apply_snapshot(s)
    }

    // Portable checkpoints borrow the payload so restoring also takes just
    // one RAM copy, even with the expansion installed.
    fn apply_snapshot(&mut self, s: &Snapshot<impl pages::RamImage>) -> Result<(), RestoreError> {
        self.apply_snapshot_inner(s, None, false)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn apply_snapshot_state(
        &mut self,
        format: u32,
        program: u64,
        cpu: &Cpu,
        pad: u32,
        system: Option<&Cop0>,
        video: Option<&ViState>,
        cart_state: Option<&cartridge::CartState>,
        rsp_state: Option<&Box<rsp::Rsp>>,
        fpu_state: Option<&Box<fpu::Fpu>>,
        audio_state: Option<&ai::AiState>,
        tlb_state: Option<&Box<tlb::Tlb>>,
        rdp_state: Option<&Box<rdp::RdpState>>,
        flash_state: Option<&Box<flashram::FlashRam>>,
        serial: Option<&si::Serial>,
        fpr: Option<&Box<[u32; 32]>>,
        trusted_internal: bool,
    ) -> Result<(), RestoreError> {
        if format != self.format()
            || cart_state.is_some() != self.cartridge.is_some()
            || rsp_state.is_some() != self.cartridge.is_some()
            || fpu_state.is_some() != self.cartridge.is_some()
            || audio_state.is_some() != self.cartridge.is_some()
            || tlb_state.is_some() != self.cartridge.is_some()
            || rdp_state.is_some() != self.cartridge.is_some()
            || flash_state.is_some() != self.cartridge.is_some()
            || system.is_some() != self.system.is_some()
            || video.is_some() != self.video.is_some()
            || serial.is_some() != self.serial.is_some()
            || fpr.is_some() != self.fpr.is_some()
        {
            return Err(RestoreError::Format(format));
        }
        if program != self.program {
            return Err(RestoreError::Program(program));
        }
        if !trusted_internal {
            if system.is_some_and(|c| !c.valid()) {
                return Err(RestoreError::Cop0);
            }
            if let (Some(v), Some(c)) = (video, system) {
                // IP2 must equal the MI line, and no other external line has a source.
                let ip2 = if v.line() { vi::IP2 } else { 0 };
                if !v.valid(serial.is_some(), cart_state.is_some())
                    || c.cause & 0x7C00 != ip2
                    || serial.is_some_and(|si| !si.valid_irq(v, cart_state.is_some()))
                {
                    return Err(RestoreError::Cop0);
                }
            }
        }
        if let (
            Some(cart),
            Some(pi),
            Some(rsp_state),
            Some(fpu_state),
            Some(audio_state),
            Some(tlb_state),
            Some(rdp_state),
            Some(flash_state),
        ) = (
            &mut self.cartridge,
            cart_state,
            rsp_state,
            fpu_state,
            audio_state,
            tlb_state,
            rdp_state,
            flash_state,
        ) {
            if trusted_internal {
                // `PageSnapshot` is an opaque in-process capture from a valid `Machine`;
                // verify device kinds match without re-scanning 128 KiB FlashRAM/SRAM zeros.
                if flash_state.kind != cart.flash.kind || pi.eeprom.kind != cart.state.eeprom.kind {
                    return Err(RestoreError::Cop0);
                }
            } else if !cart.accepts_state(pi, flash_state, self.ram.len())
                || fpu_state.fcsr & !fpu::FCSR_WRITABLE != 0
                || !audio_state.valid(self.ram.len())
            {
                return Err(RestoreError::Cop0);
            }
            cart.state = pi.clone();
            cart.rsp.restore_from(rsp_state);
            self.rsp_pace.reset();
            cart.fpu = (**fpu_state).clone();
            cart.audio.state = audio_state.clone();
            cart.audio.clear_output();
            cart.tlb = tlb_state.clone();
            cart.rdp.restore_from(rdp_state);
            cart.rdp_queue.invalidate();
            cart.flash = flash_state.clone();
        }
        self.par_frame.in_frame = false;
        self.par_frame.pending_clock_devices = None;
        self.rdp_guard_active = false;
        self.trivial_spin_pc = u64::MAX;
        self.icache.invalidate_v2s();
        match (&mut self.fpr, fpr) {
            (Some(dst), Some(src)) => dst.clone_from(src),
            (dst, src) => *dst = src.cloned(),
        }
        self.serial = serial.cloned();
        self.cpu = cpu.clone();
        self.system = system.cloned();
        if let (Some(v), Some(state)) = (&mut self.video, video) {
            v.state = state.clone();
            v.clear_output();
        }
        self.pad = pad;
        self.frame_done = false;
        self.fault = None;
        self.rsp_fault = None;
        Ok(())
    }

    fn apply_snapshot_inner(
        &mut self,
        s: &Snapshot<impl pages::RamImage>,
        delta_restore: Option<(u64, &[u64; pages::MAX_DIRTY_WORDS])>,
        trusted_internal: bool,
    ) -> Result<(), RestoreError> {
        if s.ram.bytes() != self.ram.len() {
            return Err(RestoreError::Size(s.ram.bytes()));
        }
        self.apply_snapshot_state(
            s.format,
            s.program,
            &s.cpu,
            s.pad,
            s.system.as_ref(),
            s.video.as_ref(),
            s.cart_state.as_ref(),
            s.rsp.as_ref(),
            s.fpu.as_ref(),
            s.audio.as_ref(),
            s.tlb.as_ref(),
            s.rdp.as_ref(),
            s.flash.as_ref(),
            s.serial.as_ref(),
            s.fpr.as_ref(),
            trusted_internal,
        )?;
        if let Some((target_epoch, changed_mask)) = delta_restore {
            let pre_jit_ep = self.dirty.jit_epoch();
            s.ram.restore_masked(&mut self.ram, changed_mask, self.dirty.word_count());
            self.dirty.sync_delta_restore(target_epoch, changed_mask);
            let restored_fr = self.system.as_ref().is_none_or(|c| {
                (c.status & cop0::FR != 0) || (c.status == cop0::STATUS_RESET)
            });
            let overlaps = self.cpu_jit.overlaps_mask(changed_mask);
            if !overlaps && (!self.cpu_jit_active || self.cpu_jit.active_fpu_fr == restored_fr) {
                self.cpu_jit.on_delta_restore();
            } else if self.cpu_jit_active
                && self.cpu_jit.active_fpu_fr == restored_fr
                && pre_jit_ep == self.cpu_jit.jit_check_epoch
                && self.cpu_jit.active_code_unchanged(&self.ram)
            {
                // Shared `.text+.data` page restored: `.data` changed, but every compiled JIT
                // instruction word still matches `active_hash`. Re-arm ICache traps and keep JIT hot!
                self.cpu_jit.rearm_traps(&self.ram, &self.dirty, &mut self.icache);
                self.cpu_jit.on_delta_restore();
            } else {
                self.invalidate_cpu_jit_for_restore();
            }
        } else {
            s.ram.restore_into(&mut self.ram);
            self.dirty.invalidate();
            self.invalidate_cpu_jit_for_restore();
        }
        Ok(())
    }
}

/// Devices advance on retired instructions, including synchronous
/// exceptions. If transfers and scanout coincide, DMA reaches RAM first.
/// Recompute the shared IP2 line only on events or register writes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn clock_devices(
    v: &mut Video,
    cartridge: &mut Option<Box<cartridge::Cartridge>>,
    serial: &mut Option<si::Serial>,
    sys: &mut Cop0,
    ram: &mut [u8],
    dirty: &pages::DirtyPages,
    frame_done: &mut bool,
    profile: &mut FrameProfile,
    profiling: bool,
    rsp_fault: &mut Option<rsp::RspFault>,
    pc: u64,
) -> Result<(), Fault> {
    if let Some(cart) = cartridge {
        match cart.tick(ram, dirty, &mut v.state, profile, profiling, pc) {
            Ok(true) => drive_ip2(v, sys),
            Ok(false) => {}
            Err(rf) => {
                *rsp_fault = Some(rf);
                return Err(rsp_fault_to_fault(rf, pc));
            }
        }
    }
    if let Some(si) = serial {
        let (done, written) = si.tick(ram, dirty, &mut v.state);
        if let Some((at, len)) = written {
            if let Some(cart) = cartridge.as_deref_mut() {
                cart.rdp_queue.invalidate_gpu_fb_range(at, len);
            }
        }
        if done {
            drive_ip2(v, sys);
        }
    }
    match v.tick(ram, profile, profiling) {
        Ok(Tick::Idle) => return Ok(()),
        Ok(Tick::Frame) => *frame_done = true,
        Ok(Tick::Line) => {}
        Err(why) => {
            v.unsupported = Some(why);
            let Unsupported::Scanout { addr } = why else {
                unreachable!("ticks fail only on scanout")
            };
            return Err(Fault::Unmapped {
                pc,
                addr: addr as u64,
            });
        }
    }
    drive_ip2(v, sys);
    Ok(())
}

/// The CPU-side fault for an RSP fault during the step of the instruction at `pc`.
fn rsp_fault_to_fault(rf: rsp::RspFault, pc: u64) -> Fault {
    Fault::Rsp { pc, fault: rf }
}

/// Cause.IP2 from the MI interrupt line.
#[inline(always)]
pub(crate) fn drive_ip2(v: &Video, sys: &mut Cop0) {
    sys.cause = sys.cause & !vi::IP2 | if v.state.line() { vi::IP2 } else { 0 };
}

#[cfg(test)]
mod cpu_jit_misc_tests {
    use super::*;

    #[test]
    fn cpu_jit_misc_tag76_reads_context_and_bails_on_non_status_cop0_ops() {
        let mut rom = vec![0u8; 0x101000];
        rom[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
        let mut m = cartridge::load(&rom, 4).unwrap();
        m.cartridge.as_deref_mut().unwrap().tlb.context = 0x1234_5670;
        let orig_status = m.system.as_ref().unwrap().status;
        m.system.as_mut().unwrap().epc = 0x8000_BEEF;

        // MFC0 r5, CONTEXT (tag=76, a=5, b=4, c=0) must return CONTEXT, not EPC.
        let mfc0_ctx = 76u32 | (5u32 << 8) | (4u32 << 16);
        assert_eq!(m.cpu_jit_misc(mfc0_ctx, 0, 0), 0);
        assert_eq!(m.cpu.gpr[5], sext32(0x1234_5670));

        // MTC0 r6, EPC (tag=76, a=6, b=14, c=1) must bail (return 1) without mutating STATUS.
        m.cpu.gpr[6] = 0x0000_0400;
        let mtc0_epc = 76u32 | (6u32 << 8) | (14u32 << 16) | (1u32 << 24);
        assert_eq!(m.cpu_jit_misc(mtc0_epc, 0, 0), 1);
        assert_eq!(m.system.as_ref().unwrap().status, orig_status);

        // TLBWR (c=2) and ERET (c=3) must bail without mutating STATUS.
        let tlbwr = 76u32 | (2u32 << 24);
        let eret = 76u32 | (3u32 << 24);
        assert_eq!(m.cpu_jit_misc(tlbwr, 0, 0), 1);
        assert_eq!(m.cpu_jit_misc(eret, 0, 0), 1);
        assert_eq!(m.system.as_ref().unwrap().status, orig_status);
    }

    #[test]
    fn ram_burst_executes_past_jit_trap_when_cu1_disabled_and_matches_single_step() {
        let mut rom = vec![0u8; 0x101000];
        rom[0..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
        // Program at 0x8000_0400 (phys 0x0400, word idx 0x100):
        //   0x400: addiu t0 (8), r0, 20
        //   0x404: addiu s0 (16), r0, 0
        //   0x408: addiu t0 (8), t0, -1     <-- JIT_TRAP installed here (page 0, word 0x102)
        //   0x40c: bne   t0 (8), r0, -2     (back to 0x408)
        //   0x410: addiu s0 (16), s0, 3     (delay slot)
        //   0x414: beq   r0, r0, -1
        //   0x418: nop
        let prog: [u32; 7] = [
            (9 << 26) | (8 << 16) | 20,
            (9 << 26) | (16 << 16),
            (9 << 26) | (8 << 21) | (8 << 16) | 0xFFFF,
            (5 << 26) | (8 << 21) | 0xFFFE,
            (9 << 26) | (16 << 21) | (16 << 16) | 3,
            (4 << 26) | 0xFFFF,
            0,
        ];
        for (i, w) in prog.iter().enumerate() {
            let off = 0x1000 + i * 4;
            rom[off..off + 4].copy_from_slice(&w.to_be_bytes());
        }

        // Case 1: CU1 = 0 (`0x0000_FF01`) with active JIT trap on 0x8000_0408.
        let mut fast = cartridge::load(&rom, 4).unwrap();
        let mut single = cartridge::load(&rom, 4).unwrap();
        fast.system.as_mut().unwrap().status = 0x0000_FF01;
        single.system.as_mut().unwrap().status = 0x0000_FF01;
        fast.cpu_jit_active = true;
        fast.cpu_jit.active_fpu_fr = false;
        fast.icache.set_jit_traps(
            &[0],
            vec![(0, 0x102)],
            &mut fast.cpu_jit.jit_traps,
            &fast.ram,
            &fast.dirty,
        );
        // Must execute all 62 steps (2 setup + 20 * 3 loop) in ONE burst without bailing on trap 82.
        let (done, _) = fast.run_ram_burst(62, false, u64::MAX);
        assert_eq!(done, 62);
        for _ in 0..62 {
            single.step().unwrap();
        }
        assert_eq!(fast.cpu.gpr[16], 60);
        assert_eq!(fast.digest(), single.digest());

        // Case 2: CU1 = 1 (`0x2000_FF01`) -> breaks cleanly when reaching trap at done > 0,
        // and executes past trap when entered directly at done == 0 (e.g. after JIT declined).
        let mut m2 = cartridge::load(&rom, 4).unwrap();
        let mut ref2 = cartridge::load(&rom, 4).unwrap();
        m2.system.as_mut().unwrap().status = 0x2000_FF01;
        ref2.system.as_mut().unwrap().status = 0x2000_FF01;
        m2.cpu_jit_active = true;
        m2.cpu_jit.active_fpu_fr = false;
        m2.icache.set_jit_traps(
            &[0],
            vec![(0, 0x102)],
            &mut m2.cpu_jit.jit_traps,
            &m2.ram,
            &m2.dirty,
        );
        // Stops right at 0x8000_0408 after 2 setup instructions so outer loop can enter JIT.
        let (d1, _) = m2.run_ram_burst(62, false, u64::MAX);
        assert_eq!(d1, 2);
        assert_eq!(m2.cpu.pc, 0xFFFF_FFFF_8000_0408);
        // Re-entering directly at trapped 0x8000_0408 (`done == 0`) executes 1 full iteration
        // (3 steps) instead of returning `done == 0` into `step_one`.
        let (d2, _) = m2.run_ram_burst(60, false, u64::MAX);
        assert_eq!(d2, 3);
        assert_eq!(m2.cpu.pc, 0xFFFF_FFFF_8000_0408);
        for _ in 0..5 {
            ref2.step().unwrap();
        }
        assert_eq!(m2.digest(), ref2.digest());
    }

    /// Regression test: in-burst `TLBWR` inside `ram_burst<TLB=true>` must selectively evict
    /// `ICache` virtual-PC slots, reset local burst TLB page caches, and stay bit-exact with
    /// single-stepping `Machine::step()`.
    #[test]
    fn ram_burst_tlb_in_burst_tlbwr_matches_single_step() {
        const ENTRY: u32 = 0x8000_0400;
        let mut rom = vec![0u8; 4096 + (1 << 20)];
        rom[0..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
        rom[8..12].copy_from_slice(&ENTRY.to_be_bytes());
        let mtc0 = |rt: u32, rd: u32| (16 << 26) | (4 << 21) | (rt << 16) | (rd << 11);
        let lw = |rt: u32, off: i32, rs: u32| (35 << 26) | (rs << 21) | (rt << 16) | ((off as u32) & 0xFFFF);
        let sw = |rt: u32, off: i32, rs: u32| (43 << 26) | (rs << 21) | (rt << 16) | ((off as u32) & 0xFFFF);
        let ori = |rt: u32, rs: u32, imm: u32| (13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xFFFF);
        let lui = |rt: u32, imm: u32| (15 << 26) | (rt << 16) | (imm & 0xFFFF);
        let tlbwr: u32 = (16 << 26) | (16 << 21) | 6;
        // Pre-populate RDRAM physical page 0x0002_0000 with 0x1122_3344 and 0x0002_2000 with 0x5566_7788.
        // Map KUSEG 0x0010_0000 -> 0x0002_0000 (D=1,V=1,G=1), load it, then remap via TLBWR in-burst
        // to 0x0002_2000 and load again!
        let lo_a: u32 = ((0x0002_0000 >> 12) << 6) | 0x1F;
        let lo_b: u32 = ((0x0002_2000 >> 12) << 6) | 0x1F;
        let prog: [u32; 22] = [
            // Setup KUSEG base $t0 = 0x0010_0000
            lui(8, 0x0010),
            // Write physical values via KSEG0
            lui(9, 0x8002),
            lui(10, 0x1122),
            ori(10, 10, 0x3344),
            sw(10, 0, 9),
            lui(10, 0x5566),
            ori(10, 10, 0x7788),
            sw(10, 0x2000, 9),
            // EntryLo0 = lo_a, EntryLo1 = lo_a, PageMask = 0, TLBWR (first mapping)
            ori(11, 0, lo_a),
            mtc0(11, tlb::ENTRY_LO0),
            mtc0(11, tlb::ENTRY_LO1),
            mtc0(0, tlb::PAGE_MASK),
            tlbwr,
            // Load from KUSEG 0x0010_0000 (caches ld_vpage = 0x0010_0000 -> 0x0002_0000)
            lw(16, 0, 8),
            // Remap via TLBWR to lo_b (must invalidate ld_vpage inside ram_burst!)
            ori(12, 0, lo_b),
            mtc0(12, tlb::ENTRY_LO0),
            mtc0(12, tlb::ENTRY_LO1),
            tlbwr,
            // Load from KUSEG 0x0010_0000 again (must see 0x5566_7788, not stale 0x1122_3344!)
            lw(17, 0, 8),
            0,
            (4 << 26) | 0xFFFF,
            0,
        ];
        for (i, w) in prog.iter().enumerate() {
            let off = 0x1000 + i * 4;
            rom[off..off + 4].copy_from_slice(&w.to_be_bytes());
        }
        let mut fast = cartridge::load(&rom, 4).unwrap();
        let mut slow = cartridge::load(&rom, 4).unwrap();
        // Pre-seed EntryHi = 0x0010_0000 & Wired = 31 so TLBWR always targets slot 31 deterministically.
        for m in [&mut fast, &mut slow] {
            let tlb = &mut m.cartridge.as_deref_mut().unwrap().tlb;
            tlb.write_reg(tlb::ENTRY_HI, 0x0010_0000);
            tlb.write_reg(tlb::WIRED, 31);
        }
        let (done, _) = fast.run_ram_burst_tlb(20, false, u64::MAX);
        assert_eq!(done, 20, "all 20 steps including two TLBWRs must retire in-burst");
        for _ in 0..20 {
            slow.step().unwrap();
        }
        assert_eq!(fast.cpu.gpr[16], 0x1122_3344);
        assert_eq!(fast.cpu.gpr[17], 0x5566_7788);
        assert_eq!(fast.digest(), slow.digest());
    }

    /// Regression test for the NMFE yielding (`rdp_begin_frame` + `rdp_step_chunk`) vs
    /// synchronous (`step_frame`) divergence: when an RSP `MTC0 DPC_END` inside
    /// `ram_burst_step_rsp_nonquiet` dirties a code-clean page (`dirty.code_epoch() != pre_epoch`)
    /// and returns `0` early, the cached RSP `dpc_regs` must still be refreshed before any
    /// subsequent quiet RSP `MFC0 c9` (`DPC_CURRENT`) executes.
    #[test]
    fn rdp_step_chunk_refreshes_rsp_dpc_regs_after_code_epoch_early_exit() {
        use crate::asm::*;
        const DL1: u32 = 0x2000;
        const DL2: u32 = 0x2100;
        // Page 0 (0x0000..0x0FFF) holds CPU code (`0x400..`), so an RDP FillRect into 0x0E00
        // touches a code-clean page and bumps `dirty.code_epoch()` inside `tick_rsp_dpc_fast`!
        let mtc0_rsp = |rt: u32, rd: u32| 0x4080_0000 | (rt << 16) | (rd << 11);
        let mfc0_rsp = |rt: u32, rd: u32| 0x4000_0000 | (rt << 16) | (rd << 11);

        // RSP program:
        //   1. Submit DL1 (sets color image to 0x0E00 on code page 0, FillRect 1x1, SyncFull)
        //      -> updates DPC_CURRENT = DL1 + 24 AND bumps dirty.code_epoch() -> returns 0!
        //   2. Immediately read DPC_CURRENT via `MFC0 $t3, c9` (allowed in quiet burst!)
        //   3. Submit DL2 (just SyncFull) -> updates DPC_CURRENT = DL2 + 8
        //   4. Read DPC_CURRENT via `MFC0 $t4, c9` and store both into DMEM[0..8], then BREAK.
        let rsp_prog: [u32; 16] = [
            ori(T0, ZERO, DL1 as u16),
            ori(T1, ZERO, (DL1 + 24) as u16),
            mtc0_rsp(T0, 8),  // DPC_START = DL1
            mtc0_rsp(T1, 9),  // DPC_END = DL1 + 24 (bumps code_epoch!)
            NOP,
            mfc0_rsp(T3, 10), // MFC0 t3, DPC_CURRENT (must see DL1 + 24, not 0!)
            ori(T0, ZERO, DL2 as u16),
            ori(T1, ZERO, (DL2 + 8) as u16),
            mtc0_rsp(T0, 8),  // DPC_START = DL2
            mtc0_rsp(T1, 9),  // DPC_END = DL2 + 8
            NOP,
            mfc0_rsp(T4, 10), // MFC0 t4, DPC_CURRENT (must see DL2 + 8!)
            sw(T3, 0, ZERO),
            sw(T4, 4, ZERO),
            0x0D, // BREAK
            NOP,
        ];
        // DL1: SetColorImage(RGBA16, w=16, base=0x0E00), FillRect(0,0,1,1), SyncFull
        let dl1: [u64; 3] = [
            (0x3Fu64 << 56) | (2u64 << 51) | 15u64 << 32 | 0x0E00,
            (0x36u64 << 56) | (1u64 << 44) | (1u64 << 32),
            0x29u64 << 56,
        ];
        // DL2: SyncFull
        let dl2: [u64; 1] = [0x29u64 << 56];

        let mut cpu = vec![
            lui(T0, 0xA440),
            ori(T1, ZERO, 2),
            sw(T1, 0x00, T0),
            lui(T1, 0x0010),
            sw(T1, 0x04, T0),
            ori(T1, ZERO, 320),
            sw(T1, 0x08, T0),
            ori(T1, ZERO, 31),
            sw(T1, 0x18, T0), // V_SYNC = 31 (16 lines)
            ori(T1, ZERO, 31),
            sw(T1, 0x1C, T0), // H_SYNC = 31 (32 steps/line -> 512 steps/frame)
            lui(A0, 0xA400),
        ];
        for (i, &w) in rsp_prog.iter().enumerate() {
            cpu.extend([
                lui(T1, (w >> 16) as u16),
                ori(T1, T1, w as u16),
                sw(T1, 0x1000 + (i * 4) as i16, A0),
            ]);
        }
        cpu.extend([
            lui(A1, 0xA404),
            lui(A2, 0xA408),
            sw(ZERO, 0, A2),   // SP_PC = 0
            ori(T1, ZERO, 1),  // CLR_HALT
            sw(T1, 0x10, A1),
            // Non-trivial CPU loop (runs in ram_burst alongside RSP!)
            ori(S0, ZERO, 200),
            addiu(S0, S0, -1),
            bne(S0, ZERO, -2),
            addiu(S1, S1, 1),
            beq(ZERO, ZERO, -1),
            NOP,
        ]);

        let mut rom = vec![0u8; 0x10_1000];
        rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
        for (i, w) in cpu.iter().enumerate() {
            rom[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&w.to_be_bytes());
        }
        for (i, w) in dl1.iter().enumerate() {
            let at = 0x1000 + (DL1 as usize - 0x400) + i * 8;
            rom[at..at + 8].copy_from_slice(&w.to_be_bytes());
        }
        for (i, w) in dl2.iter().enumerate() {
            let at = 0x1000 + (DL2 as usize - 0x400) + i * 8;
            rom[at..at + 8].copy_from_slice(&w.to_be_bytes());
        }

        for fold in [false, true] {
            let mut m_sync = cartridge::load(&rom, 4).unwrap();
            let mut m_yield = cartridge::load(&rom, 4).unwrap();
            let mut m_single = cartridge::load(&rom, 4).unwrap();
            for frame in 0..3 {
                let s1 = if fold {
                    m_sync.step_frame_fast(Pad::default(), 50_000).unwrap()
                } else {
                    m_sync.step_frame(Pad::default(), 50_000).unwrap()
                };
                assert!(m_yield.rdp_begin_frame(Pad::default(), 50_000, fold));
                assert_eq!(m_yield.rdp_step_chunk(), RDP_CHUNK_DONE);
                let s2 = m_yield.rdp_frame_steps();
                let f0 = m_single.vi().unwrap().fields;
                m_single.latch(Pad::default());
                while m_single.vi().unwrap().fields == f0 {
                    m_single.step().unwrap();
                }
                assert_eq!(s1, s2, "steps mismatch fold={fold} frame={frame}");
                assert_eq!(
                    m_sync.digest(),
                    m_single.digest(),
                    "sync vs single fold={fold} frame={frame}"
                );
                assert_eq!(
                    m_yield.digest(),
                    m_single.digest(),
                    "yield vs single fold={fold} frame={frame}"
                );
            }
            // Confirm RSP actually observed both updated DPC_CURRENT addresses in DMEM.
            let dmem = &m_yield.cartridge.as_deref().unwrap().rsp.dmem;
            let got1 = u32::from_be_bytes(dmem[0..4].try_into().unwrap());
            let got2 = u32::from_be_bytes(dmem[4..8].try_into().unwrap());
            assert_eq!(got1, DL1 + 24);
            assert_eq!(got2, DL2 + 8);
        }
    }
}
