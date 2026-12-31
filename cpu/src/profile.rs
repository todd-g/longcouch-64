//! Lightweight per-frame subsystem profiler (CPU vs. RSP vs. RDP vs. VI).
//!
//! Profiling state is purely transient observational metadata: it never enters
//! checkpoints, snapshots, or `Machine::digest()`.
//!
//! - Deterministic event counters (`cpu_steps`, `idle_steps`, `rsp_steps`,
//!   `rdp_lists`, `rdp_cmds`, `sp_dmas`, `pi_dmas`, `vi_scans`) are updated
//!   with negligible overhead on both native and `wasm32-unknown-unknown`.
//! - Nanosecond wall-clock attribution (`total_ns`, `rsp_ns`, `rdp_ns`,
//!   `vi_ns`, and derived `cpu_ns`) is active on native targets when
//!   `Machine::set_profiling(true)` is enabled.
//! - RSP time is measured around quiet RSP batches and around RSP ticks that
//!   are not quiet. RSP instructions run elsewhere (interleaved with the CPU
//!   in a burst, or quiet ticks on the per-step path) are not timed one by
//!   one: at the end of the frame they are charged at the nanoseconds per
//!   instruction the frame's quiet batches measured (none without a batch).

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameProfile {
    /// Total CPU instructions retired during the frame (including idle-folded).
    pub cpu_steps: u64,
    /// CPU instructions retired via exact idle-loop folding.
    pub idle_steps: u64,
    /// RSP scalar/vector instructions executed during the frame.
    pub rsp_steps: u64,
    /// RDP command lists submitted during the frame (CPU + RSP XBUS).
    pub rdp_lists: u64,
    /// RDP 64-bit command packets executed during the frame.
    pub rdp_cmds: u64,
    /// SP DMA transfers completed during the frame.
    pub sp_dmas: u64,
    /// PI DMA transfers completed during the frame.
    pub pi_dmas: u64,
    /// VI framebuffer scanouts completed during the frame.
    pub vi_scans: u64,
    /// Total wall-clock nanoseconds spent in `step_frame` (native + profiling enabled).
    pub total_ns: u64,
    /// Wall-clock nanoseconds spent inside RSP instruction/DMA ticks (excluding nested XBUS RDP).
    pub rsp_ns: u64,
    /// Wall-clock nanoseconds spent inside RDP list execution (CPU + XBUS).
    pub rdp_ns: u64,
    /// Wall-clock nanoseconds spent inside VI scanout.
    pub vi_ns: u64,
    /// RSP instructions inside timed spans this frame (see the module docs).
    pub(crate) rsp_timed_steps: u64,
    /// Quiet RSP batches this frame: instructions and nanoseconds, the rate
    /// untimed RSP instructions are charged at.
    pub(crate) rsp_batch_steps: u64,
    pub(crate) rsp_batch_ns: u64,
    /// Non-quiet RSP tick class counters (P2-A diagnostics, transient).
    pub rsp_class_a: u64,
    pub rsp_class_b: u64,
    pub rsp_todram: u64,
    pub rsp_dpc_end: u64,
    pub rsp_other_c: u64,
    /// RSP-ahead window & chunk counters (P2-A diagnostics, transient).
    pub rsp_pace_windows: u64,
    pub rsp_pace_aborts: u64,
    pub rsp_pace_replayed: u64,
    pub rsp_chunk_steps: u64,
    pub rsp_chunk_instrs: u64,
}

impl FrameProfile {
    /// Derived wall-clock nanoseconds attributed to CPU + memory/bus/SI/PI/AI outside RSP/RDP/VI.
    #[inline]
    pub fn cpu_ns(&self) -> u64 {
        self.total_ns
            .saturating_sub(self.rsp_ns.saturating_add(self.rdp_ns).saturating_add(self.vi_ns))
    }

    /// Reset all per-frame counters and timers.
    #[inline]
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Charge the frame's untimed RSP instructions at its timed rate.
    pub(crate) fn settle_rsp(&mut self) {
        let untimed = self.rsp_steps.saturating_sub(self.rsp_timed_steps);
        if untimed > 0 && self.rsp_batch_steps > 0 {
            let ns = u128::from(self.rsp_batch_ns) * u128::from(untimed)
                / u128::from(self.rsp_batch_steps);
            self.rsp_ns = self.rsp_ns.saturating_add(ns as u64);
        }
        self.rsp_timed_steps = self.rsp_steps;
    }

    /// Accumulate another frame's profile into `self`.
    pub fn add_assign(&mut self, other: &Self) {
        self.cpu_steps += other.cpu_steps;
        self.idle_steps += other.idle_steps;
        self.rsp_steps += other.rsp_steps;
        self.rdp_lists += other.rdp_lists;
        self.rdp_cmds += other.rdp_cmds;
        self.sp_dmas += other.sp_dmas;
        self.pi_dmas += other.pi_dmas;
        self.vi_scans += other.vi_scans;
        self.total_ns += other.total_ns;
        self.rsp_ns += other.rsp_ns;
        self.rdp_ns += other.rdp_ns;
        self.vi_ns += other.vi_ns;
        self.rsp_timed_steps += other.rsp_timed_steps;
        self.rsp_batch_steps += other.rsp_batch_steps;
        self.rsp_batch_ns += other.rsp_batch_ns;
        self.rsp_class_a += other.rsp_class_a;
        self.rsp_class_b += other.rsp_class_b;
        self.rsp_todram += other.rsp_todram;
        self.rsp_dpc_end += other.rsp_dpc_end;
        self.rsp_other_c += other.rsp_other_c;
        self.rsp_pace_windows += other.rsp_pace_windows;
        self.rsp_pace_aborts += other.rsp_pace_aborts;
        self.rsp_pace_replayed += other.rsp_pace_replayed;
        self.rsp_chunk_steps += other.rsp_chunk_steps;
        self.rsp_chunk_instrs += other.rsp_chunk_instrs;
    }

    /// Indexed metric lookup for the C/Wasm FFI (`oc_profile_stat`).
    pub fn stat(&self, index: u32) -> u64 {
        match index {
            0 => self.cpu_steps,
            1 => self.idle_steps,
            2 => self.rsp_steps,
            3 => self.rdp_lists,
            4 => self.rdp_cmds,
            5 => self.sp_dmas,
            6 => self.pi_dmas,
            7 => self.vi_scans,
            8 => self.total_ns,
            9 => self.cpu_ns(),
            10 => self.rsp_ns,
            11 => self.rdp_ns,
            12 => self.vi_ns,
            13 => self.rsp_class_a,
            14 => self.rsp_class_b,
            15 => self.rsp_todram,
            16 => self.rsp_dpc_end,
            17 => self.rsp_other_c,
            18 => self.rsp_pace_windows,
            19 => self.rsp_pace_aborts,
            20 => self.rsp_pace_replayed,
            21 => self.rsp_chunk_steps,
            22 => self.rsp_chunk_instrs,
            _ => 0,
        }
    }
}

/// Zero-cost-on-wasm32 wall-clock timestamp helper.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
pub(crate) struct Stamp(std::time::Instant);

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub(crate) struct Stamp;

impl Stamp {
    #[inline(always)]
    pub(crate) fn now() -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Stamp(std::time::Instant::now())
        }
        #[cfg(target_arch = "wasm32")]
        {
            Stamp
        }
    }

    #[inline(always)]
    pub(crate) fn elapsed_ns(self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.0.elapsed().as_nanos() as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            0
        }
    }
}
