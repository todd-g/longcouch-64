//! Machine-level RSP-ahead window pacing (`P2-A` / `LLP 0003#d4`, `LLP 0002#d2`).
//!
//! Provides the 9-function `Machine` pacing contract consumed by both the
//! VR4300 JIT (`P2-B`) and unit/integration tests, plus the shared
//! `safe_store_map` guard-zeroing helper used by the interpreter burst helpers.

#![cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]

use crate::{rsp, vr4300_jit, Machine};

/// Result of executing one exact Class C barrier tick via [`Machine::pace_barrier_tick`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BarrierOutcome {
    Continue,
    Exit,
    Fault,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum PaceMode {
    #[default]
    InStep,
    /// CPU-first quiet grant: `debt` CPU instructions have retired that the RSP still owes.
    Debt,
    /// RSP-ahead window open: RSP has executed `win_total` ticks past `snap`, CPU has retired
    /// `win_consumed` of them (`lag = win_total - win_consumed`).
    Ahead,
}

/// Transient RSP pacing state owned by [`Machine`]. Never serialized or hashed (`W4`).
#[derive(Default)]
pub(crate) struct RspPace {
    pub(crate) mode: PaceMode,
    pub(crate) debt: u32,
    pub(crate) win_total: u32,
    pub(crate) win_consumed: u32,
    pub(crate) win_landings: u32,
    pub(crate) win_at_barrier: bool,
    pub(crate) snap: rsp::RspAheadSnap,
}

impl RspPace {
    #[inline(always)]
    pub(crate) fn reset(&mut self) {
        self.mode = PaceMode::InStep;
        self.debt = 0;
        self.win_total = 0;
        self.win_consumed = 0;
        self.win_landings = 0;
        self.win_at_barrier = false;
    }

    #[inline(always)]
    pub(crate) fn in_step(&self) -> bool {
        self.mode == PaceMode::InStep
    }
}

/// Zero all `safe_store_map` 1 KiB sub-blocks overlapping physical RDRAM range `[lo, lo + len)`.
/// `sync_safe_store_map` only ever clears entries, so zeroed guard sub-blocks survive re-sync.
#[inline]
pub(crate) fn zero_safe_store_map_range(safe_map: *mut u8, lo: usize, len: usize) {
    if len == 0 || safe_map.is_null() {
        return;
    }
    let start_sub = lo >> vr4300_jit::SAFE_MAP_SHIFT;
    let end_sub = ((lo + len - 1) >> vr4300_jit::SAFE_MAP_SHIFT) + 1;
    let cap = vr4300_jit::SAFE_MAP_PAGES * vr4300_jit::SAFE_MAP_SUBS_PER_PAGE;
    if start_sub < cap {
        let n = end_sub.min(cap) - start_sub;
        unsafe { core::ptr::write_bytes(safe_map.add(start_sub), 0, n) };
    }
}

#[inline]
fn landing_range_ok(
    rdp_guard: bool,
    c_lo: usize,
    c_len: usize,
    z_lo: usize,
    z_len: usize,
    ai_lo: usize,
    ai_len: usize,
    da: usize,
    dl: usize,
) -> bool {
    if rdp_guard
        && ((c_len != 0 && da < c_lo + c_len && c_lo < da + dl)
            || (z_len != 0 && da < z_lo + z_len && z_lo < da + dl))
    {
        return false;
    }
    if ai_len != 0 && da < ai_lo + ai_len && ai_lo < da + dl {
        return false;
    }
    true
}

impl Machine {
    #[inline]
    fn pace_hazard_bounds(&self, rdp_guard: bool) -> (usize, usize, usize, usize, usize, usize) {
        let Some(cart) = self.cartridge.as_deref() else {
            return (0, 0, 0, 0, 0, 0);
        };
        let (c_lo, c_len, z_lo, z_len) = if rdp_guard {
            let q = &cart.rdp_queue;
            (q.guard_c_lo, q.guard_c_len, q.guard_z_lo, q.guard_z_len)
        } else {
            (0, 0, 0, 0)
        };
        let (ai_lo, ai_len) = cart
            .audio
            .state
            .dma_dram_range()
            .map_or((0usize, 0usize), |(a, l)| {
                let lo = a & !7;
                let hi = (a + l + 7) & !7;
                (lo, hi - lo)
            });
        (c_lo, c_len, z_lo, z_len, ai_lo, ai_len)
    }

    /// Record `retired` CPU instructions, then try to make at least `want` available
    /// within `horizon`. Returns the credit now available. Touches no CPU state, RDRAM,
    /// Pages, RDP or MI. Pre: RSP in mode 2, `cache` taken, `sync_rsp_dpc_regs()` done.
    /// @ref LLP 0003#d4 [implements]
    pub(crate) fn pace_refill(
        &mut self,
        cache: &rsp::ImemCache,
        retired: u32,
        want: u32,
        horizon: u32,
    ) -> u32 {
        let has_rsp = self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rsp.is_active());
        if !has_rsp {
            self.rsp_pace.reset();
            return 0;
        }
        if retired > 0 {
            self.pace_note(retired);
        }
        if horizon == 0 {
            return 0;
        }

        // 1) Handle an already-open ahead window (consume or extend in place up to 4 * lead_cap).
        if self.rsp_pace.mode == PaceMode::Ahead {
            let lag = self.rsp_pace.win_total - self.rsp_pace.win_consumed;
            if lag >= want {
                return lag.min(horizon);
            }
            if lag == 0 {
                self.pace_commit(cache);
            } else {
                if !self.rsp_pace.win_at_barrier {
                    let rdp_guard = self.rdp_guard_active;
                    let (c_lo, c_len, z_lo, z_len, ai_lo, ai_len) =
                        self.pace_hazard_bounds(rdp_guard);
                    let cart = self.cartridge.as_deref_mut().unwrap();
                    let lead_cap = u32::from(cart.rsp.lead_cap(cache));
                    let max_win = lead_cap.saturating_mul(4);
                    let extra_cap = horizon
                        .saturating_sub(lag)
                        .min(max_win.saturating_sub(self.rsp_pace.win_total))
                        .min(lead_cap);
                    if extra_cap > 0 {
                        let prev_n = cart.rsp.pace_guard_n as usize;
                        let run = cart.rsp.run_ahead(extra_cap, &self.ram, cache, |da, dl| {
                            landing_range_ok(
                                rdp_guard, c_lo, c_len, z_lo, z_len, ai_lo, ai_len, da, dl,
                            )
                        });
                        let new_n = cart.rsp.pace_guard_n as usize;
                        if new_n > prev_n {
                            let safe_map = self.cpu_jit.safe_store_map.as_mut_ptr();
                            for &(lo, len) in &cart.rsp.pace_guards[prev_n..new_n] {
                                zero_safe_store_map_range(safe_map, lo as usize, len as usize);
                            }
                        }
                        self.rsp_pace.win_total += run.ticks;
                        self.rsp_pace.win_landings += run.landings;
                        self.rsp_pace.win_at_barrier = run.stop == rsp::AheadStop::Barrier;
                    }
                }
                return (self.rsp_pace.win_total - self.rsp_pace.win_consumed).min(horizon);
            }
        } else if self.rsp_pace.mode == PaceMode::Debt {
            self.pace_commit(cache);
        }

        // 2) Now strictly in step (`PaceMode::InStep`). Plan the next grant.
        let rdp_guard = self.rdp_guard_active;
        let (c_lo, c_len, z_lo, z_len, ai_lo, ai_len) = self.pace_hazard_bounds(rdp_guard);
        let (safe, dma_rem, can_ahead) = {
            let rsp = &self.cartridge.as_deref().unwrap().rsp;
            let safe = u32::from(rsp.safe_steps_with(cache));
            let dma_rem = rsp.dma_remaining();
            let can = rsp.can_start_ahead_tick(self.ram.len(), cache, |da, dl| {
                landing_range_ok(rdp_guard, c_lo, c_len, z_lo, z_len, ai_lo, ai_len, da, dl)
            });
            (safe, dma_rem, can)
        };
        let dma_cap = if dma_rem > 1 {
            horizon.min(dma_rem - 1)
        } else if dma_rem == 1 {
            0
        } else {
            horizon
        };
        let static_avail = safe.min(dma_cap);

        // Policy step 1: Large static bound (>= 96) or covers the whole horizon — CPU-first, zero snapshot.
        if static_avail >= 96 || (static_avail > 0 && static_avail == horizon) {
            self.rsp_pace.mode = PaceMode::Debt;
            self.rsp_pace.debt = 0;
            return static_avail;
        }

        // Policy step 2: Try RSP-ahead window if first tick is Q/A/B and backoff allows.
        // Never let a soft skip counter force a VR4300 JIT bridge when `static_avail < want`.
        if can_ahead {
            let cart = self.cartridge.as_deref_mut().unwrap();
            let eff_cap = horizon.min(u32::from(cart.rsp.lead_cap(cache)));
            if eff_cap > static_avail && (static_avail < want || !cart.rsp.check_ahead_skip(cache)) {
                cart.rsp.save_ahead_snap(&mut self.rsp_pace.snap);
                let prev_n = cart.rsp.pace_guard_n as usize;
                let run = cart.rsp.run_ahead(eff_cap, &self.ram, cache, |da, dl| {
                    landing_range_ok(rdp_guard, c_lo, c_len, z_lo, z_len, ai_lo, ai_len, da, dl)
                });
                let new_n = cart.rsp.pace_guard_n as usize;
                if new_n > prev_n {
                    let safe_map = self.cpu_jit.safe_store_map.as_mut_ptr();
                    for &(lo, len) in &cart.rsp.pace_guards[prev_n..new_n] {
                        zero_safe_store_map_range(safe_map, lo as usize, len as usize);
                    }
                }
                if run.ticks > 0 {
                    if run.ticks < 36 && run.ticks <= static_avail.saturating_add(16) {
                        cart.rsp.note_short_ahead(cache, self.rsp_pace.snap.quiet.pc());
                    }
                    self.rsp_pace.mode = PaceMode::Ahead;
                    self.rsp_pace.win_total = run.ticks;
                    self.rsp_pace.win_consumed = 0;
                    self.rsp_pace.win_landings = run.landings;
                    self.rsp_pace.win_at_barrier = run.stop == rsp::AheadStop::Barrier;
                    self.profile.rsp_pace_windows += 1;
                    return run.ticks.min(horizon);
                }
                cart.rsp.clear_pace_guards();
            }
        }

        // Policy step 3: Static fallback.
        if static_avail > 0 {
            self.rsp_pace.mode = PaceMode::Debt;
            self.rsp_pace.debt = 0;
            return static_avail;
        }
        0
    }

    /// Record `retired` CPU instructions without planning.
    #[inline]
    pub(crate) fn pace_note(&mut self, retired: u32) {
        if retired == 0 {
            return;
        }
        if !self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rsp.is_active())
        {
            self.rsp_pace.reset();
            return;
        }
        match self.rsp_pace.mode {
            PaceMode::Ahead => {
                self.rsp_pace.win_consumed += retired;
                debug_assert!(self.rsp_pace.win_consumed <= self.rsp_pace.win_total);
            }
            PaceMode::Debt | PaceMode::InStep => {
                self.rsp_pace.mode = PaceMode::Debt;
                self.rsp_pace.debt += retired;
            }
        }
    }

    /// RSP ticks already executed beyond the CPU (0 = in step, or CPU-first debt outstanding).
    #[inline]
    pub(crate) fn pace_lag(&self) -> u32 {
        if !self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rsp.is_active())
        {
            return 0;
        }
        if self.rsp_pace.mode == PaceMode::Ahead {
            self.rsp_pace.win_total - self.rsp_pace.win_consumed
        } else {
            0
        }
    }

    /// True if the RSP is in step with no debt and no window.
    #[inline]
    pub(crate) fn pace_in_step(&self) -> bool {
        if !self
            .cartridge
            .as_deref()
            .is_some_and(|c| c.rsp.is_active())
        {
            return true;
        }
        self.rsp_pace.in_step()
    }

    /// Close a fully consumed window, or settle CPU-first debt. Leaves the RSP in step.
    /// @ref LLP 0003#d4 [implements]
    pub(crate) fn pace_commit(&mut self, cache: &rsp::ImemCache) {
        let Some(cart) = self.cartridge.as_deref_mut() else {
            self.rsp_pace.reset();
            return;
        };
        if !cart.rsp.is_active() {
            cart.rsp.clear_pace_guards();
            self.rsp_pace.reset();
            return;
        }
        match self.rsp_pace.mode {
            PaceMode::InStep => {
                cart.rsp.clear_pace_guards();
            }
            PaceMode::Debt => {
                let d = self.rsp_pace.debt;
                if d > 0 {
                    cart.rsp.run_quiet_unchecked_with_cache(u64::from(d), cache);
                    cart.rsp.advance_dma_countdown(d);
                    self.profile.rsp_steps += u64::from(d);
                }
                self.rsp_pace.reset();
            }
            PaceMode::Ahead => {
                debug_assert_eq!(self.rsp_pace.win_consumed, self.rsp_pace.win_total);
                let tot = self.rsp_pace.win_total;
                let landings = self.rsp_pace.win_landings;
                self.profile.rsp_steps += u64::from(tot);
                self.profile.sp_dmas += u64::from(landings);
                cart.rsp.clear_pace_guards();
                cart.rsp.note_ahead_commit(cache);
                self.rsp_pace.reset();
            }
        }
    }

    /// The CPU stopped `drained` instructions into the remaining credit. Roll back and replay.
    /// @ref LLP 0003#d4 [implements]
    pub(crate) fn pace_abort(&mut self, cache: &rsp::ImemCache, drained: u32) {
        let Some(cart) = self.cartridge.as_deref_mut() else {
            self.rsp_pace.reset();
            return;
        };
        if !cart.rsp.is_active() {
            cart.rsp.clear_pace_guards();
            self.rsp_pace.reset();
            return;
        }
        match self.rsp_pace.mode {
            PaceMode::InStep => {
                if drained > 0 {
                    cart.rsp
                        .run_quiet_unchecked_with_cache(u64::from(drained), cache);
                    cart.rsp.advance_dma_countdown(drained);
                    self.profile.rsp_steps += u64::from(drained);
                }
                cart.rsp.clear_pace_guards();
            }
            PaceMode::Debt => {
                let total = self.rsp_pace.debt + drained;
                if total > 0 {
                    cart.rsp
                        .run_quiet_unchecked_with_cache(u64::from(total), cache);
                    cart.rsp.advance_dma_countdown(total);
                    self.profile.rsp_steps += u64::from(total);
                }
                self.rsp_pace.reset();
            }
            PaceMode::Ahead => {
                let consumed = self.rsp_pace.win_consumed + drained;
                debug_assert!(consumed <= self.rsp_pace.win_total);
                if consumed == self.rsp_pace.win_total {
                    self.rsp_pace.win_consumed = consumed;
                    self.pace_commit(cache);
                    return;
                }
                let start_pc = self.rsp_pace.snap.quiet.pc();
                let landings =
                    cart.rsp
                        .rollback_ahead(consumed, &self.ram, cache, &self.rsp_pace.snap);
                cart.rsp.note_ahead_abort(cache, start_pc, consumed);
                self.profile.rsp_steps += u64::from(consumed);
                self.profile.sp_dmas += u64::from(landings);
                self.profile.rsp_pace_aborts += 1;
                self.profile.rsp_pace_replayed += u64::from(consumed);
                self.rsp_pace.reset();
            }
        }
    }

    /// The next RSP tick is class C (valid when in step, or when ahead and the lead stopped there).
    pub(crate) fn pace_at_barrier(&self) -> bool {
        let Some(cart) = self.cartridge.as_deref() else {
            return false;
        };
        if !cart.rsp.is_active() {
            return false;
        }
        if self.rsp_pace.mode == PaceMode::Ahead {
            return self.rsp_pace.win_at_barrier;
        }
        let rdp_guard = self.rdp_guard_active;
        let (c_lo, c_len, z_lo, z_len, ai_lo, ai_len) = self.pace_hazard_bounds(rdp_guard);
        cart.rsp.next_tick_is_barrier(self.ram.len(), |da, dl| {
            landing_range_ok(rdp_guard, c_lo, c_len, z_lo, z_len, ai_lo, ai_len, da, dl)
        })
    }

    /// Same conditions as `ram_burst_can_step_nonquiet`.
    pub(crate) fn pace_can_barrier_step(&self, rdp_guard: bool) -> bool {
        let (Some(cart), Some(_), Some(_)) = (
            self.cartridge.as_deref(),
            self.video.as_ref(),
            self.system.as_ref(),
        ) else {
            return false;
        };
        if !cart.rsp.is_active() || cart.rsp.single_step() || cart.rsp_starts_timed_draw() {
            return false;
        }
        if cart.rsp.dma_remaining() == 1 {
            if cart.rsp.dma_writes_imem() {
                return false;
            }
            if let Some((da, dl)) = cart.rsp.dma_dram_range(self.ram.len()) {
                let (c_lo, c_len, z_lo, z_len, ai_lo, ai_len) =
                    self.pace_hazard_bounds(rdp_guard);
                if !landing_range_ok(rdp_guard, c_lo, c_len, z_lo, z_len, ai_lo, ai_len, da, dl) {
                    return false;
                }
            }
        }
        true
    }

    /// The CPU has just retired the paired instruction at `prev_pc`. Run the class C tick in order.
    /// Always leaves the RSP strictly in step (`W4`).
    /// @ref LLP 0003#d4 [implements]
    pub(crate) fn pace_barrier_tick(
        &mut self,
        cache: &rsp::ImemCache,
        prev_pc: u64,
        rdp_guard: bool,
    ) -> BarrierOutcome {
        debug_assert!(self.pace_in_step());
        if self.cartridge.is_none() || self.video.is_none() || self.system.is_none() {
            return BarrierOutcome::Exit;
        }
        let (c_lo, c_len, z_lo, z_len) = if rdp_guard {
            let q = &self.cartridge.as_deref().unwrap().rdp_queue;
            (q.guard_c_lo, q.guard_c_len, q.guard_z_lo, q.guard_z_len)
        } else {
            (0, 0, 0, 0)
        };
        let pre_epoch = self.dirty.code_epoch();
        {
            let cart = self.cartridge.as_deref().unwrap();
            match cart.rsp.classify_nonquiet(self.ram.len(), cache) {
                0 => self.profile.rsp_class_a += 1,
                1 => self.profile.rsp_class_b += 1,
                2 => self.profile.rsp_todram += 1,
                3 => self.profile.rsp_dpc_end += 1,
                _ => self.profile.rsp_other_c += 1,
            }
        }

        if !self.profiling {
            let fast = {
                let cart = self.cartridge.as_deref_mut().unwrap();
                cart.rsp
                    .tick_nonquiet_fast(&mut self.ram, &self.dirty, cache)
            };
            if fast == 1 {
                self.profile.rsp_steps += 1;
                return BarrierOutcome::Continue;
            }
            if fast >= 2 {
                self.profile.sp_dmas += 1;
                // Spec §2.3: where `tick_nonquiet_fast` defers the quiet instruction,
                // run that 1 quiet tick immediately so RSP stays strictly in step.
                self.cartridge
                    .as_deref_mut()
                    .unwrap()
                    .rsp
                    .run_quiet_unchecked_with_cache(1, cache);
                self.profile.rsp_steps += 1;
                if fast == 3 && self.dirty.code_epoch() != pre_epoch {
                    return BarrierOutcome::Exit;
                }
                return BarrierOutcome::Continue;
            }
            let dpc_res = {
                let cart = self.cartridge.as_deref_mut().unwrap();
                let v = self.video.as_mut().unwrap();
                cart.tick_rsp_dpc_fast(
                    &mut self.ram,
                    &self.dirty,
                    &mut v.state,
                    &mut self.profile,
                    prev_pc,
                    cache,
                    rdp_guard,
                )
            };
            if let Some(res) = dpc_res {
                return match res {
                    Err(rf) => {
                        self.rsp_fault = Some(rf);
                        let f = super::rsp_fault_to_fault(rf, prev_pc);
                        self.halt(f);
                        BarrierOutcome::Fault
                    }
                    Ok(mi_changed) => {
                        let cart = self.cartridge.as_deref_mut().unwrap();
                        cart.sync_rsp_dpc_regs();
                        if mi_changed {
                            let v = self.video.as_ref().unwrap();
                            let sys = self.system.as_mut().unwrap();
                            super::drive_ip2(v, sys);
                            if sys.interrupt_pending() {
                                self.sync_rdp_guard_flag();
                                return BarrierOutcome::Exit;
                            }
                        }
                        let exit = {
                            let q = &self.cartridge.as_deref().unwrap().rdp_queue;
                            q.active != rdp_guard
                                || q.need_sync
                                || q.want_push
                                || self.dirty.code_epoch() != pre_epoch
                                || (rdp_guard
                                    && (q.guard_c_lo != c_lo
                                        || q.guard_c_len != c_len
                                        || q.guard_z_lo != z_lo
                                        || q.guard_z_len != z_len))
                        };
                        self.sync_rdp_guard_flag();
                        if exit {
                            BarrierOutcome::Exit
                        } else {
                            BarrierOutcome::Continue
                        }
                    }
                };
            }
        }

        let tick_res = {
            let cart = self.cartridge.as_deref_mut().unwrap();
            let v = self.video.as_mut().unwrap();
            let dma_landing = cart.rsp.dma_remaining() == 1;
            let suppress = dma_landing && (!rdp_guard || !cart.rdp_queue.gpu_mode);
            if suppress {
                cart.rdp_queue.no_new_batch = true;
            }
            let r = cart.tick_rsp_only(
                &mut self.ram,
                &self.dirty,
                &mut v.state,
                &mut self.profile,
                self.profiling,
                prev_pc,
            );
            if suppress {
                cart.rdp_queue.no_new_batch = false;
            }
            r
        };
        match tick_res {
            Err(rf) => {
                self.rsp_fault = Some(rf);
                let f = super::rsp_fault_to_fault(rf, prev_pc);
                self.halt(f);
                BarrierOutcome::Fault
            }
            Ok(mi_changed) => {
                let cart = self.cartridge.as_deref_mut().unwrap();
                cart.sync_rsp_dpc_regs();
                if mi_changed {
                    let v = self.video.as_ref().unwrap();
                    let sys = self.system.as_mut().unwrap();
                    super::drive_ip2(v, sys);
                    if sys.interrupt_pending() {
                        self.sync_rdp_guard_flag();
                        return BarrierOutcome::Exit;
                    }
                }
                let exit = {
                    let cart = self.cartridge.as_deref().unwrap();
                    let q = &cart.rdp_queue;
                    q.active != rdp_guard
                        || q.need_sync
                        || q.want_push
                        || !cart.rsp.is_active()
                        || cart.rsp.halted()
                        || cart.rsp.single_step()
                        || self.dirty.code_epoch() != pre_epoch
                        || (rdp_guard
                            && (q.guard_c_lo != c_lo
                                || q.guard_c_len != c_len
                                || q.guard_z_lo != z_lo
                                || q.guard_z_len != z_len))
                };
                self.sync_rdp_guard_flag();
                if exit {
                    BarrierOutcome::Exit
                } else {
                    BarrierOutcome::Continue
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{asm, cartridge, pages, rsp};

    fn mtc0_rsp(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
    }
    fn mfc0_rsp(rt: u32, rd: u32) -> u32 {
        (0x10 << 26) | (rt << 16) | (rd << 11)
    }
    const RSP_BREAK: u32 = 0x0D;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
    }

    /// Test 1 (Spec §3.4): `run_ahead` equals tick-by-tick `tick_with_dpc` for random microcode
    /// mixing Q, A, B, and C: `to_bytes()` and RDRAM equal at every prefix length.
    #[test]
    fn run_ahead_matches_tick_by_tick_on_random_q_a_b_c_mix() {
        for seed in 1..=24u64 {
            let mut rng = Lcg(seed ^ 0xA5A5_1234_5678_9ABC);
            let mut ram = vec![0u8; 64 * 1024];
            for b in ram.iter_mut() {
                *b = rng.next() as u8;
            }
            let mut code: Vec<u32> = Vec::new();
            // Seed registers with safe DMEM/RDRAM addresses and DMA lengths.
            code.push(asm::ori(1, 0, 0x0100)); // r1 = DMEM base 0x100
            code.push(asm::ori(2, 0, 0x2000)); // r2 = RDRAM base 0x2000
            code.push(asm::ori(3, 0, 0x001F)); // r3 = 32 bytes (dma_remaining = 5)
            code.push(asm::ori(4, 0, 0x003F)); // r4 = 64 bytes (dma_remaining = 9)
            code.push(asm::ori(5, 0, 0x0200)); // r5 = DMEM base 0x200
            code.push(asm::ori(6, 0, 0x3000)); // r6 = RDRAM base 0x3000
            code.push(asm::ori(7, 0, 1));
            code.push(asm::ori(8, 0, 17));
            while code.len() < 160 {
                let kind = rng.next() % 16;
                match kind {
                    0..=7 => {
                        // Class Q arithmetic / DMEM load-store / MFC0
                        let sub = rng.next() % 4;
                        match sub {
                            0 => code.push(asm::addiu(7, 7, (rng.next() & 7) as i16 + 1)),
                            1 => code.push(asm::xor(8, 8, 7)),
                            2 => code.push(asm::sw(7, ((rng.next() & 0x3C) + 0x40) as i16, 0)),
                            _ => code.push(mfc0_rsp(9, rng.next() % 7)),
                        }
                    }
                    8 | 9 => {
                        // Class A: single-row ToRsp DMA into DMEM
                        let dmem_off = ((rng.next() & 0x78) + 0x100) as u16;
                        let dram_off = (((rng.next() & 0xF8) + 0x2000) & !7) as u16;
                        let len_reg = if (rng.next() & 1) == 0 { 3 } else { 4 };
                        code.push(asm::ori(10, 0, dmem_off));
                        code.push(mtc0_rsp(10, 0));
                        code.push(asm::ori(11, 0, dram_off));
                        code.push(mtc0_rsp(11, 1));
                        code.push(mtc0_rsp(len_reg, 2)); // SP_RD_LEN (ToRsp)
                        // Pad enough quiet ticks so DMA may land (Class B) before next op.
                        for _ in 0..(rng.next() % 14) {
                            code.push(asm::addiu(7, 7, 3));
                        }
                    }
                    10 => {
                        // Class A start of ToDram (landing will be Class C barrier!)
                        code.push(mtc0_rsp(5, 0));
                        code.push(mtc0_rsp(6, 1));
                        code.push(mtc0_rsp(3, 3)); // SP_WR_LEN (ToDram)
                        for _ in 0..8 {
                            code.push(asm::addiu(8, 8, 5));
                        }
                    }
                    11 => {
                        // Conditional backward/forward quiet branch
                        code.push(asm::addiu(12, 0, 2));
                        let back_pc = code.len();
                        code.push(asm::addiu(12, 12, -1));
                        code.push(asm::bne(12, 0, (back_pc as isize - code.len() as isize - 1) as i16));
                        code.push(asm::addiu(7, 7, 1));
                    }
                    12 => {
                        // Class C: SP_STATUS write (SET_SIG0)
                        code.push(asm::ori(13, 0, rsp::set_sig(0) as u16));
                        code.push(mtc0_rsp(13, 4));
                    }
                    13 => {
                        // Class C: BREAK
                        code.push(RSP_BREAK);
                        break;
                    }
                    _ => {
                        code.push(asm::lw(14, 0x100, 0));
                        code.push(asm::addu(8, 8, 14));
                    }
                }
            }
            code.push(RSP_BREAK);
            code.push(asm::NOP);

            let mut base = rsp::Rsp::new();
            for (i, w) in code.iter().enumerate() {
                if i < 1024 {
                    base.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
                }
            }
            base.status &= !rsp::HALT;
            base.pc = 0;
            base.next_pc = 4;

            // Measure full run_ahead length to barrier/cap, then check EVERY prefix 0..=full_ticks!
            let mut probe = base.clone();
            let cache = probe.take_imem_cache();
            let full = probe.run_ahead(200, &ram, &cache, |_, _| true);
            assert!(full.ticks > 0, "seed {seed} should retire at least one ahead tick");

            for prefix in 0..=full.ticks {
                let mut ahead_rsp = base.clone();
                let ahead_ram = ram.clone();
                let run = ahead_rsp.run_ahead(prefix, &ahead_ram, &cache, |_, _| true);
                assert_eq!(run.ticks, prefix, "seed {seed} prefix {prefix}");

                let mut ref_rsp = base.clone();
                let mut ref_ram = ram.clone();
                let mut mi = 0u32;
                let mut ref_landings = 0u32;
                for t in 0..prefix {
                    let out = ref_rsp.tick(&mut ref_ram, &mut mi).expect("ref tick ok");
                    assert_eq!(mi, 0, "seed {seed} tick {t} raised MI inside ahead window!");
                    assert!(
                        out.dram_written.is_none(),
                        "seed {seed} tick {t} wrote RDRAM inside ahead window!"
                    );
                    if out.dma_completed {
                        ref_landings += 1;
                    }
                }
                assert_eq!(
                    ahead_rsp.to_bytes(),
                    ref_rsp.to_bytes(),
                    "seed {seed} prefix {prefix}: RSP state mismatch"
                );
                assert_eq!(ahead_ram, ref_ram, "seed {seed} prefix {prefix}: RDRAM mismatch");
                assert_eq!(run.landings, ref_landings, "seed {seed} prefix {prefix}: landings mismatch");
            }
        }
    }

    /// Test 2 (Spec §3.4): `rollback_ahead` for every `consumed` in `0..=ticks`, with a window
    /// holding a Class A DMA start and a Class B `ToRsp` landing. Guards must be empty afterwards.
    #[test]
    fn rollback_ahead_exact_for_every_consumed_and_clears_guards() {
        let mut ram = vec![0u8; 64 * 1024];
        for i in 0..ram.len() {
            ram[i] = ((i * 37 + 13) & 0xFF) as u8;
        }
        let mut code = vec![
            asm::ori(1, 0, 0x0100), // DMEM dst
            asm::ori(2, 0, 0x4000), // RDRAM src
            asm::ori(3, 0, 0x001F), // 32 bytes (dma_remaining = 5)
            mtc0_rsp(1, 0),
            mtc0_rsp(2, 1),
            mtc0_rsp(3, 2), // Class A: ToRsp DMA start
        ];
        // 10 quiet instructions (DMA lands at tick +5 -> Class B!), then read loaded DMEM!
        for k in 0..10 {
            code.push(asm::addiu(7, 7, k + 1));
        }
        code.push(asm::lw(8, 0x0100, 0));
        code.push(asm::lw(9, 0x0104, 0));
        code.push(asm::addu(10, 8, 9));
        // Second Class A + Class B landing at another RDRAM range!
        code.extend([
            asm::ori(1, 0, 0x0200),
            asm::ori(2, 0, 0x5000),
            mtc0_rsp(1, 0),
            mtc0_rsp(2, 1),
            mtc0_rsp(3, 2),
        ]);
        for k in 0..10 {
            code.push(asm::addiu(7, 7, k + 2));
        }
        code.push(asm::lw(11, 0x0200, 0));
        code.push(RSP_BREAK);
        code.push(asm::NOP);

        let mut base = rsp::Rsp::new();
        for (i, w) in code.iter().enumerate() {
            base.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        base.status &= !rsp::HALT;
        base.pc = 0;
        base.next_pc = 4;

        let cache = base.take_imem_cache();
        let mut snap = rsp::RspAheadSnap::default();
        base.save_ahead_snap(&mut snap);

        let mut ahead = base.clone();
        let run = ahead.run_ahead(100, &ram, &cache, |_, _| true);
        assert_eq!(run.stop, rsp::AheadStop::Barrier);
        assert_eq!(run.landings, 2, "expected 2 Class B landings inside window");
        assert_eq!(ahead.pace_guard_n, 2, "expected 2 active store guards");

        for consumed in 0..=run.ticks {
            let mut rolled = ahead.clone();
            let replayed_landings = rolled.rollback_ahead(consumed, &ram, &cache, &snap);
            assert_eq!(rolled.pace_guard_n, 0, "consumed={consumed}: guards must be empty");
            assert_eq!(
                rolled.pace_guards,
                [(0, 0); 4],
                "consumed={consumed}: guard slots must be zeroed"
            );

            let mut ref_rsp = base.clone();
            let mut ref_ram = ram.clone();
            let mut mi = 0u32;
            let mut exp_landings = 0u32;
            for _ in 0..consumed {
                let out = ref_rsp.tick(&mut ref_ram, &mut mi).unwrap();
                if out.dma_completed {
                    exp_landings += 1;
                }
            }
            assert_eq!(
                rolled.to_bytes(),
                ref_rsp.to_bytes(),
                "consumed={consumed}: rollback_ahead state mismatch"
            );
            assert_eq!(
                replayed_landings, exp_landings,
                "consumed={consumed}: replayed landings mismatch"
            );
        }
        base.put_imem_cache(cache);
    }

    /// Test 8 (Spec §3.4): Guard survives `sync_safe_store_map` (fast and slow path), is not
    /// re-promoted by `cpu_jit_store_slow` or `ram_burst_store_slow`, and `restore_from` clears
    /// guards and lead heuristics.
    #[test]
    fn guard_survives_sync_safe_store_map_no_repromote_and_restore_from_clears() {
        // Build a minimal valid ROM to get a full Machine with Cartridge + Rsp + Vr4300Jit.
        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
        rom[0x1000..0x1004].copy_from_slice(&asm::NOP.to_be_bytes());
        let mut m = cartridge::load(&rom, 4).unwrap();

        let guard_lo: usize = 0x0002_0000; // page 0x20, sub-block 0x20 * 4 = 128
        let guard_len: usize = 0x40;
        let pg = guard_lo >> 12;
        let base_sub = pg * vr4300_jit::SAFE_MAP_SUBS_PER_PAGE;

        // Prime safe_store_map with 1s on page `pg` via sync + manual promotion.
        let ram_len = m.ram.len();
        m.cpu_jit.sync_safe_store_map(
            m.dirty.safe_store_gen(),
            ram_len,
            0, 0, 0, 0, 0, 0,
        );
        m.cpu_jit.safe_store_map[base_sub..base_sub + vr4300_jit::SAFE_MAP_SUBS_PER_PAGE].fill(1);
        assert_eq!(m.cpu_jit.safe_store_map[base_sub], 1);

        // Install a guard covering [guard_lo, guard_lo + guard_len) and zero its sub-blocks.
        {
            let cart = m.cartridge.as_deref_mut().unwrap();
            cart.rsp.pace_guards[0] = (guard_lo as u32, guard_len as u32);
            cart.rsp.pace_guard_n = 1;
        }
        zero_safe_store_map_range(m.cpu_jit.safe_store_map.as_mut_ptr(), guard_lo, guard_len);
        assert_eq!(m.cpu_jit.safe_store_map[base_sub], 0);

        // 1) Guard survives sync_safe_store_map FAST path (unchanged safe_store_gen).
        m.cpu_jit.sync_safe_store_map(
            m.dirty.safe_store_gen(),
            ram_len,
            0, 0, 0, 0, 0, 0,
        );
        assert_eq!(m.cpu_jit.safe_store_map[base_sub], 0, "guard must survive fast sync");

        // 2) Guard survives sync_safe_store_map SLOW path (changed safe_store_gen + RDP/AI bounds).
        m.cpu_jit.sync_safe_store_map(
            m.dirty.safe_store_gen().wrapping_add(1),
            ram_len,
            0x0010_0000, 0x1000, 0, 0, 0x0011_0000, 0x400,
        );
        assert_eq!(m.cpu_jit.safe_store_map[base_sub], 0, "guard must survive slow sync");

        // 3) `cpu_jit_store_slow` bails BEFORE store on guarded address (returns 1, RAM unchanged).
        let orig_word = u32::from_be_bytes(m.ram[guard_lo..guard_lo + 4].try_into().unwrap());
        let rc_hit = m.cpu_jit_store_slow(guard_lo as u32, 4, 0xDEAD_BEEF);
        assert_eq!(rc_hit, 1, "cpu_jit_store_slow must return 1 on guard hit");
        assert_eq!(
            u32::from_be_bytes(m.ram[guard_lo..guard_lo + 4].try_into().unwrap()),
            orig_word,
            "guarded RDRAM must not be modified on bail"
        );

        // 4) `cpu_jit_store_slow` on ANOTHER offset in the same 4 KiB page succeeds (returns 0)
        //    but must NOT re-promote `safe_store_map` on the guarded page!
        let other_on_pg = guard_lo + 0x800;
        let rc_ok = m.cpu_jit_store_slow(other_on_pg as u32, 4, 0xCAFE_BABE);
        assert_eq!(rc_ok, 0);
        assert_eq!(
            m.cpu_jit.safe_store_map[base_sub], 0,
            "cpu_jit_store_slow must not re-promote guarded page"
        );

        // 5) `ram_burst_store_slow` bails on guard hit (returns false) and must NOT re-promote
        //    when storing to another offset on the same 4 KiB page.
        let (ic_p2s, ic_s2p, ic_next, ic_pages, ic_v2s_vpage, ic_v2s_pp_slot, ic_v2s_gen) =
            m.icache.split_mut();
        let mut ctx = crate::BurstSlowCtx {
            dirty: &m.dirty as *const pages::DirtyPages,
            ic_p2s: ic_p2s as *mut _,
            ic_s2p: ic_s2p as *mut _,
            ic_next: ic_next as *mut _,
            ic_pages: ic_pages as *mut _,
            ic_v2s_vpage: ic_v2s_vpage as *mut _,
            ic_v2s_pp_slot: ic_v2s_pp_slot as *mut _,
            ic_v2s_gen: ic_v2s_gen as *mut _,
            safe_map: m.cpu_jit.safe_store_map.as_mut_ptr(),
            ram_ptr: m.ram.as_mut_ptr(),
            ram_len: m.ram.len(),
            wlen: m.ram.len() >> 2,
            wmask: (m.ram.len() >> 2) - 1,
            cart_ptr: m.cartridge.as_deref_mut().unwrap() as *mut _,
            ..Default::default()
        };
        assert!(
            !crate::ram_burst_store_slow(&mut ctx, guard_lo + 8, 0x1234_5678, 2),
            "ram_burst_store_slow must return false on guard hit"
        );
        assert!(
            crate::ram_burst_store_slow(&mut ctx, other_on_pg + 4, 0x1122_3344, 2),
            "ram_burst_store_slow must succeed on non-guarded offset of same page"
        );
        assert_eq!(
            m.cpu_jit.safe_store_map[base_sub], 0,
            "ram_burst_store_slow must not re-promote guarded page"
        );

        // 6) `Rsp::restore_from` clears both `pace_guards` and lead heuristics.
        let clean_rsp = rsp::Rsp::new();
        {
            let cart = m.cartridge.as_deref_mut().unwrap();
            let cache = cart.rsp.take_imem_cache();
            cart.rsp.note_ahead_abort(&cache, 0, 12);
            assert_eq!(cache.lead_diag(), (2, 1));
            cart.rsp.put_imem_cache(cache);

            cart.rsp.restore_from(&clean_rsp);
            assert_eq!(cart.rsp.pace_guard_n, 0, "restore_from must clear pace_guard_n");
            assert_eq!(cart.rsp.pace_guards, [(0, 0); 4], "restore_from must zero pace_guards");
            let cache = cart.rsp.take_imem_cache();
            assert_eq!(cache.lead_diag(), (0, 0), "restore_from must reset heuristics");
            cart.rsp.put_imem_cache(cache);
        }
    }

    /// Exercise the full 9-function `Machine` pace contract (`pace.rs`) end-to-end against
    /// `Rsp::tick`: refill, in-place extension, lag/in_step, commit, abort, and barrier stepping.
    #[test]
    fn pace_contract_9_functions_match_reference() {
        let mut rom = vec![0u8; 0x1000 + (1 << 20)];
        rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
        rom[0x1000..0x1004].copy_from_slice(&asm::NOP.to_be_bytes());
        let mut m = cartridge::load(&rom, 4).unwrap();

        // Populate RDRAM source for Class B landing.
        for i in 0..64 {
            m.ram[0x4000 + i] = (0xA0 + i) as u8;
        }
        // Microcode: Class A ToRsp DMA -> quiet loop -> Class B landing -> Class C SP_STATUS -> BREAK.
        let mut code = vec![
            asm::ori(1, 0, 0x0100),
            asm::ori(2, 0, 0x4000),
            asm::ori(3, 0, 0x001F),
            mtc0_rsp(1, 0),
            mtc0_rsp(2, 1),
            mtc0_rsp(3, 2),
        ];
        for _ in 0..12 {
            code.push(asm::addiu(7, 7, 1));
        }
        code.push(asm::lw(8, 0x0100, 0));
        code.push(asm::ori(9, 0, rsp::set_sig(0) as u16));
        code.push(mtc0_rsp(9, 4)); // Class C barrier
        code.push(asm::addiu(7, 7, 9));
        code.push(RSP_BREAK);
        code.push(asm::NOP);

        let mut ref_rsp = rsp::Rsp::new();
        for (i, w) in code.iter().enumerate() {
            ref_rsp.imem[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        ref_rsp.status &= !rsp::HALT;
        ref_rsp.pc = 0;
        ref_rsp.next_pc = 4;

        {
            let cart = m.cartridge.as_deref_mut().unwrap();
            cart.rsp.restore_from(&ref_rsp);
            cart.sync_rsp_dpc_regs();
        }
        let cache = m.cartridge.as_deref_mut().unwrap().rsp.take_imem_cache();

        assert!(m.pace_in_step());
        assert_eq!(m.pace_lag(), 0);
        assert!(!m.pace_at_barrier());

        // Open an ahead window up to Class C (`mtc0 c4`).
        let credit = m.pace_refill(&cache, 0, 8, 64);
        assert!(credit >= 18, "expected window spanning DMA start + landing, got {credit}");
        assert_eq!(m.pace_lag(), credit);
        assert!(!m.pace_in_step());
        assert!(m.pace_at_barrier(), "window should have stopped at Class C barrier");

        // Consume half, then abort and verify exact state parity + empty guards.
        let half = credit / 2;
        m.pace_note(half);
        assert_eq!(m.pace_lag(), credit - half);
        m.pace_abort(&cache, 0);
        assert!(m.pace_in_step());
        assert_eq!(m.pace_lag(), 0);
        assert_eq!(m.cartridge.as_deref().unwrap().rsp.pace_guard_n, 0);

        let mut ref_ram = m.ram.clone();
        let mut mi = 0u32;
        for _ in 0..half {
            ref_rsp.tick(&mut ref_ram, &mut mi).unwrap();
        }
        assert_eq!(m.cartridge.as_deref().unwrap().rsp.to_bytes(), ref_rsp.to_bytes());

        // Refill again to the barrier, consume all, commit, then execute Class C via pace_barrier_tick.
        let rem = m.pace_refill(&cache, 0, 1, 64);
        assert!(rem > 0);
        m.pace_note(rem);
        m.pace_commit(&cache);
        assert!(m.pace_in_step());
        assert!(m.pace_at_barrier());
        assert!(m.pace_can_barrier_step(false));
        let out = m.pace_barrier_tick(&cache, 0x8000_1000, false);
        assert_eq!(out, BarrierOutcome::Continue);

        for _ in 0..(rem + 1) {
            ref_rsp.tick(&mut ref_ram, &mut mi).unwrap();
        }
        assert_eq!(m.cartridge.as_deref().unwrap().rsp.to_bytes(), ref_rsp.to_bytes());
        m.cartridge.as_deref_mut().unwrap().rsp.put_imem_cache(cache);
    }
}
