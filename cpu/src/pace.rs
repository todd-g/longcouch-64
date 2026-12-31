//! CPU-first implementation of the JIT pacing contract. The RSP-ahead engine
//! replaces this module as a unit. No guest state lives in the pacing policy.
#![cfg(any(test, target_arch = "wasm32"))]

use crate::{drive_ip2, rsp, rsp_fault_to_fault, Machine};

pub(crate) enum BarrierOutcome {
    Continue,
    Exit,
    Fault,
}

// Test only: emulate a speculative quiet window using a real RSP snapshot.
// The production stub only grants CPU-first credit.
#[cfg(test)]
thread_local! {
    static LEAD: std::cell::Cell<(u32, u32)> = const { std::cell::Cell::new((0, 0)) };
}

impl Machine {
    pub(crate) fn pace_refill(
        &mut self,
        cache: &rsp::ImemCache,
        retired: u32,
        _want: u32,
        horizon: u32,
    ) -> u32 {
        self.pace_note(retired);
        #[cfg(test)]
        if self.pace_lag() != 0 {
            return self.pace_lag().min(horizon);
        }
        self.pace_commit(cache);
        let Some(cart) = self.cartridge.as_deref() else { return 0 };
        let dma = cart.rsp.dma_remaining();
        let cap = if dma == 0 { horizon } else { horizon.min(dma - 1) };
        cap.min(u32::from(cart.rsp.safe_steps_with(cache)))
    }

    pub(crate) fn pace_note(&mut self, retired: u32) {
        #[cfg(test)]
        if let (total @ 1.., used) = LEAD.get() {
            assert!(used + retired <= total);
            LEAD.set((total, used + retired));
            return;
        }
        if self.cartridge.as_deref().is_some_and(|c| !c.rsp.halted()) {
            self.cpu_jit.rsp_debt += retired;
        }
    }

    pub(crate) fn pace_lag(&self) -> u32 {
        #[cfg(test)]
        {
            let (total, used) = LEAD.get();
            total - used
        }
        #[cfg(not(test))]
        { 0 }
    }

    pub(crate) fn pace_in_step(&self) -> bool {
        #[cfg(test)]
        if LEAD.get().0 > 0 { return false; }
        self.cpu_jit.rsp_debt == 0
    }

    pub(crate) fn pace_commit(&mut self, cache: &rsp::ImemCache) {
        #[cfg(test)]
        if let (total @ 1.., used) = LEAD.replace((0, 0)) {
            assert_eq!(total, used);
            self.profile.rsp_steps += u64::from(used);
        }
        let debt = core::mem::take(&mut self.cpu_jit.rsp_debt);
        if debt != 0 {
            let rsp = &mut self.cartridge.as_deref_mut().unwrap().rsp;
            rsp.run_quiet_unchecked_with_cache(u64::from(debt), cache);
            rsp.advance_dma_countdown(debt);
            self.profile.rsp_steps += u64::from(debt);
        }
    }

    pub(crate) fn pace_abort(&mut self, cache: &rsp::ImemCache, drained: u32) {
        #[cfg(test)]
        if let (total @ 1.., used) = LEAD.replace((0, 0)) {
            assert!(used + drained <= total);
            self.cartridge.as_mut().unwrap().rsp.restore_quiet_snap(&self.rsp_snap);
            self.pace_note(used);
        }
        self.pace_note(drained);
        self.pace_commit(cache);
    }

    pub(crate) fn pace_at_barrier(&self) -> bool {
        self.cartridge.as_deref().is_some_and(|c| {
            !c.rsp.halted() && (c.rsp.dma_remaining() == 1 || c.rsp.is_dma_full()
                || !rsp::Rsp::instr_quiet_no_dpc(c.rsp.fetch_pc()))
        })
    }

    pub(crate) fn pace_can_barrier_step(&self, rdp_guard: bool) -> bool {
        let Some(cart) = self.cartridge.as_deref() else { return false };
        let sp = &cart.rsp;
        if self.video.is_none() || self.system.is_none() || sp.halted()
            || sp.single_step() || cart.rsp_starts_timed_draw()
        {
            return false;
        }
        if sp.dma_remaining() == 1 {
            if sp.dma_writes_imem() {
                return false;
            }
            if let Some((a, len)) = sp.dma_dram_range(self.ram.len()) {
                if (rdp_guard && self.rdp_guard_overlaps(a, len))
                    || cart.audio.state.dma_dram_range().is_some_and(|(lo, n)| a < lo + n && lo < a + len)
                {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn pace_barrier_tick(
        &mut self,
        _cache: &rsp::ImemCache,
        prev_pc: u64,
        rdp_guard: bool,
    ) -> BarrierOutcome {
        let Some(cart) = self.cartridge.as_deref_mut() else { return BarrierOutcome::Exit };
        let v = self.video.as_mut().unwrap();
        let sys = self.system.as_mut().unwrap();
        let epoch = self.dirty.code_epoch();
        let suppress = cart.rsp.dma_remaining() == 1 && (!rdp_guard || !cart.rdp_queue.gpu_mode);
        if suppress {
            cart.rdp_queue.no_new_batch = true;
        }
        let tick = cart.tick_rsp_only(
            &mut self.ram, &self.dirty, &mut v.state, &mut self.profile, self.profiling, prev_pc,
        );
        if suppress {
            cart.rdp_queue.no_new_batch = false;
        }
        match tick {
            Err(f) => {
                // The paired CPU burst already committed this step.
                self.rsp_fault = Some(f);
                self.halt(rsp_fault_to_fault(f, prev_pc));
                return BarrierOutcome::Fault;
            }
            Ok(changed) => {
                cart.sync_rsp_dpc_regs();
                if changed {
                    drive_ip2(v, sys);
                }
            }
        }
        if sys.interrupt_pending() || cart.rdp_queue.active != rdp_guard
            || cart.rdp_queue.need_sync || cart.rdp_queue.want_push || cart.rsp.halted()
            || cart.rsp.single_step() || self.dirty.code_epoch() != epoch
        {
            BarrierOutcome::Exit
        } else {
            BarrierOutcome::Continue
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vr4300_jit::bridge_fixture;

    fn lead(m: &mut Machine, cache: &rsp::ImemCache, n: u32) {
        let sp = &mut m.cartridge.as_mut().unwrap().rsp;
        sp.save_quiet_snap(&mut m.rsp_snap);
        sp.run_quiet_unchecked_with_cache(u64::from(n), cache);
        LEAD.set((n, 0));
        assert_eq!(m.pace_lag(), n);
    }

    #[test]
    fn ahead_drain_and_bridge_replay_only_retired_prefixes() {
        for bridge in [false, true] {
            for (case, op) in [
                ("full", 0x2529_0001), ("unsupported MTC0 Compare", 0x4080_5800),
                ("unaligned SD", 0xffff_ffff),
                ("tlb miss", 0x8d09_0000), ("trap", 0x0000_0034),
                ("guarded store", 0xad09_0000),
            ] {
                let program = [0x2529_0001, op, 0x2529_0001];
                let sp = [0x256b_0001, 0x256b_0001, 0x256b_0001, 0x4080_2000];
                let (mut m, cache) = bridge_fixture(&program, &sp);
                let (mut reference, _cache) = bridge_fixture(&program, &sp);
                if case == "guarded store" {
                    for x in [&mut m, &mut reference] {
                        x.cpu.gpr[8] = 0xffff_ffff_8002_0000;
                        x.rdp_guard_active = true;
                        let q = &mut x.cartridge.as_mut().unwrap().rdp_queue;
                        q.active = true;
                        q.guard_c_lo = 0x20000;
                        q.guard_c_len = 4096;
                    }
                } else {
                    m.cpu.gpr[8] = 0x10000;
                    reference.cpu.gpr[8] = 0x10000;
                }
                let start = m.cpu.steps;
                lead(&mut m, &cache, 3);
                if bridge {
                    m.cpu_jit.rsp_rem_cap = 4;
                    assert_eq!(m.cpu_jit_bridge(0), 0);
                } else {
                    m.cpu_jit_drain(&cache, m.cpu.pc);
                }
                let expected = if case == "full" { 3 + u64::from(bridge) } else { 1 };
                assert_eq!(m.cpu.steps - start, expected, "{case} bridge={bridge}");
                assert_eq!(m.cpu_jit.residency.aborts, u64::from(case != "full"));
                assert!(m.pace_in_step());
                for _ in 0..expected {
                    reference.step().unwrap();
                }
                assert_eq!(m.digest(), reference.digest(), "{case} bridge={bridge}");
                assert!(m.ram == reference.ram);
            }
        }
    }

    #[test]
    fn refill_then_abort_keeps_the_already_consumed_lead() {
        let (mut m, cache) = bridge_fixture(&[0, 0], &[0x256b_0001; 8]);
        let (mut reference, _cache) = bridge_fixture(&[0, 0], &[0x256b_0001; 8]);
        lead(&mut m, &cache, 8);
        m.cpu_jit.rsp_chunk_rem = 8;
        assert_eq!(m.cpu_jit_rsp_refill(6, 4), 6);
        assert_eq!(m.cpu_jit.wasm_done, 2);
        // Fake Wasm executed two NOPs and hit an unsupported instruction.
        m.cpu.pc += 8;
        m.cpu.next_pc += 8;
        m.commit_burst_clocks(2, false);
        m.cpu_jit_abort(&cache, 0);
        reference.step().unwrap();
        reference.step().unwrap();
        assert!(m.pace_in_step());
        assert_eq!(m.digest(), reference.digest());
    }
}
