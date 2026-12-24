import assert from 'node:assert/strict';
import test from 'node:test';
import {
  AdaptiveFrameBudgetGovernor,
  createAdaptiveFrameBudgetGovernor,
  createAdaptiveStepTimingMapper,
  type AdaptiveFrameSample,
} from './adaptive-frame-budget.mts';

function createRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function assertFiniteDiagnostics(gov: AdaptiveFrameBudgetGovernor): void {
  const d = gov.diagnostics();
  for (const [key, value] of Object.entries(d)) {
    if (typeof value === 'number') {
      assert.ok(Number.isFinite(value), `expected finite diagnostic ${key}, got ${value}`);
    }
  }
}

test('deterministic replay produces identical decisions and diagnostics', () => {
  const rng = createRng(42);
  const trace: AdaptiveFrameSample[] = [];
  for (let i = 0; i < 600; i++) {
    const heavy = i >= 110 && i < 320;
    trace.push({
      frame: i,
      cpuMs: heavy ? 8.2 + rng() * 1.4 : 5.0 + rng() * 0.8,
      gpuMs: heavy ? 11.0 + rng() * 1.2 : 2.3 + rng() * 0.5,
      frameIntervalMs: heavy ? 20.0 + rng() * 4 : 16.67,
      draws: heavy ? 240 : 100,
      fboHit: 1,
    });
  }
  const a = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  const b = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (const sample of trace) {
    assert.deepEqual(a.step(sample), b.step(sample));
  }
  assert.deepEqual(a.diagnostics(), b.diagnostics());
});

test('preserves 2x HD on healthy 50 Hz PAL and adapts on dynamic 50/60/50 Hz switching', () => {
  const pal = createAdaptiveFrameBudgetGovernor({ targetHz: 50 });
  for (let i = 0; i < 600; i++) {
    // 15.7 ms total: comfortably within 20 ms 50 Hz budget (would fail hardcoded 60 Hz 15 ms rule).
    pal.step({ frame: i, cpuMs: 11.2, gpuMs: 4.5, frameIntervalMs: 20.0, draws: 160 });
  }
  assert.equal(pal.tier, 0);
  assert.equal(pal.diagnostics().tierChanges, 0);

  const dyn = createAdaptiveFrameBudgetGovernor({ targetHz: 50 });
  for (let i = 0; i < 1200; i++) {
    if (i === 260) dyn.setTargetHz(60);
    if (i === 650) dyn.setTargetHz(50);
    const gpuMs = dyn.tier === 0 ? 8.5 : 2.0; // 17.5 ms at T0: safe at 50 Hz, over at 60 Hz
    dyn.step({ frame: i, cpuMs: 9.0, gpuMs, draws: 180 });
    if (i === 250) assert.equal(dyn.tier, 0);
    if (i === 450) assert.equal(dyn.tier, 1);
  }
  assert.equal(dyn.tier, 0);
});

test('reserves spare headroom for video chat / recording and supports runtime headroom toggles', () => {
  const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60, headroomMs: 0 });
  for (let i = 0; i < 1400; i++) {
    if (i === 250) gov.setHeadroomMs(5.0); // effective budget drops to 11.67 ms
    if (i === 800) gov.setHeadroomMs(0);   // call/recording ends -> back to 16.67 ms
    const gpuMs = gov.tier === 0 ? 7.5 : 3.0; // 14.0 ms at T0, 9.5 ms at T1
    gov.step({ frame: i, cpuMs: 6.5, gpuMs, draws: 180 });
    if (i === 240) assert.equal(gov.tier, 0);
    if (i === 450) assert.equal(gov.tier, 1);
  }
  assert.equal(gov.tier, 0);
});

test('honors fixed-quality bypass, user quality floor, and battery ceiling at init and runtime', () => {
  // Fixed bypass at Tier 0 ignores extreme load
  const fixed = createAdaptiveFrameBudgetGovernor({ mode: 'fixed', fixedTier: 0 });
  for (let i = 0; i < 400; i++) {
    const d = fixed.step({ frame: i, cpuMs: 12, gpuMs: 18, frameIntervalMs: 33.33, draws: 300 });
    assert.equal(d.tier, 0);
    assert.equal(d.changed, false);
  }
  assert.equal(fixed.diagnostics().tierChanges, 0);

  // User floor maxQualityTier = 1 never enters fastTex Tier 2
  const floored = createAdaptiveFrameBudgetGovernor({ targetHz: 60, maxQualityTier: 1 });
  for (let i = 0; i < 700; i++) {
    const gpuMs = floored.tier === 0 ? 15.0 : 10.5;
    floored.step({ frame: i, cpuMs: 9.0, gpuMs, draws: 300 });
    assert.ok(floored.tier <= 1, `tier ${floored.tier} violated user quality floor 1`);
  }
  assert.equal(floored.tier, 1);

  // Battery cap minQualityTier = 1 never upgrades to Tier 0, drops to Tier 2 when needed, recovers to 1
  const capped = createAdaptiveFrameBudgetGovernor({ targetHz: 60, minQualityTier: 1, maxQualityTier: 2 });
  let sawTier2 = false;
  for (let i = 0; i < 1200; i++) {
    const extreme = i >= 180 && i < 600;
    const gpuMs = extreme ? (capped.tier === 2 ? 4.0 : 10.5) : 1.5;
    capped.step({ frame: i, cpuMs: extreme ? 8.5 : 4.0, gpuMs, frameIntervalMs: 16.67, draws: 200 });
    assert.ok(capped.tier >= 1, 'must never upgrade above minQualityTier');
    if (capped.tier === 2) sawTier2 = true;
  }
  assert.equal(sawTier2, true);
  assert.equal(capped.tier, 1);

  // Runtime toggle fixed <-> adaptive and bounds clamp
  const tog = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 200; i++) {
    tog.step({ frame: i, cpuMs: 9.0, gpuMs: tog.tier === 0 ? 12.0 : 4.0, draws: 200 });
  }
  assert.equal(tog.tier, 1);
  tog.setMode('fixed', 0);
  assert.equal(tog.tier, 0);
  for (let i = 200; i < 350; i++) {
    tog.step({ frame: i, cpuMs: 12.0, gpuMs: 18.0 });
  }
  assert.equal(tog.tier, 0);
  tog.setMode('adaptive');
  for (let i = 350; i < 500; i++) {
    tog.step({ frame: i, cpuMs: 9.0, gpuMs: tog.tier === 0 ? 12.0 : 4.0 });
  }
  assert.equal(tog.tier, 1);
  tog.setQualityBounds(0, 0);
  assert.equal(tog.tier, 0);
});

test('separates pure CPU-bound load (no relief) from shared-SoC thermal drift', () => {
  // Pure CPU-bound with tiny GPU: downgrading 2x -> 1x would save ~0.15ms while losing HD & Live Portraits
  const cpuOnly = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 1000; i++) {
    const heavy = i >= 120;
    cpuOnly.step({
      frame: i,
      cpuMs: heavy ? 23.5 : 6.0,
      gpuMs: cpuOnly.tier === 0 ? 1.3 : 1.15,
      frameIntervalMs: heavy ? 33.33 : 16.67,
      draws: 110,
    });
  }
  assert.equal(cpuOnly.tier, 0);
  assert.equal(cpuOnly.diagnostics().tierChanges, 0);

  // Slow shared-SoC thermal drift: CPU heats up gradually under 2x HD pixel load; dropping to 1x cools SoC
  const thermalGov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let thermal = 0;
  let misses = 0;
  for (let i = 0; i < 1800; i++) {
    const heat = thermalGov.tier === 0 ? 0.0028 : 0.0007;
    thermal = Math.max(0, Math.min(1, thermal + heat - 0.0022 * thermal));
    const cpuMs = 9.4 * (1 + 0.95 * thermal);
    const gpuMs = (thermalGov.tier === 0 ? 3.6 : 2.0) * (1 + 0.45 * thermal);
    if (cpuMs + gpuMs > 16.67) misses++;
    thermalGov.step({ frame: i, cpuMs, gpuMs, draws: 210 });
  }
  assert.equal(thermalGov.tier, 1);
  assert.ok(misses < 45, `expected thermal drift mitigated quickly (<45 misses), got ${misses}`);
});

test('rejects isolated GC spikes, rollback storms, reconnects, hidden wake, and long idle', () => {
  // Reproduces the 3-frame spike pattern that double-counts in the 60f/30-stride baseline ring
  const gcGov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 1200; i++) {
    const burst = i >= 115 && (i - 115) % 180 < 3;
    gcGov.step({ frame: i, cpuMs: burst ? 28.0 : 6.0, gpuMs: 2.2, draws: 130 });
  }
  assert.equal(gcGov.tier, 0);
  assert.equal(gcGov.diagnostics().tierChanges, 0);

  // Sustained rollback storm + mid-match checkpoint restore + hidden wake + 18s long idle
  const lifeGov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 1200; i++) {
    if (i === 200) lifeGov.onVisibilityChange(true);
    const hidden = i >= 200 && i < 250;
    const isWake = i === 250;
    const postWake = i >= 250 && i < 262;
    const isReconnect = i === 450;
    const postReconnect = i > 450 && i <= 458;
    const isIdle = i === 700;
    const postIdle = i > 700 && i <= 705;
    const rbStorm = i >= 900 && i < 925;
    lifeGov.step({
      frame: i,
      cpuMs: postWake || postReconnect || postIdle ? 22.0 : 6.5,
      gpuMs: rbStorm || postReconnect ? 14.5 : 2.8,
      frameIntervalMs: isIdle ? 18000 : 16.67,
      rollbackMs: rbStorm ? 18.0 : 0,
      replayedFrames: rbStorm ? 5 : 0,
      hidden,
      event: isReconnect ? 'checkpoint_restore' : isWake ? 'visibility_wake' : null,
      draws: 140,
    });
  }
  assert.equal(lifeGov.tier, 0);
  assert.equal(lifeGov.diagnostics().tierChanges, 0);
});

test('handles blind async GPU via 2-stage causal probe while rejecting network stalls and 30 Hz Low Power Mode', () => {
  // 1. Blind async GPU needing Tier 1 (60 Hz)
  const blind1 = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let miss1 = 0;
  for (let i = 0; i < 1500; i++) {
    const heavy = i >= 120 && i < 900;
    const asyncGpu = heavy ? (blind1.tier === 0 ? 23.0 : 10.0) : 6.5;
    const interval = asyncGpu > 16.67 ? 33.33 : 16.67;
    if (asyncGpu > 16.67) miss1++;
    blind1.step({ frame: i, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: interval, draws: heavy ? 260 : 90, fboHit: 1 });
  }
  assert.ok(miss1 < 40, `expected <40 blind-GPU misses, got ${miss1}`);
  assert.equal(blind1.tier, 0);
  assert.equal(blind1.diagnostics().tierChanges, 2);

  // 2. Extreme blind async GPU needing Tier 2 (2-stage causal probe 0 -> 1 -> 2, then 2 -> 1 -> 0)
  const blind2 = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let miss2 = 0;
  for (let i = 0; i < 1500; i++) {
    const heavy = i >= 120 && i < 960;
    const asyncGpu = heavy ? (blind2.tier === 0 ? 29.0 : blind2.tier === 1 ? 20.5 : 11.0) : 6.5;
    const interval = asyncGpu > 16.67 ? 33.33 : 16.67;
    if (asyncGpu > 16.67) miss2++;
    blind2.step({ frame: i, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: interval, draws: heavy ? 290 : 90, fboHit: 1 });
  }
  assert.ok(miss2 < 75, `expected <75 extreme blind-GPU misses, got ${miss2}`);
  assert.equal(blind2.tier, 0);
  assert.equal(blind2.diagnostics().tierChanges, 4);

  // 3. Adversarial network lockstep stall (33.33ms interval NOT caused by GPU) -> reverts to Tier 0!
  const netStall = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let t0Frames = 0;
  for (let i = 0; i < 1500; i++) {
    const stall = i >= 200 && i < 600;
    netStall.step({ frame: i, cpuMs: 5.5, gpuMs: 1.8, frameIntervalMs: stall ? 33.33 : 16.67, draws: 220, fboHit: 1 });
    if (netStall.tier === 0) t0Frames++;
  }
  assert.equal(netStall.tier, 0);
  assert.ok(t0Frames / 1500 > 0.94, `expected >94% Tier 0 during lockstep stall, got ${(100 * t0Frames / 1500).toFixed(1)}%`);

  // 4. Permanent 30 Hz iOS Low Power Mode rAF cap -> exponential probe backoff (>96% Tier 0 across 5000 frames)
  const lpm = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let lpmT0 = 0;
  for (let i = 0; i < 5000; i++) {
    lpm.step({ frame: i, cpuMs: 5.5, gpuMs: 1.5, frameIntervalMs: 33.33, draws: 180, fboHit: 1 });
    if (lpm.tier === 0) lpmT0++;
  }
  assert.equal(lpm.tier, 0);
  assert.ok(lpmT0 / 5000 > 0.96, `expected >96% Tier 0 in 30 Hz Low Power Mode, got ${(100 * lpmT0 / 5000).toFixed(1)}%`);

  // 5. Multi-step fixed-timestep catch-up loop [33.33ms, 6.0ms] under network stall vs real blind GPU
  const catchupNet = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  const catchupGpu = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 600; i++) {
    const alt = i % 2 === 0 ? 33.33 : 6.0;
    catchupNet.step({ frame: i, cpuMs: 5.0, gpuMs: 1.5, frameIntervalMs: alt, draws: 200, fboHit: 1 });
    catchupGpu.step({
      frame: i,
      cpuMs: 5.0,
      gpuMs: 1.5,
      frameIntervalMs: catchupGpu.tier === 0 ? alt : 16.67,
      draws: 200,
      fboHit: 1,
    });
  }
  assert.equal(catchupNet.tier, 0);
  assert.equal(catchupGpu.tier, 1);
});

test('handles 2-VI, 3-VI, and 4-VI alternating frames without bouncing on light-VI averages', () => {
  for (const period of [2, 3, 4]) {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 900; i++) {
      const heavyVi = i >= 100 && i % period === 0;
      const cpuMs = heavyVi ? 10.0 : 4.2;
      const gpuMs = heavyVi ? (gov.tier === 0 ? 13.0 : 4.4) : 1.2;
      gov.step({ frame: i, cpuMs, gpuMs, draws: heavyVi ? 250 : 30 });
    }
    assert.equal(gov.tier, 1, `expected ${period}-VI heavy cadence to settle at Tier 1`);
    assert.equal(gov.diagnostics().tierChanges, 1, `expected zero bounces on ${period}-VI heavy cadence`);
  }

  // Safe 50 Hz 2-VI cadence fits inside 20 ms -> stays Tier 0
  const pal2vi = createAdaptiveFrameBudgetGovernor({ targetHz: 50 });
  for (let i = 0; i < 800; i++) {
    const heavyVi = i % 2 === 0;
    pal2vi.step({ frame: i, cpuMs: heavyVi ? 11.5 : 4.0, gpuMs: heavyVi ? 6.8 : 1.5, frameIntervalMs: 20.0 });
  }
  assert.equal(pal2vi.tier, 0);
  assert.equal(pal2vi.diagnostics().tierChanges, 0);
});

test('learned tier-delta prevents Tier 1<->2 bounce and fast re-seed avoids stale cascade', () => {
  // Texture-fetch bottleneck: Tier 1 = 17.5ms, Tier 2 = 11.2ms (6.3ms delta!). Must hold Tier 2 with 0 bounces, then recover.
  const texGov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 1500; i++) {
    const heavy = i >= 120 && i < 900;
    const cpuMs = heavy ? 7.5 : 5.0;
    const gpuMs = heavy
      ? (texGov.tier === 0 ? 12.0 : texGov.tier === 1 ? 10.0 : 3.7)
      : (texGov.tier === 0 ? 2.2 : texGov.tier === 1 ? 1.6 : 1.1);
    texGov.step({ frame: i, cpuMs, gpuMs, draws: heavy ? 290 : 100 });
  }
  assert.equal(texGov.tier, 0);
  assert.equal(texGov.diagnostics().tierChanges, 4); // exact 0->1->2->1->0, zero bounces!

  // Sudden catastrophic step where Tier 1 fits cleanly (15.2ms < 16.67ms): must NOT cascade falsely into Tier 2!
  const stepGov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let maxTier = 0;
  for (let i = 0; i < 1200; i++) {
    const boom = i >= 150 && i < 650;
    const cpuMs = boom ? 9.0 : 4.5;
    const gpuMs = boom ? (stepGov.tier === 0 ? 23.0 : 6.2) : 1.8;
    stepGov.step({ frame: i, cpuMs, gpuMs, draws: boom ? 360 : 90 });
    if (stepGov.tier > maxTier) maxTier = stepGov.tier;
  }
  assert.equal(maxTier, 1);
  assert.equal(stepGov.tier, 0);
  assert.equal(stepGov.diagnostics().tierChanges, 2);
});

test('damps repeated bounces when 0<->1 FBO reallocation switch cost is high', () => {
  const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  let reallocPending = 0;
  for (let i = 0; i < 3600; i++) {
    const heavy = i >= 120 && ((i - 120) % 600) < 250;
    const cpuMs = heavy ? 8.5 : 4.5;
    const gpuMs = (heavy ? (gov.tier === 0 ? 11.5 : 4.5) : (gov.tier === 0 ? 2.5 : 1.5)) + reallocPending;
    reallocPending = 0;
    const d = gov.step({ frame: i, cpuMs, gpuMs, draws: heavy ? 230 : 80 });
    if (d.changed && (d.previousTier === 0) !== (d.tier === 0)) {
      gov.reportSwitchCost(20.0);
      reallocPending = 18.0;
    }
  }
  const diag = gov.diagnostics();
  assert.ok(diag.observedSwitchCost01Ms > 12, `expected switch cost tracking >12ms, got ${diag.observedSwitchCost01Ms}`);
  assert.ok(diag.tierChanges <= 6, `expected bounce damping to cap transitions <=6, got ${diag.tierChanges}`);
});

test('tolerates missing, NaN, negative, Infinity, zero, 2ms-quantized samples and minimal-signal calls', () => {
  const rng = createRng(999);
  const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
  for (let i = 0; i < 1400; i++) {
    const heavy = i >= 150 && i < 800;
    const r = rng();
    let sample: AdaptiveFrameSample;
    if (r < 0.05) sample = { frame: i };
    else if (r < 0.08) sample = { frame: i, cpuMs: Number.NaN, gpuMs: Number.NaN };
    else if (r < 0.11) sample = { frame: i, cpuMs: -4, gpuMs: Number.POSITIVE_INFINITY };
    else if (r < 0.15) sample = { frame: i, cpuMs: 0, gpuMs: 0 };
    else {
      const rawCpu = heavy ? 8.5 + rng() * 1.2 : 5.2 + rng() * 0.8;
      const rawGpu = heavy ? (gov.tier === 0 ? 11.5 : 4.4) : 2.3;
      // 2 ms Safari-like coarse timer quantization + minimal signals only
      sample = {
        cpuMs: Math.round(rawCpu / 2) * 2,
        gpuMs: Math.round(rawGpu / 2) * 2,
      };
    }
    gov.step(sample);
    if (i % 50 === 0) assertFiniteDiagnostics(gov);
  }
  assertFiniteDiagnostics(gov);
  assert.equal(gov.tier, 0);
  assert.equal(gov.diagnostics().tierChanges, 2);

  // Clean reset
  gov.reset({ targetHz: 60, initialTier: 2 });
  assert.equal(gov.tier, 2);
  assert.equal(gov.diagnostics().tierChanges, 0);
  assert.equal(gov.diagnostics().validSamples, 0);
});

test('AdaptiveStepTimingMapper separates start-to-start pacing from inter-step gap across variable work, 50/60/30 Hz, jitter, catch-up, sleep, rollback, and visibility', () => {
  // 1. Steady 60 Hz under strongly variable CPU work (3ms..15ms): start-to-start stays 16.67ms!
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const workPattern = [3.2, 14.8, 4.1, 13.9, 6.0, 15.0];
    for (let i = 0; i < 360; i++) {
      const startMs = 1000 + i * (1000 / 60);
      const work = workPattern[i % workPattern.length];
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: startMs + work,
        cpuMs: work - 1.5,
        gpuMs: 1.5,
        drawsTotal: (i + 1) * 180,
        fboHit: 1,
      });
      if (i > 0) {
        assert.ok(s.frameIntervalMs !== undefined && Math.abs(s.frameIntervalMs - 1000 / 60) < 0.01);
        assert.ok(s.idleGapMs !== undefined && s.idleGapMs < 14);
      }
      gov.step(s);
    }
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().tierChanges, 0);
    assert.ok(Math.abs(gov.diagnostics().intervalEmaMs - 16.67) < 0.1);
  }

  // 2. Steady 50 Hz PAL under variable CPU work (6ms..15.5ms) -> 20.0ms start-to-start, 0 transitions
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 50 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 50 });
    for (let i = 0; i < 360; i++) {
      const startMs = 1000 + i * 20.0;
      const work = i % 2 === 0 ? 15.5 : 6.5;
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: startMs + work,
        cpuMs: work - 3.5,
        gpuMs: 3.5,
        drawsTotal: (i + 1) * 160,
        fboHit: 1,
      });
      if (i > 0) assert.equal(s.frameIntervalMs, 20.0);
      gov.step(s);
    }
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().tierChanges, 0);
    assert.equal(gov.diagnostics().intervalEmaMs, 20);
  }

  // 3. 30 Hz external cap with 13ms main-thread work (where raw gapMs is only 20.33ms!) -> exact 33.33ms start-to-start
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    let t0Frames = 0;
    for (let i = 0; i < 2500; i++) {
      const startMs = 1000 + i * (1000 / 30);
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: startMs + 13.0,
        cpuMs: 11.0,
        gpuMs: 2.0,
        drawsTotal: (i + 1) * 200,
        fboHit: 1,
      });
      if (i > 0) {
        assert.ok(s.frameIntervalMs !== undefined && Math.abs(s.frameIntervalMs - 33.3333) < 0.01);
        assert.ok(s.idleGapMs !== undefined && Math.abs(s.idleGapMs - 20.3333) < 0.01);
      }
      gov.step(s);
      if (gov.tier === 0) t0Frames++;
    }
    const diag = gov.diagnostics();
    assert.equal(gov.tier, 0);
    assert.ok(diag.tierChanges <= 6, `expected <=2 probes (6 transitions) over 2500f, got ${diag.tierChanges}`);
    assert.ok(diag.pacingLockoutFrames > 150, `expected active exponential backoff lockout, got ${diag.pacingLockoutFrames}`);
    assert.ok(t0Frames / 2500 > 0.94, 'external 30Hz cap should revert and back off cleanly');
  }

  // 4. Continuously busy pure-CPU steps (24ms work, 0.1ms gap): NOT misclassified as idle or blind GPU!
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    let t = 1000;
    for (let i = 0; i < 300; i++) {
      const startMs = t;
      const endMs = startMs + 24.0;
      t = endMs + 0.1;
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: endMs,
        cpuMs: 22.8,
        gpuMs: 1.2,
        drawsTotal: (i + 1) * 120,
        fboHit: 1,
      });
      if (i > 0) {
        // Previous step overran synchronously -> frameIntervalMs suppressed; idleGapMs is ~0.1ms (not idle!)
        assert.equal(s.frameIntervalMs, undefined);
        assert.ok(s.idleGapMs !== undefined && s.idleGapMs < 1.0);
      }
      gov.step(s);
    }
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().tierChanges, 0);
  }

  // 5. Intentional pacing sleep (600ms pause) + symmetric 60 Hz jitter [22.0ms, 11.33ms] + one-off catch-up burst -> 0 transitions!
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    let baseTime = 1000;
    for (let i = 0; i < 500; i++) {
      if (i === 180) baseTime += 600; // intentional 600ms pause
      let startMs: number;
      if (i === 320) startMs = baseTime + i * (1000 / 60) + 15.0; // one-off late frame
      else if (i === 321) startMs = baseTime + (i - 1) * (1000 / 60) + 21.5; // immediate catch-up burst
      else startMs = baseTime + i * (1000 / 60) + (i % 2 === 0 ? 0 : 5.33); // symmetric +/-5.33ms jitter
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: startMs + 6.5,
        cpuMs: 5.0,
        gpuMs: 1.5,
        drawsTotal: (i + 1) * 200,
        fboHit: 1,
      });
      gov.step(s);
    }
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().tierChanges, 0);
  }

  // 6. Repeated rollbacks (25ms step) must NOT bleed 33.33ms start-to-start into healthy next frames!
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    let t = 1000;
    for (let i = 0; i < 400; i++) {
      const isRb = i >= 100 && i % 2 === 0;
      const startMs = t;
      const work = isRb ? 25.0 : 7.0;
      const endMs = startMs + work;
      t += Math.ceil(work / (1000 / 60)) * (1000 / 60);
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: endMs,
        cpuMs: 5.5,
        gpuMs: 1.5,
        rollbackMs: isRb ? 18.0 : 0,
        replayedFrames: isRb ? 4 : 0,
        drawsTotal: (i + 1) * 220,
        fboHit: 1,
      });
      gov.step(s);
    }
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().tierChanges, 0);
  }

  // 7. Visibility sleep, non-monotonic clock jump, and drawsTotal reset produce clean samples without NaN/negatives
  {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const s0 = mapper.mapStep({ stepStartMs: 100, stepEndMs: 106, cpuMs: 4, gpuMs: 2, drawsTotal: 500 });
    assert.equal(s0.frameIntervalMs, undefined);
    assert.equal(s0.draws, undefined);
    const s1 = mapper.mapStep({ stepStartMs: 116.67, stepEndMs: 122.67, cpuMs: 4, gpuMs: 2, drawsTotal: 650 });
    assert.ok(Math.abs((s1.frameIntervalMs ?? 0) - 16.67) < 0.01);
    assert.equal(s1.draws, 150);
    // Non-monotonic backward clock jump + drawsTotal reset
    const s2 = mapper.mapStep({ stepStartMs: 90, stepEndMs: 95, cpuMs: 4, gpuMs: 2, drawsTotal: 50 });
    assert.equal(s2.frameIntervalMs, undefined);
    assert.equal(s2.idleGapMs, undefined);
    assert.equal(s2.draws, undefined);
    // Hidden -> wake resets timestamps cleanly
    mapper.mapStep({ stepStartMs: 5000, stepEndMs: 5005, cpuMs: 4, gpuMs: 2, hidden: true, drawsTotal: 50 });
    const sWake = mapper.mapStep({ stepStartMs: 15000, stepEndMs: 15006, cpuMs: 4, gpuMs: 2, hidden: false, drawsTotal: 150 });
    assert.equal(sWake.frameIntervalMs, undefined);
    assert.equal(sWake.idleGapMs, undefined);
    assert.equal(sWake.draws, 100);
  }
});

test('non-identifiability: identical Tier-0 timestamps distinguish late async GPU stall vs network lockstep only via causal probe or pacingValid=false', () => {
  const runWorld = (world: 'gpu_stall' | 'net_lockstep' | 'net_annotated') => {
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    let t = 1000;
    let t0Frames = 0;
    for (let i = 0; i < 600; i++) {
      const stalledPhase = i >= 120;
      const tier = gov.tier;
      // On Tier 0, all 3 worlds emit the EXACT same timestamps (33.33ms start-to-start, 11.2ms work)!
      const effectiveInterval = !stalledPhase
        ? 1000 / 60
        : world === 'gpu_stall'
          ? (tier === 0 ? 1000 / 30 : 1000 / 60)
          : 1000 / 30;
      const startMs = t;
      const endMs = startMs + 11.2;
      t += effectiveInterval;
      const s = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: endMs,
        cpuMs: 9.0,
        gpuMs: 2.2,
        drawsTotal: (i + 1) * 230,
        fboHit: 1,
        pacingValid: world === 'net_annotated' && stalledPhase ? false : true,
      });
      gov.step(s);
      if (gov.tier === 0) t0Frames++;
    }
    return { tier: gov.tier, diag: gov.diagnostics(), t0Pct: t0Frames / 600 };
  };

  // World A: late async GPU / compositor stall -> causal probe confirms Tier 1 and restores 60 Hz pacing
  const gpuWorld = runWorld('gpu_stall');
  assert.equal(gpuWorld.tier, 1);
  assert.equal(gpuWorld.diag.blindConfirmedTier, 1);
  assert.equal(gpuWorld.diag.tierChanges, 1);

  // World B: identical unannotated network lockstep -> probes, detects non-healing pacing, reverts to Tier 0 with lockout
  const netWorld = runWorld('net_lockstep');
  assert.equal(netWorld.tier, 0);
  assert.equal(netWorld.diag.blindConfirmedTier, 0);
  assert.ok(netWorld.diag.pacingLockoutFrames > 0);
  assert.ok(netWorld.t0Pct > 0.85);

  // World C: host-annotated network lockstep (pacingValid=false) -> zero probe transitions
  const annotatedWorld = runWorld('net_annotated');
  assert.equal(annotatedWorld.tier, 0);
  assert.equal(annotatedWorld.diag.tierChanges, 0);
});

test('lifecycle and config changes during active probes cancel stale experiments without false commits, escalations, or poisoned switch costs', () => {
  const startActivePacing1Probe = () => {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    let f = 0;
    for (; f < 90; f++) gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 240, fboHit: 1 });
    for (; f < 160; f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 33.33, draws: 240, fboHit: 1 });
      if (d.reason === 'cusum_pacing_probe') { f++; break; }
    }
    // Burn 8 grace frames + 6 slip frames inside probe (would exceed 15% slip threshold if probe stayed alive!)
    for (let k = 0; k < 14; k++, f++) {
      gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 33.33, draws: 240, fboHit: 1 });
    }
    assert.equal(gov.tier, 1);
    return { gov, nextFrame: f };
  };

  // 1. sample.hidden=true (WITHOUT onVisibilityChange callback) mid-probe cancels probe cleanly
  {
    const { gov, nextFrame } = startActivePacing1Probe();
    let f = nextFrame;
    for (let k = 0; k < 30; k++, f++) {
      gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 1000, draws: 240, fboHit: 1, hidden: true });
    }
    for (let k = 0; k < 60; k++, f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 240, fboHit: 1, hidden: false });
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
    }
    assert.equal(gov.tier, 1);
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 2. reconnect / checkpoint_restore WITH backward frame reset mid-probe cancels probe and causes no false bounce
  {
    const { gov } = startActivePacing1Probe();
    gov.step({ frame: 10, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 240, fboHit: 1, event: 'checkpoint_restore' });
    for (let f = 11; f < 460; f++) {
      const d = gov.step({ frame: f, cpuMs: 4.5, gpuMs: 1.5, frameIntervalMs: 16.67, draws: 100, fboHit: 1 });
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
    }
    assert.equal(gov.tier, 0); // recovered cleanly to Tier 0 in calm restored scene
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
    assert.equal(gov.diagnostics().bounce01, 0);
  }

  // 3. Guest frame rewind after 0->1 downgrade must NEVER trigger false bounce penalty
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let f = 0; f < 490; f++) gov.step({ frame: f, cpuMs: 5.0, gpuMs: 2.0 });
    for (let f = 490; f < 560; f++) gov.step({ frame: f, cpuMs: 9.0, gpuMs: gov.tier === 0 ? 12.0 : 4.0 });
    assert.equal(gov.tier, 1);
    gov.step({ frame: 50, cpuMs: 4.0, gpuMs: 1.5, event: 'checkpoint_restore' });
    for (let f = 51; f < 500; f++) gov.step({ frame: f, cpuMs: 4.0, gpuMs: 1.5 });
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().bounce01, 0);
  }

  // 4. setQualityBounds(0, 1) mid-pacing2 at Tier 2 clamps tier and never commits blindConfirmedTier=2
  {
    const { gov, nextFrame } = startActivePacing1Probe();
    let f = nextFrame;
    for (let k = 0; k < 35; k++, f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 33.33, draws: 240, fboHit: 1 });
      if (d.reason === 'pacing_probe_escalate_t2') { f++; break; }
    }
    assert.equal(gov.tier, 2);
    gov.setQualityBounds(0, 1);
    assert.equal(gov.tier, 1);
    for (let k = 0; k < 40; k++, f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 240, fboHit: 1 });
      assert.notEqual(d.reason, 'pacing_probe_t2_confirmed');
      assert.ok(gov.tier <= 1);
    }
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 5. setTargetHz(50) and setHeadroomMs(4) mid-probe cancel stale 60 Hz probe cleanly
  {
    const { gov, nextFrame } = startActivePacing1Probe();
    gov.setTargetHz(50);
    for (let k = 0; k < 40; k++) {
      const d = gov.step({ frame: nextFrame + k, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 20.0, draws: 240, fboHit: 1 });
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
    }
    assert.equal(gov.tier, 1);
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 6. idle_resume mid-probe cancels stale probe cleanly
  {
    const { gov, nextFrame } = startActivePacing1Probe();
    gov.step({ frame: nextFrame, cpuMs: 5.5, gpuMs: 1.6, idleGapMs: 700, draws: 240, fboHit: 1 });
    for (let k = 1; k < 45; k++) {
      const d = gov.step({ frame: nextFrame + k, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 240, fboHit: 1 });
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
    }
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 7. Sustained missing frameIntervalMs mid-pacing-probe cancels the probe instead of hanging indefinitely
  {
    const { gov, nextFrame } = startActivePacing1Probe();
    for (let k = 0; k < 12; k++) {
      gov.step({ frame: nextFrame + k, cpuMs: 5.5, gpuMs: 1.6, draws: 240, fboHit: 1 });
    }
    for (let k = 12; k < 55; k++) {
      const d = gov.step({ frame: nextFrame + k, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 240, fboHit: 1 });
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
    }
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 8. Rollback immediately on frame t+1 after 0->1 tier switch must NOT poison observedSwitchCost01Ms
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let f = 0; f < 90; f++) gov.step({ frame: f, cpuMs: 5.0, gpuMs: 2.0 });
    let switchedAt = -1;
    for (let f = 90; f < 160; f++) {
      const d = gov.step({ frame: f, cpuMs: 9.0, gpuMs: 12.0 });
      if (d.changed) { switchedAt = f; break; }
    }
    assert.ok(switchedAt >= 90);
    const costBefore = gov.diagnostics().observedSwitchCost01Ms;
    const rbDec = gov.step({ frame: switchedAt + 1, cpuMs: 8.0, gpuMs: 38.0, rollbackMs: 22.0, replayedFrames: 6 });
    assert.equal(rbDec.reason, 'rollback_ignore');
    assert.equal(gov.diagnostics().observedSwitchCost01Ms, costBefore);
    // Subsequent clean frame with normal GPU time also must not retroactively measure stale realloc
    gov.step({ frame: switchedAt + 2, cpuMs: 8.0, gpuMs: 38.0 });
    assert.equal(gov.diagnostics().observedSwitchCost01Ms, costBefore);
  }
});

test('fake-renderer integration contract: setter/bounds/reset/init/wake/restore sync emits exactly one changed decision per real tier switch and idempotent setters never starve probes', () => {
  const createFakeAdapter = (
    rendererStartTier: 0 | 1 | 2,
    govOpts: Parameters<typeof createAdaptiveFrameBudgetGovernor>[0] = {},
  ) => {
    let rendererTier: 0 | 1 | 2 = rendererStartTier;
    let callsSinceReset = 0;
    const setCalls: Array<{ from: 0 | 1 | 2; to: 0 | 1 | 2; reason: string }> = [];
    const costReports: Array<{ from: 0 | 1 | 2; to: 0 | 1 | 2 }> = [];
    const gov = createAdaptiveFrameBudgetGovernor({
      initialTier: rendererStartTier,
      ...govOpts,
    });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: govOpts.targetHz ?? 60 });
    let clock = 1000;

    const tick = (inOpts: {
      frame?: number;
      cpuMs?: number;
      gpuMs?: number;
      interval?: number;
      draws?: number;
      hidden?: boolean;
      event?: 'reconnect' | 'checkpoint_restore' | 'visibility_wake' | null;
    } = {}) => {
      const startMs = clock;
      const cpuMs = inOpts.cpuMs ?? 5.5;
      const gpuMs = inOpts.gpuMs ?? 1.6;
      clock += inOpts.interval ?? 1000 / 60;
      const sample = mapper.mapStep({
        frame: inOpts.frame,
        stepStartMs: startMs,
        stepEndMs: startMs + cpuMs + gpuMs,
        cpuMs,
        gpuMs,
        draws: inOpts.draws ?? 220,
        fboHit: 1,
        hidden: inOpts.hidden ?? false,
        event: inOpts.event ?? null,
      });
      const d = gov.step(sample);
      if (d.changed) {
        assert.equal(d.previousTier, rendererTier, 'previousTier must match renderer actual tier');
        assert.notEqual(d.tier, rendererTier, 'changed=true must represent an actual tier change');
        setCalls.push({ from: rendererTier, to: d.tier, reason: d.reason });
        rendererTier = d.tier;
        callsSinceReset++;
        if ((d.previousTier === 0) !== (d.tier === 0)) {
          gov.reportSwitchCost(12.0);
          costReports.push({ from: d.previousTier, to: d.tier });
        }
      }
      const diag = gov.diagnostics();
      assert.equal(diag.appliedTier, rendererTier, 'appliedTier must stay in exact lockstep with renderer');
      assert.equal(diag.tierChanges, callsSinceReset, 'tierChanges must equal actual renderer switches');
      return d;
    };

    const resetGov = (opts?: Parameters<typeof gov.reset>[0]) => {
      gov.reset(opts);
      callsSinceReset = 0;
    };

    return { gov, tick, resetGov, getRendererTier: () => rendererTier, setCalls, costReports };
  };

  // 1. Initial tier mismatch: renderer starts at 0, governor configured fixed tier 1 -> first visible step syncs 0->1 once
  {
    const a = createFakeAdapter(0, { mode: 'fixed', fixedTier: 1 });
    const d0 = a.tick();
    assert.deepEqual(d0, { tier: 1, previousTier: 0, changed: true, reason: 'fixed' });
    assert.equal(a.getRendererTier(), 1);
    assert.equal(a.costReports.length, 1);
    const d1 = a.tick();
    assert.deepEqual(d1, { tier: 1, previousTier: 1, changed: false, reason: 'fixed' });
    assert.equal(a.setCalls.length, 1);
  }

  // 2. Initial tier mismatch with minQualityTier=1 -> first step emits bounds_clamp 0->1 once
  {
    const a = createFakeAdapter(0, { minQualityTier: 1 });
    const d0 = a.tick();
    assert.deepEqual(d0, { tier: 1, previousTier: 0, changed: true, reason: 'bounds_clamp' });
    assert.equal(a.getRendererTier(), 1);
  }

  // 3. setMode('fixed', 1), setQualityBounds clamp, fixed->adaptive clamp, successive coalesced & net-noop setters
  {
    const a = createFakeAdapter(0);
    a.tick();
    // Successive coalesced: 0 -> fixed 1 -> fixed 2 before step => single 0->2 call
    a.gov.setMode('fixed', 1);
    a.gov.setMode('fixed', 2);
    const d1 = a.tick();
    assert.deepEqual(d1, { tier: 2, previousTier: 0, changed: true, reason: 'fixed' });
    assert.equal(a.getRendererTier(), 2);
    assert.equal(a.costReports.length, 1); // 0 -> 2 crosses scale boundary

    // Bounds updated while in fixed mode must not apply until switching back to adaptive
    a.gov.setQualityBounds(0, 1);
    const dHoldFixed = a.tick();
    assert.equal(dHoldFixed.changed, false);
    assert.equal(a.getRendererTier(), 2);

    // Switching fixed -> adaptive clamps 2 -> 1 cleanly (no scale change, so no reportSwitchCost)
    a.gov.setMode('adaptive');
    const dClamp = a.tick();
    assert.deepEqual(dClamp, { tier: 1, previousTier: 2, changed: true, reason: 'bounds_clamp' });
    assert.equal(a.getRendererTier(), 1);
    assert.equal(a.costReports.length, 1);

    // Net no-op successive setters: 1 -> fixed 0 -> fixed 1 before step => 0 renderer calls
    const callsBefore = a.setCalls.length;
    a.gov.setMode('fixed', 0);
    a.gov.setMode('fixed', 1);
    const dNoop = a.tick();
    assert.equal(dNoop.changed, false);
    assert.equal(a.setCalls.length, callsBefore);
    assert.equal(a.getRendererTier(), 1);
  }

  // 4. Hidden defer + wake emit + reset + checkpoint_restore emit (never realloc while hidden, never poison switch cost)
  {
    const a = createFakeAdapter(1);
    a.tick();
    // Hide tab, change mode while hidden -> must NOT apply while hidden
    a.tick({ hidden: true });
    a.gov.setMode('fixed', 0);
    const dHidden = a.tick({ hidden: true });
    assert.equal(dHidden.changed, false);
    assert.equal(a.getRendererTier(), 1);
    // Wake -> applies 1 -> 0 immediately on first visible step
    const dWake = a.tick({ hidden: false });
    assert.deepEqual(dWake, { tier: 0, previousTier: 1, changed: true, reason: 'fixed' });
    assert.equal(a.getRendererTier(), 0);

    // Switch back to adaptive at tier 0, then reset({ initialTier: 2 }) -> emits 0 -> 2 once
    a.resetGov({ mode: 'adaptive', initialTier: 2 });
    const dReset = a.tick();
    assert.deepEqual(dReset, { tier: 2, previousTier: 0, changed: true, reason: 'reset' });
    assert.equal(a.getRendererTier(), 2);

    // Bounds clamp right before checkpoint_restore -> emits 2 -> 1 on restore step without poisoning switch cost
    a.gov.setQualityBounds(0, 1);
    const costBefore = a.gov.diagnostics().observedSwitchCost01Ms;
    const dRestore = a.tick({ event: 'checkpoint_restore', gpuMs: 30.0 });
    assert.deepEqual(dRestore, { tier: 1, previousTier: 2, changed: true, reason: 'bounds_clamp' });
    assert.equal(a.getRendererTier(), 1);
    assert.equal(a.gov.diagnostics().observedSwitchCost01Ms, costBefore);
  }

  // 5. Idempotent setters (same headroom/hz/bounds/mode called every frame) NEVER starve CUSUM or active pacing probes
  {
    const a = createFakeAdapter(0);
    for (let i = 0; i < 95; i++) {
      a.gov.setHeadroomMs(0);
      a.gov.setTargetHz(60);
      a.gov.setQualityBounds(0, 2);
      a.gov.setMode('adaptive');
      a.tick({ frame: i });
    }
    let probeStarted = false;
    for (let i = 95; i < 160; i++) {
      a.gov.setHeadroomMs(0);
      a.gov.setTargetHz(60);
      a.gov.setQualityBounds(0, 2);
      a.gov.setMode('adaptive');
      const d = a.tick({ frame: i, interval: 1000 / 30 });
      if (d.reason === 'cusum_pacing_probe') {
        probeStarted = true;
        break;
      }
    }
    assert.equal(probeStarted, true);
    for (let i = 0; i < 45; i++) {
      a.gov.setHeadroomMs(0);
      a.gov.setTargetHz(60);
      a.gov.setQualityBounds(0, 2);
      a.gov.setMode('adaptive');
      a.tick({ interval: 1000 / 60 });
    }
    assert.equal(a.getRendererTier(), 1);
    assert.equal(a.gov.diagnostics().blindConfirmedTier, 1);
  }
});

test('fractional display cadence (60-on-90, 50-on-60, 60-on-120): confirms true pacing relief and recovers without falsely healing equal-mean bursty stalls', () => {
  interface PhaseCfg {
    displayHz: number;
    cpuMs: number;
    gpuSubmitMs: number;
    asyncGpuMs: number;
    swapchainDepth?: number;
    capSlots?: number;
    peerBlocked?: boolean;
    pacingValid?: boolean;
    draws?: number;
  }

  const runPhase = (
    guestHz: number,
    durationMs: number,
    stateAt: (tMs: number, tier: 0 | 1 | 2) => PhaseCfg,
    govOpts: Parameters<typeof createAdaptiveFrameBudgetGovernor>[0] = {},
  ) => {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: guestHz, ...govOpts });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: guestHz });
    const guestStepMs = 1000 / guestHz;
    const EPS = 1e-6;
    let tMs = 0;
    let accMs = 0;
    let tier: 0 | 1 | 2 = gov.tier;
    let mainBusyUntilMs = 0;
    let gpuBusyUntilMs = 0;
    const gpuQueue: number[] = [];
    let capTick = 0;
    let stepIdx = 0;
    let t1Confirmed = 0;
    let t2Confirmed = 0;
    let probeReverts = 0;
    let upRecoveries = 0;
    let maxLockout = 0;
    let firstT0After = -1;
    let sawDown = false;
    let tierAtRecoveryCheck: 0 | 1 | 2 | null = null;

    while (tMs < durationMs - EPS) {
      const cfg = stateAt(tMs, tier);
      const slotMs = 1000 / cfg.displayHz;
      tMs += slotMs;
      capTick++;
      while (gpuQueue.length > 0 && gpuQueue[0] <= tMs + EPS) gpuQueue.shift();
      accMs = Math.min(guestStepMs * 1.5, accMs + slotMs);
      if ((cfg.capSlots ?? 1) > 1 && capTick % (cfg.capSlots ?? 1) !== 0) continue;
      if (tMs + EPS < mainBusyUntilMs) continue;
      if (accMs + EPS < guestStepMs) continue;
      if (gpuQueue.length >= (cfg.swapchainDepth ?? 2)) continue;
      if (cfg.peerBlocked) continue;

      accMs = Math.max(0, accMs - guestStepMs);
      const startMs = tMs;
      const endMs = startMs + cfg.cpuMs + cfg.gpuSubmitMs;
      mainBusyUntilMs = endMs;
      const gpuDone = Math.max(endMs, gpuBusyUntilMs) + cfg.asyncGpuMs;
      gpuBusyUntilMs = gpuDone;
      if (cfg.asyncGpuMs > 0) gpuQueue.push(gpuDone);

      const d = gov.step(
        mapper.mapStep({
          frame: stepIdx,
          stepStartMs: startMs,
          stepEndMs: endMs,
          cpuMs: cfg.cpuMs,
          gpuMs: cfg.gpuSubmitMs,
          draws: cfg.draws ?? 180,
          fboHit: 1,
          hidden: false,
          pacingValid: cfg.pacingValid ?? true,
        }),
      );
      if (d.reason === 'pacing_probe_t1_confirmed') t1Confirmed++;
      if (d.reason === 'pacing_probe_t2_confirmed') t2Confirmed++;
      if (d.reason === 'pacing_probe_revert' || d.reason === 'pacing2_probe_revert') probeReverts++;
      if (d.reason === 'cusum_up') upRecoveries++;
      if (d.changed) {
        tier = d.tier;
        if (tier > 0) sawDown = true;
        if (sawDown && tier === 0 && firstT0After < 0) firstT0After = tMs;
      }
      if (tMs >= 20500 && tierAtRecoveryCheck === null) tierAtRecoveryCheck = tier;
      maxLockout = Math.max(maxLockout, gov.diagnostics().pacingLockoutFrames);
      stepIdx++;
    }
    return {
      deliveredHz: stepIdx / (durationMs / 1000),
      endTier: tier,
      tierAt20p5s: tierAtRecoveryCheck,
      t1Confirmed,
      t2Confirmed,
      probeReverts,
      upRecoveries,
      maxLockout,
      firstT0After,
      diag: gov.diagnostics(),
    };
  };

  // 1. S4: True blind async-GPU relief on 90 Hz (24ms -> 10ms at T1 restores 60 Hz) must confirm T1, then recover on calm
  {
    const r = runPhase(60, 34000, (tMs, tier) => ({
      displayHz: 90,
      cpuMs: 5.5,
      gpuSubmitMs: 1.8,
      asyncGpuMs: tMs < 14000 ? ([24.0, 10.0, 7.0] as const)[tier] : ([6.5, 4.0, 3.0] as const)[tier],
      swapchainDepth: 2,
    }));
    assert.ok(r.t1Confirmed >= 1, `S4 must confirm T1 pacing relief on 90 Hz (got c1=${r.t1Confirmed}, rev=${r.probeReverts})`);
    assert.ok(r.deliveredHz > 57.5, `S4 delivered rate should stay near 60 Hz after relief (got ${r.deliveredHz.toFixed(2)})`);
    assert.equal(r.endTier, 0, 'S4 should recover to Tier 0 after async GPU load clears on 90 Hz');
  }

  // 2. S2c: Blocking GPU submit overrun on 90 Hz (12.5ms > 11.11ms slot -> 45 Hz at T0; 8.5ms -> 60 Hz at T1) must confirm T1
  {
    const r = runPhase(60, 20000, (_tMs, tier) => ({
      displayHz: 90,
      cpuMs: 5.0,
      gpuSubmitMs: ([7.5, 3.5, 2.0] as const)[tier],
      asyncGpuMs: ([6.0, 3.0, 2.0] as const)[tier],
    }));
    assert.ok(r.t1Confirmed >= 1, `S2c must confirm T1 pacing relief on 90 Hz (got c1=${r.t1Confirmed}, rev=${r.probeReverts})`);
    assert.ok(r.deliveredHz > 56.0, `S2c delivered rate should recover near 60 Hz (got ${r.deliveredHz.toFixed(2)})`);
    assert.equal(r.endTier, 1);
  }

  // 3a. S4b-clean: Direct GPU spike -> Tier 1 (fits 90 Hz slot) -> healthy 60-on-90 calm recovers quickly (< 9s)
  {
    const r = runPhase(60, 20000, (tMs, tier) => ({
      displayHz: 90,
      cpuMs: tMs < 4000 ? 6.0 : 5.5,
      gpuSubmitMs: tMs < 4000 ? ([12.5, 4.0, 2.5] as const)[tier] : 1.8,
      asyncGpuMs: tMs < 4000 ? ([12.5, 4.0, 2.5] as const)[tier] : 6.5,
    }));
    assert.equal(r.endTier, 0, `S4b-clean must recover to Tier 0 on healthy 60-on-90 (endTier=${r.endTier})`);
    assert.ok(r.firstT0After > 4000 && r.firstT0After < 13000, `S4b-clean recovery too slow: ${r.firstT0After}ms`);
  }

  // 3b. S4b-full (§13): Direct GPU spike where Tier 1 (12.0ms > 11.11ms) escalates to Tier 2 during spike,
  //     then cleanly recovers 2 -> 1 -> 0 on healthy 60-on-90 (instead of wedging permanently at Tier 1).
  {
    const r = runPhase(60, 30000, (tMs, tier) => ({
      displayHz: 90,
      cpuMs: tMs < 4000 ? 7.5 : 5.5,
      gpuSubmitMs: tMs < 4000 ? ([11.0, 4.5, 2.5] as const)[tier] : 1.8,
      asyncGpuMs: tMs < 4000 ? ([11.0, 4.5, 2.5] as const)[tier] : 6.5,
    }));
    assert.equal(r.endTier, 0, `S4b-full must recover 2->1->0 on healthy 60-on-90 (endTier=${r.endTier})`);
    assert.ok(r.upRecoveries >= 2);
  }

  // 4. S5b: 60 Hz spike -> Tier 1, switches to 90 Hz calm at 6s -> must recover ON 90 Hz before 20.5s!
  {
    const r = runPhase(60, 24000, (tMs, tier) => ({
      displayHz: tMs >= 6000 && tMs < 21000 ? 90 : 60,
      cpuMs: tMs < 6000 ? 7.5 : 5.5,
      gpuSubmitMs: tMs < 6000 ? ([11.0, 4.5, 2.5] as const)[tier] : 1.8,
      asyncGpuMs: tMs < 6000 ? ([11.0, 4.5, 2.5] as const)[tier] : 6.5,
    }));
    assert.equal(r.tierAt20p5s, 0, `S5b must recover ON 90 Hz before switching back to 60 Hz (tierAt20.5s=${r.tierAt20p5s})`);
    assert.equal(r.endTier, 0);
  }

  // 5. 50-on-60 PAL blind async GPU relief (5:6 cadence [16.67x4, 33.33]) confirms T1 and recovers on calm
  {
    const r = runPhase(50, 34000, (tMs, tier) => ({
      displayHz: 60,
      cpuMs: 6.0,
      gpuSubmitMs: 1.8,
      asyncGpuMs: tMs < 14000 ? ([28.0, 12.0, 8.0] as const)[tier] : ([7.0, 4.5, 3.0] as const)[tier],
      swapchainDepth: 2,
    }));
    assert.ok(r.t1Confirmed >= 1, `50-on-60 must confirm T1 pacing relief (got c1=${r.t1Confirmed}, rev=${r.probeReverts})`);
    assert.equal(r.endTier, 0, '50-on-60 must recover to Tier 0 on healthy 5:6 calm cadence');
  }

  // 5b. 60-on-120 healthy cadence stays 100% Tier 0 with zero probes, and 60-on-90 with ±0.8ms jitter recovers cleanly
  {
    const r120 = runPhase(60, 15000, () => ({
      displayHz: 120,
      cpuMs: 5.5,
      gpuSubmitMs: 1.8,
      asyncGpuMs: 7.0,
    }));
    assert.equal(r120.endTier, 0);
    assert.equal(r120.diag.tierChanges, 0);

    const govJit = createAdaptiveFrameBudgetGovernor({ targetHz: 60, initialTier: 1 });
    let s = 1337;
    for (let k = 0; k < 600; k++) {
      s = (s * 1664525 + 1013904223) >>> 0;
      const jitter = ((s / 0x100000000) * 2 - 1) * 0.8;
      const iv = (k % 2 === 0 ? 1000 / 90 : 2000 / 90) + jitter;
      govJit.step({ frame: k, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: iv, draws: 180, fboHit: 1 });
    }
    assert.equal(govJit.tier, 0, 'jittered healthy 60-on-90 (±0.8ms) should recover Tier 1 -> Tier 0');
  }

  // 6. Adversarial equal-mean bursty stalls (mean = 16.67 ms, NOT smooth fractional cadence!)
  //    Must NOT falsely confirm a pacing probe AND must NOT recover through active bursty stalls.
  const adversarialPatterns: Array<{ name: string; seq: number[] }> = [
    { name: 'spike-45-catchup', seq: [45, 9.58, 9.58, 9.58, 9.58] },
    { name: 'cluster-3x22-3x11', seq: [22.22, 22.22, 22.22, 11.11, 11.11, 11.11] },
    { name: 'cluster-2x22-2x11', seq: [22.22, 22.22, 11.11, 11.11] },
    { name: 'judder-120hz-3to1', seq: [25.0, 8.33] },
    { name: 'stutter-30-10-10', seq: [30.0, 10.0, 10.0] },
    { name: 'stutter-28-11-11', seq: [28.0, 11.0, 11.0] },
  ];
  for (const pat of adversarialPatterns) {
    // 6a: Active pacing probe encountering equal-mean bursty stalls must NOT falsely confirm Tier 1
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 90; i++) gov.step({ frame: i, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 220, fboHit: 1 });
    let probeStarted = false;
    let f = 90;
    for (; f < 160; f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 33.33, draws: 220, fboHit: 1 });
      if (d.reason === 'cusum_pacing_probe') {
        probeStarted = true;
        f++;
        break;
      }
    }
    assert.equal(probeStarted, true, `[${pat.name}] probe should start`);
    let falseConfirm = false;
    for (let k = 0; k < 80; k++, f++) {
      const iv = pat.seq[k % pat.seq.length];
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: iv, draws: 220, fboHit: 1 });
      if (d.reason === 'pacing_probe_t1_confirmed' || d.reason === 'pacing_probe_t2_confirmed') {
        falseConfirm = true;
      }
    }
    assert.equal(falseConfirm, false, `[${pat.name}] equal-mean bursty stall must NOT falsely confirm pacing probe`);
    assert.equal(gov.tier, 0, `[${pat.name}] failed probe must revert to Tier 0`);

    // 6b: Already at Tier 1 (e.g. after spike), equal-mean bursty stalls must block premature recovery to Tier 0
    const govRec = createAdaptiveFrameBudgetGovernor({ targetHz: 60, initialTier: 1 });
    for (let k = 0; k < 1500; k++) {
      const iv = pat.seq[k % pat.seq.length];
      govRec.step({ frame: k, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: iv, draws: 220, fboHit: 1 });
    }
    assert.equal(govRec.tier, 1, `[${pat.name}] equal-mean bursty stall must NOT recover Tier 1 -> Tier 0`);
  }

  // 7. Genuinely locked 45 Hz cap, unmarked peer waits on 90 Hz, real Tier-2 overload, quality floor & fixed bypass
  {
    const rCap = runPhase(60, 20000, () => ({
      displayHz: 90,
      capSlots: 2,
      cpuMs: 5.5,
      gpuSubmitMs: 1.8,
      asyncGpuMs: 6.5,
    }));
    assert.equal(rCap.t1Confirmed, 0);
    assert.ok(rCap.probeReverts >= 1);
    assert.ok(rCap.maxLockout >= 480);
    assert.equal(rCap.endTier, 0);

    const rPeer = runPhase(60, 20000, (tMs) => ({
      displayHz: 90,
      cpuMs: 5.5,
      gpuSubmitMs: 1.8,
      asyncGpuMs: 6.5,
      peerBlocked: tMs % 200 >= 145 && tMs % 200 < 190,
    }));
    assert.equal(rPeer.t1Confirmed, 0);
    assert.ok(rPeer.probeReverts >= 1);
    assert.ok(rPeer.maxLockout >= 480);
    assert.equal(rPeer.endTier, 0);

    // Real Tier-2 async GPU overload (T0=26ms, T1=24ms still stalls, T2=10ms restores 60 Hz)
    const rOverload = runPhase(60, 20000, (_tMs, tier) => ({
      displayHz: 90,
      cpuMs: 5.5,
      gpuSubmitMs: 1.8,
      asyncGpuMs: ([26.0, 24.0, 10.0] as const)[tier],
      swapchainDepth: 2,
    }));
    assert.ok(rOverload.t2Confirmed >= 1, 'real T0+T1 overload on 90 Hz must escalate and confirm Tier 2');
    assert.ok(rOverload.deliveredHz > 54.0, `real overload should recover near 60 Hz at T2 (got ${rOverload.deliveredHz.toFixed(2)})`);
    assert.equal(rOverload.endTier, 2);

    // User quality floor maxQualityTier=1 forbids Tier 2 even under T0+T1 overload; fixed bypass stays locked
    const rFloor = runPhase(
      60,
      15000,
      (_tMs, tier) => ({
        displayHz: 90,
        cpuMs: 5.5,
        gpuSubmitMs: 1.8,
        asyncGpuMs: ([26.0, 24.0, 10.0] as const)[tier],
        swapchainDepth: 2,
      }),
      { maxQualityTier: 1 },
    );
    assert.ok(rFloor.endTier <= 1, 'maxQualityTier=1 floor must never enter Tier 2');

    const rFixed = runPhase(
      60,
      15000,
      (_tMs, tier) => ({
        displayHz: 90,
        cpuMs: 5.5,
        gpuSubmitMs: 1.8,
        asyncGpuMs: ([24.0, 10.0, 7.0] as const)[tier],
        swapchainDepth: 2,
      }),
      { mode: 'fixed', fixedTier: 0 },
    );
    assert.equal(rFixed.endTier, 0);
    assert.equal(rFixed.diag.tierChanges, 0);
  }
});

test('missing-interval orphan boundary and bounded probe lifetime under rollbacks, marked waits, freezes, and 45 Hz caps', () => {
  // 1. Orphaned long beat after mapStep-suppressed k+1 must NOT wedge Tier-1 recovery on healthy 60-on-90
  {
    const runOrphanCheck = (rbOnLongBeat: boolean) => {
      const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60, initialTier: 1 });
      const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
      let clock = 1000;
      let recAt = -1;
      for (let i = 0; i < 1440; i++) {
        const iv = i % 2 === 0 ? 2000 / 90 : 1000 / 90;
        clock += iv;
        const startMs = clock;
        const rb = i >= 40 && (rbOnLongBeat ? i % 6 === 0 : i % 6 === 1);
        const s = mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + 7.3 + (rb ? 2.5 : 0),
          cpuMs: 5.5,
          gpuMs: 1.8,
          rollbackMs: rb ? 2.5 : 0,
          replayedFrames: rb ? 2 : 0,
          draws: 200,
          fboHit: 1,
        });
        const d = gov.step(s);
        if (d.changed && d.tier === 0 && recAt < 0) recAt = i;
      }
      return { endTier: gov.tier, recAt };
    };
    const ctrl = runOrphanCheck(false);
    const longBeat = runOrphanCheck(true);
    assert.equal(ctrl.endTier, 0);
    assert.equal(longBeat.endTier, 0, 'rollback on LONG beat must not wedge healthy 60-on-90 recovery');
    assert.ok(longBeat.recAt > 0 && longBeat.recAt < 700, `LONG-beat recovery too slow: frame ${longBeat.recAt}`);
  }

  // 2. Intermittent periodic rollbacks (1-in-4) during active pacing1 probe must NOT silently cancel probe
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    let clock = 1000;
    let t1Confirmed = 0;
    let rendererTier: 0 | 1 | 2 = 0;
    let rendererSwitches = 0;
    for (let i = 0; i < 400; i++) {
      const heavy = i >= 90;
      const iv = heavy && gov.tier === 0 ? 2000 / 60 : i % 2 === 0 ? 2000 / 90 : 1000 / 90;
      clock += iv;
      const startMs = clock;
      const rb = i >= 90 && i % 4 === 0;
      const d = gov.step(
        mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + 7.3 + (rb ? 2.5 : 0),
          cpuMs: 5.5,
          gpuMs: 1.8,
          rollbackMs: rb ? 2.5 : 0,
          replayedFrames: rb ? 2 : 0,
          draws: 200,
          fboHit: 1,
        }),
      );
      if (d.reason === 'pacing_probe_t1_confirmed') t1Confirmed++;
      if (d.changed) {
        assert.equal(d.previousTier, rendererTier);
        rendererTier = d.tier;
        rendererSwitches++;
      }
      assert.equal(gov.diagnostics().appliedTier, rendererTier);
      assert.equal(gov.diagnostics().tierChanges, rendererSwitches);
    }
    assert.equal(t1Confirmed, 1, 'intermittent periodic rollbacks must allow pacing1 probe to confirm Tier 1');
    assert.equal(gov.diagnostics().blindConfirmedTier, 1);
  }

  // 3. Rollback-only storm (>=8 consecutive rollbacks) mid-probe cancels stale probe cleanly
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 90; i++) gov.step({ frame: i, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 220, fboHit: 1 });
    let f = 90;
    let started = false;
    for (; f < 160; f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 33.33, draws: 220, fboHit: 1 });
      if (d.reason === 'cusum_pacing_probe') { started = true; f++; break; }
    }
    assert.equal(started, true);
    // 10 consecutive rollback-only frames cancel stale probe
    for (let k = 0; k < 10; k++, f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, rollbackMs: 12.0, replayedFrames: 4, draws: 220, fboHit: 1 });
      assert.equal(d.reason, 'rollback_ignore');
    }
    // Subsequent clean frames must NOT emit stale pacing_probe_t1_confirmed
    for (let k = 0; k < 50; k++, f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 220, fboHit: 1 });
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
    }
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 4. Severe intermittent missing telemetry (75% missing intervals -> totalSteps cap) cancels probe without hanging
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 90; i++) gov.step({ frame: i, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 16.67, draws: 220, fboHit: 1 });
    let f = 90;
    for (; f < 160; f++) {
      const d = gov.step({ frame: f, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: 33.33, draws: 220, fboHit: 1 });
      if (d.reason === 'cusum_pacing_probe') { f++; break; }
    }
    // Only 1 valid interval every 4 frames (75% missing) for 110 frames -> exceeds bounded probe lifetime
    for (let k = 0; k < 110; k++, f++) {
      const d = gov.step({
        frame: f,
        cpuMs: 5.5,
        gpuMs: 1.6,
        frameIntervalMs: k % 4 === 0 ? 16.67 : undefined,
        draws: 220,
        fboHit: 1,
      });
      assert.notEqual(d.reason, 'pacing_probe_t1_confirmed');
      assert.notEqual(d.reason, 'pacing_probe_escalate_t2');
    }
    assert.equal(gov.diagnostics().blindConfirmedTier, 0);
  }

  // 5. Safety controls preserved:
  //    5a. Real locked 45 Hz cap (22.22ms constant) WITH periodic rollbacks still reverts & enters lockout
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    let clock = 1000;
    let c1 = 0;
    let rev = 0;
    let maxLock = 0;
    for (let i = 0; i < 600; i++) {
      clock += 2000 / 90; // constant 22.22ms = 45 Hz cap
      const startMs = clock;
      const rb = i >= 80 && i % 6 === 0;
      const d = gov.step(
        mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + 7.3 + (rb ? 2.5 : 0),
          cpuMs: 5.5,
          gpuMs: 1.8,
          rollbackMs: rb ? 2.5 : 0,
          replayedFrames: rb ? 2 : 0,
          draws: 200,
          fboHit: 1,
        }),
      );
      if (d.reason === 'pacing_probe_t1_confirmed') c1++;
      if (d.reason === 'pacing_probe_revert' || d.reason === 'pacing2_probe_revert') rev++;
      maxLock = Math.max(maxLock, gov.diagnostics().pacingLockoutFrames);
    }
    assert.equal(c1, 0, '45 Hz cap with rollbacks must never falsely confirm');
    assert.ok(rev >= 1, '45 Hz cap with rollbacks must revert');
    assert.ok(maxLock >= 480, '45 Hz cap with rollbacks must enter lockout');
    assert.equal(gov.tier, 0);
  }

  //    5b. Isolated freezes (45ms > 1.75*F) immediately following suppressed k+1 still block premature recovery
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60, initialTier: 1 });
    for (let i = 0; i < 1200; i++) {
      const m = i % 6;
      const iv = m === 0 ? undefined : m === 1 ? 45.0 : 12.0; // 45ms freeze right after missing interval
      gov.step({ frame: i, cpuMs: 5.5, gpuMs: 1.6, frameIntervalMs: iv, draws: 200, fboHit: 1 });
    }
    assert.equal(gov.tier, 1, '45ms freeze after missing interval must NOT be treated as neutral orphan beat');
  }

  //    5c. Marked peer waits (pacingValid=false) on 45 Hz stall never trigger false probes, while genuine GPU overload still downgrades
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    let clock = 1000;
    for (let i = 0; i < 300; i++) {
      clock += 2000 / 90;
      const startMs = clock;
      gov.step(
        mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + 7.3,
          cpuMs: 5.5,
          gpuMs: 1.8,
          draws: 200,
          fboHit: 1,
          pacingValid: false,
        }),
      );
    }
    assert.equal(gov.tier, 0);
    assert.equal(gov.diagnostics().tierChanges, 0);
    // Now genuine sustained GPU overload hits -> still downgrades cleanly
    for (let i = 300; i < 420; i++) {
      clock += 1000 / 60;
      const startMs = clock;
      const g = gov.tier === 0 ? 12.5 : 4.0;
      gov.step(
        mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + 6.5 + g,
          cpuMs: 6.5,
          gpuMs: g,
          draws: 200,
          fboHit: 1,
        }),
      );
    }
    assert.equal(gov.tier, 1);
  }
});
