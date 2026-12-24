import assert from 'node:assert/strict';
import test from 'node:test';
import { ZERO_INPUT } from '../pad.ts';
import { openRustN64Machine } from './rust-n64-adapter.mts';
import type { WebGl2RdpQualityTier, WebGl2RdpRenderer } from './rust-rdp-webgl2.mts';
import {
  createAdaptiveFrameBudgetGovernor,
  createAdaptiveStepTimingMapper,
} from './adaptive-frame-budget.mts';

/**
 * Exact offline mirror of the legacy adaptive GPU-RDP governor in
 * `sdk/room/rust-n64-adapter.mts` (commit e672520), verified 1:1 against live
 * `openRustN64Machine` in the parity test below so head-to-head comparisons stay
 * reproducible without `/tmp` artifacts or real ROMs/timing runs.
 */
class LegacyBaselineOracle {
  private readonly enabled: boolean;
  private tier: WebGl2RdpQualityTier;
  private tierChanges = 0;
  private readonly ringLen = 60;
  private readonly cpuRing = new Float32Array(60);
  private readonly gpuRing = new Float32Array(60);
  private readonly totRing = new Float32Array(60);
  private readonly sortScratch = new Float32Array(60);
  private pos = 0;
  private count = 0;
  private downStreak = 0;
  private upStreak = 0;
  private cooldown = 90;
  private sinceEval = 0;
  private wasHidden: boolean;
  private resumeIgnore = 0;

  constructor(opts: { enabled?: boolean; initialTier?: WebGl2RdpQualityTier; initialHidden?: boolean } = {}) {
    this.enabled = opts.enabled ?? true;
    this.tier = opts.initialTier ?? 0;
    this.wasHidden = Boolean(opts.initialHidden);
  }

  onVisibilityChange(hidden: boolean): void {
    if (hidden) {
      this.wasHidden = true;
      this.downStreak = 0;
      this.upStreak = 0;
      this.sinceEval = 0;
    }
  }

  private ringStats(ring: Float32Array): { p50: number; p95: number; avg: number } {
    if (this.count <= 0) return { p50: 0, p95: 0, avg: 0 };
    let sum = 0;
    for (let i = 0; i < this.count; i++) {
      const v = ring[i];
      this.sortScratch[i] = v;
      sum += v;
    }
    const sub = this.sortScratch.subarray(0, this.count);
    sub.sort();
    return {
      p50: sub[Math.min(this.count - 1, Math.floor(this.count * 0.5))],
      p95: sub[Math.min(this.count - 1, Math.floor(this.count * 0.95))],
      avg: sum / this.count,
    };
  }

  private round1(v: number): number {
    return Math.round(v * 10) / 10;
  }

  step(cpuMs: number, gpuMs: number, hidden = false): {
    tier: WebGl2RdpQualityTier;
    changed: boolean;
    metrics: { cpuP95Ms: number; gpuP95Ms: number; totP95Ms: number } | null;
  } {
    if (hidden) {
      this.wasHidden = true;
      this.downStreak = 0;
      this.upStreak = 0;
      this.sinceEval = 0;
      return { tier: this.tier, changed: false, metrics: null };
    }
    if (this.wasHidden) {
      this.wasHidden = false;
      this.resumeIgnore = 15;
      this.pos = 0;
      this.count = 0;
      this.downStreak = 0;
      this.upStreak = 0;
      this.sinceEval = 0;
      return { tier: this.tier, changed: false, metrics: null };
    }
    if (this.resumeIgnore > 0) {
      this.resumeIgnore--;
      return { tier: this.tier, changed: false, metrics: null };
    }

    this.cpuRing[this.pos] = cpuMs;
    this.gpuRing[this.pos] = gpuMs;
    this.totRing[this.pos] = cpuMs + gpuMs;
    this.pos = (this.pos + 1) % this.ringLen;
    if (this.count < this.ringLen) this.count++;

    if (!this.enabled) return { tier: this.tier, changed: false, metrics: null };
    if (this.cooldown > 0) {
      this.cooldown--;
      return { tier: this.tier, changed: false, metrics: null };
    }
    this.sinceEval++;
    if (this.sinceEval < 30 || this.count < this.ringLen) {
      return { tier: this.tier, changed: false, metrics: null };
    }
    this.sinceEval = 0;

    const tot = this.ringStats(this.totRing);
    const gpuS = this.ringStats(this.gpuRing);
    const hot =
      this.tier === 0
        ? tot.p95 > 21.0 || tot.avg > 15.0
        : this.tier === 1
          ? (tot.p95 > 20.0 || tot.avg > 14.5) && (gpuS.p95 > 5.0 || gpuS.avg > 3.5)
          : false;
    const cool =
      this.tier === 2
        ? (gpuS.p95 < 2.5 && gpuS.avg < 1.8) || (tot.p95 < 13.0 && tot.avg < 9.5)
        : this.tier === 1
          ? tot.p95 < 13.0 && tot.avg < 9.5
          : false;

    if (hot) {
      this.downStreak++;
      this.upStreak = 0;
      const needStreak = this.tier === 0 ? 2 : 3;
      if (this.downStreak >= needStreak) {
        const nextTier: WebGl2RdpQualityTier = this.tier === 0 ? 1 : 2;
        this.tier = nextTier;
        this.tierChanges++;
        this.downStreak = 0;
        this.upStreak = 0;
        this.cooldown = nextTier === 1 ? 120 : 180;
        const cpuS = this.ringStats(this.cpuRing);
        return {
          tier: this.tier,
          changed: true,
          metrics: {
            cpuP95Ms: this.round1(cpuS.p95),
            gpuP95Ms: this.round1(gpuS.p95),
            totP95Ms: this.round1(tot.p95),
          },
        };
      }
    } else if (cool) {
      this.upStreak++;
      this.downStreak = 0;
      const needUp = this.tier === 2 ? 6 : 20;
      if (this.upStreak >= needUp) {
        const nextTier: WebGl2RdpQualityTier = this.tier === 2 ? 1 : 0;
        this.tier = nextTier;
        this.tierChanges++;
        this.downStreak = 0;
        this.upStreak = 0;
        this.cooldown = 180;
        const cpuS = this.ringStats(this.cpuRing);
        return {
          tier: this.tier,
          changed: true,
          metrics: {
            cpuP95Ms: this.round1(cpuS.p95),
            gpuP95Ms: this.round1(gpuS.p95),
            totP95Ms: this.round1(tot.p95),
          },
        };
      }
    } else {
      this.downStreak = 0;
      this.upStreak = 0;
    }
    return { tier: this.tier, changed: false, metrics: null };
  }

  diagnostics(): {
    tier: WebGl2RdpQualityTier;
    tierChanges: number;
    cpuP50Ms: number;
    cpuP95Ms: number;
    gpuP50Ms: number;
    gpuP95Ms: number;
  } {
    const cpuS = this.ringStats(this.cpuRing);
    const gpuS = this.ringStats(this.gpuRing);
    return {
      tier: this.tier,
      tierChanges: this.tierChanges,
      cpuP50Ms: this.round1(cpuS.p50),
      cpuP95Ms: this.round1(cpuS.p95),
      gpuP50Ms: this.round1(gpuS.p50),
      gpuP95Ms: this.round1(gpuS.p95),
    };
  }
}

function uleb(n: number): number[] {
  const out: number[] = [];
  do {
    let b = n & 0x7f;
    n >>>= 7;
    if (n !== 0) b |= 0x80;
    out.push(b);
  } while (n !== 0);
  return out;
}

function sleb(n: number): number[] {
  const out: number[] = [];
  let more = true;
  while (more) {
    let b = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (b & 0x40) === 0) || (n === -1 && (b & 0x40) !== 0)) more = false;
    else b |= 0x80;
    out.push(b);
  }
  return out;
}

function wasmSection(id: number, body: number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function wasmStr(s: string): number[] {
  const bytes = [...Buffer.from(s, 'utf8')];
  return [...uleb(bytes.length), ...bytes];
}

/** Builds a minimal synthetic Wasm stub (no guest code/ROM) to exercise live `openRustN64Machine` deterministically. */
function buildSyntheticStubWasm(): Uint8Array {
  const I32 = 0x7f;
  const I64 = 0x7e;
  const types: [number[], number[]][] = [
    [[I32, I32, I32], [I32]],
    [[I32, I32], [I32]],
    [[I32], []],
    [[I32, I32, I32, I32, I32], [I32]],
    [[I32, I32, I32], [I64]],
    [[I32], [I64]],
    [[I32], [I32]],
    [[I32, I32], []],
    [[I32, I32, I32, I32], [I32]],
    [[I32, I32, I32], []],
    [[I32, I32, I32, I32, I32], []],
  ];
  const retI32 = (v: number): number[] => [0x00, 0x41, ...sleb(v), 0x0b];
  const retI64 = (v: number): number[] => [0x00, 0x42, ...sleb(v), 0x0b];
  const retVoid = (): number[] => [0x00, 0x0b];
  const stepChunkBody = [
    0x00, 0x23, 0x00, 0x45, 0x04, I32, 0x41, 0x01, 0x24, 0x00, 0x41, 0x02,
    0x05, 0x41, 0x00, 0x24, 0x00, 0x41, 0x00, 0x0b, 0x0b,
  ];
  const batchMetaBody = [
    0x00, 0x20, 0x01, 0x41, 0x03, 0x46, 0x04, I32, 0x41, ...sleb(320), 0x05, 0x41, 0x00, 0x0b, 0x0b,
  ];
  const funcs: [string, number, number[]][] = [
    ['oc_load_cart', 0, retI32(1)],
    ['oc_load_elf', 1, retI32(1)],
    ['oc_load_elf_ram', 0, retI32(1)],
    ['oc_free', 2, retVoid()],
    ['oc_latch_four', 3, retI32(0)],
    ['oc_step_frame', 4, retI64(1000)],
    ['oc_step_frame_fast', 4, retI64(1000)],
    ['oc_digest', 5, retI64(1)],
    ['oc_ram_ptr', 6, retI32(1024)],
    ['oc_ram_ptr_mut', 6, retI32(1024)],
    ['oc_ram_bytes', 6, retI32(4096)],
    ['oc_video_width', 6, retI32(320)],
    ['oc_video_height', 6, retI32(240)],
    ['oc_video_picture', 6, retI32(1024)],
    ['oc_save_pages', 1, retI32(1)],
    ['oc_restore_pages', 1, retI32(0)],
    ['oc_free_pages', 2, retVoid()],
    ['oc_snapshot', 6, retI32(1)],
    ['oc_restore', 1, retI32(0)],
    ['oc_snapshot_free', 2, retVoid()],
    ['oc_machine_checkpoint_size', 6, retI32(64)],
    ['oc_checkpoint_alloc_sized', 6, retI32(256)],
    ['oc_checkpoint_free_sized', 7, retVoid()],
    ['oc_write_checkpoint_sized', 0, retI32(0)],
    ['oc_restore_checkpoint_sized', 0, retI32(0)],
    ['oc_rdp_parallel_enable', 1, retI32(0)],
    ['oc_rdp_gpu_enable', 1, retI32(1)],
    ['oc_rdp_replay_on_host', 6, retI32(0)],
    ['oc_rdp_begin_frame', 8, retI32(0)],
    ['oc_rdp_step_chunk', 6, stepChunkBody],
    ['oc_rdp_frame_steps', 5, retI64(1000)],
    ['oc_rdp_queue_ptr', 6, retI32(512)],
    ['oc_rdp_queue_len', 6, retI32(16)],
    ['oc_rdp_queue_clear', 2, retVoid()],
    ['oc_rdp_batch_meta', 1, batchMetaBody],
    ['oc_rdp_hidden_tmp_ptr', 1, retI32(512)],
    ['oc_rdp_copy_hidden_out', 9, retVoid()],
    ['oc_rdp_copy_hidden_in', 9, retVoid()],
    ['oc_rdp_sync_done', 10, retVoid()],
    ['oc_vi_meta', 1, retI32(0)],
  ];
  const typeBody = [...uleb(types.length)];
  for (const [params, results] of types) {
    typeBody.push(0x60, ...uleb(params.length), ...params, ...uleb(results.length), ...results);
  }
  const funcBody = [...uleb(funcs.length), ...funcs.map((f) => f[1])];
  const memBody = [0x01, 0x00, 0x02];
  const globalBody = [0x01, I32, 0x01, 0x41, 0x00, 0x0b];
  const exportEntries = [
    [...wasmStr('memory'), 0x02, 0x00],
    ...funcs.map((f, idx) => [...wasmStr(f[0]), 0x00, ...uleb(idx)]),
  ];
  const exportBody = [...uleb(exportEntries.length), ...exportEntries.flat()];
  const codeBody = [...uleb(funcs.length)];
  for (const [, , body] of funcs) codeBody.push(...uleb(body.length), ...body);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...wasmSection(1, typeBody),
    ...wasmSection(3, funcBody),
    ...wasmSection(5, memBody),
    ...wasmSection(6, globalBody),
    ...wasmSection(7, exportBody),
    ...wasmSection(10, codeBody),
  ]);
}

test('LegacyBaselineOracle matches live openRustN64Machine adaptive governor 1:1 (including 3-spike double-count)', async () => {
  const wasm = buildSyntheticStubWasm();
  const cases: Array<{
    name: string;
    opts?: { enabled?: boolean; initialTier?: WebGl2RdpQualityTier };
    trace: Array<{ cpuMs: number; gpuMs: number; hidden?: boolean; visEvent?: boolean }>;
    expectedTransitions?: number;
  }> = [
    {
      name: 'sustained-down-and-recovery',
      trace: [
        ...Array.from({ length: 100 }, () => ({ cpuMs: 5, gpuMs: 3 })),
        ...Array.from({ length: 300 }, () => ({ cpuMs: 12, gpuMs: 11 })),
        ...Array.from({ length: 400 }, () => ({ cpuMs: 11, gpuMs: 8 })),
        ...Array.from({ length: 1200 }, () => ({ cpuMs: 4, gpuMs: 1.2 })),
      ],
      expectedTransitions: 4,
    },
    {
      name: 'three-spike-double-count-bug',
      trace: Array.from({ length: 220 }, (_, i) =>
        i >= 115 && i <= 117 ? { cpuMs: 25, gpuMs: 1 } : { cpuMs: 6, gpuMs: 2 },
      ),
      expectedTransitions: 1,
    },
    {
      name: 'hidden-and-wake',
      trace: [
        ...Array.from({ length: 95 }, () => ({ cpuMs: 5, gpuMs: 2 })),
        { cpuMs: 30, gpuMs: 10, visEvent: true },
        ...Array.from({ length: 65 }, () => ({ cpuMs: 30, gpuMs: 10, hidden: true })),
        { cpuMs: 28, gpuMs: 8, visEvent: false },
        ...Array.from({ length: 15 }, () => ({ cpuMs: 28, gpuMs: 8, hidden: false })),
        ...Array.from({ length: 120 }, () => ({ cpuMs: 5, gpuMs: 2, hidden: false })),
      ],
      expectedTransitions: 0,
    },
  ];

  const origPerf = globalThis.performance;
  const origDoc = (globalThis as { document?: unknown }).document;

  for (const tc of cases) {
    let fakeNow = 1000.0;
    let pendingCpuMs = 0;
    let pendingGpuMs = 0;
    let inStep = false;
    let perfCalls = 0;
    let hidden = false;
    const listeners: Array<() => void> = [];
    let adapterTier: WebGl2RdpQualityTier = tc.opts?.initialTier ?? 0;
    const adapterEvents: Array<{ frame: number; tier: WebGl2RdpQualityTier; metrics: unknown }> = [];
    const oracleEvents: Array<{ frame: number; tier: WebGl2RdpQualityTier; metrics: unknown }> = [];

    Object.defineProperty(globalThis, 'performance', {
      value: {
        now() {
          if (inStep) {
            perfCalls++;
            if (perfCalls === 2) fakeNow += pendingCpuMs;
          }
          return fakeNow;
        },
      },
      configurable: true,
      writable: true,
    });
    (globalThis as { document?: unknown }).document = {
      get hidden() {
        return hidden;
      },
      addEventListener(_ev: string, fn: () => void) {
        listeners.push(fn);
      },
      removeEventListener(_ev: string, fn: () => void) {
        const idx = listeners.indexOf(fn);
        if (idx >= 0) listeners.splice(idx, 1);
      },
    };

    const fakeGpu: WebGl2RdpRenderer = {
      gl: {} as WebGL2RenderingContext,
      executeBatch() {
        fakeNow += pendingGpuMs;
      },
      invalidateSurface() {},
      invalidateAll() {},
      presentFboIfFresh() {
        return true;
      },
      presentRgba() {},
      setQualityTier(t: WebGl2RdpQualityTier) {
        adapterTier = t;
      },
      getQualityTier() {
        return adapterTier;
      },
      getStats() {
        return {
          batches: 0, draws: 0, glDrawCalls: 0, fboPresents: 0, swFallbacks: 0, readbacks: 0,
          scale: (adapterTier === 0 ? 2 : 1) as 1 | 2,
          fastTex: adapterTier === 2,
          qualityTier: adapterTier,
        };
      },
      close() {},
    };

    const oracle = new LegacyBaselineOracle(tc.opts);
    let curFrame = 0;
    const machine = await openRustN64Machine({
      wasm,
      rom: new Uint8Array(64),
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'oracle-parity',
      contentId: tc.name,
      activeSlots: [0],
      localSlot: 0,
      delay: 0,
      rdpGpuRenderer: fakeGpu,
      rdpAdaptiveQuality: tc.opts?.enabled ?? true,
      rdpQualityTier: tc.opts?.initialTier,
      onGpuQualityChange: (tier, metrics) => adapterEvents.push({ frame: curFrame, tier, metrics }),
      rdpWorkers: 0,
      rspJitAsync: false,
      cpuJit: false,
      cpuJitAsync: false,
    });

    try {
      for (let i = 0; i < tc.trace.length; i++) {
        curFrame = i;
        const ev = tc.trace[i];
        if (ev.visEvent !== undefined) {
          hidden = ev.visEvent;
          for (const fn of listeners) fn();
          oracle.onVisibilityChange(hidden);
        }
        if (ev.hidden !== undefined) hidden = ev.hidden;
        pendingCpuMs = ev.cpuMs;
        pendingGpuMs = ev.gpuMs;
        perfCalls = 0;
        inStep = true;
        machine.step({ pads: { 0: ZERO_INPUT } });
        inStep = false;

        const oRes = oracle.step(ev.cpuMs, ev.gpuMs, hidden);
        if (oRes.changed) oracleEvents.push({ frame: i, tier: oRes.tier, metrics: oRes.metrics });
        assert.equal(adapterTier, oRes.tier, `[${tc.name}] frame ${i} tier parity mismatch`);
      }
      assert.deepEqual(adapterEvents, oracleEvents, `[${tc.name}] transition events mismatch`);
      if (tc.expectedTransitions !== undefined) {
        assert.equal(adapterEvents.length, tc.expectedTransitions, `[${tc.name}] transition count`);
      }
      const ad = machine.diagnostics();
      const od = oracle.diagnostics();
      assert.equal(ad.gpuTier, od.tier);
      assert.equal(ad.gpuTierChanges, od.tierChanges);
      assert.equal(ad.cpuP50Ms, od.cpuP50Ms);
      assert.equal(ad.cpuP95Ms, od.cpuP95Ms);
      assert.equal(ad.gpuP50Ms, od.gpuP50Ms);
      assert.equal(ad.gpuP95Ms, od.gpuP95Ms);
    } finally {
      machine.close();
      Object.defineProperty(globalThis, 'performance', { value: origPerf, configurable: true, writable: true });
      if (origDoc === undefined) delete (globalThis as { document?: unknown }).document;
      else (globalThis as { document?: unknown }).document = origDoc;
    }
  }
});

test('head-to-head vs LegacyBaselineOracle: fixes 50 Hz PAL, 3-spike double-count, headroom reserve, pure CPU-bound, and blind async GPU', () => {
  // 1. Healthy 50 Hz PAL (15.6 ms < 20 ms): legacy falsely downgrades, new governor stays Tier 0
  {
    const leg = new LegacyBaselineOracle();
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 50 });
    for (let i = 0; i < 600; i++) {
      const legGpu = leg.diagnostics().tier === 0 ? 4.5 : 2.5;
      const govGpu = gov.tier === 0 ? 4.5 : 2.5;
      leg.step(11.1, legGpu);
      gov.step({ frame: i, cpuMs: 11.1, gpuMs: govGpu, frameIntervalMs: 20.0, draws: 150 });
    }
    assert.equal(leg.diagnostics().tier, 1);
    assert.equal(gov.tier, 0);
  }

  // 2. 3-spike isolated GC burst: legacy falsely downgrades, new governor stays Tier 0
  {
    const leg = new LegacyBaselineOracle();
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 240; i++) {
      const spike = i >= 115 && i <= 117;
      leg.step(spike ? 25 : 6, 2);
      gov.step({ frame: i, cpuMs: spike ? 25 : 6, gpuMs: 2, frameIntervalMs: 16.67, draws: 130 });
    }
    assert.equal(leg.diagnostics().tier, 1);
    assert.equal(gov.tier, 0);
  }

  // 3. Video-chat headroom (+4.5 ms reserve -> 12.17 ms budget): legacy misses 780f, new governor mitigates
  {
    const leg = new LegacyBaselineOracle();
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60, headroomMs: 4.5 });
    let legMiss = 0;
    let govMiss = 0;
    for (let i = 0; i < 1200; i++) {
      const heavy = i >= 120 && i < 900;
      const legGpu = heavy ? (leg.diagnostics().tier === 0 ? 7.4 : 3.4) : 2.2;
      const govGpu = heavy ? (gov.tier === 0 ? 7.4 : 3.4) : 2.2;
      const cpu = heavy ? 6.8 : 4.0;
      if (cpu + legGpu + 4.5 > 16.67) legMiss++;
      if (cpu + govGpu + 4.5 > 16.67) govMiss++;
      leg.step(cpu, legGpu);
      gov.step({ frame: i, cpuMs: cpu, gpuMs: govGpu, draws: heavy ? 210 : 100 });
    }
    assert.equal(legMiss, 780);
    assert.ok(govMiss < 30, `expected <30 headroom misses, got ${govMiss}`);
    assert.equal(gov.tier, 0);
  }

  // 4. Pure CPU-bound (zero GPU relief): legacy wastes Tier 0, new governor preserves 2x HD
  {
    const leg = new LegacyBaselineOracle();
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 600; i++) {
      const cpu = i >= 120 ? 23.5 : 6.0;
      leg.step(cpu, 1.2);
      gov.step({ frame: i, cpuMs: cpu, gpuMs: 1.2, draws: 110 });
    }
    assert.equal(leg.diagnostics().tier, 1);
    assert.equal(gov.tier, 0);
  }

  // 5. Blind async GPU at 60 Hz (submission ~1.6ms, async GPU 23ms -> 33.33ms pacing):
  //    legacy misses 100% of heavy frames; new governor confirms Tier 1 and cuts misses >95%.
  {
    const leg = new LegacyBaselineOracle();
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    let clock = 1000;
    let legMiss = 0;
    let govMiss = 0;
    for (let i = 0; i < 1500; i++) {
      const heavy = i >= 120 && i < 960;
      const legAsync = heavy ? (leg.diagnostics().tier === 0 ? 23.0 : 10.5) : 7.0;
      const govAsync = heavy ? (gov.tier === 0 ? 23.0 : 10.5) : 7.0;
      if (legAsync > 16.67) legMiss++;
      if (govAsync > 16.67) govMiss++;
      leg.step(5.5, 1.6);
      const startMs = clock;
      clock += govAsync > 16.67 ? 1000 / 30 : 1000 / 60;
      gov.step(
        mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + 7.1,
          cpuMs: 5.5,
          gpuMs: 1.6,
          draws: heavy ? 260 : 100,
          fboHit: 1,
        }),
      );
    }
    assert.equal(legMiss, 840);
    assert.ok(govMiss < 35, `expected <35 blind-GPU misses, got ${govMiss}`);
    assert.equal(gov.tier, 0);
  }
});

test('paired counterfactual causal-probe sweep: bounded coincidental recovery, delayed swapchain drain, and recurrent-burst backoff', () => {
  interface SweepOpts {
    frames?: number;
    onset?: number;
    stallDuration: number;
    mode: 'independent' | 'true_t1' | 'true_t2';
    reliefDelayFrames?: number;
    drawsDuringStall?: number;
    drawsAfterStall?: number;
    includeDraws?: boolean;
    annotateHostWait?: boolean;
    recurrentPeriod?: number;
  }

  const runCounterfactual = (opts: SweepOpts) => {
    const frames = opts.frames ?? 2600;
    const onset = opts.onset ?? 120;
    const delay = opts.reliefDelayFrames ?? 0;
    const recP = opts.recurrentPeriod ?? 0;
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    let clock = 1000;
    let tier: WebGl2RdpQualityTier = 0;
    let tierEnteredAt = 0;
    let stuckAfterStall = 0;
    let stuckT2AfterStall = 0;
    let probeStarts = 0;
    let transitions = 0;
    let trueStallFrames = 0;
    let trueStallRelieved = 0;
    let lastStallEnd = -1;

    for (let i = 0; i < frames; i++) {
      let inStall = false;
      if (recP > 0) {
        if (i >= onset) {
          const ph = (i - onset) % recP;
          inStall = ph < opts.stallDuration;
          if (ph === opts.stallDuration) lastStallEnd = i;
        }
      } else {
        inStall = i >= onset && i < onset + opts.stallDuration;
        if (i === onset + opts.stallDuration) lastStallEnd = i;
      }

      let stalledNow = false;
      if (inStall) {
        if (opts.mode === 'independent') {
          stalledNow = true;
        } else if (opts.mode === 'true_t1') {
          const settled = tier >= 1 && i - tierEnteredAt >= delay;
          stalledNow = !settled;
          trueStallFrames++;
          if (settled) trueStallRelieved++;
        } else {
          const settled = tier >= 2 && i - tierEnteredAt >= delay;
          stalledNow = !settled;
          trueStallFrames++;
          if (settled) trueStallRelieved++;
        }
      }

      const startMs = clock;
      const endMs = startMs + 8.5;
      clock += stalledNow ? 1000 / 30 : 1000 / 60;
      const draws = inStall ? (opts.drawsDuringStall ?? 240) : (opts.drawsAfterStall ?? 240);
      const sample = mapper.mapStep({
        frame: i,
        stepStartMs: startMs,
        stepEndMs: endMs,
        cpuMs: 6.8,
        gpuMs: 1.7,
        draws: opts.includeDraws === false ? undefined : draws,
        fboHit: 1,
        pacingValid: opts.annotateHostWait && inStall ? false : true,
      });
      const d = gov.step(sample);
      if (d.reason === 'cusum_pacing_probe') probeStarts++;
      if (d.changed) {
        transitions++;
        tier = d.tier;
        tierEnteredAt = i;
      }
      if (!inStall && lastStallEnd >= 0 && i >= lastStallEnd && tier > 0) {
        stuckAfterStall++;
        if (tier === 2) stuckT2AfterStall++;
      }
    }

    return {
      finalTier: tier,
      stuckAfterStall,
      stuckT2AfterStall,
      probeStarts,
      transitions,
      reliefPct: trueStallFrames > 0 ? (100 * trueStallRelieved) / trueStallFrames : 0,
    };
  };

  // 1. Coincidental independent stalls ending mid-probe:
  //    - D=35..45 must NOT falsely escalate into Tier 2 (trailing-half verdict catches already-healed T1).
  //    - D=22..72 must recover cleanly to Tier 0 within practical bounds (<= 1350f vs 2445+ unrecovered before).
  for (const D of [35, 45]) {
    const r = runCounterfactual({ stallDuration: D, mode: 'independent' });
    assert.equal(r.stuckT2AfterStall, 0, `D=${D} must not falsely escalate to Tier 2`);
    assert.equal(r.finalTier, 0);
    assert.ok(r.stuckAfterStall <= 1250, `D=${D} stuck=${r.stuckAfterStall} exceeded practical bound`);
  }
  for (const D of [22, 55, 72]) {
    const r = runCounterfactual({ stallDuration: D, mode: 'independent' });
    assert.equal(r.finalTier, 0, `D=${D} must recover to Tier 0`);
    assert.ok(r.stuckAfterStall <= 1350, `D=${D} stuck=${r.stuckAfterStall} exceeded practical bound`);
  }
  // Menu transition ending mid-probe (draws 240 -> 60) recovers even faster
  {
    const r = runCounterfactual({ stallDuration: 55, mode: 'independent', drawsDuringStall: 240, drawsAfterStall: 60 });
    assert.equal(r.finalTier, 0);
    assert.ok(r.stuckAfterStall <= 650, `menu end stuck=${r.stuckAfterStall} should recover rapidly`);
  }
  // Host-annotated independent stall triggers zero probes
  {
    const r = runCounterfactual({ stallDuration: 55, mode: 'independent', annotateHostWait: true });
    assert.equal(r.probeStarts, 0);
    assert.equal(r.transitions, 0);
  }

  // 2. Delayed swapchain drain (0..14 frames after tier switch) succeeds on BOTH True_T1 and True_T2
  for (const delay of [0, 6, 10, 14]) {
    const r1 = runCounterfactual({ frames: 1200, stallDuration: 500, mode: 'true_t1', reliefDelayFrames: delay });
    const r2 = runCounterfactual({ frames: 1200, stallDuration: 500, mode: 'true_t2', reliefDelayFrames: delay });
    assert.ok(r1.reliefPct >= 90, `True_T1 delay=${delay} relief=${r1.reliefPct.toFixed(1)}% < 90%`);
    assert.ok(r2.reliefPct >= 82, `True_T2 delay=${delay} relief=${r2.reliefPct.toFixed(1)}% < 82%`);
  }

  // 3. Recurrent independent bursts (3000f) stay backed off instead of thrashing probes every burst,
  //    while paired true recurrent GPU bursts still receive >= 85% relief.
  for (const [D, P] of [[75, 400], [180, 600], [400, 900]] as const) {
    const ind = runCounterfactual({ frames: 3000, stallDuration: D, recurrentPeriod: P, mode: 'independent' });
    const t1 = runCounterfactual({ frames: 3000, stallDuration: D, recurrentPeriod: P, mode: 'true_t1' });
    const t2 = runCounterfactual({ frames: 3000, stallDuration: D, recurrentPeriod: P, mode: 'true_t2' });
    assert.ok(ind.probeStarts <= 3, `D=${D}/P=${P} independent probes=${ind.probeStarts} > 3 (backoff failed)`);
    assert.ok(t1.reliefPct >= 90, `D=${D}/P=${P} true_t1 relief=${t1.reliefPct.toFixed(1)}%`);
    assert.ok(t2.reliefPct >= 85, `D=${D}/P=${P} true_t2 relief=${t2.reliefPct.toFixed(1)}%`);
  }
});

test('borderline GPU + high CPU probe respects cpuOnlyLockout and dual-controller closed-loop with videoBudget stays bounded', () => {
  // 1. Regression for borderline [0.16..0.22 * B] fixed GPU overhead + high CPU load (e.g. game + camera):
  //    previously ignored cpuOnlyLockout and looped thermal probes every ~210 frames (18 transitions).
  {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    for (let i = 0; i < 1800; i++) {
      // Fixed 2.84 ms GPU (0.17 * 16.67ms) unaffected by tier + high CPU load
      gov.step({ frame: i, cpuMs: i >= 120 ? 24.0 : 6.0, gpuMs: 2.84, draws: 120, fboHit: 1 });
    }
    const diag = gov.diagnostics();
    assert.equal(gov.tier, 0);
    assert.ok(diag.tierChanges <= 4, `expected failed borderline probe to back off (<=4 changes), got ${diag.tierChanges}`);
    assert.ok(diag.cpuOnlyLockoutFrames > 0, 'expected active cpuOnlyLockout after failed borderline probe');
  }

  // 2. Closed-loop regression pairing AdaptiveFrameBudgetGovernor with an offline mirror of
  //    SDK videoBudget() (5b8692b:sdk/play/camera.mjs) across CPU-heavy video, peer wait, and no-media.
  const createVideoBudgetMirror = (onTier: (tier: number) => void) => {
    let tier = 0;
    let busy = 0;
    let severeBusy = 0;
    let easy = 0;
    let drops = 0;
    let changes = 0;
    return {
      observe(
        s: {
          phase: string;
          hidden: boolean;
          steps: number;
          p50: number;
          p95: number;
          overBudget: number;
          backlog: number;
          gap: number;
          clipActive: boolean;
          clipDropped: number;
        },
        elapsed: number,
      ) {
        const skipped = s.clipActive && s.clipDropped > drops;
        drops = s.clipDropped;
        if (s.phase !== 'play' || s.hidden || !(s.steps >= 3) || !(elapsed >= 650 && elapsed <= 1800)) {
          busy = severeBusy = easy = 0;
          return;
        }
        const pressure =
          s.p95 >= 14 || s.overBudget >= 3 || s.p50 >= 13 || (s.backlog >= 4 && s.p50 >= 10) || (skipped && s.gap >= 35);
        const severe = s.p95 >= 17.5 || s.overBudget >= 4 || (s.backlog >= 5 && s.p50 >= 12);
        const spare = s.p95 < 11.5 && !s.overBudget && s.gap < 35 && !skipped && !(s.backlog >= 3);
        busy = pressure ? busy + elapsed : 0;
        severeBusy = severe ? severeBusy + elapsed : 0;
        if (pressure) easy = 0;
        else if (spare) easy += elapsed;
        const recoverMs = tier > 2 ? 10000 : 14500;
        let next = tier;
        if (tier < 2 && busy >= 2500) next = tier + 1;
        else if (tier >= 2 && tier < 3 && severeBusy >= 4000) next = tier + 1;
        else if (tier > 0 && easy >= recoverMs) next = tier - 1;
        if (next === tier) return;
        tier = next;
        changes++;
        easy = busy = severeBusy = 0;
        onTier(tier);
      },
      get tier() {
        return tier;
      },
      get changes() {
        return changes;
      },
    };
  };

  const runDual = (mode: 'game_only' | 'independent' | 'recovery_stagger', cameraOn: boolean, peerWait: boolean) => {
    const gov = createAdaptiveFrameBudgetGovernor({ targetHz: 60 });
    const mapper = createAdaptiveStepTimingMapper({ targetHz: 60 });
    let videoEffectiveTier = 0;
    let videoTargetTier = 0;
    const pendingVideo: Array<{ at: number; tier: number }> = [];
    let gameRecHold = 0;
    let vidRecHold = 0;
    let curFrame = 0;
    const vb = createVideoBudgetMirror((next) => {
      const prev = videoTargetTier;
      videoTargetTier = next;
      pendingVideo.push({ at: curFrame + 25, tier: next });
      if (mode === 'recovery_stagger' && next < prev) gameRecHold = Math.max(gameRecHold, 65);
    });
    const vidCpu = [6.4, 4.1, 2.3, 1.0];
    const vidGpu = [1.0, 0.7, 0.4, 0.2];
    const gameGpu = [6.2, 3.0, 2.0];
    let clock = 1000;
    let bucketStart = 1000;
    const works: number[] = [];
    let overB = 0;
    let maxGap = 0;
    let steps = 0;
    let backlog = 0;
    let missed = 0;

    for (let i = 0; i < 1800; i++) {
      curFrame = i;
      while (pendingVideo.length > 0 && pendingVideo[0].at <= i) {
        videoEffectiveTier = pendingVideo.shift()!.tier;
      }
      const heavy = !peerWait && i >= 200 && i < 900;
      const gCpu = peerWait ? 4.2 : heavy ? 7.5 : 4.2;
      const gGpu = peerWait ? 1.5 : gameGpu[gov.tier] * (heavy ? 1.1 : 0.35);
      const vCpu = cameraOn ? (peerWait ? 2.0 : vidCpu[videoEffectiveTier]) : 0;
      const vGpu = cameraOn ? (peerWait ? 0.4 : vidGpu[videoEffectiveTier]) : 0;
      const work = gCpu + vCpu + gGpu + vGpu;
      if (work > 16.67) missed++;
      const interval = peerWait && i >= 240 && i < 840 ? 1000 / 30 : Math.max(1, Math.ceil(work / (1000 / 60))) * (1000 / 60);
      const startMs = clock;
      clock += interval;

      if (mode === 'recovery_stagger') {
        if (gameRecHold > 0) {
          gameRecHold--;
          gov.setQualityBounds(gov.tier, 2);
        } else {
          gov.setQualityBounds(0, 2);
        }
      }
      const d = gov.step(
        mapper.mapStep({
          frame: i,
          stepStartMs: startMs,
          stepEndMs: startMs + work,
          cpuMs: gCpu + vCpu,
          gpuMs: gGpu + vGpu,
          draws: heavy ? 240 : 110,
          fboHit: 1,
          pacingValid: !(peerWait && i >= 240 && i < 840),
        }),
      );
      if (d.changed && mode === 'recovery_stagger' && d.tier < d.previousTier) {
        vidRecHold = Math.max(vidRecHold, 2);
      }

      works.push(work);
      if (work > 16.67) overB++;
      maxGap = Math.max(maxGap, Math.max(0, interval - work));
      steps++;
      backlog = work > 18.3 ? Math.min(8, backlog + 1) : Math.max(0, backlog - 1);

      const elapsed = clock - bucketStart;
      if (elapsed >= 1000) {
        if (cameraOn && mode !== 'game_only') {
          const sorted = [...works].sort((a, b) => a - b);
          const p50 = sorted[Math.floor(sorted.length * 0.5)] ?? 0;
          const p95 = sorted[Math.floor(sorted.length * 0.95)] ?? 0;
          const underPressure = p95 >= 14 || overB >= 3 || p50 >= 13;
          const phase = mode === 'recovery_stagger' && vidRecHold > 0 && !underPressure ? 'settle' : 'play';
          if (vidRecHold > 0) vidRecHold--;
          vb.observe(
            { phase, hidden: false, steps, p50, p95, overBudget: overB, backlog, gap: maxGap, clipActive: false, clipDropped: 0 },
            Math.min(1800, elapsed),
          );
        }
        bucketStart = clock;
        works.length = 0;
        overB = 0;
        maxGap = 0;
        steps = 0;
      }
    }
    return { missed, gameTier: gov.tier, gameChanges: gov.diagnostics().tierChanges, videoTier: vb.tier, videoChanges: vb.changes };
  };

  // No-media control: all three modes behave identically
  const nmGame = runDual('game_only', false, false);
  const nmInd = runDual('independent', false, false);
  const nmStag = runDual('recovery_stagger', false, false);
  assert.deepEqual(nmInd, nmGame);
  assert.deepEqual(nmStag, nmGame);

  // Annotated peer wait with idle CPU: neither controller degrades quality
  const pw = runDual('independent', true, true);
  assert.equal(pw.gameTier, 0);
  assert.equal(pw.gameChanges, 0);
  assert.equal(pw.videoTier, 0);
  assert.equal(pw.videoChanges, 0);

  // CPU-heavy camera load: independent & recovery_stagger both cut missed deadlines vs game_only
  // and recovery_stagger introduces zero deadline regression vs independent
  const go = runDual('game_only', true, false);
  const ind = runDual('independent', true, false);
  const stag = runDual('recovery_stagger', true, false);
  assert.ok(ind.missed < go.missed * 0.5, `expected video shedding to cut misses >50% (ind=${ind.missed} vs go=${go.missed})`);
  assert.ok(stag.missed <= ind.missed, `recovery stagger must not increase missed deadlines (stag=${stag.missed} vs ind=${ind.missed})`);
  assert.ok(stag.videoChanges <= ind.videoChanges, 'recovery stagger should not increase video transitions');
});
