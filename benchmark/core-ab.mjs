// Pure-CLI interleaved A/B benchmark & bit-exact parity harness for Long Couch 64 core.
// Usage: node benchmark/core-ab.mjs [baseline.wasm] [candidate.wasm] [--only=section] [--rounds=3]
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { cartridgeImage } from '../sunset/cartridge.mjs';

const args = process.argv.slice(2);
let only = null;
let rounds = 3;
const positional = [];
for (const a of args) {
  if (a.startsWith('--only=')) only = a.slice(7);
  else if (a.startsWith('--rounds=')) rounds = Math.max(1, Number(a.slice(9)));
  else positional.push(a);
}
const basePath = positional[0] ?? '/tmp/lc64-wC-base.wasm';
const candPath = positional[1] ?? 'dist/longcouch_64.wasm';

const baseBytes = readFileSync(basePath);
const candBytes = readFileSync(candPath);
const baseMod = new WebAssembly.Module(baseBytes);
const candMod = new WebAssembly.Module(candBytes);

const baseCore = new WebAssembly.Instance(baseMod).exports;
const candCore = new WebAssembly.Instance(candMod).exports;
// Keep a cached JIT table per core instance so TurboFan compiles each JIT module once.
const coreJitState = new WeakMap();
function getCore(which) {
  return which === 'A' ? baseCore : candCore;
}

// ---------------------------------------------------------------------------
// JIT attachment helpers (matching sdk/room/rust-n64-adapter.mts)
// ---------------------------------------------------------------------------
function makeJitHost(core, m, { enableCpuJit = true, enableRspJit = true, freshCache = false } = {}) {
  const table = core.__indirect_function_table;
  let state;
  if (freshCache) {
    state = { rspCache: new Map(), cpuCache: new Map() };
  } else {
    state = coreJitState.get(core);
    if (!state) {
      state = { rspCache: new Map(), cpuCache: new Map() };
      coreJitState.set(core, state);
    }
  }
  const { rspCache, cpuCache } = state;
  let cpuEmitRejects = 0;
  return {
    attach() {
      if (enableRspJit && table && core.oc_rsp_jit_pending_hash) {
        for (let tries = 0; tries < 8; tries++) {
          const hash = core.oc_rsp_jit_pending_hash(m);
          if (hash === 0n) break;
          let idx = rspCache.get(hash);
          if (idx === undefined) {
            const len = core.oc_rsp_jit_emit(m) >>> 0;
            if (len === 0) break;
            const ptr = core.oc_rsp_jit_buf_ptr(m) >>> 0;
            const bytes = new Uint8Array(core.memory.buffer, ptr, len).slice();
            const mod = new WebAssembly.Module(bytes);
            const inst = new WebAssembly.Instance(mod, {
              e: { m: core.memory, h: core.oc_rsp_jit_helper },
            });
            idx = table.grow(1);
            table.set(idx, inst.exports.run);
            rspCache.set(hash, idx);
          }
          core.oc_rsp_jit_attach(m, idx);
        }
      }
      if (enableCpuJit && table && core.oc_cpu_jit_pending_hash) {
        const hash = core.oc_cpu_jit_pending_hash(m);
        if (hash !== 0n) {
          let idx = cpuCache.get(hash);
          if (idx === undefined) {
            const len = core.oc_cpu_jit_emit(m) >>> 0;
            if (len === 0) {
              cpuEmitRejects++;
            } else {
              const ptr = core.oc_cpu_jit_buf_ptr(m) >>> 0;
              const bytes = new Uint8Array(core.memory.buffer, ptr, len).slice();
              const mod = new WebAssembly.Module(bytes);
              const inst = new WebAssembly.Instance(mod, {
                e: {
                  m: core.memory,
                  f: core.oc_cpu_jit_fpu,
                  d: core.oc_cpu_jit_muldiv,
                  s: core.oc_cpu_jit_store_slow,
                  x: core.oc_cpu_jit_misc,
                  r: core.oc_cpu_jit_rsp_refill,
                },
              });
              idx = table.grow(1);
              table.set(idx, inst.exports.run);
              cpuCache.set(hash, idx);
            }
          }
          if (idx !== undefined) core.oc_cpu_jit_attach(m, idx);
        }
      }
    },
    rspCount: () => rspCache.size,
    cpuCount: () => cpuCache.size,
    cpuEmitRejects: () => cpuEmitRejects,
  };
}

function loadCart(core, romBytes, ramMib = 4) {
  const ptr = core.oc_checkpoint_alloc_sized(romBytes.byteLength);
  assert(ptr !== 0, 'rom alloc failed');
  new Uint8Array(core.memory.buffer, ptr, romBytes.byteLength).set(romBytes);
  const m = core.oc_load_cart(ptr, romBytes.byteLength, ramMib);
  core.oc_checkpoint_free_sized(ptr, romBytes.byteLength);
  assert(m !== 0, 'oc_load_cart failed');
  return m;
}

function stepYieldingFrame(core, m, pad0, budget, foldIdle, jitHost) {
  jitHost?.attach();
  assert.equal(core.oc_rdp_begin_frame(m, pad0, budget, foldIdle ? 1 : 0), 0, 'oc_rdp_begin_frame failed');
  while (true) {
    const rc = core.oc_rdp_step_chunk(m);
    if (rc === 0) break;
    assert(rc >= 0, `oc_rdp_step_chunk faulted: rc=${rc} fault=${core.oc_fault(m, 0)}`);
    if (rc === 1) core.oc_rdp_queue_clear(m);
    else if (rc === 2) core.oc_rdp_sync_done(m, 0, 0, 0, 0);
  }
  jitHost?.attach();
  return core.oc_rdp_frame_steps(m);
}

function pct(arr, p) {
  const s = Float64Array.from(arr).sort();
  if (s.length === 0) return 0;
  const idx = Math.min(s.length - 1, Math.floor((s.length - 1) * p));
  return s[idx];
}

function median(arr) {
  return pct(arr, 0.5);
}

function fmtDelta(a, b, higherIsBetter = false) {
  if (a === 0) return 'n/a';
  const ratio = higherIsBetter ? (b - a) / a : (a - b) / a;
  const sign = ratio >= 0 ? '+' : '';
  return `${sign}${(ratio * 100).toFixed(2)}%`;
}

// ---------------------------------------------------------------------------
// MIPS & RSP mini-assembler for synthetic benchmarks
// ---------------------------------------------------------------------------
const R = {
  ZERO: 0, AT: 1, V0: 2, V1: 3, A0: 4, A1: 5, A2: 6, A3: 7,
  T0: 8, T1: 9, T2: 10, T3: 11, T4: 12, T5: 13, T6: 14, T7: 15,
  S0: 16, S1: 17, S2: 18, S3: 19, S4: 20, S5: 21, S6: 22, S7: 23,
  T8: 24, T9: 25, K0: 26, K1: 27, GP: 28, SP: 29, FP: 30, RA: 31,
};

const mips = {
  nop: () => 0,
  lui: (rt, imm) => ((15 << 26) | (rt << 16) | (imm & 0xffff)) >>> 0,
  ori: (rt, rs, imm) => ((13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0,
  andi: (rt, rs, imm) => ((12 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0,
  xori: (rt, rs, imm) => ((14 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0,
  addiu: (rt, rs, imm) => ((9 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0,
  daddiu: (rt, rs, imm) => ((25 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0,
  addu: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 33) >>> 0,
  subu: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 35) >>> 0,
  and: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 36) >>> 0,
  or: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 37) >>> 0,
  xor: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 38) >>> 0,
  slt: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 42) >>> 0,
  dadd: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 44) >>> 0,
  daddu: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 45) >>> 0,
  dsub: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 46) >>> 0,
  dsubu: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 47) >>> 0,
  sll: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0) >>> 0,
  srl: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 2) >>> 0,
  dsll: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 56) >>> 0,
  dsrl: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 58) >>> 0,
  mult: (rs, rt) => ((rs << 21) | (rt << 16) | 24) >>> 0,
  div: (rs, rt) => ((rs << 21) | (rt << 16) | 26) >>> 0,
  mflo: (rd) => ((rd << 11) | 18) >>> 0,
  mfhi: (rd) => ((rd << 11) | 16) >>> 0,
  lw: (rt, off, rs) => ((35 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sw: (rt, off, rs) => ((43 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  ld: (rt, off, rs) => ((55 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sd: (rt, off, rs) => ((63 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lwl: (rt, off, rs) => ((34 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lwr: (rt, off, rs) => ((38 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  swl: (rt, off, rs) => ((42 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  swr: (rt, off, rs) => ((46 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  beq: (rs, rt, off) => ((4 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  bne: (rs, rt, off) => ((5 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  j: (target) => ((2 << 26) | ((target >>> 2) & 0x03ff_ffff)) >>> 0,
  jal: (target) => ((3 << 26) | ((target >>> 2) & 0x03ff_ffff)) >>> 0,
  jr: (rs) => ((rs << 21) | 8) >>> 0,
  mfc0: (rt, rd) => ((16 << 26) | (0 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  mtc0: (rt, rd) => ((16 << 26) | (4 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  // COP1 (FPU)
  lwc1: (ft, off, rs) => ((49 << 26) | (rs << 21) | (ft << 16) | (off & 0xffff)) >>> 0,
  swc1: (ft, off, rs) => ((57 << 26) | (rs << 21) | (ft << 16) | (off & 0xffff)) >>> 0,
  mtc1: (rt, fs) => ((17 << 26) | (4 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  mfc1: (rt, fs) => ((17 << 26) | (0 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  add_s: (fd, fs, ft) => ((17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0) >>> 0,
  sub_s: (fd, fs, ft) => ((17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 1) >>> 0,
  mul_s: (fd, fs, ft) => ((17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 2) >>> 0,
  div_s: (fd, fs, ft) => ((17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 3) >>> 0,
  sqrt_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 4) >>> 0,
  cvt_s_w: (fd, fs) => ((17 << 26) | (20 << 21) | (fs << 11) | (fd << 6) | 32) >>> 0,
  cvt_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 36) >>> 0,
  trunc_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 13) >>> 0,
  c_lt_s: (fs, ft) => ((17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | 0x34) >>> 0,
  bc1t: (off) => ((17 << 26) | (8 << 21) | (1 << 16) | (off & 0xffff)) >>> 0,
  bc1f: (off) => ((17 << 26) | (8 << 21) | (0 << 16) | (off & 0xffff)) >>> 0,
  // RSP VU ops
  vop: (funct, e, vt, vs, vd) => ((0x12 << 26) | (1 << 25) | ((e & 15) << 21) | (vt << 16) | (vs << 11) | (vd << 6) | (funct & 63)) >>> 0,
  lwc2: (lop, vt, e, off, rs) => ((0x32 << 26) | (rs << 21) | (vt << 16) | (lop << 11) | ((e & 15) << 7) | (off & 0x7f)) >>> 0,
  swc2: (sop, vt, e, off, rs) => ((0x3A << 26) | (rs << 21) | (vt << 16) | (sop << 11) | ((e & 15) << 7) | (off & 0x7f)) >>> 0,
  mfc2: (rt, rd, e) => ((0x12 << 26) | (0 << 21) | (rt << 16) | (rd << 11) | ((e & 15) << 7)) >>> 0,
  mtc2: (rt, rd, e) => ((0x12 << 26) | (4 << 21) | (rt << 16) | (rd << 11) | ((e & 15) << 7)) >>> 0,
  cfc2: (rt, rd) => ((0x12 << 26) | (2 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  ctc2: (rt, rd) => ((0x12 << 26) | (6 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  break_: () => 13,
};

function makeCartRom(entryAddr, words, extras = []) {
  const buf = Buffer.alloc(4096 + (1 << 20));
  buf.writeUInt32BE(0x80371240, 0);
  buf.writeUInt32BE(entryAddr >>> 0, 8);
  for (let i = 0; i < words.length; i++) {
    buf.writeUInt32BE(words[i] >>> 0, 4096 + i * 4);
  }
  for (const [off, data] of extras) {
    data.copy(buf, 4096 + off);
  }
  return buf;
}

// Emit VI initialization so the cartridge finishes frames cleanly every 262 lines (~50k steps)
// OR configure VI_CTRL = 0x3002 (16-bit 320x240) so scanout triggers at V_CURRENT == 512.
function emitViSetup(code) {
  // Base 0xA440_0000 in T8 (same VI timing as sunset/four.c: ~230k steps/frame)
  code.push(mips.lui(R.T8, 0xA440));
  // VI_CTRL = 0x302 (16-bit RGBA5551)
  code.push(mips.ori(R.T9, R.ZERO, 0x302));
  code.push(mips.sw(R.T9, 0x00, R.T8));
  // VI_ORIGIN = 0x0010_0000
  code.push(mips.lui(R.T9, 0x0010));
  code.push(mips.sw(R.T9, 0x04, R.T8));
  // VI_WIDTH = 160
  code.push(mips.ori(R.T9, R.ZERO, 160));
  code.push(mips.sw(R.T9, 0x08, R.T8));
  // VI_V_INTR = 256
  code.push(mips.ori(R.T9, R.ZERO, 256));
  code.push(mips.sw(R.T9, 0x0C, R.T8));
  // VI_H_VIDEO = (128 << 16) | (128 + 160)
  code.push(mips.lui(R.T9, 128));
  code.push(mips.ori(R.T9, R.T9, 288));
  code.push(mips.sw(R.T9, 0x24, R.T8));
  // VI_V_VIDEO = (16 << 16) | (16 + 240)
  code.push(mips.lui(R.T9, 16));
  code.push(mips.ori(R.T9, R.T9, 256));
  code.push(mips.sw(R.T9, 0x28, R.T8));
  // VI_X_SCALE = VI_Y_SCALE = 1024
  code.push(mips.ori(R.T9, R.ZERO, 1024));
  code.push(mips.sw(R.T9, 0x30, R.T8));
  code.push(mips.sw(R.T9, 0x34, R.T8));
  // VI_H_SYNC = 1791, VI_V_SYNC = 259
  code.push(mips.ori(R.T9, R.ZERO, 1791));
  code.push(mips.sw(R.T9, 0x1C, R.T8));
  code.push(mips.ori(R.T9, R.ZERO, 259));
  code.push(mips.sw(R.T9, 0x18, R.T8));
}

// ===========================================================================
// 1. wasm-check throughput benchmarks
// ===========================================================================
function benchWasmCheck(which) {
  const core = getCore(which);
  const out = {};
  const pad = (f) => (f % 3 === 0 ? 0x80000000 : 0) | (((f * 37) & 255) << 8) | (((f % 11) - 5) & 255) | 0;
  for (const [name, make, count] of [
    ['demo', core.oc_new_demo, 100_000],
    ['arith', core.oc_new_arith, 40_000],
    ['timer', core.oc_new_timer, 60_000],
    ['video', core.oc_new_video, 800],
    ['controller', core.oc_new_controller, 800],
  ]) {
    const m = make();
    const scanout = name === 'video' || name === 'controller';
    const budget = scanout ? 40000 : 1000;
    const advance = (f) => {
      if (name === 'controller') assert.equal(core.oc_latch_four(m, pad(f), pad(f + 1), pad(f + 2), pad(f + 3)), 0);
      const n = core.oc_step_frame(m, pad(f), budget);
      assert(n > 0n);
      return n;
    };
    for (let f = 0; f < (scanout ? 100 : 1000); f++) advance(f);
    let steps = 0n;
    const t0 = performance.now();
    for (let f = 0; f < count; f++) steps += advance(f);
    const sec = (performance.now() - t0) / 1000;
    out[name] = { mips: Number(steps) / sec / 1e6, digest: core.oc_digest(m) };
    core.oc_free(m);
  }
  const m = core.oc_new_arith();
  const ptr = core.oc_checkpoint_alloc();
  const size = core.oc_checkpoint_size();
  const n = 400;
  let t0 = performance.now();
  for (let i = 0; i < n; i++) core.oc_write_checkpoint(m, ptr);
  const writeUs = ((performance.now() - t0) * 1000) / n;
  t0 = performance.now();
  for (let i = 0; i < n; i++) assert.equal(core.oc_restore_checkpoint(m, ptr, size), 0);
  const restoreUs = ((performance.now() - t0) * 1000) / n;
  out.cp_write_us = writeUs;
  out.cp_restore_us = restoreUs;
  out.cp_digest = core.oc_digest(m);
  core.oc_checkpoint_free(ptr);
  core.oc_free(m);
  return out;
}

// ===========================================================================
// 2. 4-player sunset/out/four.elf rollback benchmark
// ===========================================================================
const fourRom = cartridgeImage(readFileSync('sunset/out/four.elf'));

function benchFourPlayer(which, { yielding = true, ticks = 120 } = {}) {
  const core = getCore(which);
  const m = loadCart(core, fourRom, 4);
  const jit = makeJitHost(core, m);
  core.oc_set_skip_vi?.(m, 1);

  const ring = new Array(5).fill(0);
  let lastSnap = 0;
  const stepUs = [];
  const saveUs = [];
  const restoreUs = [];
  const recoveryUs = [];

  const padWord = (slot, t, wrong) => {
    const steer = wrong ? -60 : ((t + slot * 17) % 120) - 60;
    const btn = (t >= 1 && t < 3) || (t >= 6) ? 0x8000 : 0;
    return ((btn << 16) | ((steer & 0xff) << 8)) >>> 0;
  };
  const stepOne = (t, wrong) => {
    const w0 = padWord(0, t, wrong);
    const w1 = padWord(1, t, wrong);
    const w2 = padWord(2, t, wrong);
    const w3 = padWord(3, t, wrong);
    assert.equal(core.oc_latch_four(m, w0, w1, w2, w3), 0);
    if (yielding) {
      return stepYieldingFrame(core, m, w0, 2_000_000, true, jit);
    } else {
      jit.attach();
      const s = core.oc_step_frame_fast(m, w0, 2_000_000);
      assert(s > 0n);
      jit.attach();
      return s;
    }
  };
  let totalSteps = 0n;
  const saveAt = (t) => {
    const slot = t % 5;
    if (ring[slot]) core.oc_free_pages(ring[slot]);
    const t0 = performance.now();
    const snap = core.oc_save_pages(m, lastSnap);
    const dt = (performance.now() - t0) * 1000;
    ring[slot] = snap;
    lastSnap = snap;
    return dt;
  };

  for (let t = 0; t < ticks; t++) {
    if (t >= 12 && t % 12 === 0) {
      saveAt(t);
      for (let i = t; i < t + 4; i++) {
        if (i !== t) saveAt(i);
        totalSteps += stepOne(i, true);
      }
      const r0 = performance.now();
      assert.equal(core.oc_restore_pages(m, ring[t % 5]), 0);
      const rDt = (performance.now() - r0) * 1000;
      restoreUs.push(rDt);
      lastSnap = ring[t % 5];
      // Measure full 4-tick recovery (restore + 4 replay steps)
      const rec0 = performance.now();
      for (let i = t; i < t + 4; i++) {
        if (i !== t) saveAt(i);
        totalSteps += stepOne(i, false);
      }
      recoveryUs.push(rDt + (performance.now() - rec0) * 1000);
      // Now rewind back to t so the outer loop steps t..t+3 normally (or skip ahead by 3)
      t += 3;
      continue;
    }
    const sDt = saveAt(t);
    if (t >= 12) saveUs.push(sDt);
    const t0 = performance.now();
    totalSteps += stepOne(t, false);
    const dt = (performance.now() - t0) * 1000;
    if (t >= 12) stepUs.push(dt);
  }

  const ramPtr = core.oc_ram_ptr(m) >>> 0;
  const ramLen = core.oc_ram_bytes(m) >>> 0;
  const ramCopy = new Uint8Array(core.memory.buffer, ramPtr, ramLen).slice();
  const digest = core.oc_digest(m);
  const syncDigest = core.oc_sync_digest(m);
  const jitSteps = core.oc_cpu_jit_diag(m, 2);
  const interpSteps = totalSteps >= jitSteps ? totalSteps - jitSteps : 0n;
  const jitBlocks = core.oc_cpu_jit_diag(m, 5);
  for (const s of ring) if (s) core.oc_free_pages(s);
  core.oc_free(m);
  return {
    stepP50: pct(stepUs, 0.5),
    stepP95: pct(stepUs, 0.95),
    saveP50: pct(saveUs, 0.5),
    saveP95: pct(saveUs, 0.95),
    restoreP50: pct(restoreUs, 0.5),
    restoreP95: pct(restoreUs, 0.95),
    recP50: pct(recoveryUs, 0.5),
    recP95: pct(recoveryUs, 0.95),
    digest,
    syncDigest,
    ramCopy,
    jitSteps,
    interpSteps,
    jitBlocks,
  };
}

// ===========================================================================
// 3. Synthetic VR4300 JIT hot-loop benchmarks
// ===========================================================================
function buildVr4300IntMemRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  // Base array at 0x8002_0000 (1024 words = 4 KiB)
  c.push(mips.lui(R.S0, 0x8002));
  c.push(mips.ori(R.S1, R.ZERO, 0x1234));
  c.push(mips.ori(R.S2, R.ZERO, 7));
  c.push(mips.ori(R.S3, R.ZERO, 0x5678));
  const outer = c.length;
  // Inner loop: 256 iterations doing loads, stores, 64-bit ops, mult/div, branches
  c.push(mips.ori(R.T0, R.ZERO, 256));
  c.push(mips.or(R.T1, R.S0, R.ZERO));
  const inner = c.length;
  c.push(mips.lw(R.T2, 0, R.T1));
  c.push(mips.addu(R.T2, R.T2, R.S1));
  c.push(mips.xor(R.T2, R.T2, R.T0));
  c.push(mips.mult(R.T2, R.S2));
  c.push(mips.mflo(R.T3));
  c.push(mips.daddu(R.S3, R.S3, R.T3));
  c.push(mips.dsll(R.T4, R.S3, 3));
  c.push(mips.dsubu(R.S3, R.T4, R.T3));
  c.push(mips.sw(R.T3, 0, R.T1));
  c.push(mips.sd(R.S3, 0x1000, R.T1));
  c.push(mips.ld(R.T5, 0x1000, R.T1));
  c.push(mips.addu(R.S1, R.S1, R.T5));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 8)); // delay slot
  // Repeat outer forever (budget/VI scanout stops frame)
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

function buildVr4300FpuRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  // Enable COP1 (CU1 | FR = 0x2400_0000)
  c.push(mips.lui(R.T0, 0x2400));
  c.push(mips.mtc0(R.T0, 12));
  // Init float constants in FPRs via RAM / MTC1+CVT.S.W
  c.push(mips.ori(R.T0, R.ZERO, 3));
  c.push(mips.mtc1(R.T0, 2)); // f2 = int 3
  c.push(mips.cvt_s_w(2, 2)); // f2 = 3.0f
  c.push(mips.ori(R.T0, R.ZERO, 5));
  c.push(mips.mtc1(R.T0, 4));
  c.push(mips.cvt_s_w(4, 4)); // f4 = 5.0f
  c.push(mips.ori(R.T0, R.ZERO, 7));
  c.push(mips.mtc1(R.T0, 6));
  c.push(mips.cvt_s_w(6, 6)); // f6 = 7.0f
  c.push(mips.div_s(8, 2, 4)); // f8 = 0.6f
  c.push(mips.lui(R.S0, 0x8002));
  const outer = c.length;
  c.push(mips.ori(R.T0, R.ZERO, 256));
  c.push(mips.or(R.T1, R.S0, R.ZERO));
  const inner = c.length;
  c.push(mips.mul_s(10, 2, 8));
  c.push(mips.add_s(10, 10, 4));
  c.push(mips.sub_s(12, 10, 6));
  c.push(mips.div_s(14, 12, 4));
  c.push(mips.mul_s(2, 14, 8));
  c.push(mips.add_s(2, 2, 4));
  c.push(mips.trunc_w_s(16, 2));
  c.push(mips.mfc1(R.T2, 16));
  c.push(mips.cvt_s_w(18, 16));
  c.push(mips.c_lt_s(2, 6));
  c.push(mips.bc1t(1));
  c.push(mips.swc1(18, 0, R.T1));
  c.push(mips.sub_s(2, 2, 4));
  c.push(mips.sw(R.T2, 4, R.T1));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 8));
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

function buildVr4300BailCallRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  c.push(mips.lui(R.S0, 0x8002));
  c.push(mips.ori(R.S1, R.ZERO, 19));
  c.push(mips.ori(R.S2, R.ZERO, 37));
  const jumpOver = c.length;
  c.push(mips.j(0)); // patched below
  c.push(mips.nop());
  // Helper function: mixes DADD/DSUB (tags 50/51!) and returns via JR $ra
  const helperIdx = c.length;
  const helperAddr = ENTRY + helperIdx * 4;
  c.push(mips.dadd(R.V0, R.A0, R.A1));
  c.push(mips.dsub(R.V0, R.V0, R.S1));
  c.push(mips.xor(R.V0, R.V0, R.A0));
  c.push(mips.jr(R.RA));
  c.push(mips.addiu(R.V0, R.V0, 1));
  const mainIdx = c.length;
  c[jumpOver] = mips.j(ENTRY + mainIdx * 4);

  const outer = c.length;
  c.push(mips.ori(R.T0, R.ZERO, 200));
  c.push(mips.or(R.T1, R.S0, R.ZERO));
  const inner = c.length;
  c.push(mips.lwl(R.A0, 1, R.T1));
  c.push(mips.lwr(R.A0, 4, R.T1));
  c.push(mips.dadd(R.A1, R.S2, R.T0));
  c.push(mips.jal(helperAddr));
  c.push(mips.addu(R.A0, R.A0, R.S1));
  c.push(mips.swl(R.V0, 1, R.T1));
  c.push(mips.swr(R.V0, 4, R.T1));
  c.push(mips.dsub(R.S2, R.S2, R.S1));
  c.push(mips.addu(R.S2, R.S2, R.V0));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 8));
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

const VR4300_ROMS = {
  vr4300_int_mem: buildVr4300IntMemRom(),
  vr4300_fpu: buildVr4300FpuRom(),
  vr4300_bail_call: buildVr4300BailCallRom(),
};

function benchVr4300(which, name, { enableCpuJit = true, frames = 40 } = {}) {
  const core = getCore(which);
  const m = loadCart(core, VR4300_ROMS[name], 4);
  const jit = makeJitHost(core, m, { enableCpuJit, enableRspJit: false });
  core.oc_set_skip_vi?.(m, 1);
  // Warmup frames (first 8 frames cover PROFILE_FRAMES=6 + attach + V8 TurboFan tier-up)
  const warmup = 16;
  for (let f = 0; f < warmup; f++) {
    stepYieldingFrame(core, m, 0, 500_000, false, jit);
  }
  let steps = 0n;
  const t0 = performance.now();
  for (let f = 0; f < frames; f++) {
    steps += stepYieldingFrame(core, m, 0, 500_000, false, jit);
  }
  const ms = performance.now() - t0;
  const digest = core.oc_digest(m);
  const syncDigest = core.oc_sync_digest(m);
  const diag = {
    hits: core.oc_cpu_jit_diag(m, 0),
    misses: core.oc_cpu_jit_diag(m, 1),
    jitSteps: core.oc_cpu_jit_diag(m, 2),
    interpSteps: core.oc_cpu_jit_diag(m, 3),
    blocks: core.oc_cpu_jit_diag(m, 5),
    recompiles: core.oc_cpu_jit_diag(m, 6),
    exits: Array.from({ length: 8 }, (_, i) => Number(core.oc_cpu_jit_diag(m, 7 + i))),
  };
  core.oc_free(m);
  return { ms, mips: Number(steps) / (ms / 1000) / 1e6, steps, digest, syncDigest, diag };
}

// ===========================================================================
// 4. Synthetic RSP JIT microcode benchmarks
// ===========================================================================
function buildRspCartRom(rspWords, dmemSeedBytes) {
  const ENTRY = 0x8000_0400;
  const RSP_OFF = 0x2000; // RDRAM 0x0000_2400
  const DMEM_OFF = 0x3000; // RDRAM 0x0000_3400
  const rspBuf = Buffer.alloc(4096);
  for (let i = 0; i < rspWords.length; i++) rspBuf.writeUInt32BE(rspWords[i] >>> 0, i * 4);
  const dmemBuf = Buffer.alloc(4096);
  dmemSeedBytes.copy(dmemBuf, 0, 0, Math.min(4096, dmemSeedBytes.length));

  const c = [];
  emitViSetup(c);
  // DMA IMEM (4096B) and DMEM (4096B)
  c.push(mips.lui(R.S0, 0xA404)); // SP_BASE
  c.push(mips.lui(R.S1, 0xA408)); // SP_PC
  // Copy IMEM
  c.push(mips.ori(R.T0, R.ZERO, 0x1000));
  c.push(mips.sw(R.T0, 0x00, R.S0));
  c.push(mips.ori(R.T0, R.ZERO, 0x0400 + RSP_OFF));
  c.push(mips.sw(R.T0, 0x04, R.S0));
  c.push(mips.ori(R.T0, R.ZERO, 4095));
  c.push(mips.sw(R.T0, 0x08, R.S0));
  const wait1 = c.length;
  c.push(mips.lw(R.T1, 0x10, R.S0));
  c.push(mips.andi(R.T1, R.T1, 0x000C)); // DMA_BUSY | DMA_FULL
  c.push(mips.bne(R.T1, R.ZERO, wait1 - c.length - 1));
  c.push(mips.nop());
  // Copy DMEM
  c.push(mips.sw(R.ZERO, 0x00, R.S0));
  c.push(mips.ori(R.T0, R.ZERO, 0x0400 + DMEM_OFF));
  c.push(mips.sw(R.T0, 0x04, R.S0));
  c.push(mips.ori(R.T0, R.ZERO, 4095));
  c.push(mips.sw(R.T0, 0x08, R.S0));
  const wait2 = c.length;
  c.push(mips.lw(R.T1, 0x10, R.S0));
  c.push(mips.andi(R.T1, R.T1, 0x000C));
  c.push(mips.bne(R.T1, R.ZERO, wait2 - c.length - 1));
  c.push(mips.nop());

  // Main loop: start RSP at PC=0, wait for halt, repeat!
  const loop = c.length;
  c.push(mips.sw(R.ZERO, 0x00, R.S1)); // SP_PC = 0
  c.push(mips.ori(R.T0, R.ZERO, 0x0005)); // CLR_HALT | CLR_BROKE
  c.push(mips.sw(R.T0, 0x10, R.S0));
  const waitHalt = c.length;
  c.push(mips.lw(R.T1, 0x10, R.S0));
  c.push(mips.andi(R.T1, R.T1, 1)); // HALT
  c.push(mips.beq(R.T1, R.ZERO, waitHalt - c.length - 1));
  c.push(mips.nop());
  c.push(mips.j(ENTRY + loop * 4));
  c.push(mips.nop());

  return makeCartRom(ENTRY, c, [
    [RSP_OFF, rspBuf],
    [DMEM_OFF, dmemBuf],
  ]);
}

function makeDmemSeed() {
  const b = Buffer.alloc(4096);
  let x = 0x12345678;
  for (let i = 0; i < 4096; i += 4) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    b.writeUInt32BE(x, i);
  }
  return b;
}

function buildRspVecMacWords() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0000)); // base ptr
  r.push(mips.ori(R.T1, R.ZERO, 128)); // iterations
  r.push(mips.lwc2(4, 1, 0, 0, R.T0)); // LQV v1, 0($t0)
  r.push(mips.lwc2(4, 2, 0, 1, R.T0)); // LQV v2, 16($t0)
  r.push(mips.lwc2(4, 3, 0, 2, R.T0)); // LQV v3, 32($t0)
  r.push(mips.lwc2(4, 4, 0, 3, R.T0)); // LQV v4, 48($t0)
  const loop = r.length;
  r.push(mips.lwc2(4, 5, 0, 4, R.T0)); // LQV v5
  r.push(mips.vop(0x00, 0, 2, 1, 6)); // VMULF v6, v1, v2
  r.push(mips.vop(0x08, 0, 3, 4, 6)); // VMACF v6, v4, v3
  r.push(mips.vop(0x04, 8, 5, 6, 7)); // VMUDN v7, v6, v5[0]
  r.push(mips.vop(0x0C, 0, 1, 7, 8)); // VMADN v8, v7, v1
  r.push(mips.vop(0x10, 0, 8, 6, 9)); // VADD v9, v6, v8
  r.push(mips.vop(0x11, 0, 5, 9, 10)); // VSUB v10, v9, v5
  r.push(mips.vop(0x20, 0, 10, 9, 11)); // VLT v11, v9, v10
  r.push(mips.vop(0x23, 0, 11, 8, 12)); // VGE v12, v8, v11
  r.push(mips.vop(0x24, 0, 12, 10, 13)); // VCL v13, v10, v12
  r.push(mips.vop(0x25, 0, 13, 11, 14)); // VCH v14, v11, v13
  r.push(mips.vop(0x30, 8, 14, 0, 15)); // VRCP v15[0], v14[0]
  r.push(mips.vop(0x34, 9, 14, 0, 16)); // VRSQ v16[0], v14[1]
  r.push(mips.vop(0x33, 8, 15, 0, 1)); // VMOV v1[0], v15[0]
  r.push(mips.swc2(4, 14, 0, 4, R.T0)); // SQV v14
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x03FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.vop(0x14, 0, 14, 2, 2)); // delay: VADDC v2, v2, v14
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

function buildRspHelpersWords() {
  // Specifically hammers remaining call_helper paths in rsp_jit.rs:
  // LTV/STV (lop/sop=11), LHV (8), LFV/SFV (9), LQV/SQV with e!=0, LPV/LUV/SPV/SUV with e!=0,
  // LDV/SDV/LLV/SLV/LSV/SSV with odd e, VCL/VCH/VCR with nonzero vco, wrapping LW/SW!
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0040)); // aligned base
  r.push(mips.ori(R.T2, R.ZERO, 0x0FFE)); // wrap base
  r.push(mips.ori(R.T3, R.ZERO, 0x0055)); // nonzero vco pattern
  r.push(mips.ori(R.T1, R.ZERO, 96));
  const loop = r.length;
  // LTV / STV (transpose load/store — currently call_helper!)
  r.push(mips.lwc2(11, 8, 0, 0, R.T0)); // LTV v8..v15, e=0
  r.push(mips.lwc2(11, 8, 2, 1, R.T0)); // LTV v8..v15, e=2
  r.push(mips.swc2(11, 8, 0, 2, R.T0)); // STV v8..v15, e=0
  // LHV (lop=8), LFV (lop=9), SFV (sop=9) — currently call_helper!
  r.push(mips.lwc2(8, 16, 0, 0, R.T0)); // LHV v16, 0($t0)
  r.push(mips.lwc2(9, 17, 0, 1, R.T0)); // LFV v17, 16($t0)
  r.push(mips.swc2(9, 17, 0, 3, R.T0)); // SFV v17, 48($t0)
  // LQV/SQV with e != 0, LPV/LUV/SPV/SUV with e != 0
  r.push(mips.lwc2(4, 18, 4, 0, R.T0)); // LQV v18[4], 0($t0)
  r.push(mips.swc2(4, 18, 4, 4, R.T0)); // SQV v18[4], 64($t0)
  r.push(mips.lwc2(6, 19, 2, 0, R.T0)); // LPV v19[2], 0($t0)
  r.push(mips.lwc2(7, 20, 2, 0, R.T0)); // LUV v20[2], 0($t0)
  r.push(mips.swc2(6, 19, 2, 5, R.T0)); // SPV v19[2], 40($t0)
  r.push(mips.swc2(7, 20, 2, 6, R.T0)); // SUV v20[2], 48($t0)
  // Odd-e LDV/SDV/LLV/SLV/LSV/SSV
  r.push(mips.lwc2(3, 21, 1, 0, R.T0)); // LDV v21[1]
  r.push(mips.swc2(3, 21, 1, 1, R.T0)); // SDV v21[1]
  r.push(mips.lwc2(2, 22, 3, 0, R.T0)); // LLV v22[3]
  r.push(mips.swc2(2, 22, 3, 1, R.T0)); // SLV v22[3]
  r.push(mips.lwc2(1, 23, 5, 0, R.T0)); // LSV v23[5]
  r.push(mips.swc2(1, 23, 5, 1, R.T0)); // SSV v23[5]
  // VCL with nonzero VCO (hits call_helper in VCL!)
  r.push(mips.ctc2(R.T3, 0)); // VCO = 0x55
  r.push(mips.vop(0x24, 0, 17, 16, 24)); // VCL v24, v16, v17 (with vco != 0!)
  // Wrapping LW/SW across DMEM 4096 boundary
  r.push(mips.lw(R.T4, 0, R.T2));
  r.push(mips.addiu(R.T4, R.T4, 1));
  r.push(mips.sw(R.T4, 0, R.T2));
  // Advance pointer and loop
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x01FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.vop(0x10, 0, 24, 16, 16));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

const dmemSeed = makeDmemSeed();
const RSP_ROMS = {
  rsp_vec_mac: buildRspCartRom(buildRspVecMacWords(), dmemSeed),
  rsp_helpers: buildRspCartRom(buildRspHelpersWords(), dmemSeed),
};

function benchRsp(which, name, { enableRspJit = true, frames = 30 } = {}) {
  const core = getCore(which);
  const m = loadCart(core, RSP_ROMS[name], 4);
  const jit = makeJitHost(core, m, { enableCpuJit: false, enableRspJit });
  core.oc_set_skip_vi?.(m, 1);
  // Warmup
  for (let f = 0; f < 8; f++) {
    stepYieldingFrame(core, m, 0, 400_000, true, jit);
  }
  let rspSteps = 0n;
  const t0 = performance.now();
  for (let f = 0; f < frames; f++) {
    stepYieldingFrame(core, m, 0, 400_000, true, jit);
    rspSteps += core.oc_profile_stat(m, 2);
  }
  const ms = performance.now() - t0;
  const digest = core.oc_digest(m);
  const syncDigest = core.oc_sync_digest(m);
  core.oc_free(m);
  return { ms, rspSteps, mips: Number(rspSteps) / (ms / 1000) / 1e6, digest, syncDigest, mods: jit.rspCount() };
}

// ===========================================================================
// 5. Heavy dirty-page rollback + sync_digest + V14 checkpoint benchmarks
// ===========================================================================
function benchPagesAndCheckpoints(which) {
  const core = getCore(which);
  const m = loadCart(core, fourRom, 4);
  core.oc_set_skip_vi?.(m, 1);
  // Step a few frames so machine has realistic non-zero RAM, RDP, RSP, TLB state
  for (let f = 0; f < 8; f++) {
    assert.equal(core.oc_latch_four(m, 0x8000_0000, 0, 0, 0), 0);
    assert(core.oc_step_frame_fast(m, 0x8000_0000, 2_000_000) > 0n);
  }

  const dirtyPages = (count, seed) => {
    // Use oc_patch_ram (physical RDRAM offset) to mark exact `count` 4 KiB pages dirty cleanly!
    for (let i = 0; i < count; i++) {
      const addr = 0x0004_0000 + i * 4096 + ((seed * 17 + i * 31) & 0xFFE);
      assert.equal(core.oc_patch_ram(m, addr >>> 0, 2, (seed + i * 13) & 0xffff), 1);
    }
  };

  const results = {};
  const baseSnap = core.oc_save_pages(m, 0);

  for (const nPages of [64, 256, 768]) {
    const iters = nPages >= 512 ? 30 : 80;
    const saveArr = [];
    const restoreArr = [];
    const syncDirtyArr = [];
    for (let it = 0; it < iters; it++) {
      // Restore base cleanly first (excluded from save timing)
      assert.equal(core.oc_restore_pages(m, baseSnap), 0);
      dirtyPages(nPages, it + 1);

      let t0 = performance.now();
      const s = core.oc_save_pages(m, baseSnap);
      saveArr.push((performance.now() - t0) * 1000);

      t0 = performance.now();
      const h = core.oc_sync_digest(m);
      syncDirtyArr.push((performance.now() - t0) * 1000);
      if (it === 0) results[`sync_h_${nPages}`] = h;

      // Dirty 16 more pages and delta-restore back to baseSnap (via history chain!)
      dirtyPages(16, it + 999);
      t0 = performance.now();
      assert.equal(core.oc_restore_pages(m, baseSnap), 0);
      restoreArr.push((performance.now() - t0) * 1000);

      core.oc_free_pages(s);
    }
    results[`save_${nPages}_us`] = median(saveArr);
    results[`restore_${nPages}_us`] = median(restoreArr);
    results[`sync_dirty_${nPages}_us`] = median(syncDirtyArr);
  }

  // Non-delta restore (chain broken by 17 intermediate saves? Or unrelated snapshot)
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    const fullSnap = core.oc_save_pages(m, 0); // epoch != baseSnap
    const arr = [];
    for (let it = 0; it < 40; it++) {
      // Alternate restoring baseSnap and fullSnap -> forces non-contiguous full restore
      const t0 = performance.now();
      assert.equal(core.oc_restore_pages(m, it & 1 ? baseSnap : fullSnap), 0);
      arr.push((performance.now() - t0) * 1000);
    }
    results.restore_full_us = median(arr);
    core.oc_free_pages(fullSnap);
  }

  // Clean cached sync_digest
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    core.oc_sync_digest(m); // warm cache
    const arr = [];
    for (let it = 0; it < 200; it++) {
      const t0 = performance.now();
      results.sync_clean_h = core.oc_sync_digest(m);
      arr.push((performance.now() - t0) * 1000);
    }
    results.sync_clean_us = median(arr);
  }

  // Full V14 4 MiB cartridge checkpoint write & restore
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    dirtyPages(128, 42);
    const cpSize = core.oc_machine_checkpoint_size(m) >>> 0;
    const cpPtr = core.oc_checkpoint_alloc_sized(cpSize);
    assert(cpPtr !== 0);
    const wArr = [];
    const rArr = [];
    for (let it = 0; it < 20; it++) {
      let t0 = performance.now();
      assert.equal(core.oc_write_checkpoint_sized(m, cpPtr, cpSize), 0);
      wArr.push((performance.now() - t0) * 1000);
      t0 = performance.now();
      assert.equal(core.oc_restore_checkpoint_sized(m, cpPtr, cpSize), 0);
      rArr.push((performance.now() - t0) * 1000);
    }
    results.v14_cp_write_us = median(wArr);
    results.v14_cp_restore_us = median(rArr);
    results.v14_digest = core.oc_digest(m);
    results.v14_sync = core.oc_sync_digest(m);
    core.oc_checkpoint_free_sized(cpPtr, cpSize);
  }

  core.oc_free_pages(baseSnap);
  core.oc_free(m);
  return results;
}

// ===========================================================================
// 6. Software RDP raster/texture spans benchmark (via RdpWorker)
// ===========================================================================
function rdpCmd(op, hi24, lo32) {
  return (BigInt((op << 24) | (hi24 & 0x00ff_ffff)) << 32n) | BigInt(lo32 >>> 0);
}

function rdpSetColorImage(fmt, size, width, addr) {
  return rdpCmd(0x3F, (fmt << 21) | (size << 19) | ((width - 1) & 0x3ff), addr);
}
function rdpSetZImage(addr) {
  return rdpCmd(0x3E, 0, addr);
}
function rdpSetTexImage(fmt, size, width, addr) {
  return rdpCmd(0x3D, (fmt << 21) | (size << 19) | ((width - 1) & 0x3ff), addr);
}
function rdpSetScissor(xl, yl, xh, yh) {
  return rdpCmd(0x2D, ((xl * 4) << 12) | (yl * 4), ((xh * 4) << 12) | (yh * 4));
}
function rdpSetOtherModes(hi, lo) {
  return rdpCmd(0x2F, hi, lo);
}
function rdpSetCombine(hi, lo) {
  return rdpCmd(0x3C, hi, lo);
}
function rdpSetFillColor(c) {
  return rdpCmd(0x37, 0, c);
}
function rdpFillRect(xl, yl, xh, yh) {
  return rdpCmd(0x36, ((xh * 4) << 12) | (yh * 4), ((xl * 4) << 12) | (yl * 4));
}
function rdpSetTile(fmt, size, line, tmem, tile, pal, cmT, maskT, shiftT, cmS, maskS, shiftS) {
  const hi = (fmt << 21) | (size << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
  const lo =
    ((tile & 7) << 24) |
    ((pal & 15) << 20) |
    ((cmT & 3) << 18) |
    ((maskT & 15) << 14) |
    ((shiftT & 15) << 10) |
    ((cmS & 3) << 8) |
    ((maskS & 15) << 4) |
    (shiftS & 15);
  return rdpCmd(0x35, hi, lo);
}
function rdpSetTileSize(tile, uls, ult, lrs, lrt) {
  return rdpCmd(0x32, ((uls & 0xfff) << 12) | (ult & 0xfff), ((tile & 7) << 24) | ((lrs & 0xfff) << 12) | (lrt & 0xfff));
}
function rdpLoadTile(tile, uls, ult, lrs, lrt) {
  return rdpCmd(0x34, ((uls & 0xfff) << 12) | (ult & 0xfff), ((tile & 7) << 24) | ((lrs & 0xfff) << 12) | (lrt & 0xfff));
}
function rdpLoadTlut(tile, count) {
  return rdpCmd(0x30, 0, ((tile & 7) << 24) | ((((count - 1) << 2) & 0xfff) << 12));
}
function rdpTexRect(tile, xl, yl, xh, yh, s, t, dsdx, dtdy) {
  const w0 = rdpCmd(0x24, ((xh * 4) << 12) | (yh * 4), ((tile & 7) << 24) | ((xl * 4) << 12) | (yl * 4));
  const w1 = (BigInt(((s & 0xffff) << 16) | (t & 0xffff)) << 32n) | BigInt((((dsdx & 0xffff) << 16) | (dtdy & 0xffff)) >>> 0);
  return [w0, w1];
}

// Non-axis-aligned shaded+textured+Z triangle (22 words: op 0x0F)
function rdpShadeTexZTri(tile, yH, yM, yL, xH, xM, xL, dxH, dxM, dxL, dsdx, dsde, dtdx, dtde) {
  const toFixed = (v) => (v | 0) >>> 0;
  const pack2 = (a, b) => (BigInt(a >>> 0) << 32n) | BigInt(b >>> 0);
  const w = [];
  // Edge (4 words): lft=1 (bit 23)
  w.push(rdpCmd(0x0F, (1 << 23) | (tile << 16) | ((yL * 4) & 0x3fff), (((yM * 4) & 0x3fff) << 16) | ((yH * 4) & 0x3fff)));
  w.push(pack2(toFixed(xL * 65536), toFixed(dxL * 65536)));
  w.push(pack2(toFixed(xH * 65536), toFixed(dxH * 65536)));
  w.push(pack2(toFixed(xM * 65536), toFixed(dxM * 65536)));
  // Shade (8 words): R=200, G=160, B=120, A=220 with slight gradients
  w.push(pack2((200 << 16) | 160, (120 << 16) | 220));
  w.push(pack2((0 << 16) | 0, (0 << 16) | 0));
  w.push(pack2(0, 0));
  w.push(pack2(0, 0));
  w.push(pack2(0, 0));
  w.push(pack2(0, 0));
  w.push(pack2(0, 0));
  w.push(pack2(0, 0));
  // Texture (8 words): S, T, W=0x7FFF, 0 + dS/dX, dT/dX, dW/dX, dS/dE, dT/dE, dW/dE, dS/dY, dT/dY
  const sInt = (x) => (x >> 16) & 0xffff;
  const sFrac = (x) => x & 0xffff;
  w.push(pack2((0 << 16) | 0, (0x7fff << 16) | 0));
  w.push(pack2((sInt(dsdx) << 16) | sInt(dtdx), 0));
  w.push(pack2(0, 0));
  w.push(pack2((sFrac(dsdx) << 16) | sFrac(dtdx), 0));
  w.push(pack2((sInt(dsde) << 16) | sInt(dtde), 0));
  w.push(pack2((sInt(dsde) << 16) | sInt(dtde), 0));
  w.push(pack2((sFrac(dsde) << 16) | sFrac(dtde), 0));
  w.push(pack2((sFrac(dsde) << 16) | sFrac(dtde), 0));
  // Z (2 words)
  w.push(pack2(0x1000_0000, 0x0001_0000));
  w.push(pack2(0x0000_8000, 0x0000_8000));
  return w;
}

function buildRdpScene(kind) {
  const FB_ADDR = 0x0010_0000;
  const Z_ADDR = 0x0014_0000;
  const TEX_ADDR = 0x0020_0000;
  const PAL_ADDR = 0x0024_0000;
  const cmds = [];
  cmds.push(rdpSetScissor(0, 0, 320, 240));
  cmds.push(rdpSetZImage(Z_ADDR));
  // Clear Z-buffer
  cmds.push(rdpSetColorImage(0, 2, 320, Z_ADDR));
  cmds.push(rdpSetOtherModes(0x0030_0000, 0)); // FILL
  cmds.push(rdpSetFillColor(0xFFFC_FFFC));
  cmds.push(rdpFillRect(0, 0, 319, 239));
  // Clear Color buffer
  cmds.push(rdpSetColorImage(0, 2, 320, FB_ADDR));
  cmds.push(rdpSetFillColor(0x1234_1234));
  cmds.push(rdpFillRect(0, 0, 319, 239));

  // Combine modes (1-cycle uses cycle-1 fields: a1,b1,c1,d1 / aa1,ab1,ac1,ad1):
  // G_CC_MODULATERGB: (TEXEL0 - 0) * SHADE + 0, alpha = TEXEL0
  const combTexShade = rdpSetCombine(0x0012_7e24, 0xffff_f3f9);
  // G_CC_DECALRGBA: (0 - 0) * 0 + TEXEL0, alpha = TEXEL0
  const combTexOnly = rdpSetCombine(0x00ff_ffff, 0xfffc_f279);
  // G_CC_SHADE: (0 - 0) * 0 + SHADE, alpha = SHADE
  const combShadeOnly = rdpSetCombine(0x00ff_ffff, 0xfffe_793c);
  // OtherModes: 1-cycle (0), sample_type=bilerp (bit 13=1), bi_lerp0=1 (bit 11), persp=0
  const om1Bilerp = 0x0000_2800; // sample_quad + bilerp0
  const om1BilerpTlut = 0x0000_A800; // + en_tlut (bit 15)
  const om1Point = 0x0000_0800;
  const omOpaqueNoZ = 0x0040_0000; // m0=[0,0,1,0], no force_bl, no z -> FastKernel::TexOnly / TexShadeZ
  const omZBlend = 0x0050_4270; // z_cmp (0x10) | z_upd (0x20) | image_read | force_bl | opaque surf

  if (kind === 'rdp_rgba16_bilerp') {
    cmds.push(rdpSetTexImage(0, 2, 32, TEX_ADDR));
    cmds.push(rdpSetTile(0, 2, 8, 0, 0, 0, 0, 5, 0, 0, 5, 0));
    cmds.push(rdpLoadTile(0, 0, 0, 31 << 2, 31 << 2));
    cmds.push(rdpSetTileSize(0, 0, 0, 31 << 2, 31 << 2));
    cmds.push(rdpSetOtherModes(om1Bilerp, omOpaqueNoZ | 0x30)); // z_cmp | z_upd -> FastKernel::TexShadeZ
    cmds.push(combTexShade);
    for (let i = 0; i < 6; i++) {
      // Diagonal UV triangle so const_t is false AND textured rectangles so const_t is true
      cmds.push(...rdpShadeTexZTri(0, 10, 120, 230, 160, 20, 300, -1.2, 1.4, 0.5, 0x0015_0000, 0x000B_0000, 0x0007_0000, 0x0013_0000));
      cmds.push(...rdpTexRect(0, 16, 16, 304, 224, i * 17, i * 13, 0x0390, 0x03B0));
    }
  } else if (kind === 'rdp_rgba32_bilerp') {
    cmds.push(rdpSetTexImage(0, 3, 32, TEX_ADDR));
    cmds.push(rdpSetTile(0, 3, 8, 0, 0, 0, 0, 5, 0, 0, 4, 0));
    cmds.push(rdpLoadTile(0, 0, 0, 31 << 2, 15 << 2));
    cmds.push(rdpSetTileSize(0, 0, 0, 31 << 2, 15 << 2));
    cmds.push(rdpSetOtherModes(om1Bilerp, omOpaqueNoZ));
    cmds.push(combTexOnly);
    for (let i = 0; i < 6; i++) {
      cmds.push(...rdpShadeTexZTri(0, 10, 120, 230, 160, 20, 300, -1.2, 1.4, 0.5, 0x0015_0000, 0x000B_0000, 0x0007_0000, 0x0013_0000));
      cmds.push(...rdpTexRect(0, 16, 16, 304, 224, i * 11, i * 9, 0x0370, 0x03D0));
    }
  } else if (kind === 'rdp_ia8_i8_bilerp') {
    // Half IA8 (fmt=3, size=1), half I8 (fmt=4, size=1)
    cmds.push(rdpSetTexImage(3, 1, 64, TEX_ADDR));
    cmds.push(rdpSetTile(3, 1, 8, 0, 0, 0, 0, 5, 0, 0, 6, 0));
    cmds.push(rdpLoadTile(0, 0, 0, 63 << 2, 31 << 2));
    cmds.push(rdpSetTileSize(0, 0, 0, 63 << 2, 31 << 2));
    cmds.push(rdpSetOtherModes(om1Bilerp, omOpaqueNoZ));
    cmds.push(combTexOnly);
    for (let i = 0; i < 4; i++) {
      cmds.push(...rdpShadeTexZTri(0, 10, 120, 230, 160, 20, 300, -1.2, 1.4, 0.5, 0x0015_0000, 0x000B_0000, 0x0007_0000, 0x0013_0000));
      cmds.push(...rdpTexRect(0, 16, 16, 304, 224, i * 11, i * 9, 0x0370, 0x03D0));
    }
    cmds.push(rdpSetTile(4, 1, 8, 0, 0, 0, 0, 5, 0, 0, 6, 0));
    for (let i = 0; i < 4; i++) {
      cmds.push(...rdpShadeTexZTri(0, 10, 120, 230, 160, 20, 300, -1.2, 1.4, 0.5, 0x0015_0000, 0x000B_0000, 0x0007_0000, 0x0013_0000));
      cmds.push(...rdpTexRect(0, 16, 16, 304, 224, i * 11, i * 9, 0x0370, 0x03D0));
    }
  } else if (kind === 'rdp_ci8_tlut_bilerp') {
    // Load 256-entry RGBA16 TLUT into TMEM 0x100 (tile 1, standard G_IM_SIZ_4b)
    cmds.push(rdpSetTexImage(0, 2, 1, PAL_ADDR));
    cmds.push(rdpSetTile(0, 0, 0, 0x100, 1, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(rdpLoadTlut(1, 256));
    // Load 64x32 CI8 into TMEM 0 (tile 0)
    cmds.push(rdpSetTexImage(2, 1, 64, TEX_ADDR));
    cmds.push(rdpSetTile(2, 1, 8, 0, 0, 0, 0, 5, 0, 0, 6, 0));
    cmds.push(rdpLoadTile(0, 0, 0, 63 << 2, 31 << 2));
    cmds.push(rdpSetTileSize(0, 0, 0, 63 << 2, 31 << 2));
    cmds.push(rdpSetOtherModes(om1BilerpTlut, omOpaqueNoZ));
    cmds.push(combTexOnly);
    for (let i = 0; i < 6; i++) {
      cmds.push(...rdpShadeTexZTri(0, 10, 120, 230, 160, 20, 300, -1.2, 1.4, 0.5, 0x0015_0000, 0x000B_0000, 0x0007_0000, 0x0013_0000));
      cmds.push(...rdpTexRect(0, 16, 16, 304, 224, i * 11, i * 9, 0x0370, 0x03D0));
    }
  } else if (kind === 'rdp_ci4_tlut_bilerp') {
    cmds.push(rdpSetTexImage(0, 2, 1, PAL_ADDR));
    cmds.push(rdpSetTile(0, 0, 0, 0x100, 1, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(rdpLoadTlut(1, 16));
    cmds.push(rdpSetTexImage(2, 1, 32, TEX_ADDR));
    cmds.push(rdpSetTile(2, 0, 4, 0, 0, 0, 0, 5, 0, 0, 6, 0));
    cmds.push(rdpLoadTile(0, 0, 0, 31 << 2, 31 << 2));
    cmds.push(rdpSetTileSize(0, 0, 0, 63 << 2, 31 << 2));
    cmds.push(rdpSetOtherModes(om1BilerpTlut, omOpaqueNoZ));
    cmds.push(combTexOnly);
    for (let i = 0; i < 6; i++) {
      cmds.push(...rdpShadeTexZTri(0, 10, 120, 230, 160, 20, 300, -1.2, 1.4, 0.5, 0x0015_0000, 0x000B_0000, 0x0007_0000, 0x0013_0000));
      cmds.push(...rdpTexRect(0, 16, 16, 304, 224, i * 11, i * 9, 0x0370, 0x03D0));
    }
  } else if (kind === 'rdp_shaded_z_blend') {
    cmds.push(rdpSetOtherModes(om1Point, omZBlend));
    cmds.push(combShadeOnly);
    for (let i = 0; i < 12; i++) {
      cmds.push(...rdpShadeTexZTri(0, 8, 120, 232, 160, 10, 310, -1.3, 1.4, 0.5, 0, 0, 0, 0));
    }
  }
  const bytes = new Uint8Array(cmds.length * 8);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < cmds.length; i++) dv.setBigUint64(i * 8, cmds[i], true);
  return bytes;
}

const RDP_KINDS = [
  'rdp_rgba16_bilerp',
  'rdp_rgba32_bilerp',
  'rdp_ia8_i8_bilerp',
  'rdp_ci8_tlut_bilerp',
  'rdp_ci4_tlut_bilerp',
  'rdp_shaded_z_blend',
];
const RDP_SCENES = Object.fromEntries(RDP_KINDS.map((k) => [k, buildRdpScene(k)]));

function benchRdp(which, kind, iters = 12) {
  const core = getCore(which);
  const w = core.oc_rdp_worker_new(4 * 1024 * 1024, 1, 0);
  assert(w !== 0);
  // Seed texture & palette RDRAM deterministically
  const ramPtr = core.oc_rdp_worker_ram_ptr(w) >>> 0;
  const ram = new Uint8Array(core.memory.buffer, ramPtr, 4 * 1024 * 1024);
  let x = 0xCAFE_BABE;
  for (let i = 0x200000; i < 0x241000; i += 4) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    ram[i] = (x >>> 24) & 0xff;
    ram[i + 1] = (x >>> 16) & 0xff;
    ram[i + 2] = (x >>> 8) & 0xff;
    ram[i + 3] = (x & 0xff) | 1;
  }
  const scene = RDP_SCENES[kind];
  const cmdPtr = core.oc_rdp_worker_cmd_buf(w, scene.byteLength) >>> 0;
  new Uint8Array(core.memory.buffer, cmdPtr, scene.byteLength).set(scene);

  // Warmup
  for (let i = 0; i < 3; i++) assert.equal(core.oc_rdp_worker_exec(w, scene.byteLength), 0);
  const times = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    assert.equal(core.oc_rdp_worker_exec(w, scene.byteLength), 0);
    times.push(performance.now() - t0);
  }
  // Hash color framebuffer + Z-buffer + both hidden-bit planes
  const fb = new Uint8Array(core.memory.buffer, ramPtr + 0x100000, 320 * 240 * 2).slice();
  const zb = new Uint8Array(core.memory.buffer, ramPtr + 0x140000, 320 * 240 * 2).slice();
  const hPtr = core.oc_rdp_worker_hidden_buf(w, 320 * 240) >>> 0;
  core.oc_rdp_worker_store_hidden(w, 0x100000 >> 1, 320 * 240);
  const hid = new Uint8Array(core.memory.buffer, hPtr, 320 * 240).slice();
  core.oc_rdp_worker_store_hidden(w, 0x140000 >> 1, 320 * 240);
  const zhid = new Uint8Array(core.memory.buffer, hPtr, 320 * 240).slice();
  core.oc_rdp_worker_free(w);
  return { ms: median(times), fb, zb, hid, zhid };
}

// ===========================================================================
// 7. VR4300 JIT self-modifying code + rollback parity regressions
// ===========================================================================
function buildSelfModRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  // $s0 = accumulator, $s1 = outer count, $s2 = &patch_insn, $s3 = 0x8004_0000 (host flag/out)
  c.push(mips.ori(R.S0, R.ZERO, 0));
  c.push(mips.ori(R.S1, R.ZERO, 0));
  c.push(mips.lui(R.S3, 0x8004));
  // Placeholder for loading patch instruction address into $s2 (2 instructions)
  const loadPatchIdx = c.length;
  c.push(mips.nop());
  c.push(mips.nop());

  const outer = c.length;
  // Inner hot loop: 2048 iterations executing patchable `ADDIU $s0, $s0, 1`
  c.push(mips.ori(R.T0, R.ZERO, 2048));
  const inner = c.length;
  const patchIdx = c.length;
  c.push(mips.addiu(R.S0, R.S0, 1)); // patched by SW -> +7, SWL -> +19, or mid-frame SW -> +13
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.nop());

  // Record running sum and increment outer counter
  c.push(mips.sw(R.S0, 0x10, R.S3));
  c.push(mips.addiu(R.S1, R.S1, 1));

  // If host set flag at 0x8004_0000 (non-zero), bail to interpreter via SP_STATUS MMIO load,
  // then patch `patchIdx` mid-frame to `ADDIU $s0, $s0, 13` via guest SW!
  c.push(mips.lw(R.T1, 0x00, R.S3));
  c.push(mips.beq(R.T1, R.ZERO, 7));
  c.push(mips.nop());
  c.push(mips.lui(R.T3, 0xA404));
  c.push(mips.lw(R.T3, 0x10, R.T3)); // MMIO read forces interpreter/burst exit
  c.push(mips.lui(R.T2, 0x2610));
  c.push(mips.ori(R.T2, R.T2, 0x000D)); // ADDIU $s0, $s0, 13
  c.push(mips.sw(R.T2, 0, R.S2));
  c.push(mips.sw(R.ZERO, 0x00, R.S3)); // clear flag

  // At outer == 220 (after JIT compiles & attaches): MMIO read -> interpreted/burst SW -> `ADDIU $s0, $s0, 7`
  c.push(mips.ori(R.T1, R.ZERO, 220));
  c.push(mips.bne(R.S1, R.T1, 6));
  c.push(mips.nop());
  c.push(mips.lui(R.T3, 0xA404));
  c.push(mips.lw(R.T3, 0x10, R.T3)); // MMIO read forces interpreter/burst before SW
  c.push(mips.lui(R.T2, 0x2610));
  c.push(mips.ori(R.T2, R.T2, 0x0007)); // ADDIU $s0, $s0, 7
  c.push(mips.sw(R.T2, 0, R.S2));

  // At outer == 440 (after JIT recompiles): MMIO read -> interpreted SWL at +2 -> `ADDIU $s0, $s0, 19`
  c.push(mips.ori(R.T1, R.ZERO, 440));
  c.push(mips.bne(R.S1, R.T1, 5));
  c.push(mips.nop());
  c.push(mips.lui(R.T3, 0xA404));
  c.push(mips.lw(R.T3, 0x10, R.T3)); // MMIO read forces interpreter before SWL
  c.push(mips.lui(R.T2, 0x0013)); // high 16 bits = 19 -> SWL at +2 overwrites imm16
  c.push(mips.swl(R.T2, 2, R.S2));

  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());

  const patchAddr = (ENTRY + patchIdx * 4) >>> 0;
  c[loadPatchIdx] = mips.lui(R.S2, (patchAddr >>> 16) & 0xffff);
  c[loadPatchIdx + 1] = mips.ori(R.S2, R.S2, patchAddr & 0xffff);
  return makeCartRom(ENTRY, c);
}

const SELFMOD_ROM = buildSelfModRom();

function runSelfModParity(which) {
  const core = getCore(which);
  for (const yielding of [true, false]) {
    const mode = yielding ? 'yielding' : 'step_fast';
    const stepFrame = (m, jit) => {
      if (yielding) {
        return stepYieldingFrame(core, m, 0, 500_000, false, jit);
      }
      jit.attach();
      const s = core.oc_step_frame_fast(m, 0, 500_000);
      assert(s > 0n);
      jit.attach();
      return s;
    };

    // Case 1: Active JIT self-mod via interpreted/burst SW and SWL (Astra P1)
    const mRef = loadCart(core, SELFMOD_ROM, 4);
    const mJit = loadCart(core, SELFMOD_ROM, 4);
    core.oc_set_skip_vi?.(mRef, 1);
    core.oc_set_skip_vi?.(mJit, 1);
    const jitOff = makeJitHost(core, mRef, { enableCpuJit: false, enableRspJit: false });
    const jitOn = makeJitHost(core, mJit, { enableCpuJit: true, enableRspJit: false });
    for (let f = 0; f < 36; f++) {
      stepFrame(mRef, jitOff);
      stepFrame(mJit, jitOn);
    }
    assert.equal(core.oc_digest(mJit), core.oc_digest(mRef), `selfmod SW/SWL [${mode}] digest mismatch`);
    assert.equal(core.oc_sync_digest(mJit), core.oc_sync_digest(mRef), `selfmod SW/SWL [${mode}] sync_digest mismatch`);
    const ramRef = new Uint8Array(core.memory.buffer, core.oc_ram_ptr(mRef) >>> 0, core.oc_ram_bytes(mRef) >>> 0).slice();
    const ramJit = new Uint8Array(core.memory.buffer, core.oc_ram_ptr(mJit) >>> 0, core.oc_ram_bytes(mJit) >>> 0).slice();
    assert.deepEqual(ramJit, ramRef, `selfmod SW/SWL [${mode}] 4 MiB RAM mismatch`);
    const jitSteps1 = core.oc_cpu_jit_diag(mJit, 2);
    assert(jitSteps1 > 0n, `selfmod SW/SWL [${mode}] expected active JIT execution`);
    core.oc_free(mRef);
    core.oc_free(mJit);

    // Case 2: Mid-frame self-mod on frame 5 (`emit_pending` hash race, Opus Blocking #1) + rollback
    // PROFILE_FRAMES=6: frames 0..4 decrement prof_frames_left 6->1; frame 5's on_frame_begin
    // reaches 0 and sets pending_hash from old (+1) RAM, then mid-frame guest SW patches to +13.
    const mRbRef = loadCart(core, SELFMOD_ROM, 4);
    const mRbJit = loadCart(core, SELFMOD_ROM, 4);
    core.oc_set_skip_vi?.(mRbRef, 1);
    core.oc_set_skip_vi?.(mRbJit, 1);
    const rbOff = makeJitHost(core, mRbRef, { enableCpuJit: false, enableRspJit: false, freshCache: true });
    const rbOn = makeJitHost(core, mRbJit, { enableCpuJit: true, enableRspJit: false, freshCache: true });
    for (let f = 0; f < 5; f++) {
      stepFrame(mRbRef, rbOff);
      stepFrame(mRbJit, rbOn);
    }
    const snapBeforeMod = core.oc_save_pages(mRbJit, 0);
    // Trigger mid-frame self-mod on frame 5 (after on_frame_begin hashed the old +1 code)
    assert.equal(core.oc_patch_ram(mRbJit, 0x40002, 2, 1), 1);
    stepFrame(mRbJit, rbOn);
    assert(rbOn.cpuEmitRejects() > 0, `selfmod+rollback [${mode}] expected emit_pending to reject stale mid-frame hash`);
    // Roll back to pre-mod snapshot (old +1 code bytes restored) and continue frames 5..18
    assert.equal(core.oc_restore_pages(mRbJit, snapBeforeMod), 0);
    core.oc_free_pages(snapBeforeMod);
    for (let f = 5; f < 18; f++) {
      stepFrame(mRbRef, rbOff);
      stepFrame(mRbJit, rbOn);
    }
    assert.equal(core.oc_digest(mRbJit), core.oc_digest(mRbRef), `selfmod+rollback [${mode}] digest mismatch`);
    assert.equal(core.oc_sync_digest(mRbJit), core.oc_sync_digest(mRbRef), `selfmod+rollback [${mode}] sync_digest mismatch`);
    const rbRamRef = new Uint8Array(core.memory.buffer, core.oc_ram_ptr(mRbRef) >>> 0, core.oc_ram_bytes(mRbRef) >>> 0).slice();
    const rbRamJit = new Uint8Array(core.memory.buffer, core.oc_ram_ptr(mRbJit) >>> 0, core.oc_ram_bytes(mRbJit) >>> 0).slice();
    assert.deepEqual(rbRamJit, rbRamRef, `selfmod+rollback [${mode}] 4 MiB RAM mismatch`);
    const jitSteps2 = core.oc_cpu_jit_diag(mRbJit, 2);
    assert(jitSteps2 > 0n, `selfmod+rollback [${mode}] expected active JIT execution after rollback`);
    core.oc_free(mRbRef);
    core.oc_free(mRbJit);
  }
}

// ===========================================================================
// Interleaved A/B runner
// ===========================================================================
function runAB(label, fn) {
  // 1 discarded warmup per module so V8 TurboFan finishes tier-up before timing
  fn('A');
  fn('B');
  const aRuns = [];
  const bRuns = [];
  for (let r = 0; r < rounds; r++) {
    if ((r & 1) === 0) {
      aRuns.push(fn('A'));
      bRuns.push(fn('B'));
    } else {
      bRuns.push(fn('B'));
      aRuns.push(fn('A'));
    }
  }
  return { aRuns, bRuns };
}

function shouldRun(sec) {
  return !only || only.split(',').includes(sec);
}

console.log(`Core A/B Harness (rounds=${rounds})`);
console.log(`  A (base): ${basePath} (${baseBytes.byteLength} B)`);
console.log(`  B (cand): ${candPath} (${candBytes.byteLength} B)`);

if (shouldRun('wasm-check')) {
  console.log('\n=== 1. wasm-check throughput (interleaved A/B) ===');
  const { aRuns, bRuns } = runAB('wasm-check', benchWasmCheck);
  for (let r = 0; r < rounds; r++) {
    for (const k of ['demo', 'arith', 'timer', 'video', 'controller']) {
      assert.equal(aRuns[r][k].digest, bRuns[r][k].digest, `wasm-check ${k} round ${r} digest mismatch`);
      assert.equal(bRuns[r][k].digest, bRuns[0][k].digest, `wasm-check ${k} round ${r} determinism mismatch`);
    }
    assert.equal(aRuns[r].cp_digest, bRuns[r].cp_digest, `cp round ${r} digest mismatch`);
  }
  for (const k of ['demo', 'arith', 'timer', 'video', 'controller']) {
    const aM = median(aRuns.map((r) => r[k].mips));
    const bM = median(bRuns.map((r) => r[k].mips));
    console.log(`  ${k.padEnd(12)} A=${aM.toFixed(1).padStart(6)} M/s  B=${bM.toFixed(1).padStart(6)} M/s  (${fmtDelta(aM, bM, true)})`);
  }
  for (const [k, lbl] of [['cp_write_us', 'cp64k_write'], ['cp_restore_us', 'cp64k_rest']]) {
    const aV = median(aRuns.map((r) => r[k]));
    const bV = median(bRuns.map((r) => r[k]));
    console.log(`  ${lbl.padEnd(12)} A=${aV.toFixed(1).padStart(6)} µs   B=${bV.toFixed(1).padStart(6)} µs   (${fmtDelta(aV, bV, false)})`);
  }
}

if (shouldRun('four')) {
  console.log('\n=== 2. 4-player sunset/four.elf rollback (interleaved A/B) ===');
  for (const yielding of [true, false]) {
    const mode = yielding ? 'yielding' : 'step_fast';
    const { aRuns, bRuns } = runAB(`four-${mode}`, (m) => benchFourPlayer(m, { yielding }));
    for (let r = 0; r < rounds; r++) {
      assert.equal(aRuns[r].digest, bRuns[r].digest, `four-${mode} round ${r} digest mismatch`);
      assert.equal(aRuns[r].syncDigest, bRuns[r].syncDigest, `four-${mode} round ${r} syncDigest mismatch`);
      assert.deepEqual(aRuns[r].ramCopy, bRuns[r].ramCopy, `four-${mode} round ${r} 4 MiB RAM mismatch`);
      assert.equal(bRuns[r].digest, bRuns[0].digest, `four-${mode} round ${r} determinism mismatch`);
    }
    console.log(`  [${mode}] PARITY OK (${rounds}/${rounds} rounds) digest=${bRuns[0].digest.toString(16)} jitSteps=${bRuns[0].jitSteps} interp=${bRuns[0].interpSteps} blks=${bRuns[0].jitBlocks}`);
    for (const [k, lbl] of [
      ['stepP50', 'step_p50'], ['stepP95', 'step_p95'],
      ['saveP50', 'save_p50'], ['saveP95', 'save_p95'],
      ['restoreP50', 'rest_p50'], ['restoreP95', 'rest_p95'],
      ['recP50', 'rec4_p50'], ['recP95', 'rec4_p95'],
    ]) {
      const aV = median(aRuns.map((r) => r[k]));
      const bV = median(bRuns.map((r) => r[k]));
      console.log(`    ${lbl.padEnd(10)} A=${aV.toFixed(1).padStart(8)} µs  B=${bV.toFixed(1).padStart(8)} µs  (${fmtDelta(aV, bV, false)})`);
    }
  }
}

if (shouldRun('vr4300')) {
  console.log('\n=== 3. Synthetic VR4300 JIT hot loops (interleaved A/B + interpreter parity) ===');
  for (const name of Object.keys(VR4300_ROMS)) {
    const refInterp = benchVr4300('B', name, { enableCpuJit: false });
    const { aRuns, bRuns } = runAB(name, (w) => benchVr4300(w, name, { enableCpuJit: true }));
    for (let r = 0; r < rounds; r++) {
      assert.equal(bRuns[r].digest, refInterp.digest, `${name} round ${r} candidate JIT vs interpreter digest mismatch`);
      assert.equal(bRuns[r].syncDigest, refInterp.syncDigest, `${name} round ${r} candidate JIT vs interpreter syncDigest mismatch`);
      assert.equal(aRuns[r].digest, bRuns[r].digest, `${name} round ${r} base vs cand digest mismatch`);
    }
    const aMs = median(aRuns.map((r) => r.ms));
    const bMs = median(bRuns.map((r) => r.ms));
    const aM = median(aRuns.map((r) => r.mips));
    const bM = median(bRuns.map((r) => r.mips));
    const dA = aRuns[0].diag;
    const dB = bRuns[0].diag;
    console.log(`  ${name.padEnd(18)} A=${aMs.toFixed(2).padStart(7)} ms (${aM.toFixed(1).padStart(5)} M/s)  B=${bMs.toFixed(2).padStart(7)} ms (${bM.toFixed(1).padStart(5)} M/s)  (${fmtDelta(aMs, bMs, false)})  interp=${refInterp.ms.toFixed(2)} ms`);
    console.log(`    diag A: jit=${dA.jitSteps} interp=${dA.interpSteps} blks=${dA.blocks} hits=${dA.hits} exits=[${dA.exits.join(',')}]`);
    console.log(`    diag B: jit=${dB.jitSteps} interp=${dB.interpSteps} blks=${dB.blocks} hits=${dB.hits} exits=[${dB.exits.join(',')}]`);
  }
}

if (shouldRun('selfmod') || shouldRun('vr4300')) {
  console.log('\n=== 3b. VR4300 JIT self-modifying code + rollback parity (yielding + step_fast) ===');
  runSelfModParity('B');
  console.log('  selfmod SW/SWL + mid-frame emit_pending rollback: PARITY OK (yielding + step_fast, 0 divergences)');
}

if (shouldRun('rsp')) {
  console.log('\n=== 4. Synthetic RSP JIT microcode loops (interleaved A/B + interpreter parity) ===');
  for (const name of Object.keys(RSP_ROMS)) {
    const refInterp = benchRsp('B', name, { enableRspJit: false });
    const { aRuns, bRuns } = runAB(name, (w) => benchRsp(w, name, { enableRspJit: true }));
    for (let r = 0; r < rounds; r++) {
      assert.equal(bRuns[r].digest, refInterp.digest, `${name} round ${r} candidate RSP JIT vs interpreter digest mismatch`);
      assert.equal(bRuns[r].syncDigest, refInterp.syncDigest, `${name} round ${r} candidate RSP JIT vs interpreter syncDigest mismatch`);
      assert.equal(aRuns[r].digest, bRuns[r].digest, `${name} round ${r} base vs cand digest mismatch`);
    }
    const aMs = median(aRuns.map((r) => r.ms));
    const bMs = median(bRuns.map((r) => r.ms));
    const aM = median(aRuns.map((r) => r.mips));
    const bM = median(bRuns.map((r) => r.mips));
    console.log(`  ${name.padEnd(18)} A=${aMs.toFixed(2).padStart(7)} ms (${aM.toFixed(1).padStart(5)} M/s)  B=${bMs.toFixed(2).padStart(7)} ms (${bM.toFixed(1).padStart(5)} M/s)  (${fmtDelta(aMs, bMs, false)})  interp=${refInterp.ms.toFixed(2)} ms  rspSteps=${bRuns[0].rspSteps}`);
  }
}

if (shouldRun('pages')) {
  console.log('\n=== 5. Heavy dirty-page rollback, sync_digest & V14 checkpoint (interleaved A/B) ===');
  const { aRuns, bRuns } = runAB('pages', benchPagesAndCheckpoints);
  for (let r = 0; r < rounds; r++) {
    for (const n of [64, 256, 768]) {
      assert.equal(aRuns[r][`sync_h_${n}`], bRuns[r][`sync_h_${n}`], `sync_h_${n} round ${r} mismatch`);
    }
    assert.equal(aRuns[r].sync_clean_h, bRuns[r].sync_clean_h, `sync_clean_h round ${r} mismatch`);
    assert.equal(aRuns[r].v14_digest, bRuns[r].v14_digest, `v14_digest round ${r} mismatch`);
    assert.equal(aRuns[r].v14_sync, bRuns[r].v14_sync, `v14_sync round ${r} mismatch`);
  }
  for (const k of [
    'save_64_us', 'save_256_us', 'save_768_us',
    'restore_64_us', 'restore_256_us', 'restore_768_us', 'restore_full_us',
    'sync_dirty_64_us', 'sync_dirty_256_us', 'sync_dirty_768_us', 'sync_clean_us',
    'v14_cp_write_us', 'v14_cp_restore_us',
  ]) {
    const aV = median(aRuns.map((r) => r[k]));
    const bV = median(bRuns.map((r) => r[k]));
    console.log(`  ${k.padEnd(20)} A=${aV.toFixed(1).padStart(8)} µs  B=${bV.toFixed(1).padStart(8)} µs  (${fmtDelta(aV, bV, false)})`);
  }
}

if (shouldRun('rdp')) {
  console.log('\n=== 6. Software RDP raster & texture spans (interleaved A/B) ===');
  for (const kind of RDP_KINDS) {
    const { aRuns, bRuns } = runAB(kind, (m) => benchRdp(m, kind));
    for (let r = 0; r < rounds; r++) {
      assert.deepEqual(aRuns[r].fb, bRuns[r].fb, `${kind} round ${r} framebuffer mismatch`);
      assert.deepEqual(aRuns[r].zb, bRuns[r].zb, `${kind} round ${r} depth buffer mismatch`);
      assert.deepEqual(aRuns[r].hid, bRuns[r].hid, `${kind} round ${r} color hidden bits mismatch`);
      assert.deepEqual(aRuns[r].zhid, bRuns[r].zhid, `${kind} round ${r} depth hidden bits mismatch`);
    }
    const aMs = median(aRuns.map((r) => r.ms));
    const bMs = median(bRuns.map((r) => r.ms));
    console.log(`  ${kind.padEnd(22)} A=${aMs.toFixed(3).padStart(8)} ms  B=${bMs.toFixed(3).padStart(8)} ms  (${fmtDelta(aMs, bMs, false)})`);
  }
}
