// Pure-CLI interleaved A/B benchmark & bit-exact parity harness for Worker E (Round 2):
// VR4300 Wasm JIT double-precision FPU, JALR indirect dispatch, KUSEG TLB loads/stores,
// multi-chunk >128-block hot loops, and four.elf 4-player step & recovery.
//
// Usage: node benchmark/r2-vr4300-ab.mjs [baseline.wasm] [candidate.wasm] [--only=section] [--rounds=5]
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { cartridgeImage } from '../sunset/cartridge.mjs';

const args = process.argv.slice(2);
let only = null;
let rounds = 5;
const positional = [];
for (const a of args) {
  if (a.startsWith('--only=')) only = new Set(a.slice(7).split(','));
  else if (a.startsWith('--rounds=')) rounds = Math.max(1, Number(a.slice(9)));
  else positional.push(a);
}
const candPath = positional[1] ?? 'dist/longcouch_64.wasm';
const implicitSelfBase = !positional[0] && !existsSync('/tmp/lc64-wE-base.wasm');
const basePath = positional[0] ?? (implicitSelfBase ? candPath : '/tmp/lc64-wE-base.wasm');
const isParityOnly = only !== null && only.size === 1 && only.has('parity');
if (implicitSelfBase && !isParityOnly) {
  console.warn(`[WARN] No baseline.wasm provided; comparing ${candPath} against itself (timing deltas reflect run-to-run noise only).`);
}

const baseBytes = readFileSync(basePath);
const candBytes = readFileSync(candPath);
const baseMod = new WebAssembly.Module(baseBytes);
const candMod = new WebAssembly.Module(candBytes);

const baseCore = new WebAssembly.Instance(baseMod).exports;
const candCore = new WebAssembly.Instance(candMod).exports;
const coreJitState = new WeakMap();
function getCore(which) {
  return which === 'A' ? baseCore : candCore;
}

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
  let cpuAttached = 0;
  let lastCpuModuleBytes = 0;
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
              lastCpuModuleBytes = len;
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
          if (idx !== undefined && core.oc_cpu_jit_attach(m, idx) !== 0) {
            cpuAttached++;
          }
        }
      }
    },
    cpuCount: () => cpuCache.size,
    cpuAttached: () => cpuAttached,
    cpuEmitRejects: () => cpuEmitRejects,
    lastCpuModuleBytes: () => lastCpuModuleBytes,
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
    assert(
      rc >= 0,
      `oc_rdp_step_chunk faulted: rc=${rc} fault=${core.oc_fault(m, 0)} pc=0x${core.oc_fault(m, 1).toString(16)} addr=0x${core.oc_fault(m, 2).toString(16)}`
    );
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
// MIPS mini-assembler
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
  addu: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 33) >>> 0,
  subu: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 35) >>> 0,
  and: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 36) >>> 0,
  or: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 37) >>> 0,
  xor: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 38) >>> 0,
  sll: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0) >>> 0,
  srl: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 2) >>> 0,
  dsll32: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 60) >>> 0,
  lb: (rt, off, rs) => ((32 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lh: (rt, off, rs) => ((33 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lwl: (rt, off, rs) => ((34 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lw: (rt, off, rs) => ((35 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lbu: (rt, off, rs) => ((36 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lhu: (rt, off, rs) => ((37 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  lwr: (rt, off, rs) => ((38 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sb: (rt, off, rs) => ((40 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sh: (rt, off, rs) => ((41 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  swl: (rt, off, rs) => ((42 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sw: (rt, off, rs) => ((43 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  swr: (rt, off, rs) => ((46 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  ld: (rt, off, rs) => ((55 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sd: (rt, off, rs) => ((63 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  beq: (rs, rt, off) => ((4 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  bne: (rs, rt, off) => ((5 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  j: (target) => ((2 << 26) | ((target >>> 2) & 0x03ff_ffff)) >>> 0,
  jal: (target) => ((3 << 26) | ((target >>> 2) & 0x03ff_ffff)) >>> 0,
  jr: (rs) => ((rs << 21) | 8) >>> 0,
  jalr: (rd, rs) => ((rs << 21) | (rd << 11) | 9) >>> 0,
  // COP0
  mfc0: (rt, rd) => ((16 << 26) | (0 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  mtc0: (rt, rd) => ((16 << 26) | (4 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  tlbwi: () => ((16 << 26) | (1 << 25) | 2) >>> 0,
  eret: () => ((16 << 26) | (1 << 25) | 24) >>> 0,
  // COP1 (FPU)
  lwc1: (ft, off, rs) => ((49 << 26) | (rs << 21) | (ft << 16) | (off & 0xffff)) >>> 0,
  ldc1: (ft, off, rs) => ((53 << 26) | (rs << 21) | (ft << 16) | (off & 0xffff)) >>> 0,
  swc1: (ft, off, rs) => ((57 << 26) | (rs << 21) | (ft << 16) | (off & 0xffff)) >>> 0,
  sdc1: (ft, off, rs) => ((61 << 26) | (rs << 21) | (ft << 16) | (off & 0xffff)) >>> 0,
  mfc1: (rt, fs) => ((17 << 26) | (0 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  dmfc1: (rt, fs) => ((17 << 26) | (1 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  cfc1: (rt, fs) => ((17 << 26) | (2 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  mtc1: (rt, fs) => ((17 << 26) | (4 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  dmtc1: (rt, fs) => ((17 << 26) | (5 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  ctc1: (rt, fs) => ((17 << 26) | (6 << 21) | (rt << 16) | (fs << 11)) >>> 0,
  div_s: (fd, fs, ft) => ((17 << 26) | (16 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 3) >>> 0,
  sqrt_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 4) >>> 0,
  round_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 12) >>> 0,
  trunc_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 13) >>> 0,
  ceil_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 14) >>> 0,
  floor_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 15) >>> 0,
  cvt_s_w: (fd, fs) => ((17 << 26) | (20 << 21) | (fs << 11) | (fd << 6) | 32) >>> 0,
  cvt_w_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 36) >>> 0,
  add_d: (fd, fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 0) >>> 0,
  sub_d: (fd, fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 1) >>> 0,
  mul_d: (fd, fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 2) >>> 0,
  div_d: (fd, fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | (fd << 6) | 3) >>> 0,
  abs_d: (fd, fs) => ((17 << 26) | (17 << 21) | (fs << 11) | (fd << 6) | 5) >>> 0,
  mov_d: (fd, fs) => ((17 << 26) | (17 << 21) | (fs << 11) | (fd << 6) | 6) >>> 0,
  neg_d: (fd, fs) => ((17 << 26) | (17 << 21) | (fs << 11) | (fd << 6) | 7) >>> 0,
  trunc_w_d: (fd, fs) => ((17 << 26) | (17 << 21) | (fs << 11) | (fd << 6) | 13) >>> 0,
  cvt_s_d: (fd, fs) => ((17 << 26) | (17 << 21) | (fs << 11) | (fd << 6) | 32) >>> 0,
  cvt_d_s: (fd, fs) => ((17 << 26) | (16 << 21) | (fs << 11) | (fd << 6) | 33) >>> 0,
  cvt_d_w: (fd, fs) => ((17 << 26) | (20 << 21) | (fs << 11) | (fd << 6) | 33) >>> 0,
  cvt_w_d: (fd, fs) => ((17 << 26) | (17 << 21) | (fs << 11) | (fd << 6) | 36) >>> 0,
  c_eq_d: (fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | 0x32) >>> 0,
  c_lt_d: (fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | 0x34) >>> 0,
  c_le_d: (fs, ft) => ((17 << 26) | (17 << 21) | (ft << 16) | (fs << 11) | 0x36) >>> 0,
  bc1t: (off) => ((17 << 26) | (8 << 21) | (1 << 16) | (off & 0xffff)) >>> 0,
  bc1f: (off) => ((17 << 26) | (8 << 21) | (0 << 16) | (off & 0xffff)) >>> 0,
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

function emitViSetup(code) {
  code.push(mips.lui(R.T8, 0xA440));
  code.push(mips.ori(R.T9, R.ZERO, 0x302));
  code.push(mips.sw(R.T9, 0x00, R.T8));
  code.push(mips.lui(R.T9, 0x0010));
  code.push(mips.sw(R.T9, 0x04, R.T8));
  code.push(mips.ori(R.T9, R.ZERO, 160));
  code.push(mips.sw(R.T9, 0x08, R.T8));
  code.push(mips.ori(R.T9, R.ZERO, 256));
  code.push(mips.sw(R.T9, 0x0C, R.T8));
  code.push(mips.lui(R.T9, 128));
  code.push(mips.ori(R.T9, R.T9, 288));
  code.push(mips.sw(R.T9, 0x24, R.T8));
  code.push(mips.lui(R.T9, 16));
  code.push(mips.ori(R.T9, R.T9, 256));
  code.push(mips.sw(R.T9, 0x28, R.T8));
  code.push(mips.ori(R.T9, R.ZERO, 1024));
  code.push(mips.sw(R.T9, 0x30, R.T8));
  code.push(mips.sw(R.T9, 0x34, R.T8));
  code.push(mips.ori(R.T9, R.ZERO, 1791));
  code.push(mips.sw(R.T9, 0x1C, R.T8));
  code.push(mips.ori(R.T9, R.ZERO, 259));
  code.push(mips.sw(R.T9, 0x18, R.T8));
}

// ===========================================================================
// 1. Double-precision FPU hot loop ROM
// ===========================================================================
function buildVr4300FpuDoubleRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  // Enable COP1 (CU1 | FR = 0x2400_0000)
  c.push(mips.lui(R.T0, 0x2400));
  c.push(mips.mtc0(R.T0, 12));
  // Clear FCSR (RM = 0 RN, FS = 1)
  c.push(mips.lui(R.T0, 0x0100));
  c.push(mips.ctc1(R.T0, 31));
  // Seed double constants
  c.push(mips.ori(R.T0, R.ZERO, 3));
  c.push(mips.mtc1(R.T0, 2));
  c.push(mips.cvt_d_w(2, 2)); // f2 = 3.0
  c.push(mips.ori(R.T0, R.ZERO, 5));
  c.push(mips.mtc1(R.T0, 4));
  c.push(mips.cvt_d_w(4, 4)); // f4 = 5.0
  c.push(mips.ori(R.T0, R.ZERO, 7));
  c.push(mips.mtc1(R.T0, 6));
  c.push(mips.cvt_d_w(6, 6)); // f6 = 7.0
  c.push(mips.div_d(8, 2, 4)); // f8 = 0.6
  c.push(mips.lui(R.S0, 0x8002));
  c.push(mips.ori(R.S1, R.ZERO, 0)); // rounding mode rotator

  const outer = c.length;
  // Cycle through all 4 FCSR rounding modes (0, 1, 2, 3) with FS=1 across outer loops!
  c.push(mips.addiu(R.S1, R.S1, 1));
  c.push(mips.andi(R.T3, R.S1, 3));
  c.push(mips.lui(R.T4, 0x0100));
  c.push(mips.or(R.T3, R.T3, R.T4));
  c.push(mips.ctc1(R.T3, 31));

  c.push(mips.ori(R.T0, R.ZERO, 256));
  c.push(mips.or(R.T1, R.S0, R.ZERO));
  const inner = c.length;
  c.push(mips.mul_d(10, 2, 8));     // f10 = f2 * 0.6
  c.push(mips.add_d(10, 10, 4));    // f10 += 5.0
  c.push(mips.sub_d(12, 10, 6));    // f12 = f10 - 7.0
  c.push(mips.div_d(14, 12, 4));    // f14 = f12 / 5.0
  c.push(mips.neg_d(14, 14));       // f14 = -f14
  c.push(mips.abs_d(14, 14));       // f14 = |f14|
  c.push(mips.mov_d(20, 14));       // f20 = f14
  c.push(mips.mul_d(2, 20, 8));     // f2 = f20 * 0.6
  c.push(mips.add_d(2, 2, 4));      // f2 += 5.0
  c.push(mips.cvt_s_d(16, 2));      // f16 = (f32)f2
  c.push(mips.cvt_d_s(18, 16));     // f18 = (f64)f16
  c.push(mips.trunc_w_d(22, 18));   // f22 = trunc(f18)
  c.push(mips.mfc1(R.T2, 22));
  c.push(mips.cvt_d_w(24, 22));     // f24 = (f64)int
  c.push(mips.c_lt_d(2, 6));        // f2 < 7.0?
  c.push(mips.bc1t(1));
  c.push(mips.sdc1(24, 0, R.T1));   // delay slot
  c.push(mips.sub_d(2, 2, 4));
  c.push(mips.sw(R.T2, 8, R.T1));
  c.push(mips.cfc1(R.T5, 31));      // record FCSR flags into RAM for exact parity!
  c.push(mips.sw(R.T5, 12, R.T1));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 16));
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

// ===========================================================================
// 1b. Double-precision FPU edge cases ROM (NaN, signed zeros, rounding,
//     subnormals/tiny flush, overflows, FR=0/1) — bit-exact parity check!
// ===========================================================================
function buildVr4300FpuEdgeRom() {
  const ENTRY = 0x8000_0400;
  const DATA_OFF = 0x4000; // loaded at 0x8000_4400
  const DATA_ADDR = ENTRY + DATA_OFF;
  const vals = [
    0x0000_0000_0000_0000n, // +0.0
    0x8000_0000_0000_0000n, // -0.0
    0x3FF0_0000_0000_0000n, // +1.0
    0xBFF0_0000_0000_0000n, // -1.0
    0x3FF8_0000_0000_0001n, // 1.5 + 1 ULP
    0x3FD5_5555_5555_5555n, // 1/3
    0x7FEF_FFFF_FFFF_FFFFn, // max normal
    0x0010_0000_0000_0000n, // min normal
    0x7FF0_0000_0000_0000n, // +Inf
    0xFFF0_0000_0000_0000n, // -Inf
    0x7FF7_FFFF_FFFF_FFFFn, // MIPS qNaN
    0x41DF_FFFF_FFC0_0000n, // 2^31 - 1
    0xC1E0_0000_0000_0000n, // -2^31
    0x4330_0000_0000_0001n, // 2^52 + 1 (exact half/tie testing)
    0x3CA0_0000_0000_0000n, // 2^-53
    0x3FE0_0000_0000_0000n, // 0.5
  ];
  const dataBuf = Buffer.alloc(vals.length * 8);
  for (let i = 0; i < vals.length; i++) dataBuf.writeBigUInt64BE(vals[i], i * 8);

  const c = [];
  emitViSetup(c);
  // Enable COP1 (CU1 | FR = 0x2400_0000)
  c.push(mips.lui(R.T0, 0x2400));
  c.push(mips.mtc0(R.T0, 12));
  c.push(mips.lui(R.S0, (DATA_ADDR >>> 16) & 0xffff));
  c.push(mips.ori(R.S0, R.S0, DATA_ADDR & 0xffff));
  c.push(mips.lui(R.S1, 0x8002)); // output buffer
  c.push(mips.ori(R.S2, R.ZERO, 0)); // rm counter

  const outer = c.length;
  c.push(mips.addiu(R.S2, R.S2, 1));
  c.push(mips.andi(R.T3, R.S2, 3));
  c.push(mips.lui(R.T4, 0x0100)); // FS = 1 (flush tiny -> U+I without E trap)
  c.push(mips.or(R.T3, R.T3, R.T4));
  c.push(mips.ctc1(R.T3, 31));
  c.push(mips.or(R.T1, R.S1, R.ZERO));

  // Iterate over all 16x16 pairs of edge values in a hot loop!
  c.push(mips.ori(R.T6, R.ZERO, 0));
  const loopI = c.length;
  c.push(mips.addu(R.T4, R.S0, R.T6));
  c.push(mips.ldc1(2, 0, R.T4));
  c.push(mips.ori(R.T7, R.ZERO, 0));
  const loopJ = c.length;
  c.push(mips.addu(R.T5, R.S0, R.T7));
  c.push(mips.ldc1(4, 0, R.T5));

  // ADD.D, SUB.D, MUL.D, DIV.D, ABS.D, NEG.D, CVT.S.D, C.LT.D, C.EQ.D
  c.push(mips.add_d(6, 2, 4));
  c.push(mips.sdc1(6, 0, R.T1));
  c.push(mips.cfc1(R.A0, 31));
  c.push(mips.sub_d(8, 2, 4));
  c.push(mips.sdc1(8, 8, R.T1));
  c.push(mips.cfc1(R.A1, 31));
  c.push(mips.mul_d(10, 2, 4));
  c.push(mips.sdc1(10, 16, R.T1));
  c.push(mips.cfc1(R.A2, 31));
  c.push(mips.div_d(12, 2, 4));
  c.push(mips.sdc1(12, 24, R.T1));
  c.push(mips.cfc1(R.A3, 31));
  c.push(mips.xor(R.A0, R.A0, R.A1));
  c.push(mips.xor(R.A0, R.A0, R.A2));
  c.push(mips.xor(R.A0, R.A0, R.A3));
  c.push(mips.abs_d(14, 2));
  c.push(mips.neg_d(16, 4));
  c.push(mips.cvt_s_d(18, 2));
  c.push(mips.cvt_d_s(20, 18));
  c.push(mips.c_lt_d(2, 4));
  c.push(mips.cfc1(R.A1, 31));
  c.push(mips.c_eq_d(2, 4));
  c.push(mips.cfc1(R.A2, 31));
  c.push(mips.xor(R.A0, R.A0, R.A1));
  c.push(mips.xor(R.A0, R.A0, R.A2));
  c.push(mips.sdc1(14, 32, R.T1));
  c.push(mips.sdc1(16, 40, R.T1));
  c.push(mips.sdc1(20, 48, R.T1));
  c.push(mips.sw(R.A0, 56, R.T1));

  c.push(mips.addiu(R.T1, R.T1, 64));
  c.push(mips.addiu(R.T7, R.T7, 8));
  c.push(mips.ori(R.T0, R.ZERO, vals.length * 8));
  c.push(mips.bne(R.T7, R.T0, loopJ - c.length - 1));
  c.push(mips.nop());
  c.push(mips.addiu(R.T6, R.T6, 8));
  c.push(mips.bne(R.T6, R.T0, loopI - c.length - 1));
  c.push(mips.nop());
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c, [[DATA_OFF, dataBuf]]);
}

// ===========================================================================
// 2. JALR indirect-call + JR jump-table hot loop ROM
// ===========================================================================
function buildVr4300JalrRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  const jumpOver = c.length;
  c.push(mips.j(0));
  c.push(mips.nop());

  // 4 distinct indirect callees (separated by NOP padding like GCC/LLVM output!)
  const fnAddrs = [];
  // fn0: v0 = (a0 * 3 + a1) ^ 0x5555
  fnAddrs.push(ENTRY + c.length * 4);
  c.push(mips.sll(R.V0, R.A0, 1));
  c.push(mips.addu(R.V0, R.V0, R.A0));
  c.push(mips.addu(R.V0, R.V0, R.A1));
  c.push(mips.jr(R.RA));
  c.push(mips.xori(R.V0, R.V0, 0x5555)); // non-NOP delay slot!
  c.push(mips.nop());
  c.push(mips.nop());

  // fn1: v0 = (a0 ^ a1) + (a0 >> 3) + 17
  fnAddrs.push(ENTRY + c.length * 4);
  c.push(mips.xor(R.V0, R.A0, R.A1));
  c.push(mips.srl(R.T4, R.A0, 3));
  c.push(mips.addu(R.V0, R.V0, R.T4));
  c.push(mips.jr(R.RA));
  c.push(mips.addiu(R.V0, R.V0, 17));
  c.push(mips.nop());

  // fn2: v0 = (a0 - a1) ^ (a1 << 2)
  fnAddrs.push(ENTRY + c.length * 4);
  c.push(mips.subu(R.V0, R.A0, R.A1));
  c.push(mips.sll(R.T4, R.A1, 2));
  c.push(mips.jr(R.RA));
  c.push(mips.xor(R.V0, R.V0, R.T4));
  c.push(mips.nop());
  c.push(mips.nop());

  // fn3: v0 = (a0 + a1) ^ (a0 << 1) + 99
  fnAddrs.push(ENTRY + c.length * 4);
  c.push(mips.addu(R.V0, R.A0, R.A1));
  c.push(mips.sll(R.T4, R.A0, 1));
  c.push(mips.xor(R.V0, R.V0, R.T4));
  c.push(mips.jr(R.RA));
  c.push(mips.addiu(R.V0, R.V0, 99));

  // Main code
  const mainIdx = c.length;
  c[jumpOver] = mips.j(ENTRY + mainIdx * 4);

  // Store function pointer table (vtable) at 0x8002_0000
  c.push(mips.lui(R.S0, 0x8002));
  for (let i = 0; i < 4; i++) {
    c.push(mips.lui(R.T0, (fnAddrs[i] >>> 16) & 0xffff));
    c.push(mips.ori(R.T0, R.T0, fnAddrs[i] & 0xffff));
    c.push(mips.sw(R.T0, i * 4, R.S0));
  }
  // Store jump-table arms at 0x8002_0040 (patched below)
  const jtPatchStart = c.length;
  for (let i = 0; i < 4; i++) {
    c.push(mips.lui(R.T0, 0));
    c.push(mips.ori(R.T0, R.T0, 0));
    c.push(mips.sw(R.T0, 0x40 + i * 4, R.S0));
  }
  c.push(mips.lui(R.S1, 0x8002));
  c.push(mips.ori(R.S1, R.S1, 0x0100)); // output array
  c.push(mips.ori(R.S2, R.ZERO, 0x1234));
  c.push(mips.ori(R.S3, R.ZERO, 0x4321));

  const outer = c.length;
  c.push(mips.ori(R.T0, R.ZERO, 256));
  c.push(mips.or(R.T1, R.S1, R.ZERO));
  const inner = c.length;
  // Pick vtable entry via (S2 & 3) * 4 -> JALR $ra, $t9
  c.push(mips.andi(R.T2, R.S2, 3));
  c.push(mips.sll(R.T2, R.T2, 2));
  c.push(mips.addu(R.T3, R.S0, R.T2));
  c.push(mips.lw(R.T9, 0, R.T3));
  c.push(mips.or(R.A0, R.S2, R.ZERO));
  c.push(mips.jalr(R.RA, R.T9));
  c.push(mips.addu(R.A1, R.S3, R.T0)); // delay slot sets A1!
  c.push(mips.addu(R.S2, R.S2, R.V0));

  // Also test JALR with rd == rs ($t9) on fn0!
  c.push(mips.lw(R.T9, 0, R.S0));
  c.push(mips.or(R.A0, R.V0, R.ZERO));
  c.push(mips.jalr(R.T9, R.T9)); // saves return addr in $t9!
  c.push(mips.or(R.RA, R.T9, R.ZERO)); // delay slot copies new $t9 into $ra!
  c.push(mips.xor(R.S3, R.S3, R.V0));

  // Switch dispatch via JR $t5 using jump table at 0x8002_0040
  c.push(mips.andi(R.T2, R.S3, 3));
  c.push(mips.sll(R.T2, R.T2, 2));
  c.push(mips.addu(R.T3, R.S0, R.T2));
  c.push(mips.lw(R.T5, 0x40, R.T3));
  c.push(mips.jr(R.T5));
  c.push(mips.nop());

  const armAddrs = [];
  const mergeJumps = [];
  for (let arm = 0; arm < 4; arm++) {
    armAddrs.push(ENTRY + c.length * 4);
    c.push(mips.addiu(R.S2, R.S2, 11 + arm * 7));
    c.push(mips.xori(R.S3, R.S3, 0x1111 * (arm + 1)));
    mergeJumps.push(c.length);
    c.push(mips.j(0));
    c.push(mips.nop());
  }
  const mergeAddr = ENTRY + c.length * 4;
  for (const jIdx of mergeJumps) c[jIdx] = mips.j(mergeAddr);
  for (let i = 0; i < 4; i++) {
    c[jtPatchStart + i * 3] = mips.lui(R.T0, (armAddrs[i] >>> 16) & 0xffff);
    c[jtPatchStart + i * 3 + 1] = mips.ori(R.T0, R.T0, armAddrs[i] & 0xffff);
  }

  c.push(mips.sw(R.S2, 0, R.T1));
  c.push(mips.sw(R.S3, 4, R.T1));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 8));
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

// ===========================================================================
// 3. TLB-mapped KUSEG data load/store hot loop ROM (4K + 64K pages + remap!)
// ===========================================================================
function emitTlbWrite(c, index, pageMask, vpn2Addr, pfn0Phys, pfn1Phys, dirty0 = 1, dirty1 = 1) {
  // Index
  c.push(mips.ori(R.T0, R.ZERO, index));
  c.push(mips.mtc0(R.T0, 0));
  // PageMask
  c.push(mips.lui(R.T0, (pageMask >>> 16) & 0xffff));
  c.push(mips.ori(R.T0, R.T0, pageMask & 0xffff));
  c.push(mips.mtc0(R.T0, 5));
  // EntryHi (ASID=0)
  c.push(mips.lui(R.T0, (vpn2Addr >>> 16) & 0xffff));
  c.push(mips.ori(R.T0, R.T0, vpn2Addr & 0xffff));
  c.push(mips.mtc0(R.T0, 10));
  // EntryLo0: (PFN << 6) | (C=3 << 3) | (D << 2) | (V=1 << 1) | G=1
  const lo0 = (((pfn0Phys >>> 12) << 6) | (3 << 3) | (dirty0 << 2) | 3) >>> 0;
  c.push(mips.lui(R.T0, (lo0 >>> 16) & 0xffff));
  c.push(mips.ori(R.T0, R.T0, lo0 & 0xffff));
  c.push(mips.mtc0(R.T0, 2));
  // EntryLo1
  const lo1 = (((pfn1Phys >>> 12) << 6) | (3 << 3) | (dirty1 << 2) | 3) >>> 0;
  c.push(mips.lui(R.T0, (lo1 >>> 16) & 0xffff));
  c.push(mips.ori(R.T0, R.T0, lo1 & 0xffff));
  c.push(mips.mtc0(R.T0, 3));
  c.push(mips.tlbwi());
}

function buildVr4300TlbKusegRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  // Enable COP1 so LDC1/SDC1 on KUSEG work too
  c.push(mips.lui(R.T0, 0x2400));
  c.push(mips.mtc0(R.T0, 12));

  // Entry 0: 4 KiB pair: KUSEG 0x0010_0000 -> phys 0x0003_0000, 0x0010_1000 -> phys 0x0003_1000
  emitTlbWrite(c, 0, 0x0000_0000, 0x0010_0000, 0x0003_0000, 0x0003_1000);
  // Entry 1: 4 KiB pair: KUSEG 0x0010_2000 -> phys 0x0003_2000, 0x0010_3000 -> phys 0x0003_3000
  emitTlbWrite(c, 1, 0x0000_0000, 0x0010_2000, 0x0003_2000, 0x0003_3000);
  // Entry 2: 64 KiB pair (PageMask=0x0001_E000): 0x0020_0000 -> phys 0x0004_0000, 0x0021_0000 -> phys 0x0005_0000
  emitTlbWrite(c, 2, 0x0001_E000, 0x0020_0000, 0x0004_0000, 0x0005_0000);

  c.push(mips.lui(R.S0, 0x0010)); // KUSEG 4K buffer
  c.push(mips.lui(R.S1, 0x0020)); // KUSEG 64K buffer
  c.push(mips.ori(R.S2, R.ZERO, 0x1357));
  c.push(mips.ori(R.S3, R.ZERO, 0)); // outer counter for periodic TLB remap

  const outer = c.length;
  // Every 8 outer iterations, toggle Entry 1 mapping between phys 0x32000/0x33000 and 0x34000/0x35000!
  c.push(mips.addiu(R.S3, R.S3, 1));
  c.push(mips.andi(R.T6, R.S3, 7));
  const skipRemap = c.length;
  c.push(mips.bne(R.T6, R.ZERO, 0));
  c.push(mips.nop());
  c.push(mips.andi(R.T7, R.S3, 8));
  const mapAlt = c.length;
  c.push(mips.bne(R.T7, R.ZERO, 0));
  c.push(mips.nop());
  emitTlbWrite(c, 1, 0x0000_0000, 0x0010_2000, 0x0003_2000, 0x0003_3000);
  const doneRemap1 = c.length;
  c.push(mips.j(0));
  c.push(mips.nop());
  const altIdx = c.length;
  c[mapAlt] = mips.bne(R.T7, R.ZERO, altIdx - mapAlt - 1);
  emitTlbWrite(c, 1, 0x0000_0000, 0x0010_2000, 0x0003_4000, 0x0003_5000);
  const afterRemap = c.length;
  c[skipRemap] = mips.bne(R.T6, R.ZERO, afterRemap - skipRemap - 1);
  c[doneRemap1] = mips.j(ENTRY + afterRemap * 4);

  // Hot loop hammering KUSEG loads/stores across 4K + 64K pages!
  c.push(mips.ori(R.T0, R.ZERO, 256));
  c.push(mips.or(R.T1, R.S0, R.ZERO)); // 0x0010_0000
  c.push(mips.or(R.T2, R.S1, R.ZERO)); // 0x0020_0000
  const inner = c.length;
  c.push(mips.lw(R.T3, 0, R.T1));
  c.push(mips.lw(R.T4, 0x2000, R.T1)); // crosses into Entry 1 (remapped!)
  c.push(mips.addu(R.T3, R.T3, R.T4));
  c.push(mips.xor(R.T3, R.T3, R.S2));
  c.push(mips.sw(R.T3, 0, R.T1));
  c.push(mips.sh(R.T3, 4, R.T1));
  c.push(mips.lhu(R.T5, 4, R.T1));
  c.push(mips.sb(R.T5, 6, R.T1));
  c.push(mips.lb(R.T6, 6, R.T1));
  c.push(mips.addu(R.S2, R.S2, R.T6));
  // 64K page loads/stores + LDC1/SDC1/LWC1/SWC1
  c.push(mips.ld(R.T7, 0, R.T2));
  c.push(mips.addu(R.T7, R.T7, R.S2));
  c.push(mips.sd(R.T7, 0, R.T2));
  c.push(mips.ldc1(2, 0, R.T2));
  c.push(mips.sdc1(2, 0x1000, R.T1));
  c.push(mips.lwc1(4, 8, R.T2));
  c.push(mips.swc1(4, 8, R.T1));
  c.push(mips.lw(R.A0, 0, R.T2));
  c.push(mips.xor(R.A0, R.A0, R.T3));
  c.push(mips.sw(R.A0, 0x2000, R.T1));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.addiu(R.T1, R.T1, 16));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T2, R.T2, 32)); // delay slot
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

// ===========================================================================
// 4. Multi-chunk (>128-block) hot loop ROM (chain of 140 small basic blocks!)
// ===========================================================================
function buildVr4300MultiChunkRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  c.push(mips.lui(R.S0, 0x8002));
  c.push(mips.ori(R.S1, R.ZERO, 0x1234));
  c.push(mips.ori(R.S2, R.ZERO, 0x5678));

  // Build 144 basic blocks (~1000 instructions < 4 KiB) in 4 consecutive hot loops (36 blocks each)
  // so total selected blocks > 128 and exercises multi-chunk cross-chunk handoff!
  const outer = c.length;
  for (let loopIdx = 0; loopIdx < 4; loopIdx++) {
    c.push(mips.ori(R.T0, R.ZERO, 20));
    const loopHdr = c.length;
    // 18 diamond branches = 36 basic blocks per loop (<= 32? keep 15 diamonds = 30 blocks per loop -> 4*30 = 120, wait 5 loops * 28 = 140 blocks!)
    for (let d = 0; d < 14; d++) {
      c.push(mips.andi(R.T1, R.S1, 1 << (d & 7)));
      c.push(mips.beq(R.T1, R.ZERO, 2)); // skip 2 insns -> creates 2 basic blocks!
      c.push(mips.addiu(R.S1, R.S1, 3 + d + loopIdx)); // delay slot
      c.push(mips.xor(R.S2, R.S2, R.S1));
      c.push(mips.addiu(R.S2, R.S2, 7 + d));
    }
    c.push(mips.sw(R.S2, loopIdx * 4, R.S0));
    c.push(mips.addiu(R.T0, R.T0, -1));
    c.push(mips.bne(R.T0, R.ZERO, loopHdr - c.length - 1));
    c.push(mips.addu(R.S1, R.S1, R.S2));
  }
  // Add a 5th loop (28 more blocks -> 5 * 29 = 145 blocks total -> triggers 2 chunks!)
  c.push(mips.ori(R.T0, R.ZERO, 20));
  const loopHdr5 = c.length;
  for (let d = 0; d < 14; d++) {
    c.push(mips.andi(R.T1, R.S2, 1 << (d & 7)));
    c.push(mips.beq(R.T1, R.ZERO, 2));
    c.push(mips.addiu(R.S2, R.S2, 5 + d));
    c.push(mips.xor(R.S1, R.S1, R.S2));
    c.push(mips.addiu(R.S1, R.S1, 11 + d));
  }
  c.push(mips.sw(R.S1, 16, R.S0));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, loopHdr5 - c.length - 1));
  c.push(mips.addu(R.S2, R.S2, R.S1));

  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

// ===========================================================================
// 5. Dedicated end-to-end Wasm JIT parity edge-case ROMs (vs interpreter):
//    - jalr_selfmod: JALR delay slot self-modifies callee code after JIT attach
//    - tlb_mod_asid: D=0 read-only L1 hit -> store EXC_MOD trap + ASID switch
//    - fpu_d_traps:  FR=0 mode + subnormal/sNaN/inexact-enable/TRUNC.W.D traps
// ===========================================================================
function emitCop0HandlerInstaller(c, logBaseHi) {
  // Install a tiny general exception handler at physical 0x0000_0180 (0x8000_0180):
  // Logs (Cause, BadVAddr, FCSR, EPC) into K0 buffer (starting at logBaseHi<<16),
  // advances EPC by 4 (or 8 if BD bit 31 set), and ERET!
  const handler = [
    mips.mfc0(R.K1, 13),            // K1 = Cause
    mips.sw(R.K1, 0, R.K0),
    mips.mfc0(R.AT, 8),             // AT = BadVAddr
    mips.sw(R.AT, 4, R.K0),
    mips.cfc1(R.AT, 31),            // AT = FCSR
    mips.sw(R.AT, 8, R.K0),
    mips.mfc0(R.AT, 14),            // AT = EPC
    mips.sw(R.AT, 12, R.K0),
    mips.addiu(R.K0, R.K0, 16),
    mips.andi(R.K0, R.K0, 0x0FFF),  // wrap log within 4 KiB
    mips.lui(R.K1, logBaseHi),
    mips.or(R.K0, R.K0, R.K1),
    mips.mfc0(R.K1, 13),
    mips.srl(R.K1, R.K1, 31),       // BD bit
    mips.sll(R.K1, R.K1, 2),        // +4 if BD
    mips.addiu(R.K1, R.K1, 4),      // +4 (+8 if BD)
    mips.addu(R.AT, R.AT, R.K1),
    mips.mtc0(R.AT, 14),            // EPC += 4 (or 8)
    mips.eret(),
  ];
  c.push(mips.lui(R.K0, logBaseHi));
  c.push(mips.lui(R.T8, 0x8000));
  // Also trampoline TLB Refill vector (0x8000_0000) -> general handler (0x8000_0180).
  const jGeneral = mips.j(0x8000_0180);
  c.push(mips.lui(R.T9, (jGeneral >>> 16) & 0xffff));
  c.push(mips.ori(R.T9, R.T9, jGeneral & 0xffff));
  c.push(mips.sw(R.T9, 0x000, R.T8));
  c.push(mips.sw(R.ZERO, 0x004, R.T8));
  for (let i = 0; i < handler.length; i++) {
    const w = handler[i];
    c.push(mips.lui(R.T9, (w >>> 16) & 0xffff));
    c.push(mips.ori(R.T9, R.T9, w & 0xffff));
    c.push(mips.sw(R.T9, 0x180 + i * 4, R.T8));
  }
}

function buildJalrSelfModRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  const jumpOver = c.length;
  c.push(mips.j(0));
  c.push(mips.nop());

  // Callee at calleeAddr: `addiu v0, a0, 1; jr ra; nop`
  // After frame ~8 (when JIT is active!), JALR's delay slot patches `addiu v0, a0, 1`
  // to `addiu v0, a0, 99`!
  const calleeAddr = ENTRY + c.length * 4;
  c.push(mips.addiu(R.V0, R.A0, 1));
  c.push(mips.jr(R.RA));
  c.push(mips.nop());
  c.push(mips.nop());

  const mainIdx = c.length;
  c[jumpOver] = mips.j(ENTRY + mainIdx * 4);
  c.push(mips.lui(R.S0, 0x8002)); // scratch / log
  c.push(mips.lui(R.S1, (calleeAddr >>> 16) & 0xffff));
  c.push(mips.ori(R.S1, R.S1, calleeAddr & 0xffff));
  c.push(mips.ori(R.S2, R.ZERO, 0)); // outer counter
  c.push(mips.ori(R.S3, R.ZERO, 0)); // accumulator
  const patchedInsn = mips.addiu(R.V0, R.A0, 99);
  c.push(mips.lui(R.S4, (patchedInsn >>> 16) & 0xffff));
  c.push(mips.ori(R.S4, R.S4, patchedInsn & 0xffff));

  const outer = c.length;
  c.push(mips.addiu(R.S2, R.S2, 1));
  c.push(mips.ori(R.T0, R.ZERO, 200));
  // Normally delay slot writes scratch 0x8002_0080; on outer==1200 (after JIT attach!) it writes calleeAddr!
  c.push(mips.ori(R.T2, R.ZERO, 1200));
  c.push(mips.ori(R.T3, R.S0, 0x80)); // default harmless target
  c.push(mips.bne(R.S2, R.T2, 2));
  c.push(mips.nop());
  c.push(mips.or(R.T3, R.S1, R.ZERO)); // patch calleeAddr in JALR delay slot!
  const inner = c.length;
  c.push(mips.or(R.A0, R.T0, R.ZERO));
  c.push(mips.jalr(R.RA, R.S1));
  c.push(mips.sw(R.S4, 0, R.T3)); // JALR delay slot performs the store (self-mod on outer==1200!)
  c.push(mips.addu(R.S3, R.S3, R.V0));
  c.push(mips.sw(R.S3, 0, R.S0));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.nop());
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

function buildTlbModAsidRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  emitCop0HandlerInstaller(c, 0x8005);
  // Enable COP1 (CU1 | FR), clear BEV so general vector is 0x8000_0180
  c.push(mips.lui(R.T0, 0x2400));
  c.push(mips.mtc0(R.T0, 12));

  // Entry 0: 4K pair at 0x0010_0000: page0 writable (D=1), page1 read-only (D=0)!
  emitTlbWrite(c, 0, 0x0000_0000, 0x0010_0000, 0x0003_0000, 0x0003_1000, 1, 0);
  // Entry 1: non-global ASID=3 at 0x0010_2000 -> phys 0x0003_2000 (D=1, V=1, G=0)
  c.push(mips.ori(R.T0, R.ZERO, 1));
  c.push(mips.mtc0(R.T0, 0));
  c.push(mips.mtc0(R.ZERO, 5));
  c.push(mips.lui(R.T0, 0x0010));
  c.push(mips.ori(R.T0, R.T0, 0x2003)); // VPN2=0x0010_2000, ASID=3
  c.push(mips.mtc0(R.T0, 10));
  const loAsid = (((0x0003_2000 >>> 12) << 6) | (3 << 3) | (1 << 2) | 2) >>> 0; // G=0!
  c.push(mips.ori(R.T0, R.ZERO, loAsid & 0xffff));
  c.push(mips.mtc0(R.T0, 2));
  c.push(mips.mtc0(R.ZERO, 3)); // lo1 V=0
  c.push(mips.tlbwi());

  c.push(mips.lui(R.S0, 0x0010)); // 0x0010_0000 (D=1), +0x1000 (D=0), +0x2000 (ASID=3)
  c.push(mips.ori(R.S1, R.ZERO, 0));

  const outer = c.length;
  c.push(mips.addiu(R.S1, R.S1, 1));
  // Ensure ASID=3 before inner loop
  c.push(mips.ori(R.T0, R.ZERO, 3));
  c.push(mips.mtc0(R.T0, 10));
  c.push(mips.ori(R.T0, R.ZERO, 128));
  const inner = c.length;
  // Read writable page0, read read-only page1 (caches D=0 in L1!), read ASID=3 page2
  c.push(mips.lw(R.T1, 0, R.S0));
  c.push(mips.lw(R.T2, 0x1000, R.S0));
  c.push(mips.lw(R.T3, 0x2000, R.S0));
  c.push(mips.addu(R.T1, R.T1, R.T2));
  c.push(mips.xor(R.T1, R.T1, R.T3));
  c.push(mips.addiu(R.T1, R.T1, 1));
  c.push(mips.sw(R.T1, 0, R.S0));
  c.push(mips.sw(R.T1, 0x2000, R.S0));
  // Every 64th inner step, store to D=0 page1 -> must side-exit from L1 hit and take EXC_MOD!
  c.push(mips.andi(R.T4, R.T0, 63));
  c.push(mips.bne(R.T4, R.ZERO, 2));
  c.push(mips.nop());
  c.push(mips.sw(R.T1, 0x1000, R.S0)); // triggers EXC_MOD!
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.nop());
  // Switch ASID to 5 (invalidates non-global ASID=3 Entry 1!) and run a compiled loop
  // accessing both global Entry 0 (0x0010_1000, must hit) AND non-global Entry 1
  // (0x0010_2000, must miss stale L1/L2 and trap via TLB Refill 0x8000_0000 -> 0x8000_0180!).
  c.push(mips.ori(R.T0, R.ZERO, 5));
  c.push(mips.mtc0(R.T0, 10));
  c.push(mips.ori(R.T0, R.ZERO, 8));
  const asidNegLoop = c.length;
  c.push(mips.lw(R.T5, 0x1000, R.S0)); // Global Entry 0 STILL hits!
  c.push(mips.lw(R.T6, 0x2000, R.S0)); // Non-global ASID=3 Entry 1 MUST trap (TLBL refill)!
  c.push(mips.addu(R.T5, R.T5, R.T6));
  c.push(mips.sw(R.T5, 4, R.S0));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, asidNegLoop - c.length - 1));
  c.push(mips.nop());
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

// Regression ROM for misaligned JALR target (`-1` = 0xFFFF_FFFF_FFFF_FFFF and `-3` = 0xFFFF_FFFF_FFFF_FFFD):
// Warms up in a compiled JALR loop for >1000 outer iterations (well past JIT attach), then redirects
// `$t9` to `badTargetImm` (sign-extended -1 or -3) with a non-NOP delay slot writing 0xCAFE_1234 to RAM.
function buildJalrMisalignedRom(badTargetImm) {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  const jumpOver = c.length;
  c.push(mips.j(0));
  c.push(mips.nop());

  const calleeAddr = ENTRY + c.length * 4;
  c.push(mips.addiu(R.V0, R.A0, 3));
  c.push(mips.jr(R.RA));
  c.push(mips.nop());
  c.push(mips.nop());

  const mainIdx = c.length;
  c[jumpOver] = mips.j(ENTRY + mainIdx * 4);
  c.push(mips.lui(R.S0, 0x8002));
  c.push(mips.lui(R.S1, (calleeAddr >>> 16) & 0xffff));
  c.push(mips.ori(R.S1, R.S1, calleeAddr & 0xffff));
  c.push(mips.ori(R.S2, R.ZERO, 0));
  c.push(mips.ori(R.S3, R.ZERO, 0));
  c.push(mips.lui(R.S4, 0xCAFE));
  c.push(mips.ori(R.S4, R.S4, 0x1234));
  c.push(mips.addiu(R.S5, R.ZERO, badTargetImm)); // sign-extended -1 or -3!

  const outer = c.length;
  c.push(mips.addiu(R.S2, R.S2, 1));
  c.push(mips.ori(R.T0, R.ZERO, 200));
  c.push(mips.ori(R.T2, R.ZERO, 1200)); // triggers well after JIT attach!
  c.push(mips.or(R.T9, R.S1, R.ZERO));
  c.push(mips.or(R.T3, R.ZERO, R.ZERO));
  c.push(mips.bne(R.S2, R.T2, 3));
  c.push(mips.nop());
  c.push(mips.or(R.T9, R.S5, R.ZERO)); // misaligned target (-1 or -3)!
  c.push(mips.or(R.T3, R.S4, R.ZERO)); // sentinel written in JALR delay slot!
  const inner = c.length;
  c.push(mips.or(R.A0, R.T0, R.ZERO));
  c.push(mips.jalr(R.RA, R.T9));
  c.push(mips.sw(R.T3, 0x20, R.S0)); // delay slot MUST complete before Fault 3 at bad target!
  c.push(mips.addu(R.S3, R.S3, R.V0));
  c.push(mips.sw(R.S3, 0, R.S0));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.nop());
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

function buildFpuDTrapsFr0Rom() {
  const ENTRY = 0x8000_0400;
  const DATA_OFF = 0x4000;
  const DATA_ADDR = ENTRY + DATA_OFF;
  const vals = [
    0x3FF0_0000_0000_0000n, // [0] 1.0
    0x3FD5_5555_5555_5555n, // [1] 1/3
    0x0000_0000_0000_0001n, // [2] subnormal (raises E!)
    0x7FF8_0000_0000_0001n, // [3] sNaN (raises E!)
    0x41E0_0000_0000_0000n, // [4] +2^31 (TRUNC.W.D raises E!)
    0xC1E0_0000_0000_0000n, // [5] -2^31 (TRUNC.W.D exact!)
    0x7FF7_FFFF_FFFF_FFFFn, // [6] qNaN
    0x0010_0000_0000_0000n, // [7] min normal
  ];
  const dataBuf = Buffer.alloc(vals.length * 8);
  for (let i = 0; i < vals.length; i++) dataBuf.writeBigUInt64BE(vals[i], i * 8);

  const c = [];
  emitViSetup(c);
  emitCop0HandlerInstaller(c, 0x8006);
  // Enable COP1 with FR=0! (CU1 = 0x2000_0000, FR = 0)
  c.push(mips.lui(R.T0, 0x2000));
  c.push(mips.mtc0(R.T0, 12));
  c.push(mips.lui(R.S0, (DATA_ADDR >>> 16) & 0xffff));
  c.push(mips.ori(R.S0, R.S0, DATA_ADDR & 0xffff));
  c.push(mips.lui(R.S1, 0x8002));
  c.push(mips.ori(R.S2, R.ZERO, 0));

  const outer = c.length;
  c.push(mips.addiu(R.S2, R.S2, 1));
  c.push(mips.ori(R.T0, R.ZERO, 128));
  c.push(mips.ldc1(2, 0, R.S0));   // f2 = 1.0
  c.push(mips.ldc1(4, 8, R.S0));   // f4 = 1/3
  c.push(mips.ldc1(6, 16, R.S0));  // f6 = subnormal
  c.push(mips.ldc1(8, 24, R.S0));  // f8 = sNaN
  c.push(mips.ldc1(10, 32, R.S0)); // f10 = +2^31
  c.push(mips.ldc1(12, 40, R.S0)); // f12 = -2^31
  // Clear enables (RN)
  c.push(mips.ctc1(R.ZERO, 31));
  const inner = c.length;
  c.push(mips.add_d(14, 2, 4));
  c.push(mips.mul_d(16, 14, 4));
  c.push(mips.div_d(18, 16, 2));
  c.push(mips.trunc_w_d(20, 12)); // -2^31 exact in FR=0!
  c.push(mips.mfc1(R.T1, 20));
  c.push(mips.sw(R.T1, 0, R.S1));
  c.push(mips.sdc1(18, 8, R.S1));
  // Every 64th iteration: trigger subnormal trap, sNaN trap, TRUNC overflow trap, and inexact-enable trap!
  c.push(mips.andi(R.T2, R.T0, 63));
  c.push(mips.bne(R.T2, R.ZERO, 11));
  c.push(mips.nop());
  c.push(mips.add_d(22, 2, 6));   // subnormal -> FPE E
  c.push(mips.mul_d(22, 2, 8));   // sNaN -> FPE E
  c.push(mips.trunc_w_d(22, 10)); // +2^31 -> FPE E
  c.push(mips.ori(R.T3, R.ZERO, 0x80)); // enable EXC_INEXACT!
  c.push(mips.ctc1(R.T3, 31));
  c.push(mips.div_d(22, 2, 4));   // inexact -> FPE I!
  c.push(mips.cvt_s_d(22, 4));    // inexact -> FPE I!
  c.push(mips.trunc_w_d(22, 4));  // inexact -> FPE I!
  c.push(mips.ctc1(R.ZERO, 31));
  c.push(mips.sdc1(22, 16, R.S1));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.nop());
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c, [[DATA_OFF, dataBuf]]);
}

function buildFpuSOpsParityRom() {
  // Exercises SQRT.S, DIV.S (±0 / normal), full-range CVT.S.W (|i| >= 2^24 and i32::MIN),
  // ROUND/TRUNC/CEIL/FLOOR/CVT.W.S across all 4 rounding modes, and inline CTC1!
  const ENTRY = 0x8000_0400;
  const DATA_OFF = 0x4000;
  const DATA_ADDR = ENTRY + DATA_OFF;
  const f32Vals = [
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x3F80_0000, // +1.0
    0x4000_0000, // +2.0 (odd exp sqrt)
    0x4049_0FDB, // pi
    0xBF40_0000, // -0.75
    0xC020_0000, // -2.5 (tie-to-even!)
    0x4060_0000, // +3.5 (tie-to-even!)
    0x4B00_0001, // 2^23 + 1
    0x4EFF_FFFF, // near 2^31
    0xCF00_0000, // -2^31 exact
    0x0080_0000, // min normal
    0x7F7F_FFFF, // max normal
    0x3E80_0001, // 0.25 + 1 ULP
    0x3FC0_0000, // 1.5
    0xBF80_0000, // -1.0
  ];
  const i32Vals = [
    0, 1, -1, 16777215, 16777216, 16777217, 16777218, 16777219,
    0x7FFF_FFFF, -0x7FFF_FFFF, -0x8000_0000, 0x0100_0003,
    -0x0100_0003, 0x4000_0040, -0x4000_0040, 0x1234_5679,
  ];
  const dataBuf = Buffer.alloc((f32Vals.length + i32Vals.length) * 4);
  for (let i = 0; i < f32Vals.length; i++) dataBuf.writeUInt32BE(f32Vals[i] >>> 0, i * 4);
  for (let i = 0; i < i32Vals.length; i++) dataBuf.writeInt32BE(i32Vals[i] | 0, (f32Vals.length + i) * 4);

  const c = [];
  emitViSetup(c);
  c.push(mips.lui(R.T0, 0x2400)); // CU1 | FR
  c.push(mips.mtc0(R.T0, 12));
  c.push(mips.lui(R.S0, (DATA_ADDR >>> 16) & 0xffff));
  c.push(mips.ori(R.S0, R.S0, DATA_ADDR & 0xffff));
  c.push(mips.lui(R.S1, 0x8003)); // output log
  c.push(mips.ori(R.S2, R.ZERO, 0)); // rounding mode

  const outer = c.length;
  c.push(mips.addiu(R.S2, R.S2, 1));
  c.push(mips.andi(R.T3, R.S2, 3));
  c.push(mips.lui(R.T4, 0x0100)); // FS = 1
  c.push(mips.or(R.T3, R.T3, R.T4));
  c.push(mips.ctc1(R.T3, 31));
  c.push(mips.ori(R.T0, R.ZERO, 0));
  c.push(mips.ori(R.T1, R.ZERO, 16));

  const inner = c.length;
  c.push(mips.sll(R.T2, R.T0, 2));
  c.push(mips.addu(R.T5, R.S0, R.T2));
  c.push(mips.lwc1(2, 0, R.T5));  // f2 = f32Vals[i]
  c.push(mips.lwc1(4, 64, R.T5)); // f4 = i32Vals[i]
  c.push(mips.lwc1(6, 12, R.S0)); // f6 = +2.0 (nonzero divisor)
  // Full-range CVT.S.W + FCSR
  c.push(mips.cvt_s_w(8, 4));
  c.push(mips.cfc1(R.T6, 31));
  c.push(mips.swc1(8, 0, R.S1));
  c.push(mips.sw(R.T6, 4, R.S1));
  // ROUND/TRUNC/CEIL/FLOOR/CVT.W.S
  c.push(mips.round_w_s(10, 2));
  c.push(mips.swc1(10, 8, R.S1));
  c.push(mips.trunc_w_s(10, 2));
  c.push(mips.swc1(10, 12, R.S1));
  c.push(mips.ceil_w_s(10, 2));
  c.push(mips.swc1(10, 16, R.S1));
  c.push(mips.floor_w_s(10, 2));
  c.push(mips.swc1(10, 20, R.S1));
  c.push(mips.cvt_w_s(10, 2));
  c.push(mips.cfc1(R.T6, 31));
  c.push(mips.swc1(10, 24, R.S1));
  c.push(mips.sw(R.T6, 28, R.S1));
  // DIV.S (including ±0 / +2.0 exact zero fast path)
  c.push(mips.div_s(12, 2, 6));
  c.push(mips.cfc1(R.T6, 31));
  c.push(mips.swc1(12, 32, R.S1));
  c.push(mips.sw(R.T6, 36, R.S1));
  // SQRT.S on |f2| (use ABS.S = funct 5 via mask or only non-negative via f8 = |f2|)
  c.push(((17 << 26) | (16 << 21) | (2 << 11) | (14 << 6) | 5) >>> 0); // ABS.S f14, f2
  c.push(mips.sqrt_s(16, 14));
  c.push(mips.cfc1(R.T6, 31));
  c.push(mips.swc1(16, 40, R.S1));
  c.push(mips.sw(R.T6, 44, R.S1));
  c.push(mips.addiu(R.T0, R.T0, 1));
  c.push(mips.bne(R.T0, R.T1, inner - c.length - 1));
  c.push(mips.addiu(R.S1, R.S1, 48));
  c.push(mips.lui(R.S1, 0x8003));
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c, [[DATA_OFF, dataBuf]]);
}

// Mixed `.text+.data` watched-page fast-path + exact SMC invalidation parity ROM:
// Code lives in sub-block 1 (`0x8000_0400..0x8000_0500`), hot `.data` lives in
// sub-block 3 (`0x8000_0C00..0x8000_0FF8`) on the SAME 4 KiB physical page 0.
// Every inner iteration commits inline stores to sub-block 3 via `$t1` and `$t5`;
// on `outer == 2000` (well after JIT attaches), `$t5` is pointed at the compiled
// instruction `patchTargetIdx` in sub-block 1 so the compiled `sw` itself hits the
// watched-code bitmap and triggers mid-JIT SMC invalidation (`exits[6] > 0`).
function buildMixedPageSmcRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  const patchedWord = mips.addiu(R.S2, R.S2, 31);
  c.push(mips.lui(R.S0, 0x8000));
  c.push(mips.ori(R.S0, R.S0, 0x0C00)); // .data in sub-block 3 of physical page 0
  c.push(mips.lui(R.S3, 0x8000));
  c.push(mips.ori(R.S3, R.S3, 0x0FF0)); // safe scratch slot in sub-block 3
  c.push(mips.lui(R.T4, (patchedWord >>> 16) & 0xffff));
  c.push(mips.ori(R.T4, R.T4, patchedWord & 0xffff));
  c.push(mips.ori(R.S1, R.ZERO, 0));    // outer loop counter
  c.push(mips.ori(R.S2, R.ZERO, 0x1357));

  const outer = c.length;
  c.push(mips.addiu(R.S1, R.S1, 1));
  c.push(mips.ori(R.T0, R.ZERO, 120));
  c.push(mips.or(R.T1, R.S0, R.ZERO));
  c.push(mips.or(R.T5, R.S3, R.ZERO));  // default target: safe .data in sub-block 3
  c.push(mips.ori(R.T3, R.ZERO, 2000));
  const skipSmc = c.length;
  c.push(mips.bne(R.S1, R.T3, 0));
  c.push(mips.nop());
  const patchLoadIdx = c.length;
  c.push(mips.lui(R.T5, 0x8000));       // patched below to point at patchTargetIdx
  c.push(mips.ori(R.T5, R.T5, 0));
  const afterSmc = c.length;
  c[skipSmc] = mips.bne(R.S1, R.T3, afterSmc - skipSmc - 1);

  const inner = c.length;
  const patchTargetIdx = c.length;
  c.push(mips.addiu(R.S2, R.S2, 7));    // patched to `addiu s2, s2, 31` mid-JIT on outer == 2000!
  c.push(mips.sw(R.S2, 0, R.T1));
  c.push(mips.sb(R.S2, 4, R.T1));
  c.push(mips.sh(R.S2, 6, R.T1));
  c.push(mips.sw(R.T4, 0, R.T5));       // compiled store: safe sub-block 3 normally, SMC on outer == 2000!
  c.push(mips.or(R.T5, R.S3, R.ZERO));  // reset to safe slot after first iter
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 8));

  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());

  const patchAddr = ENTRY + patchTargetIdx * 4;
  c[patchLoadIdx] = mips.lui(R.T5, (patchAddr >>> 16) & 0xffff);
  c[patchLoadIdx + 1] = mips.ori(R.T5, R.T5, patchAddr & 0xffff);
  return makeCartRom(ENTRY, c);
}

// Inline `MFC0 STATUS`/`COUNT`/`COMPARE`/`CAUSE` + `MTC0 STATUS` parity ROM:
// Exercises `osSetIntMask()` save/mask/restore + `MFC0 COUNT` inside a hot compiled loop
// and verifies bit-exact parity of COUNT deltas, STATUS updates, and RAM log vs interpreter.
function buildCop0StatusCountRom() {
  const ENTRY = 0x8000_0400;
  const c = [];
  emitViSetup(c);
  // Enable CU1 | FR | IE (0x2400_0001)
  c.push(mips.lui(R.T0, 0x2400));
  c.push(mips.ori(R.T0, R.T0, 0x0001));
  c.push(mips.mtc0(R.T0, 12));
  c.push(mips.lui(R.S0, 0x8002));
  c.push(mips.ori(R.S1, R.ZERO, 0));
  const outer = c.length;
  c.push(mips.ori(R.T0, R.ZERO, 128));
  c.push(mips.or(R.T1, R.S0, R.ZERO));
  const inner = c.length;
  c.push(mips.mfc0(R.T2, 12));      // MFC0 STATUS (inline)
  c.push(mips.addiu(R.T3, R.ZERO, -2));
  c.push(mips.and(R.T3, R.T2, R.T3));
  c.push(mips.mtc0(R.T3, 12));      // MTC0 STATUS (inline mask IE)
  c.push(mips.mfc0(R.T4, 9));       // MFC0 COUNT (inline)
  c.push(mips.mfc0(R.T5, 13));      // MFC0 CAUSE (inline)
  c.push(mips.mtc0(R.T2, 12));      // MTC0 STATUS (inline restore)
  c.push(mips.xor(R.T4, R.T4, R.T5));
  c.push(mips.addu(R.S1, R.S1, R.T4));
  c.push(mips.sw(R.S1, 0, R.T1));
  c.push(mips.sw(R.T2, 4, R.T1));
  c.push(mips.addiu(R.T0, R.T0, -1));
  c.push(mips.bne(R.T0, R.ZERO, inner - c.length - 1));
  c.push(mips.addiu(R.T1, R.T1, 8));
  c.push(mips.j(ENTRY + outer * 4));
  c.push(mips.nop());
  return makeCartRom(ENTRY, c);
}

const ROMS = {
  fpu_d: buildVr4300FpuDoubleRom(),
  fpu_edge: buildVr4300FpuEdgeRom(),
  jalr: buildVr4300JalrRom(),
  tlb_kuseg: buildVr4300TlbKusegRom(),
  multichunk: buildVr4300MultiChunkRom(),
  jalr_selfmod: buildJalrSelfModRom(),
  jalr_misaligned_m1: buildJalrMisalignedRom(-1),
  jalr_misaligned_m3: buildJalrMisalignedRom(-3),
  tlb_mod_asid: buildTlbModAsidRom(),
  fpu_d_traps: buildFpuDTrapsFr0Rom(),
  fpu_s_ops: buildFpuSOpsParityRom(),
  mixed_page_smc: buildMixedPageSmcRom(),
  cop0_status_count: buildCop0StatusCountRom(),
};

function runVr4300(which, name, { enableCpuJit = true, warmup = 14, frames = 30, captureRam = false } = {}) {
  const core = getCore(which);
  const m = loadCart(core, ROMS[name], 4);
  const jit = makeJitHost(core, m, { enableCpuJit, enableRspJit: false });
  core.oc_set_skip_vi?.(m, 1);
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
  let ramCopy = null;
  if (captureRam) {
    const ramPtr = core.oc_ram_ptr(m) >>> 0;
    const ramLen = core.oc_ram_bytes(m) >>> 0;
    ramCopy = new Uint8Array(core.memory.buffer, ramPtr, ramLen).slice();
  }
  const diag = {
    entries: Number(core.oc_cpu_jit_diag(m, 15)),
    refills: Number(core.oc_cpu_jit_diag(m, 16)),
    bridges: Number(core.oc_cpu_jit_diag(m, 17)),
    bridgeSteps: Number(core.oc_cpu_jit_diag(m, 18)),
    aborts: Number(core.oc_cpu_jit_diag(m, 19)),
    hits: Number(core.oc_cpu_jit_diag(m, 0)),
    misses: Number(core.oc_cpu_jit_diag(m, 1)),
    jitSteps: core.oc_cpu_jit_diag(m, 2),
    interpSteps: core.oc_cpu_jit_diag(m, 3),
    pages: Number(core.oc_cpu_jit_diag(m, 4)),
    blocks: Number(core.oc_cpu_jit_diag(m, 5)),
    recompiles: Number(core.oc_cpu_jit_diag(m, 6)),
    exits: Array.from({ length: 8 }, (_, i) => Number(core.oc_cpu_jit_diag(m, 7 + i))),
    cpuAttached: jit.cpuAttached(),
    modBytes: jit.lastCpuModuleBytes(),
  };
  core.oc_free(m);
  return { ms, mips: Number(steps) / (ms / 1000) / 1e6, steps, digest, syncDigest, ramCopy, diag };
}

function runUntilFault(which, name, { enableCpuJit = true, yielding = true, maxFrames = 30 } = {}) {
  const core = getCore(which);
  const m = loadCart(core, ROMS[name], 4);
  const jit = makeJitHost(core, m, { enableCpuJit, enableRspJit: false });
  core.oc_set_skip_vi?.(m, 1);
  let faulted = false;
  let framesRan = 0;
  for (let f = 0; f < maxFrames; f++) {
    framesRan = f + 1;
    if (yielding) {
      jit.attach();
      assert.equal(core.oc_rdp_begin_frame(m, 0, 500_000, 0), 0);
      while (true) {
        const rc = core.oc_rdp_step_chunk(m);
        if (rc === 0) break;
        if (rc < 0) {
          faulted = true;
          break;
        }
        if (rc === 1) core.oc_rdp_queue_clear(m);
        else if (rc === 2) core.oc_rdp_sync_done(m, 0, 0, 0, 0);
      }
      jit.attach();
    } else {
      jit.attach();
      const s = core.oc_step_frame_fast(m, 0, 500_000);
      if (s < 0n || core.oc_fault(m, 0) !== 0n) {
        faulted = true;
      }
      jit.attach();
    }
    if (faulted) break;
  }
  const faultCode = core.oc_fault(m, 0);
  const faultPc = BigInt.asUintN(64, core.oc_fault(m, 1));
  const faultAddr = BigInt.asUintN(64, core.oc_fault(m, 2));
  const digest = core.oc_digest(m);
  const syncDigest = core.oc_sync_digest(m);
  const ramPtr = core.oc_ram_ptr(m) >>> 0;
  const ramLen = core.oc_ram_bytes(m) >>> 0;
  const ramCopy = new Uint8Array(core.memory.buffer, ramPtr, ramLen).slice();
  const sentinel = new DataView(ramCopy.buffer, ramCopy.byteOffset + 0x20020, 4).getUint32(0, false);
  const diag = {
    jitSteps: core.oc_cpu_jit_diag(m, 2),
    blocks: Number(core.oc_cpu_jit_diag(m, 5)),
    exits: Array.from({ length: 8 }, (_, i) => Number(core.oc_cpu_jit_diag(m, 7 + i))),
    cpuAttached: jit.cpuAttached(),
  };
  core.oc_free(m);
  return { faulted, framesRan, faultCode, faultPc, faultAddr, sentinel, digest, syncDigest, ramCopy, diag };
}

// ===========================================================================
// 5. 4-player sunset/out/four.elf rollback benchmark (loaded lazily!)
// ===========================================================================
let cachedFourRom = null;
function getFourRom() {
  if (!cachedFourRom) cachedFourRom = cartridgeImage(readFileSync('sunset/out/four.elf'));
  return cachedFourRom;
}

function benchFourPlayer(which, { yielding = true, ticks = 120 } = {}) {
  const core = getCore(which);
  const m = loadCart(core, getFourRom(), 4);
  const jit = makeJitHost(core, m);
  core.oc_set_skip_vi?.(m, 1);

  const ring = new Array(5).fill(0);
  let lastSnap = 0;
  const stepUs = [];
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
    const snap = core.oc_save_pages(m, lastSnap);
    ring[slot] = snap;
    lastSnap = snap;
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
      lastSnap = ring[t % 5];
      for (let i = t; i < t + 4; i++) {
        if (i !== t) saveAt(i);
        totalSteps += stepOne(i, false);
      }
      recoveryUs.push((performance.now() - r0) * 1000);
      t += 3;
      continue;
    }
    saveAt(t);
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
  const jitBlocks = Number(core.oc_cpu_jit_diag(m, 5));
  for (const s of ring) if (s) core.oc_free_pages(s);
  core.oc_free(m);
  return {
    stepP50: pct(stepUs, 0.5),
    recP50: pct(recoveryUs, 0.5),
    digest,
    syncDigest,
    ramCopy,
    jitSteps,
    jitBlocks,
  };
}

// ===========================================================================
// Driver
// ===========================================================================
const want = (s) => !only || only.has(s);

console.log(`=== Worker E Round-2 VR4300 JIT A/B Benchmark (rounds=${rounds}) ===`);
console.log(`A (base): ${basePath} (${baseBytes.length.toLocaleString()} bytes)`);
console.log(`B (cand): ${candPath} (${candBytes.length.toLocaleString()} bytes, delta ${candBytes.length - baseBytes.length >= 0 ? '+' : ''}${(candBytes.length - baseBytes.length).toLocaleString()} B / ${(((candBytes.length - baseBytes.length) / baseBytes.length) * 100).toFixed(2)}%)\n`);

function residency({ entries, refills, bridges, bridgeSteps, aborts, jitSteps, exits }) {
  // Older cores counted exits but return zero for unknown diagnostic fields.
  // Each completed entry contributes exactly one exit, even if it did no work.
  if (!entries && exits.some(Boolean)) {
    entries = exits.reduce((a, b) => a + b, 0);
    refills = bridges = bridgeSteps = aborts = 'n/a';
  }
  const avg = entries ? (Number(jitSteps) / entries).toFixed(1) : 'n/a';
  return `entries=${entries} refills=${refills} bridges=${bridges} bridge_steps=${bridgeSteps} aborts=${aborts} wasm_steps/entry=${avg}`;
}

const vrBenchSpecs = [
  ['fpu_d', 'VR4300 double-precision FPU loop', 14, 30],
  ['fpu_edge', 'VR4300 FPU.D edge cases (NaN/Inf/±0/RM)', 10, 12],
  ['jalr', 'VR4300 JALR indirect-call + JR jump-table', 14, 30],
  ['tlb_kuseg', 'VR4300 TLB-mapped KUSEG loads/stores + remap', 14, 30],
  ['multichunk', 'VR4300 multi-chunk (>128-block) hot loops', 14, 24],
];

const paritySpecs = [
  ['jalr_selfmod', 'JALR delay-slot self-modifying code', 12, 8],
  ['tlb_mod_asid', 'TLB D=0 EXC_MOD trap + ASID switch', 12, 8],
  ['fpu_d_traps', 'FPU.D FR=0 + subnorm/sNaN/inexact/TRUNC traps', 12, 8],
  ['fpu_s_ops', 'FPU.S SQRT/DIV/CVT.S.W/ROUND..CVT.W.S + inline CTC1', 12, 8],
  ['mixed_page_smc', 'Mixed .text+.data watched-page stores + SMC invalidation', 12, 8],
  ['cop0_status_count', 'Inline MFC0 STATUS/COUNT/CAUSE + MTC0 STATUS', 12, 8],
];

if (want('parity')) {
  for (const [key, title, warmup, frames] of paritySpecs) {
    const refInterp = runVr4300('A', key, { enableCpuJit: false, warmup, frames, captureRam: true });
    const resA = runVr4300('A', key, { enableCpuJit: true, warmup, frames, captureRam: true });
    const resB = runVr4300('B', key, { enableCpuJit: true, warmup, frames, captureRam: true });
    assert.equal(resA.steps, refInterp.steps, `${key} A steps vs interp mismatch`);
    assert.equal(resB.steps, refInterp.steps, `${key} B steps vs interp mismatch`);
    assert.equal(resA.digest, refInterp.digest, `${key} A digest vs interp mismatch`);
    assert.equal(resB.digest, refInterp.digest, `${key} B digest vs interp mismatch`);
    assert.equal(resA.syncDigest, refInterp.syncDigest, `${key} A syncDigest vs interp mismatch`);
    assert.equal(resB.syncDigest, refInterp.syncDigest, `${key} B syncDigest vs interp mismatch`);
    assert.equal(Buffer.compare(resA.ramCopy, refInterp.ramCopy), 0, `${key} A RAM vs interp mismatch`);
    assert.equal(Buffer.compare(resB.ramCopy, refInterp.ramCopy), 0, `${key} B RAM vs interp mismatch`);
    assert(resB.diag.cpuAttached > 0, `${key} candidate JIT failed to attach`);
    assert(resB.diag.blocks > 0, `${key} candidate JIT compiled 0 blocks`);
    assert(resB.diag.jitSteps > 0n, `${key} candidate JIT executed 0 steps`);
    if (key === 'jalr_selfmod' || key === 'mixed_page_smc') {
      assert(resB.diag.exits[6] > 0, `${key} expected mid-JIT self-mod exit`);
    }
    console.log(
      `[parity:${key}] ${title}: PASS (B blocks=${resB.diag.blocks} jitSteps=${resB.diag.jitSteps} ${residency(resB.diag)} exits=[${resB.diag.exits.join(',')}])`
    );
  }
  for (const [key, expectedPc] of [
    ['jalr_misaligned_m1', 0xFFFF_FFFF_FFFF_FFFFn],
    ['jalr_misaligned_m3', 0xFFFF_FFFF_FFFF_FFFDn],
  ]) {
    for (const yielding of [true, false]) {
      const mode = yielding ? 'yielding' : 'step_fast';
      const ref = runUntilFault('B', key, { enableCpuJit: false, yielding });
      const jit = runUntilFault('B', key, { enableCpuJit: true, yielding });
      assert(ref.faulted && jit.faulted, `${key} (${mode}) must fault`);
      assert.equal(ref.faultCode, 3n, `${key} (${mode}) ref expected Fault 3 (Unaligned)`);
      assert.equal(jit.faultCode, 3n, `${key} (${mode}) jit expected Fault 3 (Unaligned)`);
      assert.equal(jit.faultPc, expectedPc, `${key} (${mode}) fault PC mismatch`);
      assert.equal(jit.faultAddr, expectedPc, `${key} (${mode}) fault addr mismatch`);
      assert.equal(jit.faultPc, ref.faultPc, `${key} (${mode}) jit vs ref fault PC mismatch`);
      assert.equal(jit.sentinel, 0xCAFE_1234, `${key} (${mode}) JALR delay slot store missing`);
      assert.equal(jit.digest, ref.digest, `${key} (${mode}) digest vs interp mismatch`);
      assert.equal(jit.syncDigest, ref.syncDigest, `${key} (${mode}) syncDigest vs interp mismatch`);
      assert.equal(Buffer.compare(jit.ramCopy, ref.ramCopy), 0, `${key} (${mode}) RAM vs interp mismatch`);
      assert(jit.diag.cpuAttached > 0, `${key} (${mode}) JIT did not attach`);
      assert(jit.diag.blocks > 0 && jit.diag.jitSteps > 0n, `${key} (${mode}) JIT did not execute`);
      console.log(
        `[parity:${key}:${mode}] JALR to 0x${expectedPc.toString(16)}: PASS (fault=${jit.faultCode} blocks=${jit.diag.blocks} jitSteps=${jit.diag.jitSteps} exits=[${jit.diag.exits.join(',')}])`
      );
    }
  }
  console.log('');
}

for (const [key, title, warmup, frames] of vrBenchSpecs) {
  if (!want(key)) continue;
  // First verify exact interpreter parity (enableCpuJit=false) on A and B against JIT on A and B!
  const refInterp = runVr4300('A', key, { enableCpuJit: false, warmup, frames, captureRam: true });
  const aMips = [];
  const bMips = [];
  let lastA, lastB;
  for (let r = 0; r < rounds; r++) {
    const order = r % 2 === 0 ? ['A', 'B'] : ['B', 'A'];
    const res = {};
    for (const w of order) {
      res[w] = runVr4300(w, key, { enableCpuJit: true, warmup, frames, captureRam: r === 0 });
    }
    assert.equal(res.A.steps, refInterp.steps, `${key} round ${r} A steps vs interp mismatch`);
    assert.equal(res.B.steps, refInterp.steps, `${key} round ${r} B steps vs interp mismatch`);
    assert.equal(res.A.digest, refInterp.digest, `${key} round ${r} A digest vs interp mismatch`);
    assert.equal(res.B.digest, refInterp.digest, `${key} round ${r} B digest vs interp mismatch`);
    assert.equal(res.A.syncDigest, refInterp.syncDigest, `${key} round ${r} A syncDigest vs interp mismatch`);
    assert.equal(res.B.syncDigest, refInterp.syncDigest, `${key} round ${r} B syncDigest vs interp mismatch`);
    if (r === 0) {
      assert.equal(Buffer.compare(res.A.ramCopy, refInterp.ramCopy), 0, `${key} A RAM vs interp mismatch`);
      assert.equal(Buffer.compare(res.B.ramCopy, refInterp.ramCopy), 0, `${key} B RAM vs interp mismatch`);
      assert(res.B.diag.cpuAttached > 0, `${key} candidate JIT failed to attach`);
      assert(res.B.diag.blocks > 0, `${key} candidate JIT compiled 0 blocks`);
      assert(res.B.diag.jitSteps > 0n, `${key} candidate JIT executed 0 steps`);
      if (key === 'multichunk') {
        assert(res.B.diag.blocks > 128, `multichunk expected >128 blocks, got ${res.B.diag.blocks}`);
      }
    }
    aMips.push(res.A.mips);
    bMips.push(res.B.mips);
    lastA = res.A;
    lastB = res.B;
  }
  const medA = median(aMips);
  const medB = median(bMips);
  console.log(`[${key}] ${title}`);
  console.log(`  MIPS:  A=${medA.toFixed(1)}  B=${medB.toFixed(1)}  (${fmtDelta(medA, medB, true)})  [bit-exact RAM+digest vs interp PASS]`);
  console.log(`  A diag: blocks=${lastA.diag.blocks} jitSteps=${lastA.diag.jitSteps} interpSteps=${lastA.diag.interpSteps} ${residency(lastA.diag)} exits=[${lastA.diag.exits.join(',')}]`);
  console.log(`  B diag: blocks=${lastB.diag.blocks} jitSteps=${lastB.diag.jitSteps} interpSteps=${lastB.diag.interpSteps} ${residency(lastB.diag)} exits=[${lastB.diag.exits.join(',')}]`);
}

if (want('four')) {
  for (const [label, yielding] of [['four_yield', true], ['four_fast', false]]) {
    const aStep = [], bStep = [], aRec = [], bRec = [];
    let lastA, lastB;
    for (let r = 0; r < rounds; r++) {
      const order = r % 2 === 0 ? ['A', 'B'] : ['B', 'A'];
      const res = {};
      for (const w of order) res[w] = benchFourPlayer(w, { yielding });
      assert.equal(res.A.digest, res.B.digest, `${label} round ${r} digest mismatch`);
      assert.equal(res.A.syncDigest, res.B.syncDigest, `${label} round ${r} syncDigest mismatch`);
      assert.equal(Buffer.compare(res.A.ramCopy, res.B.ramCopy), 0, `${label} round ${r} RAM mismatch`);
      aStep.push(res.A.stepP50);
      bStep.push(res.B.stepP50);
      aRec.push(res.A.recP50);
      bRec.push(res.B.recP50);
      lastA = res.A;
      lastB = res.B;
    }
    const msA = median(aStep), msB = median(bStep);
    const mrA = median(aRec), mrB = median(bRec);
    console.log(`[${label}] four.elf 4-player (${yielding ? 'yielding' : 'step_fast'}) [bit-exact RAM+digest PASS]`);
    console.log(`  step p50:     A=${msA.toFixed(1)}us  B=${msB.toFixed(1)}us  (${fmtDelta(msA, msB, false)})`);
    console.log(`  recovery p50: A=${mrA.toFixed(1)}us  B=${mrB.toFixed(1)}us  (${fmtDelta(mrA, mrB, false)})`);
    console.log(`  A jit: blocks=${lastA.jitBlocks} jitSteps=${lastA.jitSteps} | B jit: blocks=${lastB.jitBlocks} jitSteps=${lastB.jitSteps}`);
  }
}

console.log('\nALL PARITY CHECKS PASSED.');
