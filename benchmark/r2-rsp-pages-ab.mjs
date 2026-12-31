// Pure-CLI interleaved A/B benchmark & bit-exact parity harness for Worker F (Round 2):
// RSP Wasm JIT SIMD + Rollback Page-Save / Sync-Digest / Delta-Restore.
// Usage: node benchmark/r2-rsp-pages-ab.mjs [baseline.wasm] [candidate.wasm] [--only=section] [--rounds=5]
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { cartridgeImage } from '../sunset/cartridge.mjs';

const args = process.argv.slice(2);
let only = null;
let rounds = 5;
const positional = [];
for (const a of args) {
  if (a.startsWith('--only=')) only = a.slice(7);
  else if (a.startsWith('--rounds=')) rounds = Math.max(1, Number(a.slice(9)));
  else positional.push(a);
}
const basePath = positional[0] ?? '/tmp/lc64-wF-base.wasm';
const candPath = positional[1] ?? 'dist/longcouch_64.wasm';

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

// Tiny Wasm trampoline that increments an imported mutable i32 global on every
// RSP JIT `run(rsp, dmem, rem, lut, start_blk) -> i32` invocation (zero JS crossing).
const RSP_EXEC_TRAMPOLINE_MOD = new WebAssembly.Module(
  new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    // Type section: (i32, i32, i32, i32, i32) -> i32
    0x01, 0x0a, 0x01, 0x60, 0x05, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x01, 0x7f,
    // Import section: e.r (func 0), e.c (mut i32 global 0)
    0x02, 0x0e, 0x02,
      0x01, 0x65, 0x01, 0x72, 0x00, 0x00,
      0x01, 0x65, 0x01, 0x63, 0x03, 0x7f, 0x01,
    // Function section: 1 func of type 0
    0x03, 0x02, 0x01, 0x00,
    // Export section: "run" -> func 1
    0x07, 0x07, 0x01, 0x03, 0x72, 0x75, 0x6e, 0x00, 0x01,
    // Code section: global.set 0 (global.get 0 + 1); call 0 (arg0..arg4)
    0x0a, 0x17, 0x01, 0x15, 0x00,
      0x23, 0x00, 0x41, 0x01, 0x6a, 0x24, 0x00,
      0x20, 0x00, 0x20, 0x01, 0x20, 0x02, 0x20, 0x03, 0x20, 0x04,
      0x10, 0x00, 0x0b,
  ])
);

// ---------------------------------------------------------------------------
// JIT attachment helpers (matching sdk/room/rust-n64-adapter.mts)
// ---------------------------------------------------------------------------
function makeJitHost(
  core,
  m,
  { enableCpuJit = true, enableRspJit = true, freshCache = false, sharedRspModules = null } = {}
) {
  const table = core.__indirect_function_table;
  let state;
  if (freshCache) {
    state = { rspCache: new Map(), cpuCache: new Map(), rspExecGlobal: new WebAssembly.Global({ value: 'i32', mutable: true }, 0) };
  } else {
    state = coreJitState.get(core);
    if (!state) {
      state = { rspCache: new Map(), cpuCache: new Map(), rspExecGlobal: new WebAssembly.Global({ value: 'i32', mutable: true }, 0) };
      coreJitState.set(core, state);
    }
  }
  const { rspCache, cpuCache, rspExecGlobal } = state;
  let emittedHere = 0;
  let attachedHere = 0;
  return {
    attach() {
      if (enableRspJit && table && core.oc_rsp_jit_pending_hash) {
        for (let tries = 0; tries < 8; tries++) {
          const hash = core.oc_rsp_jit_pending_hash(m);
          if (hash === 0n) break;
          let idx = rspCache.get(hash);
          if (idx === undefined) {
            let mod = sharedRspModules?.get(hash);
            if (!mod) {
              const len = core.oc_rsp_jit_emit(m) >>> 0;
              if (len === 0) break;
              const ptr = core.oc_rsp_jit_buf_ptr(m) >>> 0;
              const bytes = new Uint8Array(core.memory.buffer, ptr, len).slice();
              mod = new WebAssembly.Module(bytes);
              sharedRspModules?.set(hash, mod);
              emittedHere++;
            }
            const inst = new WebAssembly.Instance(mod, {
              e: { m: core.memory, h: core.oc_rsp_jit_helper },
            });
            const wrapped = new WebAssembly.Instance(RSP_EXEC_TRAMPOLINE_MOD, {
              e: { r: inst.exports.run, c: rspExecGlobal },
            });
            idx = table.grow(1);
            table.set(idx, wrapped.exports.run);
            rspCache.set(hash, idx);
          }
          core.oc_rsp_jit_attach(m, idx);
          attachedHere++;
        }
      }
      if (enableCpuJit && table && core.oc_cpu_jit_pending_hash) {
        const hash = core.oc_cpu_jit_pending_hash(m);
        if (hash !== 0n) {
          let idx = cpuCache.get(hash);
          if (idx === undefined) {
            const len = core.oc_cpu_jit_emit(m) >>> 0;
            if (len > 0) {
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
    rspEmitted: () => emittedHere,
    rspAttached: () => attachedHere,
    rspExecs: () => rspExecGlobal.value >>> 0,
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
// MIPS & RSP mini-assembler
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
  xor: (rd, rs, rt) => ((rs << 21) | (rt << 16) | (rd << 11) | 38) >>> 0,
  sll: (rd, rt, sa) => ((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0) >>> 0,
  lw: (rt, off, rs) => ((35 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  sw: (rt, off, rs) => ((43 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  beq: (rs, rt, off) => ((4 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  bne: (rs, rt, off) => ((5 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0,
  jr: (rs) => ((rs << 21) | 8) >>> 0,
  j: (target) => ((2 << 26) | ((target >>> 2) & 0x03ff_ffff)) >>> 0,
  jal: (target) => ((3 << 26) | ((target >>> 2) & 0x03ff_ffff)) >>> 0,
  mfc0: (rt, rd) => ((16 << 26) | (0 << 21) | (rt << 16) | (rd << 11)) >>> 0,
  mtc0: (rt, rd) => ((16 << 26) | (4 << 21) | (rt << 16) | (rd << 11)) >>> 0,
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

function buildRspCartRom(rspWords, dmemSeedBytes) {
  const ENTRY = 0x8000_0400;
  const RSP_OFF = 0x2000;
  const DMEM_OFF = 0x3000;
  const rspBuf = Buffer.alloc(4096);
  for (let i = 0; i < rspWords.length; i++) rspBuf.writeUInt32BE(rspWords[i] >>> 0, i * 4);
  const dmemBuf = Buffer.alloc(4096);
  dmemSeedBytes.copy(dmemBuf, 0, 0, Math.min(4096, dmemSeedBytes.length));

  const c = [];
  emitViSetup(c);
  c.push(mips.lui(R.S0, 0xA404));
  c.push(mips.lui(R.S1, 0xA408));
  // DMA IMEM
  c.push(mips.ori(R.T0, R.ZERO, 0x1000));
  c.push(mips.sw(R.T0, 0x00, R.S0));
  c.push(mips.ori(R.T0, R.ZERO, 0x0400 + RSP_OFF));
  c.push(mips.sw(R.T0, 0x04, R.S0));
  c.push(mips.ori(R.T0, R.ZERO, 4095));
  c.push(mips.sw(R.T0, 0x08, R.S0));
  const wait1 = c.length;
  c.push(mips.lw(R.T1, 0x10, R.S0));
  c.push(mips.andi(R.T1, R.T1, 0x000C));
  c.push(mips.bne(R.T1, R.ZERO, wait1 - c.length - 1));
  c.push(mips.nop());
  // DMA DMEM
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

  const loop = c.length;
  c.push(mips.sw(R.ZERO, 0x00, R.S1));
  c.push(mips.ori(R.T0, R.ZERO, 0x0005));
  c.push(mips.sw(R.T0, 0x10, R.S0));
  const waitHalt = c.length;
  c.push(mips.lw(R.T1, 0x10, R.S0));
  c.push(mips.andi(R.T1, R.T1, 1));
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
  // First 64 bytes: edge-case extreme lanes (-32768, 32767, -1, 0, 1, -32767, 32766, 0x4000)
  const edges = [
    0x8000, 0x7fff, 0xffff, 0x0000, 0x0001, 0x8001, 0x7ffe, 0x4000,
    0x7fff, 0x8000, 0x0000, 0xffff, 0x8000, 0x8000, 0x7fff, 0x7fff,
    0x0001, 0xffff, 0x8000, 0x7fff, 0x0000, 0x0000, 0xfffe, 0x0002,
    0x1234, 0xedc0, 0x8000, 0x0001, 0xffff, 0x7fff, 0x5555, 0xaaaa,
  ];
  for (let i = 0; i < edges.length; i++) b.writeUInt16BE(edges[i], i * 2);
  let x = 0x1357_9bdf;
  for (let i = 64; i < 4096; i += 4) {
    x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
    b.writeUInt32BE(x, i);
  }
  return b;
}

// 1. Fast3D/F3DEX/F3DEX2 clipping & select: VCH -> VCL pairs, VCR, VLT/VGE/VEQ/VNE -> VMRG
function buildRspClipSelectWords() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0000));
  r.push(mips.ori(R.T1, R.ZERO, 160));
  r.push(mips.lwc2(4, 1, 0, 0, R.T0)); // v1 = edge values
  r.push(mips.lwc2(4, 2, 0, 1, R.T0)); // v2 = edge values
  r.push(mips.lwc2(4, 3, 0, 2, R.T0)); // v3 = bounds
  r.push(mips.lwc2(4, 4, 0, 3, R.T0)); // v4 = bounds
  const loop = r.length;
  r.push(mips.lwc2(4, 5, 0, 0, R.T0)); // LQV v5
  r.push(mips.lwc2(4, 6, 0, 1, R.T0)); // LQV v6
  // Standard F3DEX 32-bit clip test pair (VCH hi then VCL lo)
  r.push(mips.vop(0x25, 0, 3, 5, 7));  // VCH v7, v5, v3
  r.push(mips.vop(0x24, 0, 4, 6, 8));  // VCL v8, v6, v4
  // Second VCH -> VCL pair with broadcast element (clip against W lane)
  r.push(mips.vop(0x25, 11, 1, 7, 9)); // VCH v9, v7, v1[3]
  r.push(mips.vop(0x24, 11, 2, 8, 10)); // VCL v10, v8, v2[3]
  // Standalone VCL when VCO == 0
  r.push(mips.vop(0x24, 0, 9, 10, 11)); // VCL v11, v10, v9
  // VCR (1's complement clip)
  r.push(mips.vop(0x26, 0, 3, 11, 12)); // VCR v12, v11, v3
  // VLT / VGE / VEQ / VNE + VMRG select chains
  r.push(mips.vop(0x20, 0, 12, 7, 13)); // VLT v13, v7, v12
  r.push(mips.vop(0x27, 0, 8, 13, 14)); // VMRG v14, v13, v8
  r.push(mips.vop(0x23, 0, 14, 9, 15)); // VGE v15, v9, v14
  r.push(mips.vop(0x27, 0, 10, 15, 16)); // VMRG v16, v15, v10
  r.push(mips.vop(0x21, 0, 16, 11, 17)); // VEQ v17, v11, v16
  r.push(mips.vop(0x27, 0, 12, 17, 18)); // VMRG v18, v17, v12
  r.push(mips.vop(0x22, 0, 18, 5, 19)); // VNE v19, v5, v18
  r.push(mips.vop(0x27, 0, 6, 19, 20)); // VMRG v20, v19, v6
  // Mix accumulator low + store result
  r.push(mips.vop(0x1D, 10, 0, 0, 21)); // VSAR v21, acc_lo
  r.push(mips.vop(0x2C, 0, 21, 20, 20)); // VXOR v20, v20, v21
  r.push(mips.swc2(4, 20, 0, 4, R.T0)); // SQV v20, 64($t0)
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x03FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.vop(0x10, 0, 20, 1, 1)); // delay: VADD v1, v1, v20
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 2. Reciprocals, inverse-sqrt lighting & perspective divide
function buildRspDivLightWords() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0000));
  r.push(mips.ori(R.T1, R.ZERO, 160));
  r.push(mips.lwc2(4, 1, 0, 0, R.T0));
  r.push(mips.lwc2(4, 2, 0, 1, R.T0));
  const loop = r.length;
  r.push(mips.lwc2(4, 3, 0, 0, R.T0));
  r.push(mips.lwc2(4, 4, 0, 1, R.T0));
  // Double-precision 1/W: VRCPH -> VRCPL -> VRCPH (canonical Fast3D sequence)
  r.push(mips.vop(0x32, 0, 3, 0, 5)); // VRCPH v5[0], v3[0]
  r.push(mips.vop(0x31, 0, 4, 0, 6)); // VRCPL v6[0], v4[0]
  r.push(mips.vop(0x32, 1, 3, 0, 5)); // VRCPH v5[0], v3[1] (reads hi of prev, starts next)
  r.push(mips.vop(0x31, 1, 4, 1, 6)); // VRCPL v6[1], v4[1]
  r.push(mips.vop(0x32, 2, 3, 1, 5)); // VRCPH v5[1], v3[2]
  r.push(mips.vop(0x31, 2, 4, 2, 6)); // VRCPL v6[2], v4[2]
  r.push(mips.vop(0x32, 3, 3, 2, 5)); // VRCPH v5[2], v3[3]
  // Single-precision VRCP + VRSQ
  r.push(mips.vop(0x30, 4, 3, 3, 7)); // VRCP v7[3], v3[4]
  r.push(mips.vop(0x34, 5, 4, 4, 7)); // VRSQ v7[4], v4[5]
  // Double-precision lighting normalize: VRSQH -> VRSQL -> VRSQH
  r.push(mips.vop(0x36, 6, 3, 5, 8)); // VRSQH v8[5], v3[6]
  r.push(mips.vop(0x35, 6, 4, 6, 9)); // VRSQL v9[6], v4[6]
  r.push(mips.vop(0x36, 7, 3, 6, 8)); // VRSQH v8[6], v3[7]
  // VMOV + multiply-accumulate using results
  r.push(mips.vop(0x33, 8, 7, 7, 8)); // VMOV v8[7], v7[0]
  r.push(mips.vop(0x00, 0, 6, 5, 10)); // VMULF v10, v5, v6
  r.push(mips.vop(0x08, 0, 9, 8, 10)); // VMACF v10, v8, v9
  r.push(mips.vop(0x10, 0, 7, 10, 10)); // VADD v10, v10, v7
  r.push(mips.swc2(4, 10, 0, 4, R.T0));
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x03FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.vop(0x10, 0, 10, 1, 1));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 3. Extended LWC2/SWC2 (unaligned STV, odd LTV, general LFV, SHV, SWV, LRV/SRV) + COP0 + wrap LW/SW
function buildRspLsCop0Words() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0040)); // aligned base
  r.push(mips.ori(R.T2, R.ZERO, 0x0043)); // unaligned base (da & 7 == 3)
  r.push(mips.ori(R.T3, R.ZERO, 0x0FFE)); // wrap base
  r.push(mips.ori(R.T1, R.ZERO, 110));
  const loop = r.length;
  // LTV / STV (both aligned & unaligned da & 7 != 0!)
  r.push(mips.lwc2(11, 8, 0, 0, R.T0));  // LTV v8..v15, e=0
  r.push(mips.lwc2(11, 8, 2, 1, R.T0));  // LTV v8..v15, e=2
  r.push(mips.swc2(11, 8, 0, 2, R.T0));  // STV aligned
  r.push(mips.swc2(11, 8, 4, 2, R.T2));  // STV unaligned (da & 7 == 3 -> currently call_helper!)
  // LFV general e (e=0, e=4, e=8) + SFV
  r.push(mips.lwc2(9, 16, 0, 0, R.T2));  // LFV e=0
  r.push(mips.lwc2(9, 16, 4, 0, R.T2));  // LFV e=4 (currently call_helper!)
  r.push(mips.lwc2(9, 17, 8, 1, R.T2));  // LFV e=8
  r.push(mips.swc2(9, 16, 4, 3, R.T2));  // SFV e=4
  // LHV / SHV / SWV (SHV & SWV currently ALWAYS call_helper!)
  r.push(mips.lwc2(8, 18, 2, 0, R.T2));  // LHV
  r.push(mips.swc2(8, 18, 2, 4, R.T2));  // SHV (currently call_helper!)
  r.push(mips.swc2(10, 18, 5, 5, R.T2)); // SWV (currently call_helper!)
  // LRV / SRV with e=0 and e!=0
  r.push(mips.lwc2(5, 19, 0, 0, R.T2));  // LRV e=0
  r.push(mips.lwc2(5, 19, 4, 0, R.T2));  // LRV e=4 (currently call_helper!)
  r.push(mips.swc2(5, 19, 0, 6, R.T2));  // SRV e=0
  r.push(mips.swc2(5, 19, 4, 6, R.T2));  // SRV e=4 (currently call_helper!)
  // COP0 reads/writes (SP_STATUS, SP_DMA_FULL, SP_DMA_BUSY, SP_SEMAPHORE)
  r.push(mips.mfc0(R.T4, 4)); // SP_STATUS
  r.push(mips.mfc0(R.T5, 5)); // SP_DMA_FULL
  r.push(mips.mfc0(R.T6, 6)); // SP_DMA_BUSY
  r.push(mips.mfc0(R.T7, 7)); // SP_SEMAPHORE (read+acquire)
  r.push(mips.mtc0(R.ZERO, 7)); // SP_SEMAPHORE release
  // Wrapping DMEM LW/SW at 0xFFE (currently call_helper!)
  r.push(mips.lw(R.S2, 0, R.T3));
  r.push(mips.addu(R.S2, R.S2, R.T4));
  r.push(mips.xor(R.S2, R.S2, R.T7));
  r.push(mips.sw(R.S2, 0, R.T3));
  // Advance pointers & loop
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x01FF));
  r.push(mips.addiu(R.T2, R.T0, 3));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.vop(0x10, 0, 19, 16, 16));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 4. Audio / 4x4 matrix MAC tight self-loop (regression & core SIMD guard)
function buildRspAudioMacWords() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0000));
  r.push(mips.ori(R.T1, R.ZERO, 200));
  r.push(mips.lwc2(4, 1, 0, 0, R.T0));
  r.push(mips.lwc2(4, 2, 0, 1, R.T0));
  r.push(mips.lwc2(4, 3, 0, 2, R.T0));
  r.push(mips.lwc2(4, 4, 0, 3, R.T0));
  const loop = r.length;
  r.push(mips.lwc2(4, 5, 0, 0, R.T0));
  r.push(mips.lwc2(4, 6, 0, 1, R.T0));
  r.push(mips.vop(0x05, 8, 1, 5, 7));  // VMUDM v7, v5, v1[0]
  r.push(mips.vop(0x0D, 9, 2, 6, 7));  // VMADM v7, v6, v2[1]
  r.push(mips.vop(0x0E, 10, 3, 5, 8)); // VMADN v8, v5, v3[2]
  r.push(mips.vop(0x0F, 11, 4, 6, 9)); // VMADH v9, v6, v4[3]
  r.push(mips.vop(0x00, 0, 8, 7, 10)); // VMULF v10, v7, v8
  r.push(mips.vop(0x08, 0, 9, 10, 11)); // VMACF v11, v10, v9
  r.push(mips.vop(0x10, 0, 11, 7, 12)); // VADD v12, v7, v11
  r.push(mips.vop(0x11, 0, 8, 12, 13)); // VSUB v13, v12, v8
  r.push(mips.vop(0x1D, 8, 0, 0, 14)); // VSAR hi
  r.push(mips.vop(0x1D, 9, 0, 0, 15)); // VSAR md
  r.push(mips.vop(0x1D, 10, 0, 0, 16)); // VSAR lo
  r.push(mips.vop(0x2C, 0, 15, 14, 14)); // VXOR
  r.push(mips.vop(0x10, 0, 16, 13, 13)); // VADD
  r.push(mips.vop(0x10, 0, 14, 13, 13)); // VADD
  r.push(mips.swc2(4, 13, 0, 4, R.T0));
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x03FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.vop(0x14, 0, 13, 1, 1));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 5. Exhaustive/seeded edge-case differential ROM: verifies bit-exact vector lanes, 48-bit acc,
//    VCO/VCC/VCE flags, div state, DMEM wrap, and extended LWC2/SWC2 against the interpreter.
function buildRspDiffEdgeWords() {
  const r = [];
  // Seed extreme lanes at DMEM 0x0000..0x0040:
  // v1 = [-32768, 32767, -1, 0, 1, -32767, 32766, 0x4000]
  // v2 = [32767, -32768, 0, -1, -32768, -32768, 32767, 32767]
  // v3 = [1, -1, -32768, 32767, 0, 0, -2, 2]
  r.push(mips.ori(R.T0, R.ZERO, 0x0000));
  r.push(mips.lwc2(4, 1, 0, 0, R.T0));
  r.push(mips.lwc2(4, 2, 0, 1, R.T0));
  r.push(mips.lwc2(4, 3, 0, 2, R.T0));
  r.push(mips.lwc2(4, 4, 0, 3, R.T0));
  r.push(mips.ori(R.S0, R.ZERO, 0x0100)); // output ptr
  r.push(mips.ori(R.T1, R.ZERO, 0));      // flag combo counter 0..256
  r.push(mips.ori(R.T2, R.ZERO, 256));
  // Loop 256 iterations sweeping all 256 flag combinations for VCO/VCC/VCE + VCL/VCH/VCR/VMRG/VLT..VGE!
  const loop = r.length;
  // Build distinct VCO (lo=T1, hi=(T1*3)^0x5A), VCC (lo=(T1*5)^0xA5, hi=(T1*7)^0x33), VCE=(T1*11)&0xFF
  r.push(mips.addu(R.T3, R.T1, R.T1));
  r.push(mips.addu(R.T3, R.T3, R.T1));
  r.push(mips.xori(R.T3, R.T3, 0x5A));
  r.push(mips.sll(R.T3, R.T3, 8));
  r.push(mips.addu(R.T3, R.T3, R.T1)); // VCO = (hi << 8) | lo
  r.push(mips.xori(R.T4, R.T3, 0xA533)); // VCC
  r.push(mips.xori(R.T5, R.T1, 0xC3)); // VCE
  // 1) Cold VCL with explicit CTC2 VCO/VCC/VCE + readback CFC2 + VSAR acc_lo
  r.push(mips.ctc2(R.T3, 0));
  r.push(mips.ctc2(R.T4, 1));
  r.push(mips.ctc2(R.T5, 2));
  r.push(mips.vop(0x24, 0, 2, 1, 5));   // VCL v5, v1, v2
  r.push(mips.cfc2(R.T6, 0));
  r.push(mips.cfc2(R.T7, 1));
  r.push(mips.cfc2(R.S2, 2));
  r.push(mips.sw(R.T6, 0, R.S0));
  r.push(mips.sw(R.T7, 4, R.S0));
  r.push(mips.sw(R.S2, 8, R.S0));
  // 2) VCL with vco_zero == true (immediately after VCL above!) + VMRG
  r.push(mips.vop(0x24, 0, 3, 5, 6));   // VCL (vco_zero)
  r.push(mips.vop(0x27, 0, 4, 6, 7));   // VMRG (cached VCC_LO)
  r.push(mips.cfc2(R.T6, 1));
  r.push(mips.sw(R.T6, 12, R.S0));
  // 3) VCH -> VCL dead-flag-store-elided pair + CFC2 check + VSAR
  r.push(mips.vop(0x25, 0, 2, 1, 8));   // VCH
  r.push(mips.vop(0x24, 0, 3, 4, 9));   // VCL (cached VCH->VCL)
  r.push(mips.cfc2(R.T6, 0));
  r.push(mips.cfc2(R.T7, 1));
  r.push(mips.cfc2(R.S2, 2));
  r.push(mips.xor(R.T6, R.T6, R.T7));
  r.push(mips.xor(R.T6, R.T6, R.S2));
  r.push(mips.sw(R.T6, 16, R.S0));
  // 4) Non-elided VCH (read VCO/VCC/VCE immediately via CFC2)
  r.push(mips.vop(0x25, 0, 3, 2, 10));  // VCH
  r.push(mips.cfc2(R.T6, 0));
  r.push(mips.cfc2(R.T7, 1));
  r.push(mips.cfc2(R.S2, 2));
  r.push(mips.sw(R.T6, 20, R.S0));
  r.push(mips.sw(R.T7, 24, R.S0));
  r.push(mips.sw(R.S2, 28, R.S0));
  // 5) VCR + VLT/VEQ/VNE/VGE (with non-zero VCO from CTC2) + VMRG
  r.push(mips.vop(0x26, 0, 2, 1, 11));  // VCR
  r.push(mips.ctc2(R.T3, 0));
  r.push(mips.vop(0x20, 0, 2, 1, 12));  // VLT (vco != 0)
  r.push(mips.vop(0x27, 0, 3, 12, 13)); // VMRG
  r.push(mips.ctc2(R.T3, 0));
  r.push(mips.vop(0x21, 0, 2, 1, 14));  // VEQ (vco != 0)
  r.push(mips.ctc2(R.T3, 0));
  r.push(mips.vop(0x22, 0, 2, 1, 15));  // VNE (vco != 0)
  r.push(mips.ctc2(R.T3, 0));
  r.push(mips.vop(0x23, 0, 2, 1, 16));  // VGE (vco != 0)
  r.push(mips.vop(0x27, 0, 4, 16, 17)); // VMRG
  // 6) VRCP/VRCPL/VRCPH/VRSQ/VRSQL/VRSQH on edge values (0, -32768, -1, 1, 32767) + vt==vd
  r.push(mips.vop(0x30, 0, 1, 0, 18));  // VRCP (-32768)
  r.push(mips.vop(0x30, 3, 1, 1, 18));  // VRCP (0)
  r.push(mips.vop(0x32, 0, 1, 2, 18));  // VRCPH (-32768 << 16)
  r.push(mips.vop(0x31, 3, 1, 3, 18));  // VRCPL (dp=1)
  r.push(mips.vop(0x31, 2, 1, 4, 18));  // VRCPL (dp=0, -1)
  r.push(mips.vop(0x36, 1, 1, 5, 18));  // VRSQH
  r.push(mips.vop(0x35, 4, 1, 6, 18));  // VRSQL (dp=1)
  r.push(mips.vop(0x34, 2, 2, 7, 18));  // VRSQ (0)
  r.push(mips.vop(0x33, 8, 18, 0, 18)); // VMOV vt == vd
  // 7) Extended LWC2/SWC2 across varying alignment (T1 & 7) and wrap LW/SW
  r.push(mips.andi(R.S3, R.T1, 7));
  r.push(mips.addu(R.S3, R.S3, R.S0));
  r.push(mips.lwc2(9, 19, 3, 0, R.S3));   // LFV odd e=3
  r.push(mips.lwc2(9, 19, 12, 0, R.S3));  // LFV e=12 (end=16 clamp)
  r.push(mips.lwc2(5, 20, 5, 0, R.S3));   // LRV e=5
  r.push(mips.swc2(5, 20, 5, 2, R.S3));   // SRV e=5
  r.push(mips.swc2(8, 18, 3, 3, R.S3));   // SHV e=3
  r.push(mips.swc2(10, 18, 7, 4, R.S3));  // SWV e=7
  r.push(mips.swc2(11, 8, 6, 5, R.S3));   // STV unaligned (da & 7 = 0..7)
  // Wrapping LW/SW at 0xFFD, 0xFFE, 0xFFF
  r.push(mips.ori(R.S4, R.ZERO, 0xFFD));
  r.push(mips.andi(R.S5, R.T1, 3));
  r.push(mips.addu(R.S4, R.S4, R.S5));
  r.push(mips.lw(R.T6, 0, R.S4));
  r.push(mips.addu(R.T6, R.T6, R.T1));
  r.push(mips.sw(R.T6, 0, R.S4));
  // Accumulate all vector results + acc_lo into v1 and store
  r.push(mips.vop(0x1D, 10, 0, 0, 21));
  r.push(mips.vop(0x2C, 0, 5, 6, 22));
  r.push(mips.vop(0x2C, 0, 7, 22, 22));
  r.push(mips.vop(0x2C, 0, 8, 22, 22));
  r.push(mips.vop(0x2C, 0, 9, 22, 22));
  r.push(mips.vop(0x2C, 0, 10, 22, 22));
  r.push(mips.vop(0x2C, 0, 11, 22, 22));
  r.push(mips.vop(0x2C, 0, 13, 22, 22));
  r.push(mips.vop(0x2C, 0, 14, 22, 22));
  r.push(mips.vop(0x2C, 0, 15, 22, 22));
  r.push(mips.vop(0x2C, 0, 17, 22, 22));
  r.push(mips.vop(0x2C, 0, 18, 22, 22));
  r.push(mips.vop(0x2C, 0, 19, 22, 22));
  r.push(mips.vop(0x2C, 0, 21, 22, 22));
  r.push(mips.swc2(4, 22, 0, 6, R.S0));
  r.push(mips.vop(0x10, 0, 22, 1, 1));
  r.push(mips.addiu(R.T1, R.T1, 1));
  r.push(mips.bne(R.T1, R.T2, loop - r.length - 1));
  r.push(mips.nop());
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 6. Delay-slot L_BR_TMP isolation regression: places SHV, aligned STV, unaligned STV,
//    LRV e=1, SRV e=4, and unaligned SQV in BOTH BNE and JR delay slots.
function buildRspDelaySlotWords() {
  const r = [];
  r.push(mips.ori(R.S0, R.ZERO, 0x0040)); // aligned base (da & 15 == 0)
  r.push(mips.ori(R.S1, R.ZERO, 0x0043)); // unaligned base (da & 7 == 3, da & 15 == 3)
  r.push(mips.ori(R.S2, R.ZERO, 0x0100)); // output base
  r.push(mips.ori(R.S3, R.ZERO, 0x0103)); // unaligned output base
  // Seed v1..v15 from DMEM
  for (let v = 1; v <= 15; v++) {
    r.push(mips.lwc2(4, v, 0, (v - 1) & 7, R.S0));
  }
  r.push(mips.ori(R.T1, R.ZERO, 8)); // loop counter
  const delayOps = [
    mips.swc2(8, 1, 3, 1, R.S3),    // SHV e=3 unaligned
    mips.swc2(11, 8, 2, 2, R.S2),   // STV aligned (da & 7 == 0)
    mips.swc2(11, 8, 4, 3, R.S3),   // STV unaligned (da & 7 == 3)
    mips.lwc2(5, 2, 1, 0, R.S1),    // LRV e=1 unaligned
    mips.swc2(5, 2, 4, 4, R.S3),    // SRV e=4 unaligned
    mips.swc2(4, 3, 0, 5, R.S3),    // SQV unaligned (da & 15 == 3)
  ];

  // Part A: each op inside a BNE delay slot (both taken and not-taken paths!)
  for (let k = 0; k < delayOps.length; k++) {
    const inner = r.length;
    r.push(mips.vop(0x10, 0, 2, 1, 1));
    r.push(mips.vop(0x2C, 0, 3, 8, 8));
    r.push(mips.addiu(R.T1, R.T1, -1));
    r.push(mips.bne(R.T1, R.ZERO, inner - r.length - 1));
    r.push(delayOps[k]); // delay slot of BNE!
    r.push(mips.ori(R.T1, R.ZERO, 3));
  }

  // Part B: each op inside a JR delay slot jumping to distinct labeled targets
  const jrPatches = [];
  for (let k = 0; k < delayOps.length; k++) {
    const loadIdx = r.length;
    r.push(mips.ori(R.T4, R.ZERO, 0)); // patched with target byte address
    r.push(mips.jr(R.T4));
    r.push(delayOps[k]); // delay slot of JR!
    // Poison fallthrough word (if JR target is corrupted, execution hits wrong block)
    r.push(mips.ori(R.S7, R.ZERO, 0xDEAD));
    const targetWord = r.length;
    jrPatches.push({ loadIdx, targetWord });
    r.push(mips.addiu(R.S7, R.S7, (k + 1) * 17));
    r.push(mips.sw(R.S7, (0x0300 + k * 4) & 0xFFF, R.ZERO));
  }
  for (const { loadIdx, targetWord } of jrPatches) {
    r[loadIdx] = mips.ori(R.T4, R.ZERO, targetWord * 4);
  }
  r.push(mips.swc2(4, 1, 0, 0, R.S2));
  r.push(mips.swc2(4, 2, 0, 1, R.S2));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 7. Tight self-loop mutable VPR pinning + SDV e=0..8 regression:
//    mutates pinned v2 every iteration and stores SDV for every e=0..8 into DMEM.
function buildRspSdvPinnedLoopWords() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0040)); // input pointer
  r.push(mips.ori(R.T2, R.ZERO, 0x0200)); // output pointer
  r.push(mips.ori(R.T1, R.ZERO, 20));     // iterations
  r.push(mips.lwc2(4, 2, 0, 0, R.T0));    // initial v2
  const loop = r.length;
  // 16-instruction self-loop (<= 32): v2 is mutated & pinned in a Wasm local!
  r.push(mips.lwc2(4, 1, 0, 0, R.T0));    // LQV v1, 0(T0)
  r.push(mips.vop(0x2C, 0, 1, 2, 2));     // VXOR v2, v2, v1
  r.push(mips.vop(0x10, 0, 1, 2, 2));     // VADD v2, v2, v1
  for (let e = 0; e <= 8; e++) {
    r.push(mips.swc2(3, 2, e, e, R.T2));  // SDV v2[e], (e*8)(T2)
  }
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x01FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loop - r.length - 1));
  r.push(mips.addiu(R.T2, R.T2, 72));     // advance output base across iterations
  r.push(mips.swc2(4, 2, 0, 0, R.T2));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 8. Fast3D/F3DEX2/Factor5-style 4-block vertex transform loop calling a straight-line
//    leaf `JAL mtx_mul` (ending in `JR $ra`), with cross-block `VCO=0` VADD/VCL/VLT + VRCPH->VRCPL.
function buildRspVtxJalJrWords() {
  const r = [];
  // Jump over the leaf subroutine at word 2..22 (placed at top like Fast3D `JAL 0`!)
  const entryJumpIdx = r.length;
  r.push(mips.j(0)); // patched below
  r.push(mips.nop());
  // Leaf subroutine `mtx_mul` (18 instructions, ends with `JR $ra; VMADH`):
  const mtxMulWord = r.length;
  r.push(mips.vop(0x05, 8, 20, 5, 28));  // VMUDM v28, v5, v20[0]
  r.push(mips.vop(0x0D, 9, 21, 6, 28));  // VMADM v28, v6, v21[1]
  r.push(mips.vop(0x0E, 10, 22, 5, 29)); // VMADN v29, v5, v22[2]
  r.push(mips.vop(0x0F, 11, 23, 6, 29)); // VMADH v29, v6, v23[3]
  r.push(mips.vop(0x00, 0, 24, 28, 30)); // VMULF v30, v28, v24
  r.push(mips.vop(0x08, 0, 25, 29, 30)); // VMACF v30, v29, v25
  r.push(mips.vop(0x00, 0, 26, 28, 31)); // VMULF v31, v28, v26
  r.push(mips.vop(0x08, 0, 27, 29, 31)); // VMACF v31, v29, v27
  r.push(mips.vop(0x10, 0, 31, 30, 30)); // VADD v30, v30, v31 (clears VCO = 0!)
  r.push(mips.vop(0x32, 3, 30, 0, 7));   // VRCPH v7[0], v30[3] (sets div_dp = 1!)
  r.push(mips.jr(R.RA));                 // JR $ra
  r.push(mips.vop(0x0F, 0, 20, 30, 28)); // delay: VMADH v28, v30, v20

  const mainWord = r.length;
  r[entryJumpIdx] = mips.j(mainWord * 4);
  r.push(mips.ori(R.T0, R.ZERO, 0x0000));
  r.push(mips.ori(R.T1, R.ZERO, 160));
  r.push(mips.ori(R.T2, R.ZERO, 0)); // fog toggle
  // Load projection matrix rows into v20..v27 (read-only inside loop -> pinned in $mloop!)
  for (let i = 0; i < 8; i++) {
    r.push(mips.lwc2(4, 20 + i, 0, i, R.T0));
  }
  const loopWord = r.length;
  // Block 0: load vertex pair + call leaf `JAL mtx_mul`
  r.push(mips.lwc2(4, 5, 0, 0, R.T0));
  r.push(mips.lwc2(4, 6, 0, 1, R.T0));
  r.push(mips.vop(0x10, 0, 6, 5, 5));    // VADD (sets VCO=0)
  r.push(mips.jal(mtxMulWord * 4));      // JAL mtx_mul (inlined inside $mloop!)
  r.push(mips.vop(0x2C, 0, 20, 6, 6));   // delay: VXOR v6, v6, v20
  // Block 1 (after JAL return!): inherits VCO=0 AND div_dp=1 from inlined mtx_mul!
  r.push(mips.vop(0x31, 3, 29, 0, 8));   // VRCPL v8[0], v29[3] (static div_dp=1!)
  r.push(mips.vop(0x32, 3, 30, 0, 7));   // VRCPH readback
  r.push(mips.vop(0x10, 0, 28, 30, 9));  // VADD (cross-block vco_zero=true!)
  r.push(mips.vop(0x11, 0, 29, 9, 9));   // VSUB (cross-block vco_zero=true!)
  r.push(mips.vop(0x20, 0, 31, 9, 10));  // VLT (cross-block vco_zero=true!)
  r.push(mips.vop(0x24, 0, 28, 10, 11)); // VCL (cross-block vco_zero=true!)
  r.push(mips.xori(R.T2, R.T2, 1));
  const fogBeqIdx = r.length;
  r.push(mips.beq(R.T2, R.ZERO, 0));     // forward skip branch (patched below)
  r.push(mips.vop(0x00, 0, 7, 11, 11));  // delay: VMULF
  // Block 2: optional fog / scale block
  r.push(mips.vop(0x10, 0, 8, 11, 11));  // VADD (cross-block vco_zero=true!)
  r.push(mips.vop(0x23, 0, 21, 11, 11)); // VGE (cross-block vco_zero=true!)
  const afterFogWord = r.length;
  r[fogBeqIdx] = mips.beq(R.T2, R.ZERO, afterFogWord - fogBeqIdx - 1);
  // Block 3: store + loop back-edge
  r.push(mips.vop(0x10, 0, 10, 11, 12)); // VADD (merged vco_zero=true!)
  r.push(mips.swc2(4, 12, 0, 4, R.T0));
  r.push(mips.addiu(R.T0, R.T0, 16));
  r.push(mips.andi(R.T0, R.T0, 0x03FF));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loopWord - r.length - 1));
  r.push(mips.vop(0x10, 0, 12, 5, 5));   // delay: VADD
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

// 6. Multi-function >32-block microcode with extracted 7-block lit-vertex loop + DMEM wraparound
//    (da = 0xFF8..0xFFF) for LDV/SDV/LPV/SPV/LSV/SSV/LLV/SLV/LQV/SQV both inside & outside loops!
function buildRspWrapMultiFnWords() {
  const r = [];
  r.push(mips.ori(R.T0, R.ZERO, 0x0FF8));
  r.push(mips.ori(R.T1, R.ZERO, 16));
  r.push(mips.ori(R.T2, R.ZERO, 0));
  r.push(mips.ori(R.T3, R.ZERO, 0x0040));
  // 34 outer blocks so `blocks.len() > 32` triggers multi-function extraction + lazy helpers
  for (let i = 0; i < 34; i++) {
    const da = (0xFF8 + (i & 7)) & 0xFFF;
    r.push(mips.ori(R.S0, R.ZERO, da));
    r.push(mips.lwc2(3, 1, 0, 0, R.S0));  // LDV e=0 (wrap via Helper::LdWrap)
    r.push(mips.lwc2(3, 2, 3, 0, R.S0));  // LDV odd e=3 (wrap via Helper::LdWrap)
    r.push(mips.lwc2(6, 3, 0, 0, R.S0));  // LPV e=0 (wrap via Helper::LdWrap)
    r.push(mips.lwc2(1, 4, 0, 0, R.S0));  // LSV e=0 (wrap via Helper::LhuWrap)
    r.push(mips.lwc2(2, 5, 0, 0, R.S0));  // LLV e=0 (wrap via Helper::LwWrap)
    r.push(mips.vop(0x10, 0, 2, 1, 1));   // VADD
    r.push(mips.swc2(3, 1, 0, 0, R.S0));  // SDV e=0 (wrap via Helper::SdWrap)
    r.push(mips.swc2(6, 3, 0, 0, R.S0));  // SPV e=0 (wrap via Helper::SdWrap)
    r.push(mips.swc2(1, 4, 0, 0, R.S0));  // SSV e=0 (wrap via Helper::ShWrap)
    r.push(mips.swc2(2, 5, 0, 0, R.S0));  // SLV e=0 (wrap via Helper::SwWrap)
    r.push(mips.beq(R.T2, R.ZERO, 1));
    r.push(mips.nop());
  }
  // 7-block lit vertex loop (>= 40 vec ops) testing inline SIMD wraparound (da = 0xFF8..0xFFF)
  const loopWord = r.length;
  // Block 0: wrap loads + vector math
  r.push(mips.lwc2(3, 8, 0, 0, R.T0));    // LDV e=0 (inline SIMD wrap!)
  r.push(mips.lwc2(3, 9, 8, 0, R.T0));    // LDV e=8 (inline SIMD wrap!)
  r.push(mips.lwc2(3, 10, 5, 0, R.T0));   // LDV odd e=5 (inline SIMD wrap!)
  r.push(mips.lwc2(6, 11, 0, 0, R.T0));   // LPV e=0 (inline SIMD wrap!)
  r.push(mips.lwc2(1, 12, 0, 0, R.T0));   // LSV e=0 (inline wrap!)
  r.push(mips.lwc2(2, 13, 0, 0, R.T0));   // LLV e=0 (inline wrap!)
  r.push(mips.vop(0x10, 0, 9, 8, 8));
  r.push(mips.beq(R.T2, R.ZERO, 1));
  r.push(mips.vop(0x00, 0, 10, 8, 14));
  // Blocks 1..5: 5 stages with vector ops
  for (let s = 0; s < 5; s++) {
    for (let k = 0; k < 6; k++) {
      r.push(mips.vop(0x0D, 8 + (k & 3), 11 + (k & 2), 14, 14));
    }
    r.push(mips.beq(R.T2, R.ZERO, 1));
    r.push(mips.vop(0x10, 0, 12, 14, 14));
  }
  // Block 6: wrap stores + advance da across 0xFF8..0xFFF + back-edge
  r.push(mips.swc2(3, 14, 0, 0, R.T0));   // SDV e=0 (inline SIMD wrap!)
  r.push(mips.swc2(3, 14, 8, 0, R.T0));   // SDV e=8 (inline SIMD wrap!)
  r.push(mips.swc2(3, 14, 3, 0, R.T0));   // SDV odd e=3 (inline SIMD wrap!)
  r.push(mips.swc2(6, 14, 0, 0, R.T0));   // SPV e=0 (inline SIMD wrap!)
  r.push(mips.swc2(1, 14, 0, 0, R.T0));   // SSV e=0 (inline wrap!)
  r.push(mips.swc2(2, 14, 0, 0, R.T0));   // SLV e=0 (inline wrap!)
  r.push(mips.addiu(R.T0, R.T0, 1));
  r.push(mips.andi(R.T0, R.T0, 0x0007));
  r.push(mips.ori(R.T0, R.T0, 0x0FF8));
  r.push(mips.addiu(R.T1, R.T1, -1));
  r.push(mips.bne(R.T1, R.ZERO, loopWord - r.length - 1));
  r.push(mips.vop(0x10, 0, 14, 8, 8));
  r.push(mips.break_());
  r.push(mips.nop());
  return r;
}

const dmemSeed = makeDmemSeed();
const RSP_DIFF_ROM = buildRspCartRom(buildRspDiffEdgeWords(), dmemSeed);
const RSP_DELAY_SLOT_ROM = buildRspCartRom(buildRspDelaySlotWords(), dmemSeed);
const RSP_SDV_PINNED_ROM = buildRspCartRom(buildRspSdvPinnedLoopWords(), dmemSeed);
const RSP_WRAP_MULTIFN_ROM = buildRspCartRom(buildRspWrapMultiFnWords(), dmemSeed);
const RSP_ROMS = {
  rsp_clip_select: buildRspCartRom(buildRspClipSelectWords(), dmemSeed),
  rsp_div_light: buildRspCartRom(buildRspDivLightWords(), dmemSeed),
  rsp_ls_cop0: buildRspCartRom(buildRspLsCop0Words(), dmemSeed),
  rsp_audio_mac: buildRspCartRom(buildRspAudioMacWords(), dmemSeed),
  rsp_vtx_jal_jr: buildRspCartRom(buildRspVtxJalJrWords(), dmemSeed),
};

function runRspParityRom(which, label, rom, frames = 16) {
  const core = getCore(which);
  const mRef = loadCart(core, rom, 4);
  const mJit = loadCart(core, rom, 4);
  const jitOff = makeJitHost(core, mRef, { enableCpuJit: false, enableRspJit: false, freshCache: true });
  const jitOn = makeJitHost(core, mJit, { enableCpuJit: false, enableRspJit: true, freshCache: true });
  core.oc_set_skip_vi?.(mRef, 1);
  core.oc_set_skip_vi?.(mJit, 1);
  for (let f = 0; f < frames; f++) {
    stepYieldingFrame(core, mRef, 0, 400_000, true, jitOff);
    stepYieldingFrame(core, mJit, 0, 400_000, true, jitOn);
    assert.equal(core.oc_digest(mJit), core.oc_digest(mRef), `${label} frame ${f} digest mismatch`);
    assert.equal(core.oc_sync_digest(mJit), core.oc_sync_digest(mRef), `${label} frame ${f} syncDigest mismatch`);
  }
  assert(jitOn.rspCount() > 0, `${label} expected compiled RSP JIT module`);
  assert(jitOn.rspExecs() > 0, `${label} expected actual RSP JIT executions`);
  const digest = core.oc_digest(mJit);
  core.oc_free(mRef);
  core.oc_free(mJit);
  return digest;
}

function runRspExhaustiveDiff(which) {
  return runRspParityRom(which, 'rsp_diff', RSP_DIFF_ROM, 16);
}

// Multi-instance shared-WebAssembly.Module regression (mirrors sdk/room/rust-n64-adapter.mts):
// inst1 compiles & populates `sharedRspModules`; fresh inst2 hits cache on frame 0 with 0 emits!
function runSharedModuleRegression(wasmMod) {
  const sharedRspModules = new Map();
  const cases = [
    ['rsp_diff_edge', RSP_DIFF_ROM],
    ['rsp_audio_mac', RSP_ROMS.rsp_audio_mac],
  ];
  for (const [label, rom] of cases) {
    const core1 = new WebAssembly.Instance(wasmMod).exports;
    const core2 = new WebAssembly.Instance(wasmMod).exports;
    const mRef = loadCart(core1, rom, 4);
    const m1 = loadCart(core1, rom, 4);
    const m2 = loadCart(core2, rom, 4);
    const jitRef = makeJitHost(core1, mRef, { enableCpuJit: false, enableRspJit: false, freshCache: true });
    const jit1 = makeJitHost(core1, m1, { enableCpuJit: false, enableRspJit: true, freshCache: true, sharedRspModules });
    const jit2 = makeJitHost(core2, m2, { enableCpuJit: false, enableRspJit: true, freshCache: true, sharedRspModules });
    core1.oc_set_skip_vi?.(mRef, 1);
    core1.oc_set_skip_vi?.(m1, 1);
    core2.oc_set_skip_vi?.(m2, 1);
    for (let f = 0; f < 8; f++) {
      stepYieldingFrame(core1, mRef, 0, 400_000, true, jitRef);
      stepYieldingFrame(core1, m1, 0, 400_000, true, jit1);
      stepYieldingFrame(core2, m2, 0, 400_000, true, jit2);
      const dRef = core1.oc_digest(mRef);
      const d1 = core1.oc_digest(m1);
      const d2 = core2.oc_digest(m2);
      assert.equal(d1, dRef, `shared-mod ${label} inst1 frame ${f} digest mismatch vs interp`);
      assert.equal(d2, d1, `shared-mod ${label} inst2 frame ${f} digest mismatch vs inst1`);
      assert.equal(core2.oc_sync_digest(m2), core1.oc_sync_digest(m1), `shared-mod ${label} inst2 frame ${f} syncDigest mismatch`);
    }
    assert(jit1.rspEmitted() > 0, `shared-mod ${label} inst1 must emit module`);
    assert.equal(jit2.rspEmitted(), 0, `shared-mod ${label} inst2 must reuse cached module (0 emits)`);
    assert(jit1.rspExecs() > 0 && jit2.rspExecs() > 0, `shared-mod ${label} both instances must execute RSP JIT`);
    core1.oc_free(mRef);
    core1.oc_free(m1);
    core2.oc_free(m2);
  }
}

function benchRsp(which, name, { enableRspJit = true, frames = 40 } = {}) {
  const core = getCore(which);
  const m = loadCart(core, RSP_ROMS[name], 4);
  const jit = makeJitHost(core, m, { enableCpuJit: false, enableRspJit });
  core.oc_set_skip_vi?.(m, 1);
  for (let f = 0; f < 12; f++) {
    stepYieldingFrame(core, m, 0, 400_000, true, jit);
  }
  const execsBefore = jit.rspExecs();
  let rspSteps = 0n;
  const t0 = performance.now();
  for (let f = 0; f < frames; f++) {
    stepYieldingFrame(core, m, 0, 400_000, true, jit);
    rspSteps += core.oc_profile_stat(m, 2);
  }
  const ms = performance.now() - t0;
  const rspExecs = (jit.rspExecs() - execsBefore) >>> 0;
  if (enableRspJit) {
    assert(rspExecs > 0, `benchRsp(${name}) expected actual RSP JIT execution, got 0`);
  }
  const digest = core.oc_digest(m);
  const syncDigest = core.oc_sync_digest(m);
  core.oc_free(m);
  return { ms, rspSteps, rspExecs, mips: Number(rspSteps) / (ms / 1000) / 1e6, digest, syncDigest };
}

// ---------------------------------------------------------------------------
// Rollback Pages / Sync-Digest / Delta-Restore sweep (64, 256, 768, 1024)
// ---------------------------------------------------------------------------
const fourRom = cartridgeImage(readFileSync('sunset/out/four.elf'));

function benchPagesSweep(which) {
  const core = getCore(which);
  const m = loadCart(core, fourRom, 4);
  core.oc_set_skip_vi?.(m, 1);
  for (let f = 0; f < 8; f++) {
    assert.equal(core.oc_latch_four(m, 0x8000_0000, 0, 0, 0), 0);
    assert(core.oc_step_frame_fast(m, 0x8000_0000, 2_000_000) > 0n);
  }

  const dirtyPages = (count, seed) => {
    // Pages 0..count (max 1024 in 4 MiB RAM): patch offset inside each 4 KiB page.
    const startPage = count >= 1024 ? 0 : 64;
    for (let i = 0; i < count; i++) {
      const pg = (startPage + i) & 1023;
      const addr = pg * 4096 + ((seed * 17 + i * 31) & 0xFFE);
      assert.equal(core.oc_patch_ram(m, addr >>> 0, 2, ((seed + i * 13) & 0xffff) | 1), 1);
    }
  };

  const results = {};
  const baseSnap = core.oc_save_pages(m, 0);
  const ramLen = core.oc_ram_bytes(m) >>> 0;
  const readRam = () => new Uint8Array(core.memory.buffer, core.oc_ram_ptr(m) >>> 0, ramLen);
  const baseRamCopy = readRam().slice();

  for (const nPages of [64, 256, 768, 1024]) {
    const iters = nPages >= 512 ? 25 : 60;
    const saveArr = [];
    const restoreArr = [];
    const syncDirtyArr = [];
    for (let it = 0; it < iters; it++) {
      assert.equal(core.oc_restore_pages(m, baseSnap), 0);
      dirtyPages(nPages, it + 1);

      let t0 = performance.now();
      const s = core.oc_save_pages(m, baseSnap);
      saveArr.push((performance.now() - t0) * 1000);

      t0 = performance.now();
      const h = core.oc_sync_digest(m);
      syncDirtyArr.push((performance.now() - t0) * 1000);
      if (it === 0) results[`sync_h_${nPages}`] = h;

      dirtyPages(16, it + 999);
      t0 = performance.now();
      assert.equal(core.oc_restore_pages(m, baseSnap), 0);
      restoreArr.push((performance.now() - t0) * 1000);
      if (it === 0) {
        assert.deepEqual(readRam(), baseRamCopy, `restore_${nPages} RAM mismatch vs baseSnap`);
      }

      core.oc_free_pages(s);
    }
    results[`save_${nPages}_us`] = median(saveArr);
    results[`restore_${nPages}_us`] = median(restoreArr);
    results[`sync_dirty_${nPages}_us`] = median(syncDirtyArr);
  }

  // Realistic 5-slot rollback ring churn (64 dirty pages/frame + free oldest + sync + periodic restore)
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    const ring = new Array(5).fill(0);
    const ringRam = new Array(5).fill(null);
    let prev = baseSnap;
    const ringSave = [];
    const ringSync = [];
    for (let f = 0; f < 60; f++) {
      dirtyPages(64, f + 500);
      const slot = f % 5;
      const old = ring[slot];
      let t0 = performance.now();
      const s = core.oc_save_pages(m, prev);
      ringSave.push((performance.now() - t0) * 1000);
      if (old) core.oc_free_pages(old);
      ring[slot] = s;
      if (f % 10 === 6) ringRam[slot] = readRam().slice();
      prev = s;
      t0 = performance.now();
      const h = core.oc_sync_digest(m);
      ringSync.push((performance.now() - t0) * 1000);
      if (f === 59) results.ring_h = h;
      if (f >= 8 && f % 10 === 0) {
        const targetSlot = (f - 4) % 5;
        const target = ring[targetSlot];
        assert.equal(core.oc_restore_pages(m, target), 0);
        if (ringRam[targetSlot]) {
          assert.deepEqual(readRam(), ringRam[targetSlot], `ring frame ${f} restored RAM mismatch`);
        }
        prev = target;
      }
    }
    results.ring_save_64_us = median(ringSave);
    results.ring_sync_64_us = median(ringSync);
    for (const s of ring) if (s) core.oc_free_pages(s);
  }

  // Dirty-but-identical rewrite (`same()` path): write original bytes back so pages are marked dirty
  // without changing contents.
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    const ramPtr = core.oc_ram_ptr(m) >>> 0;
    const origVals = new Uint16Array(128);
    const ramView = new Uint8Array(core.memory.buffer, ramPtr, 4 * 1024 * 1024);
    for (let i = 0; i < 128; i++) {
      const addr = (64 + i) * 4096;
      origVals[i] = (ramView[addr] << 8) | ramView[addr + 1];
    }
    const sameArr = [];
    for (let it = 0; it < 40; it++) {
      assert.equal(core.oc_restore_pages(m, baseSnap), 0);
      for (let i = 0; i < 128; i++) {
        const addr = (64 + i) * 4096;
        // Write inverted then restore original so dirty bit is set with identical bytes!
        assert.equal(core.oc_patch_ram(m, addr, 2, origVals[i] ^ 1), 1);
        assert.equal(core.oc_patch_ram(m, addr, 2, origVals[i]), 1);
      }
      const t0 = performance.now();
      const s = core.oc_save_pages(m, baseSnap);
      sameArr.push((performance.now() - t0) * 1000);
      core.oc_free_pages(s);
    }
    results.save_same_128_us = median(sameArr);
  }

  // Clean cached sync_digest
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    core.oc_sync_digest(m);
    const arr = [];
    for (let it = 0; it < 200; it++) {
      const t0 = performance.now();
      results.sync_clean_h = core.oc_sync_digest(m);
      arr.push((performance.now() - t0) * 1000);
    }
    results.sync_clean_us = median(arr);
  }

  // Non-delta full restore
  {
    assert.equal(core.oc_restore_pages(m, baseSnap), 0);
    const fullSnap = core.oc_save_pages(m, 0);
    const arr = [];
    for (let it = 0; it < 30; it++) {
      const t0 = performance.now();
      assert.equal(core.oc_restore_pages(m, it & 1 ? baseSnap : fullSnap), 0);
      arr.push((performance.now() - t0) * 1000);
    }
    assert.deepEqual(readRam(), baseRamCopy, 'restore_full RAM mismatch vs baseSnap');
    results.restore_full_us = median(arr);
    core.oc_free_pages(fullSnap);
  }

  core.oc_free_pages(baseSnap);
  core.oc_free(m);

  // 8 MiB (2048-page) Sparse -> Dense cutoff & Dense hysteresis sweep
  {
    const m8 = loadCart(core, fourRom, 8);
    core.oc_set_skip_vi?.(m8, 1);
    for (let f = 0; f < 4; f++) {
      assert.equal(core.oc_latch_four(m8, 0x8000_0000, 0, 0, 0), 0);
      assert(core.oc_step_frame_fast(m8, 0x8000_0000, 2_000_000) > 0n);
    }
    const base8 = core.oc_save_pages(m8, 0);
    const dirty8 = (count, seed) => {
      for (let i = 0; i < count; i++) {
        const pg = (64 + i) & 2047;
        const addr = pg * 4096 + ((seed * 17 + i * 31) & 0xFFE);
        assert.equal(core.oc_patch_ram(m8, addr >>> 0, 2, ((seed + i * 13) & 0xffff) | 1), 1);
      }
    };
    for (const nPages of [512, 1088, 1536]) {
      const arr = [];
      for (let it = 0; it < 20; it++) {
        assert.equal(core.oc_restore_pages(m8, base8), 0);
        dirty8(nPages, it + 1);
        const t0 = performance.now();
        const s = core.oc_save_pages(m8, base8);
        arr.push((performance.now() - t0) * 1000);
        core.oc_free_pages(s);
      }
      results[`save8m_${nPages}_us`] = median(arr);
    }
    // Alternating high/medium churn (1536 -> 700 pages) exercises Dense hysteresis vs capture_scan cliff
    {
      const arr = [];
      for (let it = 0; it < 16; it++) {
        assert.equal(core.oc_restore_pages(m8, base8), 0);
        dirty8(1536, it + 100);
        const sDense = core.oc_save_pages(m8, base8);
        dirty8(700, it + 200);
        const t0 = performance.now();
        const sNext = core.oc_save_pages(m8, sDense);
        arr.push((performance.now() - t0) * 1000);
        core.oc_free_pages(sNext);
        core.oc_free_pages(sDense);
      }
      results.save8m_hyst_us = median(arr);
    }
    core.oc_free_pages(base8);
    core.oc_free(m8);
  }

  return results;
}

// ---------------------------------------------------------------------------
// 4-player sunset/out/four.elf rollback recovery
// ---------------------------------------------------------------------------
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
        stepOne(i, true);
      }
      const r0 = performance.now();
      assert.equal(core.oc_restore_pages(m, ring[t % 5]), 0);
      const rDt = (performance.now() - r0) * 1000;
      restoreUs.push(rDt);
      lastSnap = ring[t % 5];
      const rec0 = performance.now();
      for (let i = t; i < t + 4; i++) {
        if (i !== t) saveAt(i);
        stepOne(i, false);
      }
      recoveryUs.push(rDt + (performance.now() - rec0) * 1000);
      t += 3;
      continue;
    }
    const sDt = saveAt(t);
    if (t >= 12) saveUs.push(sDt);
    const t0 = performance.now();
    stepOne(t, false);
    const dt = (performance.now() - t0) * 1000;
    if (t >= 12) stepUs.push(dt);
  }

  const ramPtr = core.oc_ram_ptr(m) >>> 0;
  const ramLen = core.oc_ram_bytes(m) >>> 0;
  const ramCopy = new Uint8Array(core.memory.buffer, ramPtr, ramLen).slice();
  const digest = core.oc_digest(m);
  const syncDigest = core.oc_sync_digest(m);
  for (const s of ring) if (s) core.oc_free_pages(s);
  core.oc_free(m);
  return {
    stepP50: pct(stepUs, 0.5),
    saveP50: pct(saveUs, 0.5),
    restoreP50: pct(restoreUs, 0.5),
    recP50: pct(recoveryUs, 0.5),
    digest,
    syncDigest,
    ramCopy,
  };
}

// ---------------------------------------------------------------------------
// Interleaved A/B runner
// ---------------------------------------------------------------------------
function runAB(fn) {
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

console.log(`Worker F (Round 2) RSP + Pages A/B Benchmark (rounds=${rounds})`);
console.log(`  A (base): ${basePath} (${baseBytes.byteLength} B)`);
console.log(`  B (cand): ${candPath} (${candBytes.byteLength} B, delta=${candBytes.byteLength - baseBytes.byteLength >= 0 ? '+' : ''}${candBytes.byteLength - baseBytes.byteLength} B)`);

if (shouldRun('rsp')) {
  console.log('\n=== 1. RSP Wasm JIT SIMD microcode benchmarks (interleaved A/B + interpreter parity) ===');
  const diffDigestA = runRspExhaustiveDiff('A');
  const diffDigestB = runRspExhaustiveDiff('B');
  assert.equal(diffDigestA, diffDigestB, 'rsp_diff base vs cand digest mismatch');
  console.log(`  rsp_diff_edge      PARITY OK (JIT == interp == base, 256 flag combos + extreme lanes, digest=${diffDigestB.toString(16)})`);

  runSharedModuleRegression(candMod);
  console.log('  rsp_shared_module  PARITY OK (two fresh Wasm instances share compiled RSP JIT module, 0 emits on inst2)');

  const delayDigestB = runRspParityRom('B', 'rsp_delay_slot', RSP_DELAY_SLOT_ROM, 16);
  console.log(`  rsp_delay_slot     PARITY OK (SHV/STV/LRV/SRV/SQV in BNE & JR delay slots, digest=${delayDigestB.toString(16)})`);

  const sdvDigestB = runRspParityRom('B', 'rsp_sdv_pinned', RSP_SDV_PINNED_ROM, 16);
  console.log(`  rsp_sdv_pinned     PARITY OK (mutated pinned VPR + SDV e=0..8 self-loop, digest=${sdvDigestB.toString(16)})`);

  const wrapMfDigestB = runRspParityRom('B', 'rsp_wrap_multifn', RSP_WRAP_MULTIFN_ROM, 16);
  console.log(`  rsp_wrap_multifn   PARITY OK (>32-blk 7-blk extracted loop + da=0xFF8..0xFFF SIMD wrap, digest=${wrapMfDigestB.toString(16)})`);

  for (const name of Object.keys(RSP_ROMS)) {
    const refInterp = benchRsp('B', name, { enableRspJit: false });
    const { aRuns, bRuns } = runAB((w) => benchRsp(w, name, { enableRspJit: true }));
    for (let r = 0; r < rounds; r++) {
      assert.equal(bRuns[r].digest, refInterp.digest, `${name} round ${r} JIT vs interp digest mismatch`);
      assert.equal(bRuns[r].syncDigest, refInterp.syncDigest, `${name} round ${r} JIT vs interp syncDigest mismatch`);
      assert.equal(aRuns[r].digest, bRuns[r].digest, `${name} round ${r} base vs cand digest mismatch`);
      assert.equal(aRuns[r].syncDigest, bRuns[r].syncDigest, `${name} round ${r} base vs cand syncDigest mismatch`);
    }
    const aMs = median(aRuns.map((r) => r.ms));
    const bMs = median(bRuns.map((r) => r.ms));
    const aM = median(aRuns.map((r) => r.mips));
    const bM = median(bRuns.map((r) => r.mips));
    console.log(
      `  ${name.padEnd(18)} A=${aMs.toFixed(2).padStart(7)} ms (${aM.toFixed(1).padStart(5)} M/s)  B=${bMs.toFixed(2).padStart(7)} ms (${bM.toFixed(1).padStart(5)} M/s)  (${fmtDelta(aMs, bMs, false)})  interp=${refInterp.ms.toFixed(2)} ms  rspSteps=${bRuns[0].rspSteps}`
    );
  }
}

if (shouldRun('pages')) {
  console.log('\n=== 2. Rollback save_pages + sync_digest + restore_pages (64/256/768/1024 dirty pages) ===');
  const { aRuns, bRuns } = runAB(benchPagesSweep);
  for (let r = 0; r < rounds; r++) {
    for (const n of [64, 256, 768, 1024]) {
      assert.equal(aRuns[r][`sync_h_${n}`], bRuns[r][`sync_h_${n}`], `sync_h_${n} round ${r} mismatch`);
    }
    assert.equal(aRuns[r].ring_h, bRuns[r].ring_h, `ring_h round ${r} mismatch`);
    assert.equal(aRuns[r].sync_clean_h, bRuns[r].sync_clean_h, `sync_clean_h round ${r} mismatch`);
  }
  for (const k of [
    'save_64_us', 'save_256_us', 'save_768_us', 'save_1024_us',
    'ring_save_64_us', 'save_same_128_us',
    'restore_64_us', 'restore_256_us', 'restore_768_us', 'restore_1024_us', 'restore_full_us',
    'sync_dirty_64_us', 'sync_dirty_256_us', 'sync_dirty_768_us', 'sync_dirty_1024_us',
    'ring_sync_64_us', 'sync_clean_us',
    'save8m_512_us', 'save8m_1088_us', 'save8m_1536_us', 'save8m_hyst_us',
  ]) {
    const aV = median(aRuns.map((r) => r[k]));
    const bV = median(bRuns.map((r) => r[k]));
    console.log(`  ${k.padEnd(20)} A=${aV.toFixed(1).padStart(8)} µs  B=${bV.toFixed(1).padStart(8)} µs  (${fmtDelta(aV, bV, false)})`);
  }
}

if (shouldRun('four')) {
  console.log('\n=== 3. 4-player sunset/out/four.elf rollback recovery (interleaved A/B) ===');
  for (const yielding of [true, false]) {
    const mode = yielding ? 'yielding' : 'step_fast';
    const { aRuns, bRuns } = runAB((w) => benchFourPlayer(w, { yielding }));
    for (let r = 0; r < rounds; r++) {
      assert.equal(aRuns[r].digest, bRuns[r].digest, `four-${mode} round ${r} digest mismatch`);
      assert.equal(aRuns[r].syncDigest, bRuns[r].syncDigest, `four-${mode} round ${r} syncDigest mismatch`);
      assert.deepEqual(aRuns[r].ramCopy, bRuns[r].ramCopy, `four-${mode} round ${r} RAM mismatch`);
    }
    console.log(`  [${mode}] PARITY OK (${rounds}/${rounds} rounds) digest=${bRuns[0].digest.toString(16)}`);
    for (const [k, lbl] of [
      ['stepP50', 'step_p50'],
      ['saveP50', 'save_p50'],
      ['restoreP50', 'rest_p50'],
      ['recP50', 'rec4_p50'],
    ]) {
      const aV = median(aRuns.map((r) => r[k]));
      const bV = median(bRuns.map((r) => r[k]));
      console.log(`    ${lbl.padEnd(10)} A=${aV.toFixed(1).padStart(8)} µs  B=${bV.toFixed(1).padStart(8)} µs  (${fmtDelta(aV, bV, false)})`);
    }
  }
}
