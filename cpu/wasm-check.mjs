// `node wasm-check.mjs`: the browser check's Wasm work, in Node, with no browser.
// Builds native and Wasm with Cargo (offline), runs harness.mjs's page code in
// Node's WebAssembly engine, checks it against native, then measures throughput.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { controllerReference, exerciseController, checkController } from './controller-check.mjs';
import {
  build,
  checkArith,
  checkTimer,
  checkVideo,
  checkWire,
  exercise,
  exerciseArith,
  exerciseTimer,
  exerciseVideo,
  frames,
} from './harness.mjs';

const { native, reference, arith, timer, video, binary } = build();
const controller = controllerReference(frames);
const floating = controllerReference(frames, true);

const run = await exercise({ binary, frames });
assert.deepEqual(run.results, reference);
checkWire(run.outgoing, native);
const resumed = await exercise({ binary, frames, incoming: run.outgoing });
run.history.slice(frames / 2).forEach((hash, i) => assert.equal(resumed.history[i], hash, 'handoff ' + i));
console.log('demo', frames, 'frames, rewind, changed input and fresh-instance handoff match native', run.results);

const arithRun = await exerciseArith({ binary, frames, at: arith.frame, steps: arith.steps });
checkArith(arithRun, arith);
console.log(
  'arith',
  frames,
  `frames match native ${arith.digest}; checkpoint ${arith.steps} steps into frame ${arith.frame}`,
  `(after DMULT, before MFLO) has native bytes ${arith.checksum} and resumes identically`,
);

const timerRun = await exerciseTimer({ binary, frames, at: timer.frame, steps: timer.steps });
checkTimer(timerRun, timer);
const handoff = await exerciseTimer({ binary, frames, at: timer.frame, incoming: timerRun.outgoing });
assert.equal(handoff.digest, timer.digest, 'timer handoff differs');
console.log(
  'timer',
  frames,
  `frames match native ${timer.digest}; checkpoint ${timer.steps} step calls into frame ${timer.frame}`,
  `(inside a timer handler entered from a BNE delay slot, IP7 pending) has native bytes ${timer.checksum},`,
  'resumes identically in this and a fresh instance, replays from a rewind, and diverges on changed input',
);

const videoRun = await exerciseVideo({ binary, frames, at: video.frame, steps: video.steps });
checkVideo(videoRun, video);
const videoHandoff = await exerciseVideo({ binary, frames, at: video.frame, incoming: videoRun.outgoing });
assert.equal(videoHandoff.state, videoRun.state, 'video handoff differs');
console.log(
  'video',
  frames,
  `frames match native ${video.digest}, final picture ${video.picture} matches the model;`,
  `checkpoint ${video.steps} step calls into frame ${video.frame} (inside the VI handler, interrupt pending)`,
  `has native bytes ${video.checksum}, resumes identically in this and a fresh instance, replays and diverges`,
);

const serial = await exerciseController({ binary, frames });
checkController(serial, controller);
checkController(
  await exerciseController({ binary, frames, incoming: serial.outgoing }),
  controller,
  Math.floor(frames / 2),
);
console.log('SI', frames, 'four-port frames, checkpoint bytes, changed input and fresh-instance resume match native');

const fp = await exerciseController({ binary, frames, float: true });
checkController(fp, floating);
checkController(
  await exerciseController({ binary, frames, float: true, incoming: fp.outgoing }),
  floating,
  Math.floor(frames / 2),
);
console.log('FP32', frames, 'products, saved registers, replay and resume match native');

// Throughput in Node's Wasm engine (V8). Wall clock on this host, not VR4300 cycles.
const bytes = Uint8Array.from(atob(binary), (c) => c.charCodeAt(0));
const { instance } = await WebAssembly.instantiate(bytes);
const core = instance.exports;
for (const [name, make, count] of [
  ['demo', core.oc_new_demo, 400_000],
  ['arith', core.oc_new_arith, 100_000],
  ['timer', core.oc_new_timer, 200_000],
  ['video', core.oc_new_video, 2_000],
  ['controller', core.oc_new_controller, 2_000],
]) {
  const m = make();
  let steps = 0n;
  const pad = (f) => (f % 3 === 0 ? 0x80000000 : 0) | (((f * 37) & 255) << 8) | (((f % 11) - 5) & 255) | 0;
  const scanout = name === 'video' || name === 'controller';
  const budget = scanout ? 40000 : 1000;
  const advance = (f) => {
    if (name === 'controller' && core.oc_latch_four(m, pad(f), pad(f + 1), pad(f + 2), pad(f + 3)))
      throw Error('controller latch failed');
    const n = core.oc_step_frame(m, pad(f), budget);
    if (n <= 0n) throw Error(name + ' benchmark halted at frame ' + f);
    return n;
  };
  for (let f = 0; f < (scanout ? 200 : 2_000); f++) advance(f);
  const start = performance.now();
  for (let f = 0; f < count; f++) steps += advance(f);
  const seconds = (performance.now() - start) / 1000;
  console.log(
    `wasm ${name.padEnd(6)} ${(Number(steps) / seconds / 1e6).toFixed(1)} M instr/s, ${(count / seconds).toFixed(0)} frames/s`,
  );
  core.oc_free(m);
}
const m = core.oc_new_arith();
const ptr = core.oc_checkpoint_alloc();
const size = core.oc_checkpoint_size();
const n = 500;
let start = performance.now();
for (let i = 0; i < n; i++) core.oc_write_checkpoint(m, ptr);
const write = (performance.now() - start) / n;
start = performance.now();
for (let i = 0; i < n; i++) assert.equal(core.oc_restore_checkpoint(m, ptr, size), 0);
const restore = (performance.now() - start) / n;
console.log(
  `wasm checkpoint ${size} bytes: write ${(write * 1000).toFixed(0)} µs, validate+restore ${(restore * 1000).toFixed(0)} µs`,
);
core.oc_checkpoint_free(ptr);
core.oc_free(m);

// Original cartridge. The CPU repeatedly reads Count and stores its running sum.
// The RSP alternates long quiet stretches with exact DMA and DPC ticks.
function residencyCart(running, multi, smc, park) {
  const rom = Buffer.alloc(4096 + (1 << 20));
  rom.writeUInt32BE(0x80371240);
  rom.writeUInt32BE(0x80001000, 8);
  const code = [0x3c08a440];
  const write = (offset, value) => code.push(0x3c090000 | value >>> 16, 0x35290000 | (value & 65535), 0xad090000 | offset);
  for (const [off, value] of [[0, 0x303], [4, 0x4000], [8, 16], [12, 0x3ff], [28, 1023],
    [36, 16], [40, 32], [48, 1024], [52, 1024], [24, 63]]) write(off, value);
  code.push(0x3c08a400);
  // The taken BNE skips an exact tick at 64. A fresh static bound buys
  // another block after the branch without spilling pinned registers.
  // SP_MEM_ADDR, SP_DRAM_ADDR, SP_WR_LEN (one row), DPC_END, loop.
  for (const [i, word] of [[0, 0x34018000], [62, 0x14200002], [64, 0x40802000], [122, 0x40800000], [123, 0x40810800],
    [124, 0x40801800], [140, 0x40804800], [254, 0x1000ff01]]) write(4096 + i * 4, word);
  code.push(0x3c082400, 0x40886000, 0x3c108002, 0x3c08a404);
  write(16, running ? 1 : 0);
  if (park) {
    // A short loop followed by a device read forces repeated costly entries.
    code.push(0x34090008, 0x26310001, 0xae110000, 0x2529ffff, 0x1520fffc, 0,
      0x8d0a0010, 0x1000fff8, 0);
  } else if (smc) {
    // One iteration redirects SW from data to the compiled delay slot.
    // Replace NOP with ADDIU so stale translated code changes the digest.
    code.push(0x34130000, 0x3c0c2631, 0x358c0001);
    const slot = 0x1000 + 4 * (code.length + 7);
    code.push(0x3a690000 | smc, 0x2d290001, 0x00094c40, 0x02095023,
      0xad4c0000 | slot, 0x26730001, 0x1000fff9, 0);
  } else if (multi) {
    // Five loops of fourteen diamonds each exceed the 128-block chunk size.
    const outer = code.length;
    for (let i = 0; i < 5; i++) {
      code.push(0x34080014);
      const head = code.length;
      for (let j = 0; j < 14; j++) {
        code.push(0x32290000 | (1 << (j & 7)), 0x11200002, 0x26310003 + i + j, 0x02519026, 0x26520007 + j);
      }
      code.push(0xae120000 + 4 * i, 0x2508ffff);
      code.push(0x15000000 | ((head - code.length - 1) & 65535), 0x02328821);
    }
    code.push(0x08000400 + outer, 0);
  } else {
    code.push(0x40094800, 0x02298821, 0xae110000, 0x26310001, 0x400a4800, 0x022a8821,
      0x1000fff9, 0x26310001);
  }
  code.forEach((w, i) => rom.writeUInt32BE(w >>> 0, 4096 + 4 * i));
  return rom;
}

function runResidency(core, { running = true, multi = false, yielding = false, smc = 0, park = false } = {}) {
  const rom = residencyCart(running, multi, smc, park);
  const count = park ? 38 : smc ? 7 : 14;
  const directory = mkdtempSync(join(tmpdir(), 'lc64-jit-'));
  const file = join(directory, 'synthetic.cart');
  let native;
  try {
    writeFileSync(file, rom);
    native = execFileSync('cargo', ['run', '--locked', '--offline', '--release', '--example', 'cart', '--', file, String(count)],
      { cwd: import.meta.dirname, encoding: 'utf8' }).trim().split('\n').map(line => {
        const [, , steps, digest] = line.split(' ');
        return { steps: BigInt(steps), digest: BigInt('0x' + digest) };
      });
  } finally {
    rmSync(directory, { recursive: true, force: true });
  }
  const buf = core.oc_checkpoint_alloc_sized(rom.length);
  new Uint8Array(core.memory.buffer, buf, rom.length).set(rom);
  const fast = core.oc_load_cart(buf, rom.length, 4);
  const slow = core.oc_load_cart(buf, rom.length, 4);
  core.oc_checkpoint_free_sized(buf, rom.length);
  const bytes = core.oc_machine_checkpoint_size(fast);
  const cp = core.oc_checkpoint_alloc_sized(bytes);
  const table = core.__indirect_function_table;
  const modules = new Map();
  const diag = i => Number(core.oc_cpu_jit_diag(fast, i));
  function attach() {
    const hash = core.oc_cpu_jit_pending_hash(fast);
    if (!hash) return;
    if (!modules.has(hash)) {
      const n = core.oc_cpu_jit_emit(fast);
      assert(n > 0);
      const ptr = core.oc_cpu_jit_buf_ptr(fast);
      const mod = new WebAssembly.Module(new Uint8Array(core.memory.buffer, ptr, n));
      const inst = new WebAssembly.Instance(mod, { e: {
        m: core.memory, f: core.oc_cpu_jit_fpu, d: core.oc_cpu_jit_muldiv,
        s: core.oc_cpu_jit_store_slow, x: core.oc_cpu_jit_misc, r: core.oc_cpu_jit_rsp_refill,
      } });
      const index = table.grow(1);
      table.set(index, inst.exports.run);
      modules.set(hash, index);
    }
    assert(core.oc_cpu_jit_attach(fast, modules.get(hash)));
  }
  function frame(m) {
    if (!yielding) return core.oc_step_frame(m, 0, 500_000);
    assert.equal(core.oc_rdp_begin_frame(m, 0, 500_000, 0), 0);
    assert.equal(core.oc_rdp_step_chunk(m), 0);
    return core.oc_rdp_frame_steps(m);
  }
  let rolled;
  const history = [];
  const parked = [];
  try {
    for (let f = 0; f < count; f++) {
      attach();
      const where = 'residency frame ' + f;
      assert.equal(frame(slow), native[f].steps, where);
      assert.equal(frame(fast), native[f].steps, where);
      assert.equal(BigInt.asUintN(64, core.oc_digest(slow)), native[f].digest, where + ' detached');
      assert.equal(BigInt.asUintN(64, core.oc_digest(fast)), native[f].digest, where + ' attached');
      history.push(core.oc_sync_digest(slow));
      assert.equal(core.oc_sync_digest(fast), history[f], where);
      if (park) {
        if (diag(20) !== parked.length) parked.push([f, diag(15)]);
        continue;
      }
      if (f === 7) {
        assert(diag(2) > 0, 'must execute Wasm before restore');
        assert.equal(core.oc_write_checkpoint_sized(fast, cp, bytes), 0);
        assert.equal(core.oc_restore_checkpoint_sized(fast, cp, bytes), 0);
        assert.equal(core.oc_sync_digest(fast), history[f]);
      }
      if (f === 10) rolled = core.oc_save_pages(fast, 0);
    }
    if (park) {
      assert.equal(diag(6), 1, 'no recompilation on unpark');
      assert.deepEqual(parked, [[6, 512], [36, 1024]]);
      return parked;
    }
    if (smc) {
      assert(diag(16) > diag(17), 'a successful Tier 1 grant must precede SMC');
      assert.equal(diag(5), 0, 'SMC must detach before another compiled entry');
      if (smc === 25005) {
        assert.equal(diag(13), 0, 'store must execute in the bridge');
        assert.equal(diag(14), diag(15), 'all entries must leave via bridge exit 7');
      } else {
        assert.equal(diag(13), 1, 'Wasm SMC must exit immediately');
      }
      return;
    }
    const before = diag(2);
    assert.equal(core.oc_restore_pages(fast, rolled), 0);
    for (let f = 11; f < count; f++) {
      attach();
      assert.equal(frame(fast), native[f].steps);
      assert.equal(core.oc_sync_digest(fast), history[f], 'rollback frame ' + f);
    }
    assert(diag(2) > before, 'rollback must execute attached code');
    assert.equal(modules.size, 1, 'checkpoint restore must reuse the module');
    const [entries, refills, bridges, bridgeSteps, aborts, parks, resumes, cross] =
      Array.from({ length: 8 }, (_, i) => diag(15 + i));
    if (running) {
      assert(refills >= bridges && bridges > 0 && bridgeSteps > 0 && resumes > 0);
      assert(diag(14) > 0, 'exact bridge exit');
      if (multi) {
        assert(diag(5) > 128);
        assert(cross > 0 && cross < resumes, 'both intra- and cross-chunk resumes');
      } else {
        assert(resumes > entries, 'repeated DMA and DPC ticks must stay inside run()');
      }
    } else {
      assert.equal(bridges + refills + diag(14), 0);
      assert.equal(diag(7), entries, 'no RSP must retain budget exit 0');
    }
    console.log('VR4300 residency', { running, multi, yielding, entries, refills, bridges, bridgeSteps,
      aborts, parks, resumes, cross, wasmStepsPerEntry: Math.round(diag(2) / entries) });
  } finally {
    if (rolled) core.oc_free_pages(rolled);
    core.oc_checkpoint_free_sized(cp, bytes);
    core.oc_free(fast);
    core.oc_free(slow);
  }
}

runResidency(core, { running: false });
runResidency(core, { yielding: true });
runResidency(core, { multi: true });
// On this eight-instruction loop iteration 25005 straddles the DMA cluster,
// while 25030 follows a refill. Both stores change a compiled delay slot.
runResidency(core, { yielding: true, smc: 25005 });
runResidency(core, { yielding: true, smc: 25030 });
assert.deepEqual(runResidency(core, { running: false, park: true, yielding: true }),
  runResidency(core, { running: false, park: true }));

// Regression (P0-1): RSP JIT soft-cap exit in `run_ahead_dyn` must never commit a Class B
// `SP_RD_LEN` DMA landing one tick early when the landing coincides with a JIT block leader
// whose block exceeds the remaining speculative budget.
function runRspDmaSoftCapBoundary(core) {
  const rom = Buffer.alloc(4096 + (1 << 20));
  rom.writeUInt32BE(0x80371240);
  rom.writeUInt32BE(0x80001000, 8);
  const code = [0x3c08a440];
  const write = (off, val) => code.push(0x3c090000 | (val >>> 16), 0x35290000 | (val & 65535), 0xad090000 | off);
  for (const [off, val] of [[0, 0x303], [4, 0x4000], [8, 16], [12, 0x3ff], [28, 1023],
    [36, 16], [40, 32], [48, 1024], [52, 1024], [24, 63]]) write(off, val);
  // Seed RDRAM 0x20000..0x20110 so DMA transfers non-zero words into DMEM.
  code.push(0x3c088002);
  write(0, 0x12345678);
  write(264, 0xdeadbeef);
  // RSP IMEM: 64-instruction loop (PC 0..63); at PC 29 issue a 272-byte SP_RD_LEN DMA
  // (len = 0x10f -> dma_remaining = 35 -> lands right at PC 0, the 64-instr JIT block leader).
  code.push(0x3c08a400);
  const imem = new Array(64).fill(0);
  imem[0] = 0x34010000;  // ORI r1, r0, 0 (DMEM 0)
  imem[1] = 0x3c020002;  // LUI r2, 0x0002 (RDRAM 0x20000)
  imem[2] = 0x3403010f;  // ORI r3, r0, 0x10f (272 bytes)
  imem[27] = 0x40810000; // MTC0 r1, SP_MEM_ADDR
  imem[28] = 0x40820800; // MTC0 r2, SP_DRAM_ADDR
  imem[29] = 0x40831000; // MTC0 r3, SP_RD_LEN
  imem[62] = 0x1000ffc1; // BEQ r0, r0, 0 (self-loop of 64 instrs)
  imem[63] = 0x24840001; // ADDIU r4, r4, 1 (delay slot)
  for (let i = 0; i < imem.length; i++) if (imem[i]) write(4096 + i * 4, imem[i]);
  // Unhalt RSP (`SP_STATUS = CLEAR_HALT = 1`) and run a 61-instruction CPU loop (3 ops + 56 NOPs
  // + BEQ + delay-slot SP_STATUS poll) so the Class B DMA landing hits the exact `run_ahead_dyn`
  // soft-cap boundary where a 64-instruction JIT block exceeds the remaining speculative budget.
  code.push(0x3c08a404, 0x34090001, 0xad090010, 0x3c108002);
  code.push(
    0x26310001, // ADDIU s1, s1, 1
    0x022a8821, // ADDU s1, s1, t2 (mix prior SP_STATUS read)
    0xae110004, // SW s1, 4(s0)
  );
  for (let i = 0; i < 56; i++) code.push(0); // 56 NOPs to align CPU burst window with DMA landing
  code.push(
    0x1000ffc4, // BEQ r0, r0, -60 (loop back 60 words to ADDIU s1)
    0x8d0a0010, // LW t2, SP_STATUS(t0) (delay slot poll!)
  );
  code.forEach((w, i) => rom.writeUInt32BE(w >>> 0, 4096 + 4 * i));

  const buf = core.oc_checkpoint_alloc_sized(rom.length);
  new Uint8Array(core.memory.buffer, buf, rom.length).set(rom);
  const withJit = core.oc_load_cart(buf, rom.length, 4);
  const noJit = core.oc_load_cart(buf, rom.length, 4);
  core.oc_checkpoint_free_sized(buf, rom.length);
  const table = core.__indirect_function_table;
  const rspMods = new Map();
  let attachedRsp = false;
  try {
    for (let f = 0; f < 6; f++) {
      const h = core.oc_rsp_jit_pending_hash(withJit);
      if (h !== 0n) {
        if (!rspMods.has(h)) {
          const n = core.oc_rsp_jit_emit(withJit);
          assert(n > 0);
          const ptr = core.oc_rsp_jit_buf_ptr(withJit);
          const mod = new WebAssembly.Module(new Uint8Array(core.memory.buffer, ptr, n));
          const inst = new WebAssembly.Instance(mod, { e: { m: core.memory, h: core.oc_rsp_jit_helper } });
          const idx = table.grow(1);
          table.set(idx, inst.exports.run);
          rspMods.set(h, idx);
        }
        core.oc_rsp_jit_attach(withJit, rspMods.get(h));
        attachedRsp = true;
      }
      assert.equal(core.oc_step_frame(withJit, 0, 500_000), core.oc_step_frame(noJit, 0, 500_000));
      assert.equal(core.oc_sync_digest(withJit), core.oc_sync_digest(noJit), `RSP DMA soft-cap frame ${f}`);
      assert.equal(core.oc_digest(withJit), core.oc_digest(noJit), `RSP DMA soft-cap digest frame ${f}`);
    }
    assert(attachedRsp, 'expected RSP JIT to attach for soft-cap DMA boundary test');
  } finally {
    core.oc_free(withJit);
    core.oc_free(noJit);
  }
}

// Regression (P1-1): late TLB activation after a non-TLB VR4300 JIT module has attached
// must trigger a TLB-aware re-profile and resume executing Wasm JIT steps with exact parity.
function runLateTlbReprofile(core) {
  const rom = Buffer.alloc(4096 + (1 << 20));
  rom.writeUInt32BE(0x80371240);
  rom.writeUInt32BE(0x80001000, 8);
  const code = [0x3c08a440];
  const write = (off, val) => code.push(0x3c090000 | (val >>> 16), 0x35290000 | (val & 65535), 0xad090000 | off);
  for (const [off, val] of [[0, 0x303], [4, 0x4000], [8, 16], [12, 0x3ff], [28, 1023],
    [36, 16], [40, 32], [48, 1024], [52, 1024], [24, 63]]) write(off, val);
  // Enable CU1/FR=1, run a tight KSEG0 loop; once iteration counter s2 hits 32_768 (~frame 8,
  // after initial non-TLB JIT attaches at frame 5), install one valid TLBWI mapping.
  code.push(0x3c082400, 0x40886000, 0x3c108002, 0x34120000, 0x34148000); // s2=0, s4=0x8000
  const loopHead = code.length;
  code.push(
    0x26310001, // ADDIU s1, s1, 1
    0x26520001, // ADDIU s2, s2, 1
    0xae110000, // SW s1, 0(s0)
    0x1654000a, // BNE s2, s4, skip_tlb (10 instrs ahead)
    0x00000000, // NOP
    0x40800000, // MTC0 zero, Index (0)
    0x40802800, // MTC0 zero, PageMask (5)
    0x3c0b0010, // LUI t3, 0x0010
    0x408b5000, // MTC0 t3, EntryHi (10)
    0x340c0817, // ORI t4, zero, 0x0817 (PFN 0x20, D=1, V=1, G=1)
    0x408c1000, // MTC0 t4, EntryLo0 (2)
    0x40801800, // MTC0 zero, EntryLo1 (3)
    0x42000002, // TLBWI
    0x8d6d0000, // LW t5, 0(t3) — touch mapped KUSEG 0x00100000 so `has_active_mappings()` becomes true
    0x00000000, // NOP
    0x10000000 | ((loopHead - (code.length + 15) - 1) & 65535), // BEQ r0, r0, loopHead
    0x26310003, // ADDIU s1, s1, 3
  );
  code.forEach((w, i) => rom.writeUInt32BE(w >>> 0, 4096 + 4 * i));

  const buf = core.oc_checkpoint_alloc_sized(rom.length);
  new Uint8Array(core.memory.buffer, buf, rom.length).set(rom);
  const fast = core.oc_load_cart(buf, rom.length, 4);
  const slow = core.oc_load_cart(buf, rom.length, 4);
  core.oc_checkpoint_free_sized(buf, rom.length);
  const table = core.__indirect_function_table;
  const modules = new Map();
  let stepsBeforeTlb = 0;
  let stepsAtFrame16 = 0;
  try {
    for (let f = 0; f < 24; f++) {
      const h = core.oc_cpu_jit_pending_hash(fast);
      if (h !== 0n) {
        if (!modules.has(h)) {
          const n = core.oc_cpu_jit_emit(fast);
          assert(n > 0);
          const ptr = core.oc_cpu_jit_buf_ptr(fast);
          const mod = new WebAssembly.Module(new Uint8Array(core.memory.buffer, ptr, n));
          const inst = new WebAssembly.Instance(mod, { e: {
            m: core.memory, f: core.oc_cpu_jit_fpu, d: core.oc_cpu_jit_muldiv,
            s: core.oc_cpu_jit_store_slow, x: core.oc_cpu_jit_misc, r: core.oc_cpu_jit_rsp_refill,
          } });
          const idx = table.grow(1);
          table.set(idx, inst.exports.run);
          modules.set(h, idx);
        }
        assert(core.oc_cpu_jit_attach(fast, modules.get(h)));
      }
      assert.equal(core.oc_step_frame(fast, 0, 500_000), core.oc_step_frame(slow, 0, 500_000));
      assert.equal(core.oc_sync_digest(fast), core.oc_sync_digest(slow), `late-TLB frame ${f}`);
      if (f === 6) stepsBeforeTlb = Number(core.oc_cpu_jit_diag(fast, 2));
      if (f === 16) stepsAtFrame16 = Number(core.oc_cpu_jit_diag(fast, 2));
    }
    const finalSteps = Number(core.oc_cpu_jit_diag(fast, 2));
    assert(stepsBeforeTlb > 0, 'must execute non-TLB JIT before TLB activation');
    assert(modules.size >= 2, `expected TLB-aware reprofile module (got ${modules.size})`);
    assert(finalSteps > stepsAtFrame16 + 50_000, `expected JIT execution to resume after late TLB (${stepsAtFrame16} -> ${finalSteps})`);
  } finally {
    core.oc_free(fast);
    core.oc_free(slow);
  }
}

runRspDmaSoftCapBoundary(core);
runLateTlbReprofile(core);
console.log('review regression checks (RSP DMA soft-cap boundary, late-TLB reprofile) passed');
