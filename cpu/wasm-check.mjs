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
