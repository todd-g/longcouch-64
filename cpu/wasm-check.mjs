// `node wasm-check.mjs`: the browser check's Wasm work, in Node, with no browser.
// Builds native and Wasm with Cargo (offline), runs harness.mjs's page code in
// Node's WebAssembly engine, checks it against native, then measures throughput.
import assert from 'node:assert/strict';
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
