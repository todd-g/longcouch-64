// Shared by browser.mjs (Chrome, WebKit) and wasm-check.mjs (Node only).
// `exercise` and `exerciseArith` are serialized into pages by Playwright, so
// they must stay self-contained: no imports, no closures over module state.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

export const cwd = import.meta.dirname;
export const frames = 600;
const wasmTarget = 'wasm32-unknown-unknown';
const cargo = (action, ...args) =>
  execFileSync('cargo', [action, '--locked', '--offline', '--release', ...args], { cwd, encoding: 'utf8' });

/** Run the native demo; return its printed endpoints and the Wasm binary as base64. */
export function build() {
  const native = cargo('run', '--', String(frames));
  const reference = Array.from(
    native.matchAll(/(?:run digest|replay digest|changed input)\s+([a-f0-9]{16})/g),
    (m) => m[1],
  );
  assert.equal(reference.length, 3, native);
  const arith = {
    digest: /arith digest\s+([a-f0-9]{16})/.exec(native)?.[1],
    checksum: /arith checksum ([a-f0-9]{16}) \((\d+) steps into frame (\d+)\)/.exec(native),
  };
  assert.ok(arith.digest && arith.checksum, native);
  const timer = {
    digest: /timer digest\s+([a-f0-9]{16})/.exec(native)?.[1],
    checksum: /timer checksum ([a-f0-9]{16}) \((\d+) steps into frame (\d+)\)/.exec(native),
  };
  assert.ok(timer.digest && timer.checksum, native);
  const video = {
    digest: /video digest\s+([a-f0-9]{16})/.exec(native)?.[1],
    picture: /video picture\s+([a-f0-9]{16})/.exec(native)?.[1],
    checksum: /video checksum ([a-f0-9]{16}) \((\d+) steps into frame (\d+)\)/.exec(native),
  };
  assert.ok(video.digest && video.picture && video.checksum, native);
  cargo('build', '--lib', '--target', wasmTarget);
  const binary = readFileSync(
    resolve(cwd, process.env.CARGO_TARGET_DIR || 'target', wasmTarget, 'release/longcouch_64.wasm'),
  ).toString('base64');
  return {
    native,
    reference,
    arith: {
      digest: arith.digest,
      checksum: arith.checksum[1],
      steps: Number(arith.checksum[2]),
      frame: Number(arith.checksum[3]),
    },
    timer: {
      digest: timer.digest,
      checksum: timer.checksum[1],
      steps: Number(timer.checksum[2]),
      frame: Number(timer.checksum[3]),
    },
    video: {
      digest: video.digest,
      picture: video.picture,
      checksum: video.checksum[1],
      steps: Number(video.checksum[2]),
      frame: Number(video.checksum[3]),
    },
    binary,
  };
}

export async function exercise({ binary, frames, incoming }) {
  const bytes = Uint8Array.from(atob(binary), (c) => c.charCodeAt(0));
  const {
    instance: { exports: core },
  } = await WebAssembly.instantiate(bytes);
  const machine = core.oc_new_demo();
  const mid = frames / 2;
  const digest = () => BigInt.asUintN(64, core.oc_digest(machine)).toString(16).padStart(16, '0');
  const ptr = core.oc_checkpoint_alloc();
  const size = core.oc_checkpoint_size();
  // Never keep a Wasm memory view across a call that could grow the heap.
  const buffer = () => new Uint8Array(core.memory.buffer, ptr, size);
  let outgoing;
  let save = 0;
  const history = [];
  const results = [];
  try {
    if (incoming) {
      if (incoming.length !== size) throw Error('wrong checkpoint length');
      buffer().set(incoming);
      const clean = digest();
      buffer()[size - 9] ^= 1;
      if (core.oc_restore_checkpoint(machine, ptr, size) === 0 || digest() !== clean) {
        throw Error('damaged transfer accepted or modified the machine');
      }
      buffer().set(incoming);
      if (core.oc_restore_checkpoint(machine, ptr, size)) throw Error('portable restore failed');
    }
    for (let pass = 0; pass < (incoming ? 1 : 3); pass++) {
      if (pass && core.oc_restore(machine, save) !== 0) throw Error('restore failed');
      for (let f = pass || incoming ? mid : 0; f < frames; f++) {
        if (!pass && !incoming && f === mid) {
          save = core.oc_snapshot(machine);
          if (core.oc_step(machine) || core.oc_write_checkpoint(machine, ptr)) throw Error('export failed');
          outgoing = Array.from(buffer());
          if (core.oc_restore(machine, save)) throw Error('source reset failed');
        }
        const a = (f % 3 === 0 || f % 7 === 0) !== (pass === 2 && f === mid);
        const x = ((f * 37) % 255) - 127;
        const y = (f % 11) - 5;
        const pad = (a ? 0x80000000 : 0) | ((x & 255) << 8) | (y & 255);
        const steps = core.oc_step_frame(machine, pad, 1000);
        if (Number(steps) !== 24 + Number(f === 0) + 3 * Number(a) - Number(!!incoming && f === mid))
          throw Error('unexpected execution length at ' + f);
        if (core.oc_peek(machine, 0x80001008) !== 3 * (f + 1)) throw Error('missed delay slot at ' + f);
        const hash = digest();
        if (!pass) history.push(hash);
        if (pass === 1 && hash !== history[f]) throw Error('rewind diverged at ' + f);
      }
      results.push(digest());
    }
    return { history, results, outgoing };
  } finally {
    core.oc_checkpoint_free(ptr);
    if (save) core.oc_snapshot_free(save);
    core.oc_free(machine);
  }
}

// The multiply/divide diagnostic on the same input script. Single-steps
// `steps` instructions into frame `at` (native picks the point just after a
// DMULT, before any MFLO reads it), exports a checkpoint there, finishes the
// run, then resumes the bytes in a second machine of the same instance.
export async function exerciseArith({ binary, frames, at, steps }) {
  const bytes = Uint8Array.from(atob(binary), (c) => c.charCodeAt(0));
  const {
    instance: { exports: core },
  } = await WebAssembly.instantiate(bytes);
  const hex = (m) => BigInt.asUintN(64, core.oc_digest(m)).toString(16).padStart(16, '0');
  const padFor = (f) => {
    const a = f % 3 === 0 || f % 7 === 0;
    return (a ? 0x80000000 : 0) | (((((f * 37) % 255) - 127) & 255) << 8) | (((f % 11) - 5) & 255);
  };
  const size = core.oc_checkpoint_size();
  const ptr = core.oc_checkpoint_alloc();
  const machine = core.oc_new_arith();
  let resumed = 0;
  try {
    let checksum;
    const started = performance.now();
    for (let f = 0; f < frames; f++) {
      if (f === at) {
        core.oc_latch(machine, padFor(f));
        for (let i = 0; i < steps; i++) if (core.oc_step(machine)) throw Error('arith step failed');
        if (core.oc_write_checkpoint(machine, ptr)) throw Error('arith export failed');
        const view = new Uint8Array(core.memory.buffer, ptr, size);
        checksum = Array.from(view.subarray(size - 8), (b) => b.toString(16).padStart(2, '0')).join('');
      }
      if (core.oc_step_frame(machine, padFor(f), 1000) < 0) throw Error('arith frame faulted at ' + f);
    }
    const elapsed = performance.now() - started;
    const digest = hex(machine);
    resumed = core.oc_new_arith();
    if (core.oc_restore_checkpoint(resumed, ptr, size)) throw Error('arith restore failed');
    for (let f = at; f < frames; f++) {
      if (core.oc_step_frame(resumed, padFor(f), 1000) < 0) throw Error('arith resume faulted at ' + f);
    }
    return { digest, resumed: hex(resumed), checksum, elapsed };
  } finally {
    core.oc_checkpoint_free(ptr);
    if (resumed) core.oc_free(resumed);
    core.oc_free(machine);
  }
}

// Read the version 2 layout without asking the Wasm decoder. At this exact
// point pc is the NOP after J and next_pc is the loop head, not the next word.
export function checkWire(bytes, native) {
  const wire = Buffer.from(bytes);
  assert.equal(wire.length, 65860);
  assert.equal(wire.toString('ascii', 0, 4), 'OC64');
  assert.equal(wire.readUInt32BE(4), 2);
  assert.equal(wire.readBigUInt64BE(16), 0xffffffff80000460n);
  assert.equal(wire.readBigUInt64BE(24), 0xffffffff8000040cn);
  // HI and LO: the demo never multiplies.
  assert.equal(wire.readBigUInt64BE(296), 0n);
  assert.equal(wire.readBigUInt64BE(304), 0n);
  // Independent host arithmetic for all five RAM counters and the latched pad.
  let presses = 0,
    position = 0,
    hash = 0,
    pad = 0;
  const n = frames / 2;
  for (let f = 0; f < n; f++) {
    const pressed = !(f % 3) || !(f % 7);
    const stick = ((f * 37) % 255) - 127;
    pad = (pressed ? 2 ** 31 : 0) + (stick & 255) * 256 + (((f % 11) - 5) & 255);
    presses += Number(pressed);
    position += stick;
    hash = (Math.imul(hash, 33) ^ pad) >>> 0;
  }
  assert.equal(wire.readUInt32BE(312), pad);
  assert.equal(wire.readBigUInt64BE(32), BigInt(n * 24 + 3 * presses + 2));
  [n, presses, n * 3, position >>> 0, hash].forEach((value, i) =>
    assert.equal(wire.readUInt32BE(316 + 0x1000 + i * 4), value, 'RAM word ' + i),
  );
  assert.equal(wire.subarray(-8).toString('hex'), /slot checksum\s+([a-f0-9]{16})/.exec(native)?.[1]);
}

/** The arith run must match native: final digest, resumed digest and checkpoint bytes. */
export function checkArith(run, arith) {
  assert.equal(run.digest, arith.digest, 'arith digest differs from native');
  assert.equal(run.resumed, arith.digest, 'arith resume differs');
  assert.equal(run.checksum, arith.checksum, 'arith checkpoint bytes differ from native');
}

// The system-control diagnostic (COP0 timer, SYSCALL, overflow). Without
// `incoming`: runs every frame, single-steps `steps` calls into frame `at`
// (native picks a point inside a timer handler entered from a BNE delay slot,
// IP7 still pending), exports a version 3 checkpoint there, then resumes it in
// a second machine, rewinds to the middle and replays, and flips A on one
// frame. With `incoming` (bytes from another engine): rejects a damaged copy
// without changing state, restores, and runs the remaining frames.
export async function exerciseTimer({ binary, frames, at, steps, incoming }) {
  const bytes = Uint8Array.from(atob(binary), (c) => c.charCodeAt(0));
  const {
    instance: { exports: core },
  } = await WebAssembly.instantiate(bytes);
  const hex = (m) => BigInt.asUintN(64, core.oc_digest(m)).toString(16).padStart(16, '0');
  const padFor = (f, flip) => {
    const a = (f % 3 === 0 || f % 7 === 0) !== flip;
    return (a ? 0x80000000 : 0) | (((((f * 37) % 255) - 127) & 255) << 8) | (((f % 11) - 5) & 255);
  };
  const mid = frames / 2;
  const ptr = core.oc_checkpoint_alloc();
  const machines = [];
  const make = () => {
    const m = core.oc_new_timer();
    machines.push(m);
    return m;
  };
  let save = 0;
  try {
    const machine = make();
    const size = Number(core.oc_machine_checkpoint_size(machine));
    if (size > Number(core.oc_checkpoint_capacity())) throw Error('buffer too small');
    const view = () => new Uint8Array(core.memory.buffer, ptr, size);
    const run = (m, from, flip = -1) => {
      for (let f = from; f < frames; f++) {
        if (core.oc_step_frame(m, padFor(f, f === flip), 1000) < 0) throw Error('timer frame faulted at ' + f);
      }
      return hex(m);
    };
    if (incoming) {
      if (incoming.length !== size) throw Error('wrong checkpoint length');
      view().set(incoming);
      const clean = hex(machine);
      view()[351] ^= 1; // the COP0 delay flag, under the checksum
      if (core.oc_restore_checkpoint(machine, ptr, size) === 0 || hex(machine) !== clean) {
        throw Error('damaged transfer accepted or modified the machine');
      }
      view().set(incoming);
      if (core.oc_restore_checkpoint(machine, ptr, size)) throw Error('timer restore failed');
      return { digest: run(machine, at) };
    }
    const history = [];
    let outgoing, cop0;
    const started = performance.now();
    for (let f = 0; f < frames; f++) {
      if (f === mid) save = core.oc_snapshot(machine);
      if (f === at) {
        core.oc_latch(machine, padFor(f, false));
        for (let i = 0; i < steps; i++) if (core.oc_step(machine)) throw Error('timer step failed');
        if (core.oc_write_checkpoint(machine, ptr)) throw Error('timer export failed');
        outgoing = Array.from(view());
        cop0 = Object.fromEntries(
          [
            ['count', 9],
            ['compare', 11],
            ['status', 12],
            ['cause', 13],
            ['epc', 14],
          ].map(([k, r]) => [k, BigInt.asUintN(64, core.oc_cop0(machine, r)).toString(16)]),
        );
      }
      if (core.oc_step_frame(machine, padFor(f, false), 1000) < 0) throw Error('timer frame faulted at ' + f);
      history.push(hex(machine));
    }
    const elapsed = performance.now() - started;
    const digest = hex(machine);
    const resumedMachine = make();
    view().set(outgoing);
    if (core.oc_restore_checkpoint(resumedMachine, ptr, size)) throw Error('timer resume failed');
    const resumed = run(resumedMachine, at);
    if (core.oc_restore(machine, save)) throw Error('timer rewind failed');
    for (let f = mid; f < frames; f++) {
      if (core.oc_step_frame(machine, padFor(f, false), 1000) < 0) throw Error('timer replay faulted at ' + f);
      if (hex(machine) !== history[f]) throw Error('timer replay diverged at ' + f);
    }
    if (core.oc_restore(machine, save)) throw Error('timer rewind failed');
    const changed = run(machine, mid, mid);
    return { digest, resumed, changed, outgoing, cop0, elapsed };
  } finally {
    core.oc_checkpoint_free(ptr);
    if (save) core.oc_snapshot_free(save);
    machines.forEach((m) => core.oc_free(m));
  }
}

/** The timer run must match native, and its version 3 bytes must decode, without Wasm, to a mid-interrupt state. */
export function checkTimer(run, timer) {
  assert.equal(run.digest, timer.digest, 'timer digest differs from native');
  assert.equal(run.resumed, timer.digest, 'timer resume differs');
  assert.notEqual(run.changed, timer.digest, 'changed input did not diverge');
  const wire = Buffer.from(run.outgoing);
  assert.equal(wire.length, 65896);
  assert.equal(wire.toString('ascii', 0, 8), 'OC64\0\0\0\x03');
  assert.equal(wire.subarray(-8).toString('hex'), timer.checksum, 'timer checkpoint bytes differ from native');
  const pc = wire.readBigUInt64BE(16);
  assert.ok(pc >= 0xffffffff80000180n && pc < 0xffffffff80000400n, 'stopped inside the handler');
  const [count, compare, status, cause] = [316, 320, 324, 328].map((o) => wire.readUInt32BE(o));
  const epc = wire.readBigUInt64BE(332);
  assert.equal(status, 0x8003, 'IM7, IE and EXL');
  assert.equal(cause >>> 0, 0x80008000, 'BD and IP7 (still pending), ExcCode 0');
  // EPC names the branch whose delay slot was interrupted: a BNE in RAM.
  assert.equal(wire.readUInt32BE(352 + Number(epc & 0x1fffffffn)) >>> 26, 5, 'EPC is a BNE');
  // Count: 0xFFFFFF00 from the 6th instruction, one tick per even step after.
  const executed = wire.readBigUInt64BE(32);
  assert.equal(count, Number((0xffffff00n + executed / 2n - 3n) & 0xffffffffn), 'Count follows the step clock');
  assert.ok((count - compare) >>> 0 < 23, 'Count has just reached Compare');
  assert.deepEqual(run.cop0, {
    count: count.toString(16),
    compare: compare.toString(16),
    status: status.toString(16),
    cause: (cause >>> 0).toString(16),
    epc: epc.toString(16),
  });
}

// The MI/VI video diagnostic. Without `incoming`: runs every frame, checks that
// every frame after the first retires exactly one field of steps and keeps
// each picture's hash, single-steps `steps` calls into frame `at` (native
// stops inside the VI handler with the interrupt still pending) and exports a
// version 4 checkpoint there, resumes it in a second machine, rewinds and
// replays, and flips A on one frame. With `incoming` (bytes from another
// engine): rejects a damaged copy without changing state, restores, and runs
// the remaining frames. Returns the final picture's bytes for a host-side model check.
export async function exerciseVideo({ binary, frames, at, steps, incoming }) {
  const bytes = Uint8Array.from(atob(binary), (c) => c.charCodeAt(0));
  const {
    instance: { exports: core },
  } = await WebAssembly.instantiate(bytes);
  const hex = (v) => BigInt.asUintN(64, v).toString(16).padStart(16, '0');
  const state = (m) => hex(core.oc_digest(m)) + '/' + hex(core.oc_video_picture_hash(m));
  const padFor = (f, flip) => {
    const a = (f % 3 === 0 || f % 7 === 0) !== flip;
    return (a ? 0x80000000 : 0) | (((((f * 37) % 255) - 127) & 255) << 8) | (((f % 11) - 5) & 255);
  };
  const budget = 40000;
  const fieldSteps = 16640;
  const ptr = core.oc_checkpoint_alloc();
  const machines = [];
  const make = () => {
    const m = core.oc_new_video();
    machines.push(m);
    return m;
  };
  let save = 0;
  try {
    const machine = make();
    const size = Number(core.oc_machine_checkpoint_size(machine));
    if (size > Number(core.oc_checkpoint_capacity())) throw Error('buffer too small');
    const view = () => new Uint8Array(core.memory.buffer, ptr, size);
    const run = (m, from, flip = -1) => {
      for (let f = from; f < frames; f++) {
        if (core.oc_step_frame(m, padFor(f, f === flip), budget) < 0) throw Error('video frame faulted at ' + f);
      }
      return state(m);
    };
    if (incoming) {
      if (incoming.length !== size) throw Error('wrong checkpoint length');
      view().set(incoming);
      const clean = state(machine);
      view()[352 + 56 + 3] ^= 1; // MI_INTERRUPT's VI flag, under the checksum
      if (core.oc_restore_checkpoint(machine, ptr, size) === 0 || state(machine) !== clean) {
        throw Error('damaged transfer accepted or modified the machine');
      }
      view().set(incoming);
      if (core.oc_restore_checkpoint(machine, ptr, size)) throw Error('video restore failed');
      if (core.oc_video_picture(machine) !== 0) throw Error('a restored machine has no picture yet');
      return { state: run(machine, at) };
    }
    const history = [];
    let outgoing;
    const mid = frames / 2;
    const started = performance.now();
    for (let f = 0; f < frames; f++) {
      if (f === mid) save = core.oc_snapshot(machine);
      if (f === at) {
        core.oc_latch(machine, padFor(f, false));
        for (let i = 0; i < steps; i++) if (core.oc_step(machine)) throw Error('video step failed');
        if (core.oc_write_checkpoint(machine, ptr)) throw Error('video export failed');
        outgoing = Array.from(view());
      }
      const n = Number(core.oc_step_frame(machine, padFor(f, false), budget));
      if (n < 0) throw Error('video frame faulted at ' + f);
      if (f > at && n !== fieldSteps) throw Error(`frame ${f} retired ${n} steps, not one field`);
      if (core.oc_video_fields(machine) !== f + 1) throw Error('missed a scanout at ' + f);
      history.push(state(machine));
    }
    const elapsed = performance.now() - started;
    const width = core.oc_video_width(machine);
    const height = core.oc_video_height(machine);
    const picture = Array.from(new Uint8Array(core.memory.buffer, core.oc_video_picture(machine), width * height * 4));
    const final = state(machine);
    const resumedMachine = make();
    view().set(outgoing);
    if (core.oc_restore_checkpoint(resumedMachine, ptr, size)) throw Error('video resume failed');
    const resumed = run(resumedMachine, at);
    if (core.oc_restore(machine, save)) throw Error('video rewind failed');
    for (let f = mid; f < frames; f++) {
      if (core.oc_step_frame(machine, padFor(f, false), budget) < 0) throw Error('video replay faulted at ' + f);
      if (state(machine) !== history[f]) throw Error('video replay diverged at ' + f);
    }
    if (core.oc_restore(machine, save)) throw Error('video rewind failed');
    const changed = run(machine, mid, mid);
    return { state: final, resumed, changed, outgoing, width, height, picture, elapsed };
  } finally {
    core.oc_checkpoint_free(ptr);
    if (save) core.oc_snapshot_free(save);
    machines.forEach((m) => core.oc_free(m));
  }
}

/** The pattern model, written again here: frame `f`'s 128 x 96 RGBA picture for pad word `pad`. */
export function videoModel(f, pad) {
  const widen = (c) => ((c & 31) << 3) | ((c & 31) >> 2);
  const out = [];
  for (let oy = 0; oy < 96; oy++) {
    for (let ox = 0; ox < 128; ox++) {
      const [x, y] = [ox >> 2, oy >> 2];
      const r = (x + f + ((pad >>> 8) & 255)) & 31;
      const g = (y + (f >> 1)) & 31;
      const b = (x ^ y ^ (pad >>> 31 ? 31 : 0)) & 31;
      out.push(widen(r), widen(g), widen(b), 255);
    }
  }
  return out;
}

/** The video run must match native, and its version 4 bytes must decode, without Wasm, to a pending VI inside the handler. */
export function checkVideo(run, video) {
  const [digest, picture] = run.state.split('/');
  assert.equal(digest, video.digest, 'video digest differs from native');
  assert.equal(picture, video.picture, 'video picture differs from native');
  assert.equal(run.resumed, run.state, 'video resume differs');
  assert.notEqual(run.changed, run.state, 'changed input did not diverge');
  // The last frame's picture against an independent model.
  const last = frames - 1;
  const pad =
    (last % 3 === 0 || last % 7 === 0 ? 2 ** 31 : 0) +
    ((((last * 37) % 255) - 127) & 255) * 256 +
    (((last % 11) - 5) & 255);
  assert.deepEqual([run.width, run.height], [128, 96]);
  assert.deepEqual(run.picture, videoModel(last, pad), 'final picture differs from the model');
  const wire = Buffer.from(run.outgoing);
  assert.equal(wire.length, 65956);
  assert.equal(wire.toString('ascii', 0, 8), 'OC64\0\0\0\x04');
  assert.equal(wire.subarray(-8).toString('hex'), video.checksum, 'video checkpoint bytes differ from native');
  const pc = wire.readBigUInt64BE(16);
  assert.ok(pc > 0xffffffff80000180n && pc < 0xffffffff80000400n, 'stopped inside the handler');
  const [status, cause] = [324, 328].map((o) => wire.readUInt32BE(o));
  assert.equal(status, 0x403, 'IM2, IE and EXL');
  assert.equal(cause & 0xfc7c, 0x400, 'IP2 still up, nothing else, ExcCode 0 (interrupt)');
  const vi = (i) => wire.readUInt32BE(352 + 4 * i);
  assert.equal(vi(4), 208, 'V_CURRENT at the end of the window');
  assert.equal(vi(12), video.frame, 'one scanout per earlier frame');
  assert.equal(vi(13), 8, 'MI_MASK: VI');
  assert.equal(vi(14), 8, 'MI_INTERRUPT: VI pending');
  // RAM at 412: the handler has not counted this interrupt yet.
  assert.equal(wire.readUInt32BE(412 + 0x1000), video.frame - 1);
}
