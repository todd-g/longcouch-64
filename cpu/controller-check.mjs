// Compare each native state/picture pair, including the frame in which the
// SI read is still in flight. Native bytes stay in memory on this host.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';

export function controllerReference(frames, float = false) {
  const wire = execFileSync(
    'cargo',
    [
      'run',
      '--offline',
      '--locked',
      '--release',
      '--example',
      'controller',
      '--',
      float ? '--wire-fp' : '--wire',
      String(frames),
    ],
    { cwd: import.meta.dirname },
  );
  assert.equal(wire.length, frames * 16 + (float ? 66172 : 66044));
  const history = Array.from({ length: frames }, (_, f) => wire.subarray(f * 16, (f + 1) * 16).toString('hex'));
  const saved = wire.subarray(frames * 16);
  assert.equal(saved.readUInt32BE(4), float ? 6 : 5);
  assert.equal(saved.readUInt32BE(416), float ? 0 : 19);
  return { history, saved };
}

// Serialized by Playwright. No imports, test host state or wall clocks.
export async function exerciseController({ binary, frames, incoming, float = false }) {
  const {
    instance: { exports: c },
  } = await WebAssembly.instantiate(Uint8Array.from(atob(binary), (x) => x.charCodeAt(0)));
  const m = float ? c.oc_new_float() : c.oc_new_controller();
  const ptr = c.oc_checkpoint_alloc();
  const size = c.oc_machine_checkpoint_size(m);
  const hex = (x) => BigInt.asUintN(64, x).toString(16).padStart(16, '0');
  const check = (ok, why, f) => {
    if (!ok) throw Error('SI frame ' + f + ' ' + why);
  };
  const row = (f) =>
    [0, 1, 2, 3].map(
      (i) =>
        (((((f * 37 + i * 73) & 63) | ((Math.floor(f / 4) + i) % 3 === 1 ? 32768 : 0)) << 16) |
          (((5 * f + 19 * i) & 255) << 8) |
          ((13 * f + 47 * i + 3) & 255)) >>>
        0,
    );
  const at = Math.floor(frames / 2);
  const view = () => new Uint8Array(c.memory.buffer, ptr, size);
  const peek = (addr) => c.oc_peek(m, addr) >>> 0;
  // Binary64 holds the exact product of two normal binary32 significands.
  // Let JS round once on store to binary32, independently of Rust's integers.
  const bits = new DataView(new ArrayBuffer(4));
  const product = (pad) => {
    bits.setUint32(0, (pad & 0x807fffff) | 0x3f800000);
    const x = bits.getFloat32(0);
    bits.setUint32(0, 0x3f9e0652);
    bits.setFloat32(0, x * bits.getFloat32(0));
    return bits.getUint32(0);
  };
  const irq = 0x80001010;
  const history = [];
  let outgoing;
  try {
    check(size === (float ? 66172 : 66044) && c.oc_checkpoint_capacity() >= size, 'wire size', at);
    function transfer() {
      if (incoming) {
        check(incoming.length === size, 'transfer length', at);
        view().set(incoming);
        const clean = c.oc_digest(m);
        view()[float ? 516 : 419] ^= 1;
        check(
          c.oc_restore_checkpoint(m, ptr, size) !== 0 && c.oc_digest(m) === clean,
          'corrupt checkpoint accepted',
          at,
        );
        view().set(incoming);
        check(c.oc_restore_checkpoint(m, ptr, size) === 0, 'restore', at);
        check(!c.oc_video_picture(m), 'stale picture', at);
      } else {
        const step = () => check(!c.oc_step(m), 'instruction', at);
        if (float) {
          const word = row(at)[at % 4];
          check(peek(0x8000118c) !== word, 'repeated marker', at);
          for (let n = 0; n < 512 && peek(0x8000118c) !== word; n++) step();
        } else {
          for (let n = 0; n < 256; n++) {
            if (c.oc_device_peek(m, 0x04800018) === 1n && c.oc_device_peek(m, 0x04800000) === 0x1140n) break;
            step();
          }
          for (let i = 0; i < 13; i++) step();
        }
        check(!c.oc_write_checkpoint(m, ptr), 'write', at);
        outgoing = Array.from(view());
      }
      if (float) {
        const word = row(at)[at % 4],
          expected = product(word);
        check(peek(0x8000118c) === word && peek(0x80001188) !== expected, 'wrong store boundary', at);
        check(new DataView(c.memory.buffer, ptr, size).getUint32(516) === expected, 'incorrect saved F4', at);
        check(!c.oc_step(m) && peek(0x80001188) === expected, 'SWC1 after restore', at);
        return;
      }
      check(c.oc_device_peek(m, 0x04800018) === 1n, 'not busy', at);
      const expected = row(at);
      // Changing every port after the request must leave this reply intact.
      check(c.oc_latch_four(m, ...row(at + 1)) === 0, 'replace latch', at);
      for (let i = 0; i < 19; i++) {
        check(peek(0x80001144) === row(at - 1)[0], 'early RAM visibility', at);
        check(c.oc_step(m) === 0, 'transfer step', at);
      }
      check(c.oc_device_peek(m, 0x04800018) === 0x1000n, 'completion interrupt', at);
      check(c.oc_device_peek(m, 0x04300008) === 2n, 'wrong MI source', at);
      for (let i = 0; i < 4; i++) check(peek(0x80001144 + 8 * i) === expected[i], 'torn reply', at);
      check(c.oc_latch_four(m, ...expected) === 0, 'restore latch', at);
    }
    const tick = (f, pads) => {
      const steps = c.oc_step_frame(m, pads[0], 40000);
      check(steps > 0n && (!f || f === at || steps === 16640n), 'clock', f);
      check(peek(irq) === 2 * (f + 1), 'interrupt count', f);
      for (let i = 0; i < 4; i++) check(peek(0x80001144 + 8 * i) === pads[i], 'wrong port ' + i, f);
      check(peek(0x80001008) === pads[f % 4], 'wrong display input', f);
      if (float) check(peek(0x80001188) === product(pads[f % 4]), 'MUL.S', f);
      return hex(c.oc_digest(m)) + hex(c.oc_video_picture_hash(m));
    };
    for (let f = incoming ? at : 0; f < frames; f++) {
      const pads = row(f);
      if (!incoming || f !== at) check(!c.oc_latch_four(m, ...pads), 'latch', f);
      if (f === at) transfer();
      history.push(tick(f, pads));
    }
    if (!incoming) {
      // Restore the same transfer, re-run every tick, then alter one A
      // press on each port in isolation at its next turn on screen.
      const rewind = () => {
        view().set(outgoing);
        check(!c.oc_restore_checkpoint(m, ptr, size), 'rewind', at);
      };
      rewind();
      for (let f = at; f < frames; f++) {
        const pads = row(f);
        if (f !== at) c.oc_latch_four(m, ...pads);
        check(tick(f, pads) === history[f], 'replay', f);
      }
      for (let i = 0; i < 4; i++) {
        rewind();
        for (let f = at; f <= at + 4; f++) {
          const pads = row(f);
          const changed = f > at && f % 4 === i;
          if (changed) pads[i] = (pads[i] ^ 0x80000000) >>> 0;
          if (f !== at) c.oc_latch_four(m, ...pads);
          const state = tick(f, pads);
          if (changed) {
            check(
              state.slice(0, 16) !== history[f].slice(0, 16) && state.slice(16) !== history[f].slice(16),
              'insensitive to port ' + i,
              f,
            );
            break;
          }
          check(state === history[f], 'premature divergence', f);
        }
      }
    }
    return { history, outgoing };
  } finally {
    c.oc_checkpoint_free(ptr);
    c.oc_free(m);
  }
}

export function checkController(run, reference, from = 0) {
  assert.equal(run.history.length, reference.history.length - from);
  run.history.forEach((pair, i) =>
    assert.equal(pair, reference.history[i + from], 'SI state / picture at ' + (i + from)),
  );
  if (!from) assert.ok(reference.saved.equals(Buffer.from(run.outgoing)), 'SI byte-for-byte transfer');
}
