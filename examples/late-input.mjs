// Same game, same inputs. Only their arrival times differ.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { openRustN64Machine, ZERO_INPUT } from '@longcouch/n64';
import { cartridgeImage } from '../sunset/cartridge.mjs';

const wasm = readFileSync(new URL(import.meta.resolve('@longcouch/n64/core.wasm')));
const rom = cartridgeImage(readFileSync(new URL('../sunset/out/four.elf', import.meta.url)));
const options = {
  wasm, rom, gameId: 'three-frames-late', contentId: 'sunset-four',
  activeSlots: [0, 1], delay: 2, rollbackMax: 12, rdpWorkers: 0,
};
// Keep the missing interval within the 12-tick rollback window.
const lag = Number(process.argv[2] ?? 3);
assert.ok(Number.isInteger(lag) && lag >= 0 && lag <= 12, 'Pass a delay of 0–12 ticks');
const ticks = Math.max(20, 10 + lag + 4);
const reference = await openRustN64Machine(options);
const guest = await openRustN64Machine({ ...options, rdpWorkers: 2 });
const pending = [];
try {
  for (let frame = 0; frame < ticks; frame++) {
    const local = { ...ZERO_INPUT, buttons: Number(frame === 1 || frame >= 8) };
    const remote = { ...ZERO_INPUT, buttons: 1, lx: frame < 10 ? -50 : 60 };
    const expected = reference.step({ pads: { 0: local, 1: remote } });
    pending.push({ slot: 1, frame, pad: remote });
    // The guest misses the turn on frame 10. Release the backlog after the selected delay.
    const late = frame >= 10 && frame < 10 + lag;
    const actual = guest.step({ pads: { 0: local }, arrivals: late ? [] : pending.splice(0) });
    if (late && frame >= 12) assert.equal(actual.confirmed, false);
    if (!late) {
      assert.equal(actual.confirmed, true);
      assert.equal(actual.checkpointHash, expected.checkpointHash);
    }
  }
  const { rollbacks, replayFrames, failedRollbacks, rdpWorkers } = guest.diagnostics();
  assert.equal(rollbacks, Number(lag > options.delay));
  assert.equal(replayFrames, Math.max(0, lag - options.delay));
  assert.equal(failedRollbacks, 0);
  assert.equal(rdpWorkers, 2);
  const ram = guest.memory('rdram').readBytes();
  assert.equal(ram.length, 4 * 1024 * 1024);
  assert.deepEqual(ram, reference.memory('rdram').readBytes());
  assert.equal(guest.memory('rdram').read32(0x8000f900), 1); // the race actually started
  console.log('%d ticks, %d late inputs, %d rollback(s), %d replayed tick(s). All %d bytes of RAM agree.', ticks, lag, rollbacks, replayFrames, ram.length);
} finally {
  guest.close();
  reference.close();
}
