import assert from 'node:assert/strict';

export const ticks = 240, warmup = 36, stride = 256 + 160 * 120 * 2;

export function verify(bytes, reference) {
  assert.equal(bytes.length, ticks * stride, 'incomplete output');
  if (reference && !reference.equals(bytes)) {
    const i = reference.findIndex((value, offset) => bytes[offset] !== value);
    throw Error(`tick ${1 + Math.floor(i / stride)}, ${i % stride < 256 ? 'driver' : 'picture'} mismatch at byte ${i % stride}`);
  }
  // An idle screen or four disconnected controllers cannot win this test.
  for (let t = 0; t < ticks; t++) {
    for (let seat = 0; seat < 4; seat++) {
      const base = t * stride + seat * 64;
      const steer = (Math.floor(t / 12) + seat) % 2 ? -64 : 64;
      const last = t ? bytes.readInt32LE(base - stride + 12) : 0;
      assert.equal(bytes.readInt32LE(base), 1, 'race not running');
      assert.equal(bytes.readInt32LE(base + 40), t + 1, 'lost or duplicated tick');
      assert.equal(bytes.readInt32LE(base + 12), last + steer, 'steering');
      assert.equal(bytes.readInt32LE(base + 36), (t + seat * 7) % 30 < 15 ? 7 : 3, 'boost');
    }
  }
}

export function stats(ms) {
  assert(ms.length && ms.every(n => Number.isFinite(n) && n > 0), 'missing or invalid timing');
  const sorted = ms.toSorted((a, b) => a - b);
  const percentile = q => +sorted[Math.ceil(q * ms.length) - 1].toFixed(5);
  return { samples: ms.length, p50: percentile(.50), p95: percentile(.95), over16ms67: ms.filter(n => n > 1000 / 60).length };
}

export function measurements(stdout, rollback) {
  const rows = stdout.trim().split('\n').map(line => line.split(' ').map(Number));
  assert.equal(rows.length, ticks);
  const step = [], save = [], restore = [], recovery = [];
  for (let t = warmup; t < ticks; t++) {
    const [elapsed, snap, rewind] = rows[t];
    assert(rows[t].length === 3 && rows[t].every(Number.isSafeInteger) && elapsed > 0);
    const correction = rollback && t % 12 === 0;
    assert(correction ? rewind > 0 : rewind === 0);
    assert(rollback && !correction ? snap > 0 : snap === 0);
    step.push(elapsed / 1e6);
    if (snap) save.push(snap / 1e6);
    if (correction) {
      restore.push(rewind / 1e6);
      // Sum the timed intervals. Exclude instrumentation between replay ticks.
      recovery.push(rows.slice(t, t + 4).reduce((sum, [e, s]) => sum + e + s, rewind) / 1e6);
    }
  }
  return rollback ? { save, restore, recovery } : { step };
}
