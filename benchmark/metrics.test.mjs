import test from 'node:test';
import assert from 'node:assert/strict';
import { measurements, stats, stride, ticks, verify, warmup } from './metrics.mjs';

test('nearest-rank percentiles include stalls and reject empty or invalid samples', () => {
  const values = Array.from({ length: 20 }, (_, i) => 20 - i);
  assert.deepEqual(stats(values), { samples: 20, p50: 10, p95: 19, over16ms67: 4 });
  assert.throws(() => stats([]));
  assert.throws(() => stats([NaN]));
});

test('recovery includes one restore, three saves and four steps after warmup', () => {
  const log = Array.from({ length: ticks }, (_, t) => t % 12 ? '1000000 500000 0' : '1000000 0 250000').join('\n');
  const samples = measurements(log, true);
  assert.deepEqual(samples.recovery, Array((ticks - warmup) / 12).fill(5.75));
  assert.equal(samples.save.length, samples.recovery.length * 11);
  assert.throws(() => measurements(log, false));
  assert.throws(() => measurements(log.slice(log.indexOf('\n')), true));
  assert.throws(() => measurements(log.replaceAll('250000', '0'), true));
});

test('reject a truncated trace, idle drivers and even one changed pixel', () => {
  const trace = Buffer.alloc(ticks * stride);
  assert.throws(() => verify(trace.subarray(1)), /incomplete/);
  assert.throws(() => verify(trace), /race not running/);
  for (let t = 0; t < ticks; t++) {
    for (let i = 0; i < 4; i++) {
      const pos = t * stride + i * 64;
      trace.writeInt32LE(1, pos);
      trace.writeInt32LE((12 - Math.abs(12 - (t + 1) % 24)) * (i % 2 ? -64 : 64), pos + 12);
      trace.writeInt32LE((t + i * 7) % 30 < 15 ? 7 : 3, pos + 36);
      trace.writeInt32LE(t + 1, pos + 40);
    }
  }
  verify(trace);
  const changed = Buffer.from(trace);
  changed[2 * stride - 1] = 1;
  assert.throws(() => verify(changed, trace), /tick 2, picture mismatch/);
  changed[64 + 12] = 0;
  assert.throws(() => verify(changed), /steering/);
});
