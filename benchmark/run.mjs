import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { cpus, release, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { measurements, stats, ticks, verify, warmup } from './metrics.mjs';

if (process.arch !== 'arm64' && process.arch !== 'x64') throw Error('Use a little-endian ARM64 or x86-64 host');
const cache = join(import.meta.dirname, '.cache');
const digest = data => createHash('sha256').update(data).digest('hex');
const lib = 'mupen/projects/unix/libmupen64plus' + (process.platform === 'darwin' ? '.dylib' : '.so.2.0.0');
const executables = { lc64: 'lc64/target/release/examples/measure', mupen: 'measure-mupen', gopher: 'gopher/target/release/measure' };
const build = JSON.parse(readFileSync(join(cache, 'build.json'), 'utf8'));
for (const [file, hash] of Object.entries(build.artifacts)) {
  if (digest(readFileSync(join(cache, file))) !== hash) throw Error('Rebuild with npm run bench. Changed artifact ' + file);
}
const report = {
  environment: { os: process.platform, arch: process.arch, release: release(), cpu: cpus()[0].model,
    ...build.tools, node: process.version },
  revision: build.revision,
  guestSha256: digest(readFileSync(join(cache, 'race.bin'))),
  ticks, warmup, unit: 'ms', runs: [], summary: {},
};
const trials = ['lc64', 'mupen', 'gopher', 'lc64-rollback', 'gopher-rollback'];
const dir = mkdtempSync(join(tmpdir(), 'lc64-bench-'));
let reference;
try {
  // Five rotations let every configuration occupy every position once.
  for (let round = 0; round < trials.length; round++) {
    for (const name of [...trials.slice(round), ...trials.slice(0, round)]) {
      const [engine, mode = 'forward'] = name.split('-');
      const out = join(dir, 'frames');
      rmSync(out, { force: true });
      const args = engine === 'mupen' ? [join(cache, lib), 'race.bin', dir, join(cache, 'mupen/data')]
        : ['race.bin', out, String(ticks), mode];
      const stdout = execFileSync(join(cache, executables[engine]), args, {
        cwd: cache, encoding: 'utf8', timeout: 30000, killSignal: 'SIGKILL',
        env: { ...process.env, HOME: dir, XDG_CONFIG_HOME: dir, XDG_DATA_HOME: dir, LC_OUTPUT: out, LC_TICKS: String(ticks) },
      });
      const bytes = readFileSync(out);
      verify(bytes, reference);
      reference ??= bytes;
      const ms = measurements(stdout, mode === 'rollback');
      report.runs.push({ round: round + 1, name, ms });
      console.log(`Round ${round + 1} · ${name} · all ${ticks} frames matched`);
    }
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}
report.outputSha256 = digest(reference);
for (const name of trials) {
  const runs = report.runs.filter(r => r.name === name);
  report.summary[name] = Object.fromEntries(Object.keys(runs[0].ms).map(key =>
    [key, stats(runs.flatMap(run => run.ms[key]))]));
}
console.dir(report.summary, { depth: null });
const path = resolve(process.argv[2] ?? join(cache, 'native.json'));
// Keep each sample series on one line for reviewable result diffs.
const json = JSON.stringify(report, null, 2).replace(/\[[\d.,\s]+\]/g, series => JSON.stringify(JSON.parse(series)));
writeFileSync(path, json + '\n');
console.log(path);
