// Pure Node.js Wasm size, section/function breakdown, cold compile time,
// and execution throughput benchmark (no Chrome, no Playwright).
//
// Usage:
//   node benchmark/wasm-size.mjs [path/to/core.wasm] [--sections-only] [--compile-runs N]
//   node benchmark/wasm-size.mjs --compare <base.wasm> <cand.wasm> [--rounds N] [--compile-runs N]

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { brotliCompressSync, constants as zlibConstants, gzipSync } from 'node:zlib';

const SECTION_NAMES = [
  'Custom', 'Type', 'Import', 'Function', 'Table', 'Memory',
  'Global', 'Export', 'Start', 'Element', 'Code', 'Data', 'DataCount',
];

function readUleb128(buf, pos, limit = buf.length) {
  let result = 0;
  let shift = 0;
  while (true) {
    assert.ok(pos < limit, `truncated LEB128 at byte ${pos} (limit ${limit})`);
    const byte = buf[pos++];
    assert.ok(shift <= 28 && (shift < 28 || (byte & 0xf0) === 0), `overlong or overflowing u32 LEB128 at byte ${pos - 1}`);
    result += (byte & 0x7f) * 2 ** shift;
    if ((byte & 0x80) === 0) return [result, pos];
    shift += 7;
  }
}

function readSleb128(buf, pos, limit = buf.length) {
  let result = 0;
  let shift = 0;
  while (true) {
    assert.ok(pos < limit, `truncated s32 LEB128 at byte ${pos} (limit ${limit})`);
    const byte = buf[pos++];
    if (shift === 28) {
      const signBits = byte & 0x78;
      assert.ok((byte & 0x80) === 0 && (signBits === 0 || signBits === 0x78), `overlong or overflowing s32 LEB128 at byte ${pos - 1}`);
      result |= (byte & 0x0f) << 28;
      return [result >>> 0, pos];
    }
    result |= (byte & 0x7f) << shift;
    shift += 7;
    if ((byte & 0x80) === 0) {
      if (shift < 32 && (byte & 0x40) !== 0) result |= (~0) << shift;
      return [result >>> 0, pos];
    }
  }
}

function readStr(buf, pos, limit = buf.length) {
  const [len, next] = readUleb128(buf, pos, limit);
  assert.ok(next + len <= limit, `truncated string at byte ${pos} (need ${next + len}, limit ${limit})`);
  return [buf.subarray(next, next + len).toString('utf8'), next + len];
}

export function parseWasm(buf) {
  assert.ok(buf.length >= 8, 'wasm binary too short');
  assert.equal(buf.subarray(0, 4).toString('binary'), '\0asm', 'not a wasm binary');
  let pos = 8;
  const sections = [];
  let importFuncCount = 0;
  const exportsByFunc = new Map();
  const namesByFunc = new Map();
  const funcBodies = [];
  const dataSegments = [];

  while (pos < buf.length) {
    const start = pos;
    const id = buf[pos++];
    const [payloadSize, payloadStart] = readUleb128(buf, pos, buf.length);
    const payloadEnd = payloadStart + payloadSize;
    assert.ok(payloadEnd <= buf.length, `truncated section id=${id} at byte ${start}`);
    const totalSize = payloadEnd - start;
    const entry = {
      id,
      name: SECTION_NAMES[id] ?? `Unknown(${id})`,
      customName: null,
      payloadSize,
      totalSize,
      count: null,
    };

    if (id === 0) {
      const [cname, afterName] = readStr(buf, payloadStart, payloadEnd);
      entry.customName = cname;
      if (cname === 'name') {
        let p = afterName;
        while (p < payloadEnd) {
          const subId = buf[p++];
          const [subLen, subStart] = readUleb128(buf, p, payloadEnd);
          const subEnd = subStart + subLen;
          assert.ok(subEnd <= payloadEnd, `truncated name subsection id=${subId}`);
          if (subId === 1) {
            let fp = subStart;
            const [cnt, fp2] = readUleb128(buf, fp, subEnd);
            fp = fp2;
            for (let i = 0; i < cnt; i++) {
              assert.ok(fp < subEnd, 'truncated function name entry');
              const [idx, fp3] = readUleb128(buf, fp, subEnd);
              const [fname, fp4] = readStr(buf, fp3, subEnd);
              namesByFunc.set(idx, fname);
              fp = fp4;
            }
          }
          p = subEnd;
        }
      }
    } else if (id === 2) {
      let p = payloadStart;
      const [cnt, p2] = readUleb128(buf, p, payloadEnd);
      entry.count = cnt;
      p = p2;
      for (let i = 0; i < cnt; i++) {
        assert.ok(p < payloadEnd, 'truncated import entry');
        [, p] = readStr(buf, p, payloadEnd);
        [, p] = readStr(buf, p, payloadEnd);
        assert.ok(p < payloadEnd, 'truncated import kind');
        const kind = buf[p++];
        if (kind === 0) {
          importFuncCount++;
          [, p] = readUleb128(buf, p, payloadEnd);
        } else if (kind === 1) {
          assert.ok(p + 2 <= payloadEnd, 'truncated table import');
          p++; // elemtype
          const flags = buf[p++];
          [, p] = readUleb128(buf, p, payloadEnd);
          if (flags & 1) [, p] = readUleb128(buf, p, payloadEnd);
        } else if (kind === 2) {
          assert.ok(p < payloadEnd, 'truncated memory import');
          const flags = buf[p++];
          [, p] = readUleb128(buf, p, payloadEnd);
          if (flags & 1) [, p] = readUleb128(buf, p, payloadEnd);
        } else if (kind === 3) {
          assert.ok(p + 2 <= payloadEnd, 'truncated global import');
          p += 2;
        } else {
          throw Error(`Unknown import kind ${kind}`);
        }
      }
    } else if (id === 7) {
      let p = payloadStart;
      const [cnt, p2] = readUleb128(buf, p, payloadEnd);
      entry.count = cnt;
      p = p2;
      for (let i = 0; i < cnt; i++) {
        assert.ok(p < payloadEnd, 'truncated export entry');
        const [ename, p3] = readStr(buf, p, payloadEnd);
        assert.ok(p3 < payloadEnd, 'truncated export kind');
        const kind = buf[p3];
        const [idx, p4] = readUleb128(buf, p3 + 1, payloadEnd);
        if (kind === 0) exportsByFunc.set(idx, ename);
        p = p4;
      }
    } else if (id === 10) {
      let p = payloadStart;
      const [cnt, p2] = readUleb128(buf, p, payloadEnd);
      entry.count = cnt;
      p = p2;
      for (let i = 0; i < cnt; i++) {
        assert.ok(p < payloadEnd, 'truncated code body entry');
        const [bodyLen, bodyStart] = readUleb128(buf, p, payloadEnd);
        assert.ok(bodyStart + bodyLen <= payloadEnd, `truncated function body #${importFuncCount + i}`);
        funcBodies.push({ index: importFuncCount + i, size: bodyLen });
        p = bodyStart + bodyLen;
      }
      assert.equal(p, payloadEnd, 'trailing bytes in Code section');
    } else if (id === 11) {
      let p = payloadStart;
      const [cnt, p2] = readUleb128(buf, p, payloadEnd);
      entry.count = cnt;
      p = p2;
      for (let i = 0; i < cnt; i++) {
        assert.ok(p < payloadEnd, 'truncated data segment entry');
        const [flags, p3] = readUleb128(buf, p, payloadEnd);
        p = p3;
        let offset = null;
        if (flags === 0 || flags === 2) {
          if (flags === 2) [, p] = readUleb128(buf, p, payloadEnd);
          assert.ok(p < payloadEnd, 'truncated data init expr');
          if (buf[p] === 0x41) {
            const [v, p4] = readSleb128(buf, p + 1, payloadEnd);
            offset = v;
            p = p4;
          }
          while (p < payloadEnd && buf[p] !== 0x0b) p++;
          assert.ok(p < payloadEnd, 'unterminated data init expr');
          p++; // skip 0x0b
        }
        const [segLen, segStart] = readUleb128(buf, p, payloadEnd);
        assert.ok(segStart + segLen <= payloadEnd, `truncated data segment #${i}`);
        const segBytes = buf.subarray(segStart, segStart + segLen);
        let printable = 0;
        for (let b = 0; b < Math.min(segBytes.length, 4096); b++) {
          const c = segBytes[b];
          if ((c >= 32 && c <= 126) || c === 10 || c === 9) printable++;
        }
        const preview = segBytes
          .subarray(0, 80)
          .toString('utf8')
          .replace(/[^\x20-\x7e]+/g, ' ')
          .trim();
        dataSegments.push({
          index: i,
          flags,
          offset,
          size: segLen,
          printableRatio: segBytes.length ? printable / Math.min(segBytes.length, 4096) : 0,
          preview,
        });
        p = segStart + segLen;
      }
      assert.equal(p, payloadEnd, 'trailing bytes in Data section');
    } else if (id !== 8 && id !== 12 && payloadSize > 0) {
      const [cnt] = readUleb128(buf, payloadStart, payloadEnd);
      entry.count = cnt;
    }

    sections.push(entry);
    pos = payloadEnd;
  }
  assert.equal(pos, buf.length, 'trailing bytes after Wasm sections');

  for (const f of funcBodies) {
    f.name = namesByFunc.get(f.index) ?? exportsByFunc.get(f.index) ?? `func[${f.index}]`;
  }
  funcBodies.sort((a, b) => b.size - a.size);
  dataSegments.sort((a, b) => b.size - a.size);

  return { sections, funcBodies, dataSegments };
}

function measureSizes(wasmPath) {
  const buf = readFileSync(wasmPath);
  const gzip = gzipSync(buf, { level: 9 }).length;
  const brotli = brotliCompressSync(buf, {
    params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 },
  }).length;
  const parsed = parseWasm(buf);
  return { raw: buf.length, gzip, brotli, ...parsed };
}

function measureColdCompileOnce(wasmPath, extraFlags = []) {
  const script = `
    const fs = require('node:fs');
    const bytes = fs.readFileSync(${JSON.stringify(wasmPath)});
    const t0 = performance.now();
    const m = new WebAssembly.Module(bytes);
    const t1 = performance.now();
    if (WebAssembly.Module.imports(m).length !== 0) process.exit(2);
    console.log((t1 - t0).toFixed(4));
  `;
  const out = execFileSync(process.execPath, [...extraFlags, '-e', script], { encoding: 'utf8' });
  return Number(out.trim());
}

function percentile(arr, q) {
  const s = arr.toSorted((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))];
}

function median(arr) {
  const s = arr.toSorted((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function measureWasmCheckBench(wasmPath) {
  const script = `
    import { readFileSync } from 'node:fs';
    import assert from 'node:assert/strict';
    const bytes = readFileSync(${JSON.stringify(wasmPath)});
    const { instance } = await WebAssembly.instantiate(bytes);
    const core = instance.exports;
    const results = {};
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
        if (n <= 0n) throw Error(name + ' halted at ' + f);
        return n;
      };
      for (let f = 0; f < (scanout ? 200 : 2_000); f++) advance(f);
      const start = performance.now();
      for (let f = 0; f < count; f++) steps += advance(f);
      const seconds = (performance.now() - start) / 1000;
      const digest = BigInt.asUintN(64, core.oc_digest(m)).toString(16).padStart(16, '0');
      results[name] = {
        mips: +(Number(steps) / seconds / 1e6).toFixed(2),
        fps: +(count / seconds).toFixed(0),
        digest,
      };
      core.oc_free(m);
    }
    const m = core.oc_new_arith();
    const ptr = core.oc_checkpoint_alloc();
    const size = core.oc_checkpoint_size();
    const n = 500;
    let start = performance.now();
    for (let i = 0; i < n; i++) core.oc_write_checkpoint(m, ptr);
    const writeUs = ((performance.now() - start) / n) * 1000;
    start = performance.now();
    for (let i = 0; i < n; i++) assert.equal(core.oc_restore_checkpoint(m, ptr, size), 0);
    const restoreUs = ((performance.now() - start) / n) * 1000;
    core.oc_checkpoint_free(ptr);
    core.oc_free(m);
    results.checkpoint = { writeUs: +writeUs.toFixed(1), restoreUs: +restoreUs.toFixed(1) };
    console.log(JSON.stringify(results));
  `;
  const out = execFileSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8' });
  return JSON.parse(out.trim());
}

function measureFourElfBench(wasmPath) {
  const script = `
    import assert from 'node:assert/strict';
    import { createHash } from 'node:crypto';
    import { readFileSync } from 'node:fs';
    import { openRustN64Machine } from '@longcouch/n64';
    import { cartridgeImage } from './sunset/cartridge.mjs';

    const wasm = readFileSync(${JSON.stringify(wasmPath)});
    const rom = cartridgeImage(readFileSync('./sunset/out/four.elf'));
    const slots = [0, 1, 2, 3];
    const ticks = 240, warmup = 36;
    const input = (slot, t) => ({
      buttons: Number((t + 7 * slot) % 30 < 15),
      lx: (Math.floor(t / 12) + slot) % 2 ? -64 : 64,
      ly: 0, cx: 0, cy: 0,
    });

    async function run(late) {
      const m = await openRustN64Machine({
        wasm, rom, gameId: 'bench-four', contentId: 'sunset-four',
        activeSlots: slots, localSlot: 0, delay: 2, rollbackMax: 12, rdpWorkers: 0,
      });
      const pending = [];
      const steady = [];
      const recovery = [];
      let prevRollbacks = 0;
      let lastCheckpointHash = null;
      try {
        for (let t = 0; t < ticks; t++) {
          const event = Math.floor((t - 12) / 24);
          const delayed = late && event >= 0 && (t - 12) % 24 < 6 ? 1 : -1;
          const arrivals = [];
          for (const slot of [1, 2, 3]) {
            const row = { slot, frame: t, pad: input(slot, t) };
            if (slot === delayed) pending.push(row);
            else arrivals.push(row);
          }
          if (delayed === -1) arrivals.unshift(...pending.splice(0));
          const t0 = performance.now();
          const res = m.step({ pads: { 0: input(0, t) }, arrivals });
          const dt = performance.now() - t0;
          const info = m.diagnostics();
          assert.equal(res.frame, t + 1);
          assert.equal(info.failedRollbacks, 0);
          lastCheckpointHash = res.checkpointHash;
          if (t >= warmup) {
            if (info.rollbacks > prevRollbacks) recovery.push(dt);
            else steady.push(dt);
          }
          prevRollbacks = info.rollbacks;
        }
        const ram = m.memory('rdram').readBytes();
        const sha = createHash('sha256').update(ram).digest('hex');
        const info = m.diagnostics();
        return {
          steady,
          recovery,
          sha,
          checkpointHash: lastCheckpointHash,
          rollbacks: info.rollbacks,
          replayFrames: info.replayFrames,
        };
      } finally {
        m.close();
      }
    }

    const ctrl = await run(false);
    const late = await run(true);
    assert.equal(late.sha, ctrl.sha, 'four.elf rollback RAM diverged from control');
    assert.equal(late.checkpointHash, ctrl.checkpointHash, 'four.elf rollback checkpoint hash diverged from control');
    const p = (a, q) => { const s = a.toSorted((x, y) => x - y); return +s[Math.ceil(q * s.length) - 1].toFixed(3); };
    console.log(JSON.stringify({
      ramSha: ctrl.sha,
      checkpointHash: ctrl.checkpointHash,
      rollbacks: late.rollbacks,
      replayFrames: late.replayFrames,
      steadyP50: p(ctrl.steady, 0.5),
      steadyP95: p(ctrl.steady, 0.95),
      lateSteadyP50: p(late.steady, 0.5),
      lateSteadyP95: p(late.steady, 0.95),
      recoveryP50: p(late.recovery, 0.5),
      recoveryP95: p(late.recovery, 0.95),
    }));
  `;
  const out = execFileSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8' });
  return JSON.parse(out.trim());
}

function formatBytes(n) {
  return `${n.toLocaleString('en-US')} B (${(n / 1024).toFixed(1)} KiB)`;
}

function pct(before, after) {
  const diff = after - before;
  const p = (diff / before) * 100;
  return `${diff >= 0 ? '+' : ''}${p.toFixed(2)}%`;
}

function printReport(label, info) {
  console.log(`\n=== ${label} ===`);
  console.log(`Raw:    ${formatBytes(info.raw)}`);
  console.log(`Gzip-9: ${formatBytes(info.gzip)}`);
  console.log(`Brotli: ${formatBytes(info.brotli)}`);
  console.log('\nSections:');
  for (const s of info.sections) {
    const cname = s.customName ? ` "${s.customName}"` : '';
    const cnt = s.count !== null ? ` (${s.count} entries)` : '';
    console.log(`  ${(s.name + cname).padEnd(28)} ${String(s.totalSize).padStart(10)} B  ${((s.totalSize / info.raw) * 100).toFixed(1).padStart(5)}%${cnt}`);
  }
  console.log(`\nTop 20 largest functions (of ${info.funcBodies.length}):`);
  for (const f of info.funcBodies.slice(0, 20)) {
    console.log(`  ${String(f.size).padStart(8)} B  #${String(f.index).padEnd(5)} ${f.name.slice(0, 90)}`);
  }
  console.log(`\nData segments (${info.dataSegments.length}):`);
  for (const d of info.dataSegments.slice(0, 10)) {
    console.log(`  ${String(d.size).padStart(8)} B  off=${d.offset ?? '?'}  ascii=${(d.printableRatio * 100).toFixed(0)}%  ${d.preview.slice(0, 60)}`);
  }
}

function parsePositiveInt(flag, value) {
  assert.ok(value !== undefined, `missing value for ${flag}`);
  const n = Number(value);
  assert.ok(Number.isInteger(n) && n >= 1, `${flag} must be a positive integer, got ${JSON.stringify(value)}`);
  return n;
}

function parseCliArgs(argv) {
  let sectionsOnly = false;
  let compileRuns = 9;
  let rounds = 3;
  let compare = null;
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--sections-only') {
      sectionsOnly = true;
    } else if (arg === '--compile-runs') {
      compileRuns = parsePositiveInt('--compile-runs', argv[++i]);
    } else if (arg === '--rounds') {
      rounds = parsePositiveInt('--rounds', argv[++i]);
    } else if (arg === '--compare') {
      const baseArg = argv[++i];
      const candArg = argv[++i];
      assert.ok(baseArg && candArg && !baseArg.startsWith('-') && !candArg.startsWith('-'),
        '--compare requires <base.wasm> <cand.wasm>');
      compare = [baseArg, candArg];
    } else if (arg.startsWith('-')) {
      throw Error(`Unknown option: ${arg}`);
    } else {
      positional.push(arg);
    }
  }
  return { sectionsOnly, compileRuns, rounds, compare, positional };
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
const { sectionsOnly, compileRuns, rounds, compare, positional } = parseCliArgs(process.argv.slice(2));

if (compare) {
  const basePath = resolve(compare[0]);
  const candPath = resolve(compare[1]);
  const baseSize = measureSizes(basePath);
  const candSize = measureSizes(candPath);

  console.log('=== Size Comparison ===');
  console.log(`Metric        Baseline            Candidate           Delta`);
  console.log(`Raw bytes     ${String(baseSize.raw).padStart(10)}          ${String(candSize.raw).padStart(10)}          ${candSize.raw - baseSize.raw} (${pct(baseSize.raw, candSize.raw)})`);
  console.log(`Gzip-9        ${String(baseSize.gzip).padStart(10)}          ${String(candSize.gzip).padStart(10)}          ${candSize.gzip - baseSize.gzip} (${pct(baseSize.gzip, candSize.gzip)})`);
  console.log(`Brotli-11     ${String(baseSize.brotli).padStart(10)}          ${String(candSize.brotli).padStart(10)}          ${candSize.brotli - baseSize.brotli} (${pct(baseSize.brotli, candSize.brotli)})`);

  console.log('\n=== Section Comparison ===');
  const secKey = s => s.customName ? `Custom:${s.customName}` : s.name;
  const keys = new Set([...baseSize.sections.map(secKey), ...candSize.sections.map(secKey)]);
  const bMap = new Map(baseSize.sections.map(s => [secKey(s), s.totalSize]));
  const cMap = new Map(candSize.sections.map(s => [secKey(s), s.totalSize]));
  for (const k of keys) {
    const b = bMap.get(k) ?? 0;
    const c = cMap.get(k) ?? 0;
    console.log(`  ${k.padEnd(28)} ${String(b).padStart(10)} -> ${String(c).padStart(10)}  (${c - b >= 0 ? '+' : ''}${c - b})`);
  }

  if (!sectionsOnly) {
    const baseCompile = [];
    const candCompile = [];
    const baseEager = [];
    const candEager = [];
    for (let i = 0; i < compileRuns; i++) {
      if (i % 2 === 0) {
        baseCompile.push(measureColdCompileOnce(basePath));
        candCompile.push(measureColdCompileOnce(candPath));
        baseEager.push(measureColdCompileOnce(basePath, ['--no-wasm-lazy-compilation']));
        candEager.push(measureColdCompileOnce(candPath, ['--no-wasm-lazy-compilation']));
      } else {
        candCompile.push(measureColdCompileOnce(candPath));
        baseCompile.push(measureColdCompileOnce(basePath));
        candEager.push(measureColdCompileOnce(candPath, ['--no-wasm-lazy-compilation']));
        baseEager.push(measureColdCompileOnce(basePath, ['--no-wasm-lazy-compilation']));
      }
    }
    const bCompMed = median(baseCompile);
    const cCompMed = median(candCompile);
    const bEagMed = median(baseEager);
    const cEagMed = median(candEager);
    console.log(`\n=== Cold WebAssembly.Module Compile (${compileRuns} interleaved isolated runs) ===`);
    console.log(`Lazy (default)    Base ${bCompMed.toFixed(2)} ms -> Cand ${cCompMed.toFixed(2)} ms  [${pct(bCompMed, cCompMed)}]`);
    console.log(`Eager (Liftoff)   Base ${bEagMed.toFixed(2)} ms -> Cand ${cEagMed.toFixed(2)} ms  [${pct(bEagMed, cEagMed)}]`);

    const baseCheck = [];
    const candCheck = [];
    const baseFour = [];
    const candFour = [];
    for (let r = 0; r < rounds; r++) {
      if (r % 2 === 0) {
        baseCheck.push(measureWasmCheckBench(basePath));
        candCheck.push(measureWasmCheckBench(candPath));
        baseFour.push(measureFourElfBench(basePath));
        candFour.push(measureFourElfBench(candPath));
      } else {
        candCheck.push(measureWasmCheckBench(candPath));
        baseCheck.push(measureWasmCheckBench(basePath));
        candFour.push(measureFourElfBench(candPath));
        baseFour.push(measureFourElfBench(basePath));
      }
    }

    for (let r = 0; r < rounds; r++) {
      for (const k of ['demo', 'arith', 'timer', 'video', 'controller']) {
        assert.equal(baseCheck[r][k].digest, baseCheck[0][k].digest, `baseline ${k} digest diverged on round ${r}`);
        assert.equal(candCheck[r][k].digest, baseCheck[0][k].digest, `candidate ${k} digest diverged on round ${r}`);
      }
      for (const [label, run] of [['baseline', baseFour[r]], ['candidate', candFour[r]]]) {
        assert.equal(run.ramSha, baseFour[0].ramSha, `${label} four.elf full RAM SHA diverged on round ${r}`);
        assert.equal(run.checkpointHash, baseFour[0].checkpointHash, `${label} four.elf checkpointHash diverged on round ${r}`);
        assert.equal(run.rollbacks, baseFour[0].rollbacks, `${label} four.elf rollback count diverged on round ${r}`);
        assert.equal(run.replayFrames, baseFour[0].replayFrames, `${label} four.elf replay count diverged on round ${r}`);
      }
    }

    console.log(`\n=== wasm-check Throughput (median of ${rounds} interleaved runs) ===`);
    for (const k of ['demo', 'arith', 'timer', 'video', 'controller']) {
      const bm = median(baseCheck.map(x => x[k].mips));
      const cm = median(candCheck.map(x => x[k].mips));
      console.log(`  ${k.padEnd(12)} ${bm.toFixed(2).padStart(7)} -> ${cm.toFixed(2).padStart(7)} M instr/s  (${pct(bm, cm)})`);
    }
    const bw = median(baseCheck.map(x => x.checkpoint.writeUs));
    const cw = median(candCheck.map(x => x.checkpoint.writeUs));
    const br = median(baseCheck.map(x => x.checkpoint.restoreUs));
    const cr = median(candCheck.map(x => x.checkpoint.restoreUs));
    console.log(`  ckpt write   ${bw.toFixed(1).padStart(7)} -> ${cw.toFixed(1).padStart(7)} us         (${pct(bw, cw)})`);
    console.log(`  ckpt restore ${br.toFixed(1).padStart(7)} -> ${cr.toFixed(1).padStart(7)} us         (${pct(br, cr)})`);

    console.log(`\n=== four.elf 4-player Wasm Benchmark (median of ${rounds} interleaved runs, RAM SHA ${candFour[0].ramSha.slice(0, 16)}, rollbacks=${candFour[0].rollbacks}, replays=${candFour[0].replayFrames}) ===`);
    for (const [label, key] of [
      ['steady p50 (ms)', 'steadyP50'],
      ['steady p95 (ms)', 'steadyP95'],
      ['late steady p50 (ms)', 'lateSteadyP50'],
      ['late steady p95 (ms)', 'lateSteadyP95'],
      ['recovery p50 (ms)', 'recoveryP50'],
      ['recovery p95 (ms)', 'recoveryP95'],
    ]) {
      const bm = median(baseFour.map(x => x[key]));
      const cm = median(candFour.map(x => x[key]));
      console.log(`  ${label.padEnd(22)} ${bm.toFixed(3).padStart(7)} -> ${cm.toFixed(3).padStart(7)} ms  (${pct(bm, cm)})`);
    }
  }
} else {
  const wasmPath = resolve(positional[0] ?? 'dist/longcouch_64.wasm');
  const info = measureSizes(wasmPath);
  printReport(wasmPath, info);
  if (!sectionsOnly) {
    const compiles = Array.from({ length: compileRuns }, () => measureColdCompileOnce(wasmPath));
    const eager = Array.from({ length: compileRuns }, () => measureColdCompileOnce(wasmPath, ['--no-wasm-lazy-compilation']));
    console.log(`\nCold WebAssembly.Module compile (${compileRuns} runs):`);
    console.log(`  Lazy (default):  median ${median(compiles).toFixed(2)} ms, p95 ${percentile(compiles, 0.95).toFixed(2)} ms`);
    console.log(`  Eager (Liftoff): median ${median(eager).toFixed(2)} ms, p95 ${percentile(eager, 0.95).toFixed(2)} ms`);
    const wc = measureWasmCheckBench(wasmPath);
    console.log('\nwasm-check throughput:', JSON.stringify(wc));
    const four = measureFourElfBench(wasmPath);
    console.log('four.elf benchmark:', JSON.stringify(four));
  }
}
}
