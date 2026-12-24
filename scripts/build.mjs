import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

/** Decode a bounded unsigned 32-bit LEB128 integer from `buf` at `pos` (up to `limit`). */
function readUleb128(buf, pos, limit) {
  let result = 0;
  let shift = 0;
  while (true) {
    if (pos >= limit) throw Error('Truncated LEB128 in Wasm binary');
    const b = buf[pos++];
    if (shift === 28 && (b & 0xf0) !== 0) {
      throw Error('Overlong or overflowing u32 LEB128 in Wasm binary');
    }
    result += (b & 0x7f) * 2 ** shift;
    if ((b & 0x80) === 0) return [result, pos];
    shift += 7;
    if (shift > 28) throw Error('Overlong u32 LEB128 in Wasm binary');
  }
}

/** Strip non-essential Wasm custom sections (id 0) while preserving every standard section intact. */
function stripCustomSections(buf) {
  if (buf.length < 8 || buf.subarray(0, 4).toString('binary') !== '\0asm') {
    throw Error('Invalid Wasm binary header');
  }
  const kept = [buf.subarray(0, 8)];
  let pos = 8;
  let stripped = false;
  while (pos < buf.length) {
    const start = pos;
    const id = buf[pos++];
    const [size, payloadStart] = readUleb128(buf, pos, buf.length);
    const end = payloadStart + size;
    if (end > buf.length) {
      throw Error(`Truncated Wasm section id=${id} at byte ${start} (need ${end}, have ${buf.length})`);
    }
    if (id === 0) stripped = true;
    else kept.push(buf.subarray(start, end));
    pos = end;
  }
  if (pos !== buf.length) {
    throw Error(`Trailing bytes in Wasm binary (${pos} != ${buf.length})`);
  }
  return stripped ? Buffer.concat(kept) : buf;
}

const target = 'wasm32-unknown-unknown';
const wasm = 'longcouch_64.wasm';
const targetDir = resolve('cpu', process.env.CARGO_TARGET_DIR || 'target');
rmSync('dist', { recursive: true, force: true });
execFileSync('cargo', ['build', '--locked', '--offline', '--release', '--lib', '--target', target, '--target-dir', targetDir],
  { cwd: 'cpu', stdio: 'inherit' });
execFileSync('tsc', ['-p', 'tsconfig.json'], { stdio: 'inherit' });
const rawWasmBytes = readFileSync(resolve(targetDir, target, 'release', wasm));
// Validate original unstripped module first so truncated custom sections cannot be silently dropped.
new WebAssembly.Module(rawWasmBytes);
const wasmBytes = stripCustomSections(rawWasmBytes);
writeFileSync('dist/' + wasm, wasmBytes);
mkdirSync('dist/play', { recursive: true });
copyFileSync('sdk/play/rust-rdp-worker.js', 'dist/play/rust-rdp-worker.js');
if (WebAssembly.Module.imports(new WebAssembly.Module(wasmBytes)).length) {
  throw Error('The core must run without host imports');
}
