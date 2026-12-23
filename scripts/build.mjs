import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, readFileSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';

const target = 'wasm32-unknown-unknown';
const wasm = 'longcouch_64.wasm';
const targetDir = resolve('cpu', process.env.CARGO_TARGET_DIR || 'target');
rmSync('dist', { recursive: true, force: true });
execFileSync('cargo', ['build', '--locked', '--offline', '--release', '--lib', '--target', target, '--target-dir', targetDir],
  { cwd: 'cpu', stdio: 'inherit' });
execFileSync('tsc', ['-p', 'tsconfig.json'], { stdio: 'inherit' });
copyFileSync(resolve(targetDir, target, 'release', wasm), 'dist/' + wasm);
mkdirSync('dist/play', { recursive: true });
copyFileSync('sdk/play/rust-rdp-worker.js', 'dist/play/rust-rdp-worker.js');
if (WebAssembly.Module.imports(new WebAssembly.Module(readFileSync('dist/' + wasm))).length) {
  throw Error('The core must run without host imports');
}
