import { build } from 'esbuild';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cartridgeImage } from '../sunset/cartridge.mjs';

process.chdir(import.meta.dirname);
const bundle = async (entry, define) => (await build({
  absWorkingDir: import.meta.dirname, entryPoints: [entry], bundle: true, minify: true, write: false, format: 'iife', target: 'es2022', define,
})).outputFiles[0].text;
const rom = cartridgeImage(readFileSync('../sunset/out/four.elf'));
const { version } = JSON.parse(readFileSync('../package.json', 'utf8'));
const script = await bundle('browser.mjs', {
  LC64_VERSION: JSON.stringify(version),
  WORKER_CODE: JSON.stringify(await bundle('worker.mjs', { 'import.meta.url': 'location.href' })),
  WASM_BYTES: JSON.stringify(readFileSync('../dist/longcouch_64.wasm').toString('base64')),
  ROM_BYTES: JSON.stringify(rom.toString('base64')),
});
mkdirSync('../site', { recursive: true });
writeFileSync('../site/benchmark.html', readFileSync('browser.html', 'utf8').replace('<!--VERSION-->', version).replace('/*BENCH*/', () => script));
