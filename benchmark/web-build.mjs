import { dirname } from 'node:path';
import { build } from 'esbuild';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cartridgeImage } from '../sunset/cartridge.mjs';

// Refresh the player and its clean-checkout source archive even on direct builds.
process.chdir(dirname(import.meta.dirname));
await import('../scripts/site.mjs');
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
let html = readFileSync('browser.html', 'utf8').replace('<!--VERSION-->', version);
if (!existsSync('../site/source.zip')) html = html.replace('<a href="source.zip">Source &amp; license</a>', '<span>Development build</span>');
writeFileSync('../site/benchmark.html', html.replace('/*BENCH*/', () => script));
