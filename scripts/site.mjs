import { build } from 'esbuild';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';

const embed = path => JSON.stringify(readFileSync(path).toString('base64'));
const { outputFiles } = await build({
  entryPoints: ['demo/player.mjs'], bundle: true, write: false, minify: true, format: 'iife',
  target: 'es2022', define: { CORE_BYTES: embed('dist/longcouch_64.wasm'), RACE_BYTES: embed('sunset/out/sunset.elf'),
    'import.meta.url': 'location.href' },
});
mkdirSync('site', { recursive: true });
let html = readFileSync('demo/index.html', 'utf8').replace('/*PLAYER*/', () => outputFiles[0].text);
// Never package a parent repository or untracked local files.
rmSync('site/source.zip', { force: true });
if (existsSync('.git') && !execFileSync('git', ['status', '--porcelain'], { encoding: 'utf8' }).trim()) {
  execFileSync('git', ['archive', '--format=zip', '--output=site/source.zip', 'HEAD']);
} else {
  html = html.replace('<a href="source.zip">Source &amp; license</a>', '<span>Development build</span>');
  console.warn('Development build only. Use a clean Git checkout to include source.zip.');
}
writeFileSync('site/index.html', html);
