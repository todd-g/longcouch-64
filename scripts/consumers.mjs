// Test the actual archives outside the repository. No links back into the SDK.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const dir = mkdtempSync(join(tmpdir(), 'lc64-'));
const run = (cmd, args, cwd = dir) => execFileSync(cmd, args, { cwd, stdio: 'inherit' });
const copy = name => copyFileSync(name, join(dir, name));
const manifest = JSON.parse(readFileSync('package.json'));
const core = readFileSync('cpu/Cargo.toml', 'utf8');
const crate = 'longcouch-64-' + /^version = "([^"]+)"/m.exec(core)[1];

try {
  assert.equal(manifest.private, true);
  assert.match(core, /^publish = false$/m);
  const [packed] = JSON.parse(execFileSync('npm', ['pack', '--ignore-scripts', '--json', '--pack-destination', dir]));
  for (const file of ['LICENSE', 'cpu/NOTICES.md', 'cpu/.cargo/config.toml', 'cpu/src/rdp/blend_divider.bin',
    ...Object.values(manifest.exports).map(path => path.slice(2))]) {
    assert.ok(packed.files.some(f => f.path === file), 'Missing ' + file);
  }
  writeFileSync(join(dir, 'package.json'), '{"private":true,"type":"module"}');
  run('npm', ['install', '--offline', '--ignore-scripts', '--no-fund', '--no-audit', './' + packed.filename]);
  mkdirSync(join(dir, 'examples'));
  mkdirSync(join(dir, 'sunset/out'), { recursive: true });
  for (const path of ['sunset/out/four.elf', 'sunset/cartridge.mjs', 'examples/late-input.mjs']) copy(path);
  run('node', ['examples/late-input.mjs']);
  run('cargo', ['package', '--locked', '--offline', '--allow-dirty', '--target-dir', join(dir, 'target')], 'cpu');
  run('tar', ['-xzf', 'target/package/' + crate + '.crate']);
  mkdirSync(join(dir, 'src'));
  copyFileSync('examples/replay.rs', join(dir, 'src/main.rs'));
  writeFileSync(join(dir, 'Cargo.toml'), `[package]
name = "replay-consumer"
version = "0.1.0"
edition = "2021"
[dependencies]
longcouch-64 = { path = "${crate}" }
`);
  run('cargo', ['run', '--offline', '--release']);
} finally {
  rmSync(dir, { recursive: true, force: true });
}
