// All instrumentation lives under .cache. Never change the installed core.
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdirSync, copyFileSync, cpSync, readFileSync, writeFileSync, existsSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { cartridgeImage } from '../sunset/cartridge.mjs';

const cache = join(import.meta.dirname, '.cache');
mkdirSync(cache, { recursive: true });
if (process.env.ZIG?.includes('/')) process.env.ZIG = resolve(process.env.ZIG);
process.chdir(cache);
const run = (program, ...args) => execFileSync(program, args, { stdio: 'inherit' });
const read = (program, ...args) => execFileSync(program, args, { encoding: 'utf8' }).trimEnd();
const git = (dir, ...args) => read('git', '-C', dir, ...args);
const jobs = process.env.JOBS || '6';
const build = ['build', '--release', '--locked', '-j', jobs];
process.env.RUSTFLAGS = '-C target-cpu=native';

function checkout(dir, repo, sha) {
  if (!existsSync(dir)) {
    run('git', 'init', '-q', dir);
    run('git', '-C', dir, 'remote', 'add', 'origin', 'https://github.com/' + repo + '.git');
  }
  if (!existsSync(dir + '/.git/HEAD') || !existsSync(dir + '/src')) {
    run('git', '-C', dir, 'fetch', '--depth', '1', 'origin', sha);
    run('git', '-C', dir, 'checkout', '--detach', sha);
  }
  if (git(dir, 'rev-parse', 'HEAD') !== sha) throw Error('Wrong benchmark revision in ' + dir);
}

function edit(path, source, from, to) {
  if (source.split(from).length !== 2) throw Error('Expected one instrumentation point in ' + path);
  const updated = source.replace(from, () => to);
  if (readFileSync(path, 'utf8') !== updated) writeFileSync(path, updated);
}

function copy(src, dest) {
  if (!existsSync(dest) || !readFileSync(src).equals(readFileSync(dest))) copyFileSync(src, dest);
}

function gopher() {
  const dir = 'gopher';
  checkout(dir, 'gopher64/gopher64', 'de483db784f16e143863b536916545401de162f3');
  run('git', '-C', dir, 'submodule', 'update', '--init', '--recursive', '--depth', '1',
    'parallel-rdp/parallel-rdp-standalone', 'src/compat/sse2neon', 'retroachievements/rcheevos');
  // There is no Vulkan context in this CPU workload. Skip the GPU fence
  // when the RDP is absent. Leave CPU, cache and memory timing intact.
  const path = 'parallel-rdp/interface.cpp';
  const signature = 'void rdp_check_rdram(uint32_t address, uint32_t length, bool write) {';
  edit(dir + '/' + path, git(dir, 'show', 'HEAD:' + path), signature, signature + '\n  if (!processor) return;');
  edit(dir + '/src/lib.rs', git(dir, 'show', 'HEAD:src/lib.rs'), 'mod device;', 'mod device;\npub mod benchmark;');
  copy('../gopher.rs', dir + '/src/benchmark.rs');
  copy('../shared.rs', dir + '/src/shared.rs');
  mkdirSync(dir + '/src/bin', { recursive: true });
  copy('../start.rs', dir + '/src/bin/measure.rs');
  // Invoke from the cache root to use the system linker on macOS.
  run('cargo', ...build, '--manifest-path', dir + '/Cargo.toml', '--no-default-features', '--bin', 'measure');
}

function lc64() {
  mkdirSync('lc64/examples', { recursive: true });
  for (const f of ['Cargo.toml', 'Cargo.lock']) copy('../../cpu/' + f, 'lc64/' + f);
  cpSync('../../cpu/src', 'lc64/src', { recursive: true });
  const path = 'lc64/src/lib.rs';
  const mark = 'video.write(p as u32, v as u32);';
  edit(path, readFileSync(path, 'utf8'), mark, mark + '\n            if phys == vi::VI_V_CURRENT { self.frame_done = true; }');
  copy('../lc64.rs', 'lc64/examples/measure.rs');
  copy('../shared.rs', 'lc64/examples/shared.rs');
  run('cargo', ...build, '--manifest-path', 'lc64/Cargo.toml', '--example', 'measure');
}

function guest() {
  const zig = process.env.ZIG || 'zig';
  for (const src of ['../../sunset/start.S', '../guest.c']) {
    run(zig, 'cc', '-target', 'mips-freestanding-none', '-mno-abicalls', '-mcpu=mips3+soft_float-fp64+noabicalls',
      '-ffreestanding', '-fno-strict-aliasing', '-fno-pic', '-G0', '-fno-stack-protector', '-fno-sanitize=all',
      '-fno-builtin', '-Os', '-g0', '-Wall', '-Werror', '-c', src, '-o', src.endsWith('.S') ? 'start.o' : 'guest.o');
  }
  run(zig, 'ld.lld', '-m', 'elf32btsmip', '-T', '../../sunset/layout.ld', '-s', '--nmagic',
    'start.o', 'guest.o', '-o', 'guest.elf');
  const rom = cartridgeImage(readFileSync('guest.elf'));
  // Mupen's HLE boot copies the payload into RAM. Jump there from DMEM.
  [0x3c088000, 0x35080400, 0x01000008, 0].forEach((v, i) => rom.writeUInt32BE(v, 64 + i * 4));
  rom.write('LC64 TEST', 32);
  rom[0x3e] = 0x45;
  writeFileSync('race.bin', rom);
}

function mupen() {
  const dir = 'mupen';
  checkout(dir, 'mupen64plus/mupen64plus-core', 'eb403312affbf1e17ad3338367e9a998b2dc90a0');
  const boot = 'src/device/pif/bootrom_hle.c';
  const jump = '/* copy IPL3 to dmem */';
  edit(dir + '/' + boot, git(dir, 'show', 'HEAD:' + boot), jump,
    'memcpy(mem_base_u32(r4300->mem->base, 0x400), mem_base_u32(r4300->mem->base, rom_base + 0x1000), 1 << 20);\n    ' + jump);
  const vi = 'src/device/rcp/vi/vi_controller.c';
  const hook = readFileSync('../mupen-tick.h', 'utf8');
  const source = git(dir, 'show', 'HEAD:' + vi).replace('void write_vi_regs(', hook + '\nvoid write_vi_regs(');
  edit(dir + '/' + vi, source, 'case VI_CURRENT_REG:', 'case VI_CURRENT_REG:\n        if (value) bench_tick(value);');
  const native = process.arch === 'arm64' ? '-mcpu=native' : '-march=native';
  run('make', '-C', dir + '/projects/unix', '-j' + jobs, 'NETPLAY=0', 'NO_ASM=1',
    'OPTFLAGS=-O3 -flto ' + native, 'all');
  run('cc', '-O3', '-Imupen/src/api', '-Imupen/src', '../mupen.c', '-o', 'measure-mupen', '-ldl');
}

const targets = { guest, lc64, mupen, gopher };
for (const buildTarget of Object.values(targets)) buildTarget();

const lib = 'mupen/projects/unix/libmupen64plus' + (process.platform === 'darwin' ? '.dylib' : '.so.2.0.0');
const files = ['race.bin', 'measure-mupen', lib, 'lc64/target/release/examples/measure', 'gopher/target/release/measure'];
const artifacts = Object.fromEntries(files.map(file => [file, createHash('sha256').update(readFileSync(file)).digest('hex')]));
let revision = 'source archive';
if (existsSync('../../.git')) {
  const dirty = git('../..', 'status', '--porcelain', '--', 'cpu/src', 'sunset');
  revision = git('../..', 'rev-parse', 'HEAD') + (dirty ? '+modified' : '');
}
writeFileSync('build.json', JSON.stringify({
  tools: { rust: read('rustc', '-V'), cc: read('cc', '--version').split('\n')[0], zig: read(process.env.ZIG || 'zig', 'version') },
  revision: { lc64: revision, mupen: git('mupen', 'rev-parse', 'HEAD'), gopher: git('gopher', 'rev-parse', 'HEAD') },
  artifacts,
}, null, 2));
