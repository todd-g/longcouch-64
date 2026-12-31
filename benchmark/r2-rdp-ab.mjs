// Pure-CLI interleaved A/B benchmark & bit-exact parity harness for Software RDP + TMEM + Parallel + VI.
// Verifies bit-exact Color FB + Z-buffer + Hidden RDRAM bits (and VI RGBA8888 scanout) on every round.
// Usage: node benchmark/r2-rdp-ab.mjs [baseline.wasm] [candidate.wasm] [--rounds=5] [--only=scene]
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { brotliCompressSync, constants as zlibConstants, gzipSync } from 'node:zlib';

const args = process.argv.slice(2);
let rounds = 5;
let only = null;
const positional = [];
for (const a of args) {
  if (a.startsWith('--rounds=')) {
    const n = Number(a.slice(9));
    if (!Number.isInteger(n) || n < 1) throw new Error(`Invalid --rounds value: ${a}`);
    rounds = n;
  } else if (a.startsWith('--only=')) {
    only = a.slice(7);
    if (!only) throw new Error('Empty --only filter');
  } else {
    positional.push(a);
  }
}
const candPath = positional[1] ?? 'dist/longcouch_64.wasm';
const implicitSelfBase = !positional[0] && !existsSync('/tmp/lc64-wG-base.wasm');
const basePath = positional[0] ?? (implicitSelfBase ? candPath : '/tmp/lc64-wG-base.wasm');
if (implicitSelfBase) {
  console.warn(`[WARN] No baseline.wasm provided; comparing ${candPath} against itself (timing deltas reflect run-to-run noise only).`);
}

const baseBytes = readFileSync(basePath);
const candBytes = readFileSync(candPath);
const baseMod = new WebAssembly.Module(baseBytes);
const candMod = new WebAssembly.Module(candBytes);
const baseCore = new WebAssembly.Instance(baseMod).exports;
const candCore = new WebAssembly.Instance(candMod).exports;

function pct(arr, p) {
  const s = Float64Array.from(arr).sort();
  if (s.length === 0) return 0;
  return s[Math.min(s.length - 1, Math.floor((s.length - 1) * p))];
}
function median(arr) { return pct(arr, 0.5); }
function fmtDelta(a, b) {
  if (a === 0) return 'n/a';
  const r = ((a - b) / a) * 100;
  return `${r >= 0 ? '+' : ''}${r.toFixed(2)}%`;
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & N64 RDP Command Stream Builder
// ---------------------------------------------------------------------------
function makeRng(seed = 0x12345678) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0);
  };
}

function u64(hi, lo) {
  return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
}

// RDP command encoders (64-bit big-endian hardware words, stored as u64 in worker cmd_buf).
const rdp = {
  setColorImage(fmt, size, width, addr) {
    const w0 = (0x3f << 24) | ((fmt & 7) << 21) | ((size & 3) << 19) | ((width - 1) & 0x3ff);
    return [u64(w0, addr & 0x00ff_ffff)];
  },
  setMaskImage(addr) {
    return [u64(0x3e << 24, addr & 0x00ff_ffff)];
  },
  setTexImage(fmt, size, width, addr) {
    const w0 = (0x3d << 24) | ((fmt & 7) << 21) | ((size & 3) << 19) | ((width - 1) & 0x3ff);
    return [u64(w0, addr & 0x00ff_ffff)];
  },
  setScissor(xh4, yh4, xl4, yl4, field = 0, odd = 0) {
    const w0 = (0x2d << 24) | ((xh4 & 0xfff) << 12) | (yh4 & 0xfff);
    const w1 = ((field & 1) << 25) | ((odd & 1) << 24) | ((xl4 & 0xfff) << 12) | (yl4 & 0xfff);
    return [u64(w0, w1)];
  },
  setOtherModes(hi, lo) {
    return [u64((0x2f << 24) | (hi & 0x00ff_ffff), lo)];
  },
  setCombine(hi, lo) {
    return [u64((0x3c << 24) | (hi & 0x00ff_ffff), lo)];
  },
  setFillColor(col) { return [u64(0x37 << 24, col)]; },
  setFogColor(col) { return [u64(0x38 << 24, col)]; },
  setBlendColor(col) { return [u64(0x39 << 24, col)]; },
  setPrimColor(minLod, lodFrac, col) {
    return [u64((0x3a << 24) | ((minLod & 0x1f) << 8) | (lodFrac & 0xff), col)];
  },
  setEnvColor(col) { return [u64(0x3b << 24, col)]; },
  setPrimDepth(z, dz) { return [u64(0x2e << 24, ((z & 0xffff) << 16) | (dz & 0xffff))]; },
  setTile(fmt, size, line, tmem, tile, pal, ct, mt, maskt, shiftt, cs, ms, masks, shifts) {
    const w0 = (0x35 << 24) | ((fmt & 7) << 21) | ((size & 3) << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
    const w1 = ((tile & 7) << 24) | ((pal & 0xf) << 20)
      | ((ct & 1) << 19) | ((mt & 1) << 18) | ((maskt & 0xf) << 14) | ((shiftt & 0xf) << 10)
      | ((cs & 1) << 9) | ((ms & 1) << 8) | ((masks & 0xf) << 4) | (shifts & 0xf);
    return [u64(w0, w1)];
  },
  setTileSize(tile, uls, ult, lrs, lrt) {
    const w0 = (0x32 << 24) | ((uls & 0xfff) << 12) | (ult & 0xfff);
    const w1 = ((tile & 7) << 24) | ((lrs & 0xfff) << 12) | (lrt & 0xfff);
    return [u64(w0, w1)];
  },
  loadTile(tile, uls, ult, lrs, lrt) {
    const w0 = (0x34 << 24) | ((uls & 0xfff) << 12) | (ult & 0xfff);
    const w1 = ((tile & 7) << 24) | ((lrs & 0xfff) << 12) | (lrt & 0xfff);
    return [u64(w0, w1)];
  },
  loadBlock(tile, uls, ult, lrs, dxt) {
    const w0 = (0x33 << 24) | ((uls & 0xfff) << 12) | (ult & 0xfff);
    const w1 = ((tile & 7) << 24) | ((lrs & 0xfff) << 12) | (dxt & 0xfff);
    return [u64(w0, w1)];
  },
  loadTlut(tile, uls, ult, lrs, lrt) {
    const w0 = (0x30 << 24) | ((uls & 0xfff) << 12) | (ult & 0xfff);
    const w1 = ((tile & 7) << 24) | ((lrs & 0xfff) << 12) | (lrt & 0xfff);
    return [u64(w0, w1)];
  },
  fillRect(xl4, yl4, xh4, yh4) {
    const w0 = (0x36 << 24) | ((xl4 & 0xfff) << 12) | (yl4 & 0xfff);
    const w1 = ((xh4 & 0xfff) << 12) | (yh4 & 0xfff);
    return [u64(w0, w1)];
  },
  texRect(xl4, yl4, xh4, yh4, tile, s, t, dsdx, dtdy, flip = false) {
    const op = flip ? 0x25 : 0x24;
    const w0 = (op << 24) | ((xl4 & 0xfff) << 12) | (yl4 & 0xfff);
    const w1 = ((tile & 7) << 24) | ((xh4 & 0xfff) << 12) | (yh4 & 0xfff);
    const w2 = ((s & 0xffff) << 16) | (t & 0xffff);
    const w3 = ((dsdx & 0xffff) << 16) | (dtdy & 0xffff);
    return [u64(w0, w1), u64(w2, w3)];
  },
  // Encode a full triangle command (op 0x08..0x0f).
  // Coords in pixels (converted to 11.2 / 16.16); slopes in 16.16 fixed point.
  triangle({
    shade = false, tex = false, zbuf = false,
    lft = 1, level = 0, tile = 0,
    yh, ym, yl, xh, xm, xl, dxhdy, dxmdy, dxldy,
    rgba = [0xff0000, 0xff0000, 0xff0000, 0xff0000],
    drgba_dx = [0, 0, 0, 0], drgba_de = [0, 0, 0, 0], drgba_dy = [0, 0, 0, 0],
    stw = [0, 0, 0x7fff0000],
    dstw_dx = [0, 0, 0], dstw_de = [0, 0, 0], dstw_dy = [0, 0, 0],
    z = 0x1000_0000, dzdx = 0, dzde = 0, dzdy = 0,
  }) {
    const op = 0x08 | (shade ? 4 : 0) | (tex ? 2 : 0) | (zbuf ? 1 : 0);
    const words = [];
    const w0 = (op << 24) | ((lft & 1) << 23) | ((level & 7) << 19) | ((tile & 7) << 16) | (yl & 0x3fff);
    const w1 = ((ym & 0x3fff) << 16) | (yh & 0x3fff);
    words.push(u64(w0, w1));
    words.push(u64(xl >>> 0, dxldy >>> 0));
    words.push(u64(xh >>> 0, dxhdy >>> 0));
    words.push(u64(xm >>> 0, dxmdy >>> 0));
    const packInt = (a, b) => (((a >>> 16) & 0xffff) << 16) | ((b >>> 16) & 0xffff);
    const packFrac = (a, b) => ((a & 0xffff) << 16) | (b & 0xffff);
    if (shade) {
      words.push(u64(packInt(rgba[0], rgba[1]), packInt(rgba[2], rgba[3])));
      words.push(u64(packInt(drgba_dx[0], drgba_dx[1]), packInt(drgba_dx[2], drgba_dx[3])));
      words.push(u64(packFrac(rgba[0], rgba[1]), packFrac(rgba[2], rgba[3])));
      words.push(u64(packFrac(drgba_dx[0], drgba_dx[1]), packFrac(drgba_dx[2], drgba_dx[3])));
      words.push(u64(packInt(drgba_de[0], drgba_de[1]), packInt(drgba_de[2], drgba_de[3])));
      words.push(u64(packInt(drgba_dy[0], drgba_dy[1]), packInt(drgba_dy[2], drgba_dy[3])));
      words.push(u64(packFrac(drgba_de[0], drgba_de[1]), packFrac(drgba_de[2], drgba_de[3])));
      words.push(u64(packFrac(drgba_dy[0], drgba_dy[1]), packFrac(drgba_dy[2], drgba_dy[3])));
    }
    if (tex) {
      words.push(u64(packInt(stw[0], stw[1]), packInt(stw[2], 0)));
      words.push(u64(packInt(dstw_dx[0], dstw_dx[1]), packInt(dstw_dx[2], 0)));
      words.push(u64(packFrac(stw[0], stw[1]), packFrac(stw[2], 0)));
      words.push(u64(packFrac(dstw_dx[0], dstw_dx[1]), packFrac(dstw_dx[2], 0)));
      words.push(u64(packInt(dstw_de[0], dstw_de[1]), packInt(dstw_de[2], 0)));
      words.push(u64(packInt(dstw_dy[0], dstw_dy[1]), packInt(dstw_dy[2], 0)));
      words.push(u64(packFrac(dstw_de[0], dstw_de[1]), packFrac(dstw_de[2], dstw_de[3])));
      words.push(u64(packFrac(dstw_dy[0], dstw_dy[1]), packFrac(dstw_dy[2], dstw_dy[3])));
    }
    if (zbuf) {
      words.push(u64(z >>> 0, dzdx >>> 0));
      words.push(u64(dzde >>> 0, dzdy >>> 0));
    }
    return words;
  },
};

// Helper to pack SetCombine fields cleanly.
function combineMode(a0, b0, c0, d0, aa0, ab0, ac0, ad0, a1, b1, c1, d1, aa1, ab1, ac1, ad1) {
  const hi = ((a0 & 0xf) << 20) | ((c0 & 0x1f) << 15) | ((aa0 & 7) << 12) | ((ac0 & 7) << 9)
    | ((a1 & 0xf) << 5) | (c1 & 0x1f);
  const lo = ((b0 & 0xf) << 28) | ((b1 & 0xf) << 24) | ((aa1 & 7) << 21) | ((ac1 & 7) << 18)
    | ((d0 & 7) << 15) | ((ab0 & 7) << 12) | ((ad0 & 7) << 9)
    | ((d1 & 7) << 6) | ((ab1 & 7) << 3) | (ad1 & 7);
  return [hi >>> 0, lo >>> 0];
}

// Helper to pack OtherModes fields cleanly.
function otherModes({
  cycle = 0, persp = 1, detail = 0, sharpen = 0, texLod = 0, tlut = 0, tlutType = 0,
  sampleQuad = 1, midTexel = 0, bilerp0 = 1, bilerp1 = 1, convertOne = 0,
  rgbDith = 0, alphaDith = 0,
  m0 = [0, 0, 1, 1], m1 = [0, 0, 1, 1],
  forceBlend = 0, alphaCvgSel = 1, cvgTimesAlpha = 0, zMode = 0, cvgMode = 0,
  colorOnCvg = 0, imgRead = 1, zUpd = 1, zCmp = 1, aa = 1, zSrcSel = 0,
  alphaDithTest = 0, alphaCmp = 0,
}) {
  const hi = ((cycle & 3) << 20) | ((persp & 1) << 19) | ((detail & 1) << 18) | ((sharpen & 1) << 17)
    | ((texLod & 1) << 16) | ((tlut & 1) << 15) | ((tlutType & 1) << 14) | ((sampleQuad & 1) << 13)
    | ((midTexel & 1) << 12) | ((bilerp0 & 1) << 11) | ((bilerp1 & 1) << 10) | ((convertOne & 1) << 9)
    | ((rgbDith & 3) << 6) | ((alphaDith & 3) << 4);
  const lo = ((m0[0] & 3) << 30) | ((m1[0] & 3) << 28) | ((m0[1] & 3) << 26) | ((m1[1] & 3) << 24)
    | ((m0[2] & 3) << 22) | ((m1[2] & 3) << 20) | ((m0[3] & 3) << 18) | ((m1[3] & 3) << 16)
    | ((forceBlend & 1) << 14) | ((alphaCvgSel & 1) << 13) | ((cvgTimesAlpha & 1) << 12)
    | ((zMode & 3) << 10) | ((cvgMode & 3) << 8) | ((colorOnCvg & 1) << 7) | ((imgRead & 1) << 6)
    | ((zUpd & 1) << 5) | ((zCmp & 1) << 4) | ((aa & 1) << 3) | ((zSrcSel & 1) << 2)
    | ((alphaDithTest & 1) << 1) | (alphaCmp & 1);
  return [hi >>> 0, lo >>> 0];
}

// Build a tilted triangle covering a realistic screen region with slanted AA edges.
function makeTriParams(rng, opts = {}) {
  const x0 = opts.x0 ?? (20 + (rng() % 120));
  const w = opts.w ?? (90 + (rng() % 140));
  const y0 = opts.y0 ?? (10 + (rng() % 80));
  const h1 = opts.h1 ?? (30 + (rng() % 60));
  const h2 = opts.h2 ?? (30 + (rng() % 60));
  const yh = y0 * 4;
  const ym = (y0 + h1) * 4;
  const yl = (y0 + h1 + h2) * 4;
  const lft = opts.lft ?? (rng() & 1);
  // Slanted edges to exercise AA coverage and edge interpolation thoroughly.
  const xTop = x0 + Math.floor(w * 0.45);
  const xMid = lft ? (x0 + w) : x0;
  const xBot = x0 + Math.floor(w * 0.55);
  const dxhdy = Math.trunc(((xBot - xTop) * 65536) / (h1 + h2));
  const dxmdy = Math.trunc(((xMid - xTop) * 65536) / Math.max(1, h1));
  const dxldy = Math.trunc(((xBot - xMid) * 65536) / Math.max(1, h2));
  const r0 = ((40 + (rng() % 200)) << 16);
  const g0 = ((40 + (rng() % 200)) << 16);
  const b0 = ((40 + (rng() % 200)) << 16);
  const a0 = ((80 + (rng() % 175)) << 16);
  const z0 = (0x0800 + (rng() % 0x3000)) << 16;
  return {
    lft,
    yh, ym, yl,
    xh: xTop << 16,
    xm: xTop << 16,
    xl: xMid << 16,
    dxhdy, dxmdy, dxldy,
    rgba: [r0, g0, b0, a0],
    drgba_dx: [((rng() % 300) - 150) << 8, ((rng() % 300) - 150) << 8, ((rng() % 300) - 150) << 8, ((rng() % 240) - 120) << 8],
    drgba_de: [((rng() % 300) - 150) << 8, ((rng() % 300) - 150) << 8, ((rng() % 300) - 150) << 8, ((rng() % 240) - 120) << 8],
    drgba_dy: [((rng() % 300) - 150) << 8, ((rng() % 300) - 150) << 8, ((rng() % 300) - 150) << 8, ((rng() % 240) - 120) << 8],
    stw: [0x0010_0000, 0x0010_0000, 0x4000_0000],
    dstw_dx: [0x0001_2000, 0x0000_4000, ((rng() % 40) - 20) << 12],
    dstw_de: [0x0000_3000, 0x0001_1000, ((rng() % 40) - 20) << 12],
    dstw_dy: [0x0000_2000, 0x0001_0000, ((rng() % 40) - 20) << 12],
    z: z0,
    dzdx: ((rng() % 1200) - 600) << 8,
    dzde: ((rng() % 1200) - 600) << 8,
    dzdy: ((rng() % 1200) - 600) << 8,
    ...opts,
  };
}

// Memory layout in 1 MiB RDRAM for worker scenes:
const RAM_BYTES = 1024 * 1024;
const FB_W = 320;
const FB_H = 240;
const FB_PIXELS = FB_W * FB_H;
const FB_BYTES = FB_PIXELS * 2;
const C_BASE = 0x010000; // 153,600 B color FB (RGBA5551)
const Z_BASE = 0x040000; // 153,600 B Z-buffer
const TEX_RGBA16 = 0x080000; // 32x32 RGBA16 texture (2048 B)
const TEX_RGBA16_B = 0x081000; // 32x32 second RGBA16 texture (2048 B)
const TEX_CI4 = 0x082000; // 64x32 CI4 texture (1024 B)
const TEX_TLUT = 0x083000; // 256-entry RGBA16 TLUT (512 B)
const TEX_RGBA32 = 0x084000; // 32x32 RGBA32 texture (4096 B)
const TEX_IA16 = 0x086000; // 32x32 IA16 texture (2048 B)
const TEX_MIP = 0x088000; // 32x32 + 16x16 + 8x8 mip chain

function initTextureRam(ram) {
  const rng = makeRng(0xCafeBabe);
  for (let i = 0; i < 32 * 32; i++) {
    const c16 = ((rng() & 0xfffe) | ((i & 7) === 0 ? 0 : 1)) & 0xffff;
    ram[TEX_RGBA16 + i * 2] = c16 >> 8;
    ram[TEX_RGBA16 + i * 2 + 1] = c16 & 0xff;
    const b16 = ((rng() & 0xfffe) | 1) & 0xffff;
    ram[TEX_RGBA16_B + i * 2] = b16 >> 8;
    ram[TEX_RGBA16_B + i * 2 + 1] = b16 & 0xff;
    const ia = rng() & 0xffff;
    ram[TEX_IA16 + i * 2] = ia >> 8;
    ram[TEX_IA16 + i * 2 + 1] = ia & 0xff;
    ram[TEX_MIP + i * 2] = c16 >> 8;
    ram[TEX_MIP + i * 2 + 1] = c16 & 0xff;
  }
  for (let i = 0; i < 16 * 16; i++) {
    const c16 = (rng() | 1) & 0xffff;
    ram[TEX_MIP + 2048 + i * 2] = c16 >> 8;
    ram[TEX_MIP + 2048 + i * 2 + 1] = c16 & 0xff;
  }
  for (let i = 0; i < 8 * 8; i++) {
    const c16 = (rng() | 1) & 0xffff;
    ram[TEX_MIP + 2560 + i * 2] = c16 >> 8;
    ram[TEX_MIP + 2560 + i * 2 + 1] = c16 & 0xff;
  }
  for (let i = 0; i < 1024; i++) ram[TEX_CI4 + i] = rng() & 0xff;
  for (let i = 0; i < 256; i++) {
    const c16 = ((rng() & 0xfffe) | ((i & 15) === 0 ? 0 : 1)) & 0xffff;
    ram[TEX_TLUT + i * 2] = c16 >> 8;
    ram[TEX_TLUT + i * 2 + 1] = c16 & 0xff;
  }
  for (let i = 0; i < 32 * 32 * 4; i++) ram[TEX_RGBA32 + i] = rng() & 0xff;
}

function pushClearColorAndZ(cmds) {
  cmds.push(...rdp.setScissor(0, 0, FB_W * 4, FB_H * 4));
  // Clear Z-buffer via aliased FILL_RECT
  cmds.push(...rdp.setOtherModes(...otherModes({ cycle: 3 })));
  cmds.push(...rdp.setColorImage(0, 2, FB_W, Z_BASE));
  cmds.push(...rdp.setMaskImage(Z_BASE));
  cmds.push(...rdp.setFillColor(0xfffc_fffc));
  cmds.push(...rdp.fillRect((FB_W - 1) * 4, (FB_H - 1) * 4, 0, 0));
  // Clear color buffer
  cmds.push(...rdp.setColorImage(0, 2, FB_W, C_BASE));
  cmds.push(...rdp.setFillColor(0x1085_1085));
  cmds.push(...rdp.fillRect((FB_W - 1) * 4, (FB_H - 1) * 4, 0, 0));
}

function pushLoadRgba16Tile(cmds, tile = 0, addr = TEX_RGBA16, tmem = 0, w = 32, h = 32) {
  cmds.push(...rdp.setTexImage(0, 2, w, addr));
  cmds.push(...rdp.setTile(0, 2, (w * 2) >> 3, tmem, tile, 0, 0, 0, Math.log2(h) | 0, 0, 0, 0, Math.log2(w) | 0, 0));
  cmds.push(...rdp.loadTile(tile, 0, 0, (w - 1) * 4, (h - 1) * 4));
  cmds.push(...rdp.setTileSize(tile, 0, 0, (w - 1) * 4, (h - 1) * 4));
}

// ---------------------------------------------------------------------------
// Scene builders
// ---------------------------------------------------------------------------

// Scene 1: 1-cycle textured + Gouraud-shaded + Z-buffered opaque & alpha-test + AA edges
function buildScene1cTexShadeZ() {
  const rng = makeRng(0x1111_2222);
  const cmds = [];
  pushClearColorAndZ(cmds);
  pushLoadRgba16Tile(cmds, 0, TEX_RGBA16, 0, 32, 32);
  cmds.push(...rdp.setBlendColor(0x8080_8040));
  cmds.push(...rdp.setPrimColor(0, 0, 0xd0b0_90c0));
  cmds.push(...rdp.setEnvColor(0x60a0_e0ff));

  // 1a) Opaque 1-cycle Tex*Shade + Z + AA + RGB dither
  cmds.push(...rdp.setCombine(...combineMode(1, 15, 4, 7, 7, 7, 7, 1, 1, 15, 4, 7, 7, 7, 7, 1)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 1, bilerp0: 1, rgbDith: 0, alphaDith: 0,
    m0: [0, 0, 1, 1], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 1, cvgTimesAlpha: 0, zMode: 0, cvgMode: 0,
    imgRead: 1, zUpd: 1, zCmp: 1, aa: 1, alphaCmp: 0,
  })));
  for (let i = 0; i < 42; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 1b) Alpha-tested 1-cycle Tex*Shade + Z
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 1, bilerp0: 1, rgbDith: 1, alphaDith: 1,
    m0: [0, 0, 1, 1], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 0, cvgTimesAlpha: 0, zMode: 0, cvgMode: 0,
    imgRead: 1, zUpd: 1, zCmp: 1, aa: 1, alphaCmp: 1,
  })));
  for (let i = 0; i < 20; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 1c) 1-cycle Gouraud untextured Z-buffered opaque (ShadeZ)
  cmds.push(...rdp.setCombine(...combineMode(15, 15, 31, 4, 7, 7, 7, 4, 15, 15, 31, 4, 7, 7, 7, 4)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 0, rgbDith: 0, alphaDith: 3,
    m0: [0, 0, 1, 1], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 1, zMode: 0, cvgMode: 0, imgRead: 1, zUpd: 1, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 24; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: false, zbuf: true })));
  }

  // 1d) 1-cycle XLU textured + shaded + Z compare (no Z update)
  cmds.push(...rdp.setCombine(...combineMode(1, 15, 4, 7, 1, 7, 3, 7, 1, 15, 4, 7, 1, 7, 3, 7)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 1, bilerp0: 1, rgbDith: 0, alphaDith: 0,
    m0: [0, 0, 1, 0], m1: [0, 0, 1, 0],
    forceBlend: 1, alphaCvgSel: 0, zMode: 2, cvgMode: 3, imgRead: 1, zUpd: 0, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 24; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }
  return BigUint64Array.from(cmds);
}

// Scene 2: 2-cycle fogged opaque + trilinear mipmap + Banjo2c + DKR fog + XLU/decal
function buildScene2cFogXluTrilinear() {
  const rng = makeRng(0x3333_4444);
  const cmds = [];
  pushClearColorAndZ(cmds);
  // Load 3 mip levels into tiles 0 (32x32 @0), 1 (16x16 @256), 2 (8x8 @320)
  pushLoadRgba16Tile(cmds, 0, TEX_MIP, 0, 32, 32);
  pushLoadRgba16Tile(cmds, 1, TEX_MIP + 2048, 256, 16, 16);
  pushLoadRgba16Tile(cmds, 2, TEX_MIP + 2560, 320, 8, 8);
  cmds.push(...rdp.setFogColor(0x4060_80a0));
  cmds.push(...rdp.setBlendColor(0x8080_8020));
  cmds.push(...rdp.setPrimColor(0, 0x80, 0xe0c0_a090));
  cmds.push(...rdp.setEnvColor(0x5070_90b0));

  // 2a) Trilinear mipmap + Gouraud + Fog opaque Z (GoldenEye/PD style)
  cmds.push(...rdp.setCombine(...combineMode(2, 1, 13, 1, 2, 1, 0, 1, 0, 15, 4, 7, 0, 7, 4, 7)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, texLod: 1, bilerp0: 1, bilerp1: 1, rgbDith: 0, alphaDith: 0,
    m0: [3, 2, 0, 0], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 1, zMode: 0, cvgMode: 0, imgRead: 1, zUpd: 1, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 24; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, level: 2, tile: 0 })));
  }

  // 2b) Trilinear + Fog + XLU (no Z update)
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, texLod: 1, bilerp0: 1, bilerp1: 1, rgbDith: 0, alphaDith: 0,
    m0: [3, 2, 0, 0], m1: [0, 0, 1, 0],
    forceBlend: 1, alphaCvgSel: 0, zMode: 2, cvgMode: 3, imgRead: 1, zUpd: 0, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 16; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, level: 2, tile: 0 })));
  }

  // 2c) 2-cycle DKR fog opaque Z (tex0*shade -> lerp(prim, c0, env) + fog)
  cmds.push(...rdp.setCombine(...combineMode(1, 15, 4, 7, 7, 7, 7, 1, 3, 0, 5, 0, 0, 7, 5, 7)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, texLod: 0, bilerp0: 1, bilerp1: 1, rgbDith: 1, alphaDith: 0,
    m0: [3, 2, 0, 0], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 1, zMode: 0, cvgMode: 0, imgRead: 1, zUpd: 1, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 20; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 2d) 2-cycle Banjo XLU
  cmds.push(...rdp.setCombine(...combineMode(1, 3, 5, 3, 1, 7, 4, 7, 0, 15, 4, 7, 0, 7, 5, 7)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, texLod: 0, bilerp0: 1, bilerp1: 1, rgbDith: 0, alphaDith: 0,
    m0: [0, 3, 0, 2], m1: [0, 0, 1, 0],
    forceBlend: 1, alphaCvgSel: 0, zMode: 2, cvgMode: 3, imgRead: 1, zUpd: 0, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 18; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 2e) 2-cycle DKR fog XLU decal
  cmds.push(...rdp.setCombine(...combineMode(1, 15, 4, 7, 7, 7, 7, 1, 3, 0, 5, 0, 0, 7, 5, 7)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, texLod: 0, bilerp0: 1, bilerp1: 1, rgbDith: 0, alphaDith: 0,
    m0: [3, 2, 0, 0], m1: [0, 0, 1, 0],
    forceBlend: 1, alphaCvgSel: 0, zMode: 3, cvgMode: 3, imgRead: 1, zUpd: 0, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 14; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }
  return BigUint64Array.from(cmds);
}

// Scene 3: Generic combiner fallback (`draw_rgba5551_chunk`)
function buildSceneGenericCombiner() {
  const rng = makeRng(0x5555_6666);
  const cmds = [];
  pushClearColorAndZ(cmds);
  pushLoadRgba16Tile(cmds, 0, TEX_RGBA16, 0, 32, 32);
  pushLoadRgba16Tile(cmds, 1, TEX_RGBA16_B, 256, 32, 32);
  cmds.push(...rdp.setFogColor(0x3050_7090));
  cmds.push(...rdp.setBlendColor(0xa060_4050));
  cmds.push(...rdp.setPrimColor(0, 0x60, 0xc8a4_88c0));
  cmds.push(...rdp.setEnvColor(0x4878_b898));

  // 3a) 2-cycle custom combiner + cvg_times_alpha + alpha_compare + Z interpenetrating (z_mode=1)
  cmds.push(...rdp.setCombine(...combineMode(1, 2, 4, 3, 1, 3, 4, 5, 0, 5, 8, 3, 0, 7, 5, 4)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, bilerp0: 1, bilerp1: 1, rgbDith: 0, alphaDith: 0,
    m0: [3, 1, 0, 0], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 1, cvgTimesAlpha: 1, zMode: 1, cvgMode: 0,
    imgRead: 1, zUpd: 1, zCmp: 1, aa: 1, alphaCmp: 1,
  })));
  for (let i = 0; i < 24; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 3b) 2-cycle custom combiner + noise dither + blend_color + color_on_cvg + XLU
  cmds.push(...rdp.setCombine(...combineMode(1, 3, 2, 4, 1, 2, 3, 4, 0, 4, 5, 1, 0, 5, 4, 3)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 1, persp: 1, bilerp0: 1, bilerp1: 1, rgbDith: 2, alphaDith: 2,
    m0: [2, 2, 0, 0], m1: [0, 0, 1, 0],
    forceBlend: 1, alphaCvgSel: 0, cvgTimesAlpha: 0, zMode: 0, cvgMode: 1,
    colorOnCvg: 1, imgRead: 1, zUpd: 1, zCmp: 1, aa: 1, alphaDithTest: 1, alphaCmp: 1,
  })));
  for (let i = 0; i < 22; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 3c) 1-cycle non-fast combiner (tex0 - env) * prim + shade, opaque Z, no fast kernel
  cmds.push(...rdp.setCombine(...combineMode(1, 5, 3, 4, 1, 5, 3, 4, 1, 5, 3, 4, 1, 5, 3, 4)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 1, bilerp0: 1, rgbDith: 0, alphaDith: 1,
    m0: [0, 0, 1, 1], m1: [0, 0, 1, 1],
    forceBlend: 0, alphaCvgSel: 1, cvgTimesAlpha: 0, zMode: 0, cvgMode: 0,
    imgRead: 1, zUpd: 1, zCmp: 1, aa: 1, alphaCmp: 0,
  })));
  for (let i = 0; i < 28; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: true, zbuf: true, tile: 0 })));
  }

  // 3d) 1-cycle untextured non-fast combiner (prim - env) * shade + env, Z-buffered
  cmds.push(...rdp.setCombine(...combineMode(3, 5, 4, 5, 3, 5, 4, 5, 3, 5, 4, 5, 3, 5, 4, 5)));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 0, rgbDith: 1, alphaDith: 0,
    m0: [0, 0, 1, 0], m1: [0, 0, 1, 0],
    forceBlend: 1, alphaCvgSel: 0, zMode: 2, cvgMode: 0, imgRead: 1, zUpd: 0, zCmp: 1, aa: 1,
  })));
  for (let i = 0; i < 24; i++) {
    cmds.push(...rdp.triangle(makeTriParams(rng, { shade: true, tex: false, zbuf: true })));
  }
  return BigUint64Array.from(cmds);
}

// Scene 4: FILL_RECT + COPY + TEX_RECT HUD/sprites + LoadTile / LoadBlock / LoadTlut (tmem.rs)
function buildSceneRectCopyTmem() {
  const rng = makeRng(0x7777_8888);
  const cmds = [];
  pushClearColorAndZ(cmds);
  cmds.push(...rdp.setPrimColor(0, 0, 0xf0d0_b0c0));
  cmds.push(...rdp.setEnvColor(0x3050_70ff));
  cmds.push(...rdp.setBlendColor(0x0000_0040));

  for (let iter = 0; iter < 12; iter++) {
    // 4a) Heavy TMEM uploads: LoadTile (16-bit), LoadBlock (16-bit dxt != 0 and dxt == 0),
    //     LoadTile (RGBA32), LoadBlock (RGBA32), LoadTlut (256 RGBA16 entries), CI4 LoadBlock.
    // LoadTile 32x32 RGBA16
    cmds.push(...rdp.setTexImage(0, 2, 32, TEX_RGBA16));
    cmds.push(...rdp.setTile(0, 2, 8, 0, 0, 0, 0, 0, 5, 0, 0, 0, 5, 0));
    cmds.push(...rdp.loadTile(0, 0, 0, 31 * 4, 31 * 4));
    // LoadBlock 32x32 RGBA16 with dxt = 256 (standard 32-px stride)
    cmds.push(...rdp.setTile(0, 2, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadBlock(7, 0, 0, 1023, 256));
    // LoadBlock 32x16 RGBA16 with dxt = 0
    cmds.push(...rdp.loadBlock(7, 0, 0, 511, 0));
    // LoadTile 32x32 RGBA32
    cmds.push(...rdp.setTexImage(0, 3, 32, TEX_RGBA32));
    cmds.push(...rdp.setTile(0, 3, 8, 0, 2, 0, 0, 0, 5, 0, 0, 0, 5, 0));
    cmds.push(...rdp.loadTile(2, 0, 0, 31 * 4, 31 * 4));
    // LoadBlock 32x16 RGBA32
    cmds.push(...rdp.setTile(0, 3, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadBlock(6, 0, 0, 511, 128));
    // LoadTlut 256 entries into upper TMEM (0x100 = word 0x400)
    cmds.push(...rdp.setTexImage(0, 2, 1, TEX_TLUT));
    cmds.push(...rdp.setTile(0, 0, 0, 256, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadTlut(5, 0, 0, 255 * 4, 0));
    // Load CI4 texture into lower TMEM
    cmds.push(...rdp.setTexImage(2, 1, 32, TEX_CI4));
    cmds.push(...rdp.setTile(2, 1, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadBlock(7, 0, 0, 511, 512));
    cmds.push(...rdp.setTile(2, 0, 4, 0, 1, 0, 0, 0, 5, 0, 0, 0, 6, 0));
    cmds.push(...rdp.setTileSize(1, 0, 0, 63 * 4, 31 * 4));

    // Reload RGBA16 into tile 0 for COPY & TEX_RECT passes
    pushLoadRgba16Tile(cmds, 0, TEX_RGBA16, 0, 32, 32);

    // 4b) FILL_RECT bursts (alternating even/odd colors)
    cmds.push(...rdp.setOtherModes(...otherModes({ cycle: 3 })));
    for (let k = 0; k < 6; k++) {
      const rx = (rng() % 180) & ~1;
      const ry = rng() % 140;
      const rw = 40 + (rng() % 100);
      const rh = 20 + (rng() % 60);
      cmds.push(...rdp.setFillColor(((rng() & 0xffff) << 16) | (rng() & 0xffff)));
      cmds.push(...rdp.fillRect((rx + rw) * 4, (ry + rh) * 4, rx * 4, ry * 4));
    }

    // 4c) COPY mode TEX_RECT sprites (with & without alpha compare)
    cmds.push(...rdp.setOtherModes(...otherModes({ cycle: 2, persp: 0, bilerp0: 0, alphaCmp: iter & 1 })));
    for (let k = 0; k < 8; k++) {
      const rx = rng() % 240;
      const ry = rng() % 180;
      cmds.push(...rdp.texRect((rx + 63) * 4, (ry + 47) * 4, rx * 4, ry * 4, 0, 0, 0, 4 << 10, 1 << 10));
    }

    // 4d) 1-cycle TEX_RECT HUD (opaque + XLU, RGBA16 and CI4+TLUT)
    cmds.push(...rdp.setCombine(...combineMode(1, 15, 3, 7, 7, 7, 7, 1, 1, 15, 3, 7, 7, 7, 7, 1)));
    cmds.push(...rdp.setOtherModes(...otherModes({
      cycle: 0, persp: 0, tlut: 0, bilerp0: 1, rgbDith: 0, alphaDith: 0,
      m0: [0, 0, 1, 0], m1: [0, 0, 1, 0],
      forceBlend: 1, alphaCvgSel: 0, zMode: 0, cvgMode: 2, imgRead: 1, zUpd: 0, zCmp: 0, aa: 0,
    })));
    for (let k = 0; k < 6; k++) {
      const rx = rng() % 220;
      const ry = rng() % 170;
      cmds.push(...rdp.texRect((rx + 80) * 4, (ry + 48) * 4, rx * 4, ry * 4, 0, 0, 0, 1 << 10, 1 << 10));
    }
    // CI4 + TLUT TEX_RECT
    cmds.push(...rdp.setOtherModes(...otherModes({
      cycle: 0, persp: 0, tlut: 1, tlutType: 0, bilerp0: 1, rgbDith: 0, alphaDith: 3,
      m0: [0, 3, 0, 2], m1: [0, 3, 0, 2],
      forceBlend: 1, alphaCvgSel: 1, zMode: 0, cvgMode: 2, imgRead: 0, zUpd: 0, zCmp: 0, aa: 0,
    })));
    for (let k = 0; k < 4; k++) {
      const rx = rng() % 220;
      const ry = rng() % 170;
      cmds.push(...rdp.texRect((rx + 64) * 4, (ry + 32) * 4, rx * 4, ry * 4, 1, 0, 0, 1 << 10, 1 << 10));
    }
  }
  return BigUint64Array.from(cmds);
}

// Scene 4b: Dedicated TMEM bulk-load benchmark (LoadTile/LoadBlock/LoadTlut 16-bit & 32-bit)
function buildSceneTmemUploads() {
  const cmds = [];
  pushClearColorAndZ(cmds);
  // Set up simple texture-sampling state once so intermediate parity strips verify each upload format.
  cmds.push(...rdp.setCombine(...combineMode(1, 15, 3, 7, 7, 7, 7, 1, 1, 15, 3, 7, 7, 7, 7, 1)));
  cmds.push(...rdp.setPrimColor(0, 0, 0xffff_ffff));
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 0, tlut: 0, bilerp0: 1, rgbDith: 3, alphaDith: 3,
    m0: [0, 3, 0, 2], m1: [0, 3, 0, 2], forceBlend: 1, alphaCvgSel: 1, cvgMode: 2, imgRead: 0, zUpd: 0, zCmp: 0, aa: 0,
  })));
  for (let iter = 0; iter < 60; iter++) {
    // LoadTile 32x32 RGBA16
    cmds.push(...rdp.setTexImage(0, 2, 32, TEX_RGBA16));
    cmds.push(...rdp.setTile(0, 2, 8, 0, 0, 0, 0, 0, 5, 0, 0, 0, 5, 0));
    cmds.push(...rdp.loadTile(0, 0, 0, 31 * 4, 31 * 4));
    if (iter === 59) cmds.push(...rdp.texRect(32 * 4, 32 * 4, 0, 0, 0, 0, 0, 1 << 10, 1 << 10));
    // LoadBlock 32x32 RGBA16 dxt != 0
    cmds.push(...rdp.setTile(0, 2, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadBlock(7, 0, 0, 1023, 256));
    if (iter === 59) cmds.push(...rdp.texRect(64 * 4, 32 * 4, 32 * 4, 0, 0, 0, 0, 1 << 10, 1 << 10));
    // LoadBlock 32x16 RGBA16 dxt == 0
    cmds.push(...rdp.loadBlock(7, 0, 0, 511, 0));
    if (iter === 59) cmds.push(...rdp.texRect(96 * 4, 32 * 4, 64 * 4, 0, 0, 0, 0, 1 << 10, 1 << 10));
    // LoadTile 32x32 RGBA32
    cmds.push(...rdp.setTexImage(0, 3, 32, TEX_RGBA32));
    cmds.push(...rdp.setTile(0, 3, 8, 0, 2, 0, 0, 0, 5, 0, 0, 0, 5, 0));
    cmds.push(...rdp.loadTile(2, 0, 0, 31 * 4, 31 * 4));
    if (iter === 59) cmds.push(...rdp.texRect(128 * 4, 32 * 4, 96 * 4, 0, 2, 0, 0, 1 << 10, 1 << 10));
    // LoadBlock 32x16 RGBA32
    cmds.push(...rdp.setTile(0, 3, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadBlock(6, 0, 0, 511, 128));
    if (iter === 59) cmds.push(...rdp.texRect(160 * 4, 32 * 4, 128 * 4, 0, 2, 0, 0, 1 << 10, 1 << 10));
    // LoadTlut 256 entries
    cmds.push(...rdp.setTexImage(0, 2, 1, TEX_TLUT));
    cmds.push(...rdp.setTile(0, 0, 0, 256, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0));
    cmds.push(...rdp.loadTlut(5, 0, 0, 255 * 4, 0));
  }
  // Sample final TMEM + TLUT contents to FB so parity checks verify all upload formats end-to-end
  cmds.push(...rdp.setOtherModes(...otherModes({
    cycle: 0, persp: 0, tlut: 1, bilerp0: 1, rgbDith: 3, alphaDith: 3,
    m0: [0, 3, 0, 2], m1: [0, 3, 0, 2], forceBlend: 1, alphaCvgSel: 1, cvgMode: 2, imgRead: 0, zUpd: 0, zCmp: 0, aa: 0,
  })));
  cmds.push(...rdp.setTile(2, 1, 8, 0, 3, 0, 0, 0, 5, 0, 0, 0, 5, 0));
  cmds.push(...rdp.texRect(128 * 4, 128 * 4, 0, 32 * 4, 3, 0, 0, 1 << 10, 1 << 10));
  return BigUint64Array.from(cmds);
}

// ---------------------------------------------------------------------------
// Worker runner with Color FB + Z-buffer + Hidden RDRAM bit extraction
// ---------------------------------------------------------------------------
function runWorkerCmds(core, cmdWords, workers = 1, repeat = 1) {
  const handles = [];
  for (let wi = 0; wi < workers; wi++) {
    const wh = core.oc_rdp_worker_new(RAM_BYTES, workers, wi);
    assert(wh !== 0, 'oc_rdp_worker_new failed');
    const ramPtr = core.oc_rdp_worker_ram_ptr(wh) >>> 0;
    initTextureRam(new Uint8Array(core.memory.buffer, ramPtr, RAM_BYTES));
    handles.push(wh);
  }
  const byteLen = cmdWords.byteLength;
  const cmdBytes = new Uint8Array(cmdWords.buffer, cmdWords.byteOffset, byteLen);
  for (const wh of handles) {
    const cPtr = core.oc_rdp_worker_cmd_buf(wh, byteLen) >>> 0;
    new Uint8Array(core.memory.buffer, cPtr, byteLen).set(cmdBytes);
  }

  // Pre-seed hidden buffer for multi-worker roundtrip check on parallel scene
  const t0 = performance.now();
  let dirtyC = 0n;
  let dirtyZ = 0n;
  for (let rep = 0; rep < repeat; rep++) {
    for (let wi = 0; wi < workers; wi++) {
      const wh = handles[wi];
      if (workers > 1) {
        core.oc_rdp_worker_clear_hidden(wh, C_BASE >>> 1, FB_PIXELS);
        core.oc_rdp_worker_clear_hidden(wh, Z_BASE >>> 1, FB_PIXELS);
      }
      const rc = core.oc_rdp_worker_exec(wh, byteLen);
      assert.equal(rc, 0, `oc_rdp_worker_exec failed: rc=${rc}`);
      dirtyC |= BigInt.asUintN(64, core.oc_rdp_worker_take_dirty_c(wh));
      dirtyZ |= BigInt.asUintN(64, core.oc_rdp_worker_take_dirty_z(wh));
      if (workers > 1) {
        core.oc_rdp_worker_store_hidden(wh, C_BASE >>> 1, FB_PIXELS);
        core.oc_rdp_worker_store_hidden(wh, Z_BASE >>> 1, FB_PIXELS);
      }
    }
  }
  const ms = performance.now() - t0;

  // Merge strips into final color FB, Z-buffer, and hidden buffers for bit-exact verification.
  const colorOut = new Uint8Array(FB_BYTES);
  const zOut = new Uint8Array(FB_BYTES);
  const hidCOut = new Uint8Array(FB_PIXELS);
  const hidZOut = new Uint8Array(FB_PIXELS);
  if (workers === 1) {
    const wh = handles[0];
    const ramPtr = core.oc_rdp_worker_ram_ptr(wh) >>> 0;
    colorOut.set(new Uint8Array(core.memory.buffer, ramPtr + C_BASE, FB_BYTES));
    zOut.set(new Uint8Array(core.memory.buffer, ramPtr + Z_BASE, FB_BYTES));
    core.oc_rdp_worker_store_hidden(wh, C_BASE >>> 1, FB_PIXELS);
    let hPtr = core.oc_rdp_worker_hidden_buf(wh, FB_PIXELS) >>> 0;
    hidCOut.set(new Uint8Array(core.memory.buffer, hPtr, FB_PIXELS));
    core.oc_rdp_worker_store_hidden(wh, Z_BASE >>> 1, FB_PIXELS);
    hPtr = core.oc_rdp_worker_hidden_buf(wh, FB_PIXELS) >>> 0;
    hidZOut.set(new Uint8Array(core.memory.buffer, hPtr, FB_PIXELS));
  } else {
    const stripPx = FB_W * 8;
    const stripBytes = stripPx * 2;
    const numStrips = FB_H / 8;
    for (let wi = 0; wi < workers; wi++) {
      const wh = handles[wi];
      const ramPtr = core.oc_rdp_worker_ram_ptr(wh) >>> 0;
      const wRam = new Uint8Array(core.memory.buffer, ramPtr, RAM_BYTES);
      core.oc_rdp_worker_store_hidden(wh, C_BASE >>> 1, FB_PIXELS);
      const hcBuf = new Uint8Array(core.memory.buffer, core.oc_rdp_worker_hidden_buf(wh, FB_PIXELS) >>> 0, FB_PIXELS).slice();
      core.oc_rdp_worker_store_hidden(wh, Z_BASE >>> 1, FB_PIXELS);
      const hzBuf = new Uint8Array(core.memory.buffer, core.oc_rdp_worker_hidden_buf(wh, FB_PIXELS) >>> 0, FB_PIXELS).slice();
      for (let s = wi; s < numStrips; s += workers) {
        colorOut.set(wRam.subarray(C_BASE + s * stripBytes, C_BASE + (s + 1) * stripBytes), s * stripBytes);
        zOut.set(wRam.subarray(Z_BASE + s * stripBytes, Z_BASE + (s + 1) * stripBytes), s * stripBytes);
        hidCOut.set(hcBuf.subarray(s * stripPx, (s + 1) * stripPx), s * stripPx);
        hidZOut.set(hzBuf.subarray(s * stripPx, (s + 1) * stripPx), s * stripPx);
      }
    }
  }
  for (const wh of handles) core.oc_rdp_worker_free(wh);
  return { ms, colorOut, zOut, hidCOut, hidZOut, dirtyC, dirtyZ };
}

function assertBuffersExact(label, a, b) {
  assert.equal(a.length, b.length, `${label}: length mismatch`);
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      throw new Error(`${label}: first byte divergence at offset ${i}: base=0x${a[i].toString(16)} cand=0x${b[i].toString(16)}`);
    }
  }
}

// ---------------------------------------------------------------------------
// VI Scanout Scene (`vi.rs`: RGBA5551 1x1, 2x1, scaled, RGBA8888 1x1, 2x1, scaled)
// ---------------------------------------------------------------------------
function makeViRom(ctrl, width, hVideo, vVideo, xScale, yScale, origin = 0x0010_0000) {
  const entry = 0x8000_0400;
  const lui = (rt, imm) => ((15 << 26) | (rt << 16) | (imm & 0xffff)) >>> 0;
  const ori = (rt, rs, imm) => ((13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0;
  const sw = (rt, off, rs) => ((43 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0;
  const j = (t) => ((2 << 26) | ((t >>> 2) & 0x03ff_ffff)) >>> 0;
  const code = [];
  const load32 = (reg, v) => {
    code.push(lui(reg, (v >>> 16) & 0xffff));
    code.push(ori(reg, reg, v & 0xffff));
  };
  // T0 = 0xA440_0000 (VI_BASE)
  code.push(lui(8, 0xa440));
  load32(9, ctrl); code.push(sw(9, 0x00, 8));
  load32(9, origin); code.push(sw(9, 0x04, 8));
  load32(9, width); code.push(sw(9, 0x08, 8));
  load32(9, 0x200); code.push(sw(9, 0x0c, 8)); // V_INTR
  load32(9, 525); code.push(sw(9, 0x18, 8));   // V_SYNC
  load32(9, 64); code.push(sw(9, 0x1c, 8));    // H_SYNC
  load32(9, hVideo); code.push(sw(9, 0x24, 8));
  load32(9, vVideo); code.push(sw(9, 0x28, 8));
  load32(9, xScale); code.push(sw(9, 0x30, 8));
  load32(9, yScale); code.push(sw(9, 0x34, 8));
  const loopAddr = entry + code.length * 4;
  code.push(j(loopAddr));
  code.push(0); // nop delay slot

  const buf = Buffer.alloc(4096 + (1 << 20));
  buf.writeUInt32BE(0x80371240, 0);
  buf.writeUInt32BE(entry >>> 0, 8);
  for (let i = 0; i < code.length; i++) {
    buf.writeUInt32BE(code[i] >>> 0, 4096 + i * 4);
  }
  return buf;
}

const VI_MODES = [
  { name: 'vi_5551_1x1',            ctrl: 0x302,       width: 320, hVideo: (0 << 16) | 320, vVideo: (0 << 16) | 480, xScale: 0x0000_0400, yScale: 0x0000_0400, iters: 1600 },
  { name: 'vi_5551_2x1',            ctrl: 0x302,       width: 320, hVideo: (0 << 16) | 640, vVideo: (0 << 16) | 480, xScale: 0x0000_0200, yScale: 0x0000_0400, iters: 1000 },
  { name: 'vi_5551_interlaced_640', ctrl: 0x0001_3056, width: 640, hVideo: 0x006C_02EC,     vVideo: 0x0023_01FD,     xScale: 0x0000_0400, yScale: 0x0200_0800, iters: 400 },
  { name: 'vi_5551_scaled',         ctrl: 0x302,       width: 320, hVideo: (0 << 16) | 585, vVideo: (0 << 16) | 426, xScale: 0x0180_0233, yScale: 0x0100_0466, iters: 400 },
  { name: 'vi_8888_1x1',            ctrl: 0x303,       width: 320, hVideo: (0 << 16) | 320, vVideo: (0 << 16) | 480, xScale: 0x0000_0400, yScale: 0x0000_0400, iters: 250 },
  { name: 'vi_8888_2x1',            ctrl: 0x303,       width: 320, hVideo: (0 << 16) | 640, vVideo: (0 << 16) | 480, xScale: 0x0000_0200, yScale: 0x0000_0400, iters: 150 },
  { name: 'vi_8888_scaled',         ctrl: 0x303,       width: 320, hVideo: (0 << 16) | 585, vVideo: (0 << 16) | 426, xScale: 0x0180_0233, yScale: 0x0100_0466, iters: 150 },
];

function runViMode(core, mode) {
  const rom = makeViRom(mode.ctrl, mode.width, mode.hVideo, mode.vVideo, mode.xScale, mode.yScale, 0x0010_0000);
  const ptr = core.oc_checkpoint_alloc_sized(rom.byteLength);
  assert(ptr !== 0, 'rom alloc failed');
  new Uint8Array(core.memory.buffer, ptr, rom.byteLength).set(rom);
  const m = core.oc_load_cart(ptr, rom.byteLength, 4);
  core.oc_checkpoint_free_sized(ptr, rom.byteLength);
  assert(m !== 0, 'oc_load_cart failed');

  // Run enough instructions to write all VI registers
  for (let i = 0; i < 64; i++) assert.equal(core.oc_step(m), 0, 'oc_step failed during VI setup');
  assert.equal(core.oc_vi_meta(m, 2) >>> 0, mode.ctrl, `${mode.name}: VI_CTRL not written`);

  // Fill framebuffer at 0x0010_0000 with deterministic non-trivial pattern
  const ramPtr = core.oc_ram_ptr_mut(m) >>> 0;
  const bpp = (mode.ctrl & 3) === 3 ? 4 : 2;
  const fbBytes = Math.max(320 * 240 * 4, mode.width * 480 * bpp);
  const fb = new Uint8Array(core.memory.buffer, ramPtr + 0x0010_0000, fbBytes);
  const rng = makeRng(0x9988_7766);
  for (let i = 0; i < fb.length; i += 4) {
    const v = rng();
    fb[i] = v & 0xff;
    fb[i + 1] = (v >>> 8) & 0xff;
    fb[i + 2] = (v >>> 16) & 0xff;
    fb[i + 3] = (v >>> 24) & 0xff;
  }

  // Warmup 2 scanouts
  core.oc_vi_scan_now(m);
  core.oc_vi_scan_now(m);
  const t0 = performance.now();
  for (let i = 0; i < mode.iters; i++) {
    core.oc_vi_scan_now(m);
  }
  const ms = performance.now() - t0;
  const w = core.oc_video_width(m) >>> 0;
  const h = core.oc_video_height(m) >>> 0;
  const pPtr = core.oc_video_picture(m) >>> 0;
  const rgba = new Uint8Array(core.memory.buffer, pPtr, w * h * 4).slice();
  // Verify non-black output
  let nonZeroRgb = 0;
  for (let i = 0; i < rgba.length; i += 256) if (rgba[i] !== 0 || rgba[i + 1] !== 0 || rgba[i + 2] !== 0) nonZeroRgb++;
  assert(nonZeroRgb > 10, `${mode.name}: VI scanout produced blank frame!`);
  core.oc_free(m);
  return { ms, w, h, rgba };
}

// ---------------------------------------------------------------------------
// Benchmark Registry & Interleaved A/B Runner
// ---------------------------------------------------------------------------
const cmd1c = buildScene1cTexShadeZ();
const cmd2c = buildScene2cFogXluTrilinear();
const cmdGen = buildSceneGenericCombiner();
const cmdRect = buildSceneRectCopyTmem();
const cmdTmem = buildSceneTmemUploads();

const rdpScenes = [
  { name: '1c_tex_shade_z_aa',    cmds: cmd1c,   workers: 1, repeat: 8 },
  { name: '2c_fog_xlu_trilinear', cmds: cmd2c,   workers: 1, repeat: 6 },
  { name: 'generic_combiner',     cmds: cmdGen,  workers: 1, repeat: 6 },
  { name: 'rect_copy_tmem',       cmds: cmdRect, workers: 1, repeat: 4 },
  { name: 'tmem_uploads',         cmds: cmdTmem, workers: 1, repeat: 80 },
  { name: 'parallel_4w_band',     cmds: cmd2c,   workers: 4, repeat: 6 },
];

// Verify parallel 4-worker merged output matches 1-worker reference on both Base and Cand
{
  const ref1A = runWorkerCmds(baseCore, cmd2c, 1, 1);
  const par4A = runWorkerCmds(baseCore, cmd2c, 4, 1);
  assertBuffersExact('base 4w vs 1w color', ref1A.colorOut, par4A.colorOut);
  assertBuffersExact('base 4w vs 1w zbuf', ref1A.zOut, par4A.zOut);
  assertBuffersExact('base 4w vs 1w hidC', ref1A.hidCOut, par4A.hidCOut);
  assertBuffersExact('base 4w vs 1w hidZ', ref1A.hidZOut, par4A.hidZOut);

  const ref1B = runWorkerCmds(candCore, cmd2c, 1, 1);
  const par4B = runWorkerCmds(candCore, cmd2c, 4, 1);
  assertBuffersExact('cand 4w vs 1w color', ref1B.colorOut, par4B.colorOut);
  assertBuffersExact('cand 4w vs 1w zbuf', ref1B.zOut, par4B.zOut);
  assertBuffersExact('cand 4w vs 1w hidC', ref1B.hidCOut, par4B.hidCOut);
  assertBuffersExact('cand 4w vs 1w hidZ', ref1B.hidZOut, par4B.hidZOut);
}

const results = [];

for (const sc of rdpScenes) {
  if (only && !sc.name.includes(only)) continue;
  // Warmup both thoroughly so V8 TurboFan finishes background tier-up before round 0
  runWorkerCmds(baseCore, sc.cmds, sc.workers, 3);
  runWorkerCmds(candCore, sc.cmds, sc.workers, 3);
  await new Promise((r) => setTimeout(r, 30));
  runWorkerCmds(baseCore, sc.cmds, sc.workers, 2);
  runWorkerCmds(candCore, sc.cmds, sc.workers, 2);
  const timesA = [];
  const timesB = [];
  for (let r = 0; r < rounds; r++) {
    const first = (r & 1) === 0 ? 'A' : 'B';
    const resA = first === 'A' ? runWorkerCmds(baseCore, sc.cmds, sc.workers, sc.repeat) : null;
    const resB = runWorkerCmds(candCore, sc.cmds, sc.workers, sc.repeat);
    const resA2 = first === 'A' ? resA : runWorkerCmds(baseCore, sc.cmds, sc.workers, sc.repeat);
    assertBuffersExact(`${sc.name} r${r} color`, resA2.colorOut, resB.colorOut);
    assertBuffersExact(`${sc.name} r${r} zbuf`, resA2.zOut, resB.zOut);
    assertBuffersExact(`${sc.name} r${r} hidC`, resA2.hidCOut, resB.hidCOut);
    assertBuffersExact(`${sc.name} r${r} hidZ`, resA2.hidZOut, resB.hidZOut);
    if (sc.workers > 1 || resA2.dirtyC !== 0n) {
      assert.equal(resA2.dirtyC, resB.dirtyC, `${sc.name} r${r} dirtyC mismatch`);
    } else {
      assert(resB.dirtyC !== 0n, `${sc.name} r${r} 1-worker candidate must mark dirtyC strips`);
    }
    if (sc.workers > 1 || resA2.dirtyZ !== 0n) {
      assert.equal(resA2.dirtyZ, resB.dirtyZ, `${sc.name} r${r} dirtyZ mismatch`);
    }
    // Ensure scene actually drew non-zero pixels
    let nonZero = 0;
    for (let i = 0; i < resB.colorOut.length; i += 257) if (resB.colorOut[i] !== 0) nonZero++;
    assert(nonZero > 10, `${sc.name} rendered blank buffer!`);
    timesA.push(resA2.ms);
    timesB.push(resB.ms);
  }
  results.push({ name: sc.name, group: 'rdp', a: median(timesA), b: median(timesB) });
}

for (const mode of VI_MODES) {
  if (only && !mode.name.includes(only)) continue;
  runViMode(baseCore, { ...mode, iters: 40 });
  runViMode(candCore, { ...mode, iters: 40 });
  await new Promise((r) => setTimeout(r, 25));
  const timesA = [];
  const timesB = [];
  for (let r = 0; r < rounds; r++) {
    const first = (r & 1) === 0 ? 'A' : 'B';
    const resA = first === 'A' ? runViMode(baseCore, mode) : null;
    const resB = runViMode(candCore, mode);
    const resA2 = first === 'A' ? resA : runViMode(baseCore, mode);
    assert.equal(resA2.w, resB.w, `${mode.name} width mismatch`);
    assert.equal(resA2.h, resB.h, `${mode.name} height mismatch`);
    assertBuffersExact(`${mode.name} r${r} rgba`, resA2.rgba, resB.rgba);
    timesA.push(resA2.ms);
    timesB.push(resB.ms);
  }
  results.push({ name: mode.name, group: 'vi', a: median(timesA), b: median(timesB) });
}

if (results.length === 0) {
  throw new Error(`--only=${only} matched no benchmark scenes`);
}

// Report table (note: parallel_4w_band measures total sequential band CPU work across 4 worker instances)
console.log(`\n=== Long Couch 64 R2 Software RDP + TMEM + Parallel + VI A/B (${rounds} rounds, all-round bit-exact) ===`);
console.log(`Base: ${basePath}`);
console.log(`Cand: ${candPath}\n`);
console.log(`${'Scene'.padEnd(24)} ${'Base (ms)'.padStart(10)} ${'Cand (ms)'.padStart(10)} ${'Time Δ'.padStart(10)} ${'Speedup'.padStart(9)}`);
console.log('-'.repeat(68));
function summarizeGroup(label, rows) {
  let logSum = 0;
  let count = 0;
  for (const r of rows) {
    if (r.a > 0 && r.b > 0) {
      logSum += Math.log(r.a / r.b);
      count++;
    }
  }
  if (count === 0) return;
  const ratio = Math.exp(logSum / count);
  const timeSavedPct = (1 - 1 / ratio) * 100;
  console.log(
    `${label.padEnd(24)} ${''.padStart(10)} ${''.padStart(10)} ${((timeSavedPct >= 0 ? '+' : '') + timeSavedPct.toFixed(2) + '%').padStart(10)} ${(ratio.toFixed(2) + 'x').padStart(9)}`,
  );
}
for (const r of results) {
  const ratio = r.b > 0 ? r.a / r.b : 0;
  console.log(`${r.name.padEnd(24)} ${r.a.toFixed(2).padStart(10)} ${r.b.toFixed(2).padStart(10)} ${fmtDelta(r.a, r.b).padStart(10)} ${(ratio.toFixed(2) + 'x').padStart(9)}`);
}
console.log('-'.repeat(68));
summarizeGroup('RDP/TMEM geomean', results.filter((r) => r.group === 'rdp'));
summarizeGroup('VI scanout geomean', results.filter((r) => r.group === 'vi'));
summarizeGroup('Overall geomean', results);

// Wasm size report
const baseGz = gzipSync(baseBytes, { level: 9 }).byteLength;
const candGz = gzipSync(candBytes, { level: 9 }).byteLength;
const baseBr = brotliCompressSync(baseBytes, { params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength;
const candBr = brotliCompressSync(candBytes, { params: { [zlibConstants.BROTLI_PARAM_QUALITY]: 11 } }).byteLength;
console.log('\n=== Wasm Size Delta ===');
console.log(`Raw:    ${baseBytes.byteLength.toLocaleString()} B -> ${candBytes.byteLength.toLocaleString()} B (${candBytes.byteLength - baseBytes.byteLength >= 0 ? '+' : ''}${(candBytes.byteLength - baseBytes.byteLength).toLocaleString()} B)`);
console.log(`Gzip-9: ${baseGz.toLocaleString()} B -> ${candGz.toLocaleString()} B (${candGz - baseGz >= 0 ? '+' : ''}${(candGz - baseGz).toLocaleString()} B)`);
console.log(`Brotli: ${baseBr.toLocaleString()} B -> ${candBr.toLocaleString()} B (${candBr - baseBr >= 0 ? '+' : ''}${(candBr - baseBr).toLocaleString()} B)`);
