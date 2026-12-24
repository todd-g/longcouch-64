#!/usr/bin/env node
// Pure Node.js interleaved A/B CPU & GC microbenchmark for Long Couch 64's
// WebGL2 RDP renderer (`sdk/room/rust-rdp-webgl2.mts`) and N64 adapter
// (`sdk/room/rust-n64-adapter.mts`).
//
// Each build (base vs candidate) runs in its own isolated Node/V8 worker process
// to prevent V8 inline-cache polymorphism and heap cross-contamination, while the
// parent interleaves sample pairs (A,B / B,A / ...) sequentially with zero contention.
//
// Usage:
//   node --expose-gc benchmark/webgl2-cpu.mjs --base /path/to/base-dist --cand ./dist --pairs 7
//   node --expose-gc benchmark/webgl2-cpu.mjs --base /path/to/base-dist --only split4p_3d --pairs 5
//   node --expose-gc --cpu-prof benchmark/webgl2-cpu.mjs --profile split4p_3d --iters 400

import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { performance, PerformanceObserver } from 'node:perf_hooks';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { cartridgeImage } from '../sunset/cartridge.mjs';

const ROOT = resolve(import.meta.dirname, '..');

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Checksum64 {
  constructor() {
    this.h1 = 0x811c9dc5 >>> 0;
    this.h2 = 0x01000193 >>> 0;
  }
  i32(v) {
    const x = v | 0;
    this.h1 = Math.imul((this.h1 ^ x) >>> 0, 0x01000193) >>> 0;
    this.h2 = Math.imul((this.h2 ^ Math.imul(x, 0x9e3779b1)) >>> 0, 0x85ebca6b) >>> 0;
    this.h2 = ((this.h2 << 13) | (this.h2 >>> 19)) >>> 0;
  }
  f32(v) {
    _f32Tmp[0] = Math.fround(v);
    this.i32(_u32Tmp[0]);
  }
  i32Slice(arr, off, len) {
    this.i32(len);
    for (let i = 0; i < len; i++) this.i32(arr[off + i]);
  }
  u16Slice(arr, off, len) {
    this.i32(len);
    for (let i = 0; i < len; i++) this.i32(arr[off + i]);
  }
  u8Slice(arr, off, len) {
    this.i32(len);
    for (let i = 0; i < len; i++) this.i32(arr[off + i]);
  }
  f32Slice(arr, off, len) {
    this.i32(len);
    const u32 = new Uint32Array(arr.buffer, arr.byteOffset + off * 4, len);
    for (let i = 0; i < len; i++) this.i32(u32[i]);
  }
  hex() {
    return `${this.h1.toString(16).padStart(8, '0')}${this.h2.toString(16).padStart(8, '0')}`;
  }
}
const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);

const GL_CONSTS = {
  VERTEX_SHADER: 0x8b31,
  FRAGMENT_SHADER: 0x8b30,
  COMPILE_STATUS: 0x8b81,
  LINK_STATUS: 0x8b82,
  MAX_TEXTURE_SIZE: 0x0d33,
  TEXTURE0: 0x84c0,
  TEXTURE1: 0x84c1,
  TEXTURE2: 0x84c2,
  TEXTURE3: 0x84c3,
  TEXTURE4: 0x84c4,
  TEXTURE_2D: 0x0de1,
  TEXTURE_2D_ARRAY: 0x8c1a,
  TEXTURE_MIN_FILTER: 0x2801,
  TEXTURE_MAG_FILTER: 0x2800,
  TEXTURE_WRAP_S: 0x2802,
  TEXTURE_WRAP_T: 0x2803,
  NEAREST: 0x2600,
  LINEAR: 0x2601,
  CLAMP_TO_EDGE: 0x812f,
  RGBA8: 0x8058,
  RGBA32I: 0x8d82,
  R16UI: 0x8234,
  RGBA: 0x1908,
  RGBA_INTEGER: 0x8d99,
  RED_INTEGER: 0x8d94,
  INT: 0x1404,
  UNSIGNED_SHORT: 0x1403,
  UNSIGNED_BYTE: 0x1401,
  FLOAT: 0x1406,
  ARRAY_BUFFER: 0x8892,
  STREAM_DRAW: 0x88e0,
  FRAMEBUFFER: 0x8d40,
  READ_FRAMEBUFFER: 0x8ca8,
  DRAW_FRAMEBUFFER: 0x8ca9,
  RENDERBUFFER: 0x8d41,
  COLOR_ATTACHMENT0: 0x8ce0,
  DEPTH_ATTACHMENT: 0x8d00,
  DEPTH_COMPONENT24: 0x81a6,
  COLOR_BUFFER_BIT: 0x4000,
  DEPTH_BUFFER_BIT: 0x0100,
  SCISSOR_TEST: 0x0c11,
  DEPTH_TEST: 0x0b71,
  BLEND: 0x0be2,
  ALWAYS: 0x0207,
  LESS: 0x0201,
  LEQUAL: 0x0203,
  SRC_ALPHA: 0x0302,
  ONE_MINUS_SRC_ALPHA: 0x0303,
  ONE: 1,
  ZERO: 0,
  TRIANGLES: 4,
  UNPACK_ALIGNMENT: 0x0cf5,
};

function makeMockCanvas(verify) {
  let nextId = 1;
  let activeTex = 0x84c0;
  const hash = verify ? new Checksum64() : null;
  const counters = {
    drawArrays: 0,
    verts: 0,
    texUploads: 0,
    bufUploads: 0,
    fboBinds: 0,
    clears: 0,
    blits: 0,
  };
  let nextUniformId = 1;
  const uniformIds = new Map();

  const gl = verify
    ? {
        ...GL_CONSTS,
        isContextLost: () => false,
        createShader: () => ({ id: nextId++ }),
        shaderSource: () => {},
        compileShader: () => {},
        getShaderParameter: () => true,
        deleteShader: () => {},
        createProgram: () => ({ id: nextId++ }),
        attachShader: () => {},
        linkProgram: () => {},
        getProgramParameter: () => true,
        deleteProgram: () => {},
        getUniformLocation: (_p, name) => {
          let id = uniformIds.get(name);
          if (!id) {
            id = nextUniformId++;
            uniformIds.set(name, id);
          }
          return { id, name };
        },
        getParameter: (p) => (p === 0x0d33 ? 4096 : 0),
        createTexture: () => ({ id: nextId++ }),
        deleteTexture: (t) => { hash.i32(1); hash.i32(t ? t.id : 0); },
        activeTexture: (u) => { activeTex = u; hash.i32(2); hash.i32(u); },
        bindTexture: (target, tex) => { hash.i32(3); hash.i32(target); hash.i32(tex ? tex.id : 0); },
        texParameteri: () => {},
        texStorage2D: (t, l, fmt, w, h) => { hash.i32(4); hash.i32(t); hash.i32(l); hash.i32(fmt); hash.i32(w); hash.i32(h); },
        texStorage3D: () => {},
        texImage2D: (_t, _l, _ifmt, w, h, _b, _f, _ty, src) => {
          counters.texUploads++;
          hash.i32(5); hash.i32(activeTex); hash.i32(w); hash.i32(h);
          if (src instanceof Uint8Array) hash.u8Slice(src, 0, src.length);
        },
        texSubImage2D: (_t, _lvl, x, y, w, h, fmt, type, src, srcOffset = 0) => {
          counters.texUploads++;
          hash.i32(6); hash.i32(activeTex); hash.i32(x); hash.i32(y); hash.i32(w); hash.i32(h); hash.i32(fmt); hash.i32(type);
          if (src instanceof Int32Array) hash.i32Slice(src, srcOffset, w * h * 4);
          else if (src instanceof Uint16Array) hash.u16Slice(src, srcOffset, w * h);
          else if (src instanceof Uint8Array) hash.u8Slice(src, srcOffset, w * h * 4);
        },
        texSubImage3D: () => {},
        pixelStorei: (p, v) => { hash.i32(7); hash.i32(p); hash.i32(v); },
        createFramebuffer: () => ({ id: nextId++ }),
        deleteFramebuffer: (f) => { hash.i32(8); hash.i32(f ? f.id : 0); },
        bindFramebuffer: (target, fbo) => { counters.fboBinds++; hash.i32(9); hash.i32(target); hash.i32(fbo ? fbo.id : 0); },
        framebufferTexture2D: (t, a, tt, tex, l) => { hash.i32(10); hash.i32(t); hash.i32(a); hash.i32(tt); hash.i32(tex ? tex.id : 0); hash.i32(l); },
        framebufferRenderbuffer: (t, a, rt, rbo) => { hash.i32(11); hash.i32(t); hash.i32(a); hash.i32(rt); hash.i32(rbo ? rbo.id : 0); },
        blitFramebuffer: (sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, mask, filter) => {
          counters.blits++;
          hash.i32(12);
          hash.i32(sx0); hash.i32(sy0); hash.i32(sx1); hash.i32(sy1);
          hash.i32(dx0); hash.i32(dy0); hash.i32(dx1); hash.i32(dy1);
          hash.i32(mask); hash.i32(filter);
        },
        createRenderbuffer: () => ({ id: nextId++ }),
        deleteRenderbuffer: (r) => { hash.i32(13); hash.i32(r ? r.id : 0); },
        bindRenderbuffer: () => {},
        renderbufferStorage: (t, fmt, w, h) => { hash.i32(14); hash.i32(t); hash.i32(fmt); hash.i32(w); hash.i32(h); },
        createVertexArray: () => ({ id: nextId++ }),
        deleteVertexArray: () => {},
        bindVertexArray: (v) => { hash.i32(15); hash.i32(v ? v.id : 0); },
        createBuffer: () => ({ id: nextId++ }),
        deleteBuffer: () => {},
        bindBuffer: (t, b) => { hash.i32(16); hash.i32(t); hash.i32(b ? b.id : 0); },
        bufferData: () => {},
        bufferSubData: (_target, offset, data, srcOff, len) => {
          counters.bufUploads++;
          hash.i32(17); hash.i32(offset); hash.i32(len);
          if (data instanceof Float32Array) hash.f32Slice(data, srcOff, len);
        },
        enableVertexAttribArray: () => {},
        vertexAttribPointer: () => {},
        useProgram: (p) => { hash.i32(18); hash.i32(p ? p.id : 0); },
        uniform1i: (loc, v) => { hash.i32(19); hash.i32(loc ? loc.id : 0); hash.i32(v); },
        uniform2f: (loc, a, b) => { hash.i32(20); hash.i32(loc ? loc.id : 0); hash.f32(a); hash.f32(b); },
        uniform4i: (loc, a, b, c, d) => { hash.i32(21); hash.i32(loc ? loc.id : 0); hash.i32(a); hash.i32(b); hash.i32(c); hash.i32(d); },
        viewport: (x, y, w, h) => { hash.i32(22); hash.i32(x); hash.i32(y); hash.i32(w); hash.i32(h); },
        enable: (cap) => { hash.i32(23); hash.i32(cap); },
        disable: (cap) => { hash.i32(24); hash.i32(cap); },
        depthFunc: (fn) => { hash.i32(25); hash.i32(fn); },
        depthMask: (flag) => { hash.i32(26); hash.i32(flag ? 1 : 0); },
        blendFunc: (s, d) => { hash.i32(27); hash.i32(s); hash.i32(d); },
        scissor: (x, y, w, h) => { hash.i32(28); hash.i32(x); hash.i32(y); hash.i32(w); hash.i32(h); },
        clearColor: (r, g, b, a) => { hash.i32(29); hash.f32(r); hash.f32(g); hash.f32(b); hash.f32(a); },
        clearDepth: (d) => { hash.i32(30); hash.f32(d); },
        clear: (mask) => { counters.clears++; hash.i32(31); hash.i32(mask); },
        drawArrays: (mode, first, count) => { counters.drawArrays++; counters.verts += count; hash.i32(32); hash.i32(mode); hash.i32(first); hash.i32(count); },
        flush: () => {},
        getExtension: () => null,
      }
    : {
        ...GL_CONSTS,
        isContextLost: () => false,
        createShader: () => ({ id: nextId++ }),
        shaderSource: () => {},
        compileShader: () => {},
        getShaderParameter: () => true,
        deleteShader: () => {},
        createProgram: () => ({ id: nextId++ }),
        attachShader: () => {},
        linkProgram: () => {},
        getProgramParameter: () => true,
        deleteProgram: () => {},
        getUniformLocation: (_p, name) => ({ id: nextUniformId++, name }),
        getParameter: (p) => (p === 0x0d33 ? 4096 : 0),
        createTexture: () => ({ id: nextId++ }),
        deleteTexture: () => {},
        activeTexture: (u) => { activeTex = u; },
        bindTexture: () => {},
        texParameteri: () => {},
        texStorage2D: () => {},
        texStorage3D: () => {},
        texImage2D: () => { counters.texUploads++; },
        texSubImage2D: () => { counters.texUploads++; },
        texSubImage3D: () => {},
        pixelStorei: () => {},
        createFramebuffer: () => ({ id: nextId++ }),
        deleteFramebuffer: () => {},
        bindFramebuffer: () => { counters.fboBinds++; },
        framebufferTexture2D: () => {},
        framebufferRenderbuffer: () => {},
        blitFramebuffer: () => { counters.blits++; },
        createRenderbuffer: () => ({ id: nextId++ }),
        deleteRenderbuffer: () => {},
        bindRenderbuffer: () => {},
        renderbufferStorage: () => {},
        createVertexArray: () => ({ id: nextId++ }),
        deleteVertexArray: () => {},
        bindVertexArray: () => {},
        createBuffer: () => ({ id: nextId++ }),
        deleteBuffer: () => {},
        bindBuffer: () => {},
        bufferData: () => {},
        bufferSubData: () => { counters.bufUploads++; },
        enableVertexAttribArray: () => {},
        vertexAttribPointer: () => {},
        useProgram: () => {},
        uniform1i: () => {},
        uniform2f: () => {},
        uniform4i: () => {},
        viewport: () => {},
        enable: () => {},
        disable: () => {},
        depthFunc: () => {},
        depthMask: () => {},
        blendFunc: () => {},
        scissor: () => {},
        clearColor: () => {},
        clearDepth: () => {},
        clear: () => { counters.clears++; },
        drawArrays: (_m, _f, count) => { counters.drawArrays++; counters.verts += count; },
        flush: () => {},
        getExtension: () => null,
      };

  const canvas = {
    width: 640,
    height: 480,
    isConnected: true,
    getContext: (id) => (id === 'webgl2' ? gl : null),
  };

  return { canvas, hash, counters };
}

// ============================================================================
// Packet builders
// ============================================================================

function packWords(words) {
  const buf = new ArrayBuffer(words.length * 8);
  const view = new DataView(buf);
  for (let i = 0; i < words.length; i++) {
    view.setBigUint64(i * 8, words[i], true);
  }
  return new Uint8Array(buf);
}

function u64(hi, lo) {
  return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
}

function pktInitState(opts = {}) {
  const cycle = BigInt(opts.cycleMode ?? 0) << 52n;
  const persp = opts.persp ? 1n << 51n : 0n;
  const bilerp = opts.bilerp ? (1n << 43n) | (1n << 45n) : 0n;
  const zBits = (opts.zCmp ? 1n << 4n : 0n) | (opts.zUpd ? 1n << 5n : 0n);
  const zMode = BigInt(opts.zMode ?? 0) << 10n;
  const forceBlend = opts.forceBlend ? 1n << 14n : 0n;
  const blendSel = BigInt(opts.blendSel ?? 0);
  const om = cycle | persp | bilerp | zBits | zMode | forceBlend | blendSel;
  const scXlo = BigInt((opts.scXlo ?? 0) << 2);
  const scYlo = BigInt((opts.scYlo ?? 0) << 2);
  const scXhi = BigInt((opts.scXhi ?? 320) << 2);
  const scYhi = BigInt((opts.scYhi ?? 240) << 2);
  const scissor = (scXlo << 44n) | (scYlo << 32n) | (scXhi << 12n) | scYhi;
  const words = [(2n << 62n) | (opts.includeTmem ? 1n : 0n)];
  const regs = new Array(29).fill(0n);
  regs[0] = om;
  regs[1] = opts.combine ?? 0n;
  regs[2] = scissor;
  regs[3] = opts.prim ?? 0x0000_0000_ffff_ffffn;
  regs[4] = opts.envFog ?? 0x8080_80ff_4040_40ffn;
  regs[5] = BigInt(opts.fill ?? 0xfffcfffc) | (BigInt(opts.blend ?? 0x80808080) << 32n);
  regs[6] = BigInt(opts.maskImage ?? 0);
  for (let t = 0; t < 8; t++) {
    const shift = opts.tileSeed ?? 0;
    regs[12 + t] = u64((0 << 21) | (2 << 19) | (8 << 9) | ((t * 32 + shift) & 0x1ff), (t << 24) | (5 << 14) | (5 << 4));
    regs[20 + t] = u64((127 << 4), (127 << 12));
  }
  regs[28] = BigInt(opts.prims ?? 0);
  words.push(...regs);
  if (opts.includeTmem) {
    const seed = opts.tmemSeed ?? 1;
    for (let k = 0; k < 512; k++) {
      const v = (k * 0x1021 + seed * 0x3371) >>> 0;
      words.push(u64(v ^ 0x55aa1234, v));
    }
  }
  return words;
}

function cmdSetOtherModes(om0, om1) {
  return u64((0x2f << 24) | (om0 & 0x00ff_ffff), om1);
}

function cmdSetCombine(c0, c1) {
  return u64((0x3c << 24) | (c0 & 0x00ff_ffff), c1);
}

function cmdSetScissor(x0, y0, x1, y1) {
  const hi = (0x2d << 24) | (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
  const lo = (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff);
  return u64(hi, lo);
}

function cmdSetTile(tile, fmt, size, line, tmem, pal, ct, mt, maskT, shiftT, cs, ms, maskS, shiftS) {
  const hi = (0x35 << 24) | ((fmt & 7) << 21) | ((size & 3) << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
  const lo =
    ((tile & 7) << 24) |
    ((pal & 15) << 20) |
    ((ct & 1) << 19) |
    ((mt & 1) << 18) |
    ((maskT & 15) << 14) |
    ((shiftT & 15) << 10) |
    ((cs & 1) << 9) |
    ((ms & 1) << 8) |
    ((maskS & 15) << 4) |
    (shiftS & 15);
  return u64(hi, lo);
}

function cmdSetTileSize(tile, slo, tlo, shi, thi) {
  const hi = (0x32 << 24) | ((slo & 0xfff) << 12) | (tlo & 0xfff);
  const lo = ((tile & 7) << 24) | ((shi & 0xfff) << 12) | (thi & 0xfff);
  return u64(hi, lo);
}

function cmdFillRect(x0, y0, x1, y1) {
  const hi = (0x36 << 24) | (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff);
  const lo = (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
  return u64(hi, lo);
}

function cmdTexRect(flip, x0, y0, x1, y1, tile, s, t, dsdx, dtdy) {
  const op = flip ? 0x25 : 0x24;
  const hi0 = (op << 24) | (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff);
  const lo0 = ((tile & 7) << 24) | (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
  const hi1 = ((s & 0xffff) << 16) | (t & 0xffff);
  const lo1 = ((dsdx & 0xffff) << 16) | (dtdy & 0xffff);
  return [u64(hi0, lo0), u64(hi1, lo1)];
}

function pktTmemPatch(tile, start, count, seed) {
  const dataWords = (count + 3) >>> 2;
  const hi = (1 << 30) | ((tile & 7) << 24);
  const lo = ((start & 0xfff) << 16) | (count & 0xfff);
  const words = [u64(hi, lo), u64((63 << 4), (63 << 12))];
  for (let k = 0; k < dataWords; k++) {
    const v = (k * 0x2451 + seed * 0x1937) >>> 0;
    words.push(u64(v ^ 0x13579bdf, v));
  }
  return words;
}

function pktFbToTmem(srcFbBase, srcFbW, tile = 0) {
  const hdr = (3n << 62n) | (BigInt(tile & 7) << 56n) | (BigInt(srcFbBase & 0x00ff_ffff) << 32n) | BigInt(srcFbBase & 0x00ff_ffff);
  const sz = u64(63 << 4, 63 << 12);
  const dims = (BigInt(srcFbW & 0x7ff) << 48n) | (BigInt(srcFbW & 0x7ff) << 32n) | 16n;
  const sizeDxt = (16n << 48n) | (16n << 32n);
  return [hdr, sz, dims, sizeDxt, 0n, 0n];
}

function cmdTriangle(op, rng, xMin, xMax, yMin, yMax, opts = {}) {
  const hTotal = Math.max(4, Math.floor(rng() * 38) + 4);
  const yh = Math.min(yMax - 4, yMin + Math.floor(rng() * Math.max(1, yMax - yMin - hTotal)));
  const ym = yh + Math.max(1, Math.floor(hTotal * (0.25 + rng() * 0.5)));
  const yl = Math.min(yMax, yh + hTotal);
  const flip = rng() < 0.5 ? 1 : 0;
  const tile = Math.floor(rng() * 8) & 7;
  const xBase = xMin + 4 + rng() * Math.max(4, xMax - xMin - 24);
  const spread = 6 + rng() * 28;
  const xh = Math.round((flip ? xBase : xBase + spread) * 65536);
  const xm = Math.round((flip ? xBase + spread : xBase) * 65536);
  const xl = Math.round((xBase + spread * 0.5) * 65536);
  const dxhdy = Math.round((rng() - 0.5) * 2.0 * 65536);
  const dxmdy = Math.round((rng() - 0.5) * 2.5 * 65536);
  const dxldy = Math.round((rng() - 0.5) * 2.5 * 65536);

  const w0Hi = (op << 24) | (flip ? 0x0080_0000 : 0) | ((tile & 7) << 16) | ((yl * 4) & 0x3fff);
  const w0Lo = (((ym * 4) & 0x3fff) << 16) | ((yh * 4) & 0x3fff);
  const out = [
    u64(w0Hi, w0Lo),
    u64(xl & 0x0fff_ffff, (dxldy << 2) & 0xffff_fffc),
    u64(xh & 0x0fff_ffff, (dxhdy << 2) & 0xffff_fffc),
    u64(xm & 0x0fff_ffff, (dxmdy << 2) & 0xffff_fffc),
  ];
  if (op & 4) {
    for (let k = 0; k < 8; k++) {
      out.push(u64((0x0080_0060 + k * 0x0101) >>> 0, (0x0040_00ff + k * 0x0202) >>> 0));
    }
  }
  if (op & 2) {
    for (let k = 0; k < 8; k++) {
      out.push(u64((0x0100_0200 + k * 0x0040) >>> 0, (0x7fff_0000 - k * 0x0100) >>> 0));
    }
  }
  if (op & 1) {
    const clipZ = opts.forceZClip === true;
    const z0 = clipZ ? 0x7ff0_0000 : (0x1000_0000 + Math.floor(rng() * 0x4000_0000)) | 0;
    const dzdx = clipZ ? 0x0200_0000 : ((rng() - 0.5) * 0x0020_0000) | 0;
    const dzde = clipZ ? 0x0300_0000 : ((rng() - 0.5) * 0x0020_0000) | 0;
    const dzdy = clipZ ? 0x0280_0000 : ((rng() - 0.5) * 0x0020_0000) | 0;
    out.push(u64(z0, dzdx), u64(dzde, dzdy));
  }
  return out;
}

const VI_META = {
  origin: 0x300000,
  width: 320,
  ctrl: 0x00000302,
  hVideo: (108 << 16) | 748,
  vVideo: (37 << 16) | 517,
  xScale: 0x0000_0200,
  yScale: 0x0000_0400,
};

function buildSplit4pFixture() {
  const rng = mulberry32(0x4a11ce01);
  const cBase = 0x300000;
  const zBases = [0x200000, 0x220000, 0x240000, 0x260000];
  const quads = [
    [0, 0, 160, 120],
    [160, 0, 320, 120],
    [0, 120, 160, 240],
    [160, 120, 320, 240],
  ];
  const combTexShade2c = u64((1 << 20) | (4 << 15) | (1 << 12) | (4 << 9) | (0 << 5) | 0, (0 << 28) | (0 << 24));
  const combTex1c = u64((1 << 5) | 4, (3 << 24) | 5);
  const combShade1c = u64((4 << 5) | 3, (5 << 24) | 0);

  // Pack all batches into one shared ArrayBuffer (mirroring Wasm linear memory)
  const rawBatches = [];
  let primCounter = 0;

  rawBatches.push({
    words: [
      ...pktInitState({ cycleMode: 3, fill: 0x00010001, maskImage: zBases[0], prims: primCounter }),
      cmdFillRect(0, 0, 319, 239),
    ],
    cBase, zBase: 0, hasZ: false, fbW: 320, rows: 240,
  });
  primCounter++;

  for (let q = 0; q < 4; q++) {
    const [x0, y0, x1, y1] = quads[q];
    const zb = zBases[q];

    rawBatches.push({
      words: [
        ...pktInitState({ cycleMode: 3, fill: 0xfffcfffc, maskImage: zb, prims: primCounter }),
        cmdFillRect(x0, y0, x1 - 1, y1 - 1),
      ],
      cBase: zb, zBase: 0, hasZ: false, fbW: 320, rows: 240,
    });
    primCounter++;

    const skyWords = [
      ...pktInitState({
        cycleMode: 0, zCmp: false, zUpd: false, combine: combShade1c,
        scXlo: x0, scYlo: y0, scXhi: x1, scYhi: y1, maskImage: zb, prims: primCounter,
      }),
    ];
    for (let t = 0; t < 8; t++) {
      skyWords.push(...cmdTriangle(0x0c, rng, x0, x1, y0, y1));
      primCounter++;
    }
    rawBatches.push({ words: skyWords, cBase, zBase: 0, hasZ: false, fbW: 320, rows: 240 });

    const w3d = [
      ...pktInitState({
        cycleMode: 1, persp: true, bilerp: true, zCmp: true, zUpd: true,
        combine: combTexShade2c, scXlo: x0, scYlo: y0, scXhi: x1, scYhi: y1,
        maskImage: zb, prims: primCounter, includeTmem: q === 0, tmemSeed: q + 1,
      }),
    ];
    for (let t = 0; t < 140; t++) {
      if (t === 50) {
        w3d.push(cmdSetOtherModes((0 << 20) | (1 << 19) | (1 << 11) | (1 << 13), (3 << 10) | (1 << 4) | (1 << 5)));
        w3d.push(cmdSetCombine(Number((combTex1c >> 32n) & 0xffffffffn), Number(combTex1c & 0xffffffffn)));
      } else if (t === 95) {
        w3d.push(cmdSetOtherModes((0 << 20) | (1 << 19) | (1 << 11) | (1 << 13), (1 << 14) | (1 << 22) | (1 << 4)));
      } else if (t === 115) {
        w3d.push(cmdSetCombine(Number((combShade1c >> 32n) & 0xffffffffn), Number(combShade1c & 0xffffffffn)));
      }
      const op = t < 95 ? 0x0f : t < 115 ? 0x0b : 0x0d;
      w3d.push(...cmdTriangle(op, rng, x0, x1, y0, y1, { forceZClip: t % 23 === 0 }));
      primCounter++;
    }
    rawBatches.push({ words: w3d, cBase, zBase: zb, hasZ: true, fbW: 320, rows: 240 });

    const hudWords = [
      ...pktInitState({
        cycleMode: 0, zCmp: false, zUpd: false, combine: combTex1c,
        scXlo: x0, scYlo: y0, scXhi: x1, scYhi: y1, maskImage: zb, prims: primCounter,
      }),
    ];
    for (let r = 0; r < 6; r++) {
      const rx = x0 + 4 + r * 20;
      const ry = y0 + 4;
      hudWords.push(...cmdTexRect(r % 2 === 1, rx, ry, rx + 16, ry + 12, r & 7, 0, 0, 1024, 1024));
      primCounter++;
    }
    rawBatches.push({ words: hudWords, cBase, zBase: 0, hasZ: false, fbW: 320, rows: 240 });
  }

  // Pack into one shared ArrayBuffer (just like Wasm linear memory)
  const totalWords = rawBatches.reduce((acc, b) => acc + b.words.length, 0);
  const sharedBuf = new ArrayBuffer(totalWords * 8);
  const dv = new DataView(sharedBuf);
  let wordOff = 0;
  const batches = rawBatches.map((b) => {
    const byteOff = wordOff * 8;
    for (let i = 0; i < b.words.length; i++) dv.setBigUint64(byteOff + i * 8, b.words[i], true);
    wordOff += b.words.length;
    return {
      bytes: new Uint8Array(sharedBuf, byteOff, b.words.length * 8),
      cBase: b.cBase,
      zBase: b.zBase,
      hasZ: b.hasZ,
      fbW: b.fbW,
      rows: b.rows,
    };
  });

  return { batches, vi: VI_META };
}

function buildMixedStreamFixture() {
  const rng = mulberry32(0x5eed2222);
  const cBase = 0x300000;
  const zBase = 0x200000;
  const combUntex = u64((3 << 5) | 4, (5 << 24) | 0);
  const combTexNoise = u64((7 << 20) | (1 << 15) | (1 << 5) | 2, (1 << 28) | (6 << 24) | (6 << 15));
  const combTexSimple = u64((1 << 5) | 3, (0 << 24) | 0);

  const words = [
    ...pktInitState({
      cycleMode: 0, zCmp: true, zUpd: true, combine: combUntex,
      scXhi: 320, scYhi: 240, maskImage: zBase, includeTmem: true, tmemSeed: 7,
    }),
  ];
  for (let i = 0; i < 60; i++) words.push(...cmdTriangle(0x0d, rng, 0, 320, 0, 240));
  words.push(cmdSetOtherModes((1 << 20) | (1 << 19) | (1 << 16), (1 << 14) | (1 << 20) | (2 << 16) | (1 << 4) | (1 << 5) | 3));
  words.push(cmdSetCombine(Number((combTexNoise >> 32n) & 0xffffffffn), Number(combTexNoise & 0xffffffffn)));
  for (let i = 0; i < 60; i++) words.push(...cmdTriangle(0x0f, rng, 0, 320, 0, 240));
  words.push(cmdSetOtherModes(0, 0));
  words.push(cmdSetCombine(Number((combUntex >> 32n) & 0xffffffffn), Number(combUntex & 0xffffffffn)));
  for (let i = 0; i < 40; i++) {
    const x = (i * 17) % 280;
    const y = (i * 11) % 210;
    words.push(cmdFillRect(x, y, x + 24, y + 18));
  }
  words.push(cmdSetOtherModes(2 << 20, 1));
  for (let i = 0; i < 80; i++) {
    const x = (i * 13) % 280;
    const y = (i * 9) % 210;
    words.push(...cmdTexRect((i & 1) === 1, x, y, x + 31, y + 15, i & 7, 0, 0, 4096, 1024));
  }
  words.push(cmdSetOtherModes((0 << 20) | (1 << 11) | (1 << 13), (1 << 14) | (1 << 22)));
  words.push(cmdSetCombine(Number((combTexSimple >> 32n) & 0xffffffffn), Number(combTexSimple & 0xffffffffn)));
  for (let i = 0; i < 80; i++) {
    if ((i & 15) === 0) words.push(cmdSetScissor(0, 0, 320, 240));
    const x = (i * 19) % 290;
    const y = (i * 7) % 220;
    words.push(...cmdTexRect(false, x, y, x + 20, y + 20, i & 7, 32, 32, 1024, 1024));
  }
  const clearColor = packWords([
    ...pktInitState({ cycleMode: 3, fill: 0x00010001, maskImage: zBase }),
    cmdFillRect(0, 0, 319, 239),
  ]);
  const clearZ = packWords([
    ...pktInitState({ cycleMode: 3, fill: 0xfffcfffc, maskImage: zBase }),
    cmdFillRect(0, 0, 319, 239),
  ]);

  return { clearColor, clearZ, mainBatch: packWords(words), cBase, zBase, vi: VI_META };
}

function buildTmemTilesFixture() {
  const rng = mulberry32(0x711e5001);
  const cBase = 0x300000;
  const zBase = 0x200000;
  const combTex = u64((1 << 5) | 3, (0 << 24) | 0);

  const rawBatches = [];
  const w0 = [
    ...pktInitState({
      cycleMode: 0, bilerp: true, zCmp: true, zUpd: true, combine: combTex,
      scXhi: 320, scYhi: 240, maskImage: zBase, includeTmem: true, tmemSeed: 1,
    }),
  ];
  for (let step = 0; step < 48; step++) {
    const tile = step & 7;
    const start = (step * 32) & 0x700;
    const count = 32 + ((step * 17) & 0x7f);
    w0.push(...pktTmemPatch(tile, start, count, step + 1));
    w0.push(cmdSetTile(tile, step % 5, step % 4, 8 + (step & 7), (step * 8) & 0x1ff, step & 15, step & 1, (step >> 1) & 1, 5, step & 3, (step >> 2) & 1, (step >> 3) & 1, 5, (step >> 1) & 3));
    w0.push(cmdSetTileSize(tile, 0, 0, ((32 + (step & 31)) << 2) & 0xfff, ((32 + ((step * 3) & 31)) << 2) & 0xfff));
    for (let d = 0; d < 4; d++) w0.push(...cmdTriangle(0x0b, rng, 0, 320, 0, 240));
  }
  rawBatches.push({ words: w0, cBase, zBase, hasZ: true, fbW: 320, rows: 240 });

  const w1 = [
    ...pktInitState({
      cycleMode: 0, bilerp: true, zCmp: false, zUpd: false, combine: combTex,
      scXhi: 320, scYhi: 240, maskImage: zBase, tileSeed: 5,
    }),
    ...pktFbToTmem(cBase, 320, 0),
    ...cmdTexRect(false, 10, 10, 90, 90, 0, 0, 0, 1024, 1024),
    ...pktTmemPatch(1, 128, 64, 99),
    ...cmdTexRect(false, 100, 10, 180, 90, 1, 0, 0, 1024, 1024),
  ];
  rawBatches.push({ words: w1, cBase, zBase: 0, hasZ: false, fbW: 320, rows: 240 });

  const w2 = [
    ...pktInitState({
      cycleMode: 0, bilerp: true, zCmp: false, zUpd: false, combine: combTex,
      scXhi: 320, scYhi: 240, maskImage: zBase, includeTmem: true, tmemSeed: 42, tileSeed: 19,
    }),
  ];
  for (let d = 0; d < 24; d++) {
    w2.push(cmdSetTile(d & 7, 0, 2, 16, (d * 16) & 0x1ff, 0, 1, 0, 6, 0, 1, 0, 6, 0));
    w2.push(...cmdTexRect(false, (d * 11) % 280, (d * 7) % 200, ((d * 11) % 280) + 24, ((d * 7) % 200) + 24, d & 7, 0, 0, 1024, 1024));
  }
  rawBatches.push({ words: w2, cBase, zBase: 0, hasZ: false, fbW: 320, rows: 240 });

  const totalWords = rawBatches.reduce((acc, b) => acc + b.words.length, 0);
  const sharedBuf = new ArrayBuffer(totalWords * 8);
  const dv = new DataView(sharedBuf);
  let wordOff = 0;
  const batches = rawBatches.map((b) => {
    const byteOff = wordOff * 8;
    for (let i = 0; i < b.words.length; i++) dv.setBigUint64(byteOff + i * 8, b.words[i], true);
    wordOff += b.words.length;
    return {
      bytes: new Uint8Array(sharedBuf, byteOff, b.words.length * 8),
      cBase: b.cBase,
      zBase: b.zBase,
      hasZ: b.hasZ,
      fbW: b.fbW,
      rows: b.rows,
    };
  });

  return { batches, vi: VI_META };
}

const WORKLOAD_SPECS = [
  { name: 'split4p_3d', iters: 160, verifyIters: 4 },
  { name: 'mixed_stream', iters: 220, verifyIters: 4 },
  { name: 'tmem_tiles', iters: 180, verifyIters: 4 },
  { name: 'rollback_cycle', iters: 120, verifyIters: 4 },
  { name: 'adapter_four', iters: 60, verifyIters: 30 },
];

// ============================================================================
// Shared workload setup & dispatch (used by verify, measure, and --profile)
// ============================================================================

async function drainGcObserver() {
  await new Promise((r) => setTimeout(r, 0));
  await new Promise((r) => setImmediate(r));
}

async function createWorkloadRunner(distDir) {
  const mod = await import(pathToFileURL(resolve(distDir, 'n64.mjs')).href);
  const wasmBytes = readFileSync(join(ROOT, 'dist/longcouch_64.wasm'));
  const fourCart = cartridgeImage(readFileSync(join(ROOT, 'sunset/out/four.elf')));

  const fixtures = {
    split4p_3d: buildSplit4pFixture(),
    mixed_stream: buildMixedStreamFixture(),
    tmem_tiles: buildTmemTilesFixture(),
  };

  // Persistent renderers / machines for steady-state timing & profiling (zero setup noise)
  const steadyState = {};

  function getSteadyRenderer(name) {
    if (!steadyState[name]) {
      const mock = makeMockCanvas(false);
      const r = mod.createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 });
      steadyState[name] = { mock, r };
    }
    return steadyState[name];
  }

  async function initAdapterFour(r) {
    const m = await mod.openRustN64Machine({
      wasm: wasmBytes,
      rom: fourCart,
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'three-frames-late',
      contentId: 'sunset-four-cart',
      activeSlots: [0, 1, 2, 3],
      localSlot: 0,
      delay: 2,
      rollbackMax: 12,
      rdpGpuRenderer: r,
      rdpAdaptiveQuality: false,
      rdpWorkers: 0,
    });
    // Advance 6 confirmed frames past boot so gameplay/race is active, then checkpoint
    for (let f = 0; f < 6; f++) {
      const p0 = { buttons: f === 1 ? 1 : 0, lx: 20, ly: 0, cx: 0, cy: 0 };
      const p1 = { buttons: 0, lx: -20, ly: 0, cx: 0, cy: 0 };
      const p2 = { buttons: 0, lx: 15, ly: 0, cx: 0, cy: 0 };
      const p3 = { buttons: 0, lx: 0, ly: 0, cx: 0, cy: 0 };
      m.step({
        pads: { 0: p0 },
        arrivals: [
          { slot: 1, frame: f, pad: p1 },
          { slot: 2, frame: f, pad: p2 },
          { slot: 3, frame: f, pad: p3 },
        ],
      });
    }
    const cp = m.captureCheckpoint();
    return { m, cp };
  }

  async function getSteadyAdapter() {
    if (!steadyState.adapter_four) {
      const mock = makeMockCanvas(false);
      const r = mod.createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 });
      const { m, cp } = await initAdapterFour(r);
      steadyState.adapter_four = { mock, r, m, cp };
    }
    return steadyState.adapter_four;
  }

  function stepSplit4p(r, iters) {
    const fx = fixtures.split4p_3d;
    const batches = fx.batches;
    const n = batches.length;
    for (let it = 0; it < iters; it++) {
      for (let b = 0; b < n; b++) {
        const batch = batches[b];
        r.executeBatch(batch.bytes, batch.cBase, batch.zBase, batch.hasZ, batch.fbW, batch.rows);
      }
      r.presentFboIfFresh(fx.vi);
    }
  }

  function stepMixedStream(r, iters) {
    const fx = fixtures.mixed_stream;
    for (let it = 0; it < iters; it++) {
      r.executeBatch(fx.clearZ, fx.zBase, 0, false, 320, 240);
      r.executeBatch(fx.clearColor, fx.cBase, 0, false, 320, 240);
      r.executeBatch(fx.mainBatch, fx.cBase, fx.zBase, true, 320, 240);
      r.presentFboIfFresh(fx.vi);
    }
  }

  function stepTmemTiles(r, iters) {
    const fx = fixtures.tmem_tiles;
    const batches = fx.batches;
    const n = batches.length;
    for (let it = 0; it < iters; it++) {
      for (let b = 0; b < n; b++) {
        const batch = batches[b];
        r.executeBatch(batch.bytes, batch.cBase, batch.zBase, batch.hasZ, batch.fbW, batch.rows);
      }
      r.presentFboIfFresh(fx.vi);
    }
  }

  function stepRollbackCycle(r, iters) {
    const fx = fixtures.split4p_3d;
    const batches = fx.batches;
    const n = batches.length;
    for (let it = 0; it < iters; it++) {
      for (let b = 0; b < 5; b++) {
        const batch = batches[b];
        r.executeBatch(batch.bytes, batch.cBase, batch.zBase, batch.hasZ, batch.fbW, batch.rows);
      }
      r.invalidateAll();
      for (let b = 0; b < n; b++) {
        const batch = batches[b];
        r.executeBatch(batch.bytes, batch.cBase, batch.zBase, batch.hasZ, batch.fbW, batch.rows);
      }
      r.flush();
      r.presentFboIfFresh(fx.vi);
      if ((it & 7) === 7) r.invalidateSurface(0x300000, 0x200000, true);
    }
  }

  // Pre-allocated input objects for adapter_four so the benchmark harness itself
  // doesn't dominate GC!
  const p0A = { buttons: 1, lx: 40, ly: 0, cx: 0, cy: 0 };
  const p0B = { buttons: 0, lx: -30, ly: 0, cx: 0, cy: 0 };
  const p1A = { buttons: 1, lx: 50, ly: 0, cx: 0, cy: 0 };
  const p1B = { buttons: 1, lx: -40, ly: 0, cx: 0, cy: 0 };
  const p2A = { buttons: 1, lx: -35, ly: 10, cx: 0, cy: 0 };
  const p3Z = { buttons: 0, lx: 0, ly: 0, cx: 0, cy: 0 };

  function stepAdapterFour(m, frames, hash) {
    const startFrame = m.frame;
    const held1 = [];
    const held2 = [];
    for (let i = 0; i < frames; i++) {
      const f = startFrame + i;
      const p0 = (i & 1) ? p0A : p0B;
      const p1 = (i & 2) ? p1A : p1B;
      const arrivals = [{ slot: 3, frame: f, pad: p3Z }];
      const mod20 = i % 20;
      if (mod20 >= 10 && mod20 <= 12) {
        held1.push({ slot: 1, frame: f, pad: p1 });
        held2.push({ slot: 2, frame: f, pad: p2A });
      } else if (mod20 === 13) {
        for (let k = 0; k < held1.length; k++) arrivals.push(held1[k]);
        for (let k = 0; k < held2.length; k++) arrivals.push(held2[k]);
        held1.length = 0;
        held2.length = 0;
        arrivals.push({ slot: 1, frame: f, pad: p1 }, { slot: 2, frame: f, pad: p2A });
      } else {
        arrivals.push({ slot: 1, frame: f, pad: p1 }, { slot: 2, frame: f, pad: p2A });
      }
      const res = m.step({ pads: { 0: p0 }, arrivals });
      if (hash) {
        hash.i32(res.frame);
        hash.i32(res.confirmed ? 1 : 0);
        hash.i32(res.checkpointHash ?? -1);
      }
    }
  }

  function dispatchRendererWorkload(name, r, iters) {
    if (name === 'split4p_3d') stepSplit4p(r, iters);
    else if (name === 'mixed_stream') stepMixedStream(r, iters);
    else if (name === 'tmem_tiles') stepTmemTiles(r, iters);
    else if (name === 'rollback_cycle') stepRollbackCycle(r, iters);
    else throw new Error(`Unknown renderer workload: ${name}`);
  }

  // Track GC events with exact timestamp filtering so manual global.gc() never pollutes sample stats.
  const gcEvents = [];
  const gcObs = new PerformanceObserver((list) => {
    for (const entry of list.getEntries()) {
      gcEvents.push({ start: entry.startTime, duration: entry.duration });
    }
  });
  gcObs.observe({ entryTypes: ['gc'] });

  async function runVerify(name, iters) {
    const mock = makeMockCanvas(true);
    const r = mod.createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 });
    if (name === 'adapter_four') {
      const { m, cp } = await initAdapterFour(r);
      m.restoreCheckpoint(cp);
      const hash = new Checksum64();
      try {
        stepAdapterFour(m, iters, hash);
        const diag = m.diagnostics();
        hash.i32(diag.rollbacks);
        hash.i32(diag.replayFrames);
        hash.i32(diag.failedRollbacks);
        const ram = m.memory('rdram').readBytes();
        hash.u8Slice(ram, 0, ram.length);
        const stats = { ...r.getStats(), rollbacks: diag.rollbacks, replayFrames: diag.replayFrames };
        return { checksum: `${hash.hex()}:${mock.hash.hex()}`, stats, counters: mock.counters };
      } finally {
        m.close();
        r.close();
      }
    }
    dispatchRendererWorkload(name, r, iters);
    const stats = r.getStats();
    r.close();
    return { checksum: mock.hash.hex(), stats, counters: mock.counters };
  }

  async function runMeasure(name, iters) {
    let adapterState = null;
    if (name === 'adapter_four') {
      adapterState = await getSteadyAdapter();
      adapterState.m.restoreCheckpoint(adapterState.cp);
    } else {
      getSteadyRenderer(name);
    }

    if (typeof global.gc === 'function') global.gc();
    await drainGcObserver();
    gcEvents.length = 0;
    const heap0 = process.memoryUsage().heapUsed;

    const t0 = performance.now();
    const cpu0 = process.cpuUsage();
    if (name === 'adapter_four') stepAdapterFour(adapterState.m, iters, null);
    else dispatchRendererWorkload(name, steadyState[name].r, iters);
    const cpuDelta = process.cpuUsage(cpu0);
    const t1 = performance.now();
    const heap1 = process.memoryUsage().heapUsed;

    await drainGcObserver();
    let gcCount = 0;
    let gcMs = 0;
    for (let i = 0; i < gcEvents.length; i++) {
      const e = gcEvents[i];
      if (e.start >= t0 && e.start <= t1) {
        gcCount++;
        gcMs += e.duration;
      }
    }
    const netHeapDeltaKB = (heap1 - heap0) / 1024;
    const cpuMs = (cpuDelta.user + cpuDelta.system) / 1000;
    return { ms: t1 - t0, cpuMs, gcCount, gcMs, netHeapDeltaKB };
  }

  function close() {
    gcObs.disconnect();
    for (const s of Object.values(steadyState)) {
      if (s.m) s.m.close();
      if (s.r) s.r.close();
    }
  }

  return { runVerify, runMeasure, close };
}

// ============================================================================
// Worker runtime (isolated V8 instance for one dist/)
// ============================================================================

async function runWorker(distDir) {
  const runner = await createWorkloadRunner(distDir);
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  try {
    for await (const line of rl) {
      if (!line.trim()) continue;
      const req = JSON.parse(line);
      try {
        if (req.cmd === 'verify') {
          const res = await runner.runVerify(req.name, req.iters);
          process.stdout.write(JSON.stringify({ ok: true, res }) + '\n');
        } else if (req.cmd === 'measure') {
          const res = await runner.runMeasure(req.name, req.iters);
          process.stdout.write(JSON.stringify({ ok: true, res }) + '\n');
        } else if (req.cmd === 'quit') {
          process.stdout.write(JSON.stringify({ ok: true }) + '\n');
          break;
        }
      } catch (err) {
        process.stdout.write(JSON.stringify({ ok: false, error: err?.stack || String(err) }) + '\n');
      }
    }
  } finally {
    runner.close();
  }
}

// ============================================================================
// Parent orchestrator
// ============================================================================

function spawnWorker(distDir) {
  const child = spawn(
    process.execPath,
    ['--expose-gc', '--no-warnings', resolve(import.meta.dirname, 'webgl2-cpu.mjs'), '--worker', distDir],
    { stdio: ['pipe', 'pipe', 'inherit'] },
  );
  const rl = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const queue = [];
  let dead = false;
  let deadErr = null;

  function failAll(err) {
    if (dead) return;
    dead = true;
    deadErr = err;
    while (queue.length > 0) {
      const pending = queue.shift();
      pending.rej(err);
    }
  }

  child.on('error', (err) => {
    failAll(new Error(`Benchmark worker (${distDir}) error: ${err.message}`));
  });
  child.on('exit', (code, signal) => {
    failAll(new Error(`Benchmark worker (${distDir}) exited unexpectedly (code=${code}, signal=${signal})`));
  });
  rl.on('line', (line) => {
    const pending = queue.shift();
    if (!pending) return;
    try {
      const msg = JSON.parse(line);
      if (!msg.ok) pending.rej(new Error(`Benchmark worker (${distDir}) failed: ${msg.error}`));
      else pending.res(msg);
    } catch (err) {
      pending.rej(err);
    }
  });

  function rpc(payload) {
    if (dead) return Promise.reject(deadErr ?? new Error(`Benchmark worker (${distDir}) is not running`));
    return new Promise((res, rej) => {
      queue.push({ res, rej });
      child.stdin.write(JSON.stringify(payload) + '\n', (err) => {
        if (err) {
          const idx = queue.findIndex((p) => p.res === res);
          if (idx >= 0) queue.splice(idx, 1);
          rej(err);
        }
      });
    });
  }

  async function close() {
    if (!dead) {
      try {
        await rpc({ cmd: 'quit' });
      } catch {
        // Ignore shutdown RPC error if worker already exited
      }
      try {
        child.stdin.end();
      } catch {
        // Ignore broken pipe
      }
    }
    if (child.exitCode === null && child.signalCode === null) {
      await new Promise((r) => {
        const timer = setTimeout(() => {
          child.kill('SIGKILL');
          r();
        }, 2000);
        child.once('exit', () => {
          clearTimeout(timer);
          r();
        });
      });
    }
    rl.close();
  }
  return { rpc, close };
}

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p));
  return sorted[idx];
}

function summarize(samples) {
  const times = samples.map((s) => s.ms).sort((a, b) => a - b);
  const cpus = samples.map((s) => s.cpuMs).sort((a, b) => a - b);
  const heapDeltas = samples.map((s) => s.netHeapDeltaKB).sort((a, b) => a - b);
  const mean = times.reduce((a, b) => a + b, 0) / times.length;
  const totalGcCount = samples.reduce((a, b) => a + b.gcCount, 0);
  const totalGcMs = samples.reduce((a, b) => a + b.gcMs, 0);
  return {
    median: percentile(times, 0.5),
    p95: percentile(times, 0.95),
    p99: percentile(times, 0.99),
    cpuMed: percentile(cpus, 0.5),
    cpuP95: percentile(cpus, 0.95),
    mean,
    netHeapDeltaKB: percentile(heapDeltas, 0.5),
    gcCount: totalGcCount,
    gcMs: totalGcMs,
  };
}

function parseArgs(argv) {
  const opts = {
    worker: null,
    base: null,
    cand: join(ROOT, 'dist'),
    pairs: 7,
    only: null,
    profile: null,
    iters: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--worker') opts.worker = argv[++i];
    else if (a === '--base') opts.base = argv[++i];
    else if (a === '--cand') opts.cand = argv[++i];
    else if (a === '--pairs') opts.pairs = Number(argv[++i]);
    else if (a === '--only') opts.only = argv[++i];
    else if (a === '--profile') opts.profile = argv[++i];
    else if (a === '--iters') opts.iters = Number(argv[++i]);
  }
  return opts;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.worker) {
    await runWorker(opts.worker);
    return;
  }

  if (opts.profile) {
    const wl = WORKLOAD_SPECS.find((w) => w.name === opts.profile);
    if (!wl) throw new Error(`Unknown workload: ${opts.profile}`);
    const runner = await createWorkloadRunner(resolve(opts.cand));
    try {
      const iters = opts.iters ?? wl.iters * 4;
      const res = await runner.runMeasure(wl.name, iters);
      console.log(
        `profile ${wl.name} (${iters} iters): wall=${res.ms.toFixed(2)} ms cpu=${res.cpuMs.toFixed(2)} ms ` +
          `gc=${res.gcCount}/${res.gcMs.toFixed(1)}ms netHeapDelta=${res.netHeapDeltaKB.toFixed(0)}KB`,
      );
    } finally {
      runner.close();
    }
    return;
  }

  if (!opts.base) {
    throw new Error(
      'Missing required --base <dir> argument (e.g. `node --expose-gc benchmark/webgl2-cpu.mjs --base /path/to/base-dist --cand ./dist --pairs 7`).',
    );
  }

  const selected = opts.only ? WORKLOAD_SPECS.filter((w) => w.name === opts.only) : WORKLOAD_SPECS;
  if (selected.length === 0) throw new Error(`No workload matched --only ${opts.only}`);

  console.log(`Long Couch 64 WebGL2 RDP + Adapter CPU Benchmark (isolated workers, interleaved A/B, ${opts.pairs} pairs)`);
  console.log(`  base: ${resolve(opts.base)}`);
  console.log(`  cand: ${resolve(opts.cand)}\n`);

  const wBase = spawnWorker(resolve(opts.base));
  const wCand = spawnWorker(resolve(opts.cand));

  try {
    // 1. Semantic checksum & stats verification
    let allMatch = true;
    for (const wl of selected) {
      const { res: vBase } = await wBase.rpc({ cmd: 'verify', name: wl.name, iters: wl.verifyIters });
      const { res: vCand } = await wCand.rpc({ cmd: 'verify', name: wl.name, iters: wl.verifyIters });
      const statsMatch = JSON.stringify(vBase.stats) === JSON.stringify(vCand.stats);
      const countersMatch = JSON.stringify(vBase.counters) === JSON.stringify(vCand.counters);
      const hashMatch = vBase.checksum === vCand.checksum;
      const ok = hashMatch && statsMatch && countersMatch;
      if (!ok) allMatch = false;
      console.log(
        `[verify] ${wl.name.padEnd(15)} ${ok ? 'PASS' : 'FAIL'} checksum=${vCand.checksum}` +
          (ok ? '' : ` (base=${vBase.checksum} statsMatch=${statsMatch} countersMatch=${countersMatch})`),
      );
      if (!ok) {
        console.error('  base stats:', vBase.stats, 'counters:', vBase.counters);
        console.error('  cand stats:', vCand.stats, 'counters:', vCand.counters);
      }
    }
    if (!allMatch) {
      process.exitCode = 1;
      throw new Error('Semantic checksum or GL stats mismatch between base and candidate!');
    }

    // 2. Interleaved A/B timing + CPU + GC benchmark
    console.log('\nWorkload         | Base wall med/p95  cpuMed (GC / netHeapDelta) | Cand wall med/p95  cpuMed (GC / netHeapDelta) | Delta wall / cpu');
    console.log('-----------------+-----------------------------------------------+-----------------------------------------------+------------------');
    for (const wl of selected) {
      const iters = opts.iters ?? wl.iters;
      const warmIters = Math.max(12, Math.floor(iters / 2));
      // Warm up both workers symmetrically (3 rounds to settle TurboFan + Wasm JIT)
      for (let w = 0; w < 3; w++) {
        await wBase.rpc({ cmd: 'measure', name: wl.name, iters: warmIters });
        await wCand.rpc({ cmd: 'measure', name: wl.name, iters: warmIters });
      }

      const baseSamples = [];
      const candSamples = [];
      for (let p = 0; p < opts.pairs; p++) {
        if ((p & 1) === 0) {
          baseSamples.push((await wBase.rpc({ cmd: 'measure', name: wl.name, iters })).res);
          candSamples.push((await wCand.rpc({ cmd: 'measure', name: wl.name, iters })).res);
        } else {
          candSamples.push((await wCand.rpc({ cmd: 'measure', name: wl.name, iters })).res);
          baseSamples.push((await wBase.rpc({ cmd: 'measure', name: wl.name, iters })).res);
        }
      }
      const b = summarize(baseSamples);
      const c = summarize(candSamples);
      const dMed = ((c.median - b.median) / b.median) * 100;
      const dCpu = ((c.cpuMed - b.cpuMed) / b.cpuMed) * 100;
      const fmt = (n) => n.toFixed(2).padStart(6);
      const fmtGc = (s) => `${String(s.gcCount).padStart(2)}/${s.gcMs.toFixed(1).padStart(4)}ms ${s.netHeapDeltaKB.toFixed(0).padStart(4)}KB`;
      const fmtD = (d) => `${d >= 0 ? '+' : ''}${d.toFixed(1)}%`;
      console.log(
        `${wl.name.padEnd(16)} | ${fmt(b.median)}/${fmt(b.p95)} ${fmt(b.cpuMed)} (${fmtGc(b)}) | ${fmt(c.median)}/${fmt(c.p95)} ${fmt(c.cpuMed)} (${fmtGc(c)}) | ${fmtD(dMed).padStart(7)} / ${fmtD(dCpu).padStart(7)}`,
      );
    }
  } finally {
    await wBase.close();
    await wCand.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
