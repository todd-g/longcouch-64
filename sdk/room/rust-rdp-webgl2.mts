// Deterministic WebGL2 GPU-assisted RDP renderer for Long Couch 64.
// Consumes the exact binary packet stream emitted by `RdpHostQueue` (`PKT_INIT_STATE`,
// `PKT_TMEM_PATCH`, `PKT_RAW`), mirroring N64 TMEM into an `R16UI` GPU atlas and running
// exact N64 edge equations, perspective divide, LOD mipmaps, 3-tap TMEM bilinear filtering,
// 1/2-cycle Color Combiner, fog, alpha test, hardware Z-test, and hardware blending on the GPU.
//
// Strictly one-way sink: NEVER writes back into Wasm linear memory, preserving 100% cross-GPU
// and cross-architecture determinism (any CPU/DMA/R2T readback hazard replays on Host software RDP).

const PKT_RAW = 0;
const PKT_TMEM_PATCH = 1;
const PKT_INIT_STATE = 2;
const PKT_FB_TO_TMEM = 3;
const FB_TO_TMEM_WORDS = 6;
const INIT_REG_WORDS = 29;
const TMEM_PACKED_WORDS = 512;

const RING_SLOTS = 8;
const ATLAS_BANKS = 2;
const MAX_PRIMS_CAP = 1024;
const MAX_TMEM_ROWS_CAP = 1024;
const MAX_TILE_SETS_CAP = 1024;
const MAX_DEPTH = 262143.0 / 262144.0;

// Exact command word counts matching `cpu/src/rdp.rs::command_words`.
const COMMAND_WORDS = new Uint8Array(64);
COMMAND_WORDS.fill(1);
COMMAND_WORDS[0x08] = 4;
COMMAND_WORDS[0x09] = 6;
COMMAND_WORDS[0x0a] = 12;
COMMAND_WORDS[0x0b] = 14;
COMMAND_WORDS[0x0c] = 12;
COMMAND_WORDS[0x0d] = 14;
COMMAND_WORDS[0x0e] = 20;
COMMAND_WORDS[0x0f] = 22;
COMMAND_WORDS[0x24] = 2;
COMMAND_WORDS[0x25] = 2;

// Precomputed combiner selector usage-flag lookup tables (matching getUsageFlags bit layout:
// 1=T0, 2=T1, 4=LOD, 8=SHADE, 16=P13, 32=P14, 64=KEY, 128=NOISE).
const USAGE_LUT_CA = new Uint8Array(16);
USAGE_LUT_CA[1] = 1;
USAGE_LUT_CA[2] = 2;
USAGE_LUT_CA[3] = 16;
USAGE_LUT_CA[4] = 8;
USAGE_LUT_CA[5] = 16;
USAGE_LUT_CA[7] = 128;

const USAGE_LUT_CB = new Uint8Array(16);
USAGE_LUT_CB[1] = 1;
USAGE_LUT_CB[2] = 2;
USAGE_LUT_CB[3] = 16;
USAGE_LUT_CB[4] = 8;
USAGE_LUT_CB[5] = 16;
USAGE_LUT_CB[6] = 64;
USAGE_LUT_CB[7] = 32;

const USAGE_LUT_CC = new Uint8Array(32);
USAGE_LUT_CC[1] = 1;
USAGE_LUT_CC[2] = 2;
USAGE_LUT_CC[3] = 16;
USAGE_LUT_CC[4] = 8;
USAGE_LUT_CC[5] = 16;
USAGE_LUT_CC[6] = 64;
USAGE_LUT_CC[8] = 1;
USAGE_LUT_CC[9] = 2;
USAGE_LUT_CC[10] = 16;
USAGE_LUT_CC[11] = 8;
USAGE_LUT_CC[12] = 16;
USAGE_LUT_CC[13] = 4 | 16;
USAGE_LUT_CC[14] = 16;
USAGE_LUT_CC[15] = 32;

const USAGE_LUT_CD = new Uint8Array(8);
USAGE_LUT_CD[1] = 1;
USAGE_LUT_CD[2] = 2;
USAGE_LUT_CD[3] = 16;
USAGE_LUT_CD[4] = 8;
USAGE_LUT_CD[5] = 16;

const USAGE_LUT_AC = new Uint8Array(8);
USAGE_LUT_AC[0] = 4 | 16;
USAGE_LUT_AC[1] = 1;
USAGE_LUT_AC[2] = 2;
USAGE_LUT_AC[3] = 16;
USAGE_LUT_AC[4] = 8;
USAGE_LUT_AC[5] = 16;
USAGE_LUT_AC[6] = 16;

const INV_32768 = 1.0 / 32768.0;
const INV_8192 = 1.0 / 8192.0;
const INV_262144 = 1.0 / 262144.0;
// Precomputed 0.5 / (h - 1) table for h = 2..511 to avoid FP division in emitLinearBand.
const HALF_INV_HM1 = new Float64Array(512);
for (let h = 2; h < 512; h++) HALF_INV_HM1[h] = 0.5 / (h - 1);

function sext14(v: number): number {
  return (v << 18) >> 18;
}

function sext16(v: number): number {
  return (v << 16) >> 16;
}

function zDecompress(z14: number): number {
  const exp = (z14 >>> 11) & 7;
  const mant = z14 & 0x7ff;
  const shift = Math.max(0, 6 - exp);
  const base = 0x40000 - (0x40000 >>> exp);
  return (mant << shift) + base;
}

const VS_RDP = `#version 300 es
precision highp float;
precision highp int;
precision highp isampler2D;
layout(location = 0) in vec3 a_pos;
uniform vec2 u_invFbSize;
uniform isampler2D u_prims;
flat out int v_prim;
flat out ivec4 v_p0;
flat out ivec4 v_p1;
flat out ivec4 v_p2;
flat out ivec4 v_p3;
flat out ivec4 v_p12;
void main() {
  // Scanline vertices pack Y and the 10-bit row in one exact integer.
  // Depth-plane intersections keep fractional Y and encode the row in Z.
  float z = a_pos.z;
  int code = int(a_pos.y);
  float y = float(code >> 10);
  if (z < -1.5) {
    code = int(-z) - 2;
    y = a_pos.y;
    int gap = code >> 10;
    z = gap == 0 ? -1.0 : 1.0 - float(gap) * (1.0 / 131072.0);
  }
  vec2 ndc = vec2(a_pos.x, y) * u_invFbSize * 2.0 - 1.0;
  gl_Position = vec4(ndc, z, 1.0);
  int pid = code & 1023;
  v_prim = pid;
  v_p0 = texelFetch(u_prims, ivec2(0, pid), 0);
  v_p1 = texelFetch(u_prims, ivec2(1, pid), 0);
  v_p2 = texelFetch(u_prims, ivec2(2, pid), 0);
  v_p3 = texelFetch(u_prims, ivec2(3, pid), 0);
  v_p12 = texelFetch(u_prims, ivec2(12, pid), 0);
}
`;

const FS_RDP_BODY = `
precision highp float;
precision highp int;
precision highp isampler2D;
#ifndef RDP_FLAT
precision highp usampler2D;
#endif

uniform isampler2D u_prims;
#ifndef RDP_FLAT
uniform isampler2D u_tiles;
uniform usampler2D u_tmem;
uniform int u_fastTex;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
uniform highp sampler2DArray u_pictures; // Live Portraits, separate from TMEM
#endif
uniform int u_scaleShift;

flat in int v_prim;
flat in ivec4 v_p0;
flat in ivec4 v_p1;
flat in ivec4 v_p2;
flat in ivec4 v_p3;
flat in ivec4 v_p12;
out vec4 outColor;

#if !defined(RDP_FLAT) && !defined(RDP_1C)
int find_msb_u(uint v) {
  int r = 0;
  if (v >= 0x10000u) { v >>= 16u; r += 16; }
  if (v >= 0x100u)   { v >>= 8u;  r += 8; }
  if (v >= 0x10u)    { v >>= 4u;  r += 4; }
  if (v >= 4u)       { v >>= 2u;  r += 2; }
  if (v >= 2u)       { r += 1; }
  return r;
}
#endif

int sext9(int v) {
  uint u = uint(v) & 0x1ffu;
  return int((u ^ 0x100u) - 0x100u);
}

int sext16(int v) {
  uint u = uint(v) & 0xffffu;
  return int((u ^ 0x8000u) - 0x8000u);
}

ivec3 sext16_v3(ivec3 v) {
  uvec3 u = uvec3(v) & 0xffffu;
  return ivec3((u ^ 0x8000u) - 0x8000u);
}

int sext27(int v) {
  uint u = uint(v) & 0x07ffffffu;
  return int((u ^ 0x04000000u) - 0x04000000u);
}

int special_expand(int v) {
  return sext9(v - 0x80) + 0x80;
}

int clamp9(int v) {
  return clamp(special_expand(v), 0, 255);
}

ivec4 clamp9_v4(ivec4 v) {
  uvec4 u = uvec4(v - 0x80) & 0x1ffu;
  return clamp(ivec4((u ^ 0x100u) - 0x100u) + 0x80, ivec4(0), ivec4(255));
}

int quantize_x(int x) {
  return (x >> 12) | int((x & 0xfff) != 0);
}

ivec4 convert_rgba16(uint w) {
  uint r = (w >> 11u) & 31u;
  uint g = (w >> 6u) & 31u;
  uint b = (w >> 1u) & 31u;
  return ivec4(int((r << 3u) | (r >> 2u)), int((g << 3u) | (g >> 2u)), int((b << 3u) | (b >> 2u)), int((w & 1u) * 255u));
}

#ifndef RDP_FLAT
uint t16(int row, uint idx) {
  return texelFetch(u_tmem, ivec2(int(idx & 0x7ffu), row), 0).r;
}

uint t8(int row, uint b) {
  return (t16(row, b >> 1u) >> ((b & 1u) * 8u)) & 0xffu;
}

int texel_mask(int s, int mirror_bit, int mask_and) {
  return (s ^ max((s & mirror_bit) - 1, 0)) & mask_and;
}

int shift_st(int coord, int sh) {
  int c = clamp(coord, -32768, 32767);
  if (sh < 11) return c >> sh;
  uint u = (uint(c) << uint(16 - sh)) & 0xffffu;
  return int((u ^ 0x8000u) - 0x8000u);
}

int clamp_and_shift(bool cl, int coord, int lo_sh3, int hi, int clamp_val, int sh) {
  int c = shift_st(coord, sh);
  if (cl) {
    if ((c >> 3) >= hi) return clamp_val;
    return max(c - lo_sh3, 0);
  }
  return c - lo_sh3;
}

ivec2 persp_div(ivec3 stw, out bool overflow) {
  if (stw.z <= 0) {
    overflow = true;
    return ivec2(0x7fff, 0x7fff);
  }
  overflow = false;
  int w = stw.z & 0x7fff;
  if (w == 0) {
    overflow = true;
    return ivec2(stw.x >= 0 ? 0x7fff : -0x8000, stw.y >= 0 ? 0x7fff : -0x8000);
  }
  float invW = 32768.0 / float(w);
  float fs = float(stw.x) * invW;
  float ft = float(stw.y) * invW;
  if (fs > 32767.0) { overflow = true; fs = 32767.0; }
  else if (fs < -32768.0) { overflow = true; fs = -32768.0; }
  if (ft > 32767.0) { overflow = true; ft = 32767.0; }
  else if (ft < -32768.0) { overflow = true; ft = -32768.0; }
  return ivec2(int(floor(fs)), int(floor(ft)));
}

ivec4 convert_ia16(uint w) {
  int i = int((w >> 8u) & 0xffu);
  return ivec4(i, i, i, int(w & 0xffu));
}

ivec4 fetch_texel(int tmemRow, int fmt, int size, uint offset, uint stride, uint palHi, bool tlut, bool tlutType, int s, int t, uint lutOff, uint lutXor) {
  uint line = offset + stride * uint(t);
  uint yl = uint(t) & 1u;
  if (tlut) {
    uint w = 0u;
    if (size == 0) {
      uint b = ((line + (uint(s) >> 1u)) & 0x7ffu) ^ (yl << 2u) ^ 3u;
      uint byteVal = t8(tmemRow, b);
      w = ((byteVal >> ((uint(~s) & 1u) * 4u)) & 0xfu) | palHi;
    } else if (size == 1) {
      uint b = ((line + uint(s)) & 0x7ffu) ^ (yl << 2u) ^ 3u;
      w = t8(tmemRow, b);
    } else {
      uint b = ((line + uint(s) * 2u) & 0x7ffu);
      uint idx = (b >> 1u) ^ (yl << 1u) ^ 1u;
      uint raw = t16(tmemRow, idx);
      uint entry = (((raw >> 6u) & ~3u) + lutOff) ^ lutXor;
      uint tw = t16(tmemRow, 0x400u | entry);
      return tlutType ? convert_ia16(tw) : convert_rgba16(tw);
    }
    uint entry = ((w << 2u) + lutOff) ^ lutXor;
    uint tw = t16(tmemRow, 0x400u | entry);
    return tlutType ? convert_ia16(tw) : convert_rgba16(tw);
  }
  if (fmt == 0 && size == 2) {
    uint b = (line + uint(s) * 2u) & 0xfffu;
    return convert_rgba16(t16(tmemRow, (b >> 1u) ^ (yl << 1u) ^ 1u));
  }
  if (fmt == 0 && size == 3) {
    uint b = (line + uint(s) * 2u) & 0x7ffu;
    uint idx = (b >> 1u) ^ (yl << 1u) ^ 1u;
    uint lo = t16(tmemRow, idx);
    uint hi = t16(tmemRow, idx | 0x400u);
    return ivec4(int(lo >> 8u), int(lo & 0xffu), int(hi >> 8u), int(hi & 0xffu));
  }
  if (fmt == 3 && size == 2) {
    uint b = (line + uint(s) * 2u) & 0xfffu;
    return convert_ia16(t16(tmemRow, (b >> 1u) ^ (yl << 1u) ^ 1u));
  }
  if (fmt == 3 && size == 1) {
    uint b = ((line + uint(s)) & 0xfffu) ^ (yl << 2u) ^ 3u;
    uint w = t8(tmemRow, b);
    uint i = (w >> 4u); i |= (i << 4u);
    uint a = (w & 0xfu); a |= (a << 4u);
    return ivec4(int(i), int(i), int(i), int(a));
  }
  if (fmt == 3 && size == 0) {
    uint b = ((line + (uint(s) >> 1u)) & 0xfffu) ^ (yl << 2u) ^ 3u;
    uint nib = (t8(tmemRow, b) >> ((uint(~s) & 1u) * 4u)) & 0xfu;
    uint i = nib & 0xeu;
    int iv = int((i << 4u) | (i << 1u) | (i >> 2u));
    return ivec4(iv, iv, iv, int((nib & 1u) * 255u));
  }
  if ((fmt == 4 || fmt == 0) && size == 0) {
    uint b = ((line + (uint(s) >> 1u)) & 0xfffu) ^ (yl << 2u) ^ 3u;
    uint nib = (t8(tmemRow, b) >> ((uint(~s) & 1u) * 4u)) & 0xfu;
    int iv = int((nib << 4u) | nib);
    return ivec4(iv);
  }
  if ((fmt == 4 || fmt == 0 || fmt == 2) && size == 1) {
    uint b = ((line + uint(s)) & 0xfffu) ^ (yl << 2u) ^ 3u;
    int iv = int(t8(tmemRow, b));
    return ivec4(iv);
  }
  if (fmt == 2 && size == 0) {
    uint b = ((line + (uint(s) >> 1u)) & 0xfffu) ^ (yl << 2u) ^ 3u;
    uint nib = (t8(tmemRow, b) >> ((uint(~s) & 1u) * 4u)) & 0xfu;
    return ivec4(int(nib | palHi));
  }
  uint b = (line + uint(s) * 2u) & 0xfffu;
  uint w = t16(tmemRow, (b >> 1u) ^ (yl << 1u) ^ 1u);
  int a = int(w >> 8u);
  int c = int(w & 0xffu);
  return ivec4(a, c, a, c);
}

ivec4 sample_tile(int tileSetRow, int tmemRow, int tileIdx, ivec2 stIn, bool tlut, bool tlutType, bool sampleQuad, bool midTexel, bool bilerp) {
  int tc = (tileIdx & 7) * 4;
  ivec4 td0 = texelFetch(u_tiles, ivec2(tc + 0, tileSetRow), 0);
  ivec4 td1 = texelFetch(u_tiles, ivec2(tc + 1, tileSetRow), 0);
  ivec4 td2 = texelFetch(u_tiles, ivec2(tc + 2, tileSetRow), 0);
  ivec4 td3 = texelFetch(u_tiles, ivec2(tc + 3, tileSetRow), 0);

  int fmt = td2.x & 0xff;
  int size = (td2.x >> 8) & 0xff;
  int flags = (td2.x >> 16) & 0xff;
  uint offset = uint(td1.z);
  uint stride = uint(td1.w);
  uint palHi = uint(td2.y);

  int s = clamp_and_shift((flags & 1) != 0, stIn.x, td0.x, td0.y, td0.z, td3.x);
  int t = clamp_and_shift((flags & 4) != 0, stIn.y, td0.w, td1.x, td1.y, td3.w);

#if !defined(RDP_1C)
  // Live Portraits. The upper half of p2.w names a 2x image for the base tile only.
  // Mask in half-texels, retaining the last half of the clamped edge texel.
  int picture = v_p2.w >> 16;
  if (picture != 0 && tileIdx == ((v_p2.y >> 8) & 7)) {
    ivec2 end = ivec2(td0.z, td1.y) + 31;
    if ((flags & 1) != 0) s = clamp(shift_st(stIn.x, td3.x) - td0.x, 0, end.x);
    if ((flags & 4) != 0) t = clamp(shift_st(stIn.y, td3.w) - td0.w, 0, end.y);
    int x = texel_mask(s >> 4, td2.z << 1, td2.w * 2 + 1);
    int y = texel_mask(t >> 4, td3.y << 1, td3.z * 2 + 1);
    ivec2 at = clamp(ivec2(x, y), ivec2(0), end >> 4);
    return ivec4(texelFetch(u_pictures, ivec3(at, picture - 1), 0) * 255.0 + 0.5);
  }
#endif

  bool fastPoint = (u_fastTex != 0) && sampleQuad && bilerp;
  int si = fastPoint ? ((s + 16) >> 5) : (s >> 5);
  int ti = fastPoint ? ((t + 16) >> 5) : (t >> 5);
  int frac0 = s & 31;
  int frac1 = t & 31;

  int s0 = texel_mask(si, td2.z, td2.w);
  int t0raw = texel_mask(ti, td3.y, td3.z);
  int t0 = t0raw & 0xff;

  // Single-call loop over fetch_texel (1 inlined copy instead of 8 per call site) so
  // Apple Metal / mobile GLES shader compilers don't stall for tens of seconds compiling
  // 24 duplicated copies of fetch_texel on older iOS/iPadOS devices.
  bool isPoint = (u_fastTex != 0) || !sampleQuad || !bilerp || (frac0 == 0 && frac1 == 0);
  int s1 = s0;
  int t1 = t0;
  bool isMid = false;
  bool upper = false;
  int f0 = 0;
  int f1 = 0;
  uint lutXor = 1u;
  uint baseLut = 0u;
  if (!isPoint) {
    s1 = texel_mask(si + 1, td2.z, td2.w);
    int t1raw = texel_mask(ti + 1, td3.y, td3.z);
    t1 = t0 + max(t1raw - t0raw, -255);
    isMid = midTexel && frac0 == 16 && frac1 == 16;
    if (!isMid) {
      upper = (frac0 + frac1) >= 32;
      f0 = upper ? (32 - frac1) : frac0;
      f1 = upper ? (32 - frac0) : frac1;
      lutXor = upper ? 2u : 1u;
      baseLut = upper ? 3u : 0u;
    }
  }
  int nTaps = isPoint ? 1 : (isMid ? 4 : 3);
  ivec4 acc = ivec4(0);
  ivec4 tb = ivec4(0);
  for (int tap = 0; tap < 4; tap++) {
    if (tap >= nTaps) break;
    int fs = s0;
    int ft = t0;
    uint fl = 0u;
    bool skip = false;
    if (isPoint) {
      // fs=s0, ft=t0, fl=0u, lutXor=1u
    } else if (isMid) {
      fs = ((tap & 1) != 0) ? s1 : s0;
      ft = ((tap & 2) != 0) ? t1 : t0;
      fl = uint(tap);
    } else if (tap == 0) {
      fs = upper ? s1 : s0;
      ft = upper ? t1 : t0;
      fl = baseLut;
    } else if (tap == 1) {
      if (f0 == 0) skip = true;
      else { fs = s1; ft = t0; fl = 1u; }
    } else {
      if (f1 == 0) skip = true;
      else { fs = s0; ft = t1; fl = 2u; }
    }
    ivec4 c = skip ? tb : fetch_texel(tmemRow, fmt, size, offset, stride, palHi, tlut, tlutType, fs, ft, fl, lutXor);
    if (isPoint) return c;
    if (isMid) {
      acc += c;
    } else if (tap == 0) {
      tb = c;
    } else if (tap == 1) {
      acc += (c - tb) * f0;
    } else {
      acc += (c - tb) * f1;
    }
  }
  if (isMid) return (acc + 2) >> 2;
  return ((acc + 0x10) >> 5) + tb;
}

#if !defined(RDP_1C)
uint sample_copy_word(int tileSetRow, int tmemRow, int tileIdx, ivec2 stIn, int sOffset, bool tlut) {
  int tc = (tileIdx & 7) * 4;
  ivec4 td0 = texelFetch(u_tiles, ivec2(tc + 0, tileSetRow), 0);
  ivec4 td1 = texelFetch(u_tiles, ivec2(tc + 1, tileSetRow), 0);
  ivec4 td2 = texelFetch(u_tiles, ivec2(tc + 2, tileSetRow), 0);
  ivec4 td3 = texelFetch(u_tiles, ivec2(tc + 3, tileSetRow), 0);
  int size = (td2.x >> 8) & 0xff;
  uint offset = uint(td1.z);
  uint stride = uint(td1.w);
  uint palHi = uint(td2.y);

  int s = (shift_st(stIn.x, td3.x) - td0.x) >> 5;
  int t = (shift_st(stIn.y, td3.w) - td0.w) >> 5;

  bool highWord = sOffset < 2;
  bool rep8 = highWord && size != 2 && !tlut;
  uint shamt = uint(min(size, 2));
  uint idxMask = (size == 3 || tlut) ? 0x3ffu : 0x7ffu;

  if (rep8) {
    s += 2 * sOffset;
    int s0 = texel_mask(s, td2.z, td2.w);
    int s1 = texel_mask(s + 1, td2.z, td2.w);
    int tt = texel_mask(t, td3.y, td3.z);
    uint tbase = offset + stride * uint(tt);
    uint n0 = ((tbase * 2u + (uint(s0) << shamt)) & 0x1fffu) ^ ((uint(tt) & 1u) * 8u);
    uint n1 = ((tbase * 2u + (uint(s1) << shamt)) & 0x1fffu) ^ ((uint(tt) & 1u) * 8u);
    uint w0 = t16(tmemRow, ((n0 >> 2u) & idxMask) ^ 1u);
    uint w1 = t16(tmemRow, ((n1 >> 2u) & idxMask) ^ 1u);
    if (size == 0) {
      w0 = (w0 >> (12u - 4u * (n0 & 3u))) & 0xfu; w0 |= (w0 << 4u);
      w1 = (w1 >> (12u - 4u * (n1 & 3u))) & 0xfu; w1 |= (w1 << 4u);
    } else {
      w0 = (w0 >> (8u - 4u * (n0 & 2u))) & 0xffu;
      w1 = (w1 >> (8u - 4u * (n1 & 2u))) & 0xffu;
    }
    return (w0 << 8u) | w1;
  } else {
    s += sOffset;
    int sm = texel_mask(s, td2.z, td2.w);
    int tt = texel_mask(t, td3.y, td3.z);
    uint tbase = offset + stride * uint(tt);
    uint nib = ((tbase * 2u + (uint(sm) << shamt)) & 0x1fffu) ^ ((uint(tt) & 1u) * 8u);
    uint samp = t16(tmemRow, ((nib >> 2u) & idxMask) ^ 1u);
    if (tlut) {
      if (size == 0) {
        samp = ((samp >> (12u - 4u * (nib & 3u))) & 0xfu) | palHi;
      } else {
        samp = (samp >> (8u - 4u * (nib & 2u))) & 0xffu;
      }
      samp = (samp << 2u) + uint(sOffset);
      samp = t16(tmemRow, (samp | 0x400u) ^ 1u);
    }
    return samp;
  }
}

int compute_lod_2c(inout int tile0, inout int tile1, int maxLevel, int minLod, ivec2 st, ivec2 stDx, ivec2 stDy, bool overflow, bool texLod, bool sharpen, bool detail) {
  bool magnify = false;
  bool distant = false;
  int tileOff = 0;
  int lodFrac = 0;
  if (overflow) {
    distant = true;
    lodFrac = 0xff;
  } else {
    ivec2 d0 = stDx - st;
    ivec2 d1 = stDy - st;
    ivec2 dx = ivec2(d0.x < 0 ? ~d0.x : d0.x, d0.y < 0 ? ~d0.y : d0.y);
    ivec2 dy = ivec2(d1.x < 0 ? ~d1.x : d1.x, d1.y < 0 ? ~d1.y : d1.y);
    int maxD = max(max(dx.x, dy.x), max(dx.y, dy.y));
    if (maxD >= 0x4000) {
      distant = true;
      lodFrac = 0xff;
      tileOff = maxLevel;
    } else if (maxD < 32) {
      distant = (maxLevel == 0);
      magnify = true;
      if (!sharpen && !detail) {
        lodFrac = distant ? 0xff : 0;
      } else {
        int lv = (max(minLod, maxD) << 3) + (sharpen ? -0x100 : 0);
        lodFrac = sext16(lv);
      }
    } else {
      int v = maxD >> 5;
      int mipBase = (v == 0) ? 0 : find_msb_u(uint(v));
      distant = (mipBase >= maxLevel);
      if (distant && !sharpen && !detail) {
        lodFrac = 0xff;
      } else {
        lodFrac = ((maxD << 3) >> mipBase) & 0xff;
        tileOff = mipBase;
      }
    }
  }
  if (texLod) {
    if (distant) tileOff = maxLevel;
    if (!detail) {
      tile0 = (tile0 + tileOff) & 7;
      tile1 = (distant || (!sharpen && magnify)) ? tile0 : ((tile0 + 1) & 7);
    } else {
      int base = tile0;
      tile1 = (base + tileOff + ((distant || magnify) ? 1 : 2)) & 7;
      tile0 = (base + tileOff + (magnify ? 0 : 1)) & 7;
    }
  }
  return lodFrac;
}
#endif
#endif

ivec4 unpack_rgba(uint c) {
  return ivec4(int((c >> 24u) & 0xffu), int((c >> 16u) & 0xffu), int((c >> 8u) & 0xffu), int(c & 0xffu));
}

ivec3 comb_pick_rgb_a(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, int noise) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 0) return comb.rgb;
#endif
#ifndef RDP_FLAT
  if (sel == 1) return t0.rgb;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 2) return t1.rgb;
#endif
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
  if (sel == 6) return ivec3(0x100);
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 7) return ivec3(noise);
#endif
  return ivec3(0);
}

ivec3 comb_pick_rgb_b(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, ivec3 keyCenter, int k4) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 0) return comb.rgb;
#endif
#ifndef RDP_FLAT
  if (sel == 1) return t0.rgb;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 2) return t1.rgb;
#endif
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 6) return keyCenter;
#endif
  if (sel == 7) return ivec3(k4);
  return ivec3(0);
}

ivec3 comb_pick_rgb_c(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, ivec3 keyScale, int lodFrac, int primLodFrac, int k5) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 0) return comb.rgb;
#endif
#ifndef RDP_FLAT
  if (sel == 1) return t0.rgb;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 2) return t1.rgb;
#endif
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 6) return keyScale;
  if (sel == 7) return ivec3(comb.a);
#endif
#ifndef RDP_FLAT
  if (sel == 8) return ivec3(t0.a);
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 9) return ivec3(t1.a);
#endif
  if (sel == 10) return ivec3(prim.a);
  if (sel == 11) return ivec3(sh.a);
  if (sel == 12) return ivec3(env.a);
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 13) return ivec3(lodFrac);
#endif
  if (sel == 14) return ivec3(primLodFrac);
  if (sel == 15) return ivec3(k5);
  return ivec3(0);
}

ivec3 comb_pick_rgb_d(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 0) return comb.rgb;
#endif
#ifndef RDP_FLAT
  if (sel == 1) return t0.rgb;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 2) return t1.rgb;
#endif
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
  if (sel == 6) return ivec3(0x100);
  return ivec3(0);
}

int comb_pick_a_abd(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 0) return comb.a;
#endif
#ifndef RDP_FLAT
  if (sel == 1) return t0.a;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 2) return t1.a;
#endif
  if (sel == 3) return prim.a;
  if (sel == 4) return sh.a;
  if (sel == 5) return env.a;
  if (sel == 6) return 0x100;
  return 0;
}

int comb_pick_a_c(int sel, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, int lodFrac, int primLodFrac) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 0) return lodFrac;
#endif
#ifndef RDP_FLAT
  if (sel == 1) return t0.a;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (sel == 2) return t1.a;
#endif
  if (sel == 3) return prim.a;
  if (sel == 4) return sh.a;
  if (sel == 5) return env.a;
  if (sel == 6) return primLodFrac;
  return 0;
}

ivec4 run_combiner(int sa, int sb, int sc, int sd, int aa, int ab, int ac, int ad,
                   ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env,
                   ivec3 keyCenter, ivec3 keyScale, int k4, int k5, int lodFrac, int primLodFrac, int noise) {
  ivec3 rd = comb_pick_rgb_d(sd, comb, t0, t1, prim, sh, env);
  ivec3 rgb;
  if ((sa >= 8 && sb >= 8) || sc >= 16 || (sa == sb && sa <= 5)) {
    rgb = ivec3(special_expand(rd.r), special_expand(rd.g), special_expand(rd.b));
  } else {
    ivec3 ra = comb_pick_rgb_a(sa, comb, t0, t1, prim, sh, env, noise);
    ivec3 rb = comb_pick_rgb_b(sb, comb, t0, t1, prim, sh, env, keyCenter, k4);
    ivec3 rc = comb_pick_rgb_c(sc, comb, t0, t1, prim, sh, env, keyScale, lodFrac, primLodFrac, k5);
    ivec3 ea = ivec3(special_expand(ra.r), special_expand(ra.g), special_expand(ra.b));
    ivec3 eb = ivec3(special_expand(rb.r), special_expand(rb.g), special_expand(rb.b));
    ivec3 ec = ivec3(sext9(rc.r), sext9(rc.g), sext9(rc.b));
    ivec3 ed = ivec3(special_expand(rd.r), special_expand(rd.g), special_expand(rd.b));
    ivec3 prod = (ea - eb) * ec + 0x80;
    rgb = sext16_v3((prod >> 8) + ed);
  }
  int v_ad = comb_pick_a_abd(ad, comb, t0, t1, prim, sh, env);
  int alpha;
  if (aa == ab || ac == 7) {
    alpha = special_expand(v_ad);
  } else {
    int v_aa = comb_pick_a_abd(aa, comb, t0, t1, prim, sh, env);
    int v_ab = comb_pick_a_abd(ab, comb, t0, t1, prim, sh, env);
    int v_ac = comb_pick_a_c(ac, t0, t1, prim, sh, env, lodFrac, primLodFrac);
    int prod = (special_expand(v_aa) - special_expand(v_ab)) * sext9(v_ac) + 0x80;
    alpha = sext16((prod >> 8) + special_expand(v_ad));
  }
  return ivec4(rgb, alpha);
}

void main() {
  ivec2 phys = ivec2(gl_FragCoord.xy);
  ivec2 nat = phys >> u_scaleShift;
  ivec2 sub = phys & u_scaleShift;
  int px = nat.x;
  int py = nat.y;
  ivec4 p0 = v_p0;
  ivec4 p1 = v_p1;
  ivec4 p2 = v_p2;
  ivec4 p3 = v_p3;

  int xh0 = p0.x, xm0 = p0.y, xl0 = p0.z, dxhdy = p0.w;
  int dxmdy = p1.x, dxldy = p1.y, yh = p1.z, ym = p1.w;
  int yl = p2.x;
  int flags = p2.y & 0xff;
#ifndef RDP_FLAT
  int tileBase = (p2.y >> 8) & 0x3f;
  int tmemRow = (p2.y >> 16) & 0x3ff;
  int tileSetRow = p2.z;
#endif

  // Interlace field check
  if ((flags & 8) != 0 && ((py & 1) != 0) != ((flags & 16) != 0)) discard;

  bool isRect = (flags & 32) != 0;
  // FILL-mode rectangles are pre-scissored to exact integer pixel bounds in queueRectPrimitive.
  if (isRect && ((uint(v_p12.x) >> 20u) & 3u) == 3u) {
    ivec4 p14Fill = texelFetch(u_prims, ivec2(14, v_prim), 0);
    uint fc = uint(p14Fill.y);
    uint w = (fc >> (uint(((px & 1) ^ 1) * 16))) & 0xffffu;
    vec3 rgb = vec3(convert_rgba16(w).rgb) / 255.0;
    outColor = vec4(rgb, 1.0);
    return;
  }

  bool flip = (flags & 1) != 0;
  int yhBase = yh & ~3;
  int ySub = py * 4;
  int ylo = max(yh, p3.y);
  int yhi = min(yl, p3.w);
  int loSc = p3.x << 1;
  int hiSc = p3.z << 1;

  // Fast single-subline exact ownership test for 2x triangles BEFORE fetching any other state!
  // At 2x, physical fragment centers sit at subline (1 + 2*sub.y) and X-eighth (2 + 4*sub.x).
  // Half-open [l, r) guarantees exact partition of unity across shared edges (zero cracks/teeth).
  bool hiResTri = (u_scaleShift != 0) && !isRect && ((flags & 64) == 0);
  uint covMask = 0xffu;
  int cov = 8;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  int startX = 0;
  int endX = 0;
#endif
  if (hiResTri) {
    int ys = ySub + 1 + sub.y * 2;
    if (ys < ylo || ys >= yhi) discard;
    int xh = xh0 + (ys - yhBase) * dxhdy;
    int xl = (ys < ym) ? (xm0 + (ys - yhBase) * dxmdy) : (xl0 + (ys - ym) * dxldy);
    xl = quantize_x(sext27(xl));
    xh = quantize_x(sext27(xh));
    int l = flip ? xh : xl;
    int r = flip ? xl : xh;
    if ((l >> 1) > (r >> 1)) discard;
    int cl = clamp(l, loSc, hiSc);
    int cr = clamp(r, loSc, hiSc);
    int sx = (px << 3) + 2 + sub.x * 4;
    if (sx < cl || sx >= cr) discard;
  }

  ivec4 p12 = v_p12;
  uint om0 = uint(p12.x);
  uint om1 = uint(p12.y);
  uint cycle = (om0 >> 20u) & 3u;
  bool aa = ((om1 >> 3u) & 1u) != 0u;

  if (!hiResTri) {
    int xleft0, xleft1, xleft2, xleft3;
    int xright0, xright1, xright2, xright3;
    int minXl = 0xffff;
    int maxXr = 0;
    bool allOver = true;
    bool allUnder = true;

    for (int k = 0; k < 4; k++) {
      int ys = ySub + k;
      bool clipY = (ys < ylo || ys >= yhi);
      int xh = xh0 + (ys - yhBase) * dxhdy;
      int xl = (ys < ym) ? (xm0 + (ys - yhBase) * dxmdy) : (xl0 + (ys - ym) * dxldy);
      xl = quantize_x(sext27(xl));
      xh = quantize_x(sext27(xh));
      int l = flip ? xh : xl;
      int r = flip ? xl : xh;
      bool inv = ((l >> 1) > (r >> 1)) || clipY;
      allOver = allOver && (min(l, r) >= hiSc);
      allUnder = allUnder && (max(l, r) < loSc);
      int cl = inv ? 0xffff : clamp(l, loSc, hiSc);
      int cr = inv ? 0 : clamp(r, loSc, hiSc);
      minXl = min(minXl, cl);
      maxXr = max(maxXr, cr);
      if (k == 0) { xleft0 = cl; xright0 = cr; }
      else if (k == 1) { xleft1 = cl; xright1 = cr; }
      else if (k == 2) { xleft2 = cl; xright2 = cr; }
      else { xleft3 = cl; xright3 = cr; }
    }

#if !defined(RDP_FLAT) && !defined(RDP_1C)
    startX = minXl >> 3;
    endX = maxXr >> 3;
    if (minXl == 0xffff || allOver || allUnder || px < startX || px > endX) discard;
#else
    if (minXl == 0xffff || allOver || allUnder || px < (minXl >> 3) || px > (maxXr >> 3)) discard;
#endif

    covMask = 0u;
    cov = 0;
    if (cycle >= 2u) {
      covMask = 0xffu;
      cov = 8;
    } else
    if (!aa) {
      int x0 = (xleft0 + 7) >> 3;
      int x1 = (xright0 - 1) >> 3;
      if (px < x0 || px > x1) discard;
      covMask = 0xffu;
      cov = 8;
    } else {
      int bx = px << 3;
      if (bx + 0 >= xleft0 && bx + 0 < xright0) { covMask |= 1u; cov++; }
      if (bx + 4 >= xleft0 && bx + 4 < xright0) { covMask |= 2u; cov++; }
      if (bx + 2 >= xleft1 && bx + 2 < xright1) { covMask |= 4u; cov++; }
      if (bx + 6 >= xleft1 && bx + 6 < xright1) { covMask |= 8u; cov++; }
      if (bx + 0 >= xleft2 && bx + 0 < xright2) { covMask |= 16u; cov++; }
      if (bx + 4 >= xleft2 && bx + 4 < xright2) { covMask |= 32u; cov++; }
      if (bx + 2 >= xleft3 && bx + 2 < xright3) { covMask |= 64u; cov++; }
      if (bx + 6 >= xleft3 && bx + 6 < xright3) { covMask |= 128u; cov++; }
      if (cov == 0) discard;
    }
  }

  // FILL mode (non-clear FillRect inside a draw batch)
  if (cycle == 3u) {
    ivec4 p14Fill = texelFetch(u_prims, ivec2(14, v_prim), 0);
    uint fc = uint(p14Fill.y);
    uint w = (fc >> (uint(((px & 1) ^ 1) * 16))) & 0xffffu;
    vec3 rgb = vec3(convert_rgba16(w).rgb) / 255.0;
    outColor = vec4(rgb, 1.0);
    return;
  }

  // Span attribute setup at scanline py
  int dy = py - (yh >> 2);
  int xhSpan = xh0 + dy * (dxhdy << 2);
  bool doOffset = (flags & 2) != 0;
  if (doOffset) xhSpan += 3 * dxhdy;
  int baseX = xhSpan >> 15;
  int xfrac = ((flags & 4) != 0) ? 0 : ((xhSpan >> 7) & 0xff);

#ifndef RDP_FLAT
  bool perspective = ((om0 >> 19u) & 1u) != 0u;
  bool tlut = ((om0 >> 15u) & 1u) != 0u;
#endif
  bool alphaTest = (om1 & 1u) != 0u;

#if !defined(RDP_FLAT) && !defined(RDP_1C)
  // COPY mode
  if (cycle == 2u) {
    ivec4 stzw0 = texelFetch(u_prims, ivec2(8, v_prim), 0);
    ivec4 dstzw_dx = texelFetch(u_prims, ivec2(9, v_prim), 0);
    ivec4 dstzw_de = texelFetch(u_prims, ivec2(10, v_prim), 0);
    ivec4 dstzw_dy = texelFetch(u_prims, ivec2(11, v_prim), 0);
    ivec4 dstzwDiff = ivec4(0);
    if (doOffset) {
      ivec4 deh = dstzw_de & ~0x1ff;
      ivec4 dyh = dstzw_dy & ~0x1ff;
      dstzwDiff = deh - (deh >> 2) - dyh + (dyh >> 2);
    }
    ivec4 spStzw = (((stzw0 + dy * dstzw_de) & ~0x1ff) + dstzwDiff - xfrac * ((dstzw_dx >> 8) & ~1)) & ~0x3ff;
    int dxC = flip ? (px - startX) : (endX - px);
    int sOff = dxC & 3;
    int lerpDx = (dxC >> 2) * (flip ? 1 : -1);
    ivec3 stw;
    stw.x = (spStzw.x + (dstzw_dx.x & ~0x1f) * lerpDx) >> 16;
    stw.y = (spStzw.y + (dstzw_dx.y & ~0x1f) * lerpDx) >> 16;
    stw.z = (spStzw.w + (dstzw_dx.w & ~0x1f) * lerpDx) >> 16;
    bool ov = false;
    ivec2 st = perspective ? persp_div(stw, ov) : stw.xy;
    uint word = sample_copy_word(tileSetRow, tmemRow, tileBase & 7, st, sOff, tlut);
    if (alphaTest && (word & 1u) == 0u) discard;
    vec3 rgb = vec3(convert_rgba16(word).rgb) / 255.0;
    outColor = vec4(rgb, 1.0);
    return;
  }
#endif

  // 1-cycle / 2-cycle shading pipeline (depth uses fixed-function hardware vertex Z — zero gl_FragDepth!)
  int dx = px - baseX;
  bool isInterior = !hiResTri && (covMask == 0xffu);
  int xoff = 0, yoff = 0;
  if (hiResTri) {
    // Center 2x2 subpixel attribute offsets symmetrically (-0.25, +0.25) around N64's native
    // (px, py) interior sample point so 2x HD triangles retain subpixel sharpness without shifting
    // 3D textures/UI quads by (+0.5, +0.5) native px relative to SW RDP and 1x mode.
    xoff = 2 * sub.x - 1;
    yoff = 2 * sub.y - 1;
  } else if (!isInterior) {
    int first = 0;
    uint m = covMask;
    while ((m & 1u) == 0u && first < 7) { m >>= 1u; first++; }
    yoff = first >> 1;
    xoff = ((first & 1) << 1) + (yoff & 1);
  }

  // Shade RGBA interpolation (only fetch 4 shade vectors when combiner/blender actually reads shade)
  int usageFlags = p2.w & 0xff;
#ifndef RDP_FLAT
  bool useT0 = (usageFlags & 1) != 0;
#endif
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  bool useT1 = (usageFlags & 2) != 0;
  bool useLod = (usageFlags & 4) != 0;
  bool texLod = ((om0 >> 16u) & 1u) != 0u;
#endif
  bool useShade = (usageFlags & 8) != 0;
  bool useP13 = (usageFlags & 16) != 0;
  bool useP14 = (usageFlags & 32) != 0;

  ivec4 shade = ivec4(0);
  if (useShade) {
    ivec4 rgba0 = texelFetch(u_prims, ivec2(4, v_prim), 0);
    ivec4 drgba_dx = texelFetch(u_prims, ivec2(5, v_prim), 0);
    ivec4 drgba_de = texelFetch(u_prims, ivec2(6, v_prim), 0);
    ivec4 drgba_dy = texelFetch(u_prims, ivec2(7, v_prim), 0);
    ivec4 drgbaDiff = ivec4(0);
    if (doOffset) {
      ivec4 deh = drgba_de & ~0x1ff;
      ivec4 dyh = drgba_dy & ~0x1ff;
      drgbaDiff = deh - (deh >> 2) - dyh + (dyh >> 2);
    }
    ivec4 spRgba = (((rgba0 + dy * drgba_de) & ~0x1ff) + drgbaDiff - xfrac * ((drgba_dx >> 8) & ~1)) & ~0x3ff;
    ivec4 shRaw = spRgba + (drgba_dx & ~0x1f) * dx;
    uvec4 sh16 = (uvec4(shRaw) >> 14u) & 0xffffu;
    ivec4 shSnap = ivec4((sh16 ^ 0x8000u) - 0x8000u) * 4;
    if (!isInterior) {
      shSnap += xoff * (drgba_dx >> 14) + yoff * (drgba_dy >> 14);
    }
    shade = clamp9_v4(shSnap >> 4);
  }

  // Combiner register decode
  uint c0 = uint(p12.z);
  uint c1 = uint(p12.w);
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  bool multiCycle = (cycle == 1u);
  int c0_a = int((c0 >> 20u) & 0xfu), c0_b = int((c1 >> 28u) & 0xfu), c0_c = int((c0 >> 15u) & 0x1fu), c0_d = int((c1 >> 15u) & 7u);
  int c0_aa = int((c0 >> 12u) & 7u), c0_ab = int((c1 >> 12u) & 7u), c0_ac = int((c0 >> 9u) & 7u), c0_ad = int((c1 >> 9u) & 7u);
#endif
  int c1_a = int((c0 >> 5u) & 0xfu), c1_b = int((c1 >> 24u) & 0xfu), c1_c = int(c0 & 0x1fu), c1_d = int((c1 >> 6u) & 7u);
  int c1_aa = int((c1 >> 21u) & 7u), c1_ab = int((c1 >> 3u) & 7u), c1_ac = int((c1 >> 18u) & 7u), c1_ad = int(c1 & 7u);

  ivec4 tex0 = ivec4(0);
  ivec4 tex1 = ivec4(0);
  int lodFrac = 0;
  ivec4 p13 = useP13 ? texelFetch(u_prims, ivec2(13, v_prim), 0) : ivec4(0);

#ifdef RDP_1C
  if (useT0) {
    ivec4 stzw0 = texelFetch(u_prims, ivec2(8, v_prim), 0);
    ivec4 dstzw_dx = texelFetch(u_prims, ivec2(9, v_prim), 0);
    ivec4 dstzw_de = texelFetch(u_prims, ivec2(10, v_prim), 0);
    ivec4 dstzw_dy = texelFetch(u_prims, ivec2(11, v_prim), 0);
    ivec4 dstzwDiff = ivec4(0);
    if (doOffset) {
      ivec4 deh = dstzw_de & ~0x1ff;
      ivec4 dyh = dstzw_dy & ~0x1ff;
      dstzwDiff = deh - (deh >> 2) - dyh + (dyh >> 2);
    }
    ivec4 spStzw = (((stzw0 + dy * dstzw_de) & ~0x1ff) + dstzwDiff - xfrac * ((dstzw_dx >> 8) & ~1)) & ~0x3ff;
    int ds = dstzw_dx.x & ~0x1f;
    int dt = dstzw_dx.y & ~0x1f;
    int dw = dstzw_dx.w & ~0x1f;
    int sRaw = spStzw.x + ds * dx;
    int tRaw = spStzw.y + dt * dx;
    int wRaw = spStzw.w + dw * dx;
    if (hiResTri) {
      sRaw += xoff * (ds >> 2) + yoff * (dstzw_dy.x >> 2);
      tRaw += xoff * (dt >> 2) + yoff * (dstzw_dy.y >> 2);
      int wSub = wRaw + xoff * (dw >> 2) + yoff * (dstzw_dy.w >> 2);
      if (wRaw <= 0 || wSub > 0) wRaw = wSub;
    }
    ivec3 stw = ivec3(sRaw >> 16, tRaw >> 16, wRaw >> 16);
    bool ov = false;
    ivec2 st = perspective ? persp_div(stw, ov) : stw.xy;
    bool tlutType = ((om0 >> 14u) & 1u) != 0u;
    bool sampleQuad = ((om0 >> 13u) & 1u) != 0u;
    bool midTexel = ((om0 >> 12u) & 1u) != 0u;
    bool bilerp0 = ((om0 >> 11u) & 1u) != 0u;
    tex0 = sample_tile(tileSetRow, tmemRow, tileBase & 7, st, tlut, tlutType, sampleQuad, midTexel, bilerp0);
  }
#elif !defined(RDP_FLAT)
  if (useT0 || useT1 || useLod) {
    ivec4 stzw0 = texelFetch(u_prims, ivec2(8, v_prim), 0);
    ivec4 dstzw_dx = texelFetch(u_prims, ivec2(9, v_prim), 0);
    ivec4 dstzw_de = texelFetch(u_prims, ivec2(10, v_prim), 0);
    ivec4 dstzw_dy = texelFetch(u_prims, ivec2(11, v_prim), 0);
    ivec4 dstzwDiff = ivec4(0);
    if (doOffset) {
      ivec4 deh = dstzw_de & ~0x1ff;
      ivec4 dyh = dstzw_dy & ~0x1ff;
      dstzwDiff = deh - (deh >> 2) - dyh + (dyh >> 2);
    }
    ivec4 spStzw = (((stzw0 + dy * dstzw_de) & ~0x1ff) + dstzwDiff - xfrac * ((dstzw_dx >> 8) & ~1)) & ~0x3ff;
    int ds = dstzw_dx.x & ~0x1f;
    int dt = dstzw_dx.y & ~0x1f;
    int dw = dstzw_dx.w & ~0x1f;
    int sRaw = spStzw.x + ds * dx;
    int tRaw = spStzw.y + dt * dx;
    int wRaw = spStzw.w + dw * dx;
    // Live Portraits: keep rectangle coverage and shade unchanged. Only advance the
    // texture coordinates by half a pixel for the second column/row (also handles flip).
    if (isRect && (p2.w >> 16) != 0) {
      sRaw += sub.x * (ds >> 1) + sub.y * (dstzw_dy.x >> 1);
      tRaw += sub.x * (dt >> 1) + sub.y * (dstzw_dy.y >> 1);
    }
    if (hiResTri) {
      sRaw += xoff * (ds >> 2) + yoff * (dstzw_dy.x >> 2);
      tRaw += xoff * (dt >> 2) + yoff * (dstzw_dy.y >> 2);
      int wSub = wRaw + xoff * (dw >> 2) + yoff * (dstzw_dy.w >> 2);
      if (wRaw <= 0 || wSub > 0) wRaw = wSub;
    }
    ivec3 stw = ivec3(sRaw >> 16, tRaw >> 16, wRaw >> 16);
    bool ov = false;
    ivec2 st = perspective ? persp_div(stw, ov) : stw.xy;

    int t0Idx = tileBase & 7;
    int t1Idx = (tileBase + 1) & 7;
    int dir = flip ? 1 : -1;

    if (useLod) {
      int maxLevel = (tileBase >> 3) & 7;
      bool detail = ((om0 >> 18u) & 1u) != 0u;
      bool sharpen = ((om0 >> 17u) & 1u) != 0u;
      if (u_fastTex != 0 || (maxLevel == 0 && !sharpen && !detail)) {
        if (texLod) t1Idx = t0Idx;
        lodFrac = 0xff;
      } else {
        ivec3 stwX = ivec3((sRaw + dir * ds) >> 16, (tRaw + dir * dt) >> 16, (wRaw + dir * dw) >> 16);
        bool ovX = false;
        ivec2 stDx = perspective ? persp_div(stwX, ovX) : stwX.xy;

        ivec3 stwY = ivec3(
          (sRaw + (dstzw_dy.x & ~0x7fff)) >> 16,
          (tRaw + (dstzw_dy.y & ~0x7fff)) >> 16,
          (wRaw + (dstzw_dy.w & ~0x7fff)) >> 16
        );
        bool ovY = false;
        ivec2 stDy = perspective ? persp_div(stwY, ovY) : stwY.xy;

        int minLod = int((uint(p13.x) >> 8u) & 31u);
        lodFrac = compute_lod_2c(t0Idx, t1Idx, maxLevel, minLod, st, stDx, stDy, ov || ovX || ovY, texLod, sharpen, detail);
      }
    }

    bool tlutType = ((om0 >> 14u) & 1u) != 0u;
    bool sampleQuad = ((om0 >> 13u) & 1u) != 0u;
    bool midTexel = ((om0 >> 12u) & 1u) != 0u;
    bool bilerp0 = ((om0 >> 11u) & 1u) != 0u;
    bool bilerp1 = ((om0 >> 10u) & 1u) != 0u;

    for (int pass = 0; pass < 2; pass++) {
      if (pass == 0 && !useT0) continue;
      if (pass == 1 && !useT1) break;
      int sTile = t0Idx;
      ivec2 sSt = st;
      bool sBil = bilerp0;
      if (pass == 1) {
        sBil = bilerp1;
        if (!multiCycle) {
          // 1-cycle TEXEL1 pipelines the next pixel's sample from tile0 (raster.rs:7288)
          ivec3 stwNext = ivec3((sRaw + dir * ds) >> 16, (tRaw + dir * dt) >> 16, (wRaw + dir * dw) >> 16);
          bool ovN = false;
          sSt = perspective ? persp_div(stwNext, ovN) : stwNext.xy;
        } else {
          sTile = t1Idx;
        }
      }
      ivec4 sampleOut = sample_tile(tileSetRow, tmemRow, sTile, sSt, tlut, tlutType, sampleQuad, midTexel, sBil);
      if (pass == 0) tex0 = sampleOut; else tex1 = sampleOut;
    }
  }
#endif

  ivec4 p14 = useP14 ? texelFetch(u_prims, ivec2(14, v_prim), 0) : ivec4(0);
  ivec4 prim = useP13 ? unpack_rgba(uint(p13.y)) : ivec4(0);
  int primLodFrac = useP13 ? int(uint(p13.x) & 0xffu) : 0;
  ivec4 env = useP13 ? unpack_rgba(uint(p13.z)) : ivec4(0);
  ivec4 fog = useP13 ? unpack_rgba(uint(p13.w)) : ivec4(0);
  ivec4 blendCol = useP14 ? unpack_rgba(uint(p14.x)) : ivec4(0);

  int k4 = useP14 ? int((uint(p14.z) >> 9u) & 0x1ffu) : 0;
  int k5 = useP14 ? int(uint(p14.z) & 0x1ffu) : 0;
  ivec3 keyCenter = ivec3(0);
  ivec3 keyScale = ivec3(0);
  int noise = 0;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  // STW interpolation never consumes the Z lane. Reuse it for key and noise
  // registers so a primitive fits in 15 RGBA32I texels.
  if ((usageFlags & 64) != 0) {
    uint gb1 = uint(texelFetch(u_prims, ivec2(9, v_prim), 0).z);
    uint r1 = uint(texelFetch(u_prims, ivec2(10, v_prim), 0).z);
    keyCenter = ivec3(int((r1 >> 8u) & 0xffu), int((gb1 >> 24u) & 0xffu), int((gb1 >> 8u) & 0xffu));
    keyScale = ivec3(int(r1 & 0xffu), int((gb1 >> 16u) & 0xffu), int(gb1 & 0xffu));
  }
  // @ref LLP 0004#d5 — Derive noise from deterministic RDP primitive count,
  // never the staging slot index v_prim, so coalesced batches and replays match.
  // Bit-mix (px, py, noiseSeed) so G_CCMUX_NOISE / alphaDith avoid linear diagonal banding.
  if ((usageFlags & 128) != 0) {
    int noiseSeed = texelFetch(u_prims, ivec2(8, v_prim), 0).z;
    uint nh = uint(px) * 0x27d4eb2du ^ uint(py) * 0x165667b1u ^ uint(noiseSeed) * 0x9e3779b1u;
    nh ^= nh >> 15u;
    nh *= 0x85ebca6bu;
    nh ^= nh >> 13u;
    nh *= 0xc2b2ae35u;
    nh ^= nh >> 16u;
    noise = int((nh & 0x1fu) << 3u);
  }
#endif

  bool alphaCvgSel = ((om1 >> 13u) & 1u) != 0u;
  bool cvgTimesAlpha = ((om1 >> 12u) & 1u) != 0u;

  ivec4 combined;
  int alphaRef = 0;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (multiCycle) {
    ivec4 cyc0 = run_combiner(c0_a, c0_b, c0_c, c0_d, c0_aa, c0_ab, c0_ac, c0_ad,
                              ivec4(0), tex0, tex1, prim, shade, env,
                              keyCenter, keyScale, k4, k5, lodFrac, primLodFrac, noise);
    if (alphaTest) {
      int ca = clamp9(cyc0.a);
      int expA = ca + ((ca + 1) >> 8);
      if (alphaCvgSel) expA = cvgTimesAlpha ? ((expA * cov + 4) >> 3) : (cov << 5);
      alphaRef = clamp(expA, 0, 255);
    }
    // Cycle 1 sees texel0 = tex1, texel1 = tex0 (N64 2-cycle pipeline swap)
    ivec4 cyc1 = run_combiner(c1_a, c1_b, c1_c, c1_d, c1_aa, c1_ab, c1_ac, c1_ad,
                              cyc0, tex1, tex0, prim, shade, env,
                              keyCenter, keyScale, k4, k5, lodFrac, primLodFrac, noise);
    combined = clamp9_v4(cyc1);
  } else
#endif
  {
    ivec4 cyc0 = run_combiner(c1_a, c1_b, c1_c, c1_d, c1_aa, c1_ab, c1_ac, c1_ad,
                              ivec4(0), tex0, tex1, prim, shade, env,
                              keyCenter, keyScale, k4, k5, lodFrac, primLodFrac, noise);
    combined = clamp9_v4(cyc0);
    if (alphaTest) {
      int expA = combined.a + ((combined.a + 1) >> 8);
      if (alphaCvgSel) expA = cvgTimesAlpha ? ((expA * cov + 4) >> 3) : (cov << 5);
      alphaRef = clamp(expA, 0, 255);
    }
  }

  // Final coverage/alpha modulation
  int expA = combined.a + ((combined.a + 1) >> 8);
  int modA = cvgTimesAlpha ? ((expA * cov + 4) >> 3) : (cov << 5);
  int finalCov = cvgTimesAlpha ? (modA >> 5) : cov;
  if (alphaCvgSel) expA = modA;
  combined.a = clamp(expA, 0, 255);

  // Alpha test & zero-coverage kill (raster.rs:7748 — kill zero coverage when AA enabled;
  // pixel.rs:1166,1601 — COLOR_ON_CVG with finalCov == 0 never wraps cur_coverage<=7, so final
  // cycle outputs modes[2], which is CLR_MEM (discard) when fm == 1).
  bool colorOnCvg = ((om1 >> 7u) & 1u) != 0u;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  int fmFinal = multiCycle ? int((om1 >> 20u) & 3u) : int((om1 >> 22u) & 3u);
#else
  int fmFinal = int((om1 >> 22u) & 3u);
#endif
  if (finalCov == 0 && (aa || (colorOnCvg && fmFinal == 1))) discard;
  if (alphaTest) {
#if !defined(RDP_FLAT) && !defined(RDP_1C)
    bool alphaDith = ((om1 >> 1u) & 1u) != 0u;
    int thresh = alphaDith ? (noise & 0xff) : blendCol.a;
#else
    int thresh = blendCol.a;
#endif
    if (alphaRef < thresh) discard;
  }

  // Blender Cycle 0 (in 2-cycle mode, typically Fog or passthrough)
  ivec3 rgb = combined.rgb;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  if (multiCycle) {
    int p0m = int((om1 >> 30u) & 3u);
    int a0m = int((om1 >> 26u) & 3u);
    int m0m = int((om1 >> 22u) & 3u);
    int b0m = int((om1 >> 18u) & 3u);
    if (p0m != 1 && m0m != 1) {
      ivec3 cP = (p0m == 0) ? rgb : ((p0m == 2) ? blendCol.rgb : fog.rgb);
      ivec3 cM = (m0m == 0) ? rgb : ((m0m == 2) ? blendCol.rgb : fog.rgb);
      int a0 = (a0m == 0) ? combined.a : ((a0m == 1) ? fog.a : ((a0m == 2) ? shade.a : 0));
      int b0 = (b0m == 0) ? (255 - a0) : ((b0m == 2) ? 255 : 0);
      int a0s = a0 >> 3;
      int b0s = (b0 >> 3) + 1;
      rgb = ((cP * a0s + cM * b0s) >> 5) & 0xff;
    }
  }
#endif

  // Final Blender Cycle -> hardware GL blend or opaque output
  int hwBlend = (p2.w >> 8) & 7;
#if !defined(RDP_FLAT) && !defined(RDP_1C)
  int fp = multiCycle ? int((om1 >> 28u) & 3u) : int((om1 >> 30u) & 3u);
  int fa = multiCycle ? int((om1 >> 24u) & 3u) : int((om1 >> 26u) & 3u);
  int fm = multiCycle ? int((om1 >> 20u) & 3u) : int((om1 >> 22u) & 3u);
  int fb = multiCycle ? int((om1 >> 16u) & 3u) : int((om1 >> 18u) & 3u);
#else
  int fp = int((om1 >> 30u) & 3u);
  int fa = int((om1 >> 26u) & 3u);
  int fm = int((om1 >> 22u) & 3u);
  int fb = int((om1 >> 18u) & 3u);
#endif

  if (hwBlend == 0) {
    // Opaque (no framebuffer read): evaluate final cycle in-shader if non-memory fog/blendColor
    if (((om1 >> 14u) & 1u) != 0u && fp != 1 && fm != 1 && !(fp == fm && fb == 0)) {
      ivec3 cP = (fp == 0) ? rgb : ((fp == 2) ? blendCol.rgb : fog.rgb);
      ivec3 cM = (fm == 0) ? rgb : ((fm == 2) ? blendCol.rgb : fog.rgb);
      int a0 = (fa == 0) ? combined.a : ((fa == 1) ? fog.a : ((fa == 2) ? shade.a : 0));
      int b0 = (fb == 0) ? (255 - a0) : ((fb == 2) ? 255 : 0);
      rgb = ((cP * (a0 >> 3) + cM * ((b0 >> 3) + 1)) >> 5) & 0xff;
    } else if (fp == 2) {
      rgb = blendCol.rgb;
    } else if (fp == 3) {
      rgb = fog.rgb;
    }
    outColor = vec4(vec3(rgb) / 255.0, 1.0);
  } else {
    // Hardware-blended XLU against framebuffer memory
    int srcSel = (fp == 1) ? fm : fp;
    ivec3 srcRgb = (srcSel == 0) ? rgb : ((srcSel == 2) ? blendCol.rgb : fog.rgb);
    int a0 = (fa == 0) ? combined.a : ((fa == 1) ? fog.a : ((fa == 2) ? shade.a : 0));
    if (((om1 >> 7u) & 1u) != 0u && cov < 8) {
      // COLOR_ON_CVG: scale partial-coverage XLU alpha by cov/8 so adjacent XLU seams don't double-blend
      a0 = (a0 * cov + 4) >> 3;
    }
    // N64 hardware blender bypasses blending when final-cycle fa==0, fb==0, pixel_a==255
    // (pixel.rs:1196), and otherwise uses 5-bit quantized a0s = (a0 >> 3) over 32 so
    // b0s = ((255 - a0) >> 3) + 1 = 32 - a0s matches (1.0 - float(a0 >> 3) / 32.0) exactly.
    float alphaF = (a0 == 255 && fa == 0 && fb == 0) ? 1.0 : (float(a0 >> 3) * (1.0 / 32.0));
    outColor = vec4(vec3(srcRgb) / 255.0, alphaF);
  }
}
`;
const FS_RDP = `#version 300 es\n` + FS_RDP_BODY;
const FS_RDP_1C = `#version 300 es\n#define RDP_1C 1\n` + FS_RDP_BODY;
const FS_RDP_FLAT = `#version 300 es\n#define RDP_FLAT 1\n` + FS_RDP_BODY;

const VS_PRESENT = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  vec2 p = vec2((gl_VertexID & 1) << 2, (gl_VertexID & 2) << 1) - 1.0;
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

const FS_PRESENT = `#version 300 es
precision highp float;
uniform sampler2D u_tex;
uniform vec2 u_uvOffset;
uniform vec2 u_uvScale;
uniform float u_invFbHeight;
uniform float u_fieldRow; // First row of an interlaced field, or -1
in vec2 v_uv;
out vec4 o;
void main() {
  vec2 uv = u_uvOffset + v_uv * u_uvScale;
  // An interlaced field shows every other row. The rows between belong to the other field and
  // may be stale, so sample the middle of this field's rows only.
  if (u_fieldRow >= 0.0) {
    uv.y = (u_fieldRow + 2.0 * floor((uv.y / u_invFbHeight - u_fieldRow) * 0.5) + 0.5) * u_invFbHeight;
  }
  // N64 VI scans linear RDRAM stride; horizontal overscan past fb width wraps onto the next row.
  if (u_invFbHeight > 0.0 && uv.x >= 1.0) {
    float wrap = floor(uv.x);
    uv.x -= wrap;
    uv.y += wrap * u_invFbHeight;
  }
  o = vec4(texture(u_tex, uv).rgb, 1.0);
}
`;

// GPU-side framebuffer-to-TMEM shader (LoadTile / LoadBlock reading an RGBA5551 ColorTarget).
// Renders directly into the 2048x1 R16UI live TMEM working buffer with zero gl.readPixels stalls.
const FS_FB_TO_TMEM = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D u_srcTex;
uniform ivec4 u_p0; // (srcScale, srcPhysW, srcPhysH, srcFbW)
uniform ivec4 u_p1; // (basePix, tiWidth, tmemOff, tmemStride)
uniform ivec4 u_p2; // (width, height, isBlock, dxt)
out uint o_word;
void main() {
  int idx = int(gl_FragCoord.x);
  int rel = (idx - u_p1.z) & 2047;
  int fbPix = 0;
  if (u_p2.z != 0) {
    if (rel >= u_p2.x) discard;
    int qw = rel >> 2;
    int rowOdd = ((qw * u_p2.w) >> 16) & 1;
    int x = rel ^ (1 | (rowOdd << 1));
    fbPix = u_p1.x + x;
  } else {
    int y = 0;
    int xRaw = rel;
    if (u_p1.w > 0) {
      y = rel / u_p1.w;
      xRaw = rel - y * u_p1.w;
      if (y >= u_p2.y || xRaw >= u_p2.x) discard;
    } else {
      if (rel >= u_p2.x) discard;
      y = u_p2.y - 1;
    }
    int x = xRaw ^ (1 | ((y & 1) << 1));
    fbPix = u_p1.x + y * u_p1.y + x;
  }
  if (fbPix < 0) discard;
  int srcFbW = u_p0.w;
  int srcY = fbPix / srcFbW;
  int srcX = fbPix - srcY * srcFbW;
  int sc = u_p0.x;
  int maxX = u_p0.y - 1;
  int maxY = u_p0.z - 1;
  vec4 col;
  if (sc == 2) {
    int bx = srcX * 2;
    int by = srcY * 2;
    col = 0.25 * (
      texelFetch(u_srcTex, ivec2(clamp(bx, 0, maxX), clamp(by, 0, maxY)), 0) +
      texelFetch(u_srcTex, ivec2(clamp(bx + 1, 0, maxX), clamp(by, 0, maxY)), 0) +
      texelFetch(u_srcTex, ivec2(clamp(bx, 0, maxX), clamp(by + 1, 0, maxY)), 0) +
      texelFetch(u_srcTex, ivec2(clamp(bx + 1, 0, maxX), clamp(by + 1, 0, maxY)), 0)
    );
  } else {
    col = texelFetch(u_srcTex, ivec2(clamp(srcX, 0, maxX), clamp(srcY, 0, maxY)), 0);
  }
  uvec3 c = uvec3(clamp(round(col.rgb * 255.0), 0.0, 255.0));
  uint a1 = col.a >= 0.5 ? 1u : 0u;
  o_word = ((c.r >> 3u) << 11u) | ((c.g >> 3u) << 6u) | ((c.b >> 3u) << 1u) | a1;
}
`;

interface ColorTarget {
  cBase: number;
  width: number;
  height: number;
  validRows: number;
  minYDrawn: number;
  rowStrideWords: number;
  lastWordMask: number;
  covBits: Uint32Array;
  rowFull: Uint8Array;
  fullRowCount: number;
  invalidatedByHost: boolean;
  needsFullCoverage: boolean;
  hadOpaqueTri: boolean;
  viewportClearRows: number;
  scClearX0: number;
  scClearX1: number;
  scClearY0: number;
  scClearY1: number;
  scClearRows: number;
  needsClearOnBind: boolean;
  zFarRowLo: number;
  zFarRowHi: number;
  physW: number;
  physH: number;
  tex: WebGLTexture;
  fbo: WebGLFramebuffer;
  fbosByZ: Map<DepthTarget, WebGLFramebuffer>;
  lastDt: DepthTarget | null;
  lastZFbo: WebGLFramebuffer | null;
  activeFbo: WebGLFramebuffer;
  lastTouchedFrame: number;
  valid: boolean;
}

interface DepthTarget {
  zBase: number;
  width: number;
  height: number;
  physW: number;
  physH: number;
  rbo: WebGLRenderbuffer;
  initialized: boolean;
  lastClearSeq: number;
}

/**
 * Adaptive GPU-RDP visual quality tier (purely local presentation, zero RDRAM/determinism impact):
 * - `0`: Full `2x` HD (`640x480`), exact N64 3-tap/4-tap bilinear filtering & 2-cycle LOD.
 * - `1`: Native `1x` (`320x240`, -75% fragment pixels & GPU heat), exact N64 bilinear filtering & LOD.
 * - `2`: Native `1x` (`320x240`) + 1-tap nearest-center texture sampling (`fastTex`, -3x texture fetches).
 */
export type WebGl2RdpQualityTier = 0 | 1 | 2;

export interface WebGl2RdpOptions {
  /** Internal supersampling scale factor (default `2` for native 640x480 HD output). */
  scale?: 1 | 2;
  /** Skip multi-tap N64 bilinear/LOD texture filtering for 1-tap fast sampling (default `false`). */
  fastTex?: boolean;
  /** Optional initial adaptive quality tier (`0` = 2x HD, `1` = 1x native, `2` = 1x + fastTex). */
  qualityTier?: WebGl2RdpQualityTier;
}

export interface ViMeta {
  origin: number;
  width: number;
  ctrl: number;
  hVideo: number;
  vVideo: number;
  xScale: number;
  yScale: number;
}

export interface WebGl2RdpStats {
  batches: number;
  draws: number;
  glDrawCalls: number;
  fboPresents: number;
  swFallbacks: number;
  readbacks: number;
  flushes?: number;
  fbAttaches?: number;
  clears?: number;
  scale: 1 | 2;
  fastTex: boolean;
  qualityTier: WebGl2RdpQualityTier;
}

export interface WebGl2RdpRenderer {
  readonly gl: WebGL2RenderingContext;
  /** Live Portraits: upload a 2x image, then name its one-based slot by 64-bit draw offset in a batch. */
  uploadPicture?(slot: number, width: number, height: number, data: Uint8Array | Uint8ClampedArray): boolean;
  executeBatch(
    packetBytes: Uint8Array,
    cBase: number,
    zBase: number,
    hasZ: boolean,
    fbW: number,
    batchRows: number,
    pictures?: ReadonlyMap<number, number>,
  ): void;
  invalidateSurface(cBase: number, zBase: number, hasZ: boolean): void;
  invalidateAll(): void;
  flush?(): void;
  presentFboIfFresh(vi: ViMeta): boolean;
  presentRgba(rgba: Uint8Array, width: number, height: number): void;
  setQualityTier?(tier: WebGl2RdpQualityTier): void;
  getQualityTier?(): WebGl2RdpQualityTier;
  getStats(): WebGl2RdpStats;
  close(opts?: { loseContext?: boolean }): void;
}

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader | null {
  const s = gl.createShader(type);
  if (!s) return null;
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
    const log = gl.getShaderInfoLog(s);
    console.error('[Long Couch 64 WebGL2 RDP] shader compile error:', log);
    gl.deleteShader(s);
    return null;
  }
  return s;
}

function linkProgramWithVs(gl: WebGL2RenderingContext, vs: WebGLShader, fsSrc: string): WebGLProgram | null {
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!fs) return null;
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    console.error('[Long Couch 64 WebGL2 RDP] program link error:', log);
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function linkProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  if (!vs) return null;
  const prog = linkProgramWithVs(gl, vs, fsSrc);
  gl.deleteShader(vs);
  return prog;
}

// Live Portraits. Unit 4 is reserved for the lifetime of this renderer: a 1x1 stand-in
// sits there from the start, so no draw samples an empty unit, and the 2 MiB array
// replaces it on the first upload. 32 slots fit four seats with four pieces and four keys each.
export function createPictureStore(gl: WebGL2RenderingContext) {
  function make(size: number, layers: number): WebGLTexture | null {
    const tex = gl.createTexture();
    if (!tex) return null;
    gl.activeTexture(gl.TEXTURE4);
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage3D(gl.TEXTURE_2D_ARRAY, 1, gl.RGBA8, size, size, layers);
    return tex;
  }
  let standIn = make(1, 1);
  let texture: WebGLTexture | null = null;
  let closed = false;
  function upload(slot: number, w: number, h: number, data: Uint8Array | Uint8ClampedArray): boolean {
    if (closed || gl.isContextLost()) return false;
    if (!Number.isInteger(slot) || slot < 1 || slot > 32 || w < 1 || h < 1 || w > 128 || h > 128 ||
        !Number.isInteger(w) || !Number.isInteger(h) || data.length !== w * h * 4) return false;
    if (!texture) {
      texture = make(128, 32);
      if (!texture) return false;
      gl.deleteTexture(standIn);
      standIn = null;
    } else {
      gl.activeTexture(gl.TEXTURE4);
    }
    gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, slot - 1, w, h, 1, gl.RGBA, gl.UNSIGNED_BYTE, data);
    return true;
  }
  function close(): void {
    closed = true;
    gl.deleteTexture(texture);
    gl.deleteTexture(standIn);
    texture = standIn = null;
  }
  return { upload, close };
}

const BUILTIN_WEBGL2_RENDERERS = new WeakSet<WebGl2RdpRenderer>();

/** Internal check so `rust-n64-adapter` only reuses mutable ViMeta with the built-in renderer. */
export function isBuiltinWebGl2RdpRenderer(renderer: WebGl2RdpRenderer): boolean {
  return BUILTIN_WEBGL2_RENDERERS.has(renderer);
}

export function createWebGl2RdpRenderer(
  canvas: HTMLCanvasElement,
  options?: WebGl2RdpOptions,
): WebGl2RdpRenderer | null {
  let qualityTier: WebGl2RdpQualityTier =
    options?.qualityTier === 1 || options?.qualityTier === 2
      ? options.qualityTier
      : options?.scale === 1
        ? (options.fastTex ? 2 : 1)
        : 0;
  let scale: 1 | 2 = qualityTier === 0 ? 2 : 1;
  let fastTex = qualityTier === 2 || options?.fastTex === true;
  if (options?.scale === 2) scale = 2;
  if (options?.scale === 1) scale = 1;
  const context = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  if (!context || context.isContextLost()) return null;
  const gl = context;

  const rdpVs = compileShader(gl, gl.VERTEX_SHADER, VS_RDP);
  const rdpProgCandidate = rdpVs ? linkProgramWithVs(gl, rdpVs, FS_RDP) : null;
  const rdp1cProgCandidate = rdpVs && rdpProgCandidate ? linkProgramWithVs(gl, rdpVs, FS_RDP_1C) : null;
  const rdpFlatProgCandidate = rdpVs && rdpProgCandidate ? linkProgramWithVs(gl, rdpVs, FS_RDP_FLAT) : null;
  if (rdpVs) gl.deleteShader(rdpVs);
  const presentProgCandidate = linkProgram(gl, VS_PRESENT, FS_PRESENT);
  const fbToTmemProgCandidate = linkProgram(gl, VS_PRESENT, FS_FB_TO_TMEM);
  if (!rdpProgCandidate || !presentProgCandidate || !fbToTmemProgCandidate) {
    if (rdpProgCandidate) gl.deleteProgram(rdpProgCandidate);
    if (rdp1cProgCandidate) gl.deleteProgram(rdp1cProgCandidate);
    if (rdpFlatProgCandidate) gl.deleteProgram(rdpFlatProgCandidate);
    if (presentProgCandidate) gl.deleteProgram(presentProgCandidate);
    if (fbToTmemProgCandidate) gl.deleteProgram(fbToTmemProgCandidate);
    return null;
  }
  const rdpProg = rdpProgCandidate;
  const rdp1cProg = rdp1cProgCandidate;
  const rdpFlatProg = rdpFlatProgCandidate;
  const presentProg = presentProgCandidate;
  const fbToTmemProg = fbToTmemProgCandidate;

  // Shader specialization tiers (0=FLAT/FILL, 1=1-cycle textured, 2=full uber fallback).
  const PROG_FLAT = 0;
  const PROG_1C = 1;
  const PROG_UBER = 2;
  const rdpProgs: WebGLProgram[] = [
    rdpFlatProg ?? rdp1cProg ?? rdpProg,
    rdp1cProg ?? rdpProg,
    rdpProg,
  ];
  const rdpUInvFbSize: Array<WebGLUniformLocation | null> = [
    gl.getUniformLocation(rdpProgs[0], 'u_invFbSize'),
    gl.getUniformLocation(rdpProgs[1], 'u_invFbSize'),
    gl.getUniformLocation(rdpProgs[2], 'u_invFbSize'),
  ];
  const rdpUScaleShift: Array<WebGLUniformLocation | null> = [
    gl.getUniformLocation(rdpProgs[0], 'u_scaleShift'),
    gl.getUniformLocation(rdpProgs[1], 'u_scaleShift'),
    gl.getUniformLocation(rdpProgs[2], 'u_scaleShift'),
  ];
  const rdpUFastTex: Array<WebGLUniformLocation | null> = [
    rdpFlatProg ? null : gl.getUniformLocation(rdpProgs[0], 'u_fastTex'),
    gl.getUniformLocation(rdpProgs[1], 'u_fastTex'),
    gl.getUniformLocation(rdpProgs[2], 'u_fastTex'),
  ];
  const progUniformFbW = new Int32Array([-1, -1, -1]);
  const progUniformFbH = new Int32Array([-1, -1, -1]);

  const uPresentTex = gl.getUniformLocation(presentProg, 'u_tex');
  const uUvOffset = gl.getUniformLocation(presentProg, 'u_uvOffset');
  const uUvScale = gl.getUniformLocation(presentProg, 'u_uvScale');
  const uInvFbHeight = gl.getUniformLocation(presentProg, 'u_invFbHeight');
  const uFieldRow = gl.getUniformLocation(presentProg, 'u_fieldRow');

  const uF2tSrcTex = gl.getUniformLocation(fbToTmemProg, 'u_srcTex');
  const uF2tP0 = gl.getUniformLocation(fbToTmemProg, 'u_p0');
  const uF2tP1 = gl.getUniformLocation(fbToTmemProg, 'u_p1');
  const uF2tP2 = gl.getUniformLocation(fbToTmemProg, 'u_p2');

  // Data textures: u_prims (15 x MAX_PRIMS RGBA32I), u_tiles (32 x MAX_TILE_SETS RGBA32I), u_tmem (2048 x MAX_TMEM_ROWS R16UI)
  const makeIntTex = (
    unit: number,
    internalFormat: number,
    w: number,
    h: number,
    format: number,
    type: number,
  ): WebGLTexture => {
    const t = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, internalFormat, w, h);
    return t;
  };

  const maxTexSize = Math.max(2048, Number(gl.getParameter(gl.MAX_TEXTURE_SIZE)) || 2048);
  const maxPrims = Math.min(MAX_PRIMS_CAP, maxTexSize);
  const maxTileSets = Math.min(MAX_TILE_SETS_CAP, maxTexSize);
  const maxTmemRows = Math.min(MAX_TMEM_ROWS_CAP, maxTexSize);
  const maxQuads = maxPrims * 4;
  const maxVerts = maxQuads * 4;

  const primTexs: WebGLTexture[] = [];
  for (let r = 0; r < RING_SLOTS; r++) {
    primTexs.push(makeIntTex(0, gl.RGBA32I, 15, maxPrims, gl.RGBA_INTEGER, gl.INT));
  }
  const tileTexs: WebGLTexture[] = [];
  const tmemTexs: WebGLTexture[] = [];
  const tmemAtlasFbos: WebGLFramebuffer[] = [];
  for (let b = 0; b < ATLAS_BANKS; b++) {
    tileTexs.push(makeIntTex(1, gl.RGBA32I, 32, maxTileSets, gl.RGBA_INTEGER, gl.INT));
    const tt = makeIntTex(2, gl.R16UI, 2048, maxTmemRows, gl.RED_INTEGER, gl.UNSIGNED_SHORT);
    tmemTexs.push(tt);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tt, 0);
    tmemAtlasFbos.push(fbo);
  }
  const liveTmemTex = makeIntTex(3, gl.R16UI, 2048, 1, gl.RED_INTEGER, gl.UNSIGNED_SHORT);
  const liveTmemFbo = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, liveTmemFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, liveTmemTex, 0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  let gpuTmemValid = false;
  let ringIdx = 0;
  let tileBank = 0;
  let tmemBank = 0;

  // Software-VI fallback RGBA8 texture
  const swTex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE3);
  gl.bindTexture(gl.TEXTURE_2D, swTex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  let swTexW = 0;
  let swTexH = 0;

  const initRdpProgUniforms = (p: WebGLProgram, hasTex: boolean, hasPics: boolean, uSc: WebGLUniformLocation | null, uFt: WebGLUniformLocation | null) => {
    gl.useProgram(p);
    gl.uniform1i(gl.getUniformLocation(p, 'u_prims'), 0);
    if (hasTex) {
      gl.uniform1i(gl.getUniformLocation(p, 'u_tiles'), 1);
      gl.uniform1i(gl.getUniformLocation(p, 'u_tmem'), 2);
      if (uFt) gl.uniform1i(uFt, fastTex ? 1 : 0);
    }
    if (hasPics) {
      gl.uniform1i(gl.getUniformLocation(p, 'u_pictures'), 4);
    }
    gl.uniform1i(uSc, scale === 2 ? 1 : 0);
  };
  initRdpProgUniforms(rdpProg, true, true, rdpUScaleShift[2], rdpUFastTex[2]);
  if (rdp1cProg) initRdpProgUniforms(rdp1cProg, true, false, rdpUScaleShift[1], rdpUFastTex[1]);
  if (rdpFlatProg) initRdpProgUniforms(rdpFlatProg, false, false, rdpUScaleShift[0], null);
  const pictures = createPictureStore(gl);

  gl.useProgram(presentProg);
  gl.uniform1i(uPresentTex, 3);

  gl.useProgram(fbToTmemProg);
  gl.uniform1i(uF2tSrcTex, 3);
  gl.useProgram(presentProg);

  // Cached GL state to eliminate redundant driver / ANGLE / WebKit IPC state-change calls
  let glProg: WebGLProgram | null = presentProg;
  let glVao: WebGLVertexArrayObject | null = null;
  let glFbo: WebGLFramebuffer | null = null;
  let glActiveTex: number = gl.TEXTURE4;
  let glTex3: WebGLTexture | null = swTex;
  let glVpW = -1;
  let glVpH = -1;
  let glScissorOn = false;
  let glDepthOn = false;
  let glDepthFn = -1;
  let glDepthWrite = true;
  let glBlendOn = false;
  let glBlendMode = -1;
  let lastUvOffX = NaN, lastUvOffY = NaN;
  let lastUvScaleX = NaN, lastUvScaleY = NaN;
  let lastInvFbH = NaN, lastFieldRow = NaN;

  function setActiveTex(unit: number): void {
    if (glActiveTex !== unit) {
      gl.activeTexture(unit);
      glActiveTex = unit;
    }
  }
  function bindTex3(tex: WebGLTexture | null): void {
    setActiveTex(gl.TEXTURE3);
    if (glTex3 !== tex) {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      glTex3 = tex;
    }
  }

  function setProgram(prog: WebGLProgram): void {
    if (glProg !== prog) {
      gl.useProgram(prog);
      glProg = prog;
    }
  }
  function setVao(v: WebGLVertexArrayObject): void {
    if (glVao !== v) {
      gl.bindVertexArray(v);
      glVao = v;
    }
  }
  function setFbo(fbo: WebGLFramebuffer | null): void {
    if (glFbo !== fbo) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      glFbo = fbo;
    }
  }
  function setViewport(w: number, h: number): void {
    if (glVpW !== w || glVpH !== h) {
      gl.viewport(0, 0, w, h);
      glVpW = w;
      glVpH = h;
    }
  }
  function setScissor(on: boolean): void {
    if (glScissorOn !== on) {
      if (on) gl.enable(gl.SCISSOR_TEST);
      else gl.disable(gl.SCISSOR_TEST);
      glScissorOn = on;
    }
  }
  let scissorX = -1, scissorY = -1, scissorW = -1, scissorH = -1;
  function setClearScissor(ct: ColorTarget, x: number, y: number, w: number, h: number): void {
    // Allow a tile load clear only when the *allocation*, including overscan
    // rows, is completely overwritten. A viewport clear must stay clipped.
    if (x === 0 && y === 0 && w >= ct.physW && h >= ct.physH) {
      setScissor(false);
      return;
    }
    setScissor(true);
    if (x !== scissorX || y !== scissorY || w !== scissorW || h !== scissorH) {
      gl.scissor(x, y, w, h);
      scissorX = x; scissorY = y; scissorW = w; scissorH = h;
    }
  }

  let lastClearDepth = NaN;
  function setClearDepth(depth: number): void {
    if (lastClearDepth !== depth) {
      gl.clearDepth(depth);
      lastClearDepth = depth;
    }
  }

  const discardDepth = [gl.DEPTH_ATTACHMENT];
  function discardBoundDepth(): void {
    // @ref LLP 0004#d9 — Presenting or switching colors does not retire shared
    // depth. Discard only a bound depth attachment whose contents are dead.
    if (glFbo && activeColor && glFbo === activeColor.lastZFbo) {
      gl.invalidateFramebuffer?.(gl.FRAMEBUFFER, discardDepth);
    }
  }

  function setDepth(on: boolean, func: number, mask: boolean): void {
    if (glDepthOn !== on) {
      if (on) gl.enable(gl.DEPTH_TEST);
      else gl.disable(gl.DEPTH_TEST);
      glDepthOn = on;
    }
    if (on && glDepthFn !== func) {
      gl.depthFunc(func);
      glDepthFn = func;
    }
    // With DEPTH_TEST off, draws cannot write depth regardless of the mask.
    // Clears explicitly enable the write mask before clearing depth.
    if (on && glDepthWrite !== mask) {
      gl.depthMask(mask);
      glDepthWrite = mask;
    }
  }
  function setBlend(mode: number): void {
    if (mode === 0) {
      if (glBlendOn) {
        gl.disable(gl.BLEND);
        glBlendOn = false;
      }
      return;
    }
    if (!glBlendOn) {
      gl.enable(gl.BLEND);
      glBlendOn = true;
    }
    if (glBlendMode !== mode) {
      if (mode === 1) gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      else if (mode === 2) gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      else if (mode === 3) gl.blendFunc(gl.ONE_MINUS_SRC_ALPHA, gl.SRC_ALPHA);
      else if (mode === 4) gl.blendFunc(gl.SRC_ALPHA, gl.ZERO);
      else if (mode === 5) gl.blendFunc(gl.ZERO, gl.SRC_ALPHA);
      else gl.blendFunc(gl.ONE, gl.SRC_ALPHA);
      glBlendMode = mode;
    }
  }

  // Static indexed-quad Element Array Buffer (4 vertices/quad instead of 6: -33% VBO bytes & VS runs).
  const quadIndices = new Uint16Array(maxQuads * 6);
  for (let q = 0; q < maxQuads; q++) {
    const vi = q << 2;
    const ii = q * 6;
    quadIndices[ii] = vi;
    quadIndices[ii + 1] = vi + 1;
    quadIndices[ii + 2] = vi + 2;
    quadIndices[ii + 3] = vi;
    quadIndices[ii + 4] = vi + 2;
    quadIndices[ii + 5] = vi + 3;
  }
  const quadIbo = gl.createBuffer()!;

  // Multi-buffered VAO + VBO ring for RDP draw quads (vec3, see VS_RDP).
  // Rotating to an idle (primTex, tileTex, tmemTex, vbo) slot each flush eliminates implicit
  // Metal/ANGLE/mobile-GLES pipeline stalls & full-texture shadow copies on texSubImage2D/bufferSubData.
  const vaos: WebGLVertexArrayObject[] = [];
  const vbos: WebGLBuffer[] = [];
  for (let r = 0; r < RING_SLOTS; r++) {
    const v = gl.createVertexArray()!;
    setVao(v);
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, maxVerts * 3 * 4, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, quadIbo);
    if (r === 0) {
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, quadIndices, gl.STATIC_DRAW);
    }
    vaos.push(v);
    vbos.push(b);
  }
  const emptyVao = gl.createVertexArray()!;

  function bindPrimRingSlot(idx: number): void {
    setActiveTex(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, primTexs[idx]);
    setVao(vaos[idx]);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbos[idx]);
  }
  setActiveTex(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, tileTexs[0]);
  setActiveTex(gl.TEXTURE2);
  gl.bindTexture(gl.TEXTURE_2D, tmemTexs[0]);

  // Staging CPU buffers (reused across frames, zero GC)
  const primBuf = new Int32Array(maxPrims * 60);
  const tileBuf = new Int32Array(maxTileSets * 128);
  const tmemAtlas = new Uint16Array(maxTmemRows * 2048);
  const tmemAtlasI32 = new Int32Array(tmemAtlas.buffer);
  // @ref LLP 0004#d9 — Cache only CPU vertex staging, never draw state or
  // GPU contents. Four recent runs accommodate separately flushed viewports.
  // Changing scenes probe a short prefix. Each exact match extends the search
  // so static geometry and rollback replays can skip repeated clipping.
  const KEY_WORDS = 18;
  const maxCachedPrims = Math.min(512, maxPrims);
  const runs = Array.from({ length: 4 }, () => ({
    vertices: new Float32Array(maxVerts * 3),
    keys: new Int32Array(maxCachedPrims * KEY_WORDS),
    count: 0, tag: -2,
  }));
  let run = runs[0];
  let vertBuf = run.vertices;
  let runCursor = 0;
  let probeLimit = 0;

  function beginRun(tag: number): void {
    probeLimit = tag < 0 ? 0 : 8;
    for (let k = 0; k < runs.length; k++) {
      if (runs[k].tag === tag) {
        run = runs[k];
        vertBuf = run.vertices;
        return;
      }
    }
    run = runs[runCursor++ & 3];
    run.tag = tag;
    run.count = 0;
    vertBuf = run.vertices;
  }

  // Live RDP register mirror stored in an unboxed Uint32Array so unsigned 32-bit values
  // (>= 2^30) never box into V8 HeapNumbers in closure context slots.
  const R_OM0 = 0, R_OM1 = 1;
  const R_COMB0 = 2, R_COMB1 = 3;
  const R_SC0 = 4, R_SC1 = 5;
  const R_PRIM_HI = 6, R_PRIM_LO = 7;
  const R_ENV = 8, R_FOG = 9;
  const R_BLEND = 10, R_FILL = 11;
  const R_PRIM_DEPTH = 12, R_MASK_IMAGE = 13;
  const R_CONV_HI = 14, R_CONV_LO = 15;
  const R_KEY_GB_HI = 16, R_KEY_GB_LO = 17;
  const R_KEY_R_HI = 18, R_KEY_R_LO = 19;
  const R_COLOR_IMG_HI = 20, R_COLOR_IMG_LO = 21;
  const R_RDP_PRIMS = 22;
  const regs = new Int32Array(24);
  // Cached unpacked scissor bounds & interlace flag bits (all small Smis, updated on sc0/sc1 write)
  let scXlo = 0, scYlo = 0, scXhi = 0, scYhi = 0, scInterlaceFlags = 0;
  let scXMinCached = 0, scXMaxUnclamped = 0;
  let activeColorW = 0, activeColorH = 0;
  function updateScissor(newSc0: number, newSc1: number): void {
    regs[R_SC0] = newSc0;
    regs[R_SC1] = newSc1;
    scXlo = (newSc0 >>> 12) & 0xfff;
    scYlo = newSc0 & 0xfff;
    scXhi = (newSc1 >>> 12) & 0xfff;
    scYhi = newSc1 & 0xfff;
    scXMinCached = scXlo >> 2;
    scXMaxUnclamped = (scXhi + 3) >> 2;
    curScXMin = scXMinCached;
    curScXMax = activeColorW < scXMaxUnclamped ? activeColorW : scXMaxUnclamped;
    scInterlaceFlags = ((newSc1 >>> 25) & 1) !== 0 ? (8 | (((newSc1 >>> 24) & 1) << 4)) : 0;
  }

  // Raw 8-tile descriptors packed contiguously in one 128-byte cache line:
  // `[lo, hi, szLo, szHi]` per tile (`t << 2` in Int32).
  const tileRawI32 = new Int32Array(32);
  const curTmem = new Uint16Array(2048);
  const curTmemI32 = new Int32Array(curTmem.buffer);

  // Cached full-buffer packet views stored only in a WeakMap (zero strong reference to
  // Wasm/caller ArrayBuffers so closing a machine never pins linear memory in a reused renderer).
  let pktI32Cache = new WeakMap<ArrayBufferLike, Int32Array>();

  // Current batch target metadata (hoisted out of per-triangle call arguments)
  let curBatchCBase = 0;
  let curBatchZBase = 0;
  let curBatchHasZ = false;
  let curBatchFbW = 0;
  let curBatchRows = 0;
  let curBatchTargetBound = false;
  let curScXMin = 0;
  let curScXMax = 0;

  // Decoded 8-tile cache (16 int32s per tile = 128 int32s per set) + precomputed active TMEM masks
  const decodedTiles = new Int32Array(128);
  const decodedTileMaskNoTlut = new Int32Array(8);
  const decodedTileMaskTlut = new Int32Array(8);
  const curTileId = new Int32Array(8);
  let tilesInitDone = false;
  let tilesDirtyMask = 0xff;
  let tilesMetaDirtyMask = 0xff;

  // Per-tile exact-memcmp interning pool: maps `(tileIdx, w1, w0, szLo, szHi)` -> monotonic Int32 ID
  // plus precomputed active TMEM masks, so steady-state tile switches skip `decodeTileIntoCache`,
  // single-tile dedup is an O(1) array lookup, and multi-tile dedup compares 8 Int32 IDs instead of 32 words.
  const MAX_TILE_DESCS = 4096;
  const TILE_DESC_HASH_SIZE = 8192;
  const TILE_DESC_HASH_MASK = TILE_DESC_HASH_SIZE - 1;
  const tileDescHash = new Int32Array(TILE_DESC_HASH_SIZE * 4);
  const tileDescIdx = new Uint8Array(MAX_TILE_DESCS);
  const tileDescPool = new Int32Array(MAX_TILE_DESCS * 4);
  const tileDescMaskNt = new Int32Array(MAX_TILE_DESCS);
  const tileDescMaskTl = new Int32Array(MAX_TILE_DESCS);
  let tileDescGen = 1;
  let tileDescNextId = 1;
  let curTileSetRow = -1;
  let curTileSetValidMask = 0;
  // Per-tile O(1) cache of the resident single-tile descriptor row in `tileTexs[tileBank]`
  // (avoids hashing & `ensureTmemAndTiles` when cycling between unchanged tiles 0..7).
  const singleTileRow = new Int32Array(8).fill(-1);
  let curTmemRow = -1;
  let curTmemRowValidMask = 0;
  let curTmemRowIsCpu = false;
  let curTmemRowPatched = false;
  let curTmemRowFullFailed = false;
  let curTmemOkMask = 0;
  let curFastTexKey = -1;
  let curFastTexNeed = 0;

  // Cross-flush persistent active-range TMEM row deduplication cache (2048 slots, O(1) generation clear).
  // Packed 8 Int32s per slot `[gen, mask, h1, h2, row, 0, 0, 0]` so every probe hits one cache line.
  const TMEM_HASH_SIZE = 2048;
  const TMEM_HASH_MASK = TMEM_HASH_SIZE - 1;
  const tmemHash = new Int32Array(TMEM_HASH_SIZE * 8);
  let tmemCacheGen = 1;

  // Per-chunk (32 x 128-byte) exact-memcmp interning table so TMEM patches only hash/verify
  // the 1-3 modified chunks instead of re-comparing all 4 KiB on every persistent-atlas hit.
  // Packed 4 Int32s per slot `[gen, h1, h2, id]` so every probe hits one 16-byte quadword.
  const MAX_TMEM_CHUNKS = 8192;
  const CHUNK_HASH_SIZE = 16384;
  const CHUNK_HASH_MASK = CHUNK_HASH_SIZE - 1;
  const chunkPoolBuf = new ArrayBuffer(MAX_TMEM_CHUNKS * 128);
  const chunkPoolI32 = new Int32Array(chunkPoolBuf);
  const chunkHash = new Int32Array(CHUNK_HASH_SIZE * 4);
  let chunkCacheGen = 1;
  let chunkNextId = 1;
  const curChunkId = new Int32Array(32);
  let curChunkDirty = -1;
  const atlasChunkIds = new Int32Array(maxTmemRows * 32);
  const atlasChunkRowGen = new Int32Array(maxTmemRows);

  // Cross-flush persistent tile-set deduplication caches (O(1) single-tile by interned ID +
  // multi-tile cache storing 8 interned Int32 IDs instead of 32 raw words).
  const tileSingleRowGen = new Int32Array(MAX_TILE_DESCS);
  const tileSingleRowVal = new Int32Array(MAX_TILE_DESCS);

  // Multi-tile hash metadata packed 8 Int32s per slot `[gen, mask, h1, h2, row, 0, 0, 0]`.
  const TILE_MULTI_SIZE = 2048;
  const TILE_MULTI_MASK = TILE_MULTI_SIZE - 1;
  const tileMulti = new Int32Array(TILE_MULTI_SIZE * 8);
  const tileMultiIds = new Int32Array(TILE_MULTI_SIZE * 8);
  let tileCacheGen = 1;

  function decodeTileIntoCache(idx: number): void {
    const rb = idx << 2;
    const w1 = tileRawI32[rb];
    const w0 = tileRawI32[rb + 1];
    const szLo = tileRawI32[rb + 2];
    const szHi = tileRawI32[rb + 3];
    // sizes_of packing: slo=0..12, shi=12..24, tlo=24..36, thi=36..48
    const slo = szLo & 0xfff;
    const shi = (szLo >>> 12) & 0xfff;
    const tlo = ((szLo >>> 24) & 0xff) | ((szHi & 0xf) << 8);
    const thi = (szHi >>> 4) & 0xfff;

    let maskS = (w1 >>> 4) & 15;
    let maskT = (w1 >>> 14) & 15;
    let flags = 0;
    if ((w1 & 0x100) !== 0) flags |= 2; // MIRROR_S
    if ((w1 & 0x200) !== 0) flags |= 1; // CLAMP_S
    if ((w1 & 0x40000) !== 0) flags |= 8; // MIRROR_T
    if ((w1 & 0x80000) !== 0) flags |= 4; // CLAMP_T
    if (maskS > 10) maskS = 10;
    else if (maskS === 0) flags |= 1;
    if (maskT > 10) maskT = 10;
    else if (maskT === 0) flags |= 4;

    const sM = maskS !== 0 ? 1 << maskS : 0;
    const tM = maskT !== 0 ? 1 << maskT : 0;

    const sMaskAnd = sM !== 0 ? sM - 1 : -1;
    const tMaskAnd = tM !== 0 ? tM - 1 : -1;
    const offsetRaw = (w0 & 511) << 3;
    const stride = ((w0 >>> 9) & 511) << 3;
    const clampSpanS = (((shi >> 2) - (slo >> 2)) & 0x3ff) << 5;
    const clampSpanT = (((thi >> 2) - (tlo >> 2)) & 0x3ff) << 5;
    const palHi = ((w1 >>> 20) & 15) << 4;

    const o = idx << 4;
    const dt = decodedTiles;
    dt[o + 15] = (w1 >>> 10) & 15; // shift_t
    dt[o + 0] = slo << 3;
    dt[o + 1] = shi;
    dt[o + 2] = clampSpanS;
    dt[o + 3] = tlo << 3;

    dt[o + 4] = thi;
    dt[o + 5] = clampSpanT;
    dt[o + 6] = offsetRaw; // offset
    dt[o + 7] = stride; // stride

    const fmt = (w0 >>> 21) & 7;
    const size = (w0 >>> 19) & 3;
    dt[o + 8] = fmt | (size << 8) | (flags << 16);
    dt[o + 9] = palHi; // palette_hi
    dt[o + 10] = (flags & 2) !== 0 ? sM : 0; // s_mirror_bit
    dt[o + 11] = sMaskAnd; // s_mask_and

    dt[o + 12] = w1 & 15; // shift_s
    dt[o + 13] = (flags & 8) !== 0 ? tM : 0; // t_mirror_bit
    dt[o + 14] = tMaskAnd; // t_mask_and

    // Precompute active 128-byte TMEM chunk masks for 1/2-cycle (!tlut and tlut) so
    // `computeActiveTmemMask` is O(1) on steady-state single-tile and dual-tile draws.
    const clampMaxS = (clampSpanS >>> 5) + 2;
    const maxS = sMaskAnd >= 0 ? ((flags & 1) !== 0 && clampMaxS < sMaskAnd ? clampMaxS : sMaskAnd) : clampMaxS;
    const clampMaxT = (clampSpanT >>> 5) + 2;
    let maxT = tMaskAnd >= 0 ? ((flags & 4) !== 0 && clampMaxT < tMaskAnd ? clampMaxT : tMaskAnd) : clampMaxT;
    if (maxT > 256) maxT = 256;
    const sMaxBytes = size === 0 ? (maxS >>> 1) + 1 : size === 1 ? maxS + 1 : (maxS + 1) << 1;
    const spanBytes = stride * maxT + sMaxBytes;

    // 1) Non-TLUT mask (4 KiB bank unless RGBA32 which mirrors 2 KiB lower + upper)
    const ntBankBytes = size === 3 ? 2048 : 4096;
    const ntBankChunks = ntBankBytes >>> 7;
    let ntMask: number;
    if (spanBytes >= ntBankBytes) {
      ntMask = ntBankChunks === 16 ? 0x0000ffff : -1;
    } else {
      const offNt = offsetRaw & (ntBankBytes - 1);
      const c0 = offNt >>> 7;
      const c1 = (offNt + spanBytes - 1) >>> 7;
      if (c1 < ntBankChunks) {
        ntMask = (c1 === 31 ? -1 : (2 << c1) - 1) & ~((1 << c0) - 1);
      } else {
        const hiEnd = ntBankChunks === 16 ? 0x0000ffff : -1;
        const wrapEnd = c1 - ntBankChunks;
        ntMask = (hiEnd & ~((1 << c0) - 1)) | (wrapEnd >= 31 ? -1 : (2 << wrapEnd) - 1);
      }
    }
    if (size === 3) ntMask |= ntMask << 16;
    decodedTileMaskNoTlut[idx] = ntMask === 0 ? -1 : ntMask;

    // 2) TLUT mask (2 KiB lower texel bank + upper TLUT palette chunk(s))
    let tlMask: number;
    if (spanBytes >= 2048) {
      tlMask = 0x0000ffff;
    } else {
      const offTl = offsetRaw & 2047;
      const c0 = offTl >>> 7;
      const c1 = (offTl + spanBytes - 1) >>> 7;
      if (c1 < 16) {
        tlMask = ((2 << c1) - 1) & ~((1 << c0) - 1);
      } else {
        const wrapEnd = c1 - 16;
        tlMask = (0x0000ffff & ~((1 << c0) - 1)) | (wrapEnd >= 31 ? -1 : (2 << wrapEnd) - 1);
      }
    }
    tlMask |= size === 0 ? (1 << (16 + ((palHi >>> 4) & 15))) : (0xffff0000 | 0);
    decodedTileMaskNoTlut[idx] = ntMask === 0 ? -1 : ntMask;
    decodedTileMaskTlut[idx] = tlMask === 0 ? -1 : tlMask;
  }

  // Exact-memcmp intern `(idx, w1, w0, szLo, szHi)` -> `curTileId[idx]` + active TMEM masks,
  // skipping full 16-word `decodeTileIntoCache` on steady-state tile switches.
  function resolveTileMeta(idx: number): void {
    const rb = idx << 2;
    const w1 = tileRawI32[rb];
    const w0 = tileRawI32[rb + 1];
    const szLo = tileRawI32[rb + 2];
    const szHi = tileRawI32[rb + 3];
    const h1 = (Math.imul(w1 ^ (idx * 0x9e3779b1), 0x01000193) ^ Math.imul(w0, 0x85ebca6b)) | 0;
    const h2 = (Math.imul(szLo, 0x27d4eb2d) ^ Math.imul(szHi, 0xc2b2ae35) ^ (idx << 4)) | 0;
    let slot = (h1 ^ (h1 >>> 9) ^ h2) & TILE_DESC_HASH_MASK;
    const gen = tileDescGen;
    const th = tileDescHash;
    const pool = tileDescPool;
    let so = slot << 2;
    while (th[so] === gen) {
      if (th[so + 1] === h1 && th[so + 2] === h2) {
        const id = th[so + 3];
        const p = id << 2;
        if (
          tileDescIdx[id] === idx &&
          ((pool[p] ^ w1) | (pool[p + 1] ^ w0) | (pool[p + 2] ^ szLo) | (pool[p + 3] ^ szHi)) === 0
        ) {
          curTileId[idx] = id;
          decodedTileMaskNoTlut[idx] = tileDescMaskNt[id];
          decodedTileMaskTlut[idx] = tileDescMaskTl[id];
          return;
        }
      }
      slot = (slot + 1) & TILE_DESC_HASH_MASK;
      so = slot << 2;
    }
    decodeTileIntoCache(idx);
    tilesDirtyMask &= ~(1 << idx);
    const id = tileDescNextId++;
    const p = id << 2;
    tileDescIdx[id] = idx;
    pool[p] = w1;
    pool[p + 1] = w0;
    pool[p + 2] = szLo;
    pool[p + 3] = szHi;
    tileDescMaskNt[id] = decodedTileMaskNoTlut[idx];
    tileDescMaskTl[id] = decodedTileMaskTlut[idx];
    th[so] = gen;
    th[so + 1] = h1;
    th[so + 2] = h2;
    th[so + 3] = id;
    curTileId[idx] = id;
  }

  // FBO & Depth Renderbuffer caches (flat arrays for zero-GC / zero-HeapNumber lookups)
  const colorTargetList: ColorTarget[] = [];
  const depthTargetList: DepthTarget[] = [];
  function findColorTarget(cBase: number, w: number): ColorTarget | undefined {
    for (let i = 0; i < colorTargetList.length; i++) {
      const ct = colorTargetList[i];
      if (ct.cBase === cBase && ct.width === w) return ct;
    }
    return undefined;
  }
  function findDepthTarget(zBase: number, w: number): DepthTarget | undefined {
    for (let i = 0; i < depthTargetList.length; i++) {
      const dt = depthTargetList[i];
      if (dt.zBase === zBase && dt.width === w) return dt;
    }
    return undefined;
  }
  const knownZBases = new Set<number>();
  const knownColorBases = new Set<number>();
  let zClearSeq = 0;
  // Fixed parallel TypedArrays for deferred Z-clears (capacity 33, zero per-clear object allocation)
  const PZC_CAP = 33;
  const pzcSeq = new Int32Array(PZC_CAP);
  const pzcBase = new Int32Array(PZC_CAP);
  const pzcFill = new Uint32Array(PZC_CAP);
  const pzcX0 = new Int32Array(PZC_CAP);
  const pzcY0 = new Int32Array(PZC_CAP);
  const pzcX1 = new Int32Array(PZC_CAP);
  const pzcY1 = new Int32Array(PZC_CAP);
  const pzcFbW = new Int32Array(PZC_CAP);
  let pzcLen = 0;

  let frameSeq = 0;
  let activeColor: ColorTarget | null = null;
  let activeDepth: DepthTarget | null = null;
  let pendingDrawsUsedDepth = false;
  let pendingDepthTarget: DepthTarget | null = null;
  let curPipelineKey = -1;
  // Intra-frame append cursors & deferred draw segments (1 texture/VBO upload per flush, zero mid-batch stalls).
  let primBase = 0;
  let primCount = 0;
  let vertBase = 0;
  let vertCount = 0;
  let tileSetBase = 0;
  let tileSetCount = 0;
  let tmemRowBase = 0;
  let tmemRowCount = 0;
  const MAX_SEGS = 256;
  const segKey = new Int32Array(MAX_SEGS);
  const segStart = new Int32Array(MAX_SEGS);
  const segCount = new Int32Array(MAX_SEGS);
  const segProg = new Uint8Array(MAX_SEGS);
  let segLen = 0;
  let openSegStart = 0;
  let openSegProg = PROG_FLAT;

  const stats: WebGl2RdpStats = {
    batches: 0,
    draws: 0,
    glDrawCalls: 0,
    fboPresents: 0,
    swFallbacks: 0,
    readbacks: 0,
    flushes: 0,
    fbAttaches: 0,
    clears: 0,
    scale,
    fastTex,
    qualityTier,
  };

  function setQualityTier(next: WebGl2RdpQualityTier): void {
    const tier: WebGl2RdpQualityTier = next === 2 ? 2 : next === 1 ? 1 : 0;
    const nextScale: 1 | 2 = tier === 0 ? 2 : 1;
    const nextFastTex = tier === 2;
    if (tier === qualityTier && nextScale === scale && nextFastTex === fastTex) return;
    if (primCount > primBase) {
      flushDraws(false);
    }
    const scaleChanged = nextScale !== scale;
    qualityTier = tier;
    scale = nextScale;
    fastTex = nextFastTex;
    stats.qualityTier = qualityTier;
    stats.scale = scale;
    stats.fastTex = fastTex;
    const scaleShiftVal = scale === 2 ? 1 : 0;
    const fastTexVal = fastTex ? 1 : 0;
    setProgram(rdpProg);
    gl.uniform1i(rdpUScaleShift[2], scaleShiftVal);
    gl.uniform1i(rdpUFastTex[2], fastTexVal);
    if (rdp1cProg) {
      setProgram(rdp1cProg);
      gl.uniform1i(rdpUScaleShift[1], scaleShiftVal);
      gl.uniform1i(rdpUFastTex[1], fastTexVal);
    }
    if (rdpFlatProg) {
      setProgram(rdpFlatProg);
      gl.uniform1i(rdpUScaleShift[0], scaleShiftVal);
    }
    if (scaleChanged) {
      discardBoundDepth();
      // Drop depth targets and cached (color, depth) FBOs at the old scale so `bindTarget` /
      // `clearDepthRect` never bind mismatched-size renderbuffers; deferred Z-clears stay intact
      // and replay on next bind.
      for (let i = 0; i < colorTargetList.length; i++) {
        const ct = colorTargetList[i];
        for (const zFbo of ct.fbosByZ.values()) {
          if (glFbo === zFbo) glFbo = null;
          gl.deleteFramebuffer(zFbo);
        }
        ct.fbosByZ.clear();
        ct.lastDt = null;
        ct.lastZFbo = null;
        ct.activeFbo = ct.fbo;
      }
      for (let i = 0; i < depthTargetList.length; i++) {
        gl.deleteRenderbuffer(depthTargetList[i].rbo);
      }
      depthTargetList.length = 0;
      activeColor = null;
      activeDepth = null;
      pipelineKeyDirty = true;
    }
  }

  function getColorTarget(cBase: number, w: number, h: number): ColorTarget {
    if (
      activeColor !== null &&
      activeColor.cBase === cBase &&
      activeColor.width === w &&
      activeColor.height >= h &&
      activeColor.physW === w * scale &&
      activeColor.physH === activeColor.height * scale
    ) {
      return activeColor;
    }
    const prev = findColorTarget(cBase, w);
    if (prev && prev.height >= h && prev.physW === w * scale && prev.physH === prev.height * scale) {
      return prev;
    }
    if (prev && primCount > primBase && activeColor === prev) {
      flushDraws(false);
    }
    const minAllocH = h > 240 && h <= 480 ? 480 : 240;
    const allocH = Math.max(h, prev ? prev.height : 0, minAllocH);
    const physW = w * scale;
    const physH = allocH * scale;
    const tex = gl.createTexture()!;
    bindTex3(tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, physW, physH);
    const fbo = gl.createFramebuffer()!;
    setFbo(fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    setViewport(physW, physH);
    setScissor(false);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    stats.clears = (stats.clears ?? 0) + 1;
    let preservedValid = false;
    let preservedFrame = 0;
    if (prev) {
      if (prev.valid) {
        const dstH = prev.height * scale;
        const filter = prev.physW === physW && prev.physH === dstH ? gl.NEAREST : gl.LINEAR;
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, prev.fbo);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, fbo);
        gl.blitFramebuffer(0, 0, prev.physW, prev.physH, 0, 0, physW, dstH, gl.COLOR_BUFFER_BIT, filter);
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        glFbo = fbo;
        preservedValid = true;
        preservedFrame = prev.lastTouchedFrame;
      }
      for (const zFbo of prev.fbosByZ.values()) {
        if (glFbo === zFbo) glFbo = null;
        gl.deleteFramebuffer(zFbo);
      }
      prev.fbosByZ.clear();
      prev.lastDt = null;
      prev.lastZFbo = null;
      if (glFbo === prev.fbo) glFbo = null;
      if (glTex3 === prev.tex) glTex3 = null;
      gl.deleteFramebuffer(prev.fbo);
      gl.deleteTexture(prev.tex);
      const prevIdx = colorTargetList.indexOf(prev);
      if (prevIdx >= 0) colorTargetList.splice(prevIdx, 1);
      if (activeColor === prev) {
        activeColor = null;
      }
    }
    const rowStrideWords = (w + 31) >>> 5;
    const lastWordMask = (w & 31) !== 0 ? ((1 << (w & 31)) - 1) >>> 0 : 0xffffffff;
    const covBits = new Uint32Array(allocH * rowStrideWords);
    const rowFull = new Uint8Array(allocH);
    let fullRowCount = 0;
    if (prev && preservedValid && prev.width === w) {
      const copyH = Math.min(prev.height, allocH);
      covBits.set(prev.covBits.subarray(0, copyH * rowStrideWords));
      rowFull.set(prev.rowFull.subarray(0, copyH));
      for (let y = 0; y < copyH; y++) {
        if (rowFull[y] !== 0) fullRowCount++;
      }
    }
    const ct: ColorTarget = {
      cBase,
      width: w,
      height: allocH,
      validRows: prev && preservedValid && prev.width === w ? Math.max(prev.validRows, h) : h,
      minYDrawn: prev && preservedValid && prev.width === w ? prev.minYDrawn : allocH,
      rowStrideWords,
      lastWordMask,
      covBits,
      rowFull,
      fullRowCount,
      invalidatedByHost: prev ? prev.invalidatedByHost : false,
      needsFullCoverage: prev ? prev.needsFullCoverage || prev.invalidatedByHost : false,
      hadOpaqueTri: prev && preservedValid && prev.width === w ? prev.hadOpaqueTri : false,
      viewportClearRows: prev && preservedValid && prev.width === w ? prev.viewportClearRows : 0,
      scClearX0: prev && preservedValid && prev.width === w ? prev.scClearX0 : 0,
      scClearX1: prev && preservedValid && prev.width === w ? prev.scClearX1 : 0,
      scClearY0: prev && preservedValid && prev.width === w ? prev.scClearY0 : 0,
      scClearY1: prev && preservedValid && prev.width === w ? prev.scClearY1 : 0,
      scClearRows: prev && preservedValid && prev.width === w ? prev.scClearRows : 0,
      needsClearOnBind: prev ? prev.needsClearOnBind : false,
      zFarRowLo: prev && preservedValid && prev.width === w ? prev.zFarRowLo : 0,
      zFarRowHi: prev && preservedValid && prev.width === w ? Math.min(prev.zFarRowHi, allocH) : 0,
      physW,
      physH,
      tex,
      fbo,
      fbosByZ: new Map(),
      lastDt: null,
      lastZFbo: null,
      activeFbo: fbo,
      lastTouchedFrame: preservedFrame,
      valid: preservedValid,
    };
    colorTargetList.push(ct);
    return ct;
  }

  function getDepthTarget(zBase: number, w: number, h: number): DepthTarget {
    if (
      activeDepth !== null &&
      activeDepth.zBase === zBase &&
      activeDepth.width === w &&
      activeDepth.height >= h &&
      activeDepth.physW === w * scale &&
      activeDepth.physH === activeDepth.height * scale
    ) {
      return activeDepth;
    }
    let dt = findDepthTarget(zBase, w);
    if (dt && dt.height >= h && dt.physW === w * scale && dt.physH === dt.height * scale) {
      return dt;
    }
    if (dt) {
      if (primCount > primBase && pendingDepthTarget === dt) {
        flushDraws(false);
      }
      for (let i = 0; i < colorTargetList.length; i++) {
        const ct = colorTargetList[i];
        const oldFbo = ct.fbosByZ.get(dt);
        if (oldFbo) {
          if (ct.activeFbo === oldFbo) ct.activeFbo = ct.fbo;
          if (ct.lastDt === dt) {
            ct.lastDt = null;
            ct.lastZFbo = null;
          }
          if (glFbo === oldFbo) glFbo = null;
          gl.deleteFramebuffer(oldFbo);
          ct.fbosByZ.delete(dt);
        }
      }
      if (activeDepth === dt) {
        activeDepth = null;
        pipelineKeyDirty = true;
      }
      gl.deleteRenderbuffer(dt.rbo);
      const dtIdx = depthTargetList.indexOf(dt);
      if (dtIdx >= 0) depthTargetList.splice(dtIdx, 1);
    }
    const allocH = Math.max(h, h > 240 && h <= 480 ? 480 : 240);
    const physW = w * scale;
    const physH = allocH * scale;
    const rbo = gl.createRenderbuffer()!;
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, physW, physH);
    dt = { zBase, width: w, height: allocH, physW, physH, rbo, initialized: false, lastClearSeq: 0 };
    depthTargetList.push(dt);
    return dt;
  }

  function applyAliasedZClear(
    ct: ColorTarget,
    dt: DepthTarget,
    clearBase: number,
    fillColor: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): boolean {
    const rowBytes = dt.width * 2;
    const delta = clearBase - dt.zBase;
    if (delta % rowBytes !== 0) return false;
    const rowShift = delta / rowBytes;
    const sy0 = Math.max(0, y0 + rowShift);
    const sy1 = Math.min(dt.height - 1, y1 + rowShift);
    if (sy1 < sy0) return false;
    clearDepthRect(ct, dt, fillColor, x0, sy0, x1, sy1);
    return true;
  }

  // @ref LLP 0004#d9 — Cache a dedicated immutable FBO per `(ColorTarget, DepthTarget)` pair
  // (sharing `ct.tex` and `dt.rbo`, zero extra VRAM) so split-screen games with offset Z-buffers
  // switch FBOs without mutating `DEPTH_ATTACHMENT` via `gl.framebufferRenderbuffer`.
  function getOrCreateZFbo(ct: ColorTarget, dt: DepthTarget): WebGLFramebuffer {
    if (ct.lastDt === dt && ct.lastZFbo !== null) return ct.lastZFbo;
    let fbo = ct.fbosByZ.get(dt);
    if (!fbo) {
      fbo = gl.createFramebuffer()!;
      setFbo(fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ct.tex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, dt.rbo);
      stats.fbAttaches = (stats.fbAttaches ?? 0) + 1;
      ct.fbosByZ.set(dt, fbo);
    }
    ct.lastDt = dt;
    ct.lastZFbo = fbo;
    return fbo;
  }

  function resetTargetCoverage(ct: ColorTarget, byHost: boolean): void {
    ct.valid = false;
    ct.validRows = 0;
    ct.minYDrawn = ct.height;
    if (byHost) {
      ct.invalidatedByHost = true;
      ct.needsClearOnBind = true;
    } else {
      ct.needsClearOnBind = !ct.invalidatedByHost;
    }
    ct.needsFullCoverage = true;
    ct.hadOpaqueTri = false;
    ct.viewportClearRows = 0;
    ct.scClearX0 = 0;
    ct.scClearX1 = 0;
    ct.scClearY0 = 0;
    ct.scClearY1 = 0;
    ct.scClearRows = 0;
    ct.fullRowCount = 0;
    ct.zFarRowLo = 0;
    ct.zFarRowHi = 0;
    ct.rowFull.fill(0);
    ct.covBits.fill(0);
  }

  // @ref LLP 0004#d9 — Recover host-invalidated targets that consistently scissor to a bounded
  // CRT-overscan viewport (e.g. 320x230, 320x232, 292x216) once opaque fills/rects contiguously
  // repaint the entire active scissor window `[scX0..scX1) x [scY0..scY1)` with zero gaps.
  function recordScissorViewportClear(ct: ColorTarget, ex0: number, y0: number, ex1: number, y1: number): void {
    if (!ct.invalidatedByHost) return;
    const scX0 = curScXMin;
    const scX1 = curScXMax;
    const scY0 = scYlo >> 2;
    const scY1Raw = (scYhi + 3) >> 2;
    const scY1 = ct.height < scY1Raw ? ct.height : scY1Raw;
    if (scX1 <= scX0 || scY1 <= scY0) return;
    // Must be an explicit bounded CRT-overscan scissor (inset on >=1 side, <=16px H/top, <=24px bottom
    // on <=240p targets, >=200 rows tall, covering all validRows drawn so far).
    const isInset = scX0 > 0 || scX1 < ct.width || scY0 > 0 || scY1 < ct.height;
    if (!isInset) return;
    const maxBotSlack = ct.height <= 240 ? 24 : 16;
    if (
      scX0 > 16 ||
      ct.width - scX1 > 16 ||
      scY0 > 16 ||
      scY1 < Math.min(200, ct.height) ||
      ct.height - scY1 > maxBotSlack ||
      scY1 < ct.validRows
    ) {
      return;
    }
    if (ex0 > scX0 || ex1 < scX1) return;
    if (y0 <= scY0) {
      if (ct.scClearX0 !== scX0 || ct.scClearX1 !== scX1 || ct.scClearY0 !== scY0 || ct.scClearY1 !== scY1) {
        ct.scClearX0 = scX0;
        ct.scClearX1 = scX1;
        ct.scClearY0 = scY0;
        ct.scClearY1 = scY1;
        ct.scClearRows = y1;
      } else if (y1 > ct.scClearRows) {
        ct.scClearRows = y1;
      }
    } else if (
      ct.scClearRows > 0 &&
      ct.scClearX0 === scX0 &&
      ct.scClearX1 === scX1 &&
      ct.scClearY0 === scY0 &&
      ct.scClearY1 === scY1 &&
      y0 <= ct.scClearRows
    ) {
      if (y1 > ct.scClearRows) ct.scClearRows = y1;
    }
    if (ct.scClearRows >= scY1 - 2) {
      ct.invalidatedByHost = false;
      ct.needsFullCoverage = false;
    }
  }

  function markZFarRows(ct: ColorTarget, y0: number, y1: number): void {
    const lo = Math.max(0, Math.min(ct.height, y0));
    const hi = Math.max(0, Math.min(ct.height, y1));
    if (hi <= lo) return;
    if (ct.zFarRowHi <= ct.zFarRowLo) {
      ct.zFarRowLo = lo;
      ct.zFarRowHi = hi;
    } else if (lo <= ct.zFarRowHi && hi >= ct.zFarRowLo) {
      if (lo < ct.zFarRowLo) ct.zFarRowLo = lo;
      if (hi > ct.zFarRowHi) ct.zFarRowHi = hi;
    } else if (hi - lo > ct.zFarRowHi - ct.zFarRowLo) {
      ct.zFarRowLo = lo;
      ct.zFarRowHi = hi;
    }
  }

  function markOpaqueSpan(ct: ColorTarget, y: number, x0: number, x1: number): void {
    if (y < 0 || y >= ct.height || ct.fullRowCount >= ct.height || ct.rowFull[y] !== 0) return;
    const lx = x0 < 0 ? 0 : x0;
    const rx = x1 > ct.width ? ct.width : x1;
    if (rx <= lx) return;
    if (lx === 0 && rx === ct.width) {
      ct.rowFull[y] = 1;
      ct.fullRowCount++;
      if (ct.fullRowCount >= ct.height) {
        ct.invalidatedByHost = false;
        ct.needsFullCoverage = false;
      }
      return;
    }
    const rowOff = y * ct.rowStrideWords;
    const w0 = lx >>> 5;
    const w1 = (rx - 1) >>> 5;
    const loMask = (0xffffffff << (lx & 31)) >>> 0;
    const hiBits = rx & 31;
    const hiMask = hiBits === 0 ? 0xffffffff : ((1 << hiBits) - 1) >>> 0;
    if (w0 === w1) {
      ct.covBits[rowOff + w0] = (ct.covBits[rowOff + w0] | (loMask & hiMask)) >>> 0;
    } else {
      ct.covBits[rowOff + w0] = (ct.covBits[rowOff + w0] | loMask) >>> 0;
      for (let wi = w0 + 1; wi < w1; wi++) ct.covBits[rowOff + wi] = 0xffffffff;
      ct.covBits[rowOff + w1] = (ct.covBits[rowOff + w1] | hiMask) >>> 0;
    }
    const lastWi = ct.rowStrideWords - 1;
    let full = ((ct.covBits[rowOff + lastWi] & ct.lastWordMask) >>> 0) === ct.lastWordMask;
    for (let wi = 0; full && wi < lastWi; wi++) {
      if (ct.covBits[rowOff + wi] !== 0xffffffff) full = false;
    }
    if (full) {
      ct.rowFull[y] = 1;
      ct.fullRowCount++;
      if (ct.fullRowCount >= ct.height) {
        ct.invalidatedByHost = false;
        ct.needsFullCoverage = false;
      }
    }
  }

  function markOpaqueRect(ct: ColorTarget, x0: number, y0: number, x1: number, y1: number): void {
    if (ct.fullRowCount >= ct.height) return;
    const ly = y0 < 0 ? 0 : y0;
    const hy = y1 > ct.height ? ct.height : y1;
    const lx = x0 < 0 ? 0 : x0;
    const rx = x1 > ct.width ? ct.width : x1;
    if (hy <= ly || rx <= lx) return;
    const fieldStep = scInterlaceFlags !== 0 ? 2 : 1;
    const yStart =
      fieldStep === 2 && ((ly & 1) !== ((scInterlaceFlags >>> 4) & 1)) ? ly + 1 : ly;
    if (yStart >= hy) return;
    if (lx === 0 && rx === ct.width) {
      for (let y = yStart; y < hy; y += fieldStep) {
        if (ct.rowFull[y] === 0) {
          ct.rowFull[y] = 1;
          ct.fullRowCount++;
        }
      }
      if (ct.fullRowCount >= ct.height) {
        ct.invalidatedByHost = false;
        ct.needsFullCoverage = false;
      }
      return;
    }
    for (let y = yStart; y < hy; y += fieldStep) {
      markOpaqueSpan(ct, y, lx, rx);
    }
  }

  // Exact hardware opacity checks used ONLY while proving full coverage on an invalidated
  // target (`invalidatedByHost || needsFullCoverage`), zero cost on normal frames.
  function combinerAlphaIsConst255(cycleMode: number): boolean {
    const c1 = regs[R_COMB1];
    const c1Aa = (c1 >>> 21) & 7;
    const c1Ab = (c1 >>> 3) & 7;
    const c1Ac = (c1 >>> 18) & 7;
    const c1Ad = c1 & 7;
    if (c1Aa !== c1Ab && c1Ac !== 7) return false;
    if (c1Ad === 6) return true;
    if (c1Ad === 3) return (regs[R_PRIM_LO] & 0xff) === 255;
    if (c1Ad === 5) return (regs[R_ENV] & 0xff) === 255;
    if (cycleMode === 1 && c1Ad === 0) {
      const c0 = regs[R_COMB0];
      const c0Aa = (c0 >>> 12) & 7;
      const c0Ab = (c1 >>> 12) & 7;
      const c0Ac = (c0 >>> 9) & 7;
      const c0Ad = (c1 >>> 9) & 7;
      if (c0Aa !== c0Ab && c0Ac !== 7) return false;
      if (c0Ad === 6) return true;
      if (c0Ad === 3) return (regs[R_PRIM_LO] & 0xff) === 255;
      if (c0Ad === 5) return (regs[R_ENV] & 0xff) === 255;
    }
    return false;
  }

  function combinerAlphaIsShade(cycleMode: number): boolean {
    const c1 = regs[R_COMB1];
    const c1Aa = (c1 >>> 21) & 7;
    const c1Ab = (c1 >>> 3) & 7;
    const c1Ac = (c1 >>> 18) & 7;
    const c1Ad = c1 & 7;
    if (c1Aa !== c1Ab && c1Ac !== 7) return false;
    if (c1Ad === 4) return true;
    if (cycleMode === 1 && c1Ad === 0) {
      const c0 = regs[R_COMB0];
      const c0Aa = (c0 >>> 12) & 7;
      const c0Ab = (c1 >>> 12) & 7;
      const c0Ac = (c0 >>> 9) & 7;
      const c0Ad = (c1 >>> 9) & 7;
      return c0Ad === 4 && (c0Aa === c0Ab || c0Ac === 7);
    }
    return false;
  }

  function combinerAlphaIsTexel0(cycleMode: number): boolean {
    const c1 = regs[R_COMB1];
    const c1Aa = (c1 >>> 21) & 7;
    const c1Ab = (c1 >>> 3) & 7;
    const c1Ac = (c1 >>> 18) & 7;
    const c1Ad = c1 & 7;
    if (c1Aa !== c1Ab && c1Ac !== 7) return false;
    if (cycleMode === 0) return c1Ad === 1;
    if (cycleMode === 1) {
      if (c1Ad === 2) return true; // Cycle 1 TEXEL1 == sampled tex0
      if (c1Ad === 0) {
        const c0 = regs[R_COMB0];
        const c0Aa = (c0 >>> 12) & 7;
        const c0Ab = (c1 >>> 12) & 7;
        const c0Ac = (c0 >>> 9) & 7;
        const c0Ad = (c1 >>> 9) & 7;
        return c0Ad === 1 && (c0Aa === c0Ab || c0Ac === 7);
      }
    }
    return false;
  }

  function tmemActiveIsAllOpaqueAlpha(tile: number, rectRows: number, tlut: boolean): boolean {
    if (gpuTmemValid) return false;
    const t = tile & 7;
    if ((tilesDirtyMask & (1 << t)) !== 0) {
      decodeTileIntoCache(t);
      tilesDirtyMask &= ~(1 << t);
    }
    const o = t << 4;
    const info = decodedTiles[o + 8];
    const fmt = info & 0xff;
    const size = (info >>> 8) & 0xff;
    if (tlut) {
      if (((regs[R_OM0] >>> 14) & 1) !== 0) return false; // IA16 TLUT
      if (size === 0) {
        const palOff32 = (0x400 + (((decodedTiles[o + 9] >>> 4) & 15) << 6)) >>> 1;
        for (let k = palOff32; k < palOff32 + 32; k++) {
          if ((curTmemI32[k] & 0x00010001) !== 0x00010001) return false;
        }
        return true;
      }
      if (size === 1) {
        for (let k = 512; k < 1024; k++) {
          if ((curTmemI32[k] & 0x00010001) !== 0x00010001) return false;
        }
        return true;
      }
      return false;
    }
    if (fmt !== 0 || size !== 2) return false; // Only RGBA5551 has 1-bit alpha in bit 0
    const offset = decodedTiles[o + 6] & 0xfff;
    const stride = decodedTiles[o + 7];
    const rows = rectRows > 0 ? rectRows : ((decodedTiles[o + 5] >>> 5) + 1);
    const spanBytes = stride > 0 ? Math.min(4096, stride * rows) : 4096;
    if (spanBytes <= 0) return false;
    const startU16 = offset >>> 1;
    const countU16 = spanBytes >>> 1;
    if ((startU16 & 1) === 0 && (countU16 & 1) === 0 && startU16 + countU16 <= 2048) {
      const k0 = startU16 >>> 1;
      const k1 = (startU16 + countU16) >>> 1;
      for (let k = k0; k < k1; k++) {
        if ((curTmemI32[k] & 0x00010001) !== 0x00010001) return false;
      }
      return true;
    }
    for (let i = 0; i < countU16; i++) {
      if ((curTmem[(startU16 + i) & 2047] & 1) === 0) return false;
    }
    return true;
  }

  function hasFullInnerOpaqueCoverage(ct: ColorTarget, firstRow: number, lastRow: number, step: number): boolean {
    if (ct.width < 256 || ct.validRows < 200 || lastRow >= ct.validRows) return false;
    // Exact near-full-width check: if every sampled scanline [firstRow..lastRow] (step `step`)
    // is contiguously covered by proven-opaque draws across [2..width-2) (<=2px edge scissor
    // inset, e.g. tiled 0..511 opaque repaints on a 512px interlaced buffer), accept directly.
    if (firstRow >= 0 && lastRow >= firstRow) {
      const lx0 = 2;
      const rx0 = ct.width - 2;
      const w0 = lx0 >>> 5;
      const w1 = (rx0 - 1) >>> 5;
      const loMask = (0xffffffff << (lx0 & 31)) >>> 0;
      const hiBits = rx0 & 31;
      const hiMask = hiBits === 0 ? 0xffffffff : ((1 << hiBits) - 1) >>> 0;
      const bits = ct.covBits;
      const rowFull = ct.rowFull;
      const stride = ct.rowStrideWords;
      let allCovered = true;
      for (let y = firstRow; y <= lastRow; y += step) {
        if (rowFull[y] !== 0) continue;
        const rowOff = y * stride;
        if (w0 === w1) {
          const mask = (loMask & hiMask) >>> 0;
          if (((bits[rowOff + w0] & mask) >>> 0) !== mask) {
            allCovered = false;
            break;
          }
        } else {
          if (((bits[rowOff + w0] & loMask) >>> 0) !== loMask) {
            allCovered = false;
            break;
          }
          for (let wi = w0 + 1; wi < w1; wi++) {
            if (bits[rowOff + wi] !== 0xffffffff) {
              allCovered = false;
              break;
            }
          }
          if (!allCovered || ((bits[rowOff + w1] & hiMask) >>> 0) !== hiMask) {
            allCovered = false;
            break;
          }
        }
      }
      if (allCovered) return true;
    }
    if (!ct.hadOpaqueTri) return false;
    const xMargin = 10;
    const yTopMargin = 8 * step;
    const yBotMargin = 18 * step;
    if (firstRow > yTopMargin) return false;
    let y0 = Math.max(firstRow, yTopMargin);
    if (step === 2 && ((y0 ^ firstRow) & 1) !== 0) y0++;
    const y1 = Math.min(lastRow, ct.validRows - 1 - yBotMargin);
    if (y1 - y0 < 180 * step) return false;
    const lx = xMargin;
    const rx = ct.width - xMargin;
    const w0 = lx >>> 5;
    const w1 = (rx - 1) >>> 5;
    const loMask = (0xffffffff << (lx & 31)) >>> 0;
    const hiBits = rx & 31;
    const hiMask = hiBits === 0 ? 0xffffffff : ((1 << hiBits) - 1) >>> 0;
    const bits = ct.covBits;
    const rowFull = ct.rowFull;
    const stride = ct.rowStrideWords;
    for (let y = y0; y <= y1; y += step) {
      if (rowFull[y] !== 0) continue;
      const rowOff = y * stride;
      if (w0 === w1) {
        const mask = (loMask & hiMask) >>> 0;
        if (((bits[rowOff + w0] & mask) >>> 0) !== mask) return false;
      } else {
        if (((bits[rowOff + w0] & loMask) >>> 0) !== loMask) return false;
        for (let wi = w0 + 1; wi < w1; wi++) {
          if (bits[rowOff + wi] !== 0xffffffff) return false;
        }
        if (((bits[rowOff + w1] & hiMask) >>> 0) !== hiMask) return false;
      }
    }
    return true;
  }

  function bindTarget(cBase: number, zBase: number, hasZ: boolean, w: number, h: number): void {
    let ct = getColorTarget(cBase, w, h);
    if (h > ct.validRows) ct.validRows = Math.min(h, ct.height);
    if (primCount > primBase && activeColor !== null && activeColor !== ct) {
      flushDraws(false);
    }
    let dt: DepthTarget | null = null;
    if (hasZ && zBase !== cBase) {
      knownColorBases.add(cBase);
      knownZBases.delete(cBase);
      knownZBases.add(zBase);
      knownColorBases.delete(zBase);
      dt = getDepthTarget(zBase, w, ct.height);
      // WebGL2 rejects an FBO whose attachments differ in size, and drops every draw into it.
      // A Z-buffer grown for one frame buffer (DK64: 459 rows) is shared with the others, so
      // grow the color target to match, keeping the rows the game has really drawn.
      if (ct.height < dt.height) {
        const drawnRows = ct.validRows;
        ct = getColorTarget(cBase, w, dt.height);
        ct.validRows = drawnRows;
      }
    }
    if (primCount > primBase && pendingDrawsUsedDepth && dt !== null) {
      if (
        (pendingDepthTarget !== null && dt !== pendingDepthTarget) ||
        !dt.initialized ||
        dt.lastClearSeq < zClearSeq
      ) {
        flushDraws(false);
      }
    }
    // @ref LLP 0004#d9 — Keep `ct.activeFbo` bound on `!hasZ` passes (`activeDepth === null`
    // disables `DEPTH_TEST`), avoiding redundant FBO switches between sky/HUD and 3D.
    if (dt !== null) {
      ct.activeFbo = getOrCreateZFbo(ct, dt);
    }
    // A staging-only pass may acquire a different depth target before the
    // first draw. Defer the physical bind to the first clear or flush.
    if (ct.needsClearOnBind) {
      setFbo(ct.activeFbo);
      setScissor(false);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      stats.clears = (stats.clears ?? 0) + 1;
      ct.needsClearOnBind = false;
    }
    activeColor = ct;
    activeColorW = ct.width;
    activeColorH = ct.height;
    curScXMin = scXMinCached;
    curScXMax = activeColorW < scXMaxUnclamped ? activeColorW : scXMaxUnclamped;
    if ((activeDepth !== null) !== (dt !== null)) pipelineKeyDirty = true;
    activeDepth = dt;

    // Initialize brand-new DepthTarget to 1.0 (WebGL2 zero-initializes renderbuffers to 0.0!)
    // and apply any deferred physical-address-aliased Z-clears in order before drawing.
    if (dt) {
      if (!dt.initialized) {
        setFbo(ct.activeFbo);
        setScissor(false);
        if (!glDepthWrite) { gl.depthMask(true); glDepthWrite = true; }
        setClearDepth(1.0);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        stats.clears = (stats.clears ?? 0) + 1;
        dt.initialized = true;
        markZFarRows(ct, 0, ct.height);
      }
      if (dt.lastClearSeq < zClearSeq) {
        for (let k = 0; k < pzcLen; k++) {
          if (pzcSeq[k] > dt.lastClearSeq && pzcFbW[k] === dt.width) {
            applyAliasedZClear(ct, dt, pzcBase[k], pzcFill[k], pzcX0[k], pzcY0[k], pzcX1[k], pzcY1[k]);
          }
        }
        dt.lastClearSeq = zClearSeq;
      }
    }
  }

  function clearDepthRect(
    ct: ColorTarget,
    dt: DepthTarget,
    fillColor: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): void {
    const z16 = (fillColor >>> 16) & 0xffff;
    const zVal = zDecompress((z16 >>> 2) & 0x3fff);
    const depth = zVal >= 0x3ffff ? 1.0 : Math.max(0.0, zVal * INV_262144);
    setFbo(getOrCreateZFbo(ct, dt));
    setClearScissor(ct, x0 * scale, y0 * scale, Math.max(0, x1 - x0 + 1) * scale, Math.max(0, y1 - y0 + 1) * scale);
    if (!glDepthWrite) { gl.depthMask(true); glDepthWrite = true; }
    setClearDepth(depth);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    stats.clears = (stats.clears ?? 0) + 1;
    setScissor(false);
    if (depth >= 0.999 && x0 <= 0 && x1 >= ct.width - 1) {
      markZFarRows(ct, y0, y1 + 1);
    }
  }

  function clearColorRect(
    ct: ColorTarget,
    fillColor: number,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
  ): void {
    const w = (fillColor >>> 16) & 0xffff;
    const r5 = (w >>> 11) & 31;
    const g5 = (w >>> 6) & 31;
    const b5 = (w >>> 1) & 31;
    const r = ((r5 << 3) | (r5 >>> 2)) / 255.0;
    const g = ((g5 << 3) | (g5 >>> 2)) / 255.0;
    const b = ((b5 << 3) | (b5 >>> 2)) / 255.0;
    setFbo(ct.activeFbo);
    setClearScissor(ct, x0 * scale, y0 * scale, Math.max(0, x1 - x0 + 1) * scale, Math.max(0, y1 - y0 + 1) * scale);
    gl.clearColor(r, g, b, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    stats.clears = (stats.clears ?? 0) + 1;
    setScissor(false);
    ct.valid = true;
    if (y0 < ct.minYDrawn) ct.minYDrawn = Math.max(0, y0);
    if (
      x0 <= 16 &&
      ct.width - (x1 + 1) <= 16 &&
      (y0 <= 16 || (ct.viewportClearRows > 0 && y0 <= ct.viewportClearRows))
    ) {
      if (y1 + 1 > ct.viewportClearRows) ct.viewportClearRows = y1 + 1;
    }
    if (ct.invalidatedByHost || ct.needsFullCoverage) {
      markOpaqueRect(ct, x0, y0, x1 + 1, y1 + 1);
      recordScissorViewportClear(ct, x0, y0, x1 + 1, y1 + 1);
    }
    ct.lastTouchedFrame = frameSeq;
  }

  let pipelineKeyDirty = true;
  let cachedPipelineKey = 0;

  function classifyHwBlend(om0: number, om1: number): number {
    const cycle = (om0 >>> 20) & 3;
    if (cycle >= 2) return 0;
    if ((om1 & 0x4000) === 0) return 0;
    const multi = cycle === 1;
    const fp = multi ? (om1 >>> 28) & 3 : (om1 >>> 30) & 3;
    const fm = multi ? (om1 >>> 20) & 3 : (om1 >>> 22) & 3;
    const fb = multi ? (om1 >>> 16) & 3 : (om1 >>> 18) & 3;
    if (fp !== 1 && fm !== 1) return 0; // No framebuffer memory read
    if (fm === 1 && fb === 0) return 1; // SRC_ALPHA, ONE_MINUS_SRC_ALPHA
    if (fm === 1 && fb === 2) return 2; // SRC_ALPHA, ONE (additive)
    if (fp === 1 && fb === 0) return 3; // ONE_MINUS_SRC_ALPHA, SRC_ALPHA
    if (fm === 1 && fb === 3) return 4; // SRC_ALPHA, ZERO
    if (fp === 1 && fb === 3) return 5; // ZERO, SRC_ALPHA (shadow multiply)
    if (fp === 1 && fb === 2) return 6; // ONE, SRC_ALPHA (additive over scaled dst)
    return 1;
  }

  function currentPipelineKey(): number {
    if (!pipelineKeyDirty) return cachedPipelineKey;
    const om0 = regs[R_OM0];
    const om1 = regs[R_OM1];
    const cycle = (om0 >>> 20) & 3;
    const hasD = activeDepth !== null && cycle < 2;
    const zCmp = hasD && (om1 & 0x10) !== 0 ? 1 : 0;
    const zUpd = hasD && (om1 & 0x20) !== 0 ? 1 : 0;
    const zMode = (om1 >>> 10) & 3;
    const hwBlend = classifyHwBlend(om0, om1);
    // Only decal comparison changes fixed-function state. Vertex bias and the
    // fragment shader still use each primitive's original mode.
    cachedPipelineKey = zCmp | (zUpd << 1) | (zCmp && zMode === 3 ? 12 : 0) | (hwBlend << 4);
    pipelineKeyDirty = false;
    return cachedPipelineKey;
  }

  function resetPrimStaging(): void {
    if (primCount) run.count = Math.min(primCount, probeLimit);
    primBase = 0;
    primCount = 0;
    vertBase = 0;
    vertCount = 0;
    segLen = 0;
    openSegStart = 0;
    openSegProg = PROG_FLAT;
    curPipelineKey = -1;
    pendingDrawsUsedDepth = false;
    pendingDepthTarget = null;
  }

  function rotateTileBank(): void {
    tileBank = (tileBank + 1) % ATLAS_BANKS;
    setActiveTex(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, tileTexs[tileBank]);
    tileSetBase = 0;
    tileSetCount = 0;
    curTileSetRow = -1;
    curTileSetValidMask = 0;
    singleTileRow.fill(-1);
    curFastTexKey = -1;
    if (++tileCacheGen === 0) {
      tileCacheGen = 1;
      tileSingleRowGen.fill(0);
      tileMulti.fill(0);
    }
  }

  function rotateTmemBank(): void {
    tmemBank = (tmemBank + 1) % ATLAS_BANKS;
    setActiveTex(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, tmemTexs[tmemBank]);
    tmemRowBase = 0;
    tmemRowCount = 0;
    curTmemRow = -1;
    curTmemRowValidMask = 0;
    curTmemRowIsCpu = false;
    curTmemRowPatched = false;
    curTmemRowFullFailed = false;
    curTmemOkMask = 0;
    curFastTexKey = -1;
    if (++tmemCacheGen === 0) {
      tmemCacheGen = 1;
      tmemHash.fill(0);
      atlasChunkRowGen.fill(0);
    }
  }

  function resetStagingCursors(): void {
    resetPrimStaging();
    rotateTileBank();
    rotateTmemBank();
  }

  function closeOpenSegment(): void {
    const cnt = vertCount - openSegStart;
    if (cnt > 0 && curPipelineKey >= 0) {
      if (segLen > 0 && segKey[segLen - 1] === curPipelineKey && segStart[segLen - 1] + segCount[segLen - 1] === openSegStart) {
        segCount[segLen - 1] += cnt;
        if (openSegProg > segProg[segLen - 1]) segProg[segLen - 1] = openSegProg;
      } else {
        segKey[segLen] = curPipelineKey;
        segStart[segLen] = openSegStart;
        segCount[segLen] = cnt;
        segProg[segLen] = openSegProg;
        segLen++;
      }
      openSegStart = vertCount;
    }
    openSegProg = PROG_FLAT;
  }

  function applyPipelineState(key: number): void {
    const zCmp = (key & 1) !== 0;
    const zUpd = (key & 2) !== 0;
    const zMode = (key >>> 2) & 3;
    const hwBlend = (key >>> 4) & 7;

    if (zCmp || zUpd) {
      setDepth(true, !zCmp ? gl.ALWAYS : zMode === 3 ? gl.LEQUAL : gl.LESS, zUpd);
    } else {
      setDepth(false, glDepthFn, false);
    }
    setBlend(hwBlend);
  }

  function flushDraws(resetRing = false): void {
    closeOpenSegment();
    const nVerts = vertCount - vertBase;
    if (nVerts === 0 || segLen === 0 || !activeColor) {
      if (resetRing) {
        ringIdx = (ringIdx + 1) % RING_SLOTS;
        resetPrimStaging();
      } else if (primCount > primBase || segLen > 0) {
        // Only clipped-away zero-vertex primitives were staged; clear prim staging state
        // without burning a ring slot or losing un-uploaded TMEM/tile delta rows.
        resetPrimStaging();
      } else {
        segLen = 0;
        openSegStart = vertCount;
      }
      return;
    }
    setFbo(activeColor.activeFbo);
    setViewport(activeColor.physW, activeColor.physH);
    setScissor(false);

    // Upload only newly appended staging rows ONCE for all pipeline segments in this batch.
    // Persistent TMEM/tile atlases retain rows [0..base) across flushes on TEXTURE1/TEXTURE2.
    // Select the next ring slot only when needed. A presentation or TMEM
    // pass between flushes uses a different VAO and texture unit.
    bindPrimRingSlot(ringIdx);
    const nPrims = primCount - primBase;
    if (nPrims > 0) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, primBase, 15, nPrims, gl.RGBA_INTEGER, gl.INT, primBuf, primBase * 60);
    }
    const nTiles = tileSetCount - tileSetBase;
    if (nTiles > 0) {
      setActiveTex(gl.TEXTURE1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, tileSetBase, 32, nTiles, gl.RGBA_INTEGER, gl.INT, tileBuf, tileSetBase * 128);
      tileSetBase = tileSetCount;
    }
    const nTmem = tmemRowCount - tmemRowBase;
    if (nTmem > 0) {
      setActiveTex(gl.TEXTURE2);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, tmemRowBase, 2048, nTmem, gl.RED_INTEGER, gl.UNSIGNED_SHORT, tmemAtlas, tmemRowBase * 2048);
      tmemRowBase = tmemRowCount;
    }

    gl.bufferSubData(gl.ARRAY_BUFFER, vertBase * 12, vertBuf, vertBase * 3, nVerts * 3);

    const fbWCur = activeColor.width;
    const fbHCur = activeColor.height;
    const invFbW = 1.0 / fbWCur;
    const invFbH = 1.0 / fbHCur;
    for (let s = 0; s < segLen; s++) {
      // A tiny simpler segment between two identical superset shaders can
      // keep that program bound. Depth/blend transitions and order are unchanged.
      let tier = segProg[s];
      if (s > 0 && s + 1 < segLen && segCount[s] <= 12 &&
          segProg[s - 1] > tier && segProg[s - 1] === segProg[s + 1]) {
        tier = segProg[s - 1];
      }
      setProgram(rdpProgs[tier]);
      if (progUniformFbW[tier] !== fbWCur || progUniformFbH[tier] !== fbHCur) {
        gl.uniform2f(rdpUInvFbSize[tier], invFbW, invFbH);
        progUniformFbW[tier] = fbWCur;
        progUniformFbH[tier] = fbHCur;
      }
      applyPipelineState(segKey[s]);
      gl.drawElements(gl.TRIANGLES, (segCount[s] >>> 2) * 6, gl.UNSIGNED_SHORT, (segStart[s] >>> 2) * 12);
      stats.glDrawCalls++;
    }
    stats.flushes = (stats.flushes ?? 0) + 1;

    activeColor.valid = true;
    activeColor.lastTouchedFrame = frameSeq;

    // Rotate only the per-flush primTex + VBO ring slot; keep persistent TMEM & tile atlases live!
    ringIdx = (ringIdx + 1) % RING_SLOTS;
    resetPrimStaging();
  }

  // Compute the exact 32-bit bitmask of 128-byte TMEM chunks (0..15 lower 2 KiB, 16..31 upper
  // 2 KiB / TLUT) that `FS_RDP` can read for `neededTileMask` under `(cycleMode, tlut, tileBase, om0)`.
  // Guarantees zero false hits while allowing dedup when stale trailing bytes or unused banks differ.
  function computeActiveTmemMask(neededTileMask: number, cycleMode: number, tlut: boolean, tileBase: number, om0: number): number {
    // O(1) fast path for single-tile and multi-tile 1/2-cycle draws using masks precomputed in `decodeTileIntoCache`.
    if (cycleMode < 2) {
      let effMask = neededTileMask;
      if (effMask === 0xff) {
        const t0 = tileBase & 7;
        if ((om0 & 0x10000) !== 0) {
          const maxLevel = (tileBase >>> 3) & 7;
          const detail = (om0 & 0x40000) !== 0 ? 1 : 0;
          const span = maxLevel + detail;
          if (span < 7) {
            effMask = 0;
            for (let k = 0; k <= span; k++) effMask |= 1 << ((t0 + k) & 7);
          }
        } else {
          effMask = cycleMode === 1 ? ((1 << t0) | (1 << ((t0 + 1) & 7))) : (1 << t0);
        }
        let dmLod = tilesMetaDirtyMask & effMask;
        while (dmLod !== 0) {
          const bit = dmLod & -dmLod;
          resolveTileMeta(31 - Math.clz32(bit));
          tilesMetaDirtyMask ^= bit;
          dmLod ^= bit;
        }
      }
      const lut = tlut ? decodedTileMaskTlut : decodedTileMaskNoTlut;
      if ((effMask & (effMask - 1)) === 0) {
        return lut[31 - Math.clz32(effMask)];
      }
      let mask = 0;
      let m = effMask;
      while (m !== 0) {
        const bit = m & -m;
        mask |= lut[31 - Math.clz32(bit)];
        m ^= bit;
      }
      return mask === 0 ? -1 : mask;
    }
    // COPY mode (`cycleMode === 2`): exact mask-only footprint.
    let mask = 0;
    const dt = decodedTiles;
    const bankBytes = tlut ? 2048 : 4096;
    let m = neededTileMask;
    while (m !== 0) {
      const bit = m & -m;
      const t = 31 - Math.clz32(bit);
      const o = t << 4;
      const info = dt[o + 8];
      const size = (info >>> 8) & 0xff;
      const sMaskAnd = dt[o + 11];
      const tMaskAnd = dt[o + 14];
      if (sMaskAnd < 0 || tMaskAnd < 0) return -1;
      const maxS = sMaskAnd;
      const maxT = tMaskAnd & 0xff;
      const sMaxBytes = size === 0 ? (maxS >>> 1) + 1 : size === 1 ? maxS + 1 : (maxS + 1) << 1;
      const tBankBytes = size === 3 ? 2048 : bankBytes;
      const tBankChunks = tBankBytes >>> 7;
      const offset = dt[o + 6] & (tBankBytes - 1);
      const stride = dt[o + 7];
      const spanBytes = stride * maxT + sMaxBytes;
      let tileMask: number;
      if (spanBytes >= tBankBytes) {
        tileMask = tBankChunks === 16 ? 0x0000ffff : -1;
      } else {
        const c0 = offset >>> 7;
        const c1 = (offset + spanBytes - 1) >>> 7;
        if (c1 < tBankChunks) {
          const hi = c1 === 31 ? -1 : (2 << c1) - 1;
          tileMask = hi & ~((1 << c0) - 1);
        } else {
          const hiEnd = tBankChunks === 16 ? 0x0000ffff : -1;
          const wrapEnd = c1 - tBankChunks;
          const loWrap = wrapEnd >= 31 ? -1 : (2 << wrapEnd) - 1;
          tileMask = (hiEnd & ~((1 << c0) - 1)) | loWrap;
        }
      }
      if (tlut) {
        tileMask |= size === 0 ? (1 << (16 + ((dt[o + 9] >>> 4) & 15))) : (0xffff0000 | 0);
      } else if (size === 3) {
        tileMask |= tileMask << 16;
      }
      mask |= tileMask;
      m ^= bit;
    }
    return mask === 0 ? -1 : mask;
  }

  // Exact single 128-byte chunk bitwise comparison against an atlas row (pure unboxed Int32Array
  // XOR-OR in 16-byte groups with early exit — zero BigInt boxing on 32-bit V8 / ARM / WebKit).
  function tmemSingleChunkEqual(candRow: number, c: number): boolean {
    const src = curTmemI32;
    const atl = tmemAtlasI32;
    const k = (c & 31) << 5;
    const b = (candRow << 10) + k;
    for (let j = 0; j < 32; j += 4) {
      if (
        ((atl[b + j] ^ src[k + j]) |
          (atl[b + j + 1] ^ src[k + j + 1]) |
          (atl[b + j + 2] ^ src[k + j + 2]) |
          (atl[b + j + 3] ^ src[k + j + 3])) !== 0
      ) {
        return false;
      }
    }
    return true;
  }

  function tmemChunksEqualBytes(candRow: number, mask: number): boolean {
    let cm = mask;
    while (cm !== 0) {
      const bit = cm & -cm;
      if (!tmemSingleChunkEqual(candRow, 31 - Math.clz32(bit))) return false;
      cm ^= bit;
    }
    return true;
  }

  // Intern one 128-byte TMEM chunk to an exact-memcmp-verified monotonic Int32 ID.
  // Diagonal 8-word hash `{1, 4, 11, 14, 16, 21, 26, 31}` samples all 8 16-byte rows,
  // all 4 mod-4 columns twice, and all 8 mod-8 columns (preventing stride-4/8/16/32
  // transparent-border collisions), then verifies all 32 words via pure unboxed Int32Array.
  function internTmemChunk(c: number): number {
    const src32 = curTmemI32;
    const w0 = (c & 31) << 5;
    const w31 = src32[w0 + 31];
    let h1 = Math.imul(0x811c9dc5 ^ src32[w0 + 1], 0x01000193);
    let h2 = Math.imul(0x9e3779b9 ^ src32[w0 + 4], 0x85ebca6b);
    h1 = Math.imul(h1 ^ src32[w0 + 11], 0x01000193);
    h2 = Math.imul(h2 ^ src32[w0 + 14], 0x85ebca6b);
    h1 = Math.imul(h1 ^ src32[w0 + 16], 0x01000193);
    h2 = Math.imul(h2 ^ src32[w0 + 21], 0x85ebca6b);
    h1 = Math.imul(h1 ^ src32[w0 + 26], 0x01000193);
    h2 = Math.imul(h2 ^ w31, 0x85ebca6b);

    let slot = (h1 ^ (h1 >>> 10) ^ h2) & CHUNK_HASH_MASK;
    const gen = chunkCacheGen;
    const pool32 = chunkPoolI32;
    const ch = chunkHash;
    let so = slot << 2;
    while (ch[so] === gen) {
      if (ch[so + 1] === h1 && ch[so + 2] === h2) {
        const id = ch[so + 3];
        const b = (id & (MAX_TMEM_CHUNKS - 1)) << 5;
        if (
          ((pool32[b + 31] ^ w31) | (pool32[b + 30] ^ src32[w0 + 30]) | (pool32[b + 29] ^ src32[w0 + 29]) | (pool32[b + 28] ^ src32[w0 + 28])) === 0 &&
          ((pool32[b] ^ src32[w0]) | (pool32[b + 1] ^ src32[w0 + 1]) | (pool32[b + 2] ^ src32[w0 + 2]) | (pool32[b + 3] ^ src32[w0 + 3])) === 0 &&
          ((pool32[b + 4] ^ src32[w0 + 4]) | (pool32[b + 5] ^ src32[w0 + 5]) | (pool32[b + 6] ^ src32[w0 + 6]) | (pool32[b + 7] ^ src32[w0 + 7])) === 0 &&
          ((pool32[b + 8] ^ src32[w0 + 8]) | (pool32[b + 9] ^ src32[w0 + 9]) | (pool32[b + 10] ^ src32[w0 + 10]) | (pool32[b + 11] ^ src32[w0 + 11])) === 0 &&
          ((pool32[b + 12] ^ src32[w0 + 12]) | (pool32[b + 13] ^ src32[w0 + 13]) | (pool32[b + 14] ^ src32[w0 + 14]) | (pool32[b + 15] ^ src32[w0 + 15])) === 0 &&
          ((pool32[b + 16] ^ src32[w0 + 16]) | (pool32[b + 17] ^ src32[w0 + 17]) | (pool32[b + 18] ^ src32[w0 + 18]) | (pool32[b + 19] ^ src32[w0 + 19])) === 0 &&
          ((pool32[b + 20] ^ src32[w0 + 20]) | (pool32[b + 21] ^ src32[w0 + 21]) | (pool32[b + 22] ^ src32[w0 + 22]) | (pool32[b + 23] ^ src32[w0 + 23])) === 0 &&
          ((pool32[b + 24] ^ src32[w0 + 24]) | (pool32[b + 25] ^ src32[w0 + 25]) | (pool32[b + 26] ^ src32[w0 + 26]) | (pool32[b + 27] ^ src32[w0 + 27])) === 0
        ) {
          return id;
        }
      }
      slot = (slot + 1) & CHUNK_HASH_MASK;
      so = slot << 2;
    }
    const id = chunkNextId++;
    const d0 = (id & (MAX_TMEM_CHUNKS - 1)) << 5;
    for (let j = 0; j < 32; j += 4) {
      pool32[d0 + j] = src32[w0 + j];
      pool32[d0 + j + 1] = src32[w0 + j + 1];
      pool32[d0 + j + 2] = src32[w0 + j + 2];
      pool32[d0 + j + 3] = src32[w0 + j + 3];
    }
    ch[so] = gen;
    ch[so + 1] = h1;
    ch[so + 2] = h2;
    ch[so + 3] = id;
    return id;
  }

  // Cold lazy-verification fallback when an atlas row chunk hasn't been interned yet (`aid === 0`).
  function verifyUninternedAtlasChunk(candRow: number, c: number, cid: number): boolean {
    if (!tmemSingleChunkEqual(candRow, c)) return false;
    atlasChunkIds[(candRow << 5) + c] = cid;
    return true;
  }

  // Exact active-chunk equality using interned Int32 chunk IDs (contiguous bit-run loops).
  function tmemRowChunkIdsEqual(candRow: number, mask: number): boolean {
    const aIds = atlasChunkIds;
    const cIds = curChunkId;
    const rOff = candRow << 5;
    let cm = mask;
    while (cm !== 0) {
      const c0 = 31 - Math.clz32(cm & -cm);
      const inv = ~(cm >>> c0);
      const runLen = inv === 0 ? 32 - c0 : 31 - Math.clz32(inv & -inv);
      const c1 = c0 + runLen;
      for (let c = c0; c < c1; c++) {
        const aid = aIds[rOff + c];
        const cid = cIds[c];
        if (aid !== cid && (aid !== 0 || !verifyUninternedAtlasChunk(candRow, c, cid))) return false;
      }
      cm &= c1 >= 32 ? 0 : -(1 << c1);
    }
    return true;
  }

  function ensureTmemRow(activeMask: number): void {
    if (curTmemRow >= 0 && (curTmemRowValidMask & activeMask) === activeMask) return;
    if (gpuTmemValid) {
      if (tmemRowCount >= maxTmemRows) {
        flushDraws(true);
        rotateTmemBank();
      }
      // Upload any pending CPU-staged TMEM rows first so advancing tmemRowBase preserves them.
      const pendingCpu = tmemRowCount - tmemRowBase;
      if (pendingCpu > 0) {
        setActiveTex(gl.TEXTURE2);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, tmemRowBase, 2048, pendingCpu, gl.RED_INTEGER, gl.UNSIGNED_SHORT, tmemAtlas, tmemRowBase << 11);
      }
      curTmemRow = tmemRowCount++;
      setScissor(false);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, liveTmemFbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, tmemAtlasFbos[tmemBank]);
      gl.blitFramebuffer(0, 0, 2048, 1, 0, curTmemRow, 2048, curTmemRow + 1, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      const restoreFbo = activeColor ? activeColor.activeFbo : null;
      gl.bindFramebuffer(gl.FRAMEBUFFER, restoreFbo);
      glFbo = restoreFbo;
      tmemRowBase = tmemRowCount;
      curTmemRowValidMask = -1;
      curTmemRowIsCpu = false;
      curTmemRowPatched = false;
      curTmemRowFullFailed = false;
      return;
    }
    // Reset the per-chunk intern pool safely before any chunk lookup if near capacity.
    if (chunkNextId + 32 >= MAX_TMEM_CHUNKS) {
      chunkNextId = 1;
      if (++chunkCacheGen === 0) {
        chunkCacheGen = 1;
        chunkHash.fill(0);
      }
      if (++tmemCacheGen === 0) {
        tmemCacheGen = 1;
        tmemHash.fill(0);
        atlasChunkRowGen.fill(0);
      }
      curChunkDirty = -1;
      curTmemRowValidMask = 0;
      curFastTexKey = -1;
    }
    // Intern only the active chunks modified since last draw (1-3 chunks on typical TMEM patches).
    let dirty = activeMask & curChunkDirty;
    if (dirty !== 0) {
      while (dirty !== 0) {
        const bit = dirty & -dirty;
        const c = 31 - Math.clz32(bit);
        curChunkId[c] = internTmemChunk(c);
        dirty ^= bit;
      }
      curChunkDirty &= ~activeMask;
    }
    // Fast promotion when switching tiles on an unchanged CPU resident row:
    // verify the newly needed chunks against `curTmemRow` and try full-row promotion once so
    // subsequent tiles hit the 1-instruction fast path without repeating failed full scans.
    if (curTmemRow >= 0 && curTmemRowIsCpu && !curTmemRowPatched && atlasChunkRowGen[curTmemRow] === tmemCacheGen) {
      // Ultra-fast full-row promotion when all 32 chunks are clean: one 8-iteration 4-wide
      // XOR-OR sweep over `atlasChunkIds` vs `curChunkId` avoids bit-by-bit `clz32` scans.
      if (curChunkDirty === 0 && !curTmemRowFullFailed) {
        const aIds = atlasChunkIds;
        const cIds = curChunkId;
        const rOff = curTmemRow << 5;
        let fullOk = true;
        let zeroMask = 0;
        for (let c = 0; c < 32; c += 4) {
          const d0 = aIds[rOff + c] ^ cIds[c];
          const d1 = aIds[rOff + c + 1] ^ cIds[c + 1];
          const d2 = aIds[rOff + c + 2] ^ cIds[c + 2];
          const d3 = aIds[rOff + c + 3] ^ cIds[c + 3];
          if ((d0 | d1 | d2 | d3) !== 0) {
            if (
              (d0 !== 0 && aIds[rOff + c] !== 0) ||
              (d1 !== 0 && aIds[rOff + c + 1] !== 0) ||
              (d2 !== 0 && aIds[rOff + c + 2] !== 0) ||
              (d3 !== 0 && aIds[rOff + c + 3] !== 0)
            ) {
              fullOk = false;
              break;
            }
            if (d0 !== 0) zeroMask |= 1 << c;
            if (d1 !== 0) zeroMask |= 1 << (c + 1);
            if (d2 !== 0) zeroMask |= 1 << (c + 2);
            if (d3 !== 0) zeroMask |= 1 << (c + 3);
          }
        }
        if (fullOk && (zeroMask === 0 || tmemChunksEqualBytes(curTmemRow, zeroMask))) {
          if (zeroMask !== 0) {
            let zm = zeroMask;
            while (zm !== 0) {
              const bit = zm & -zm;
              const c = 31 - Math.clz32(bit);
              aIds[rOff + c] = cIds[c];
              zm ^= bit;
            }
          }
          curTmemRowValidMask = -1;
          return;
        }
        curTmemRowFullFailed = true;
      }
      const missing = activeMask & ~curTmemRowValidMask;
      if (tmemRowChunkIdsEqual(curTmemRow, missing)) {
        const nextMask = curTmemRowValidMask | missing;
        if (nextMask === -1) {
          curTmemRowValidMask = -1;
        } else if (!curTmemRowFullFailed) {
          // Verify remaining chunks using interned chunk IDs first; byte-compare ONLY chunks
          // that are still dirty or lack a cached atlas chunk ID.
          const rest = ~nextMask;
          const dirtyMask = curChunkDirty;
          const cleanRest = rest & ~dirtyMask;
          let needBytes = rest & dirtyMask;
          const rOff = curTmemRow << 5;
          let ok = true;
          if (cleanRest !== 0) {
            let cm = cleanRest;
            while (cm !== 0) {
              const bit = cm & -cm;
              const c = 31 - Math.clz32(bit);
              const aid = atlasChunkIds[rOff + c];
              if (aid === 0) {
                needBytes |= bit;
              } else if (aid !== curChunkId[c]) {
                ok = false;
                break;
              }
              cm ^= bit;
            }
          }
          if (ok && (needBytes === 0 || tmemChunksEqualBytes(curTmemRow, needBytes))) {
            // Propagate verified chunk IDs in both directions so future lookups skip re-interning
            // and raw byte comparisons.
            if (needBytes !== 0) {
              let bm = needBytes;
              while (bm !== 0) {
                const bit = bm & -bm;
                const c = 31 - Math.clz32(bit);
                if ((curChunkDirty & bit) === 0) {
                  atlasChunkIds[rOff + c] = curChunkId[c];
                } else {
                  const aid = atlasChunkIds[rOff + c];
                  if (aid !== 0) {
                    curChunkId[c] = aid;
                    curChunkDirty ^= bit;
                  }
                }
                bm ^= bit;
              }
            }
            curTmemRowValidMask = -1;
          } else {
            curTmemRowFullFailed = true;
            curTmemRowValidMask = nextMask;
          }
        } else {
          curTmemRowValidMask = nextMask;
        }
        return;
      }
    }
    // Hash active interned chunk IDs (contiguous bit-run loops over at most 32 Int32s in L1).
    const cIds = curChunkId;
    let h1 = (0x811c9dc5 ^ activeMask) | 0;
    let h2 = 0x9e3779b9 | 0;
    let runC0 = -1;
    let runC1 = 0;
    if (activeMask === -1) {
      runC0 = 0;
      runC1 = 32;
      for (let c = 0; c < 32; c += 4) {
        h1 = Math.imul(h1 ^ cIds[c], 0x01000193);
        h2 = Math.imul(h2 ^ cIds[c + 1], 0x85ebca6b);
        h1 = Math.imul(h1 ^ cIds[c + 2], 0x01000193);
        h2 = Math.imul(h2 ^ cIds[c + 3], 0x85ebca6b);
      }
    } else {
      const lo = activeMask & -activeMask;
      if (((activeMask + lo) & activeMask) === 0) {
        runC0 = 31 - Math.clz32(lo);
        const hi = (activeMask + lo) | 0;
        runC1 = hi === 0 ? 32 : 31 - Math.clz32(hi);
        let c = runC0;
        for (; c + 3 < runC1; c += 4) {
          h1 = Math.imul(h1 ^ cIds[c], 0x01000193);
          h2 = Math.imul(h2 ^ cIds[c + 1], 0x85ebca6b);
          h1 = Math.imul(h1 ^ cIds[c + 2], 0x01000193);
          h2 = Math.imul(h2 ^ cIds[c + 3], 0x85ebca6b);
        }
        for (; c < runC1; c++) {
          h1 = Math.imul(h1 ^ cIds[c], 0x01000193);
          h2 = Math.imul(h2 ^ (cIds[c] + c), 0x85ebca6b);
        }
      } else {
        let fm = activeMask;
        while (fm !== 0) {
          const c0 = 31 - Math.clz32(fm & -fm);
          const inv = ~(fm >>> c0);
          const runLen = inv === 0 ? 32 - c0 : 31 - Math.clz32(inv & -inv);
          const c1 = c0 + runLen;
          for (let c = c0; c < c1; c++) {
            const id = cIds[c];
            h1 = Math.imul(h1 ^ id, 0x01000193);
            h2 = Math.imul(h2 ^ (id + c), 0x85ebca6b);
          }
          fm &= c1 >= 32 ? 0 : -(1 << c1);
        }
      }
    }
    let slot = (h1 ^ (h1 >>> 9) ^ h2) & TMEM_HASH_MASK;
    const gen = tmemCacheGen;
    const th = tmemHash;
    const aIds = atlasChunkIds;
    let so = slot << 3;
    while (th[so] === gen) {
      if (th[so + 1] === activeMask && th[so + 2] === h1 && th[so + 3] === h2) {
        const candRow = th[so + 4];
        let matched = true;
        if (runC0 >= 0) {
          const rOff = candRow << 5;
          let c = runC0;
          for (; c + 3 < runC1; c += 4) {
            if (
              ((aIds[rOff + c] ^ cIds[c]) |
                (aIds[rOff + c + 1] ^ cIds[c + 1]) |
                (aIds[rOff + c + 2] ^ cIds[c + 2]) |
                (aIds[rOff + c + 3] ^ cIds[c + 3])) !== 0
            ) {
              for (let j = c; j < c + 4; j++) {
                const aid = aIds[rOff + j];
                const cid = cIds[j];
                if (aid !== cid && (aid !== 0 || !verifyUninternedAtlasChunk(candRow, j, cid))) {
                  matched = false;
                  break;
                }
              }
              if (!matched) break;
            }
          }
          if (matched) {
            for (; c < runC1; c++) {
              const aid = aIds[rOff + c];
              const cid = cIds[c];
              if (aid !== cid && (aid !== 0 || !verifyUninternedAtlasChunk(candRow, c, cid))) {
                matched = false;
                break;
              }
            }
          }
        } else {
          matched = tmemRowChunkIdsEqual(candRow, activeMask);
        }
        if (matched) {
          curTmemRow = candRow;
          curTmemRowValidMask = activeMask;
          curTmemRowIsCpu = true;
          curTmemRowPatched = false;
          curTmemRowFullFailed = false;
          return;
        }
      }
      slot = (slot + 1) & TMEM_HASH_MASK;
      so = slot << 3;
    }
    if (tmemRowCount >= maxTmemRows) {
      flushDraws(true);
      rotateTmemBank();
      slot = (h1 ^ (h1 >>> 9) ^ h2) & TMEM_HASH_MASK;
      so = slot << 3;
    }
    curTmemRow = tmemRowCount++;
    tmemAtlasI32.set(curTmemI32, curTmemRow << 10);
    const rOff = curTmemRow << 5;
    const dirtyMask = curChunkDirty;
    for (let c = 0; c < 32; c++) {
      atlasChunkIds[rOff + c] = (dirtyMask & (1 << c)) === 0 ? cIds[c] : 0;
    }
    atlasChunkRowGen[curTmemRow] = tmemCacheGen;
    th[so] = tmemCacheGen;
    th[so + 1] = activeMask;
    th[so + 2] = h1;
    th[so + 3] = h2;
    th[so + 4] = curTmemRow;
    curTmemRowValidMask = -1;
    curTmemRowIsCpu = true;
    curTmemRowPatched = false;
    curTmemRowFullFailed = false;
  }

  function ensureTmemAndTiles(neededTileMask: number, cycleMode: number, tlut: boolean, tileBase: number, om0: number): void {
    // 0. Reset tile-descriptor intern pool safely before any tile lookup if near capacity.
    if (tileDescNextId + 8 >= MAX_TILE_DESCS) {
      tileDescNextId = 1;
      if (++tileDescGen === 0) {
        tileDescGen = 1;
        tileDescHash.fill(0);
      }
      if (++tileCacheGen === 0) {
        tileCacheGen = 1;
        tileSingleRowGen.fill(0);
        tileMulti.fill(0);
      }
      tilesMetaDirtyMask = 0xff;
      curTileSetValidMask = 0;
      singleTileRow.fill(-1);
      curFastTexKey = -1;
    }
    // 1. Intern dirty needed tiles (`curTileId[t]` + active TMEM masks) without full 16-word decode
    // on steady-state cache hits; COPY mode also needs decoded mask fields for `computeActiveTmemMask`.
    let dmMeta = tilesMetaDirtyMask & neededTileMask;
    while (dmMeta !== 0) {
      const bit = dmMeta & -dmMeta;
      resolveTileMeta(31 - Math.clz32(bit));
      tilesMetaDirtyMask ^= bit;
      dmMeta ^= bit;
    }
    if (cycleMode >= 2) {
      let dmDec = tilesDirtyMask & neededTileMask;
      while (dmDec !== 0) {
        const bit = dmDec & -dmDec;
        decodeTileIntoCache(31 - Math.clz32(bit));
        tilesDirtyMask ^= bit;
        dmDec ^= bit;
      }
    }
    // 2. Resolve active-range TMEM first so any TMEM capacity overflow flushes cleanly before staging tiles.
    let activeMask = 0;
    if (curTmemRow < 0 || curTmemRowValidMask !== -1) {
      activeMask = computeActiveTmemMask(neededTileMask, cycleMode, tlut, tileBase, om0);
      if (curTmemRow < 0 || (curTmemRowValidMask & activeMask) !== activeMask) {
        ensureTmemRow(activeMask);
      }
    }
    // 3. Fast path: current tile-set row already holds valid decoded descriptors for all needed tiles.
    if (curTileSetRow >= 0 && (curTileSetValidMask & neededTileMask) === neededTileMask) {
      if ((neededTileMask & (neededTileMask - 1)) === 0) {
        singleTileRow[31 - Math.clz32(neededTileMask)] = curTileSetRow;
      }
      curTmemOkMask = activeMask === 0 ? -1 : activeMask;
      curFastTexKey = cachedTexKeyBase | tileBase;
      curFastTexNeed = neededTileMask;
      return;
    }
    // 4. Single-tile O(1) dedup path via interned `curTileId[t]`.
    if ((neededTileMask & (neededTileMask - 1)) === 0) {
      const t = 31 - Math.clz32(neededTileMask);
      const cachedRow = singleTileRow[t];
      if (cachedRow >= 0) {
        curTileSetRow = cachedRow;
        curTileSetValidMask = neededTileMask;
        curTmemOkMask = activeMask === 0 ? -1 : activeMask;
        curFastTexKey = cachedTexKeyBase | tileBase;
        curFastTexNeed = neededTileMask;
        return;
      }
      const tid = curTileId[t];
      if (tileSingleRowGen[tid] === tileCacheGen) {
        const hitRow = tileSingleRowVal[tid];
        singleTileRow[t] = hitRow;
        curTileSetRow = hitRow;
        curTileSetValidMask = neededTileMask;
        curTmemOkMask = activeMask === 0 ? -1 : activeMask;
        curFastTexKey = cachedTexKeyBase | tileBase;
        curFastTexNeed = neededTileMask;
        return;
      }
      if ((tilesDirtyMask & neededTileMask) !== 0) {
        decodeTileIntoCache(t);
        tilesDirtyMask ^= neededTileMask;
      }
      if (tileSetCount >= maxTileSets) {
        flushDraws(true);
        rotateTileBank();
      }
      const row = tileSetCount++;
      const dstBase = (row << 7) + (t << 4);
      const srcBase = t << 4;
      for (let k = 0; k < 16; k++) tileBuf[dstBase + k] = decodedTiles[srcBase + k];
      tileSingleRowGen[tid] = tileCacheGen;
      tileSingleRowVal[tid] = row;
      singleTileRow[t] = row;
      curTileSetRow = row;
      curTileSetValidMask = neededTileMask;
      curTmemOkMask = activeMask === 0 ? -1 : activeMask;
      curFastTexKey = cachedTexKeyBase | tileBase;
      curFastTexNeed = neededTileMask;
      return;
    }

    // 5. Multi-tile path (2-cycle T0+T1 or LOD): dedup via exact interned tile IDs (8 Int32s vs 32 raw words).
    const tIds = curTileId;
    let mh1 = neededTileMask;
    let mh2 = 0x811c9dc5 | 0;
    if (neededTileMask === 0xff) {
      mh1 = (Math.imul(tIds[0] ^ (tIds[1] << 12), 0x01000193) ^ Math.imul(tIds[2] ^ (tIds[3] << 12), 0x85ebca6b) ^ Math.imul(tIds[4] ^ (tIds[5] << 12), 0x27d4eb2d) ^ Math.imul(tIds[6] ^ (tIds[7] << 12), 0xc2b2ae35)) | 0;
      mh2 = (Math.imul(tIds[0] ^ tIds[4], 0x85ebca6b) ^ Math.imul(tIds[1] ^ tIds[5], 0x01000193) ^ Math.imul(tIds[2] ^ tIds[6], 0xc2b2ae35) ^ Math.imul(tIds[3] ^ tIds[7], 0x27d4eb2d)) | 0;
    } else {
      let m = neededTileMask;
      while (m !== 0) {
        const bit = m & -m;
        const t = 31 - Math.clz32(bit);
        const id = tIds[t];
        mh1 = Math.imul(mh1 ^ id, 0x01000193);
        mh2 = Math.imul(mh2 ^ (id + t), 0x85ebca6b);
        m ^= bit;
      }
    }
    let slot = (mh1 ^ (mh1 >>> 8) ^ mh2) & TILE_MULTI_MASK;
    const gen = tileCacheGen;
    const multiIds = tileMultiIds;
    const tm = tileMulti;
    let mOff = slot << 3;
    while (tm[mOff] === gen) {
      if (tm[mOff + 1] === neededTileMask && tm[mOff + 2] === mh1 && tm[mOff + 3] === mh2) {
        let eq = true;
        if (neededTileMask === 0xff) {
          if (
            ((multiIds[mOff] ^ tIds[0]) | (multiIds[mOff + 1] ^ tIds[1]) | (multiIds[mOff + 2] ^ tIds[2]) | (multiIds[mOff + 3] ^ tIds[3])) !== 0 ||
            ((multiIds[mOff + 4] ^ tIds[4]) | (multiIds[mOff + 5] ^ tIds[5]) | (multiIds[mOff + 6] ^ tIds[6]) | (multiIds[mOff + 7] ^ tIds[7])) !== 0
          ) {
            eq = false;
          }
        } else {
          let cm = neededTileMask;
          while (cm !== 0) {
            const bit = cm & -cm;
            const t = 31 - Math.clz32(bit);
            if (multiIds[mOff + t] !== tIds[t]) {
              eq = false;
              break;
            }
            cm ^= bit;
          }
        }
        if (eq) {
          curTileSetRow = tm[mOff + 4];
          curTileSetValidMask = neededTileMask;
          curTmemOkMask = activeMask === 0 ? -1 : activeMask;
          curFastTexKey = cachedTexKeyBase | tileBase;
          curFastTexNeed = neededTileMask;
          return;
        }
      }
      slot = (slot + 1) & TILE_MULTI_MASK;
      mOff = slot << 3;
    }
    let dmMiss = tilesDirtyMask & neededTileMask;
    while (dmMiss !== 0) {
      const bit = dmMiss & -dmMiss;
      decodeTileIntoCache(31 - Math.clz32(bit));
      tilesDirtyMask ^= bit;
      dmMiss ^= bit;
    }
    if (tileSetCount >= maxTileSets) {
      flushDraws(true);
      rotateTileBank();
      slot = (mh1 ^ (mh1 >>> 8) ^ mh2) & TILE_MULTI_MASK;
      mOff = slot << 3;
    }
    const row = tileSetCount++;
    const rowBase = row << 7;
    if (neededTileMask === 0xff) {
      tileBuf.set(decodedTiles, rowBase);
      multiIds[mOff] = tIds[0]; multiIds[mOff + 1] = tIds[1]; multiIds[mOff + 2] = tIds[2]; multiIds[mOff + 3] = tIds[3];
      multiIds[mOff + 4] = tIds[4]; multiIds[mOff + 5] = tIds[5]; multiIds[mOff + 6] = tIds[6]; multiIds[mOff + 7] = tIds[7];
    } else {
      let cm = neededTileMask;
      while (cm !== 0) {
        const bit = cm & -cm;
        const t = 31 - Math.clz32(bit);
        const off = t << 4;
        for (let k = 0; k < 16; k++) tileBuf[rowBase + off + k] = decodedTiles[off + k];
        multiIds[mOff + t] = tIds[t];
        cm ^= bit;
      }
    }
    tm[mOff] = tileCacheGen;
    tm[mOff + 1] = neededTileMask;
    tm[mOff + 2] = mh1;
    tm[mOff + 3] = mh2;
    tm[mOff + 4] = row;
    curTileSetRow = row;
    curTileSetValidMask = neededTileMask;
    curTmemOkMask = activeMask === 0 ? -1 : activeMask;
    curFastTexKey = cachedTexKeyBase | tileBase;
    curFastTexNeed = neededTileMask;
  }

  // Cached per-state combiner/blender usage bitmask & derived shader/texture dispatch flags
  // (recomputed only when om0/om1/comb0/comb1 change).
  let usageDirty = true;
  let cachedUsageFlags = 0;
  let cachedPrimProgNoPic = PROG_UBER;
  let cachedNeedsTexNoPic = false;
  let cachedSingleTile = false;
  let cachedTexKeyBase = 0;
  let batchDrawCount = 0;

  function getUsageFlags(cycleMode: number): number {
    if (!usageDirty) return cachedUsageFlags;
    const om0 = regs[R_OM0];
    const om1 = regs[R_OM1];
    const comb0 = regs[R_COMB0];
    const comb1 = regs[R_COMB1];
    const multiCyc = cycleMode === 1;
    let flags = 0;
    if ((om0 & 0x10000) !== 0) flags |= 4 | 16; // useLod + useP13
    if (((om1 >>> 26) & 3) === 2 || (multiCyc && ((om1 >>> 24) & 3) === 2)) flags |= 8; // useShade
    if ((om1 & 3) === 1) flags |= 32; // alphaTest && !alphaDith -> useP14
    if ((om1 & 3) === 3) flags |= 128; // alphaTest && alphaDith -> useNoise

    if (multiCyc) {
      const f0 =
        USAGE_LUT_CA[(comb0 >>> 20) & 0xf] |
        USAGE_LUT_CB[(comb1 >>> 28) & 0xf] |
        USAGE_LUT_CC[(comb0 >>> 15) & 0x1f] |
        USAGE_LUT_CD[(comb1 >>> 15) & 7] |
        USAGE_LUT_CD[(comb0 >>> 12) & 7] |
        USAGE_LUT_CD[(comb1 >>> 12) & 7] |
        USAGE_LUT_AC[(comb0 >>> 9) & 7] |
        USAGE_LUT_CD[(comb1 >>> 9) & 7];
      const f1Raw =
        USAGE_LUT_CA[(comb0 >>> 5) & 0xf] |
        USAGE_LUT_CB[(comb1 >>> 24) & 0xf] |
        USAGE_LUT_CC[comb0 & 0x1f] |
        USAGE_LUT_CD[(comb1 >>> 6) & 7] |
        USAGE_LUT_CD[(comb1 >>> 21) & 7] |
        USAGE_LUT_CD[(comb1 >>> 3) & 7] |
        USAGE_LUT_AC[(comb1 >>> 18) & 7] |
        USAGE_LUT_CD[comb1 & 7];
      // Cycle 1 swaps TEXEL0/TEXEL1
      const f1 = (f1Raw & ~3) | ((f1Raw & 1) << 1) | ((f1Raw & 2) >>> 1);
      flags |= f0 | f1;
      const p0m = (om1 >>> 30) & 3, a0m = (om1 >>> 26) & 3, m0m = (om1 >>> 22) & 3;
      const fp = (om1 >>> 28) & 3, fa = (om1 >>> 24) & 3, fm = (om1 >>> 20) & 3;
      if (p0m === 3 || m0m === 3 || a0m === 1 || fp === 3 || fm === 3 || fa === 1) flags |= 16;
      if (p0m === 2 || m0m === 2 || fp === 2 || fm === 2) flags |= 32;
    } else if (cycleMode === 0) {
      flags |=
        USAGE_LUT_CA[(comb0 >>> 5) & 0xf] |
        USAGE_LUT_CB[(comb1 >>> 24) & 0xf] |
        USAGE_LUT_CC[comb0 & 0x1f] |
        USAGE_LUT_CD[(comb1 >>> 6) & 7] |
        USAGE_LUT_CD[(comb1 >>> 21) & 7] |
        USAGE_LUT_CD[(comb1 >>> 3) & 7] |
        USAGE_LUT_AC[(comb1 >>> 18) & 7] |
        USAGE_LUT_CD[comb1 & 7];
      const fp = (om1 >>> 30) & 3, fa = (om1 >>> 26) & 3, fm = (om1 >>> 22) & 3;
      if (fp === 3 || fm === 3 || fa === 1) flags |= 16;
      if (fp === 2 || fm === 2) flags |= 32;
    }
    cachedUsageFlags = flags;
    cachedPrimProgNoPic =
      cycleMode === 3
        ? PROG_FLAT
        : cycleMode === 0 && (flags & 198) === 0 && (om1 & 3) !== 3
          ? (flags & 1) === 0
            ? PROG_FLAT
            : PROG_1C
          : PROG_UBER;
    cachedNeedsTexNoPic = cycleMode === 2 || (flags & 3) !== 0;
    cachedSingleTile = cycleMode === 2 || (cycleMode === 0 && (flags & 7) === 1);
    cachedTexKeyBase = (cycleMode << 6) | ((om0 & 0x78000) >>> 7) | ((flags & 7) << 12);
    usageDirty = false;
    return flags;
  }

  // Shared cold fallback for texture/tile staging so both `queueTriangleFromPacket` and
  // `queueRectPrimitive` keep only the 1-compare `curFastTexKey` + `singleTileRow` fast paths inline.
  function resolveSlowTexTileRow(
    tile: number,
    cycleMode: number,
    usageFlags: number,
    om0: number,
    pKey: number,
  ): number {
    const t0 = tile & 7;
    if (cachedSingleTile && curTmemRow >= 0 && curTmemRowValidMask === -1) {
      const fastSingle = singleTileRow[t0];
      if (fastSingle >= 0) return fastSingle;
      ensureTmemAndTiles(1 << t0, cycleMode, (om0 & 0x8000) !== 0, tile, om0);
      curPipelineKey = pKey;
      return curTileSetRow;
    }
    const neededMask =
      cycleMode === 2
        ? 1 << t0
        : (usageFlags & 4) !== 0
          ? 0xff
          : cycleMode === 1
            ? ((usageFlags & 1) !== 0 ? 1 << t0 : 0) | ((usageFlags & 2) !== 0 ? 1 << ((t0 + 1) & 7) : 0)
            : 1 << t0;
    if (curTmemRow >= 0 && curTmemRowValidMask === -1) {
      const singleTile =
        neededMask !== 0 && (neededMask & (neededMask - 1)) === 0 ? 31 - Math.clz32(neededMask) : -1;
      const fastSingleTile = singleTile >= 0 ? singleTileRow[singleTile] : -1;
      if (fastSingleTile >= 0) return fastSingleTile;
      if (curTileSetRow >= 0 && (curTileSetValidMask & neededMask) === neededMask) {
        if (singleTile >= 0) singleTileRow[singleTile] = curTileSetRow;
        return curTileSetRow;
      }
    }
    ensureTmemAndTiles(neededMask, cycleMode, (om0 & 0x8000) !== 0, tile, om0);
    curPipelineKey = pKey;
    return curTileSetRow;
  }

  // Cold helpers for fractional-knee short straddling triangles and single-scanline knee quads
  // (hoisted out of `emitTriangleGeom` and reading `primBuf[o..o+7]` directly so `emitTriangleGeom`
  // keeps minimal live registers across its 2-band loop and inlines `emitConvQuad` cleanly).
  function emitShortStraddleQuad(o: number, pIdx: number, yTop: number, yBot: number): void {
    const pb = primBuf;
    const yMidSub = pb[o + 7];
    const yhBase = pb[o + 6] & ~3;
    const xh = pb[o + 0];
    const xm = pb[o + 1];
    const xl = pb[o + 2];
    const dxhdy = pb[o + 3];
    const dxmdy = pb[o + 4];
    const dxldy = pb[o + 5];
    const scXMin = curScXMin;
    const scXMax = curScXMax;
    const s0 = yTop << 2;
    const s1 = (yBot << 2) - 1;
    const xh0 = xh + (s0 - yhBase) * dxhdy;
    const xh1 = xh + (s1 - yhBase) * dxhdy;
    const xm0 = xm + (s0 - yhBase) * dxmdy;
    const xm1 = xm + (yMidSub - 1 - yhBase) * dxmdy;
    const xl1 = xl + (s1 - yMidSub) * dxldy;
    const bMin = Math.min(xh0, xh1, xm0, xm1, xl, xl1);
    const bMax = Math.max(xh0, xh1, xm0, xm1, xl, xl1);
    if (bMax >= 0x400_0000 || bMin < -0x400_0000) {
      if (scXMax > scXMin) emitConvQuad(scXMin, scXMax, yTop, scXMax, scXMin, yBot, pIdx);
    } else if (bMax >= ((scXMin - 1) << 15) && bMin <= ((scXMax + 1) << 15)) {
      const qx0r = (bMin >> 15) - 1;
      const qx1r = ((bMax + 32767) >> 15) + 1;
      const qx0 = Math.max(qx0r, scXMin);
      const qx1 = Math.min(qx1r, scXMax);
      if (qx1 > qx0) emitConvQuad(qx0, qx1, yTop, qx1, qx0, yBot, pIdx);
    }
  }

  function emitKneeQuad(o: number, pIdx: number, yMidLine: number, split: number): void {
    const pb = primBuf;
    const yhBase = pb[o + 6] & ~3;
    const xh = pb[o + 0];
    const xm = pb[o + 1];
    const xl = pb[o + 2];
    const dxhdy = pb[o + 3];
    const dxmdy = pb[o + 4];
    const dxldy = pb[o + 5];
    const scXMin = curScXMin;
    const scXMax = curScXMax;
    const baseSub = yMidLine << 2;
    const xh0 = xh + (baseSub - yhBase) * dxhdy;
    const xh3 = xh0 + 3 * dxhdy;
    const xm0 = xm + (baseSub - yhBase) * dxmdy;
    const xm1 = xm0 + (split - 1) * dxmdy;
    const xl1 = xl + (3 - split) * dxldy;
    const mMin = Math.min(xh0, xh3, xm0, xm1, xl, xl1);
    const mMax = Math.max(xh0, xh3, xm0, xm1, xl, xl1);
    if (mMax >= 0x400_0000 || mMin < -0x400_0000) {
      if (scXMax > scXMin) emitConvQuad(scXMin, scXMax, yMidLine, scXMax, scXMin, yMidLine + 1, pIdx);
    } else {
      const qx0r = (mMin >> 15) - 1;
      const qx1r = ((mMax + 32767) >> 15) + 1;
      const qx0 = Math.max(qx0r, scXMin);
      const qx1 = Math.min(qx1r, scXMax);
      if (qx1 > qx0) emitConvQuad(qx0, qx1, yMidLine, qx1, qx0, yMidLine + 1, pIdx);
    }
  }

  // Unified 4-Smi-arg triangle band emitter: reads the already-staged edge ints from `primBuf[o..o+7]`
  // (hot in L1) and emits both upper/lower linear bands in one flat loop, hoisting `zState` & `vertBuf`
  // reads out of the 2-band loop (eliminating 2x 9-arg calls and duplicate closure/zState loads).
  function emitTriangleGeom(o: number, pIdx: number, yTop: number, yBot: number): void {
    const pb = primBuf;
    const yMidSub = pb[o + 7];
    const yhBase = pb[o + 6] & ~3;
    const yMidLine = yMidSub >> 2;
    const split = yMidSub & 3;
    const totalH = yBot - yTop;
    if (totalH > 0 && totalH <= 4 && yMidLine >= yTop && yMidLine < yBot && split !== 0) {
      emitShortStraddleQuad(o, pIdx, yTop, yBot);
      return;
    }
    const xh = pb[o + 0];
    const xm = pb[o + 1];
    const xl = pb[o + 2];
    const dxhdy = pb[o + 3];
    const dxmdy = pb[o + 4];
    const dxldy = pb[o + 5];
    const scXMin = curScXMin;
    const scXMax = curScXMax;
    const scLoRaw = (scXMin - 1) << 15;
    const scHiRaw = (scXMax + 1) << 15;
    const uEnd = Math.min(yBot, Math.max(yTop, yMidLine));
    const lStart = split === 0 ? uEnd : Math.max(yTop, yMidLine + 1);
    const zAffine = curZAffine;
    const zs = zState;
    const zConst = zs[ZS_CONST];
    const zBase = zs[ZS_BASE];
    const zDx = zs[ZS_DX];
    const zDy = zs[ZS_DY];
    const zLo = zs[ZS_DECAL];
    const zBias = zs[ZS_BIAS];
    const vb = vertBuf;
    for (let band = 0; band < 2; band++) {
      let ya: number, yb: number, ob: number, os: number, oRef: number;
      if (band === 0) {
        ya = yTop; yb = uEnd; ob = xm; os = dxmdy; oRef = yhBase;
      } else {
        if (split !== 0 && yMidLine >= yTop && yMidLine < yBot) {
          emitKneeQuad(o, pIdx, yMidLine, split);
        }
        ya = lStart; yb = yBot; ob = xl; os = dxldy; oRef = yMidSub;
      }
      const h = yb - ya;
      if (h <= 0) continue;
      const s0a = ya << 2;
      const s1b = (yb << 2) - 1;
      const xh0r = xh + (s0a - yhBase) * dxhdy;
      const xh1r = xh + (s1b - yhBase) * dxhdy;
      const ob0r = ob + (s0a - oRef) * os;
      const ob1r = ob + (s1b - oRef) * os;
      const allMin = Math.min(xh0r, xh1r, ob0r, ob1r);
      const allMax = Math.max(xh0r, xh1r, ob0r, ob1r);
      let x0l: number, x0r: number, x1l: number, x1r: number;
      if (allMax >= 0x400_0000 || allMin < -0x400_0000) {
        if (scXMax <= scXMin) continue;
        x0l = x1l = scXMin;
        x0r = x1r = scXMax;
      } else {
        if (allMax < scLoRaw || allMin > scHiRaw) continue;
        if (h <= 3) {
          const qx0r = (allMin >> 15) - 1;
          const qx1r = ((allMax + 32767) >> 15) + 1;
          const qx0 = Math.max(qx0r, scXMin);
          const qx1 = Math.min(qx1r, scXMax);
          if (qx1 <= qx0) continue;
          x0l = x1l = qx0;
          x0r = x1r = qx1;
        } else {
          // The extrema of each linear edge on a scanline occur at subline 0 or 3.
          const dxh3 = dxhdy * 3;
          const os3 = os * 3;
          const lT = Math.min(xh0r, xh0r + dxh3, ob0r, ob0r + os3) * INV_32768;
          const rT = Math.max(xh0r, xh0r + dxh3, ob0r, ob0r + os3) * INV_32768;
          const lB = Math.min(xh1r, xh1r - dxh3, ob1r, ob1r - os3) * INV_32768;
          const rB = Math.max(xh1r, xh1r - dxh3, ob1r, ob1r - os3) * INV_32768;
          const halfInv = h < 512 ? HALF_INV_HM1[h] : 0.5 / (h - 1);
          const hsl = (lB - lT) * halfInv;
          const hsr = (rB - rT) * halfInv;
          x0l = Math.floor(lT - hsl) - 1;
          x1l = Math.floor(lB + hsl) - 1;
          x0r = Math.ceil(rT - hsr) + 1;
          x1r = Math.ceil(rB + hsr) + 1;
          // Exact scissor clamp when both endpoints of an edge lie outside the scissor box
          // (trims wide 4P splitscreen triangles without shifting any in-scissor edge slope).
          if (Math.max(x0l, x1l) < scXMin) { x0l = scXMin; x1l = scXMin; }
          if (Math.min(x0r, x1r) > scXMax) { x0r = scXMax; x1r = scXMax; }
          if (x0r <= x0l && x1r <= x1l) continue;
        }
      }
      let z0: number, z1: number, z2: number, z3: number;
      if (!zAffine) {
        z0 = z1 = z2 = z3 = zConst;
      } else {
        const zb0 = zBase + ya * zDy;
        const zb1 = zBase + yb * zDy;
        const d0 = zb0 + x0l * zDx;
        const d1 = zb0 + x0r * zDx;
        const d2 = zb1 + x1r * zDx;
        const d3 = zb1 + x1l * zDx;
        if (Math.min(d0, d1, d2, d3) < zLo || Math.max(d0, d1, d2, d3) > MAX_DEPTH) {
          polyD[0] = d0;
          polyD[1] = d1;
          polyD[2] = d2;
          polyD[3] = d3;
          emitConvQuadClipped(x0l, x0r, ya, x1r, x1l, yb, pIdx);
          continue;
        }
        z0 = d0 * 2.0 - zBias;
        z1 = d1 * 2.0 - zBias;
        z2 = d2 * 2.0 - zBias;
        z3 = d3 * 2.0 - zBias;
      }
      const vo = vertCount * 3;
      const top = (ya << 10) | pIdx;
      const bottom = (yb << 10) | pIdx;
      vb[vo + 11] = z3;
      vb[vo] = x0l; vb[vo + 1] = top; vb[vo + 2] = z0;
      vb[vo + 3] = x0r; vb[vo + 4] = top; vb[vo + 5] = z1;
      vb[vo + 6] = x1r; vb[vo + 7] = bottom; vb[vo + 8] = z2;
      vb[vo + 9] = x1l; vb[vo + 10] = bottom;
      vertCount += 4;
    }
  }

  // Reusable zero-GC scratch arrays for exact affine vertex-Z depth plane clipping
  const polyX = new Float64Array(8);
  const polyY = new Float64Array(8);
  const polyD = new Float64Array(8);
  const tmpPX = new Float64Array(8);
  const tmpPY = new Float64Array(8);
  const tmpPD = new Float64Array(8);
  const midPX = new Float64Array(8);
  const midPY = new Float64Array(8);
  const midPD = new Float64Array(8);

  // Active primitive's exact affine vertex-Z state stored in an unboxed Float64Array
  // (avoids per-triangle HeapNumber boxing in V8 closure context slots).
  const INV_Z_SCALE = 1.0 / 2147483648.0;
  const ZS_CONST = 0, ZS_BASE = 1, ZS_DX = 2, ZS_DY = 3, ZS_DECAL = 4, ZS_BIAS = 5;
  const zState = new Float64Array(6);
  let curZAffine = false;

  function clipPolyByDepth(
    inN: number,
    inX: Float64Array,
    inY: Float64Array,
    inD: Float64Array,
    outX: Float64Array,
    outY: Float64Array,
    outD: Float64Array,
    thresh: number,
    keepAbove: boolean,
  ): number {
    let outN = 0;
    for (let i = 0; i < inN; i++) {
      const j = i + 1 === inN ? 0 : i + 1;
      const d0 = inD[i], d1 = inD[j];
      const aIn = keepAbove ? d0 >= thresh : d0 <= thresh;
      const bIn = keepAbove ? d1 >= thresh : d1 <= thresh;
      if (aIn) {
        outX[outN] = inX[i];
        outY[outN] = inY[i];
        outD[outN] = d0;
        outN++;
      }
      if (aIn !== bIn) {
        const denom = d1 - d0;
        const t = denom === 0 ? 0.5 : (thresh - d0) / denom;
        outX[outN] = inX[i] + t * (inX[j] - inX[i]);
        outY[outN] = inY[i] + t * (inY[j] - inY[i]);
        outD[outN] = thresh;
        outN++;
      }
    }
    return outN;
  }

  // @ref LLP 0004#d9 — All original band vertices lie on integer scanlines.
  // Clipping can create fractional Y only at the near or far plane. At those
  // intersections Z is exactly -1 or 1 - (1 + decalBias * 262144) / 131072.
  // Pack that gap (0 for near, 1..4097 for far) with the primitive row, tagged
  // below -1. Both encodings fit in 24 bits, preserving every float32 coordinate.
  function writeFanVertex(o: number, x: number, y: number, z: number, pIdx: number): void {
    vertBuf[o] = x;
    if (Number.isInteger(y)) {
      vertBuf[o + 1] = (y << 10) | pIdx;
      vertBuf[o + 2] = z;
    } else {
      const gap = z === -1 ? 0 : (1 - z) * 131072;
      vertBuf[o + 1] = y;
      vertBuf[o + 2] = -2 - ((gap << 10) | pIdx);
    }
  }

  function emitPolyFanConstZ(
    n: number,
    xs: Float64Array,
    ys: Float64Array,
    zNdc: number,
    pIdx: number,
  ): void {
    if (n < 3) return;
    let o = vertCount * 3;
    const x0 = xs[0], y0 = ys[0];
    for (let k = 1; k < n - 1; k += 2) {
      const k2 = k + 2 < n ? k + 2 : k + 1;
      writeFanVertex(o + 0, x0, y0, zNdc, pIdx);
      writeFanVertex(o + 3, xs[k], ys[k], zNdc, pIdx);
      writeFanVertex(o + 6, xs[k + 1], ys[k + 1], zNdc, pIdx);
      writeFanVertex(o + 9, xs[k2], ys[k2], zNdc, pIdx);
      o += 12;
      vertCount += 4;
    }
  }

  function emitPolyFanAffineZ(
    n: number,
    xs: Float64Array,
    ys: Float64Array,
    ds: Float64Array,
    decalBias: number,
    pIdx: number,
  ): void {
    if (n < 3) return;
    let o = vertCount * 3;
    const x0 = xs[0], y0 = ys[0];
    const z0 = (ds[0] - decalBias) * 2.0 - 1.0;
    for (let k = 1; k < n - 1; k += 2) {
      const k2 = k + 2 < n ? k + 2 : k + 1;
      const z1 = (ds[k] - decalBias) * 2.0 - 1.0;
      const z2 = (ds[k + 1] - decalBias) * 2.0 - 1.0;
      const z3 = (ds[k2] - decalBias) * 2.0 - 1.0;
      writeFanVertex(o + 0, x0, y0, z0, pIdx);
      writeFanVertex(o + 3, xs[k], ys[k], z1, pIdx);
      writeFanVertex(o + 6, xs[k + 1], ys[k + 1], z2, pIdx);
      writeFanVertex(o + 9, xs[k2], ys[k2], z3, pIdx);
      o += 12;
      vertCount += 4;
    }
  }

  // Slow path for rare horizon/near-plane hulls whose vertices cross [zLo, MAX_DEPTH].
  // Kept out of `emitConvQuad` so V8 TurboFan keeps the 99% fast path tiny and inlineable.
  function emitConvQuadClipped(
    x0l: number, x0r: number, y0: number,
    x1r: number, x1l: number, y1: number,
    pIdx: number,
  ): void {
    const zHi = MAX_DEPTH;
    const zLo = zState[ZS_DECAL];
    const minD = Math.min(polyD[0], polyD[1], polyD[2], polyD[3]);
    const maxD = Math.max(polyD[0], polyD[1], polyD[2], polyD[3]);
    if (maxD <= zLo || minD >= zHi) {
      const z = maxD <= zLo ? -1.0 : (zHi - zLo) * 2.0 - 1.0;
      writeQuadVerts(x0l, x0r, y0, x1r, x1l, y1, z, z, z, z, pIdx);
      return;
    }

    polyX[0] = x0l; polyY[0] = y0;
    polyX[1] = x0r; polyY[1] = y0;
    polyX[2] = x1r; polyY[2] = y1;
    polyX[3] = x1l; polyY[3] = y1;
    if (minD < zLo) {
      const loN = clipPolyByDepth(4, polyX, polyY, polyD, tmpPX, tmpPY, tmpPD, zLo, false);
      emitPolyFanConstZ(loN, tmpPX, tmpPY, -1.0, pIdx);
    }
    if (maxD > zHi) {
      const hiN = clipPolyByDepth(4, polyX, polyY, polyD, tmpPX, tmpPY, tmpPD, zHi, true);
      emitPolyFanConstZ(hiN, tmpPX, tmpPY, Math.max(0.0, zHi - zLo) * 2.0 - 1.0, pIdx);
    }
    let mN = 4;
    let mX = polyX, mY = polyY, mD = polyD;
    if (minD < zLo) {
      mN = clipPolyByDepth(mN, mX, mY, mD, tmpPX, tmpPY, tmpPD, zLo, true);
      mX = tmpPX; mY = tmpPY; mD = tmpPD;
    }
    if (maxD > zHi && mN >= 3) {
      mN = clipPolyByDepth(mN, mX, mY, mD, midPX, midPY, midPD, zHi, false);
      mX = midPX; mY = midPY; mD = midPD;
    }
    emitPolyFanAffineZ(mN, mX, mY, mD, zLo, pIdx);
  }

  // Compact 4-vertex indexed quad writer so TurboFan inlines it cleanly (-33% VBO writes & VS runs).
  function writeQuadVerts(
    x0l: number, x0r: number, y0: number,
    x1r: number, x1l: number, y1: number,
    z0: number, z1: number, z2: number, z3: number,
    pIdx: number,
  ): void {
    const vb = vertBuf;
    const o = vertCount * 3;
    const top = (y0 << 10) | pIdx;
    const bottom = (y1 << 10) | pIdx;
    vb[o + 11] = z3;
    vb[o] = x0l; vb[o + 1] = top; vb[o + 2] = z0;
    vb[o + 3] = x0r; vb[o + 4] = top; vb[o + 5] = z1;
    vb[o + 6] = x1r; vb[o + 7] = bottom; vb[o + 8] = z2;
    vb[o + 9] = x1l; vb[o + 10] = bottom;
    vertCount += 4;
  }

  // Emit a 4-vertex convex screen-space quad/trapezoid with exact N64 affine vertex Z.
  // Split from `writeQuadVerts` and `emitConvQuadClipped` so both hot helpers stay under
  // V8 TurboFan's inlining bytecode limit and inline cleanly into `emitLinearBand`.
  function emitConvQuad(
    x0l: number, x0r: number, y0: number,
    x1r: number, x1l: number, y1: number,
    pIdx: number,
  ): void {
    let z0: number, z1: number, z2: number, z3: number;
    if (!curZAffine) {
      z0 = z1 = z2 = z3 = zState[ZS_CONST];
    } else {
      const zs = zState;
      const dx = zs[ZS_DX];
      const zb0 = zs[ZS_BASE] + y0 * zs[ZS_DY];
      const zb1 = zs[ZS_BASE] + y1 * zs[ZS_DY];
      const d0 = zb0 + x0l * dx;
      const d1 = zb0 + x0r * dx;
      const d2 = zb1 + x1r * dx;
      const d3 = zb1 + x1l * dx;
      const zLo = zs[ZS_DECAL];
      if (Math.min(d0, d1, d2, d3) < zLo || Math.max(d0, d1, d2, d3) > MAX_DEPTH) {
        // Keep fractional depths in unboxed scratch across the slow-path call.
        polyD[0] = d0;
        polyD[1] = d1;
        polyD[2] = d2;
        polyD[3] = d3;
        emitConvQuadClipped(x0l, x0r, y0, x1r, x1l, y1, pIdx);
        return;
      }
      const bias = zs[ZS_BIAS];
      z0 = d0 * 2.0 - bias;
      z1 = d1 * 2.0 - bias;
      z2 = d2 * 2.0 - bias;
      z3 = d3 * 2.0 - bias;
    }
    writeQuadVerts(x0l, x0r, y0, x1r, x1l, y1, z0, z1, z2, z3, pIdx);
  }

  // Cold host-invalidation / deep-rollback coverage helper hoisted out of `queueRectPrimitive`.
  function recordOpaqueRectCoverage(
    ct: ColorTarget,
    cycleMode: number,
    om0: number,
    om1: number,
    pKey: number,
    tile: number,
    ex0: number,
    yTop: number,
    ex1: number,
    yBot: number,
  ): void {
    const hwBl = pKey >>> 4;
    const noZCmp = (pKey & 1) === 0;
    const tlut = (om0 & 0x8000) !== 0;
    let opaqueRect =
      cycleMode === 3 ||
      (cycleMode === 2 && ((om1 & 1) === 0 || tmemActiveIsAllOpaqueAlpha(tile, 0, tlut))) ||
      (cycleMode < 2 && hwBl === 0 && (om1 & 0x1081) === 0);
    if (!opaqueRect && cycleMode < 2 && (om1 & 0x80) === 0 && (om1 & 2) === 0) {
      // Hardware bypasses blending when hwBl===1 (SRC_ALPHA, ONE_MINUS_SRC_ALPHA with fa=0, fb=0)
      // and pixel alpha is provably 255, and cvg_x_alpha / alpha_compare_en are no-ops at alpha=255.
      const fa = cycleMode === 1 ? (om1 >>> 24) & 3 : (om1 >>> 26) & 3;
      const fb = cycleMode === 1 ? (om1 >>> 16) & 3 : (om1 >>> 18) & 3;
      if (hwBl === 0 || (hwBl === 1 && fa === 0 && fb === 0)) {
        if (
          combinerAlphaIsConst255(cycleMode) ||
          (combinerAlphaIsTexel0(cycleMode) && tmemActiveIsAllOpaqueAlpha(tile, 0, tlut))
        ) {
          opaqueRect = true;
        }
      }
    }
    if (opaqueRect && ex1 > ex0) {
      const zCmp = !noZCmp;
      const ry0 = zCmp ? Math.max(yTop, ct.zFarRowLo) : yTop;
      const ry1 = zCmp ? Math.min(yBot, ct.zFarRowHi) : yBot;
      if (ry1 > ry0) markOpaqueRect(ct, ex0, ry0, ex1, ry1);
    }
    if (ct.invalidatedByHost && ex1 > ex0) {
      let fullViewportRect = cycleMode >= 2 || (hwBl === 0 && noZCmp);
      // Games like F-Zero X blit opaque RGBA16 full-screen background strips under
      // 1-cycle XLU_SURF (`SRC_ALPHA, ONE_MINUS_SRC_ALPHA`) with combiner alpha = TEXEL0_ALPHA.
      if (!fullViewportRect && cycleMode === 0 && hwBl === 1 && noZCmp && ((om1 >>> 26) & 3) === 0) {
        if (combinerAlphaIsTexel0(0)) {
          fullViewportRect = true;
        }
      }
      if (fullViewportRect) {
        recordScissorViewportClear(ct, ex0, yTop, ex1, yBot);
      }
    }
  }

  // Cold host-invalidation / deep-rollback coverage helper hoisted out of `queueTriangleFromPacket`
  // so steady-state triangle emission stays compact with minimal stack spills.
  function recordOpaqueTriangleCoverage(
    ct: ColorTarget,
    i32: Int32Array,
    i2: number,
    op: number,
    om1: number,
    triCycle: number,
    pKey: number,
    flip: boolean,
    xh: number,
    xm: number,
    xl: number,
    dxhdy: number,
    dxmdy: number,
    dxldy: number,
    yh: number,
    yl: number,
    yhBase: number,
    yMidSub: number,
    yTop: number,
    yBot: number,
  ): void {
    const hwBl = pKey >>> 4;
    let opaqueTri =
      triCycle === 3 ||
      (triCycle === 2 && (om1 & 1) === 0) ||
      (triCycle < 2 && hwBl === 0 && (om1 & 0x1081) === 0);
    if (!opaqueTri && triCycle < 2 && (om1 & 2) === 0) {
      const fa = triCycle === 1 ? (om1 >>> 24) & 3 : (om1 >>> 26) & 3;
      const fb = triCycle === 1 ? (om1 >>> 16) & 3 : (om1 >>> 18) & 3;
      const blendBypassable = hwBl === 0 || (hwBl === 1 && fa === 0 && fb === 0);
      if (blendBypassable) {
        if ((om1 & 0x80) === 0 && combinerAlphaIsConst255(triCycle)) {
          opaqueTri = true;
        } else if ((op & 4) !== 0 && (om1 & 0x3000) === 0 && combinerAlphaIsShade(triCycle)) {
          // Constant shade alpha === 255 with alpha_cvg_sel=0, cvg_x_alpha=0 bypasses
          // SRC_ALPHA/ONE_MINUS_SRC_ALPHA blending in hardware (pixel.rs:1196).
          const sBase = i2 + 8;
          const a0 = (i32[sBase] << 16) | (i32[sBase + 4] & 0xffff);
          const daDx = (i32[sBase + 2] << 16) | (i32[sBase + 6] & 0xffff);
          const daDe = (i32[sBase + 8] << 16) | (i32[sBase + 12] & 0xffff);
          const daDy = (i32[sBase + 10] << 16) | (i32[sBase + 14] & 0xffff);
          if (daDx === 0 && daDe === 0 && daDy === 0 && a0 >= 0x00ff_0000 && a0 < 0x0180_0000) {
            opaqueTri = true;
          }
        }
      }
    }
    if (!opaqueTri) return;
    ct.hadOpaqueTri = true;
    const rowFull = ct.rowFull;
    const scXMin = curScXMin;
    const scXMax = curScXMax;
    const zCmp = (pKey & 1) !== 0;
    const ty0 = zCmp ? (yTop > ct.zFarRowLo ? yTop : ct.zFarRowLo) : yTop;
    const ty1 = zCmp ? (yBot < ct.zFarRowHi ? yBot : ct.zFarRowHi) : yBot;
    const fieldOdd = (scInterlaceFlags >>> 4) & 1;
    const fieldActive = scInterlaceFlags !== 0;
    let sub = (ty0 << 2) + 2;
    let xMajRaw = xh + (sub - yhBase) * dxhdy;
    const dxh4 = dxhdy << 2;
    for (let y = ty0; y < ty1; y++, sub += 4, xMajRaw += dxh4) {
      if (rowFull[y] !== 0 || sub < yh || sub >= yl || (fieldActive && (y & 1) !== fieldOdd)) continue;
      const xMinRaw = sub < yMidSub ? xm + (sub - yhBase) * dxmdy : xl + (sub - yMidSub) * dxldy;
      if (
        xMajRaw >= 0x400_0000 || xMajRaw < -0x400_0000 ||
        xMinRaw >= 0x400_0000 || xMinRaw < -0x400_0000
      ) {
        continue;
      }
      const leftRaw = flip ? xMajRaw : xMinRaw;
      const rightRaw = flip ? xMinRaw : xMajRaw;
      if (rightRaw <= leftRaw) continue;
      const lxi = (leftRaw + 16383) >> 15;
      const rxi = (rightRaw + 16383) >> 15;
      const lx = lxi > scXMin ? lxi : scXMin;
      const rx = rxi < scXMax ? rxi : scXMax;
      if (rx > lx) markOpaqueSpan(ct, y, lx, rx);
    }
  }

  // Direct-to-primBuf fast path for Fill_Rectangle (non-FILL) and Texture_Rectangle / Flip.
  function queueRectPrimitive(
    xh: number, xl: number, yh: number, yl: number,
    flags: number, tile: number,
    st0: number, st1: number,
    dsDx0: number, dsDx1: number, dsDy0: number, dsDy1: number,
    picture = 0,
  ): void {
    if (!activeColor) return;
    const minLine = Math.max(yh, scYlo) >> 2;
    const maxLine = (Math.min(yl, scYhi) - 1) >> 2;
    if (maxLine < minLine || scXhi <= scXlo) return;

    let ym = yl;
    if (ym < (yh & ~3)) ym = 0x7fff;
    const om0 = regs[R_OM0];
    const om1 = regs[R_OM1];
    const cycleMode = (om0 >>> 20) & 3;
    flags |= scInterlaceFlags | 32 | (cycleMode >= 2 ? 64 : 0);

    const pKey = pipelineKeyDirty ? currentPipelineKey() : cachedPipelineKey;
    if (primCount >= maxPrims || vertCount + 96 > maxVerts) {
      flushDraws(true);
    } else if (curPipelineKey >= 0 && pKey !== curPipelineKey) {
      closeOpenSegment();
      if (segLen >= MAX_SEGS - 1) {
        flushDraws(false);
      }
    }
    curPipelineKey = pKey;

    const usageFlags = usageDirty ? getUsageFlags(cycleMode) : cachedUsageFlags;
    const primProg = picture === 0 ? cachedPrimProgNoPic : PROG_UBER;
    const needsTex = picture === 0 && cachedNeedsTexNoPic;
    let useTileRow = 0;
    if (needsTex) {
      if (curFastTexKey === (cachedTexKeyBase | tile)) {
        useTileRow = curTileSetRow;
      } else if (curTmemRowValidMask === -1 && curTileSetValidMask === 0xff) {
        useTileRow = curTileSetRow;
      } else if (cachedSingleTile && curTmemRowValidMask === -1 && singleTileRow[tile & 7] >= 0) {
        useTileRow = singleTileRow[tile & 7];
      } else {
        useTileRow = resolveSlowTexTileRow(tile, cycleMode, usageFlags, om0, pKey);
      }
    }
    if (primProg > openSegProg) openSegProg = primProg;
    const pIdx = primCount++;
    if (pIdx === 0) beginRun(-1);
    if (pIdx < probeLimit) run.keys[pIdx * KEY_WORDS] = -1; // rectangle replaces any prior triangle
    const o = pIdx * 60;
    const pb = primBuf;
    const hwBlend = (pKey >>> 4) & 7;
    pb[o + 51] = regs[R_COMB1];
    pb[o + 50] = regs[R_COMB0];
    pb[o + 49] = om1;
    pb[o + 48] = om0;
    pb[o + 0] = xh;
    pb[o + 1] = xl;
    pb[o + 2] = xl;
    pb[o + 3] = 0;

    pb[o + 4] = 0;
    pb[o + 5] = 0;
    pb[o + 6] = yh;
    pb[o + 7] = ym;

    pb[o + 8] = yl;
    pb[o + 9] = (flags & 0xff) | ((tile & 0x3f) << 8) | (((needsTex ? curTmemRow : 0) & 0x3ff) << 16);
    pb[o + 10] = useTileRow;
    pb[o + 11] = (usageFlags & 0xff) | (hwBlend << 8) | (picture << 16);

    pb[o + 12] = scXlo;
    pb[o + 13] = scYlo;
    pb[o + 14] = scXhi;
    pb[o + 15] = scYhi;

    if ((usageFlags & 8) !== 0) {
      pb[o + 16] = 0; pb[o + 17] = 0; pb[o + 18] = 0; pb[o + 19] = 0;
      pb[o + 20] = 0; pb[o + 21] = 0; pb[o + 22] = 0; pb[o + 23] = 0;
      pb[o + 24] = 0; pb[o + 25] = 0; pb[o + 26] = 0; pb[o + 27] = 0;
      pb[o + 28] = 0; pb[o + 29] = 0; pb[o + 30] = 0; pb[o + 31] = 0;
    }
    if (cycleMode === 2 || (usageFlags & 7) !== 0) {
      pb[o + 32] = st0; pb[o + 33] = st1; pb[o + 35] = 0;
      pb[o + 36] = dsDx0; pb[o + 37] = dsDx1; pb[o + 39] = 0;
      pb[o + 40] = dsDy0; pb[o + 41] = dsDy1; pb[o + 43] = 0;
      pb[o + 44] = dsDy0; pb[o + 45] = dsDy1; pb[o + 47] = 0;
    }

    if ((usageFlags & 16) !== 0) {
      pb[o + 55] = regs[R_FOG];
      pb[o + 54] = regs[R_ENV];
      pb[o + 53] = regs[R_PRIM_LO];
      pb[o + 52] = regs[R_PRIM_HI];
    }

    if (cycleMode === 3 || (usageFlags & 32) !== 0) {
      pb[o + 59] = regs[R_CONV_HI];
      pb[o + 58] = regs[R_CONV_LO];
      pb[o + 57] = regs[R_FILL];
      pb[o + 56] = regs[R_BLEND];
    }

    if ((usageFlags & 64) !== 0) {
      pb[o + 42] = regs[R_KEY_R_LO];
      pb[o + 38] = regs[R_KEY_GB_LO];
    }
    if ((usageFlags & 128) !== 0) {
      pb[o + 34] = regs[R_RDP_PRIMS];
    }

    // Rects always have constant vertex Z (zero slopes).
    let zConst = 0.0;
    if ((pKey & 3) !== 0) {
      if (!pendingDrawsUsedDepth) {
        pendingDrawsUsedDepth = true;
        pendingDepthTarget = activeDepth;
      }
      const zMode = (om1 >>> 10) & 3;
      const decalBias = zMode === 3 ? 16 * INV_262144 : 0.0;
      const primDepthMode = (om1 & 4) !== 0;
      const zVal = primDepthMode ? ((regs[R_PRIM_DEPTH] >>> 16) & 0x7fff) << 3 : 0;
      const depth = Math.max(0.0, Math.min(MAX_DEPTH, zVal * INV_262144) - decalBias);
      zConst = depth * 2.0 - 1.0;
    }

    const scXMin = curScXMin;
    const scXMax = curScXMax;
    const yTop = Math.max(0, minLine);
    const yBot = Math.min(activeColorH, maxLine + 1);
    const rx0 = cycleMode === 3 ? Math.max(0, xh >> 15) : Math.max(scXMin, (xh >> 15) - 1);
    const rx1 = cycleMode === 3 ? Math.min(activeColorW, (xl >> 15) + 1) : Math.min(scXMax, (xl >> 15) + 2);
    if (rx1 > rx0 && yBot > yTop) {
      writeQuadVerts(rx0, rx1, yTop, rx1, rx0, yBot, zConst, zConst, zConst, zConst, pIdx);
      const ex0 = Math.max(scXMin, xh >> 15);
      const ex1 = Math.min(scXMax, (xl >> 15) + 1);
      // Only opaque non-blended, non-alpha-tested, non-Z-compared rectangles establish
      // pixel coverage; translucent fades or partial strips must not mark stale pixels valid.
      if (yTop < activeColor.minYDrawn) activeColor.minYDrawn = yTop;
      if (
        (cycleMode >= 2 || ((pKey >>> 4) === 0 && (pKey & 1) === 0)) &&
        ex0 <= 16 &&
        activeColor.width - ex1 <= 16 &&
        (yTop <= 16 || (activeColor.viewportClearRows > 0 && yTop <= activeColor.viewportClearRows))
      ) {
        if (yBot > activeColor.viewportClearRows) activeColor.viewportClearRows = yBot;
      }
      if (activeColor.invalidatedByHost || activeColor.needsFullCoverage) {
        recordOpaqueRectCoverage(activeColor, cycleMode, om0, om1, pKey, tile, ex0, yTop, ex1, yBot);
      }
    }
    batchDrawCount++;
  }

  // Direct-to-primBuf triangle fast path (kept out of `executeBatch` so V8 keeps switch dispatch hot).
  function queueTriangleFromPacket(
    i32: Int32Array,
    i2: number,
    op: number,
    w0: number,
    w1: number,
    picture: number,
  ): void {
    const yl = sext14(w0);
    const yh = sext14(w1);
    const minLine = Math.max(yh, scYlo) >> 2;
    const maxLine = (Math.min(yl, scYhi) - 1) >> 2;
    if (maxLine < minLine || scXhi <= scXlo) return;

    if (!curBatchTargetBound) {
      bindTarget(curBatchCBase, curBatchZBase, curBatchHasZ, curBatchFbW, curBatchRows);
      curBatchTargetBound = true;
    }
    if (!activeColor) return;

    const w6 = i32[i2 + 7], w7 = i32[i2 + 6];
    const w4 = i32[i2 + 5], w5 = i32[i2 + 4];
    const w2 = i32[i2 + 3], w3 = i32[i2 + 2];
    const om0 = regs[R_OM0];
    const om1 = regs[R_OM1];
    const triCycle = (om0 >>> 20) & 3;
    const copy = triCycle === 2;
    const triUsage = usageDirty ? getUsageFlags(triCycle) : cachedUsageFlags;
    const flip = (w0 & 0x80_0000) !== 0;
    const signDxhdy = w5 < 0;
    const flags =
      (flip ? 1 : 0) |
      (flip === signDxhdy ? 2 : 0) |
      (copy ? 4 : 0) |
      scInterlaceFlags |
      (triCycle >= 2 ? 64 : 0);
    const tile = (w0 >>> 16) & 63;
    let ym = (w1 << 2) >> 18;
    if (ym < (yh & ~3)) ym = 0x7fff;
    const xl = (w2 << 4) >> 5;
    const xh = (w4 << 4) >> 5;
    const xm = (w6 << 4) >> 5;
    const dxldy = (w3 << 2) >> 5;
    const dxhdy = (w5 << 2) >> 5;
    const dxmdy = (w7 << 2) >> 5;

    const pKey = pipelineKeyDirty ? currentPipelineKey() : cachedPipelineKey;
    if (primCount >= maxPrims || vertCount + 96 > maxVerts) {
      flushDraws(true);
    } else if (curPipelineKey >= 0 && pKey !== curPipelineKey) {
      closeOpenSegment();
      if (segLen >= MAX_SEGS - 1) {
        flushDraws(false);
      }
    }
    curPipelineKey = pKey;
    const primProg = picture === 0 ? cachedPrimProgNoPic : PROG_UBER;
    const needsTex = picture === 0 && cachedNeedsTexNoPic;
    let useTileRow = 0;
    if (needsTex) {
      if (curFastTexKey === (cachedTexKeyBase | tile)) {
        useTileRow = curTileSetRow;
      } else if (curTmemRowValidMask === -1 && curTileSetValidMask === 0xff) {
        useTileRow = curTileSetRow;
      } else if (cachedSingleTile && curTmemRowValidMask === -1 && singleTileRow[tile & 7] >= 0) {
        useTileRow = singleTileRow[tile & 7];
      } else {
        useTileRow = resolveSlowTexTileRow(tile, triCycle, triUsage, om0, pKey);
      }
    }
    if (primProg > openSegProg) openSegProg = primProg;

    const pIdx = primCount++;
    const o = pIdx * 60;
    const pb = primBuf;
    const hwBlend = (pKey >>> 4) & 7;
    // Touch highest primBuf offset first so TurboFan can eliminate intermediate bounds checks.
    pb[o + 51] = regs[R_COMB1];
    pb[o + 50] = regs[R_COMB0];
    pb[o + 49] = om1;
    pb[o + 48] = om0;
    pb[o + 0] = xh;
    pb[o + 1] = xm;
    pb[o + 2] = xl;
    pb[o + 3] = dxhdy;
    pb[o + 4] = dxmdy;
    pb[o + 5] = dxldy;
    pb[o + 6] = yh;
    pb[o + 7] = ym;
    pb[o + 8] = yl;
    pb[o + 9] = (flags & 0xff) | ((tile & 0x3f) << 8) | (((needsTex ? curTmemRow : 0) & 0x3ff) << 16);
    pb[o + 10] = useTileRow;
    pb[o + 11] = (triUsage & 0xff) | (hwBlend << 8) | (picture << 16);
    pb[o + 12] = scXlo;
    pb[o + 13] = scYlo;
    pb[o + 14] = scXhi;
    pb[o + 15] = scYhi;

    let at2 = i2 + 8;
    if ((op & 4) !== 0) {
      if ((triUsage & 8) !== 0) {
        let loW = i32[at2 + 15], hiW = i32[at2 + 11];
        pb[o + 28] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 29] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2 + 10]; loW = i32[at2 + 14];
        pb[o + 30] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 31] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2 + 9]; loW = i32[at2 + 13];
        pb[o + 24] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 25] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2 + 8]; loW = i32[at2 + 12];
        pb[o + 26] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 27] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2 + 3]; loW = i32[at2 + 7];
        pb[o + 20] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 21] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2 + 2]; loW = i32[at2 + 6];
        pb[o + 22] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 23] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2 + 1]; loW = i32[at2 + 5];
        pb[o + 16] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 17] = (hiW << 16) | (loW & 0xffff);
        hiW = i32[at2]; loW = i32[at2 + 4];
        pb[o + 18] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 19] = (hiW << 16) | (loW & 0xffff);
      }
      at2 += 16;
    } else if ((triUsage & 8) !== 0) {
      pb[o + 16] = 0; pb[o + 17] = 0; pb[o + 18] = 0; pb[o + 19] = 0;
      pb[o + 20] = 0; pb[o + 21] = 0; pb[o + 22] = 0; pb[o + 23] = 0;
      pb[o + 24] = 0; pb[o + 25] = 0; pb[o + 26] = 0; pb[o + 27] = 0;
      pb[o + 28] = 0; pb[o + 29] = 0; pb[o + 30] = 0; pb[o + 31] = 0;
    }
    if ((op & 2) !== 0) {
      if (copy || (triUsage & 7) !== 0) {
        let loW = i32[at2 + 15], hiW = i32[at2 + 11];
        pb[o + 44] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 45] = (hiW << 16) | (loW & 0xffff);
        pb[o + 47] = (i32[at2 + 10] & 0xffff_0000) | (i32[at2 + 14] >>> 16);
        hiW = i32[at2 + 9]; loW = i32[at2 + 13];
        pb[o + 40] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 41] = (hiW << 16) | (loW & 0xffff);
        pb[o + 43] = (i32[at2 + 8] & 0xffff_0000) | (i32[at2 + 12] >>> 16);
        hiW = i32[at2 + 3]; loW = i32[at2 + 7];
        pb[o + 36] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 37] = (hiW << 16) | (loW & 0xffff);
        pb[o + 39] = (i32[at2 + 2] & 0xffff_0000) | (i32[at2 + 6] >>> 16);
        hiW = i32[at2 + 1]; loW = i32[at2 + 5];
        pb[o + 32] = (hiW & 0xffff_0000) | (loW >>> 16);
        pb[o + 33] = (hiW << 16) | (loW & 0xffff);
        pb[o + 35] = (i32[at2] & 0xffff_0000) | (i32[at2 + 4] >>> 16);
      }
      at2 += 16;
    } else if (copy || (triUsage & 7) !== 0) {
      pb[o + 32] = 0; pb[o + 33] = 0; pb[o + 35] = 0;
      pb[o + 36] = 0; pb[o + 37] = 0; pb[o + 39] = 0;
      pb[o + 40] = 0; pb[o + 41] = 0; pb[o + 43] = 0;
      pb[o + 44] = 0; pb[o + 45] = 0; pb[o + 47] = 0;
    }

    if ((triUsage & 16) !== 0) {
      pb[o + 55] = regs[R_FOG];
      pb[o + 54] = regs[R_ENV];
      pb[o + 53] = regs[R_PRIM_LO];
      pb[o + 52] = regs[R_PRIM_HI];
    }
    if (triCycle === 3 || (triUsage & 32) !== 0) {
      pb[o + 59] = regs[R_CONV_HI];
      pb[o + 58] = regs[R_CONV_LO];
      pb[o + 57] = regs[R_FILL];
      pb[o + 56] = regs[R_BLEND];
    }
    if ((triUsage & 64) !== 0) {
      pb[o + 42] = regs[R_KEY_R_LO];
      pb[o + 38] = regs[R_KEY_GB_LO];
    }
    if ((triUsage & 128) !== 0) {
      pb[o + 34] = regs[R_RDP_PRIMS];
    }

    const hasDepth = (pKey & 3) !== 0;
    if (hasDepth && !pendingDrawsUsedDepth) {
      pendingDrawsUsedDepth = true;
      pendingDepthTarget = activeDepth;
    }
    const useZ = hasDepth && (op & 1) !== 0;
    let dzDe = 0, dzDy = 0, z0i = 0, dzDx = 0;
    if (useZ) {
      dzDe = i32[at2 + 3];
      dzDy = i32[at2 + 2];
      z0i = i32[at2 + 1];
      dzDx = i32[at2];
    }
    const scXMin = curScXMin;
    const scXMax = curScXMax;
    const yTop = Math.max(0, minLine);
    const yBot = Math.min(activeColorH, maxLine + 1);
    if (pIdx === 0) beginRun(w0);
    let reused = false;
    if (pIdx < probeLimit) {
      // w0 is only a lookup hint. Verify the eight raw edge words, clipped
      // bounds, and all depth inputs. Since writes append in order, matching
      // the start cursor proves no preceding primitive overwrote this range.
      const k = pIdx * KEY_WORDS;
      const key = run.keys;
      const clipX = (scXMin << 16) | scXMax;
      const clipY = (yTop << 16) | yBot;
      const depthMode = hasDepth ? om1 & 0xc04 : -1;
      const primDepth = regs[R_PRIM_DEPTH];
      if (
        pIdx < run.count &&
        ((key[k + 16] ^ vertCount) | (key[k] ^ w0) | (key[k + 1] ^ w1) | (key[k + 2] ^ w2)) === 0 &&
        ((key[k + 3] ^ w3) | (key[k + 4] ^ w4) | (key[k + 5] ^ w5) | (key[k + 6] ^ w6) | (key[k + 7] ^ w7)) === 0 &&
        ((key[k + 8] ^ clipX) | (key[k + 9] ^ clipY) | (key[k + 10] ^ depthMode) | (key[k + 11] ^ primDepth)) === 0 &&
        ((key[k + 12] ^ dzDe) | (key[k + 13] ^ dzDy) | (key[k + 14] ^ z0i) | (key[k + 15] ^ dzDx)) === 0
      ) {
        vertCount = key[k + 17];
        probeLimit = Math.min(maxCachedPrims, pIdx + 33);
        reused = true;
      } else {
        key[k + 16] = vertCount;
        key[k] = w0; key[k + 1] = w1; key[k + 2] = w2; key[k + 3] = w3;
        key[k + 4] = w4; key[k + 5] = w5; key[k + 6] = w6; key[k + 7] = w7;
        key[k + 8] = clipX; key[k + 9] = clipY;
        key[k + 10] = depthMode; key[k + 11] = primDepth;
        key[k + 12] = dzDe; key[k + 13] = dzDy; key[k + 14] = z0i; key[k + 15] = dzDx;
      }
    }
    if (!reused) {
      if (!hasDepth) {
        curZAffine = false;
        zState[ZS_CONST] = 0.0;
      } else {
        const zMode = (om1 >>> 10) & 3;
        let decalBias = 0.0;
        if (zMode === 3) {
          // Match N64 ZMODE_DEC dz tolerance (pixel.rs:1113): hardware rounds dz up and
          // doubles memory_dz for precision < 3, so sloped decals need >128 18-bit Z units.
          const dz18 = Math.abs(dzDx >> 13) + Math.abs(dzDy >> 13);
          const tol18 = Math.min(Math.max(dz18 * 2, 128), 4096);
          decalBias = tol18 * INV_262144;
        }
        const primDepthMode = (om1 & 4) !== 0;
        const z0Unwrapped = z0i < -0x40000000 ? z0i + 4294967296.0 : z0i;
        if (primDepthMode || (dzDx === 0 && dzDe === 0 && dzDy === 0)) {
          const zVal = primDepthMode
            ? ((regs[R_PRIM_DEPTH] >>> 16) & 0x7fff) << 3
            : Math.max(0, Math.min(0x3ffff, Math.floor(z0Unwrapped * INV_8192)));
          const depth = Math.max(0.0, Math.min(MAX_DEPTH, zVal * INV_262144) - decalBias);
          curZAffine = false;
          zState[ZS_CONST] = depth * 2.0 - 1.0;
        } else {
          const doOff = (flags & 2) !== 0;
          const deh = dzDe & ~0x1ff;
          const dyh = dzDy & ~0x1ff;
          const diffZ = doOff ? deh - (deh >> 2) - dyh + (dyh >> 2) : 0;
          const zOrig = z0Unwrapped + diffZ;
          const zRefX = (xh + (doOff ? 3 * dxhdy : 0)) * INV_32768;
          const zRefY = yh >> 2;
          const zDy = dzDe - (dxhdy * INV_8192) * dzDx;
          curZAffine = true;
          zState[ZS_BASE] = (zOrig - zRefX * dzDx - zRefY * zDy) * INV_Z_SCALE;
          zState[ZS_DX] = dzDx * INV_Z_SCALE;
          zState[ZS_DY] = zDy * INV_Z_SCALE;
          zState[ZS_DECAL] = decalBias;
          zState[ZS_BIAS] = decalBias * 2.0 + 1.0;
        }
      }
      emitTriangleGeom(o, pIdx, yTop, yBot);
      if (pIdx < probeLimit) run.keys[pIdx * KEY_WORDS + 17] = vertCount;
    }
    if (yTop < activeColor.minYDrawn) activeColor.minYDrawn = yTop;
    if (activeColor.invalidatedByHost || activeColor.needsFullCoverage) {
      recordOpaqueTriangleCoverage(
        activeColor, i32, i2, op, om1, triCycle, pKey, flip,
        xh, xm, xl, dxhdy, dxmdy, dxldy, yh, yl, yh & ~3, ym, yTop, yBot,
      );
    }
    batchDrawCount++;
  }

  // Hoisted TMEM update helpers so `executeBatch` stays small enough for immediate V8 TurboFan tier-up.
  function applyInitTmem(i32: Int32Array, src32: number): void {
    if (gpuTmemValid && primCount > primBase) {
      flushDraws(true);
    }
    const dst = curTmemI32;
    let changedMask = 0;
    for (let c = 0; c < 32; c++) {
      const base = c << 5;
      let cDiff = 0;
      for (let j = 0; j < 32; j += 4) {
        const k = base + j;
        const s = src32 + k;
        const v0 = i32[s], v1 = i32[s + 1], v2 = i32[s + 2], v3 = i32[s + 3];
        cDiff |= (dst[k] ^ v0) | (dst[k + 1] ^ v1) | (dst[k + 2] ^ v2) | (dst[k + 3] ^ v3);
        dst[k] = v0; dst[k + 1] = v1; dst[k + 2] = v2; dst[k + 3] = v3;
      }
      if (cDiff !== 0) changedMask |= 1 << c;
    }
    if (gpuTmemValid) {
      gpuTmemValid = false;
      curChunkDirty |= changedMask;
      curTmemRow = -1;
      curTmemRowValidMask = 0;
      curTmemRowIsCpu = false;
      curTmemRowPatched = false;
      curTmemRowFullFailed = false;
      curFastTexKey = -1;
    } else if (changedMask !== 0) {
      curChunkDirty |= changedMask;
      curTmemRowValidMask &= ~changedMask;
      curTmemRowPatched = true;
      if ((curTmemOkMask & changedMask) !== 0) {
        curFastTexKey = -1;
      }
    }
  }

  // Multi-chunk aligned patch helper (c1 - c0 >= 3): tracks per-chunk diffs so unchanged 128-byte
  // chunks inside a large LoadTile/LoadBlock/LoadTLUT remain clean and skip re-interning.
  function applyLargeTmemPatch(i32: Int32Array, src32: number, start: number, count: number, c0: number, c1: number): number {
    const pairs = count >>> 1;
    const dst32 = start >>> 1;
    const dst = curTmemI32;
    const end32 = dst32 + pairs;
    let d = dst32;
    let s = src32;
    let changedMask = 0;
    for (let c = c0; c <= c1; c++) {
      const chunkEnd = (c + 1) << 5;
      const lim = end32 < chunkEnd ? end32 : chunkEnd;
      let cDiff = 0;
      const lim4 = d + ((lim - d) & ~3);
      for (; d < lim4; d += 4, s += 4) {
        const v0 = i32[s], v1 = i32[s + 1], v2 = i32[s + 2], v3 = i32[s + 3];
        cDiff |= (dst[d] ^ v0) | (dst[d + 1] ^ v1) | (dst[d + 2] ^ v2) | (dst[d + 3] ^ v3);
        dst[d] = v0; dst[d + 1] = v1; dst[d + 2] = v2; dst[d + 3] = v3;
      }
      for (; d < lim; d++, s++) {
        const v = i32[s];
        cDiff |= dst[d] ^ v;
        dst[d] = v;
      }
      if (c === c1 && (count & 1) !== 0) {
        const last = start + count - 1;
        const v = i32[src32 + pairs] & 0xffff;
        cDiff |= curTmem[last] ^ v;
        curTmem[last] = v;
      }
      if (cDiff !== 0) changedMask |= 1 << c;
    }
    return changedMask;
  }

  function applyTmemPatch(i32: Int32Array, src32: number, start: number, count: number): void {
    const c0 = start >>> 6;
    const c1 = (start + count - 1) >>> 6;
    let changedMask = 0;
    if ((start & 1) === 0) {
      if (c1 - c0 <= 2) {
        const pairs = count >>> 1;
        const dst32 = start >>> 1;
        const dst = curTmemI32;
        let diff = 0;
        let k = 0;
        const pairs4 = pairs & ~3;
        for (; k < pairs4; k += 4) {
          const s = src32 + k;
          const d = dst32 + k;
          const v0 = i32[s], v1 = i32[s + 1], v2 = i32[s + 2], v3 = i32[s + 3];
          diff |= (dst[d] ^ v0) | (dst[d + 1] ^ v1) | (dst[d + 2] ^ v2) | (dst[d + 3] ^ v3);
          dst[d] = v0; dst[d + 1] = v1; dst[d + 2] = v2; dst[d + 3] = v3;
        }
        for (; k < pairs; k++) {
          const v = i32[src32 + k];
          diff |= dst[dst32 + k] ^ v;
          dst[dst32 + k] = v;
        }
        if ((count & 1) !== 0) {
          const last = start + count - 1;
          const v = i32[src32 + pairs] & 0xffff;
          diff |= curTmem[last] ^ v;
          curTmem[last] = v;
        }
        if (diff !== 0) {
          const hi = c1 >= 31 ? -1 : (2 << c1) - 1;
          changedMask = hi & ~((1 << c0) - 1);
        }
      } else {
        changedMask = applyLargeTmemPatch(i32, src32, start, count, c0, c1);
      }
    } else {
      const pairs = count >>> 1;
      let dstU16 = start;
      let diff = 0;
      for (let k = 0; k < pairs; k++) {
        const w = i32[src32 + k];
        const lo = w & 0xffff;
        const hi = (w >>> 16) & 0xffff;
        diff |= (curTmem[dstU16] ^ lo) | (curTmem[dstU16 + 1] ^ hi);
        curTmem[dstU16] = lo;
        curTmem[dstU16 + 1] = hi;
        dstU16 += 2;
      }
      if ((count & 1) !== 0) {
        const v = i32[src32 + pairs] & 0xffff;
        diff |= curTmem[dstU16] ^ v;
        curTmem[dstU16] = v;
      }
      if (diff !== 0) {
        const hi = c1 >= 31 ? -1 : (2 << c1) - 1;
        changedMask = hi & ~((1 << c0) - 1);
      }
    }
    if (gpuTmemValid) {
      bindTex3(liveTmemTex);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, start, 0, count, 1, gl.RED_INTEGER, gl.UNSIGNED_SHORT, curTmem, start);
      bindTex3(null);
      if (changedMask !== 0) curChunkDirty |= changedMask;
      curTmemRowValidMask = 0;
      curFastTexKey = -1;
    } else if (changedMask !== 0) {
      curChunkDirty |= changedMask;
      curTmemRowValidMask &= ~changedMask;
      curTmemRowPatched = true;
      if ((curTmemOkMask & changedMask) !== 0) {
        curFastTexKey = -1;
      }
    }
  }

  function executeBatch(
    packetBytes: Uint8Array,
    cBase: number,
    zBase: number,
    hasZ: boolean,
    fbW: number,
    batchRows: number,
    pictureSlots?: ReadonlyMap<number, number>,
  ): void {
    const slots = scale === 2 ? pictureSlots : undefined; // Live Portraits only at 2x
    const totalWords = packetBytes.byteLength >>> 3;
    if (totalWords === 0) return;
    if ((packetBytes.byteOffset & 3) !== 0) {
      throw new RangeError(`WebGL2 RDP packet byteOffset (${packetBytes.byteOffset}) must be a multiple of 4`);
    }
    frameSeq++;
    stats.batches++;

    let i32: Int32Array;
    let base32: number;
    const buf = packetBytes.buffer;
    if ((buf.byteLength & 3) === 0) {
      let cached = pktI32Cache.get(buf);
      if (!cached) {
        cached = new Int32Array(buf);
        pktI32Cache.set(buf, cached);
      }
      i32 = cached;
      base32 = packetBytes.byteOffset >>> 2;
    } else {
      i32 = new Int32Array(buf, packetBytes.byteOffset, totalWords * 2);
      base32 = 0;
    }

    // Check if this batch targets a known Z-buffer for FillRect clear (cBase == zBase or in knownZBases)
    const targetIsKnownZ = !hasZ && (knownZBases.has(cBase) || cBase === regs[R_MASK_IMAGE]);
    curBatchCBase = cBase;
    curBatchZBase = zBase;
    curBatchHasZ = hasZ;
    curBatchFbW = fbW;
    curBatchRows = batchRows;
    curBatchTargetBound = false;

    let i = 0;
    while (i < totalWords) {
      const i2 = base32 + (i << 1);
      const lo = i32[i2];
      const hi = i32[i2 + 1];
      const tag = hi >>> 30;
      if (tag !== PKT_RAW) {
        if (tag === PKT_INIT_STATE) {
          const includeTmem = (lo & 1) !== 0;
          const pktWords = 1 + INIT_REG_WORDS + (includeTmem ? TMEM_PACKED_WORDS : 0);
          if (i + pktWords > totalWords) break;
          const b2 = i2 + 2;
          // Touch highest register word first so V8 TurboFan eliminates intermediate bounds checks.
          regs[R_RDP_PRIMS] = i32[b2 + 56];
          const newOm1 = i32[b2], newOm0 = i32[b2 + 1];
          const newComb1 = i32[b2 + 2], newComb0 = i32[b2 + 3];
          if (regs[R_OM1] !== newOm1 || regs[R_OM0] !== newOm0) {
            regs[R_OM1] = newOm1;
            regs[R_OM0] = newOm0;
            usageDirty = true;
            pipelineKeyDirty = true;
          }
          if (regs[R_COMB1] !== newComb1 || regs[R_COMB0] !== newComb0) {
            regs[R_COMB1] = newComb1;
            regs[R_COMB0] = newComb0;
            usageDirty = true;
          }
          updateScissor(i32[b2 + 5], i32[b2 + 4]);
          regs[R_PRIM_LO] = i32[b2 + 6]; regs[R_PRIM_HI] = i32[b2 + 7];
          regs[R_FOG] = i32[b2 + 8]; regs[R_ENV] = i32[b2 + 9];
          regs[R_FILL] = i32[b2 + 10]; regs[R_BLEND] = i32[b2 + 11];
          regs[R_MASK_IMAGE] = i32[b2 + 12]; regs[R_PRIM_DEPTH] = i32[b2 + 13];
          regs[R_CONV_LO] = i32[b2 + 14]; regs[R_CONV_HI] = i32[b2 + 15];
          regs[R_KEY_GB_LO] = i32[b2 + 16]; regs[R_KEY_GB_HI] = i32[b2 + 17];
          regs[R_KEY_R_LO] = i32[b2 + 18]; regs[R_KEY_R_HI] = i32[b2 + 19];
          // b+10 = tex_image
          regs[R_COLOR_IMG_LO] = i32[b2 + 22]; regs[R_COLOR_IMG_HI] = i32[b2 + 23];
          if (!tilesInitDone) {
            for (let t = 0; t < 8; t++) {
              const tb = b2 + 24 + (t << 1);
              const sb = b2 + 40 + (t << 1);
              const rb = t << 2;
              tileRawI32[rb] = i32[tb];
              tileRawI32[rb + 1] = i32[tb + 1];
              tileRawI32[rb + 2] = i32[sb];
              tileRawI32[rb + 3] = i32[sb + 1];
            }
            tilesDirtyMask = 0xff;
            tilesMetaDirtyMask = 0xff;
            curTileSetValidMask = 0;
            singleTileRow.fill(-1);
            curFastTexKey = -1;
            tilesInitDone = true;
          } else {
            for (let t = 0; t < 8; t++) {
              const tb = b2 + 24 + (t << 1);
              const sb = b2 + 40 + (t << 1);
              const tLo = i32[tb];
              const tHi = i32[tb + 1];
              const szLo = i32[sb];
              const szHi = i32[sb + 1];
              const rb = t << 2;
              if (tileRawI32[rb] !== tLo || tileRawI32[rb + 1] !== tHi || tileRawI32[rb + 2] !== szLo || tileRawI32[rb + 3] !== szHi) {
                tileRawI32[rb] = tLo;
                tileRawI32[rb + 1] = tHi;
                tileRawI32[rb + 2] = szLo;
                tileRawI32[rb + 3] = szHi;
                const bit = 1 << t;
                tilesDirtyMask |= bit;
                tilesMetaDirtyMask |= bit;
                curTileSetValidMask &= ~bit;
                singleTileRow[t] = -1;
                if ((curFastTexNeed & bit) !== 0) curFastTexKey = -1;
              }
            }
          }
          if (includeTmem) {
            applyInitTmem(i32, b2 + (INIT_REG_WORDS << 1));
          }
          i += pktWords;
          continue;
        }
        if (tag === PKT_TMEM_PATCH) {
          const tile = (hi >>> 24) & 7;
          const start = (lo >>> 16) & 0xfff;
          const count = lo & 0xfff;
          const dataWords = (count + 3) >>> 2;
          if (i + 2 + dataWords > totalWords || (count > 0 && start + count > 2048)) break;
          const szLo = i32[i2 + 2];
          const szHi = i32[i2 + 3];
          const rb = tile << 2;
          if (tileRawI32[rb + 2] !== szLo || tileRawI32[rb + 3] !== szHi) {
            tileRawI32[rb + 2] = szLo;
            tileRawI32[rb + 3] = szHi;
            const bit = 1 << tile;
            tilesDirtyMask |= bit;
            tilesMetaDirtyMask |= bit;
            curTileSetValidMask &= ~bit;
            singleTileRow[tile] = -1;
            if ((curFastTexNeed & bit) !== 0) curFastTexKey = -1;
          }
          if (count > 0) {
            applyTmemPatch(i32, i2 + 4, start, count);
          }
          i += 2 + dataWords;
          continue;
        }
        if (tag === PKT_FB_TO_TMEM) {
          if (i + FB_TO_TMEM_WORDS > totalWords) break;
          const isBlock = (hi >>> 29) & 1;
          const tile = (hi >>> 24) & 7;
          const srcFbBase = hi & 0x00ff_ffff;
          const vramAddr = lo & 0x00ff_ffff;
          const szLo = i32[i2 + 2];
          const szHi = i32[i2 + 3];
          const rb = tile << 2;
          if (tileRawI32[rb + 2] !== szLo || tileRawI32[rb + 3] !== szHi) {
            tileRawI32[rb + 2] = szLo;
            tileRawI32[rb + 3] = szHi;
            const bit = 1 << tile;
            tilesDirtyMask |= bit;
            tilesMetaDirtyMask |= bit;
            curTileSetValidMask &= ~bit;
            singleTileRow[tile] = -1;
            if ((curFastTexNeed & bit) !== 0) curFastTexKey = -1;
          }
          const w2Lo = i32[i2 + 4];
          const w2Hi = i32[i2 + 5];
          const srcFbW = (w2Hi >>> 16) & 0x7ff;
          const tiWidth = w2Hi & 0x7ff;
          const tmemOff = (w2Lo >>> 16) & 0x7ff;
          const tmemStride = w2Lo & 0xfff;
          const w3Lo = i32[i2 + 6];
          const w3Hi = i32[i2 + 7];
          const width = (w3Hi >>> 16) & 0xfff;
          const height = w3Hi & 0xfff;
          const dxt = w3Lo;

          // Flush queued draws ONLY when PKT_FB_TO_TMEM reads from `activeColor` (or an
          // overlapping RDRAM span, e.g. same-target R2T). Reading a separate closed target
          // (e.g. Majora's Mask 100-strip lens/motion-blur copy) has zero dependency on staged
          // draws and coalesces all strips into one ring slot & draw call!
          if (primCount > primBase && activeColor !== null) {
            const acStart = activeColor.cBase;
            const acEnd = acStart + activeColor.width * activeColor.height * 2;
            const srcEnd = srcFbBase + Math.max(srcFbW, 1) * Math.max(height, 1) * 2;
            const vramEnd = vramAddr + Math.max(tiWidth, width, 1) * Math.max(height, 1) * 2;
            if (
              srcFbBase === acStart ||
              (srcFbBase < acEnd && srcEnd > acStart) ||
              (vramAddr < acEnd && vramEnd > acStart)
            ) {
              flushDraws(true);
            }
          }
          let srcTarget = findColorTarget(srcFbBase, srcFbW);
          if (!srcTarget || !srcTarget.valid) {
            srcTarget = undefined;
            for (let k = 0; k < colorTargetList.length; k++) {
              const ct = colorTargetList[k];
              if (ct.valid && ct.cBase === srcFbBase) {
                srcTarget = ct;
                break;
              }
            }
          }
          if (srcTarget && srcTarget.valid && srcFbW > 0 && width > 0 && height > 0) {
            if (!gpuTmemValid) {
              bindTex3(liveTmemTex);
              gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 2048, 1, gl.RED_INTEGER, gl.UNSIGNED_SHORT, curTmem, 0);
              bindTex3(null);
              gpuTmemValid = true;
            }
            const srcScale = srcTarget.physW >= srcTarget.width * 2 ? 2 : 1;
            const basePix = (vramAddr - srcFbBase) >> 1;
            setFbo(liveTmemFbo);
            setViewport(2048, 1);
            setScissor(false);
            setDepth(false, glDepthFn, false);
            setBlend(0);
            setProgram(fbToTmemProg);
            bindTex3(srcTarget.tex);
            gl.uniform4i(uF2tP0, srcScale, srcTarget.physW, srcTarget.physH, srcFbW);
            gl.uniform4i(uF2tP1, basePix, tiWidth, tmemOff, tmemStride);
            gl.uniform4i(uF2tP2, width, height, isBlock, dxt);
            setVao(emptyVao);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            bindTex3(null);
            setFbo(curBatchTargetBound && activeColor ? activeColor.activeFbo : null);
            if (curBatchTargetBound && activeColor) setViewport(activeColor.physW, activeColor.physH);
            curTmemRowValidMask = 0;
            curTmemRow = -1;
            curFastTexKey = -1;
          }
          i += FB_TO_TMEM_WORDS;
          continue;
        }
        break;
      }

      const op = hi >>> 24;
      const need = COMMAND_WORDS[op];
      if (i + need > totalWords) break;

      switch (op) {
        case 0x2a: regs[R_KEY_GB_LO] = lo; regs[R_KEY_GB_HI] = hi; break;
        case 0x2b: regs[R_KEY_R_LO] = lo; regs[R_KEY_R_HI] = hi; break;
        case 0x2c: regs[R_CONV_LO] = lo; regs[R_CONV_HI] = hi; break;
        case 0x2d: updateScissor(hi, lo); break;
        case 0x2e: regs[R_PRIM_DEPTH] = lo; break;
        case 0x2f:
          if (regs[R_OM1] !== lo || regs[R_OM0] !== hi) {
            regs[R_OM1] = lo; regs[R_OM0] = hi; usageDirty = true; pipelineKeyDirty = true;
          }
          break;
        case 0x32: {
          // Set_Tile_Size: pack identical to sizes_of(w0, w1)
          const tile = (lo >>> 24) & 7;
          const slo = (hi >>> 12) & 0xfff;
          const tlo = hi & 0xfff;
          const shi = (lo >>> 12) & 0xfff;
          const thi = lo & 0xfff;
          const szLo = (slo | (shi << 12) | ((tlo & 0xff) << 24)) | 0;
          const szHi = ((tlo >>> 8) | (thi << 4)) | 0;
          const rb = tile << 2;
          if (tileRawI32[rb + 2] !== szLo || tileRawI32[rb + 3] !== szHi) {
            tileRawI32[rb + 2] = szLo;
            tileRawI32[rb + 3] = szHi;
            const bit = 1 << tile;
            tilesDirtyMask |= bit;
            tilesMetaDirtyMask |= bit;
            curTileSetValidMask &= ~bit;
            singleTileRow[tile] = -1;
            if ((curFastTexNeed & bit) !== 0) curFastTexKey = -1;
          }
          break;
        }
        case 0x35: {
          const tile = (lo >>> 24) & 7;
          const rb = tile << 2;
          if (tileRawI32[rb] !== lo || tileRawI32[rb + 1] !== hi) {
            tileRawI32[rb] = lo;
            tileRawI32[rb + 1] = hi;
            const bit = 1 << tile;
            tilesDirtyMask |= bit;
            tilesMetaDirtyMask |= bit;
            curTileSetValidMask &= ~bit;
            singleTileRow[tile] = -1;
            if ((curFastTexNeed & bit) !== 0) curFastTexKey = -1;
          }
          break;
        }
        case 0x37: regs[R_FILL] = lo; break;
        case 0x38: regs[R_FOG] = lo; break;
        case 0x39: regs[R_BLEND] = lo; break;
        case 0x3a: regs[R_PRIM_LO] = lo; regs[R_PRIM_HI] = hi; break;
        case 0x3b: regs[R_ENV] = lo; break;
        case 0x3c:
          if (regs[R_COMB1] !== lo || regs[R_COMB0] !== hi) {
            regs[R_COMB1] = lo; regs[R_COMB0] = hi; usageDirty = true;
          }
          break;
        case 0x3e: regs[R_MASK_IMAGE] = lo & 0x00ff_ffff; break;
        case 0x3f: regs[R_COLOR_IMG_LO] = lo; regs[R_COLOR_IMG_HI] = hi; break;
        case 0x36: {
          // Fill_Rectangle
          const cycle = (regs[R_OM0] >>> 20) & 3;
          const xl = (hi >>> 12) & 0xfff;
          const yl = (hi & 0xfff) | (cycle >= 2 ? 3 : 0);
          const xh = (lo >>> 12) & 0xfff;
          const yh = lo & 0xfff;
          if (cycle === 3) {
            const x0 = Math.max(xh, scXlo) >> 2;
            const x1 = Math.min(fbW - 1, Math.min(xl, scXhi) >> 2);
            const y0 = Math.max(yh, scYlo) >> 2;
            const y1 = (Math.min(yl, scYhi) - 1) >> 2;
            // Match SW RDP `span()` (`all_over` / `all_under` / `inv` in `raster.rs:905-915`):
            // reject FillRects wholly at or past `scXhi`, before `scXlo`, or inverted (`xh > xl`).
            if (xh < scXhi && xl >= scXlo && xh <= xl && x1 >= x0 && y1 >= y0) {
              const maskImage = regs[R_MASK_IMAGE];
              const fill = regs[R_FILL];
              const rowBytes = fbW * 2;
              const rowShift =
                maskImage > 0 && cBase > maskImage && (cBase - maskImage) % rowBytes === 0
                  ? (cBase - maskImage) / rowBytes
                  : -1;
              const z16Fill = (fill >>> 16) & 0xffff;
              const looksLikeZFill = z16Fill === 0xfffc || z16Fill === 0xffff;
              const aliasesMask =
                !hasZ &&
                !knownColorBases.has(cBase) &&
                rowShift > 0 &&
                rowShift < 200 &&
                y0 + rowShift < Math.max(batchRows, 240) &&
                (findDepthTarget(maskImage, fbW) !== undefined || looksLikeZFill);
              const isZFill = targetIsKnownZ || cBase === maskImage || aliasesMask;
              if (isZFill) {
                if (primCount > primBase && pendingDrawsUsedDepth) {
                  flushDraws(false);
                }
                const boundZ = activeColor?.lastDt;
                if (!hasZ && boundZ && boundZ.zBase === cBase && boundZ.width === fbW &&
                    x0 === 0 && y0 === 0 && x1 >= fbW - 1 && y1 >= boundZ.height - 1) {
                  discardBoundDepth();
                }
                knownZBases.add(cBase);
                const seq = ++zClearSeq;
                // Ensure the primary depth target exists and defer the actual gl.clear(DEPTH)
                // to `bindTarget` when a depth target is bound (avoiding eager multi-RBO FBO
                // attachment thrashing on split-screen offset Z-buffers).
                getDepthTarget(cBase, fbW, Math.max(batchRows, y1 + 1));
                let write = 0;
                for (let k = 0; k < pzcLen; k++) {
                  if (
                    pzcBase[k] === cBase &&
                    pzcFbW[k] === fbW &&
                    pzcX0[k] >= x0 &&
                    pzcX1[k] <= x1 &&
                    pzcY0[k] >= y0 &&
                    pzcY1[k] <= y1
                  ) {
                    continue;
                  }
                  if (write !== k) {
                    pzcSeq[write] = pzcSeq[k];
                    pzcBase[write] = pzcBase[k];
                    pzcFill[write] = pzcFill[k];
                    pzcX0[write] = pzcX0[k];
                    pzcY0[write] = pzcY0[k];
                    pzcX1[write] = pzcX1[k];
                    pzcY1[write] = pzcY1[k];
                    pzcFbW[write] = pzcFbW[k];
                  }
                  write++;
                }
                pzcSeq[write] = seq;
                pzcBase[write] = cBase;
                pzcFill[write] = fill;
                pzcX0[write] = x0;
                pzcY0[write] = y0;
                pzcX1[write] = x1;
                pzcY1[write] = y1;
                pzcFbW[write] = fbW;
                pzcLen = write + 1;
                if (pzcLen > 32) {
                  const oSeq = pzcSeq[0];
                  const oBase = pzcBase[0];
                  const oFill = pzcFill[0];
                  const oX0 = pzcX0[0];
                  const oY0 = pzcY0[0];
                  const oX1 = pzcX1[0];
                  const oY1 = pzcY1[0];
                  const oFbW = pzcFbW[0];
                  pzcLen--;
                  for (let k = 0; k < pzcLen; k++) {
                    pzcSeq[k] = pzcSeq[k + 1];
                    pzcBase[k] = pzcBase[k + 1];
                    pzcFill[k] = pzcFill[k + 1];
                    pzcX0[k] = pzcX0[k + 1];
                    pzcY0[k] = pzcY0[k + 1];
                    pzcX1[k] = pzcX1[k + 1];
                    pzcY1[k] = pzcY1[k + 1];
                    pzcFbW[k] = pzcFbW[k + 1];
                  }
                  for (let d = 0; d < depthTargetList.length; d++) {
                    const dt = depthTargetList[d];
                    if (dt.width !== oFbW || dt.lastClearSeq >= oSeq) continue;
                    let hostCt: ColorTarget | null =
                      activeColor &&
                      activeColor.width === oFbW &&
                      activeColor.height === dt.height &&
                      activeColor.physW === dt.physW &&
                      activeColor.physH === dt.physH
                        ? activeColor
                        : null;
                    if (!hostCt) {
                      for (let c = 0; c < colorTargetList.length; c++) {
                        const ct = colorTargetList[c];
                        if (
                          ct.width === oFbW &&
                          ct.height === dt.height &&
                          ct.physW === dt.physW &&
                          ct.physH === dt.physH
                        ) {
                          hostCt = ct;
                          break;
                        }
                      }
                    }
                    if (hostCt) {
                      if (primCount > primBase && activeColor === hostCt) flushDraws(false);
                      if (!dt.initialized) {
                        setFbo(getOrCreateZFbo(hostCt, dt));
                        setScissor(false);
                        if (!glDepthWrite) { gl.depthMask(true); glDepthWrite = true; }
                        setClearDepth(1.0);
                        gl.clear(gl.DEPTH_BUFFER_BIT);
                        stats.clears = (stats.clears ?? 0) + 1;
                        dt.initialized = true;
                      }
                      applyAliasedZClear(hostCt, dt, oBase, oFill, oX0, oY0, oX1, oY1);
                      dt.lastClearSeq = oSeq;
                    }
                  }
                }
              } else {
                const rectW = x1 - x0 + 1;
                const rectH = y1 - y0 + 1;
                const splitFill = ((fill >>> 16) & 0xffff) !== (fill & 0xffff);
                const batchAsQuad =
                  scInterlaceFlags !== 0 ||
                  splitFill ||
                  rectW <= 16 ||
                  rectH <= 16 ||
                  (primCount > primBase && rectW * rectH < 8192);
                if (batchAsQuad) {
                  if (!curBatchTargetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); curBatchTargetBound = true; }
                  queueRectPrimitive(x0 << 15, x1 << 15, y0 << 2, (y1 + 1) << 2, 1, 0, 0, 0, 0, 0, 0, 0);
                } else {
                  if (primCount > primBase) flushDraws(false);
                  if (!curBatchTargetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); curBatchTargetBound = true; }
                  if (activeColor) clearColorRect(activeColor, fill, x0, y0, x1, y1);
                }
              }
            }
          } else {
            if (!curBatchTargetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); curBatchTargetBound = true; }
            queueRectPrimitive(xh << 13, xl << 13, yh, yl, 1, 0, 0, 0, 0, 0, 0, 0);
          }
          regs[R_RDP_PRIMS] = (regs[R_RDP_PRIMS] + 1) | 0;
          break;
        }
        case 0x24:
        case 0x25: {
          // Texture_Rectangle / Texture_Rectangle_Flip
          if (!curBatchTargetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); curBatchTargetBound = true; }
          const cycle = (regs[R_OM0] >>> 20) & 3;
          const xl = (hi >>> 12) & 0xfff;
          const yl = (hi & 0xfff) | (cycle >= 2 ? 3 : 0);
          const xh = (lo >>> 12) & 0xfff;
          const yh = lo & 0xfff;
          const tile = (lo >>> 24) & 7;
          const flags = 1 | (cycle === 2 ? 4 : 0);
          const w3 = i32[i2 + 2];
          const w2 = i32[i2 + 3];
          const stS = (w2 >>> 16) & 0xffff;
          const stT = w2 & 0xffff;
          const dsdx = sext16(w3 >>> 16);
          const dtdy = sext16(w3);
          const pic = slots ? (slots.get(i) ?? 0) : 0;
          if (op === 0x25) {
            queueRectPrimitive(
              xh << 13, xl << 13, yh, yl, flags, tile,
              stS << 16, stT << 16, 0, dtdy << 11, dsdx << 11, 0,
              pic,
            );
          } else {
            queueRectPrimitive(
              xh << 13, xl << 13, yh, yl, flags, tile,
              stS << 16, stT << 16, dsdx << 11, 0, 0, dtdy << 11,
              pic,
            );
          }
          regs[R_RDP_PRIMS] = (regs[R_RDP_PRIMS] + 1) | 0;
          break;
        }
        case 0x08: case 0x09: case 0x0a: case 0x0b:
        case 0x0c: case 0x0d: case 0x0e: case 0x0f: {
          queueTriangleFromPacket(i32, i2, op, hi, lo, slots ? (slots.get(i) ?? 0) : 0);
          regs[R_RDP_PRIMS] = (regs[R_RDP_PRIMS] + 1) | 0;
          break;
        }
        default:
          break;
      }
      i += need;
    }
    if (batchDrawCount !== 0) {
      stats.draws += batchDrawCount;
      batchDrawCount = 0;
    }
    // Keep staging into the current ring slot across adjacent same-target batches; flushed on
    // target/depth/clear/R2T/invalidate/tier/present barriers or staging capacity overflow.
  }

  function invalidateSurface(cBase: number, _zBase: number, _hasZ: boolean): void {
    if (primCount > primBase) {
      flushDraws(false);
    }
    stats.readbacks++;
    for (let i = 0; i < colorTargetList.length; i++) {
      const ct = colorTargetList[i];
      if (ct.cBase === cBase) {
        resetTargetCoverage(ct, true);
      }
    }
  }

  function invalidateAll(): void {
    discardBoundDepth();
    resetStagingCursors();
    if (chunkNextId > (MAX_TMEM_CHUNKS >>> 1)) {
      chunkNextId = 1;
      if (++chunkCacheGen === 0) {
        chunkCacheGen = 1;
        chunkHash.fill(0);
      }
      curChunkDirty = -1;
    }
    if (tileDescNextId > (MAX_TILE_DESCS >>> 1)) {
      tileDescNextId = 1;
      if (++tileDescGen === 0) {
        tileDescGen = 1;
        tileDescHash.fill(0);
      }
      tilesMetaDirtyMask = 0xff;
    }
    activeColor = null;
    activeDepth = null;
    pipelineKeyDirty = true;
    for (let i = 0; i < colorTargetList.length; i++) {
      resetTargetCoverage(colorTargetList[i], false);
    }
    for (let i = 0; i < depthTargetList.length; i++) {
      const dt = depthTargetList[i];
      dt.initialized = false;
      dt.lastClearSeq = 0;
    }
    pzcLen = 0;
    gpuTmemValid = false;
  }

  function presentFboIfFresh(vi: ViMeta): boolean {
    if (primCount > primBase) {
      flushDraws(false);
    }
    const kind = vi.ctrl & 3;
    const hStart = (vi.hVideo >>> 16) & 0x3ff;
    const hEnd = vi.hVideo & 0x3ff;
    const vStart = (vi.vVideo >>> 16) & 0x3ff;
    const vEnd = vi.vVideo & 0x3ff;
    const xStep = vi.xScale & 0xfff;
    const yStep = vi.yScale & 0xfff;
    // Blank VI frames (`osViBlack(TRUE)`, disabled VI, empty window, or zero scale) always
    // output opaque black without reading RDRAM (`cpu/src/vi.rs::scan_flexible`); clear the
    // canvas directly on the GPU instead of falling back to SW scanout + RGBA upload.
    if (kind === 0 || kind === 1 || vi.width === 0 || hStart >= hEnd || vStart >= vEnd || xStep === 0 || yStep === 0) {
      setFbo(null);
      setViewport(canvas.width, canvas.height);
      setDepth(false, glDepthFn, glDepthWrite);
      setBlend(0);
      setScissor(false);
      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      stats.clears = (stats.clears ?? 0) + 1;
      stats.fboPresents++;
      return true;
    }
    if (kind !== 2) return false; // Only RGBA5551 FBOs (RGBA8888 uses SW scanout)

    // Match VI origin to the closest GPU FBO (including invalidated targets so an invalidated
    // fb1 never falls through to an earlier overlapping fb0's unused rows at rowOffset >= 216!).
    let matched: ColorTarget | null = null;
    let bestDelta = Infinity;
    let rowOffset = 0;
    let colOffset = 0;
    // An interlaced hi-res frame (640x480) is scanned one field at a time: the VI width is twice
    // the frame buffer's, so each field steps over the other one's rows. Consider that only when
    // no target has the VI's own width, so a leftover low-res one never shadows the real frame.
    const interlaced = (vi.ctrl & 0x40) !== 0;
    let matchedExact = false;
    for (let i = 0; i < colorTargetList.length; i++) {
      const ct = colorTargetList[i];
      const exact = ct.width === vi.width;
      if (!exact && !(interlaced && ct.width * 2 === vi.width)) continue;
      const delta = vi.origin - ct.cBase;
      const rowBytes = ct.width * 2;
      if (delta >= 0 && delta < rowBytes * ct.height && (delta & 1) === 0 && (exact === matchedExact ? delta < bestDelta : exact)) {
        bestDelta = delta;
        matched = ct;
        matchedExact = exact;
        const pxDelta = delta >>> 1;
        rowOffset = Math.floor(pxDelta / ct.width);
        colOffset = pxDelta - rowOffset * ct.width;
      }
    }
    if (!matched || !matched.valid) return false;

    const outW = Math.min(640, Math.max(1, hEnd - hStart));
    const outH = Math.min(480, Math.max(1, (vEnd - vStart) >> 1));
    const xStart = (vi.xScale >>> 16) & 0xfff;
    const yStart = (vi.yScale >>> 16) & 0xfff;
    const rowStep = vi.width / matched.width;

    // Require every sampled scanline (including horizontal stride wrap across the right edge)
    // to have proven 100% opaque pixel coverage across all `matched.width` columns.
    const lastU = colOffset + (xStart + (outW - 1) * xStep) / 1024.0;
    const wrapRows = Math.floor(lastU / matched.width);
    const firstRow = rowOffset + rowStep * Math.floor(yStart / 1024.0);
    const lastRow = rowOffset + rowStep * Math.floor((yStart + (outH - 1) * yStep) / 1024.0) + wrapRows;
    const checkStep = wrapRows === 0 ? rowStep : 1;
    if (firstRow < 0 || lastRow >= matched.height) return false;
    // Host-invalidated targets (e.g. CPU-drawn sky/HUD) require 0-slack exact rowFull
    // coverage on every sampled scanline (stepping by `rowStep` on single-field interlaced
    // targets) and keep `invalidatedByHost` until full-height opaque coverage is proven.
    // Deep-rollback reset targets (`needsFullCoverage && !invalidatedByHost`) require full
    // opaque coverage across the drawn viewport `[minYDrawn .. validRows)` before allowing
    // symmetric bottom overscan (scaled to `240 * rowStep` for interlaced 480i targets).
    if (matched.invalidatedByHost) {
      if (lastRow >= matched.validRows) return false;
      if (matched.fullRowCount < matched.height) {
        let missingRow = false;
        for (let r = firstRow; r <= lastRow; r += checkStep) {
          if (matched.rowFull[r] === 0) {
            missingRow = true;
            break;
          }
        }
        if (missingRow && !hasFullInnerOpaqueCoverage(matched, firstRow, lastRow, checkStep)) {
          return false;
        }
      }
    } else {
      const fieldHeight = 240 * rowStep;
      const maxOverscanBot = 16 * rowStep;
      const topPad = Math.max(matched.minYDrawn, rowStep === 2 ? firstRow : 0);
      const overscanBot =
        matched.minYDrawn < matched.height && matched.validRows >= Math.floor(outH * rowStep * 0.85)
          ? Math.min(maxOverscanBot, topPad, Math.max(0, fieldHeight - matched.validRows))
          : 0;
      if (lastRow >= matched.validRows + overscanBot) return false;
      if (matched.needsFullCoverage) {
        if (
          matched.viewportClearRows > 0 &&
          lastRow + 1 - matched.viewportClearRows <= maxOverscanBot &&
          matched.validRows - matched.viewportClearRows <= maxOverscanBot
        ) {
          matched.needsFullCoverage = matched.fullRowCount < matched.height;
        } else {
          if (matched.minYDrawn > maxOverscanBot || matched.minYDrawn >= matched.validRows) return false;
          let reqLo = Math.max(firstRow, matched.minYDrawn);
          if (checkStep === 2 && ((reqLo ^ firstRow) & 1) !== 0) reqLo++;
          const reqHi = Math.min(lastRow, matched.validRows - 1);
          if (reqHi < reqLo) return false;
          if (matched.fullRowCount < matched.height) {
            for (let r = reqLo; r <= reqHi; r += checkStep) {
              if (matched.rowFull[r] === 0) return false;
            }
          }
          if (firstRow <= matched.minYDrawn + (checkStep - 1) && lastRow + checkStep >= matched.validRows) {
            matched.needsFullCoverage = matched.fullRowCount < matched.height;
          }
        }
      }
    }

    const uOff = (colOffset + xStart / 1024.0) / matched.width;
    const vCenterAdj = rowStep === 1 && yStep > 1024 ? 0.5 - 0.5 * (yStep / 1024.0) : 0.0;
    const vOff = (rowOffset + (yStart * rowStep) / 1024.0 + vCenterAdj) / matched.height;
    const uScale = (outW * xStep) / (1024.0 * matched.width);
    const vScale = (outH * yStep * rowStep) / (1024.0 * matched.height);

    knownColorBases.add(matched.cBase);
    knownZBases.delete(matched.cBase);

    setFbo(null);
    setViewport(canvas.width, canvas.height);
    setDepth(false, glDepthFn, glDepthWrite);
    setBlend(0);
    setScissor(false);
    setProgram(presentProg);
    if (glTex3 !== matched.tex) bindTex3(matched.tex);
    if (lastUvOffX !== uOff || lastUvOffY !== vOff) {
      gl.uniform2f(uUvOffset, uOff, vOff);
      lastUvOffX = uOff;
      lastUvOffY = vOff;
    }
    if (lastUvScaleX !== uScale || lastUvScaleY !== vScale) {
      gl.uniform2f(uUvScale, uScale, vScale);
      lastUvScaleX = uScale;
      lastUvScaleY = vScale;
    }
    const invFbH = 1.0 / matched.height;
    if (lastInvFbH !== invFbH) {
      gl.uniform1f(uInvFbHeight, invFbH);
      lastInvFbH = invFbH;
    }
    const fieldRow = rowStep === 2 ? rowOffset : -1.0;
    if (lastFieldRow !== fieldRow) {
      gl.uniform1f(uFieldRow, fieldRow);
      lastFieldRow = fieldRow;
    }
    setVao(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    stats.fboPresents++;
    return true;
  }

  function presentRgba(rgba: Uint8Array, width: number, height: number): void {
    if (primCount > primBase) {
      flushDraws(false);
    }
    setFbo(null);
    setViewport(canvas.width, canvas.height);
    setDepth(false, glDepthFn, glDepthWrite);
    setBlend(0);
    setScissor(false);
    setProgram(presentProg);
    bindTex3(swTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (width !== swTexW || height !== swTexH) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      swTexW = width;
      swTexH = height;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    }
    if (lastUvOffX !== 0.0 || lastUvOffY !== 0.0) {
      gl.uniform2f(uUvOffset, 0.0, 0.0);
      lastUvOffX = 0.0;
      lastUvOffY = 0.0;
    }
    if (lastUvScaleX !== 1.0 || lastUvScaleY !== 1.0) {
      gl.uniform2f(uUvScale, 1.0, 1.0);
      lastUvScaleX = 1.0;
      lastUvScaleY = 1.0;
    }
    if (lastInvFbH !== 0.0) {
      gl.uniform1f(uInvFbHeight, 0.0);
      lastInvFbH = 0.0;
    }
    if (lastFieldRow !== -1.0) {
      gl.uniform1f(uFieldRow, -1.0);
      lastFieldRow = -1.0;
    }
    setVao(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    stats.swFallbacks++;
  }

  function close(closeOpts?: { loseContext?: boolean }): void {
    resetStagingCursors();
    activeColor = null;
    activeDepth = null;
    for (let i = 0; i < colorTargetList.length; i++) {
      const ct = colorTargetList[i];
      for (const zFbo of ct.fbosByZ.values()) {
        gl.deleteFramebuffer(zFbo);
      }
      ct.fbosByZ.clear();
      ct.lastDt = null;
      ct.lastZFbo = null;
      gl.deleteFramebuffer(ct.fbo);
      gl.deleteTexture(ct.tex);
    }
    colorTargetList.length = 0;
    for (let i = 0; i < depthTargetList.length; i++) {
      gl.deleteRenderbuffer(depthTargetList[i].rbo);
    }
    depthTargetList.length = 0;
    pktI32Cache = new WeakMap();
    for (let r = 0; r < RING_SLOTS; r++) {
      gl.deleteBuffer(vbos[r]);
      gl.deleteVertexArray(vaos[r]);
      gl.deleteTexture(primTexs[r]);
    }
    for (let b = 0; b < ATLAS_BANKS; b++) {
      gl.deleteTexture(tileTexs[b]);
      gl.deleteTexture(tmemTexs[b]);
      gl.deleteFramebuffer(tmemAtlasFbos[b]);
    }
    gl.deleteBuffer(quadIbo);
    gl.deleteFramebuffer(liveTmemFbo);
    gl.deleteTexture(liveTmemTex);
    gl.deleteVertexArray(emptyVao);
    gl.deleteTexture(swTex);
    pictures.close();
    gl.deleteProgram(rdpProg);
    if (rdp1cProg) gl.deleteProgram(rdp1cProg);
    if (rdpFlatProg) gl.deleteProgram(rdpFlatProg);
    gl.deleteProgram(presentProg);
    gl.deleteProgram(fbToTmemProg);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindVertexArray(null);
    gl.bindBuffer(gl.ARRAY_BUFFER, null);
    gl.useProgram(null);
    gl.flush();
    // Only force-lose the WebGL context when explicitly requested or the canvas is
    // already detached from the DOM — otherwise callers reusing the same <canvas>
    // across rematches would receive a permanently lost context.
    if (closeOpts?.loseContext === true || !canvas.isConnected) {
      try {
        gl.getExtension('WEBGL_lose_context')?.loseContext();
      } catch {
        // Ignore if context is already lost or extension unavailable.
      }
    }
  }

  const renderer: WebGl2RdpRenderer = {
    gl,
    executeBatch,
    // Pictures are drawn only at 2x (executeBatch), so 1x neither allocates nor uploads.
    uploadPicture: (slot, w, h, data) => {
      if (scale !== 2) return false;
      const ok = pictures.upload(slot, w, h, data);
      if (ok) glActiveTex = gl.TEXTURE4;
      return ok;
    },
    invalidateSurface,
    invalidateAll,
    flush: () => {
      if (primCount > primBase) flushDraws(false);
    },
    presentFboIfFresh,
    presentRgba,
    setQualityTier,
    getQualityTier: () => qualityTier,
    getStats: () => ({ ...stats }),
    close,
  };
  BUILTIN_WEBGL2_RENDERERS.add(renderer);
  return renderer;
}
