// Clean-room deterministic WebGL2 GPU-assisted RDP renderer for Long Couch 64.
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
const MAX_PRIMS_CAP = 1024;
const MAX_TMEM_ROWS_CAP = 192;
const MAX_TILE_SETS_CAP = 256;
const MAX_DEPTH = 262143.0 / 262144.0;

// Exact command word counts matching `cpu/src/rdp.rs::command_words`.
function commandWords(op: number): number {
  switch (op) {
    case 0x08: return 4;
    case 0x09: return 6;
    case 0x0a: return 12;
    case 0x0b: return 14;
    case 0x0c: return 12;
    case 0x0d: return 14;
    case 0x0e: return 20;
    case 0x0f: return 22;
    case 0x24:
    case 0x25: return 2;
    default: return 1;
  }
}

function sext14(v: number): number {
  return ((v & 0x3fff) << 18) >> 18;
}

function sext28(v: number): number {
  return ((v & 0x0fff_ffff) << 4) >> 4;
}

function sext16(v: number): number {
  return ((v & 0xffff) << 16) >> 16;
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
layout(location = 0) in vec4 a_pos;
uniform vec2 u_invFbSize;
uniform isampler2D u_prims;
flat out int v_prim;
flat out ivec4 v_p0;
flat out ivec4 v_p1;
flat out ivec4 v_p2;
flat out ivec4 v_p3;
flat out ivec4 v_p12;
void main() {
  vec2 ndc = a_pos.xy * u_invFbSize * 2.0 - 1.0;
  gl_Position = vec4(ndc, a_pos.z, 1.0);
  int pid = int(a_pos.w + 0.5);
  v_prim = pid;
  v_p0 = texelFetch(u_prims, ivec2(0, pid), 0);
  v_p1 = texelFetch(u_prims, ivec2(1, pid), 0);
  v_p2 = texelFetch(u_prims, ivec2(2, pid), 0);
  v_p3 = texelFetch(u_prims, ivec2(3, pid), 0);
  v_p12 = texelFetch(u_prims, ivec2(12, pid), 0);
}
`;

const FS_RDP = `#version 300 es
precision highp float;
precision highp int;
precision highp isampler2D;
precision highp usampler2D;

uniform isampler2D u_prims;
uniform isampler2D u_tiles;
uniform usampler2D u_tmem;
uniform highp sampler2DArray u_pictures; // Live Portraits, separate from TMEM
uniform int u_scaleShift;
uniform int u_fastTex;

flat in int v_prim;
flat in ivec4 v_p0;
flat in ivec4 v_p1;
flat in ivec4 v_p2;
flat in ivec4 v_p3;
flat in ivec4 v_p12;
out vec4 outColor;

int find_msb_u(uint v) {
  int r = 0;
  if (v >= 0x10000u) { v >>= 16u; r += 16; }
  if (v >= 0x100u)   { v >>= 8u;  r += 8; }
  if (v >= 0x10u)    { v >>= 4u;  r += 4; }
  if (v >= 4u)       { v >>= 2u;  r += 2; }
  if (v >= 2u)       { r += 1; }
  return r;
}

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

ivec4 convert_rgba16(uint w) {
  uint r = (w >> 11u) & 31u;
  uint g = (w >> 6u) & 31u;
  uint b = (w >> 1u) & 31u;
  return ivec4(int((r << 3u) | (r >> 2u)), int((g << 3u) | (g >> 2u)), int((b << 3u) | (b >> 2u)), int((w & 1u) * 255u));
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

ivec4 unpack_rgba(uint c) {
  return ivec4(int((c >> 24u) & 0xffu), int((c >> 16u) & 0xffu), int((c >> 8u) & 0xffu), int(c & 0xffu));
}

ivec3 comb_pick_rgb_a(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, int noise) {
  if (sel == 0) return comb.rgb;
  if (sel == 1) return t0.rgb;
  if (sel == 2) return t1.rgb;
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
  if (sel == 6) return ivec3(0x100);
  if (sel == 7) return ivec3(noise);
  return ivec3(0);
}

ivec3 comb_pick_rgb_b(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, ivec3 keyCenter, int k4) {
  if (sel == 0) return comb.rgb;
  if (sel == 1) return t0.rgb;
  if (sel == 2) return t1.rgb;
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
  if (sel == 6) return keyCenter;
  if (sel == 7) return ivec3(k4);
  return ivec3(0);
}

ivec3 comb_pick_rgb_c(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, ivec3 keyScale, int lodFrac, int primLodFrac, int k5) {
  if (sel == 0) return comb.rgb;
  if (sel == 1) return t0.rgb;
  if (sel == 2) return t1.rgb;
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
  if (sel == 6) return keyScale;
  if (sel == 7) return ivec3(comb.a);
  if (sel == 8) return ivec3(t0.a);
  if (sel == 9) return ivec3(t1.a);
  if (sel == 10) return ivec3(prim.a);
  if (sel == 11) return ivec3(sh.a);
  if (sel == 12) return ivec3(env.a);
  if (sel == 13) return ivec3(lodFrac);
  if (sel == 14) return ivec3(primLodFrac);
  if (sel == 15) return ivec3(k5);
  return ivec3(0);
}

ivec3 comb_pick_rgb_d(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env) {
  if (sel == 0) return comb.rgb;
  if (sel == 1) return t0.rgb;
  if (sel == 2) return t1.rgb;
  if (sel == 3) return prim.rgb;
  if (sel == 4) return sh.rgb;
  if (sel == 5) return env.rgb;
  if (sel == 6) return ivec3(0x100);
  return ivec3(0);
}

int comb_pick_a_abd(int sel, ivec4 comb, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env) {
  if (sel == 0) return comb.a;
  if (sel == 1) return t0.a;
  if (sel == 2) return t1.a;
  if (sel == 3) return prim.a;
  if (sel == 4) return sh.a;
  if (sel == 5) return env.a;
  if (sel == 6) return 0x100;
  return 0;
}

int comb_pick_a_c(int sel, ivec4 t0, ivec4 t1, ivec4 prim, ivec4 sh, ivec4 env, int lodFrac, int primLodFrac) {
  if (sel == 0) return lodFrac;
  if (sel == 1) return t0.a;
  if (sel == 2) return t1.a;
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
  int tileBase = (p2.y >> 8) & 0x3f;
  int tmemRow = (p2.y >> 16) & 0x3ff;
  int tileSetRow = p2.z;

  // Interlace field check
  if ((flags & 8) != 0 && ((py & 1) != 0) != ((flags & 16) != 0)) discard;

  bool flip = (flags & 1) != 0;
  bool isRect = (flags & 32) != 0;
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
  int startX = 0;
  int endX = 0;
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
      int cl = inv ? 0xffff : clamp(l, loSc, hiSc);
      int cr = inv ? 0 : clamp(r, loSc, hiSc);
      minXl = min(minXl, cl);
      maxXr = max(maxXr, cr);
      if (k == 0) { xleft0 = cl; xright0 = cr; }
      else if (k == 1) { xleft1 = cl; xright1 = cr; }
      else if (k == 2) { xleft2 = cl; xright2 = cr; }
      else { xleft3 = cl; xright3 = cr; }
    }

    startX = minXl >> 3;
    endX = maxXr >> 3;
    if (minXl == 0xffff || px < startX || px > endX) discard;

    covMask = 0u;
    cov = 0;
    if (cycle >= 2u) {
      covMask = 0xffu;
      cov = 8;
    } else if (!aa) {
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

  bool perspective = ((om0 >> 19u) & 1u) != 0u;
  bool tlut = ((om0 >> 15u) & 1u) != 0u;
  bool alphaTest = (om1 & 1u) != 0u;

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

  // 1-cycle / 2-cycle shading pipeline (depth uses fixed-function hardware vertex Z — zero gl_FragDepth!)
  int dx = px - baseX;
  bool isInterior = !hiResTri && (covMask == 0xffu);
  int xoff = 0, yoff = 0;
  if (hiResTri) {
    xoff = 1 + 2 * sub.x;
    yoff = 1 + 2 * sub.y;
  } else if (!isInterior) {
    int first = 0;
    uint m = covMask;
    while ((m & 1u) == 0u && first < 7) { m >>= 1u; first++; }
    yoff = first >> 1;
    xoff = ((first & 1) << 1) + (yoff & 1);
  }

  // Shade RGBA interpolation (only fetch 4 shade vectors when combiner/blender actually reads shade)
  int usageFlags = p2.w & 0xff;
  bool useT0 = (usageFlags & 1) != 0;
  bool useT1 = (usageFlags & 2) != 0;
  bool useLod = (usageFlags & 4) != 0;
  bool useShade = (usageFlags & 8) != 0;
  bool useP13 = (usageFlags & 16) != 0;
  bool useP14 = (usageFlags & 32) != 0;
  bool texLod = ((om0 >> 16u) & 1u) != 0u;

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
  bool multiCycle = (cycle == 1u);
  int c0_a = int((c0 >> 20u) & 0xfu), c0_b = int((c1 >> 28u) & 0xfu), c0_c = int((c0 >> 15u) & 0x1fu), c0_d = int((c1 >> 15u) & 7u);
  int c0_aa = int((c0 >> 12u) & 7u), c0_ab = int((c1 >> 12u) & 7u), c0_ac = int((c0 >> 9u) & 7u), c0_ad = int((c1 >> 9u) & 7u);
  int c1_a = int((c0 >> 5u) & 0xfu), c1_b = int((c1 >> 24u) & 0xfu), c1_c = int(c0 & 0x1fu), c1_d = int((c1 >> 6u) & 7u);
  int c1_aa = int((c1 >> 21u) & 7u), c1_ab = int((c1 >> 3u) & 7u), c1_ac = int((c1 >> 18u) & 7u), c1_ad = int(c1 & 7u);

  ivec4 tex0 = ivec4(0);
  ivec4 tex1 = ivec4(0);
  int lodFrac = 0;
  ivec4 p13 = useP13 ? texelFetch(u_prims, ivec2(13, v_prim), 0) : ivec4(0);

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
      wRaw += xoff * (dw >> 2) + yoff * (dstzw_dy.w >> 2);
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
  int noiseSeed = 0;
  if ((usageFlags & 192) != 0) {
    ivec4 p15 = texelFetch(u_prims, ivec2(15, v_prim), 0);
    if ((usageFlags & 64) != 0) {
      uint gb1 = uint(p15.x);
      uint r1 = uint(p15.y);
      keyCenter = ivec3(int((r1 >> 8u) & 0xffu), int((gb1 >> 24u) & 0xffu), int((gb1 >> 8u) & 0xffu));
      keyScale = ivec3(int(r1 & 0xffu), int((gb1 >> 16u) & 0xffu), int(gb1 & 0xffu));
    }
    noiseSeed = p15.z;
  }
  // @ref LLP 0004#d5 — Derive noise from deterministic RDP primitive count (p15.z),
  // never the staging slot index v_prim, so coalesced batches and replays match.
  int noise = ((usageFlags & 128) != 0)
    ? int(((uint(px * 1973 + py * 9277 + noiseSeed * 26699) >> 8u) & 0x1fu) << 3u)
    : 0;

  bool alphaCvgSel = ((om1 >> 13u) & 1u) != 0u;
  bool cvgTimesAlpha = ((om1 >> 12u) & 1u) != 0u;

  ivec4 combined;
  int alphaRef = 0;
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
  } else {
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

  // Alpha test & zero-coverage kill (raster.rs:7394 — only kill zero coverage when AA enabled)
  if (aa && finalCov == 0) discard;
  if (alphaTest) {
    bool alphaDith = ((om1 >> 1u) & 1u) != 0u;
    int thresh = alphaDith ? (noise & 0xff) : blendCol.a;
    if (alphaRef < thresh) discard;
  }

  // Blender Cycle 0 (in 2-cycle mode, typically Fog or passthrough)
  ivec3 rgb = combined.rgb;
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

  // Final Blender Cycle -> hardware GL blend or opaque output
  int hwBlend = (p2.w >> 8) & 7;
  int fp = multiCycle ? int((om1 >> 28u) & 3u) : int((om1 >> 30u) & 3u);
  int fa = multiCycle ? int((om1 >> 24u) & 3u) : int((om1 >> 26u) & 3u);
  int fm = multiCycle ? int((om1 >> 20u) & 3u) : int((om1 >> 22u) & 3u);
  int fb = multiCycle ? int((om1 >> 16u) & 3u) : int((om1 >> 18u) & 3u);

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
    outColor = vec4(vec3(srcRgb) / 255.0, float(a0) / 255.0);
  }
}
`;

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
in vec2 v_uv;
out vec4 o;
void main() {
  vec2 uv = u_uvOffset + v_uv * u_uvScale;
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
  physW: number;
  physH: number;
  tex: WebGLTexture;
  fbo: WebGLFramebuffer;
  fbosByZ: Map<string, WebGLFramebuffer>;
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

function linkProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram | null {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  if (!vs || !fs) {
    if (vs) gl.deleteShader(vs);
    if (fs) gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) {
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const log = gl.getProgramInfoLog(prog);
    console.error('[Long Couch 64 WebGL2 RDP] program link error:', log);
    gl.deleteProgram(prog);
    return null;
  }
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

  const rdpProgCandidate = linkProgram(gl, VS_RDP, FS_RDP);
  const presentProgCandidate = linkProgram(gl, VS_PRESENT, FS_PRESENT);
  const fbToTmemProgCandidate = linkProgram(gl, VS_PRESENT, FS_FB_TO_TMEM);
  if (!rdpProgCandidate || !presentProgCandidate || !fbToTmemProgCandidate) {
    if (rdpProgCandidate) gl.deleteProgram(rdpProgCandidate);
    if (presentProgCandidate) gl.deleteProgram(presentProgCandidate);
    if (fbToTmemProgCandidate) gl.deleteProgram(fbToTmemProgCandidate);
    return null;
  }
  const rdpProg = rdpProgCandidate;
  const presentProg = presentProgCandidate;
  const fbToTmemProg = fbToTmemProgCandidate;

  // Uniform locations
  const uInvFbSize = gl.getUniformLocation(rdpProg, 'u_invFbSize');
  const uScaleShift = gl.getUniformLocation(rdpProg, 'u_scaleShift');
  const uFastTex = gl.getUniformLocation(rdpProg, 'u_fastTex');
  const uPrims = gl.getUniformLocation(rdpProg, 'u_prims');
  const uTiles = gl.getUniformLocation(rdpProg, 'u_tiles');
  const uTmem = gl.getUniformLocation(rdpProg, 'u_tmem');

  const uPresentTex = gl.getUniformLocation(presentProg, 'u_tex');
  const uUvOffset = gl.getUniformLocation(presentProg, 'u_uvOffset');
  const uUvScale = gl.getUniformLocation(presentProg, 'u_uvScale');

  const uF2tSrcTex = gl.getUniformLocation(fbToTmemProg, 'u_srcTex');
  const uF2tP0 = gl.getUniformLocation(fbToTmemProg, 'u_p0');
  const uF2tP1 = gl.getUniformLocation(fbToTmemProg, 'u_p1');
  const uF2tP2 = gl.getUniformLocation(fbToTmemProg, 'u_p2');

  // Data textures: u_prims (16 x MAX_PRIMS RGBA32I), u_tiles (32 x MAX_TILE_SETS RGBA32I), u_tmem (2048 x MAX_TMEM_ROWS R16UI)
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
  const maxVerts = maxPrims * 16;

  const primTexs: WebGLTexture[] = [];
  const tileTexs: WebGLTexture[] = [];
  const tmemTexs: WebGLTexture[] = [];
  const tmemAtlasFbos: WebGLFramebuffer[] = [];
  for (let r = 0; r < RING_SLOTS; r++) {
    primTexs.push(makeIntTex(0, gl.RGBA32I, 16, maxPrims, gl.RGBA_INTEGER, gl.INT));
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

  gl.useProgram(rdpProg);
  gl.uniform1i(uPrims, 0);
  gl.uniform1i(uTiles, 1);
  gl.uniform1i(uTmem, 2);
  gl.uniform1i(gl.getUniformLocation(rdpProg, 'u_pictures'), 4);
  const pictures = createPictureStore(gl);
  gl.uniform1i(uScaleShift, scale === 2 ? 1 : 0);
  gl.uniform1i(uFastTex, fastTex ? 1 : 0);

  gl.useProgram(presentProg);
  gl.uniform1i(uPresentTex, 3);

  gl.useProgram(fbToTmemProg);
  gl.uniform1i(uF2tSrcTex, 3);
  gl.useProgram(presentProg);

  // Cached GL state to eliminate redundant driver / ANGLE / WebKit IPC state-change calls
  let glProg: WebGLProgram | null = presentProg;
  let glVao: WebGLVertexArrayObject | null = null;
  let glFbo: WebGLFramebuffer | null = null;
  let glVpW = -1;
  let glVpH = -1;
  let glScissorOn = false;
  let glDepthOn = false;
  let glDepthFn = -1;
  let glDepthWrite = true;
  let glBlendOn = false;
  let glBlendMode = -1;
  let glUniformFbW = -1;
  let glUniformFbH = -1;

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
    if (glDepthWrite !== mask) {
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

  // Triple-buffered VAO + VBO ring for RDP draw triangles (vec4: x, y, zNdc, primIdx).
  // Rotating to an idle (primTex, tileTex, tmemTex, vbo) slot each frame eliminates implicit
  // Metal/ANGLE/mobile-GLES pipeline stalls & full-texture shadow copies on texSubImage2D/bufferSubData.
  const vaos: WebGLVertexArrayObject[] = [];
  const vbos: WebGLBuffer[] = [];
  for (let r = 0; r < RING_SLOTS; r++) {
    const v = gl.createVertexArray()!;
    setVao(v);
    const b = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, maxVerts * 4 * 4, gl.STREAM_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
    vaos.push(v);
    vbos.push(b);
  }
  const emptyVao = gl.createVertexArray()!;

  function bindRingSlot(idx: number): void {
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, primTexs[idx]);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, tileTexs[idx]);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, tmemTexs[idx]);
    setVao(vaos[idx]);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbos[idx]);
  }
  bindRingSlot(0);

  // Staging CPU buffers (reused across frames, zero GC)
  const primBuf = new Int32Array(maxPrims * 64);
  const tileBuf = new Int32Array(maxTileSets * 128);
  const tmemAtlas = new Uint16Array(maxTmemRows * 2048);
  const vertBuf = new Float32Array(maxVerts * 4);

  // Live RDP register mirror (updated directly from packet stream)
  let om0 = 0, om1 = 0;
  let comb0 = 0, comb1 = 0;
  let sc0 = 0, sc1 = 0;
  let primHi = 0, primLo = 0;
  let env = 0, fog = 0;
  let blend = 0, fill = 0;
  let primDepth = 0, maskImage = 0;
  let convHi = 0, convLo = 0;
  let keyGbHi = 0, keyGbLo = 0;
  let keyRHi = 0, keyRLo = 0;
  let colorImageHi = 0, colorImageLo = 0;
  let rdpPrims = 0;
  const tilesHi = new Uint32Array(8);
  const tilesLo = new Uint32Array(8);
  const tileSzHi = new Uint32Array(8);
  const tileSzLo = new Uint32Array(8);
  const curTmem = new Uint16Array(2048);

  // Decoded 8-tile cache (16 int32s per tile = 128 int32s per set)
  const decodedTiles = new Int32Array(128);
  let tilesInitDone = false;
  let tilesDirtyMask = 0xff;
  let curTileSetRow = -1;
  let tmemDirty = true;
  let curTmemRow = -1;

  function decodeTileIntoCache(idx: number): void {
    const w0 = tilesHi[idx];
    const w1 = tilesLo[idx];
    const szLo = tileSzLo[idx];
    const szHi = tileSzHi[idx];
    // sizes_of packing: slo=0..12, shi=12..24, tlo=24..36, thi=36..48
    const slo = szLo & 0xfff;
    const shi = (szLo >>> 12) & 0xfff;
    const tlo = ((szLo >>> 24) & 0xff) | ((szHi & 0xf) << 8);
    const thi = (szHi >>> 4) & 0xfff;

    let maskS = (w1 >>> 4) & 15;
    let maskT = (w1 >>> 14) & 15;
    let flags = 0;
    if ((w1 & (1 << 8)) !== 0) flags |= 2; // MIRROR_S
    if ((w1 & (1 << 9)) !== 0) flags |= 1; // CLAMP_S
    if ((w1 & (1 << 18)) !== 0) flags |= 8; // MIRROR_T
    if ((w1 & (1 << 19)) !== 0) flags |= 4; // CLAMP_T
    if (maskS > 10) maskS = 10;
    else if (maskS === 0) flags |= 1;
    if (maskT > 10) maskT = 10;
    else if (maskT === 0) flags |= 4;

    const sM = maskS !== 0 ? 1 << maskS : 0;
    const tM = maskT !== 0 ? 1 << maskT : 0;

    const o = idx * 16;
    decodedTiles[o + 0] = slo << 3;
    decodedTiles[o + 1] = shi;
    decodedTiles[o + 2] = (((shi >> 2) - (slo >> 2)) & 0x3ff) << 5;
    decodedTiles[o + 3] = tlo << 3;

    decodedTiles[o + 4] = thi;
    decodedTiles[o + 5] = (((thi >> 2) - (tlo >> 2)) & 0x3ff) << 5;
    decodedTiles[o + 6] = (w0 & 511) << 3; // offset
    decodedTiles[o + 7] = ((w0 >>> 9) & 511) << 3; // stride

    const fmt = (w0 >>> 21) & 7;
    const size = (w0 >>> 19) & 3;
    decodedTiles[o + 8] = fmt | (size << 8) | (flags << 16);
    decodedTiles[o + 9] = ((w1 >>> 20) & 15) << 4; // palette_hi
    decodedTiles[o + 10] = (flags & 2) !== 0 ? sM : 0; // s_mirror_bit
    decodedTiles[o + 11] = sM !== 0 ? sM - 1 : -1; // s_mask_and

    decodedTiles[o + 12] = w1 & 15; // shift_s
    decodedTiles[o + 13] = (flags & 8) !== 0 ? tM : 0; // t_mirror_bit
    decodedTiles[o + 14] = tM !== 0 ? tM - 1 : -1; // t_mask_and
    decodedTiles[o + 15] = (w1 >>> 10) & 15; // shift_t
  }

  // FBO & Depth Renderbuffer caches
  const colorTargets = new Map<string, ColorTarget>();
  const depthTargets = new Map<string, DepthTarget>();
  const knownZBases = new Set<number>();
  const knownColorBases = new Set<number>();
  let zClearSeq = 0;
  const pendingZClears: Array<{
    seq: number;
    clearBase: number;
    fillColor: number;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    fbW: number;
  }> = [];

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
  let segLen = 0;
  let openSegStart = 0;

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
    setProgram(rdpProg);
    gl.uniform1i(uScaleShift, scale === 2 ? 1 : 0);
    gl.uniform1i(uFastTex, fastTex ? 1 : 0);
    if (scaleChanged) {
      // Drop depth targets and cached (color, depth) FBOs at the old scale so `bindTarget` /
      // `clearDepthRect` never bind mismatched-size renderbuffers; `pendingZClears` stays intact
      // and replays on next bind.
      for (const ct of colorTargets.values()) {
        for (const zFbo of ct.fbosByZ.values()) {
          if (glFbo === zFbo) glFbo = null;
          gl.deleteFramebuffer(zFbo);
        }
        ct.fbosByZ.clear();
        ct.activeFbo = ct.fbo;
      }
      for (const dt of depthTargets.values()) {
        gl.deleteRenderbuffer(dt.rbo);
      }
      depthTargets.clear();
      activeColor = null;
      activeDepth = null;
      pipelineKeyDirty = true;
    }
  }

  function getColorTarget(cBase: number, w: number, h: number): ColorTarget {
    const key = `${cBase}:${w}`;
    const prev = colorTargets.get(key);
    if (prev && prev.height >= h && prev.physW === w * scale && prev.physH === prev.height * scale) {
      return prev;
    }
    if (prev && primCount > primBase && activeColor === prev) {
      flushDraws(false);
    }
    const allocH = Math.max(h, prev ? prev.height : 240);
    const physW = w * scale;
    const physH = allocH * scale;
    const tex = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, tex);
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
      if (glFbo === prev.fbo) glFbo = null;
      gl.deleteFramebuffer(prev.fbo);
      gl.deleteTexture(prev.tex);
      colorTargets.delete(key);
      if (activeColor === prev) {
        activeColor = null;
      }
    }
    const ct: ColorTarget = {
      cBase,
      width: w,
      height: allocH,
      physW,
      physH,
      tex,
      fbo,
      fbosByZ: new Map(),
      activeFbo: fbo,
      lastTouchedFrame: preservedFrame,
      valid: preservedValid,
    };
    colorTargets.set(key, ct);
    return ct;
  }

  function getDepthTarget(zBase: number, w: number, h: number): DepthTarget {
    const key = `${zBase}:${w}`;
    let dt = depthTargets.get(key);
    if (dt && dt.height >= h && dt.physW === w * scale && dt.physH === dt.height * scale) {
      return dt;
    }
    if (dt) {
      if (primCount > primBase && pendingDepthTarget === dt) {
        flushDraws(false);
      }
      const oldZKey = `${dt.zBase}:${dt.physW}:${dt.physH}`;
      for (const ct of colorTargets.values()) {
        const oldFbo = ct.fbosByZ.get(oldZKey);
        if (oldFbo) {
          if (ct.activeFbo === oldFbo) ct.activeFbo = ct.fbo;
          if (glFbo === oldFbo) glFbo = null;
          gl.deleteFramebuffer(oldFbo);
          ct.fbosByZ.delete(oldZKey);
        }
      }
      if (activeDepth === dt) {
        activeDepth = null;
        pipelineKeyDirty = true;
      }
      gl.deleteRenderbuffer(dt.rbo);
      depthTargets.delete(key);
    }
    const allocH = Math.max(h, 240);
    const physW = w * scale;
    const physH = allocH * scale;
    const rbo = gl.createRenderbuffer()!;
    gl.bindRenderbuffer(gl.RENDERBUFFER, rbo);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, physW, physH);
    dt = { zBase, width: w, height: allocH, physW, physH, rbo, initialized: false, lastClearSeq: 0 };
    depthTargets.set(key, dt);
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
    const zKey = `${dt.zBase}:${dt.physW}:${dt.physH}`;
    let fbo = ct.fbosByZ.get(zKey);
    if (!fbo) {
      fbo = gl.createFramebuffer()!;
      setFbo(fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ct.tex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, dt.rbo);
      stats.fbAttaches = (stats.fbAttaches ?? 0) + 1;
      ct.fbosByZ.set(zKey, fbo);
    }
    return fbo;
  }

  function bindTarget(cBase: number, zBase: number, hasZ: boolean, w: number, h: number): void {
    const ct = getColorTarget(cBase, w, h);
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
    // disables `DEPTH_TEST` and `depthMask`), avoiding redundant FBO switches between sky/HUD and 3D.
    if (dt !== null) {
      ct.activeFbo = getOrCreateZFbo(ct, dt);
    }
    setFbo(ct.activeFbo);
    setViewport(ct.physW, ct.physH);
    activeColor = ct;
    if ((activeDepth !== null) !== (dt !== null)) pipelineKeyDirty = true;
    activeDepth = dt;

    // Initialize brand-new DepthTarget to 1.0 (WebGL2 zero-initializes renderbuffers to 0.0!)
    // and apply any deferred physical-address-aliased Z-clears in order before drawing.
    if (dt) {
      if (!dt.initialized) {
        setScissor(false);
        if (!glDepthWrite) { gl.depthMask(true); glDepthWrite = true; }
        gl.clearDepth(1.0);
        gl.clear(gl.DEPTH_BUFFER_BIT);
        stats.clears = (stats.clears ?? 0) + 1;
        dt.initialized = true;
      }
      if (dt.lastClearSeq < zClearSeq) {
        for (const p of pendingZClears) {
          if (p.seq > dt.lastClearSeq && p.fbW === dt.width) {
            applyAliasedZClear(ct, dt, p.clearBase, p.fillColor, p.x0, p.y0, p.x1, p.y1);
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
    const depth = zVal >= 0x3ffff ? 1.0 : Math.max(0.0, zVal / 262144.0);
    setFbo(getOrCreateZFbo(ct, dt));
    setScissor(true);
    gl.scissor(x0 * scale, y0 * scale, Math.max(0, x1 - x0 + 1) * scale, Math.max(0, y1 - y0 + 1) * scale);
    if (!glDepthWrite) { gl.depthMask(true); glDepthWrite = true; }
    gl.clearDepth(depth);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    stats.clears = (stats.clears ?? 0) + 1;
    setScissor(false);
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
    setScissor(true);
    gl.scissor(x0 * scale, y0 * scale, Math.max(0, x1 - x0 + 1) * scale, Math.max(0, y1 - y0 + 1) * scale);
    gl.clearColor(r, g, b, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    stats.clears = (stats.clears ?? 0) + 1;
    setScissor(false);
    ct.valid = true;
    ct.lastTouchedFrame = frameSeq;
  }

  let pipelineKeyDirty = true;
  let cachedPipelineKey = 0;

  function classifyHwBlend(): number {
    const cycle = (om0 >>> 20) & 3;
    if (cycle >= 2) return 0;
    const forceBlend = ((om1 >>> 14) & 1) !== 0;
    if (!forceBlend) return 0;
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
    const cycle = (om0 >>> 20) & 3;
    const zCmp = cycle < 2 && ((om1 >>> 4) & 1) !== 0 && activeDepth !== null ? 1 : 0;
    const zUpd = cycle < 2 && ((om1 >>> 5) & 1) !== 0 && activeDepth !== null ? 1 : 0;
    const zMode = (om1 >>> 10) & 3;
    const hwBlend = classifyHwBlend();
    cachedPipelineKey = zCmp | (zUpd << 1) | (zMode << 2) | (hwBlend << 4);
    pipelineKeyDirty = false;
    return cachedPipelineKey;
  }

  function resetStagingCursors(): void {
    primBase = 0;
    primCount = 0;
    vertBase = 0;
    vertCount = 0;
    tileSetBase = 0;
    tileSetCount = 0;
    curTileSetRow = -1;
    tmemRowBase = 0;
    tmemRowCount = 0;
    curTmemRow = -1;
    tmemDirty = true;
    segLen = 0;
    openSegStart = 0;
    curPipelineKey = -1;
    pendingDrawsUsedDepth = false;
    pendingDepthTarget = null;
  }

  function closeOpenSegment(): void {
    const cnt = vertCount - openSegStart;
    if (cnt > 0 && curPipelineKey >= 0) {
      if (segLen > 0 && segKey[segLen - 1] === curPipelineKey && segStart[segLen - 1] + segCount[segLen - 1] === openSegStart) {
        segCount[segLen - 1] += cnt;
      } else {
        segKey[segLen] = curPipelineKey;
        segStart[segLen] = openSegStart;
        segCount[segLen] = cnt;
        segLen++;
      }
      openSegStart = vertCount;
    }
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
        bindRingSlot(ringIdx);
        resetStagingCursors();
      } else if (primCount > primBase || segLen > 0) {
        // Only clipped-away zero-vertex primitives were staged; clear staging state
        // without burning a ring slot or leaking stale `pendingDepthTarget`.
        resetStagingCursors();
      } else {
        segLen = 0;
        openSegStart = vertCount;
      }
      return;
    }
    setFbo(activeColor.activeFbo);
    setViewport(activeColor.physW, activeColor.physH);
    setScissor(false);

    // Upload all newly appended staging rows ONCE for all pipeline segments in this batch.
    // TEXTURE0/1/2 remain permanently bound to primTex/tileTex/tmemTex (only TEXTURE3 ever changes).
    const nPrims = primCount - primBase;
    if (nPrims > 0) {
      gl.activeTexture(gl.TEXTURE0);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, primBase, 16, nPrims, gl.RGBA_INTEGER, gl.INT, primBuf, primBase * 64);
    }
    const nTiles = tileSetCount - tileSetBase;
    if (nTiles > 0) {
      gl.activeTexture(gl.TEXTURE1);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, tileSetBase, 32, nTiles, gl.RGBA_INTEGER, gl.INT, tileBuf, tileSetBase * 128);
    }
    const nTmem = tmemRowCount - tmemRowBase;
    if (nTmem > 0) {
      gl.activeTexture(gl.TEXTURE2);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, tmemRowBase, 2048, nTmem, gl.RED_INTEGER, gl.UNSIGNED_SHORT, tmemAtlas, tmemRowBase * 2048);
    }

    setProgram(rdpProg);
    if (glUniformFbW !== activeColor.width || glUniformFbH !== activeColor.height) {
      gl.uniform2f(uInvFbSize, 1.0 / activeColor.width, 1.0 / activeColor.height);
      glUniformFbW = activeColor.width;
      glUniformFbH = activeColor.height;
    }

    setVao(vaos[ringIdx]);
    gl.bufferSubData(gl.ARRAY_BUFFER, vertBase * 16, vertBuf, vertBase * 4, nVerts * 4);

    for (let s = 0; s < segLen; s++) {
      applyPipelineState(segKey[s]);
      gl.drawArrays(gl.TRIANGLES, segStart[s], segCount[s]);
      stats.glDrawCalls++;
    }
    stats.flushes = (stats.flushes ?? 0) + 1;

    activeColor.valid = true;
    activeColor.lastTouchedFrame = frameSeq;

    // Always rotate to the next idle ring slot after every flush so intra-frame multi-batch
    // frames (e.g. GoldenEye P1/P2 or sky + world) never stall on bufferSubData/texSubImage2D!
    ringIdx = (ringIdx + 1) % RING_SLOTS;
    bindRingSlot(ringIdx);
    resetStagingCursors();
  }

  function ensureTmemAndTiles(): void {
    if (tilesDirtyMask !== 0) {
      for (let k = 0; k < 8; k++) {
        if ((tilesDirtyMask & (1 << k)) !== 0) decodeTileIntoCache(k);
      }
      tilesDirtyMask = 0;
      curTileSetRow = -1;
    }
    if (curTileSetRow < 0) {
      if (tileSetCount >= maxTileSets) {
        flushDraws(true);
      }
      curTileSetRow = tileSetCount++;
      tileBuf.set(decodedTiles, curTileSetRow * 128);
    }
    if (tmemDirty || curTmemRow < 0) {
      if (tmemRowCount >= maxTmemRows) {
        flushDraws(true);
        curTileSetRow = tileSetCount++;
        tileBuf.set(decodedTiles, curTileSetRow * 128);
      }
      if (gpuTmemValid) {
        // Upload any pending CPU-staged TMEM rows first so advancing tmemRowBase preserves them.
        const pendingCpu = tmemRowCount - tmemRowBase;
        if (pendingCpu > 0) {
          gl.activeTexture(gl.TEXTURE2);
          gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, tmemRowBase, 2048, pendingCpu, gl.RED_INTEGER, gl.UNSIGNED_SHORT, tmemAtlas, tmemRowBase * 2048);
        }
        curTmemRow = tmemRowCount++;
        setScissor(false);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, liveTmemFbo);
        gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, tmemAtlasFbos[ringIdx]);
        gl.blitFramebuffer(0, 0, 2048, 1, 0, curTmemRow, 2048, curTmemRow + 1, gl.COLOR_BUFFER_BIT, gl.NEAREST);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
        const restoreFbo = activeColor ? activeColor.activeFbo : null;
        gl.bindFramebuffer(gl.FRAMEBUFFER, restoreFbo);
        glFbo = restoreFbo;
        tmemRowBase = tmemRowCount;
        tmemDirty = false;
      } else {
        curTmemRow = tmemRowCount++;
        tmemAtlas.set(curTmem, curTmemRow * 2048);
        tmemDirty = false;
      }
    }
  }

  // Cached per-state combiner/blender usage bitmask (recomputed only when om0/om1/comb0/comb1 change)
  let usageDirty = true;
  let cachedUsageFlags = 0;

  function getUsageFlags(cycleMode: number): number {
    if (!usageDirty) return cachedUsageFlags;
    const multiCyc = cycleMode === 1;
    const c0_a = (comb0 >>> 20) & 0xf, c0_b = (comb1 >>> 28) & 0xf, c0_c = (comb0 >>> 15) & 0x1f, c0_d = (comb1 >>> 15) & 7;
    const c0_aa = (comb0 >>> 12) & 7, c0_ab = (comb1 >>> 12) & 7, c0_ac = (comb0 >>> 9) & 7, c0_ad = (comb1 >>> 9) & 7;
    const c1_a = (comb0 >>> 5) & 0xf, c1_b = (comb1 >>> 24) & 0xf, c1_c = comb0 & 0x1f, c1_d = (comb1 >>> 6) & 7;
    const c1_aa = (comb1 >>> 21) & 7, c1_ab = (comb1 >>> 3) & 7, c1_ac = (comb1 >>> 18) & 7, c1_ad = comb1 & 7;
    let useT0 = false, useT1 = false, useLod = ((om0 >>> 16) & 1) !== 0;
    let useShade = (((om1 >>> 26) & 3) === 2) || (multiCyc && ((om1 >>> 24) & 3) === 2);
    let useP13 = useLod;
    let useP14 = ((om1 & 1) !== 0) && (((om1 >>> 1) & 1) === 0);
    let useKey = false;
    let useNoise = (om1 & 3) === 3;
    if (multiCyc) {
      const c0u0 = c0_a === 1 || c0_b === 1 || c0_c === 1 || c0_d === 1 || c0_c === 8 || c0_aa === 1 || c0_ab === 1 || c0_ac === 1 || c0_ad === 1;
      const c0u1 = c0_a === 2 || c0_b === 2 || c0_c === 2 || c0_d === 2 || c0_c === 9 || c0_aa === 2 || c0_ab === 2 || c0_ac === 2 || c0_ad === 2;
      const c1u0 = c1_a === 1 || c1_b === 1 || c1_c === 1 || c1_d === 1 || c1_c === 8 || c1_aa === 1 || c1_ab === 1 || c1_ac === 1 || c1_ad === 1;
      const c1u1 = c1_a === 2 || c1_b === 2 || c1_c === 2 || c1_d === 2 || c1_c === 9 || c1_aa === 2 || c1_ab === 2 || c1_ac === 2 || c1_ad === 2;
      useT0 = c0u0 || c1u1;
      useT1 = c0u1 || c1u0;
      useLod = useLod || c0_c === 13 || c0_ac === 0 || c1_c === 13 || c1_ac === 0;
      useShade = useShade ||
        c0_a === 4 || c0_b === 4 || c0_c === 4 || c0_d === 4 || c0_c === 11 || c0_aa === 4 || c0_ab === 4 || c0_ac === 4 || c0_ad === 4 ||
        c1_a === 4 || c1_b === 4 || c1_c === 4 || c1_d === 4 || c1_c === 11 || c1_aa === 4 || c1_ab === 4 || c1_ac === 4 || c1_ad === 4;
      const p0m = (om1 >>> 30) & 3, a0m = (om1 >>> 26) & 3, m0m = (om1 >>> 22) & 3;
      const fp = (om1 >>> 28) & 3, fa = (om1 >>> 24) & 3, fm = (om1 >>> 20) & 3;
      useP13 = useP13 || useLod ||
        p0m === 3 || m0m === 3 || a0m === 1 || fp === 3 || fm === 3 || fa === 1 ||
        c0_a === 3 || c0_b === 3 || c0_c === 3 || c0_d === 3 || c0_c === 10 || c0_aa === 3 || c0_ab === 3 || c0_ac === 3 || c0_ad === 3 ||
        c0_a === 5 || c0_b === 5 || c0_c === 5 || c0_d === 5 || c0_c === 12 || c0_aa === 5 || c0_ab === 5 || c0_ac === 5 || c0_ad === 5 ||
        c0_c === 14 || c0_ac === 6 ||
        c1_a === 3 || c1_b === 3 || c1_c === 3 || c1_d === 3 || c1_c === 10 || c1_aa === 3 || c1_ab === 3 || c1_ac === 3 || c1_ad === 3 ||
        c1_a === 5 || c1_b === 5 || c1_c === 5 || c1_d === 5 || c1_c === 12 || c1_aa === 5 || c1_ab === 5 || c1_ac === 5 || c1_ad === 5 ||
        c1_c === 14 || c1_ac === 6;
      useP14 = useP14 || p0m === 2 || m0m === 2 || fp === 2 || fm === 2 || c0_b === 7 || c0_c === 15 || c1_b === 7 || c1_c === 15;
      useKey = c0_b === 6 || c0_c === 6 || c1_b === 6 || c1_c === 6;
      useNoise = useNoise || c0_a === 7 || c1_a === 7;
    } else if (cycleMode === 0) {
      useT0 = c1_a === 1 || c1_b === 1 || c1_c === 1 || c1_d === 1 || c1_c === 8 || c1_aa === 1 || c1_ab === 1 || c1_ac === 1 || c1_ad === 1;
      useT1 = c1_a === 2 || c1_b === 2 || c1_c === 2 || c1_d === 2 || c1_c === 9 || c1_aa === 2 || c1_ab === 2 || c1_ac === 2 || c1_ad === 2;
      useLod = useLod || c1_c === 13 || c1_ac === 0;
      useShade = useShade ||
        c1_a === 4 || c1_b === 4 || c1_c === 4 || c1_d === 4 || c1_c === 11 || c1_aa === 4 || c1_ab === 4 || c1_ac === 4 || c1_ad === 4;
      const fp = (om1 >>> 30) & 3, fa = (om1 >>> 26) & 3, fm = (om1 >>> 22) & 3;
      useP13 = useP13 || useLod ||
        fp === 3 || fm === 3 || fa === 1 ||
        c1_a === 3 || c1_b === 3 || c1_c === 3 || c1_d === 3 || c1_c === 10 || c1_aa === 3 || c1_ab === 3 || c1_ac === 3 || c1_ad === 3 ||
        c1_a === 5 || c1_b === 5 || c1_c === 5 || c1_d === 5 || c1_c === 12 || c1_aa === 5 || c1_ab === 5 || c1_ac === 5 || c1_ad === 5 ||
        c1_c === 14 || c1_ac === 6;
      useP14 = useP14 || fp === 2 || fm === 2 || c1_b === 7 || c1_c === 15;
      useKey = c1_b === 6 || c1_c === 6;
      useNoise = useNoise || c1_a === 7;
    }
    cachedUsageFlags =
      (useT0 ? 1 : 0) |
      (useT1 ? 2 : 0) |
      (useLod ? 4 : 0) |
      (useShade ? 8 : 0) |
      (useP13 ? 16 : 0) |
      (useP14 ? 32 : 0) |
      (useKey ? 64 : 0) |
      (useNoise ? 128 : 0);
    usageDirty = false;
    return cachedUsageFlags;
  }

  // Hoisted zero-GC triangle edge & band helpers (avoids 3 heap closure allocations per triangle!)
  function evalEdge(base: number, ds: number, slope: number): number {
    return ((((base + Math.imul(ds, slope)) | 0) << 5) >> 5) / 32768.0;
  }
  function evalRawWrapped(base: number, ds: number, slope: number): boolean {
    const raw = base + ds * slope;
    return raw >= 0x400_0000 || raw < -0x400_0000;
  }
  function emitLinearBand(
    ya: number, yb: number, lower: boolean,
    xh: number, dxhdy: number, yhBase: number,
    xm: number, dxmdy: number, xl: number, dxldy: number, yMidSub: number,
    scXMin: number, scXMax: number, pIdx: number,
  ): void {
    const h = yb - ya;
    if (h <= 0) return;
    const s0a = ya * 4, s0b = s0a + 3;
    const s1a = (yb - 1) * 4, s1b = s1a + 3;
    const ob = lower ? xl : xm;
    const os = lower ? dxldy : dxmdy;
    const oRef = lower ? yMidSub : yhBase;
    if (
      evalRawWrapped(xh, s0a - yhBase, dxhdy) ||
      evalRawWrapped(xh, s1b - yhBase, dxhdy) ||
      evalRawWrapped(ob, s0a - oRef, os) ||
      evalRawWrapped(ob, s1b - oRef, os)
    ) {
      emitQuad(scXMin, scXMax, ya, yb, pIdx);
      return;
    }
    const t0 = evalEdge(xh, s0a - yhBase, dxhdy);
    const t1 = evalEdge(xh, s0b - yhBase, dxhdy);
    const t2 = evalEdge(ob, s0a - oRef, os);
    const t3 = evalEdge(ob, s0b - oRef, os);
    const lT = Math.min(t0, t1, t2, t3), rT = Math.max(t0, t1, t2, t3);
    if (h === 1) {
      if (rT + 1 < scXMin || lT - 1 > scXMax) return;
      const qx0 = Math.max(scXMin, Math.floor(lT) - 1);
      const qx1 = Math.min(scXMax, Math.ceil(rT) + 1);
      emitQuad(qx0, qx1, ya, yb, pIdx);
      return;
    }
    const b0 = evalEdge(xh, s1a - yhBase, dxhdy);
    const b1 = evalEdge(xh, s1b - yhBase, dxhdy);
    const b2 = evalEdge(ob, s1a - oRef, os);
    const b3 = evalEdge(ob, s1b - oRef, os);
    const lB = Math.min(b0, b1, b2, b3), rB = Math.max(b0, b1, b2, b3);
    if (Math.max(rT, rB) + 1 < scXMin || Math.min(lT, lB) - 1 > scXMax) return;
    if (h <= 3) {
      const qx0 = Math.max(scXMin, Math.floor(Math.min(lT, lB)) - 1);
      const qx1 = Math.min(scXMax, Math.ceil(Math.max(rT, rB)) + 1);
      emitQuad(qx0, qx1, ya, yb, pIdx);
    } else {
      emitConservativeTrapezoid(lT, rT, ya, lB, rB, yb, pIdx);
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

  // Active primitive's exact affine vertex-Z state (pre-scaled by 1/2^31 once per primitive)
  const INV_Z_SCALE = 1.0 / 2147483648.0;
  let curZAffine = false;
  let curZConstNdc = 0.0;
  let curZBaseS = 0.0;
  let curZDxS = 0.0;
  let curZDyS = 0.0;
  let curZDecalBias = 0.0;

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

  function emitPolyFanConstZ(
    n: number,
    xs: Float64Array,
    ys: Float64Array,
    zNdc: number,
    pIdx: number,
  ): void {
    if (n < 3) return;
    let o = vertCount * 4;
    const x0 = xs[0], y0 = ys[0];
    for (let k = 1; k < n - 1; k++) {
      vertBuf[o++] = x0; vertBuf[o++] = y0; vertBuf[o++] = zNdc; vertBuf[o++] = pIdx;
      vertBuf[o++] = xs[k]; vertBuf[o++] = ys[k]; vertBuf[o++] = zNdc; vertBuf[o++] = pIdx;
      vertBuf[o++] = xs[k + 1]; vertBuf[o++] = ys[k + 1]; vertBuf[o++] = zNdc; vertBuf[o++] = pIdx;
      vertCount += 3;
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
    let o = vertCount * 4;
    const x0 = xs[0], y0 = ys[0];
    const z0 = (ds[0] - decalBias) * 2.0 - 1.0;
    for (let k = 1; k < n - 1; k++) {
      const z1 = (ds[k] - decalBias) * 2.0 - 1.0;
      const z2 = (ds[k + 1] - decalBias) * 2.0 - 1.0;
      vertBuf[o++] = x0; vertBuf[o++] = y0; vertBuf[o++] = z0; vertBuf[o++] = pIdx;
      vertBuf[o++] = xs[k]; vertBuf[o++] = ys[k]; vertBuf[o++] = z1; vertBuf[o++] = pIdx;
      vertBuf[o++] = xs[k + 1]; vertBuf[o++] = ys[k + 1]; vertBuf[o++] = z2; vertBuf[o++] = pIdx;
      vertCount += 3;
    }
  }

  // Emit a 4-vertex convex screen-space quad/trapezoid with exact N64 affine vertex Z.
  // 98%-99.5% of triangles take the zero-overhead fast path (6 vertices, exact affine depth).
  // Rare horizon/near-plane triangles whose hull vertices exit [decalBias, MAX_DEPTH] are split
  // into up to 3 strictly disjoint convex sub-polygons so every fragment matches N64 clamp_z
  // using 100% fixed-function hardware depth interpolation (zero gl_FragDepth!).
  function emitConvQuad(
    x0l: number, x0r: number, y0: number,
    x1r: number, x1l: number, y1: number,
    pIdx: number,
  ): void {
    if (!curZAffine) {
      const z = curZConstNdc;
      let o = vertCount * 4;
      vertBuf[o++] = x0l; vertBuf[o++] = y0; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x0r; vertBuf[o++] = y0; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1r; vertBuf[o++] = y1; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x0l; vertBuf[o++] = y0; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1r; vertBuf[o++] = y1; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1l; vertBuf[o++] = y1; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertCount += 6;
      return;
    }
    const d0 = curZBaseS + x0l * curZDxS + y0 * curZDyS;
    const d1 = curZBaseS + x0r * curZDxS + y0 * curZDyS;
    const d2 = curZBaseS + x1r * curZDxS + y1 * curZDyS;
    const d3 = curZBaseS + x1l * curZDxS + y1 * curZDyS;
    const zLo = curZDecalBias;
    const zHi = MAX_DEPTH;
    const minD = Math.min(d0, d1, d2, d3);
    const maxD = Math.max(d0, d1, d2, d3);

    if (minD >= zLo && maxD <= zHi) {
      const z0 = (d0 - zLo) * 2.0 - 1.0;
      const z1 = (d1 - zLo) * 2.0 - 1.0;
      const z2 = (d2 - zLo) * 2.0 - 1.0;
      const z3 = (d3 - zLo) * 2.0 - 1.0;
      let o = vertCount * 4;
      vertBuf[o++] = x0l; vertBuf[o++] = y0; vertBuf[o++] = z0; vertBuf[o++] = pIdx;
      vertBuf[o++] = x0r; vertBuf[o++] = y0; vertBuf[o++] = z1; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1r; vertBuf[o++] = y1; vertBuf[o++] = z2; vertBuf[o++] = pIdx;
      vertBuf[o++] = x0l; vertBuf[o++] = y0; vertBuf[o++] = z0; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1r; vertBuf[o++] = y1; vertBuf[o++] = z2; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1l; vertBuf[o++] = y1; vertBuf[o++] = z3; vertBuf[o++] = pIdx;
      vertCount += 6;
      return;
    }
    if (maxD <= zLo || minD >= zHi) {
      const z = maxD <= zLo ? -1.0 : Math.max(0.0, zHi - zLo) * 2.0 - 1.0;
      let o = vertCount * 4;
      vertBuf[o++] = x0l; vertBuf[o++] = y0; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x0r; vertBuf[o++] = y0; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1r; vertBuf[o++] = y1; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x0l; vertBuf[o++] = y0; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1r; vertBuf[o++] = y1; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertBuf[o++] = x1l; vertBuf[o++] = y1; vertBuf[o++] = z; vertBuf[o++] = pIdx;
      vertCount += 6;
      return;
    }

    polyX[0] = x0l; polyY[0] = y0; polyD[0] = d0;
    polyX[1] = x0r; polyY[1] = y0; polyD[1] = d1;
    polyX[2] = x1r; polyY[2] = y1; polyD[2] = d2;
    polyX[3] = x1l; polyY[3] = y1; polyD[3] = d3;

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

  function emitQuad(x0: number, x1: number, y0: number, y1: number, pIdx: number): void {
    if (x1 <= x0 || y1 <= y0) return;
    emitConvQuad(x0, x1, y0, x1, x0, y1, pIdx);
  }

  function emitConservativeTrapezoid(
    lTop: number, rTop: number, y0: number,
    lBot: number, rBot: number, y1: number,
    pIdx: number,
  ): void {
    const h = y1 - y0;
    if (h <= 0) return;
    // Extrapolate exact scanline-center hull from [y0 + 0.5 .. y1 - 0.5] out to [y0 .. y1]
    // so gl_FragCoord.y = y + 0.5 is guaranteed to cover [lTop..rTop] at y0 and [lBot..rBot] at y1-1.
    let x0l: number, x0r: number, x1l: number, x1r: number;
    if (h === 1) {
      x0l = x1l = Math.floor(Math.min(lTop, lBot)) - 1;
      x0r = x1r = Math.ceil(Math.max(rTop, rBot)) + 1;
    } else {
      const sl = (lBot - lTop) / (h - 1);
      const sr = (rBot - rTop) / (h - 1);
      x0l = Math.floor(lTop - 0.5 * sl) - 1;
      x1l = Math.floor(lBot + 0.5 * sl) - 1;
      x0r = Math.ceil(rTop - 0.5 * sr) + 1;
      x1r = Math.ceil(rBot + 0.5 * sr) + 1;
    }
    emitConvQuad(x0l, x0r, y0, x1r, x1l, y1, pIdx);
  }

  function queueDrawPrimitive(
    xh: number, xm: number, xl: number, dxhdy: number,
    dxmdy: number, dxldy: number, yh: number, ym: number, yl: number,
    flags: number, tile: number,
    rgba: Int32Array, drgbaDx: Int32Array, drgbaDe: Int32Array, drgbaDy: Int32Array,
    stzw: Int32Array, dstzwDx: Int32Array, dstzwDe: Int32Array, dstzwDy: Int32Array,
    isRect: boolean,
    picture = 0,
  ): void {
    if (!activeColor) return;
    if (ym < (yh & ~3)) ym = 0x7fff;
    if (((sc1 >>> 25) & 1) !== 0) {
      flags |= 8;
      if (((sc1 >>> 24) & 1) !== 0) flags |= 16;
    }
    if (isRect) flags |= 32;
    const cycleMode = (om0 >>> 20) & 3;
    if (cycleMode >= 2) flags |= 64;
    const scXlo = (sc0 >>> 12) & 0xfff;
    const scYlo = sc0 & 0xfff;
    const scXhi = (sc1 >>> 12) & 0xfff;
    const scYhi = sc1 & 0xfff;
    const minLine = Math.max(yh, scYlo) >> 2;
    const maxLine = (Math.min(yl, scYhi) - 1) >> 2;
    if (maxLine < minLine || scXhi <= scXlo) return;

    const pKey = currentPipelineKey();
    if (primCount >= maxPrims || vertCount + 96 > maxVerts) {
      flushDraws(true);
    } else if (curPipelineKey >= 0 && pKey !== curPipelineKey) {
      closeOpenSegment();
      if (segLen >= MAX_SEGS - 1) {
        flushDraws(false);
      }
    }
    curPipelineKey = pKey;

    const usageFlags = getUsageFlags(cycleMode);
    const needsTex = picture === 0 && (cycleMode === 2 || (usageFlags & 3) !== 0);
    if (needsTex) {
      ensureTmemAndTiles();
      curPipelineKey = pKey;
    }
    const pIdx = primCount++;
    const o = pIdx * 64;

    primBuf[o + 0] = xh;
    primBuf[o + 1] = xm;
    primBuf[o + 2] = xl;
    primBuf[o + 3] = dxhdy;

    primBuf[o + 4] = dxmdy;
    primBuf[o + 5] = dxldy;
    primBuf[o + 6] = yh;
    primBuf[o + 7] = ym;

    const hwBlend = (pKey >>> 4) & 7;
    primBuf[o + 8] = yl;
    primBuf[o + 9] = (flags & 0xff) | ((tile & 0x3f) << 8) | (((needsTex ? curTmemRow : 0) & 0x3ff) << 16);
    primBuf[o + 10] = needsTex ? curTileSetRow : 0;
    primBuf[o + 11] = (usageFlags & 0xff) | (hwBlend << 8) | (picture << 16);

    primBuf[o + 12] = scXlo;
    primBuf[o + 13] = scYlo;
    primBuf[o + 14] = scXhi;
    primBuf[o + 15] = scYhi;

    if ((usageFlags & 8) !== 0) {
      primBuf[o + 16] = rgba[0]; primBuf[o + 17] = rgba[1]; primBuf[o + 18] = rgba[2]; primBuf[o + 19] = rgba[3];
      primBuf[o + 20] = drgbaDx[0]; primBuf[o + 21] = drgbaDx[1]; primBuf[o + 22] = drgbaDx[2]; primBuf[o + 23] = drgbaDx[3];
      primBuf[o + 24] = drgbaDe[0]; primBuf[o + 25] = drgbaDe[1]; primBuf[o + 26] = drgbaDe[2]; primBuf[o + 27] = drgbaDe[3];
      primBuf[o + 28] = drgbaDy[0]; primBuf[o + 29] = drgbaDy[1]; primBuf[o + 30] = drgbaDy[2]; primBuf[o + 31] = drgbaDy[3];
    }
    if (cycleMode === 2 || (usageFlags & 7) !== 0) {
      primBuf[o + 32] = stzw[0]; primBuf[o + 33] = stzw[1]; primBuf[o + 35] = stzw[3];
      primBuf[o + 36] = dstzwDx[0]; primBuf[o + 37] = dstzwDx[1]; primBuf[o + 39] = dstzwDx[3];
      primBuf[o + 40] = dstzwDe[0]; primBuf[o + 41] = dstzwDe[1]; primBuf[o + 43] = dstzwDe[3];
      primBuf[o + 44] = dstzwDy[0]; primBuf[o + 45] = dstzwDy[1]; primBuf[o + 47] = dstzwDy[3];
    }

    primBuf[o + 48] = om0 | 0;
    primBuf[o + 49] = om1 | 0;
    primBuf[o + 50] = comb0 | 0;
    primBuf[o + 51] = comb1 | 0;

    if ((usageFlags & 16) !== 0) {
      primBuf[o + 52] = primHi | 0;
      primBuf[o + 53] = primLo | 0;
      primBuf[o + 54] = env | 0;
      primBuf[o + 55] = fog | 0;
    }

    if (cycleMode === 3 || (usageFlags & 32) !== 0) {
      primBuf[o + 56] = blend | 0;
      primBuf[o + 57] = fill | 0;
      primBuf[o + 58] = convLo | 0;
      primBuf[o + 59] = convHi | 0;
    }

    const zMode = (om1 >>> 10) & 3;
    if ((usageFlags & 64) !== 0) {
      primBuf[o + 60] = keyGbLo | 0;
      primBuf[o + 61] = keyRLo | 0;
    }
    if ((usageFlags & 128) !== 0) {
      primBuf[o + 62] = rdpPrims | 0;
    }

    // Configure exact affine hardware vertex Z for this primitive (zero gl_FragDepth in FS_RDP!).
    const zActive = (pKey & 3) !== 0;
    if (!zActive) {
      curZAffine = false;
      curZConstNdc = 0.0;
    } else {
      pendingDrawsUsedDepth = true;
      pendingDepthTarget = activeDepth;
      const decalBias =
        zMode === 3
          ? Math.max(Math.min(Math.abs(dstzwDx[2] >> 13) + Math.abs(dstzwDy[2] >> 13), 128), 16) / 262144.0
          : 0.0;
      const primDepthMode = ((om1 >>> 2) & 1) !== 0;
      const z0Unwrapped = stzw[2] < -0x40000000 ? stzw[2] + 4294967296.0 : stzw[2];
      if (primDepthMode || isRect || (dstzwDx[2] === 0 && dstzwDe[2] === 0 && dstzwDy[2] === 0)) {
        const zVal = primDepthMode
          ? ((primDepth >>> 16) & 0x7fff) << 3
          : Math.max(0, Math.min(0x3ffff, Math.floor(z0Unwrapped / 8192.0)));
        const depth = Math.max(0.0, Math.min(MAX_DEPTH, zVal / 262144.0) - decalBias);
        curZAffine = false;
        curZConstNdc = depth * 2.0 - 1.0;
      } else {
        const doOff = (flags & 2) !== 0;
        const deh = dstzwDe[2] & ~0x1ff;
        const dyh = dstzwDy[2] & ~0x1ff;
        const diffZ = doOff ? deh - (deh >> 2) - dyh + (dyh >> 2) : 0;
        const zOrig = z0Unwrapped + diffZ;
        const zRefX = (xh + (doOff ? 3 * dxhdy : 0)) / 32768.0;
        const zRefY = yh >> 2;
        const zDx = dstzwDx[2];
        const zDy = dstzwDe[2] - (dxhdy / 8192.0) * zDx;
        curZAffine = true;
        curZBaseS = (zOrig - zRefX * zDx - zRefY * zDy) * INV_Z_SCALE;
        curZDxS = zDx * INV_Z_SCALE;
        curZDyS = zDy * INV_Z_SCALE;
        curZDecalBias = decalBias;
      }
    }

    const scXMin = Math.max(0, scXlo >> 2);
    const scXMax = Math.min(activeColor.width, (scXhi + 3) >> 2);
    const yTop = Math.max(0, minLine);
    const yBot = Math.min(activeColor.height, maxLine + 1);

    if (isRect) {
      const rx0 = Math.max(scXMin, (xh >> 15) - 1);
      const rx1 = Math.min(scXMax, (xl >> 15) + 2);
      emitQuad(rx0, rx1, yTop, yBot, pIdx);
    } else {
      const yhBase = yh & ~3;
      const yMidSub = ym;
      // Split [yTop .. yBot) into pairwise-disjoint integer scanline bands at yMid = ym >> 2
      // so XLU triangles never double-blend on the knee scanline.
      const yMidLine = yMidSub >> 2;
      const uEnd = Math.min(yBot, Math.max(yTop, yMidLine));
      if (uEnd > yTop) {
        emitLinearBand(yTop, uEnd, false, xh, dxhdy, yhBase, xm, dxmdy, xl, dxldy, yMidSub, scXMin, scXMax, pIdx);
      }
      if (yMidLine >= yTop && yMidLine < yBot) {
        // Knee scanline [yMidLine .. yMidLine + 1): evaluate exact 4 sublines
        let mMin = Infinity, mMax = -Infinity;
        let wrapped = false;
        const baseSub = yMidLine * 4;
        for (let k = 0; k < 4; k++) {
          const ys = baseSub + k;
          const lower = ys >= yMidSub;
          const ob = lower ? xl : xm;
          const os = lower ? dxldy : dxmdy;
          const oRef = lower ? yMidSub : yhBase;
          if (evalRawWrapped(xh, ys - yhBase, dxhdy) || evalRawWrapped(ob, ys - oRef, os)) {
            wrapped = true;
            break;
          }
          const xhv = evalEdge(xh, ys - yhBase, dxhdy);
          const xov = evalEdge(ob, ys - oRef, os);
          if (xhv < mMin) mMin = xhv;
          if (xhv > mMax) mMax = xhv;
          if (xov < mMin) mMin = xov;
          if (xov > mMax) mMax = xov;
        }
        if (wrapped) {
          emitQuad(scXMin, scXMax, yMidLine, yMidLine + 1, pIdx);
        } else {
          const qx0 = Math.max(scXMin, Math.floor(mMin) - 1);
          const qx1 = Math.min(scXMax, Math.ceil(mMax) + 1);
          emitQuad(qx0, qx1, yMidLine, yMidLine + 1, pIdx);
        }
      }
      const lStart = Math.max(yTop, Math.min(yBot, yMidLine + 1));
      if (yBot > lStart) {
        emitLinearBand(lStart, yBot, true, xh, dxhdy, yhBase, xm, dxmdy, xl, dxldy, yMidSub, scXMin, scXMax, pIdx);
      }
    }
    stats.draws++;
  }

  // Reusable scratch arrays for triangle/rect attribute decode
  const tmpRgba = new Int32Array(4);
  const tmpDrDx = new Int32Array(4);
  const tmpDrDe = new Int32Array(4);
  const tmpDrDy = new Int32Array(4);
  const tmpStzw = new Int32Array(4);
  const tmpDsDx = new Int32Array(4);
  const tmpDsDe = new Int32Array(4);
  const tmpDsDy = new Int32Array(4);

  // Direct-to-primBuf triangle fast path (kept out of `executeBatch` so V8 keeps switch dispatch hot).
  function queueTriangleFromPacket(
    u32: Uint32Array,
    i: number,
    op: number,
    w0: number,
    w1: number,
    cBase: number,
    zBase: number,
    hasZ: boolean,
    fbW: number,
    batchRows: number,
    targetBound: boolean,
    picture = 0,
  ): boolean {
    const yl = sext14(w0);
    const yh = sext14(w1);
    const scXlo = (sc0 >>> 12) & 0xfff;
    const scYlo = sc0 & 0xfff;
    const scXhi = (sc1 >>> 12) & 0xfff;
    const scYhi = sc1 & 0xfff;
    const minLine = Math.max(yh, scYlo) >> 2;
    const maxLine = (Math.min(yl, scYhi) - 1) >> 2;
    if (maxLine < minLine || scXhi <= scXlo) return targetBound;

    if (!targetBound) {
      bindTarget(cBase, zBase, hasZ, fbW, batchRows);
      targetBound = true;
    }
    if (!activeColor) return targetBound;

    const w2 = u32[(i + 1) * 2 + 1], w3 = u32[(i + 1) * 2];
    const w4 = u32[(i + 2) * 2 + 1], w5 = u32[(i + 2) * 2];
    const w6 = u32[(i + 3) * 2 + 1], w7 = u32[(i + 3) * 2];
    const triCycle = (om0 >>> 20) & 3;
    const copy = triCycle === 2;
    const triUsage = getUsageFlags(triCycle);
    const flip = (w0 & 0x80_0000) !== 0;
    const signDxhdy = (w5 & 0x8000_0000) !== 0;
    let flags = (flip ? 1 : 0) | (flip === signDxhdy ? 2 : 0) | (copy ? 4 : 0);
    if (((sc1 >>> 25) & 1) !== 0) {
      flags |= 8;
      if (((sc1 >>> 24) & 1) !== 0) flags |= 16;
    }
    if (triCycle >= 2) flags |= 64;
    const tile = (w0 >>> 16) & 63;
    let ym = sext14(w1 >>> 16);
    if (ym < (yh & ~3)) ym = 0x7fff;
    const xl = sext28(w2) >> 1;
    const xh = sext28(w4) >> 1;
    const xm = sext28(w6) >> 1;
    const dxldy = sext28(w3 >>> 2) >> 1;
    const dxhdy = sext28(w5 >>> 2) >> 1;
    const dxmdy = sext28(w7 >>> 2) >> 1;

    const pKey = currentPipelineKey();
    if (primCount >= maxPrims || vertCount + 96 > maxVerts) {
      flushDraws(true);
    } else if (curPipelineKey >= 0 && pKey !== curPipelineKey) {
      closeOpenSegment();
      if (segLen >= MAX_SEGS - 1) {
        flushDraws(false);
      }
    }
    curPipelineKey = pKey;
    const needsTex = picture === 0 && (copy || (triUsage & 3) !== 0);
    if (needsTex) {
      ensureTmemAndTiles();
      curPipelineKey = pKey;
    }

    const pIdx = primCount++;
    const o = pIdx * 64;
    const hwBlend = (pKey >>> 4) & 7;
    primBuf[o + 0] = xh;
    primBuf[o + 1] = xm;
    primBuf[o + 2] = xl;
    primBuf[o + 3] = dxhdy;
    primBuf[o + 4] = dxmdy;
    primBuf[o + 5] = dxldy;
    primBuf[o + 6] = yh;
    primBuf[o + 7] = ym;
    primBuf[o + 8] = yl;
    primBuf[o + 9] = (flags & 0xff) | ((tile & 0x3f) << 8) | (((needsTex ? curTmemRow : 0) & 0x3ff) << 16);
    primBuf[o + 10] = needsTex ? curTileSetRow : 0;
    primBuf[o + 11] = (triUsage & 0xff) | (hwBlend << 8) | (picture << 16);
    primBuf[o + 12] = scXlo;
    primBuf[o + 13] = scYlo;
    primBuf[o + 14] = scXhi;
    primBuf[o + 15] = scYhi;

    let at = i + 4;
    if ((op & 4) !== 0) {
      if ((triUsage & 8) !== 0) {
        const a0 = u32[at * 2 + 1], a1 = u32[at * 2];
        const a2 = u32[(at + 1) * 2 + 1], a3 = u32[(at + 1) * 2];
        const a4 = u32[(at + 2) * 2 + 1], a5 = u32[(at + 2) * 2];
        const a6 = u32[(at + 3) * 2 + 1], a7 = u32[(at + 3) * 2];
        const a8 = u32[(at + 4) * 2 + 1], a9 = u32[(at + 4) * 2];
        const a10 = u32[(at + 5) * 2 + 1], a11 = u32[(at + 5) * 2];
        const a12 = u32[(at + 6) * 2 + 1], a13 = u32[(at + 6) * 2];
        const a14 = u32[(at + 7) * 2 + 1], a15 = u32[(at + 7) * 2];
        primBuf[o + 16] = (a0 & 0xffff_0000) | (a4 >>> 16);
        primBuf[o + 17] = (a0 << 16) | (a4 & 0xffff);
        primBuf[o + 18] = (a1 & 0xffff_0000) | (a5 >>> 16);
        primBuf[o + 19] = (a1 << 16) | (a5 & 0xffff);
        primBuf[o + 20] = (a2 & 0xffff_0000) | (a6 >>> 16);
        primBuf[o + 21] = (a2 << 16) | (a6 & 0xffff);
        primBuf[o + 22] = (a3 & 0xffff_0000) | (a7 >>> 16);
        primBuf[o + 23] = (a3 << 16) | (a7 & 0xffff);
        primBuf[o + 24] = (a8 & 0xffff_0000) | (a12 >>> 16);
        primBuf[o + 25] = (a8 << 16) | (a12 & 0xffff);
        primBuf[o + 26] = (a9 & 0xffff_0000) | (a13 >>> 16);
        primBuf[o + 27] = (a9 << 16) | (a13 & 0xffff);
        primBuf[o + 28] = (a10 & 0xffff_0000) | (a14 >>> 16);
        primBuf[o + 29] = (a10 << 16) | (a14 & 0xffff);
        primBuf[o + 30] = (a11 & 0xffff_0000) | (a15 >>> 16);
        primBuf[o + 31] = (a11 << 16) | (a15 & 0xffff);
      }
      at += 8;
    } else if ((triUsage & 8) !== 0) {
      for (let k = 16; k < 32; k++) primBuf[o + k] = 0;
    }
    if ((op & 2) !== 0) {
      if (copy || (triUsage & 7) !== 0) {
        const a0 = u32[at * 2 + 1], a1 = u32[at * 2];
        const a2 = u32[(at + 1) * 2 + 1], a3 = u32[(at + 1) * 2];
        const a4 = u32[(at + 2) * 2 + 1], a5 = u32[(at + 2) * 2];
        const a6 = u32[(at + 3) * 2 + 1], a7 = u32[(at + 3) * 2];
        const a8 = u32[(at + 4) * 2 + 1], a9 = u32[(at + 4) * 2];
        const a10 = u32[(at + 5) * 2 + 1], a11 = u32[(at + 5) * 2];
        const a12 = u32[(at + 6) * 2 + 1], a13 = u32[(at + 6) * 2];
        const a14 = u32[(at + 7) * 2 + 1], a15 = u32[(at + 7) * 2];
        primBuf[o + 32] = (a0 & 0xffff_0000) | (a4 >>> 16);
        primBuf[o + 33] = (a0 << 16) | (a4 & 0xffff);
        primBuf[o + 35] = (a1 & 0xffff_0000) | (a5 >>> 16);
        primBuf[o + 36] = (a2 & 0xffff_0000) | (a6 >>> 16);
        primBuf[o + 37] = (a2 << 16) | (a6 & 0xffff);
        primBuf[o + 39] = (a3 & 0xffff_0000) | (a7 >>> 16);
        primBuf[o + 40] = (a8 & 0xffff_0000) | (a12 >>> 16);
        primBuf[o + 41] = (a8 << 16) | (a12 & 0xffff);
        primBuf[o + 43] = (a9 & 0xffff_0000) | (a13 >>> 16);
        primBuf[o + 44] = (a10 & 0xffff_0000) | (a14 >>> 16);
        primBuf[o + 45] = (a10 << 16) | (a14 & 0xffff);
        primBuf[o + 47] = (a11 & 0xffff_0000) | (a15 >>> 16);
      }
      at += 8;
    } else if (copy || (triUsage & 7) !== 0) {
      primBuf[o + 32] = 0; primBuf[o + 33] = 0; primBuf[o + 35] = 0;
      primBuf[o + 36] = 0; primBuf[o + 37] = 0; primBuf[o + 39] = 0;
      primBuf[o + 40] = 0; primBuf[o + 41] = 0; primBuf[o + 43] = 0;
      primBuf[o + 44] = 0; primBuf[o + 45] = 0; primBuf[o + 47] = 0;
    }

    primBuf[o + 48] = om0 | 0;
    primBuf[o + 49] = om1 | 0;
    primBuf[o + 50] = comb0 | 0;
    primBuf[o + 51] = comb1 | 0;
    if ((triUsage & 16) !== 0) {
      primBuf[o + 52] = primHi | 0;
      primBuf[o + 53] = primLo | 0;
      primBuf[o + 54] = env | 0;
      primBuf[o + 55] = fog | 0;
    }
    if (triCycle === 3 || (triUsage & 32) !== 0) {
      primBuf[o + 56] = blend | 0;
      primBuf[o + 57] = fill | 0;
      primBuf[o + 58] = convLo | 0;
      primBuf[o + 59] = convHi | 0;
    }
    if ((triUsage & 64) !== 0) {
      primBuf[o + 60] = keyGbLo | 0;
      primBuf[o + 61] = keyRLo | 0;
    }
    if ((triUsage & 128) !== 0) {
      primBuf[o + 62] = rdpPrims | 0;
    }

    const zActive = (pKey & 3) !== 0;
    if (!zActive) {
      curZAffine = false;
      curZConstNdc = 0.0;
    } else {
      pendingDrawsUsedDepth = true;
      pendingDepthTarget = activeDepth;
      const z0i = (op & 1) !== 0 ? (u32[at * 2 + 1] | 0) : 0;
      const dzDx = (op & 1) !== 0 ? (u32[at * 2] | 0) : 0;
      const dzDe = (op & 1) !== 0 ? (u32[(at + 1) * 2 + 1] | 0) : 0;
      const dzDy = (op & 1) !== 0 ? (u32[(at + 1) * 2] | 0) : 0;
      const zMode = (om1 >>> 10) & 3;
      const decalBias =
        zMode === 3
          ? Math.max(Math.min(Math.abs(dzDx >> 13) + Math.abs(dzDy >> 13), 128), 16) / 262144.0
          : 0.0;
      const primDepthMode = ((om1 >>> 2) & 1) !== 0;
      const z0Unwrapped = z0i < -0x40000000 ? z0i + 4294967296.0 : z0i;
      if (primDepthMode || (dzDx === 0 && dzDe === 0 && dzDy === 0)) {
        const zVal = primDepthMode
          ? ((primDepth >>> 16) & 0x7fff) << 3
          : Math.max(0, Math.min(0x3ffff, Math.floor(z0Unwrapped / 8192.0)));
        const depth = Math.max(0.0, Math.min(MAX_DEPTH, zVal / 262144.0) - decalBias);
        curZAffine = false;
        curZConstNdc = depth * 2.0 - 1.0;
      } else {
        const doOff = (flags & 2) !== 0;
        const deh = dzDe & ~0x1ff;
        const dyh = dzDy & ~0x1ff;
        const diffZ = doOff ? deh - (deh >> 2) - dyh + (dyh >> 2) : 0;
        const zOrig = z0Unwrapped + diffZ;
        const zRefX = (xh + (doOff ? 3 * dxhdy : 0)) / 32768.0;
        const zRefY = yh >> 2;
        const zDy = dzDe - (dxhdy / 8192.0) * dzDx;
        curZAffine = true;
        curZBaseS = (zOrig - zRefX * dzDx - zRefY * zDy) * INV_Z_SCALE;
        curZDxS = dzDx * INV_Z_SCALE;
        curZDyS = zDy * INV_Z_SCALE;
        curZDecalBias = decalBias;
      }
    }

    const scXMin = Math.max(0, scXlo >> 2);
    const scXMax = Math.min(activeColor.width, (scXhi + 3) >> 2);
    const yTop = Math.max(0, minLine);
    const yBot = Math.min(activeColor.height, maxLine + 1);
    const yhBase = yh & ~3;
    const yMidSub = ym;
    const yMidLine = yMidSub >> 2;
    const uEnd = Math.min(yBot, Math.max(yTop, yMidLine));
    if (uEnd > yTop) {
      emitLinearBand(yTop, uEnd, false, xh, dxhdy, yhBase, xm, dxmdy, xl, dxldy, yMidSub, scXMin, scXMax, pIdx);
    }
    if (yMidLine >= yTop && yMidLine < yBot) {
      let mMin = Infinity, mMax = -Infinity;
      let wrapped = false;
      const baseSub = yMidLine * 4;
      for (let k = 0; k < 4; k++) {
        const ys = baseSub + k;
        const lower = ys >= yMidSub;
        const ob = lower ? xl : xm;
        const os = lower ? dxldy : dxmdy;
        const oRef = lower ? yMidSub : yhBase;
        if (evalRawWrapped(xh, ys - yhBase, dxhdy) || evalRawWrapped(ob, ys - oRef, os)) {
          wrapped = true;
          break;
        }
        const xhv = evalEdge(xh, ys - yhBase, dxhdy);
        const xov = evalEdge(ob, ys - oRef, os);
        if (xhv < mMin) mMin = xhv;
        if (xhv > mMax) mMax = xhv;
        if (xov < mMin) mMin = xov;
        if (xov > mMax) mMax = xov;
      }
      if (wrapped) {
        emitQuad(scXMin, scXMax, yMidLine, yMidLine + 1, pIdx);
      } else {
        const qx0 = Math.max(scXMin, Math.floor(mMin) - 1);
        const qx1 = Math.min(scXMax, Math.ceil(mMax) + 1);
        emitQuad(qx0, qx1, yMidLine, yMidLine + 1, pIdx);
      }
    }
    const lStart = Math.max(yTop, Math.min(yBot, yMidLine + 1));
    if (yBot > lStart) {
      emitLinearBand(lStart, yBot, true, xh, dxhdy, yhBase, xm, dxmdy, xl, dxldy, yMidSub, scXMin, scXMax, pIdx);
    }
    stats.draws++;
    return targetBound;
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
    frameSeq++;
    stats.batches++;

    const u32 = new Uint32Array(packetBytes.buffer, packetBytes.byteOffset, totalWords * 2);
    const u16 = new Uint16Array(packetBytes.buffer, packetBytes.byteOffset, totalWords * 4);

    // Check if this batch targets a known Z-buffer for FillRect clear (cBase == zBase or in knownZBases)
    const targetIsKnownZ = !hasZ && (knownZBases.has(cBase) || cBase === maskImage);
    let targetBound = false;

    let i = 0;
    while (i < totalWords) {
      const lo = u32[i * 2];
      const hi = u32[i * 2 + 1];
      const tag = hi >>> 30;
      if (tag === PKT_INIT_STATE) {
        const includeTmem = (lo & 1) !== 0;
        const b = i + 1;
        om1 = u32[b * 2]; om0 = u32[b * 2 + 1];
        comb1 = u32[(b + 1) * 2]; comb0 = u32[(b + 1) * 2 + 1];
        usageDirty = true;
        pipelineKeyDirty = true;
        sc1 = u32[(b + 2) * 2]; sc0 = u32[(b + 2) * 2 + 1];
        primLo = u32[(b + 3) * 2]; primHi = u32[(b + 3) * 2 + 1];
        fog = u32[(b + 4) * 2]; env = u32[(b + 4) * 2 + 1];
        fill = u32[(b + 5) * 2]; blend = u32[(b + 5) * 2 + 1];
        maskImage = u32[(b + 6) * 2]; primDepth = u32[(b + 6) * 2 + 1];
        convLo = u32[(b + 7) * 2]; convHi = u32[(b + 7) * 2 + 1];
        keyGbLo = u32[(b + 8) * 2]; keyGbHi = u32[(b + 8) * 2 + 1];
        keyRLo = u32[(b + 9) * 2]; keyRHi = u32[(b + 9) * 2 + 1];
        // b+10 = tex_image
        colorImageLo = u32[(b + 11) * 2]; colorImageHi = u32[(b + 11) * 2 + 1];
        if (!tilesInitDone) {
          for (let t = 0; t < 8; t++) {
            tilesLo[t] = u32[(b + 12 + t) * 2];
            tilesHi[t] = u32[(b + 12 + t) * 2 + 1];
            tileSzLo[t] = u32[(b + 20 + t) * 2];
            tileSzHi[t] = u32[(b + 20 + t) * 2 + 1];
          }
          tilesDirtyMask = 0xff;
          tilesInitDone = true;
        } else {
          for (let t = 0; t < 8; t++) {
            const tLo = u32[(b + 12 + t) * 2];
            const tHi = u32[(b + 12 + t) * 2 + 1];
            const szLo = u32[(b + 20 + t) * 2];
            const szHi = u32[(b + 20 + t) * 2 + 1];
            if (tilesLo[t] !== tLo || tilesHi[t] !== tHi || tileSzLo[t] !== szLo || tileSzHi[t] !== szHi) {
              tilesLo[t] = tLo;
              tilesHi[t] = tHi;
              tileSzLo[t] = szLo;
              tileSzHi[t] = szHi;
              tilesDirtyMask |= 1 << t;
            }
          }
        }
        rdpPrims = u32[(b + 28) * 2] >>> 0;
        if (includeTmem) {
          if (gpuTmemValid && primCount > primBase) {
            flushDraws(true);
          }
          const tBase = (b + INIT_REG_WORDS) * 4;
          curTmem.set(u16.subarray(tBase, tBase + 2048));
          gpuTmemValid = false;
          tmemDirty = true;
          i += 1 + INIT_REG_WORDS + TMEM_PACKED_WORDS;
        } else {
          i += 1 + INIT_REG_WORDS;
        }
        continue;
      }
      if (tag === PKT_TMEM_PATCH) {
        const tile = (hi >>> 24) & 7;
        const start = (lo >>> 16) & 0xfff;
        const count = lo & 0xfff;
        const dataWords = (count + 3) >>> 2;
        const szLo = u32[(i + 1) * 2];
        const szHi = u32[(i + 1) * 2 + 1];
        if (tileSzLo[tile] !== szLo || tileSzHi[tile] !== szHi) {
          tileSzLo[tile] = szLo;
          tileSzHi[tile] = szHi;
          tilesDirtyMask |= 1 << tile;
        }
        if (count > 0) {
          const sBase = (i + 2) * 4;
          curTmem.set(u16.subarray(sBase, sBase + count), start);
          if (gpuTmemValid) {
            gl.activeTexture(gl.TEXTURE3);
            gl.bindTexture(gl.TEXTURE_2D, liveTmemTex);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, start, 0, count, 1, gl.RED_INTEGER, gl.UNSIGNED_SHORT, curTmem, start);
            gl.bindTexture(gl.TEXTURE_2D, null);
          }
          tmemDirty = true;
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
        const szLo = u32[(i + 1) * 2];
        const szHi = u32[(i + 1) * 2 + 1];
        if (tileSzLo[tile] !== szLo || tileSzHi[tile] !== szHi) {
          tileSzLo[tile] = szLo;
          tileSzHi[tile] = szHi;
          tilesDirtyMask |= 1 << tile;
        }
        const w2Lo = u32[(i + 2) * 2];
        const w2Hi = u32[(i + 2) * 2 + 1];
        const srcFbW = (w2Hi >>> 16) & 0x7ff;
        const tiWidth = w2Hi & 0x7ff;
        const tmemOff = (w2Lo >>> 16) & 0x7ff;
        const tmemStride = w2Lo & 0xfff;
        const w3Lo = u32[(i + 3) * 2];
        const w3Hi = u32[(i + 3) * 2 + 1];
        const width = (w3Hi >>> 16) & 0xfff;
        const height = w3Hi & 0xfff;
        const dxt = w3Lo | 0;

        // Flush queued draws first so same-target R2T (e.g. Mario Tennis 0x3ac000 -> 0x3ac000)
        // samples the up-to-date ColorTarget FBO with zero feedback loop.
        if (primCount > primBase) {
          flushDraws(true);
        }
        let srcTarget = colorTargets.get(`${srcFbBase}:${srcFbW}`);
        if (!srcTarget || !srcTarget.valid) {
          srcTarget = undefined;
          for (const ct of colorTargets.values()) {
            if (ct.valid && ct.cBase === srcFbBase) {
              srcTarget = ct;
              break;
            }
          }
        }
        if (srcTarget && srcTarget.valid && srcFbW > 0 && width > 0 && height > 0) {
          if (!gpuTmemValid) {
            gl.activeTexture(gl.TEXTURE3);
            gl.bindTexture(gl.TEXTURE_2D, liveTmemTex);
            gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 2048, 1, gl.RED_INTEGER, gl.UNSIGNED_SHORT, curTmem, 0);
            gl.bindTexture(gl.TEXTURE_2D, null);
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
          gl.activeTexture(gl.TEXTURE3);
          gl.bindTexture(gl.TEXTURE_2D, srcTarget.tex);
          gl.uniform4i(uF2tP0, srcScale, srcTarget.physW, srcTarget.physH, srcFbW);
          gl.uniform4i(uF2tP1, basePix, tiWidth, tmemOff, tmemStride);
          gl.uniform4i(uF2tP2, width, height, isBlock, dxt);
          setVao(emptyVao);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.bindTexture(gl.TEXTURE_2D, null);
          setFbo(targetBound && activeColor ? activeColor.activeFbo : null);
          if (targetBound && activeColor) setViewport(activeColor.physW, activeColor.physH);
          tmemDirty = true;
          curTmemRow = -1;
        }
        i += FB_TO_TMEM_WORDS;
        continue;
      }
      if (tag !== PKT_RAW) break;

      const op = (hi >>> 24) & 0x3f;
      const need = commandWords(op);
      if (i + need > totalWords) break;

      switch (op) {
        case 0x2a: keyGbLo = lo; keyGbHi = hi; break;
        case 0x2b: keyRLo = lo; keyRHi = hi; break;
        case 0x2c: convLo = lo; convHi = hi; break;
        case 0x2d: sc1 = lo; sc0 = hi; break;
        case 0x2e: primDepth = lo; break;
        case 0x2f:
          if (om1 !== lo || om0 !== hi) {
            om1 = lo; om0 = hi; usageDirty = true; pipelineKeyDirty = true;
          }
          break;
        case 0x32: {
          // Set_Tile_Size: pack identical to sizes_of(w0, w1)
          const tile = (lo >>> 24) & 7;
          const slo = (hi >>> 12) & 0xfff;
          const tlo = hi & 0xfff;
          const shi = (lo >>> 12) & 0xfff;
          const thi = lo & 0xfff;
          const szLo = (slo | (shi << 12) | ((tlo & 0xff) << 24)) >>> 0;
          const szHi = ((tlo >>> 8) | (thi << 4)) >>> 0;
          if (tileSzLo[tile] !== szLo || tileSzHi[tile] !== szHi) {
            tileSzLo[tile] = szLo;
            tileSzHi[tile] = szHi;
            tilesDirtyMask |= 1 << tile;
          }
          break;
        }
        case 0x35: {
          const tile = (lo >>> 24) & 7;
          if (tilesLo[tile] !== lo || tilesHi[tile] !== hi) {
            tilesLo[tile] = lo;
            tilesHi[tile] = hi;
            tilesDirtyMask |= 1 << tile;
          }
          break;
        }
        case 0x37: fill = lo; break;
        case 0x38: fog = lo; break;
        case 0x39: blend = lo; break;
        case 0x3a: primLo = lo; primHi = hi; break;
        case 0x3b: env = lo; break;
        case 0x3c:
          if (comb1 !== lo || comb0 !== hi) {
            comb1 = lo; comb0 = hi; usageDirty = true;
          }
          break;
        case 0x3e: maskImage = lo & 0x00ff_ffff; break;
        case 0x3f: colorImageLo = lo; colorImageHi = hi; break;
        case 0x36: {
          // Fill_Rectangle
          const cycle = (om0 >>> 20) & 3;
          const xl = (hi >>> 12) & 0xfff;
          const yl = (hi & 0xfff) | (cycle >= 2 ? 3 : 0);
          const xh = (lo >>> 12) & 0xfff;
          const yh = lo & 0xfff;
          if (cycle === 3) {
            const scXlo = (sc0 >>> 12) & 0xfff;
            const scYlo = sc0 & 0xfff;
            const scXhi = (sc1 >>> 12) & 0xfff;
            const scYhi = sc1 & 0xfff;
            const x0 = Math.max(xh, scXlo) >> 2;
            const x1 = Math.min(fbW - 1, Math.min(xl, scXhi) >> 2);
            const y0 = Math.max(yh, scYlo) >> 2;
            const y1 = (Math.min(yl, scYhi) - 1) >> 2;
            if (x1 >= x0 && y1 >= y0) {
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
                (depthTargets.has(`${maskImage}:${fbW}`) || looksLikeZFill);
              const isZFill = targetIsKnownZ || cBase === maskImage || aliasesMask;
              if (isZFill) {
                if (primCount > primBase && pendingDrawsUsedDepth) {
                  flushDraws(false);
                }
                knownZBases.add(cBase);
                const seq = ++zClearSeq;
                // Ensure the primary depth target exists and defer the actual gl.clear(DEPTH)
                // to `bindTarget` when a depth target is bound (avoiding eager multi-RBO FBO
                // attachment thrashing on split-screen offset Z-buffers).
                getDepthTarget(cBase, fbW, Math.max(batchRows, y1 + 1));
                let write = 0;
                for (let k = 0; k < pendingZClears.length; k++) {
                  const p = pendingZClears[k];
                  if (
                    p.clearBase === cBase &&
                    p.fbW === fbW &&
                    p.x0 >= x0 &&
                    p.x1 <= x1 &&
                    p.y0 >= y0 &&
                    p.y1 <= y1
                  ) {
                    continue;
                  }
                  pendingZClears[write++] = p;
                }
                pendingZClears.length = write;
                pendingZClears.push({ seq, clearBase: cBase, fillColor: fill, x0, y0, x1, y1, fbW });
                if (pendingZClears.length > 32) {
                  const oldest = pendingZClears.shift()!;
                  for (const dt of depthTargets.values()) {
                    if (dt.width !== oldest.fbW || dt.lastClearSeq >= oldest.seq) continue;
                    let hostCt: ColorTarget | null =
                      activeColor &&
                      activeColor.width === oldest.fbW &&
                      activeColor.height >= dt.height &&
                      activeColor.physW === dt.physW &&
                      activeColor.physH >= dt.physH
                        ? activeColor
                        : null;
                    if (!hostCt) {
                      for (const ct of colorTargets.values()) {
                        if (
                          ct.width === oldest.fbW &&
                          ct.height >= dt.height &&
                          ct.physW === dt.physW &&
                          ct.physH >= dt.physH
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
                        gl.clearDepth(1.0);
                        gl.clear(gl.DEPTH_BUFFER_BIT);
                        stats.clears = (stats.clears ?? 0) + 1;
                        dt.initialized = true;
                      }
                      applyAliasedZClear(hostCt, dt, oldest.clearBase, oldest.fillColor, oldest.x0, oldest.y0, oldest.x1, oldest.y1);
                      dt.lastClearSeq = oldest.seq;
                    }
                  }
                }
              } else {
                if (primCount > primBase) flushDraws(false);
                if (!targetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); targetBound = true; }
                if (activeColor) clearColorRect(activeColor, fill, x0, y0, x1, y1);
              }
            }
          } else {
            if (!targetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); targetBound = true; }
            tmpRgba.fill(0); tmpDrDx.fill(0); tmpDrDe.fill(0); tmpDrDy.fill(0);
            tmpStzw.fill(0); tmpDsDx.fill(0); tmpDsDe.fill(0); tmpDsDy.fill(0);
            queueDrawPrimitive(
              xh << 13, xl << 13, xl << 13, 0, 0, 0, yh, yl, yl,
              1, 0,
              tmpRgba, tmpDrDx, tmpDrDe, tmpDrDy,
              tmpStzw, tmpDsDx, tmpDsDe, tmpDsDy,
              true,
            );
          }
          rdpPrims = (rdpPrims + 1) >>> 0;
          break;
        }
        case 0x24:
        case 0x25: {
          // Texture_Rectangle / Texture_Rectangle_Flip
          if (!targetBound) { bindTarget(cBase, zBase, hasZ, fbW, batchRows); targetBound = true; }
          const cycle = (om0 >>> 20) & 3;
          const xl = (hi >>> 12) & 0xfff;
          const yl = (hi & 0xfff) | (cycle >= 2 ? 3 : 0);
          const xh = (lo >>> 12) & 0xfff;
          const yh = lo & 0xfff;
          const tile = (lo >>> 24) & 7;
          const flags = 1 | (cycle === 2 ? 4 : 0);
          const w2 = u32[(i + 1) * 2 + 1];
          const w3 = u32[(i + 1) * 2];
          const stS = (w2 >>> 16) & 0xffff;
          const stT = w2 & 0xffff;
          const dsdx = sext16(w3 >>> 16);
          const dtdy = sext16(w3);
          tmpRgba.fill(0); tmpDrDx.fill(0); tmpDrDe.fill(0); tmpDrDy.fill(0);
          tmpStzw[0] = stS << 16; tmpStzw[1] = stT << 16; tmpStzw[2] = 0; tmpStzw[3] = 0;
          tmpDsDx.fill(0); tmpDsDe.fill(0); tmpDsDy.fill(0);
          if (op === 0x25) {
            tmpDsDx[1] = dtdy << 11;
            tmpDsDe[0] = dsdx << 11;
            tmpDsDy[0] = dsdx << 11;
          } else {
            tmpDsDx[0] = dsdx << 11;
            tmpDsDe[1] = dtdy << 11;
            tmpDsDy[1] = dtdy << 11;
          }
          queueDrawPrimitive(
            xh << 13, xl << 13, xl << 13, 0, 0, 0, yh, yl, yl,
            flags, tile,
            tmpRgba, tmpDrDx, tmpDrDe, tmpDrDy,
            tmpStzw, tmpDsDx, tmpDsDe, tmpDsDy,
            true, slots?.get(i),
          );
          rdpPrims = (rdpPrims + 1) >>> 0;
          break;
        }
        case 0x08: case 0x09: case 0x0a: case 0x0b:
        case 0x0c: case 0x0d: case 0x0e: case 0x0f: {
          targetBound = queueTriangleFromPacket(u32, i, op, hi, lo, cBase, zBase, hasZ, fbW, batchRows, targetBound, slots?.get(i));
          rdpPrims = (rdpPrims + 1) >>> 0;
          break;
        }
        default:
          break;
      }
      i += need;
    }
    // Keep staging into the current ring slot across adjacent same-target batches; flushed on
    // target/depth/clear/R2T/invalidate/tier/present barriers or staging capacity overflow.
  }

  function invalidateSurface(cBase: number, _zBase: number, _hasZ: boolean): void {
    if (primCount > primBase) {
      flushDraws(false);
    }
    stats.readbacks++;
    for (const ct of colorTargets.values()) {
      if (ct.cBase === cBase) ct.valid = false;
    }
  }

  function invalidateAll(): void {
    resetStagingCursors();
    activeColor = null;
    activeDepth = null;
    pipelineKeyDirty = true;
    for (const ct of colorTargets.values()) {
      ct.valid = false;
    }
    for (const dt of depthTargets.values()) {
      dt.initialized = false;
      dt.lastClearSeq = 0;
    }
    pendingZClears.length = 0;
    gpuTmemValid = false;
  }

  function presentFboIfFresh(vi: ViMeta): boolean {
    if (primCount > primBase) {
      flushDraws(false);
    }
    const kind = vi.ctrl & 3;
    if (kind !== 2 || vi.width === 0) return false; // Only RGBA5551 FBOs
    const hStart = (vi.hVideo >>> 16) & 0x3ff;
    const hEnd = vi.hVideo & 0x3ff;
    const vStart = (vi.vVideo >>> 16) & 0x3ff;
    const vEnd = vi.vVideo & 0x3ff;
    if (hStart >= hEnd || vStart >= vEnd) return false;
    const xStep = vi.xScale & 0xfff;
    const yStep = vi.yScale & 0xfff;
    if (xStep === 0 || yStep === 0) return false;

    // Match VI origin to the closest valid GPU FBO (smallest non-negative byte delta handles
    // tightly packed double buffers like Banjo 292x217 where fb1 sits inside fb0's 240-row FBO).
    let matched: ColorTarget | null = null;
    let bestDelta = Infinity;
    let rowOffset = 0;
    let colOffset = 0;
    for (const ct of colorTargets.values()) {
      if (!ct.valid || ct.width !== vi.width) continue;
      const delta = vi.origin - ct.cBase;
      const rowBytes = ct.width * 2;
      if (delta >= 0 && delta < rowBytes * ct.height && (delta & 1) === 0 && delta < bestDelta) {
        bestDelta = delta;
        matched = ct;
        const pxDelta = delta >>> 1;
        rowOffset = Math.floor(pxDelta / ct.width);
        colOffset = pxDelta - rowOffset * ct.width;
      }
    }
    if (!matched) return false;
    knownColorBases.add(matched.cBase);
    knownZBases.delete(matched.cBase);

    const outW = Math.min(640, Math.max(1, hEnd - hStart));
    const outH = Math.min(480, Math.max(1, (vEnd - vStart) >> 1));
    const xStart = (vi.xScale >>> 16) & 0xfff;
    const yStart = (vi.yScale >>> 16) & 0xfff;

    const uOff = (colOffset + xStart / 1024.0) / matched.width;
    const vOff = (rowOffset + yStart / 1024.0) / matched.height;
    const uScale = (outW * xStep) / (1024.0 * matched.width);
    const vScale = (outH * yStep) / (1024.0 * matched.height);

    setFbo(null);
    setViewport(canvas.width, canvas.height);
    setDepth(false, glDepthFn, glDepthWrite);
    setBlend(0);
    setScissor(false);
    setProgram(presentProg);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, matched.tex);
    gl.uniform2f(uUvOffset, uOff, vOff);
    gl.uniform2f(uUvScale, uScale, vScale);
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
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, swTex);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    if (width !== swTexW || height !== swTexH) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
      swTexW = width;
      swTexH = height;
    } else {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
    }
    gl.uniform2f(uUvOffset, 0.0, 0.0);
    gl.uniform2f(uUvScale, 1.0, 1.0);
    setVao(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    stats.swFallbacks++;
  }

  function close(closeOpts?: { loseContext?: boolean }): void {
    resetStagingCursors();
    activeColor = null;
    activeDepth = null;
    for (const ct of colorTargets.values()) {
      for (const zFbo of ct.fbosByZ.values()) {
        gl.deleteFramebuffer(zFbo);
      }
      ct.fbosByZ.clear();
      gl.deleteFramebuffer(ct.fbo);
      gl.deleteTexture(ct.tex);
    }
    colorTargets.clear();
    for (const dt of depthTargets.values()) {
      gl.deleteRenderbuffer(dt.rbo);
    }
    depthTargets.clear();
    for (let r = 0; r < RING_SLOTS; r++) {
      gl.deleteBuffer(vbos[r]);
      gl.deleteVertexArray(vaos[r]);
      gl.deleteTexture(primTexs[r]);
      gl.deleteTexture(tileTexs[r]);
      gl.deleteTexture(tmemTexs[r]);
      gl.deleteFramebuffer(tmemAtlasFbos[r]);
    }
    gl.deleteFramebuffer(liveTmemFbo);
    gl.deleteTexture(liveTmemTex);
    gl.deleteVertexArray(emptyVao);
    gl.deleteTexture(swTex);
    pictures.close();
    gl.deleteProgram(rdpProg);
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

  return {
    gl,
    executeBatch,
    // Pictures are drawn only at 2x (executeBatch), so 1x neither allocates nor uploads.
    uploadPicture: (slot, w, h, data) => scale === 2 && pictures.upload(slot, w, h, data),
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
}
