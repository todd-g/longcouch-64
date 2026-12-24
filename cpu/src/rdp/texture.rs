//! Texturing: tile decode, coordinate clamp/wrap/mirror, texel fetch for every format, the
//! three-point bilinear filter and four-point average, YUV, texture convert, the copy-mode
//! fetch, perspective divide and level of detail. @ref LLP 0004
//!
//! Ported from parallel-rdp (MIT, © 2020 Themaister; notice in `rdp.rs`): `shaders/texture.h`,
//! `shaders/perspective.h` and `rdp_device.cpp` (`op_set_tile`). TMEM is kept in parallel-rdp's
//! layout (2048 16-bit entries), so its index arithmetic is used unchanged.

use super::raster::Ctx;

const CLAMP_S: u8 = 1;
const MIRROR_S: u8 = 2;
const CLAMP_T: u8 = 4;
const MIRROR_T: u8 = 8;

const FMT_RGBA: u8 = 0;
pub(super) const FMT_YUV: u8 = 1;
const FMT_CI: u8 = 2;
const FMT_IA: u8 = 3;
const FMT_I: u8 = 4;

/// A tile descriptor (parallel-rdp `TileInfo`).
#[derive(Clone, Copy, Default)]
pub(super) struct Tile {
    pub(super) slo_sh3: i32,
    pub(super) shi: i32,
    pub(super) s_clamp_val: i32,
    pub(super) tlo_sh3: i32,
    pub(super) thi: i32,
    pub(super) t_clamp_val: i32,
    pub(super) offset: u32,
    pub(super) stride: u32,
    pub(super) fmt: u8,
    pub(super) size: u8,
    pub(super) palette_hi: u32,
    pub(super) s_mirror_bit: i32,
    pub(super) s_mask_and: i32,
    pub(super) shift_s: i32,
    pub(super) t_mirror_bit: i32,
    pub(super) t_mask_and: i32,
    pub(super) shift_t: i32,
    pub(super) flags: u8,
}

impl Tile {
    /// From a raw Set Tile command and packed tile sizes (`rdp_device.cpp` `op_set_tile`).
    pub(super) fn new(raw: u64, sizes: u64) -> Tile {
        let w0 = (raw >> 32) as u32;
        let w1 = raw as u32;
        let slo = (sizes & 0xfff) as i32;
        let shi = (sizes >> 12 & 0xfff) as i32;
        let tlo = (sizes >> 24 & 0xfff) as i32;
        let thi = (sizes >> 36 & 0xfff) as i32;
        let mut mask_s = w1 >> 4 & 15;
        let mut mask_t = w1 >> 14 & 15;
        let mut flags = 0u8;
        if w1 & (1 << 8) != 0 {
            flags |= MIRROR_S;
        }
        if w1 & (1 << 9) != 0 {
            flags |= CLAMP_S;
        }
        if w1 & (1 << 18) != 0 {
            flags |= MIRROR_T;
        }
        if w1 & (1 << 19) != 0 {
            flags |= CLAMP_T;
        }
        if mask_s > 10 {
            mask_s = 10;
        } else if mask_s == 0 {
            flags |= CLAMP_S;
        }
        if mask_t > 10 {
            mask_t = 10;
        } else if mask_t == 0 {
            flags |= CLAMP_T;
        }
        let s_m = if mask_s != 0 { 1i32 << mask_s } else { 0 };
        let t_m = if mask_t != 0 { 1i32 << mask_t } else { 0 };
        Tile {
            slo_sh3: slo << 3,
            shi,
            s_clamp_val: (((shi >> 2) - (slo >> 2)) & 0x3ff) << 5,
            tlo_sh3: tlo << 3,
            thi,
            t_clamp_val: (((thi >> 2) - (tlo >> 2)) & 0x3ff) << 5,
            offset: (w0 & 511) << 3,
            stride: (w0 >> 9 & 511) << 3,
            size: (w0 >> 19 & 3) as u8,
            fmt: (w0 >> 21 & 7) as u8,
            palette_hi: (w1 >> 20 & 15) << 4,
            s_mirror_bit: if flags & MIRROR_S != 0 { s_m } else { 0 },
            s_mask_and: if s_m != 0 { s_m - 1 } else { !0 },
            shift_s: (w1 & 15) as i32,
            t_mirror_bit: if flags & MIRROR_T != 0 { t_m } else { 0 },
            t_mask_and: if t_m != 0 { t_m - 1 } else { !0 },
            shift_t: (w1 >> 10 & 15) as i32,
            flags,
        }
    }
}

#[inline]
fn t8(tmem: &[u16; 2048], b: u32) -> u32 {
    u32::from(tmem[(b as usize >> 1) & 0x7ff] >> ((b & 1) * 8)) & 0xff
}
#[inline]
fn t16(tmem: &[u16; 2048], i: u32) -> u32 {
    u32::from(tmem[i as usize & 0x7ff])
}

#[inline(always)]
fn texel_mask_s(t: &Tile, s: i32) -> i32 {
    (s ^ ((s & t.s_mirror_bit) - 1).max(0)) & t.s_mask_and
}
#[inline(always)]
fn texel_mask_t(t: &Tile, v: i32) -> i32 {
    (v ^ ((v & t.t_mirror_bit) - 1).max(0)) & t.t_mask_and
}

#[inline(always)]
fn convert_rgba16(w: u32) -> [i32; 4] {
    let c = |sh: u32| {
        let v = (w >> sh) & 31;
        ((v << 3) | (v >> 2)) as i32
    };
    [c(11), c(6), c(1), ((w & 1) * 0xff) as i32]
}

#[inline(always)]
fn convert_ia16(w: u32) -> [i32; 4] {
    let i = (w >> 8) as i32;
    [i, i, i, (w & 0xff) as i32]
}

#[inline(always)]
fn line_base(t: &Tile, st: [i32; 2]) -> u32 {
    t.offset.wrapping_add(t.stride.wrapping_mul(st[1] as u32))
}

#[inline(always)]
fn index8(t: &Tile, st: [i32; 2], add: u32, mask: u32) -> u32 {
    let b = line_base(t, st).wrapping_add(add) & mask;
    b ^ ((st[1] as u32 & 1) << 2) ^ 3
}

#[inline(always)]
fn index16(t: &Tile, st: [i32; 2], mask: u32) -> u32 {
    let b = line_base(t, st).wrapping_add((st[0] as u32).wrapping_mul(2)) & mask;
    (b >> 1) ^ ((st[1] as u32 & 1) << 1) ^ 1
}

#[inline(always)]
fn nibble(t: &Tile, tm: &[u16; 2048], st: [i32; 2], mask: u32) -> u32 {
    let w = t8(tm, index8(t, st, st[0] as u32 >> 1, mask));
    (w >> ((!st[0] as u32 & 1) * 4)) & 0xf
}

#[inline(always)]
fn raw16_row(tm: &[u16; 2048], row: u32, xor16: u32, s: i32) -> u32 {
    let b = row.wrapping_add((s as u32) << 1) & 0xfff;
    t16(tm, (b >> 1) ^ xor16)
}

#[inline(always)]
fn rgba32_raw(tm: &[u16; 2048], row: u32, xor16: u32, s: i32) -> u32 {
    let b = row.wrapping_add((s as u32) << 1) & 0x7ff;
    let i = (b >> 1) ^ xor16;
    (t16(tm, i) << 16) | t16(tm, i | 0x400)
}

#[inline(always)]
fn convert_rgba32(w: u32) -> [i32; 4] {
    [(w >> 24) as i32, ((w >> 16) & 0xff) as i32, ((w >> 8) & 0xff) as i32, (w & 0xff) as i32]
}

#[inline(always)]
fn raw8_row(tm: &[u16; 2048], row: u32, xor8: u32, s: i32) -> u32 {
    t8(tm, (row.wrapping_add(s as u32) & 0xfff) ^ xor8)
}

#[inline(always)]
fn raw4_row(tm: &[u16; 2048], row: u32, xor8: u32, s: i32) -> u32 {
    let b = t8(tm, (row.wrapping_add(s as u32 >> 1) & 0xfff) ^ xor8);
    (b >> ((!s as u32 & 1) * 4)) & 0xf
}

#[inline(always)]
fn tlut_raw(tm: &[u16; 2048], word: u32, lut_offset: u32, addr_xor: u32) -> u32 {
    t16(tm, 0x400 | ((word << 2) | (lut_offset ^ addr_xor)))
}

#[inline(always)]
fn ci4_idx(tm: &[u16; 2048], row: u32, xor8: u32, s: i32) -> usize {
    let b = t8(tm, (row.wrapping_add(s as u32 >> 1) & 0x7ff) ^ xor8);
    ((b >> ((!s as u32 & 1) * 4)) & 0xf) as usize
}

#[inline(always)]
fn ci8_idx(tm: &[u16; 2048], row: u32, xor8: u32, s: i32) -> usize {
    t8(tm, (row.wrapping_add(s as u32) & 0x7ff) ^ xor8) as usize
}

/// Refresh the cached 256-entry pre-decoded RGBA16 TLUT and 16-bank uniformity bitmask
/// from upper TMEM (`tm[0x400..0x800]`).
#[inline(never)]
pub(super) fn refresh_tlut_rgba16(
    tm: &[u16; 2048],
    slot: &mut Option<Box<[[i32; 4]; 256]>>,
    uniform_mask: &mut u16,
) {
    let lut = slot.get_or_insert_with(|| Box::new([[0i32; 4]; 256]));
    let mut mask = 0u16;
    for bank in 0..16usize {
        let base_idx = bank << 4;
        let mut ok = true;
        for k in 0..16usize {
            let idx = base_idx + k;
            let tbase = 0x400 | (idx << 2);
            let w0 = tm[tbase];
            if tm[tbase + 1] != w0 || tm[tbase + 2] != w0 || tm[tbase + 3] != w0 {
                ok = false;
                break;
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                // SAFETY: `lut[idx]` is `[i32; 4]` (16 contiguous writable bytes).
                unsafe {
                    std::arch::wasm32::v128_store(
                        lut[idx].as_mut_ptr().cast(),
                        convert_rgba16_v128(u32::from(w0)),
                    );
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                lut[idx] = convert_rgba16(u32::from(w0));
            }
        }
        if ok {
            mask |= 1u16 << bank;
        }
    }
    *uniform_mask = mask;
}

#[inline(always)]
fn ci4_tlut_raw(tm: &[u16; 2048], pal_hi: u32, row: u32, xor8: u32, s: i32, lut: u32, xor: u32) -> u32 {
    let b = t8(tm, (row.wrapping_add(s as u32 >> 1) & 0x7ff) ^ xor8);
    let w = ((b >> ((!s as u32 & 1) * 4)) & 0xf) | pal_hi;
    tlut_raw(tm, w, lut, xor)
}

#[inline(always)]
fn ci8_tlut_raw(tm: &[u16; 2048], row: u32, xor8: u32, s: i32, lut: u32, xor: u32) -> u32 {
    let w = t8(tm, (row.wrapping_add(s as u32) & 0x7ff) ^ xor8);
    tlut_raw(tm, w, lut, xor)
}

#[inline(always)]
fn bilerp3_scalar(tb: i32, t10: i32, t01: i32, f0: i32, f1: i32) -> i32 {
    (((t10 - tb) * f0 + (t01 - tb) * f1 + 0x10) >> 5) + tb
}

#[inline(always)]
fn bilerp3_ia(ib: i32, ab: i32, i10: i32, a10: i32, i01: i32, a01: i32, f0: i32, f1: i32) -> [i32; 4] {
    let i = bilerp3_scalar(ib, i10, i01, f0, f1);
    let a = bilerp3_scalar(ab, a10, a01, f0, f1);
    [i, i, i, a]
}

#[inline(always)]
fn bilerp3_tlut_words(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32, ty: bool) -> [i32; 4] {
    if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
        return if ty { convert_ia16(wb) } else { convert_rgba16(wb) };
    }
    if ty {
        bilerp3_ia(
            (wb >> 8) as i32, (wb & 0xff) as i32,
            (w10 >> 8) as i32, (w10 & 0xff) as i32,
            (w01 >> 8) as i32, (w01 & 0xff) as i32,
            f0, f1,
        )
    } else {
        bilerp3_rgba16(wb, w10, w01, f0, f1)
    }
}

#[inline(always)]
fn rgba4(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    let w = nibble(t, tm, st, 0xfff);
    [((w << 4) | w) as i32; 4]
}

#[inline(always)]
fn ia4(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    let w = nibble(t, tm, st, 0xfff);
    let i = w & 0xe;
    let i = ((i << 4) | (i << 1) | (i >> 2)) as i32;
    [i, i, i, ((w & 1) * 0xff) as i32]
}

#[inline(always)]
fn ci4(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    let w = nibble(t, tm, st, 0xfff);
    [(w | t.palette_hi) as i32; 4]
}

#[inline(always)]
fn tlut_entry(tm: &[u16; 2048], word: u32, lut_offset: u32, addr_xor: u32, tlut_type: bool) -> [i32; 4] {
    let entry = ((word << 2).wrapping_add(lut_offset)) ^ addr_xor;
    let w = t16(tm, 0x400 | entry);
    if tlut_type {
        convert_ia16(w)
    } else {
        convert_rgba16(w)
    }
}

#[inline(always)]
fn ci4_tlut(t: &Tile, tm: &[u16; 2048], st: [i32; 2], lut: u32, xor: u32, ty: bool) -> [i32; 4] {
    let w = nibble(t, tm, st, 0x7ff) | t.palette_hi;
    tlut_entry(tm, w, lut, xor, ty)
}

#[inline(always)]
fn ci8_tlut(t: &Tile, tm: &[u16; 2048], st: [i32; 2], lut: u32, xor: u32, ty: bool) -> [i32; 4] {
    let w = t8(tm, index8(t, st, st[0] as u32, 0x7ff));
    tlut_entry(tm, w, lut, xor, ty)
}

#[inline(always)]
fn ci32(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    let w = t16(tm, index16(t, st, 0xfff));
    let (a, b) = ((w >> 8) as i32, (w & 0xff) as i32);
    [a, b, a, b]
}

#[inline(always)]
fn ci32_tlut(t: &Tile, tm: &[u16; 2048], st: [i32; 2], lut: u32, xor: u32, ty: bool) -> [i32; 4] {
    let w = t16(tm, index16(t, st, 0x7ff));
    let entry = (((w >> 6) & !3).wrapping_add(lut)) ^ xor;
    let w = t16(tm, 0x400 | entry);
    if ty {
        convert_ia16(w)
    } else {
        convert_rgba16(w)
    }
}

#[inline(always)]
fn rgba8(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    [t8(tm, index8(t, st, st[0] as u32, 0xfff)) as i32; 4]
}

#[inline(always)]
fn ia8(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    let w = t8(tm, index8(t, st, st[0] as u32, 0xfff));
    let i = w >> 4;
    let a = w & 0xf;
    let (i, a) = ((i | (i << 4)) as i32, (a | (a << 4)) as i32);
    [i, i, i, a]
}

fn yuv16(t: &Tile, tm: &[u16; 2048], st: [i32; 2], chroma_x: u32) -> [i32; 4] {
    let base = line_base(t, st);
    let luma_off = base.wrapping_add(st[0] as u32) & 0x7ff;
    let chroma_off = base.wrapping_add(chroma_x.wrapping_mul(2)) & 0x7ff;
    let yl = st[1] as u32 & 1;
    let il = luma_off ^ (yl << 2) ^ 3;
    let ic = (chroma_off >> 1) ^ (yl << 1) ^ 1;
    let luma = t8(tm, il | 0x800) as i32;
    let chroma = t16(tm, ic);
    let u = (chroma >> 8 & 0xff) as i32;
    let v = (chroma & 0xff) as i32;
    [u - 0x80, v - 0x80, luma, luma]
}

#[inline(always)]
fn rgba16(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    convert_rgba16(t16(tm, index16(t, st, 0xfff)))
}

#[inline(always)]
fn ia16(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    convert_ia16(t16(tm, index16(t, st, 0xfff)))
}

#[inline(always)]
fn rgba32(t: &Tile, tm: &[u16; 2048], st: [i32; 2]) -> [i32; 4] {
    let i = index16(t, st, 0x7ff);
    let lo = t16(tm, i);
    let hi = t16(tm, i | 0x400);
    [(lo >> 8) as i32, (lo & 0xff) as i32, (hi >> 8) as i32, (hi & 0xff) as i32]
}

#[inline(always)]
fn shift(coord: i32, shift: i32) -> i32 {
    let coord = coord.clamp(-0x8000, 0x7fff);
    if shift < 11 {
        coord >> shift
    } else {
        (coord << (32 - shift)) >> 16
    }
}

#[inline(always)]
fn clamp_and_shift_coord(clamp: bool, coord: i32, lo_sh3: i32, hi: i32, clamp_val: i32, sh: i32) -> i32 {
    let coord = shift(coord, sh);
    if clamp {
        if (coord >> 3) >= hi {
            clamp_val
        } else {
            (coord - lo_sh3).max(0)
        }
    } else {
        coord - lo_sh3
    }
}

fn shift_coord(coord: i32, lo_sh3: i32, sh: i32) -> i32 {
    shift(coord, sh) - lo_sh3
}

/// texture.h `sample_texture_copy_word`: the copy pipe reads 4×16-bit words.
fn copy_word(t: &Tile, tm: &[u16; 2048], mut st: [i32; 2], s_offset: i32, tlut: bool) -> i32 {
    let high_word = s_offset < 2;
    let replicate_8bpp = high_word && t.size != 2 && !tlut;
    let s_shamt = (t.size as u32).min(2);
    let large = t.size == 3;
    let idx_mask = if large || tlut { 0x3ff } else { 0x7ff };
    if replicate_8bpp {
        st[0] += 2 * s_offset;
        let s = [texel_mask_s(t, st[0]), texel_mask_s(t, st[0] + 1)];
        let tt = texel_mask_t(t, st[1]);
        let tbase = t.offset.wrapping_add(t.stride.wrapping_mul(tt as u32));
        let mut samp = [0i32; 2];
        for k in 0..2 {
            let nib = (tbase.wrapping_mul(2).wrapping_add((s[k] as u32).wrapping_shl(s_shamt)) & 0x1fff) ^ ((tt as u32 & 1) * 8);
            let index = (nib >> 2) & idx_mask;
            let mut v = t16(tm, index ^ 1) as i32;
            if t.size == 1 {
                v >>= 8 - 4 * (nib & 2) as i32;
                v &= 0xff;
            } else if t.size == 0 {
                v >>= 12 - 4 * (nib & 3) as i32;
                v = (v & 0xf) * 0x11;
            } else {
                v >>= 8;
            }
            samp[k] = v;
        }
        (samp[0] << 8) | samp[1]
    } else {
        st[0] += s_offset;
        let s = texel_mask_s(t, st[0]);
        let tt = texel_mask_t(t, st[1]);
        let tbase = t.offset.wrapping_add(t.stride.wrapping_mul(tt as u32));
        let nib = (tbase.wrapping_mul(2).wrapping_add((s as u32).wrapping_shl(s_shamt)) & 0x1fff) ^ ((tt as u32 & 1) * 8);
        let index = (nib >> 2) & idx_mask;
        let mut samp = t16(tm, index ^ 1) as i32;
        if tlut {
            if t.size == 0 {
                samp >>= 12 - 4 * (nib & 3) as i32;
                samp &= 0xf;
                samp |= t.palette_hi as i32;
            } else {
                samp >>= 8 - 4 * (nib & 2) as i32;
                samp &= 0xff;
            }
            samp <<= 2;
            samp += s_offset;
            samp = t16(tm, ((samp as u32) | 0x400) ^ 1) as i32;
        }
        samp
    }
}

/// texture.h `sample_texture_copy`. `fb_size` is bytes per framebuffer pixel (0, 1, 2 or 4).
pub(super) fn sample_texture_copy(t: &Tile, tm: &[u16; 2048], st: [i32; 2], s_offset: i32, tlut: bool, fb_size: u32) -> i32 {
    let st = [shift_coord(st[0], t.slo_sh3, t.shift_s) >> 5, shift_coord(st[1], t.tlo_sh3, t.shift_t) >> 5];
    match fb_size {
        0 => 0,
        1 => {
            let samp = copy_word(t, tm, st, s_offset >> 1, tlut);
            (samp >> (8 - 8 * (s_offset & 1))) & 0xff
        }
        _ => copy_word(t, tm, st, s_offset, tlut),
    }
}

/// Fast non-aliasing `FMT_RGBA5551` (`fb.size == 2`, `!perspective`) `CYCLE_COPY` scanline chunk.
/// Writes big-endian pixels to `c_buf` and hidden coverage bits to `hid_c`, returning
/// `(first_hit, last_hit)` byte offsets within `c_buf` (`last_hit == 0` if all pixels skipped).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn copy_rgba5551_chunk(
    t: &Tile,
    tm: &[u16; 2048],
    st_s0: i32,
    st_t0: i32,
    ds: i32,
    dt: i32,
    start_x: i32,
    end_x: i32,
    flip: bool,
    tlut: bool,
    alpha_test: bool,
    x0: i32,
    count: usize,
    c_buf: &mut [u8],
    hid_c: &mut [u8],
) -> (usize, usize) {
    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let no_mirror = (t.s_mirror_bit | t.t_mirror_bit) == 0;
    let s_ma = t.s_mask_and;
    let t_ma = t.t_mask_and;
    let slo = t.slo_sh3;
    let tlo = t.tlo_sh3;
    let sh_s = t.shift_s;
    let sh_t = t.shift_t;
    let offset = t.offset;
    let stride = t.stride;

    macro_rules! ms {
        ($v:expr) => {{
            let v = $v;
            if no_mirror { v & s_ma } else { texel_mask_s(t, v) }
        }};
    }
    macro_rules! mt {
        ($v:expr) => {{
            let v = $v;
            if no_mirror { v & t_ma } else { texel_mask_t(t, v) }
        }};
    }

    if t.size == 2 && !tlut {
        // Direct 16-bit RGBA5551 copy: 4 pixels share one `(st_s, st_t)` quad.
        let mut last_ldx = i32::MIN;
        let mut base_s = 0i32;
        let mut tbase_half = 0u32;
        let mut txor = 0u32;
        for i in 0..count {
            let x = x0 + i as i32;
            let dx = if flip { x - start_x } else { end_x - x };
            let s_off = dx & 3;
            let ldx = (dx >> 2) * if flip { 1 } else { -1 };
            if ldx != last_ldx {
                last_ldx = ldx;
                let s_raw = st_s0.wrapping_add(ds.wrapping_mul(ldx)) >> 16;
                let t_raw = st_t0.wrapping_add(dt.wrapping_mul(ldx)) >> 16;
                base_s = shift_coord(s_raw, slo, sh_s) >> 5;
                let tt = mt!(shift_coord(t_raw, tlo, sh_t) >> 5);
                tbase_half = offset.wrapping_add(stride.wrapping_mul(tt as u32)) >> 1;
                txor = ((tt as u32 & 1) << 1) ^ 1;
            }
            let s = ms!(base_s + s_off);
            let idx = (tbase_half.wrapping_add(s as u32) & 0x7ff) ^ txor;
            let w = u32::from(tm[idx as usize]);
            if alpha_test && (w & 1) == 0 {
                continue;
            }
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[i] = ((w & 1) * 3) as u8;
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        return (first_hit, last_hit);
    }

    if tlut && t.size <= 1 {
        let is_ci4 = t.size == 0;
        let pal = t.palette_hi as i32;
        let s_shamt = t.size as u32;
        let mut last_ldx = i32::MIN;
        let mut base_s = 0i32;
        let mut tbase2 = 0u32;
        let mut txor8 = 0u32;
        for i in 0..count {
            let x = x0 + i as i32;
            let dx = if flip { x - start_x } else { end_x - x };
            let s_off = dx & 3;
            let ldx = (dx >> 2) * if flip { 1 } else { -1 };
            if ldx != last_ldx {
                last_ldx = ldx;
                let s_raw = st_s0.wrapping_add(ds.wrapping_mul(ldx)) >> 16;
                let t_raw = st_t0.wrapping_add(dt.wrapping_mul(ldx)) >> 16;
                base_s = shift_coord(s_raw, slo, sh_s) >> 5;
                let tt = mt!(shift_coord(t_raw, tlo, sh_t) >> 5);
                tbase2 = offset.wrapping_add(stride.wrapping_mul(tt as u32)).wrapping_mul(2);
                txor8 = (tt as u32 & 1) * 8;
            }
            let s = ms!(base_s + s_off);
            let nib = (tbase2.wrapping_add((s as u32).wrapping_shl(s_shamt)) & 0x1fff) ^ txor8;
            let mut samp = u32::from(tm[(((nib >> 2) & 0x3ff) ^ 1) as usize]) as i32;
            if is_ci4 {
                samp = ((samp >> (12 - 4 * (nib & 3) as i32)) & 0xf) | pal;
            } else {
                samp = (samp >> (8 - 4 * (nib & 2) as i32)) & 0xff;
            }
            let idx = ((((samp << 2) + s_off) as u32) | 0x400) ^ 1;
            let w = u32::from(tm[(idx & 0x7ff) as usize]);
            if alpha_test && (w & 1) == 0 {
                continue;
            }
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[i] = ((w & 1) * 3) as u8;
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        return (first_hit, last_hit);
    }

    let mut last_ldx = i32::MIN;
    let mut base_st = [0i32; 2];
    for i in 0..count {
        let x = x0 + i as i32;
        let dx = if flip { x - start_x } else { end_x - x };
        let s_off = dx & 3;
        let ldx = (dx >> 2) * if flip { 1 } else { -1 };
        if ldx != last_ldx {
            last_ldx = ldx;
            let s_raw = st_s0.wrapping_add(ds.wrapping_mul(ldx)) >> 16;
            let t_raw = st_t0.wrapping_add(dt.wrapping_mul(ldx)) >> 16;
            base_st = [shift_coord(s_raw, slo, sh_s) >> 5, shift_coord(t_raw, tlo, sh_t) >> 5];
        }
        let w = copy_word(t, tm, base_st, s_off, tlut) as u32;
        if alpha_test && (w & 1) == 0 {
            continue;
        }
        let off = i * 2;
        c_buf[off] = (w >> 8) as u8;
        c_buf[off + 1] = w as u8;
        hid_c[i] = ((w & 1) * 3) as u8;
        if first_hit == usize::MAX {
            first_hit = off;
        }
        last_hit = off + 2;
    }
    (first_hit, last_hit)
}

fn bilinear_3tap(t00: [i32; 2], t10: [i32; 2], t01: [i32; 2], t11: [i32; 2], frac: [i32; 2]) -> [i32; 2] {
    let sum = frac[0] + frac[1];
    let (base, ff) = if sum >= 32 { (t11, [32 - frac[1], 32 - frac[0]]) } else { (t00, frac) };
    let mut out = [0; 2];
    for k in 0..2 {
        let acc = (t10[k] - base[k]) * ff[0] + (t01[k] - base[k]) * ff[1] + 0x10;
        out[k] = (acc >> 5) + base[k];
    }
    out
}

#[inline]
fn sext9(v: i32) -> i32 {
    (v << 23) >> 23
}

/// texture.h `texture_convert_factors`.
pub(super) fn texture_convert_factors(texel: [i32; 4], f: [i32; 4]) -> [i32; 4] {
    let [r, g, b, _] = texel.map(sext9);
    [
        b + ((f[0] * g + 0x80) >> 8),
        b + ((f[1] * r + f[2] * g + 0x80) >> 8),
        b + ((f[3] * r + 0x80) >> 8),
        b,
    ]
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn convert_rgba16_v128(w: u32) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let v5 = i32x4(
        ((w >> 11) & 31) as i32,
        ((w >> 6) & 31) as i32,
        ((w >> 1) & 31) as i32,
        0,
    );
    let v8 = v128_or(i32x4_shl(v5, 3), u32x4_shr(v5, 2));
    i32x4_replace_lane::<3>(v8, ((w & 1) * 0xff) as i32)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp3_rgba16_v128(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let vb = convert_rgba16_v128(wb);
    let sum = if w10 == wb {
        i32x4_mul(i32x4_sub(convert_rgba16_v128(w01), vb), i32x4_splat(f1))
    } else if w01 == wb {
        i32x4_mul(i32x4_sub(convert_rgba16_v128(w10), vb), i32x4_splat(f0))
    } else {
        let d0 = i32x4_mul(i32x4_sub(convert_rgba16_v128(w10), vb), i32x4_splat(f0));
        let d1 = i32x4_mul(i32x4_sub(convert_rgba16_v128(w01), vb), i32x4_splat(f1));
        i32x4_add(d0, d1)
    };
    i32x4_add(i32x4_shr(i32x4_add(sum, i32x4_splat(0x10)), 5), vb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp3_rgba16(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32) -> [i32; 4] {
    let res = bilerp3_rgba16_v128(wb, w10, w01, f0, f1);
    let mut out = [0i32; 4];
    // SAFETY: `[i32; 4]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
    unsafe { std::arch::wasm32::v128_store(out.as_mut_ptr().cast(), res) };
    out
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn bilerp3_rgba16(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32) -> [i32; 4] {
    bilerp3_channels(convert_rgba16(wb), convert_rgba16(w10), convert_rgba16(w01), f0, f1)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp2_rgba16_v128(wb: u32, w10: u32, f0: i32) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let vb = convert_rgba16_v128(wb);
    let sum = i32x4_mul(i32x4_sub(convert_rgba16_v128(w10), vb), i32x4_splat(f0));
    i32x4_add(i32x4_shr(i32x4_add(sum, i32x4_splat(0x10)), 5), vb)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn bilerp2_rgba16(wb: u32, w10: u32, f0: i32) -> [i32; 4] {
    let tb = convert_rgba16(wb);
    let t10 = convert_rgba16(w10);
    [
        (((t10[0] - tb[0]) * f0 + 0x10) >> 5) + tb[0],
        (((t10[1] - tb[1]) * f0 + 0x10) >> 5) + tb[1],
        (((t10[2] - tb[2]) * f0 + 0x10) >> 5) + tb[2],
        (((t10[3] - tb[3]) * f0 + 0x10) >> 5) + tb[3],
    ]
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn convert_rgba32_v128(w: u32) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    // `w = (r<<24)|(g<<16)|(b<<8)|a`; in LE byte lanes `[a, b, g, r, ...]`.
    i8x16_shuffle::<3, 16, 16, 16, 2, 16, 16, 16, 1, 16, 16, 16, 0, 16, 16, 16>(
        u32x4_splat(w),
        u32x4_splat(0),
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp3_rgba32_v128(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let vb = convert_rgba32_v128(wb);
    let sum = if w10 == wb {
        i32x4_mul(i32x4_sub(convert_rgba32_v128(w01), vb), i32x4_splat(f1))
    } else if w01 == wb {
        i32x4_mul(i32x4_sub(convert_rgba32_v128(w10), vb), i32x4_splat(f0))
    } else {
        let d0 = i32x4_mul(i32x4_sub(convert_rgba32_v128(w10), vb), i32x4_splat(f0));
        let d1 = i32x4_mul(i32x4_sub(convert_rgba32_v128(w01), vb), i32x4_splat(f1));
        i32x4_add(d0, d1)
    };
    i32x4_add(i32x4_shr(i32x4_add(sum, i32x4_splat(0x10)), 5), vb)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp3_rgba32(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32) -> [i32; 4] {
    let res = bilerp3_rgba32_v128(wb, w10, w01, f0, f1);
    let mut out = [0i32; 4];
    // SAFETY: `[i32; 4]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
    unsafe { std::arch::wasm32::v128_store(out.as_mut_ptr().cast(), res) };
    out
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp2_rgba32_v128(wb: u32, w10: u32, f0: i32) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let vb = convert_rgba32_v128(wb);
    let sum = i32x4_mul(i32x4_sub(convert_rgba32_v128(w10), vb), i32x4_splat(f0));
    i32x4_add(i32x4_shr(i32x4_add(sum, i32x4_splat(0x10)), 5), vb)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn bilerp3_rgba32(wb: u32, w10: u32, w01: u32, f0: i32, f1: i32) -> [i32; 4] {
    bilerp3_channels(convert_rgba32(wb), convert_rgba32(w10), convert_rgba32(w01), f0, f1)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn bilerp2_rgba32(wb: u32, w10: u32, f0: i32) -> [i32; 4] {
    let tb = convert_rgba32(wb);
    let t10 = convert_rgba32(w10);
    [
        (((t10[0] - tb[0]) * f0 + 0x10) >> 5) + tb[0],
        (((t10[1] - tb[1]) * f0 + 0x10) >> 5) + tb[1],
        (((t10[2] - tb[2]) * f0 + 0x10) >> 5) + tb[2],
        (((t10[3] - tb[3]) * f0 + 0x10) >> 5) + tb[3],
    ]
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn bilerp3_channels(tb: [i32; 4], t10: [i32; 4], t01: [i32; 4], f0: i32, f1: i32) -> [i32; 4] {
    use std::arch::wasm32::*;
    let vb = i32x4(tb[0], tb[1], tb[2], tb[3]);
    let v10 = i32x4(t10[0], t10[1], t10[2], t10[3]);
    let v01 = i32x4(t01[0], t01[1], t01[2], t01[3]);
    let d0 = i32x4_mul(i32x4_sub(v10, vb), i32x4_splat(f0));
    let d1 = i32x4_mul(i32x4_sub(v01, vb), i32x4_splat(f1));
    let acc = i32x4_add(i32x4_add(d0, d1), i32x4_splat(0x10));
    let res = i32x4_add(i32x4_shr(acc, 5), vb);
    [
        i32x4_extract_lane::<0>(res),
        i32x4_extract_lane::<1>(res),
        i32x4_extract_lane::<2>(res),
        i32x4_extract_lane::<3>(res),
    ]
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn bilerp3_channels(tb: [i32; 4], t10: [i32; 4], t01: [i32; 4], f0: i32, f1: i32) -> [i32; 4] {
    [
        (((t10[0] - tb[0]) * f0 + (t01[0] - tb[0]) * f1 + 0x10) >> 5) + tb[0],
        (((t10[1] - tb[1]) * f0 + (t01[1] - tb[1]) * f1 + 0x10) >> 5) + tb[1],
        (((t10[2] - tb[2]) * f0 + (t01[2] - tb[2]) * f1 + 0x10) >> 5) + tb[2],
        (((t10[3] - tb[3]) * f0 + (t01[3] - tb[3]) * f1 + 0x10) >> 5) + tb[3],
    ]
}

/// texture.h `sample_texture`.
pub(super) fn sample_texture(
    c: &Ctx,
    t: &Tile,
    tm: &[u16; 2048],
    st: [i32; 2],
    convert_one: bool,
    bilerp: bool,
    prev: [i32; 4],
) -> [i32; 4] {
    let s = clamp_and_shift_coord(t.flags & CLAMP_S != 0, st[0], t.slo_sh3, t.shi, t.s_clamp_val, t.shift_s);
    let tc = clamp_and_shift_coord(t.flags & CLAMP_T != 0, st[1], t.tlo_sh3, t.thi, t.t_clamp_val, t.shift_t);

    // Hot path for standard non-YUV, non-convert_one bilerp sampling (both direct and TLUT,
    // plus 1-tap point-sampled non-TLUT). Dispatches format ONCE per pixel and pushes rare
    // YUV / convert_one / mid_texel / non-bilerp paths out-of-line.
    if !convert_one && bilerp && t.fmt != FMT_YUV {
        let frac0 = s & 31;
        let frac1 = tc & 31;
        if !c.tlut {
            let (si, ti) = (s >> 5, tc >> 5);
            let s0 = texel_mask_s(t, si);
            let t0_raw = texel_mask_t(t, ti);
            let t0 = t0_raw & 0xff;
            if !c.sample_quad || (frac0 == 0 && frac1 == 0) {
                let pt = [s0, t0];
                return match (t.fmt, t.size) {
                    (FMT_RGBA, 2) => rgba16(t, tm, pt),
                    (FMT_RGBA, 3) => rgba32(t, tm, pt),
                    (FMT_IA, 1) => ia8(t, tm, pt),
                    (FMT_IA, 2) => ia16(t, tm, pt),
                    (FMT_IA, 0) => ia4(t, tm, pt),
                    (FMT_RGBA, 0) | (FMT_I, 0) => rgba4(t, tm, pt),
                    (FMT_RGBA, 1) | (FMT_CI, 1) | (FMT_I, 1) => rgba8(t, tm, pt),
                    (FMT_CI, 0) => ci4(t, tm, pt),
                    (FMT_CI, _) | (FMT_I, _) | (FMT_IA, 3) => ci32(t, tm, pt),
                    _ => [0; 4],
                };
            }
            if !(c.mid_texel && frac0 == 0x10 && frac1 == 0x10) {
                let s1 = texel_mask_s(t, si + 1);
                let t1_raw = texel_mask_t(t, ti + 1);
                let t1 = t0 + (t1_raw - t0_raw).max(-255);
                let upper = frac0 + frac1 >= 32;
                let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                let row0 = t.offset.wrapping_add(t.stride.wrapping_mul(t0 as u32));
                let row1 = t.offset.wrapping_add(t.stride.wrapping_mul(t1 as u32));
                let (sb, rb) = if upper { (s1, row1) } else { (s0, row0) };
                macro_rules! bilerp3 {
                    ($f:ident) => {{
                        let base_st = if upper { [s1, t1] } else { [s0, t0] };
                        let tb = $f(t, tm, base_st);
                        let t10 = if f0 != 0 { $f(t, tm, [s1, t0]) } else { tb };
                        let t01 = if f1 != 0 { $f(t, tm, [s0, t1]) } else { tb };
                        bilerp3_channels(tb, t10, t01, f0, f1)
                    }};
                }
                return match (t.fmt, t.size) {
                    (FMT_RGBA, 2) => {
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let xb = if upper { x1 } else { x0 };
                        let wb = raw16_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw16_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw16_row(tm, row1, x1, s0) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            convert_rgba16(wb)
                        } else {
                            bilerp3_rgba16(wb, w10, w01, f0, f1)
                        }
                    }
                    (FMT_RGBA, 3) => {
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let xb = if upper { x1 } else { x0 };
                        let wb = rgba32_raw(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { rgba32_raw(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { rgba32_raw(tm, row1, x1, s0) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            convert_rgba32(wb)
                        } else {
                            bilerp3_rgba32(wb, w10, w01, f0, f1)
                        }
                    }
                    (FMT_IA, 1) => {
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let xb = if upper { x1 } else { x0 };
                        let wb = raw8_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw8_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw8_row(tm, row1, x1, s0) } else { wb };
                        let exp = |v: u32| (v | (v << 4)) as i32;
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            let i = exp(wb >> 4);
                            [i, i, i, exp(wb & 0xf)]
                        } else {
                            bilerp3_ia(
                                exp(wb >> 4), exp(wb & 0xf),
                                exp(w10 >> 4), exp(w10 & 0xf),
                                exp(w01 >> 4), exp(w01 & 0xf),
                                f0, f1,
                            )
                        }
                    }
                    (FMT_IA, 2) => {
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let xb = if upper { x1 } else { x0 };
                        let wb = raw16_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw16_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw16_row(tm, row1, x1, s0) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            convert_ia16(wb)
                        } else {
                            bilerp3_ia(
                                (wb >> 8) as i32, (wb & 0xff) as i32,
                                (w10 >> 8) as i32, (w10 & 0xff) as i32,
                                (w01 >> 8) as i32, (w01 & 0xff) as i32,
                                f0, f1,
                            )
                        }
                    }
                    (FMT_IA, 0) => {
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let xb = if upper { x1 } else { x0 };
                        let wb = raw4_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw4_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw4_row(tm, row1, x1, s0) } else { wb };
                        let i_of = |w: u32| {
                            let i = w & 0xe;
                            ((i << 4) | (i << 1) | (i >> 2)) as i32
                        };
                        let a_of = |w: u32| ((w & 1) * 0xff) as i32;
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            let i = i_of(wb);
                            [i, i, i, a_of(wb)]
                        } else {
                            bilerp3_ia(i_of(wb), a_of(wb), i_of(w10), a_of(w10), i_of(w01), a_of(w01), f0, f1)
                        }
                    }
                    (FMT_RGBA, 0) | (FMT_I, 0) => {
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let xb = if upper { x1 } else { x0 };
                        let wb = raw4_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw4_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw4_row(tm, row1, x1, s0) } else { wb };
                        let v = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            ((wb << 4) | wb) as i32
                        } else {
                            bilerp3_scalar(
                                ((wb << 4) | wb) as i32,
                                ((w10 << 4) | w10) as i32,
                                ((w01 << 4) | w01) as i32,
                                f0, f1,
                            )
                        };
                        [v; 4]
                    }
                    (FMT_RGBA, 1) | (FMT_CI, 1) | (FMT_I, 1) => {
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let xb = if upper { x1 } else { x0 };
                        let wb = raw8_row(tm, rb, xb, sb) as i32;
                        let w10 = if f0 != 0 { raw8_row(tm, row0, x0, s1) as i32 } else { wb };
                        let w01 = if f1 != 0 { raw8_row(tm, row1, x1, s0) as i32 } else { wb };
                        let v = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            wb
                        } else {
                            bilerp3_scalar(wb, w10, w01, f0, f1)
                        };
                        [v; 4]
                    }
                    (FMT_CI, 0) => bilerp3!(ci4),
                    (FMT_CI, _) | (FMT_I, _) | (FMT_IA, 3) => bilerp3!(ci32),
                    _ => [0; 4],
                };
            }
        } else if t.fmt <= FMT_I && !(c.mid_texel && frac0 == 0x10 && frac1 == 0x10) {
            let (si, ti) = (s >> 5, tc >> 5);
            let s0 = texel_mask_s(t, si);
            let t0_raw = texel_mask_t(t, ti);
            let t0 = t0_raw & 0xff;
            let ty = c.tlut_type;
            if frac0 == 0 && frac1 == 0 {
                let pt = [s0, t0];
                return match t.size {
                    0 => ci4_tlut(t, tm, pt, 0, 1, ty),
                    1 => ci8_tlut(t, tm, pt, 0, 1, ty),
                    _ => ci32_tlut(t, tm, pt, 0, 1, ty),
                };
            }
            if c.sample_quad {
                let s1 = texel_mask_s(t, si + 1);
                let t1_raw = texel_mask_t(t, ti + 1);
                let t1 = t0 + (t1_raw - t0_raw).max(-255);
                let upper = frac0 + frac1 >= 32;
                let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                let xor = if upper { 2 } else { 1 };
                let base_lut = if upper { 3 } else { 0 };
                let row0 = t.offset.wrapping_add(t.stride.wrapping_mul(t0 as u32));
                let row1 = t.offset.wrapping_add(t.stride.wrapping_mul(t1 as u32));
                let x0_8 = ((t0 as u32 & 1) << 2) ^ 3;
                let x1_8 = ((t1 as u32 & 1) << 2) ^ 3;
                let (sb, rb, xb) = if upper { (s1, row1, x1_8) } else { (s0, row0, x0_8) };
                return match t.size {
                    0 => {
                        let pal = t.palette_hi;
                        let wb = ci4_tlut_raw(tm, pal, rb, xb, sb, base_lut, xor);
                        let w10 = if f0 != 0 { ci4_tlut_raw(tm, pal, row0, x0_8, s1, 1, xor) } else { wb };
                        let w01 = if f1 != 0 { ci4_tlut_raw(tm, pal, row1, x1_8, s0, 2, xor) } else { wb };
                        bilerp3_tlut_words(wb, w10, w01, f0, f1, ty)
                    }
                    1 => {
                        let wb = ci8_tlut_raw(tm, rb, xb, sb, base_lut, xor);
                        let w10 = if f0 != 0 { ci8_tlut_raw(tm, row0, x0_8, s1, 1, xor) } else { wb };
                        let w01 = if f1 != 0 { ci8_tlut_raw(tm, row1, x1_8, s0, 2, xor) } else { wb };
                        bilerp3_tlut_words(wb, w10, w01, f0, f1, ty)
                    }
                    _ => {
                        let base_st = if upper { [s1, t1] } else { [s0, t0] };
                        let tb = ci32_tlut(t, tm, base_st, base_lut, xor, ty);
                        let t10 = if f0 != 0 { ci32_tlut(t, tm, [s1, t0], 1, xor, ty) } else { tb };
                        let t01 = if f1 != 0 { ci32_tlut(t, tm, [s0, t1], 2, xor, ty) } else { tb };
                        bilerp3_channels(tb, t10, t01, f0, f1)
                    }
                };
            }
        }
    }

    sample_texture_slow(c, t, tm, s, tc, convert_one, bilerp, prev)
}

#[inline(never)]
fn prep_st_coords(t: &Tile, sts: &[[i32; 2]], st_work: &mut [[i32; 2]]) -> bool {
    let clamp_s = t.flags & CLAMP_S != 0;
    let clamp_t = t.flags & CLAMP_T != 0;
    let sh_s = t.shift_s;
    let sh_t = t.shift_t;
    let n = sts.len();
    if n == 0 {
        return true;
    }
    let st_work = &mut st_work[..n];
    if sh_s < 11 && sh_t < 11 {
        let slo = t.slo_sh3;
        let tlo = t.tlo_sh3;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if sh_s == sh_t && n >= 2 {
            use std::arch::wasm32::*;
            let v_min = i32x4_splat(-0x8000);
            let v_max = i32x4_splat(0x7fff);
            let v_lo = i32x4(slo, tlo, slo, tlo);
            let sh = sh_s as u32;
            let sp = sts.as_ptr();
            let dp = st_work.as_mut_ptr();
            if !clamp_s && !clamp_t {
                // SAFETY: `n >= 2` so `sts[0..2]` and `st_work[0..2]` are 16 contiguous bytes.
                let (mut v_tref, mut v_tdiff) = unsafe {
                    let v = v128_load(sp.cast());
                    let c = i32x4_min(i32x4_max(v, v_min), v_max);
                    let shifted = if sh == 0 { c } else { i32x4_shr(c, sh) };
                    let res = i32x4_sub(shifted, v_lo);
                    v128_store(dp.cast(), res);
                    let tref = i32x4_shuffle::<1, 1, 1, 1>(res, res);
                    (tref, v128_xor(res, tref))
                };
                let mut k = 2usize;
                if sh == 0 {
                    while k + 2 <= n {
                        // SAFETY: `k + 2 <= n`.
                        unsafe {
                            let v = v128_load(sp.add(k).cast());
                            let c = i32x4_min(i32x4_max(v, v_min), v_max);
                            let res = i32x4_sub(c, v_lo);
                            v128_store(dp.add(k).cast(), res);
                            v_tdiff = v128_or(v_tdiff, v128_xor(res, v_tref));
                        }
                        k += 2;
                    }
                } else {
                    while k + 2 <= n {
                        // SAFETY: `k + 2 <= n`.
                        unsafe {
                            let v = v128_load(sp.add(k).cast());
                            let c = i32x4_shr(i32x4_min(i32x4_max(v, v_min), v_max), sh);
                            let res = i32x4_sub(c, v_lo);
                            v128_store(dp.add(k).cast(), res);
                            v_tdiff = v128_or(v_tdiff, v128_xor(res, v_tref));
                        }
                        k += 2;
                    }
                }
                let mut t_diff = i32x4_extract_lane::<1>(v_tdiff) | i32x4_extract_lane::<3>(v_tdiff);
                let _ = &mut v_tref;
                if k < n {
                    let t_ref = i32x4_extract_lane::<1>(v_tref);
                    let [s0, t0] = sts[k];
                    let tc = (t0.clamp(-0x8000, 0x7fff) >> sh_t) - tlo;
                    t_diff |= tc ^ t_ref;
                    st_work[k] = [(s0.clamp(-0x8000, 0x7fff) >> sh_s) - slo, tc];
                }
                return t_diff == 0;
            }
            let v_hi = i32x4(t.shi, t.thi, t.shi, t.thi);
            let v_cv = i32x4(t.s_clamp_val, t.t_clamp_val, t.s_clamp_val, t.t_clamp_val);
            let v_zero = i32x4_splat(0);
            let cm_s = if clamp_s { -1 } else { 0 };
            let cm_t = if clamp_t { -1 } else { 0 };
            let v_cmask = i32x4(cm_s, cm_t, cm_s, cm_t);
            // SAFETY: `n >= 2`.
            let (v_tref, mut v_tdiff) = unsafe {
                let v = v128_load(sp.cast());
                let clamped = i32x4_min(i32x4_max(v, v_min), v_max);
                let c = if sh == 0 { clamped } else { i32x4_shr(clamped, sh) };
                let sub = i32x4_sub(c, v_lo);
                let over = i32x4_ge(i32x4_shr(c, 3), v_hi);
                let cl = v128_bitselect(v_cv, i32x4_max(sub, v_zero), over);
                let res = v128_bitselect(cl, sub, v_cmask);
                v128_store(dp.cast(), res);
                let tref = i32x4_shuffle::<1, 1, 1, 1>(res, res);
                (tref, v128_xor(res, tref))
            };
            let mut k = 2usize;
            while k + 2 <= n {
                // SAFETY: `k + 2 <= n`.
                unsafe {
                    let v = v128_load(sp.add(k).cast());
                    let clamped = i32x4_min(i32x4_max(v, v_min), v_max);
                    let c = if sh == 0 { clamped } else { i32x4_shr(clamped, sh) };
                    let sub = i32x4_sub(c, v_lo);
                    let over = i32x4_ge(i32x4_shr(c, 3), v_hi);
                    let cl = v128_bitselect(v_cv, i32x4_max(sub, v_zero), over);
                    let res = v128_bitselect(cl, sub, v_cmask);
                    v128_store(dp.add(k).cast(), res);
                    v_tdiff = v128_or(v_tdiff, v128_xor(res, v_tref));
                }
                k += 2;
            }
            let mut t_diff = i32x4_extract_lane::<1>(v_tdiff) | i32x4_extract_lane::<3>(v_tdiff);
            if k < n {
                let t_ref = i32x4_extract_lane::<1>(v_tref);
                let [s0, t0] = sts[k];
                let cs = s0.clamp(-0x8000, 0x7fff) >> sh_s;
                let ct = t0.clamp(-0x8000, 0x7fff) >> sh_t;
                let sc = if clamp_s {
                    if (cs >> 3) >= t.shi { t.s_clamp_val } else { (cs - slo).max(0) }
                } else {
                    cs - slo
                };
                let tc = if clamp_t {
                    if (ct >> 3) >= t.thi { t.t_clamp_val } else { (ct - tlo).max(0) }
                } else {
                    ct - tlo
                };
                t_diff |= tc ^ t_ref;
                st_work[k] = [sc, tc];
            }
            return t_diff == 0;
        }
        let mut t_ref = 0i32;
        let mut t_diff = 0i32;
        match (clamp_s, clamp_t) {
            (false, false) => {
                for k in 0..n {
                    let [s0, t0] = sts[k];
                    let tc = (t0.clamp(-0x8000, 0x7fff) >> sh_t) - tlo;
                    if k == 0 { t_ref = tc; } else { t_diff |= tc ^ t_ref; }
                    st_work[k] = [(s0.clamp(-0x8000, 0x7fff) >> sh_s) - slo, tc];
                }
            }
            (true, true) => {
                let shi = t.shi;
                let scv = t.s_clamp_val;
                let thi = t.thi;
                let tcv = t.t_clamp_val;
                for k in 0..n {
                    let [s0, t0] = sts[k];
                    let cs = s0.clamp(-0x8000, 0x7fff) >> sh_s;
                    let ct = t0.clamp(-0x8000, 0x7fff) >> sh_t;
                    let tc = if (ct >> 3) >= thi { tcv } else { (ct - tlo).max(0) };
                    if k == 0 { t_ref = tc; } else { t_diff |= tc ^ t_ref; }
                    st_work[k] = [if (cs >> 3) >= shi { scv } else { (cs - slo).max(0) }, tc];
                }
            }
            (true, false) => {
                let shi = t.shi;
                let scv = t.s_clamp_val;
                for k in 0..n {
                    let [s0, t0] = sts[k];
                    let cs = s0.clamp(-0x8000, 0x7fff) >> sh_s;
                    let tc = (t0.clamp(-0x8000, 0x7fff) >> sh_t) - tlo;
                    if k == 0 { t_ref = tc; } else { t_diff |= tc ^ t_ref; }
                    st_work[k] = [if (cs >> 3) >= shi { scv } else { (cs - slo).max(0) }, tc];
                }
            }
            (false, true) => {
                let thi = t.thi;
                let tcv = t.t_clamp_val;
                for k in 0..n {
                    let [s0, t0] = sts[k];
                    let ct = t0.clamp(-0x8000, 0x7fff) >> sh_t;
                    let tc = if (ct >> 3) >= thi { tcv } else { (ct - tlo).max(0) };
                    if k == 0 { t_ref = tc; } else { t_diff |= tc ^ t_ref; }
                    st_work[k] = [(s0.clamp(-0x8000, 0x7fff) >> sh_s) - slo, tc];
                }
            }
        }
        return t_diff == 0;
    }
    shift_clamp_axis(clamp_s, sh_s, t.slo_sh3, t.shi, t.s_clamp_val, sts, st_work, 0);
    shift_clamp_axis(clamp_t, sh_t, t.tlo_sh3, t.thi, t.t_clamp_val, sts, st_work, 1);
    let t_ref = st_work[0][1];
    st_work[1..].iter().all(|p| p[1] == t_ref)
}

#[inline(never)]
fn shift_clamp_axis(
    clamp: bool,
    sh: i32,
    lo: i32,
    hi: i32,
    clamp_val: i32,
    sts: &[[i32; 2]],
    st_work: &mut [[i32; 2]],
    axis: usize,
) {
    let n = sts.len();
    if sh < 11 {
        if !clamp {
            for k in 0..n {
                st_work[k][axis] = (sts[k][axis].clamp(-0x8000, 0x7fff) >> sh) - lo;
            }
        } else {
            for k in 0..n {
                let c = sts[k][axis].clamp(-0x8000, 0x7fff) >> sh;
                st_work[k][axis] = if (c >> 3) >= hi { clamp_val } else { (c - lo).max(0) };
            }
        }
    } else {
        let lsh = 32 - sh;
        if !clamp {
            for k in 0..n {
                let c = (sts[k][axis].clamp(-0x8000, 0x7fff) << lsh) >> 16;
                st_work[k][axis] = c - lo;
            }
        } else {
            for k in 0..n {
                let c = (sts[k][axis].clamp(-0x8000, 0x7fff) << lsh) >> 16;
                st_work[k][axis] = if (c >> 3) >= hi { clamp_val } else { (c - lo).max(0) };
            }
        }
    }
}

/// Batch-sample `sts.len()` coordinates for standard non-YUV, `bilerp=true`, `convert_one=false`
/// sampling into `out[..sts.len()]`. Hoists tile format, TLUT, filter mode, clamp/shift flags,
/// and TMEM strides ONCE per span chunk instead of re-dispatching on every pixel.
#[inline(never)]
pub(super) fn sample_span_rgba(
    c: &Ctx,
    t: &Tile,
    tm: &[u16; 2048],
    sts: &[[i32; 2]],
    st_work: &mut [[i32; 2]],
    out: &mut [[i32; 4]],
) {
    debug_assert!(t.fmt != FMT_YUV);
    debug_assert!(out.len() >= sts.len() && st_work.len() >= sts.len());
    let n = sts.len();
    if n == 0 {
        return;
    }
    let st_work = &mut st_work[..n];
    let out = &mut out[..n];
    let s_mb = t.s_mirror_bit;
    let s_ma = t.s_mask_and;
    let t_mb = t.t_mirror_bit;
    let t_ma = t.t_mask_and;
    let offset = t.offset;
    let stride = t.stride;
    let no_mirror = (s_mb | t_mb) == 0 && t_ma <= 255;

    macro_rules! prep_coords {
        () => {
            prep_st_coords(t, sts, st_work)
        };
    }
    macro_rules! mask_s {
        ($v:expr) => {{
            let v = $v;
            if s_mb == 0 { v & s_ma } else { (v ^ ((v & s_mb) - 1).max(0)) & s_ma }
        }};
    }
    macro_rules! mask_t {
        ($v:expr) => {{
            let v = $v;
            (v ^ ((v & t_mb) - 1).max(0)) & t_ma
        }};
    }
    macro_rules! mask_t_quad {
        ($ti:expr) => {{
            let ti = $ti;
            if no_mirror {
                (ti & t_ma, (ti + 1) & t_ma)
            } else {
                let t0_raw = mask_t!(ti);
                let t0 = t0_raw & 0xff;
                let t1_raw = mask_t!(ti + 1);
                (t0, t0 + (t1_raw - t0_raw).max(-255))
            }
        }};
    }
    macro_rules! mask_st_quad {
        ($si:expr, $ti:expr) => {{
            let si = $si;
            let ti = $ti;
            if no_mirror {
                (si & s_ma, (si + 1) & s_ma, ti & t_ma, (ti + 1) & t_ma)
            } else {
                let s0 = mask_s!(si);
                let t0_raw = mask_t!(ti);
                let t0 = t0_raw & 0xff;
                let s1 = mask_s!(si + 1);
                let t1_raw = mask_t!(ti + 1);
                let t1 = t0 + (t1_raw - t0_raw).max(-255);
                (s0, s1, t0, t1)
            }
        }};
    }
    macro_rules! mask_st_pt {
        ($si:expr, $ti:expr) => {{
            let si = $si;
            let ti = $ti;
            if no_mirror {
                (si & s_ma, ti & t_ma)
            } else {
                (mask_s!(si), mask_t!(ti) & 0xff)
            }
        }};
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_v128 {
        ($dst:expr, $v:expr) => {
            // SAFETY: `[i32; 4]` is 16 contiguous writable bytes.
            unsafe { std::arch::wasm32::v128_store($dst.as_mut_ptr().cast(), $v) }
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_rgba16 {
        ($dst:expr, $w:expr) => {
            store_v128!($dst, convert_rgba16_v128($w))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_bilerp2_rgba16 {
        ($dst:expr, $wb:expr, $w10:expr, $f0:expr) => {
            store_v128!($dst, bilerp2_rgba16_v128($wb, $w10, $f0))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_bilerp3_rgba16 {
        ($dst:expr, $wb:expr, $w10:expr, $w01:expr, $f0:expr, $f1:expr) => {
            store_v128!($dst, bilerp3_rgba16_v128($wb, $w10, $w01, $f0, $f1))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_rgba32 {
        ($dst:expr, $w:expr) => {
            store_v128!($dst, convert_rgba32_v128($w))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_bilerp2_rgba32 {
        ($dst:expr, $wb:expr, $w10:expr, $f0:expr) => {
            store_v128!($dst, bilerp2_rgba32_v128($wb, $w10, $f0))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_bilerp3_rgba32 {
        ($dst:expr, $wb:expr, $w10:expr, $w01:expr, $f0:expr, $f1:expr) => {
            store_v128!($dst, bilerp3_rgba32_v128($wb, $w10, $w01, $f0, $f1))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_splat {
        ($dst:expr, $v:expr) => {
            store_v128!($dst, std::arch::wasm32::i32x4_splat($v))
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_ia {
        ($dst:expr, $i:expr, $a:expr) => {{
            use std::arch::wasm32::*;
            store_v128!($dst, i32x4_replace_lane::<3>(i32x4_splat($i), $a))
        }};
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! load_lut {
        ($lut:expr, $idx:expr) => {
            // SAFETY: `$lut[$idx]` is `[i32; 4]` (16 contiguous readable bytes).
            unsafe { std::arch::wasm32::v128_load($lut[$idx].as_ptr().cast()) }
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! store_lut {
        ($dst:expr, $v:expr) => {
            store_v128!($dst, $v)
        };
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! bilerp3_lut {
        ($vb:expr, $v10:expr, $v01:expr, $f0:expr, $f1:expr) => {{
            use std::arch::wasm32::*;
            let d0 = i32x4_mul(i32x4_sub($v10, $vb), i32x4_splat($f0));
            let d1 = i32x4_mul(i32x4_sub($v01, $vb), i32x4_splat($f1));
            i32x4_add(i32x4_shr(i32x4_add(i32x4_add(d0, d1), i32x4_splat(0x10)), 5), $vb)
        }};
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    macro_rules! bilerp2_lut {
        ($vb:expr, $v10:expr, $f0:expr) => {{
            use std::arch::wasm32::*;
            let d0 = i32x4_mul(i32x4_sub($v10, $vb), i32x4_splat($f0));
            i32x4_add(i32x4_shr(i32x4_add(d0, i32x4_splat(0x10)), 5), $vb)
        }};
    }

    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_rgba16 {
        ($dst:expr, $w:expr) => {
            $dst = convert_rgba16($w)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_bilerp2_rgba16 {
        ($dst:expr, $wb:expr, $w10:expr, $f0:expr) => {
            $dst = bilerp2_rgba16($wb, $w10, $f0)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_bilerp3_rgba16 {
        ($dst:expr, $wb:expr, $w10:expr, $w01:expr, $f0:expr, $f1:expr) => {
            $dst = bilerp3_rgba16($wb, $w10, $w01, $f0, $f1)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_rgba32 {
        ($dst:expr, $w:expr) => {
            $dst = convert_rgba32($w)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_bilerp2_rgba32 {
        ($dst:expr, $wb:expr, $w10:expr, $f0:expr) => {
            $dst = bilerp2_rgba32($wb, $w10, $f0)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_bilerp3_rgba32 {
        ($dst:expr, $wb:expr, $w10:expr, $w01:expr, $f0:expr, $f1:expr) => {
            $dst = bilerp3_rgba32($wb, $w10, $w01, $f0, $f1)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_splat {
        ($dst:expr, $v:expr) => {
            $dst = [$v; 4]
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_ia {
        ($dst:expr, $i:expr, $a:expr) => {{
            let _i = $i;
            $dst = [_i, _i, _i, $a];
        }};
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! load_lut {
        ($lut:expr, $idx:expr) => {
            $lut[$idx]
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! store_lut {
        ($dst:expr, $v:expr) => {
            $dst = $v
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! bilerp3_lut {
        ($vb:expr, $v10:expr, $v01:expr, $f0:expr, $f1:expr) => {
            bilerp3_channels($vb, $v10, $v01, $f0, $f1)
        };
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    macro_rules! bilerp2_lut {
        ($vb:expr, $v10:expr, $f0:expr) => {
            [
                ((($v10[0] - $vb[0]) * $f0 + 0x10) >> 5) + $vb[0],
                ((($v10[1] - $vb[1]) * $f0 + 0x10) >> 5) + $vb[1],
                ((($v10[2] - $vb[2]) * $f0 + 0x10) >> 5) + $vb[2],
                ((($v10[3] - $vb[3]) * $f0 + 0x10) >> 5) + $vb[3],
            ]
        };
    }

    let mid = c.mid_texel;
    if c.sample_quad {
        if !c.tlut {
            match (t.fmt, t.size) {
                (FMT_RGBA, 2) => {
                    let const_t = prep_coords!();
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let s0 = mask_s!(si);
                                let wb = raw16_row(tm, row0, x0, s0);
                                if f0 == 0 {
                                    store_rgba16!(out[k], wb);
                                } else {
                                    let w10 = raw16_row(tm, row0, x0, mask_s!(si + 1));
                                    if w10 == wb {
                                        store_rgba16!(out[k], wb);
                                    } else {
                                        store_bilerp2_rgba16!(out[k], wb, w10, f0);
                                    }
                                }
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = raw16_row(tm, rb, xb, sb);
                            let w10 = if f0 != 0 { raw16_row(tm, row0, x0, s1) } else { wb };
                            let w01 = if f1 != 0 { raw16_row(tm, row1, x1, s0) } else { wb };
                            if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                store_rgba16!(out[k], wb);
                            } else {
                                store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
                            }
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = raw16_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw16_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw16_row(tm, row1, x1, s0) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            store_rgba16!(out[k], wb);
                        } else {
                            store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
                        }
                    }
                    return;
                }
                (FMT_RGBA, 3) => {
                    let const_t = prep_coords!();
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = rgba32_raw(tm, row0, x0, mask_s!(si));
                                if f0 == 0 {
                                    store_rgba32!(out[k], wb);
                                } else {
                                    let w10 = rgba32_raw(tm, row0, x0, mask_s!(si + 1));
                                    if w10 == wb {
                                        store_rgba32!(out[k], wb);
                                    } else {
                                        store_bilerp2_rgba32!(out[k], wb, w10, f0);
                                    }
                                }
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = rgba32_raw(tm, rb, xb, sb);
                            let w10 = if f0 != 0 { rgba32_raw(tm, row0, x0, s1) } else { wb };
                            let w01 = if f1 != 0 { rgba32_raw(tm, row1, x1, s0) } else { wb };
                            if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                store_rgba32!(out[k], wb);
                            } else {
                                store_bilerp3_rgba32!(out[k], wb, w10, w01, f0, f1);
                            }
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = rgba32_raw(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { rgba32_raw(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { rgba32_raw(tm, row1, x1, s0) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            store_rgba32!(out[k], wb);
                        } else {
                            store_bilerp3_rgba32!(out[k], wb, w10, w01, f0, f1);
                        }
                    }
                    return;
                }
                (FMT_IA, 1) => {
                    let const_t = prep_coords!();
                    let exp = |v: u32| (v | (v << 4)) as i32;
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = raw8_row(tm, row0, x0, mask_s!(si));
                                let (i, a) = if f0 == 0 {
                                    (exp(wb >> 4), exp(wb & 0xf))
                                } else {
                                    let w10 = raw8_row(tm, row0, x0, mask_s!(si + 1));
                                    let ib = exp(wb >> 4);
                                    let ab = exp(wb & 0xf);
                                    if w10 == wb {
                                        (ib, ab)
                                    } else {
                                        let i = (((exp(w10 >> 4) - ib) * f0 + 0x10) >> 5) + ib;
                                        let a = (((exp(w10 & 0xf) - ab) * f0 + 0x10) >> 5) + ab;
                                        (i, a)
                                    }
                                };
                                store_ia!(out[k], i, a);
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = raw8_row(tm, rb, xb, sb);
                            let w10 = if f0 != 0 { raw8_row(tm, row0, x0, s1) } else { wb };
                            let w01 = if f1 != 0 { raw8_row(tm, row1, x1, s0) } else { wb };
                            let (i, a) = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                (exp(wb >> 4), exp(wb & 0xf))
                            } else {
                                (
                                    bilerp3_scalar(exp(wb >> 4), exp(w10 >> 4), exp(w01 >> 4), f0, f1),
                                    bilerp3_scalar(exp(wb & 0xf), exp(w10 & 0xf), exp(w01 & 0xf), f0, f1),
                                )
                            };
                            store_ia!(out[k], i, a);
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = raw8_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw8_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw8_row(tm, row1, x1, s0) } else { wb };
                        let (i, a) = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            (exp(wb >> 4), exp(wb & 0xf))
                        } else {
                            (
                                bilerp3_scalar(exp(wb >> 4), exp(w10 >> 4), exp(w01 >> 4), f0, f1),
                                bilerp3_scalar(exp(wb & 0xf), exp(w10 & 0xf), exp(w01 & 0xf), f0, f1),
                            )
                        };
                        store_ia!(out[k], i, a);
                    }
                    return;
                }
                (FMT_IA, 2) => {
                    let const_t = prep_coords!();
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = raw16_row(tm, row0, x0, mask_s!(si));
                                let (i, a) = if f0 == 0 {
                                    ((wb >> 8) as i32, (wb & 0xff) as i32)
                                } else {
                                    let w10 = raw16_row(tm, row0, x0, mask_s!(si + 1));
                                    let ib = (wb >> 8) as i32;
                                    let ab = (wb & 0xff) as i32;
                                    if w10 == wb {
                                        (ib, ab)
                                    } else {
                                        let i = ((((w10 >> 8) as i32 - ib) * f0 + 0x10) >> 5) + ib;
                                        let a = ((((w10 & 0xff) as i32 - ab) * f0 + 0x10) >> 5) + ab;
                                        (i, a)
                                    }
                                };
                                store_ia!(out[k], i, a);
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = raw16_row(tm, rb, xb, sb);
                            let w10 = if f0 != 0 { raw16_row(tm, row0, x0, s1) } else { wb };
                            let w01 = if f1 != 0 { raw16_row(tm, row1, x1, s0) } else { wb };
                            let (i, a) = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                ((wb >> 8) as i32, (wb & 0xff) as i32)
                            } else {
                                (
                                    bilerp3_scalar((wb >> 8) as i32, (w10 >> 8) as i32, (w01 >> 8) as i32, f0, f1),
                                    bilerp3_scalar((wb & 0xff) as i32, (w10 & 0xff) as i32, (w01 & 0xff) as i32, f0, f1),
                                )
                            };
                            store_ia!(out[k], i, a);
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                        let x1 = ((t1 as u32 & 1) << 1) ^ 1;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = raw16_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw16_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw16_row(tm, row1, x1, s0) } else { wb };
                        let (i, a) = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            ((wb >> 8) as i32, (wb & 0xff) as i32)
                        } else {
                            (
                                bilerp3_scalar((wb >> 8) as i32, (w10 >> 8) as i32, (w01 >> 8) as i32, f0, f1),
                                bilerp3_scalar((wb & 0xff) as i32, (w10 & 0xff) as i32, (w01 & 0xff) as i32, f0, f1),
                            )
                        };
                        store_ia!(out[k], i, a);
                    }
                    return;
                }
                (FMT_IA, 0) => {
                    prep_coords!();
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = raw4_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw4_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw4_row(tm, row1, x1, s0) } else { wb };
                        let i_of = |w: u32| {
                            let i = w & 0xe;
                            ((i << 4) | (i << 1) | (i >> 2)) as i32
                        };
                        let a_of = |w: u32| ((w & 1) * 0xff) as i32;
                        out[k] = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            let i = i_of(wb);
                            [i, i, i, a_of(wb)]
                        } else {
                            bilerp3_ia(i_of(wb), a_of(wb), i_of(w10), a_of(w10), i_of(w01), a_of(w01), f0, f1)
                        };
                    }
                    return;
                }
                (FMT_RGBA, 0) | (FMT_I, 0) => {
                    let const_t = prep_coords!();
                    if const_t && n > 0 {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = raw4_row(tm, row0, x0, mask_s!(si));
                                let v = if f0 == 0 {
                                    ((wb << 4) | wb) as i32
                                } else {
                                    let w10 = raw4_row(tm, row0, x0, mask_s!(si + 1));
                                    let b = ((wb << 4) | wb) as i32;
                                    if w10 == wb {
                                        b
                                    } else {
                                        let b10 = ((w10 << 4) | w10) as i32;
                                        (((b10 - b) * f0 + 0x10) >> 5) + b
                                    }
                                };
                                store_splat!(out[k], v);
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = raw4_row(tm, rb, xb, sb);
                            let w10 = if f0 != 0 { raw4_row(tm, row0, x0, s1) } else { wb };
                            let w01 = if f1 != 0 { raw4_row(tm, row1, x1, s0) } else { wb };
                            let v = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                ((wb << 4) | wb) as i32
                            } else {
                                bilerp3_scalar(
                                    ((wb << 4) | wb) as i32,
                                    ((w10 << 4) | w10) as i32,
                                    ((w01 << 4) | w01) as i32,
                                    f0, f1,
                                )
                            };
                            store_splat!(out[k], v);
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = raw4_row(tm, rb, xb, sb);
                        let w10 = if f0 != 0 { raw4_row(tm, row0, x0, s1) } else { wb };
                        let w01 = if f1 != 0 { raw4_row(tm, row1, x1, s0) } else { wb };
                        let v = if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            ((wb << 4) | wb) as i32
                        } else {
                            bilerp3_scalar(
                                ((wb << 4) | wb) as i32,
                                ((w10 << 4) | w10) as i32,
                                ((w01 << 4) | w01) as i32,
                                f0, f1,
                            )
                        };
                        store_splat!(out[k], v);
                    }
                    return;
                }
                (FMT_RGBA, 1) | (FMT_CI, 1) | (FMT_I, 1) => {
                    let const_t = prep_coords!();
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = raw8_row(tm, row0, x0, mask_s!(si)) as i32;
                                let v = if f0 == 0 {
                                    wb
                                } else {
                                    let w10 = raw8_row(tm, row0, x0, mask_s!(si + 1)) as i32;
                                    if w10 == wb { wb } else { (((w10 - wb) * f0 + 0x10) >> 5) + wb }
                                };
                                store_splat!(out[k], v);
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = raw8_row(tm, rb, xb, sb) as i32;
                            let w10 = if f0 != 0 { raw8_row(tm, row0, x0, s1) as i32 } else { wb };
                            let w01 = if f1 != 0 { raw8_row(tm, row1, x1, s0) as i32 } else { wb };
                            let v = if ((w10 ^ wb) | (w01 ^ wb)) == 0 { wb } else { bilerp3_scalar(wb, w10, w01, f0, f1) };
                            store_splat!(out[k], v);
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = raw8_row(tm, rb, xb, sb) as i32;
                        let w10 = if f0 != 0 { raw8_row(tm, row0, x0, s1) as i32 } else { wb };
                        let w01 = if f1 != 0 { raw8_row(tm, row1, x1, s0) as i32 } else { wb };
                        let v = if ((w10 ^ wb) | (w01 ^ wb)) == 0 { wb } else { bilerp3_scalar(wb, w10, w01, f0, f1) };
                        store_splat!(out[k], v);
                    }
                    return;
                }
                _ => {}
            }
        } else if t.fmt <= FMT_I && !c.tlut_type {
            macro_rules! run_lut_bilerp {
                ($lut:expr, $const_t:expr, $idx_fn:ident) => {{
                    let lut = $lut;
                    if $const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let ib = $idx_fn(tm, row0, x0, mask_s!(si));
                                let vb = load_lut!(lut, ib);
                                if f0 == 0 {
                                    store_lut!(out[k], vb);
                                } else {
                                    let i10 = $idx_fn(tm, row0, x0, mask_s!(si + 1));
                                    let res = if i10 == ib { vb } else { bilerp2_lut!(vb, load_lut!(lut, i10), f0) };
                                    store_lut!(out[k], res);
                                }
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let ib = $idx_fn(tm, rb, xb, sb);
                            let i10 = if f0 != 0 { $idx_fn(tm, row0, x0, s1) } else { ib };
                            let i01 = if f1 != 0 { $idx_fn(tm, row1, x1, s0) } else { ib };
                            let vb = load_lut!(lut, ib);
                            let res = if ((i10 ^ ib) | (i01 ^ ib)) == 0 {
                                vb
                            } else {
                                bilerp3_lut!(vb, load_lut!(lut, i10), load_lut!(lut, i01), f0, f1)
                            };
                            store_lut!(out[k], res);
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let ib = $idx_fn(tm, rb, xb, sb);
                        let i10 = if f0 != 0 { $idx_fn(tm, row0, x0, s1) } else { ib };
                        let i01 = if f1 != 0 { $idx_fn(tm, row1, x1, s0) } else { ib };
                        let vb = load_lut!(lut, ib);
                        let res = if ((i10 ^ ib) | (i01 ^ ib)) == 0 {
                            vb
                        } else {
                            bilerp3_lut!(vb, load_lut!(lut, i10), load_lut!(lut, i01), f0, f1)
                        };
                        store_lut!(out[k], res);
                    }
                    return;
                }};
            }
            match t.size {
                0 => {
                    let const_t = prep_coords!();
                    let pal = t.palette_hi;
                    if (c.tlut_pal_uniform & (1u16 << (pal >> 4))) != 0 {
                        if let Some(full_lut) = c.tlut_rgba16.as_deref() {
                            run_lut_bilerp!(&full_lut[pal as usize..pal as usize + 16], const_t, ci4_idx);
                        }
                    }
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = ci4_tlut_raw(tm, pal, row0, x0, mask_s!(si), 0, 1);
                                if f0 == 0 {
                                    store_rgba16!(out[k], wb);
                                } else {
                                    let w10 = ci4_tlut_raw(tm, pal, row0, x0, mask_s!(si + 1), 1, 1);
                                    if w10 == wb {
                                        store_rgba16!(out[k], wb);
                                    } else {
                                        store_bilerp2_rgba16!(out[k], wb, w10, f0);
                                    }
                                }
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let xor = if upper { 2 } else { 1 };
                            let base_lut = if upper { 3 } else { 0 };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = ci4_tlut_raw(tm, pal, rb, xb, sb, base_lut, xor);
                            let w10 = if f0 != 0 { ci4_tlut_raw(tm, pal, row0, x0, s1, 1, xor) } else { wb };
                            let w01 = if f1 != 0 { ci4_tlut_raw(tm, pal, row1, x1, s0, 2, xor) } else { wb };
                            if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                store_rgba16!(out[k], wb);
                            } else {
                                store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
                            }
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let xor = if upper { 2 } else { 1 };
                        let base_lut = if upper { 3 } else { 0 };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = ci4_tlut_raw(tm, pal, rb, xb, sb, base_lut, xor);
                        let w10 = if f0 != 0 { ci4_tlut_raw(tm, pal, row0, x0, s1, 1, xor) } else { wb };
                        let w01 = if f1 != 0 { ci4_tlut_raw(tm, pal, row1, x1, s0, 2, xor) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            store_rgba16!(out[k], wb);
                        } else {
                            store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
                        }
                    }
                    return;
                }
                1 => {
                    let const_t = prep_coords!();
                    if c.tlut_pal_uniform == 0xffff {
                        if let Some(full_lut) = c.tlut_rgba16.as_deref() {
                            run_lut_bilerp!(&full_lut[..], const_t, ci8_idx);
                        }
                    }
                    if const_t {
                        let tc = st_work[0][1];
                        let frac1 = tc & 31;
                        let (t0, t1) = mask_t_quad!(tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        if frac1 == 0 {
                            for k in 0..n {
                                let s = st_work[k][0];
                                let f0 = s & 31;
                                let si = s >> 5;
                                let wb = ci8_tlut_raw(tm, row0, x0, mask_s!(si), 0, 1);
                                if f0 == 0 {
                                    store_rgba16!(out[k], wb);
                                } else {
                                    let w10 = ci8_tlut_raw(tm, row0, x0, mask_s!(si + 1), 1, 1);
                                    if w10 == wb {
                                        store_rgba16!(out[k], wb);
                                    } else {
                                        store_bilerp2_rgba16!(out[k], wb, w10, f0);
                                    }
                                }
                            }
                            return;
                        }
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let mid_row = mid && frac1 == 0x10;
                        for k in 0..n {
                            let s = st_work[k][0];
                            let frac0 = s & 31;
                            if mid_row && frac0 == 0x10 {
                                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                                continue;
                            }
                            let si = s >> 5;
                            let (s0, s1) = (mask_s!(si), mask_s!(si + 1));
                            let upper = frac0 + frac1 >= 32;
                            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                            let xor = if upper { 2 } else { 1 };
                            let base_lut = if upper { 3 } else { 0 };
                            let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                            let wb = ci8_tlut_raw(tm, rb, xb, sb, base_lut, xor);
                            let w10 = if f0 != 0 { ci8_tlut_raw(tm, row0, x0, s1, 1, xor) } else { wb };
                            let w01 = if f1 != 0 { ci8_tlut_raw(tm, row1, x1, s0, 2, xor) } else { wb };
                            if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                                store_rgba16!(out[k], wb);
                            } else {
                                store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
                            }
                        }
                        return;
                    }
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (frac0, frac1) = (s & 31, tc & 31);
                        if mid && frac0 == 0x10 && frac1 == 0x10 {
                            out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                            continue;
                        }
                        let (s0, s1, t0, t1) = mask_st_quad!(s >> 5, tc >> 5);
                        let upper = frac0 + frac1 >= 32;
                        let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
                        let xor = if upper { 2 } else { 1 };
                        let base_lut = if upper { 3 } else { 0 };
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let row1 = offset.wrapping_add(stride.wrapping_mul(t1 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let x1 = ((t1 as u32 & 1) << 2) ^ 3;
                        let (sb, rb, xb) = if upper { (s1, row1, x1) } else { (s0, row0, x0) };
                        let wb = ci8_tlut_raw(tm, rb, xb, sb, base_lut, xor);
                        let w10 = if f0 != 0 { ci8_tlut_raw(tm, row0, x0, s1, 1, xor) } else { wb };
                        let w01 = if f1 != 0 { ci8_tlut_raw(tm, row1, x1, s0, 2, xor) } else { wb };
                        if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                            store_rgba16!(out[k], wb);
                        } else {
                            store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
                        }
                    }
                    return;
                }
                _ => {}
            }
        }
    } else if !c.tlut {
        match (t.fmt, t.size) {
            (FMT_RGBA, 2) => {
                let const_t = prep_coords!();
                if const_t {
                    let ti = st_work[0][1] >> 5;
                    let t0 = if no_mirror { ti & t_ma } else { mask_t!(ti) & 0xff };
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                    if s_mb == 0 {
                        for k in 0..n {
                            let s0 = (st_work[k][0] >> 5) & s_ma;
                            store_rgba16!(out[k], raw16_row(tm, row0, x0, s0));
                        }
                    } else {
                        for k in 0..n {
                            let s0 = mask_s!(st_work[k][0] >> 5);
                            store_rgba16!(out[k], raw16_row(tm, row0, x0, s0));
                        }
                    }
                    return;
                }
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                    store_rgba16!(out[k], raw16_row(tm, row0, x0, s0));
                }
                return;
            }
            (FMT_RGBA, 3) => {
                let const_t = prep_coords!();
                if const_t {
                    let ti = st_work[0][1] >> 5;
                    let t0 = if no_mirror { ti & t_ma } else { mask_t!(ti) & 0xff };
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                    for k in 0..n {
                        let s0 = mask_s!(st_work[k][0] >> 5);
                        store_rgba32!(out[k], rgba32_raw(tm, row0, x0, s0));
                    }
                    return;
                }
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                    store_rgba32!(out[k], rgba32_raw(tm, row0, x0, s0));
                }
                return;
            }
            (FMT_IA, 1) => {
                let const_t = prep_coords!();
                if const_t {
                    let ti = st_work[0][1] >> 5;
                    let t0 = if no_mirror { ti & t_ma } else { mask_t!(ti) & 0xff };
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    for k in 0..n {
                        let s0 = mask_s!(st_work[k][0] >> 5);
                        let w = raw8_row(tm, row0, x0, s0);
                        let i = ((w >> 4) | (w & 0xf0)) as i32;
                        let a = ((w & 0xf) | ((w & 0xf) << 4)) as i32;
                        store_ia!(out[k], i, a);
                    }
                    return;
                }
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    let w = raw8_row(tm, row0, x0, s0);
                    let i = ((w >> 4) | (w & 0xf0)) as i32;
                    let a = ((w & 0xf) | ((w & 0xf) << 4)) as i32;
                    store_ia!(out[k], i, a);
                }
                return;
            }
            (FMT_IA, 2) => {
                let const_t = prep_coords!();
                if const_t {
                    let ti = st_work[0][1] >> 5;
                    let t0 = if no_mirror { ti & t_ma } else { mask_t!(ti) & 0xff };
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                    for k in 0..n {
                        let s0 = mask_s!(st_work[k][0] >> 5);
                        let w = raw16_row(tm, row0, x0, s0);
                        store_ia!(out[k], (w >> 8) as i32, (w & 0xff) as i32);
                    }
                    return;
                }
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 1) ^ 1;
                    let w = raw16_row(tm, row0, x0, s0);
                    store_ia!(out[k], (w >> 8) as i32, (w & 0xff) as i32);
                }
                return;
            }
            (FMT_IA, 0) => {
                prep_coords!();
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    let w = raw4_row(tm, row0, x0, s0);
                    let i = w & 0xe;
                    let i = ((i << 4) | (i << 1) | (i >> 2)) as i32;
                    store_ia!(out[k], i, ((w & 1) * 0xff) as i32);
                }
                return;
            }
            (FMT_RGBA, 0) | (FMT_I, 0) => {
                prep_coords!();
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    let w = raw4_row(tm, row0, x0, s0);
                    store_splat!(out[k], ((w << 4) | w) as i32);
                }
                return;
            }
            (FMT_RGBA, 1) | (FMT_CI, 1) | (FMT_I, 1) => {
                let const_t = prep_coords!();
                if const_t {
                    let ti = st_work[0][1] >> 5;
                    let t0 = if no_mirror { ti & t_ma } else { mask_t!(ti) & 0xff };
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    for k in 0..n {
                        let s0 = mask_s!(st_work[k][0] >> 5);
                        store_splat!(out[k], raw8_row(tm, row0, x0, s0) as i32);
                    }
                    return;
                }
                for k in 0..n {
                    let [s, tc] = st_work[k];
                    let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    store_splat!(out[k], raw8_row(tm, row0, x0, s0) as i32);
                }
                return;
            }
            _ => {}
        }
    } else if t.fmt <= FMT_I && !c.tlut_type && t.size <= 1 {
        let const_t = prep_coords!();
        let pal = t.palette_hi;
        let is_ci4 = t.size == 0;
        let lut_ok = if is_ci4 {
            (c.tlut_pal_uniform & (1u16 << (pal >> 4))) != 0
        } else {
            c.tlut_pal_uniform == 0xffff
        };
        if lut_ok {
            if let Some(full_lut) = c.tlut_rgba16.as_deref() {
                if const_t {
                    let ti = st_work[0][1] >> 5;
                    let t0 = if no_mirror { ti & t_ma } else { mask_t!(ti) & 0xff };
                    let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                    let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                    if is_ci4 {
                        let lut = &full_lut[pal as usize..pal as usize + 16];
                        for k in 0..n {
                            let s0 = mask_s!(st_work[k][0] >> 5);
                            let v = load_lut!(lut, ci4_idx(tm, row0, x0, s0));
                            store_lut!(out[k], v);
                        }
                    } else {
                        for k in 0..n {
                            let s0 = mask_s!(st_work[k][0] >> 5);
                            let v = load_lut!(full_lut, ci8_idx(tm, row0, x0, s0));
                            store_lut!(out[k], v);
                        }
                    }
                    return;
                }
                if is_ci4 {
                    let lut = &full_lut[pal as usize..pal as usize + 16];
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let v = load_lut!(lut, ci4_idx(tm, row0, x0, s0));
                        store_lut!(out[k], v);
                    }
                } else {
                    for k in 0..n {
                        let [s, tc] = st_work[k];
                        let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
                        let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
                        let x0 = ((t0 as u32 & 1) << 2) ^ 3;
                        let v = load_lut!(full_lut, ci8_idx(tm, row0, x0, s0));
                        store_lut!(out[k], v);
                    }
                }
                return;
            }
        }
        for k in 0..n {
            let [s, tc] = st_work[k];
            let (frac0, frac1) = (s & 31, tc & 31);
            if mid && frac0 == 0x10 && frac1 == 0x10 {
                out[k] = sample_texture_slow(c, t, tm, s, tc, false, true, [0; 4]);
                continue;
            }
            let (s0, t0) = mask_st_pt!(s >> 5, tc >> 5);
            let upper = frac0 + frac1 >= 32;
            let (f0, f1) = if upper { (32 - frac1, 32 - frac0) } else { (frac0, frac1) };
            let xor = if upper { 2 } else { 1 };
            let base_lut = if upper { 3 } else { 0 };
            let row0 = offset.wrapping_add(stride.wrapping_mul(t0 as u32));
            let x0 = ((t0 as u32 & 1) << 2) ^ 3;
            let idx = if is_ci4 {
                let b = t8(tm, (row0.wrapping_add(s0 as u32 >> 1) & 0x7ff) ^ x0);
                ((b >> ((!s0 as u32 & 1) * 4)) & 0xf) | pal
            } else {
                t8(tm, (row0.wrapping_add(s0 as u32) & 0x7ff) ^ x0)
            };
            let wb = tlut_raw(tm, idx, base_lut, xor);
            let w10 = if f0 != 0 { tlut_raw(tm, idx, 1, xor) } else { wb };
            let w01 = if f1 != 0 { tlut_raw(tm, idx, 2, xor) } else { wb };
            if ((w10 ^ wb) | (w01 ^ wb)) == 0 {
                store_rgba16!(out[k], wb);
            } else {
                store_bilerp3_rgba16!(out[k], wb, w10, w01, f0, f1);
            }
        }
        return;
    }

    for k in 0..n {
        out[k] = sample_texture(c, t, tm, sts[k], false, true, [0; 4]);
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sample_texture_slow(
    c: &Ctx,
    t: &Tile,
    tm: &[u16; 2048],
    s: i32,
    tc: i32,
    convert_one: bool,
    bilerp: bool,
    prev: [i32; 4],
) -> [i32; 4] {
    let tlut = c.tlut;
    let sample_quad = c.sample_quad;

    let frac = if sample_quad || tlut { [s & 31, tc & 31] } else { [0, 0] };
    let mut sum_frac = frac[0] + frac[1];
    let (s, tc) = (s >> 5, tc >> 5);
    let s0 = texel_mask_s(t, s);
    let mut t0 = texel_mask_t(t, tc);
    let mut s1 = texel_mask_s(t, s + 1);
    let mut t1 = texel_mask_t(t, tc + 1);
    let tdiff = (t1 - t0).max(-255);
    t1 = (t0 & 0xff) + tdiff;
    t0 &= 0xff;

    let mid_texel = c.mid_texel && bilerp && frac == [0x10, 0x10];
    let upper_lut = sum_frac >= 0x20;
    if mid_texel {
        sum_frac = 0;
    }
    let yuv = t.fmt == FMT_YUV;
    let mut base_st = if sum_frac >= 0x20 { [s1, t1] } else { [s0, t0] };
    let chroma_frac = ((s0 & 1) << 4) | (frac[0] >> 1);

    let (mut tb, mut t10, mut t01, mut t11) = ([0; 4], [0; 4], [0; 4], [0; 4]);
    let ff = if sum_frac >= 32 { [32 - frac[1], 32 - frac[0]] } else { frac };
    let fast_bilerp = !convert_one && !yuv && !mid_texel && bilerp && (sample_quad || tlut);
    let need_t10 = if fast_bilerp { ff[0] != 0 } else { sample_quad || (tlut && bilerp) };
    let need_t01 = if fast_bilerp { ff[1] != 0 } else { sample_quad || (tlut && bilerp) };
    if tlut {
        if !sample_quad {
            base_st = [s0, t0];
            s1 = s0;
            t1 = t0;
        }
        // Every format reads the palette here; YUV reads nothing (parallel-rdp has no case for it).
        if t.fmt != FMT_YUV && t.fmt <= FMT_I {
            let upper = sum_frac >= 0x20;
            let xor = if upper_lut { 2 } else { 1 };
            let ty = c.tlut_type;
            let base_lut = if upper { 3 } else { 0 };
            macro_rules! fetch_tlut {
                ($f:ident) => {{
                    tb = $f(t, tm, base_st, base_lut, xor, ty);
                    if bilerp {
                        if need_t10 {
                            t10 = $f(t, tm, [s1, t0], 1, xor, ty);
                        }
                        if need_t01 {
                            t01 = $f(t, tm, [s0, t1], 2, xor, ty);
                        }
                    }
                    if mid_texel {
                        t11 = $f(t, tm, [s1, t1], 3, xor, ty);
                    }
                }};
            }
            match t.size {
                0 => fetch_tlut!(ci4_tlut),
                1 => fetch_tlut!(ci8_tlut),
                _ => fetch_tlut!(ci32_tlut),
            }
        }
    } else if yuv {
        let cx0 = (s0 >> 1) as u32;
        let cx1 = ((s1 + (s1 - s0)) >> 1) as u32;
        tb = yuv16(t, tm, [s0, t0], cx0);
        if sample_quad {
            t10 = yuv16(t, tm, [s1, t0], cx1);
            t01 = yuv16(t, tm, [s0, t1], cx0);
            t11 = yuv16(t, tm, [s1, t1], cx1);
        }
    } else {
        macro_rules! fetch_tex {
            ($f:ident) => {{
                tb = $f(t, tm, base_st);
                if sample_quad {
                    if need_t10 {
                        t10 = $f(t, tm, [s1, t0]);
                    }
                    if need_t01 {
                        t01 = $f(t, tm, [s0, t1]);
                    }
                }
                if mid_texel {
                    t11 = $f(t, tm, [s1, t1]);
                }
            }};
        }
        match (t.fmt, t.size) {
            (FMT_RGBA, 2) => fetch_tex!(rgba16),
            (FMT_RGBA, 3) => fetch_tex!(rgba32),
            (FMT_IA, 1) => fetch_tex!(ia8),
            (FMT_IA, 2) => fetch_tex!(ia16),
            (FMT_IA, 0) => fetch_tex!(ia4),
            (FMT_RGBA, 0) | (FMT_I, 0) => fetch_tex!(rgba4),
            (FMT_RGBA, 1) | (FMT_CI, 1) | (FMT_I, 1) => fetch_tex!(rgba8),
            (FMT_CI, 0) => fetch_tex!(ci4),
            (FMT_CI, _) | (FMT_I, _) | (FMT_IA, 3) => fetch_tex!(ci32),
            _ => {}
        }
    }

    let lo = |v: [i32; 4]| [v[0], v[1]];
    let hi = |v: [i32; 4]| [v[2], v[3]];
    let accum: [i32; 4];
    if convert_one {
        let p = prev.map(sext9);
        if sample_quad {
            let mid_rg = if yuv { c.mid_texel && chroma_frac == 0x10 && frac[1] == 0x10 } else { mid_texel };
            let mid_ba = mid_texel;
            let upper_ba = sum_frac >= 32;
            let upper_rg = if yuv { chroma_frac + frac[1] >= 32 && !mid_rg } else { upper_ba };
            let f_rg = if upper_rg { [p[1], p[0]] } else { [p[0], p[1]] };
            let f_ba = if upper_ba { [p[1], p[0]] } else { [p[0], p[1]] };
            let conv = |mid: bool, f: [i32; 2], upper: bool, k: [usize; 2]| -> [i32; 2] {
                let mut o = [0; 2];
                for (n, &ch) in k.iter().enumerate() {
                    o[n] = if mid {
                        f[0] * (t01[ch] - t11[ch]) + f[1] * (t10[ch] - t11[ch]) + ((tb[ch] - t11[ch]) << 6) + 0x80
                    } else {
                        let base = if upper && yuv { t11[ch] } else { tb[ch] };
                        f[0] * (t10[ch] - base) + f[1] * (t01[ch] - base) + 0x80
                    };
                }
                o
            };
            let rg = conv(mid_rg, f_rg, upper_rg, [0, 1]);
            let ba = conv(mid_ba, f_ba, upper_ba, [2, 3]);
            accum = [(rg[0] >> 8) + p[2], (rg[1] >> 8) + p[2], (ba[0] >> 8) + p[2], (ba[1] >> 8) + p[2]];
        } else {
            accum = [p[2]; 4];
        }
    } else if yuv {
        if sample_quad {
            let (ch, lu);
            if bilerp {
                let mid_chroma = c.mid_texel && chroma_frac == 0x10 && frac[1] == 0x10;
                ch = if mid_chroma {
                    let f = |k: usize| (tb[k] + t10[k] + t11[k] + t01[k] + 2) >> 2;
                    [f(0), f(1)]
                } else {
                    bilinear_3tap(lo(tb), lo(t10), lo(t01), lo(t11), [chroma_frac, frac[1]])
                };
                lu = if mid_texel {
                    let f = |k: usize| (tb[k] + t10[k] + t11[k] + t01[k] + 2) >> 2;
                    [f(2), f(3)]
                } else {
                    bilinear_3tap(hi(tb), hi(t10), hi(t01), hi(t11), frac)
                };
            } else {
                lu = if frac[0] + frac[1] >= 32 { hi(t11) } else { hi(tb) };
                ch = if chroma_frac + frac[1] >= 32 { lo(t11) } else { lo(tb) };
            }
            accum = [ch[0], ch[1], lu[0], lu[1]];
        } else {
            accum = tb;
        }
    } else if mid_texel {
        accum = [0, 1, 2, 3].map(|k| (tb[k] + t01[k] + t10[k] + t11[k] + 2) >> 2);
    } else if bilerp && (sample_quad || tlut) {
        accum = match (ff[0], ff[1]) {
            (0, 0) => tb,
            (f0, 0) => [
                (((t10[0] - tb[0]) * f0 + 0x10) >> 5) + tb[0],
                (((t10[1] - tb[1]) * f0 + 0x10) >> 5) + tb[1],
                (((t10[2] - tb[2]) * f0 + 0x10) >> 5) + tb[2],
                (((t10[3] - tb[3]) * f0 + 0x10) >> 5) + tb[3],
            ],
            (0, f1) => [
                (((t01[0] - tb[0]) * f1 + 0x10) >> 5) + tb[0],
                (((t01[1] - tb[1]) * f1 + 0x10) >> 5) + tb[1],
                (((t01[2] - tb[2]) * f1 + 0x10) >> 5) + tb[2],
                (((t01[3] - tb[3]) * f1 + 0x10) >> 5) + tb[3],
            ],
            (f0, f1) => [
                (((t10[0] - tb[0]) * f0 + (t01[0] - tb[0]) * f1 + 0x10) >> 5) + tb[0],
                (((t10[1] - tb[1]) * f0 + (t01[1] - tb[1]) * f1 + 0x10) >> 5) + tb[1],
                (((t10[2] - tb[2]) * f0 + (t01[2] - tb[2]) * f1 + 0x10) >> 5) + tb[2],
                (((t10[3] - tb[3]) * f0 + (t01[3] - tb[3]) * f1 + 0x10) >> 5) + tb[3],
            ],
        };
    } else {
        accum = tb;
    }

    if !bilerp && !convert_one {
        texture_convert_factors(accum, c.factors)
    } else {
        accum
    }
}

const PERSPECTIVE: [(i32, i32); 64] = [
    (0x4000, -252 * 4), (0x3f04, -244 * 4), (0x3e10, -238 * 4), (0x3d22, -230 * 4),
    (0x3c3c, -223 * 4), (0x3b5d, -218 * 4), (0x3a83, -210 * 4), (0x39b1, -205 * 4),
    (0x38e4, -200 * 4), (0x381c, -194 * 4), (0x375a, -189 * 4), (0x369d, -184 * 4),
    (0x35e5, -179 * 4), (0x3532, -175 * 4), (0x3483, -170 * 4), (0x33d9, -166 * 4),
    (0x3333, -162 * 4), (0x3291, -157 * 4), (0x31f4, -155 * 4), (0x3159, -150 * 4),
    (0x30c3, -147 * 4), (0x3030, -143 * 4), (0x2fa1, -140 * 4), (0x2f15, -137 * 4),
    (0x2e8c, -134 * 4), (0x2e06, -131 * 4), (0x2d83, -128 * 4), (0x2d03, -125 * 4),
    (0x2c86, -123 * 4), (0x2c0b, -120 * 4), (0x2b93, -117 * 4), (0x2b1e, -115 * 4),
    (0x2aab, -113 * 4), (0x2a3a, -110 * 4), (0x29cc, -108 * 4), (0x2960, -106 * 4),
    (0x28f6, -104 * 4), (0x288e, -102 * 4), (0x2828, -100 * 4), (0x27c4, -98 * 4),
    (0x2762, -96 * 4), (0x2702, -94 * 4), (0x26a4, -92 * 4), (0x2648, -91 * 4),
    (0x25ed, -89 * 4), (0x2594, -87 * 4), (0x253d, -86 * 4), (0x24e7, -85 * 4),
    (0x2492, -83 * 4), (0x243f, -81 * 4), (0x23ee, -80 * 4), (0x239e, -79 * 4),
    (0x234f, -77 * 4), (0x2302, -76 * 4), (0x22b6, -74 * 4), (0x226c, -74 * 4),
    (0x2222, -72 * 4), (0x21da, -71 * 4), (0x2193, -70 * 4), (0x214d, -69 * 4),
    (0x2108, -67 * 4), (0x20c5, -67 * 4), (0x2082, -65 * 4), (0x2041, -65 * 4),
];

/// Precompute `(rcp, shift, temp_mask)` for a fixed `w = stw[2]` (returns `None` if `w <= 0`).
/// Allows scanlines with constant `w` (`dw_dx == 0`) or vertical walls (`dw_dy == 0`) to reuse
/// the reciprocal lookup across pixels with bit-exact results.
#[inline(always)]
pub(super) fn perspective_rcp(w: i32) -> Option<(i32, i32, i32)> {
    if w <= 0 {
        return None;
    }
    let w = w & 0x7fff;
    let shift = if w == 0 { 14 } else { (w.leading_zeros() as i32) - 17 };
    let normout = (w << shift) & 0x3fff;
    let wnorm = normout & 0xff;
    let (tx, ty) = PERSPECTIVE[((normout >> 8) & 63) as usize];
    let rcp = ((ty * wnorm) >> 10) + tx;
    let temp_mask = ((1i32 << 30) - 1) & -((1i32 << 29) >> shift);
    Some((rcp, shift, temp_mask))
}

/// Apply a precomputed `(rcp, shift, temp_mask)` from [`perspective_rcp`] to `(s, t)`.
#[inline(always)]
pub(super) fn perspective_apply(
    s: i32,
    t: i32,
    rcp: i32,
    shift: i32,
    temp_mask: i32,
    overflow: &mut bool,
) -> [i32; 2] {
    let mut prod0 = s.wrapping_mul(rcp);
    let mut prod1 = t.wrapping_mul(rcp);
    let oob0 = prod0 & temp_mask;
    let oob1 = prod1 & temp_mask;
    let (mut t0, mut t1) = if shift != 14 {
        let sh = 13 - shift;
        prod0 >>= sh;
        prod1 >>= sh;
        (prod0, prod1)
    } else {
        (prod0 << 1, prod1 << 1)
    };
    if oob0 != 0 && oob0 != temp_mask {
        t0 = if prod0 & (1 << 29) == 0 { 0x7fff } else { -0x8000 };
        *overflow = true;
    }
    if oob1 != 0 && oob1 != temp_mask {
        t1 = if prod1 & (1 << 29) == 0 { 0x7fff } else { -0x8000 };
        *overflow = true;
    }
    [t0.clamp(-0x10000, 0xffff), t1.clamp(-0x10000, 0xffff)]
}

/// perspective.h `perspective_divide`: S and T divided by W.
#[inline]
pub(super) fn perspective_divide(stw: [i32; 3], overflow: &mut bool) -> [i32; 2] {
    let Some((rcp, shift, temp_mask)) = perspective_rcp(stw[2]) else {
        *overflow = true;
        return [0x7fff, 0x7fff];
    };
    perspective_apply(stw[0], stw[1], rcp, shift, temp_mask, overflow)
}

/// texture.h `compute_lod_2cycle`: picks the two tiles and returns the LOD fraction.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_lod_2cycle(
    tile0: &mut u32,
    tile1: &mut u32,
    max_level: u32,
    min_lod: i32,
    st: [i32; 2],
    st_dx: [i32; 2],
    st_dy: [i32; 2],
    perspective_overflow: bool,
    tex_lod: bool,
    sharpen: bool,
    detail: bool,
) -> i32 {
    let mut magnify = false;
    let distant;
    let mut tile_offset = 0u32;
    let lod_frac;
    if perspective_overflow {
        distant = true;
        lod_frac = 0xff;
    } else {
        let a = |v: i32| v ^ (v >> 31);
        let dx = [a(st_dx[0].wrapping_sub(st[0])), a(st_dx[1].wrapping_sub(st[1]))];
        let dy = [a(st_dy[0].wrapping_sub(st[0])), a(st_dy[1].wrapping_sub(st[1]))];
        let max_d = dx[0].max(dy[0]).max(dx[1].max(dy[1]));
        if max_d >= 0x4000 {
            distant = true;
            lod_frac = 0xff;
            tile_offset = max_level;
        } else if max_d < 32 {
            distant = max_level == 0;
            magnify = true;
            lod_frac = if !sharpen && !detail {
                if distant {
                    0xff
                } else {
                    0
                }
            } else {
                (((min_lod.max(max_d)) << 3) + if sharpen { -0x100 } else { 0 }) as i16 as i32
            };
        } else {
            let v = max_d >> 5;
            let mip_base = if v == 0 { 0 } else { 31 - v.leading_zeros() as i32 }.max(0);
            distant = mip_base as u32 >= max_level;
            if distant && !sharpen && !detail {
                lod_frac = 0xff;
            } else {
                lod_frac = ((max_d << 3) >> mip_base) & 0xff;
                tile_offset = mip_base as u32;
            }
        }
    }
    if tex_lod {
        if distant {
            tile_offset = max_level;
        }
        if !detail {
            *tile0 = (*tile0 + tile_offset) & 7;
            *tile1 = if distant || (!sharpen && magnify) { *tile0 } else { (*tile0 + 1) & 7 };
        } else {
            *tile1 = (*tile0 + tile_offset + if distant || magnify { 1 } else { 2 }) & 7;
            *tile0 = (*tile0 + tile_offset + if magnify { 0 } else { 1 }) & 7;
        }
    }
    lod_frac
}
