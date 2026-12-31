//! The pixel back end: framebuffer and Z-buffer memory (with the hidden ninth bits), the color
//! combiner, the depth test, the blender, dithering, and the fill and copy writes.
//! @ref LLP 0004
//!
//! Ported from parallel-rdp (MIT, © 2020 Themaister; notice in `rdp.rs`):
//! `shaders/memory_interfacing.h`, `shaders/combiner.h`, `shaders/clamping.h`,
//! `shaders/depth_test.h`, `shaders/z_encode.h`, `shaders/blender.h`, `shaders/dither.h`,
//! `shaders/coverage.h` (`blend_coverage`) and `luts.hpp` (`blender_lut`, in
//! `blend_divider.bin`, byte for byte).

use super::raster::{Ctx, Shaded};
use super::{Dirty, Hidden, RdpState};

pub(super) const FMT_I4: u32 = 0;
pub(super) const FMT_I8: u32 = 1;
pub(super) const FMT_RGBA5551: u32 = 2;
pub(super) const FMT_IA88: u32 = 3;
pub(super) const FMT_RGBA8888: u32 = 4;

/// The final-cycle blend divider (parallel-rdp `luts.hpp` `blender_lut`).
static BLEND_DIVIDER: &[u8; 0x8000] = include_bytes!("blend_divider.bin");

/// The bound color and depth images.
pub(super) struct Fb {
    pub(super) fmt: u32,
    /// Bytes per pixel as parallel-rdp's `fb_size`: 0, 1, 2 or 4.
    pub(super) size: u32,
    pub(super) dx_mask: i32,
    pub(super) dx_shift: i32,
    pub(super) addr_index: u32,
    pub(super) depth_index: u32,
    pub(super) width: u32,
    pub(super) alias: bool,
    ram_len: usize,
}

impl Fb {
    pub(super) fn new(s: &RdpState, ram_len: usize) -> Fb {
        let w0 = (s.color_image >> 32) as u32;
        let w1 = s.color_image as u32;
        let fmt_bits = (w0 >> 21) & 7;
        let addr = w1 & 0x00ff_ffff;
        let fmt = match (w0 >> 19) & 3 {
            0 => FMT_I4,
            1 => FMT_I8,
            2 if fmt_bits != 0 => FMT_IA88,
            2 => FMT_RGBA5551,
            _ => FMT_RGBA8888,
        };
        let (size, dx_mask, dx_shift, addr_index) = match fmt {
            FMT_I4 => (0, 0, 0, addr),
            FMT_I8 => (1, !7, 3, addr),
            FMT_RGBA5551 | FMT_IA88 => (2, !3, 2, addr >> 1),
            _ => (4, !1, 1, addr >> 2),
        };
        Fb {
            fmt,
            size,
            dx_mask,
            dx_shift,
            addr_index,
            depth_index: s.mask_image >> 1,
            width: (w0 & 1023) + 1,
            alias: addr == s.mask_image,
            ram_len,
        }
    }
    #[inline]
    fn wrap(&self, byte: usize) -> usize {
        if self.ram_len.is_power_of_two() {
            byte & (self.ram_len - 1)
        } else {
            byte % self.ram_len
        }
    }
}

/// Fill `buf` (even byte length) with a repeated 4-byte pattern, using 32-byte Wasm SIMD128 stores.
#[inline(never)]
pub(super) fn fill_u32_pattern(buf: &mut [u8], word4: [u8; 4]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let pat = u32x4_splat(u32::from_ne_bytes(word4));
        let (chunks32, rem32) = buf.as_chunks_mut::<32>();
        for c in chunks32 {
            // SAFETY: `c` is 32 writable bytes; Wasm `v128.store` accepts any alignment.
            unsafe {
                let p = c.as_mut_ptr();
                v128_store(p.cast(), pat);
                v128_store(p.add(16).cast(), pat);
            }
        }
        let (chunks16, rem16) = rem32.as_chunks_mut::<16>();
        for c in chunks16 {
            unsafe { v128_store(c.as_mut_ptr().cast(), pat) };
        }
        let (chunks4, rem4) = rem16.as_chunks_mut::<4>();
        for c in chunks4 {
            *c = word4;
        }
        if rem4.len() == 2 {
            rem4[0] = word4[0];
            rem4[1] = word4[1];
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let word8 = [
            word4[0], word4[1], word4[2], word4[3],
            word4[0], word4[1], word4[2], word4[3],
        ];
        let (chunks8, rem8) = buf.as_chunks_mut::<8>();
        for c in chunks8 {
            *c = word8;
        }
        let (chunks4, rem4) = rem8.as_chunks_mut::<4>();
        for c in chunks4 {
            *c = word4;
        }
        if rem4.len() == 2 {
            rem4[0] = word4[0];
            rem4[1] = word4[1];
        }
    }
}

/// Fill pixels `x0..=x1` of row `y` in one pass, for a 16- or 32-bit framebuffer whose row
/// doesn't wrap around RDRAM. Works identically whether or not `fb.alias` is set, because
/// `Px::fill_color` replaces every colour channel and never sets `depth_dirty`, and `Px::store`
/// never writes depth when `fb.alias` is true. Gives the same bytes, hidden bits and dirty range
/// as `Px::load` + `Px::fill_color` + `Px::store` on each pixel (`fast_fill_matches_general`).
/// Returns false, writing nothing, when the row doesn't qualify.
#[allow(clippy::too_many_arguments)]
pub(super) fn fill_row(fb: &Fb, hidden: &mut Hidden, ram: &mut [u8], x0: u32, x1: u32, y: u32, col: u32, dirty: &mut Dirty) -> bool {
    let first = fb.addr_index.wrapping_add(fb.width * y + x0) as usize;
    let count = (x1 - x0 + 1) as usize;
    match fb.fmt {
        FMT_RGBA5551 | FMT_IA88 => {
            let (a0, a1) = (first * 2, (first + count) * 2);
            if a1 > ram.len() {
                return false;
            }
            let half = |i: usize| (col >> (((i & 1) ^ 1) * 16)) as u16;
            let (even, odd) = (half(0), half(1));
            let pair = if first & 1 == 0 { [even, odd] } else { [odd, even] };
            let word4 = [
                (pair[0] >> 8) as u8,
                pair[0] as u8,
                (pair[1] >> 8) as u8,
                pair[1] as u8,
            ];
            fill_u32_pattern(&mut ram[a0..a1], word4);
            dirty.mark(a0, a1 - a0);
            let (he, ho) = (((even & 1) * 3) as u8, ((odd & 1) * 3) as u8);
            if he == ho {
                hidden.set_range(first, first + count, he);
            } else {
                for i in first..first + count {
                    hidden.set(i, if i & 1 == 0 { he } else { ho });
                }
            }
            true
        }
        FMT_RGBA8888 => {
            let (a0, a1) = (first * 4, (first + count) * 4);
            if a1 > ram.len() {
                return false;
            }
            fill_u32_pattern(&mut ram[a0..a1], col.to_be_bytes());
            dirty.mark(a0, a1 - a0);
            let (h0, h1) = ((((col >> 16) & 1) * 3) as u8, ((col & 1) * 3) as u8);
            if h0 == h1 {
                hidden.set_range(first * 2, (first + count) * 2, h0);
            } else {
                for i in first..first + count {
                    hidden.set(i * 2, h0);
                    hidden.set(i * 2 + 1, h1);
                }
            }
            true
        }
        _ => false,
    }
}

/// One pixel's color and depth while it is processed (memory_interfacing.h).
#[derive(Default)]
pub(super) struct Px {
    color: [i32; 4],
    color_dirty: bool,
    depth: i32,
    dz: i32,
    depth_dirty: bool,
    cindex: u32,
    dindex: u32,
}

#[inline]
fn r16(ram: &[u8], at: usize) -> u32 {
    u32::from(ram[at]) << 8 | u32::from(ram[at + 1])
}
#[inline]
fn w16(ram: &mut [u8], at: usize, v: u32, dirty: &mut Dirty) {
    ram[at] = (v >> 8) as u8;
    ram[at + 1] = v as u8;
    dirty.mark(at, 2);
}

impl Px {
    pub(super) fn color_alpha_cvg(&self) -> i32 {
        self.color[3] & 0xe0
    }
    #[inline]
    pub(super) fn depth(&self) -> i32 {
        self.depth
    }
    #[inline]
    pub(super) fn dz(&self) -> i32 {
        self.dz
    }
    #[inline]
    pub(super) fn set_cindex(&mut self, fb: &Fb, x: u32, y: u32) {
        self.color_dirty = false;
        self.cindex = fb.addr_index.wrapping_add(fb.width * y + x);
    }
    #[cold]
    #[inline(never)]
    pub(super) fn load_color(&mut self, fb: &Fb, hidden: &Hidden, ram: &[u8], x: u32, y: u32) {
        self.color_dirty = false;
        let index = fb.addr_index.wrapping_add(fb.width * y + x);
        self.cindex = index;
        match fb.fmt {
            FMT_I4 | FMT_I8 => {
                let a = fb.wrap(index as usize);
                let v = i32::from(ram[a]);
                self.color = [v, v, v, i32::from(hidden.get(a >> 1))];
            }
            FMT_RGBA5551 => {
                let a = fb.wrap(index as usize * 2);
                let w = r16(ram, a);
                let h = u32::from(hidden.get(a >> 1));
                self.color = [
                    (w >> 8 & 0xf8) as i32,
                    (w >> 3 & 0xf8) as i32,
                    (w << 2 & 0xf8) as i32,
                    ((h << 5 | (w & 1) << 7) & 0xff) as i32,
                ];
            }
            FMT_IA88 => {
                let a = fb.wrap(index as usize * 2);
                let w = r16(ram, a);
                let i = (w >> 8) as i32;
                self.color = [i, i, i, (w & 0xff) as i32];
            }
            _ => {
                let a = fb.wrap(index as usize * 4);
                self.color = [ram[a].into(), ram[a + 1].into(), ram[a + 2].into(), ram[a + 3].into()];
            }
        }
    }
    #[cold]
    #[inline(never)]
    pub(super) fn load_depth(&mut self, fb: &Fb, hidden: &Hidden, ram: &[u8], x: u32, y: u32) {
        self.depth_dirty = false;
        let dindex = fb.depth_index.wrapping_add(fb.width * y + x);
        self.dindex = dindex;
        let a = fb.wrap(dindex as usize * 2);
        let w = r16(ram, a);
        self.depth = (w >> 2) as i32;
        self.dz = (u32::from(hidden.get(a >> 1)) | (w & 3) << 2) as i32;
    }
    #[inline]
    pub(super) fn set_dindex(&mut self, fb: &Fb, x: u32, y: u32) {
        self.depth_dirty = false;
        self.dindex = fb.depth_index.wrapping_add(fb.width * y + x);
    }
    #[inline]
    pub(super) fn clear_depth_dirty(&mut self) {
        self.depth_dirty = false;
    }

    /// `init_tile`: load the pixel's color and depth.
    #[cold]
    #[inline(never)]
    pub(super) fn load(&mut self, fb: &Fb, hidden: &Hidden, ram: &[u8], x: u32, y: u32) {
        self.load_color(fb, hidden, ram, x, y);
        self.load_depth(fb, hidden, ram, x, y);
    }

    /// Fill one pixel of a framebuffer that doesn't alias the depth buffer, without reading it:
    /// `load` + `fill_color` + `store` give the same writes, because a fill replaces every
    /// colour channel it writes and never touches depth.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn fill_at(&mut self, fb: &Fb, hidden: &mut Hidden, ram: &mut [u8], x: u32, y: u32, col: u32, dirty: &mut Dirty) {
        self.color_dirty = false;
        self.depth_dirty = false;
        self.cindex = fb.addr_index.wrapping_add(fb.width * y + x);
        self.fill_color(fb, col);
        self.store(fb, hidden, ram, dirty);
    }

    /// `finish_tile`: write back what changed.
    #[cold]
    #[inline(never)]
    pub(super) fn store(&mut self, fb: &Fb, hidden: &mut Hidden, ram: &mut [u8], dirty: &mut Dirty) {
        if self.color_dirty {
            let c = self.color;
            match fb.fmt {
                FMT_I4 => {
                    let a = fb.wrap(self.cindex as usize);
                    ram[a] = 0;
                    dirty.mark(a, 1);
                    if a & 1 != 0 {
                        hidden.set(a >> 1, c[3] as u8);
                    }
                }
                FMT_I8 => {
                    let a = fb.wrap(self.cindex as usize);
                    let col = if a & 1 != 0 { c[1] } else { c[0] } as u8;
                    ram[a] = col;
                    dirty.mark(a, 1);
                    if a & 1 != 0 {
                        hidden.set(a >> 1, (col & 1) * 3);
                    }
                }
                FMT_RGBA5551 => {
                    let a = fb.wrap(self.cindex as usize * 2);
                    let cov = (c[3] as u32 & 0xff) >> 5;
                    let w = (c[0] as u32 & 0xf8) << 8 | (c[1] as u32 & 0xf8) << 3 | (c[2] as u32 & 0xf8) >> 2 | cov >> 2;
                    w16(ram, a, w, dirty);
                    hidden.set(a >> 1, (cov & 3) as u8);
                }
                FMT_IA88 => {
                    let a = fb.wrap(self.cindex as usize * 2);
                    let w = (c[0] as u32 & 0xff) << 8 | (c[3] as u32 & 0xff);
                    w16(ram, a, w, dirty);
                    hidden.set(a >> 1, ((c[3] & 1) * 3) as u8);
                }
                _ => {
                    let a = fb.wrap(self.cindex as usize * 4);
                    for k in 0..4 {
                        ram[a + k] = c[k] as u8;
                    }
                    dirty.mark(a, 4);
                    hidden.set(a >> 1, ((c[1] & 1) * 3) as u8);
                    hidden.set((a >> 1) + 1, ((c[3] & 1) * 3) as u8);
                }
            }
        }
        if !fb.alias && self.depth_dirty {
            let a = fb.wrap(self.dindex as usize * 2);
            w16(ram, a, ((self.depth << 2) as u32 | (self.dz >> 2) as u32) & 0xffff, dirty);
            hidden.set(a >> 1, (self.dz & 3) as u8);
        }
    }

    fn write_color(&mut self, fb: &Fb, c: [i32; 4]) {
        if fb.fmt == FMT_I4 {
            self.color[..3].copy_from_slice(&c[..3]);
        } else {
            self.color = c;
        }
        self.color_dirty = true;
    }

    fn alias_color_to_depth(&mut self, fb: &Fb) {
        let c = self.color;
        match fb.fmt {
            FMT_RGBA5551 => {
                self.dz = ((c[3] >> 3) | (c[2] & 8)) & 0xff;
                self.depth = (c[0] & 0xf8) << 6 | (c[1] & 0xf8) << 1 | (c[2] & 0xf8) >> 4;
            }
            FMT_IA88 => {
                let word = (c[0] << 8) | c[3];
                self.depth = (word >> 2) & 0xffff;
                self.dz = ((word & 3) << 2) | (word & 1) * 3;
            }
            _ => {}
        }
    }

    fn alias_depth_to_color(&mut self, fb: &Fb) {
        let word = (self.depth << 4) | self.dz;
        match fb.fmt {
            FMT_RGBA5551 => {
                self.color[0] = (word >> 10) & 0xf8;
                self.color[1] = (word >> 5) & 0xf8;
                self.color[2] = word & 0xf8;
                self.color[3] = ((word & 7) << 5) & 0xff;
            }
            FMT_IA88 => {
                self.color[0] = (word >> 10) & 0xff;
                self.color[3] = (word >> 2) & 0xff;
            }
            _ => {}
        }
        self.color_dirty = true;
    }

    /// memory_interfacing.h `fill_color`.
    pub(super) fn fill_color(&mut self, fb: &Fb, col: u32) {
        match fb.fmt {
            FMT_RGBA8888 => {
                self.write_color(fb, [(col >> 24) as i32, (col >> 16 & 0xff) as i32, (col >> 8 & 0xff) as i32, (col & 0xff) as i32]);
            }
            FMT_RGBA5551 => {
                let col = col >> (((self.cindex & 1) ^ 1) * 16);
                self.write_color(
                    fb,
                    [
                        (col >> 8 & 0xf8) as i32,
                        (col >> 3 & 0xf8) as i32,
                        (col << 2 & 0xf8) as i32,
                        ((col & 1) * 0xe0) as i32,
                    ],
                );
            }
            FMT_IA88 => {
                let col = (col >> (((self.cindex & 1) ^ 1) * 16)) & 0xffff;
                let r = (col >> 8 & 0xff) as i32;
                self.write_color(fb, [r, r, r, (col & 0xff) as i32]);
            }
            FMT_I8 => {
                let col = ((col >> (((self.cindex & 3) ^ 3) * 8)) & 0xff) as i32;
                self.write_color(fb, [col; 4]);
            }
            _ => {}
        }
        if fb.alias {
            self.alias_color_to_depth(fb);
        }
    }

    /// memory_interfacing.h `copy_pipeline`.
    pub(super) fn copy_pipeline(&mut self, fb: &Fb, word: u32) {
        match fb.fmt {
            FMT_I4 => {
                self.color = [0; 4];
                self.color_dirty = true;
            }
            FMT_I8 => {
                let w = (word & 0xff) as i32;
                self.write_color(fb, [w; 4]);
            }
            FMT_RGBA5551 => {
                self.write_color(
                    fb,
                    [
                        (word >> 8 & 0xf8) as i32,
                        (word >> 3 & 0xf8) as i32,
                        (word << 2 & 0xf8) as i32,
                        ((word & 1) * 0xe0) as i32,
                    ],
                );
            }
            _ => {}
        }
        if fb.alias {
            self.alias_color_to_depth(fb);
        }
    }
}

/// combiner.h `special_expand`: 9-bit sign extension around 0x80.
#[inline]
fn special_expand(v: i32) -> i32 {
    (((v - 0x80) << 23) >> 23) + 0x80
}

#[inline]
fn sext9(v: i32) -> i32 {
    (v << 23) >> 23
}

/// combiner.h `combiner_equation`, one channel.
#[inline]
fn equation(a: i32, b: i32, c: i32, d: i32) -> i32 {
    let c = sext9(c);
    let color = (special_expand(a) - special_expand(b)).wrapping_mul(c).wrapping_add(0x80);
    // The shader narrows `color >> 8` and `d` to 16 bits before adding.
    ((color >> 8) as i16).wrapping_add(special_expand(d) as i16) as i32
}

pub(super) struct CombinerInputs<'a> {
    /// muladd, mulsub, mul, add constants (borrowed from `Ctx`, avoiding a 64-byte copy per pixel).
    pub(super) consts: &'a [[i32; 4]; 4],
    pub(super) shade: [i32; 4],
    pub(super) combined: [i32; 4],
    pub(super) texel0: [i32; 4],
    pub(super) texel1: [i32; 4],
    pub(super) lod_frac: i32,
    pub(super) noise: i32,
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn load_v128(a: &[i32; 4]) -> std::arch::wasm32::v128 {
    // SAFETY: `[i32; 4]` is 16 contiguous initialized bytes; Wasm `v128.load` accepts any alignment.
    unsafe { std::arch::wasm32::v128_load(a.as_ptr().cast()) }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn sext9_shifted_v128(v: std::arch::wasm32::v128, c80: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    i32x4_shr(i32x4_shl(i32x4_sub(v, c80), 23), 23)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn special_expand_v128(v: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let c80 = i32x4_splat(0x80);
    i32x4_add(sext9_shifted_v128(v, c80), c80)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn clamp_9bit_v128(v: std::arch::wasm32::v128) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let s = special_expand_v128(v);
    i32x4_min(i32x4_max(s, i32x4_splat(0)), i32x4_splat(0xff))
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn combine_raw_v128(
    consts: &[[i32; 4]; 4],
    v_shade: std::arch::wasm32::v128,
    v_comb_raw: std::arch::wasm32::v128,
    v_comb_se: std::arch::wasm32::v128,
    v_tex0: std::arch::wasm32::v128,
    v_tex1: std::arch::wasm32::v128,
    lod_frac: i32,
    noise: i32,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let c80 = i32x4_splat(0x80);
    // All non-combined inputs (`tex0`, `tex1`, `shade`, `0x100`, `noise`, `consts` except `k4`/`k5`)
    // lie in `[-128, 256]`, where `special_expand(x) == x` and `sext9(x) == x` (for `[-256, 255]`).
    // Combined inputs are pre-expanded into `v_comb_se` (`special_expand`) and `v_comb_s9` (`sext9`),
    // and `k4`/`k5`/`lod_frac` are expanded inline in their match arms, eliminating 12 SIMD ops/cycle.
    let mut ed = match sel[3] {
        0 => v_comb_se,
        1 => v_tex0,
        2 => v_tex1,
        4 => v_shade,
        6 => i32x4_splat(0x100),
        _ => load_v128(&consts[3]),
    };
    if sel[7] != sel[3] {
        let a3 = match sel[7] {
            0 => i32x4_extract_lane::<3>(v_comb_se),
            1 => i32x4_extract_lane::<3>(v_tex0),
            2 => i32x4_extract_lane::<3>(v_tex1),
            4 => i32x4_extract_lane::<3>(v_shade),
            6 => 0x100,
            _ => consts[3][3],
        };
        ed = i32x4_replace_lane::<3>(ed, a3);
    }
    if rgb_mul_zero {
        if alpha_mul_zero {
            return ed;
        }
        let a0 = match sel[4] {
            0 => i32x4_extract_lane::<3>(v_comb_se),
            1 => i32x4_extract_lane::<3>(v_tex0),
            2 => i32x4_extract_lane::<3>(v_tex1),
            4 => i32x4_extract_lane::<3>(v_shade),
            6 => 0x100,
            _ => consts[0][3],
        };
        let a1 = match sel[5] {
            0 => i32x4_extract_lane::<3>(v_comb_se),
            1 => i32x4_extract_lane::<3>(v_tex0),
            2 => i32x4_extract_lane::<3>(v_tex1),
            4 => i32x4_extract_lane::<3>(v_shade),
            6 => 0x100,
            _ => consts[1][3],
        };
        let a2 = match sel[6] {
            0 => sext9(lod_frac),
            1 => i32x4_extract_lane::<3>(v_tex0),
            2 => i32x4_extract_lane::<3>(v_tex1),
            4 => i32x4_extract_lane::<3>(v_shade),
            _ => consts[2][3],
        };
        let a = ((a0 - a1).wrapping_mul(a2).wrapping_add(0x80) >> 8) + i32x4_extract_lane::<3>(ed);
        return i32x4_replace_lane::<3>(ed, a);
    }

    let mut ma = match sel[0] {
        0 => v_comb_se,
        1 => v_tex0,
        2 => v_tex1,
        4 => v_shade,
        6 => i32x4_splat(0x100),
        7 => i32x4_splat(special_expand(noise)),
        _ => load_v128(&consts[0]),
    };
    let mut ms = match sel[1] {
        0 => v_comb_se,
        1 => v_tex0,
        2 => v_tex1,
        4 => v_shade,
        7 => i32x4_splat(special_expand((consts[1][1] << 8) | consts[1][2])),
        _ => load_v128(&consts[1]),
    };
    let mut mu = match sel[2] {
        0 => i32x4_shr(i32x4_shl(v_comb_raw, 23), 23),
        1 => v_tex0,
        2 => v_tex1,
        4 => v_shade,
        7 => {
            let s9 = i32x4_shr(i32x4_shl(v_comb_raw, 23), 23);
            i32x4_shuffle::<3, 3, 3, 3>(s9, s9)
        }
        8 => i32x4_shuffle::<3, 3, 3, 3>(v_tex0, v_tex0),
        9 => i32x4_shuffle::<3, 3, 3, 3>(v_tex1, v_tex1),
        11 => i32x4_shuffle::<3, 3, 3, 3>(v_shade, v_shade),
        13 => i32x4_splat(sext9(lod_frac)),
        15 => i32x4_splat(sext9((consts[2][1] << 8) | consts[2][2])),
        _ => load_v128(&consts[2]),
    };
    if alpha_mul_zero {
        mu = i32x4_replace_lane::<3>(mu, 0);
    } else {
        if sel[4] != sel[0] || sel[0] == 7 {
            let a0 = match sel[4] {
                0 => i32x4_extract_lane::<3>(v_comb_se),
                1 => i32x4_extract_lane::<3>(v_tex0),
                2 => i32x4_extract_lane::<3>(v_tex1),
                4 => i32x4_extract_lane::<3>(v_shade),
                6 => 0x100,
                _ => consts[0][3],
            };
            ma = i32x4_replace_lane::<3>(ma, a0);
        }
        if sel[5] != sel[1] || sel[1] >= 6 {
            let a1 = match sel[5] {
                0 => i32x4_extract_lane::<3>(v_comb_se),
                1 => i32x4_extract_lane::<3>(v_tex0),
                2 => i32x4_extract_lane::<3>(v_tex1),
                4 => i32x4_extract_lane::<3>(v_shade),
                6 => 0x100,
                _ => consts[1][3],
            };
            ms = i32x4_replace_lane::<3>(ms, a1);
        }
        let a2 = match sel[6] {
            0 => sext9(lod_frac),
            1 => i32x4_extract_lane::<3>(v_tex0),
            2 => i32x4_extract_lane::<3>(v_tex1),
            4 => i32x4_extract_lane::<3>(v_shade),
            _ => consts[2][3],
        };
        mu = i32x4_replace_lane::<3>(mu, a2);
    }
    let color = i32x4_add(i32x4_mul(i32x4_sub(ma, ms), mu), c80);
    // Low 9 bits of `((color >> 8) as i16).wrapping_add(ed as i16)` equal `(color >> 8) + ed`;
    // every downstream consumer (`special_expand`, `sext9`, `clamp_9bit`) only observes bits 8..0.
    i32x4_add(i32x4_shr(color, 8), ed)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn combiner_cycle0_v128(
    consts: &[[i32; 4]; 4],
    v_shade: std::arch::wasm32::v128,
    v_tex0: std::arch::wasm32::v128,
    v_tex1: std::arch::wasm32::v128,
    lod_frac: i32,
    noise: i32,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
    alpha_dith: i32,
    coverage: i32,
    cvg_times_alpha: bool,
    alpha_cvg_select: bool,
    alpha_test: bool,
) -> (std::arch::wasm32::v128, i32) {
    use std::arch::wasm32::*;
    let z = i32x4_splat(0);
    let v_comb = combine_raw_v128(
        consts,
        v_shade,
        z,
        z,
        v_tex0,
        v_tex1,
        lod_frac,
        noise,
        sel,
        rgb_mul_zero,
        alpha_mul_zero,
    );
    let reference = if alpha_test {
        let clamped = clamp_9bit(i32x4_extract_lane::<3>(v_comb));
        let mut expanded = clamped + ((clamped + 1) >> 8);
        if alpha_cvg_select {
            expanded = if cvg_times_alpha { (expanded * coverage + 4) >> 3 } else { coverage << 5 };
        } else {
            expanded += alpha_dith;
        }
        expanded.clamp(0, 0xff)
    } else {
        0
    };
    (v_comb, reference)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn combiner_cycle1_v128(
    consts: &[[i32; 4]; 4],
    v_shade: std::arch::wasm32::v128,
    v_combined: std::arch::wasm32::v128,
    v_tex0: std::arch::wasm32::v128,
    v_tex1: std::arch::wasm32::v128,
    lod_frac: i32,
    noise: i32,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
    alpha_dith: i32,
    coverage: &mut i32,
    cvg_times_alpha: bool,
    alpha_cvg_select: bool,
    multi_cycle: bool,
) -> (std::arch::wasm32::v128, i32) {
    use std::arch::wasm32::*;
    let vc_se = if multi_cycle {
        special_expand_v128(v_combined)
    } else {
        i32x4_splat(0)
    };
    let clamped = clamp_9bit_v128(combine_raw_v128(
        consts,
        v_shade,
        v_combined,
        vc_se,
        v_tex0,
        v_tex1,
        lod_frac,
        noise,
        sel,
        rgb_mul_zero,
        alpha_mul_zero,
    ));
    let a = i32x4_extract_lane::<3>(clamped);
    let mut expanded = a + ((a + 1) >> 8);
    let modulated = if cvg_times_alpha {
        let m = (expanded * *coverage + 4) >> 3;
        *coverage = m >> 5;
        m
    } else {
        *coverage << 5
    };
    if alpha_cvg_select {
        expanded = modulated;
    } else {
        expanded += alpha_dith;
    }
    let final_a = expanded.clamp(0, 0xff);
    (clamped, final_a)
}

#[cold]
#[inline(never)]
fn combine(i: &CombinerInputs<'_>, sel: &[u8; 8], rgb_mul_zero: bool, alpha_mul_zero: bool) -> [i32; 4] {
    let ad = match sel[3] {
        0 => [i.combined[0], i.combined[1], i.combined[2]],
        1 => [i.texel0[0], i.texel0[1], i.texel0[2]],
        2 => [i.texel1[0], i.texel1[1], i.texel1[2]],
        4 => [i.shade[0], i.shade[1], i.shade[2]],
        6 => [0x100, 0x100, 0x100],
        _ => [i.consts[3][0], i.consts[3][1], i.consts[3][2]],
    };
    let [r, g, b] = if rgb_mul_zero {
        [special_expand(ad[0]), special_expand(ad[1]), special_expand(ad[2])]
    } else {
        let ma = match sel[0] {
            0 => [i.combined[0], i.combined[1], i.combined[2]],
            1 => [i.texel0[0], i.texel0[1], i.texel0[2]],
            2 => [i.texel1[0], i.texel1[1], i.texel1[2]],
            4 => [i.shade[0], i.shade[1], i.shade[2]],
            6 => [0x100, 0x100, 0x100],
            7 => [i.noise, i.noise, i.noise],
            _ => [i.consts[0][0], i.consts[0][1], i.consts[0][2]],
        };
        let ms = match sel[1] {
            0 => [i.combined[0], i.combined[1], i.combined[2]],
            1 => [i.texel0[0], i.texel0[1], i.texel0[2]],
            2 => [i.texel1[0], i.texel1[1], i.texel1[2]],
            4 => [i.shade[0], i.shade[1], i.shade[2]],
            7 => {
                let v = (i.consts[1][1] << 8) | i.consts[1][2];
                [v, v, v]
            }
            _ => [i.consts[1][0], i.consts[1][1], i.consts[1][2]],
        };
        let mu = match sel[2] {
            0 => [i.combined[0], i.combined[1], i.combined[2]],
            1 => [i.texel0[0], i.texel0[1], i.texel0[2]],
            2 => [i.texel1[0], i.texel1[1], i.texel1[2]],
            4 => [i.shade[0], i.shade[1], i.shade[2]],
            7 => [i.combined[3]; 3],
            8 => [i.texel0[3]; 3],
            9 => [i.texel1[3]; 3],
            11 => [i.shade[3]; 3],
            13 => [i.lod_frac; 3],
            15 => {
                let v = (i.consts[2][1] << 8) | i.consts[2][2];
                [v, v, v]
            }
            _ => [i.consts[2][0], i.consts[2][1], i.consts[2][2]],
        };
        [
            equation(ma[0], ms[0], mu[0], ad[0]),
            equation(ma[1], ms[1], mu[1], ad[1]),
            equation(ma[2], ms[2], mu[2], ad[2]),
        ]
    };
    let a3 = match sel[7] {
        0 => i.combined[3],
        1 => i.texel0[3],
        2 => i.texel1[3],
        4 => i.shade[3],
        6 => 0x100,
        _ => i.consts[3][3],
    };
    let a = if alpha_mul_zero {
        special_expand(a3)
    } else {
        let a0 = match sel[4] {
            0 => i.combined[3],
            1 => i.texel0[3],
            2 => i.texel1[3],
            4 => i.shade[3],
            6 => 0x100,
            _ => i.consts[0][3],
        };
        let a1 = match sel[5] {
            0 => i.combined[3],
            1 => i.texel0[3],
            2 => i.texel1[3],
            4 => i.shade[3],
            6 => 0x100,
            _ => i.consts[1][3],
        };
        let a2 = match sel[6] {
            0 => i.lod_frac,
            1 => i.texel0[3],
            2 => i.texel1[3],
            4 => i.shade[3],
            _ => i.consts[2][3],
        };
        equation(a0, a1, a2, a3)
    };
    [r, g, b, a]
}

/// clamping.h `clamp_9bit_notrunc`.
#[inline]
fn clamp_9bit(v: i32) -> i32 {
    (sext9(v - 0x80) + 0x80).clamp(0, 0xff)
}

/// combiner.h `combiner_cycle0`: the first cycle's result and the alpha-test reference.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn combiner_cycle0(
    i: &CombinerInputs<'_>,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
    alpha_dith: i32,
    coverage: i32,
    cvg_times_alpha: bool,
    alpha_cvg_select: bool,
    alpha_test: bool,
) -> ([i32; 4], i32) {
    let combined = combine(i, sel, rgb_mul_zero, alpha_mul_zero);
    let reference = if alpha_test {
        let clamped = clamp_9bit(combined[3]);
        let mut expanded = clamped + ((clamped + 1) >> 8);
        if alpha_cvg_select {
            expanded = if cvg_times_alpha { (expanded * coverage + 4) >> 3 } else { coverage << 5 };
        } else {
            expanded += alpha_dith;
        }
        expanded.clamp(0, 0xff)
    } else {
        0
    };
    (combined, reference)
}

/// Out-of-line cold entry point for `shade_pixel_with` so non-batched/generic paths don't
/// duplicate the full combiner switch tables.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn combiner_cycle0_cold(
    i: &CombinerInputs<'_>,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
    alpha_dith: i32,
    coverage: i32,
    cvg_times_alpha: bool,
    alpha_cvg_select: bool,
    alpha_test: bool,
) -> ([i32; 4], i32) {
    combiner_cycle0(i, sel, rgb_mul_zero, alpha_mul_zero, alpha_dith, coverage, cvg_times_alpha, alpha_cvg_select, alpha_test)
}

/// combiner.h `combiner_cycle1`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn combiner_cycle1(
    i: &CombinerInputs<'_>,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
    alpha_dith: i32,
    coverage: &mut i32,
    cvg_times_alpha: bool,
    alpha_cvg_select: bool,
) -> [i32; 4] {
    let c = combine(i, sel, rgb_mul_zero, alpha_mul_zero);
    let mut combined = [clamp_9bit(c[0]), clamp_9bit(c[1]), clamp_9bit(c[2]), clamp_9bit(c[3])];
    let mut expanded = combined[3] + ((combined[3] + 1) >> 8);
    let modulated = if cvg_times_alpha {
        let m = (expanded * *coverage + 4) >> 3;
        *coverage = m >> 5;
        m
    } else {
        *coverage << 5
    };
    if alpha_cvg_select {
        expanded = modulated;
    } else {
        expanded += alpha_dith;
    }
    combined[3] = expanded.clamp(0, 0xff);
    combined
}

/// Out-of-line cold entry point for `shade_pixel_with`.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn combiner_cycle1_cold(
    i: &CombinerInputs<'_>,
    sel: &[u8; 8],
    rgb_mul_zero: bool,
    alpha_mul_zero: bool,
    alpha_dith: i32,
    coverage: &mut i32,
    cvg_times_alpha: bool,
    alpha_cvg_select: bool,
) -> [i32; 4] {
    combiner_cycle1(i, sel, rgb_mul_zero, alpha_mul_zero, alpha_dith, coverage, cvg_times_alpha, alpha_cvg_select)
}

const DITHER: [[i32; 16]; 2] = [
    [0, 6, 1, 7, 4, 2, 5, 3, 3, 5, 2, 4, 7, 1, 6, 0],
    [0, 4, 1, 5, 4, 0, 5, 1, 3, 7, 2, 6, 7, 3, 6, 2],
];

/// dither.h `dither_coefficients`: (rgb, alpha).
#[inline(always)]
pub(super) fn dither_coefficients(x: i32, y: i32, mode_rgb: i32, mode_alpha: i32, noise: u32) -> (i32, i32) {
    const SPLAT: i32 = 1 | 1 << 3 | 1 << 6;
    let at = ((y & 3) * 4 + (x & 3)) as usize;
    let rgb = if mode_rgb < 2 {
        DITHER[mode_rgb as usize][at] * SPLAT
    } else if mode_rgb == 2 {
        (noise & 0x1ff) as i32
    } else {
        0
    };
    let alpha = if mode_alpha == 3 {
        0
    } else if mode_alpha == 2 {
        (noise & 7) as i32
    } else {
        let a = if mode_rgb >= 2 { DITHER[(mode_rgb & 1) as usize][at] } else { rgb & 7 };
        if mode_alpha == 1 {
            !a & 7
        } else {
            a
        }
    };
    (rgb, alpha)
}

/// Precompute `(rgb_dith[0..4], alpha_dith[0..4])` once per scanline when `!need_noise`.
#[inline]
pub(super) fn dither_row(y_dith: i32, mode_rgb: i32, mode_alpha: i32) -> ([i32; 4], [i32; 4]) {
    let mut r = [0i32; 4];
    let mut a = [0i32; 4];
    for x in 0..4 {
        let (rv, av) = dither_coefficients(x as i32, y_dith, mode_rgb, mode_alpha, 0);
        r[x] = rv;
        a[x] = av;
    }
    (r, a)
}

/// dither.h `rgb_dither`.
#[inline(always)]
pub(super) fn rgb_dither(orig: [i32; 3], dith: i32) -> [i32; 3] {
    let mut out = [0; 3];
    for k in 0..3 {
        let d = (dith >> (3 * k)) & 7;
        let o = orig[k];
        let rgb = if o > 247 { 255 } else { (o & 0xf8) + 8 };
        let replace = (d - (o & 7)) >> 31;
        out[k] = (o + ((rgb - o) & replace)) & 0xff;
    }
    out
}

#[inline(always)]
pub(super) fn z_decompress(z: i32) -> i32 {
    let exponent = z >> 11;
    let mantissa = z & 0x7ff;
    let shift = (6 - exponent).max(0);
    let base = 0x40000 - (0x40000 >> exponent);
    (mantissa << shift) + base
}

#[inline(always)]
fn find_msb(v: i32) -> i32 {
    if v == 0 {
        -1
    } else {
        31 - v.leading_zeros() as i32
    }
}

#[inline(always)]
pub(super) fn z_compress(z: i32) -> i32 {
    let inv = ((0x3ffff - z) | 1) as u32;
    let exponent = (inv.leading_zeros() as i32 - 14).clamp(0, 7);
    let shift = (6 - exponent).max(0);
    let mantissa = (z >> shift) & 0x7ff;
    (exponent << 11) | mantissa
}

/// Compress and store `hits_z.len()` contiguous Z values into big-endian `d_buf` (2 bytes/px),
/// using a 4-pixel Wasm SIMD128 uniform-exponent fast path.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
pub(super) fn write_z_batch_contiguous(hits_z: &[i32], d_buf: &mut [u8], dzc_lo: u32) {
    let n = hits_z.len();
    debug_assert!(d_buf.len() >= n * 2);
    let mut k = 0usize;
    {
        use std::arch::wasm32::*;
        let m7ff = i32x4_splat(0x7ff);
        let zp = hits_z.as_ptr();
        let dp = d_buf.as_mut_ptr();
        while k + 4 <= n {
            // SAFETY: `k + 4 <= n` and `d_buf.len() >= n * 2`.
            unsafe {
                let z4 = v128_load(zp.add(k).cast());
                let z0 = *zp.add(k);
                let exp = ((((0x3ffff - z0) | 1) as u32).leading_zeros() as i32 - 14).clamp(0, 7);
                let lo = 0x40000 - (0x40000 >> exp);
                let hi = if exp == 7 { 0x40000 } else { 0x40000 - (0x20000 >> exp) };
                let ok = v128_and(i32x4_ge(z4, i32x4_splat(lo)), i32x4_lt(z4, i32x4_splat(hi)));
                if i32x4_all_true(ok) {
                    let sh = (6 - exp).max(0) as u32;
                    let mant = v128_and(u32x4_shr(z4, sh), m7ff);
                    let dw4 = v128_or(i32x4_shl(mant, 2), i32x4_splat((exp << 13) | dzc_lo as i32));
                    let be = i8x16_shuffle::<1, 0, 5, 4, 9, 8, 13, 12, 0, 0, 0, 0, 0, 0, 0, 0>(dw4, dw4);
                    v128_store64_lane::<0>(be, dp.add(k * 2).cast());
                    k += 4;
                    continue;
                }
            }
            for j in 0..4 {
                let zc = z_compress(hits_z[k + j]);
                let dw = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                let off = (k + j) * 2;
                d_buf[off] = (dw >> 8) as u8;
                d_buf[off + 1] = dw as u8;
            }
            k += 4;
        }
    }
    while k < n {
        let zc = z_compress(hits_z[k]);
        let dw = ((zc << 2) as u32 | dzc_lo) & 0xffff;
        let off = k * 2;
        d_buf[off] = (dw >> 8) as u8;
        d_buf[off + 1] = dw as u8;
        k += 1;
    }
}

/// Conservative early-Z reject valid even when `cvg_times_alpha` is set: returns `true` only
/// when `depth_test` is guaranteed to fail for every `z_mode` and every possible coverage value.
#[inline(always)]
pub(super) fn early_z_conservatively_fails(c: &Ctx, z: i32, cur_depth: i32, cur_dz: i32) -> bool {
    let memory_z = z_decompress(cur_depth);
    if memory_z == 0x3ffff {
        return false;
    }
    let mut memory_dz = 1i32 << cur_dz;
    let precision = (cur_depth >> 11) & 0xf;
    if precision < 3 {
        if memory_dz != 0x8000 {
            memory_dz = (memory_dz << 1).max(16 >> precision);
        } else {
            return false; // coplanar
        }
    }
    let mut combined_dz = c.dz | memory_dz;
    if combined_dz != 0 {
        combined_dz = 1 << find_msb(combined_dz);
    }
    z - (combined_dz << 3) > memory_z
}

/// Exact `depth_test` pass predicate for `z_mode == 3` (decal) with `z_compare == true`.
#[inline(always)]
pub(super) fn decal_z_pass(dz: i32, z: i32, cur_depth: i32, cur_dz: i32) -> bool {
    let memory_z = z_decompress(cur_depth);
    if memory_z == 0x3ffff {
        return false;
    }
    let mut memory_dz = 1i32 << cur_dz;
    let precision = (cur_depth >> 11) & 0xf;
    let mut coplanar = false;
    if precision < 3 {
        if memory_dz != 0x8000 {
            memory_dz = (memory_dz << 1).max(16 >> precision);
        } else {
            coplanar = true;
            memory_dz = 0xffff;
        }
    }
    let mut combined_dz = dz | memory_dz;
    if combined_dz != 0 {
        combined_dz = 1 << find_msb(combined_dz);
    }
    let combined_dz = combined_dz << 3;
    coplanar || (z + combined_dz >= memory_z && z - combined_dz <= memory_z)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blender_v128(
    v_pixel: std::arch::wasm32::v128,
    pixel_a: i32,
    v_memory: std::arch::wasm32::v128,
    mem_a: i32,
    v_fog: std::arch::wasm32::v128,
    fog_a: i32,
    v_blend: std::arch::wasm32::v128,
    shade_alpha: i32,
    modes: &[u8; 4],
    force_blend: bool,
    blend_en: bool,
    color_on_cvg: bool,
    coverage_wrap: bool,
    shift: [i32; 2],
    final_cycle: bool,
) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let pick = |m: u8| -> v128 {
        match m {
            0 => v_pixel,
            1 => v_memory,
            2 => v_blend,
            _ => v_fog,
        }
    };
    if final_cycle && color_on_cvg && !coverage_wrap {
        return pick(modes[2]);
    }
    if !final_cycle || force_blend {
        if modes[1] == 3 && modes[3] == 2 {
            return pick(modes[2]);
        }
        if modes[0] == modes[2] && modes[3] == 0 {
            return pick(modes[0]);
        }
    }
    let v0 = pick(modes[0]);
    if final_cycle && (!blend_en || (modes[1] == 0 && modes[3] == 0 && pixel_a == 0xff)) {
        return v0;
    }
    let v1 = pick(modes[2]);
    let mut a0 = match modes[1] {
        0 => pixel_a,
        1 => fog_a,
        2 => shade_alpha,
        _ => 0,
    };
    let mut a1 = match modes[3] {
        0 => !a0 & 0xff,
        1 => mem_a,
        2 => 0xff,
        _ => 0,
    };
    a0 >>= 3;
    a1 >>= 3;
    if modes[3] == 1 {
        a0 = (a0 >> shift[0]) & 0x3c;
        a1 = (a1 >> shift[1]) | 3;
    }
    let b_mul = a1 + 1;
    let sum = i32x4_add(i32x4_mul(v0, i32x4_splat(a0)), i32x4_mul(v1, i32x4_splat(b_mul)));
    if !final_cycle || force_blend {
        return v128_and(i32x4_shr(sum, 5), i32x4_splat(0xff));
    }
    let sum_hi = (((a0 >> 2) + (a1 >> 2) + 1) << 11) as usize;
    let idx = v128_and(i32x4_shr(sum, 2), i32x4_splat(0x7ff));
    i32x4(
        i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<0>(idx) as usize) & 0x7fff]),
        i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<1>(idx) as usize) & 0x7fff]),
        i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<2>(idx) as usize) & 0x7fff]),
        0,
    )
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn blend_rgba5551_pack_v128(
    c: &Ctx,
    v_memory: std::arch::wasm32::v128,
    v_combined: std::arch::wasm32::v128,
    v_fog: std::arch::wasm32::v128,
    v_blend: std::arch::wasm32::v128,
    pixel_a: i32,
    shade_alpha: i32,
    d: DepthOut,
    coverage: i32,
    mem_cvg: i32,
    rgb_dith_noise: bool,
    rgb_dith: i32,
    v_dith: std::arch::wasm32::v128,
) -> (u32, u8) {
    use std::arch::wasm32::*;
    let fog_a = c.fog[3];
    let mut v_pix = v_combined;
    let mut cyc = if c.blend_multi { 0usize } else { 1usize };
    loop {
        let final_cycle = cyc == 1;
        let modes = &c.blend_modes[if !c.blend_multi { 0 } else { cyc }];
        v_pix = blender_v128(
            v_pix,
            pixel_a,
            v_memory,
            mem_cvg,
            v_fog,
            fog_a,
            v_blend,
            shade_alpha,
            modes,
            c.force_blend,
            d.blend_en,
            c.color_on_cvg,
            d.coverage_wrap,
            d.shift,
            final_cycle,
        );
        if final_cycle {
            break;
        }
        cyc = 1;
    }
    let mut v = v_pix;
    if c.dither_en {
        let vd = if rgb_dith_noise {
            i32x4(
                7 - (rgb_dith & 7),
                7 - ((rgb_dith >> 3) & 7),
                7 - ((rgb_dith >> 6) & 7),
                0,
            )
        } else {
            v_dith
        };
        v = i32x4_min(i32x4_add(v, vd), i32x4_splat(248));
    }
    let new_cvg = blend_coverage(coverage, mem_cvg >> 5, d.blend_en, c.cvg_mode);
    let cov_u = (new_cvg as u32) & 7;
    let r = i32x4_extract_lane::<0>(v) as u32;
    let g = i32x4_extract_lane::<1>(v) as u32;
    let b = i32x4_extract_lane::<2>(v) as u32;
    let w = (r & 0xf8) << 8 | (g & 0xf8) << 3 | (b & 0xf8) >> 2 | (cov_u >> 2);
    (w, (cov_u & 3) as u8)
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
pub(super) fn blend_rgba5551_pack(
    c: &Ctx,
    mem_color: [i32; 4],
    sh: &Shaded,
    d: DepthOut,
    coverage: i32,
    mem_cvg: i32,
) -> (u32, u8) {
    let memory = [mem_color[0] & 0xf8, mem_color[1] & 0xf8, mem_color[2] & 0xf8, mem_cvg];
    let memory_coverage = mem_cvg >> 5;
    let mut pixel = sh.combined;
    let mut modes = &c.blend_modes[0];
    if c.blend_multi {
        let rgb = blender_inline(
            pixel,
            memory,
            &c.fog,
            &c.blend_color,
            sh.shade_alpha,
            modes,
            c.force_blend,
            d.blend_en,
            c.color_on_cvg,
            d.coverage_wrap,
            d.shift,
            false,
        );
        pixel[..3].copy_from_slice(&rgb);
        modes = &c.blend_modes[1];
    }
    let rgb = blender_inline(
        pixel,
        memory,
        &c.fog,
        &c.blend_color,
        sh.shade_alpha,
        modes,
        c.force_blend,
        d.blend_en,
        c.color_on_cvg,
        d.coverage_wrap,
        d.shift,
        true,
    );
    let new_cvg = blend_coverage(coverage, memory_coverage, d.blend_en, c.cvg_mode);
    let cov_u = (new_cvg as u32) & 7;
    let rgb = if c.dither_en { rgb_dither(rgb, sh.dith) } else { rgb };
    let w = (rgb[0] as u32 & 0xf8) << 8
        | (rgb[1] as u32 & 0xf8) << 3
        | (rgb[2] as u32 & 0xf8) >> 2
        | (cov_u >> 2);
    (w, (cov_u & 3) as u8)
}

#[cold]
#[inline(never)]
pub(super) fn blend_rgba5551(
    c: &Ctx,
    mem_color: [i32; 4],
    sh: &Shaded,
    d: DepthOut,
    coverage: i32,
    mem_cvg: i32,
) -> ([i32; 3], i32) {
    let memory = [mem_color[0] & 0xf8, mem_color[1] & 0xf8, mem_color[2] & 0xf8, mem_cvg];
    let memory_coverage = mem_cvg >> 5;
    let mut pixel = sh.combined;
    let mut modes = &c.blend_modes[0];
    if c.blend_multi {
        let rgb = blender(
            pixel,
            memory,
            &c.fog,
            &c.blend_color,
            sh.shade_alpha,
            modes,
            c.force_blend,
            d.blend_en,
            c.color_on_cvg,
            d.coverage_wrap,
            d.shift,
            false,
        );
        pixel[..3].copy_from_slice(&rgb);
        modes = &c.blend_modes[1];
    }
    let mut rgb = blender(
        pixel,
        memory,
        &c.fog,
        &c.blend_color,
        sh.shade_alpha,
        modes,
        c.force_blend,
        d.blend_en,
        c.color_on_cvg,
        d.coverage_wrap,
        d.shift,
        true,
    );
    if c.dither_en {
        rgb = rgb_dither(rgb, sh.dith);
    }
    let new_cvg = blend_coverage(coverage, memory_coverage, d.blend_en, c.cvg_mode);
    (rgb, new_cvg)
}

/// Fast cycle-1 opaque AA-edge blender + RGBA5551 packer for `!force_blend`,
/// `!color_on_cvg`, `alpha_cvg_select`, `!cvg_times_alpha`, `image_read`,
/// `cvg_mode == 0`, and `final_modes == [0, 0, 1, 0 | 1]`. Bit-identical to `blend_rgba5551`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn blend_aa_opaque_edge(
    rgb0: [i32; 3],
    cw: u32,
    mem_cvg: i32,
    cvg_count: i32,
    z_cov: i32,
    d: DepthOut,
    m1_b_mem: bool,
    dither_en: bool,
    rgb_dith: i32,
) -> (u32, u8) {
    let pixel_a = (cvg_count << 5).min(0xff);
    let new_cvg = (if d.blend_en {
        ((mem_cvg >> 5) + z_cov).min(7)
    } else {
        (z_cov - 1) & 7
    } as u32)
        & 7;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let mut v = if !d.blend_en || (!m1_b_mem && pixel_a == 0xff) {
            i32x4(rgb0[0], rgb0[1], rgb0[2], 0)
        } else {
            let (a0, a1) = if m1_b_mem {
                (((pixel_a >> 3) >> d.shift[0]) & 0x3c, ((mem_cvg >> 3) >> d.shift[1]) | 3)
            } else {
                (pixel_a >> 3, (!pixel_a & 0xff) >> 3)
            };
            let b_mul = a1 + 1;
            let sum_hi = (((a0 >> 2) + (a1 >> 2) + 1) << 11) as usize;
            let v0 = i32x4(rgb0[0], rgb0[1], rgb0[2], 0);
            let vm = i32x4(
                (cw >> 8 & 0xf8) as i32,
                (cw >> 3 & 0xf8) as i32,
                (cw << 2 & 0xf8) as i32,
                0,
            );
            let idx = v128_and(
                i32x4_shr(
                    i32x4_add(i32x4_mul(v0, i32x4_splat(a0)), i32x4_mul(vm, i32x4_splat(b_mul))),
                    2,
                ),
                i32x4_splat(0x7ff),
            );
            i32x4(
                i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<0>(idx) as usize) & 0x7fff]),
                i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<1>(idx) as usize) & 0x7fff]),
                i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<2>(idx) as usize) & 0x7fff]),
                0,
            )
        };
        if dither_en {
            v = i32x4_min(i32x4_add(v, i32x4_splat(7 - (rgb_dith & 7))), i32x4_splat(248));
        }
        let r = i32x4_extract_lane::<0>(v) as u32;
        let g = i32x4_extract_lane::<1>(v) as u32;
        let b = i32x4_extract_lane::<2>(v) as u32;
        let w = (r & 0xf8) << 8 | (g & 0xf8) << 3 | (b & 0xf8) >> 2 | (new_cvg >> 2);
        return (w, (new_cvg & 3) as u8);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut rgb = if !d.blend_en || (!m1_b_mem && pixel_a == 0xff) {
            rgb0
        } else {
            let (a0, a1) = if m1_b_mem {
                (((pixel_a >> 3) >> d.shift[0]) & 0x3c, ((mem_cvg >> 3) >> d.shift[1]) | 3)
            } else {
                (pixel_a >> 3, (!pixel_a & 0xff) >> 3)
            };
            let b_mul = a1 + 1;
            let sum_hi = (((a0 >> 2) + (a1 >> 2) + 1) << 11) as usize;
            let mr = (cw >> 8 & 0xf8) as i32;
            let mg = (cw >> 3 & 0xf8) as i32;
            let mb = (cw << 2 & 0xf8) as i32;
            [
                i32::from(BLEND_DIVIDER[(sum_hi | (((rgb0[0] * a0 + mr * b_mul) >> 2) & 0x7ff) as usize) & 0x7fff]),
                i32::from(BLEND_DIVIDER[(sum_hi | (((rgb0[1] * a0 + mg * b_mul) >> 2) & 0x7ff) as usize) & 0x7fff]),
                i32::from(BLEND_DIVIDER[(sum_hi | (((rgb0[2] * a0 + mb * b_mul) >> 2) & 0x7ff) as usize) & 0x7fff]),
            ]
        };
        if dither_en {
            rgb = rgb_dither(rgb, rgb_dith);
        }
        let w = (rgb[0] as u32 & 0xf8) << 8
            | (rgb[1] as u32 & 0xf8) << 3
            | (rgb[2] as u32 & 0xf8) >> 2
            | (new_cvg >> 2);
        (w, (new_cvg & 3) as u8)
    }
}

pub(super) struct DepthOut {
    pub(super) pass: bool,
    pub(super) blend_en: bool,
    pub(super) coverage_wrap: bool,
    shift: [i32; 2],
}

impl DepthOut {
    pub(super) const NO_BLEND_PASS: Self = Self {
        pass: true,
        blend_en: false,
        coverage_wrap: true,
        shift: [0, 0],
    };

    /// Pack a passing `DepthOut` into one byte (`shift` is always `0..=4`).
    #[inline(always)]
    pub(super) fn pack(self) -> u8 {
        (self.blend_en as u8)
            | ((self.coverage_wrap as u8) << 1)
            | (((self.shift[0] as u8) & 7) << 2)
            | (((self.shift[1] as u8) & 7) << 5)
    }

    #[inline(always)]
    pub(super) fn unpack_pass(bits: u8) -> Self {
        Self {
            pass: true,
            blend_en: (bits & 1) != 0,
            coverage_wrap: (bits & 2) != 0,
            shift: [((bits >> 2) & 7) as i32, ((bits >> 5) & 7) as i32],
        }
    }
}

#[inline(always)]
pub(super) fn run_depth_test_inline(
    c: &Ctx,
    z: i32,
    cur_depth: i32,
    cur_dz: i32,
    coverage: &mut i32,
    cur_coverage: i32,
) -> DepthOut {
    depth_test(
        z,
        c.dz,
        c.dz_compressed,
        cur_depth,
        cur_dz,
        coverage,
        cur_coverage,
        c.z_compare,
        c.z_mode,
        c.force_blend,
        c.aa,
    )
}

#[inline(never)]
pub(super) fn run_depth_test(
    c: &Ctx,
    z: i32,
    cur_depth: i32,
    cur_dz: i32,
    coverage: &mut i32,
    cur_coverage: i32,
) -> DepthOut {
    depth_test(
        z,
        c.dz,
        c.dz_compressed,
        cur_depth,
        cur_dz,
        coverage,
        cur_coverage,
        c.z_compare,
        c.z_mode,
        c.force_blend,
        c.aa,
    )
}

/// depth_test.h `depth_test`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn depth_test(
    z: i32,
    dz: i32,
    dz_compressed: i32,
    cur_depth: i32,
    cur_dz: i32,
    coverage: &mut i32,
    cur_coverage: i32,
    z_compare: bool,
    z_mode: u32,
    force_blend: bool,
    aa: bool,
) -> DepthOut {
    if !z_compare {
        let overflow = *coverage + cur_coverage >= 8;
        return DepthOut {
            pass: true,
            blend_en: force_blend || (!overflow && aa),
            coverage_wrap: overflow,
            shift: [0, (0xf - dz_compressed).min(4)],
        };
    }
    let memory_z = z_decompress(cur_depth);
    let mut memory_dz = 1i32 << cur_dz;
    let precision = (cur_depth >> 11) & 0xf;
    let mut coplanar = false;
    let shift = [(dz_compressed - cur_dz).clamp(0, 4), (cur_dz - dz_compressed).clamp(0, 4)];
    if precision < 3 {
        if memory_dz != 0x8000 {
            memory_dz = (memory_dz << 1).max(16 >> precision);
        } else {
            coplanar = true;
            memory_dz = 0xffff;
        }
    }
    let mut combined_dz = dz | memory_dz;
    if combined_dz != 0 {
        combined_dz = 1 << find_msb(combined_dz);
    }
    let combined_interpenetrate = combined_dz;
    let combined_dz = combined_dz << 3;
    let farther = coplanar || z + combined_dz >= memory_z;
    let overflow = *coverage + cur_coverage >= 8;
    let blend_en = force_blend || (!overflow && aa && farther);
    let max_z = memory_z == 0x3ffff;
    let front = z < memory_z;
    let nearer = coplanar || z - combined_dz <= memory_z;
    let pass = match z_mode {
        0 => max_z || if overflow { front } else { nearer },
        1 => {
            if !front || !farther || !overflow {
                max_z || if overflow { front } else { nearer }
            } else {
                let sh = find_msb(combined_interpenetrate & 0xffff).max(0);
                let coeff = ((memory_z >> sh) - (z >> sh)) & 0xf;
                *coverage = ((coeff * *coverage) >> 3).min(8);
                true
            }
        }
        2 => front || max_z,
        _ => farther && nearer && !max_z,
    };
    DepthOut {
        pass,
        blend_en,
        coverage_wrap: overflow,
        shift,
    }
}

/// blender.h `blender`, one cycle (inlined SIMD fast path for `blend_rgba5551_pack`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn blender_inline(
    pixel: [i32; 4],
    memory: [i32; 4],
    fog: &[i32; 4],
    blend: &[i32; 4],
    shade_alpha: i32,
    modes: &[u8; 4],
    force_blend: bool,
    blend_en: bool,
    color_on_cvg: bool,
    coverage_wrap: bool,
    shift: [i32; 2],
    final_cycle: bool,
) -> [i32; 3] {
    let pick = |m: u8| -> [i32; 3] {
        let c = match m {
            0 => &pixel,
            1 => &memory,
            2 => blend,
            _ => fog,
        };
        [c[0], c[1], c[2]]
    };
    if final_cycle && color_on_cvg && !coverage_wrap {
        return pick(modes[2]);
    }
    if !final_cycle || force_blend {
        if modes[1] == 3 && modes[3] == 2 {
            return pick(modes[2]);
        }
        if modes[0] == modes[2] && modes[3] == 0 {
            return pick(modes[0]);
        }
    }
    let rgb0 = pick(modes[0]);
    if final_cycle && (!blend_en || (modes[1] == 0 && modes[3] == 0 && pixel[3] == 0xff)) {
        return rgb0;
    }
    let rgb1 = pick(modes[2]);
    let mut a0 = match modes[1] {
        0 => pixel[3],
        1 => fog[3],
        2 => shade_alpha,
        _ => 0,
    };
    let mut a1 = match modes[3] {
        0 => !a0 & 0xff,
        1 => memory[3],
        2 => 0xff,
        _ => 0,
    };
    a0 >>= 3;
    a1 >>= 3;
    if modes[3] == 1 {
        a0 = (a0 >> shift[0]) & 0x3c;
        a1 = (a1 >> shift[1]) | 3;
    }
    let b_mul = a1 + 1;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v0 = i32x4(rgb0[0], rgb0[1], rgb0[2], 0);
        let v1 = i32x4(rgb1[0], rgb1[1], rgb1[2], 0);
        let sum = i32x4_add(i32x4_mul(v0, i32x4_splat(a0)), i32x4_mul(v1, i32x4_splat(b_mul)));
        if !final_cycle || force_blend {
            let out = v128_and(i32x4_shr(sum, 5), i32x4_splat(0xff));
            return [
                i32x4_extract_lane::<0>(out),
                i32x4_extract_lane::<1>(out),
                i32x4_extract_lane::<2>(out),
            ];
        }
        let sum_hi = (((a0 >> 2) + (a1 >> 2) + 1) << 11) as usize;
        let idx = v128_and(i32x4_shr(sum, 2), i32x4_splat(0x7ff));
        return [
            i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<0>(idx) as usize) & 0x7fff]),
            i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<1>(idx) as usize) & 0x7fff]),
            i32::from(BLEND_DIVIDER[(sum_hi | i32x4_extract_lane::<2>(idx) as usize) & 0x7fff]),
        ];
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    if !final_cycle || force_blend {
        [
            ((rgb0[0] * a0 + rgb1[0] * b_mul) >> 5) & 0xff,
            ((rgb0[1] * a0 + rgb1[1] * b_mul) >> 5) & 0xff,
            ((rgb0[2] * a0 + rgb1[2] * b_mul) >> 5) & 0xff,
        ]
    } else {
        let sum_hi = (((a0 >> 2) + (a1 >> 2) + 1) << 11) as usize;
        let b0 = rgb0[0] * a0 + rgb1[0] * b_mul;
        let b1 = rgb0[1] * a0 + rgb1[1] * b_mul;
        let b2 = rgb0[2] * a0 + rgb1[2] * b_mul;
        [
            i32::from(BLEND_DIVIDER[(sum_hi | ((b0 >> 2) & 0x7ff) as usize) & 0x7fff]),
            i32::from(BLEND_DIVIDER[(sum_hi | ((b1 >> 2) & 0x7ff) as usize) & 0x7fff]),
            i32::from(BLEND_DIVIDER[(sum_hi | ((b2 >> 2) & 0x7ff) as usize) & 0x7fff]),
        ]
    }
}

/// Out-of-line `blender` for cold paths (`blend_rgba5551`, `finish_blend`).
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn blender(
    pixel: [i32; 4],
    memory: [i32; 4],
    fog: &[i32; 4],
    blend: &[i32; 4],
    shade_alpha: i32,
    modes: &[u8; 4],
    force_blend: bool,
    blend_en: bool,
    color_on_cvg: bool,
    coverage_wrap: bool,
    shift: [i32; 2],
    final_cycle: bool,
) -> [i32; 3] {
    blender_inline(
        pixel, memory, fog, blend, shade_alpha, modes, force_blend, blend_en, color_on_cvg, coverage_wrap, shift, final_cycle,
    )
}

/// coverage.h `blend_coverage`.
#[inline(always)]
fn blend_coverage(coverage: i32, memory: i32, blend_en: bool, mode: u32) -> i32 {
    match mode {
        0 => {
            if blend_en {
                (memory + coverage).min(7)
            } else {
                (coverage - 1) & 7
            }
        }
        1 => (coverage + memory) & 7,
        2 => 7,
        _ => memory,
    }
}

/// Finish blending, dithering and write-back after `depth_test` has already passed.
#[cold]
#[inline(never)]
pub(super) fn finish_blend(c: &Ctx, fb: &Fb, px: &mut Px, sh: &Shaded, d: DepthOut, coverage: i32, mem_cvg: i32) {
    let mem_rgb = match fb.fmt {
        FMT_I4 => [0; 3],
        FMT_I8 => [px.color[0]; 3],
        FMT_RGBA5551 => [px.color[0] & 0xf8, px.color[1] & 0xf8, px.color[2] & 0xf8],
        FMT_IA88 => [px.color[0]; 3],
        _ => [px.color[0], px.color[1], px.color[2]],
    };
    let memory = [mem_rgb[0], mem_rgb[1], mem_rgb[2], mem_cvg];
    let memory_coverage = mem_cvg >> 5;
    let mut pixel = sh.combined;
    let mut modes = &c.blend_modes[0];
    if c.blend_multi {
        let rgb = blender(
            pixel,
            memory,
            &c.fog,
            &c.blend_color,
            sh.shade_alpha,
            modes,
            c.force_blend,
            d.blend_en,
            c.color_on_cvg,
            d.coverage_wrap,
            d.shift,
            false,
        );
        pixel[..3].copy_from_slice(&rgb);
        modes = &c.blend_modes[1];
    }
    let mut rgb = blender(
        pixel,
        memory,
        &c.fog,
        &c.blend_color,
        sh.shade_alpha,
        modes,
        c.force_blend,
        d.blend_en,
        c.color_on_cvg,
        d.coverage_wrap,
        d.shift,
        true,
    );
    if c.dither_en {
        rgb = rgb_dither(rgb, sh.dith);
    }
    let new_cvg = blend_coverage(coverage, memory_coverage, d.blend_en, c.cvg_mode);
    px.write_color(fb, [rgb[0], rgb[1], rgb[2], (new_cvg << 5) & 0xff]);
    if c.z_update {
        px.depth = z_compress(sh.z);
        px.dz = c.dz_compressed;
        px.depth_dirty = true;
        if fb.alias {
            px.alias_depth_to_color(fb);
        }
    } else if fb.alias {
        px.alias_color_to_depth(fb);
    }
}

/// memory_interfacing.h `depth_blend`: depth test, blend, dither, coverage and write-back.
#[cold]
#[inline(never)]
pub(super) fn depth_blend(c: &Ctx, fb: &Fb, px: &mut Px, sh: &Shaded) {
    let mut coverage = sh.coverage;
    let mem_cvg = if c.image_read && fb.fmt != FMT_I4 && fb.fmt != FMT_I8 {
        px.color[3] & 0xe0
    } else {
        0xe0
    };
    let d = run_depth_test(c, sh.z, px.depth, px.dz, &mut coverage, mem_cvg >> 5);
    if !(d.pass && (!c.aa || coverage != 0)) {
        return;
    }
    finish_blend(c, fb, px, sh, d, coverage, mem_cvg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn z_compress_exhaustive_matches_reference() {
        for z in 0..=0x3ffff {
            let inv = (0x3ffff - z).max(1);
            let exp_ref = (17 - find_msb(inv)).clamp(0, 7);
            let shift_ref = (6 - exp_ref).max(0);
            let expected = ((exp_ref << 11) + ((z >> shift_ref) & 0x7ff)) & 0xffff;
            assert_eq!(z_compress(z), expected, "mismatch at z={z:#x}");
        }
    }
}
