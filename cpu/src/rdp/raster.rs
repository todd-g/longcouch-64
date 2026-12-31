//! Primitive setup, edge walking, coverage and attribute interpolation, and the per-pixel
//! shading pipeline. @ref LLP 0004
//!
//! Ported from parallel-rdp (MIT, © 2020 Themaister; notice in `rdp.rs`):
//! `rdp_device.cpp` (`decode_triangle_setup`, `decode_*_setup`, `op_fill_rectangle`,
//! `op_texture_rectangle(_flip)`), `rdp_renderer.cpp` (`draw_shaded_primitive`,
//! `fixup_triangle_setup`, `allocate_span_jobs`, `deduce_static_texture_state`,
//! `deduce_noise_state`, `normalize_static_state`, `build_combiner_constants`,
//! `build_derived_attributes`), `shaders/span_setup.comp`, `shaders/coverage.h`,
//! `shaders/interpolation.h`, `shaders/shading.h` and `shaders/ubershader.comp`.

use super::pixel::{self, Fb, Px};
use super::texture::{self, Tile};
use super::{Dirty, Hidden, RdpState, DEFAULT_HIDDEN_PAGE, HPAGE};

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd_rgb {
    //! Safe 4-channel `i32x4` Wasm SIMD helpers for fast RDP interior combiner/shading loops.
    use std::arch::wasm32::*;

    #[inline(always)]
    pub(super) fn load4(a: [i32; 4]) -> v128 {
        // SAFETY: `[i32; 4]` is 16 contiguous initialized bytes; Wasm `v128.load` accepts any alignment.
        unsafe { v128_load(a.as_ptr().cast()) }
    }

    #[inline(always)]
    pub(super) fn sext9(v: v128) -> v128 {
        i32x4_shr(i32x4_shl(v, 23), 23)
    }

    #[inline(always)]
    pub(super) fn se(v: v128) -> v128 {
        let c80 = i32x4_splat(0x80);
        i32x4_add(i32x4_shr(i32x4_shl(i32x4_sub(v, c80), 23), 23), c80)
    }

    #[inline(always)]
    pub(super) fn clamp_9bit(v: v128) -> v128 {
        let s = se(v);
        i32x4_min(i32x4_max(s, i32x4_splat(0)), i32x4_splat(0xff))
    }

    /// Interpolate & 9-bit clamp all 4 RGBA shade channels simultaneously.
    /// Exact identity: `(((raw >> 14) as i16 as i32) << 2) >> 4 == (raw << 2) >> 18`.
    #[inline(always)]
    pub(super) fn shade(v_rgba: v128, v_dr: v128, dx: i32) -> v128 {
        let raw = i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx)));
        clamp_9bit(i32x4_shr(i32x4_shl(raw, 2), 18))
    }

    #[inline(always)]
    pub(super) fn shade_raw(raw: v128) -> v128 {
        clamp_9bit(i32x4_shr(i32x4_shl(raw, 2), 18))
    }

    /// True if linear stepping `v_start + k * v_dr` (`0 <= k < n`, `n <= 64`) stays strictly inside
    /// `[0, 0x00ff_ffff]` for all 4 channels, guaranteeing `shade_raw(v_raw) == u32x4_shr(v_raw, 16)`.
    #[inline(always)]
    pub(super) fn shade_linear_in_range(v_start: v128, v_dr: v128, n: usize) -> bool {
        if n == 0 {
            return true;
        }
        let dr_ok = !v128_any_true(u32x4_gt(i32x4_abs(v_dr), u32x4_splat(0x00ff_ffff)));
        if !dr_ok {
            return false;
        }
        let v_end = i32x4_add(v_start, i32x4_mul(v_dr, i32x4_splat((n as i32) - 1)));
        let hi_mask = i32x4_splat(!0x00ff_ffff_u32 as i32);
        !v128_any_true(v128_and(v128_or(v_start, v_end), hi_mask))
    }

    /// Exact 4-pixel `clamp_z(((z_acc >> 10) << 2) >> 5)` (`== clamp_z(z_acc >> 13)`).
    #[inline(always)]
    pub(super) fn clamp_z4(v_z_acc: v128) -> v128 {
        let z = i32x4_shr(v_z_acc, 13);
        let c17 = i32x4_splat(1 << 17);
        let s = i32x4_add(i32x4_shr(i32x4_shl(i32x4_sub(z, c17), 13), 13), c17);
        i32x4_min(i32x4_max(s, i32x4_splat(0)), i32x4_splat(0x3ffff))
    }

    /// Multiply `((a * b + 0x80) >> 8)` across 4 lanes.
    #[inline(always)]
    pub(super) fn mul_round8(a: v128, b: v128) -> v128 {
        i32x4_shr(i32x4_add(i32x4_mul(a, b), i32x4_splat(0x80)), 8)
    }

    /// Lerp `(((a - b) * m + 0x80) >> 8) + b` across 4 lanes.
    #[inline(always)]
    pub(super) fn lerp8(a: v128, b: v128, m: v128) -> v128 {
        i32x4_add(mul_round8(i32x4_sub(a, b), m), b)
    }

    /// Blend `((a * w_a + b * w_b) >> 5) & 0xff` across 4 lanes.
    #[inline(always)]
    pub(super) fn blend5(a: v128, w_a: i32, b: v128, w_b: i32) -> v128 {
        let sum = i32x4_add(
            i32x4_mul(a, i32x4_splat(w_a)),
            i32x4_mul(b, i32x4_splat(w_b)),
        );
        v128_and(i32x4_shr(sum, 5), i32x4_splat(0xff))
    }

    /// Dither with per-channel 3-bit packed `dith` (supports both uniform and noise RGB dither)
    /// and pack RGB lanes 0..3 into RGBA5551.
    #[inline(always)]
    pub(super) fn pack_5551_dith3(rgb: v128, dither_en: bool, dith: i32, alpha_bit: u32) -> u32 {
        let v = if dither_en {
            i32x4_min(
                i32x4_add(
                    rgb,
                    i32x4(
                        7 - (dith & 7),
                        7 - ((dith >> 3) & 7),
                        7 - ((dith >> 6) & 7),
                        0,
                    ),
                ),
                i32x4_splat(248),
            )
        } else {
            rgb
        };
        let r = i32x4_extract_lane::<0>(v) as u32;
        let g = i32x4_extract_lane::<1>(v) as u32;
        let b = i32x4_extract_lane::<2>(v) as u32;
        (r & 0xf8) << 8 | (g & 0xf8) << 3 | (b & 0xf8) >> 2 | alpha_bit
    }

    /// Precompute per-column `(7 - (dith & 7))` splat vectors once per scanline for non-noise dithering.
    #[inline(always)]
    pub(super) fn dith_row_v128(rgb_dith: [i32; 4]) -> [v128; 4] {
        [
            i32x4_splat(7 - (rgb_dith[0] & 7)),
            i32x4_splat(7 - (rgb_dith[1] & 7)),
            i32x4_splat(7 - (rgb_dith[2] & 7)),
            i32x4_splat(7 - (rgb_dith[3] & 7)),
        ]
    }

    /// Dither with precomputed `v_dith` and pack RGB lanes 0..3 into RGBA5551.
    #[inline(always)]
    pub(super) fn pack_5551_v(rgb: v128, dither_en: bool, v_dith: v128, alpha_bit: u32) -> u32 {
        let v = if dither_en {
            i32x4_min(i32x4_add(rgb, v_dith), i32x4_splat(248))
        } else {
            rgb
        };
        let r = i32x4_extract_lane::<0>(v) as u32;
        let g = i32x4_extract_lane::<1>(v) as u32;
        let b = i32x4_extract_lane::<2>(v) as u32;
        (r & 0xf8) << 8 | (g & 0xf8) << 3 | (b & 0xf8) >> 2 | alpha_bit
    }

    /// Dither (for non-noise uniform 3-bit `dith & 7`) and pack RGB lanes 0..3 into RGBA5551.
    #[inline(always)]
    pub(super) fn pack_5551(rgb: v128, dither_en: bool, dith: i32, alpha_bit: u32) -> u32 {
        pack_5551_v(rgb, dither_en, i32x4_splat(7 - (dith & 7)), alpha_bit)
    }
}

const FLIP: u8 = 1;
const DO_OFFSET: u8 = 2;
const SKIP_XFRAC: u8 = 4;
const INTERLACE_FIELD: u8 = 8;
const INTERLACE_KEEP_ODD: u8 = 16;

#[derive(Clone, Copy, Default)]
pub(super) struct Setup {
    xh: i32,
    xm: i32,
    xl: i32,
    yh: i32,
    ym: i32,
    yl: i32,
    dxhdy: i32,
    dxmdy: i32,
    dxldy: i32,
    flags: u8,
    tile: u32,
}

/// Attributes as `[r, g, b, a]` and `[s, t, z, w]` with their X, edge and Y slopes.
#[derive(Clone, Copy, Default)]
pub(super) struct Attr {
    rgba: [i32; 4],
    drgba_dx: [i32; 4],
    drgba_de: [i32; 4],
    drgba_dy: [i32; 4],
    stzw: [i32; 4],
    dstzw_dx: [i32; 4],
    dstzw_de: [i32; 4],
    dstzw_dy: [i32; 4],
}

#[derive(Clone, Copy, Default)]
struct Span {
    rgba: [i32; 4],
    stzw: [i32; 4],
    xleft: [u16; 4],
    xright: [u16; 4],
    base_x: i32,
    start_x: i32,
    end_x: i32,
    lodlength: i16,
    valid: bool,
}

#[inline]
fn sext(v: u32, bits: u32) -> i32 {
    ((v << (32 - bits)) as i32) >> (32 - bits)
}

/// The decoded mode state a primitive is drawn with.
#[derive(Default)]
pub(super) struct Ctx {
    // Rasterization flags (parallel-rdp StaticRasterizationState after normalization).
    pub(super) copy: bool,
    pub(super) fill: bool,
    pub(super) multi_cycle: bool,
    pub(super) perspective: bool,
    pub(super) tlut: bool,
    pub(super) tlut_type: bool,
    pub(super) sample_quad: bool,
    pub(super) mid_texel: bool,
    pub(super) bilerp0: bool,
    pub(super) bilerp1: bool,
    pub(super) convert_one: bool,
    pub(super) tex_lod: bool,
    pub(super) sharpen: bool,
    pub(super) detail: bool,
    pub(super) aa: bool,
    pub(super) cvg_times_alpha: bool,
    pub(super) alpha_cvg_select: bool,
    pub(super) alpha_test: bool,
    pub(super) alpha_test_dither: bool,
    pub(super) interlace: bool,
    pub(super) uses_texel0: bool,
    pub(super) uses_texel1: bool,
    pub(super) uses_pipelined_texel1: bool,
    pub(super) texel1_only_when_lod_nonzero: bool,
    pub(super) uses_lod: bool,
    pub(super) need_st: bool,
    pub(super) need_shade: bool,
    pub(super) need_dither_coeff: bool,
    pub(super) need_z: bool,
    pub(super) early_z: bool,
    pub(super) need_noise: bool,
    pub(super) need_noise_dual: bool,
    pub(super) noise_only_shade_alpha: bool,
    pub(super) dither: u32,
    /// Combiner selectors per cycle: rgb muladd, mulsub, mul, add; alpha muladd, mulsub, mul, add.
    pub(super) comb: [[u8; 8]; 2],
    pub(super) rgb_mul_zero: [bool; 2],
    pub(super) alpha_mul_zero: [bool; 2],
    /// Constant inputs per cycle: muladd, mulsub, mul, add, each RGBA.
    pub(super) consts: [[[i32; 4]; 4]; 2],
    // Depth and blend state.
    pub(super) force_blend: bool,
    pub(super) z_compare: bool,
    pub(super) z_update: bool,
    pub(super) image_read: bool,
    pub(super) color_on_cvg: bool,
    pub(super) blend_multi: bool,
    pub(super) dither_en: bool,
    pub(super) cvg_mode: u32,
    pub(super) z_mode: u32,
    pub(super) blend_modes: [[u8; 4]; 2],
    // Derived per-primitive constants.
    pub(super) fog: [i32; 4],
    pub(super) blend_color: [i32; 4],
    pub(super) fill_color: u32,
    pub(super) dz: i32,
    pub(super) dz_compressed: i32,
    pub(super) min_lod: i32,
    pub(super) factors: [i32; 4],
    pub(super) tiles: [Tile; 8],
    /// Lazily decoded 256-entry RGBA16 TLUT cache (valid for banks set in `tlut_pal_uniform`).
    pub(super) tlut_rgba16: Option<Box<[[i32; 4]; 256]>>,
    /// Bitmask of 16-entry TLUT banks (`0..16`) whose 4 replicated TMEM words all match.
    pub(super) tlut_pal_uniform: u16,
}

fn rgba_bytes(c: u32) -> [i32; 4] {
    [(c >> 24) as i32, (c >> 16 & 0xff) as i32, (c >> 8 & 0xff) as i32, (c & 0xff) as i32]
}

/// parallel-rdp `normalize_dzpix`.
fn normalize_dzpix(dz: i32) -> i32 {
    if dz >= 0x8000 {
        0x8000
    } else if dz == 0 {
        1
    } else {
        1 << (32 - (dz as u32).leading_zeros())
    }
}

/// parallel-rdp `dz_compress` (the renderer's bit-test form).
fn dz_compress_bits(dz: i32) -> i32 {
    let mut v = 0;
    if dz & 0xff00 != 0 {
        v |= 8;
    }
    if dz & 0xf0f0 != 0 {
        v |= 4;
    }
    if dz & 0xcccc != 0 {
        v |= 2;
    }
    if dz & 0xaaaa != 0 {
        v |= 1;
    }
    v
}

fn accesses_texel0(c: &[u8; 8]) -> bool {
    c[0] == 1 || c[1] == 1 || c[2] == 1 || c[3] == 1 || c[2] == 8 || c[4] == 1 || c[5] == 1 || c[6] == 1 || c[7] == 1
}
fn accesses_texel1(c: &[u8; 8]) -> bool {
    c[0] == 2 || c[1] == 2 || c[2] == 2 || c[3] == 2 || c[2] == 9 || c[4] == 2 || c[5] == 2 || c[6] == 2 || c[7] == 2
}
fn accesses_lod_frac(c: &[u8; 8]) -> bool {
    c[2] == 13 || c[6] == 0
}
fn accesses_shade(c: &[u8; 8]) -> bool {
    c[0] == 4 || c[1] == 4 || c[2] == 4 || c[3] == 4 || c[2] == 11 || c[4] == 4 || c[5] == 4 || c[6] == 4 || c[7] == 4
}

impl Ctx {
    /// Rebuild all register-derived fields of `self` in-place from `s`, preserving `self.tiles`
    /// and `self.tlut_rgba16` (lazily refreshed via `RdpScratch::tiles_valid` / `tlut_valid`).
    #[inline(never)]
    pub(super) fn rebuild_from(&mut self, s: &RdpState) {
        let om0 = (s.other_modes >> 32) as u32;
        let om1 = s.other_modes as u32;
        let bit0 = |b: u32| om0 >> b & 1 != 0;
        let bit1 = |b: u32| om1 >> b & 1 != 0;
        let cycle = om0 >> 20 & 3;
        let c0 = (s.combine >> 32) as u32;
        let c1 = s.combine as u32;
        let comb = [
            [
                (c0 >> 20 & 0xf) as u8,
                (c1 >> 28 & 0xf) as u8,
                (c0 >> 15 & 0x1f) as u8,
                (c1 >> 15 & 7) as u8,
                (c0 >> 12 & 7) as u8,
                (c1 >> 12 & 7) as u8,
                (c0 >> 9 & 7) as u8,
                (c1 >> 9 & 7) as u8,
            ],
            [
                (c0 >> 5 & 0xf) as u8,
                (c1 >> 24 & 0xf) as u8,
                (c0 & 0x1f) as u8,
                (c1 >> 6 & 7) as u8,
                (c1 >> 21 & 7) as u8,
                (c1 >> 3 & 7) as u8,
                (c1 >> 18 & 7) as u8,
                (c1 & 7) as u8,
            ],
        ];
        let sc1 = s.scissor as u32;
        self.copy = cycle == 2;
        self.fill = cycle == 3;
        self.multi_cycle = cycle == 1;
        self.perspective = bit0(19);
        self.detail = bit0(18);
        self.sharpen = bit0(17);
        self.tex_lod = bit0(16);
        self.tlut = bit0(15);
        self.tlut_type = bit0(14);
        self.sample_quad = bit0(13);
        self.mid_texel = bit0(12);
        self.bilerp0 = bit0(11);
        self.bilerp1 = bit0(10);
        self.convert_one = bit0(9);
        self.force_blend = bit1(14);
        self.alpha_cvg_select = bit1(13);
        self.cvg_times_alpha = bit1(12);
        self.color_on_cvg = bit1(7);
        self.image_read = bit1(6);
        self.z_update = bit1(5);
        self.z_compare = bit1(4);
        self.aa = bit1(3);
        self.alpha_test_dither = bit1(1);
        self.alpha_test = bit1(0);
        self.interlace = sc1 >> 25 & 1 != 0;
        self.uses_texel0 = false;
        self.uses_texel1 = false;
        self.uses_pipelined_texel1 = false;
        self.texel1_only_when_lod_nonzero = false;
        self.uses_lod = false;
        self.need_st = false;
        self.need_shade = false;
        self.need_dither_coeff = false;
        self.need_z = false;
        self.early_z = false;
        self.need_noise = false;
        self.need_noise_dual = false;
        self.noise_only_shade_alpha = false;
        self.dither = om0 >> 4 & 0xf;
        self.comb = comb;
        self.rgb_mul_zero = [
            (comb[0][0] >= 8 && comb[0][1] >= 8) || comb[0][2] >= 16,
            (comb[1][0] >= 8 && comb[1][1] >= 8) || comb[1][2] >= 16,
        ];
        self.alpha_mul_zero = [
            (comb[0][4] == 7 && comb[0][5] == 7) || comb[0][6] == 7,
            (comb[1][4] == 7 && comb[1][5] == 7) || comb[1][6] == 7,
        ];
        self.consts = [[[0; 4]; 4]; 2];
        self.blend_multi = cycle == 1;
        self.dither_en = (om0 >> 6 & 3) != 3;
        self.cvg_mode = om1 >> 8 & 3;
        self.z_mode = om1 >> 10 & 3;
        self.blend_modes = [
            [
                (om1 >> 30 & 3) as u8,
                (om1 >> 26 & 3) as u8,
                (om1 >> 22 & 3) as u8,
                (om1 >> 18 & 3) as u8,
            ],
            [
                (om1 >> 28 & 3) as u8,
                (om1 >> 24 & 3) as u8,
                (om1 >> 20 & 3) as u8,
                (om1 >> 16 & 3) as u8,
            ],
        ];
        self.fog = rgba_bytes(s.fog);
        self.blend_color = rgba_bytes(s.blend);
        self.fill_color = s.fill;
        self.dz = 0;
        self.dz_compressed = 0;
        self.min_lod = ((s.prim >> 40) & 31) as i32;
        self.factors = [0; 4];

        if self.fill || self.copy {
            return;
        }

        // build_derived_attributes: delta Z (prim_depth case; per-triangle dz is updated in draw()).
        self.need_z = self.z_compare || self.z_update;
        self.early_z = self.z_compare && !self.cvg_times_alpha;
        if self.need_z && self.use_prim_depth(s) {
            self.dz = (s.prim_depth & 0xffff) as i32;
            self.dz_compressed = dz_compress_bits(self.dz);
        }
        let m = s.convert;
        for (i, f) in self.factors.iter_mut().enumerate() {
            *f = 2 * sext((m >> (45 - 9 * i)) as u32 & 0x1ff, 9) + 1;
        }
        self.build_constants(s);

        // deduce_static_texture_state (the flags it sets; the static format is an optimization).
        let (u0, u1, up, ul) = if self.multi_cycle {
            (
                accesses_texel0(&self.comb[0]) || accesses_texel1(&self.comb[1]),
                accesses_texel1(&self.comb[0]) || accesses_texel0(&self.comb[1]),
                false,
                accesses_lod_frac(&self.comb[0]) || accesses_lod_frac(&self.comb[1]),
            )
        } else {
            // parallel-rdp leaves the LOD fraction unset in 1-cycle mode. PeterLemon's hardware
            // captures (Cycle1TextureRectangle*, alpha = texel0 alpha × LOD fraction) show the
            // LOD unit still runs, so compute it the same way as in 2-cycle mode (LLP 0004 D7).
            (
                accesses_texel0(&self.comb[1]),
                false,
                accesses_texel1(&self.comb[1]),
                accesses_lod_frac(&self.comb[1]),
            )
        };
        self.uses_texel0 = u0 || (u1 && self.convert_one);
        self.uses_texel1 = u1;
        self.uses_pipelined_texel1 = up;
        self.uses_lod = ul || (self.tex_lod && (u0 || u1));
        self.need_st = self.uses_texel0 || self.uses_texel1 || self.uses_pipelined_texel1 || self.uses_lod;
        self.need_shade = accesses_shade(&self.comb[1])
            || (self.multi_cycle && accesses_shade(&self.comb[0]))
            || self.blend_modes[0][1] == 2
            || (self.blend_multi && self.blend_modes[1][1] == 2);
        let uses_shade_alpha = self.blend_modes[0][1] == 2 || (self.blend_multi && self.blend_modes[1][1] == 2);
        self.need_dither_coeff = self.dither_en || !self.alpha_cvg_select || uses_shade_alpha;

        // deduce_noise_state.
        let d = self.dither;
        let rgb_noise = ((d >> 2) & 3) == 2;
        let alpha_noise = (d & 3) == 2;
        let comb_noise0 = self.multi_cycle && self.comb[0][0] == 7;
        let comb_noise1 = self.comb[1][0] == 7;
        let comb_noise = comb_noise0 || comb_noise1;
        let at_noise = self.alpha_test && self.alpha_test_dither;
        if comb_noise0 && comb_noise1 {
            self.need_noise_dual = true;
        }
        if rgb_noise || comb_noise || at_noise {
            self.need_noise = true;
        } else if alpha_noise {
            if !self.alpha_cvg_select {
                self.need_noise = true;
            } else if uses_shade_alpha {
                self.need_noise = true;
                self.noise_only_shade_alpha = true;
            }
        }

        // normalize_static_state.
        if !self.multi_cycle && !self.uses_pipelined_texel1 {
            self.bilerp1 = false;
            self.convert_one = false;
        }
        // When cycle 0 only references texel1 inside `(a - b) * lod_frac` and cycle 1
        // never reads cycle 0's texel1 (which cycle 1 sees as selector 1 / alpha selector 8),
        // sampling tile1 is provably dead whenever `lod_frac == 0`.
        if self.multi_cycle && self.uses_texel1 && !self.uses_pipelined_texel1 && !self.convert_one {
            let c0 = self.comb[0];
            let c1 = self.comb[1];
            let rgb0_ok = c0[3] != 2
                && ((c0[0] != 2 && c0[1] != 2 && c0[2] != 2 && c0[2] != 9) || c0[2] == 13);
            let a0_ok = c0[7] != 2 && ((c0[4] != 2 && c0[5] != 2 && c0[6] != 2) || c0[6] == 0);
            let cyc1_no_t1 = c1[0] != 1
                && c1[1] != 1
                && c1[2] != 1
                && c1[2] != 8
                && c1[3] != 1
                && c1[4] != 1
                && c1[5] != 1
                && c1[6] != 1
                && c1[7] != 1;
            self.texel1_only_when_lod_nonzero = rgb0_ok && a0_ok && cyc1_no_t1;
        }
    }

    pub(super) fn use_prim_depth(&self, s: &RdpState) -> bool {
        s.other_modes >> 2 & 1 != 0
    }

    /// parallel-rdp `build_combiner_constants`.
    fn build_constants(&mut self, s: &RdpState) {
        let prim = s.prim as u32;
        let env = s.env;
        let lod_frac = ((s.prim >> 32) & 0xff) as i32;
        let k4 = ((s.convert >> 9) & 0x1ff) as i32;
        let k5 = (s.convert & 0x1ff) as i32;
        let gb0 = (s.key_gb >> 32) as u32;
        let _ = gb0;
        let gb1 = s.key_gb as u32;
        let r1 = s.key_r as u32;
        let key_center = [(r1 >> 8 & 0xff) as i32, (gb1 >> 24) as i32, (gb1 >> 8 & 0xff) as i32];
        let key_scale = [(r1 & 0xff) as i32, (gb1 >> 16 & 0xff) as i32, (gb1 & 0xff) as i32];
        let p = rgba_bytes(prim);
        let e = rgba_bytes(env);
        for cyc in 0..2 {
            let sel = self.comb[cyc];
            let out = &mut self.consts[cyc];
            let set_rgb = |o: &mut [i32; 4], v: [i32; 3]| o[..3].copy_from_slice(&v);
            match sel[0] {
                5 => set_rgb(&mut out[0], [e[0], e[1], e[2]]),
                3 => set_rgb(&mut out[0], [p[0], p[1], p[2]]),
                _ => {}
            }
            match sel[1] {
                5 => set_rgb(&mut out[1], [e[0], e[1], e[2]]),
                3 => set_rgb(&mut out[1], [p[0], p[1], p[2]]),
                7 => set_rgb(&mut out[1], [0, k4 >> 8, k4 & 0xff]),
                6 => set_rgb(&mut out[1], key_center),
                _ => {}
            }
            match sel[2] {
                3 => set_rgb(&mut out[2], [p[0], p[1], p[2]]),
                5 => set_rgb(&mut out[2], [e[0], e[1], e[2]]),
                10 => set_rgb(&mut out[2], [p[3]; 3]),
                12 => set_rgb(&mut out[2], [e[3]; 3]),
                14 => set_rgb(&mut out[2], [lod_frac; 3]),
                15 => set_rgb(&mut out[2], [0, k5 >> 8, k5 & 0xff]),
                6 => set_rgb(&mut out[2], key_scale),
                _ => {}
            }
            match sel[3] {
                3 => set_rgb(&mut out[3], [p[0], p[1], p[2]]),
                5 => set_rgb(&mut out[3], [e[0], e[1], e[2]]),
                _ => {}
            }
            match sel[4] {
                3 => out[0][3] = p[3],
                5 => out[0][3] = e[3],
                _ => {}
            }
            match sel[5] {
                3 => out[1][3] = p[3],
                5 => out[1][3] = e[3],
                _ => {}
            }
            match sel[6] {
                3 => out[2][3] = p[3],
                5 => out[2][3] = e[3],
                6 => out[2][3] = lod_frac,
                _ => {}
            }
            match sel[7] {
                3 => out[3][3] = p[3],
                5 => out[3][3] = e[3],
                _ => {}
            }
        }
    }
}

/// Cached decoded `Ctx` + `FastKernel` + memory-read flags owned by `RdpScratch`,
/// avoiding ~1 KiB stack setup, tile decoding, and kernel classification on every triangle
/// when RDP state registers haven't changed.
pub(crate) struct CtxCache {
    ctx: Ctx,
    fast_kernel: FastKernel,
    need_mem_color: bool,
    read_color_for_z: bool,
    cached_tile: u8,
    cached_ram_len: usize,
}

impl CtxCache {
    fn new() -> Self {
        Self {
            ctx: Ctx::default(),
            fast_kernel: FastKernel::None,
            need_mem_color: false,
            read_color_for_z: false,
            cached_tile: 0xff,
            cached_ram_len: 0,
        }
    }
}

/// Reusable per-display-list scratch buffers for 64-pixel chunked span sampling.
/// Allocated once in `RdpState::stream_bytes` so inner scanline loops never `memset` stack arrays.
pub(super) struct SpanScratch {
    hits_i: [u16; 64],
    hits_z: [i32; 64],
    hits_t0: [u8; 64],
    hits_t1: [u8; 64],
    hits_lod: [i32; 64],
    hits_cov: [u8; 64],
    hits_flags: [u8; 64],
    hits_z_cov: [u8; 64],
    hits_aux16: [u16; 64],
    hits_aux8: [u8; 64],
    hits_d_bits: [u8; 64],
    hits_mem_cvg: [u8; 64],
    sts: [[i32; 2]; 64],
    st_work: [[i32; 2]; 64],
    tex0: [[i32; 4]; 64],
    tex1: [[i32; 4]; 64],
}

impl SpanScratch {
    pub(super) fn new() -> Self {
        Self {
            hits_i: [0; 64],
            hits_z: [0; 64],
            hits_t0: [0; 64],
            hits_t1: [0; 64],
            hits_lod: [0; 64],
            hits_cov: [0; 64],
            hits_flags: [0; 64],
            hits_z_cov: [0; 64],
            hits_aux16: [0; 64],
            hits_aux8: [0; 64],
            hits_d_bits: [0; 64],
            hits_mem_cvg: [0; 64],
            sts: [[0; 2]; 64],
            st_work: [[0; 2]; 64],
            tex0: [[0; 4]; 64],
            tex1: [[0; 4]; 64],
        }
    }
}

/// Decode a triangle command (opcodes 0x08–0x0f) and draw it.
pub(super) fn triangle(
    s: &mut RdpState,
    ram: &mut [u8],
    op: u8,
    cmd: &[u64],
    dirty: &mut Dirty,
    scratch: &mut SpanScratch,
) -> Result<(), ()> {
    let w0 = (cmd[0] >> 32) as u32;
    let w1 = cmd[0] as u32;
    let w2 = (cmd[1] >> 32) as u32;
    let w3 = cmd[1] as u32;
    let w4 = (cmd[2] >> 32) as u32;
    let w5 = cmd[2] as u32;
    let w6 = (cmd[3] >> 32) as u32;
    let w7 = cmd[3] as u32;
    let copy = (s.other_modes >> 52) & 3 == 2;
    let flip = w0 & 0x80_0000 != 0;
    let sign_dxhdy = w5 & 0x8000_0000 != 0;
    let mut setup = Setup {
        flags: if flip { FLIP } else { 0 }
            | if flip == sign_dxhdy { DO_OFFSET } else { 0 }
            | if copy { SKIP_XFRAC } else { 0 },
        tile: (w0 >> 16) & 63,
        yl: sext(w0, 14),
        ym: sext(w1 >> 16, 14),
        yh: sext(w1, 14),
        xl: sext(w2, 28) >> 1,
        xh: sext(w4, 28) >> 1,
        xm: sext(w6, 28) >> 1,
        dxldy: sext(w3 >> 2, 28) >> 1,
        dxhdy: sext(w5 >> 2, 28) >> 1,
        dxmdy: sext(w7 >> 2, 28) >> 1,
    };
    let mut attr = Attr::default();
    let mut at = 4usize;
    let hi = |x: u32, y: u32| ((x & 0xffff_0000) | (y >> 16)) as i32;
    let lo = |x: u32, y: u32| ((x << 16) | (y & 0xffff)) as i32;
    if op & 4 != 0 {
        let a = &cmd[at..at + 8];
        let (a0, a1) = ((a[0] >> 32) as u32, a[0] as u32);
        let (a2, a3) = ((a[1] >> 32) as u32, a[1] as u32);
        let (a4, a5) = ((a[2] >> 32) as u32, a[2] as u32);
        let (a6, a7) = ((a[3] >> 32) as u32, a[3] as u32);
        let (a8, a9) = ((a[4] >> 32) as u32, a[4] as u32);
        let (a10, a11) = ((a[5] >> 32) as u32, a[5] as u32);
        let (a12, a13) = ((a[6] >> 32) as u32, a[6] as u32);
        let (a14, a15) = ((a[7] >> 32) as u32, a[7] as u32);
        attr.rgba = [hi(a0, a4), lo(a0, a4), hi(a1, a5), lo(a1, a5)];
        attr.drgba_dx = [hi(a2, a6), lo(a2, a6), hi(a3, a7), lo(a3, a7)];
        attr.drgba_de = [hi(a8, a12), lo(a8, a12), hi(a9, a13), lo(a9, a13)];
        attr.drgba_dy = [hi(a10, a14), lo(a10, a14), hi(a11, a15), lo(a11, a15)];
        at += 8;
    }
    if op & 2 != 0 {
        let a = &cmd[at..at + 8];
        let (a0, a1) = ((a[0] >> 32) as u32, a[0] as u32);
        let (a2, a3) = ((a[1] >> 32) as u32, a[1] as u32);
        let (a4, a5) = ((a[2] >> 32) as u32, a[2] as u32);
        let (a6, a7) = ((a[3] >> 32) as u32, a[3] as u32);
        let (a8, a9) = ((a[4] >> 32) as u32, a[4] as u32);
        let (a10, a11) = ((a[5] >> 32) as u32, a[5] as u32);
        let (a12, a13) = ((a[6] >> 32) as u32, a[6] as u32);
        let (a14, a15) = ((a[7] >> 32) as u32, a[7] as u32);
        attr.stzw[0] = hi(a0, a4);
        attr.stzw[1] = lo(a0, a4);
        attr.stzw[3] = hi(a1, a5);
        attr.dstzw_dx[0] = hi(a2, a6);
        attr.dstzw_dx[1] = lo(a2, a6);
        attr.dstzw_dx[3] = hi(a3, a7);
        attr.dstzw_de[0] = hi(a8, a12);
        attr.dstzw_de[1] = lo(a8, a12);
        attr.dstzw_de[3] = hi(a9, a13);
        attr.dstzw_dy[0] = hi(a10, a14);
        attr.dstzw_dy[1] = lo(a10, a14);
        attr.dstzw_dy[3] = hi(a11, a15);
        at += 8;
    }
    if op & 1 != 0 {
        attr.stzw[2] = (cmd[at] >> 32) as u32 as i32;
        attr.dstzw_dx[2] = cmd[at] as u32 as i32;
        attr.dstzw_de[2] = (cmd[at + 1] >> 32) as u32 as i32;
        attr.dstzw_dy[2] = cmd[at + 1] as u32 as i32;
    }
    let _ = &mut setup;
    draw(s, ram, setup, attr, dirty, scratch)
}

fn rect_setup(s: &RdpState, w0: u32, w1: u32) -> Setup {
    let xl = ((w0 >> 12) & 0xfff) as i32;
    let mut yl = (w0 & 0xfff) as i32;
    let xh = ((w1 >> 12) & 0xfff) as i32;
    let yh = (w1 & 0xfff) as i32;
    let cycle = (s.other_modes >> 52) & 3;
    if cycle >= 2 {
        yl |= 3;
    }
    Setup {
        xh: xh << 13,
        xl: xl << 13,
        xm: xl << 13,
        ym: yl,
        yl,
        yh,
        flags: FLIP,
        ..Setup::default()
    }
}

pub(super) fn fill_rectangle(
    s: &mut RdpState,
    ram: &mut [u8],
    w0: u32,
    w1: u32,
    dirty: &mut Dirty,
    scratch: &mut SpanScratch,
) -> Result<(), ()> {
    let setup = rect_setup(s, w0, w1);
    draw(s, ram, setup, Attr::default(), dirty, scratch)
}

pub(super) fn texture_rectangle(
    s: &mut RdpState,
    ram: &mut [u8],
    w: [u32; 4],
    flipped: bool,
    dirty: &mut Dirty,
    scratch: &mut SpanScratch,
) -> Result<(), ()> {
    let mut setup = rect_setup(s, w[0], w[1]);
    setup.tile = (w[1] >> 24) & 7;
    if (s.other_modes >> 52) & 3 == 2 {
        setup.flags |= SKIP_XFRAC;
    }
    let st_s = ((w[2] >> 16) & 0xffff) as i32;
    let st_t = (w[2] & 0xffff) as i32;
    let dsdx = sext(w[3] >> 16, 16);
    let dtdy = sext(w[3], 16);
    let mut attr = Attr::default();
    attr.stzw[0] = st_s << 16;
    attr.stzw[1] = st_t << 16;
    if flipped {
        attr.dstzw_dx[1] = dtdy << 11;
        attr.dstzw_de[0] = dsdx << 11;
        attr.dstzw_dy[0] = dsdx << 11;
    } else {
        attr.dstzw_dx[0] = dsdx << 11;
        attr.dstzw_de[1] = dtdy << 11;
        attr.dstzw_dy[1] = dtdy << 11;
    }
    draw(s, ram, setup, attr, dirty, scratch)
}

/// Quantize a 1/2^15-pixel X to eighths, with a sticky low bit (span_setup.comp `quantize_x`).
#[inline]
fn quantize_x(x: i32) -> i32 {
    (x >> 12) | ((x & 0xfff) != 0) as i32
}

/// One scanline's span (span_setup.comp).
#[inline(never)]
fn span(setup: &Setup, attr: &Attr, sc: &[i32; 4], y: i32) -> Span {
    let flip = setup.flags & FLIP != 0;
    let mut sp = Span::default();
    {
        let ybase = setup.yh >> 2;
        let dy = y.wrapping_sub(ybase);
        let mut xh = setup.xh.wrapping_add(dy.wrapping_mul(setup.dxhdy.wrapping_shl(2)));
        let do_off = setup.flags & DO_OFFSET != 0;
        if do_off {
            xh = xh.wrapping_add(3i32.wrapping_mul(setup.dxhdy));
        }
        sp.base_x = xh >> 15;
        let xfrac = if setup.flags & SKIP_XFRAC != 0 { 0 } else { (xh >> 7) & 0xff };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let v_dy = i32x4_splat(dy);
            let v_xf = i32x4_splat(xfrac);
            let m_1ff = i32x4_splat(!0x1ff);
            let m_3ff = i32x4_splat(!0x3ff);
            let m_1 = i32x4_splat(!1);
            let step4 = |base: [i32; 4], d_dx: [i32; 4], d_de: [i32; 4], d_dy: [i32; 4]| -> [i32; 4] {
                let v_de = simd_rgb::load4(d_de);
                let mut acc = v128_and(i32x4_add(simd_rgb::load4(base), i32x4_mul(v_dy, v_de)), m_1ff);
                if do_off {
                    let deh = v128_and(v_de, m_1ff);
                    let dyh = v128_and(simd_rgb::load4(d_dy), m_1ff);
                    let diff = i32x4_add(
                        i32x4_sub(i32x4_sub(deh, i32x4_shr(deh, 2)), dyh),
                        i32x4_shr(dyh, 2),
                    );
                    acc = i32x4_add(acc, diff);
                }
                let dx_step = v128_and(i32x4_shr(simd_rgb::load4(d_dx), 8), m_1);
                let res = v128_and(i32x4_sub(acc, i32x4_mul(v_xf, dx_step)), m_3ff);
                let mut out = [0i32; 4];
                // SAFETY: `[i32; 4]` is 16 writable bytes; Wasm SIMD allows unaligned stores.
                unsafe { v128_store(out.as_mut_ptr().cast(), res) };
                out
            };
            sp.rgba = step4(attr.rgba, attr.drgba_dx, attr.drgba_de, attr.drgba_dy);
            sp.stzw = step4(attr.stzw, attr.dstzw_dx, attr.dstzw_de, attr.dstzw_dy);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let mut drgba_diff = [0i32; 4];
            let mut dstzw_diff = [0i32; 4];
            if do_off {
                for i in 0..4 {
                    let deh = attr.drgba_de[i] & !0x1ff;
                    let dyh = attr.drgba_dy[i] & !0x1ff;
                    drgba_diff[i] = deh.wrapping_sub(deh >> 2).wrapping_sub(dyh).wrapping_add(dyh >> 2);
                    let deh = attr.dstzw_de[i] & !0x1ff;
                    let dyh = attr.dstzw_dy[i] & !0x1ff;
                    dstzw_diff[i] = deh.wrapping_sub(deh >> 2).wrapping_sub(dyh).wrapping_add(dyh >> 2);
                }
            }
            for i in 0..4 {
                let v = attr.rgba[i].wrapping_add(dy.wrapping_mul(attr.drgba_de[i]));
                sp.rgba[i] = ((v & !0x1ff)
                    .wrapping_add(drgba_diff[i])
                    .wrapping_sub(xfrac.wrapping_mul((attr.drgba_dx[i] >> 8) & !1)))
                    & !0x3ff;
                let v = attr.stzw[i].wrapping_add(dy.wrapping_mul(attr.dstzw_de[i]));
                sp.stzw[i] = ((v & !0x1ff)
                    .wrapping_add(dstzw_diff[i])
                    .wrapping_sub(xfrac.wrapping_mul((attr.dstzw_dx[i] >> 8) & !1)))
                    & !0x3ff;
            }
        }
    }
    let yh_base = setup.yh & !3;
    let ym_base = setup.ym;
    let y_sub = y.wrapping_mul(4);
    let ylo = setup.yh.max(sc[1]);
    let yhi = setup.yl.min(sc[3]);
    let lo_sc = sc[0] << 1;
    let hi_sc = sc[2] << 1;
    let mut xleft = [0i32; 4];
    let mut xright = [0i32; 4];
    let mut invalid = [false; 4];
    let mut all_over = true;
    let mut all_under = true;
    for k in 0..4 {
        let ys = y_sub + k as i32;
        let clip_y = ys < ylo || ys >= yhi;
        let xh = setup.xh.wrapping_add(ys.wrapping_sub(yh_base).wrapping_mul(setup.dxhdy));
        let xm = setup.xm.wrapping_add(ys.wrapping_sub(yh_base).wrapping_mul(setup.dxmdy));
        let mut xl = setup.xl.wrapping_add(ys.wrapping_sub(ym_base).wrapping_mul(setup.dxldy));
        if ys < setup.ym {
            xl = xm;
        }
        let xl = quantize_x((xl << 5) >> 5);
        let xh = quantize_x((xh << 5) >> 5);
        let (l, r) = if flip { (xh, xl) } else { (xl, xh) };
        invalid[k] = (l >> 1) > (r >> 1) || clip_y;
        all_over &= l.min(r) >= hi_sc;
        all_under &= l.max(r) < lo_sc;
        xleft[k] = l.max(lo_sc).min(hi_sc);
        xright[k] = r.max(lo_sc).min(hi_sc);
        if invalid[k] {
            xleft[k] = 0xffff;
            xright[k] = 0;
        }
    }
    sp.start_x = xleft.iter().copied().min().unwrap() >> 3;
    sp.end_x = xright.iter().copied().max().unwrap() >> 3;
    for k in 0..4 {
        sp.xleft[k] = xleft[k] as u16;
        sp.xright[k] = xright[k] as u16;
    }
    sp.valid = !invalid.iter().all(|&i| i) && !all_over && !all_under;
    if setup.flags & INTERLACE_FIELD != 0 && ((y & 1) != 0) != (setup.flags & INTERLACE_KEEP_ODD != 0) {
        sp.valid = false;
    }
    sp.lodlength = if flip { sp.end_x - sp.base_x } else { sp.base_x - sp.start_x } as i16;
    sp
}

/// coverage.h `compute_coverage`: one bit per sample point, 0x01 0x02 / 0x04 0x08 / …
#[inline(always)]
fn compute_coverage(xleft: &[u16; 4], xright: &[u16; 4], x: i32) -> u32 {
    let base = (x as u16).wrapping_shl(3);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_xs = i16x8_add(u16x8_splat(base), u16x8(0, 4, 2, 6, 0, 4, 2, 6));
        // SAFETY: `[u16; 4]` is 8 readable bytes; `v128_load64_zero` allows unaligned loads.
        let xl4 = unsafe { v128_load64_zero(xleft.as_ptr().cast()) };
        let xr4 = unsafe { v128_load64_zero(xright.as_ptr().cast()) };
        let v_xl = i16x8_shuffle::<0, 0, 1, 1, 2, 2, 3, 3>(xl4, xl4);
        let v_xr = i16x8_shuffle::<0, 0, 1, 1, 2, 2, 3, 3>(xr4, xr4);
        i16x8_bitmask(v128_and(u16x8_ge(v_xs, v_xl), u16x8_lt(v_xs, v_xr))) as u32
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        const OFF: [u16; 4] = [0, 4, 2, 6];
        let mut clip = 0u32;
        for (i, &o) in OFF.iter().enumerate() {
            let xs = base.wrapping_add(o);
            let l0 = i >> 1; // xleft.xxyy
            if xs < xleft[l0] || xs >= xright[l0] {
                clip |= 1 << i;
            }
            let l1 = 2 + (i >> 1); // xleft.zzww
            if xs < xleft[l1] || xs >= xright[l1] {
                clip |= 16 << i;
            }
        }
        !clip & 0xff
    }
}

/// What a shaded pixel hands to the memory stage (data_structures.h `ShadedData`).
#[derive(Clone, Copy)]
pub(super) struct Shaded {
    pub(super) combined: [i32; 4],
    pub(super) z: i32,
    pub(super) dith: i32,
    pub(super) coverage: i32,
    pub(super) shade_alpha: i32,
}

#[cfg(test)]
thread_local! {
    /// Tests set this to run fills through the general per-pixel loop, to compare.
    pub(super) static GENERIC_FILL: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(test)]
fn generic_fill() -> bool {
    GENERIC_FILL.with(|g| g.get())
}

#[cfg(not(test))]
#[inline(always)]
fn generic_fill() -> bool {
    false
}

/// Compact out-of-line (`#[inline(never)]`) interior kernels for the hottest 3D modes
/// so they compile to tiny register-resident loops without bloating `draw_rgba5551_chunk`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FastKernel {
    None,
    /// 1-cycle `texel0 * shade` opaque (optional Z-buffer and alpha test).
    TexShadeZ { alpha_mode: u8, has_z: bool },
    /// 1-cycle Z-buffered Gouraud-shaded untextured opaque (`shade`).
    ShadeZ,
    /// 1-cycle XLU (`m0=[0,0,1,0]`, optional Z-buffer; mode 0=`shade`+`t0.a`,
    /// 1=`t0*shade`+`t0.a*prim.a`, 2=`lerp(b,a,t0)`+`t0.a`, 3=`lerp(b,a,t0)`+`t0.a*k.a`,
    /// 4=`t0*shade`+`t0.a*shade.a`, 5=`t0*shade`+`t0.a`).
    TexShadeXluZ { mode: u8, has_z: bool },
    /// 2-cycle `((texel0 - prim) * env + prim) * shade` with `m0=[0,3,0,2], m1=[0,0,1,0]` XLU.
    Banjo2c,
    /// 2-cycle untextured `((0x100 - prim) * env + prim) * shade` with identity blenders.
    Banjo2cSky,
    /// 2-cycle opaque 3D (`mode 0`=DKR fog, `1`=OoT/MM fog `t0*sh*k` w/ shade.a, `2`=Banjo opa,
    /// `3`=Banjo shade-lerp, `4`=`t0*sh` + `m0=[0,2,3,0]` shade-alpha fog,
    /// `5`=`t0*sh*k` + `m0=[3,1,0,0]` fog.a).
    DkrFog2c { mode: u8, has_z: bool },
    /// 2-cycle Z-buffered fogged dual-texture opaque (`lerp(t0,t1,k)*sh` + fog, OoT 2.6M px).
    ZeldaTex2FogZ,
    /// 1-cycle non-Z untextured Gouraud (`shade`, opaque or XLU, SM64 1.55M px).
    ShadeNoZ { xlu: bool },
    /// 1-cycle non-Z textured identity-blender (`0=t0`, `1=k0*t0`, `2=t0*k2`; optional alpha test).
    TexNoZ { mul_const: u8, alpha_mode: u8 },
    /// 1-cycle non-Z textured XLU (`m0=[0,0,1,0]`, SSB64/MM/Conker/OoT; optional alpha test).
    TexXluNoZ { mode: u8 },
    /// 2-cycle non-Z 2-texture (`t0`, `t1`) sky/title/effect spans (MM/OoT).
    Tex2NoZ { mode: u8 },
    /// 2-cycle trilinear mipmap + Gouraud + Fog (`lerp(t0,t1,lod_frac) * shade` + fog `m0=[3,2|1,0,0]`, GoldenEye/PD).
    TrilinearFogZ { fog_mode: u8, has_z: bool },
    /// 2-cycle trilinear mipmap + Gouraud + Fog + XLU/Decal (`m1=[0,0,1,0]`, GoldenEye/PD XLU/decal).
    TrilinearXluZ { fog_mode: u8, decal: bool, alpha_mul_shade: bool },
    /// 1-cycle non-Z textured sky lerp (`lerp(env/prim, shade, t0)`, GoldenEye sky).
    SkyLerpNoZ,
    /// 2-cycle untextured Gouraud + Fog (`shade`, `m0=[3,2|1,0,0]`, opaque Z-buffered).
    ShadeFog2cZ { fog_mode: u8 },
    /// 2-cycle untextured DKR sky/gradient (`lerp(shade, k0, k0a) * k1` + fog, no Z, 4P DKR 1.69M px).
    DkrSky2cNoZ,
    /// 2-cycle textured DKR fogged XLU/decal (`t0*sh` -> `lerp(c0, k, ka)` + fog + XLU blend, no Z write).
    DkrFog2cXluZ { decal: bool },
}

/// Draw one primitive (parallel-rdp `draw_shaded_primitive`, then the ubershader per pixel).
fn draw(
    s: &mut RdpState,
    ram: &mut [u8],
    mut setup: Setup,
    mut attr: Attr,
    dirty: &mut Dirty,
    scratch: &mut SpanScratch,
) -> Result<(), ()> {
    let prim_index = s.prims;
    s.prims = s.prims.wrapping_add(1);

    let fb = Fb::new(s, ram.len());
    let cycle_check = (s.other_modes >> 52) & 3;
    if cycle_check == 3 && fb.fmt == pixel::FMT_I4 {
        // Hardware crashes (parallel-rdp `validate_draw_state`).
        return Err(());
    }
    if cycle_check == 2 && fb.fmt == pixel::FMT_RGBA8888 {
        return Err(());
    }

    // fixup_triangle_setup
    if setup.ym < (setup.yh & !3) {
        setup.ym = i16::MAX as i32;
    }
    let sc0 = (s.scissor >> 32) as u32;
    let sc1 = s.scissor as u32;
    if sc1 >> 25 & 1 != 0 {
        setup.flags |= INTERLACE_FIELD;
        if sc1 >> 24 & 1 != 0 {
            setup.flags |= INTERLACE_KEEP_ODD;
        }
    }
    let sc = [
        (sc0 >> 12 & 0xfff) as i32,
        (sc0 & 0xfff) as i32,
        (sc1 >> 12 & 0xfff) as i32,
        (sc1 & 0xfff) as i32,
    ];

    // allocate_span_jobs
    let min_line = setup.yh.max(sc[1]) >> 2;
    let max_line = (setup.yl - 1).min(sc[3] - 1) >> 2;
    if max_line < min_line {
        return Ok(());
    }
    let last_line = max_line.min(min_line + 1022);

    // Parallel scanline-band fast reject before Ctx::new / tile decode / kernel setup.
    let band_workers = s.scratch.band_workers;
    let band_index = s.scratch.band_index;
    let first_band_y = if band_workers > 1 {
        let s0 = (min_line as u32) >> 3;
        let s1 = (last_line as u32) >> 3;
        let rem = if band_workers == 3 {
            s0 % 3
        } else {
            s0 % band_workers
        };
        let delta = if rem <= band_index {
            band_index - rem
        } else {
            band_workers - rem + band_index
        };
        if s0 + delta > s1 {
            return Ok(());
        }
        if delta == 0 {
            min_line
        } else {
            ((s0 + delta) << 3) as i32
        }
    } else {
        min_line
    };

    #[inline(never)]
    fn classify_fast_kernel(ctx: &Ctx, fb: &Fb, setup: &Setup, m0: [u8; 4], m1: [u8; 4]) -> FastKernel {
    if generic_fill()
        || ctx.fill
        || ctx.copy
        || fb.fmt != pixel::FMT_RGBA5551
        || (fb.alias && ctx.need_z)
        || ctx.uses_pipelined_texel1
        || ctx.cvg_times_alpha
    {
        return FastKernel::None;
    }
    let c0 = ctx.comb[0];
    let c1 = ctx.comb[1];
    let no_noise = !ctx.need_noise;
    let tile0_idx = (setup.tile & 7) as usize;
    let tile1_idx = ((setup.tile + 1) & 7) as usize;
    let tex0_only = !ctx.uses_lod
        && ctx.uses_texel0
        && !ctx.uses_texel1
        && ctx.bilerp0
        && !ctx.convert_one
        && ctx.tiles[tile0_idx].fmt != texture::FMT_YUV;
    let tex01_ok = !ctx.uses_lod
        && ctx.uses_texel0
        && ctx.uses_texel1
        && ctx.bilerp0
        && ctx.bilerp1
        && !ctx.convert_one
        && ctx.tiles[tile0_idx].fmt != texture::FMT_YUV
        && ctx.tiles[tile1_idx].fmt != texture::FMT_YUV;
    let write_full_cvg = matches!(ctx.cvg_mode, 0 | 2) || !ctx.image_read;
    if ctx.uses_lod {
            let rgb_not_noise = (ctx.dither >> 2) != 2;
            let all_non_yuv = ctx.tiles.iter().all(|t| t.fmt != texture::FMT_YUV);
            if ctx.multi_cycle
                && !ctx.sharpen
                && ctx.uses_texel0
                && ctx.uses_texel1
                && ctx.bilerp0
                && ctx.bilerp1
                && !ctx.convert_one
                && all_non_yuv
                && rgb_not_noise
                && !ctx.alpha_test
                && !ctx.rgb_mul_zero[0]
                && !ctx.rgb_mul_zero[1]
                && c0[0] == 2
                && c0[1] == 1
                && c0[2] == 13
                && c0[3] == 1
                && c1[0] == 0
                && c1[1] >= 8
                && c1[2] == 4
                && c1[3] == 7
                && (m0 == [3, 2, 0, 0] || m0 == [3, 1, 0, 0] || m0 == [0, 3, 0, 2])
            {
                let fog_mode = if m0 == [0, 3, 0, 2] {
                    2
                } else if m0[1] == 1 {
                    1
                } else {
                    0
                };
                if !ctx.force_blend
                    && write_full_cvg
                    && m1[0] == 0
                    && ctx.z_compare == ctx.z_update
                    && (!ctx.z_compare || ctx.z_mode == 0 || ctx.z_mode == 2)
                {
                    FastKernel::TrilinearFogZ {
                        fog_mode,
                        has_z: ctx.z_compare,
                    }
                } else if fog_mode != 2
                    && ctx.force_blend
                    && m1 == [0, 0, 1, 0]
                    && ctx.z_compare
                    && !ctx.z_update
                    && (ctx.z_mode == 0 || ctx.z_mode == 2 || ctx.z_mode == 3)
                    && !ctx.alpha_mul_zero[0]
                    && c0[4] == 2
                    && c0[5] == 1
                    && c0[6] == 0
                    && c0[7] == 1
                    && !ctx.alpha_mul_zero[1]
                    && c1[4] == 0
                    && c1[5] == 7
                    && matches!(c1[6], 3 | 4 | 5 | 6)
                    && matches!(c1[7], 3 | 5 | 7)
                {
                    FastKernel::TrilinearXluZ {
                        fog_mode,
                        decal: ctx.z_mode == 3,
                        alpha_mul_shade: c1[6] == 4,
                    }
                } else {
                    FastKernel::None
                }
            } else {
                FastKernel::None
            }
        } else if no_noise
            && tex0_only
            && !ctx.multi_cycle
            && ctx.z_compare == ctx.z_update
            && (!ctx.z_compare || ctx.z_mode == 0 || ctx.z_mode == 2)
            && !ctx.force_blend
            && m0[0] == 0
            && write_full_cvg
            && !ctx.rgb_mul_zero[1]
            && c1[0] == 1
            && c1[1] >= 8
            && c1[2] == 4
            && c1[3] == 7
        {
            if !ctx.alpha_test || ctx.alpha_cvg_select {
                FastKernel::TexShadeZ { alpha_mode: 0, has_z: ctx.z_compare }
            } else if !ctx.alpha_mul_zero[1] && c1[4] == 1 && c1[5] == 7 && c1[6] == 4 && c1[7] == 7 {
                FastKernel::TexShadeZ { alpha_mode: 1, has_z: ctx.z_compare }
            } else if ctx.alpha_mul_zero[1] && c1[7] == 1 {
                FastKernel::TexShadeZ { alpha_mode: 2, has_z: ctx.z_compare }
            } else {
                FastKernel::None
            }
        } else if no_noise
            && !ctx.need_st
            && !ctx.multi_cycle
            && ctx.z_compare
            && ctx.z_update
            && (ctx.z_mode == 0 || ctx.z_mode == 2)
            && !ctx.force_blend
            && m0[0] == 0
            && write_full_cvg
            && (!ctx.alpha_test || ctx.alpha_cvg_select)
            && ctx.need_shade
            && ctx.rgb_mul_zero[1]
            && c1[3] == 4
        {
            FastKernel::ShadeZ
        } else if no_noise
            && tex0_only
            && ctx.multi_cycle
            && ctx.z_compare == ctx.z_update
            && (!ctx.z_compare || ctx.z_mode == 0 || ctx.z_mode == 2)
            && !ctx.force_blend
            && !ctx.alpha_test
            && write_full_cvg
            && m1[0] == 0
        {
            let has_z = ctx.z_compare;
            if m0 == [3, 2, 0, 0]
                && c0[0] == 1
                && c0[1] >= 8
                && c0[2] == 4
                && c0[3] == 7
                && matches!(c1[0], 3 | 5)
                && c1[1] == 0
                && matches!(c1[2], 3 | 5 | 10 | 12 | 14)
                && c1[3] == 0
            {
                FastKernel::DkrFog2c { mode: 0, has_z }
            } else if (m0 == [3, 2, 0, 0] || m0 == [3, 1, 0, 0])
                && c0[0] == 1
                && c0[1] >= 8
                && c0[2] == 4
                && c0[3] == 7
                && c1[1] >= 8
                && c1[3] == 7
                && ((c1[0] == 0 && matches!(c1[2], 3 | 5)) || (matches!(c1[0], 3 | 5) && c1[2] == 0))
            {
                FastKernel::DkrFog2c {
                    mode: if m0[1] == 1 { 5 } else { 1 },
                    has_z,
                }
            } else if m0 == [0, 3, 0, 2]
                && c0[0] == 1
                && c0[1] == 3
                && c0[2] == 5
                && c0[3] == 3
                && c1[0] == 0
                && c1[1] >= 8
                && c1[2] == 4
                && c1[3] == 7
            {
                FastKernel::DkrFog2c { mode: 2, has_z }
            } else if m0[0] == 0
                && m0[2] == 0
                && m0[3] == 0
                && c0[0] == 1
                && c0[1] == 3
                && c0[2] == 11
                && c0[3] == 3
                && c1[0] == 5
                && c1[1] == 0
                && c1[2] == 4
                && c1[3] == 0
            {
                FastKernel::DkrFog2c { mode: 3, has_z }
            } else if m0 == [0, 2, 3, 0]
                && !ctx.rgb_mul_zero[0]
                && c0[0] == 1
                && c0[1] >= 8
                && c0[2] == 4
                && c0[3] == 7
                && ctx.rgb_mul_zero[1]
                && c1[3] == 0
            {
                FastKernel::DkrFog2c { mode: 4, has_z }
            } else {
                FastKernel::None
            }
        } else if no_noise
            && tex01_ok
            && ctx.multi_cycle
            && ctx.z_compare
            && ctx.z_update
            && (ctx.z_mode == 0 || ctx.z_mode == 2)
            && !ctx.force_blend
            && !ctx.alpha_test
            && write_full_cvg
            && m0 == [3, 2, 0, 0]
            && m1[0] == 0
            && c0[0] == 2
            && c0[1] == 1
            && matches!(c0[2], 3 | 5 | 10 | 12 | 14)
            && c0[3] == 1
            && c1[0] == 0
            && c1[1] >= 8
            && c1[2] == 4
            && c1[3] == 7
        {
            FastKernel::ZeldaTex2FogZ
        } else if no_noise
            && tex0_only
            && !ctx.multi_cycle
            && (ctx.z_compare || ctx.need_shade)
            && ((!ctx.z_compare && !ctx.z_update)
                || (ctx.z_compare && (ctx.z_mode == 0 || ctx.z_mode == 2)))
            && ctx.force_blend
            && m0 == [0, 0, 1, 0]
        {
            let has_z = ctx.z_compare;
            if ctx.need_shade && ctx.rgb_mul_zero[1] && c1[3] == 4 && ctx.alpha_mul_zero[1] && c1[7] == 1 {
                FastKernel::TexShadeXluZ { mode: 0, has_z }
            } else if ctx.need_shade
                && !ctx.rgb_mul_zero[1]
                && c1[0] == 1
                && c1[1] >= 8
                && c1[2] == 4
                && c1[3] == 7
            {
                if !ctx.alpha_mul_zero[1] && c1[4] == 1 && c1[5] == 7 && c1[6] == 3 && c1[7] == 7 {
                    FastKernel::TexShadeXluZ { mode: 1, has_z }
                } else if !ctx.alpha_mul_zero[1] && c1[4] == 1 && c1[5] == 7 && c1[6] == 4 && c1[7] == 7 {
                    FastKernel::TexShadeXluZ { mode: 4, has_z }
                } else if ctx.alpha_mul_zero[1] && c1[7] == 1 {
                    FastKernel::TexShadeXluZ { mode: 5, has_z }
                } else {
                    FastKernel::None
                }
            } else if !ctx.need_shade
                && !ctx.rgb_mul_zero[1]
                && matches!(c1[0], 3 | 5)
                && matches!(c1[1], 3 | 5)
                && c1[2] == 1
                && c1[3] == c1[1]
            {
                if ctx.alpha_mul_zero[1] && c1[7] == 1 {
                    FastKernel::TexShadeXluZ { mode: 2, has_z }
                } else if !ctx.alpha_mul_zero[1]
                    && c1[4] == 1
                    && c1[5] == 7
                    && matches!(c1[6], 3 | 5)
                    && c1[7] == 7
                {
                    FastKernel::TexShadeXluZ { mode: 3, has_z }
                } else {
                    FastKernel::None
                }
            } else {
                FastKernel::None
            }
        } else if no_noise
            && tex0_only
            && ctx.multi_cycle
            && !ctx.alpha_test
            && ctx.force_blend
            && (!ctx.z_compare || ctx.z_mode == 0 || ctx.z_mode == 2)
            && m0 == [0, 3, 0, 2]
            && m1 == [0, 0, 1, 0]
            && c0 == [1, 3, 5, 3, 1, 7, 4, 7]
            && c1 == [0, 15, 4, 7, 0, 7, 5, 7]
        {
            FastKernel::Banjo2c
        } else if no_noise
            && !ctx.need_st
            && ctx.multi_cycle
            && !ctx.need_z
            && !ctx.z_compare
            && !ctx.z_update
            && !ctx.alpha_test
            && ctx.need_shade
            && write_full_cvg
            && m0 == [0, 3, 0, 2]
            && ((ctx.force_blend && m1 == [0, 3, 0, 2]) || (!ctx.force_blend && m1[0] == 0))
            && c0[0] == 6
            && c0[1] == 3
            && c0[2] == 5
            && c0[3] == 3
            && c1[0] == 0
            && c1[1] >= 8
            && c1[2] == 4
            && c1[3] == 7
        {
            FastKernel::Banjo2cSky
        } else if no_noise
            && tex0_only
            && !ctx.multi_cycle
            && !ctx.need_z
            && !ctx.z_compare
            && !ctx.z_update
            && write_full_cvg
            && ((ctx.force_blend && m0 == [0, 3, 0, 2]) || (!ctx.force_blend && m0[0] == 0))
        {
            let mul_const = if ctx.rgb_mul_zero[1] && c1[3] == 1 {
                Some(0)
            } else if !ctx.rgb_mul_zero[1]
                && matches!(c1[0], 3 | 5)
                && c1[1] >= 8
                && c1[2] == 1
                && c1[3] == 7
            {
                Some(1)
            } else if !ctx.rgb_mul_zero[1]
                && c1[0] == 1
                && c1[1] >= 8
                && matches!(c1[2], 3 | 5)
                && c1[3] == 7
            {
                Some(2)
            } else {
                None
            };
            let alpha_mode = if !ctx.alpha_test || ctx.alpha_cvg_select {
                Some(0)
            } else if ctx.alpha_mul_zero[1] && c1[7] == 1 {
                Some(1)
            } else if !ctx.alpha_mul_zero[1]
                && c1[5] == 7
                && c1[7] == 7
                && ((c1[4] == 1 && matches!(c1[6], 3 | 5)) || (matches!(c1[4], 3 | 5) && c1[6] == 1))
            {
                Some(2)
            } else {
                None
            };
            match (mul_const, alpha_mode) {
                (Some(mul_const), Some(alpha_mode)) => FastKernel::TexNoZ { mul_const, alpha_mode },
                _ => {
                    if ctx.need_shade
                        && (!ctx.alpha_test || ctx.alpha_cvg_select)
                        && !ctx.rgb_mul_zero[1]
                        && c1[0] == 4
                        && matches!(c1[1], 3 | 5)
                        && c1[2] == 1
                        && c1[3] == c1[1]
                    {
                        FastKernel::SkyLerpNoZ
                    } else {
                        FastKernel::None
                    }
                }
            }
        } else if no_noise
            && !ctx.need_st
            && !ctx.multi_cycle
            && !ctx.need_z
            && !ctx.z_compare
            && !ctx.z_update
            && !ctx.alpha_test
            && ctx.need_shade
            && ctx.rgb_mul_zero[1]
            && c1[3] == 4
        {
            if write_full_cvg && ((ctx.force_blend && m0 == [0, 3, 0, 2]) || (!ctx.force_blend && m0[0] == 0)) {
                FastKernel::ShadeNoZ { xlu: false }
            } else if ctx.force_blend && m0 == [0, 0, 1, 0] && ctx.alpha_mul_zero[1] && c1[7] == 4 {
                FastKernel::ShadeNoZ { xlu: true }
            } else {
                FastKernel::None
            }
        } else if tex0_only
            && !ctx.multi_cycle
            && !ctx.need_z
            && !ctx.z_compare
            && !ctx.z_update
            && !ctx.need_shade
            && ctx.force_blend
            && m0 == [0, 0, 1, 0]
            && (no_noise || (!ctx.alpha_test_dither && c1[0] != 7))
        {
            let rgb_mode = if !ctx.rgb_mul_zero[1]
                && c1[1] >= 8
                && c1[3] == 7
                && ((c1[0] == 1 && matches!(c1[2], 3 | 5)) || (matches!(c1[0], 3 | 5) && c1[2] == 1))
            {
                Some(0u8)
            } else if ctx.rgb_mul_zero[1] && c1[3] == 1 {
                Some(1u8)
            } else if ctx.rgb_mul_zero[1] && matches!(c1[3], 3 | 5) {
                Some(2u8)
            } else if !ctx.rgb_mul_zero[1]
                && matches!(c1[0], 3 | 5)
                && matches!(c1[1], 3 | 5)
                && c1[2] == 1
                && c1[3] == c1[1]
            {
                Some(3u8)
            } else {
                None
            };
            let a_mode = if ctx.alpha_mul_zero[1] && matches!(c1[7], 3 | 5) {
                Some(0u8)
            } else if !ctx.alpha_mul_zero[1]
                && c1[5] == 7
                && c1[7] == 7
                && ((c1[4] == 1 && matches!(c1[6], 3 | 5)) || (matches!(c1[4], 3 | 5) && c1[6] == 1))
            {
                Some(1u8)
            } else if ctx.alpha_mul_zero[1] && c1[7] == 1 {
                Some(2u8)
            } else {
                None
            };
            match (rgb_mode, a_mode) {
                (Some(rm), Some(am)) => FastKernel::TexXluNoZ { mode: rm | (am << 2) },
                _ => FastKernel::None,
            }
        } else if no_noise
            && tex01_ok
            && ctx.multi_cycle
            && !ctx.need_z
            && !ctx.z_compare
            && !ctx.z_update
            && !ctx.need_shade
            && ctx.force_blend
            && m0 == [0, 3, 0, 2]
        {
            if !ctx.alpha_test
                && write_full_cvg
                && m1 == [0, 3, 0, 2]
                && c0[0] == 2
                && c0[1] == 1
                && matches!(c0[2], 3 | 5 | 10 | 12 | 14)
                && c0[3] == 1
            {
                if ctx.rgb_mul_zero[1] && c1[3] == 0 {
                    FastKernel::Tex2NoZ { mode: 0 }
                } else if !ctx.rgb_mul_zero[1]
                    && matches!(c1[0], 3 | 5)
                    && matches!(c1[1], 3 | 5)
                    && c1[2] == 0
                    && c1[3] == c1[1]
                {
                    FastKernel::Tex2NoZ { mode: 1 }
                } else {
                    FastKernel::None
                }
            } else if m1 == [0, 0, 1, 0]
                && c0[0] == 2
                && matches!(c0[1], 3 | 5)
                && matches!(c0[2], 3 | 5 | 10 | 12 | 14)
                && c0[3] == 1
                && !ctx.rgb_mul_zero[1]
                && matches!(c1[0], 3 | 5)
                && matches!(c1[1], 3 | 5)
                && c1[2] == 0
                && c1[3] == c1[1]
                && !ctx.alpha_mul_zero[1]
                && c1[4] == 0
                && c1[5] == 7
                && matches!(c1[6], 3 | 5)
                && c1[7] == 7
            {
                if !ctx.alpha_mul_zero[0] && c0[4] == 2 && c0[5] == 6 && c0[6] == 6 && c0[7] == 1 {
                    FastKernel::Tex2NoZ { mode: 2 }
                } else if ctx.alpha_mul_zero[0] && c0[7] == 1 {
                    FastKernel::Tex2NoZ { mode: 3 }
                } else {
                    FastKernel::None
                }
            } else if m1 == [0, 0, 1, 0]
                && ctx.rgb_mul_zero[0]
                && matches!(c0[3], 3 | 5)
                && !ctx.alpha_mul_zero[0]
                && c0[4] == 2
                && c0[5] == 1
                && matches!(c0[6], 3 | 5 | 6)
                && c0[7] == 1
                && ctx.rgb_mul_zero[1]
                && c1[3] == 0
                && ctx.alpha_mul_zero[1]
                && c1[7] == 0
            {
                FastKernel::Tex2NoZ { mode: 4 }
            } else {
                FastKernel::None
            }
        } else if (ctx.dither >> 2) != 2
            && !ctx.need_st
            && ctx.multi_cycle
            && ctx.z_compare
            && ctx.z_update
            && (ctx.z_mode == 0 || ctx.z_mode == 2)
            && !ctx.force_blend
            && !ctx.alpha_test
            && write_full_cvg
            && m1[0] == 0
            && ctx.need_shade
            && ctx.rgb_mul_zero[0]
            && c0[3] == 4
            && ctx.rgb_mul_zero[1]
            && c1[3] == 0
            && (m0 == [3, 2, 0, 0] || m0 == [3, 1, 0, 0])
        {
            FastKernel::ShadeFog2cZ {
                fog_mode: if m0[1] == 1 { 1 } else { 0 },
            }
        } else if no_noise
            && !ctx.need_st
            && ctx.multi_cycle
            && !ctx.need_z
            && !ctx.z_compare
            && !ctx.z_update
            && !ctx.alpha_test
            && write_full_cvg
            && ctx.need_shade
            && m0 == [3, 2, 0, 0]
            && ((ctx.force_blend && m1 == [0, 3, 0, 2]) || (!ctx.force_blend && m1[0] == 0))
            && !ctx.rgb_mul_zero[0]
            && matches!(c0[0], 3 | 5)
            && c0[1] == 4
            && matches!(c0[2], 3 | 5 | 10 | 12 | 14)
            && c0[3] == 4
            && !ctx.rgb_mul_zero[1]
            && c1[0] == 0
            && c1[1] >= 8
            && matches!(c1[2], 3 | 5 | 10 | 12 | 14)
            && c1[3] == 7
        {
            FastKernel::DkrSky2cNoZ
        } else if no_noise
            && tex0_only
            && ctx.multi_cycle
            && ctx.z_compare
            && !ctx.z_update
            && (ctx.z_mode == 0 || ctx.z_mode == 2 || ctx.z_mode == 3)
            && ctx.force_blend
            && ctx.image_read
            && !ctx.alpha_test
            && m0 == [3, 2, 0, 0]
            && m1 == [0, 0, 1, 0]
            && !ctx.rgb_mul_zero[0]
            && c0[0] == 1
            && c0[1] >= 8
            && c0[2] == 4
            && c0[3] == 7
            && ctx.alpha_mul_zero[0]
            && c0[7] == 1
            && !ctx.rgb_mul_zero[1]
            && matches!(c1[0], 3 | 5)
            && c1[1] == 0
            && matches!(c1[2], 3 | 5 | 10 | 12 | 14)
            && c1[3] == 0
            && !ctx.alpha_mul_zero[1]
            && c1[4] == 0
            && c1[5] == 7
            && matches!(c1[6], 3 | 5)
            && c1[7] == 7
        {
            FastKernel::DkrFog2cXluZ { decal: ctx.z_mode == 3 }
        } else {
            FastKernel::None
        }
    }
    let tile_key = (setup.tile & 7) as u8;
    let cache_fresh = (s.scratch.cache_flags & 1) != 0 && s.scratch.ctx_cache.is_some();
    if !cache_fresh {
        rebuild_ctx_cache(s, fb.fmt);
    }

    let use_prim_depth = (s.other_modes >> 2) & 1 != 0;
    {
        let tiles_valid = &mut s.scratch.tiles_valid;
        let tlut_valid = &mut s.scratch.tlut_valid;
        let cache_flags = &mut s.scratch.cache_flags;
        let cache = s.scratch.ctx_cache.as_mut().unwrap();
        let ctx_m = &mut cache.ctx;
        // Lazily decode only the dirty tiles this primitive can actually sample.
        if !ctx_m.fill {
            if ctx_m.copy {
                let ti = tile_key as usize;
                if (*tiles_valid & (1u8 << ti)) == 0 {
                    ctx_m.tiles[ti] = Tile::new(s.tiles[ti], s.tile_sizes[ti]);
                    *tiles_valid |= 1u8 << ti;
                }
            } else if ctx_m.uses_lod {
                let mut dirty_mask = !*tiles_valid;
                if dirty_mask != 0 {
                    while dirty_mask != 0 {
                        let i = dirty_mask.trailing_zeros() as usize;
                        ctx_m.tiles[i] = Tile::new(s.tiles[i], s.tile_sizes[i]);
                        dirty_mask &= dirty_mask - 1;
                    }
                    *tiles_valid = 0xff;
                }
            } else if ctx_m.uses_texel0 || ctx_m.uses_texel1 || ctx_m.uses_pipelined_texel1 {
                let t0 = tile_key as usize;
                if (ctx_m.uses_texel0 || ctx_m.uses_pipelined_texel1) && (*tiles_valid & (1u8 << t0)) == 0 {
                    ctx_m.tiles[t0] = Tile::new(s.tiles[t0], s.tile_sizes[t0]);
                    *tiles_valid |= 1u8 << t0;
                }
                if ctx_m.uses_texel1 {
                    let t1 = (t0 + 1) & 7;
                    if (*tiles_valid & (1u8 << t1)) == 0 {
                        ctx_m.tiles[t1] = Tile::new(s.tiles[t1], s.tile_sizes[t1]);
                        *tiles_valid |= 1u8 << t1;
                    }
                }
            }
            if !ctx_m.copy && ctx_m.tlut && !ctx_m.tlut_type && !*tlut_valid {
                texture::refresh_tlut_rgba16(
                    &s.tmem,
                    &mut ctx_m.tlut_rgba16,
                    &mut ctx_m.tlut_pal_uniform,
                );
                *tlut_valid = true;
            }
            if ctx_m.need_z {
                if use_prim_depth {
                    attr.stzw[2] = ((s.prim_depth >> 16) & 0x7fff) as i32 * 65536;
                    attr.dstzw_dx[2] = 0;
                    attr.dstzw_de[2] = 0;
                    attr.dstzw_dy[2] = 0;
                } else {
                    let dzdx = attr.dstzw_dx[2] >> 16;
                    let dzdy = attr.dstzw_dy[2] >> 16;
                    let a = if dzdx < 0 { !dzdx & 0x7fff } else { dzdx };
                    let b = if dzdy < 0 { !dzdy & 0x7fff } else { dzdy };
                    let dz = normalize_dzpix(a + b);
                    ctx_m.dz = dz;
                    ctx_m.dz_compressed = dz_compress_bits(dz);
                }
            }
        }
        if (*cache_flags & 2) == 0
            || cache.cached_tile != tile_key
            || cache.cached_ram_len != ram.len()
            || cfg!(test)
        {
            cache.fast_kernel =
                classify_fast_kernel(ctx_m, &fb, &setup, ctx_m.blend_modes[0], ctx_m.blend_modes[1]);
            cache.cached_tile = tile_key;
            cache.cached_ram_len = ram.len();
            *cache_flags |= 2;
        }
    }
    let cache = s.scratch.ctx_cache.as_ref().unwrap();
    let ctx = &cache.ctx;
    let m0 = ctx.blend_modes[0];
    let need_mem_color = cache.need_mem_color;
    let read_color_for_z = cache.read_color_for_z;
    let fast_kernel = cache.fast_kernel;

    let flip = setup.flags & FLIP != 0;
    let mut px = Px::default();
    let tmem = &*s.tmem;
    let hidden = &mut s.hidden;
    let dirty_c_strips = &mut s.scratch.dirty_c_strips;
    let dirty_z_strips = &mut s.scratch.dirty_z_strips;
    let mut cur_span = span(&setup, &attr, &sc, first_band_y);
    let mut next_span = if ctx.uses_pipelined_texel1 {
        Some(span(&setup, &attr, &sc, first_band_y + 1))
    } else {
        None
    };

    let flat_interior = if !generic_fill()
        && !ctx.fill
        && !ctx.copy
        && fb.fmt == pixel::FMT_RGBA5551
        && !fb.alias
        && !ctx.need_st
        && !ctx.need_shade
        && !ctx.need_z
        && !ctx.z_compare
        && !ctx.z_update
        && !ctx.need_noise
    {
        compute_flat_interior(ctx, tmem, &setup, &attr, prim_index, m0, need_mem_color)
    } else {
        FlatInterior::None
    };

    // When `!ctx.aa`, only pixels with subpixel 0 covered (`cov & 1 != 0`) are drawn, so
    // `cov.trailing_zeros() == 0` (xoff = yoff = 0) for every drawn pixel. When coverage count
    // also cannot affect combiner, depth test, or coverage writeback, every covered pixel on
    // the scanline is bit-identical to an interior pixel (`cov = 0xff, cvg_count = 8`).
    let no_aa_full_cov = !generic_fill()
        && !ctx.aa
        && !ctx.alpha_cvg_select
        && !ctx.cvg_times_alpha
        && !ctx.color_on_cvg
        && (!ctx.z_compare || ctx.z_mode == 2 || (ctx.z_mode == 0 && !ctx.image_read))
        && (matches!(ctx.cvg_mode, 2 | 3) || (ctx.cvg_mode == 0 && ctx.force_blend && !ctx.image_read));
    let aa_edge_ok = (!ctx.z_compare || ctx.early_z)
        && ((ctx.image_read && ctx.cvg_mode == 0)
            || (!ctx.image_read && ctx.cvg_mode == 2 && (!ctx.z_compare || ctx.z_mode == 0 || ctx.z_mode == 2)))
        && ctx.alpha_cvg_select
        && !ctx.cvg_times_alpha
        && !ctx.color_on_cvg
        && !ctx.alpha_test
        && !ctx.force_blend
        && {
            let m_fin = if ctx.multi_cycle { ctx.blend_modes[1] } else { ctx.blend_modes[0] };
            m_fin[0] == 0 && m_fin[1] == 0 && m_fin[2] == 1 && m_fin[3] <= 1
        }
        && matches!(
            fast_kernel,
            FastKernel::TrilinearFogZ { .. }
                | FastKernel::ShadeFog2cZ { .. }
                | FastKernel::DkrFog2c { .. }
                | FastKernel::TexShadeZ { alpha_mode: 0, .. }
                | FastKernel::ZeldaTex2FogZ
        );

    let mut y = first_band_y;
    while y <= last_line {
        let sp = cur_span;
        let next = next_span.filter(|n| n.valid);
        let next_y = if band_workers > 1 && (y & 7) == 7 {
            y + ((band_workers - 1) << 3) as i32 + 1
        } else {
            y + 1
        };
        if next_y <= last_line {
            if let Some(ns) = next_span {
                if next_y == y + 1 {
                    cur_span = ns;
                } else {
                    cur_span = span(&setup, &attr, &sc, next_y);
                }
                next_span = Some(span(&setup, &attr, &sc, next_y + 1));
            } else {
                cur_span = span(&setup, &attr, &sc, next_y);
            }
        }
        let cur_y = y;
        y = next_y;
        if !sp.valid {
            continue;
        }
        let x0 = sp.start_x.max(0);
        let x1 = sp.end_x.min(fb.width as i32 - 1);
        if x1 < x0 {
            continue;
        }
        if band_workers > 1 {
            let bit = 1u64 << ((cur_y as u32 >> 3).min(63));
            *dirty_c_strips |= bit;
            if ctx.z_update {
                *dirty_z_strips |= bit;
            }
        }
        let y = cur_y;
        if ctx.fill && !generic_fill() {
            // Fill mode overwrites the whole colour and leaves depth alone (including when
            // `fb.alias` is true, e.g. Z-buffer clears). `fast_fill_matches_general` checks it.
            if pixel::fill_row(&fb, hidden, ram, x0 as u32, x1 as u32, y as u32, ctx.fill_color, dirty) {
                continue;
            }
            if !fb.alias {
                for x in x0..=x1 {
                    px.fill_at(&fb, hidden, ram, x as u32, y as u32, ctx.fill_color, dirty);
                }
                continue;
            }
        }
        if ctx.fill {
            for x in x0..=x1 {
                px.load(&fb, hidden, ram, x as u32, y as u32);
                px.fill_color(&fb, ctx.fill_color);
                px.store(&fb, hidden, ram, dirty);
            }
            continue;
        }
        if ctx.copy {
            let tile = &ctx.tiles[(setup.tile & 7) as usize];
            if !generic_fill() && fb.fmt == pixel::FMT_RGBA5551 && !fb.alias && !ctx.perspective {
                let c_row = fb.addr_index.wrapping_add(fb.width * y as u32) as usize;
                let row_end = c_row.saturating_add(x1 as usize + 1).saturating_mul(2);
                if row_end <= ram.len() {
                    let ds = attr.dstzw_dx[0] & !0x1f;
                    let dt = attr.dstzw_dx[1] & !0x1f;
                    let mut cx = x0;
                    while cx <= x1 {
                        let ci0 = c_row + cx as usize;
                        let c_page = ci0 / HPAGE;
                        let cho0 = ci0 & (HPAGE - 1);
                        let len = ((x1 - cx + 1) as usize).min(HPAGE - cho0);
                        let c_start = ci0 * 2;
                        let hid_c = hidden.page_mut(c_page);
                        let (first_hit, last_hit) = texture::copy_rgba5551_chunk(
                            tile,
                            tmem,
                            sp.stzw[0],
                            sp.stzw[1],
                            ds,
                            dt,
                            sp.start_x,
                            sp.end_x,
                            flip,
                            ctx.tlut,
                            ctx.alpha_test,
                            cx,
                            len,
                            &mut ram[c_start..c_start + len * 2],
                            &mut hid_c[cho0..cho0 + len],
                        );
                        if last_hit > 0 {
                            dirty.mark(c_start + first_hit, last_hit - first_hit);
                        }
                        cx += len as i32;
                    }
                    continue;
                }
            }
            for x in x0..=x1 {
                let (st, s_offset) = interpolate_st_copy(&sp, &attr.dstzw_dx, x, ctx.perspective, flip, &fb);
                let texel = texture::sample_texture_copy(tile, tmem, st, s_offset, ctx.tlut, fb.size);
                if ctx.alpha_test && fb.size == 2 && texel & 1 == 0 {
                    continue;
                }
                if fb.alias || fb.fmt == pixel::FMT_I4 {
                    px.load(&fb, hidden, ram, x as u32, y as u32);
                } else {
                    px.set_cindex(&fb, x as u32, y as u32);
                    px.clear_depth_dirty();
                }
                px.copy_pipeline(&fb, texel as u32);
                px.store(&fb, hidden, ram, dirty);
            }
            continue;
        }

        let (x0, x1) = if !ctx.aa {
            let cov0_x0 = ((u32::from(sp.xleft[0]) + 7) >> 3) as i32;
            let cov0_x1 = if sp.xright[0] > 0 { ((u32::from(sp.xright[0]) - 1) >> 3) as i32 } else { -1 };
            let nx0 = x0.max(cov0_x0);
            let nx1 = x1.min(cov0_x1);
            if nx1 < nx0 {
                continue;
            }
            (nx0, nx1)
        } else {
            (x0, x1)
        };

        let dith_row = if ctx.need_dither_coeff {
            pixel::dither_row(y >> ctx.interlace as i32, (ctx.dither >> 2) as i32, (ctx.dither & 3) as i32)
        } else {
            ([0; 4], [0; 4])
        };

        // Precompute interior span bounds where coverage is guaranteed 0xFF (cvg_count=8, xoff=0, yoff=0),
        // or (under `no_aa_full_cov`) the entire subpixel-0-covered span `x0..=x1`.
        let (inner_x0, inner_x1) = if no_aa_full_cov {
            (x0, x1)
        } else {
            let max_left = sp.xleft[0].max(sp.xleft[1]).max(sp.xleft[2]).max(sp.xleft[3]);
            let min_right = sp.xright[0].min(sp.xright[1]).min(sp.xright[2]).min(sp.xright[3]);
            (
                ((u32::from(max_left) + 7) >> 3) as i32,
                if min_right > 6 { ((u32::from(min_right) - 7) >> 3) as i32 } else { -1 },
            )
        };

        // Fast direct scanline path for non-wrapping, non-aliasing RGBA5551 (99%+ of N64 frames):
        // resolves Hidden pages once per chunk instead of per-pixel Arc::make_mut/Vec lookups,
        // skips fb.wrap/fb.fmt dispatch, and batches dirty.mark per chunk.
        if fb.fmt == pixel::FMT_RGBA5551 && !fb.alias {
            let c_row = fb.addr_index.wrapping_add(fb.width * y as u32) as usize;
            let d_row = fb.depth_index.wrapping_add(fb.width * y as u32) as usize;
            let c_end_byte = (c_row + x1 as usize + 1) * 2;
            let d_end_byte = (d_row + x1 as usize + 1) * 2;
            if c_end_byte <= ram.len() && (!ctx.need_z || d_end_byte <= ram.len()) {
                // Fast flat-color interior path for 1-cycle / 2-cycle rectangles AND triangles
                // (applies to the interior range `ix0..=ix1` and falls back only for 1-2 edge pixels).
                let flat_ix0 = x0.max(inner_x0);
                let flat_ix1 = x1.min(inner_x1);
                if !matches!(flat_interior, FlatInterior::None) && flat_ix0 <= flat_ix1 {
                    draw_flat_interior_span(
                        &flat_interior,
                        ctx,
                        hidden,
                        ram,
                        dirty,
                        y,
                        c_row,
                        flat_ix0,
                        flat_ix1,
                        read_color_for_z,
                    );
                    for (ex0, ex1) in [(x0, flat_ix0 - 1), (flat_ix1 + 1, x1)] {
                        let mut ecx = ex0;
                        while ecx <= ex1 {
                            let ci0 = c_row + ecx as usize;
                            let c_page = ci0 / HPAGE;
                            let c_rem = HPAGE - (ci0 & (HPAGE - 1));
                            let len = (ex1 - ecx + 1).min(c_rem as i32);
                            let ecx_end = ecx + len - 1;
                            if !draw_rgba5551_chunk(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp, next.as_ref(),
                                y, prim_index, ecx, ecx_end, inner_x0, inner_x1, c_row, d_row, c_page, 0,
                                need_mem_color, read_color_for_z, &dith_row, scratch,
                            ) {
                                draw_span_generic(
                                    &ctx, &fb, tmem, hidden, ram, dirty, &mut px, &setup, &attr, &sp, next.as_ref(),
                                    y, prim_index, ecx, ecx_end, inner_x0, inner_x1, need_mem_color, read_color_for_z,
                                );
                            }
                            ecx = ecx_end + 1;
                        }
                    }
                    continue;
                }
                let mut cx = x0;
                while cx <= x1 {
                    let ci0 = c_row + cx as usize;
                    let di0 = d_row + cx as usize;
                    let c_page = ci0 / HPAGE;
                    let d_page = di0 / HPAGE;
                    let c_rem = HPAGE - (ci0 & (HPAGE - 1));
                    let d_rem = HPAGE - (di0 & (HPAGE - 1));
                    let len = (x1 - cx + 1)
                        .min(c_rem as i32)
                        .min(if ctx.need_z { d_rem as i32 } else { i32::MAX });
                    let cx_end = cx + len - 1;
                    let ix0 = cx.max(inner_x0);
                    let ix1 = cx_end.min(inner_x1);
                    if fast_kernel != FastKernel::None && ix0 <= ix1 {
                        if cx < ix0 {
                            let ok = if aa_edge_ok {
                                draw_fast_aa_opaque_edge(
                                    &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                    y, prim_index, cx, ix0 - 1, c_row, d_row, c_page, d_page,
                                    fast_kernel, &dith_row, scratch,
                                )
                            } else {
                                draw_rgba5551_chunk(
                                    &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp, next.as_ref(),
                                    y, prim_index, cx, ix0 - 1, inner_x0, inner_x1, c_row, d_row, c_page, d_page,
                                    need_mem_color, read_color_for_z, &dith_row, scratch,
                                )
                            };
                            if !ok {
                                draw_span_generic(
                                    &ctx, &fb, tmem, hidden, ram, dirty, &mut px, &setup, &attr, &sp, next.as_ref(),
                                    y, prim_index, cx, ix0 - 1, inner_x0, inner_x1, need_mem_color, read_color_for_z,
                                );
                            }
                        }
                        let ran_kernel = match fast_kernel {
                            FastKernel::TexShadeZ { alpha_mode, has_z } => draw_fast_1c_tex_shade_z(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, alpha_mode, has_z, &dith_row, scratch,
                            ),
                            FastKernel::ShadeZ => draw_fast_1c_shade_z(
                                &ctx, hidden, ram, dirty, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, &dith_row.0, scratch,
                            ),
                            FastKernel::ShadeNoZ { xlu } => draw_fast_1c_shade_noz(
                                &ctx, hidden, ram, dirty, &attr, &sp,
                                ix0, ix1, c_row, c_page, xlu, &dith_row,
                            ),
                            FastKernel::TexShadeXluZ { mode, has_z } => draw_fast_1c_tex_shade_xlu(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, mode, has_z, &dith_row, scratch,
                            ),
                            FastKernel::Banjo2c => draw_fast_2c_banjo(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, &dith_row, scratch,
                            ),
                            FastKernel::Banjo2cSky => draw_fast_2c_banjo_sky(
                                &ctx, hidden, ram, dirty, &attr, &sp,
                                ix0, ix1, c_row, &dith_row.0,
                            ),
                            FastKernel::DkrFog2c { mode, has_z } => draw_fast_2c_dkr_fog(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, mode, has_z, &dith_row, scratch,
                            ),
                            FastKernel::ZeldaTex2FogZ => draw_fast_2c_zelda_tex2_fog_z(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, &dith_row, scratch,
                            ),
                            FastKernel::TexNoZ { mul_const, alpha_mode } => draw_fast_1c_tex_noz(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, c_page, mul_const, alpha_mode, &dith_row, scratch,
                            ),
                            FastKernel::TexXluNoZ { mode } => draw_fast_1c_tex_xlu_noz(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, y, prim_index, c_row, c_page, mode, &dith_row, scratch,
                            ),
                            FastKernel::Tex2NoZ { mode } => draw_fast_2c_tex2_noz(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, c_page, mode, &dith_row, scratch,
                            ),
                            FastKernel::TrilinearFogZ { fog_mode, has_z } => draw_fast_2c_trilinear_fog_z(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                y, prim_index, ix0, ix1, c_row, d_row, c_page, d_page,
                                fog_mode, has_z, &dith_row, scratch,
                            ),
                            FastKernel::TrilinearXluZ { fog_mode, decal, alpha_mul_shade } => draw_fast_2c_trilinear_xlu_z(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                y, prim_index, ix0, ix1, c_row, d_row, c_page, d_page,
                                fog_mode, decal, alpha_mul_shade, &dith_row, scratch,
                            ),
                            FastKernel::SkyLerpNoZ => draw_fast_1c_sky_lerp_noz(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, c_page, &dith_row.0, scratch,
                            ),
                            FastKernel::ShadeFog2cZ { fog_mode } => draw_fast_2c_shade_fog_z(
                                &ctx, hidden, ram, dirty, &attr, &sp,
                                y, prim_index, ix0, ix1, c_row, d_row, c_page, d_page, fog_mode, &dith_row,
                            ),
                            FastKernel::DkrSky2cNoZ => draw_fast_2c_dkr_sky_noz(
                                &ctx, hidden, ram, dirty, &attr, &sp,
                                ix0, ix1, c_row, &dith_row,
                            ),
                            FastKernel::DkrFog2cXluZ { decal } => draw_fast_2c_dkr_fog_xlu_z(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                ix0, ix1, c_row, d_row, c_page, d_page, decal, &dith_row, scratch,
                            ),
                            FastKernel::None => false,
                        };
                        if !ran_kernel
                            && !draw_rgba5551_chunk(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp, next.as_ref(),
                                y, prim_index, ix0, ix1, inner_x0, inner_x1, c_row, d_row, c_page, d_page,
                                need_mem_color, read_color_for_z, &dith_row, scratch,
                            )
                        {
                            draw_span_generic(
                                &ctx, &fb, tmem, hidden, ram, dirty, &mut px, &setup, &attr, &sp, next.as_ref(),
                                y, prim_index, ix0, ix1, inner_x0, inner_x1, need_mem_color, read_color_for_z,
                            );
                        }
                        if ix1 < cx_end {
                            let ok = if aa_edge_ok {
                                draw_fast_aa_opaque_edge(
                                    &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                    y, prim_index, ix1 + 1, cx_end, c_row, d_row, c_page, d_page,
                                    fast_kernel, &dith_row, scratch,
                                )
                            } else {
                                draw_rgba5551_chunk(
                                    &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp, next.as_ref(),
                                    y, prim_index, ix1 + 1, cx_end, inner_x0, inner_x1, c_row, d_row, c_page, d_page,
                                    need_mem_color, read_color_for_z, &dith_row, scratch,
                                )
                            };
                            if !ok {
                                draw_span_generic(
                                    &ctx, &fb, tmem, hidden, ram, dirty, &mut px, &setup, &attr, &sp, next.as_ref(),
                                    y, prim_index, ix1 + 1, cx_end, inner_x0, inner_x1, need_mem_color, read_color_for_z,
                                );
                            }
                        }
                    } else {
                        let ran_fast = if aa_edge_ok {
                            draw_fast_aa_opaque_edge(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp,
                                y, prim_index, cx, cx_end, c_row, d_row, c_page, d_page,
                                fast_kernel, &dith_row, scratch,
                            )
                        } else {
                            draw_rgba5551_chunk(
                                &ctx, tmem, hidden, ram, dirty, &setup, &attr, &sp, next.as_ref(),
                                y, prim_index, cx, cx_end, inner_x0, inner_x1, c_row, d_row, c_page, d_page,
                                need_mem_color, read_color_for_z, &dith_row, scratch,
                            )
                        };
                        if !ran_fast {
                            draw_span_generic(
                                &ctx, &fb, tmem, hidden, ram, dirty, &mut px, &setup, &attr, &sp, next.as_ref(),
                                y, prim_index, cx, cx_end, inner_x0, inner_x1, need_mem_color, read_color_for_z,
                            );
                        }
                    }
                    cx = cx_end + 1;
                }
                continue;
            }
        }

        draw_span_generic(
            &ctx, &fb, tmem, hidden, ram, dirty, &mut px, &setup, &attr, &sp, next.as_ref(),
            y, prim_index, x0, x1, inner_x0, inner_x1, need_mem_color, read_color_for_z,
        );
    }
    Ok(())
}

enum FlatInterior {
    None,
    Discard,
    Solid { w: u16, hid: u8 },
    Solid4x4 { w: [[u16; 4]; 4], hid: [[u8; 4]; 4] },
    BlendXlu4x4 { p_term: [[[i32; 3]; 4]; 4], b_mul: [[i32; 4]; 4], dith: [[i32; 4]; 4], save_cvg: bool },
    Blend { sh: Shaded },
}

#[cold]
#[inline(never)]
fn rebuild_ctx_cache(s: &mut RdpState, fb_fmt: u32) {
    let mut cache = s
        .scratch
        .ctx_cache
        .take()
        .unwrap_or_else(|| Box::new(CtxCache::new()));
    cache.ctx.rebuild_from(s);
    let ctx_r = &cache.ctx;
    let m0 = ctx_r.blend_modes[0];
    let m1 = ctx_r.blend_modes[1];
    let cycle_reads_mem = |m: [u8; 4], final_cyc: bool| -> bool {
        if !final_cyc || ctx_r.force_blend {
            if m[1] == 3 && m[3] == 2 {
                return m[2] == 1;
            }
            if m[0] == m[2] && m[3] == 0 {
                return m[0] == 1;
            }
        }
        if !final_cyc {
            m[0] == 1 || m[2] == 1
        } else {
            m[0] == 1 || (m[2] == 1 && (ctx_r.force_blend || ctx_r.aa || ctx_r.color_on_cvg))
        }
    };
    let uses_mem_rgb = if ctx_r.blend_multi {
        cycle_reads_mem(m0, false) || cycle_reads_mem(m1, true)
    } else {
        cycle_reads_mem(m0, true)
    };
    cache.need_mem_color = ctx_r.image_read || uses_mem_rgb || fb_fmt == pixel::FMT_I4;
    cache.read_color_for_z = ctx_r.image_read && fb_fmt != pixel::FMT_I4 && fb_fmt != pixel::FMT_I8;
    s.scratch.ctx_cache = Some(cache);
    s.scratch.cache_flags = 1;
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn compute_flat_interior(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    setup: &Setup,
    attr: &Attr,
    prim_index: u32,
    m0: [u8; 4],
    need_mem_color: bool,
) -> FlatInterior {
    let dummy_sp = Span::default();
    if !ctx.need_dither_coeff {
        match shade_pixel_with(
            ctx, tmem, setup, attr, &dummy_sp, None, 0, 0, prim_index, 0xff, 8, true, 0,
        ) {
            None => FlatInterior::Discard,
            Some(sh) => {
                if !need_mem_color {
                    let mut z_cov = if ctx.early_z { 8 } else { sh.coverage };
                    let d = pixel::run_depth_test(ctx, 0, 0, 0, &mut z_cov, 0xe0 >> 5);
                    if !(d.pass && (!ctx.aa || z_cov != 0)) {
                        FlatInterior::Discard
                    } else {
                        let (rgb, new_cvg) = pixel::blend_rgba5551(ctx, [0; 4], &sh, d, z_cov, 0xe0);
                        let cov_u = (new_cvg as u32) & 7;
                        let w = ((rgb[0] as u32 & 0xf8) << 8
                            | (rgb[1] as u32 & 0xf8) << 3
                            | (rgb[2] as u32 & 0xf8) >> 2
                            | (cov_u >> 2)) as u16;
                        FlatInterior::Solid { w, hid: (cov_u & 3) as u8 }
                    }
                } else {
                    FlatInterior::Blend { sh }
                }
            }
        }
    } else {
        let mut sh_grid: [[Option<Shaded>; 4]; 4] = [[None, None, None, None]; 4];
        let mut any_some = false;
        let mut all_some = true;
        for yd in 0..4i32 {
            let y_arg = yd << ctx.interlace as i32;
            for xd in 0..4i32 {
                let s_opt = shade_pixel_with(
                    ctx, tmem, setup, attr, &dummy_sp, None, xd, y_arg, prim_index, 0xff, 8, true, 0,
                );
                if s_opt.is_some() {
                    any_some = true;
                } else {
                    all_some = false;
                }
                sh_grid[yd as usize][xd as usize] = s_opt;
            }
        }
        if !any_some {
            FlatInterior::Discard
        } else if all_some {
            let xlu_1cyc = !ctx.blend_multi
                && ctx.force_blend
                && m0 == [0, 0, 1, 0]
                && !ctx.cvg_times_alpha;
            let save_cvg = ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);
            let all_alpha_ff = (0..4).all(|yd| {
                (0..4).all(|xd| sh_grid[yd][xd].unwrap().combined[3] == 0xff)
            });
            let opaque_xlu_solid = xlu_1cyc && all_alpha_ff && !save_cvg;
            if !need_mem_color || opaque_xlu_solid {
                let mut w_tab = [[0u16; 4]; 4];
                let mut hid_tab = [[0u8; 4]; 4];
                let mut all_pass = true;
                let mut any_pass = false;
                for yd in 0..4 {
                    for xd in 0..4 {
                        let sh = sh_grid[yd][xd].unwrap();
                        let mut z_cov = if ctx.early_z { 8 } else { sh.coverage };
                        let d = pixel::run_depth_test(ctx, 0, 0, 0, &mut z_cov, 0xe0 >> 5);
                        if d.pass && (!ctx.aa || z_cov != 0) {
                            any_pass = true;
                            let (rgb, new_cvg) = pixel::blend_rgba5551(ctx, [0; 4], &sh, d, z_cov, 0xe0);
                            let cov_u = (new_cvg as u32) & 7;
                            w_tab[yd][xd] = ((rgb[0] as u32 & 0xf8) << 8
                                | (rgb[1] as u32 & 0xf8) << 3
                                | (rgb[2] as u32 & 0xf8) >> 2
                                | (cov_u >> 2)) as u16;
                            hid_tab[yd][xd] = (cov_u & 3) as u8;
                        } else {
                            all_pass = false;
                        }
                    }
                }
                if !any_pass {
                    FlatInterior::Discard
                } else if all_pass {
                    FlatInterior::Solid4x4 { w: w_tab, hid: hid_tab }
                } else {
                    FlatInterior::None
                }
            } else if xlu_1cyc {
                let mut p_term = [[[0i32; 3]; 4]; 4];
                let mut b_mul = [[0i32; 4]; 4];
                let mut dith = [[0i32; 4]; 4];
                let mut all_zero_a0 = true;
                for yd in 0..4 {
                    for xd in 0..4 {
                        let sh = sh_grid[yd][xd].unwrap();
                        if sh.combined[3] == 0xff {
                            all_zero_a0 = false;
                            b_mul[yd][xd] = 0;
                            p_term[yd][xd] = [
                                sh.combined[0] << 5,
                                sh.combined[1] << 5,
                                sh.combined[2] << 5,
                            ];
                        } else {
                            let a0 = sh.combined[3] >> 3;
                            if a0 != 0 {
                                all_zero_a0 = false;
                            }
                            b_mul[yd][xd] = ((!sh.combined[3] & 0xff) >> 3) + 1;
                            p_term[yd][xd] = [sh.combined[0] * a0, sh.combined[1] * a0, sh.combined[2] * a0];
                        }
                        dith[yd][xd] = sh.dith;
                    }
                }
                if all_zero_a0 && save_cvg {
                    FlatInterior::Discard
                } else {
                    FlatInterior::BlendXlu4x4 {
                        p_term,
                        b_mul,
                        dith,
                        save_cvg,
                    }
                }
            } else {
                FlatInterior::None
            }
        } else {
            FlatInterior::None
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_flat_interior_span(
    flat_interior: &FlatInterior,
    ctx: &Ctx,
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    y: i32,
    c_row: usize,
    flat_ix0: i32,
    flat_ix1: i32,
    read_color_for_z: bool,
) {
    match *flat_interior {
        FlatInterior::Discard | FlatInterior::None => {}
        FlatInterior::Solid { w, hid } => {
            let first = c_row + flat_ix0 as usize;
            let count = (flat_ix1 - flat_ix0 + 1) as usize;
            let a0 = first * 2;
            let a1 = a0 + count * 2;
            let [hi, lo] = w.to_be_bytes();
            pixel::fill_u32_pattern(&mut ram[a0..a1], [hi, lo, hi, lo]);
            hidden.set_range(first, first + count, hid);
            dirty.mark(a0, a1 - a0);
        }
        FlatInterior::Solid4x4 { w, hid } => {
            let yr = ((y >> ctx.interlace as i32) & 3) as usize;
            let first = c_row + flat_ix0 as usize;
            let count = (flat_ix1 - flat_ix0 + 1) as usize;
            let a0 = first * 2;
            let a1 = a0 + count * 2;
            let r0 = (flat_ix0 & 3) as usize;
            let wr = [
                w[yr][r0],
                w[yr][(r0 + 1) & 3],
                w[yr][(r0 + 2) & 3],
                w[yr][(r0 + 3) & 3],
            ];
            let b0 = wr[0].to_be_bytes();
            let b1 = wr[1].to_be_bytes();
            let b2 = wr[2].to_be_bytes();
            let b3 = wr[3].to_be_bytes();
            let word8 = [b0[0], b0[1], b1[0], b1[1], b2[0], b2[1], b3[0], b3[1]];
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use std::arch::wasm32::*;
                let pat = u64x2_splat(u64::from_ne_bytes(word8));
                let (chunks32, rem32) = ram[a0..a1].as_chunks_mut::<32>();
                for c in chunks32 {
                    unsafe {
                        let p = c.as_mut_ptr();
                        v128_store(p.cast(), pat);
                        v128_store(p.add(16).cast(), pat);
                    }
                }
                let (chunks8, rem8) = rem32.as_chunks_mut::<8>();
                for c in chunks8 {
                    *c = word8;
                }
                for (idx, px_bytes) in rem8.chunks_exact_mut(2).enumerate() {
                    let pb = wr[idx].to_be_bytes();
                    px_bytes[0] = pb[0];
                    px_bytes[1] = pb[1];
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let (chunks8, rem8) = ram[a0..a1].as_chunks_mut::<8>();
                for c in chunks8 {
                    *c = word8;
                }
                for (idx, px_bytes) in rem8.chunks_exact_mut(2).enumerate() {
                    let pb = wr[idx].to_be_bytes();
                    px_bytes[0] = pb[0];
                    px_bytes[1] = pb[1];
                }
            }
            let hr = hid[yr];
            if hr[0] == hr[1] && hr[0] == hr[2] && hr[0] == hr[3] {
                hidden.set_range(first, first + count, hr[0]);
            } else {
                for i in 0..count {
                    hidden.set(first + i, hr[(r0 + i) & 3]);
                }
            }
            dirty.mark(a0, a1 - a0);
        }
        FlatInterior::BlendXlu4x4 { p_term, b_mul, dith, save_cvg } => {
            let yr = ((y >> ctx.interlace as i32) & 3) as usize;
            let prow = p_term[yr];
            let brow = b_mul[yr];
            let drow = dith[yr];
            let first = c_row + flat_ix0 as usize;
            let count = (flat_ix1 - flat_ix0 + 1) as usize;
            let a0 = first * 2;
            let a1 = a0 + count * 2;
            let c_buf = &mut ram[a0..a1];
            let r0 = (flat_ix0 & 3) as usize;
            let dither_en = ctx.dither_en;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use std::arch::wasm32::*;
                let v_p = [
                    i32x4(prow[0][0], prow[0][1], prow[0][2], 0),
                    i32x4(prow[1][0], prow[1][1], prow[1][2], 0),
                    i32x4(prow[2][0], prow[2][1], prow[2][2], 0),
                    i32x4(prow[3][0], prow[3][1], prow[3][2], 0),
                ];
                let m_ff = i32x4_splat(0xff);
                for i in 0..count {
                    let off = i * 2;
                    let col = (r0 + i) & 3;
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = i32x4(
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    );
                    let v_rgb = v128_and(
                        i32x4_shr(i32x4_add(v_p[col], i32x4_mul(v_mem, i32x4_splat(brow[col]))), 5),
                        m_ff,
                    );
                    let alpha_bit = if save_cvg { cw & 1 } else { 1 };
                    let w = simd_rgb::pack_5551_dith3(v_rgb, dither_en, drow[col], alpha_bit);
                    c_buf[off] = (w >> 8) as u8;
                    c_buf[off + 1] = w as u8;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for i in 0..count {
                let off = i * 2;
                let col = (r0 + i) & 3;
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let pt = prow[col];
                let bm = brow[col];
                let mut rgb = [
                    ((pt[0] + mr * bm) >> 5) & 0xff,
                    ((pt[1] + mg * bm) >> 5) & 0xff,
                    ((pt[2] + mb * bm) >> 5) & 0xff,
                ];
                if dither_en {
                    rgb = pixel::rgb_dither(rgb, drow[col]);
                }
                let alpha_bit = if save_cvg { cw & 1 } else { 1 };
                let w = (rgb[0] as u32 & 0xf8) << 8
                    | (rgb[1] as u32 & 0xf8) << 3
                    | (rgb[2] as u32 & 0xf8) >> 2
                    | alpha_bit;
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
            }
            if !save_cvg {
                hidden.set_range(first, first + count, 3);
            }
            dirty.mark(a0, a1 - a0);
        }
        FlatInterior::Blend { ref sh } => {
            let mut cx = flat_ix0;
            while cx <= flat_ix1 {
                let ci0 = c_row + cx as usize;
                let c_page = ci0 / HPAGE;
                let c_rem = HPAGE - (ci0 & (HPAGE - 1));
                let len = (flat_ix1 - cx + 1).min(c_rem as i32);
                let cx_end = cx + len - 1;
                let hid_c = hidden.page_mut(c_page);
                let mut c_min = usize::MAX;
                let mut c_max = 0usize;
                for x in cx..=cx_end {
                    let ci = c_row + x as usize;
                    let ca = ci * 2;
                    let cho = ci & (HPAGE - 1);
                    let cw = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                    let ch = u32::from(hid_c[cho]);
                    let mem_color = [
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        ((ch << 5 | (cw & 1) << 7) & 0xff) as i32,
                    ];
                    let mem_cvg = if read_color_for_z { mem_color[3] & 0xe0 } else { 0xe0 };
                    let mut z_cov = if ctx.early_z { 8 } else { sh.coverage };
                    let d = pixel::run_depth_test(ctx, 0, 0, 0, &mut z_cov, mem_cvg >> 5);
                    if !(d.pass && (!ctx.aa || z_cov != 0)) {
                        continue;
                    }
                    let (rgb, new_cvg) = pixel::blend_rgba5551(ctx, mem_color, sh, d, z_cov, mem_cvg);
                    let cov_u = (new_cvg as u32) & 7;
                    let w = (rgb[0] as u32 & 0xf8) << 8
                        | (rgb[1] as u32 & 0xf8) << 3
                        | (rgb[2] as u32 & 0xf8) >> 2
                        | (cov_u >> 2);
                    ram[ca] = (w >> 8) as u8;
                    ram[ca + 1] = w as u8;
                    hid_c[cho] = (cov_u & 3) as u8;
                    if ca < c_min {
                        c_min = ca;
                    }
                    c_max = ca + 2;
                }
                if c_max > 0 {
                    dirty.mark(c_min, c_max - c_min);
                }
                cx = cx_end + 1;
            }
        }
    }
}

/// Shared 64-pixel chunk Z-cull pass (standard or decal) with a 4-pixel cleared-Z fast path
/// (`cur_depth == 0x3fff` skips `z_decompress` for 4 pixels at once). Populates `hits_i[..n]`
/// and (when `need_z`) `hits_z[..n]`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn collect_z_pass(
    sp_z: i32,
    dz: i32,
    dx0: i32,
    base: usize,
    end: usize,
    need_z: bool,
    z_cmp: bool,
    decal: bool,
    ctx_dz: i32,
    d_buf: &[u8],
    hid_d_ref: &[u8; HPAGE],
    dho0: usize,
    scratch: &mut SpanScratch,
) -> usize {
    let chunk_len = end - base;
    if !z_cmp {
        if need_z {
            let mut z_acc = sp_z.wrapping_add(dz.wrapping_mul(dx0 + base as i32));
            for k in 0..chunk_len {
                scratch.hits_i[k] = (base + k) as u16;
                scratch.hits_z[k] = clamp_z(((z_acc >> 10) << 2) >> 5);
                z_acc = z_acc.wrapping_add(dz);
            }
        } else {
            for k in 0..chunk_len {
                scratch.hits_i[k] = (base + k) as u16;
            }
        }
        return chunk_len;
    }

    let mut z_acc = sp_z.wrapping_add(dz.wrapping_mul(dx0 + base as i32));
    let mut n = 0usize;
    if decal {
        for i in base..end {
            let z = clamp_z(((z_acc >> 10) << 2) >> 5);
            z_acc = z_acc.wrapping_add(dz);
            let off = i * 2;
            let dw = u32::from(d_buf[off]) << 8 | u32::from(d_buf[off + 1]);
            let cur_depth = (dw >> 2) as i32;
            let cur_dz = (u32::from(hid_d_ref[dho0 + i]) | ((dw & 3) << 2)) as i32;
            if pixel::decal_z_pass(ctx_dz, z, cur_depth, cur_dz) {
                scratch.hits_i[n] = i as u16;
                scratch.hits_z[n] = z;
                n += 1;
            }
        }
        return n;
    }

    let mut i = base;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_zero = i32x4_splat(0);
        let v_3fff = i32x4_splat(0x3fff);
        let v_7ff = i32x4_splat(0x7ff);
        let dz2 = dz.wrapping_mul(2);
        let dz3 = dz.wrapping_mul(3);
        let mut v_z_acc = i32x4(
            z_acc,
            z_acc.wrapping_add(dz),
            z_acc.wrapping_add(dz2),
            z_acc.wrapping_add(dz3),
        );
        let v_dz4 = i32x4_splat(dz.wrapping_mul(4));
        let mut v_idx = u16x8(
            i as u16,
            (i + 1) as u16,
            (i + 2) as u16,
            (i + 3) as u16,
            0,
            0,
            0,
            0,
        );
        let v_idx_step = u16x8_splat(4);
        let dp = d_buf.as_ptr();
        let hi_ptr = scratch.hits_i.as_mut_ptr();
        let hz_ptr = scratch.hits_z.as_mut_ptr();
        while i + 4 <= end {
            let z4 = simd_rgb::clamp_z4(v_z_acc);
            v_z_acc = i32x4_add(v_z_acc, v_dz4);
            // SAFETY: `i + 4 <= end <= d_buf.len() / 2` and `n + 4 <= 64`.
            unsafe {
                let raw = v128_load64_zero(dp.add(i * 2).cast());
                let w4 = i8x16_shuffle::<1, 0, 16, 16, 3, 2, 16, 16, 5, 4, 16, 16, 7, 6, 16, 16>(raw, v_zero);
                let d4 = u32x4_shr(w4, 2);
                let cleared = i32x4_eq(d4, v_3fff);
                if i32x4_all_true(cleared) {
                    v128_store(hz_ptr.add(n).cast(), z4);
                    v128_store64_lane::<0>(v_idx, hi_ptr.add(n).cast());
                    n += 4;
                } else {
                    let exp4 = u32x4_shr(d4, 11);
                    let e0 = i32x4_extract_lane::<0>(exp4);
                    if i32x4_all_true(i32x4_eq(exp4, i32x4_splat(e0))) {
                        let sh = (6 - e0).max(0) as u32;
                        let base_z = 0x40000 - (0x40000 >> e0);
                        let mem_z4 = i32x4_add(i32x4_shl(v128_and(d4, v_7ff), sh), i32x4_splat(base_z));
                        let mask = i32x4_bitmask(v128_or(cleared, i32x4_lt(z4, mem_z4)));
                        if mask == 0xf {
                            v128_store(hz_ptr.add(n).cast(), z4);
                            v128_store64_lane::<0>(v_idx, hi_ptr.add(n).cast());
                            n += 4;
                        } else if mask != 0 {
                            if (mask & 1) != 0 {
                                *hi_ptr.add(n) = i as u16;
                                *hz_ptr.add(n) = i32x4_extract_lane::<0>(z4);
                                n += 1;
                            }
                            if (mask & 2) != 0 {
                                *hi_ptr.add(n) = (i + 1) as u16;
                                *hz_ptr.add(n) = i32x4_extract_lane::<1>(z4);
                                n += 1;
                            }
                            if (mask & 4) != 0 {
                                *hi_ptr.add(n) = (i + 2) as u16;
                                *hz_ptr.add(n) = i32x4_extract_lane::<2>(z4);
                                n += 1;
                            }
                            if (mask & 8) != 0 {
                                *hi_ptr.add(n) = (i + 3) as u16;
                                *hz_ptr.add(n) = i32x4_extract_lane::<3>(z4);
                                n += 1;
                            }
                        }
                    } else {
                        let ds = [
                            i32x4_extract_lane::<0>(d4),
                            i32x4_extract_lane::<1>(d4),
                            i32x4_extract_lane::<2>(d4),
                            i32x4_extract_lane::<3>(d4),
                        ];
                        let zs = [
                            i32x4_extract_lane::<0>(z4),
                            i32x4_extract_lane::<1>(z4),
                            i32x4_extract_lane::<2>(z4),
                            i32x4_extract_lane::<3>(z4),
                        ];
                        for k in 0..4usize {
                            if ds[k] == 0x3fff || zs[k] < pixel::z_decompress(ds[k]) {
                                *hi_ptr.add(n) = (i + k) as u16;
                                *hz_ptr.add(n) = zs[k];
                                n += 1;
                            }
                        }
                    }
                }
            }
            v_idx = u16x8_add(v_idx, v_idx_step);
            i += 4;
        }
        z_acc = i32x4_extract_lane::<0>(v_z_acc);
    }
    // Fast 4-pixel batch on non-SIMD little-endian targets.
    #[cfg(all(target_endian = "little", not(all(target_arch = "wasm32", target_feature = "simd128"))))]
    while i + 4 <= end {
        let off = i * 2;
        let w64 = u64::from_ne_bytes(d_buf[off..off + 8].try_into().unwrap());
        if (w64 & 0xfcff_fcff_fcff_fcff) == 0xfcff_fcff_fcff_fcff {
            for k in 0..4usize {
                scratch.hits_i[n] = (i + k) as u16;
                scratch.hits_z[n] = clamp_z(((z_acc >> 10) << 2) >> 5);
                z_acc = z_acc.wrapping_add(dz);
                n += 1;
            }
        } else {
            let mut v = w64;
            for k in 0..4usize {
                let cur_depth = ((v as u16).swap_bytes() >> 2) as i32;
                v >>= 16;
                let z = clamp_z(((z_acc >> 10) << 2) >> 5);
                z_acc = z_acc.wrapping_add(dz);
                if cur_depth == 0x3fff || z < pixel::z_decompress(cur_depth) {
                    scratch.hits_i[n] = (i + k) as u16;
                    scratch.hits_z[n] = z;
                    n += 1;
                }
            }
        }
        i += 4;
    }
    while i < end {
        let z = clamp_z(((z_acc >> 10) << 2) >> 5);
        z_acc = z_acc.wrapping_add(dz);
        let off = i * 2;
        let cur_depth = ((u32::from(d_buf[off]) << 8 | u32::from(d_buf[off + 1])) >> 2) as i32;
        if cur_depth == 0x3fff || z < pixel::z_decompress(cur_depth) {
            scratch.hits_i[n] = i as u16;
            scratch.hits_z[n] = z;
            n += 1;
        }
        i += 1;
    }
    n
}

/// Shared 64-pixel chunk ST projection helper: projects `n` surviving pixels (`dx = dx_bias + hits_i[k]`)
/// into `scratch.sts[..n]` using incremental stepping for contiguous runs and Wasm SIMD128 for affine runs.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn project_st_hits(
    sp_stzw: [i32; 4],
    ds: i32,
    dt: i32,
    dw_step: i32,
    dx_bias: i32,
    n: usize,
    contiguous_base: Option<usize>,
    persp: bool,
    const_w: bool,
    row_rcp: Option<(i32, i32, i32)>,
    scratch: &mut SpanScratch,
) {
    if !persp {
        if let Some(base) = contiguous_base {
            let dx_base = dx_bias + base as i32;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use std::arch::wasm32::*;
                let s0 = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_base));
                let t0 = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_base));
                let mut v_st = i32x4(s0, t0, s0.wrapping_add(ds), t0.wrapping_add(dt));
                let v_step = i32x4(ds.wrapping_mul(2), dt.wrapping_mul(2), ds.wrapping_mul(2), dt.wrapping_mul(2));
                let mut k = 0usize;
                while k + 2 <= n {
                    let shifted = i32x4_shr(v_st, 16);
                    // SAFETY: `scratch.sts[k..k+2]` is 16 contiguous writable bytes.
                    unsafe { v128_store(scratch.sts.as_mut_ptr().add(k).cast(), shifted) };
                    v_st = i32x4_add(v_st, v_step);
                    k += 2;
                }
                if k < n {
                    let dx_last = dx_base + k as i32;
                    scratch.sts[k] = [
                        sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_last)) >> 16,
                        sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_last)) >> 16,
                    ];
                }
                return;
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let mut s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_base));
                let mut t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_base));
                for k in 0..n {
                    scratch.sts[k] = [s_acc >> 16, t_acc >> 16];
                    s_acc = s_acc.wrapping_add(ds);
                    t_acc = t_acc.wrapping_add(dt);
                }
                return;
            }
        }
        let mut prev_dx = i32::MIN;
        let mut s_acc = 0i32;
        let mut t_acc = 0i32;
        for k in 0..n {
            let dx = dx_bias + i32::from(scratch.hits_i[k]);
            if dx == prev_dx.wrapping_add(1) {
                s_acc = s_acc.wrapping_add(ds);
                t_acc = t_acc.wrapping_add(dt);
            } else {
                s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx));
                t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx));
            }
            prev_dx = dx;
            scratch.sts[k] = [s_acc >> 16, t_acc >> 16];
        }
    } else if const_w {
        if let Some((r, sh, tm)) = row_rcp {
            if let Some(base) = contiguous_base {
                let dx_base = dx_bias + base as i32;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    use std::arch::wasm32::*;
                    let s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_base));
                    let t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_base));
                    let mut v_st = i32x4(s_acc, t_acc, s_acc.wrapping_add(ds), t_acc.wrapping_add(dt));
                    let v_step = i32x4(ds.wrapping_mul(2), dt.wrapping_mul(2), ds.wrapping_mul(2), dt.wrapping_mul(2));
                    let v_rcp = i32x4_splat(r);
                    let v_tm = i32x4_splat(tm);
                    let v_zero = i32x4_splat(0);
                    let v_min = i32x4_splat(-0x10000);
                    let v_max = i32x4_splat(0xffff);
                    let mut k = 0usize;
                    while k + 2 <= n {
                        let st16 = i32x4_shr(v_st, 16);
                        let prod = i32x4_mul(st16, v_rcp);
                        let oob = v128_and(prod, v_tm);
                        let ok = v128_or(i32x4_eq(oob, v_zero), i32x4_eq(oob, v_tm));
                        if i32x4_all_true(ok) {
                            let res = if sh != 14 {
                                i32x4_shr(prod, (13 - sh) as u32)
                            } else {
                                i32x4_shl(prod, 1)
                            };
                            let clamped = i32x4_min(i32x4_max(res, v_min), v_max);
                            // SAFETY: `scratch.sts[k..k+2]` is 16 contiguous writable bytes.
                            unsafe { v128_store(scratch.sts.as_mut_ptr().add(k).cast(), clamped) };
                        } else {
                            let mut o = false;
                            scratch.sts[k] = texture::perspective_apply(
                                i32x4_extract_lane::<0>(st16),
                                i32x4_extract_lane::<1>(st16),
                                r, sh, tm, &mut o,
                            );
                            scratch.sts[k + 1] = texture::perspective_apply(
                                i32x4_extract_lane::<2>(st16),
                                i32x4_extract_lane::<3>(st16),
                                r, sh, tm, &mut o,
                            );
                        }
                        v_st = i32x4_add(v_st, v_step);
                        k += 2;
                    }
                    if k < n {
                        let dx_last = dx_base + k as i32;
                        let mut o = false;
                        scratch.sts[k] = texture::perspective_apply(
                            sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_last)) >> 16,
                            sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_last)) >> 16,
                            r, sh, tm, &mut o,
                        );
                    }
                    return;
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let mut s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_base));
                    let mut t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_base));
                    for k in 0..n {
                        let mut o = false;
                        scratch.sts[k] = texture::perspective_apply(s_acc >> 16, t_acc >> 16, r, sh, tm, &mut o);
                        s_acc = s_acc.wrapping_add(ds);
                        t_acc = t_acc.wrapping_add(dt);
                    }
                    return;
                }
            }
            let mut prev_dx = i32::MIN;
            let mut s_acc = 0i32;
            let mut t_acc = 0i32;
            for k in 0..n {
                let dx = dx_bias + i32::from(scratch.hits_i[k]);
                if dx == prev_dx.wrapping_add(1) {
                    s_acc = s_acc.wrapping_add(ds);
                    t_acc = t_acc.wrapping_add(dt);
                } else {
                    s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx));
                    t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx));
                }
                prev_dx = dx;
                let mut o = false;
                scratch.sts[k] = texture::perspective_apply(s_acc >> 16, t_acc >> 16, r, sh, tm, &mut o);
            }
        } else {
            scratch.sts[..n].fill([0x7fff, 0x7fff]);
        }
    } else {
        let mut prev_w = i32::MIN;
        let mut cached_rcp: Option<(i32, i32, i32)> = None;
        if let Some(base) = contiguous_base {
            let dx_base = dx_bias + base as i32;
            let mut s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx_base));
            let mut t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx_base));
            let mut w_acc = sp_stzw[3].wrapping_add(dw_step.wrapping_mul(dx_base));
            for k in 0..n {
                let w16 = w_acc >> 16;
                if w16 != prev_w {
                    prev_w = w16;
                    cached_rcp = texture::perspective_rcp(w16);
                }
                scratch.sts[k] = if let Some((r, sh, tm)) = cached_rcp {
                    let mut o = false;
                    texture::perspective_apply(s_acc >> 16, t_acc >> 16, r, sh, tm, &mut o)
                } else {
                    [0x7fff, 0x7fff]
                };
                s_acc = s_acc.wrapping_add(ds);
                t_acc = t_acc.wrapping_add(dt);
                w_acc = w_acc.wrapping_add(dw_step);
            }
            return;
        }
        let mut prev_dx = i32::MIN;
        let mut s_acc = 0i32;
        let mut t_acc = 0i32;
        let mut w_acc = 0i32;
        for k in 0..n {
            let dx = dx_bias + i32::from(scratch.hits_i[k]);
            if dx == prev_dx.wrapping_add(1) {
                s_acc = s_acc.wrapping_add(ds);
                t_acc = t_acc.wrapping_add(dt);
                w_acc = w_acc.wrapping_add(dw_step);
            } else {
                s_acc = sp_stzw[0].wrapping_add(ds.wrapping_mul(dx));
                t_acc = sp_stzw[1].wrapping_add(dt.wrapping_mul(dx));
                w_acc = sp_stzw[3].wrapping_add(dw_step.wrapping_mul(dx));
            }
            prev_dx = dx;
            let w16 = w_acc >> 16;
            if w16 != prev_w {
                prev_w = w16;
                cached_rcp = texture::perspective_rcp(w16);
            }
            scratch.sts[k] = if let Some((r, sh, tm)) = cached_rcp {
                let mut o = false;
                texture::perspective_apply(s_acc >> 16, t_acc >> 16, r, sh, tm, &mut o)
            } else {
                [0x7fff, 0x7fff]
            };
        }
    }
}

/// Shared 64-pixel chunk Phase 1 helper: Z-cull pass (with 4-pixel cleared-Z fast path) followed
/// by hoisted branch-free ST projection on only the surviving pixels.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn collect_st_z_chunk(
    sp_stzw: [i32; 4],
    ds: i32,
    dt: i32,
    dw_step: i32,
    dz: i32,
    dx0: i32,
    base: usize,
    end: usize,
    persp: bool,
    const_w: bool,
    row_rcp: Option<(i32, i32, i32)>,
    need_z: bool,
    z_cmp: bool,
    decal: bool,
    ctx_dz: i32,
    d_buf: &[u8],
    hid_d_ref: &[u8; HPAGE],
    dho0: usize,
    scratch: &mut SpanScratch,
) -> usize {
    let n = collect_z_pass(
        sp_stzw[2], dz, dx0, base, end, need_z, z_cmp, decal, ctx_dz, d_buf, hid_d_ref, dho0, scratch,
    );
    if n == 0 {
        return 0;
    }
    let contiguous_base = if n == end - base { Some(base) } else { None };
    project_st_hits(sp_stzw, ds, dt, dw_step, dx0, n, contiguous_base, persp, const_w, row_rcp, scratch);
    n
}

/// Shared perspective-cached LOD coordinate generator for trilinear kernels, AA edges, and
/// `draw_rgba5551_chunk`, eliminating 4 duplicated ~110-line LOD blocks.
struct LodStepper {
    stzw: [i32; 4],
    ds: i32,
    dt: i32,
    dw_step: i32,
    ds_dy: i32,
    dt_dy: i32,
    dw_dy: i32,
    base_tile: u32,
    max_level: u32,
    min_lod: i32,
    tex_lod: bool,
    sharpen: bool,
    detail: bool,
    persp: bool,
    const_w: bool,
    single_mip: bool,
    flip: bool,
    row_rcp: Option<(i32, i32, i32)>,
    row_dy_rcp: Option<(i32, i32, i32)>,
    cache_dx: i32,
    cache_st: [i32; 2],
    cache_ov: bool,
    cache_rcp: Option<(i32, i32, i32)>,
}

struct LodBatchMeta {
    first_t0: u8,
    first_t1: u8,
    uniform_t0: bool,
    uniform_t1: bool,
    all_same_tile: bool,
}

impl LodStepper {
    #[inline]
    fn new(ctx: &Ctx, setup: &Setup, attr: &Attr, sp: &Span, allow_sharpen: bool) -> Self {
        let ds = attr.dstzw_dx[0] & !0x1f;
        let dt = attr.dstzw_dx[1] & !0x1f;
        let dw_step = attr.dstzw_dx[3] & !0x1f;
        let ds_dy = attr.dstzw_dy[0] & !0x7fff;
        let dt_dy = attr.dstzw_dy[1] & !0x7fff;
        let dw_dy = attr.dstzw_dy[3] & !0x7fff;
        let max_level = setup.tile >> 3;
        let sharpen = allow_sharpen && ctx.sharpen;
        let single_mip = max_level == 0 && !sharpen && !ctx.detail;
        let const_w = ctx.perspective && dw_step == 0;
        let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };
        let row_dy_rcp = if !single_mip && const_w {
            if dw_dy == 0 {
                row_rcp
            } else {
                texture::perspective_rcp(sp.stzw[3].wrapping_add(dw_dy) >> 16)
            }
        } else {
            None
        };
        Self {
            stzw: sp.stzw,
            ds,
            dt,
            dw_step,
            ds_dy,
            dt_dy,
            dw_dy,
            base_tile: setup.tile & 7,
            max_level,
            min_lod: ctx.min_lod,
            tex_lod: ctx.tex_lod,
            sharpen,
            detail: ctx.detail,
            persp: ctx.perspective,
            const_w,
            single_mip,
            flip: setup.flags & FLIP != 0,
            row_rcp,
            row_dy_rcp,
            cache_dx: i32::MIN,
            cache_st: [0; 2],
            cache_ov: false,
            cache_rcp: None,
        }
    }

    #[inline(always)]
    fn apply_rcp_opt(s: i32, t: i32, rcp: Option<(i32, i32, i32)>, ov: &mut bool) -> [i32; 2] {
        if let Some((r, sh, tm)) = rcp {
            texture::perspective_apply(s, t, r, sh, tm, ov)
        } else {
            *ov = true;
            [0x7fff, 0x7fff]
        }
    }

    /// Compute `(sts, hits_t0, hits_t1, hits_lod)` for `n` surviving pixels whose `dx` is
    /// `dx_bias + scratch.hits_i[k] as i32`.
    #[inline(never)]
    fn compute_batch(
        &mut self,
        n: usize,
        dx_bias: i32,
        texel1_only_when_lod_nonzero: bool,
        uses_texel0: bool,
        scratch: &mut SpanScratch,
    ) -> LodBatchMeta {
        if self.single_mip {
            let t0u = self.base_tile as u8;
            let t1u = if self.tex_lod { t0u } else { ((self.base_tile + 1) & 7) as u8 };
            project_st_hits(
                self.stzw, self.ds, self.dt, self.dw_step, dx_bias, n, None,
                self.persp, self.const_w, self.row_rcp, scratch,
            );
            scratch.hits_t0[..n].fill(t0u);
            scratch.hits_t1[..n].fill(t1u);
            scratch.hits_lod[..n].fill(0xff);
            return LodBatchMeta {
                first_t0: t0u,
                first_t1: t1u,
                uniform_t0: true,
                uniform_t1: true,
                all_same_tile: t0u == t1u,
            };
        }

        // Snapshot all read-only fields & mutable cache state into locals so the inner loop
        // never reloads `&mut self` from Wasm linear memory across helper calls.
        let stzw = self.stzw;
        let ds = self.ds;
        let dt = self.dt;
        let dw_step = self.dw_step;
        let ds_dy = self.ds_dy;
        let dt_dy = self.dt_dy;
        let dw_dy = self.dw_dy;
        let base_tile = self.base_tile;
        let max_level = self.max_level;
        let min_lod = self.min_lod;
        let tex_lod = self.tex_lod;
        let sharpen = self.sharpen;
        let detail = self.detail;
        let persp = self.persp;
        let const_w = self.const_w;
        let flip = self.flip;
        let row_rcp = self.row_rcp;
        let row_dy_rcp = self.row_dy_rcp;
        let mut cache_dx = self.cache_dx;
        let mut cache_st = self.cache_st;
        let mut cache_ov = self.cache_ov;
        let mut cache_rcp = self.cache_rcp;

        let dir: i32 = if flip { 1 } else { -1 };
        let ds_dir = dir.wrapping_mul(ds);
        let dt_dir = dir.wrapping_mul(dt);
        let mut first_t0 = base_tile as u8;
        let mut first_t1 = ((base_tile + 1) & 7) as u8;
        let mut uniform_t0 = true;
        let mut uniform_t1 = true;
        let mut all_same_tile = true;

        let mut prev_dx = i32::MIN;
        let mut s_r = 0i32;
        let mut t_r = 0i32;
        let mut w_r = 0i32;
        let mut prev_w_dy = i32::MIN;
        let mut cached_rcp_dy: Option<(i32, i32, i32)> = None;

        for k in 0..n {
            let dx = dx_bias + i32::from(scratch.hits_i[k]);
            if dx == prev_dx.wrapping_add(1) {
                s_r = s_r.wrapping_add(ds);
                t_r = t_r.wrapping_add(dt);
                w_r = w_r.wrapping_add(dw_step);
            } else {
                s_r = stzw[0].wrapping_add(ds.wrapping_mul(dx));
                t_r = stzw[1].wrapping_add(dt.wrapping_mul(dx));
                w_r = stzw[3].wrapping_add(dw_step.wrapping_mul(dx));
            }
            prev_dx = dx;

            let (st, st_dx, st_dy, overflow) = if !persp {
                (
                    [s_r >> 16, t_r >> 16],
                    [s_r.wrapping_add(ds_dir) >> 16, t_r.wrapping_add(dt_dir) >> 16],
                    [s_r.wrapping_add(ds_dy) >> 16, t_r.wrapping_add(dt_dy) >> 16],
                    false,
                )
            } else if const_w {
                let mut ov = false;
                let st = Self::apply_rcp_opt(s_r >> 16, t_r >> 16, row_rcp, &mut ov);
                let st_dx = Self::apply_rcp_opt(
                    s_r.wrapping_add(ds_dir) >> 16,
                    t_r.wrapping_add(dt_dir) >> 16,
                    row_rcp,
                    &mut ov,
                );
                let st_dy = Self::apply_rcp_opt(
                    s_r.wrapping_add(ds_dy) >> 16,
                    t_r.wrapping_add(dt_dy) >> 16,
                    row_dy_rcp,
                    &mut ov,
                );
                (st, st_dx, st_dy, ov)
            } else {
                let mut ov;
                let (st, rcp0, st_dx) = if flip {
                    let (st, ov0, rcp0) = if cache_dx == dx {
                        (cache_st, cache_ov, cache_rcp)
                    } else {
                        let r = texture::perspective_rcp(w_r >> 16);
                        let mut o = false;
                        let p = Self::apply_rcp_opt(s_r >> 16, t_r >> 16, r, &mut o);
                        (p, o, r)
                    };
                    let w1 = w_r.wrapping_add(dw_step) >> 16;
                    let r1 = if w1 == (w_r >> 16) { rcp0 } else { texture::perspective_rcp(w1) };
                    let mut ov1 = false;
                    let st_dx = Self::apply_rcp_opt(
                        s_r.wrapping_add(ds) >> 16,
                        t_r.wrapping_add(dt) >> 16,
                        r1,
                        &mut ov1,
                    );
                    cache_dx = dx + 1;
                    cache_st = st_dx;
                    cache_ov = ov1;
                    cache_rcp = r1;
                    ov = ov0 || ov1;
                    (st, rcp0, st_dx)
                } else {
                    let (st_dx, ov1) = if cache_dx == dx - 1 {
                        (cache_st, cache_ov)
                    } else {
                        let r_prev = texture::perspective_rcp(w_r.wrapping_sub(dw_step) >> 16);
                        let mut o = false;
                        let p = Self::apply_rcp_opt(
                            s_r.wrapping_sub(ds) >> 16,
                            t_r.wrapping_sub(dt) >> 16,
                            r_prev,
                            &mut o,
                        );
                        (p, o)
                    };
                    let r0 = texture::perspective_rcp(w_r >> 16);
                    let mut ov0 = false;
                    let st = Self::apply_rcp_opt(s_r >> 16, t_r >> 16, r0, &mut ov0);
                    cache_dx = dx;
                    cache_st = st;
                    cache_ov = ov0;
                    cache_rcp = r0;
                    ov = ov0 || ov1;
                    (st, r0, st_dx)
                };
                let rcp_dy = if dw_dy == 0 {
                    rcp0
                } else {
                    let w_dy = w_r.wrapping_add(dw_dy) >> 16;
                    if w_dy != prev_w_dy {
                        prev_w_dy = w_dy;
                        cached_rcp_dy = texture::perspective_rcp(w_dy);
                    }
                    cached_rcp_dy
                };
                let st_dy = Self::apply_rcp_opt(
                    s_r.wrapping_add(ds_dy) >> 16,
                    t_r.wrapping_add(dt_dy) >> 16,
                    rcp_dy,
                    &mut ov,
                );
                (st, st_dx, st_dy, ov)
            };

            let mut t0 = base_tile;
            let mut t1 = (t0 + 1) & 7;
            let lod = texture::compute_lod_2cycle(
                &mut t0,
                &mut t1,
                max_level,
                min_lod,
                st,
                st_dx,
                st_dy,
                overflow,
                tex_lod,
                sharpen,
                detail,
            );
            let t0u = t0 as u8;
            let t1u = if texel1_only_when_lod_nonzero && lod == 0 {
                if uses_texel0 { t0u } else { 0xff }
            } else {
                t1 as u8
            };
            if k == 0 {
                first_t0 = t0u;
                first_t1 = t1u;
            } else {
                if t0u != first_t0 {
                    uniform_t0 = false;
                }
                if t1u != first_t1 {
                    uniform_t1 = false;
                }
            }
            if t1u != t0u {
                all_same_tile = false;
            }
            scratch.sts[k] = st;
            scratch.hits_t0[k] = t0u;
            scratch.hits_t1[k] = t1u;
            scratch.hits_lod[k] = lod;
        }
        self.cache_dx = cache_dx;
        self.cache_st = cache_st;
        self.cache_ov = cache_ov;
        self.cache_rcp = cache_rcp;

        LodBatchMeta {
            first_t0,
            first_t1,
            uniform_t0,
            uniform_t1,
            all_same_tile,
        }
    }
}

/// Shared tile-run batch texture sampler for trilinear mipmap kernels, AA edges, and
/// `draw_rgba5551_chunk`. Returns `true` when `tex1` aliases `tex0` for all `n` pixels.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn sample_trilinear_batch(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    n: usize,
    meta: &LodBatchMeta,
    uses_texel0: bool,
    uses_texel1: bool,
    scratch: &mut SpanScratch,
) -> bool {
    if uses_texel0 {
        if meta.uniform_t0 {
            sample_tile_slice(ctx, meta.first_t0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        } else {
            let mut s = 0usize;
            while s < n {
                let tid = scratch.hits_t0[s];
                let mut e = s + 1;
                while e < n && scratch.hits_t0[e] == tid {
                    e += 1;
                }
                sample_tile_slice(ctx, tid, tmem, &scratch.sts[s..e], &mut scratch.st_work[s..e], &mut scratch.tex0[s..e]);
                s = e;
            }
        }
    }
    if uses_texel1 {
        if meta.all_same_tile && uses_texel0 {
            return true;
        }
        if meta.uniform_t1 {
            if meta.first_t1 == 0xff {
                scratch.tex1[..n].fill([0; 4]);
            } else {
                sample_tile_slice(ctx, meta.first_t1, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex1[..n]);
            }
        } else {
            let mut s = 0usize;
            while s < n {
                let tid = scratch.hits_t1[s];
                if tid == 0xff {
                    scratch.tex1[s] = [0; 4];
                    s += 1;
                    continue;
                }
                if uses_texel0 && tid == scratch.hits_t0[s] {
                    scratch.tex1[s] = scratch.tex0[s];
                    s += 1;
                    continue;
                }
                let mut e = s + 1;
                while e < n && scratch.hits_t1[e] == tid && !(uses_texel0 && scratch.hits_t0[e] == tid) {
                    e += 1;
                }
                sample_tile_slice(ctx, tid, tmem, &scratch.sts[s..e], &mut scratch.st_work[s..e], &mut scratch.tex1[s..e]);
                s = e;
            }
        }
    }
    false
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle Z-buffered `texel0 * shade` opaque
/// RGBA5551 spans (with optional alpha test). Covers SSB64's #1 3D mode (35% of all pixels)
/// plus MK64 / Conker / SM64. Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_tex_shade_z(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    alpha_mode: u8,
    has_z: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;

    let (hid_c, mut hid_d_opt) = if has_z {
        let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
            return false;
        };
        (hc, Some(hd))
    } else {
        (hidden.page_mut(c_page), None)
    };
    let (c_buf, mut d_buf_opt) = if has_z {
        if c_end <= d_start {
            let (lo, hi) = ram.split_at_mut(d_start);
            (&mut lo[c_start..c_end], Some(&mut hi[..bytes]))
        } else if d_end <= c_start {
            let (lo, hi) = ram.split_at_mut(c_start);
            (&mut hi[..bytes], Some(&mut lo[d_start..d_end]))
        } else {
            return false;
        }
    } else {
        (&mut ram[c_start..c_end], None)
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };
    let dither_en = ctx.dither_en;
    let alpha_thresh = ctx.blend_color[3];
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, dz, dx0, base, end, persp, const_w, row_rcp,
            has_z, has_z, false, 0, d_buf_opt.as_deref().unwrap_or(&[]), &DEFAULT_HIDDEN_PAGE, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let full_opaque = alpha_mode == 0 && n == (end - base);
            if full_opaque {
                let chunk_first = base * 2;
                if first_hit == usize::MAX {
                    first_hit = chunk_first;
                }
                last_hit = end * 2;
                hid_c[cho0 + base..cho0 + end].fill(3);
                let mut v_raw = i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx0 + base as i32)));
                let fast_shade = simd_rgb::shade_linear_in_range(v_raw, v_dr, n);
                let c_slice = &mut c_buf[base * 2..end * 2];
                if fast_shade {
                    for (k, dst) in c_slice.chunks_exact_mut(2).enumerate() {
                        let v_sh = u32x4_shr(v_raw, 16);
                        v_raw = i32x4_add(v_raw, v_dr);
                        let v_rgb = simd_rgb::mul_round8(simd_rgb::load4(scratch.tex0[k]), v_sh);
                        let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[(r0 + base + k) & 3], 1);
                        dst[0] = (w >> 8) as u8;
                        dst[1] = w as u8;
                    }
                } else {
                    for (k, dst) in c_slice.chunks_exact_mut(2).enumerate() {
                        let v_sh = simd_rgb::shade_raw(v_raw);
                        v_raw = i32x4_add(v_raw, v_dr);
                        let v_rgb = simd_rgb::mul_round8(simd_rgb::load4(scratch.tex0[k]), v_sh);
                        let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[(r0 + base + k) & 3], 1);
                        dst[0] = (w >> 8) as u8;
                        dst[1] = w as u8;
                    }
                }
                if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                    hid_d[dho0 + base..dho0 + end].fill(dzc_hid);
                    pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut d_buf[base * 2..end * 2], dzc_lo);
                }
            } else {
                let v_start = i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx0 + base as i32)));
                let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, end - base);
                for k in 0..n {
                    let i = scratch.hits_i[k] as usize;
                    let z = scratch.hits_z[k];
                    let t0 = scratch.tex0[k];
                    let dx = dx0 + i as i32;
                    let col = (r0 + i) & 3;
                    let v_sh = if fast_shade {
                        u32x4_shr(i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx))), 16)
                    } else {
                        simd_rgb::shade(v_rgba, v_dr, dx)
                    };
                    if alpha_mode != 0 {
                        let a_ref = if alpha_mode == 1 {
                            let sh3 = i32x4_extract_lane::<3>(v_sh);
                            (((t0[3] * sh3 + 0x80) >> 8) + alpha_dith[col]).min(0xff)
                        } else {
                            let a = t0[3];
                            (a + ((a + 1) >> 8) + alpha_dith[col]).min(0xff)
                        };
                        if a_ref < alpha_thresh {
                            continue;
                        }
                    }
                    let v_rgb = simd_rgb::mul_round8(simd_rgb::load4(t0), v_sh);
                    let off = i * 2;
                    let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[col], 1);
                    c_buf[off] = (w >> 8) as u8;
                    c_buf[off + 1] = w as u8;
                    hid_c[cho0 + i] = 3;
                    if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                        let zc = pixel::z_compress(z);
                        let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                        d_buf[off] = (dw_out >> 8) as u8;
                        d_buf[off + 1] = dw_out as u8;
                        hid_d[dho0 + i] = dzc_hid;
                    }
                    if first_hit == usize::MAX {
                        first_hit = off;
                    }
                    last_hit = off + 2;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let z = scratch.hits_z[k];
            let t0 = scratch.tex0[k];
            let dx = dx0 + i as i32;
            let col = (r0 + i) & 3;
            if alpha_mode != 0 {
                let a_ref = if alpha_mode == 1 {
                    let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                    (((t0[3] * sh3 + 0x80) >> 8) + alpha_dith[col]).min(0xff)
                } else {
                    let a = t0[3];
                    (a + ((a + 1) >> 8) + alpha_dith[col]).min(0xff)
                };
                if a_ref < alpha_thresh {
                    continue;
                }
            }
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let mut rgb = [
                (t0[0] * sh0 + 0x80) >> 8,
                (t0[1] * sh1 + 0x80) >> 8,
                (t0[2] * sh2 + 0x80) >> 8,
            ];
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let off = i * 2;
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[cho0 + i] = 3;
            if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                let zc = pixel::z_compress(z);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                d_buf[off] = (dw_out >> 8) as u8;
                d_buf[off + 1] = dw_out as u8;
                hid_d[dho0 + i] = dzc_hid;
            }
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        if has_z {
            dirty.mark(d_start + first_hit, last_hit - first_hit);
        }
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for Banjo-Kazooie's 2-cycle XLU/opaque mode
/// (`m0=[0,3,0,2], m1=[0,0,1,0], c0=[1,3,5,3,1,7,4,7], c1=[0,15,4,7,0,7,5,7]`, 72% of Banjo).
/// Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_banjo(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;
    let save_cvg = ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);
    let z_cmp = ctx.z_compare;
    let z_upd = ctx.z_update;

    let (mut hid_c_mut, mut hid_d_mut): (Option<&mut [u8; HPAGE]>, Option<&mut [u8; HPAGE]>) = if z_upd && !save_cvg {
        let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
            return false;
        };
        (Some(hc), Some(hd))
    } else if z_upd {
        (None, Some(hidden.page_mut(d_page)))
    } else if !save_cvg {
        (Some(hidden.page_mut(c_page)), None)
    } else {
        (None, None)
    };

    let (c_buf, d_buf): (&mut [u8], &mut [u8]) = if ctx.need_z {
        if c_end <= d_start {
            let (lo, hi) = ram.split_at_mut(d_start);
            (&mut lo[c_start..c_end], &mut hi[..bytes])
        } else if d_end <= c_start {
            let (lo, hi) = ram.split_at_mut(c_start);
            (&mut hi[..bytes], &mut lo[d_start..d_end])
        } else {
            return false;
        }
    } else {
        (&mut ram[c_start..c_end], &mut [])
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let alpha_cvg = ctx.alpha_cvg_select;
    let p = ctx.consts[0][3];
    let e = ctx.consts[0][2];
    let e3 = ctx.consts[1][2][3];
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let chunk_len = end - base;
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, dz, dx0, base, end, persp, const_w, row_rcp,
            ctx.need_z, z_cmp, false, 0, d_buf, &DEFAULT_HIDDEN_PAGE, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        let chunk_first = scratch.hits_i[0] as usize * 2;
        if first_hit == usize::MAX {
            first_hit = chunk_first;
        }
        last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        if alpha_cvg && !save_cvg {
            let hc = hid_c_mut.as_deref_mut().unwrap();
            let mut hd_opt = hid_d_mut.as_deref_mut();
            let full_chunk = n == chunk_len;
            if full_chunk {
                hc[cho0 + base..cho0 + end].fill(3);
                if let Some(hd) = hd_opt.as_deref_mut() {
                    hd[dho0 + base..dho0 + end].fill(dzc_hid);
                }
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
        let v_rgba = simd_rgb::load4(sp.rgba);
        let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
        let v_p = simd_rgb::load4(p);
        let v_e = simd_rgb::load4(e);
        let v_dith = simd_rgb::dith_row_v128(rgb_dith);
        let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
        let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, chunk_len);
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let dx = dx0 + i as i32;
            let off = i * 2;
            let v_sh = if fast_shade {
                std::arch::wasm32::u32x4_shr(
                    std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                    16,
                )
            } else {
                simd_rgb::shade(v_rgba, v_dr, dx)
            };
            let v_c0 = simd_rgb::lerp8(simd_rgb::load4(scratch.tex0[k]), v_p, v_e);
            let v_rgb = simd_rgb::mul_round8(v_c0, v_sh);
            let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[(r0 + i) & 3], 1);
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if !full_chunk {
                hc[cho0 + i] = 3;
            }
        }
        if let Some(hd) = hd_opt.as_deref_mut() {
            if full_chunk {
                pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut d_buf[base * 2..end * 2], dzc_lo);
            } else {
                for k in 0..n {
                    let i = scratch.hits_i[k] as usize;
                    let off = i * 2;
                    let zc = pixel::z_compress(scratch.hits_z[k]);
                    let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                    d_buf[off] = (dw_out >> 8) as u8;
                    d_buf[off + 1] = dw_out as u8;
                    hd[dho0 + i] = dzc_hid;
                }
            }
        }
        base = end;
        continue;
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let z = scratch.hits_z[k];
                let t0 = scratch.tex0[k];
                let dx = dx0 + i as i32;
                let off = i * 2;
                let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let c0_r = (((t0[0] - p[0]) * e[0] + 0x80) >> 8) + p[0];
                let c0_g = (((t0[1] - p[1]) * e[1] + 0x80) >> 8) + p[1];
                let c0_b = (((t0[2] - p[2]) * e[2] + 0x80) >> 8) + p[2];
                let mut rgb = [
                    (c0_r * sh0 + 0x80) >> 8,
                    (c0_g * sh1 + 0x80) >> 8,
                    (c0_b * sh2 + 0x80) >> 8,
                ];
                if dither_en {
                    rgb = pixel::rgb_dither(rgb, rgb_dith[(r0 + i) & 3]);
                }
                let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if !full_chunk {
                    hc[cho0 + i] = 3;
                }
                if let Some(hd) = hd_opt.as_deref_mut() {
                    let zc = pixel::z_compress(z);
                    let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                    d_buf[off] = (dw_out >> 8) as u8;
                    d_buf[off + 1] = dw_out as u8;
                    if !full_chunk {
                        hd[dho0 + i] = dzc_hid;
                    }
                }
            }
            base = end;
            continue;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_p = simd_rgb::load4(p);
            let v_e = simd_rgb::load4(e);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, chunk_len);
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let z = scratch.hits_z[k];
                let t0 = scratch.tex0[k];
                let dx = dx0 + i as i32;
                let off = i * 2;
                let v_sh = if fast_shade {
                    std::arch::wasm32::u32x4_shr(
                        std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                        16,
                    )
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let v_c0 = simd_rgb::lerp8(simd_rgb::load4(t0), v_p, v_e);
                let v_rgb = simd_rgb::mul_round8(v_c0, v_sh);
                let col = (r0 + i) & 3;
                let alpha = if alpha_cvg {
                    0xff
                } else {
                    let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                    let a0 = (t0[3] * sh3 + 0x80) >> 8;
                    let a1 = (a0 * e3 + 0x80) >> 8;
                    (a1 + alpha_dith[col]).min(0xff)
                };
                let (v_out, alpha_bit) = if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    (v_rgb, ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = simd_rgb::load4([
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    ]);
                    let a0_b = alpha >> 3;
                    let b_mul = ((!alpha & 0xff) >> 3) + 1;
                    (
                        simd_rgb::blend5(v_rgb, a0_b, v_mem, b_mul),
                        if save_cvg { cw & 1 } else { 1 },
                    )
                };
                let w = simd_rgb::pack_5551_v(v_out, dither_en, v_dith[col], alpha_bit);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if let Some(hc) = hid_c_mut.as_deref_mut() {
                    hc[cho0 + i] = 3;
                }
                if let Some(hd) = hid_d_mut.as_deref_mut() {
                    let zc = pixel::z_compress(z);
                    let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                    d_buf[off] = (dw_out >> 8) as u8;
                    d_buf[off + 1] = dw_out as u8;
                    hd[dho0 + i] = dzc_hid;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let z = scratch.hits_z[k];
            let t0 = scratch.tex0[k];
            let dx = dx0 + i as i32;
            let off = i * 2;
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let c0_r = (((t0[0] - p[0]) * e[0] + 0x80) >> 8) + p[0];
            let c0_g = (((t0[1] - p[1]) * e[1] + 0x80) >> 8) + p[1];
            let c0_b = (((t0[2] - p[2]) * e[2] + 0x80) >> 8) + p[2];
            let se = |v: i32| (((v - 0x80) << 23) >> 23) + 0x80;
            let r = clamp_9bit((se(c0_r) * sh0 + 0x80) >> 8);
            let g = clamp_9bit((se(c0_g) * sh1 + 0x80) >> 8);
            let b = clamp_9bit((se(c0_b) * sh2 + 0x80) >> 8);

            let col = (r0 + i) & 3;
            let alpha = if alpha_cvg {
                0xff
            } else {
                let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let a0 = (t0[3] * sh3 + 0x80) >> 8;
                let a1 = (a0 * e3 + 0x80) >> 8;
                (a1 + alpha_dith[col]).min(0xff)
            };

            let (mut rgb, alpha_bit) = if alpha == 0xff {
                let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                ([r, g, b], ab)
            } else {
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let a0_b = alpha >> 3;
                let b_mul = ((!alpha & 0xff) >> 3) + 1;
                (
                    [
                        ((r * a0_b + mr * b_mul) >> 5) & 0xff,
                        ((g * a0_b + mg * b_mul) >> 5) & 0xff,
                        ((b * a0_b + mb * b_mul) >> 5) & 0xff,
                    ],
                    if save_cvg { cw & 1 } else { 1 },
                )
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if let Some(hc) = hid_c_mut.as_deref_mut() {
                hc[cho0 + i] = 3;
            }
            if let Some(hd) = hid_d_mut.as_deref_mut() {
                let zc = pixel::z_compress(z);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                d_buf[off] = (dw_out >> 8) as u8;
                d_buf[off + 1] = dw_out as u8;
                hd[dho0 + i] = dzc_hid;
            }
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        if z_upd {
            dirty.mark(d_start + first_hit, last_hit - first_hit);
        }
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle non-Z textured identity-blender spans
/// (`texel0` or `const * texel0`, 54% of Mario Tennis + 2D textured UI quads).
/// Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_tex_noz(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    c_page: usize,
    mul_const: u8,
    alpha_mode: u8,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let first = c_row + ix0 as usize;
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = first * 2;
    let c_end = c_start + count * 2;
    let c_buf = &mut ram[c_start..c_end];

    let cho0 = first & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;
    let alpha_thresh = ctx.blend_color[3];
    let k = if mul_const == 1 { ctx.consts[1][0] } else { ctx.consts[1][2] };
    let k_a = if ctx.comb[1][4] == 1 {
        ctx.consts[1][2][3]
    } else {
        ctx.consts[1][0][3]
    };
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    let mut hid_c = if alpha_mode != 0 { Some(hidden.page_mut(c_page)) } else { None };
    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, 0, dx0, base, end, persp, const_w, row_rcp,
            false, false, false, 0, &[], &DEFAULT_HIDDEN_PAGE, 0, scratch,
        );
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_k = simd_rgb::load4(k);
            for j in 0..n {
                let i = base + j;
                let t0 = scratch.tex0[j];
                let col = (r0 + i) & 3;
                if alpha_mode != 0 {
                    let a_base = if alpha_mode == 1 { t0[3] } else { (t0[3] * k_a + 0x80) >> 8 };
                    if (a_base + alpha_dith[col]).min(0xff) < alpha_thresh {
                        continue;
                    }
                }
                let v_t0 = simd_rgb::load4(t0);
                let v_rgb = if mul_const != 0 { simd_rgb::mul_round8(v_k, v_t0) } else { v_t0 };
                let w = simd_rgb::pack_5551(v_rgb, dither_en, rgb_dith[col], 1);
                let off = i * 2;
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if let Some(hc) = hid_c.as_deref_mut() {
                    hc[cho0 + i] = 3;
                    if first_hit == usize::MAX {
                        first_hit = off;
                    }
                    last_hit = off + 2;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for j in 0..n {
            let i = base + j;
            let t0 = scratch.tex0[j];
            let col = (r0 + i) & 3;
            if alpha_mode != 0 {
                let a_base = if alpha_mode == 1 { t0[3] } else { (t0[3] * k_a + 0x80) >> 8 };
                if (a_base + alpha_dith[col]).min(0xff) < alpha_thresh {
                    continue;
                }
            }
            let mut rgb = if mul_const != 0 {
                [
                    (k[0] * t0[0] + 0x80) >> 8,
                    (k[1] * t0[1] + 0x80) >> 8,
                    (k[2] * t0[2] + 0x80) >> 8,
                ]
            } else {
                [t0[0], t0[1], t0[2]]
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if let Some(hc) = hid_c.as_deref_mut() {
                hc[cho0 + i] = 3;
                if first_hit == usize::MAX {
                    first_hit = off;
                }
                last_hit = off + 2;
            }
        }
        base = end;
    }

    if alpha_mode == 0 {
        hidden.set_range(first, first + count, 3);
        dirty.mark(c_start, count * 2);
    } else if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle non-Z textured XLU spans
/// (`m0=[0,0,1,0]`, SSB64 / Majora's Mask / Conker / OoT 2D & effect layers).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_tex_xlu_noz(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    y: i32,
    prim_index: u32,
    c_row: usize,
    c_page: usize,
    mode: u8,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let first = c_row + ix0 as usize;
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = first * 2;
    let c_end = c_start + count * 2;
    let save_cvg = ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);
    let mut hid_c = if !save_cvg { Some(hidden.page_mut(c_page)) } else { None };
    let c_buf = &mut ram[c_start..c_end];

    let cho0 = first & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let need_noise = ctx.need_noise;
    let mode_rgb = ((ctx.dither >> 2) & 3) as i32;
    let mode_alpha = (ctx.dither & 3) as i32;
    let alpha_cvg = ctx.alpha_cvg_select;
    let alpha_test = ctx.alpha_test;
    let alpha_thresh = ctx.blend_color[3];
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;
    let rgb_mode = mode & 3;
    let a_mode = mode >> 2;
    let c1 = ctx.comb[1];
    let k_rgb = if rgb_mode == 2 {
        ctx.consts[1][3]
    } else if rgb_mode == 3 {
        ctx.consts[1][0]
    } else if c1[0] == 1 {
        ctx.consts[1][2]
    } else {
        ctx.consts[1][0]
    };
    let k_b = ctx.consts[1][1];
    let k_a = if a_mode == 0 {
        ctx.consts[1][3][3]
    } else if c1[4] == 1 {
        ctx.consts[1][2][3]
    } else {
        ctx.consts[1][0][3]
    };

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, 0, dx0, base, end, persp, const_w, row_rcp,
            false, false, false, 0, &[], &DEFAULT_HIDDEN_PAGE, 0, scratch,
        );
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_kr = simd_rgb::load4(k_rgb);
            let v_kb = simd_rgb::load4(k_b);
            let v_kdiff = std::arch::wasm32::i32x4_sub(v_kr, v_kb);
            for j in 0..n {
                let i = base + j;
                let off = i * 2;
                let t0 = scratch.tex0[j];
                let col = (r0 + i) & 3;
                let (rd, ad) = if need_noise {
                    let px = ix0 + i as i32;
                    let noise = reseed_noise(px as u32, y as u32, prim_index);
                    pixel::dither_coefficients(px, y, mode_rgb, mode_alpha, noise)
                } else {
                    (rgb_dith[col], alpha_dith[col])
                };
                let alpha = if alpha_cvg {
                    0xff
                } else {
                    let a_base = match a_mode {
                        0 => k_a,
                        1 => (t0[3] * k_a + 0x80) >> 8,
                        _ => t0[3],
                    };
                    (a_base + ad).min(0xff)
                };
                if alpha_test && alpha < alpha_thresh {
                    continue;
                }
                let v_t0 = simd_rgb::load4(t0);
                let v_rgb = match rgb_mode {
                    0 => simd_rgb::mul_round8(v_t0, v_kr),
                    1 => v_t0,
                    2 => v_kr,
                    _ => simd_rgb::clamp_9bit(std::arch::wasm32::i32x4_add(
                        simd_rgb::mul_round8(v_kdiff, v_t0),
                        v_kb,
                    )),
                };
                let (v_out, alpha_bit) = if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    (v_rgb, ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = simd_rgb::load4([
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    ]);
                    let a0_b = alpha >> 3;
                    let b_mul = ((!alpha & 0xff) >> 3) + 1;
                    (
                        simd_rgb::blend5(v_rgb, a0_b, v_mem, b_mul),
                        if save_cvg { cw & 1 } else { 1 },
                    )
                };
                let w = if need_noise {
                    simd_rgb::pack_5551_dith3(v_out, dither_en, rd, alpha_bit)
                } else {
                    simd_rgb::pack_5551(v_out, dither_en, rd, alpha_bit)
                };
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if alpha_test {
                    if let Some(hc) = hid_c.as_deref_mut() {
                        hc[cho0 + i] = 3;
                    }
                    if first_hit == usize::MAX {
                        first_hit = off;
                    }
                    last_hit = off + 2;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for j in 0..n {
            let i = base + j;
            let off = i * 2;
            let t0 = scratch.tex0[j];
            let col = (r0 + i) & 3;
            let (rd, ad) = if need_noise {
                let px = ix0 + i as i32;
                let noise = reseed_noise(px as u32, y as u32, prim_index);
                pixel::dither_coefficients(px, y, mode_rgb, mode_alpha, noise)
            } else {
                (rgb_dith[col], alpha_dith[col])
            };
            let alpha = if alpha_cvg {
                0xff
            } else {
                let a_base = match a_mode {
                    0 => k_a,
                    1 => (t0[3] * k_a + 0x80) >> 8,
                    _ => t0[3],
                };
                (a_base + ad).min(0xff)
            };
            if alpha_test && alpha < alpha_thresh {
                continue;
            }
            let [r, g, b] = match rgb_mode {
                0 => [
                    (t0[0] * k_rgb[0] + 0x80) >> 8,
                    (t0[1] * k_rgb[1] + 0x80) >> 8,
                    (t0[2] * k_rgb[2] + 0x80) >> 8,
                ],
                1 => [t0[0], t0[1], t0[2]],
                2 => [k_rgb[0], k_rgb[1], k_rgb[2]],
                _ => [
                    clamp_9bit((((k_rgb[0] - k_b[0]) * t0[0] + 0x80) >> 8) + k_b[0]),
                    clamp_9bit((((k_rgb[1] - k_b[1]) * t0[1] + 0x80) >> 8) + k_b[1]),
                    clamp_9bit((((k_rgb[2] - k_b[2]) * t0[2] + 0x80) >> 8) + k_b[2]),
                ],
            };
            let (mut rgb, alpha_bit) = if alpha == 0xff {
                let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                ([r, g, b], ab)
            } else {
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let a0_b = alpha >> 3;
                let b_mul = ((!alpha & 0xff) >> 3) + 1;
                (
                    [
                        ((r * a0_b + mr * b_mul) >> 5) & 0xff,
                        ((g * a0_b + mg * b_mul) >> 5) & 0xff,
                        ((b * a0_b + mb * b_mul) >> 5) & 0xff,
                    ],
                    if save_cvg { cw & 1 } else { 1 },
                )
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rd);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if alpha_test {
                if let Some(hc) = hid_c.as_deref_mut() {
                    hc[cho0 + i] = 3;
                }
                if first_hit == usize::MAX {
                    first_hit = off;
                }
                last_hit = off + 2;
            }
        }
        base = end;
    }

    if alpha_test {
        if last_hit > 0 {
            dirty.mark(c_start + first_hit, last_hit - first_hit);
        }
    } else {
        if let Some(hc) = hid_c {
            hc[cho0..cho0 + count].fill(3);
        }
        dirty.mark(c_start, count * 2);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 2-cycle non-Z dual-texture spans
/// (Majora's Mask & Ocarina of Time skies, titles, and lens/cloud overlays).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_tex2_noz(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    c_page: usize,
    mode: u8,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let first = c_row + ix0 as usize;
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = first * 2;
    let c_end = c_start + count * 2;
    let is_xlu = mode >= 2;
    let save_cvg = is_xlu && ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);
    let mut hid_c = if !save_cvg { Some(hidden.page_mut(c_page)) } else { None };
    let c_buf = &mut ram[c_start..c_end];

    let cho0 = first & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let tile1 = &ctx.tiles[((setup.tile + 1) & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let alpha_cvg = ctx.alpha_cvg_select;
    let alpha_test = ctx.alpha_test;
    let alpha_thresh = ctx.blend_color[3];
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let c0_b = ctx.consts[0][1];
    let c0_m = ctx.consts[0][2];
    let c1_a = ctx.consts[1][0];
    let c1_b = ctx.consts[1][1];
    let c1_am = ctx.consts[1][2][3];

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;

    #[inline(always)]
    fn sext9(v: i32) -> i32 {
        (v << 23) >> 23
    }
    #[inline(always)]
    fn sp_exp(v: i32) -> i32 {
        (((v - 0x80) << 23) >> 23) + 0x80
    }
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, 0, dx0, base, end, persp, const_w, row_rcp,
            false, false, false, 0, &[], &DEFAULT_HIDDEN_PAGE, 0, scratch,
        );
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        texture::sample_span_rgba(ctx, tile1, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex1[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_c0_b = simd_rgb::load4(c0_b);
            let v_c0_m = simd_rgb::sext9(simd_rgb::load4(c0_m));
            let v_c1_a = simd_rgb::load4(c1_a);
            let v_c1_b = simd_rgb::load4(c1_b);
            let v_c1_diff = std::arch::wasm32::i32x4_sub(v_c1_a, v_c1_b);
            let v_c0_d = simd_rgb::load4(ctx.consts[0][3]);
            for j in 0..n {
                let i = base + j;
                let off = i * 2;
                let t0 = scratch.tex0[j];
                let t1 = scratch.tex1[j];
                let col = (r0 + i) & 3;
                if is_xlu {
                    let (v_rgb, alpha) = if mode == 4 {
                        let c0_a = ((((t1[3] - t0[3]).wrapping_mul(sext9(c0_m[3])).wrapping_add(0x80) >> 8) as i16)
                            .wrapping_add(t0[3] as i16)) as i32;
                        let a_val = if alpha_cvg { 0xff } else { (clamp_9bit(c0_a) + alpha_dith[col]).min(0xff) };
                        if alpha_test && a_val < alpha_thresh {
                            continue;
                        }
                        (v_c0_d, a_val)
                    } else {
                        let c0_a = if mode == 2 {
                            (((((t1[3] - 0x100).wrapping_mul(sext9(c0_m[3])).wrapping_add(0x80)) >> 8) as i16)
                                .wrapping_add(t0[3] as i16)) as i32
                        } else {
                            t0[3]
                        };
                        if alpha_test {
                            let aref = if alpha_cvg {
                                0xff
                            } else {
                                (clamp_9bit(c0_a) + alpha_dith[col]).min(0xff)
                            };
                            if aref < alpha_thresh {
                                continue;
                            }
                        }
                        let alpha = if alpha_cvg {
                            0xff
                        } else {
                            let a1_raw = (((sp_exp(c0_a).wrapping_mul(sext9(c1_am)).wrapping_add(0x80)) >> 8) as i16) as i32;
                            (clamp_9bit(a1_raw) + alpha_dith[col]).min(0xff)
                        };
                        let v_t0 = simd_rgb::load4(t0);
                        let v_t1 = simd_rgb::load4(t1);
                        let v_c0 = std::arch::wasm32::i32x4_add(
                            simd_rgb::mul_round8(std::arch::wasm32::i32x4_sub(v_t1, v_c0_b), v_c0_m),
                            v_t0,
                        );
                        let v_r = simd_rgb::clamp_9bit(std::arch::wasm32::i32x4_add(
                            simd_rgb::mul_round8(v_c1_diff, simd_rgb::sext9(v_c0)),
                            v_c1_b,
                        ));
                        (v_r, alpha)
                    };
                    let (v_out, alpha_bit) = if alpha == 0xff {
                        let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                        (v_rgb, ab)
                    } else {
                        let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                        let v_mem = simd_rgb::load4([
                            (cw >> 8 & 0xf8) as i32,
                            (cw >> 3 & 0xf8) as i32,
                            (cw << 2 & 0xf8) as i32,
                            0,
                        ]);
                        let a0_b = alpha >> 3;
                        let b_mul = ((!alpha & 0xff) >> 3) + 1;
                        (
                            simd_rgb::blend5(v_rgb, a0_b, v_mem, b_mul),
                            if save_cvg { cw & 1 } else { 1 },
                        )
                    };
                    let w = simd_rgb::pack_5551(v_out, dither_en, rgb_dith[col], alpha_bit);
                    c_buf[off] = (w >> 8) as u8;
                    c_buf[off + 1] = w as u8;
                    if let Some(hc) = hid_c.as_deref_mut() {
                        hc[cho0 + i] = 3;
                    }
                    if first_hit == usize::MAX {
                        first_hit = off;
                    }
                    last_hit = off + 2;
                } else {
                    let v_t0 = simd_rgb::load4(t0);
                    let v_t1 = simd_rgb::load4(t1);
                    let v_c0 = simd_rgb::lerp8(v_t1, v_t0, v_c0_m);
                    let v_rgb = if mode == 0 {
                        v_c0
                    } else {
                        simd_rgb::clamp_9bit(std::arch::wasm32::i32x4_add(
                            simd_rgb::mul_round8(v_c1_diff, v_c0),
                            v_c1_b,
                        ))
                    };
                    let w = simd_rgb::pack_5551(v_rgb, dither_en, rgb_dith[col], 1);
                    c_buf[off] = (w >> 8) as u8;
                    c_buf[off + 1] = w as u8;
                    if let Some(hc) = hid_c.as_deref_mut() {
                        hc[cho0 + i] = 3;
                    }
                    first_hit = 0;
                    last_hit = count * 2;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for j in 0..n {
            let i = base + j;
            let off = i * 2;
            let t0 = scratch.tex0[j];
            let t1 = scratch.tex1[j];
            let col = (r0 + i) & 3;

            if is_xlu {
                let (r, g, b, alpha) = if mode == 4 {
                    let c0_a = ((((t1[3] - t0[3]).wrapping_mul(sext9(c0_m[3])).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(t0[3] as i16)) as i32;
                    let a_clamped = clamp_9bit(c0_a);
                    let a_val = if alpha_cvg { 0xff } else { (a_clamped + alpha_dith[col]).min(0xff) };
                    if alpha_test && a_val < alpha_thresh {
                        continue;
                    }
                    let c0_d = ctx.consts[0][3];
                    (c0_d[0], c0_d[1], c0_d[2], a_val)
                } else {
                    let c0_a = if mode == 2 {
                        (((((t1[3] - 0x100).wrapping_mul(sext9(c0_m[3])).wrapping_add(0x80)) >> 8) as i16)
                            .wrapping_add(t0[3] as i16)) as i32
                    } else {
                        t0[3]
                    };
                    if alpha_test {
                        let aref = if alpha_cvg {
                            0xff
                        } else {
                            (clamp_9bit(c0_a) + alpha_dith[col]).min(0xff)
                        };
                        if aref < alpha_thresh {
                            continue;
                        }
                    }
                    let alpha = if alpha_cvg {
                        0xff
                    } else {
                        let a1_raw = (((sp_exp(c0_a).wrapping_mul(sext9(c1_am)).wrapping_add(0x80)) >> 8) as i16) as i32;
                        (clamp_9bit(a1_raw) + alpha_dith[col]).min(0xff)
                    };
                    let c0_r = ((((t1[0] - c0_b[0]).wrapping_mul(sext9(c0_m[0])).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(t0[0] as i16)) as i32;
                    let c0_g = ((((t1[1] - c0_b[1]).wrapping_mul(sext9(c0_m[1])).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(t0[1] as i16)) as i32;
                    let c0_bl = ((((t1[2] - c0_b[2]).wrapping_mul(sext9(c0_m[2])).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(t0[2] as i16)) as i32;
                    let r = clamp_9bit(((((c1_a[0] - c1_b[0]).wrapping_mul(sext9(c0_r)).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(c1_b[0] as i16)) as i32);
                    let g = clamp_9bit(((((c1_a[1] - c1_b[1]).wrapping_mul(sext9(c0_g)).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(c1_b[1] as i16)) as i32);
                    let b = clamp_9bit(((((c1_a[2] - c1_b[2]).wrapping_mul(sext9(c0_bl)).wrapping_add(0x80) >> 8) as i16)
                        .wrapping_add(c1_b[2] as i16)) as i32);
                    (r, g, b, alpha)
                };
                let (mut rgb, alpha_bit) = if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    ([r, g, b], ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let mr = (cw >> 8 & 0xf8) as i32;
                    let mg = (cw >> 3 & 0xf8) as i32;
                    let mb = (cw << 2 & 0xf8) as i32;
                    let a0_b = alpha >> 3;
                    let b_mul = ((!alpha & 0xff) >> 3) + 1;
                    (
                        [
                            ((r * a0_b + mr * b_mul) >> 5) & 0xff,
                            ((g * a0_b + mg * b_mul) >> 5) & 0xff,
                            ((b * a0_b + mb * b_mul) >> 5) & 0xff,
                        ],
                        if save_cvg { cw & 1 } else { 1 },
                    )
                };
                if dither_en {
                    rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
                }
                let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if let Some(hc) = hid_c.as_deref_mut() {
                    hc[cho0 + i] = 3;
                }
                if first_hit == usize::MAX {
                    first_hit = off;
                }
                last_hit = off + 2;
            } else {
                let c0_r = ((((t1[0] - t0[0]).wrapping_mul(sext9(c0_m[0])).wrapping_add(0x80) >> 8) as i16)
                    .wrapping_add(t0[0] as i16)) as i32;
                let c0_g = ((((t1[1] - t0[1]).wrapping_mul(sext9(c0_m[1])).wrapping_add(0x80) >> 8) as i16)
                    .wrapping_add(t0[1] as i16)) as i32;
                let c0_bl = ((((t1[2] - t0[2]).wrapping_mul(sext9(c0_m[2])).wrapping_add(0x80) >> 8) as i16)
                    .wrapping_add(t0[2] as i16)) as i32;
                let mut rgb = if mode == 0 {
                    [clamp_9bit(sp_exp(c0_r)), clamp_9bit(sp_exp(c0_g)), clamp_9bit(sp_exp(c0_bl))]
                } else {
                    [
                        clamp_9bit(((((c1_a[0] - c1_b[0]).wrapping_mul(sext9(c0_r)).wrapping_add(0x80) >> 8) as i16)
                            .wrapping_add(c1_b[0] as i16)) as i32),
                        clamp_9bit(((((c1_a[1] - c1_b[1]).wrapping_mul(sext9(c0_g)).wrapping_add(0x80) >> 8) as i16)
                            .wrapping_add(c1_b[1] as i16)) as i32),
                        clamp_9bit(((((c1_a[2] - c1_b[2]).wrapping_mul(sext9(c0_bl)).wrapping_add(0x80) >> 8) as i16)
                            .wrapping_add(c1_b[2] as i16)) as i32),
                    ]
                };
                if dither_en {
                    rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
                }
                let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if let Some(hc) = hid_c.as_deref_mut() {
                    hc[cho0 + i] = 3;
                }
                first_hit = 0;
                last_hit = count * 2;
            }
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle Z-buffered Gouraud-shaded untextured
/// opaque spans (`SHADE`, 13.2% of SSB64 + untextured polys in Conker/SM64/MK64).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_shade_z(
    ctx: &Ctx,
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    rgb_dith: &[i32; 4],
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;

    let Some((hid_c, hid_d)) = hidden.two_pages_mut(c_page, d_page) else {
        return false;
    };
    let (c_buf, d_buf) = if c_end <= d_start {
        let (lo, hi) = ram.split_at_mut(d_start);
        (&mut lo[c_start..c_end], &mut hi[..bytes])
    } else if d_end <= c_start {
        let (lo, hi) = ram.split_at_mut(c_start);
        (&mut hi[..bytes], &mut lo[d_start..d_end])
    } else {
        return false;
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dither_en = ctx.dither_en;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_rgba = simd_rgb::load4(sp.rgba);
        let v_dr = simd_rgb::load4([dr0, dr1, dr2, 0]);
        let v_dith = simd_rgb::dith_row_v128(*rgb_dith);
        const CHUNK: usize = 64;
        let mut base = 0usize;
        while base < count {
            let end = (base + CHUNK).min(count);
            let n = collect_z_pass(
                sp.stzw[2], dz, dx0, base, end, true, true, false, 0,
                d_buf, &DEFAULT_HIDDEN_PAGE, dho0, scratch,
            );
            if n == 0 {
                base = end;
                continue;
            }
            let chunk_first = scratch.hits_i[0] as usize * 2;
            if first_hit == usize::MAX {
                first_hit = chunk_first;
            }
            last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
            let full_chunk = n == (end - base);
            let mut v_raw = i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_raw, v_dr, end - base);
            if full_chunk {
                hid_c[cho0 + base..cho0 + end].fill(3);
                hid_d[dho0 + base..dho0 + end].fill(dzc_hid);
                pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut d_buf[base * 2..end * 2], dzc_lo);
                let c_slice = &mut c_buf[base * 2..end * 2];
                for (k, dst) in c_slice.chunks_exact_mut(2).enumerate() {
                    let v_rgb = if fast_shade { u32x4_shr(v_raw, 16) } else { simd_rgb::shade_raw(v_raw) };
                    v_raw = i32x4_add(v_raw, v_dr);
                    let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[(r0 + base + k) & 3], 1);
                    dst[0] = (w >> 8) as u8;
                    dst[1] = w as u8;
                }
            } else {
                for k in 0..n {
                    let i = scratch.hits_i[k] as usize;
                    let off = i * 2;
                    let dx = dx0 + i as i32;
                    let v_rgb = if fast_shade {
                        u32x4_shr(i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx))), 16)
                    } else {
                        simd_rgb::shade(v_rgba, v_dr, dx)
                    };
                    let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[(r0 + i) & 3], 1);
                    c_buf[off] = (w >> 8) as u8;
                    c_buf[off + 1] = w as u8;
                    hid_c[cho0 + i] = 3;
                    let zc = pixel::z_compress(scratch.hits_z[k]);
                    let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                    d_buf[off] = (dw_out >> 8) as u8;
                    d_buf[off + 1] = dw_out as u8;
                    hid_d[dho0 + i] = dzc_hid;
                }
            }
            base = end;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let _ = scratch;
        let mut z_acc = sp.stzw[2].wrapping_add(dz.wrapping_mul(dx0));
        for i in 0..count {
            let dx = dx0 + i as i32;
            let z = clamp_z(((z_acc >> 10) << 2) >> 5);
            z_acc = z_acc.wrapping_add(dz);
            let off = i * 2;
            let dw = u32::from(d_buf[off]) << 8 | u32::from(d_buf[off + 1]);
            let cur_depth = (dw >> 2) as i32;
            if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
                continue;
            }
            let mut rgb = [
                clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4),
                clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4),
                clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4),
            ];
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[(r0 + i) & 3]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[cho0 + i] = 3;
            let zc = pixel::z_compress(z);
            let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
            d_buf[off] = (dw_out >> 8) as u8;
            d_buf[off + 1] = dw_out as u8;
            hid_d[dho0 + i] = dzc_hid;
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        dirty.mark(d_start + first_hit, last_hit - first_hit);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle Z-buffered XLU spans
/// (`m0=[0,0,1,0]`, mode 0 = `shade` + `tex0_a`, mode 1 = `tex0*shade` + `tex0_a*prim_a`,
/// 21.6% of SSB64). Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_tex_shade_xlu(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    mode: u8,
    has_z: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;
    let save_cvg = ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);
    let z_upd = has_z && ctx.z_update;

    let (mut hid_c_mut, mut hid_d_mut): (Option<&mut [u8; HPAGE]>, Option<&mut [u8; HPAGE]>) = if z_upd && !save_cvg {
        let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
            return false;
        };
        (Some(hc), Some(hd))
    } else if z_upd {
        (None, Some(hidden.page_mut(d_page)))
    } else if !save_cvg {
        (Some(hidden.page_mut(c_page)), None)
    } else {
        (None, None)
    };

    let (c_buf, mut d_buf_opt) = if has_z {
        if c_end <= d_start {
            let (lo, hi) = ram.split_at_mut(d_start);
            (&mut lo[c_start..c_end], Some(&mut hi[..bytes]))
        } else if d_end <= c_start {
            let (lo, hi) = ram.split_at_mut(c_start);
            (&mut hi[..bytes], Some(&mut lo[d_start..d_end]))
        } else {
            return false;
        }
    } else {
        (&mut ram[c_start..c_end], None)
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let alpha_cvg = ctx.alpha_cvg_select;
    let alpha_test = ctx.alpha_test;
    let alpha_thresh = ctx.blend_color[3];
    let prim_a = ctx.consts[1][2][3];
    let ca = ctx.consts[1][0];
    let cb = ctx.consts[1][1];
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, dz, dx0, base, end, persp, const_w, row_rcp,
            has_z, has_z, false, 0, d_buf_opt.as_deref().unwrap_or(&[]), &DEFAULT_HIDDEN_PAGE, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_ca = simd_rgb::load4(ca);
            let v_cb = simd_rgb::load4(cb);
            let v_cdiff = std::arch::wasm32::i32x4_sub(v_ca, v_cb);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
            let fast_shade = (mode != 2 && mode != 3) && simd_rgb::shade_linear_in_range(v_start, v_dr, end - base);
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let t0 = scratch.tex0[k];
                let dx = dx0 + i as i32;
                let off = i * 2;
                let col = (r0 + i) & 3;
                let v_sh = if mode == 2 || mode == 3 {
                    std::arch::wasm32::i32x4_splat(0)
                } else if fast_shade {
                    std::arch::wasm32::u32x4_shr(
                        std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                        16,
                    )
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let alpha = if alpha_cvg {
                    0xff
                } else {
                    let a_base = match mode {
                        0 | 2 | 5 => t0[3],
                        4 => {
                            let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                            (t0[3] * sh3 + 0x80) >> 8
                        }
                        _ => (t0[3] * prim_a + 0x80) >> 8,
                    };
                    (a_base + alpha_dith[col]).min(0xff)
                };
                if alpha_test && alpha < alpha_thresh {
                    continue;
                }
                let v_t0 = simd_rgb::load4(t0);
                let v_rgb = match mode {
                    0 => v_sh,
                    1 | 4 | 5 => simd_rgb::mul_round8(v_t0, v_sh),
                    _ => simd_rgb::clamp_9bit(std::arch::wasm32::i32x4_add(
                        simd_rgb::mul_round8(v_cdiff, v_t0),
                        v_cb,
                    )),
                };
                let (v_out, alpha_bit) = if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    (v_rgb, ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = simd_rgb::load4([
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    ]);
                    let a0_b = alpha >> 3;
                    let b_mul = ((!alpha & 0xff) >> 3) + 1;
                    (simd_rgb::blend5(v_rgb, a0_b, v_mem, b_mul), if save_cvg { cw & 1 } else { 1 })
                };
                let w = simd_rgb::pack_5551_v(v_out, dither_en, v_dith[col], alpha_bit);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if let Some(hc) = hid_c_mut.as_deref_mut() {
                    hc[cho0 + i] = 3;
                }
                if let (Some(d_buf), Some(hd)) = (d_buf_opt.as_deref_mut(), hid_d_mut.as_deref_mut()) {
                    let zc = pixel::z_compress(scratch.hits_z[k]);
                    let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                    d_buf[off] = (dw_out >> 8) as u8;
                    d_buf[off + 1] = dw_out as u8;
                    hd[dho0 + i] = dzc_hid;
                }
                if first_hit == usize::MAX {
                    first_hit = off;
                }
                last_hit = off + 2;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let z = scratch.hits_z[k];
            let t0 = scratch.tex0[k];
            let dx = dx0 + i as i32;
            let off = i * 2;
            let col = (r0 + i) & 3;
            let alpha = if alpha_cvg {
                0xff
            } else {
                let a_base = match mode {
                    0 | 2 | 5 => t0[3],
                    4 => {
                        let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                        (t0[3] * sh3 + 0x80) >> 8
                    }
                    _ => (t0[3] * prim_a + 0x80) >> 8,
                };
                (a_base + alpha_dith[col]).min(0xff)
            };
            if alpha_test && alpha < alpha_thresh {
                continue;
            }
            let [r, g, b] = if mode != 2 && mode != 3 {
                let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                if mode == 0 {
                    [sh0, sh1, sh2]
                } else {
                    [
                        (t0[0] * sh0 + 0x80) >> 8,
                        (t0[1] * sh1 + 0x80) >> 8,
                        (t0[2] * sh2 + 0x80) >> 8,
                    ]
                }
            } else {
                [
                    clamp_9bit((((ca[0] - cb[0]) * t0[0] + 0x80) >> 8) + cb[0]),
                    clamp_9bit((((ca[1] - cb[1]) * t0[1] + 0x80) >> 8) + cb[1]),
                    clamp_9bit((((ca[2] - cb[2]) * t0[2] + 0x80) >> 8) + cb[2]),
                ]
            };
            let (mut rgb, alpha_bit) = if alpha == 0xff {
                let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                ([r, g, b], ab)
            } else {
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let a0_b = alpha >> 3;
                let b_mul = ((!alpha & 0xff) >> 3) + 1;
                (
                    [
                        ((r * a0_b + mr * b_mul) >> 5) & 0xff,
                        ((g * a0_b + mg * b_mul) >> 5) & 0xff,
                        ((b * a0_b + mb * b_mul) >> 5) & 0xff,
                    ],
                    if save_cvg { cw & 1 } else { 1 },
                )
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if let Some(hc) = hid_c_mut.as_deref_mut() {
                hc[cho0 + i] = 3;
            }
            if let (Some(d_buf), Some(hd)) = (d_buf_opt.as_deref_mut(), hid_d_mut.as_deref_mut()) {
                let zc = pixel::z_compress(z);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                d_buf[off] = (dw_out >> 8) as u8;
                d_buf[off + 1] = dw_out as u8;
                hd[dho0 + i] = dzc_hid;
            }
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        if z_upd {
            dirty.mark(d_start + first_hit, last_hit - first_hit);
        }
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for Banjo-Kazooie's 2-cycle untextured Gouraud
/// sky/background mode (`c0=[6,3,5,3]`, `c1=[0,>=8,4,7]`, identity blenders, 19.5% of Banjo).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_banjo_sky(
    ctx: &Ctx,
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    rgb_dith: &[i32; 4],
) -> bool {
    let first = c_row + ix0 as usize;
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = first * 2;
    let c_end = c_start + count * 2;
    let c_buf = &mut ram[c_start..c_end];

    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dither_en = ctx.dither_en;
    let p = ctx.consts[0][3];
    let e = ctx.consts[0][2];
    let se = |v: i32| (((v - 0x80) << 23) >> 23) + 0x80;
    let k0 = se((((0x100 - p[0]) * e[0] + 0x80) >> 8) + p[0]);
    let k1 = se((((0x100 - p[1]) * e[1] + 0x80) >> 8) + p[1]);
    let k2 = se((((0x100 - p[2]) * e[2] + 0x80) >> 8) + p[2]);

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_dr = simd_rgb::load4([dr0, dr1, dr2, 0]);
        let v_k = simd_rgb::load4([k0, k1, k2, 0]);
        let mut v_raw = i32x4_add(simd_rgb::load4(sp.rgba), i32x4_mul(v_dr, i32x4_splat(dx0)));
        for i in 0..count {
            let v_sh = simd_rgb::shade_raw(v_raw);
            v_raw = i32x4_add(v_raw, v_dr);
            let v_rgb = simd_rgb::clamp_9bit(simd_rgb::mul_round8(v_k, v_sh));
            let w = simd_rgb::pack_5551(v_rgb, dither_en, rgb_dith[(r0 + i) & 3], 1);
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for i in 0..count {
        let dx = dx0 + i as i32;
        let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
        let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
        let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
        let mut rgb = [
            clamp_9bit((k0 * sh0 + 0x80) >> 8),
            clamp_9bit((k1 * sh1 + 0x80) >> 8),
            clamp_9bit((k2 * sh2 + 0x80) >> 8),
        ];
        if dither_en {
            rgb = pixel::rgb_dither(rgb, rgb_dith[(r0 + i) & 3]);
        }
        let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
        let off = i * 2;
        c_buf[off] = (w >> 8) as u8;
        c_buf[off + 1] = w as u8;
    }

    hidden.set_range(first, first + count, 3);
    dirty.mark(c_start, count * 2);
    true
}

/// Compact `#[inline(never)]` interior kernel for DKR's 2-cycle fogged Z-buffered 3D mode
/// (`c0 = tex0 * shade`, `c1 = (const - c0) * const_a + c0`, `m0 = [3, 2, 0, 0]` fog blend,
/// `m1[0] = 0`, 30.3% of DKR + 4P split-screen track). Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_dkr_fog(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    mode: u8,
    has_z: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;

    let (hid_c, mut hid_d_opt) = if has_z {
        let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
            return false;
        };
        (hc, Some(hd))
    } else {
        (hidden.page_mut(c_page), None)
    };
    let (c_buf, mut d_buf_opt) = if has_z {
        if c_end <= d_start {
            let (lo, hi) = ram.split_at_mut(d_start);
            (&mut lo[c_start..c_end], Some(&mut hi[..bytes]))
        } else if d_end <= c_start {
            let (lo, hi) = ram.split_at_mut(c_start);
            (&mut hi[..bytes], Some(&mut lo[d_start..d_end]))
        } else {
            return false;
        }
    } else {
        (&mut ram[c_start..c_end], None)
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let ec = if (mode == 1 || mode == 5) && ctx.comb[1][0] == 0 {
        ctx.consts[1][2]
    } else if mode == 2 || mode == 3 {
        ctx.consts[0][3]
    } else {
        ctx.consts[1][0]
    };
    let ea = if mode == 2 {
        ctx.consts[0][2]
    } else if mode == 3 {
        ctx.consts[1][0]
    } else {
        ctx.consts[1][2]
    };
    let fog = ctx.fog;
    let fog_a0 = fog[3] >> 3;
    let fog_bmul = ((!fog[3] & 0xff) >> 3) + 1;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let chunk_len = end - base;
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, dz, dx0, base, end, persp, const_w, row_rcp,
            has_z, has_z, false, 0, d_buf_opt.as_deref().unwrap_or(&[]), &DEFAULT_HIDDEN_PAGE, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        let chunk_first = scratch.hits_i[0] as usize * 2;
        if first_hit == usize::MAX {
            first_hit = chunk_first;
        }
        last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_ec = simd_rgb::load4(ec);
            let v_ea = simd_rgb::load4(ea);
            let v_fog = simd_rgb::load4(fog);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, chunk_len);
            let full_chunk = n == chunk_len;
            if full_chunk {
                hid_c[cho0 + base..cho0 + end].fill(3);
                if let Some(hid_d) = hid_d_opt.as_deref_mut() {
                    hid_d[dho0 + base..dho0 + end].fill(dzc_hid);
                }
            }
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let v_t0 = simd_rgb::load4(scratch.tex0[k]);
                let dx = dx0 + i as i32;
                let off = i * 2;
                let v_sh = if fast_shade {
                    std::arch::wasm32::u32x4_shr(
                        std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                        16,
                    )
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let col = (r0 + i) & 3;
                let v_rgb = if mode == 2 {
                    let v_c0 = simd_rgb::lerp8(v_t0, v_ec, v_ea);
                    simd_rgb::mul_round8(v_c0, v_sh)
                } else if mode == 3 {
                    let v_sh3 = std::arch::wasm32::i32x4_shuffle::<3, 3, 3, 3>(v_sh, v_sh);
                    let v_c0 = simd_rgb::lerp8(v_t0, v_ec, v_sh3);
                    simd_rgb::lerp8(v_ea, v_c0, v_sh)
                } else if mode == 4 {
                    let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                    let v_p = simd_rgb::mul_round8(v_t0, v_sh);
                    let sa = (sh3 + alpha_dith[col]).min(0xff);
                    let a0 = sa >> 3;
                    let b_mul = ((!sa & 0xff) >> 3) + 1;
                    simd_rgb::blend5(v_p, a0, v_fog, b_mul)
                } else if mode == 5 {
                    let v_p = simd_rgb::mul_round8(simd_rgb::mul_round8(v_t0, v_sh), v_ec);
                    if fog_a0 == 0 {
                        v_p
                    } else {
                        simd_rgb::blend5(v_fog, fog_a0, v_p, fog_bmul)
                    }
                } else {
                    let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                    let v_c0 = simd_rgb::mul_round8(v_t0, v_sh);
                    let v_p = if mode == 0 {
                        simd_rgb::lerp8(v_ec, v_c0, v_ea)
                    } else {
                        simd_rgb::mul_round8(v_c0, v_ec)
                    };
                    let sa = (sh3 + alpha_dith[col]).min(0xff);
                    let a0 = sa >> 3;
                    let b_mul = ((!sa & 0xff) >> 3) + 1;
                    simd_rgb::blend5(v_fog, a0, v_p, b_mul)
                };
                let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[col], 1);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if !full_chunk {
                    hid_c[cho0 + i] = 3;
                }
            }
            if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                if full_chunk {
                    pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut d_buf[base * 2..end * 2], dzc_lo);
                } else {
                    for k in 0..n {
                        let i = scratch.hits_i[k] as usize;
                        let off = i * 2;
                        let zc = pixel::z_compress(scratch.hits_z[k]);
                        let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                        d_buf[off] = (dw_out >> 8) as u8;
                        d_buf[off + 1] = dw_out as u8;
                        hid_d[dho0 + i] = dzc_hid;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
        let _ = chunk_len;
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let z = scratch.hits_z[k];
            let t0 = scratch.tex0[k];
            let dx = dx0 + i as i32;
            let off = i * 2;
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let col = (r0 + i) & 3;
            let mut rgb = if mode == 2 {
                let c0_r = (((t0[0] - ec[0]) * ea[0] + 0x80) >> 8) + ec[0];
                let c0_g = (((t0[1] - ec[1]) * ea[1] + 0x80) >> 8) + ec[1];
                let c0_b = (((t0[2] - ec[2]) * ea[2] + 0x80) >> 8) + ec[2];
                [
                    clamp_9bit((c0_r * sh0 + 0x80) >> 8),
                    clamp_9bit((c0_g * sh1 + 0x80) >> 8),
                    clamp_9bit((c0_b * sh2 + 0x80) >> 8),
                ]
            } else if mode == 3 {
                let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let c0_r = (((t0[0] - ec[0]) * sh3 + 0x80) >> 8) + ec[0];
                let c0_g = (((t0[1] - ec[1]) * sh3 + 0x80) >> 8) + ec[1];
                let c0_b = (((t0[2] - ec[2]) * sh3 + 0x80) >> 8) + ec[2];
                [
                    (((ea[0] - c0_r) * sh0 + 0x80) >> 8) + c0_r,
                    (((ea[1] - c0_g) * sh1 + 0x80) >> 8) + c0_g,
                    (((ea[2] - c0_b) * sh2 + 0x80) >> 8) + c0_b,
                ]
            } else if mode == 4 {
                let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let pr = (t0[0] * sh0 + 0x80) >> 8;
                let pg = (t0[1] * sh1 + 0x80) >> 8;
                let pb = (t0[2] * sh2 + 0x80) >> 8;
                let sa = (sh3 + alpha_dith[col]).min(0xff);
                let a0 = sa >> 3;
                let b_mul = ((!sa & 0xff) >> 3) + 1;
                [
                    ((pr * a0 + fog[0] * b_mul) >> 5) & 0xff,
                    ((pg * a0 + fog[1] * b_mul) >> 5) & 0xff,
                    ((pb * a0 + fog[2] * b_mul) >> 5) & 0xff,
                ]
            } else if mode == 5 {
                let c0_r = (t0[0] * sh0 + 0x80) >> 8;
                let c0_g = (t0[1] * sh1 + 0x80) >> 8;
                let c0_b = (t0[2] * sh2 + 0x80) >> 8;
                let pr = (c0_r * ec[0] + 0x80) >> 8;
                let pg = (c0_g * ec[1] + 0x80) >> 8;
                let pb = (c0_b * ec[2] + 0x80) >> 8;
                if fog_a0 == 0 {
                    [pr, pg, pb]
                } else {
                    [
                        ((fog[0] * fog_a0 + pr * fog_bmul) >> 5) & 0xff,
                        ((fog[1] * fog_a0 + pg * fog_bmul) >> 5) & 0xff,
                        ((fog[2] * fog_a0 + pb * fog_bmul) >> 5) & 0xff,
                    ]
                }
            } else {
                let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let c0_r = (t0[0] * sh0 + 0x80) >> 8;
                let c0_g = (t0[1] * sh1 + 0x80) >> 8;
                let c0_b = (t0[2] * sh2 + 0x80) >> 8;
                let (pr, pg, pb) = if mode == 0 {
                    (
                        clamp_9bit((((ec[0] - c0_r) * ea[0] + 0x80) >> 8) + c0_r),
                        clamp_9bit((((ec[1] - c0_g) * ea[1] + 0x80) >> 8) + c0_g),
                        clamp_9bit((((ec[2] - c0_b) * ea[2] + 0x80) >> 8) + c0_b),
                    )
                } else {
                    (
                        (c0_r * ec[0] + 0x80) >> 8,
                        (c0_g * ec[1] + 0x80) >> 8,
                        (c0_b * ec[2] + 0x80) >> 8,
                    )
                };
                let sa = (sh3 + alpha_dith[col]).min(0xff);
                let a0 = sa >> 3;
                let b_mul = ((!sa & 0xff) >> 3) + 1;
                [
                    ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                    ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                    ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
                ]
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[cho0 + i] = 3;
            if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                let zc = pixel::z_compress(z);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                d_buf[off] = (dw_out >> 8) as u8;
                d_buf[off + 1] = dw_out as u8;
                hid_d[dho0 + i] = dzc_hid;
            }
        }
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        if has_z {
            dirty.mark(d_start + first_hit, last_hit - first_hit);
        }
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for Zelda OoT's 2-cycle fogged dual-texture opaque
/// 3D mode (`c0 = lerp(t0, t1, k)`, `c1 = c0 * shade`, `m0 = [3,2,0,0]` fog, `m1[0] = 0`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_zelda_tex2_fog_z(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;

    let Some((hid_c, hid_d)) = hidden.two_pages_mut(c_page, d_page) else {
        return false;
    };
    let (c_buf, d_buf) = if c_end <= d_start {
        let (lo, hi) = ram.split_at_mut(d_start);
        (&mut lo[c_start..c_end], &mut hi[..bytes])
    } else if d_end <= c_start {
        let (lo, hi) = ram.split_at_mut(c_start);
        (&mut hi[..bytes], &mut lo[d_start..d_end])
    } else {
        return false;
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let tile1 = &ctx.tiles[((setup.tile + 1) & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let c0_m = ctx.consts[0][2];
    let fog = ctx.fog;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, dz, dx0, base, end, persp, const_w, row_rcp,
            true, true, false, 0, d_buf, &DEFAULT_HIDDEN_PAGE, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        texture::sample_span_rgba(ctx, tile1, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex1[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_m = simd_rgb::load4(c0_m);
            let v_fog = simd_rgb::load4(fog);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let full_chunk = n == (end - base);
            let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, end - base);
            if full_chunk {
                hid_c[cho0 + base..cho0 + end].fill(3);
                hid_d[dho0 + base..dho0 + end].fill(dzc_hid);
            }
            let chunk_first = scratch.hits_i[0] as usize * 2;
            if first_hit == usize::MAX {
                first_hit = chunk_first;
            }
            last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let v_t0 = simd_rgb::load4(scratch.tex0[k]);
                let v_t1 = simd_rgb::load4(scratch.tex1[k]);
                let dx = dx0 + i as i32;
                let off = i * 2;
                let v_sh = if fast_shade {
                    std::arch::wasm32::u32x4_shr(
                        std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                        16,
                    )
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let v_c0 = simd_rgb::lerp8(v_t1, v_t0, v_m);
                let v_p = simd_rgb::mul_round8(v_c0, v_sh);
                let col = (r0 + i) & 3;
                let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                let sa = (sh3 + alpha_dith[col]).min(0xff);
                let a0 = sa >> 3;
                let b_mul = ((!sa & 0xff) >> 3) + 1;
                let v_rgb = simd_rgb::blend5(v_fog, a0, v_p, b_mul);
                let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[col], 1);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if !full_chunk {
                    hid_c[cho0 + i] = 3;
                }
            }
            if full_chunk {
                pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut d_buf[base * 2..end * 2], dzc_lo);
            } else {
                for k in 0..n {
                    let i = scratch.hits_i[k] as usize;
                    let off = i * 2;
                    let zc = pixel::z_compress(scratch.hits_z[k]);
                    let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                    d_buf[off] = (dw_out >> 8) as u8;
                    d_buf[off + 1] = dw_out as u8;
                    hid_d[dho0 + i] = dzc_hid;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let z = scratch.hits_z[k];
            let t0 = scratch.tex0[k];
            let t1 = scratch.tex1[k];
            let dx = dx0 + i as i32;
            let off = i * 2;
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let c0_r = (((t1[0] - t0[0]) * c0_m[0] + 0x80) >> 8) + t0[0];
            let c0_g = (((t1[1] - t0[1]) * c0_m[1] + 0x80) >> 8) + t0[1];
            let c0_b = (((t1[2] - t0[2]) * c0_m[2] + 0x80) >> 8) + t0[2];
            let pr = clamp_9bit((c0_r * sh0 + 0x80) >> 8);
            let pg = clamp_9bit((c0_g * sh1 + 0x80) >> 8);
            let pb = clamp_9bit((c0_b * sh2 + 0x80) >> 8);
            let col = (r0 + i) & 3;
            let sa = (sh3 + alpha_dith[col]).min(0xff);
            let a0 = sa >> 3;
            let b_mul = ((!sa & 0xff) >> 3) + 1;
            let mut rgb = [
                ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
            ];
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[cho0 + i] = 3;
            let zc = pixel::z_compress(z);
            let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
            d_buf[off] = (dw_out >> 8) as u8;
            d_buf[off + 1] = dw_out as u8;
            hid_d[dho0 + i] = dzc_hid;
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        dirty.mark(d_start + first_hit, last_hit - first_hit);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 2-cycle trilinear mipmap + Gouraud + Fog
/// (`lerp(texel0, texel1, lod_frac) * shade`, `m0=[3,2,0,0]` or `[3,1,0,0]`, opaque interior).
/// Covers ~75% of GoldenEye 007 / Perfect Dark 3D world pixels. Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_trilinear_fog_z(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    y: i32,
    prim_index: u32,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    fog_mode: u8,
    has_z: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;

    let (hid_c, mut hid_d_opt) = if has_z {
        let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
            return false;
        };
        (hc, Some(hd))
    } else {
        (hidden.page_mut(c_page), None)
    };
    let (c_buf, mut d_buf_opt) = if has_z {
        if c_end <= d_start {
            let (lo, hi) = ram.split_at_mut(d_start);
            (&mut lo[c_start..c_end], Some(&mut hi[..bytes]))
        } else if d_end <= c_start {
            let (lo, hi) = ram.split_at_mut(c_start);
            (&mut hi[..bytes], Some(&mut lo[d_start..d_end]))
        } else {
            return false;
        }
    } else {
        (&mut ram[c_start..c_end], None)
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let dither_en = ctx.dither_en;
    let alpha_noise = fog_mode == 0 && (ctx.dither & 3) == 2;
    let fog = ctx.fog;
    let fog_a0 = fog[3] >> 3;
    let fog_bmul = ((!fog[3] & 0xff) >> 3) + 1;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let mut lod_step = LodStepper::new(ctx, setup, attr, sp, false);

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_z_pass(
            sp.stzw[2], dz, dx0, base, end, has_z, has_z, false, 0,
            d_buf_opt.as_deref().unwrap_or(&[]), &DEFAULT_HIDDEN_PAGE, 0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        let meta = lod_step.compute_batch(n, dx0, true, true, scratch);
        let all_same_tile = sample_trilinear_batch(ctx, tmem, n, &meta, true, true, scratch);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_fog = simd_rgb::load4(fog);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let full_chunk = n == (end - base);
            let v_start = i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, end - base);
            if full_chunk {
                hid_c[cho0 + base..cho0 + end].fill(3);
                if let Some(hid_d) = hid_d_opt.as_deref_mut() {
                    hid_d[dho0 + base..dho0 + end].fill(dzc_hid);
                }
            }
            let chunk_first = scratch.hits_i[0] as usize * 2;
            if first_hit == usize::MAX {
                first_hit = chunk_first;
            }
            last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let dx = dx0 + i as i32;
                let off = i * 2;
                let v_t0 = simd_rgb::load4(scratch.tex0[k]);
                let v_c0 = if all_same_tile {
                    v_t0
                } else {
                    let lod = scratch.hits_lod[k];
                    if lod == 0 {
                        v_t0
                    } else {
                        let v_t1 = simd_rgb::load4(scratch.tex1[k]);
                        simd_rgb::lerp8(v_t1, v_t0, i32x4_splat(lod))
                    }
                };
                let v_sh = if fast_shade {
                    u32x4_shr(i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx))), 16)
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let v_p = simd_rgb::mul_round8(v_c0, v_sh);
                let col = (r0 + i) & 3;
                let v_rgb = if fog_mode == 2 {
                    v_p
                } else {
                    let (a0, b_mul) = if fog_mode == 1 {
                        (fog_a0, fog_bmul)
                    } else {
                        let sh3 = i32x4_extract_lane::<3>(v_sh);
                        let sa = if alpha_noise {
                            if (sh3 & 7) != 0 && sh3 < 0xf8 {
                                let ad = (reseed_noise((ix0 + i as i32) as u32, y as u32, prim_index) & 7) as i32;
                                (sh3 + ad).min(0xff)
                            } else {
                                sh3
                            }
                        } else {
                            (sh3 + alpha_dith[col]).min(0xff)
                        };
                        (sa >> 3, ((!sa & 0xff) >> 3) + 1)
                    };
                    if a0 == 0 {
                        v_p
                    } else {
                        simd_rgb::blend5(v_fog, a0, v_p, b_mul)
                    }
                };
                let w = simd_rgb::pack_5551_v(v_rgb, dither_en, v_dith[col], 1);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if !full_chunk {
                    hid_c[cho0 + i] = 3;
                }
            }
            if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                if full_chunk {
                    pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut d_buf[base * 2..end * 2], dzc_lo);
                } else {
                    for k in 0..n {
                        let i = scratch.hits_i[k] as usize;
                        let off = i * 2;
                        let zc = pixel::z_compress(scratch.hits_z[k]);
                        let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                        d_buf[off] = (dw_out >> 8) as u8;
                        d_buf[off + 1] = dw_out as u8;
                        hid_d[dho0 + i] = dzc_hid;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let dx = dx0 + i as i32;
            let off = i * 2;
            let t0 = scratch.tex0[k];
            let (c0_r, c0_g, c0_b) = if all_same_tile {
                (t0[0], t0[1], t0[2])
            } else {
                let t1 = scratch.tex1[k];
                let lod = scratch.hits_lod[k];
                (
                    (((t1[0] - t0[0]) * lod + 0x80) >> 8) + t0[0],
                    (((t1[1] - t0[1]) * lod + 0x80) >> 8) + t0[1],
                    (((t1[2] - t0[2]) * lod + 0x80) >> 8) + t0[2],
                )
            };
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let pr = (c0_r * sh0 + 0x80) >> 8;
            let pg = (c0_g * sh1 + 0x80) >> 8;
            let pb = (c0_b * sh2 + 0x80) >> 8;
            let col = (r0 + i) & 3;
            let mut rgb = if fog_mode == 2 {
                [pr, pg, pb]
            } else {
                let (a0, b_mul) = if fog_mode == 1 {
                    (fog_a0, fog_bmul)
                } else {
                    let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                    let sa = if alpha_noise {
                        if (sh3 & 7) != 0 && sh3 < 0xf8 {
                            let ad = (reseed_noise((ix0 + i as i32) as u32, y as u32, prim_index) & 7) as i32;
                            (sh3 + ad).min(0xff)
                        } else {
                            sh3
                        }
                    } else {
                        (sh3 + alpha_dith[col]).min(0xff)
                    };
                    (sa >> 3, ((!sa & 0xff) >> 3) + 1)
                };
                if a0 == 0 {
                    [pr, pg, pb]
                } else {
                    [
                        ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                        ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                        ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
                    ]
                }
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[cho0 + i] = 3;
            if let (Some(d_buf), Some(hid_d)) = (d_buf_opt.as_deref_mut(), hid_d_opt.as_deref_mut()) {
                let zc = pixel::z_compress(scratch.hits_z[k]);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                d_buf[off] = (dw_out >> 8) as u8;
                d_buf[off + 1] = dw_out as u8;
                hid_d[dho0 + i] = dzc_hid;
            }
            if first_hit == usize::MAX {
                first_hit = off;
            }
            last_hit = off + 2;
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        if has_z {
            dirty.mark(d_start + first_hit, last_hit - first_hit);
        }
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 2-cycle trilinear mipmap + Gouraud + Fog +
/// XLU/Decal (`m0=[3,2|1,0,0]`, `m1=[0,0,1,0]`, `z_compare=true, z_update=false`, `z_mode=0|2|3`).
/// Covers GoldenEye 007 / Perfect Dark translucent & decal 3D surfaces. Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_trilinear_xlu_z(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    y: i32,
    prim_index: u32,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    fog_mode: u8,
    decal: bool,
    alpha_mul_shade: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;
    let save_cvg = ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);

    let (mut hid_c_opt, hid_d_ref): (Option<&mut [u8; HPAGE]>, &[u8; HPAGE]) = if decal {
        if save_cvg {
            (None, hidden.page(d_page).unwrap_or(&DEFAULT_HIDDEN_PAGE))
        } else {
            let Some((hc, hd)) = hidden.page_mut_and_ref(c_page, d_page) else {
                return false;
            };
            (Some(hc), hd)
        }
    } else if !save_cvg {
        (Some(hidden.page_mut(c_page)), &DEFAULT_HIDDEN_PAGE)
    } else {
        (None, &DEFAULT_HIDDEN_PAGE)
    };
    let (c_buf, d_buf) = if c_end <= d_start {
        let (lo, hi) = ram.split_at_mut(d_start);
        (&mut lo[c_start..c_end], &hi[..bytes])
    } else if d_end <= c_start {
        let (lo, hi) = ram.split_at_mut(c_start);
        (&mut hi[..bytes], &lo[d_start..d_end])
    } else {
        return false;
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dz = attr.dstzw_dx[2];
    let ctx_dz = ctx.dz;
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let dither_en = ctx.dither_en;
    let alpha_cvg = ctx.alpha_cvg_select;
    let alpha_noise = (ctx.dither & 3) == 2;
    let fog = ctx.fog;
    let fog_a0 = fog[3] >> 3;
    let fog_bmul = ((!fog[3] & 0xff) >> 3) + 1;
    let a_mul_k = ctx.consts[1][2][3];
    let a_add_k = ctx.consts[1][3][3];
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let mut lod_step = LodStepper::new(ctx, setup, attr, sp, false);

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_z_pass(
            sp.stzw[2], dz, dx0, base, end, true, true, decal, ctx_dz,
            d_buf, hid_d_ref, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        let meta = lod_step.compute_batch(n, dx0, true, true, scratch);
        let all_same_tile = sample_trilinear_batch(ctx, tmem, n, &meta, true, true, scratch);
        let chunk_first = scratch.hits_i[0] as usize * 2;
        if first_hit == usize::MAX {
            first_hit = chunk_first;
        }
        last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_fog = simd_rgb::load4(fog);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, end - base);
            let full_chunk = n == (end - base);
            if full_chunk {
                if let Some(hc) = hid_c_opt.as_deref_mut() {
                    hc[cho0 + base..cho0 + end].fill(3);
                }
            }
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let dx = dx0 + i as i32;
                let off = i * 2;
                let v_t0 = simd_rgb::load4(scratch.tex0[k]);
                let v_c0 = if all_same_tile {
                    v_t0
                } else {
                    let lod = scratch.hits_lod[k];
                    if lod == 0 {
                        v_t0
                    } else {
                        let v_t1 = simd_rgb::load4(scratch.tex1[k]);
                        simd_rgb::lerp8(v_t1, v_t0, std::arch::wasm32::i32x4_splat(lod))
                    }
                };
                let v_sh = if fast_shade {
                    std::arch::wasm32::u32x4_shr(
                        std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                        16,
                    )
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let v_p = simd_rgb::mul_round8(v_c0, v_sh);
                let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                let c0_a = std::arch::wasm32::i32x4_extract_lane::<3>(v_c0);
                let col = (r0 + i) & 3;
                let a_exp = if alpha_cvg {
                    0xff
                } else {
                    let mul_a = if alpha_mul_shade { sh3 } else { a_mul_k };
                    let a_clamped = clamp_9bit(((c0_a * mul_a + 0x80) >> 8) + a_add_k);
                    a_clamped + ((a_clamped + 1) >> 8)
                };
                let need_n = alpha_noise
                    && ((fog_mode == 0 && (sh3 & 7) != 0 && sh3 < 0xf8)
                        || (!alpha_cvg && a_exp < 0xff && ((a_exp & 7) != 0 || a_exp >= 0xf8)));
                let ad = if alpha_noise {
                    if need_n {
                        (reseed_noise((ix0 + i as i32) as u32, y as u32, prim_index) & 7) as i32
                    } else {
                        0
                    }
                } else {
                    alpha_dith[col]
                };
                let (a0, b_mul) = if fog_mode == 1 {
                    (fog_a0, fog_bmul)
                } else {
                    let sa = (sh3 + ad).min(0xff);
                    (sa >> 3, ((!sa & 0xff) >> 3) + 1)
                };
                let v_fogged = if a0 == 0 { v_p } else { simd_rgb::blend5(v_fog, a0, v_p, b_mul) };
                let alpha = if alpha_cvg { 0xff } else { (a_exp + ad).clamp(0, 0xff) };
                let (v_out, alpha_bit) = if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    (v_fogged, ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = simd_rgb::load4([
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    ]);
                    let a0_b = alpha >> 3;
                    let b_mul_b = ((!alpha & 0xff) >> 3) + 1;
                    (simd_rgb::blend5(v_fogged, a0_b, v_mem, b_mul_b), if save_cvg { cw & 1 } else { 1 })
                };
                let w = simd_rgb::pack_5551_v(v_out, dither_en, v_dith[col], alpha_bit);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if !full_chunk {
                    if let Some(hc) = hid_c_opt.as_deref_mut() {
                        hc[cho0 + i] = 3;
                    }
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let dx = dx0 + i as i32;
            let off = i * 2;
            let t0 = scratch.tex0[k];
            let (c0_r, c0_g, c0_b, c0_a) = if all_same_tile {
                (t0[0], t0[1], t0[2], t0[3])
            } else {
                let t1 = scratch.tex1[k];
                let lod = scratch.hits_lod[k];
                (
                    (((t1[0] - t0[0]) * lod + 0x80) >> 8) + t0[0],
                    (((t1[1] - t0[1]) * lod + 0x80) >> 8) + t0[1],
                    (((t1[2] - t0[2]) * lod + 0x80) >> 8) + t0[2],
                    (((t1[3] - t0[3]) * lod + 0x80) >> 8) + t0[3],
                )
            };
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let pr = (c0_r * sh0 + 0x80) >> 8;
            let pg = (c0_g * sh1 + 0x80) >> 8;
            let pb = (c0_b * sh2 + 0x80) >> 8;
            let col = (r0 + i) & 3;
            let a_exp = if alpha_cvg {
                0xff
            } else {
                let mul_a = if alpha_mul_shade { sh3 } else { a_mul_k };
                let a_clamped = clamp_9bit(((c0_a * mul_a + 0x80) >> 8) + a_add_k);
                a_clamped + ((a_clamped + 1) >> 8)
            };
            let need_n = alpha_noise
                && ((fog_mode == 0 && (sh3 & 7) != 0 && sh3 < 0xf8)
                    || (!alpha_cvg && a_exp < 0xff && ((a_exp & 7) != 0 || a_exp >= 0xf8)));
            let ad = if alpha_noise {
                if need_n {
                    (reseed_noise((ix0 + i as i32) as u32, y as u32, prim_index) & 7) as i32
                } else {
                    0
                }
            } else {
                alpha_dith[col]
            };
            let (a0, b_mul) = if fog_mode == 1 {
                (fog_a0, fog_bmul)
            } else {
                let sa = (sh3 + ad).min(0xff);
                (sa >> 3, ((!sa & 0xff) >> 3) + 1)
            };
            let (fr, fg, fb) = if a0 == 0 {
                (pr, pg, pb)
            } else {
                (
                    ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                    ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                    ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
                )
            };
            let alpha = if alpha_cvg { 0xff } else { (a_exp + ad).clamp(0, 0xff) };
            let (mut rgb, alpha_bit) = if alpha == 0xff {
                let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                ([fr, fg, fb], ab)
            } else {
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let a0_b = alpha >> 3;
                let b_mul_b = ((!alpha & 0xff) >> 3) + 1;
                (
                    [
                        ((fr * a0_b + mr * b_mul_b) >> 5) & 0xff,
                        ((fg * a0_b + mg * b_mul_b) >> 5) & 0xff,
                        ((fb * a0_b + mb * b_mul_b) >> 5) & 0xff,
                    ],
                    if save_cvg { cw & 1 } else { 1 },
                )
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if let Some(hc) = hid_c_opt.as_deref_mut() {
                hc[cho0 + i] = 3;
            }
        }
        base = end;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle non-Z textured sky/cloud lerp
/// (`lerp(env/prim, shade, texel0)`, opaque interior, GoldenEye sky 14.2% px).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_sky_lerp_noz(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    c_page: usize,
    rgb_dith: &[i32; 4],
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_buf = &mut ram[c_start..c_start + count * 2];
    let hid_c = hidden.page_mut(c_page);
    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let k_col = ctx.consts[1][1];
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, 0, dx0, base, end, persp, const_w, row_rcp,
            false, false, false, 0, &[], &DEFAULT_HIDDEN_PAGE, 0, scratch,
        );
        texture::sample_span_rgba(ctx, tile, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, 0]);
            let v_k = simd_rgb::load4(k_col);
            for k in 0..n {
                let i = base + k;
                let dx = dx0 + i as i32;
                let v_sh = simd_rgb::shade(v_rgba, v_dr, dx);
                let v_t0 = simd_rgb::load4(scratch.tex0[k]);
                let v_rgb = simd_rgb::lerp8(v_sh, v_k, v_t0);
                let w = simd_rgb::pack_5551(v_rgb, dither_en, rgb_dith[(r0 + i) & 3], 1);
                let off = i * 2;
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                hid_c[cho0 + i] = 3;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = base + k;
            let dx = dx0 + i as i32;
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let t0 = scratch.tex0[k];
            let mut rgb = [
                (((sh0 - k_col[0]) * t0[0] + 0x80) >> 8) + k_col[0],
                (((sh1 - k_col[1]) * t0[1] + 0x80) >> 8) + k_col[1],
                (((sh2 - k_col[2]) * t0[2] + 0x80) >> 8) + k_col[2],
            ];
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[(r0 + i) & 3]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            hid_c[cho0 + i] = 3;
        }
        base = end;
    }
    dirty.mark(c_start, count * 2);
    true
}

/// Compact `#[inline(never)]` interior kernel for 2-cycle untextured Gouraud + Fog spans
/// (`SHADE`, `m0=[3,2,0,0]` or `[3,1,0,0]`, Z-buffered opaque).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_shade_fog_z(
    ctx: &Ctx,
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    attr: &Attr,
    sp: &Span,
    y: i32,
    prim_index: u32,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    fog_mode: u8,
    dith_row: &([i32; 4], [i32; 4]),
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;

    let Some((hid_c, hid_d)) = hidden.two_pages_mut(c_page, d_page) else {
        return false;
    };
    let (c_buf, d_buf) = if c_end <= d_start {
        let (lo, hi) = ram.split_at_mut(d_start);
        (&mut lo[c_start..c_end], &mut hi[..bytes])
    } else if d_end <= c_start {
        let (lo, hi) = ram.split_at_mut(c_start);
        (&mut hi[..bytes], &mut lo[d_start..d_end])
    } else {
        return false;
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dz = attr.dstzw_dx[2];
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let dither_en = ctx.dither_en;
    let alpha_noise = fog_mode == 0 && (ctx.dither & 3) == 2;
    let fog = ctx.fog;
    let fog_a0 = fog[3] >> 3;
    let fog_bmul = ((!fog[3] & 0xff) >> 3) + 1;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let v_rgba = simd_rgb::load4(sp.rgba);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let v_fog = simd_rgb::load4(fog);

    for i in 0..count {
        let dx = dx0 + i as i32;
        let off = i * 2;
        let z = clamp_z(((sp.stzw[2].wrapping_add(dz.wrapping_mul(dx)) >> 10) << 2) >> 5);
        let dw = u32::from(d_buf[off]) << 8 | u32::from(d_buf[off + 1]);
        let cur_depth = (dw >> 2) as i32;
        if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
            continue;
        }
        let col = (r0 + i) & 3;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let w = {
            let v_sh = simd_rgb::shade(v_rgba, v_dr, dx);
            let (a0, b_mul) = if fog_mode == 1 {
                (fog_a0, fog_bmul)
            } else {
                let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                let sa = if alpha_noise {
                    if (sh3 & 7) != 0 && sh3 < 0xf8 {
                        let ad = (reseed_noise((ix0 + i as i32) as u32, y as u32, prim_index) & 7) as i32;
                        (sh3 + ad).min(0xff)
                    } else {
                        sh3
                    }
                } else {
                    (sh3 + alpha_dith[col]).min(0xff)
                };
                (sa >> 3, ((!sa & 0xff) >> 3) + 1)
            };
            let v_rgb = if a0 == 0 { v_sh } else { simd_rgb::blend5(v_fog, a0, v_sh, b_mul) };
            simd_rgb::pack_5551(v_rgb, dither_en, rgb_dith[col], 1)
        };
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        let w = {
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let (a0, b_mul) = if fog_mode == 1 {
                (fog_a0, fog_bmul)
            } else {
                let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                let sa = if alpha_noise {
                    if (sh3 & 7) != 0 && sh3 < 0xf8 {
                        let ad = (reseed_noise((ix0 + i as i32) as u32, y as u32, prim_index) & 7) as i32;
                        (sh3 + ad).min(0xff)
                    } else {
                        sh3
                    }
                } else {
                    (sh3 + alpha_dith[col]).min(0xff)
                };
                (sa >> 3, ((!sa & 0xff) >> 3) + 1)
            };
            let mut rgb = [
                ((fog[0] * a0 + sh0 * b_mul) >> 5) & 0xff,
                ((fog[1] * a0 + sh1 * b_mul) >> 5) & 0xff,
                ((fog[2] * a0 + sh2 * b_mul) >> 5) & 0xff,
            ];
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1
        };
        c_buf[off] = (w >> 8) as u8;
        c_buf[off + 1] = w as u8;
        hid_c[cho0 + i] = 3;
        let zc = pixel::z_compress(z);
        let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
        d_buf[off] = (dw_out >> 8) as u8;
        d_buf[off + 1] = dw_out as u8;
        hid_d[dho0 + i] = dzc_hid;
        if first_hit == usize::MAX {
            first_hit = off;
        }
        last_hit = off + 2;
    }

    if last_hit > 0 {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
        dirty.mark(d_start + first_hit, last_hit - first_hit);
    }
    true
}

/// Compact `#[inline(never)]` interior kernel for 1-cycle non-Z untextured Gouraud spans
/// (`SHADE`, opaque or XLU `m0=[0,0,1,0]`, SM64 1.55M px).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_1c_shade_noz(
    ctx: &Ctx,
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    c_page: usize,
    xlu: bool,
    dith_row: &([i32; 4], [i32; 4]),
) -> bool {
    let first = c_row + ix0 as usize;
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = first * 2;
    let c_end = c_start + count * 2;
    let save_cvg = xlu && ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);
    let hid_c = if !save_cvg { Some(hidden.page_mut(c_page)) } else { None };
    let c_buf = &mut ram[c_start..c_end];

    let cho0 = first & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let dither_en = ctx.dither_en;
    let alpha_cvg = ctx.alpha_cvg_select;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
        let mut v_raw = i32x4_add(simd_rgb::load4(sp.rgba), i32x4_mul(v_dr, i32x4_splat(dx0)));
        for i in 0..count {
            let v_sh = simd_rgb::shade_raw(v_raw);
            v_raw = i32x4_add(v_raw, v_dr);
            let off = i * 2;
            let col = (r0 + i) & 3;
            let (v_out, alpha_bit) = if xlu {
                let alpha = if alpha_cvg {
                    0xff
                } else {
                    (i32x4_extract_lane::<3>(v_sh) + alpha_dith[col]).min(0xff)
                };
                if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    (v_sh, ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = i32x4(
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    );
                    let a0_b = alpha >> 3;
                    let b_mul = ((!alpha & 0xff) >> 3) + 1;
                    (simd_rgb::blend5(v_sh, a0_b, v_mem, b_mul), if save_cvg { cw & 1 } else { 1 })
                }
            } else {
                (v_sh, 1)
            };
            let w = simd_rgb::pack_5551(v_out, dither_en, rgb_dith[col], alpha_bit);
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for i in 0..count {
        let dx = dx0 + i as i32;
        let off = i * 2;
        let col = (r0 + i) & 3;
        let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
        let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
        let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
        let (mut rgb, alpha_bit) = if xlu {
            let alpha = if alpha_cvg {
                0xff
            } else {
                let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
                (sh3 + alpha_dith[col]).min(0xff)
            };
            if alpha == 0xff {
                let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                ([sh0, sh1, sh2], ab)
            } else {
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let a0_b = alpha >> 3;
                let b_mul = ((!alpha & 0xff) >> 3) + 1;
                (
                    [
                        ((sh0 * a0_b + mr * b_mul) >> 5) & 0xff,
                        ((sh1 * a0_b + mg * b_mul) >> 5) & 0xff,
                        ((sh2 * a0_b + mb * b_mul) >> 5) & 0xff,
                    ],
                    if save_cvg { cw & 1 } else { 1 },
                )
            }
        } else {
            ([sh0, sh1, sh2], 1)
        };
        if dither_en {
            rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
        }
        let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
        c_buf[off] = (w >> 8) as u8;
        c_buf[off + 1] = w as u8;
    }

    if let Some(hc) = hid_c {
        hc[cho0..cho0 + count].fill(3);
    }
    dirty.mark(c_start, count * 2);
    true
}

/// Compact `#[inline(never)]` interior kernel for DKR's 2-cycle untextured sky/background
/// gradient (`c0 = lerp(shade, k0a, k0m)`, `c1 = c0 * k1m`, `m0 = [3, 2, 0, 0]` fog,
/// `m1 = [0, 3, 0, 2]` pass-through, no Z). Bit-identical to `draw_rgba5551_chunk`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_dkr_sky_noz(
    ctx: &Ctx,
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    dith_row: &([i32; 4], [i32; 4]),
) -> bool {
    let first = c_row + ix0 as usize;
    let count = (ix1 - ix0 + 1) as usize;
    let c_start = first * 2;
    let c_end = c_start + count * 2;
    let c_buf = &mut ram[c_start..c_end];

    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let dither_en = ctx.dither_en;
    let k0_a = ctx.consts[0][0];
    let k0_m = ctx.consts[0][2];
    let k1_m = ctx.consts[1][2];
    let fog = ctx.fog;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_rgba = simd_rgb::load4(sp.rgba);
        let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
        let v_k0_a = simd_rgb::load4(k0_a);
        let v_k0_m = simd_rgb::load4(k0_m);
        let v_k1_m = simd_rgb::load4(k1_m);
        let v_fog = simd_rgb::load4(fog);
        let mut v_raw = i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx0)));
        for i in 0..count {
            let v_sh = simd_rgb::shade_raw(v_raw);
            v_raw = i32x4_add(v_raw, v_dr);
            let sh3 = i32x4_extract_lane::<3>(v_sh);
            let v_c0 = simd_rgb::lerp8(v_k0_a, v_sh, v_k0_m);
            let v_p = simd_rgb::mul_round8(v_c0, v_k1_m);
            let col = (r0 + i) & 3;
            let sa = (sh3 + alpha_dith[col]).min(0xff);
            let a0 = sa >> 3;
            let v_rgb = if a0 == 0 {
                v_p
            } else {
                simd_rgb::blend5(v_fog, a0, v_p, ((!sa & 0xff) >> 3) + 1)
            };
            let w = simd_rgb::pack_5551(v_rgb, dither_en, rgb_dith[col], 1);
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut r_raw = sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx0));
        let mut g_raw = sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx0));
        let mut b_raw = sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx0));
        let mut a_raw = sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx0));
        for i in 0..count {
            let sh0 = clamp_9bit((((r_raw >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((g_raw >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((b_raw >> 14) as i16 as i32) << 2) >> 4);
            let sh3 = clamp_9bit((((a_raw >> 14) as i16 as i32) << 2) >> 4);
            r_raw = r_raw.wrapping_add(dr0);
            g_raw = g_raw.wrapping_add(dr1);
            b_raw = b_raw.wrapping_add(dr2);
            a_raw = a_raw.wrapping_add(dr3);
            let c0r = (((k0_a[0] - sh0) * k0_m[0] + 0x80) >> 8) + sh0;
            let c0g = (((k0_a[1] - sh1) * k0_m[1] + 0x80) >> 8) + sh1;
            let c0b = (((k0_a[2] - sh2) * k0_m[2] + 0x80) >> 8) + sh2;
            let pr = (c0r * k1_m[0] + 0x80) >> 8;
            let pg = (c0g * k1_m[1] + 0x80) >> 8;
            let pb = (c0b * k1_m[2] + 0x80) >> 8;
            let col = (r0 + i) & 3;
            let sa = (sh3 + alpha_dith[col]).min(0xff);
            let a0 = sa >> 3;
            let mut rgb = if a0 == 0 {
                [pr, pg, pb]
            } else {
                let b_mul = ((!sa & 0xff) >> 3) + 1;
                [
                    ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                    ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                    ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
                ]
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
            let off = i * 2;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
        }
    }

    hidden.set_range(first, first + count, 3);
    dirty.mark(c_start, count * 2);
    true
}

/// Compact `#[inline(never)]` interior kernel for DKR's 2-cycle fogged textured XLU/decal
/// surfaces (`c0 = tex0 * shade`, `c1 = lerp(c0, ec, ea)`, `c1.a = tex0.a * ea.a`,
/// `m0 = [3, 2, 0, 0]` fog, `m1 = [0, 0, 1, 0]` XLU, `z_compare && !z_update`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_2c_dkr_fog_xlu_z(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    ix0: i32,
    ix1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    decal: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let count = (ix1 - ix0 + 1) as usize;
    let bytes = count * 2;
    let c_start = (c_row + ix0 as usize) * 2;
    let c_end = c_start + bytes;
    let d_start = (d_row + ix0 as usize) * 2;
    let d_end = d_start + bytes;
    let save_cvg = ctx.image_read && matches!(ctx.cvg_mode, 1 | 3);

    let (mut hid_c_opt, hid_d_ref): (Option<&mut [u8; HPAGE]>, &[u8; HPAGE]) = if decal {
        if save_cvg {
            (None, hidden.page(d_page).unwrap_or(&DEFAULT_HIDDEN_PAGE))
        } else {
            let Some((hc, hd)) = hidden.page_mut_and_ref(c_page, d_page) else {
                return false;
            };
            (Some(hc), hd)
        }
    } else if !save_cvg {
        (Some(hidden.page_mut(c_page)), &DEFAULT_HIDDEN_PAGE)
    } else {
        (None, &DEFAULT_HIDDEN_PAGE)
    };
    let (c_buf, d_buf) = if c_end <= d_start {
        let (lo, hi) = ram.split_at_mut(d_start);
        (&mut lo[c_start..c_end], &hi[..bytes])
    } else if d_end <= c_start {
        let (lo, hi) = ram.split_at_mut(c_start);
        (&mut hi[..bytes], &lo[d_start..d_end])
    } else {
        return false;
    };

    let cho0 = (c_row + ix0 as usize) & (HPAGE - 1);
    let dho0 = (d_row + ix0 as usize) & (HPAGE - 1);
    let dx0 = ix0 - sp.base_x;
    let r0 = (ix0 & 3) as usize;
    let tile0 = &ctx.tiles[(setup.tile & 7) as usize];
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let dz = attr.dstzw_dx[2];
    let ctx_dz = ctx.dz;
    let dr0 = attr.drgba_dx[0] & !0x1f;
    let dr1 = attr.drgba_dx[1] & !0x1f;
    let dr2 = attr.drgba_dx[2] & !0x1f;
    let dr3 = attr.drgba_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let dither_en = ctx.dither_en;
    let alpha_cvg = ctx.alpha_cvg_select;
    let ec = ctx.consts[1][0];
    let ea = ctx.consts[1][2];
    let ka_m = ctx.consts[1][2][3];
    let fog = ctx.fog;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;

    let mut first_hit = usize::MAX;
    let mut last_hit = 0usize;
    let const_w = persp && dw_step == 0;
    let row_rcp = if const_w { texture::perspective_rcp(sp.stzw[3] >> 16) } else { None };

    const CHUNK: usize = 64;
    let mut base = 0usize;
    while base < count {
        let end = (base + CHUNK).min(count);
        let n = collect_st_z_chunk(
            sp.stzw, ds, dt, dw_step, dz, dx0, base, end, persp, const_w, row_rcp,
            true, true, decal, ctx_dz, d_buf, hid_d_ref, dho0, scratch,
        );
        if n == 0 {
            base = end;
            continue;
        }
        let chunk_first = scratch.hits_i[0] as usize * 2;
        if first_hit == usize::MAX {
            first_hit = chunk_first;
        }
        last_hit = scratch.hits_i[n - 1] as usize * 2 + 2;
        texture::sample_span_rgba(ctx, tile0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            let v_rgba = simd_rgb::load4(sp.rgba);
            let v_dr = simd_rgb::load4([dr0, dr1, dr2, dr3]);
            let v_ec = simd_rgb::load4(ec);
            let v_ea = simd_rgb::load4(ea);
            let v_fog = simd_rgb::load4(fog);
            let v_dith = simd_rgb::dith_row_v128(rgb_dith);
            let v_start = std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx0 + base as i32)));
            let fast_shade = simd_rgb::shade_linear_in_range(v_start, v_dr, end - base);
            for k in 0..n {
                let i = scratch.hits_i[k] as usize;
                let off = i * 2;
                let dx = dx0 + i as i32;
                let col = (r0 + i) & 3;
                let ad = alpha_dith[col];
                let t0 = scratch.tex0[k];
                let v_t0 = simd_rgb::load4(t0);
                let v_sh = if fast_shade {
                    std::arch::wasm32::u32x4_shr(
                        std::arch::wasm32::i32x4_add(v_rgba, std::arch::wasm32::i32x4_mul(v_dr, std::arch::wasm32::i32x4_splat(dx))),
                        16,
                    )
                } else {
                    simd_rgb::shade(v_rgba, v_dr, dx)
                };
                let sh3 = std::arch::wasm32::i32x4_extract_lane::<3>(v_sh);
                let v_c0 = simd_rgb::mul_round8(v_t0, v_sh);
                let v_p = simd_rgb::lerp8(v_ec, v_c0, v_ea);
                let sa = (sh3 + ad).min(0xff);
                let a0 = sa >> 3;
                let v_fogged = if a0 == 0 {
                    v_p
                } else {
                    simd_rgb::blend5(v_fog, a0, v_p, ((!sa & 0xff) >> 3) + 1)
                };
                let alpha = if alpha_cvg {
                    0xff
                } else {
                    let c1_a = (t0[3] * ka_m + 0x80) >> 8;
                    let a_exp = c1_a + ((c1_a + 1) >> 8);
                    (a_exp + ad).clamp(0, 0xff)
                };
                let (v_out, alpha_bit) = if alpha == 0xff {
                    let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                    (v_fogged, ab)
                } else {
                    let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                    let v_mem = simd_rgb::load4([
                        (cw >> 8 & 0xf8) as i32,
                        (cw >> 3 & 0xf8) as i32,
                        (cw << 2 & 0xf8) as i32,
                        0,
                    ]);
                    let a0_b = alpha >> 3;
                    let b_mul_b = ((!alpha & 0xff) >> 3) + 1;
                    (simd_rgb::blend5(v_fogged, a0_b, v_mem, b_mul_b), if save_cvg { cw & 1 } else { 1 })
                };
                let w = simd_rgb::pack_5551_v(v_out, dither_en, v_dith[col], alpha_bit);
                c_buf[off] = (w >> 8) as u8;
                c_buf[off + 1] = w as u8;
                if let Some(hc) = hid_c_opt.as_deref_mut() {
                    hc[cho0 + i] = 3;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let i = scratch.hits_i[k] as usize;
            let off = i * 2;
            let dx = dx0 + i as i32;
            let col = (r0 + i) & 3;
            let ad = alpha_dith[col];
            let t0 = scratch.tex0[k];
            let sh0 = clamp_9bit((((sp.rgba[0].wrapping_add(dr0.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh1 = clamp_9bit((((sp.rgba[1].wrapping_add(dr1.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh2 = clamp_9bit((((sp.rgba[2].wrapping_add(dr2.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let sh3 = clamp_9bit((((sp.rgba[3].wrapping_add(dr3.wrapping_mul(dx)) >> 14) as i16 as i32) << 2) >> 4);
            let c0r = (t0[0] * sh0 + 0x80) >> 8;
            let c0g = (t0[1] * sh1 + 0x80) >> 8;
            let c0b = (t0[2] * sh2 + 0x80) >> 8;
            let pr = (((ec[0] - c0r) * ea[0] + 0x80) >> 8) + c0r;
            let pg = (((ec[1] - c0g) * ea[1] + 0x80) >> 8) + c0g;
            let pb = (((ec[2] - c0b) * ea[2] + 0x80) >> 8) + c0b;
            let sa = (sh3 + ad).min(0xff);
            let a0 = sa >> 3;
            let (fr, fg, fb) = if a0 == 0 {
                (pr, pg, pb)
            } else {
                let b_mul = ((!sa & 0xff) >> 3) + 1;
                (
                    ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                    ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                    ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
                )
            };
            let alpha = if alpha_cvg {
                0xff
            } else {
                let c1_a = (t0[3] * ka_m + 0x80) >> 8;
                let a_exp = c1_a + ((c1_a + 1) >> 8);
                (a_exp + ad).clamp(0, 0xff)
            };
            let (mut rgb, alpha_bit) = if alpha == 0xff {
                let ab = if save_cvg { u32::from(c_buf[off + 1]) & 1 } else { 1 };
                ([fr, fg, fb], ab)
            } else {
                let cw = u32::from(c_buf[off]) << 8 | u32::from(c_buf[off + 1]);
                let mr = (cw >> 8 & 0xf8) as i32;
                let mg = (cw >> 3 & 0xf8) as i32;
                let mb = (cw << 2 & 0xf8) as i32;
                let a0_b = alpha >> 3;
                let b_mul_b = ((!alpha & 0xff) >> 3) + 1;
                (
                    [
                        ((fr * a0_b + mr * b_mul_b) >> 5) & 0xff,
                        ((fg * a0_b + mg * b_mul_b) >> 5) & 0xff,
                        ((fb * a0_b + mb * b_mul_b) >> 5) & 0xff,
                    ],
                    if save_cvg { cw & 1 } else { 1 },
                )
            };
            if dither_en {
                rgb = pixel::rgb_dither(rgb, rgb_dith[col]);
            }
            let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | alpha_bit;
            c_buf[off] = (w >> 8) as u8;
            c_buf[off + 1] = w as u8;
            if let Some(hc) = hid_c_opt.as_deref_mut() {
                hc[cho0 + i] = 3;
            }
        }
        base = end;
    }

    if first_hit != usize::MAX {
        dirty.mark(c_start + first_hit, last_hit - first_hit);
    }
    true
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_fast_aa_opaque_edge(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    y: i32,
    prim_index: u32,
    cx0: i32,
    cx1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    kernel: FastKernel,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let has_z = ctx.z_compare || ctx.z_update;
    let full_cvg_no_read = !ctx.image_read && ctx.cvg_mode == 2;
    let (hid_c, mut hid_d_opt): (&mut [u8; HPAGE], Option<&mut [u8; HPAGE]>) = if has_z {
        let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
            return false;
        };
        (hc, Some(hd))
    } else {
        (hidden.page_mut(c_page), None)
    };
    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let persp = ctx.perspective;
    let base_tile = setup.tile & 7;
    let tile0 = &ctx.tiles[base_tile as usize];
    let tile1 = &ctx.tiles[((base_tile + 1) & 7) as usize];
    let dither_en = ctx.dither_en;
    let fog = ctx.fog;
    let rgb_dith = dith_row.0;
    let alpha_dith = dith_row.1;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let m1_b_mem = (if ctx.multi_cycle { ctx.blend_modes[1][3] } else { ctx.blend_modes[0][3] }) == 1;

    let (ec, ea) = match kernel {
        FastKernel::DkrFog2c { mode, .. } => {
            let ec = if mode == 1 || mode == 5 {
                if ctx.comb[1][0] == 0 { ctx.consts[1][2] } else { ctx.consts[1][0] }
            } else if mode == 2 || mode == 3 {
                ctx.consts[0][3]
            } else {
                ctx.consts[1][0]
            };
            let ea = if mode == 2 {
                ctx.consts[0][2]
            } else if mode == 3 {
                ctx.consts[1][0]
            } else {
                ctx.consts[1][2]
            };
            (ec, ea)
        }
        FastKernel::ZeldaTex2FogZ => (ctx.consts[0][2], [0; 4]),
        _ => ([0; 4], [0; 4]),
    };

    let mut c_min = usize::MAX;
    let mut c_max = 0usize;
    let mut d_min = usize::MAX;
    let mut d_max = 0usize;

    if let FastKernel::ShadeFog2cZ { fog_mode } = kernel {
        for x in cx0..=cx1 {
            let cov = compute_coverage(&sp.xleft, &sp.xright, x);
            if cov == 0 || (!ctx.aa && cov & 1 == 0) {
                continue;
            }
            let cvg_count = cov.count_ones() as i32;
            let dx = x - sp.base_x;
            let ci = c_row + x as usize;
            let ca = ci * 2;
            let cho = ci & (HPAGE - 1);
            let di = d_row + x as usize;
            let da = di * 2;
            let dho = di & (HPAGE - 1);
            let z = if has_z { compute_z(sp, attr, dx, cov, false) } else { 0 };
            let (cw, mem_cvg, z_cov, d) = if full_cvg_no_read {
                if has_z {
                    let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
                    let cur_depth = (dw >> 2) as i32;
                    if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
                        continue;
                    }
                }
                (0u32, 0xe0i32, cvg_count, pixel::DepthOut::NO_BLEND_PASS)
            } else {
                let cw = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                let ch = u32::from(hid_c[cho]);
                let mem_cvg = ((ch << 5 | (cw & 1) << 7) & 0xe0) as i32;
                let (cur_depth, cur_dz) = if let Some(hid_d) = hid_d_opt.as_deref() {
                    let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
                    ((dw >> 2) as i32, (u32::from(hid_d[dho]) | (dw & 3) << 2) as i32)
                } else {
                    (0, 0)
                };
                let mut z_cov = cvg_count;
                let d = pixel::run_depth_test(ctx, z, cur_depth, cur_dz, &mut z_cov, mem_cvg >> 5);
                if !(d.pass && (!ctx.aa || z_cov != 0)) {
                    continue;
                }
                (cw, mem_cvg, z_cov, d)
            };
            let shade = interpolate_rgba(&sp.rgba, &attr.drgba_dx, &attr.drgba_dy, dx, cov, false);
            let col = (x & 3) as usize;
            let (a0, b_mul) = if fog_mode == 1 {
                (fog[3] >> 3, ((!fog[3] & 0xff) >> 3) + 1)
            } else {
                let sh3 = shade[3];
                let sa = if (ctx.dither & 3) == 2 {
                    if (sh3 & 7) != 0 && sh3 < 0xf8 {
                        let ad = (reseed_noise(x as u32, y as u32, prim_index) & 7) as i32;
                        (sh3 + ad).min(0xff)
                    } else {
                        sh3
                    }
                } else {
                    (sh3 + alpha_dith[col]).min(0xff)
                };
                (sa >> 3, ((!sa & 0xff) >> 3) + 1)
            };
            let rgb0 = if a0 == 0 {
                [shade[0], shade[1], shade[2]]
            } else {
                [
                    ((fog[0] * a0 + shade[0] * b_mul) >> 5) & 0xff,
                    ((fog[1] * a0 + shade[1] * b_mul) >> 5) & 0xff,
                    ((fog[2] * a0 + shade[2] * b_mul) >> 5) & 0xff,
                ]
            };
            let (w, h_out) = if full_cvg_no_read {
                let rgb = if dither_en { pixel::rgb_dither(rgb0, rgb_dith[col]) } else { rgb0 };
                let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
                (w, 3u8)
            } else {
                pixel::blend_aa_opaque_edge(rgb0, cw, mem_cvg, cvg_count, z_cov, d, m1_b_mem, dither_en, rgb_dith[col])
            };
            ram[ca] = (w >> 8) as u8;
            ram[ca + 1] = w as u8;
            hid_c[cho] = h_out;
            if ca < c_min {
                c_min = ca;
            }
            c_max = ca + 2;
            if let Some(hid_d) = hid_d_opt.as_deref_mut() {
                let zc = pixel::z_compress(z);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                ram[da] = (dw_out >> 8) as u8;
                ram[da + 1] = dw_out as u8;
                hid_d[dho] = dzc_hid;
                if da < d_min {
                    d_min = da;
                }
                d_max = da + 2;
            }
        }
        if c_max > 0 {
            dirty.mark(c_min, c_max - c_min);
        }
        if d_max > 0 {
            dirty.mark(d_min, d_max - d_min);
        }
        return true;
    }

    let is_trilinear = matches!(kernel, FastKernel::TrilinearFogZ { .. });
    let is_zelda2 = matches!(kernel, FastKernel::ZeldaTex2FogZ);
    let const_w = persp && dw_step == 0;
    let row_rcp = if !is_trilinear && const_w {
        texture::perspective_rcp(sp.stzw[3] >> 16)
    } else {
        None
    };
    let mut lod_step = if is_trilinear {
        Some(LodStepper::new(ctx, setup, attr, sp, false))
    } else {
        None
    };

    const CHUNK: i32 = 64;
    let mut bx = cx0;
    while bx <= cx1 {
        let ex = (bx + CHUNK - 1).min(cx1);
        let mut n = 0usize;

        for x in bx..=ex {
            let cov = compute_coverage(&sp.xleft, &sp.xright, x);
            if cov == 0 || (!ctx.aa && cov & 1 == 0) {
                continue;
            }
            let cvg_count = cov.count_ones() as i32;
            let dx = x - sp.base_x;
            let ci = c_row + x as usize;
            let ca = ci * 2;
            let cho = ci & (HPAGE - 1);
            let di = d_row + x as usize;
            let da = di * 2;
            let dho = di & (HPAGE - 1);

            let z = if has_z { compute_z(sp, attr, dx, cov, false) } else { 0 };
            let (cw, mem_cvg, z_cov, d) = if full_cvg_no_read {
                if has_z {
                    let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
                    let cur_depth = (dw >> 2) as i32;
                    if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
                        continue;
                    }
                }
                (0u32, 0xe0i32, cvg_count, pixel::DepthOut::NO_BLEND_PASS)
            } else {
                let cw = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                let ch = u32::from(hid_c[cho]);
                let mem_cvg = ((ch << 5 | (cw & 1) << 7) & 0xe0) as i32;
                let (cur_depth, cur_dz) = if let Some(hid_d) = hid_d_opt.as_deref() {
                    let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
                    ((dw >> 2) as i32, (u32::from(hid_d[dho]) | (dw & 3) << 2) as i32)
                } else {
                    (0, 0)
                };
                let mut z_cov = cvg_count;
                let d = pixel::run_depth_test_inline(ctx, z, cur_depth, cur_dz, &mut z_cov, mem_cvg >> 5);
                if !(d.pass && (!ctx.aa || z_cov != 0)) {
                    continue;
                }
                (cw, mem_cvg, z_cov, d)
            };

            scratch.hits_i[n] = x as u16;
            scratch.hits_cov[n] = cov as u8;
            scratch.hits_z[n] = z;
            scratch.hits_z_cov[n] = z_cov as u8;
            scratch.hits_d_bits[n] = d.pack();
            scratch.hits_mem_cvg[n] = mem_cvg as u8;
            scratch.hits_aux16[n] = cw as u16;
            n += 1;
        }

        if n == 0 {
            bx = ex + 1;
            continue;
        }

        let all_same_tile = if let Some(ref mut ls) = lod_step {
            let meta = ls.compute_batch(n, -sp.base_x, true, true, scratch);
            sample_trilinear_batch(ctx, tmem, n, &meta, true, true, scratch)
        } else {
            project_st_hits(
                sp.stzw, ds, dt, dw_step, -sp.base_x, n, None, persp, const_w, row_rcp, scratch,
            );
            texture::sample_span_rgba(
                ctx,
                tile0,
                tmem,
                &scratch.sts[..n],
                &mut scratch.st_work[..n],
                &mut scratch.tex0[..n],
            );
            if is_zelda2 {
                texture::sample_span_rgba(
                    ctx,
                    tile1,
                    tmem,
                    &scratch.sts[..n],
                    &mut scratch.st_work[..n],
                    &mut scratch.tex1[..n],
                );
            }
            false
        };

        for k in 0..n {
            let x = i32::from(scratch.hits_i[k]);
            let cov = u32::from(scratch.hits_cov[k]);
            let cvg_count = cov.count_ones() as i32;
            let dx = x - sp.base_x;
            let shade = interpolate_rgba(&sp.rgba, &attr.drgba_dx, &attr.drgba_dy, dx, cov, false);
            let col = (x & 3) as usize;
            let tex0 = scratch.tex0[k];

            let rgb0 = match kernel {
                FastKernel::TrilinearFogZ { fog_mode, .. } => {
                    let (a0, b_mul) = if fog_mode == 2 {
                        (0, 0)
                    } else if fog_mode == 1 {
                        (fog[3] >> 3, ((!fog[3] & 0xff) >> 3) + 1)
                    } else {
                        let sh3 = shade[3];
                        let sa = if (ctx.dither & 3) == 2 {
                            if (sh3 & 7) != 0 && sh3 < 0xf8 {
                                let ad = (reseed_noise(x as u32, y as u32, prim_index) & 7) as i32;
                                (sh3 + ad).min(0xff)
                            } else {
                                sh3
                            }
                        } else {
                            (sh3 + alpha_dith[col]).min(0xff)
                        };
                        (sa >> 3, ((!sa & 0xff) >> 3) + 1)
                    };
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    {
                        let v_t0 = simd_rgb::load4(tex0);
                        let v_c0 = if all_same_tile || scratch.hits_t1[k] == scratch.hits_t0[k] {
                            v_t0
                        } else {
                            simd_rgb::lerp8(
                                simd_rgb::load4(scratch.tex1[k]),
                                v_t0,
                                std::arch::wasm32::i32x4_splat(scratch.hits_lod[k]),
                            )
                        };
                        let v_p = simd_rgb::mul_round8(v_c0, simd_rgb::load4(shade));
                        let v_rgb = if a0 == 0 { v_p } else { simd_rgb::blend5(simd_rgb::load4(fog), a0, v_p, b_mul) };
                        let mut out = [0i32; 4];
                        // SAFETY: `[i32; 4]` is 16 contiguous writable bytes.
                        unsafe { std::arch::wasm32::v128_store(out.as_mut_ptr().cast(), v_rgb) };
                        [out[0], out[1], out[2]]
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    {
                        let (c0r, c0g, c0b) = if all_same_tile || scratch.hits_t1[k] == scratch.hits_t0[k] {
                            (tex0[0], tex0[1], tex0[2])
                        } else {
                            let tex1 = scratch.tex1[k];
                            let lod = scratch.hits_lod[k];
                            (
                                (((tex1[0] - tex0[0]) * lod + 0x80) >> 8) + tex0[0],
                                (((tex1[1] - tex0[1]) * lod + 0x80) >> 8) + tex0[1],
                                (((tex1[2] - tex0[2]) * lod + 0x80) >> 8) + tex0[2],
                            )
                        };
                        let pr = (c0r * shade[0] + 0x80) >> 8;
                        let pg = (c0g * shade[1] + 0x80) >> 8;
                        let pb = (c0b * shade[2] + 0x80) >> 8;
                        if a0 == 0 {
                            [pr, pg, pb]
                        } else {
                            [
                                ((fog[0] * a0 + pr * b_mul) >> 5) & 0xff,
                                ((fog[1] * a0 + pg * b_mul) >> 5) & 0xff,
                                ((fog[2] * a0 + pb * b_mul) >> 5) & 0xff,
                            ]
                        }
                    }
                }
                _ => {
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    {
                        let v_t0 = simd_rgb::load4(tex0);
                        let v_sh = simd_rgb::load4(shade);
                        let v_rgb = match kernel {
                            FastKernel::TexShadeZ { .. } => simd_rgb::mul_round8(v_t0, v_sh),
                            FastKernel::ZeldaTex2FogZ => {
                                let v_c0 = simd_rgb::lerp8(simd_rgb::load4(scratch.tex1[k]), v_t0, simd_rgb::load4(ec));
                                let v_p = simd_rgb::mul_round8(v_c0, v_sh);
                                let sa = (shade[3] + alpha_dith[col]).min(0xff);
                                let a0 = sa >> 3;
                                if a0 == 0 {
                                    v_p
                                } else {
                                    let b_mul = ((!sa & 0xff) >> 3) + 1;
                                    simd_rgb::blend5(simd_rgb::load4(fog), a0, v_p, b_mul)
                                }
                            }
                            FastKernel::DkrFog2c { mode, .. } => {
                                let v_ec = simd_rgb::load4(ec);
                                let v_ea = simd_rgb::load4(ea);
                                if mode == 2 {
                                    simd_rgb::mul_round8(simd_rgb::lerp8(v_t0, v_ec, v_ea), v_sh)
                                } else if mode == 3 {
                                    let v_sh3 = std::arch::wasm32::i32x4_shuffle::<3, 3, 3, 3>(v_sh, v_sh);
                                    simd_rgb::lerp8(v_ea, simd_rgb::lerp8(v_t0, v_ec, v_sh3), v_sh)
                                } else if mode == 4 {
                                    let v_p = simd_rgb::mul_round8(v_t0, v_sh);
                                    let sa = (shade[3] + alpha_dith[col]).min(0xff);
                                    let a0 = sa >> 3;
                                    let b_mul = ((!sa & 0xff) >> 3) + 1;
                                    simd_rgb::blend5(v_p, a0, simd_rgb::load4(fog), b_mul)
                                } else if mode == 5 {
                                    let v_p = simd_rgb::mul_round8(simd_rgb::mul_round8(v_t0, v_sh), v_ec);
                                    let a0 = fog[3] >> 3;
                                    if a0 == 0 {
                                        v_p
                                    } else {
                                        let b_mul = ((!fog[3] & 0xff) >> 3) + 1;
                                        simd_rgb::blend5(simd_rgb::load4(fog), a0, v_p, b_mul)
                                    }
                                } else {
                                    let v_c0 = simd_rgb::mul_round8(v_t0, v_sh);
                                    let v_p = if mode == 0 {
                                        simd_rgb::lerp8(v_ec, v_c0, v_ea)
                                    } else {
                                        simd_rgb::mul_round8(v_c0, v_ec)
                                    };
                                    let sa = (shade[3] + alpha_dith[col]).min(0xff);
                                    let a0 = sa >> 3;
                                    if a0 == 0 {
                                        v_p
                                    } else {
                                        let b_mul = ((!sa & 0xff) >> 3) + 1;
                                        simd_rgb::blend5(simd_rgb::load4(fog), a0, v_p, b_mul)
                                    }
                                }
                            }
                            _ => unreachable!(),
                        };
                        let mut out = [0i32; 4];
                        // SAFETY: `[i32; 4]` is 16 contiguous writable bytes.
                        unsafe { std::arch::wasm32::v128_store(out.as_mut_ptr().cast(), v_rgb) };
                        [out[0], out[1], out[2]]
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    match kernel {
                        FastKernel::TexShadeZ { .. } => [
                            (tex0[0] * shade[0] + 0x80) >> 8,
                            (tex0[1] * shade[1] + 0x80) >> 8,
                            (tex0[2] * shade[2] + 0x80) >> 8,
                        ],
                        FastKernel::ZeldaTex2FogZ => {
                            let tex1 = scratch.tex1[k];
                            let sa = (shade[3] + alpha_dith[col]).min(0xff);
                            let a0 = sa >> 3;
                            let b_mul = ((!sa & 0xff) >> 3) + 1;
                            let mut out = [0i32; 3];
                            for j in 0..3 {
                                let c0 = (((tex1[j] - tex0[j]) * ec[j] + 0x80) >> 8) + tex0[j];
                                let p = (c0 * shade[j] + 0x80) >> 8;
                                out[j] = if a0 == 0 { p } else { ((fog[j] * a0 + p * b_mul) >> 5) & 0xff };
                            }
                            out
                        }
                        FastKernel::DkrFog2c { mode, .. } => {
                            let mut out = [0i32; 3];
                            if mode == 2 {
                                for j in 0..3 {
                                    let c0 = (((tex0[j] - ec[j]) * ea[j] + 0x80) >> 8) + ec[j];
                                    out[j] = (c0 * shade[j] + 0x80) >> 8;
                                }
                            } else if mode == 3 {
                                let s3 = shade[3];
                                for j in 0..3 {
                                    let c0 = (((tex0[j] - ec[j]) * s3 + 0x80) >> 8) + ec[j];
                                    out[j] = (((ea[j] - c0) * shade[j] + 0x80) >> 8) + c0;
                                }
                            } else if mode == 4 {
                                let sa = (shade[3] + alpha_dith[col]).min(0xff);
                                let a0 = sa >> 3;
                                let b_mul = ((!sa & 0xff) >> 3) + 1;
                                for j in 0..3 {
                                    let p = (tex0[j] * shade[j] + 0x80) >> 8;
                                    out[j] = ((p * a0 + fog[j] * b_mul) >> 5) & 0xff;
                                }
                            } else if mode == 5 {
                                let a0 = fog[3] >> 3;
                                let b_mul = ((!fog[3] & 0xff) >> 3) + 1;
                                for j in 0..3 {
                                    let c0 = (tex0[j] * shade[j] + 0x80) >> 8;
                                    let p = (c0 * ec[j] + 0x80) >> 8;
                                    out[j] = if a0 == 0 { p } else { ((fog[j] * a0 + p * b_mul) >> 5) & 0xff };
                                }
                            } else {
                                let sa = (shade[3] + alpha_dith[col]).min(0xff);
                                let a0 = sa >> 3;
                                let b_mul = ((!sa & 0xff) >> 3) + 1;
                                for j in 0..3 {
                                    let c0 = (tex0[j] * shade[j] + 0x80) >> 8;
                                    let p = if mode == 0 {
                                        (((ec[j] - c0) * ea[j] + 0x80) >> 8) + c0
                                    } else {
                                        (c0 * ec[j] + 0x80) >> 8
                                    };
                                    out[j] = if a0 == 0 { p } else { ((fog[j] * a0 + p * b_mul) >> 5) & 0xff };
                                }
                            }
                            out
                        }
                        _ => unreachable!(),
                    }
                }
            };

            let (w, h_out) = if full_cvg_no_read {
                let rgb = if dither_en { pixel::rgb_dither(rgb0, rgb_dith[col]) } else { rgb0 };
                let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
                (w, 3u8)
            } else {
                pixel::blend_aa_opaque_edge(
                    rgb0,
                    u32::from(scratch.hits_aux16[k]),
                    i32::from(scratch.hits_mem_cvg[k]),
                    cvg_count,
                    i32::from(scratch.hits_z_cov[k]),
                    pixel::DepthOut::unpack_pass(scratch.hits_d_bits[k]),
                    m1_b_mem,
                    dither_en,
                    rgb_dith[col],
                )
            };
            let ci = c_row + x as usize;
            let ca = ci * 2;
            let cho = ci & (HPAGE - 1);
            ram[ca] = (w >> 8) as u8;
            ram[ca + 1] = w as u8;
            hid_c[cho] = h_out;
            if ca < c_min {
                c_min = ca;
            }
            c_max = ca + 2;
            if let Some(hid_d) = hid_d_opt.as_deref_mut() {
                let di = d_row + x as usize;
                let da = di * 2;
                let dho = di & (HPAGE - 1);
                let zc = pixel::z_compress(scratch.hits_z[k]);
                let dw_out = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                ram[da] = (dw_out >> 8) as u8;
                ram[da + 1] = dw_out as u8;
                hid_d[dho] = dzc_hid;
                if da < d_min {
                    d_min = da;
                }
                d_max = da + 2;
            }
        }

        bx = ex + 1;
    }

    if c_max > 0 {
        dirty.mark(c_min, c_max - c_min);
    }
    if d_max > 0 {
        dirty.mark(d_min, d_max - d_min);
    }
    true
}

#[inline(always)]
fn sample_tile_slice(
    ctx: &Ctx,
    tile_idx: u8,
    tmem: &[u16; 2048],
    sts: &[[i32; 2]],
    st_work: &mut [[i32; 2]],
    out: &mut [[i32; 4]],
) {
    let tile = &ctx.tiles[tile_idx as usize];
    if tile.fmt != texture::FMT_YUV {
        texture::sample_span_rgba(ctx, tile, tmem, sts, st_work, out);
    } else {
        for k in 0..sts.len() {
            out[k] = texture::sample_texture(ctx, tile, tmem, sts[k], false, true, [0; 4]);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_rgba5551_chunk(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    next: Option<&Span>,
    y: i32,
    prim_index: u32,
    cx0: i32,
    cx1: i32,
    inner_x0: i32,
    inner_x1: i32,
    c_row: usize,
    d_row: usize,
    c_page: usize,
    d_page: usize,
    need_mem_color: bool,
    read_color_for_z: bool,
    dith_row: &([i32; 4], [i32; 4]),
    scratch: &mut SpanScratch,
) -> bool {
    let mut c_min = usize::MAX;
    let mut c_max = 0usize;
    let mut d_min = usize::MAX;
    let mut d_max = 0usize;

    // Resolve hidden-bit pages once for the entire chunk. Because `two_pages_mut` and
    // `page_mut_and_ref` return `None` when `c_page == d_page`, color and depth pixels in
    // this chunk are guaranteed disjoint in RDRAM whenever `z_compare || z_update`.
    let (hid_c, mut hid_d_mut, hid_d_ref): (&mut [u8; HPAGE], Option<&mut [u8; HPAGE]>, &[u8; HPAGE]) =
        if ctx.z_update {
            let Some((hc, hd)) = hidden.two_pages_mut(c_page, d_page) else {
                return false;
            };
            (hc, Some(hd), &DEFAULT_HIDDEN_PAGE)
        } else if ctx.z_compare {
            let Some((hc, hd)) = hidden.page_mut_and_ref(c_page, d_page) else {
                return false;
            };
            (hc, None, hd)
        } else {
            (hidden.page_mut(c_page), None, &DEFAULT_HIDDEN_PAGE)
        };

    let can_batch = !ctx.need_st
        || (!ctx.uses_pipelined_texel1
            && !ctx.convert_one
            && (!ctx.uses_texel0 || ctx.bilerp0)
            && (!ctx.uses_texel1 || ctx.bilerp1));

    if !can_batch {
        draw_rgba5551_unbatched(
            ctx, tmem, hid_c, hid_d_mut.as_deref_mut(), hid_d_ref, ram, dirty,
            setup, attr, sp, next, y, prim_index, cx0, cx1, inner_x0, inner_x1,
            c_row, d_row, need_mem_color, read_color_for_z,
        );
        return true;
    }

    let ds = attr.dstzw_dx[0] & !0x1f;
    let dt = attr.dstzw_dx[1] & !0x1f;
    let dw_step = attr.dstzw_dx[3] & !0x1f;
    let base_tile = (setup.tile & 7) as u8;
    let max_level = setup.tile >> 3;
    let single_mip = max_level == 0 && !ctx.sharpen && !ctx.detail;
    let multi_mip_lod = ctx.need_st && ctx.uses_lod && !single_mip;
    let const_t0 = base_tile;
    let const_t1 = if ctx.uses_lod && ctx.tex_lod { base_tile } else { (base_tile + 1) & 7 };
    let const_lod = if ctx.uses_lod { 0xff } else { 0 };
    let const_tex1_zero =
        ctx.uses_texel1 && !ctx.uses_texel0 && ctx.texel1_only_when_lod_nonzero && const_lod == 0;
    let const_tex1_alias = ctx.uses_texel1
        && ctx.uses_texel0
        && ((ctx.texel1_only_when_lod_nonzero && const_lod == 0) || const_t1 == const_t0);

    let const_w = ctx.perspective && dw_step == 0;
    let row_rcp = if ctx.need_st && !multi_mip_lod && const_w {
        texture::perspective_rcp(sp.stzw[3] >> 16)
    } else {
        None
    };
    let mut lod_step = if multi_mip_lod {
        Some(LodStepper::new(ctx, setup, attr, sp, true))
    } else {
        None
    };

    let mode_rgb = (ctx.dither >> 2) as i32;
    let mode_alpha = (ctx.dither & 3) as i32;
    let rgb_dith_noise = ctx.need_dither_coeff && mode_rgb == 2;
    let alpha_dith_noise = ctx.need_dither_coeff && mode_alpha == 2;
    let rgb_dith_row = dith_row.0;
    let alpha_dith_row = dith_row.1;
    let dzc_lo = (ctx.dz_compressed >> 2) as u32;
    let dzc_hid = (ctx.dz_compressed & 3) as u8;
    let alpha_thresh_const = ctx.blend_color[3];
    let m0_is_noop = !ctx.blend_multi
        || (ctx.blend_modes[0][1] == 3 && ctx.blend_modes[0][3] == 2 && ctx.blend_modes[0][2] == 0)
        || (ctx.blend_modes[0][0] == 0 && ctx.blend_modes[0][2] == 0 && ctx.blend_modes[0][3] == 0);
    let final_m = if ctx.blend_multi { ctx.blend_modes[1] } else { ctx.blend_modes[0] };
    let opaque_fast_ok = m0_is_noop
        && !ctx.force_blend
        && final_m[0] == 0
        && matches!(ctx.cvg_mode, 0 | 2);
    let simple_z_ok = !ctx.z_compare || ctx.z_mode == 0 || ctx.z_mode == 2;
    let fast_z_shift_ok = (!ctx.force_blend || final_m[3] != 1)
        && (!ctx.blend_multi || ctx.blend_modes[0][3] != 1);
    let fast_interior_z_ok = ctx.early_z && !ctx.cvg_times_alpha && simple_z_ok && fast_z_shift_ok;
    let fast_interior_d_bits = (ctx.force_blend as u8) | 2u8;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let (v_rgba, v_dr) = if ctx.need_shade {
        (
            simd_rgb::load4(sp.rgba),
            simd_rgb::load4([
                attr.drgba_dx[0] & !0x1f,
                attr.drgba_dx[1] & !0x1f,
                attr.drgba_dx[2] & !0x1f,
                attr.drgba_dx[3] & !0x1f,
            ]),
        )
    } else {
        let z4 = std::arch::wasm32::i32x4_splat(0);
        (z4, z4)
    };
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let v_dith_row = simd_rgb::dith_row_v128(rgb_dith_row);

    const CHUNK: i32 = 64;
    let mut bx = cx0;
    while bx <= cx1 {
        let ex = (bx + CHUNK - 1).min(cx1);
        let mut n = 0usize;

        // Phase 1: coverage, Z cull / early-Z test, and non-LOD ST coordinate generation.
        let fast_interior_z = bx >= inner_x0 && ex <= inner_x1 && fast_interior_z_ok;
        if fast_interior_z {
            let chunk_len = (ex - bx + 1) as usize;
            let d_start = (d_row + bx as usize) * 2;
            let d_slice = if ctx.z_compare {
                &ram[d_start..d_start + chunk_len * 2]
            } else {
                &[]
            };
            n = collect_z_pass(
                sp.stzw[2],
                attr.dstzw_dx[2],
                bx - sp.base_x,
                0,
                chunk_len,
                ctx.need_z,
                ctx.z_compare,
                false,
                0,
                d_slice,
                &DEFAULT_HIDDEN_PAGE,
                0,
                scratch,
            );
            for k in 0..n {
                scratch.hits_i[k] = (bx as u16).wrapping_add(scratch.hits_i[k]);
                scratch.hits_cov[k] = 0xff;
                scratch.hits_flags[k] = 1;
                scratch.hits_z_cov[k] = 8;
                scratch.hits_d_bits[k] = fast_interior_d_bits;
                scratch.hits_mem_cvg[k] = 0xe0;
            }
        } else {
            for x in bx..=ex {
                let (coverage, cvg_count, is_interior) = if x >= inner_x0 && x <= inner_x1 {
                    (0xffu32, 8i32, true)
                } else {
                    let cov = compute_coverage(&sp.xleft, &sp.xright, x);
                    if cov == 0 || (!ctx.aa && cov & 1 == 0) {
                        continue;
                    }
                    (cov, cov.count_ones() as i32, false)
                };
                let dx = x - sp.base_x;
                let di = d_row + x as usize;
                let da = di * 2;
                let dho = di & (HPAGE - 1);

                let z = if ctx.need_z {
                    compute_z(sp, attr, dx, coverage, is_interior)
                } else {
                    0
                };

                if ctx.early_z {
                    if is_interior && opaque_fast_ok && !ctx.cvg_times_alpha && simple_z_ok {
                        if ctx.z_compare {
                            let cur_depth = ((u32::from(ram[da]) << 8 | u32::from(ram[da + 1])) >> 2) as i32;
                            if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
                                continue;
                            }
                        }
                        scratch.hits_z_cov[n] = 8;
                        scratch.hits_d_bits[n] = pixel::DepthOut::NO_BLEND_PASS.pack();
                        scratch.hits_mem_cvg[n] = 0xe0;
                        scratch.hits_aux16[n] = 0;
                        scratch.hits_aux8[n] = 0;
                    } else {
                        let (cur_depth, cur_dz) = if ctx.z_compare {
                            let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
                            let dh = match &hid_d_mut {
                                Some(hd) => hd[dho],
                                None => hid_d_ref[dho],
                            };
                            ((dw >> 2) as i32, (u32::from(dh) | (dw & 3) << 2) as i32)
                        } else {
                            (0, 0)
                        };
                        let mut cw_cached = 0u32;
                        let mut ch_cached = 0u32;
                        let mem_cvg = if read_color_for_z {
                            let ci = c_row + x as usize;
                            let ca = ci * 2;
                            let cho = ci & (HPAGE - 1);
                            cw_cached = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                            ch_cached = u32::from(hid_c[cho]);
                            ((ch_cached << 5 | (cw_cached & 1) << 7) & 0xe0) as i32
                        } else {
                            0xe0
                        };
                        let mut z_cov = cvg_count;
                        let d = pixel::run_depth_test_inline(ctx, z, cur_depth, cur_dz, &mut z_cov, mem_cvg >> 5);
                        if !(d.pass && (!ctx.aa || z_cov != 0)) {
                            continue;
                        }
                        scratch.hits_z_cov[n] = z_cov as u8;
                        scratch.hits_d_bits[n] = d.pack();
                        scratch.hits_mem_cvg[n] = mem_cvg as u8;
                        scratch.hits_aux16[n] = cw_cached as u16;
                        scratch.hits_aux8[n] = ch_cached as u8;
                    }
                } else {
                    let (cur_depth, cur_dz) = if ctx.z_compare {
                        let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
                        let dh = match &hid_d_mut {
                            Some(hd) => hd[dho],
                            None => hid_d_ref[dho],
                        };
                        ((dw >> 2) as i32, (u32::from(dh) | (dw & 3) << 2) as i32)
                    } else {
                        (0, 0)
                    };
                    if ctx.z_compare && pixel::early_z_conservatively_fails(ctx, z, cur_depth, cur_dz) {
                        continue;
                    }
                    scratch.hits_z_cov[n] = cvg_count as u8;
                    scratch.hits_aux16[n] = cur_depth as u16;
                    scratch.hits_aux8[n] = cur_dz as u8;
                }

                scratch.hits_i[n] = x as u16;
                scratch.hits_cov[n] = coverage as u8;
                scratch.hits_flags[n] = is_interior as u8;
                scratch.hits_z[n] = z;
                n += 1;
            }
        }

        if n == 0 {
            bx = ex + 1;
            continue;
        }

        // Phase 2: batch LOD + ST projection + texture sampling via `sample_span_rgba`.
        let full_chunk = n == (ex - bx + 1) as usize;
        let mut tex1_aliases_tex0 = false;
        if ctx.need_st {
            if let Some(ref mut ls) = lod_step {
                let meta = ls.compute_batch(n, -sp.base_x, ctx.texel1_only_when_lod_nonzero, ctx.uses_texel0, scratch);
                tex1_aliases_tex0 = sample_trilinear_batch(ctx, tmem, n, &meta, ctx.uses_texel0, ctx.uses_texel1, scratch);
            } else {
                let contiguous_base = if full_chunk { Some(bx as usize) } else { None };
                project_st_hits(
                    sp.stzw, ds, dt, dw_step, -sp.base_x, n, contiguous_base,
                    ctx.perspective, const_w, row_rcp, scratch,
                );
                if ctx.uses_texel0 {
                    sample_tile_slice(ctx, const_t0, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex0[..n]);
                }
                if ctx.uses_texel1 {
                    if const_tex1_alias {
                        tex1_aliases_tex0 = true;
                    } else if const_tex1_zero {
                        scratch.tex1[..n].fill([0; 4]);
                    } else {
                        sample_tile_slice(ctx, const_t1, tmem, &scratch.sts[..n], &mut scratch.st_work[..n], &mut scratch.tex1[..n]);
                    }
                }
            }
        }

        // Phase 3: shade, combine, alpha-test, blend, and write RGBA5551 + depth.
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let v_zero = i32x4_splat(0);
            let linear_interior_shade = ctx.need_shade
                && bx >= inner_x0
                && ex <= inner_x1
                && simd_rgb::shade_linear_in_range(
                    i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(bx - sp.base_x))),
                    v_dr,
                    (ex - bx + 1) as usize,
                );
            let batch_write_z = fast_interior_z && full_chunk && !ctx.alpha_test && hid_d_mut.is_some();
            for k in 0..n {
                let x = i32::from(scratch.hits_i[k]);
                let dx = x - sp.base_x;
                let cov = u32::from(scratch.hits_cov[k]);
                let is_interior = scratch.hits_flags[k] != 0;
                let z = scratch.hits_z[k];

                let v_shade = if ctx.need_shade {
                    if linear_interior_shade {
                        u32x4_shr(i32x4_add(v_rgba, i32x4_mul(v_dr, i32x4_splat(dx))), 16)
                    } else if is_interior {
                        simd_rgb::shade(v_rgba, v_dr, dx)
                    } else {
                        interpolate_rgba_v128(v_rgba, v_dr, &attr.drgba_dx, &attr.drgba_dy, dx, cov)
                    }
                } else {
                    v_zero
                };
                let shade_a = i32x4_extract_lane::<3>(v_shade);

                let mut noise = 0u32;
                if ctx.need_noise && (!ctx.noise_only_shade_alpha || ((shade_a & 7) != 0 && shade_a < 0xf8)) {
                    noise = reseed_noise(x as u32, y as u32, prim_index);
                }

                let col = (x & 3) as usize;
                let rgb_dith = if rgb_dith_noise { (noise & 0x1ff) as i32 } else { rgb_dith_row[col] };
                let alpha_dith = if alpha_dith_noise { (noise & 7) as i32 } else { alpha_dith_row[col] };

                let v_tex0 = if ctx.uses_texel0 { simd_rgb::load4(scratch.tex0[k]) } else { v_zero };
                let v_tex1 = if !ctx.uses_texel1 {
                    v_zero
                } else if tex1_aliases_tex0 {
                    v_tex0
                } else {
                    simd_rgb::load4(scratch.tex1[k])
                };
                let lod_frac = if multi_mip_lod { scratch.hits_lod[k] } else { const_lod };

                let mut cvg_count = if ctx.early_z {
                    if is_interior { 8 } else { cov.count_ones() as i32 }
                } else {
                    i32::from(scratch.hits_z_cov[k])
                };

                let mut alpha_reference = 0;
                let (v_comb0, t0_c1, t1_c1, noise_c1) = if ctx.multi_cycle {
                    let (vc0, aref) = pixel::combiner_cycle0_v128(
                        &ctx.consts[0],
                        v_shade,
                        v_tex0,
                        v_tex1,
                        lod_frac,
                        noise_combiner(noise),
                        &ctx.comb[0],
                        ctx.rgb_mul_zero[0],
                        ctx.alpha_mul_zero[0],
                        alpha_dith,
                        cvg_count,
                        ctx.cvg_times_alpha,
                        ctx.alpha_cvg_select,
                        ctx.alpha_test,
                    );
                    alpha_reference = aref;
                    let n1 = if ctx.need_noise_dual {
                        noise_combiner(reseed_noise((x + 1023) as u32, (y + 7) as u32, prim_index.wrapping_add(11)))
                    } else {
                        noise_combiner(noise)
                    };
                    (vc0, v_tex1, v_tex0, n1)
                } else {
                    (v_zero, v_tex0, v_tex1, noise_combiner(noise))
                };
                let (v_combined, final_a) = pixel::combiner_cycle1_v128(
                    &ctx.consts[1],
                    v_shade,
                    v_comb0,
                    t0_c1,
                    t1_c1,
                    lod_frac,
                    noise_c1,
                    &ctx.comb[1],
                    ctx.rgb_mul_zero[1],
                    ctx.alpha_mul_zero[1],
                    alpha_dith,
                    &mut cvg_count,
                    ctx.cvg_times_alpha,
                    ctx.alpha_cvg_select,
                    ctx.multi_cycle,
                );
                if !ctx.multi_cycle {
                    alpha_reference = final_a;
                }

                if ctx.aa && cvg_count == 0 {
                    continue;
                }
                if ctx.alpha_test {
                    let threshold = if ctx.alpha_test_dither { (noise & 0xff) as i32 } else { alpha_thresh_const };
                    if alpha_reference < threshold {
                        continue;
                    }
                }

                let ci = c_row + x as usize;
                let ca = ci * 2;
                let cho = ci & (HPAGE - 1);

                let (w, h_out) = if !ctx.early_z && opaque_fast_ok && cvg_count == 8 && simple_z_ok {
                    if ctx.z_compare {
                        let cur_depth = i32::from(scratch.hits_aux16[k]);
                        if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
                            continue;
                        }
                    }
                    let w = if rgb_dith_noise {
                        simd_rgb::pack_5551_dith3(v_combined, ctx.dither_en, rgb_dith, 1)
                    } else {
                        simd_rgb::pack_5551_v(v_combined, ctx.dither_en, v_dith_row[col], 1)
                    };
                    (w, 3u8)
                } else {
                    let mut fast_opaque = None;
                    let mut v_mem = v_zero;
                    let (d, z_cov, mem_cvg) = if ctx.early_z {
                        let d = pixel::DepthOut::unpack_pass(scratch.hits_d_bits[k]);
                        let z_cov = i32::from(scratch.hits_z_cov[k]);
                        let mut mem_cvg_val = i32::from(scratch.hits_mem_cvg[k]);
                        if opaque_fast_ok && !d.blend_en && (!ctx.color_on_cvg || d.coverage_wrap) {
                            let cov_u = if ctx.cvg_mode == 2 { 7u32 } else { ((z_cov - 1) & 7) as u32 };
                            let w = if rgb_dith_noise {
                                simd_rgb::pack_5551_dith3(v_combined, ctx.dither_en, rgb_dith, cov_u >> 2)
                            } else {
                                simd_rgb::pack_5551_v(v_combined, ctx.dither_en, v_dith_row[col], cov_u >> 2)
                            };
                            fast_opaque = Some((w, (cov_u & 3) as u8));
                        } else if need_mem_color || (fast_interior_z && read_color_for_z) {
                            let cw = if read_color_for_z && !fast_interior_z {
                                u32::from(scratch.hits_aux16[k])
                            } else {
                                u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1])
                            };
                            if fast_interior_z && read_color_for_z {
                                let ch = u32::from(hid_c[cho]);
                                mem_cvg_val = ((ch << 5 | (cw & 1) << 7) & 0xe0) as i32;
                            }
                            if need_mem_color {
                                v_mem = i32x4(
                                    (cw >> 8 & 0xf8) as i32,
                                    (cw >> 3 & 0xf8) as i32,
                                    (cw << 2 & 0xf8) as i32,
                                    0,
                                );
                            }
                        }
                        (d, z_cov, mem_cvg_val)
                    } else {
                        let mut mem_cvg = 0xe0i32;
                        if need_mem_color {
                            let cw = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                            let ch = u32::from(hid_c[cho]);
                            v_mem = i32x4(
                                (cw >> 8 & 0xf8) as i32,
                                (cw >> 3 & 0xf8) as i32,
                                (cw << 2 & 0xf8) as i32,
                                0,
                            );
                            if read_color_for_z {
                                mem_cvg = ((ch << 5 | (cw & 1) << 7) & 0xe0) as i32;
                            }
                        }
                        let mut z_cov = cvg_count;
                        let d = pixel::run_depth_test_inline(
                            ctx,
                            z,
                            i32::from(scratch.hits_aux16[k]),
                            i32::from(scratch.hits_aux8[k]),
                            &mut z_cov,
                            mem_cvg >> 5,
                        );
                        if !(d.pass && (!ctx.aa || z_cov != 0)) {
                            continue;
                        }
                        (d, z_cov, mem_cvg)
                    };
                    if let Some(pair) = fast_opaque {
                        pair
                    } else {
                        pixel::blend_rgba5551_pack_v128(
                            ctx,
                            v_mem,
                            v_combined,
                            final_a,
                            (shade_a + alpha_dith).min(0xff),
                            d,
                            z_cov,
                            mem_cvg,
                            rgb_dith_noise,
                            rgb_dith,
                            v_dith_row[col],
                        )
                    }
                };
                ram[ca] = (w >> 8) as u8;
                ram[ca + 1] = w as u8;
                hid_c[cho] = h_out;
                if ca < c_min {
                    c_min = ca;
                }
                c_max = ca + 2;
                if !batch_write_z {
                    if let Some(hd) = hid_d_mut.as_deref_mut() {
                        let di = d_row + x as usize;
                        let da = di * 2;
                        let dho = di & (HPAGE - 1);
                        let zc = pixel::z_compress(z);
                        let dw = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                        ram[da] = (dw >> 8) as u8;
                        ram[da + 1] = dw as u8;
                        hd[dho] = dzc_hid;
                        if da < d_min {
                            d_min = da;
                        }
                        d_max = da + 2;
                    }
                }
            }
            if batch_write_z {
                if let Some(hd) = hid_d_mut.as_deref_mut() {
                    let di0 = d_row + bx as usize;
                    let da0 = di0 * 2;
                    let dho0 = di0 & (HPAGE - 1);
                    pixel::write_z_batch_contiguous(&scratch.hits_z[..n], &mut ram[da0..da0 + n * 2], dzc_lo);
                    hd[dho0..dho0 + n].fill(dzc_hid);
                    if da0 < d_min {
                        d_min = da0;
                    }
                    d_max = da0 + n * 2;
                }
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        for k in 0..n {
            let x = i32::from(scratch.hits_i[k]);
            let dx = x - sp.base_x;
            let cov = u32::from(scratch.hits_cov[k]);
            let is_interior = scratch.hits_flags[k] != 0;
            let z = scratch.hits_z[k];

            let shade = if ctx.need_shade {
                interpolate_rgba(&sp.rgba, &attr.drgba_dx, &attr.drgba_dy, dx, cov, is_interior)
            } else {
                [0; 4]
            };

            let mut noise = 0u32;
            if ctx.need_noise && (!ctx.noise_only_shade_alpha || ((shade[3] & 7) != 0 && shade[3] < 0xf8)) {
                noise = reseed_noise(x as u32, y as u32, prim_index);
            }

            let col = (x & 3) as usize;
            let rgb_dith = if rgb_dith_noise { (noise & 0x1ff) as i32 } else { rgb_dith_row[col] };
            let alpha_dith = if alpha_dith_noise { (noise & 7) as i32 } else { alpha_dith_row[col] };

            let texel0 = if ctx.uses_texel0 { scratch.tex0[k] } else { [0; 4] };
            let texel1 = if !ctx.uses_texel1 {
                [0; 4]
            } else if tex1_aliases_tex0 {
                texel0
            } else {
                scratch.tex1[k]
            };
            let lod_frac = if multi_mip_lod { scratch.hits_lod[k] } else { const_lod };

            let mut cvg_count = if ctx.early_z {
                if is_interior { 8 } else { cov.count_ones() as i32 }
            } else {
                i32::from(scratch.hits_z_cov[k])
            };

            let mut inputs = pixel::CombinerInputs {
                consts: if ctx.multi_cycle { &ctx.consts[0] } else { &ctx.consts[1] },
                shade,
                combined: [0; 4],
                texel0,
                texel1,
                lod_frac,
                noise: noise_combiner(noise),
            };
            let mut alpha_reference = 0;
            if ctx.multi_cycle {
                let (comb0, aref) = pixel::combiner_cycle0(
                    &inputs,
                    &ctx.comb[0],
                    ctx.rgb_mul_zero[0],
                    ctx.alpha_mul_zero[0],
                    alpha_dith,
                    cvg_count,
                    ctx.cvg_times_alpha,
                    ctx.alpha_cvg_select,
                    ctx.alpha_test,
                );
                alpha_reference = aref;
                inputs.combined = comb0;
                inputs.consts = &ctx.consts[1];
                inputs.texel0 = texel1;
                inputs.texel1 = texel0;
                if ctx.need_noise_dual {
                    let n2 = reseed_noise((x + 1023) as u32, (y + 7) as u32, prim_index.wrapping_add(11));
                    inputs.noise = noise_combiner(n2);
                }
            }
            let combined = pixel::combiner_cycle1(
                &inputs,
                &ctx.comb[1],
                ctx.rgb_mul_zero[1],
                ctx.alpha_mul_zero[1],
                alpha_dith,
                &mut cvg_count,
                ctx.cvg_times_alpha,
                ctx.alpha_cvg_select,
            );
            if !ctx.multi_cycle {
                alpha_reference = combined[3];
            }

            if ctx.aa && cvg_count == 0 {
                continue;
            }
            if ctx.alpha_test {
                let threshold = if ctx.alpha_test_dither { (noise & 0xff) as i32 } else { alpha_thresh_const };
                if alpha_reference < threshold {
                    continue;
                }
            }

            let ci = c_row + x as usize;
            let ca = ci * 2;
            let cho = ci & (HPAGE - 1);

            let (w, h_out) = if !ctx.early_z && opaque_fast_ok && cvg_count == 8 && simple_z_ok {
                if ctx.z_compare {
                    let cur_depth = i32::from(scratch.hits_aux16[k]);
                    if cur_depth != 0x3fff && z >= pixel::z_decompress(cur_depth) {
                        continue;
                    }
                }
                let rgb = if ctx.dither_en {
                    pixel::rgb_dither([combined[0], combined[1], combined[2]], rgb_dith)
                } else {
                    [combined[0], combined[1], combined[2]]
                };
                let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | 1;
                (w, 3u8)
            } else {
                let mut fast_opaque = None;
                let mut mem_color = [0i32; 4];
                let (d, z_cov, mem_cvg) = if ctx.early_z {
                    let d = pixel::DepthOut::unpack_pass(scratch.hits_d_bits[k]);
                    let z_cov = i32::from(scratch.hits_z_cov[k]);
                    let mut mem_cvg_val = i32::from(scratch.hits_mem_cvg[k]);
                    if opaque_fast_ok && !d.blend_en && (!ctx.color_on_cvg || d.coverage_wrap) {
                        let cov_u = if ctx.cvg_mode == 2 { 7u32 } else { ((z_cov - 1) & 7) as u32 };
                        let rgb = if ctx.dither_en {
                            pixel::rgb_dither([combined[0], combined[1], combined[2]], rgb_dith)
                        } else {
                            [combined[0], combined[1], combined[2]]
                        };
                        let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | (cov_u >> 2);
                        fast_opaque = Some((w, (cov_u & 3) as u8));
                    } else if need_mem_color || (fast_interior_z && read_color_for_z) {
                        let (cw, ch) = if read_color_for_z && !fast_interior_z {
                            (u32::from(scratch.hits_aux16[k]), u32::from(scratch.hits_aux8[k]))
                        } else {
                            (u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]), u32::from(hid_c[cho]))
                        };
                        if fast_interior_z && read_color_for_z {
                            mem_cvg_val = ((ch << 5 | (cw & 1) << 7) & 0xe0) as i32;
                        }
                        if need_mem_color {
                            mem_color = [
                                (cw >> 8 & 0xf8) as i32,
                                (cw >> 3 & 0xf8) as i32,
                                (cw << 2 & 0xf8) as i32,
                                ((ch << 5 | (cw & 1) << 7) & 0xff) as i32,
                            ];
                        }
                    }
                    (d, z_cov, mem_cvg_val)
                } else {
                    let mut mem_cvg = 0xe0i32;
                    if need_mem_color {
                        let cw = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                        let ch = u32::from(hid_c[cho]);
                        mem_color = [
                            (cw >> 8 & 0xf8) as i32,
                            (cw >> 3 & 0xf8) as i32,
                            (cw << 2 & 0xf8) as i32,
                            ((ch << 5 | (cw & 1) << 7) & 0xff) as i32,
                        ];
                        if read_color_for_z {
                            mem_cvg = mem_color[3] & 0xe0;
                        }
                    }
                    let mut z_cov = cvg_count;
                    let d = pixel::run_depth_test_inline(
                        ctx,
                        z,
                        i32::from(scratch.hits_aux16[k]),
                        i32::from(scratch.hits_aux8[k]),
                        &mut z_cov,
                        mem_cvg >> 5,
                    );
                    if !(d.pass && (!ctx.aa || z_cov != 0)) {
                        continue;
                    }
                    (d, z_cov, mem_cvg)
                };
                if let Some(pair) = fast_opaque {
                    pair
                } else {
                    let shaded = Shaded {
                        combined,
                        z,
                        dith: rgb_dith,
                        coverage: cvg_count,
                        shade_alpha: (shade[3] + alpha_dith).min(0xff),
                    };
                    pixel::blend_rgba5551_pack(ctx, mem_color, &shaded, d, z_cov, mem_cvg)
                }
            };
            ram[ca] = (w >> 8) as u8;
            ram[ca + 1] = w as u8;
            hid_c[cho] = h_out;
            if ca < c_min {
                c_min = ca;
            }
            c_max = ca + 2;
            if let Some(hd) = hid_d_mut.as_deref_mut() {
                let di = d_row + x as usize;
                let da = di * 2;
                let dho = di & (HPAGE - 1);
                let zc = pixel::z_compress(z);
                let dw = ((zc << 2) as u32 | dzc_lo) & 0xffff;
                ram[da] = (dw >> 8) as u8;
                ram[da + 1] = dw as u8;
                hd[dho] = dzc_hid;
                if da < d_min {
                    d_min = da;
                }
                d_max = da + 2;
            }
        }

        bx = ex + 1;
    }

    if c_max > 0 {
        dirty.mark(c_min, c_max - c_min);
    }
    if d_max > 0 {
        dirty.mark(d_min, d_max - d_min);
    }
    true
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_rgba5551_unbatched(
    ctx: &Ctx,
    tmem: &[u16; 2048],
    hid_c: &mut [u8; HPAGE],
    mut hid_d_mut: Option<&mut [u8; HPAGE]>,
    hid_d_ref: &[u8; HPAGE],
    ram: &mut [u8],
    dirty: &mut Dirty,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    next: Option<&Span>,
    y: i32,
    prim_index: u32,
    cx0: i32,
    cx1: i32,
    inner_x0: i32,
    inner_x1: i32,
    c_row: usize,
    d_row: usize,
    need_mem_color: bool,
    read_color_for_z: bool,
) {
    let mut c_min = usize::MAX;
    let mut c_max = 0usize;
    let mut d_min = usize::MAX;
    let mut d_max = 0usize;

    for x in cx0..=cx1 {
        let (coverage, cvg_count, is_interior) = if x >= inner_x0 && x <= inner_x1 {
            (0xffu32, 8i32, true)
        } else {
            let cov = compute_coverage(&sp.xleft, &sp.xright, x);
            if cov == 0 || (!ctx.aa && cov & 1 == 0) {
                continue;
            }
            (cov, cov.count_ones() as i32, false)
        };
        let dx = x - sp.base_x;
        let ci = c_row + x as usize;
        let ca = ci * 2;
        let cho = ci & (HPAGE - 1);
        let di = d_row + x as usize;
        let da = di * 2;
        let dho = di & (HPAGE - 1);

        let z = if ctx.need_z {
            compute_z(sp, attr, dx, coverage, is_interior)
        } else {
            0
        };

        let mut cur_depth = 0i32;
        let mut cur_dz = 0i32;
        if ctx.z_compare {
            let dw = u32::from(ram[da]) << 8 | u32::from(ram[da + 1]);
            cur_depth = (dw >> 2) as i32;
            let dh = match &hid_d_mut {
                Some(hd) => hd[dho],
                None => hid_d_ref[dho],
            };
            cur_dz = (u32::from(dh) | (dw & 3) << 2) as i32;
        }

        let mut mem_color = [0i32; 4];
        let mut mem_cvg = 0xe0i32;
        let (shaded, d, z_cov) = if ctx.early_z {
            let mut cw_cached = 0u32;
            let mut ch_cached = 0u32;
            let mut color_loaded = false;
            if read_color_for_z {
                cw_cached = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                ch_cached = u32::from(hid_c[cho]);
                mem_cvg = ((ch_cached << 5 | (cw_cached & 1) << 7) & 0xe0) as i32;
                color_loaded = true;
            }
            let mut z_cov = cvg_count;
            let d = pixel::run_depth_test(ctx, z, cur_depth, cur_dz, &mut z_cov, mem_cvg >> 5);
            if !(d.pass && (!ctx.aa || z_cov != 0)) {
                continue;
            }
            let Some(shaded) = shade_pixel_with(
                ctx, tmem, setup, attr, sp, next, x, y, prim_index, coverage, cvg_count, is_interior, z,
            ) else {
                continue;
            };
            if need_mem_color {
                let (cw, ch) = if color_loaded {
                    (cw_cached, ch_cached)
                } else {
                    (u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]), u32::from(hid_c[cho]))
                };
                mem_color = [
                    (cw >> 8 & 0xf8) as i32,
                    (cw >> 3 & 0xf8) as i32,
                    (cw << 2 & 0xf8) as i32,
                    ((ch << 5 | (cw & 1) << 7) & 0xff) as i32,
                ];
            }
            (shaded, d, z_cov)
        } else {
            if ctx.z_compare && pixel::early_z_conservatively_fails(ctx, z, cur_depth, cur_dz) {
                continue;
            }
            let Some(shaded) = shade_pixel_with(
                ctx, tmem, setup, attr, sp, next, x, y, prim_index, coverage, cvg_count, is_interior, z,
            ) else {
                continue;
            };
            if need_mem_color {
                let cw = u32::from(ram[ca]) << 8 | u32::from(ram[ca + 1]);
                let ch = u32::from(hid_c[cho]);
                mem_color = [
                    (cw >> 8 & 0xf8) as i32,
                    (cw >> 3 & 0xf8) as i32,
                    (cw << 2 & 0xf8) as i32,
                    ((ch << 5 | (cw & 1) << 7) & 0xff) as i32,
                ];
                if read_color_for_z {
                    mem_cvg = mem_color[3] & 0xe0;
                }
            }
            let mut z_cov = shaded.coverage;
            let d = pixel::run_depth_test(ctx, z, cur_depth, cur_dz, &mut z_cov, mem_cvg >> 5);
            if !(d.pass && (!ctx.aa || z_cov != 0)) {
                continue;
            }
            (shaded, d, z_cov)
        };
        let (rgb, new_cvg) = pixel::blend_rgba5551(ctx, mem_color, &shaded, d, z_cov, mem_cvg);
        let cov_u = (new_cvg as u32) & 7;
        let w = (rgb[0] as u32 & 0xf8) << 8 | (rgb[1] as u32 & 0xf8) << 3 | (rgb[2] as u32 & 0xf8) >> 2 | (cov_u >> 2);
        ram[ca] = (w >> 8) as u8;
        ram[ca + 1] = w as u8;
        hid_c[cho] = (cov_u & 3) as u8;
        if ca < c_min {
            c_min = ca;
        }
        c_max = ca + 2;
        if let Some(hd) = hid_d_mut.as_deref_mut() {
            let zc = pixel::z_compress(z);
            let dzc = ctx.dz_compressed;
            let dw = ((zc << 2) as u32 | (dzc >> 2) as u32) & 0xffff;
            ram[da] = (dw >> 8) as u8;
            ram[da + 1] = dw as u8;
            hd[dho] = (dzc & 3) as u8;
            if da < d_min {
                d_min = da;
            }
            d_max = da + 2;
        }
    }

    if c_max > 0 {
        dirty.mark(c_min, c_max - c_min);
    }
    if d_max > 0 {
        dirty.mark(d_min, d_max - d_min);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn draw_span_generic(
    ctx: &Ctx,
    fb: &Fb,
    tmem: &[u16; 2048],
    hidden: &mut Hidden,
    ram: &mut [u8],
    dirty: &mut Dirty,
    px: &mut Px,
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    next: Option<&Span>,
    y: i32,
    prim_index: u32,
    x0: i32,
    x1: i32,
    inner_x0: i32,
    inner_x1: i32,
    need_mem_color: bool,
    read_color_for_z: bool,
) {
    if ctx.early_z {
        for x in x0..=x1 {
            let (coverage, cvg_count, is_interior) = if x >= inner_x0 && x <= inner_x1 {
                (0xffu32, 8i32, true)
            } else {
                let cov = compute_coverage(&sp.xleft, &sp.xright, x);
                if cov == 0 || (!ctx.aa && cov & 1 == 0) {
                    continue;
                }
                (cov, cov.count_ones() as i32, false)
            };
            let dx = x - sp.base_x;
            let z = compute_z(sp, attr, dx, coverage, is_interior);
            px.load_depth(fb, hidden, ram, x as u32, y as u32);
            let mem_cvg = if read_color_for_z {
                px.load_color(fb, hidden, ram, x as u32, y as u32);
                px.color_alpha_cvg()
            } else {
                0xe0
            };
            let mut z_cov = cvg_count;
            let d = pixel::run_depth_test(ctx, z, px.depth(), px.dz(), &mut z_cov, mem_cvg >> 5);
            if !(d.pass && (!ctx.aa || z_cov != 0)) {
                continue;
            }
            let Some(shaded) = shade_pixel_with(
                ctx, tmem, setup, attr, sp, next, x, y, prim_index, coverage, cvg_count, is_interior, z,
            ) else {
                continue;
            };
            if need_mem_color && !read_color_for_z {
                px.load_color(fb, hidden, ram, x as u32, y as u32);
            } else if !need_mem_color {
                px.set_cindex(fb, x as u32, y as u32);
            }
            pixel::finish_blend(ctx, fb, px, &shaded, d, z_cov, mem_cvg);
            px.store(fb, hidden, ram, dirty);
        }
    } else {
        for x in x0..=x1 {
            let (coverage, cvg_count, is_interior) = if x >= inner_x0 && x <= inner_x1 {
                (0xffu32, 8i32, true)
            } else {
                let cov = compute_coverage(&sp.xleft, &sp.xright, x);
                if cov == 0 || (!ctx.aa && cov & 1 == 0) {
                    continue;
                }
                (cov, cov.count_ones() as i32, false)
            };
            let dx = x - sp.base_x;
            let z = if ctx.need_z {
                compute_z(sp, attr, dx, coverage, is_interior)
            } else {
                0
            };
            let Some(shaded) = shade_pixel_with(
                ctx, tmem, setup, attr, sp, next, x, y, prim_index, coverage, cvg_count, is_interior, z,
            ) else {
                continue;
            };
            if need_mem_color {
                px.load_color(fb, hidden, ram, x as u32, y as u32);
            } else {
                px.set_cindex(fb, x as u32, y as u32);
            }
            if ctx.z_compare {
                px.load_depth(fb, hidden, ram, x as u32, y as u32);
            } else if ctx.z_update {
                px.set_dindex(fb, x as u32, y as u32);
            } else {
                px.clear_depth_dirty();
            }
            pixel::depth_blend(ctx, fb, px, &shaded);
            px.store(fb, hidden, ram, dirty);
        }
    }
}

fn interpolate_st_copy(sp: &Span, dstzw_dx: &[i32; 4], x: i32, perspective: bool, flip: bool, fb: &Fb) -> ([i32; 2], i32) {
    let dx = if flip { x - sp.start_x } else { sp.end_x - x };
    let snapped = dx & fb.dx_mask;
    let s_offset = dx - snapped;
    let lerp_dx = (dx >> fb.dx_shift) * if flip { 1 } else { -1 };
    let mut stw = [0i32; 3];
    for (k, &c) in [0usize, 1, 3].iter().enumerate() {
        stw[k] = sp.stzw[c].wrapping_add((dstzw_dx[c] & !0x1f).wrapping_mul(lerp_dx)) >> 16;
    }
    let st = if perspective {
        let mut o = false;
        texture::perspective_divide(stw, &mut o)
    } else {
        [stw[0], stw[1]]
    };
    (st, s_offset)
}

fn interpolate_st_single(stzw: &[i32; 4], dstzw_dx: &[i32; 4], dx: i32, perspective: bool) -> [i32; 2] {
    let mut stw = [0i32; 3];
    for (k, &c) in [0usize, 1, 3].iter().enumerate() {
        stw[k] = stzw[c].wrapping_add((dstzw_dx[c] & !0x1f).wrapping_mul(dx)) >> 16;
    }
    if perspective {
        let mut o = false;
        texture::perspective_divide(stw, &mut o)
    } else {
        [stw[0], stw[1]]
    }
}

#[inline]
fn clamp_9bit(v: i32) -> i32 {
    ((((v - 0x80) << 23) >> 23) + 0x80).clamp(0, 0xff)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn interpolate_rgba_v128(
    v_rgba: std::arch::wasm32::v128,
    v_dx: std::arch::wasm32::v128,
    drgba_dx: &[i32; 4],
    drgba_dy: &[i32; 4],
    dx: i32,
    coverage: u32,
) -> std::arch::wasm32::v128 {
    use std::arch::wasm32::*;
    let v = i32x4_add(v_rgba, i32x4_mul(v_dx, i32x4_splat(dx)));
    let first = coverage.trailing_zeros() as i32;
    let yoff = first >> 1;
    let xoff = ((first & 1) << 1) + (yoff & 1);
    let s = i32x4_shl(i32x4_shr(i32x4_shl(v, 2), 16), 2);
    let v_dx_full = simd_rgb::load4(*drgba_dx);
    let v_dy = simd_rgb::load4(*drgba_dy);
    let adj = i32x4_add(
        i32x4_add(s, i32x4_mul(i32x4_shr(v_dx_full, 14), i32x4_splat(xoff))),
        i32x4_mul(i32x4_shr(v_dy, 14), i32x4_splat(yoff)),
    );
    simd_rgb::clamp_9bit(i32x4_shr(adj, 4))
}

/// interpolation.h `interpolate_rgba`.
#[inline(always)]
fn interpolate_rgba(rgba: &[i32; 4], drgba_dx: &[i32; 4], drgba_dy: &[i32; 4], dx: i32, coverage: u32, is_interior: bool) -> [i32; 4] {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let v_rgba = simd_rgb::load4(*rgba);
        let v_dx_full = simd_rgb::load4(*drgba_dx);
        let v_dx = v128_and(v_dx_full, i32x4_splat(!0x1f));
        let v = i32x4_add(v_rgba, i32x4_mul(v_dx, i32x4_splat(dx)));
        let snapped = if is_interior {
            i32x4_shr(i32x4_shl(v, 2), 18)
        } else {
            let first = coverage.trailing_zeros() as i32;
            let yoff = first >> 1;
            let xoff = ((first & 1) << 1) + (yoff & 1);
            let s = i32x4_shl(i32x4_shr(i32x4_shl(v, 2), 16), 2);
            let v_dy = simd_rgb::load4(*drgba_dy);
            let adj = i32x4_add(
                i32x4_add(s, i32x4_mul(i32x4_shr(v_dx_full, 14), i32x4_splat(xoff))),
                i32x4_mul(i32x4_shr(v_dy, 14), i32x4_splat(yoff)),
            );
            i32x4_shr(adj, 4)
        };
        let clamped = simd_rgb::clamp_9bit(snapped);
        let mut out = [0i32; 4];
        // SAFETY: `[i32; 4]` is 16 contiguous writable bytes; Wasm `v128.store` accepts any alignment.
        unsafe { v128_store(out.as_mut_ptr().cast(), clamped) };
        out
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        if is_interior {
            let mut out = [0; 4];
            for i in 0..4 {
                let v = rgba[i].wrapping_add((drgba_dx[i] & !0x1f).wrapping_mul(dx));
                let snapped = (((v >> 14) as i16 as i32) << 2) >> 4;
                out[i] = clamp_9bit(snapped);
            }
            return out;
        }
        let first = coverage.trailing_zeros() as i32;
        let yoff = first >> 1;
        let xoff = ((first & 1) << 1) + (yoff & 1);
        let mut out = [0; 4];
        for i in 0..4 {
            let v = rgba[i].wrapping_add((drgba_dx[i] & !0x1f).wrapping_mul(dx));
            let mut snapped = (v >> 14) as i16 as i32;
            snapped <<= 2;
            snapped = snapped
                .wrapping_add(xoff.wrapping_mul(drgba_dx[i] >> 14))
                .wrapping_add(yoff.wrapping_mul(drgba_dy[i] >> 14));
            snapped >>= 4;
            out[i] = clamp_9bit(snapped);
        }
        out
    }
}

/// clamping.h `clamp_z`.
#[inline]
fn clamp_z(z: i32) -> i32 {
    let z = (((z - (1 << 17)) << 13) >> 13) + (1 << 17);
    z.clamp(0, 0x3ffff)
}

#[inline]
fn compute_z(sp: &Span, attr: &Attr, dx: i32, coverage: u32, is_interior: bool) -> i32 {
    let z = sp.stzw[2].wrapping_add(attr.dstzw_dx[2].wrapping_mul(dx));
    let mut snapped = (z >> 10) << 2;
    if !is_interior {
        let first = coverage.trailing_zeros() as i32;
        let yoff = first >> 1;
        let xoff = ((first & 1) << 1) + (yoff & 1);
        snapped = snapped
            .wrapping_add(xoff.wrapping_mul(attr.dstzw_dx[2] >> 10))
            .wrapping_add(yoff.wrapping_mul(attr.dstzw_dy[2] >> 10));
    }
    clamp_z(snapped >> 5)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn shade_pixel_with(
    c: &Ctx,
    tmem: &[u16; 2048],
    setup: &Setup,
    attr: &Attr,
    sp: &Span,
    next: Option<&Span>,
    x: i32,
    y: i32,
    prim_index: u32,
    coverage: u32,
    mut cvg_count: i32,
    is_interior: bool,
    z: i32,
) -> Option<Shaded> {
    let flip = setup.flags & FLIP != 0;
    let dx = x - sp.base_x;
    let dir = if flip { 1 } else { -1 };
    let shade = if c.need_shade {
        interpolate_rgba(&sp.rgba, &attr.drgba_dx, &attr.drgba_dy, dx, coverage, is_interior)
    } else {
        [0; 4]
    };
    let mut noise = 0u32;
    if c.need_noise && (!c.noise_only_shade_alpha || ((shade[3] & 7) != 0 && shade[3] < 0xf8)) {
        noise = reseed_noise(x as u32, y as u32, prim_index);
    }

    let mut texel0 = [0i32; 4];
    let mut texel1 = [0i32; 4];
    let mut lod_frac = 0;

    if c.need_st {
        // interpolate_stz
        let mut overflow = false;
        let ds = attr.dstzw_dx[0] & !0x1f;
        let dt = attr.dstzw_dx[1] & !0x1f;
        let s_raw = sp.stzw[0].wrapping_add(ds.wrapping_mul(dx));
        let t_raw = sp.stzw[1].wrapping_add(dt.wrapping_mul(dx));
        let mut st;
        let mut tile0 = setup.tile & 7;
        let mut tile1 = (tile0 + 1) & 7;
        if !c.uses_lod {
            st = if c.perspective {
                let dw = attr.dstzw_dx[3] & !0x1f;
                let w_raw = sp.stzw[3].wrapping_add(dw.wrapping_mul(dx));
                texture::perspective_divide([s_raw >> 16, t_raw >> 16, w_raw >> 16], &mut overflow)
            } else {
                [s_raw >> 16, t_raw >> 16]
            };
        } else {
            let dw = attr.dstzw_dx[3] & !0x1f;
            let w_raw = sp.stzw[3].wrapping_add(dw.wrapping_mul(dx));
            let max_level = setup.tile >> 3;
            if max_level == 0 && !c.sharpen && !c.detail {
                st = if c.perspective {
                    texture::perspective_divide([s_raw >> 16, t_raw >> 16, w_raw >> 16], &mut overflow)
                } else {
                    [s_raw >> 16, t_raw >> 16]
                };
                if c.tex_lod {
                    tile1 = tile0;
                }
                lod_frac = 0xff;
            } else {
                let dw_dy = attr.dstzw_dy[3] & !0x7fff;
                let stw = [s_raw, t_raw, w_raw];
                let stw_dx = [
                    s_raw.wrapping_add(dir * ds),
                    t_raw.wrapping_add(dir * dt),
                    w_raw.wrapping_add(dir * dw),
                ];
                let stw_dy = [
                    s_raw.wrapping_add(attr.dstzw_dy[0] & !0x7fff),
                    t_raw.wrapping_add(attr.dstzw_dy[1] & !0x7fff),
                    w_raw.wrapping_add(dw_dy),
                ];
                let sh = |v: [i32; 3]| [v[0] >> 16, v[1] >> 16, v[2] >> 16];
                let (st_dx, st_dy);
                if c.perspective {
                    let r0 = texture::perspective_rcp(w_raw >> 16);
                    let apply_opt = |s: i32, t: i32, rcp: Option<(i32, i32, i32)>, ov: &mut bool| -> [i32; 2] {
                        if let Some((r, sh, tm)) = rcp {
                            texture::perspective_apply(s, t, r, sh, tm, ov)
                        } else {
                            *ov = true;
                            [0x7fff, 0x7fff]
                        }
                    };
                    st = apply_opt(s_raw >> 16, t_raw >> 16, r0, &mut overflow);
                    st_dx = if dw == 0 {
                        apply_opt(stw_dx[0] >> 16, stw_dx[1] >> 16, r0, &mut overflow)
                    } else {
                        texture::perspective_divide(sh(stw_dx), &mut overflow)
                    };
                    st_dy = if dw_dy == 0 {
                        apply_opt(stw_dy[0] >> 16, stw_dy[1] >> 16, r0, &mut overflow)
                    } else {
                        texture::perspective_divide(sh(stw_dy), &mut overflow)
                    };
                } else {
                    st = [stw[0] >> 16, stw[1] >> 16];
                    st_dx = [stw_dx[0] >> 16, stw_dx[1] >> 16];
                    st_dy = [stw_dy[0] >> 16, stw_dy[1] >> 16];
                }
                lod_frac = texture::compute_lod_2cycle(
                    &mut tile0, &mut tile1, max_level, c.min_lod, st, st_dx, st_dy, overflow, c.tex_lod, c.sharpen, c.detail,
                );
            }
        }

        if c.uses_texel0 {
            texel0 = texture::sample_texture(c, &c.tiles[tile0 as usize], tmem, st, false, c.bilerp0, [0; 4]);
        }
        let mut uses_texel1 = c.uses_texel1;
        if c.uses_pipelined_texel1 {
            let long_span = sp.lodlength >= 8;
            let end_span = x == if flip { sp.end_x } else { sp.start_x };
            match next {
                Some(n) if end_span && long_span => {
                    let stw = [n.stzw[0] >> 16, n.stzw[1] >> 16, n.stzw[3] >> 16];
                    st = if c.perspective {
                        let mut o = false;
                        texture::perspective_divide(stw, &mut o)
                    } else {
                        [stw[0], stw[1]]
                    };
                }
                _ => st = interpolate_st_single(&sp.stzw, &attr.dstzw_dx, dx + dir, c.perspective),
            }
            tile1 = tile0;
            uses_texel1 = true;
        }
        if uses_texel1 {
            texel1 = if c.convert_one && !c.bilerp1 {
                texture::texture_convert_factors(texel0, c.factors)
            } else if (c.texel1_only_when_lod_nonzero && lod_frac == 0)
                || (!c.convert_one
                    && !c.uses_pipelined_texel1
                    && c.uses_texel0
                    && tile1 == tile0
                    && c.bilerp1 == c.bilerp0)
            {
                texel0
            } else {
                texture::sample_texture(c, &c.tiles[tile1 as usize], tmem, st, c.convert_one, c.bilerp1, texel0)
            };
        }
    }

    let (rgb_dith, alpha_dith) = if c.need_dither_coeff {
        pixel::dither_coefficients(x, y >> c.interlace as i32, (c.dither >> 2) as i32, (c.dither & 3) as i32, noise)
    } else {
        (0, 0)
    };

    let mut inputs = pixel::CombinerInputs {
        consts: if c.multi_cycle { &c.consts[0] } else { &c.consts[1] },
        shade,
        combined: [0; 4],
        texel0,
        texel1,
        lod_frac,
        noise: noise_combiner(noise),
    };
    let mut alpha_reference = 0;
    if c.multi_cycle {
        let (comb0, aref) = pixel::combiner_cycle0_cold(
            &inputs,
            &c.comb[0],
            c.rgb_mul_zero[0],
            c.alpha_mul_zero[0],
            alpha_dith,
            cvg_count,
            c.cvg_times_alpha,
            c.alpha_cvg_select,
            c.alpha_test,
        );
        alpha_reference = aref;
        inputs.combined = comb0;
        inputs.consts = &c.consts[1];
        inputs.texel0 = texel1;
        inputs.texel1 = texel0;
        if c.need_noise_dual {
            let n2 = reseed_noise((x + 1023) as u32, (y + 7) as u32, prim_index.wrapping_add(11));
            inputs.noise = noise_combiner(n2);
        }
    }
    let combined = pixel::combiner_cycle1_cold(
        &inputs,
        &c.comb[1],
        c.rgb_mul_zero[1],
        c.alpha_mul_zero[1],
        alpha_dith,
        &mut cvg_count,
        c.cvg_times_alpha,
        c.alpha_cvg_select,
    );
    if !c.multi_cycle {
        alpha_reference = combined[3];
    }

    if c.aa && cvg_count == 0 {
        return None;
    }
    if c.alpha_test {
        let threshold = if c.alpha_test_dither { (noise & 0xff) as i32 } else { c.blend_color[3] };
        if alpha_reference < threshold {
            return None;
        }
    }
    Some(Shaded {
        combined,
        z,
        dith: rgb_dith,
        coverage: cvg_count,
        shade_alpha: (shade[3] + alpha_dith).min(0xff),
    })
}

/// noise.h `reseed_noise`: the 16-bit noise value for a pixel of a primitive.
fn reseed_noise(x: u32, y: u32, p: u32) -> u32 {
    const PRIME: u32 = 1103515245;
    let mut s = [x, y, p];
    for _ in 0..3 {
        s = [
            ((s[0] >> 8) ^ s[1]).wrapping_mul(PRIME),
            ((s[1] >> 8) ^ s[2]).wrapping_mul(PRIME),
            ((s[2] >> 8) ^ s[0]).wrapping_mul(PRIME),
        ];
    }
    (s[0] >> 16) & 0xffff
}

fn noise_combiner(n: u32) -> i32 {
    (((n & 7) << 6) | 0x20) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_coverage_matches_scalar_reference() {
        let mut s = 0x9e37_79b9u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s
        };
        for _ in 0..2000 {
            let x = (next() % 640) as i32;
            let base = (x as u16).wrapping_shl(3);
            let mut xl = [0u16; 4];
            let mut xr = [0u16; 4];
            for k in 0..4 {
                xl[k] = base.wrapping_sub((next() % 12) as u16).wrapping_add((next() % 12) as u16);
                xr[k] = xl[k].wrapping_add((next() % 16) as u16);
            }
            const OFF: [u16; 4] = [0, 4, 2, 6];
            let mut clip = 0u32;
            for (i, &o) in OFF.iter().enumerate() {
                let xs = base.wrapping_add(o);
                if xs < xl[i >> 1] || xs >= xr[i >> 1] {
                    clip |= 1 << i;
                }
                if xs < xl[2 + (i >> 1)] || xs >= xr[2 + (i >> 1)] {
                    clip |= 16 << i;
                }
            }
            assert_eq!(compute_coverage(&xl, &xr, x), !clip & 0xff);
        }
    }

    #[test]
    fn tex_xlu_noz_unshadowed_modes_match_generic() {
        let mut ram_fast = vec![0u8; 64 * 64 * 2];
        for (i, b) in ram_fast.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xff) as u8;
        }
        let mut ram_gen = ram_fast.clone();
        let make_state = || {
            let mut st = RdpState::new();
            let tm = std::sync::Arc::make_mut(&mut st.tmem);
            for (i, slot) in tm.iter_mut().enumerate() {
                *slot = ((i * 257 + 19) as u16) | if i & 3 == 0 { 0 } else { 1 };
            }
            st.color_image = ((0x3fu64) << 56) | (2u64 << 51) | (63u64 << 32);
            st.scissor = ((0x2du64) << 56) | ((64 * 4) << 12) | (64 * 4);
            st.prim = ((0x3au64) << 56) | 0xd0b0_9080;
            st.env = 0x4060_a0c0;
            st.blend = 0x0000_0040;
            // Tile 0: 32x32 RGBA16
            st.tiles[0] = (0x35u64 << 56) | (2u64 << 51) | (8u64 << 41) | (5u64 << 14) | (5u64 << 4);
            st.tile_sizes[0] = (31 * 4) << 12 | (31 * 4);
            // 1-cycle non-Z XLU: bilerp0=1 (bit 43), force_blend=1, m0=[0,0,1,0], image_read=1, cvg_mode=2
            st.other_modes = (0x2fu64 << 56) | (1u64 << 43) | (1u64 << 14) | (2u64 << 8) | (1u64 << 6) | (1u64 << 22);
            st
        };
        // Combine modes previously shadowed by TexShadeXluZ:
        // 0: tex0 * prim, alpha = tex0; 1: tex0, alpha = prim; 2: prim, alpha = tex0 * prim
        let combines = [
            // c1: (tex0 - 0) * prim + 0, a: tex0
            (1u64 << 37) | (3u64 << 32) | (15u64 << 24) | (7u64 << 6) | 1u64,
            // c1: tex0, a: prim
            (15u64 << 37) | (31u64 << 32) | (15u64 << 24) | (1u64 << 6) | 3u64,
            // c1: prim, a: tex0 * prim
            (15u64 << 37) | (31u64 << 32) | (15u64 << 24) | (3u64 << 6) | (1u64 << 21) | (3u64 << 18) | (7u64 << 3) | 7u64,
        ];
        for (idx, &comb) in combines.iter().enumerate() {
            let mut st_fast = make_state();
            let mut st_gen = make_state();
            st_fast.combine = (0x3cu64 << 56) | comb;
            st_gen.combine = st_fast.combine;
            let w = [
                ((48 * 4) << 12) | (40 * 4),
                (4 * 4) << 12 | (4 * 4),
                0,
                (1 << 26) | (1 << 10),
            ];
            let mut df = Dirty::default();
            let mut dg = Dirty::default();
            let mut sf = SpanScratch::new();
            let mut sg = SpanScratch::new();
            GENERIC_FILL.with(|g| g.set(false));
            texture_rectangle(&mut st_fast, &mut ram_fast, w, false, &mut df, &mut sf).unwrap();
            GENERIC_FILL.with(|g| g.set(true));
            texture_rectangle(&mut st_gen, &mut ram_gen, w, false, &mut dg, &mut sg).unwrap();
            GENERIC_FILL.with(|g| g.set(false));
            assert_eq!(ram_fast, ram_gen, "TexXluNoZ mode {idx} color mismatch");
            let mut hf = vec![0u8; 64 * 64];
            let mut hg = vec![0u8; 64 * 64];
            st_fast.hidden.copy_out(0, &mut hf);
            st_gen.hidden.copy_out(0, &mut hg);
            assert_eq!(hf, hg, "TexXluNoZ mode {idx} hidden mismatch");
        }
    }

    #[test]
    fn lod_stepper_handles_i32_min_derivatives_without_overflow() {
        let mut scratch = SpanScratch::new();
        scratch.hits_i[0] = 0;
        scratch.hits_i[1] = 1;
        let mut stepper = LodStepper {
            stzw: [0, 0, 0, 0x0010_0000],
            ds: i32::MIN,
            dt: i32::MIN,
            dw_step: 1,
            ds_dy: 0,
            dt_dy: 0,
            dw_dy: 0,
            base_tile: 0,
            max_level: 2,
            min_lod: 0,
            tex_lod: true,
            sharpen: false,
            detail: false,
            persp: true,
            const_w: false,
            flip: false,
            single_mip: false,
            row_rcp: None,
            row_dy_rcp: None,
            cache_dx: i32::MIN,
            cache_st: [0, 0],
            cache_ov: false,
            cache_rcp: None,
        };
        let meta = stepper.compute_batch(2, 0, false, true, &mut scratch);
        assert!(meta.first_t0 < 8);
    }

    #[test]
    fn two_cycle_texel1_alpha_samples_tile1_when_lod_zero() {
        // 2-cycle outlined-glyph combiner referencing TEXEL1_ALPHA (c0[2]=9) in cycle 0
        // and TEXEL0_ALPHA (c1[2]=8) in cycle 1 with tex_lod=false (lod_frac=0):
        // tile 1 MUST be sampled even when lod_frac == 0.
        let mut s = RdpState::new();
        s.color_image = (0x3fu64 << 56) | (2u64 << 51) | (63u64 << 32); // RGBA5551, w=64, addr=0
        s.scissor = (0x2du64 << 56) | ((64 * 4) << 12) | (64 * 4);
        // 2-cycle (cycle=1), bi_lerp0=1 (bit 43), bi_lerp1=1 (bit 42), force_blend=0, no Z
        s.other_modes = (0x2fu64 << 56) | (1u64 << 52) | (1u64 << 43) | (1u64 << 42);
        // Tile 0 at TMEM 0: IA16 (fmt=3, size=2) with pixel = 0x00FF (intensity=0, alpha=255)
        // Tile 1 at TMEM 8: IA16 (fmt=3, size=2) with pixel = 0xFFFF (intensity=255, alpha=255)
        s.tiles[0] = (0x35u64 << 56) | (3u64 << 53) | (2u64 << 51) | (1u64 << 41);
        s.tiles[1] = (0x35u64 << 56) | (3u64 << 53) | (2u64 << 51) | (1u64 << 41) | (1u64 << 32);
        s.tile_sizes[0] = crate::rdp::sizes_of(0, ((7 * 4) << 12) | (7 * 4));
        s.tile_sizes[1] = crate::rdp::sizes_of(0, ((7 * 4) << 12) | (7 * 4));
        {
            let tm = std::sync::Arc::make_mut(&mut s.tmem);
            for w in &mut tm[0..4] {
                *w = 0x00FF;
            }
            for w in &mut tm[4..8] {
                *w = 0xFFFF;
            }
        }
        // Cycle 0: color = (PRIM - ENV) * TEXEL1_ALPHA + ENV (a=3, b=5, c=9, d=5), alpha = TEXEL0 (d=1)
        // Cycle 1: color = (0 - 0) * 0 + COMBINED (a=15, b=15, c=31, d=0), alpha = COMBINED (d=0)
        // PRIM = green (0x00FF00FF), ENV = red (0xFF0000FF) -> with tile1 alpha=255, output MUST be green!
        s.prim = 0x00FF_00FF;
        s.env = 0xFF00_00FF;
        let comb_hi: u32 = (3 << 20) | (9 << 15) | (7 << 12) | (7 << 9) | (15 << 5) | 31;
        let comb_lo: u32 = (5 << 28) | (5 << 15) | (7 << 12) | (1 << 9) | (15 << 24) | (0 << 6) | 0;
        s.combine = (0x3cu64 << 56) | (u64::from(comb_hi) << 32) | u64::from(comb_lo);

        let mut ram = vec![0u8; 64 * 64 * 2];
        let mut dirty = Dirty::default();
        let mut scratch = SpanScratch::new();
        let rect = [
            ((16 * 4) << 12) | (16 * 4),
            (4 * 4) << 12 | (4 * 4),
            0,
            0,
        ];
        texture_rectangle(&mut s, &mut ram, rect, false, &mut dirty, &mut scratch).unwrap();
        let px_off = (8 * 64 + 8) * 2;
        let px = u16::from_be_bytes([ram[px_off], ram[px_off + 1]]);
        let r5 = (px >> 11) & 31;
        let g5 = (px >> 6) & 31;
        assert!(g5 >= 28 && r5 <= 2, "expected green from tile1 TEXEL1_ALPHA, got r5={r5} g5={g5} (px=0x{px:04x})");
    }
}
