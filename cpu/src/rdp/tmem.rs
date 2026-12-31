//! TMEM loads: `Load Tile`, `Load Block` and `Load TLUT`. @ref LLP 0004
//!
//! Ported from parallel-rdp (MIT, © 2020 Themaister; notice in `rdp.rs`): `rdp_renderer.cpp`
//! (`load_tile`, `load_tile_iteration`) builds the upload description and
//! `shaders/tmem_update.comp` decides, for each TMEM word, which RDRAM word lands there. Its
//! floating-point reciprocals are replaced by integer division: for the non-negative offsets
//! used, `int((offset + 0.5) * (1.0 / n))` is `offset / n`.

use super::RdpState;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Tile,
    Tlut,
    Block,
}

const FMT_YUV: i32 = 1;

/// parallel-rdp `UploadInfo`, with the reciprocals kept as divisors.
#[derive(Clone, Copy, Default)]
struct Upload {
    width: i32,
    height: i32,
    /// Divisor for the smallest candidate T (1 / `min_t_mod`).
    min_t_div: i32,
    /// Divisor for the largest candidate T (1 / `max_t_mod`).
    max_t_div: i32,
    vram_addr: i32,
    vram_width: i32,
    vram_size: i32,
    vram_effective_width: i32,
    tmem_offset: i32,
    tmem_stride_words: i32,
    tmem_size: i32,
    tmem_fmt: i32,
    mode: Option<Mode>,
    dxt: i32,
}

struct Info {
    tex_addr: u32,
    tex_width: u32,
    size: u32,
    slo: u32,
    shi: u32,
    tlo: u32,
    thi: u32,
    mode: Mode,
}

/// One load command (parallel-rdp `op_load_*` then `Renderer::load_tile`).
pub(super) fn load(s: &mut RdpState, ram: &[u8], mode: Mode, w0: u32, w1: u32) -> Result<(), ()> {
    load_range(s, ram, mode, w0, w1).map(|_| ())
}

/// Same as [`load`], returning an exact conservative `(first4, last4)` 4-word TMEM slice (`0..=512`)
/// covering every `tmem` word written by this command (zero 4 KiB copy/diff for parallel RDP staging).
pub(super) fn load_range(
    s: &mut RdpState,
    ram: &[u8],
    mode: Mode,
    w0: u32,
    w1: u32,
) -> Result<(usize, usize), ()> {
    let tile = ((w1 >> 24) & 7) as usize;
    let ti0 = (s.tex_image >> 32) as u32;
    let ti1 = s.tex_image as u32;
    let info = Info {
        tex_addr: ti1 & 0x00ff_ffff,
        tex_width: (ti0 & 0x3ff) + 1,
        size: (ti0 >> 19) & 3,
        slo: (w0 >> 12) & 0xfff,
        shi: (w1 >> 12) & 0xfff,
        tlo: w0 & 0xfff,
        thi: w1 & 0xfff,
        mode,
    };
    if mode == Mode::Tlut && (info.thi >> 2) > (info.tlo >> 2) {
        // Multi-line TLUT loads crash the RDP (parallel-rdp validation).
        return Err(());
    }
    if mode != Mode::Block {
        if (info.thi >> 2) < (info.tlo >> 2) {
            return Ok((0, 0));
        }
        let pixel_count = ((info.shi >> 2).wrapping_sub(info.slo >> 2).wrapping_add(1)) & 0xfff;
        if pixel_count == 0 {
            return Ok((0, 0));
        }
    } else {
        let pixel_count = (info.shi.wrapping_sub(info.slo).wrapping_add(1)) & 0xfff;
        if pixel_count == 0 || pixel_count > 2048 {
            return Ok((0, 0));
        }
    }

    let meta_raw = s.tiles[tile];
    let meta_size = ((meta_raw >> 51) & 3) as u32;
    let meta_fmt = ((meta_raw >> 53) & 7) as u32;
    let meta_stride = (((meta_raw >> 41) & 511) as u32) << 3;
    if mode == Mode::Tile {
        let pixels = ((info.shi >> 2).wrapping_sub(info.slo >> 2).wrapping_add(1)) & 0xfff;
        let mut qwords = ((pixels << meta_size) + 15) >> 4;
        if meta_size > info.size {
            qwords <<= meta_size - info.size;
        } else if meta_size < info.size {
            qwords >>= info.size - meta_size;
        }
        let bytes_per_line = (qwords * 8).max(meta_stride);
        let max_bytes = if meta_fmt == FMT_YUV as u32 { 0x800 } else { 0x1000 };
        let lines = (info.thi >> 2) - (info.tlo >> 2) + 1;
        if bytes_per_line * lines > max_bytes {
            let per_iter = (max_bytes / bytes_per_line) & !1;
            if per_iter == 0 {
                // More than 2 KiB in a single line: parallel-rdp does not support it either.
                return Err(());
            }
            let mut line = 0;
            let mut lo4 = 512usize;
            let mut hi4 = 0usize;
            while line < lines {
                let n = (lines - line).min(per_iter);
                let tlo = info.tlo + (line << 2);
                let part = Info {
                    tlo,
                    thi: tlo + ((n - 1) << 2),
                    ..info
                };
                let (a, b) = iteration(s, ram, tile, &part, line * meta_stride)?;
                if a < b {
                    lo4 = lo4.min(a);
                    hi4 = hi4.max(b);
                }
                line += per_iter;
            }
            let sz = super::sizes_of(info.slo << 12 | info.tlo, info.shi << 12 | info.thi);
            if s.tile_sizes[tile] != sz {
                s.tile_sizes[tile] = sz;
                s.scratch.invalidate_tile(tile);
            }
            return Ok(if lo4 < hi4 { (lo4, hi4) } else { (0, 0) });
        }
    }
    iteration(s, ram, tile, &info, 0)
}

/// parallel-rdp `load_tile_iteration`.
fn iteration(
    s: &mut RdpState,
    ram: &[u8],
    tile: usize,
    info: &Info,
    tmem_offset: u32,
) -> Result<(usize, usize), ()> {
    let sz = super::sizes_of(info.slo << 12 | info.tlo, info.shi << 12 | info.thi);
    if s.tile_sizes[tile] != sz {
        s.tile_sizes[tile] = sz;
        s.scratch.invalidate_tile(tile);
    }
    let raw = s.tiles[tile];
    let meta_offset = (((raw >> 32) & 511) as u32) << 3;
    let meta_stride = (((raw >> 41) & 511) as u32) << 3;
    let meta_size = ((raw >> 51) & 3) as u32;
    let meta_fmt = ((raw >> 53) & 7) as i32;

    if meta_fmt == FMT_YUV && (meta_size != 2 || info.size != 2) {
        return Err(());
    }
    if info.size == 0 {
        // A 4-bit RDRAM image crashes the RDP.
        return Err(());
    }
    if meta_size == 3 && meta_fmt != 0 {
        return Err(());
    }
    if info.mode == Mode::Tlut && meta_size == 3 {
        return Err(());
    }
    if info.mode != Mode::Tlut && matches!((info.size, meta_size), (3, 1) | (2, 0) | (3, 0)) {
        // 32-bit image into an 8- or 4-bit tile, or 16-bit into 4-bit: unsupported.
        return Err(());
    }

    let mut up = Upload {
        tmem_stride_words: (meta_stride >> 1) as i32,
        ..Upload::default()
    };
    let mut mode = info.mode;
    let (upload_x, upload_y);
    if mode == Mode::Block {
        upload_x = info.slo;
        upload_y = info.tlo;
        let pixel_count = (info.shi.wrapping_sub(info.slo).wrapping_add(1)) & 0xfff;
        let dt = info.thi;
        let max_iter = (pixel_count - 1) >> (4 - info.size);
        let max_t = (max_iter * dt) >> 11;
        if max_t != 0 {
            let mut max_elems = ((1u32 << 11) + dt - 1) / dt;
            let mut min_elems = (1u32 << 11) / dt;
            let mut uneven = max_elems != min_elems;
            if uneven {
                let overflow_amt = (dt * max_elems - (1 << 11)) * max_t;
                if overflow_amt < dt {
                    min_elems = max_elems;
                    uneven = false;
                }
            }
            up.dxt = (dt << 5) as i32;
            if meta_size == 3 || meta_fmt == FMT_YUV {
                up.tmem_stride_words <<= 1;
                if uneven && meta_size != info.size {
                    return Err(());
                }
            }
            if meta_size > info.size {
                let sh = meta_size - info.size;
                max_elems <<= sh;
                min_elems <<= sh;
                up.dxt >>= sh;
            } else if info.size > meta_size {
                return Err(());
            }
            let max_line = max_elems as i32 + (up.tmem_stride_words >> 2);
            let min_line = min_elems as i32 + (up.tmem_stride_words >> 2);
            up.min_t_div = max_line;
            up.max_t_div = min_line;
            up.width = pixel_count as i32;
            up.height = 1;
            up.tmem_stride_words >>= 2;
        } else {
            up.width = pixel_count as i32;
            up.height = 1;
            up.tmem_stride_words = 0;
            mode = Mode::Tile;
        }
    } else {
        upload_x = info.slo >> 2;
        upload_y = info.tlo >> 2;
        up.width = (((info.shi >> 2).wrapping_sub(info.slo >> 2).wrapping_add(1)) & 0xfff) as i32;
        up.height = ((info.thi >> 2) - (info.tlo >> 2) + 1) as i32;
    }
    if up.width == 0 {
        return Ok((0, 0));
    }
    up.vram_effective_width = match info.size {
        1 => (up.width + 7) & !7,
        2 if mode == Mode::Tlut => up.width,
        2 => (up.width + 3) & !3,
        _ => (up.width + 1) & !1,
    };
    match meta_size {
        0 => up.width = ((up.width + 15) & !15) >> 2,
        1 => up.width = ((up.width + 7) & !7) >> 1,
        2 => {
            up.width = (up.width + 3) & !3;
            if meta_fmt == FMT_YUV {
                up.width >>= 1;
            }
        }
        _ => up.width = (up.width + 1) & !1,
    }
    if up.height > 1 && mode == Mode::Tlut {
        return Err(());
    }
    up.vram_addr = info
        .tex_addr
        .wrapping_add((info.tex_width.wrapping_mul(upload_y).wrapping_add(upload_x)) << (info.size - 1)) as i32;
    up.vram_width = if mode == Mode::Block { up.vram_effective_width } else { info.tex_width as i32 };
    up.vram_size = info.size as i32;
    up.tmem_offset = ((meta_offset + tmem_offset) & 0xfff) as i32;
    up.tmem_size = meta_size as i32;
    up.tmem_fmt = meta_fmt;
    up.mode = Some(mode);

    let vram = Vram { ram };
    let tm = std::sync::Arc::make_mut(&mut s.tmem);
    let range = apply_upload(&up, &vram, tm);
    if range.1 > 256 {
        s.scratch.invalidate_tmem();
    }
    Ok(range)
}

#[inline(always)]
fn range4_linear(off: i32, len: i32) -> (usize, usize) {
    if len <= 0 {
        return (0, 0);
    }
    let o = (off & 0x7ff) as usize;
    let end = o + len as usize;
    if end <= 2048 {
        (o >> 2, (end + 3) >> 2)
    } else {
        (0, 512)
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn upload_qwords_block_simd(src: &[u8], dst: &mut [u16], dxt: i32) {
    if dxt == 0 {
        upload_qwords_tile_simd(src, dst, false);
        return;
    }
    use core::arch::wasm32::*;
    let pairs = (src.len() / 16).min(dst.len() / 8);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    // Place bit 16 of `dxt_acc` into sign bit 31 of each `i32` lane (bits >16 do not affect bit 16).
    // Two lanes share each qword's flag so `i32x4_shr(acc, 31)` builds a 64-bit `v128_bitselect` mask
    // with zero branches and zero ARM64 NEON `TBL` shuffles (`REV32` + `REV64` + `SSHR` + `BSL`).
    let d1 = dxt.wrapping_shl(15);
    let mut acc = i32x4(0, 0, d1, d1);
    let step = i32x4_splat(dxt.wrapping_shl(16));
    let mut i = 0usize;
    while i + 2 <= pairs {
        unsafe {
            let v0 = v128_load(sp.add(i * 16).cast::<v128>());
            let v1 = v128_load(sp.add((i + 1) * 16).cast::<v128>());
            let r32_0 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v0, v0);
            let r64_0 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v0, v0);
            let m0 = i32x4_shr(acc, 31);
            let acc1 = i32x4_add(acc, step);
            let o0 = v128_bitselect(r64_0, r32_0, m0);
            let r32_1 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v1, v1);
            let r64_1 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v1, v1);
            let m1 = i32x4_shr(acc1, 31);
            acc = i32x4_add(acc1, step);
            let o1 = v128_bitselect(r64_1, r32_1, m1);
            v128_store(dp.add(i * 8).cast::<v128>(), o0);
            v128_store(dp.add((i + 1) * 8).cast::<v128>(), o1);
        }
        i += 2;
    }
    if i < pairs {
        unsafe {
            let v = v128_load(sp.add(i * 16).cast::<v128>());
            let r32 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v, v);
            let r64 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v, v);
            let m = i32x4_shr(acc, 31);
            v128_store(dp.add(i * 8).cast::<v128>(), v128_bitselect(r64, r32, m));
        }
    }
    let mut dxt_acc = ((pairs as i32) * 2).wrapping_mul(dxt);
    let rem_s = &src[pairs * 16..];
    let rem_d = &mut dst[pairs * 8..];
    for (chunk, out) in rem_s.chunks_exact(8).zip(rem_d.chunks_exact_mut(4)) {
        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let (a, b) = if (dxt_acc & 0x1_0000) == 0 { (lo32, hi32) } else { (hi32, lo32) };
        out[0] = a as u16;
        out[1] = (a >> 16) as u16;
        out[2] = b as u16;
        out[3] = (b >> 16) as u16;
        dxt_acc = dxt_acc.wrapping_add(dxt);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
/// # Safety
/// Caller must ensure `sp` is valid for reading `qwords * 8` bytes, `dp` is valid
/// for writing `qwords * 4` `u16`s, and the two regions do not overlap.
#[inline(always)]
unsafe fn upload_qwords_tile_row_simd(sp: *const u8, dp: *mut u16, qwords: usize, flip: bool) {
    use core::arch::wasm32::*;
    let pairs = qwords >> 1;
    let mut i = 0usize;
    if !flip {
        while i + 2 <= pairs {
            let v0 = v128_load(sp.add(i * 16).cast::<v128>());
            let v1 = v128_load(sp.add((i + 1) * 16).cast::<v128>());
            let o0 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v0, v0);
            let o1 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v1, v1);
            v128_store(dp.add(i * 8).cast::<v128>(), o0);
            v128_store(dp.add((i + 1) * 8).cast::<v128>(), o1);
            i += 2;
        }
        if i < pairs {
            let v = v128_load(sp.add(i * 16).cast::<v128>());
            let o = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v, v);
            v128_store(dp.add(i * 8).cast::<v128>(), o);
        }
        if (qwords & 1) != 0 {
            let v = v128_load64_zero(sp.add(pairs * 16).cast::<u64>());
            let o = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
            v128_store64_lane::<0>(o, dp.add(pairs * 8).cast::<u64>());
        }
    } else {
        while i + 2 <= pairs {
            let v0 = v128_load(sp.add(i * 16).cast::<v128>());
            let v1 = v128_load(sp.add((i + 1) * 16).cast::<v128>());
            let o0 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v0, v0);
            let o1 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v1, v1);
            v128_store(dp.add(i * 8).cast::<v128>(), o0);
            v128_store(dp.add((i + 1) * 8).cast::<v128>(), o1);
            i += 2;
        }
        if i < pairs {
            let v = v128_load(sp.add(i * 16).cast::<v128>());
            let o = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v, v);
            v128_store(dp.add(i * 8).cast::<v128>(), o);
        }
        if (qwords & 1) != 0 {
            let v = v128_load64_zero(sp.add(pairs * 16).cast::<u64>());
            let o = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
            v128_store64_lane::<0>(o, dp.add(pairs * 8).cast::<u64>());
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn upload_qwords_tile_simd(src: &[u8], dst: &mut [u16], flip: bool) {
    let qwords = (src.len() / 8).min(dst.len() / 4);
    // SAFETY: `qwords * 8 <= src.len()` and `qwords * 4 <= dst.len()`; shared `&[u8]` and `&mut [u16]` cannot alias.
    unsafe { upload_qwords_tile_row_simd(src.as_ptr(), dst.as_mut_ptr(), qwords, flip) };
}

/// Bulk-upload contiguous RGBA32 quads (16 bytes -> 4 lower-TMEM `u16`s + 4 upper-TMEM `u16`s).
#[inline(always)]
fn upload_rgba32_quads(src: &[u8], dst_lo: &mut [u16], dst_hi: &mut [u16], flip: bool) {
    let qwords = (src.len() / 16).min(dst_lo.len() / 4).min(dst_hi.len() / 4);
    // SAFETY: `qwords * 16 <= src.len()`, `qwords * 4 <= dst_lo.len()`, and `qwords * 4 <= dst_hi.len()`;
    // `src`, `dst_lo`, and `dst_hi` are disjoint slices.
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let sp = src.as_ptr();
        let dlo = dst_lo.as_mut_ptr();
        let dhi = dst_hi.as_mut_ptr();
        let mut qi = 0usize;
        if !flip {
            while qi + 2 <= qwords {
                let v0 = v128_load(sp.add(qi * 16).cast::<v128>());
                let v1 = v128_load(sp.add((qi + 1) * 16).cast::<v128>());
                // Native REV16 + UZP1/UZP2 + REV32 (zero TBL shuffles / .rodata masks).
                let sw0 = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v0, v0);
                let sw1 = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v1, v1);
                let even = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(sw0, sw1);
                let odd = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(sw0, sw1);
                let lo = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(even, even);
                let hi = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(odd, odd);
                v128_store(dlo.add(qi * 4).cast::<v128>(), lo);
                v128_store(dhi.add(qi * 4).cast::<v128>(), hi);
                qi += 2;
            }
            if qi < qwords {
                let v = v128_load(sp.add(qi * 16).cast::<v128>());
                let sw = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v);
                let even = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(sw, sw);
                let odd = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(sw, sw);
                let lo = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(even, even);
                let hi = i16x8_shuffle::<1, 0, 3, 2, 5, 4, 7, 6>(odd, odd);
                v128_store64_lane::<0>(lo, dlo.add(qi * 4).cast::<u64>());
                v128_store64_lane::<0>(hi, dhi.add(qi * 4).cast::<u64>());
            }
        } else {
            while qi + 2 <= qwords {
                let v0 = v128_load(sp.add(qi * 16).cast::<v128>());
                let v1 = v128_load(sp.add((qi + 1) * 16).cast::<v128>());
                // Native REV16 + UZP1/UZP2 + REV64 (zero TBL shuffles / .rodata masks).
                let sw0 = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v0, v0);
                let sw1 = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v1, v1);
                let even = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(sw0, sw1);
                let odd = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(sw0, sw1);
                let lo = i16x8_shuffle::<3, 2, 1, 0, 7, 6, 5, 4>(even, even);
                let hi = i16x8_shuffle::<3, 2, 1, 0, 7, 6, 5, 4>(odd, odd);
                v128_store(dlo.add(qi * 4).cast::<v128>(), lo);
                v128_store(dhi.add(qi * 4).cast::<v128>(), hi);
                qi += 2;
            }
            if qi < qwords {
                let v = v128_load(sp.add(qi * 16).cast::<v128>());
                let sw = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v);
                let even = i16x8_shuffle::<0, 2, 4, 6, 8, 10, 12, 14>(sw, sw);
                let odd = i16x8_shuffle::<1, 3, 5, 7, 9, 11, 13, 15>(sw, sw);
                let lo = i16x8_shuffle::<3, 2, 1, 0, 7, 6, 5, 4>(even, even);
                let hi = i16x8_shuffle::<3, 2, 1, 0, 7, 6, 5, 4>(odd, odd);
                v128_store64_lane::<0>(lo, dlo.add(qi * 4).cast::<u64>());
                v128_store64_lane::<0>(hi, dhi.add(qi * 4).cast::<u64>());
            }
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    for (chunk, (dlo, dhi)) in src
        .chunks_exact(16)
        .take(qwords)
        .zip(dst_lo.chunks_exact_mut(4).zip(dst_hi.chunks_exact_mut(4)))
    {
        let w0 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let w1 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let w2 = u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let w3 = u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let (a0, a1, b0, b1) = if !flip { (w1, w0, w3, w2) } else { (w3, w2, w1, w0) };
        dlo[0] = (a0 >> 16) as u16;
        dhi[0] = a0 as u16;
        dlo[1] = (a1 >> 16) as u16;
        dhi[1] = a1 as u16;
        dlo[2] = (b0 >> 16) as u16;
        dhi[2] = b0 as u16;
        dlo[3] = (b1 >> 16) as u16;
        dhi[3] = b1 as u16;
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(never)]
fn upload_tlut_simd(src: &[u8], dst: &mut [u16]) {
    use core::arch::wasm32::*;
    let octs = (src.len() / 16).min(dst.len() / 32);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for i in 0..octs {
        unsafe {
            let v = v128_load(sp.add(i * 16).cast::<v128>());
            // Native REV16 + ZIP1/ZIP2 (zero TBL shuffles / .rodata masks).
            let sw = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v, v);
            let dup_lo = i16x8_shuffle::<0, 0, 1, 1, 2, 2, 3, 3>(sw, sw);
            let dup_hi = i16x8_shuffle::<4, 4, 5, 5, 6, 6, 7, 7>(sw, sw);
            let out0 = i32x4_shuffle::<0, 0, 1, 1>(dup_lo, dup_lo);
            let out1 = i32x4_shuffle::<2, 2, 3, 3>(dup_lo, dup_lo);
            let out2 = i32x4_shuffle::<0, 0, 1, 1>(dup_hi, dup_hi);
            let out3 = i32x4_shuffle::<2, 2, 3, 3>(dup_hi, dup_hi);
            let d = dp.add(i * 32);
            v128_store(d.cast::<v128>(), out0);
            v128_store(d.add(8).cast::<v128>(), out1);
            v128_store(d.add(16).cast::<v128>(), out2);
            v128_store(d.add(24).cast::<v128>(), out3);
        }
    }
    let rem_s = &src[octs * 16..];
    let rem_d = &mut dst[octs * 32..];
    for (chunk, out) in rem_s.chunks_exact(2).zip(rem_d.chunks_exact_mut(4)) {
        let v = u16::from_be_bytes([chunk[0], chunk[1]]);
        out[0] = v;
        out[1] = v;
        out[2] = v;
        out[3] = v;
    }
}

#[inline(never)]
fn upload_tile_2d_16(
    ram: &[u8],
    tm: &mut [u16; 2048],
    base_u: usize,
    vram_row_bytes: usize,
    off_u: usize,
    stride_u: usize,
    qwords: usize,
    height: usize,
) {
    let row_bytes = qwords * 8;
    let row_words = qwords * 4;
    let mut y = 0usize;
    while y + 2 <= height {
        let lu0 = base_u + y * vram_row_bytes;
        let row0 = off_u + y * stride_u;
        let lu1 = lu0 + vram_row_bytes;
        let row1 = row0 + stride_u;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            upload_qwords_tile_simd(&ram[lu0..lu0 + row_bytes], &mut tm[row0..row0 + row_words], false);
            upload_qwords_tile_simd(&ram[lu1..lu1 + row_bytes], &mut tm[row1..row1 + row_words], true);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            upload_qwords_tile_scalar(&ram[lu0..lu0 + row_bytes], &mut tm[row0..row0 + row_words], false);
            upload_qwords_tile_scalar(&ram[lu1..lu1 + row_bytes], &mut tm[row1..row1 + row_words], true);
        }
        y += 2;
    }
    if y < height {
        let lu = base_u + y * vram_row_bytes;
        let row_u = off_u + y * stride_u;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        upload_qwords_tile_simd(&ram[lu..lu + row_bytes], &mut tm[row_u..row_u + row_words], false);
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        upload_qwords_tile_scalar(&ram[lu..lu + row_bytes], &mut tm[row_u..row_u + row_words], false);
    }
}

#[inline(never)]
fn upload_tile_2d_32(
    ram: &[u8],
    tm: &mut [u16; 2048],
    base_u: usize,
    vram_row_bytes: usize,
    off_u: usize,
    stride_u: usize,
    width_u: usize,
    height: usize,
) {
    let row_bytes = width_u * 4;
    let (tm_lo, tm_hi) = tm.split_at_mut(1024);
    let mut y = 0usize;
    while y + 2 <= height {
        let lu0 = base_u + y * vram_row_bytes;
        let row0 = off_u + y * stride_u;
        upload_rgba32_quads(
            &ram[lu0..lu0 + row_bytes],
            &mut tm_lo[row0..row0 + width_u],
            &mut tm_hi[row0..row0 + width_u],
            false,
        );
        let lu1 = lu0 + vram_row_bytes;
        let row1 = row0 + stride_u;
        upload_rgba32_quads(
            &ram[lu1..lu1 + row_bytes],
            &mut tm_lo[row1..row1 + width_u],
            &mut tm_hi[row1..row1 + width_u],
            true,
        );
        y += 2;
    }
    if y < height {
        let lu = base_u + y * vram_row_bytes;
        let row_u = off_u + y * stride_u;
        upload_rgba32_quads(
            &ram[lu..lu + row_bytes],
            &mut tm_lo[row_u..row_u + width_u],
            &mut tm_hi[row_u..row_u + width_u],
            false,
        );
    }
}

#[inline(never)]
fn upload_rgba32_block_fast(
    src: &[u8],
    tm: &mut [u16; 2048],
    off_u: usize,
    fp: usize,
    dxt: i32,
) {
    let (tm_lo, tm_hi) = tm.split_at_mut(1024);
    let dst_lo = &mut tm_lo[off_u..off_u + fp * 4];
    let dst_hi = &mut tm_hi[off_u..off_u + fp * 4];
    let mut dxt_acc = 0i32;
    let mut pi = 0usize;
    while pi < fp {
        let ft = dxt_acc >> 16;
        let a1 = dxt_acc.wrapping_add(dxt);
        let st = a1 >> 16;
        if ft == st {
            let run_start = pi;
            let flip = (ft & 1) != 0;
            dxt_acc = a1.wrapping_add(dxt);
            pi += 1;
            while pi < fp {
                let nft = dxt_acc >> 16;
                let na1 = dxt_acc.wrapping_add(dxt);
                let nst = na1 >> 16;
                if nft != nst || ((nft & 1) != 0) != flip {
                    break;
                }
                dxt_acc = na1.wrapping_add(dxt);
                pi += 1;
            }
            upload_rgba32_quads(
                &src[run_start * 16..pi * 16],
                &mut dst_lo[run_start * 4..pi * 4],
                &mut dst_hi[run_start * 4..pi * 4],
                flip,
            );
        } else {
            dxt_acc = a1.wrapping_add(dxt);
            let chunk = &src[pi * 16..(pi + 1) * 16];
            let dlo = &mut dst_lo[pi * 4..(pi + 1) * 4];
            let dhi = &mut dst_hi[pi * 4..(pi + 1) * 4];
            let first = (pi as i32) << 1;
            let second = first + 1;
            let fw = first ^ (ft & 1);
            let sw = second ^ (st & 1);
            for (sub, word) in [(0usize, first), (2usize, second)] {
                let x_xor = if sw == word {
                    (st & 1) << 1
                } else if fw == word {
                    (ft & 1) << 1
                } else {
                    continue;
                };
                let po = word << 1;
                let x0 = (po ^ x_xor) as usize;
                let x1 = ((po + 1) ^ x_xor) as usize;
                let a0 = (x0 - (pi << 2)) * 4;
                let a1 = (x1 - (pi << 2)) * 4;
                let w0 = u32::from_be_bytes([chunk[a0], chunk[a0 + 1], chunk[a0 + 2], chunk[a0 + 3]]);
                let w1 = u32::from_be_bytes([chunk[a1], chunk[a1 + 1], chunk[a1 + 2], chunk[a1 + 3]]);
                dlo[sub] = (w1 >> 16) as u16;
                dhi[sub] = w1 as u16;
                dlo[sub + 1] = (w0 >> 16) as u16;
                dhi[sub + 1] = w0 as u16;
            }
            pi += 1;
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn upload_qwords_tile_scalar(src: &[u8], dst: &mut [u16], flip: bool) {
    for (chunk, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let (a, b) = if !flip { (lo32, hi32) } else { (hi32, lo32) };
        out[0] = a as u16;
        out[1] = (a >> 16) as u16;
        out[2] = b as u16;
        out[3] = (b >> 16) as u16;
    }
}

/// Apply a prepared `Upload` to `tm`, returning a conservative `(first4, last4)` 4-word range
/// (`0..=512`) covering every modified word. Uses direct SIMD forward loops for the common
/// aligned non-wrapping block, tile and TLUT cases (identical to `apply_upload_reference`,
/// checked by unit tests) and falls back to `apply_upload_reference` for wrapping/unaligned/exotic layouts.
#[inline(never)]
fn apply_upload(up: &Upload, vram: &Vram, tm: &mut [u16; 2048]) -> (usize, usize) {
    let mode = up.mode.unwrap();
    let ram = vram.ram;
    let ram_len = ram.len();

    if up.tmem_fmt != FMT_YUV {
        // 16-bit / 8-bit / 4-bit LoadBlock (stride == 0, same size)
        if mode == Mode::Block && up.tmem_size != 3 && up.tmem_stride_words == 0 && up.tmem_size == up.vram_size {
            let off = (up.tmem_offset & 0xfff) >> 1;
            let count = up.width.clamp(0, 2048);
            let words = (count >> 2) as usize;
            let off_u = off as usize;
            let base_u = up.vram_addr as u32 as usize;
            if (count & 3) == 0
                && up.vram_addr >= 0
                && base_u.saturating_add(words * 8) <= ram_len
                && (off_u & 3) == 0
                && off_u + words * 4 <= 2048
            {
                let src = &ram[base_u..base_u + words * 8];
                let dst = &mut tm[off_u..off_u + words * 4];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                upload_qwords_block_simd(src, dst, up.dxt);
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let mut dxt_acc = 0i32;
                    for (chunk, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
                        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        let (a, b) = if (dxt_acc & 0x1_0000) == 0 { (lo32, hi32) } else { (hi32, lo32) };
                        out[0] = a as u16;
                        out[1] = (a >> 16) as u16;
                        out[2] = b as u16;
                        out[3] = (b >> 16) as u16;
                        dxt_acc = dxt_acc.wrapping_add(up.dxt);
                    }
                }
                return range4_linear(off, count);
            }
            return apply_upload_reference(up, vram, tm);
        }

        // Single-row LoadBlock (dt == 0) or stride-0 Tile (same size, non-RGBA32)
        if mode == Mode::Tile && up.tmem_size != 3 && up.tmem_stride_words == 0 && up.height > 0 && up.tmem_size == up.vram_size {
            let off = (up.tmem_offset & 0xfff) >> 1;
            let count = up.width.clamp(0, 2048);
            let qwords = (count >> 2) as usize;
            let off_u = off as usize;
            let y = up.height - 1;
            let line = up.vram_addr.wrapping_add((y * up.vram_width) << (up.vram_size - 1));
            let lu = line as u32 as usize;
            if (count & 3) == 0
                && line >= 0
                && lu.saturating_add(qwords * 8) <= ram_len
                && (off_u & 3) == 0
                && off_u + qwords * 4 <= 2048
            {
                let src = &ram[lu..lu + qwords * 8];
                let dst = &mut tm[off_u..off_u + qwords * 4];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                upload_qwords_tile_simd(src, dst, (y & 1) != 0);
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                upload_qwords_tile_scalar(src, dst, (y & 1) != 0);
                return range4_linear(off, count);
            }
            return apply_upload_reference(up, vram, tm);
        }

        // 2D LoadTile (same size, non-RGBA32)
        if mode == Mode::Tile
            && up.tmem_size != 3
            && up.tmem_stride_words >= up.width
            && up.tmem_stride_words > 0
            && up.height > 0
            && up.tmem_size == up.vram_size
        {
            let off = (up.tmem_offset & 0xfff) >> 1;
            let off_u = off as usize;
            let stride_u = up.tmem_stride_words as usize;
            let width_u = up.width as usize;
            let height_u = up.height as usize;
            let qwords = width_u >> 2;
            let base_u = up.vram_addr as u32 as usize;
            let vram_row_bytes = (up.vram_width as usize) << (up.vram_size - 1);
            let span_words = if width_u > 0 { (height_u - 1) * stride_u + width_u } else { 0 };
            let last_vram_end = base_u
                .saturating_add((height_u - 1).saturating_mul(vram_row_bytes))
                .saturating_add(qwords * 8);
            if (width_u & 3) == 0
                && (off_u & 3) == 0
                && (stride_u & 3) == 0
                && off_u + span_words <= 2048
                && up.vram_addr >= 0
                && up.vram_width >= 0
                && last_vram_end <= ram_len
            {
                if qwords > 0 {
                    upload_tile_2d_16(ram, tm, base_u, vram_row_bytes, off_u, stride_u, qwords, height_u);
                }
                return range4_linear(off, span_words as i32);
            }
            return apply_upload_reference(up, vram, tm);
        }

        // RGBA32 LoadBlock (stride == 0)
        if mode == Mode::Block && up.tmem_size == 3 && up.vram_size == 3 && up.tmem_stride_words == 0 {
            let off = (up.tmem_offset & 0x7ff) >> 1;
            let width = up.width.clamp(0, 1024);
            let width_u = width as usize;
            let full_pairs = width_u >> 2;
            let rem = width_u & 3;
            let total_slots = (full_pairs + usize::from(rem != 0)) * 4;
            let off_u = off as usize;
            let base_u = up.vram_addr as u32 as usize;
            if up.vram_addr >= 0
                && base_u.saturating_add(full_pairs * 16) <= ram_len
                && (off_u & 3) == 0
                && off_u + total_slots <= 1024
            {
                if full_pairs > 0 {
                    upload_rgba32_block_fast(&ram[base_u..base_u + full_pairs * 16], tm, off_u, full_pairs, up.dxt);
                }
                if rem != 0 {
                    let p_base = off_u + full_pairs * 4;
                    for p in p_base..p_base + 4 {
                        let index = (p ^ 1) as i32;
                        if let Some(v) = update_32(up, vram, index, false, false) {
                            tm[p] = v as u16;
                        }
                        if let Some(v) = update_32(up, vram, index, true, false) {
                            tm[p + 1024] = v as u16;
                        }
                    }
                }
                return (0, 512);
            }
            return apply_upload_reference(up, vram, tm);
        }

        // Single-row RGBA32 LoadBlock (dt == 0) or stride-0 Tile
        if mode == Mode::Tile && up.tmem_size == 3 && up.vram_size == 3 && up.tmem_stride_words == 0 && up.height == 1 {
            let off = (up.tmem_offset & 0x7ff) >> 1;
            let width = up.width.clamp(0, 1024);
            let width_u = width as usize;
            let quads = width_u >> 2;
            let rem = width_u & 3;
            let total_slots = (quads + usize::from(rem != 0)) * 4;
            let off_u = off as usize;
            let base_u = up.vram_addr as u32 as usize;
            if up.vram_addr >= 0
                && base_u.saturating_add(quads * 16) <= ram_len
                && (off_u & 3) == 0
                && off_u + total_slots <= 1024
            {
                if quads > 0 {
                    let (tm_lo, tm_hi) = tm.split_at_mut(1024);
                    upload_rgba32_quads(
                        &ram[base_u..base_u + quads * 16],
                        &mut tm_lo[off_u..off_u + quads * 4],
                        &mut tm_hi[off_u..off_u + quads * 4],
                        false,
                    );
                }
                if rem != 0 {
                    let p_base = off_u + quads * 4;
                    for p in p_base..p_base + 4 {
                        let index = (p ^ 1) as i32;
                        if let Some(v) = update_32(up, vram, index, false, false) {
                            tm[p] = v as u16;
                        }
                        if let Some(v) = update_32(up, vram, index, true, false) {
                            tm[p + 1024] = v as u16;
                        }
                    }
                }
                return (0, 512);
            }
            return apply_upload_reference(up, vram, tm);
        }

        // 2D RGBA32 LoadTile
        if mode == Mode::Tile
            && up.tmem_size == 3
            && up.vram_size == 3
            && up.tmem_stride_words >= up.width
            && up.tmem_stride_words > 0
            && up.height > 0
            && (up.width & 3) == 0
        {
            let off = (up.tmem_offset & 0x7ff) >> 1;
            let off_u = off as usize;
            let stride_u = up.tmem_stride_words as usize;
            let width_u = up.width as usize;
            let height_u = up.height as usize;
            let base_u = up.vram_addr as u32 as usize;
            let vram_row_bytes = (up.vram_width as usize) << 2;
            let span_words = (height_u - 1) * stride_u + width_u;
            let last_vram_end = base_u
                .saturating_add((height_u - 1).saturating_mul(vram_row_bytes))
                .saturating_add(width_u * 4);
            if (off_u & 3) == 0
                && (stride_u & 3) == 0
                && off_u + span_words <= 1024
                && up.vram_addr >= 0
                && up.vram_width >= 0
                && last_vram_end <= ram_len
            {
                upload_tile_2d_32(ram, tm, base_u, vram_row_bytes, off_u, stride_u, width_u, height_u);
                return (0, 512);
            }
            return apply_upload_reference(up, vram, tm);
        }
    }

    // LoadTLUT (16-bit palette -> 4x replicated TMEM words)
    if mode == Mode::Tlut && up.vram_size == 2 && up.tmem_size == 0 {
        let off = (up.tmem_offset & 0xfff) >> 1;
        let count = up.vram_effective_width.clamp(0, 512);
        let count_u = count as usize;
        let off_u = off as usize;
        let base_u = up.vram_addr as u32 as usize;
        if (up.vram_addr & 1) == 0
            && up.vram_addr >= 0
            && (off_u & 3) == 0
            && off_u + count_u * 4 <= 2048
            && base_u.saturating_add(count_u * 2) <= ram_len
        {
            let src = &ram[base_u..base_u + count_u * 2];
            let dst = &mut tm[off_u..off_u + count_u * 4];
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            upload_tlut_simd(src, dst);
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            for (chunk, out) in src.chunks_exact(2).zip(dst.chunks_exact_mut(4)) {
                let v = u16::from_be_bytes([chunk[0], chunk[1]]);
                out[0] = v;
                out[1] = v;
                out[2] = v;
                out[3] = v;
            }
            return range4_linear(off, count * 4);
        }
    }
    apply_upload_reference(up, vram, tm)
}

#[cold]
#[inline(never)]
fn apply_upload_reference(up: &Upload, vram: &Vram, tm: &mut [u16; 2048]) -> (usize, usize) {
    let mode = up.mode.unwrap();
    let mut min_p = 2048usize;
    let mut max_p = 0usize;
    for p in 0..2048usize {
        let index = (p ^ 1) as i32;
        let upper = index >= 0x400;
        let v = if mode == Mode::Tlut {
            update_lut(up, vram, index)
        } else if up.tmem_size == 3 || up.tmem_fmt == FMT_YUV {
            update_32(up, vram, index & 0x3ff, upper, up.tmem_fmt == FMT_YUV)
        } else {
            update_16(up, vram, index)
        };
        if let Some(v) = v {
            tm[p] = v as u16;
            if p < min_p {
                min_p = p;
            }
            max_p = p + 1;
        }
    }
    if min_p < max_p {
        (min_p >> 2, (max_p + 3) >> 2)
    } else {
        (0, 0)
    }
}

/// RDRAM reads by byte address, wrapping at the end of RDRAM (LLP 0004 D6).
struct Vram<'a> {
    ram: &'a [u8],
}

impl Vram<'_> {
    #[inline]
    fn b(&self, a: i32) -> u32 {
        let len = self.ram.len();
        let a = a as u32 as usize;
        let a = if len.is_power_of_two() { a & (len - 1) } else { a % len };
        u32::from(self.ram[a])
    }
    #[cold]
    #[inline(never)]
    fn w16(&self, a: i32) -> u32 {
        self.b(a) << 8 | self.b(a + 1)
    }
    #[cold]
    #[inline(never)]
    fn w32(&self, a: i32) -> u32 {
        self.b(a) << 24 | self.b(a + 1) << 16 | self.b(a + 2) << 8 | self.b(a + 3)
    }
}

#[inline]
fn div_t(offset: i32, div: i32) -> i32 {
    offset / div
}

/// tmem_update.comp `update_tmem_32`: 32-bit and YUV loads, split over lower and upper TMEM.
#[cold]
#[inline(never)]
fn update_32(info: &Upload, vram: &Vram, tmem16_index: i32, upper: bool, yuv: bool) -> Option<u32> {
    let off = (info.tmem_offset & 0x7ff) >> 1;
    let stride = info.tmem_stride_words;
    let mut pixel_offset = (tmem16_index - off) & 0x3ff;
    let (mut x, mut y);
    let mut x_xor = 0;
    if info.mode == Some(Mode::Block) {
        let word = pixel_offset >> 1;
        if stride == 0 {
            let first = word & !1;
            let second = first + 1;
            let ft = (first * info.dxt) >> 16;
            let st = (second * info.dxt) >> 16;
            if ft != st {
                let fw = first ^ (ft & 1);
                let sw = second ^ (st & 1);
                if sw == word {
                    x_xor = (st & 1) << 1;
                } else if fw == word {
                    x_xor = (ft & 1) << 1;
                } else {
                    return None;
                }
            } else {
                x_xor ^= (ft & 1) << 1;
            }
        } else {
            let mut min_t = div_t(word & !1, info.min_t_div);
            let mut max_t = div_t(word | 1, info.max_t_div);
            let max_cand = (word | 1) - stride * min_t;
            let min_cand = (word & !1) - stride * max_t;
            min_t = min_t.max((min_cand * info.dxt) >> 16);
            max_t = max_t.min((max_cand * info.dxt) >> 16);
            let mut found = false;
            let mut t = max_t;
            while t >= min_t {
                let c1 = (word & !1) - stride * t;
                let c2 = (word | 1) - stride * t;
                let t1 = (c1 * info.dxt) >> 16;
                let t2 = (c2 * info.dxt) >> 16;
                if ((c2 + t2 * stride) ^ (t2 & 1)) == word {
                    found = true;
                    pixel_offset = (c2 << 1) + (pixel_offset & 1);
                    break;
                } else if ((c1 + t1 * stride) ^ (t1 & 1)) == word {
                    found = true;
                    pixel_offset = (c1 << 1) + (pixel_offset & 1);
                    break;
                }
                t -= 1;
            }
            if !found {
                return None;
            }
        }
        x = pixel_offset;
        y = 0;
    } else if stride == 0 {
        x = pixel_offset;
        y = info.height - 1;
    } else {
        y = div_t(pixel_offset, stride);
        x = pixel_offset - y * stride;
        if y >= info.height {
            x += stride * (y - info.height + 1);
            y = info.height - 1;
        }
    }
    let last = x ^ ((y & 1) << 1);
    if last >= info.width && y > 0 {
        y -= 1;
        x += stride;
    }
    x ^= ((y & 1) << 1) | x_xor;
    let iteration_offset;
    if info.vram_size == 3 || yuv {
        iteration_offset = 4 * (x & !1);
    } else if info.vram_size == 2 {
        if x & 2 != 0 {
            if y > 0 {
                y -= 1;
                x += stride;
                x ^= 2;
            } else {
                return None;
            }
        }
        iteration_offset = 2 * (x & !1);
    } else {
        let mut i = 0;
        while i < 4 && y > 0 && (x & 6) != 0 {
            y -= 1;
            x += stride;
            x ^= 2;
            i += 1;
        }
        if x & 6 != 0 {
            return None;
        }
        iteration_offset = x & !1;
    }
    if x >= info.width {
        return None;
    }
    let line = info.vram_addr.wrapping_add((y * info.vram_width) << (info.vram_size - 1));
    let addr = line.wrapping_add(iteration_offset).wrapping_add(4 * (x & 1));
    let word = vram.w32(addr);
    Some(if yuv {
        if upper {
            ((word >> 16) & 0xff) << 8 | (word & 0xff)
        } else {
            ((word >> 24) & 0xff) << 8 | ((word >> 8) & 0xff)
        }
    } else if upper {
        word & 0xffff
    } else {
        word >> 16
    })
}

/// tmem_update.comp `update_tmem_16`.
#[cold]
#[inline(never)]
fn update_16(info: &Upload, vram: &Vram, tmem16_index: i32) -> Option<u32> {
    let off = (info.tmem_offset & 0xfff) >> 1;
    let stride = info.tmem_stride_words;
    let mut pixel_offset = (tmem16_index - off) & 0x7ff;
    let (mut x, mut y);
    let mut x_xor = 0;
    if info.mode == Some(Mode::Block) {
        let word = pixel_offset >> 2;
        if stride == 0 {
            x_xor = (((word * info.dxt) >> 16) & 1) << 1;
        } else {
            let mut min_t = div_t(word, info.min_t_div);
            let mut max_t = div_t(word, info.max_t_div);
            let max_cand = word - stride * min_t;
            let min_cand = word - stride * max_t;
            min_t = min_t.max((min_cand * info.dxt) >> 16);
            max_t = max_t.min((max_cand * info.dxt) >> 16);
            let mut found = false;
            let mut t = max_t;
            let orig = pixel_offset;
            while t >= min_t {
                let cand = word - stride * t;
                let ct = (cand * info.dxt) >> 16;
                if cand + ct * stride == word {
                    found = true;
                    x_xor = (ct & 1) << 1;
                    pixel_offset = (cand << 2) + (orig & 3);
                }
                t -= 1;
            }
            if !found {
                return None;
            }
        }
        x = pixel_offset;
        y = 0;
    } else if stride == 0 {
        x = pixel_offset;
        y = info.height - 1;
    } else {
        y = div_t(pixel_offset, stride);
        x = pixel_offset - y * stride;
        if y >= info.height {
            x += stride * (y - info.height + 1);
            y = info.height - 1;
        }
    }
    let iteration_offset;
    if info.tmem_size != info.vram_size {
        if info.vram_size - info.tmem_size == 1 {
            let mut o = (x & !3) * 4;
            if (x & !3) + 2 < (info.vram_effective_width >> (3 - info.vram_size)) {
                o += 8;
            }
            iteration_offset = o;
        } else if info.tmem_size == 2 && info.vram_size == 1 {
            if x & 4 != 0 {
                if (stride & 4) != 0 && y > 0 {
                    y -= 1;
                    x += stride;
                } else {
                    return None;
                }
            }
            iteration_offset = x & !3;
        } else {
            // parallel-rdp leaves this combination undefined; the load commands reject it.
            return None;
        }
    } else {
        iteration_offset = (x & !3) * 2;
    }
    if x >= info.width {
        return None;
    }
    let line = info.vram_addr.wrapping_add((y * info.vram_width) << (info.vram_size - 1));
    x ^= ((y & 1) << 1) | x_xor;
    let addr = line.wrapping_add(iteration_offset).wrapping_add(2 * (x & 3));
    Some(vram.w16(addr))
}

/// tmem_update.comp `update_tmem_lut`.
#[cold]
#[inline(never)]
fn update_lut(info: &Upload, vram: &Vram, tmem16_index: i32) -> Option<u32> {
    let off = (info.tmem_offset & 0xfff) >> 1;
    let pixel_offset = (tmem16_index - off) & 0x7ff;
    let d = info.vram_size - info.tmem_size;
    let splat;
    if d == 2 {
        splat = (pixel_offset >> 2) << (info.vram_size - 2);
    } else if d == 1 {
        if pixel_offset & 4 != 0 {
            return None;
        }
        let sh = info.tmem_size + if info.vram_size == 2 { 2 } else { 0 };
        splat = (pixel_offset & !7) >> sh;
    } else if d == 0 {
        if pixel_offset & 0xc != 0 {
            return None;
        }
        let sh = info.tmem_size + if info.vram_size == 2 { 2 } else { 0 };
        splat = (pixel_offset & !3) >> sh;
    } else if d == -1 {
        if pixel_offset & 0x1c != 0 {
            return None;
        }
        splat = (pixel_offset >> info.tmem_size) & !7;
    } else {
        let mut span_pixel = (pixel_offset >> 2) * 2 * 2;
        if span_pixel + 2 < info.vram_effective_width {
            span_pixel += 2;
        }
        splat = span_pixel;
    }
    if splat >= info.vram_effective_width {
        return None;
    }
    let mut addr = info.vram_addr.wrapping_add(splat << (info.vram_size - 1));
    addr = addr.wrapping_add(2 * (addr & 1) * (pixel_offset & 3));
    Some(vram.w16(addr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_upload_matches_reference_across_modes() {
        let mut ram = vec![0u8; 4096];
        for (i, b) in ram.iter_mut().enumerate() {
            *b = ((i * 37 + 13) ^ (i >> 3)) as u8;
        }
        let vram = Vram { ram: &ram };

        // Block mode (4/8/16-bit, various dxt, offsets, widths, wrapping addresses)
        for &(vram_addr, width, dxt, tmem_offset) in &[
            (0i32, 256i32, 0i32, 0i32),
            (64, 512, 256, 0x100),
            (4080, 128, 1024, 0xfe0), // wraps RDRAM & TMEM
            (128, 2048, 512, 0x800),
            (16, 12, 2048, 0x40),
        ] {
            let up = Upload {
                vram_addr,
                vram_width: width,
                vram_effective_width: width,
                vram_size: 2,
                tmem_offset,
                tmem_stride_words: 0,
                tmem_size: 2,
                tmem_fmt: 0,
                width,
                height: 1,
                dxt,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Block),
            };
            let mut fast = [0xA55Au16; 2048];
            let mut slow = [0xA55Au16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "block mismatch: {vram_addr} {width} {dxt} {tmem_offset}");
        }

        // Tile mode (various widths, heights, strides, offsets, wrapping)
        for &(vram_addr, vram_width, width, height, stride, tmem_offset) in &[
            (0i32, 64i32, 16i32, 16i32, 16i32, 0i32),
            (32, 32, 12, 8, 16, 0x200),
            (4064, 32, 16, 4, 16, 0xf80),
            (100, 40, 20, 32, 24, 0x400),
        ] {
            let up = Upload {
                vram_addr,
                vram_width,
                vram_effective_width: width,
                vram_size: 2,
                tmem_offset,
                tmem_stride_words: stride,
                tmem_size: 2,
                tmem_fmt: 0,
                width,
                height,
                dxt: 0,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Tile),
            };
            let mut fast = [0x5AA5u16; 2048];
            let mut slow = [0x5AA5u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "tile mismatch: {vram_addr} {width}x{height} s={stride}");
        }

        // RGBA32 Block mode (tmem_size == 3, vram_size == 3, stride == 0 — Banjo/DKR)
        for &(vram_addr, width, dxt, tmem_offset) in &[
            (0i32, 256i32, 0x2000i32, 0i32),
            (64, 1024, 0x4000, 0),
            (128, 300, 0x3333, 0x100),     // uneven dxt (hits ft != st)
            (256, 130, 0x5555, 0x200),     // non-multiple-of-4 width + ft != st
            (4000, 128, 0x8000, 0x700),    // wraps RDRAM & TMEM
            (32, 66, 0x10000, 0x4),        // unaligned tmem_offset + rapid line flip
        ] {
            let up = Upload {
                vram_addr,
                vram_width: width,
                vram_effective_width: width,
                vram_size: 3,
                tmem_offset,
                tmem_stride_words: 0,
                tmem_size: 3,
                tmem_fmt: 0,
                width,
                height: 1,
                dxt,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Block),
            };
            let mut fast = [0x9AA9u16; 2048];
            let mut slow = [0x9AA9u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "rgba32 block mismatch: {vram_addr} w={width} dxt={dxt:#x} off={tmem_offset:#x}");
        }

        // RGBA32 Tile mode with stride == 0, height == 1 (dt == 0 LoadBlock — Conker/DKR)
        for &(vram_addr, width, tmem_offset) in &[
            (0i32, 256i32, 0i32),
            (64, 130, 0x100),
            (4020, 64, 0x7c0), // wraps RDRAM & TMEM
            (16, 17, 0x2),     // odd width & unaligned tmem_offset
        ] {
            let up = Upload {
                vram_addr,
                vram_width: width,
                vram_effective_width: width,
                vram_size: 3,
                tmem_offset,
                tmem_stride_words: 0,
                tmem_size: 3,
                tmem_fmt: 0,
                width,
                height: 1,
                dxt: 0,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Tile),
            };
            let mut fast = [0x6BB6u16; 2048];
            let mut slow = [0x6BB6u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "rgba32 tile str0 mismatch: {vram_addr} w={width} off={tmem_offset:#x}");
        }

        // RGBA32 Tile mode (tmem_size == 3, vram_size == 3 — SSB64 portraits/HUD/logos)
        for &(vram_addr, vram_width, width, height, stride, tmem_offset) in &[
            (0i32, 128i32, 128i32, 8i32, 128i32, 0i32),
            (64, 64, 32, 16, 40, 0x200),
            (4032, 32, 16, 4, 16, 0x700), // wraps RDRAM & TMEM
        ] {
            let up = Upload {
                vram_addr,
                vram_width,
                vram_effective_width: width,
                vram_size: 3,
                tmem_offset,
                tmem_stride_words: stride,
                tmem_size: 3,
                tmem_fmt: 0,
                width,
                height,
                dxt: 0,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Tile),
            };
            let mut fast = [0x3CC3u16; 2048];
            let mut slow = [0x3CC3u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "rgba32 tile mismatch: {vram_addr} {width}x{height} s={stride}");
        }

        // Tile mode with vram_size - tmem_size == 1 (e.g. 4-bit tile loaded via 8-bit image)
        for &(vram_size, tmem_size, width, eff_w, height, stride) in &[
            (1i32, 0i32, 8i32, 32i32, 16i32, 8i32),
            (2, 1, 16, 32, 8, 16),
        ] {
            let up = Upload {
                vram_addr: 64,
                vram_width: 64,
                vram_effective_width: eff_w,
                vram_size,
                tmem_offset: 0x100,
                tmem_stride_words: stride,
                tmem_size,
                tmem_fmt: 0,
                width,
                height,
                dxt: 0,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Tile),
            };
            let mut fast = [0x33CCu16; 2048];
            let mut slow = [0x33CCu16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "tile convert mismatch: {vram_size}->{tmem_size}");
        }

        // Tile mode with stride == 0 (single-row LoadBlock dt == 0, even/odd y_xor, tail words)
        for &(vram_addr, vram_width, width, height, tmem_offset) in &[
            (0i32, 64i32, 256i32, 1i32, 0i32),
            (64, 32, 130, 2, 0x100),    // odd y (y_xor == 2) + tail words
            (32, 48, 37, 3, 0x4),       // unaligned tmem_offset
            (4040, 32, 64, 1, 0xfe0),   // wraps RDRAM & TMEM
        ] {
            let up = Upload {
                vram_addr,
                vram_width,
                vram_effective_width: width,
                vram_size: 2,
                tmem_offset,
                tmem_stride_words: 0,
                tmem_size: 2,
                tmem_fmt: 0,
                width,
                height,
                dxt: 0,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Tile),
            };
            let mut fast = [0x7DD7u16; 2048];
            let mut slow = [0x7DD7u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "tile stride0 mismatch: {vram_addr} w={width} h={height} off={tmem_offset:#x}");
        }

        // TLUT mode (even & odd addresses, non-multiple-of-4 counts, wrapping TMEM)
        for &(vram_addr, count, tmem_offset) in &[
            (0i32, 16i32, 0x800i32),
            (64, 17, 0x800),  // SIMD quads + 1 tail entry
            (128, 256, 0x800),
            (16, 3, 0x820),   // tail-only (< 4 entries)
            (13, 32, 0xfc0),  // odd address + wrapping TMEM
        ] {
            let up = Upload {
                vram_addr,
                vram_width: count,
                vram_effective_width: count,
                vram_size: 2,
                tmem_offset,
                tmem_stride_words: 0,
                tmem_size: 0,
                tmem_fmt: 0,
                width: count,
                height: 1,
                dxt: 0,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(Mode::Tlut),
            };
            let mut fast = [0x1234u16; 2048];
            let mut slow = [0x1234u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "tlut mismatch: {vram_addr} {count} {tmem_offset}");
        }

        // Small / non-multiple-of-4 RGBA32 LoadBlock & single-row Tile tail parity
        for &(mode, width, dxt, tmem_offset) in &[
            (Mode::Block, 1i32, 0i32, 0i32),
            (Mode::Block, 2, 0, 0),
            (Mode::Block, 3, 0, 0x10),
            (Mode::Block, 5, 0, 0),
            (Mode::Block, 6, 0, 0),
            (Mode::Block, 6, 128, 0),
            (Mode::Block, 6, 0x8000, 0x20),
            (Mode::Block, 7, 0x10000, 0x40),
            (Mode::Tile, 6, 0, 0),
            (Mode::Tile, 7, 0, 0x10),
        ] {
            let up = Upload {
                vram_addr: 64,
                vram_width: width,
                vram_effective_width: width,
                vram_size: 3,
                tmem_offset,
                tmem_stride_words: 0,
                tmem_size: 3,
                tmem_fmt: 0,
                width,
                height: 1,
                dxt,
                min_t_div: 1,
                max_t_div: 1,
                mode: Some(mode),
            };
            let mut fast = [0x1234u16; 2048];
            let mut slow = [0x1234u16; 2048];
            apply_upload(&up, &vram, &mut fast);
            apply_upload_reference(&up, &vram, &mut slow);
            assert_eq!(fast, slow, "small rgba32 tail mismatch: is_block={} w={width} dxt={dxt}", mode == Mode::Block);
        }
    }
}
