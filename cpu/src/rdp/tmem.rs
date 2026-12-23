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
    let tm = &mut *s.tmem;
    Ok(apply_upload(&up, &vram, tm))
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
        if (dxt_acc & 0x1_0000) == 0 {
            out[0] = lo32 as u16;
            out[1] = (lo32 >> 16) as u16;
            out[2] = hi32 as u16;
            out[3] = (hi32 >> 16) as u16;
        } else {
            out[0] = hi32 as u16;
            out[1] = (hi32 >> 16) as u16;
            out[2] = lo32 as u16;
            out[3] = (lo32 >> 16) as u16;
        }
        dxt_acc = dxt_acc.wrapping_add(dxt);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn upload_qwords_tile_simd(src: &[u8], dst: &mut [u16], flip: bool) {
    use core::arch::wasm32::*;
    let pairs = (src.len() / 16).min(dst.len() / 8);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    if !flip {
        while i + 2 <= pairs {
            unsafe {
                let v0 = v128_load(sp.add(i * 16).cast::<v128>());
                let v1 = v128_load(sp.add((i + 1) * 16).cast::<v128>());
                let o0 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v0, v0);
                let o1 = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v1, v1);
                v128_store(dp.add(i * 8).cast::<v128>(), o0);
                v128_store(dp.add((i + 1) * 8).cast::<v128>(), o1);
            }
            i += 2;
        }
        if i < pairs {
            unsafe {
                let v = v128_load(sp.add(i * 16).cast::<v128>());
                let out = i8x16_shuffle::<3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12>(v, v);
                v128_store(dp.add(i * 8).cast::<v128>(), out);
            }
        }
    } else {
        while i + 2 <= pairs {
            unsafe {
                let v0 = v128_load(sp.add(i * 16).cast::<v128>());
                let v1 = v128_load(sp.add((i + 1) * 16).cast::<v128>());
                let o0 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v0, v0);
                let o1 = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v1, v1);
                v128_store(dp.add(i * 8).cast::<v128>(), o0);
                v128_store(dp.add((i + 1) * 8).cast::<v128>(), o1);
            }
            i += 2;
        }
        if i < pairs {
            unsafe {
                let v = v128_load(sp.add(i * 16).cast::<v128>());
                let out = i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v, v);
                v128_store(dp.add(i * 8).cast::<v128>(), out);
            }
        }
    }
    let rem_s = &src[pairs * 16..];
    let rem_d = &mut dst[pairs * 8..];
    for (chunk, out) in rem_s.chunks_exact(8).zip(rem_d.chunks_exact_mut(4)) {
        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if !flip {
            out[0] = lo32 as u16;
            out[1] = (lo32 >> 16) as u16;
            out[2] = hi32 as u16;
            out[3] = (hi32 >> 16) as u16;
        } else {
            out[0] = hi32 as u16;
            out[1] = (hi32 >> 16) as u16;
            out[2] = lo32 as u16;
            out[3] = (lo32 >> 16) as u16;
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn upload_tlut_simd(src: &[u8], dst: &mut [u16]) {
    use core::arch::wasm32::*;
    let quads = (src.len() / 8).min(dst.len() / 16);
    for i in 0..quads {
        unsafe {
            let v = v128_load64_zero(src.as_ptr().add(i * 8).cast::<u64>());
            let out0 = i8x16_shuffle::<1, 0, 1, 0, 1, 0, 1, 0, 3, 2, 3, 2, 3, 2, 3, 2>(v, v);
            let out1 = i8x16_shuffle::<5, 4, 5, 4, 5, 4, 5, 4, 7, 6, 7, 6, 7, 6, 7, 6>(v, v);
            v128_store(dst.as_mut_ptr().add(i * 16).cast::<v128>(), out0);
            v128_store(dst.as_mut_ptr().add(i * 16 + 8).cast::<v128>(), out1);
        }
    }
    let rem_s = &src[quads * 8..];
    let rem_d = &mut dst[quads * 16..];
    for (chunk, out) in rem_s.chunks_exact(2).zip(rem_d.chunks_exact_mut(4)) {
        let v = u16::from_be_bytes([chunk[0], chunk[1]]);
        out[0] = v;
        out[1] = v;
        out[2] = v;
        out[3] = v;
    }
}

/// Apply a prepared `Upload` to `tm`, returning a conservative `(first4, last4)` 4-word range
/// (`0..=512`) covering every modified word. Uses direct forward loops for the common non-overlapping
/// block, tile and TLUT cases (identical to `apply_upload_reference`, checked by unit tests)
/// and falls back to the inverse 2048-word scan for exotic stride/conversion layouts.
fn apply_upload(up: &Upload, vram: &Vram, tm: &mut [u16; 2048]) -> (usize, usize) {
    let mode = up.mode.unwrap();
    if mode == Mode::Block
        && up.tmem_size != 3
        && up.tmem_fmt != FMT_YUV
        && up.tmem_stride_words == 0
        && up.tmem_size == up.vram_size
    {
        let off = (up.tmem_offset & 0xfff) >> 1;
        let count = up.width.clamp(0, 2048);
        let words = count >> 2;
        let ram = vram.ram;
        let ram_len = ram.len();
        let base_u = up.vram_addr as u32 as usize;
        let contiguous = up.vram_addr >= 0 && base_u.saturating_add((words as usize) * 8) <= ram_len;
        if contiguous {
            let src = &ram[base_u..base_u + (words as usize) * 8];
            let off_u = off as usize;
            let no_wrap = (off_u & 3) == 0 && off_u + (words as usize) * 4 <= 2048;
            if no_wrap {
                let dst = &mut tm[off_u..off_u + (words as usize) * 4];
                let dxt = up.dxt;
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    upload_qwords_block_simd(src, dst, dxt);
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let mut dxt_acc = 0i32;
                    for (chunk, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
                        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        if (dxt_acc & 0x1_0000) == 0 {
                            out[0] = lo32 as u16;
                            out[1] = (lo32 >> 16) as u16;
                            out[2] = hi32 as u16;
                            out[3] = (hi32 >> 16) as u16;
                        } else {
                            out[0] = hi32 as u16;
                            out[1] = (hi32 >> 16) as u16;
                            out[2] = lo32 as u16;
                            out[3] = (lo32 >> 16) as u16;
                        }
                        dxt_acc = dxt_acc.wrapping_add(dxt);
                    }
                }
            } else {
                let dxt = up.dxt;
                let mut dxt_acc = 0i32;
                for (wi, chunk) in src.chunks_exact(8).enumerate() {
                    let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    let (a, b) = if (dxt_acc & 0x1_0000) == 0 { (lo32, hi32) } else { (hi32, lo32) };
                    dxt_acc = dxt_acc.wrapping_add(dxt);
                    let po0 = off + ((wi as i32) << 2);
                    tm[(((po0) & 0x7ff) ^ 1) as usize] = (a >> 16) as u16;
                    tm[(((po0 + 1) & 0x7ff) ^ 1) as usize] = a as u16;
                    tm[(((po0 + 2) & 0x7ff) ^ 1) as usize] = (b >> 16) as u16;
                    tm[(((po0 + 3) & 0x7ff) ^ 1) as usize] = b as u16;
                }
            }
        } else {
            for w in 0..words {
                let x_xor = (((w * up.dxt) >> 16) & 1) << 1;
                let line = up.vram_addr.wrapping_add(w * 8);
                let po0 = off + (w << 2);
                for k in 0..4 {
                    let xs = k ^ x_xor;
                    let p = (((po0 + k) & 0x7ff) ^ 1) as usize;
                    tm[p] = vram.w16(line.wrapping_add(2 * xs)) as u16;
                }
            }
        }
        for po in (words << 2)..count {
            let x_xor = ((((po >> 2) * up.dxt) >> 16) & 1) << 1;
            let xs = po ^ x_xor;
            let addr = up.vram_addr.wrapping_add((po & !3) * 2).wrapping_add(2 * (xs & 3));
            let p = (((off + po) & 0x7ff) ^ 1) as usize;
            tm[p] = vram.w16(addr) as u16;
        }
        return range4_linear(off, count);
    }
    if mode == Mode::Tile
        && up.tmem_size != 3
        && up.tmem_fmt != FMT_YUV
        && up.tmem_stride_words == 0
        && up.height > 0
        && up.tmem_size == up.vram_size
    {
        // Single-row LoadBlock (dt == 0) or stride-0 Tile: y is always height - 1.
        let off = (up.tmem_offset & 0xfff) >> 1;
        let count = up.width.clamp(0, 2048);
        let y = up.height - 1;
        let line = up.vram_addr.wrapping_add((y * up.vram_width) << (up.vram_size - 1));
        let y_xor = (y & 1) << 1;
        let ram = vram.ram;
        let ram_len = ram.len();
        let row_bytes = ((count + 3) & !3) as usize * 2;
        let lu = line as u32 as usize;
        if line >= 0 && lu.saturating_add(row_bytes) <= ram_len {
            let qwords = (count >> 2) as usize;
            let off_u = off as usize;
            if qwords > 0 && (off_u & 3) == 0 && off_u + qwords * 4 <= 2048 {
                let src = &ram[lu..lu + qwords * 8];
                let dst = &mut tm[off_u..off_u + qwords * 4];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    upload_qwords_tile_simd(src, dst, y_xor != 0);
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                if y_xor == 0 {
                    for (chunk, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
                        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        out[0] = lo32 as u16;
                        out[1] = (lo32 >> 16) as u16;
                        out[2] = hi32 as u16;
                        out[3] = (hi32 >> 16) as u16;
                    }
                } else {
                    for (chunk, out) in src.chunks_exact(8).zip(dst.chunks_exact_mut(4)) {
                        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        out[0] = hi32 as u16;
                        out[1] = (hi32 >> 16) as u16;
                        out[2] = lo32 as u16;
                        out[3] = (lo32 >> 16) as u16;
                    }
                }
                for x in ((qwords as i32) << 2)..count {
                    let xs = x ^ y_xor;
                    let a = lu + (((x & !3) * 2 + 2 * (xs & 3)) as usize);
                    let p = (((off + x) & 0x7ff) ^ 1) as usize;
                    tm[p] = u16::from_be_bytes([ram[a], ram[a + 1]]);
                }
            } else {
                for x in 0..count {
                    let xs = x ^ y_xor;
                    let a = lu + (((x & !3) * 2 + 2 * (xs & 3)) as usize);
                    let p = (((off + x) & 0x7ff) ^ 1) as usize;
                    tm[p] = u16::from_be_bytes([ram[a], ram[a + 1]]);
                }
            }
        } else {
            for x in 0..count {
                let xs = x ^ y_xor;
                let addr = line.wrapping_add((x & !3) * 2).wrapping_add(2 * (xs & 3));
                let p = (((off + x) & 0x7ff) ^ 1) as usize;
                tm[p] = vram.w16(addr) as u16;
            }
        }
        return range4_linear(off, count);
    }
    if mode == Mode::Tile
        && up.tmem_size != 3
        && up.tmem_fmt != FMT_YUV
        && up.tmem_stride_words >= up.width
        && up.tmem_stride_words > 0
        && up.height > 0
        && (up.height as i64) * (up.tmem_stride_words as i64) <= 2048
        && (up.tmem_size == up.vram_size || up.vram_size - up.tmem_size == 1)
    {
        let off = (up.tmem_offset & 0xfff) >> 1;
        let stride = up.tmem_stride_words;
        let ram = vram.ram;
        let ram_len = ram.len();
        let shift = up.vram_size - 1;
        let same_size = up.tmem_size == up.vram_size;
        let eff_lim = up.vram_effective_width >> (3 - up.vram_size);
        for y in 0..up.height {
            let line = up.vram_addr.wrapping_add((y * up.vram_width) << shift);
            let y_xor = (y & 1) << 1;
            let row_off = off + y * stride;
            let row_bytes = ((up.width + 3) & !3) as usize * if same_size { 2 } else { 4 } + if same_size { 0 } else { 8 };
            let lu = line as u32 as usize;
            if same_size && line >= 0 && lu.saturating_add(row_bytes) <= ram_len {
                let row_src = &ram[lu..lu + row_bytes];
                let qwords = (up.width >> 2) as usize;
                let row_u = (row_off & 0x7ff) as usize;
                let no_wrap = (row_u & 3) == 0 && row_u + qwords * 4 <= 2048;
                if no_wrap {
                    let dst = &mut tm[row_u..row_u + qwords * 4];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    {
                        upload_qwords_tile_simd(&row_src[..qwords * 8], dst, y_xor != 0);
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    if y_xor == 0 {
                        for (chunk, out) in row_src.chunks_exact(8).take(qwords).zip(dst.chunks_exact_mut(4)) {
                            let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                            out[0] = lo32 as u16;
                            out[1] = (lo32 >> 16) as u16;
                            out[2] = hi32 as u16;
                            out[3] = (hi32 >> 16) as u16;
                        }
                    } else {
                        for (chunk, out) in row_src.chunks_exact(8).take(qwords).zip(dst.chunks_exact_mut(4)) {
                            let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                            out[0] = hi32 as u16;
                            out[1] = (hi32 >> 16) as u16;
                            out[2] = lo32 as u16;
                            out[3] = (lo32 >> 16) as u16;
                        }
                    }
                } else {
                    for (qi, chunk) in row_src.chunks_exact(8).take(qwords).enumerate() {
                        let lo32 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let hi32 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        let (a, b) = if y_xor == 0 { (lo32, hi32) } else { (hi32, lo32) };
                        let po0 = row_off + ((qi as i32) << 2);
                        tm[(((po0) & 0x7ff) ^ 1) as usize] = (a >> 16) as u16;
                        tm[(((po0 + 1) & 0x7ff) ^ 1) as usize] = a as u16;
                        tm[(((po0 + 2) & 0x7ff) ^ 1) as usize] = (b >> 16) as u16;
                        tm[(((po0 + 3) & 0x7ff) ^ 1) as usize] = b as u16;
                    }
                }
                for x in ((qwords as i32) << 2)..up.width {
                    let xs = x ^ y_xor;
                    let a = ((x & !3) * 2 + 2 * (xs & 3)) as usize;
                    let p = (((row_off + x) & 0x7ff) ^ 1) as usize;
                    tm[p] = u16::from_be_bytes([row_src[a], row_src[a + 1]]);
                }
            } else {
                for x in 0..up.width {
                    let iter_off = if same_size {
                        (x & !3) * 2
                    } else {
                        let mut o = (x & !3) * 4;
                        if (x & !3) + 2 < eff_lim {
                            o += 8;
                        }
                        o
                    };
                    let xs = x ^ y_xor;
                    let addr = line.wrapping_add(iter_off).wrapping_add(2 * (xs & 3));
                    let p = (((row_off + x) & 0x7ff) ^ 1) as usize;
                    tm[p] = vram.w16(addr) as u16;
                }
            }
        }
        let span = if up.width > 0 {
            (up.height - 1) * stride + up.width
        } else {
            0
        };
        return range4_linear(off, span);
    }
    if mode == Mode::Block
        && up.tmem_size == 3
        && up.vram_size == 3
        && up.tmem_fmt != FMT_YUV
        && up.tmem_stride_words == 0
    {
        let off = (up.tmem_offset & 0x7ff) >> 1;
        let width = up.width.clamp(0, 1024);
        let pairs = ((width + 3) >> 2).min(256);
        let ram = vram.ram;
        let ram_len = ram.len();
        let base_u = up.vram_addr as u32 as usize;
        let full_pairs = (width >> 2).min(256);
        let contiguous = up.vram_addr >= 0 && base_u.saturating_add((pairs as usize) * 16) <= ram_len;
        let dxt = up.dxt;
        if contiguous && (off & 3) == 0 && (off + full_pairs * 4) <= 1024 {
            let src = &ram[base_u..base_u + (full_pairs as usize) * 16];
            let (tm_lo, tm_hi) = tm.split_at_mut(1024);
            let off_u = off as usize;
            let dst_lo = &mut tm_lo[off_u..off_u + (full_pairs as usize) * 4];
            let dst_hi = &mut tm_hi[off_u..off_u + (full_pairs as usize) * 4];
            let mut dxt_acc = 0i32;
            for (pi, (chunk, (dlo, dhi))) in src
                .chunks_exact(16)
                .zip(dst_lo.chunks_exact_mut(4).zip(dst_hi.chunks_exact_mut(4)))
                .enumerate()
            {
                let ft = dxt_acc >> 16;
                let a1 = dxt_acc.wrapping_add(dxt);
                let st = a1 >> 16;
                dxt_acc = a1.wrapping_add(dxt);
                if ft == st {
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    unsafe {
                        use core::arch::wasm32::*;
                        let v = v128_load(chunk.as_ptr().cast::<v128>());
                        let p = if (ft & 1) == 0 {
                            i8x16_shuffle::<5, 4, 1, 0, 13, 12, 9, 8, 7, 6, 3, 2, 15, 14, 11, 10>(v, v)
                        } else {
                            i8x16_shuffle::<13, 12, 9, 8, 5, 4, 1, 0, 15, 14, 11, 10, 7, 6, 3, 2>(v, v)
                        };
                        v128_store64_lane::<0>(p, dlo.as_mut_ptr().cast::<u64>());
                        v128_store64_lane::<1>(p, dhi.as_mut_ptr().cast::<u64>());
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    {
                        let w0 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let w1 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        let w2 = u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                        let w3 = u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                        if (ft & 1) == 0 {
                            dlo[0] = (w1 >> 16) as u16;
                            dhi[0] = w1 as u16;
                            dlo[1] = (w0 >> 16) as u16;
                            dhi[1] = w0 as u16;
                            dlo[2] = (w3 >> 16) as u16;
                            dhi[2] = w3 as u16;
                            dlo[3] = (w2 >> 16) as u16;
                            dhi[3] = w2 as u16;
                        } else {
                            dlo[0] = (w3 >> 16) as u16;
                            dhi[0] = w3 as u16;
                            dlo[1] = (w2 >> 16) as u16;
                            dhi[1] = w2 as u16;
                            dlo[2] = (w1 >> 16) as u16;
                            dhi[2] = w1 as u16;
                            dlo[3] = (w0 >> 16) as u16;
                            dhi[3] = w0 as u16;
                        }
                    }
                } else {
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
                        let a0 = (x0 - ((pi) << 2)) * 4;
                        let a1 = (x1 - ((pi) << 2)) * 4;
                        let w0 = u32::from_be_bytes([chunk[a0], chunk[a0 + 1], chunk[a0 + 2], chunk[a0 + 3]]);
                        let w1 = u32::from_be_bytes([chunk[a1], chunk[a1 + 1], chunk[a1 + 2], chunk[a1 + 3]]);
                        dlo[sub] = (w1 >> 16) as u16;
                        dhi[sub] = w1 as u16;
                        dlo[sub + 1] = (w0 >> 16) as u16;
                        dhi[sub + 1] = w0 as u16;
                    }
                }
            }
            for pi in full_pairs..pairs {
                let first = pi << 1;
                let second = first + 1;
                let ft = (first.wrapping_mul(dxt)) >> 16;
                let st = (second.wrapping_mul(dxt)) >> 16;
                let fw = first ^ (ft & 1);
                let sw = second ^ (st & 1);
                for word in [first, second] {
                    let x_xor = if ft == st {
                        (ft & 1) << 1
                    } else if sw == word {
                        (st & 1) << 1
                    } else if fw == word {
                        (ft & 1) << 1
                    } else {
                        continue;
                    };
                    for sub in 0..2 {
                        let po = (word << 1) | sub;
                        let x = po ^ x_xor;
                        if x < width {
                            let w = vram.w32(up.vram_addr.wrapping_add(4 * x));
                            let p = (((off + po) & 0x3ff) ^ 1) as usize;
                            tm[p] = (w >> 16) as u16;
                            tm[p | 0x400] = w as u16;
                        }
                    }
                }
            }
        } else {
            for pi in 0..pairs {
                let first = pi << 1;
                let second = first + 1;
                let ft = (first.wrapping_mul(dxt)) >> 16;
                let st = (second.wrapping_mul(dxt)) >> 16;
                let fw = first ^ (ft & 1);
                let sw = second ^ (st & 1);
                for word in [first, second] {
                    let x_xor = if ft == st {
                        (ft & 1) << 1
                    } else if sw == word {
                        (st & 1) << 1
                    } else if fw == word {
                        (ft & 1) << 1
                    } else {
                        continue;
                    };
                    for sub in 0..2 {
                        let po = (word << 1) | sub;
                        let x = po ^ x_xor;
                        if x < width {
                            let w = vram.w32(up.vram_addr.wrapping_add(4 * x));
                            let p = (((off + po) & 0x3ff) ^ 1) as usize;
                            tm[p] = (w >> 16) as u16;
                            tm[p | 0x400] = w as u16;
                        }
                    }
                }
            }
        }
        return (0, 512);
    }
    if mode == Mode::Tile
        && up.tmem_size == 3
        && up.vram_size == 3
        && up.tmem_fmt != FMT_YUV
        && up.tmem_stride_words == 0
        && up.height == 1
    {
        // Single-row RGBA32 LoadBlock (dt == 0) or stride-0 Tile: y == 0, y_xor == 0.
        let off = (up.tmem_offset & 0x7ff) >> 1;
        let width = up.width.clamp(0, 1024);
        let ram = vram.ram;
        let ram_len = ram.len();
        let base_u = up.vram_addr as u32 as usize;
        let bytes = (width as usize) * 4;
        if up.vram_addr >= 0 && base_u.saturating_add(bytes) <= ram_len {
            let src = &ram[base_u..base_u + bytes];
            let pairs = (width >> 1) as usize;
            let off_u = off as usize;
            if (off_u & 1) == 0 && off_u + pairs * 2 <= 1024 {
                let (tm_lo, tm_hi) = tm.split_at_mut(1024);
                let dst_lo = &mut tm_lo[off_u..off_u + pairs * 2];
                let dst_hi = &mut tm_hi[off_u..off_u + pairs * 2];
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                let pair_i = {
                    use core::arch::wasm32::*;
                    let quads = pairs >> 1;
                    for qi in 0..quads {
                        unsafe {
                            let v = v128_load(src.as_ptr().add(qi * 16).cast::<v128>());
                            let p = i8x16_shuffle::<5, 4, 1, 0, 13, 12, 9, 8, 7, 6, 3, 2, 15, 14, 11, 10>(v, v);
                            v128_store64_lane::<0>(p, dst_lo.as_mut_ptr().add(qi * 4).cast::<u64>());
                            v128_store64_lane::<1>(p, dst_hi.as_mut_ptr().add(qi * 4).cast::<u64>());
                        }
                    }
                    quads << 1
                };
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                let pair_i = 0usize;
                for (chunk, (dlo, dhi)) in src[pair_i * 8..]
                    .chunks_exact(8)
                    .zip(dst_lo[pair_i * 2..].chunks_exact_mut(2).zip(dst_hi[pair_i * 2..].chunks_exact_mut(2)))
                {
                    let w0 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let w1 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    dlo[0] = (w1 >> 16) as u16;
                    dhi[0] = w1 as u16;
                    dlo[1] = (w0 >> 16) as u16;
                    dhi[1] = w0 as u16;
                }
                for x in (pairs * 2)..(width as usize) {
                    let a = x * 4;
                    let w = u32::from_be_bytes([src[a], src[a + 1], src[a + 2], src[a + 3]]);
                    let p = (((off + x as i32) & 0x3ff) ^ 1) as usize;
                    tm[p] = (w >> 16) as u16;
                    tm[p | 0x400] = w as u16;
                }
            } else {
                for (x, chunk) in src.chunks_exact(4).enumerate() {
                    let w = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let p = (((off + x as i32) & 0x3ff) ^ 1) as usize;
                    tm[p] = (w >> 16) as u16;
                    tm[p | 0x400] = w as u16;
                }
            }
        } else {
            for x in 0..width {
                let w = vram.w32(up.vram_addr.wrapping_add(4 * x));
                let p = (((off + x) & 0x3ff) ^ 1) as usize;
                tm[p] = (w >> 16) as u16;
                tm[p | 0x400] = w as u16;
            }
        }
        return (0, 512);
    }
    if mode == Mode::Tile
        && up.tmem_size == 3
        && up.vram_size == 3
        && up.tmem_fmt != FMT_YUV
        && up.tmem_stride_words >= up.width
        && up.tmem_stride_words > 0
        && up.height > 0
        && (up.width & 3) == 0
        && (up.height as i64) * (up.tmem_stride_words as i64) <= 1024
    {
        let off = (up.tmem_offset & 0x7ff) >> 1;
        let stride = up.tmem_stride_words;
        let ram = vram.ram;
        let ram_len = ram.len();
        let row_bytes = (up.width as usize) * 4;
        for y in 0..up.height {
            let line = up.vram_addr.wrapping_add((y * up.vram_width) << 2);
            let y_xor = (y & 1) << 1;
            let row_off = off + y * stride;
            let lu = line as u32 as usize;
            if line >= 0 && lu.saturating_add(row_bytes) <= ram_len {
                let row_src = &ram[lu..lu + row_bytes];
                let row_u = (row_off & 0x3ff) as usize;
                let width_u = up.width as usize;
                if (row_u & 3) == 0 && row_u + width_u <= 1024 {
                    let (tm_lo, tm_hi) = tm.split_at_mut(1024);
                    let dst_lo = &mut tm_lo[row_u..row_u + width_u];
                    let dst_hi = &mut tm_hi[row_u..row_u + width_u];
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    unsafe {
                        use core::arch::wasm32::*;
                        let qwords = width_u >> 2;
                        if y_xor == 0 {
                            for qi in 0..qwords {
                                let v = v128_load(row_src.as_ptr().add(qi * 16).cast::<v128>());
                                let p = i8x16_shuffle::<5, 4, 1, 0, 13, 12, 9, 8, 7, 6, 3, 2, 15, 14, 11, 10>(v, v);
                                v128_store64_lane::<0>(p, dst_lo.as_mut_ptr().add(qi * 4).cast::<u64>());
                                v128_store64_lane::<1>(p, dst_hi.as_mut_ptr().add(qi * 4).cast::<u64>());
                            }
                        } else {
                            for qi in 0..qwords {
                                let v = v128_load(row_src.as_ptr().add(qi * 16).cast::<v128>());
                                let p = i8x16_shuffle::<13, 12, 9, 8, 5, 4, 1, 0, 15, 14, 11, 10, 7, 6, 3, 2>(v, v);
                                v128_store64_lane::<0>(p, dst_lo.as_mut_ptr().add(qi * 4).cast::<u64>());
                                v128_store64_lane::<1>(p, dst_hi.as_mut_ptr().add(qi * 4).cast::<u64>());
                            }
                        }
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    for (chunk, (dlo, dhi)) in row_src
                        .chunks_exact(16)
                        .zip(dst_lo.chunks_exact_mut(4).zip(dst_hi.chunks_exact_mut(4)))
                    {
                        let w0 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let w1 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        let w2 = u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                        let w3 = u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                        if y_xor == 0 {
                            dlo[0] = (w1 >> 16) as u16;
                            dhi[0] = w1 as u16;
                            dlo[1] = (w0 >> 16) as u16;
                            dhi[1] = w0 as u16;
                            dlo[2] = (w3 >> 16) as u16;
                            dhi[2] = w3 as u16;
                            dlo[3] = (w2 >> 16) as u16;
                            dhi[3] = w2 as u16;
                        } else {
                            dlo[0] = (w3 >> 16) as u16;
                            dhi[0] = w3 as u16;
                            dlo[1] = (w2 >> 16) as u16;
                            dhi[1] = w2 as u16;
                            dlo[2] = (w1 >> 16) as u16;
                            dhi[2] = w1 as u16;
                            dlo[3] = (w0 >> 16) as u16;
                            dhi[3] = w0 as u16;
                        }
                    }
                } else {
                    for (qi, chunk) in row_src.chunks_exact(16).enumerate() {
                        let w0 = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let w1 = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        let w2 = u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                        let w3 = u32::from_be_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                        let ws = if y_xor == 0 {
                            [w0, w1, w2, w3]
                        } else {
                            [w2, w3, w0, w1]
                        };
                        let po0 = row_off + ((qi as i32) << 2);
                        for k in 0..4 {
                            let p = (((po0 + k) & 0x3ff) ^ 1) as usize;
                            let w = ws[k as usize];
                            tm[p] = (w >> 16) as u16;
                            tm[p | 0x400] = w as u16;
                        }
                    }
                }
            } else {
                for x in 0..up.width {
                    let xs = x ^ y_xor;
                    let w = vram.w32(line.wrapping_add(4 * xs));
                    let p = (((row_off + x) & 0x3ff) ^ 1) as usize;
                    tm[p] = (w >> 16) as u16;
                    tm[p | 0x400] = w as u16;
                }
            }
        }
        return (0, 512);
    }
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
            && base_u.saturating_add(count_u * 2) <= vram.ram.len()
        {
            let src = &vram.ram[base_u..base_u + count_u * 2];
            let dst = &mut tm[off_u..off_u + count_u * 4];
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                upload_tlut_simd(src, dst);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                for (chunk, out) in src.chunks_exact(2).zip(dst.chunks_exact_mut(4)) {
                    let v = u16::from_be_bytes([chunk[0], chunk[1]]);
                    out[0] = v;
                    out[1] = v;
                    out[2] = v;
                    out[3] = v;
                }
            }
        } else {
            for splat in 0..count {
                let addr = up.vram_addr.wrapping_add(splat << 1);
                let po0 = off + (splat << 2);
                if addr & 1 == 0 {
                    let v = vram.w16(addr) as u16;
                    tm[(((po0) & 0x7ff) ^ 1) as usize] = v;
                    tm[(((po0 + 1) & 0x7ff) ^ 1) as usize] = v;
                    tm[(((po0 + 2) & 0x7ff) ^ 1) as usize] = v;
                    tm[(((po0 + 3) & 0x7ff) ^ 1) as usize] = v;
                } else {
                    for k in 0..4 {
                        tm[(((po0 + k) & 0x7ff) ^ 1) as usize] = vram.w16(addr.wrapping_add(2 * k)) as u16;
                    }
                }
            }
        }
        return range4_linear(off, count * 4);
    }
    apply_upload_reference(up, vram, tm)
}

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
    fn w16(&self, a: i32) -> u32 {
        self.b(a) << 8 | self.b(a + 1)
    }
    fn w32(&self, a: i32) -> u32 {
        self.b(a) << 24 | self.b(a + 1) << 16 | self.b(a + 2) << 8 | self.b(a + 3)
    }
}

#[inline]
fn div_t(offset: i32, div: i32) -> i32 {
    offset / div
}

/// tmem_update.comp `update_tmem_32`: 32-bit and YUV loads, split over lower and upper TMEM.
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
    }
}
