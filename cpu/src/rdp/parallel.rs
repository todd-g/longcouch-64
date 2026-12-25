//! Parallel scanline-band software RDP queue (Host) and worker engine (`RdpWorker`).
//!
//! Splits rasterization across `W` independent workers by 8-row interleaved scanline
//! strips (`(y >> 3) % W == worker_id`). Because every RDP raster operation reads and
//! writes framebuffer/Z-buffer RDRAM and hidden bits strictly within scanline `y`,
//! workers write disjoint byte ranges and merging their dirty strips produces
//! 100% bit-identical RDRAM and hidden bits to single-threaded execution.
//!
//! Zero host floating point; zero Wasm JS imports (uses a yielding host state machine).

use std::sync::Arc;

use super::pixel::{self, FMT_RGBA5551};
use super::raster::SpanScratch;
use super::tmem::{self, Mode as TmemMode};
use super::{command_words, sizes_of, RdpState, Run, RunOutcome, MAX_CMD_WORDS};

/// Log2 of scanline strip height (`1 << 3 = 8` rows per strip).
pub const STRIP_SHIFT: u32 = 3;
/// Scanline rows per interleaved strip.
pub const STRIP_ROWS: u32 = 1 << STRIP_SHIFT;
/// Maximum framebuffer height supported by the 64-bit `dirty_strips` bitmask (`64 * 8 = 512`).
pub const MAX_BATCH_ROWS: u32 = 64 * STRIP_ROWS;
/// Maximum framebuffer width supported by the shared SAB buffers.
pub const MAX_BATCH_WIDTH: u32 = 640;
/// Maximum pixels per batch framebuffer (`640 * 512`).
pub const MAX_BATCH_PIXELS: usize = (MAX_BATCH_WIDTH as usize) * (MAX_BATCH_ROWS as usize);

/// Flush staging buffer to workers once this many `u64` words accumulate (16 KiB)
/// AND at least `TINY_BATCH_MAX_DRAWS + 1` draws have queued (so tiny batches stay
/// eligible for zero-sync Host cancellation).
/// First chunk flush threshold (`need_init_fb == true`) so workers wake up immediately on
/// light/medium frames, followed by larger `CHUNK_FLUSH_WORDS` chunks to cut mid-frame syscalls.
pub const FIRST_FLUSH_WORDS: usize = 1024;
pub const CHUNK_FLUSH_WORDS: usize = 8192;
/// Unpushed batches with at most this many draws are replayed synchronously on Host
/// when a barrier hits instead of paying SAB copy + worker sync overhead.
pub const TINY_BATCH_MAX_DRAWS: u32 = 16;
/// Minimum plausible Z-buffer physical address for speculative `has_z` attachment
/// (avoids false guards on low RDRAM vectors/code when `mask_image == 0`).
const MIN_SPECULATIVE_Z_ADDR: usize = 0x4_0000;
/// Maximum command bytes in one batch before forcing a sync barrier (fits inside 2 MiB SAB).
pub const MAX_BATCH_CMD_BYTES: usize = 2 * 1024 * 1024 - 16384;

const PKT_RAW: u64 = 0;
const PKT_TMEM_PATCH: u64 = 1;
const PKT_INIT_STATE: u64 = 2;
/// GPU-side framebuffer-to-TMEM load (`LoadTile`/`LoadBlock` reading an RGBA5551 GPU ColorTarget).
/// 6 `u64` words:
///   w0: `(PKT_FB_TO_TMEM << 62) | (is_block << 61) | (tile << 56) | ((src_fb_base & 0xff_ffff) << 32) | (vram_addr as u32)`
///   w1: `tile_sz` (same encoding as `PKT_TMEM_PATCH`)
///   w2: `((src_fb_w & 0x7ff) << 48) | ((ti_width & 0x7ff) << 32) | ((tmem_off_words & 0x7ff) << 16) | (tmem_stride_words & 0xfff)`
///   w3: `((width & 0xfff) << 48) | ((height & 0xfff) << 32) | (dxt as u32)`
///   w4: original `rdp.tex_image` (for bit-exact Host cancellation replay)
///   w5: original raw N64 `LoadTile`/`LoadBlock` command word `(w0 << 32) | w1`
const PKT_FB_TO_TMEM: u64 = 3;
const FB_TO_TMEM_WORDS: usize = 6;

/// Number of `u64` register words serialized in `PKT_INIT_STATE` (excluding header and optional TMEM).
const INIT_REG_WORDS: usize = 29;
/// Number of `u64` words for the full 4 KiB TMEM (2048 `u16`s packed 4 per `u64`).
const TMEM_PACKED_WORDS: usize = 512;

/// Apply a single pure 1-word register-setting RDP command (`0x2a..=0x2f`, `0x32`, `0x35`,
/// `0x37..=0x3c`, `0x3e`, `0x3f`) to `rdp`. Returns `true` if any field changed.
#[inline]
fn apply_reg_word(rdp: &mut RdpState, op: u8, word: u64) -> bool {
    let w1 = word as u32;
    match op {
        0x2a => if rdp.key_gb != word { rdp.key_gb = word; rdp.scratch.invalidate_ctx(); true } else { false },
        0x2b => if rdp.key_r != word { rdp.key_r = word; rdp.scratch.invalidate_ctx(); true } else { false },
        0x2c => if rdp.convert != word { rdp.convert = word; rdp.scratch.invalidate_ctx(); true } else { false },
        0x2d => if rdp.scissor != word {
            if (rdp.scissor ^ word) & (1 << 25) != 0 {
                rdp.scratch.invalidate_ctx();
            }
            rdp.scissor = word;
            true
        } else {
            false
        },
        0x2e => if rdp.prim_depth != w1 { rdp.prim_depth = w1; rdp.scratch.invalidate_ctx(); true } else { false },
        0x2f => if rdp.other_modes != word { rdp.other_modes = word; rdp.scratch.invalidate_ctx(); true } else { false },
        0x32 => {
            let w0 = (word >> 32) as u32;
            let tile = ((w1 >> 24) & 7) as usize;
            let sz = sizes_of(w0, w1);
            if rdp.tile_sizes[tile] != sz {
                rdp.tile_sizes[tile] = sz;
                rdp.scratch.invalidate_tile(tile);
                true
            } else {
                false
            }
        }
        0x35 => {
            let tile = ((w1 >> 24) & 7) as usize;
            if rdp.tiles[tile] != word {
                rdp.tiles[tile] = word;
                rdp.scratch.invalidate_tile(tile);
                true
            } else {
                false
            }
        }
        0x37 => if rdp.fill != w1 { rdp.fill = w1; rdp.scratch.invalidate_ctx(); true } else { false },
        0x38 => if rdp.fog != w1 { rdp.fog = w1; rdp.scratch.invalidate_ctx(); true } else { false },
        0x39 => if rdp.blend != w1 { rdp.blend = w1; rdp.scratch.invalidate_ctx(); true } else { false },
        0x3a => if rdp.prim != word { rdp.prim = word; rdp.scratch.invalidate_ctx(); true } else { false },
        0x3b => if rdp.env != w1 { rdp.env = w1; rdp.scratch.invalidate_ctx(); true } else { false },
        0x3c => if rdp.combine != word { rdp.combine = word; rdp.scratch.invalidate_ctx(); true } else { false },
        0x3e => {
            let m = w1 & 0x00ff_ffff;
            if rdp.mask_image != m {
                rdp.mask_image = m;
                rdp.scratch.invalidate_ctx();
                true
            } else {
                false
            }
        }
        0x3f => if rdp.color_image != word { rdp.color_image = word; rdp.scratch.invalidate_ctx(); true } else { false },
        _ => false,
    }
}

#[inline]
fn sext14(v: u32) -> i32 {
    ((v << 18) as i32) >> 18
}

#[inline]
fn push_tmem_packed(dst: &mut Vec<u64>, src: &[[u16; 4]]) {
    if src.is_empty() {
        return;
    }
    #[cfg(target_endian = "little")]
    {
        let old = dst.len();
        dst.reserve(src.len());
        // SAFETY: `dst` has spare capacity for `src.len()` `u64`s, `src` has `src.len() * 8` readable
        // bytes, and on little-endian targets 4 consecutive `u16`s have identical representation to
        // `u64(c0 | c1<<16 | c2<<32 | c3<<48)`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                dst.as_mut_ptr().add(old).cast::<u8>(),
                src.len() * 8,
            );
            dst.set_len(old + src.len());
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.reserve(src.len());
        for chunk in src {
            dst.push(
                u64::from(chunk[0])
                    | (u64::from(chunk[1]) << 16)
                    | (u64::from(chunk[2]) << 32)
                    | (u64::from(chunk[3]) << 48),
            );
        }
    }
}

#[inline]
fn unpack_tmem_packed(dst: &mut [u16], src: &[u64]) {
    debug_assert!(src.len() >= dst.len().div_ceil(4));
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `src` holds at least `dst.len() * 2` readable bytes and does not overlap `dst`.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr().cast::<u8>(),
                dst.as_mut_ptr().cast::<u8>(),
                dst.len() * 2,
            );
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut chunks = dst.chunks_exact_mut(4);
        let mut w_off = 0usize;
        for chunk in &mut chunks {
            let packed = src[w_off];
            chunk[0] = packed as u16;
            chunk[1] = (packed >> 16) as u16;
            chunk[2] = (packed >> 32) as u16;
            chunk[3] = (packed >> 48) as u16;
            w_off += 1;
        }
        let rem = chunks.into_remainder();
        if !rem.is_empty() {
            let packed = src[w_off];
            for (k, slot) in rem.iter_mut().enumerate() {
                *slot = (packed >> (k * 16)) as u16;
            }
        }
    }
}

#[inline]
fn ranges_overlap(a_lo: usize, a_hi: usize, b_lo: usize, b_hi: usize) -> bool {
    a_lo < b_hi && b_lo < a_hi
}

/// Conservative RDRAM byte range `[lo, hi)` read by a TMEM load command.
/// Returns `None` if the load would error or wrap past `ram_len` (caller must sync).
fn tmem_load_rdram_range(s: &RdpState, op: u8, w0: u32, w1: u32, ram_len: usize) -> Option<(usize, usize)> {
    let ti0 = (s.tex_image >> 32) as u32;
    let ti1 = s.tex_image as u32;
    let tex_addr = (ti1 & 0x00ff_ffff) as usize;
    let tex_width = ((ti0 & 0x3ff) + 1) as usize;
    let size = ((ti0 >> 19) & 3) as usize;
    if size == 0 {
        return None;
    }
    let shift = size - 1;
    let slo = ((w0 >> 12) & 0xfff) as usize;
    let shi = ((w1 >> 12) & 0xfff) as usize;
    let tlo = (w0 & 0xfff) as usize;
    let thi = (w1 & 0xfff) as usize;

    if op == 0x33 {
        // Load_Block
        let pixel_count = (shi.wrapping_sub(slo).wrapping_add(1)) & 0xfff;
        if pixel_count == 0 || pixel_count > 2048 {
            return Some((0, 0));
        }
        let start = tex_addr.checked_add(tex_width.checked_mul(tlo)?.checked_add(slo)?.checked_shl(shift as u32)?)?;
        let eff_w = (pixel_count + 7) & !7;
        let len = (eff_w << shift).saturating_add(16);
        let end = start.checked_add(len)?;
        if end > ram_len {
            return None;
        }
        Some((start, end))
    } else {
        // Load_Tile (0x34) or Load_TLUT (0x30)
        let ux = slo >> 2;
        let uy = tlo >> 2;
        let ty_hi = thi >> 2;
        if ty_hi < uy {
            return Some((0, 0));
        }
        if op == 0x30 && ty_hi > uy {
            return None;
        }
        let uw = ((shi >> 2).wrapping_sub(ux).wrapping_add(1)) & 0xfff;
        if uw == 0 {
            return Some((0, 0));
        }
        let uh = ty_hi - uy + 1;
        let start = tex_addr.checked_add(tex_width.checked_mul(uy)?.checked_add(ux)?.checked_shl(shift as u32)?)?;
        let eff_w = (uw + 7) & !7;
        let span_pixels = tex_width.checked_mul(uh - 1)?.checked_add(eff_w)?;
        let len = span_pixels.checked_shl(shift as u32)?.saturating_add(16);
        let end = start.checked_add(len)?;
        if end > ram_len {
            return None;
        }
        Some((start, end))
    }
}

fn write_state_regs_array(s: &RdpState) -> [u64; INIT_REG_WORDS] {
    let mut dst = [0u64; INIT_REG_WORDS];
    dst[0] = s.other_modes;
    dst[1] = s.combine;
    dst[2] = s.scissor;
    dst[3] = s.prim;
    dst[4] = (u64::from(s.env) << 32) | u64::from(s.fog);
    dst[5] = (u64::from(s.blend) << 32) | u64::from(s.fill);
    dst[6] = (u64::from(s.prim_depth) << 32) | u64::from(s.mask_image);
    dst[7] = s.convert;
    dst[8] = s.key_gb;
    dst[9] = s.key_r;
    dst[10] = s.tex_image;
    dst[11] = s.color_image;
    dst[12..20].copy_from_slice(&s.tiles);
    dst[20..28].copy_from_slice(&s.tile_sizes);
    dst[28] = u64::from(s.prims);
    dst
}

fn write_state_regs(s: &RdpState, dst: &mut Vec<u64>) {
    dst.extend_from_slice(&write_state_regs_array(s));
}

fn read_state_regs(s: &mut RdpState, src: &[u64]) {
    s.other_modes = src[0];
    s.combine = src[1];
    s.scissor = src[2];
    s.prim = src[3];
    s.env = (src[4] >> 32) as u32;
    s.fog = src[4] as u32;
    s.blend = (src[5] >> 32) as u32;
    s.fill = src[5] as u32;
    s.prim_depth = (src[6] >> 32) as u32;
    s.mask_image = src[6] as u32;
    s.convert = src[7];
    s.key_gb = src[8];
    s.key_r = src[9];
    s.tex_image = src[10];
    s.color_image = src[11];
    s.tiles.copy_from_slice(&src[12..20]);
    s.tile_sizes.copy_from_slice(&src[20..28]);
    s.prims = src[28] as u32;
    s.scratch.invalidate_all();
}

/// Standalone scanline-band RDP rasterizer instantiated inside each parallel Worker.
pub struct RdpWorker {
    pub rdp: RdpState,
    pub ram: Vec<u8>,
    pub cmd_buf: Vec<u64>,
    pub hidden_buf: Vec<u8>,
}

impl RdpWorker {
    pub fn new(ram_bytes: usize, workers: u32, index: u32) -> Self {
        let mut rdp = RdpState::new();
        rdp.scratch.band_workers = workers.max(1);
        rdp.scratch.band_index = if workers > 1 { index % workers } else { 0 };
        Self {
            rdp,
            ram: vec![0u8; ram_bytes],
            cmd_buf: Vec::with_capacity(4096),
            hidden_buf: Vec::new(),
        }
    }

    pub fn ram_ptr_mut(&mut self) -> *mut u8 {
        self.ram.as_mut_ptr()
    }

    pub fn ram_len(&self) -> usize {
        self.ram.len()
    }

    /// Ensure `cmd_buf` can hold at least `min_bytes` bytes (rounded up to 8-byte words)
    /// and return its writable byte pointer.
    pub fn cmd_buf_ptr_mut(&mut self, min_bytes: usize) -> *mut u8 {
        let words = min_bytes.div_ceil(8).max(1);
        if self.cmd_buf.len() < words {
            self.cmd_buf.resize(words, 0);
        }
        self.cmd_buf.as_mut_ptr().cast::<u8>()
    }

    /// Ensure `hidden_buf` can hold at least `min_bytes` bytes and return its writable pointer.
    pub fn hidden_buf_ptr_mut(&mut self, min_bytes: usize) -> *mut u8 {
        let len = min_bytes.max(1);
        if self.hidden_buf.len() < len {
            self.hidden_buf.resize(len, 3);
        }
        self.hidden_buf.as_mut_ptr()
    }

    /// Load `count` unpacked hidden bytes from `self.hidden_buf[..count]` into `rdp.hidden`
    /// starting at 16-bit RDRAM word `base_word`.
    pub fn load_hidden_from_buf(&mut self, base_word: usize, count: usize) {
        if count > 0 && count <= self.hidden_buf.len() {
            self.rdp.hidden.copy_in(base_word, &self.hidden_buf[..count]);
        }
    }

    /// Reset `count` unpacked hidden bytes starting at `base_word` back to default `3`.
    pub fn clear_hidden_range(&mut self, base_word: usize, count: usize) {
        if count > 0 {
            self.rdp.hidden.fill_default(base_word, count);
        }
    }

    /// Fill `[byte_base, byte_base + byte_len)` in worker RDRAM with a repeated native-endian `u32`.
    pub fn fill_ram_u32(&mut self, byte_base: usize, byte_len: usize, fill: u32) {
        if byte_len < 4 || (byte_len & 3) != 0 {
            return;
        }
        let Some(slice) = self.ram.get_mut(byte_base..byte_base.saturating_add(byte_len)) else {
            return;
        };
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let pat = u32x4_splat(fill);
            let (chunks32, rem32) = slice.as_chunks_mut::<32>();
            for c in chunks32 {
                // SAFETY: `c` is 32 writable bytes; Wasm `v128.store` accepts any alignment.
                unsafe {
                    let p = c.as_mut_ptr();
                    v128_store(p.cast::<v128>(), pat);
                    v128_store(p.add(16).cast::<v128>(), pat);
                }
            }
            let (chunks16, rem16) = rem32.as_chunks_mut::<16>();
            for c in chunks16 {
                unsafe { v128_store(c.as_mut_ptr().cast::<v128>(), pat) };
            }
            let b = fill.to_ne_bytes();
            for c in rem16.chunks_exact_mut(4) {
                c.copy_from_slice(&b);
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let b = fill.to_ne_bytes();
            for c in slice.chunks_exact_mut(4) {
                c.copy_from_slice(&b);
            }
        }
    }

    /// Store `count` unpacked hidden bytes from `rdp.hidden` (starting at `base_word`) into
    /// `self.hidden_buf[..count]`.
    pub fn store_hidden_to_buf(&mut self, base_word: usize, count: usize) {
        if count > 0 {
            if self.hidden_buf.len() < count {
                self.hidden_buf.resize(count, 3);
            }
            self.rdp.hidden.copy_out(base_word, &mut self.hidden_buf[..count]);
        }
    }

    /// Execute `byte_len` bytes of encoded packets currently sitting in `self.cmd_buf`.
    pub fn exec_packets(&mut self, byte_len: usize) -> Result<(), ()> {
        if byte_len % 8 != 0 {
            return Err(());
        }
        let total_words = byte_len / 8;
        if total_words > self.cmd_buf.len() {
            return Err(());
        }
        let cmd_buf = core::mem::take(&mut self.cmd_buf);
        let mut scratch = self
            .rdp
            .scratch
            .span
            .take()
            .unwrap_or_else(|| Box::new(SpanScratch::new()));
        let mut out = Run::default();
        let res = self.exec_words_inner(&cmd_buf[..total_words], &mut out, &mut scratch);
        self.rdp.scratch.span = Some(scratch);
        self.cmd_buf = cmd_buf;
        res
    }

    #[inline(always)]
    fn band_misses_y(&self, yh: i32, yl: i32) -> bool {
        let sc_yh = ((self.rdp.scissor >> 32) & 0xfff) as i32;
        let sc_yl = (self.rdp.scissor & 0xfff) as i32;
        let min_line = yh.max(sc_yh) >> 2;
        let max_line = (yl - 1).min(sc_yl - 1) >> 2;
        if max_line < min_line {
            return true;
        }
        let band_workers = self.rdp.scratch.band_workers;
        if band_workers <= 1 {
            return false;
        }
        let last_line = max_line.min(min_line + 1022);
        let s0 = (min_line as u32) >> 3;
        let s1 = (last_line as u32) >> 3;
        if s1 - s0 >= band_workers - 1 {
            return false;
        }
        let rem = if (band_workers & (band_workers - 1)) == 0 {
            s0 & (band_workers - 1)
        } else if band_workers == 3 {
            s0 % 3
        } else {
            s0 % band_workers
        };
        let band_index = self.rdp.scratch.band_index;
        let delta = if rem <= band_index {
            band_index - rem
        } else {
            band_workers - rem + band_index
        };
        s0 + delta > s1
    }

    fn exec_words_inner(
        &mut self,
        cmd_buf: &[u64],
        out: &mut Run,
        scratch: &mut SpanScratch,
    ) -> Result<(), ()> {
        let total_words = cmd_buf.len();
        let mut i = 0usize;
        while i < total_words {
            let hdr = cmd_buf[i];
            let tag = hdr >> 62;
            match tag {
                PKT_RAW => {
                    let op = ((hdr >> 56) & 0x3f) as u8;
                    match op {
                        0x00 | 0x26 | 0x27 | 0x28 => {
                            i += 1;
                            continue;
                        }
                        0x3d => {
                            self.rdp.tex_image = hdr;
                            i += 1;
                            continue;
                        }
                        0x2a..=0x2f | 0x32 | 0x35 | 0x37..=0x3c | 0x3e | 0x3f => {
                            apply_reg_word(&mut self.rdp, op, hdr);
                            i += 1;
                            continue;
                        }
                        _ => {}
                    }
                    let need = command_words(op).ok_or(())?;
                    if i + need > total_words {
                        return Err(());
                    }
                    // Fast scanline-band reject for RGBA5551 triangles and rectangles BEFORE
                    // splitting 44 u32s and unpacking 160 bytes of Setup + Attr.
                    if ((self.rdp.color_image >> 51) & 3) == 2 {
                        match op {
                            0x08..=0x0f => {
                                let yl = ((hdr >> 32) as i32) << 18 >> 18;
                                let yh = (hdr as i32) << 18 >> 18;
                                if self.band_misses_y(yh, yl) {
                                    self.rdp.prims = self.rdp.prims.wrapping_add(1);
                                    i += need;
                                    continue;
                                }
                            }
                            0x24 | 0x25 | 0x36 => {
                                let cycle = (self.rdp.other_modes >> 52) & 3;
                                let yl = (((hdr >> 32) & 0xfff) as i32) | if cycle >= 2 { 3 } else { 0 };
                                let yh = (hdr & 0xfff) as i32;
                                if self.band_misses_y(yh, yl) {
                                    self.rdp.prims = self.rdp.prims.wrapping_add(1);
                                    i += need;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                    self.rdp.execute(&mut self.ram, &cmd_buf[i..i + need], out, scratch)?;
                    i += need;
                }
                PKT_TMEM_PATCH => {
                    let tile = ((hdr >> 56) & 7) as usize;
                    let start = ((hdr >> 16) & 0xfff) as usize;
                    let count = (hdr & 0xfff) as usize;
                    let data_words = count.div_ceil(4);
                    if i + 2 + data_words > total_words || start + count > 2048 {
                        return Err(());
                    }
                    let sz = cmd_buf[i + 1];
                    if self.rdp.tile_sizes[tile] != sz {
                        self.rdp.tile_sizes[tile] = sz;
                        self.rdp.scratch.invalidate_tile(tile);
                    }
                    unpack_tmem_packed(
                        &mut std::sync::Arc::make_mut(&mut self.rdp.tmem)[start..start + count],
                        &cmd_buf[i + 2..i + 2 + data_words],
                    );
                    if start + count > 0x400 {
                        self.rdp.scratch.invalidate_tmem();
                    }
                    i += 2 + data_words;
                }
                PKT_INIT_STATE => {
                    let include_tmem = (hdr & 1) != 0;
                    let need = 1 + INIT_REG_WORDS + if include_tmem { TMEM_PACKED_WORDS } else { 0 };
                    if i + need > total_words {
                        return Err(());
                    }
                    read_state_regs(&mut self.rdp, &cmd_buf[i + 1..i + 1 + INIT_REG_WORDS]);
                    if include_tmem {
                        let base = i + 1 + INIT_REG_WORDS;
                        unpack_tmem_packed(
                            &mut std::sync::Arc::make_mut(&mut self.rdp.tmem)[..],
                            &cmd_buf[base..base + TMEM_PACKED_WORDS],
                        );
                        self.rdp.scratch.invalidate_tmem();
                    }
                    i += need;
                }
                PKT_FB_TO_TMEM => {
                    if i + FB_TO_TMEM_WORDS > total_words {
                        return Err(());
                    }
                    i += FB_TO_TMEM_WORDS;
                }
                _ => return Err(()),
            }
        }
        Ok(())
    }

    pub fn take_dirty_c_strips(&mut self) -> u64 {
        core::mem::take(&mut self.rdp.scratch.dirty_c_strips)
    }

    pub fn take_dirty_z_strips(&mut self) -> u64 {
        core::mem::take(&mut self.rdp.scratch.dirty_z_strips)
    }
}

/// Result of attempting to stream a command list through `RdpHostQueue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueStep {
    /// Entire list finished.
    Done,
    /// Paused mid-list to wake workers with staged commands (`want_push == true`).
    PushChunk,
    /// Paused at a sync barrier; caller must sync workers and then call `drain_pending`.
    NeedSync,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct GpuFbTarget {
    base: usize,
    end: usize,
    width: u32,
    valid: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GpuShadowEntry {
    cmds: Arc<Vec<u64>>,
    init_tmem: Option<Arc<[u16; 2048]>>,
    c_base: usize,
    c_guard_lo: usize,
    c_end: usize,
    z_base: usize,
    z_guard_lo: usize,
    z_end: usize,
    has_color: bool,
    has_z_write: bool,
    reads_z: bool,
    is_z_clear: bool,
    full_color_clear: bool,
    full_z_clear: bool,
    has_fb_to_tmem: bool,
    preserve_prev_tmem: bool,
    z_needs_tmem: bool,
    z_needs_color_cov: bool,
    color_materialized: bool,
    z_materialized: bool,
    fb_tmem_srcs: Vec<(usize, usize)>,
    byte_cost: usize,
}

/// Compact `Arc`-backed snapshot of deterministic GPU shadow & target metadata preserved across
/// in-memory rollback snapshots (`Machine::snapshot` / `PageSnapshot`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuQueueSnapshot {
    gpu_shadow_log: Vec<GpuShadowEntry>,
    gpu_shadow_bytes: usize,
    gpu_fb_targets: [GpuFbTarget; 8],
    gpu_known_z_bases: [usize; 4],
    gpu_known_z_len: usize,
    pending_fb_tmem: Vec<u64>,
    pending_fb_tmem_srcs: Vec<(usize, usize)>,
    tmem_dirty_from_gpu: bool,
    worker_tmem: Box<[u16; 2048]>,
    worker_tile_sizes: [u64; 8],
    worker_tmem_valid: bool,
}

impl GpuQueueSnapshot {
    #[inline(always)]
    pub(crate) fn has_deferred_state(&self) -> bool {
        !self.gpu_shadow_log.is_empty()
            || !self.pending_fb_tmem.is_empty()
            || self.tmem_dirty_from_gpu
    }

    /// Materialize a GPU snapshot's deferred shadow log and pending FB-to-TMEM packets into
    /// a non-GPU (software) destination machine so cross-backend snapshot restores lose zero draws.
    #[cold]
    #[inline(never)]
    pub(crate) fn materialize_into(
        &self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
    ) {
        if !self.has_deferred_state() {
            return;
        }
        let saved_regs = write_state_regs_array(rdp);
        let saved_tmem = Arc::clone(&rdp.tmem);
        let saved_z_only = rdp.scratch.z_only;
        let saved_z_only_base = rdp.scratch.z_only_base;
        rdp.scratch.z_only = false;

        let mut run = Run::default();
        for entry in &self.gpu_shadow_log {
            if !entry.preserve_prev_tmem {
                if let Some(ref init_tm) = entry.init_tmem {
                    rdp.tmem = Arc::clone(init_tm);
                    rdp.scratch.invalidate_tmem();
                }
            }
            let res = RdpHostQueue::replay_packets_pure(
                &entry.cmds,
                false,
                true,
                entry.preserve_prev_tmem,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "cross-backend GPU snapshot replay failed");
        }
        if !self.pending_fb_tmem.is_empty() {
            read_state_regs(rdp, &saved_regs);
            let res = RdpHostQueue::replay_packets_pure(
                &self.pending_fb_tmem,
                false,
                true,
                true,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "cross-backend pending FB-to-TMEM replay failed");
        }
        for &(lo, hi) in run.finish().dirty_ranges() {
            dirty.mark_range(lo, hi - lo);
        }

        rdp.scratch.z_only = saved_z_only;
        rdp.scratch.z_only_base = saved_z_only_base;
        if !(self.tmem_dirty_from_gpu || !self.pending_fb_tmem.is_empty()) {
            rdp.tmem = saved_tmem;
        } else {
            rdp.scratch.invalidate_tmem();
        }
        read_state_regs(rdp, &saved_regs);
    }

    /// Pure read-only projection onto scratch `(rdp, ram)` for `PageSnapshot::begin_digest`.
    #[cold]
    #[inline(never)]
    pub(crate) fn project_into(&self, rdp: &mut RdpState, ram: &mut [u8]) {
        if !self.has_deferred_state() {
            return;
        }
        let saved_regs = write_state_regs_array(rdp);
        let saved_tmem = Arc::clone(&rdp.tmem);
        let saved_z_only = rdp.scratch.z_only;
        let saved_z_only_base = rdp.scratch.z_only_base;
        rdp.scratch.z_only = false;

        let mut run = Run::default();
        for entry in &self.gpu_shadow_log {
            if !entry.preserve_prev_tmem {
                if let Some(ref init_tm) = entry.init_tmem {
                    rdp.tmem = Arc::clone(init_tm);
                    rdp.scratch.invalidate_tmem();
                }
            }
            let res = RdpHostQueue::replay_packets_pure(
                &entry.cmds,
                false,
                true,
                entry.preserve_prev_tmem,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "snapshot GPU projection replay failed");
        }
        if !self.pending_fb_tmem.is_empty() {
            read_state_regs(rdp, &saved_regs);
            let res = RdpHostQueue::replay_packets_pure(
                &self.pending_fb_tmem,
                false,
                true,
                true,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "snapshot pending FB-to-TMEM projection replay failed");
        }

        rdp.scratch.z_only = saved_z_only;
        rdp.scratch.z_only_base = saved_z_only_base;
        if !(self.tmem_dirty_from_gpu || !self.pending_fb_tmem.is_empty()) {
            rdp.tmem = saved_tmem;
        } else {
            rdp.scratch.invalidate_tmem();
        }
        read_state_regs(rdp, &saved_regs);
    }
}

const MAX_SHADOW_ENTRIES: usize = 64;
const MAX_SHADOW_BYTES: usize = 1_536_000;
/// Maximum byte span allowed when merging active + closed shadow guard windows so
/// distant buffers never create a wide false-positive guard over game code/heap.
/// If a new surface cannot fit within two `MAX_GUARD_MERGE_SPAN` windows, older shadows
/// are deterministically materialized into RDRAM rather than silently evicted.
const MAX_GUARD_MERGE_SPAN: usize = 640 * 1024;

/// Host-side deferred RDP batch queue (transient on `Cartridge`; excluded from snapshots/checkpoints).
pub struct RdpHostQueue {
    /// Parallel worker (or GPU-assisted) pipeline enabled by host JS.
    pub enabled: bool,
    /// Deterministic WebGL2 GPU-RDP mode: batches display-sized RGBA5551 targets (including
    /// `FillRect` color/Z clears) without mid-list pushes or tiny-batch host cancels, and tags
    /// `sync_is_readback` so display flushes stream to GPU while CPU/DMA/R2T hazards replay on Host.
    pub gpu_mode: bool,
    /// True when the active `need_sync` barrier was triggered by a CPU/DMA/R2T readback hazard
    /// (requiring Host software materialization into RDRAM) rather than a display/target flush.
    pub sync_is_readback: bool,
    /// True while workers (or GPU) own active framebuffer (and optional Z-buffer) strips.
    pub active: bool,
    /// True when the stepper must yield `SYNC_BARRIER` before continuing.
    pub need_sync: bool,
    /// True when enough commands are buffered to wake workers via `PUSH_CHUNK`.
    pub want_push: bool,
    /// True at batch start until JS has copied the initial FB/ZB strips into SAB.
    pub need_init_fb: bool,
    /// Temporary 1-step suppression on steps where VI scanout or SI DMA completes.
    pub no_new_batch: bool,
    /// False at boot and after any snapshot/checkpoint restore so next batch sends full 4 KiB TMEM.
    pub worker_tmem_valid: bool,
    /// Active batch color framebuffer RDRAM range `[c_base, c_end)`.
    pub c_base: usize,
    pub c_end: usize,
    /// Guarded 8-byte-aligned ranges for fast CPU hazard checks (`len == 0` when inactive).
    pub guard_c_lo: usize,
    pub guard_c_len: usize,
    pub guard_z_lo: usize,
    pub guard_z_len: usize,
    /// Active batch Z-buffer RDRAM range `[z_base, z_end)` (valid only when `has_z`).
    pub z_base: usize,
    pub z_end: usize,
    pub has_z: bool,
    pub fb_w: u32,
    pub batch_y_lo: u32,
    pub batch_rows: u32,
    pub color_image: u64,
    pub mask_image: u32,
    pub queued_draws: u32,
    pub batch_bytes_sent: usize,
    /// Diagnostic counters for GPU-mode telemetry (transient, not hashed).
    pub gpu_readback_count: u32,
    pub gpu_batches_flushed: u32,
    /// Encoded `u64` packets staged to copy into `sab_cmds`.
    pub cmds: Vec<u64>,
    /// Unfinished RDP display list bytes paused at a sync barrier.
    pub pending_list: Vec<u8>,
    pub pending_pos: usize,
    /// Deferred RDRAM command slice `(start, end)` whose source overlapped active FB/ZB.
    pub pending_rdram: Option<(usize, usize)>,
    pub pending_from_rsp: bool,
    pub pending_pc: u64,
    /// Reusable temporary buffer for Host hidden copy out/in over FFI.
    pub hidden_tmp: Vec<u8>,
    /// Snapshot of `rdp.tmem` saved before the first `tmem::load` in an unpushed batch
    /// (`need_init_fb == true`), enabling zero-sync Host cancellation of tiny batches.
    saved_tmem: Box<[u16; 2048]>,
    has_saved_tmem: bool,
    /// Mirror of what workers currently hold in TMEM + `tile_sizes`, allowing `PKT_TMEM_PATCH`
    /// to trim unchanged leading/trailing 64-bit chunks and skip redundant uploads completely.
    worker_tmem: Box<[u16; 2048]>,
    worker_tile_sizes: [u64; 8],
    /// Live RGBA5551 color targets rendered on WebGL2 GPU (emulation state; never mutated by
    /// presentation-only polling) so `LoadTile`/`LoadBlock` R2T reads emit `PKT_FB_TO_TMEM`.
    gpu_fb_targets: [GpuFbTarget; 8],
    /// Separate presentation-only tracking of closed GPU color targets for `poll_gpu_invalidated`,
    /// completely decoupled from `gpu_fb_targets` so presenting or skipping frames never perturbs
    /// deterministic emulation state.
    gpu_present_targets: [GpuFbTarget; 8],
    /// Exact FNV-64 hashes of each `gpu_present_targets` slot's partial 4 KiB head/tail
    /// boundary bytes in RDRAM so unguarded distant targets catch exact byte writes on
    /// shared boundary pages with zero false positives on adjacent heap/OS memory.
    gpu_present_hashes: [(u64, u64); 8],
    /// Pending presentation-only invalidations `(base, invalidated_end)` so a partial clear
    /// shorter than `invalidated_end` never erases a pending invalidation of a taller target.
    gpu_invalidated_bases: [(u32, usize); 8],
    gpu_invalidated_len: usize,
    gpu_known_z_bases: [usize; 4],
    gpu_known_z_len: usize,
    /// Chronological log of closed GPU-mode batches so lazy CPU/DMA reads deterministically
    /// materialize Color/Z in exact submission order without WebGL2 `readPixels` or silent loss.
    gpu_shadow_log: Vec<GpuShadowEntry>,
    gpu_shadow_bytes: usize,
    batch_init_tmem: Option<Arc<[u16; 2048]>>,
    batch_has_color_draw: bool,
    batch_has_z_write: bool,
    batch_reads_z: bool,
    batch_is_z_clear: bool,
    batch_starts_full_clear: bool,
    batch_full_z_clear: bool,
    batch_has_fb_to_tmem: bool,
    batch_preserve_prev_tmem: bool,
    batch_z_needs_tmem: bool,
    batch_z_needs_color_cov: bool,
    batch_max_row: u32,
    cancelled_on_host: bool,
    /// True once `PKT_FB_TO_TMEM` has diverged GPU/replay TMEM from host `rdp.tmem` until
    /// shadows + pending loads are materialized and canonical `rdp.tmem` is committed.
    tmem_dirty_from_gpu: bool,
    /// `PKT_FB_TO_TMEM` (and any trailing `PKT_TMEM_PATCH`) queued while `active == false`,
    /// drained immediately after `PKT_INIT_STATE` when the next GPU batch opens.
    pending_fb_tmem: Vec<u64>,
    /// Physical RDRAM source ranges `(lo, hi)` referenced by `pending_fb_tmem`.
    pending_fb_tmem_srcs: Vec<(usize, usize)>,
    /// Physical RDRAM source ranges `(lo, hi)` referenced by `PKT_FB_TO_TMEM` in the active batch.
    batch_fb_tmem_srcs: Vec<(usize, usize)>,
}

impl Default for RdpHostQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl RdpHostQueue {
    pub fn new() -> Self {
        Self {
            enabled: false,
            gpu_mode: false,
            sync_is_readback: false,
            active: false,
            need_sync: false,
            want_push: false,
            need_init_fb: false,
            no_new_batch: false,
            worker_tmem_valid: false,
            c_base: 0,
            c_end: 0,
            guard_c_lo: 0,
            guard_c_len: 0,
            guard_z_lo: 0,
            guard_z_len: 0,
            z_base: 0,
            z_end: 0,
            has_z: false,
            fb_w: 0,
            batch_y_lo: 0,
            batch_rows: 0,
            color_image: 0,
            mask_image: 0,
            queued_draws: 0,
            batch_bytes_sent: 0,
            gpu_readback_count: 0,
            gpu_batches_flushed: 0,
            cmds: Vec::new(),
            pending_list: Vec::new(),
            pending_pos: 0,
            pending_rdram: None,
            pending_from_rsp: false,
            pending_pc: 0,
            hidden_tmp: Vec::new(),
            saved_tmem: Box::new([0u16; 2048]),
            has_saved_tmem: false,
            worker_tmem: Box::new([0u16; 2048]),
            worker_tile_sizes: [0u64; 8],
            gpu_fb_targets: [GpuFbTarget::default(); 8],
            gpu_present_targets: [GpuFbTarget::default(); 8],
            gpu_present_hashes: [(0, 0); 8],
            gpu_invalidated_bases: [(0, 0); 8],
            gpu_invalidated_len: 0,
            gpu_known_z_bases: [0; 4],
            gpu_known_z_len: 0,
            gpu_shadow_log: Vec::new(),
            gpu_shadow_bytes: 0,
            batch_init_tmem: None,
            batch_has_color_draw: false,
            batch_has_z_write: false,
            batch_reads_z: false,
            batch_is_z_clear: false,
            batch_starts_full_clear: false,
            batch_full_z_clear: false,
            batch_has_fb_to_tmem: false,
            batch_preserve_prev_tmem: false,
            batch_z_needs_tmem: false,
            batch_z_needs_color_cov: false,
            batch_max_row: 0,
            cancelled_on_host: false,
            tmem_dirty_from_gpu: false,
            pending_fb_tmem: Vec::new(),
            pending_fb_tmem_srcs: Vec::new(),
            batch_fb_tmem_srcs: Vec::new(),
        }
    }

    pub(crate) fn capture_snapshot(&self) -> Option<GpuQueueSnapshot> {
        if !self.gpu_mode {
            return None;
        }
        let any_fb = self.gpu_fb_targets.iter().any(|s| s.valid);
        if self.gpu_shadow_log.is_empty()
            && self.pending_fb_tmem.is_empty()
            && !self.tmem_dirty_from_gpu
            && !any_fb
            && self.gpu_known_z_len == 0
        {
            return None;
        }
        Some(GpuQueueSnapshot {
            gpu_shadow_log: self.gpu_shadow_log.clone(),
            gpu_shadow_bytes: self.gpu_shadow_bytes,
            gpu_fb_targets: self.gpu_fb_targets,
            gpu_known_z_bases: self.gpu_known_z_bases,
            gpu_known_z_len: self.gpu_known_z_len,
            pending_fb_tmem: self.pending_fb_tmem.clone(),
            pending_fb_tmem_srcs: self.pending_fb_tmem_srcs.clone(),
            tmem_dirty_from_gpu: self.tmem_dirty_from_gpu,
            worker_tmem: self.worker_tmem.clone(),
            worker_tile_sizes: self.worker_tile_sizes,
            worker_tmem_valid: self.worker_tmem_valid,
        })
    }

    pub(crate) fn restore_snapshot(&mut self, snap: Option<&GpuQueueSnapshot>) {
        self.invalidate();
        if self.gpu_mode {
            if let Some(s) = snap {
                self.gpu_shadow_log = s.gpu_shadow_log.clone();
                self.gpu_shadow_bytes = s.gpu_shadow_bytes;
                self.gpu_fb_targets = s.gpu_fb_targets;
                self.gpu_present_targets = s.gpu_fb_targets;
                self.gpu_known_z_bases = s.gpu_known_z_bases;
                self.gpu_known_z_len = s.gpu_known_z_len;
                self.pending_fb_tmem = s.pending_fb_tmem.clone();
                self.pending_fb_tmem_srcs = s.pending_fb_tmem_srcs.clone();
                self.tmem_dirty_from_gpu = s.tmem_dirty_from_gpu;
                *self.worker_tmem = *s.worker_tmem;
                self.worker_tile_sizes = s.worker_tile_sizes;
                // Never assume the WebGL2 renderer's live TMEM matches a rolled-back snapshot:
                // short (1..=4 frame) rollbacks skip `invalidateAll()`, so always force a full
                // TMEM upload on the next batch after any restore.
                self.worker_tmem_valid = false;
                let _ = self.recompute_guard();
            }
        }
    }

    #[inline(always)]
    pub(crate) fn tmem_dirty_from_gpu(&self) -> bool {
        self.gpu_mode && self.tmem_dirty_from_gpu
    }

    #[inline(always)]
    pub(crate) fn has_shadows(&self) -> bool {
        self.gpu_mode && !self.gpu_shadow_log.is_empty()
    }

    #[inline(always)]
    pub(crate) fn has_deferred_state(&self) -> bool {
        self.gpu_mode
            && (!self.gpu_shadow_log.is_empty()
                || !self.pending_fb_tmem.is_empty()
                || self.tmem_dirty_from_gpu)
    }

    #[inline(always)]
    pub(crate) fn overlaps_pending_fb_tmem(&self, addr: usize, len: usize) -> bool {
        if !self.gpu_mode || self.pending_fb_tmem_srcs.is_empty() || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        self.pending_fb_tmem_srcs
            .iter()
            .any(|&(lo, hi)| ranges_overlap(addr, end, lo, hi))
    }

    fn record_target_slot(targets: &mut [GpuFbTarget; 8], base: usize, width: u32, rows: u32) {
        let end = base.saturating_add((width as usize) * (rows as usize) * 2);
        for slot in targets.iter_mut() {
            if slot.valid && slot.base == base {
                slot.end = if slot.width == width {
                    slot.end.max(end)
                } else {
                    end
                };
                slot.width = width;
                return;
            }
        }
        for slot in targets.iter_mut() {
            if !slot.valid {
                *slot = GpuFbTarget { base, end, width, valid: true };
                return;
            }
        }
        targets.rotate_left(1);
        targets[7] = GpuFbTarget { base, end, width, valid: true };
    }

    fn push_gpu_invalidated(&mut self, base: usize, end: usize) {
        let b = base as u32;
        for entry in &mut self.gpu_invalidated_bases[..self.gpu_invalidated_len] {
            if entry.0 == b {
                entry.1 = entry.1.max(end);
                return;
            }
        }
        if self.gpu_invalidated_len < self.gpu_invalidated_bases.len() {
            self.gpu_invalidated_bases[self.gpu_invalidated_len] = (b, end);
            self.gpu_invalidated_len += 1;
        } else {
            self.gpu_invalidated_bases.rotate_left(1);
            self.gpu_invalidated_bases[7] = (b, end);
        }
    }

    fn record_gpu_fb(&mut self, base: usize, width: u32, rows: u32, full_clear: bool) {
        let new_end = base.saturating_add((width as usize) * (rows as usize) * 2);
        if full_clear {
            // Only remove a stale pending presentation invalidation when a full clear covers
            // at least the full extent of the previously invalidated target.
            let b32 = base as u32;
            if let Some(pos) = self.gpu_invalidated_bases[..self.gpu_invalidated_len]
                .iter()
                .position(|&(x, inv_end)| x == b32 && new_end >= inv_end)
            {
                self.gpu_invalidated_len -= 1;
                self.gpu_invalidated_bases[pos] = self.gpu_invalidated_bases[self.gpu_invalidated_len];
            }
        }
        Self::record_target_slot(&mut self.gpu_fb_targets, base, width, rows);
        Self::record_target_slot(&mut self.gpu_present_targets, base, width, rows);
    }

    fn evict_gpu_fb(&mut self, base: usize) {
        for slot in &mut self.gpu_fb_targets {
            if slot.valid && slot.base == base {
                slot.valid = false;
            }
        }
        for slot in &mut self.gpu_present_targets {
            if slot.valid && slot.base == base {
                slot.valid = false;
            }
        }
    }

    pub fn invalidate_gpu_fb_range(&mut self, addr: usize, len: usize) {
        if !self.gpu_mode || len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let mut fb_changed = false;
        for slot in &mut self.gpu_fb_targets {
            if slot.valid && ranges_overlap(addr, end, slot.base, slot.end) {
                slot.valid = false;
                fb_changed = true;
            }
        }
        let mut bases = [(0usize, 0usize); 8];
        let mut count = 0usize;
        for slot in &mut self.gpu_present_targets {
            if slot.valid && ranges_overlap(addr, end, slot.base, slot.end) {
                slot.valid = false;
                bases[count] = (slot.base, slot.end);
                count += 1;
            }
        }
        for &(b, e) in &bases[..count] {
            self.push_gpu_invalidated(b, e);
        }
        if fb_changed {
            let _ = self.recompute_guard();
        }
    }

    #[inline]
    fn fnv64_bytes(slice: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in slice {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    #[inline]
    fn boundary_hashes(ram: &[u8], base: usize, end: usize) -> (u64, u64) {
        let end = end.min(ram.len());
        if base >= end {
            return (0, 0);
        }
        const P: usize = 4096;
        let first_full = (base + P - 1) & !(P - 1);
        let last_full = end & !(P - 1);
        let head = if base < first_full {
            Self::fnv64_bytes(&ram[base..first_full.min(end)])
        } else {
            0
        };
        let tail = if end > last_full && last_full >= first_full {
            Self::fnv64_bytes(&ram[last_full..end])
        } else {
            0
        };
        (head, tail)
    }

    /// Re-baseline partial boundary-page hashes for all live presentation targets from `ram`
    /// after GPU draws, shadow materialization, or snapshot restore.
    pub(crate) fn refresh_present_hashes(&mut self, ram: &[u8]) {
        for (i, slot) in self.gpu_present_targets.iter().enumerate() {
            if slot.valid {
                self.gpu_present_hashes[i] = Self::boundary_hashes(ram, slot.base, slot.end);
            }
        }
    }

    /// Scan presentation-only `gpu_present_targets` against `dirty` and `ram` and push any
    /// target whose RDRAM bytes were written by CPU/DMA/SW-RDP onto `gpu_invalidated_bases`
    /// without ever mutating emulation's `gpu_fb_targets`.
    fn scan_present_invalidated(&mut self, dirty: &crate::pages::DirtyPages, ram: &[u8]) {
        if !self.gpu_mode {
            return;
        }
        const P: usize = 4096;
        let mut bases = [(0usize, 0usize); 8];
        let mut count = 0usize;
        for (i, slot) in self.gpu_present_targets.iter_mut().enumerate() {
            if !slot.valid {
                continue;
            }
            let mut written = dirty.any_gpu_written_in_range(slot.base, slot.end);
            if !written {
                let end = slot.end.min(ram.len());
                if slot.base < end {
                    let first_full = (slot.base + P - 1) & !(P - 1);
                    let last_full = end & !(P - 1);
                    let (old_head, old_tail) = self.gpu_present_hashes[i];
                    if slot.base < first_full && dirty.is_gpu_written_page(slot.base >> 12) {
                        if Self::fnv64_bytes(&ram[slot.base..first_full.min(end)]) != old_head {
                            written = true;
                        }
                    }
                    if !written
                        && end > last_full
                        && last_full >= first_full
                        && dirty.is_gpu_written_page(last_full >> 12)
                    {
                        if Self::fnv64_bytes(&ram[last_full..end]) != old_tail {
                            written = true;
                        }
                    }
                }
            }
            if written {
                slot.valid = false;
                bases[count] = (slot.base, slot.end);
                count += 1;
            }
        }
        for &(b, e) in &bases[..count] {
            self.push_gpu_invalidated(b, e);
        }
    }

    /// Invalidate any closed GPU presentation target whose RDRAM pages were written by
    /// CPU/DMA/SW-RDP since the GPU last drew it, returning one pending invalidated base
    /// per call (`u32::MAX` when empty). Never mutates emulation state.
    pub(crate) fn poll_gpu_invalidated(&mut self, dirty: &crate::pages::DirtyPages, ram: &[u8]) -> u32 {
        self.scan_present_invalidated(dirty, ram);
        if self.gpu_invalidated_len == 0 {
            return u32::MAX;
        }
        self.gpu_invalidated_len -= 1;
        self.gpu_invalidated_bases[self.gpu_invalidated_len].0
    }

    fn record_gpu_z_base(&mut self, z_base: usize) {
        if z_base == 0 {
            return;
        }
        for i in 0..self.gpu_known_z_len {
            if self.gpu_known_z_bases[i] == z_base {
                return;
            }
        }
        if self.gpu_known_z_len < self.gpu_known_z_bases.len() {
            self.gpu_known_z_bases[self.gpu_known_z_len] = z_base;
            self.gpu_known_z_len += 1;
        } else {
            self.gpu_known_z_bases.rotate_left(1);
            self.gpu_known_z_bases[3] = z_base;
        }
    }

    #[inline]
    fn is_gpu_known_z(&self, base: usize) -> bool {
        self.gpu_known_z_bases[..self.gpu_known_z_len].contains(&base)
    }

    /// Find the live GPU RGBA5551 color target containing `vram_addr`, preferring the
    /// largest `base <= vram_addr` so tightly-packed triple buffers (e.g. Mario Tennis)
    /// resolve to the exact target even when an earlier buffer's 240-row bound overlaps.
    fn find_gpu_fb(&self, vram_addr: usize, include_active: bool) -> Option<GpuFbTarget> {
        let mut best: Option<GpuFbTarget> = None;
        for &slot in &self.gpu_fb_targets {
            if slot.valid && vram_addr >= slot.base && vram_addr < slot.end {
                if best.map_or(true, |b| slot.base >= b.base) {
                    best = Some(slot);
                }
            }
        }
        if include_active && self.active && self.batch_has_color_draw {
            if vram_addr >= self.c_base && vram_addr < self.c_end {
                let act = GpuFbTarget {
                    base: self.c_base,
                    end: self.c_end,
                    width: self.fb_w,
                    valid: true,
                };
                if best.map_or(true, |b| act.base >= b.base) {
                    best = Some(act);
                }
            }
        }
        best
    }

    /// Build a 6-word `PKT_FB_TO_TMEM` packet if `op` (`0x33` LoadBlock / `0x34` LoadTile)
    /// reads an RGBA5551 tile/block from a live GPU ColorTarget.
    fn try_build_fb_to_tmem(
        &mut self,
        rdp: &mut RdpState,
        op: u8,
        w0: u32,
        w1: u32,
        include_active: bool,
    ) -> Option<[u64; FB_TO_TMEM_WORDS]> {
        if op != 0x33 && op != 0x34 {
            return None;
        }
        let ti0 = (rdp.tex_image >> 32) as u32;
        let ti1 = rdp.tex_image as u32;
        let ti_fmt = (ti0 >> 21) & 7;
        let ti_size = (ti0 >> 19) & 3;
        if ti_fmt != 0 || ti_size != 2 {
            return None;
        }
        let tile = ((w1 >> 24) & 7) as usize;
        let raw_tile = rdp.tiles[tile];
        let meta_fmt = ((raw_tile >> 53) & 7) as u32;
        let meta_size = ((raw_tile >> 51) & 3) as u32;
        if meta_fmt != 0 || meta_size != 2 {
            return None;
        }
        let ti_addr = (ti1 & 0x00ff_ffff) as usize;
        let ti_width = (ti0 & 0x3ff) + 1;
        let slo = (w0 >> 12) & 0xfff;
        let tlo = w0 & 0xfff;
        let shi = (w1 >> 12) & 0xfff;
        let thi = w1 & 0xfff;
        let tmem_off_words = (((raw_tile >> 32) & 511) as u32) << 2;
        let tmem_stride_words = (((raw_tile >> 41) & 511) as u32) << 2;

        let is_block = op == 0x33;
        let (vram_addr, width, height, dxt) = if is_block {
            let pixel_count = (shi.wrapping_sub(slo).wrapping_add(1)) & 0xfff;
            if pixel_count == 0 || pixel_count > 2048 {
                return None;
            }
            let width = (pixel_count + 3) & !3;
            let vram_addr = ti_addr
                .wrapping_add(((ti_width.wrapping_mul(tlo).wrapping_add(slo)) as usize) << 1);
            (vram_addr, width, 1u32, thi << 5)
        } else {
            if (thi >> 2) < (tlo >> 2) {
                return None;
            }
            let pixels = ((shi >> 2).wrapping_sub(slo >> 2).wrapping_add(1)) & 0xfff;
            if pixels == 0 {
                return None;
            }
            let width = (pixels + 3) & !3;
            let height = (thi >> 2) - (tlo >> 2) + 1;
            let bytes_per_line = (width * 2).max(tmem_stride_words * 2);
            if bytes_per_line.saturating_mul(height) > 4096 {
                return None;
            }
            let vram_addr = ti_addr.wrapping_add(
                ((ti_width.wrapping_mul(tlo >> 2).wrapping_add(slo >> 2)) as usize) << 1,
            );
            (vram_addr, width, height, 0u32)
        };

        let fb = self.find_gpu_fb(vram_addr, include_active)?;

        let sz = sizes_of((slo << 12) | tlo, (shi << 12) | thi);
        if rdp.tile_sizes[tile] != sz {
            rdp.tile_sizes[tile] = sz;
            rdp.scratch.invalidate_tile(tile);
        }
        self.worker_tile_sizes[tile] = sz;
        // Poison worker_tmem over the GPU-written TMEM span so any subsequent CPU TMEM load
        // into the same words is guaranteed not to be diff-trimmed away!
        let span = if is_block || tmem_stride_words == 0 {
            (width as usize).min(2048)
        } else {
            ((height as usize) * (tmem_stride_words as usize)).min(2048)
        };
        let off = (tmem_off_words as usize) & 0x7ff;
        for k in 0..span {
            self.worker_tmem[(off + k) & 0x7ff] ^= 0xffff;
        }

        let hdr = (PKT_FB_TO_TMEM << 62)
            | (u64::from(is_block) << 61)
            | ((tile as u64) << 56)
            | (((fb.base as u64) & 0x00ff_ffff) << 32)
            | ((vram_addr as u64) & 0xffff_ffff);
        let dims = (((fb.width as u64) & 0x7ff) << 48)
            | (((ti_width as u64) & 0x7ff) << 32)
            | (((tmem_off_words as u64) & 0x7ff) << 16)
            | ((tmem_stride_words as u64) & 0xfff);
        let size_dxt = (((width as u64) & 0xfff) << 48)
            | (((height as u64) & 0xfff) << 32)
            | (dxt as u64);
        let raw_cmd = ((w0 as u64) << 32) | (w1 as u64);
        Some([hdr, sz, dims, size_dxt, rdp.tex_image, raw_cmd])
    }

    /// Invalidate worker state (called on snapshot/checkpoint restore or enable toggle).
    pub fn invalidate(&mut self) {
        self.active = false;
        self.need_sync = false;
        self.sync_is_readback = false;
        self.want_push = false;
        self.need_init_fb = false;
        self.no_new_batch = false;
        self.worker_tmem_valid = false;
        self.c_base = 0;
        self.c_end = 0;
        self.z_base = 0;
        self.z_end = 0;
        self.guard_c_lo = 0;
        self.guard_c_len = 0;
        self.guard_z_lo = 0;
        self.guard_z_len = 0;
        self.has_z = false;
        self.fb_w = 0;
        self.batch_y_lo = 0;
        self.batch_rows = 0;
        self.queued_draws = 0;
        self.batch_bytes_sent = 0;
        self.cmds.clear();
        self.pending_list.clear();
        self.pending_pos = 0;
        self.pending_rdram = None;
        self.has_saved_tmem = false;
        self.gpu_fb_targets = [GpuFbTarget::default(); 8];
        self.gpu_present_targets = [GpuFbTarget::default(); 8];
        self.gpu_present_hashes = [(0, 0); 8];
        self.gpu_invalidated_len = 0;
        self.gpu_known_z_len = 0;
        self.gpu_shadow_log.clear();
        self.gpu_shadow_bytes = 0;
        self.batch_init_tmem = None;
        self.batch_has_color_draw = false;
        self.batch_has_z_write = false;
        self.batch_reads_z = false;
        self.batch_is_z_clear = false;
        self.batch_starts_full_clear = false;
        self.batch_full_z_clear = false;
        self.batch_has_fb_to_tmem = false;
        self.batch_preserve_prev_tmem = false;
        self.batch_z_needs_tmem = false;
        self.batch_z_needs_color_cov = false;
        self.batch_max_row = 0;
        self.cancelled_on_host = false;
        self.tmem_dirty_from_gpu = false;
        self.pending_fb_tmem.clear();
        self.pending_fb_tmem_srcs.clear();
        self.batch_fb_tmem_srcs.clear();
    }

    /// True if `rdp_step_chunk` must yield to JS (`SYNC_BARRIER` or `PUSH_CHUNK`).
    #[inline(always)]
    pub fn needs_yield(&self) -> bool {
        self.need_sync || self.want_push
    }

    /// True if any active batch OR retained closed GPU shadow requires CPU/DMA hazard guarding.
    #[inline(always)]
    pub fn has_guard(&self) -> bool {
        self.active || self.guard_c_len != 0 || self.guard_z_len != 0
    }

    /// Recompute `guard_c_lo/len` and `guard_z_lo/len` to cover the active batch (if any) plus
    /// every unmaterialized closed GPU shadow range. Returns `true` if every range fit within
    /// two `MAX_GUARD_MERGE_SPAN` windows, or `false` if the caller must materialize shadows
    /// (never silently evicting unreplayed draws!).
    pub(crate) fn recompute_guard(&mut self) -> bool {
        let mut c_lo = usize::MAX;
        let mut c_hi = 0usize;
        let mut z_lo = usize::MAX;
        let mut z_hi = 0usize;
        if self.active {
            let y_off = (self.batch_y_lo as usize) * (self.fb_w as usize) * 2;
            c_lo = (self.c_base + y_off) & !7;
            c_hi = (self.c_end + 7) & !7;
            if self.has_z {
                z_lo = (self.z_base + y_off) & !7;
                z_hi = (self.z_end + 7) & !7;
            }
        }
        #[inline]
        fn fit_window(
            s_lo: usize,
            s_hi: usize,
            c_lo: &mut usize,
            c_hi: &mut usize,
            z_lo: &mut usize,
            z_hi: &mut usize,
        ) -> bool {
            let c_span = if *c_hi != 0 {
                let span = (*c_hi).max(s_hi) - (*c_lo).min(s_lo);
                (span <= MAX_GUARD_MERGE_SPAN).then_some(span)
            } else {
                None
            };
            let z_span = if *z_hi != 0 {
                let span = (*z_hi).max(s_hi) - (*z_lo).min(s_lo);
                (span <= MAX_GUARD_MERGE_SPAN).then_some(span)
            } else {
                None
            };
            match (c_span, z_span) {
                (Some(cs), Some(zs)) => {
                    if cs <= zs {
                        *c_lo = (*c_lo).min(s_lo);
                        *c_hi = (*c_hi).max(s_hi);
                    } else {
                        *z_lo = (*z_lo).min(s_lo);
                        *z_hi = (*z_hi).max(s_hi);
                    }
                    true
                }
                (Some(_), None) => {
                    *c_lo = (*c_lo).min(s_lo);
                    *c_hi = (*c_hi).max(s_hi);
                    true
                }
                (None, Some(_)) => {
                    *z_lo = (*z_lo).min(s_lo);
                    *z_hi = (*z_hi).max(s_hi);
                    true
                }
                (None, None) => {
                    if *c_hi == 0 {
                        *c_lo = s_lo;
                        *c_hi = s_hi;
                        true
                    } else if *z_hi == 0 {
                        *z_lo = s_lo;
                        *z_hi = s_hi;
                        true
                    } else {
                        false
                    }
                }
            }
        }
        let mut all_fit = true;
        if self.gpu_mode {
            let has_unmat_color = self
                .gpu_shadow_log
                .iter()
                .any(|x| x.has_color && !x.color_materialized);
            // Pass 1: Z shadow ranges (including Z-buffers read/written by unmaterialized color
            // draws, and already-materialized Z clears while earlier unmaterialized color draws
            // remain so a later color replay cannot overwrite a subsequent CPU Z write).
            for e in &self.gpu_shadow_log {
                let guard_z = ((e.is_z_clear || e.has_z_write)
                    && (!e.z_materialized || has_unmat_color))
                    || (e.reads_z && e.has_color && !e.color_materialized);
                if !guard_z || e.z_end <= e.z_guard_lo {
                    continue;
                }
                let s_lo = e.z_guard_lo & !7;
                let s_hi = (e.z_end + 7) & !7;
                if !fit_window(s_lo, s_hi, &mut c_lo, &mut c_hi, &mut z_lo, &mut z_hi) {
                    all_fit = false;
                }
            }
            // Pass 2: Color shadow ranges.
            for e in &self.gpu_shadow_log {
                if !e.has_color || e.color_materialized || e.c_end <= e.c_guard_lo {
                    continue;
                }
                let s_lo = e.c_guard_lo & !7;
                let s_hi = (e.c_end + 7) & !7;
                if !fit_window(s_lo, s_hi, &mut c_lo, &mut c_hi, &mut z_lo, &mut z_hi) {
                    all_fit = false;
                }
            }
            // Pass 3: Source framebuffers referenced by pending or closed `PKT_FB_TO_TMEM` loads.
            for &(lo, hi) in &self.pending_fb_tmem_srcs {
                if hi <= lo {
                    continue;
                }
                let s_lo = lo & !7;
                let s_hi = (hi + 7) & !7;
                if !fit_window(s_lo, s_hi, &mut c_lo, &mut c_hi, &mut z_lo, &mut z_hi) {
                    all_fit = false;
                }
            }
            for e in &self.gpu_shadow_log {
                if e.fb_tmem_srcs.is_empty() {
                    continue;
                }
                if !e.color_materialized || !e.z_materialized || self.tmem_dirty_from_gpu {
                    for &(lo, hi) in &e.fb_tmem_srcs {
                        if hi <= lo {
                            continue;
                        }
                        let s_lo = lo & !7;
                        let s_hi = (hi + 7) & !7;
                        if !fit_window(s_lo, s_hi, &mut c_lo, &mut c_hi, &mut z_lo, &mut z_hi) {
                            all_fit = false;
                        }
                    }
                }
            }
            // Pass 4 (best-effort, deterministic emulation state only): keep live `gpu_fb_targets`
            // guarded when they fit within the 2 windows without forcing materialization, so CPU
            // writes to boundary pages after shadow drain still invalidate both `gpu_fb_targets`
            // and `gpu_present_targets` byte-exact.
            for slot in &self.gpu_fb_targets {
                if !slot.valid || slot.end <= slot.base {
                    continue;
                }
                let s_lo = slot.base & !7;
                let s_hi = (slot.end + 7) & !7;
                let _ = fit_window(s_lo, s_hi, &mut c_lo, &mut c_hi, &mut z_lo, &mut z_hi);
            }
        }
        if c_hi > c_lo {
            self.guard_c_lo = c_lo;
            self.guard_c_len = c_hi - c_lo;
        } else {
            self.guard_c_lo = 0;
            self.guard_c_len = 0;
        }
        if z_hi > z_lo {
            self.guard_z_lo = z_lo;
            self.guard_z_len = z_hi - z_lo;
        } else {
            self.guard_z_lo = 0;
            self.guard_z_len = 0;
        }
        all_fit
    }

    /// True if `[addr, addr + len)` overlaps the active worker/GPU-owned FB or ZB.
    #[inline(always)]
    pub fn overlaps_active(&self, addr: usize, len: usize) -> bool {
        if !self.active || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        let y_off = (self.batch_y_lo as usize) * (self.fb_w as usize) * 2;
        ranges_overlap(addr, end, self.c_base + y_off, self.c_end)
            || (self.has_z && ranges_overlap(addr, end, self.z_base + y_off, self.z_end))
    }

    /// True if `[addr, addr + len)` overlaps any unmaterialized closed GPU color shadow.
    #[inline(always)]
    pub(crate) fn overlaps_shadow_color(&self, addr: usize, len: usize) -> bool {
        if !self.gpu_mode || self.gpu_shadow_log.is_empty() || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        for e in &self.gpu_shadow_log {
            if e.has_color && !e.color_materialized && ranges_overlap(addr, end, e.c_guard_lo, e.c_end) {
                return true;
            }
        }
        false
    }

    /// True if `[addr, addr + len)` overlaps any unmaterialized closed GPU Z write/clear.
    #[inline(always)]
    pub(crate) fn overlaps_shadow_z_write(&self, addr: usize, len: usize) -> bool {
        if !self.gpu_mode || self.gpu_shadow_log.is_empty() || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        for e in &self.gpu_shadow_log {
            if (e.is_z_clear || e.has_z_write)
                && !e.z_materialized
                && ranges_overlap(addr, end, e.z_guard_lo, e.z_end)
            {
                return true;
            }
        }
        false
    }

    /// True if `[addr, addr + len)` overlaps any unmaterialized closed GPU Z shadow
    /// (including Z ranges read/written by unmaterialized color draws, and already-materialized
    /// Z clears while earlier unmaterialized color draws remain).
    #[inline(always)]
    pub(crate) fn overlaps_shadow_z(&self, addr: usize, len: usize) -> bool {
        if !self.gpu_mode || self.gpu_shadow_log.is_empty() || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        let has_unmat_color = self
            .gpu_shadow_log
            .iter()
            .any(|x| x.has_color && !x.color_materialized);
        for e in &self.gpu_shadow_log {
            let active_z = ((e.is_z_clear || e.has_z_write)
                && (!e.z_materialized || has_unmat_color))
                || (e.reads_z && e.has_color && !e.color_materialized);
            if active_z && ranges_overlap(addr, end, e.z_guard_lo, e.z_end) {
                return true;
            }
        }
        false
    }

    /// True if `[addr, addr + len)` overlaps any R2T source framebuffer referenced by a
    /// pending or closed `PKT_FB_TO_TMEM` packet.
    #[inline(always)]
    fn overlaps_closed_fb_tmem_srcs(&self, addr: usize, len: usize) -> bool {
        if !self.gpu_mode || self.gpu_shadow_log.is_empty() || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        for e in &self.gpu_shadow_log {
            if !e.fb_tmem_srcs.is_empty()
                && (!e.color_materialized || !e.z_materialized || self.tmem_dirty_from_gpu)
            {
                for &(lo, hi) in &e.fb_tmem_srcs {
                    if ranges_overlap(addr, end, lo, hi) {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// True if `[addr, addr + len)` overlaps any retained closed GPU shadow (Color, Z, or R2T source).
    #[inline(always)]
    pub fn overlaps_shadow(&self, addr: usize, len: usize) -> bool {
        self.overlaps_shadow_color(addr, len)
            || self.overlaps_shadow_z(addr, len)
            || self.overlaps_pending_fb_tmem(addr, len)
            || self.overlaps_closed_fb_tmem_srcs(addr, len)
    }

    /// True if `[addr, addr + len)` overlaps the active batch OR any retained closed GPU shadow.
    #[inline(always)]
    pub fn overlaps(&self, addr: usize, len: usize) -> bool {
        self.overlaps_active(addr, len) || self.overlaps_shadow(addr, len)
    }

    /// Prune superseded prefix entries from `gpu_shadow_log` once neither their Color nor Z
    /// is still needed by any later unmaterialized entry.
    fn prune_shadow_log(&mut self) {
        if self.gpu_shadow_log.is_empty() {
            return;
        }
        // Only prune from the front while an entry has no unmaterialized output AND no later
        // unmaterialized entry or GPU-diverged TMEM depends on it.
        if self.tmem_dirty_from_gpu || !self.pending_fb_tmem.is_empty() {
            return;
        }
        let any_later_fb_tmem = self
            .gpu_shadow_log
            .iter()
            .any(|e| e.has_fb_to_tmem && (!e.color_materialized || !e.z_materialized));
        if any_later_fb_tmem {
            return;
        }
        let mut drop_n = 0usize;
        for (idx, e) in self.gpu_shadow_log.iter().enumerate() {
            let color_done = !e.has_color || e.color_materialized;
            let z_done = !(e.is_z_clear || e.has_z_write) || e.z_materialized;
            if !color_done || !z_done {
                break;
            }
            // Keep a Z-clear/Z-write entry if any later unmaterialized color entry reads/writes overlapping Z!
            let z_needed_later = (e.is_z_clear || e.has_z_write)
                && self.gpu_shadow_log[idx + 1..].iter().any(|later| {
                    later.has_color
                        && !later.color_materialized
                        && (later.reads_z || later.has_z_write)
                        && ranges_overlap(later.z_guard_lo, later.z_end, e.z_guard_lo, e.z_end)
                });
            if z_needed_later {
                break;
            }
            drop_n += 1;
        }
        if drop_n > 0 {
            for e in self.gpu_shadow_log.drain(..drop_n) {
                self.gpu_shadow_bytes = self.gpu_shadow_bytes.saturating_sub(e.byte_cost);
            }
        }
    }

    /// Pure read-only projection of all pending closed GPU shadows and pending FB-to-TMEM loads
    /// onto scratch `(rdp, ram)` without mutating `self`, live `Machine::ram`, `DirtyPages`,
    /// or `sync_digest`. Used by `vi_scan_now`, `write_checkpoint`, `digest`, and `sync_digest`.
    #[cold]
    #[inline(never)]
    pub(crate) fn project_shadows_onto(&self, rdp: &mut RdpState, ram: &mut [u8]) {
        if !self.has_deferred_state() {
            return;
        }
        let saved_regs = write_state_regs_array(rdp);
        let saved_tmem = Arc::clone(&rdp.tmem);
        let saved_z_only = rdp.scratch.z_only;
        let saved_z_only_base = rdp.scratch.z_only_base;
        rdp.scratch.z_only = false;
        let mut run = Run::default();
        for entry in &self.gpu_shadow_log {
            if !entry.preserve_prev_tmem {
                if let Some(ref init_tm) = entry.init_tmem {
                    rdp.tmem = Arc::clone(init_tm);
                    rdp.scratch.invalidate_tmem();
                }
            }
            let res = Self::replay_packets_pure(
                &entry.cmds,
                false,
                true,
                entry.preserve_prev_tmem,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "GPU shadow projection replay failed");
        }
        if !self.pending_fb_tmem.is_empty() {
            read_state_regs(rdp, &saved_regs);
            let res = Self::replay_packets_pure(
                &self.pending_fb_tmem,
                false,
                true,
                true,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "GPU pending FB-to-TMEM projection replay failed");
        }
        rdp.scratch.z_only = saved_z_only;
        rdp.scratch.z_only_base = saved_z_only_base;
        if !(self.tmem_dirty_from_gpu || !self.pending_fb_tmem.is_empty()) {
            rdp.tmem = saved_tmem;
        } else {
            rdp.scratch.invalidate_tmem();
        }
        read_state_regs(rdp, &saved_regs);
    }

    /// Fast deterministic Z-only materialization for read-only CPU Z-buffer accesses that do
    /// not overlap any unmaterialized Color shadow. Never mutates color RDRAM.
    /// Falls back to exact full chronological materialization whenever depth decisions could
    /// depend on framebuffer coverage, unmaterialized R2T textures, >4 Z bases, or a Z-buffer
    /// without a preceding `full_z_clear` in `gpu_shadow_log`.
    #[cold]
    #[inline(never)]
    pub(crate) fn materialize_z_shadow_overlapping(
        &mut self,
        addr: usize,
        len: usize,
        rdp: &mut RdpState,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
    ) {
        if !self.gpu_mode || self.gpu_shadow_log.is_empty() || len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        // Find which Z base(s) are hit by `[addr, end)` and still need Z materialization.
        let mut targets = [0usize; 4];
        let mut target_n = 0usize;
        for e in &self.gpu_shadow_log {
            if (e.is_z_clear || e.has_z_write)
                && !e.z_materialized
                && ranges_overlap(addr, end, e.z_guard_lo, e.z_end)
                && !targets[..target_n].contains(&e.z_base)
            {
                if target_n < targets.len() {
                    targets[target_n] = e.z_base;
                    target_n += 1;
                } else {
                    self.materialize_all_shadows(rdp, ram, dirty);
                    return;
                }
            }
        }
        if target_n == 0 {
            return;
        }
        // Verify Z-only replay is provably bit-exact with full software replay:
        // 1. No matching Z entry depends on framebuffer memory coverage (`z_needs_color_cov`)
        //    or R2T-fed alpha test (`z_needs_tmem && (has_fb_to_tmem || preserve_prev_tmem)`).
        // 2. Every unmaterialized color entry that reads/writes a target Z range is preceded by
        //    a `full_z_clear` in `gpu_shadow_log` covering its ENTIRE `[z_guard_lo, z_end)` range
        //    (so a short 3-row/20-row clear cannot authorize Z-only replay for a 240-row draw!).
        let mut seen_full_z_clear_range: [(usize, usize); 4] = [(usize::MAX, 0); 4];
        for e in &self.gpu_shadow_log {
            if let Some(ti) = targets[..target_n].iter().position(|&b| b == e.z_base) {
                if e.is_z_clear && e.full_z_clear {
                    let (lo, hi) = seen_full_z_clear_range[ti];
                    if hi == 0 {
                        seen_full_z_clear_range[ti] = (e.z_guard_lo, e.z_end);
                    } else if e.z_guard_lo <= hi && e.z_end >= lo {
                        seen_full_z_clear_range[ti] = (lo.min(e.z_guard_lo), hi.max(e.z_end));
                    } else if (e.z_end - e.z_guard_lo) >= (hi - lo) {
                        seen_full_z_clear_range[ti] = (e.z_guard_lo, e.z_end);
                    }
                }
                if (e.is_z_clear || e.has_z_write)
                    && !e.z_materialized
                    && (e.z_needs_color_cov
                        || (e.z_needs_tmem && (e.has_fb_to_tmem || e.preserve_prev_tmem)))
                {
                    self.materialize_all_shadows(rdp, ram, dirty);
                    return;
                }
                if e.has_color && !e.color_materialized && (e.reads_z || e.has_z_write) {
                    let (cl_lo, cl_hi) = seen_full_z_clear_range[ti];
                    if cl_hi == 0 || cl_lo > e.z_guard_lo || cl_hi < e.z_end {
                        self.materialize_all_shadows(rdp, ram, dirty);
                        return;
                    }
                }
            }
        }

        let saved_regs = write_state_regs_array(rdp);
        let saved_tmem = Arc::clone(&rdp.tmem);
        let saved_z_only = rdp.scratch.z_only;
        let saved_z_only_base = rdp.scratch.z_only_base;

        let mut run = Run::default();
        for e in &mut self.gpu_shadow_log {
            if !(e.is_z_clear || e.has_z_write) || e.z_materialized {
                continue;
            }
            if !targets[..target_n].contains(&e.z_base) {
                continue;
            }
            rdp.scratch.z_only = true;
            rdp.scratch.z_only_base = e.z_base as u32;
            if e.z_needs_tmem && !e.preserve_prev_tmem {
                if let Some(ref init_tm) = e.init_tmem {
                    rdp.tmem = Arc::clone(init_tm);
                    rdp.scratch.invalidate_tmem();
                }
            }
            let res = Self::replay_packets_pure(
                &e.cmds,
                true,
                e.z_needs_tmem,
                e.preserve_prev_tmem,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "GPU Z-only shadow replay failed");
            e.z_materialized = true;
        }
        for &(lo, hi) in run.finish().dirty_ranges() {
            dirty.mark_shadow_range(lo, hi - lo);
        }
        self.refresh_present_hashes(ram);

        rdp.scratch.z_only = saved_z_only;
        rdp.scratch.z_only_base = saved_z_only_base;
        rdp.tmem = saved_tmem;
        read_state_regs(rdp, &saved_regs);

        self.prune_shadow_log();
        let _ = self.recompute_guard();
    }

    /// Deterministically materialize ALL retained closed GPU shadows and pending FB-to-TMEM
    /// loads into `ram` and canonical `rdp.tmem` in exact chronological submission order.
    /// Always marks materialized pages via `mark_shadow_range` so unrelated GPU FBOs stay valid;
    /// the triggering CPU/DMA write itself marks `dirty.mark_range` and invalidates its exact bytes.
    #[cold]
    #[inline(never)]
    pub(crate) fn materialize_all_shadows(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
    ) {
        if !self.has_deferred_state() {
            return;
        }
        self.scan_present_invalidated(dirty, ram);
        let entries = core::mem::take(&mut self.gpu_shadow_log);
        let pending_tmem = core::mem::take(&mut self.pending_fb_tmem);
        self.pending_fb_tmem_srcs.clear();
        let was_tmem_dirty = self.tmem_dirty_from_gpu || !pending_tmem.is_empty();
        self.tmem_dirty_from_gpu = false;
        self.gpu_shadow_bytes = 0;
        let _ = self.recompute_guard();

        let saved_regs = write_state_regs_array(rdp);
        let saved_tmem = Arc::clone(&rdp.tmem);
        let saved_z_only = rdp.scratch.z_only;
        let saved_z_only_base = rdp.scratch.z_only_base;
        rdp.scratch.z_only = false;

        let mut run = Run::default();
        for entry in &entries {
            if !entry.preserve_prev_tmem {
                if let Some(ref init_tm) = entry.init_tmem {
                    rdp.tmem = Arc::clone(init_tm);
                    rdp.scratch.invalidate_tmem();
                }
            }
            let res = Self::replay_packets_pure(
                &entry.cmds,
                false,
                true,
                entry.preserve_prev_tmem,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "GPU chronological shadow replay failed");
        }
        if !pending_tmem.is_empty() {
            read_state_regs(rdp, &saved_regs);
            let res = Self::replay_packets_pure(&pending_tmem, false, true, true, rdp, ram, &mut run);
            debug_assert!(res.is_ok(), "GPU pending FB-to-TMEM replay failed");
        }
        let outcome = run.finish();
        for &(lo, hi) in outcome.dirty_ranges() {
            dirty.mark_shadow_range(lo, hi - lo);
        }

        rdp.scratch.z_only = saved_z_only;
        rdp.scratch.z_only_base = saved_z_only_base;
        if was_tmem_dirty {
            rdp.scratch.invalidate_tmem();
            self.worker_tmem_valid = false;
        } else {
            rdp.tmem = saved_tmem;
        }
        read_state_regs(rdp, &saved_regs);
        self.refresh_present_hashes(ram);
    }

    /// Materialize shadows and pending FB-to-TMEM loads into a `Run` (for paths that only have
    /// `&mut Run`, e.g. `stream_bytes` / `process_draw_cmd`).
    #[cold]
    #[inline(never)]
    fn materialize_all_shadows_into_run(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        out: &mut Run,
    ) {
        if !self.has_deferred_state() {
            return;
        }
        let entries = core::mem::take(&mut self.gpu_shadow_log);
        let pending_tmem = core::mem::take(&mut self.pending_fb_tmem);
        self.pending_fb_tmem_srcs.clear();
        let was_tmem_dirty = self.tmem_dirty_from_gpu || !pending_tmem.is_empty();
        self.tmem_dirty_from_gpu = false;
        self.gpu_shadow_bytes = 0;
        let _ = self.recompute_guard();

        let saved_regs = write_state_regs_array(rdp);
        let saved_tmem = Arc::clone(&rdp.tmem);
        let saved_z_only = rdp.scratch.z_only;
        let saved_z_only_base = rdp.scratch.z_only_base;
        rdp.scratch.z_only = false;

        let mut run = Run::default();
        for entry in &entries {
            if !entry.preserve_prev_tmem {
                if let Some(ref init_tm) = entry.init_tmem {
                    rdp.tmem = Arc::clone(init_tm);
                    rdp.scratch.invalidate_tmem();
                }
            }
            let res = Self::replay_packets_pure(
                &entry.cmds,
                false,
                true,
                entry.preserve_prev_tmem,
                rdp,
                ram,
                &mut run,
            );
            debug_assert!(res.is_ok(), "GPU chronological shadow replay failed");
        }
        if !pending_tmem.is_empty() {
            read_state_regs(rdp, &saved_regs);
            let res = Self::replay_packets_pure(&pending_tmem, false, true, true, rdp, ram, &mut run);
            debug_assert!(res.is_ok(), "GPU pending FB-to-TMEM replay failed");
        }
        for &(lo, hi) in run.finish().dirty_ranges() {
            out.shadow_dirty.mark(lo, hi - lo);
        }

        rdp.scratch.z_only = saved_z_only;
        rdp.scratch.z_only_base = saved_z_only_base;
        if was_tmem_dirty {
            rdp.scratch.invalidate_tmem();
            self.worker_tmem_valid = false;
        } else {
            rdp.tmem = saved_tmem;
        }
        read_state_regs(rdp, &saved_regs);
        self.refresh_present_hashes(ram);
    }

    fn replay_packets_pure(
        cmds: &[u64],
        z_only: bool,
        load_tmem: bool,
        preserve_init_tmem: bool,
        rdp: &mut RdpState,
        ram: &mut [u8],
        out: &mut Run,
    ) -> Result<(), ()> {
        let mut scratch = rdp
            .scratch
            .span
            .take()
            .unwrap_or_else(|| Box::new(SpanScratch::new()));
        let total_words = cmds.len();
        let mut i = 0usize;
        let mut res = Ok(());
        while i < total_words {
            let hdr = cmds[i];
            let tag = hdr >> 62;
            match tag {
                PKT_RAW => {
                    let op = ((hdr >> 56) & 0x3f) as u8;
                    let Some(need) = command_words(op) else {
                        res = Err(());
                        break;
                    };
                    if i + need > total_words {
                        res = Err(());
                        break;
                    }
                    if rdp.execute(ram, &cmds[i..i + need], out, &mut scratch).is_err() {
                        res = Err(());
                        break;
                    }
                    i += need;
                }
                PKT_TMEM_PATCH => {
                    let tile = ((hdr >> 56) & 7) as usize;
                    let start = ((hdr >> 16) & 0xfff) as usize;
                    let count = (hdr & 0xfff) as usize;
                    let data_words = count.div_ceil(4);
                    if i + 2 + data_words > total_words || start + count > 2048 {
                        res = Err(());
                        break;
                    }
                    if !z_only || load_tmem {
                        let sz = cmds[i + 1];
                        if rdp.tile_sizes[tile] != sz {
                            rdp.tile_sizes[tile] = sz;
                            rdp.scratch.invalidate_tile(tile);
                        }
                        let tm = Arc::make_mut(&mut rdp.tmem);
                        if start + count > 0x400 {
                            rdp.scratch.invalidate_tmem();
                        }
                        unpack_tmem_packed(
                            &mut tm[start..start + count],
                            &cmds[i + 2..i + 2 + data_words],
                        );
                    }
                    i += 2 + data_words;
                }
                PKT_INIT_STATE => {
                    let include_tmem = (hdr & 1) != 0;
                    let need = 1 + INIT_REG_WORDS + if include_tmem { TMEM_PACKED_WORDS } else { 0 };
                    if i + need > total_words {
                        res = Err(());
                        break;
                    }
                    read_state_regs(rdp, &cmds[i + 1..i + 1 + INIT_REG_WORDS]);
                    if include_tmem && !preserve_init_tmem && (!z_only || load_tmem) {
                        let base = i + 1 + INIT_REG_WORDS;
                        unpack_tmem_packed(
                            &mut Arc::make_mut(&mut rdp.tmem)[..],
                            &cmds[base..base + TMEM_PACKED_WORDS],
                        );
                        rdp.scratch.invalidate_tmem();
                    }
                    i += need;
                }
                PKT_FB_TO_TMEM => {
                    if i + FB_TO_TMEM_WORDS > total_words {
                        res = Err(());
                        break;
                    }
                    if !z_only || load_tmem {
                        let tile = ((hdr >> 56) & 7) as usize;
                        let saved_ti = rdp.tex_image;
                        let saved_tile = rdp.tiles[tile];
                        let tmem_off = ((cmds[i + 2] >> 16) & 0x7ff) as u64;
                        let tmem_stride = (cmds[i + 2] & 0xfff) as u64;
                        rdp.tex_image = cmds[i + 4];
                        rdp.tiles[tile] =
                            (2u64 << 51) | (((tmem_stride >> 2) & 511) << 41) | (((tmem_off >> 2) & 511) << 32);
                        let raw_cmd = cmds[i + 5];
                        let mode = if ((hdr >> 61) & 1) != 0 {
                            TmemMode::Block
                        } else {
                            TmemMode::Tile
                        };
                        let ok = tmem::load(rdp, ram, mode, (raw_cmd >> 32) as u32, raw_cmd as u32);
                        rdp.tiles[tile] = saved_tile;
                        rdp.tex_image = saved_ti;
                        if ok.is_err() {
                            res = Err(());
                            break;
                        }
                    }
                    i += FB_TO_TMEM_WORDS;
                }
                _ => {
                    res = Err(());
                    break;
                }
            }
        }
        rdp.scratch.span = Some(scratch);
        res
    }

    #[inline(always)]
    pub fn has_pending(&self) -> bool {
        self.pending_pos < self.pending_list.len() || self.pending_rdram.is_some()
    }

    pub fn cmds_ptr(&self) -> *const u8 {
        self.cmds.as_ptr().cast::<u8>()
    }

    pub fn cmds_byte_len(&self) -> usize {
        self.cmds.len() * 8
    }

    /// Called by host JS after copying staged `cmds` into `sab_cmds`.
    pub fn clear_staged_cmds(&mut self) {
        self.batch_bytes_sent += self.cmds.len() * 8;
        self.cmds.clear();
        self.want_push = false;
        self.need_init_fb = false;
        self.has_saved_tmem = false;
    }

    /// Called by host JS after GPU/worker sync completes, passing `(rdp, ram, dirty)` so
    /// capacity or guard-span overflows deterministically materialize into RDRAM with zero loss.
    pub(crate) fn finish_sync_with_host(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
    ) {
        if self.gpu_mode && self.active {
            // Capture any pending CPU-write invalidations on closed presentation targets BEFORE
            // a full color clear clears `gpu_written` on its range.
            self.scan_present_invalidated(dirty, ram);
            if self.batch_has_color_draw && self.batch_starts_full_clear && !self.cancelled_on_host {
                let rows = self.batch_max_row.clamp(1, self.batch_rows);
                let end = self.c_base.saturating_add((self.fb_w as usize) * (rows as usize) * 2);
                let prev_end = self
                    .gpu_present_targets
                    .iter()
                    .find(|s| s.valid && s.base == self.c_base)
                    .map_or(0, |s| s.end)
                    .max(
                        self.gpu_invalidated_bases[..self.gpu_invalidated_len]
                            .iter()
                            .find(|&&(b, _)| b == self.c_base as u32)
                            .map_or(0, |&(_, e)| e),
                    );
                if end >= prev_end {
                    dirty.clear_gpu_written_range(self.c_base, end);
                }
            }
        }
        let need_materialize = self.finish_sync_inner();
        if need_materialize {
            self.materialize_all_shadows(rdp, ram, dirty);
        } else if self.gpu_mode {
            self.refresh_present_hashes(ram);
        }
    }

    /// Called by non-GPU worker mode or tests after workers have merged strips back.
    pub fn finish_sync(&mut self) {
        let _ = self.finish_sync_inner();
    }

    /// Returns `true` if `gpu_shadow_log` exceeded its byte/entry cap or guard-span limit
    /// and must be deterministically materialized by the caller.
    fn finish_sync_inner(&mut self) -> bool {
        let mut need_materialize = false;
        if self.gpu_mode && self.active {
            self.gpu_batches_flushed = self.gpu_batches_flushed.wrapping_add(1);
            if !self.cancelled_on_host && !self.cmds.is_empty() {
                let row_bytes = (self.fb_w as usize) * 2;
                let y_off = (self.batch_y_lo as usize) * row_bytes;
                let rows = self.batch_max_row.clamp(1, self.batch_rows);
                let c_end = self.c_base.saturating_add(row_bytes * (rows as usize));
                let init_tmem = self.batch_init_tmem.take();
                // Copy into exact-sized Vec so `self.cmds` keeps its reusable capacity.
                let cmds_arc = Arc::new(self.cmds.clone());
                let byte_cost = cmds_arc.len() * 8 + if init_tmem.is_some() { 4096 } else { 0 };
                let has_color = self.batch_has_color_draw;
                let is_z_clear = self.batch_is_z_clear;
                let has_z_write = self.has_z && self.batch_has_z_write;
                let reads_z = self.has_z && self.batch_reads_z;
                if has_color {
                    self.record_gpu_fb(self.c_base, self.fb_w, rows, self.batch_starts_full_clear);
                }
                if has_color || is_z_clear || has_z_write || self.batch_has_fb_to_tmem {
                    let (z_base, z_guard_lo, z_end) = if is_z_clear {
                        (self.c_base, self.c_base + y_off, self.c_end)
                    } else if has_z_write || reads_z {
                        (self.z_base, self.z_base + y_off, self.z_end)
                    } else {
                        (0, 0, 0)
                    };
                    let full_color_clear = has_color && self.batch_starts_full_clear;
                    let full_z_clear = is_z_clear && self.batch_full_z_clear;
                    let fb_tmem_srcs = core::mem::take(&mut self.batch_fb_tmem_srcs);
                    let entry = GpuShadowEntry {
                        cmds: cmds_arc,
                        init_tmem,
                        c_base: self.c_base,
                        c_guard_lo: self.c_base + y_off,
                        c_end,
                        z_base,
                        z_guard_lo,
                        z_end,
                        has_color,
                        has_z_write,
                        reads_z,
                        is_z_clear,
                        full_color_clear,
                        full_z_clear,
                        has_fb_to_tmem: self.batch_has_fb_to_tmem,
                        preserve_prev_tmem: self.batch_preserve_prev_tmem,
                        z_needs_tmem: self.batch_z_needs_tmem,
                        z_needs_color_cov: self.batch_z_needs_color_cov,
                        color_materialized: !has_color,
                        z_materialized: !(is_z_clear || has_z_write),
                        fb_tmem_srcs,
                        byte_cost,
                    };
                    // Mark strictly overwritten older entries only when no unmaterialized R2T chain exists.
                    let any_fb_tmem = self.tmem_dirty_from_gpu
                        || !self.pending_fb_tmem.is_empty()
                        || entry.has_fb_to_tmem
                        || self.gpu_shadow_log.iter().any(|e| e.has_fb_to_tmem);
                    if !any_fb_tmem {
                        if full_color_clear {
                            for old in &mut self.gpu_shadow_log {
                                if old.has_color
                                    && !old.color_materialized
                                    && entry.c_guard_lo <= old.c_guard_lo
                                    && entry.c_end >= old.c_end
                                {
                                    old.color_materialized = true;
                                }
                            }
                        }
                        if full_z_clear {
                            let log_len = self.gpu_shadow_log.len();
                            for idx in 0..log_len {
                                let (old_active_z, old_lo, old_hi) = {
                                    let old = &self.gpu_shadow_log[idx];
                                    (
                                        (old.is_z_clear || old.has_z_write)
                                            && !old.z_materialized
                                            && entry.z_guard_lo <= old.z_guard_lo
                                            && entry.z_end >= old.z_end,
                                        old.z_guard_lo,
                                        old.z_end,
                                    )
                                };
                                if !old_active_z {
                                    continue;
                                }
                                let needed_by_mid_color =
                                    self.gpu_shadow_log[idx + 1..].iter().any(|mid| {
                                        mid.has_color
                                            && !mid.color_materialized
                                            && (mid.reads_z || mid.has_z_write)
                                            && ranges_overlap(mid.z_guard_lo, mid.z_end, old_lo, old_hi)
                                    });
                                if !needed_by_mid_color {
                                    self.gpu_shadow_log[idx].z_materialized = true;
                                }
                            }
                        }
                    }
                    self.gpu_shadow_bytes += byte_cost;
                    self.gpu_shadow_log.push(entry);
                    self.prune_shadow_log();
                }
            }
        }
        self.active = false;
        self.need_sync = false;
        self.sync_is_readback = false;
        self.want_push = false;
        self.need_init_fb = false;
        self.has_saved_tmem = false;
        self.batch_init_tmem = None;
        self.batch_has_color_draw = false;
        self.batch_has_z_write = false;
        self.batch_reads_z = false;
        self.batch_is_z_clear = false;
        self.batch_starts_full_clear = false;
        self.batch_full_z_clear = false;
        self.batch_has_fb_to_tmem = false;
        self.batch_preserve_prev_tmem = false;
        self.batch_z_needs_tmem = false;
        self.batch_z_needs_color_cov = false;
        self.batch_fb_tmem_srcs.clear();
        self.batch_max_row = 0;
        self.cancelled_on_host = false;
        self.c_base = 0;
        self.c_end = 0;
        self.z_base = 0;
        self.z_end = 0;
        self.has_z = false;
        self.fb_w = 0;
        self.batch_y_lo = 0;
        self.batch_rows = 0;
        self.queued_draws = 0;
        self.batch_bytes_sent = 0;
        self.cmds.clear();
        let fits = self.recompute_guard();
        if self.gpu_mode
            && !self.gpu_shadow_log.is_empty()
            && (!fits
                || self.gpu_shadow_bytes > MAX_SHADOW_BYTES
                || self.gpu_shadow_log.len() > MAX_SHADOW_ENTRIES)
        {
            need_materialize = true;
        }
        need_materialize
    }

    pub fn hidden_tmp_ptr_mut(&mut self, min_bytes: usize) -> *mut u8 {
        let len = min_bytes.max(1);
        if self.hidden_tmp.len() < len {
            self.hidden_tmp.resize(len, 3);
        }
        self.hidden_tmp.as_mut_ptr()
    }

    /// Fast zero-copy enqueue for trusted internal XBUS command lists (`&dmem[s..e]`) where
    /// `pending`/`pending_len` is already invariant-valid: avoids re-scanning all 21 `u64`s.
    pub(crate) fn stream_bytes_trusted(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        cmd_bytes: &[u8],
        pending: &mut [u64; 21],
        pending_len: &mut u8,
        from_rsp: bool,
        pc: u64,
    ) -> Result<(RunOutcome, QueueStep), ()> {
        if (cmd_bytes.len() & 7) != 0 {
            return Err(());
        }
        debug_assert!(!self.has_pending(), "cannot start new list while previous list is paused");
        debug_assert!(RdpState::valid_pending_cmd(pending, *pending_len));
        self.pending_from_rsp = from_rsp;
        self.pending_pc = pc;
        let mut out = Run::default();
        let mut pos = 0usize;
        let step = self.drain_slice_inner(rdp, ram, cmd_bytes, &mut pos, pending, pending_len, &mut out)?;
        if pos < cmd_bytes.len() {
            self.pending_list.clear();
            self.pending_list.extend_from_slice(&cmd_bytes[pos..]);
            self.pending_pos = 0;
        }
        Ok((out.finish(), step))
    }

    /// Fast zero-copy enqueue for trusted internal RDRAM FIFO lists (`ram[s..e]`): runs
    /// `drain_active_fast` directly against `&ram[s..e]` (zero copy!) and only copies the
    /// unconsumed tail into `pending_list` when a non-fast command or barrier is encountered.
    pub(crate) fn stream_rdram_trusted(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        s: usize,
        e: usize,
        pending: &mut [u64; 21],
        pending_len: &mut u8,
        from_rsp: bool,
        pc: u64,
    ) -> Result<(RunOutcome, QueueStep), ()> {
        let len = e.saturating_sub(s);
        if (len & 7) != 0 {
            return Err(());
        }
        debug_assert!(!self.has_pending(), "cannot start new list while previous list is paused");
        debug_assert!(RdpState::valid_pending_cmd(pending, *pending_len));
        self.pending_from_rsp = from_rsp;
        self.pending_pc = pc;
        let mut out = Run::default();
        let mut wpos = 0usize;
        if *pending_len == 0 && self.active && !self.want_push {
            let (words, _) = ram[s..e].as_chunks::<8>();
            self.drain_active_fast(rdp, ram, words, &mut wpos, &mut out)?;
            if wpos >= words.len() {
                return Ok((out.finish(), QueueStep::Done));
            }
        }
        let tail_start = s + (wpos << 3);
        let mut list = core::mem::take(&mut self.pending_list);
        list.clear();
        list.extend_from_slice(&ram[tail_start..e]);
        let mut pos = 0usize;
        let res = self.drain_slice_inner(rdp, ram, &list, &mut pos, pending, pending_len, &mut out);
        match res {
            Ok(QueueStep::Done) => {
                self.pending_list = list;
                self.pending_list.clear();
                self.pending_pos = 0;
                Ok((out.finish(), QueueStep::Done))
            }
            Ok(step) => {
                self.pending_list = list;
                self.pending_pos = pos;
                Ok((out.finish(), step))
            }
            Err(()) => {
                self.pending_list = list;
                self.pending_list.clear();
                self.pending_pos = 0;
                Err(())
            }
        }
    }

    /// Fast zero-copy enqueue for XBUS command lists (`&dmem[s..e]`): streams directly from
    /// `cmd_bytes` and ONLY copies the remaining tail into `self.pending_list` if a barrier
    /// or mid-list push interrupts processing.
    pub fn stream_bytes(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        cmd_bytes: &[u8],
        pending: &mut [u64; 21],
        pending_len: &mut u8,
        from_rsp: bool,
        pc: u64,
    ) -> Result<(RunOutcome, QueueStep), ()> {
        if cmd_bytes.len() % 8 != 0 || !RdpState::valid_pending_cmd(pending, *pending_len) {
            return Err(());
        }
        debug_assert!(!self.has_pending(), "cannot start new list while previous list is paused");
        self.pending_from_rsp = from_rsp;
        self.pending_pc = pc;
        let mut out = Run::default();
        let mut pos = 0usize;
        let step = self.drain_slice_inner(rdp, ram, cmd_bytes, &mut pos, pending, pending_len, &mut out)?;
        if pos < cmd_bytes.len() {
            self.pending_list.clear();
            self.pending_list.extend_from_slice(&cmd_bytes[pos..]);
            self.pending_pos = 0;
        }
        Ok((out.finish(), step))
    }

    /// Continue draining `self.pending_list[self.pending_pos..]` into `self.cmds` (or synchronously
    /// on Host when `!self.active` and not batchable).
    pub fn drain_pending(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        pending: &mut [u64; 21],
        pending_len: &mut u8,
    ) -> Result<(RunOutcome, QueueStep), ()> {
        let mut out = Run::default();
        let list = core::mem::take(&mut self.pending_list);
        let mut pos = self.pending_pos;
        let res = self.drain_slice_inner(rdp, ram, &list, &mut pos, pending, pending_len, &mut out);
        match res {
            Ok(QueueStep::Done) => {
                self.pending_list = list;
                self.pending_list.clear();
                self.pending_pos = 0;
                Ok((out.finish(), QueueStep::Done))
            }
            Ok(step) => {
                self.pending_list = list;
                self.pending_pos = pos;
                Ok((out.finish(), step))
            }
            Err(()) => {
                self.pending_list = list;
                self.pending_list.clear();
                self.pending_pos = 0;
                Err(())
            }
        }
    }

    /// True if the active batch has never been pushed to workers yet and is small enough
    /// to replay synchronously on Host instead of paying SAB copy + worker sync cost.
    /// Disabled in `gpu_mode` so GPU FBO state stays in sync with small clears/overlays.
    #[inline(always)]
    pub fn can_cancel_on_host(&self) -> bool {
        !self.gpu_mode && self.active && self.need_init_fb && self.queued_draws <= TINY_BATCH_MAX_DRAWS
    }

    /// Replay the entire unpushed active batch directly on Host `rdp` + `ram` and mark `dirty`
    /// ranges (used for tiny-batch cancel in worker mode and exact readback materialization in GPU mode).
    pub(crate) fn cancel_on_host_with_dirty(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
    ) -> Result<(), ()> {
        let was_gpu = self.gpu_mode;
        if was_gpu && self.active {
            self.gpu_readback_count = self.gpu_readback_count.wrapping_add(1);
            // Materialize all retained closed GPU shadows in exact chronological order BEFORE
            // replaying the active batch on Host (ensures prior Z clears, prior color passes,
            // and PKT_FB_TO_TMEM dependencies are exact in RDRAM before the active batch runs).
            // Use `preserve_gpu_fb_valid = true` so unrelated front buffers stay valid on GPU.
            if self.has_deferred_state() {
                self.materialize_all_shadows(rdp, ram, dirty);
            }
        }
        let mut out = Run::default();
        self.cancel_tiny_batch_on_host(rdp, ram, &mut out)?;
        for &(lo, hi) in out.finish().dirty_ranges() {
            if was_gpu {
                // `stepGpuFrame` already invalidated this cancelled target on the GPU; use
                // `mark_shadow_range` so subsequent GPU draws onto `c_base` are not falsely
                // invalidated as CPU writes by `poll_gpu_invalidated`.
                dirty.mark_shadow_range(lo, hi - lo);
            } else {
                dirty.mark_range(lo, hi - lo);
            }
        }
        if was_gpu {
            self.refresh_present_hashes(ram);
        }
        Ok(())
    }

    /// Replay a tiny unpushed batch (`need_init_fb == true && queued_draws <= TINY_BATCH_MAX_DRAWS`)
    /// directly on Host `rdp` + `ram` so tiny 2D/UI/shadow passes never pay SAB copy or worker sync cost.
    #[cold]
    #[inline(never)]
    fn cancel_tiny_batch_on_host(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        out: &mut Run,
    ) -> Result<(), ()> {
        // Preserve exact final Host register words (including unused top opcode bits 63..62,
        // which `self.cmds` clears for packet tagging and `RdpState::hash_into` hashes).
        let final_regs = write_state_regs_array(rdp);
        let preserve_prev = self.batch_preserve_prev_tmem;
        if !preserve_prev {
            if let Some(ref init_tm) = self.batch_init_tmem {
                rdp.tmem = Arc::clone(init_tm);
                rdp.scratch.invalidate_tmem();
                self.worker_tmem_valid = false;
            } else if self.has_saved_tmem {
                *std::sync::Arc::make_mut(&mut rdp.tmem) = *self.saved_tmem;
                rdp.scratch.invalidate_tmem();
                self.worker_tmem_valid = false;
            }
        }
        let mut scratch = rdp
            .scratch
            .span
            .take()
            .unwrap_or_else(|| Box::new(SpanScratch::new()));
        let mut dummy_out = Run::default();
        let total_words = self.cmds.len();
        let mut i = 0usize;
        let mut res = Ok(());
        while i < total_words {
            let hdr = self.cmds[i];
            let tag = hdr >> 62;
            match tag {
                PKT_RAW => {
                    let op = ((hdr >> 56) & 0x3f) as u8;
                    let Some(need) = command_words(op) else {
                        res = Err(());
                        break;
                    };
                    if i + need > total_words {
                        res = Err(());
                        break;
                    }
                    if rdp.execute(ram, &self.cmds[i..i + need], &mut dummy_out, &mut scratch).is_err() {
                        res = Err(());
                        break;
                    }
                    i += need;
                }
                PKT_TMEM_PATCH => {
                    let tile = ((hdr >> 56) & 7) as usize;
                    let start = ((hdr >> 16) & 0xfff) as usize;
                    let count = (hdr & 0xfff) as usize;
                    let data_words = count.div_ceil(4);
                    if i + 2 + data_words > total_words || start + count > 2048 {
                        res = Err(());
                        break;
                    }
                    let sz = self.cmds[i + 1];
                    if rdp.tile_sizes[tile] != sz {
                        rdp.tile_sizes[tile] = sz;
                        rdp.scratch.invalidate_tile(tile);
                    }
                    let tm = std::sync::Arc::make_mut(&mut rdp.tmem);
                    if start + count > 0x400 {
                        rdp.scratch.invalidate_tmem();
                    }
                    // @ref LLP 0001#d5
                    // @ref LLP 0004#d2
                    unpack_tmem_packed(
                        &mut tm[start..start + count],
                        &self.cmds[i + 2..i + 2 + data_words],
                    );
                    self.worker_tmem_valid = false;
                    i += 2 + data_words;
                }
                PKT_INIT_STATE => {
                    let include_tmem = (hdr & 1) != 0;
                    let need = 1 + INIT_REG_WORDS + if include_tmem { TMEM_PACKED_WORDS } else { 0 };
                    if i + need > total_words {
                        res = Err(());
                        break;
                    }
                    read_state_regs(rdp, &self.cmds[i + 1..i + 1 + INIT_REG_WORDS]);
                    if include_tmem {
                        if !preserve_prev {
                            let base = i + 1 + INIT_REG_WORDS;
                            unpack_tmem_packed(
                                &mut std::sync::Arc::make_mut(&mut rdp.tmem)[..],
                                &self.cmds[base..base + TMEM_PACKED_WORDS],
                            );
                            rdp.scratch.invalidate_tmem();
                        }
                        // Workers never saw this INIT_STATE, so keep worker_tmem_valid = false!
                        self.worker_tmem_valid = false;
                    }
                    i += need;
                }
                PKT_FB_TO_TMEM => {
                    if i + FB_TO_TMEM_WORDS > total_words {
                        res = Err(());
                        break;
                    }
                    let tile = ((hdr >> 56) & 7) as usize;
                    let saved_ti = rdp.tex_image;
                    let saved_tile = rdp.tiles[tile];
                    let tmem_off = ((self.cmds[i + 2] >> 16) & 0x7ff) as u64;
                    let tmem_stride = (self.cmds[i + 2] & 0xfff) as u64;
                    rdp.tex_image = self.cmds[i + 4];
                    rdp.tiles[tile] = (2u64 << 51)
                        | (((tmem_stride >> 2) & 511) << 41)
                        | (((tmem_off >> 2) & 511) << 32);
                    let raw_cmd = self.cmds[i + 5];
                    let mode = if ((hdr >> 61) & 1) != 0 {
                        TmemMode::Block
                    } else {
                        TmemMode::Tile
                    };
                    let ok = tmem::load(rdp, ram, mode, (raw_cmd >> 32) as u32, raw_cmd as u32);
                    rdp.tiles[tile] = saved_tile;
                    rdp.tex_image = saved_ti;
                    if ok.is_err() {
                        res = Err(());
                        break;
                    }
                    self.worker_tmem_valid = false;
                    i += FB_TO_TMEM_WORDS;
                }
                _ => {
                    res = Err(());
                    break;
                }
            }
        }
        rdp.scratch.span = Some(scratch);
        read_state_regs(rdp, &final_regs);
        res?;
        // Propagate Host dirty ranges from the replayed draws (cmds already counted on enqueue).
        for &(lo, hi) in dummy_out.finish().dirty_ranges() {
            out.dirty.mark(lo, hi - lo);
        }
        if self.gpu_mode {
            self.evict_gpu_fb(self.c_base);
            self.cancelled_on_host = true;
            // Active batch just executed on Host: `rdp.tmem` is now canonical!
            self.tmem_dirty_from_gpu = false;
            self.worker_tmem_valid = false;
        }
        self.finish_sync();
        Ok(())
    }

    /// Execute an active-batch TMEM upload (`0x30` LoadTLUT, `0x33` LoadBlock, `0x34` LoadTile).
    /// Returns `Ok(true)` if consumed, `Ok(false)` if R2T hazard or batch full (caller must sync).
    #[inline(never)]
    fn drain_active_tmem_upload(
        &mut self,
        rdp: &mut RdpState,
        ram: &[u8],
        op: u8,
        w0: u32,
        w1: u32,
        out: &mut Run,
    ) -> Result<bool, ()> {
        if self.gpu_mode {
            if self.batch_bytes_sent + (self.cmds.len() + FB_TO_TMEM_WORDS) * 8 <= MAX_BATCH_CMD_BYTES {
                if let Some(pkt) = self.try_build_fb_to_tmem(rdp, op, w0, w1, true) {
                    let vram_addr = (rdp.tex_image as u32 & 0x00ff_ffff) as usize;
                    if let Some(src_fb) = self.find_gpu_fb(vram_addr, true) {
                        if !self.batch_fb_tmem_srcs.contains(&(src_fb.base, src_fb.end)) {
                            self.batch_fb_tmem_srcs.push((src_fb.base, src_fb.end));
                        }
                    }
                    self.cmds.extend_from_slice(&pkt);
                    self.batch_has_fb_to_tmem = true;
                    self.tmem_dirty_from_gpu = true;
                    out.cmds += 1;
                    return Ok(true);
                }
            }
        }
        match tmem_load_rdram_range(rdp, op, w0, w1, ram.len()) {
            None => {
                self.sync_is_readback = true;
                return Ok(false);
            }
            Some((lo, hi)) if self.overlaps_active(lo, hi.saturating_sub(lo)) => {
                self.sync_is_readback = true;
                return Ok(false);
            }
            Some((lo, hi)) if self.overlaps_shadow(lo, hi.saturating_sub(lo)) => {
                // Break out of read-only `drain_active_fast` so `process_one_cmd` (which holds
                // `&mut ram`) can materialize the closed shadow inline WITHOUT cancelling this batch!
                return Ok(false);
            }
            _ => {}
        }
        if self.batch_bytes_sent + (self.cmds.len() + 4 + TMEM_PACKED_WORDS) * 8 > MAX_BATCH_CMD_BYTES {
            return Ok(false);
        }
        let mode = match op {
            0x30 => TmemMode::Tlut,
            0x33 => TmemMode::Block,
            _ => TmemMode::Tile,
        };
        if (self.need_init_fb || self.gpu_mode) && !self.has_saved_tmem {
            *self.saved_tmem = *rdp.tmem;
            self.has_saved_tmem = true;
        }
        let (mut first4, mut last4) = tmem::load_range(rdp, ram, mode, w0, w1)?;
        out.cmds += 1;
        let tile = ((w1 >> 24) & 7) as usize;
        let (tm4, _) = rdp.tmem.as_chunks::<4>();
        let (wtm4, _) = self.worker_tmem.as_chunks_mut::<4>();
        if !self.tmem_dirty_from_gpu {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use core::arch::wasm32::*;
                while first4 + 2 <= last4 {
                    let eq = unsafe {
                        let a = v128_load(tm4.as_ptr().add(first4).cast::<v128>());
                        let b = v128_load(wtm4.as_ptr().add(first4).cast::<v128>());
                        !v128_any_true(v128_xor(a, b))
                    };
                    if !eq {
                        break;
                    }
                    first4 += 2;
                }
                while last4 >= first4 + 2 {
                    let eq = unsafe {
                        let a = v128_load(tm4.as_ptr().add(last4 - 2).cast::<v128>());
                        let b = v128_load(wtm4.as_ptr().add(last4 - 2).cast::<v128>());
                        !v128_any_true(v128_xor(a, b))
                    };
                    if !eq {
                        break;
                    }
                    last4 -= 2;
                }
            }
            while first4 < last4 && tm4[first4] == wtm4[first4] {
                first4 += 1;
            }
            while last4 > first4 && tm4[last4 - 1] == wtm4[last4 - 1] {
                last4 -= 1;
            }
        }
        let new_sz = rdp.tile_sizes[tile];
        if first4 < last4 || new_sz != self.worker_tile_sizes[tile] {
            self.worker_tile_sizes[tile] = new_sz;
            let mut split_gap = None;
            if !self.tmem_dirty_from_gpu && first4 < 256 && last4 > 256 {
                let mut lo_end = 256usize;
                while lo_end > first4 && tm4[lo_end - 1] == wtm4[lo_end - 1] {
                    lo_end -= 1;
                }
                let mut hi_start = 256usize;
                while hi_start < last4 && tm4[hi_start] == wtm4[hi_start] {
                    hi_start += 1;
                }
                if hi_start.saturating_sub(lo_end) >= 8 {
                    split_gap = Some((lo_end, hi_start));
                }
            }
            if let Some((lo_end, hi_start)) = split_gap {
                wtm4[first4..lo_end].copy_from_slice(&tm4[first4..lo_end]);
                wtm4[hi_start..last4].copy_from_slice(&tm4[hi_start..last4]);
                let lo_words = lo_end - first4;
                let hi_words = last4 - hi_start;
                self.cmds.reserve(4 + lo_words + hi_words);
                self.cmds.push(
                    (PKT_TMEM_PATCH << 62)
                        | ((tile as u64) << 56)
                        | (((first4 * 4) as u64) << 16)
                        | ((lo_words * 4) as u64),
                );
                self.cmds.push(new_sz);
                push_tmem_packed(&mut self.cmds, &tm4[first4..lo_end]);
                self.cmds.push(
                    (PKT_TMEM_PATCH << 62)
                        | ((tile as u64) << 56)
                        | (((hi_start * 4) as u64) << 16)
                        | ((hi_words * 4) as u64),
                );
                self.cmds.push(new_sz);
                push_tmem_packed(&mut self.cmds, &tm4[hi_start..last4]);
            } else {
                if first4 < last4 {
                    wtm4[first4..last4].copy_from_slice(&tm4[first4..last4]);
                }
                let first = first4 * 4;
                let count = (last4 - first4) * 4;
                let hdr = (PKT_TMEM_PATCH << 62)
                    | ((tile as u64) << 56)
                    | ((first as u64) << 16)
                    | (count as u64);
                self.cmds.reserve(2 + (last4 - first4));
                self.cmds.push(hdr);
                self.cmds.push(new_sz);
                push_tmem_packed(&mut self.cmds, &tm4[first4..last4]);
            }
            if !self.gpu_mode {
                let flush_at = if self.need_init_fb { FIRST_FLUSH_WORDS } else { CHUNK_FLUSH_WORDS };
                if self.queued_draws > TINY_BATCH_MAX_DRAWS && self.cmds.len() >= flush_at {
                    self.want_push = true;
                }
            }
        }
        Ok(true)
    }

    /// Zero-copy fast path for active batches with `have == 0`: handles NOPs, `Set_Tex_Image`,
    /// TMEM uploads, hot 1-word register ops, and full triangles (`0x08..=0x0f`) directly from
    /// `words[wpos..]` into `self.cmds` without staging through the 176-byte `buf` stack array.
    #[inline(never)]
    fn drain_active_fast(
        &mut self,
        rdp: &mut RdpState,
        ram: &[u8],
        words: &[[u8; 8]],
        wpos: &mut usize,
        out: &mut Run,
    ) -> Result<(), ()> {
        let total_w = words.len();
        let mut p = *wpos;
        let mut sc_ylo = (((rdp.scissor >> 32) as u32) & 0xfff) as i32;
        let mut sc_yhi = ((rdp.scissor as u32) & 0xfff) as i32;
        let mut uses_z = ((rdp.other_modes >> 52) & 3) < 2 && (rdp.other_modes & 0x30) != 0;
        let color_ok = rdp.color_image == self.color_image;
        while p < total_w && !self.want_push {
            // SAFETY: `p < total_w == words.len()`.
            let w0_64 = u64::from_be_bytes(unsafe { *words.get_unchecked(p) });
            let op = ((w0_64 >> 56) as u8) & 0x3f;
            match op {
                0x00 | 0x26 | 0x27 | 0x28 => {
                    out.cmds += 1;
                    p += 1;
                }
                0x3d => {
                    out.cmds += 1;
                    rdp.tex_image = w0_64;
                    p += 1;
                }
                0x08..=0x0f => {
                    let need = 4
                        + (((op & 1) as usize) << 1)
                        + (((op & 2) as usize) << 2)
                        + (((op & 4) as usize) << 1);
                    if p + need > total_w
                        || !color_ok
                        || self.batch_bytes_sent + (self.cmds.len() + need) * 8 > MAX_BATCH_CMD_BYTES
                    {
                        break;
                    }
                    let w0 = (w0_64 >> 32) as u32;
                    let w1 = w0_64 as u32;
                    let yh = sext14(w1);
                    let yl = sext14(w0);
                    let min_line = yh.max(sc_ylo) >> 2;
                    let max_line = (yl - 1).min(sc_yhi - 1) >> 2;
                    let empty = max_line < min_line;
                    let last_line = if empty { -1 } else { max_line.min(min_line + 1022) };
                    let fits_y = empty
                        || (min_line >= self.batch_y_lo as i32
                            && (last_line as u32) < self.batch_rows);
                    let fits_z = empty || !uses_z || (self.has_z && rdp.mask_image == self.mask_image);
                    if !fits_y || !fits_z {
                        break;
                    }
                    out.cmds += 1;
                    rdp.prims = rdp.prims.wrapping_add(1);
                    let old = self.cmds.len();
                    self.cmds.reserve(need);
                    // SAFETY: `self.cmds` has spare capacity for `need` (even: 4..=22) words
                    // and `p + need <= total_w`.
                    unsafe {
                        let dst = self.cmds.as_mut_ptr().add(old);
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            use core::arch::wasm32::*;
                            let src = words.as_ptr().add(p).cast::<u8>();
                            let dst_b = dst.cast::<u8>();
                            let v0 = v128_load(src.cast::<v128>());
                            let s0 = i8x16_shuffle::<
                                7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                            >(v0, v0);
                            let mask0 = u64x2(0x3FFF_FFFF_FFFF_FFFF, u64::MAX);
                            v128_store(dst_b.cast::<v128>(), v128_and(s0, mask0));
                            let mut off = 16usize;
                            let bytes = need * 8;
                            while off < bytes {
                                let v = v128_load(src.add(off).cast::<v128>());
                                let swapped = i8x16_shuffle::<
                                    7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                >(v, v);
                                v128_store(dst_b.add(off).cast::<v128>(), swapped);
                                off += 16;
                            }
                        }
                        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                        {
                            *dst = w0_64 & !(3u64 << 62);
                            let mut k = 1usize;
                            while k < need {
                                *dst.add(k) = u64::from_be_bytes(*words.get_unchecked(p + k));
                                k += 1;
                            }
                        }
                        self.cmds.set_len(old + need);
                    }
                    if !empty {
                        self.queued_draws += 1;
                        self.batch_has_color_draw = true;
                        if uses_z {
                            self.batch_reads_z = true;
                            if ((rdp.other_modes >> 5) & 1) != 0 {
                                self.batch_has_z_write = true;
                                if (rdp.other_modes & 0x1001) != 0 {
                                    self.batch_z_needs_tmem = true;
                                }
                                let z_cmp = (rdp.other_modes & 0x10) != 0;
                                let z_mode = (rdp.other_modes >> 10) & 3;
                                let im_rd = (rdp.other_modes & 0x40) != 0;
                                let aa_or_cta = (rdp.other_modes & 0x1008) != 0;
                                if z_cmp && z_mode <= 1 && im_rd && aa_or_cta {
                                    self.batch_z_needs_color_cov = true;
                                }
                            }
                        }
                        self.batch_max_row = self.batch_max_row.max((last_line as u32) + 1);
                        if !self.gpu_mode {
                            let flush_at = if self.need_init_fb {
                                FIRST_FLUSH_WORDS
                            } else {
                                CHUNK_FLUSH_WORDS
                            };
                            if self.queued_draws > TINY_BATCH_MAX_DRAWS
                                && self.cmds.len() >= flush_at
                            {
                                self.want_push = true;
                            }
                        }
                    }
                    p += need;
                }
                0x30 | 0x33 | 0x34 => {
                    let w0 = (w0_64 >> 32) as u32;
                    let w1 = w0_64 as u32;
                    if !self.drain_active_tmem_upload(rdp, ram, op, w0, w1, out)? {
                        break;
                    }
                    p += 1;
                }
                0x2d | 0x2e | 0x2f | 0x32 | 0x35 | 0x37 | 0x38 | 0x39 | 0x3a | 0x3b | 0x3c => {
                    if self.batch_bytes_sent + (self.cmds.len() + 1) * 8 > MAX_BATCH_CMD_BYTES {
                        break;
                    }
                    out.cmds += 1;
                    let mut changed = apply_reg_word(rdp, op, w0_64);
                    if op == 0x2d && changed {
                        sc_ylo = (((w0_64 >> 32) as u32) & 0xfff) as i32;
                        sc_yhi = ((w0_64 as u32) & 0xfff) as i32;
                    } else if op == 0x2f && changed {
                        uses_z = ((w0_64 >> 52) & 3) < 2 && (w0_64 & 0x30) != 0;
                    } else if op == 0x32 {
                        let tile = (((w0_64 as u32) >> 24) & 7) as usize;
                        let sz = rdp.tile_sizes[tile];
                        changed = self.worker_tile_sizes[tile] != sz;
                        self.worker_tile_sizes[tile] = sz;
                    }
                    if changed {
                        self.cmds.push(w0_64 & !(3u64 << 62));
                    }
                    p += 1;
                }
                _ => break,
            }
        }
        *wpos = p;
        Ok(())
    }

    fn drain_slice_inner(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        src: &[u8],
        pos: &mut usize,
        pending: &mut [u64; 21],
        pending_len: &mut u8,
        out: &mut Run,
    ) -> Result<QueueStep, ()> {
        let mut have = *pending_len as usize;
        let mut has_pending = have > 0;
        let (words, _) = src.as_chunks::<8>();
        let total_w = words.len();
        let mut wpos = *pos >> 3;
        if !has_pending && self.active && !self.want_push {
            self.drain_active_fast(rdp, ram, words, &mut wpos, out)?;
            if wpos >= total_w {
                *pos = wpos << 3;
                return Ok(QueueStep::Done);
            }
        }
        let mut buf = [0u64; MAX_CMD_WORDS];
        if has_pending {
            buf[..have].copy_from_slice(&pending[..have]);
        }
        loop {
            if have == 0 && self.active && !self.want_push {
                self.drain_active_fast(rdp, ram, words, &mut wpos, out)?;
            }
            if self.want_push && wpos < total_w {
                // Mid-list wakeup so workers start rasterizing while Host continues parsing.
                *pos = wpos << 3;
                if has_pending {
                    pending[..*pending_len as usize].fill(0);
                    *pending_len = 0;
                }
                return Ok(QueueStep::PushChunk);
            }
            let cmd_start_wpos = wpos;
            let cmd_start_have = have;
            if have == 0 {
                if wpos >= total_w {
                    break;
                }
                buf[0] = u64::from_be_bytes(words[wpos]);
                wpos += 1;
                have = 1;
            }
            let op = (buf[0] >> 56) as u8 & 0x3f;
            let need = command_words(op).ok_or(())?;
            if have < need {
                let rem_words = need - have;
                if wpos + rem_words <= total_w {
                    let mut j = have;
                    for &wb in &words[wpos..wpos + rem_words] {
                        buf[j] = u64::from_be_bytes(wb);
                        j += 1;
                    }
                    wpos += rem_words;
                } else {
                    while wpos < total_w {
                        buf[have] = u64::from_be_bytes(words[wpos]);
                        wpos += 1;
                        have += 1;
                    }
                    *pos = wpos << 3;
                    if (*pending_len as usize) > have {
                        pending[have..*pending_len as usize].fill(0);
                    }
                    pending[..have].copy_from_slice(&buf[..have]);
                    *pending_len = have as u8;
                    return Ok(QueueStep::Done);
                }
            }
            if !self.process_one_cmd(rdp, ram, op, &buf[..need], out)? {
                // Hit a sync barrier! If this batch hasn't been pushed to workers yet AND is tiny
                // (worker mode only), replay it directly on Host in-place and immediately re-process!
                if !self.gpu_mode
                    && self.active
                    && self.need_init_fb
                    && self.queued_draws <= TINY_BATCH_MAX_DRAWS
                {
                    self.cancel_tiny_batch_on_host(rdp, ram, out)?;
                    let ok = self.process_one_cmd(rdp, ram, op, &buf[..need], out)?;
                    debug_assert!(ok, "command after host cancel must not need sync");
                    if has_pending {
                        pending[..*pending_len as usize].fill(0);
                        *pending_len = 0;
                        has_pending = false;
                    }
                    have = 0;
                    continue;
                }
                // Real sync barrier: rewind `pos` & `pending` to right before this command.
                *pos = cmd_start_wpos << 3;
                if cmd_start_have > 0 {
                    pending[..cmd_start_have].copy_from_slice(&buf[..cmd_start_have]);
                    if (*pending_len as usize) > cmd_start_have {
                        pending[cmd_start_have..*pending_len as usize].fill(0);
                    }
                    *pending_len = cmd_start_have as u8;
                } else if has_pending {
                    pending[..*pending_len as usize].fill(0);
                    *pending_len = 0;
                }
                self.need_sync = true;
                return Ok(QueueStep::NeedSync);
            }
            // Clear partial-command buffer once consumed.
            if has_pending {
                pending[..*pending_len as usize].fill(0);
                *pending_len = 0;
                has_pending = false;
            }
            have = 0;
        }
        *pos = wpos << 3;
        if has_pending {
            pending[..*pending_len as usize].fill(0);
            *pending_len = 0;
        }
        Ok(QueueStep::Done)
    }

    /// Execute one command synchronously on Host, taking `SpanScratch` lazily.
    #[inline(never)]
    fn exec_sync_on_host(
        rdp: &mut RdpState,
        ram: &mut [u8],
        cmd: &[u64],
        out: &mut Run,
    ) -> Result<(), ()> {
        let mut scratch = rdp
            .scratch
            .span
            .take()
            .unwrap_or_else(|| Box::new(SpanScratch::new()));
        let res = rdp.execute(ram, cmd, out, &mut scratch);
        rdp.scratch.span = Some(scratch);
        res
    }

    /// Process one decoded command. Returns `Ok(true)` if consumed, `Ok(false)` if a sync barrier
    /// is required BEFORE this command can run (only possible when `self.active == true`).
    fn process_one_cmd(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        op: u8,
        cmd: &[u64],
        out: &mut Run,
    ) -> Result<bool, ()> {
        let w0 = (cmd[0] >> 32) as u32;
        let w1 = cmd[0] as u32;
        match op {
            0x00 | 0x26 | 0x27 | 0x28 => {
                out.cmds += 1;
                Ok(true)
            }
            0x29 => {
                // SYNC_FULL: must sync active worker batch BEFORE raising MI_DP.
                if self.active {
                    return Ok(false);
                }
                out.cmds += 1;
                out.sync_full = true;
                Ok(true)
            }
            // Pure register-setting commands (never touch FB/ZB/TMEM).
            // Skip queueing `0x3d` (Set_Tex_Image — workers/GPU never execute TMEM loads) and
            // skip queueing unchanged register writes (workers/GPU already mirror Host state
            // since `PKT_INIT_STATE`).
            0x3d => {
                out.cmds += 1;
                rdp.tex_image = cmd[0];
                Ok(true)
            }
            0x2a | 0x2b | 0x2c | 0x2d | 0x2e | 0x2f | 0x32 | 0x35 | 0x37 | 0x38 | 0x39 | 0x3a | 0x3b
            | 0x3c => {
                if self.active && self.batch_bytes_sent + (self.cmds.len() + 1) * 8 > MAX_BATCH_CMD_BYTES {
                    return Ok(false);
                }
                out.cmds += 1;
                let mut changed = apply_reg_word(rdp, op, cmd[0]);
                if op == 0x32 && self.active {
                    let tile = ((w1 >> 24) & 7) as usize;
                    let sz = rdp.tile_sizes[tile];
                    changed = self.worker_tile_sizes[tile] != sz;
                    self.worker_tile_sizes[tile] = sz;
                }
                if self.active && changed {
                    self.cmds.push(cmd[0] & !(3u64 << 62));
                }
                Ok(true)
            }
            0x3e => {
                // Set_Mask_Image
                let new_mask = w1 & 0x00ff_ffff;
                if self.active && self.has_z && new_mask != self.mask_image {
                    return Ok(false);
                }
                if self.active && self.batch_bytes_sent + (self.cmds.len() + 1) * 8 > MAX_BATCH_CMD_BYTES {
                    return Ok(false);
                }
                out.cmds += 1;
                let changed = rdp.mask_image != new_mask;
                if changed {
                    rdp.mask_image = new_mask;
                    rdp.scratch.invalidate_ctx();
                }
                if self.active && changed {
                    self.cmds.push(cmd[0] & !(3u64 << 62));
                }
                Ok(true)
            }
            0x3f => {
                // Set_Color_Image
                if self.active && cmd[0] != self.color_image {
                    return Ok(false);
                }
                if self.active && self.batch_bytes_sent + (self.cmds.len() + 1) * 8 > MAX_BATCH_CMD_BYTES {
                    return Ok(false);
                }
                out.cmds += 1;
                let changed = rdp.color_image != cmd[0];
                if changed {
                    rdp.color_image = cmd[0];
                    rdp.scratch.invalidate_ctx();
                }
                if self.active && changed {
                    self.cmds.push(cmd[0] & !(3u64 << 62));
                }
                Ok(true)
            }
            0x30 | 0x33 | 0x34 => {
                // TMEM load (Load_TLUT, Load_Block, Load_Tile):
                if self.active {
                    if self.gpu_mode {
                        if let Some((lo, hi)) = tmem_load_rdram_range(rdp, op, w0, w1, ram.len()) {
                            let len = hi.saturating_sub(lo);
                            if !self.overlaps_active(lo, len) && self.overlaps_shadow(lo, len) {
                                // Only materialize if try_build_fb_to_tmem won't handle it on GPU.
                                let ti0 = (rdp.tex_image >> 32) as u32;
                                let is_rgba5551_tex =
                                    ((ti0 >> 21) & 7) == 0 && ((ti0 >> 19) & 3) == 2 && (op == 0x33 || op == 0x34);
                                if !is_rgba5551_tex {
                                    if self.tmem_dirty_from_gpu {
                                        return Ok(false);
                                    }
                                    self.materialize_all_shadows_into_run(rdp, ram, out);
                                }
                            }
                        }
                    }
                    let ok = self.drain_active_tmem_upload(rdp, ram, op, w0, w1, out)?;
                    if !ok && self.gpu_mode && !self.sync_is_readback && !self.gpu_shadow_log.is_empty() {
                        if let Some((lo, hi)) = tmem_load_rdram_range(rdp, op, w0, w1, ram.len()) {
                            let len = hi.saturating_sub(lo);
                            if !self.overlaps_active(lo, len) && self.overlaps_shadow(lo, len) {
                                if self.tmem_dirty_from_gpu {
                                    return Ok(false);
                                }
                                self.materialize_all_shadows_into_run(rdp, ram, out);
                                return self.drain_active_tmem_upload(rdp, ram, op, w0, w1, out);
                            }
                        }
                    }
                    Ok(ok)
                } else {
                    let ci0 = (rdp.color_image >> 32) as u32;
                    let ci_batchable =
                        ((ci0 >> 19) & 3) == 2 && ((ci0 >> 21) & 7) == 0 && ((ci0 & 1023) + 1) >= 256;
                    if self.gpu_mode && ci_batchable {
                        if let Some(pkt) = self.try_build_fb_to_tmem(rdp, op, w0, w1, false) {
                            // If a prior inactive CPU TMEM load invalidated `worker_tmem_valid`
                            // before TMEM diverged, prepend full host TMEM so neither the GPU nor
                            // shadow replay loses that CPU load when `preserve_prev_tmem` omits
                            // `PKT_INIT_STATE(include_tmem=1)`.
                            if !self.worker_tmem_valid && !self.tmem_dirty_from_gpu {
                                let tile = ((w1 >> 24) & 7) as usize;
                                let (tm4, _) = rdp.tmem.as_chunks::<4>();
                                let hdr = (PKT_TMEM_PATCH << 62)
                                    | ((tile as u64) << 56)
                                    | 2048u64;
                                self.pending_fb_tmem.push(hdr);
                                self.pending_fb_tmem.push(rdp.tile_sizes[tile]);
                                push_tmem_packed(&mut self.pending_fb_tmem, tm4);
                            }
                            let vram_addr = (rdp.tex_image as u32 & 0x00ff_ffff) as usize;
                            if let Some(src_fb) = self.find_gpu_fb(vram_addr, false) {
                                if !self.pending_fb_tmem_srcs.contains(&(src_fb.base, src_fb.end)) {
                                    self.pending_fb_tmem_srcs.push((src_fb.base, src_fb.end));
                                }
                            }
                            self.pending_fb_tmem.extend_from_slice(&pkt);
                            self.tmem_dirty_from_gpu = true;
                            let _ = self.recompute_guard();
                            out.cmds += 1;
                            return Ok(true);
                        }
                    }
                    if self.gpu_mode && self.has_deferred_state() {
                        match tmem_load_rdram_range(rdp, op, w0, w1, ram.len()) {
                            Some((lo, hi)) if self.overlaps_shadow(lo, hi.saturating_sub(lo)) => {
                                self.materialize_all_shadows_into_run(rdp, ram, out);
                            }
                            None => {
                                self.materialize_all_shadows_into_run(rdp, ram, out);
                            }
                            _ if self.tmem_dirty_from_gpu && !ci_batchable => {
                                self.materialize_all_shadows_into_run(rdp, ram, out);
                            }
                            _ => {}
                        }
                    }
                    let mode = match op {
                        0x30 => TmemMode::Tlut,
                        0x33 => TmemMode::Block,
                        _ => TmemMode::Tile,
                    };
                    if self.gpu_mode && ci_batchable && (self.tmem_dirty_from_gpu || !self.pending_fb_tmem.is_empty()) {
                        // Preserve chronological order when a CPU TMEM load follows a GPU FB->TMEM load.
                        let (first4, last4) = tmem::load_range(rdp, ram, mode, w0, w1)?;
                        out.cmds += 1;
                        let tile = ((w1 >> 24) & 7) as usize;
                        let new_sz = rdp.tile_sizes[tile];
                        let (tm4, _) = rdp.tmem.as_chunks::<4>();
                        let first = first4 * 4;
                        let count = (last4 - first4) * 4;
                        let hdr = (PKT_TMEM_PATCH << 62)
                            | ((tile as u64) << 56)
                            | ((first as u64) << 16)
                            | (count as u64);
                        self.pending_fb_tmem.push(hdr);
                        self.pending_fb_tmem.push(new_sz);
                        push_tmem_packed(&mut self.pending_fb_tmem, &tm4[first4..last4]);
                        return Ok(true);
                    }
                    if self.gpu_mode && self.tmem_dirty_from_gpu {
                        self.materialize_all_shadows_into_run(rdp, ram, out);
                    }
                    // Not active: execute locally on Host; mark worker TMEM stale so next INIT_STATE syncs it.
                    tmem::load(rdp, ram, mode, w0, w1)?;
                    out.cmds += 1;
                    self.worker_tmem_valid = false;
                    Ok(true)
                }
            }
            0x08..=0x0f | 0x24 | 0x25 | 0x36 => {
                self.process_draw_cmd(rdp, ram, op, cmd, out)
            }
            _ => Err(()),
        }
    }

    fn process_draw_cmd(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        op: u8,
        cmd: &[u64],
        out: &mut Run,
    ) -> Result<bool, ()> {
        let ci0 = (rdp.color_image >> 32) as u32;
        let ci1 = rdp.color_image as u32;
        let fmt_size = (ci0 >> 19) & 3;
        let fmt_bits = (ci0 >> 21) & 7;
        let is_rgba5551 = fmt_size == 2 && fmt_bits == 0;
        let c_base = (ci1 & 0x00ff_ffff) as usize;
        let z_base = (rdp.mask_image & 0x00ff_ffff) as usize;
        let fb_w = (ci0 & 1023) + 1;
        let fb_alias = c_base == z_base;
        let cycle = (rdp.other_modes >> 52) & 3;
        let uses_z = cycle < 2 && (rdp.other_modes & 0x30) != 0;

        // Compute clipped scanline range `min_line..=last_line`.
        let w0 = (cmd[0] >> 32) as u32;
        let w1 = cmd[0] as u32;
        let (yh, yl) = if op <= 0x0f {
            (sext14(w1), sext14(w0))
        } else {
            let mut yl = (w0 & 0xfff) as i32;
            if cycle >= 2 {
                yl |= 3;
            }
            ((w1 & 0xfff) as i32, yl)
        };
        let sc0 = (rdp.scissor >> 32) as u32;
        let sc1 = rdp.scissor as u32;
        let sc_ylo = (sc0 & 0xfff) as i32;
        let sc_yhi = (sc1 & 0xfff) as i32;
        let min_line = yh.max(sc_ylo) >> 2;
        let max_line = (yl - 1).min(sc_yhi - 1) >> 2;
        let empty = max_line < min_line;
        let last_line = if empty { -1 } else { max_line.min(min_line + 1022) };

        // Check invalid hardware draw combos (must error immediately just like raster::draw).
        let fb_fmt = match fmt_size {
            0 => pixel::FMT_I4,
            1 => pixel::FMT_I8,
            2 if fmt_bits != 0 => pixel::FMT_IA88,
            2 => FMT_RGBA5551,
            _ => pixel::FMT_RGBA8888,
        };
        if (cycle == 3 && fb_fmt == pixel::FMT_I4) || (cycle == 2 && fb_fmt == pixel::FMT_RGBA8888) {
            if self.active {
                self.sync_is_readback = true;
                return Ok(false);
            }
            if self.has_deferred_state() {
                self.materialize_all_shadows_into_run(rdp, ram, out);
            }
            Self::exec_sync_on_host(rdp, ram, cmd, out)?;
            return Ok(true);
        }

        if self.active {
            // Check whether this draw fits in the active batch.
            let fits_y = empty || (min_line >= self.batch_y_lo as i32 && (last_line as u32) < self.batch_rows);
            let fits_z = empty || !uses_z || (self.has_z && rdp.mask_image == self.mask_image);
            let fits_c = rdp.color_image == self.color_image;
            let fits_buf = self.batch_bytes_sent + (self.cmds.len() + cmd.len()) * 8 <= MAX_BATCH_CMD_BYTES;
            if fits_y && fits_z && fits_c && fits_buf {
                out.cmds += 1;
                rdp.prims = rdp.prims.wrapping_add(1);
                if !empty {
                    let old = self.cmds.len();
                    self.cmds.reserve(cmd.len());
                    unsafe {
                        let dst = self.cmds.as_mut_ptr().add(old);
                        *dst = cmd[0] & !(3u64 << 62);
                        if cmd.len() > 1 {
                            core::ptr::copy_nonoverlapping(cmd.as_ptr().add(1), dst.add(1), cmd.len() - 1);
                        }
                        self.cmds.set_len(old + cmd.len());
                    }
                    self.queued_draws += 1;
                    if self.gpu_mode {
                        let is_z_clear = op == 0x36
                            && cycle == 3
                            && (c_base == z_base || self.is_gpu_known_z(c_base));
                        if is_z_clear {
                            self.record_gpu_z_base(c_base);
                            self.evict_gpu_fb(c_base);
                            self.batch_is_z_clear = true;
                        } else {
                            self.batch_has_color_draw = true;
                            if uses_z {
                                self.batch_reads_z = true;
                                if ((rdp.other_modes >> 5) & 1) != 0 {
                                    self.batch_has_z_write = true;
                                    if (rdp.other_modes & 0x1001) != 0 {
                                        self.batch_z_needs_tmem = true;
                                    }
                                    let z_cmp = (rdp.other_modes & 0x10) != 0;
                                    let z_mode = (rdp.other_modes >> 10) & 3;
                                    let im_rd = (rdp.other_modes & 0x40) != 0;
                                    let aa_or_cta = (rdp.other_modes & 0x1008) != 0;
                                    if z_cmp && z_mode <= 1 && im_rd && aa_or_cta {
                                        self.batch_z_needs_color_cov = true;
                                    }
                                }
                            }
                            self.batch_max_row = self.batch_max_row.max((last_line as u32) + 1);
                        }
                    } else {
                        let flush_at = if self.need_init_fb { FIRST_FLUSH_WORDS } else { CHUNK_FLUSH_WORDS };
                        if self.queued_draws > TINY_BATCH_MAX_DRAWS && self.cmds.len() >= flush_at {
                            self.want_push = true;
                        }
                    }
                } else {
                    // Empty clipped draw: send it only to keep worker `s.prims` identical!
                    let old = self.cmds.len();
                    self.cmds.reserve(cmd.len());
                    unsafe {
                        let dst = self.cmds.as_mut_ptr().add(old);
                        *dst = cmd[0] & !(3u64 << 62);
                        if cmd.len() > 1 {
                            core::ptr::copy_nonoverlapping(cmd.as_ptr().add(1), dst.add(1), cmd.len() - 1);
                        }
                        self.cmds.set_len(old + cmd.len());
                    }
                }
                return Ok(true);
            }
            // Cannot fit in active batch -> sync first!
            return Ok(false);
        }

        // Not active: skip starting a batch for empty draws, 1-shot fill clears (`cycle == 3`)
        // in CPU-worker mode, or when suppressed for the current step (VI scanout / SI DMA landing).
        // In `gpu_mode`, `FillRect` clears on display-sized RGBA5551 targets DO open a GPU batch
        // so WebGL2 clears its FBO color/depth buffers without writing RDRAM.
        let sync_host_draw = |q: &mut Self, rdp: &mut RdpState, ram: &mut [u8], out: &mut Run| -> Result<bool, ()> {
            if !empty {
                if q.gpu_mode && q.has_deferred_state() {
                    let bpp_shift = match fmt_size {
                        0 => 0usize,
                        1 => 0usize,
                        2 => 1usize,
                        _ => 2usize,
                    };
                    let rows = ((last_line.max(0) as usize) + 1).min(1024);
                    let c_span = ((fb_w as usize) * rows) << bpp_shift;
                    let z_span = (fb_w as usize) * rows * 2;
                    if q.tmem_dirty_from_gpu
                        || !q.pending_fb_tmem.is_empty()
                        || q.overlaps_shadow(c_base, c_span.max(2))
                        || (uses_z && q.overlaps_shadow(z_base, z_span.max(2)))
                    {
                        q.materialize_all_shadows_into_run(rdp, ram, out);
                    }
                    q.invalidate_gpu_fb_range(c_base, c_span.max(2));
                }
            }
            Self::exec_sync_on_host(rdp, ram, cmd, out)?;
            Ok(true)
        };
        if empty || self.no_new_batch || (!self.gpu_mode && op == 0x36 && cycle == 3) {
            return sync_host_draw(self, rdp, ram, out);
        }

        // Check eligibility to open a new parallel / GPU batch.
        // In `gpu_mode`: require display-sized `fb_w >= 256` so tiny R2T targets stay on Host
        // software RDP; allow `fb_alias` (`c_base == z_base`) when `!uses_z` so Z-buffer
        // `FillRect` clears run on GPU too!
        let batchable = is_rgba5551
            && (!fb_alias || (self.gpu_mode && !uses_z))
            && (c_base & 1) == 0
            && (!uses_z || (z_base & 1) == 0)
            && (!self.gpu_mode || fb_w >= 256)
            && fb_w <= MAX_BATCH_WIDTH
            && last_line >= 0
            && (last_line as u32) < MAX_BATCH_ROWS;
        if !batchable {
            return sync_host_draw(self, rdp, ram, out);
        }

        let row_bytes = (fb_w as usize) * 2;
        let max_c_rows = (ram.len().saturating_sub(c_base) / row_bytes).min(MAX_BATCH_ROWS as usize);
        let req_rows = (last_line as usize) + 1;
        // In `gpu_mode`, keep exact scissor/drawn height without inflating to 240 rows:
        // tightly-packed compact double buffers (e.g. 292x217 spaced 216 rows apart, with heap
        // right after row 217) otherwise overlap adjacent buffers/heap and trigger false
        // readback storms on every frame.
        let sc_rows = if self.gpu_mode {
            (((sc_yhi + 3) >> 2) as usize).max(req_rows)
        } else {
            (((sc_yhi + 3) >> 2) as usize).max(req_rows).max(240)
        };

        // In CPU-worker mode, speculatively attach the configured Z-buffer even when the first
        // draw is `!uses_z` (e.g., sky/HUD pass before 3D terrain) so the whole frame stays in
        // ONE batch without a mid-frame `noZ -> Z` sync barrier.
        // In `gpu_mode`, sync barriers are virtually free (no worker thread join) and split-screen
        // games like GoldenEye 2P submit non-Z sky/border fills under full-screen scissor `[0,240)`
        // BEFORE setting P2's `[121,230)` scissor for Z-buffered walls. Attaching Z only on actual
        // `uses_z` draws ensures `batch_y_lo` captures P2's narrowed scissor instead of guarding
        // textures sitting below the offset Z-buffer (`0x1e1300`) and causing false readbacks!
        let attach_z = if self.gpu_mode {
            uses_z
        } else if uses_z {
            true
        } else {
            z_base >= MIN_SPECULATIVE_Z_ADDR
                && (z_base & 1) == 0
                && z_base != c_base
                && {
                    let max_z_rows = ram.len().saturating_sub(z_base) / row_bytes;
                    let dist = c_base.abs_diff(z_base) / row_bytes;
                    let combined = max_c_rows.min(max_z_rows).min(dist);
                    combined >= sc_rows.min(max_c_rows) && combined >= req_rows
                }
        };

        let max_safe_rows = if attach_z {
            let max_z_rows = ram.len().saturating_sub(z_base) / row_bytes;
            let dist = c_base.abs_diff(z_base) / row_bytes;
            max_c_rows.min(max_z_rows).min(dist)
        } else {
            max_c_rows
        };
        let batch_rows = sc_rows.min(max_safe_rows);
        if batch_rows < req_rows
            || batch_rows == 0
            || (fb_w as usize) * batch_rows > MAX_BATCH_PIXELS
        {
            return sync_host_draw(self, rdp, ram, out);
        }

        // Open new parallel batch!
        // In GPU mode, honor the active top scissor `sc_ylo` as `batch_y_lo` so split-screen
        // games that reuse a half-height Z-buffer with a negative row offset (e.g., GoldenEye 2P
        // P2 setting `mask_image = zbuf - 120 * 320 * 2` and `sc_ylo = 120`) only guard physical
        // RDRAM rows `[batch_y_lo .. batch_rows)` instead of triggering false readback hazards on
        // textures/display lists sitting below the real Z-buffer!
        let batch_y_lo = if self.gpu_mode && sc_ylo > 0 {
            ((sc_ylo >> 2).min(min_line)).max(0) as u32
        } else {
            0u32
        };
        let fb_bytes = row_bytes * batch_rows;
        self.active = true;
        self.need_init_fb = true;
        self.need_sync = false;
        self.sync_is_readback = false;
        self.want_push = false;
        self.has_saved_tmem = false;
        self.c_base = c_base;
        self.c_end = c_base + fb_bytes;
        self.has_z = attach_z;
        if attach_z {
            self.z_base = z_base;
            self.z_end = z_base + fb_bytes;
        } else {
            self.z_base = 0;
            self.z_end = 0;
        }
        self.fb_w = fb_w;
        self.batch_y_lo = batch_y_lo;
        self.batch_rows = batch_rows as u32;
        self.color_image = rdp.color_image;
        self.mask_image = rdp.mask_image;
        self.queued_draws = 0;
        self.batch_bytes_sent = 0;
        self.batch_init_tmem = None;
        self.batch_has_color_draw = false;
        self.batch_has_z_write = false;
        self.batch_reads_z = false;
        self.batch_is_z_clear = false;
        self.batch_starts_full_clear = false;
        self.batch_full_z_clear = false;
        self.batch_has_fb_to_tmem = false;
        self.batch_preserve_prev_tmem = false;
        self.batch_z_needs_tmem = false;
        self.batch_z_needs_color_cov = false;
        self.batch_fb_tmem_srcs.clear();
        self.batch_max_row = 0;
        self.cancelled_on_host = false;
        self.cmds.clear();
        if self.gpu_mode && attach_z && z_base != c_base {
            self.record_gpu_z_base(z_base);
        }
        // If existing closed shadows cannot share the 2 guard windows with this new batch, OR
        // this new batch overwrites an already-materialized R2T source framebuffer referenced by
        // a closed shadow entry, materialize shadows BEFORE opening the batch (zero silent loss!).
        let overwrites_closed_r2t_src = self.gpu_mode
            && self.overlaps_closed_fb_tmem_srcs(
                self.c_base + (self.batch_y_lo as usize) * row_bytes,
                fb_bytes.saturating_sub((self.batch_y_lo as usize) * row_bytes),
            );
        if (overwrites_closed_r2t_src || !self.recompute_guard()) && self.gpu_mode && self.has_deferred_state() {
            self.active = false;
            self.materialize_all_shadows_into_run(rdp, ram, out);
            self.active = true;
            let _ = self.recompute_guard();
        }

        // Emit PKT_INIT_STATE (captures `rdp.prims` BEFORE this draw increments it).
        // When prior `PKT_FB_TO_TMEM` diverged GPU/replay TMEM from host `rdp.tmem`, carry TMEM
        // forward from the previous shadow entry instead of clobbering it with stale host TMEM.
        let preserve_prev_tmem = self.gpu_mode && self.tmem_dirty_from_gpu;
        self.batch_preserve_prev_tmem = preserve_prev_tmem;
        let include_tmem = !self.worker_tmem_valid && !preserve_prev_tmem;
        self.cmds.push((PKT_INIT_STATE << 62) | u64::from(include_tmem));
        write_state_regs(rdp, &mut self.cmds);
        self.worker_tile_sizes = rdp.tile_sizes;
        if include_tmem {
            *self.worker_tmem = *rdp.tmem;
            let (tm4, _) = rdp.tmem.as_chunks::<4>();
            push_tmem_packed(&mut self.cmds, tm4);
            self.worker_tmem_valid = true;
        } else if self.gpu_mode && !preserve_prev_tmem {
            self.batch_init_tmem = Some(Arc::clone(&rdp.tmem));
        }
        let is_z_clear = self.gpu_mode
            && op == 0x36
            && cycle == 3
            && (c_base == z_base || self.is_gpu_known_z(c_base));
        if self.gpu_mode && !self.pending_fb_tmem.is_empty() {
            // Always flush pending FB-to-TMEM packets BEFORE this batch's draw executes
            // (even if this batch clears or overwrites the source framebuffer!).
            self.cmds.extend_from_slice(&self.pending_fb_tmem);
            self.pending_fb_tmem.clear();
            self.batch_fb_tmem_srcs.append(&mut self.pending_fb_tmem_srcs);
            self.batch_has_fb_to_tmem = true;
        }

        // Queue this draw command.
        out.cmds += 1;
        rdp.prims = rdp.prims.wrapping_add(1);
        self.cmds.push(cmd[0] & !(3u64 << 62));
        self.cmds.extend_from_slice(&cmd[1..]);
        self.queued_draws = 1;
        if self.gpu_mode {
            let full_rect_clear = op == 0x36
                && cycle == 3
                && (rdp.scissor & (1 << 25)) == 0
                && {
                    let sc_xlo = ((sc0 >> 12) & 0xfff) as i32;
                    let sc_xhi = ((sc1 >> 12) & 0xfff) as i32;
                    let xl_x = ((w0 >> 12) & 0xfff) as i32;
                    let xh_x = ((w1 >> 12) & 0xfff) as i32;
                    let x0 = xh_x.max(sc_xlo) >> 2;
                    let x1 = xl_x.min(sc_xhi) >> 2;
                    xh_x < sc_xhi
                        && xl_x >= sc_xlo
                        && xh_x <= xl_x
                        && x0 == 0
                        && (x1 as u32) + 1 >= fb_w
                        && min_line == 0
                        && ((last_line as usize) + 1) >= batch_rows
                };
            if is_z_clear {
                self.record_gpu_z_base(c_base);
                self.evict_gpu_fb(c_base);
                self.batch_is_z_clear = true;
                self.batch_full_z_clear = full_rect_clear;
            } else {
                self.batch_has_color_draw = true;
                if uses_z {
                    self.batch_reads_z = true;
                    if ((rdp.other_modes >> 5) & 1) != 0 {
                        self.batch_has_z_write = true;
                        if (rdp.other_modes & 0x1001) != 0 {
                            self.batch_z_needs_tmem = true;
                        }
                        let z_cmp = (rdp.other_modes & 0x10) != 0;
                        let z_mode = (rdp.other_modes >> 10) & 3;
                        let im_rd = (rdp.other_modes & 0x40) != 0;
                        let aa_or_cta = (rdp.other_modes & 0x1008) != 0;
                        if z_cmp && z_mode <= 1 && im_rd && aa_or_cta {
                            self.batch_z_needs_color_cov = true;
                        }
                    }
                }
                self.batch_starts_full_clear = full_rect_clear;
                self.batch_max_row = self.batch_max_row.max((last_line as u32) + 1);
            }
        }
        Ok(true)
    }

    /// Execute one full in-process sync step against a slice of `RdpWorker`s (used by Rust tests
    /// to verify bit-exact parity without JS/SharedArrayBuffer).
    #[cfg(test)]
    pub fn test_sync_with_workers(&mut self, rdp: &mut RdpState, ram: &mut [u8], workers: &mut [RdpWorker]) {
        if !self.active {
            return;
        }
        let fb_bytes = self.c_end - self.c_base;
        let fb_pixels = fb_bytes / 2;
        let row_bytes = (self.fb_w as usize) * 2;
        let strip_rows = STRIP_ROWS as usize;
        let num_strips = (self.batch_rows as usize).div_ceil(strip_rows);
        let n_workers = workers.len();

        // 1. Copy initial FB/ZB strips into each worker if needed.
        if self.need_init_fb {
            let mut hfb = vec![3u8; fb_pixels];
            rdp.hidden.copy_out(self.c_base >> 1, &mut hfb);
            let mut hzb = if self.has_z {
                let mut v = vec![3u8; fb_pixels];
                rdp.hidden.copy_out(self.z_base >> 1, &mut v);
                v
            } else {
                Vec::new()
            };
            for (wid, w) in workers.iter_mut().enumerate() {
                for s in (wid..num_strips).step_by(n_workers) {
                    let r0 = s * strip_rows;
                    let r1 = (r0 + strip_rows).min(self.batch_rows as usize);
                    let off_b = r0 * row_bytes;
                    let len_b = (r1 - r0) * row_bytes;
                    let off_p = r0 * (self.fb_w as usize);
                    let len_p = (r1 - r0) * (self.fb_w as usize);
                    w.ram[self.c_base + off_b..self.c_base + off_b + len_b]
                        .copy_from_slice(&ram[self.c_base + off_b..self.c_base + off_b + len_b]);
                    w.rdp.hidden.copy_in((self.c_base >> 1) + off_p, &hfb[off_p..off_p + len_p]);
                    if self.has_z {
                        w.ram[self.z_base + off_b..self.z_base + off_b + len_b]
                            .copy_from_slice(&ram[self.z_base + off_b..self.z_base + off_b + len_b]);
                        w.rdp.hidden.copy_in((self.z_base >> 1) + off_p, &hzb[off_p..off_p + len_p]);
                    }
                }
            }
            let _ = &mut hzb;
        }

        // 2. Push remaining commands to every worker and execute.
        let cmd_bytes_len = self.cmds.len() * 8;
        if cmd_bytes_len > 0 {
            let src = unsafe { core::slice::from_raw_parts(self.cmds.as_ptr().cast::<u8>(), cmd_bytes_len) };
            for w in workers.iter_mut() {
                let ptr = w.cmd_buf_ptr_mut(cmd_bytes_len);
                unsafe { core::slice::from_raw_parts_mut(ptr, cmd_bytes_len) }.copy_from_slice(src);
                w.exec_packets(cmd_bytes_len).expect("worker exec_packets failed");
            }
            self.clear_staged_cmds();
        }

        // 3. Merge dirty strips back to host RAM and hidden bits.
        for (wid, w) in workers.iter_mut().enumerate() {
            let dc = w.take_dirty_c_strips();
            let dz = w.take_dirty_z_strips();
            for s in (wid..num_strips).step_by(n_workers) {
                let bit = 1u64 << s.min(63);
                let r0 = s * strip_rows;
                let r1 = (r0 + strip_rows).min(self.batch_rows as usize);
                let off_b = r0 * row_bytes;
                let len_b = (r1 - r0) * row_bytes;
                let off_p = r0 * (self.fb_w as usize);
                let len_p = (r1 - r0) * (self.fb_w as usize);
                if dc & bit != 0 {
                    ram[self.c_base + off_b..self.c_base + off_b + len_b]
                        .copy_from_slice(&w.ram[self.c_base + off_b..self.c_base + off_b + len_b]);
                    w.store_hidden_to_buf((self.c_base >> 1) + off_p, len_p);
                    rdp.hidden.copy_in((self.c_base >> 1) + off_p, &w.hidden_buf[..len_p]);
                }
                if self.has_z && (dz & bit != 0) {
                    ram[self.z_base + off_b..self.z_base + off_b + len_b]
                        .copy_from_slice(&w.ram[self.z_base + off_b..self.z_base + off_b + len_b]);
                    w.store_hidden_to_buf((self.z_base >> 1) + off_p, len_p);
                    rdp.hidden.copy_in((self.z_base >> 1) + off_p, &w.hidden_buf[..len_p]);
                }
            }
        }
        self.finish_sync();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(w0: u32, w1: u32) -> u64 {
        (u64::from(w0) << 32) | u64::from(w1)
    }

    fn words_to_be_bytes(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_be_bytes()).collect()
    }

    /// Build a rich multi-mode display list: Z-clear, sky fill, TMEM load, 1-cycle & 2-cycle
    /// textured + Z-buffered + AA + dithered triangles, XLU overlay, scissor change, R2T load,
    /// and SYNC_FULL.
    fn rich_test_list(fb: u32, zb: u32, tex: u32, width: u32) -> Vec<u64> {
        let mut list = Vec::new();
        // Set_Scissor 0..width x 0..96
        list.push(cmd(0x2d00_0000, ((width * 4) << 12) | (96 * 4)));
        // Z-clear (aliased fill mode)
        list.push(cmd(0x3f10_0000 | (width - 1), zb));
        list.push(cmd(0x3e00_0000, zb));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3700_0000, 0xfffc_fffc));
        list.push(cmd(0x3600_0000 | (((width - 1) * 4) << 12) | (95 * 4), 0));
        // Switch to color FB + fill background
        list.push(cmd(0x3f10_0000 | (width - 1), fb));
        list.push(cmd(0x3700_0000, 0x0843_0843));
        list.push(cmd(0x3600_0000 | (((width - 1) * 4) << 12) | (95 * 4), 0));
        // Load a 16x16 RGBA5551 texture into TMEM
        list.push(cmd(0x3d10_0000 | 15, tex));
        // Set_Tile: fmt=0 (RGBA), size=2 (16b), line=4 (32 bytes), tmem=0, tile=0
        list.push(cmd(0x3510_1000, 0x0000_0000));
        // Load_Tile: 0,0 .. 15,15
        list.push(cmd(0x3400_0000, (15 << 14) | (15 << 2)));
        // 1-cycle Z-buffered AA opaque textured + shaded triangle (`texel0 * shade`)
        // cycle=0, persp=1, bilerp0=1, dither=bayer (0), z_cmp=1, z_upd=1, aa=1, img_rd=1, alpha_cvg=1
        list.push(cmd(0x2f08_0800, 0x0044_2078));
        // combine: (tex0 - 0) * shade + 0
        list.push(cmd(0x3c12_1824, 0xff33_ffff));
        // Shaded + Textured + Z triangle (op = 0x0f, 22 words) spanning y = 4..88 (across 11 strips!)
        let mut tri = [0u64; 22];
        tri[0] = cmd(0x0f80_0000 | (88 * 4), ((40 * 4) << 16) | (4 * 4));
        tri[1] = cmd(10 << 16, 0x0001_0000); // xl, dxldy
        tri[2] = cmd(10 << 16, 0x0001_8000); // xh, dxhdy
        tri[3] = cmd(10 << 16, 0x0000_4000); // xm, dxmdy
        // RGBA shade + slopes
        tri[4] = cmd(0x00f0_0020, 0x00c0_00ff);
        tri[5] = cmd(0x0000_0001, 0x0000_0000);
        tri[6] = cmd(0x0000_0000, 0x0000_0000);
        tri[7] = cmd(0x0000_0000, 0x0000_0000);
        tri[8] = cmd(0xffff_0001, 0x0001_0000);
        tri[9] = cmd(0x0000_0000, 0x0000_0000);
        tri[10] = cmd(0x0000_0000, 0x0000_0000);
        tri[11] = cmd(0x0000_0000, 0x0000_0000);
        // STW + slopes
        tri[12] = cmd(0x0000_0000, 0x7fff_0000);
        tri[13] = cmd(0x0020_0000, 0x0000_0000);
        tri[14] = cmd(0x0000_0000, 0x0000_0000);
        tri[15] = cmd(0x0000_0000, 0x0000_0000);
        tri[16] = cmd(0x0000_0020, 0x0000_0000);
        tri[17] = cmd(0x0000_0000, 0x0000_0000);
        tri[18] = cmd(0x0000_0000, 0x0000_0000);
        tri[19] = cmd(0x0000_0000, 0x0000_0000);
        // Z + slopes
        tri[20] = cmd(0x2000_0000, 0x0002_0000);
        tri[21] = cmd(0x0001_0000, 0x0001_0000);
        list.extend_from_slice(&tri);
        // Second overlapping XLU triangle (with noise dither to test `s.prims` parity!)
        list.push(cmd(0x2f08_08a0, 0x0050_4248));
        tri[0] = cmd(0x0f80_0000 | (80 * 4), ((36 * 4) << 16) | (12 * 4));
        tri[20] = cmd(0x1800_0000, 0x0001_0000);
        list.extend_from_slice(&tri);
        // Render-to-texture load from FB (forces R2T sync barrier!)
        list.push(cmd(0x3d10_0000 | (width - 1), fb));
        list.push(cmd(0x3400_0000, (15 << 14) | (15 << 2)));
        // Textured rectangle using the R2T texture
        list.push(cmd(0x2f00_0800, 0x0044_2008));
        list.push(cmd(0x2400_0000 | ((60 * 4) << 12) | (60 * 4), ((20 * 4) << 12) | (20 * 4)));
        list.push(cmd(0x0000_0000, 0x0400_0400));
        // SYNC_FULL
        list.push(cmd(0x2900_0000, 0));
        list
    }

    #[test]
    fn parallel_workers_bit_exact_with_single_thread() {
        const RAM_SIZE: usize = 0x10_0000;
        const FB: u32 = 0x02_0000;
        const ZB: u32 = 0x05_0000;
        const TEX: u32 = 0x01_0000;
        const WIDTH: u32 = 128;

        let mut init_ram = vec![0u8; RAM_SIZE];
        // Populate deterministic pseudo-random texture pattern in RDRAM.
        for i in 0..1024 {
            let v = ((i * 25173 + 13849) & 0xffff) as u16;
            init_ram[TEX as usize + i * 2] = (v >> 8) as u8;
            init_ram[TEX as usize + i * 2 + 1] = v as u8;
        }

        let words = rich_test_list(FB, ZB, TEX, WIDTH);
        let bytes = words_to_be_bytes(&words);

        // Reference single-threaded execution.
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        let ref_out = ref_rdp.run_list_slice(&mut ref_ram, &bytes).unwrap();
        assert!(ref_out.sync_full);

        // Parallel execution for W = 2, 3, 4 workers (including split command deliveries!).
        for n_workers in [2u32, 3, 4] {
            let mut host_rdp = RdpState::new();
            let mut host_ram = init_ram.clone();
            let mut queue = RdpHostQueue::new();
            queue.enabled = true;
            let mut workers: Vec<RdpWorker> = (0..n_workers)
                .map(|id| RdpWorker::new(RAM_SIZE, n_workers, id))
                .collect();
            let mut pending = [0u64; 21];
            let mut pending_len = 0u8;
            let mut sync_full = false;
            let mut total_cmds = 0u32;

            // Feed in small 24-byte chunks to also stress cross-delivery pending commands.
            for chunk in bytes.chunks(24) {
                let (mut out, mut step) = queue
                    .stream_bytes(&mut host_rdp, &mut host_ram, chunk, &mut pending, &mut pending_len, false, 0)
                    .unwrap();
                sync_full |= out.sync_full;
                total_cmds += out.cmds;
                while step != QueueStep::Done {
                    queue.test_sync_with_workers(&mut host_rdp, &mut host_ram, &mut workers);
                    let res = queue
                        .drain_pending(&mut host_rdp, &mut host_ram, &mut pending, &mut pending_len)
                        .unwrap();
                    out = res.0;
                    step = res.1;
                    sync_full |= out.sync_full;
                    total_cmds += out.cmds;
                }
            }
            if queue.active {
                queue.test_sync_with_workers(&mut host_rdp, &mut host_ram, &mut workers);
            }
            assert_eq!(pending_len, 0);
            assert!(sync_full, "W={n_workers} missed SYNC_FULL");
            assert_eq!(total_cmds, ref_out.cmds, "W={n_workers} cmd count mismatch");
            assert_eq!(host_rdp, ref_rdp, "W={n_workers} RdpState mismatch");
            assert_eq!(host_ram, ref_ram, "W={n_workers} RDRAM mismatch");
        }
    }

    #[test]
    fn fill_ram_u32_handles_simd_chunks_and_tail() {
        let mut w = RdpWorker::new(256, 2, 0);
        w.fill_ram_u32(4, 28, 0xDEAD_BEEF);
        assert_eq!(&w.ram[0..4], &[0, 0, 0, 0]);
        let pat = 0xDEAD_BEEFu32.to_ne_bytes();
        for c in w.ram[4..32].chunks_exact(4) {
            assert_eq!(c, pat);
        }
        assert_eq!(&w.ram[32..36], &[0, 0, 0, 0]);
    }

    #[test]
    fn gpu_mode_defers_display_batches_and_readback_replay_is_bit_exact() {
        const RAM_SIZE: usize = 0x20_0000;
        const FB: u32 = 0x04_0000;
        const ZB: u32 = 0x0C_0000;
        const TEX: u32 = 0x01_0000;
        const WIDTH: u32 = 320;

        let mut init_ram = vec![0u8; RAM_SIZE];
        for i in 0..1024 {
            let v = ((i * 25173 + 13849) & 0xffff) as u16;
            init_ram[TEX as usize + i * 2] = (v >> 8) as u8;
            init_ram[TEX as usize + i * 2 + 1] = v as u8;
        }
        let words = rich_test_list(FB, ZB, TEX, WIDTH);
        let bytes = words_to_be_bytes(&words);

        // Reference single-threaded execution.
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        let ref_out = ref_rdp.run_list_slice(&mut ref_ram, &bytes).unwrap();
        assert!(ref_out.sync_full);

        // GPU mode: verify display-sized batches (including FillRect clears) defer without
        // mid-list push, AND replaying every batch on Host via `cancel_on_host_with_dirty`
        // produces 100% bit-exact RDRAM + RdpState!
        let mut host_rdp = RdpState::new();
        let mut host_ram = init_ram.clone();
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE / 4096);
        let mut queue = RdpHostQueue::new();
        queue.enabled = true;
        queue.gpu_mode = true;
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        let (mut out, mut step) = queue
            .stream_bytes(&mut host_rdp, &mut host_ram, &bytes, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        let mut sync_full = out.sync_full;
        let mut batches = 0u32;
        while step != QueueStep::Done {
            assert_eq!(step, QueueStep::NeedSync, "gpu_mode must not emit mid-list PushChunk");
            assert!(queue.active && !queue.cmds.is_empty());
            batches += 1;
            queue.cancel_on_host_with_dirty(&mut host_rdp, &mut host_ram, &dirty).unwrap();
            let res = queue
                .drain_pending(&mut host_rdp, &mut host_ram, &mut pending, &mut pending_len)
                .unwrap();
            out = res.0;
            step = res.1;
            sync_full |= out.sync_full;
        }
        if queue.active {
            batches += 1;
            queue.cancel_on_host_with_dirty(&mut host_rdp, &mut host_ram, &dirty).unwrap();
        }
        assert!(batches >= 1, "expected at least one GPU-deferred batch");
        assert!(sync_full, "gpu_mode missed SYNC_FULL");
        assert_eq!(host_rdp, ref_rdp, "gpu_mode readback RdpState mismatch");
        assert_eq!(host_ram, ref_ram, "gpu_mode readback RDRAM mismatch");
    }

    #[test]
    fn gpu_shadow_lazy_z_and_color_materialization_matches_sw_bit_for_bit() {
        const RAM_SIZE: usize = 0x20_0000;
        const FB: u32 = 0x04_0000;
        const ZB: u32 = 0x0C_0000;
        const TEX: u32 = 0x01_0000;
        const WIDTH: u32 = 320;
        const FB_BYTES: usize = (WIDTH as usize) * 240 * 2;

        let mut init_ram = vec![0u8; RAM_SIZE];
        for i in 0..1024 {
            let v = ((i * 25173 + 13849) & 0xffff) as u16;
            init_ram[TEX as usize + i * 2] = (v >> 8) as u8;
            init_ram[TEX as usize + i * 2 + 1] = v as u8;
        }
        let words = rich_test_list(FB, ZB, TEX, WIDTH);
        let bytes = words_to_be_bytes(&words);

        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        let ref_out = ref_rdp.run_list_slice(&mut ref_ram, &bytes).unwrap();
        assert!(ref_out.sync_full);

        // Execute in gpu_mode with display-style `finish_sync()` (never materializing into RDRAM).
        let mut host_rdp = RdpState::new();
        let mut host_ram = init_ram.clone();
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE);
        let mut queue = RdpHostQueue::new();
        queue.enabled = true;
        queue.gpu_mode = true;
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        let (_out, mut step) = queue
            .stream_bytes(&mut host_rdp, &mut host_ram, &bytes, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        while step != QueueStep::Done {
            assert_eq!(step, QueueStep::NeedSync);
            queue.finish_sync_with_host(&mut host_rdp, &mut host_ram, &dirty);
            let res = queue
                .drain_pending(&mut host_rdp, &mut host_ram, &mut pending, &mut pending_len)
                .unwrap();
            step = res.1;
        }
        if queue.active {
            queue.finish_sync_with_host(&mut host_rdp, &mut host_ram, &dirty);
        }

        // Closed GPU shadows must be guarded and RDRAM untouched before lazy CPU read.
        assert!(queue.has_guard(), "closed GPU shadows must keep guard armed");
        assert!(queue.overlaps_shadow(ZB as usize, 2), "Z shadow must cover ZB");
        assert!(queue.overlaps_shadow(FB as usize, 2), "color shadow must cover FB");
        assert_eq!(
            &host_ram[FB as usize..FB as usize + FB_BYTES],
            &init_ram[FB as usize..FB as usize + FB_BYTES],
            "FB RDRAM must remain untouched before materialization"
        );

        // 1. Lazy Z materialization must match SW Z-buffer bit-for-bit (falls back to exact full
        // chronological replay because `rich_test_list` uses `aa=1, img_rd=1` where depth_test
        // depends on framebuffer memory coverage) and keep live GPU FBO valid.
        queue.materialize_z_shadow_overlapping(ZB as usize, 2, &mut host_rdp, &mut host_ram, &dirty);
        assert_eq!(
            &host_ram[ZB as usize..ZB as usize + FB_BYTES],
            &ref_ram[ZB as usize..ZB as usize + FB_BYTES],
            "lazy Z shadow materialization must match reference SW Z-buffer"
        );
        assert!(
            !dirty.any_gpu_written_in_range(FB as usize, FB as usize + FB_BYTES),
            "read-only shadow materialization must not falsely invalidate live GPU FBO"
        );

        // 2. Lazy Color materialization must match SW color FB bit-for-bit and keep FBO valid.
        queue.materialize_all_shadows(&mut host_rdp, &mut host_ram, &dirty);
        assert_eq!(
            &host_ram[FB as usize..FB as usize + FB_BYTES],
            &ref_ram[FB as usize..FB as usize + FB_BYTES],
            "lazy Color shadow materialization must match reference SW framebuffer"
        );
        assert!(
            !dirty.any_gpu_written_in_range(FB as usize, FB as usize + FB_BYTES),
            "read-only Color materialization must not falsely invalidate live GPU FBO"
        );
        assert!(!queue.has_shadows(), "shadow log must be empty once materialized");
    }

    #[test]
    fn gpu_mode_compact_scissor_rows_and_cpu_write_invalidation() {
        const RAM_SIZE: usize = 0x20_0000;
        const FB0: u32 = 0x04_0000;
        const W: u32 = 292;
        const H: u32 = 217;

        let mut rdp = RdpState::new();
        let mut ram = vec![0u8; RAM_SIZE];
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE);
        let mut queue = RdpHostQueue::new();
        queue.enabled = true;
        queue.gpu_mode = true;

        // 292x217 compact framebuffer draw under [0,217) scissor must NOT inflate to 240 rows.
        let set_ci = (0x3fu64 << 56) | (2u64 << 51) | (u64::from(W - 1) << 32) | u64::from(FB0);
        let set_sc = (0x2du64 << 56) | (u64::from(W * 4) << 12) | u64::from(H * 4);
        let set_om_fill = (0x2fu64 << 56) | (3u64 << 52);
        let set_fill = (0x37u64 << 56) | 0xf801_f801u64;
        let fill_rect = (0x36u64 << 56) | (u64::from((W - 1) * 4) << 44) | (u64::from((H - 1) * 4) << 32);
        let list = words_to_be_bytes(&[set_ci, set_sc, set_om_fill, set_fill, fill_rect]);
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        queue
            .stream_bytes(&mut rdp, &mut ram, &list, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        assert!(queue.active);
        assert_eq!(queue.batch_rows, H, "gpu_mode must preserve exact scissor height");
        queue.finish_sync_with_host(&mut rdp, &mut ram, &dirty);
        assert_eq!(queue.poll_gpu_invalidated(&dirty, &ram), u32::MAX);

        // Subsequent smaller-height pass onto the same target must not shrink tracked slot.end.
        let small_rect = (0x36u64 << 56) | (u64::from((W - 1) * 4) << 44) | (u64::from(31u32 * 4) << 32);
        let list2 = words_to_be_bytes(&[small_rect]);
        queue
            .stream_bytes(&mut rdp, &mut ram, &list2, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        queue.finish_sync_with_host(&mut rdp, &mut ram, &dirty);
        assert_eq!(queue.poll_gpu_invalidated(&dirty, &ram), u32::MAX);

        // Interior CPU write triggers FBO invalidation via `DirtyPages`, and a subsequent narrow
        // partial GPU stripe must NOT erase that pending invalidation!
        let interior_px = FB0 as usize + (W as usize) * 200 * 2;
        dirty.mark_byte_if_not_code(interior_px);
        let stripe_rect = (0x36u64 << 56) | (u64::from(3u32 * 4) << 44) | (u64::from((H - 1) * 4) << 32);
        let list3 = words_to_be_bytes(&[stripe_rect]);
        queue
            .stream_bytes(&mut rdp, &mut ram, &list3, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        queue.finish_sync_with_host(&mut rdp, &mut ram, &dirty);
        assert_eq!(queue.poll_gpu_invalidated(&dirty, &ram), FB0);
        assert_eq!(queue.poll_gpu_invalidated(&dirty, &ram), u32::MAX);

        // Full re-clear restores FB0; a full-width 3-row clear under a 3-row scissor must NOT
        // erase pending invalidation of a 217-row target!
        queue
            .stream_bytes(&mut rdp, &mut ram, &list, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        queue.finish_sync_with_host(&mut rdp, &mut ram, &dirty);
        let end_fb0 = FB0 as usize + (W as usize) * (H as usize) * 2;
        dirty.mark_byte_if_not_code(end_fb0);
        assert_eq!(queue.poll_gpu_invalidated(&dirty, &ram), u32::MAX);
        queue.invalidate_gpu_fb_range(end_fb0 - 2, 2);
        let set_sc_short = (0x2du64 << 56) | (u64::from(W * 4) << 12) | u64::from(3u32 * 4);
        let fill_short = (0x36u64 << 56) | (u64::from((W - 1) * 4) << 44) | (u64::from(2u32 * 4) << 32);
        let list_short = words_to_be_bytes(&[set_sc_short, fill_short]);
        queue
            .stream_bytes(&mut rdp, &mut ram, &list_short, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        queue.finish_sync_with_host(&mut rdp, &mut ram, &dirty);
        assert_eq!(
            queue.poll_gpu_invalidated(&dirty, &ram),
            FB0,
            "full-width 3-row clear must not erase pending 217-row invalidation"
        );
        assert_eq!(queue.poll_gpu_invalidated(&dirty, &ram), u32::MAX);
    }

    #[test]
    fn gpu_shadow_edge_cases_color_first_partial_clear_distant_fb_r2t_and_alpha_z() {
        const RAM_SIZE: usize = 0x40_0000;
        const W: u32 = 320;
        const H: u32 = 240;
        const FB_BYTES: usize = (W as usize) * (H as usize) * 2;
        const FB_A: u32 = 0x10_0000;
        const FB_B: u32 = 0x20_0000;
        const FB_C: u32 = 0x30_0000;
        const ZB: u32 = 0x08_0000;

        let set_ci = |addr: u32| (0x3fu64 << 56) | (2u64 << 51) | (u64::from(W - 1) << 32) | u64::from(addr);
        let set_zi = |addr: u32| (0x3eu64 << 56) | u64::from(addr);
        let set_sc = (0x2du64 << 56) | (u64::from(W * 4) << 12) | u64::from(H * 4);
        let set_om_fill = (0x2fu64 << 56) | (3u64 << 52);
        let set_fill = |v: u32| (0x37u64 << 56) | u64::from(v);
        let fill_rect = |x0: u32, y0: u32, x1: u32, y1: u32| {
            (0x36u64 << 56)
                | (u64::from(x1 * 4) << 44)
                | (u64::from(y1 * 4) << 32)
                | (u64::from(x0 * 4) << 12)
                | u64::from(y0 * 4)
        };
        let flush_q = |q: &mut RdpHostQueue, rdp: &mut RdpState, ram: &mut [u8], dirty: &crate::pages::DirtyPages, list: &[u64]| {
            let bytes = words_to_be_bytes(list);
            let mut pending = [0u64; 21];
            let mut pending_len = 0u8;
            let (_, mut step) = q.stream_bytes(rdp, ram, &bytes, &mut pending, &mut pending_len, false, 0).unwrap();
            while step != QueueStep::Done {
                q.finish_sync_with_host(rdp, ram, dirty);
                step = q.drain_pending(rdp, ram, &mut pending, &mut pending_len).unwrap().1;
            }
            if q.active {
                q.finish_sync_with_host(rdp, ram, dirty);
            }
        };

        // 1. Partial narrow stripe after red fill MUST NOT discard red background!
        let mut rdp = RdpState::new();
        let mut ram = vec![0u8; RAM_SIZE];
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE);
        let mut q = RdpHostQueue::new();
        q.enabled = true;
        q.gpu_mode = true;
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &[
            set_sc, set_ci(FB_A), set_om_fill, set_fill(0xf801_f801), fill_rect(0, 0, W - 1, H - 1),
        ]);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &[
            set_fill(0x07c1_07c1), fill_rect(0, 0, 1, H - 1),
        ]);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        let px_stripe = u16::from_be_bytes([ram[FB_A as usize], ram[FB_A as usize + 1]]);
        let px_bg = u16::from_be_bytes([ram[FB_A as usize + 20], ram[FB_A as usize + 21]]);
        assert_eq!(px_stripe, 0x07c1, "stripe pixel must be green");
        assert_eq!(px_bg, 0xf801, "partial narrow fill must not erase red background");

        // 2. Three distant buffers (0x100000, 0x200000, 0x300000): must materialize instead of losing FB_B!
        ram.fill(0);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &[
            set_sc, set_ci(FB_A), set_om_fill, set_fill(0xf801_f801), fill_rect(0, 0, W - 1, H - 1),
        ]);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &[
            set_ci(FB_B), set_fill(0x07c1_07c1), fill_rect(0, 0, W - 1, H - 1),
        ]);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &[
            set_ci(FB_C), set_fill(0x003f_003f), fill_rect(0, 0, W - 1, H - 1),
        ]);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        assert_eq!(u16::from_be_bytes([ram[FB_A as usize], ram[FB_A as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ram[FB_B as usize], ram[FB_B as usize + 1]]), 0x07c1);
        assert_eq!(u16::from_be_bytes([ram[FB_C as usize], ram[FB_C as usize + 1]]), 0x003f);

        // 3. Color-first read after Z-clear + depth-tested green prim must see green (0x07c1),
        //    and Z-only replay with alpha_test (0x35) and cvg_times_alpha (0x1034) must write depth!
        let comb_prim = (0x3cu64 << 56)
            | (0xfu64 << 52)
            | (0xfu64 << 37)
            | (0x1fu64 << 32)
            | (3u64 << 6)
            | 3u64;
        let set_prim_green = (0x3au64 << 56) | 0x00ff_00ffu64;
        let set_prim_z = (0x2eu64 << 56) | (0x1800u64 << 16);
        let set_blend_alpha = (0x39u64 << 56) | 0x0000_0080u64;
        let tri = [
            (0x08u64 << 56) | (1u64 << 55) | (u64::from(40u32 * 4) << 32) | (u64::from(40u32 * 4) << 16) | u64::from(10u32 * 4),
            u64::from(40u32 << 16) << 32,
            u64::from(10u32 << 16) << 32,
            u64::from(40u32 << 16) << 32,
        ];
        for om_lo in [0x0034u64, 0x0035u64, 0x1034u64] {
            ram.fill(0);
            let mut ref_rdp = RdpState::new();
            let mut ref_ram = vec![0u8; RAM_SIZE];
            let mut list = vec![
                set_sc,
                set_zi(ZB),
                set_ci(ZB),
                set_om_fill,
                set_fill(0xfffc_fffc),
                fill_rect(0, 0, W - 1, H - 1),
                set_ci(FB_A),
                set_fill(0x0000_0000),
                fill_rect(0, 0, W - 1, H - 1),
                (0x2fu64 << 56) | om_lo,
                comb_prim,
                set_prim_green,
                set_prim_z,
                set_blend_alpha,
            ];
            list.extend_from_slice(&tri);
            ref_rdp.run_list_slice(&mut ref_ram, &words_to_be_bytes(&list)).unwrap();

            // Z-only read first: must match ref_ram Z-buffer bit-for-bit!
            flush_q(&mut q, &mut rdp, &mut ram, &dirty, &list);
            q.materialize_z_shadow_overlapping(ZB as usize, 2, &mut rdp, &mut ram, &dirty);
            let z_px = (20 * W as usize + 20) * 2;
            let got_z = u16::from_be_bytes([ram[ZB as usize + z_px], ram[ZB as usize + z_px + 1]]);
            let exp_z = u16::from_be_bytes([ref_ram[ZB as usize + z_px], ref_ram[ZB as usize + z_px + 1]]);
            assert_eq!(got_z, exp_z, "Z-only mismatch for om_lo=0x{om_lo:04x}");
            assert_ne!(got_z, 0xfffc, "expected Z write for om_lo=0x{om_lo:04x}");

            // Color-first read (fresh run): must match ref_ram color bit-for-bit!
            ram.fill(0);
            q.invalidate();
            flush_q(&mut q, &mut rdp, &mut ram, &dirty, &list);
            q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
            assert_eq!(
                &ram[FB_A as usize..FB_A as usize + FB_BYTES],
                &ref_ram[FB_A as usize..FB_A as usize + FB_BYTES],
                "Color-first mismatch for om_lo=0x{om_lo:04x}"
            );
        }
    }

    #[test]
    fn gpu_shadow_round2_tmem_persistence_z_compare_and_coverage_parity() {
        const RAM_SIZE: usize = 0x40_0000;
        const W: u32 = 320;
        const H: u32 = 240;
        const FB_A: u32 = 0x10_0000;
        const FB_B: u32 = 0x14_0000;
        const FB_C: u32 = 0x18_0000;
        const FB_SW: u32 = 0x1C_0000;
        const ZB: u32 = 0x08_0000;

        let set_ci = |addr: u32, w: u32| (0x3fu64 << 56) | (2u64 << 51) | (u64::from(w - 1) << 32) | u64::from(addr);
        let set_zi = |addr: u32| (0x3eu64 << 56) | u64::from(addr);
        let set_sc = (0x2du64 << 56) | (u64::from(W * 4) << 12) | u64::from(H * 4);
        let set_om_fill = (0x2fu64 << 56) | (3u64 << 52);
        let set_fill = |v: u32| (0x37u64 << 56) | u64::from(v);
        let fill_rect = |x0: u32, y0: u32, x1: u32, y1: u32| {
            (0x36u64 << 56)
                | (u64::from(x1 * 4) << 44)
                | (u64::from(y1 * 4) << 32)
                | (u64::from(x0 * 4) << 12)
                | u64::from(y0 * 4)
        };
        let sync_full = 0x29u64 << 56;
        let flush_q = |q: &mut RdpHostQueue, rdp: &mut RdpState, ram: &mut [u8], dirty: &crate::pages::DirtyPages, list: &[u64]| {
            let bytes = words_to_be_bytes(list);
            let mut pending = [0u64; 21];
            let mut pending_len = 0u8;
            let (_, mut step) = q.stream_bytes(rdp, ram, &bytes, &mut pending, &mut pending_len, false, 0).unwrap();
            while step != QueueStep::Done {
                q.finish_sync_with_host(rdp, ram, dirty);
                let res = q.drain_pending(rdp, ram, &mut pending, &mut pending_len).unwrap();
                step = res.1;
            }
            if q.active {
                q.finish_sync_with_host(rdp, ram, dirty);
            }
        };

        // 1. FB-to-TMEM persists across SYNC_FULL batch boundaries, 64-wide SW target fallback,
        //    and source overwrite after load!
        let set_ti_a = (0x3du64 << 56) | (2u64 << 51) | (u64::from(W - 1) << 32) | u64::from(FB_A);
        let set_tile0 = (0x35u64 << 56) | (2u64 << 51) | (4u64 << 41);
        let load_tile = (0x34u64 << 56) | (15u64 << 14) | (15u64 << 2);
        let om_copy = (0x2fu64 << 56) | (2u64 << 52);
        let tex_rect = [
            (0x24u64 << 56) | ((15u64 * 4) << 44) | ((15u64 * 4) << 32),
            (4u64 << 26) | (1u64 << 10),
        ];
        let mut r2t_list = vec![
            set_sc,
            set_ci(FB_A, W),
            set_om_fill,
            set_fill(0xf801_f801),
            fill_rect(0, 0, W - 1, H - 1),
            // Load red FB_A into TMEM while inactive (after SYNC_FULL), then overwrite FB_A green!
            sync_full,
            set_ti_a,
            set_tile0,
            load_tile,
            set_ci(FB_A, W),
            set_om_fill,
            set_fill(0x07c1_07c1),
            fill_rect(0, 0, W - 1, H - 1),
            // Copy from loaded TMEM into FB_B, SYNC_FULL, then copy AGAIN into FB_C, then into 64-wide FB_SW!
            set_ci(FB_B, W),
            om_copy,
            tex_rect[0],
            tex_rect[1],
            sync_full,
            set_ci(FB_C, W),
            om_copy,
            tex_rect[0],
            tex_rect[1],
            sync_full,
            set_ci(FB_SW, 64),
            om_copy,
            tex_rect[0],
            tex_rect[1],
        ];
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = vec![0u8; RAM_SIZE];
        ref_rdp.run_list_slice(&mut ref_ram, &words_to_be_bytes(&r2t_list)).unwrap();
        assert_eq!(u16::from_be_bytes([ref_ram[FB_B as usize], ref_ram[FB_B as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ref_ram[FB_C as usize], ref_ram[FB_C as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ref_ram[FB_SW as usize], ref_ram[FB_SW as usize + 1]]), 0xf801);

        let mut rdp = RdpState::new();
        let mut ram = vec![0u8; RAM_SIZE];
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE);
        let mut q = RdpHostQueue::new();
        q.enabled = true;
        q.gpu_mode = true;
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &r2t_list);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        assert_eq!(u16::from_be_bytes([ram[FB_B as usize], ram[FB_B as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ram[FB_C as usize], ram[FB_C as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ram[FB_SW as usize], ram[FB_SW as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ram[FB_A as usize], ram[FB_A as usize + 1]]), 0x07c1);
        r2t_list.clear();

        // 2. CPU-initialized `0xfffc` Z-buffer (no GPU Z-clear!) -> depth-tested green draw ->
        //    Z read followed by color read MUST return `0x07c1` (not erased by double Z compare!).
        // 1-cycle combiner: (0 - 0) * 0 + PRIM_COLOR (c1_a=15, c1_b=15, c1_c=31, c1_d=3, c1_ad=3).
        let comb_prim = (0x3cu64 << 56)
            | (15u64 << 37)
            | (31u64 << 32)
            | (15u64 << 24)
            | (7u64 << 21)
            | (7u64 << 18)
            | (7u64 << 12)
            | (7u64 << 9)
            | (3u64 << 6)
            | (7u64 << 3)
            | 3u64;
        let set_prim_green = (0x3au64 << 56) | 0x00ff_00ffu64;
        let set_prim_z = (0x2eu64 << 56) | (0x1800u64 << 16);
        let tri = [
            (0x08u64 << 56) | (1u64 << 55) | (u64::from(40u32 * 4) << 32) | (u64::from(40u32 * 4) << 16) | u64::from(10u32 * 4),
            u64::from(40u32 << 16) << 32,
            u64::from(10u32 << 16) << 32,
            u64::from(40u32 << 16) << 32,
        ];
        ram.fill(0);
        for px in (0..(W * H) as usize).step_by(1) {
            let at = ZB as usize + px * 2;
            ram[at..at + 2].copy_from_slice(&0xfffcu16.to_be_bytes());
        }
        q.invalidate();
        rdp = RdpState::new();
        let mut cpu_z_list = vec![
            set_sc,
            set_zi(ZB),
            set_ci(FB_A, W),
            (0x2fu64 << 56) | 0x0034u64, // z_cmp | z_upd | prim_z
            comb_prim,
            set_prim_green,
            set_prim_z,
        ];
        cpu_z_list.extend_from_slice(&tri);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &cpu_z_list);
        q.materialize_z_shadow_overlapping(ZB as usize, 2, &mut rdp, &mut ram, &dirty);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        let px_off = (20 * W as usize + 20) * 2;
        assert_eq!(
            u16::from_be_bytes([ram[FB_A as usize + px_off], ram[FB_A as usize + px_off + 1]]),
            0x07c1,
            "CPU-initialized Z followed by Z read then color read must preserve green pixel"
        );

        // 3. Compare-only depth draw (`0x14`: z_cmp && !z_upd) must guard ZB against both CPU Z
        //    writes AND subsequent Z clears!
        ram.fill(0);
        q.invalidate();
        rdp = RdpState::new();
        let mut cmp_only_list = vec![
            set_sc,
            set_zi(ZB),
            set_ci(ZB, W),
            set_om_fill,
            set_fill(0xfffc_fffc),
            fill_rect(0, 0, W - 1, H - 1),
            set_ci(FB_A, W),
            (0x2fu64 << 56) | 0x0014u64, // z_cmp | prim_z (NO z_upd!)
            comb_prim,
            set_prim_green,
            set_prim_z,
        ];
        cmp_only_list.extend_from_slice(&tri);
        // Followed by a Z-clear to near depth 0x0000: must NOT discard the earlier Z-clear needed by FB_A!
        cmp_only_list.extend_from_slice(&[
            set_ci(ZB, W),
            set_om_fill,
            set_fill(0x0000_0000),
            fill_rect(0, 0, W - 1, H - 1),
        ]);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &cmp_only_list);
        assert!(q.overlaps_shadow(ZB as usize, 2), "compare-only color draw must guard ZB");
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        assert_eq!(
            u16::from_be_bytes([ram[FB_A as usize + px_off], ram[FB_A as usize + px_off + 1]]),
            0x07c1,
            "subsequent Z-clear must not discard Z dependency of earlier compare-only color draw"
        );

        // 4. Coverage-dependent depth (`image_read | cvg_times_alpha | z_cmp | z_upd`, alpha=0x40)
        //    with overlapping depths must match software RDP bit-for-bit!
        let mut cov_list = vec![
            set_sc,
            set_zi(ZB),
            set_ci(ZB, W),
            set_om_fill,
            set_fill(0xfffc_fffc),
            fill_rect(0, 0, W - 1, H - 1),
            set_ci(FB_A, W),
            set_fill(0x0000_0000),
            fill_rect(0, 0, W - 1, H - 1),
            (0x2fu64 << 56) | 0x1074u64, // cvg_times_alpha | image_read | z_upd | z_cmp | prim_z
            comb_prim,
            (0x3au64 << 56) | 0x00ff_0040u64, // alpha = 0x40
            (0x2eu64 << 56) | (0x1800u64 << 16),
        ];
        cov_list.extend_from_slice(&tri);
        cov_list.push((0x2eu64 << 56) | (0x1808u64 << 16));
        cov_list.extend_from_slice(&tri);

        ref_rdp = RdpState::new();
        ref_ram.fill(0);
        ref_rdp.run_list_slice(&mut ref_ram, &words_to_be_bytes(&cov_list)).unwrap();
        rdp = RdpState::new();
        ram.fill(0);
        q.invalidate();
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &cov_list);
        q.materialize_z_shadow_overlapping(ZB as usize, 2, &mut rdp, &mut ram, &dirty);
        assert_eq!(
            u16::from_be_bytes([ram[ZB as usize + px_off], ram[ZB as usize + px_off + 1]]),
            u16::from_be_bytes([ref_ram[ZB as usize + px_off], ref_ram[ZB as usize + px_off + 1]]),
            "coverage-dependent Z materialization must match SW bit-for-bit"
        );
    }

    #[test]
    fn gpu_shadow_round3_tmem_cancel_short_z_clear_and_r2t_source_lifetime() {
        const RAM_SIZE: usize = 0x0040_0000;
        const W: u32 = 320;
        const H: u32 = 240;
        const FB_A: u32 = 0x10_0000;
        const FB_B: u32 = 0x14_0000;
        const TEX_X: u32 = 0x18_0000;
        const ZB: u32 = 0x1c_0000;

        let set_sc = (0x2du64 << 56) | (((W * 4) as u64) << 12) | ((H * 4) as u64);
        let set_ci = |addr: u32, w: u32| (0x3fu64 << 56) | (2u64 << 51) | (u64::from(w - 1) << 32) | u64::from(addr);
        let set_zi = |addr: u32| (0x3eu64 << 56) | u64::from(addr);
        let set_ti = |addr: u32, w: u32| (0x3du64 << 56) | (2u64 << 51) | (u64::from(w - 1) << 32) | u64::from(addr);
        let set_om_fill = (0x2fu64 << 56) | (3u64 << 52);
        let set_om_copy = (0x2fu64 << 56) | (2u64 << 52);
        let set_fill = |v: u32| (0x37u64 << 56) | u64::from(v);
        let fill_rect = |x0: u32, y0: u32, x1: u32, y1: u32| {
            (0x36u64 << 56)
                | (u64::from(x1 * 4) << 44)
                | (u64::from(y1 * 4) << 32)
                | (u64::from(x0 * 4) << 12)
                | u64::from(y0 * 4)
        };
        let set_tile = |tile: u64, line: u64, tmem: u64| {
            (0x35u64 << 56) | (2u64 << 51) | (line << 41) | (tmem << 32) | (tile << 24)
        };
        let load_tile = |tile: u64, x1: u64, y1: u64| {
            (0x34u64 << 56) | (tile << 24) | ((x1 * 4) << 12) | (y1 * 4)
        };
        let tex_rect = |tile: u64, x0: u64, y0: u64, x1: u64, y1: u64| {
            [
                (0x24u64 << 56)
                    | ((x1 * 4) << 44)
                    | ((y1 * 4) << 32)
                    | (tile << 24)
                    | ((x0 * 4) << 12)
                    | (y0 * 4),
                (4u64 << 26) | (1u64 << 10),
            ]
        };
        let sync_full = 0x29u64 << 56;
        let flush_q = |q: &mut RdpHostQueue, rdp: &mut RdpState, ram: &mut [u8], dirty: &crate::pages::DirtyPages, list: &[u64]| {
            let bytes = words_to_be_bytes(list);
            let mut pending = [0u64; 21];
            let mut pending_len = 0u8;
            let (_, mut step) = q.stream_bytes(rdp, ram, &bytes, &mut pending, &mut pending_len, false, 0).unwrap();
            while step != QueueStep::Done {
                q.finish_sync_with_host(rdp, ram, dirty);
                let res = q.drain_pending(rdp, ram, &mut pending, &mut pending_len).unwrap();
                step = res.1;
            }
            if q.active {
                q.finish_sync_with_host(rdp, ram, dirty);
            }
        };

        // 1. Opus B1: Inactive CPU texture load X followed by inactive FB-to-TMEM load from A
        //    must preserve BOTH X (at tmem=0x80) and A (at tmem=0x00) in TMEM and replay!
        let mut ram = vec![0u8; RAM_SIZE];
        for px in 0..(16 * 16) {
            let at = TEX_X as usize + px * 2;
            ram[at..at + 2].copy_from_slice(&0x003fu16.to_be_bytes()); // blue
        }
        let mut ref_ram = ram.clone();
        let tr0 = tex_rect(0, 0, 0, 15, 15);
        let tr1 = tex_rect(1, 32, 0, 47, 15);
        let b1_list = [
            set_sc,
            set_ci(FB_A, W),
            set_om_fill,
            set_fill(0xf801_f801),
            fill_rect(0, 0, W - 1, H - 1),
            sync_full,
            // Inactive CPU load of blue TEX_X into tmem=0x80 (tile 1)
            set_ti(TEX_X, 16),
            set_tile(1, 4, 0x80),
            load_tile(1, 15, 15),
            // Inactive FB-to-TMEM load of red FB_A into tmem=0x00 (tile 0)
            set_ti(FB_A, W),
            set_tile(0, 4, 0x00),
            load_tile(0, 15, 15),
            // Draw FB_B sampling BOTH tile 0 (red) and tile 1 (blue)!
            set_ci(FB_B, W),
            set_om_copy,
            tr0[0],
            tr0[1],
            tr1[0],
            tr1[1],
            sync_full,
        ];
        let mut ref_rdp = RdpState::new();
        ref_rdp.run_list_slice(&mut ref_ram, &words_to_be_bytes(&b1_list)).unwrap();
        let mut rdp = RdpState::new();
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE);
        let mut q = RdpHostQueue::new();
        q.enabled = true;
        q.gpu_mode = true;
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &b1_list);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        assert_eq!(u16::from_be_bytes([ram[FB_B as usize], ram[FB_B as usize + 1]]), 0xf801, "B1 red FB texel lost");
        assert_eq!(u16::from_be_bytes([ram[FB_B as usize + 64], ram[FB_B as usize + 65]]), 0x003f, "B1 blue CPU texel lost");
        assert_eq!(rdp.tmem, ref_rdp.tmem, "B1 final TMEM must match software RDP");

        // 2. Astra #1: Fill A red -> materialize A -> load A into TMEM -> copy to B ->
        //    overwrite A green -> materialize B must still return red (0xf801)!
        ram.fill(0);
        q.invalidate();
        rdp = RdpState::new();
        let step1 = [set_sc, set_ci(FB_A, W), set_om_fill, set_fill(0xf801_f801), fill_rect(0, 0, W - 1, H - 1), sync_full];
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &step1);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        assert_eq!(u16::from_be_bytes([ram[FB_A as usize], ram[FB_A as usize + 1]]), 0xf801);
        let step2 = [
            set_ti(FB_A, W),
            set_tile(0, 4, 0x00),
            load_tile(0, 15, 15),
            set_ci(FB_B, W),
            set_om_copy,
            tr0[0],
            tr0[1],
            sync_full,
            // Overwrite FB_A green in a later GPU batch before FB_B is read!
            set_ci(FB_A, W),
            set_om_fill,
            set_fill(0x07c1_07c1),
            fill_rect(0, 0, W - 1, H - 1),
            sync_full,
        ];
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &step2);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        assert_eq!(u16::from_be_bytes([ram[FB_B as usize], ram[FB_B as usize + 1]]), 0xf801, "Astra #1: R2T source overwrite corrupted FB_B");
        assert_eq!(u16::from_be_bytes([ram[FB_A as usize], ram[FB_A as usize + 1]]), 0x07c1);

        // 3. Opus B3 + Astra #4: Load red via tile 7 at tmem=0, change tile 7 to tmem=0x80,
        //    copy via tile 0 (at tmem=0), then force active host readback before SYNC_FULL -> 0xf801!
        ram.fill(0);
        q.invalidate();
        rdp = RdpState::new();
        let b3_list = [
            set_sc,
            set_ci(FB_A, W),
            set_om_fill,
            set_fill(0xf801_f801),
            fill_rect(0, 0, W - 1, H - 1),
            sync_full,
            set_ti(FB_A, W),
            set_tile(7, 4, 0x00),
            load_tile(7, 15, 15),
            set_tile(7, 4, 0x80), // mutate tile 7 descriptor!
            set_tile(0, 4, 0x00),
            set_ci(FB_B, W),
            set_om_copy,
            tr0[0],
            tr0[1],
        ];
        let bytes = words_to_be_bytes(&b3_list);
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        let (_, mut step) = q.stream_bytes(&mut rdp, &mut ram, &bytes, &mut pending, &mut pending_len, false, 0).unwrap();
        while step != QueueStep::Done {
            q.finish_sync_with_host(&mut rdp, &mut ram, &dirty);
            let res = q.drain_pending(&mut rdp, &mut ram, &mut pending, &mut pending_len).unwrap();
            step = res.1;
        }
        assert!(q.active, "batch must still be active before cancel");
        q.cancel_on_host_with_dirty(&mut rdp, &mut ram, &dirty).unwrap();
        assert_eq!(u16::from_be_bytes([ram[FB_B as usize], ram[FB_B as usize + 1]]), 0xf801, "B3/Astra #4: cancel must use encoded PKT_FB_TO_TMEM descriptor");

        // 4. Astra #2: CPU-initialized Z=0xfffc at (20,20), short 3-row Z-clear (rows 0..2),
        //    depth-tested green triangle at (10..40, 10..40), Z read then color read -> 0x07c1!
        let comb_prim = (0x3cu64 << 56)
            | (15u64 << 37)
            | (31u64 << 32)
            | (15u64 << 24)
            | (7u64 << 21)
            | (7u64 << 18)
            | (7u64 << 12)
            | (7u64 << 9)
            | (3u64 << 6)
            | (7u64 << 3)
            | 3u64;
        let tri = [
            (0x08u64 << 56) | (1u64 << 55) | (u64::from(40u32 * 4) << 32) | (u64::from(40u32 * 4) << 16) | u64::from(10u32 * 4),
            u64::from(40u32 << 16) << 32,
            u64::from(10u32 << 16) << 32,
            u64::from(40u32 << 16) << 32,
        ];
        ram.fill(0);
        for px in 0..(W * H) as usize {
            let at = ZB as usize + px * 2;
            ram[at..at + 2].copy_from_slice(&0xfffcu16.to_be_bytes());
        }
        q.invalidate();
        rdp = RdpState::new();
        let mut short_z_list = vec![
            set_sc,
            set_zi(ZB),
            set_ci(ZB, W),
            set_om_fill,
            set_fill(0xfffc_fffc),
            fill_rect(0, 0, W - 1, 2), // only 3 rows cleared!
            set_ci(FB_A, W),
            (0x2fu64 << 56) | 0x0034u64, // z_cmp | z_upd | prim_z
            comb_prim,
            (0x3au64 << 56) | 0x00ff_00ffu64,
            (0x2eu64 << 56) | (0x1800u64 << 16),
        ];
        short_z_list.extend_from_slice(&tri);
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &short_z_list);
        q.materialize_z_shadow_overlapping(ZB as usize, 2, &mut rdp, &mut ram, &dirty);
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        let px_off = (20 * W as usize + 20) * 2;
        assert_eq!(
            u16::from_be_bytes([ram[FB_A as usize + px_off], ram[FB_A as usize + px_off + 1]]),
            0x07c1,
            "Astra #2: short Z clear must not authorize Z-only replay over uncovered pixel"
        );

        // 5. Opus non-blocking #1: [color A, full Z clear] -> CPU Z read -> CPU Z write ->
        //    color A read must NOT replay the old Z clear over the newer CPU Z write!
        ram.fill(0);
        q.invalidate();
        rdp = RdpState::new();
        let nb1_list = [
            set_sc,
            set_zi(ZB),
            set_ci(FB_A, W),
            set_om_fill,
            set_fill(0xf801_f801),
            fill_rect(0, 0, W - 1, H - 1),
            set_ci(ZB, W),
            set_fill(0xfffc_fffc),
            fill_rect(0, 0, W - 1, H - 1),
        ];
        flush_q(&mut q, &mut rdp, &mut ram, &dirty, &nb1_list);
        q.materialize_z_shadow_overlapping(ZB as usize, 2, &mut rdp, &mut ram, &dirty);
        assert_eq!(u16::from_be_bytes([ram[ZB as usize], ram[ZB as usize + 1]]), 0xfffc);
        // Simulate CPU Z write after Z read: must hit shadow guard (overlaps_shadow == true)!
        assert!(q.overlaps_shadow(ZB as usize, 2), "Z clear in log must stay guarded while earlier color shadow exists");
        q.materialize_all_shadows(&mut rdp, &mut ram, &dirty);
        ram[ZB as usize..ZB as usize + 2].copy_from_slice(&0x1234u16.to_be_bytes());
        assert_eq!(u16::from_be_bytes([ram[FB_A as usize], ram[FB_A as usize + 1]]), 0xf801);
        assert_eq!(u16::from_be_bytes([ram[ZB as usize], ram[ZB as usize + 1]]), 0x1234);
    }
}
