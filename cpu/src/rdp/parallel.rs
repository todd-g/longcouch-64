//! Parallel scanline-band software RDP queue (Host) and worker engine (`RdpWorker`).
//!
//! Splits rasterization across `W` independent workers by 8-row interleaved scanline
//! strips (`(y >> 3) % W == worker_id`). Because every RDP raster operation reads and
//! writes framebuffer/Z-buffer RDRAM and hidden bits strictly within scanline `y`,
//! workers write disjoint byte ranges and merging their dirty strips produces
//! 100% bit-identical RDRAM and hidden bits to single-threaded execution.
//!
//! Zero host floating point; zero Wasm JS imports (uses a yielding host state machine).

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
const MAX_BATCH_CMD_WORDS: usize = MAX_BATCH_CMD_BYTES / 8;

const PKT_RAW: u64 = 0;
const PKT_TMEM_PATCH: u64 = 1;
const PKT_INIT_STATE: u64 = 2;
/// GPU-side framebuffer-to-TMEM load (`LoadTile`/`LoadBlock` reading an RGBA5551 GPU ColorTarget).
/// 6 `u64` words:
///   w0: `(PKT_FB_TO_TMEM << 62) | (is_block << 61) | (hint << 60) | (tile << 56) | ((src_fb_base & 0xff_ffff) << 32) | (vram_addr as u32)`
///   w1: `tile_sz` (same encoding as `PKT_TMEM_PATCH`)
///   w2: `((src_fb_w & 0x7ff) << 48) | ((ti_width & 0x7ff) << 32) | ((tmem_off_words & 0x7ff) << 16) | (tmem_stride_words & 0xfff)`
///   w3: `((width & 0xfff) << 48) | ((height & 0xfff) << 32) | (dxt as u32)`
///   w4: original `rdp.tex_image` (for bit-exact Host cancellation replay)
///   w5: original raw N64 `LoadTile`/`LoadBlock` command word `(w0 << 32) | w1`
const PKT_FB_TO_TMEM: u64 = 3;
/// Display-only hint bit (bit 60, ignored by WebGL2 decoder): set on closed-target `PKT_FB_TO_TMEM`
/// packets emitted AFTER the canonical software `tmem::load` / `PKT_TMEM_PATCH` so Host replay
/// skips the hint and guest `rdp.tmem` never depends on transient `gpu_fb_targets`.
const PKT_FB_TO_TMEM_HINT: u64 = 1u64 << 60;
const FB_TO_TMEM_WORDS: usize = 6;
/// Hard cap on queued display-only `pending_fb_tmem` words (~16 KiB) so long stretches of
/// inactive TMEM uploads without a batchable draw never grow memory unboundedly.
const MAX_PENDING_FB_TMEM_WORDS: usize = 4 * (2 + TMEM_PACKED_WORDS);

/// Number of `u64` register words serialized in `PKT_INIT_STATE` (excluding header and optional TMEM).
const INIT_REG_WORDS: usize = 29;
/// Number of `u64` words for the full 4 KiB TMEM (2048 `u16`s packed 4 per `u64`).
const TMEM_PACKED_WORDS: usize = 512;

#[inline]
fn sext14(v: u32) -> i32 {
    ((v << 18) as i32) >> 18
}

#[inline(never)]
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

#[inline(never)]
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
#[inline(always)]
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
    let tile = ((w1 >> 24) & 7) as usize;
    let meta_size = ((s.tiles[tile] >> 51) & 3) as usize;
    let slo = ((w0 >> 12) & 0xfff) as usize;
    let shi = ((w1 >> 12) & 0xfff) as usize;
    let tlo = (w0 & 0xfff) as usize;
    let thi = (w1 & 0xfff) as usize;

    // Max possible byte span is < 34 MiB (`tex_addr < 16 MiB`, `tex_width <= 1024`,
    // `tlo/slo < 4096`, `uh <= 1024`, `shift <= 2`), so arithmetic cannot overflow 32-bit `usize`.
    let (start, span_pixels) = if op == 0x33 {
        // Load_Block
        let pixel_count = (shi.wrapping_sub(slo).wrapping_add(1)) & 0xfff;
        if pixel_count == 0 || pixel_count > 2048 {
            return Some((0, 0));
        }
        let start = tex_addr + ((tex_width * tlo + slo) << shift);
        let eff_w = match size {
            1 => (pixel_count + 7) & !7,
            2 => (pixel_count + 3) & !3,
            _ => (pixel_count + 1) & !1,
        };
        (start, eff_w)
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
        let start = tex_addr + ((tex_width * uy + ux) << shift);
        let eff_w = match size {
            1 => (uw + 7) & !7,
            2 if op == 0x30 => uw,
            2 => (uw + 3) & !3,
            _ => (uw + 1) & !1,
        };
        let span_pixels = tex_width * (uh - 1) + eff_w;
        (start, span_pixels)
    };
    let slop = if op == 0x30 {
        if size == 1 || (start & 1) != 0 { 8 } else { 0 }
    } else if meta_size != size {
        8
    } else {
        0
    };
    let end = start + (span_pixels << shift) + slop;
    if end > ram_len {
        return None;
    }
    Some((start, end))
}

#[cold]
#[inline(never)]
fn ram_matches_fill_color(ram: &[u8], lo: usize, hi: usize, fill: u32) -> bool {
    let pat = fill.to_be_bytes();
    let mut a = lo;
    while a < hi && (a & 3) != 0 {
        if ram[a] != pat[a & 3] {
            return false;
        }
        a += 1;
    }
    while a + 4 <= hi {
        if ram[a..a + 4] != pat {
            return false;
        }
        a += 4;
    }
    while a < hi {
        if ram[a] != pat[a & 3] {
            return false;
        }
        a += 1;
    }
    true
}

/// Decode and apply one `PKT_TMEM_PATCH` packet at `cmd_buf[i..]`.
/// Returns `Ok(consumed_words)` or `Err(())` on truncated/out-of-bounds packet.
#[inline(never)]
fn apply_tmem_patch_pkt(rdp: &mut RdpState, cmd_buf: &[u64], i: usize) -> Result<usize, ()> {
    let hdr = cmd_buf[i];
    let tile = ((hdr >> 56) & 7) as usize;
    let start = ((hdr >> 16) & 0xfff) as usize;
    let count = (hdr & 0xfff) as usize;
    let data_words = count.div_ceil(4);
    if i + 2 + data_words > cmd_buf.len() || start + count > 2048 {
        return Err(());
    }
    let sz = cmd_buf[i + 1];
    if rdp.tile_sizes[tile] != sz {
        rdp.tile_sizes[tile] = sz;
        rdp.scratch.invalidate_tile(tile);
    }
    unpack_tmem_packed(
        &mut std::sync::Arc::make_mut(&mut rdp.tmem)[start..start + count],
        &cmd_buf[i + 2..i + 2 + data_words],
    );
    if start + count > 0x400 {
        rdp.scratch.invalidate_tmem();
    }
    Ok(2 + data_words)
}

fn write_state_regs(s: &RdpState, dst: &mut Vec<u64>) {
    dst.extend_from_slice(&s.state_regs_array());
}

#[inline(never)]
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
        pixel::fill_u32_pattern(slice, fill.to_ne_bytes());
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
                        0x35 => {
                            let tile = ((hdr >> 24) & 7) as usize;
                            if self.rdp.tiles[tile] != hdr {
                                self.rdp.tiles[tile] = hdr;
                                self.rdp.scratch.invalidate_tile(tile);
                            }
                            i += 1;
                            continue;
                        }
                        0x30 | 0x33 | 0x34 => {
                            let mode = match op {
                                0x30 => TmemMode::Tlut,
                                0x33 => TmemMode::Block,
                                _ => TmemMode::Tile,
                            };
                            tmem::load(&mut self.rdp, &self.ram, mode, (hdr >> 32) as u32, hdr as u32)?;
                            i += 1;
                            continue;
                        }
                        0x2a..=0x2f | 0x32 | 0x37..=0x3c | 0x3e | 0x3f => {
                            self.rdp.apply_reg_word(op, hdr);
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
                    i += apply_tmem_patch_pkt(&mut self.rdp, cmd_buf, i)?;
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

#[derive(Clone, Copy, Default)]
struct GpuFbTarget {
    base: usize,
    end: usize,
    width: u32,
    valid: bool,
}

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
    /// Exact guarded color/Z byte ranges checked by `overlaps()` (tight `[drawn_y_lo, drawn_y_hi)`
    /// in GPU mode; full `[batch_y_lo, batch_rows)` in parallel worker mode).
    active_c_lo: usize,
    active_c_hi: usize,
    active_z_lo: usize,
    active_z_hi: usize,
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
    /// 512-bit chunk poison mask matching `worker_tmem.as_chunks::<4>()`: set on chunks written
    /// by `PKT_FB_TO_TMEM` so subsequent CPU `PKT_TMEM_PATCH` loads into those chunks are never
    /// diff-trimmed away (even when the new texels equal old or inverted words).
    worker_tmem_poison: [u64; 8],
    /// 512-bit dirty chunk mask matching `worker_tmem.as_chunks::<4>()`: set on chunks written
    /// by `LoadTile`/`LoadBlock`/`LoadTLUT` and coalesced until the next draw or `PKT_FB_TO_TMEM`.
    dirty_tmem: [u64; 8],
    /// Summary 8-bit mask: bit `k` is set iff `dirty_tmem[k] != 0` (turns per-draw check into 1 byte).
    dirty_tmem_words: u8,
    /// Bitmask of deferred register updates (`0..8`: tiles, `8..16`: tile_sizes, `16`: other_modes,
    /// `17`: combine, `18`: scissor, `19`: prim, `20`: env, `21`: fog, `22`: blend, `23`: fill,
    /// `24`: prim_depth, `25`: convert, `26`: key_gb, `27`: key_r, `28`: mask_image) coalesced
    /// until the next draw or `PKT_FB_TO_TMEM`.
    dirty_regs: u32,
    /// Mirror of register payloads currently held by workers/GPU (initialized on `PKT_INIT_STATE`).
    worker_regs: [u64; 29],
    /// Live RGBA5551 color targets rendered on WebGL2 GPU (presentation-only hints for
    /// `PKT_FB_TO_TMEM` closed-target R2T; never alters guest RDRAM/TMEM/batch cuts).
    gpu_fb_targets: [GpuFbTarget; 8],
    /// Conservative `[lo, hi)` bounding box covering all valid `gpu_fb_targets` for O(1) inline rejection.
    gpu_fb_lo: usize,
    gpu_fb_hi: usize,
    /// Presentation-only closed GPU color targets spanning the full VI-presentable height
    /// (including bounded bottom overscan up to 240p) for full-span host-overwrite detection.
    gpu_present_targets: [GpuFbTarget; 8],
    /// Pending GPU presentation target bases invalidated by a full host RDRAM overwrite.
    gpu_invalidated_bases: [(u32, usize); 8],
    gpu_invalidated_len: usize,
    gpu_known_z_bases: [usize; 4],
    gpu_known_z_len: usize,
    batch_has_color_draw: bool,
    batch_starts_full_clear: bool,
    batch_started_as_z_clear: bool,
    batch_fill_color: u32,
    batch_max_row: u32,
    /// Tight inclusive-exclusive scanline bounds `[drawn_y_lo, drawn_y_hi)` actually touched by
    /// queued draws (or open-target `PKT_FB_TO_TMEM` reads) in the active GPU batch.
    drawn_y_lo: u32,
    drawn_y_hi: u32,
    /// Scanline bounds `[post_clear_y_lo, post_clear_y_hi)` touched by draws AFTER an initial
    /// full-clear `FillRect` (`batch_starts_full_clear == true`), so TMEM loads overlapping only
    /// untouched full-clear rows whose RDRAM already equals `batch_fill_color` avoid readbacks.
    post_clear_y_lo: u32,
    post_clear_y_hi: u32,
    /// Guest-state-only canonical word count for deterministic batch cuts independent of
    /// `worker_tmem_valid` or transient `gpu_fb_targets`.
    canonical_batch_words: usize,
    cancelled_on_host: bool,
    /// Display-only `PKT_FB_TO_TMEM` hints (and any trailing `PKT_TMEM_PATCH`) queued while
    /// `active == false`, drained after `PKT_INIT_STATE` when the next GPU batch opens.
    pending_fb_tmem: Vec<u64>,
    /// 512-bit chunk poison mask accumulated by `pending_fb_tmem` hints/patches while inactive,
    /// merged into `worker_tmem_poison` after `PKT_INIT_STATE` drains `pending_fb_tmem`.
    pending_tmem_poison: [u64; 8],
    /// Bitmask of tiles whose `tile_sizes` were touched by `pending_fb_tmem`, so batch open can
    /// restore current canonical `rdp.tile_sizes[tile]` on GPU after draining the display prefix.
    pending_fb_tmem_tiles: u8,
    /// Word slice `[lo, hi)` inside `self.cmds` holding the drained display-only `pending_fb_tmem`
    /// prefix (skipped during Host cancellation replay because `PKT_INIT_STATE` / `saved_tmem`
    /// already holds exact canonical `rdp.tmem` and `rdp.tile_sizes` at batch open).
    pending_prefix_words: (usize, usize),
}

impl Default for RdpHostQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl RdpHostQueue {
    #[cold]
    #[inline(never)]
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
            active_c_lo: 0,
            active_c_hi: 0,
            active_z_lo: 0,
            active_z_hi: 0,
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
            worker_tmem_poison: [0u64; 8],
            dirty_tmem: [0u64; 8],
            dirty_tmem_words: 0,
            dirty_regs: 0,
            worker_regs: [0u64; 29],
            gpu_fb_targets: [GpuFbTarget::default(); 8],
            gpu_fb_lo: usize::MAX,
            gpu_fb_hi: 0,
            gpu_present_targets: [GpuFbTarget::default(); 8],
            gpu_invalidated_bases: [(0, 0); 8],
            gpu_invalidated_len: 0,
            gpu_known_z_bases: [0; 4],
            gpu_known_z_len: 0,
            batch_has_color_draw: false,
            batch_starts_full_clear: false,
            batch_started_as_z_clear: false,
            batch_fill_color: 0,
            batch_max_row: 0,
            drawn_y_lo: 0,
            drawn_y_hi: 0,
            post_clear_y_lo: u32::MAX,
            post_clear_y_hi: 0,
            canonical_batch_words: 0,
            cancelled_on_host: false,
            pending_fb_tmem: Vec::new(),
            pending_tmem_poison: [0u64; 8],
            pending_fb_tmem_tiles: 0,
            pending_prefix_words: (0, 0),
        }
    }

    #[inline]
    fn poison_tmem_span(mask: &mut [u64; 8], off_u16: usize, span_u16: usize) {
        let mut k = 0usize;
        while k < span_u16 {
            let w = (off_u16 + k) & 0x7ff;
            let c = w >> 2;
            mask[c >> 6] |= 1u64 << (c & 63);
            k += 4 - (w & 3);
        }
    }

    #[inline]
    fn clear_tmem_poison(mask: &mut [u64; 8], first4: usize, last4: usize) {
        for c in first4..last4 {
            mask[c >> 6] &= !(1u64 << (c & 63));
        }
    }

    #[inline(always)]
    fn has_dirty_tmem(&self) -> bool {
        self.dirty_tmem_words != 0
    }

    #[inline(always)]
    fn clear_dirty_tmem(&mut self) {
        if self.dirty_tmem_words != 0 {
            self.dirty_tmem = [0u64; 8];
            self.dirty_tmem_words = 0;
        }
    }

    #[inline]
    fn mark_dirty_tmem_range(&mut self, first4: usize, last4: usize) {
        if first4 >= last4 {
            return;
        }
        let mut c = first4;
        while c < last4 {
            let word = c >> 6;
            let bit = c & 63;
            let end_in_word = ((word + 1) << 6).min(last4);
            let n = end_in_word - c;
            let m = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
            self.dirty_tmem[word] |= m;
            self.dirty_tmem_words |= 1u8 << word;
            c = end_in_word;
        }
    }

    #[inline(always)]
    fn flush_dirty_tmem(&mut self, rdp: &RdpState) {
        if self.dirty_tmem_words != 0 {
            self.flush_dirty_tmem_slow(rdp);
        }
    }

    #[inline(never)]
    fn push_tmem_patch_span(&mut self, rdp: &RdpState, a: usize, b: usize, no_poison: bool) {
        let (tm4, _) = rdp.tmem.as_chunks::<4>();
        let (wtm4, _) = self.worker_tmem.as_chunks_mut::<4>();
        if !no_poison {
            Self::clear_tmem_poison(&mut self.worker_tmem_poison, a, b);
        }
        let dirty_ts = (self.dirty_regs >> 8) & 0xff;
        let (tile, sz) = if dirty_ts != 0 {
            let t = dirty_ts.trailing_zeros() as usize;
            let s = rdp.tile_sizes[t];
            self.dirty_regs &= !(1u32 << (8 + t));
            self.worker_regs[8 + t] = s;
            (t, s)
        } else {
            (0usize, self.worker_regs[8])
        };
        let words = b - a;
        self.cmds.reserve(2 + words);
        let hdr = (PKT_TMEM_PATCH << 62)
            | ((tile as u64) << 56)
            | (((a * 4) as u64) << 16)
            | ((words * 4) as u64);
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        unsafe {
            use core::arch::wasm32::{v128, v128_load, v128_store};
            let old = self.cmds.len();
            let dst = self.cmds.as_mut_ptr().add(old);
            *dst = hdr;
            *dst.add(1) = sz;
            let mut s = tm4.as_ptr().add(a).cast::<u8>();
            let mut dw = wtm4.as_mut_ptr().add(a).cast::<u8>();
            let mut dc = dst.add(2).cast::<u8>();
            let mut rem = words * 8;
            while rem >= 64 {
                let v0 = v128_load(s as *const v128);
                let v1 = v128_load(s.add(16) as *const v128);
                let v2 = v128_load(s.add(32) as *const v128);
                let v3 = v128_load(s.add(48) as *const v128);
                v128_store(dw as *mut v128, v0);
                v128_store(dw.add(16) as *mut v128, v1);
                v128_store(dw.add(32) as *mut v128, v2);
                v128_store(dw.add(48) as *mut v128, v3);
                v128_store(dc as *mut v128, v0);
                v128_store(dc.add(16) as *mut v128, v1);
                v128_store(dc.add(32) as *mut v128, v2);
                v128_store(dc.add(48) as *mut v128, v3);
                // Prevent LLVM LoopIdiomRecognize from splitting back into 2x `memory.copy`.
                core::hint::black_box(());
                s = s.add(64);
                dw = dw.add(64);
                dc = dc.add(64);
                rem -= 64;
            }
            while rem >= 16 {
                let v = v128_load(s as *const v128);
                v128_store(dw as *mut v128, v);
                v128_store(dc as *mut v128, v);
                s = s.add(16);
                dw = dw.add(16);
                dc = dc.add(16);
                rem -= 16;
            }
            if rem >= 8 {
                let v = s.cast::<u64>().read_unaligned();
                dw.cast::<u64>().write_unaligned(v);
                dc.cast::<u64>().write_unaligned(v);
            }
            self.cmds.set_len(old + 2 + words);
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            wtm4[a..b].copy_from_slice(&tm4[a..b]);
            self.cmds.push(hdr);
            self.cmds.push(sz);
            push_tmem_packed(&mut self.cmds, &tm4[a..b]);
        }
    }

    /// Coalesce all pending `dirty_tmem` chunks against `self.worker_tmem` (respecting
    /// `worker_tmem_poison`), trim leading/trailing unchanged chunks per dirty span
    /// (plus an optional lower/upper TMEM boundary split), bulk-update `worker_tmem`, and
    /// emit minimal `PKT_TMEM_PATCH` packets piggybacking any dirty `tile_sizes` from `dirty_regs`.
    #[inline(never)]
    fn flush_dirty_tmem_slow(&mut self, rdp: &RdpState) {
        let (tm4, _) = rdp.tmem.as_chunks::<4>();
        let dirty = self.dirty_tmem;
        let dirty_words = self.dirty_tmem_words;
        self.dirty_tmem = [0u64; 8];
        self.dirty_tmem_words = 0;
        let poison = self.worker_tmem_poison;
        let no_poison = (poison[0]
            | poison[1]
            | poison[2]
            | poison[3]
            | poison[4]
            | poison[5]
            | poison[6]
            | poison[7])
            == 0;

        let bit_at = |idx: usize| -> bool { (dirty[idx >> 6] & (1u64 << (idx & 63))) != 0 };
        let poisoned_at = |idx: usize| -> bool { (poison[idx >> 6] & (1u64 << (idx & 63))) != 0 };

        let emit_span = |mut first4: usize, mut last4: usize, this: &mut Self| {
            let (wtm4, _) = this.worker_tmem.as_chunks_mut::<4>();
            #[cfg(target_endian = "little")]
            let eq4 = |idx: usize| -> bool {
                // SAFETY: `idx < 512`, `tm4` and `wtm4` have 512 `[u16; 4]` (8-byte) entries.
                unsafe {
                    tm4.as_ptr().add(idx).cast::<u64>().read_unaligned()
                        == wtm4.as_ptr().add(idx).cast::<u64>().read_unaligned()
                }
            };
            #[cfg(not(target_endian = "little"))]
            let eq4 = |idx: usize| -> bool { tm4[idx] == wtm4[idx] };

            while first4 < last4 && (no_poison || !poisoned_at(first4)) && eq4(first4) {
                first4 += 1;
            }
            while last4 > first4 && (no_poison || !poisoned_at(last4 - 1)) && eq4(last4 - 1) {
                last4 -= 1;
            }
            if first4 >= last4 {
                return;
            }

            let mut split_gap = None;
            if first4 < 256 && last4 > 256 {
                let mut lo_end = 256usize;
                let mut hi_start = 256usize;
                while lo_end > first4 && (no_poison || !poisoned_at(lo_end - 1)) && eq4(lo_end - 1)
                {
                    lo_end -= 1;
                }
                while hi_start < last4 && (no_poison || !poisoned_at(hi_start)) && eq4(hi_start) {
                    hi_start += 1;
                }
                if hi_start.saturating_sub(lo_end) >= 8 {
                    split_gap = Some((lo_end, hi_start));
                }
            }

            if let Some((lo_end, hi_start)) = split_gap {
                if first4 < lo_end {
                    this.push_tmem_patch_span(rdp, first4, lo_end, no_poison);
                }
                if hi_start < last4 {
                    this.push_tmem_patch_span(rdp, hi_start, last4, no_poison);
                }
            } else {
                this.push_tmem_patch_span(rdp, first4, last4, no_poison);
            }
        };

        // Extract contiguous runs from the 512-bit `dirty` mask (bridging <= 2 unpoisoned
        // clean chunks between adjacent `LoadTile`s where a 2-word header would cost more).
        let mut c = (dirty_words.trailing_zeros() as usize) << 6;
        while c < 512 {
            while c < 512 && (c & 63) == 0 && (dirty_words & (1u8 << (c >> 6))) == 0 {
                c += 64;
            }
            if c >= 512 {
                break;
            }
            let w = c >> 6;
            let shifted = dirty[w] >> (c & 63);
            if shifted == 0 {
                c = (w + 1) << 6;
                continue;
            }
            c += shifted.trailing_zeros() as usize;
            let run_start = c;
            // Advance across all-1 words quickly.
            loop {
                while c < 512 && (c & 63) == 0 && dirty[c >> 6] == u64::MAX {
                    c += 64;
                }
                while c < 512 && bit_at(c) {
                    let wi = c >> 6;
                    let rem = (!dirty[wi]) >> (c & 63);
                    if rem == 0 {
                        c = (wi + 1) << 6;
                    } else {
                        c += rem.trailing_zeros() as usize;
                    }
                }
                if no_poison && c + 1 < 512 && bit_at(c + 1) {
                    c += 1;
                } else if no_poison && c + 2 < 512 && bit_at(c + 2) {
                    c += 2;
                } else {
                    break;
                }
            }
            emit_span(run_start, c, self);
        }
    }

    #[inline]
    fn clear_pending_fb_tmem(&mut self) {
        self.pending_fb_tmem.clear();
        self.pending_tmem_poison = [0u64; 8];
        self.pending_fb_tmem_tiles = 0;
    }

    #[inline]
    fn snapshot_worker_regs(&mut self, rdp: &RdpState) {
        const P56: u64 = 0x00ff_ffff_ffff_ffff;
        for t in 0..8 {
            self.worker_regs[t] = rdp.tiles[t] & P56;
            self.worker_regs[8 + t] = rdp.tile_sizes[t];
        }
        self.worker_regs[16] = rdp.other_modes & P56;
        self.worker_regs[17] = rdp.combine & P56;
        self.worker_regs[18] = rdp.scissor & P56;
        self.worker_regs[19] = rdp.prim & P56;
        self.worker_regs[20] = u64::from(rdp.env);
        self.worker_regs[21] = u64::from(rdp.fog);
        self.worker_regs[22] = u64::from(rdp.blend);
        self.worker_regs[23] = u64::from(rdp.fill);
        self.worker_regs[24] = u64::from(rdp.prim_depth);
        self.worker_regs[25] = rdp.convert & P56;
        self.worker_regs[26] = rdp.key_gb & P56;
        self.worker_regs[27] = rdp.key_r & P56;
        self.worker_regs[28] = u64::from(rdp.mask_image);
        self.dirty_regs = 0;
    }

    #[inline(always)]
    fn mark_reg_dirty_bit(&mut self, bit: i32) {
        if bit >= 0 {
            self.dirty_regs |= 1u32 << (bit as u32);
            // Charge canonical batch words at guest queue time so batch cut points depend
            // strictly on guest RDP commands, never on host TMEM-patch absorption or rollback history.
            self.canonical_batch_words += 1;
        }
    }

    #[inline(always)]
    fn flush_dirty_regs(&mut self, rdp: &RdpState) {
        if self.dirty_regs != 0 {
            self.flush_dirty_regs_slow(rdp);
        }
    }

    #[inline(never)]
    fn flush_dirty_regs_slow(&mut self, rdp: &RdpState) {
        const P56: u64 = 0x00ff_ffff_ffff_ffff;
        let mut mask = self.dirty_regs;
        self.dirty_regs = 0;
        let max_words = mask.count_ones() as usize;
        let old = self.cmds.len();
        self.cmds.reserve(max_words);
        let mut written = 0usize;
        // SAFETY: `self.cmds` has spare capacity for `max_words` words; at most one word is
        // written per set bit in `mask`.
        unsafe {
            let dst = self.cmds.as_mut_ptr().add(old);
            while mask != 0 {
                let idx = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let (cur, word) = match idx {
                    0..=7 => {
                        let v = rdp.tiles[idx] & P56;
                        (v, (0x35u64 << 56) | v)
                    }
                    8..=15 => {
                        let t = idx - 8;
                        let sz = rdp.tile_sizes[t];
                        let slo = sz & 0xfff;
                        let shi = (sz >> 12) & 0xfff;
                        let tlo = (sz >> 24) & 0xfff;
                        let thi = (sz >> 36) & 0xfff;
                        let w = (0x32u64 << 56)
                            | (slo << 44)
                            | (tlo << 32)
                            | ((t as u64) << 24)
                            | (shi << 12)
                            | thi;
                        (sz, w)
                    }
                    16 => { let v = rdp.other_modes & P56; (v, (0x2fu64 << 56) | v) }
                    17 => { let v = rdp.combine & P56; (v, (0x3cu64 << 56) | v) }
                    18 => { let v = rdp.scissor & P56; (v, (0x2du64 << 56) | v) }
                    19 => { let v = rdp.prim & P56; (v, (0x3au64 << 56) | v) }
                    20 => { let v = u64::from(rdp.env); (v, (0x3bu64 << 56) | v) }
                    21 => { let v = u64::from(rdp.fog); (v, (0x38u64 << 56) | v) }
                    22 => { let v = u64::from(rdp.blend); (v, (0x39u64 << 56) | v) }
                    23 => { let v = u64::from(rdp.fill); (v, (0x37u64 << 56) | v) }
                    24 => { let v = u64::from(rdp.prim_depth); (v, (0x2eu64 << 56) | v) }
                    25 => { let v = rdp.convert & P56; (v, (0x2cu64 << 56) | v) }
                    26 => { let v = rdp.key_gb & P56; (v, (0x2au64 << 56) | v) }
                    27 => { let v = rdp.key_r & P56; (v, (0x2bu64 << 56) | v) }
                    _ => { let v = u64::from(rdp.mask_image); (v, (0x3eu64 << 56) | v) }
                };
                if self.worker_regs[idx] != cur {
                    self.worker_regs[idx] = cur;
                    *dst.add(written) = word;
                    written += 1;
                }
            }
            self.cmds.set_len(old + written);
        }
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

    #[inline]
    fn refresh_gpu_fb_bounds(&mut self) {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &slot in &self.gpu_fb_targets {
            if slot.valid {
                lo = lo.min(slot.base);
                hi = hi.max(slot.end);
            }
        }
        self.gpu_fb_lo = lo;
        self.gpu_fb_hi = hi;
    }

    fn record_gpu_fb(
        &mut self,
        base: usize,
        width: u32,
        emul_rows: u32,
        present_rows: u32,
        full_clear: bool,
    ) {
        let new_end = base.saturating_add((width as usize) * (emul_rows as usize) * 2);
        if full_clear {
            let b32 = base as u32;
            if let Some(pos) = self.gpu_invalidated_bases[..self.gpu_invalidated_len]
                .iter()
                .position(|&(x, inv_end)| x == b32 && new_end >= inv_end)
            {
                self.gpu_invalidated_len -= 1;
                self.gpu_invalidated_bases[pos] = self.gpu_invalidated_bases[self.gpu_invalidated_len];
            }
        }
        Self::record_target_slot(&mut self.gpu_fb_targets, base, width, emul_rows);
        self.refresh_gpu_fb_bounds();
        Self::record_target_slot(&mut self.gpu_present_targets, base, width, present_rows);
    }

    fn evict_gpu_fb_hint(&mut self, base: usize) {
        let mut changed = false;
        for slot in &mut self.gpu_fb_targets {
            if slot.valid && slot.base == base {
                slot.valid = false;
                changed = true;
            }
        }
        if changed {
            self.refresh_gpu_fb_bounds();
        }
    }

    fn evict_gpu_fb(&mut self, base: usize) {
        self.evict_gpu_fb_hint(base);
        for slot in &mut self.gpu_present_targets {
            if slot.valid && slot.base == base {
                slot.valid = false;
            }
        }
    }

    #[cold]
    #[inline(never)]
    pub fn invalidate_gpu_fb_range(&mut self, addr: usize, len: usize) {
        if !self.gpu_mode || len == 0 {
            return;
        }
        let end = addr.saturating_add(len);
        let mut changed = false;
        for slot in &mut self.gpu_fb_targets {
            if slot.valid && ranges_overlap(addr, end, slot.base, slot.end) {
                slot.valid = false;
                changed = true;
            }
        }
        if changed {
            self.refresh_gpu_fb_bounds();
        }
        let mut bases = [(0usize, 0usize); 8];
        let mut count = 0usize;
        for slot in &mut self.gpu_present_targets {
            if slot.valid && addr <= slot.base && end >= slot.end {
                slot.valid = false;
                bases[count] = (slot.base, slot.end);
                count += 1;
            }
        }
        for &(b, e) in &bases[..count] {
            self.push_gpu_invalidated(b, e);
        }
    }

    /// Scan presentation-only `gpu_present_targets` against `dirty` and invalidate any target
    /// whose entire interior presentable span was overwritten by host CPU/DMA/SW-RDP writes
    /// (full-span policy: full CPU-drawn splash/blank frames fall back to VI scanout while
    /// partial writes on live GPU frames keep displaying the live GPU FBO).
    #[cold]
    #[inline(never)]
    fn scan_present_invalidated(&mut self, dirty: &crate::pages::DirtyPages) {
        if !self.gpu_mode {
            return;
        }
        let mut bases = [(0usize, 0usize); 8];
        let mut count = 0usize;
        for slot in &mut self.gpu_present_targets {
            if !slot.valid {
                continue;
            }
            if dirty.all_gpu_written_in_range(slot.base, slot.end) {
                slot.valid = false;
                bases[count] = (slot.base, slot.end);
                count += 1;
            }
        }
        for &(b, e) in &bases[..count] {
            self.push_gpu_invalidated(b, e);
            dirty.clear_gpu_written_range(b, e);
        }
    }

    /// Poll one pending invalidated GPU presentation target base (`u32::MAX` when empty).
    /// Presentation-only: never mutates emulation state.
    pub(crate) fn poll_gpu_invalidated(&mut self, dirty: &crate::pages::DirtyPages) -> u32 {
        self.scan_present_invalidated(dirty);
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

    /// Find a live closed GPU RGBA5551 color target containing `vram_addr`, preferring the
    /// largest `base <= vram_addr` so tightly-packed triple buffers resolve to the exact target.
    /// Presentation-only: used solely for closed-target `PKT_FB_TO_TMEM` display hints.
    fn find_closed_gpu_fb(&self, vram_addr: usize) -> Option<GpuFbTarget> {
        let mut best: Option<GpuFbTarget> = None;
        for &slot in &self.gpu_fb_targets {
            if slot.valid && vram_addr >= slot.base && vram_addr < slot.end {
                if best.map_or(true, |b| slot.base >= b.base) {
                    best = Some(slot);
                }
            }
        }
        best
    }

    /// Parse an RGBA5551 `LoadBlock` (`0x33`, stride 0) or `LoadTile` (`0x34`) into
    /// `(is_block, tile, ti_width, tmem_off_words, tmem_stride_words, vram_addr, width, height, dxt, sz)`.
    fn parse_fb_to_tmem(
        rdp: &RdpState,
        op: u8,
        w0: u32,
        w1: u32,
    ) -> Option<(bool, usize, u32, u32, u32, usize, u32, u32, u32, u64)> {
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
        if is_block && tmem_stride_words != 0 {
            return None;
        }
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
        let sz = sizes_of((slo << 12) | tlo, (shi << 12) | thi);
        Some((is_block, tile, ti_width, tmem_off_words, tmem_stride_words, vram_addr, width, height, dxt, sz))
    }

    fn fb_to_tmem_span_u16(
        is_block: bool,
        tmem_stride_words: u32,
        width: u32,
        height: u32,
    ) -> usize {
        if is_block || tmem_stride_words == 0 {
            (width as usize).min(2048)
        } else {
            ((height as usize) * (width as usize).max(tmem_stride_words as usize)).min(2048)
        }
    }

    fn encode_fb_to_tmem_pkt(
        rdp_tex_image: u64,
        w0: u32,
        w1: u32,
        fb: GpuFbTarget,
        is_block: bool,
        hint: bool,
        tile: usize,
        ti_width: u32,
        tmem_off_words: u32,
        tmem_stride_words: u32,
        vram_addr: usize,
        width: u32,
        height: u32,
        dxt: u32,
        sz: u64,
    ) -> [u64; FB_TO_TMEM_WORDS] {
        let hdr = (PKT_FB_TO_TMEM << 62)
            | (u64::from(is_block) << 61)
            | if hint { PKT_FB_TO_TMEM_HINT } else { 0 }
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
        [hdr, sz, dims, size_dxt, rdp_tex_image, raw_cmd]
    }

    /// Build a deterministic `PKT_FB_TO_TMEM` packet (no hint bit) for a texture load
    /// overlapping the currently OPEN batch. Uses ONLY guest RDP state and open batch
    /// geometry (never `gpu_fb_targets` or `gpu_known_z_bases`).
    #[cold]
    #[inline(never)]
    fn try_build_open_fb_to_tmem(
        &mut self,
        rdp: &mut RdpState,
        op: u8,
        w0: u32,
        w1: u32,
        load_lo: usize,
        load_hi: usize,
    ) -> Option<[u64; FB_TO_TMEM_WORDS]> {
        if !self.active || self.batch_started_as_z_clear || self.c_base == self.z_base {
            return None;
        }
        if self.has_z && ranges_overlap(load_lo, load_hi, self.active_z_lo, self.active_z_hi) {
            return None;
        }
        let (is_block, tile, ti_width, tmem_off_words, tmem_stride_words, vram_addr, width, height, dxt, sz) =
            Self::parse_fb_to_tmem(rdp, op, w0, w1)?;
        if vram_addr < self.c_base || vram_addr >= self.c_end {
            return None;
        }
        if rdp.tile_sizes[tile] != sz {
            rdp.tile_sizes[tile] = sz;
            rdp.scratch.invalidate_tile(tile);
        }
        self.worker_regs[8 + tile] = sz;
        self.dirty_regs &= !(1u32 << (8 + tile));
        // Expand guarded rows to cover any R2T source rows read from `c_base..c_end`, so a later
        // CPU/DMA write to those source rows syncs before mutating them (required for Host replay).
        let row_bytes = (self.fb_w as usize) * 2;
        if row_bytes != 0 && load_hi > self.c_base && load_lo < self.c_end {
            let ov_lo = load_lo.max(self.c_base) - self.c_base;
            let ov_hi = load_hi.min(self.c_end) - self.c_base;
            let r0 = (ov_lo / row_bytes) as u32;
            let r1 = (ov_hi.div_ceil(row_bytes) as u32).min(self.batch_rows);
            self.expand_gpu_drawn_rows(r0, r1);
        }
        let fb = GpuFbTarget {
            base: self.c_base,
            end: self.c_end,
            width: self.fb_w,
            valid: true,
        };
        let span = Self::fb_to_tmem_span_u16(is_block, tmem_stride_words, width, height);
        Self::poison_tmem_span(&mut self.worker_tmem_poison, tmem_off_words as usize, span);
        Some(Self::encode_fb_to_tmem_pkt(
            rdp.tex_image,
            w0,
            w1,
            fb,
            is_block,
            false,
            tile,
            ti_width,
            tmem_off_words,
            tmem_stride_words,
            vram_addr,
            width,
            height,
            dxt,
            sz,
        ))
    }

    /// Build a display-only `PKT_FB_TO_TMEM` hint packet (bit 60 set) when a texture load
    /// reads from a closed GPU ColorTarget in `gpu_fb_targets`. Never mutates `rdp` state
    /// (the caller has already executed the canonical software `tmem::load` / `tmem::load_range`).
    /// Returns `(packet, tile, tmem_off_words, span_u16)`.
    #[cold]
    #[inline(never)]
    fn try_build_closed_fb_to_tmem_hint(
        &self,
        rdp: &RdpState,
        op: u8,
        w0: u32,
        w1: u32,
    ) -> Option<([u64; FB_TO_TMEM_WORDS], usize, usize, usize)> {
        let (is_block, tile, ti_width, tmem_off_words, tmem_stride_words, vram_addr, width, height, dxt, sz) =
            Self::parse_fb_to_tmem(rdp, op, w0, w1)?;
        let fb = self.find_closed_gpu_fb(vram_addr)?;
        let span = Self::fb_to_tmem_span_u16(is_block, tmem_stride_words, width, height);
        let pkt = Self::encode_fb_to_tmem_pkt(
            rdp.tex_image,
            w0,
            w1,
            fb,
            is_block,
            true,
            tile,
            ti_width,
            tmem_off_words,
            tmem_stride_words,
            vram_addr,
            width,
            height,
            dxt,
            sz,
        );
        Some((pkt, tile, tmem_off_words as usize, span))
    }

    /// Invalidate worker state (called on snapshot/checkpoint restore or enable toggle).
    #[cold]
    #[inline(never)]
    pub fn invalidate(&mut self) {
        self.active = false;
        self.need_sync = false;
        self.sync_is_readback = false;
        self.want_push = false;
        self.need_init_fb = false;
        self.no_new_batch = false;
        self.worker_tmem_valid = false;
        self.worker_tmem_poison = [0u64; 8];
        self.dirty_tmem = [0u64; 8];
        self.dirty_tmem_words = 0;
        self.dirty_regs = 0;
        self.c_base = 0;
        self.c_end = 0;
        self.active_c_lo = 0;
        self.active_c_hi = 0;
        self.active_z_lo = 0;
        self.active_z_hi = 0;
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
        self.gpu_fb_lo = usize::MAX;
        self.gpu_fb_hi = 0;
        self.gpu_present_targets = [GpuFbTarget::default(); 8];
        self.gpu_invalidated_len = 0;
        self.gpu_known_z_len = 0;
        self.batch_has_color_draw = false;
        self.batch_starts_full_clear = false;
        self.batch_started_as_z_clear = false;
        self.batch_fill_color = 0;
        self.batch_max_row = 0;
        self.drawn_y_lo = 0;
        self.drawn_y_hi = 0;
        self.post_clear_y_lo = u32::MAX;
        self.post_clear_y_hi = 0;
        self.canonical_batch_words = 0;
        self.cancelled_on_host = false;
        self.pending_prefix_words = (0, 0);
        self.clear_pending_fb_tmem();
    }

    #[inline(never)]
    fn update_active_ranges(&mut self) {
        let row_bytes = (self.fb_w as usize) * 2;
        if self.gpu_mode {
            let lo_off = (self.drawn_y_lo as usize) * row_bytes;
            let hi_off = (self.drawn_y_hi as usize) * row_bytes;
            self.active_c_lo = self.c_base + lo_off;
            self.active_c_hi = self.c_base + hi_off;
            self.active_z_lo = self.z_base + lo_off;
            self.active_z_hi = self.z_base + hi_off;
        } else {
            let y_off = (self.batch_y_lo as usize) * row_bytes;
            self.active_c_lo = self.c_base + y_off;
            self.active_c_hi = self.c_end;
            self.active_z_lo = self.z_base + y_off;
            self.active_z_hi = self.z_end;
        }
    }

    #[inline(always)]
    fn expand_gpu_drawn_rows(&mut self, y0: u32, y1: u32) {
        if y0 < self.drawn_y_lo || y1 > self.drawn_y_hi {
            self.drawn_y_lo = self.drawn_y_lo.min(y0);
            self.drawn_y_hi = self.drawn_y_hi.max(y1);
            self.update_active_ranges();
        }
    }

    /// True if `rdp_step_chunk` must yield to JS (`SYNC_BARRIER` or `PUSH_CHUNK`).
    #[inline(always)]
    pub fn needs_yield(&self) -> bool {
        self.need_sync || self.want_push
    }

    /// True if `[addr, addr + len)` overlaps the active worker-owned FB or ZB.
    #[inline(always)]
    pub fn overlaps(&self, addr: usize, len: usize) -> bool {
        if !self.active || len == 0 {
            return false;
        }
        let end = addr.saturating_add(len);
        ranges_overlap(addr, end, self.active_c_lo, self.active_c_hi)
            || (self.has_z && ranges_overlap(addr, end, self.active_z_lo, self.active_z_hi))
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
        self.pending_prefix_words = (0, 0);
        self.want_push = false;
        self.need_init_fb = false;
        self.has_saved_tmem = false;
    }

    #[inline(always)]
    fn compute_present_rows(&self, emul_rows: u32, ram_len: usize) -> u32 {
        let base_rows = self.batch_rows.max(emul_rows);
        let with_overscan = if base_rows >= 200 && base_rows < 240 {
            (base_rows + 16).min(240)
        } else {
            base_rows
        };
        let row_bytes = (self.fb_w as usize) * 2;
        if row_bytes == 0 || self.c_base >= ram_len {
            return emul_rows;
        }
        let max_fit = ((ram_len - self.c_base) / row_bytes) as u32;
        with_overscan.min(max_fit).max(emul_rows)
    }

    /// Reconcile presentation-only host-overwrite tracking for a completed GPU color batch.
    #[cold]
    #[inline(never)]
    fn reconcile_gpu_present_clear(
        &mut self,
        dirty: &crate::pages::DirtyPages,
        c_base: usize,
        fb_w: u32,
        rows: u32,
        present_rows: u32,
        full_clear: bool,
        evict_invalidated_on_clear: bool,
    ) {
        let row_bytes = (fb_w as usize) * 2;
        let clear_end = c_base.saturating_add(row_bytes * (rows as usize));
        let present_end = c_base.saturating_add(row_bytes * (present_rows as usize));
        if full_clear {
            self.scan_present_invalidated(dirty);
            let prev_end = self
                .gpu_present_targets
                .iter()
                .find(|s| s.valid && s.base == c_base)
                .map_or(0, |s| s.end)
                .max(
                    self.gpu_invalidated_bases[..self.gpu_invalidated_len]
                        .iter()
                        .find(|&&(b, _)| b == c_base as u32)
                        .map_or(0, |&(_, e)| e),
                );
            if clear_end >= prev_end {
                dirty.clear_gpu_written_range(c_base, clear_end);
                if evict_invalidated_on_clear {
                    let b32 = c_base as u32;
                    if let Some(pos) = self.gpu_invalidated_bases[..self.gpu_invalidated_len]
                        .iter()
                        .position(|&(x, inv_end)| x == b32 && clear_end >= inv_end)
                    {
                        self.gpu_invalidated_len -= 1;
                        self.gpu_invalidated_bases[pos] =
                            self.gpu_invalidated_bases[self.gpu_invalidated_len];
                    }
                }
            }
        } else {
            let existing = self
                .gpu_present_targets
                .iter()
                .any(|s| s.valid && s.base == c_base);
            if !existing && dirty.all_gpu_written_in_range(c_base, present_end) {
                self.push_gpu_invalidated(c_base, present_end);
                dirty.clear_gpu_written_range(c_base, present_end);
            }
        }
    }

    /// Called by host JS after GPU/worker sync completes, updating presentation-only
    /// host-overwrite tracking without ever mutating guest emulation state.
    #[inline(never)]
    pub(crate) fn finish_sync_with_host(
        &mut self,
        dirty: &crate::pages::DirtyPages,
        ram_len: usize,
    ) {
        if self.gpu_mode && self.active && self.batch_has_color_draw && !self.cancelled_on_host {
            let rows = self.batch_max_row.clamp(1, self.batch_rows);
            let present_rows = self.compute_present_rows(rows, ram_len);
            self.reconcile_gpu_present_clear(
                dirty,
                self.c_base,
                self.fb_w,
                rows,
                present_rows,
                self.batch_starts_full_clear,
                false,
            );
        }
        self.finish_sync_inner(ram_len);
    }

    /// Called by host JS or tests after workers have merged strips back.
    pub fn finish_sync(&mut self) {
        self.finish_sync_inner(usize::MAX);
    }

    #[inline(never)]
    fn finish_sync_inner(&mut self, ram_len: usize) {
        if self.gpu_mode && self.active {
            self.gpu_batches_flushed = self.gpu_batches_flushed.wrapping_add(1);
            if self.batch_has_color_draw && !self.cancelled_on_host {
                let rows = self.batch_max_row.clamp(1, self.batch_rows);
                let present_rows = self.compute_present_rows(rows, ram_len);
                self.record_gpu_fb(
                    self.c_base,
                    self.fb_w,
                    rows,
                    present_rows,
                    self.batch_starts_full_clear,
                );
            }
        }
        self.active = false;
        self.need_sync = false;
        self.sync_is_readback = false;
        self.want_push = false;
        self.need_init_fb = false;
        self.has_saved_tmem = false;
        self.batch_has_color_draw = false;
        self.batch_starts_full_clear = false;
        self.batch_started_as_z_clear = false;
        self.batch_fill_color = 0;
        self.batch_max_row = 0;
        self.drawn_y_lo = 0;
        self.drawn_y_hi = 0;
        self.post_clear_y_lo = u32::MAX;
        self.post_clear_y_hi = 0;
        self.canonical_batch_words = 0;
        self.cancelled_on_host = false;
        self.c_base = 0;
        self.c_end = 0;
        self.active_c_lo = 0;
        self.active_c_hi = 0;
        self.active_z_lo = 0;
        self.active_z_hi = 0;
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
        self.dirty_regs = 0;
        self.pending_prefix_words = (0, 0);
        self.cmds.clear();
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
    #[cold]
    #[inline(never)]
    pub(crate) fn cancel_on_host_with_dirty(
        &mut self,
        rdp: &mut RdpState,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
    ) -> Result<(), ()> {
        let was_gpu_active = self.gpu_mode && self.active;
        let replay_color = was_gpu_active && self.batch_has_color_draw;
        let c_base = self.c_base;
        let fb_w = self.fb_w;
        let rows = self.batch_max_row.clamp(1, self.batch_rows.max(1));
        let present_rows = if replay_color {
            self.compute_present_rows(rows, ram.len())
        } else {
            0
        };
        let full_clear = self.batch_starts_full_clear;
        if was_gpu_active {
            self.gpu_readback_count = self.gpu_readback_count.wrapping_add(1);
        }
        let mut out = Run::default();
        self.cancel_tiny_batch_on_host(rdp, ram, &mut out)?;
        for &(lo, hi) in out.finish().dirty_ranges() {
            if was_gpu_active {
                dirty.mark_gpu_replay_range(lo, hi - lo);
            } else {
                dirty.mark_range(lo, hi - lo);
            }
        }
        if replay_color {
            self.reconcile_gpu_present_clear(dirty, c_base, fb_w, rows, present_rows, full_clear, true);
            Self::record_target_slot(&mut self.gpu_present_targets, c_base, fb_w, present_rows);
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
        // Flush any deferred TMEM patches (e.g., loads queued after the last draw) into
        // `self.cmds` so chronological replay restores exact `rdp.tmem` (including loads
        // following an open-target `PKT_FB_TO_TMEM`).
        if self.has_dirty_tmem() {
            self.flush_dirty_tmem(rdp);
            self.worker_tmem_valid = false;
        }
        // Preserve exact final Host register words (including unused top opcode bits 63..62,
        // which `self.cmds` clears for packet tagging and `RdpState::hash_into` hashes).
        let final_regs = rdp.state_regs_array();
        if self.has_saved_tmem {
            *std::sync::Arc::make_mut(&mut rdp.tmem) = *self.saved_tmem;
            rdp.scratch.invalidate_tmem();
            self.worker_tmem_valid = false;
            self.clear_dirty_tmem();
        }
        let mut scratch = rdp
            .scratch
            .span
            .take()
            .unwrap_or_else(|| Box::new(SpanScratch::new()));
        let mut dummy_out = Run::default();
        let total_words = self.cmds.len();
        let (prefix_lo, prefix_hi) = self.pending_prefix_words;
        let mut i = 0usize;
        let mut res = Ok(());
        while i < total_words {
            if i == prefix_lo && prefix_hi > prefix_lo && prefix_hi <= total_words {
                // Skip the entire display-only `pending_fb_tmem` prefix (hints, trailing patches,
                // and tile-size restores): `PKT_INIT_STATE` + `saved_tmem` already hold exact
                // canonical `rdp.tmem` and `rdp.tile_sizes` at batch open.
                i = prefix_hi;
                continue;
            }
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
                    // @ref LLP 0001#d5
                    // @ref LLP 0004#d2
                    match apply_tmem_patch_pkt(rdp, &self.cmds, i) {
                        Ok(step) => {
                            self.worker_tmem_valid = false;
                            i += step;
                        }
                        Err(()) => {
                            res = Err(());
                            break;
                        }
                    }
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
                    if (hdr & PKT_FB_TO_TMEM_HINT) != 0 {
                        // Display-only closed-target R2T hint: preceding canonical `PKT_TMEM_PATCH`
                        // (or `PKT_INIT_STATE`) already populated exact Host `rdp.tmem`.
                        i += FB_TO_TMEM_WORDS;
                        continue;
                    }
                    let saved_ti = rdp.tex_image;
                    rdp.tex_image = self.cmds[i + 4];
                    let raw_cmd = self.cmds[i + 5];
                    let mode = if ((hdr >> 61) & 1) != 0 {
                        TmemMode::Block
                    } else {
                        TmemMode::Tile
                    };
                    if tmem::load(rdp, ram, mode, (raw_cmd >> 32) as u32, raw_cmd as u32).is_err() {
                        rdp.tex_image = saved_ti;
                        res = Err(());
                        break;
                    }
                    rdp.tex_image = saved_ti;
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
            // Keep `gpu_present_targets` alive because the WebGL2 adapter executes and retains
            // the GPU FBO before calling Host readback replay; evict only the R2T hint slot so
            // subsequent loads see freshly materialized RDRAM unless a later GPU draw re-registers it.
            self.evict_gpu_fb_hint(self.c_base);
            self.cancelled_on_host = true;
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
        let mut bypassed_full_clear = false;
        let (load_lo, load_hi) = match tmem_load_rdram_range(rdp, op, w0, w1, ram.len()) {
            None => {
                self.sync_is_readback = true;
                return Ok(false);
            }
            Some((lo, hi)) => {
                if self.overlaps(lo, hi.saturating_sub(lo)) {
                    let (c_lo, c_hi) = (self.active_c_lo, self.active_c_hi);
                    let overlaps_c = ranges_overlap(lo, hi, c_lo, c_hi);
                    let overlaps_z = self.has_z && ranges_overlap(lo, hi, self.active_z_lo, self.active_z_hi);
                    if self.gpu_mode && overlaps_z && !overlaps_c {
                        // In GPU mode the Z-buffer lives only in WebGL2's depth renderbuffer (Z-clears
                        // never materialize RDRAM), so a texture load reading only the open Z-buffer
                        // (e.g., Conker's per-frame 292x1 Z-row probe) closes the GPU batch cleanly
                        // without a futile full-scene Host software readback; @ref LLP 0004#d9
                        self.sync_is_readback = false;
                        return Ok(false);
                    }
                    let untouched_by_post_clear = self.post_clear_y_lo >= self.post_clear_y_hi || {
                        let rb = (self.fb_w as usize) * 2;
                        let pc_lo = self.c_base + (self.post_clear_y_lo as usize) * rb;
                        let pc_hi = self.c_base + (self.post_clear_y_hi as usize) * rb;
                        !ranges_overlap(lo, hi, pc_lo, pc_hi)
                    };
                    if self.gpu_mode
                        && overlaps_c
                        && !overlaps_z
                        && self.batch_starts_full_clear
                        && !self.has_z
                        && !self.batch_started_as_z_clear
                        && untouched_by_post_clear
                        && ram_matches_fill_color(ram, lo.max(c_lo), hi.min(c_hi), self.batch_fill_color)
                    {
                        // Every overlapping byte was touched only by the initial full-color FillRect
                        // and Host RDRAM already equals its exact big-endian pixel pattern.
                        bypassed_full_clear = true;
                    } else {
                        if self.gpu_mode
                            && self.canonical_batch_words + (2 + TMEM_PACKED_WORDS) + FB_TO_TMEM_WORDS
                                <= MAX_BATCH_CMD_WORDS
                        {
                            if let Some(pkt) = self.try_build_open_fb_to_tmem(rdp, op, w0, w1, lo, hi) {
                                // Flush pending CPU TMEM loads + `SetTile` before emitting `PKT_FB_TO_TMEM`
                                // so both GPU and `cancel_tiny_batch_on_host` replay in exact order.
                                self.flush_dirty_tmem(rdp);
                                self.flush_dirty_regs(rdp);
                                self.cmds.extend_from_slice(&pkt);
                                self.canonical_batch_words += FB_TO_TMEM_WORDS;
                                out.cmds += 1;
                                return Ok(true);
                            }
                        }
                        self.sync_is_readback = true;
                        return Ok(false);
                    }
                }
                (lo, hi)
            }
        };
        let extra_hint_words = if self.gpu_mode && (op == 0x33 || op == 0x34) {
            FB_TO_TMEM_WORDS
        } else {
            0
        };
        if self.canonical_batch_words + 4 + TMEM_PACKED_WORDS + extra_hint_words
            > MAX_BATCH_CMD_WORDS
            || (!self.gpu_mode
                && self.batch_bytes_sent
                    + (self.cmds.len()
                        + (self.dirty_regs.count_ones() as usize)
                        + 4
                        + TMEM_PACKED_WORDS)
                        * 8
                    > MAX_BATCH_CMD_BYTES)
        {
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
        let (raw_first4, raw_last4) = tmem::load_range(rdp, ram, mode, w0, w1)?;
        self.canonical_batch_words += 2 + (raw_last4 - raw_first4) + extra_hint_words;
        out.cmds += 1;
        let tile = ((w1 >> 24) & 7) as usize;
        if rdp.tile_sizes[tile] != self.worker_regs[8 + tile] {
            self.dirty_regs |= 1u32 << (8 + tile);
        } else {
            self.dirty_regs &= !(1u32 << (8 + tile));
        }
        self.mark_dirty_tmem_range(raw_first4, raw_last4);
        if self.gpu_mode
            && !bypassed_full_clear
            && op != 0x30
            && ((rdp.tex_image >> 51) & 0x1f) == 2
            && load_lo < load_hi
            && load_lo >= self.gpu_fb_lo
            && load_lo < self.gpu_fb_hi
        {
            if let Some((pkt, _tile, off_u16, span_u16)) =
                self.try_build_closed_fb_to_tmem_hint(rdp, op, w0, w1)
            {
                // Flush canonical CPU TMEM patches BEFORE the display-only closed-target hint
                // so GPU applies the live FBO texels on top while Host replay skips the hint.
                self.flush_dirty_tmem(rdp);
                Self::poison_tmem_span(&mut self.worker_tmem_poison, off_u16, span_u16);
                self.cmds.extend_from_slice(&pkt);
            }
        }
        Ok(true)
    }

    /// Zero-copy fast path for active batches with `have == 0`: handles NOPs, `Set_Tex_Image`,
    /// TMEM uploads, hot 1-word register ops, and full triangles/rectangles directly from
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
        let mut cycle = (rdp.other_modes >> 52) & 3;
        let mut uses_z = cycle < 2 && (rdp.other_modes & 0x30) != 0;
        let color_ok = rdp.color_image == self.color_image;
        let gpu_mode = self.gpu_mode;
        let mut cmds_count = out.cmds;
        let mut prims = rdp.prims;
        let mut canon = self.canonical_batch_words;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        let hdr_mask = core::arch::wasm32::u64x2(!(3u64 << 62), u64::MAX);

        while p < total_w && !self.want_push {
            // Peek opcode byte directly before paying a full 64-bit big-endian byte swap.
            // SAFETY: `p < total_w == words.len()`.
            let raw_bytes = unsafe { *words.get_unchecked(p) };
            let op = raw_bytes[0] & 0x3f;
            if matches!(op, 0x00 | 0x26 | 0x27 | 0x28) {
                cmds_count += 1;
                p += 1;
                continue;
            }
            let w0_64 = u64::from_be_bytes(raw_bytes);
            match op {
                0x3d => {
                    cmds_count += 1;
                    rdp.tex_image = w0_64;
                    p += 1;
                }
                0x08..=0x0f | 0x24 | 0x25 | 0x36 => {
                    let is_tri = op <= 0x0f;
                    let need = if is_tri {
                        4 + (((op & 1) as usize) << 1)
                            + (((op & 2) as usize) << 2)
                            + (((op & 4) as usize) << 1)
                    } else if op == 0x36 {
                        1
                    } else {
                        2
                    };
                    if p + need > total_w || !color_ok || canon + need > MAX_BATCH_CMD_WORDS {
                        break;
                    }
                    if !gpu_mode {
                        let dirty_n = self.dirty_regs.count_ones() as usize;
                        let tmem_n = if self.dirty_tmem_words != 0 {
                            2 + TMEM_PACKED_WORDS
                        } else {
                            0
                        };
                        if self.batch_bytes_sent
                            + (self.cmds.len() + dirty_n + tmem_n + need) * 8
                            > MAX_BATCH_CMD_BYTES
                        {
                            break;
                        }
                    }
                    let w0 = (w0_64 >> 32) as u32;
                    let w1 = w0_64 as u32;
                    let (yh, yl) = if is_tri {
                        (sext14(w1), sext14(w0))
                    } else {
                        (
                            (w1 & 0xfff) as i32,
                            ((w0 & 0xfff) as i32) | if cycle >= 2 { 3 } else { 0 },
                        )
                    };
                    let min_line = yh.max(sc_ylo) >> 2;
                    let max_line = (yl - 1).min(sc_yhi - 1) >> 2;
                    let empty = max_line < min_line;
                    let last_line = if empty { -1 } else { max_line.min(min_line + 1022) };
                    if !empty
                        && (min_line < self.batch_y_lo as i32
                            || (last_line as u32) >= self.batch_rows
                            || (uses_z && (!self.has_z || rdp.mask_image != self.mask_image)))
                    {
                        break;
                    }
                    if self.dirty_tmem_words != 0 {
                        self.flush_dirty_tmem_slow(rdp);
                    }
                    if self.dirty_regs != 0 {
                        self.flush_dirty_regs_slow(rdp);
                    }
                    cmds_count += 1;
                    prims = prims.wrapping_add(1);
                    canon += need;
                    let old = self.cmds.len();
                    self.cmds.reserve(need);
                    // SAFETY: `self.cmds` has spare capacity for `need` words and `p + need <= total_w`.
                    unsafe {
                        let dst = self.cmds.as_mut_ptr().add(old);
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        {
                            use core::arch::wasm32::{i8x16_shuffle, v128, v128_and, v128_load, v128_store};
                            if need == 1 {
                                *dst = w0_64 & !(3u64 << 62);
                            } else {
                                // `need` is always even (2, 4, 6, 12, 14, 20, 22): byte-swap 2 `u64`s
                                // per SIMD128 `REV64` shuffle directly from big-endian RDRAM into `cmds`.
                                let src = words.as_ptr().add(p).cast::<u8>();
                                let v0 = v128_load(src as *const v128);
                                let sw0 = i8x16_shuffle::<
                                    7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                >(v0, v0);
                                v128_store(dst as *mut v128, v128_and(sw0, hdr_mask));
                                let mut k = 2usize;
                                while k + 4 <= need {
                                    let va = v128_load(src.add(k * 8) as *const v128);
                                    let vb = v128_load(src.add((k + 2) * 8) as *const v128);
                                    let sa = i8x16_shuffle::<
                                        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                    >(va, va);
                                    let sb = i8x16_shuffle::<
                                        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                    >(vb, vb);
                                    v128_store(dst.add(k) as *mut v128, sa);
                                    v128_store(dst.add(k + 2) as *mut v128, sb);
                                    k += 4;
                                }
                                if k < need {
                                    let va = v128_load(src.add(k * 8) as *const v128);
                                    let sa = i8x16_shuffle::<
                                        7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8,
                                    >(va, va);
                                    v128_store(dst.add(k) as *mut v128, sa);
                                }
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
                        if gpu_mode && op != 0x36 {
                            self.queued_draws += 1;
                            let y0 = min_line as u32;
                            let y1 = (last_line as u32) + 1;
                            self.expand_gpu_drawn_rows(y0, y1);
                            self.post_clear_y_lo = self.post_clear_y_lo.min(y0);
                            self.post_clear_y_hi = self.post_clear_y_hi.max(y1);
                            self.batch_has_color_draw = true;
                            self.batch_max_row = self.batch_max_row.max(y1);
                        } else {
                            self.record_active_draw(
                                op,
                                cycle,
                                self.c_base,
                                (rdp.mask_image & 0x00ff_ffff) as usize,
                                min_line,
                                last_line,
                            );
                        }
                    }
                    p += need;
                }
                0x30 | 0x33 | 0x34 => {
                    out.cmds = cmds_count;
                    rdp.prims = prims;
                    self.canonical_batch_words = canon;
                    let w0 = (w0_64 >> 32) as u32;
                    let w1 = w0_64 as u32;
                    let ok = self.drain_active_tmem_upload(rdp, ram, op, w0, w1, out);
                    cmds_count = out.cmds;
                    canon = self.canonical_batch_words;
                    if !ok? {
                        break;
                    }
                    p += 1;
                }
                0x35 => {
                    cmds_count += 1;
                    let tile = ((w0_64 >> 24) & 7) as usize;
                    if rdp.tiles[tile] != w0_64 {
                        rdp.tiles[tile] = w0_64;
                        rdp.scratch.invalidate_tile(tile);
                        self.dirty_regs |= 1u32 << tile;
                        canon += 1;
                    }
                    p += 1;
                }
                0x32 => {
                    cmds_count += 1;
                    let w0 = (w0_64 >> 32) as u32;
                    let w1 = w0_64 as u32;
                    let tile = ((w1 >> 24) & 7) as usize;
                    let sz = sizes_of(w0, w1);
                    if rdp.tile_sizes[tile] != sz {
                        rdp.tile_sizes[tile] = sz;
                        rdp.scratch.invalidate_tile(tile);
                        self.dirty_regs |= 1u32 << (8 + tile);
                        canon += 1;
                    }
                    p += 1;
                }
                0x2f => {
                    cmds_count += 1;
                    if rdp.other_modes != w0_64 {
                        rdp.other_modes = w0_64;
                        rdp.scratch.invalidate_ctx();
                        cycle = (w0_64 >> 52) & 3;
                        uses_z = cycle < 2 && (w0_64 & 0x30) != 0;
                        self.dirty_regs |= 1u32 << 16;
                        canon += 1;
                    }
                    p += 1;
                }
                0x3c => {
                    cmds_count += 1;
                    if rdp.combine != w0_64 {
                        rdp.combine = w0_64;
                        rdp.scratch.invalidate_ctx();
                        self.dirty_regs |= 1u32 << 17;
                        canon += 1;
                    }
                    p += 1;
                }
                0x2d => {
                    cmds_count += 1;
                    if rdp.scissor != w0_64 {
                        if (rdp.scissor ^ w0_64) & (1 << 25) != 0 {
                            rdp.scratch.invalidate_ctx();
                        }
                        rdp.scissor = w0_64;
                        sc_ylo = (((w0_64 >> 32) as u32) & 0xfff) as i32;
                        sc_yhi = ((w0_64 as u32) & 0xfff) as i32;
                        self.dirty_regs |= 1u32 << 18;
                        canon += 1;
                    }
                    p += 1;
                }
                0x3a => {
                    cmds_count += 1;
                    if rdp.prim != w0_64 {
                        rdp.prim = w0_64;
                        rdp.scratch.invalidate_ctx();
                        self.dirty_regs |= 1u32 << 19;
                        canon += 1;
                    }
                    p += 1;
                }
                0x3b => {
                    cmds_count += 1;
                    let w1 = w0_64 as u32;
                    if rdp.env != w1 {
                        rdp.env = w1;
                        rdp.scratch.invalidate_ctx();
                        self.dirty_regs |= 1u32 << 20;
                        canon += 1;
                    }
                    p += 1;
                }
                0x2a | 0x2b | 0x2c | 0x2e | 0x37 | 0x38 | 0x39 => {
                    cmds_count += 1;
                    let bit = rdp.apply_reg_word(op, w0_64);
                    if bit >= 0 {
                        self.dirty_regs |= 1u32 << (bit as u32);
                        canon += 1;
                    }
                    p += 1;
                }
                0x3e => {
                    let new_mask = (w0_64 as u32) & 0x00ff_ffff;
                    if self.has_z && new_mask != self.mask_image {
                        break;
                    }
                    cmds_count += 1;
                    if rdp.mask_image != new_mask {
                        rdp.mask_image = new_mask;
                        rdp.scratch.invalidate_ctx();
                        self.dirty_regs |= 1u32 << 28;
                        canon += 1;
                    }
                    p += 1;
                }
                0x3f => {
                    if w0_64 != self.color_image {
                        break;
                    }
                    cmds_count += 1;
                    p += 1;
                }
                _ => break,
            }
        }
        out.cmds = cmds_count;
        rdp.prims = prims;
        self.canonical_batch_words = canon;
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
                out.cmds += 1;
                let bit = rdp.apply_reg_word(op, cmd[0]);
                if self.active {
                    self.mark_reg_dirty_bit(bit);
                }
                Ok(true)
            }
            0x3e => {
                // Set_Mask_Image
                let new_mask = w1 & 0x00ff_ffff;
                if self.active && self.has_z && new_mask != self.mask_image {
                    return Ok(false);
                }
                out.cmds += 1;
                if rdp.mask_image != new_mask {
                    rdp.mask_image = new_mask;
                    rdp.scratch.invalidate_ctx();
                    if self.active {
                        self.dirty_regs |= 1u32 << 28;
                        self.canonical_batch_words += 1;
                    }
                }
                Ok(true)
            }
            0x3f => {
                // Set_Color_Image
                if self.active && cmd[0] != self.color_image {
                    return Ok(false);
                }
                out.cmds += 1;
                if rdp.color_image != cmd[0] {
                    rdp.color_image = cmd[0];
                    rdp.scratch.invalidate_ctx();
                }
                Ok(true)
            }
            0x30 | 0x33 | 0x34 => {
                // TMEM load (Load_TLUT, Load_Block, Load_Tile):
                if self.active {
                    self.drain_active_tmem_upload(rdp, ram, op, w0, w1, out)
                } else {
                    self.process_inactive_tmem_upload(rdp, ram, op, w0, w1, out)
                }
            }
            0x08..=0x0f | 0x24 | 0x25 | 0x36 => {
                self.process_draw_cmd(rdp, ram, op, cmd, out)
            }
            _ => Err(()),
        }
    }

    #[inline(never)]
    fn record_active_draw(
        &mut self,
        op: u8,
        cycle: u64,
        c_base: usize,
        z_base: usize,
        min_line: i32,
        last_line: i32,
    ) {
        self.queued_draws += 1;
        if self.gpu_mode {
            let y0 = min_line as u32;
            let y1 = (last_line as u32) + 1;
            self.expand_gpu_drawn_rows(y0, y1);
            self.post_clear_y_lo = self.post_clear_y_lo.min(y0);
            self.post_clear_y_hi = self.post_clear_y_hi.max(y1);
            let is_z_clear = op == 0x36
                && cycle == 3
                && (c_base == z_base || self.is_gpu_known_z(c_base));
            if is_z_clear {
                self.record_gpu_z_base(c_base);
                self.evict_gpu_fb(c_base);
            } else {
                self.batch_has_color_draw = true;
                self.batch_max_row = self.batch_max_row.max((last_line as u32) + 1);
            }
        } else {
            let flush_at = if self.need_init_fb { FIRST_FLUSH_WORDS } else { CHUNK_FLUSH_WORDS };
            if self.queued_draws > TINY_BATCH_MAX_DRAWS && self.cmds.len() >= flush_at {
                self.want_push = true;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn process_inactive_tmem_upload(
        &mut self,
        rdp: &mut RdpState,
        ram: &[u8],
        op: u8,
        w0: u32,
        w1: u32,
        out: &mut Run,
    ) -> Result<bool, ()> {
        let mode = match op {
            0x30 => TmemMode::Tlut,
            0x33 => TmemMode::Block,
            _ => TmemMode::Tile,
        };
        let (first4, last4) = tmem::load_range(rdp, ram, mode, w0, w1)?;
        out.cmds += 1;
        let ci0 = (rdp.color_image >> 32) as u32;
        let ci_batchable =
            ((ci0 >> 19) & 3) == 2 && ((ci0 >> 21) & 7) == 0 && ((ci0 & 1023) + 1) >= 256;
        if self.gpu_mode {
            if ci_batchable {
                if let Some((pkt, tile, off_u16, span_u16)) =
                    self.try_build_closed_fb_to_tmem_hint(rdp, op, w0, w1)
                {
                    self.worker_tmem_valid = false;
                    self.clear_dirty_tmem();
                    if self.pending_fb_tmem.len() + FB_TO_TMEM_WORDS > MAX_PENDING_FB_TMEM_WORDS {
                        self.clear_pending_fb_tmem();
                    }
                    Self::poison_tmem_span(&mut self.pending_tmem_poison, off_u16, span_u16);
                    self.pending_fb_tmem_tiles |= 1u8 << tile;
                    self.pending_fb_tmem.extend_from_slice(&pkt);
                    return Ok(true);
                }
            }
            if !self.pending_fb_tmem.is_empty() {
                self.worker_tmem_valid = false;
                self.clear_dirty_tmem();
                if first4 < last4 {
                    let patch_words = 2 + (last4 - first4);
                    if self.pending_fb_tmem.len() + patch_words > MAX_PENDING_FB_TMEM_WORDS {
                        self.clear_pending_fb_tmem();
                    } else {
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
                        Self::clear_tmem_poison(&mut self.pending_tmem_poison, first4, last4);
                        self.pending_fb_tmem_tiles |= 1u8 << tile;
                    }
                }
                return Ok(true);
            }
        }
        if self.worker_tmem_valid {
            self.mark_dirty_tmem_range(first4, last4);
        }
        Ok(true)
    }

    #[inline(never)]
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
            if !self.pending_fb_tmem.is_empty() {
                self.clear_pending_fb_tmem();
                self.worker_tmem_valid = false;
            }
            Self::exec_sync_on_host(rdp, ram, cmd, out)?;
            return Ok(true);
        }

        if self.active {
            // Check whether this draw fits in the active batch.
            let dirty_n = self.dirty_regs.count_ones() as usize;
            let tmem_n = if self.has_dirty_tmem() { 2 + TMEM_PACKED_WORDS } else { 0 };
            let fits_y = empty || (min_line >= self.batch_y_lo as i32 && (last_line as u32) < self.batch_rows);
            let fits_z = empty || !uses_z || (self.has_z && rdp.mask_image == self.mask_image);
            let fits_c = rdp.color_image == self.color_image;
            let fits_buf = self.canonical_batch_words + cmd.len() <= MAX_BATCH_CMD_WORDS
                && (self.gpu_mode
                    || self.batch_bytes_sent + (self.cmds.len() + dirty_n + tmem_n + cmd.len()) * 8
                        <= MAX_BATCH_CMD_BYTES);
            if fits_y && fits_z && fits_c && fits_buf {
                self.flush_dirty_tmem(rdp);
                self.flush_dirty_regs(rdp);
                out.cmds += 1;
                rdp.prims = rdp.prims.wrapping_add(1);
                self.canonical_batch_words += cmd.len();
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
                if !empty {
                    self.record_active_draw(op, cycle, c_base, z_base, min_line, last_line);
                }
                return Ok(true);
            }
            // Cannot fit in active batch -> sync first!
            return Ok(false);
        }

        if empty || self.no_new_batch || (!self.gpu_mode && op == 0x36 && cycle == 3) {
            if !empty && !self.pending_fb_tmem.is_empty() {
                self.clear_pending_fb_tmem();
                self.worker_tmem_valid = false;
            }
            Self::exec_sync_on_host(rdp, ram, cmd, out)?;
            return Ok(true);
        }

        let batchable = is_rgba5551
            && (!fb_alias || (self.gpu_mode && !uses_z))
            && (c_base & 1) == 0
            && (!uses_z || (z_base & 1) == 0)
            && (!self.gpu_mode || fb_w >= 256)
            && fb_w <= MAX_BATCH_WIDTH
            && last_line >= 0
            && (last_line as u32) < MAX_BATCH_ROWS;
        let row_bytes = (fb_w as usize) * 2;
        let max_c_rows = (ram.len().saturating_sub(c_base) / row_bytes).min(MAX_BATCH_ROWS as usize);
        let req_rows = (last_line as usize) + 1;
        let sc_rows = if self.gpu_mode {
            (((sc_yhi + 3) >> 2) as usize).max(req_rows)
        } else {
            (((sc_yhi + 3) >> 2) as usize).max(req_rows).max(240)
        };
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
        if !batchable
            || batch_rows < req_rows
            || batch_rows == 0
            || (fb_w as usize) * batch_rows > MAX_BATCH_PIXELS
        {
            if !self.pending_fb_tmem.is_empty() {
                self.clear_pending_fb_tmem();
                self.worker_tmem_valid = false;
            }
            Self::exec_sync_on_host(rdp, ram, cmd, out)?;
            return Ok(true);
        }

        let batch_y_lo = if self.gpu_mode && sc_ylo > 0 {
            ((sc_ylo >> 2).min(min_line)).max(0) as u32
        } else {
            0u32
        };
        let y_off_bytes = (batch_y_lo as usize) * row_bytes;
        let fb_bytes = row_bytes * batch_rows;
        self.active = true;
        self.need_init_fb = true;
        self.need_sync = false;
        self.sync_is_readback = false;
        self.want_push = false;
        self.has_saved_tmem = false;
        self.c_base = c_base;
        self.c_end = c_base + fb_bytes;
        self.guard_c_lo = (self.c_base + y_off_bytes) & !7;
        let guard_c_hi = (self.c_end + 7) & !7;
        self.guard_c_len = guard_c_hi.saturating_sub(self.guard_c_lo);
        self.has_z = attach_z;
        if attach_z {
            self.z_base = z_base;
            self.z_end = z_base + fb_bytes;
            self.guard_z_lo = (self.z_base + y_off_bytes) & !7;
            let guard_z_hi = (self.z_end + 7) & !7;
            self.guard_z_len = guard_z_hi.saturating_sub(self.guard_z_lo);
        } else {
            self.z_base = 0;
            self.z_end = 0;
            self.guard_z_lo = 0;
            self.guard_z_len = 0;
        }
        self.fb_w = fb_w;
        self.batch_y_lo = batch_y_lo;
        self.batch_rows = batch_rows as u32;
        self.drawn_y_lo = min_line as u32;
        self.drawn_y_hi = (last_line as u32) + 1;
        self.post_clear_y_lo = u32::MAX;
        self.post_clear_y_hi = 0;
        self.update_active_ranges();
        self.color_image = rdp.color_image;
        self.mask_image = rdp.mask_image;
        self.queued_draws = 0;
        self.batch_bytes_sent = 0;
        self.batch_has_color_draw = false;
        self.batch_starts_full_clear = false;
        self.batch_started_as_z_clear = self.gpu_mode && op == 0x36 && cycle == 3 && c_base == z_base;
        self.batch_fill_color = rdp.fill;
        self.batch_max_row = 0;
        self.canonical_batch_words = 1 + INIT_REG_WORDS + TMEM_PACKED_WORDS + cmd.len();
        self.cancelled_on_host = false;
        self.cmds.clear();
        if self.gpu_mode && attach_z && z_base != c_base {
            self.record_gpu_z_base(z_base);
        }

        let include_tmem = !self.worker_tmem_valid;
        self.cmds.push((PKT_INIT_STATE << 62) | u64::from(include_tmem));
        write_state_regs(rdp, &mut self.cmds);
        self.snapshot_worker_regs(rdp);
        if include_tmem {
            *self.worker_tmem = *rdp.tmem;
            self.worker_tmem_poison = [0u64; 8];
            self.clear_dirty_tmem();
            let (tm4, _) = rdp.tmem.as_chunks::<4>();
            push_tmem_packed(&mut self.cmds, tm4);
            self.worker_tmem_valid = true;
        }
        let is_z_clear = self.gpu_mode
            && op == 0x36
            && cycle == 3
            && (c_base == z_base || self.is_gpu_known_z(c_base));
        self.pending_prefix_words = (0, 0);
        if self.gpu_mode && !self.pending_fb_tmem.is_empty() {
            let prefix_start = self.cmds.len();
            self.cmds.extend_from_slice(&self.pending_fb_tmem);
            let mut touched = self.pending_fb_tmem_tiles;
            while touched != 0 {
                let t = touched.trailing_zeros() as usize;
                touched &= touched - 1;
                self.cmds.push((PKT_TMEM_PATCH << 62) | ((t as u64) << 56));
                self.cmds.push(rdp.tile_sizes[t]);
            }
            self.pending_prefix_words = (prefix_start, self.cmds.len());
            for k in 0..8 {
                self.worker_tmem_poison[k] |= self.pending_tmem_poison[k];
            }
            self.clear_pending_fb_tmem();
        }
        self.flush_dirty_tmem(rdp);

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
                    let x1 = ((xl_x | 3).min(sc_xhi - 1)) >> 2;
                    xh_x < sc_xhi
                        && xl_x >= sc_xlo
                        && xh_x <= xl_x
                        && xh_x.max(sc_xlo) == 0
                        && (x1 as u32) + 1 >= fb_w
                        && min_line == 0
                        && ((last_line as usize) + 1) >= batch_rows
                };
            if is_z_clear {
                self.record_gpu_z_base(c_base);
                self.evict_gpu_fb(c_base);
            } else {
                self.batch_has_color_draw = true;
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

        // Parallel execution for W = 1, 2, 3, 4 workers (including split command deliveries!).
        for n_workers in [1u32, 2, 3, 4] {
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
    fn coalesced_regs_elide_dead_writes_and_preserve_bit_exactness() {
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
        let mut list = Vec::new();
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (96 * 4)));
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list.push(cmd(0x3e00_0000, ZB));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3700_0000, 0x1085_1085));
        // Opens batch in gpu_mode:
        list.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (95 * 4), 0));
        // Dead register writes: toggle fill/env/other_modes back and forth with no draws in between.
        list.push(cmd(0x3700_0000, 0xaaaa_aaaa));
        list.push(cmd(0x3700_0000, 0x1085_1085)); // reverted to worker value -> 0 words emitted!
        list.push(cmd(0x3b00_0000, 0x1122_3344));
        list.push(cmd(0x3b00_0000, 0x5566_7788));
        list.push(cmd(0x3b00_0000, 0x99aa_bbcc)); // only final value emitted (1 word, not 3)
        list.push(cmd(0x2f00_0800, 0x0044_2008));
        list.push(cmd(0x2f08_0800, 0x0044_2078));
        list.push(cmd(0x2f00_0800, 0x0044_2008)); // only final value emitted (1 word, not 3)
        // Load texture, with a dead SetTileSize before LoadTile (superseded by LoadTile!)
        list.push(cmd(0x3d10_0000 | 15, TEX));
        list.push(cmd(0x3510_1000, 0x0000_0000));
        list.push(cmd(0x3200_0000, (7 << 14) | (7 << 2)));
        list.push(cmd(0x3400_0000, (15 << 14) | (15 << 2)));
        // Combine + TexRect (handled inside drain_active_fast!)
        list.push(cmd(0x3c12_1824, 0xff33_ffff));
        list.push(cmd(0x2400_0000 | ((60 * 4) << 12) | (60 * 4), ((20 * 4) << 12) | (20 * 4)));
        list.push(cmd(0x0000_0000, 0x0400_0400));
        // Trailing dead register writes after last draw before SYNC_FULL:
        list.push(cmd(0x3a00_0000, 0xdead_beef));
        list.push(cmd(0x3800_0000, 0xcafe_babe));
        list.push(cmd(0x2900_0000, 0));

        let bytes = words_to_be_bytes(&list);
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        ref_rdp.run_list_slice(&mut ref_ram, &bytes).unwrap();

        // Check both GPU-mode readback replay AND 2-worker parallel execution.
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
        // Verify dead reg writes were actually elided from `queue.cmds` before sync:
        assert!(queue.active);
        let mut raw_reg_ops = Vec::new();
        let mut idx = 0usize;
        while idx < queue.cmds.len() {
            let hdr = queue.cmds[idx];
            match hdr >> 62 {
                PKT_INIT_STATE => {
                    idx += 1 + INIT_REG_WORDS + if (hdr & 1) != 0 { TMEM_PACKED_WORDS } else { 0 };
                }
                PKT_TMEM_PATCH => {
                    let count = (hdr & 0xfff) as usize;
                    idx += 2 + count.div_ceil(4);
                }
                PKT_FB_TO_TMEM => idx += FB_TO_TMEM_WORDS,
                _ => {
                    let op = ((hdr >> 56) & 0x3f) as u8;
                    if matches!(op, 0x2a..=0x2f | 0x32 | 0x35 | 0x37..=0x3c | 0x3e) {
                        raw_reg_ops.push(op);
                    }
                    idx += command_words(op).unwrap();
                }
            }
        }
        // Fill (reverted), SetTileSize (superseded by LoadTile), trailing Prim/Fog (no draw after)
        // must all be elided; only SetTile, SetOtherModes (1x), SetEnv (1x), SetCombine (1x) remain!
        assert!(!raw_reg_ops.contains(&0x37), "reverted SetFillColor should be elided");
        assert!(!raw_reg_ops.contains(&0x32), "superseded SetTileSize should be elided");
        assert!(!raw_reg_ops.contains(&0x3a), "trailing SetPrimColor should be elided");
        assert!(!raw_reg_ops.contains(&0x38), "trailing SetFogColor should be elided");
        assert_eq!(raw_reg_ops.iter().filter(|&&o| o == 0x2f).count(), 1);
        assert_eq!(raw_reg_ops.iter().filter(|&&o| o == 0x3b).count(), 1);

        let mut sync_full = out.sync_full;
        while step != QueueStep::Done {
            queue.cancel_on_host_with_dirty(&mut host_rdp, &mut host_ram, &dirty).unwrap();
            let res = queue
                .drain_pending(&mut host_rdp, &mut host_ram, &mut pending, &mut pending_len)
                .unwrap();
            out = res.0;
            step = res.1;
            sync_full |= out.sync_full;
        }
        assert!(sync_full);
        assert_eq!(host_rdp, ref_rdp);
        assert_eq!(host_ram, ref_ram);

        // Also test 2-worker parallel execution on the exact same list.
        let mut w_rdp = RdpState::new();
        let mut w_ram = init_ram;
        let mut wq = RdpHostQueue::new();
        wq.enabled = true;
        let mut workers = vec![RdpWorker::new(RAM_SIZE, 2, 0), RdpWorker::new(RAM_SIZE, 2, 1)];
        let mut w_pending = [0u64; 21];
        let mut w_plen = 0u8;
        let (_, mut wstep) = wq
            .stream_bytes(&mut w_rdp, &mut w_ram, &bytes, &mut w_pending, &mut w_plen, false, 0)
            .unwrap();
        while wstep != QueueStep::Done {
            wq.test_sync_with_workers(&mut w_rdp, &mut w_ram, &mut workers);
            let (_, s) = wq
                .drain_pending(&mut w_rdp, &mut w_ram, &mut w_pending, &mut w_plen)
                .unwrap();
            wstep = s;
        }
        if wq.active {
            wq.test_sync_with_workers(&mut w_rdp, &mut w_ram, &mut workers);
        }
        assert_eq!(w_rdp, ref_rdp);
        assert_eq!(w_ram, ref_ram);
    }

    #[test]
    fn single_worker_marks_dirty_color_and_depth_strips() {
        const RAM_SIZE: usize = 0x10_0000;
        const FB: u32 = 0x02_0000;
        const ZB: u32 = 0x05_0000;
        const TEX: u32 = 0x01_0000;
        const WIDTH: u32 = 128;

        let mut init_ram = vec![0u8; RAM_SIZE];
        for i in 0..1024 {
            let v = ((i * 25173 + 13849) & 0xffff) as u16;
            init_ram[TEX as usize + i * 2] = (v >> 8) as u8;
            init_ram[TEX as usize + i * 2 + 1] = v as u8;
        }
        let mut list = Vec::new();
        // Scissor 0..128 x 0..96
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (96 * 4)));
        // Color FB + ZB setup
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list.push(cmd(0x3e00_0000, ZB));
        // Clear ZB first (aliased fill)
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), ZB));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3700_0000, 0xfffc_fffc));
        list.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (95 * 4), 0));
        // Switch back to color FB and draw a Z-buffered triangle spanning rows 4..88 (strips 0..=10)
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list.push(cmd(0x2f00_0000, 0x0044_2078)); // 1-cycle, z_cmp=1, z_upd=1
        list.push(cmd(0x3c12_1824, 0xff33_ffff));
        let mut tri = [0u64; 14]; // op 0x0d (shaded + Z), lft=1 => xh is left, xm/xl are right
        tri[0] = cmd(0x0d80_0000 | (88 * 4), ((48 * 4) << 16) | (4 * 4));
        tri[1] = cmd(80 << 16, 0x0000_0000); // xl, dxldy
        tri[2] = cmd(16 << 16, 0x0000_0000); // xh, dxhdy (left edge x=16)
        tri[3] = cmd(80 << 16, 0x0000_0000); // xm, dxmdy (right edge x=80)
        tri[4] = cmd(0x00f0_0020, 0x00c0_00ff);
        tri[12] = cmd(0x2000_0000, 0x0000_0000);
        list.extend_from_slice(&tri);
        list.push(cmd(0x2900_0000, 0));

        let mut worker = RdpWorker::new(RAM_SIZE, 1, 0);
        worker.ram.copy_from_slice(&init_ram);
        let mut pkts: Vec<u64> = Vec::new();
        let mut i = 0usize;
        while i < list.len() {
            let op = ((list[i] >> 56) & 0x3f) as u8;
            let need = command_words(op).unwrap();
            pkts.push(list[i] & !(3u64 << 62));
            pkts.extend_from_slice(&list[i + 1..i + need]);
            i += need;
        }
        let byte_len = pkts.len() * 8;
        let ptr = worker.cmd_buf_ptr_mut(byte_len);
        unsafe {
            core::ptr::copy_nonoverlapping(pkts.as_ptr().cast::<u8>(), ptr, byte_len);
        }
        worker.exec_packets(byte_len).unwrap();

        let dc = worker.take_dirty_c_strips();
        let dz = worker.take_dirty_z_strips();
        // Fill covers rows 0..96 (strips 0..=11) and Z-buffered triangle covers rows 4..88 (strips 0..=10).
        assert_eq!(dc & 0xfff, 0xfff, "1-worker must mark all drawn color strips (got {dc:#x})");
        assert_eq!(dz & 0x7ff, 0x7ff, "1-worker must mark all drawn depth strips (got {dz:#x})");
        assert_eq!(worker.take_dirty_c_strips(), 0);
        assert_eq!(worker.take_dirty_z_strips(), 0);
    }

    #[test]
    fn deferred_tmem_patches_coalesce_and_preserve_bit_exactness() {
        const RAM_SIZE: usize = 0x20_0000;
        const FB: u32 = 0x04_0000;
        const ZB: u32 = 0x0C_0000;
        const TEX_A: u32 = 0x01_0000;
        const TEX_B: u32 = 0x01_2000;
        const TEX_C: u32 = 0x01_4000;
        const WIDTH: u32 = 320;

        let mut init_ram = vec![0u8; RAM_SIZE];
        for i in 0..2048 {
            let va = ((i * 25173 + 13849) & 0xffff) as u16;
            let vb = ((i * 31337 + 777) & 0xffff) as u16;
            let vc = ((i * 19937 + 4242) & 0xffff) as u16;
            init_ram[TEX_A as usize + i * 2..TEX_A as usize + i * 2 + 2].copy_from_slice(&va.to_be_bytes());
            init_ram[TEX_B as usize + i * 2..TEX_B as usize + i * 2 + 2].copy_from_slice(&vb.to_be_bytes());
            init_ram[TEX_C as usize + i * 2..TEX_C as usize + i * 2 + 2].copy_from_slice(&vc.to_be_bytes());
        }

        let mut list = Vec::new();
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (96 * 4)));
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list.push(cmd(0x3e00_0000, ZB));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3700_0000, 0x1085_1085));
        list.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (95 * 4), 0));

        // 3 back-to-back TMEM loads before any draw:
        // 1) Load TEX_A into tile 0 at TMEM offset 0 (64 qwords = 512B), then overwrite it with TEX_B!
        list.push(cmd(0x3d10_0000 | 15, TEX_A));
        list.push(cmd(0x3510_0800, 0x0000_0000)); // tile 0, tmem=0, line=4 (32B/row)
        list.push(cmd(0x3400_0000, (15 << 14) | (15 << 2)));
        list.push(cmd(0x3d10_0000 | 15, TEX_B));
        list.push(cmd(0x3400_0000, (15 << 14) | (15 << 2)));
        // 2) Immediately adjacent load into tile 1 at TMEM offset 64 (512B), forming one contiguous 1024B run!
        list.push(cmd(0x3d10_0000 | 15, TEX_C));
        list.push(cmd(0x3510_0840, 0x0100_0000)); // tile 1, tmem=64, line=4 (32B/row)
        list.push(cmd(0x3400_0000, (1 << 24) | (15 << 14) | (15 << 2)));
        // Draw using tile 0, then draw using tile 1:
        list.push(cmd(0x2f00_0800, 0x0044_2008));
        list.push(cmd(0x3c12_1824, 0xff33_ffff));
        list.push(cmd(0x2400_0000 | ((40 * 4) << 12) | (40 * 4), ((10 * 4) << 12) | (10 * 4)));
        list.push(cmd(0x0000_0000, 0x0400_0400));
        list.push(cmd(0x2400_0000 | ((80 * 4) << 12) | (40 * 4), (1 << 24) | ((50 * 4) << 12) | (10 * 4)));
        list.push(cmd(0x0000_0000, 0x0400_0400));
        list.push(cmd(0x2900_0000, 0));

        let bytes = words_to_be_bytes(&list);
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        ref_rdp.run_list_slice(&mut ref_ram, &bytes).unwrap();

        let mut host_rdp = RdpState::new();
        let mut host_ram = init_ram.clone();
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE / 4096);
        let mut queue = RdpHostQueue::new();
        queue.enabled = true;
        queue.gpu_mode = true;
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        let (_, mut step) = queue
            .stream_bytes(&mut host_rdp, &mut host_ram, &bytes, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        assert!(queue.active);
        // Count emitted PKT_TMEM_PATCH packets: all 3 loads must coalesce into 1 single patch!
        let mut tmem_patches = 0usize;
        let mut idx = 0usize;
        while idx < queue.cmds.len() {
            let hdr = queue.cmds[idx];
            match hdr >> 62 {
                PKT_INIT_STATE => idx += 1 + INIT_REG_WORDS + if (hdr & 1) != 0 { TMEM_PACKED_WORDS } else { 0 },
                PKT_TMEM_PATCH => {
                    tmem_patches += 1;
                    idx += 2 + ((hdr & 0xfff) as usize).div_ceil(4);
                }
                PKT_FB_TO_TMEM => idx += FB_TO_TMEM_WORDS,
                _ => idx += command_words(((hdr >> 56) & 0x3f) as u8).unwrap(),
            }
        }
        assert_eq!(tmem_patches, 1, "expected 3 back-to-back TMEM loads to coalesce into 1 PKT_TMEM_PATCH");

        while step != QueueStep::Done {
            queue.cancel_on_host_with_dirty(&mut host_rdp, &mut host_ram, &dirty).unwrap();
            let (_, s) = queue
                .drain_pending(&mut host_rdp, &mut host_ram, &mut pending, &mut pending_len)
                .unwrap();
            step = s;
        }
        assert_eq!(host_rdp, ref_rdp);
        assert_eq!(host_ram, ref_ram);

        // Also check 1-worker and 2-worker execution parity.
        for nw in [1u32, 2] {
            let mut w_rdp = RdpState::new();
            let mut w_ram = init_ram.clone();
            let mut wq = RdpHostQueue::new();
            wq.enabled = true;
            let mut workers: Vec<RdpWorker> = (0..nw).map(|id| RdpWorker::new(RAM_SIZE, nw, id)).collect();
            let mut wp = [0u64; 21];
            let mut wpl = 0u8;
            let (_, mut ws) = wq.stream_bytes(&mut w_rdp, &mut w_ram, &bytes, &mut wp, &mut wpl, false, 0).unwrap();
            while ws != QueueStep::Done {
                wq.test_sync_with_workers(&mut w_rdp, &mut w_ram, &mut workers);
                ws = wq.drain_pending(&mut w_rdp, &mut w_ram, &mut wp, &mut wpl).unwrap().1;
            }
            if wq.active {
                wq.test_sync_with_workers(&mut w_rdp, &mut w_ram, &mut workers);
            }
            assert_eq!(w_rdp, ref_rdp, "nw={nw} RdpState mismatch");
            assert_eq!(w_ram, ref_ram, "nw={nw} RDRAM mismatch");
        }
    }

    #[test]
    fn gpu_mode_z_only_tmem_load_and_1row_aux_target_avoid_readback_storm() {
        const RAM_SIZE: usize = 0x20_0000;
        const FB: u32 = 0x04_0000;
        const ZB: u32 = 0x0C_0000;
        const AUX: u32 = 0x15_0000;
        const WIDTH: u32 = 292;

        let mut ram = vec![0u8; RAM_SIZE];
        let mut rdp = RdpState::new();
        let mut queue = RdpHostQueue::new();
        queue.enabled = true;
        queue.gpu_mode = true;

        // Replicate Conker's per-frame sequence:
        // 1) Z-buffered triangle into FB + ZB (292x216)
        // 2) LoadBlock reading 1 row from ZB (overlaps Z only, not FB)
        // 3) Copy TexRect into 292x1 auxiliary target AUX
        // 4) SYNC_FULL
        let mut list = Vec::new();
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (216 * 4)));
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list.push(cmd(0x3e00_0000, ZB));
        list.push(cmd(0x2f08_0800, 0x0044_2078)); // z_cmp=1, z_upd=1
        list.push(cmd(0x3c12_1824, 0xff33_ffff));
        let mut tri = [0u64; 14]; // op 0x0d (shaded + Z)
        tri[0] = cmd(0x0d80_0000 | (120 * 4), ((60 * 4) << 16) | (10 * 4));
        tri[1] = cmd(10 << 16, 0x0001_0000);
        tri[2] = cmd(10 << 16, 0x0002_0000);
        tri[3] = cmd(10 << 16, 0x0000_4000);
        tri[12] = cmd(0x2000_0000, 0x0002_0000);
        list.extend_from_slice(&tri);
        // LoadBlock from row 97 of ZB:
        let z_row = ZB + 97 * WIDTH * 2;
        list.push(cmd(0x2f20_0000, 0)); // COPY mode
        list.push(cmd(0x3d10_0000, z_row)); // width=1, fmt=0, size=2
        list.push(cmd(0x3510_0000, 0x0700_0000)); // tile 7
        list.push(cmd(0x3300_0000, (7 << 24) | ((WIDTH - 1) << 12) | 0x1d));
        // 292x1 auxiliary target AUX:
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), AUX));
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | 4)); // 292x1 scissor!
        list.push(cmd(0x3510_9200, 0x0000_0000)); // tile 0
        list.push(cmd(0x2400_0000 | (((WIDTH - 1) * 4) << 12), 0));
        list.push(cmd(0x0000_0000, 0x0400_0400));
        list.push(cmd(0x2900_0000, 0));

        let bytes = words_to_be_bytes(&list);
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        let (_, mut step) = queue
            .stream_bytes(&mut rdp, &mut ram, &bytes, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        let mut batches = 0u32;
        let mut readbacks = 0u32;
        let mut saw_aux_batch = false;
        while step != QueueStep::Done {
            assert_eq!(step, QueueStep::NeedSync);
            batches += 1;
            if queue.sync_is_readback {
                readbacks += 1;
            }
            if queue.c_base == AUX as usize {
                saw_aux_batch = true;
            }
            queue.finish_sync();
            step = queue
                .drain_pending(&mut rdp, &mut ram, &mut pending, &mut pending_len)
                .unwrap()
                .1;
        }
        assert_eq!(readbacks, 0, "Z-only TMEM load must close GPU batch cleanly without readback");
        assert!(saw_aux_batch, "292x1 auxiliary batch stays on GPU so stale far-Z aux bytes are preserved");
        assert_eq!(batches, 2, "292x216 display batch + 292x1 aux batch flush cleanly with 0 readbacks");
    }

    #[test]
    fn gpu_mode_tight_drawn_rows_avoid_untouched_row0_dma_readback() {
        const RAM_SIZE: usize = 0x20_0000;
        const FB: u32 = 0x0d_a800;
        const ZB: u32 = 0x10_0000;
        const WIDTH: u32 = 320;

        let init_ram = vec![0x5au8; RAM_SIZE];
        let mut list1 = Vec::new();
        // 320x240 scissor, Z-buffered triangle touching only rows 76..155 (row 0 untouched).
        list1.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (240 * 4)));
        list1.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list1.push(cmd(0x3e00_0000, ZB));
        list1.push(cmd(0x2f08_0800, 0x0044_2078));
        list1.push(cmd(0x3c12_1824, 0xff33_ffff));
        let mut tri = [0u64; 14];
        tri[0] = cmd(0x0d80_0000 | (156 * 4), ((116 * 4) << 16) | (76 * 4));
        tri[1] = cmd(160 << 16, 0);
        tri[2] = cmd(40 << 16, 0);
        tri[3] = cmd(160 << 16, 0);
        tri[4] = cmd(0x00e0_0040, 0x0080_00ff);
        tri[12] = cmd(0x2000_0000, 0);
        list1.extend_from_slice(&tri);

        // Second draw touching rows 0..16 expands tight guard to include row 0.
        let mut list2 = Vec::new();
        tri[0] = cmd(0x0d80_0000 | (16 * 4), ((8 * 4) << 16) | 0);
        list2.extend_from_slice(&tri);
        list2.push(cmd(0x2900_0000, 0));

        let b1 = words_to_be_bytes(&list1);
        let b2 = words_to_be_bytes(&list2);
        let mut full_bytes = b1.clone();
        full_bytes.extend_from_slice(&b2);

        // Reference single-threaded execution (with DMA write to untouched row 0 between lists).
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        ref_rdp.run_list_slice(&mut ref_ram, &b1).unwrap();
        ref_ram[0x0d_a778..0x0d_a8b8].fill(0x33);
        ref_rdp.run_list_slice(&mut ref_ram, &b2).unwrap();

        // GPU mode: row-0 DMA (0xda778..0xda8b8) must NOT overlap while only rows 76..155 are drawn,
        // MUST overlap drawn row 80, and MUST overlap row 0 once list2 draws rows 0..16.
        let mut rdp = RdpState::new();
        let mut ram = init_ram;
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE / 4096);
        let mut queue = RdpHostQueue::new();
        queue.enabled = true;
        queue.gpu_mode = true;
        let mut pending = [0u64; 21];
        let mut pending_len = 0u8;
        let (_, step1) = queue
            .stream_bytes(&mut rdp, &mut ram, &b1, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        assert_eq!(step1, QueueStep::Done);
        assert!(queue.active);
        assert!(!queue.overlaps(0x0d_a778, 320), "untouched row-0 DMA must not trigger readback");
        assert!(queue.overlaps(FB as usize + 80 * 640, 64), "drawn row 80 must remain guarded");

        // Simulate DMA writing 0x33 to untouched row 0 while batch stays open.
        ram[0x0d_a778..0x0d_a8b8].fill(0x33);

        let (_, mut step2) = queue
            .stream_bytes(&mut rdp, &mut ram, &b2, &mut pending, &mut pending_len, false, 0)
            .unwrap();
        assert!(queue.overlaps(0x0d_a778, 320), "row-0 draw must expand tight guard to row 0");
        assert!(!queue.sync_is_readback);
        while step2 != QueueStep::Done {
            queue.cancel_on_host_with_dirty(&mut rdp, &mut ram, &dirty).unwrap();
            step2 = queue.drain_pending(&mut rdp, &mut ram, &mut pending, &mut pending_len).unwrap().1;
        }
        assert_eq!(rdp, ref_rdp, "tight row guard replay RdpState mismatch");
        assert_eq!(ram, ref_ram, "tight row guard replay RDRAM mismatch");
    }

    #[test]
    fn gpu_mode_last_row_tmem_load_and_idempotent_full_clear_avoid_readbacks() {
        const RAM_SIZE: usize = 0x10_0000;
        const FB: u32 = 0x00_0500;
        const AUX: u32 = 0x08_0000;
        const WIDTH: u32 = 320;
        const LAST_ROW: u32 = (RAM_SIZE as u32) - WIDTH * 2;

        let mut init_ram = vec![0u8; RAM_SIZE];
        for i in 0..0x500 {
            init_ram[i] = (i.wrapping_mul(37) ^ 0xa5) as u8;
        }
        for i in 0..(WIDTH as usize * 2) {
            init_ram[LAST_ROW as usize + i] = ((i * 19 + 7) & 0xff) as u8;
        }

        // Sequence:
        // 1) Full-screen FillRect(0x0001_0001) on FB (0x500) + triangle on rows 20..120
        // 2) CI8 LoadTile from 0x0000 (0x0000..0x0fa0, overlapping untouched rows 0..5 of FB)
        // 3) Switch to AUX (0x80000), draw, then RGBA16 LoadTile of the exact last row of RDRAM
        // 4) SYNC_FULL
        let mut list = Vec::new();
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (240 * 4)));
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3700_0000, 0x0001_0001));
        list.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (239 * 4), 0));
        // Scissor rows 20..220 + non-Z shaded triangle on rows 20..120 (leaves rows 0..19 clear)
        list.push(cmd(0x2d00_0000 | (20 * 4), ((WIDTH * 4) << 12) | (220 * 4)));
        list.push(cmd(0x2f00_0000, 0x0044_2008));
        list.push(cmd(0x3c12_1824, 0xff33_ffff));
        let mut tri = [0u64; 12];
        tri[0] = cmd(0x0c80_0000 | (120 * 4), ((70 * 4) << 16) | (20 * 4));
        tri[1] = cmd(160 << 16, 0);
        tri[2] = cmd(40 << 16, 0);
        tri[3] = cmd(160 << 16, 0);
        tri[4] = cmd(0x00c0_0020, 0x0090_00ff);
        list.extend_from_slice(&tri);
        // CI8 32x32 LoadTile from 0x0000 (width=128 => reads 0x0000..0x0fa0, overlapping FB rows 0..5)
        list.push(cmd(0x3d48_007f, 0));
        list.push(cmd(0x3548_0800, 0x0700_0000));
        list.push(cmd(0x3400_0000, 0x0707_c07c));
        // Switch to AUX + FillRect + LoadTile of exact last RDRAM scanline (uw=317, size=2 => end == ram_len)
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (240 * 4)));
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), AUX));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (239 * 4), 0));
        list.push(cmd(0x3d10_013f, LAST_ROW));
        list.push(cmd(0x3510_0800, 0x0700_0000));
        list.push(cmd(0x3400_0000, 0x074f_0003));
        list.push(cmd(0x2900_0000, 0));

        let bytes = words_to_be_bytes(&list);

        // Pass 1: ram[0x500..0x0fa0] is 0x0000 (does NOT match 0x0001_0001 yet) =>
        // MUST readback on CI8 LoadTile (1 readback), NEVER on LAST_ROW LoadTile, and match SW bit-exact!
        let mut ref_rdp = RdpState::new();
        let mut ref_ram = init_ram.clone();
        ref_rdp.run_list_slice(&mut ref_ram, &bytes).unwrap();

        let mut rdp1 = RdpState::new();
        let mut ram1 = init_ram.clone();
        let dirty = crate::pages::DirtyPages::new(RAM_SIZE / 4096);
        let mut q1 = RdpHostQueue::new();
        q1.enabled = true;
        q1.gpu_mode = true;
        let mut p1 = [0u64; 21];
        let mut pl1 = 0u8;
        let (_, mut st1) = q1.stream_bytes(&mut rdp1, &mut ram1, &bytes, &mut p1, &mut pl1, false, 0).unwrap();
        let mut rb1 = 0u32;
        while st1 != QueueStep::Done {
            if q1.sync_is_readback {
                rb1 += 1;
            }
            q1.cancel_on_host_with_dirty(&mut rdp1, &mut ram1, &dirty).unwrap();
            st1 = q1.drain_pending(&mut rdp1, &mut ram1, &mut p1, &mut pl1).unwrap().1;
        }
        assert_eq!(rb1, 1, "first pass must readback once for stale FB clear, never for LAST_ROW");
        assert_eq!(rdp1, ref_rdp, "pass 1 RdpState mismatch");
        assert_eq!(ram1, ref_ram, "pass 1 RDRAM mismatch");

        // Pass 2: ram[0x500..0x0fa0] already holds 0x0001_0001 (from prior clear) =>
        // BOTH CI8 LoadTile and LAST_ROW LoadTile run with 0 readbacks AND 100% bit-exact replay!
        let mut init_ram2 = init_ram;
        for chunk in init_ram2[FB as usize..FB as usize + WIDTH as usize * 240 * 2].chunks_exact_mut(4) {
            chunk.copy_from_slice(&0x0001_0001u32.to_be_bytes());
        }
        let mut ref_rdp2 = RdpState::new();
        let mut ref_ram2 = init_ram2.clone();
        ref_rdp2.run_list_slice(&mut ref_ram2, &bytes).unwrap();

        let mut rdp2 = RdpState::new();
        let mut ram2 = init_ram2;
        let mut q2 = RdpHostQueue::new();
        q2.enabled = true;
        q2.gpu_mode = true;
        let mut p2 = [0u64; 21];
        let mut pl2 = 0u8;
        let (_, mut st2) = q2.stream_bytes(&mut rdp2, &mut ram2, &bytes, &mut p2, &mut pl2, false, 0).unwrap();
        let mut rb2 = 0u32;
        while st2 != QueueStep::Done {
            if q2.sync_is_readback {
                rb2 += 1;
            }
            q2.cancel_on_host_with_dirty(&mut rdp2, &mut ram2, &dirty).unwrap();
            st2 = q2.drain_pending(&mut rdp2, &mut ram2, &mut p2, &mut pl2).unwrap().1;
        }
        assert_eq!(rb2, 0, "idempotent full-clear + last-row TMEM load must trigger 0 readbacks");
        assert_eq!(rdp2, ref_rdp2, "pass 2 RdpState mismatch");
        assert_eq!(ram2, ref_ram2, "pass 2 RDRAM mismatch");
    }

    #[test]
    fn gpu_mode_canonical_batch_cuts_are_independent_of_host_history_and_invalidate() {
        const WIDTH: u32 = 320;
        const FB_A: u32 = 0x04_0000;
        const FB_B: u32 = 0x08_0000;
        const TEX_SRC: u32 = 0x0c_0000;
        const RAM_SIZE: usize = 0x10_0000;

        let cmd = |w0: u32, w1: u32| -> u64 { (u64::from(w0) << 32) | u64::from(w1) };
        let mut init_ram = vec![0u8; RAM_SIZE];
        for i in 0..1024 {
            init_ram[TEX_SRC as usize + i] = ((i * 37 + 11) & 0xff) as u8;
            init_ram[FB_A as usize + i] = ((i * 19 + 5) & 0xff) as u8;
        }

        // Warmup list that draws into FB_A and closes it as a GPU color target (peer 1 keeps
        // this in `gpu_fb_targets`; peer 2 calls `invalidate()` afterward).
        let mut warmup = Vec::new();
        warmup.push(cmd(0x3f10_0000 | (WIDTH - 1), FB_A));
        warmup.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (64 * 4)));
        warmup.push(cmd(0x2f30_0000, 0));
        warmup.push(cmd(0x3700_0000, 0x8421_8421));
        warmup.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (63 * 4), 0));
        warmup.push(cmd(0x2900_0000, 0));
        let warmup_bytes = words_to_be_bytes(&warmup);

        // Second list: open FB_B, queue a SetTileSize + LoadTile from FB_A (which triggers a
        // closed-target PKT_FB_TO_TMEM hint ONLY on peer 1, absorbing dirty SetTileSize on peer 1
        // while peer 2 does not), then push FillRects right up to MAX_BATCH_CMD_WORDS so any
        // 1-word divergence in `canonical_batch_words` shifts the batch cut point!
        let mut list = Vec::new();
        list.push(cmd(0x3f10_0000 | (WIDTH - 1), FB_B));
        list.push(cmd(0x2d00_0000, ((WIDTH * 4) << 12) | (64 * 4)));
        list.push(cmd(0x2f30_0000, 0));
        list.push(cmd(0x3700_0000, 0x1235_1235));
        list.push(cmd(0x3600_0000 | (((WIDTH - 1) * 4) << 12) | (63 * 4), 0));
        // Repeatedly alter tile_sizes + LoadTile from FB_A so peer 1 emits hints & absorbs dirty_regs
        for i in 0..8u32 {
            list.push(cmd(0x3200_0000, 0x0000_0000 | ((7 + i) << 14) | ((3 + i) << 2)));
            list.push(cmd(0x3d10_0000 | (WIDTH - 1), FB_A));
            list.push(cmd(0x3510_0800, 0x0000_0000));
            list.push(cmd(0x3400_0000, 0x0003_c00c));
        }
        // Pad with single-word FillRects to cross MAX_BATCH_CMD_WORDS (`260096` words).
        let base_words = 1 + INIT_REG_WORDS + TMEM_PACKED_WORDS;
        let fill_count = MAX_BATCH_CMD_WORDS - base_words + 64;
        for i in 0..fill_count {
            let y = ((i % 16) * 4) as u32;
            list.push(cmd(0x3600_0000 | ((15 * 4) << 12) | y, y));
        }
        list.push(cmd(0x2900_0000, 0));
        let list_bytes = words_to_be_bytes(&list);

        let dirty = crate::pages::DirtyPages::new(RAM_SIZE / 4096);
        let run_peer = |invalidate_after_warmup: bool| {
            let mut rdp = RdpState::new();
            let mut ram = init_ram.clone();
            let mut q = RdpHostQueue::new();
            q.enabled = true;
            q.gpu_mode = true;
            let mut pend = [0u64; 21];
            let mut plen = 0u8;

            let (_, mut st) = q.stream_bytes(&mut rdp, &mut ram, &warmup_bytes, &mut pend, &mut plen, false, 0).unwrap();
            while st != QueueStep::Done {
                q.finish_sync();
                st = q.drain_pending(&mut rdp, &mut ram, &mut pend, &mut plen).unwrap().1;
            }
            if invalidate_after_warmup {
                q.invalidate();
            }

            let mut cut_cmds = Vec::new();
            let (mut run, mut st) = q
                .stream_bytes(&mut rdp, &mut ram, &list_bytes, &mut pend, &mut plen, false, 0)
                .unwrap();
            let mut total_cmds = run.cmds;
            while st != QueueStep::Done {
                if st == QueueStep::NeedSync {
                    cut_cmds.push(total_cmds);
                    q.cancel_on_host_with_dirty(&mut rdp, &mut ram, &dirty).unwrap();
                } else {
                    q.cmds.clear();
                    q.want_push = false;
                }
                let res = q.drain_pending(&mut rdp, &mut ram, &mut pend, &mut plen).unwrap();
                run = res.0;
                st = res.1;
                total_cmds += run.cmds;
            }
            (cut_cmds, rdp, ram)
        };

        let (cuts1, rdp1, ram1) = run_peer(false);
        let (cuts2, rdp2, ram2) = run_peer(true);
        assert!(cuts1.len() >= 2, "test must cross MAX_BATCH_CMD_WORDS and split into >= 2 batches, got cuts1={cuts1:?} cuts2={cuts2:?}");
        assert_eq!(cuts1, cuts2, "GPU batch cut points must not depend on prior host history or invalidate()");
        assert_eq!(rdp1, rdp2, "RdpState mismatch between peers");
        assert_eq!(ram1, ram2, "RDRAM mismatch between peers");
    }

    #[test]
    fn fast_drain_preserves_accepted_prims_before_tmem_upload_error() {
        let mut ram = vec![0u8; 256 * 1024];
        let mut rdp = RdpState::new();
        let mut q = RdpHostQueue::new();
        q.enabled = true;
        q.gpu_mode = true;
        let mut pend = [0u64; 21];
        let mut plen = 0u8;

        // Open an active GPU batch (width=320 >= 256 so `drain_active_fast` runs), commit
        // 2 accepted FillRects (the first opens the batch, the second runs inside `drain_active_fast`),
        // then issue an invalid RGBA16 image load into a 4-bit tile (rejected by `tmem::load`).
        let list = [
            cmd(0x3f10_0000 | (320 - 1), 0x1000),            // Set_Color_Image: RGBA16, width=320
            cmd(0x2d00_0000, ((320 * 4) << 12) | (64 * 4)),  // Set_Scissor 320x64
            cmd(0x2f30_0000, 0),                             // Set_Other_Modes: FILL
            cmd(0x3700_0000, 0xf801_f801),                   // Set_Fill_Color
            cmd(0x3600_0000 | ((31 * 4) << 12) | (31 * 4), 0), // Fill_Rectangle #1 (opens batch)
            cmd(0x3600_0000 | ((63 * 4) << 12) | (31 * 4), (32 * 4) << 12), // Fill_Rectangle #2 (in drain_active_fast)
            cmd(0x3d10_0000 | (32 - 1), 0xc000),             // Set_Texture_Image: RGBA16 (size=2)
            cmd(0x3500_0400, 0),                             // Set_Tile 0: RGBA4 (size=0 -> incompatible)
            cmd(0x3400_0000, 0x0003_c03c),                   // Load_Tile -> must error AFTER prim #2
        ];
        let bytes = words_to_be_bytes(&list);
        let res = q.stream_bytes(&mut rdp, &mut ram, &bytes, &mut pend, &mut plen, false, 0);
        assert!(res.is_err(), "incompatible RGBA16 load into 4-bit tile must return error");
        assert_eq!(rdp.prims, 2, "accepted FillRect prim count inside drain_active_fast must survive TMEM error");
    }
}
