//! The RDP: an integer-only software rasterizer, ported from paraLLEl-RDP (MIT), that draws into N64 RDRAM.
//!
//! @ref LLP 0004
//!
//! This module and the files in `rdp/` port logic from parallel-rdp
//! (<https://github.com/Themaister/parallel-rdp>, commit `1cecd042`), whose notice follows.
//! Each function says which parallel-rdp shader or function it follows. Nothing here comes
//! from Angrylion or from parallel-rdp's Angrylion replayer.
//!
//! ```text
//! Copyright (c) 2020 Themaister
//!
//! Permission is hereby granted, free of charge, to any person obtaining
//! a copy of this software and associated documentation files (the
//! "Software"), to deal in the Software without restriction, including
//! without limitation the rights to use, copy, modify, merge, publish,
//! distribute, sublicense, and/or sell copies of the Software, and to
//! permit persons to whom the Software is furnished to do so, subject to
//! the following conditions:
//!
//! The above copyright notice and this permission notice shall be
//! included in all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
//! EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
//! MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
//! IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
//! CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
//! TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
//! SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//! ```
//!
//! The same notice is in `rdp/LICENSE-parallel-rdp`.

mod parallel;
mod pixel;
mod raster;
mod texture;
mod tmem;

pub use parallel::{RdpHostQueue, RdpWorker, MAX_BATCH_ROWS, STRIP_ROWS, STRIP_SHIFT};

use std::sync::{Arc, OnceLock};

fn zero_tmem() -> &'static Arc<[u16; 2048]> {
    static ZERO: OnceLock<Arc<[u16; 2048]>> = OnceLock::new();
    ZERO.get_or_init(|| Arc::new([0u16; 2048]))
}

#[inline(never)]
fn all_ff(slice: &[u8]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let (chunks, rem) = slice.as_chunks::<64>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` is 64 contiguous readable bytes; Wasm `v128.load` accepts any alignment.
            unsafe {
                let a = v128_load(p.cast::<v128>());
                let b = v128_load(p.add(16).cast::<v128>());
                let c2 = v128_load(p.add(32).cast::<v128>());
                let d = v128_load(p.add(48).cast::<v128>());
                let combined = v128_and(v128_and(a, b), v128_and(c2, d));
                if !u8x16_all_true(u8x16_eq(combined, u8x16_splat(0xff))) {
                    return false;
                }
            }
        }
        rem.iter().all(|&b| b == 0xff)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (blocks, rem) = slice.as_chunks::<64>();
        for block in blocks {
            let (words, _) = block.as_chunks::<8>();
            let w = u64::from_ne_bytes(words[0])
                & u64::from_ne_bytes(words[1])
                & u64::from_ne_bytes(words[2])
                & u64::from_ne_bytes(words[3])
                & u64::from_ne_bytes(words[4])
                & u64::from_ne_bytes(words[5])
                & u64::from_ne_bytes(words[6])
                & u64::from_ne_bytes(words[7]);
            if w != u64::MAX {
                return false;
            }
        }
        let (words, tail) = rem.as_chunks::<8>();
        for w in words {
            if u64::from_ne_bytes(*w) != u64::MAX {
                return false;
            }
        }
        tail.iter().all(|&b| b == 0xff)
    }
}

/// DPC registers (physical addresses).
pub const START: u32 = 0x0410_0000;
pub const END: u32 = START + 4;
pub const CURRENT: u32 = START + 8;
pub const STATUS: u32 = START + 12;
pub const CLOCK: u32 = START + 16;
pub const BUFBUSY: u32 = START + 20;
pub const PIPEBUSY: u32 = START + 24;
pub const TMEM: u32 = START + 28;
/// MI_INTERRUPT bit raised by SYNC_FULL.
pub const MI_DP: u32 = 32;
/// MI_MODE write bit that acknowledges the DP interrupt.
pub const CLEAR_DP: u32 = 1 << 11;

/// The longest command, in 64-bit words (shaded, textured, Z-buffered triangle).
const MAX_CMD_WORDS: usize = 22;

/// Bytes of saved RDP state: registers and tiles (240), TMEM (4096), then two hidden bits for
/// every 16-bit word of the largest RDRAM, four words to a byte.
pub const STATE_BYTES: usize = FIXED_BYTES + HIDDEN_BYTES;
const FIXED_BYTES: usize = 240 + 4096;
const HIDDEN_BYTES: usize = crate::EXPANDED_RDRAM_SIZE / 8;
const VERSION: u8 = 1;

/// What a run did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunOutcome {
    /// Half-open RDRAM byte range `[lo, hi)` covering every byte written.
    pub dirty_range: Option<(usize, usize)>,
    /// Disjoint dirty sub-ranges (e.g., color buffer + Z-buffer separately) so
    /// unrelated code/data pages between them are never falsely invalidated.
    pub dirty_ranges: [(usize, usize); 4],
    pub dirty_range_count: u8,
    /// A SYNC_FULL ran.
    pub sync_full: bool,
    /// Commands executed.
    pub cmds: u32,
}

impl RunOutcome {
    #[inline]
    pub fn dirty_ranges(&self) -> &[(usize, usize)] {
        &self.dirty_ranges[..self.dirty_range_count as usize]
    }
}

/// Bytes of RDRAM changed by a run, tracking up to 4 disjoint buffer ranges.
#[derive(Clone, Copy, Default)]
pub(crate) struct Dirty {
    ranges: [(usize, usize); 4],
    count: usize,
}

impl Dirty {
    #[inline]
    pub(crate) fn mark(&mut self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at + len;
        for i in 0..self.count {
            let (lo, hi) = self.ranges[i];
            if at <= hi.saturating_add(4096) && end.saturating_add(4096) >= lo {
                self.ranges[i] = (lo.min(at), hi.max(end));
                return;
            }
        }
        if self.count < 4 {
            self.ranges[self.count] = (at, end);
            self.count += 1;
            return;
        }
        let mut best = 0usize;
        let mut best_dist = usize::MAX;
        for i in 0..4 {
            let (lo, hi) = self.ranges[i];
            let dist = if at > hi { at - hi } else { lo.saturating_sub(end) };
            if dist < best_dist {
                best_dist = dist;
                best = i;
            }
        }
        let (lo, hi) = self.ranges[best];
        self.ranges[best] = (lo.min(at), hi.max(end));
    }

    fn range(&self) -> Option<(usize, usize)> {
        if self.count == 0 {
            return None;
        }
        let (mut lo, mut hi) = self.ranges[0];
        for i in 1..self.count {
            lo = lo.min(self.ranges[i].0);
            hi = hi.max(self.ranges[i].1);
        }
        Some((lo, hi))
    }
}

/// 16-bit RDRAM words per hidden-bit page (4 KiB of RDRAM).
pub(crate) const HPAGE: usize = 2048;

/// Static default page (power-on value 3) for read-only scanline lookups of untouched pages.
pub(crate) static DEFAULT_HIDDEN_PAGE: [u8; HPAGE] = [3u8; HPAGE];

/// The two hidden RDRAM bits of every 16-bit word, which only the RDP uses
/// (LLP 0004 D4). Absent pages hold the power-on value, 3 (parallel-rdp
/// `clear_hidden_rdram`). Pages are shared between clones until written.
#[derive(Clone, Default)]
pub(crate) struct Hidden {
    pages: Vec<Option<Arc<[u8; HPAGE]>>>,
    /// Per-page cached sync hash: `0` = uncomputed, `1` = all-3s (empty), `>= 2` = page hash.
    hashes: Vec<std::cell::Cell<u64>>,
}

impl Hidden {
    #[inline]
    fn ensure_len(&mut self, len: usize) {
        if len > self.pages.len() {
            self.pages.resize(len, None);
            self.hashes.resize_with(len, || std::cell::Cell::new(0));
        }
    }
    #[inline]
    pub(crate) fn get(&self, h: usize) -> u8 {
        match self.pages.get(h / HPAGE) {
            Some(Some(p)) => p[h % HPAGE],
            _ => 3,
        }
    }
    #[inline]
    pub(crate) fn set(&mut self, h: usize, v: u8) {
        let page = h / HPAGE;
        if page >= self.pages.len() {
            if v == 3 {
                return;
            }
            self.ensure_len(page + 1);
        }
        if v == 3 && self.pages[page].is_none() {
            return;
        }
        let p = self.pages[page].get_or_insert_with(|| Arc::new([3; HPAGE]));
        if p[h % HPAGE] != v {
            Arc::make_mut(p)[h % HPAGE] = v;
            self.hashes[page].set(0);
        }
    }
    /// `set(h, v)` for every `h` in `h0..h1`.
    pub(crate) fn set_range(&mut self, h0: usize, h1: usize, v: u8) {
        let mut h = h0;
        while h < h1 {
            let page = h / HPAGE;
            let end = ((page + 1) * HPAGE).min(h1);
            if page >= self.pages.len() {
                if v == 3 {
                    h = end;
                    continue;
                }
                self.ensure_len(page + 1);
            }
            if !(v == 3 && self.pages[page].is_none()) {
                let p = self.pages[page].get_or_insert_with(|| Arc::new([3; HPAGE]));
                let range = h % HPAGE..h % HPAGE + (end - h);
                if p[range.clone()].iter().any(|&b| b != v) {
                    Arc::make_mut(p)[range].fill(v);
                    self.hashes[page].set(0);
                }
            }
            h = end;
        }
    }
    #[inline(always)]
    fn ensure_unique(slot: &mut Option<Arc<[u8; HPAGE]>>) -> &mut [u8; HPAGE] {
        if slot
            .as_ref()
            .is_some_and(|p| Arc::strong_count(p) == 1 && Arc::weak_count(p) == 0)
        {
            Arc::get_mut(slot.as_mut().unwrap()).unwrap()
        } else {
            Self::ensure_unique_cold(slot)
        }
    }

    #[cold]
    #[inline(never)]
    fn ensure_unique_cold(slot: &mut Option<Arc<[u8; HPAGE]>>) -> &mut [u8; HPAGE] {
        let p = slot.get_or_insert_with(|| Arc::new([3; HPAGE]));
        Arc::make_mut(p)
    }

    #[inline]
    pub(crate) fn page_mut(&mut self, page: usize) -> &mut [u8; HPAGE] {
        self.ensure_len(page + 1);
        self.hashes[page].set(0);
        Self::ensure_unique(&mut self.pages[page])
    }
    #[inline]
    pub(crate) fn two_pages_mut(
        &mut self,
        p0: usize,
        p1: usize,
    ) -> Option<(&mut [u8; HPAGE], &mut [u8; HPAGE])> {
        if p0 == p1 {
            return None;
        }
        let max = p0.max(p1);
        self.ensure_len(max + 1);
        self.hashes[p0].set(0);
        self.hashes[p1].set(0);
        if p0 < p1 {
            let (lo, hi) = self.pages.split_at_mut(p1);
            let a = Self::ensure_unique(&mut lo[p0]);
            let b = Self::ensure_unique(&mut hi[0]);
            Some((a, b))
        } else {
            let (lo, hi) = self.pages.split_at_mut(p0);
            let b = Self::ensure_unique(&mut lo[p1]);
            let a = Self::ensure_unique(&mut hi[0]);
            Some((a, b))
        }
    }
    #[inline]
    pub(crate) fn page_mut_and_ref(
        &mut self,
        w_page: usize,
        r_page: usize,
    ) -> Option<(&mut [u8; HPAGE], &[u8; HPAGE])> {
        if w_page == r_page {
            return None;
        }
        self.ensure_len(w_page + 1);
        self.hashes[w_page].set(0);
        if w_page < r_page {
            let (lo, hi) = self.pages.split_at_mut(w_page + 1);
            let w = Self::ensure_unique(&mut lo[w_page]);
            let r: &[u8; HPAGE] = match hi.get(r_page - w_page - 1) {
                Some(Some(p)) => p,
                _ => &DEFAULT_HIDDEN_PAGE,
            };
            Some((w, r))
        } else {
            let (lo, hi) = self.pages.split_at_mut(w_page);
            let w = Self::ensure_unique(&mut hi[0]);
            let r: &[u8; HPAGE] = match lo.get(r_page) {
                Some(Some(p)) => p,
                _ => &DEFAULT_HIDDEN_PAGE,
            };
            Some((w, r))
        }
    }
    fn page(&self, i: usize) -> Option<&[u8; HPAGE]> {
        match self.pages.get(i) {
            Some(Some(p)) if !all_threes(&p[..]) => Some(p),
            _ => None,
        }
    }
    #[inline]
    fn page_sync_hash(&self, i: usize) -> u64 {
        let Some(Some(p)) = self.pages.get(i) else {
            return 1;
        };
        let cached = self.hashes[i].get();
        if cached != 0 {
            return cached;
        }
        let v = if all_threes(&p[..]) {
            1
        } else {
            let h = crate::memory_digest::hash_slice_fast(&p[..]);
            if h < 2 { h | 2 } else { h }
        };
        self.hashes[i].set(v);
        v
    }

    /// Copy `dst.len()` unpacked hidden-bit bytes (values `0..=3`) starting at 16-bit word `base_word`.
    pub(crate) fn copy_out(&self, base_word: usize, dst: &mut [u8]) {
        let mut h = base_word;
        let mut out_off = 0usize;
        let total = dst.len();
        while out_off < total {
            let page = h / HPAGE;
            let po = h & (HPAGE - 1);
            let n = (HPAGE - po).min(total - out_off);
            match self.pages.get(page) {
                Some(Some(p)) => dst[out_off..out_off + n].copy_from_slice(&p[po..po + n]),
                _ => dst[out_off..out_off + n].fill(3),
            }
            h += n;
            out_off += n;
        }
    }

    /// True if every hidden byte in `base_word..base_word+count` is guaranteed default `3`
    /// (all covered sparse pages are `None`, zero byte scanning).
    pub(crate) fn is_all_default(&self, base_word: usize, count: usize) -> bool {
        if count == 0 {
            return true;
        }
        let first = base_word / HPAGE;
        let last = (base_word + count - 1) / HPAGE;
        let end = last.min(self.pages.len().saturating_sub(1));
        if first >= self.pages.len() {
            return true;
        }
        for p in &self.pages[first..=end] {
            if p.is_some() {
                return false;
            }
        }
        true
    }

    /// Reset `count` unpacked hidden bytes starting at `base_word` back to default `3`,
    /// keeping sparse `None` pages untouched and freeing whole reset pages back to `None`.
    pub(crate) fn fill_default(&mut self, base_word: usize, count: usize) {
        let mut h = base_word;
        let mut rem = count;
        while rem > 0 {
            let page = h / HPAGE;
            let po = h & (HPAGE - 1);
            let n = (HPAGE - po).min(rem);
            if page < self.pages.len() {
                if po == 0 && n == HPAGE {
                    self.pages[page] = None;
                    self.hashes[page].set(1);
                } else if let Some(p) = &mut self.pages[page] {
                    if !all_threes(&p[po..po + n]) {
                        Arc::make_mut(p)[po..po + n].fill(3);
                        self.hashes[page].set(0);
                    }
                }
            }
            h += n;
            rem -= n;
        }
    }

    /// Copy `src` into `self`, reusing `pages` and `hashes` Vec allocations.
    pub(crate) fn restore_from(&mut self, src: &Hidden) {
        self.pages.clear();
        self.pages.extend(src.pages.iter().cloned());
        self.hashes.clear();
        self.hashes.extend(src.hashes.iter().cloned());
    }

    /// Copy `src.len()` unpacked hidden-bit bytes (values `0..=3`) into `Hidden` starting at `base_word`,
    /// keeping untouched default pages (`None`, all 3s) sparse.
    pub(crate) fn copy_in(&mut self, base_word: usize, src: &[u8]) {
        let mut h = base_word;
        let mut in_off = 0usize;
        let total = src.len();
        while in_off < total {
            let page = h / HPAGE;
            let po = h & (HPAGE - 1);
            let n = (HPAGE - po).min(total - in_off);
            let slice = &src[in_off..in_off + n];
            if page >= self.pages.len() {
                if all_threes(slice) {
                    h += n;
                    in_off += n;
                    continue;
                }
                self.ensure_len(page + 1);
            }
            if self.pages[page].is_none() && all_threes(slice) {
                h += n;
                in_off += n;
                continue;
            }
            let p = self.pages[page].get_or_insert_with(|| Arc::new([3; HPAGE]));
            if p[po..po + n] != *slice {
                Arc::make_mut(p)[po..po + n].copy_from_slice(slice);
                self.hashes[page].set(0);
            }
            h += n;
            in_off += n;
        }
    }
}

#[inline(never)]
fn all_threes(slice: &[u8]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let p3 = u8x16_splat(3);
        let (chunks, rem) = slice.as_chunks::<64>();
        for c in chunks {
            let p = c.as_ptr();
            // SAFETY: `c` is 64 contiguous readable bytes; Wasm `v128.load` accepts any alignment.
            unsafe {
                let d0 = v128_xor(v128_load(p.cast::<v128>()), p3);
                let d1 = v128_xor(v128_load(p.add(16).cast::<v128>()), p3);
                let d2 = v128_xor(v128_load(p.add(32).cast::<v128>()), p3);
                let d3 = v128_xor(v128_load(p.add(48).cast::<v128>()), p3);
                if v128_any_true(v128_or(v128_or(d0, d1), v128_or(d2, d3))) {
                    return false;
                }
            }
        }
        let (chunks16, tail) = rem.as_chunks::<16>();
        for c in chunks16 {
            unsafe {
                if v128_any_true(v128_xor(v128_load(c.as_ptr().cast::<v128>()), p3)) {
                    return false;
                }
            }
        }
        tail.iter().all(|&b| b == 3)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut chunks = slice.chunks_exact(8);
        for c in &mut chunks {
            if u64::from_ne_bytes(c.try_into().unwrap()) != 0x0303_0303_0303_0303 {
                return false;
            }
        }
        chunks.remainder().iter().all(|&b| b == 3)
    }
}

impl PartialEq for Hidden {
    fn eq(&self, other: &Self) -> bool {
        (0..self.pages.len().max(other.pages.len())).all(|i| self.page(i) == other.page(i))
    }
}
impl Eq for Hidden {}

impl core::fmt::Debug for Hidden {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let used = (0..self.pages.len()).filter(|&i| self.page(i).is_some()).count();
        write!(f, "Hidden({used} pages)")
    }
}

/// Reusable temporary scratch owned by [`RdpState`] so every `stream_bytes` /
/// FIFO flush avoids zeroing ~11.6 KiB on the stack. Excluded from equality and
/// clones (rollback snapshots start empty and never copy scratch).
#[derive(Default)]
pub(crate) struct RdpScratch {
    span: Option<Box<raster::SpanScratch>>,
    pub(crate) ctx_cache: Option<Box<raster::CtxCache>>,
    cmd_buf: Vec<u8>,
    /// Scanline-band partitioning for parallel `RdpWorker`:
    /// `0` = Host single-threaded (no strip tracking), `1` = 1-worker full-screen with strip tracking,
    /// `> 1` = interleaved 8-row scanline bands with strip tracking.
    pub(crate) band_workers: u32,
    pub(crate) band_index: u32,
    /// Bitmasks of 8-row strips touched by a parallel `RdpWorker` since the last sync.
    pub(crate) dirty_c_strips: u64,
    pub(crate) dirty_z_strips: u64,
    /// Bit 0: cached `Ctx` + memory-read flags valid. Bit 1: cached `FastKernel` valid.
    pub(crate) cache_flags: u8,
    /// Bitmask of decoded `Ctx::tiles[0..8]` entries currently in sync with `RdpState`.
    pub(crate) tiles_valid: u8,
    /// True when `Ctx::tlut_rgba16` and `Ctx::tlut_pal_uniform` match `RdpState::tmem[0x400..0x800]`.
    pub(crate) tlut_valid: bool,
}

impl RdpScratch {
    #[inline(always)]
    pub(crate) fn invalidate_ctx(&mut self) {
        self.cache_flags = 0;
    }

    #[inline(always)]
    pub(crate) fn invalidate_tile(&mut self, tile: usize) {
        self.tiles_valid &= !(1u8 << tile);
        self.cache_flags &= !2;
    }

    #[inline(always)]
    pub(crate) fn invalidate_tmem(&mut self) {
        self.tlut_valid = false;
    }

    #[inline(always)]
    pub(crate) fn invalidate_all(&mut self) {
        self.cache_flags = 0;
        self.tiles_valid = 0;
        self.tlut_valid = false;
    }
}

impl Clone for RdpScratch {
    fn clone(&self) -> Self {
        Self::default()
    }
}
impl PartialEq for RdpScratch {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for RdpScratch {}
impl core::fmt::Debug for RdpScratch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("RdpScratch")
    }
}

/// Everything the RDP remembers between commands. Most of it is kept as the raw command words
/// and decoded when a primitive is drawn, so saving it is a copy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdpState {
    pub(crate) other_modes: u64,
    pub(crate) combine: u64,
    pub(crate) scissor: u64,
    /// The whole Set Primitive Color command: min level and LOD fraction in the high word.
    pub(crate) prim: u64,
    pub(crate) env: u32,
    pub(crate) fog: u32,
    pub(crate) blend: u32,
    pub(crate) fill: u32,
    /// Low word of Set Primitive Depth: Z in the high half, delta Z in the low half.
    pub(crate) prim_depth: u32,
    pub(crate) mask_image: u32,
    pub(crate) convert: u64,
    pub(crate) key_gb: u64,
    pub(crate) key_r: u64,
    pub(crate) tex_image: u64,
    pub(crate) color_image: u64,
    /// Raw Set Tile commands.
    pub(crate) tiles: [u64; 8],
    /// slo, shi, tlo, thi, 12 bits each, low to high.
    pub(crate) tile_sizes: [u64; 8],
    /// Primitives drawn since power-on; seeds the noise hash (LLP 0004 D5).
    pub(crate) prims: u32,
    /// TMEM in parallel-rdp's layout: 2048 16-bit words, entry `p` holding logical word `p ^ 1`.
    /// Copy-on-write `Arc` makes rollback snapshots O(1) when TMEM is unmodified.
    pub(crate) tmem: Arc<[u16; 2048]>,
    pub(crate) hidden: Hidden,
    pub(crate) scratch: RdpScratch,
}

impl Default for RdpState {
    fn default() -> Self {
        Self::new()
    }
}

pub(super) fn command_words(op: u8) -> Option<usize> {
    // N64brew, Reality Display Processor/Commands.
    Some(match op {
        0x00 => 1,
        0x08 => 4,
        0x09 => 6,
        0x0a => 12,
        0x0b => 14,
        0x0c => 12,
        0x0d => 14,
        0x0e => 20,
        0x0f => 22,
        0x24 | 0x25 => 2,
        0x26..=0x30 | 0x32..=0x3f => 1,
        _ => return None,
    })
}

impl RdpState {
    pub fn new() -> Self {
        Self {
            other_modes: 0,
            combine: 0,
            scissor: 0,
            prim: 0,
            env: 0,
            fog: 0,
            blend: 0,
            fill: 0,
            prim_depth: 0,
            mask_image: 0,
            convert: 0,
            key_gb: 0,
            key_r: 0,
            tex_image: 0,
            color_image: 0,
            tiles: [0; 8],
            tile_sizes: [0; 8],
            prims: 0,
            tmem: Arc::clone(zero_tmem()),
            hidden: Hidden::default(),
            scratch: RdpScratch::default(),
        }
    }

    /// Restore all architectural RDP state from `src` in-place while keeping `self.scratch`
    /// heap buffers (`SpanScratch`, `CtxCache`, `cmd_buf`) allocated across rollbacks.
    pub(crate) fn restore_from(&mut self, src: &RdpState) {
        self.other_modes = src.other_modes;
        self.combine = src.combine;
        self.scissor = src.scissor;
        self.prim = src.prim;
        self.env = src.env;
        self.fog = src.fog;
        self.blend = src.blend;
        self.fill = src.fill;
        self.prim_depth = src.prim_depth;
        self.mask_image = src.mask_image;
        self.convert = src.convert;
        self.key_gb = src.key_gb;
        self.key_r = src.key_r;
        self.tex_image = src.tex_image;
        self.color_image = src.color_image;
        self.tiles = src.tiles;
        self.tile_sizes = src.tile_sizes;
        self.prims = src.prims;
        self.tmem = Arc::clone(&src.tmem);
        self.hidden.restore_from(&src.hidden);
        self.scratch.invalidate_all();
    }

    /// A partial command held between deliveries is well formed: shorter than its command, a
    /// known opcode, and zero past its end.
    #[inline]
    pub fn valid_pending_cmd(buf: &[u64; 21], len: u8) -> bool {
        let len = len as usize;
        if len > buf.len() || buf[len..].iter().fold(0u64, |a, &w| a | w) != 0 {
            return false;
        }
        if len == 0 {
            return true;
        }
        matches!(command_words((buf[0] >> 56) as u8 & 0x3f), Some(n) if len < n)
    }

    /// Copy `ram[start..end]` into a persistent scratch buffer and stream it.
    /// Avoids an 8 KiB stack `memset` or heap allocation on every FIFO flush.
    pub fn stream_rdram(
        &mut self,
        ram: &mut [u8],
        start: usize,
        end: usize,
        pending: &mut [u64; 21],
        pending_len: &mut u8,
    ) -> Result<RunOutcome, ()> {
        let mut cmd_buf = core::mem::take(&mut self.scratch.cmd_buf);
        cmd_buf.clear();
        cmd_buf.extend_from_slice(&ram[start..end]);
        let res = self.stream_bytes(ram, &cmd_buf, (start, end), pending, pending_len);
        self.scratch.cmd_buf = cmd_buf;
        res
    }

    /// Run the bytes of a command list. A command cut off at the end is kept in `pending` and
    /// finished by the next call. `_list_span` is the RDRAM range the list was read from, if any
    /// (the list has already been copied out, so drawing over it is safe).
    pub fn stream_bytes(
        &mut self,
        ram: &mut [u8],
        cmd_bytes: &[u8],
        _list_span: (usize, usize),
        pending: &mut [u64; 21],
        pending_len: &mut u8,
    ) -> Result<RunOutcome, ()> {
        if cmd_bytes.len() % 8 != 0 || !Self::valid_pending_cmd(pending, *pending_len) {
            return Err(());
        }
        let mut out = Run::default();
        let mut scratch = self
            .scratch
            .span
            .take()
            .unwrap_or_else(|| Box::new(raster::SpanScratch::new()));
        let res = self.stream_bytes_inner(ram, cmd_bytes, pending, pending_len, &mut out, &mut scratch);
        self.scratch.span = Some(scratch);
        res
    }

    fn stream_bytes_inner(
        &mut self,
        ram: &mut [u8],
        cmd_bytes: &[u8],
        pending: &mut [u64; 21],
        pending_len: &mut u8,
        out: &mut Run,
        scratch: &mut raster::SpanScratch,
    ) -> Result<RunOutcome, ()> {
        let mut words = cmd_bytes
            .chunks_exact(8)
            .map(|c| u64::from_be_bytes(c.try_into().unwrap()));
        let mut buf = [0u64; MAX_CMD_WORDS];
        let mut have = *pending_len as usize;
        if have > 0 {
            buf[..have].copy_from_slice(&pending[..have]);
        }
        loop {
            if have == 0 {
                match words.next() {
                    Some(w) => {
                        buf[0] = w;
                        have = 1;
                    }
                    None => break,
                }
            }
            let op = (buf[0] >> 56) as u8 & 0x3f;
            let need = command_words(op).ok_or(())?;
            while have < need {
                match words.next() {
                    Some(w) => {
                        buf[have] = w;
                        have += 1;
                    }
                    None => {
                        if (*pending_len as usize) > have {
                            pending[have..*pending_len as usize].fill(0);
                        }
                        pending[..have].copy_from_slice(&buf[..have]);
                        *pending_len = have as u8;
                        return Ok(core::mem::take(out).finish());
                    }
                }
            }
            self.execute(ram, &buf[..need], out, scratch)?;
            have = 0;
        }
        if *pending_len != 0 {
            pending[..*pending_len as usize].fill(0);
            *pending_len = 0;
        }
        Ok(core::mem::take(out).finish())
    }

    /// Run a whole list from RDRAM `start..end` (no command may be left unfinished).
    pub fn run_list(&mut self, ram: &mut [u8], start: usize, end: usize) -> Result<RunOutcome, ()> {
        if start > end || end > ram.len() {
            return Err(());
        }
        let list = ram[start..end].to_vec();
        self.run_list_slice(ram, &list)
    }

    /// Run a whole list held outside RDRAM (no command may be left unfinished).
    pub fn run_list_slice(&mut self, ram: &mut [u8], cmd_bytes: &[u8]) -> Result<RunOutcome, ()> {
        let mut pending = [0u64; 21];
        let mut len = 0u8;
        let out = self.stream_bytes(ram, cmd_bytes, (0, 0), &mut pending, &mut len)?;
        if len != 0 {
            return Err(());
        }
        Ok(out)
    }

    /// Apply a pure 1-word register-setting RDP command (`0x2a..=0x2f`, `0x32`, `0x35`,
    /// `0x37..=0x3c`, `0x3e`, `0x3f`). Returns the corresponding `RdpHostQueue::dirty_regs`
    /// bit index (`0..=28`) if any field changed (`29` for `0x3f`), or `-1` if unchanged.
    #[inline(never)]
    pub(super) fn apply_reg_word(&mut self, op: u8, word: u64) -> i32 {
        let w1 = word as u32;
        match op {
            0x2a => if self.key_gb != word { self.key_gb = word; self.scratch.invalidate_ctx(); 26 } else { -1 },
            0x2b => if self.key_r != word { self.key_r = word; self.scratch.invalidate_ctx(); 27 } else { -1 },
            0x2c => if self.convert != word { self.convert = word; self.scratch.invalidate_ctx(); 25 } else { -1 },
            0x2d => if self.scissor != word {
                if (self.scissor ^ word) & (1 << 25) != 0 {
                    self.scratch.invalidate_ctx();
                }
                self.scissor = word;
                18
            } else {
                -1
            },
            0x2e => if self.prim_depth != w1 { self.prim_depth = w1; self.scratch.invalidate_ctx(); 24 } else { -1 },
            0x2f => if self.other_modes != word { self.other_modes = word; self.scratch.invalidate_ctx(); 16 } else { -1 },
            0x32 => {
                let w0 = (word >> 32) as u32;
                let tile = ((w1 >> 24) & 7) as usize;
                let sz = sizes_of(w0, w1);
                if self.tile_sizes[tile] != sz {
                    self.tile_sizes[tile] = sz;
                    self.scratch.invalidate_tile(tile);
                    8 + tile as i32
                } else {
                    -1
                }
            }
            0x35 => {
                let tile = ((w1 >> 24) & 7) as usize;
                if self.tiles[tile] != word {
                    self.tiles[tile] = word;
                    self.scratch.invalidate_tile(tile);
                    tile as i32
                } else {
                    -1
                }
            }
            0x37 => if self.fill != w1 { self.fill = w1; self.scratch.invalidate_ctx(); 23 } else { -1 },
            0x38 => if self.fog != w1 { self.fog = w1; self.scratch.invalidate_ctx(); 21 } else { -1 },
            0x39 => if self.blend != w1 { self.blend = w1; self.scratch.invalidate_ctx(); 22 } else { -1 },
            0x3a => if self.prim != word { self.prim = word; self.scratch.invalidate_ctx(); 19 } else { -1 },
            0x3b => if self.env != w1 { self.env = w1; self.scratch.invalidate_ctx(); 20 } else { -1 },
            0x3c => if self.combine != word { self.combine = word; self.scratch.invalidate_ctx(); 17 } else { -1 },
            0x3e => {
                let m = w1 & 0x00ff_ffff;
                if self.mask_image != m {
                    self.mask_image = m;
                    self.scratch.invalidate_ctx();
                    28
                } else {
                    -1
                }
            }
            0x3f => if self.color_image != word { self.color_image = word; self.scratch.invalidate_ctx(); 29 } else { -1 },
            _ => -1,
        }
    }

    #[inline(never)]
    pub(super) fn state_regs_array(&self) -> [u64; 29] {
        let mut dst = [0u64; 29];
        dst[0] = self.other_modes;
        dst[1] = self.combine;
        dst[2] = self.scissor;
        dst[3] = self.prim;
        dst[4] = (u64::from(self.env) << 32) | u64::from(self.fog);
        dst[5] = (u64::from(self.blend) << 32) | u64::from(self.fill);
        dst[6] = (u64::from(self.prim_depth) << 32) | u64::from(self.mask_image);
        dst[7] = self.convert;
        dst[8] = self.key_gb;
        dst[9] = self.key_r;
        dst[10] = self.tex_image;
        dst[11] = self.color_image;
        dst[12..20].copy_from_slice(&self.tiles);
        dst[20..28].copy_from_slice(&self.tile_sizes);
        dst[28] = u64::from(self.prims);
        dst
    }

    #[inline]
    pub(in crate::rdp) fn execute(
        &mut self,
        ram: &mut [u8],
        cmd: &[u64],
        out: &mut Run,
        scratch: &mut raster::SpanScratch,
    ) -> Result<(), ()> {
        let w0 = (cmd[0] >> 32) as u32;
        let w1 = cmd[0] as u32;
        let op = (w0 >> 24) as u8 & 0x3f;
        out.cmds += 1;
        // State commands follow parallel-rdp `rdp_device.cpp` (`op_set_*`).
        match op {
            0x00 | 0x26 | 0x27 | 0x28 => {}
            0x08..=0x0f => {
                raster::triangle(self, ram, op, cmd, &mut out.dirty, scratch)?;
            }
            0x24 | 0x25 => {
                let w2 = (cmd[1] >> 32) as u32;
                let w3 = cmd[1] as u32;
                raster::texture_rectangle(self, ram, [w0, w1, w2, w3], op == 0x25, &mut out.dirty, scratch)?;
            }
            0x29 => out.sync_full = true,
            0x35 => {
                let tile = ((w1 >> 24) & 7) as usize;
                if self.tiles[tile] != cmd[0] {
                    self.tiles[tile] = cmd[0];
                    self.scratch.invalidate_tile(tile);
                }
            }
            0x32 => {
                let tile = ((w1 >> 24) & 7) as usize;
                let sz = sizes_of(w0, w1);
                if self.tile_sizes[tile] != sz {
                    self.tile_sizes[tile] = sz;
                    self.scratch.invalidate_tile(tile);
                }
            }
            0x2a..=0x2f | 0x37..=0x3c | 0x3e | 0x3f => {
                self.apply_reg_word(op, cmd[0]);
            }
            0x30 => tmem::load(self, ram, tmem::Mode::Tlut, w0, w1)?,
            0x33 => tmem::load(self, ram, tmem::Mode::Block, w0, w1)?,
            0x34 => tmem::load(self, ram, tmem::Mode::Tile, w0, w1)?,
            0x36 => raster::fill_rectangle(self, ram, w0, w1, &mut out.dirty, scratch)?,
            0x3d => self.tex_image = cmd[0],
            _ => return Err(()),
        }
        Ok(())
    }

    /// Write [`STATE_BYTES`] directly into `out` with zero temporary heap allocations.
    #[inline(never)]
    pub fn write_bytes(&self, out: &mut [u8]) {
        assert_eq!(out.len(), STATE_BYTES);
        self.write_fixed_slice(&mut out[..FIXED_BYTES]);
        let packed = &mut out[FIXED_BYTES..];
        packed.fill(0xff);
        for (i, page) in self.hidden.pages.iter().enumerate() {
            if let Some(p) = page {
                let dst = &mut packed[i * (HPAGE / 4)..(i + 1) * (HPAGE / 4)];
                for (out_b, q) in dst.iter_mut().zip(p.chunks_exact(4)) {
                    *out_b = q[0] << 6 | q[1] << 4 | q[2] << 2 | q[3];
                }
            }
        }
    }

    /// The saved form: [`STATE_BYTES`] bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = vec![0u8; STATE_BYTES];
        self.write_bytes(&mut b);
        b
    }

    #[inline(never)]
    fn write_fixed_slice(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), FIXED_BYTES);
        out[0] = VERSION;
        out[1..8].fill(0);
        let mut q = self.state_regs_array();
        q[28] = u64::from(self.prims) << 32;
        crate::checkpoint::write_be_u64s(&mut out[8..240], &q);
        crate::checkpoint::write_be_u16s(&mut out[240..FIXED_BYTES], &self.tmem[..]);
    }

    /// Decode [`RdpState::to_bytes`]; `None` unless it is exactly that form.
    #[inline(never)]
    pub fn from_bytes(bytes: &[u8], ram_len: usize) -> Option<Self> {
        if bytes.len() != STATE_BYTES || bytes[0] != VERSION || bytes[1..8] != [0; 7] || ram_len > crate::EXPANDED_RDRAM_SIZE {
            return None;
        }
        let mut q = [0u64; 29];
        crate::checkpoint::read_be_u64s(&bytes[8..240], &mut q);
        let mut s = Self::new();
        [s.other_modes, s.combine, s.scissor, s.prim] = [q[0], q[1], q[2], q[3]];
        s.env = (q[4] >> 32) as u32;
        s.fog = q[4] as u32;
        s.blend = (q[5] >> 32) as u32;
        s.fill = q[5] as u32;
        s.prim_depth = (q[6] >> 32) as u32;
        s.mask_image = q[6] as u32;
        [s.convert, s.key_gb, s.key_r, s.tex_image, s.color_image] = [q[7], q[8], q[9], q[10], q[11]];
        s.tiles.copy_from_slice(&q[12..20]);
        s.tile_sizes.copy_from_slice(&q[20..28]);
        s.prims = (q[28] >> 32) as u32;
        if (q[28] as u32) != 0 || s.mask_image >> 24 != 0 || s.tile_sizes.iter().any(|&v| v >> 48 != 0) {
            return None;
        }
        let tmem_bytes = &bytes[240..FIXED_BYTES];
        if !crate::memory_digest::blank(tmem_bytes.try_into().unwrap()) {
            let tm = Arc::make_mut(&mut s.tmem);
            crate::checkpoint::read_be_u16s(tmem_bytes, &mut tm[..]);
        }
        let hidden = &bytes[FIXED_BYTES..];
        let active_bytes = ram_len / 8;
        // Words past the end of RDRAM keep their power-on value.
        if !all_ff(&hidden[active_bytes..]) {
            return None;
        }
        const PACKED_PAGE: usize = HPAGE / 4;
        for (page, chunk) in hidden[..active_bytes].chunks(PACKED_PAGE).enumerate() {
            if !all_ff(chunk) {
                let dst = s.hidden.page_mut(page);
                for (k, &p) in chunk.iter().enumerate() {
                    if p != 0xff {
                        let base = k * 4;
                        dst[base] = (p >> 6) & 3;
                        dst[base + 1] = (p >> 4) & 3;
                        dst[base + 2] = (p >> 2) & 3;
                        dst[base + 3] = p & 3;
                    }
                }
            }
        }
        Some(s)
    }

    /// Fold the state into an FNV-1a hash. Equal states hash equal.
    #[inline(never)]
    pub fn hash_into(&self, seed: u64) -> u64 {
        let mut fixed = [0u8; FIXED_BYTES];
        self.write_fixed_slice(&mut fixed);
        let mut h = crate::fnv(seed, &fixed);
        for i in 0..self.hidden.pages.len() {
            if let Some(p) = self.hidden.page(i) {
                h = crate::fnv(h, &(i as u32).to_be_bytes());
                h = crate::fnv(h, p);
            }
        }
        h
    }

    /// Allocation-free, 4-lane word-hashed state digest for `Machine::sync_digest`.
    #[inline(never)]
    pub fn sync_hash_into(&self, mut h: u64) -> u64 {
        use crate::memory_digest::mix64;
        for w in self.state_regs_array() {
            h = mix64(h, w);
        }
        // 4-lane parallel word hash of TMEM (endian-independent).
        let mut h0 = 0x243F_6A88_85A3_08D3u64;
        let mut h1 = 0x1319_8A2E_0370_7344u64;
        let mut h2 = 0xA409_3822_299F_31D0u64;
        let mut h3 = 0x082E_FA98_EC4E_6C89u64;
        const P1: u64 = 0x9E37_79B1_85EB_CA87;
        const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
        for blk in self.tmem.chunks_exact(16) {
            let w0 = u64::from(blk[0]) | (u64::from(blk[1]) << 16) | (u64::from(blk[2]) << 32) | (u64::from(blk[3]) << 48);
            let w1 = u64::from(blk[4]) | (u64::from(blk[5]) << 16) | (u64::from(blk[6]) << 32) | (u64::from(blk[7]) << 48);
            let w2 = u64::from(blk[8]) | (u64::from(blk[9]) << 16) | (u64::from(blk[10]) << 32) | (u64::from(blk[11]) << 48);
            let w3 = u64::from(blk[12]) | (u64::from(blk[13]) << 16) | (u64::from(blk[14]) << 32) | (u64::from(blk[15]) << 48);
            h0 = h0.wrapping_add(w0.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
            h1 = h1.wrapping_add(w1.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
            h2 = h2.wrapping_add(w2.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
            h3 = h3.wrapping_add(w3.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
        }
        h = mix64(
            h,
            h0.rotate_left(1)
                .wrapping_add(h1.rotate_left(7))
                .wrapping_add(h2.rotate_left(12))
                .wrapping_add(h3.rotate_left(18)),
        );
        for i in 0..self.hidden.pages.len() {
            let ph = self.hidden.page_sync_hash(i);
            if ph >= 2 {
                h = mix64(h, i as u64);
                h = mix64(h, ph);
            }
        }
        h
    }
}

pub(super) fn sizes_of(w0: u32, w1: u32) -> u64 {
    let slo = u64::from((w0 >> 12) & 0xfff);
    let tlo = u64::from(w0 & 0xfff);
    let shi = u64::from((w1 >> 12) & 0xfff);
    let thi = u64::from(w1 & 0xfff);
    slo | shi << 12 | tlo << 24 | thi << 36
}

#[derive(Default)]
pub(super) struct Run {
    pub(super) dirty: Dirty,
    pub(super) sync_full: bool,
    pub(super) cmds: u32,
}

impl Run {
    pub(super) fn finish(&self) -> RunOutcome {
        RunOutcome {
            dirty_range: self.dirty.range(),
            dirty_ranges: self.dirty.ranges,
            dirty_range_count: self.dirty.count as u8,
            sync_full: self.sync_full,
            cmds: self.cmds,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RAM: usize = 0x40_0000;
    const FB: u32 = 0x10_0000;

    fn cmd(w0: u32, w1: u32) -> u64 {
        u64::from(w0) << 32 | u64::from(w1)
    }

    fn bytes(words: &[u64]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_be_bytes()).collect()
    }

    /// 16-bit 64-wide image at FB, fill mode, then a fill triangle and a fill rectangle.
    fn scene() -> Vec<u64> {
        vec![
            cmd(0x2d00_0000, (64 << 2) << 12 | (32 << 2)), // scissor 0,0..64,32
            cmd(0x3f10_0000 | (64 - 1), FB),                 // color image RGBA16, width 64
            cmd(0x2f30_0000, 0),                              // other modes: fill
            cmd(0x3700_0000, 0xf801_f801),                    // fill colour: red
            // Fill triangle, left major: x 2..10, y 0..16.
            cmd(0x0880_0000 | (16 << 2), (16 << 2) << 16),
            cmd(10 << 16, 0),
            cmd(2 << 16, 0),
            cmd(10 << 16, 0),
            cmd(0x3700_0000, 0x07c1_07c1),                    // fill colour: green
            cmd(0x3600_0000 | (40 << 2) << 12 | (20 << 2), (20 << 2) << 12 | (4 << 2)),
            cmd(0x2900_0000, 0), // sync full
        ]
    }

    fn run_whole(words: &[u64]) -> (RdpState, Vec<u8>, RunOutcome) {
        let mut s = RdpState::new();
        let mut ram = vec![0u8; RAM];
        let out = s.run_list_slice(&mut ram, &bytes(words)).unwrap();
        (s, ram, out)
    }

    #[test]
    fn fills_draw_and_dirty_range_covers_every_write() {
        let (_, ram, out) = run_whole(&scene());
        assert!(out.sync_full);
        assert_eq!(out.cmds, 8);
        let px = |x: usize, y: usize| {
            let at = FB as usize + (y * 64 + x) * 2;
            u16::from_be_bytes([ram[at], ram[at + 1]])
        };
        assert_eq!(px(5, 8), 0xf801);
        assert_eq!(px(25, 10), 0x07c1);
        assert_eq!(px(50, 30), 0);
        let (lo, hi) = out.dirty_range.unwrap();
        let changed: Vec<usize> = ram.iter().enumerate().filter(|(_, &b)| b != 0).map(|(i, _)| i).collect();
        assert!(!changed.is_empty());
        assert!(changed.iter().all(|&i| lo <= i && i < hi), "writes outside {lo:#x}..{hi:#x}");
    }

    /// The fill fast path in `raster::draw` must write exactly what the general per-pixel loop
    /// writes, in every framebuffer format, over noisy memory and hidden bits.
    #[test]
    fn fast_fill_matches_general() {
        let mut noise = 0x1234_5678u32;
        let mut seed_ram = vec![0u8; RAM];
        for b in seed_ram.iter_mut() {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            *b = noise as u8;
        }
        // size field (bits 19..21) and format (bits 21..24) of Set Color Image.
        let formats = [(1u32, 0u32), (2, 0), (2, 3), (3, 0)];
        for &(size, fmt) in &formats {
            for &(image, z) in &[(FB, 0x20_0000u32), (FB, FB), (0x3f_f800, 0x20_0000), (0x7f_f800, 0x7f_f800)] {
                let words = vec![
                    cmd(0x2d00_0000 | (3 << 12) | 1, (61 << 2) << 12 | (29 << 2)), // scissor with fractions
                    cmd(0x3f00_0000 | fmt << 21 | size << 19 | (64 - 1), image), // rows past 4 MiB wrap
                    cmd(0x3e00_0000, z), // depth image (aliases the colour image when z == image)
                    cmd(0x2f30_0000, 0),
                    // Noisy hidden bits first: a 1-cycle-free fill leaves them as the colour says.
                    cmd(0x3700_0000, 0x1235_fedc),
                    cmd(0x3600_0000 | (63 << 2) << 12 | (31 << 2), 0),
                    cmd(0x3700_0000, 0xf801_07c0),
                    cmd(0x3600_0000 | (40 << 2) << 12 | (20 << 2) | 1, (3 << 2 | 3) << 12 | (4 << 2)),
                    cmd(0x0880_0000 | (16 << 2), (16 << 2) << 16),
                    cmd(10 << 16, 0),
                    cmd(2 << 16, 0),
                    cmd(10 << 16, 0),
                    cmd(0x3700_0000, 0x39cf_39cf), // both halves alike
                    cmd(0x3600_0000 | (50 << 2) << 12 | (28 << 2), (33 << 2) << 12 | (22 << 2)),
                    cmd(0x2900_0000, 0),
                ];
                let run = |generic: bool| {
                    raster::GENERIC_FILL.with(|g| g.set(generic));
                    let mut s = RdpState::new();
                    let mut ram = seed_ram.clone();
                    let out = s.run_list_slice(&mut ram, &bytes(&words)).unwrap();
                    raster::GENERIC_FILL.with(|g| g.set(false));
                    (s, ram, out.dirty_range)
                };
                let (fs, fram, fdirty) = run(false);
                let (gs, gram, gdirty) = run(true);
                assert_eq!(fs, gs, "state, size {size} fmt {fmt} image {image:#x} z {z:#x}");
                assert!(fram == gram, "memory, size {size} fmt {fmt} image {image:#x} z {z:#x}");
                assert_eq!(fdirty, gdirty, "dirty range, size {size} fmt {fmt} image {image:#x} z {z:#x}");
                assert!(fram != seed_ram, "drew nothing, size {size} fmt {fmt}");
            }
        }
    }

    /// Every specialized interior kernel and dithered flat-interior fast path in `raster::draw`
    /// must produce bit-identical RDRAM bytes and hidden bits to the general per-pixel pipeline.
    #[test]
    fn fast_kernels_match_general() {
        const ZB: u32 = 0x20_0000;
        const TEX_ADDR: u32 = 0x24_0000;
        const PAL_ADDR: u32 = 0x24_4000;
        let mut noise = 0x9e37_79b9u32;
        let mut seed_ram = vec![0u8; RAM];
        for b in seed_ram.iter_mut() {
            noise ^= noise << 13;
            noise ^= noise >> 17;
            noise ^= noise << 5;
            *b = noise as u8;
        }
        // Populate a deterministic 16x16 RGBA16 texture and a 256-entry RGBA16 TLUT.
        for i in 0..256u32 {
            let p = TEX_ADDR as usize + i as usize * 2;
            let w = ((i * 37) & 0xfffe) as u16 | ((i & 1) as u16);
            seed_ram[p..p + 2].copy_from_slice(&w.to_be_bytes());
            let q = PAL_ADDR as usize + i as usize * 2;
            let pw = ((i * 73 + 11) & 0xfffe) as u16 | (((i >> 1) & 1) as u16);
            seed_ram[q..q + 2].copy_from_slice(&pw.to_be_bytes());
        }

        // Helper: 64-bit Set Other Modes (`om0`, `om1`).
        let om = |hi: u32, lo: u32| cmd(0x2f00_0000 | (hi & 0x00ff_ffff), lo);
        // Helper: Set Combine (`c0`, `c1`).
        let cc = |hi: u32, lo: u32| cmd(0x3c00_0000 | (hi & 0x00ff_ffff), lo);
        // Helper: Shade+Texture+Z triangle covering (4..52, 4..26) with sloping edges + gradients.
        let tri_stz = |op: u8| -> Vec<u64> {
            let mut v = vec![
                // Edge: yl=26*4, ym=15*4, yh=4*4, flip=1, tile=0
                cmd((op as u32) << 24 | 0x0080_0000 | (26 << 2), (15 << 2) << 16 | (4 << 2)),
                cmd(8 << 16, 0x0001_8000),  // xl, dxldy
                cmd(6 << 16, 0x0000_c000),  // xh, dxhdy
                cmd(48 << 16, 0xfffe_8000), // xm, dxmdy
            ];
            if op & 4 != 0 {
                // Shade RGBA + dRGBA/dx, dRGBA/de, dRGBA/dy
                v.extend_from_slice(&[
                    cmd(0x00c0_0080, 0x0040_00d0),
                    cmd(0x0002_fffd, 0x0003_fffe),
                    cmd(0x0000_8000, 0x4000_2000),
                    cmd(0x0000_0000, 0x0000_0000),
                    cmd(0x0001_0002, 0xffff_0001),
                    cmd(0xffff_0001, 0x0002_ffff),
                    cmd(0x0000_0000, 0x0000_0000),
                    cmd(0x0000_0000, 0x0000_0000),
                ]);
            }
            if op & 2 != 0 {
                // Texture STW + dSTW/dx, dSTW/de, dSTW/dy
                v.extend_from_slice(&[
                    cmd(0x0020_0010, 0x0400_0000),
                    cmd(0x0025_0013, 0x0008_0000),
                    cmd(0x0000_0000, 0x0000_0000),
                    cmd(0x0000_0000, 0x0000_0000),
                    cmd(0x0009_001b, 0x0004_0000),
                    cmd(0x0003_0007, 0x0002_0000),
                    cmd(0x0000_0000, 0x0000_0000),
                    cmd(0x0000_0000, 0x0000_0000),
                ]);
            }
            if op & 1 != 0 {
                // Z + dZ/dx, dZ/de, dZ/dy
                v.extend_from_slice(&[
                    cmd(0x1800_0000, 0x0012_0000),
                    cmd(0x0008_0000, 0x0004_0000),
                ]);
            }
            v
        };
        // Pack blender modes: `p0,a0,m0,b0` (cycle 0) and `p1,a1,m1,b1` (cycle 1).
        let bm = |m0: [u32; 4], m1: [u32; 4]| -> u32 {
            (m0[0] << 30) | (m1[0] << 28) | (m0[1] << 26) | (m1[1] << 24)
                | (m0[2] << 22) | (m1[2] << 20) | (m0[3] << 18) | (m1[3] << 16)
        };
        // Pack combine modes: `a0,b0,c0,d0, aa0,ab0,ac0,ad0` and cycle 1.
        let pack_cc = |c0: [u32; 8], c1: [u32; 8]| -> (u32, u32) {
            let hi = (c0[0] << 20) | (c0[2] << 15) | (c0[4] << 12) | (c0[6] << 9) | (c1[0] << 5) | c1[2];
            let lo = (c0[1] << 28)
                | (c1[1] << 24)
                | (c1[4] << 21)
                | (c1[6] << 18)
                | (c0[3] << 15)
                | (c0[5] << 12)
                | (c0[7] << 9)
                | (c1[3] << 6)
                | (c1[5] << 3)
                | c1[7];
            (hi, lo)
        };

        let mut words = vec![
            cmd(0x2d00_0000, (64 << 2) << 12 | (32 << 2)),
            cmd(0x3f00_0000 | (2 << 19) | (64 - 1), FB),
            cmd(0x3e00_0000, ZB),
            // Load 16x16 RGBA16 texture into TMEM at 0 (tile 0) and TLUT into TMEM 0x100 (tile 1).
            cmd(0x3d00_0000 | (2 << 19) | (16 - 1), TEX_ADDR),
            cmd(0x3500_0000 | (2 << 19) | (4 << 9), (4 << 14) | (4 << 4)),
            cmd(0x3400_0000, (15 << 2) << 12 | (15 << 2)),
            cmd(0x3d00_0000 | (2 << 19) | (16 - 1), PAL_ADDR),
            cmd(0x3500_0000 | (2 << 19) | 0x100, 1 << 24),
            cmd(0x3000_0000, (1 << 24) | (63 << 14)),
            // Colors: prim, env, fog, blend
            cmd(0x3a00_0000, 0xd060_40fc),
            cmd(0x3b00_0000, 0x80a0_c0b0),
            cmd(0x3800_0000, 0x2030_4090),
            cmd(0x3900_0000, 0x0000_0040),
        ];

        // 1) Dithered FlatInterior Solid4x4 (1-cycle PRIM, Bayer dither, identity blender [0,3,0,2]).
        let (hi, lo) = pack_cc([15, 15, 31, 3, 7, 7, 7, 3], [15, 15, 31, 3, 7, 7, 7, 3]);
        words.push(cc(hi, lo));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14)));
        words.extend(tri_stz(0x08));

        // 2) Dithered FlatInterior BlendXlu4x4 (mixed a<0xff / a==0xff via prim_a=0xfc + alpha dither, CVG_DST_SAVE).
        words.push(om((1 << 13) | (1 << 11) | (1 << 6) | (1 << 4), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (3 << 8)));
        words.extend(tri_stz(0x08));

        // 3) FlatInterior BlendXlu4x4 with a == 0 (CVG_DST_SAVE no-op) and a == 0xff (opaque XLU).
        words.push(cmd(0x3a00_0000, 0x9040_2000));
        words.extend(tri_stz(0x08));
        words.push(cmd(0x3a00_0000, 0x9040_20ff));
        words.extend(tri_stz(0x08));
        words.push(cmd(0x3a00_0000, 0xd060_40c8));

        // 4) FastKernel::TexShadeZ (1-cycle RGBA16, Z compare+update, alpha test on tex0_a * shade_a).
        let (hi, lo) = pack_cc([1, 15, 4, 7, 1, 7, 4, 7], [1, 15, 4, 7, 1, 7, 4, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 19) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 5) | (1 << 4) | 1));
        words.extend(tri_stz(0x0f));

        // 5) FastKernel::ShadeZ (1-cycle untextured Gouraud Z-buffered opaque).
        let (hi, lo) = pack_cc([15, 15, 31, 4, 7, 7, 7, 4], [15, 15, 31, 4, 7, 7, 7, 4]);
        words.push(cc(hi, lo));
        words.push(om(1 << 6, bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 5) | (1 << 4)));
        words.extend(tri_stz(0x0d));

        // 6) FastKernel::TexShadeXluZ mode 0 & mode 1 (with CI4 TLUT!).
        words.push(cmd(0x3500_0000 | (2 << 21) | (4 << 9), (4 << 14) | (4 << 4)));
        let (hi, lo) = pack_cc([15, 15, 31, 4, 7, 7, 7, 1], [15, 15, 31, 4, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.push(om((1 << 19) | (1 << 15) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 4) | (3 << 8)));
        words.extend(tri_stz(0x0f));
        let (hi, lo) = pack_cc([1, 15, 4, 7, 1, 7, 3, 7], [1, 15, 4, 7, 1, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0f));

        // 7) FastKernel::TexNoZ (1-cycle non-Z CI4 TLUT `prim * tex0` with identity blender [0,3,0,2]).
        let (hi, lo) = pack_cc([3, 15, 1, 7, 7, 7, 7, 1], [3, 15, 1, 7, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.push(om((1 << 15) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14)));
        words.extend(tri_stz(0x0a));

        // 8) FastKernel::Banjo2c + Banjo2cSky (2-cycle RGBA16 + untextured sky).
        words.push(cmd(0x3500_0000 | (2 << 19) | (4 << 9), (4 << 14) | (4 << 4)));
        let (hi, lo) = pack_cc([1, 3, 5, 3, 1, 7, 4, 7], [0, 15, 4, 7, 0, 7, 5, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 3, 0, 2], [0, 0, 1, 0]) | (1 << 14) | (1 << 5) | (1 << 4)));
        words.extend(tri_stz(0x0f));
        let (hi, lo) = pack_cc([6, 3, 5, 3, 7, 7, 7, 4], [0, 15, 4, 7, 0, 7, 5, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14)));
        words.extend(tri_stz(0x0c));

        // 9) FastKernel::DkrFog2c mode 0/1/2 (DKR fog, OoT/MM fog, Banjo opaque 2c).
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 1], [5, 0, 12, 0, 0, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6), bm([3, 2, 0, 0], [0, 0, 1, 1]) | (1 << 5) | (1 << 4)));
        words.extend(tri_stz(0x0f));
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 1], [0, 15, 3, 7, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0f));
        let (hi, lo) = pack_cc([1, 3, 5, 3, 1, 7, 4, 7], [0, 15, 4, 7, 0, 7, 5, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 3, 0, 2], [0, 0, 1, 1]) | (1 << 5) | (1 << 4)));
        words.extend(tri_stz(0x0f));

        // 10) FlatInterior BlendXlu4x4 with CVG_DST_WRAP (`cvg=1`) both image_read=1 and image_read=0.
        let (hi, lo) = pack_cc([15, 15, 31, 3, 7, 7, 7, 3], [15, 15, 31, 3, 7, 7, 7, 3]);
        words.push(cc(hi, lo));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 8) | (1 << 6)));
        words.extend(tri_stz(0x08));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 8)));
        words.extend(tri_stz(0x08));

        // 11) TexShadeXluZ mode 2 & 3 (`(prim-env)*tex0+env` with CVG_DST_WRAP + image_read + alpha_test).
        let (hi, lo) = pack_cc([3, 5, 1, 5, 7, 7, 7, 1], [3, 5, 1, 5, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.push(om((1 << 19) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (2 << 10) | (1 << 8) | (1 << 6) | (1 << 4) | 1));
        words.extend(tri_stz(0x0b));
        let (hi, lo) = pack_cc([3, 5, 1, 5, 1, 7, 3, 7], [3, 5, 1, 5, 1, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0b));

        // 12) TexNoZ mul_const=2 (`tex0 * env`, Majora's Mask) + TexXluNoZ mode 0..3 (MM/Conker/OoT).
        let (hi, lo) = pack_cc([1, 15, 5, 7, 7, 7, 7, 5], [1, 15, 5, 7, 7, 7, 7, 5]);
        words.push(cc(hi, lo));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14)));
        words.extend(tri_stz(0x0a));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (3 << 8) | (1 << 6)));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([1, 15, 5, 7, 5, 7, 1, 7], [1, 15, 5, 7, 5, 7, 1, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([15, 15, 31, 3, 3, 7, 1, 7], [15, 15, 31, 3, 3, 7, 1, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([3, 5, 1, 5, 3, 7, 1, 7], [3, 5, 1, 5, 3, 7, 1, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));

        // 13) Tex2NoZ mode 0..3 & ZeldaTex2FogZ (2-cycle dual-texture tiles 0 & 1).
        // Tile 1 = RGBA16 at TMEM 0x80 (16x16).
        words.push(cmd(0x3500_0000 | (2 << 19) | (4 << 9) | 0x80, (1 << 24) | (4 << 14) | (4 << 4)));
        let (hi, lo) = pack_cc([2, 1, 10, 1, 2, 1, 3, 1], [15, 15, 31, 0, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14)));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([2, 1, 10, 1, 2, 1, 3, 1], [3, 5, 0, 5, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([2, 3, 14, 1, 2, 6, 6, 1], [3, 5, 0, 5, 0, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6), bm([0, 3, 0, 2], [0, 0, 1, 0]) | (1 << 14) | (3 << 8) | (1 << 6) | 1));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([2, 3, 12, 1, 7, 7, 7, 1], [3, 5, 0, 5, 0, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([2, 1, 12, 1, 7, 7, 7, 6], [0, 15, 4, 7, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6), bm([3, 2, 0, 0], [0, 0, 1, 1]) | (1 << 5) | (1 << 4)));
        words.extend(tri_stz(0x0f));

        // 14) TexNoZ with unused shade alpha (SM64 skybox), ShadeNoZ (opaque + XLU), and point-sampled TLUT.
        let (hi, lo) = pack_cc([15, 15, 31, 1, 7, 7, 7, 4], [15, 15, 31, 1, 7, 7, 7, 4]);
        words.push(cc(hi, lo));
        words.push(om((1 << 19) | (1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 13)));
        words.extend(tri_stz(0x0e));
        let (hi, lo) = pack_cc([15, 15, 31, 4, 7, 7, 7, 4], [15, 15, 31, 4, 7, 7, 7, 4]);
        words.push(cc(hi, lo));
        words.push(om(1 << 6, bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 13)));
        words.extend(tri_stz(0x0c));
        words.push(om(1 << 6, bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 8) | (1 << 6)));
        words.extend(tri_stz(0x0c));

        // 15) SSB64 & Zelda 1c TexNoZ + TexXluNoZ with alpha_test + 2c Tex2NoZ mode 4 (const RGB, lerped t0/t1 alpha).
        let (hi, lo) = pack_cc([15, 15, 31, 1, 7, 7, 7, 1], [15, 15, 31, 1, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14) | 1));
        words.extend(tri_stz(0x0a));
        words.push(om((1 << 13) | (1 << 11) | (1 << 6), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (2 << 8) | (1 << 6) | 1));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([15, 15, 31, 1, 1, 7, 3, 7], [15, 15, 31, 1, 1, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([15, 15, 31, 3, 7, 7, 7, 1], [15, 15, 31, 3, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([3, 5, 1, 5, 1, 7, 3, 7], [3, 5, 1, 5, 1, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.extend(tri_stz(0x0a));
        let (hi, lo) = pack_cc([15, 15, 31, 3, 2, 1, 6, 1], [15, 15, 31, 0, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6), bm([0, 3, 0, 2], [0, 0, 1, 0]) | (1 << 14) | (2 << 8) | (1 << 6)));
        words.extend(tri_stz(0x0a));

        // 16) CYCLE_COPY fast scanline: RGBA16 (tile 0), CI4+TLUT, CI8+TLUT, I8, with & without alpha_test.
        let tex_rect = |op: u32, xh: u32, yh: u32, xl: u32, yl: u32, tile: u32| -> [u64; 2] {
            [
                cmd((op << 24) | (xl << 12) | yl, (tile << 24) | (xh << 12) | yh),
                cmd(0x0000_0000, (0x1000 << 16) | 0x0400),
            ]
        };
        words.push(om(2 << 20, 0)); // CYCLE_COPY, RGBA16 tile 0, no alpha_test
        words.extend(tex_rect(0x24, 2 << 2, 2 << 2, 18 << 2, 10 << 2, 0));
        words.push(om(2 << 20, 1)); // CYCLE_COPY + alpha_test
        words.extend(tex_rect(0x24, 3 << 2, 3 << 2, 19 << 2, 11 << 2, 0));
        words.extend(tex_rect(0x25, 2 << 2, 2 << 2, 16 << 2, 10 << 2, 0)); // flipped
        words.push(cmd(0x3500_0000 | (2 << 21) | (4 << 9), (4 << 14) | (4 << 4))); // CI4 tile 0
        words.push(om((2 << 20) | (1 << 15), 1)); // CYCLE_COPY + TLUT + alpha_test
        words.extend(tex_rect(0x24, 2 << 2, 2 << 2, 18 << 2, 10 << 2, 0));
        words.push(cmd(0x3500_0000 | (2 << 21) | (1 << 19) | (4 << 9), (4 << 14) | (4 << 4))); // CI8 tile 0
        words.extend(tex_rect(0x24, 4 << 2, 2 << 2, 18 << 2, 10 << 2, 0));
        words.push(cmd(0x3500_0000 | (4 << 21) | (1 << 19) | (4 << 9), (4 << 14) | (4 << 4))); // I8 non-TLUT
        words.push(om(2 << 20, 0));
        words.extend(tex_rect(0x24, 2 << 2, 2 << 2, 14 << 2, 8 << 2, 0));

        // 17) Noise-dithered 1c TexXluNoZ (Majora's Mask / OoT screen blur: G_CD_NOISE | G_AD_NOISE).
        let (hi, lo) = pack_cc([1, 15, 5, 7, 7, 7, 7, 5], [1, 15, 5, 7, 7, 7, 7, 5]);
        words.push(cc(hi, lo));
        words.push(cmd(0x3500_0000 | (2 << 19) | (4 << 9), (4 << 14) | (4 << 4))); // RGBA16 tile 0
        // rgb_dither = 2 (bits 39..38 -> hi bits 7..6 = 2 << 6), alpha_dither = 2 (bits 37..36 -> hi bits 5..4 = 2 << 4)
        words.push(om((1 << 13) | (1 << 11) | (2 << 6) | (2 << 4), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 6)));
        words.extend(tri_stz(0x0a));

        // 18) DkrFog2c mode 3: 2-cycle lerp(prim, tex0, shade.a) -> lerp(c0, env, shade) with m0=[0,0,0,0].
        let (hi, lo) = pack_cc([1, 3, 11, 3, 1, 7, 3, 7], [5, 0, 4, 0, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.push(om((1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 10), bm([0, 0, 0, 0], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3)));
        words.extend(tri_stz(0x0f));

        // 19) `!ctx.aa` `no_aa_full_cov` fractional-edge rect (cm=0, fb=1, ir=0) and XLU Z-mode 2 (cm=2, fb=1, ir=1).
        let (hi, lo) = pack_cc([3, 15, 1, 7, 7, 7, 7, 1], [3, 15, 1, 7, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.push(om((1 << 13) | (1 << 11) | (3 << 6), bm([0, 3, 0, 2], [0, 3, 0, 2]) | (1 << 14)));
        words.extend(tex_rect(0x24, (2 << 2) | 1, (3 << 2) | 1, (21 << 2) | 3, (12 << 2) | 2, 0));
        let (hi, lo) = pack_cc([3, 5, 1, 5, 1, 7, 3, 7], [3, 5, 1, 5, 1, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.push(om((1 << 13) | (1 << 11) | (3 << 6) | (3 << 4), bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (2 << 10) | (2 << 8) | (1 << 6) | (1 << 4)));
        words.extend(tri_stz(0x0b));

        // 20) TrilinearFogZ (GoldenEye/PD: 2-cycle lerp(t0,t1,lod_frac)*shade, m0=[3,2,0,0] with noise alpha dither,
        //     m0=[3,1,0,0], detail=0 & detail=1, with & without Z).
        let (hi, lo) = pack_cc([2, 1, 13, 1, 2, 1, 0, 1], [0, 15, 4, 7, 0, 7, 4, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 18) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (2 << 4),
            bm([3, 2, 0, 0], [0, 0, 1, 0]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (2 << 4),
            bm([3, 1, 0, 0], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6) | (2 << 4),
            bm([3, 1, 0, 0], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 3),
        ));
        words.extend(tri_stz(0x0e));

        // 21) SkyLerpNoZ (GoldenEye sky: 1-cycle non-Z lerp(env, shade, tex0)).
        let (hi, lo) = pack_cc([4, 5, 1, 5, 7, 7, 7, 4], [4, 5, 1, 5, 7, 7, 7, 4]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (3 << 4),
            bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 3),
        ));
        words.extend(tri_stz(0x0e));

        // 22) ShadeFog2cZ (GoldenEye/PD untextured 2-cycle Gouraud + fog, m0=[3,2,0,0] with noise alpha dither & m0=[3,1,0,0]).
        let (hi, lo) = pack_cc([15, 15, 31, 4, 7, 7, 7, 4], [15, 15, 31, 0, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 16) | (2 << 4),
            bm([3, 2, 0, 0], [0, 0, 1, 0]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0d));
        words.push(om(
            (1 << 20) | (2 << 4),
            bm([3, 1, 0, 0], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0d));

        // 23) DkrFog2c AA edge with `!image_read && cvg_mode == 2` (CVG_DST_FULL, DKR-4P #1 edge mode).
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 1], [5, 0, 12, 0, 0, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 10),
            bm([3, 2, 0, 0], [0, 0, 1, 1]) | (1 << 13) | (2 << 8) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        // 23) TrilinearXluZ (GoldenEye XLU z_mode=2, c1_a = c0_a * env_a, fog m0=[3,2,0,0], cvg_mode=1, noise alpha dither).
        let (hi, lo) = pack_cc([2, 1, 13, 1, 2, 1, 0, 1], [0, 15, 4, 7, 0, 7, 5, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6) | (2 << 4),
            bm([3, 2, 0, 0], [0, 0, 1, 0]) | (1 << 14) | (2 << 10) | (1 << 8) | (1 << 6) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        // 24) TrilinearXluZ decal (GoldenEye z_mode=3, c1_a = c0_a * shade_a + prim_a, fog m0=[3,1,0,0], cvg_mode=1, noise alpha dither).
        let (hi, lo) = pack_cc([2, 1, 13, 1, 2, 1, 0, 1], [0, 15, 4, 7, 0, 7, 4, 3]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6) | (2 << 4),
            bm([3, 1, 0, 0], [0, 0, 1, 0]) | (1 << 14) | (3 << 10) | (1 << 8) | (1 << 6) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        // 25) DkrSky2cNoZ (4P DKR untextured 2-cycle sky gradient: lerp(shade, env, prim_a) * prim + fog, m1=[0,3,0,2]).
        let (hi, lo) = pack_cc([5, 4, 12, 4, 7, 7, 7, 3], [0, 15, 3, 7, 0, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 6),
            bm([3, 2, 0, 0], [0, 3, 0, 2]) | (1 << 14),
        ));
        words.extend(tri_stz(0x0c));

        // 26) DkrFog2cXluZ (4P DKR textured 2-cycle fogged XLU z_mode=2 & decal z_mode=3, cvg_mode=1 & 2).
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 1], [5, 0, 12, 0, 0, 7, 3, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6),
            bm([3, 2, 0, 0], [0, 0, 1, 0]) | (1 << 14) | (3 << 10) | (2 << 8) | (1 << 6) | (1 << 4),
        ));
        words.extend(tri_stz(0x0f));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6),
            bm([3, 2, 0, 0], [0, 0, 1, 0]) | (1 << 14) | (2 << 10) | (1 << 8) | (1 << 6) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        // 27) TrilinearFogZ fog_mode=2 (m0=[0,3,0,2] pass-through, no fog) with & without Z + AA edges.
        let (hi, lo) = pack_cc([2, 1, 13, 1, 2, 1, 0, 1], [0, 15, 4, 7, 7, 7, 7, 4]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6),
            bm([0, 3, 0, 2], [0, 0, 1, 0]) | (1 << 13) | (1 << 6) | (1 << 3),
        ));
        words.extend(tri_stz(0x0e));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6),
            bm([0, 3, 0, 2], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        // 28) TexShadeZ has_z=false (1-cycle non-Z tex0*shade opaque + alpha_test + AA edges).
        let (hi, lo) = pack_cc([1, 15, 4, 7, 1, 7, 4, 7], [1, 15, 4, 7, 1, 7, 4, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 13) | (1 << 6) | (1 << 3),
        ));
        words.extend(tri_stz(0x0e));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 6) | (1 << 3) | 1,
        ));
        words.extend(tri_stz(0x0e));

        // 29) DkrFog2c mode=4 (2-cycle t0*shade -> combined, m0=[0,2,3,0] shade-alpha fog) with & without Z + AA edges.
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 4], [15, 15, 31, 0, 7, 7, 7, 0]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 2, 3, 0], [0, 0, 1, 0]) | (1 << 13) | (1 << 6) | (1 << 3),
        ));
        words.extend(tri_stz(0x0e));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 2, 3, 0], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        // 30) Span-batched `draw_rgba5551_chunk` (FastKernel::None) cases:
        //     a) 1-cycle Z-buffered `cvg_times_alpha` + AA (`!early_z`, opaque interior shortcut + partial edges),
        //     b) 1-cycle non-Z opaque custom combiner (`(1 - env) * tex0 + prim`),
        //     c) 2-cycle LOD + alpha_test + Z (`early_z`),
        //     d) 2-cycle LOD + force_blend + `cvg_times_alpha` + dithered alpha test + noise dither.
        let (hi, lo) = pack_cc([6, 5, 1, 3, 3, 7, 1, 7], [6, 5, 1, 3, 3, 7, 1, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 13) | (1 << 12) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 1], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 3),
        ));
        words.extend(tri_stz(0x0e));
        let (hi, lo) = pack_cc([2, 1, 13, 1, 2, 1, 0, 1], [0, 3, 4, 5, 0, 7, 4, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (1 << 6),
            bm([0, 3, 0, 2], [0, 0, 1, 1]) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3) | 1,
        ));
        words.extend(tri_stz(0x0f));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 16) | (1 << 13) | (1 << 11) | (1 << 10) | (2 << 6) | (2 << 4),
            bm([3, 2, 0, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 13) | (1 << 12) | (1 << 6) | (1 << 4) | (1 << 3) | 3,
        ));
        words.extend(tri_stz(0x0f));

        // 31) TexShadeXluZ mode 4 (t0*shade + t0.a*shade.a) and mode 5 (t0*shade + t0.a) with & without Z + alpha_test.
        let (hi, lo) = pack_cc([1, 15, 4, 7, 1, 7, 4, 7], [1, 15, 4, 7, 1, 7, 4, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 8) | (1 << 6) | (1 << 3) | 1,
        ));
        words.extend(tri_stz(0x0e));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 8) | (1 << 6) | (1 << 4) | (1 << 3) | 1,
        ));
        words.extend(tri_stz(0x0f));
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 1], [1, 15, 4, 7, 7, 7, 7, 1]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([0, 0, 1, 0], [0, 0, 1, 0]) | (1 << 14) | (1 << 8) | (1 << 6) | (1 << 3) | 1,
        ));
        words.extend(tri_stz(0x0e));

        // 32) DkrFog2c mode 5 (2-cycle t0*shade*env + m0=[3,1,0,0] constant fog.a, opaque Z + AA edges).
        let (hi, lo) = pack_cc([1, 15, 4, 7, 7, 7, 7, 1], [0, 15, 5, 7, 0, 7, 5, 7]);
        words.push(cc(hi, lo));
        words.push(om(
            (1 << 20) | (1 << 19) | (1 << 13) | (1 << 11) | (1 << 6),
            bm([3, 1, 0, 0], [0, 0, 1, 1]) | (1 << 13) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 3),
        ));
        words.extend(tri_stz(0x0f));

        words.push(cmd(0x2900_0000, 0));

        let run = |generic: bool| {
            raster::GENERIC_FILL.with(|g| g.set(generic));
            let mut s = RdpState::new();
            let mut ram = seed_ram.clone();
            let out = s.run_list_slice(&mut ram, &bytes(&words)).unwrap();
            raster::GENERIC_FILL.with(|g| g.set(false));
            (s, ram, out.dirty_range)
        };
        let (fs, fram, _fdirty) = run(false);
        let (gs, gram, _gdirty) = run(true);
        assert_eq!(fs, gs, "RDP state & hidden bits mismatch between fast kernels and general pipeline");
        assert!(fram == gram, "RDRAM mismatch between fast kernels and general pipeline");
        assert!(fram != seed_ram, "expected fast_kernels_match_general to draw pixels");

        // Exhaustively verify fast uniform-dither RGBA5551 identity over all 256 x 8 (channel, dith) pairs.
        for o in 0..=255i32 {
            for d in 0..=7i32 {
                let splat = d | (d << 3) | (d << 6);
                let ref_rgb = pixel::rgb_dither([o, o, o], splat);
                let fast = (o + (7 - d)).min(248) & 0xf8;
                assert_eq!(fast, ref_rgb[0] & 0xf8, "rgb_dither_5551 mismatch o={o} d={d}");
            }
        }
    }

    #[test]
    fn commands_split_anywhere_give_the_same_result() {
        let words = scene();
        let (whole, whole_ram, _) = run_whole(&words);
        let all = bytes(&words);
        for cut in (8..all.len()).step_by(8) {
            let mut s = RdpState::new();
            let mut ram = vec![0u8; RAM];
            let mut pending = [0u64; 21];
            let mut len = 0u8;
            let a = s.stream_bytes(&mut ram, &all[..cut], (0, 0), &mut pending, &mut len).unwrap();
            assert!(RdpState::valid_pending_cmd(&pending, len));
            let b = s.stream_bytes(&mut ram, &all[cut..], (0, 0), &mut pending, &mut len).unwrap();
            assert_eq!(len, 0);
            assert_eq!(a.cmds + b.cmds, 8, "cut at {cut}");
            assert_eq!(s, whole, "cut at {cut}");
            assert!(ram == whole_ram, "cut at {cut}");
        }
    }

    #[test]
    fn unknown_and_unfinished_commands_stop() {
        let mut s = RdpState::new();
        let mut ram = vec![0u8; RAM];
        assert!(s.run_list_slice(&mut ram, &bytes(&[cmd(0x0100_0000, 0)])).is_err());
        // A lone first word of a triangle is unfinished: a whole list may not end there.
        assert!(s.run_list_slice(&mut ram, &bytes(&[cmd(0x0800_0000, 0)])).is_err());
        assert!(s.run_list_slice(&mut ram, &[0u8; 4]).is_err());
    }

    #[test]
    fn pending_commands_are_checked() {
        let mut buf = [0u64; 21];
        assert!(RdpState::valid_pending_cmd(&buf, 0));
        buf[0] = cmd(0x0e00_0000, 0); // 20-word triangle
        assert!(RdpState::valid_pending_cmd(&buf, 19));
        assert!(!RdpState::valid_pending_cmd(&buf, 20));
        buf[0] = cmd(0x2900_0000, 0); // one word: never pending
        assert!(!RdpState::valid_pending_cmd(&buf, 1));
        buf[0] = cmd(0x0100_0000, 0); // unknown opcode
        assert!(!RdpState::valid_pending_cmd(&buf, 1));
        buf[0] = cmd(0x0800_0000, 0);
        buf[5] = 1; // junk past the end
        assert!(!RdpState::valid_pending_cmd(&buf, 2));
    }

    #[test]
    fn state_round_trips_and_hashes() {
        let (mut s, _, _) = run_whole(&scene());
        Arc::make_mut(&mut s.tmem)[7] = 0x1234;
        s.hidden.set(0x8_0001, 1);
        let b = s.to_bytes();
        assert_eq!(b.len(), STATE_BYTES);
        let back = RdpState::from_bytes(&b, RAM).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.to_bytes(), b);
        assert_eq!(back.hash_into(1), s.hash_into(1));
        assert_ne!(RdpState::new().hash_into(1), s.hash_into(1));

        // A page written back to its power-on value equals an absent page.
        let mut t = RdpState::new();
        t.hidden.set(5, 0);
        t.hidden.set(5, 3);
        assert_eq!(t, RdpState::new());
        assert_eq!(t.hash_into(9), RdpState::new().hash_into(9));

        let mut bad = b.clone();
        bad[0] = 99;
        assert!(RdpState::from_bytes(&bad, RAM).is_none());
        let mut bad = b.clone();
        bad[3] = 1;
        assert!(RdpState::from_bytes(&bad, RAM).is_none());
        let mut bad = b.clone();
        *bad.last_mut().unwrap() = 0; // hidden bits past the end of a 4 MiB RDRAM
        assert!(RdpState::from_bytes(&bad, RAM).is_none());
        assert!(RdpState::from_bytes(&bad, crate::EXPANDED_RDRAM_SIZE).is_some());
        assert!(RdpState::from_bytes(&b[1..], RAM).is_none());

        // Non-4-KiB-multiple RDRAM size preserves hidden bits in the trailing partial page.
        let partial_ram = 6144usize; // 3072 halfwords = 1 full HPAGE (2048) + 1024 trailing words
        let mut sp = RdpState::new();
        sp.hidden.set(HPAGE + 17, 1);
        sp.hidden.set(HPAGE + 1023, 2);
        let pb = sp.to_bytes();
        let back_p = RdpState::from_bytes(&pb, partial_ram).unwrap();
        assert_eq!(back_p, sp);
        assert_eq!(back_p.hidden.get(HPAGE + 17), 1);
        assert_eq!(back_p.hidden.get(HPAGE + 1023), 2);
        assert_eq!(back_p.hidden.get(HPAGE + 1024), 3);
    }

    #[test]
    fn hidden_sparse_default_and_all_threes_helpers() {
        let mut h = Hidden::default();
        assert!(h.is_all_default(0, 64_000));
        assert!(h.is_all_default(123, 0));

        // Copy in all-3s across unaligned and multi-page spans: must keep pages sparse `None`.
        let threes = vec![3u8; HPAGE * 2 + 19];
        h.copy_in(7, &threes);
        assert!(h.is_all_default(0, HPAGE * 3));

        // Single non-3 byte at an unaligned tail position allocates only that page.
        let mut dirty = threes.clone();
        dirty[HPAGE + 13] = 2;
        h.copy_in(7, &dirty);
        assert!(!h.is_all_default(7, dirty.len()));
        assert!(h.is_all_default(0, HPAGE));
        assert_eq!(h.get(7 + HPAGE + 13), 2);
        assert_eq!(h.get(7 + HPAGE + 12), 3);

        // `fill_default` resets the span back to sparse default without touching outside pages.
        h.set(HPAGE * 3 + 5, 1);
        h.fill_default(7, dirty.len());
        assert!(h.is_all_default(7, dirty.len()));
        assert_eq!(h.get(7 + HPAGE + 13), 3);
        assert_eq!(h.get(HPAGE * 3 + 5), 1);
        assert!(!h.is_all_default(HPAGE * 3, 16));
    }

    #[test]
    fn cached_tlut_invalidation_and_span_sampling_bit_exact() {
        // Seed deterministic texture & two distinct palettes in RDRAM.
        let mut ram = vec![0u8; RAM];
        let tex_addr = 0x0010_0000usize;
        let pal_a = 0x0011_0000usize;
        let pal_b = 0x0012_0000usize;
        let fb_addr = 0x0008_0000u32;
        for i in 0..4096usize {
            ram[tex_addr + i] = (i.wrapping_mul(37).wrapping_add(13) & 0xff) as u8;
        }
        for i in 0..256usize {
            let ca = (((i * 3) & 31) << 11) | (((i * 5) & 31) << 6) | (((i * 7) & 31) << 1) | 1;
            let cb = ((((255 - i) * 7) & 31) << 11)
                | ((((255 - i) * 3) & 31) << 6)
                | (((i * 11) & 31) << 1)
                | 1;
            ram[pal_a + i * 2..pal_a + i * 2 + 2].copy_from_slice(&(ca as u16).to_be_bytes());
            ram[pal_b + i * 2..pal_b + i * 2 + 2].copy_from_slice(&(cb as u16).to_be_bytes());
        }

        let set_tile = |fmt: u32, size: u32, line: u32, tmem: u32, tile: u32, pal: u32, mt: u32, ms: u32| {
            cmd(
                0x3500_0000 | (fmt << 21) | (size << 19) | (line << 9) | tmem,
                (tile << 24) | (pal << 20) | (mt << 14) | (ms << 4),
            )
        };
        let load_tlut = |addr: u32, count: u32| -> [u64; 3] {
            [
                cmd(0x3d00_0000 | (2 << 19), addr),
                set_tile(0, 0, 0, 0x100, 1, 0, 0, 0),
                cmd(0x3000_0000, (1 << 24) | (((count - 1) << 2) << 12)),
            ]
        };
        let draw_rect = |s0: u32, t0: u32, dsdx: u32, dtdy: u32| -> [u64; 2] {
            [
                cmd(0x2400_0000 | ((64 * 4) << 12) | (32 * 4), (4 * 4) << 12 | (4 * 4)),
                ((u64::from((s0 << 16) | t0)) << 32) | u64::from((dsdx << 16) | dtdy),
            ]
        };

        // 1. Run palette A, then reload palette B on the SAME RdpState (must invalidate TLUT cache).
        let mut s_reused = RdpState::new();
        let mut ram_reused = ram.clone();
        let mut list = vec![
            cmd(0x2d00_0000, ((320 * 4) << 12) | (240 * 4)),
            cmd(0x3f00_0000 | (2 << 19) | 319, fb_addr),
            cmd(0x3c_ff_ffff, 0xfffc_f279), // G_CC_DECALRGBA
            cmd(0x2f00_a800, 0x0040_0000),  // 1-cycle bilerp + TLUT
        ];
        list.extend_from_slice(&load_tlut(pal_a as u32, 256));
        list.push(cmd(0x3d00_0000 | (2 << 21) | (1 << 19) | 63, tex_addr as u32));
        list.push(set_tile(2, 1, 8, 0, 0, 0, 5, 6));
        list.push(cmd(0x3400_0000, ((63 << 2) << 12) | (31 << 2)));
        list.push(cmd(0x3200_0000, ((63 << 2) << 12) | (31 << 2)));
        list.extend_from_slice(&draw_rect(7, 13, 0x0390, 0x03b0));
        // Overwrite upper TMEM with palette B and redraw the exact same rect.
        list.extend_from_slice(&load_tlut(pal_b as u32, 256));
        list.extend_from_slice(&draw_rect(7, 13, 0x0390, 0x03b0));
        s_reused.run_list_slice(&mut ram_reused, &bytes(&list)).unwrap();

        // Compare against a fresh RdpState that only ever loaded palette B.
        let mut s_fresh = RdpState::new();
        let mut ram_fresh = ram.clone();
        let mut list_b = vec![
            cmd(0x2d00_0000, ((320 * 4) << 12) | (240 * 4)),
            cmd(0x3f00_0000 | (2 << 19) | 319, fb_addr),
            cmd(0x3c_ff_ffff, 0xfffc_f279),
            cmd(0x2f00_a800, 0x0040_0000),
        ];
        list_b.extend_from_slice(&load_tlut(pal_b as u32, 256));
        list_b.push(cmd(0x3d00_0000 | (2 << 21) | (1 << 19) | 63, tex_addr as u32));
        list_b.push(set_tile(2, 1, 8, 0, 0, 0, 5, 6));
        list_b.push(cmd(0x3400_0000, ((63 << 2) << 12) | (31 << 2)));
        list_b.push(cmd(0x3200_0000, ((63 << 2) << 12) | (31 << 2)));
        list_b.extend_from_slice(&draw_rect(7, 13, 0x0390, 0x03b0));
        s_fresh.run_list_slice(&mut ram_fresh, &bytes(&list_b)).unwrap();

        let fb_off = fb_addr as usize;
        assert_eq!(
            &ram_reused[fb_off..fb_off + 320 * 40 * 2],
            &ram_fresh[fb_off..fb_off + 320 * 40 * 2],
            "reloaded TLUT must invalidate cached palette"
        );

        // 2. Verify `sample_span_rgba` matches `sample_texture` pixel-for-pixel across formats,
        //    including uniform CI8, partial-bank uniform CI4, non-uniform TLUT, IA8, IA16, I8, RGBA32.
        let mut tm = [0u16; 2048];
        for i in 0..1024usize {
            tm[i] = (i.wrapping_mul(0x9e37) ^ (i >> 3)) as u16;
        }
        // Bank 0 (entries 0..16): uniform; Bank 1 (entries 16..32): non-uniform; Banks 2..16: uniform.
        for idx in 0..256usize {
            let w = ((idx * 257) ^ 0x5a5a) as u16 | 1;
            let base = 0x400 | (idx << 2);
            tm[base] = w;
            tm[base + 1] = if (16..32).contains(&idx) { w ^ 0x001e } else { w };
            tm[base + 2] = w;
            tm[base + 3] = w;
        }
        let mut ctx = raster::Ctx::default();
        texture::refresh_tlut_rgba16(&tm, &mut ctx.tlut_rgba16, &mut ctx.tlut_pal_uniform);
        assert_eq!(ctx.tlut_pal_uniform, 0xffff ^ (1 << 1));

        let sts_const_t0: Vec<[i32; 2]> = (0..37).map(|k| [k * 23 - 100, 64]).collect();
        let sts_const_tf: Vec<[i32; 2]> = (0..37).map(|k| [k * 19 + 5, 77]).collect();
        let sts_diag: Vec<[i32; 2]> = (0..37).map(|k| [k * 29 - 50, k * 17 + 11]).collect();
        let mut st_work = [[0i32; 2]; 37];
        let mut got = [[0i32; 4]; 37];

        for &(fmt, size, tlut, pal) in &[
            (0u8, 2u8, false, 0u32), // RGBA16
            (0, 3, false, 0),        // RGBA32
            (3, 1, false, 0),        // IA8
            (3, 2, false, 0),        // IA16
            (4, 1, false, 0),        // I8
            (2, 0, true, 0),         // CI4 bank 0 (uniform)
            (2, 0, true, 1),         // CI4 bank 1 (non-uniform fallback)
            (2, 1, true, 0),         // CI8 (non-uniform because bank 1 differs)
        ] {
            let raw = set_tile(u32::from(fmt), u32::from(size), 8, 0, 0, pal, 5, 5);
            let tile = texture::Tile::new(raw, ((31 << 2) << 12) | ((31 << 2) << 36));
            ctx.tlut = tlut;
            ctx.tlut_type = false;
            ctx.mid_texel = true;
            for sample_quad in [false, true] {
                ctx.sample_quad = sample_quad;
                for sts in [&sts_const_t0, &sts_const_tf, &sts_diag] {
                    texture::sample_span_rgba(&ctx, &tile, &tm, sts, &mut st_work, &mut got);
                    for (k, &st) in sts.iter().enumerate() {
                        let want = texture::sample_texture(&ctx, &tile, &tm, st, false, true, [0; 4]);
                        assert_eq!(
                            got[k], want,
                            "mismatch fmt={fmt} size={size} tlut={tlut} pal={pal} quad={sample_quad} k={k}"
                        );
                    }
                }
            }
        }
        // Make all 16 banks uniform and verify CI8 uniform cached LUT path matches reference.
        for idx in 16..32usize {
            let base = 0x400 | (idx << 2);
            tm[base + 1] = tm[base];
        }
        texture::refresh_tlut_rgba16(&tm, &mut ctx.tlut_rgba16, &mut ctx.tlut_pal_uniform);
        assert_eq!(ctx.tlut_pal_uniform, 0xffff);
        let tile_ci8 = texture::Tile::new(
            set_tile(2, 1, 8, 0, 0, 0, 5, 5),
            ((31 << 2) << 12) | ((31 << 2) << 36),
        );
        ctx.tlut = true;
        for sample_quad in [false, true] {
            ctx.sample_quad = sample_quad;
            for sts in [&sts_const_t0, &sts_const_tf, &sts_diag] {
                texture::sample_span_rgba(&ctx, &tile_ci8, &tm, sts, &mut st_work, &mut got);
                for (k, &st) in sts.iter().enumerate() {
                    let want = texture::sample_texture(&ctx, &tile_ci8, &tm, st, false, true, [0; 4]);
                    assert_eq!(got[k], want, "CI8 uniform mismatch quad={sample_quad} k={k}");
                }
            }
        }
    }
}
