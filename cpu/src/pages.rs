//! A rewind save owns its pages independently. When capturing sequentially
//! after an earlier save (or a restore from one), an exact per-page dirty
//! bitset avoids scanning unmodified pages while still comparing dirty pages
//! byte-for-byte (never trusting hashes). Under heavy full-RAM churn, a single
//! contiguous `Dense` copy avoids thousands of small per-page allocations.
use super::{
    memory_digest::{blank, first_nonzero_chunk64_from, PAGE},
    Machine, RestoreError, Snapshot,
};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);

fn alloc_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, Ordering::Relaxed)
}

pub(crate) const MAX_DIRTY_WORDS: usize = 32; // Covers up to 8 MiB (2,048 x 4 KiB pages).
const HISTORY_LEN: usize = 16;
pub(crate) const MAX_CODE_PAGES: usize = MAX_DIRTY_WORDS * 64;
pub(crate) const ICACHE_SLOTS: usize = 512;
pub(crate) const PC_V2S_SLOTS: usize = 256;

struct DirtyHistory {
    entries: [(u64, u64, [u64; MAX_DIRTY_WORDS]); HISTORY_LEN],
    head: usize,
}

impl DirtyHistory {
    fn new() -> Self {
        Self {
            entries: [(0, 0, [0u64; MAX_DIRTY_WORDS]); HISTORY_LEN],
            head: 0,
        }
    }

    fn clear(&mut self) {
        for e in &mut self.entries {
            e.1 = 0;
        }
        self.head = 0;
    }

    fn record(&mut self, from_epoch: u64, to_epoch: u64, words: &[u64; MAX_DIRTY_WORDS]) {
        self.entries[self.head] = (from_epoch, to_epoch, *words);
        self.head = (self.head + 1) & (HISTORY_LEN - 1);
    }

    fn find_to(&self, to_epoch: u64) -> Option<(u64, &[u64; MAX_DIRTY_WORDS])> {
        for &(from, to, ref words) in &self.entries {
            if to == to_epoch && to != 0 {
                return Some((from, words));
            }
        }
        None
    }
}

pub(crate) struct DirtyPages {
    words: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Per-page bitset of physical 4 KiB pages currently cached & unmodified in [`ICache`].
    /// Cleared automatically on every RAM write (`mark_byte` / `mark_range`) and snapshot restore.
    code_clean: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Per-page bitset of physical 4 KiB pages currently compiled into the active VR4300 JIT
    /// module. Tracked independently of `code_clean` so in-place ICache `sync_store` writes
    /// (which intentionally keep `code_clean` set) still invalidate compiled JIT code.
    jit_watched: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Exact 1024-bit compiled-instruction word bitmap per page in `jit_watched` (`(pg, [u64; 16])`),
    /// so writes to `.data` sharing a 4 KiB page with `.text` do not falsely kill the JIT while
    /// any write overlapping a compiled instruction word immediately bumps `jit_epoch`.
    jit_word_masks: RefCell<Vec<(usize, [u64; 16])>>,
    /// Pages dirtied since the last `sync_digest` call (OR'd from `words` on `sync_to` / `capture`,
    /// set all-1s on `invalidate`).
    digest_dirty: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Pages dirtied since the last `PageSnapshot::capture` / `sync_to` that were already drained
    /// from `words` by `sync_hash`. Allows `sync_hash` to clear `words` so unchanged pages are
    /// never re-hashed across frames, while keeping incremental snapshot capture 100% exact.
    snap_dirty: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Pages written by CPU/DMA/SW-RDP since the last GPU color target cleared its range
    /// (`clear_gpu_written_range`), accumulating bits drained from `words` so GPU FBOs can
    /// detect host RDRAM overwrites (e.g. CPU blanking or 2D splash draws) at zero store cost.
    gpu_written: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Cached per-page 64-bit hashes for `Machine::sync_digest`, refreshed lazily for dirty pages only.
    digest_hashes: Box<[Cell<u64>]>,
    /// Bounded ring of recent incremental `(from_epoch, to_epoch, dirty_words)` transitions for
    /// exact delta-restore on rollback without full 4/8 MiB copies or cold ICache wipes.
    history: Box<RefCell<DirtyHistory>>,
    word_count: usize,
    /// Monotonic epoch of the `PageSnapshot` relative to which `words` tracks
    /// RAM mutations. `0` means no valid base (force full scan on next save).
    epoch: Cell<u64>,
    /// Bumped whenever any `code_clean` bit is cleared (DMA/RDP write, restore, eviction),
    /// invalidating derived virtual-to-slot code caches in O(1).
    code_epoch: Cell<u32>,
    /// Bumped whenever any write or restore touches a page in `jit_watched`, invalidating
    /// active VR4300 JIT execution in O(1) independently of `code_clean`.
    jit_epoch: Cell<u32>,
    /// Bumped whenever any `words` bit is cleared (`sync_hash`/`capture`/`sync_to`/`invalidate`),
    /// any `code_clean` bit is set (`set_code_clean`), or `jit_watched` is armed.
    safe_store_gen: Cell<u32>,
}

impl DirtyPages {
    pub(crate) fn new(ram_bytes: usize) -> Self {
        let pages = ram_bytes.div_ceil(PAGE);
        let word_count = pages.div_ceil(64).max(1);
        assert!(word_count <= MAX_DIRTY_WORDS, "RAM exceeds dirty bitmap capacity");
        Self {
            words: std::array::from_fn(|_| Cell::new(0)),
            code_clean: std::array::from_fn(|_| Cell::new(0)),
            jit_watched: std::array::from_fn(|_| Cell::new(0)),
            jit_word_masks: RefCell::new(Vec::new()),
            digest_dirty: std::array::from_fn(|_| Cell::new(u64::MAX)),
            snap_dirty: std::array::from_fn(|_| Cell::new(0)),
            gpu_written: std::array::from_fn(|_| Cell::new(0)),
            digest_hashes: vec![Cell::new(0); pages].into_boxed_slice(),
            history: Box::new(RefCell::new(DirtyHistory::new())),
            word_count,
            epoch: Cell::new(0),
            code_epoch: Cell::new(1),
            jit_epoch: Cell::new(1),
            safe_store_gen: Cell::new(1),
        }
    }

    #[inline(always)]
    pub(crate) fn word_count(&self) -> usize {
        self.word_count
    }

    /// Return an exact bitset superset of every 4 KiB page written since `target_epoch`,
    /// or `None` if `target_epoch` is not reachable through recent incremental captures.
    pub(crate) fn delta_since(
        &self,
        target_epoch: u64,
        page_count: usize,
    ) -> Option<[u64; MAX_DIRTY_WORDS]> {
        let cur_epoch = self.epoch.get();
        if target_epoch == 0 || cur_epoch == 0 || self.word_count * 64 < page_count {
            return None;
        }
        let mut mask = [0u64; MAX_DIRTY_WORDS];
        for i in 0..self.word_count {
            mask[i] = self.words[i].get() | self.snap_dirty[i].get();
        }
        if cur_epoch == target_epoch {
            return Some(mask);
        }
        let hist = self.history.borrow();
        let mut ep = cur_epoch;
        for _ in 0..HISTORY_LEN {
            let Some((from_ep, w)) = hist.find_to(ep) else {
                return None;
            };
            for i in 0..self.word_count {
                mask[i] |= w[i];
            }
            ep = from_ep;
            if ep == target_epoch {
                return Some(mask);
            }
        }
        None
    }

    /// Update dirty/digest/code_clean bitsets after a masked delta-restore to `target_epoch`.
    /// Returns `true` iff any cached `ICache` code page overlapped `changed_mask`.
    pub(crate) fn sync_delta_restore(
        &self,
        target_epoch: u64,
        changed_mask: &[u64; MAX_DIRTY_WORDS],
    ) -> bool {
        let mut code_invalidated = false;
        let mut jit_invalidated = false;
        for i in 0..self.word_count {
            if self.words[i].get() != 0 {
                self.words[i].set(0);
            }
            if self.snap_dirty[i].get() != 0 {
                self.snap_dirty[i].set(0);
            }
            if self.gpu_written[i].get() != 0 {
                self.gpu_written[i].set(0);
            }
            let m = changed_mask[i];
            if m != 0 {
                self.digest_dirty[i].set(self.digest_dirty[i].get() | m);
                let cc = self.code_clean[i].get();
                if (cc & m) != 0 {
                    self.code_clean[i].set(cc & !m);
                    code_invalidated = true;
                }
                if (self.jit_watched[i].get() & m) != 0 {
                    jit_invalidated = true;
                }
            }
        }
        self.epoch.set(target_epoch);
        if code_invalidated {
            self.bump_code_epoch();
        }
        if jit_invalidated {
            self.bump_jit_epoch();
        }
        self.bump_safe_store_gen();
        code_invalidated
    }

    /// Recompute cached page hashes for any page dirtied since the last `sync_digest`
    /// and fold all page hashes into `header`. Guaranteed bit-exact with `sync_hash_scratch`.
    pub(crate) fn sync_hash(&self, mut h: u64, ram: &[u8]) -> u64 {
        let (pages, tail) = ram.as_chunks::<PAGE>();
        let n = pages.len();
        if n > self.digest_hashes.len() {
            return crate::memory_digest::sync_hash_scratch(h, ram);
        }
        let mut any_words_cleared = false;
        let mut batch = [0usize; 4];
        let mut batch_len = 0usize;
        for wi in 0..self.word_count {
            let w = self.words[wi].get();
            let d = self.digest_dirty[wi].get();
            if (w | d) == 0 {
                continue;
            }
            if w != 0 {
                self.words[wi].set(0);
                any_words_cleared = true;
                self.snap_dirty[wi].set(self.snap_dirty[wi].get() | w);
                self.gpu_written[wi].set(self.gpu_written[wi].get() | w);
            }
            if d != 0 {
                self.digest_dirty[wi].set(0);
            }
            let mut mask = d | w;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let pg = wi * 64 + bit;
                if pg < n {
                    batch[batch_len] = pg;
                    batch_len += 1;
                    if batch_len == 4 {
                        let [p0, p1, p2, p3] = batch;
                        let [h0, h1, h2, h3] = crate::memory_digest::hash_4pages_fast(
                            &pages[p0],
                            &pages[p1],
                            &pages[p2],
                            &pages[p3],
                        );
                        self.digest_hashes[p0].set(crate::memory_digest::premix64(h0));
                        self.digest_hashes[p1].set(crate::memory_digest::premix64(h1));
                        self.digest_hashes[p2].set(crate::memory_digest::premix64(h2));
                        self.digest_hashes[p3].set(crate::memory_digest::premix64(h3));
                        batch_len = 0;
                    }
                }
            }
        }
        if batch_len >= 2 {
            let (ha, hb) =
                crate::memory_digest::hash_2pages_fast(&pages[batch[0]], &pages[batch[1]]);
            self.digest_hashes[batch[0]].set(crate::memory_digest::premix64(ha));
            self.digest_hashes[batch[1]].set(crate::memory_digest::premix64(hb));
            if batch_len == 3 {
                self.digest_hashes[batch[2]].set(crate::memory_digest::premix64(
                    crate::memory_digest::hash_page_fast(&pages[batch[2]]),
                ));
            }
        } else if batch_len == 1 {
            self.digest_hashes[batch[0]].set(crate::memory_digest::premix64(
                crate::memory_digest::hash_page_fast(&pages[batch[0]]),
            ));
        }
        if any_words_cleared {
            self.bump_safe_store_gen();
        }
        let (chunks, rem) = self.digest_hashes[..n].as_chunks::<4>();
        for c in chunks {
            h = crate::memory_digest::mix64_premixed(h, c[0].get());
            h = crate::memory_digest::mix64_premixed(h, c[1].get());
            h = crate::memory_digest::mix64_premixed(h, c[2].get());
            h = crate::memory_digest::mix64_premixed(h, c[3].get());
        }
        for cell in rem {
            h = crate::memory_digest::mix64_premixed(h, cell.get());
        }
        if !tail.is_empty() {
            h = crate::fnv(h, tail);
        }
        crate::memory_digest::avalanche64(h)
    }

    #[inline(always)]
    pub(crate) fn code_epoch(&self) -> u32 {
        self.code_epoch.get()
    }

    #[inline(always)]
    pub(crate) fn bump_code_epoch(&self) {
        let next = self.code_epoch.get().wrapping_add(1);
        self.code_epoch.set(if next == 0 { 1 } else { next });
    }

    #[inline(always)]
    pub(crate) fn jit_epoch(&self) -> u32 {
        self.jit_epoch.get()
    }

    #[inline(always)]
    pub(crate) fn bump_jit_epoch(&self) {
        let next = self.jit_epoch.get().wrapping_add(1);
        self.jit_epoch.set(if next == 0 { 1 } else { next });
    }

    #[inline(always)]
    pub(crate) fn is_jit_watched(&self, page: usize) -> bool {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        (self.jit_watched[idx].get() >> (page & 63)) & 1 != 0
    }

    #[inline]
    pub(crate) fn set_jit_watched(&self, entries: &[(usize, [u64; 16])]) {
        for i in 0..self.word_count {
            self.jit_watched[i].set(0);
        }
        let mut masks = self.jit_word_masks.borrow_mut();
        masks.clear();
        for &(page, word_mask) in entries {
            let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
            let mask = 1u64 << (page & 63);
            let cell = &self.jit_watched[idx];
            cell.set(cell.get() | mask);
            if let Some((_, existing)) = masks.iter_mut().find(|(pg, _)| *pg == page) {
                for (dst, src) in existing.iter_mut().zip(word_mask.iter()) {
                    *dst |= *src;
                }
            } else {
                masks.push((page, word_mask));
            }
        }
        if !entries.is_empty() {
            self.bump_safe_store_gen();
        }
    }

    #[inline]
    pub(crate) fn clear_jit_watched(&self) {
        for i in 0..self.word_count {
            self.jit_watched[i].set(0);
        }
        self.jit_word_masks.borrow_mut().clear();
    }

    #[cold]
    #[inline(never)]
    fn jit_word_hit(&self, page: usize, byte_offset: usize, words: usize) -> bool {
        let wi = (byte_offset >> 2) & 1023;
        let masks = self.jit_word_masks.borrow();
        for &(pg, ref m) in masks.iter() {
            if pg == page {
                if (m[wi >> 6] & (1u64 << (wi & 63))) != 0 {
                    return true;
                }
                if words == 2
                    && wi + 1 < 1024
                    && (m[(wi + 1) >> 6] & (1u64 << ((wi + 1) & 63))) != 0
                {
                    return true;
                }
                return false;
            }
        }
        false
    }

    #[cold]
    #[inline(never)]
    fn jit_range_hit(&self, page: usize, lo_byte: usize, hi_byte_incl: usize) -> bool {
        let lo_wi = (lo_byte >> 2) & 1023;
        let hi_wi = (hi_byte_incl >> 2) & 1023;
        let masks = self.jit_word_masks.borrow();
        for &(pg, ref m) in masks.iter() {
            if pg == page {
                let mut w = lo_wi;
                while w <= hi_wi {
                    let word_idx = w >> 6;
                    let lo_bit = w & 63;
                    let end_in_word = ((word_idx + 1) * 64 - 1).min(hi_wi);
                    let hi_bit = end_in_word & 63;
                    let width = hi_bit - lo_bit + 1;
                    let bitmask = if width == 64 {
                        u64::MAX
                    } else {
                        ((1u64 << width) - 1) << lo_bit
                    };
                    if (m[word_idx] & bitmask) != 0 {
                        return true;
                    }
                    w = end_in_word + 1;
                }
                return false;
            }
        }
        false
    }

    #[inline(always)]
    pub(crate) fn safe_store_gen(&self) -> u32 {
        self.safe_store_gen.get()
    }

    #[inline(always)]
    pub(crate) fn bump_safe_store_gen(&self) {
        let next = self.safe_store_gen.get().wrapping_add(1);
        self.safe_store_gen.set(if next == 0 { 1 } else { next });
    }

    /// Mark the 4 KiB page containing `byte_offset` dirty and check both `code_clean` and
    /// `jit_word_masks` (for `words` consecutive 32-bit words, `1` or `2`).
    /// Returns `(not_code_clean, hit_jit_code)`.
    #[inline(always)]
    pub(crate) fn mark_store_if_not_code(&self, byte_offset: usize, words: usize) -> (bool, bool) {
        let page = byte_offset >> 12;
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        let mask = 1u64 << (page & 63);
        let cell = &self.words[idx];
        let w = cell.get();
        if (w & mask) == 0 {
            cell.set(w | mask);
        }
        let hit_jit = if (self.jit_watched[idx].get() & mask) != 0
            && self.jit_word_hit(page, byte_offset, words)
        {
            self.bump_jit_epoch();
            true
        } else {
            false
        };
        ((self.code_clean[idx].get() & mask) == 0, hit_jit)
    }

    #[inline(always)]
    pub(crate) fn mark_byte_if_not_code(&self, byte_offset: usize) -> bool {
        self.mark_store_if_not_code(byte_offset, 1).0
    }

    #[cold]
    #[inline(never)]
    fn mark_range_slow_page(&self, page: usize, lo_b: usize, hi_b: usize) {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        let mask = 1u64 << (page & 63);
        if (self.jit_watched[idx].get() & mask) != 0 && self.jit_range_hit(page, lo_b, hi_b) {
            self.bump_jit_epoch();
        }
        let cc = &self.code_clean[idx];
        let v = cc.get();
        if (v & mask) != 0 {
            cc.set(v & !mask);
            self.bump_code_epoch();
        }
    }

    #[cold]
    #[inline(never)]
    fn mark_range_multi(&self, start: usize, end_incl: usize, first: usize, last: usize) {
        for page in first..=last {
            let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
            let mask = 1u64 << (page & 63);
            let cell = &self.words[idx];
            let w = cell.get();
            if (w & mask) == 0 {
                cell.set(w | mask);
            }
            if ((self.jit_watched[idx].get() | self.code_clean[idx].get()) & mask) != 0 {
                let page_base = page << 12;
                let lo_b = if page == first { start - page_base } else { 0 };
                let hi_b = if page == last { end_incl - page_base } else { 4095 };
                self.mark_range_slow_page(page, lo_b, hi_b);
            }
        }
    }

    #[inline]
    pub(crate) fn mark_range(&self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end_incl = start + len - 1;
        let first = start >> 12;
        let last = end_incl >> 12;
        if first == last {
            let idx = (first >> 6) & (MAX_DIRTY_WORDS - 1);
            let mask = 1u64 << (first & 63);
            let cell = &self.words[idx];
            let w = cell.get();
            if (w & mask) == 0 {
                cell.set(w | mask);
            }
            if ((self.jit_watched[idx].get() | self.code_clean[idx].get()) & mask) != 0 {
                let page_base = first << 12;
                self.mark_range_slow_page(first, start - page_base, end_incl - page_base);
            }
            return;
        }
        self.mark_range_multi(start, end_incl, first, last);
    }

    #[inline(always)]
    pub(crate) fn is_code_clean(&self, page: usize) -> bool {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        (self.code_clean[idx].get() >> (page & 63)) & 1 != 0
    }

    /// True iff `page` is already marked dirty in `words` and is neither `code_clean` nor
    /// `jit_watched`, so an idempotent RAM store writing identical bytes is 100% unobservable.
    #[inline(always)]
    pub(crate) fn is_dirty_data_page(&self, page: usize) -> bool {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        let mask = 1u64 << (page & 63);
        (self.words[idx].get() & mask) != 0
            && (self.code_clean[idx].get() & mask) == 0
            && (self.jit_watched[idx].get() & mask) == 0
    }

    #[inline(always)]
    pub(crate) fn set_code_clean(&self, page: usize) {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        let mask = 1u64 << (page & 63);
        let cc = &self.code_clean[idx];
        cc.set(cc.get() | mask);
        self.bump_safe_store_gen();
    }

    #[inline(always)]
    pub(crate) fn clear_code_clean(&self, page: usize) {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        let mask = 1u64 << (page & 63);
        let cc = &self.code_clean[idx];
        cc.set(cc.get() & !mask);
    }

    #[inline]
    pub(crate) fn invalidate(&self) {
        self.epoch.set(0);
        self.history.borrow_mut().clear();
        for i in 0..self.word_count {
            self.words[i].set(0);
            self.snap_dirty[i].set(0);
            self.gpu_written[i].set(0);
            self.code_clean[i].set(0);
            self.digest_dirty[i].set(u64::MAX);
        }
        self.bump_code_epoch();
        self.bump_jit_epoch();
        self.bump_safe_store_gen();
    }

    #[inline]
    pub(crate) fn sync_to(&self, epoch: u64, page_count: usize) {
        if self.word_count * 64 >= page_count && page_count <= MAX_DIRTY_WORDS * 64 {
            for i in 0..self.word_count {
                let w = self.words[i].replace(0);
                if w != 0 {
                    self.digest_dirty[i].set(self.digest_dirty[i].get() | w);
                    self.gpu_written[i].set(self.gpu_written[i].get() | w);
                }
                self.snap_dirty[i].set(0);
            }
            self.epoch.set(epoch);
            self.bump_safe_store_gen();
        } else {
            self.epoch.set(0);
        }
    }

    /// Record RDRAM pages modified by a GPU readback host replay (`oc_rdp_replay_on_host`).
    /// Updates `digest_dirty`, `snap_dirty`, `code_clean`, and `jit_watched` without marking
    /// `words` or `gpu_written` so presentation never mistakes GPU-already-drawn replay writes
    /// for a subsequent CPU overwrite.
    #[inline]
    pub(crate) fn mark_gpu_replay_range(&self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end_incl = start + len - 1;
        let first = start >> 12;
        let last = end_incl >> 12;
        for page in first..=last {
            let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
            let mask = 1u64 << (page & 63);
            self.digest_dirty[idx].set(self.digest_dirty[idx].get() | mask);
            self.snap_dirty[idx].set(self.snap_dirty[idx].get() | mask);
            if (self.jit_watched[idx].get() & mask) != 0 {
                let page_base = page << 12;
                let lo_b = if page == first { start - page_base } else { 0 };
                let hi_b = if page == last { end_incl - page_base } else { 4095 };
                if self.jit_range_hit(page, lo_b, hi_b) {
                    self.bump_jit_epoch();
                }
            }
            let cc = &self.code_clean[idx];
            let v = cc.get();
            if (v & mask) != 0 {
                cc.set(v & !mask);
                self.bump_code_epoch();
            }
        }
    }

    /// Clear `gpu_written` (and drain `words` into `digest_dirty`/`snap_dirty`) for all 4 KiB
    /// pages strictly interior to `[start, end)` on a full GPU overwrite.
    pub(crate) fn clear_gpu_written_range(&self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        let first = start.saturating_add(PAGE - 1) >> 12;
        let last_excl = (end >> 12).min(self.word_count * 64);
        if first >= last_excl {
            return;
        }
        let mut cleared_words = false;
        let mut p = first;
        while p < last_excl {
            let wi = p >> 6;
            let lo = p & 63;
            let end_in_word = ((wi + 1) * 64).min(last_excl);
            let width = end_in_word - p;
            let mask = if width == 64 {
                u64::MAX
            } else {
                ((1u64 << width) - 1) << lo
            };
            let w = self.words[wi].get();
            let hit = w & mask;
            if hit != 0 {
                self.words[wi].set(w & !mask);
                self.digest_dirty[wi].set(self.digest_dirty[wi].get() | hit);
                self.snap_dirty[wi].set(self.snap_dirty[wi].get() | hit);
                cleared_words = true;
            }
            let gw = self.gpu_written[wi].get();
            if (gw & mask) != 0 {
                self.gpu_written[wi].set(gw & !mask);
            }
            p = end_in_word;
        }
        if cleared_words {
            self.bump_safe_store_gen();
        }
    }

    /// Returns `true` if EVERY 4 KiB page strictly interior to `[start, end)` was written by
    /// CPU/DMA/SW-RDP since the last `clear_gpu_written_range` for that range (indicating a
    /// full host-drawn frame such as a 2D splash/logo or CPU blanking pass).
    pub(crate) fn all_gpu_written_in_range(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        let first = start.saturating_add(PAGE - 1) >> 12;
        let last_excl = (end >> 12).min(self.word_count * 64);
        if first >= last_excl {
            return false;
        }
        let mut p = first;
        while p < last_excl {
            let wi = p >> 6;
            let lo = p & 63;
            let end_in_word = ((wi + 1) * 64).min(last_excl);
            let width = end_in_word - p;
            let mask = if width == 64 {
                u64::MAX
            } else {
                ((1u64 << width) - 1) << lo
            };
            if ((self.words[wi].get() | self.gpu_written[wi].get()) & mask) != mask {
                return false;
            }
            p = end_in_word;
        }
        true
    }
}

/// Pack a pre-decoded VR4300 instruction for `ram_burst`:
/// bits 0..8 = dense op tag (`0..=76`), 8..16 = `a`, 16..24 = `b`, 24..32 = `c`, 32..64 = `imm`.
#[inline]
fn pack_vr4300(tag: u8, a: u8, b: u8, c: u8, imm: u32) -> u64 {
    u64::from(tag)
        | (u64::from(a) << 8)
        | (u64::from(b) << 16)
        | (u64::from(c) << 24)
        | (u64::from(imm) << 32)
}

pub(crate) fn decode_vr4300(word: u32) -> u64 {
    if word == 0 {
        return 0;
    }
    let op = word >> 26;
    let rs = ((word >> 21) & 31) as u8;
    let rt = ((word >> 16) & 31) as u8;
    let simm = word as i16 as i32 as u32;
    let uimm = word & 0xFFFF;
    let br_off = ((word as i16 as i32) << 2) as u32;
    match op {
        0 => {
            let rd = ((word >> 11) & 31) as u8;
            let sa = ((word >> 6) & 31) as u8;
            let funct = word & 63;
            match funct {
                0 => if rd == 0 { 0 } else { pack_vr4300(8, rd, rt, sa, 0) }, // SLL
                2 => if rd == 0 { 0 } else { pack_vr4300(9, rd, rt, sa, 0) }, // SRL
                3 => if rd == 0 { 0 } else { pack_vr4300(10, rd, rt, sa, 0) }, // SRA
                4 => if rd == 0 { 0 } else { pack_vr4300(33, rd, rs, rt, 0) }, // SLLV
                6 => if rd == 0 { 0 } else { pack_vr4300(34, rd, rs, rt, 0) }, // SRLV
                7 => if rd == 0 { 0 } else { pack_vr4300(35, rd, rs, rt, 0) }, // SRAV
                8 => pack_vr4300(65, 0, rs, 0, 0), // JR
                9 => pack_vr4300(67, rd, rs, 0, 0), // JALR
                15 if word == 15 => 0, // SYNC
                16 => if rd == 0 { 0 } else { pack_vr4300(40, rd, 0, 0, 0) }, // MFHI
                17 => pack_vr4300(42, 0, rs, 0, 0), // MTHI
                18 => if rd == 0 { 0 } else { pack_vr4300(39, rd, 0, 0, 0) }, // MFLO
                19 => pack_vr4300(41, 0, rs, 0, 0), // MTLO
                20 => if rd == 0 { 0 } else { pack_vr4300(58, rd, rs, rt, 0) }, // DSLLV
                22 => if rd == 0 { 0 } else { pack_vr4300(59, rd, rs, rt, 0) }, // DSRLV
                23 => if rd == 0 { 0 } else { pack_vr4300(60, rd, rs, rt, 0) }, // DSRAV
                24..=31 => pack_vr4300(43, 0, rs, rt, funct), // MULT..DDIVU
                32 => pack_vr4300(44, rd, rs, rt, 0), // ADD (traps even if rd==0)
                33 => if rd == 0 { 0 } else { pack_vr4300(4, rd, rs, rt, 0) }, // ADDU
                34 => pack_vr4300(45, rd, rs, rt, 0), // SUB (traps even if rd==0)
                35 => if rd == 0 { 0 } else { pack_vr4300(13, rd, rs, rt, 0) }, // SUBU
                36 => if rd == 0 { 0 } else { pack_vr4300(12, rd, rs, rt, 0) }, // AND
                37 => if rd == 0 { 0 } else { pack_vr4300(7, rd, rs, rt, 0) }, // OR
                38 => if rd == 0 { 0 } else { pack_vr4300(36, rd, rs, rt, 0) }, // XOR
                39 => if rd == 0 { 0 } else { pack_vr4300(38, rd, rs, rt, 0) }, // NOR
                42 => if rd == 0 { 0 } else { pack_vr4300(14, rd, rs, rt, 0) }, // SLT
                43 => if rd == 0 { 0 } else { pack_vr4300(15, rd, rs, rt, 0) }, // SLTU
                44 => pack_vr4300(50, rd, rs, rt, 0), // DADD
                45 => if rd == 0 { 0 } else { pack_vr4300(47, rd, rs, rt, 0) }, // DADDU
                46 => pack_vr4300(51, rd, rs, rt, 0), // DSUB
                47 => if rd == 0 { 0 } else { pack_vr4300(48, rd, rs, rt, 0) }, // DSUBU
                56 => if rd == 0 { 0 } else { pack_vr4300(52, rd, rt, sa, 0) }, // DSLL
                58 => if rd == 0 { 0 } else { pack_vr4300(53, rd, rt, sa, 0) }, // DSRL
                59 => if rd == 0 { 0 } else { pack_vr4300(54, rd, rt, sa, 0) }, // DSRA
                60 => if rd == 0 { 0 } else { pack_vr4300(55, rd, rt, sa, 0) }, // DSLL32
                62 => if rd == 0 { 0 } else { pack_vr4300(56, rd, rt, sa, 0) }, // DSRL32
                63 => if rd == 0 { 0 } else { pack_vr4300(57, rd, rt, sa, 0) }, // DSRA32
                _ => 81,
            }
        }
        1 if matches!(rt, 0..=3 | 16..=19) => pack_vr4300(74, 0, rs, rt, br_off),
        2 => pack_vr4300(66, 0, 0, 0, (word & 0x03FF_FFFF) << 2), // J
        3 => pack_vr4300(64, 0, 0, 0, (word & 0x03FF_FFFF) << 2), // JAL
        4 => pack_vr4300(62, rt, rs, 0, br_off), // BEQ
        5 => pack_vr4300(63, rt, rs, 0, br_off), // BNE
        6 if rt == 0 => pack_vr4300(68, 0, rs, 0, br_off), // BLEZ
        7 if rt == 0 => pack_vr4300(69, 0, rs, 0, br_off), // BGTZ
        8 => pack_vr4300(46, rt, rs, 0, simm), // ADDI (traps even if rt==0)
        9 => if rt == 0 { 0 } else { pack_vr4300(3, rt, rs, 0, simm) }, // ADDIU
        10 => if rt == 0 { 0 } else { pack_vr4300(16, rt, rs, 0, simm) }, // SLTI
        11 => if rt == 0 { 0 } else { pack_vr4300(17, rt, rs, 0, simm) }, // SLTIU
        12 => if rt == 0 { 0 } else { pack_vr4300(11, rt, rs, 0, uimm) }, // ANDI
        13 => if rt == 0 { 0 } else { pack_vr4300(6, rt, rs, 0, uimm) }, // ORI
        14 => if rt == 0 { 0 } else { pack_vr4300(37, rt, rs, 0, uimm) }, // XORI
        15 => if rt == 0 { 0 } else { pack_vr4300(5, rt, 0, 0, uimm << 16) }, // LUI
        16 => {
            let rd = ((word >> 11) & 31) as u8;
            if (word & 0x7FF) == 0 {
                if rs == 0 && matches!(rd, 4 | 9 | 11 | 12 | 13 | 14) {
                    pack_vr4300(76, rt, rd, 0, 0) // MFC0 CONTEXT/COUNT/COMPARE/STATUS/CAUSE/EPC
                } else if rs == 4 && matches!(rd, 2 | 3 | 5 | 12 | 14) {
                    pack_vr4300(76, rt, rd, 1, 0) // MTC0 ENTRY_LO0/ENTRY_LO1/PAGE_MASK/STATUS/EPC
                } else {
                    81
                }
            } else if rs == 16 && (word & 0x01FF_FFC0) == 0 {
                match word & 63 {
                    6 => pack_vr4300(76, 0, 0, 2, 0),  // TLBWR
                    24 => pack_vr4300(76, 0, 0, 3, 0), // ERET
                    _ => 81,
                }
            } else {
                81
            }
        }
        17 => {
            let rd = ((word >> 11) & 31) as u8;
            if rs == 8 && rt <= 3 {
                pack_vr4300(75, rt, 0, 0, br_off) // BC1*
            } else if matches!(rs, 16 | 17 | 20 | 21) {
                pack_vr4300(31, 0, 0, 0, word) // COP1 exec_op
            } else if matches!(rs, 0 | 1 | 2 | 4 | 5 | 6) && (word & 0x7FF) == 0 {
                pack_vr4300(32, rt, rs, rd, 0) // MFC1/DMFC1/CFC1/MTC1/DMTC1/CTC1
            } else {
                81
            }
        }
        20 => pack_vr4300(70, rt, rs, 0, br_off), // BEQL
        21 => pack_vr4300(71, rt, rs, 0, br_off), // BNEL
        22 if rt == 0 => pack_vr4300(72, 0, rs, 0, br_off), // BLEZL
        23 if rt == 0 => pack_vr4300(73, 0, rs, 0, br_off), // BGTZL
        25 => if rt == 0 { 0 } else { pack_vr4300(49, rt, rs, 0, simm) }, // DADDIU
        32 => if rt == 0 { 81 } else { pack_vr4300(21, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LB
        33 => if rt == 0 { 81 } else { pack_vr4300(19, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LH
        34 => pack_vr4300(77, rt, rs, 0, simm), // LWL
        35 => if rt == 0 { 81 } else { pack_vr4300(1, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LW
        36 => if rt == 0 { 81 } else { pack_vr4300(20, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LBU
        37 => if rt == 0 { 81 } else { pack_vr4300(18, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LHU
        38 => pack_vr4300(78, rt, rs, 0, simm), // LWR
        39 => if rt == 0 { 81 } else { pack_vr4300(24, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LWU
        40 => pack_vr4300(23, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // SB
        41 => pack_vr4300(22, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // SH
        42 => pack_vr4300(79, rt, rs, 0, simm), // SWL
        43 => pack_vr4300(2, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // SW
        46 => pack_vr4300(80, rt, rs, 0, simm), // SWR
        47 => 61, // CACHE
        49 => pack_vr4300(27, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // LWC1
        53 => pack_vr4300(29, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // LDC1
        55 => if rt == 0 { 81 } else { pack_vr4300(25, rt, rs, 0, simm.wrapping_add(0x8000_0000)) }, // LD
        57 => pack_vr4300(28, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // SWC1
        61 => pack_vr4300(30, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // SDC1
        63 => pack_vr4300(26, rt, rs, 0, simm.wrapping_add(0x8000_0000)), // SD
        _ => 81,
    }
}

/// Derived collision-free pre-decoded 4 KiB instruction page cache for `ram_burst`.
/// Coherency is enforced automatically via [`DirtyPages::code_clean`] on every CPU store,
/// DMA, RDP write, and snapshot/checkpoint restore; excluded from state hashes & checkpoints.
/// Invariant: `dirty.is_code_clean(pg)` is true iff `page_to_slot[pg]` holds a valid slot
/// containing the exact pre-decoded ops of physical page `pg`.
pub(crate) struct ICache {
    page_to_slot: Box<[u16; MAX_CODE_PAGES]>,
    slot_to_page: Box<[u16; ICACHE_SLOTS]>,
    next_evict: usize,
    pages: Option<Box<[[u64; 1024]; ICACHE_SLOTS]>>,
    /// Direct-mapped virtual code page -> `(ppage << 16) | slot` micro-cache.
    /// Valid while `pc_v2s_gen` matches `((tlb_gen << 33) | (TLB << 32) | code_epoch)`.
    pc_v2s_vpage: Box<[u64; PC_V2S_SLOTS]>,
    pc_v2s_pp_slot: Box<[u64; PC_V2S_SLOTS]>,
    pc_v2s_gen: u64,
}

impl ICache {
    pub(crate) fn new() -> Self {
        Self {
            page_to_slot: vec![u16::MAX; MAX_CODE_PAGES]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            slot_to_page: vec![u16::MAX; ICACHE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            next_evict: 0,
            pages: None,
            pc_v2s_vpage: vec![u64::MAX; PC_V2S_SLOTS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            pc_v2s_pp_slot: vec![0u64; PC_V2S_SLOTS]
                .into_boxed_slice()
                .try_into()
                .unwrap(),
            pc_v2s_gen: 0,
        }
    }

    pub(crate) fn clear_jit_traps(&mut self, traps: &mut Vec<(usize, usize)>, ram: &[u8]) {
        if traps.is_empty() {
            return;
        }
        if let Some(pages) = self.pages.as_deref_mut() {
            for &(pg, wi) in traps.iter() {
                if pg < MAX_CODE_PAGES {
                    let slot = self.page_to_slot[pg];
                    if slot != u16::MAX {
                        let off = (pg << 12) + (wi << 2);
                        if off + 4 <= ram.len() {
                            let w = u32::from_be_bytes([
                                ram[off],
                                ram[off + 1],
                                ram[off + 2],
                                ram[off + 3],
                            ]);
                            pages[slot as usize][wi] = decode_vr4300(w);
                        }
                    }
                }
            }
        }
        traps.clear();
    }

    pub(crate) fn set_jit_traps(
        &mut self,
        pages_to_ensure: &[usize],
        new_traps: Vec<(usize, usize)>,
        traps_store: &mut Vec<(usize, usize)>,
        ram: &[u8],
        dirty: &DirtyPages,
    ) {
        self.clear_jit_traps(traps_store, ram);
        self.ensure_allocated();
        let wlen = ram.len() >> 2;
        let ram4 = unsafe { core::slice::from_raw_parts(ram.as_ptr() as *const [u8; 4], wlen) };
        let pages = self.pages.as_deref_mut().unwrap();
        for &pg in pages_to_ensure {
            if pg < MAX_CODE_PAGES && pg * 4096 + 4096 <= ram.len() {
                let _ = Self::ensure_page(
                    &mut self.page_to_slot,
                    &mut self.slot_to_page,
                    &mut self.next_evict,
                    pages,
                    &mut self.pc_v2s_vpage,
                    pg,
                    ram4,
                    dirty,
                );
            }
        }
        for &(pg, wi) in &new_traps {
            if pg < MAX_CODE_PAGES && pg * 4096 + 4096 <= ram.len() {
                let (slot, _) = Self::ensure_page(
                    &mut self.page_to_slot,
                    &mut self.slot_to_page,
                    &mut self.next_evict,
                    pages,
                    &mut self.pc_v2s_vpage,
                    pg,
                    ram4,
                    dirty,
                );
                pages[slot][wi] = 82;
            }
        }
        *traps_store = new_traps;
    }

    #[inline(always)]
    pub(crate) fn v2s_slot(pc: u64) -> usize {
        (((pc >> 12) ^ (pc >> 20)) as usize) & (PC_V2S_SLOTS - 1)
    }

    #[inline(always)]
    pub(crate) fn evict_v2s_pages(pc_v2s_vpage: &mut [u64; PC_V2S_SLOTS], evict: [(u32, u32); 2]) {
        for (base_vpn, pages) in evict {
            for k in 0..pages {
                let vpn = base_vpn.wrapping_add(k);
                let h = ((vpn ^ (vpn >> 8)) as usize) & (PC_V2S_SLOTS - 1);
                pc_v2s_vpage[h] = u64::MAX;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn evict_v2s(&mut self, evict: [(u32, u32); 2]) {
        Self::evict_v2s_pages(&mut self.pc_v2s_vpage, evict);
    }

    #[inline(always)]
    pub(crate) fn invalidate_v2s(&mut self) {
        self.pc_v2s_gen = 0;
    }

    #[inline(always)]
    pub(crate) fn ensure_allocated(&mut self) {
        if self.pages.is_none() {
            let boxed: Box<[[u64; 1024]; ICACHE_SLOTS]> = vec![[0u64; 1024]; ICACHE_SLOTS]
                .into_boxed_slice()
                .try_into()
                .unwrap();
            self.pages = Some(boxed);
        }
    }

    #[inline(always)]
    #[allow(clippy::type_complexity)]
    pub(crate) fn split_mut(
        &mut self,
    ) -> (
        &mut [u16; MAX_CODE_PAGES],
        &mut [u16; ICACHE_SLOTS],
        &mut usize,
        &mut [[u64; 1024]; ICACHE_SLOTS],
        &mut [u64; PC_V2S_SLOTS],
        &mut [u64; PC_V2S_SLOTS],
        &mut u64,
    ) {
        self.ensure_allocated();
        (
            &mut self.page_to_slot,
            &mut self.slot_to_page,
            &mut self.next_evict,
            self.pages.as_deref_mut().unwrap(),
            &mut self.pc_v2s_vpage,
            &mut self.pc_v2s_pp_slot,
            &mut self.pc_v2s_gen,
        )
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn fill_page(
        page_to_slot: &mut [u16; MAX_CODE_PAGES],
        slot_to_page: &mut [u16; ICACHE_SLOTS],
        next_evict: &mut usize,
        pages: &mut [[u64; 1024]; ICACHE_SLOTS],
        pc_v2s_vpage: &mut [u64; PC_V2S_SLOTS],
        pg: usize,
        ram4: &[[u8; 4]],
        dirty: &DirtyPages,
    ) -> usize {
        let existing = page_to_slot[pg];
        let slot = if existing != u16::MAX {
            existing as usize
        } else {
            let s = *next_evict;
            *next_evict = (s + 1) & (ICACHE_SLOTS - 1);
            let old = slot_to_page[s];
            if old != u16::MAX {
                let old_pg = old as usize;
                dirty.clear_code_clean(old_pg);
                dirty.bump_code_epoch();
                pc_v2s_vpage.fill(u64::MAX);
                page_to_slot[old_pg] = u16::MAX;
            }
            slot_to_page[s] = pg as u16;
            page_to_slot[pg] = s as u16;
            s
        };
        let src = &ram4[pg * 1024..pg * 1024 + 1024];
        let dst = &mut pages[slot];
        for (d, s) in dst.iter_mut().zip(src.iter()) {
            *d = decode_vr4300(u32::from_be_bytes(*s));
        }
        dirty.set_code_clean(pg);
        slot
    }

    /// Ensure physical 4 KiB page `pg` is decoded into a cache slot.
    /// Returns `(slot, refilled)`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ensure_page(
        page_to_slot: &mut [u16; MAX_CODE_PAGES],
        slot_to_page: &mut [u16; ICACHE_SLOTS],
        next_evict: &mut usize,
        pages: &mut [[u64; 1024]; ICACHE_SLOTS],
        pc_v2s_vpage: &mut [u64; PC_V2S_SLOTS],
        pg: usize,
        ram4: &[[u8; 4]],
        dirty: &DirtyPages,
    ) -> (usize, bool) {
        if dirty.is_code_clean(pg) {
            return (page_to_slot[pg] as usize, false);
        }
        let slot = Self::fill_page(
            page_to_slot,
            slot_to_page,
            next_evict,
            pages,
            pc_v2s_vpage,
            pg,
            ram4,
            dirty,
        );
        (slot, true)
    }

    /// Coherently mirror a 1- or 2-word store in `ram4` into an already-cached code page
    /// without invalidating or re-decoding the entire 4 KiB page.
    #[cold]
    #[inline(never)]
    pub(crate) fn sync_store(
        page_to_slot: &[u16; MAX_CODE_PAGES],
        pages: &mut [[u64; 1024]; ICACHE_SLOTS],
        byte_offset: usize,
        words: usize,
        ram4: &[[u8; 4]],
        wmask: usize,
    ) {
        let pg = byte_offset >> 12;
        if pg >= MAX_CODE_PAGES {
            return;
        }
        let slot = page_to_slot[pg];
        if slot == u16::MAX {
            return;
        }
        let wi = (byte_offset >> 2) & 1023;
        let w = (byte_offset >> 2) & wmask;
        let p = &mut pages[slot as usize];
        p[wi] = decode_vr4300(u32::from_be_bytes(ram4[w]));
        if words == 2 && wi + 1 < 1024 {
            p[wi + 1] = decode_vr4300(u32::from_be_bytes(ram4[(w + 1) & wmask]));
        }
    }

    /// Coherently mirror a 1- or 2-word store from `Machine::step()` without clearing
    /// `code_clean` for the whole 4 KiB page.
    #[cold]
    #[inline(never)]
    pub(crate) fn sync_step_store(&mut self, byte_offset: usize, words: usize, ram: &[u8]) {
        if let Some(pages) = self.pages.as_deref_mut() {
            let pg = byte_offset >> 12;
            if pg >= MAX_CODE_PAGES {
                return;
            }
            let slot = self.page_to_slot[pg];
            if slot == u16::MAX {
                return;
            }
            let wi = (byte_offset >> 2) & 1023;
            let a = byte_offset & !3;
            let p = &mut pages[slot as usize];
            if a + 4 <= ram.len() {
                p[wi] = decode_vr4300(u32::from_be_bytes(ram[a..a + 4].try_into().unwrap()));
            }
            if words == 2 && wi + 1 < 1024 && a + 8 <= ram.len() {
                p[wi + 1] = decode_vr4300(u32::from_be_bytes(ram[a + 4..a + 8].try_into().unwrap()));
            }
        }
    }
}

pub(super) trait RamImage {
    fn bytes(&self) -> usize;
    fn restore_into(&self, target: &mut [u8]);
    fn restore_masked(&self, target: &mut [u8], _mask: &[u64; MAX_DIRTY_WORDS], _word_count: usize) {
        self.restore_into(target);
    }
}

impl<T: AsRef<[u8]>> RamImage for T {
    fn bytes(&self) -> usize {
        self.as_ref().len()
    }
    fn restore_into(&self, target: &mut [u8]) {
        target.copy_from_slice(self.as_ref());
    }
}

const MAX_POOL_PAGES: usize = 1024; // Up to 4 MiB of warm recycled 4 KiB page buffers (8 MiB rings).
const MAX_DENSE_POOL: usize = 2;   // Up to 2 warm recycled contiguous RAM snapshot buffers.
const MAX_SPARSE_VEC_POOL: usize = 16; // Warm recycled flat `Vec<Option<Page>>` tables.

thread_local! {
    static PAGE_POOL: RefCell<Vec<Rc<[u8; PAGE]>>> = const { RefCell::new(Vec::new()) };
    static DENSE_POOL: RefCell<Vec<Rc<[u8]>>> = const { RefCell::new(Vec::new()) };
    static SPARSE_VEC_POOL: RefCell<Vec<Vec<Option<Page>>>> = const { RefCell::new(Vec::new()) };
}

/// Pooled flat `Vec<Option<Page>>` snapshot table: eliminates per-snapshot heap allocation
/// of the 4/8 KiB page-pointer array and recycles uniquely-owned `Page` buffers into
/// `PAGE_POOL` in a single thread-local borrow on drop.
pub struct SparsePages(core::mem::ManuallyDrop<Vec<Option<Page>>>);

impl SparsePages {
    #[inline(never)]
    fn alloc_vec(cap: usize) -> Vec<Option<Page>> {
        SPARSE_VEC_POOL
            .try_with(|pool| {
                let mut p = pool.borrow_mut();
                if let Some(pos) = p.iter().position(|v| v.capacity() >= cap) {
                    Some(p.swap_remove(pos))
                } else {
                    p.pop()
                }
            })
            .ok()
            .flatten()
            .map(|mut v| {
                v.clear();
                if v.capacity() < cap {
                    v.reserve(cap - v.len());
                }
                v
            })
            .unwrap_or_else(|| Vec::with_capacity(cap))
    }

    #[inline(always)]
    fn from_vec(v: Vec<Option<Page>>) -> Self {
        Self(core::mem::ManuallyDrop::new(v))
    }
}

impl Drop for SparsePages {
    #[inline(never)]
    fn drop(&mut self) {
        // SAFETY: `drop` runs exactly once and `self.0` is never read again.
        let mut vec = unsafe { core::mem::ManuallyDrop::take(&mut self.0) };
        let _ = PAGE_POOL.try_with(|pool| {
            if let Ok(mut p) = pool.try_borrow_mut() {
                for slot in vec.drain(..) {
                    if let Some(mut page) = slot {
                        // SAFETY: we prevent `Page::drop` via `forget` and recycle its inner `Rc`.
                        let prc = unsafe { core::mem::ManuallyDrop::take(&mut page.0) };
                        core::mem::forget(page);
                        if Rc::strong_count(&prc) == 1
                            && Rc::weak_count(&prc) == 0
                            && p.len() < MAX_POOL_PAGES
                        {
                            p.push(prc);
                        }
                    }
                }
            } else {
                vec.clear();
            }
        });
        vec.clear();
        let _ = SPARSE_VEC_POOL.try_with(|pool| {
            if let Ok(mut p) = pool.try_borrow_mut() {
                if p.len() < MAX_SPARSE_VEC_POOL {
                    p.push(vec);
                }
            }
        });
    }
}

impl core::ops::Deref for SparsePages {
    type Target = [Option<Page>];
    #[inline(always)]
    fn deref(&self) -> &[Option<Page>] {
        &self.0
    }
}

/// Reference-counted 4 KiB snapshot page that recycles its buffer into a bounded
/// thread-local pool when its last owner drops, eliminating per-page malloc/free churn
/// during rollback ring saves. Uses `ManuallyDrop` so `Option<Page>` keeps the 4-byte
/// `NonNull` niche of `Rc`.
pub struct Page(core::mem::ManuallyDrop<Rc<[u8; PAGE]>>);

impl Clone for Page {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self(core::mem::ManuallyDrop::new(Rc::clone(&self.0)))
    }
}

impl Drop for Page {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `drop` runs exactly once and `self.0` is never read again.
        let rc = unsafe { core::mem::ManuallyDrop::take(&mut self.0) };
        if Rc::strong_count(&rc) == 1 && Rc::weak_count(&rc) == 0 {
            let _ = PAGE_POOL.try_with(|pool| {
                if let Ok(mut p) = pool.try_borrow_mut() {
                    if p.len() < MAX_POOL_PAGES {
                        p.push(rc);
                    }
                }
            });
        }
    }
}

impl core::ops::Deref for Page {
    type Target = [u8; PAGE];
    #[inline(always)]
    fn deref(&self) -> &[u8; PAGE] {
        &self.0
    }
}

impl AsRef<[u8; PAGE]> for Page {
    #[inline(always)]
    fn as_ref(&self) -> &[u8; PAGE] {
        &self.0
    }
}

/// Inline 128-byte Wasm SIMD128 copy for 64-byte-aligned slices `<= 4 KiB` (eliminates
/// per-page V8 out-of-line `memory.copy` calls while keeping `memory.fill` `DC ZVA` for zeros
/// and `memcpy` for multi-MiB `DenseRam` transfers).
#[inline(never)]
fn copy_page_aligned64(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    debug_assert_eq!(dst.len() & 63, 0);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::{v128, v128_load, v128_store};
        let mut d = dst.as_mut_ptr();
        let mut s = src.as_ptr();
        let mut rem = dst.len();
        while rem >= 128 {
            let v0 = v128_load(s as *const v128);
            let v1 = v128_load(s.add(16) as *const v128);
            let v2 = v128_load(s.add(32) as *const v128);
            let v3 = v128_load(s.add(48) as *const v128);
            let v4 = v128_load(s.add(64) as *const v128);
            let v5 = v128_load(s.add(80) as *const v128);
            let v6 = v128_load(s.add(96) as *const v128);
            let v7 = v128_load(s.add(112) as *const v128);
            v128_store(d as *mut v128, v0);
            v128_store(d.add(16) as *mut v128, v1);
            v128_store(d.add(32) as *mut v128, v2);
            v128_store(d.add(48) as *mut v128, v3);
            v128_store(d.add(64) as *mut v128, v4);
            v128_store(d.add(80) as *mut v128, v5);
            v128_store(d.add(96) as *mut v128, v6);
            v128_store(d.add(112) as *mut v128, v7);
            // Prevent LLVM LoopIdiomRecognize from folding back into Wasm `memory.copy`.
            core::hint::black_box(());
            s = s.add(128);
            d = d.add(128);
            rem -= 128;
        }
        if rem >= 64 {
            let v0 = v128_load(s as *const v128);
            let v1 = v128_load(s.add(16) as *const v128);
            let v2 = v128_load(s.add(32) as *const v128);
            let v3 = v128_load(s.add(48) as *const v128);
            v128_store(d as *mut v128, v0);
            v128_store(d.add(16) as *mut v128, v1);
            v128_store(d.add(32) as *mut v128, v2);
            v128_store(d.add(48) as *mut v128, v3);
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    dst.copy_from_slice(src);
}

/// Clone a contiguous slice of clean `Option<Page>` slots into uninitialized `dst`.
/// Uses Wasm SIMD128 `v128_any_true` to fast-copy 8 consecutive `None` slots (32 bytes
/// of zeroed null-pointer niches) in two vector stores without branching per slot.
#[inline(never)]
unsafe fn clone_clean_slots(dst: *mut Option<Page>, src: &[Option<Page>]) {
    let mut i = 0usize;
    let len = src.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::{
            i8x16_splat, v128, v128_any_true, v128_load, v128_or, v128_store,
        };
        const {
            assert!(core::mem::size_of::<Option<Page>>() == 4);
        }
        let sp = src.as_ptr().cast::<u8>();
        let dp = dst.cast::<u8>();
        let zero = i8x16_splat(0);
        while i + 8 <= len {
            let v0 = v128_load(sp.add(i * 4) as *const v128);
            let v1 = v128_load(sp.add(i * 4 + 16) as *const v128);
            if !v128_any_true(v128_or(v0, v1)) {
                v128_store(dp.add(i * 4) as *mut v128, zero);
                v128_store(dp.add(i * 4 + 16) as *mut v128, zero);
                i += 8;
                continue;
            }
            for k in 0..8 {
                dst.add(i + k).write(src.get_unchecked(i + k).clone());
            }
            i += 8;
        }
    }
    while i < len {
        dst.add(i).write(src.get_unchecked(i).clone());
        i += 1;
    }
}

impl Page {
    #[inline]
    fn copy_from_pool(src: &[u8; PAGE], pool: &mut Vec<Rc<[u8; PAGE]>>) -> Self {
        if let Some(mut rc) = pool.pop() {
            if let Some(dst) = Rc::get_mut(&mut rc) {
                copy_page_aligned64(dst, src);
                return Self(core::mem::ManuallyDrop::new(rc));
            }
        }
        Self(core::mem::ManuallyDrop::new(Rc::new(*src)))
    }

    /// Zero-redundant-read SIMD capture for `prev == None` dirty pages:
    /// scans 64-byte SIMD chunks until the first non-zero chunk `i`.
    /// - If all 4 KiB are zero, returns `None` with zero writes and zero pool churn.
    /// - Otherwise `src[0..i]` is proven all-zero, so fills `dst[0..i]` with 0 via `memory.fill`
    ///   and inline SIMD128-copies only `src[i..PAGE]`.
    #[inline]
    fn copy_if_nonzero(src: &[u8; PAGE], pool: &mut Vec<Rc<[u8; PAGE]>>) -> Option<Self> {
        let first_nz = first_nonzero_chunk64_from(src, 0);
        if first_nz == PAGE {
            return None;
        }
        if let Some(mut rc) = pool.pop() {
            if let Some(dst) = Rc::get_mut(&mut rc) {
                if first_nz > 0 {
                    dst[..first_nz].fill(0);
                }
                copy_page_aligned64(&mut dst[first_nz..], &src[first_nz..]);
                return Some(Self(core::mem::ManuallyDrop::new(rc)));
            }
        }
        Some(Self(core::mem::ManuallyDrop::new(Rc::new(*src))))
    }

    #[cfg(test)]
    fn ptr_eq(a: &Self, b: &Self) -> bool {
        Rc::ptr_eq(&a.0, &b.0)
    }
}

/// Reference-counted contiguous RAM snapshot buffer recycled into a bounded thread-local pool.
pub struct DenseRam(core::mem::ManuallyDrop<Rc<[u8]>>);

impl Clone for DenseRam {
    #[inline(always)]
    fn clone(&self) -> Self {
        Self(core::mem::ManuallyDrop::new(Rc::clone(&self.0)))
    }
}

impl Drop for DenseRam {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `drop` runs exactly once and `self.0` is never read again.
        let rc = unsafe { core::mem::ManuallyDrop::take(&mut self.0) };
        if Rc::strong_count(&rc) == 1 && Rc::weak_count(&rc) == 0 {
            let _ = DENSE_POOL.try_with(|pool| {
                if let Ok(mut p) = pool.try_borrow_mut() {
                    if p.len() < MAX_DENSE_POOL {
                        p.push(rc);
                    }
                }
            });
        }
    }
}

impl core::ops::Deref for DenseRam {
    type Target = [u8];
    #[inline(always)]
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl DenseRam {
    #[inline]
    fn copy_from(ram: &[u8]) -> Self {
        let recycled = DENSE_POOL
            .try_with(|pool| {
                let mut p = pool.borrow_mut();
                if let Some(pos) = p.iter().position(|b| b.len() == ram.len()) {
                    Some(p.swap_remove(pos))
                } else {
                    None
                }
            })
            .ok()
            .flatten();
        if let Some(mut rc) = recycled {
            if let Some(dst) = Rc::get_mut(&mut rc) {
                dst.copy_from_slice(ram);
                return Self(core::mem::ManuallyDrop::new(rc));
            }
        }
        Self(core::mem::ManuallyDrop::new(Rc::from(ram)))
    }
}

pub enum Pages {
    Sparse(SparsePages),
    Dense(DenseRam),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PageDiff {
    Same,
    ChangedNonBlank,
    /// Differed in a chunk where `current[diff_at..]` had all-zero bytes; caller checks
    /// whether the full page is blank without re-reading the proven-zero chunk when `diff_at == 0`.
    ChangedMaybeBlank(usize),
}

/// Check whether `page[start..PAGE]` is all zero (64-byte aligned `start`).
#[inline(always)]
fn blank_from(page: &[u8; PAGE], start: usize) -> bool {
    first_nonzero_chunk64_from(page, start) == PAGE
}

// Compare 64B prefix (fast early exit on changed pages) then 128B/iter SIMD blocks.
// A single different bit prevents sharing. Also classifies non-blank diffs on the exit path
// to avoid re-scanning `blank()`.
#[inline(never)]
fn compare_page(old: &[u8; PAGE], current: &[u8; PAGE]) -> PageDiff {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let lp = old.as_ptr();
        let rp = current.as_ptr();
        unsafe {
            // Fast 64-byte early exit (most dirty pages differ in first cache line).
            let r0 = v128_load(rp.cast::<v128>());
            let r1 = v128_load(rp.add(16).cast::<v128>());
            let r2 = v128_load(rp.add(32).cast::<v128>());
            let r3 = v128_load(rp.add(48).cast::<v128>());
            let d0 = v128_xor(v128_load(lp.cast::<v128>()), r0);
            let d1 = v128_xor(v128_load(lp.add(16).cast::<v128>()), r1);
            let d2 = v128_xor(v128_load(lp.add(32).cast::<v128>()), r2);
            let d3 = v128_xor(v128_load(lp.add(48).cast::<v128>()), r3);
            if v128_any_true(v128_or(v128_or(d0, d1), v128_or(d2, d3))) {
                return if v128_any_true(v128_or(v128_or(r0, r1), v128_or(r2, r3))) {
                    PageDiff::ChangedNonBlank
                } else {
                    PageDiff::ChangedMaybeBlank(64)
                };
            }
            // Scan remaining 3968 bytes (64..4096 = 31 * 128 + 64) at 128 bytes/iter.
            let mut i = 64usize;
            while i < PAGE - 64 {
                let r0 = v128_load(rp.add(i).cast::<v128>());
                let r1 = v128_load(rp.add(i + 16).cast::<v128>());
                let r2 = v128_load(rp.add(i + 32).cast::<v128>());
                let r3 = v128_load(rp.add(i + 48).cast::<v128>());
                let r4 = v128_load(rp.add(i + 64).cast::<v128>());
                let r5 = v128_load(rp.add(i + 80).cast::<v128>());
                let r6 = v128_load(rp.add(i + 96).cast::<v128>());
                let r7 = v128_load(rp.add(i + 112).cast::<v128>());
                let d_lo = v128_or(
                    v128_or(
                        v128_xor(v128_load(lp.add(i).cast::<v128>()), r0),
                        v128_xor(v128_load(lp.add(i + 16).cast::<v128>()), r1),
                    ),
                    v128_or(
                        v128_xor(v128_load(lp.add(i + 32).cast::<v128>()), r2),
                        v128_xor(v128_load(lp.add(i + 48).cast::<v128>()), r3),
                    ),
                );
                let d_hi = v128_or(
                    v128_or(
                        v128_xor(v128_load(lp.add(i + 64).cast::<v128>()), r4),
                        v128_xor(v128_load(lp.add(i + 80).cast::<v128>()), r5),
                    ),
                    v128_or(
                        v128_xor(v128_load(lp.add(i + 96).cast::<v128>()), r6),
                        v128_xor(v128_load(lp.add(i + 112).cast::<v128>()), r7),
                    ),
                );
                if v128_any_true(v128_or(d_lo, d_hi)) {
                    let r_lo = v128_or(v128_or(r0, r1), v128_or(r2, r3));
                    let r_hi = v128_or(v128_or(r4, r5), v128_or(r6, r7));
                    return if v128_any_true(v128_or(r_lo, r_hi)) {
                        PageDiff::ChangedNonBlank
                    } else {
                        PageDiff::ChangedMaybeBlank(0)
                    };
                }
                i += 128;
            }
            let e0 = v128_load(rp.add(PAGE - 64).cast::<v128>());
            let e1 = v128_load(rp.add(PAGE - 48).cast::<v128>());
            let e2 = v128_load(rp.add(PAGE - 32).cast::<v128>());
            let e3 = v128_load(rp.add(PAGE - 16).cast::<v128>());
            let ed = v128_or(
                v128_or(
                    v128_xor(v128_load(lp.add(PAGE - 64).cast::<v128>()), e0),
                    v128_xor(v128_load(lp.add(PAGE - 48).cast::<v128>()), e1),
                ),
                v128_or(
                    v128_xor(v128_load(lp.add(PAGE - 32).cast::<v128>()), e2),
                    v128_xor(v128_load(lp.add(PAGE - 16).cast::<v128>()), e3),
                ),
            );
            if v128_any_true(ed) {
                return if v128_any_true(v128_or(v128_or(e0, e1), v128_or(e2, e3))) {
                    PageDiff::ChangedNonBlank
                } else {
                    PageDiff::ChangedMaybeBlank(0)
                };
            }
        }
        PageDiff::Same
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (a, _) = old.as_chunks::<64>();
        let (b, _) = current.as_chunks::<64>();
        for (bi, (a, b)) in a.iter().zip(b).enumerate() {
            let (x, _) = a.as_chunks::<8>();
            let (y, _) = b.as_chunks::<8>();
            let r0 = u64::from_ne_bytes(y[0]);
            let r1 = u64::from_ne_bytes(y[1]);
            let r2 = u64::from_ne_bytes(y[2]);
            let r3 = u64::from_ne_bytes(y[3]);
            let r4 = u64::from_ne_bytes(y[4]);
            let r5 = u64::from_ne_bytes(y[5]);
            let r6 = u64::from_ne_bytes(y[6]);
            let r7 = u64::from_ne_bytes(y[7]);
            let d = (u64::from_ne_bytes(x[0]) ^ r0)
                | (u64::from_ne_bytes(x[1]) ^ r1)
                | (u64::from_ne_bytes(x[2]) ^ r2)
                | (u64::from_ne_bytes(x[3]) ^ r3)
                | (u64::from_ne_bytes(x[4]) ^ r4)
                | (u64::from_ne_bytes(x[5]) ^ r5)
                | (u64::from_ne_bytes(x[6]) ^ r6)
                | (u64::from_ne_bytes(x[7]) ^ r7);
            if d != 0 {
                return if (r0 | r1 | r2 | r3 | r4 | r5 | r6 | r7) != 0 {
                    PageDiff::ChangedNonBlank
                } else {
                    PageDiff::ChangedMaybeBlank(if bi == 0 { 64 } else { 0 })
                };
            }
        }
        PageDiff::Same
    }
}

#[cfg(test)]
fn same(left: &[u8; PAGE], right: &[u8; PAGE]) -> bool {
    compare_page(left, right) == PageDiff::Same
}

impl Pages {
    fn capture_scan(ram: &[u8], previous: Option<&Self>) -> Self {
        let (pages, tail) = ram.as_chunks::<PAGE>();
        assert!(tail.is_empty());
        let prev_sparse = match previous {
            Some(Pages::Sparse(v)) => Some(&**v),
            _ => None,
        };
        let mut out = SparsePages::alloc_vec(pages.len());
        PAGE_POOL.with(|pool_cell| {
            let mut pool = pool_cell.borrow_mut();
            for (i, current) in pages.iter().enumerate() {
                if let Some(Some(old)) = prev_sparse.and_then(|p| p.get(i)) {
                    match compare_page(old, current) {
                        PageDiff::Same => {
                            out.push(Some(old.clone()));
                            continue;
                        }
                        PageDiff::ChangedNonBlank => {
                            out.push(Some(Page::copy_from_pool(current, &mut pool)));
                            continue;
                        }
                        PageDiff::ChangedMaybeBlank(skip_zero) => {
                            if skip_zero > 0 {
                                if blank_from(current, skip_zero) {
                                    out.push(None);
                                } else {
                                    out.push(Some(Page::copy_from_pool(current, &mut pool)));
                                }
                                continue;
                            }
                        }
                    }
                }
                out.push(Page::copy_if_nonzero(current, &mut pool));
            }
        });
        Pages::Sparse(SparsePages::from_vec(out))
    }

    // @ref LLP 0006#d2 [implements] — compare bytes, never checksums
    fn capture(ram: &[u8], previous: Option<&PageSnapshot>, dirty: &DirtyPages) -> (Self, u64) {
        let (pages, tail) = ram.as_chunks::<PAGE>();
        assert!(tail.is_empty());
        let page_count = pages.len();
        let next_epoch = alloc_epoch();

        if let Some(prev) = previous {
            if prev.epoch != 0
                && prev.epoch == dirty.epoch.get()
                && prev.state.ram.bytes() == ram.len()
                && dirty.word_count * 64 >= page_count
            {
                let mut words = [0u64; MAX_DIRTY_WORDS];
                let word_count = dirty.word_count;
                let mut dirty_count = 0usize;
                for i in 0..word_count {
                    let w = dirty.words[i].get();
                    if w != 0 {
                        dirty.words[i].set(0);
                        dirty.digest_dirty[i].set(dirty.digest_dirty[i].get() | w);
                        dirty.gpu_written[i].set(dirty.gpu_written[i].get() | w);
                    }
                    let sd = dirty.snap_dirty[i].get();
                    if sd != 0 {
                        dirty.snap_dirty[i].set(0);
                    }
                    let bits = w | sd;
                    words[i] = bits;
                    dirty_count += bits.count_ones() as usize;
                }
                dirty.epoch.set(next_epoch);
                dirty.history.borrow_mut().record(prev.epoch, next_epoch, &words);
                dirty.bump_safe_store_gen();

                // Under heavy RAM churn (>= 62.5% from Sparse, or >= 25% hysteresis when
                // already Dense to prevent Dense <-> capture_scan ping-pong), a single
                // contiguous pooled allocation beats per-page compare+copy throughput while
                // staying compatible with PageSnapshot and sliced digests.
                let prev_is_dense = matches!(prev.state.ram, Pages::Dense(_));
                if (prev_is_dense && dirty_count * 4 >= page_count)
                    || (!prev_is_dense && dirty_count * 8 >= page_count * 5)
                {
                    return (Pages::Dense(DenseRam::copy_from(ram)), next_epoch);
                }

                if let Pages::Sparse(prev_pages) = &prev.state.ram {
                    let prev_slice: &[Option<Page>] = prev_pages;
                    let mut out = SparsePages::alloc_vec(prev_slice.len());
                    if dirty_count == 0 {
                        unsafe {
                            clone_clean_slots(out.as_mut_ptr(), prev_slice);
                            out.set_len(prev_slice.len());
                        }
                        return (Pages::Sparse(SparsePages::from_vec(out)), next_epoch);
                    }
                    // Write directly into pre-reserved `out` spare capacity in a single sequential
                    // pass: zero `Vec::reserve`/`push` capacity checks, zero wasted `Rc::clone` +
                    // `Page::drop` refcount round-trips on mutated dirty pages.
                    debug_assert!(out.capacity() >= page_count);
                    struct OutGuard<'a> {
                        vec: &'a mut Vec<Option<Page>>,
                        written: usize,
                    }
                    impl Drop for OutGuard<'_> {
                        fn drop(&mut self) {
                            unsafe { self.vec.set_len(self.written) };
                        }
                    }
                    let mut guard = OutGuard {
                        vec: &mut out,
                        written: 0,
                    };
                    let dst = guard.vec.as_mut_ptr();
                    PAGE_POOL.with(|pool_cell| {
                        let mut pool = pool_cell.borrow_mut();
                        for (w, &raw_bits) in words[..word_count].iter().enumerate() {
                            let base = w * 64;
                            if base >= page_count {
                                break;
                            }
                            let end = (base + 64).min(page_count);
                            if raw_bits == 0 {
                                unsafe { clone_clean_slots(dst.add(base), &prev_slice[base..end]) };
                                guard.written = end;
                                continue;
                            }
                            let mut cursor = base;
                            let mut bits = raw_bits;
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let idx = base + b;
                                if idx >= end {
                                    break;
                                }
                                if cursor < idx {
                                    unsafe {
                                        clone_clean_slots(dst.add(cursor), &prev_slice[cursor..idx]);
                                    }
                                    guard.written = idx;
                                }
                                let current = &pages[idx];
                                let next_slot = match &prev_slice[idx] {
                                    Some(old) => match compare_page(old, current) {
                                        PageDiff::Same => Some(old.clone()),
                                        PageDiff::ChangedNonBlank => {
                                            Some(Page::copy_from_pool(current, &mut pool))
                                        }
                                        PageDiff::ChangedMaybeBlank(skip_zero) => {
                                            if blank_from(current, skip_zero) {
                                                None
                                            } else {
                                                Some(Page::copy_from_pool(current, &mut pool))
                                            }
                                        }
                                    },
                                    None => Page::copy_if_nonzero(current, &mut pool),
                                };
                                unsafe { dst.add(idx).write(next_slot) };
                                cursor = idx + 1;
                                guard.written = cursor;
                            }
                            if cursor < end {
                                unsafe {
                                    clone_clean_slots(dst.add(cursor), &prev_slice[cursor..end]);
                                }
                                guard.written = end;
                            }
                        }
                    });
                    drop(guard);
                    return (Pages::Sparse(SparsePages::from_vec(out)), next_epoch);
                }

                // Transitioning back from Dense to low-churn Sparse.
                return (Self::capture_scan(ram, None), next_epoch);
            }
        }

        let captured = Self::capture_scan(ram, previous.map(|s| &s.state.ram));
        dirty.sync_to(next_epoch, page_count);
        (captured, next_epoch)
    }
}

impl RamImage for Pages {
    fn bytes(&self) -> usize {
        match self {
            Pages::Sparse(v) => v.len() * PAGE,
            Pages::Dense(raw) => raw.len(),
        }
    }
    fn restore_into(&self, target: &mut [u8]) {
        match self {
            Pages::Sparse(v) => {
                let mut i = 0usize;
                let n = v.len().min(target.len() / PAGE);
                while i < n {
                    if let Some(data) = &v[i] {
                        let off = i * PAGE;
                        copy_page_aligned64(&mut target[off..off + PAGE], data.as_ref());
                        i += 1;
                    } else {
                        let start = i;
                        i += 1;
                        while i < n && v[i].is_none() {
                            i += 1;
                        }
                        target[start * PAGE..i * PAGE].fill(0);
                    }
                }
            }
            Pages::Dense(raw) => target.copy_from_slice(raw),
        }
    }
    fn restore_masked(&self, target: &mut [u8], mask: &[u64; MAX_DIRTY_WORDS], word_count: usize) {
        let page_count = target.len() / PAGE;
        match self {
            Pages::Sparse(v) => {
                let mut zero_run_start: Option<usize> = None;
                let mut zero_run_end = 0usize;
                for (w, &raw_bits) in mask[..word_count].iter().enumerate() {
                    let mut bits = raw_bits;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = w * 64 + b;
                        if idx >= page_count {
                            break;
                        }
                        match &v[idx] {
                            Some(data) => {
                                if let Some(zs) = zero_run_start.take() {
                                    target[zs * PAGE..zero_run_end * PAGE].fill(0);
                                }
                                let off = idx * PAGE;
                                copy_page_aligned64(&mut target[off..off + PAGE], data.as_ref());
                            }
                            None => match zero_run_start {
                                Some(_) if idx == zero_run_end => {
                                    zero_run_end = idx + 1;
                                }
                                Some(zs) => {
                                    target[zs * PAGE..zero_run_end * PAGE].fill(0);
                                    zero_run_start = Some(idx);
                                    zero_run_end = idx + 1;
                                }
                                None => {
                                    zero_run_start = Some(idx);
                                    zero_run_end = idx + 1;
                                }
                            },
                        }
                    }
                }
                if let Some(zs) = zero_run_start {
                    target[zs * PAGE..zero_run_end * PAGE].fill(0);
                }
            }
            Pages::Dense(raw) => {
                // Coalesce contiguous runs of dirty pages (even across 64-bit word boundaries)
                // into single bulk `copy_from_slice` transfers.
                let mut run_start: Option<usize> = None;
                let mut run_end = 0usize;
                for (w, &raw_bits) in mask[..word_count].iter().enumerate() {
                    let base = w * 64;
                    if base >= page_count {
                        break;
                    }
                    if raw_bits == 0 {
                        if let Some(rs) = run_start.take() {
                            target[rs * PAGE..run_end * PAGE]
                                .copy_from_slice(&raw[rs * PAGE..run_end * PAGE]);
                        }
                        continue;
                    }
                    if raw_bits == u64::MAX {
                        let end = (base + 64).min(page_count);
                        match run_start {
                            Some(_) if base == run_end => run_end = end,
                            Some(rs) => {
                                target[rs * PAGE..run_end * PAGE]
                                    .copy_from_slice(&raw[rs * PAGE..run_end * PAGE]);
                                run_start = Some(base);
                                run_end = end;
                            }
                            None => {
                                run_start = Some(base);
                                run_end = end;
                            }
                        }
                        continue;
                    }
                    let mut bits = raw_bits;
                    while bits != 0 {
                        let lo = bits.trailing_zeros() as usize;
                        let shifted = bits >> lo;
                        let len = (!shifted).trailing_zeros() as usize;
                        let s = base + lo;
                        if s >= page_count {
                            break;
                        }
                        let e = (s + len).min(page_count);
                        match run_start {
                            Some(_) if s == run_end => run_end = e,
                            Some(rs) => {
                                target[rs * PAGE..run_end * PAGE]
                                    .copy_from_slice(&raw[rs * PAGE..run_end * PAGE]);
                                run_start = Some(s);
                                run_end = e;
                            }
                            None => {
                                run_start = Some(s);
                                run_end = e;
                            }
                        }
                        bits &= !(((1u64.checked_shl(len as u32).map_or(0, |v| v)).wrapping_sub(1)) << lo);
                    }
                }
                if let Some(rs) = run_start {
                    target[rs * PAGE..run_end * PAGE]
                        .copy_from_slice(&raw[rs * PAGE..run_end * PAGE]);
                }
            }
        }
    }
}

pub struct PageSnapshot {
    state: Snapshot<Pages>,
    epoch: u64,
}

enum DigestSource {
    Sparse(std::vec::IntoIter<Option<Page>>),
    Dense { raw: DenseRam, offset: usize },
}

/// Immutable picture of RAM at the checkpoint. The original save can leave
/// the rewind ring while the verifier continues independently.
pub struct PageDigest {
    hash: u64,
    source: DigestSource,
}

impl PageSnapshot {
    pub fn begin_digest(&self) -> PageDigest {
        let source = match &self.state.ram {
            Pages::Sparse(v) => DigestSource::Sparse(v.to_vec().into_iter()),
            Pages::Dense(raw) => DigestSource::Dense {
                raw: raw.clone(),
                offset: 0,
            },
        };
        PageDigest {
            hash: self.state.digest_header(),
            source,
        }
    }
}

impl PageDigest {
    /// Hash at most this many 4 KiB pages in address order. Never expose
    /// an intermediate value as a valid full-machine digest.
    pub fn advance(&mut self, limit: usize) -> Option<u64> {
        match &mut self.source {
            DigestSource::Sparse(pages) => {
                for page in pages.by_ref().take(limit) {
                    self.hash = match page {
                        Some(bytes) => super::fnv(self.hash, bytes.as_ref()),
                        None => self
                            .hash
                            .wrapping_mul(super::memory_digest::ZERO_MULTIPLIER),
                    };
                }
                pages.as_slice().is_empty().then_some(self.hash)
            }
            DigestSource::Dense { raw, offset } => {
                let mut remaining = limit;
                while remaining > 0 && *offset < raw.len() {
                    let slice: &[u8; PAGE] = raw[*offset..*offset + PAGE].try_into().unwrap();
                    self.hash = if blank(slice) {
                        self.hash
                            .wrapping_mul(super::memory_digest::ZERO_MULTIPLIER)
                    } else {
                        super::fnv(self.hash, slice)
                    };
                    *offset += PAGE;
                    remaining -= 1;
                }
                (*offset >= raw.len()).then_some(self.hash)
            }
        }
    }
}

impl Machine {
    /// Pass a recent save to reuse equal pages. The caller may free it immediately.
    pub fn save_pages(&self, previous: Option<&PageSnapshot>) -> PageSnapshot {
        let (pages, epoch) = Pages::capture(&self.ram, previous, &self.dirty);
        PageSnapshot {
            state: self.snapshot_with(pages),
            epoch,
        }
    }
    // @ref LLP 0006#d6 — restore only pages dirtied since target epoch when history connects
    pub fn restore_pages(&mut self, save: &PageSnapshot) -> Result<(), RestoreError> {
        let page_count = self.ram.len() / PAGE;
        if let Some(mask) = self.dirty.delta_since(save.epoch, page_count) {
            self.apply_snapshot_inner(&save.state, Some((save.epoch, &mask)), true)?;
        } else {
            self.apply_snapshot_inner(&save.state, None, true)?;
            self.dirty.sync_to(save.epoch, page_count);
        }
        Ok(())
    }
}

#[test]
fn sync_hash_matches_scratch_across_writes_captures_and_invalidations() {
    let mut ram = vec![0u8; PAGE * 16];
    let dirty = DirtyPages::new(ram.len());
    let header = 0x1234_5678_9abc_def0u64;
    assert_eq!(
        dirty.sync_hash(header, &ram),
        crate::memory_digest::sync_hash_scratch(header, &ram)
    );
    // Simulate CPU writes on pages 0, 5, 15 via mark_byte_if_not_code
    ram[17] = 0x42;
    dirty.mark_byte_if_not_code(17);
    ram[5 * PAGE + 100] = 0x99;
    dirty.mark_byte_if_not_code(5 * PAGE + 100);
    ram[15 * PAGE + 4095] = 0xef;
    dirty.mark_byte_if_not_code(15 * PAGE + 4095);
    assert_eq!(
        dirty.sync_hash(header, &ram),
        crate::memory_digest::sync_hash_scratch(header, &ram)
    );
    // Simulate save_pages clearing dirty.words between sync_hash calls
    let mut dummy_snap_ram = ram.clone();
    let (_p0, ep0) = Pages::capture(&dummy_snap_ram, None, &dirty);
    let _ = ep0;
    // Write after sync_to and capture again before sync_hash
    ram[3 * PAGE + 8] = 0x77;
    dirty.mark_byte_if_not_code(3 * PAGE + 8);
    dirty.sync_to(99, 16);
    ram[9 * PAGE + 4] = 0x55;
    dirty.mark_range(9 * PAGE, 64);
    assert_eq!(
        dirty.sync_hash(header, &ram),
        crate::memory_digest::sync_hash_scratch(header, &ram)
    );
    // Simulate snapshot restore overwriting RAM without per-page marks
    dummy_snap_ram[7 * PAGE + 22] = 0xaa;
    ram.copy_from_slice(&dummy_snap_ram);
    dirty.invalidate();
    assert_eq!(
        dirty.sync_hash(header, &ram),
        crate::memory_digest::sync_hash_scratch(header, &ram)
    );
    // Repeated sync_hash without new writes must leave words & digest_dirty clear,
    // while preserving snap_dirty for incremental PageSnapshot::capture.
    let (p_base, ep_base) = Pages::capture(&ram, None, &dirty);
    let m = Machine::new(&[], 0);
    let snap_base = PageSnapshot {
        state: m.snapshot_with(p_base),
        epoch: ep_base,
    };
    ram[2 * PAGE + 11] = 0xbe;
    dirty.mark_byte_if_not_code(2 * PAGE + 11);
    assert_eq!(
        dirty.sync_hash(header, &ram),
        crate::memory_digest::sync_hash_scratch(header, &ram)
    );
    assert_eq!(dirty.words[0].get(), 0);
    assert_eq!(dirty.digest_dirty[0].get(), 0);
    assert_ne!(dirty.snap_dirty[0].get() & (1u64 << 2), 0);
    // Second sync_hash without writes still matches scratch.
    assert_eq!(
        dirty.sync_hash(header, &ram),
        crate::memory_digest::sync_hash_scratch(header, &ram)
    );
    // Incremental capture after sync_hash must still observe page 2 via snap_dirty!
    let (p_inc, _ep_inc) = Pages::capture(&ram, Some(&snap_base), &dirty);
    let mut restored = vec![0u8; ram.len()];
    p_inc.restore_into(&mut restored);
    assert_eq!(restored, ram);
    assert_eq!(dirty.snap_dirty[0].get(), 0);
}

#[test]
fn shared_pages_outlive_the_parent_and_recover_writes_and_clears() {
    let mut ram = vec![0; PAGE * 64];
    for (i, b) in ram.iter_mut().enumerate() {
        *b = i.wrapping_mul(73) as u8;
    }
    let first = Pages::capture_scan(&ram, None);
    let mut copies = Vec::new();
    let mut seed = 42u64;
    for j in 0..128 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let page = (seed >> 32) as usize % 64;
        let offset = page * PAGE;
        if j % 3 == 0 {
            ram[offset..offset + PAGE].fill(0);
        } else {
            ram[offset + (seed as usize % PAGE)] ^= 0x40;
        }
        let prev = copies.last().map(|(p, _)| p).unwrap_or(&first);
        let next = Pages::capture_scan(&ram, Some(prev));
        if let (Pages::Sparse(next_v), Pages::Sparse(prev_v)) = (&next, prev) {
            for (i, (a, b)) in next_v.iter().zip(prev_v.iter()).enumerate() {
                if let (Some(a), Some(b)) = (a, b) {
                    assert_eq!(Page::ptr_eq(a, b), i != page);
                }
                if i == page && j % 3 == 0 {
                    assert!(a.is_none());
                }
            }
        } else {
            panic!("expected sparse pages");
        }
        copies.push((next, ram.clone()));
        if copies.len() > 12 {
            copies.remove(0);
        }
    }
    drop(first);
    for (save, expected) in copies.into_iter().rev() {
        ram.fill(0xbd);
        save.restore_into(&mut ram);
        assert_eq!(ram, expected);
    }
}

#[test]
fn any_changed_byte_forces_a_new_page() {
    let original = [0xa5; PAGE];
    let mut next = original;
    assert!(same(&original, &next));
    for offset in 0..PAGE {
        next[offset] ^= 1 << (offset % 8);
        assert!(!same(&original, &next));
        next[offset] = original[offset];
    }
}

#[test]
fn digest_survives_snapshot_eviction_and_machine_changes() {
    let mut machine = Machine::new(&[0; 16], 0x80000000);
    for n in [65536, 4 << 20, 8 << 20] {
        machine.ram.resize(n, 0);
        machine.ram[n - 1] = 0xea;
        let full = machine.digest();
        let mut pending = machine.save_pages(None).begin_digest();
        assert_eq!(pending.advance(0), None);
        assert_eq!(pending.advance(1), None);
        machine.ram.fill(1);
        machine.cpu.gpr[3] ^= 11;
        while pending.advance(31).is_none() {}
        assert_eq!(pending.advance(0), Some(full));
        assert_ne!(full, machine.digest());
        machine.ram.fill(0);
    }
}

#[test]
fn icache_v2s_selective_eviction_matches_slot_hash_across_segments() {
    let mut vpages = [0u64; PC_V2S_SLOTS];
    for pc in [
        0x0000_0000_7001_2340u64,
        0x0000_0000_7F12_3004u64,
        0xFFFF_FFFF_C005_6000u64,
        0xFFFF_FFFF_E123_4FFC_u64,
    ] {
        let vp = pc & (!0xFFF | 3);
        let s = ICache::v2s_slot(pc);
        vpages[s] = vp;
        let base_vpn = ((pc as u32) >> 12) & !1;
        ICache::evict_v2s_pages(&mut vpages, [(base_vpn, 2), (0, 0)]);
        assert_eq!(vpages[s], u64::MAX, "failed to evict pc={pc:#x} slot={s}");
    }
}

#[test]
fn delta_restore_matches_full_restore_and_preserves_unmodified_code_clean_pages() {
    let mut m = Machine::new(&[0; 16], 0x8000_0000);
    m.ram.resize(PAGE * 32, 0);
    m.dirty = DirtyPages::new(m.ram.len());
    for (i, b) in m.ram.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37) ^ 0x5a) as u8;
    }

    // Mark pages 0 and 1 as cached clean code pages.
    let s0 = m.save_pages(None);
    let f0 = m.snapshot();
    m.dirty.set_code_clean(0);
    m.dirty.set_code_clean(1);
    assert_eq!(m.sync_digest(), crate::memory_digest::sync_hash_scratch(m.snapshot().digest_header(), &m.ram));

    // Mutate data pages 4, 9 across 4 incremental frames (simulating a 4-frame rollback window)
    // and interleave sync_digest to exercise snap_dirty + history union.
    let mut snaps = vec![s0];
    let mut fulls = vec![f0];
    for step in 1..=4usize {
        let pg = 3 + step * 2;
        m.ram[pg * PAGE + step] ^= 0x77;
        m.dirty.mark_byte_if_not_code(pg * PAGE + step);
        if step == 2 {
            let _ = m.sync_digest();
        }
        let prev = snaps.last();
        snaps.push(m.save_pages(prev));
        fulls.push(m.snapshot());
    }
    // Mutate one more page after the last snapshot (still in live dirty.words).
    m.ram[25 * PAGE + 3] = 0xfe;
    m.dirty.mark_byte_if_not_code(25 * PAGE + 3);

    // Delta-restore back to frame 0: code pages 0 & 1 were never touched and must stay clean!
    assert!(m.dirty.delta_since(snaps[0].epoch, 32).is_some());
    m.restore_pages(&snaps[0]).unwrap();
    assert!(m.dirty.is_code_clean(0), "untouched code page 0 must stay clean");
    assert!(m.dirty.is_code_clean(1), "untouched code page 1 must stay clean");
    assert_eq!(m.digest(), {
        let mut ref_m = Machine::new(&[0; 16], 0x8000_0000);
        ref_m.ram.resize(PAGE * 32, 0);
        ref_m.restore(&fulls[0]).unwrap();
        ref_m.digest()
    });
    assert_eq!(m.sync_digest(), crate::memory_digest::sync_hash_scratch(m.snapshot().digest_header(), &m.ram));

    // Now mutate code page 1 (simulating self-modifying code / overlay), save, then delta-restore back:
    // code page 1 MUST have code_clean cleared while code page 0 stays clean!
    m.ram[PAGE + 12] ^= 0xff;
    m.dirty.mark_byte_if_not_code(PAGE + 12);
    let _s_mod = m.save_pages(Some(&snaps[0]));
    m.restore_pages(&snaps[0]).unwrap();
    assert!(m.dirty.is_code_clean(0), "untouched code page 0 must remain clean");
    assert!(!m.dirty.is_code_clean(1), "restored modified code page 1 must clear code_clean");
    assert_eq!(m.sync_digest(), crate::memory_digest::sync_hash_scratch(m.snapshot().digest_header(), &m.ram));
}

#[test]
fn set_jit_watched_merges_aliased_physical_pages() {
    // Two virtual aliases (e.g. KSEG0 + KSEG1) mapped to the same physical page must merge
    // their word masks so writes to words in the second alias still trigger invalidation.
    let dirty = DirtyPages::new(PAGE * 8);
    let mut mask_a = [0u64; 16];
    let mut mask_b = [0u64; 16];
    mask_a[0] = 1u64 << 4; // word 4 (byte offset 16)
    mask_b[1] = 1u64 << 2; // word 66 (byte offset 264)
    dirty.set_jit_watched(&[(2, mask_a), (2, mask_b)]);

    // Store to word 4 (first alias) triggers hit
    let (_, hit_a) = dirty.mark_store_if_not_code(2 * PAGE + 16, 1);
    assert!(hit_a, "first alias word must hit jit watch");
    // Store to word 66 (second alias on the same physical page) must also trigger hit
    let (_, hit_b) = dirty.mark_store_if_not_code(2 * PAGE + 264, 1);
    assert!(hit_b, "second alias word on same physical page must hit jit watch");
    // Unwatched word on same physical page must not trigger hit
    let (_, hit_miss) = dirty.mark_store_if_not_code(2 * PAGE + 40, 1);
    assert!(!hit_miss, "unwatched word must not hit jit watch");
    // Range write (DMA) covering second alias must bump jit_epoch
    let ep_before = dirty.jit_epoch();
    dirty.mark_range(2 * PAGE + 260, 16);
    assert_ne!(dirty.jit_epoch(), ep_before, "mark_range over second alias must bump jit_epoch");
}

#[test]
fn pooled_pages_and_coalesced_restore_masked_are_bit_exact() {
    // Verify Page niche optimization (Option<Page> stays pointer-sized and None is all-zero
    // bytes, required by the SIMD128 `clone_clean_slots` fast path).
    assert_eq!(core::mem::size_of::<Option<Page>>(), core::mem::size_of::<Rc<[u8; PAGE]>>());
    let none_slot: Option<Page> = None;
    let none_bytes = unsafe {
        core::slice::from_raw_parts(
            (&none_slot as *const Option<Page>).cast::<u8>(),
            core::mem::size_of::<Option<Page>>(),
        )
    };
    assert!(none_bytes.iter().all(|&b| b == 0), "Option<Page>::None must be all-zero bytes");

    // Exercise copy_if_nonzero at every boundary (all-zero, byte 0, byte 63, 64, 2048, 4095),
    // seeding the pool with dirty 0xAA buffers so stale-prefix zeroing on reuse is verified.
    let mut pool = Vec::new();
    let mut buf = [0u8; PAGE];
    pool.push(Rc::new([0xAAu8; PAGE]));
    assert!(Page::copy_if_nonzero(&buf, &mut pool).is_none());
    assert_eq!(pool.len(), 1, "all-zero page must not consume pooled buffer");
    for pos in [0usize, 1, 63, 64, 127, 128, 2048, PAGE - 65, PAGE - 64, PAGE - 1] {
        pool.push(Rc::new([0xAAu8; PAGE]));
        buf[pos] = 0x5A;
        let p = Page::copy_if_nonzero(&buf, &mut pool).expect("non-zero page must capture");
        assert_eq!(&*p, &buf);
        drop(p); // returns to PAGE_POOL
        buf[pos] = 0;
    }

    // Exercise Dense and Sparse restore_masked across single-page, multi-page, and cross-word-boundary runs.
    let page_count = 130usize; // spans 3 u64 words (0..64, 64..128, 128..130)
    let mut src_ram = vec![0u8; page_count * PAGE];
    for pg in 0..page_count {
        if pg % 5 != 0 {
            for b in 0..PAGE {
                src_ram[pg * PAGE + b] = ((pg * 31 + b * 7) & 0xFF) as u8 | 1;
            }
        }
    }
    let sparse = Pages::capture_scan(&src_ram, None);
    let dense = Pages::Dense(DenseRam::copy_from(&src_ram));

    let mut mask = [0u64; MAX_DIRTY_WORDS];
    // Run across word 0 -> word 1 boundary (pages 60..70) + isolated bit + tail bits in word 2
    mask[0] = (1u64 << 0) | (0xFu64 << 60) | (0x7u64 << 10);
    mask[1] = 0x3Fu64 | u64::MAX << 62;
    mask[2] = 0b11;

    let mut dst_sparse = vec![0xCCu8; src_ram.len()];
    let mut dst_dense = vec![0xCCu8; src_ram.len()];
    let mut dst_ref = vec![0xCCu8; src_ram.len()];
    sparse.restore_masked(&mut dst_sparse, &mask, 3);
    dense.restore_masked(&mut dst_dense, &mask, 3);
    for pg in 0..page_count {
        if ((mask[pg >> 6] >> (pg & 63)) & 1) != 0 {
            dst_ref[pg * PAGE..(pg + 1) * PAGE].copy_from_slice(&src_ram[pg * PAGE..(pg + 1) * PAGE]);
        }
    }
    assert_eq!(dst_sparse, dst_ref);
    assert_eq!(dst_dense, dst_ref);
}

#[test]
fn pooled_sparse_pages_masked_cow_and_sliced_digest_are_bit_exact() {
    // Verify pooled flat `SparsePages` masked cloning (skipping dirty slots before compare),
    // zeroed-page clearing to `None`, batched drop pool recycling, and sliced PageDigest.
    let mut m = Machine::new(&[0u32], 0);
    m.ram.resize(PAGE * 67, 0);
    m.dirty = DirtyPages::new(m.ram.len());
    let ram_len = m.ram.len();

    for pg in 0..16 {
        assert!(m.patch_ram((16 + pg) * PAGE + 17, 1, (pg as u16) + 1));
    }
    assert!(m.patch_ram(50 * PAGE + 4095, 1, 0x77));

    let snap0 = m.save_pages(None);
    if let Pages::Sparse(v) = &snap0.state.ram {
        assert!(v[16].is_some());
        assert!(v[32].is_none());
        assert!(v[50].is_some());
    } else {
        panic!("expected Sparse");
    }

    // Dirty pages 16..32: half changed, half rewritten identically (`Same`),
    // plus zero out page 50 back to `None`.
    for pg in 0..16 {
        let addr = (16 + pg) * PAGE + 17;
        let orig = (pg as u16) + 1;
        if pg % 2 == 0 {
            assert!(m.patch_ram(addr, 1, orig ^ 0x80));
        } else {
            assert!(m.patch_ram(addr, 1, orig ^ 0x01));
            assert!(m.patch_ram(addr, 1, orig));
        }
    }
    assert!(m.patch_ram(50 * PAGE + 4095, 1, 0));

    let snap1 = m.save_pages(Some(&snap0));
    let expected_ram = m.ram.to_vec();
    if let (Pages::Sparse(v0), Pages::Sparse(v1)) = (&snap0.state.ram, &snap1.state.ram) {
        for pg in 0..16 {
            let a = v0[16 + pg].as_ref().unwrap();
            let b = v1[16 + pg].as_ref().unwrap();
            assert_eq!(Page::ptr_eq(a, b), pg % 2 == 1, "unchanged dirty page must share Rc");
        }
        assert!(v1[50].is_none(), "zeroed page must clear to None");
    } else {
        panic!("expected Sparse");
    }

    let mut out_full = vec![0xEEu8; ram_len];
    snap1.state.ram.restore_into(&mut out_full);
    assert_eq!(out_full, expected_ram);

    let mut out_masked = vec![0xEEu8; ram_len];
    let mut mask = [0u64; MAX_DIRTY_WORDS];
    mask[0] = (0xFFFFu64 << 16) | (1u64 << 50);
    snap1.state.ram.restore_masked(&mut out_masked, &mask, 2);
    assert_eq!(&out_masked[16 * PAGE..32 * PAGE], &expected_ram[16 * PAGE..32 * PAGE]);
    assert_eq!(&out_masked[50 * PAGE..51 * PAGE], &expected_ram[50 * PAGE..51 * PAGE]);

    let mut dig = snap1.begin_digest();
    let final_h = loop {
        if let Some(h) = dig.advance(7) {
            break h;
        }
    };
    assert_eq!(final_h, m.digest());
    drop(snap0);
    drop(snap1);
}

#[test]
fn sparse_dense_cutoff_hysteresis_and_blank_from_are_bit_exact() {
    // 64 pages: 62.5% Sparse->Dense threshold is 40 pages; 25% Dense->Sparse hysteresis is 16 pages.
    let mut m = Machine::new(&[0u32], 0);
    m.ram.resize(PAGE * 64, 0);
    m.dirty = DirtyPages::new(m.ram.len());
    for pg in 0..64 {
        assert!(m.patch_ram(pg * PAGE + 8, 1, ((pg as u16) + 1) & 0xFF | 1));
    }
    let s0 = m.save_pages(None);
    assert!(matches!(s0.state.ram, Pages::Sparse(_)));

    // 1) 35/64 (54.7% < 62.5%) must stay Sparse!
    for pg in 0..35 {
        assert!(m.patch_ram(pg * PAGE + 8, 1, 0x55));
    }
    let s1 = m.save_pages(Some(&s0));
    assert!(matches!(s1.state.ram, Pages::Sparse(_)), "54.7% dirty must stay Sparse");

    // 2) Zeroing prefix [0..64] of page 0 with non-zero byte at offset 128 tests ChangedMaybeBlank(64)
    //    returning Some; zeroing all of page 1 tests ChangedMaybeBlank(64) returning None.
    assert!(m.patch_ram(0 * PAGE + 8, 1, 0));
    assert!(m.patch_ram(0 * PAGE + 128, 1, 0x7E));
    assert!(m.patch_ram(1 * PAGE + 8, 1, 0));
    let s_zero = m.save_pages(Some(&s1));
    if let Pages::Sparse(ref v) = s_zero.state.ram {
        assert!(v[0].is_some(), "page with non-zero tail after zero prefix must remain Some");
        assert!(v[1].is_none(), "fully zeroed page must clear to None");
    } else {
        panic!("expected Sparse");
    }
    let mut check_ram = vec![0xAAu8; PAGE * 64];
    s_zero.state.ram.restore_into(&mut check_ram);
    assert_eq!(check_ram, m.ram);

    // 3) 42/64 (65.6% >= 62.5%) switches Sparse -> Dense.
    for pg in 0..42 {
        assert!(m.patch_ram(pg * PAGE + 16, 1, 0x33));
    }
    let s2 = m.save_pages(Some(&s_zero));
    assert!(matches!(s2.state.ram, Pages::Dense(_)), "65.6% dirty must switch to Dense");

    // 4) Subsequent 20/64 (31.25% >= 25%) stays Dense via hysteresis (no capture_scan cliff!).
    for pg in 0..20 {
        assert!(m.patch_ram(pg * PAGE + 24, 1, 0x44));
    }
    let s3 = m.save_pages(Some(&s2));
    assert!(matches!(s3.state.ram, Pages::Dense(_)), "31.25% dirty after Dense must stay Dense");

    // 5) Subsequent 8/64 (12.5% < 25%) transitions cleanly back to Sparse and preserves RAM bit-for-bit.
    for pg in 0..8 {
        assert!(m.patch_ram(pg * PAGE + 32, 1, 0x66));
    }
    let s4 = m.save_pages(Some(&s3));
    assert!(matches!(s4.state.ram, Pages::Sparse(_)), "12.5% dirty must transition back to Sparse");
    check_ram.fill(0xBB);
    s4.state.ram.restore_into(&mut check_ram);
    assert_eq!(check_ram, m.ram);
}

#[test]
fn sequential_sparse_capture_handles_partial_words_and_all_diff_transitions() {
    // 70 pages = 1 full 64-page word + 1 partial 6-page tail word (exercises clean words,
    // mixed words, partial tail word, Same, ChangedNonBlank, ChangedMaybeBlank->None/Some,
    // and None->Some/None transitions in sequential Pages::capture).
    let page_count = 70usize;
    let mut ram = vec![0u8; PAGE * page_count];
    let dirty = DirtyPages::new(ram.len());
    for pg in [0usize, 5, 63, 64, 69] {
        ram[pg * PAGE] = (pg + 1) as u8;
        ram[pg * PAGE + 200] = 0x5A;
    }
    let m = Machine::new(&[], 0);
    let (p0, ep0) = Pages::capture(&ram, None, &dirty);
    let s0 = PageSnapshot {
        state: m.snapshot_with(p0),
        epoch: ep0,
    };

    // pg 0: dirty but unchanged (Same -> must share Page Rc)
    dirty.mark_byte_if_not_code(0);
    // pg 5: zero prefix [0..64], non-zero byte 200 (ChangedMaybeBlank(64) -> Some)
    ram[5 * PAGE] = 0;
    dirty.mark_byte_if_not_code(5 * PAGE);
    // pg 63: clear entire page (ChangedMaybeBlank(64) -> None)
    ram[63 * PAGE..64 * PAGE].fill(0);
    dirty.mark_byte_if_not_code(63 * PAGE);
    // pg 64: change byte 0 (ChangedNonBlank)
    ram[64 * PAGE] ^= 0xFF;
    dirty.mark_byte_if_not_code(64 * PAGE);
    // pg 66: blank -> non-blank with >64B zero prefix (None -> Some)
    ram[66 * PAGE + 512] = 0xCC;
    dirty.mark_byte_if_not_code(66 * PAGE + 512);
    // pg 67: dirty but still blank (None -> None)
    dirty.mark_byte_if_not_code(67 * PAGE);
    // pg 69: dirty in partial tail word (ChangedNonBlank)
    ram[69 * PAGE + 4095] = 0x77;
    dirty.mark_byte_if_not_code(69 * PAGE + 4095);

    let (p1, _ep1) = Pages::capture(&ram, Some(&s0), &dirty);
    let mut restored = vec![0xAAu8; ram.len()];
    p1.restore_into(&mut restored);
    assert_eq!(restored, ram);
    if let (Pages::Sparse(v0), Pages::Sparse(v1)) = (&s0.state.ram, &p1) {
        assert_eq!(v1.len(), page_count);
        assert!(Page::ptr_eq(v0[0].as_ref().unwrap(), v1[0].as_ref().unwrap()));
        assert!(v1[63].is_none());
        assert!(v1[66].is_some());
        assert!(v1[67].is_none());
    } else {
        panic!("expected sparse snapshots");
    }
}
