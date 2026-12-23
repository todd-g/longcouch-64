//! A rewind save owns its pages independently. When capturing sequentially
//! after an earlier save (or a restore from one), an exact per-page dirty
//! bitset avoids scanning unmodified pages while still comparing dirty pages
//! byte-for-byte (never trusting hashes). Under heavy full-RAM churn, a single
//! contiguous `Dense` copy avoids thousands of small per-page allocations.
use super::{
    memory_digest::{blank, PAGE},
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
    /// Pages dirtied since the last `sync_digest` call (OR'd from `words` on `sync_to` / `capture`,
    /// set all-1s on `invalidate`).
    digest_dirty: [Cell<u64>; MAX_DIRTY_WORDS],
    /// Pages dirtied since the last `PageSnapshot::capture` / `sync_to` that were already drained
    /// from `words` by `sync_hash`. Allows `sync_hash` to clear `words` so unchanged pages are
    /// never re-hashed across frames, while keeping incremental snapshot capture 100% exact.
    snap_dirty: [Cell<u64>; MAX_DIRTY_WORDS],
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
    /// Bumped whenever any `words` bit is cleared (`sync_hash`/`capture`/`sync_to`/`invalidate`)
    /// or any `code_clean` bit is set (`set_code_clean`), invalidating JIT's `safe_store_map`.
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
            digest_dirty: std::array::from_fn(|_| Cell::new(u64::MAX)),
            snap_dirty: std::array::from_fn(|_| Cell::new(0)),
            digest_hashes: vec![Cell::new(0); pages].into_boxed_slice(),
            history: Box::new(RefCell::new(DirtyHistory::new())),
            word_count,
            epoch: Cell::new(0),
            code_epoch: Cell::new(1),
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
        for i in 0..self.word_count {
            self.words[i].set(0);
            self.snap_dirty[i].set(0);
            let m = changed_mask[i];
            if m != 0 {
                self.digest_dirty[i].set(self.digest_dirty[i].get() | m);
                let cc = self.code_clean[i].get();
                if (cc & m) != 0 {
                    self.code_clean[i].set(cc & !m);
                    code_invalidated = true;
                }
            }
        }
        self.epoch.set(target_epoch);
        if code_invalidated {
            self.bump_code_epoch();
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
        for wi in 0..self.word_count {
            let w = self.words[wi].replace(0);
            if w != 0 {
                self.snap_dirty[wi].set(self.snap_dirty[wi].get() | w);
            }
            let mut mask = self.digest_dirty[wi].replace(0) | w;
            while mask != 0 {
                let bit = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let pg = wi * 64 + bit;
                if pg < n {
                    self.digest_hashes[pg].set(crate::memory_digest::hash_page_fast(&pages[pg]));
                }
            }
        }
        self.bump_safe_store_gen();
        for cell in &self.digest_hashes[..n] {
            h = crate::memory_digest::mix64(h, cell.get());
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
    pub(crate) fn safe_store_gen(&self) -> u32 {
        self.safe_store_gen.get()
    }

    #[inline(always)]
    pub(crate) fn bump_safe_store_gen(&self) {
        let next = self.safe_store_gen.get().wrapping_add(1);
        self.safe_store_gen.set(if next == 0 { 1 } else { next });
    }

    #[inline(always)]
    pub(crate) fn mark_byte_if_not_code(&self, byte_offset: usize) -> bool {
        let page = byte_offset >> 12;
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        let mask = 1u64 << (page & 63);
        let cell = &self.words[idx];
        cell.set(cell.get() | mask);
        (self.code_clean[idx].get() & mask) == 0
    }

    #[inline]
    pub(crate) fn mark_range(&self, start: usize, len: usize) {
        if len == 0 {
            return;
        }
        let first = start >> 12;
        let last = (start + len - 1) >> 12;
        for page in first..=last {
            let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
            let mask = 1u64 << (page & 63);
            let cell = &self.words[idx];
            cell.set(cell.get() | mask);
            let cc = &self.code_clean[idx];
            let v = cc.get();
            if (v & mask) != 0 {
                cc.set(v & !mask);
                self.bump_code_epoch();
            }
        }
    }

    #[inline(always)]
    pub(crate) fn is_code_clean(&self, page: usize) -> bool {
        let idx = (page >> 6) & (MAX_DIRTY_WORDS - 1);
        (self.code_clean[idx].get() >> (page & 63)) & 1 != 0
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
            self.code_clean[i].set(0);
            self.digest_dirty[i].set(u64::MAX);
        }
        self.bump_code_epoch();
        self.bump_safe_store_gen();
    }

    #[inline]
    pub(crate) fn sync_to(&self, epoch: u64, page_count: usize) {
        if self.word_count * 64 >= page_count && page_count <= MAX_DIRTY_WORDS * 64 {
            for i in 0..self.word_count {
                let w = self.words[i].replace(0);
                if w != 0 {
                    self.digest_dirty[i].set(self.digest_dirty[i].get() | w);
                }
                self.snap_dirty[i].set(0);
            }
            self.epoch.set(epoch);
            self.bump_safe_store_gen();
        } else {
            self.epoch.set(0);
        }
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

type Page = Rc<[u8; PAGE]>;

pub enum Pages {
    Sparse(Vec<Option<Page>>),
    Dense(Rc<[u8]>),
}

// Compare full 64-byte cache lines with an early exit per line. A single different bit prevents sharing.
fn same(left: &[u8; PAGE], right: &[u8; PAGE]) -> bool {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let lp = left.as_ptr();
        let rp = right.as_ptr();
        let mut i = 0usize;
        while i < PAGE {
            unsafe {
                let d0 = v128_xor(
                    v128_load(lp.add(i).cast::<v128>()),
                    v128_load(rp.add(i).cast::<v128>()),
                );
                let d1 = v128_xor(
                    v128_load(lp.add(i + 16).cast::<v128>()),
                    v128_load(rp.add(i + 16).cast::<v128>()),
                );
                let d2 = v128_xor(
                    v128_load(lp.add(i + 32).cast::<v128>()),
                    v128_load(rp.add(i + 32).cast::<v128>()),
                );
                let d3 = v128_xor(
                    v128_load(lp.add(i + 48).cast::<v128>()),
                    v128_load(rp.add(i + 48).cast::<v128>()),
                );
                if v128_any_true(v128_or(v128_or(d0, d1), v128_or(d2, d3))) {
                    return false;
                }
            }
            i += 64;
        }
        true
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (a, _) = left.as_chunks::<64>();
        let (b, _) = right.as_chunks::<64>();
        a.iter().zip(b).all(|(a, b)| {
            let (x, _) = a.as_chunks::<8>();
            let (y, _) = b.as_chunks::<8>();
            let diff = |i: usize| u64::from_ne_bytes(x[i]) ^ u64::from_ne_bytes(y[i]);
            (diff(0) | diff(1) | diff(2) | diff(3) | diff(4) | diff(5) | diff(6) | diff(7)) == 0
        })
    }
}

impl Pages {
    fn capture_scan(ram: &[u8], previous: Option<&Self>) -> Self {
        let (pages, tail) = ram.as_chunks::<PAGE>();
        assert!(tail.is_empty());
        let prev_sparse = match previous {
            Some(Pages::Sparse(v)) => Some(v),
            _ => None,
        };
        Pages::Sparse(
            pages
                .iter()
                .enumerate()
                .map(|(i, current)| {
                    if let Some(Some(old)) = prev_sparse.and_then(|p| p.get(i)) {
                        if same(old, current) {
                            return Some(old.clone());
                        }
                    }
                    if blank(current) {
                        None
                    } else {
                        Some(Rc::new(*current))
                    }
                })
                .collect(),
        )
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
                    let w = dirty.words[i].replace(0);
                    if w != 0 {
                        dirty.digest_dirty[i].set(dirty.digest_dirty[i].get() | w);
                    }
                    let bits = w | dirty.snap_dirty[i].replace(0);
                    words[i] = bits;
                    dirty_count += bits.count_ones() as usize;
                }
                dirty.epoch.set(next_epoch);
                dirty.history.borrow_mut().record(prev.epoch, next_epoch, &words);
                dirty.bump_safe_store_gen();

                // Under heavy RAM churn (>= 50% pages written), a single
                // contiguous allocation matches full-copy throughput while
                // staying compatible with PageSnapshot and sliced digests.
                if dirty_count * 2 >= page_count {
                    return (Pages::Dense(Rc::from(ram)), next_epoch);
                }

                if let Pages::Sparse(prev_pages) = &prev.state.ram {
                    let mut out = prev_pages.clone();
                    for (w, &raw_bits) in words[..word_count].iter().enumerate() {
                        let mut bits = raw_bits;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let idx = w * 64 + b;
                            if idx >= page_count {
                                break;
                            }
                            let current = &pages[idx];
                            if blank(current) {
                                out[idx] = None;
                            } else if !prev_pages[idx]
                                .as_ref()
                                .is_some_and(|old| same(old, current))
                            {
                                out[idx] = Some(Rc::new(*current));
                            }
                        }
                    }
                    return (Pages::Sparse(out), next_epoch);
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
                for (dst, page) in target.chunks_exact_mut(PAGE).zip(v) {
                    match page {
                        Some(data) => dst.copy_from_slice(data.as_ref()),
                        None => dst.fill(0),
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
                for (w, &raw_bits) in mask[..word_count].iter().enumerate() {
                    let mut bits = raw_bits;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = w * 64 + b;
                        if idx >= page_count {
                            break;
                        }
                        let off = idx * PAGE;
                        let dst = &mut target[off..off + PAGE];
                        match &v[idx] {
                            Some(data) => dst.copy_from_slice(data.as_ref()),
                            None => dst.fill(0),
                        }
                    }
                }
            }
            Pages::Dense(raw) => {
                for (w, &raw_bits) in mask[..word_count].iter().enumerate() {
                    let mut bits = raw_bits;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let idx = w * 64 + b;
                        if idx >= page_count {
                            break;
                        }
                        let off = idx * PAGE;
                        target[off..off + PAGE].copy_from_slice(&raw[off..off + PAGE]);
                    }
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
    Dense { raw: Rc<[u8]>, offset: usize },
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
            Pages::Sparse(v) => DigestSource::Sparse(v.clone().into_iter()),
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
            self.apply_snapshot_inner(&save.state, Some((save.epoch, &mask)))?;
        } else {
            self.apply_snapshot_inner(&save.state, None)?;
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
            for (i, (a, b)) in next_v.iter().zip(prev_v).enumerate() {
                if let (Some(a), Some(b)) = (a, b) {
                    assert_eq!(Rc::ptr_eq(a, b), i != page);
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
