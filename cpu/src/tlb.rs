//! VR4300 joint TLB: 32 entries and the COP0 registers that feed them.
//!
//! Standalone on purpose (no `crate::` imports, no `unsafe`) so it builds and
//! tests on its own with `rustc --test`. Behaviour follows the VR4300 User's
//! Manual, checked against ares and mupen64plus-core where the manual is vague.
//!
//! TLB translation covers the 32-bit kernel segments (canonical 32-bit addresses;
//! 64-bit XKPHYS direct mapping when `Status.KX = 1` bypasses the TLB in `lib.rs`):
//! [`Tlb::translate`] and [`Tlb::populate_miss_regs`] sign-extend bit 31 of the
//! address first, so `0xC000_0000` and `0xFFFF_FFFF_C000_0000` are the same
//! address. Address errors (misalignment, a 64-bit address that is not the
//! sign extension of a 32-bit one, user-mode access to kernel segments) are
//! the caller's to raise before translating.
//!
//! Register values are kept as the hardware stores them. 32-bit registers are
//! returned zero-extended by [`Tlb::read_reg`]: MFC0 must sign-extend bit 31
//! (Index with P set reads as `0xFFFF_FFFF_8000_0000`), DMFC0 does not.

/// Number of joint TLB entries.
pub const ENTRIES: usize = 32;

/// COP0 register numbers this module owns.
pub const INDEX: u32 = 0;
pub const RANDOM: u32 = 1;
pub const ENTRY_LO0: u32 = 2;
pub const ENTRY_LO1: u32 = 3;
pub const CONTEXT: u32 = 4;
pub const PAGE_MASK: u32 = 5;
pub const WIRED: u32 = 6;
pub const BAD_VADDR: u32 = 8;
pub const ENTRY_HI: u32 = 10;
pub const PRID: u32 = 15;
pub const CONFIG: u32 = 16;
pub const LL_ADDR: u32 = 17;
pub const WATCH_LO: u32 = 18;
pub const WATCH_HI: u32 = 19;
pub const XCONTEXT: u32 = 20;
pub const PARITY_ERROR: u32 = 26;
pub const CACHE_ERROR: u32 = 27;
pub const TAG_LO: u32 = 28;
pub const TAG_HI: u32 = 29;

/// Exception codes (Cause bits 2..=6) for TLB faults.
pub const EXC_MOD: u32 = 1;
pub const EXC_TLBL: u32 = 2;
pub const EXC_TLBS: u32 = 3;

/// Processor revision: VR4300 implementation 0x0B, revision 0x22.
pub const PRID_VR4300: u32 = 0x0000_0B22;
/// Config after reset as N64 boot code finds it: EC = 1:1.5 (7), fixed bits
/// 23..16 = 0x06, BE = 1 (big endian), fixed bits 14..4, CU = 0, K0 = 3.
pub const CONFIG_RESET: u32 = 0x7006_E463;
/// Config bits software may write: EP (27..24), BE (15), CU (3), K0 (2..0).
pub const CONFIG_WRITABLE: u32 = 0x0F00_800F;

/// Index: P (probe failure, bit 31) and the 6-bit index field.
pub const INDEX_P: u32 = 0x8000_0000;
pub const INDEX_MASK: u32 = 0x8000_003F;
/// Wired is a 6-bit field.
pub const WIRED_MASK: u32 = 0x3F;
/// Every PageMask bit that exists (bits 24..13).
pub const PAGE_MASK_BITS: u32 = 0x01FF_E000;
/// The seven page sizes the manual defines, as PageMask values.
pub const PAGE_4K: u32 = 0x0000_0000;
pub const PAGE_16K: u32 = 0x0000_6000;
pub const PAGE_64K: u32 = 0x0001_E000;
pub const PAGE_256K: u32 = 0x0007_E000;
pub const PAGE_1M: u32 = 0x001F_E000;
pub const PAGE_4M: u32 = 0x007F_E000;
pub const PAGE_16M: u32 = 0x01FF_E000;
pub const PAGE_SIZES: [u32; 7] = [
    PAGE_4K, PAGE_16K, PAGE_64K, PAGE_256K, PAGE_1M, PAGE_4M, PAGE_16M,
];

/// EntryLo: PFN (29..6), C (5..3), D (2), V (1), G (0). Bits 63..30 read 0.
pub const ENTRY_LO_MASK: u64 = 0x3FFF_FFFF;
pub const LO_G: u64 = 1 << 0;
pub const LO_V: u64 = 1 << 1;
pub const LO_D: u64 = 1 << 2;
/// What a TLB entry keeps of an EntryLo: G lives in [`TlbEntry::global`].
const ENTRY_LO_STORED: u64 = ENTRY_LO_MASK & !LO_G;
/// EntryHi: R (63..62), VPN2 (39..13), ASID (7..0). Fill bits 61..40 and
/// bits 12..8 read 0.
pub const ENTRY_HI_MASK: u64 = 0xC000_00FF_FFFF_E0FF;
/// R and VPN2: the part of EntryHi an address is compared against.
pub const ENTRY_HI_VPN2_R: u64 = 0xC000_00FF_FFFF_E000;
pub const ENTRY_HI_ASID: u64 = 0xFF;
/// Context: PTEBase (63..23) is written by software, BadVPN2 (22..4) by
/// TLB exceptions, bits 3..0 read 0.
pub const CONTEXT_PTE_BASE: u64 = 0xFFFF_FFFF_FF80_0000;
pub const CONTEXT_BAD_VPN2: u64 = 0x007F_FFF0;
/// XContext: PTEBase (63..33) by software, R (32..31) and BadVPN2 (30..4) by
/// TLB exceptions, bits 3..0 read 0.
pub const XCONTEXT_PTE_BASE: u64 = 0xFFFF_FFFE_0000_0000;
pub const XCONTEXT_R_BAD_VPN2: u64 = 0x0000_0001_FFFF_FFF0;
/// TagLo: PTagLo (27..8) and PState (7..6). TagHi is reserved on the VR4300
/// and always reads 0.
pub const TAG_LO_MASK: u32 = 0x0FFF_FFC0;
/// WatchLo: PAddr0 (31..3), R (1), W (0). Bit 2 is reserved 0 on VR4300.
pub const WATCH_LO_MASK: u32 = 0xFFFF_FFFB;

/// TLB refill vectors (Status.EXL = 0), sign-extended; BEV selects the second.
/// With EXL = 1 every TLB fault goes to the general vector (offset 0x180).
pub const REFILL_VECTOR: u64 = 0xFFFF_FFFF_8000_0000;
pub const REFILL_VECTOR_BEV: u64 = 0xFFFF_FFFF_BFC0_0200;

/// Bytes per entry in [`Tlb::to_bytes`]: PageMask (4), EntryHi (8), EntryLo0
/// (8), EntryLo1 (8), G (1).
const ENTRY_BYTES: usize = 4 + 8 + 8 + 8 + 1;
/// Bytes of registers after the entries: Index, Wired (4 each), EntryLo0,
/// EntryLo1, Context (8 each), PageMask (4), BadVAddr, EntryHi, XContext
/// (8 each), Config, LLAddr, WatchLo, TagLo, TagHi (4 each), LLbit (1).
const REG_BYTES: usize = 4 + 4 + 8 + 8 + 8 + 4 + 8 + 8 + 8 + 4 + 4 + 4 + 4 + 4 + 1;
/// Size of a checkpoint: 32 entries then the registers, all big endian.
pub const STATE_BYTES: usize = ENTRIES * ENTRY_BYTES + REG_BYTES;

/// Why a mapped access failed. All three set BadVAddr, Context, XContext and
/// EntryHi ([`Tlb::populate_miss_regs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlbError {
    /// No entry matched: TLBL (load or fetch) or TLBS (store). Goes to the
    /// refill vector when Status.EXL = 0, else the general vector.
    Refill { write: bool },
    /// An entry matched but its page has V = 0: TLBL or TLBS, general vector.
    Invalid { write: bool },
    /// A store hit a valid page with D = 0: Mod, general vector.
    Modified,
}

impl TlbError {
    /// Cause.ExcCode for this fault.
    pub fn exc_code(self) -> u32 {
        match self {
            TlbError::Refill { write: false } | TlbError::Invalid { write: false } => EXC_TLBL,
            TlbError::Refill { write: true } | TlbError::Invalid { write: true } => EXC_TLBS,
            TlbError::Modified => EXC_MOD,
        }
    }

    /// The fault enters at the refill vector (offset 0) rather than the
    /// general one (offset 0x180). Only a refill with Status.EXL = 0 does.
    pub fn uses_refill_vector(self, exl: bool) -> bool {
        matches!(self, TlbError::Refill { .. }) && !exl
    }
}

/// One joint TLB entry, stored the way TLBWI leaves it: PageMask masked to
/// [`PAGE_MASK_BITS`], EntryHi masked to [`ENTRY_HI_MASK`] with the VPN2 bits
/// PageMask covers cleared, EntryLo masked to PFN/C/D/V (G is `global`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlbEntry {
    pub page_mask: u32,
    pub entry_hi: u64,
    pub entry_lo0: u64,
    pub entry_lo1: u64,
    pub global: bool,
}

impl TlbEntry {
    /// Low address bits inside one page of the pair (12 bits for 4 KiB).
    fn offset_mask(&self) -> u64 {
        ((self.page_mask as u64) >> 1) | 0xFFF
    }

    /// R and VPN2 bits an address must match.
    fn compare_mask(&self) -> u64 {
        ENTRY_HI_VPN2_R & !(self.page_mask as u64)
    }

    /// The entry covers `hi`'s R and VPN2, and its ASID unless global.
    #[inline(always)]
    fn matches(&self, hi: u64) -> bool {
        let mask = self.compare_mask();
        (hi & mask) == (self.entry_hi & ENTRY_HI_VPN2_R)
            && (self.global || (hi & ENTRY_HI_ASID) == (self.entry_hi & ENTRY_HI_ASID))
    }

    fn valid_stored(&self) -> bool {
        self.page_mask & !PAGE_MASK_BITS == 0
            && self.entry_hi & !ENTRY_HI_MASK == 0
            && self.entry_hi & self.page_mask as u64 == 0
            && self.entry_lo0 & !ENTRY_LO_STORED == 0
            && self.entry_lo1 & !ENTRY_LO_STORED == 0
    }
}

use std::cell::Cell;

/// Derived O(1) direct-mapped 4 KiB software TLB cache (never serialized; excluded from Eq/Debug).
/// Invalidated in O(1) via a generation counter on any `tlbwi`, `tlbwr`, or ASID change.
const FAST_SLOTS: usize = 512;

#[derive(Clone, Copy)]
pub struct BurstTlbRegs {
    pub pc_vpage: u64,
    pub pc_ppage: usize,
    pub ld_vpage: u64,
    pub ld_ppage: usize,
    pub ld_vpage2: u64,
    pub ld_ppage2: usize,
    pub st_vpage: u64,
    pub st_ppage: usize,
    pub st_vpage2: u64,
    pub st_ppage2: usize,
}

impl BurstTlbRegs {
    #[inline(always)]
    pub const fn empty() -> Self {
        Self {
            pc_vpage: u64::MAX,
            pc_ppage: 0,
            ld_vpage: u64::MAX,
            ld_ppage: 0,
            ld_vpage2: u64::MAX,
            ld_ppage2: 0,
            st_vpage: u64::MAX,
            st_ppage: 0,
            st_vpage2: u64::MAX,
            st_ppage2: 0,
        }
    }
}

struct FastTlbCache {
    /// Monotonic counter bumped on every TLB mutation (used by `vr4300_jit` and idle spin checks).
    gen: u32,
    /// Generation stamped into `tags` and `ICache::pc_v2s_gen`; bumped only on full invalidations
    /// (ASID change, large `>16 KiB` or non-canonical entry mutation, or wrap). Small canonical
    /// `tlbwi`/`tlbwr` mutations evict only the affected 4 KiB page slots selectively.
    tag_gen: u32,
    tags: [Cell<u64>; FAST_SLOTS],
    vals: [Cell<u32>; FAST_SLOTS],
    burst: BurstTlbRegs,
    /// Bit `i` = 1 iff entry `i` has non-zero `entry_hi` or `page_mask` (can match `vpn2 != 0`).
    /// Maintained in O(1) on `tlbwi`/`tlbwr`.
    nonzero_mask: u32,
    /// Bit `i` = 1 iff entry `i` has `V = 1` on either `entry_lo0` or `entry_lo1`.
    valid_mask: u32,
    /// Performance hint (never serialized): true once a mapped TLB translation has succeeded
    /// while `valid_mask != 0`, routing KSEG0 bursts to `ram_burst_tlb` only for TLB-using games.
    mapped_used: Cell<bool>,
    /// Bit `i` = 1 iff entry `i` has a non-32-bit-canonical `entry_hi` (falls back to 64-bit compare).
    noncanon32_mask: u32,
    /// Precomputed 32-bit `(mask, key)` tables for 8-wide SIMD128 canonical TLB matching.
    mask32: [u32; ENTRIES],
    key32: [u32; ENTRIES],
}

impl FastTlbCache {
    fn new() -> Self {
        Self {
            gen: 1,
            tag_gen: 1,
            tags: std::array::from_fn(|_| Cell::new(0)),
            vals: std::array::from_fn(|_| Cell::new(0)),
            burst: BurstTlbRegs::empty(),
            nonzero_mask: 0,
            valid_mask: 0,
            mapped_used: Cell::new(false),
            noncanon32_mask: 0,
            mask32: [0xFFFF_E0FF; ENTRIES],
            key32: [0; ENTRIES],
        }
    }

    #[inline(always)]
    fn update_nonzero(&mut self, i: usize, e: &TlbEntry) {
        if e.entry_hi != 0 || e.page_mask != 0 {
            self.nonzero_mask |= 1u32 << i;
        } else {
            self.nonzero_mask &= !(1u32 << i);
        }
        if ((e.entry_lo0 | e.entry_lo1) & LO_V) != 0 {
            self.valid_mask |= 1u32 << i;
        } else {
            self.valid_mask &= !(1u32 << i);
        }
        let canon_hi = ((e.entry_hi as i32 as i64) as u64) & ENTRY_HI_MASK;
        if e.entry_hi == canon_hi {
            self.noncanon32_mask &= !(1u32 << i);
            let asid_m = if e.global { 0 } else { 0xFF };
            let m = (!e.page_mask & 0xFFFF_E000) | asid_m;
            self.mask32[i] = m;
            self.key32[i] = (e.entry_hi as u32) & m;
        } else {
            self.noncanon32_mask |= 1u32 << i;
            self.mask32[i] = 0;
            self.key32[i] = 1;
        }
    }

    fn rebuild_nonzero(&mut self, entries: &[TlbEntry; ENTRIES]) {
        self.nonzero_mask = 0;
        self.valid_mask = 0;
        self.noncanon32_mask = 0;
        for (i, e) in entries.iter().enumerate() {
            self.update_nonzero(i, e);
        }
    }

    #[inline(always)]
    fn bump_gen(&mut self) {
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.gen = 1;
        }
    }

    #[inline(always)]
    fn invalidate(&mut self) {
        self.burst = BurstTlbRegs::empty();
        self.bump_gen();
        self.tag_gen = self.tag_gen.wrapping_add(1);
        if self.tag_gen == 0 {
            self.tag_gen = 1;
            for t in &self.tags {
                t.set(0);
            }
        }
    }

    #[inline(always)]
    fn entry_small_range(e: &TlbEntry) -> Option<(u32, u32)> {
        if e.page_mask > PAGE_16K {
            return None;
        }
        let canon_hi = ((e.entry_hi as i32 as i64) as u64) & ENTRY_HI_MASK;
        if e.entry_hi != canon_hi {
            return None;
        }
        let base_vpn = ((e.entry_hi as u32) & !(e.page_mask | 0x1FFF)) >> 12;
        let pages = ((e.page_mask >> 13) + 1) * 2;
        Some((base_vpn, pages))
    }

    /// Selectively evict `old` and `new` 4 KiB slots when both are small canonical entries,
    /// avoiding full `FastTlbCache` and `ICache::pc_v2s_vpage` flushes on routine 4/16 KiB `TLBWR`.
    /// @ref LLP 0002#d1 [implements]
    #[inline]
    fn invalidate_entry(&mut self, old: &TlbEntry, new: &TlbEntry) -> Option<[(u32, u32); 2]> {
        let Some((old_vpn, old_pages_raw)) = Self::entry_small_range(old) else {
            self.invalidate();
            return None;
        };
        let Some((new_vpn, new_pages)) = Self::entry_small_range(new) else {
            self.invalidate();
            return None;
        };
        self.burst = BurstTlbRegs::empty();
        self.bump_gen();
        let old_pages = if ((old.entry_lo0 | old.entry_lo1) & LO_V) != 0 {
            old_pages_raw
        } else {
            0
        };
        for k in 0..old_pages {
            self.tags[Self::slot(old_vpn.wrapping_add(k))].set(0);
        }
        for k in 0..new_pages {
            self.tags[Self::slot(new_vpn.wrapping_add(k))].set(0);
        }
        Some([(old_vpn, old_pages), (new_vpn, new_pages)])
    }

    #[inline(always)]
    fn slot(vpn: u32) -> usize {
        ((vpn ^ (vpn >> 9)) as usize) & (FAST_SLOTS - 1)
    }
}

impl Clone for FastTlbCache {
    fn clone(&self) -> Self {
        let mut c = Self::new();
        c.nonzero_mask = self.nonzero_mask;
        c.valid_mask = self.valid_mask;
        c.mapped_used.set(self.mapped_used.get());
        c.noncanon32_mask = self.noncanon32_mask;
        c.mask32 = self.mask32;
        c.key32 = self.key32;
        c
    }
}

impl PartialEq for FastTlbCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for FastTlbCache {}

impl std::fmt::Debug for FastTlbCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FastTlbCache")
    }
}

/// The 32 entries plus every COP0 register TLB instructions and TLB faults
/// read or write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tlb {
    pub entries: [TlbEntry; ENTRIES],
    pub index: u32,
    pub wired: u32,
    pub entry_lo0: u64,
    pub entry_lo1: u64,
    pub context: u64,
    pub page_mask: u32,
    pub bad_vaddr: u64,
    pub entry_hi: u64,
    pub xcontext: u64,
    pub config: u32,
    pub ll_addr: u32,
    pub watch_lo: u32,
    pub tag_lo: u32,
    pub tag_hi: u32,
    pub ll_bit: bool,
    fast: FastTlbCache,
}

impl Default for Tlb {
    fn default() -> Self {
        Self::new()
    }
}

/// Sign-extend bit 31: 32-bit addressing mode.
fn canonical(vaddr: u64) -> u64 {
    vaddr as u32 as i32 as i64 as u64
}

impl Tlb {
    /// Reset state: every entry zero (V = 0 on both pages, so nothing
    /// translates), Wired 0, Config [`CONFIG_RESET`], everything else 0.
    /// Real hardware leaves the entries and most of these registers
    /// undefined at reset; zero is the deterministic choice.
    pub fn new() -> Self {
        Tlb {
            entries: [TlbEntry::default(); ENTRIES],
            index: 0,
            wired: 0,
            entry_lo0: 0,
            entry_lo1: 0,
            context: 0,
            page_mask: 0,
            bad_vaddr: 0,
            entry_hi: 0,
            xcontext: 0,
            config: CONFIG_RESET,
            ll_addr: 0,
            watch_lo: 0,
            tag_lo: 0,
            tag_hi: 0,
            ll_bit: false,
            fast: FastTlbCache::new(),
        }
    }

    /// Random after `steps` decrements since reset or the last Wired write
    /// (both set Random to 31; the VR4300 decrements it once per
    /// instruction cycle). The caller keeps that count.
    ///
    /// - Wired <= 31: Random counts 31, 30, ..., Wired, 31, ... so
    ///   `31 - steps % (32 - wired)`.
    /// - Wired >= 32 (a 6-bit field, so up to 63): Wired never equals Random
    ///   and the counter just wraps through 31..=0: `31 - steps % 32`.
    pub fn random(&self, steps: u64) -> u32 {
        let wired = (self.wired & WIRED_MASK) as u64;
        let span = if wired <= 31 { 32 - wired } else { 32 };
        (31 - steps % span) as u32
    }

    /// Read a COP0 register this module owns, raw (32-bit registers
    /// zero-extended). `steps` is only used for Random (see [`Tlb::random`]).
    pub fn read_reg(&self, reg: u32, steps: u64) -> Option<u64> {
        Some(match reg {
            INDEX => self.index as u64,
            RANDOM => self.random(steps) as u64,
            ENTRY_LO0 => self.entry_lo0,
            ENTRY_LO1 => self.entry_lo1,
            CONTEXT => self.context,
            PAGE_MASK => self.page_mask as u64,
            WIRED => self.wired as u64,
            BAD_VADDR => self.bad_vaddr,
            ENTRY_HI => self.entry_hi,
            PRID => PRID_VR4300 as u64,
            CONFIG => self.config as u64,
            LL_ADDR => self.ll_addr as u64,
            WATCH_LO => self.watch_lo as u64,
            WATCH_HI | PARITY_ERROR | CACHE_ERROR => 0,
            XCONTEXT => self.xcontext,
            TAG_LO => self.tag_lo as u64,
            TAG_HI => self.tag_hi as u64,
            _ => return None,
        })
    }

    /// Write a COP0 register this module owns, keeping only the bits the
    /// hardware stores. Random, PRId and BadVAddr are read-only (the write is
    /// accepted and dropped), as is TagHi. Returns false for any register
    /// this module does not own. Pass MTC0 values sign-extended, as the
    /// hardware sees them.
    ///
    /// A Wired write also resets Random to 31: the caller must restart the
    /// step count it passes to [`Tlb::random`].
    pub fn write_reg(&mut self, reg: u32, val: u64) -> bool {
        match reg {
            INDEX => self.index = val as u32 & INDEX_MASK,
            RANDOM | PRID | BAD_VADDR | WATCH_HI | PARITY_ERROR | CACHE_ERROR | TAG_HI => {}
            ENTRY_LO0 => self.entry_lo0 = val & ENTRY_LO_MASK,
            ENTRY_LO1 => self.entry_lo1 = val & ENTRY_LO_MASK,
            CONTEXT => self.context = (val & CONTEXT_PTE_BASE) | (self.context & CONTEXT_BAD_VPN2),
            PAGE_MASK => self.page_mask = val as u32 & PAGE_MASK_BITS,
            WIRED => self.wired = val as u32 & WIRED_MASK,
            ENTRY_HI => {
                let next = val & ENTRY_HI_MASK;
                if (next & ENTRY_HI_ASID) != (self.entry_hi & ENTRY_HI_ASID) {
                    self.fast.invalidate();
                }
                self.entry_hi = next;
            }
            CONFIG => {
                self.config = (val as u32 & CONFIG_WRITABLE) | (self.config & !CONFIG_WRITABLE)
            }
            LL_ADDR => self.ll_addr = val as u32,
            WATCH_LO => self.watch_lo = val as u32 & WATCH_LO_MASK,
            XCONTEXT => {
                self.xcontext = (val & XCONTEXT_PTE_BASE) | (self.xcontext & XCONTEXT_R_BAD_VPN2)
            }
            TAG_LO => self.tag_lo = val as u32 & TAG_LO_MASK,
            _ => return false,
        }
        true
    }

    /// TLBR: load PageMask, EntryHi, EntryLo0 and EntryLo1 from entry
    /// `Index & 31`. EntryHi takes the entry's ASID (the current one is
    /// replaced) and both EntryLo G bits read the entry's global bit.
    pub fn tlbr(&mut self) {
        let e = self.entries[(self.index & 31) as usize];
        let g = e.global as u64;
        if (e.entry_hi & ENTRY_HI_ASID) != (self.entry_hi & ENTRY_HI_ASID) {
            self.fast.invalidate();
        }
        self.page_mask = e.page_mask;
        self.entry_hi = e.entry_hi;
        self.entry_lo0 = e.entry_lo0 | g;
        self.entry_lo1 = e.entry_lo1 | g;
    }

    fn entry_from_regs(&self) -> TlbEntry {
        let page_mask = self.page_mask & PAGE_MASK_BITS;
        TlbEntry {
            page_mask,
            entry_hi: self.entry_hi & ENTRY_HI_MASK & !(page_mask as u64),
            entry_lo0: self.entry_lo0 & ENTRY_LO_STORED,
            entry_lo1: self.entry_lo1 & ENTRY_LO_STORED,
            global: self.entry_lo0 & LO_G != 0 && self.entry_lo1 & LO_G != 0,
        }
    }

    /// TLBWI: write entry `Index & 31` from the registers. The entry is
    /// global only if both EntryLo G bits are set; VPN2 bits under PageMask
    /// are cleared, so TLBR does not give them back.
    pub fn tlbwi(&mut self) {
        let i = (self.index & 31) as usize;
        let e = self.entry_from_regs();
        self.entries[i] = e;
        self.fast.update_nonzero(i, &e);
        self.fast.invalidate();
    }

    /// TLBWI with selective `FastTlbCache` eviction; returns `Some([(old_vpn, old_pages),
    /// (new_vpn, new_pages)])` when the caller must evict those 4 KiB pages from its own
    /// virtual-PC cache instead of observing a `v2s_flush_gen()` bump.
    pub fn tlbwi_selective(&mut self) -> Option<[(u32, u32); 2]> {
        let i = (self.index & 31) as usize;
        let old = self.entries[i];
        let e = self.entry_from_regs();
        self.entries[i] = e;
        self.fast.update_nonzero(i, &e);
        self.fast.invalidate_entry(&old, &e)
    }

    /// TLBWR: as TLBWI into entry Random (see [`Tlb::random`]).
    pub fn tlbwr(&mut self, steps: u64) {
        let i = (self.random(steps) & 31) as usize;
        let e = self.entry_from_regs();
        self.entries[i] = e;
        self.fast.update_nonzero(i, &e);
        self.fast.invalidate();
    }

    /// TLBWR with selective `FastTlbCache` eviction (see [`Tlb::tlbwi_selective`]).
    pub fn tlbwr_selective(&mut self, steps: u64) -> Option<[(u32, u32); 2]> {
        let i = (self.random(steps) & 31) as usize;
        let old = self.entries[i];
        let e = self.entry_from_regs();
        self.entries[i] = e;
        self.fast.update_nonzero(i, &e);
        self.fast.invalidate_entry(&old, &e)
    }

    /// TLBP: find the entry matching EntryHi (R, VPN2 under the entry's
    /// PageMask, and ASID unless global). A hit sets Index to it with P = 0;
    /// a miss sets Index to P alone (the manual leaves the index field
    /// undefined). With several matches the lowest index wins.
    pub fn tlbp(&mut self) {
        let hi = self.entry_hi;
        self.index = match self.entries.iter().position(|e| e.matches(hi)) {
            Some(i) => i as u32,
            None => INDEX_P,
        };
    }

    /// True if at least one TLB entry is valid (`V = 1`) and mapped translation has been used.
    #[inline(always)]
    pub fn has_active_mappings(&self) -> bool {
        self.fast.valid_mask != 0 && self.fast.mapped_used.get()
    }

    /// Read the cached 4-entry burst TLB page registers (automatically cleared on any TLB mutation).
    #[inline(always)]
    pub fn burst_regs(&self) -> BurstTlbRegs {
        self.fast.burst
    }

    /// Lightweight read of only the cached PC virtual/physical page pair (avoids copying `BurstTlbRegs`).
    #[inline(always)]
    pub fn pc_burst_page(&self) -> (u64, usize) {
        (self.fast.burst.pc_vpage, self.fast.burst.pc_ppage)
    }

    /// Monotonic generation bumped on every TLB mutation (0 never returned).
    #[inline(always)]
    pub fn cache_gen(&self) -> u32 {
        self.fast.gen
    }

    /// Monotonic generation bumped only on full TLB cache invalidations (0 never returned).
    #[inline(always)]
    pub fn v2s_flush_gen(&self) -> u32 {
        self.fast.tag_gen
    }

    /// Save updated 4-entry burst TLB page registers back into the derived cache.
    #[inline(always)]
    pub fn set_burst_regs(&mut self, regs: BurstTlbRegs) {
        self.fast.burst = regs;
    }

    /// Map a virtual address to a 32-bit physical one. KSEG0 and KSEG1
    /// (`0x8000_0000..=0xBFFF_FFFF`) map directly to their low 29 bits;
    /// KUSEG, KSSEG and KSEG3 go through the TLB. With several matching
    /// entries the lowest index wins (the hardware result is undefined).
    #[inline]
    pub fn translate(&self, vaddr: u64, is_write: bool) -> Result<u32, TlbError> {
        let va = canonical(vaddr);
        if (0xFFFF_FFFF_8000_0000..=0xFFFF_FFFF_BFFF_FFFF).contains(&va) {
            return Ok(va as u32 & 0x1FFF_FFFF);
        }
        self.translate_mapped_canonical(va, is_write)
    }

    /// Translate an already-canonical (`sext32(va) == va`), non-KSEG0/KSEG1 virtual address.
    #[inline]
    pub fn translate_mapped_canonical(&self, va: u64, is_write: bool) -> Result<u32, TlbError> {
        let vpn = (va as u32) >> 12;
        let slot = FastTlbCache::slot(vpn);
        let tag = (u64::from(self.fast.tag_gen) << 20) | u64::from(vpn);
        if self.fast.tags[slot].get() == tag {
            let v = self.fast.vals[slot].get();
            if !is_write || (v & 1) != 0 {
                return Ok((v & !0xFFF) | (va as u32 & 0xFFF));
            }
            return Err(TlbError::Modified);
        }
        self.translate_miss(va, slot, tag, is_write)
    }

    #[inline(never)]
    fn translate_miss(&self, va: u64, slot: usize, tag: u64, is_write: bool) -> Result<u32, TlbError> {
        let hi_vpn2 = va & ENTRY_HI_VPN2_R;
        let e = {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            let simd_res: Option<Option<&TlbEntry>> =
                if self.fast.noncanon32_mask == 0 && va == (va as i32 as i64) as u64 {
                use core::arch::wasm32::*;
                let hi32 = ((va as u32) & 0xFFFF_E000) | ((self.entry_hi as u32) & 0xFF);
                let q = i32x4_splat(hi32 as i32);
                let mp = self.fast.mask32.as_ptr();
                let kp = self.fast.key32.as_ptr();
                let active = if hi_vpn2 != 0 {
                    self.fast.nonzero_mask
                } else {
                    u32::MAX
                };
                let mut found = None;
                let mut g = 0usize;
                while g < ENTRIES {
                    if ((active >> g) & 0xFF) != 0 {
                        // SAFETY: `g <= 24`, `mask32` and `key32` have 32 `u32` elements.
                        let (bm0, bm1) = unsafe {
                            let m0 = v128_load(mp.add(g).cast::<v128>());
                            let k0 = v128_load(kp.add(g).cast::<v128>());
                            let m1 = v128_load(mp.add(g + 4).cast::<v128>());
                            let k1 = v128_load(kp.add(g + 4).cast::<v128>());
                            (
                                i32x4_bitmask(i32x4_eq(v128_and(q, m0), k0)),
                                i32x4_bitmask(i32x4_eq(v128_and(q, m1), k1)),
                            )
                        };
                        let bm = bm0 | (bm1 << 4);
                        if bm != 0 {
                            found = Some(&self.entries[g + bm.trailing_zeros() as usize]);
                            break;
                        }
                    }
                    g += 8;
                }
                Some(found)
            } else {
                None
            };
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            let simd_res: Option<Option<&TlbEntry>> = None;

            if let Some(found) = simd_res {
                match found {
                    Some(e) => e,
                    None => return Err(TlbError::Refill { write: is_write }),
                }
            } else {
                let hi = hi_vpn2 | (self.entry_hi & ENTRY_HI_ASID);
                if hi_vpn2 != 0 {
                    let mut mask = self.fast.nonzero_mask;
                    let mut found = None;
                    while mask != 0 {
                        let i = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if self.entries[i].matches(hi) {
                            found = Some(&self.entries[i]);
                            break;
                        }
                    }
                    match found {
                        Some(e) => e,
                        None => return Err(TlbError::Refill { write: is_write }),
                    }
                } else {
                    match self.entries.iter().find(|e| e.matches(hi)) {
                        Some(e) => e,
                        None => return Err(TlbError::Refill { write: is_write }),
                    }
                }
            }
        };
        let offset = e.offset_mask();
        let lo = if va & (offset + 1) != 0 {
            e.entry_lo1
        } else {
            e.entry_lo0
        };
        if lo & LO_V == 0 {
            return Err(TlbError::Invalid { write: is_write });
        }
        // PFN bits that fall inside a large page's offset are ignored, and
        // PFN bits above physical address bit 31 do not exist.
        let base = ((lo >> 6) << 12) & !offset;
        let phys = (base | (va & offset)) as u32;
        let dirty_bit = u32::from(lo & LO_D != 0);
        self.fast.tags[slot].set(tag);
        self.fast.vals[slot].set((phys & !0xFFF) | dirty_bit);
        if is_write && dirty_bit == 0 {
            return Err(TlbError::Modified);
        }
        self.fast.mapped_used.set(true);
        Ok(phys)
    }

    /// Set the registers every TLB fault (Refill, Invalid, Modified) sets:
    /// BadVAddr = the address, EntryHi = its R and VPN2 with the current
    /// ASID kept, Context.BadVPN2 = address bits 31..13, XContext.R and
    /// BadVPN2 = address bits 63..62 and 39..13. PTEBase fields are kept.
    pub fn populate_miss_regs(&mut self, vaddr: u64) {
        let va = canonical(vaddr);
        self.bad_vaddr = va;
        self.entry_hi = (va & ENTRY_HI_VPN2_R) | (self.entry_hi & ENTRY_HI_ASID);
        self.context = (self.context & CONTEXT_PTE_BASE) | ((va >> 9) & CONTEXT_BAD_VPN2);
        self.xcontext = (self.xcontext & XCONTEXT_PTE_BASE)
            | (((va >> 62) & 3) << 31)
            | ((va >> 9) & 0x7FFF_FFF0);
    }

    /// Checkpoint: 32 entries (PageMask, EntryHi, EntryLo0, EntryLo1, G)
    /// then Index, Wired, EntryLo0, EntryLo1, Context, PageMask, BadVAddr,
    /// EntryHi, XContext, Config, LLAddr, TagLo, TagHi, LLbit. Big endian.
    #[inline(never)]
    pub fn to_bytes(&self) -> [u8; STATE_BYTES] {
        let mut out = [0u8; STATE_BYTES];
        let mut at = encode_entries(&self.entries, &mut out);
        let mut put = |b: &[u8]| {
            out[at..at + b.len()].copy_from_slice(b);
            at += b.len();
        };
        put(&self.index.to_be_bytes());
        put(&self.wired.to_be_bytes());
        put(&self.entry_lo0.to_be_bytes());
        put(&self.entry_lo1.to_be_bytes());
        put(&self.context.to_be_bytes());
        put(&self.page_mask.to_be_bytes());
        put(&self.bad_vaddr.to_be_bytes());
        put(&self.entry_hi.to_be_bytes());
        put(&self.xcontext.to_be_bytes());
        put(&self.config.to_be_bytes());
        put(&self.ll_addr.to_be_bytes());
        put(&self.watch_lo.to_be_bytes());
        put(&self.tag_lo.to_be_bytes());
        put(&self.tag_hi.to_be_bytes());
        put(&[self.ll_bit as u8]);
        out
    }

    /// Restore a checkpoint. Refuses a wrong length, a bool byte other than
    /// 0 or 1, and any bit the hardware could not have stored.
    #[inline(never)]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != STATE_BYTES {
            return None;
        }
        let mut r = Reader { bytes, at: 0 };
        let mut t = Tlb::new();
        if !decode_entries(&mut r, &mut t.entries) {
            return None;
        }
        t.index = r.u32();
        t.wired = r.u32();
        t.entry_lo0 = r.u64();
        t.entry_lo1 = r.u64();
        t.context = r.u64();
        t.page_mask = r.u32();
        t.bad_vaddr = r.u64();
        t.entry_hi = r.u64();
        t.xcontext = r.u64();
        t.config = r.u32();
        t.ll_addr = r.u32();
        t.watch_lo = r.u32();
        t.tag_lo = r.u32();
        t.tag_hi = r.u32();
        t.ll_bit = r.bool()?;
        let ok = t.index & !INDEX_MASK == 0
            && t.wired & !WIRED_MASK == 0
            && t.entry_lo0 & !ENTRY_LO_MASK == 0
            && t.entry_lo1 & !ENTRY_LO_MASK == 0
            && t.context & !(CONTEXT_PTE_BASE | CONTEXT_BAD_VPN2) == 0
            && t.page_mask & !PAGE_MASK_BITS == 0
            && t.entry_hi & !ENTRY_HI_MASK == 0
            && t.xcontext & !(XCONTEXT_PTE_BASE | XCONTEXT_R_BAD_VPN2) == 0
            && t.config & !CONFIG_WRITABLE == CONFIG_RESET & !CONFIG_WRITABLE
            && t.watch_lo & !WATCH_LO_MASK == 0
            && t.tag_lo & !TAG_LO_MASK == 0
            && t.tag_hi == 0;
        if ok {
            t.fast.rebuild_nonzero(&t.entries);
            Some(t)
        } else {
            None
        }
    }

    /// FNV-1a 64 over [`Tlb::to_bytes`], starting from `seed`.
    #[inline(never)]
    pub fn hash_into(&self, seed: u64) -> u64 {
        crate::fnv(seed, &self.to_bytes())
    }
}

#[inline(never)]
fn encode_entries(entries: &[TlbEntry], out: &mut [u8]) -> usize {
    let mut at = 0;
    for e in entries {
        out[at..at + 4].copy_from_slice(&e.page_mask.to_be_bytes());
        out[at + 4..at + 12].copy_from_slice(&e.entry_hi.to_be_bytes());
        out[at + 12..at + 20].copy_from_slice(&e.entry_lo0.to_be_bytes());
        out[at + 20..at + 28].copy_from_slice(&e.entry_lo1.to_be_bytes());
        out[at + 28] = e.global as u8;
        at += 29;
    }
    at
}

#[inline(never)]
fn decode_entries(r: &mut Reader<'_>, entries: &mut [TlbEntry]) -> bool {
    for e in entries.iter_mut() {
        let page_mask = r.u32();
        let entry_hi = r.u64();
        let entry_lo0 = r.u64();
        let entry_lo1 = r.u64();
        let Some(global) = r.bool() else {
            return false;
        };
        *e = TlbEntry {
            page_mask,
            entry_hi,
            entry_lo0,
            entry_lo1,
            global,
        };
        if !e.valid_stored() {
            return false;
        }
    }
    true
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    #[inline(never)]
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let mut b = [0u8; N];
        b.copy_from_slice(&self.bytes[self.at..self.at + N]);
        self.at += N;
        b
    }
    fn u32(&mut self) -> u32 {
        u32::from_be_bytes(self.take())
    }
    fn u64(&mut self) -> u64 {
        u64::from_be_bytes(self.take())
    }
    fn bool(&mut self) -> Option<bool> {
        match self.take::<1>()[0] {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sext(v: u32) -> u64 {
        v as i32 as i64 as u64
    }

    /// EntryLo for physical page `pa` (4 KiB units) with the given flags.
    fn lo(pa: u32, flags: u64) -> u64 {
        ((pa as u64 >> 12) << 6) | flags
    }

    /// Write entry `i` through the registers, as software does.
    fn write(t: &mut Tlb, i: u32, mask: u32, hi: u64, lo0: u64, lo1: u64) {
        assert!(t.write_reg(INDEX, i as u64));
        assert!(t.write_reg(PAGE_MASK, mask as u64));
        assert!(t.write_reg(ENTRY_HI, hi));
        assert!(t.write_reg(ENTRY_LO0, lo0));
        assert!(t.write_reg(ENTRY_LO1, lo1));
        t.tlbwi();
    }

    const VD: u64 = LO_V | LO_D;

    #[test]
    fn state_bytes_is_fixed() {
        assert_eq!(ENTRY_BYTES, 29);
        assert_eq!(REG_BYTES, 81);
        assert_eq!(STATE_BYTES, 32 * 29 + 81);
    }

    #[test]
    fn reset_values() {
        let t = Tlb::new();
        assert_eq!(t.read_reg(PRID, 0), Some(0x0B22));
        assert_eq!(t.read_reg(CONFIG, 0), Some(0x7006_E463));
        assert_eq!(t.read_reg(WIRED, 0), Some(0));
        assert_eq!(t.read_reg(RANDOM, 0), Some(31));
        assert_eq!(t, Tlb::default());
        // Nothing translates: every entry has V = 0 and matches only page 0
        // of ASID 0, which comes back Invalid rather than Refill.
        assert_eq!(
            t.translate(0x1000, false),
            Err(TlbError::Invalid { write: false })
        );
        assert_eq!(
            t.translate(0x4000_0000, false),
            Err(TlbError::Refill { write: false })
        );
    }

    #[test]
    fn every_page_size_even_odd_and_boundaries() {
        for (n, &mask) in PAGE_SIZES.iter().enumerate() {
            let size = ((mask >> 1) | 0xFFF) as u64 + 1;
            assert_eq!(size, 4096 << (2 * n), "page size for mask {mask:#x}");
            let mut t = Tlb::new();
            // A virtual pair base aligned to 2 * size, physical pages apart.
            let va = 0x4000_0000u64 & !(2 * size - 1);
            let pa0 = 0x0100_0000u32 & !(size as u32 - 1);
            let pa1 = 0x0200_0000u32 & !(size as u32 - 1);
            write(&mut t, 5, mask, va | 0x22, lo(pa0, VD), lo(pa1, VD));
            assert!(t.write_reg(ENTRY_HI, 0x22));
            for off in [0, 1, 0xFFF, size / 2, size - 1] {
                assert_eq!(t.translate(va + off, false), Ok(pa0 + off as u32));
                assert_eq!(t.translate(va + size + off, true), Ok(pa1 + off as u32));
            }
            // One byte either side of the pair misses.
            assert_eq!(
                t.translate(va + 2 * size, false),
                Err(TlbError::Refill { write: false })
            );
            assert_eq!(
                t.translate(va - 1, true),
                Err(TlbError::Refill { write: true })
            );
        }
    }

    #[test]
    fn large_page_ignores_pfn_bits_inside_the_offset() {
        let mut t = Tlb::new();
        // A 16 KiB page whose PFN has its low bit set (not 16 KiB aligned).
        write(
            &mut t,
            0,
            PAGE_16K,
            0x8000,
            lo(0x0010_1000, VD),
            lo(0x0020_0000, VD),
        );
        assert_eq!(t.translate(0x8123, false), Ok(0x0010_0123));
        assert_eq!(t.translate(0xC000, false), Ok(0x0020_0000));
    }

    #[test]
    fn asid_and_global() {
        let mut t = Tlb::new();
        write(
            &mut t,
            1,
            PAGE_4K,
            0x0040_0000 | 0x05,
            lo(0x0030_0000, VD),
            lo(0x0030_1000, VD),
        );
        t.write_reg(ENTRY_HI, 0x05);
        assert_eq!(t.translate(0x0040_0010, false), Ok(0x0030_0010));
        t.write_reg(ENTRY_HI, 0x06);
        assert_eq!(
            t.translate(0x0040_0010, false),
            Err(TlbError::Refill { write: false })
        );

        // Global needs G in both EntryLo registers.
        write(
            &mut t,
            2,
            PAGE_4K,
            0x0050_0000 | 0x05,
            lo(0x0040_0000, VD | LO_G),
            lo(0x0040_1000, VD),
        );
        assert!(!t.entries[2].global);
        t.write_reg(ENTRY_HI, 0x06);
        assert_eq!(
            t.translate(0x0050_0000, false),
            Err(TlbError::Refill { write: false })
        );
        write(
            &mut t,
            2,
            PAGE_4K,
            0x0050_0000 | 0x05,
            lo(0x0040_0000, VD | LO_G),
            lo(0x0040_1000, VD | LO_G),
        );
        assert!(t.entries[2].global);
        t.write_reg(ENTRY_HI, 0x06);
        assert_eq!(t.translate(0x0050_0000, false), Ok(0x0040_0000));
        assert_eq!(t.translate(0x0050_1004, true), Ok(0x0040_1004));
        t.write_reg(ENTRY_HI, 0xFF);
        assert_eq!(t.translate(0x0050_1004, false), Ok(0x0040_1004));
    }

    #[test]
    fn refill_invalid_modified() {
        let mut t = Tlb::new();
        write(
            &mut t,
            3,
            PAGE_4K,
            0x1000_0000,
            lo(0x1000, LO_V),
            lo(0x2000, 0),
        );
        assert_eq!(t.translate(0x1000_0000, false), Ok(0x1000));
        assert_eq!(t.translate(0x1000_0000, true), Err(TlbError::Modified));
        assert_eq!(
            t.translate(0x1000_1000, false),
            Err(TlbError::Invalid { write: false })
        );
        assert_eq!(
            t.translate(0x1000_1000, true),
            Err(TlbError::Invalid { write: true })
        );
        assert_eq!(
            t.translate(0x1000_2000, true),
            Err(TlbError::Refill { write: true })
        );

        assert_eq!(TlbError::Refill { write: false }.exc_code(), EXC_TLBL);
        assert_eq!(TlbError::Refill { write: true }.exc_code(), EXC_TLBS);
        assert_eq!(TlbError::Invalid { write: false }.exc_code(), EXC_TLBL);
        assert_eq!(TlbError::Invalid { write: true }.exc_code(), EXC_TLBS);
        assert_eq!(TlbError::Modified.exc_code(), EXC_MOD);
        assert!(TlbError::Refill { write: true }.uses_refill_vector(false));
        assert!(!TlbError::Refill { write: true }.uses_refill_vector(true));
        assert!(!TlbError::Invalid { write: false }.uses_refill_vector(false));
        assert!(!TlbError::Modified.uses_refill_vector(false));
    }

    #[test]
    fn populate_miss_regs_bits() {
        let mut t = Tlb::new();
        t.write_reg(CONTEXT, 0xFFFF_FFFF_8040_0000 | 0x7F_FFFF);
        t.write_reg(XCONTEXT, 0x1234_5678_0000_0000 | 0x1_FFFF_FFFF);
        t.write_reg(ENTRY_HI, 0x0000_0000_0000_2042);
        assert_eq!(t.context, 0xFFFF_FFFF_8000_0000);
        assert_eq!(t.xcontext, 0x1234_5678_0000_0000);
        assert_eq!(t.entry_hi, 0x2042);

        t.populate_miss_regs(0x7F12_3456);
        assert_eq!(t.bad_vaddr, 0x7F12_3456);
        assert_eq!(t.entry_hi, 0x7F12_2042);
        assert_eq!(t.context, 0xFFFF_FFFF_8000_0000 | (0x7F12_2000 >> 9));
        assert_eq!(t.context & CONTEXT_BAD_VPN2, 0x3F_8910);
        assert_eq!(t.xcontext, 0x1234_5678_0000_0000 | (0x7F12_2000 >> 9));

        // A kernel address arrives sign-extended (or is made so).
        t.populate_miss_regs(0xE000_1FFC);
        assert_eq!(t.bad_vaddr, 0xFFFF_FFFF_E000_1FFC);
        assert_eq!(t.entry_hi, 0xC000_00FF_E000_0042);
        assert_eq!(t.context & CONTEXT_BAD_VPN2, 0x70_0000);
        assert_eq!(t.context & CONTEXT_PTE_BASE, 0xFFFF_FFFF_8000_0000);
        assert_eq!(
            t.xcontext,
            0x1234_5678_0000_0000 | (3 << 31) | (0xFF_E000_0000 >> 9)
        );
        // The registers written read back with the same bits.
        assert_eq!(t.read_reg(BAD_VADDR, 0), Some(0xFFFF_FFFF_E000_1FFC));
        assert!(t.write_reg(BAD_VADDR, 0));
        assert_eq!(t.bad_vaddr, 0xFFFF_FFFF_E000_1FFC);
    }

    #[test]
    fn miss_regs_feed_tlbwr_refill_handler() {
        // A refill handler copies EntryHi as set by the fault and writes a
        // random entry; the retried access must then hit.
        let mut t = Tlb::new();
        t.write_reg(ENTRY_HI, 0x09);
        t.write_reg(WIRED, 4);
        let va = 0x0012_3458;
        let err = t.translate(va, false).unwrap_err();
        assert_eq!(err, TlbError::Refill { write: false });
        t.populate_miss_regs(va);
        t.write_reg(PAGE_MASK, PAGE_4K as u64);
        t.write_reg(ENTRY_LO0, lo(0x0070_0000, VD));
        t.write_reg(ENTRY_LO1, lo(0x0071_0000, VD));
        t.tlbwr(3);
        assert_eq!(t.random(3), 28);
        assert_eq!(t.entries[28].entry_hi, 0x0012_2009);
        assert_eq!(t.translate(va, false), Ok(0x0071_0458));
    }

    #[test]
    fn tlbr_tlbwi_round_trip_and_entry_hi_masking() {
        let mut t = Tlb::new();
        // VPN2 bits under a 64 KiB mask (bits 16..13) are dropped, as are
        // fill bits and bits 12..8.
        let hi = 0xC000_00FF_C001_F0FFu64 | 0x3F00_0000_0000_0000;
        write(
            &mut t,
            9,
            PAGE_64K | 0xFE00_1FFF,
            hi,
            0xFFFF_FFFF_FFFF_FFFF,
            lo(0x8000, LO_V | LO_G),
        );
        assert_eq!(t.page_mask, PAGE_64K);
        assert_eq!(t.entry_hi, 0xC000_00FF_C001_E0FF);
        let e = t.entries[9];
        assert_eq!(e.page_mask, PAGE_64K);
        assert_eq!(e.entry_hi, 0xC000_00FF_C000_00FF);
        assert_eq!(e.entry_lo0, 0x3FFF_FFFE);
        assert_eq!(e.entry_lo1, lo(0x8000, LO_V));
        assert!(e.global);

        let mut r = Tlb::new();
        r.entries = t.entries;
        r.write_reg(INDEX, 9 | 0x40);
        assert_eq!(r.index, 9);
        r.tlbr();
        assert_eq!(r.page_mask, PAGE_64K);
        assert_eq!(r.entry_hi, 0xC000_00FF_C000_00FF);
        assert_eq!(r.entry_lo0, 0x3FFF_FFFF);
        assert_eq!(r.entry_lo1, lo(0x8000, LO_V | LO_G));

        // A non-global entry reads back G = 0 in both, even if one was set.
        write(
            &mut t,
            10,
            PAGE_4K,
            0x1000_2000 | 0x33,
            lo(0x1000, VD | LO_G),
            lo(0x2000, VD),
        );
        t.write_reg(INDEX, 10);
        t.write_reg(ENTRY_HI, 0);
        t.tlbr();
        assert_eq!(t.entry_hi, 0x1000_2033);
        assert_eq!(t.entry_lo0, lo(0x1000, VD));
        assert_eq!(t.entry_lo1, lo(0x2000, VD));
    }

    #[test]
    fn tlbp_hit_miss_asid_global_and_mask() {
        let mut t = Tlb::new();
        write(
            &mut t,
            7,
            PAGE_16K,
            0x2000_8000 | 0x11,
            lo(0x1000, VD),
            lo(0x5000, VD),
        );
        write(
            &mut t,
            12,
            PAGE_4K,
            0x3000_0000 | 0x44,
            lo(0, VD | LO_G),
            lo(0, VD | LO_G),
        );

        // Probes compare VPN2 under the entry's mask: any address in the pair.
        t.write_reg(ENTRY_HI, 0x2000_E000 | 0x11);
        t.tlbp();
        assert_eq!(t.index, 7);
        t.write_reg(ENTRY_HI, 0x2000_E000 | 0x12);
        t.tlbp();
        assert_eq!(t.index, INDEX_P);
        assert_eq!(t.read_reg(INDEX, 0), Some(0x8000_0000));
        // Global ignores ASID.
        t.write_reg(ENTRY_HI, 0x3000_0000 | 0x99);
        t.tlbp();
        assert_eq!(t.index, 12);
        // Region bits count: same VPN2 in kernel space misses.
        t.write_reg(ENTRY_HI, sext(0xD000_0000) | 0x44);
        t.write_reg(ENTRY_HI, (sext(0xD000_0000) & !0xFFFF_FFFF) | 0x3000_0044);
        t.tlbp();
        assert_eq!(t.index, INDEX_P);
        // Probe then TLBWI replaces the matching entry (the usual idiom).
        t.write_reg(ENTRY_HI, 0x2000_8000 | 0x11);
        t.tlbp();
        t.write_reg(PAGE_MASK, PAGE_16K as u64);
        t.write_reg(ENTRY_LO0, lo(0x9000, VD));
        t.write_reg(ENTRY_LO1, lo(0xD000, VD));
        t.tlbwi();
        assert_eq!(t.translate(0x2000_8004, false), Ok(0x8004));
    }

    #[test]
    fn duplicate_entries_lowest_index_wins() {
        let mut t = Tlb::new();
        write(&mut t, 20, PAGE_4K, 0x0060_0000, lo(0x2000, VD), 0);
        write(&mut t, 4, PAGE_4K, 0x0060_0000, lo(0x1000, VD), 0);
        t.write_reg(ENTRY_HI, 0);
        assert_eq!(t.translate(0x0060_0000, false), Ok(0x1000));
        t.write_reg(ENTRY_HI, 0x0060_0000);
        t.tlbp();
        assert_eq!(t.index, 4);
    }

    #[test]
    fn random_and_wired_bounds() {
        let mut t = Tlb::new();
        let seq: Vec<u32> = (0..34).map(|s| t.random(s)).collect();
        assert_eq!(seq[0], 31);
        assert_eq!(seq[31], 0);
        assert_eq!(seq[32], 31);
        t.write_reg(WIRED, 30);
        let seq: Vec<u32> = (0..5).map(|s| t.random(s)).collect();
        assert_eq!(seq, [31, 30, 31, 30, 31]);
        t.write_reg(WIRED, 31);
        assert!((0..10).all(|s| t.random(s) == 31));
        for wired in 0..64u64 {
            t.write_reg(WIRED, wired);
            for s in 0..200 {
                let r = t.random(s);
                assert!(r <= 31);
                if wired <= 31 {
                    assert!(r as u64 >= wired);
                }
            }
        }
        t.write_reg(WIRED, 40);
        assert_eq!(t.wired, 40);
        assert_eq!(t.random(31), 0);
        assert_eq!(t.random(32), 31);
        t.write_reg(WIRED, 0x1C5);
        assert_eq!(t.wired, 5);

        // TLBWR never touches wired entries.
        t.write_reg(WIRED, 8);
        t.write_reg(ENTRY_LO0, lo(0, LO_V));
        for s in 0..100 {
            t.write_reg(ENTRY_HI, (s + 1) << 13);
            t.tlbwr(s);
        }
        assert!(t.entries[..8].iter().all(|e| *e == TlbEntry::default()));
        assert!(t.entries[8..].iter().all(|e| e.entry_lo0 == LO_V));
    }

    #[test]
    fn register_masks() {
        let mut t = Tlb::new();
        let all = u64::MAX;
        for reg in [
            INDEX, ENTRY_LO0, ENTRY_LO1, CONTEXT, PAGE_MASK, WIRED, ENTRY_HI, CONFIG, LL_ADDR,
            XCONTEXT, TAG_LO, TAG_HI,
        ] {
            assert!(t.write_reg(reg, all));
        }
        assert_eq!(t.read_reg(INDEX, 0), Some(0x8000_003F));
        assert_eq!(t.read_reg(ENTRY_LO0, 0), Some(0x3FFF_FFFF));
        assert_eq!(t.read_reg(ENTRY_LO1, 0), Some(0x3FFF_FFFF));
        assert_eq!(t.read_reg(CONTEXT, 0), Some(0xFFFF_FFFF_FF80_0000));
        assert_eq!(t.read_reg(PAGE_MASK, 0), Some(0x01FF_E000));
        assert_eq!(t.read_reg(WIRED, 0), Some(0x3F));
        assert_eq!(t.read_reg(ENTRY_HI, 0), Some(0xC000_00FF_FFFF_E0FF));
        assert_eq!(t.read_reg(CONFIG, 0), Some(0x7F06_E46F));
        assert_eq!(t.read_reg(LL_ADDR, 0), Some(0xFFFF_FFFF));
        assert_eq!(t.read_reg(XCONTEXT, 0), Some(0xFFFF_FFFE_0000_0000));
        assert_eq!(t.read_reg(TAG_LO, 0), Some(0x0FFF_FFC0));
        assert_eq!(t.read_reg(TAG_HI, 0), Some(0));
        t.write_reg(CONFIG, 0);
        assert_eq!(t.config, 0x7006_6460);

        assert!(t.write_reg(WATCH_LO, all));
        assert_eq!(t.read_reg(WATCH_LO, 0), Some(WATCH_LO_MASK as u64));
        assert!(t.write_reg(WATCH_LO, 0));
        assert_eq!(t.read_reg(WATCH_HI, 0), Some(0));
        assert_eq!(t.read_reg(PARITY_ERROR, 0), Some(0));
        assert_eq!(t.read_reg(CACHE_ERROR, 0), Some(0));

        // Read-only registers accept and drop writes.
        let before = t.clone();
        assert!(t.write_reg(RANDOM, all));
        assert!(t.write_reg(PRID, all));
        assert!(t.write_reg(BAD_VADDR, all));
        assert!(t.write_reg(WATCH_HI, all));
        assert!(t.write_reg(PARITY_ERROR, all));
        assert!(t.write_reg(CACHE_ERROR, all));
        assert_eq!(t, before);
        assert_eq!(t.read_reg(PRID, 0), Some(PRID_VR4300 as u64));

        // Registers this module does not own.
        for reg in [7, 9, 11, 12, 13, 14, 21, 22, 25, 30, 31, 32] {
            assert_eq!(t.read_reg(reg, 0), None, "reg {reg}");
            assert!(!t.write_reg(reg, 0), "reg {reg}");
        }
        assert_eq!(t, before);
    }

    #[test]
    fn kuseg_mapping_like_goldeneye_and_mario() {
        // GoldenEye-style: a global 4 MiB pair covering 0x0000_0000.. and a
        // second ASID-tagged 1 MiB pair at 0x7F00_0000 for game code.
        let mut t = Tlb::new();
        write(
            &mut t,
            0,
            PAGE_4M,
            0,
            lo(0x0000_0000, VD | LO_G),
            lo(0x0040_0000, VD | LO_G),
        );
        write(
            &mut t,
            1,
            PAGE_1M,
            0x7F00_0000 | 0x01,
            lo(0x0034_0000 & !0xF_FFFF, VD),
            lo(0x0050_0000, LO_V),
        );
        t.write_reg(ENTRY_HI, 0x01);
        assert_eq!(t.translate(0, false), Ok(0));
        assert_eq!(t.translate(0x003F_FFFF, true), Ok(0x003F_FFFF));
        assert_eq!(t.translate(0x0040_0000, false), Ok(0x0040_0000));
        assert_eq!(t.translate(0x007F_FFFC, true), Ok(0x007F_FFFC));
        assert_eq!(
            t.translate(0x0080_0000, false),
            Err(TlbError::Refill { write: false })
        );
        assert_eq!(t.translate(0x7F00_1234, false), Ok(0x0030_1234));
        assert_eq!(t.translate(0x7F1F_FFFF, false), Ok(0x005F_FFFF));
        assert_eq!(t.translate(0x7F10_0000, true), Err(TlbError::Modified));
        // KSEG0/KSEG1 bypass the TLB.
        assert_eq!(t.translate(0x8000_0400, false), Ok(0x400));
        assert_eq!(t.translate(sext(0xA400_0040), true), Ok(0x0400_0040));
        assert_eq!(t.translate(0xBFFF_FFFF, false), Ok(0x1FFF_FFFF));
    }

    #[test]
    fn kseg3_and_ksseg_mappings() {
        let mut t = Tlb::new();
        // Software writes EntryHi with MTC0, so the value is sign-extended.
        write(
            &mut t,
            2,
            PAGE_4K,
            sext(0xE000_0000),
            lo(0x0010_0000, VD | LO_G),
            lo(0x0011_0000, VD | LO_G),
        );
        write(
            &mut t,
            3,
            PAGE_16M,
            sext(0xC000_0000),
            lo(0x0100_0000, VD | LO_G),
            lo(0x0200_0000, LO_V | LO_G),
        );
        assert_eq!(t.entries[2].entry_hi, 0xC000_00FF_E000_0000);
        for va in [0xFFFF_FFFF_E000_0010u64, 0xE000_0010] {
            assert_eq!(t.translate(va, false), Ok(0x0010_0010));
        }
        assert_eq!(t.translate(0xFFFF_FFFF_E000_1FFF, true), Ok(0x0011_0FFF));
        assert_eq!(
            t.translate(0xFFFF_FFFF_E000_2000, false),
            Err(TlbError::Refill { write: false })
        );
        assert_eq!(t.translate(0xC000_0000, false), Ok(0x0100_0000));
        assert_eq!(t.translate(0xC0FF_FFFF, true), Ok(0x01FF_FFFF));
        assert_eq!(t.translate(0xC1AB_CDEF, false), Ok(0x02AB_CDEF));
        assert_eq!(t.translate(0xC100_0000, true), Err(TlbError::Modified));
        // A user-space address with the same low VPN2 bits misses (R = 0).
        assert_eq!(
            t.translate(0x6000_0010, false),
            Err(TlbError::Refill { write: false })
        );
        // Written zero-extended (as by a careless DMTC0), the entry has R = 0
        // and VPN2 bits 39..32 clear, so kernel addresses do not hit it.
        write(
            &mut t,
            2,
            PAGE_4K,
            0xE000_0000,
            lo(0x0010_0000, VD | LO_G),
            0,
        );
        assert_eq!(
            t.translate(0xE000_0010, false),
            Err(TlbError::Refill { write: false })
        );
    }

    #[test]
    fn physical_address_wraps_to_32_bits() {
        let mut t = Tlb::new();
        // PFN bits 29..26 (physical bits 35..32) do not reach the bus.
        write(&mut t, 0, PAGE_4K, 0, (0xF00_0123u64 << 6) | VD, 0);
        t.write_reg(ENTRY_HI, 0);
        assert_eq!(t.translate(0x10, false), Ok(0x0012_3010));
    }

    fn busy_tlb() -> Tlb {
        let mut t = Tlb::new();
        for i in 0..32u32 {
            let mask = PAGE_SIZES[i as usize % 7];
            let g = if i % 3 == 0 { LO_G } else { 0 };
            write(
                &mut t,
                i,
                mask,
                ((i as u64) << 25) | i as u64,
                lo(i << 20, VD | g | (i as u64 % 8) << 3),
                lo(i << 21, LO_V | g),
            );
        }
        t.write_reg(WIRED, 6);
        t.write_reg(CONTEXT, 0xFFFF_FFFF_8000_0000);
        t.write_reg(XCONTEXT, 0xFFFF_FFFE_0000_0000);
        t.populate_miss_regs(0xC123_4567);
        t.write_reg(CONFIG, 0x0B);
        t.write_reg(LL_ADDR, 0x0123_4567);
        t.write_reg(TAG_LO, 0x0ABC_DE40);
        t.ll_bit = true;
        t.write_reg(INDEX, 0x8000_0011);
        t
    }

    #[test]
    fn checkpoint_round_trip_and_hash() {
        let t = busy_tlb();
        let bytes = t.to_bytes();
        assert_eq!(bytes.len(), STATE_BYTES);
        let back = Tlb::from_bytes(&bytes).expect("round trip");
        assert_eq!(back, t);
        assert_eq!(back.to_bytes(), bytes);
        assert_eq!(Tlb::from_bytes(&Tlb::new().to_bytes()), Some(Tlb::new()));

        let seed = 0xcbf2_9ce4_8422_2325;
        assert_eq!(back.hash_into(seed), t.hash_into(seed));
        assert_ne!(t.hash_into(seed), Tlb::new().hash_into(seed));
        assert_ne!(t.hash_into(seed), t.hash_into(seed ^ 1));
        let mut u = t.clone();
        u.ll_bit = false;
        assert_ne!(u.hash_into(seed), t.hash_into(seed));
        // Big endian: the first entry's PageMask leads.
        assert_eq!(&bytes[..4], &PAGE_4K.to_be_bytes());
        assert_eq!(&bytes[29..33], &PAGE_16K.to_be_bytes());
    }

    #[test]
    fn checkpoint_rejects_bad_bytes() {
        let good = busy_tlb().to_bytes();
        assert!(Tlb::from_bytes(&good[..STATE_BYTES - 1]).is_none());
        let mut long = good.to_vec();
        long.push(0);
        assert!(Tlb::from_bytes(&long).is_none());
        assert!(Tlb::from_bytes(&[]).is_none());

        let regs = ENTRIES * ENTRY_BYTES;
        // (offset, byte value) pairs each of which no hardware state has.
        let cases: &[(usize, u8)] = &[
            (0, 0x80),             // entry 0 PageMask bit 31
            (3, 0x01),             // entry 0 PageMask bit 0
            (4 + 1, 0x01),         // entry 0 EntryHi fill bit 48
            (4 + 6, 0x10),         // entry 0 EntryHi bit 12
            (29 + 4 + 6, 0x20),    // entry 1 (16 KiB) VPN2 bit 13 under the mask
            (12 + 7, 0x01),        // entry 0 EntryLo0 G (lives in `global`)
            (12 + 4, 0x40),        // entry 0 EntryLo0 bit 30
            (20 + 3, 0x80),        // entry 0 EntryLo1 bit 39
            (28, 2),               // entry 0 global byte
            (regs, 0x40),          // Index bit 30
            (regs + 7, 0x40),      // Wired bit 6
            (regs + 8 + 4, 0x40),  // EntryLo0 bit 30
            (regs + 24 + 7, 0x01), // Context bit 0
            (regs + 32 + 3, 0x01), // PageMask bit 0
            (regs + 44 + 2, 0x01), // EntryHi bit 40
            (regs + 52 + 7, 0x08), // XContext bit 3
            (regs + 60, 0x00),     // Config EC changed (0x70 -> 0x00)
            (regs + 60 + 1, 0x07), // Config fixed bits 23..16 changed
            (regs + 68 + 3, 0x04), // WatchLo bit 2 (reserved 0)
            (regs + 72, 0x10),     // TagLo bit 28
            (regs + 76 + 3, 0x01), // TagHi
            (regs + 80, 2),        // LLbit byte
        ];
        for &(at, v) in cases {
            let mut b = good;
            b[at] = v;
            assert!(Tlb::from_bytes(&b).is_none(), "byte {at} = {v:#x} accepted");
        }
        // BadVAddr and LLAddr have no reserved bits; the EntryLo registers
        // (unlike stored entries) keep G.
        let mut b = good;
        b[regs + 16 + 7] = 0xFF;
        b[regs + 36..regs + 44].copy_from_slice(&u64::MAX.to_be_bytes());
        b[regs + 64..regs + 68].copy_from_slice(&u32::MAX.to_be_bytes());
        assert!(Tlb::from_bytes(&b).is_some());
    }

    #[test]
    fn selective_tlb_invalidation_evicts_exact_pages_and_falls_back_for_large() {
        let mut t = Tlb::new();
        let lo = |pfn: u64, d: bool| (pfn << 6) | LO_V | LO_G | if d { LO_D } else { 0 };
        // Populate entry 0: 0x7000_0000..0x7000_2000 -> phys 0x0010_0000..0x0010_2000 (4 KiB pair).
        t.write_reg(INDEX, 0);
        t.write_reg(PAGE_MASK, PAGE_4K as u64);
        t.write_reg(ENTRY_HI, 0x7000_0000);
        t.write_reg(ENTRY_LO0, lo(0x100, true));
        t.write_reg(ENTRY_LO1, lo(0x101, true));
        let g0 = t.v2s_flush_gen();
        let m0 = t.cache_gen();
        let ev0 = t.tlbwi_selective().expect("4 KiB selective");
        assert_eq!(t.v2s_flush_gen(), g0);
        assert_ne!(t.cache_gen(), m0);
        assert_eq!(ev0, [(0, 0), (0x70000, 2)]);

        // Populate entry 1: 0x7000_4000..0x7000_6000 -> phys 0x0020_0000..0x0020_2000.
        t.write_reg(INDEX, 1);
        t.write_reg(ENTRY_HI, 0x7000_4000);
        t.write_reg(ENTRY_LO0, lo(0x200, true));
        t.write_reg(ENTRY_LO1, lo(0x201, false));
        assert!(t.tlbwi_selective().is_some());
        assert_eq!(t.v2s_flush_gen(), g0);

        // Warm FastTlbCache for both entries.
        assert_eq!(t.translate(0x7000_0123, false), Ok(0x0010_0123));
        assert_eq!(t.translate(0x7000_1456, true), Ok(0x0010_1456));
        assert_eq!(t.translate(0x7000_4789, false), Ok(0x0020_0789));
        assert_eq!(t.translate(0x7000_5abc, true), Err(TlbError::Modified));

        // Overwrite entry 0 via selective tlbwi -> must evict 0x7000_0000..0x7000_2000 and
        // install 0x7000_8000..0x7000_A000 without bumping v2s_flush_gen or disturbing entry 1.
        t.write_reg(INDEX, 0);
        t.write_reg(ENTRY_HI, 0x7000_8000);
        t.write_reg(ENTRY_LO0, lo(0x300, true));
        t.write_reg(ENTRY_LO1, lo(0x301, true));
        let ev1 = t.tlbwi_selective().expect("4 KiB replace");
        assert_eq!(t.v2s_flush_gen(), g0);
        assert_eq!(ev1, [(0x70000, 2), (0x70008, 2)]);
        assert_eq!(t.translate(0x7000_0123, false), Err(TlbError::Refill { write: false }));
        assert_eq!(t.translate(0x7000_1456, false), Err(TlbError::Refill { write: false }));
        assert_eq!(t.translate(0x7000_8123, true), Ok(0x0030_0123));
        assert_eq!(t.translate(0x7000_4789, false), Ok(0x0020_0789));

        // Shadow entry 1 with a lower-index entry 0 mapping the same VPN to a new PFN.
        t.write_reg(INDEX, 0);
        t.write_reg(ENTRY_HI, 0x7000_4000);
        t.write_reg(ENTRY_LO0, lo(0x400, true));
        t.write_reg(ENTRY_LO1, lo(0x401, true));
        assert!(t.tlbwi_selective().is_some());
        assert_eq!(t.v2s_flush_gen(), g0);
        assert_eq!(t.translate(0x7000_4789, false), Ok(0x0040_0789));
        assert_eq!(t.translate(0x7000_5abc, true), Ok(0x0040_1abc));

        // Large page (> 16 KiB) must fall back to full invalidation and bump v2s_flush_gen.
        t.write_reg(INDEX, 2);
        t.write_reg(PAGE_MASK, PAGE_64K as u64);
        t.write_reg(ENTRY_HI, 0x7010_0000);
        t.write_reg(ENTRY_LO0, lo(0x500, true));
        t.write_reg(ENTRY_LO1, lo(0x510, true));
        assert!(t.tlbwi_selective().is_none());
        let g1 = t.v2s_flush_gen();
        assert_ne!(g1, g0);

        // ASID change must also bump v2s_flush_gen.
        t.write_reg(ENTRY_HI, 0x7010_0000 | 7);
        assert_ne!(t.v2s_flush_gen(), g1);
    }
}
