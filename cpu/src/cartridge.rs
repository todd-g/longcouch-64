//! Limited big-endian cartridge entry. Start after the usual IPL3 payload
//! copy. No PIF firmware or boot code runs.
//!
//! A cartridge whose IPL3 area (`0x40..0x1000`) is all zero (the synthetic
//! images the tests and Three Frames Late build) starts from the plain reset
//! state. A real IPL3 is identified by its CRC32 (the CIC chip) and the
//! machine starts in the state that IPL3 leaves behind: payload at the
//! CIC-adjusted entry, OS globals at 0x80000300, the boot code in DMEM,
//! PI domain timings, CPU registers, COP0 Status and the PIF boot status.
use std::sync::{Arc, OnceLock};

const FNV_PRIME: u64 = 0x100_0000_01b3;

const fn fnv_zero_mul(mut n: usize) -> u64 {
    let mut acc = 1u64;
    let mut base = FNV_PRIME;
    while n > 0 {
        if n & 1 != 0 {
            acc = acc.wrapping_mul(base);
        }
        base = base.wrapping_mul(base);
        n >>= 1;
    }
    acc
}

const FNV_ZERO_EEPROM: u64 = fnv_zero_mul(EEPROM_BYTES);
const FNV_ZERO_SRAM: u64 = fnv_zero_mul(SRAM_BYTES);
const FNV_ZERO_DP_BUF: u64 = fnv_zero_mul(DP_BUF_WORDS * 8);

fn zero_eeprom() -> &'static Arc<[u8; EEPROM_BYTES]> {
    static ZERO: OnceLock<Arc<[u8; EEPROM_BYTES]>> = OnceLock::new();
    ZERO.get_or_init(|| Arc::new([0; EEPROM_BYTES]))
}

fn zero_sram() -> &'static Arc<[u8; SRAM_BYTES]> {
    static ZERO: OnceLock<Arc<[u8; SRAM_BYTES]>> = OnceLock::new();
    ZERO.get_or_init(|| Arc::new([0; SRAM_BYTES]))
}

use crate::{
    ai, cop0, flashram, fnv, fpu, rdp, rsp, si, tlb, vi, vi::ViState, Machine,
    EXPANDED_RDRAM_SIZE, RDRAM_SIZE,
};

pub const ROM: u32 = 0x1000_0000;
/// End of the cartridge domain 1 address 2 window (the PIF ROM starts here).
pub const ROM_END: u32 = 0x1FC0_0000;
/// Cartridge SRAM on PI domain 2.
pub const SRAM: u32 = 0x0800_0000;
pub const SRAM_BYTES: usize = 32 << 10;
pub const SRAM_END: u32 = SRAM + SRAM_BYTES as u32;
/// Unmapped PI space below the ROM (64DD registers and IPL) reads open bus.
const PI_SPACE: u32 = 0x0500_0000;
pub const EEPROM_BYTES: usize = 2048;
pub const PI_DRAM: u32 = 0x0460_0000;
pub const PI_CART: u32 = PI_DRAM + 4;
/// PI_RD_LEN: RDRAM to cartridge.
pub const PI_READ: u32 = PI_DRAM + 8;
/// PI_WR_LEN: cartridge to RDRAM.
pub const PI_WRITE: u32 = PI_DRAM + 12;
pub const PI_STATUS: u32 = PI_DRAM + 16;
pub const PI_BSD_START: u32 = PI_DRAM + 0x14;
pub const PI_BSD_END: u32 = PI_DRAM + 0x30;
pub const RI_BASE: u32 = 0x0470_0000;
pub const RI_END: u32 = RI_BASE + 0x1c;
/// RDRAM device registers (every module and the broadcast window).
pub const RDRAM_REGS: u32 = 0x03F0_0000;
pub const RDRAM_REGS_END: u32 = 0x0400_0000;
pub const MI_PI: u32 = 16;
/// Bytes of a format-12 cartridge state (no MI_MODE, PI direction, EEPROM or SRAM).
pub(crate) const LEGACY_STATE_BYTES: usize = 36;
/// MI_MODE, PI direction, EEPROM kind, DP pending word count, a zero byte, then (format 14) the
/// held DPC_END or `u32::MAX`, and four zero bytes.
const EXTRA_HEADER: usize = 16;
const EEPROM_AT: usize = LEGACY_STATE_BYTES + EXTRA_HEADER;
const SRAM_AT: usize = EEPROM_AT + EEPROM_BYTES;
const DP_BUF_WORDS: usize = 21;
const DP_BUF_AT: usize = SRAM_AT + SRAM_BYTES;
pub const STATE_BYTES: usize = DP_BUF_AT + DP_BUF_WORDS * 8;
pub(crate) const MAX_ROM: usize = 64 << 20;
const PAYLOAD: usize = 1 << 20;
/// COP0 Status left by IPL3: CU1, CU0 and FR; BEV and ERL clear.
pub const STATUS_POST_IPL3: u32 = 0x3000_0000 | cop0::FR;
/// COP0 Count left by cold-boot PIF + IPL3 (~0.54 s at 46.875 MHz).
/// Real IPL3 copies and checksums the 1 MiB payload while Count ticks freely
/// from reset; libultra's `osContInit` sleeps if `osGetTime() < 500 ms`
/// (`0x0165_A0BC` ticks), which in Conker's Bad Fur Day starves against its
/// own 20,000-tick audio timer inside libultra's `__osInsertTimer` if Count
/// starts at zero.
pub const COUNT_POST_IPL3: u32 = 0x0180_0000;

#[derive(Debug, PartialEq)]
pub enum LoadError {
    Size,
    Order,
    Entry,
    Ram,
}

/// The save chip on Joybus channel 4.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum EepromKind {
    #[default]
    None = 0,
    /// 4 Kbit: 64 blocks of 8 bytes.
    Eeprom4K = 1,
    /// 16 Kbit: 256 blocks of 8 bytes.
    Eeprom16K = 2,
}

impl EepromKind {
    fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::None,
            1 => Self::Eeprom4K,
            2 => Self::Eeprom16K,
            _ => return None,
        })
    }
    /// Bytes the chip holds.
    pub fn bytes(self) -> usize {
        match self {
            Self::None => 0,
            Self::Eeprom4K => 512,
            Self::Eeprom16K => EEPROM_BYTES,
        }
    }
}

/// EEPROM contents. Copy-on-write so snapshots stay O(1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Eeprom {
    pub(crate) kind: EepromKind,
    pub(crate) data: Arc<[u8; EEPROM_BYTES]>,
}

impl Default for Eeprom {
    fn default() -> Self {
        Self {
            kind: EepromKind::None,
            data: Arc::clone(zero_eeprom()),
        }
    }
}

impl Eeprom {
    /// The 8-byte block a Joybus read or write addresses.
    pub(crate) fn block(&self, block: u8) -> Option<usize> {
        let at = match self.kind {
            EepromKind::None => return None,
            EepromKind::Eeprom4K => (block & 0x3F) as usize * 8,
            EepromKind::Eeprom16K => block as usize * 8,
        };
        Some(at)
    }
    pub(crate) fn write_block(&mut self, block: u8, bytes: &[u8]) -> bool {
        let Some(at) = self.block(block) else {
            return false;
        };
        Arc::make_mut(&mut self.data)[at..at + 8].copy_from_slice(&bytes[..8]);
        true
    }
}

/// The CIC chip a real IPL3 was written for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cic {
    /// 6101, 6102, 7102, 6103, 6105 or 6106 (PAL 71xx chips report their NTSC twin).
    pub id: u16,
    /// IPL3 seed, left in PIF RAM 0x26 and register s6.
    pub seed: u8,
    /// IPL3 loads the payload this far below the header entry point.
    pub entry_offset: u32,
}

impl Cic {
    /// Identify the CIC by the IEEE CRC32 of the IPL3 (`bytes[0x40..0x1000]`).
    /// `None` when the IPL3 area is all zero. Unknown boot code is treated as a 6102.
    pub fn detect(rom: &[u8]) -> Option<Cic> {
        let ipl3 = rom.get(0x40..0x1000)?;
        if ipl3.iter().all(|&b| b == 0) {
            return None;
        }
        let (id, seed, entry_offset) = match crc32(ipl3) {
            0x6170_A4A1 => (6101, 0x3F, 0),
            0x90BB_6CB5 => (6102, 0x3F, 0),
            0x009E_9EA3 => (7102, 0x3F, 0),
            0x0B05_0EE0 => (6103, 0x78, 0x10_0000),
            0x98BC_2C86 => (6105, 0x91, 0),
            0xACC8_580A => (6106, 0x85, 0x20_0000),
            _ => (6102, 0x3F, 0),
        };
        Some(Cic {
            id,
            seed,
            entry_offset,
        })
    }
}

/// IEEE 802.3 CRC32 (reflected, polynomial 0xEDB88320).
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// osTvType from the header's country code: 0 PAL, 1 NTSC, 2 MPAL.
pub fn tv_type(rom: &[u8]) -> u32 {
    match rom.get(0x3E) {
        Some(b'D' | b'F' | b'H' | b'I' | b'L' | b'P' | b'S' | b'U' | b'W' | b'X' | b'Y') => 0,
        Some(b'B') => 2,
        _ => 1,
    }
}

/// Commercial cartridges known to use the 16 Kbit EEPROM, by 3-byte header
/// game ID (`rom[0x3B..0x3E]`, verified against public N64 save databases).
const EEPROM_16K: [[u8; 3]; 23] = [
    *b"N3D", // Doraemon 3: Nobita no Machi SOS! (Japan)
    *b"NB7", // Banjo-Tooie
    *b"NCW", // Cruis'n World
    *b"NCZ", // Custom Robo V2 (Japan)
    *b"ND2", // Doraemon 2: Nobita to Hikari no Shinden (Japan)
    *b"ND6", // Densha de Go! 64 (Japan)
    *b"NDO", // Donkey Kong 64
    *b"NEP", // Star Wars Episode I: Racer
    *b"NEV", // Neon Genesis Evangelion (Japan)
    *b"NFU", // Conker's Bad Fur Day
    *b"NGC", // GT 64: Championship Edition / City-Tour GP
    *b"NGT", // City-Tour GP: Zen-Nihon GT Senshuken (Japan)
    *b"NIM", // Ide Yosuke no Mahjong Juku (Japan)
    *b"NM8", // Mario Tennis
    *b"NMV", // Mario Party 3
    *b"NMX", // Excitebike 64
    *b"NNB", // Kobe Bryant in NBA Courtside
    *b"NPD", // Perfect Dark
    *b"NPP", // Parlor! Pro 64: Pachinko Jikki Simulation Game (Japan)
    *b"NR7", // Robot Poncots 64: 7tsu no Umi no Caramel (Japan)
    *b"NRZ", // Ridge Racer 64
    *b"NUB", // PD Ultraman Battle Collection 64 (Japan)
    *b"NYS", // Yoshi's Story
];

/// Detect the Joybus channel-4 EEPROM chip from the ROM header:
/// - N64brew Advanced Homebrew ROM Header (`rom[0x3C..0x3E] == b"ED"`, nibble `rom[0x3F] >> 4`:
///   1 = 4 Kbit, 2 = 16 Kbit, other save types = None)
/// - Known commercial 16 Kbit 3-byte game IDs at `rom[0x3B..0x3E]` and 4-byte region IDs (`ND3J`, `ND4J`)
/// - Default 4 Kbit EEPROM for other non-FlashRAM real cartridges.
pub fn eeprom_kind(rom: &[u8]) -> EepromKind {
    if rom.get(0x3C..0x3E) == Some(b"ED") {
        if let Some(&cfg) = rom.get(0x3F) {
            return match cfg >> 4 {
                1 => EepromKind::Eeprom4K,
                2 => EepromKind::Eeprom16K,
                _ => EepromKind::None,
            };
        }
    }
    if matches!(rom.get(0x3B..0x3F), Some(b"ND3J" | b"ND4J")) {
        return EepromKind::Eeprom16K;
    }
    match rom.get(0x3B..0x3E) {
        Some(code) if EEPROM_16K.iter().any(|c| c == code) => EepromKind::Eeprom16K,
        _ => EepromKind::Eeprom4K,
    }
}

/// The fewest steps a frame of drawing takes, by header game code: 0 (at once) but for the games
/// here. They rely on a frame of drawing taking at least one vertical refresh (dividing by elapsed
/// refreshes or tagging per-frame sub-DLs by `vi_count`), which instantaneous `SYNC_FULL` breaks,
/// so give them one whole refresh. @ref LLP 0005#d6
fn min_draw_steps(rom: &[u8]) -> u32 {
    match rom.get(0x3C..0x3E) {
        // Donkey Kong 64, Rayman 2. A refresh is 263 lines of 3094 steps, or 313 of 3178 (PAL).
        Some(b"DO" | b"Y2") if tv_type(rom) == 0 => 1_000_000,
        Some(b"DO" | b"Y2") => 820_000,
        _ => 0,
    }
}

fn put_word(ram: &mut [u8], at: usize, v: u32) {
    ram[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

/// The first MiB at offset 4096 must fit at the entry address. The immutable
/// cartridge stays mapped for later reads. Only its identity enters saves.
#[inline(never)]
pub fn load(bytes: &[u8], ram_mib: u32) -> Result<Machine, LoadError> {
    let capacity = match ram_mib {
        4 => RDRAM_SIZE,
        8 => EXPANDED_RDRAM_SIZE,
        _ => return Err(LoadError::Ram),
    };
    if !(0x1000 + PAYLOAD..=MAX_ROM).contains(&bytes.len()) || bytes.len() % 4 != 0 {
        return Err(LoadError::Size);
    }
    if bytes[..4] != [0x80, 0x37, 0x12, 0x40] {
        return Err(LoadError::Order);
    }
    let cic = Cic::detect(bytes);
    let entry = u32::from_be_bytes(bytes[8..12].try_into().unwrap())
        .checked_sub(cic.map_or(0, |c| c.entry_offset))
        .ok_or(LoadError::Entry)?;
    let dest = entry.checked_sub(0x8000_0000).ok_or(LoadError::Entry)? as usize;
    if dest % 4 != 0 || dest > capacity - PAYLOAD {
        return Err(LoadError::Entry);
    }
    let mut ram = vec![0; capacity];
    ram[dest..dest + PAYLOAD].copy_from_slice(&bytes[0x1000..0x1000 + PAYLOAD]);
    let tv = tv_type(bytes);
    if let Some(cic) = cic {
        if dest >= 0x400 {
            if cic.id == 6103 {
                // CIC-6103 IPL3 copies its stage-2 block from ROM 0x4C0..0x768 into
                // RDRAM 0x000..0x2A8 before writing the OS globals at 0x300..0x31C
                // (checked by Diddy Kong Racing at 0xA000_0200 == 0xAC29_0000; without
                // it DKR triggers its anti-piracy G_CULL_FRONT inversion).
                ram[0x000..0x2A8].copy_from_slice(&bytes[0x4C0..0x768]);
            } else if cic.id == 6105 {
                // CIC-6105 IPL3 copies its stage-2 block from ROM 0x554..0x888 into
                // RDRAM 0x004..0x338 before writing the OS globals at 0x300..0x31C
                // (checked by Perfect Dark at 0xA000_02E8).
                ram[0x004..0x338].copy_from_slice(&bytes[0x554..0x888]);
                // The RSP routine IPL3 starts loads RDRAM 0x1E8..0x3D8 (that same block) into
                // IMEM 0x120, and ends with one strided DMA back out: SP_MEM_ADDR 0x1120,
                // SP_DRAM_ADDR 0x2FB1F0, SP_WR_LEN 0xFE81_7000, so 24 rows of 8 bytes, 0xFF0
                // apart. Donkey Kong 64 hangs unless row 3 (0x2FE1C0) holds 0xAD17_0014.
                for row in 0..24 {
                    let from = 0x554 + (0x1E8 - 0x004) + row * 8;
                    let to = 0x2F_B1F0 + row * 0xFF0;
                    ram[to..to + 8].copy_from_slice(&bytes[from..from + 8]);
                }
            }
            // The globals IPL3 stores for libultra's osInitialize.
            put_word(&mut ram, 0x300, tv); // osTvType
            put_word(&mut ram, 0x304, 0); // osRomType: cartridge
            put_word(&mut ram, 0x308, 0xB000_0000); // osRomBase
            put_word(&mut ram, 0x30C, 0); // osResetType: cold
            let cic_word = match cic.id {
                6103 => 6103u32, // 0x17D7, written by CIC-6103 IPL3 (checked by DKR)
                6105 => 6105u32, // 0x17D9, written by CIC-6105 IPL3 (checked by Conker)
                _ => u32::from(cic.seed),
            };
            put_word(&mut ram, 0x310, cic_word); // osCicId
            put_word(&mut ram, 0x314, if tv == 1 { 0 } else { 6 }); // osVersion (s7)
            put_word(&mut ram, 0x318, capacity as u32); // osMemSize
            if cic.id == 6105 {
                put_word(&mut ram, 0x3F0, capacity as u32);
            }
        }
    }
    let mut m = Machine::from_ram(ram, 0..0, entry, Some(entry), true)
        .with_controller()
        .with_float();
    m.program = fnv(
        fnv(fnv(m.program, b"CART13"), &ram_mib.to_be_bytes()),
        bytes,
    );
    let flash_kind = flashram::detect(bytes);
    let mut cart = Cartridge {
        rom: bytes.into(),
        state: CartState::default(),
        rsp: Box::new(rsp::Rsp::new()),
        fpu: fpu::Fpu::new(),
        audio: Box::new(ai::Audio::new(ai::vi_clock_for_tv(tv))),
        tlb: Box::new(tlb::Tlb::new()),
        rdp: Box::new(rdp::RdpState::new()),
        rdp_queue: Box::new(rdp::RdpHostQueue::new()),
        flash: Box::new(flashram::FlashRam::new(flash_kind)),
        min_draw_steps: min_draw_steps(bytes),
    };
    if let Some(v) = m.video.as_mut() {
        v.flexible = true;
    }
    if let Some(cic) = cic {
        // Real IPL3 clears/fills DMEM and IMEM before jumping to the game entry point:
        // CIC-6101/6102 zero both; CIC-6103 fills both with 0xFFFF_FFFF and writes
        // IMEM[0] = 0x0000_17D7 (checked by Banjo-Kazooie and Diddy Kong Racing before
        // loading rspboot); CIC-6105 fills both with 0xA400_2000 and leaves RSP GPRs
        // from its post-boot routine (checked by OoT's rspboot anti-tamper).
        let fill: u32 = match cic.id {
            6103 => 0xFFFF_FFFF,
            6105 => 0xA400_2000,
            _ => 0,
        };
        let fill_bytes = fill.to_be_bytes();
        for chunk in cart.rsp.dmem.chunks_exact_mut(4) {
            chunk.copy_from_slice(&fill_bytes);
        }
        for chunk in cart.rsp.imem.chunks_exact_mut(4) {
            chunk.copy_from_slice(&fill_bytes);
        }
        if cic.id == 6103 {
            cart.rsp.imem[0..4].copy_from_slice(&0x0000_17D7u32.to_be_bytes());
        } else if cic.id == 6105 {
            let rom_word = |off: usize| u32::from_be_bytes(bytes[off..off + 4].try_into().unwrap());
            cart.rsp.gpr[4] = rom_word(0x40); // a0: first IPL3 word (0x03A0_4820)
            cart.rsp.gpr[6] = rom_word(0x554 + 0x17C); // a2: DMEM[0] after stage-2 DMA (0x2529_0004)
            cart.rsp.gpr[11] = 0x3D8; // t3: SP_DRAM_ADDR left by 6105 routine
            // a1: hardware timing spin counter; 6105 rspboot accepts (a1 >> 12) in 0x4C..=0x4F.
            // 0x4_E000 sits in the center of the accepted window (deterministic approximation).
            cart.rsp.gpr[5] = 0x4_E000;
        }
        cart.rsp.invalidate_imem();
        cart.state.pi_bsd = [
            bytes[3],
            bytes[2],
            bytes[1] & 0x0F,
            (bytes[1] >> 4) & 0x03,
            0x05,
            0x0C,
            0x0D,
            0x02,
        ];
        if !flash_kind.is_present() {
            cart.state.eeprom.kind = eeprom_kind(bytes);
        }
        if let Some(serial) = m.serial.as_mut() {
            serial.set_boot_status(cic.seed);
        }
        if let Some(sys) = m.system.as_mut() {
            sys.status = STATUS_POST_IPL3;
            sys.count = COUNT_POST_IPL3;
        }
        let sext = |v: u32| v as i32 as i64 as u64;
        let gpr = &mut m.cpu.gpr;
        gpr[6] = sext(0xA400_1F0C); // a2
        gpr[7] = sext(0xA400_1F08); // a3
        gpr[8] = 0xC0; // t0
        gpr[10] = 0x40; // t2
        gpr[11] = sext(0xA400_0040); // t3
        gpr[19] = 0; // s3: ROM type (cartridge)
        gpr[20] = u64::from(tv); // s4: TV type
        gpr[21] = 0; // s5: reset type (cold)
        gpr[22] = u64::from(cic.seed); // s6: CIC seed
        gpr[23] = if tv == 1 { 0 } else { 6 }; // s7
        gpr[29] = sext(0xA400_1FF0); // sp
        gpr[31] = sext(if tv == 1 { 0xA400_1550 } else { 0xA400_1554 }); // ra
    }
    m.cartridge = Some(Box::new(cart));
    Ok(m)
}

pub(super) struct Cartridge {
    pub(super) rom: Box<[u8]>,
    pub(super) state: CartState,
    pub(super) rsp: Box<rsp::Rsp>,
    pub(super) fpu: fpu::Fpu,
    pub(super) audio: Box<ai::Audio>,
    pub(super) tlb: Box<tlb::Tlb>,
    pub(super) rdp: Box<rdp::RdpState>,
    pub(super) rdp_queue: Box<rdp::RdpHostQueue>,
    pub(super) flash: Box<flashram::FlashRam>,
    /// [`min_draw_steps`] of this ROM.
    pub(super) min_draw_steps: u32,
}

const PI_BSD_MASKS: [u8; 8] = [0xff, 0xff, 0x0f, 0x03, 0xff, 0xff, 0x0f, 0x03];
/// MI_MODE as read: init length (6..0), init mode (7), ebus test (8), RDRAM register mode (9).
const MI_MODE_READ: u32 = 0x3FF;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CartState {
    dram: u32,
    cart: u32,
    len: u32,
    pub(crate) remaining: u32,
    dp_start: Option<u32>,
    dp_current: u32,
    dp_status: u32,
    pi_bsd: [u8; 8],
    /// Direction of the pending (or last) PI DMA: true for PI_RD_LEN (RDRAM to cartridge).
    to_cart: bool,
    /// MI_MODE in its read format.
    pub(crate) mi_mode: u32,
    pub(crate) eeprom: Eeprom,
    pub(crate) sram: Arc<[u8; SRAM_BYTES]>,
    /// Pending partial multi-word RDP command words buffered across DPC_END writes.
    dp_buf: [u64; DP_BUF_WORDS],
    dp_buf_len: u8,
    /// A DPC_END written while DPC_STATUS FREEZE was set: accepted, not yet run (status bit 9).
    /// CLR_FREEZE runs `dp_current..end`. @ref LLP 0004#d8
    dp_end: Option<u32>,
    /// Steps before this frame's MI_DP may rise. This and the next two stay zero unless the game
    /// has [`min_draw_steps`].
    dp_wait: u32,
    /// The RDP has had a list since the last MI_DP.
    dp_drawing: bool,
    /// SYNC_FULL ran, and MI_DP rises when `dp_wait` reaches 0.
    dp_irq: bool,
    /// Set only by `decode` for bytes no store can produce; `valid` refuses it.
    malformed: bool,
}

impl Default for CartState {
    fn default() -> Self {
        Self {
            dram: 0,
            cart: 0,
            len: 0,
            remaining: 0,
            dp_start: None,
            dp_current: 0,
            dp_status: 0,
            pi_bsd: [0; 8],
            to_cart: false,
            mi_mode: 0,
            eeprom: Eeprom::default(),
            sram: Arc::clone(zero_sram()),
            dp_buf: [0; DP_BUF_WORDS],
            dp_buf_len: 0,
            dp_end: None,
            dp_wait: 0,
            dp_drawing: false,
            dp_irq: false,
            malformed: false,
        }
    }
}

/// Whether `cart` is a PI DMA cartridge address: ROM, PI Domain 1 Address 3
/// (unmapped PI open bus), SRAM, or (on FlashRAM carts) Domain 2.
fn cart_mapped(cart: u32, has_flash: bool) -> bool {
    (ROM..ROM_END).contains(&cart)
        || (si::PIF_END..0x8000_0000).contains(&cart)
        || if has_flash {
            (flashram::BASE..flashram::END).contains(&cart)
        } else {
            (SRAM..SRAM_END).contains(&cart)
        }
}

/// One byte of PI open bus at `addr`: the bus repeats the low half of the word address.
#[inline]
fn bus_byte(addr: u32) -> u8 {
    ((addr & !3 & 0xFFFF) * 0x0001_0001).to_be_bytes()[(addr & 3) as usize]
}

/// One byte of PI domain 1 at ROM offset `at`, open bus past the image.
#[inline]
fn rom_byte(rom: &[u8], at: usize) -> u8 {
    rom.get(at)
        .copied()
        .unwrap_or_else(|| bus_byte(ROM.wrapping_add(at as u32)))
}

/// Open-bus value of a `size`-byte read at an unmapped PI address.
fn open_bus(p: u32, size: u32) -> u64 {
    (p..p + size).fold(0, |v, a| (v << 8) | u64::from(bus_byte(a)))
}

/// Saved DP timing: a frame of drawing has begun, and its SYNC_FULL has run.
const DP_DRAWING: u32 = 1 << 30;
const DP_IRQ: u32 = 1 << 31;

impl CartState {
    fn dp_timing(&self) -> u32 {
        self.dp_wait
            | if self.dp_drawing { DP_DRAWING } else { 0 }
            | if self.dp_irq { DP_IRQ } else { 0 }
    }

    /// Steps until a waiting MI_DP rises, if one is waiting.
    #[inline]
    pub(crate) fn dp_steps_to_irq(&self) -> Option<u32> {
        self.dp_irq.then_some(self.dp_wait)
    }

    /// Pass `steps`, which end before a waiting MI_DP rises.
    #[inline]
    pub(crate) fn dp_advance(&mut self, steps: u32) {
        debug_assert!(!self.dp_irq || steps < self.dp_wait);
        self.dp_wait = self.dp_wait.saturating_sub(steps);
    }

    /// The RDP was handed a list. The first one since the last MI_DP begins a frame.
    #[inline]
    fn dp_begin(&mut self, min_steps: u32) {
        if min_steps != 0 && !self.dp_drawing {
            self.dp_drawing = true;
            self.dp_wait = min_steps;
        }
    }

    /// SYNC_FULL ran: raise MI_DP, or leave that to the end of `dp_wait`.
    fn sync_full(&mut self, mi_interrupt: &mut u32) {
        if self.dp_wait == 0 {
            self.dp_drawing = false;
            *mi_interrupt |= rdp::MI_DP;
        } else {
            self.dp_irq = true;
        }
    }

    /// Big-endian: the format-12 fields, then MI_MODE, PI direction, EEPROM kind, DP pending
    /// word count, a zero byte, the held DPC_END (`u32::MAX` if none), DP timing (`dp_wait` with
    /// [`DP_DRAWING`] and [`DP_IRQ`]), EEPROM bytes, SRAM bytes, and DP pending words.
    #[inline(never)]
    pub(crate) fn write_bytes(&self, out: &mut [u8]) {
        out[..LEGACY_STATE_BYTES].copy_from_slice(&self.legacy_bytes());
        out[36..40].copy_from_slice(&self.mi_mode.to_be_bytes());
        out[40] = self.to_cart as u8;
        out[41] = self.eeprom.kind as u8;
        out[42] = self.dp_buf_len;
        out[43] = 0;
        out[44..48].copy_from_slice(&self.dp_end.unwrap_or(u32::MAX).to_be_bytes());
        out[48..52].copy_from_slice(&self.dp_timing().to_be_bytes());
        out[EEPROM_AT..SRAM_AT].copy_from_slice(&self.eeprom.data[..]);
        out[SRAM_AT..DP_BUF_AT].copy_from_slice(&self.sram[..]);
        crate::checkpoint::write_be_u64s(&mut out[DP_BUF_AT..STATE_BYTES], &self.dp_buf);
    }
    #[cfg(test)]
    #[inline(never)]
    pub(crate) fn bytes(&self) -> [u8; STATE_BYTES] {
        let mut out = [0; STATE_BYTES];
        self.write_bytes(&mut out);
        out
    }
    /// FNV-1a over [`CartState::bytes`] without building them.
    #[inline(never)]
    pub(crate) fn hash_into(&self, h: u64) -> u64 {
        let mut head = [0u8; EEPROM_AT];
        head[..LEGACY_STATE_BYTES].copy_from_slice(&self.legacy_bytes());
        head[36..40].copy_from_slice(&self.mi_mode.to_be_bytes());
        head[40] = self.to_cart as u8;
        head[41] = self.eeprom.kind as u8;
        head[42] = self.dp_buf_len;
        head[44..48].copy_from_slice(&self.dp_end.unwrap_or(u32::MAX).to_be_bytes());
        head[48..52].copy_from_slice(&self.dp_timing().to_be_bytes());
        let h = fnv(h, &head);
        let h = if Arc::ptr_eq(&self.eeprom.data, zero_eeprom()) {
            h.wrapping_mul(FNV_ZERO_EEPROM)
        } else {
            fnv(h, &self.eeprom.data[..])
        };
        let h = if Arc::ptr_eq(&self.sram, zero_sram()) {
            h.wrapping_mul(FNV_ZERO_SRAM)
        } else {
            fnv(h, &self.sram[..])
        };
        if self.dp_buf_len == 0 {
            h.wrapping_mul(FNV_ZERO_DP_BUF)
        } else {
            let mut tail = [0u8; DP_BUF_WORDS * 8];
            crate::checkpoint::write_be_u64s(&mut tail, &self.dp_buf);
            fnv(h, &tail)
        }
    }

    /// Allocation-free, 4-lane word-hashed state digest for `Machine::sync_digest`.
    pub(crate) fn sync_hash_into(&self, mut h: u64) -> u64 {
        use crate::memory_digest::{hash_slice_fast, mix64};
        use std::sync::OnceLock;
        static ZERO_EEPROM_HASH: OnceLock<u64> = OnceLock::new();
        static ZERO_SRAM_HASH: OnceLock<u64> = OnceLock::new();
        let mut head = [0u8; EEPROM_AT];
        head[..LEGACY_STATE_BYTES].copy_from_slice(&self.legacy_bytes());
        head[36..40].copy_from_slice(&self.mi_mode.to_be_bytes());
        head[40] = self.to_cart as u8;
        head[41] = self.eeprom.kind as u8;
        head[42] = self.dp_buf_len;
        head[44..48].copy_from_slice(&self.dp_end.unwrap_or(u32::MAX).to_be_bytes());
        head[48..52].copy_from_slice(&self.dp_timing().to_be_bytes());
        h = mix64(h, hash_slice_fast(&head));
        let eh = if Arc::ptr_eq(&self.eeprom.data, zero_eeprom()) {
            *ZERO_EEPROM_HASH.get_or_init(|| hash_slice_fast(&zero_eeprom()[..]))
        } else {
            hash_slice_fast(&self.eeprom.data[..])
        };
        h = mix64(h, eh);
        let sh = if Arc::ptr_eq(&self.sram, zero_sram()) {
            *ZERO_SRAM_HASH.get_or_init(|| hash_slice_fast(&zero_sram()[..]))
        } else {
            hash_slice_fast(&self.sram[..])
        };
        h = mix64(h, sh);
        if self.dp_buf_len > 0 {
            for &w in &self.dp_buf[..usize::from(self.dp_buf_len).min(DP_BUF_WORDS)] {
                h = mix64(h, w);
            }
        }
        h
    }
    /// The format-12 layout: PI and DP registers and PI domain timings.
    #[inline(never)]
    pub(crate) fn legacy_bytes(&self) -> [u8; LEGACY_STATE_BYTES] {
        let mut out = [0; LEGACY_STATE_BYTES];
        crate::checkpoint::write_be_u32s(
            &mut out[..28],
            &[
                self.dram,
                self.cart,
                self.len,
                self.remaining,
                self.dp_start.unwrap_or(u32::MAX),
                self.dp_current,
                self.dp_status,
            ],
        );
        out[28..36].copy_from_slice(&self.pi_bsd);
        out
    }
    /// Inverse of [`CartState::bytes`]. A [`LEGACY_STATE_BYTES`] slice (format 12)
    /// decodes with no EEPROM, zero SRAM and MI_MODE 0.
    #[inline(never)]
    pub(crate) fn decode(bytes: &[u8]) -> Self {
        let word = |i: usize| u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap());
        let mut s = Self {
            dram: word(0),
            cart: word(4),
            len: word(8),
            remaining: word(12),
            dp_start: (word(16) != u32::MAX).then_some(word(16)),
            dp_current: word(20),
            dp_status: word(24),
            pi_bsd: bytes[28..36].try_into().unwrap(),
            ..Self::default()
        };
        if bytes.len() == LEGACY_STATE_BYTES {
            return s;
        }
        if bytes.len() != STATE_BYTES {
            s.malformed = true;
            return s;
        }
        s.mi_mode = word(36);
        s.to_cart = bytes[40] == 1;
        let kind = EepromKind::from_byte(bytes[41]);
        s.dp_buf_len = bytes[42];
        s.dp_end = (word(44) != u32::MAX).then_some(word(44));
        s.malformed = bytes[40] > 1 || kind.is_none() || bytes[43] != 0;
        s.dp_wait = word(48) & !(DP_DRAWING | DP_IRQ);
        s.dp_drawing = word(48) & DP_DRAWING != 0;
        s.dp_irq = word(48) & DP_IRQ != 0;
        s.eeprom.kind = kind.unwrap_or_default();
        s.eeprom.data = Arc::new(bytes[EEPROM_AT..SRAM_AT].try_into().unwrap());
        s.sram = Arc::new(bytes[SRAM_AT..DP_BUF_AT].try_into().unwrap());
        crate::checkpoint::read_be_u64s(&bytes[DP_BUF_AT..STATE_BYTES], &mut s.dp_buf);
        s
    }
    fn in_range(&self, ram: usize, has_flash: bool) -> bool {
        let len = self.len as usize;
        let end = u64::from(self.cart) + u64::from(self.len);
        let cart_ok = if has_flash && (flashram::BASE..flashram::END).contains(&self.cart) {
            end <= u64::from(flashram::END)
        } else if !has_flash && (SRAM..SRAM_END).contains(&self.cart) {
            u64::from(self.cart - SRAM) + u64::from(self.len) <= SRAM_BYTES as u64
        } else if (si::PIF_END..0x8000_0000).contains(&self.cart) {
            end <= 0x8000_0000
        } else {
            self.cart >= ROM && end <= u64::from(ROM_END)
        };
        // Odd lengths happen (Diddy Kong Racing): the exact byte count lands.
        self.cart % 2 == 0
            && self.dram % 2 == 0
            && self.len != 0
            && self.len <= 0x100_0000
            && self.dram as usize + len <= ram
            && cart_ok
    }
    /// The checks every restore applies. `rom` is kept for the caller's
    /// signature: ROM DMA may run past the image into open bus.
    pub(crate) fn valid(&self, ram: usize, _rom: usize, has_flash: bool) -> bool {
        let xbus = self.dp_status & 1 != 0;
        let dp_limit = if xbus { 4096 } else { ram };
        let eeprom_used = self.eeprom.kind.bytes();
        !self.malformed
            && self.dp_status & !7 == 0
            && self
                .pi_bsd
                .iter()
                .zip(PI_BSD_MASKS)
                .all(|(&v, m)| v & !m == 0)
            && self.dp_current % 8 == 0
            && (self.dp_current as usize) <= dp_limit
            && self
                .dp_start
                .is_none_or(|a| a % 8 == 0 && (a as usize) <= dp_limit)
            && self.dram % 2 == 0
            && (self.dram as usize) < ram
            && (self.cart == 0 || (self.cart % 2 == 0 && cart_mapped(self.cart, has_flash)))
            && self.mi_mode & !MI_MODE_READ == 0
            && self.eeprom.data[eeprom_used..].iter().all(|&b| b == 0)
            && (!has_flash || self.sram.iter().all(|&b| b == 0))
            && rdp::RdpState::valid_pending_cmd(&self.dp_buf, self.dp_buf_len)
            && (self.dp_wait == 0 || self.dp_drawing)
            && (!self.dp_irq || self.dp_wait != 0)
            // A held END exists only while frozen, and lies at or after CURRENT.
            && self.dp_end.is_none_or(|e| {
                self.dp_status & 2 != 0
                    && e % 8 == 0
                    && (e as usize) <= dp_limit
                    && self.dp_current <= e
            })
            && if self.remaining == 0 {
                self.len == 0
            } else {
                self.in_range(ram, has_flash) && self.remaining <= self.len.div_ceil(8)
            }
    }
}

struct CartDpc<'a> {
    state: &'a mut CartState,
    rdp: &'a mut rdp::RdpState,
    rdp_queue: &'a mut rdp::RdpHostQueue,
    dirty: &'a crate::pages::DirtyPages,
    profile: &'a mut crate::profile::FrameProfile,
    profiling: bool,
    from_rsp: bool,
    pc: u64,
    min_draw_steps: u32,
}

impl CartDpc<'_> {
    fn read_reg(state: &CartState, reg: u32) -> Option<u32> {
        match reg {
            0 => Some(state.dp_start.unwrap_or(state.dp_current)),
            1 => Some(state.dp_end.unwrap_or(state.dp_current)),
            2 => Some(state.dp_current),
            // Bit 9 END_VALID: an END is held by FREEZE.
            3 => Some(state.dp_status | u32::from(state.dp_end.is_some()) << 9),
            4..=7 => Some(0),
            _ => None,
        }
    }

    fn write_reg(
        &mut self,
        reg: u32,
        value: u32,
        ram: &mut [u8],
        dmem: &[u8; 4096],
        mi_interrupt: &mut u32,
    ) -> Result<Option<(usize, usize)>, ()> {
        match reg {
            0 => {
                // DPC_START
                let xbus = self.state.dp_status & 1 != 0;
                let limit = if xbus { 4096 } else { ram.len() };
                let start = value & 0x00ff_ffff;
                if start % 8 != 0 || start as usize > limit {
                    return Err(());
                }
                self.state.dp_start = Some(start);
                Ok(None)
            }
            1 => {
                // DPC_END: execute start..end (or current..end when chaining).
                let xbus = self.state.dp_status & 1 != 0;
                let limit = if xbus { 4096 } else { ram.len() };
                let end = value & 0x00ff_ffff;
                if end % 8 != 0 || end as usize > limit {
                    return Err(());
                }
                let start = self.state.dp_start.unwrap_or(self.state.dp_current);
                if start % 8 != 0 || start > end {
                    return Err(());
                }
                if self.state.dp_status & 2 != 0 {
                    // FREEZE: take the END but hold it (ares `n64/rdp/io.cpp`: END moves CURRENT
                    // to a pending START, and the flush waits for CLR_FREEZE).
                    self.state.dp_start = None;
                    self.state.dp_current = start;
                    self.state.dp_end = Some(end);
                    return Ok(None);
                }
                self.state.dp_start = None;
                self.run(start, end, ram, dmem, mi_interrupt)
            }
            3 => {
                // DPC_STATUS: bits 0/1 XBUS, 2/3 FREEZE, 4/5 FLUSH, 6..9 counter clears.
                if value & !0x3ff != 0 {
                    return Err(());
                }
                for pair in 0..3u32 {
                    let clr = (value >> (pair * 2)) & 1 != 0;
                    let set = (value >> (pair * 2 + 1)) & 1 != 0;
                    if clr && set {
                        return Err(());
                    }
                }
                let mut status = self.state.dp_status;
                if value & 1 != 0 {
                    status &= !1;
                } else if value & 2 != 0 {
                    status |= 1;
                }
                if value & 4 != 0 {
                    status &= !2;
                } else if value & 8 != 0 {
                    status |= 2;
                }
                if value & 16 != 0 {
                    status &= !4;
                } else if value & 32 != 0 {
                    status |= 4;
                }
                if (status ^ self.state.dp_status) & 1 != 0 {
                    // Switching between RDRAM and XBUS invalidates pending pointers.
                    self.state.dp_start = None;
                    self.state.dp_current = 0;
                    self.state.dp_buf.fill(0);
                    self.state.dp_buf_len = 0;
                    self.state.dp_end = None;
                }
                self.state.dp_status = status;
                if status & 2 == 0 {
                    if let Some(end) = self.state.dp_end.take() {
                        // CLR_FREEZE runs the held CURRENT..END; a START written since waits
                        // for the next END.
                        return self.run(self.state.dp_current, end, ram, dmem, mi_interrupt);
                    }
                }
                Ok(None)
            }
            _ => Err(()),
        }
    }

    /// Run the list at `start..end` (RDRAM, or DMEM with XBUS) and move CURRENT to `end`.
    fn run(
        &mut self,
        start: u32,
        end: u32,
        ram: &mut [u8],
        dmem: &[u8; 4096],
        mi_interrupt: &mut u32,
    ) -> Result<Option<(usize, usize)>, ()> {
        let xbus = self.state.dp_status & 1 != 0;
        let t0 = self.profiling.then(crate::profile::Stamp::now);
        let (s, e) = (start as usize, end as usize);
        self.state.dp_begin(self.min_draw_steps);
        let outcome = if self.rdp_queue.enabled {
            if !xbus && self.rdp_queue.overlaps(s, e.saturating_sub(s)) {
                self.rdp_queue.pending_rdram = Some((s, e));
                self.rdp_queue.pending_from_rsp = self.from_rsp;
                self.rdp_queue.pending_pc = self.pc;
                self.rdp_queue.sync_is_readback = true;
                self.rdp_queue.need_sync = true;
                self.state.dp_current = end;
                self.profile.rdp_lists += 1;
                return Ok(None);
            }
            let (out, _step) = if xbus {
                self.rdp_queue.stream_bytes_trusted(
                    self.rdp,
                    ram,
                    &dmem[s..e],
                    &mut self.state.dp_buf,
                    &mut self.state.dp_buf_len,
                    self.from_rsp,
                    self.pc,
                )?
            } else {
                self.rdp_queue.stream_rdram_trusted(
                    self.rdp,
                    ram,
                    s,
                    e,
                    &mut self.state.dp_buf,
                    &mut self.state.dp_buf_len,
                    self.from_rsp,
                    self.pc,
                )?
            };
            out
        } else if xbus {
            self.rdp.stream_bytes(
                ram,
                &dmem[s..e],
                (0, 0),
                &mut self.state.dp_buf,
                &mut self.state.dp_buf_len,
            )?
        } else {
            // Copy the RDRAM command slice into the RDP's reusable buffer so `ram` can be mutated cleanly.
            self.rdp.stream_rdram(
                ram,
                s,
                e,
                &mut self.state.dp_buf,
                &mut self.state.dp_buf_len,
            )?
        };
        if let Some(t) = t0 {
            self.profile.rdp_ns += t.elapsed_ns();
        }
        self.profile.rdp_lists += 1;
        self.profile.rdp_cmds += u64::from(outcome.cmds);
        self.state.dp_current = end;
        if outcome.sync_full {
            self.state.sync_full(mi_interrupt);
        }
        for &(lo, hi) in outcome.dirty_ranges() {
            self.dirty.mark_range(lo, hi - lo);
            self.rdp_queue.invalidate_gpu_fb_range(lo, hi - lo);
        }
        Ok(None)
    }
}

impl rsp::DpcBus for CartDpc<'_> {
    fn read_dpc(&self, reg: u32) -> Option<u32> {
        CartDpc::read_reg(self.state, reg)
    }

    fn write_dpc(
        &mut self,
        reg: u32,
        value: u32,
        ram: &mut [u8],
        dmem: &[u8; 4096],
        mi_interrupt: &mut u32,
    ) -> Option<Result<Option<(usize, usize)>, ()>> {
        Some(self.write_reg(reg, value, ram, dmem, mi_interrupt))
    }
}

impl Cartridge {
    /// RDRAM byte range `(start, len)` of the active PI DMA, if any.
    #[inline]
    pub(super) fn pi_dma_range(&self) -> Option<(usize, usize)> {
        (self.state.remaining > 0).then_some((self.state.dram as usize, self.state.len as usize))
    }

    /// Resume draining a paused RDP display list after a parallel sync barrier completes.
    /// Returns `Ok(true)` if a SYNC_FULL ran, so `MI_DP` may have been raised.
    pub(super) fn resume_rdp_pending(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
    ) -> Result<bool, ()> {
        let t0 = profiling.then(crate::profile::Stamp::now);
        if let Some((s, e)) = self.rdp_queue.pending_rdram.take() {
            let mut tmp = core::mem::take(&mut self.rdp_queue.pending_list);
            tmp.clear();
            tmp.extend_from_slice(&ram[s..e]);
            self.rdp_queue.pending_list = tmp;
            self.rdp_queue.pending_pos = 0;
        }
        let (outcome, _step) = self.rdp_queue.drain_pending(
            &mut self.rdp,
            ram,
            &mut self.state.dp_buf,
            &mut self.state.dp_buf_len,
        )?;
        if let Some(t) = t0 {
            profile.rdp_ns += t.elapsed_ns();
        }
        profile.rdp_cmds += u64::from(outcome.cmds);
        for &(lo, hi) in outcome.dirty_ranges() {
            dirty.mark_range(lo, hi - lo);
            self.rdp_queue.invalidate_gpu_fb_range(lo, hi - lo);
        }
        if outcome.sync_full {
            self.state.sync_full(&mut mi.mi_interrupt);
            return Ok(true);
        }
        Ok(false)
    }

    /// A restored state this cartridge could have produced: [`CartState::valid`]
    /// plus the save chips this ROM was loaded with.
    pub(crate) fn accepts_state(
        &self,
        s: &CartState,
        flash: &flashram::FlashRam,
        ram: usize,
    ) -> bool {
        flash.kind == self.flash.kind
            && flash.valid()
            && s.valid(ram, self.rom.len(), self.flash.is_present())
            && s.eeprom.kind == self.state.eeprom.kind
            && s.dp_wait <= self.min_draw_steps
            && (self.min_draw_steps != 0 || !s.dp_drawing)
    }

    pub(super) fn read(&self, p: u32, size: u32, mi: &ViState) -> Option<u64> {
        if (rsp::DMEM_BASE..rsp::MEM_END).contains(&p) {
            return self.rsp.read_mem(p, size);
        }
        if ai::Audio::decodes(p) {
            return self.audio.read(p, size);
        }
        if (PI_SPACE..ROM_END).contains(&p) && matches!(size, 1 | 2 | 4 | 8) {
            // PI domains: ROM (open bus past the image), SRAM, open bus elsewhere.
            if p.checked_add(size)? > ROM_END {
                return None;
            }
            if p >= ROM {
                let at = (p - ROM) as usize;
                return Some(
                    (at..at + size as usize)
                        .fold(0, |v, i| (v << 8) | u64::from(rom_byte(&self.rom, i))),
                );
            }
            if self.flash.is_present()
                && (flashram::BASE..flashram::END).contains(&p)
                && p + size <= flashram::END
            {
                return Some(self.flash.peek_cpu(p, size, bus_byte));
            }
            if !self.flash.is_present() && (SRAM..SRAM_END).contains(&p) && p + size <= SRAM_END {
                let at = (p - SRAM) as usize;
                let b = &self.state.sram[at..at + size as usize];
                return Some(b.iter().fold(0, |v, &x| (v << 8) | u64::from(x)));
            }
            return Some(open_bus(p, size));
        }
        // Locked-out PIF ROM (0x1FC0_0000..0x1FD0_0000, repeats every 2 KiB; offsets < 0x7C0).
        // After boot lockout all reads return 0 (N64brew Serial_Interface; ares pif.cpp, ISC).
        if (si::PIF_START..si::PIF_END).contains(&p)
            && matches!(size, 1 | 2 | 4 | 8)
            && (p & 0x7FF) + size <= 0x7C0
        {
            return Some(0);
        }
        // PI Domain 1 Address 3 (0x1FD0_0000..0x8000_0000): unmapped PI open bus
        // (N64brew Parallel_Interface; ares, ISC). Probed by Star Fox 64 at 0xBFF0_0000.
        if (si::PIF_END..0x8000_0000).contains(&p)
            && matches!(size, 1 | 2 | 4 | 8)
            && p.checked_add(size)? <= 0x8000_0000
        {
            return Some(open_bus(p, size));
        }
        if size != 4 {
            return None;
        }
        if let Some(v) = self.rsp.peek_reg(p) {
            return Some(u64::from(v));
        }
        if (rdp::START..=rdp::TMEM).contains(&p) && p % 4 == 0 {
            return CartDpc::read_reg(&self.state, (p - rdp::START) / 4).map(u64::from);
        }
        let v = match p {
            vi::MI_MODE => self.state.mi_mode,
            vi::MI_VERSION => vi::MI_VERSION_VALUE,
            PI_DRAM => self.state.dram,
            PI_CART => self.state.cart,
            // Length registers read back as 0x7F on hardware.
            PI_READ | PI_WRITE => 0x7F,
            PI_STATUS => {
                u32::from(self.state.remaining != 0)
                    | (u32::from(mi.mi_interrupt & MI_PI != 0) << 3)
            }
            p if (PI_BSD_START..=PI_BSD_END).contains(&p) && p % 4 == 0 => {
                u32::from(self.state.pi_bsd[((p - PI_BSD_START) / 4) as usize])
            }
            // Unused PI register slots 0x34..=0x3C read as 0 here (hardware returns the
            // PI bus latch for 0x34/0x38 and 0 for 0x3C; writes are ignored).
            p if (PI_BSD_END + 4..PI_DRAM + 0x40).contains(&p) && p % 4 == 0 => 0,
            // Post-IPL3 initialized RDRAM Interface defaults (libultra osInitialize checks RI_SELECT).
            p if (RI_BASE..=RI_END).contains(&p) && p % 4 == 0 => match (p - RI_BASE) / 4 {
                0 => 0x0e,        // RI_MODE
                1 => 0x40,        // RI_CONFIG
                3 => 0x14,        // RI_SELECT (already calibrated)
                4 => 0x0006_3634, // RI_REFRESH
                _ => 0,
            },
            // RDRAM device registers as IPL3 leaves them; stores are accepted and dropped.
            p if (RDRAM_REGS..RDRAM_REGS_END).contains(&p) && p % 4 == 0 => {
                match (p & 0x3FF) / 4 {
                    0 => 0xB419_0010, // RDRAM_CONFIG / DEVICE_TYPE
                    2 => 0x2B3B_1A0B, // RDRAM_DELAY
                    3 => 0xC0C0_C0C0, // RDRAM_MODE
                    _ => 0,
                }
            }
            _ => return None,
        };
        Some(u64::from(v))
    }

    /// Guest-side read with hardware side effects (SP_SEMAPHORE test-and-set, FlashRAM status latch).
    pub(super) fn read_guest(&mut self, p: u32, size: u32, mi: &ViState) -> Option<u64> {
        if size == 4 && p == rsp::SP_SEMAPHORE {
            return self.rsp.read_reg(p).map(u64::from);
        }
        if self.flash.is_present()
            && (flashram::BASE..flashram::END).contains(&p)
            && matches!(size, 1 | 2 | 4 | 8)
            && p.checked_add(size)? <= flashram::END
        {
            return Some(self.flash.read_cpu(p, size, bus_byte));
        }
        self.read(p, size, mi)
    }

    pub(super) fn write_mem(&mut self, p: u32, size: u32, value: u64) -> Option<Result<(), ()>> {
        if (rsp::DMEM_BASE..rsp::MEM_END).contains(&p) {
            return Some(self.rsp.write_mem(p, size, value));
        }
        if self.flash.is_present() && (flashram::BASE..flashram::END).contains(&p) {
            if p.checked_add(size).is_none_or(|end| end > flashram::END) {
                return Some(Err(()));
            }
            return Some(self.flash.write_cpu(p, size, value));
        }
        if !self.flash.is_present() && (SRAM..SRAM_END).contains(&p) {
            if !matches!(size, 1 | 2 | 4 | 8)
                || p.checked_add(size).is_none_or(|end| end > SRAM_END)
            {
                return Some(Err(()));
            }
            let at = (p - SRAM) as usize;
            let n = size as usize;
            Arc::make_mut(&mut self.state.sram)[at..at + n]
                .copy_from_slice(&value.to_be_bytes()[8 - n..]);
            return Some(Ok(()));
        }
        // Cartridge ROM (PI Domain 1 Address 2) is read-only: CPU stores do not fault
        // and leave ROM contents unchanged (matching RDRAM-to-ROM PI DMA). @ref LLP 0005#d1
        if (ROM..ROM_END).contains(&p)
            && matches!(size, 1 | 2 | 4 | 8)
            && p.checked_add(size).is_some_and(|end| end <= ROM_END)
        {
            return Some(Ok(()));
        }
        // Writes to the locked-out PIF ROM window (and its 2 KiB mirrors) are ignored.
        if (si::PIF_START..si::PIF_END).contains(&p)
            && matches!(size, 1 | 2 | 4 | 8)
            && (p & 0x7FF) + size <= 0x7C0
        {
            return Some(Ok(()));
        }
        None
    }

    // None delegates to the shared SI/VI decoder. Errors are precise faults.
    pub(super) fn write_register(
        &mut self,
        p: u32,
        value: u32,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
        pc: u64,
    ) -> Option<Result<(), ()>> {
        match p {
            p if p == si::PIF_RAM + 60 && value == 8 => {} // No boot watchdog.
            p if p == rsp::SP_PC || (rsp::SP_BASE..rsp::SP_BASE + 0x20).contains(&p) => {
                return Some(
                    self.rsp
                        .write_reg(p, value, ram.len(), &mut mi.mi_interrupt),
                );
            }
            p if ai::Audio::decodes(p) => {
                return Some(self.audio.write(p, value, ram.len(), &mut mi.mi_interrupt));
            }
            PI_DRAM..=PI_STATUS => {
                if !self.write_pi(p, value, ram.len(), mi) {
                    return Some(Err(()));
                }
            }
            PI_BSD_START..=PI_BSD_END if p % 4 == 0 => {
                let idx = ((p - PI_BSD_START) / 4) as usize;
                self.state.pi_bsd[idx] = (value as u8) & PI_BSD_MASKS[idx];
            }
            p if (PI_BSD_END + 4..PI_DRAM + 0x40).contains(&p) && p % 4 == 0 => {}
            RI_BASE..=RI_END if p % 4 == 0 => {} // RDRAM already initialized.
            RDRAM_REGS..RDRAM_REGS_END if p % 4 == 0 => {}
            p if (rdp::START..=rdp::TMEM).contains(&p) && p % 4 == 0 => {
                let reg = (p - rdp::START) / 4;
                let mut dpc = CartDpc {
                    state: &mut self.state,
                    rdp: &mut self.rdp,
                    rdp_queue: &mut self.rdp_queue,
                    dirty,
                    profile,
                    profiling,
                    from_rsp: false,
                    pc,
                    min_draw_steps: self.min_draw_steps,
                };
                match dpc.write_reg(reg, value, ram, self.rsp.dmem_slice(), &mut mi.mi_interrupt) {
                    Ok(Some((lo, hi))) => dirty.mark_range(lo, hi - lo),
                    Ok(None) => {}
                    Err(()) => return Some(Err(())),
                }
            }
            vi::MI_MODE => {
                self.state.mi_mode = mi_mode_write(self.state.mi_mode, value);
                if value & rdp::CLEAR_DP != 0 {
                    mi.mi_interrupt &= !rdp::MI_DP;
                }
            }
            _ => return None,
        }
        Some(Ok(()))
    }

    /// Model aligned transfers only. Time is an instruction budget, not
    /// physical PI timing. All data lands together at completion.
    fn write_pi(&mut self, p: u32, value: u32, ram: usize, mi: &mut ViState) -> bool {
        if p == PI_STATUS {
            // Bit 0 resets the DMA controller (cancelling a transfer), bit 1
            // acknowledges the interrupt. libultra writes both at once.
            if value & 1 != 0 {
                self.state.remaining = 0;
                self.state.len = 0;
            }
            if value & 2 != 0 {
                mi.mi_interrupt &= !MI_PI;
            }
            return true;
        }
        if self.state.remaining != 0 {
            return false;
        }
        match p {
            PI_DRAM => {
                let dram = value & 0x00FF_FFFE;
                if dram as usize >= ram {
                    return false;
                }
                self.state.dram = dram;
            }
            PI_CART => {
                let cart = value & !1;
                if !cart_mapped(cart, self.flash.is_present()) {
                    return false;
                }
                self.state.cart = cart;
            }
            PI_READ | PI_WRITE => {
                // Hardware PI_RD_LEN / PI_WR_LEN are 24-bit registers (`(value & 0x00FF_FFFF) + 1`).
                // @ref LLP 0005#d1
                let (old_len, old_dir) = (self.state.len, self.state.to_cart);
                self.state.len = (value & 0x00FF_FFFF) + 1;
                self.state.to_cart = p == PI_READ;
                if !self.state.in_range(ram, self.flash.is_present()) {
                    self.state.len = old_len;
                    self.state.to_cart = old_dir;
                    return false;
                }
                self.state.remaining = 1 + self.state.len.div_ceil(8);
            }
            _ => return false,
        }
        true
    }

    /// Land a finished PI transfer.
    fn complete_pi(&mut self, ram: &mut [u8], dirty: &crate::pages::DirtyPages) {
        let pi = &mut self.state;
        let (d, n) = (pi.dram as usize, pi.len as usize);
        let wrote_rdram = !pi.to_cart;
        if self.flash.is_present() && (flashram::BASE..flashram::END).contains(&pi.cart) {
            if pi.to_cart {
                self.flash.dma_write(pi.cart, &ram[d..d + n]);
            } else {
                self.flash.dma_read(pi.cart, &mut ram[d..d + n], bus_byte);
                dirty.mark_range(d, n);
            }
        } else if !self.flash.is_present() && (SRAM..SRAM_END).contains(&pi.cart) {
            let s = (pi.cart - SRAM) as usize;
            if pi.to_cart {
                Arc::make_mut(&mut pi.sram)[s..s + n].copy_from_slice(&ram[d..d + n]);
            } else {
                ram[d..d + n].copy_from_slice(&pi.sram[s..s + n]);
                dirty.mark_range(d, n);
            }
        } else if (si::PIF_END..0x8000_0000).contains(&pi.cart) {
            // PI Domain 1 Address 3 (unmapped PI bus): writes drop, reads return open bus.
            // @ref LLP 0005#d1
            if !pi.to_cart {
                for (i, b) in ram[d..d + n].iter_mut().enumerate() {
                    *b = bus_byte(pi.cart.wrapping_add(i as u32));
                }
                dirty.mark_range(d, n);
            }
        } else if !pi.to_cart {
            // RDRAM to ROM is dropped; ROM to RDRAM reads open bus past the image.
            let s = (pi.cart - ROM) as usize;
            if let Some(src) = self.rom.get(s..s + n) {
                ram[d..d + n].copy_from_slice(src);
            } else {
                for (i, b) in ram[d..d + n].iter_mut().enumerate() {
                    *b = rom_byte(&self.rom, s + i);
                }
            }
            dirty.mark_range(d, n);
        }
        pi.len = 0;
        if wrote_rdram {
            self.rdp_queue.invalidate_gpu_fb_range(d, n);
        }
    }

    #[inline]
    /// Direct fast path for RSP `MTC0 c8/c9` (`DPC_START`/`DPC_END`) when the parallel
    /// RDP queue is active in RDRAM mode without freeze/overlap/sync-pending.
    /// Returns `None` (leaving all state untouched) to fall back to `tick_rsp_only`,
    /// or `Some(Ok(mi_changed))` / `Some(Err(fault))` after retiring the tick.
    /// @ref LLP 0003#d4
    /// @ref LLP 0004#d8
    pub(crate) fn tick_rsp_dpc_fast(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
        profile: &mut crate::profile::FrameProfile,
        pc: u64,
        cache: &rsp::ImemCache,
        rdp_guard: bool,
    ) -> Option<Result<bool, rsp::RspFault>> {
        if self.min_draw_steps != 0
            || self.rsp.dma_remaining() == 1
            || self.rsp.halted()
            || self.rsp.single_step()
            || (self.state.dp_status & 3) != 0
        {
            return None;
        }
        let pc_i = (self.rsp.pc as usize >> 2) & 1023;
        if pc_i >= cache.jit_end {
            return None;
        }
        let instr = cache.words[pc_i];
        if (instr >> 21) != 0x204 {
            return None;
        }
        let rd = (instr >> 11) & 31;
        if rd == 9
            && self.rdp_queue.enabled
            && self.rdp_queue.active == rdp_guard
            && !self.rdp_queue.need_sync
            && !self.rdp_queue.want_push
        {
            let rt = ((instr >> 16) & 31) as usize;
            let val = self.rsp.gpr[rt];
            let end = val & 0x00ff_ffff;
            let start = self.state.dp_start.unwrap_or(self.state.dp_current);
            if (end & 7) != 0
                || (start & 7) != 0
                || start > end
                || (end as usize) > ram.len()
                || self.rdp_queue.overlaps(start as usize, (end - start) as usize)
            {
                return None;
            }
            self.rsp.advance_dma_countdown(1);
            let rsp_pc = self.rsp.pc;
            let stream_res = self.rdp_queue.stream_rdram_trusted(
                &mut self.rdp,
                ram,
                start as usize,
                end as usize,
                &mut self.state.dp_buf,
                &mut self.state.dp_buf_len,
                true,
                pc,
            );
            match stream_res {
                Err(()) => Some(Err(rsp::RspFault::BadRegisterWrite {
                    pc: rsp_pc,
                    reg: 9,
                    value: val,
                })),
                Ok((outcome, _)) => {
                    self.state.dp_start = None;
                    self.state.dp_current = end;
                    let delay = self.rsp.next_pc;
                    self.rsp.pc = delay;
                    self.rsp.next_pc = (delay + 4) & 0xFFC;
                    profile.rsp_steps += 1;
                    profile.rdp_lists += 1;
                    profile.rdp_cmds += u64::from(outcome.cmds);
                    for &(lo, hi) in outcome.dirty_ranges() {
                        dirty.mark_range(lo, hi - lo);
                        self.rdp_queue.invalidate_gpu_fb_range(lo, hi - lo);
                    }
                    let mut mi_changed = false;
                    if outcome.sync_full {
                        let before = mi.mi_interrupt;
                        self.state.sync_full(&mut mi.mi_interrupt);
                        mi_changed = mi.mi_interrupt != before;
                    }
                    Some(Ok(mi_changed))
                }
            }
        } else if rd == 8 {
            let rt = ((instr >> 16) & 31) as usize;
            let start = self.rsp.gpr[rt] & 0x00ff_ffff;
            if (start & 7) != 0 || (start as usize) > ram.len() {
                return None;
            }
            self.rsp.advance_dma_countdown(1);
            self.state.dp_start = Some(start);
            let delay = self.rsp.next_pc;
            self.rsp.pc = delay;
            self.rsp.next_pc = (delay + 4) & 0xFFC;
            profile.rsp_steps += 1;
            Some(Ok(false))
        } else {
            None
        }
    }

    #[inline]
    /// Execute one non-quiet (or DMA-landing) RSP tick without ticking PI/Flash/AI.
    /// Used by `fold_trivial_spin` while the CPU sits in `b .; nop` inside a proven
    /// device-quiet window, eliminating per-DMA/per-DPC round-trips through `rdp_step_chunk`.
    pub(crate) fn tick_rsp_only(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
        pc: u64,
    ) -> Result<bool, rsp::RspFault> {
        let rdp_before = profile.rdp_ns;
        let timed = profiling && !self.rsp.next_tick_quiet(false);
        let t0 = timed.then(crate::profile::Stamp::now);
        let mut dpc = CartDpc {
            state: &mut self.state,
            rdp: &mut self.rdp,
            rdp_queue: &mut self.rdp_queue,
            dirty,
            profile,
            profiling,
            from_rsp: true,
            pc,
            min_draw_steps: self.min_draw_steps,
        };
        let outcome = self
            .rsp
            .tick_with_dpc(ram, &mut mi.mi_interrupt, &mut dpc)?;
        if let Some(t) = t0 {
            let elapsed = t.elapsed_ns();
            let nested_rdp = profile.rdp_ns.saturating_sub(rdp_before);
            profile.rsp_ns += elapsed.saturating_sub(nested_rdp);
        }
        if outcome.executed_instr {
            profile.rsp_steps += 1;
            profile.rsp_timed_steps += u64::from(timed);
        }
        if outcome.dma_completed {
            profile.sp_dmas += 1;
        }
        if let Some((start, end)) = outcome.dram_written {
            let len = end - start;
            dirty.mark_range(start, len);
            self.rdp_queue.invalidate_gpu_fb_range(start, len);
        }
        Ok(outcome.mi_changed)
    }

    pub(super) fn tick(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
        pc: u64,
    ) -> Result<bool, rsp::RspFault> {
        let mut mi_changed = false;
        if self.state.remaining != 0 {
            self.state.remaining -= 1;
            if self.state.remaining == 0 {
                self.complete_pi(ram, dirty);
                profile.pi_dmas += 1;
                mi.mi_interrupt |= MI_PI;
                mi_changed = true;
            }
        }
        if self.state.dp_wait != 0 {
            self.state.dp_wait -= 1;
            if self.state.dp_wait == 0 && self.state.dp_irq {
                self.state.dp_irq = false;
                self.state.dp_drawing = false;
                mi.mi_interrupt |= rdp::MI_DP;
                mi_changed = true;
            }
        }
        self.flash.tick();
        if self.rsp.is_active() {
            mi_changed |= self.tick_rsp_only(ram, dirty, mi, profile, profiling, pc)?;
        }
        if self.audio.advance(1, ram, &mut mi.mi_interrupt) {
            mi_changed = true;
        }
        Ok(mi_changed)
    }

    /// The RSP is about to hand the RDP work whose time counts. The fast paths clock a whole span
    /// at once, so the span must end before this instruction. A DMA landing in IMEM on this tick
    /// may replace the instruction, so the span ends before that too.
    #[inline]
    pub(crate) fn rsp_starts_timed_draw(&self) -> bool {
        // MTC0 to DPC_END or DPC_STATUS.
        self.min_draw_steps != 0
            && (matches!(self.rsp.fetch_pc() & 0xFFE0_F800, 0x4080_4800 | 0x4080_5800)
                || (self.rsp.dma_remaining() == 1 && self.rsp.dma_writes_imem()))
    }

    #[inline(always)]
    pub(crate) fn sync_rsp_dpc_regs(&mut self) {
        self.rsp.set_dpc_regs([
            self.state.dp_start.unwrap_or(self.state.dp_current),
            self.state.dp_end.unwrap_or(self.state.dp_current),
            self.state.dp_current,
            self.state.dp_status | (u32::from(self.state.dp_end.is_some()) << 9),
        ]);
    }

    /// [`rsp::Rsp::run_quiet`] with this cartridge's DPC: up to `max` RSP
    /// ticks the rest of the machine cannot observe. The caller clocks PI,
    /// AI, SI and VI for them. Profiled as one span.
    pub(super) fn run_quiet_rsp(
        &mut self,
        max: u64,
        dmem_observed: bool,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
    ) -> rsp::QuietBatch {
        let t0 = profiling.then(crate::profile::Stamp::now);
        let mut dpc = CartDpc {
            state: &mut self.state,
            rdp: &mut self.rdp,
            rdp_queue: &mut self.rdp_queue,
            dirty,
            profile,
            profiling,
            from_rsp: true,
            pc: 0,
            min_draw_steps: self.min_draw_steps,
        };
        let before = mi.mi_interrupt;
        let batch = self
            .rsp
            .run_quiet(max, dmem_observed, ram, &mut mi.mi_interrupt, &mut dpc);
        debug_assert_eq!(before, mi.mi_interrupt, "a quiet tick changed MI");
        if let Some(t) = t0 {
            // Quiet ticks never reach the RDP, so nothing nested to subtract.
            let ns = t.elapsed_ns();
            profile.rsp_ns += ns;
            profile.rsp_batch_ns += ns;
            profile.rsp_batch_steps += batch.instrs;
            profile.rsp_timed_steps += batch.instrs;
        }
        profile.rsp_steps += batch.instrs;
        batch
    }
}

/// Apply an MI_MODE store (write format) to MI_MODE (read format): bits 6..0
/// set the init length; 7/8 clear/set init mode, 9/10 clear/set ebus test
/// mode, 12/13 clear/set RDRAM register mode. Bit 11 (clear DP) is the caller's.
fn mi_mode_write(mode: u32, value: u32) -> u32 {
    let mut m = (mode & !0x7F) | (value & 0x7F);
    for (clear, set, bit) in [(7, 8, 7), (9, 10, 8), (12, 13, 9)] {
        if value >> clear & 1 != 0 {
            m &= !(1 << bit);
        }
        if value >> set & 1 != 0 {
            m |= 1 << bit;
        }
    }
    m & MI_MODE_READ
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_ieee_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn mi_mode_set_and_clear_pairs() {
        assert_eq!(mi_mode_write(0, 0x100 | 0x400 | 0x2000 | 0x15), 0x395);
        assert_eq!(mi_mode_write(0x395, 0x80 | 0x200 | 0x1000), 0);
        assert_eq!(mi_mode_write(0x380, rdp::CLEAR_DP), 0x380);
    }

    #[test]
    fn open_bus_repeats_the_low_address_half() {
        assert_eq!(open_bus(0x1000_1234, 4), 0x1234_1234);
        assert_eq!(open_bus(0x1000_1236, 2), 0x1234);
        assert_eq!(open_bus(0x1000_1237, 1), 0x34);
        assert_eq!(rom_byte(&[], 0x1234), 0x12);
        assert_eq!(rom_byte(&[], 0x1237), 0x34);
    }

    #[test]
    fn state_bytes_round_trip_with_saves() {
        let mut s = CartState::default();
        s.mi_mode = 0x80;
        s.eeprom.kind = EepromKind::Eeprom4K;
        assert!(s.eeprom.write_block(3, &[1, 2, 3, 4, 5, 6, 7, 8]));
        Arc::make_mut(&mut s.sram)[SRAM_BYTES - 1] = 9;
        let bytes = s.bytes();
        let back = CartState::decode(&bytes);
        assert_eq!(back, s);
        assert!(back.valid(RDRAM_SIZE, 0, false));
        assert_eq!(s.hash_into(7), fnv(7, &bytes));
        let legacy = CartState::decode(&bytes[..LEGACY_STATE_BYTES]);
        assert_eq!(legacy.eeprom.kind, EepromKind::None);
        let mut bad = bytes;
        bad[41] = 3;
        assert!(!CartState::decode(&bad).valid(RDRAM_SIZE, 0, false));
        // 4 Kbit chips never hold bytes past 512.
        let mut bad = bytes;
        bad[EEPROM_AT + 600] = 1;
        assert!(!CartState::decode(&bad).valid(RDRAM_SIZE, 0, false));
    }

    #[test]
    fn held_dpc_end_round_trips_and_is_checked() {
        let mut s = CartState {
            dp_status: 2,
            dp_current: 0x2000,
            dp_end: Some(0x2030),
            ..CartState::default()
        };
        let bytes = s.bytes();
        let back = CartState::decode(&bytes);
        assert_eq!(back, s);
        assert!(back.valid(RDRAM_SIZE, 0, false));
        assert_eq!(s.hash_into(7), fnv(7, &bytes));
        assert_ne!(CartState::default().hash_into(7), s.hash_into(7));
        // The reserved bytes after it must be zero.
        let mut bad = bytes;
        bad[50] = 1;
        assert!(!CartState::decode(&bad).valid(RDRAM_SIZE, 0, false));
        // A held END needs FREEZE, alignment, and CURRENT at or before it.
        s.dp_status = 0;
        assert!(!s.valid(RDRAM_SIZE, 0, false));
        s.dp_status = 2;
        s.dp_end = Some(0x2034);
        assert!(!s.valid(RDRAM_SIZE, 0, false));
        s.dp_end = Some(0x1ff8);
        assert!(!s.valid(RDRAM_SIZE, 0, false));
        s.dp_end = Some(RDRAM_SIZE as u32 + 8);
        assert!(!s.valid(RDRAM_SIZE, 0, false));
    }

    fn real_rom(code: &[u8; 4]) -> Vec<u8> {
        let mut rom = vec![0u8; 0x1000 + PAYLOAD];
        rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
        rom[0x3B..0x3F].copy_from_slice(code);
        rom[0x40..0x48].copy_from_slice(b"BOOTCODE"); // unknown IPL3: CIC-6102 rules
        rom[0x1000..0x1004].copy_from_slice(&0x1234_5678u32.to_be_bytes());
        rom
    }

    #[test]
    fn zero_ipl3_keeps_the_reset_state() {
        let mut rom = real_rom(b"NXXE");
        rom[0x40..0x48].fill(0);
        let m = load(&rom, 4).unwrap();
        assert_eq!(m.cpu.gpr, [0; 32]);
        assert_eq!(m.system.as_ref().unwrap().status, cop0::STATUS_RESET);
        assert_eq!(m.ram[0x300..0x320], [0; 32]);
        let cart = m.cartridge.as_ref().unwrap();
        assert_eq!(cart.state, CartState::default());
        assert_eq!(cart.rsp.dmem[..], [0; 4096]);
        assert_eq!(
            m.serial.as_ref().unwrap().pif_read(si::PIF_RAM + 0x24, 4),
            Some(0)
        );
        assert!(m.video.as_ref().unwrap().flexible);
    }

    #[test]
    fn real_ipl3_leaves_post_boot_state() {
        let rom = real_rom(b"NXXP");
        assert_eq!(
            Cic::detect(&rom),
            Some(Cic {
                id: 6102,
                seed: 0x3F,
                entry_offset: 0
            })
        );
        let m = load(&rom, 8).unwrap();
        let word = |at: usize| u32::from_be_bytes(m.ram[at..at + 4].try_into().unwrap());
        assert_eq!(word(0x400), 0x1234_5678);
        assert_eq!(word(0x300), 0); // PAL
        assert_eq!(word(0x308), 0xB000_0000);
        assert_eq!(word(0x310), 0x3F);
        assert_eq!(word(0x314), 6);
        assert_eq!(word(0x318), EXPANDED_RDRAM_SIZE as u32);
        assert_eq!(word(0x3F0), 0); // CIC-6105 only
        assert_eq!(m.cpu.gpr[29], 0xFFFF_FFFF_A400_1FF0);
        assert_eq!(m.cpu.gpr[22], 0x3F);
        assert_eq!(m.cpu.gpr[31], 0xFFFF_FFFF_A400_1554);
        assert_eq!(m.system.as_ref().unwrap().status, 0x3400_0000);
        assert!(m.system.as_ref().unwrap().valid());
        let cart = m.cartridge.as_ref().unwrap();
        // CIC-6102 IPL3 clears DMEM and IMEM before jumping to the entry point.
        assert_eq!(&cart.rsp.dmem[..], &[0u8; 4096]);
        assert_eq!(&cart.rsp.imem[..], &[0u8; 4096]);
        assert_eq!(
            cart.state.pi_bsd,
            [0x40, 0x12, 0x07, 0x03, 0x05, 0x0C, 0x0D, 0x02]
        );
        assert_eq!(cart.state.eeprom.kind, EepromKind::Eeprom4K);
        assert!(cart.accepts_state(&cart.state, &cart.flash, m.ram.len()));
        assert_eq!(
            m.serial.as_ref().unwrap().pif_read(si::PIF_RAM + 0x24, 4),
            Some(0x0000_3F3F)
        );
        assert_eq!(eeprom_kind(&real_rom(b"NPDE")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NCWE")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NNBE")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NEVJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NRZE")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NRZP")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NCZJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"N3DJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NUBJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"ND2J")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"ND6J")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NGCE")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NGTJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NIMJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NPPJ")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"NR7J")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"ND3J")), EepromKind::Eeprom16K);
        assert_eq!(eeprom_kind(&real_rom(b"ND4J")), EepromKind::Eeprom16K);
        // 4 Kbit EEPROM titles must not be misclassified as 16 Kbit.
        assert_eq!(eeprom_kind(&real_rom(b"NNAE")), EepromKind::Eeprom4K);
        assert_eq!(eeprom_kind(&real_rom(b"NPGE")), EepromKind::Eeprom4K);
        assert_eq!(eeprom_kind(&real_rom(b"NYKJ")), EepromKind::Eeprom4K);
        assert_eq!(eeprom_kind(&real_rom(b"ND3E")), EepromKind::Eeprom4K);
        assert_eq!(eeprom_kind(&real_rom(b"ND4E")), EepromKind::Eeprom4K);
        // N64brew Advanced Homebrew ROM Header ("ED" + save nibble at 0x3F).
        for (cfg, want) in [
            (0x00u8, EepromKind::None),
            (0x10u8, EepromKind::Eeprom4K),
            (0x20u8, EepromKind::Eeprom16K),
            (0x30u8, EepromKind::None),
            (0x50u8, EepromKind::None),
        ] {
            let mut hb = real_rom(b"NEDE");
            hb[0x3F] = cfg;
            assert_eq!(eeprom_kind(&hb), want, "homebrew cfg {cfg:#x}");
        }
        assert_eq!(tv_type(&real_rom(b"NXXE")), 1);
        assert_eq!(tv_type(&real_rom(b"NXXB")), 2);
    }

    #[test]
    fn sram_and_rom_reads_past_the_image() {
        let mut m = load(&real_rom(b"NXXE"), 4).unwrap();
        let mi = ViState::default();
        let cart = m.cartridge.as_mut().unwrap();
        assert_eq!(cart.write_mem(SRAM + 2, 2, 0xBEEF), Some(Ok(())));
        assert_eq!(cart.read(SRAM, 4, &mi), Some(0x0000_BEEF));
        assert_eq!(cart.read(SRAM + 3, 1, &mi), Some(0xEF));
        assert_eq!(cart.write_mem(SRAM + 8, 8, 0x0123_4567_89AB_CDEF), Some(Ok(())));
        assert_eq!(cart.read(SRAM + 8, 8, &mi), Some(0x0123_4567_89AB_CDEF));
        assert_eq!(cart.write_mem(SRAM_END - 2, 4, 0), Some(Err(())));
        assert_eq!(cart.write_mem(SRAM_END - 4, 8, 0), Some(Err(())));
        let past = ROM + cart.rom.len() as u32;
        assert_eq!(
            cart.read(past, 4, &mi),
            Some(u64::from((past & 0xFFFF) * 0x10001))
        );
        assert_eq!(cart.read(ROM + 0x1000, 2, &mi), Some(0x1234));
        assert_eq!(cart.read(vi::MI_VERSION, 4, &mi), Some(0x0202_0102));
    }

    #[test]
    fn only_a_listed_game_accepts_a_draw_wait() {
        let listed = load(&real_rom(b"NDOE"), 8).unwrap();
        let other = load(&real_rom(b"NXXE"), 8).unwrap();
        let accepts = |m: &Machine, wait, drawing, irq| {
            let cart = m.cartridge.as_deref().unwrap();
            let mut s = cart.state.clone();
            (s.dp_wait, s.dp_drawing, s.dp_irq) = (wait, drawing, irq);
            let s = CartState::decode(&s.bytes());
            assert_eq!((s.dp_wait, s.dp_drawing, s.dp_irq), (wait, drawing, irq));
            cart.accepts_state(&s, &cart.flash, m.ram.len())
        };
        for (wait, drawing, irq, ok) in [
            (820_000, true, true, true),
            (1, true, false, true),
            (0, true, false, true),
            (820_001, true, false, false),
            (1, false, false, false),
            (0, true, true, false),
        ] {
            assert_eq!(accepts(&listed, wait, drawing, irq), ok, "{wait} {drawing} {irq}");
            assert!(!accepts(&other, wait, drawing, irq));
        }
        assert!(accepts(&listed, 0, false, false) && accepts(&other, 0, false, false));
    }

    #[test]
    fn pi_dma_round_trips_sram_and_reset_cancels() {
        let mut m = load(&real_rom(b"NXXE"), 4).unwrap();
        let mut mi = ViState::default();
        let dirty = crate::pages::DirtyPages::new(m.ram.len());
        m.ram[0x2000..0x2004].copy_from_slice(&[1, 2, 3, 4]);
        let cart = m.cartridge.as_mut().unwrap();
        let mut ram = std::mem::take(&mut m.ram);
        fn write(
            cart: &mut Cartridge,
            ram: &mut [u8],
            mi: &mut ViState,
            dirty: &crate::pages::DirtyPages,
            p: u32,
            v: u32,
        ) -> Option<Result<(), ()>> {
            let mut prof = crate::profile::FrameProfile::default();
            cart.write_register(p, v, ram, dirty, mi, &mut prof, false, 0)
        }
        // RDRAM to SRAM (PI_RD_LEN), odd length.
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_DRAM, 0x2000),
            Some(Ok(()))
        );
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_CART, SRAM + 0x10),
            Some(Ok(()))
        );
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_READ, 2),
            Some(Ok(()))
        );
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_DRAM, 0x3000),
            Some(Err(()))
        ); // busy
        let mut prof = crate::profile::FrameProfile::default();
        while cart.state.remaining != 0 {
            cart.tick(&mut ram, &dirty, &mut mi, &mut prof, false, 0).unwrap();
        }
        assert_eq!(cart.state.sram[0x10..0x14], [1, 2, 3, 0]);
        assert_ne!(mi.mi_interrupt & MI_PI, 0);
        // SRAM back to RDRAM (PI_WR_LEN), then cancel one with PI_STATUS = 3.
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_STATUS, 3),
            Some(Ok(()))
        );
        assert_eq!(mi.mi_interrupt & MI_PI, 0);
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_DRAM, 0x3000),
            Some(Ok(()))
        );
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_WRITE, 3),
            Some(Ok(()))
        );
        while cart.state.remaining != 0 {
            cart.tick(&mut ram, &dirty, &mut mi, &mut prof, false, 0).unwrap();
        }
        assert_eq!(ram[0x3000..0x3004], [1, 2, 3, 0]);
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_WRITE, 7),
            Some(Ok(()))
        );
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_STATUS, 1),
            Some(Ok(()))
        );
        assert_eq!((cart.state.remaining, cart.state.len), (0, 0));
        assert!(cart.state.valid(ram.len(), cart.rom.len(), false));
        // Odd PI_DRAM/PI_CART addresses mask bit 0, and PI_READ/PI_WRITE mask to 24 bits.
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_DRAM, 0x0300_2001),
            Some(Ok(()))
        );
        assert_eq!(cart.state.dram, 0x2000);
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_CART, SRAM + 0x11),
            Some(Ok(()))
        );
        assert_eq!(cart.state.cart, SRAM + 0x10);
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_WRITE, 0xFF00_0003),
            Some(Ok(()))
        );
        assert_eq!(cart.state.len, 4);
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_STATUS, 3),
            Some(Ok(()))
        );
        // Unmapped cartridge addresses still fault.
        assert_eq!(
            write(cart, &mut ram, &mut mi, &dirty, PI_CART, 0x0000_1000),
            Some(Err(()))
        );
        assert_eq!(
            write(
                cart,
                &mut ram,
                &mut mi,
                &dirty,
                vi::MI_MODE,
                0x0100 | 0x0800 | 5
            ),
            Some(Ok(()))
        );
        assert_eq!(cart.state.mi_mode, 0x85);
    }

    #[test]
    fn eeprom_blocks_wrap_by_chip_size() {
        let mut e = Eeprom {
            kind: EepromKind::Eeprom4K,
            ..Eeprom::default()
        };
        assert_eq!(e.block(0x41), Some(8));
        e.kind = EepromKind::Eeprom16K;
        assert_eq!(e.block(0xFF), Some(0x7F8));
        e.kind = EepromKind::None;
        assert_eq!(e.block(0), None);
    }

    #[test]
    fn cic_6103_copies_stage2_block_before_os_globals() {
        // Synthetic ROM whose IPL3 slice (0x40..0x1000) hashes to CIC-6103's CRC32.
        let mut rom = vec![0u8; 0x1000 + PAYLOAD];
        rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        // Header entry 0x8010_0400 minus CIC-6103 offset 0x10_0000 -> dest 0x400.
        rom[8..12].copy_from_slice(&0x8010_0400u32.to_be_bytes());
        // Marker at ROM 0x4C0 + 0x200 = 0x6C0 must land at RDRAM 0x200.
        rom[0x6C0..0x6C4].copy_from_slice(&0xAC29_0000u32.to_be_bytes());
        rom[0x4C0..0x4C4].copy_from_slice(&0xDEAD_BEEFu32.to_be_bytes());
        seal_ipl3(&mut rom, 0x0B05_0EE0);
        assert_eq!(Cic::detect(&rom).map(|c| c.id), Some(6103));

        let m = load(&rom, 4).unwrap();
        assert_eq!(m.peek(0x8000_0000), Some(0xDEAD_BEEF));
        assert_eq!(m.peek(0x8000_0200), Some(0xAC29_0000));
        assert_eq!(m.peek(0x8000_0310), Some(6103)); // osCicId (0x17D7) written by CIC-6103 IPL3
    }

    /// Set the last 4 bytes of a synthetic IPL3 so that crc32(&rom[0x40..0x1000]) == `target`.
    fn seal_ipl3(rom: &mut [u8], target: u32) {
        let pre = !crc32(&rom[0x40..0xFFC]);
        let mut s = !target;
        for _ in 0..32 {
            if (s & 0x8000_0000) != 0 {
                s = ((s ^ 0xEDB8_8320) << 1) | 1;
            } else {
                s <<= 1;
            }
        }
        rom[0xFFC..0x1000].copy_from_slice(&(s ^ pre).to_le_bytes());
    }

    #[test]
    fn cic_6105_leaves_its_rsp_routine_copy_in_rdram() {
        let mut rom = vec![0u8; 0x1000 + PAYLOAD];
        rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
        rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
        for (i, b) in rom[0x554..0x888].iter_mut().enumerate() {
            *b = (i * 7 + 1) as u8;
        }
        seal_ipl3(&mut rom, 0x98BC_2C86);
        assert_eq!(Cic::detect(&rom).map(|c| c.id), Some(6105));

        for ram_mib in [4, 8] {
            let m = load(&rom, ram_mib).unwrap();
            // Row 3 is the word Donkey Kong 64 checks: stage 2's instruction at RDRAM 0x200.
            assert_eq!(m.ram[0x2F_E1C0..0x2F_E1C8], rom[0x750..0x758]);
            assert_eq!(m.ram[0x2F_E1C0..0x2F_E1C8], m.ram[0x200..0x208]);
            // First and last rows, and nothing between, before or after them.
            assert_eq!(m.ram[0x2F_B1F0..0x2F_B1F8], rom[0x738..0x740]);
            assert_eq!(m.ram[0x31_2080..0x31_2088], rom[0x7F0..0x7F8]);
            let written = m.ram[0x20_0000..].iter().filter(|&&b| b != 0).count();
            let source = rom[0x738..0x7F8].iter().filter(|&&b| b != 0).count();
            assert_eq!(written, source);
        }
    }
}
