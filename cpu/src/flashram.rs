//! N64 1 Mbit (128 KiB) cartridge FlashRAM on PI Domain 2 Address 2 (`0x0800_0000..0x1000_0000`).
//!
//! Models Macronix `MX29L1101` (byte-indexed ReadArray, Silicon ID `0x00C2_001D`) and
//! `MX29L1100` (halfword-indexed ReadArray, Silicon ID `0x00C2_001E`).
//!
//! Hardware behaviour follows the N64brew *Flash RAM* documentation and ares
//! `ares/n64/cartridge/flash.cpp` (ISC):
//!
//! > Copyright (c) 2004-2025 ares team, Near et al
//! >
//! > Permission to use, copy, modify, and/or distribute this software for any
//! > purpose with or without fee is hereby granted, provided that the above
//! > copyright notice and this permission notice appear in all copies.
//! >
//! > THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
//! > WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
//! > MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
//! > ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
//! > WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
//! > ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
//! > OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

use std::sync::{Arc, OnceLock};

use crate::fnv;

/// PI Domain 2 Address 2 base address shared by SRAM and FlashRAM.
pub const BASE: u32 = 0x0800_0000;
/// Exclusive end of the PI Domain 2 Address 2 window.
pub const END: u32 = 0x1000_0000;
/// Command Internal Register (CIR) offset from `BASE` (`0x0801_0000`).
pub const CMD_OFFSET: u32 = 0x0001_0000;
/// 1 Mbit = 128 KiB = 1,024 pages x 128 bytes = 8 sectors x 16 KiB.
pub const FLASH_BYTES: usize = 128 << 10;
pub const PAGE_BYTES: usize = 128;
pub const SECTOR_BYTES: usize = 16 << 10;

/// Deterministic CPU-step completion budgets for erase and page program.
pub const PROGRAM_STEPS: u32 = 64;
pub const ERASE_STEPS: u32 = 256;

/// Header (20 bytes) + 128-byte page buffer + 128 KiB flash array.
const HEADER_BYTES: usize = 20;
const PAGE_BUF_AT: usize = HEADER_BYTES;
const DATA_AT: usize = PAGE_BUF_AT + PAGE_BYTES;
pub const STATE_BYTES: usize = DATA_AT + FLASH_BYTES;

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

const FNV_ZERO_STATE: u64 = fnv_zero_mul(STATE_BYTES);

fn zero_flash() -> &'static Arc<[u8; FLASH_BYTES]> {
    static ZERO: OnceLock<Arc<[u8; FLASH_BYTES]>> = OnceLock::new();
    ZERO.get_or_init(|| Arc::new([0; FLASH_BYTES]))
}

fn erased_flash() -> &'static Arc<[u8; FLASH_BYTES]> {
    static FF: OnceLock<Arc<[u8; FLASH_BYTES]>> = OnceLock::new();
    FF.get_or_init(|| Arc::new([0xFF; FLASH_BYTES]))
}

/// Which FlashRAM chip (if any) sits on PI Domain 2 Address 2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FlashKind {
    #[default]
    None = 0,
    /// Macronix `MX29L1101` (`0x00C2`, `0x001D`): byte-indexed ReadArray.
    Mx1101 = 1,
    /// Macronix `MX29L1100` (`0x00C2`, `0x001E`): halfword-indexed ReadArray.
    Mx1100 = 2,
}

impl FlashKind {
    pub fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::None,
            1 => Self::Mx1101,
            2 => Self::Mx1100,
            _ => return None,
        })
    }

    pub const fn is_present(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn word_indexed(self) -> bool {
        matches!(self, Self::Mx1100)
    }

    const fn device_id(self) -> u16 {
        match self {
            Self::None => 0,
            Self::Mx1101 => 0x001D,
            Self::Mx1100 => 0x001E,
        }
    }

    const fn wrap_mask(self) -> u32 {
        if self.word_indexed() {
            0x3FFF
        } else {
            0x7FFF
        }
    }
}

/// Commercial cartridges known to use `MX29L1100` (word-indexed FlashRAM), by 3-byte
/// ROM header code (`rom[0x3B..0x3E]`, from N64brew / ares `mia/medium/nintendo-64.cpp`).
const FLASH_MX1100: [[u8; 3]; 8] = [
    *b"NCC", // Command & Conquer
    *b"NAF", // Doubutsu no Mori
    *b"NJF", // Jet Force Gemini
    *b"NZS", // The Legend of Zelda: Majora's Mask
    *b"NM6", // Mega Man 64
    *b"NCK", // NBA Courtside 2
    *b"NPN", // Pokemon Puzzle League
    *b"NPF", // Pokemon Snap
];

/// Commercial cartridges known to use `MX29L1101` (byte-indexed FlashRAM), by 3-byte
/// ROM header code (`rom[0x3B..0x3E]`, from N64brew / ares `mia/medium/nintendo-64.cpp`).
const FLASH_MX1101: [[u8; 3]; 12] = [
    *b"NCV", // Doubutsu Banchou / Cubivore
    *b"NDA", // Derby Stallion 64
    *b"NKJ", // Ken Griffey Jr.'s Slugfest
    *b"NMQ", // Paper Mario
    *b"NPO", // Pokemon Stadium
    *b"CP2", // Pocket Monsters Stadium 2 (J)
    *b"NP3", // Pokemon Stadium 2
    *b"NRH", // Rockman Dash
    *b"NSQ", // StarCraft 64
    *b"NT9", // Tigger's Honey Hunt
    *b"NW4", // WWF No Mercy
    *b"NDP", // Dinosaur Planet
];

/// Detect FlashRAM from the ROM header:
/// - Known commercial 3-byte game IDs at `rom[0x3B..0x3E]`
/// - N64brew Advanced Homebrew ROM Header (`rom[0x3C..0x3E] == b"ED"`, `(rom[0x3F] >> 4) == 5`)
pub fn detect(rom: &[u8]) -> FlashKind {
    if let Some(id) = rom.get(0x3B..0x3E) {
        if FLASH_MX1100.iter().any(|c| c == id) {
            return FlashKind::Mx1100;
        }
        if FLASH_MX1101.iter().any(|c| c == id) {
            return FlashKind::Mx1101;
        }
    }
    if rom.get(0x3C..0x3E) == Some(b"ED") && rom.get(0x3F).is_some_and(|&cfg| (cfg >> 4) == 5) {
        return FlashKind::Mx1101;
    }
    FlashKind::None
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FlashMode {
    #[default]
    ReadArray = 0,
    Status = 1,
    SiliconId = 2,
    LoadBytePage = 3,
}

impl FlashMode {
    fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::ReadArray,
            1 => Self::Status,
            2 => Self::SiliconId,
            3 => Self::LoadBytePage,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum EraseSetup {
    #[default]
    None = 0,
    Chip = 1,
    Sector = 2,
}

impl EraseSetup {
    fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::None,
            1 => Self::Chip,
            2 => Self::Sector,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum FlashBusy {
    #[default]
    None = 0,
    Erase = 1,
    Program = 2,
}

impl FlashBusy {
    fn from_byte(b: u8) -> Option<Self> {
        Some(match b {
            0 => Self::None,
            1 => Self::Erase,
            2 => Self::Program,
            _ => return None,
        })
    }
}

/// Macronix power-on status: WSM_READY (bit 7) | ERASE_OK (bit 3) | PROGRAM_OK (bit 2).
const STATUS_WSM_READY: u8 = 0x80;
const STATUS_OK_MASK: u8 = 0x0C;
const STATUS_ERASE_BUSY: u8 = 0x02;
const STATUS_PROGRAM_BUSY: u8 = 0x01;
const STATUS_BUSY_MASK: u8 = 0x03;

/// Cartridge FlashRAM state. Copy-on-write 128 KiB backing keeps snapshots O(1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlashRam {
    pub kind: FlashKind,
    pub mode: FlashMode,
    pub status: u8,
    pub erase_setup: EraseSetup,
    pub erase_sector: u8,
    pub busy: FlashBusy,
    pub busy_steps: u32,
    pub cir_high_valid: bool,
    pub cir_high: u16,
    pub open_bus: bool,
    pub status_stale: bool,
    pub status_stale_value: u16,
    pub pending_mode_cmd: u8,
    pub pending_mode_count: u8,
    pub page_buffer: [u8; PAGE_BYTES],
    pub data: Arc<[u8; FLASH_BYTES]>,
    malformed: bool,
}

impl Default for FlashRam {
    fn default() -> Self {
        Self::new(FlashKind::None)
    }
}

impl FlashRam {
    pub fn new(kind: FlashKind) -> Self {
        if !kind.is_present() {
            return Self {
                kind: FlashKind::None,
                mode: FlashMode::ReadArray,
                status: 0,
                erase_setup: EraseSetup::None,
                erase_sector: 0,
                busy: FlashBusy::None,
                busy_steps: 0,
                cir_high_valid: false,
                cir_high: 0,
                open_bus: false,
                status_stale: false,
                status_stale_value: 0,
                pending_mode_cmd: 0,
                pending_mode_count: 0,
                page_buffer: [0; PAGE_BYTES],
                data: Arc::clone(zero_flash()),
                malformed: false,
            };
        }
        Self {
            kind,
            mode: FlashMode::ReadArray,
            status: STATUS_WSM_READY | STATUS_OK_MASK,
            erase_setup: EraseSetup::None,
            erase_sector: 0,
            busy: FlashBusy::None,
            busy_steps: 0,
            cir_high_valid: false,
            cir_high: 0,
            open_bus: false,
            status_stale: false,
            status_stale_value: 0,
            pending_mode_cmd: 0,
            pending_mode_count: 0,
            page_buffer: [0xFF; PAGE_BYTES],
            data: Arc::clone(erased_flash()),
            malformed: false,
        }
    }

    #[inline]
    pub const fn is_present(&self) -> bool {
        self.kind.is_present()
    }

    /// Advance the deterministic erase/program countdown by one CPU step.
    #[inline]
    pub fn tick(&mut self) {
        if self.busy_steps > 0 {
            self.busy_steps -= 1;
            if self.busy_steps == 0 {
                self.finish();
            }
        }
    }

    fn finish(&mut self) {
        self.status |= STATUS_WSM_READY;
        self.status &= !STATUS_BUSY_MASK;
        self.busy = FlashBusy::None;
    }

    fn silicon_half(&self, half_index: u32) -> u16 {
        let id = [0x1111, 0x8001, 0x00C2, self.kind.device_id()];
        id[(half_index & 3) as usize]
    }

    fn array_offset(&self, pi_offset: u32) -> u32 {
        if self.kind.word_indexed() {
            pi_offset << 1
        } else {
            pi_offset
        }
    }

    /// Read one 16-bit halfword in a PI transaction starting at `pi_offset`.
    /// Returns `None` on open bus.
    fn pi_read_half(&mut self, pi_offset: &mut u32, burst_index: &mut u32) -> Option<u16> {
        if self.open_bus {
            return None;
        }
        match self.mode {
            FlashMode::Status => {
                if *pi_offset & 0x2_0000 != 0 {
                    self.open_bus = true;
                    return None;
                }
                let data = if self.status_stale {
                    self.status_stale = false;
                    self.status_stale_value
                } else {
                    let v = u16::from(self.status);
                    self.status_stale_value = v;
                    v
                };
                *pi_offset = pi_offset.wrapping_add(2);
                *burst_index = burst_index.wrapping_add(1);
                Some(data)
            }
            FlashMode::SiliconId => {
                let data = self.silicon_half(*burst_index);
                self.status_stale_value = data;
                *pi_offset = pi_offset.wrapping_add(2);
                *burst_index = burst_index.wrapping_add(1);
                Some(data)
            }
            FlashMode::LoadBytePage => {
                let idx = ((*pi_offset & 0x7F) & !1) as usize;
                let data = u16::from_be_bytes([self.page_buffer[idx], self.page_buffer[idx + 1]]);
                self.status_stale_value = data;
                *pi_offset = pi_offset.wrapping_add(2);
                Some(data)
            }
            FlashMode::ReadArray => {
                let mask = self.kind.wrap_mask();
                let off = self.array_offset(*pi_offset) as usize;
                let data = if off + 1 < FLASH_BYTES {
                    u16::from_be_bytes([self.data[off], self.data[off + 1]])
                } else {
                    0
                };
                self.status_stale_value = data;
                let step = if self.kind.word_indexed() { 1 } else { 2 };
                *pi_offset = (*pi_offset & !mask) | (pi_offset.wrapping_add(step) & mask);
                Some(data)
            }
        }
    }

    /// Side-effect-free peek for non-guest reads (disassembly / dry-run).
    pub fn peek_cpu(&self, phys: u32, size: u32, bus_byte: impl Fn(u32) -> u8) -> u64 {
        let mut copy = self.clone();
        copy.read_cpu(phys, size, bus_byte)
    }

    /// Guest CPU read of 1, 2, 4 or 8 bytes at `phys` in `BASE..END`.
    pub fn read_cpu(&mut self, phys: u32, size: u32, bus_byte: impl Fn(u32) -> u8) -> u64 {
        let mut pi_offset = (phys - BASE) & !1;
        let mut burst_index = 0u32;
        if size == 1 {
            let half = self.pi_read_half(&mut pi_offset, &mut burst_index);
            let b = match half {
                Some(h) => h.to_be_bytes()[(phys & 1) as usize],
                None => bus_byte(phys),
            };
            return u64::from(b);
        }
        let halves = (size / 2) as usize;
        let mut out = 0u64;
        for i in 0..halves {
            let addr = phys.wrapping_add((i * 2) as u32);
            let h = self.pi_read_half(&mut pi_offset, &mut burst_index).unwrap_or_else(|| {
                u16::from_be_bytes([bus_byte(addr), bus_byte(addr.wrapping_add(1))])
            });
            out = (out << 16) | u64::from(h);
        }
        out
    }

    /// PI DMA read from FlashRAM at `cart_addr` into `dst`.
    pub fn dma_read(&mut self, cart_addr: u32, dst: &mut [u8], bus_byte: impl Fn(u32) -> u8) {
        let mut pi_offset = cart_addr - BASE;
        let mut burst_index = 0u32;
        let mut i = 0;
        while i < dst.len() {
            let addr = cart_addr.wrapping_add(i as u32);
            let h = self.pi_read_half(&mut pi_offset, &mut burst_index).unwrap_or_else(|| {
                u16::from_be_bytes([bus_byte(addr), bus_byte(addr.wrapping_add(1))])
            });
            let [hi, lo] = h.to_be_bytes();
            dst[i] = hi;
            if i + 1 < dst.len() {
                dst[i + 1] = lo;
            }
            i += 2;
        }
    }

    /// Write one 16-bit halfword at `offset` (relative to `BASE`, 2-byte aligned).
    fn pi_write_half(&mut self, pi_offset: &mut u32, data: u16) {
        let offset = *pi_offset & !1;
        if offset == CMD_OFFSET || offset == CMD_OFFSET + 2 {
            if !self.cir_high_valid || offset == CMD_OFFSET {
                self.cir_high = data;
                self.cir_high_valid = true;
                *pi_offset = pi_offset.wrapping_add(2);
                return;
            }
            self.cir_high_valid = false;
            *pi_offset = pi_offset.wrapping_add(2);
            let cmd = (u32::from(self.cir_high) << 16) | u32::from(data);
            self.command(cmd);
            return;
        }
        // Any non-CIR access clears a stale half-write CIR latch.
        self.cir_high_valid = false;
        match self.mode {
            FlashMode::Status => {
                if offset == 0 && data == 0 {
                    self.status |= STATUS_OK_MASK;
                }
            }
            FlashMode::LoadBytePage => {
                let idx = (offset & 0x7F) as usize;
                let [hi, lo] = data.to_be_bytes();
                self.page_buffer[idx] = hi;
                self.page_buffer[idx + 1] = lo;
            }
            FlashMode::ReadArray | FlashMode::SiliconId => {}
        }
        *pi_offset = pi_offset.wrapping_add(2);
    }

    /// Guest CPU write of 2 or 4 bytes at `phys` in `BASE..END`.
    pub fn write_cpu(&mut self, phys: u32, size: u32, value: u64) -> Result<(), ()> {
        if !matches!(size, 2 | 4) || phys % 2 != 0 {
            return Err(());
        }
        let mut pi_offset = phys - BASE;
        if size == 2 {
            self.pi_write_half(&mut pi_offset, value as u16);
        } else {
            let word = value as u32;
            self.pi_write_half(&mut pi_offset, (word >> 16) as u16);
            self.pi_write_half(&mut pi_offset, word as u16);
        }
        Ok(())
    }

    /// PI DMA write from `src` to FlashRAM at `cart_addr`.
    pub fn dma_write(&mut self, cart_addr: u32, src: &[u8]) {
        let mut pi_offset = cart_addr - BASE;
        let mut i = 0;
        while i < src.len() {
            let hi = src[i];
            let lo = if i + 1 < src.len() { src[i + 1] } else { 0 };
            self.pi_write_half(&mut pi_offset, u16::from_be_bytes([hi, lo]));
            i += 2;
        }
    }

    fn command(&mut self, data: u32) {
        let cmd = (data >> 24) as u8;
        self.open_bus = false;
        if self.busy != FlashBusy::None {
            return;
        }
        // Macronix requires two consecutive 0xD2 commands to enter Status mode.
        if cmd == 0xD2 {
            if self.pending_mode_cmd != cmd {
                self.pending_mode_cmd = cmd;
                self.pending_mode_count = 1;
                return;
            }
            self.pending_mode_count = self.pending_mode_count.saturating_add(1);
            if self.pending_mode_count < 2 {
                return;
            }
        }
        self.pending_mode_cmd = 0;
        self.pending_mode_count = 0;

        match cmd {
            0x3C => {
                // ChipEraseSetup
                self.erase_setup = EraseSetup::Chip;
            }
            0x4B => {
                // SectorEraseSetup: bits 9..7 pick one of 8 16-KiB sectors.
                self.erase_setup = EraseSetup::Sector;
                self.erase_sector = ((data & 0x3FF) >> 7) as u8;
            }
            0x78 => {
                // Execute Erase
                match self.erase_setup {
                    EraseSetup::None => return,
                    EraseSetup::Chip => {
                        self.data = Arc::clone(erased_flash());
                    }
                    EraseSetup::Sector => {
                        let base = usize::from(self.erase_sector) << 14;
                        Arc::make_mut(&mut self.data)[base..base + SECTOR_BYTES].fill(0xFF);
                    }
                }
                self.erase_setup = EraseSetup::None;
                self.mode = FlashMode::Status;
                self.status = (self.status & !STATUS_WSM_READY) | STATUS_ERASE_BUSY;
                self.status_stale = true;
                self.busy = FlashBusy::Erase;
                self.busy_steps = ERASE_STEPS;
            }
            0xA5 => {
                // ProgramPage: NOR flash ANDs page buffer into the selected 128-byte page.
                let page = (data & 0x3FF) as usize;
                let base = page << 7;
                let dst = &mut Arc::make_mut(&mut self.data)[base..base + PAGE_BYTES];
                for (d, &b) in dst.iter_mut().zip(self.page_buffer.iter()) {
                    *d &= b;
                }
                self.page_buffer.fill(0xFF);
                self.mode = FlashMode::Status;
                self.status = (self.status & !STATUS_WSM_READY) | STATUS_PROGRAM_BUSY;
                self.status_stale = true;
                self.busy = FlashBusy::Program;
                self.busy_steps = PROGRAM_STEPS;
            }
            0xB4 => {
                // LoadBytePage
                self.mode = FlashMode::LoadBytePage;
            }
            0xD2 => {
                // Status
                self.mode = FlashMode::Status;
                self.status_stale = true;
            }
            0xE1 => {
                // SiliconID
                self.mode = FlashMode::SiliconId;
            }
            0xF0 => {
                // ReadArray
                self.mode = FlashMode::ReadArray;
            }
            _ => {}
        }
    }

    fn header_bytes(&self) -> [u8; HEADER_BYTES] {
        let mut h = [0u8; HEADER_BYTES];
        h[0] = self.kind as u8;
        h[1] = self.mode as u8;
        h[2] = self.status;
        h[3] = self.erase_setup as u8;
        h[4] = self.erase_sector;
        h[5] = self.busy as u8;
        h[6] = u8::from(self.cir_high_valid)
            | (u8::from(self.open_bus) << 1)
            | (u8::from(self.status_stale) << 2);
        h[7] = self.pending_mode_cmd;
        h[8] = self.pending_mode_count;
        h[9] = 0;
        h[10..12].copy_from_slice(&self.cir_high.to_be_bytes());
        h[12..14].copy_from_slice(&self.status_stale_value.to_be_bytes());
        h[14..16].fill(0);
        h[16..20].copy_from_slice(&self.busy_steps.to_be_bytes());
        h
    }

    #[inline(never)]
    pub fn write_bytes(&self, out: &mut [u8]) {
        debug_assert_eq!(out.len(), STATE_BYTES);
        out[..HEADER_BYTES].copy_from_slice(&self.header_bytes());
        out[PAGE_BUF_AT..DATA_AT].copy_from_slice(&self.page_buffer);
        out[DATA_AT..STATE_BYTES].copy_from_slice(&self.data[..]);
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = vec![0u8; STATE_BYTES];
        self.write_bytes(&mut out);
        out
    }

    #[inline(never)]
    pub fn hash_into(&self, h: u64) -> u64 {
        if !self.is_present()
            && !self.malformed
            && Arc::ptr_eq(&self.data, zero_flash())
            && self.header_bytes() == [0; HEADER_BYTES]
            && self.page_buffer == [0; PAGE_BYTES]
        {
            return h.wrapping_mul(FNV_ZERO_STATE);
        }
        let h = fnv(h, &self.header_bytes());
        let h = fnv(h, &self.page_buffer);
        fnv(h, &self.data[..])
    }

    /// Allocation-free, 4-lane word-hashed state digest for `Machine::sync_digest`.
    pub fn sync_hash_into(&self, mut h: u64) -> u64 {
        use crate::memory_digest::{hash_slice_fast, mix64};
        use std::sync::OnceLock;
        static ZERO_FLASH_HASH: OnceLock<u64> = OnceLock::new();
        h = mix64(h, hash_slice_fast(&self.header_bytes()));
        h = mix64(h, hash_slice_fast(&self.page_buffer));
        let dh = if Arc::ptr_eq(&self.data, zero_flash()) {
            *ZERO_FLASH_HASH.get_or_init(|| hash_slice_fast(&zero_flash()[..]))
        } else {
            hash_slice_fast(&self.data[..])
        };
        mix64(h, dh)
    }

    #[inline(never)]
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != STATE_BYTES {
            return None;
        }
        let kind = FlashKind::from_byte(bytes[0])?;
        let mode = FlashMode::from_byte(bytes[1])?;
        let status = bytes[2];
        let erase_setup = EraseSetup::from_byte(bytes[3])?;
        let erase_sector = bytes[4];
        let busy = FlashBusy::from_byte(bytes[5])?;
        let flags = bytes[6];
        let pending_mode_cmd = bytes[7];
        let pending_mode_count = bytes[8];
        let cir_high = u16::from_be_bytes(bytes[10..12].try_into().unwrap());
        let status_stale_value = u16::from_be_bytes(bytes[12..14].try_into().unwrap());
        let busy_steps = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let malformed = flags & !7 != 0 || bytes[9] != 0 || bytes[14] != 0 || bytes[15] != 0;

        let page_buffer: [u8; PAGE_BYTES] = bytes[PAGE_BUF_AT..DATA_AT].try_into().unwrap();
        let data_slice = &bytes[DATA_AT..STATE_BYTES];
        let data = if !kind.is_present() && data_slice.iter().all(|&b| b == 0) {
            Arc::clone(zero_flash())
        } else if kind.is_present() && data_slice.iter().all(|&b| b == 0xFF) {
            Arc::clone(erased_flash())
        } else {
            let mut boxed = vec![0u8; FLASH_BYTES].into_boxed_slice();
            boxed.copy_from_slice(data_slice);
            let arr: Box<[u8; FLASH_BYTES]> = boxed.try_into().unwrap();
            Arc::from(arr)
        };
        let s = Self {
            kind,
            mode,
            status,
            erase_setup,
            erase_sector,
            busy,
            busy_steps,
            cir_high_valid: flags & 1 != 0,
            cir_high,
            open_bus: flags & 2 != 0,
            status_stale: flags & 4 != 0,
            status_stale_value,
            pending_mode_cmd,
            pending_mode_count,
            page_buffer,
            data,
            malformed,
        };
        s.valid().then_some(s)
    }

    pub fn valid(&self) -> bool {
        if self.malformed {
            return false;
        }
        if !self.is_present() {
            return self.mode == FlashMode::ReadArray
                && self.status == 0
                && self.erase_setup == EraseSetup::None
                && self.erase_sector == 0
                && self.busy == FlashBusy::None
                && self.busy_steps == 0
                && !self.cir_high_valid
                && self.cir_high == 0
                && !self.open_bus
                && !self.status_stale
                && self.status_stale_value == 0
                && self.pending_mode_cmd == 0
                && self.pending_mode_count == 0
                && self.page_buffer.iter().all(|&b| b == 0)
                && self.data.iter().all(|&b| b == 0);
        }
        let busy_ok = match self.busy {
            FlashBusy::None => self.busy_steps == 0,
            FlashBusy::Erase | FlashBusy::Program => self.busy_steps > 0,
        };
        self.erase_sector < 8
            && busy_ok
            && self.pending_mode_count <= 2
            && (self.pending_mode_count == 0 || self.pending_mode_cmd == 0xD2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zero_bus(_: u32) -> u8 {
        0
    }

    #[test]
    fn silicon_id_and_read_write_erase_both_models() {
        for (kind, dev_id, word_indexed) in [
            (FlashKind::Mx1101, 0x001Du16, false),
            (FlashKind::Mx1100, 0x001Eu16, true),
        ] {
            let mut f = FlashRam::new(kind);
            // Silicon ID via 32-bit CIR write
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xE100_0000).unwrap();
            let mut id_buf = [0u8; 8];
            f.dma_read(BASE, &mut id_buf, zero_bus);
            assert_eq!(
                id_buf,
                [
                    0x11,
                    0x11,
                    0x80,
                    0x01,
                    0x00,
                    0xC2,
                    (dev_id >> 8) as u8,
                    dev_id as u8,
                ]
            );

            // Load page buffer via 16-bit half-write CIR latch (0xB400_0000)
            f.write_cpu(BASE + CMD_OFFSET, 2, 0xB400).unwrap();
            assert!(f.cir_high_valid);
            f.write_cpu(BASE + CMD_OFFSET + 2, 2, 0x0000).unwrap();
            assert!(!f.cir_high_valid);
            assert_eq!(f.mode, FlashMode::LoadBytePage);

            let mut page = [0u8; PAGE_BYTES];
            for (i, b) in page.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(3).wrapping_add(7);
            }
            f.dma_write(BASE, &page);

            // Program page 5 (sector 0)
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xA500_0005).unwrap();
            assert_eq!(f.busy, FlashBusy::Program);
            assert_eq!(f.busy_steps, PROGRAM_STEPS);
            // Status reads busy while in progress (first halfword is stale, second is status)
            let st_busy = f.read_cpu(BASE, 4, zero_bus) as u32;
            assert_eq!(st_busy & 0xFF, 0x0D); // eraseOk | programOk | programBusy

            // Round-trip checkpoint mid-program
            let enc = f.to_bytes();
            let dec = FlashRam::from_bytes(&enc).expect("mid-program decode");
            assert_eq!(dec, f);
            assert_eq!(f.hash_into(crate::FNV_SEED), fnv(crate::FNV_SEED, &enc));

            // Advance until program completes
            for _ in 0..PROGRAM_STEPS {
                f.tick();
            }
            assert_eq!(f.busy, FlashBusy::None);
            let st_done = f.read_cpu(BASE, 4, zero_bus) as u32;
            assert_eq!(st_done & 0xFF, 0x8C); // wsmReady | eraseOk | programOk

            // ReadArray back from page 5
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xF000_0000).unwrap();
            let mut readback = [0u8; PAGE_BYTES];
            let page_addr = BASE + if word_indexed { 5 * 64 } else { 5 * 128 };
            f.dma_read(page_addr, &mut readback, zero_bus);
            assert_eq!(readback, page);

            // Sector erase sector 0 (page 5 -> sector 0)
            f.write_cpu(BASE + CMD_OFFSET, 4, 0x4B00_0005).unwrap();
            f.write_cpu(BASE + CMD_OFFSET, 4, 0x7800_0000).unwrap();
            assert_eq!(f.busy, FlashBusy::Erase);
            for _ in 0..ERASE_STEPS {
                f.tick();
            }
            assert_eq!(f.busy, FlashBusy::None);

            // Macronix requires double 0xD2 to enter Status mode
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xF000_0000).unwrap();
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xD200_0000).unwrap();
            assert_eq!(f.mode, FlashMode::ReadArray);
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xD200_0000).unwrap();
            assert_eq!(f.mode, FlashMode::Status);

            // ReadArray verifies sector 0 is back to 0xFF
            f.write_cpu(BASE + CMD_OFFSET, 4, 0xF000_0000).unwrap();
            f.dma_read(page_addr, &mut readback, zero_bus);
            assert!(readback.iter().all(|&b| b == 0xFF));
        }
    }

    #[test]
    fn none_hash_matches_byte_fnv() {
        let f = FlashRam::default();
        let raw = f.to_bytes();
        assert_eq!(f.hash_into(crate::FNV_SEED), fnv(crate::FNV_SEED, &raw));
        assert_eq!(FlashRam::from_bytes(&raw), Some(f));
    }
}
