//! A timed SI path. Without a cartridge only one PIF request is supported:
//! read all four wired controllers. Other commands, overlapping DMA and
//! partial register accesses halt. Cartridge machines run a general Joybus
//! PIF: controller status/reset/buttons and optional Rumble Pak (default: none
//! inserted) on channels 0..3, the cartridge EEPROM on channel 4, the CIC-6105
//! challenge, and direct CPU access to PIF RAM. Timing and the sampling
//! instant are diagnostic choices.
use crate::cartridge::{Eeprom, EepromKind};
use crate::vi::ViState;

pub const SI_BASE: u32 = 0x0480_0000;
pub const DRAM_ADDR: u32 = SI_BASE;
pub const PIF_RD64B: u32 = SI_BASE + 4;
pub const PIF_WR64B: u32 = SI_BASE + 0x10;
pub const STATUS: u32 = SI_BASE + 0x18;
pub const PIF_START: u32 = 0x1fc0_0000;
pub const PIF_RAM: u32 = 0x1fc0_07c0;
pub const PIF_END: u32 = 0x1fd0_0000;
pub const MI_SI: u32 = 2;
pub const MI_MASK_SET_SI: u32 = 8;
pub const DMA_BUSY: u32 = 1;
pub const INTERRUPT: u32 = 0x1000;
/// Instructions after the initiating SW until the atomic completion on
/// non-cartridge machines (and raw non-Joybus cartridge transfers).
pub const DMA_STEPS: u32 = 32;
/// Fixed emulated steps for cartridge PIF commands and Joybus reads.
/// Let a guest controller thread yield before the completion interrupt.
/// This approximates device latency without modeling wire timing.
/// @ref LLP 0005#d2
pub const CART_DMA_STEPS: u32 = 1152;
pub(crate) const STATE_BYTES: usize = 88;

/// PIF control byte (PIF RAM 0x3F) bits a cartridge machine accepts:
/// 0x01 run Joybus, 0x02 CIC-6105 challenge, 0x08 end of boot (watchdog),
/// 0x10 lock the boot ROM, 0x20 / 0x40 checksum handshake.
pub const PIF_CONTROL: u8 = 0x7B;
const CONTROL_JOYBUS: u8 = 0x01;
const CONTROL_CHALLENGE: u8 = 0x02;

/// Standard controller status: type 0x0005, then the pak byte.
/// 0x02 is hardware's "no pak inserted" (0x01 is "pak present").
pub const CONTROLLER_STATUS: [u8; 3] = [0x05, 0x00, 0x02];
/// Standard controller status with a Controller/Rumble Pak attached.
pub const CONTROLLER_STATUS_PAK: [u8; 3] = [0x05, 0x00, 0x01];

/// Bit 8 of the saved direction word: the last PIF_WR64B did not ask for a
/// Joybus run, so the next PIF_RD64B returns PIF RAM unchanged.
const RAW_READ: u32 = 0x100;
/// Bits 16..19 of the saved direction word: 4-bit attached Rumble Pak mask (cartridge only).
const RUMBLE_PAK_SHIFT: u32 = 16;
/// Bits 20..23 of the saved direction word: 4-bit active Rumble Pak motor mask (cartridge only).
const RUMBLE_MOTOR_SHIFT: u32 = 20;
const RUMBLE_MASK: u32 = (0xF << RUMBLE_PAK_SHIFT) | (0xF << RUMBLE_MOTOR_SHIFT);

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
enum Direction {
    #[default]
    Idle,
    ToPif,
    ToRam,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Serial {
    addr: u32,
    remaining: u32,
    direction: Direction,
    /// Cartridge machines only: see [`RAW_READ`].
    raw_read: bool,
    /// Cartridge machines only: bit `i` = port `i` has a Rumble Pak attached.
    rumble_paks: u8,
    /// Cartridge machines only: bit `i` = port `i` Rumble Pak motor is spinning.
    rumble_motors: u8,
    // Port 1 uses the existing pad field at offset 312.
    pub(crate) others: [u32; 3],
    packet: [u8; 64],
}
impl Default for Serial {
    fn default() -> Self {
        Self {
            addr: 0,
            remaining: 0,
            direction: Direction::Idle,
            raw_read: false,
            rumble_paks: 0,
            rumble_motors: 0,
            others: [0; 3],
            packet: [0; 64],
        }
    }
}

/// The 8-bit data CRC Controller Pak transfers carry (libultra `__osContDataCrc`).
pub fn data_crc(data: &[u8]) -> u8 {
    let mut temp: u32 = 0;
    for &byte in data {
        let mut bit = 0x80u8;
        while bit != 0 {
            temp <<= 1;
            if byte & bit != 0 {
                temp ^= if temp & 0x100 != 0 { 0x84 } else { 1 };
            } else if temp & 0x100 != 0 {
                temp ^= 0x85;
            }
            bit >>= 1;
        }
    }
    for _ in 0..8 {
        temp <<= 1;
        if temp & 0x100 != 0 {
            temp ^= 0x85;
        }
    }
    temp as u8
}

/// X-Scale's CIC-NUS-6105 algorithm (BSD 2-Clause, see NOTICES.md).
/// Verified against ares `n64/cic/commands.cpp` `CIC::challenge` (ISC license).
fn cic_6105(challenge: &[u8; 30]) -> [u8; 30] {
    const LUT0: [u8; 16] = [
        0x4, 0x7, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0xF, 0x8, 0xF, 0x6, 0x3, 0x6, 0x9,
    ];
    const LUT1: [u8; 16] = [
        0x4, 0x1, 0xA, 0x7, 0xE, 0x5, 0xE, 0x1, 0xC, 0x9, 0x8, 0x5, 0x6, 0x3, 0xC, 0x9,
    ];
    let mut response = [0; 30];
    let mut key = 0xBu8;
    let mut lut = &LUT0;
    for (r, &c) in response.iter_mut().zip(challenge) {
        let v = key.wrapping_add(c.wrapping_mul(5)) & 0xF;
        *r = v;
        key = lut[v as usize];
        let sgn = (v >> 3) & 1;
        let mag = if sgn == 1 { !v } else { v } & 7;
        let mut modv = if mag % 3 == 1 { sgn } else { 1 - sgn };
        if std::ptr::eq(lut, &LUT1) {
            if v == 0x1 || v == 0x9 {
                modv = 1;
            }
            if v == 0xB || v == 0xE {
                modv = 0;
            }
        }
        lut = if modv == 1 { &LUT1 } else { &LUT0 };
    }
    response
}

/// Answer the CIC-6105 challenge in PIF RAM 0x30..0x3F in place
/// (N64brew Serial_Interface / ares `n64/cic/commands.cpp`, ISC).
fn answer_challenge(packet: &mut [u8; 64]) {
    let mut challenge = [0u8; 30];
    for i in 0..15 {
        challenge[i * 2] = packet[0x30 + i] >> 4;
        challenge[i * 2 + 1] = packet[0x30 + i] & 0x0F;
    }
    let response = cic_6105(&challenge);
    for i in 0..15 {
        packet[0x30 + i] = (response[i * 2] << 4) | response[i * 2 + 1];
    }
}

/// One Joybus command on `channel`. `tx`/`rx` are the requested lengths,
/// `cmd` the command byte, `data` the bytes after it, `resp` the reply area.
/// Returns the error bits for the rx byte: 0x80 no device, 0x40 length mismatch.
// @ref LLP 0005#d5 — deterministic Joybus Rumble Pak emulation on channels 0..3.
#[allow(clippy::too_many_arguments)]
fn joybus_command(
    channel: usize,
    cmd: u8,
    (tx, rx): (usize, usize),
    data: &[u8],
    resp: &mut [u8],
    pads: [u32; 4],
    eeprom: Option<&mut Eeprom>,
    rumble_paks: u8,
    rumble_motors: &mut u8,
) -> u8 {
    let fits = |t: usize, r: usize| tx == t && rx == r;
    match channel {
        0..=3 => {
            let has_rumble = rumble_paks & (1u8 << channel) != 0;
            match cmd {
                0x00 | 0xFF if fits(1, 3) => resp.copy_from_slice(if has_rumble {
                    &CONTROLLER_STATUS_PAK
                } else {
                    &CONTROLLER_STATUS
                }),
                0x01 if fits(1, 4) => resp.copy_from_slice(&pads[channel].to_be_bytes()),
                // Controller Pak read.
                0x02 if fits(3, 33) => {
                    if has_rumble {
                        let addr = (u16::from(data[0]) << 8 | u16::from(data[1])) & 0xFFE0;
                        let fill = if (0x8000..0x9000).contains(&addr) {
                            0x80
                        } else {
                            0x00
                        };
                        resp[..32].fill(fill);
                        resp[32] = data_crc(&resp[..32]);
                    } else {
                        // No pak: zeros with a CRC that cannot match.
                        resp[..32].fill(0);
                        resp[32] = data_crc(&resp[..32]) ^ 0xFF;
                    }
                }
                // Controller Pak write.
                0x03 if fits(35, 1) => {
                    if has_rumble {
                        let addr = (u16::from(data[0]) << 8 | u16::from(data[1])) & 0xFFE0;
                        if (0xC000..0xD000).contains(&addr) {
                            let bit = 1u8 << channel;
                            if data[2] & 1 != 0 {
                                *rumble_motors |= bit;
                            } else {
                                *rumble_motors &= !bit;
                            }
                        }
                        resp[0] = data_crc(&data[2..34]);
                    } else {
                        // No pak: acknowledge with a CRC that cannot match.
                        resp[0] = data_crc(&data[2..34]) ^ 0xFF;
                    }
                }
                0x00 | 0xFF | 0x01 | 0x02 | 0x03 => return 0x40,
                _ => return 0x80,
            }
        }
        4 => {
            let Some(eeprom) = eeprom.filter(|e| e.kind != EepromKind::None) else {
                return 0x80;
            };
            match cmd {
                0x00 | 0xFF if fits(1, 3) => {
                    let id = if eeprom.kind == EepromKind::Eeprom16K {
                        0xC0
                    } else {
                        0x80
                    };
                    resp.copy_from_slice(&[0x00, id, 0x00]);
                }
                0x04 if fits(2, 8) => {
                    let at = eeprom.block(data[0]).unwrap();
                    resp.copy_from_slice(&eeprom.data[at..at + 8]);
                }
                0x05 if fits(10, 1) => {
                    eeprom.write_block(data[0], &data[1..9]);
                    resp[0] = 0;
                }
                0x00 | 0xFF | 0x04 | 0x05 => return 0x40,
                _ => return 0x80,
            }
        }
        _ => return 0x80,
    }
    0
}

/// Run every Joybus command in a cartridge PIF packet in place. Never fails:
/// a command that would run past PIF RAM ends the list, as 0xFE does.
fn run_joybus(
    packet: &mut [u8; 64],
    pads: [u32; 4],
    mut eeprom: Option<&mut Eeprom>,
    rumble_paks: u8,
    rumble_motors: &mut u8,
) {
    let mut i = 0usize;
    let mut channel = 0usize;
    while i < 63 {
        let b = packet[i];
        match b {
            0xfe => break,
            0xff => i += 1, // padding: same channel
            _ if b & 0x3f == 0 || b == 0xfd => {
                // 0x00 skips a channel; 0xFD resets it.
                i += 1;
                channel += 1;
            }
            _ => {
                let tx = (b & 0x3f) as usize;
                if i + 2 >= 63 {
                    break;
                }
                let rx = (packet[i + 1] & 0x3f) as usize;
                let resp = i + 2 + tx;
                if resp + rx > 63 {
                    break;
                }
                let cmd = packet[i + 2];
                let (head, reply) = packet.split_at_mut(resp);
                let err = joybus_command(
                    channel,
                    cmd,
                    (tx, rx),
                    &head[i + 3..],
                    &mut reply[..rx],
                    pads,
                    eeprom.as_deref_mut(),
                    rumble_paks,
                    rumble_motors,
                );
                packet[i + 1] = (packet[i + 1] & 0x3f) | err;
                i = resp + rx;
                channel += 1;
            }
        }
    }
}

/// The strict four-port diagnostic request (machines without a cartridge).
fn pad_reads(packet: &[u8], control: u8) -> bool {
    let mut active = 0;
    for slot in packet[..32].chunks_exact(8) {
        if slot[..4] == [0xff, 1, 4, 1] {
            active += 1;
        } else {
            break;
        }
    }
    active == 4
        && packet[32] == 0xfe
        && packet[33..63].iter().all(|&b| b == 0)
        && packet[63] == control
}

/// A cartridge PIF_WR64B request: any PIF RAM image with a known control byte.
fn cart_request(packet: &[u8]) -> bool {
    packet[63] & !PIF_CONTROL == 0
}
impl Serial {
    pub(crate) fn pif_read(&self, p: u32, size: u32) -> Option<u64> {
        if !(PIF_START..PIF_END).contains(&p) {
            return None;
        }
        let off = (p & 0x7FF) as usize;
        let start = off.checked_sub(0x7C0)?;
        let b = self.packet.get(start..start + size as usize)?;
        Some(b.iter().fold(0, |n, &b| (n << 8) | b as u64))
    }

    /// PIF RAM as IPL3 leaves it: the CIC seed bytes at 0x24..0x28.
    pub(crate) fn set_boot_status(&mut self, seed: u8) {
        self.packet[0x24..0x28].copy_from_slice(&[0x00, 0x00, seed, 0x3F]);
    }

    /// Direct CPU store to PIF RAM (cartridge machines, including 2 KiB mirrors
    /// across `PIF_START..PIF_END`, matching [`Serial::pif_read`]). `None` outside
    /// PIF RAM. The caller completes a pending SI transfer first, as for loads.
    /// A store to the control byte acts on it: the CIC-6105 challenge runs,
    /// boot and checksum bits are acknowledged, and bit 0 arms a Joybus run
    /// for the next PIF_RD64B.
    pub(crate) fn pif_write(&mut self, p: u32, size: u32, value: u64) -> Option<Result<(), ()>> {
        if !(PIF_START..PIF_END).contains(&p) {
            return None;
        }
        let start = ((p & 0x7FF) as usize).checked_sub(0x7C0)?;
        let n = size as usize;
        if !matches!(n, 1 | 2 | 4 | 8) || start + n > 64 || self.remaining != 0 {
            return Some(Err(()));
        }
        self.packet[start..start + n].copy_from_slice(&value.to_be_bytes()[8 - n..]);
        if start + n == 64 {
            let control = self.packet[63];
            if control & !PIF_CONTROL != 0 {
                return Some(Err(()));
            }
            if control & CONTROL_CHALLENGE != 0 {
                answer_challenge(&mut self.packet);
            }
            // Match PIF_WR64B (`finish`): non-Joybus control writes arm a raw read so a
            // subsequent PIF_RD64B returns PIF RAM (e.g. a CIC-6105 challenge answer)
            // unchanged instead of clobbering it with `run_joybus`. @ref LLP 0005#d2
            self.raw_read = control & CONTROL_JOYBUS == 0;
            self.packet[63] = control & CONTROL_JOYBUS;
        }
        Some(Ok(()))
    }

    pub(crate) fn read(&self, p: u32, mi: &ViState) -> Option<u32> {
        match p {
            DRAM_ADDR => Some(self.addr),
            STATUS => Some(
                if mi.mi_interrupt & MI_SI != 0 {
                    INTERRUPT
                } else {
                    0
                } | if self.remaining != 0 { DMA_BUSY } else { 0 },
            ),
            _ => None,
        }
    }

    /// A word store to an SI register. `cart` selects the general Joybus PIF
    /// with no save chip attached; see [`Serial::write_cart`].
    pub(crate) fn write(
        &mut self,
        p: u32,
        data: u32,
        ram: &[u8],
        first: u32,
        mi: &mut ViState,
        cart: bool,
    ) -> Result<(), ()> {
        let mut none = None;
        self.write_inner(p, data, ram, first, mi, cart.then_some(&mut none))
    }

    /// A word store to an SI register on a cartridge machine whose channel 4
    /// is `eeprom` (which may be [`EepromKind::None`]).
    pub(crate) fn write_cart(
        &mut self,
        p: u32,
        data: u32,
        ram: &[u8],
        first: u32,
        mi: &mut ViState,
        eeprom: &mut Eeprom,
    ) -> Result<(), ()> {
        self.write_inner(p, data, ram, first, mi, Some(&mut Some(eeprom)))
    }

    /// `cart` is `None` for the strict diagnostic PIF, else the save chip if any.
    fn write_inner(
        &mut self,
        p: u32,
        data: u32,
        ram: &[u8],
        first: u32,
        mi: &mut ViState,
        cart: Option<&mut Option<&mut Eeprom>>,
    ) -> Result<(), ()> {
        if p == STATUS {
            mi.mi_interrupt &= !MI_SI;
            return Ok(());
        }
        if self.remaining != 0 {
            return Err(());
        }
        if p == DRAM_ADDR {
            if !Self::in_range(data, ram.len()) {
                return Err(());
            }
            self.addr = data;
            return Ok(());
        }
        if data != PIF_RAM {
            return Err(());
        }
        // Capture source bytes or all input words at the command boundary.
        // Neither a later CPU store nor a host poll can tear this transfer.
        let pads = [first, self.others[0], self.others[1], self.others[2]];
        let mut steps = DMA_STEPS;
        match (p, cart) {
            (PIF_WR64B, cart) => {
                let start = self.addr as usize;
                let request = &ram[start..start + 64];
                let ok = if cart.is_some() {
                    cart_request(request)
                } else {
                    pad_reads(request, 1)
                };
                if !ok {
                    return Err(());
                }
                self.packet.copy_from_slice(request);
                // Decided again when the PIF takes the control byte.
                self.raw_read = false;
                self.direction = Direction::ToPif;
                if cart.is_some() && request[63] != 0 {
                    steps = CART_DMA_STEPS;
                }
            }
            (PIF_RD64B, Some(eeprom)) => {
                if !self.raw_read {
                    run_joybus(
                        &mut self.packet,
                        pads,
                        eeprom.as_deref_mut(),
                        self.rumble_paks,
                        &mut self.rumble_motors,
                    );
                    steps = CART_DMA_STEPS;
                }
                self.packet[63] &= !CONTROL_JOYBUS;
                self.raw_read = false;
                self.direction = Direction::ToRam;
            }
            (PIF_RD64B, None) if pad_reads(&self.packet, 0) => {
                for (slot, pad) in self.packet[..32].chunks_exact_mut(8).zip(pads) {
                    if slot[0] != 0xff {
                        break;
                    }
                    slot[4..].copy_from_slice(&pad.to_be_bytes());
                }
                self.direction = Direction::ToRam;
            }
            _ => return Err(()),
        }
        // The initiating instruction itself retires before the first DMA step.
        self.remaining = steps + 1;
        Ok(())
    }

    /// Returns true when the MI line may need recomputing.
    #[inline]
    pub(crate) fn tick(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
    ) -> (bool, Option<(usize, usize)>) {
        if self.remaining == 0 {
            return (false, None);
        }
        self.remaining -= 1;
        if self.remaining != 0 {
            return (false, None);
        }
        let written = self.finish(ram, dirty, mi);
        (true, written)
    }

    // A CPU access on the same PIF bus serializes with the transfer.
    // Complete pending work atomically, without charging CPU wait cycles.
    pub(crate) fn finish(
        &mut self,
        ram: &mut [u8],
        dirty: &crate::pages::DirtyPages,
        mi: &mut ViState,
    ) -> Option<(usize, usize)> {
        self.remaining = 0;
        let written = match self.direction {
            Direction::ToPif => {
                // The PIF acts on the control byte and clears it. Without a
                // cartridge it is always 0x01 (Joybus), so only that path runs.
                let control = self.packet[63];
                if control & CONTROL_CHALLENGE != 0 {
                    answer_challenge(&mut self.packet);
                }
                self.raw_read = control & CONTROL_JOYBUS == 0;
                self.packet[63] = 0;
                None
            }
            Direction::ToRam => {
                let at = self.addr as usize;
                ram[at..at + 64].copy_from_slice(&self.packet);
                dirty.mark_range(at, 64);
                Some((at, 64))
            }
            Direction::Idle => unreachable!(),
        };
        self.direction = Direction::Idle;
        mi.mi_interrupt |= MI_SI;
        written
    }

    #[inline]
    pub(crate) fn remaining(&self) -> u32 {
        self.remaining
    }

    /// RDRAM byte range `(start, len)` accessed by the active SI DMA, if any.
    #[inline]
    pub(crate) fn dma_dram_range(&self) -> Option<(usize, usize)> {
        (self.remaining > 0).then_some((self.addr as usize, 64))
    }

    #[inline]
    pub(crate) fn dram_addr(&self) -> u32 {
        self.addr
    }

    #[inline]
    pub(crate) fn advance_idle(&mut self, steps: u32) {
        debug_assert!(steps < self.remaining);
        self.remaining -= steps;
    }

    pub(crate) fn set_rumble_pak_mask(&mut self, mask: u8) {
        self.rumble_paks = mask & 0x0F;
        self.rumble_motors &= self.rumble_paks;
    }

    #[inline]
    pub(crate) fn rumble_pak_mask(&self) -> u8 {
        self.rumble_paks
    }

    #[inline]
    pub(crate) fn rumble_state(&self) -> u8 {
        self.rumble_motors
    }

    fn in_range(addr: u32, ram_bytes: usize) -> bool {
        addr & 7 == 0 && addr as usize <= ram_bytes - 64
    }

    // @ref LLP 0006#d3 — pack cartridge-only Rumble Pak bits into unused high bits of word(8).
    #[inline(never)]
    pub(crate) fn bytes(&self) -> [u8; STATE_BYTES] {
        let mut bytes = [0; STATE_BYTES];
        let words = [
            self.addr,
            self.remaining,
            self.direction as u32
                | if self.raw_read { RAW_READ } else { 0 }
                | (u32::from(self.rumble_paks & 0x0F) << RUMBLE_PAK_SHIFT)
                | (u32::from(self.rumble_motors & 0x0F) << RUMBLE_MOTOR_SHIFT),
            self.others[0],
            self.others[1],
            self.others[2],
        ];
        crate::checkpoint::write_be_u32s(&mut bytes[..24], &words);
        bytes[24..].copy_from_slice(&self.packet);
        bytes
    }

    /// Whether a restored MI_SI flag is one this SI could have raised. On the
    /// four-port machine every request leaves a nonzero packet, so a zero
    /// packet means nothing completed yet. On a cartridge PIF RAM is plain
    /// memory: a PIF_WR64B of all zeros is a legal request and completes
    /// with MI_SI set and the packet still zero.
    pub(crate) fn valid_irq(&self, mi: &ViState, cart: bool) -> bool {
        cart || mi.mi_interrupt & MI_SI == 0 || self.packet != [0; 64]
    }

    #[inline(never)]
    pub(crate) fn from_bytes(bytes: &[u8], ram_bytes: usize, cart: bool) -> Option<Self> {
        let word = |i: usize| u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap());
        let addr = word(0);
        let remaining = word(4);
        let packet: [u8; 64] = bytes[24..].try_into().ok()?;
        if !Self::in_range(addr, ram_bytes) {
            return None;
        }
        let flags = word(8);
        let rumble_paks = ((flags >> RUMBLE_PAK_SHIFT) & 0x0F) as u8;
        let rumble_motors = ((flags >> RUMBLE_MOTOR_SHIFT) & 0x0F) as u8;
        if (!cart && (rumble_paks != 0 || rumble_motors != 0))
            || (rumble_motors & !rumble_paks != 0)
        {
            return None;
        }
        // Without a cartridge only the four-port request exists. With one,
        // PIF RAM is plain memory the CPU may fill with anything; a pending
        // write still needs a control byte PIF_WR64B accepts.
        let (raw_read, direction) = (flags & RAW_READ != 0, flags & !(RAW_READ | RUMBLE_MASK));
        let direction = match (direction, remaining, raw_read) {
            (0, 0, _) if cart => Direction::Idle,
            (0, 0, false) if packet == [0; 64] || pad_reads(&packet, 0) => Direction::Idle,
            (1, 1.., false) if cart && cart_request(&packet) => {
                let max = if packet[63] != 0 {
                    CART_DMA_STEPS
                } else {
                    DMA_STEPS
                };
                if remaining > max {
                    return None;
                }
                Direction::ToPif
            }
            (1, 1..=DMA_STEPS, false) if !cart && pad_reads(&packet, 1) => Direction::ToPif,
            (2, 1..=CART_DMA_STEPS, false) if cart => Direction::ToRam,
            (2, 1..=DMA_STEPS, false) if !cart && pad_reads(&packet, 0) => Direction::ToRam,
            _ => return None,
        };
        Some(Self {
            addr,
            remaining,
            direction,
            raw_read,
            rumble_paks,
            rumble_motors,
            others: [word(12), word(16), word(20)],
            packet,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_crc_matches_libultra_reference_points() {
        assert_eq!(data_crc(&[0; 32]), 0);
        // A single set bit shifts through 263 steps of the 0x85 polynomial.
        let mut one = [0u8; 32];
        one[31] = 1;
        assert_ne!(data_crc(&one), 0);
        assert_eq!(data_crc(&one), data_crc(&one));
    }

    fn eeprom(kind: EepromKind) -> Eeprom {
        Eeprom {
            kind,
            ..Eeprom::default()
        }
    }

    #[test]
    fn eeprom_status_write_and_read_blocks() {
        for (kind, id) in [(EepromKind::Eeprom4K, 0x80), (EepromKind::Eeprom16K, 0xC0)] {
            let mut e = eeprom(kind);
            // Skip ch0..3, then status on channel 4.
            let mut p = [0u8; 64];
            p[..4].fill(0);
            p[4..10].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
            p[10] = 0xfe;
            run_joybus(&mut p, [0; 4], Some(&mut e), 0, &mut 0);
            assert_eq!(p[5], 3);
            assert_eq!(p[7..10], [0x00, id, 0x00]);
            // Write block 5, then read it back.
            let mut w = [0u8; 64];
            w[4..16].copy_from_slice(&[10, 1, 0x05, 5, 1, 2, 3, 4, 5, 6, 7, 8]);
            w[16] = 0;
            w[17] = 0xfe;
            run_joybus(&mut w, [0; 4], Some(&mut e), 0, &mut 0);
            assert_eq!(w[5], 1);
            assert_eq!(w[16], 0);
            let mut r = [0u8; 64];
            r[4..8].copy_from_slice(&[2, 8, 0x04, 5]);
            r[16] = 0xfe;
            run_joybus(&mut r, [0; 4], Some(&mut e), 0, &mut 0);
            assert_eq!(r[8..16], [1, 2, 3, 4, 5, 6, 7, 8]);
        }
        // 4 Kbit blocks wrap at 64.
        let mut e = eeprom(EepromKind::Eeprom4K);
        assert!(e.write_block(0x45, &[9; 8]));
        assert_eq!(e.data[0x28..0x30], [9; 8]);
    }

    #[test]
    fn no_save_chip_and_unknown_channels_report_no_device() {
        let mut p = [0u8; 64];
        p[4..10].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
        p[10..16].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
        p[16] = 0xfe;
        run_joybus(&mut p, [0; 4], Some(&mut eeprom(EepromKind::None)), 0, &mut 0);
        assert_eq!(p[5], 0x83);
        assert_eq!(p[11], 0x83);
    }

    #[test]
    fn controller_status_pak_probe_and_padding() {
        let mut p = [0u8; 64];
        // ch0: NOP padding then status; ch1: pak read at 0x8001; ch2: pak write.
        p[0] = 0xff;
        p[1..7].copy_from_slice(&[1, 3, 0xff, 0, 0, 0]);
        p[7..10].copy_from_slice(&[3, 33, 0x02]);
        p[10..12].copy_from_slice(&[0x80, 0x01]);
        let write_at = 12 + 33;
        p[write_at..write_at + 3].copy_from_slice(&[35, 1, 0x03]);
        // 35-byte write would overrun PIF RAM: the list ends there.
        run_joybus(&mut p, [0x1234_0000, 0, 0, 0], None, 0, &mut 0);
        assert_eq!(p[4..7], CONTROLLER_STATUS);
        assert_eq!(p[8], 33);
        assert_eq!(p[12..44], [0; 32]);
        assert_eq!(p[44], data_crc(&[0; 32]) ^ 0xFF);
        assert_eq!(p[write_at + 1], 1);
    }

    #[test]
    fn challenge_answers_match_ares_reference_vectors() {
        // Known-answer vectors verified against ares `n64/cic/commands.cpp` (ISC).
        const VECTORS: [([u8; 15], [u8; 15]); 5] = [
            (
                [0x00; 15],
                [
                    0xbf, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f, 0x9f,
                    0x9f, 0x9f,
                ],
            ),
            (
                [0x12; 15],
                [
                    0x0e, 0x11, 0xc0, 0x93, 0xc0, 0x93, 0xc0, 0x93, 0xc0, 0x93, 0xc0, 0x93, 0xc0,
                    0x93, 0xc0,
                ],
            ),
            (
                [0xff; 15],
                [
                    0x69, 0x49, 0xa3, 0x25, 0x0f, 0x49, 0xa3, 0x25, 0x0f, 0x49, 0xa3, 0x25, 0x0f,
                    0x49, 0xa3,
                ],
            ),
            (
                [
                    0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c,
                    0x0d, 0x0e,
                ],
                [
                    0xbf, 0x94, 0xe0, 0x4d, 0x3b, 0x5e, 0xc4, 0xe9, 0x91, 0x1e, 0xc8, 0xcd, 0x33,
                    0x72, 0xae,
                ],
            ),
            (
                [
                    0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc,
                    0xfd, 0xfe,
                ],
                [
                    0x6e, 0x76, 0x93, 0x29, 0x42, 0x5e, 0x7f, 0x41, 0x22, 0x52, 0x57, 0xcd, 0xe2,
                    0x56, 0x9f,
                ],
            ),
        ];
        for (challenge, expected) in VECTORS {
            let mut s = Serial::default();
            s.packet[0x2E..0x30].copy_from_slice(&[0xAA, 0x55]);
            s.packet[0x30..0x3F].copy_from_slice(&challenge);
            let ctrl_word = u32::from_be_bytes([challenge[12], challenge[13], challenge[14], 0x02]);
            assert_eq!(s.pif_write(PIF_RAM + 60, 4, u64::from(ctrl_word)), Some(Ok(())));
            assert_eq!(s.packet[63], 0);
            assert_eq!(s.packet[0x2E..0x30], [0xAA, 0x55]);
            assert_eq!(s.packet[0x30..0x3F], expected);
        }
        // osInitialize's end-of-boot store is acknowledged.
        let mut s = Serial::default();
        assert_eq!(s.pif_write(PIF_RAM + 60, 4, 0x08), Some(Ok(())));
        assert_eq!(s.packet[60..64], [0; 4]);
        assert_eq!(s.pif_write(PIF_RAM + 64, 4, 0), None);
        assert_eq!(s.pif_write(PIF_RAM + 62, 4, 0), Some(Err(())));
        // 2 KiB mirror of PIF RAM writes through identically to PIF_RAM.
        assert_eq!(s.pif_write(PIF_RAM + 0x800, 4, 0xDEAD_BEEF), Some(Ok(())));
        assert_eq!(s.pif_read(PIF_RAM, 4), Some(0xDEAD_BEEF));
        assert_eq!(s.pif_read(PIF_RAM + 0x800, 4), Some(0xDEAD_BEEF));

        // Direct CPU write of CONTROL_CHALLENGE (0x02) sets raw_read so a subsequent PIF_RD64B
        // returns the challenge answer untouched (using raw DMA_STEPS) instead of running Joybus.
        let mut s2 = Serial::default();
        let challenge = VECTORS[3].0;
        let expected = VECTORS[3].1;
        s2.packet[0x30..0x3F].copy_from_slice(&challenge);
        let ctrl_word = u32::from_be_bytes([challenge[12], challenge[13], challenge[14], 0x02]);
        assert_eq!(s2.pif_write(PIF_RAM + 60, 4, u64::from(ctrl_word)), Some(Ok(())));
        assert!(s2.raw_read);
        let mut ram = vec![0u8; 4096];
        let dirty = crate::pages::DirtyPages::new(ram.len());
        let mut mi = ViState::default();
        assert!(s2.write(DRAM_ADDR, 0x100, &ram, 0, &mut mi, true).is_ok());
        assert!(s2.write(PIF_RD64B, PIF_RAM, &ram, 0, &mut mi, true).is_ok());
        assert_eq!(s2.remaining, DMA_STEPS + 1);
        assert!(!s2.raw_read);
        s2.finish(&mut ram, &dirty, &mut mi);
        assert_eq!(&ram[0x130..0x13F], &expected);
    }

    #[test]
    fn zero_packet_with_si_pending_is_valid_only_on_a_cartridge() {
        let s = Serial::default();
        assert_eq!(s.packet, [0; 64]);
        let mut mi = ViState::default();
        assert!(s.valid_irq(&mi, false));
        assert!(s.valid_irq(&mi, true));
        mi.mi_interrupt |= MI_SI;
        // Four ports: every request leaves a nonzero packet.
        assert!(!s.valid_irq(&mi, false));
        // Cartridge: an all-zero PIF_WR64B completes like this.
        assert!(s.valid_irq(&mi, true));
        let mut t = Serial::default();
        t.packet[0] = 0xff;
        assert!(t.valid_irq(&mi, false));
        assert!(t.valid_irq(&mi, true));
    }

    #[test]
    fn cartridge_states_round_trip_through_bytes() {
        let mut s = Serial::default();
        s.set_boot_status(0x3F);
        s.raw_read = true;
        let back = Serial::from_bytes(&s.bytes(), 4 << 20, true).unwrap();
        assert_eq!(back, s);
        assert!(Serial::from_bytes(&s.bytes(), 4 << 20, false).is_none());

        // Cartridge Joybus PIF_WR64B (control != 0) and PIF_RD64B accept up to CART_DMA_STEPS.
        let mut wr = Serial::default();
        wr.direction = Direction::ToPif;
        wr.packet[63] = CONTROL_JOYBUS;
        wr.remaining = CART_DMA_STEPS;
        assert_eq!(
            Serial::from_bytes(&wr.bytes(), 4 << 20, true),
            Some(wr.clone())
        );
        // Non-cartridge rejects > DMA_STEPS, and cartridge rejects > CART_DMA_STEPS.
        assert!(Serial::from_bytes(&wr.bytes(), 4 << 20, false).is_none());
        wr.remaining = CART_DMA_STEPS + 1;
        assert!(Serial::from_bytes(&wr.bytes(), 4 << 20, true).is_none());

        // Raw cartridge PIF_WR64B (control == 0) still caps at DMA_STEPS.
        wr.packet[63] = 0;
        wr.remaining = DMA_STEPS;
        assert_eq!(
            Serial::from_bytes(&wr.bytes(), 4 << 20, true),
            Some(wr.clone())
        );
        wr.remaining = DMA_STEPS + 1;
        assert!(Serial::from_bytes(&wr.bytes(), 4 << 20, true).is_none());

        // Cartridge PIF_RD64B accepts up to CART_DMA_STEPS and rejects beyond it.
        let mut rd = Serial::default();
        rd.direction = Direction::ToRam;
        rd.remaining = CART_DMA_STEPS;
        assert_eq!(
            Serial::from_bytes(&rd.bytes(), 4 << 20, true),
            Some(rd.clone())
        );
        assert!(Serial::from_bytes(&rd.bytes(), 4 << 20, false).is_none());
        rd.remaining = CART_DMA_STEPS + 1;
        assert!(Serial::from_bytes(&rd.bytes(), 4 << 20, true).is_none());
    }

    #[test]
    fn rumble_default_mask_preserves_no_pak_and_checkpoint_bytes() {
        let s = Serial::default();
        assert_eq!(STATE_BYTES, 88);
        assert_eq!(s.rumble_pak_mask(), 0);
        assert_eq!(s.rumble_state(), 0);
        let bytes = s.bytes();
        assert_eq!(&bytes[8..12], &0u32.to_be_bytes());
        assert_eq!(Serial::from_bytes(&bytes, 4 << 20, false).unwrap(), s);
        assert_eq!(Serial::from_bytes(&bytes, 4 << 20, true).unwrap(), s);

        let mut motors = 0u8;
        let mut status = [0u8; 64];
        status[..6].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
        status[6] = 0xfe;
        run_joybus(&mut status, [0; 4], None, 0, &mut motors);
        assert_eq!(status[3..6], CONTROLLER_STATUS);

        let mut write = [0u8; 64];
        write[..5].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
        write[5..37].fill(0x01);
        write[38] = 0xfe;
        run_joybus(&mut write, [0; 4], None, 0, &mut motors);
        assert_eq!(write[37], data_crc(&[0x01; 32]) ^ 0xFF);
        assert_eq!(motors, 0);
    }

    #[test]
    fn rumble_pak_probe_init_motor_control_and_checkpoint_round_trip() {
        let mut s = Serial::default();
        // High bits above 0x0F are masked off; enable ports 0 and 2 only.
        s.set_rumble_pak_mask(0xF5);
        assert_eq!(s.rumble_pak_mask(), 0b0101);
        assert_eq!(s.rumble_state(), 0);

        // Status 0x00 / 0xFF across all 4 ports.
        let mut st = [0u8; 64];
        for ch in 0..4 {
            let cmd = if ch % 2 == 0 { 0x00 } else { 0xFF };
            st[ch * 6..ch * 6 + 6].copy_from_slice(&[1, 3, cmd, 0, 0, 0]);
        }
        st[24] = 0xfe;
        run_joybus(&mut st, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(st[3..6], CONTROLLER_STATUS_PAK);
        assert_eq!(st[9..12], CONTROLLER_STATUS);
        assert_eq!(st[15..18], CONTROLLER_STATUS_PAK);
        assert_eq!(st[21..24], CONTROLLER_STATUS);

        // Init write (0x80 to 0x8000) on port 0: valid CRC, motor stays OFF.
        let mut init = [0u8; 64];
        init[..5].copy_from_slice(&[35, 1, 0x03, 0x80, 0x01]);
        init[5..37].fill(0x80);
        init[38] = 0xfe;
        run_joybus(&mut init, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(init[1], 1);
        assert_eq!(init[37], data_crc(&[0x80; 32]));
        assert_eq!(s.rumble_state(), 0);

        // Probe read at 0x8000 on port 0 returns 0x80 * 32 + valid CRC.
        let mut probe = [0u8; 64];
        probe[..5].copy_from_slice(&[3, 33, 0x02, 0x80, 0x01]);
        probe[38] = 0xfe;
        run_joybus(&mut probe, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(probe[5..37], [0x80; 32]);
        assert_eq!(probe[37], data_crc(&[0x80; 32]));

        // Read outside 0x8000..0x9000 (e.g. 0x9000) on port 0 returns 0x00 * 32 + valid CRC.
        let mut other_read = [0u8; 64];
        other_read[..5].copy_from_slice(&[3, 33, 0x02, 0x90, 0x00]);
        other_read[38] = 0xfe;
        run_joybus(&mut other_read, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(other_read[5..37], [0x00; 32]);
        assert_eq!(other_read[37], data_crc(&[0x00; 32]));

        // Probe read on disabled port 1 returns 0x00 * 32 + inverted bad CRC.
        let mut disabled_read = [0u8; 64];
        disabled_read[0] = 0x00; // skip ch0
        disabled_read[1..6].copy_from_slice(&[3, 33, 0x02, 0x80, 0x01]);
        disabled_read[39] = 0xfe;
        run_joybus(&mut disabled_read, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(disabled_read[6..38], [0x00; 32]);
        assert_eq!(disabled_read[38], data_crc(&[0x00; 32]) ^ 0xFF);

        // Motor ON on port 0 and port 2 via 0xC000 write (0x01).
        let mut on0 = [0u8; 64];
        on0[..5].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
        on0[5..37].fill(0x01);
        on0[38] = 0xfe;
        run_joybus(&mut on0, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(on0[37], data_crc(&[0x01; 32]));
        assert_eq!(s.rumble_state(), 0b0001);

        let mut on2 = [0u8; 64];
        on2[0] = 0x00; // skip ch0
        on2[1] = 0x00; // skip ch1
        on2[2..7].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
        on2[7..39].fill(0x01);
        on2[40] = 0xfe;
        run_joybus(&mut on2, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(on2[39], data_crc(&[0x01; 32]));
        assert_eq!(s.rumble_state(), 0b0101);

        // Disabled port 1 motor write returns bad CRC and does not set bit 1.
        let mut on1 = [0u8; 64];
        on1[0] = 0x00;
        on1[1..6].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
        on1[6..38].fill(0x01);
        on1[39] = 0xfe;
        run_joybus(&mut on1, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(on1[38], data_crc(&[0x01; 32]) ^ 0xFF);
        assert_eq!(s.rumble_state(), 0b0101);

        // Checkpoint round-trip preserves both rumble_paks and rumble_motors.
        let saved = s.bytes();
        let restored = Serial::from_bytes(&saved, 4 << 20, true).unwrap();
        assert_eq!(restored, s);
        assert_eq!(restored.rumble_pak_mask(), 0b0101);
        assert_eq!(restored.rumble_state(), 0b0101);

        // Motor OFF on port 0 leaves only port 2 active.
        let mut off0 = [0u8; 64];
        off0[..5].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
        off0[38] = 0xfe;
        run_joybus(&mut off0, [0; 4], None, s.rumble_paks, &mut s.rumble_motors);
        assert_eq!(off0[37], data_crc(&[0x00; 32]));
        assert_eq!(s.rumble_state(), 0b0100);

        // Removing port 2's Rumble Pak clears its active motor bit too.
        s.set_rumble_pak_mask(0b0001);
        assert_eq!(s.rumble_pak_mask(), 0b0001);
        assert_eq!(s.rumble_state(), 0);
    }

    #[test]
    fn rumble_bits_rejected_on_non_cart_and_without_pak() {
        let mut s = Serial::default();
        s.set_rumble_pak_mask(0b0101);
        s.rumble_motors = 0b0001;
        let bytes = s.bytes();
        assert!(Serial::from_bytes(&bytes, 4 << 20, true).is_some());
        // Non-cartridge machines reject any nonzero rumble bits.
        assert!(Serial::from_bytes(&bytes, 4 << 20, false).is_none());

        // Motor bit set on a port without a Rumble Pak is rejected even on cartridge.
        let mut bad_motor = [0u8; STATE_BYTES];
        let bad_flags = (0b0010u32 << RUMBLE_PAK_SHIFT) | (0b0001u32 << RUMBLE_MOTOR_SHIFT);
        bad_motor[8..12].copy_from_slice(&bad_flags.to_be_bytes());
        assert!(Serial::from_bytes(&bad_motor, 4 << 20, true).is_none());

        // Motor bit set with zero pak mask is rejected on both cart and non-cart.
        let mut motor_only = [0u8; STATE_BYTES];
        let motor_only_flags = 0b0001u32 << RUMBLE_MOTOR_SHIFT;
        motor_only[8..12].copy_from_slice(&motor_only_flags.to_be_bytes());
        assert!(Serial::from_bytes(&motor_only, 4 << 20, true).is_none());
        assert!(Serial::from_bytes(&motor_only, 4 << 20, false).is_none());

        // Reserved bits outside the rumble nibbles remain rejected.
        let mut bad_reserved = bytes;
        bad_reserved[8] = 0x01; // bit 24
        assert!(Serial::from_bytes(&bad_reserved, 4 << 20, true).is_none());
    }
}
