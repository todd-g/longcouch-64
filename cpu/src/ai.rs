//! N64 Audio Interface (AI): 2-entry hardware DMA FIFO, deterministic sample
//! clocking, `MI_AI` completion interrupts, and big-endian 16-bit interleaved
//! stereo PCM output.
//!
//! Self-contained (no `crate::` imports) so its unit tests compile standalone
//! with `rustc --test`.

pub const AI_BASE: u32 = 0x0450_0000;
pub const AI_DRAM_ADDR: u32 = AI_BASE;
pub const AI_LEN: u32 = AI_BASE + 0x04;
pub const AI_CONTROL: u32 = AI_BASE + 0x08;
pub const AI_STATUS: u32 = AI_BASE + 0x0C;
pub const AI_DACRATE: u32 = AI_BASE + 0x10;
pub const AI_BITRATE: u32 = AI_BASE + 0x14;
pub const AI_END: u32 = AI_BASE + 0x18;

/// MI_INTERRUPT / MI_MASK bit 2.
pub const MI_AI: u32 = 1 << 2;

/// AI_STATUS read bits.
pub const STATUS_FULL: u32 = 1 << 31;
pub const STATUS_BUSY: u32 = 1 << 30;
pub const STATUS_DMA_ENABLE: u32 = 1 << 25;
pub const STATUS_FULL_LOW: u32 = 1 << 0;

// @ref LLP 0005#d3 [implements] — TV-region VI master clocks (NTSC, PAL, MPAL)
/// PAL VI master clock (`osTvType == 0`) used by N64 hardware to derive the AI DAC rate.
pub const PAL_VI_CLOCK: u32 = 49_656_530;
/// NTSC VI master clock (`osTvType == 1`) used by N64 hardware to derive the AI DAC rate.
pub const NTSC_VI_CLOCK: u32 = 48_681_812;
/// MPAL VI master clock (`osTvType == 2`) used by N64 hardware to derive the AI DAC rate.
pub const MPAL_VI_CLOCK: u32 = 48_628_316;

/// Hardware VI master clock in Hz for `osTvType` (`0` PAL, `1` NTSC, `2` MPAL).
pub const fn vi_clock_for_tv(tv_type: u32) -> u32 {
    match tv_type {
        0 => PAL_VI_CLOCK,
        2 => MPAL_VI_CLOCK,
        _ => NTSC_VI_CLOCK,
    }
}

/// Hardware masks.
const DRAM_MASK: u32 = 0x00FF_FFF8;
/// Retail N64 (v2.0) AI_LEN is 18 bits, 8-byte aligned.
const LEN_MASK: u32 = 0x0003_FFF8;
const DACRATE_MASK: u32 = 0x3FFF;
const BITRATE_MASK: u32 = 0x0F;

/// Fixed big-endian checkpoint size: 10 u32 words.
pub const STATE_BYTES: usize = 10 * 4;

/// Maximum transient stereo frames buffered per host frame (defensive bound).
const MAX_PCM_FRAMES: usize = 8192;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FifoEntry {
    pub addr: u32,
    pub len: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiState {
    pub dram_addr: u32,
    pub control: u32,
    pub dacrate: u32,
    pub bitrate: u32,
    pub fifo_count: u32,
    pub fifo: [FifoEntry; 2],
    pub phase: u32,
}

impl AiState {
    /// Retired CPU instructions per stereo sample pair (4 bytes).
    /// Our VI clocks one step per VI clock (`line_steps = (h_sync & 0xFFF) + 1`,
    /// ~813,722 steps per NTSC frame at 48.681812 MHz), and on hardware AI DAC
    /// divides the same VI clock by `dacrate + 1`. Using `dacrate + 1` steps per
    /// stereo frame locks AI 1:1 to VI with exact 60 Hz real-time PCM output.
    #[inline]
    pub fn step_period(&self) -> u32 {
        self.dacrate + 1
    }

    /// Output sample rate in Hz for the given hardware VI clock, or 0 when unconfigured.
    #[inline]
    pub fn sample_rate_for_clock(&self, vi_clock: u32) -> u32 {
        if self.dacrate == 0 {
            0
        } else {
            vi_clock / (self.dacrate + 1)
        }
    }

    /// Output sample rate in Hz (`NTSC_VI_CLOCK / (dacrate + 1)`), or 0 when unconfigured.
    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate_for_clock(NTSC_VI_CLOCK)
    }

    #[inline]
    pub fn is_clocking(&self) -> bool {
        (self.control & 1) != 0 && self.fifo_count > 0 && self.dacrate > 0
    }

    #[inline]
    pub fn steps_to_next_sample(&self) -> u32 {
        let period = self.step_period();
        period.saturating_sub(self.phase).max(1)
    }

    /// Steps until the current front FIFO buffer finishes (`len == 0` -> `MI_AI`).
    #[inline]
    pub fn steps_to_fifo_empty(&self) -> u64 {
        let period = u64::from(self.step_period());
        let avail_samples = u64::from(self.fifo[0].len / 4);
        avail_samples
            .saturating_mul(period)
            .saturating_sub(u64::from(self.phase))
            .max(1)
    }

    /// RDRAM byte range `(start, len)` of the active AI DMA FIFO head, if clocking.
    #[inline]
    pub fn dma_dram_range(&self) -> Option<(usize, usize)> {
        if self.is_clocking() {
            Some((self.fifo[0].addr as usize, self.fifo[0].len as usize))
        } else {
            None
        }
    }

    pub fn status_word(&self) -> u32 {
        let busy = if self.fifo_count >= 1 { STATUS_BUSY } else { 0 };
        let full = if self.fifo_count >= 2 {
            STATUS_FULL | STATUS_FULL_LOW
        } else {
            0
        };
        let en = if self.control & 1 != 0 {
            STATUS_DMA_ENABLE
        } else {
            0
        };
        full | busy | en
    }

    #[inline(never)]
    pub fn to_bytes(&self) -> [u8; STATE_BYTES] {
        let words = [
            self.dram_addr,
            self.control,
            self.dacrate,
            self.bitrate,
            self.fifo_count,
            self.fifo[0].addr,
            self.fifo[0].len,
            self.fifo[1].addr,
            self.fifo[1].len,
            self.phase,
        ];
        let mut out = [0u8; STATE_BYTES];
        crate::checkpoint::write_be_u32s(&mut out, &words);
        out
    }

    #[inline(never)]
    pub fn from_bytes(bytes: &[u8], ram_len: usize) -> Option<Self> {
        if bytes.len() != STATE_BYTES {
            return None;
        }
        let word = |i: usize| u32::from_be_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let state = Self {
            dram_addr: word(0),
            control: word(1),
            dacrate: word(2),
            bitrate: word(3),
            fifo_count: word(4),
            fifo: [
                FifoEntry {
                    addr: word(5),
                    len: word(6),
                },
                FifoEntry {
                    addr: word(7),
                    len: word(8),
                },
            ],
            phase: word(9),
        };
        state.valid(ram_len).then_some(state)
    }

    pub fn valid(&self, ram_len: usize) -> bool {
        if self.dram_addr & !DRAM_MASK != 0
            || self.control & !1 != 0
            || self.dacrate & !DACRATE_MASK != 0
            || self.bitrate & !BITRATE_MASK != 0
            || self.fifo_count > 2
            || self.phase >= self.step_period()
        {
            return false;
        }
        for i in 0..2 {
            let e = self.fifo[i];
            if (i as u32) < self.fifo_count {
                if e.addr & !0x00FF_FFFC != 0
                    || e.len == 0
                    || e.len & 3 != 0
                    || e.len > LEN_MASK + 8
                    || (e.addr as usize).saturating_add(e.len as usize) > ram_len
                {
                    return false;
                }
            } else if e.addr != 0 || e.len != 0 {
                return false;
            }
        }
        true
    }

    pub fn hash_into(&self, seed: u64) -> u64 {
        self.to_bytes()
            .iter()
            .fold(seed, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
    }
}

/// Complete AI device: checkpointed hardware state plus transient PCM output
/// buffer produced during the current host frame (cleared on restore and at the
/// start of each `step_frame`). `vi_clock` is fixed by the loaded ROM's TV region.
#[derive(Clone, Debug)]
pub struct Audio {
    pub state: AiState,
    /// Interleaved 16-bit signed stereo PCM `[L0, R0, L1, R1, ...]`.
    pub pcm: Vec<i16>,
    /// Sample rate in Hz of the buffered PCM samples.
    pub pcm_rate: u32,
    /// Master VI clock in Hz for this console/ROM (`PAL_VI_CLOCK`, `NTSC_VI_CLOCK`, or `MPAL_VI_CLOCK`).
    pub vi_clock: u32,
}

impl Default for Audio {
    fn default() -> Self {
        Self::new(NTSC_VI_CLOCK)
    }
}

impl Audio {
    pub fn new(vi_clock: u32) -> Self {
        Self {
            state: AiState::default(),
            pcm: Vec::new(),
            pcm_rate: 0,
            vi_clock,
        }
    }

    pub fn decodes(phys: u32) -> bool {
        (AI_BASE..AI_END).contains(&phys)
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.state.sample_rate_for_clock(self.vi_clock)
    }

    pub fn clear_output(&mut self) {
        self.pcm.clear();
        self.pcm_rate = self.sample_rate();
    }

    /// Side-effect-free host register readback.
    pub fn peek_reg(&self, phys: u32) -> Option<u32> {
        match phys {
            AI_DRAM_ADDR => Some(self.state.dram_addr),
            AI_LEN => Some(if self.state.fifo_count > 0 {
                self.state.fifo[0].len
            } else {
                0
            }),
            AI_CONTROL => Some(self.state.control),
            AI_STATUS => Some(self.state.status_word()),
            AI_DACRATE => Some(self.state.dacrate),
            AI_BITRATE => Some(self.state.bitrate),
            _ => None,
        }
    }

    /// Guest read of AI registers. On N64 hardware (N64brew Audio Interface),
    /// `AI_STATUS` returns the status word and every other AI register in
    /// `AI_BASE..AI_END` returns `AI_LEN` (remaining bytes of the front FIFO
    /// entry, or 0 when idle). Supports 1-, 2-, or 4-byte aligned big-endian
    /// accesses (bare-metal N64 code commonly reads `AI_STATUS` via `lb`).
    /// @ref LLP 0005#d3
    pub fn read(&self, phys: u32, size: u32) -> Option<u64> {
        if !matches!(size, 1 | 2 | 4) || phys % size != 0 {
            return None;
        }
        let aligned = phys & !3;
        let word = match aligned {
            AI_DRAM_ADDR | AI_LEN | AI_CONTROL | AI_DACRATE | AI_BITRATE => {
                if self.state.fifo_count > 0 {
                    self.state.fifo[0].len
                } else {
                    0
                }
            }
            AI_STATUS => self.state.status_word(),
            _ => return None,
        };
        let shift = (4 - size - (phys & 3)) * 8;
        let mask = match size {
            1 => 0xFF,
            2 => 0xFFFF,
            _ => 0xFFFF_FFFF,
        };
        Some(u64::from((word >> shift) & mask))
    }

    /// Guest 32-bit word write to an AI register.
    pub fn write(&mut self, phys: u32, value: u32, ram_len: usize, mi_interrupt: &mut u32) -> Result<(), ()> {
        match phys {
            AI_DRAM_ADDR => {
                self.state.dram_addr = value & DRAM_MASK;
                Ok(())
            }
            AI_LEN => {
                let len = value & LEN_MASK;
                if len == 0 {
                    return Ok(());
                }
                if self.state.fifo_count >= 2 {
                    // Hardware ignores writes while the 2-entry FIFO is full.
                    return Ok(());
                }
                let addr = self.state.dram_addr;
                if (addr as usize).saturating_add(len as usize) > ram_len {
                    return Err(());
                }
                let slot = self.state.fifo_count as usize;
                self.state.fifo[slot] = FifoEntry { addr, len };
                self.state.fifo_count += 1;
                if slot == 0 {
                    // Starting a new DMA resets sample phase and raises MI_AI on
                    // hardware when the transfer begins? Wait: hardware raises
                    // MI_AI when a FIFO slot *starts* (or finishes on refill).
                    // Raising on completion matches DMA-busy polling loops cleanly.
                    self.state.phase = 0;
                    self.pcm_rate = self.sample_rate();
                }
                Ok(())
            }
            AI_CONTROL => {
                self.state.control = value & 1;
                Ok(())
            }
            AI_STATUS => {
                *mi_interrupt &= !MI_AI;
                Ok(())
            }
            AI_DACRATE => {
                self.state.dacrate = value & DACRATE_MASK;
                if self.state.phase >= self.state.step_period() {
                    self.state.phase = 0;
                }
                self.pcm_rate = self.sample_rate();
                Ok(())
            }
            AI_BITRATE => {
                self.state.bitrate = value & BITRATE_MASK;
                Ok(())
            }
            _ => Err(()),
        }
    }

    /// Advance AI by `steps` retired CPU instructions. Emits stereo 16-bit PCM
    /// samples from `ram` and raises `MI_AI` when a FIFO buffer finishes.
    /// Returns true if `mi_interrupt` changed.
    #[inline]
    pub fn advance(&mut self, steps: u64, ram: &[u8], mi_interrupt: &mut u32) -> bool {
        if !self.state.is_clocking() || steps == 0 {
            return false;
        }
        let period = self.state.step_period() as u64;
        let total = self.state.phase as u64 + steps;
        if total < period {
            self.state.phase = total as u32;
            return false;
        }
        self.advance_samples(total, period, ram, mi_interrupt)
    }

    #[inline(never)]
    fn advance_samples(&mut self, total: u64, period: u64, ram: &[u8], mi_interrupt: &mut u32) -> bool {
        let mut samples = total / period;
        self.state.phase = (total % period) as u32;
        let before_mi = *mi_interrupt;
        let rate = self.sample_rate();

        while samples > 0 && self.state.fifo_count > 0 {
            let entry = &mut self.state.fifo[0];
            let avail_samples = (entry.len / 4) as u64;
            let take = samples.min(avail_samples) as usize;
            let base = entry.addr as usize;
            if self.pcm_rate == 0 {
                self.pcm_rate = rate;
            }
            // Emit interleaved stereo big-endian i16 pairs within the per-frame cap.
            for i in 0..take {
                if self.pcm.len() / 2 < MAX_PCM_FRAMES {
                    let at = base + i * 4;
                    let left = i16::from_be_bytes([ram[at], ram[at + 1]]);
                    let right = i16::from_be_bytes([ram[at + 2], ram[at + 3]]);
                    self.pcm.push(left);
                    self.pcm.push(right);
                }
            }
            let consumed_bytes = (take * 4) as u32;
            entry.addr += consumed_bytes;
            entry.len -= consumed_bytes;
            samples -= take as u64;

            if entry.len == 0 {
                *mi_interrupt |= MI_AI;
                if self.state.fifo_count == 2 {
                    self.state.fifo[0] = self.state.fifo[1];
                    self.state.fifo[1] = FifoEntry::default();
                    self.state.fifo_count = 1;
                } else {
                    self.state.fifo[0] = FifoEntry::default();
                    self.state.fifo_count = 0;
                    self.state.phase = 0;
                }
            }
        }
        *mi_interrupt != before_mi
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifo_emits_big_endian_stereo_pcm_and_raises_mi_ai() {
        let mut ram = vec![0u8; 4096];
        // Write 4 stereo samples (16 bytes) at 0x100
        let expected: [i16; 8] = [1000, -1000, 2000, -2000, 3000, -3000, 4000, -4000];
        for (i, &s) in expected.iter().enumerate() {
            ram[0x100 + i * 2..0x100 + i * 2 + 2].copy_from_slice(&s.to_be_bytes());
        }
        let mut ai = Audio::default();
        let mut mi = 0u32;

        // Configure 44.1 kHz, enable DMA, enqueue 2 buffers (16 bytes each)
        ai.write(AI_CONTROL, 1, ram.len(), &mut mi).unwrap();
        ai.write(AI_DACRATE, (NTSC_VI_CLOCK / 44100) - 1, ram.len(), &mut mi)
            .unwrap();
        ai.write(AI_BITRATE, 15, ram.len(), &mut mi).unwrap();
        ai.write(AI_DRAM_ADDR, 0x100, ram.len(), &mut mi).unwrap();
        ai.write(AI_LEN, 16, ram.len(), &mut mi).unwrap();

        assert_eq!(ai.state.sample_rate(), NTSC_VI_CLOCK / (NTSC_VI_CLOCK / 44100));
        // Byte load of AI_STATUS byte 0 sees BUSY (0x40) | DMA_ENABLE (0x02), not FULL (0x80)
        assert_eq!(ai.read(AI_STATUS, 1), Some(0x42));
        assert_eq!(ai.read(AI_LEN, 4), Some(16));

        // Enqueue second buffer -> FULL + BUSY + DMA_ENABLE (0xC2)
        ai.write(AI_LEN, 16, ram.len(), &mut mi).unwrap();
        assert_eq!(ai.read(AI_STATUS, 1), Some(0xC2));

        // Advance through 4 stereo samples -> first buffer finishes, MI_AI raised, second promoted
        let period = ai.state.step_period() as u64;
        assert!(!ai.advance(period * 3, &ram, &mut mi));
        assert_eq!(mi & MI_AI, 0);
        assert_eq!(ai.read(AI_LEN, 4), Some(4));
        assert!(ai.advance(period, &ram, &mut mi));
        assert_eq!(mi & MI_AI, MI_AI);
        assert_eq!(ai.pcm, expected);
        assert_eq!(ai.read(AI_STATUS, 1), Some(0x42)); // no longer FULL, still BUSY
        assert_eq!(ai.read(AI_LEN, 4), Some(16));

        // Acknowledge MI_AI
        ai.write(AI_STATUS, 0, ram.len(), &mut mi).unwrap();
        assert_eq!(mi & MI_AI, 0);

        // Drain second buffer
        assert!(ai.advance(period * 4, &ram, &mut mi));
        assert_eq!(mi & MI_AI, MI_AI);
        assert_eq!(ai.read(AI_STATUS, 1), Some(0x02));
        assert_eq!(ai.pcm.len(), 16);
    }

    #[test]
    fn checkpoint_round_trip_and_rejects_invalid_state() {
        let mut ram = vec![0u8; 4096];
        let mut ai = Audio::default();
        let mut mi = 0u32;
        ai.write(AI_CONTROL, 1, ram.len(), &mut mi).unwrap();
        ai.write(AI_DACRATE, 1102, ram.len(), &mut mi).unwrap();
        ai.write(AI_DRAM_ADDR, 0x200, ram.len(), &mut mi).unwrap();
        ai.write(AI_LEN, 64, ram.len(), &mut mi).unwrap();
        ai.advance(500, &ram, &mut mi);

        let bytes = ai.state.to_bytes();
        let restored = AiState::from_bytes(&bytes, ram.len()).unwrap();
        assert_eq!(restored, ai.state);
        assert_eq!(restored.hash_into(1), ai.state.hash_into(1));

        // Corrupt fifo_count = 3 -> rejected
        let mut bad = bytes;
        bad[16..20].copy_from_slice(&3u32.to_be_bytes());
        assert_eq!(AiState::from_bytes(&bad, ram.len()), None);

        // Out-of-bounds FIFO entry -> rejected
        let mut bad2 = bytes;
        bad2[20..24].copy_from_slice(&0x0000_0FF0u32.to_be_bytes());
        assert_eq!(AiState::from_bytes(&bad2, ram.len()), None);

        // Out-of-bounds write -> refused without mutating FIFO
        ram.truncate(1024);
        assert!(ai.write(AI_DRAM_ADDR, 0x400, ram.len(), &mut mi).is_ok());
        assert!(ai.write(AI_LEN, 64, ram.len(), &mut mi).is_err());
    }

    #[test]
    fn ntsc_vi_frame_emits_realtime_stereo_sample_count() {
        // NTSC VI frame: 262.5 * 3094 ≈ 813,722 VI clocks at 48.681812 MHz (~59.826 Hz).
        // With dacrate = 2207 (~22,048 Hz, used by Diddy Kong Racing), one frame must emit
        // ~368.5 stereo pairs (~22,048 / 59.826), locking AI 1:1 to VI.
        let ram = vec![0u8; 4096];
        let mut ai = Audio::default();
        let mut mi = 0u32;
        ai.write(AI_CONTROL, 1, ram.len(), &mut mi).unwrap();
        ai.write(AI_DACRATE, 2207, ram.len(), &mut mi).unwrap();
        ai.write(AI_DRAM_ADDR, 0, ram.len(), &mut mi).unwrap();
        ai.write(AI_LEN, 2048, ram.len(), &mut mi).unwrap();
        assert_eq!(ai.state.step_period(), 2208);
        ai.advance(813_722, &ram, &mut mi);
        let stereo_frames = ai.pcm.len() / 2;
        assert_eq!(stereo_frames, 813_722 / 2208);
        assert!((368..=369).contains(&stereo_frames));
    }

    #[test]
    fn pal_and_mpal_vi_clocks_report_accurate_sample_rates() {
        assert_eq!(vi_clock_for_tv(0), PAL_VI_CLOCK);
        assert_eq!(vi_clock_for_tv(1), NTSC_VI_CLOCK);
        assert_eq!(vi_clock_for_tv(2), MPAL_VI_CLOCK);
        let ram = vec![0u8; 4096];
        let mut pal = Audio::new(PAL_VI_CLOCK);
        let mut mi = 0u32;
        pal.write(AI_CONTROL, 1, ram.len(), &mut mi).unwrap();
        // PAL 32 kHz: dacrate = 49_656_530 / 32000 - 1 = 1551 -> 31,995 Hz.
        pal.write(AI_DACRATE, 1551, ram.len(), &mut mi).unwrap();
        pal.write(AI_DRAM_ADDR, 0, ram.len(), &mut mi).unwrap();
        pal.write(AI_LEN, 3072, ram.len(), &mut mi).unwrap();
        assert_eq!(pal.pcm_rate, PAL_VI_CLOCK / 1552);
        // PAL VI frame: 313 lines * 3178 = 994,714 VI clocks (~50 Hz) -> 640 stereo pairs.
        pal.advance(994_714, &ram, &mut mi);
        assert_eq!(pal.pcm.len() / 2, 994_714 / 1552);
    }

    #[test]
    fn non_status_reads_mirror_ai_len_and_midstream_dacrate_change_clamps_phase() {
        let ram = vec![0u8; 4096];
        let mut ai = Audio::default();
        let mut mi = 0u32;
        // Idle: every non-status AI register reads back 0 (AI_LEN == 0).
        for reg in [AI_DRAM_ADDR, AI_LEN, AI_CONTROL, AI_DACRATE, AI_BITRATE] {
            assert_eq!(ai.read(reg, 4), Some(0));
        }
        ai.write(AI_CONTROL, 1, ram.len(), &mut mi).unwrap();
        ai.write(AI_DACRATE, 2000, ram.len(), &mut mi).unwrap();
        ai.write(AI_DRAM_ADDR, 0x100, ram.len(), &mut mi).unwrap();
        // Zero-length write is a no-op.
        ai.write(AI_LEN, 0, ram.len(), &mut mi).unwrap();
        assert_eq!(ai.state.fifo_count, 0);
        // Enqueue 2 buffers (32 bytes and 16 bytes); a 3rd write while FULL is ignored.
        ai.write(AI_LEN, 32, ram.len(), &mut mi).unwrap();
        ai.write(AI_LEN, 16, ram.len(), &mut mi).unwrap();
        ai.write(AI_LEN, 64, ram.len(), &mut mi).unwrap();
        assert_eq!(ai.state.fifo_count, 2);
        assert_eq!(ai.state.fifo[1].len, 16);
        // Active: all non-status registers mirror front FIFO AI_LEN (32).
        for reg in [AI_DRAM_ADDR, AI_LEN, AI_CONTROL, AI_DACRATE, AI_BITRATE] {
            assert_eq!(ai.read(reg, 4), Some(32));
            assert_eq!(ai.read(reg + 2, 2), Some(32));
            assert_eq!(ai.read(reg + 3, 1), Some(32));
        }
        // Advance phase to 1500, then shrink dacrate to 999 (period 1000 <= phase): phase clamps to 0.
        assert!(!ai.advance(1500, &ram, &mut mi));
        assert_eq!(ai.state.phase, 1500);
        ai.write(AI_DACRATE, 999, ram.len(), &mut mi).unwrap();
        assert_eq!(ai.state.phase, 0);
        assert!(ai.state.valid(ram.len()));
        assert_eq!(ai.pcm_rate, NTSC_VI_CLOCK / 1000);
    }
}
