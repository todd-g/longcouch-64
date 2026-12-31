//! Opt-in video diagnostic devices: a subset of the N64 MIPS Interface (MI)
//! and Video Interface (VI) at their real physical addresses.
//!
//! Only machines built with [`crate::Machine::new_video`] have them. The MI
//! keeps the interrupt flags and mask and drives COP0 Cause.IP2. The VI keeps
//! the registers a progressive, unfiltered picture needs, counts half-lines
//! from the instruction clock, raises its interrupt at `V_INTR` and scans the
//! framebuffer out of guest RAM when the beam reaches the end of the active
//! window. That instant is the frame boundary. Everything else (other MI
//! sources, interlace, filtering, gamma, register readback other than
//! `V_CURRENT`) halts the machine with an [`Unsupported`] reason instead of
//! guessing. See the README for sources and the timing rule.
//!
//! Cartridge machines run the VI in flexible mode ([`Video::flexible`]):
//! every VI register takes its full hardware bit mask and reads back, the
//! scanout samples with the scale registers' subpixel start, and a window it
//! cannot show (blank type, empty or unreachable window, zero scale, origin
//! past RAM) produces a black picture instead of halting. Interlace,
//! filtering and gamma are still not modeled.

/// Physical base addresses.
pub const MI_BASE: u32 = 0x0430_0000;
pub const VI_BASE: u32 = 0x0440_0000;

/// MI registers (physical addresses).
pub const MI_MODE: u32 = MI_BASE;
pub const MI_VERSION: u32 = MI_BASE + 0x04;
pub const MI_INTERRUPT: u32 = MI_BASE + 0x08;
pub const MI_MASK: u32 = MI_BASE + 0x0C;

/// VI registers (physical addresses).
pub const VI_CTRL: u32 = VI_BASE;
pub const VI_ORIGIN: u32 = VI_BASE + 0x04;
pub const VI_WIDTH: u32 = VI_BASE + 0x08;
pub const VI_V_INTR: u32 = VI_BASE + 0x0C;
pub const VI_V_CURRENT: u32 = VI_BASE + 0x10;
pub const VI_BURST: u32 = VI_BASE + 0x14;
pub const VI_V_SYNC: u32 = VI_BASE + 0x18;
pub const VI_H_SYNC: u32 = VI_BASE + 0x1C;
pub const VI_H_SYNC_LEAP: u32 = VI_BASE + 0x20;
pub const VI_H_VIDEO: u32 = VI_BASE + 0x24;
pub const VI_V_VIDEO: u32 = VI_BASE + 0x28;
pub const VI_V_BURST: u32 = VI_BASE + 0x2C;
pub const VI_X_SCALE: u32 = VI_BASE + 0x30;
pub const VI_Y_SCALE: u32 = VI_BASE + 0x34;
/// One past the last VI register.
const VI_END: u32 = VI_BASE + 0x38;

/// MI_VERSION after reset: RSP 2, RDP 2, RAC 1, IO 2.
pub const MI_VERSION_VALUE: u32 = 0x0202_0102;

/// Flexible-mode register masks (the bits hardware keeps).
const FLEX_CTRL: u32 = 0x0001_FFFF;
const FLEX_H_SYNC: u32 = 0x001F_0FFF;
const FLEX_SPAN: u32 = 0x03FF_03FF;
const FLEX_SCALE: u32 = 0x0FFF_0FFF;

/// Picture a flexible scanout shows when the window is empty.
const BLANK_SIZE: (u32, u32) = (320, 240);

/// MI_INTERRUPT / MI_MASK read bit for the VI (bit order SP, SI, AI, VI, PI, DP).
pub const MI_VI: u32 = 1 << 3;
/// MI_MASK write bits: bit 2n clears and bit 2n+1 sets source n's mask.
pub const MI_MASK_CLEAR_VI: u32 = 1 << 6;
pub const MI_MASK_SET_VI: u32 = 1 << 7;
/// Cause.IP2, the line the RCP's MI interrupt drives.
pub const IP2: u32 = 1 << 10;

/// VI_CTRL fields: TYPE (bits 1..0), SERRATE (bit 6), and AA_MODE (bits 9..8).
pub const CTRL_TYPE: u32 = 3;
pub const TYPE_BLANK: u32 = 0;
pub const TYPE_RGBA5551: u32 = 2;
pub const TYPE_RGBA8888: u32 = 3;
/// Interlaced serrate mode (`VI_CTRL` bit 6).
pub const CTRL_SERRATE: u32 = 1 << 6;
pub const CTRL_AA_MODE: u32 = 3 << 8;
/// AA_MODE 3: no anti-aliasing and no resampling, pixels replicated.
pub const AA_REPLICATE: u32 = 3 << 8;

/// Largest picture the scanout produces.
pub const MAX_WIDTH: u32 = 640;
pub const MAX_HEIGHT: u32 = 480;

/// Why a video machine halted on something it does not model. Paired with
/// `Fault::Unmapped` (whose `addr` names the register or the fetch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    /// A load from an MI/VI register this core does not read back, or an access that is not a word.
    Read { addr: u32 },
    /// A store to an MI/VI register this core does not model, or that is not a word.
    Write { addr: u32 },
    /// A store of a value with bits or modes this core does not model.
    Value { addr: u32, value: u32 },
    /// The scanout window or a framebuffer fetch cannot be produced.
    Scanout { addr: u32 },
}

impl Unsupported {
    /// `(kind, address)`: 1 read, 2 write, 3 value, 4 scanout.
    pub fn code(self) -> (u32, u32) {
        match self {
            Unsupported::Read { addr } => (1, addr),
            Unsupported::Write { addr } => (2, addr),
            Unsupported::Value { addr, .. } => (3, addr),
            Unsupported::Scanout { addr } => (4, addr),
        }
    }
}

/// Device state a checkpoint carries. All register fields hold what the
/// guest stored, already checked against the modeled subset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ViState {
    pub ctrl: u32,
    pub origin: u32,
    pub width: u32,
    pub v_intr: u32,
    /// Current half-line: even, 0..=v_sync.
    pub v_current: u32,
    pub v_sync: u32,
    pub h_sync: u32,
    pub h_video: u32,
    pub v_video: u32,
    pub x_scale: u32,
    pub y_scale: u32,
    /// Steps already spent in the current line, below `line_steps()`.
    pub phase: u32,
    /// Completed scanouts (frames), wrapping.
    pub fields: u32,
    /// MI_MASK (bits 0..=5).
    pub mi_mask: u32,
    /// MI_INTERRUPT (only the VI bit has a source here).
    pub mi_interrupt: u32,
}

/// Bytes of [`ViState`] in a version 4 checkpoint.
pub const STATE_BYTES: usize = 15 * 4;

/// The last scanned picture: RGBA8888, row-major, `width * height * 4` bytes.
#[derive(Clone, Copy, Debug)]
pub struct Picture<'a> {
    pub width: u32,
    pub height: u32,
    pub rgba: &'a [u8],
}

impl Picture<'_> {
    /// FNV-1a 64 over width and height (big endian) and the RGBA bytes.
    pub fn hash(&self) -> u64 {
        let h = crate::fnv(crate::FNV_SEED, &self.width.to_be_bytes());
        let h = crate::fnv(h, &self.height.to_be_bytes());
        crate::fnv(h, self.rgba)
    }
}

/// The devices plus the transient picture output (not checkpointed).
#[derive(Clone, Debug, Default)]
pub(crate) struct Video {
    pub(crate) state: ViState,
    pub(crate) picture: Vec<u8>,
    pub(crate) size: Option<(u32, u32)>,
    /// Why the machine halted on a device feature it does not model.
    pub(crate) unsupported: Option<Unsupported>,
    /// Cartridge machines: full hardware register masks and readback, and a
    /// scanout that never halts. Not checkpointed: the machine kind fixes it.
    pub(crate) flexible: bool,
    /// Transient host flag: when true, `next_line_flexible` advances `fields` and
    /// fires `MI_VI` as usual without running `scan_flexible` (used on rollback
    /// replay frames and GPU-FBO-presented frames; excluded from checkpoints/digests).
    pub(crate) skip_scanout: bool,
}

/// What a clock tick produced.
pub(crate) enum Tick {
    /// The beam stayed on its line: no device state but `phase` changed.
    Idle,
    /// The beam moved to the next line (and may have raised the VI flag).
    Line,
    /// The beam reached the end of the active window: a picture was scanned.
    Frame,
}

fn span(v: u32) -> (u32, u32) {
    (v >> 16 & 0x3FF, v & 0x3FF)
}

impl ViState {
    /// Steps per line: `H_SYNC` bits 11..0 plus one (a model rule, see README).
    pub fn line_steps(&self) -> u32 {
        (self.h_sync & 0xFFF) + 1
    }

    /// The MI interrupt line, which drives Cause.IP2.
    pub fn line(&self) -> bool {
        self.mi_interrupt & self.mi_mask != 0
    }

    #[inline(never)]
    pub fn bytes(&self) -> [u8; STATE_BYTES] {
        let mut b = [0; STATE_BYTES];
        crate::checkpoint::write_be_u32s(&mut b, &self.words());
        b
    }

    fn words(&self) -> [u32; 15] {
        [
            self.ctrl,
            self.origin,
            self.width,
            self.v_intr,
            self.v_current,
            self.v_sync,
            self.h_sync,
            self.h_video,
            self.v_video,
            self.x_scale,
            self.y_scale,
            self.phase,
            self.fields,
            self.mi_mask,
            self.mi_interrupt,
        ]
    }

    #[inline(never)]
    pub(crate) fn from_bytes(b: &[u8]) -> ViState {
        let mut w = [0u32; 15];
        for (dst, c) in w.iter_mut().zip(b.chunks_exact(4)) {
            *dst = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        ViState {
            ctrl: w[0],
            origin: w[1],
            width: w[2],
            v_intr: w[3],
            v_current: w[4],
            v_sync: w[5],
            h_sync: w[6],
            h_video: w[7],
            v_video: w[8],
            x_scale: w[9],
            y_scale: w[10],
            phase: w[11],
            fields: w[12],
            mi_mask: w[13],
            mi_interrupt: w[14],
        }
    }

    /// State a checkpoint may carry: every register value a store would have
    /// accepted, and a beam position this clock can reach.
    pub(crate) fn valid(&self, serial: bool, cartridge: bool) -> bool {
        let regs = [
            (VI_CTRL, self.ctrl),
            (VI_ORIGIN, self.origin),
            (VI_WIDTH, self.width),
            (VI_V_INTR, self.v_intr),
            (VI_V_SYNC, self.v_sync),
            (VI_H_SYNC, self.h_sync),
            (VI_H_VIDEO, self.h_video),
            (VI_V_VIDEO, self.v_video),
            (VI_X_SCALE, self.x_scale),
            (VI_Y_SCALE, self.y_scale),
        ];
        regs.iter().all(|&(a, v)| {
            if cartridge {
                flexible_mask(a) & v == v
            } else {
                accepts(a, v)
            }
        }) && self.v_current % 2 == 0
            && self.v_current <= if self.v_sync == 0 { 0x3FE } else { self.v_sync }
            && self.phase < self.line_steps()
            && self.mi_mask & !0x3F == 0
            && self.mi_interrupt
                & !(MI_VI
                    | if serial { crate::si::MI_SI } else { 0 }
                    | if cartridge {
                        crate::cartridge::MI_PI
                            | crate::rdp::MI_DP
                            | crate::rsp::MI_SP
                            | crate::ai::MI_AI
                    } else {
                        0
                    })
                == 0
    }
}

/// Whether a store of `v` to modeled register `addr` is within the subset.
fn accepts(addr: u32, v: u32) -> bool {
    match addr {
        VI_CTRL => {
            let kind = v & CTRL_TYPE;
            v & !(CTRL_TYPE | CTRL_AA_MODE) == 0
                && kind != 1
                && (kind == TYPE_BLANK || v & CTRL_AA_MODE == AA_REPLICATE)
        }
        VI_ORIGIN => v & !0xFF_FFFF == 0,
        VI_WIDTH | VI_H_SYNC | VI_X_SCALE | VI_Y_SCALE => v & !0xFFF == 0,
        VI_V_INTR => v & !0x3FF == 0,
        // Odd: a whole number of lines (progressive). Even values are interlaced.
        VI_V_SYNC => v & !0x3FF == 0 && (v == 0 || v % 2 == 1),
        VI_H_VIDEO | VI_V_VIDEO => v & !0x03FF_03FF == 0,
        _ => false,
    }
}

/// Bits a flexible-mode register keeps (0 for registers it does not store).
fn flexible_mask(addr: u32) -> u32 {
    match addr {
        VI_CTRL => FLEX_CTRL,
        VI_ORIGIN => 0x00FF_FFFF,
        VI_WIDTH => 0x0FFF,
        VI_V_INTR | VI_V_SYNC => 0x03FF,
        VI_H_SYNC => FLEX_H_SYNC,
        VI_H_VIDEO | VI_V_VIDEO => FLEX_SPAN,
        VI_X_SCALE | VI_Y_SCALE => FLEX_SCALE,
        _ => 0,
    }
}

impl Video {
    pub(crate) fn picture(&self) -> Option<Picture<'_>> {
        self.size.map(|(width, height)| Picture {
            width,
            height,
            rgba: &self.picture[..(width * height * 4) as usize],
        })
    }

    pub(crate) fn clear_output(&mut self) {
        self.size = None;
        self.unsupported = None;
    }

    pub(crate) fn scan_now(&mut self, ram: &[u8]) {
        if self.flexible {
            self.scan_flexible(ram);
        }
    }

    pub(crate) fn meta(&self, field: u32) -> u32 {
        let s = &self.state;
        match field {
            0 => s.origin,
            1 => s.width,
            2 => s.ctrl,
            3 => s.h_video,
            4 => s.v_video,
            5 => s.x_scale,
            6 => s.y_scale,
            _ => 0,
        }
    }

    /// A word load from `addr` (physical, inside the device range), or why not.
    /// Side-effect free. `host` allows host-side readback of every modeled register.
    pub(crate) fn read(&self, addr: u32, size: u32, host: bool) -> Result<u32, Unsupported> {
        let s = &self.state;
        if self.flexible && size == 4 {
            // Every VI register reads back; the unmodeled burst and leap
            // registers read 0. MI_MODE belongs to the cartridge.
            match addr {
                MI_VERSION => return Ok(MI_VERSION_VALUE),
                VI_BURST | VI_H_SYNC_LEAP | VI_V_BURST => return Ok(0),
                _ => {}
            }
        }
        let host = host || self.flexible;
        let v = match (addr, size) {
            (MI_INTERRUPT, 4) => s.mi_interrupt,
            (MI_MASK, 4) => s.mi_mask,
            // In interlaced flexible mode (even non-zero V_SYNC and VI_CTRL.SERRATE),
            // bit 0 reports the alternating field parity (`osViGetCurrentField()`),
            // derived from `s.fields & 1` without changing V14 checkpoint layout.
            // @ref LLP 0004#d10
            (VI_V_CURRENT, 4) => {
                if self.flexible
                    && s.v_sync != 0
                    && (s.v_sync & 1) == 0
                    && (s.ctrl & CTRL_SERRATE) != 0
                {
                    (s.v_current & !1) | (s.fields & 1)
                } else {
                    s.v_current
                }
            }
            (a, 4) if host => match a {
                VI_CTRL => s.ctrl,
                VI_ORIGIN => s.origin,
                VI_WIDTH => s.width,
                VI_V_INTR => s.v_intr,
                VI_V_SYNC => s.v_sync,
                VI_H_SYNC => s.h_sync,
                VI_H_VIDEO => s.h_video,
                VI_V_VIDEO => s.v_video,
                VI_X_SCALE => s.x_scale,
                VI_Y_SCALE => s.y_scale,
                _ => return Err(Unsupported::Read { addr }),
            },
            _ => return Err(Unsupported::Read { addr }),
        };
        Ok(v)
    }

    /// Whether `addr` is in the MI or VI register blocks this machine decodes.
    pub(crate) fn decodes(addr: u32) -> bool {
        (MI_BASE..MI_BASE + 0x10).contains(&addr) || (VI_BASE..VI_END).contains(&addr)
    }

    /// Check a store without applying it, so a refused store changes nothing.
    pub(crate) fn check_write(&self, addr: u32, size: u32, v: u32) -> Result<(), Unsupported> {
        if size != 4 {
            return Err(Unsupported::Write { addr });
        }
        if self.flexible {
            let ok = match addr {
                MI_MASK => (0..6).all(|n| v >> (2 * n) & 3 != 3),
                // Read-only or cartridge-owned: the store is dropped.
                MI_MODE | MI_VERSION | MI_INTERRUPT => true,
                VI_BASE..VI_END => true,
                _ => return Err(Unsupported::Write { addr }),
            };
            return if ok {
                Ok(())
            } else {
                Err(Unsupported::Value { addr, value: v })
            };
        }
        let ok = match addr {
            // Clear/set pairs for six sources; setting and clearing one at once is undefined.
            MI_MASK => v & !0xFFF == 0 && (0..6).all(|n| v >> (2 * n) & 3 != 3),
            VI_V_CURRENT => true,
            VI_CTRL | VI_ORIGIN | VI_WIDTH | VI_V_INTR | VI_V_SYNC | VI_H_SYNC | VI_H_VIDEO
            | VI_V_VIDEO | VI_X_SCALE | VI_Y_SCALE => accepts(addr, v),
            _ => return Err(Unsupported::Write { addr }),
        };
        if ok {
            Ok(())
        } else {
            Err(Unsupported::Value { addr, value: v })
        }
    }

    /// Apply a store `check_write` accepted.
    pub(crate) fn write(&mut self, addr: u32, v: u32) {
        let v = if self.flexible {
            match addr {
                MI_MODE | MI_VERSION | MI_INTERRUPT | VI_BURST | VI_H_SYNC_LEAP | VI_V_BURST => {
                    return
                }
                MI_MASK => v & 0xFFF,
                VI_V_CURRENT => v,
                a => v & flexible_mask(a),
            }
        } else {
            v
        };
        let s = &mut self.state;
        match addr {
            MI_MASK => {
                for n in 0..6 {
                    match v >> (2 * n) & 3 {
                        1 => s.mi_mask &= !(1 << n),
                        2 => s.mi_mask |= 1 << n,
                        _ => {}
                    }
                }
            }
            // Any write acknowledges the VI interrupt; the beam keeps its place.
            VI_V_CURRENT => s.mi_interrupt &= !MI_VI,
            VI_CTRL => s.ctrl = v,
            VI_ORIGIN => s.origin = v,
            VI_WIDTH => s.width = v,
            VI_V_INTR => s.v_intr = v,
            VI_V_SYNC => {
                s.v_sync = v;
                if v != 0 && s.v_current > v {
                    s.v_current = 0;
                }
            }
            VI_H_SYNC => {
                s.h_sync = v;
                if s.phase >= s.line_steps() {
                    s.phase = 0;
                }
            }
            VI_H_VIDEO => s.h_video = v,
            VI_V_VIDEO => s.v_video = v,
            VI_X_SCALE => s.x_scale = v,
            VI_Y_SCALE => s.y_scale = v,
            _ => unreachable!("checked by check_write()"),
        }
    }

    /// One executed instruction. The VI runs while V_SYNC is nonzero: every
    /// `line_steps()` steps the beam moves down one line (two half-lines),
    /// wrapping after `V_SYNC + 1` half-lines. Reaching `V_INTR` raises the VI
    /// interrupt; reaching the end of `V_VIDEO` scans the picture out of `ram`.
    ///
    /// Only the step that ends a line can change anything but `phase`, so
    /// the common step is a compare and an add, inlined into the
    /// interpreter; the line boundary is out of line.
    #[inline(always)]
    pub(crate) fn tick(
        &mut self,
        ram: &[u8],
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
    ) -> Result<Tick, Unsupported> {
        let s = &mut self.state;
        if s.v_sync == 0 {
            return Ok(Tick::Idle);
        }
        // phase < line_steps() always holds (writes and restores keep it), so
        // this step ends the line exactly when phase + 1 == line_steps().
        if s.phase < s.h_sync & 0xFFF {
            s.phase += 1;
            return Ok(Tick::Idle);
        }
        self.next_line(ram, profile, profiling)
    }

    /// The step that ends a line: move the beam, raise the VI flag at
    /// `V_INTR`, scan out at the end of the window.
    #[inline(never)]
    fn next_line(
        &mut self,
        ram: &[u8],
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
    ) -> Result<Tick, Unsupported> {
        if self.flexible {
            return Ok(self.next_line_flexible(ram, profile, profiling));
        }
        let s = &mut self.state;
        s.phase = 0;
        let next = s.v_current + 2;
        s.v_current = if next > s.v_sync { 0 } else { next };
        let line = s.v_current;
        if line == s.v_intr {
            s.mi_interrupt |= MI_VI;
        }
        let (_, v_end) = span(s.v_video);
        if line == 0 && v_end > s.v_sync {
            // The window ends past the field: no scanout could ever happen.
            return Err(Unsupported::Scanout { addr: VI_V_VIDEO });
        }
        if line != v_end || v_end == 0 {
            return Ok(Tick::Line);
        }
        let t0 = profiling.then(crate::profile::Stamp::now);
        self.scan(ram)?;
        if let Some(t) = t0 {
            profile.vi_ns += t.elapsed_ns();
        }
        profile.vi_scans += 1;
        self.state.fields = self.state.fields.wrapping_add(1);
        Ok(Tick::Frame)
    }

    /// Half-lines at which the VI interrupt and the frame boundary fall,
    /// `None` when they never do. This is the rule [`Video::tick`] follows,
    /// for callers that skip lines in bulk (idle folding). Without
    /// [`Video::flexible`], `Some(0)` for the frame can also mean the halt at
    /// the wrap when the window ends past the field.
    pub(crate) fn event_lines(&self) -> (Option<u32>, Option<u32>) {
        let s = &self.state;
        let v_end = s.v_video & 0x3FF;
        if !self.flexible {
            let intr = (s.v_intr % 2 == 0 && s.v_intr <= s.v_sync).then_some(s.v_intr);
            let frame = if v_end > s.v_sync {
                Some(0)
            } else {
                (v_end != 0 && v_end % 2 == 0).then_some(v_end)
            };
            return (intr, frame);
        }
        // The beam visits even half-lines 0..=V_SYNC. An odd V_INTR matches
        // only in the other field of an interlaced (even V_SYNC) picture,
        // which this beam folds onto the even line below it.
        let intr = if s.v_intr % 2 == 0 || s.v_sync % 2 == 0 {
            Some(s.v_intr & !1)
        } else {
            None
        }
        .filter(|&l| l <= s.v_sync);
        let end = v_end & !1;
        let frame = if end == 0 || end > s.v_sync { 0 } else { end };
        (intr, Some(frame))
    }

    /// True if the very next `Video::tick` will scan out a frame (or hit a scanout fault).
    #[inline(always)]
    pub(crate) fn will_scanout_on_next_tick(&self) -> bool {
        let s = &self.state;
        if s.v_sync == 0 || s.phase < (s.h_sync & 0xFFF) {
            return false;
        }
        let next = s.v_current + 2;
        let line = if next > s.v_sync { 0 } else { next };
        if self.flexible {
            let (_, frame) = self.event_lines();
            frame == Some(line)
        } else {
            let (_, v_end) = span(s.v_video);
            (line == v_end && v_end != 0) || (line == 0 && v_end > s.v_sync)
        }
    }

    /// Strict step count until the next VI line boundary that raises `MI_VI`,
    /// scans out a frame, or halts (or until the next line if `v_current` is
    /// odd/out-of-range). `None` when `v_sync == 0` or no event line exists.
    #[inline]
    pub(crate) fn steps_to_next_event(&self) -> Option<u64> {
        let s = &self.state;
        if s.v_sync == 0 {
            return None;
        }
        let line_steps = s.line_steps();
        if (s.v_current & 1) != 0 || s.v_current > s.v_sync || s.phase >= line_steps {
            return Some(u64::from((s.h_sync & 0xFFF).saturating_sub(s.phase)) + 1);
        }
        let total_lines = (s.v_sync >> 1) + 1;
        let cur_idx = s.v_current >> 1;
        let lines_to = |tgt: u32| -> u32 {
            let tgt_idx = tgt >> 1;
            if tgt_idx > cur_idx {
                tgt_idx - cur_idx
            } else {
                total_lines - cur_idx + tgt_idx
            }
        };
        let (intr, frame) = self.event_lines();
        let min_lines = match (intr, frame) {
            (Some(a), Some(b)) => Some(lines_to(a).min(lines_to(b))),
            (Some(a), None) => Some(lines_to(a)),
            (None, Some(b)) => Some(lines_to(b)),
            (None, None) => None,
        }?;
        Some(u64::from((line_steps - s.phase) + (min_lines - 1) * line_steps))
    }

    /// Advance VI phase and `v_current` across `steps` steps already proven to
    /// encounter no interrupt, scanout, or halt (`steps < steps_to_next_event()`).
    #[inline]
    pub(crate) fn advance_lines(&mut self, steps: u64) {
        let s = &mut self.state;
        if s.v_sync == 0 {
            return;
        }
        let line_steps = s.line_steps();
        if steps < u64::from(line_steps) {
            let tp = s.phase + steps as u32;
            if tp < line_steps {
                s.phase = tp;
                return;
            }
            s.phase = tp - line_steps;
            let next = s.v_current + 2;
            s.v_current = if next > s.v_sync { 0 } else { next };
            return;
        }
        let line_steps_u64 = u64::from(line_steps);
        let total_phase = u64::from(s.phase) + steps;
        let total_lines = u64::from((s.v_sync >> 1) + 1);
        let lines_crossed = total_phase / line_steps_u64;
        s.phase = (total_phase % line_steps_u64) as u32;
        let new_idx = ((u64::from(s.v_current >> 1)) + (lines_crossed % total_lines)) % total_lines;
        s.v_current = (new_idx << 1) as u32;
    }

    /// Flexible-mode line boundary: never halts. A window that ends at 0 or
    /// past the field still ends a (black) frame at the wrap.
    fn next_line_flexible(
        &mut self,
        ram: &[u8],
        profile: &mut crate::profile::FrameProfile,
        profiling: bool,
    ) -> Tick {
        let s = &mut self.state;
        s.phase = 0;
        let next = s.v_current + 2;
        s.v_current = if next > s.v_sync { 0 } else { next };
        let line = s.v_current;
        let (intr, frame) = self.event_lines();
        if intr == Some(line) {
            self.state.mi_interrupt |= MI_VI;
        }
        if frame != Some(line) {
            return Tick::Line;
        }
        if !self.skip_scanout {
            let t0 = profiling.then(crate::profile::Stamp::now);
            self.scan_flexible(ram);
            if let Some(t) = t0 {
                profile.vi_ns += t.elapsed_ns();
            }
            profile.vi_scans += 1;
        }
        self.state.fields = self.state.fields.wrapping_add(1);
        Tick::Frame
    }

    /// Flexible-mode scanout: nearest-pixel with the scale registers'
    /// subpixel start, alpha ignored. Pixels past RAM are black; a window
    /// that cannot be shown is a black picture.
    fn scan_flexible(&mut self, ram: &[u8]) {
        let s = &self.state;
        let (h_start, h_end) = span(s.h_video);
        let (v_start, v_end) = span(s.v_video);
        let window = h_start < h_end && v_start < v_end;
        let (w, h) = if window {
            (
                (h_end - h_start).clamp(1, MAX_WIDTH),
                ((v_end - v_start) / 2).clamp(1, MAX_HEIGHT),
            )
        } else {
            BLANK_SIZE
        };
        let kind = s.ctrl & CTRL_TYPE;
        let (x_step, y_step) = (s.x_scale & 0xFFF, s.y_scale & 0xFFF);
        let (x_start, y_start) = (s.x_scale >> 16 & 0xFFF, s.y_scale >> 16 & 0xFFF);
        let len = (w * h * 4) as usize;
        if self.picture.len() < len {
            self.picture.resize(len, 0);
        }
        self.size = Some((w, h));
        let out = &mut self.picture[..len];
        if kind == TYPE_BLANK
            || kind == 1
            || !window
            || s.width == 0
            || x_step == 0
            || y_step == 0
            || s.origin as usize >= ram.len()
        {
            fill_black(out);
            return;
        }
        let bpp: u64 = if kind == TYPE_RGBA8888 { 4 } else { 2 };
        let (origin, stride) = (s.origin as u64, s.width as u64);
        let last_x = (x_start as u64 + (w as u64 - 1) * x_step as u64) >> 10;
        let last_y = (y_start as u64 + (h as u64 - 1) * y_step as u64) >> 10;
        let last = origin + (last_y * stride + last_x) * bpp;
        if last + bpp <= ram.len() as u64 {
            scan_in_bounds(
                kind,
                ram,
                origin as usize,
                stride as usize,
                w as usize,
                h as usize,
                x_start,
                x_step,
                y_start,
                y_step,
                out,
            );
            return;
        }
        for oy in 0..h as u64 {
            let sy = (y_start as u64 + oy * y_step as u64) >> 10;
            let row = origin + sy * stride * bpp;
            for ox in 0..w as u64 {
                let sx = (x_start as u64 + ox * x_step as u64) >> 10;
                let at = row + sx * bpp;
                let px = if at + bpp > ram.len() as u64 {
                    [0, 0, 0, 255]
                } else {
                    pixel(ram, at as usize, bpp)
                };
                let o = ((oy * w as u64 + ox) * 4) as usize;
                out[o..o + 4].copy_from_slice(&px);
            }
        }
    }

    /// Fetch the whole active window at once, nearest-pixel, alpha ignored.
    fn scan(&mut self, ram: &[u8]) -> Result<(), Unsupported> {
        let s = &self.state;
        let (h_start, h_end) = span(s.h_video);
        let (v_start, v_end) = span(s.v_video);
        if h_start >= h_end || h_end - h_start > MAX_WIDTH {
            return Err(Unsupported::Scanout { addr: VI_H_VIDEO });
        }
        if v_start >= v_end
            || v_start % 2 != 0
            || v_end % 2 != 0
            || (v_end - v_start) / 2 > MAX_HEIGHT
        {
            return Err(Unsupported::Scanout { addr: VI_V_VIDEO });
        }
        let (w, h) = (h_end - h_start, (v_end - v_start) / 2);
        let kind = s.ctrl & CTRL_TYPE;
        let len = (w * h * 4) as usize;
        if self.picture.len() < len {
            self.picture.resize(len, 0);
        }
        let out = &mut self.picture[..len];
        if kind == TYPE_BLANK {
            fill_black(out);
            self.size = Some((w, h));
            return Ok(());
        }
        if s.x_scale == 0 || s.y_scale == 0 {
            let addr = if s.x_scale == 0 {
                VI_X_SCALE
            } else {
                VI_Y_SCALE
            };
            return Err(Unsupported::Scanout { addr });
        }
        let bpp: u64 = if kind == TYPE_RGBA8888 { 4 } else { 2 };
        // The last pixel fetched has the largest address; check it once.
        let last_x = ((w as u64 - 1) * s.x_scale as u64) >> 10;
        let last_y = ((h as u64 - 1) * s.y_scale as u64) >> 10;
        let last = s.origin as u64 + (last_y * s.width as u64 + last_x) * bpp;
        if s.origin as u64 % bpp != 0 || last + bpp > ram.len() as u64 {
            return Err(Unsupported::Scanout {
                addr: last.min(u32::MAX as u64) as u32,
            });
        }
        scan_in_bounds(
            kind,
            ram,
            s.origin as usize,
            s.width as usize,
            w as usize,
            h as usize,
            0,
            s.x_scale,
            0,
            s.y_scale,
            out,
        );
        self.size = Some((w, h));
        Ok(())
    }
}

/// Dispatch all in-bounds RGBA5551/RGBA8888 scanout paths from one place so `scan` and
/// `scan_flexible` share the exact same compiled kernels.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_in_bounds(
    kind: u32,
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    x_start: u32,
    x_step: u32,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    // 1x-horizontal covers both progressive 1:1 (`y_scale = 0x400`) and interlaced hi-res
    // fields (`SERRATE = 0x40`, `w = 640`, `x_scale = 0x400`, `y_scale = 0x0200_0800` / `0x800`).
    let is_x1 = x_start == 0 && x_step == 0x400;
    let is_x2 = x_start == 0 && x_step == 0x200;
    if kind == TYPE_RGBA5551 {
        if is_x1 {
            scan_rgba5551_x1(ram, origin, stride, w, h, y_start, y_step, out);
        } else if is_x2 {
            scan_rgba5551_x2(ram, origin, stride, w, h, y_start, y_step, out);
        } else {
            scan_rgba5551_scaled(ram, origin, stride, w, h, x_start, x_step, y_start, y_step, out);
        }
    } else if is_x1 {
        scan_rgba8888_x1(ram, origin, stride, w, h, y_start, y_step, out);
    } else if is_x2 {
        scan_rgba8888_x2(ram, origin, stride, w, h, y_start, y_step, out);
    } else {
        scan_rgba8888_scaled(ram, origin, stride, w, h, x_start, x_step, y_start, y_step, out);
    }
}

/// Fill an RGBA8888 buffer with opaque black `[0, 0, 0, 255]`.
#[inline(never)]
fn fill_black(out: &mut [u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let black = u32x4_splat(0xFF00_0000);
        let (chunks, rem) = out.as_chunks_mut::<16>();
        for c in chunks {
            // SAFETY: `c` is 16 writable bytes; Wasm `v128.store` accepts any alignment.
            unsafe { v128_store(c.as_mut_ptr().cast(), black) };
        }
        for p in rem.chunks_exact_mut(4) {
            p.copy_from_slice(&[0, 0, 0, 255]);
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for p in out.chunks_exact_mut(4) {
            p.copy_from_slice(&[0, 0, 0, 255]);
        }
    }
}

/// One framebuffer pixel as RGBA8888 with alpha 255: RGBA5551 when `bpp` is 2.
#[inline(always)]
fn pixel(ram: &[u8], at: usize, bpp: u64) -> [u8; 4] {
    if bpp == 2 {
        let v = u16::from_be_bytes([ram[at], ram[at + 1]]);
        let five = |c: u16| {
            let c = (c & 31) as u8;
            c << 3 | c >> 2
        };
        [five(v >> 11), five(v >> 6), five(v >> 1), 255]
    } else {
        [ram[at], ram[at + 1], ram[at + 2], 255]
    }
}

/// Unpack 8 big-endian RGBA5551 pixels (`v_raw`) into `(rg, ba)` `u16x8` vectors
/// (`rg` lanes = `r8 | (g8 << 8)`, `ba` lanes = `b8 | 0xFF00`).
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
fn unpack_rgba5551_8_simd(v_raw: std::arch::wasm32::v128) -> (std::arch::wasm32::v128, std::arch::wasm32::v128) {
    use std::arch::wasm32::*;
    let v = i8x16_shuffle::<1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14>(v_raw, v_raw);
    let m_f8 = u16x8_splat(0x00F8);
    let r_hi = v128_and(v_raw, m_f8);
    let g_hi = v128_and(u16x8_shl(v, 5), u16x8_splat(0xF800));
    let rg_hi = v128_or(r_hi, g_hi);
    let rg = v128_or(rg_hi, u8x16_shr(rg_hi, 5));
    let b_hi = v128_and(u16x8_shl(v, 2), m_f8);
    let ba = v128_or(v128_or(b_hi, u16x8_shr(b_hi, 5)), u16x8_splat(0xFF00));
    (rg, ba)
}

/// Convert two big-endian RGBA5551 pixels packed little-endian (`[hi0, lo0, hi1, lo1]`)
/// into two little-endian RGBA8888 pixels (alpha = 255) without byte-swapping.
#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
#[inline(always)]
fn rgba5551_pair(w: u32) -> u64 {
    let w = w as u64;
    // Pixel 0 sits in bits 0..16, pixel 1 in bits 32..48; bits 16..32 are never read.
    let pair = w | (w << 16);
    let rgb5 = (pair & 0x0000_00F8_0000_00F8)
        | ((pair << 13) & 0x0000_E000_0000_E000)
        | ((pair >> 3) & 0x0000_1800_0000_1800)
        | ((pair << 10) & 0x00F8_0000_00F8_0000);
    rgb5 | ((rgb5 >> 5) & 0x0007_0707_0007_0707) | 0xFF00_0000_FF00_0000
}

/// Convert a contiguous span of big-endian RGBA5551 pixels to RGBA8888 (alpha = 255).
#[inline(never)]
fn convert_rgba5551_span(src: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let (src32, src_rem32) = src.as_chunks::<32>();
        let (dst64, dst_rem64) = dst.as_chunks_mut::<64>();
        for (s, d) in src32.iter().zip(dst64.iter_mut()) {
            // SAFETY: `s` is 32 readable bytes and `d` is 64 writable bytes; Wasm SIMD allows unaligned access.
            unsafe {
                let sp = s.as_ptr();
                let dp = d.as_mut_ptr();
                let (rg0, ba0) = unpack_rgba5551_8_simd(v128_load(sp.cast()));
                let (rg1, ba1) = unpack_rgba5551_8_simd(v128_load(sp.add(16).cast()));
                v128_store(dp.cast(), i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg0, ba0));
                v128_store(dp.add(16).cast(), i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg0, ba0));
                v128_store(dp.add(32).cast(), i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg1, ba1));
                v128_store(dp.add(48).cast(), i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg1, ba1));
            }
        }
        let (src16, src_rest) = src_rem32.as_chunks::<16>();
        let (dst32, dst_rest) = dst_rem64.as_chunks_mut::<32>();
        for (s, d) in src16.iter().zip(dst32.iter_mut()) {
            // SAFETY: `s` is 16 readable bytes and `d` is 32 writable bytes.
            unsafe {
                let (rg, ba) = unpack_rgba5551_8_simd(v128_load(s.as_ptr().cast()));
                let dp = d.as_mut_ptr();
                v128_store(dp.cast(), i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg, ba));
                v128_store(dp.add(16).cast(), i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg, ba));
            }
        }
        let (src_tail, _) = src_rest.as_chunks::<2>();
        let (dst_tail, _) = dst_rest.as_chunks_mut::<4>();
        for (s, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = rgba5551_one(*s).to_le_bytes();
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (src_quads, src_rem) = src.as_chunks::<8>();
        let (dst_quads, dst_rem) = dst.as_chunks_mut::<16>();
        for (s, d) in src_quads.iter().zip(dst_quads.iter_mut()) {
            let q = u64::from_le_bytes(*s);
            let lo = rgba5551_pair(q as u32) as u128;
            let hi = rgba5551_pair((q >> 32) as u32) as u128;
            *d = (lo | (hi << 64)).to_le_bytes();
        }
        let (src_tail, _) = src_rem.as_chunks::<2>();
        let (dst_tail, _) = dst_rem.as_chunks_mut::<4>();
        for (s, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = rgba5551_one(*s).to_le_bytes();
        }
    }
}

/// Convert a contiguous span of RGBA8888 pixels forcing alpha = 255.
#[inline(never)]
fn convert_rgba8888_span(src: &[u8], dst: &mut [u8]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use std::arch::wasm32::*;
        let alpha_ff = u32x4_splat(0xFF00_0000);
        let (src32, src_rem32) = src.as_chunks::<32>();
        let (dst32, dst_rem32) = dst.as_chunks_mut::<32>();
        for (s, d) in src32.iter().zip(dst32.iter_mut()) {
            // SAFETY: `s` and `d` are 32 contiguous bytes; Wasm SIMD allows unaligned loads/stores.
            unsafe {
                let sp = s.as_ptr();
                let dp = d.as_mut_ptr();
                let v0 = v128_or(v128_load(sp.cast()), alpha_ff);
                let v1 = v128_or(v128_load(sp.add(16).cast()), alpha_ff);
                v128_store(dp.cast(), v0);
                v128_store(dp.add(16).cast(), v1);
            }
        }
        let (src16, src_tail) = src_rem32.as_chunks::<16>();
        let (dst16, dst_tail) = dst_rem32.as_chunks_mut::<16>();
        for (s, d) in src16.iter().zip(dst16.iter_mut()) {
            unsafe { v128_store(d.as_mut_ptr().cast(), v128_or(v128_load(s.as_ptr().cast()), alpha_ff)) };
        }
        let (src4, _) = src_tail.as_chunks::<4>();
        let (dst4, _) = dst_tail.as_chunks_mut::<4>();
        for (s, d) in src4.iter().zip(dst4.iter_mut()) {
            *d = [s[0], s[1], s[2], 255];
        }
        return;
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (src8, src_rem) = src.as_chunks::<8>();
        let (dst8, dst_rem) = dst.as_chunks_mut::<8>();
        for (s, d) in src8.iter().zip(dst8.iter_mut()) {
            *d = (u64::from_le_bytes(*s) | 0xFF00_0000_FF00_0000).to_le_bytes();
        }
        let (src4, _) = src_rem.as_chunks::<4>();
        let (dst4, _) = dst_rem.as_chunks_mut::<4>();
        for (s, d) in src4.iter().zip(dst4.iter_mut()) {
            *d = [s[0], s[1], s[2], 255];
        }
    }
}

/// Convert one big-endian RGBA5551 pixel `[hi, lo]` into a little-endian RGBA8888 word (alpha = 255).
#[inline(always)]
fn rgba5551_one(s: [u8; 2]) -> u32 {
    let v = u16::from_be_bytes(s) as u32;
    let rgb5 = ((v >> 8) & 0x0000_00F8) | ((v << 5) & 0x0000_F800) | ((v << 18) & 0x00F8_0000);
    rgb5 | ((rgb5 >> 5) & 0x0007_0707) | 0xFF00_0000
}

/// Fast 2x-horizontal RGBA5551 scanout (`X_SCALE = 0x200`, any `Y_SCALE` including progressive
/// `0x400` and interlaced `0x0200_0800`). Bounds checked by caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_rgba5551_x2(
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    let row_out = w * 4;
    let stride_bytes = stride * 2;
    let pairs = w / 2;
    let has_odd = w & 1 != 0;
    let mut y_acc = y_start as usize;
    let mut prev_sy = usize::MAX;
    for oy in 0..h {
        let sy = y_acc >> 10;
        let dst_off = oy * row_out;
        if sy == prev_sy && oy > 0 {
            let prev_off = (oy - 1) * row_out;
            out.copy_within(prev_off..prev_off + row_out, dst_off);
            y_acc += y_step as usize;
            continue;
        }
        prev_sy = sy;
        let dst_row = &mut out[dst_off..dst_off + row_out];
        let row = origin + sy * stride_bytes;
        let src = &ram[row..row + (pairs + usize::from(has_odd)) * 2];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let (src16, src_rem) = src[..pairs * 2].as_chunks::<16>();
            let (dst64, dst_rem) = dst_row[..pairs * 8].as_chunks_mut::<64>();
            for (s, d) in src16.iter().zip(dst64.iter_mut()) {
                // SAFETY: `s` is 16 readable bytes and `d` is 64 writable bytes.
                unsafe {
                    let (rg, ba) = unpack_rgba5551_8_simd(v128_load(s.as_ptr().cast()));
                    let p0 = i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(rg, ba);
                    let p1 = i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(rg, ba);
                    let dp = d.as_mut_ptr();
                    v128_store(dp.cast(), i32x4_shuffle::<0, 0, 1, 1>(p0, p0));
                    v128_store(dp.add(16).cast(), i32x4_shuffle::<2, 2, 3, 3>(p0, p0));
                    v128_store(dp.add(32).cast(), i32x4_shuffle::<0, 0, 1, 1>(p1, p1));
                    v128_store(dp.add(48).cast(), i32x4_shuffle::<2, 2, 3, 3>(p1, p1));
                }
            }
            for (s, d) in src_rem.chunks_exact(2).zip(dst_rem.chunks_exact_mut(8)) {
                let px = rgba5551_one([s[0], s[1]]) as u64;
                d.copy_from_slice(&(px | (px << 32)).to_le_bytes());
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            let (src_quads, src_rem) = src[..pairs * 2].as_chunks::<4>();
            let (dst_quads, dst_rem) = dst_row[..pairs * 8].as_chunks_mut::<16>();
            for (s, d) in src_quads.iter().zip(dst_quads.iter_mut()) {
                let p = rgba5551_pair(u32::from_le_bytes(*s));
                let p0 = p as u32 as u128;
                let p1 = (p >> 32) as u32 as u128;
                *d = (p0 | (p0 << 32) | (p1 << 64) | (p1 << 96)).to_le_bytes();
            }
            for (s, d) in src_rem.chunks_exact(2).zip(dst_rem.chunks_exact_mut(8)) {
                let px = rgba5551_one([s[0], s[1]]) as u64;
                d.copy_from_slice(&(px | (px << 32)).to_le_bytes());
            }
        }
        if has_odd {
            let off = pairs * 2;
            let px = rgba5551_one([src[off], src[off + 1]]);
            dst_row[pairs * 8..pairs * 8 + 4].copy_from_slice(&px.to_le_bytes());
        }
        y_acc += y_step as usize;
    }
}

/// Fast in-bounds scaled RGBA5551 scanout (covers 585x213, 640x218, and arbitrary VI scales).
/// Bounds checked by caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_rgba5551_scaled(
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    x_start: u32,
    x_step: u32,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    let row_out = w * 4;
    let stride_bytes = stride * 2;
    let max_sx = ((x_start as usize + (w - 1) * x_step as usize) >> 10) + 1;
    let mut y_acc = y_start as usize;
    if max_sx <= 1024 {
        let mut row_rgba_uninit = core::mem::MaybeUninit::<[u32; 1024]>::uninit();
        let row_ptr = row_rgba_uninit.as_mut_ptr().cast::<u32>();
        let mut prev_sy = usize::MAX;
        let x_step = x_step as usize;
        for oy in 0..h {
            let sy = y_acc >> 10;
            let dst_off = oy * row_out;
            if sy == prev_sy && oy > 0 {
                let prev_off = (oy - 1) * row_out;
                out.copy_within(prev_off..prev_off + row_out, dst_off);
                y_acc += y_step as usize;
                continue;
            }
            prev_sy = sy;
            let row = origin + sy * stride_bytes;
            let src_row = &ram[row..row + max_sx * 2];
            #[cfg(target_endian = "little")]
            {
                // SAFETY: `row_rgba_uninit` holds 1024 `u32`s and `max_sx <= 1024`; `convert_rgba5551_span`
                // initializes all `max_sx * 4` bytes before any gather reads `0..max_sx`.
                let dst_bytes = unsafe {
                    core::slice::from_raw_parts_mut(row_ptr.cast::<u8>(), max_sx * 4)
                };
                convert_rgba5551_span(src_row, dst_bytes);
            }
            #[cfg(not(target_endian = "little"))]
            {
                let (src4, src_rem) = src_row.as_chunks::<4>();
                let pairs = src4.len();
                unsafe {
                    for (p, &chunk) in src4.iter().enumerate() {
                        let pair = rgba5551_pair(u32::from_le_bytes(chunk));
                        row_ptr.add(p * 2).write(pair as u32);
                        row_ptr.add(p * 2 + 1).write((pair >> 32) as u32);
                    }
                    if src_rem.len() >= 2 {
                        row_ptr.add(pairs * 2).write(rgba5551_one([src_rem[0], src_rem[1]]));
                    }
                }
            }
            let dst_row = &mut out[dst_off..dst_off + row_out];
            let mut x_acc = x_start as usize;
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                use std::arch::wasm32::*;
                let (dst32, dst_rem32) = dst_row.as_chunks_mut::<32>();
                for oct in dst32 {
                    // SAFETY: for all `ox < w`, `(x_acc >> 10) < max_sx <= 1024`, all initialized above.
                    unsafe {
                        let v0 = v128_load32_zero(row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v0 = v128_load32_lane::<1>(v0, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v0 = v128_load32_lane::<2>(v0, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v0 = v128_load32_lane::<3>(v0, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v1 = v128_load32_zero(row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v1 = v128_load32_lane::<1>(v1, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v1 = v128_load32_lane::<2>(v1, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v1 = v128_load32_lane::<3>(v1, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let dp = oct.as_mut_ptr();
                        v128_store(dp.cast(), v0);
                        v128_store(dp.add(16).cast(), v1);
                    }
                }
                let (dst16, dst_tail) = dst_rem32.as_chunks_mut::<16>();
                for quad in dst16 {
                    unsafe {
                        let v0 = v128_load32_zero(row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v0 = v128_load32_lane::<1>(v0, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v0 = v128_load32_lane::<2>(v0, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        let v0 = v128_load32_lane::<3>(v0, row_ptr.add(x_acc >> 10));
                        x_acc += x_step;
                        v128_store(quad.as_mut_ptr().cast(), v0);
                    }
                }
                for d in dst_tail.chunks_exact_mut(4) {
                    let px = unsafe { *row_ptr.add(x_acc >> 10) };
                    d.copy_from_slice(&px.to_le_bytes());
                    x_acc += x_step;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let (dst4, _) = dst_row.as_chunks_mut::<4>();
                for d in dst4 {
                    let px = unsafe { *row_ptr.add(x_acc >> 10) };
                    *d = px.to_le_bytes();
                    x_acc += x_step;
                }
            }
            y_acc += y_step as usize;
        }
        return;
    }
    for dst_row in out.chunks_exact_mut(row_out).take(h) {
        let row = origin + (y_acc >> 10) * stride_bytes;
        let src_row = &ram[row..row + max_sx * 2];
        let mut x_acc = x_start as usize;
        for d in dst_row.chunks_exact_mut(4) {
            let at = (x_acc >> 10) * 2;
            let px = rgba5551_one([src_row[at], src_row[at + 1]]);
            d.copy_from_slice(&px.to_le_bytes());
            x_acc += x_step as usize;
        }
        y_acc += y_step as usize;
    }
}

/// Fast 1x-horizontal RGBA5551 scanout (`X_SCALE = 0x400`, any `Y_SCALE` including 1:1 progressive
/// `0x400` and interlaced hi-res `0x0200_0800` / `0x800`). Bounds checked by caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_rgba5551_x1(
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    if y_start == 0 && y_step == 0x400 && stride == w {
        let src = &ram[origin..origin + w * h * 2];
        convert_rgba5551_span(src, out);
        return;
    }
    let row_in = w * 2;
    let row_out = w * 4;
    let stride_bytes = stride * 2;
    let mut y_acc = y_start as usize;
    let mut prev_sy = usize::MAX;
    for oy in 0..h {
        let sy = y_acc >> 10;
        let dst_off = oy * row_out;
        if sy == prev_sy && oy > 0 {
            let prev_off = (oy - 1) * row_out;
            out.copy_within(prev_off..prev_off + row_out, dst_off);
            y_acc += y_step as usize;
            continue;
        }
        prev_sy = sy;
        let row = origin + sy * stride_bytes;
        convert_rgba5551_span(&ram[row..row + row_in], &mut out[dst_off..dst_off + row_out]);
        y_acc += y_step as usize;
    }
}

/// Fast 1x-horizontal RGBA8888 scanout (`X_SCALE = 0x400`, any `Y_SCALE`). Bounds checked by caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_rgba8888_x1(
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    if y_start == 0 && y_step == 0x400 && stride == w {
        let len = w * h * 4;
        convert_rgba8888_span(&ram[origin..origin + len], out);
        return;
    }
    let row_bytes = w * 4;
    let stride_bytes = stride * 4;
    let mut y_acc = y_start as usize;
    let mut prev_sy = usize::MAX;
    for oy in 0..h {
        let sy = y_acc >> 10;
        let dst_off = oy * row_bytes;
        if sy == prev_sy && oy > 0 {
            let prev_off = (oy - 1) * row_bytes;
            out.copy_within(prev_off..prev_off + row_bytes, dst_off);
            y_acc += y_step as usize;
            continue;
        }
        prev_sy = sy;
        let row = origin + sy * stride_bytes;
        convert_rgba8888_span(&ram[row..row + row_bytes], &mut out[dst_off..dst_off + row_bytes]);
        y_acc += y_step as usize;
    }
}

/// Fast 2x-horizontal RGBA8888 scanout (`X_SCALE = 0x200`, any `Y_SCALE`). Bounds checked by caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_rgba8888_x2(
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    let row_out = w * 4;
    let stride_bytes = stride * 4;
    let pairs = w / 2;
    let has_odd = w & 1 != 0;
    let mut y_acc = y_start as usize;
    let mut prev_sy = usize::MAX;
    for oy in 0..h {
        let sy = y_acc >> 10;
        let dst_off = oy * row_out;
        if sy == prev_sy && oy > 0 {
            let prev_off = (oy - 1) * row_out;
            out.copy_within(prev_off..prev_off + row_out, dst_off);
            y_acc += y_step as usize;
            continue;
        }
        prev_sy = sy;
        let dst_row = &mut out[dst_off..dst_off + row_out];
        let row = origin + sy * stride_bytes;
        let src = &ram[row..row + (pairs + usize::from(has_odd)) * 4];
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let alpha_ff = u32x4_splat(0xFF00_0000);
            let (src16, src_rem) = src[..pairs * 4].as_chunks::<16>();
            let (dst32, dst_rem) = dst_row[..pairs * 8].as_chunks_mut::<32>();
            for (s, d) in src16.iter().zip(dst32.iter_mut()) {
                // SAFETY: `s` is 16 readable bytes and `d` is 32 writable bytes; Wasm SIMD allows unaligned access.
                unsafe {
                    let v = v128_or(v128_load(s.as_ptr().cast()), alpha_ff);
                    let o0 = i32x4_shuffle::<0, 0, 1, 1>(v, v);
                    let o1 = i32x4_shuffle::<2, 2, 3, 3>(v, v);
                    let dp = d.as_mut_ptr();
                    v128_store(dp.cast(), o0);
                    v128_store(dp.add(16).cast(), o1);
                }
            }
            for (s, d) in src_rem.chunks_exact(4).zip(dst_rem.chunks_exact_mut(8)) {
                let px = (u32::from_le_bytes([s[0], s[1], s[2], 255])) as u64;
                d.copy_from_slice(&(px | (px << 32)).to_le_bytes());
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for (s, d) in src[..pairs * 4].chunks_exact(4).zip(dst_row[..pairs * 8].chunks_exact_mut(8)) {
                let px = (u32::from_le_bytes([s[0], s[1], s[2], 255])) as u64;
                d.copy_from_slice(&(px | (px << 32)).to_le_bytes());
            }
        }
        if has_odd {
            let off = pairs * 4;
            dst_row[pairs * 8..pairs * 8 + 4].copy_from_slice(&[src[off], src[off + 1], src[off + 2], 255]);
        }
        y_acc += y_step as usize;
    }
}

/// Fast in-bounds scaled RGBA8888 scanout. Bounds checked by caller.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn scan_rgba8888_scaled(
    ram: &[u8],
    origin: usize,
    stride: usize,
    w: usize,
    h: usize,
    x_start: u32,
    x_step: u32,
    y_start: u32,
    y_step: u32,
    out: &mut [u8],
) {
    let row_out = w * 4;
    let stride_bytes = stride * 4;
    let max_sx = ((x_start as usize + (w - 1) * x_step as usize) >> 10) + 1;
    let mut y_acc = y_start as usize;
    let mut prev_sy = usize::MAX;
    let x_step = x_step as usize;
    for oy in 0..h {
        let sy = y_acc >> 10;
        let dst_off = oy * row_out;
        if sy == prev_sy && oy > 0 {
            let prev_off = (oy - 1) * row_out;
            out.copy_within(prev_off..prev_off + row_out, dst_off);
            y_acc += y_step as usize;
            continue;
        }
        prev_sy = sy;
        let row = origin + sy * stride_bytes;
        let src_row = &ram[row..row + max_sx * 4];
        let dst_row = &mut out[dst_off..dst_off + row_out];
        let mut x_acc = x_start as usize;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use std::arch::wasm32::*;
            let alpha_ff = u32x4_splat(0xFF00_0000);
            let sp = src_row.as_ptr().cast::<u32>();
            let (dst32, dst_rem32) = dst_row.as_chunks_mut::<32>();
            for oct in dst32 {
                // SAFETY: for all `ox < w`, `(x_acc >> 10) < max_sx`, so `((x_acc >> 10) * 4 + 4) <= src_row.len()`.
                unsafe {
                    let v0 = v128_load32_zero(sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v0 = v128_load32_lane::<1>(v0, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v0 = v128_load32_lane::<2>(v0, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v0 = v128_load32_lane::<3>(v0, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v1 = v128_load32_zero(sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v1 = v128_load32_lane::<1>(v1, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v1 = v128_load32_lane::<2>(v1, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v1 = v128_load32_lane::<3>(v1, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let dp = oct.as_mut_ptr();
                    v128_store(dp.cast(), v128_or(v0, alpha_ff));
                    v128_store(dp.add(16).cast(), v128_or(v1, alpha_ff));
                }
            }
            let (dst16, dst_tail) = dst_rem32.as_chunks_mut::<16>();
            for quad in dst16 {
                unsafe {
                    let v0 = v128_load32_zero(sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v0 = v128_load32_lane::<1>(v0, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v0 = v128_load32_lane::<2>(v0, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    let v0 = v128_load32_lane::<3>(v0, sp.add(x_acc >> 10));
                    x_acc += x_step;
                    v128_store(quad.as_mut_ptr().cast(), v128_or(v0, alpha_ff));
                }
            }
            for d in dst_tail.chunks_exact_mut(4) {
                let px = unsafe { sp.add(x_acc >> 10).read_unaligned() } | 0xFF00_0000;
                d.copy_from_slice(&px.to_le_bytes());
                x_acc += x_step;
            }
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            for d in dst_row.chunks_exact_mut(4) {
                let at = (x_acc >> 10) * 4;
                d.copy_from_slice(&[src_row[at], src_row[at + 1], src_row[at + 2], 255]);
                x_acc += x_step;
            }
        }
        y_acc += y_step as usize;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flexible(state: ViState) -> Video {
        Video {
            state,
            flexible: true,
            ..Video::default()
        }
    }

    #[test]
    fn flexible_registers_keep_hardware_bits_and_read_back() {
        let mut v = flexible(ViState::default());
        for (addr, value, kept) in [
            (VI_CTRL, 0xFFFF_FFFF, 0x0001_FFFF),
            (VI_V_SYNC, 0x20C, 0x20C),
            (VI_V_VIDEO, 0x0025_01FF, 0x0025_01FF),
            (VI_X_SCALE, 0x0123_0200, 0x0123_0200),
            (VI_H_SYNC, 0x0015_0C15, 0x0015_0C15),
        ] {
            assert_eq!(v.check_write(addr, 4, value), Ok(()));
            v.write(addr, value);
            assert_eq!(v.read(addr, 4, false), Ok(kept));
        }
        assert_eq!(v.check_write(VI_BURST, 4, 0x03E5_2239), Ok(()));
        v.write(VI_BURST, 0x03E5_2239);
        assert_eq!(v.read(VI_BURST, 4, false), Ok(0));
        assert_eq!(v.read(MI_VERSION, 4, false), Ok(MI_VERSION_VALUE));
        assert!(v.state.valid(true, true));
        assert!(!v.state.valid(true, false));
        assert!(v.check_write(VI_CTRL, 2, 0).is_err());
    }

    #[test]
    fn libultra_ntsc_window_frames_at_its_last_even_line() {
        // osViModeNtscLan1-like: V_SYNC 525, V_VIDEO 0x25..0x1FF, V_INTR 2.
        let state = ViState {
            v_sync: 0x20D,
            v_video: 0x0025_01FF,
            v_intr: 2,
            h_video: 0x006C_02EC,
            ..ViState::default()
        };
        let v = flexible(state.clone());
        assert_eq!(v.event_lines(), (Some(2), Some(0x1FE)));
        // Odd V_INTR never matches a progressive beam; interlaced folds it down.
        let mut odd = flexible(ViState {
            v_intr: 3,
            ..state.clone()
        });
        assert_eq!(odd.event_lines().0, None);
        odd.state.v_sync = 0x20C;
        assert_eq!(odd.event_lines().0, Some(2));
        // An empty window still ends a frame at the wrap.
        let empty = flexible(ViState {
            v_video: 0,
            ..state
        });
        assert_eq!(empty.event_lines().1, Some(0));
    }

    #[test]
    fn flexible_scan_blanks_what_it_cannot_show() {
        let ram = vec![0xFFu8; 4096];
        let mut v = flexible(ViState {
            ctrl: TYPE_RGBA5551,
            v_sync: 0x20D,
            ..ViState::default()
        });
        v.scan_flexible(&ram);
        let p = v.picture().unwrap();
        assert_eq!((p.width, p.height), (320, 240));
        assert!(p.rgba.chunks_exact(4).all(|c| c == [0, 0, 0, 255]));
    }

    #[test]
    fn flexible_scan_samples_with_subpixel_start_and_clips_ram() {
        // Two RGBA5551 pixels per row: white then black; a 2x1 window.
        let mut ram = vec![0u8; 8];
        ram[..2].copy_from_slice(&0xFFFFu16.to_be_bytes());
        let mut v = flexible(ViState {
            ctrl: TYPE_RGBA5551,
            width: 2,
            h_video: 2,
            v_video: 2,
            x_scale: 0x400,
            y_scale: 0x400,
            ..ViState::default()
        });
        v.scan_flexible(&ram);
        assert_eq!(
            v.picture().unwrap().rgba[..8],
            [255, 255, 255, 255, 0, 0, 0, 255]
        );
        // Half speed: both output pixels sample pixel 0, unless the
        // subpixel start (bits 27..16) begins half a pixel in.
        v.state.x_scale = 0x200;
        v.scan_flexible(&ram);
        assert_eq!(v.picture().unwrap().rgba[4..8], [255, 255, 255, 255]);
        v.state.x_scale = 0x0200_0200;
        v.scan_flexible(&ram);
        assert_eq!(v.picture().unwrap().rgba[4..8], [0, 0, 0, 255]);
        // An origin near the end of RAM reads black instead of faulting.
        v.state.origin = 6;
        v.state.x_scale = 0x400;
        v.scan_flexible(&ram);
        assert_eq!(v.picture().unwrap().rgba[4..8], [0, 0, 0, 255]);
    }

    #[test]
    fn fast_scaled_scanout_matches_scalar_pixel_bit_for_bit() {
        let mut ram = vec![0u8; 4096];
        for (i, chunk) in ram.chunks_exact_mut(2).enumerate() {
            let v = ((i as u16).wrapping_mul(25173).wrapping_add(13849)) | 1;
            chunk.copy_from_slice(&v.to_be_bytes());
        }
        for (w, h, x_scale, y_scale) in [
            (19, 7, 0x200, 0x400),        // 2x1 odd width
            (24, 5, 0x200, 0x400),        // 2x1 quad-aligned width
            (17, 6, 0x0180_0233, 0x0100_0466), // arbitrary fractional scale + subpixel start
        ] {
            let origin = 32u32;
            let stride = 32u32;
            let mut v = flexible(ViState {
                ctrl: TYPE_RGBA5551,
                origin,
                width: stride,
                h_video: w,
                v_video: h * 2,
                x_scale,
                y_scale,
                ..ViState::default()
            });
            v.scan_flexible(&ram);
            let got = v.picture().unwrap().rgba;
            let (x_step, y_step) = (x_scale & 0xFFF, y_scale & 0xFFF);
            let (x_start, y_start) = ((x_scale >> 16) & 0xFFF, (y_scale >> 16) & 0xFFF);
            for oy in 0..h as u64 {
                let sy = (y_start as u64 + oy * y_step as u64) >> 10;
                let row = origin as u64 + sy * stride as u64 * 2;
                for ox in 0..w as u64 {
                    let sx = (x_start as u64 + ox * x_step as u64) >> 10;
                    let expected = pixel(&ram, (row + sx * 2) as usize, 2);
                    let o = ((oy * w as u64 + ox) * 4) as usize;
                    assert_eq!(&got[o..o + 4], &expected);
                }
            }
        }
    }

    #[test]
    fn fast_rgba8888_and_unaligned_scanout_match_scalar_bit_for_bit() {
        let mut ram = vec![0u8; 8192];
        for (i, b) in ram.iter_mut().enumerate() {
            *b = (i.wrapping_mul(73).wrapping_add(19)) as u8;
        }
        for (ctrl, origin, stride, w, h, x_scale, y_scale) in [
            (TYPE_RGBA8888, 64u32, 32u32, 23u32, 7u32, 0x400u32, 0x400u32),       // 1x1 stride > w
            (TYPE_RGBA8888, 64, 24, 24, 6, 0x400, 0x400),                          // 1x1 stride == w
            (TYPE_RGBA8888, 64, 32, 19, 7, 0x200, 0x400),                          // 2x1 odd width
            (TYPE_RGBA8888, 64, 32, 24, 5, 0x200, 0x400),                          // 2x1 even width
            (TYPE_RGBA8888, 65, 32, 17, 6, 0x0180_0233, 0x0100_0466),              // unaligned scaled
            (TYPE_RGBA5551, 33, 32, 19, 5, 0x400, 0x400),                          // unaligned 5551 1x1
        ] {
            let bpp = if ctrl == TYPE_RGBA8888 { 4u64 } else { 2u64 };
            let mut v = flexible(ViState {
                ctrl,
                origin,
                width: stride,
                h_video: w,
                v_video: h * 2,
                x_scale,
                y_scale,
                ..ViState::default()
            });
            v.scan_flexible(&ram);
            let got = v.picture().unwrap().rgba;
            let (x_step, y_step) = (x_scale & 0xFFF, y_scale & 0xFFF);
            let (x_start, y_start) = ((x_scale >> 16) & 0xFFF, (y_scale >> 16) & 0xFFF);
            for oy in 0..h as u64 {
                let sy = (y_start as u64 + oy * y_step as u64) >> 10;
                let row = origin as u64 + sy * stride as u64 * bpp;
                for ox in 0..w as u64 {
                    let sx = (x_start as u64 + ox * x_step as u64) >> 10;
                    let expected = pixel(&ram, (row + sx * bpp) as usize, bpp);
                    let o = ((oy * w as u64 + ox) * 4) as usize;
                    assert_eq!(&got[o..o + 4], &expected);
                }
            }
        }
    }

    #[test]
    fn interlaced_hires_serrate_fields_match_scalar_bit_for_bit() {
        // Real N64 interlaced hi-res modes (SERRATE=0x40, V_SYNC=0x20C, 640x237 fields with
        // Y_SCALE=0x0200_0800 / 0x0000_0800, 320->640 interlaced X_SCALE=0x200, and 576->640).
        let mut ram = vec![0u8; 640 * 480 * 4];
        for (i, chunk) in ram.chunks_exact_mut(2).enumerate() {
            let v = ((i as u16).wrapping_mul(25173).wrapping_add(13849)) | 1;
            chunk.copy_from_slice(&v.to_be_bytes());
        }
        for (ctrl, origin, stride, h_video, v_video, x_scale, y_scale) in [
            // 640x237 RGBA5551 even field (NRSE / NPOE / NP3E / NTQE)
            (0x0001_3056u32, 0u32, 640u32, 0x006C_02ECu32, 0x0023_01FDu32, 0x0400u32, 0x0200_0800u32),
            // 640x237 RGBA5551 odd field (origin shifted by 1 row = 1280 bytes)
            (0x0001_3056, 640 * 2, 640, 0x006C_02EC, 0x0023_01FD, 0x0400, 0x0000_0800),
            // 640x237 RGBA8888 interlaced field
            (0x0001_3057, 640 * 4, 640, 0x006C_02EC, 0x0023_01FD, 0x0400, 0x0200_0800),
            // 320->640 interlaced 2x horizontal
            (0x0000_3056, 0, 320, 0x006C_02EC, 0x0023_01FD, 0x0200, 0x0200_0800),
            // 576->640 interlaced scaled hi-res (NPDE)
            (0x0001_3056, 0, 576, 0x006C_02EC, 0x0023_01FD, 0x0399, 0x0000_0800),
        ] {
            let bpp = if (ctrl & CTRL_TYPE) == TYPE_RGBA8888 { 4u64 } else { 2u64 };
            let mut v = flexible(ViState {
                ctrl,
                origin,
                width: stride,
                v_sync: 0x20C,
                h_video,
                v_video,
                x_scale,
                y_scale,
                ..ViState::default()
            });
            v.scan_flexible(&ram);
            let p = v.picture().unwrap();
            assert_eq!((p.width, p.height), (640, 237));
            let (x_step, y_step) = (x_scale & 0xFFF, y_scale & 0xFFF);
            let (x_start, y_start) = ((x_scale >> 16) & 0xFFF, (y_scale >> 16) & 0xFFF);
            for oy in 0..p.height as u64 {
                let sy = (y_start as u64 + oy * y_step as u64) >> 10;
                let row = origin as u64 + sy * stride as u64 * bpp;
                for ox in (0..p.width as u64).step_by(7) {
                    let sx = (x_start as u64 + ox * x_step as u64) >> 10;
                    let expected = pixel(&ram, (row + sx * bpp) as usize, bpp);
                    let o = ((oy * p.width as u64 + ox) * 4) as usize;
                    assert_eq!(&p.rgba[o..o + 4], &expected, "mismatch at ({ox},{oy}) ctrl={ctrl:#x}");
                }
            }
        }
    }

    #[test]
    fn interlaced_v_current_reports_alternating_field_bit_in_flexible_mode() {
        let ram = vec![0u8; 4096];
        let mut prof = crate::profile::FrameProfile::default();
        // Interlaced hi-res (even V_SYNC = 0x20C, VI_CTRL.SERRATE = 0x40).
        let mut v = flexible(ViState {
            ctrl: 0x3246,
            v_sync: 0x20C,
            h_sync: 0,
            v_intr: 2,
            h_video: 0x006C_02EC,
            v_video: 0x0023_01FD,
            x_scale: 0x400,
            y_scale: 0x0200_0800,
            ..ViState::default()
        });
        assert_eq!(v.read(VI_V_CURRENT, 4, false), Ok(0));
        // Step through 4 full fields; at V_INTR (line 2) each field alternates bit 0.
        let mut seen_fields = Vec::new();
        for _ in 0..4 {
            loop {
                let t = v.tick(&ram, &mut prof, false).unwrap();
                if v.state.v_current == 2 {
                    seen_fields.push(v.read(VI_V_CURRENT, 4, false).unwrap());
                }
                if matches!(t, Tick::Frame) {
                    break;
                }
            }
            // Stored state keeps even v_current for V14 checkpoint compatibility.
            assert_eq!(v.state.v_current & 1, 0);
            assert!(v.state.valid(true, true));
        }
        assert_eq!(seen_fields, vec![2, 3, 2, 3]);
        assert_eq!(v.state.fields, 4);

        // Progressive V_SYNC (odd), missing SERRATE bit, or stopped V_SYNC == 0 keep bit 0 = 0
        // even when `fields` is odd.
        for (ctrl, v_sync) in [
            (0x3246, 0x20D), // odd V_SYNC (progressive)
            (0x3206, 0x20C), // SERRATE clear
            (0x3246, 0),     // VI stopped
        ] {
            let v_prog = flexible(ViState {
                ctrl,
                v_sync,
                v_current: 4,
                fields: 1,
                ..ViState::default()
            });
            assert_eq!(
                v_prog.read(VI_V_CURRENT, 4, false),
                Ok(4),
                "ctrl={ctrl:#x} v_sync={v_sync:#x}"
            );
        }
    }
}
