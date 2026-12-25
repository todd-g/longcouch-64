//! Fixed-width diagnostic checkpoints. All integers are big endian. No host
//! addresses, native struct padding or variable-length allocations on input.
//!
//! Version 2 (written) inserts HI and LO after the general registers. Version 1
//! (read only) predates them; it restores with HI = LO = 0, which is what any
//! machine that could have written it held.
//!
//! Version 3 is written only by machines with system control: version 2 with
//! a 36-byte COP0 block between the pad and RAM. Each kind of machine accepts
//! only its own kind, so a demo never silently gains or loses a timer.
//!
//! Version 4 is written only by video machines: version 3 with a 60-byte MI/VI
//! block between the COP0 block and RAM. The scanned picture is output and is
//! not carried. Version 5 inserts a further 88 bytes before RAM for SI,
//! including the in-flight packet and the three additional controller words.
//! Version 6 adds FP32. Version 7 keeps its offsets and replaces the 64 KiB
//! RAM payload with 4 or 8 MiB, selected by the exact checkpoint length.
//! Version 9 appends the RSP state (DMEM, IMEM, scalar/vector regs and SP DMA)
//! after the PI/DP block before RAM. Version 10 appends the full VR4300 COP1
//! FPU state (32 x 64-bit FPRs + FCSR) and AI audio DMA FIFO state before RAM.
//! Version 14 (cartridge machines; the only cartridge version restored) adds the TLB and the
//! RDP state (registers, tiles, TMEM, hidden RDRAM bits) before RAM, and a held DPC_END in the
//! cartridge block. Layout in LLP 0006 D3.
use crate::cop0::Cop0;
use crate::vi::{ViState, STATE_BYTES};
use crate::{
    Cpu, Machine, RestoreError, Snapshot, FNV_SEED, RAM_SIZE, SNAPSHOT_FORMAT,
    SYSTEM_SNAPSHOT_FORMAT, VIDEO_SNAPSHOT_FORMAT,
};

const MAGIC: &[u8; 4] = b"OC64";
const REGISTERS: usize = 40;
const HI: usize = REGISTERS + 32 * 8;
const LO: usize = HI + 8;
const PAD: usize = LO + 8;
const RAM: usize = PAD + 4;
const CHECKSUM: usize = RAM + RAM_SIZE;
/// Bytes in a version 2 checkpoint.
pub const CHECKPOINT_SIZE: usize = CHECKSUM + 8;
/// Bytes in a version 1 checkpoint (no HI/LO), still accepted by restore.
pub const CHECKPOINT_SIZE_V1: usize = CHECKPOINT_SIZE - 16;
const COP0_BYTES: usize = 36;
/// Bytes in a version 3 checkpoint, written by machines with system control.
pub const SYSTEM_CHECKPOINT_SIZE: usize = CHECKPOINT_SIZE + COP0_BYTES;
/// Bytes in a version 4 checkpoint, written by video machines.
pub const VIDEO_CHECKPOINT_SIZE: usize = SYSTEM_CHECKPOINT_SIZE + STATE_BYTES;
/// Capacity of the original fixed-size transfer buffer (versions 1–6).
pub const CHECKPOINT_CAPACITY: usize = FLOAT_CHECKPOINT_SIZE;
/// Version 6 inserts the 32 raw single-precision registers before RAM.
pub const FLOAT_CHECKPOINT_SIZE: usize = CONTROLLER_CHECKPOINT_SIZE + 32 * 4;
/// Version 5 appends a serial device block before RAM.
pub const CONTROLLER_CHECKPOINT_SIZE: usize = VIDEO_CHECKPOINT_SIZE + crate::si::STATE_BYTES;

pub(crate) const RDRAM_CHECKPOINT_SIZE: usize =
    FLOAT_CHECKPOINT_SIZE - RAM_SIZE + crate::RDRAM_SIZE;
pub(crate) const EXPANDED_CHECKPOINT_SIZE: usize =
    FLOAT_CHECKPOINT_SIZE - RAM_SIZE + crate::EXPANDED_RDRAM_SIZE;

/// Offsets of the fields that moved between versions.
struct Layout {
    format: u32,
    hilo: Option<(usize, usize)>,
    pad: usize,
    cop0: Option<usize>,
    video: Option<usize>,
    ram: usize,
    checksum: usize,
}

const V4: Layout = Layout {
    format: 4,
    hilo: Some((HI, LO)),
    pad: PAD,
    cop0: Some(RAM),
    video: Some(RAM + COP0_BYTES),
    ram: RAM + COP0_BYTES + STATE_BYTES,
    checksum: CHECKSUM + COP0_BYTES + STATE_BYTES,
};
const V5: Layout = Layout {
    format: crate::CONTROLLER_SNAPSHOT_FORMAT,
    ram: V4.ram + crate::si::STATE_BYTES,
    checksum: V4.checksum + crate::si::STATE_BYTES,
    ..V4
};
const V6: Layout = Layout {
    format: crate::FLOAT_SNAPSHOT_FORMAT,
    ram: V5.ram + 128,
    checksum: V5.checksum + 128,
    ..V5
};
const V7: Layout = Layout {
    format: crate::RDRAM_SNAPSHOT_FORMAT,
    checksum: RDRAM_CHECKPOINT_SIZE - 8,
    ..V6
};
const V7_EXPANDED: Layout = Layout {
    checksum: EXPANDED_CHECKPOINT_SIZE - 8,
    ..V7
};
const V8: Layout = Layout {
    format: 8,
    ram: V7.ram + crate::cartridge::STATE_BYTES,
    checksum: V7.checksum + crate::cartridge::STATE_BYTES,
    ..V7
};
const V9: Layout = Layout {
    format: 9,
    ram: V8.ram + crate::rsp::STATE_BYTES,
    checksum: V8.checksum + crate::rsp::STATE_BYTES,
    ..V8
};
const V9_EXPANDED: Layout = Layout {
    checksum: V7_EXPANDED.checksum + crate::cartridge::STATE_BYTES + crate::rsp::STATE_BYTES,
    ..V9
};
const V10_EXTRA: usize = crate::fpu::STATE_BYTES + crate::ai::STATE_BYTES;
const V10: Layout = Layout {
    format: 10,
    ram: V9.ram + V10_EXTRA,
    checksum: V9.checksum + V10_EXTRA,
    ..V9
};
const V10_EXPANDED: Layout = Layout {
    checksum: V9_EXPANDED.checksum + V10_EXTRA,
    ..V10
};
const V14_EXTRA: usize =
    crate::tlb::STATE_BYTES + crate::rdp::STATE_BYTES + crate::flashram::STATE_BYTES;
const V14: Layout = Layout {
    format: crate::CART_SNAPSHOT_FORMAT,
    ram: V10.ram + V14_EXTRA,
    checksum: V10.checksum + V14_EXTRA,
    ..V10
};
const V14_EXPANDED: Layout = Layout {
    checksum: V10_EXPANDED.checksum + V14_EXTRA,
    ..V14
};
const CART_SIZE: usize = V14.checksum + 8;
pub(crate) const CART_EXPANDED_SIZE: usize = V14_EXPANDED.checksum + 8;
const V3: Layout = Layout {
    format: 3,
    hilo: Some((HI, LO)),
    pad: PAD,
    cop0: Some(RAM),
    video: None,
    ram: RAM + COP0_BYTES,
    checksum: CHECKSUM + COP0_BYTES,
};
const V2: Layout = Layout {
    format: 2,
    hilo: Some((HI, LO)),
    pad: PAD,
    cop0: None,
    video: None,
    ram: RAM,
    checksum: CHECKSUM,
};
const V1: Layout = Layout {
    format: 1,
    hilo: None,
    pad: HI,
    cop0: None,
    video: None,
    ram: HI + 4,
    checksum: HI + 4 + RAM_SIZE,
};
const _: () = assert!(
    SNAPSHOT_FORMAT == V2.format
        && SYSTEM_SNAPSHOT_FORMAT == V3.format
        && VIDEO_SNAPSHOT_FORMAT == V4.format
        && V1.checksum + 8 == CHECKPOINT_SIZE_V1
        && V3.checksum + 8 == SYSTEM_CHECKPOINT_SIZE
        && V4.checksum + 8 == VIDEO_CHECKPOINT_SIZE
        && V5.checksum + 8 == CONTROLLER_CHECKPOINT_SIZE
        && V6.checksum + 8 == FLOAT_CHECKPOINT_SIZE
);

impl Machine {
    /// Bytes required for the checkpoint format of this machine.
    pub fn checkpoint_size(&self) -> usize {
        self.layout().checksum + 8
    }

    fn layout(&self) -> &'static Layout {
        if self.cartridge.is_some() {
            return if self.ram.len() == crate::RDRAM_SIZE {
                &V14
            } else {
                &V14_EXPANDED
            };
        }
        if self.fpr.is_some() {
            return match self.ram.len() {
                crate::RDRAM_SIZE => &V7,
                crate::EXPANDED_RDRAM_SIZE => &V7_EXPANDED,
                _ => &V6,
            };
        }
        if self.serial.is_some() {
            return &V5;
        }
        match (&self.system, &self.video) {
            (_, Some(_)) => &V4,
            (Some(_), None) => &V3,
            (None, None) => &V2,
        }
    }
}

#[inline(never)]
pub(crate) fn write_be_u64s(dst: &mut [u8], src: &[u64]) {
    for (chunk, &v) in dst.chunks_exact_mut(8).zip(src.iter()) {
        chunk.copy_from_slice(&v.to_be_bytes());
    }
}

#[inline(never)]
pub(crate) fn read_be_u64s(src: &[u8], dst: &mut [u64]) {
    for (slot, chunk) in dst.iter_mut().zip(src.chunks_exact(8)) {
        *slot = u64::from_be_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }
}

#[inline(never)]
pub(crate) fn write_be_u32s(dst: &mut [u8], src: &[u32]) {
    for (chunk, &v) in dst.chunks_exact_mut(4).zip(src.iter()) {
        chunk.copy_from_slice(&v.to_be_bytes());
    }
}

#[inline(never)]
pub(crate) fn write_be_u16s(dst: &mut [u8], src: &[u16]) {
    for (chunk, &v) in dst.chunks_exact_mut(2).zip(src.iter()) {
        chunk.copy_from_slice(&v.to_be_bytes());
    }
}

#[inline(never)]
pub(crate) fn read_be_u16s(src: &[u8], dst: &mut [u16]) {
    for (slot, chunk) in dst.iter_mut().zip(src.chunks_exact(2)) {
        *slot = u16::from_be_bytes([chunk[0], chunk[1]]);
    }
}

#[inline(never)]
fn write_be_u64_low32s(dst: &mut [u8], src: &[u64]) {
    for (chunk, &v) in dst.chunks_exact_mut(4).zip(src.iter()) {
        chunk.copy_from_slice(&(v as u32).to_be_bytes());
    }
}

impl Machine {
    // @ref LLP 0006#d3 [constrained-by] — changing saved state needs a new version
    /// Capture at any instruction boundary, including a pending delay slot
    /// or between a multiply/divide and the MFHI/MFLO that reads it.
    /// As with snapshot(), a halt or frame-complete signal is transient.
    #[inline(never)]
    pub fn write_checkpoint(&self, bytes: &mut [u8]) -> Result<(), RestoreError> {
        if bytes.len() != self.checkpoint_size() {
            return Err(RestoreError::Size(bytes.len()));
        }
        let layout = self.layout();
        bytes[..4].copy_from_slice(MAGIC);
        bytes[4..8].copy_from_slice(&layout.format.to_be_bytes());
        write_be_u64s(
            &mut bytes[8..40],
            &[self.program, self.cpu.pc, self.cpu.next_pc, self.cpu.steps],
        );
        write_be_u64s(&mut bytes[REGISTERS..HI], &self.cpu.gpr);
        write_be_u64s(&mut bytes[HI..PAD], &[self.cpu.hi, self.cpu.lo]);
        bytes[PAD..RAM].copy_from_slice(&self.pad.to_be_bytes());
        if let (Some(at), Some(sys)) = (layout.cop0, &self.system) {
            bytes[at..at + COP0_BYTES].copy_from_slice(&sys.bytes());
        }
        if let (Some(at), Some(v)) = (layout.video, &self.video) {
            bytes[at..at + STATE_BYTES].copy_from_slice(&v.state.bytes());
        }
        if let Some(si) = &self.serial {
            bytes[V4.ram..V5.ram].copy_from_slice(&si.bytes());
        }
        if let Some(cart) = &self.cartridge {
            write_be_u64_low32s(&mut bytes[V5.ram..V6.ram], &cart.fpu.fpr);
            cart.state.write_bytes(&mut bytes[V7.ram..V8.ram]);
            cart.rsp.write_bytes(&mut bytes[V8.ram..V9.ram]);
            let fpu_end = V9.ram + crate::fpu::STATE_BYTES;
            bytes[V9.ram..fpu_end].copy_from_slice(&cart.fpu.to_bytes());
            bytes[fpu_end..V10.ram].copy_from_slice(&cart.audio.state.to_bytes());
            let tlb_end = V10.ram + crate::tlb::STATE_BYTES;
            let rdp_end = tlb_end + crate::rdp::STATE_BYTES;
            bytes[V10.ram..tlb_end].copy_from_slice(&cart.tlb.to_bytes());
            if cart.rdp_queue.has_deferred_state() {
                let mut tmp_rdp = cart.rdp.clone();
                let mut tmp_ram = self.ram.clone();
                cart.rdp_queue.project_shadows_onto(&mut tmp_rdp, &mut tmp_ram);
                tmp_rdp.write_bytes(&mut bytes[tlb_end..rdp_end]);
                cart.flash.write_bytes(&mut bytes[rdp_end..V14.ram]);
                bytes[layout.ram..layout.checksum].copy_from_slice(&tmp_ram);
            } else {
                cart.rdp.write_bytes(&mut bytes[tlb_end..rdp_end]);
                cart.flash.write_bytes(&mut bytes[rdp_end..V14.ram]);
                bytes[layout.ram..layout.checksum].copy_from_slice(&self.ram);
            }
        } else {
            if let Some(regs) = &self.fpr {
                write_be_u32s(&mut bytes[V5.ram..V6.ram], regs.as_ref());
            }
            bytes[layout.ram..layout.checksum].copy_from_slice(&self.ram);
        }
        let h = crate::memory_digest::hash(FNV_SEED, &bytes[..layout.ram]);
        let checksum = crate::memory_digest::hash(h, &bytes[layout.ram..layout.checksum]);
        bytes[layout.checksum..].copy_from_slice(&checksum.to_be_bytes());
        Ok(())
    }

    /// Validate before changing any state. The checksum catches accidental
    /// corruption only. Use trusted images, as RAM includes executable code.
    /// The length selects the layout; the stored version must agree with it.
    #[inline(never)]
    pub fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<(), RestoreError> {
        let layout = match bytes.len() {
            CART_SIZE => &V14,
            CART_EXPANDED_SIZE => &V14_EXPANDED,
            EXPANDED_CHECKPOINT_SIZE => &V7_EXPANDED,
            RDRAM_CHECKPOINT_SIZE => &V7,
            FLOAT_CHECKPOINT_SIZE => &V6,
            CONTROLLER_CHECKPOINT_SIZE => &V5,
            VIDEO_CHECKPOINT_SIZE => &V4,
            SYSTEM_CHECKPOINT_SIZE => &V3,
            CHECKPOINT_SIZE => &V2,
            CHECKPOINT_SIZE_V1 => &V1,
            n => return Err(RestoreError::Size(n)),
        };
        if layout.checksum - layout.ram != self.ram.len() {
            return Err(RestoreError::Size(bytes.len()));
        }
        if &bytes[..4] != MAGIC {
            return Err(RestoreError::Magic);
        }
        // Only fixed offsets below, in a buffer with the exact length of its layout.
        let word = |i| u32::from_be_bytes(bytes[i..i + 4].try_into().unwrap());
        let double = |i| u64::from_be_bytes(bytes[i..i + 8].try_into().unwrap());
        let format = word(4);
        if format != layout.format {
            return Err(RestoreError::Format(format));
        }
        let h = crate::memory_digest::hash(FNV_SEED, &bytes[..layout.ram]);
        if crate::memory_digest::hash(h, &bytes[layout.ram..layout.checksum]) != double(layout.checksum) {
            return Err(RestoreError::Checksum);
        }
        if layout.cop0.is_some() != self.system.is_some()
            || layout.video.is_some() != self.video.is_some()
            || (layout.format >= V5.format) != self.serial.is_some()
            || (layout.format >= V6.format) != self.fpr.is_some()
        {
            return Err(RestoreError::Format(format));
        }
        let program = double(8);
        if program != self.program {
            return Err(RestoreError::Program(program));
        }
        let mut gpr = [0u64; 32];
        read_be_u64s(&bytes[REGISTERS..HI], &mut gpr);
        if gpr[0] != 0 {
            return Err(RestoreError::ZeroRegister);
        }
        let (hi, lo) = layout.hilo.map_or((0, 0), |(h, l)| (double(h), double(l)));
        let system = match layout.cop0 {
            Some(at) => {
                Some(Cop0::from_bytes(&bytes[at..at + COP0_BYTES]).ok_or(RestoreError::Cop0)?)
            }
            None => None,
        };
        // A JR may be about to jump to an invalid address. Preserve its
        // target so the *next fetch* raises the same fault as the source.
        self.apply_snapshot(&Snapshot {
            format: layout.format.max(SNAPSHOT_FORMAT),
            program,
            cpu: Cpu {
                pc: double(16),
                next_pc: double(24),
                steps: double(32),
                gpr,
                hi,
                lo,
            },
            ram: &bytes[layout.ram..layout.checksum],
            pad: word(layout.pad),
            fpr: (layout.format >= V6.format).then(|| {
                Box::new(if layout.format == V14.format {
                    // Cartridge machines use `cart.fpu` and keep the legacy FP32 `fpr` slot zeroed.
                    [0; 32]
                } else {
                    std::array::from_fn(|i| word(V5.ram + i * 4))
                })
            }),
            cart_state: (layout.format == V14.format)
                .then(|| crate::cartridge::CartState::decode(&bytes[V7.ram..V8.ram])),
            rsp: if layout.format == V14.format {
                Some(Box::new(
                    crate::rsp::Rsp::from_bytes(&bytes[V8.ram..V9.ram], self.ram.len())
                        .ok_or(RestoreError::Cop0)?,
                ))
            } else {
                None
            },
            fpu: if layout.format == V14.format {
                let fpu_end = V9.ram + crate::fpu::STATE_BYTES;
                let fpu = crate::fpu::Fpu::from_bytes(&bytes[V9.ram..fpu_end])
                    .ok_or(RestoreError::Cop0)?;
                if !(0..32).all(|i| word(V5.ram + i * 4) == fpu.fpr[i] as u32) {
                    return Err(RestoreError::Cop0);
                }
                Some(Box::new(fpu))
            } else {
                None
            },
            audio: if layout.format == V14.format {
                let fpu_end = V9.ram + crate::fpu::STATE_BYTES;
                Some(
                    crate::ai::AiState::from_bytes(&bytes[fpu_end..V10.ram], self.ram.len())
                        .ok_or(RestoreError::Cop0)?,
                )
            } else {
                None
            },
            tlb: if layout.format == V14.format {
                let tlb_end = V10.ram + crate::tlb::STATE_BYTES;
                Some(Box::new(
                    crate::tlb::Tlb::from_bytes(&bytes[V10.ram..tlb_end])
                        .ok_or(RestoreError::Cop0)?,
                ))
            } else {
                None
            },
            rdp: if layout.format == V14.format {
                let tlb_end = V10.ram + crate::tlb::STATE_BYTES;
                let rdp_end = tlb_end + crate::rdp::STATE_BYTES;
                Some(Box::new(
                    crate::rdp::RdpState::from_bytes(&bytes[tlb_end..rdp_end], self.ram.len())
                        .ok_or(RestoreError::Cop0)?,
                ))
            } else {
                None
            },
            flash: if layout.format == V14.format {
                let rdp_end = V10.ram + crate::tlb::STATE_BYTES + crate::rdp::STATE_BYTES;
                Some(Box::new(
                    crate::flashram::FlashRam::from_bytes(&bytes[rdp_end..V14.ram])
                        .ok_or(RestoreError::Cop0)?,
                ))
            } else {
                None
            },
            gpu_shadows: None,
            serial: if layout.format >= V5.format {
                Some(
                    crate::si::Serial::from_bytes(
                        &bytes[V4.ram..V5.ram],
                        self.ram.len(),
                        layout.format == V14.format,
                    )
                    .ok_or(RestoreError::Cop0)?,
                )
            } else {
                None
            },
            system,
            video: layout
                .video
                .map(|at| ViState::from_bytes(&bytes[at..at + STATE_BYTES])),
        })
    }
}
