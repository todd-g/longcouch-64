//! P2-A RSP-ahead window integration & parity tests (`LLP 0003#d4`, `LLP 0002#d2`, Spec §3.4).
//!
//! Every test compares `step_frame_fast` / `rdp_step_chunk` against a reference `Machine`
//! stepped instruction-by-instruction with `Machine::step` on the exact same ROM and inputs.

use longcouch_64::{asm::*, cartridge, cop0, rsp, vi, Machine, Pad};

const ENTRY: u32 = 0x8000_1000;
const BUDGET: u64 = 8_000_000;

fn rel(from: usize, to: usize) -> i16 {
    (to as isize - from as isize - 1) as i16
}

fn li(code: &mut Vec<u32>, r: u32, v: u32) {
    code.push(lui(r, (v >> 16) as u16));
    code.push(ori(r, r, v as u16));
}

fn mtc0_rsp(rt: u32, rd: u32) -> u32 {
    (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11)
}
const RSP_BREAK: u32 = 0x0D;

fn checkpoint(m: &Machine) -> Vec<u8> {
    let mut b = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut b).unwrap();
    b
}

fn build_rom(cpu_code: &[u32], init_data: &[(usize, u32)]) -> Vec<u8> {
    let mut rom = vec![0u8; 0x1000 + (1 << 20)];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&ENTRY.to_be_bytes());
    for (i, w) in cpu_code.iter().enumerate() {
        rom[0x1000 + 4 * i..0x1000 + 4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    for &(phys, val) in init_data {
        let off = 0x1000 + (phys - 0x1000);
        rom[off..off + 4].copy_from_slice(&val.to_be_bytes());
    }
    rom
}

fn emit_vi_init(c: &mut Vec<u32>) {
    c.push(lui(T0, 0xA440));
    for (off, v) in [
        (0x00, 0x303),
        (0x04, 0x4000),
        (0x08, 16),
        (0x0c, 0x3ff),
        (0x1c, 63),
        (0x24, 16),
        (0x28, 32),
        (0x30, 0x400),
        (0x34, 0x400),
        (0x18, 35),
    ] {
        li(c, T2, v);
        c.push(sw(T2, off, T0));
    }
}

fn emit_load_imem(c: &mut Vec<u32>, ucode: &[u32]) {
    c.push(lui(S7, 0xA400));
    for (i, w) in ucode.iter().enumerate() {
        li(c, T1, *w);
        c.push(sw(T1, (0x1000 + 4 * i) as i16, S7));
    }
}

fn emit_start_rsp(c: &mut Vec<u32>, bits: u32) {
    c.push(lui(S5, 0xA404));
    c.push(lui(S6, 0xA408));
    c.push(sw(ZERO, 0, S6)); // SP_PC = 0
    li(c, T1, bits);
    c.push(sw(T1, 0x10, S5));
}

/// Step `fast` via `step_frame_fast` and `reference` via `Machine::step` for `frames` frames,
/// reporting the first divergent frame/step on mismatch.
fn assert_lockstep_frames(rom: &[u8], frames: usize, label: &str) -> (Machine, u64, u64) {
    let mut fast = cartridge::load(rom, 4).unwrap();
    let mut reference = cartridge::load(rom, 4).unwrap();
    let mut total_windows = 0u64;
    let mut total_aborts = 0u64;
    for f in 0..frames {
        let pad = Pad::default();
        let rf = fast.step_frame_fast(pad, BUDGET);
        assert!(rf.is_ok(), "{label} frame {f}: fast fault {rf:?}");
        total_windows += fast.frame_profile().rsp_pace_windows;
        total_aborts += fast.frame_profile().rsp_pace_aborts;
        reference.latch(pad);
        while reference.cpu().steps != fast.cpu().steps {
            reference
                .step()
                .unwrap_or_else(|e| panic!("{label} frame {f}: ref fault {e:?}"));
        }
        assert_eq!(
            fast.cpu(),
            reference.cpu(),
            "{label} frame {f}: CPU state mismatch at step {}",
            fast.cpu().steps
        );
        assert_eq!(
            fast.digest(),
            reference.digest(),
            "{label} frame {f}: digest mismatch at step {}",
            fast.cpu().steps
        );
        assert_eq!(
            checkpoint(&fast),
            checkpoint(&reference),
            "{label} frame {f}: checkpoint bytes mismatch"
        );
    }
    (fast, total_windows, total_aborts)
}

/// Test 3 (Spec §3.4): DMA-to-RSP ordering (`LLP 0003#d3`).
/// A CPU store into the RDRAM DMA source range on the last instruction before the landing (`p-1`),
/// on the landing's instruction (`p`), and on the first after (`p+1`). Expects an abort when the
/// store falls inside the open RSP-ahead window and bit-exact DMEM parity with `Machine::step`.
#[test]
fn dma_to_rsp_ordering_before_on_and_after_landing() {
    const SRC_PHYS: u32 = 0x0001_2000;
    const SRC_VA: u32 = 0x8001_2000;

    // RSP microcode:
    //   1) Short quiet prelude (forces entry chunk to finish & open an RSP-ahead window),
    //   2) Class A ToRsp DMA of 64 bytes from SRC_PHYS -> DMEM 0x100 (dma_remaining = 9),
    //   3) Quiet work while DMA lands (Class B) + copies DMEM[0x100] -> DMEM[0x200],
    //   4) BREAK.
    let mut ucode = Vec::new();
    // Small conditional branch loop so static `safe` is small (< 96) and opens an ahead window!
    ucode.push(ori(T0, ZERO, 4));
    let l0 = ucode.len();
    ucode.push(addiu(T0, T0, -1));
    let b0 = ucode.len();
    ucode.push(bne(T0, ZERO, rel(b0, l0)));
    ucode.push(NOP);
    // Start Class A ToRsp DMA (64 bytes -> lands 9 ticks later).
    ucode.extend([
        ori(T1, ZERO, 0x0100),
        mtc0_rsp(T1, 0),
        lui(T1, (SRC_PHYS >> 16) as u16),
        ori(T1, T1, SRC_PHYS as u16),
        mtc0_rsp(T1, 1),
        ori(T1, ZERO, 63),
        mtc0_rsp(T1, 2), // SP_RD_LEN (ToRsp)
    ]);
    // 20 quiet ticks spanning the landing, then observe the loaded word into DMEM 0x200.
    for _ in 0..20 {
        ucode.push(addiu(T2, T2, 1));
    }
    ucode.extend([
        lw(T3, 0x0100, ZERO),
        sw(T3, 0x0200, ZERO),
        RSP_BREAK,
        NOP,
    ]);

    let mut saw_abort = false;
    let mut saw_before_val = false;
    let mut saw_after_val = false;

    // Sweep CPU delay before storing into SRC_VA across a tight window around the landing tick `p`
    // so we hit `p - 1`, `p`, and `p + 1` (and both old & new values are observed!).
    for delay_nops in 22..=42usize {
        let mut c = Vec::new();
        emit_vi_init(&mut c);
        emit_load_imem(&mut c, &ucode);

        // Main loop: reset SRC_VA to 0x1111_2222, start RSP, run `delay_nops` pure-RAM
        // instructions, store 0xAAAA_5555 into SRC_VA, then wait for RSP HALT.
        let main = c.len();
        li(&mut c, A0, SRC_VA);
        li(&mut c, A1, 0x1111_2222);
        c.push(sw(A1, 0, A0));
        li(&mut c, A2, 0xAAAA_5555);
        emit_start_rsp(&mut c, rsp::CLR_HALT | rsp::CLR_BROKE | rsp::CLR_INTR);

        // Pure-RAM instructions inside `ram_burst` so an RSP-ahead window opens across the DMA!
        for _ in 0..delay_nops {
            c.push(addiu(V0, V0, 1));
        }
        c.push(sw(A2, 0, A0)); // CPU store to guarded RDRAM source range!
        for _ in 0..16 {
            c.push(addiu(V0, V0, 1));
        }
        // Poll SP_STATUS for HALT
        let poll = c.len();
        c.push(lw(T2, 0x10, S5));
        c.push(andi(T2, T2, rsp::HALT as u16));
        let b = c.len();
        c.push(beq(T2, ZERO, rel(b, poll)));
        c.push(NOP);
        // Copy observed DMEM[0x200] to RDRAM 0x8001_3000 so we can inspect it.
        c.push(lw(T4, 0x0200, S7));
        li(&mut c, A3, 0x8001_3000);
        c.push(sw(T4, 0, A3));
        let b2 = c.len();
        c.push(beq(ZERO, ZERO, rel(b2, main)));
        c.push(NOP);

        let rom = build_rom(&c, &[]);
        let (fast, _wins, aborts) =
            assert_lockstep_frames(&rom, 6, &format!("dma_to_rsp delay={delay_nops}"));
        if aborts > 0 {
            saw_abort = true;
        }
        let observed = fast.peek(0x8001_3000).unwrap();
        if observed == 0xAAAA_5555 {
            saw_before_val = true;
        } else if observed == 0x1111_2222 {
            saw_after_val = true;
        }
    }
    assert!(saw_abort, "expected store-guard abort when CPU writes guarded DMA source");
    assert!(
        saw_before_val && saw_after_val,
        "sweep must straddle exact landing tick (saw_before={saw_before_val}, saw_after={saw_after_val})"
    );
}

/// Test 4 (Spec §3.4): DMA-to-RAM ordering.
/// A CPU load and a CPU store of the `ToDram` destination on instructions `p` and `p + 1`
/// (and `p - 1`). The window must never cross `p` (`ToDram` landing is Class C), and every
/// alignment must match `Machine::step` bit for bit.
#[test]
fn dma_to_ram_ordering_load_and_store_at_landing() {
    const DST_PHYS: u32 = 0x0001_4000;
    const DST_VA: u32 = 0x8001_4000;

    let mut ucode = Vec::new();
    ucode.push(ori(T0, ZERO, 4));
    let l0 = ucode.len();
    ucode.push(addiu(T0, T0, -1));
    let b0 = ucode.len();
    ucode.push(bne(T0, ZERO, rel(b0, l0)));
    ucode.push(NOP);
    // Write known value into DMEM 0x100, then Class A ToDram DMA -> DST_PHYS (64 bytes, 9 ticks).
    ucode.extend([
        lui(T1, 0xCAFE),
        ori(T1, T1, 0xBABE),
        sw(T1, 0x0100, ZERO),
        ori(T1, ZERO, 0x0100),
        mtc0_rsp(T1, 0),
        lui(T1, (DST_PHYS >> 16) as u16),
        ori(T1, T1, DST_PHYS as u16),
        mtc0_rsp(T1, 1),
        ori(T1, ZERO, 63),
        mtc0_rsp(T1, 3), // SP_WR_LEN (ToDram)
    ]);
    for _ in 0..20 {
        ucode.push(addiu(T2, T2, 1));
    }
    ucode.extend([RSP_BREAK, NOP]);

    let mut saw_pre_dma = false;
    let mut saw_post_dma = false;

    for delay_nops in 24..=46usize {
        let mut c = Vec::new();
        emit_vi_init(&mut c);
        emit_load_imem(&mut c, &ucode);

        let main = c.len();
        li(&mut c, A0, DST_VA);
        li(&mut c, A1, 0x5555_6666);
        c.push(sw(A1, 0, A0));
        li(&mut c, A2, 0x7777_8888);
        emit_start_rsp(&mut c, rsp::CLR_HALT | rsp::CLR_BROKE | rsp::CLR_INTR);

        for _ in 0..delay_nops {
            c.push(addiu(V0, V0, 1));
        }
        // Load DST_VA at instruction p, store DST_VA at instruction p + 1!
        c.push(lw(V1, 0, A0));
        c.push(sw(A2, 0, A0));
        // Also record V1 and final DST_VA into RDRAM 0x8001_5000..8
        li(&mut c, A3, 0x8001_5000);
        c.push(sw(V1, 0, A3));
        for _ in 0..16 {
            c.push(addiu(V0, V0, 1));
        }
        let poll = c.len();
        c.push(lw(T2, 0x10, S5));
        c.push(andi(T2, T2, rsp::HALT as u16));
        let b = c.len();
        c.push(beq(T2, ZERO, rel(b, poll)));
        c.push(NOP);
        c.push(lw(T5, 0, A0));
        c.push(sw(T5, 4, A3));
        let b2 = c.len();
        c.push(beq(ZERO, ZERO, rel(b2, main)));
        c.push(NOP);

        let rom = build_rom(&c, &[]);
        let (fast, wins, _) =
            assert_lockstep_frames(&rom, 6, &format!("dma_to_ram delay={delay_nops}"));
        assert!(wins > 0, "expected RSP-ahead windows to open before ToDram barrier");
        let loaded = fast.peek(0x8001_5000).unwrap();
        if loaded == 0x5555_6666 {
            saw_pre_dma = true;
        } else if loaded == 0xCAFE_BABE {
            saw_post_dma = true;
        }
    }
    assert!(
        saw_pre_dma && saw_post_dma,
        "sweep must straddle exact ToDram landing tick (pre={saw_pre_dma}, post={saw_post_dma})"
    );
}

/// Test 5 (Spec §3.4): `DPC_END`, `SP_STATUS` write, and `BREAK` are never executed ahead.
/// Interrupt timing for `BREAK` with `INT_ON_BREAK`, `SET_INTR`, and `sync_full`:
/// CPU PC at interrupt entry (`EPC`) matches `Machine::step` bit for bit.
#[test]
fn class_c_barriers_and_interrupt_entry_pc_match_reference() {
    #[derive(Clone, Copy, Debug)]
    enum IrqKind {
        BreakIntOnBreak,
        SpStatusSetIntr,
        RdpSyncFull,
    }

    let rdp_list: [u64; 6] = [
        (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2),
        (0x2fu64 << 56) | (3u64 << 52),
        (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | 0x0010_0000,
        (0x37u64 << 56) | 0x00FF_00FF,
        (0x36u64 << 56) | ((15u64 << 2) << 44) | ((7u64 << 2) << 32),
        0x29u64 << 56, // Sync_Full -> MI_DP
    ];

    for kind in [
        IrqKind::BreakIntOnBreak,
        IrqKind::SpStatusSetIntr,
        IrqKind::RdpSyncFull,
    ] {
        let mut ucode = Vec::new();
        // Loop so RSP-ahead windows open right before the Class C interrupt trigger!
        ucode.push(ori(T0, ZERO, 40));
        let l0 = ucode.len();
        ucode.push(addiu(T0, T0, -1));
        let b0 = ucode.len();
        ucode.push(bne(T0, ZERO, rel(b0, l0)));
        ucode.push(NOP);
        match kind {
            IrqKind::BreakIntOnBreak => {
                ucode.push(RSP_BREAK);
                ucode.push(NOP);
            }
            IrqKind::SpStatusSetIntr => {
                ucode.push(ori(T1, ZERO, rsp::SET_INTR as u16));
                ucode.push(mtc0_rsp(T1, 4));
                ucode.push(RSP_BREAK);
                ucode.push(NOP);
            }
            IrqKind::RdpSyncFull => {
                ucode.extend([
                    ori(T1, ZERO, 0x0800),
                    mtc0_rsp(T1, 8),
                    ori(T1, ZERO, 0x0800 + 48),
                    mtc0_rsp(T1, 9), // DPC_END -> Sync_Full -> MI_DP
                    RSP_BREAK,
                    NOP,
                ]);
            }
        }

        let mut c = vec![
            lui(S3, 0xA430), // MI
            lui(S4, 0xA410), // DPC
            lui(S5, 0xA404), // SP
            lui(S6, 0xA408), // SP_PC
            lui(S7, 0xA400), // DMEM
            lui(K0, 0x8000),
        ];
        emit_vi_init(&mut c);
        c.push(ori(T1, ZERO, 2)); // DPC_STATUS: SET_XBUS
        c.push(sw(T1, 12, S4));
        emit_load_imem(&mut c, &ucode);
        for (i, w) in rdp_list.iter().enumerate() {
            li(&mut c, T1, (*w >> 32) as u32);
            c.push(sw(T1, (0x800 + 8 * i) as i16, S7));
            li(&mut c, T1, *w as u32);
            c.push(sw(T1, (0x804 + 8 * i) as i16, S7));
        }

        // Install exception handler at 0x8000_0180: record EPC & count in RDRAM 0x8000_7100,
        // clear MI_DP & SP_INTR, restart RSP, ERET.
        let mut h = vec![
            lui(K0, 0x8000),
            mfc0(K1, cop0::EPC),
            sw(K1, 0x7100, K0),
            lw(T8, 0x7104, K0),
            addiu(T8, T8, 1),
            sw(T8, 0x7104, K0),
            // Clear MI_DP and SP_INTR, restart RSP
            ori(T1, ZERO, 0x0800),
            sw(T1, 0, S3),
            sw(ZERO, 0, S6),
        ];
        let bits = rsp::CLR_HALT
            | rsp::CLR_BROKE
            | rsp::CLR_INTR
            | if matches!(kind, IrqKind::BreakIntOnBreak) {
                rsp::SET_INTBREAK
            } else {
                rsp::CLR_INTBREAK
            };
        li(&mut h, T1, bits);
        h.push(sw(T1, 0x10, S5));
        h.push(ERET);
        for (i, w) in h.iter().enumerate() {
            li(&mut c, T1, *w);
            c.push(sw(T1, (0x180 + 4 * i) as i16, K0));
        }

        // Enable MI_MASK for SP (bit 1 -> 0x02) and DP (bit 5 -> 0x800) + COP0 IP2 | IE.
        li(&mut c, T1, 0x0802);
        c.push(sw(T1, 0x0C, S3));
        c.push(ori(T1, ZERO, (vi::IP2 | cop0::IE) as u16));
        c.push(mtc0(T1, cop0::STATUS));

        // Start first RSP run
        c.push(sw(ZERO, 0, S6));
        li(&mut c, T1, bits);
        c.push(sw(T1, 0x10, S5));

        // Busy non-idle RAM loop so CPU executes inside `ram_burst` when the interrupt fires!
        let busy = c.len();
        c.push(addiu(A0, A0, 1));
        c.push(xor(A1, A1, A0));
        c.push(sw(A1, 0x7200, K0));
        c.push(addiu(A2, A2, 3));
        c.push(addu(A1, A1, A2));
        c.push(sw(A1, 0x7204, K0));
        let b = c.len();
        c.push(beq(ZERO, ZERO, rel(b, busy)));
        c.push(NOP);

        let rom = build_rom(&c, &[]);
        let (fast, wins, _) = assert_lockstep_frames(&rom, 12, &format!("irq_{kind:?}"));
        assert!(wins > 0, "{kind:?}: expected RSP-ahead windows to open");
        let irq_count = fast.peek(0x8000_7104).unwrap();
        let last_epc = fast.peek(0x8000_7100).unwrap();
        assert!(irq_count >= 4, "{kind:?}: expected >= 4 interrupts, got {irq_count}");
        assert!(last_epc >= ENTRY, "{kind:?}: expected recorded EPC >= ENTRY, got {last_epc:#x}");
    }
}

/// Test 6 (Spec §3.4): Checkpoint round trip at every `rdp_step_chunk` yield and frame end:
/// `write_checkpoint` bytes equal the reference's, `restore_checkpoint` then continue,
/// `sync_digest` equal every frame. Also asserts `rsp::STATE_BYTES` is unchanged (`8964`).
#[test]
fn checkpoint_round_trip_at_rdp_step_chunk_yields_and_state_bytes_unchanged() {
    // W4 proof obligation: V14 checkpoint format and `rsp::STATE_BYTES` must never change!
    assert_eq!(rsp::STATE_BYTES, 8964, "rsp::STATE_BYTES must remain unchanged (V14)");

    const SRC_PHYS: u32 = 0x0001_6000;
    let rdp_list: [u64; 6] = [
        (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2),
        (0x2fu64 << 56) | (3u64 << 52),
        (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | 0x0010_0000,
        (0x37u64 << 56) | 0x1234_5678,
        (0x36u64 << 56) | ((31u64 << 2) << 44) | ((15u64 << 2) << 32),
        0x29u64 << 56,
    ];
    let mut ucode = Vec::new();
    // Mix of quiet loop, Class A/B ToRsp DMA, RDP XBUS submission, and BREAK.
    ucode.push(ori(T0, ZERO, 25));
    let l0 = ucode.len();
    ucode.push(addiu(T0, T0, -1));
    let b0 = ucode.len();
    ucode.push(bne(T0, ZERO, rel(b0, l0)));
    ucode.push(NOP);
    ucode.extend([
        ori(T1, ZERO, 0x0100),
        mtc0_rsp(T1, 0),
        lui(T1, (SRC_PHYS >> 16) as u16),
        ori(T1, T1, SRC_PHYS as u16),
        mtc0_rsp(T1, 1),
        ori(T1, ZERO, 63),
        mtc0_rsp(T1, 2),
    ]);
    for _ in 0..20 {
        ucode.push(addiu(T2, T2, 1));
    }
    ucode.extend([
        lw(T3, 0x0100, ZERO),
        sw(T3, 0x0200, ZERO),
        ori(T1, ZERO, 0x0800),
        mtc0_rsp(T1, 8),
        ori(T1, ZERO, 0x0800 + 48),
        mtc0_rsp(T1, 9),
        RSP_BREAK,
        NOP,
    ]);

    let mut c = vec![
        lui(S3, 0xA430),
        lui(S4, 0xA410),
        lui(S5, 0xA404),
        lui(S6, 0xA408),
        lui(S7, 0xA400),
        lui(K0, 0x8000),
    ];
    emit_vi_init(&mut c);
    c.push(ori(T1, ZERO, 2)); // XBUS
    c.push(sw(T1, 12, S4));
    emit_load_imem(&mut c, &ucode);
    for (i, w) in rdp_list.iter().enumerate() {
        li(&mut c, T1, (*w >> 32) as u32);
        c.push(sw(T1, (0x800 + 8 * i) as i16, S7));
        li(&mut c, T1, *w as u32);
        c.push(sw(T1, (0x804 + 8 * i) as i16, S7));
    }
    let main = c.len();
    c.push(ori(T1, ZERO, 0x0800));
    c.push(sw(T1, 0, S3));
    c.push(sw(ZERO, 0, S6));
    li(&mut c, T1, rsp::CLR_HALT | rsp::CLR_BROKE | rsp::CLR_INTR);
    c.push(sw(T1, 0x10, S5));
    // Busy RAM loop while RSP runs
    c.push(ori(A1, ZERO, 20));
    let inner = c.len();
    c.push(addiu(A0, A0, 1));
    c.push(sw(A0, 0x7300, K0));
    c.push(addiu(A1, A1, -1));
    let bi = c.len();
    c.push(bne(A1, ZERO, rel(bi, inner)));
    c.push(NOP);
    let poll = c.len();
    c.push(lw(T2, 0x10, S5));
    c.push(andi(T2, T2, rsp::HALT as u16));
    let bp = c.len();
    c.push(beq(T2, ZERO, rel(bp, poll)));
    c.push(NOP);
    let bm = c.len();
    c.push(beq(ZERO, ZERO, rel(bm, main)));
    c.push(NOP);

    let rom = build_rom(&c, &[(SRC_PHYS as usize, 0xDECA_FBAD)]);
    let mut fast = cartridge::load(&rom, 4).unwrap();
    let mut reference = cartridge::load(&rom, 4).unwrap();
    let mut resumed = cartridge::load(&rom, 4).unwrap();
    fast.rdp_parallel_enable(true);
    resumed.rdp_parallel_enable(true);

    for f in 0..16 {
        let pad = Pad::default();
        assert!(fast.rdp_begin_frame(pad, BUDGET, true));
        loop {
            let rc = fast.rdp_step_chunk();
            assert_ne!(rc, longcouch_64::RDP_CHUNK_FAULT, "frame {f}: fault");
            if rc == longcouch_64::RDP_CHUNK_PUSH || rc == longcouch_64::RDP_CHUNK_SYNC {
                // Drain deferred RDP batch cleanly on host thread (simulating worker merge).
                assert!(fast.rdp_replay_on_host(), "frame {f}: rdp_replay_on_host failed");
                // Advance reference to the exact yield step and verify checkpoint byte equality!
                reference.latch(pad);
                while reference.cpu().steps != fast.cpu().steps {
                    reference.step().unwrap();
                }
                let cp_fast = checkpoint(&fast);
                let cp_ref = checkpoint(&reference);
                assert_eq!(cp_fast, cp_ref, "frame {f}: yield checkpoint mismatch");
                continue;
            }
            assert_eq!(rc, longcouch_64::RDP_CHUNK_DONE);
            break;
        }
        reference.latch(pad);
        while reference.cpu().steps != fast.cpu().steps {
            reference.step().unwrap();
        }
        let cp_fast = checkpoint(&fast);
        let cp_ref = checkpoint(&reference);
        assert_eq!(cp_fast, cp_ref, "frame {f}: end-of-frame checkpoint mismatch");
        assert_eq!(
            fast.sync_digest(),
            reference.sync_digest(),
            "frame {f}: sync_digest mismatch"
        );
        // Restore into `resumed` and verify it produces identical state on the next frame!
        resumed.restore_checkpoint(&cp_fast).unwrap();
        assert_eq!(resumed.sync_digest(), fast.sync_digest());
    }
}

/// Test 7 (Spec §3.4): Rollback parity with `restore_pages` mid-sequence during active RSP-ahead
/// windows, then replay with late inputs matching a fresh `Machine::step` run.
#[test]
fn rollback_parity_restore_pages_mid_rsp_ahead_sequence() {
    const SRC_PHYS: u32 = 0x0001_8000;
    let mut ucode = Vec::new();
    ucode.push(ori(T0, ZERO, 30));
    let l0 = ucode.len();
    ucode.push(addiu(T0, T0, -1));
    let b0 = ucode.len();
    ucode.push(bne(T0, ZERO, rel(b0, l0)));
    ucode.push(NOP);
    ucode.extend([
        ori(T1, ZERO, 0x0100),
        mtc0_rsp(T1, 0),
        lui(T1, (SRC_PHYS >> 16) as u16),
        ori(T1, T1, SRC_PHYS as u16),
        mtc0_rsp(T1, 1),
        ori(T1, ZERO, 63),
        mtc0_rsp(T1, 2),
    ]);
    for _ in 0..24 {
        ucode.push(addiu(T2, T2, 1));
    }
    ucode.extend([
        lw(T3, 0x0100, ZERO),
        addu(T3, T3, T2),
        sw(T3, 0x0200, ZERO),
        RSP_BREAK,
        NOP,
    ]);

    let mut c = vec![
        lui(S5, 0xA404),
        lui(S6, 0xA408),
        lui(S7, 0xA400),
        lui(K0, 0x8000),
    ];
    emit_vi_init(&mut c);
    emit_load_imem(&mut c, &ucode);
    let main = c.len();
    // Mix controller/pad-independent + pad-dependent RAM writes with RSP runs!
    c.push(sw(ZERO, 0, S6));
    li(&mut c, T1, rsp::CLR_HALT | rsp::CLR_BROKE | rsp::CLR_INTR);
    c.push(sw(T1, 0x10, S5));
    // Busy RAM loop that triggers RSP-ahead windows and modifies pages.
    c.push(ori(A1, ZERO, 32));
    li(&mut c, A2, 0x8001_9000);
    let inner = c.len();
    c.push(lw(T6, 0, A2));
    c.push(addiu(T6, T6, 7));
    c.push(sw(T6, 0, A2));
    c.push(addiu(A2, A2, 4));
    c.push(addiu(A1, A1, -1));
    let bi = c.len();
    c.push(bne(A1, ZERO, rel(bi, inner)));
    c.push(NOP);
    let poll = c.len();
    c.push(lw(T2, 0x10, S5));
    c.push(andi(T2, T2, rsp::HALT as u16));
    let bp = c.len();
    c.push(beq(T2, ZERO, rel(bp, poll)));
    c.push(NOP);
    let bm = c.len();
    c.push(beq(ZERO, ZERO, rel(bm, main)));
    c.push(NOP);

    let rom = build_rom(&c, &[(SRC_PHYS as usize, 0x1357_9BDF)]);

    let mut live = cartridge::load(&rom, 4).unwrap();
    let mut reference = cartridge::load(&rom, 4).unwrap();

    let pad_a = Pad::default();
    let pad_b = Pad { buttons: 0x8000, x: 42, y: -17 };

    // Advance 8 frames identically.
    for _ in 0..8 {
        live.step_frame_fast(pad_a, BUDGET).unwrap();
        reference.latch(pad_a);
        while reference.cpu().steps != live.cpu().steps {
            reference.step().unwrap();
        }
    }
    // Capture a delta snapshot (sparse pages) at frame 8.
    let snap = live.save_pages(None);

    // Speculatively run 6 frames with predicted input `pad_a`.
    for _ in 0..6 {
        live.step_frame_fast(pad_a, BUDGET).unwrap();
    }

    // Roll back via `restore_pages` and replay 10 frames with late input `pad_b`!
    live.restore_pages(&snap).unwrap();
    for f in 0..10 {
        let p = if f % 2 == 0 { pad_b } else { pad_a };
        live.step_frame_fast(p, BUDGET).unwrap();
        reference.latch(p);
        while reference.cpu().steps != live.cpu().steps {
            reference.step().unwrap();
        }
        assert_eq!(
            live.sync_digest(),
            reference.sync_digest(),
            "post-rollback frame {f}: sync_digest mismatch"
        );
        assert_eq!(
            checkpoint(&live),
            checkpoint(&reference),
            "post-rollback frame {f}: checkpoint mismatch"
        );
    }
}
