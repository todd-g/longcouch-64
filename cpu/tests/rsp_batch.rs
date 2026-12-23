//! CPU and RSP running together: the fast paths that run quiet RSP ticks in
//! batches (idle folding beside the RSP, the CPU/RSP burst) against a plain
//! `step()` reference.
//!
//! One RSP microcode runs over and over: vector multiplies and loads/stores,
//! DMEM stores the CPU may poll, MFC0 polls of SP and DPC status, a two-slot
//! SP DMA queue, an XBUS RDP list that draws into RDRAM, the semaphore, a
//! signal bit and BREAK. The CPU waits for it in several ways (polling
//! SP_STATUS, DMEM, RDRAM the RDP writes, SP_PC; a pure spin with an MI_SP
//! interrupt handler; a busy RAM loop that is never idle), and a variant
//! makes the RSP fault on a chosen run. Every frame, `step_frame_fast`,
//! `step_frame`, a `step()` loop and a machine restored from the fast one's
//! checkpoint (taken mid-RSP) must agree bit for bit.

use longcouch_64::{asm::*, cartridge, cop0, rsp, vi, Fault, Machine, Pad};

const ENTRY: u32 = 0x8000_1000;
/// RDRAM the RSP's DMA reads from (seeded by the ROM, scribbled on by the CPU).
const DMA_SRC: u32 = 0x9000;
/// RSP loop iterations per run: a run spans several short VI frames.
const ITER: u16 = 150;
const BUDGET: u64 = 8_000_000;

fn rel(from: usize, to: usize) -> i16 {
    (to as isize - from as isize - 1) as i16
}

fn li(code: &mut Vec<u32>, r: u32, v: u32) {
    code.push(lui(r, (v >> 16) as u16));
    code.push(ori(r, r, v as u16));
}

fn vop(funct: u32, vd: u32, vs: u32, vt: u32, e: u32) -> u32 {
    0x12 << 26 | 1 << 25 | e << 21 | vt << 16 | vs << 11 | vd << 6 | funct
}
fn lwc2(op: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
    0x32 << 26 | base << 21 | vt << 16 | op << 11 | e << 7 | (off as u32 & 0x7F)
}
fn swc2(op: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
    0x3A << 26 | base << 21 | vt << 16 | op << 11 | e << 7 | (off as u32 & 0x7F)
}
fn mfc0_rsp(rt: u32, rd: u32) -> u32 {
    0x10 << 26 | rt << 16 | rd << 11
}
fn mtc0_rsp(rt: u32, rd: u32) -> u32 {
    0x10 << 26 | 4 << 21 | rt << 16 | rd << 11
}
const BREAK: u32 = 0x0D;
/// A vector op this core refuses (VRNDN): an RSP fault.
const UNSUPPORTED: u32 = 0x12 << 26 | 1 << 25 | 0x0A;

/// RDP list at DMEM 0x800: fill a 32x8 rectangle at RDRAM 0x10_0000 with
/// the fill color the RSP patches in (word at DMEM 0x81C), then Sync_Full.
fn rdp_list() -> [u64; 6] {
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c_img = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | 0x0010_0000;
    let set_fill = 0x37u64 << 56;
    let fill_rect = (0x36u64 << 56) | ((31u64 << 2) << 44) | ((7u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    [set_scissor, mode_fill, set_c_img, set_fill, fill_rect, sync_full]
}

/// `spin`: start with a 3-instruction countdown loop at IMEM 0x4..0xC.
fn microcode(spin: bool) -> Vec<u32> {
    let mut c = vec![];
    if spin {
        c.extend([ori(T9, ZERO, 200), addiu(T9, T9, -1), bne(T9, ZERO, -2), NOP]);
    }
    c.extend([
        lw(S1, 0x300, ZERO), // run counter
        addiu(S1, S1, 1),
        sw(S1, 0x300, ZERO),
        ori(T0, ZERO, ITER),
        ori(S0, ZERO, 0x40),
    ]);
    let top = c.len();
    c.extend([
        vop(0x00, 1, 2, 3, 0),   // VMULF v1, v2, v3
        vop(0x08, 4, 1, 2, 9),   // VMACF v4, v1, v2[1]
        vop(0x10, 5, 4, 1, 0),   // VADD v5, v4, v1
        lwc2(4, 2, 0, 0, S0),    // LQV v2, 0(s0)
        swc2(4, 5, 0, 1, S0),    // SQV v5, 16(s0): a DMEM store
        vop(0x04, 3, 5, 2, 4),   // VMUDL v3, v5, v2[0q]
        mfc0_rsp(T1, 4),         // SP_STATUS
        mfc0_rsp(T2, 6),         // DMA_BUSY
        mfc0_rsp(T3, 11),        // DPC_STATUS
        addiu(T0, T0, -1),
        sw(T0, 0x100, ZERO),     // countdown the CPU may poll
    ]);
    let b = c.len();
    c.push(bne(T0, ZERO, rel(b, top)));
    c.push(NOP);
    // SP DMA: DMEM 0x40 -> RDRAM 0x8000 (32 bytes), then queue RDRAM DMA_SRC -> DMEM 0x40 (256 bytes).
    c.extend([
        ori(T4, ZERO, 0x40),
        mtc0_rsp(T4, 0),
        ori(T4, ZERO, 0x8000),
        mtc0_rsp(T4, 1),
        ori(T4, ZERO, 31),
        mtc0_rsp(T4, 3),
        ori(T4, ZERO, 0x40),
        mtc0_rsp(T4, 0),
        ori(T4, ZERO, DMA_SRC as u16),
        mtc0_rsp(T4, 1),
        ori(T4, ZERO, 255),
        mtc0_rsp(T4, 2),
    ]);
    // Fault on the run DMEM 0x304 names, with both transfers in flight.
    c.push(lw(T4, 0x304, ZERO));
    let b = c.len();
    c.push(bne(T4, S1, rel(b, b + 3)));
    c.push(NOP);
    c.push(UNSUPPORTED);
    let wait = c.len();
    c.push(mfc0_rsp(T1, 6));
    c.push(bne(T1, ZERO, rel(wait + 1, wait)));
    c.push(NOP);
    // XBUS RDP list with this run's color.
    c.extend([
        sw(S1, 0x81C, ZERO),
        ori(T4, ZERO, 0x800),
        mtc0_rsp(T4, 8),
        ori(T4, ZERO, 0x800 + 48),
        mtc0_rsp(T4, 9),
        mfc0_rsp(T5, 7), // take the semaphore
        mtc0_rsp(ZERO, 7),
        ori(T4, ZERO, rsp::set_sig(0) as u16),
        mtc0_rsp(T4, 4),
        BREAK,
        NOP,
    ]);
    c
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Wait {
    /// Poll SP_STATUS for HALT.
    Status,
    /// Poll the RSP's countdown in DMEM, then SP_STATUS.
    Dmem,
    /// Poll the RDRAM word the RDP's fill writes, then SP_STATUS.
    Ram,
    /// Wait for SP_PC (which every RSP instruction moves) to leave the
    /// microcode's opening spin, then poll SP_STATUS. The 6-instruction loop
    /// over the 3-instruction spin repeats exactly, so only the rule that
    /// nothing folds beside the RSP when SP_PC is read keeps it exact.
    SpPc,
    /// Spin; an MI_SP interrupt handler restarts the RSP.
    Interrupt,
    /// A RAM checksum loop (stores, never idle) between SP_STATUS checks.
    Busy,
    /// A linear-counter delay loop (`addiu v0, v0, 4; bne v0, v1, -2; nop`)
    /// folding beside the active RSP between SP_STATUS checks.
    Counter,
}

fn start_bits(wait: Wait) -> u32 {
    rsp::CLR_HALT
        | rsp::CLR_BROKE
        | rsp::CLR_INTR
        | rsp::clr_sig(0)
        | if wait == Wait::Interrupt {
            rsp::SET_INTBREAK
        } else {
            rsp::CLR_INTBREAK
        }
}

/// Registers: S3 = MI, S4 = DPC, S5 = SP regs, S6 = SP_PC, S7 = DMEM.
fn restart(code: &mut Vec<u32>, wait: Wait, count_reg_base: u32) {
    // Count runs in RDRAM 0x7000.
    code.push(lw(T8, 0x7000, count_reg_base));
    code.push(addiu(T8, T8, 1));
    code.push(sw(T8, 0x7000, count_reg_base));
    if wait == Wait::Dmem {
        code.push(ori(T1, ZERO, 1));
        code.push(sw(T1, 0x100, S7));
    }
    // Acknowledge MI_DP from the RDP's Sync_Full.
    code.push(ori(T1, ZERO, 0x800)); // MI_MODE CLEAR_DP
    code.push(sw(T1, 0, S3));
    code.push(sw(ZERO, 0, S6)); // SP_PC = 0
    li(code, T1, start_bits(wait));
    code.push(sw(T1, 0x10, S5));
}

fn rom(wait: Wait, fault_run: u32) -> Vec<u8> {
    let mut c = vec![
        lui(S3, 0xA430),
        lui(S4, 0xA410),
        lui(S5, 0xA404),
        lui(S6, 0xA408),
        lui(S7, 0xA400),
        lui(K0, 0x8000),
    ];
    // VI: 64 steps a line, 18 lines a frame, a small window.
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
        li(&mut c, T2, v);
        c.push(sw(T2, off, T0));
    }
    c.push(ori(T1, ZERO, 2)); // DPC_STATUS: SET_XBUS
    c.push(sw(T1, 12, S4));
    for (i, w) in microcode(wait == Wait::SpPc).into_iter().enumerate() {
        li(&mut c, T1, w);
        c.push(sw(T1, (0x1000 + 4 * i) as i16, S7));
    }
    for (i, w) in rdp_list().into_iter().enumerate() {
        li(&mut c, T1, (w >> 32) as u32);
        c.push(sw(T1, (0x800 + 8 * i) as i16, S7));
        li(&mut c, T1, w as u32);
        c.push(sw(T1, (0x804 + 8 * i) as i16, S7));
    }
    c.push(ori(T1, ZERO, fault_run as u16));
    c.push(sw(T1, 0x304, S7));
    if wait == Wait::Interrupt {
        let handler = {
            // `restart` uses the prologue's S3/S5/S6/S7 and clobbers T1/T8,
            // which the interrupted spin never reads.
            let mut h = vec![lui(K0, 0x8000)];
            restart(&mut h, wait, K0);
            h.push(ERET);
            h
        };
        for (i, w) in handler.into_iter().enumerate() {
            li(&mut c, T1, w);
            c.push(sw(T1, (0x180 + 4 * i) as i16, K0));
        }
        c.push(ori(T1, ZERO, 2)); // MI_MASK: set SP
        c.push(sw(T1, 0x0C, S3));
        c.push(ori(T1, ZERO, (vi::IP2 | cop0::IE) as u16));
        c.push(mtc0(T1, cop0::STATUS));
    }
    restart(&mut c, wait, K0);
    c.push(lui(T6, 0xA010));
    let main = c.len();
    let poll_status = |c: &mut Vec<u32>| {
        let at = c.len();
        c.push(lw(T2, 0x10, S5));
        c.push(andi(T2, T2, rsp::HALT as u16));
        let b = c.len();
        c.push(beq(T2, ZERO, rel(b, at)));
        c.push(NOP);
    };
    match wait {
        Wait::Status => poll_status(&mut c),
        Wait::Dmem => {
            let at = c.len();
            c.push(lw(T2, 0x100, S7));
            c.push(bne(T2, ZERO, rel(at + 1, at)));
            c.push(NOP);
            poll_status(&mut c);
        }
        Wait::Ram => {
            let at = c.len();
            c.push(lw(T2, 0, T6));
            c.push(addu(T2, T2, ZERO));
            c.push(beq(T2, T3, rel(at + 2, at)));
            c.push(NOP);
            c.push(or(T3, T2, ZERO));
            poll_status(&mut c);
        }
        Wait::SpPc => {
            let at = c.len();
            c.push(lw(T7, 0, S6));
            c.push(0x2C00_0000 | T7 << 21 | T2 << 16 | 0x10); // sltiu t2, t7, 0x10
            c.push(NOP);
            c.push(NOP);
            c.push(bne(T2, ZERO, rel(at + 4, at)));
            c.push(NOP);
            // Count the iterations that saw the spin.
            c.push(addiu(V0, V0, 1));
            poll_status(&mut c);
        }
        Wait::Interrupt => {
            let at = c.len();
            c.push(beq(ZERO, ZERO, rel(at, at)));
            c.push(NOP);
        }
        Wait::Busy => {
            let outer = c.len();
            c.push(ori(A1, ZERO, 48));
            li(&mut c, A0, 0x8000_0000 | DMA_SRC);
            let inner = c.len();
            c.extend([
                lw(T7, 0, A0),
                addu(V1, V1, T7),
                xor(T7, T7, V1),
                sw(T7, 0, A0),
                addiu(A0, A0, 4),
                addiu(A1, A1, -1),
            ]);
            let b = c.len();
            c.push(bne(A1, ZERO, rel(b, inner)));
            c.push(NOP);
            c.push(lw(T2, 0x10, S5));
            c.push(andi(T2, T2, rsp::HALT as u16));
            let b = c.len();
            c.push(beq(T2, ZERO, rel(b, outer)));
            c.push(NOP);
        }
        Wait::Counter => {
            let outer = c.len();
            c.push(ori(V0, ZERO, 0));
            c.push(ori(V1, ZERO, 1200));
            let inner = c.len();
            c.push(addiu(V0, V0, 4));
            let b = c.len();
            c.push(bne(V0, V1, rel(b, inner)));
            c.push(NOP);
            c.push(lw(T2, 0x10, S5));
            c.push(andi(T2, T2, rsp::HALT as u16));
            let b = c.len();
            c.push(beq(T2, ZERO, rel(b, outer)));
            c.push(NOP);
        }
    }
    if wait != Wait::Interrupt {
        restart(&mut c, wait, K0);
        let b = c.len();
        c.push(beq(ZERO, ZERO, rel(b, main)));
        c.push(NOP);
    }

    let mut rom = vec![0u8; 0x1000 + (1 << 20)];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&ENTRY.to_be_bytes());
    for (i, w) in c.iter().enumerate() {
        rom[0x1000 + 4 * i..0x1000 + 4 * i + 4].copy_from_slice(&w.to_be_bytes());
    }
    // Seed the DMA source with varied halfwords (RDRAM DMA_SRC = payload + 0x8000).
    let mut x = 0x1234_5678u32;
    for i in 0..256 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let at = 0x1000 + (DMA_SRC as usize - 0x1000) + i;
        rom[at] = x as u8;
    }
    rom
}

fn checkpoint(m: &Machine) -> Vec<u8> {
    let mut b = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut b).unwrap();
    b
}

/// `restored`: `b` was restored from a checkpoint this frame, so its last
/// scanout was cleared (and a frame that faults never reaches the next one).
fn assert_identical(a: &Machine, b: &Machine, ctx: &str, restored: Option<bool>) {
    assert_eq!(a.fault(), b.fault(), "fault: {ctx}");
    assert_eq!(a.rsp_fault(), b.rsp_fault(), "rsp fault: {ctx}");
    assert_eq!(a.cpu(), b.cpu(), "cpu: {ctx}");
    assert_eq!(a.digest(), b.digest(), "digest: {ctx}");
    assert!(checkpoint(a) == checkpoint(b), "checkpoint bytes: {ctx}");
    assert!(a.snapshot() == b.snapshot(), "snapshot: {ctx}");
    let picture = restored.unwrap_or(true);
    if picture {
        let pa = a.picture().map(|p| p.hash());
        let pb = b.picture().map(|p| p.hash());
        assert_eq!(pa, pb, "picture: {ctx}");
    }
}

struct Run {
    frames: usize,
    /// Fast-path frames the RSP was running at the frame's end.
    mid_rsp_ends: usize,
    fault: Option<Fault>,
}

/// Run `frames` frames four ways and compare after each.
fn lockstep(rom: &[u8], frames: usize, label: &str) -> Run {
    let mut fast = cartridge::load(rom, 4).unwrap();
    let mut slow = cartridge::load(rom, 4).unwrap();
    let mut reference = cartridge::load(rom, 4).unwrap();
    let mut resumed = cartridge::load(rom, 4).unwrap();
    let mut run = Run {
        frames: 0,
        mid_rsp_ends: 0,
        fault: None,
    };
    for f in 0..frames {
        let ctx = format!("{label} frame {f}");
        let pad = Pad::default();
        resumed.restore_checkpoint(&checkpoint(&fast)).unwrap();
        let rf = fast.step_frame_fast(pad, BUDGET);
        let rs = slow.step_frame(pad, BUDGET);
        let rr = resumed.step_frame_fast(pad, BUDGET);
        assert_eq!(rf, rs, "{ctx}: fast vs step_frame");
        assert_eq!(rf, rr, "{ctx}: fast vs restored");
        reference.latch(pad);
        while reference.cpu().steps != fast.cpu().steps {
            if reference.step().is_err() {
                break;
            }
        }
        assert_identical(&fast, &slow, &format!("{ctx} (step_frame)"), None);
        assert_identical(&fast, &reference, &format!("{ctx} (step)"), None);
        assert_identical(&fast, &resumed, &format!("{ctx} (restored)"), Some(rf.is_ok()));
        let (pf, ps) = (fast.frame_profile(), slow.frame_profile());
        assert_eq!(
            (pf.cpu_steps, pf.rsp_steps, pf.sp_dmas, pf.rdp_lists, pf.vi_scans),
            (ps.cpu_steps, ps.rsp_steps, ps.sp_dmas, ps.rdp_lists, ps.vi_scans),
            "{ctx}: profile counters"
        );
        if let Err(e) = rf {
            run.fault = Some(e);
            break;
        }
        run.frames += 1;
        if fast.device_peek(rsp::SP_STATUS).unwrap() & rsp::HALT == 0 {
            run.mid_rsp_ends += 1;
        }
    }
    run
}

fn runs_completed(rom: &[u8], frames: usize) -> u32 {
    let mut m = cartridge::load(rom, 4).unwrap();
    for _ in 0..frames {
        m.step_frame_fast(Pad::default(), BUDGET).unwrap();
    }
    m.peek(0x8000_7000).unwrap()
}

#[test]
fn every_wait_style_matches_single_stepping() {
    for wait in [
        Wait::Status,
        Wait::Dmem,
        Wait::Ram,
        Wait::SpPc,
        Wait::Interrupt,
        Wait::Busy,
        Wait::Counter,
    ] {
        let rom = rom(wait, 0);
        let run = lockstep(&rom, 40, &format!("{wait:?}"));
        assert_eq!(run.fault, None, "{wait:?}");
        assert!(run.mid_rsp_ends >= 10, "{wait:?}: frames should end mid-RSP");
        // The microcode really runs end to end, repeatedly: DMA, XBUS and BREAK included.
        assert!(runs_completed(&rom, 40) >= 4, "{wait:?}: too few RSP runs");
    }
}

#[test]
fn rdp_fill_from_xbus_lands_and_is_polled() {
    let rom = rom(Wait::Ram, 0);
    let mut m = cartridge::load(&rom, 4).unwrap();
    for _ in 0..40 {
        m.step_frame_fast(Pad::default(), BUDGET).unwrap();
    }
    let runs = m.peek(0x8000_7000).unwrap();
    assert!(runs >= 4);
    // The fill color is the RSP's run counter (DMEM 0x300), which a run
    // bumps at its start and draws at its end.
    let counter = m.peek(0xA400_0300).unwrap();
    let pixel = m.peek(0x8010_0000).unwrap();
    assert!(pixel != 0 && (pixel == counter || pixel + 1 == counter), "{pixel} vs {counter}");
}

#[test]
fn rsp_faults_mid_batch_exactly_like_single_stepping() {
    for wait in [
        Wait::Status,
        Wait::Dmem,
        Wait::Interrupt,
        Wait::Busy,
        Wait::Ram,
        Wait::Counter,
    ] {
        for fault_run in 1..=3 {
            let rom = rom(wait, fault_run);
            let run = lockstep(&rom, 60, &format!("{wait:?} fault on run {fault_run}"));
            match run.fault {
                Some(Fault::Rsp {
                    fault: longcouch_64::rsp::RspFault::Unimplemented { instr, .. },
                    ..
                }) => assert_eq!(instr, UNSUPPORTED),
                other => panic!("{wait:?}/{fault_run}: expected an RSP fault, got {other:?}"),
            }
        }
    }
}

#[test]
fn rsp_fault_lands_at_every_loop_position() {
    // Each extra RSP loop iteration (13 instructions) moves the fault 13
    // steps later, so over 9 counts the step it ends falls on every
    // instruction of the CPU's 4-instruction poll loop and the busy loop's 8.
    for wait in [Wait::Status, Wait::Busy, Wait::Counter] {
        for pad in 0..9u16 {
            let mut rom = rom(wait, 1);
            let at = find_word(&rom, ori(T0, ZERO, ITER));
            let patched = ori(T1, T1, ori(T0, ZERO, ITER + pad) as u16);
            rom[at..at + 4].copy_from_slice(&patched.to_be_bytes());
            let run = lockstep(&rom, 60, &format!("{wait:?} pad {pad}"));
            assert!(
                matches!(
                    run.fault,
                    Some(Fault::Rsp {
                        fault: longcouch_64::rsp::RspFault::Unimplemented { .. },
                        ..
                    })
                ),
                "{wait:?} pad {pad}"
            );
        }
    }
}

/// Byte offset in `rom` of the CPU's `ori t1, t1, lo` that loads `word`'s low half
/// right after a `lui t1, hi` of its high half.
fn find_word(rom: &[u8], word: u32) -> usize {
    let hi = lui(T1, (word >> 16) as u16).to_be_bytes();
    let lo = ori(T1, T1, word as u16).to_be_bytes();
    (0x1000..rom.len() - 8)
        .step_by(4)
        .find(|&at| rom[at..at + 4] == hi && rom[at + 4..at + 8] == lo)
        .map(|at| at + 4)
        .expect("microcode word in the CPU's copy loop")
}


/// A real game, when one is supplied: `OC_PARITY_ROM=<path.z64>` (and
/// optionally `OC_PARITY_FRAMES`, default 120). Each frame of
/// `step_frame_fast` must match `step_frame` and a `step()` loop, and a
/// checkpoint from the fast machine must resume identically. Nothing runs
/// (and the test passes) without the variable.
#[test]
fn commercial_rom_matches_single_stepping_when_supplied() {
    let Ok(path) = std::env::var("OC_PARITY_ROM") else {
        return;
    };
    let frames = std::env::var("OC_PARITY_FRAMES")
        .ok()
        .and_then(|f| f.parse().ok())
        .unwrap_or(120);
    let rom = std::fs::read(path).expect("OC_PARITY_ROM");
    let run = lockstep(&rom, frames, "OC_PARITY_ROM");
    assert_eq!(run.fault, None);
    assert_eq!(run.frames, frames);
}
