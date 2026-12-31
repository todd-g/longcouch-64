//! Seeded deterministic differential fuzzing & reliability stress suite for Long Couch 64.
//!
//! Covers:
//! 1. VR4300 fast/burst/JIT vs single-step interpreter across self-modifying delay slots,
//!    branch-likely annulment with FPU/muldiv/stores, 64-bit shifts, XKPHYS, and exact
//!    timer/VI delay-slot interrupt boundaries (`LLP 0001#d1`, `LLP 0002#d1-d4`).
//! 2. COP1 FPU rounding modes (`RN`/`RZ`/`RP`/`RM`) + `FR=0/1` + NaN/subnormal/overflow edges
//!    comparing fast vs reference stepping and checkpoint serialization (`LLP 0002#d4`).
//! 3. VR4300 TLB partial/unaligned (`LWL`/`LWR`/`SWL`/`SWR`/`LDL`/`LDR`/`SDL`/`SDR` across
//!    4 KiB page boundaries), mixed page sizes, ASID switches, Global bit, and selective
//!    invalidation (`LLP 0002#d1`).
//! 4. RSP quiet-batch / JIT vs single-step interpreter across all vector ALU/clip/select/div/
//!    load/store ops, DMEM `0xFFC..0x004` wraparound, speculative `run_quiet_lead` early-exit
//!    rollback, and mid-frame IMEM swap + restore cache invalidation (`LLP 0003#d1-d5`).
//! 5. Rollback & `DirtyHistory` delta-restore fuzz across depths 1..=32, non-contiguous restores,
//!    sparse/dense CPU/DMA/RDP writes, unaligned/code-page `patch_ram`, Rumble Pak mask state,
//!    and V14 checkpoint round-trips vs a full-copy oracle (`LLP 0006#d1-d6`).
//! 6. Software RDP parallel-band (`RdpWorker` 1, 2, 3, 4 workers) vs single-threaded parity fuzz
//!    across 1-cycle, 2-cycle, Z-buffered, XLU, fog, alpha compare, AA, scissor clips, FillRect,
//!    TexRect/Flip, Copy, LoadTile/LoadBlock/LoadTLUT, and 16bpp/32bpp targets (`LLP 0004#d1-d7`).

use longcouch_64::{asm::*, cartridge, cop0, fpu, rdp, rsp, tlb, vi, Machine, Pad};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }
    fn pad(&mut self) -> Pad {
        let w = self.next_u32();
        Pad {
            buttons: (w >> 16) as u16,
            x: (w >> 8) as i8,
            y: w as i8,
        }
    }
}

const ENTRY: u32 = 0x8000_0400;

fn build_cart(code: &[u32]) -> Vec<u8> {
    let mut rom = vec![0u8; 0x10_1000];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&ENTRY.to_be_bytes());
    for (i, w) in code.iter().enumerate() {
        let at = 0x1000 + i * 4;
        rom[at..at + 4].copy_from_slice(&w.to_be_bytes());
    }
    rom
}

fn li(code: &mut Vec<u32>, r: u32, v: u32) {
    code.push(lui(r, (v >> 16) as u16));
    code.push(ori(r, r, v as u16));
}

fn rel(from: usize, to: usize) -> i16 {
    (to as isize - from as isize - 1) as i16
}

fn lwl(rt: u32, off: i16, base: u32) -> u32 {
    (34 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn lwr(rt: u32, off: i16, base: u32) -> u32 {
    (38 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn swl(rt: u32, off: i16, base: u32) -> u32 {
    (42 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn swr(rt: u32, off: i16, base: u32) -> u32 {
    (46 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn ldl(rt: u32, off: i16, base: u32) -> u32 {
    (26 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn ldr(rt: u32, off: i16, base: u32) -> u32 {
    (27 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn sdl(rt: u32, off: i16, base: u32) -> u32 {
    (44 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn sdr(rt: u32, off: i16, base: u32) -> u32 {
    (45 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32)
}
fn dmtc0(rt: u32, rd: u32) -> u32 {
    (16 << 26) | (5 << 21) | (rt << 16) | (rd << 11)
}
fn tlbr() -> u32 {
    (16 << 26) | (16 << 21) | 1
}
fn tlbwi() -> u32 {
    (16 << 26) | (16 << 21) | 2
}
fn tlbwr() -> u32 {
    (16 << 26) | (16 << 21) | 6
}
fn tlbp() -> u32 {
    (16 << 26) | (16 << 21) | 8
}
fn mfc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (0 << 21) | (rt << 16) | (fs << 11)
}
fn dmfc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (1 << 21) | (rt << 16) | (fs << 11)
}
fn cfc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (2 << 21) | (rt << 16) | (fs << 11)
}
fn mtc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (4 << 21) | (rt << 16) | (fs << 11)
}
fn dmtc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (5 << 21) | (rt << 16) | (fs << 11)
}
fn ctc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (6 << 21) | (rt << 16) | (fs << 11)
}
fn fp_op(fmt: u32, ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
    (17 << 26) | (fmt << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
}
fn bc1(nd: u32, tf: u32, off: i16) -> u32 {
    (17 << 26) | (8 << 21) | ((nd << 1 | tf) << 16) | (off as u16 as u32)
}
fn vop(funct: u32, vd: u32, vs: u32, vt: u32, e: u32) -> u32 {
    (0x12 << 26) | (1 << 25) | (e << 21) | (vt << 16) | (vs << 11) | (vd << 6) | funct
}
fn lwc2(op: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
    (0x32 << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | (off as u32 & 0x7f)
}
fn swc2(op: u32, vt: u32, e: u32, off: i32, base: u32) -> u32 {
    (0x3a << 26) | (base << 21) | (vt << 16) | (op << 11) | (e << 7) | (off as u32 & 0x7f)
}

fn push_short_vi_setup(code: &mut Vec<u32>, h_sync: u32, v_sync: u32) {
    code.push(lui(T0, 0xA440));
    for (off, val) in [
        (0x00, 0x0002),       // VI_CTRL = RGBA5551
        (0x04, 0x0010_0000),  // VI_ORIGIN
        (0x08, 32),           // VI_WIDTH
        (0x0c, v_sync - 2),   // VI_INTR
        (0x18, v_sync),       // VI_V_SYNC
        (0x1c, h_sync),       // VI_H_SYNC
        (0x24, 32),           // VI_H_VIDEO = 0..32
        (0x28, 32),           // VI_V_VIDEO = 0..32 (16 lines)
        (0x30, 0x0400),       // VI_X_SCALE
        (0x34, 0x0400),       // VI_Y_SCALE
    ] {
        li(code, T1, val);
        code.push(sw(T1, off, T0));
    }
}

fn push_wait_vi(code: &mut Vec<u32>) {
    code.push(lui(T0, 0xA430)); // MI
    let wait = code.len();
    code.push(lw(T1, 8, T0)); // MI_INTERRUPT
    code.push(andi(T1, T1, vi::MI_VI as u16));
    code.push(beq(T1, ZERO, rel(code.len(), wait)));
    code.push(NOP);
    code.push(lui(T0, 0xA440));
    code.push(sw(ZERO, 0x10, T0)); // ack VI_V_CURRENT
}

fn assert_machines_identical(a: &Machine, b: &Machine, ctx: &str) {
    assert_eq!(a.fault(), b.fault(), "fault mismatch: {ctx}");
    assert_eq!(a.unsupported(), b.unsupported(), "unsupported mismatch: {ctx}");
    assert_eq!(a.digest(), b.digest(), "digest mismatch: {ctx}");
    assert_eq!(a.sync_digest(), b.sync_digest(), "sync_digest mismatch: {ctx}");
    assert_eq!(a.snapshot(), b.snapshot(), "snapshot mismatch: {ctx}");
    let mut ca = vec![0u8; a.checkpoint_size()];
    let mut cb = vec![0u8; b.checkpoint_size()];
    a.write_checkpoint(&mut ca).unwrap();
    b.write_checkpoint(&mut cb).unwrap();
    assert_eq!(ca, cb, "V14 checkpoint bytes mismatch: {ctx}");
}

/// Step `m` one single-step instruction at a time until `m.cpu().steps == target_steps`
/// (pure reference oracle matching `step_frame` even when interrupt entries occur).
fn step_to_cpu_steps(m: &mut Machine, pad: Pad, target_steps: u64) {
    m.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
    while m.cpu().steps < target_steps {
        m.step().unwrap();
    }
}

// ============================================================================
// 1. VR4300 Differential Fuzz: SMC in delay slots, branch-likely annulment,
//    64-bit shifts, XKPHYS, and exact timer/VI interrupt delay-slot boundaries
// ============================================================================

#[test]
fn vr4300_seeded_differential_fuzz_tricky_patterns() {
    let mut rng = Rng::new(0x5150_7A2B_9C4D_3E1F);

    // Part A: Self-modifying code in JALR & BNE delay slots, branch-likely annulment
    // with FPU/muldiv/stores, 64-bit shifts, and XKPHYS under COP0.Status.KX=1.
    let mut code = Vec::new();
    push_short_vi_setup(&mut code, 48, 24);

    // Enable CU1 + FR + KX (BEV=0, ERL=0, IE=0 for Part A)
    li(&mut code, T0, cop0::CU1 | cop0::FR | cop0::KX);
    code.push(mtc0(T0, cop0::STATUS));
    code.push(NOP);

    // Staging area addresses:
    //   S0 = 0x8002_0000 (self-modified callee page)
    //   S1 = 0x8003_0000 (scratch data buffer)
    //   S2 = frame counter
    li(&mut code, S0, 0x8002_0000);
    li(&mut code, S1, 0x8003_0000);
    code.push(ori(S2, ZERO, 0));

    // Seed callee at 0x8002_0000: `addiu v0, v0, 1; jr ra; nop`
    li(&mut code, T0, addiu(V0, V0, 1));
    code.push(sw(T0, 0, S0));
    li(&mut code, T0, jr(RA));
    code.push(sw(T0, 4, S0));
    code.push(sw(ZERO, 8, S0));

    // Build 64-bit XKPHYS pointer in S3 = 0x9000_0000_0003_0100 (cached XKPHYS to phys 0x30100)
    li(&mut code, S3, 0x9000_0000);
    code.push(dsll32(S3, S3, 0));
    li(&mut code, T0, 0x0003_0100);
    code.push(or(S3, S3, T0));

    // Seed initial accumulator values
    li(&mut code, V0, 0x1234_5678);
    li(&mut code, V1, 0x8000_0001);
    code.push(dsll32(V1, V1, 0));
    li(&mut code, T0, 0x7FFF_FFFF);
    code.push(or(V1, V1, T0));
    code.push(mtc1(V0, 2));
    code.push(fp_op(20, 0, 2, 2, 32)); // CVT.S.W f2, f2

    let frame_loop = code.len();
    code.push(addiu(S2, S2, 1));

    // (1) Self-modifying JALR delay slot: overwrite instruction at 0x8002_0000 INSIDE JALR's delay slot!
    // Builds `addiu v0, v0, (frame_counter & 0x7f) + 3` dynamically and writes it during JALR delay slot.
    code.push(andi(T1, S2, 0x7f));
    code.push(addiu(T1, T1, 3));
    li(&mut code, T2, addiu(V0, V0, 0));
    code.push(or(T1, T1, T2));
    code.push(jalr(RA, S0));
    code.push(sw(T1, 0, S0)); // SMC right in JALR delay slot!

    // (2) Randomized 64-bit shift & muldiv block (exercising edge shifts 0, 1, 31, 32, 63)
    let shift_amounts = [0u32, 1, 7, 15, 31];
    for _ in 0..24 {
        let sa = shift_amounts[rng.range(shift_amounts.len())];
        match rng.range(12) {
            0 => code.push(dsll(T3, V1, sa)),
            1 => code.push(dsrl(T3, V1, sa)),
            2 => code.push(dsra(T3, V1, sa)),
            3 => code.push(dsll32(T3, V1, sa)),
            4 => code.push(dsrl32(T3, V1, sa)),
            5 => code.push(dsra32(T3, V1, sa)),
            6 => {
                code.push(ori(T4, ZERO, (rng.next_u32() & 63) as u16));
                code.push(dsllv(T3, V1, T4));
            }
            7 => {
                code.push(ori(T4, ZERO, (rng.next_u32() & 63) as u16));
                code.push(dsrlv(T3, V1, T4));
            }
            8 => {
                code.push(ori(T4, ZERO, (rng.next_u32() & 63) as u16));
                code.push(dsrav(T3, V1, T4));
            }
            9 => code.push(sll(T3, V0, sa)),
            10 => code.push(srl(T3, V0, sa)),
            _ => code.push(sra(T3, V0, sa)),
        }
        code.push(xor(V1, V1, T3));
        code.push(daddu(V0, V0, T3));
    }

    // (3) Branch-likely annulment with FPU, MULT/DIV, and RDRAM store in delay slot!
    // When NOT taken, delay slot MUST be annulled (no side effects on HI/LO, FPU, or RAM).
    code.push(andi(T5, S2, 1)); // alternates 0 and 1 across frames
    // BEQL t5, zero -> taken on even frames, annulled on odd frames
    code.push(beql(T5, ZERO, 2));
    code.push(mult(V0, S2)); // annulled when T5 != 0
    code.push(sw(S2, 0x10, S1));
    code.push(mflo(T6));
    code.push(xor(V0, V0, T6));

    // BNEL t5, zero -> annulled on even frames; delay slot has FPU ADD.S
    code.push(bnel(T5, ZERO, 2));
    code.push(fp_op(16, 2, 2, 2, 0)); // ADD.S f2, f2, f2 (annulled on even frames!)
    code.push(NOP);
    code.push(mfc1(T6, 2));
    code.push(xor(V0, V0, T6));

    // BGEZL / BLTZL with store in delay slot
    code.push(subu(T7, ZERO, T5)); // 0 or -1
    code.push(bltzl(T7, 2));
    code.push(sw(V0, 0x14, S1)); // only executes when T7 < 0
    code.push(lw(T6, 0x14, S1));
    code.push(xor(V1, V1, T6));

    // BC1FL / BC1TL annulment
    code.push(fp_op(16, 2, 2, 0, 0x32)); // C.EQ.S f2, f2 -> cond = true
    code.push(bc1(1, 0, 2)); // BC1FL (not taken -> MUST annul DIV!)
    code.push(div(V0, S2));
    code.push(mfhi(T6));
    code.push(xor(V0, V0, T6));

    // (4) XKPHYS 64-bit kernel loop (must NOT idle-fold and must map to phys 0x30100!)
    code.push(ori(T8, ZERO, 12));
    let xk_loop = code.len();
    code.push(sd(V1, 0, S3));
    code.push(ld(T6, 0, S3));
    code.push(daddu(V1, T6, T8));
    code.push(addiu(T8, T8, -1));
    code.push(bne(T8, ZERO, rel(code.len(), xk_loop)));
    code.push(NOP);
    code.push(sd(V0, 8, S3));

    push_wait_vi(&mut code);
    code.push(beq(ZERO, ZERO, rel(code.len(), frame_loop)));
    code.push(NOP);

    let rom = build_cart(&code);
    let mut m_fast = cartridge::load(&rom, 4).unwrap();
    let mut m_ref = cartridge::load(&rom, 4).unwrap();
    let mut m_step = cartridge::load(&rom, 4).unwrap();

    for f in 0..10 {
        let pad = rng.pad();
        m_fast.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        m_ref.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        let sf = m_fast.step_frame_fast(pad, 200_000).unwrap();
        let sr = m_ref.step_frame(pad, 200_000).unwrap();
        assert_eq!(sf, sr, "VR4300 fuzz Part A step count mismatch at frame {f}");
        step_to_cpu_steps(&mut m_step, pad, m_ref.cpu().steps);
        assert_machines_identical(&m_fast, &m_ref, &format!("VR4300 Part A fast vs ref f={f}"));
        assert_machines_identical(&m_fast, &m_step, &format!("VR4300 Part A fast vs step f={f}"));
    }

    // Verify SMC actually took effect and XKPHYS wrote physical 0x30108
    assert_ne!(m_fast.peek64(0x8003_0108), Some(0));

    // Part B: Timer interrupt (COP0 COMPARE/COUNT) sweeping EVERY delay-slot boundary!
    // Exception handler at 0x8000_0180 records CAUSE (including BD bit!), EPC, clears COMPARE,
    // increments counter, and ERETs.
    for delta in [41u32, 43, 45, 47, 49, 51, 53, 55, 57, 59] {
        let mut tc = Vec::new();
        push_short_vi_setup(&mut tc, 40, 20);

        // Install exception handler at 0x8000_0180
        let handler = [
            lui(K0, 0x8004),
            mfc0(K1, cop0::CAUSE),
            sw(K1, 0, K0),
            mfc0(K1, cop0::EPC),
            sw(K1, 4, K0),
            lw(K1, 8, K0),
            addiu(K1, K1, 1),
            sw(K1, 8, K0),
            // Bump COMPARE by delta + 60 so next interrupt fires on a different phase
            mfc0(K1, cop0::COUNT),
            addiu(K1, K1, (delta + 60) as i16),
            mtc0(K1, cop0::COMPARE),
            ERET,
        ];
        li(&mut tc, A0, 0x8000_0180);
        for (i, &w) in handler.iter().enumerate() {
            li(&mut tc, T1, w);
            tc.push(sw(T1, (i * 4) as i16, A0));
        }

        // Enable BEV=0, IE=1, IP_TIMER=1
        tc.push(mtc0(ZERO, cop0::COUNT));
        li(&mut tc, T0, delta);
        tc.push(mtc0(T0, cop0::COMPARE));
        li(&mut tc, T0, cop0::IP_TIMER | cop0::IE);
        tc.push(mtc0(T0, cop0::STATUS));

        // Tight branch + branch-likely loop where timer fires right on branches & delay slots
        li(&mut tc, S0, 0);
        let lp = tc.len();
        tc.push(ori(S1, ZERO, 30));
        let inner = tc.len();
        tc.push(addiu(S1, S1, -1));
        tc.push(bne(S1, ZERO, rel(tc.len(), inner)));
        tc.push(addiu(S0, S0, 3)); // non-trivial delay slot!
        tc.push(beql(S1, ZERO, 1));
        tc.push(addiu(S0, S0, 7)); // taken branch-likely delay slot!
        tc.push(NOP);
        push_wait_vi(&mut tc);
        tc.push(beq(ZERO, ZERO, rel(tc.len(), lp)));
        tc.push(NOP);

        let trom = build_cart(&tc);
        let mut mf = cartridge::load(&trom, 4).unwrap();
        let mut mr = cartridge::load(&trom, 4).unwrap();
        let mut ms = cartridge::load(&trom, 4).unwrap();
        for f in 0..4 {
            let p = Pad::default();
            let sf = mf.step_frame_fast(p, 200_000).unwrap();
            let sr = mr.step_frame(p, 200_000).unwrap();
            assert_eq!(sf, sr, "timer boundary delta={delta} frame={f}");
            step_to_cpu_steps(&mut ms, p, mr.cpu().steps);
            assert_machines_identical(&mf, &mr, &format!("timer delta={delta} f={f} fast vs ref"));
            assert_machines_identical(&mf, &ms, &format!("timer delta={delta} f={f} fast vs step"));
        }
        assert!(
            mf.peek(0x8004_0008).unwrap() > 0,
            "timer handler should have fired for delta={delta}"
        );
    }
}

// ============================================================================
// 2. FPU Rounding Modes + NaN/Subnormal/Overflow Differential Fuzz
// ============================================================================

#[test]
fn fpu_rounding_modes_and_edge_cases_differential_fuzz() {
    let f32_edges: [u32; 16] = [
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // smallest +subnormal
        0x8000_0001, // smallest -subnormal
        0x007F_FFFF, // largest +subnormal
        0x0080_0000, // smallest +normal
        0x3F00_0000, // 0.5
        0x3F80_0000, // 1.0
        0xBF80_0000, // -1.0
        0x3FC0_0000, // 1.5
        0xC020_0000, // -2.5
        0x4F00_0000, // 2^31 (int32 overflow edge)
        0x7F7F_FFFF, // FLT_MAX
        0x7F80_0000, // +Inf
        0xFF80_0000, // -Inf
        0x7FC0_0001, // qNaN
    ];

    let f64_edges: [u64; 10] = [
        0x0000_0000_0000_0000, // +0.0
        0x8000_0000_0000_0000, // -0.0
        0x0000_0000_0000_0001, // smallest +subnormal
        0x3FE0_0000_0000_0000, // 0.5
        0x3FF8_0000_0000_0000, // 1.5
        0xC004_0000_0000_0000, // -2.5
        0x7FEF_FFFF_FFFF_FFFF, // DBL_MAX
        0x7FF0_0000_0000_0000, // +Inf
        0xFFF0_0000_0000_0000, // -Inf
        0x7FF8_0000_0000_0001, // qNaN
    ];

    // Part A: Direct Fpu::exec_op stress across all 4 rounding modes, FR=0 & FR=1,
    // verifying deterministic results + Fpu::to_bytes/from_bytes + hash_into.
    for fr in [false, true] {
        for rm in 0..4u32 {
            let mut unit = fpu::Fpu::new();
            let mut rng = Rng::new(0xF00D_1234 ^ ((rm as u64) << 8) ^ u64::from(fr));
            // Rounding mode in FCSR[1:0], FS=0/1 alternate, all trap enables = 0
            unit.ctc1(31, rm | if rm & 1 != 0 { 1 << 24 } else { 0 });

            for iter in 0..120 {
                let a = f32_edges[rng.range(f32_edges.len())];
                let b = f32_edges[rng.range(f32_edges.len())];
                let reg_a = if fr { (iter % 15) * 2 } else { (iter % 8) * 2 };
                let reg_b = (reg_a + 2) % if fr { 30 } else { 16 };
                let reg_d = (reg_a + 4) % if fr { 30 } else { 16 };
                unit.write_f32(reg_a, a, fr);
                unit.write_f32(reg_b, b, fr);

                // Single-precision ops: ADD, SUB, MUL, DIV, SQRT, ABS, MOV, NEG, ROUND/TRUNC/CEIL/FLOOR/CVT.W
                let functs = [0u32, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 36, 0x32, 0x34, 0x36, 0x3c];
                let fop = functs[rng.range(functs.len())];
                let word = fp_op(16, reg_b as u32, reg_a as u32, reg_d as u32, fop);
                let _ = unit.exec_op(word, fr);

                // Double-precision ops on even register pairs
                let da = f64_edges[rng.range(f64_edges.len())];
                let db = f64_edges[rng.range(f64_edges.len())];
                unit.write_f64(reg_a, da, fr);
                unit.write_f64(reg_b, db, fr);
                let dfuncts = [0u32, 1, 2, 3, 4, 5, 7, 12, 13, 14, 15, 32, 36, 0x32, 0x3c];
                let dfop = dfuncts[rng.range(dfuncts.len())];
                let dword = fp_op(17, reg_b as u32, reg_a as u32, reg_d as u32, dfop);
                let _ = unit.exec_op(dword, fr);
            }

            // Round-trip serialization must preserve exact bits and hash!
            let raw = unit.to_bytes();
            let restored = fpu::Fpu::from_bytes(&raw).expect("Fpu::from_bytes failed");
            assert_eq!(unit.to_bytes(), restored.to_bytes());
            assert_eq!(unit.hash_into(0), restored.hash_into(0));
            assert_eq!(unit.cfc1(31), restored.cfc1(31));
        }
    }

    // Part B: Full cartridge differential test (step_frame_fast vs step_frame vs single-step)
    // exercising all 4 rounding modes + single/double ops + FCSR observation inside a hot loop.
    let mut code = Vec::new();
    push_short_vi_setup(&mut code, 48, 24);
    li(&mut code, T0, cop0::CU1 | cop0::FR);
    code.push(mtc0(T0, cop0::STATUS));
    code.push(NOP);

    // Stage f32_edges at 0x8002_0000 and f64_edges at 0x8002_0100
    li(&mut code, S0, 0x8002_0000);
    for (i, &bits) in f32_edges.iter().enumerate() {
        li(&mut code, T0, bits);
        code.push(sw(T0, (i * 4) as i16, S0));
    }
    li(&mut code, S1, 0x8002_0100);
    for (i, &bits) in f64_edges.iter().enumerate() {
        li(&mut code, T0, (bits >> 32) as u32);
        code.push(sw(T0, (i * 8) as i16, S1));
        li(&mut code, T0, bits as u32);
        code.push(sw(T0, (i * 8 + 4) as i16, S1));
    }

    code.push(ori(S2, ZERO, 0)); // frame idx
    li(&mut code, S3, 0x8002_1000); // output buffer

    let fl = code.len();
    // Cycle through all 4 rounding modes across frames
    code.push(andi(T0, S2, 3));
    code.push(ctc1(T0, 31));

    // Loop over all 16 f32 edge pairs performing ADD.S, SUB.S, MUL.S, DIV.S, SQRT.S, CVT.W.S, C.LT.S
    code.push(ori(T1, ZERO, 0));
    let il = code.len();
    code.push(sll(T2, T1, 2));
    code.push(addu(T3, S0, T2));
    code.push(lwc1(4, 0, T3));
    code.push(addiu(T4, T1, 5));
    code.push(andi(T4, T4, 15));
    code.push(sll(T4, T4, 2));
    code.push(addu(T4, S0, T4));
    code.push(lwc1(6, 0, T4));

    code.push(fp_op(16, 6, 4, 8, 0));  // ADD.S f8, f4, f6
    code.push(fp_op(16, 6, 4, 10, 1)); // SUB.S f10, f4, f6
    code.push(fp_op(16, 6, 4, 12, 2)); // MUL.S f12, f4, f6
    code.push(fp_op(16, 6, 4, 14, 3)); // DIV.S f14, f4, f6
    code.push(fp_op(16, 0, 4, 16, 4)); // SQRT.S f16, f4
    code.push(fp_op(16, 0, 8, 18, 12)); // ROUND.W.S f18, f8
    code.push(fp_op(16, 6, 4, 0, 0x3c)); // C.LT.S f4, f6
    code.push(cfc1(T5, 31));
    code.push(mfc1(T6, 12));
    code.push(mfc1(T7, 14));
    code.push(xor(T5, T5, T6));
    code.push(xor(T5, T5, T7));
    code.push(addu(T6, S3, T2));
    code.push(sw(T5, 0, T6));

    // Also run a double-precision ADD.D / MUL.D / CVT.S.D pair
    code.push(andi(T4, T1, 7));
    code.push(sll(T4, T4, 3));
    code.push(addu(T4, S1, T4));
    code.push(ld(T6, 0, T4));
    code.push(dmtc1(T6, 20));
    code.push(ld(T6, 8, T4));
    code.push(dmtc1(T6, 22));
    code.push(fp_op(17, 22, 20, 24, 2)); // MUL.D f24, f20, f22
    code.push(fp_op(17, 0, 24, 26, 32)); // CVT.S.D f26, f24
    code.push(dmfc1(T6, 24));
    code.push(sd(T6, 0x100, S3));

    code.push(addiu(T1, T1, 1));
    code.push(ori(T7, ZERO, 16));
    code.push(bne(T1, T7, rel(code.len(), il)));
    code.push(NOP);

    code.push(addiu(S2, S2, 1));
    push_wait_vi(&mut code);
    code.push(beq(ZERO, ZERO, rel(code.len(), fl)));
    code.push(NOP);

    let rom = build_cart(&code);
    let mut mf = cartridge::load(&rom, 4).unwrap();
    let mut mr = cartridge::load(&rom, 4).unwrap();
    let mut ms = cartridge::load(&rom, 4).unwrap();

    for f in 0..8 {
        let sf = mf.step_frame_fast(Pad::default(), 300_000).unwrap();
        let sr = mr.step_frame(Pad::default(), 300_000).unwrap();
        assert_eq!(sf, sr, "FPU fuzz step mismatch frame={f}");
        step_to_cpu_steps(&mut ms, Pad::default(), mr.cpu().steps);
        assert_machines_identical(&mf, &mr, &format!("FPU fuzz fast vs ref f={f}"));
        assert_machines_identical(&mf, &ms, &format!("FPU fuzz fast vs step f={f}"));
    }
}

// ============================================================================
// 3. TLB Partial/Unaligned/ASID/Global Selective Invalidation Fuzz
// ============================================================================

#[test]
fn tlb_unaligned_asid_global_and_partial_invalidation_fuzz() {
    fn lo(phys: u32, d: bool, v: bool, g: bool) -> u32 {
        ((phys >> 12) << 6) | (3 << 3) | (u32::from(d) << 2) | (u32::from(v) << 1) | u32::from(g)
    }

    let mut code = Vec::new();
    push_short_vi_setup(&mut code, 48, 24);

    // Install general exception handler at 0x8000_0180 AND TLB refill handler at 0x8000_0000:
    // Both log (CAUSE, BAD_VADDR, EPC) into 0x8005_0000, advance EPC += 4 (never in delay slot here), and ERET.
    let exc_handler = [
        lui(K0, 0x8005),
        lw(K1, 0, K0),         // count
        addiu(K1, K1, 1),
        sw(K1, 0, K0),
        mfc0(K1, cop0::CAUSE),
        sw(K1, 4, K0),
        mfc0(K1, tlb::BAD_VADDR),
        sw(K1, 8, K0),
        mfc0(K1, cop0::EPC),
        sw(K1, 12, K0),
        addiu(K1, K1, 4),
        mtc0(K1, cop0::EPC),
        ERET,
    ];
    for &vec_base in &[0x8000_0000u32, 0x8000_0180u32] {
        li(&mut code, A0, vec_base);
        for (i, &w) in exc_handler.iter().enumerate() {
            li(&mut code, T1, w);
            code.push(sw(T1, (i * 4) as i16, A0));
        }
    }
    // Clear BEV & ERL so 0x8000_0000 / 0x8000_0180 vectors are active
    code.push(mtc0(ZERO, cop0::STATUS));

    // Seed two distinct KUSEG executable functions at phys 0x0006_0000 and 0x0006_2000
    // fn A (0x60000): addiu v0, v0, 0x11; jr ra; nop
    // fn B (0x62000): addiu v0, v0, 0x22; jr ra; nop
    for &(phys, imm) in &[(0x8006_0000u32, 0x11i16), (0x8006_2000u32, 0x22i16)] {
        li(&mut code, A0, phys);
        li(&mut code, T1, addiu(V0, V0, imm));
        code.push(sw(T1, 0, A0));
        li(&mut code, T1, jr(RA));
        code.push(sw(T1, 4, A0));
        code.push(sw(ZERO, 8, A0));
    }

    // Install mixed-size & mixed-ASID TLB entries:
    // Entry 0 (4 KiB, Global=1): 0x0010_0000..0x0010_1FFF -> even=0x0007_0000 (D=1,V=1), odd=0x0007_1000 (D=1,V=1)
    li(&mut code, T0, 0);
    code.push(mtc0(T0, tlb::INDEX));
    code.push(mtc0(ZERO, tlb::PAGE_MASK)); // 4 KiB
    li(&mut code, T0, 0x0010_0000 | 1); // ASID 1 (ignored since G=1)
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T0, lo(0x0007_0000, true, true, true));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    li(&mut code, T0, lo(0x0007_1000, true, true, true));
    code.push(mtc0(T0, tlb::ENTRY_LO1));
    code.push(tlbwi());

    // Entry 1 (4 KiB, Global=0, ASID=2): 0x0010_4000..0x0010_5FFF -> even=0x0007_2000 (D=1,V=1), odd=INVALID (V=0)!
    li(&mut code, T0, 1);
    code.push(mtc0(T0, tlb::INDEX));
    code.push(mtc0(ZERO, tlb::PAGE_MASK));
    li(&mut code, T0, 0x0010_4000 | 2);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T0, lo(0x0007_2000, true, true, false));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    li(&mut code, T0, lo(0x0007_3000, false, false, false)); // V=0 -> triggers TLB Invalid on page-boundary crossing!
    code.push(mtc0(T0, tlb::ENTRY_LO1));
    code.push(tlbwi());

    // Entry 2 (16 KiB, Global=0, ASID=2): 0x0020_0000..0x0020_7FFF -> even=0x0008_0000 (D=1,V=1), odd=0x0008_4000 (D=0,V=1 read-only!)
    li(&mut code, T0, 2);
    code.push(mtc0(T0, tlb::INDEX));
    li(&mut code, T0, 0x0000_6000); // 16 KiB PageMask
    code.push(mtc0(T0, tlb::PAGE_MASK));
    li(&mut code, T0, 0x0020_0000 | 2);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T0, lo(0x0008_0000, true, true, false));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    li(&mut code, T0, lo(0x0008_4000, false, true, false)); // D=0 -> TLB Modified on store!
    code.push(mtc0(T0, tlb::ENTRY_LO1));
    code.push(tlbwi());

    // Entry 3 (4 KiB, Global=0, ASID=2): KUSEG code page 0x0030_0000 -> phys 0x0006_0000 (fn A)
    li(&mut code, T0, 3);
    code.push(mtc0(T0, tlb::INDEX));
    code.push(mtc0(ZERO, tlb::PAGE_MASK));
    li(&mut code, T0, 0x0030_0000 | 2);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T0, lo(0x0006_0000, true, true, false));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    li(&mut code, T0, lo(0x0006_1000, true, true, false));
    code.push(mtc0(T0, tlb::ENTRY_LO1));
    code.push(tlbwi());

    // Entry 4 (64 KiB, Global=1): 0x0040_0000..0x0041_FFFF -> even=0x0009_0000, odd=0x000A_0000
    li(&mut code, T0, 4);
    code.push(mtc0(T0, tlb::INDEX));
    li(&mut code, T0, 0x0001_E000); // 64 KiB PageMask
    code.push(mtc0(T0, tlb::PAGE_MASK));
    li(&mut code, T0, 0x0040_0000);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T0, lo(0x0009_0000, true, true, true));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    li(&mut code, T0, lo(0x000A_0000, true, true, true));
    code.push(mtc0(T0, tlb::ENTRY_LO1));
    code.push(tlbwi());

    code.push(ori(S2, ZERO, 0));
    code.push(ori(V0, ZERO, 0));

    let fl = code.len();
    code.push(addiu(S2, S2, 1));

    // Set current ASID = 2
    li(&mut code, T0, 2);
    code.push(dmtc0(T0, tlb::ENTRY_HI));

    // (1) Unaligned SWL/SWR + LWL/LWR straddling the 4 KiB boundary 0x0010_0FFE..0x0010_1001!
    li(&mut code, T1, 0x0010_0FFE);
    li(&mut code, T2, 0xDEAD_BEEF);
    code.push(addu(T2, T2, S2));
    code.push(swl(T2, 0, T1)); // writes 0x0010_0FFE..0x0010_0FFF (even page)
    code.push(swr(T2, 3, T1)); // writes 0x0010_1000..0x0010_1001 (odd page!)
    code.push(ori(T3, ZERO, 0));
    code.push(lwl(T3, 0, T1));
    code.push(lwr(T3, 3, T1));
    code.push(xor(V0, V0, T3));

    // (2) Unaligned 64-bit SDL/SDR + LDL/LDR straddling 0x0010_0FFC..0x0010_1003!
    li(&mut code, T1, 0x0010_0FFC);
    code.push(dsll32(T4, T2, 0));
    code.push(or(T4, T4, S2));
    code.push(sdl(T4, 0, T1));
    code.push(sdr(T4, 7, T1));
    code.push(ori(T5, ZERO, 0));
    code.push(ldl(T5, 0, T1));
    code.push(ldr(T5, 7, T1));
    code.push(xor(V0, V0, T5));

    // (3) Unaligned LWR crossing into INVALID odd page 0x0010_5001 -> must raise TLB Invalid with unaligned BadVAddr!
    li(&mut code, T1, 0x0010_4FFE);
    code.push(lwl(T3, 0, T1)); // valid (even page 0x0010_4FFE)
    code.push(lwr(T3, 3, T1)); // FAULTS with BadVAddr = 0x0010_5001 -> handler skips & logs!

    // (4) Store into D=0 odd page of 16 KiB Entry 2 (0x0020_4004) -> must raise TLB Modified!
    li(&mut code, T1, 0x0020_4004);
    code.push(sw(S2, 0, T1)); // FAULTS with BadVAddr = 0x0020_4004 -> handler skips & logs!

    // (5) Call KUSEG code at 0x0030_0000, then selectively remap Entry 3 (small 4 KiB TLBWI)
    //     alternating between phys 0x0006_0000 (fn A) and phys 0x0006_2000 (fn B)!
    li(&mut code, T6, 0x0030_0000);
    code.push(jalr(RA, T6));
    code.push(NOP);

    // Flip Entry 3 target page using selective small-page TLBWI
    code.push(andi(T7, S2, 1));
    li(&mut code, T0, 3);
    code.push(mtc0(T0, tlb::INDEX));
    code.push(mtc0(ZERO, tlb::PAGE_MASK));
    li(&mut code, T0, 0x0030_0000 | 2);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    let br_even = code.len();
    code.push(NOP);
    code.push(NOP);
    li(&mut code, T0, lo(0x0006_2000, true, true, false));
    let br_done = code.len();
    code.push(NOP);
    code.push(NOP);
    let even_lbl = code.len();
    li(&mut code, T0, lo(0x0006_0000, true, true, false));
    let done_lbl = code.len();
    code[br_even] = beq(T7, ZERO, rel(br_even, even_lbl));
    code[br_done] = beq(ZERO, ZERO, rel(br_done, done_lbl));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    code.push(tlbwi());
    code.push(tlbp());
    code.push(tlbr());

    // (6) Switch to ASID=5: Global Entry 0 (0x0010_0000) and Entry 4 (0x0040_0000) still hit,
    //     while non-global Entry 2 (ASID=2, 0x0020_0000) misses -> TLB Refill!
    li(&mut code, T0, 5);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T1, 0x0040_0010);
    code.push(sw(V0, 0, T1)); // Global 64 KiB hit!
    code.push(lw(T3, 0, T1));
    code.push(xor(V0, V0, T3));
    li(&mut code, T1, 0x0020_0008);
    code.push(lw(T3, 0, T1)); // ASID mismatch -> TLB Refill -> handler logs & skips!

    // Also exercise TLBWR with Wired=8
    li(&mut code, T0, 8);
    code.push(mtc0(T0, tlb::WIRED));
    code.push(mtc0(ZERO, tlb::PAGE_MASK));
    li(&mut code, T0, 0x0050_0000 | 5);
    code.push(dmtc0(T0, tlb::ENTRY_HI));
    li(&mut code, T0, lo(0x000B_0000, true, true, false));
    code.push(mtc0(T0, tlb::ENTRY_LO0));
    code.push(mtc0(T0, tlb::ENTRY_LO1));
    code.push(tlbwr());
    li(&mut code, T1, 0x0050_0000);
    code.push(sw(S2, 0, T1));

    push_wait_vi(&mut code);
    code.push(beq(ZERO, ZERO, rel(code.len(), fl)));
    code.push(NOP);

    let rom = build_cart(&code);
    let mut mf = cartridge::load(&rom, 4).unwrap();
    let mut mr = cartridge::load(&rom, 4).unwrap();
    let mut ms = cartridge::load(&rom, 4).unwrap();

    for f in 0..8 {
        let sf = mf.step_frame_fast(Pad::default(), 200_000).unwrap();
        let sr = mr.step_frame(Pad::default(), 200_000).unwrap();
        assert_eq!(sf, sr, "TLB fuzz step count mismatch frame={f}");
        step_to_cpu_steps(&mut ms, Pad::default(), mr.cpu().steps);
        assert_machines_identical(&mf, &mr, &format!("TLB fuzz fast vs ref f={f}"));
        assert_machines_identical(&mf, &ms, &format!("TLB fuzz fast vs step f={f}"));
    }

    // Confirm all 3 exception classes (unaligned LWR invalid, TLB Modified, ASID miss) fired cleanly!
    assert!(
        mf.peek(0x8005_0000).unwrap() >= 8 * 3,
        "expected at least 3 TLB exceptions per frame"
    );
    // Confirm cross-page SWL/SWR landed on physical 0x70FFE..0x71001
    assert_ne!(mf.peek(0x8007_0FFC), Some(0));
    assert_ne!(mf.peek(0x8007_1000), Some(0));
}

// ============================================================================
// 4. RSP Seeded Differential Fuzz: Vector ALU/Clip/Select/Div/Load/Store,
//    DMEM Wraparound, Speculative Quiet-Lead Rollback & IMEM Swap
// ============================================================================

#[test]
fn rsp_seeded_differential_fuzz_vector_alu_dmem_wrap_quiet_lead_and_imem_swap() {
    let mut rng = Rng::new(0xA5A5_1357_2468_9BDF);

    // Build two distinct RSP microcodes so we also stress mid-frame IMEM swap + imem_cache invalidation!
    // Microcode A: randomized vector ALU + clip + select + div + DMEM wraparound (0xFFC..0x004)
    let mut ucode_a = vec![
        ori(T0, ZERO, 40),   // loop count (big enough to span CPU bursts + speculative quiet lead!)
        ori(S0, ZERO, 0x0FF8), // near DMEM end for wraparound tests
        ori(S1, ZERO, 0x0100), // aligned DMEM working region
    ];
    let loop_a = ucode_a.len();
    // Seed vectors from DMEM with wraparound & unaligned loads
    ucode_a.extend([
        // Scalar LW/SW wraparound across 0xFFC..0x004
        lw(T1, 6, S0),  // 0x0FFE -> wraps across 0xFFF/0x000
        addiu(T1, T1, 13),
        sw(T1, 6, S0),
        lh(T2, 7, S0),  // 0x0FFF -> wraps across 0xFFF/0x000
        sh(T2, 5, S0),
        // Vector loads including wraparound & special formats: LQV, LRV, LPV, LUV, LHV, LFV, LTV
        lwc2(4, 1, 0, 0, S1),   // LQV v1, 0(s1)
        lwc2(4, 2, 0, 1, S1),   // LQV v2, 16(s1)
        lwc2(4, 3, 0, 2, S1),   // LQV v3, 32(s1)
        lwc2(5, 4, 0, 0, S0),   // LRV v4, 0(0xFF8) wraparound
        lwc2(6, 5, 0, 0, S1),   // LPV v5
        lwc2(7, 6, 0, 0, S1),   // LUV v6
        lwc2(8, 7, 0, 0, S1),   // LHV v7
        lwc2(9, 8, 0, 0, S1),   // LFV v8
        lwc2(11, 8, 0, 0, S0),  // LTV v8..v15 near 0xFF8 wraparound!
    ]);

    // Randomized sequence covering ALL vector ALU, clip, select, logical, and reciprocal/rsqrt ops
    let alu_functs: [u32; 33] = [
        0x00, 0x01, 0x04, 0x05, 0x06, 0x07, // VMULF, VMULU, VMUDL, VMUDM, VMUDN, VMUDH
        0x08, 0x09, 0x0c, 0x0d, 0x0e, 0x0f, // VMACF, VMACU, VMADL, VMADM, VMADN, VMADH
        0x10, 0x11, 0x13, 0x14, 0x15, 0x1d, // VADD, VSUB, VABS, VADDC, VSUBC, VSAR
        0x20, 0x21, 0x22, 0x23,             // VLT, VEQ, VNE, VGE
        0x24, 0x25, 0x26, 0x27,             // VCL, VCH, VCR, VMRG
        0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, // VAND, VNAND, VOR, VNOR, VXOR, VNXOR
        0x30,                               // VRCP (paired with VRCPL/VRCPH/VRSQ/VRSQL/VRSQH/VMOV below)
    ];
    for &funct in &alu_functs {
        let vd = 1 + (rng.range(14) as u32);
        let vs = 1 + (rng.range(14) as u32);
        let vt = 1 + (rng.range(14) as u32);
        let e = if funct == 0x1d {
            8 + (rng.range(3) as u32) // VSAR: 8=HI, 9=MD, 10=LO
        } else {
            rng.range(16) as u32
        };
        ucode_a.push(vop(funct, vd, vs, vt, e));
    }
    // Exercise full VRCPH -> VRCPL -> VRSQH -> VRSQL -> VMOV chain (static div_dp tracking!)
    ucode_a.extend([
        vop(0x32, 10, 0, 2, 1), // VRCPH v10[0], v2[1]
        vop(0x31, 11, 0, 3, 2), // VRCPL v11[0], v3[2]
        vop(0x34, 12, 0, 4, 3), // VRSQ  v12[0], v4[3]
        vop(0x36, 13, 0, 5, 4), // VRSQH v13[0], v5[4]
        vop(0x35, 14, 0, 6, 5), // VRSQL v14[0], v6[5]
        vop(0x33, 15, 0, 7, 6), // VMOV  v15[0], v7[6]
        // Vector stores including wraparound & special formats: SQV, SRV, SPV, SUV, SHV, SFV, SWV, STV
        swc2(4, 10, 0, 0, S1),   // SQV v10, 0(s1)
        swc2(4, 11, 0, 1, S1),   // SQV v11, 16(s1)
        swc2(5, 12, 0, 0, S0),   // SRV wraparound
        swc2(6, 13, 0, 2, S1),   // SPV
        swc2(7, 14, 0, 3, S1),   // SUV
        swc2(8, 15, 0, 4, S1),   // SHV
        swc2(9, 10, 0, 5, S1),   // SFV
        swc2(10, 11, 4, 0, S0),  // SWV wraparound!
        swc2(11, 8, 0, 0, S0),   // STV wraparound!
        // Countdown + store visible to CPU polling
        addiu(T0, T0, -1),
        sw(T0, 0x200, ZERO),
    ]);
    let br_a = ucode_a.len();
    ucode_a.push(bne(T0, ZERO, rel(br_a, loop_a)));
    ucode_a.push(NOP);
    ucode_a.push(0x0D); // BREAK
    ucode_a.push(NOP);

    // Microcode B (swapped into IMEM mid-frame): different vector op sequence + self-loop!
    let mut ucode_b = vec![
        ori(T0, ZERO, 32),
        ori(S1, ZERO, 0x0100),
    ];
    let loop_b = ucode_b.len();
    ucode_b.extend([
        lwc2(4, 1, 0, 0, S1),
        lwc2(4, 2, 0, 1, S1),
        vop(0x09, 3, 1, 2, 7),  // VMACU
        vop(0x25, 4, 3, 2, 0),  // VCH
        vop(0x24, 5, 4, 1, 0),  // VCL
        vop(0x27, 6, 5, 3, 0),  // VMRG
        swc2(4, 6, 0, 0, S1),
        addiu(T0, T0, -1),
    ]);
    let br_b = ucode_b.len();
    ucode_b.push(bne(T0, ZERO, rel(br_b, loop_b)));
    ucode_b.push(NOP);
    ucode_b.push(0x0D); // BREAK
    ucode_b.push(NOP);

    // CPU guest program:
    // - Sets up short VI + periodic COP0 timer interrupt (forces speculative `run_quiet_lead` early exits!)
    // - Seeds DMEM with deterministic non-zero bytes
    // - Alternates loading ucode A and ucode B into IMEM, running RSP while CPU executes a busy
    //   RAM-touching loop + periodic DMEM polls, then waits for HALT and copies DMEM digest to RDRAM.
    let mut code = Vec::new();
    push_short_vi_setup(&mut code, 56, 20);

    // Timer interrupt handler at 0x8000_0180 (rearms COMPARE and returns)
    let th = [
        lui(K0, 0x8005),
        lw(K1, 0, K0),
        addiu(K1, K1, 1),
        sw(K1, 0, K0),
        mfc0(K1, cop0::COUNT),
        addiu(K1, K1, 173),
        mtc0(K1, cop0::COMPARE),
        ERET,
    ];
    li(&mut code, A0, 0x8000_0180);
    for (i, &w) in th.iter().enumerate() {
        li(&mut code, T1, w);
        code.push(sw(T1, (i * 4) as i16, A0));
    }
    code.push(mtc0(ZERO, cop0::COUNT));
    li(&mut code, T0, 173);
    code.push(mtc0(T0, cop0::COMPARE));
    li(&mut code, T0, cop0::IP_TIMER | cop0::IE);
    code.push(mtc0(T0, cop0::STATUS));

    // Seed DMEM 0x000..0x180 and 0xFF0..0xFFF with deterministic data
    code.push(lui(S7, 0xA400)); // DMEM/IMEM base
    code.push(lui(S5, 0xA404)); // SP_REGS
    code.push(lui(S6, 0xA408)); // SP_PC
    for off in (0..0x180).step_by(4) {
        let v = rng.next_u32();
        li(&mut code, T1, v);
        code.push(sw(T1, off as i16, S7));
    }
    for off in [0xFF0, 0xFF4, 0xFF8, 0xFFC] {
        let v = rng.next_u32();
        li(&mut code, T1, v);
        code.push(sw(T1, off as i16, S7));
    }

    // Store ucode A at RDRAM 0x8004_0000 and ucode B at RDRAM 0x8004_1000
    li(&mut code, A0, 0x8004_0000);
    for (i, &w) in ucode_a.iter().enumerate() {
        li(&mut code, T1, w);
        code.push(sw(T1, (i * 4) as i16, A0));
    }
    li(&mut code, A0, 0x8004_1000);
    for (i, &w) in ucode_b.iter().enumerate() {
        li(&mut code, T1, w);
        code.push(sw(T1, (i * 4) as i16, A0));
    }

    code.push(ori(S2, ZERO, 0));
    let fl = code.len();
    code.push(addiu(S2, S2, 1));

    // Alternate ucode A (even frames) and ucode B (odd frames) -> tests mid-run IMEM swap!
    code.push(andi(T0, S2, 1));
    code.push(beq(T0, ZERO, 5));
    code.push(NOP);
    li(&mut code, A1, 0x8004_1000);
    li(&mut code, A2, (ucode_b.len() * 4) as u32);
    code.push(beq(ZERO, ZERO, 4));
    code.push(NOP);
    li(&mut code, A1, 0x8004_0000);
    li(&mut code, A2, (ucode_a.len() * 4) as u32);

    // Copy selected microcode into IMEM (0xA400_1000)
    li(&mut code, A0, 0xA400_1000);
    let cp = code.len();
    code.push(lw(T1, 0, A1));
    code.push(sw(T1, 0, A0));
    code.push(addiu(A1, A1, 4));
    code.push(addiu(A0, A0, 4));
    code.push(addiu(A2, A2, -4));
    code.push(bne(A2, ZERO, rel(code.len(), cp)));
    code.push(NOP);

    // Start RSP at PC = 0
    code.push(sw(ZERO, 0, S6));
    li(&mut code, T1, rsp::CLR_HALT | rsp::CLR_BROKE | rsp::CLR_INTR | rsp::CLR_INTBREAK);
    code.push(sw(T1, 0x10, S5));

    // Busy CPU RAM loop running concurrently with active RSP (exercises ram_burst + run_quiet_lead!)
    // plus periodic DMEM + SP_STATUS polling until RSP halts.
    li(&mut code, S3, 0x8006_0000);
    let poll = code.len();
    code.push(ori(T2, ZERO, 24));
    let busy = code.len();
    code.push(lw(T3, 0, S3));
    code.push(addu(T3, T3, T2));
    code.push(sw(T3, 0, S3));
    code.push(addiu(T2, T2, -1));
    code.push(bne(T2, ZERO, rel(code.len(), busy)));
    code.push(NOP);
    code.push(lw(T4, 0x200, S7)); // observe DMEM
    code.push(sw(T4, 4, S3));
    code.push(lw(T5, 0x10, S5)); // SP_STATUS
    code.push(andi(T5, T5, 1));  // HALT bit
    code.push(beq(T5, ZERO, rel(code.len(), poll)));
    code.push(NOP);

    // Copy wrapped DMEM tail (0xFF0..0xFFF) and working region to RDRAM 0x8007_0000
    li(&mut code, A0, 0x8007_0000);
    for (idx, off) in [0x100i16, 0x104, 0x110, 0x114, 0xFF0, 0xFF4, 0xFF8, 0xFFC].iter().enumerate() {
        code.push(lw(T1, *off, S7));
        code.push(sw(T1, (idx * 4) as i16, A0));
    }

    push_wait_vi(&mut code);
    code.push(beq(ZERO, ZERO, rel(code.len(), fl)));
    code.push(NOP);

    let rom = build_cart(&code);
    let mut mf = cartridge::load(&rom, 4).unwrap();
    let mut mr = cartridge::load(&rom, 4).unwrap();
    let mut ms = cartridge::load(&rom, 4).unwrap();

    let mut snap_frame2 = None;
    let mut snap_frame3 = None;
    let mut saw_rsp_jit_wasm = false;

    for f in 0..8 {
        if f == 2 {
            snap_frame2 = Some(mf.save_pages(None));
        }
        if f == 3 {
            snap_frame3 = Some(mf.save_pages(snap_frame2.as_ref()));
        }
        let sf = mf.step_frame_fast(Pad::default(), 400_000).unwrap();
        let sr = mr.step_frame(Pad::default(), 400_000).unwrap();
        assert_eq!(sf, sr, "RSP fuzz step count mismatch frame={f}");
        step_to_cpu_steps(&mut ms, Pad::default(), mr.cpu().steps);
        assert_machines_identical(&mf, &mr, &format!("RSP fuzz fast vs ref f={f}"));
        assert_machines_identical(&mf, &ms, &format!("RSP fuzz fast vs step f={f}"));

        // Verify RSP JIT emitter produces valid Wasm bytes when a hot microcode is queued.
        if !saw_rsp_jit_wasm && mf.rsp_jit_pending_hash() != 0 {
            let n = mf.rsp_jit_emit();
            assert!(n >= 8, "RSP JIT emit returned too few bytes: {n}");
            let ptr = mf.rsp_jit_buf_ptr();
            let magic = unsafe { core::slice::from_raw_parts(ptr, 8) };
            assert_eq!(magic, b"\0asm\x01\0\0\0", "invalid Wasm header from rsp_jit_emit");
            saw_rsp_jit_wasm = true;
        }
    }

    // Verify in-place `restore_pages` across differing IMEM (frame 3 has ucode B, frame 2 has ucode A)
    // invalidates `imem_cache` cleanly and matches a cold fresh machine!
    let s2 = snap_frame2.unwrap();
    let s3 = snap_frame3.unwrap();
    mf.restore_pages(&s2).unwrap();
    mr.restore_pages(&s2).unwrap();
    for step_i in 0..3 {
        let sf = mf.step_frame_fast(Pad::default(), 400_000).unwrap();
        let sr = mr.step_frame(Pad::default(), 400_000).unwrap();
        assert_eq!(sf, sr);
        assert_machines_identical(&mf, &mr, &format!("RSP post-IMEM-restore step {step_i}"));
    }
    mf.restore_pages(&s3).unwrap();
    mr.restore_pages(&s3).unwrap();
    let sf = mf.step_frame_fast(Pad::default(), 400_000).unwrap();
    let sr = mr.step_frame(Pad::default(), 400_000).unwrap();
    assert_eq!(sf, sr);
    assert_machines_identical(&mf, &mr, "RSP post-s3 restore");
}

// ============================================================================
// 5. Rollback & DirtyHistory Delta-Restore + patch_ram + V14 Checkpoint Fuzz
// ============================================================================

#[test]
fn rollback_delta_restore_patch_ram_and_v14_checkpoint_fuzz() {
    // Guest writes sparse & dense RDRAM pages (SB/SH/SW/SD/SWL/SWR + RDP FillRect)
    // modulated by controller input and an active patchable instruction word!
    let mut code = Vec::new();
    push_short_vi_setup(&mut code, 48, 24);

    // Build RDP FillRect command list at 0x801A_0000
    li(&mut code, S4, 0x801A_0000);
    let rdp_cmds: [u64; 6] = [
        (0x2du64 << 56) | ((64u64 << 2) << 12) | (16u64 << 2), // scissor 64x16
        (0x2fu64 << 56) | (3u64 << 52),                        // FILL mode
        (0x3fu64 << 56) | (2u64 << 51) | (63u64 << 32) | 0x0020_0000, // RGBA16 w=64
        (0x37u64 << 56) | 0xF801_F801,                         // red
        (0x36u64 << 56) | ((63u64 << 2) << 44) | ((15u64 << 2) << 32),
        0x29u64 << 56,                                         // SYNC_FULL
    ];
    for (i, &w) in rdp_cmds.iter().enumerate() {
        li(&mut code, T0, (w >> 32) as u32);
        code.push(sw(T0, (i * 8) as i16, S4));
        li(&mut code, T0, w as u32);
        code.push(sw(T0, (i * 8 + 4) as i16, S4));
    }

    // Install a small patchable function at 0x8009_0000: `addiu v0, v0, 1; jr ra; nop`
    li(&mut code, S5, 0x8009_0000);
    li(&mut code, T0, addiu(V0, V0, 1));
    code.push(sw(T0, 0, S5));
    li(&mut code, T0, jr(RA));
    code.push(sw(T0, 4, S5));
    code.push(sw(ZERO, 8, S5));

    code.push(ori(S0, ZERO, 0)); // frame counter
    code.push(ori(V0, ZERO, 0x100));

    let fl = code.len();
    code.push(addiu(S0, S0, 1));
    // Call patchable function (patch_ram will modify its immediate byte!)
    code.push(jalr(RA, S5));
    code.push(NOP);

    // Sparse writes across 16 distinct 4 KiB pages (0x8010_0000..0x8010_F000)
    li(&mut code, S1, 0x8010_0000);
    code.push(ori(T1, ZERO, 16));
    let sp = code.len();
    code.push(sll(T2, T1, 12));
    code.push(addu(T3, S1, T2));
    code.push(addu(T4, V0, T1));
    code.push(sb(T4, 3, T3));
    code.push(sh(T4, 6, T3));
    code.push(sw(T4, 16, T3));
    code.push(swl(T4, 25, T3));
    code.push(swr(T4, 28, T3));
    code.push(addiu(T1, T1, -1));
    code.push(bne(T1, ZERO, rel(code.len(), sp)));
    code.push(NOP);

    // Dense burst write across 4 contiguous pages on every 3rd frame (0x8018_0000..0x8018_3FFF)
    code.push(andi(T0, S0, 3));
    let skip_dense = code.len();
    code.push(NOP); // placeholder bne
    code.push(NOP);
    li(&mut code, T1, 0x8018_0000);
    li(&mut code, T2, 4096); // 4096 words = 16 KiB = 4 pages
    let dl = code.len();
    code.push(sw(V0, 0, T1));
    code.push(addiu(T1, T1, 4));
    code.push(addiu(T2, T2, -1));
    code.push(bne(T2, ZERO, rel(code.len(), dl)));
    code.push(NOP);
    let after_dense = code.len();
    code[skip_dense] = bne(T0, ZERO, rel(skip_dense, after_dense));

    // Submit RDP fill list with changing color into 0x0020_0000..0x0020_07FF
    code.push(sll(T0, S0, 16));
    code.push(or(T0, T0, S0));
    code.push(sw(T0, 28, S4)); // low word of Set_Fill_Color
    li(&mut code, T1, 0xA410_0000);
    li(&mut code, T2, 0x001A_0000);
    code.push(sw(T2, 0, T1));
    li(&mut code, T2, 0x001A_0030);
    code.push(sw(T2, 4, T1));

    push_wait_vi(&mut code);
    code.push(beq(ZERO, ZERO, rel(code.len(), fl)));
    code.push(NOP);

    let rom = build_cart(&code);
    let mut m_paged = cartridge::load(&rom, 4).unwrap();
    let mut m_oracle = cartridge::load(&rom, 4).unwrap();

    let mut rng = Rng::new(0xD317_A5E7_8899_AABB);
    let mut page_hist = Vec::new();
    let mut full_hist = Vec::new();

    // Advance 40 frames capturing incremental PageSnapshots alongside naive full Snapshots,
    // exercising unaligned patch_ram (including page-boundary 0xFFF->0x1000 & active code page),
    // no-op identical patches, and Rumble Pak mask toggles!
    for f in 0..40usize {
        // Interleave host RAM patches at frame boundaries (LLP 0006#d5)
        if f % 4 == 1 {
            // Patch unaligned 2-byte value straddling 4 KiB page boundary 0x12_0FFF..0x12_1000!
            let val = (rng.next_u32() & 0xFFFF) as u16;
            assert!(m_paged.patch_ram(0x0012_0FFF, 2, val));
            assert!(m_oracle.patch_ram(0x0012_0FFF, 2, val));
            // Identical repeat patch (must be a clean no-op leaving caches valid)
            assert!(m_paged.patch_ram(0x0012_0FFF, 2, val));
            assert!(m_oracle.patch_ram(0x0012_0FFF, 2, val));
        }
        if f % 5 == 2 {
            // Patch the immediate byte of the active guest function at 0x0009_0003!
            let imm = ((f % 17) + 1) as u16;
            assert!(m_paged.patch_ram(0x0009_0002, 2, imm));
            assert!(m_oracle.patch_ram(0x0009_0002, 2, imm));
        }
        if f % 7 == 0 {
            let mask = (rng.next_u32() & 0x0F) as u8;
            m_paged.set_rumble_pak_mask(mask);
            m_oracle.set_rumble_pak_mask(mask);
        }

        let ps = m_paged.save_pages(page_hist.last());
        let fs = m_oracle.snapshot();
        page_hist.push(ps);
        full_hist.push(fs);

        let pad = rng.pad();
        m_paged.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        m_oracle.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        let s1 = m_paged.step_frame_fast(pad, 300_000).unwrap();
        let s2 = m_oracle.step_frame(pad, 300_000).unwrap();
        assert_eq!(s1, s2, "frame {f} step mismatch");
        assert_machines_identical(&m_paged, &m_oracle, &format!("forward f={f}"));
    }

    // Randomized rollback & DirtyHistory delta-restore stress across depths 1..=32
    // AND non-contiguous out-of-order jumps + V14 checkpoint round-trips!
    let mut current_idx = page_hist.len();
    for round in 0..48usize {
        let target = if round < 32 {
            // Cover exact contiguous depths 1..=32 from head (and back)
            let depth = (round % 32) + 1;
            page_hist.len().saturating_sub(depth)
        } else {
            // Non-contiguous arbitrary jump across the full 40-frame history
            rng.range(page_hist.len())
        };
        m_paged.restore_pages(&page_hist[target]).unwrap();
        m_oracle.restore(&full_hist[target]).unwrap();

        // Compare full 4 MiB RDRAM byte-for-byte + sync_digest + digest!
        let ram_p = unsafe { core::slice::from_raw_parts(m_paged.ram_ptr(), m_paged.ram_bytes()) };
        let ram_o = unsafe { core::slice::from_raw_parts(m_oracle.ram_ptr(), m_oracle.ram_bytes()) };
        assert_eq!(ram_p, ram_o, "RDRAM byte mismatch after restore round={round} ({current_idx} -> {target})");
        assert_machines_identical(&m_paged, &m_oracle, &format!("restore round={round} target={target}"));
        current_idx = target;

        // Step 1..3 frames forward from the restored state with new inputs + occasional patch_ram
        let steps = 1 + rng.range(3);
        let mut prev_ps = &page_hist[target];
        let mut temp_saves = Vec::new();
        for k in 0..steps {
            if (round + k) % 6 == 0 {
                let b = (rng.next_u32() & 0xFF) as u16;
                assert!(m_paged.patch_ram(0x0013_1FFF, 1, b));
                assert!(m_oracle.patch_ram(0x0013_1FFF, 1, b));
            }
            let pad = rng.pad();
            m_paged.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            m_oracle.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            let s1 = m_paged.step_frame_fast(pad, 300_000).unwrap();
            let s2 = m_oracle.step_frame(pad, 300_000).unwrap();
            assert_eq!(s1, s2, "replay mismatch round={round} k={k}");
            assert_machines_identical(&m_paged, &m_oracle, &format!("replay round={round} k={k}"));
            temp_saves.push(m_paged.save_pages(Some(prev_ps)));
            prev_ps = temp_saves.last().unwrap();
        }

        // Every 8th round, verify V14 checkpoint round-trip into a brand-new cold Machine!
        if round % 8 == 0 {
            let mut cp = vec![0u8; m_paged.checkpoint_size()];
            m_paged.write_checkpoint(&mut cp).unwrap();
            let mut fresh = cartridge::load(&rom, 4).unwrap();
            fresh.restore_checkpoint(&cp).unwrap();
            assert_machines_identical(&fresh, &m_oracle, &format!("V14 round-trip round={round}"));
            assert_eq!(fresh.rumble_pak_mask(), m_oracle.rumble_pak_mask());
            assert_eq!(fresh.rumble_state(), m_oracle.rumble_state());
            let pad = rng.pad();
            fresh.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            m_oracle.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            assert_eq!(
                fresh.step_frame_fast(pad, 300_000).unwrap(),
                m_oracle.step_frame(pad, 300_000).unwrap()
            );
            assert_machines_identical(&fresh, &m_oracle, &format!("V14 post-step round={round}"));
        }
    }
}

// ============================================================================
// 6. Software RDP Parallel-Band vs Single-Threaded Parity Fuzz (1, 2, 3, 4 workers)
// ============================================================================

fn run_frame_parallel_workers(m: &mut Machine, workers: &mut [rdp::RdpWorker], pad: Pad, budget: u64) -> u64 {
    let n_workers = workers.len();
    let strip_rows = rdp::STRIP_ROWS as usize;
    assert!(m.rdp_begin_frame(pad, budget, true));
    let mut staged_buf: Vec<u8> = Vec::new();
    loop {
        let status = m.rdp_step_chunk();
        if status == 0 {
            return m.rdp_frame_steps();
        }
        assert!(status == 1 || status == 2, "unexpected rdp_step_chunk status {status}");
        let need_init = m.rdp_batch_meta(5) != 0;
        let qlen = m.rdp_queue_len();
        if need_init {
            let c_base = m.rdp_batch_meta(0) as usize;
            let z_base = m.rdp_batch_meta(1) as usize;
            let has_z = m.rdp_batch_meta(2) != 0;
            let fb_w = m.rdp_batch_meta(3) as usize;
            let batch_rows = m.rdp_batch_meta(4) as usize;
            let fb_pixels = fb_w * batch_rows;
            let row_bytes = fb_w * 2;
            let num_strips = batch_rows.div_ceil(strip_rows);

            // Copy initial hidden bits out from Host
            let hfb_ptr = m.rdp_hidden_tmp_ptr(fb_pixels);
            m.rdp_copy_hidden_out(c_base >> 1, fb_pixels);
            let hfb = unsafe { core::slice::from_raw_parts(hfb_ptr, fb_pixels) }.to_vec();
            let hzb = if has_z {
                let ptr = m.rdp_hidden_tmp_ptr(fb_pixels);
                m.rdp_copy_hidden_out(z_base >> 1, fb_pixels);
                unsafe { core::slice::from_raw_parts(ptr, fb_pixels) }.to_vec()
            } else {
                Vec::new()
            };
            let host_ram = unsafe { core::slice::from_raw_parts(m.ram_ptr(), m.ram_bytes()) };

            for (wid, w) in workers.iter_mut().enumerate() {
                let wram = unsafe { core::slice::from_raw_parts_mut(w.ram_ptr_mut(), w.ram_len()) };
                for s in (wid..num_strips).step_by(n_workers) {
                    let r0 = s * strip_rows;
                    let r1 = (r0 + strip_rows).min(batch_rows);
                    let off_b = r0 * row_bytes;
                    let len_b = (r1 - r0) * row_bytes;
                    let off_p = r0 * fb_w;
                    let len_p = (r1 - r0) * fb_w;
                    wram[c_base + off_b..c_base + off_b + len_b]
                        .copy_from_slice(&host_ram[c_base + off_b..c_base + off_b + len_b]);
                    let hdst = unsafe { core::slice::from_raw_parts_mut(w.hidden_buf_ptr_mut(len_p), len_p) };
                    hdst.copy_from_slice(&hfb[off_p..off_p + len_p]);
                    w.load_hidden_from_buf((c_base >> 1) + off_p, len_p);
                    if has_z {
                        wram[z_base + off_b..z_base + off_b + len_b]
                            .copy_from_slice(&host_ram[z_base + off_b..z_base + off_b + len_b]);
                        let hzdst = unsafe { core::slice::from_raw_parts_mut(w.hidden_buf_ptr_mut(len_p), len_p) };
                        hzdst.copy_from_slice(&hzb[off_p..off_p + len_p]);
                        w.load_hidden_from_buf((z_base >> 1) + off_p, len_p);
                    }
                }
            }
            staged_buf.clear();
        }
        if qlen > 0 {
            let qslice = unsafe { core::slice::from_raw_parts(m.rdp_queue_ptr(), qlen) };
            staged_buf.extend_from_slice(qslice);
            m.rdp_queue_clear();
        }
        if status == 2 {
            let c_base = m.rdp_batch_meta(0) as usize;
            let z_base = m.rdp_batch_meta(1) as usize;
            let has_z = m.rdp_batch_meta(2) != 0;
            let fb_w = m.rdp_batch_meta(3) as usize;
            let batch_rows = m.rdp_batch_meta(4) as usize;
            let row_bytes = fb_w * 2;
            let num_strips = batch_rows.div_ceil(strip_rows);

            // Execute all staged packets on every worker
            if !staged_buf.is_empty() {
                for w in workers.iter_mut() {
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut(w.cmd_buf_ptr_mut(staged_buf.len()), staged_buf.len())
                    };
                    dst.copy_from_slice(&staged_buf);
                    w.exec_packets(staged_buf.len()).expect("RdpWorker::exec_packets failed");
                }
                staged_buf.clear();
            }

            let mut c_lo = usize::MAX;
            let mut c_hi = 0usize;
            let mut z_lo = usize::MAX;
            let mut z_hi = 0usize;

            // Merge dirty strips back to host RAM & hidden bits
            for (wid, w) in workers.iter_mut().enumerate() {
                let dc = if n_workers == 1 { u64::MAX } else { w.take_dirty_c_strips() };
                let dz = if n_workers == 1 { u64::MAX } else { w.take_dirty_z_strips() };
                let wram = unsafe { core::slice::from_raw_parts(w.ram_ptr_mut(), w.ram_len()) };
                for s in (wid..num_strips).step_by(n_workers) {
                    let bit = 1u64 << s.min(63);
                    let r0 = s * strip_rows;
                    let r1 = (r0 + strip_rows).min(batch_rows);
                    let off_b = r0 * row_bytes;
                    let len_b = (r1 - r0) * row_bytes;
                    let off_p = r0 * fb_w;
                    let len_p = (r1 - r0) * fb_w;
                    if dc & bit != 0 {
                        let lo = c_base + off_b;
                        let hi = lo + len_b;
                        c_lo = c_lo.min(lo);
                        c_hi = c_hi.max(hi);
                        let hram = unsafe { core::slice::from_raw_parts_mut(m.ram_ptr_mut(), m.ram_bytes()) };
                        hram[lo..hi].copy_from_slice(&wram[lo..hi]);
                        w.store_hidden_to_buf((c_base >> 1) + off_p, len_p);
                        let hsrc = unsafe { core::slice::from_raw_parts(w.hidden_buf_ptr_mut(len_p), len_p) };
                        let htmp = unsafe { core::slice::from_raw_parts_mut(m.rdp_hidden_tmp_ptr(len_p), len_p) };
                        htmp.copy_from_slice(hsrc);
                        m.rdp_copy_hidden_in((c_base >> 1) + off_p, len_p);
                    }
                    if has_z && (dz & bit != 0) {
                        let lo = z_base + off_b;
                        let hi = lo + len_b;
                        z_lo = z_lo.min(lo);
                        z_hi = z_hi.max(hi);
                        let hram = unsafe { core::slice::from_raw_parts_mut(m.ram_ptr_mut(), m.ram_bytes()) };
                        hram[lo..hi].copy_from_slice(&wram[lo..hi]);
                        w.store_hidden_to_buf((z_base >> 1) + off_p, len_p);
                        let hsrc = unsafe { core::slice::from_raw_parts(w.hidden_buf_ptr_mut(len_p), len_p) };
                        let htmp = unsafe { core::slice::from_raw_parts_mut(m.rdp_hidden_tmp_ptr(len_p), len_p) };
                        htmp.copy_from_slice(hsrc);
                        m.rdp_copy_hidden_in((z_base >> 1) + off_p, len_p);
                    }
                }
            }
            if c_lo > c_hi { c_lo = 0; c_hi = 0; }
            if z_lo > z_hi { z_lo = 0; z_hi = 0; }
            m.rdp_sync_done(c_lo, c_hi, z_lo, z_hi);
        }
    }
}

#[test]
fn rdp_parallel_band_vs_single_threaded_parity_fuzz() {
    for &seed in &[
        0x7D90_CAFE_BABE_1234u64,
        0x1122_3344_5566_7788u64,
        0xDEAD_BEEF_0BAD_F00Du64,
    ] {
        rdp_parallel_parity_one_seed(seed);
    }
}

fn rdp_parallel_parity_one_seed(seed: u64) {
    let mut rng = Rng::new(seed);

    // Build a comprehensive randomized RDP display list in RDRAM at 0x0008_0000:
    // - Color FB at 0x0010_0000 (160x96 RGBA5551)
    // - Z-Buffer at 0x0014_0000 (160x96 16-bit)
    // - Source texture + TLUT at 0x0009_0000..0x0009_4000
    const FB_W: u64 = 160;
    const FB_H: u64 = 96;
    const C_BASE: u64 = 0x0010_0000;
    const Z_BASE: u64 = 0x0014_0000;
    const TEX_BASE: u64 = 0x0009_0000;
    const TLUT_BASE: u64 = 0x0009_2000;

    let cmd = |w0: u32, w1: u32| -> u64 { (u64::from(w0) << 32) | u64::from(w1) };
    let set_scissor = |x0: u64, y0: u64, x1: u64, y1: u64| -> u64 {
        (0x2du64 << 56) | (((x0 << 2) & 0xfff) << 44) | (((y0 << 2) & 0xfff) << 32) | (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff)
    };
    let set_c_img = |fmt: u64, size: u64, w: u64, addr: u64| -> u64 {
        (0x3fu64 << 56) | (fmt << 53) | (size << 51) | ((w - 1) << 32) | addr
    };
    let fill_rect = |x0: u64, y0: u64, x1: u64, y1: u64| -> u64 {
        (0x36u64 << 56) | (((x1 << 2) & 0xfff) << 44) | (((y1 << 2) & 0xfff) << 32) | (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff)
    };
    let tex_rect = |flip: bool, x0: u64, y0: u64, x1: u64, y1: u64, tile: u64, s: u16, t: u16, dsdx: u16, dtdy: u16| -> [u64; 2] {
        let op = if flip { 0x25u64 } else { 0x24u64 };
        let w0 = (op << 56) | (((x1 << 2) & 0xfff) << 44) | (((y1 << 2) & 0xfff) << 32) | (tile << 24) | (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
        let w1 = (u64::from(s) << 48) | (u64::from(t) << 32) | (u64::from(dsdx) << 16) | u64::from(dtdy);
        [w0, w1]
    };

    let mut dl: Vec<u64> = Vec::new();
    // 1. Clear Z-buffer & Color buffer via Fill_Rectangle
    dl.push(set_scissor(0, 0, FB_W, FB_H));
    dl.push((0x2fu64 << 56) | (3u64 << 52)); // FILL
    dl.push((0x3eu64 << 56) | Z_BASE);
    dl.push(set_c_img(0, 2, FB_W, Z_BASE));
    dl.push((0x37u64 << 56) | 0xFFFC_FFFC);
    dl.push(fill_rect(0, 0, FB_W - 1, FB_H - 1));
    dl.push(0x27u64 << 56); // Sync_Pipe
    dl.push(set_c_img(0, 2, FB_W, C_BASE));
    dl.push((0x37u64 << 56) | 0x0843_0843);
    dl.push(fill_rect(0, 0, FB_W - 1, FB_H - 1));

    // 2. Load RGBA16 texture via Load_Tile into tile 0 (TMEM 0x000, 16x16)
    dl.push((0x3du64 << 56) | (2u64 << 51) | (15u64 << 32) | TEX_BASE); // Set_Texture_Image RGBA16 w=16
    dl.push(cmd(0x3510_1000, 0x0000_0000)); // Set_Tile 0: RGBA16, line=4 (32B), tmem=0
    dl.push(cmd(0x3400_0000, 0x0003_C03C)); // Load_Tile 0: (0,0)..(15,15)
    dl.push(cmd(0x3200_0000, 0x0003_C03C)); // Set_Tile_Size 0: (0,0)..(15,15)

    // 3. Load 16-entry TLUT into upper TMEM (0x100) via Load_TLUT on tile 1 (CI4)
    dl.push((0x3du64 << 56) | (2u64 << 51) | (15u64 << 32) | TLUT_BASE);
    dl.push(cmd(0x3510_0000 | (0x100), 0x0100_0000)); // Set_Tile 1 at tmem=0x100
    dl.push(cmd(0x3000_0000, 0x0103_C000)); // Load_TLUT tile 1, count=16
    // Load CI8 texture via Load_Block into tile 2 (tmem=0x080)
    dl.push((0x3du64 << 56) | (2u64 << 51) | (15u64 << 32) | (TEX_BASE + 0x400));
    dl.push(cmd(0x3550_0880, 0x0200_0000)); // Set_Tile 2: CI, 16b load, line=2, tmem=0x080
    dl.push(cmd(0x3300_0000, 0x020F_F200)); // Load_Block 256 texels
    dl.push(cmd(0x3548_0880, 0x0200_0000)); // Set_Tile 2: CI8, line=2, tmem=0x080
    dl.push(cmd(0x3200_0000, 0x0203_C03C)); // Set_Tile_Size 2

    // 4. Emit 48 randomized triangles + TexRects + FillRects covering 1-cycle, 2-cycle,
    //    Z-buffered, XLU, fog, alpha compare, AA, COPY, and odd/narrow scissor clips!
    for i in 0..48usize {
        let mode_sel = i % 6;
        // Occasional narrow/odd scissor clip spanning strip boundaries (8-row strips)
        if i % 8 == 3 {
            let sx0 = (rng.range(40) as u64) | 1;
            let sy0 = (rng.range(30) as u64) | 1;
            let sx1 = (sx0 + 40 + rng.range(60) as u64).min(FB_W);
            let sy1 = (sy0 + 20 + rng.range(50) as u64).min(FB_H);
            dl.push(set_scissor(sx0, sy0, sx1, sy1));
        } else if i % 8 == 5 {
            dl.push(set_scissor(0, 0, FB_W, FB_H));
        }

        let prim_col = rng.next_u32();
        let env_col = rng.next_u32();
        let fog_col = rng.next_u32();
        let blend_col = rng.next_u32();
        dl.push((0x3au64 << 56) | ((rng.next_u32() as u64 & 0xff) << 32) | u64::from(prim_col));
        dl.push((0x3bu64 << 56) | u64::from(env_col));
        dl.push((0x38u64 << 56) | u64::from(fog_col));
        dl.push((0x39u64 << 56) | u64::from(blend_col));
        dl.push((0x2eu64 << 56) | ((rng.next_u32() & 0x7FFF) as u64) << 16); // Set_Prim_Depth

        match mode_sel {
            0 => {
                // 1-cycle Z-buffered AA opaque shaded triangle (NOISE + SHADE + PRIM)
                let om = (0x2fu64 << 56)
                    | (0u64 << 52) // 1-cycle
                    | (1u64 << 45) // sample_type
                    | (1u64 << 43) // bi_lerp_0
                    | (1u64 << 13) // alpha_cvg_sel
                    | (1u64 << 6)  // image_read
                    | (1u64 << 5)  // z_upd
                    | (1u64 << 4)  // z_cmp
                    | (1u64 << 3)  // aa_en
                    | (1u64 << 2); // prim_depth
                dl.push(om);
                // (SHADE - PRIM) * ENV + PRIM
                dl.push((0x3cu64 << 56) | 0x0045_F2FF_FFFF_F203u64);
            }
            1 => {
                // 2-cycle textured + fog + XLU blend + alpha compare threshold
                let om = (0x2fu64 << 56)
                    | (1u64 << 52) // 2-cycle
                    | (1u64 << 45)
                    | (1u64 << 43)
                    | (1u64 << 42) // bi_lerp_1
                    | (1u64 << 30) // c1: fog * a_fog + in * (1-a)
                    | (0u64 << 26)
                    | (2u64 << 22)
                    | (1u64 << 18)
                    | (1u64 << 14) // force_blend
                    | (2u64 << 10) // zmode XLU
                    | (1u64 << 6)
                    | (1u64 << 4)
                    | (1u64 << 2)
                    | 1u64; // alpha_compare_en
                dl.push(om);
                // Cycle 0: TEX0 * PRIM; Cycle 1: COMBINED * SHADE
                dl.push((0x3cu64 << 56) | 0x0012_1800_FF00_0F00u64);
            }
            2 => {
                // 1-cycle CI8 TLUT-enabled TexRect / TexRectFlip
                let om = (0x2fu64 << 56) | (1u64 << 47) | (1u64 << 45) | (1u64 << 43) | (1u64 << 13);
                dl.push(om);
                dl.push((0x3cu64 << 56) | 0x00FF_FFFF_FFFF_F1FFu64); // TEX0
                let x0 = rng.range(100) as u64;
                let y0 = rng.range(60) as u64;
                let tr = tex_rect(i & 1 != 0, x0, y0, x0 + 24, y0 + 24, 2, 0, 0, 0x0400, 0x0400);
                dl.extend_from_slice(&tr);
                continue;
            }
            3 => {
                // COPY mode Texture_Rectangle
                let om = (0x2fu64 << 56) | (2u64 << 52) | (1u64 << 0); // COPY + alpha_compare
                dl.push(om);
                let x0 = rng.range(110) as u64;
                let y0 = rng.range(64) as u64;
                let tr = tex_rect(false, x0, y0, x0 + 16, y0 + 16, 0, 0, 0, 0x1000, 0x0400);
                dl.extend_from_slice(&tr);
                continue;
            }
            4 => {
                // 1-cycle FillRect with dithered alpha compare
                let om = (0x2fu64 << 56) | (1u64 << 45) | (1u64 << 43) | 3u64; // dither_alpha_en + alpha_compare
                dl.push(om);
                dl.push((0x3cu64 << 56) | 0x00FF_FFFF_FFFF_F3FFu64); // PRIM
                let x0 = rng.range(120) as u64;
                let y0 = rng.range(70) as u64;
                dl.push(fill_rect(x0, y0, x0 + 22, y0 + 18));
                continue;
            }
            _ => {
                // 2-cycle NOISE + ZMODE_DEC decal triangle
                let om = (0x2fu64 << 56)
                    | (1u64 << 52)
                    | (1u64 << 45)
                    | (1u64 << 43)
                    | (1u64 << 42)
                    | (3u64 << 10) // ZMODE_DEC
                    | (1u64 << 6)
                    | (1u64 << 4)
                    | (1u64 << 2);
                dl.push(om);
                // Cycle 0: NOISE * PRIM; Cycle 1: COMBINED
                dl.push((0x3cu64 << 56) | 0x007E_0000_FFFF_F000u64);
            }
        }

        // Emit flat (0x08) or shaded+Z (0x0d) triangle spanning multiple 8-row strips
        let y0 = rng.range(48) as u32;
        let ym = y0 + 4 + rng.range(20) as u32;
        let y1 = (ym + 4 + rng.range(24) as u32).min(FB_H as u32 - 1);
        let x0 = 4 + rng.range(60) as u32;
        let x1 = x0 + 20 + rng.range(60) as u32;
        let flip = (i & 1) as u32;
        let yh = (y0 * 4) & 0x3fff;
        let ymid = (ym * 4) & 0x3fff;
        let yl = (y1 * 4) & 0x3fff;
        let xl = (x0 << 16) as u32;
        let xh = (x1 << 16) as u32;
        let xm = ((x0 + x1) << 15) as u32;

        if mode_sel == 0 || mode_sel == 5 {
            // Shaded + Z-buffered triangle (op 0x0d, 14 words)
            dl.push(cmd((0x0d << 24) | (flip << 23) | yl, (ymid << 16) | yh));
            dl.push(cmd(xl, 0x0000_4000)); // dxldy
            dl.push(cmd(xh, 0xFFFF_C000)); // dxhdy
            dl.push(cmd(xm, 0x0000_2000)); // dxmdy
            // Shade RGBA integer + frac + dx/de/dy (8 words)
            dl.push(cmd(0x00F0_0080, 0x0040_00FF));
            dl.push(cmd(0x0001_0001, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0001_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            // Z (2 words): z, dzdx, dzde, dzdy
            dl.push(cmd((0x1000 + (i as u32 * 0x100)) << 16, 0x0000_0100));
            dl.push(cmd(0x0000_0080, 0x0000_0040));
        } else {
            // Textured + Shaded triangle (op 0x0e, 20 words)
            dl.push(cmd((0x0e << 24) | (flip << 23) | yl, (ymid << 16) | yh));
            dl.push(cmd(xl, 0x0000_4000));
            dl.push(cmd(xh, 0xFFFF_C000));
            dl.push(cmd(xm, 0x0000_2000));
            for _ in 0..8 {
                dl.push(cmd(0x00C0_00C0, 0x00C0_00FF));
            }
            // Texture S, T, W (8 words)
            dl.push(cmd(0x0000_0000, 0x7FFF_0000));
            dl.push(cmd(0x0020_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0020, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
            dl.push(cmd(0x0000_0020, 0x0000_0000));
            dl.push(cmd(0x0000_0000, 0x0000_0000));
        }
    }

    // 5. Switch to a 32-bit RGBA8888 target (at 0x0018_0000, 64x32) and draw 1-cycle FillRect + Sync_Full!
    dl.push(set_scissor(0, 0, 64, 32));
    dl.push(set_c_img(0, 3, 64, 0x0018_0000)); // RGBA8888 (size=3)
    dl.push((0x2fu64 << 56) | (3u64 << 52));
    dl.push((0x37u64 << 56) | 0x3366_99FF);
    dl.push(fill_rect(0, 0, 63, 31));
    dl.push((0x2fu64 << 56) | (1u64 << 45) | (1u64 << 43));
    dl.push((0x3cu64 << 56) | 0x00FF_FFFF_FFFF_F3FFu64);
    dl.push((0x3au64 << 56) | 0xAABB_CCDD);
    dl.push(fill_rect(8, 4, 48, 28));
    dl.push(0x29u64 << 56); // SYNC_FULL

    let dl_bytes = (dl.len() * 8) as u32;

    // Guest CPU submits the RDRAM display list at 0x0008_0000 on frame 1 and waits for VI
    let mut cpu = Vec::new();
    push_short_vi_setup(&mut cpu, 64, 24);
    li(&mut cpu, T0, 0xA410_0000);
    li(&mut cpu, T1, 0x0008_0000);
    cpu.push(sw(T1, 0, T0)); // DPC_START
    li(&mut cpu, T1, 0x0008_0000 + dl_bytes);
    cpu.push(sw(T1, 4, T0)); // DPC_END
    // Read one pixel from FB after SYNC_FULL to verify host barrier sync
    let wait_dp = cpu.len();
    cpu.push(lui(T2, 0xA430));
    cpu.push(lw(T3, 8, T2));
    cpu.push(andi(T3, T3, rdp::MI_DP as u16));
    cpu.push(beq(T3, ZERO, rel(cpu.len(), wait_dp)));
    cpu.push(NOP);
    li(&mut cpu, T4, 0x8010_0000);
    cpu.push(lw(S0, 0, T4));
    push_wait_vi(&mut cpu);
    let halt_loop = cpu.len();
    push_wait_vi(&mut cpu);
    cpu.push(beq(ZERO, ZERO, rel(cpu.len(), halt_loop)));
    cpu.push(NOP);

    let mut rom = build_cart(&cpu);
    // Stage display list into ROM payload at RDRAM 0x0008_0000 (ROM offset 0x1000 + (0x80000 - 0x400))
    let dl_rom_off = 0x1000 + (0x0008_0000 - 0x400);
    for (i, &w) in dl.iter().enumerate() {
        rom[dl_rom_off + i * 8..dl_rom_off + (i + 1) * 8].copy_from_slice(&w.to_be_bytes());
    }
    // Stage deterministic texture & TLUT data into ROM payload at RDRAM 0x0009_0000..0x0009_2100
    let tex_rom_off = 0x1000 + (TEX_BASE as usize - 0x400);
    for i in 0..0x2200 {
        rom[tex_rom_off + i] = (rng.next_u32() & 0xFF) as u8;
    }

    // Reference: single-threaded software RDP
    let mut m_ref = cartridge::load(&rom, 4).unwrap();
    m_ref.step_frame(Pad::default(), 400_000).unwrap();
    let ref_ram = unsafe { core::slice::from_raw_parts(m_ref.ram_ptr(), m_ref.ram_bytes()) }.to_vec();
    let mut ref_cp = vec![0u8; m_ref.checkpoint_size()];
    m_ref.write_checkpoint(&mut ref_cp).unwrap();

    // Verify parallel band execution produces 100% bit-exact Color FB + Z-buffer + Hidden bits +
    // full V14 checkpoint across 1, 2, 3, and 4 RdpWorkers!
    for worker_count in [1u32, 2, 3, 4] {
        let mut m_par = cartridge::load(&rom, 4).unwrap();
        assert!(m_par.rdp_parallel_enable(true));
        let mut workers: Vec<rdp::RdpWorker> = (0..worker_count)
            .map(|idx| rdp::RdpWorker::new(m_par.ram_bytes(), worker_count, idx))
            .collect();
        run_frame_parallel_workers(&mut m_par, &mut workers, Pad::default(), 400_000);

        let par_ram = unsafe { core::slice::from_raw_parts(m_par.ram_ptr(), m_par.ram_bytes()) };
        if par_ram != &ref_ram[..] {
            let mut diffs = 0usize;
            let mut first = None;
            for (idx, (&a, &b)) in par_ram.iter().zip(ref_ram.iter()).enumerate() {
                if a != b {
                    if first.is_none() {
                        first = Some((idx, a, b));
                    }
                    diffs += 1;
                }
            }
            panic!(
                "parallel RDP ({worker_count} workers) RDRAM diverged: {diffs} differing bytes, first={first:?} (c_base=0x100000, z_base=0x140000)"
            );
        }
        assert_eq!(
            m_par.digest(),
            m_ref.digest(),
            "parallel RDP ({worker_count} workers) digest mismatch"
        );
        assert_eq!(
            m_par.sync_digest(),
            m_ref.sync_digest(),
            "parallel RDP ({worker_count} workers) sync_digest mismatch"
        );
        let mut par_cp = vec![0u8; m_par.checkpoint_size()];
        m_par.write_checkpoint(&mut par_cp).unwrap();
        assert_eq!(
            par_cp, ref_cp,
            "parallel RDP ({worker_count} workers) checkpoint (incl. hidden bits) diverged"
        );
    }
}
