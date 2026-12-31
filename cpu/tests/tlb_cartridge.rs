//! End-to-end cartridge integration tests for VR4300 32-entry COP0 TLB,
//! TLB Refill / Modified exception vectors, 64-bit unaligned LDL/LDR/SDL/SDR,
//! LL/LLD/SC/SCD + ERET, and Version 11 checkpoints.

use longcouch_64::{asm::*, cartridge, cop0, tlb, Pad};

const START: usize = 0x1000;

fn cart_image(words: &[u32]) -> Vec<u8> {
    let mut bytes = vec![0u8; START + (1 << 20)];
    bytes[..4].copy_from_slice(&0x8037_1240u32.to_be_bytes());
    bytes[8..12].copy_from_slice(&0x8000_1000u32.to_be_bytes());
    for (i, w) in words.iter().enumerate() {
        bytes[START + i * 4..START + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    bytes
}

fn dmtc0(rt: u32, rd: u32) -> u32 {
    (16 << 26) | (5 << 21) | (rt << 16) | (rd << 11)
}
fn dmfc0(rt: u32, rd: u32) -> u32 {
    (16 << 26) | (1 << 21) | (rt << 16) | (rd << 11)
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

#[test]
fn tlb_maps_kuseg_data_and_code_marks_dirty_pages_and_round_trips_checkpoint() {
    // Map virtual 0x0000_4000..0x0000_5FFF (two 4 KiB pages) -> physical 0x0002_0000 & 0x0002_1000
    // using TLB entry 3 (Global=1, Valid=1, Dirty=1).
    let pfn_even = (0x20000u32 >> 12) << 6 | 0x1F; // C=3, D=1, V=1, G=1
    let pfn_odd = (0x21000u32 >> 12) << 6 | 0x1F;
    let mut bytes = cart_image(&[
        ori(T0, ZERO, 3),
        mtc0(T0, tlb::INDEX),
        mtc0(ZERO, tlb::PAGE_MASK),
        ori(T0, ZERO, 0x4000),
        dmtc0(T0, tlb::ENTRY_HI),
        ori(T0, ZERO, pfn_even as u16),
        mtc0(T0, tlb::ENTRY_LO0),
        ori(T0, ZERO, pfn_odd as u16),
        mtc0(T0, tlb::ENTRY_LO1),
        tlbwi(),
        // Probe with TLBP -> Index must become 3
        tlbp(),
        mfc0(S0, tlb::INDEX),
        // Store 0xCAFE_BABE through KUSEG even page (0x4010 -> phys 0x20010)
        lui(T1, 0xCAFE),
        ori(T1, T1, 0xBABE),
        ori(T2, ZERO, 0x4010),
        sw(T1, 0, T2),
        // Load back from KUSEG and also jump into KUSEG odd page (0x5000 -> phys 0x21000)
        lw(S1, 0, T2),
        ori(T3, ZERO, 0x5000),
        jalr(RA, T3),
        0,
        // After returning from KUSEG function, verify TLBR reloads entry 3
        mtc0(ZERO, tlb::ENTRY_LO0),
        tlbr(),
        dmfc0(S2, tlb::ENTRY_LO0),
    ]);
    // Place a 2-instruction function at physical 0x21000 (virtual 0x5000): V0 = 0x1337; jr ra; nop
    let kuseg_fn = [ori(V0, ZERO, 0x1337), jr(RA), 0];
    for (i, w) in kuseg_fn.iter().enumerate() {
        bytes[0x21000 + i * 4..0x21000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    let mut m = cartridge::load(&bytes, 4).unwrap();
    let before = m.save_pages(None);

    // Step through TLBWI + TLBP + store, then checkpoint and resume in a fresh machine!
    for _ in 0..16 {
        m.step().unwrap();
    }
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();
    let mut resumed = cartridge::load(&bytes, 4).unwrap();
    resumed.restore_checkpoint(&cp).unwrap();

    for _ in 0..10 {
        m.step().unwrap();
        resumed.step().unwrap();
    }
    assert_eq!(m.digest(), resumed.digest());
    assert_eq!(m.cpu().gpr[S0 as usize], 3);
    assert_eq!(m.cpu().gpr[S1 as usize], 0xFFFF_FFFF_CAFE_BABE);
    assert_eq!(m.cpu().gpr[V0 as usize], 0x1337);
    assert_eq!(m.cpu().gpr[S2 as usize], u64::from(pfn_even));
    assert_eq!(m.peek(0x8002_0010), Some(0xCAFE_BABE));

    // Verify dirty-page tracking captured the virtual KUSEG store to physical 0x20010!
    let after = m.save_pages(Some(&before));
    let expected = m.digest();
    m.restore_pages(&before).unwrap();
    assert_eq!(m.peek(0x8002_0010), Some(0));
    m.restore_pages(&after).unwrap();
    assert_eq!(m.digest(), expected);
    assert_eq!(m.peek(0x8002_0010), Some(0xCAFE_BABE));
}

#[test]
fn tlb_refill_handler_at_0x80000000_installs_mapping_and_resumes_load() {
    // Copy the 7-word TLB Refill handler from 0x8000_2000 into 0x8000_0000 (just like libultra),
    // enable normal exception vectors (BEV=0, ERL=0), and load from unmapped KUSEG 0x0008_0000.
    // The refill handler reads EntryHi (populated by hardware), maps it to physical 0x0003_0000
    // via TLBWR, and ERETs back to transparently complete the LW!
    let mut bytes = cart_image(&[
        lui(A0, 0x8000),
        ori(A1, A0, 0x2000),
        ori(A2, ZERO, 7),
        // copy loop (pc = 0x8000_100c)
        lw(T1, 0, A1),
        sw(T1, 0, A0),
        addiu(A0, A0, 4),
        addiu(A1, A1, 4),
        addiu(A2, A2, -1),
        bne(A2, ZERO, -6),
        0,
        mtc0(ZERO, cop0::STATUS), // BEV=0, ERL=0
        lui(T0, 0x0008),          // unmapped KUSEG 0x0008_0000
        lw(S0, 0, T0),            // triggers TLB Refill -> 0x8000_0000!
        ori(S1, ZERO, 0x55),
    ]);
    // Write expected magic word at physical 0x30000 (ROM offset 0x30000 because payload starts at 0x1000 -> RDRAM 0x1000!)
    bytes[0x30000..0x30004].copy_from_slice(&0x1234_5678u32.to_be_bytes());

    // Refill handler staged at ROM/RDRAM 0x2000 (copied to 0x8000_0000 by guest):
    let pfn = (0x30000u32 >> 12) << 6 | 0x1F;
    let handler = [
        mfc0(K0, tlb::BAD_VADDR),
        ori(K1, ZERO, pfn as u16),
        mtc0(K1, tlb::ENTRY_LO0),
        mtc0(K1, tlb::ENTRY_LO1),
        mtc0(ZERO, tlb::PAGE_MASK),
        tlbwr(),
        ERET,
    ];
    for (i, w) in handler.iter().enumerate() {
        bytes[0x2000 + i * 4..0x2000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    let mut m = cartridge::load(&bytes, 4).unwrap();
    // 3 init + 7*7 copy loop + 2 setup + 1 faulting LW + 7 handler + retried LW + ORI = 63 steps
    for _ in 0..64 {
        m.step().unwrap();
    }
    assert_eq!(m.cpu().gpr[K0 as usize], 0x0008_0000);
    assert_eq!(m.cpu().gpr[S0 as usize], 0x1234_5678);
    assert_eq!(m.cpu().gpr[S1 as usize], 0x55);
}

#[test]
fn unaligned_64bit_ldl_ldr_sdl_sdr_round_trip_at_every_offset() {
    // Store an unaligned 64-bit value at offsets 0..=7 using SDL+SDR, reload via LDL+LDR,
    // and verify dirty-page snapshots capture every byte.
    let val: u64 = 0x0123_4567_89AB_CDEF;
    for off in 0..8i16 {
        let mut code = vec![
            lui(T0, 0x8000),
            ori(T0, T0, 0x3000),
            // Load 64-bit val from 0x8000_2000 into T1
            lui(T2, 0x8000),
            ori(T2, T2, 0x2000),
            (55 << 26) | (T2 << 21) | (T1 << 16), // ld t1, 0(t2)
            sdl(T1, off, T0),
            sdr(T1, off + 7, T0),
            ldl(S0, off, T0),
            ldr(S0, off + 7, T0),
        ];
        code.push(0);
        let mut bytes = cart_image(&code);
        bytes[0x2000..0x2008].copy_from_slice(&val.to_be_bytes());
        let mut m = cartridge::load(&bytes, 4).unwrap();
        let snap0 = m.save_pages(None);
        for _ in 0..9 {
            m.step().unwrap();
        }
        assert_eq!(m.cpu().gpr[S0 as usize], val, "offset {off}");
        let snap1 = m.save_pages(Some(&snap0));
        let want = m.digest();
        m.restore_pages(&snap0).unwrap();
        assert_eq!(m.peek64(0x8000_3000), Some(0));
        m.restore_pages(&snap1).unwrap();
        assert_eq!(m.digest(), want);
        let _ = Pad::default();
    }
}

fn pfn_entry(phys: u32, valid: bool, dirty: bool, global: bool) -> u32 {
    ((phys >> 12) << 6)
        | (3 << 3)
        | (u32::from(dirty) << 2)
        | (u32::from(valid) << 1)
        | u32::from(global)
}

fn setup_vi_regs(c: &mut Vec<u32>) {
    // Configure minimal 320x240 RGBA16 VI scanout so frames complete cleanly.
    c.extend([
        lui(T0, 0xA440),
        ori(T1, ZERO, 0x0002),
        sw(T1, 0x00, T0), // VI_CTRL = RGBA16
        lui(T1, 0x0010),
        sw(T1, 0x04, T0), // VI_ORIGIN = 0x10_0000
        ori(T1, ZERO, 320),
        sw(T1, 0x08, T0), // VI_WIDTH
        ori(T1, ZERO, 0x0200),
        sw(T1, 0x0C, T0), // VI_INTR
        ori(T1, ZERO, 525),
        sw(T1, 0x18, T0), // VI_V_SYNC
        ori(T1, ZERO, 60),
        sw(T1, 0x1C, T0), // VI_H_SYNC (short scanlines for fast tests)
        lui(T1, 0x0000),
        ori(T1, T1, 320),
        sw(T1, 0x24, T0), // VI_H_VIDEO = 0..320
        lui(T1, 0x0000),
        ori(T1, T1, 480),
        sw(T1, 0x28, T0), // VI_V_VIDEO = 0..480 (240 lines)
        ori(T1, ZERO, 0x0400),
        sw(T1, 0x30, T0), // VI_X_SCALE = 1.0
        sw(T1, 0x34, T0), // VI_Y_SCALE = 1.0
    ]);
}

#[test]
fn kuseg_burst_idle_fold_and_overlapping_tlb_match_single_stepping() {
    // Entry 0 (4 KiB): maps 0x7000_0000..0x7000_1FFF -> phys 0x0002_0000 (even, code) & 0x0002_1000 (odd, code/cross-page)
    // Entry 1 (16 KiB): overlaps 0x7000_0000..0x7000_7FFF -> phys 0x0003_0000 (even) & 0x0003_4000 (odd, data)
    // Lowest index (entry 0) must win for 0x7000_0000..0x7000_1FFF while entry 1 serves 0x7000_4000..0x7000_7FFF.
    // Also place a read-only (D=0) page at 0x7001_0000 (entry 2) to verify TLB Modified mid-burst traps identically.
    let mut c = Vec::new();
    setup_vi_regs(&mut c);

    // Install TLB entry 0: 4 KiB pages at 0x7000_0000 -> phys 0x20000, 0x21000
    c.extend([
        ori(T0, ZERO, 0),
        mtc0(T0, tlb::INDEX),
        mtc0(ZERO, tlb::PAGE_MASK),
        lui(T0, 0x7000),
        dmtc0(T0, tlb::ENTRY_HI),
        ori(T0, ZERO, pfn_entry(0x20000, true, true, true) as u16),
        mtc0(T0, tlb::ENTRY_LO0),
        ori(T0, ZERO, pfn_entry(0x21000, true, true, true) as u16),
        mtc0(T0, tlb::ENTRY_LO1),
        tlbwi(),
    ]);

    // Install TLB entry 1: 16 KiB pages at 0x7000_0000 -> phys 0x30000, 0x34000 (overlaps entry 0!)
    c.extend([
        ori(T0, ZERO, 1),
        mtc0(T0, tlb::INDEX),
        ori(T0, ZERO, tlb::PAGE_16K as u16),
        mtc0(T0, tlb::PAGE_MASK),
        lui(T0, 0x7000),
        dmtc0(T0, tlb::ENTRY_HI),
        ori(T0, ZERO, pfn_entry(0x30000, true, true, true) as u16),
        mtc0(T0, tlb::ENTRY_LO0),
        ori(T0, ZERO, pfn_entry(0x34000, true, true, true) as u16),
        mtc0(T0, tlb::ENTRY_LO1),
        tlbwi(),
    ]);

    // Install TLB entry 2: 4 KiB read-only (D=0) page at 0x7001_0000 -> phys 0x28000
    c.extend([
        ori(T0, ZERO, 2),
        mtc0(T0, tlb::INDEX),
        mtc0(ZERO, tlb::PAGE_MASK),
        lui(T0, 0x7001),
        dmtc0(T0, tlb::ENTRY_HI),
        ori(T0, ZERO, pfn_entry(0x28000, true, false, true) as u16),
        mtc0(T0, tlb::ENTRY_LO0),
        ori(T0, ZERO, pfn_entry(0x29000, true, false, true) as u16),
        mtc0(T0, tlb::ENTRY_LO1),
        tlbwi(),
    ]);

    // Copy general exception handler (for TLB Modified) to 0x8000_0180
    c.extend([
        lui(A0, 0x8000),
        ori(A0, A0, 0x0180),
        lui(A1, 0x8000),
        ori(A1, A1, 0x2200),
        ori(A2, ZERO, 6),
        lw(T1, 0, A1),
        sw(T1, 0, A0),
        addiu(A0, A0, 4),
        addiu(A1, A1, 4),
        addiu(A2, A2, -1),
        bne(A2, ZERO, -6),
        0,
        mtc0(ZERO, cop0::STATUS), // BEV=0
        // Jump into KUSEG code at 0x7000_0000!
        lui(T0, 0x7000),
        jr(T0),
        0,
    ]);

    let mut bytes = cart_image(&c);

    // General exception handler at 0x2200 -> skips faulting store by EPC += 4, marks S7 = 0x77, ERET
    let handler = [
        mfc0(K0, cop0::EPC),
        addiu(K0, K0, 4),
        mtc0(K0, cop0::EPC),
        ori(S7, ZERO, 0x77),
        ERET,
        0,
    ];
    for (i, w) in handler.iter().enumerate() {
        bytes[0x2200 + i * 4..0x2200 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    // KUSEG code at virtual 0x7000_0000 (phys 0x20000):
    // 1. Exercise KUSEG data stores/loads (SW/SD/SH/SB/LW/LWU/LD/LH/LHU/LB/LBU) on entry 1 (0x7000_4000)
    //    AND entry 0 (0x7000_0800, verifying lowest-index overlap!).
    // 2. Trigger a TLB Modified exception mid-burst by storing to read-only 0x7001_0000.
    // 3. Jump to a cross-4KiB-page KUSEG idle loop straddling 0x7000_0FF8..0x7000_1004!
    let kuseg_code = [
        lui(T0, 0x7000),
        ori(T1, T0, 0x4000), // entry 1 odd page -> phys 0x34000
        ori(T2, T0, 0x0800), // entry 0 even page -> phys 0x20800 (overlaps entry 1!)
        lui(T3, 0xDEAD),
        ori(T3, T3, 0xBEEF),
        sw(T3, 0, T1),
        (63 << 26) | (T1 << 21) | (T3 << 16) | 8, // sd t3, 8(t1)
        sh(T3, 16, T1),
        sb(T3, 18, T1),
        sw(T3, 0, T2),
        lw(S0, 0, T1),
        (39 << 26) | (T1 << 21) | (S1 << 16),     // lwu s1, 0(t1)
        (55 << 26) | (T1 << 21) | (S2 << 16) | 8, // ld s2, 8(t1)
        lh(S3, 16, T1),
        lhu(S4, 16, T1),
        lb(S5, 18, T1),
        lbu(S6, 18, T1),
        // Read-only store -> must trap to general vector with Mod (ExcCode 1), not write RAM!
        lui(T4, 0x7001),
        sw(T3, 0, T4),
        // Jump to cross-4KiB-page idle loop at 0x7000_0FF8
        ori(T5, T0, 0x0FF8),
        jr(T5),
        0,
    ];
    for (i, w) in kuseg_code.iter().enumerate() {
        bytes[0x20000 + i * 4..0x20000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    // Cross-page KUSEG idle loop:
    // 0x7000_0FF8 (phys 0x20FF8): lw a0, 0(t2)   (reads KUSEG 0x7000_0800 -> phys 0x20800)
    // 0x7000_0FFC (phys 0x20FFC): bne a0, zero, -2 (target 0x7000_0FF8)
    // 0x7000_1000 (phys 0x21000): nop
    bytes[0x20FF8..0x20FFC].copy_from_slice(&lw(A0, 0, T2).to_be_bytes());
    bytes[0x20FFC..0x21000].copy_from_slice(&bne(A0, ZERO, -2).to_be_bytes());
    bytes[0x21000..0x21004].copy_from_slice(&0u32.to_be_bytes());

    let mut fast = cartridge::load(&bytes, 4).unwrap();
    let mut slow = cartridge::load(&bytes, 4).unwrap();
    let mut single = cartridge::load(&bytes, 4).unwrap();
    let mut folded_total = 0u64;

    for f in 0..4 {
        let rf = fast.step_frame_fast(Pad::default(), 200_000).unwrap();
        let rs = slow.step_frame(Pad::default(), 200_000).unwrap();
        assert_eq!(rf, rs, "frame {f} steps");
        single.latch(Pad::default());
        while single.cpu().steps != fast.cpu().steps {
            single.step().unwrap();
        }
        assert_eq!(fast.cpu(), slow.cpu(), "frame {f} cpu vs step_frame");
        assert_eq!(fast.cpu(), single.cpu(), "frame {f} cpu vs step");
        assert_eq!(fast.digest(), slow.digest(), "frame {f} digest vs step_frame");
        assert_eq!(fast.digest(), single.digest(), "frame {f} digest vs step");
        folded_total += fast.frame_profile().idle_steps;
    }

    assert!(folded_total > 10_000, "KUSEG idle loop should fold, got {folded_total}");
    assert_eq!(fast.cpu().gpr[S7 as usize], 0x77, "TLB Modified handler ran");
    assert_eq!(fast.peek(0x8002_8000), Some(0), "read-only page untouched");
    assert_eq!(fast.peek(0x8002_0800), Some(0xDEAD_BEEF), "entry 0 won overlap");
    assert_eq!(fast.peek(0x8003_0800), Some(0), "entry 1 shadowed by entry 0");
    assert_eq!(fast.peek(0x8003_4000), Some(0xDEAD_BEEF), "entry 1 odd page written");
    assert_eq!(fast.cpu().gpr[S0 as usize], 0xFFFF_FFFF_DEAD_BEEF);
    assert_eq!(fast.cpu().gpr[S1 as usize], 0x0000_0000_DEAD_BEEF);
    assert_eq!(fast.cpu().gpr[S2 as usize], 0xFFFF_FFFF_DEAD_BEEF);
}

#[test]
fn tlb_refill_burst_cop0_tlbwr_and_eret_match_single_stepping() {
    // Exercise the KSEG0 TLB Refill handler fast path inside `ram_burst`:
    //   MTC0 PageMask, MFC0 Context, MTC0 EntryLo0/EntryLo1, TLBWR, MTC0 EPC, ERET
    // including:
    //   1. Multiple consecutive KUSEG TLB refills (`0x7000_0000`, `0x7000_2000`, `0x7000_4000`)
    //      verifying exact `TLBWR` Random index parity (`base_steps + done`) and LLbit clear on ERET.
    //   2. Returning via `ERET` when a timer interrupt is already pending in `Cause` while `EXL=1`,
    //      verifying `ram_burst_cop0_mut` bails cleanly and delivers the interrupt at the exact step.
    let mut c = Vec::new();
    setup_vi_regs(&mut c);

    // Copy 10-word TLB refill handler from 0x8000_2000 -> 0x8000_0000
    c.extend([
        lui(A0, 0x8000),
        ori(A1, A0, 0x2000),
        ori(A2, ZERO, 10),
        lw(T1, 0, A1),
        sw(T1, 0, A0),
        addiu(A0, A0, 4),
        addiu(A1, A1, 4),
        addiu(A2, A2, -1),
        bne(A2, ZERO, -6),
        0,
        // Copy 6-word general exception handler (timer IRQ) from 0x8000_2100 -> 0x8000_0180
        lui(A0, 0x8000),
        ori(A0, A0, 0x0180),
        lui(A1, 0x8000),
        ori(A1, A1, 0x2100),
        ori(A2, ZERO, 6),
        lw(T1, 0, A1),
        sw(T1, 0, A0),
        addiu(A0, A0, 4),
        addiu(A1, A1, 4),
        addiu(A2, A2, -1),
        bne(A2, ZERO, -6),
        0,
        // Arm COP0 Compare shortly in the future and enable IP7 + IE (Status = 0x8001)
        mfc0(T0, cop0::COUNT),
        addiu(T0, T0, 30),
        mtc0(T0, cop0::COMPARE),
        ori(T0, ZERO, 0x8001),
        mtc0(T0, cop0::STATUS),
        // Set LLbit = 1 before first refill so we prove ERET clears LLbit identically in burst.
        lui(T2, 0x8003),
        (48 << 26) | (T2 << 21) | (T3 << 16), // ll t3, 0(t2)
        // Trigger 3 distinct TLB refills (even/odd 4 KiB pages backed by 0x30000..0x35000).
        lui(T0, 0x7000),
        lw(S0, 0, T0),
        ori(T1, T0, 0x2000),
        lw(S1, 0, T1),
        ori(T2, T0, 0x4000),
        lw(S2, 0, T2),
        // SC after ERET must fail (returns 0) because ERET cleared LLbit!
        lui(T3, 0x8003),
        ori(S3, ZERO, 0x99),
        (56 << 26) | (T3 << 21) | (S3 << 16), // sc s3, 0(t3)
        // Spin until frame completes
        beq(ZERO, ZERO, -1),
        0,
    ]);

    let mut bytes = cart_image(&c);
    // Seed physical pages 0x30000, 0x32000, 0x34000 with distinct magic values.
    bytes[0x30000..0x30004].copy_from_slice(&0x1111_2222u32.to_be_bytes());
    bytes[0x32000..0x32004].copy_from_slice(&0x3333_4444u32.to_be_bytes());
    bytes[0x34000..0x34004].copy_from_slice(&0x5555_6666u32.to_be_bytes());

    // TLB Refill handler at 0x2000: uses MFC0 Context, MTC0 PageMask/EntryLo0/EntryLo1, TLBWR, ERET.
    // Maps VPN2 (Context >> 4) & 0x7 -> phys base 0x30000 + vpn2*0x2000.
    let refill_10 = [
        mtc0(ZERO, tlb::PAGE_MASK),
        mfc0(K0, tlb::CONTEXT),
        (0 << 26) | (K0 << 16) | (K0 << 11) | (4 << 6) | 2, // srl k0, k0, 4
        andi(K0, K0, 0x0007),
        (0 << 26) | (K0 << 16) | (K0 << 11) | (7 << 6) | 0, // sll k0, k0, 7
        addiu(K0, K0, ((0x30000u32 >> 12) << 6 | 0x1F) as i16),
        mtc0(K0, tlb::ENTRY_LO0),
        mtc0(K0, tlb::ENTRY_LO1),
        tlbwr(),
        ERET,
    ];
    for (i, w) in refill_10.iter().enumerate() {
        bytes[0x2000 + i * 4..0x2000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    // General exception handler at 0x2100: clears IP7 by writing Compare = 0, bumps S4, ERET.
    let irq_handler = [
        mtc0(ZERO, cop0::COMPARE),
        addiu(S4, S4, 1),
        mfc0(K0, cop0::EPC),
        mtc0(K0, cop0::EPC),
        ERET,
        0,
    ];
    for (i, w) in irq_handler.iter().enumerate() {
        bytes[0x2100 + i * 4..0x2100 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    let mut fast = cartridge::load(&bytes, 4).unwrap();
    let mut single = cartridge::load(&bytes, 4).unwrap();
    for f in 0..3 {
        fast.step_frame_fast(Pad::default(), 200_000).unwrap();
        single.latch(Pad::default());
        while single.cpu().steps != fast.cpu().steps {
            single.step().unwrap();
        }
        assert_eq!(fast.cpu(), single.cpu(), "frame {f} cpu mismatch vs single step");
        assert_eq!(fast.digest(), single.digest(), "frame {f} digest mismatch vs single step");
        assert_eq!(
            fast.sync_digest(),
            single.sync_digest(),
            "frame {f} sync_digest mismatch vs single step"
        );
    }
    assert_eq!(fast.cpu().gpr[S0 as usize], 0x1111_2222);
    assert_eq!(fast.cpu().gpr[S1 as usize], 0x3333_4444);
    assert_eq!(fast.cpu().gpr[S2 as usize], 0x5555_6666);
    assert_eq!(fast.cpu().gpr[S3 as usize], 0, "ERET in ram_burst must clear LLbit");
    assert_eq!(fast.cpu().gpr[S4 as usize], 1, "timer IRQ after ERET must fire once");
}

#[test]
fn unaligned_word_and_dword_consult_tlb_and_match_burst_and_exceptions() {
    // Original regression for TLB-mapped LWL/LWR/SWL/SWR and LDL/LDR/SDL/SDR
    // (including KSEG3 0xE010_xxxx unaligned word/dword stores, single-step vs
    // ram_burst parity, dirty-page tracking, V14 checkpoint round-trip, and
    // architectural TLB Refill / Modified exceptions with exact unaligned
    // BadVAddr). @ref LLP 0002#d1
    let lwl = |rt: u32, off: i16, base: u32| (34 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32);
    let lwr = |rt: u32, off: i16, base: u32| (38 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32);
    let swl = |rt: u32, off: i16, base: u32| (42 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32);
    let swr = |rt: u32, off: i16, base: u32| (46 << 26) | (base << 21) | (rt << 16) | (off as u16 as u32);

    // Map KSEG3 0xFFFF_FFFF_E010_C000..0xE010_DFFF:
    //   even page 0xE010_C000 -> phys 0x0004_0000 (RW: C=3, D=1, V=1, G=1)
    //   odd  page 0xE010_D000 -> phys 0x0004_1000 (RW: C=3, D=1, V=1, G=1)
    // Map KSEG3 0xFFFF_FFFF_E010_E000..0xE010_FFFF:
    //   even page 0xE010_E000 -> phys 0x0004_2000 (RO: C=3, D=0, V=1, G=1) -> TLB Modified on store
    //   odd page 0xE010_F000 -> phys 0x0004_3000 for separate dirty tracking
    let pfn_rw0 = (0x40000u32 >> 12) << 6 | 0x1F;
    let pfn_rw1 = (0x41000u32 >> 12) << 6 | 0x1F;
    let pfn_ro0 = (0x42000u32 >> 12) << 6 | 0x1B; // D = 0

    let mut c = Vec::new();
    setup_vi_regs(&mut c);

    // Install general exception handler at 0x8000_0180 (copies 10 words from 0x8000_2100)
    // and TLB refill handler at 0x8000_0000 (copies 10 words from 0x8000_2000).
    for (dst, src) in [(0x0000u16, 0x2000u16), (0x0180u16, 0x2100u16)] {
        c.extend([
            lui(A0, 0x8000),
            ori(A0, A0, dst),
            lui(A1, 0x8000),
            ori(A1, A1, src),
            ori(A2, ZERO, 10),
            lw(T1, 0, A1),
            sw(T1, 0, A0),
            addiu(A0, A0, 4),
            addiu(A1, A1, 4),
            addiu(A2, A2, -1),
            bne(A2, ZERO, -6),
            0,
        ]);
    }

    // Install TLB entry 0 (RW KSEG3 0xE010_C000..DFFF) and entry 1 (RO KSEG3 0xE010_E000..EFFF).
    // Clear BEV so TLB Refill vectors to 0x8000_0000 and General Exception vectors to 0x8000_0180.
    c.extend([
        mtc0(ZERO, cop0::STATUS),
        mtc0(ZERO, tlb::PAGE_MASK),
        mtc0(ZERO, tlb::INDEX),
        lui(T0, 0xE010),
        ori(T0, T0, 0xC000),
        mtc0(T0, tlb::ENTRY_HI),
        ori(T0, ZERO, pfn_rw0 as u16),
        mtc0(T0, tlb::ENTRY_LO0),
        ori(T0, ZERO, pfn_rw1 as u16),
        mtc0(T0, tlb::ENTRY_LO1),
        tlbwi(),
        ori(T0, ZERO, 1),
        mtc0(T0, tlb::INDEX),
        lui(T0, 0xE010),
        ori(T0, T0, 0xE000),
        mtc0(T0, tlb::ENTRY_HI),
        ori(T0, ZERO, pfn_ro0 as u16),
        mtc0(T0, tlb::ENTRY_LO0),
        ori(T0, ZERO, pfn_entry(0x43000, true, true, true) as u16),
        mtc0(T0, tlb::ENTRY_LO1),
        tlbwi(),
        // Execute the test from a mapped PC so the fast path enables TLB access.
        lui(T0, 0xE010),
        ori(T0, T0, 0xC000),
        jr(T0),
        0,
    ]);
    let mapped_code = [
        // Base T0 = 0xE010_D000 (RW odd page, matching KSEG3 0xE010_DBCB pattern)
        lui(T0, 0xE010),
        ori(T0, T0, 0xD000),
        // Build 32-bit pattern 0xA1B2_C3D4 in T1 and 64-bit pattern 0x1122_3344_5566_7788 in T2.
        lui(T1, 0xA1B2),
        ori(T1, T1, 0xC3D4),
        lui(T2, 0x1122),
        ori(T2, T2, 0x3344),
        (T2 << 16) | (T2 << 11) | (16 << 6) | 56, // dsll t2, t2, 16
        ori(T2, T2, 0x5566),
        (T2 << 16) | (T2 << 11) | (16 << 6) | 56, // dsll t2, t2, 16
        ori(T2, T2, 0x7788),
        // Store 32-bit word across unaligned KSEG3 offsets 0xBC9..0xBCC via SWL/SWR, then load back via LWL/LWR.
        swl(T1, 0x0BC9, T0),
        swr(T1, 0x0BCC, T0),
        lwl(S0, 0x0BC9, T0),
        lwr(S0, 0x0BCC, T0),
        // Store 64-bit dword across unaligned KSEG3 offsets 0x013..0x01A via SDL/SDR, then load back via LDL/LDR.
        lui(T0, 0xE010),
        ori(T0, T0, 0xF000),
        sdl(T2, 0x0013, T0),
        sdr(T2, 0x001A, T0),
        ldl(S1, 0x0013, T0),
        ldr(S1, 0x001A, T0),
        // Trigger TLB Modified (ExcCode=1) via SWR to read-only KSEG3 0xE010_E003.
        // Handler records Cause in S2, BadVAddr in S3, and advances EPC += 4.
        lui(T3, 0xE010),
        ori(T3, T3, 0xE000),
        swr(T1, 3, T3),
        // Trigger TLB Refill (TLBS, ExcCode=3) via SWL to unmapped KSEG3 0xE011_0005.
        // Refill handler records Cause in S4, BadVAddr in S5, and advances EPC += 4.
        lui(T4, 0xE011),
        swl(T1, 5, T4),
        // Trigger TLB Refill (TLBL, ExcCode=2) via LDL from unmapped KSEG3 0xE011_0007.
        // Refill handler records Cause in S6, BadVAddr in S7, and advances EPC += 4.
        ldl(T5, 7, T4),
        // Spin until frame completes
        beq(ZERO, ZERO, -1),
        0,
    ];

    // TLB Refill handler (0x8000_0000): shifts previous miss into S4/S5 and stores latest in S6/S7.
    let refill_10 = [
        mfc0(K0, cop0::CAUSE),
        mfc0(K1, tlb::BAD_VADDR),
        addu(S4, S6, ZERO),
        addu(S5, S7, ZERO),
        addu(S6, K0, ZERO),
        addu(S7, K1, ZERO),
        mfc0(K0, cop0::EPC),
        addiu(K0, K0, 4),
        mtc0(K0, cop0::EPC),
        ERET,
    ];
    let general_10 = [
        mfc0(S2, cop0::CAUSE),
        mfc0(S3, tlb::BAD_VADDR),
        mfc0(K0, cop0::EPC),
        addiu(K0, K0, 4),
        mtc0(K0, cop0::EPC),
        ERET,
        0,
        0,
        0,
        0,
    ];
    let mut bytes = cart_image(&c);
    for (i, w) in mapped_code.iter().enumerate() {
        bytes[0x40000 + i * 4..0x40004 + i * 4].copy_from_slice(&w.to_be_bytes());
    }
    for (i, w) in refill_10.iter().enumerate() {
        bytes[0x2000 + i * 4..0x2000 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    for (i, w) in general_10.iter().enumerate() {
        bytes[0x2100 + i * 4..0x2100 + i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }

    let mut fast = cartridge::load(&bytes, 4).unwrap();
    let mut single = cartridge::load(&bytes, 4).unwrap();
    let before = fast.save_pages(None);
    fast.step_frame_fast(Pad::default(), 200_000).unwrap();
    single.latch(Pad::default());
    while single.cpu().steps < fast.cpu().steps {
        single.step().unwrap();
    }

    assert_eq!(fast.cpu(), single.cpu(), "burst vs single-step CPU mismatch");
    assert_eq!(fast.digest(), single.digest(), "burst vs single-step digest mismatch");
    assert_eq!(fast.cpu().gpr[S0 as usize], 0xFFFF_FFFF_A1B2_C3D4u64);
    assert_eq!(fast.cpu().gpr[S1 as usize], 0x1122_3344_5566_7788u64);
    // Physical RDRAM at 0x41BC8..0x41BD0 reflects the unaligned SWL/SWR write.
    assert_eq!(fast.peek(0x8004_1BC8), Some(0x00A1_B2C3));
    assert_eq!(fast.peek(0x8004_1BCC), Some(0xD400_0000));
    // TLB Modified (ExcCode = 1) at exact unaligned virtual address 0xE010_E003.
    assert_eq!((fast.cpu().gpr[S2 as usize] >> 2) & 0x1F, 1);
    assert_eq!(fast.cpu().gpr[S3 as usize], 0xFFFF_FFFF_E010_E003);
    // First refill: SWL -> TLBS (ExcCode = 3) at exact unaligned 0xE011_0005.
    assert_eq!((fast.cpu().gpr[S4 as usize] >> 2) & 0x1F, 3);
    assert_eq!(fast.cpu().gpr[S5 as usize], 0xFFFF_FFFF_E011_0005);
    // Second refill: LDL -> TLBL (ExcCode = 2) at exact unaligned 0xE011_0007.
    assert_eq!((fast.cpu().gpr[S6 as usize] >> 2) & 0x1F, 2);
    assert_eq!(fast.cpu().gpr[S7 as usize], 0xFFFF_FFFF_E011_0007);

    // Dirty-page snapshot and V14 portable checkpoint round-trip.
    let pages = fast.save_pages(Some(&before));
    fast.restore_pages(&before).unwrap();
    assert_eq!(fast.peek(0x8004_1BC8), Some(0));
    assert_eq!(fast.peek(0x8004_3014), Some(0));
    fast.restore_pages(&pages).unwrap();
    assert_eq!(fast.peek(0x8004_1BC8), Some(0x00A1_B2C3));
    assert_eq!(fast.peek(0x8004_3014), Some(0x2233_4455));
    assert_eq!(fast.digest(), single.digest());
    let mut cp = vec![0u8; fast.checkpoint_size()];
    fast.write_checkpoint(&mut cp).unwrap();
    let mut restored = cartridge::load(&bytes, 4).unwrap();
    restored.restore_checkpoint(&cp).unwrap();
    assert_eq!(restored.digest(), fast.digest());


    // Unaligned store to a device register (VI_CTRL 0xA440_0001) still fails closed with Unsupported::Write.
    let dev_rom = cart_image(&[lui(T0, 0xA440), swr(T1, 1, T0)]);
    let mut dev_m = cartridge::load(&dev_rom, 4).unwrap();
    dev_m.step().unwrap();
    assert!(matches!(
        dev_m.step(),
        Err(longcouch_64::Fault::Unmapped {
            addr: 0xFFFF_FFFF_A440_0001,
            ..
        })
    ));
    assert_eq!(
        dev_m.unsupported(),
        Some(longcouch_64::vi::Unsupported::Write { addr: 0x0440_0001 })
    );

    // TLB-mapped virtual address translating to unmapped 4 MiB RDRAM (0x004B_D000):
    // partial loads read zero and partial stores drop silently, matching KSEG0/KSEG1.
    let unmapped_rdram_code = vec![
        mtc0(ZERO, 5), // PageMask = 4 KiB
        mtc0(ZERO, 0), // Index = 0
        lui(T0, 0x0010),
        mtc0(T0, 10), // EntryHi = 0x0010_0000
        // EntryLo0 -> phys 0x004B_D000 (PFN = 0x4BD): (0x4BD << 6) | 0x1F = 0x12F5F
        lui(T0, 0x0001),
        ori(T0, T0, 0x2F5F),
        mtc0(T0, 2), // EntryLo0
        mtc0(ZERO, 3), // EntryLo1 invalid
        tlbwi(),
        lui(T1, 0x0010),
        lui(S0, 0xABCD),
        ori(S0, S0, 0xEF12),
        swl(S0, 0x0410, T1),
        swr(S0, 0x0413, T1),
        lwl(S0, 0x0411, T1), // phys 0x004B_D411, k=1 -> 0x12
        sdl(S0, 0x0418, T1),
        sdr(S0, 0x041F, T1),
        ldl(S0, 0x0419, T1), // phys 0x004B_D419, k=1 -> 0x12
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    let ur_rom = cart_image(&unmapped_rdram_code);
    let mut ur_m = cartridge::load(&ur_rom, 4).unwrap();
    for _ in 0..unmapped_rdram_code.len() - 2 {
        ur_m.step().unwrap();
    }
    assert_eq!(ur_m.cpu().gpr[S0 as usize], 0x12);
}
