//! Differential verification for exact dirty-page snapshot tracking across
//! CPU stores, SWL/SWR, SI DMA, PI DMA, RDP fills, dense churn, and restores.

use longcouch_64::{cartridge, rdp, si, vi, Pad};

fn build_cart(code: &[u32], rom_tail: &[u8]) -> Vec<u8> {
    let payload = 1 << 20;
    let total = 0x1000 + payload + rom_tail.len().div_ceil(4) * 4;
    let mut rom = vec![0u8; total];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    for (i, w) in code.iter().enumerate() {
        let at = 0x1000 + i * 4;
        rom[at..at + 4].copy_from_slice(&w.to_be_bytes());
    }
    let tail_at = 0x1000 + payload;
    rom[tail_at..tail_at + rom_tail.len()].copy_from_slice(rom_tail);
    rom
}

fn ori(rt: u32, rs: u32, imm: u16) -> u32 {
    (13 << 26) | (rs << 21) | (rt << 16) | (imm as u32)
}
fn lui(rt: u32, imm: u16) -> u32 {
    (15 << 26) | (rt << 16) | (imm as u32)
}
fn addiu(rt: u32, rs: u32, imm: i16) -> u32 {
    (9 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}
fn sw(rt: u32, rs: u32, imm: i16) -> u32 {
    (43 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}
fn sb(rt: u32, rs: u32, imm: i16) -> u32 {
    (40 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}
fn sh(rt: u32, rs: u32, imm: i16) -> u32 {
    (41 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}
fn swl(rt: u32, rs: u32, imm: i16) -> u32 {
    (42 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}
fn lw(rt: u32, rs: u32, imm: i16) -> u32 {
    (35 << 26) | (rs << 21) | (rt << 16) | (imm as u16 as u32)
}
fn andi(rt: u32, rs: u32, imm: u16) -> u32 {
    (12 << 26) | (rs << 21) | (rt << 16) | (imm as u32)
}
fn beq(rs: u32, rt: u32, off: i16) -> u32 {
    (4 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32)
}
fn bne(rs: u32, rt: u32, off: i16) -> u32 {
    (5 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32)
}

fn push_li(code: &mut Vec<u32>, r: u32, val: u32) {
    code.push(lui(r, (val >> 16) as u16));
    code.push(ori(r, r, val as u16));
}

fn push_vi_setup(code: &mut Vec<u32>) {
    code.push(lui(8, (vi::VI_BASE >> 16) as u16 | 0xA000));
    code.push(lui(9, (vi::MI_BASE >> 16) as u16 | 0xA000));
    for (reg, val) in [
        (0u32, 0x303u32),
        (1, 0x0020_0000),
        (2, 16),
        (3, 16),
        (9, (0 << 16) | 16),
        (10, (14 << 16) | 16),
        (12, 0x400),
        (13, 0x400),
        (7, 255),
        (6, 17),
    ] {
        push_li(code, 10, val);
        code.push(sw(10, 8, (reg * 4) as i16));
    }
}

#[test]
fn dirty_pages_track_cpu_dma_and_rdp_writes_exactly() {
    // Program exercises:
    // 1. CPU SB/SH/SW/SWL across distinct 4 KiB pages
    // 2. PI DMA from cartridge tail into page 0x180000
    // 3. RDP FillRectangle into framebuffer page 0x200000
    // 4. SI DMA pad read into page 0x190000
    let mut code = Vec::new();
    push_vi_setup(&mut code);

    // Build SI request at 0x8019_0000 (1 pad read)
    push_li(&mut code, 11, 0x8019_0000);
    push_li(&mut code, 10, 0xFF01_0401);
    code.push(sw(10, 11, 0));
    push_li(&mut code, 10, 0xFE00_0000);
    code.push(sw(10, 11, 32));
    push_li(&mut code, 10, 0x0000_0001);
    code.push(sw(10, 11, 60));

    // Build RDP display list at 0x801A_0000 (FillRectangle 16x1 at 0x0020_0000)
    push_li(&mut code, 12, 0x801A_0000);
    let rdp_cmds: [u64; 6] = [
        0x2d00_0000_0004_0004, // scissor [0,16) x [0,1)
        0x2f30_0000_0000_0000, // fill cycle
        0x3f18_000f_0020_0000, // RGBA32 width=16 base=0x200000
        0x3700_0000_1122_33ff, // color
        0x3603_c000_0000_0000, // fill (0,0)..=(15,0)
        0x2900_0000_0000_0000, // sync_full
    ];
    for (i, cmd) in rdp_cmds.iter().enumerate() {
        push_li(&mut code, 10, (*cmd >> 32) as u32);
        code.push(sw(10, 12, (i * 8) as i16));
        push_li(&mut code, 10, *cmd as u32);
        code.push(sw(10, 12, (i * 8 + 4) as i16));
    }

    // Frame counter in r16
    code.push(ori(16, 0, 1));

    let loop_start = code.len();
    // CPU writes on pages 0x150000 (SB), 0x160000 (SH), 0x170000 (SWL)
    push_li(&mut code, 13, 0x8015_0000);
    code.push(sb(16, 13, 7));
    push_li(&mut code, 13, 0x8016_0000);
    code.push(sh(16, 13, 2));
    push_li(&mut code, 13, 0x8017_0000);
    code.push(swl(16, 13, 1));

    // Trigger PI DMA of 32 bytes from ROM 0x1010_1000 -> RDRAM 0x0018_0000 on frame 1
    code.push(ori(10, 0, 1));
    let skip_pi_branch = code.len();
    code.push(0); // placeholder bne
    code.push(0); // nop
    push_li(&mut code, 14, 0xA460_0000);
    push_li(&mut code, 10, 0x0018_0000);
    code.push(sw(10, 14, 0)); // PI_DRAM
    push_li(&mut code, 10, cartridge::ROM + 0x1000 + (1 << 20));
    code.push(sw(10, 14, 4)); // PI_CART
    code.push(ori(10, 0, 31));
    code.push(sw(10, 14, 12)); // PI_WRITE (32 bytes)
    let after_pi = code.len();
    code[skip_pi_branch] = bne(16, 10, (after_pi - skip_pi_branch - 1) as i16);
    // Fix: r10 was overwritten above, reload 1 before bne:
    // Actually bne reads r10 BEFORE the skipped body runs! So r10 == 1 here.

    // On frame 2, update RDP fill color and run RDP list into 0x0020_0000
    code.push(ori(10, 0, 2));
    let skip_rdp_branch = code.len();
    code.push(0);
    code.push(0);
    push_li(&mut code, 14, 0xA410_0000);
    push_li(&mut code, 10, 0x001A_0000);
    code.push(sw(10, 14, (rdp::START - 0x0410_0000) as i16));
    push_li(&mut code, 10, 0x001A_0030);
    code.push(sw(10, 14, (rdp::END - 0x0410_0000) as i16));
    let after_rdp = code.len();
    code[skip_rdp_branch] = bne(16, 10, (after_rdp - skip_rdp_branch - 1) as i16);

    // On frame 3, run SI write + read back into 0x0019_1000
    code.push(ori(10, 0, 3));
    let skip_si_branch = code.len();
    code.push(0);
    code.push(0);
    push_li(&mut code, 14, 0xA480_0000);
    push_li(&mut code, 10, 0x0019_0000);
    code.push(sw(10, 14, 0)); // SI_DRAM_ADDR
    push_li(&mut code, 10, si::PIF_RAM);
    code.push(sw(10, 14, 16)); // PIF_WR64B
    let si_wait1 = code.len();
    code.push(lw(10, 14, 24));
    code.push(andi(10, 10, 1));
    code.push(bne(10, 0, (si_wait1 as isize - code.len() as isize - 1) as i16));
    code.push(0);
    push_li(&mut code, 10, 0x0019_1000);
    code.push(sw(10, 14, 0));
    push_li(&mut code, 10, si::PIF_RAM);
    code.push(sw(10, 14, 4)); // PIF_RD64B
    let si_wait2 = code.len();
    code.push(lw(10, 14, 24));
    code.push(andi(10, 10, 1));
    code.push(bne(10, 0, (si_wait2 as isize - code.len() as isize - 1) as i16));
    code.push(0);
    let after_si = code.len();
    code[skip_si_branch] = bne(16, 10, (after_si - skip_si_branch - 1) as i16);

    // Wait for VI interrupt and acknowledge
    let wait_vi = code.len();
    code.push(lw(10, 9, 8)); // MI_INTERRUPT
    code.push(andi(10, 10, vi::MI_VI as u16));
    code.push(beq(10, 0, (wait_vi as isize - code.len() as isize - 1) as i16));
    code.push(0);
    code.push(sw(0, 8, 16)); // VI_V_CURRENT ack
    code.push(addiu(16, 16, 1));
    code.push(beq(0, 0, (loop_start as isize - code.len() as isize - 1) as i16));
    code.push(0);

    let rom_tail: Vec<u8> = (0u8..32).map(|i| 0xA0u8.wrapping_add(i)).collect();
    let rom = build_cart(&code, &rom_tail);

    let mut m_paged = cartridge::load(&rom, 4).unwrap();
    let mut m_full = cartridge::load(&rom, 4).unwrap();

    let mut page_saves = Vec::new();
    let mut full_saves = Vec::new();

    for f in 0..6u32 {
        let pad = Pad {
            buttons: if f % 2 == 0 { Pad::A } else { 0 },
            x: (f as i8) * 5,
            y: -(f as i8) * 3,
        };
        let p_save = m_paged.save_pages(page_saves.last());
        let f_save = m_full.snapshot();
        page_saves.push(p_save);
        full_saves.push(f_save);

        m_paged.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        m_full.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        let s1 = m_paged.step_frame_fast(pad, 200_000).unwrap();
        let s2 = m_full.step_frame(pad, 200_000).unwrap();
        assert_eq!(s1, s2, "step count diverged on frame {f}");
        assert_eq!(m_paged.digest(), m_full.digest(), "digest diverged on frame {f}");
    }

    // Verify every single saved PageSnapshot restores identically to full Snapshot
    // AND that sequential saves taken during replay also match full snapshots.
    for (idx, (ps, fs)) in page_saves.iter().zip(full_saves.iter()).enumerate().rev() {
        m_paged.restore_pages(ps).unwrap();
        m_full.restore(fs).unwrap();
        assert_eq!(
            m_paged.digest(),
            m_full.digest(),
            "restored digest mismatch at frame {idx}"
        );
        // Step forward 1 frame after restore and verify dirty-tracked save matches full save.
        let pad = Pad {
            buttons: Pad::A,
            x: 12,
            y: -7,
        };
        m_paged.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        m_full.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        m_paged.step_frame_fast(pad, 200_000).unwrap();
        m_full.step_frame(pad, 200_000).unwrap();
        let after_p = m_paged.save_pages(Some(ps));
        let after_f = m_full.snapshot();
        let mut check_p = cartridge::load(&rom, 4).unwrap();
        let mut check_f = cartridge::load(&rom, 4).unwrap();
        check_p.restore_pages(&after_p).unwrap();
        check_f.restore(&after_f).unwrap();
        assert_eq!(
            check_p.digest(),
            check_f.digest(),
            "post-replay dirty save mismatch after frame {idx}"
        );
    }

    // Confirm PI DMA, RDP FillRectangle, and SI DMA all actually landed in RAM.
    m_paged.restore_pages(&page_saves[5]).unwrap();
    assert_eq!(m_paged.peek(0x8018_0000), Some(0xA0A1_A2A3)); // PI DMA
    assert_eq!(m_paged.peek(0x8020_0000), Some(0x1122_33FF)); // RDP FillRectangle
    assert_eq!(m_paged.peek(0x8019_1000), Some(0xFF01_0401)); // SI DMA reply
}

#[test]
fn burst_interpreter_matches_single_step_on_all_diagnostics() {
    // Verify step_frame (using burst loop) and step_frame_fast match exact
    // single-step Machine::step() across demo, arith, timer, video, controller, float.
    let pairs = [
        (longcouch_64::program::machine(), longcouch_64::program::machine()),
        (longcouch_64::arith::machine(), longcouch_64::arith::machine()),
        (longcouch_64::timer::machine(), longcouch_64::timer::machine()),
        (longcouch_64::pattern::machine(), longcouch_64::pattern::machine()),
        (longcouch_64::joypad::machine(), longcouch_64::joypad::machine()),
        (longcouch_64::joypad::float_machine(), longcouch_64::joypad::float_machine()),
    ];
    for (idx, (mut burst, mut single)) in pairs.into_iter().enumerate() {
        for f in 0..8u32 {
            let pad = Pad {
                buttons: if f & 1 == 0 { Pad::A } else { 0 },
                x: (f as i8).wrapping_mul(7),
                y: -(f as i8).wrapping_mul(3),
            };
            burst.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            single.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            let burst_steps = burst.step_frame(pad, 100_000).unwrap();
            single.latch(pad);
            let start = single.cpu().steps;
            let mut count = 0;
            while count < 100_000 {
                single.step().unwrap();
                count += 1;
                if single.cpu().steps.wrapping_sub(start) == burst_steps
                    && single.cpu().pc == burst.cpu().pc
                    && single.digest() == burst.digest()
                {
                    break;
                }
            }
            assert_eq!(
                burst.digest(),
                single.digest(),
                "burst vs single-step mismatch on diagnostic {idx} frame {f}"
            );
        }
    }
}

#[test]
fn host_patch_changes_cached_code_and_survives_incremental_saves() {
    let mut code = Vec::new();
    push_vi_setup(&mut code);
    code.push(lui(11, 0x8018));
    let loop_start = code.len();
    code.push(ori(10, 0, 1));
    code.push(sw(10, 11, 0));
    code.push(beq(0, 0, -3));
    code.push(0);
    let rom = build_cart(&code, &[]);
    for fast in [false, true] {
        let mut host = cartridge::load(&rom, 4).unwrap();
        let mut guest = cartridge::load(&rom, 4).unwrap();
        let step = |m: &mut longcouch_64::Machine| {
            if fast {
                m.step_frame_fast(Pad::default(), 200_000).unwrap();
            } else {
                m.step_frame(Pad::default(), 200_000).unwrap();
            }
        };
        step(&mut host);
        assert_eq!(host.peek(0x8018_0000), Some(1));
        let old = host.save_pages(None);
        let addr = 0x400 + loop_start * 4 + 2;
        assert!(!host.patch_ram(usize::MAX, 2, 0));
        assert!(!host.patch_ram(host.ram_bytes() - 1, 2, 0));
        assert!(!host.patch_ram(addr, 3, 0));
        assert!(host.patch_ram(addr, 2, 42));
        assert!(host.patch_ram(0x30ffff, 2, 0x1234));
        guest.restore_pages(&host.save_pages(Some(&old))).unwrap();
        assert_eq!(guest.digest(), host.digest());
        step(&mut host);
        step(&mut guest);
        assert_eq!(host.peek(0x8018_0000), Some(42));
        assert_eq!(host.digest(), guest.digest());
    }
}
