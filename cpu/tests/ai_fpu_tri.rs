//! Integration tests for VR4300 COP1 FPU, Audio Interface (AI), and RDP
//! Fill_Triangle wired through the cartridge machine, idle folding, dirty-page
//! snapshots, and Version 10 checkpoints.

use longcouch_64::{ai, asm::*, cartridge, cop0, fpu, vi, Pad, RestoreError};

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

fn cop1_op(fmt: u32, ft: u32, fs: u32, fd: u32, funct: u32) -> u32 {
    (17 << 26) | (fmt << 21) | (ft << 16) | (fs << 11) | (fd << 6) | funct
}
fn lwc1(ft: u32, off: i16, base: u32) -> u32 {
    (49 << 26) | (base << 21) | (ft << 16) | (off as u16 as u32)
}
fn ldc1(ft: u32, off: i16, base: u32) -> u32 {
    (53 << 26) | (base << 21) | (ft << 16) | (off as u16 as u32)
}
fn swc1(ft: u32, off: i16, base: u32) -> u32 {
    (57 << 26) | (base << 21) | (ft << 16) | (off as u16 as u32)
}
fn sdc1(ft: u32, off: i16, base: u32) -> u32 {
    (61 << 26) | (base << 21) | (ft << 16) | (off as u16 as u32)
}
fn bc1(kind: u32, off: i16) -> u32 {
    (17 << 26) | (8 << 21) | (kind << 16) | (off as u16 as u32)
}
fn ctc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (6 << 21) | (rt << 16) | (fs << 11)
}
fn cfc1(rt: u32, fs: u32) -> u32 {
    (17 << 26) | (2 << 21) | (rt << 16) | (fs << 11)
}

#[test]
fn fpu_single_double_bc1_checkpoint_and_dirty_stores() {
    // Load two f64 values (including odd FPR f1 under post-IPL3 FR=1), add & multiply,
    // compare with c.lt.d, branch with bc1t (and verify delay slot executes), store via SDC1 & SWC1.
    let mut bytes = cart_image(&[
        lui(T0, 0x8000),
        ori(T0, T0, 0x2000),
        ldc1(1, 0, T0),                       // f1 = 1.5
        ldc1(3, 8, T0),                       // f3 = 2.25
        cop1_op(17, 3, 1, 5, 0),              // add.d f5, f1, f3 -> 3.75
        cop1_op(17, 3, 5, 7, 2),              // mul.d f7, f5, f3 -> 8.4375
        cop1_op(17, 7, 5, 0, 60),             // c.lt.d f5, f7 -> cond = true
        bc1(1, 2),                            // bc1t +2 (skip next after delay)
        ori(V0, ZERO, 11),                    // delay slot executes
        ori(V0, ZERO, 99),                    // skipped
        sdc1(7, 16, T0),                      // store 8.4375 at 0x80002010
        cop1_op(17, 0, 7, 9, 32),             // cvt.s.d f9, f7 -> 8.4375f32
        swc1(9, 24, T0),                      // store 8.4375f32 at 0x80002018
        cfc1(V1, 0),                          // FCR0 -> 0x0B00
        lwc1(11, 24, T0),                     // reload f11
        cop1_op(16, 11, 9, 0, 50),            // c.eq.s f9, f11 -> true
        bc1(2, 1),                            // bc1fl +1 (not taken -> annuls delay slot!)
        ori(A0, ZERO, 77),                    // annulled
        ori(A1, ZERO, 42),                    // reached
    ]);
    bytes[0x2000..0x2008].copy_from_slice(&1.5f64.to_be_bytes());
    bytes[0x2008..0x2010].copy_from_slice(&2.25f64.to_be_bytes());

    let mut m = cartridge::load(&bytes, 4).unwrap();
    let base_snap = m.save_pages(None);

    // Step partway through (right after c.lt.d, before bc1t) and checkpoint!
    for _ in 0..7 {
        m.step().unwrap();
    }
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();

    // Tamper with reserved FCSR bit in checkpoint -> must be rejected.
    let mut bad_cp = cp.clone();
    let sum = bad_cp.len() - 8;
    let fcsr_at = sum
        - m.ram_bytes()
        - longcouch_64::flashram::STATE_BYTES
        - longcouch_64::rdp::STATE_BYTES
        - longcouch_64::tlb::STATE_BYTES
        - ai::STATE_BYTES
        - 4;
    bad_cp[fcsr_at..fcsr_at + 4].copy_from_slice(&0x8000_0000u32.to_be_bytes());
    let h = bad_cp[..sum]
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |acc, &b| {
            (acc ^ b as u64).wrapping_mul(0x100_0000_01b3)
        });
    bad_cp[sum..].copy_from_slice(&h.to_be_bytes());
    let mut checker = cartridge::load(&bytes, 4).unwrap();
    assert_eq!(checker.restore_checkpoint(&bad_cp), Err(RestoreError::Cop0));

    // Resume valid checkpoint in fresh machine and finish both machines.
    checker.restore_checkpoint(&cp).unwrap();
    for _ in 0..10 {
        m.step().unwrap();
        checker.step().unwrap();
    }
    assert_eq!(m.digest(), checker.digest());
    assert_eq!(m.cpu().gpr[V0 as usize], 11);
    assert_eq!(m.cpu().gpr[V1 as usize], fpu::FCR0_VR4300 as u64);
    assert_eq!(m.cpu().gpr[A0 as usize], 0); // bc1fl annulled delay slot
    assert_eq!(m.cpu().gpr[A1 as usize], 42);
    assert_eq!(m.peek64(0x8000_2010), Some(8.4375f64.to_bits()));
    assert_eq!(m.peek(0x8000_2018), Some(8.4375f32.to_bits()));

    // Verify SDC1/SWC1 marked dirty pages so incremental save_pages captures them.
    let after_snap = m.save_pages(Some(&base_snap));
    let expected_digest = m.digest();
    m.restore_pages(&base_snap).unwrap();
    assert_eq!(m.peek64(0x8000_2010), Some(0));
    m.restore_pages(&after_snap).unwrap();
    assert_eq!(m.digest(), expected_digest);
    assert_eq!(m.peek64(0x8000_2010), Some(8.4375f64.to_bits()));
    assert_eq!(m.peek(0x8000_2018), Some(8.4375f32.to_bits()));
}

#[test]
fn fpu_exception_takes_cop0_fpe_with_bd_in_bc1_delay_slot() {
    // Enable exception vector at 0x80000180 (BEV=0, ERL=0), put a trapping CTC1
    // (Cause.E set) in a BC1F delay slot -> must vector to 0x80000180 with ExcCode=15 and BD=1.
    let mut bytes = cart_image(&[
        lui(T1, 0x2000),                // CU1
        mtc0(T1, cop0::STATUS),         // BEV=0, ERL=0, IE=0, CU1=1
        lui(T0, 0x0002),                // bit 17 = Cause E (Unimplemented Op)
        bc1(0, 3),                      // bc1f +3 (cond is false -> taken)
        ctc1(T0, 31),                   // in BC1F delay slot -> traps with EXC_FPE!
        0,
        0,
        0,
    ]);
    // Handler at 0x80000180: just a nop
    bytes[0x180..0x184].copy_from_slice(&0u32.to_be_bytes());
    let mut m = cartridge::load(&bytes, 4).unwrap();
    for _ in 0..5 {
        m.step().unwrap();
    }
    assert_eq!(m.cpu().pc, cop0::VECTOR);
    let c0 = m.cop0().unwrap();
    assert_eq!((c0.cause & cop0::EXC_CODE) >> 2, cop0::EXC_FPE);
    assert_ne!(c0.cause & cop0::BD, 0);
    assert_eq!(c0.epc, 0xFFFF_FFFF_8000_100C); // address of the BC1F branch
}

#[test]
fn ai_dma_polls_byte_status_matches_fast_idle_and_checkpoints_mid_transfer() {
    // Minimal VI + AI cartridge: enqueue 8 stereo samples, poll `lb AI_STATUS` until busy clears,
    // then spin to VI scanout. Compare `step_frame` vs `step_frame_fast` and mid-DMA checkpoint.
    let mut code = Vec::new();
    let emit_vi = |code: &mut Vec<u32>, off: i16, val: u32| {
        code.push(lui(T2, (val >> 16) as u16));
        code.push(ori(T2, T2, val as u16));
        code.push(sw(T2, off, T0));
    };
    code.push(lui(T0, 0xa440));
    emit_vi(&mut code, 0x00, 0x303);
    emit_vi(&mut code, 0x04, 0x4000);
    emit_vi(&mut code, 0x08, 16);
    emit_vi(&mut code, 0x0c, 0x3ff);
    emit_vi(&mut code, 0x1c, 63); // 64 steps/line
    emit_vi(&mut code, 0x24, 16);
    emit_vi(&mut code, 0x28, 32);
    emit_vi(&mut code, 0x30, 0x400);
    emit_vi(&mut code, 0x34, 0x400);
    emit_vi(&mut code, 0x18, 35);

    // Start AI DMA: 32 bytes (8 stereo frames), dacrate=15 -> step_period = 16
    code.push(lui(T1, 0xa450));
    code.push(ori(T2, ZERO, 1));
    code.push(sw(T2, 0x08, T1)); // AI_CONTROL = 1
    code.push(ori(T2, ZERO, 15));
    code.push(sw(T2, 0x10, T1)); // AI_DACRATE = 15
    code.push(sw(T2, 0x14, T1)); // AI_BITRATE = 15
    code.push(ori(T2, ZERO, 0x2000));
    code.push(sw(T2, 0x00, T1)); // AI_DRAM_ADDR = 0x2000
    code.push(ori(T2, ZERO, 32));
    code.push(sw(T2, 0x04, T1)); // AI_LEN = 32

    // Poll AI_STATUS byte 0 bit 6 ($40 = BUSY)
    let poll_idx = code.len();
    code.push((32 << 26) | (T1 << 21) | (T3 << 16) | 0x0c); // lb t3, 0x0c(t1)
    code.push(andi(T3, T3, 0x40));
    code.push(bne(T3, ZERO, -3)); // branch back to poll_idx
    code.push(0); // nop

    // Clear MI_AI and mark completion in V0, then spin
    code.push(sw(ZERO, 0x0c, T1));
    code.push(ori(V0, ZERO, 0x1234));
    let spin_idx = code.len();
    let _ = (poll_idx, spin_idx);
    code.push(beq(ZERO, ZERO, -1));
    code.push(0);

    let mut bytes = cart_image(&code);
    let expected_pcm: [i16; 16] = [
        10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60, 70, -70, 80, -80,
    ];
    for (i, &s) in expected_pcm.iter().enumerate() {
        bytes[0x2000 + i * 2..0x2000 + i * 2 + 2].copy_from_slice(&s.to_be_bytes());
    }

    let mut slow = cartridge::load(&bytes, 4).unwrap();
    let mut fast = cartridge::load(&bytes, 4).unwrap();
    let steps_slow = slow.step_frame(Pad::default(), 50_000).unwrap();
    let steps_fast = fast.step_frame_fast(Pad::default(), 50_000).unwrap();
    assert_eq!(steps_slow, steps_fast);
    assert_eq!(slow.digest(), fast.digest());
    assert_eq!(slow.audio_pcm(), &expected_pcm);
    assert_eq!(fast.audio_pcm(), &expected_pcm);
    assert_eq!(slow.audio_rate(), ai::NTSC_VI_CLOCK / 16);
    assert_eq!(slow.cpu().gpr[V0 as usize], 0x1234);
    assert_eq!(slow.device_peek(vi::MI_INTERRUPT).unwrap() & ai::MI_AI, 0);

    // Mid-DMA checkpoint round-trip resumes bit-identically with remaining PCM!
    let mut mid = cartridge::load(&bytes, 4).unwrap();
    for _ in 0..160 {
        mid.step().unwrap();
    }
    assert_ne!(mid.device_peek(ai::AI_LEN), Some(0));
    let mut cp = vec![0u8; mid.checkpoint_size()];
    mid.write_checkpoint(&mut cp).unwrap();
    let mut resumed = cartridge::load(&bytes, 4).unwrap();
    resumed.restore_checkpoint(&cp).unwrap();
    assert!(resumed.audio_pcm().is_empty()); // restore clears transient output
    let _ = mid.step_frame(Pad::default(), 50_000).unwrap();
    let _ = resumed.step_frame(Pad::default(), 50_000).unwrap();
    assert_eq!(resumed.digest(), slow.digest());
    assert_eq!(mid.digest(), slow.digest());
}

#[test]
fn rdp_fill_triangle_marks_dirty_pages_through_cartridge_bus() {
    // Cartridge executes an RDP list with FillRectangle + FillTriangle into page 0x100000
    // and verifies incremental `save_pages` matches full RAM after restore.
    let mut bytes = cart_image(&[
        lui(T0, 0xa410),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, T0),          // DP_START = 0x2000
        ori(T1, ZERO, 0x2058),  // 11 x 8 = 88 bytes (0x58)
        sw(T1, 4, T0),          // DP_END = 0x2058
    ]);
    let list: [u64; 11] = [
        0x2d00_0000_0050_03c0, // scissor 0..320 x 0..240
        0x2f30_0000_0000_0000, // Fill cycle
        0x3f18_013f_0010_0000, // RGBA32, stride 320, base 0x100000
        0x3700_0000_ff00_00ff, // red
        0x0880_0040_0020_0020, // FillTriangle lft=1, yl=16.0, ym=8.0, yh=8.0
        0x0020_0000_ffff_0000, // xl=32.0, dxldy=-1.0
        0x0010_0000_0000_0000, // xh=16.0, dxhdy=0
        0x0010_0000_0000_0000, // xm=16.0, dxmdy=0
        0x2700_0000_0000_0000, // SyncPipe
        0x2700_0000_0000_0000, // SyncPipe
        0x2900_0000_0000_0000, // SyncFull
    ];
    for (i, w) in list.iter().enumerate() {
        bytes[0x2000 + i * 8..0x2000 + i * 8 + 8].copy_from_slice(&w.to_be_bytes());
    }
    let mut m = cartridge::load(&bytes, 4).unwrap();
    let before = m.save_pages(None);
    for _ in 0..5 {
        m.step().unwrap();
    }
    assert_eq!(m.peek(0x8010_0000 + (8 * 320 + 16) * 4), Some(0xff00_00ff));
    let after = m.save_pages(Some(&before));
    let want_digest = m.digest();
    m.restore_pages(&before).unwrap();
    assert_eq!(m.peek(0x8010_0000 + (8 * 320 + 16) * 4), Some(0));
    m.restore_pages(&after).unwrap();
    assert_eq!(m.digest(), want_digest);
    assert_eq!(m.peek(0x8010_0000 + (8 * 320 + 16) * 4), Some(0xff00_00ff));
}

#[test]
fn pal_and_mpal_cartridges_use_region_vi_clock_for_ai_rate() {
    // PAL ROM (country code 'P') with dacrate = 1551 (49_656_530 / 1552 = 31_995 Hz)
    // and MPAL ROM (country code 'B') with dacrate = 1519 (48_628_316 / 1520 = 31_992 Hz).
    // Also verify V14 checkpoint round-trip preserves the region sample rate and DMA timing.
    for (country, dacrate, expected_clock) in [
        (b'P', 1551u16, ai::PAL_VI_CLOCK),
        (b'B', 1519u16, ai::MPAL_VI_CLOCK),
        (b'E', 1520u16, ai::NTSC_VI_CLOCK),
    ] {
        let code = vec![
            lui(T0, 0xA450),
            ori(T1, ZERO, 1),
            sw(T1, 0x08, T0), // AI_CONTROL = 1
            ori(T1, ZERO, dacrate),
            sw(T1, 0x10, T0), // AI_DACRATE
            ori(T1, ZERO, 0x2000),
            sw(T1, 0x00, T0), // AI_DRAM_ADDR
            ori(T1, ZERO, 32),
            sw(T1, 0x04, T0), // AI_LEN = 32 bytes (8 stereo samples)
            // Short synthetic VI frame (~20,000 steps) so step_frame finishes after emitting PCM.
            lui(T2, 0xA440),
            ori(T1, ZERO, 20),
            sw(T1, 0x18, T2), // VI_V_SYNC
            ori(T1, ZERO, 2999),
            sw(T1, 0x1C, T2), // VI_H_SYNC (3000 steps/line -> 24,000+ steps/frame > 8 * 1552)
            lui(T1, 0x0002),
            ori(T1, T1, 0x0010),
            sw(T1, 0x28, T2), // VI_V_VIDEO
            beq(ZERO, ZERO, -1),
            0,
        ];
        let mut bytes = cart_image(&code);
        bytes[0x3E] = country;
        let expected_pcm: [i16; 16] = [
            100, -100, 200, -200, 300, -300, 400, -400, 500, -500, 600, -600, 700, -700, 800, -800,
        ];
        for (i, &s) in expected_pcm.iter().enumerate() {
            bytes[0x2000 + i * 2..0x2000 + i * 2 + 2].copy_from_slice(&s.to_be_bytes());
        }

        let mut m = cartridge::load(&bytes, 4).unwrap();
        m.step_frame_fast(Pad::default(), 50_000).unwrap();
        let expected_rate = expected_clock / (u32::from(dacrate) + 1);
        assert_eq!(m.audio_rate(), expected_rate);
        assert_eq!(m.audio_pcm(), &expected_pcm);

        // V14 checkpoint restores cleanly and preserves the region's audio rate.
        let mut cp = vec![0u8; m.checkpoint_size()];
        m.write_checkpoint(&mut cp).unwrap();
        let mut resumed = cartridge::load(&bytes, 4).unwrap();
        resumed.restore_checkpoint(&cp).unwrap();
        assert_eq!(resumed.audio_rate(), expected_rate);
        assert_eq!(resumed.digest(), m.digest());
    }
}

#[test]
fn ai_non_status_reads_mirror_len_and_back_to_back_fifo_rate_change_checkpoints() {
    // Guest reads of AI_DRAM_ADDR / AI_CONTROL / AI_DACRATE / AI_BITRATE return AI_LEN,
    // two back-to-back FIFO entries drain across a mid-stream AI_DACRATE change, and V14
    // checkpoint round-trips mid-FIFO identically. @ref LLP 0005#d3
    let code = vec![
        lui(T0, 0xA450),
        ori(T1, ZERO, 1),
        sw(T1, 0x08, T0), // AI_CONTROL = 1
        ori(T1, ZERO, 31),
        sw(T1, 0x10, T0), // AI_DACRATE = 31 (period 32)
        ori(T1, ZERO, 0x2000),
        sw(T1, 0x00, T0), // AI_DRAM_ADDR = 0x2000
        ori(T1, ZERO, 16),
        sw(T1, 0x04, T0), // FIFO[0]: 16 bytes (4 stereo samples)
        ori(T1, ZERO, 0x2010),
        sw(T1, 0x00, T0),
        ori(T1, ZERO, 16),
        sw(T1, 0x04, T0), // FIFO[1]: 16 bytes (4 stereo samples)
        // Read AI_DRAM_ADDR, AI_CONTROL, AI_DACRATE, AI_BITRATE -> all mirror active AI_LEN (16).
        lw(S0, 0x00, T0),
        lw(S1, 0x08, T0),
        lw(S2, 0x10, T0),
        lw(S3, 0x14, T0),
        // Change AI_DACRATE mid-stream to 15 (period 16).
        ori(T1, ZERO, 15),
        sw(T1, 0x10, T0),
        // Short synthetic VI frame so step_frame finishes after both buffers drain.
        lui(T2, 0xA440),
        ori(T1, ZERO, 16),
        sw(T1, 0x18, T2),
        ori(T1, ZERO, 63),
        sw(T1, 0x1C, T2),
        lui(T1, 0x0002),
        ori(T1, T1, 0x000C),
        sw(T1, 0x28, T2),
        beq(ZERO, ZERO, -1),
        0,
    ];
    let mut bytes = cart_image(&code);
    let expected_pcm: [i16; 16] = [
        11, -11, 22, -22, 33, -33, 44, -44, 55, -55, 66, -66, 77, -77, 88, -88,
    ];
    for (i, &s) in expected_pcm.iter().enumerate() {
        bytes[0x2000 + i * 2..0x2000 + i * 2 + 2].copy_from_slice(&s.to_be_bytes());
    }
    let mut m = cartridge::load(&bytes, 4).unwrap();
    // Run through the 4 mirrored register reads + mid-stream rate change (19 steps), checkpoint mid-FIFO.
    for _ in 0..19 {
        m.step().unwrap();
    }
    assert_eq!(m.cpu().gpr[S0 as usize], 16);
    assert_eq!(m.cpu().gpr[S1 as usize], 16);
    assert_eq!(m.cpu().gpr[S2 as usize], 16);
    assert_eq!(m.cpu().gpr[S3 as usize], 16);
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();
    let mut resumed = cartridge::load(&bytes, 4).unwrap();
    resumed.restore_checkpoint(&cp).unwrap();
    m.step_frame_fast(Pad::default(), 50_000).unwrap();
    resumed.step_frame_fast(Pad::default(), 50_000).unwrap();
    assert_eq!(m.digest(), resumed.digest());
    assert_eq!(m.audio_pcm(), &expected_pcm);
    assert_eq!(m.audio_rate(), ai::NTSC_VI_CLOCK / 16);
}
