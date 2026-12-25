//! Cartridge-level integration tests for persistent 1-cycle RDP state,
//! CPU/RSP DPC register bridging, XBUS DMEM command lists, Z-buffering,
//! dirty-page tracking, and V11 checkpoint persistence.
use longcouch_64::{asm::*, cartridge, rdp, vi, Machine, RestoreError};

fn rom_with_code(words: &[u32]) -> Vec<u8> {
    let mut rom = vec![0u8; 0x10_1000];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    for (i, w) in words.iter().enumerate() {
        let at = 0x1000 + i * 4;
        rom[at..at + 4].copy_from_slice(&w.to_be_bytes());
    }
    rom
}

fn put_u64(rom: &mut [u8], ram_off: usize, words: &[u64]) {
    let base = 0x1000 + (ram_off - 0x400);
    for (i, w) in words.iter().enumerate() {
        rom[base + i * 8..base + (i + 1) * 8].copy_from_slice(&w.to_be_bytes());
    }
}

fn run_steps(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

fn mtc0_rsp(rt: u32, rd: u32) -> u32 {
    0x10 << 26 | 4 << 21 | rt << 16 | rd << 11
}

#[test]
fn rsp_xbus_dmem_executes_zbuffered_rdp_marks_dirty_pages_and_raises_mi_dp() {
    // 1-cycle Z-buffered RDP list in RSP DMEM:
    // - Clear Z-buffer at 0x0020_0000 (320x240 16bpp) to 0xFFFF
    // - Clear color buffer at 0x0010_0000 (320x240 16bpp) to 0x0001
    // - Switch to 1-cycle mode with Z compare + Z update + prim Z
    // - Draw Red [0,16)x[0,8) at Z=50, then White [4,12)x[0,8) at Z=100 (occluded!)
    // - Draw White [20,28)x[0,8) at Z=50 over Red [16,32)x[0,8) at Z=100 (occludes!)
    // - Sync_Full -> raises MI_DP.
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    // SAMPLE_TYPE | BI_LERP_0 | ALPHA_DITHER_NO | B_M1A_0_2 (blend color) | IMAGE_READ | Z_SOURCE_SEL | Z_COMPARE | Z_UPDATE
    let mode_1c_z = (0x2fu64 << 56)
        | (1u64 << 45)
        | (1u64 << 43)
        | (3u64 << 36)
        | (2u64 << 30)
        | (1u64 << 6)
        | (1u64 << 5)
        | (1u64 << 4)
        | (1u64 << 2);
    let set_combine = (0x3cu64 << 56) | 0x0000_0010_010f_ffffu64; // unused in blend-color force path
    let set_z_img = (0x3eu64 << 56) | 0x0020_0000;
    let set_c_img = |addr: u64| (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | addr;
    let set_fill = |c: u32| (0x37u64 << 56) | u64::from(c);
    let set_blend = |c: u32| (0x39u64 << 56) | u64::from(c);
    let set_prim_z = |z: u16| (0x2eu64 << 56) | (u64::from(z) << 16);
    let fill_rect = |xh: u64, yh: u64, xl: u64, yl: u64| {
        (0x36u64 << 56) | ((xl << 2) << 44) | ((yl << 2) << 32) | ((xh << 2) << 12) | (yh << 2)
    };
    let sync_pipe = 0x27u64 << 56;
    let sync_full = 0x29u64 << 56;

    let rdp_list = [
        set_scissor,
        mode_fill,
        set_z_img,
        set_c_img(0x0020_0000),
        set_fill(0xffff_ffff),
        fill_rect(0, 0, 31, 7),
        sync_pipe,
        set_c_img(0x0010_0000),
        set_fill(0x0001_0001),
        fill_rect(0, 0, 31, 7),
        mode_1c_z,
        set_combine,
        set_blend(0xff00_00ff),
        set_prim_z(50),
        fill_rect(0, 0, 16, 8),
        sync_pipe,
        set_blend(0xffff_ffff),
        set_prim_z(100),
        fill_rect(4, 0, 12, 8),
        sync_pipe,
        set_blend(0xff00_00ff),
        set_prim_z(100),
        fill_rect(16, 0, 32, 8),
        sync_pipe,
        set_blend(0xffff_ffff),
        set_prim_z(50),
        fill_rect(20, 0, 28, 8),
        sync_full,
    ];
    let list_bytes = (rdp_list.len() * 8) as u16;

    // Tiny RSP IMEM program: MTC0 $0 -> c8 (DPC_START = 0), ORI t0, $0, list_bytes, MTC0 t0 -> c9 (DPC_END), BREAK.
    let rsp_code = [
        mtc0_rsp(0, 8),
        ori(T0, ZERO, list_bytes),
        mtc0_rsp(T0, 9),
        0x0d, // BREAK
    ];

    // CPU program:
    // 1. Set DPC_STATUS = SET_XBUS (bit 1 = 2)
    // 2. Copy RSP code to IMEM (0xA400_1000) and RDP list to DMEM (0xA400_0000)
    // 3. Clear SP_PC = 0 and start RSP (SP_STATUS = CLR_HALT | CLR_BROKE | CLR_INTR | CLR_SSTEP | CLR_INTBREAK = 0xAD)
    // 4. Read DPC_CURRENT and spin until RSP halts.
    let mut cpu = vec![
        lui(T0, 0xa410),
        ori(T1, ZERO, 2), // SET_XBUS
        sw(T1, 12, T0),   // DPC_STATUS
        lui(A0, 0xa400),
    ];
    for (i, &w) in rsp_code.iter().enumerate() {
        cpu.push(lui(T1, (w >> 16) as u16));
        cpu.push(ori(T1, T1, w as u16));
        cpu.push(sw(T1, (0x1000 + i * 4) as i16, A0));
    }
    // Copy RDP list from RDRAM 0x8000_2000 into DMEM 0xA400_0000 via loop.
    cpu.push(lui(A1, 0x8000));
    cpu.push(ori(A1, A1, 0x2000));
    cpu.push(ori(T2, ZERO, list_bytes));
    let loop_idx = cpu.len();
    cpu.push(lw(T3, 0, A1));
    cpu.push(sw(T3, 0, A0));
    cpu.push(addiu(A1, A1, 4));
    cpu.push(addiu(A0, A0, 4));
    cpu.push(addiu(T2, T2, -4));
    let back = (loop_idx as i32 - (cpu.len() as i32 + 1)) as i16;
    cpu.push(bne(T2, ZERO, back));
    cpu.push(0); // delay slot
    // Start RSP
    cpu.push(lui(A2, 0xa408));
    cpu.push(sw(ZERO, 0, A2)); // SP_PC = 0
    cpu.push(lui(A2, 0xa404));
    cpu.push(ori(T1, ZERO, 0xad));
    cpu.push(sw(T1, 16, A2)); // SP_STATUS
    // Spin waiting for MI_DP (bit 5) and DPC_CURRENT
    cpu.push(lui(S0, 0xa410));
    let wait_idx = cpu.len();
    cpu.push(lw(V0, 8, S0)); // DPC_CURRENT
    cpu.push(ori(T4, ZERO, list_bytes));
    let wait_back = (wait_idx as i32 - (cpu.len() as i32 + 1)) as i16;
    cpu.push(bne(V0, T4, wait_back));
    cpu.push(0);
    cpu.push(0);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &rdp_list);

    let mut m = cartridge::load(&rom, 4).unwrap();
    // Save dirty-page baseline BEFORE XBUS draw runs.
    let baseline = m.save_pages(None);

    run_steps(&mut m, 600);
    assert_eq!(m.cpu().gpr[V0 as usize], u64::from(list_bytes));
    assert_eq!(m.device_peek(rdp::STATUS), Some(1));
    assert_eq!(m.device_peek(rdp::CURRENT), Some(u32::from(list_bytes)));
    assert_eq!(
        m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP,
        rdp::MI_DP
    );

    // Check 16bpp Z-buffer occlusion at row 2:
    // x=6 (left overlap): Red Z=50 wins over White Z=100 -> 0xF801
    // x=24 (right overlap): White Z=50 wins over Red Z=100 -> 0xFFFF
    let row2 = 0x8010_0000 + 2 * 320 * 2;
    let px = |m: &Machine, x: u32| -> u16 {
        let word = m.peek(row2 + (x & !1) * 2).unwrap();
        if x & 1 == 0 {
            (word >> 16) as u16
        } else {
            word as u16
        }
    };
    assert_eq!(px(&m, 6), 0xf801);
    assert_eq!(px(&m, 24), 0xffff);
    assert_eq!(px(&m, 18), 0xf801);

    // Dirty-page restore must cleanly undo both color and Z-buffer writes from XBUS!
    let after_xbus = m.save_pages(Some(&baseline));
    m.restore_pages(&baseline).unwrap();
    assert_eq!(px(&m, 6), 0);
    assert_eq!(px(&m, 24), 0);
    m.restore_pages(&after_xbus).unwrap();
    assert_eq!(px(&m, 6), 0xf801);
    assert_eq!(px(&m, 24), 0xffff);
}

#[test]
fn persistent_multi_list_rdp_state_survives_v11_checkpoint_and_rejects_tamper() {
    // List 1 sets scissor, color image, and switches to 1-cycle mode (ends in Sync_Pipe, NO Sync_Full).
    // List 2 inherits that state without re-sending Set_Scissor / Set_Color_Image / Set_Other_Modes,
    // sets Blend_Color and draws a 1-cycle rectangle, ending in Sync_Full.
    let list1 = [
        (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2),
        (0x3fu64 << 56) | (3u64 << 51) | (319u64 << 32) | 0x0010_0000, // RGBA32
        (0x2fu64 << 56) | (3u64 << 38) | (3u64 << 36) | (2u64 << 30), // 1-cycle, no dither, B_M1A_0_2 (blend color)
        0x27u64 << 56,                                  // Sync_Pipe (no MI_DP!)
    ];
    let list2 = [
        (0x39u64 << 56) | 0x1234_56ff,
        (0x36u64 << 56) | ((20u64 << 2) << 44) | ((10u64 << 2) << 32) | ((4u64 << 2) << 12) | (2u64 << 2),
        0x29u64 << 56, // Sync_Full
    ];

    let cpu = [
        lui(T0, 0xa410),
        // Submit List 1 (0x2000..0x2020)
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, T0),
        ori(T1, ZERO, 0x2020),
        sw(T1, 4, T0),
        // Submit List 2 (0x2100..0x2118)
        ori(T1, ZERO, 0x2100),
        sw(T1, 0, T0),
        ori(T1, ZERO, 0x2118),
        sw(T1, 4, T0),
        0,
    ];
    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &list1);
    put_u64(&mut rom, 0x2100, &list2);

    let mut m = cartridge::load(&rom, 4).unwrap();
    run_steps(&mut m, 5);
    // Sync_Pipe must NOT raise MI_DP, and DPC_CURRENT must equal 0x2020.
    assert_eq!(m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP, 0);
    assert_eq!(m.device_peek(rdp::CURRENT), Some(0x2020));

    // Save V11 checkpoint between List 1 and List 2.
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();

    // Tamper with the RDP version byte inside the checkpoint -> must be rejected cleanly.
    let mut bad = cp.clone();
    let sum = bad.len() - 8;
    let rdp_at = sum - m.ram_bytes() - longcouch_64::flashram::STATE_BYTES - rdp::STATE_BYTES;
    bad[rdp_at] = 99;
    let h = bad[..sum]
        .iter()
        .fold(0xcbf2_9ce4_8422_2325u64, |acc, &b| {
            (acc ^ b as u64).wrapping_mul(0x100_0000_01b3)
        });
    bad[sum..].copy_from_slice(&h.to_be_bytes());
    let mut checker = cartridge::load(&rom, 4).unwrap();
    assert_eq!(checker.restore_checkpoint(&bad), Err(RestoreError::Cop0));

    // Resume valid checkpoint and execute List 2 on both machines.
    checker.restore_checkpoint(&cp).unwrap();
    run_steps(&mut m, 4);
    run_steps(&mut checker, 4);

    assert_eq!(m.digest(), checker.digest());
    assert_eq!(
        m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP,
        rdp::MI_DP
    );
    assert_eq!(m.device_peek(rdp::CURRENT), Some(0x2118));
    // Pixel (10, 5) must be blend color RGB 0x123456 with hardware 1-cycle coverage alpha 0xE0.
    assert_eq!(m.peek(0x8010_0000 + (5 * 320 + 10) * 4), Some(0x1234_56e0));
    assert_eq!(m.peek(0x8010_0000 + (5 * 320 + 3) * 4), Some(0));
}

#[test]
fn split_texture_rectangle_across_dpc_end_writes_survives_v14_checkpoint() {
    // Fast3D/F3DEX emits 16-byte Texture_Rectangle (0x24) across two 8-byte DPC_END bumps
    // (and even across XBUS ring-buffer wraps). Verify streaming + mid-command V14 checkpoint.
    let setup = [
        (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2),
        (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | 0x0010_0000, // RGBA16 (size=2)
        (0x3du64 << 56) | (2u64 << 51) | (3u64 << 32) | 0x0000_3000,   // Set_Texture_Image RGBA16 w=4
        (0x35u64 << 56) | (2u64 << 51) | (1u64 << 41),                 // Set_Tile tile 0 RGBA16 line=1
        (0x34u64 << 56) | (12u64 << 12) | 12u64,                       // Load_Tile 4x4
        (0x2fu64 << 56) | (2u64 << 52),                                // CYCLE_TYPE_COPY
    ];
    // Texture_Rectangle (0x24): 2 x 64-bit words split across two separate DPC_END writes.
    let texrect_w0: u64 = (0x24u64 << 56) | ((11u64 << 2) << 44) | ((7u64 << 2) << 32) | ((8u64 << 2) << 12) | (4u64 << 2);
    let texrect_w1: u64 = (4u64 << 26) | (1u64 << 10); // s=0, t=0, dsdx=4.0 (copy), dtdy=1.0
    let sync_full: u64 = 0x29u64 << 56;

    let cpu = [
        lui(T0, 0xa410),
        // Submit setup (6 words = 48 bytes at 0x2000..0x2030) + word 0 of texrect (0x2030..0x2038)
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, T0),
        ori(T1, ZERO, 0x2038),
        sw(T1, 4, T0),
        // Submit word 1 of texrect + Sync_Full from a different address (simulating ring wrap!)
        ori(T1, ZERO, 0x2200),
        sw(T1, 0, T0),
        ori(T1, ZERO, 0x2210),
        sw(T1, 4, T0),
        0,
    ];
    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &setup);
    put_u64(&mut rom, 0x2030, &[texrect_w0]);
    put_u64(&mut rom, 0x2200, &[texrect_w1, sync_full]);
    // 4x4 RGBA16 texture at 0x3000 filled with 0xF801 (red)
    for i in 0..16 {
        let off = 0x1000 + (0x3000 - 0x400) + i * 2;
        rom[off..off + 2].copy_from_slice(&0xf801u16.to_be_bytes());
    }

    let mut m = cartridge::load(&rom, 4).unwrap();
    m.set_profiling(true);
    run_steps(&mut m, 5);
    assert_eq!(m.device_peek(rdp::CURRENT), Some(0x2038));
    assert_eq!(m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP, 0);
    // Pixel (8, 4) not drawn yet because texrect word 1 hasn't arrived.
    let px_word = 0x8010_0000 + (4 * 320 + 8) * 2;
    assert_eq!(m.peek(px_word).unwrap() >> 16, 0);

    // Checkpoint mid-partial-command and restore into a fresh machine.
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();
    let mut resumed = cartridge::load(&rom, 4).unwrap();
    resumed.restore_checkpoint(&cp).unwrap();

    run_steps(&mut m, 4);
    run_steps(&mut resumed, 4);
    assert_eq!(m.digest(), resumed.digest());
    assert_eq!(m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP, rdp::MI_DP);
    assert_eq!(m.peek(px_word).unwrap() >> 16, 0xf801);
    assert_eq!(m.frame_profile().rdp_lists, 2);
    assert_eq!(m.frame_profile().rdp_cmds, 8);
}

#[test]
fn gpu_shadows_survive_rollback_checkpoint_vi_scan_and_patch_ram() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    const FB: u32 = 0x0010_0000;
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c_img = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB);
    let set_fill = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_rect = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    let rdp_list = [set_scissor, mode_fill, set_c_img, set_fill, fill_rect, sync_full];
    let list_end = 0x2000u16 + (rdp_list.len() * 8) as u16;

    // Guest program:
    // Frame 1: configure minimal NTSC VI scanning FB (320x240 RGBA5551), submit RDP red fill,
    //          spin until V_CURRENT wraps (frame ends) before reading FB.
    // Frame 2: read halfword at FB (0x8010_0000) into V0 and halfword at FB+2 into V1, then spin.
    let cpu = [
        // Configure VI registers at 0xA440_0000 so frames complete cleanly.
        lui(T0, 0xa440),
        ori(T1, ZERO, 0x0002), // VI_CTRL = 16-bit RGBA5551
        sw(T1, 0x00, T0),
        lui(T1, 0x0010),       // VI_ORIGIN = 0x0010_0000
        sw(T1, 0x04, T0),
        ori(T1, ZERO, 320),    // VI_WIDTH = 320
        sw(T1, 0x08, T0),
        ori(T1, ZERO, 525),    // VI_V_SYNC = 525
        sw(T1, 0x18, T0),
        lui(T1, 0x0000),
        ori(T1, T1, 320),      // VI_H_VIDEO = [0, 320)
        sw(T1, 0x24, T0),
        ori(T1, ZERO, 480),    // VI_V_VIDEO = [0, 480)
        sw(T1, 0x28, T0),
        ori(T1, ZERO, 1024),   // VI_X_SCALE = 1.0
        sw(T1, 0x30, T0),
        ori(T1, ZERO, 1024),   // VI_Y_SCALE = 1.0
        sw(T1, 0x34, T0),
        // Submit RDP list at 0x2000..list_end
        lui(S0, 0xa410),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, S0),
        ori(T1, ZERO, list_end),
        sw(T1, 4, S0),
        // Wait for frame 1 boundary by watching VI_V_CURRENT reach >= 480 then < 100
        ori(T4, ZERO, 480),
        lw(T2, 0x10, T0),
        sltu(T3, T2, T4),
        bne(T3, ZERO, -3),
        0,
        ori(T4, ZERO, 100),
        lw(T2, 0x10, T0),
        sltu(T3, T2, T4),
        beq(T3, ZERO, -3),
        0,
        // Frame 2: read FB[0] into V0 and FB[2] into V1
        lui(A0, 0x8010),
        0x9480_0000 | (V0 << 16), // lhu v0, 0(a0)
        0x9480_0002 | (V1 << 16), // lhu v1, 2(a0)
        // Idle spin
        beq(ZERO, ZERO, -1),
        0,
    ];
    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &rdp_list);

    let run_gpu_frame = |m: &mut Machine| {
        assert!(m.rdp_begin_frame(Pad::default(), 2_000_000, true));
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => m.rdp_queue_clear(),
                RDP_CHUNK_SYNC => {
                    if m.rdp_batch_meta(6) != 0 {
                        assert!(m.rdp_replay_on_host());
                    } else {
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected rdp_step_chunk status {other}"),
            }
        }
    };

    let mut m_live = cartridge::load(&rom, 4).unwrap();
    assert!(m_live.rdp_gpu_enable(true));
    m_live.set_skip_vi(true);
    run_gpu_frame(&mut m_live);

    // 1. Presentation (`vi_scan_now`) MUST NOT mutate RDRAM or `sync_digest` while rendering red!
    let digest_before_scan = m_live.sync_digest();
    m_live.vi_scan_now();
    assert_eq!(m_live.sync_digest(), digest_before_scan, "vi_scan_now must not mutate sync_digest");
    assert_eq!(
        &m_live.picture().unwrap().rgba[0..4],
        &[255, 0, 0, 255],
        "vi_scan_now must project deferred red shadow onto picture buffer"
    );

    // 2. Capture both paged rollback snapshot AND portable V14 checkpoint after frame 1.
    let snap = m_live.save_pages(None);
    let mut cp = vec![0u8; m_live.checkpoint_size()];
    m_live.write_checkpoint(&mut cp).unwrap();

    // 3. Uninterrupted frame 2 reads 0xF801.
    run_gpu_frame(&mut m_live);
    assert_eq!(m_live.cpu().gpr[V0 as usize], 0xf801);
    assert_eq!(m_live.cpu().gpr[V1 as usize], 0xf801);

    // 4. Paged rollback restore -> frame 2 reads 0xF801 and matches digest bit-for-bit!
    let mut m_rb = cartridge::load(&rom, 4).unwrap();
    assert!(m_rb.rdp_gpu_enable(true));
    m_rb.set_skip_vi(true);
    m_rb.restore_pages(&snap).unwrap();
    run_gpu_frame(&mut m_rb);
    assert_eq!(m_rb.cpu().gpr[V0 as usize], 0xf801);
    assert_eq!(m_rb.sync_digest(), m_live.sync_digest());

    // 5. Portable checkpoint restore on fresh machine -> frame 2 reads 0xF801!
    let mut m_cp = cartridge::load(&rom, 4).unwrap();
    assert!(m_cp.rdp_gpu_enable(true));
    m_cp.set_skip_vi(true);
    m_cp.restore_checkpoint(&cp).unwrap();
    run_gpu_frame(&mut m_cp);
    assert_eq!(m_cp.cpu().gpr[V0 as usize], 0xf801);
    assert_eq!(m_cp.sync_digest(), m_live.sync_digest());

    // 6. Host `patch_ram` onto deferred shadow MUST NOT be undone by subsequent CPU read!
    let mut m_patch = cartridge::load(&rom, 4).unwrap();
    assert!(m_patch.rdp_gpu_enable(true));
    m_patch.set_skip_vi(true);
    m_patch.restore_pages(&snap).unwrap();
    assert!(m_patch.patch_ram(FB as usize, 2, 0x07c1));
    run_gpu_frame(&mut m_patch);
    assert_eq!(m_patch.cpu().gpr[V0 as usize], 0x07c1, "patch_ram value must persist");
    assert_eq!(m_patch.cpu().gpr[V1 as usize], 0xf801, "unpatched neighbor must keep deferred red");
}

#[test]
fn gpu_invalidation_exact_boundary_and_no_adjacent_false_positive() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    const FB: u32 = 0x0010_0000;
    // 320 * 240 * 2 = 0x25800 bytes -> ends mid-page at 0x125800 inside 4 KiB page 0x125.
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c_img = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB);
    let set_fill = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_rect = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    let rdp_list = [set_scissor, mode_fill, set_c_img, set_fill, fill_rect, sync_full];
    let list_end = 0x2000u16 + (rdp_list.len() * 8) as u16;

    // Frame 1: fill FB on GPU.
    // Frame 2: CPU writes halfword at 0x125800 (outside FB, same 4 KiB boundary page 0x125).
    // Frame 3: CPU writes halfword at 0x1257FE (very last halfword inside FB, same page 0x125).
    let wait_vblank = |out: &mut Vec<u32>| {
        out.extend_from_slice(&[
            ori(T4, ZERO, 480),
            lw(T2, 0x10, T0),
            sltu(T3, T2, T4),
            bne(T3, ZERO, -3),
            0,
            ori(T4, ZERO, 100),
            lw(T2, 0x10, T0),
            sltu(T3, T2, T4),
            beq(T3, ZERO, -3),
            0,
        ]);
    };
    let mut cpu = vec![
        lui(T0, 0xa440),
        ori(T1, ZERO, 0x0002),
        sw(T1, 0x00, T0),
        lui(T1, 0x0010),
        sw(T1, 0x04, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x08, T0),
        ori(T1, ZERO, 525),
        sw(T1, 0x18, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x24, T0),
        ori(T1, ZERO, 480),
        sw(T1, 0x28, T0),
        ori(T1, ZERO, 1024),
        sw(T1, 0x30, T0),
        ori(T1, ZERO, 1024),
        sw(T1, 0x34, T0),
        lui(S0, 0xa410),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, S0),
        ori(T1, ZERO, list_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2: write outside FB at 0x8012_5800 (same 4 KiB page as FB's tail).
    cpu.extend_from_slice(&[
        lui(A0, 0x8012),
        ori(T1, ZERO, 0x1234),
        0xa480_5800 | (T1 << 16), // sh t1, 0x5800(a0)
    ]);
    wait_vblank(&mut cpu);
    // Frame 3: write the very last halfword INSIDE FB at 0x8012_57FE.
    cpu.extend_from_slice(&[
        lui(A0, 0x8012),
        ori(T1, ZERO, 0x07c1),
        0xa480_57fe | (T1 << 16), // sh t1, 0x57fe(a0)
        beq(ZERO, ZERO, -1),
        0,
    ]);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &rdp_list);

    let run_gpu_frame = |m: &mut Machine| {
        assert!(m.rdp_begin_frame(Pad::default(), 2_000_000, true));
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => m.rdp_queue_clear(),
                RDP_CHUNK_SYNC => {
                    if m.rdp_batch_meta(6) != 0 {
                        assert!(m.rdp_replay_on_host());
                    } else {
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected rdp_step_chunk status {other}"),
            }
        }
    };

    let mut m = cartridge::load(&rom, 4).unwrap();
    assert!(m.rdp_gpu_enable(true));
    m.set_skip_vi(true);

    // Frame 1: GPU draws FB -> clean, not invalidated.
    run_gpu_frame(&mut m);
    assert_eq!(m.rdp_gpu_poll_invalidated(), u32::MAX);

    // Frame 2: CPU writes 0x125800 (just past FB on shared page 0x125) -> MUST NOT falsely invalidate FB!
    run_gpu_frame(&mut m);
    assert_eq!(
        m.rdp_gpu_poll_invalidated(),
        u32::MAX,
        "adjacent write on shared 4 KiB boundary page must not falsely invalidate GPU FB"
    );

    // Frame 3: CPU writes 0x1257FE (very last halfword inside FB) -> MUST invalidate FB byte-exact!
    run_gpu_frame(&mut m);
    assert_eq!(
        m.rdp_gpu_poll_invalidated(),
        FB,
        "write to last halfword of 320x240 FB must invalidate GPU FB"
    );
}

#[test]
fn gpu_three_peer_checkpoint_export_pending_r2t_rollback_swr_and_cross_backend_parity() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    const FB_A: u32 = 0x0010_0000;
    const FB_B: u32 = 0x0014_0000;
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c_a = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_A);
    let set_c_b = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_B);
    let set_fill_red = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    let set_ti_a = (0x3du64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_A);
    let set_tile0 = (0x35u64 << 56) | (2u64 << 51) | (4u64 << 41);
    let load_tile = (0x34u64 << 56) | (15u64 << 14) | (15u64 << 2);
    let mode_copy = (0x2fu64 << 56) | (2u64 << 52);
    let tex_rect0 = (0x24u64 << 56) | ((15u64 * 4) << 44) | ((15u64 * 4) << 32);
    let tex_rect1 = (4u64 << 26) | (1u64 << 10);

    // List 1 (frame 1): fill FB_A red, SYNC_FULL, then LoadTile from FB_A into TMEM (pending across frame boundary!).
    let list1 = [
        set_scissor,
        mode_fill,
        set_c_a,
        set_fill_red,
        fill_full,
        sync_full,
        set_ti_a,
        set_tile0,
        load_tile,
    ];
    let list1_end = 0x2000u16 + (list1.len() * 8) as u16;
    // List 2 (frame 2): draw FB_B using the pending TMEM loaded in frame 1!
    let list2 = [set_c_b, mode_copy, tex_rect0, tex_rect1, sync_full];
    let list2_start = 0x2100u16;
    let list2_end = list2_start + (list2.len() * 8) as u16;

    let wait_vblank = |out: &mut Vec<u32>| {
        out.extend_from_slice(&[
            ori(T4, ZERO, 480),
            lw(T2, 0x10, T0),
            sltu(T3, T2, T4),
            bne(T3, ZERO, -3),
            0,
            ori(T4, ZERO, 100),
            lw(T2, 0x10, T0),
            sltu(T3, T2, T4),
            beq(T3, ZERO, -3),
            0,
        ]);
    };
    let mut cpu = vec![
        lui(T0, 0xa440),
        ori(T1, ZERO, 0x0002),
        sw(T1, 0x00, T0),
        lui(T1, 0x0010),
        sw(T1, 0x04, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x08, T0),
        ori(T1, ZERO, 525),
        sw(T1, 0x18, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x24, T0),
        ori(T1, ZERO, 480),
        sw(T1, 0x28, T0),
        ori(T1, ZERO, 1024),
        sw(T1, 0x30, T0),
        ori(T1, ZERO, 1024),
        sw(T1, 0x34, T0),
        // Frame 1: submit list1 (fill FB_A red + pending LoadTile from FB_A)
        lui(S0, 0xa410),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, S0),
        ori(T1, ZERO, list1_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2: submit list2 (copy pending TMEM into FB_B), wait vblank
    cpu.extend_from_slice(&[
        ori(T1, ZERO, list2_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, list2_end),
        sw(T1, 4, S0),
    ]);
    wait_vblank(&mut cpu);
    // Frame 3: unaligned SWR store of 0x1234 into FB_A+2, then read FB_B[0] -> V0 and FB_A[2] -> V1.
    cpu.extend_from_slice(&[
        lui(A0, 0x8010),
        ori(T1, ZERO, 0x1234),
        0xb880_0003 | (T1 << 16), // swr t1, 3(a0) -> writes 0x1234 at FB_A+2..4
        lui(A1, 0x8014),
        0x94a0_0000 | (V0 << 16), // lhu v0, 0(a1) -> FB_B[0] must be 0xf801!
        0x9480_0002 | (V1 << 16), // lhu v1, 2(a0) -> FB_A[2] must keep 0x1234!
        beq(ZERO, ZERO, -1),
        0,
    ]);
    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &list1);
    put_u64(&mut rom, list2_start as usize, &list2);

    let run_gpu_frame = |m: &mut Machine| {
        assert!(m.rdp_begin_frame(Pad::default(), 2_000_000, true));
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => m.rdp_queue_clear(),
                RDP_CHUNK_SYNC => {
                    if m.rdp_batch_meta(6) != 0 {
                        assert!(m.rdp_replay_on_host());
                    } else {
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected rdp_step_chunk status {other}"),
            }
        }
    };

    let mut exporter = cartridge::load(&rom, 4).unwrap();
    let mut bystander = cartridge::load(&rom, 4).unwrap();
    let mut sw_ref = cartridge::load(&rom, 4).unwrap();
    assert!(exporter.rdp_gpu_enable(true));
    assert!(bystander.rdp_gpu_enable(true));
    exporter.set_skip_vi(true);
    bystander.set_skip_vi(true);
    sw_ref.set_skip_vi(true);

    // Frame 1: run all 3 peers. Exporter exports V14 checkpoint mid-game (with pending LoadTile!).
    run_gpu_frame(&mut exporter);
    run_gpu_frame(&mut bystander);
    assert!(sw_ref.step_frame_fast(Pad::default(), 2_000_000).unwrap() > 0);

    let mut cp = vec![0u8; exporter.checkpoint_size()];
    exporter.write_checkpoint(&mut cp).unwrap();
    let snap = exporter.save_pages(None);

    // Late joiner (GPU) restores from V14 checkpoint; rollback peer restores from paged snapshot;
    // cross-backend SW peer restores from the GPU snapshot!
    let mut joiner = cartridge::load(&rom, 4).unwrap();
    assert!(joiner.rdp_gpu_enable(true));
    joiner.set_skip_vi(true);
    joiner.restore_checkpoint(&cp).unwrap();

    let mut rb_peer = cartridge::load(&rom, 4).unwrap();
    assert!(rb_peer.rdp_gpu_enable(true));
    rb_peer.set_skip_vi(true);
    rb_peer.restore_pages(&snap).unwrap();

    let mut cross_sw = cartridge::load(&rom, 4).unwrap();
    cross_sw.set_skip_vi(true);
    cross_sw.restore_pages(&snap).unwrap();

    // All 5 peers MUST agree on BOTH `sync_digest()` and `digest()` immediately after frame 1!
    let d1 = sw_ref.sync_digest();
    assert_eq!(exporter.sync_digest(), d1, "exporter frame 1 sync_digest must match SW");
    assert_eq!(bystander.sync_digest(), d1, "bystander frame 1 sync_digest must match SW");
    assert_eq!(joiner.sync_digest(), d1, "joiner frame 1 sync_digest must match SW");
    assert_eq!(rb_peer.sync_digest(), d1, "rb_peer frame 1 sync_digest must match SW");
    assert_eq!(cross_sw.sync_digest(), d1, "cross_sw frame 1 sync_digest must match SW");

    // Frame 2 & Frame 3: all 5 peers continue and MUST agree on every frame AND read 0xf801 & 0x1234!
    for frame in 2..=3 {
        run_gpu_frame(&mut exporter);
        run_gpu_frame(&mut bystander);
        run_gpu_frame(&mut joiner);
        run_gpu_frame(&mut rb_peer);
        assert!(sw_ref.step_frame_fast(Pad::default(), 2_000_000).unwrap() > 0);
        assert!(cross_sw.step_frame_fast(Pad::default(), 2_000_000).unwrap() > 0);
        let d = sw_ref.sync_digest();
        assert_eq!(exporter.sync_digest(), d, "exporter frame {frame} sync_digest mismatch");
        assert_eq!(bystander.sync_digest(), d, "bystander frame {frame} sync_digest mismatch");
        assert_eq!(joiner.sync_digest(), d, "joiner frame {frame} sync_digest mismatch");
        assert_eq!(rb_peer.sync_digest(), d, "rb_peer frame {frame} sync_digest mismatch");
        assert_eq!(cross_sw.sync_digest(), d, "cross_sw frame {frame} sync_digest mismatch");
    }
    for (name, m) in [
        ("exporter", &exporter),
        ("bystander", &bystander),
        ("joiner", &joiner),
        ("rb_peer", &rb_peer),
        ("cross_sw", &cross_sw),
        ("sw_ref", &sw_ref),
    ] {
        assert_eq!(m.cpu().gpr[V0 as usize], 0xf801, "{name} lost pending R2T texture");
        assert_eq!(m.cpu().gpr[V1 as usize], 0x1234, "{name} lost SWR write on shadow replay");
    }
}

#[test]
fn gpu_round3_page_digest_disable_distant_invalidation_and_rollback_tmem() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};
    const FB1: u32 = 0x0010_0000;
    const FB2: u32 = 0x0020_0000;
    const FB3: u32 = 0x0030_0000;
    let set_scissor = (0x2du64 << 56) | (((320u64 * 4) << 12) | (240u64 * 4));
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_ci = |addr: u32| (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(addr);
    let set_fill_red = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    let set_ti1 = (0x3du64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB1);
    let set_tile0 = (0x35u64 << 56) | (2u64 << 51) | (4u64 << 41);
    let load_tile = (0x34u64 << 56) | (15u64 << 14) | (15u64 << 2);
    let mode_copy = (0x2fu64 << 56) | (2u64 << 52);
    let tex_rect0 = (0x24u64 << 56) | ((15u64 * 4) << 44) | ((15u64 * 4) << 32);
    let tex_rect1 = (4u64 << 26) | (1u64 << 10);

    // List 1 (frame 1): draw 3 distant 320x240 targets (FB1, FB2, FB3) + pending LoadTile from FB1.
    let list1 = [
        set_scissor,
        mode_fill,
        set_ci(FB1),
        set_fill_red,
        fill_full,
        sync_full,
        set_ci(FB2),
        set_fill_red,
        fill_full,
        sync_full,
        set_ci(FB3),
        set_fill_red,
        fill_full,
        sync_full,
        set_ti1,
        set_tile0,
        load_tile,
    ];
    let list1_end = 0x2000u16 + (list1.len() * 8) as u16;
    // List 2 (frame 2): draw FB3 using pending TMEM loaded in frame 1.
    let list2 = [set_ci(FB3), mode_copy, tex_rect0, tex_rect1, sync_full];
    let list2_start = 0x2180u16;
    let list2_end = list2_start + (list2.len() * 8) as u16;

    let wait_vblank = |out: &mut Vec<u32>| {
        out.extend_from_slice(&[
            ori(T4, ZERO, 480),
            lw(T2, 0x10, T0),
            sltu(T3, T2, T4),
            bne(T3, ZERO, -3),
            0,
            ori(T4, ZERO, 100),
            lw(T2, 0x10, T0),
            sltu(T3, T2, T4),
            beq(T3, ZERO, -3),
            0,
        ]);
    };
    let mut cpu = vec![
        lui(T0, 0xa440),
        ori(T1, ZERO, 0x0002),
        sw(T1, 0x00, T0),
        lui(T1, 0x0010),
        sw(T1, 0x04, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x08, T0),
        ori(T1, ZERO, 525),
        sw(T1, 0x18, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x24, T0),
        ori(T1, ZERO, 480),
        sw(T1, 0x28, T0),
        ori(T1, ZERO, 1024),
        sw(T1, 0x30, T0),
        ori(T1, ZERO, 1024),
        sw(T1, 0x34, T0),
        lui(S0, 0xa410),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0, S0),
        ori(T1, ZERO, list1_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2: read FB1 (disarms shadow), write last halfword of FB2 (0x2257fe), then submit list2.
    cpu.extend_from_slice(&[
        lui(A0, 0x8010),
        0x9480_0000 | (V0 << 16), // lhu v0, 0(FB1)
        lui(A1, 0x8022),
        ori(T1, ZERO, 0x07c1),
        (0x29 << 26) | (A1 << 21) | (T1 << 16) | 0x57fe, // sh t1, 0x57fe(a1) -> 0x2257fe!
        ori(T1, ZERO, list2_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, list2_end),
        sw(T1, 4, S0),
    ]);
    wait_vblank(&mut cpu);
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, 0x2000, &list1);
    put_u64(&mut rom, list2_start as usize, &list2);

    let run_gpu_frame = |m: &mut Machine, captured_packets: &mut Vec<Vec<u8>>| {
        assert!(m.rdp_begin_frame(Pad::default(), 2_000_000, true));
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => {
                    let len = m.rdp_queue_len();
                    let ptr = m.rdp_queue_ptr();
                    let bytes = if len > 0 && !ptr.is_null() {
                        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
                    } else {
                        Vec::new()
                    };
                    captured_packets.push(bytes);
                    m.rdp_queue_clear();
                }
                RDP_CHUNK_SYNC => {
                    if m.rdp_batch_meta(6) != 0 {
                        assert!(m.rdp_replay_on_host());
                    } else {
                        let len = m.rdp_queue_len();
                        let ptr = m.rdp_queue_ptr();
                        if len > 0 && !ptr.is_null() {
                            captured_packets.push(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec());
                        }
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected rdp_step_chunk status {other}"),
            }
        }
    };

    // Run frame 1 in GPU mode.
    let mut m = cartridge::load(&rom, 4).unwrap();
    assert!(m.rdp_gpu_enable(true));
    m.set_skip_vi(true);
    let mut pkts = Vec::new();
    run_gpu_frame(&mut m, &mut pkts);
    while m.rdp_gpu_poll_invalidated() != u32::MAX {}

    // 1. Astra API #1: `PageSnapshot::begin_digest()` MUST match `Machine::digest()` on deferred state!
    let snap = m.save_pages(None);
    let mut pd = snap.begin_digest();
    let page_digest = loop {
        if let Some(h) = pd.advance(4096) {
            break h;
        }
    };
    assert_eq!(page_digest, m.digest(), "PageSnapshot::begin_digest must match Machine::digest on deferred GPU fills");

    // 2. Astra API #2: Disabling GPU mode via `rdp_gpu_enable(false)` must preserve deferred pixels & digest!
    let mut m_disable = cartridge::load(&rom, 4).unwrap();
    assert!(m_disable.rdp_gpu_enable(true));
    m_disable.set_skip_vi(true);
    m_disable.restore_pages(&snap).unwrap();
    let digest_before = m_disable.sync_digest();
    assert!(m_disable.rdp_gpu_enable(false));
    assert_eq!(m_disable.sync_digest(), digest_before, "rdp_gpu_enable(false) must preserve sync_digest");
    assert_eq!(
        (m_disable.peek(0x8000_0000 | FB1).unwrap() >> 16) as u16,
        0xf801,
        "rdp_gpu_enable(false) must materialize deferred FB1"
    );

    // 3. Opus B4 + Astra #3: Restore 1-frame rollback snapshot, call rdp_reset_worker_tmem(),
    //    and run frame 2 -> the emitted packet MUST begin with PKT_INIT_STATE(include_tmem=1)
    //    carrying 0xf801 in TMEM[0]!
    let mut m_rb = cartridge::load(&rom, 4).unwrap();
    assert!(m_rb.rdp_gpu_enable(true));
    m_rb.set_skip_vi(true);
    m_rb.restore_pages(&snap).unwrap();
    m_rb.rdp_reset_worker_tmem();
    pkts.clear();
    run_gpu_frame(&mut m_rb, &mut pkts);
    assert!(!pkts.is_empty(), "frame 2 must emit a GPU packet");
    let pkt0 = &pkts[0];
    assert!(pkt0.len() >= (1 + 29 + 512) * 8, "restored rollback batch must include full 4KB TMEM");
    let hdr = u64::from_le_bytes(pkt0[0..8].try_into().unwrap());
    assert_eq!(hdr >> 62, 2, "must start with PKT_INIT_STATE");
    assert_ne!(hdr & 1, 0, "PKT_INIT_STATE must set include_tmem=1 after rollback/reset");
    let tmem_word0 = u16::from_le_bytes(pkt0[(1 + 29) * 8..(1 + 29) * 8 + 2].try_into().unwrap());
    assert_eq!(tmem_word0, 0xf801, "uploaded rollback TMEM[0] must contain 0xf801, not 0x0000");

    // 4. Astra #5: Distant target FB2 boundary write at 0x2257fe after reading FB1 MUST be reported!
    pkts.clear();
    run_gpu_frame(&mut m, &mut pkts);
    let mut invalidated = Vec::new();
    loop {
        let addr = m.rdp_gpu_poll_invalidated();
        if addr == u32::MAX {
            break;
        }
        invalidated.push(addr);
    }
    assert!(
        invalidated.contains(&FB2),
        "distant target FB2 boundary write at 0x2257fe must invalidate FB2; got {invalidated:x?}"
    );
}
