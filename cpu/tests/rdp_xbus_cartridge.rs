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
fn gpu_frame_boundary_invariance_across_invalidate_rollback_and_checkpoint() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    // Exercises every Path A GPU-mode determinism rule (H1, H2, H3, and Rule 3):
    // - Frame 1: Fill FB_A red (closed display batch), Z-clear ZB through color_image,
    //   then LoadTile from closed FB_A (H1: canonical software load + display hint).
    // - Frame 2: Draw onto FB_B, open-target LoadTile overlapping FB_B (H3), and a
    //   CPU read overlapping an open batch (replays open batch on Host).
    // - Frame 3: Closed-target CPU read of FB_A (returns stale RDRAM identically) + draw.
    const FB_A: u32 = 0x0010_0000;
    const FB_B: u32 = 0x0014_0000;
    const ZB: u32 = 0x0018_0000;
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let mode_copy = (0x2fu64 << 56) | (2u64 << 52);
    let set_c_a = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_A);
    let set_c_b = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_B);
    let set_c_z = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(ZB);
    let set_z = (0x3eu64 << 56) | u64::from(ZB);
    let set_fill_red = (0x37u64 << 56) | 0xf801_f801u64;
    let set_fill_z = (0x37u64 << 56) | 0xfffc_fffcu64;
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    let set_ti_a = (0x3du64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_A);
    let set_ti_b = (0x3du64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB_B);
    let set_tile0 = (0x35u64 << 56) | (2u64 << 51) | (4u64 << 41);
    let load_tile = (0x34u64 << 56) | (15u64 << 14) | (15u64 << 2);
    let tex_rect0 = (0x24u64 << 56) | ((15u64 * 4) << 44) | ((15u64 * 4) << 32);
    let tex_rect1 = (4u64 << 26) | (1u64 << 10);

    // Frame 1 list: Z-clear, closed FB_A fill, then closed-target LoadTile from FB_A.
    let list1 = [
        set_scissor,
        mode_fill,
        set_z,
        set_c_z,
        set_fill_z,
        fill_full,
        sync_full,
        set_c_a,
        set_fill_red,
        fill_full,
        sync_full,
        set_ti_a,
        set_tile0,
        load_tile,
    ];
    // Frame 2 list: open FB_B draw + open-target LoadTile from FB_B + draw (no SyncFull before CPU read!).
    let list2 = [
        set_c_b,
        mode_fill,
        set_fill_red,
        fill_full,
        set_ti_b,
        set_tile0,
        load_tile,
        mode_copy,
        tex_rect0,
        tex_rect1,
    ];
    // Frame 3 list: closed-target LoadTile from FB_A inside an active batch on FB_B + SyncFull.
    let list3 = [
        set_c_b,
        mode_fill,
        set_fill_red,
        fill_full,
        set_ti_a,
        set_tile0,
        load_tile,
        mode_copy,
        tex_rect0,
        tex_rect1,
        sync_full,
    ];

    let l1_start = 0x2000u16;
    let l1_end = l1_start + (list1.len() * 8) as u16;
    let l2_start = 0x2100u16;
    let l2_end = l2_start + (list2.len() * 8) as u16;
    let l3_start = 0x2200u16;
    let l3_end = l3_start + (list3.len() * 8) as u16;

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
        ori(T1, ZERO, l1_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l1_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2: submit list2 (stays open), then CPU-read FB_B[0] (triggers open-batch host replay!).
    cpu.extend_from_slice(&[
        ori(T1, ZERO, l2_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l2_end),
        sw(T1, 4, S0),
        lui(A1, 0x8014),
        0x94a0_0000 | (V0 << 16), // lhu v0, 0(a1)
    ]);
    wait_vblank(&mut cpu);
    // Frame 3: CPU-read closed FB_A[0] (stale RDRAM), submit list3.
    cpu.extend_from_slice(&[
        lui(A0, 0x8010),
        0x9480_0000 | (V1 << 16), // lhu v1, 0(a0)
        ori(T1, ZERO, l3_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l3_end),
        sw(T1, 4, S0),
    ]);
    wait_vblank(&mut cpu);
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, l1_start as usize, &list1);
    put_u64(&mut rom, l2_start as usize, &list2);
    put_u64(&mut rom, l3_start as usize, &list3);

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

    let make_gpu = || {
        let mut m = cartridge::load(&rom, 4).unwrap();
        assert!(m.rdp_gpu_enable(true));
        m.set_skip_vi(true);
        m
    };

    let mut straight = make_gpu();
    let mut invalidated = make_gpu();
    let mut rolled_back = make_gpu();
    let mut checkpointed = make_gpu();

    for frame in 1..=3 {
        run_gpu_frame(&mut straight);
        run_gpu_frame(&mut invalidated);
        run_gpu_frame(&mut rolled_back);
        run_gpu_frame(&mut checkpointed);

        let ram_slice = |m: &Machine| -> &[u8] {
            unsafe { core::slice::from_raw_parts(m.ram_ptr(), m.ram_bytes()) }
        };
        // Rule 4: digest(), sync_digest(), write_checkpoint(), and vi_scan_now() never mutate RDRAM.
        let ram_before = ram_slice(&straight).to_vec();
        let d_ref = straight.digest();
        let s_ref = straight.sync_digest();
        let mut cp_check = vec![0u8; straight.checkpoint_size()];
        straight.write_checkpoint(&mut cp_check).unwrap();
        straight.vi_scan_now();
        assert_eq!(ram_slice(&straight), ram_before.as_slice(), "read-only ops mutated RDRAM on frame {frame}");
        assert_eq!(straight.digest(), d_ref);
        assert_eq!(straight.sync_digest(), s_ref);

        // Rule 3: all 4 peers must agree bit-for-bit on sync_digest, digest, and RDRAM.
        for (name, peer) in [
            ("invalidated", &invalidated),
            ("rolled_back", &rolled_back),
            ("checkpointed", &checkpointed),
        ] {
            assert_eq!(peer.sync_digest(), s_ref, "{name} sync_digest diverged on frame {frame}");
            assert_eq!(peer.digest(), d_ref, "{name} digest diverged on frame {frame}");
            assert_eq!(ram_slice(peer), ram_slice(&straight), "{name} RDRAM diverged on frame {frame}");
        }

        // At each frame boundary: invalidate, snapshot+restore, and checkpoint export+import!
        assert!(invalidated.rdp_gpu_enable(true));
        let snap = rolled_back.save_pages(None);
        rolled_back.restore_pages(&snap).unwrap();
        let mut cp = vec![0u8; checkpointed.checkpoint_size()];
        checkpointed.write_checkpoint(&mut cp).unwrap();
        checkpointed = make_gpu();
        checkpointed.restore_checkpoint(&cp).unwrap();
    }

    // Open-batch CPU read on Frame 2 replayed FB_B on Host -> V0 == 0xf801; closed FB_A stayed stale -> V1 == 0.
    assert_eq!(straight.cpu().gpr[V0 as usize], 0xf801);
    assert_eq!(straight.cpu().gpr[V1 as usize], 0);
}

#[test]
fn gpu_canonical_batch_cut_independent_of_worker_tmem_valid() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    // H2: Resetting `worker_tmem_valid` (e.g. after rollback or resume) must not change batch
    // cut boundaries or `sync_digest()` even when TMEM uploads approach `MAX_BATCH_CMD_BYTES`.
    const FB: u32 = 0x0010_0000;
    const TEX: u32 = 0x0002_0000;
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB);
    let set_fill = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let set_ti = (0x3du64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(TEX);
    let set_tile0 = (0x35u64 << 56) | (2u64 << 51);
    let load_blk_full = (0x33u64 << 56) | (2047u64 << 12); // 512 TMEM words per upload!
    let sync_full = 0x29u64 << 56;

    // 520 identical 4 KiB LoadBlocks = 520 * 520 = 270,400 canonical words > MAX_BATCH_CMD_WORDS (~260,096).
    // With `worker_tmem_valid == true`, trimmed patches are 2 words each, so actual `cmds.len()`
    // is tiny, whereas canonical_batch_words cuts at the exact same point whether reset or not!
    let mut list = vec![set_scissor, mode_fill, set_c, set_fill, fill_full, set_ti, set_tile0];
    for _ in 0..520 {
        list.push(load_blk_full);
    }
    list.push(fill_full);
    list.push(sync_full);

    let list_start = 0x0004_0000u32;
    let list_end = list_start + (list.len() * 8) as u32;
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
    ];
    for _ in 0..2 {
        cpu.extend_from_slice(&[
            lui(T1, (list_start >> 16) as u16),
            ori(T1, T1, list_start as u16),
            sw(T1, 0, S0),
            lui(T1, (list_end >> 16) as u16),
            ori(T1, T1, list_end as u16),
            sw(T1, 4, S0),
        ]);
        wait_vblank(&mut cpu);
    }
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

    let rom = rom_with_code(&cpu);
    let load_cmds = |m: &mut Machine| {
        let base = list_start as usize;
        for (i, &w) in list.iter().enumerate() {
            let b = w.to_be_bytes();
            for j in 0..8 {
                assert!(m.patch_ram(base + i * 8 + j, 1, u16::from(b[j])));
            }
        }
    };
    let run_count_syncs = |m: &mut Machine| -> usize {
        assert!(m.rdp_begin_frame(Pad::default(), 4_000_000, true));
        let mut syncs = 0;
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => m.rdp_queue_clear(),
                RDP_CHUNK_SYNC => {
                    syncs += 1;
                    if m.rdp_batch_meta(6) != 0 {
                        assert!(m.rdp_replay_on_host());
                    } else {
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected chunk {other}"),
            }
        }
        syncs
    };

    let mut steady = cartridge::load(&rom, 4).unwrap();
    let mut reset = cartridge::load(&rom, 4).unwrap();
    for m in [&mut steady, &mut reset] {
        assert!(m.rdp_gpu_enable(true));
        m.set_skip_vi(true);
        load_cmds(m);
    }

    let s1_a = run_count_syncs(&mut steady);
    let s1_b = run_count_syncs(&mut reset);
    assert_eq!(s1_a, s1_b);
    assert!(s1_a >= 2, "520 full LoadBlocks must trigger a canonical batch cut (got {s1_a} syncs)");

    // Reset worker_tmem_valid on `reset` before frame 2: batch cuts and sync_digest MUST match!
    reset.rdp_reset_worker_tmem();
    let s2_a = run_count_syncs(&mut steady);
    let s2_b = run_count_syncs(&mut reset);
    assert_eq!(s2_a, s2_b, "worker_tmem_valid reset must not shift batch cut points");
    assert_eq!(steady.sync_digest(), reset.sync_digest());
}

#[test]
fn gpu_invalidation_full_span_vs_partial_and_adjacent() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    const FB: u32 = 0x0010_0000;
    const FB_BYTES: u32 = 320 * 240 * 2; // 0x25800
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c_img = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB);
    let set_fill = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_rect = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;
    let rdp_list = [set_scissor, mode_fill, set_c_img, set_fill, fill_rect, sync_full];
    let list_end = 0x2000u16 + (rdp_list.len() * 8) as u16;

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
    // Frame 2: adjacent write past FB + partial single-word write inside FB (must NOT invalidate live FBO!).
    cpu.extend_from_slice(&[
        lui(A0, 0x8012),
        ori(T1, ZERO, 0x1234),
        0xa480_5800 | (T1 << 16), // sh t1, 0x5800(a0) -> adjacent
        lui(A1, 0x8010),
        sw(T1, 0, A1),            // partial single-word write inside FB
    ]);
    wait_vblank(&mut cpu);
    // Frame 3: full-span CPU overwrite across every interior 4 KiB page of FB (e.g. 2D splash/blank frame).
    let mut p = 0u32;
    while p < FB_BYTES {
        let addr = 0x8000_0000u32 | (FB + p);
        cpu.extend_from_slice(&[
            lui(A1, (addr >> 16) as u16),
            ori(A1, A1, addr as u16),
            sw(T1, 0, A1),
        ]);
        p += 4096;
    }
    wait_vblank(&mut cpu);
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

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

    // Frame 2: adjacent + partial write -> must keep live GPU FBO (no stale-RDRAM fallback).
    run_gpu_frame(&mut m);
    assert_eq!(m.rdp_gpu_poll_invalidated(), u32::MAX);

    // Frame 3: full-span host overwrite across every interior page -> MUST invalidate FB once!
    run_gpu_frame(&mut m);
    assert_eq!(m.rdp_gpu_poll_invalidated(), FB);
    assert_eq!(m.rdp_gpu_poll_invalidated(), u32::MAX, "invalidation must consume gpu_written bits");
}

#[test]
fn gpu_tmem_poison_white_texture_and_pending_prefix_replay_invariants() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    // Regression test covering two Rule 3 replay bugs:
    //  B1: Active closed-target R2T hint followed by an all-0xFFFF white texture load into the
    //      same TMEM region + COPY TexRect + CPU readback (old XOR-0xFFFF poison trimmed white).
    //  B2: Inactive closed-target R2T hint -> ordinary green texture load -> closed-target R2T
    //      hint + Set_Tile_Size before batch open + COPY TexRect + CPU readback (old replay
    //      applied the stale pending green PKT_TMEM_PATCH over canonical TMEM).
    const FB_A: u32 = 0x0010_0000;
    const FB_B: u32 = 0x0014_0000;
    const TEX_WHITE: u32 = 0x0002_0000;
    const TEX_GREEN: u32 = 0x0002_1000;

    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let mode_copy = (0x2fu64 << 56) | (2u64 << 52);
    let set_c = |addr: u32| (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(addr);
    let set_ti = |addr: u32, w: u64| (0x3du64 << 56) | (2u64 << 51) | ((w - 1) << 32) | u64::from(addr);
    let set_tile0 = (0x35u64 << 56) | (2u64 << 51) | (4u64 << 41); // RGBA5551, 16px/row, tmem=0
    let load_tile_16x16 = (0x34u64 << 56) | ((15u64 << 2) << 12) | (15u64 << 2);
    let set_tile_size_8x8 = (0x32u64 << 56) | ((7u64 << 2) << 12) | (7u64 << 2);
    let set_fill = |c: u32| (0x37u64 << 56) | u64::from(c);
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let tex_rect_0 = (0x24u64 << 56) | ((15u64 << 2) << 44) | ((15u64 << 2) << 32);
    let tex_rect_1 = (0x1000u64 << 16) | 0x0400u64;
    let sync_full = 0x29u64 << 56;

    // Frame 1: GPU draws red into FB_A (320x240, closed target; RDRAM at FB_A stays 0x0000).
    let list1 = [set_scissor, mode_fill, set_c(FB_A), set_fill(0xf801_f801), fill_full, sync_full];
    // Frame 2 (B1): Open active batch on FB_B, load from closed FB_A (stale 0s + GPU hint),
    // then load all-0xFFFF white texture into same TMEM, draw COPY TexRect at (0,0).
    // Omit SyncFull so the batch stays OPEN when CPU executes `lhu` (forcing host replay!).
    let list2 = [
        set_c(FB_B),
        mode_fill,
        set_fill(0x0001_0001),
        fill_full,
        set_tile0,
        set_ti(FB_A, 320),
        load_tile_16x16,
        set_ti(TEX_WHITE, 16),
        load_tile_16x16,
        mode_copy,
        tex_rect_0,
        tex_rect_1,
    ];
    // Frame 3 (B2): While inactive, load closed FB_A -> load TEX_GREEN -> load closed FB_A ->
    // Set_Tile_Size 8x8 -> open GPU batch on FB_B with COPY TexRect (no SyncFull -> CPU readback).
    // Canonical TMEM at batch open holds 0x0000 (from FB_A), NOT TEX_GREEN (0x07c1)!
    let list3 = [
        set_c(FB_B),
        set_tile0,
        set_ti(FB_A, 320),
        load_tile_16x16,
        set_ti(TEX_GREEN, 16),
        load_tile_16x16,
        set_ti(FB_A, 320),
        load_tile_16x16,
        set_tile_size_8x8,
        mode_copy,
        tex_rect_0,
        tex_rect_1,
    ];

    let l1_start = 0x2000u16;
    let l1_end = l1_start + (list1.len() * 8) as u16;
    let l2_start = 0x2200u16;
    let l2_end = l2_start + (list2.len() * 8) as u16;
    let l3_start = 0x2400u16;
    let l3_end = l3_start + (list3.len() * 8) as u16;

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
        // Frame 1: draw closed FB_A
        ori(T1, ZERO, l1_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l1_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2 (B1): draw list2 onto FB_B, then CPU-read FB_B[0] (forces host replay!)
    cpu.extend_from_slice(&[
        ori(T1, ZERO, l2_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l2_end),
        sw(T1, 4, S0),
        lui(A1, 0x8014),
        0x94a0_0000 | (V0 << 16), // lhu v0, 0(a1)
    ]);
    wait_vblank(&mut cpu);
    // Frame 3 (B2): draw list3 onto FB_B, then CPU-read FB_B[0] (forces host replay!)
    cpu.extend_from_slice(&[
        ori(T1, ZERO, l3_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l3_end),
        sw(T1, 4, S0),
        lui(A1, 0x8014),
        0x94a0_0000 | (V1 << 16), // lhu v1, 0(a1)
    ]);
    wait_vblank(&mut cpu);
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, l1_start as usize, &list1);
    put_u64(&mut rom, l2_start as usize, &list2);
    put_u64(&mut rom, l3_start as usize, &list3);

    let seed_textures = |m: &mut Machine| {
        for p in 0..(16 * 16) {
            assert!(m.patch_ram((TEX_WHITE as usize) + p * 2, 2, 0xffff));
            assert!(m.patch_ram((TEX_GREEN as usize) + p * 2, 2, 0x07c1));
        }
    };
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
                other => panic!("unexpected chunk {other}"),
            }
        }
    };
    let make_gpu = || {
        let mut m = cartridge::load(&rom, 4).unwrap();
        assert!(m.rdp_gpu_enable(true));
        m.set_skip_vi(true);
        seed_textures(&mut m);
        m
    };

    let mut straight = make_gpu();
    let mut invalidated = make_gpu();
    let mut rolled_back = make_gpu();
    let mut checkpointed = make_gpu();

    for frame in 1..=3 {
        run_gpu_frame(&mut straight);
        run_gpu_frame(&mut invalidated);
        run_gpu_frame(&mut rolled_back);
        run_gpu_frame(&mut checkpointed);

        let ram_slice = |m: &Machine| -> &[u8] {
            unsafe { core::slice::from_raw_parts(m.ram_ptr(), m.ram_bytes()) }
        };
        let d_ref = straight.digest();
        let s_ref = straight.sync_digest();
        for (name, peer) in [
            ("invalidated", &invalidated),
            ("rolled_back", &rolled_back),
            ("checkpointed", &checkpointed),
        ] {
            assert_eq!(peer.sync_digest(), s_ref, "{name} sync_digest diverged on frame {frame}");
            assert_eq!(peer.digest(), d_ref, "{name} digest diverged on frame {frame}");
            assert_eq!(ram_slice(peer), ram_slice(&straight), "{name} RDRAM diverged on frame {frame}");
        }

        // Reset at each frame boundary: invalidate, snapshot restore, checkpoint restore.
        assert!(invalidated.rdp_gpu_enable(true));
        let snap = rolled_back.save_pages(None);
        rolled_back.restore_pages(&snap).unwrap();
        let mut cp = vec![0u8; checkpointed.checkpoint_size()];
        checkpointed.write_checkpoint(&mut cp).unwrap();
        checkpointed = make_gpu();
        checkpointed.restore_checkpoint(&cp).unwrap();
    }

    assert_eq!(straight.cpu().gpr[V0 as usize], 0xffff, "B1: white 0xFFFF texture must not be trimmed after R2T poison");
    assert_eq!(straight.cpu().gpr[V1 as usize], 0x0000, "B2: pending green patch must not overwrite canonical closed-target TMEM on replay");
}

#[test]
fn gpu_readback_retains_present_target_for_subsequent_full_cpu_overwrite() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    // Regression test for B3: a readback replay on an active GPU color target must NOT mark
    // `gpu_written` (no false self-invalidation) AND must retain `gpu_present_targets` so a
    // subsequent full-span CPU overwrite still invalidates the live WebGL2 FBO.
    const FB: u32 = 0x0010_0000;
    const FB_BYTES: u32 = 320 * 240 * 2;
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB);
    let set_fill_red = (0x37u64 << 56) | 0xf801_f801u64;
    let set_fill_blue = (0x37u64 << 56) | 0x003f_003fu64;
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let fill_hud = (0x36u64 << 56) | ((31u64 << 2) << 44) | ((15u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;

    let list1 = [set_scissor, mode_fill, set_c, set_fill_red, fill_full, sync_full];
    // Omit SyncFull on list2 so the HUD batch stays OPEN when CPU reads FB[0] (forcing readback replay).
    let list2 = [set_c, mode_fill, set_fill_blue, fill_hud];
    let l1_start = 0x2000u16;
    let l1_end = l1_start + (list1.len() * 8) as u16;
    let l2_start = 0x2200u16;
    let l2_end = l2_start + (list2.len() * 8) as u16;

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
        // Frame 1: full GPU draw to FB.
        ori(T1, ZERO, l1_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l1_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2: partial GPU HUD draw on FB followed immediately by CPU readback of FB[0].
    cpu.extend_from_slice(&[
        ori(T1, ZERO, l2_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l2_end),
        sw(T1, 4, S0),
        lui(A0, 0x8010),
        0x9480_0000 | (V0 << 16), // lhu v0, 0(a0) -> triggers readback replay!
    ]);
    wait_vblank(&mut cpu);
    // Frame 3: full-span CPU overwrite across every interior 4 KiB page of FB.
    let mut p = 0u32;
    while p < FB_BYTES {
        let addr = 0x8000_0000u32 | (FB + p);
        cpu.extend_from_slice(&[
            lui(A1, (addr >> 16) as u16),
            ori(A1, A1, addr as u16),
            ori(T1, ZERO, 0x1234),
            sw(T1, 0, A1),
        ]);
        p += 4096;
    }
    wait_vblank(&mut cpu);
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, l1_start as usize, &list1);
    put_u64(&mut rom, l2_start as usize, &list2);

    let run_gpu_frame = |m: &mut Machine| -> usize {
        assert!(m.rdp_begin_frame(Pad::default(), 2_000_000, true));
        let mut readbacks = 0;
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => m.rdp_queue_clear(),
                RDP_CHUNK_SYNC => {
                    if m.rdp_batch_meta(6) != 0 {
                        readbacks += 1;
                        assert!(m.rdp_replay_on_host());
                    } else {
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected chunk {other}"),
            }
        }
        readbacks
    };

    let mut m = cartridge::load(&rom, 4).unwrap();
    assert!(m.rdp_gpu_enable(true));
    m.set_skip_vi(true);

    assert_eq!(run_gpu_frame(&mut m), 0);
    assert_eq!(m.rdp_gpu_poll_invalidated(), u32::MAX);

    assert_eq!(run_gpu_frame(&mut m), 1, "Frame 2 CPU readback must trigger host replay");
    assert_eq!(m.cpu().gpr[V0 as usize], 0x003f, "CPU readback must observe blue HUD pixel");
    assert_eq!(m.rdp_gpu_poll_invalidated(), u32::MAX, "readback replay must NOT invalidate live FBO");

    assert_eq!(run_gpu_frame(&mut m), 0);
    assert_eq!(m.rdp_gpu_poll_invalidated(), FB, "full CPU overwrite after readback MUST invalidate live FBO");
    assert_eq!(m.rdp_gpu_poll_invalidated(), u32::MAX);
}

#[test]
fn gpu_idle_spin_rsp_open_batch_dma_readback_invariant_across_checkpoint() {
    use longcouch_64::{Pad, RDP_CHUNK_DONE, RDP_CHUNK_PUSH, RDP_CHUNK_SYNC};

    // Regression test for Astra #1 / Opus #1: when the RSP opens a GPU batch while the CPU is
    // folded in an idle spin loop and then DMAs from that framebuffer, `idle.rs` must refresh
    // `rdp_guard_lo`/`rdp_guard_hi` (not just `rdp_guard_active`) so straight and
    // checkpoint-restored peers both trigger the readback and agree bit-for-bit.
    const FB: u32 = 0x0010_0000;
    let set_scissor = (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2);
    let mode_fill = (0x2fu64 << 56) | (3u64 << 52);
    let set_c = (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | u64::from(FB);
    let set_fill = (0x37u64 << 56) | 0xf801_f801u64;
    let fill_full = (0x36u64 << 56) | ((319u64 << 2) << 44) | ((239u64 << 2) << 32);
    let sync_full = 0x29u64 << 56;

    // Frame 1 closed list in RDRAM (puts FB in closed state with stale 0s in RDRAM).
    let list1 = [set_scissor, mode_fill, set_c, set_fill, fill_full, sync_full];
    let l1_start = 0x2000u16;
    let l1_end = l1_start + (list1.len() * 8) as u16;

    // Frame 2 open XBUS list in DMEM (no SyncFull) + RSP program that submits it, waits briefly
    // so CPU enters the idle spin loop, then DMAs 8 bytes from FB into DMEM[0x200].
    let list2 = [set_scissor, mode_fill, set_c, set_fill, fill_full];
    let list2_bytes = (list2.len() * 8) as u16;
    let mut rsp_code = vec![
        0u32, 0, 0, 0, 0, 0, 0, 0, // let CPU reach its idle loop before opening the batch
        mtc0_rsp(0, 8),            // DPC_START = 0
        ori(T0, ZERO, list2_bytes),
        mtc0_rsp(T0, 9),           // DPC_END = list2_bytes (opens GPU batch during CPU idle!)
        0, 0, 0, 0,
        ori(T1, ZERO, 0x0200),
        mtc0_rsp(T1, 0),           // SP_MEM_ADDR = 0x200 (DMEM)
        lui(T1, 0x0010),
        mtc0_rsp(T1, 1),           // SP_DRAM_ADDR = 0x0010_0000 (FB)
        ori(T1, ZERO, 7),
        mtc0_rsp(T1, 2),           // SP_RD_LEN = 7 (DMA 8 bytes FB -> DMEM[0x200])
        0x0d,                      // BREAK
    ];
    let _ = &mut rsp_code;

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
        // Frame 1: submit closed RDRAM list1.
        lui(S0, 0xa410),
        ori(T1, ZERO, l1_start),
        sw(T1, 0, S0),
        ori(T1, ZERO, l1_end),
        sw(T1, 4, S0),
    ];
    wait_vblank(&mut cpu);
    // Frame 2: switch DPC to XBUS, load RSP IMEM/DMEM, launch RSP, and idle-spin on SP_STATUS.
    cpu.extend_from_slice(&[
        ori(T1, ZERO, 2), // SET_XBUS
        sw(T1, 12, S0),   // DPC_STATUS
        lui(A0, 0xa400),
    ]);
    for (i, &w) in rsp_code.iter().enumerate() {
        cpu.push(lui(T1, (w >> 16) as u16));
        cpu.push(ori(T1, T1, w as u16));
        cpu.push(sw(T1, 0x1000 + (i * 4) as i16, A0));
    }
    for (i, &w) in list2.iter().enumerate() {
        let hi = (w >> 32) as u32;
        let lo = w as u32;
        cpu.push(lui(T1, (hi >> 16) as u16));
        cpu.push(ori(T1, T1, hi as u16));
        cpu.push(sw(T1, (i * 8) as i16, A0));
        cpu.push(lui(T1, (lo >> 16) as u16));
        cpu.push(ori(T1, T1, lo as u16));
        cpu.push(sw(T1, (i * 8 + 4) as i16, A0));
    }
    cpu.extend_from_slice(&[
        lui(A1, 0xa404),
        lui(A2, 0xa408),
        sw(ZERO, 0, A2),          // SP_PC = 0
        ori(T1, ZERO, 0x00ad),    // CLR_HALT | CLR_BROKE | CLR_INTR | CLR_SSTEP | CLR_INTBREAK
        sw(T1, 0x10, A1),         // SP_STATUS (start RSP)
        // Trivial idle spin on SP_STATUS (0xA404_0010 == 0 while RSP runs with HALT/BROKE clear):
        lw(T2, 0x10, A1),
        beq(T2, ZERO, -2),
        0,
        // Read the first word DMA'd from FB into DMEM[0x200] into V0.
        lw(V0, 0x0200, A0),
    ]);
    wait_vblank(&mut cpu);
    cpu.extend_from_slice(&[beq(ZERO, ZERO, -1), 0]);

    let mut rom = rom_with_code(&cpu);
    put_u64(&mut rom, l1_start as usize, &list1);

    let run_gpu_frame = |m: &mut Machine| -> usize {
        assert!(m.rdp_begin_frame(Pad::default(), 2_000_000, true));
        let mut readbacks = 0;
        loop {
            match m.rdp_step_chunk() {
                RDP_CHUNK_DONE => break,
                RDP_CHUNK_PUSH => m.rdp_queue_clear(),
                RDP_CHUNK_SYNC => {
                    if m.rdp_batch_meta(6) != 0 {
                        readbacks += 1;
                        assert!(m.rdp_replay_on_host());
                    } else {
                        m.rdp_sync_done(0, 0, 0, 0);
                    }
                }
                other => panic!("unexpected chunk {other}"),
            }
        }
        readbacks
    };
    let make_gpu = || {
        let mut m = cartridge::load(&rom, 4).unwrap();
        assert!(m.rdp_gpu_enable(true));
        m.set_skip_vi(true);
        m
    };

    let mut straight = make_gpu();
    let mut checkpointed = make_gpu();

    assert_eq!(run_gpu_frame(&mut straight), 0);
    assert_eq!(run_gpu_frame(&mut checkpointed), 0);

    // Export & restore checkpoint at the Frame 1 -> Frame 2 boundary.
    let mut cp = vec![0u8; checkpointed.checkpoint_size()];
    checkpointed.write_checkpoint(&mut cp).unwrap();
    checkpointed = make_gpu();
    checkpointed.restore_checkpoint(&cp).unwrap();

    let rb_straight = run_gpu_frame(&mut straight);
    let rb_cp = run_gpu_frame(&mut checkpointed);
    assert_eq!(rb_straight, 1, "straight peer must trigger RSP DMA readback");
    assert_eq!(rb_cp, 1, "checkpoint-restored peer must trigger RSP DMA readback");
    assert_eq!(straight.cpu().gpr[V0 as usize] as u32, 0xf801_f801);
    assert_eq!(checkpointed.cpu().gpr[V0 as usize] as u32, 0xf801_f801);
    assert_eq!(straight.sync_digest(), checkpointed.sync_digest());
    assert_eq!(straight.digest(), checkpointed.digest());
}
