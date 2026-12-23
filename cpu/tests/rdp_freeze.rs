//! DPC_STATUS FREEZE: a DPC_END written while frozen is held (STATUS bit 9) and runs on
//! CLR_FREEZE, and a checkpoint taken while it is held restores and finishes the same way.
//! Behaviour from ares `n64/rdp/io.cpp` (ISC); the save layout is LLP 0006 D3.
//! @ref LLP 0004#d8
use longcouch_64::{asm::*, cartridge, rdp, vi, Machine};

const LIST: u16 = 0x2000;
const SET_FREEZE: u16 = 8;
const CLR_FREEZE: u16 = 4;
const SET_XBUS: u16 = 2;

fn rom_with(code: &[u32], list: &[u64]) -> Vec<u8> {
    let mut rom = vec![0u8; 0x10_1000];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    for (i, w) in code.iter().enumerate() {
        let at = 0x1000 + i * 4;
        rom[at..at + 4].copy_from_slice(&w.to_be_bytes());
    }
    let base = 0x1000 + (usize::from(LIST) - 0x400);
    for (i, w) in list.iter().enumerate() {
        rom[base + i * 8..base + (i + 1) * 8].copy_from_slice(&w.to_be_bytes());
    }
    rom
}

/// Fill a 16-bit 320-wide image at 0x10_0000 with red over [4,20)x[2,10), then SYNC_FULL.
fn list() -> Vec<u64> {
    let rect = |xh: u64, yh: u64, xl: u64, yl: u64| {
        (0x36u64 << 56) | ((xl << 2) << 44) | ((yl << 2) << 32) | ((xh << 2) << 12) | (yh << 2)
    };
    vec![
        (0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2),
        (0x3fu64 << 56) | (2u64 << 51) | (319u64 << 32) | 0x0010_0000,
        (0x2fu64 << 56) | (3u64 << 52),
        (0x37u64 << 56) | 0xf801_f801,
        rect(4, 2, 19, 9),
        0x29u64 << 56,
    ]
}

fn end() -> u16 {
    LIST + (list().len() * 8) as u16
}

fn run(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

fn pixel(m: &Machine, x: u32, y: u32) -> u16 {
    let word = m.peek(0x8010_0000 + (y * 320 + (x & !1)) * 2).unwrap();
    if x & 1 == 0 {
        (word >> 16) as u16
    } else {
        word as u16
    }
}

fn mi_dp(m: &Machine) -> u32 {
    m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP
}

/// FREEZE, START, END (held: 7 steps), then `then`, then CLR_FREEZE (2 more steps each).
fn program(then: &[u16]) -> Vec<u32> {
    let mut code = vec![
        lui(T0, 0xa410),
        ori(T1, ZERO, SET_FREEZE),
        sw(T1, 12, T0),
        ori(T1, ZERO, LIST),
        sw(T1, 0, T0),
        ori(T1, ZERO, end()),
        sw(T1, 4, T0),
    ];
    for &v in then {
        code.push(ori(T1, ZERO, v));
        code.push(sw(T1, 12, T0));
    }
    code.push(ori(T1, ZERO, CLR_FREEZE));
    code.push(sw(T1, 12, T0));
    code.push(0);
    code
}

#[test]
fn end_written_while_frozen_is_held_until_clear_freeze() {
    let rom = rom_with(&program(&[]), &list());
    let mut m = cartridge::load(&rom, 4).unwrap();
    run(&mut m, 7);
    // Accepted, held: CURRENT moved to START, END reads back, END_VALID set, nothing drawn.
    assert_eq!(m.device_peek(rdp::STATUS), Some(2 | 1 << 9));
    assert_eq!(m.device_peek(rdp::CURRENT), Some(u32::from(LIST)));
    assert_eq!(m.device_peek(rdp::END), Some(u32::from(end())));
    assert_eq!(m.device_peek(rdp::START), Some(u32::from(LIST)));
    assert_eq!(pixel(&m, 8, 5), 0);
    assert_eq!(mi_dp(&m), 0);

    run(&mut m, 2);
    assert_eq!(m.device_peek(rdp::STATUS), Some(0));
    assert_eq!(m.device_peek(rdp::CURRENT), Some(u32::from(end())));
    assert_eq!(pixel(&m, 8, 5), 0xf801);
    assert_eq!(pixel(&m, 3, 5), 0);
    assert_eq!(mi_dp(&m), rdp::MI_DP);
}

#[test]
fn checkpoint_while_frozen_with_held_end_restores_and_finishes_the_same() {
    let rom = rom_with(&program(&[]), &list());
    let mut m = cartridge::load(&rom, 4).unwrap();
    run(&mut m, 7);
    let mut cp = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut cp).unwrap();

    let mut resumed = cartridge::load(&rom, 4).unwrap();
    resumed.restore_checkpoint(&cp).unwrap();
    assert_eq!(resumed.digest(), m.digest());
    assert_eq!(resumed.device_peek(rdp::STATUS), Some(2 | 1 << 9));
    assert_eq!(resumed.device_peek(rdp::END), Some(u32::from(end())));

    // The checkpoint written by the restored machine is the same bytes.
    let mut again = vec![0u8; resumed.checkpoint_size()];
    resumed.write_checkpoint(&mut again).unwrap();
    assert!(again == cp);

    run(&mut m, 2);
    run(&mut resumed, 2);
    assert_eq!(resumed.digest(), m.digest());
    assert_eq!(pixel(&resumed, 8, 5), 0xf801);
    assert_eq!(mi_dp(&resumed), rdp::MI_DP);
}

#[test]
fn switching_to_xbus_drops_a_held_end() {
    let rom = rom_with(&program(&[SET_XBUS]), &list());
    let mut m = cartridge::load(&rom, 4).unwrap();
    run(&mut m, 9);
    assert_eq!(m.device_peek(rdp::STATUS), Some(2 | 1));
    run(&mut m, 2);
    assert_eq!(m.device_peek(rdp::STATUS), Some(1));
    assert_eq!(pixel(&m, 8, 5), 0);
    assert_eq!(mi_dp(&m), 0);
}

#[test]
fn freezing_again_before_clearing_keeps_the_end_held() {
    // SET_FREEZE twice: still frozen, still held; CLR_FREEZE then runs it once.
    let rom = rom_with(&program(&[SET_FREEZE]), &list());
    let mut m = cartridge::load(&rom, 4).unwrap();
    run(&mut m, 9);
    assert_eq!(m.device_peek(rdp::STATUS), Some(2 | 1 << 9));
    assert_eq!(pixel(&m, 8, 5), 0);
    run(&mut m, 2);
    assert_eq!(pixel(&m, 8, 5), 0xf801);
    assert_eq!(m.frame_profile().rdp_lists, 1);
}

#[test]
fn rsp_dpc_fast_path_matches_single_stepping_and_respects_freeze() {
    // Upload an RSP microcode that writes DPC_START (MTC0 c8) and DPC_END (MTC0 c9)
    // for the RDRAM display list, then BREAKs; CPU spins in `b .; nop` after unhalting RSP.
    // Exercises `Cartridge::tick_rsp_dpc_fast` inside both `ram_burst` and `fold_trivial_spin`.
    let mtc0_rsp = |rt: u32, rd: u32| (0x10u32 << 26) | (4 << 21) | (rt << 16) | (rd << 11);
    let rsp_code: [u32; 6] = [
        ori(T0, ZERO, LIST),
        mtc0_rsp(T0, 8), // DPC_START = LIST
        ori(T1, ZERO, end()),
        mtc0_rsp(T1, 9), // DPC_END = end()
        0x0000_000D,     // BREAK
        0,
    ];
    for freeze in [false, true] {
        let mut code = vec![
            // Configure a short VI frame (64 steps/line, 18 lines/frame) so `rdp_begin_frame` finishes cleanly.
            lui(T0, 0xA440),
            ori(T1, ZERO, 0x303),
            sw(T1, 0x00, T0),
            ori(T1, ZERO, 0x4000),
            sw(T1, 0x04, T0),
            ori(T1, ZERO, 16),
            sw(T1, 0x08, T0),
            ori(T1, ZERO, 0x3ff),
            sw(T1, 0x0c, T0),
            ori(T1, ZERO, 63),
            sw(T1, 0x1c, T0),
            ori(T1, ZERO, 16),
            sw(T1, 0x24, T0),
            ori(T1, ZERO, 32),
            sw(T1, 0x28, T0),
            ori(T1, ZERO, 0x400),
            sw(T1, 0x30, T0),
            sw(T1, 0x34, T0),
            ori(T1, ZERO, 35),
            sw(T1, 0x18, T0),
            // Copy RSP microcode into IMEM (0xA400_1000)
            lui(S0, 0xA400),
            ori(S0, S0, 0x1000),
        ];
        for (idx, &w) in rsp_code.iter().enumerate() {
            code.push(lui(T2, (w >> 16) as u16));
            code.push(ori(T2, T2, w as u16));
            code.push(sw(T2, (idx * 4) as i16, S0));
        }
        if freeze {
            code.push(lui(T0, 0xA410));
            code.push(ori(T1, ZERO, SET_FREEZE));
            code.push(sw(T1, 12, T0));
        }
        // Set SP_PC = 0 and clear HALT in SP_STATUS (0xA404_0010)
        code.push(lui(S1, 0xA408));
        code.push(sw(ZERO, 0, S1));
        code.push(lui(S2, 0xA404));
        code.push(ori(T1, ZERO, 1)); // CLR_HALT
        code.push(sw(T1, 0x10, S2));
        // Execute a few pure-RAM instructions while RSP hits MTC0 c8/c9, then trivial spin
        for _ in 0..8 {
            code.push(addiu(A0, A0, 1));
        }
        code.push(beq(ZERO, ZERO, -1)); // b .
        code.push(0); // nop

        let rom = rom_with(&code, &list());
        let mut ref_m = cartridge::load(&rom, 4).unwrap();
        let mut par_m = cartridge::load(&rom, 4).unwrap();
        par_m.rdp_gpu_enable(true);

        let budget = 2_000_000u64;
        par_m.rdp_begin_frame(longcouch_64::Pad::default(), budget, true);
        loop {
            match par_m.rdp_step_chunk() {
                0 => break,
                1 => par_m.rdp_queue_clear(),
                2 => assert!(par_m.rdp_replay_on_host()),
                other => panic!("unexpected rdp_step_chunk status {other}"),
            }
        }
        let steps = par_m.frame_profile().cpu_steps;
        for _ in 0..steps {
            ref_m.step().unwrap();
        }
        assert_eq!(par_m.digest(), ref_m.digest(), "freeze={freeze} digest mismatch");
        assert_eq!(mi_dp(&par_m), mi_dp(&ref_m), "freeze={freeze} MI_DP mismatch");
        if freeze {
            assert_eq!(pixel(&par_m, 8, 5), 0);
            assert_eq!(mi_dp(&par_m), 0);
            assert_eq!(par_m.device_peek(rdp::STATUS), Some(2 | 1 << 9));
        } else {
            assert_eq!(pixel(&par_m, 8, 5), 0xf801);
            assert_eq!(mi_dp(&par_m), rdp::MI_DP);
        }
    }
}
