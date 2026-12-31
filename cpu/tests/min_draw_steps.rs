//! Games whose frame timing breaks under instantaneous SYNC_FULL (DK64 divide-by-zero on
//! elapsed refreshes, Rayman 2 inline texture sub-DL cycle when `vi_count` is unchanged) wait one
//! vertical refresh before MI_DP rises. @ref LLP 0005#d6
use longcouch_64::{asm::*, cartridge, rdp, vi, Machine, Pad};

const FIELD: u64 = 820_000;
const LIST: usize = 0x2000;

fn mtc0_rsp(rt: u32, rd: u32) -> u32 {
    0x4080_0000 | (rt << 16) | (rd << 11)
}

/// The RSP writes DPC_START and DPC_END, for one list that ends in SYNC_FULL, `lists` times,
/// `gap` instructions apart, while the CPU sits in the `b .` idle loop that the fast paths fold.
fn rom(code: &[u8; 2], country: u8, lists: usize, gap: usize) -> Vec<u8> {
    let mut rsp = vec![
        ori(T0, ZERO, LIST as u16),
        ori(T1, ZERO, (LIST + 16) as u16),
    ];
    for _ in 0..lists {
        rsp.extend(vec![0; gap]);
        rsp.extend([mtc0_rsp(T0, 8), mtc0_rsp(T1, 9)]);
    }
    rsp.push(0x0d);
    rom_with(code, country, &rsp)
}

fn rom_with(code: &[u8; 2], country: u8, rsp: &[u32]) -> Vec<u8> {
    let list: [u64; 2] = [(0x2du64 << 56) | ((320u64 << 2) << 12) | (240u64 << 2), 0x29u64 << 56];
    let mut cpu = vec![
        // VI on: 263 lines of 3094 steps, 320 wide, 16-bit.
        lui(T0, 0xa440),
        ori(T1, ZERO, 2),
        sw(T1, 0x00, T0),
        lui(T1, 0x0010),
        sw(T1, 0x04, T0),
        ori(T1, ZERO, 320),
        sw(T1, 0x08, T0),
        ori(T1, ZERO, 525),
        sw(T1, 0x18, T0),
        ori(T1, ZERO, 3093),
        sw(T1, 0x1c, T0),
        lui(A0, 0xa400),
    ];
    for (i, &w) in rsp.iter().enumerate() {
        cpu.extend([
            lui(T1, (w >> 16) as u16),
            ori(T1, T1, w as u16),
            sw(T1, 0x1000 + (i * 4) as i16, A0),
        ]);
    }
    cpu.extend([
        lui(A1, 0xa404),
        lui(A2, 0xa408),
        sw(ZERO, 0, A2),
        ori(T1, ZERO, 1), // CLR_HALT
        sw(T1, 0x10, A1),
        beq(ZERO, ZERO, -1),
        0,
    ]);
    let mut rom = vec![0u8; 0x10_1000];
    rom[..4].copy_from_slice(&[0x80, 0x37, 0x12, 0x40]);
    rom[8..12].copy_from_slice(&0x8000_0400u32.to_be_bytes());
    rom[0x3b] = b'N';
    rom[0x3c..0x3e].copy_from_slice(code);
    rom[0x3e] = country;
    for (i, w) in cpu.iter().enumerate() {
        rom[0x1000 + i * 4..0x1004 + i * 4].copy_from_slice(&w.to_be_bytes());
    }
    for (i, w) in list.iter().enumerate() {
        let at = 0x1000 + LIST - 0x400 + i * 8;
        rom[at..at + 8].copy_from_slice(&w.to_be_bytes());
    }
    rom
}

fn mi_dp(m: &Machine) -> bool {
    m.device_peek(vi::MI_INTERRUPT).unwrap() & rdp::MI_DP != 0
}

/// Steps from the list's arrival (DPC_CURRENT moves) to MI_DP.
fn wait_for_dp(m: &mut Machine) -> u64 {
    while m.device_peek(rdp::CURRENT) == Some(0) {
        m.step().unwrap();
    }
    let from = m.cpu().steps;
    while !mi_dp(m) {
        m.step().unwrap();
        assert!(m.cpu().steps - from < 2 * FIELD);
    }
    m.cpu().steps - from
}

#[test]
fn only_a_listed_game_waits() {
    let steps = |code, country| wait_for_dp(&mut cartridge::load(&rom(code, country, 1, 0), 4).unwrap());
    assert_eq!(steps(b"XX", b'E'), 0);
    assert_eq!(steps(b"DO", b'E'), FIELD);
    assert_eq!(steps(b"DO", b'P'), 1_000_000);
    assert_eq!(steps(b"Y2", b'E'), FIELD);
    assert_eq!(steps(b"Y2", b'P'), 1_000_000);
}

/// The first list only begins the frame. Its SYNC_FULL comes in a second list 983,040 steps later.
#[test]
fn drawing_that_took_longer_is_not_held_back() {
    let rsp = [
        ori(T0, ZERO, LIST as u16),
        ori(T1, ZERO, (LIST + 8) as u16),
        mtc0_rsp(T0, 8),
        mtc0_rsp(T1, 9),
        lui(T2, 5),
        addiu(T2, T2, -1),
        bne(T2, ZERO, -2),
        0,
        ori(T1, ZERO, (LIST + 16) as u16),
        mtc0_rsp(T1, 9),
        0x0d,
    ];
    let mut m = cartridge::load(&rom_with(b"DO", b'E', &rsp), 4).unwrap();
    while m.device_peek(rdp::CURRENT) != Some(LIST as u32 + 16) {
        assert!(!mi_dp(&m));
        m.step().unwrap();
    }
    assert!(mi_dp(&m));
}

/// Folded, compiled and queued paths must land the interrupt on the step single-stepping does.
#[test]
fn every_path_agrees_with_single_steps_and_checkpoints_mid_wait() {
    for code in [b"DO", b"Y2"] {
        for (lists, gap) in [(1, 0), (1, 37), (2, 0), (3, 90)] {
            let rom = rom(code, b'E', lists, gap);
            let mut slow = cartridge::load(&rom, 4).unwrap();
            let mut fast = cartridge::load(&rom, 4).unwrap();
            let mut queued = cartridge::load(&rom, 4).unwrap();
            assert!(queued.rdp_gpu_enable(true));
            for frame in 0..4 {
                slow.step_frame(Pad::default(), 4_000_000).unwrap();
                fast.step_frame_fast(Pad::default(), 4_000_000).unwrap();
                assert!(queued.rdp_begin_frame(Pad::default(), 4_000_000, true));
                loop {
                    match queued.rdp_step_chunk() {
                        longcouch_64::RDP_CHUNK_DONE => break,
                        longcouch_64::RDP_CHUNK_PUSH => queued.rdp_queue_clear(),
                        longcouch_64::RDP_CHUNK_SYNC => queued.rdp_sync_done(0, 0, 0, 0),
                        other => panic!("unexpected chunk {other}"),
                    }
                }
                assert_eq!(
                    slow.digest(),
                    fast.digest(),
                    "{code:?}: {lists} lists, gap {gap}, frame {frame}"
                );
                assert_eq!(
                    slow.digest(),
                    queued.digest(),
                    "queued {code:?}: {lists} lists, gap {gap}, frame {frame}"
                );
                // Frame 0 ends inside the wait. Carry on from a checkpoint taken there.
                let mut cp = vec![0u8; fast.checkpoint_size()];
                fast.write_checkpoint(&mut cp).unwrap();
                fast = cartridge::load(&rom, 4).unwrap();
                fast.restore_checkpoint(&cp).unwrap();
                assert_eq!(slow.digest(), fast.digest());
                assert_eq!(mi_dp(&slow), frame > 0);
            }
        }
    }
}

/// An RSP DMA replaces a NOP with the write to DPC_END on the tick that runs it, in the middle of
/// a span the idle loop folds.
#[test]
fn a_draw_loaded_into_imem_starts_its_wait_on_the_same_step() {
    const OVERLAY: u16 = 0x3000;
    // Try every distance between the transfer and the word it replaces, so one lands on the tick.
    for (at_word, lead) in (10..50).step_by(2).flat_map(|w| [(w, 0), (w, 1)]) {
        let mut rsp = vec![0; lead];
        rsp.extend([
            ori(T0, ZERO, LIST as u16),
            ori(T1, ZERO, (LIST + 16) as u16),
            mtc0_rsp(T0, 8),
            ori(T2, ZERO, 0x1000 + at_word * 4),
            mtc0_rsp(T2, 0),
            ori(T2, ZERO, OVERLAY),
            mtc0_rsp(T2, 1),
            ori(T2, ZERO, 7),
            mtc0_rsp(T2, 2),
        ]);
        rsp.resize(usize::from(at_word) + 2, 0);
        rsp.push(0x0d);
        let mut rom = rom_with(b"DO", b'E', &rsp);
        let at = 0x1000 + usize::from(OVERLAY) - 0x400;
        rom[at..at + 4].copy_from_slice(&mtc0_rsp(T1, 9).to_be_bytes());
        rom[at + 4..at + 8].copy_from_slice(&0x0du32.to_be_bytes());
        let mut slow = cartridge::load(&rom, 4).unwrap();
        let mut fast = cartridge::load(&rom, 4).unwrap();
        for frame in 0..3 {
            slow.step_frame(Pad::default(), 4_000_000).unwrap();
            fast.step_frame_fast(Pad::default(), 4_000_000).unwrap();
            assert_eq!(slow.digest(), fast.digest(), "word {at_word}, lead {lead}, frame {frame}");
        }
    }
}
