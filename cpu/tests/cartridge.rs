// Synthetic headers, payloads and command lists only. No downloaded artifacts.
use longcouch_64::{
    asm::*,
    cartridge::{self, LoadError, PI_STATUS},
    si, vi, Fault, Machine, Pad, RestoreError,
};
const START: usize = 0x1000;
fn image(words: &[u32]) -> Vec<u8> {
    let mut bytes = vec![0; START + (1 << 20) + 4];
    bytes[..4].copy_from_slice(&0x80371240_u32.to_be_bytes());
    bytes[8..12].copy_from_slice(&0x80001000_u32.to_be_bytes());
    for (i, word) in words.iter().enumerate() {
        bytes[START + i * 4..START + i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    bytes
}
fn run(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap()
    }
}
fn checkpoint(m: &Machine) -> Vec<u8> {
    let mut bytes = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut bytes).unwrap();
    bytes
}
#[test]
fn header_validation_and_mapping() {
    let mut bytes = image(&[
        lui(1, 0xb000),
        lw(2, 0, 1),
        0xf,
        sw(2, 0, 1),
        lw(3, 0, 1),
        lui(4, 0xa490),
        sw(2, 0, 4),
    ]);
    let load = |b: &[u8]| cartridge::load(b, 4);
    assert_eq!(load(&bytes[..0x100fff]).err(), Some(LoadError::Size));
    assert_eq!(cartridge::load(&bytes, 6).err(), Some(LoadError::Ram));
    let mut m = load(&bytes).unwrap();
    assert_eq!(m.format(), 14);
    assert_eq!(m.peek(0xa0001000), Some(lui(1, 0xb000)));
    run(&mut m, 3);
    assert_eq!(m.cpu().gpr[2], 0xffffffff80371240);
    // Stores to cartridge ROM drop without faulting and leave ROM intact. @ref LLP 0005#d1
    run(&mut m, 2);
    assert_eq!(m.cpu().gpr[3], 0xffffffff80371240);
    assert_eq!(m.peek(0xb0000000), Some(0x80371240));
    // Unmapped peripheral space still faults explicitly.
    m.step().unwrap();
    assert!(matches!(m.step(), Err(Fault::Unmapped { .. })));
    bytes.swap(0, 1);
    assert_eq!(load(&bytes).err(), Some(LoadError::Order));
    bytes.swap(0, 1);
    for entry in [0x80001001_u32, 0x80300004, 0x7ffffffc, 0xa0001000] {
        bytes[8..12].copy_from_slice(&entry.to_be_bytes());
        assert_eq!(load(&bytes).err(), Some(LoadError::Entry));
    }
}

fn transfer(last: u16) -> Vec<u8> {
    image(&[
        lui(1, 0xa460),
        lui(2, 0x1000),
        sw(2, 4, 1),
        ori(2, 0, 0x2000),
        sw(2, 0, 1),
        lui(3, 0xa430),
        ori(2, 0, 1 << 9),
        sw(2, 12, 3),
        ori(2, 0, last),
        sw(2, 12, 1),
        0,
        0,
        0,
        0,
        ori(2, 0, 2),
        sw(2, 16, 1),
    ])
}
#[test]
fn pi_completes_atomically_with_irq_and_replays() {
    let bytes = transfer(31);
    for capacity in [4, 8] {
        let mut m = cartridge::load(&bytes, capacity).unwrap();
        run(&mut m, 11);
        let pages = m.save_pages(None);
        let portable = checkpoint(&m);
        let mut fresh = cartridge::load(&bytes, capacity).unwrap();
        fresh.restore_checkpoint(&portable).unwrap();
        let finish = |machine: &mut Machine| {
            run(machine, 2);
            assert_eq!(machine.device_peek(PI_STATUS), Some(1));
            assert_eq!(machine.peek(0x80002000), Some(0));
            assert_eq!(machine.cop0().unwrap().cause & vi::IP2, 0);
            run(machine, 1);
            assert_eq!(machine.peek(0x80002000), Some(0x80371240));
            assert_eq!(machine.peek(0x80002008), Some(0x80001000));
            assert_eq!(machine.device_peek(PI_STATUS), Some(8));
            assert_eq!(machine.cop0().unwrap().cause & vi::IP2, vi::IP2);
            run(machine, 2);
            assert_eq!(machine.device_peek(PI_STATUS), Some(0));
            assert_eq!(machine.cop0().unwrap().cause & vi::IP2, 0);
            machine.digest()
        };
        let expected = finish(&mut m);
        assert_eq!(finish(&mut fresh), expected);
        m.restore_pages(&pages).unwrap();
        assert_eq!(finish(&mut m), expected);
    }
}
#[test]
fn reject_invalid_dma_and_foreign_or_impossible_state() {
    // Odd lengths are real (Diddy Kong Racing) and complete; an unmapped
    // cartridge address still halts.
    let mut m = cartridge::load(&transfer(2), 4).unwrap();
    run(&mut m, 10);
    assert_eq!(m.device_peek(PI_STATUS), Some(1));
    let mut bad = transfer(31);
    bad[START + 4..START + 8].copy_from_slice(&lui(2, 0x0000).to_be_bytes());
    let mut m = cartridge::load(&bad, 4).unwrap();
    assert!(matches!(m.step(), Ok(())));
    assert!(matches!(m.step(), Ok(())));
    assert!(matches!(m.step(), Err(Fault::Unmapped { .. })));
    assert_eq!(m.device_peek(PI_STATUS), Some(0));
    let mut bytes = transfer(31);
    let mut source = cartridge::load(&bytes, 4).unwrap();
    run(&mut source, 10);
    let mut saved = checkpoint(&source);
    *bytes.last_mut().unwrap() = 1; // outside the payload
    let mut other = cartridge::load(&bytes, 4).unwrap();
    assert!(matches!(
        other.restore_checkpoint(&saved),
        Err(RestoreError::Program(_))
    ));
    let digest = source.digest();
    let sum = saved.len() - 8;
    let start = sum
        - source.ram_bytes()
        - cartridge::STATE_BYTES
        - longcouch_64::rsp::STATE_BYTES
        - longcouch_64::fpu::STATE_BYTES
        - longcouch_64::ai::STATE_BYTES
        - longcouch_64::tlb::STATE_BYTES
        - longcouch_64::rdp::STATE_BYTES
        - longcouch_64::flashram::STATE_BYTES;
    saved[start..start + 4].copy_from_slice(&0xfffffff8_u32.to_be_bytes());
    let hash = saved[..sum].iter().fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    });
    saved[sum..].copy_from_slice(&hash.to_be_bytes());
    assert_eq!(source.restore_checkpoint(&saved), Err(RestoreError::Cop0));
    assert_eq!(source.digest(), digest);
}
#[test]
fn pending_dp_command_survives_restore_and_sync_raises_interrupt() {
    let mut bytes = image(&[
        lui(1, 0xa410),
        ori(2, 0, 0x2000),
        sw(2, 0, 1),
        ori(2, 0, 0x2008),
        sw(2, 4, 1),
        lui(1, 0xa430),
        ori(2, 0, 1 << 11),
        sw(2, 0, 1),
    ]);
    bytes[0x2000] = 0x29;
    let mut m = cartridge::load(&bytes, 4).unwrap();
    run(&mut m, 3);
    let saved = checkpoint(&m);
    for _ in 0..2 {
        run(&mut m, 2);
        assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(32));
        run(&mut m, 3);
        assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(0));
        m.restore_checkpoint(&saved).unwrap();
    }
}
#[test]
fn direct_pif_reads_serialize_partial_controller_requests() {
    for ports in 1..=4 {
        let mut bytes = image(&[
            lui(1, 0xa480),
            ori(2, 0, 0x2000),
            sw(2, 0, 1),
            lui(3, 0xbfc0),
            ori(3, 3, 0x7c0),
            sw(3, 16, 1),
            lw(4, 60, 3),
            sw(3, 4, 1),
            lw(5, 4, 3),
        ]);
        for slot in 0..ports {
            let pos = 0x2000 + slot * 8;
            bytes[pos..pos + 4].copy_from_slice(&[0xff, 1, 4, 1]);
        }
        bytes[0x2020] = 0xfe;
        bytes[0x203f] = 1;
        let mut m = cartridge::load(&bytes, 4).unwrap();
        let pads = [1, 2, 3, 4].map(|buttons| Pad {
            buttons,
            ..Pad::default()
        });
        assert!(m.latch_four(pads));
        run(&mut m, 6);
        assert_eq!(m.peek(0xbfc007fc), Some(1)); // host peek does not drain SI
        assert_eq!(m.device_peek(si::STATUS), Some(1));
        run(&mut m, 3);
        assert_eq!(m.cpu().gpr[4], 0);
        assert_eq!(m.cpu().gpr[5], pads[0].word() as u64);
        for (index, pad) in pads.iter().enumerate() {
            assert_eq!(
                m.peek(0x80002004 + 8 * index as u32),
                Some(if index < ports { pad.word() } else { 0 })
            );
        }
    }
}

#[test]
fn all_zero_pif_write_completes_and_its_checkpoint_restores() {
    // PIF RAM is plain memory on a cartridge: writing 64 zero bytes is a
    // legal request. It completes with MI_SI pending and the packet zero,
    // and a checkpoint taken then must restore.
    let mut code = vec![
        lui(1, 0xa480),
        ori(2, 0, 0x2000), // RDRAM 0x2000: zeros
        sw(2, 0, 1),       // SI_DRAM_ADDR
        lui(3, 0xbfc0),
        ori(3, 3, 0x7c0),
        sw(3, 16, 1), // SI_PIF_ADDR_WR64B
    ];
    let latency = si::DMA_STEPS as usize;
    code.extend(vec![NOP; latency]);
    code.extend([
        sw(ZERO, 0x18, 1), // acknowledge the raw write
        sw(3, 0x04, 1),    // PIF_RD64B, no Joybus command
        beq(0, 0, -1),
        NOP,
    ]);
    let bytes = image(&code);
    let mut m = cartridge::load(&bytes, 4).unwrap();
    run(&mut m, 6 + latency - 1);
    assert_eq!(m.device_peek(si::STATUS), Some(si::DMA_BUSY));
    m.step().unwrap();
    assert_eq!(m.device_peek(si::STATUS), Some(si::INTERRUPT));
    assert_ne!(m.device_peek(vi::MI_INTERRUPT).unwrap() & si::MI_SI, 0);
    for at in (0xbfc007c0..0xbfc00800).step_by(4) {
        assert_eq!(m.peek(at), Some(0), "PIF RAM {at:08x}");
    }
    let cp = checkpoint(&m);
    let mut restored = cartridge::load(&bytes, 4).unwrap();
    assert_eq!(restored.restore_checkpoint(&cp), Ok(()));
    assert_eq!(restored.digest(), m.digest());
    for machine in [&mut m, &mut restored] {
        run(machine, 2 + latency - 1);
        assert_eq!(machine.device_peek(si::STATUS), Some(si::DMA_BUSY));
        machine.step().unwrap();
        assert_eq!(machine.device_peek(si::STATUS), Some(si::INTERRUPT));
    }
    assert_eq!(restored.digest(), m.digest());
    assert_eq!(checkpoint(&restored), checkpoint(&m));
}

#[test]
fn instruction_fetch_observes_code_writes_and_non_ram_targets() {
    // Write the next instruction via the uncached alias, then jump into the ROM.
    let mut bytes = image(&[
        lui(T0, 0xa000),
        lui(T1, (ori(V0, ZERO, 77) >> 16) as u16),
        ori(T1, T1, 77),
        sw(T1, 0x1010, T0),
        ori(V0, ZERO, 1),
        lui(T0, 0xb000),
        ori(T0, T0, 0x2000),
        jr(T0),
        addiu(V0, V0, 1),
    ]);
    bytes[0x2000..0x2004].copy_from_slice(&addiu(V0, V0, 2).to_be_bytes());
    let mut m = cartridge::load(&bytes, 4).unwrap();
    run(&mut m, 5);
    assert_eq!(m.cpu().gpr[V0 as usize], 77);
    run(&mut m, 4);
    assert_eq!(m.cpu().pc, 0xffff_ffff_b000_2000);
    assert_eq!(m.cpu().gpr[V0 as usize], 78);
    run(&mut m, 1);
    assert_eq!(m.cpu().gpr[V0 as usize], 80);
}

#[test]
fn instruction_fetch_checks_alignment_and_bounds_before_reading() {
    for offset in [1, 4] {
        let bytes = image(&[lui(T0, 0x8040), addiu(T0, T0, offset - 4), jr(T0), 0]);
        let mut m = cartridge::load(&bytes, 4).unwrap();
        run(&mut m, 4);
        let before = m.digest();
        let fault = m.step().unwrap_err();
        if offset == 1 {
            assert!(matches!(fault, Fault::Unaligned { .. }));
        } else {
            assert!(matches!(fault, Fault::Unmapped { .. }));
        }
        assert_eq!(m.digest(), before);
    }
}

#[test]
fn joybus_controller_status_reset_and_eeprom_no_device_probe() {
    // Libultra osContInit / osEepromProbe style PIF packet:
    // ch0: Info (0x00, tx=1, rx=3) -> 05 00 01
    // ch1: Reset (0xFF, tx=1, rx=3) -> 05 00 01
    // ch2: Skip (0x00)
    // ch3: Read Buttons (0x01, tx=1, rx=4) -> pad 4 word
    // ch4: EEPROM status probe (0x00, tx=1, rx=3) -> rx |= 0x80 (no device)
    let mut bytes = image(&[
        lui(1, 0xa480),
        ori(2, 0, 0x2000),
        sw(2, 0, 1),        // SI_DRAM_ADDR = 0x2000
        lui(3, 0xbfc0),
        ori(3, 3, 0x7c0),
        sw(3, 16, 1),       // PIF_WR64B
        lw(4, 60, 3),       // serialize via PIF read
        sw(3, 4, 1),        // PIF_RD64B
        lw(5, 60, 3),       // serialize via PIF read
    ]);
    let mut pkt = [0u8; 64];
    // ch0 @ 0: [1, 3, 0x00, 0, 0, 0]
    pkt[0..6].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
    // ch1 @ 6: [1, 3, 0xff, 0, 0, 0]
    pkt[6..12].copy_from_slice(&[1, 3, 0xff, 0, 0, 0]);
    // ch2 @ 12: skip 0x00
    pkt[12] = 0x00;
    // ch3 @ 13: [1, 4, 0x01, 0, 0, 0, 0]
    pkt[13..20].copy_from_slice(&[1, 4, 0x01, 0, 0, 0, 0]);
    // ch4 @ 20: [1, 3, 0x00, 0, 0, 0]
    pkt[20..26].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
    pkt[26] = 0xfe;
    pkt[63] = 1;
    bytes[0x2000..0x2040].copy_from_slice(&pkt);

    let mut m = cartridge::load(&bytes, 4).unwrap();
    let pads = [0x1111, 0x2222, 0x3333, 0x4444].map(|buttons| Pad {
        buttons,
        ..Pad::default()
    });
    assert!(m.latch_four(pads));
    run(&mut m, 9);

    let read_byte = |m: &Machine, off: u32| -> u8 {
        let w = m.peek(0x8000_2000 + (off & !3)).unwrap();
        ((w >> (24 - 8 * (off & 3))) & 0xff) as u8
    };
    // ch0 info: rx=3 (no error), [0x05, 0x00, 0x02]
    assert_eq!(read_byte(&m, 1), 3);
    assert_eq!([read_byte(&m, 3), read_byte(&m, 4), read_byte(&m, 5)], [0x05, 0x00, 0x02]);
    // ch1 reset: rx=3, [0x05, 0x00, 0x02]
    assert_eq!(read_byte(&m, 7), 3);
    assert_eq!([read_byte(&m, 9), read_byte(&m, 10), read_byte(&m, 11)], [0x05, 0x00, 0x02]);
    // ch3 buttons: pad 4 (0x4444_0000)
    let p3 = u32::from_be_bytes([
        read_byte(&m, 16),
        read_byte(&m, 17),
        read_byte(&m, 18),
        read_byte(&m, 19),
    ]);
    assert_eq!(p3, pads[3].word());
    // ch4 EEPROM probe: no-device bit 7 set (0x83)
    assert_eq!(read_byte(&m, 21), 0x83);
}

#[test]
fn pi_bsd_timing_and_ri_registers_round_trip_and_checkpoint() {
    let bytes = image(&[
        lui(1, 0xa460),
        ori(2, 0, 0x0040),
        sw(2, 0x14, 1), // PI_BSD_DOM1_LAT = 0x40
        ori(2, 0, 0x00ff),
        sw(2, 0x1c, 1), // PI_BSD_DOM1_PGS = 0x0f (masked to 4 bits)
        lw(4, 0x14, 1),
        lw(5, 0x1c, 1),
        lui(3, 0xa470),
        lw(6, 0x0c, 3), // RI_SELECT -> 0x14
        sw(0, 0x00, 3), // RI_MODE write accepted
    ]);
    let mut m = cartridge::load(&bytes, 4).unwrap();
    run(&mut m, 10);
    assert_eq!(m.cpu().gpr[4], 0x40);
    assert_eq!(m.cpu().gpr[5], 0x0f);
    assert_eq!(m.cpu().gpr[6], 0x14);
    let saved = checkpoint(&m);
    let mut restored = cartridge::load(&bytes, 4).unwrap();
    restored.restore_checkpoint(&saved).unwrap();
    assert_eq!(restored.digest(), m.digest());
}

#[test]
fn fpr_snapshot_matches_live_machine_after_v13_checkpoint_restore() {
    let mtc1 = |rt: u32, fs: u32| (17 << 26) | (4 << 21) | (rt << 16) | (fs << 11);
    let bytes = image(&[
        lui(T1, 0x2400),
        mtc0(T1, longcouch_64::cop0::STATUS), // CU1 = 1, FR = 1
        lui(T0, 0x3F80),
        mtc1(T0, 2), // write nonzero float into $f2
        NOP,
    ]);
    let mut live = cartridge::load(&bytes, 4).unwrap();
    run(&mut live, 5);
    let saved = checkpoint(&live);
    let mut restored = cartridge::load(&bytes, 4).unwrap();
    restored.restore_checkpoint(&saved).unwrap();
    assert_eq!(live.digest(), restored.digest());
    assert!(live.snapshot() == restored.snapshot());
}

#[test]
fn unmapped_rdram_probe_reads_zero_drops_writes_and_keeps_fetch_strict() {
    let bytes = image(&[
        // Probe 0xA040_0000 (just above 4 MiB) like libultra osGetMemSize:
        lui(T0, 0xA040),
        lui(T1, 0x1234),
        ori(T1, T1, 0x5678),
        sw(T1, 0, T0),  // dropped on 4 MiB, stored on 8 MiB
        lw(S0, 0, T0),  // 0 on 4 MiB, 0x12345678 on 8 MiB
        lw(S1, 0x0FFFCu16 as i16, T0),
        // Jump to unmapped RDRAM 0x8040_0000 -> instruction fetch must still fault on 4 MiB!
        lui(T2, 0x8040),
        jr(T2),
        NOP,
    ]);

    let mut m4 = cartridge::load(&bytes, 4).unwrap();
    let d_before = {
        run(&mut m4, 3);
        m4.digest()
    };
    // SW to 0xA040_0000 must drop silently and leave RAM untouched.
    m4.step().unwrap();
    assert_ne!(m4.digest(), d_before); // PC/steps changed
    assert_eq!(m4.peek(0x8040_0000), None);
    run(&mut m4, 2);
    assert_eq!(m4.cpu().gpr[S0 as usize], 0);
    assert_eq!(m4.cpu().gpr[S1 as usize], 0);
    // JR to 0x8040_0000 + delay slot, then fetch at 0x8040_0000 faults.
    run(&mut m4, 3);
    assert!(matches!(
        m4.step(),
        Err(Fault::Unmapped {
            addr: 0xFFFF_FFFF_8040_0000,
            ..
        })
    ));

    // On 8 MiB, the exact same store/load reads back 0x1234_5678.
    let mut m8 = cartridge::load(&bytes, 8).unwrap();
    run(&mut m8, 6);
    assert_eq!(m8.cpu().gpr[S0 as usize], 0x1234_5678);
    assert_eq!(m8.cpu().gpr[S1 as usize], 0);
}

#[test]
fn pi_dom1_a3_open_bus_and_locked_pif_rom_reads_and_mirrors() {
    let bytes = image(&[
        lui(T0, 0xBFF0),
        lw(S0, 0x0000, T0), // 0xBFF0_0000 (Partner-N64 probe): open bus -> 0
        lw(S1, 0x1234, T0), // 0xBFF0_1234: open bus -> 0x1234_1234
        lui(T1, 0xBFC0),
        lw(S2, 0x0000, T1), // 0xBFC0_0000 (locked PIF ROM): reads 0
        lui(T2, 0xABCD),
        sw(T2, 0x0000, T1), // write to locked PIF ROM: ignored
        lw(S3, 0x0000, T1), // still 0
        // Write a word to PIF RAM at 0xBFC0_07C0 and read it back via 2 KiB mirror 0xBFC0_0FC0
        sw(T2, 0x07C0, T1),
        lw(S4, 0x0FC0, T1),
    ]);
    let mut m = cartridge::load(&bytes, 4).unwrap();
    run(&mut m, 10);
    assert_eq!(m.cpu().gpr[S0 as usize], 0);
    assert_eq!(m.cpu().gpr[S1 as usize], 0x1234_1234);
    assert_eq!(m.cpu().gpr[S2 as usize], 0);
    assert_eq!(m.cpu().gpr[S3 as usize], 0);
    assert_eq!(m.cpu().gpr[S4 as usize], 0xFFFF_FFFF_ABCD_0000);
}

/// Patch the last 4 bytes of `buf` so `cartridge::crc32(buf) == target`.
fn patch_crc32(buf: &mut [u8], target: u32) {
    let n = buf.len();
    // Compute raw (un-inverted) CRC after prefix `buf[..n-4]`.
    let mut crc = !cartridge::crc32(&buf[..n - 4]);
    // Invert the 32 reflected CRC steps backward from `!target` to find the 4 trailing bytes.
    let mut want = !target;
    let mut xor_bits = 0u32;
    for _ in 0..32 {
        let bit = want & 0x8000_0000 != 0;
        want = if bit {
            ((want ^ 0xEDB8_8320) << 1) | 1
        } else {
            want << 1
        };
        xor_bits = (xor_bits >> 1) | if bit { 0x8000_0000 } else { 0 };
    }
    let _ = xor_bits;
    let patch = (want ^ crc).to_le_bytes();
    buf[n - 4..n].copy_from_slice(&patch);
    // Double check:
    crc = cartridge::crc32(buf);
    assert_eq!(crc, target);
}

#[test]
fn cic_6105_boot_state_sets_os_cic_id_and_stage2() {
    let mut rom = image(&[NOP]);
    // Put synthetic words at ROM 0x40, 0x6D0 (0x554 + 0x17C), and 0x838 (maps to RDRAM 0x2E8).
    rom[0x40..0x44].copy_from_slice(&0x03A0_4820u32.to_be_bytes());
    rom[0x6D0..0x6D4].copy_from_slice(&0x2529_0004u32.to_be_bytes());
    rom[0x838..0x83C].copy_from_slice(&0xC86E_2000u32.to_be_bytes());
    // Patch the synthetic IPL3 area (0x40..0x1000) to hash to CIC-6105 (0x98BC_2C86).
    patch_crc32(&mut rom[0x40..0x1000], 0x98BC_2C86);
    assert_eq!(
        cartridge::Cic::detect(&rom),
        Some(cartridge::Cic {
            id: 6105,
            seed: 0x91,
            entry_offset: 0,
        })
    );
    let m = cartridge::load(&rom, 8).unwrap();
    assert_eq!(m.cop0().unwrap().count, cartridge::COUNT_POST_IPL3);
    assert_eq!(m.peek(0x8000_0310), Some(0x17D9)); // osCicId = 6105 (checked by Conker)
    assert_eq!(m.peek(0x8000_03F0), Some(8 << 20)); // osMemSize mirror
    assert_eq!(m.peek(0x8000_02E8), Some(0xC86E_2000)); // stage-2 word (checked by Perfect Dark)
    // CIC-6105 fills DMEM and IMEM with 0xA400_2000.
    assert_eq!(m.peek(0xA400_0000), Some(0xA400_2000));
    assert_eq!(m.peek(0xA400_1000), Some(0xA400_2000));
    assert_eq!(m.peek(0xA400_1FFC), Some(0xA400_2000));

    // Verify CIC-6105 RSP boot registers via a small RSP program that checks a0, a1, a2, t3
    // (like OoT's rspboot) and writes a pass marker to DMEM[0] before BREAK.
    let rsp_prog: [u32; 16] = [
        lui(1, 0x03A0),
        ori(1, 1, 0x4820),
        bne(4, 1, 12), // a0 != 0x03A0_4820 -> fail
        NOP,
        lui(1, 0x2529),
        ori(1, 1, 0x0004),
        bne(6, 1, 8), // a2 != 0x2529_0004 -> fail
        NOP,
        ori(1, 0, 0x03D8),
        bne(11, 1, 5), // t3 != 0x3D8 -> fail
        NOP,
        (0 << 26) | (5 << 16) | (1 << 11) | (12 << 6) | 2, // srl $1, a1, 12
        addiu(1, 1, -0x4C),
        (0x0B << 26) | (1 << 21) | (1 << 16) | 4, // sltiu $1, $1, 4 (in 0x4C..=0x4F)
        sw(1, 0, 0),                              // DMEM[0] = 1 iff all checks pass
        0x0D,                                     // BREAK
    ];
    let mut cpu_code = vec![lui(T0, 0xA400), lui(T1, 0xA404), lui(T2, 0xA408)];
    for (i, w) in rsp_prog.iter().enumerate() {
        cpu_code.push(lui(T3, (*w >> 16) as u16));
        cpu_code.push(ori(T3, T3, *w as u16));
        cpu_code.push(sw(T3, (0x1000 + 4 * i) as i16, T0));
    }
    cpu_code.extend([
        sw(ZERO, 0, T2),          // SP_PC = 0
        ori(T3, ZERO, 0x0001),    // CLR_HALT
        sw(T3, 0x10, T1),         // start RSP
        beq(ZERO, ZERO, -1),      // spin while RSP finishes
        NOP,
    ]);
    let mut rom2 = image(&cpu_code);
    rom2[0x40..0x44].copy_from_slice(&0x03A0_4820u32.to_be_bytes());
    rom2[0x6D0..0x6D4].copy_from_slice(&0x2529_0004u32.to_be_bytes());
    patch_crc32(&mut rom2[0x40..0x1000], 0x98BC_2C86);
    let mut m2 = cartridge::load(&rom2, 8).unwrap();
    run(&mut m2, 200);
    assert_eq!(m2.peek(0xA400_0000), Some(1));
}

#[test]
fn cic_6103_boot_state_fills_sp_memory_and_sets_imem_marker() {
    // CIC-6103 subtracts 0x10_0000 from the header entry point.
    let mut rom = image(&[NOP]);
    rom[8..12].copy_from_slice(&0x8010_1000u32.to_be_bytes());
    patch_crc32(&mut rom[0x40..0x1000], 0x0B05_0EE0);
    assert_eq!(
        cartridge::Cic::detect(&rom),
        Some(cartridge::Cic {
            id: 6103,
            seed: 0x78,
            entry_offset: 0x10_0000,
        })
    );
    let m = cartridge::load(&rom, 4).unwrap();
    // CIC-6103 fills DMEM and IMEM with 0xFFFF_FFFF, with IMEM[0] = 0x0000_17D7
    // (checked by Banjo-Kazooie and Diddy Kong Racing before loading rspboot).
    assert_eq!(m.peek(0xA400_0000), Some(0xFFFF_FFFF));
    assert_eq!(m.peek(0xA400_0FFC), Some(0xFFFF_FFFF));
    assert_eq!(m.peek(0xA400_1000), Some(0x0000_17D7));
    assert_eq!(m.peek(0xA400_1004), Some(0xFFFF_FFFF));
    assert_eq!(m.peek(0xA400_1FFC), Some(0xFFFF_FFFF));
}

#[test]
fn cartridge_cop0_count_ticks_every_step_and_matches_idle_fold() {
    // Program VI for a short 4-line field, arm COP0 Compare 137 ticks ahead,
    // start a tiny quiet RSP loop, and spin in the canonical `b .; nop` idle loop.
    // Verifies:
    //   1. On cartridge machines, COP0 Count advances +1 per retired instruction
    //      (matching real N64 46.875 MHz Count against 48.68 MHz VI_H_SYNC).
    //   2. `step_frame` (plain) and `step_frame_fast` (burst + trivial-spin idle fold)
    //      produce bit-identical final state, Count, Cause.IP7, and step counts.
    let mfc0 = |rt: u32, rd: u32| (0x10 << 26) | (rt << 16) | (rd << 11);
    let mtc0 = |rt: u32, rd: u32| (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11);
    let mut code = vec![
        lui(T0, 0xA440),
        ori(T1, ZERO, 0x0302),
        sw(T1, 0x00, T0), // VI_CTRL = RGBA5551 + AA_REPLICATE
        ori(T1, ZERO, 0x2000),
        sw(T1, 0x04, T0), // VI_ORIGIN
        ori(T1, ZERO, 4),
        sw(T1, 0x08, T0), // VI_WIDTH
        ori(T1, ZERO, 10),
        sw(T1, 0x0C, T0), // VI_V_INTR
        lui(T1, 16),
        ori(T1, T1, 20),
        sw(T1, 0x24, T0), // VI_H_VIDEO
        lui(T1, 2),
        ori(T1, T1, 10),
        sw(T1, 0x28, T0), // VI_V_VIDEO
        ori(T1, ZERO, 0x0400),
        sw(T1, 0x30, T0), // VI_X_SCALE
        sw(T1, 0x34, T0), // VI_Y_SCALE
        ori(T1, ZERO, 63),
        sw(T1, 0x1C, T0), // VI_H_SYNC = 63 (64 steps/line)
        // Arm COP0 Compare 137 ticks ahead (IP7 masked off so we check Cause.IP7 cleanly).
        mfc0(T2, 9),
        addiu(T2, T2, 137),
        mtc0(T2, 11),
        // Start VI beam (V_SYNC = 11 -> 6 lines).
        ori(T1, ZERO, 11),
        sw(T1, 0x18, T0),
        // Start a tiny quiet RSP loop (`addiu r1, r1, 1; b -2; nop`) in IMEM.
        lui(T0, 0xA400),
        lui(T1, 0x2421),
        ori(T1, T1, 1),
        sw(T1, 0x1000, T0),
        lui(T1, 0x1000),
        ori(T1, T1, 0xFFFE),
        sw(T1, 0x1004, T0),
        sw(ZERO, 0x1008, T0),
        lui(T0, 0xA408),
        sw(ZERO, 0x00, T0), // SP_PC = 0
        lui(T0, 0xA404),
        ori(T1, ZERO, 1),
        sw(T1, 0x10, T0), // SP_STATUS = CLR_HALT
    ];
    code.extend([
        beq(ZERO, ZERO, -1), // canonical `b .; nop` OS idle spin
        NOP,
    ]);
    let rom = image(&code);
    let mut plain = cartridge::load(&rom, 4).unwrap();
    let mut fast = cartridge::load(&rom, 4).unwrap();
    let c0_start = plain.cop0().unwrap().count;
    let s_plain = plain.step_frame(Pad::default(), 50_000).unwrap();
    let s_fast = fast.step_frame_fast(Pad::default(), 50_000).unwrap();
    assert_eq!(s_plain, s_fast);
    assert_eq!(plain.digest(), fast.digest());
    let c0_end = plain.cop0().unwrap();
    assert_eq!(c0_end.count.wrapping_sub(c0_start), s_plain as u32);
    assert_ne!(c0_end.cause & (1 << 15), 0, "Compare IP7 should have fired");
    assert!(fast.frame_profile().idle_steps > 0, "trivial spin should have idle-folded");
}

#[test]
fn cartridge_rom_stores_drop_preserve_reads_and_keep_unmapped_pi_strict() {
    // Original program: write 1, 2, 4 and 8 bytes into in-image ROM and past-image ROM
    // (including 0xB3FF_0014 and 0xB0FF_BF00), read them back, then verify an unmapped
    // 64DD/PI store at 0xA500_0000 still faults. @ref LLP 0005#d1
    let sd = |rt: u32, off: i16, rs: u32| (63 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let bytes = image(&[
        lui(T0, 0xB000),
        lui(T1, 0xDEAD),
        ori(T1, T1, 0xBEEF),
        sw(T1, 0x0000, T0), // 4-byte store to ROM header
        sh(T1, 0x0002, T0), // 2-byte store to ROM header
        sb(T1, 0x0003, T0), // 1-byte store to ROM header
        sd(T1, 0x0000, T0), // 8-byte store to ROM header
        lw(S0, 0x0000, T0), // must still read 0x8037_1240
        lui(T2, 0xB3FF),
        sw(ZERO, 0x0014, T2), // 4-byte store past ROM image (IS-Viewer range)
        lw(S1, 0x0014, T2),   // open bus: 0x0014_0014
        lui(T3, 0xB100), // 0xBF00 is a negative signed offset.
        ori(T4, ZERO, 1),
        sw(T4, 0xBF00u16 as i16, T3), // 4-byte store to 0xB0FF_BF00 (past 1 MiB image)
        lw(S2, 0xBF00u16 as i16, T3), // open bus: 0xBF00_BF00
        lui(T5, 0xA500),
        sw(T1, 0x0000, T5), // unmapped 64DD PI space still faults
    ]);
    let mut m = cartridge::load(&bytes, 8).unwrap();
    run(&mut m, 15);
    assert_eq!(m.cpu().gpr[S0 as usize] as u32, 0x8037_1240);
    assert_eq!(m.cpu().gpr[S1 as usize] as u32, 0x0014_0014);
    assert_eq!(m.cpu().gpr[S2 as usize] as u32, 0xBF00_BF00);
    assert_eq!(m.peek(0xB000_0000), Some(0x8037_1240));
    let saved = checkpoint(&m);
    let mut restored = cartridge::load(&bytes, 8).unwrap();
    restored.restore_checkpoint(&saved).unwrap();
    assert_eq!(restored.digest(), m.digest());
    m.step().unwrap(); // lui t5, 0xa500
    assert!(matches!(
        m.step(),
        Err(Fault::Unmapped {
            addr: 0xFFFF_FFFF_A500_0000,
            ..
        })
    ));
}

#[test]
fn pi_dma_dom1_a3_reads_open_bus_marks_dirty_and_checkpoints() {
    // Original program: PI DMA 128 bytes from PI Domain 1 Address 3 (0x1FFF_C000)
    // across two RDRAM pages at 0x0002_0FC0, then RDRAM -> 0x1FFF_C000 (drops silently). @ref LLP 0005#d1
    let bytes = image(&[
        lui(T0, 0xA460),
        lui(T1, 0x0002),
        ori(T1, T1, 0x0FC0),
        sw(T1, 0x00, T0), // PI_DRAM = 0x0002_0FC0
        lui(T1, 0x1FFF),
        ori(T1, T1, 0xC000),
        sw(T1, 0x04, T0), // PI_CART = 0x1FFF_C000 (PI Dom1 A3)
        ori(T1, ZERO, 127),
        sw(T1, 0x0C, T0), // PI_WR_LEN = 127 (128 bytes -> RDRAM)
        // Wait for DMA completion (128 / 8 = 16 steps)
        NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP,
        NOP, NOP, NOP, NOP, NOP, NOP, NOP, NOP,
        ori(T1, ZERO, 2),
        sw(T1, 0x10, T0), // ack MI_PI
        ori(T1, ZERO, 31),
        sw(T1, 0x08, T0), // PI_RD_LEN = 31 (32 bytes RDRAM -> Dom1 A3, drops)
        NOP, NOP, NOP, NOP,
        lui(T1, 0x1FC0),
        sw(T1, 0x04, T0), // PI_CART = PIF ROM (not a PI DMA range) -> faults
    ]);
    let mut m = cartridge::load(&bytes, 8).unwrap();
    // Put a sentinel on each side of the page boundary before starting DMA.
    assert!(m.patch_ram(0x20FFE, 2, 0x1234));
    assert!(m.patch_ram(0x21000, 2, 0x5678));
    run(&mut m, 9);
    assert_eq!(m.device_peek(PI_STATUS), Some(1));
    // Capture both portable V14 checkpoint and PageSnapshot mid-DMA.
    let mid_cp = checkpoint(&m);
    let mid_pages = m.save_pages(None);
    let mut from_cp = cartridge::load(&bytes, 8).unwrap();
    from_cp.restore_checkpoint(&mid_cp).unwrap();

    let finish = |machine: &mut Machine| {
        run(machine, 16);
        assert_eq!(machine.device_peek(PI_STATUS), Some(8)); // MI_PI raised
        assert_eq!(machine.peek(0x8002_0FC0), Some(0xC000_C000));
        assert_eq!(machine.peek(0x8002_0FC4), Some(0xC004_C004));
        assert_eq!(machine.peek(0x8002_103C), Some(0xC07C_C07C));
        // Ack MI_PI and run RDRAM -> Dom1 A3 DMA (drops cleanly + raises MI_PI).
        run(machine, 8);
        assert_eq!(machine.device_peek(PI_STATUS), Some(8));
        machine.digest()
    };
    let expected = finish(&mut m);
    assert_eq!(finish(&mut from_cp), expected);
    let after = m.save_pages(Some(&mid_pages));
    let mut guest = cartridge::load(&bytes, 8).unwrap();
    guest.restore_pages(&after).unwrap();
    assert_eq!(guest.digest(), expected);
    m.restore_pages(&mid_pages).unwrap();
    // Check the original bytes before the replay can overwrite them.
    assert_eq!(m.peek(0x8002_0FFC).unwrap() & 0xffff, 0x1234);
    assert_eq!(m.peek(0x8002_1000).unwrap() >> 16, 0x5678);
    assert_eq!(finish(&mut m), expected);

    // PIF ROM base (0x1FC0_0000) is still rejected as a PI_CART DMA target.
    m.step().unwrap();
    assert!(matches!(m.step(), Err(Fault::Unmapped { .. })));

    // Forged mid-DMA checkpoint whose len would cross 0x8000_0000 (or wrap u32) is rejected.
    let mut bad = mid_cp;
    let sum = bad.len() - 8;
    let cart_at = sum
        - m.ram_bytes()
        - cartridge::STATE_BYTES
        - longcouch_64::rsp::STATE_BYTES
        - longcouch_64::fpu::STATE_BYTES
        - longcouch_64::ai::STATE_BYTES
        - longcouch_64::tlb::STATE_BYTES
        - longcouch_64::rdp::STATE_BYTES
        - longcouch_64::flashram::STATE_BYTES;
    // Set PI_CART = 0x7FFF_FFC0, len = 128 (crosses 0x8000_0000).
    bad[cart_at + 4..cart_at + 8].copy_from_slice(&0x7FFF_FFC0u32.to_be_bytes());
    let hash = bad[..sum].iter().fold(0xcbf29ce484222325_u64, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    });
    bad[sum..].copy_from_slice(&hash.to_be_bytes());
    assert_eq!(m.restore_checkpoint(&bad), Err(RestoreError::Cop0));
}

#[test]
fn cartridge_joybus_si_dma_yields_between_issue_and_irq_and_checkpoints() {
    // Original program: start a Joybus PIF_WR64B (control = 1) and PIF_RD64B,
    // verify SI_STATUS.DMA_BUSY remains asserted across CART_DMA_STEPS (not 32),
    // verify mid-DMA V14 checkpoint restore, and verify step_frame vs step_frame_fast
    // idle-folding parity across the full Joybus round-trip. @ref LLP 0005#d2
    let mut code = vec![
        lui(T0, 0xA440),
        ori(T1, ZERO, 0x0302),
        sw(T1, 0x00, T0), // VI_CTRL
        ori(T1, ZERO, 0x3000),
        sw(T1, 0x04, T0), // VI_ORIGIN
        ori(T1, ZERO, 4),
        sw(T1, 0x08, T0), // VI_WIDTH
        ori(T1, ZERO, 10),
        sw(T1, 0x0C, T0), // VI_V_INTR
        lui(T1, 16),
        ori(T1, T1, 20),
        sw(T1, 0x24, T0), // VI_H_VIDEO
        lui(T1, 2),
        ori(T1, T1, 10),
        sw(T1, 0x28, T0), // VI_V_VIDEO
        ori(T1, ZERO, 0x0400),
        sw(T1, 0x30, T0), // VI_X_SCALE
        sw(T1, 0x34, T0), // VI_Y_SCALE
        ori(T1, ZERO, 511),
        sw(T1, 0x1C, T0), // VI_H_SYNC (512 steps/line)
        ori(T1, ZERO, 19),
        sw(T1, 0x18, T0), // VI_V_SYNC (10 lines -> 5120 steps/frame)
        // Issue PIF_WR64B from 0x2000 (1-controller read packet, control = 1).
        lui(S0, 0xA480),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0x00, S0), // SI_DRAM_ADDR
        lui(S1, 0xBFC0),
        ori(S1, S1, 0x07C0),
        sw(S1, 0x10, S0), // PIF_WR64B
    ];
    // Keep both polls eligible for idle folding.
    let issue_wr = code.len();
    code.extend([
        lw(T2, 0x18, S0),
        andi(T2, T2, 1),
        bne(T2, ZERO, -3),
        NOP,
        sw(ZERO, 0x18, S0), // ack MI_SI
        // Issue PIF_RD64B into 0x2040.
        ori(T1, ZERO, 0x2040),
        sw(T1, 0x00, S0),
        sw(S1, 0x04, S0), // PIF_RD64B
    ]);
    code.extend([
        lw(T2, 0x18, S0),
        andi(T2, T2, 1),
        bne(T2, ZERO, -3),
        NOP,
        sw(ZERO, 0x18, S0), // ack MI_SI
        beq(ZERO, ZERO, -1),
        NOP,
    ]);
    let mut bytes = image(&code);
    bytes[0x2000..0x2004].copy_from_slice(&[0xFF, 1, 4, 1]);
    bytes[0x2008] = 0xFE;
    bytes[0x203F] = 1; // CONTROL_JOYBUS

    let pad = Pad {
        buttons: Pad::A,
        x: 42,
        y: -17,
    };
    let mut plain = cartridge::load(&bytes, 4).unwrap();
    let mut fast = cartridge::load(&bytes, 4).unwrap();
    plain.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
    fast.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);

    let latency = si::CART_DMA_STEPS as usize;
    run(&mut plain, issue_wr);
    assert_eq!(plain.device_peek(si::STATUS), Some(si::DMA_BUSY));
    run(&mut plain, latency - 1);
    assert_eq!(plain.device_peek(si::STATUS), Some(si::DMA_BUSY));
    let mid_wr_cp = checkpoint(&plain);
    let mut resumed_wr = cartridge::load(&bytes, 4).unwrap();
    resumed_wr.restore_checkpoint(&mid_wr_cp).unwrap();
    assert_eq!(resumed_wr.digest(), plain.digest());

    plain.step().unwrap();
    assert_eq!(plain.device_peek(si::STATUS), Some(si::INTERRUPT));
    // Let the loop exit, acknowledge SI and issue the read.
    for _ in 0..16 {
        plain.step().unwrap();
        if plain.device_peek(si::STATUS) == Some(si::DMA_BUSY) {
            break;
        }
    }
    assert_eq!(plain.device_peek(si::STATUS), Some(si::DMA_BUSY));
    // The returned pad must be the one sampled at issue time.
    plain.latch_four([Pad::default(); 4]);
    run(&mut plain, latency - 1);
    assert_eq!(plain.device_peek(si::STATUS), Some(si::DMA_BUSY));
    let mid_rd_cp = checkpoint(&plain);
    let mut resumed_rd = cartridge::load(&bytes, 4).unwrap();
    resumed_rd.restore_checkpoint(&mid_rd_cp).unwrap();

    plain.step().unwrap();
    assert_eq!(plain.device_peek(si::STATUS), Some(si::INTERRUPT));
    assert_eq!(plain.peek(0x8000_2044), Some(pad.word()));

    // Compare fast stepping against normal stepping and both in-flight restores.
    let s_fast = fast.step_frame_fast(pad, 20_000).unwrap();
    resumed_wr.step_frame(pad, 20_000).unwrap();
    plain.step_frame(pad, 20_000).unwrap();
    resumed_rd.step_frame(pad, 20_000).unwrap();

    assert_eq!(plain.digest(), fast.digest());
    assert_eq!(resumed_wr.digest(), fast.digest());
    assert_eq!(resumed_rd.digest(), fast.digest());
    assert!(s_fast > 2 * u64::from(si::CART_DMA_STEPS));
    assert_eq!(fast.peek(0x8000_2044), Some(pad.word()));
}

#[test]
fn rumble_pak_joybus_and_checkpoint_round_trip() {
    // Guest runs four sequential SI PIF_WR64B + PIF_RD64B Joybus packets:
    //   0x2000 -> 0x2200: status on ch0..3
    //   0x2040 -> 0x2240: init write (0x80 to 0x8000) on ch0
    //   0x2080 -> 0x2280: probe read (0x8000) on ch0
    //   0x20C0 -> 0x22C0: motor ON write (0x01 to 0xC000) on ch0
    //   0x2100 -> 0x2300: motor OFF write (0x00 to 0xC000) on ch0
    let mut code = vec![
        lui(S0, 0xA480), // SI base
        lui(S1, 0xBFC0),
        ori(S1, S1, 0x07C0), // PIF_RAM
    ];
    let emit_si_xfer = |code: &mut Vec<u32>, src: u16, dst: u16| {
        code.extend([
            ori(T0, ZERO, src),
            sw(T0, 0x00, S0), // SI_DRAM_ADDR = src
            sw(S1, 0x10, S0), // PIF_WR64B
            // Serialize by reading PIF RAM word 0 (drains pending SI transfer).
            lw(T1, 0x00, S1),
            ori(T0, ZERO, dst),
            sw(T0, 0x00, S0), // SI_DRAM_ADDR = dst
            sw(S1, 0x04, S0), // PIF_RD64B
            lw(T1, 0x00, S1),
        ]);
    };
    emit_si_xfer(&mut code, 0x2000, 0x2200);
    emit_si_xfer(&mut code, 0x2040, 0x2240);
    emit_si_xfer(&mut code, 0x2080, 0x2280);
    emit_si_xfer(&mut code, 0x20C0, 0x22C0);
    let after_on_steps = code.len();
    emit_si_xfer(&mut code, 0x2100, 0x2300);
    code.extend([beq(ZERO, ZERO, -1), NOP]);

    let mut rom = image(&code);
    // Packet 0 (0x2000): status on channels 0..3
    for ch in 0..4 {
        let p = 0x2000 + ch * 6;
        rom[p..p + 6].copy_from_slice(&[1, 3, 0x00, 0, 0, 0]);
    }
    rom[0x2000 + 24] = 0xFE;
    rom[0x203F] = 0x01;
    // Packet 1 (0x2040): init write 0x80 to 0x8000 on ch0
    rom[0x2040..0x2045].copy_from_slice(&[35, 1, 0x03, 0x80, 0x01]);
    rom[0x2045..0x2065].fill(0x80);
    rom[0x2040 + 38] = 0xFE;
    rom[0x207F] = 0x01;
    // Packet 2 (0x2080): probe read 0x8000 on ch0
    rom[0x2080..0x2085].copy_from_slice(&[3, 33, 0x02, 0x80, 0x01]);
    rom[0x2080 + 38] = 0xFE;
    rom[0x20BF] = 0x01;
    // Packet 3 (0x20C0): motor ON write 0x01 to 0xC000 on ch0
    rom[0x20C0..0x20C5].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
    rom[0x20C5..0x20E5].fill(0x01);
    rom[0x20C0 + 38] = 0xFE;
    rom[0x20FF] = 0x01;
    // Packet 4 (0x2100): motor OFF write 0x00 to 0xC000 on ch0
    rom[0x2100..0x2105].copy_from_slice(&[35, 1, 0x03, 0xC0, 0x1B]);
    rom[0x2100 + 38] = 0xFE;
    rom[0x213F] = 0x01;

    let mut m = cartridge::load(&rom, 4).unwrap();
    assert_eq!(m.rumble_pak_mask(), 0);
    assert_eq!(m.rumble_state(), 0);
    m.set_rumble_pak_mask(0b0101);
    assert_eq!(m.rumble_pak_mask(), 0b0101);

    // Run through status, init, probe, and motor ON.
    run(&mut m, after_on_steps);
    assert_eq!(m.rumble_state(), 0b0001);
    // Check status replies in RDRAM 0x2200: ch0 & ch2 report pak (0x01), ch1 & ch3 report none (0x02).
    assert_eq!(m.peek(0x80002204), Some(0x0001_0103)); // ch0 [00, 01] followed by ch1 [01, 03]
    assert_eq!(m.peek(0x80002208), Some(0x0005_0002)); // ch1 [cmd=00, 05, 00, 02]
    assert_eq!(m.peek(0x80002210), Some(0x0001_0103)); // ch2 [00, 01] followed by ch3 [01, 03]
    assert_eq!(m.peek(0x80002214), Some(0x0005_0002)); // ch3 [cmd=00, 05, 00, 02]
    // Probe read at 0x8000 returned 0x80 bytes starting at 0x2285.
    assert_eq!(m.peek(0x80002288), Some(0x8080_8080));

    let cp_on = checkpoint(&m);
    let pages_on = m.save_pages(None);
    let digest_on = m.digest();

    // Continue through motor OFF.
    run(&mut m, 16);
    assert_eq!(m.rumble_state(), 0);

    // Restore V14 checkpoint into a fresh machine: preserves both pak mask and active motor.
    let mut fresh = cartridge::load(&rom, 4).unwrap();
    fresh.restore_checkpoint(&cp_on).unwrap();
    assert_eq!(fresh.rumble_pak_mask(), 0b0101);
    assert_eq!(fresh.rumble_state(), 0b0001);
    assert_eq!(fresh.digest(), digest_on);

    // Restore page snapshot into original machine: motor turns back ON, then OFF again on replay.
    m.restore_pages(&pages_on).unwrap();
    assert_eq!(m.rumble_state(), 0b0001);
    assert_eq!(m.digest(), digest_on);
    run(&mut m, 16);
    assert_eq!(m.rumble_state(), 0);

    // Exercise C FFI exports directly.
    unsafe {
        let ptr = Box::into_raw(Box::new(fresh));
        assert_eq!(longcouch_64::ffi::oc_rumble_state(ptr), 0b0001);
        longcouch_64::ffi::oc_set_rumble_pak_mask(ptr, 0);
        assert_eq!(longcouch_64::ffi::oc_rumble_state(ptr), 0);
        longcouch_64::ffi::oc_free(ptr);
    }
}

#[test]
fn xkphys_pi_unused_and_oob_sp_dma_match_hardware() {
    // Exercise the hardware behaviors required by libdragon boot & runtime:
    //   1. SP DMA from unmapped RDRAM (> 8 MiB, 0x0080_2000) into IMEM fills IMEM with zeros.
    //   2. 64-bit kernel XKPHYS loads (0x9000_0000_1000_0000) read physical addresses when KX=1,
    //      and fault when KX=0.
    //   3. Unused PI register slots 0x0460_0034..=0x0460_003C read as 0 and ignore writes.
    // Also verify bit-exact parity between `step_frame` and `step_frame_fast`.
    let mfc0 = |rt: u32, rd: u32| (0x10 << 26) | (rt << 16) | (rd << 11);
    let mtc0 = |rt: u32, rd: u32| (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11);
    let dsll32 = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0x3C;
    let or = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x25;

    let mut code = vec![
        // Pre-fill IMEM[0] with a non-zero sentinel, then clear IMEM via SP DMA from 0x0080_2000.
        lui(T0, 0xA400),
        lui(T1, 0xDEAD),
        ori(T1, T1, 0xBEEF),
        sw(T1, 0x1000, T0),
        lui(T0, 0xA404),
        ori(T1, ZERO, 0x1000),
        sw(T1, 0x00, T0), // SP_MEM_ADDR = IMEM 0
        lui(T1, 0x0080),
        ori(T1, T1, 0x2000),
        sw(T1, 0x04, T0), // SP_DRAM_ADDR = 0x0080_2000 (> 8 MiB)
        ori(T1, ZERO, 0x0FFF),
        sw(T1, 0x08, T0), // SP_RD_LEN = 4096 bytes
        // Wait for SP_DMA_BUSY to clear.
        lw(T2, 0x18, T0),
        bne(T2, ZERO, -2),
        NOP,
        // Read cleared IMEM[0] -> S0 (must be 0).
        lui(T0, 0xA400),
        lw(S0, 0x1000, T0),
        // Enable COP0 Status.KX (bit 7) and read ROM magic via XKPHYS 0x9000_0000_1000_0000 -> S1.
        mfc0(T0, 12),
        ori(T0, T0, 0x0080), // KX
        mtc0(T0, 12),
        lui(T1, 0x9000),
        dsll32(T1, T1, 0), // T1 = 0x9000_0000_0000_0000
        lui(T2, 0x1000),   // T2 = 0x0000_0000_1000_0000 (32-bit sign-ext, positive)
        or(T1, T1, T2),    // T1 = 0x9000_0000_1000_0000
        lw(S1, 0, T1),     // ROM header magic 0x8037_1240
        // Probe unused PI register 0x0460_0034 (write ignored, read returns 0 -> S2).
        lui(T0, 0xA460),
        ori(T1, ZERO, 0x1234),
        sw(T1, 0x34, T0),
        lw(S2, 0x34, T0),
        // Minimal VI setup so step_frame finishes cleanly.
        lui(T0, 0xA440),
        ori(T1, ZERO, 0x0302),
        sw(T1, 0x00, T0),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0x04, T0),
        ori(T1, ZERO, 4),
        sw(T1, 0x08, T0),
        ori(T1, ZERO, 10),
        sw(T1, 0x0C, T0),
        lui(T1, 16),
        ori(T1, T1, 20),
        sw(T1, 0x24, T0),
        lui(T1, 2),
        ori(T1, T1, 10),
        sw(T1, 0x28, T0),
        ori(T1, ZERO, 0x0400),
        sw(T1, 0x30, T0),
        sw(T1, 0x34, T0),
        ori(T1, ZERO, 63),
        sw(T1, 0x1C, T0),
        ori(T1, ZERO, 11),
        sw(T1, 0x18, T0),
    ];
    code.extend([beq(ZERO, ZERO, -1), NOP]);

    let rom = image(&code);
    let mut plain = cartridge::load(&rom, 4).unwrap();
    let mut fast = cartridge::load(&rom, 4).unwrap();
    let s_plain = plain.step_frame(Pad::default(), 50_000).unwrap();
    let s_fast = fast.step_frame_fast(Pad::default(), 50_000).unwrap();
    assert_eq!(s_plain, s_fast);
    assert_eq!(plain.digest(), fast.digest());
    assert_eq!(plain.cpu().gpr[S0 as usize], 0, "IMEM zero-filled by OOB SP DMA");
    assert_eq!(
        plain.cpu().gpr[S1 as usize] as u32,
        0x8037_1240,
        "XKPHYS 0x9000_0000_1000_0000 read ROM header"
    );
    assert_eq!(plain.cpu().gpr[S2 as usize], 0, "PI 0x0460_0034 reads as 0");

    // Control: with KX = 0, the same XKPHYS address must fault as Unmapped.
    let bad_xkphys = vec![
        lui(T1, 0x9000),
        dsll32(T1, T1, 0),
        lui(T2, 0x1000),
        or(T1, T1, T2),
        lw(S1, 0, T1),
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    let mut m_kx0 = cartridge::load(&image(&bad_xkphys), 4).unwrap();
    let err = m_kx0.step_frame(Pad::default(), 1000).unwrap_err();
    assert!(
        matches!(err, Fault::Unmapped { addr: 0x9000_0000_1000_0000, .. }),
        "expected Unmapped when KX=0, got {err:?}"
    );
    assert_eq!(plain.device_peek(0x0460_0034), Some(0));
    assert_eq!(plain.device_peek(0x0460_0038), Some(0));
    assert_eq!(plain.device_peek(0x0460_003C), Some(0));
}

#[test]
fn xkphys_ram_store_unaligned_bounds_and_self_modifying_spin_parity() {
    // 1. XKPHYS RAM store + unaligned LWL/LWR/SWL/SWR + paged rollback parity.
    // 2. Top-of-32-bit-physical-space XKPHYS accesses (0x9000_0000_FFFF_FFF8..=FFFF_FFFF)
    //    must cleanly return Fault::Unmapped without wrapping on 32-bit targets.
    // 3. Self-modifying `b .; nop` executed via XKPHYS (overwritten by SP DMA) must produce
    //    identical results in `step_frame` and `step_frame_fast` (no stale idle-loop fold).
    let mfc0 = |rt: u32, rd: u32| (0x10 << 26) | (rt << 16) | (rd << 11);
    let mtc0 = |rt: u32, rd: u32| (0x10 << 26) | (4 << 21) | (rt << 16) | (rd << 11);
    let dsll32 = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0x3C;
    let or = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x25;
    let lwl = |rt: u32, off: i16, rs: u32| (0x22 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let lwr = |rt: u32, off: i16, rs: u32| (0x26 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let swl = |rt: u32, off: i16, rs: u32| (0x2A << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let swr = |rt: u32, off: i16, rs: u32| (0x2E << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let jr = |rs: u32| (rs << 21) | 0x08;
    let lb = |rt: u32, off: i16, rs: u32| (0x20 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let ld = |rt: u32, off: i16, rs: u32| (0x37 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);

    // Part 1 & 3: KX=1, XKPHYS aligned + unaligned RAM store/load, then jump to an XKPHYS
    // `b .; nop` loop at phys 0x3000 while SP DMA overwrites it with `mfc0 s3, Count; sw s3, 0x3010; b .; nop`.
    let code = vec![
        mfc0(T0, 12),
        ori(T0, T0, 0x0080), // KX
        mtc0(T0, 12),
        // Build XKPHYS base 0x9000_0000_0000_0000 in T9 (reg 25).
        lui(25, 0x9000),
        dsll32(25, 25, 0),
        // Aligned store + unaligned SWL/SWR + LWL/LWR at phys 0x2001 via XKPHYS.
        ori(T1, ZERO, 0x2000),
        or(T1, 25, T1),
        lui(T2, 0x1122),
        ori(T2, T2, 0x3344),
        sw(T2, 0, T1),
        sw(ZERO, 4, T1),
        lui(T3, 0xAABB),
        ori(T3, T3, 0xCCDD),
        swl(T3, 1, T1),
        swr(T3, 4, T1),
        lwl(S0, 1, T1),
        lwr(S0, 4, T1),
        // Write `b .; nop` to phys 0x3000 and replacement (`mfc0 s3, Count; sw s3, 0x3010; b .; nop`) to DMEM[0..16].
        lui(T0, 0xA000),
        lui(T2, 0x1000),
        ori(T2, T2, 0xFFFF), // beq zero, zero, -1
        sw(T2, 0x3000, T0),
        sw(ZERO, 0x3004, T0),
        sw(ZERO, 0x3010, T0),
        // Replacement in DMEM[0..16]:
        //   0: mfc0 s3 (19), Count (9)
        //   4: sw s3, 0x3010(t0)  (t0 = 0xA000_0000)
        //   8: beq zero, zero, -1
        //  12: nop
        lui(T4, 0xA400),
        lui(T2, (mfc0(19, 9) >> 16) as u16),
        ori(T2, T2, mfc0(19, 9) as u16),
        sw(T2, 0, T4),
        lui(T2, (sw(19, 0x3010, T0) >> 16) as u16),
        ori(T2, T2, sw(19, 0x3010, T0) as u16),
        sw(T2, 4, T4),
        lui(T2, 0x1000),
        ori(T2, T2, 0xFFFF),
        sw(T2, 8, T4),
        sw(ZERO, 12, T4),
        // Minimal VI setup so step_frame finishes after ~384 steps.
        lui(T5, 0xA440),
        ori(T2, ZERO, 0x0302),
        sw(T2, 0x00, T5),
        ori(T2, ZERO, 0x2000),
        sw(T2, 0x04, T5),
        ori(T2, ZERO, 4),
        sw(T2, 0x08, T5),
        ori(T2, ZERO, 10),
        sw(T2, 0x0C, T5),
        lui(T2, 16),
        ori(T2, T2, 20),
        sw(T2, 0x24, T5),
        lui(T2, 2),
        ori(T2, T2, 10),
        sw(T2, 0x28, T5),
        ori(T2, ZERO, 0x0400),
        sw(T2, 0x30, T5),
        sw(T2, 0x34, T5),
        ori(T2, ZERO, 63),
        sw(T2, 0x1C, T5),
        ori(T2, ZERO, 11),
        sw(T2, 0x18, T5),
        // Queue SP DMA (DMEM 0..128 -> RDRAM 0x3000..0x3080, 17 ticks) so it lands while spinning in XKPHYS.
        lui(T5, 0xA404),
        sw(ZERO, 0x00, T5),
        ori(T2, ZERO, 0x3000),
        sw(T2, 0x04, T5),
        ori(T2, ZERO, 127),
        sw(T2, 0x0C, T5), // SP_WR_LEN
        // Jump to XKPHYS 0x9000_0000_0000_3000!
        ori(T2, ZERO, 0x3000),
        or(T2, 25, T2),
        jr(T2),
        NOP,
    ];
    let rom = image(&code);
    let mut plain = cartridge::load(&rom, 4).unwrap();
    let mut fast = cartridge::load(&rom, 4).unwrap();
    let snap = fast.save_pages(None);
    let s_plain = plain.step_frame(Pad::default(), 50_000).unwrap();
    let s_fast = fast.step_frame_fast(Pad::default(), 50_000).unwrap();
    assert_eq!(s_plain, s_fast);
    assert_eq!(plain.digest(), fast.digest());
    assert_eq!(plain.cpu().gpr[S0 as usize] as u32, 0xAABB_CCDD);
    let stored_count = plain.peek(0x8000_3010).unwrap();
    assert_ne!(stored_count, 0, "DMA-overwritten XKPHYS loop must execute replacement");
    assert_eq!(fast.peek(0x8000_3010).unwrap(), stored_count);
    // Rollback across XKPHYS RAM writes restores cleanly and replays identically.
    fast.restore_pages(&snap).unwrap();
    assert_eq!(fast.step_frame_fast(Pad::default(), 50_000).unwrap(), s_plain);
    assert_eq!(fast.digest(), plain.digest());

    // Part 2: Top-of-physical-space XKPHYS loads/stores must return Fault::Unmapped cleanly.
    for (op_name, insn, expected_addr) in [
        ("lw 0xFFFF_FFFC", lw(S1, 0, T1), 0x9000_0000_FFFF_FFFCu64),
        ("sw 0xFFFF_FFFC", sw(ZERO, 0, T1), 0x9000_0000_FFFF_FFFCu64),
        ("lb 0xFFFF_FFFF", lb(S1, 3, T1), 0x9000_0000_FFFF_FFFFu64),
        ("ld 0xFFFF_FFF8", ld(S1, -4, T1), 0x9000_0000_FFFF_FFF8u64),
    ] {
        let probe = vec![
            mfc0(T0, 12),
            ori(T0, T0, 0x0080),
            mtc0(T0, 12),
            lui(T1, 0x9000),
            dsll32(T1, T1, 0),
            lui(T2, 0xFFFF),
            ori(T2, T2, 0xFFFC),
            // Zero-extend T2 to low 32 bits: dsll32 + dsrl32.
            dsll32(T2, T2, 0),
            (T2 << 16) | (T2 << 11) | 0x3E, // dsrl32 T2, T2, 0
            or(T1, T1, T2),
            insn,
            beq(ZERO, ZERO, -1),
            NOP,
        ];
        for use_fast in [false, true] {
            let mut m = cartridge::load(&image(&probe), 4).unwrap();
            let err = if use_fast {
                m.step_frame_fast(Pad::default(), 1000).unwrap_err()
            } else {
                m.step_frame(Pad::default(), 1000).unwrap_err()
            };
            assert!(
                matches!(err, Fault::Unmapped { addr, .. } if addr == expected_addr),
                "{op_name} (fast={use_fast}): expected Unmapped at {expected_addr:#x}, got {err:?}"
            );
        }
    }
}

#[test]
fn pif_ram_2k_mirror_writes_and_dmtc0_epc_xkphys() {
    // 1) Direct CPU store to a 2 KiB mirror of PIF RAM (`0xBFC0_0FC0..0xBFC0_1000`) writes
    //    PIF RAM, runs the CIC-6105 challenge on control byte 0x02, and reads back through
    //    canonical PIF RAM (`0xBFC0_07C0`), while `0xBFC0_0800` (locked PIF ROM mirror) drops.
    // 2) DMTC0 writing a 64-bit XKPHYS address to EPC and ErrorEPC preserves all 64 bits
    //    so ERET returns directly into XKPHYS (with Status.KX=1), while MTC0 sign-extends 32 bits.
    let dmtc0 = |rt: u32, rd: u32| (16 << 26) | (5 << 21) | (rt << 16) | (rd << 11);
    let dmfc0 = |rt: u32, rd: u32| (16 << 26) | (1 << 21) | (rt << 16) | (rd << 11);
    let eret = 0x4200_0018u32;

    let code = vec![
        // Write 0x1234_5678 to PIF RAM via 2 KiB mirror 0xBFC0_0FC0, read back via 0xBFC0_07C0.
        lui(T0, 0xBFC0),
        lui(T1, 0x1234),
        ori(T1, T1, 0x5678),
        sw(T1, 0x0FC0, T0),
        lw(S0, 0x07C0, T0),
        // Write to locked PIF ROM mirror 0xBFC0_0800 (must drop cleanly, not fault).
        sw(T1, 0x0800, T0),
        // Enable KX (bit 7), clear ERL (bit 2), set EXL (bit 1) so ERET jumps to EPC.
        ori(T2, ZERO, 0x0082),
        mtc0(T2, 12),
        // Build 64-bit XKPHYS target 0x9000_0000_0000_2000 in T3.
        lui(T3, 0x9000),
        dsll32(T3, T3, 0),
        ori(T3, T3, 0x2000),
        // Place `ori S2, ZERO, 0x5A5A; beq ZERO, ZERO, -1; nop` at RDRAM 0x2000.
        lui(T4, 0x8000),
        lui(T5, (ori(S2, ZERO, 0x5A5A) >> 16) as u16),
        ori(T5, T5, ori(S2, ZERO, 0x5A5A) as u16),
        sw(T5, 0x2000, T4),
        lui(T5, (beq(ZERO, ZERO, -1) >> 16) as u16),
        ori(T5, T5, beq(ZERO, ZERO, -1) as u16),
        sw(T5, 0x2004, T4),
        sw(ZERO, 0x2008, T4),
        // DMTC0 ErrorEPC = T3, DMFC0 back into S1 to verify 64-bit ErrorEPC preservation.
        dmtc0(T3, 30),
        dmfc0(S1, 30),
        // DMTC0 EPC = T3, then ERET directly into XKPHYS 0x9000_0000_0000_2000.
        dmtc0(T3, 14),
        eret,
        NOP,
    ];
    let rom = image(&code);
    let mut m = cartridge::load(&rom, 4).unwrap();
    for _ in 0..32 {
        m.step().unwrap();
    }
    assert_eq!(m.cpu().gpr[S0 as usize] as u32, 0x1234_5678);
    assert_eq!(m.cpu().gpr[S1 as usize], 0x9000_0000_0000_2000);
    assert_eq!(m.cpu().gpr[S2 as usize], 0x5A5A);
    assert_eq!(m.cpu().pc, 0x9000_0000_0000_2004);
}

#[test]
fn direct_pif_challenge_then_dma_read_preserves_response_and_checkpoints() {
    // Direct CPU store of CIC-6105 challenge (control = 0x02) to PIF RAM latches raw_read = true
    // so a subsequent SI PIF_RD64B returns the challenge response untouched (rather than running
    // Joybus over the challenge bytes), and survives a V14 checkpoint while raw_read is armed.
    // @ref LLP 0005#d2
    let code = vec![
        lui(T0, 0xBFC0), // PIF base
        lui(T1, 0xA480), // SI base
        // Write 15-byte challenge [0x00, 0x01, .., 0x0E] + control 0x02 at PIF RAM 0x30..0x40.
        lui(T2, 0x0001),
        ori(T2, T2, 0x0203),
        sw(T2, 0x07F0, T0),
        lui(T2, 0x0405),
        ori(T2, T2, 0x0607),
        sw(T2, 0x07F4, T0),
        lui(T2, 0x0809),
        ori(T2, T2, 0x0A0B),
        sw(T2, 0x07F8, T0),
        lui(T2, 0x0C0D),
        ori(T2, T2, 0x0E02), // control byte = 0x02 (CONTROL_CHALLENGE)
        sw(T2, 0x07FC, T0),
        // DMA PIF RAM to RDRAM 0x2000 via PIF_RD64B.
        ori(T2, ZERO, 0x2000),
        sw(T2, 0x00, T1), // SI_DRAM_ADDR
        lui(T2, 0x1FC0),
        ori(T2, T2, 0x07C0),
        sw(T2, 0x04, T1), // SI_PIF_ADDR_RD64B
        // Serialize DMA by reading PIF RAM directly.
        lw(S0, 0x07F0, T0),
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    let rom = image(&code);
    let mut m = cartridge::load(&rom, 4).unwrap();
    // Run through the direct challenge write (14 instructions), then checkpoint while raw_read=true.
    run(&mut m, 14);
    let cp = checkpoint(&m);
    let mut restored = cartridge::load(&rom, 4).unwrap();
    restored.restore_checkpoint(&cp).unwrap();
    assert_eq!(restored.digest(), m.digest());

    // Finish PIF_RD64B on both original and checkpoint-restored machines.
    run(&mut m, 6);
    run(&mut restored, 6);
    assert_eq!(restored.digest(), m.digest());

    // Expected CIC-6105 answer for [0x00..=0x0E] (ares reference vector).
    let expected: [u32; 4] = [0xBF94_E04D, 0x3B5E_C4E9, 0x911E_C8CD, 0x3372_AE00];
    for (i, want) in expected.iter().enumerate() {
        let got = m.peek(0x8000_2030 + (i as u32) * 4).unwrap();
        assert_eq!(got, *want, "challenge word {i}");
    }
    assert_eq!(m.cpu().gpr[S0 as usize] as u32, expected[0]);
}

#[test]
fn pi_dma_width_masking_and_sram_64bit_store_and_eeprom16k_detection() {
    // Verify:
    // 1) PI_RD_LEN / PI_WR_LEN mask upper 8 bits to 24-bit hardware width and odd PI_DRAM/PI_CART
    //    addresses clear bit 0.
    // 2) Aligned 64-bit `sd` / `ld` to SRAM (`0xA800_0000`) round-trips cleanly.
    // 3) Newly-cataloged 16 Kbit EEPROM title (`NRZE` Ridge Racer 64) reports `0x00C0` on
    //    channel-4 Joybus probe and persists block 255 (past 4 Kbit range) across V14 checkpoint.
    let code = vec![
        // 64-bit SRAM store + load at 0xA800_0008.
        lui(T0, 0xA800),
        lui(T1, 0x1122),
        ori(T1, T1, 0x3344),
        dsll32(T1, T1, 0),
        lui(T2, 0x5566),
        ori(T2, T2, 0x7788),
        dsll32(T2, T2, 0),
        (T2 << 16) | (T2 << 11) | 0x3E, // dsrl32 T2, T2, 0
        or(T1, T1, T2),
        sd(T1, 8, T0),
        ld(S0, 8, T0),
        // PI DMA from SRAM 0x0800_0009 (odd -> 0x0800_0008) to RDRAM 0x2001 (odd -> 0x2000),
        // with upper bits set in PI_WR_LEN (`0xAB00_0007` -> 8 bytes).
        lui(T3, 0xA460),
        ori(T4, ZERO, 0x2001),
        sw(T4, 0, T3),
        lui(T4, 0x0800),
        ori(T4, T4, 9),
        sw(T4, 4, T3),
        lui(T4, 0xAB00),
        ori(T4, T4, 7),
        sw(T4, 12, T3),
        NOP,
        NOP,
        NOP,
        // Channel 4 EEPROM status + write block 0xFE + read block 0xFE via Joybus.
        lui(T5, 0xA480),
        ori(T4, ZERO, 0x2100),
        sw(T4, 0, T5),
        lui(T6, 0x1FC0),
        ori(T6, T6, 0x07C0),
        sw(T6, 16, T5), // PIF_WR64B
        lui(T7, 0xBFC0),
        lw(ZERO, 0x07FC, T7),
        sw(T6, 4, T5), // PIF_RD64B
        lw(ZERO, 0x07FC, T7),
        // Second packet at 0x2140 reads block 0xFE back.
        ori(T4, ZERO, 0x2140),
        sw(T4, 0, T5),
        sw(T6, 16, T5),
        lw(ZERO, 0x07FC, T7),
        sw(T6, 4, T5),
        lw(ZERO, 0x07FC, T7),
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    let mut rom = image(&code);
    // Mark as real IPL3 + NRZE (Ridge Racer 64, 16 Kbit EEPROM).
    rom[0x3B..0x3F].copy_from_slice(b"NRZE");
    rom[0x40..0x48].copy_from_slice(b"BOOTCODE");

    // Packet 1 at RDRAM 0x2100 (file offset 0x2100): skip ch0..3, EEPROM write block 0xFE.
    let mut pkt1 = [0u8; 64];
    pkt1[0..4].fill(0x00);
    pkt1[4..16].copy_from_slice(&[10, 1, 0x05, 0xFE, 0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18]);
    pkt1[17] = 0xFE;
    pkt1[63] = 0x01;
    rom[0x2100..0x2140].copy_from_slice(&pkt1);

    // Packet 2 at RDRAM 0x2140: skip ch0..3, EEPROM read block 0xFE.
    let mut pkt2 = [0u8; 64];
    pkt2[0..4].fill(0x00);
    pkt2[4..8].copy_from_slice(&[2, 8, 0x04, 0xFE]);
    pkt2[16] = 0xFE;
    pkt2[63] = 0x01;
    rom[0x2140..0x2180].copy_from_slice(&pkt2);

    let mut m = cartridge::load(&rom, 4).unwrap();
    run(&mut m, 39);
    assert_eq!(m.cpu().gpr[S0 as usize], 0x1122_3344_5566_7788);
    assert_eq!(m.peek64(0x8000_2000), Some(0x1122_3344_5566_7788));
    // Readback of block 0xFE in pkt2 response area (0x2140 + 8 = 0x2148).
    assert_eq!(m.peek64(0x8000_2148), Some(0xA1B2_C3D4_E5F6_0718));

    // V14 checkpoint preserves both 64-bit SRAM and 16 Kbit EEPROM block 0xFE.
    let cp = checkpoint(&m);
    let mut restored = cartridge::load(&rom, 4).unwrap();
    restored.restore_checkpoint(&cp).unwrap();
    assert_eq!(restored.digest(), m.digest());
}

#[test]
fn unaligned_word_and_dword_access_in_unmapped_rdram_reads_zero_drops_writes() {
    let lwl = |rt: u32, off: i16, rs: u32| (0x22 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let lwr = |rt: u32, off: i16, rs: u32| (0x26 << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let swl = |rt: u32, off: i16, rs: u32| (0x2A << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let swr = |rt: u32, off: i16, rs: u32| (0x2E << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let ldl = |rt: u32, off: i16, rs: u32| (0x1A << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let ldr = |rt: u32, off: i16, rs: u32| (0x1B << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let sdl = |rt: u32, off: i16, rs: u32| (0x2C << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let sdr = |rt: u32, off: i16, rs: u32| (0x2D << 26) | (rs << 21) | (rt << 16) | (off as u16 as u32);
    let dsll32 = |rd: u32, rt: u32, sa: u32| (rt << 16) | (rd << 11) | ((sa & 31) << 6) | 0x3C;
    let or = |rd: u32, rs: u32, rt: u32| (rs << 21) | (rt << 16) | (rd << 11) | 0x25;

    let code = vec![
        // Base 0x804B_D410 (unmapped RDRAM on 4 MiB, valid RDRAM on 8 MiB).
        lui(T0, 0x804C),
        ori(T1, ZERO, 0x2BF0),
        // Build 0x804B_D410 = 0x804B_0000 | 0xD410
        lui(T0, 0x804B),
        ori(T0, T0, 0xD410),
        // Seed T2 = 0x1122_3344_5566_7788
        lui(T2, 0x1122),
        ori(T2, T2, 0x3344),
        dsll32(T2, T2, 0),
        lui(T3, 0x5566),
        ori(T3, T3, 0x7788),
        // Zero-extend T3 via dsll32/dsrl32? Just use T2 high + low via addiu-safe mask:
        // Easier: seed S0..S5 directly with known 32-bit/64-bit patterns.
        lui(S0, 0x89AB),
        ori(S0, S0, 0xCDEF), // 0xFFFF_FFFF_89AB_CDEF
        lui(S1, 0x89AB),
        ori(S1, S1, 0xCDEF),
        or(S2, T2, ZERO),
        ori(S2, S2, 0x5566), // 0x1122_3344_0000_5566
        or(S3, S2, ZERO),
        // Partial stores to unmapped RDRAM drop silently on 4 MiB, write on 8 MiB.
        swl(S0, 0, T0),
        swr(S0, 3, T0),
        sdl(S2, 8, T0),
        sdr(S2, 15, T0),
        // Partial loads at k=1 (LWL/LWR) and k=2/k=5 (LDL/LDR):
        // On 4 MiB memory word is 0:
        //   lwl(S0, 1, T0): high 3 bytes zeroed, low byte 0xEF kept, sign-ext -> 0x0000_0000_0000_00EF
        //   lwr(S1, 1, T0): low 2 bytes zeroed, upper 48 bits kept -> 0xFFFF_FFFF_89AB_0000
        //   ldl(S2, 2, T0): high 6 bytes zeroed, low 2 bytes kept -> 0x0000_0000_0000_5566
        //   ldr(S3, 5, T0): low 6 bytes zeroed, high 2 bytes kept -> 0x1122_0000_0000_0000
        lwl(S0, 1, T0),
        lwr(S1, 1, T0),
        ldl(S2, 10, T0),
        ldr(S3, 13, T0),
        // Upper edge of unmapped RDRAM: 0x83EF_FFFF (still inside < 0x03F0_0000).
        lui(T4, 0x83F0),
        ori(S4, ZERO, 0x1234),
        lwl(S4, -1, T4), // phys 0x03EF_FFFF, k=3 -> keeps low 3 bytes (0x00_1234)
        swr(S4, -1, T4), // dropped silently
        // First byte outside RDRAM (0x03F0_0000, RDRAM regs) must still fault!
        lwl(S4, 0, T4),
    ];
    let rom = image(&code);

    // 4 MiB: unmapped RDRAM partial ops succeed with zero-read / dropped-write semantics.
    let mut m4 = cartridge::load(&rom, 4).unwrap();
    run(&mut m4, code.len() - 1);
    assert_eq!(m4.cpu().gpr[S0 as usize], 0x0000_0000_0000_00EF);
    assert_eq!(m4.cpu().gpr[S1 as usize], 0xFFFF_FFFF_89AB_0000);
    assert_eq!(m4.cpu().gpr[S2 as usize], 0x0000_0000_0000_5566);
    assert_eq!(m4.cpu().gpr[S3 as usize], 0x1122_0000_0000_0000);
    assert_eq!(m4.cpu().gpr[S4 as usize], 0x0000_0000_0000_1234);
    assert!(matches!(
        m4.step(),
        Err(Fault::Unmapped {
            addr: 0xFFFF_FFFF_83F0_0000,
            ..
        })
    ));

    // Also verify fast-path parity on 4 MiB via step_frame vs step_frame_fast.
    let frame_code = vec![
        lui(T0, 0x804B),
        ori(T0, T0, 0xD410),
        lui(S0, 0x89AB),
        ori(S0, S0, 0xCDEF),
        swl(S0, 0, T0),
        swr(S0, 3, T0),
        lwl(S0, 1, T0),
        lwr(S1, 2, T0),
        lui(T5, 0xA440),
        ori(T1, ZERO, 0x0302),
        sw(T1, 0x00, T5),
        ori(T1, ZERO, 0x2000),
        sw(T1, 0x04, T5),
        ori(T1, ZERO, 4),
        sw(T1, 0x08, T5),
        ori(T1, ZERO, 10),
        sw(T1, 0x0C, T5),
        ori(T1, ZERO, 63),
        sw(T1, 0x1C, T5),
        ori(T1, ZERO, 11),
        sw(T1, 0x18, T5),
        beq(ZERO, ZERO, -1),
        NOP,
    ];
    let frame_rom = image(&frame_code);
    let mut ref_m = cartridge::load(&frame_rom, 4).unwrap();
    let mut fast_m = cartridge::load(&frame_rom, 4).unwrap();
    for _ in 0..3 {
        ref_m.step_frame(longcouch_64::Pad::default(), 50_000).unwrap();
        fast_m.step_frame_fast(longcouch_64::Pad::default(), 50_000).unwrap();
        assert_eq!(ref_m.digest(), fast_m.digest());
    }
    assert_eq!(ref_m.cpu().gpr[S0 as usize], 0xEF);
    assert_eq!(ref_m.cpu().gpr[S1 as usize], 0);
}
