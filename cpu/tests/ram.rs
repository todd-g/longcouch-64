use longcouch_64::{
    asm::*, elf, ffi::*, si, Fault, Machine, Pad, RestoreError, CHECKPOINT_CAPACITY, RAM_SIZE,
};

const BASE: u32 = 0x8000_0000;

// One static executable segment. Keep even high-address test images small.
fn image(entry: u32, words: &[u32]) -> Vec<u8> {
    let len = words.len() as u32 * 4;
    let mut bytes = vec![0; 84];
    bytes[..7].copy_from_slice(b"\x7fELF\x01\x02\x01");
    for (at, value) in [
        (16, 0x0002_0008),
        (20, 1),
        (24, entry),
        (28, 52),
        (40, 0x0034_0020),
        (44, 1 << 16),
        (52, 1),
        (56, 84),
        (60, entry),
        (68, len),
        (72, len),
        (76, 5),
    ] {
        bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }
    for w in words {
        bytes.extend(w.to_be_bytes());
    }
    bytes
}

fn run(m: &mut Machine, count: usize) {
    for _ in 0..count {
        m.step().unwrap();
    }
}

#[test]
fn default_image_identity_and_legacy_capacity_are_unchanged() {
    let code = [ori(T0, ZERO, 1), NOP];
    let original = elf::load(&image(BASE, &code)).unwrap();
    let mut words = vec![0; RAM_SIZE / 4];
    words[..code.len()].copy_from_slice(&code);
    let reference = Machine::new_float(&words, BASE, BASE);
    assert_eq!(original.snapshot(), reference.snapshot());
    assert_eq!(original.format(), 6);
    assert_eq!(original.ram_bytes(), 65536);
    assert_eq!(oc_checkpoint_capacity(), 65536 + 636);
    assert_eq!(original.checkpoint_size(), oc_checkpoint_capacity());
}

#[test]
fn fetch_store_merge_and_alias_at_top_of_each_bank() {
    for mib in [4, 8] {
        let end = BASE + (mib << 20);
        let code = [
            lui(S0, ((end | 0x2000_0000) >> 16) as u16), // KSEG1 alias
            ori(T0, ZERO, 0x1234),
            sd(T0, -8, S0),
            ld(T1, -8, S0),
            38 << 26 | S0 << 21 | T2 << 16 | 0xffff, // LWR T2,-1(S0)
            sw(T0, 0, S0),
        ];
        let bytes = image(end - 64, &code);
        assert!(elf::load(&bytes).is_err());
        if mib == 8 {
            assert!(elf::load_ram(&bytes, 4).is_err());
        }
        let mut m = elf::load_ram(&bytes, mib).unwrap();
        assert_eq!(m.ram_bytes(), (mib << 20) as usize);
        assert_eq!(m.peek64(end - 8), Some(0));
        assert_eq!(m.peek(end), None);
        run(&mut m, 5);
        assert_eq!(m.cpu().gpr[T1 as usize], 0x1234);
        assert_eq!(m.cpu().gpr[T2 as usize], 0x1234);
        assert_eq!(m.peek64(end - 8), Some(0x1234));
        assert!(matches!(m.step(), Err(Fault::Unmapped { .. })));
        assert_eq!(m.peek(BASE), Some(0));
        assert!(elf::load_ram(&image(end - 4, &[NOP, NOP]), mib).is_err());
    }
}

#[test]
fn high_in_flight_dma_round_trips_and_rejects_a_forged_address() {
    let end = BASE + (8 << 20);
    let mut code = vec![
        lui(S0, 0xa480),
        lui(S1, 0x1fc0),
        ori(S1, S1, 0x07c0),
        lui(T0, 0x007f),
        ori(T0, T0, 0xffc0),
        sw(T0, 0, S0),
        sw(S1, 16, S0),
    ];
    code.extend([NOP; 32]);
    code.push(sw(S1, 4, S0));
    code.extend([NOP; 32]);
    code.extend([addiu(T0, T0, 8), sw(T0, 0, S0)]);
    code.resize(128 - 16, NOP);
    for _ in 0..4 {
        code.extend([0xff01_0401, 0]);
    }
    code.extend([0xfe00_0000, 0, 0, 0, 0, 0, 0, 1]);
    let mut m = elf::load_ram(&image(end - 512, &code), 8).unwrap();
    let pads = std::array::from_fn(|i| Pad {
        buttons: i as u16 + 1,
        x: -2,
        y: 7,
    });
    assert!(m.latch_four(pads));
    run(&mut m, 40);
    assert_eq!(m.device_peek(si::DRAM_ADDR), Some(0x007f_ffc0));
    assert_eq!(
        m.device_peek(si::STATUS),
        Some(si::DMA_BUSY | si::INTERRUPT)
    );
    let mut bytes = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut bytes).unwrap();
    assert_eq!(&bytes[..8], b"OC64\0\0\0\x07");
    assert_eq!(bytes.len(), (8 << 20) + 636);
    run(&mut m, 32);
    let expected = m.digest();
    m.restore_checkpoint(&bytes).unwrap();
    assert_eq!(m.peek(end - 4), Some(1));
    run(&mut m, 32);
    for (i, pad) in pads.iter().enumerate() {
        assert_eq!(m.peek(end - 60 + 8 * i as u32), Some(pad.word()));
    }
    assert_eq!(m.peek(end - 4), Some(0));
    assert_eq!(m.digest(), expected);

    // Move the packet eight bytes beyond the last legal start, both via
    // guest MMIO and via a correctly checksummed in-flight checkpoint.
    m.step().unwrap();
    let fault = m.step().unwrap_err();
    assert!(matches!(fault, Fault::Unmapped { .. }));
    let before = m.digest();
    let checksum = bytes.len() - 8;
    let (body, trailer) = bytes.split_at_mut(checksum);
    body[412..416].copy_from_slice(&0x007f_ffc8u32.to_be_bytes());
    let hash = body.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100_0000_01b3)
    });
    trailer.copy_from_slice(&hash.to_be_bytes());
    assert_eq!(m.restore_checkpoint(&bytes), Err(RestoreError::Cop0));
    assert_eq!(m.digest(), before);
    assert_eq!(m.fault(), Some(fault));
}

#[test]
fn wrong_size_and_corrupt_images_never_change_the_target() {
    let bytes = image(BASE, &[NOP]);
    let mut small = elf::load_ram(&bytes, 4).unwrap();
    let large = elf::load_ram(&bytes, 8).unwrap();
    let mut snapshot = large.snapshot();
    snapshot.program = small.program_id();
    let before = small.digest();
    assert_eq!(small.restore(&snapshot), Err(RestoreError::Size(8 << 20)));
    let mut wire = vec![0; large.checkpoint_size()];
    large.write_checkpoint(&mut wire).unwrap();
    assert_eq!(
        small.restore_checkpoint(&wire),
        Err(RestoreError::Size(wire.len()))
    );
    wire.truncate(small.checkpoint_size());
    small.write_checkpoint(&mut wire).unwrap();
    let last_byte = wire.len() - 9;
    wire[last_byte] ^= 1;
    assert_eq!(small.restore_checkpoint(&wire), Err(RestoreError::Checksum));
    assert_eq!(small.digest(), before);
}

#[test]
fn ffi_legacy_buffer_rejects_large_transfers_and_sized_buffer_round_trips() {
    let bytes = image(BASE, &[ori(T0, ZERO, 7), NOP]);
    unsafe {
        for mib in [0, 1, 7, u32::MAX] {
            assert!(oc_load_elf_ram(bytes.as_ptr(), bytes.len(), mib).is_null());
        }
        let m = oc_load_elf_ram(bytes.as_ptr(), bytes.len(), 4);
        assert!(!m.is_null());
        assert_eq!(oc_ram_bytes(m), 4 << 20);
        let n = oc_machine_checkpoint_size(m);
        let old = oc_checkpoint_alloc();
        assert_eq!(oc_write_checkpoint(m, old), 1);
        assert_eq!(oc_restore_checkpoint(m, old, n), 1);
        assert_eq!(oc_write_checkpoint_sized(m, old, CHECKPOINT_CAPACITY), 1);
        assert_eq!(oc_restore_checkpoint_sized(m, old, CHECKPOINT_CAPACITY), 1);
        assert!(std::slice::from_raw_parts(old, CHECKPOINT_CAPACITY)
            .iter()
            .all(|&b| b == 0));
        oc_checkpoint_free(old);

        assert!(oc_checkpoint_alloc_sized(usize::MAX).is_null());
        let buf = oc_checkpoint_alloc_sized(n);
        assert!(!buf.is_null());
        let initial = oc_snapshot(m);
        let before = oc_digest(m);
        assert_eq!(oc_step(m), 0);
        let after = oc_digest(m);
        assert_ne!(before, after);
        assert_eq!(oc_write_checkpoint_sized(m, buf, n), 0);
        assert_eq!(oc_restore(m, initial), 0);
        oc_snapshot_free(initial);
        assert_eq!(oc_digest(m), before);
        assert_eq!(oc_restore_checkpoint_sized(m, buf, n), 0);
        assert_eq!(oc_digest(m), after);
        oc_checkpoint_free_sized(buf, n);
        oc_free(m);
    }
}
