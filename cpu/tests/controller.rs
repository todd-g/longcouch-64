use longcouch_64::{
    asm::*, joypad, pattern, si, vi, Fault, Machine, Pad, RestoreError, CHECKPOINT_CAPACITY,
    CONTROLLER_CHECKPOINT_SIZE, VIDEO_CHECKPOINT_SIZE,
};

fn bytes(m: &Machine) -> Vec<u8> {
    let mut buf = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut buf).unwrap();
    buf
}

fn pads(frame: u32) -> [Pad; 4] {
    std::array::from_fn(|i| Pad {
        buttons: (0x8001u16.rotate_right(i as u32)) ^ (frame as u16 * 37),
        x: (frame * 7 + i as u32 * 19) as i8,
        y: (frame * 13 + 3 + i as u32 * 47) as i8,
    })
}

#[test]
fn four_independent_replies_drive_the_original_scanout() {
    let mut guest = joypad::machine();
    let mut direct = pattern::machine();
    assert_eq!(guest.peek(0xbff0_0000), None);
    assert!(!direct.latch_four(pads(0)));
    let mut hash = 0u32;
    for f in 0..120u32 {
        let row = pads(f);
        assert!(guest.latch_four(row));
        let steps = guest.step_frame(row[0], 40000).unwrap();
        if f > 0 {
            assert_eq!(steps, 16640);
        }
        let seen = row[f as usize % 4];
        direct.step_frame(seen, 40000).unwrap();
        for (port, pad) in row.into_iter().enumerate() {
            assert_eq!(guest.peek(0x8000_1144 + port as u32 * 8), Some(pad.word()));
        }
        hash = hash.wrapping_mul(33) ^ seen.word();
        assert_eq!(guest.peek(pattern::PAD_HASH), Some(hash));
        assert_eq!(guest.peek(pattern::PAD_SEEN), Some(seen.word()));
        assert_eq!(guest.cpu().gpr[T8 as usize], u64::from((f + 1) * 22));
        assert_eq!(guest.peek(joypad::IRQS), Some((f + 1) * 2));
        assert_eq!(guest.device_peek(si::STATUS), Some(0));
        assert_eq!(guest.device_peek(vi::MI_INTERRUPT), Some(8));
        let rgba = guest.picture().unwrap().rgba;
        assert_eq!(rgba, pattern::expect_picture(f, seen));
        assert_eq!(rgba, direct.picture().unwrap().rgba);
    }
}

// An independent tiny bus program with a prebuilt packet at 0x800.
// No VI clock and no enabled CPU interrupts. It unmasks both MI sources.
const ENTRY: u32 = 0x8000_0400;
fn setup(tail: &[u32]) -> Machine {
    let mut code = vec![
        lui(S0, 0xa480),
        lui(S1, 0x1fc0),
        ori(S1, S1, 0x07c0),
        lui(S2, 0xa430),
        ori(T0, ZERO, 0x88),
        sw(T0, 12, S2),
        ori(T0, ZERO, 0x800),
        sw(T0, 0, S0),
    ];
    code.extend_from_slice(tail);
    code.resize(256, 0);
    for _ in 0..4 {
        code.extend([0xff010401, 0x12345678]);
    }
    code.extend([0xfe000000, 0, 0, 0, 0, 0, 0, 1]);
    let mut m = Machine::new_controller(&code, ENTRY, ENTRY);
    run(&mut m, 8);
    m
}
fn run(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

#[test]
fn dma_is_atomic_at_step_32_and_captures_pads_on_issue() {
    let mut tail = vec![sw(S1, 16, S0)];
    tail.extend([NOP; 32]);
    tail.extend([
        sw(ZERO, 24, S0),
        ori(T0, ZERO, 0xffc0),
        sw(T0, 0, S0),
        sw(S1, 4, S0),
    ]);
    tail.extend([NOP; 32]);
    tail.push(sw(ZERO, 24, S0));
    let mut m = setup(&tail);
    m.step().unwrap();
    assert_eq!(m.device_peek(si::STATUS), Some(1));
    run(&mut m, 31);
    assert_eq!(m.device_peek(si::STATUS), Some(1));
    assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(0));
    m.step().unwrap();
    assert_eq!(m.device_peek(si::STATUS), Some(0x1000));
    assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(2));
    assert_eq!(m.cop0().unwrap().cause & 0x400, 0x400);
    m.step().unwrap();
    assert_eq!(m.cop0().unwrap().cause & 0x400, 0);
    m.latch_four(pads(0));
    run(&mut m, 3);
    m.latch_four(pads(1));
    run(&mut m, 31);
    assert_eq!(m.peek(0x8000_ffc4), Some(0));
    assert_eq!(m.device_peek(si::STATUS), Some(1));
    m.step().unwrap();
    assert_eq!(m.device_peek(si::STATUS), Some(0x1000));
    for (port, pad) in pads(0).into_iter().enumerate() {
        assert_eq!(m.peek(0x8000_ffc4 + port as u32 * 8), Some(pad.word()));
    }
    assert_eq!(m.peek(0x8000_fffc), Some(0));
    assert_eq!(m.peek(0x8000_083c), Some(1));
    m.step().unwrap();
    assert_eq!(m.device_peek(si::STATUS), Some(0));
}

#[test]
fn unsupported_transfers_and_latch_reads_fail_before_retirement() {
    for code in [
        vec![sw(S1, 4, S0)],                  // no request
        vec![sw(ZERO, 16, S0)],               // wrong PIF base
        vec![sw(S1, 16, S0), sw(S1, 16, S0)], // busy
        vec![sw(S1, 16, S0), sw(ZERO, 0, S0)],
        vec![ori(T0, ZERO, 4), sw(T0, 0, S0)],
        vec![ori(T0, ZERO, 0xffc8), sw(T0, 0, S0)],
        vec![sw(ZERO, 0, S0), sw(S1, 16, S0)], // malformed request
        vec![sh(T0, 0, S0)],
        vec![lui(T0, 0xbff0), lw(T1, 0, T0)],
    ] {
        let mut m = setup(&code);
        run(&mut m, code.len() - 1);
        let before = m.digest();
        assert!(matches!(m.step(), Err(Fault::Unmapped { .. })));
        assert_eq!(m.digest(), before);
        assert!(!m.latch_four(pads(1)));
        assert_eq!(m.step(), Err(Fault::Halted));
    }
}

#[test]
fn checkpoint_at_every_step_of_both_transfers_and_handlers() {
    let mut m = joypad::machine();
    let row = pads(1);
    m.latch_four(row);
    let mut saved = Vec::new();
    let mut busy = 0;
    let mut entries = 0;
    for _ in 0..256 {
        if m.device_peek(si::STATUS) == Some(1) {
            busy += 1;
        }
        if m.cpu().pc as u32 == 0x8000_0180 {
            assert_ne!(m.cop0().unwrap().cause & (1 << 31), 0);
            entries += 1;
        }
        saved.push(bytes(&m));
        if m.peek(joypad::IRQS) == Some(2) {
            break;
        }
        m.step().unwrap();
    }
    assert_eq!((busy, entries), (64, 2));
    m.step_frame(row[0], 40000).unwrap();
    let expected = m.digest();
    let mut copy = joypad::machine();
    for checkpoint in saved {
        copy.restore_checkpoint(&checkpoint).unwrap();
        assert_eq!(bytes(&copy), checkpoint);
        assert!(copy.picture().is_none());
        copy.step_frame(row[0], 40000).unwrap();
        assert_eq!(copy.digest(), expected);
    }
}

#[test]
fn wire_rejects_impossible_dma_even_with_a_valid_checksum() {
    let mut m = joypad::machine();
    m.latch_four(pads(1));
    for _ in 0..200 {
        if m.device_peek(si::STATUS) == Some(1) {
            break;
        }
        m.step().unwrap();
    }
    let before = bytes(&m);
    assert_eq!(before.len(), VIDEO_CHECKPOINT_SIZE + 88);
    assert_eq!(before.len(), CONTROLLER_CHECKPOINT_SIZE);
    assert!(before.len() <= CHECKPOINT_CAPACITY);
    assert_eq!(&before[..8], b"OC64\0\0\0\x05");
    assert_eq!(before[419], 32);
    for (at, word) in [
        (412, 1u32),
        (412, 0xffc8),
        (416, 33),
        (416, 0),
        (420, 0),
        (420, 2),
        (420, 3),
        (436, 0),
        (436 + 32, 0),
        (436 + 60, 0),
    ] {
        let mut bad = before.clone();
        bad[at..at + 4].copy_from_slice(&word.to_be_bytes());
        assert_forgery_rejected(&mut m, bad, &before);
    }
    let mut other = pattern::machine();
    assert_eq!(
        m.restore_checkpoint(&bytes(&other)),
        Err(RestoreError::Format(4))
    );
    assert_eq!(
        other.restore_checkpoint(&before),
        Err(RestoreError::Format(5))
    );
}

#[test]
fn no_completion_before_first_request() {
    let mut m = joypad::machine();
    let before = bytes(&m);
    let mut bad = before.clone();
    bad[411] = 2; // SI asserted with no request ever submitted, MI masked
    assert_forgery_rejected(&mut m, bad, &before);
}

fn assert_forgery_rejected(m: &mut Machine, mut bad: Vec<u8>, before: &[u8]) {
    let end = bad.len() - 8;
    let hash = bad[..end].iter().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ *b as u64).wrapping_mul(0x100000001b3)
    });
    bad[end..].copy_from_slice(&hash.to_be_bytes());
    assert_eq!(m.restore_checkpoint(&bad), Err(RestoreError::Cop0));
    assert_eq!(bytes(m), before);
}

#[test]
fn simultaneous_video_and_controller_irqs_survive_each_others_ack() {
    let ack_si = sw(ZERO, 24, S0);
    let ack_vi = sw(ZERO, 16, S3);
    for (first, last, pending) in [(ack_si, ack_vi, 8), (ack_vi, ack_si, 2)] {
        // One line in 34 instructions. V_SYNC starts it, then the SI
        // request and 32 more steps make both devices finish together.
        let mut tail = vec![
            lui(S3, 0xa440),
            ori(T0, ZERO, 2),
            sw(T0, 12, S3),
            ori(T0, ZERO, 33),
            sw(T0, 28, S3),
            ori(T0, ZERO, 127),
            sw(T0, 24, S3),
            sw(S1, 16, S0),
        ];
        tail.extend([NOP; 32]);
        tail.extend([first, last]);
        let mut m = setup(&tail);
        run(&mut m, 39);
        assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(0));
        m.step().unwrap();
        assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(10));
        assert_eq!(m.cop0().unwrap().cause & 0x400, 0x400);
        let mut resumed = setup(&tail);
        resumed.restore_checkpoint(&bytes(&m)).unwrap();
        for machine in [&mut m, &mut resumed] {
            machine.step().unwrap();
            assert_eq!(machine.device_peek(vi::MI_INTERRUPT), Some(pending));
            assert_eq!(machine.cop0().unwrap().cause & 0x400, 0x400);
            machine.step().unwrap();
            assert_eq!(machine.device_peek(vi::MI_INTERRUPT), Some(0));
            assert_eq!(machine.cop0().unwrap().cause & 0x400, 0);
        }
        assert_eq!(bytes(&m), bytes(&resumed));
    }
}

#[test]
fn masked_completion_is_remembered_until_acknowledged() {
    let mut tail = vec![ori(T0, ZERO, 4), sw(T0, 12, S2), sw(S1, 16, S0)];
    tail.extend([NOP; 32]);
    tail.extend([ori(T0, ZERO, 8), sw(T0, 12, S2), sw(ZERO, 24, S0)]);
    let mut m = setup(&tail);
    run(&mut m, 35);
    assert_eq!(m.device_peek(vi::MI_INTERRUPT), Some(2));
    assert_eq!(m.cop0().unwrap().cause & 0x400, 0);
    run(&mut m, 2);
    assert_eq!(m.cop0().unwrap().cause & 0x400, 0x400);
    m.step().unwrap();
    assert_eq!(m.cop0().unwrap().cause & 0x400, 0);
}
