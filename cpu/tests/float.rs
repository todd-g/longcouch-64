use longcouch_64::{
    asm::*, Fault, Machine, RestoreError, CHECKPOINT_CAPACITY, FLOAT_CHECKPOINT_SIZE,
};

const START: u32 = 0x8000_0400;
const OUT: u32 = START + 0x108;
fn program(left: u32, right: u32, op: u32) -> Vec<u32> {
    // Literal words exercise the decoder independently of the assembler.
    let mut words = vec![
        0x3c10_8000, // LUI s0,8000
        0xc600_0500, // LWC1 f0,500(s0)
        0xc61f_0504, // LWC1 f31,504(s0)
        0,
        op,
        0xe600_0508, // SWC1 f0,508(s0)
    ];
    words.resize(64, 0);
    words.extend([left, right, 0xfeed_cafe]);
    words
}
fn wire(m: &Machine) -> Vec<u8> {
    let mut b = vec![0; m.checkpoint_size()];
    m.write_checkpoint(&mut b).unwrap();
    b
}
fn run(m: &mut Machine, n: usize) {
    for _ in 0..n {
        m.step().unwrap();
    }
}

#[test]
fn multiply_overwrites_its_source_and_replays_before_every_instruction() {
    assert_eq!(lwc1(31, 0x504, S0), 0xc61f_0504);
    assert_eq!(mul_s(0, 0, 31), 0x461f_0002);
    assert_eq!(swc1(0, 0x508, S0), 0xe600_0508);
    for (a, b, y) in [
        (0x3f800001, 0x3fc00000, 0x3fc00002),
        (0x3f800003, 0x3fc00000, 0x3fc00004),
        (0x80000000, 0x3fc00000, 0x80000000),
        (0xc0000000, 0x3f000000, 0xbf800000),
    ] {
        let image = program(a, b, 0x461f_0002);
        let new = || Machine::new_float(&image, START, START);
        let mut m = new();
        let mut saved = Vec::new();
        for i in 0..6 {
            let bytes = wire(&m);
            assert_eq!(bytes.len(), 66172);
            assert_eq!(bytes.len(), FLOAT_CHECKPOINT_SIZE);
            assert_eq!(bytes.len(), CHECKPOINT_CAPACITY);
            assert_eq!(&bytes[..8], b"OC64\0\0\0\x06");
            if i == 5 {
                assert_eq!(&bytes[500..504], &u32::to_be_bytes(y));
                assert_eq!(&bytes[624..628], &b.to_be_bytes());
                assert_eq!(m.peek(OUT), Some(0xfeedcafe));
            }
            saved.push((m.snapshot(), bytes));
            m.step().unwrap();
        }
        assert_eq!(m.peek(OUT), Some(y));
        assert_eq!(m.cpu().gpr[0], 0);
        for (i, (snapshot, bytes)) in saved.iter().enumerate() {
            let mut copy = new();
            copy.restore_checkpoint(bytes).unwrap();
            assert_eq!(&wire(&copy), bytes);
            run(&mut copy, 6 - i);
            assert_eq!(copy.digest(), m.digest());
            copy.restore(snapshot).unwrap();
            run(&mut copy, 6 - i);
            assert_eq!(wire(&copy), wire(&m));
        }
    }
}

#[test]
fn raw_memory_moves_preserve_payloads_even_when_arithmetic_is_unsupported() {
    for bits in [0x7fa00001, 0xffc00001, 0x7f800000, 0x80000000, 0x80000001] {
        let image = program(bits, 0, 0);
        let mut m = Machine::new_float(&image, START, START);
        run(&mut m, 6);
        assert_eq!(m.peek(OUT), Some(bits));
    }
}

#[test]
fn unsupported_results_and_bad_addresses_leave_destination_and_pc_intact() {
    for (a, b, op) in [
        (1, 0, 0x461f0002),
        (0x7fc00000, 0, 0x461f0002),
        (0x7f7fffff, 0x40000000, 0x461f0002),
        (0x00800000, 0x3f000000, 0x461f0002),
        (0, 0, 0x463f0002),
        (0, 0, 0x461f0000),
        (0, 0, 0xc6000501),
        (0, 0, 0xe6000509),
    ] {
        let image = program(a, b, op);
        let mut m = Machine::new_float(&image, START, START);
        run(&mut m, 4);
        let before = wire(&m);
        if op >> 26 == 17 {
            assert!(matches!(m.step(), Err(Fault::Unimplemented { .. })));
        } else {
            assert!(matches!(m.step(), Err(Fault::Unaligned { .. })));
        }
        assert_eq!(wire(&m), before);
        assert_eq!(m.step(), Err(Fault::Halted));
    }
}

#[test]
fn older_machines_never_silently_enable_the_float_subset() {
    let image = program(0, 0, 0x461f0002);
    let mut old = Machine::new_controller(&image, START, START);
    let mut new = Machine::new_float(&image, START, START);
    let b = wire(&new);
    assert_eq!(old.restore_checkpoint(&b), Err(RestoreError::Format(6)));
    assert_eq!(
        new.restore_checkpoint(&wire(&old)),
        Err(RestoreError::Format(5))
    );
    assert_eq!(wire(&new), b);
    old.step().unwrap();
    assert!(matches!(old.step(), Err(Fault::Unimplemented { .. })));
}
