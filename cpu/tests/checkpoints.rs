use longcouch_64::asm::*;
use longcouch_64::program::{self, BUDGET};
use longcouch_64::{ffi, Fault, Machine, Pad, RestoreError, CHECKPOINT_SIZE};

fn encode(m: &Machine) -> Vec<u8> {
    let mut bytes = vec![0; CHECKPOINT_SIZE];
    m.write_checkpoint(&mut bytes).unwrap();
    bytes
}

// Recompute the wire checksum independently, so tests can forge a correctly
// checksummed but invalid state and reach the decoder's semantic checks.
fn seal(bytes: &mut [u8]) {
    let (body, trailer) = bytes.split_at_mut(CHECKPOINT_SIZE - 8);
    let mut hash = 14695981039346656037u64;
    for &byte in body.iter() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(1099511628211);
    }
    trailer.copy_from_slice(&hash.to_be_bytes());
}

#[test]
fn version_two_wire_layout_and_every_instruction_boundary() {
    let mut source = program::machine();
    let mut target = program::machine();
    let pad = Pad {
        buttons: Pad::A,
        x: -3,
        y: 5,
    };
    source.step_frame(pad, BUDGET).unwrap();
    let bytes = encode(&source);
    assert_eq!(bytes.len(), 65860);
    assert_eq!(&bytes[..8], b"OC64\x00\x00\x00\x02");
    assert_eq!(&bytes[8..16], &source.program_id().to_be_bytes());
    assert_eq!(&bytes[32..40], &28u64.to_be_bytes());
    assert_eq!(&bytes[296..312], &[0; 16]); // HI, LO: the demo never multiplies
    assert_eq!(&bytes[312..316], &[0x80, 0, 0xfd, 5]);
    assert_eq!(&bytes[316 + 0x1000..320 + 0x1000], &[0, 0, 0, 1]);

    // Includes J, BEQ, JAL and JR delay slots in the diagnostic's next frame.
    for i in 0..27 {
        let bytes = encode(&source);
        target.restore_checkpoint(&bytes).unwrap();
        assert_eq!(target.snapshot(), source.snapshot(), "boundary {i}");
        assert_eq!(bytes, encode(&target));
        source.step().unwrap();
        target.step().unwrap();
        assert_eq!(target.digest(), source.digest(), "after {i}");
    }
}

#[test]
fn damaged_checkpoint_never_changes_state_or_clears_a_fault() {
    let source = program::machine();
    let bytes = encode(&source);
    let mut m = program::machine();
    let fault = m.step_frame(Pad::default(), 4).unwrap_err();
    let before = m.snapshot();
    let mut reject = |input: &[u8], error| {
        assert_eq!(m.restore_checkpoint(input), Err(error));
        assert_eq!(m.snapshot(), before);
        assert_eq!(m.fault(), Some(fault));
    };
    for len in [0, 4, 8, 300, bytes.len() - 1] {
        reject(&bytes[..len], RestoreError::Size(len));
    }
    let mut long = bytes.clone();
    long.push(1);
    reject(&long, RestoreError::Size(long.len()));
    for offset in [
        0,
        7,
        8,
        23,
        31,
        39,
        50,
        298,
        305,
        314,
        316,
        3900,
        bytes.len() - 1,
    ] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1;
        reject(
            &bad,
            match offset {
                0 => RestoreError::Magic,
                7 => RestoreError::Format(3),
                _ => RestoreError::Checksum,
            },
        );
    }
    let other = Machine::new(&[NOP], program::LOAD);
    reject(&encode(&other), RestoreError::Program(other.program_id()));
    let mut bad = bytes.clone();
    bad[47] = 1;
    seal(&mut bad);
    reject(&bad, RestoreError::ZeroRegister);
    m.restore_checkpoint(&bytes).unwrap();
    assert_eq!(m.fault(), None);
    assert_eq!(m.digest(), source.digest());
}

#[test]
fn resume_preserves_a_pending_invalid_jump_until_after_the_slot() {
    let code = [jr(ZERO), addiu(T0, ZERO, -1)];
    let mut m = Machine::new(&code, program::LOAD);
    m.step().unwrap();
    let mut resumed = Machine::new(&code, program::LOAD);
    resumed.restore_checkpoint(&encode(&m)).unwrap();
    resumed.step().unwrap();
    assert_eq!(resumed.cpu().gpr[T0 as usize], u64::MAX);
    assert_eq!(resumed.step(), Err(Fault::Unmapped { pc: 0, addr: 0 }));
}

#[test]
fn counter_rollover_does_not_break_budget_accounting() {
    let mut m = program::machine();
    let mut bytes = encode(&m);
    bytes[32..40].copy_from_slice(&(u64::MAX - 1).to_be_bytes());
    seal(&mut bytes);
    m.restore_checkpoint(&bytes).unwrap();
    assert_eq!(
        m.step_frame(Pad::default(), 3),
        Err(Fault::Budget { steps: 3 })
    );
    assert_eq!(m.cpu().steps, 1);
}

#[test]
fn abi_transfer_survives_destruction_of_the_source() {
    unsafe {
        let m = ffi::oc_new_demo();
        assert!(ffi::oc_step_frame(m, 0x80001234, 1000) > 0);
        assert_eq!(ffi::oc_step(m), 0);
        let d = ffi::oc_digest(m);
        let buf = ffi::oc_checkpoint_alloc();
        let n = ffi::oc_checkpoint_size();
        assert_eq!(ffi::oc_write_checkpoint(m, buf), 0);
        ffi::oc_free(m);
        let b = ffi::oc_new_demo();
        assert_ne!(ffi::oc_restore_checkpoint(b, buf, n - 1), 0);
        assert_ne!(ffi::oc_restore_checkpoint(b, std::ptr::null(), n), 0);
        assert_eq!(ffi::oc_restore_checkpoint(b, buf, n), 0);
        ffi::oc_checkpoint_free(buf);
        assert_eq!(ffi::oc_digest(b), d);
        ffi::oc_free(b);
    }
}
