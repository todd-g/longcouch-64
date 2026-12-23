//! Run a static MIPS executable on the native CPU. Each input is a big-endian
//! pad word on stdin, or four per field with --four. Emit one state and scanout digest per input.
use longcouch_64::{elf, Pad};
use std::io::{self, Read};

fn main() {
    let file = std::env::args().nth(1).expect("program.elf");
    let four = std::env::args().nth(2).as_deref() == Some("--four");
    let stride = if four { 16 } else { 4 };
    let mut machine = elf::load(&std::fs::read(file).unwrap()).unwrap();
    let mut trace = Vec::new();
    io::stdin().read_to_end(&mut trace).unwrap();
    assert!(
        !trace.is_empty() && trace.len() % stride == 0,
        "expected complete pad words"
    );
    for (index, bytes) in trace.chunks_exact(stride).enumerate() {
        let decode = |bytes: &[u8]| Pad {
            buttons: u16::from_be_bytes([bytes[0], bytes[1]]),
            x: bytes[2] as i8,
            y: bytes[3] as i8,
        };
        let pad = decode(bytes);
        if four {
            assert!(machine.latch_four(std::array::from_fn(|i| decode(&bytes[i * 4..]))));
        }
        machine
            .step_frame(pad, 400_000)
            .unwrap_or_else(|err| panic!("field {index} {err:x?} at {:x}", machine.cpu().pc));
        println!(
            "{:x}/{:x}",
            machine.digest(),
            machine.picture().expect("scanout").hash()
        );
    }
}
