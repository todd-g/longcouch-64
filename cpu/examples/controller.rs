//! Native oracle for the browser transfer test. Binary stdout only with --wire.
use longcouch_64::{asm::T8, joypad, pattern, si, Pad};
use std::io::{self, Write};

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next();
    let float = mode.as_deref() == Some("--wire-fp");
    let wire = float || mode.as_deref() == Some("--wire");
    let frames: u32 = args.next().map_or(600, |f| f.parse().unwrap());
    let at = frames / 2;
    let mut guest = if float {
        joypad::float_machine()
    } else {
        joypad::machine()
    };
    let mut saved = vec![0; guest.checkpoint_size()];
    let mut history = Vec::new();
    for f in 0..frames {
        let row = std::array::from_fn(|i| {
            let port = i as u32;
            Pad {
                buttons: (((f * 37 + port * 73) & 0x3f)
                    | if (f / 4 + port) % 3 == 1 { 0x8000 } else { 0 })
                    as u16,
                x: (f * 5 + port * 19) as i8,
                y: (f * 13 + port * 47 + 3) as i8,
            }
        });
        assert!(guest.latch_four(row));
        let selected = row[f as usize % 4].word();
        let product = (f32::from_bits((selected & 0x807f_ffff) | 0x3f80_0000)
            * f32::from_bits(joypad::FACTOR))
        .to_bits();
        if f == at && float {
            assert_ne!(guest.peek(joypad::MARKER), Some(selected));
            for _ in 0..512 {
                guest.step().unwrap();
                if guest.peek(joypad::MARKER) == Some(selected) {
                    break;
                }
            }
            assert_eq!(guest.peek(joypad::MARKER), Some(selected));
            guest.write_checkpoint(&mut saved).unwrap();
            assert_eq!(&saved[516..520], &product.to_be_bytes());
            assert_ne!(guest.peek(joypad::PRODUCT), Some(product));
        } else if f == at {
            // Stop inside the second transfer, with all four words sampled
            // but still absent from the destination in RAM.
            for _ in 0..256 {
                if guest.device_peek(si::STATUS) == Some(1)
                    && guest.device_peek(si::DRAM_ADDR) == Some(0x1140)
                {
                    break;
                }
                guest.step().unwrap();
            }
            for _ in 0..13 {
                guest.step().unwrap();
            }
            guest.write_checkpoint(&mut saved).unwrap();
            assert_eq!(saved[419], 19);
            assert_eq!(saved[423], 2);
            assert_ne!(guest.peek(joypad::reply(0)), Some(row[0].word()));
        }
        guest.step_frame(row[0], pattern::BUDGET).unwrap();
        assert_eq!(guest.peek(joypad::IRQS), Some(2 * (f + 1)));
        assert_eq!(guest.cpu().gpr[T8 as usize], u64::from(22 * (f + 1)));
        for (i, pad) in row.iter().enumerate() {
            assert_eq!(guest.peek(joypad::reply(i)), Some(pad.word()));
        }
        if float {
            assert_eq!(guest.peek(joypad::PRODUCT), Some(product));
        }
        let picture = guest.picture().unwrap();
        assert_eq!(
            picture.rgba,
            pattern::expect_picture(f, row[f as usize % 4])
        );
        history.extend_from_slice(&guest.digest().to_be_bytes());
        history.extend_from_slice(&picture.hash().to_be_bytes());
    }
    if wire {
        let mut out = io::stdout().lock();
        out.write_all(&history).unwrap();
        out.write_all(&saved).unwrap();
    } else {
        println!(
            "{frames} four-port frames, SI interrupts and pixels match model, state {:016x}",
            guest.digest()
        );
    }
}
