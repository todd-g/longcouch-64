// Shared by both Rust runners. Durations exclude the output checks.
use std::{
    io::{BufWriter, Write},
    time::Instant,
};

fn run(mut core: Core) {
    let args: Vec<_> = std::env::args().collect();
    let mut out = BufWriter::new(std::fs::File::create(&args[2]).unwrap());
    let ticks: usize = args[3].parse().unwrap();
    let rollback = args[4] == "rollback";
    let mut ring: [Option<Save>; 5] = Default::default();
    let mut pixels = Vec::with_capacity(38656);
    let mut prediction = None;
    for t in 0..ticks {
        let mut correction = 0;
        let mut save = 0;
        // Predict four wrong turns, then restore and execute the accepted
        // timeline below. Measure catch-up separately from the wrong work.
        if rollback && t.is_multiple_of(12) {
            core.save(&mut ring, t);
            for i in t..t + 4 {
                if i != t {
                    core.save(&mut ring, i);
                }
                core.step(true);
            }
            prediction = Some((t + 3, core.word(0xf94c)));
            let timer = Instant::now();
            core.restore(ring[t % 5].as_ref().unwrap());
            correction = timer.elapsed().as_nanos();
        } else if rollback {
            let timer = Instant::now();
            core.save(&mut ring, t);
            save = timer.elapsed().as_nanos();
        }
        let timer = Instant::now();
        core.step(false);
        let elapsed = timer.elapsed().as_nanos();
        if let Some((check, wrong_x)) = prediction {
            if t == check {
                assert_ne!(
                    wrong_x,
                    core.word(0xf94c),
                    "prediction must change steering"
                );
                prediction = None;
            }
        }
        pixels.clear();
        for address in (0xf900..0xfa00)
            .step_by(4)
            .chain((0x6000..0xf600).step_by(4))
        {
            pixels.extend_from_slice(&core.word(address).to_le_bytes());
        }
        out.write_all(&pixels).unwrap();
        println!("{elapsed} {save} {correction}");
    }
    assert!(prediction.is_none());
    out.flush().unwrap();
}
