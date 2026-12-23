//! `cargo run -- [frames]`: run the synthetic program, rewind to the middle,
//! replay the same inputs and then changed inputs, and print the digests.

use longcouch_64::cop0::{BD, EXC_CODE, EXL, IP_TIMER};
use longcouch_64::program::{self, BUDGET};
use longcouch_64::{arith, pattern, timer, Machine, Pad, CHECKPOINT_SIZE};

fn main() {
    let frames: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(120)
        .max(2);
    let mut pads = program::script(frames);
    let mid = frames / 2;
    let mut m = program::machine();
    let mut snap = None;
    for (f, &p) in pads.iter().enumerate() {
        if f == mid {
            snap = Some(m.snapshot());
        }
        m.step_frame(p, BUDGET).expect("frame");
    }
    let (first, snap) = (m.digest(), snap.unwrap());
    let steps = m.cpu().steps;
    let ok = program::observed(&m) == program::expect(&pads);

    m.restore(&snap).unwrap();
    // The frame ended at the store just before a J. Stop after that jump,
    // with its delay slot and destination both still pending.
    m.step().unwrap();
    let mut checkpoint = vec![0; CHECKPOINT_SIZE];
    m.write_checkpoint(&mut checkpoint).unwrap();
    let checksum = u64::from_be_bytes(checkpoint[CHECKPOINT_SIZE - 8..].try_into().unwrap());
    println!("slot checksum  {checksum:016x}");
    let mut m = program::machine();
    m.restore_checkpoint(&checkpoint).unwrap();
    pads[mid..].iter().for_each(|&p| {
        m.step_frame(p, BUDGET).unwrap();
    });
    let replay = m.digest();

    m.restore_checkpoint(&checkpoint).unwrap();
    pads[mid].buttons ^= Pad::A;
    for &p in &pads[mid..] {
        m.step_frame(p, BUDGET).unwrap();
    }
    assert_eq!(program::observed(&m), program::expect(&pads));
    let changed = m.digest();

    println!("frames {frames}, rewind at {mid}, {} instructions", steps);
    println!("expected RAM   {}", if ok { "match" } else { "MISMATCH" });
    println!("run digest     {first:016x}");
    println!(
        "replay digest  {replay:016x} ({})",
        if replay == first {
            "identical"
        } else {
            "DIFFERENT"
        }
    );
    println!(
        "changed input  {changed:016x} ({})",
        if changed != first { "diverged" } else { "SAME" }
    );
    let arith_ok = run_arith(&program::script(frames));
    let timer_ok = run_timer(&program::script(frames));
    let video_ok = run_video(&program::script(frames));
    if !ok || replay != first || changed == first || !arith_ok || !timer_ok || !video_ok {
        std::process::exit(1);
    }
}

/// The multiply/divide diagnostic on the same script: check it against the
/// reference model, then resume from a checkpoint taken between a DMULT and
/// the MFLO that reads it, in a fresh machine.
fn run_arith(pads: &[Pad]) -> bool {
    let mid = pads.len() / 2;
    let mut m = arith::machine();
    for &p in &pads[..mid] {
        m.step_frame(p, arith::BUDGET).expect("arith frame");
    }
    // Run into the middle of frame `mid` with its pad latched, up to the DMULT.
    let partial = arith_mid_frame(&mut m, pads[mid]);
    let mut checkpoint = vec![0; CHECKPOINT_SIZE];
    m.write_checkpoint(&mut checkpoint).unwrap();
    let checksum = u64::from_be_bytes(checkpoint[CHECKPOINT_SIZE - 8..].try_into().unwrap());
    println!("arith checksum {checksum:016x} ({partial} steps into frame {mid})");
    for (i, &p) in pads[mid..].iter().enumerate() {
        let n = if i == 0 {
            m.step_frame(p, arith::BUDGET).unwrap() + partial
        } else {
            m.step_frame(p, arith::BUDGET).unwrap()
        };
        assert_eq!(n, arith::frame_steps(mid + i, p), "arith frame {}", mid + i);
    }
    let run = m.digest();
    let model = arith::observed(&m) == arith::expect(pads);
    let mut resumed = arith::machine();
    resumed.restore_checkpoint(&checkpoint).unwrap();
    for &p in &pads[mid..] {
        resumed.step_frame(p, arith::BUDGET).unwrap();
    }
    let same = resumed.digest() == run;
    println!("arith digest   {run:016x}");
    println!(
        "arith model    {}",
        if model { "match" } else { "MISMATCH" }
    );
    println!(
        "arith resume   {} (checkpoint after DMULT, before MFLO)",
        if same { "identical" } else { "DIFFERENT" }
    );
    model && same
}

/// Latch `pad` and step until the next instruction is the MFLO after DMULT,
/// so HI/LO hold a product no register has read yet. Returns steps taken.
fn arith_mid_frame(m: &mut Machine, pad: Pad) -> u64 {
    m.latch(pad);
    let dmult = longcouch_64::asm::dmult(longcouch_64::asm::T1, longcouch_64::asm::A2);
    let mut n = 0;
    loop {
        let at = m.cpu().pc as u32;
        let word = m.peek(at).unwrap();
        m.step().unwrap();
        n += 1;
        if word == dmult {
            return n;
        }
    }
}

/// The system-control diagnostic: check the interrupt-independent model, then
/// checkpoint inside a timer handler entered from a BNE delay slot, resume it
/// in a fresh machine, rewind and replay, and change one input.
fn run_timer(pads: &[Pad]) -> bool {
    let mid = pads.len() / 2;
    let mut m = timer::machine();
    let mut history = Vec::with_capacity(pads.len());
    let mut rewind = None;
    let mut checkpoint = vec![0; m.checkpoint_size()];
    let mut taken = None;
    for (f, &p) in pads.iter().enumerate() {
        if f == mid {
            rewind = Some(m.snapshot());
        }
        if f >= mid && taken.is_none() {
            if let Some(n) = timer_mid_interrupt(&mut m, p) {
                m.write_checkpoint(&mut checkpoint).unwrap();
                taken = Some((f, n));
            }
        }
        m.step_frame(p, timer::BUDGET).expect("timer frame");
        history.push(m.digest());
    }
    let (at, n) = taken.expect("a timer interrupt in a BNE delay slot");
    let run = m.digest();
    let model = timer::observed(&m) == timer::expect(pads);
    let checksum = u64::from_be_bytes(checkpoint[checkpoint.len() - 8..].try_into().unwrap());
    println!("timer checksum {checksum:016x} ({n} steps into frame {at})");

    let mut resumed = timer::machine();
    resumed.restore_checkpoint(&checkpoint).unwrap();
    for &p in &pads[at..] {
        resumed.step_frame(p, timer::BUDGET).unwrap();
    }
    let same = resumed.digest() == run;

    m.restore(rewind.as_ref().unwrap()).unwrap();
    let replay = pads[mid..].iter().enumerate().all(|(i, &p)| {
        m.step_frame(p, timer::BUDGET).unwrap();
        m.digest() == history[mid + i]
    });
    m.restore(rewind.as_ref().unwrap()).unwrap();
    let mut changed = pads.to_vec();
    changed[mid].buttons ^= Pad::A;
    for &p in &changed[mid..] {
        m.step_frame(p, timer::BUDGET).unwrap();
    }
    let diverged = m.digest() != run && timer::observed(&m) == timer::expect(&changed);
    let (ticks, slot_ticks, _) = timer::timing(&resumed);
    println!("timer digest   {run:016x}");
    println!("timer ticks    {ticks} ({slot_ticks} in delay slots)");
    println!(
        "timer model    {}",
        if model { "match" } else { "MISMATCH" }
    );
    println!(
        "timer resume   {} (checkpoint inside the handler, IP7 pending)",
        if same { "identical" } else { "DIFFERENT" }
    );
    println!(
        "timer replay   {}",
        if replay { "identical" } else { "DIFFERENT" }
    );
    println!(
        "timer changed  {}",
        if diverged { "diverged" } else { "SAME" }
    );
    model && same && replay && diverged
}

/// Latch `pad` and single-step until a timer interrupt has been entered from
/// the busy loop's BNE delay slot, then four handler instructions further, with
/// IP7 still pending. Returns the number of `step` calls, or rewinds and
/// returns `None` if the frame reaches its frame-done store first.
fn timer_mid_interrupt(m: &mut Machine, pad: Pad) -> Option<u64> {
    let start = m.snapshot();
    let frame_done =
        longcouch_64::asm::sw(longcouch_64::asm::ZERO, 4, longcouch_64::asm::S1);
    m.latch(pad);
    let mut n = 0;
    let mut since_entry = None;
    loop {
        let c = m.cop0().unwrap().clone();
        let in_handler = c.status & EXL != 0 && c.cause & (BD | EXC_CODE) == BD;
        let from_bne = m.peek(c.epc as u32).is_some_and(|w| w >> 26 == 5);
        match since_entry {
            Some(4) => return Some(n),
            Some(k) => since_entry = Some(k + 1),
            None if in_handler && from_bne && c.cause & IP_TIMER != 0 => since_entry = Some(1),
            None if m.peek(m.cpu().pc as u32) == Some(frame_done) => {
                m.restore(&start).unwrap();
                return None;
            }
            None => {}
        }
        m.step().unwrap();
        n += 1;
    }
}

/// Step calls into a frame of the video diagnostic at which the checkpoint is
/// taken: the VI interrupt entry and three handler instructions, so the
/// interrupt is still pending (IP2 up, V_CURRENT not yet written) inside the handler.
const VIDEO_INTO_HANDLER: u64 = 4;

/// The video diagnostic: every scanned picture against the model, a version 4
/// checkpoint inside the VI handler resumed in a fresh machine, a rewind and
/// replay, and one changed input.
fn run_video(pads: &[Pad]) -> bool {
    let mid = pads.len() / 2;
    let mut m = pattern::machine();
    let mut history = Vec::with_capacity(pads.len());
    let mut rewind = None;
    let mut checkpoint = vec![0; m.checkpoint_size()];
    let mut pictures = true;
    let mut steady = true;
    for (f, &p) in pads.iter().enumerate() {
        if f == mid {
            rewind = Some(m.snapshot());
            m.latch(p);
            for _ in 0..VIDEO_INTO_HANDLER {
                m.step().unwrap();
            }
            m.write_checkpoint(&mut checkpoint).unwrap();
        }
        let n = m.step_frame(p, pattern::BUDGET).expect("video frame");
        steady &= f <= mid || n == pattern::FRAME_STEPS;
        let pic = m.picture().expect("a picture every frame");
        pictures &= pic.rgba == pattern::expect_picture(f as u32, p);
        pictures &= pattern::observed(&m).3 == pattern::expect_pad_hash(&pads[..=f]);
        history.push((m.digest(), pic.hash()));
    }
    let (run, picture) = *history.last().unwrap();
    let checksum = u64::from_be_bytes(checkpoint[checkpoint.len() - 8..].try_into().unwrap());
    println!("video checksum {checksum:016x} ({VIDEO_INTO_HANDLER} steps into frame {mid})");

    let mut resumed = pattern::machine();
    resumed.restore_checkpoint(&checkpoint).unwrap();
    for &p in &pads[mid..] {
        resumed.step_frame(p, pattern::BUDGET).unwrap();
    }
    let same = (resumed.digest(), resumed.picture().unwrap().hash()) == (run, picture);

    m.restore(rewind.as_ref().unwrap()).unwrap();
    let replay = pads[mid..].iter().enumerate().all(|(i, &p)| {
        m.step_frame(p, pattern::BUDGET).unwrap();
        (m.digest(), m.picture().unwrap().hash()) == history[mid + i]
    });
    m.restore(rewind.as_ref().unwrap()).unwrap();
    let mut changed = pads.to_vec();
    changed[mid].buttons ^= Pad::A;
    m.step_frame(changed[mid], pattern::BUDGET).unwrap();
    let mut diverged = m.picture().unwrap().rgba
        == pattern::expect_picture(mid as u32, changed[mid])
        && m.picture().unwrap().hash() != history[mid].1;
    for &p in &changed[mid + 1..] {
        m.step_frame(p, pattern::BUDGET).unwrap();
    }
    diverged &= m.digest() != run && pattern::observed(&m).3 == pattern::expect_pad_hash(&changed);
    println!("video digest   {run:016x}");
    println!(
        "video picture  {picture:016x} ({}x{} RGBA)",
        pattern::OUT_WIDTH,
        pattern::OUT_HEIGHT
    );
    println!(
        "video model    {} (every picture; {} steps per frame after the first)",
        if pictures && steady {
            "match"
        } else {
            "MISMATCH"
        },
        pattern::FRAME_STEPS
    );
    println!(
        "video resume   {} (checkpoint inside the VI handler, interrupt pending)",
        if same { "identical" } else { "DIFFERENT" }
    );
    println!(
        "video replay   {}",
        if replay { "identical" } else { "DIFFERENT" }
    );
    println!(
        "video changed  {}",
        if diverged { "diverged" } else { "SAME" }
    );
    pictures && steady && same && replay && diverged
}
