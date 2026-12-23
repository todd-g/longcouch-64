//! `cargo run --release --example bench -- [seconds]`: interpreter throughput.
//!
//! Wall-clock throughput on this host, not emulated VR4300 cycles: `steps`
//! counts retired instructions, and multiply/divide latency is not modeled.
//! Each workload runs for about `seconds` (default 1) after a warm-up, and
//! the final digest is printed so the work cannot be optimized away.
use longcouch_64::asm::*;
use longcouch_64::{arith, pattern, program, timer, Machine, CHECKPOINT_SIZE};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn measure(name: &str, seconds: f64, mut m: Machine, mut frame: impl FnMut(&mut Machine, u64)) {
    let deadline = Duration::from_secs_f64(seconds);
    for f in 0..1_000 {
        frame(&mut m, f);
    }
    let (start_steps, start) = (m.cpu().steps, Instant::now());
    let mut frames = 0u64;
    while start.elapsed() < deadline {
        for _ in 0..1_000 {
            frame(&mut m, frames);
            frames += 1;
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let steps = m.cpu().steps - start_steps;
    println!(
        "{name:<26} {:>8.1} M instr/s  {:>10.0} frames/s  {:>5.1} ns/instr  digest {:016x}",
        steps as f64 / elapsed / 1e6,
        frames as f64 / elapsed,
        elapsed * 1e9 / steps as f64,
        black_box(m.digest()),
    );
}

/// A loop that is nothing but multiply/divide and HI/LO reads, one frame per pass.
fn muldiv_loop() -> Machine {
    let code = [
        lui(S1, 0xBFF0),
        lw(T0, 0, S1), // loop head: the pad, never zero below
        ori(T0, T0, 1),
        dmultu(T0, T0),
        mflo(T1),
        ddivu(T1, T0),
        mfhi(T2),
        dmult(T1, T2),
        mflo(T3),
        ddiv(T3, T0),
        mflo(T4),
        mult(T4, T0),
        mfhi(T5),
        div(T5, T0),
        mflo(T6),
        sw(ZERO, 4, S1),
        j(0x8000_0004),
        NOP,
    ];
    Machine::new(&code, 0x8000_0000)
}

fn main() {
    let seconds: f64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let pads = program::script(4096);
    let pad = |f: u64| pads[f as usize % pads.len()];
    measure(
        "demo (loads, branches)",
        seconds,
        program::machine(),
        |m, f| {
            m.step_frame(pad(f), program::BUDGET).unwrap();
        },
    );
    measure("arith diagnostic", seconds, arith::machine(), |m, f| {
        m.step_frame(pad(f), arith::BUDGET).unwrap();
    });
    measure(
        "timer (COP0, exceptions)",
        seconds,
        timer::machine(),
        |m, f| {
            m.step_frame(pad(f), timer::BUDGET).unwrap();
        },
    );
    measure(
        "video (MI/VI, scanout)",
        seconds,
        pattern::machine(),
        |m, f| {
            m.step_frame(pad(f), pattern::BUDGET).unwrap();
        },
    );
    measure("multiply/divide only", seconds, muldiv_loop(), |m, f| {
        m.step_frame(pad(f), 100).unwrap();
    });

    let mut m = arith::machine();
    for f in 0..100 {
        m.step_frame(pad(f), arith::BUDGET).unwrap();
    }
    let mut bytes = vec![0; CHECKPOINT_SIZE];
    let (n, start) = (2_000u32, Instant::now());
    for _ in 0..n {
        m.write_checkpoint(black_box(&mut bytes)).unwrap();
    }
    let write = start.elapsed() / n;
    let mut target = arith::machine();
    let start = Instant::now();
    for _ in 0..n {
        target.restore_checkpoint(black_box(&bytes)).unwrap();
    }
    let restore = start.elapsed() / n;
    let start = Instant::now();
    for _ in 0..n {
        black_box(black_box(&target).digest());
    }
    let digest = start.elapsed() / n;
    assert_eq!(target.digest(), m.digest());
    println!(
        "checkpoint ({CHECKPOINT_SIZE} bytes)     write {write:?}  validate+restore {restore:?}  digest {digest:?}"
    );
}
