//! `cargo run --release --example scanout -- [frames]`
//!
//! Repeatable CPU-only benchmark for VI scanout, focused on native 160x120
//! RGBA5551 (`X_SCALE = Y_SCALE = 0x400`) alongside strided and scaled controls.
//! Uses a tight guest spin loop with `H_SYNC = 0` (one instruction per line)
//! and prints wall-clock time per frame plus the FNV-1a picture hash so the
//! scanout output is verified and cannot be optimized away.
use longcouch_64::asm::*;
use longcouch_64::vi::*;
use longcouch_64::{Machine, Pad};
use std::hint::black_box;
use std::time::Instant;

const VECTOR_ADDR: u32 = 0x8000_0180;
const ENTRY: u32 = 0x8000_0400;
const FB_ORIGIN: u32 = 0x2000;

fn hi(phys: u32) -> u16 {
    (phys >> 16 | 0xA000) as u16
}

fn lo(phys: u32) -> i16 {
    (phys & 0xFFFF) as i16
}

fn store32(reg: u32, val: u32) -> Vec<u32> {
    let base = if reg >= VI_BASE { S5 } else { S6 };
    if val <= 0xFFFF {
        vec![ori(T0, ZERO, val as u16), sw(T0, lo(reg), base)]
    } else {
        vec![
            lui(T0, (val >> 16) as u16),
            ori(T0, T0, (val & 0xFFFF) as u16),
            sw(T0, lo(reg), base),
        ]
    }
}

struct Config {
    name: &'static str,
    ctrl: u32,
    origin: u32,
    stride: u32,
    h_start: u32,
    w: u32,
    v_start: u32,
    h: u32,
    x_scale: u32,
    y_scale: u32,
}

fn make_machine(cfg: &Config) -> Machine {
    // Fill RAM from FB_ORIGIN..RAM_SIZE once using a tiny guest loop before starting VI.
    let fb_words: u32 = (longcouch_64::RAM_SIZE as u32 - FB_ORIGIN) / 4;
    let mut main = vec![
        lui(S5, hi(VI_BASE)),
        lui(S6, hi(MI_BASE)),
        // Fill framebuffer memory with varied deterministic 16-bit pixels.
        lui(T1, 0x8000),
        ori(T1, T1, FB_ORIGIN as u16),
        ori(T2, ZERO, fb_words as u16),
        ori(T3, ZERO, 0x5A3D),
        lui(T4, 0x9E37),
        ori(T4, T4, 0x79B9),
    ];
    main.extend([
        addu(T3, T3, T4),
        sw(T3, 0, T1),
        addiu(T1, T1, 4),
        addiu(T2, T2, -1),
        bne(T2, ZERO, -5),
        NOP,
    ]);

    let h_end = cfg.h_start + cfg.w;
    let v_end = cfg.v_start + cfg.h * 2;
    let v_sync = (v_end + 1) | 1;

    main.extend(store32(VI_CTRL, cfg.ctrl));
    main.extend(store32(VI_ORIGIN, cfg.origin));
    main.extend(store32(VI_WIDTH, cfg.stride));
    main.extend(store32(VI_H_VIDEO, (cfg.h_start << 16) | h_end));
    main.extend(store32(VI_V_VIDEO, (cfg.v_start << 16) | v_end));
    main.extend(store32(VI_X_SCALE, cfg.x_scale));
    main.extend(store32(VI_Y_SCALE, cfg.y_scale));
    main.extend(store32(VI_V_INTR, 0x3FF));
    main.extend(store32(VI_H_SYNC, 0));
    main.extend(store32(VI_V_SYNC, v_sync));

    let spin_pc = ENTRY + 4 * main.len() as u32;
    main.extend([j(spin_pc), NOP]);

    let mut image = Vec::new();
    image.resize(((ENTRY - VECTOR_ADDR) / 4) as usize, NOP);
    image.extend_from_slice(&main);
    Machine::new_video(&image, VECTOR_ADDR, ENTRY)
}

fn bench(cfg: &Config, frames: u64) {
    let mut m = make_machine(cfg);
    // Run setup + first scanout.
    m.step_frame(Pad::default(), 200_000).unwrap();
    // Warmup.
    for _ in 0..2_000 {
        m.step_frame(Pad::default(), 10_000).unwrap();
    }
    let start_steps = m.cpu().steps;
    let start = Instant::now();
    for _ in 0..frames {
        m.step_frame(Pad::default(), 10_000).unwrap();
    }
    let elapsed = start.elapsed();
    let steps_per_frame = (m.cpu().steps - start_steps) / frames;
    let pic = m.picture().unwrap();
    let hash = black_box(pic.hash());
    let us_per_frame = elapsed.as_secs_f64() * 1e6 / frames as f64;
    let fps = frames as f64 / elapsed.as_secs_f64();
    println!(
        "{:<34} {:>7.2} us/frame  {:>9.0} frames/s  {:>3} steps/f  {}x{}  hash {:016x}",
        cfg.name, us_per_frame, fps, steps_per_frame, pic.width, pic.height, hash
    );
}

fn main() {
    let frames: u64 = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20_000);

    let configs = [
        Config {
            name: "160x120 rgba5551 1:1 packed",
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_start: 108,
            w: 160,
            v_start: 36,
            h: 120,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        Config {
            name: "160x120 rgba5551 1:1 stride 192",
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 192,
            h_start: 108,
            w: 160,
            v_start: 36,
            h: 120,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        Config {
            name: "160x120 rgba5551 2x scale (0x200)",
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 80,
            h_start: 108,
            w: 160,
            v_start: 36,
            h: 120,
            x_scale: 0x200,
            y_scale: 0x200,
        },
        Config {
            name: "128x96 rgba5551 4x scale (0x100)",
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 32,
            h_start: 128,
            w: 128,
            v_start: 16,
            h: 96,
            x_scale: 0x100,
            y_scale: 0x100,
        },
        Config {
            name: "160x120 blank (control)",
            ctrl: TYPE_BLANK,
            origin: FB_ORIGIN,
            stride: 160,
            h_start: 108,
            w: 160,
            v_start: 36,
            h: 120,
            x_scale: 0x400,
            y_scale: 0x400,
        },
    ];

    for cfg in &configs {
        bench(cfg, frames);
    }
}
