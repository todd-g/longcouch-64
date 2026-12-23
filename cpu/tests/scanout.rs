//! Differential pixel and edge-case tests for VI scanout, with exhaustive
//! verification of the 1:1 RGBA5551 (`X_SCALE = Y_SCALE = 0x400`) fast path
//! including native 160x120 layouts and all non-fast-path configurations.
use longcouch_64::asm::*;
use longcouch_64::vi::*;
use longcouch_64::{Fault, Machine, Pad, RAM_SIZE, VIDEO_CHECKPOINT_SIZE};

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

#[derive(Clone, Copy)]
struct ScanCfg {
    ctrl: u32,
    origin: u32,
    stride: u32,
    h_video: u32,
    v_video: u32,
    x_scale: u32,
    y_scale: u32,
}

/// Independent scalar reference oracle matching the original per-pixel scanout specification.
fn reference_scan(ram: &[u8], cfg: ScanCfg) -> Result<(u32, u32, Vec<u8>), Unsupported> {
    let (h_start, h_end) = (cfg.h_video >> 16 & 0x3FF, cfg.h_video & 0x3FF);
    let (v_start, v_end) = (cfg.v_video >> 16 & 0x3FF, cfg.v_video & 0x3FF);
    if h_start >= h_end || h_end - h_start > MAX_WIDTH {
        return Err(Unsupported::Scanout { addr: VI_H_VIDEO });
    }
    if v_start >= v_end || v_start % 2 != 0 || v_end % 2 != 0 || (v_end - v_start) / 2 > MAX_HEIGHT
    {
        return Err(Unsupported::Scanout { addr: VI_V_VIDEO });
    }
    let (w, h) = (h_end - h_start, (v_end - v_start) / 2);
    let kind = cfg.ctrl & CTRL_TYPE;
    let mut out = vec![0u8; (w * h * 4) as usize];
    if kind == TYPE_BLANK {
        for px in out.chunks_exact_mut(4) {
            px.copy_from_slice(&[0, 0, 0, 255]);
        }
        return Ok((w, h, out));
    }
    if cfg.x_scale == 0 || cfg.y_scale == 0 {
        return Err(Unsupported::Scanout {
            addr: if cfg.x_scale == 0 {
                VI_X_SCALE
            } else {
                VI_Y_SCALE
            },
        });
    }
    let bpp: u64 = if kind == TYPE_RGBA8888 { 4 } else { 2 };
    let last_x = ((w as u64 - 1) * cfg.x_scale as u64) >> 10;
    let last_y = ((h as u64 - 1) * cfg.y_scale as u64) >> 10;
    let last = cfg.origin as u64 + (last_y * cfg.stride as u64 + last_x) * bpp;
    if cfg.origin as u64 % bpp != 0 || last + bpp > ram.len() as u64 {
        return Err(Unsupported::Scanout {
            addr: last.min(u32::MAX as u64) as u32,
        });
    }
    let five = |c: u16| {
        let c = (c & 31) as u8;
        c << 3 | c >> 2
    };
    for oy in 0..h as u64 {
        let row = cfg.origin as u64 + ((oy * cfg.y_scale as u64) >> 10) * cfg.stride as u64 * bpp;
        for ox in 0..w as u64 {
            let at = (row + ((ox * cfg.x_scale as u64) >> 10) * bpp) as usize;
            let px = if bpp == 2 {
                let v = u16::from_be_bytes([ram[at], ram[at + 1]]);
                [five(v >> 11), five(v >> 6), five(v >> 1), 255]
            } else {
                [ram[at], ram[at + 1], ram[at + 2], 255]
            };
            let o = ((oy * w as u64 + ox) * 4) as usize;
            out[o..o + 4].copy_from_slice(&px);
        }
    }
    Ok((w, h, out))
}

/// Build a video machine whose RAM at `origin` is populated with `pixels` (words)
/// via a compact guest setup program, then configured with `cfg` and spun to one scanout.
fn build_with_ram_fill(
    cfg: ScanCfg,
    seed: u32,
    fill_start: u32,
    fill_words: u32,
) -> (Machine, Vec<u8>) {
    let mut main = vec![
        lui(S5, hi(VI_BASE)),
        lui(S6, hi(MI_BASE)),
        lui(T1, 0x8000),
        ori(T1, T1, fill_start as u16),
        ori(T2, ZERO, fill_words as u16),
        lui(T3, (seed >> 16) as u16),
        ori(T3, T3, (seed & 0xFFFF) as u16),
        lui(T4, 0x9E37),
        ori(T4, T4, 0x79B9),
    ];
    let loop_start = main.len();
    main.extend([
        addu(T3, T3, T4),
        sw(T3, 0, T1),
        addiu(T1, T1, 4),
        addiu(T2, T2, -1),
        NOP,
        NOP,
    ]);
    let bne_idx = main.len() - 2;
    main[bne_idx] = bne(T2, ZERO, (loop_start as i32 - bne_idx as i32 - 1) as i16);

    let v_end = cfg.v_video & 0x3FF;
    let v_sync = ((v_end.max(2)) + 1) | 1;
    let v_sync = v_sync.min(0x3FF);

    main.extend(store32(VI_CTRL, cfg.ctrl));
    main.extend(store32(VI_ORIGIN, cfg.origin));
    main.extend(store32(VI_WIDTH, cfg.stride));
    main.extend(store32(VI_H_VIDEO, cfg.h_video));
    main.extend(store32(VI_V_VIDEO, cfg.v_video));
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

    let m = Machine::new_video(&image, VECTOR_ADDR, ENTRY);

    // Mirror the exact RAM contents for the oracle.
    let mut ram = vec![0u8; RAM_SIZE];
    let mut v = seed;
    for i in 0..fill_words as usize {
        v = v.wrapping_add(0x9E37_79B9);
        let at = fill_start as usize + i * 4;
        ram[at..at + 4].copy_from_slice(&v.to_be_bytes());
    }
    (m, ram)
}

#[test]
fn exhaustive_all_65536_rgba5551_pixels_match_reference_at_160x120() {
    // Cover all 65,536 possible 16-bit RGBA5551 values (all R,G,B 0..31 and A in {0,1})
    // across four 160x120 frames (each holds 19,200 pixels > 16,384).
    for bank in 0u32..4 {
        let base_val = bank * 16_384;
        let mut main = vec![
            lui(S5, hi(VI_BASE)),
            lui(S6, hi(MI_BASE)),
            lui(T1, 0x8000),
            ori(T1, T1, FB_ORIGIN as u16),
            ori(T2, ZERO, 19_200),
            ori(T3, ZERO, base_val as u16),
        ];
        let loop_start = main.len();
        main.extend([
            sh(T3, 0, T1),
            addiu(T1, T1, 2),
            addiu(T3, T3, 1),
            addiu(T2, T2, -1),
            NOP,
            NOP,
        ]);
        let bne_idx = main.len() - 2;
        main[bne_idx] = bne(T2, ZERO, (loop_start as i32 - bne_idx as i32 - 1) as i16);

        let cfg = ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: (108 << 16) | 268,
            v_video: (36 << 16) | 276,
            x_scale: 0x400,
            y_scale: 0x400,
        };
        main.extend(store32(VI_CTRL, cfg.ctrl));
        main.extend(store32(VI_ORIGIN, cfg.origin));
        main.extend(store32(VI_WIDTH, cfg.stride));
        main.extend(store32(VI_H_VIDEO, cfg.h_video));
        main.extend(store32(VI_V_VIDEO, cfg.v_video));
        main.extend(store32(VI_X_SCALE, cfg.x_scale));
        main.extend(store32(VI_Y_SCALE, cfg.y_scale));
        main.extend(store32(VI_V_INTR, 0x3FF));
        main.extend(store32(VI_H_SYNC, 0));
        main.extend(store32(VI_V_SYNC, 277));
        let spin_pc = ENTRY + 4 * main.len() as u32;
        main.extend([j(spin_pc), NOP]);

        let mut image = Vec::new();
        image.resize(((ENTRY - VECTOR_ADDR) / 4) as usize, NOP);
        image.extend_from_slice(&main);
        let mut m = Machine::new_video(&image, VECTOR_ADDR, ENTRY);
        m.step_frame(Pad::default(), 300_000).unwrap();

        let mut ram = vec![0u8; RAM_SIZE];
        for i in 0u32..19_200 {
            let val = (base_val.wrapping_add(i)) as u16;
            let at = FB_ORIGIN as usize + i as usize * 2;
            ram[at..at + 2].copy_from_slice(&val.to_be_bytes());
        }
        let (rw, rh, expected) = reference_scan(&ram, cfg).unwrap();
        let pic = m.picture().unwrap();
        assert_eq!((pic.width, pic.height), (rw, rh), "bank {bank}");
        assert_eq!(
            pic.rgba,
            expected.as_slice(),
            "pixel mismatch in bank {bank}"
        );
        assert_eq!(m.vi().unwrap().fields, 1);
    }
}

#[test]
fn differential_160x120_layouts_and_odd_width_tails() {
    let cases = [
        // Native 160x120 packed, origin at start and offset
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: 160,
            v_video: 240,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Native 160x120 with 2-byte aligned (not 4- or 8-byte aligned) origin
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN + 2,
            stride: 160,
            h_video: (64 << 16) | 224,
            v_video: (20 << 16) | 260,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Native 160x120 with padded stride > width (even and odd)
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 192,
            h_video: (108 << 16) | 268,
            v_video: (36 << 16) | 276,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN + 6,
            stride: 161,
            h_video: (108 << 16) | 268,
            v_video: (36 << 16) | 276,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Overlapping stride < width and stride == 0 (repeats row 0)
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 80,
            h_video: (10 << 16) | 170,
            v_video: (4 << 16) | 244,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 0,
            h_video: (10 << 16) | 170,
            v_video: (4 << 16) | 244,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Tail lengths 1, 2, 3 (both packed and strided)
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 1,
            h_video: (10 << 16) | 11,
            v_video: (4 << 16) | 6,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 2,
            h_video: (10 << 16) | 12,
            v_video: (4 << 16) | 10,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 3,
            h_video: (10 << 16) | 13,
            v_video: (4 << 16) | 10,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 13,
            h_video: (10 << 16) | 17, // w = 7 (1 quad + 3 tail)
            v_video: (4 << 16) | 14,  // h = 5
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN + 2,
            stride: 159,
            h_video: (10 << 16) | 169, // w = 159 (39 quads + 3 tail)
            v_video: (4 << 16) | 18,   // h = 7
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Exact end-of-RAM fit for 160x120 packed (0x10000 - 38400 = 0x6A00)
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: (RAM_SIZE - 160 * 120 * 2) as u32,
            stride: 160,
            h_video: 160,
            v_video: 240,
            x_scale: 0x400,
            y_scale: 0x400,
        },
    ];

    let fill_words = ((RAM_SIZE as u32) - FB_ORIGIN) / 4;
    for (idx, &cfg) in cases.iter().enumerate() {
        let seed = 0x1357_9BDFu32.wrapping_add(idx as u32 * 0x0101_0101);
        let (mut m, ram) = build_with_ram_fill(cfg, seed, FB_ORIGIN, fill_words);
        m.step_frame(Pad::default(), 200_000).unwrap();
        let (rw, rh, expected) = reference_scan(&ram, cfg).unwrap();
        let pic = m.picture().unwrap();
        assert_eq!((pic.width, pic.height), (rw, rh), "case {idx}");
        assert_eq!(pic.rgba, expected.as_slice(), "case {idx} pixels differ");
    }
}

#[test]
fn non_1x1_scales_and_other_formats_match_reference_unchanged() {
    let cases = [
        // X scaled, Y 1:1
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 80,
            h_video: (10 << 16) | 170,
            v_video: (4 << 16) | 104,
            x_scale: 0x200,
            y_scale: 0x400,
        },
        // X 1:1, Y scaled
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: (10 << 16) | 170,
            v_video: (4 << 16) | 104,
            x_scale: 0x400,
            y_scale: 0x200,
        },
        // Off-by-one from 0x400
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: (10 << 16) | 170,
            v_video: (4 << 16) | 64,
            x_scale: 0x3FF,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 161,
            h_video: (10 << 16) | 170,
            v_video: (4 << 16) | 64,
            x_scale: 0x401,
            y_scale: 0x400,
        },
        // Downscale (> 0x400)
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: (10 << 16) | 90,
            v_video: (4 << 16) | 64,
            x_scale: 0x800,
            y_scale: 0x800,
        },
        // RGBA8888 1:1 and scaled
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA8888,
            origin: FB_ORIGIN,
            stride: 64,
            h_video: (10 << 16) | 74,
            v_video: (4 << 16) | 68,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA8888,
            origin: FB_ORIGIN,
            stride: 32,
            h_video: (10 << 16) | 74,
            v_video: (4 << 16) | 68,
            x_scale: 0x200,
            y_scale: 0x200,
        },
        // Blank at 160x120
        ScanCfg {
            ctrl: TYPE_BLANK,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: (108 << 16) | 268,
            v_video: (36 << 16) | 276,
            x_scale: 0x400,
            y_scale: 0x400,
        },
    ];

    let fill_words = ((RAM_SIZE as u32) - FB_ORIGIN) / 4;
    for (idx, &cfg) in cases.iter().enumerate() {
        let seed = 0xCAFE_BABEu32.wrapping_add(idx as u32 * 0x1111_1111);
        let (mut m, ram) = build_with_ram_fill(cfg, seed, FB_ORIGIN, fill_words);
        m.step_frame(Pad::default(), 200_000).unwrap();
        let (rw, rh, expected) = reference_scan(&ram, cfg).unwrap();
        let pic = m.picture().unwrap();
        assert_eq!((pic.width, pic.height), (rw, rh), "case {idx}");
        assert_eq!(pic.rgba, expected.as_slice(), "case {idx} pixels differ");
    }
}

#[test]
fn unsupported_160x120_scanouts_halt_with_exact_reason_and_preserve_state() {
    let bad_cases = [
        // 2 bytes past RAM end
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: (RAM_SIZE - 160 * 120 * 2 + 2) as u32,
            stride: 160,
            h_video: 160,
            v_video: 240,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Odd origin (misaligned for 16-bit RGBA5551)
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN + 1,
            stride: 160,
            h_video: 160,
            v_video: 240,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Padded stride overflows RAM
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 256,
            h_video: 160,
            v_video: 240,
            x_scale: 0x400,
            y_scale: 0x400,
        },
        // Zero scale
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: 160,
            v_video: 240,
            x_scale: 0,
            y_scale: 0x400,
        },
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: 160,
            v_video: 240,
            x_scale: 0x400,
            y_scale: 0,
        },
        // Odd v_start
        ScanCfg {
            ctrl: AA_REPLICATE | TYPE_RGBA5551,
            origin: FB_ORIGIN,
            stride: 160,
            h_video: 160,
            v_video: (1 << 16) | 240,
            x_scale: 0x400,
            y_scale: 0x400,
        },
    ];

    for (idx, &cfg) in bad_cases.iter().enumerate() {
        let (mut m, ram) = build_with_ram_fill(cfg, 0x1234_5678, FB_ORIGIN, 16);
        let expected_err = reference_scan(&ram, cfg).unwrap_err();
        let fault = m.step_frame(Pad::default(), 200_000).unwrap_err();
        assert!(
            matches!(fault, Fault::Unmapped { .. }),
            "case {idx}: {fault:?}"
        );
        assert_eq!(m.unsupported(), Some(expected_err), "case {idx}");
        assert!(m.picture().is_none(), "case {idx}");
        assert_eq!(m.vi().unwrap().fields, 0, "case {idx}");
    }
}

#[test]
fn checkpoint_round_trip_and_repeated_160x120_frames_are_deterministic() {
    let cfg = ScanCfg {
        ctrl: AA_REPLICATE | TYPE_RGBA5551,
        origin: FB_ORIGIN,
        stride: 160,
        h_video: (108 << 16) | 268,
        v_video: (36 << 16) | 276,
        x_scale: 0x400,
        y_scale: 0x400,
    };
    let fill_words = ((RAM_SIZE as u32) - FB_ORIGIN) / 4;
    let (mut m1, ram) = build_with_ram_fill(cfg, 0x5A3D, FB_ORIGIN, fill_words);
    m1.step_frame(Pad::default(), 200_000).unwrap();

    let mut cp = vec![0u8; VIDEO_CHECKPOINT_SIZE];
    m1.write_checkpoint(&mut cp).unwrap();

    let (mut m2, _) = build_with_ram_fill(cfg, 0x5A3D, FB_ORIGIN, fill_words);
    m2.restore_checkpoint(&cp).unwrap();

    for _ in 0..3 {
        m1.step_frame(Pad::default(), 10_000).unwrap();
        m2.step_frame(Pad::default(), 10_000).unwrap();
    }

    assert_eq!(m1.digest(), m2.digest());
    assert_eq!(m1.vi(), m2.vi());
    let (_, _, expected) = reference_scan(&ram, cfg).unwrap();
    assert_eq!(m1.picture().unwrap().rgba, expected.as_slice());
    assert_eq!(m2.picture().unwrap().rgba, expected.as_slice());
    assert_eq!(m1.picture().unwrap().hash(), m2.picture().unwrap().hash());
}
