//! Native commercial/homebrew ROM bring-up, scripted gameplay, V14 checkpoint/rollback
//! verification, stall tracing, and per-subsystem frame profiler.
//!
//! Usage:
//!   cargo run --release --example rom_profile -- <rom.z64> [frames=300] [ram_mib=4] [dump_ppm_dir] [options...]
//!
//! Options:
//!   --budget <steps>            Per-frame step budget (default 8000000)
//!   --inputs <spec>             Comma-separated input spans: `start-end:a+start+x40+y-40`
//!   --verify-checkpoint <f>     At frame `f`, capture a mid-frame V14 portable checkpoint
//!                               (after half a frame of single-stepping, capturing active RSP/DMA),
//!                               restore into a second machine, and assert bit-exact parity for 8 frames.
//!   --verify-rollback <f>       At frame `f`, save a PageSnapshot, run 4 frames with neutral input,
//!                               restore and replay 4 frames with A+Start held, and assert bit-exact
//!                               parity against a clean reference machine.
//!   --trace-stall <f>           On frame `f`, sample PCs and dump the hot loop + device registers.

use longcouch_64::{cartridge, cop0, rsp, si, vi, Fault, FrameProfile, Machine, Pad};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

fn capture_cp(m: &Machine) -> Vec<u8> {
    let mut buf = vec![0u8; m.checkpoint_size()];
    m.write_checkpoint(&mut buf).expect("write_checkpoint failed");
    buf
}

fn non_black_pixels(rgba: &[u8]) -> usize {
    rgba.chunks_exact(4)
        .filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4)
        .count()
}

fn write_ppm(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.reserve((w * h * 3) as usize);
    for px in rgba.chunks_exact(4) {
        out.extend_from_slice(&px[..3]);
    }
    fs::write(path, out)
}

#[derive(Clone, Copy, Debug)]
struct InputSpan {
    start: u32,
    end: u32,
    pad: Pad,
}

fn parse_pad(spec: &str) -> Pad {
    let mut pad = Pad::default();
    for tok in spec.split('+').filter(|s| !s.is_empty()) {
        match tok.to_ascii_lowercase().as_str() {
            "a" => pad.buttons |= 0x8000,
            "b" => pad.buttons |= 0x4000,
            "z" => pad.buttons |= 0x2000,
            "start" | "st" => pad.buttons |= 0x1000,
            "du" | "up" => pad.buttons |= 0x0800,
            "dd" | "down" => pad.buttons |= 0x0400,
            "dl" | "left" => pad.buttons |= 0x0200,
            "dr" | "right" => pad.buttons |= 0x0100,
            "l" => pad.buttons |= 0x0020,
            "r" => pad.buttons |= 0x0010,
            "cu" => pad.buttons |= 0x0008,
            "cd" => pad.buttons |= 0x0004,
            "cl" => pad.buttons |= 0x0002,
            "cr" => pad.buttons |= 0x0001,
            s if s.starts_with('x') => {
                pad.x = s[1..].parse::<i8>().expect("invalid stick x");
            }
            s if s.starts_with('y') => {
                pad.y = s[1..].parse::<i8>().expect("invalid stick y");
            }
            other => panic!("unknown pad token: {other}"),
        }
    }
    pad
}

fn parse_inputs(spec: &str) -> Vec<InputSpan> {
    spec.split(',')
        .filter(|s| !s.is_empty())
        .map(|entry| {
            let (range, pad_str) = entry
                .split_once(':')
                .expect("input span must be start-end:buttons");
            let (start, end) = match range.split_once('-') {
                Some((a, b)) => (a.parse().unwrap(), b.parse().unwrap()),
                None => {
                    let f = range.parse().unwrap();
                    (f, f)
                }
            };
            InputSpan {
                start,
                end,
                pad: parse_pad(pad_str),
            }
        })
        .collect()
}

fn pad_for_frame(spans: &[InputSpan], frame: u32) -> Pad {
    let mut out = Pad::default();
    for s in spans {
        if frame >= s.start && frame <= s.end {
            out.buttons |= s.pad.buttons;
            if s.pad.x != 0 {
                out.x = s.pad.x;
            }
            if s.pad.y != 0 {
                out.y = s.pad.y;
            }
        }
    }
    out
}

fn dump_stall_trace(m: &mut Machine, frame: u32) {
    println!("\n=== Stall Trace at start of frame {frame} ===");
    let mut counts: BTreeMap<u32, u32> = BTreeMap::new();
    for _ in 0..40_000 {
        let pc = m.cpu().pc as u32;
        *counts.entry(pc).or_default() += 1;
        if let Err(e) = m.step() {
            println!("  Fault during stall trace: {e:?}");
            break;
        }
    }
    let mut pairs: Vec<(u32, u32)> = counts.into_iter().collect();
    pairs.sort_by(|a, b| b.1.cmp(&a.1));
    println!("  Top 20 hot PCs (over 40,000 steps):");
    for (pc, hits) in pairs.iter().take(20) {
        let w = m.peek(*pc).unwrap_or(0);
        println!("    0x{pc:08x}: 0x{w:08x}  ({hits} hits)");
    }
    let hot_pc = pairs.first().map(|p| p.0).unwrap_or(0);
    println!("  First 30 PCs leaving hot loop:");
    let mut shown = 0;
    let mut prev = 0u32;
    for _ in 0..40_000 {
        let pc = m.cpu().pc as u32;
        if pc != hot_pc && pc != hot_pc.wrapping_sub(4) && pc != hot_pc.wrapping_add(4) && pc != prev {
            println!(
                "    pc=0x{pc:08x} v0=0x{:08x} v1=0x{:08x} a0=0x{:08x} a1=0x{:08x} t0=0x{:08x} ra=0x{:08x}",
                m.cpu().gpr[2] as u32,
                m.cpu().gpr[3] as u32,
                m.cpu().gpr[4] as u32,
                m.cpu().gpr[5] as u32,
                m.cpu().gpr[8] as u32,
                m.cpu().gpr[31] as u32,
            );
            prev = pc;
            shown += 1;
            if shown >= 30 {
                break;
            }
        }
        if m.step().is_err() {
            break;
        }
    }
    if let Some(c0) = m.cop0() {
        println!(
            "  COP0 Status=0x{:08x} Cause=0x{:08x} EPC=0x{:016x} Count=0x{:08x} Compare=0x{:08x}",
            c0.status, c0.cause, c0.epc, c0.count, c0.compare
        );
    }
    println!(
        "  MI_INTR=0x{:02x} MI_MASK=0x{:02x} SP_STATUS=0x{:04x} PI_STATUS=0x{:02x} SI_STATUS=0x{:04x}",
        m.device_peek(vi::MI_INTERRUPT).unwrap_or(0),
        m.device_peek(vi::MI_MASK).unwrap_or(0),
        m.device_peek(rsp::SP_STATUS).unwrap_or(0),
        m.device_peek(cartridge::PI_STATUS).unwrap_or(0),
        m.device_peek(si::STATUS).unwrap_or(0),
    );
    println!(
        "  VI: CTRL=0x{:08x} ORIGIN=0x{:08x} WIDTH={} INTR=0x{:x} V_CUR=0x{:x} V_SYNC=0x{:x} H_SYNC=0x{:x} H_VID=0x{:08x} V_VID=0x{:08x}",
        m.device_peek(0x0440_0000).unwrap_or(0),
        m.device_peek(0x0440_0004).unwrap_or(0),
        m.device_peek(0x0440_0008).unwrap_or(0),
        m.device_peek(0x0440_000C).unwrap_or(0),
        m.device_peek(0x0440_0010).unwrap_or(0),
        m.device_peek(0x0440_0018).unwrap_or(0),
        m.device_peek(0x0440_001C).unwrap_or(0),
        m.device_peek(0x0440_0024).unwrap_or(0),
        m.device_peek(0x0440_0028).unwrap_or(0),
    );
    // Dump PIF RAM words
    print!("  PIF_RAM:");
    for off in (0..64u32).step_by(4) {
        let w = m.peek(0xbfc0_07c0 + off).unwrap_or(0);
        if w != 0 {
            print!(" [0x{off:02x}]=0x{w:08x}");
        }
    }
    println!();
    println!(
        "  GPR: v0=0x{:08x} v1=0x{:08x} a0=0x{:08x} a1=0x{:08x} t0=0x{:08x} t1=0x{:08x} s0=0x{:08x} sp=0x{:08x} ra=0x{:08x}",
        m.cpu().gpr[2] as u32,
        m.cpu().gpr[3] as u32,
        m.cpu().gpr[4] as u32,
        m.cpu().gpr[5] as u32,
        m.cpu().gpr[8] as u32,
        m.cpu().gpr[9] as u32,
        m.cpu().gpr[16] as u32,
        m.cpu().gpr[29] as u32,
        m.cpu().gpr[31] as u32,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: rom_profile <rom.z64> [frames=300] [ram_mib=4] [dump_ppm_dir] [--budget N] [--inputs SPEC] [--verify-checkpoint F] [--verify-rollback F] [--trace-stall F]"
        );
        std::process::exit(2);
    }
    let mut positional: Vec<String> = Vec::new();
    let mut budget: u64 = 8_000_000;
    let mut inputs: Vec<InputSpan> = Vec::new();
    let mut verify_cp_frame: Option<u32> = None;
    let mut verify_rb_frame: Option<u32> = None;
    let mut trace_stall_frame: Option<u32> = None;
    let mut trace_exc = false;
    let mut restore_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--budget" => {
                budget = args[i + 1].parse().expect("invalid --budget");
                i += 2;
            }
            "--inputs" => {
                inputs = parse_inputs(&args[i + 1]);
                i += 2;
            }
            "--verify-checkpoint" => {
                verify_cp_frame = Some(args[i + 1].parse().expect("invalid --verify-checkpoint"));
                i += 2;
            }
            "--verify-rollback" => {
                verify_rb_frame = Some(args[i + 1].parse().expect("invalid --verify-rollback"));
                i += 2;
            }
            "--trace-stall" => {
                trace_stall_frame = Some(args[i + 1].parse().expect("invalid --trace-stall"));
                i += 2;
            }
            "--trace-exc" => {
                trace_exc = true;
                i += 1;
            }
            "--restore" => {
                restore_path = Some(args[i + 1].clone());
                i += 2;
            }
            other => {
                positional.push(other.to_string());
                i += 1;
            }
        }
    }

    let rom_path = &positional[0];
    let max_frames: u32 = positional.get(1).and_then(|s| s.parse().ok()).unwrap_or(300);
    let ram_mib: u32 = positional.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let dump_dir = positional.get(3).filter(|s| s.as_str() != "-").map(Path::new);

    let rom = fs::read(rom_path).expect("failed to read ROM");
    let title = String::from_utf8_lossy(&rom[0x20..0x34]).trim().to_string();
    let code = String::from_utf8_lossy(&rom[0x3B..0x3F]).to_string();
    let mut m = cartridge::load(&rom, ram_mib).expect("failed to load cartridge");
    if let Some(cp_path) = &restore_path {
        let cp = fs::read(cp_path).expect("failed to read checkpoint");
        m.restore_checkpoint(&cp).expect("failed to restore checkpoint");
    }
    m.set_profiling(true);

    println!(
        "Loaded \"{title}\" [{code}] ({} MiB, {ram_mib} MiB RDRAM, entry=0x{:08x})",
        rom.len() / (1 << 20),
        m.cpu().pc as u32
    );

    if let Some(dir) = dump_dir {
        fs::create_dir_all(dir).expect("create dump dir");
    }

    let mut total = FrameProfile::default();
    let mut non_black_frames = 0u32;
    let mut first_non_black: Option<(u32, u32, u32, usize, u64)> = None;
    let mut last_hash = 0u64;
    let mut distinct_non_black = 0u32;
    let mut audio_frames_total = 0usize;
    let mut frames_done = 0u32;
    let mut cp_verified = false;
    let mut rb_verified = false;

    if trace_exc {
        let mut shown = 0u32;
        let mut prev_exl = false;
        let mut prev_pi = 0u32;
        for step_i in 0..budget {
            let before_pc = m.cpu().pc;
            if let Err(e) = m.step() {
                println!("  [EXC-TRACE] fault at step {step_i} PC=0x{before_pc:08x}: {e:?}");
                break;
            }
            let c0 = m.cop0().unwrap();
            let exl = (c0.status & 2) != 0;
            if exl && !prev_exl {
                let code = (c0.cause >> 2) & 31;
                if code != 0 && (step_i >= 5_800_000 || shown < 10) && shown < 120 {
                    println!(
                        "  [EXC #{shown:3}] step={step_i} code={code} EPC=0x{:08x} PC=0x{:08x} Status=0x{:08x} Cause=0x{:08x} a0=0x{:08x} ra=0x{:08x}",
                        c0.epc as u32,
                        m.cpu().pc as u32,
                        c0.status,
                        c0.cause,
                        m.cpu().gpr[4] as u32,
                        m.cpu().gpr[31] as u32,
                    );
                    shown += 1;
                }
            }
            prev_exl = exl;
            let pi_st = m.device_peek(cartridge::PI_STATUS).unwrap_or(0);
            if pi_st != prev_pi && (pi_st & 1) != 0 {
                println!(
                    "  [PI DMA] step={step_i} dram=0x{:08x} cart=0x{:08x} PC=0x{:08x}",
                    m.device_peek(cartridge::PI_DRAM).unwrap_or(0),
                    m.device_peek(cartridge::PI_CART).unwrap_or(0),
                    before_pc as u32,
                );
            }
            prev_pi = pi_st;
        }
        return;
    }

    for f in 1..=max_frames {
        if trace_stall_frame == Some(f) {
            dump_stall_trace(&mut m, f);
            return;
        }
        let pad = pad_for_frame(&inputs, f);

        // Optional mid-frame V14 portable checkpoint verification (captures while RSP/DMA may be active!).
        if verify_cp_frame == Some(f) {
            let mut probe = cartridge::load(&rom, ram_mib).expect("reload cart for cp verify");
            let cp_bytes = capture_cp(&m);
            probe
                .restore_checkpoint(&cp_bytes)
                .expect("V14 frame-boundary checkpoint restore failed");
            assert_eq!(probe.digest(), m.digest(), "frame-boundary digest mismatch");

            // Step into the middle of frame `f`, searching up to 250k steps for an active RSP window.
            m.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            probe.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
            let mut stepped = 0u64;
            let mut saw_active_rsp = false;
            while stepped < 250_000 {
                m.step().expect("mid-frame step failed");
                probe.step().expect("probe mid-frame step failed");
                stepped += 1;
                let sp_status = m.device_peek(rsp::SP_STATUS).unwrap_or(1);
                if sp_status & 1 == 0 && stepped >= 20_000 {
                    saw_active_rsp = true;
                    break;
                }
            }
            let mid_cp = capture_cp(&m);
            let mut restored = cartridge::load(&rom, ram_mib).expect("reload cart for mid-frame");
            restored
                .restore_checkpoint(&mid_cp)
                .expect("V14 mid-frame checkpoint restore failed");
            assert_eq!(
                restored.digest(),
                m.digest(),
                "V14 mid-frame digest mismatch right after restore"
            );

            // Finish frame `f` and run 8 more frames on both `m` and `restored`, checking exact parity.
            let mut ref_res = m.step_frame_fast(pad, budget).expect("ref finish mid-frame");
            let mut rst_res = restored
                .step_frame_fast(pad, budget)
                .expect("restored finish mid-frame");
            assert_eq!(ref_res, rst_res, "mid-frame remaining steps mismatch");
            assert_eq!(restored.digest(), m.digest(), "post-mid-frame digest mismatch");
            assert_eq!(
                restored.picture().map(|p| p.hash()),
                m.picture().map(|p| p.hash()),
                "post-mid-frame pixel hash mismatch"
            );
            assert_eq!(
                restored.audio_pcm(),
                m.audio_pcm(),
                "post-mid-frame audio PCM mismatch"
            );
            for k in 1..=8u32 {
                let p2 = pad_for_frame(&inputs, f + k);
                ref_res = probe.step_frame_fast(p2, budget).unwrap_or(0);
                let r1 = m.step_frame_fast(p2, budget).expect("ref follow-up frame");
                rst_res = restored
                    .step_frame_fast(p2, budget)
                    .expect("restored follow-up frame");
                let _ = ref_res;
                assert_eq!(r1, rst_res, "follow-up frame +{k} step count mismatch");
                assert_eq!(restored.digest(), m.digest(), "follow-up frame +{k} digest mismatch");
                assert_eq!(
                    restored.picture().map(|p| p.hash()),
                    m.picture().map(|p| p.hash()),
                    "follow-up frame +{k} pixel hash mismatch"
                );
            }
            println!(
                "  [CHECKPOINT V14 OK] frame={f} mid_step={stepped} active_rsp={saw_active_rsp} bytes={} +8f parity=EXACT",
                mid_cp.len()
            );
            // Rewind `m` back to start of frame `f` so the normal loop continues seamlessly.
            m.restore_checkpoint(&cp_bytes)
                .expect("restore back to frame f");
            cp_verified = true;
        }

        // Optional PageSnapshot rollback parity verification at frame `f`.
        if verify_rb_frame == Some(f) {
            let base_cp = capture_cp(&m);
            let mut clean_ref = cartridge::load(&rom, ram_mib).expect("reload cart for rollback");
            clean_ref
                .restore_checkpoint(&base_cp)
                .expect("restore clean_ref");

            let snap0 = m.save_pages(None);
            let mut snaps = vec![snap0];
            // Speculate 4 frames with neutral pads.
            for _ in 0..4 {
                m.step_frame_fast(Pad::default(), budget)
                    .expect("speculative step");
                let prev = snaps.last();
                snaps.push(m.save_pages(prev));
            }
            // Roll back to frame `f` and replay 4 frames with Start+A+stick input.
            m.restore_pages(&snaps[0]).expect("restore_pages failed");
            let alt_pad = Pad {
                buttons: 0x9000,
                x: 45,
                y: -30,
            };
            for k in 0..4 {
                let s1 = m.step_frame_fast(alt_pad, budget).expect("rollback replay");
                let s2 = clean_ref
                    .step_frame_fast(alt_pad, budget)
                    .expect("clean_ref replay");
                assert_eq!(s1, s2, "rollback replay step mismatch at +{k}");
                assert_eq!(
                    m.digest(),
                    clean_ref.digest(),
                    "rollback replay digest mismatch at +{k}"
                );
                assert_eq!(
                    m.picture().map(|p| p.hash()),
                    clean_ref.picture().map(|p| p.hash()),
                    "rollback replay pixel mismatch at +{k}"
                );
            }
            println!(
                "  [ROLLBACK PAGE-SNAP OK] frame={f} depth=4 replay=EXACT digest={:016x}",
                m.digest()
            );
            m.restore_checkpoint(&base_cp)
                .expect("restore after rollback verify");
            rb_verified = true;
        }

        m.latch_four([pad, Pad::default(), Pad::default(), Pad::default()]);
        match m.step_frame_fast(pad, budget) {
            Ok(_) => {
                frames_done = f;
                let p = *m.frame_profile();
                total.add_assign(&p);
                audio_frames_total += m.audio_pcm().len() / 2;

                if let Some(pic) = m.picture() {
                    let nb = non_black_pixels(pic.rgba);
                    let h = pic.hash();
                    if nb > 0 {
                        non_black_frames += 1;
                        if first_non_black.is_none() {
                            first_non_black = Some((f, pic.width, pic.height, nb, h));
                        }
                        if h != last_hash {
                            distinct_non_black += 1;
                            last_hash = h;
                            if let Some(dir) = dump_dir {
                                if distinct_non_black <= 6 {
                                    let out = dir.join(format!("frame_{f:04}.ppm"));
                                    let _ = write_ppm(&out, pic.width, pic.height, pic.rgba);
                                }
                            }
                        }
                        if let Some(dir) = dump_dir {
                            if f % 120 == 0 || f == max_frames {
                                let out = dir.join(format!("frame_{f:04}.ppm"));
                                let _ = write_ppm(&out, pic.width, pic.height, pic.rgba);
                            }
                        }
                    }
                    if f == 1 || f == 30 || f == 60 || f % 120 == 0 || f == max_frames {
                        println!(
                            "  f={f:4} {}x{} nb={nb:6} hash={h:016x} | tot={:6.2}ms (cpu={:5.2} rsp={:5.2} rdp={:5.2} vi={:4.2}) | cpu={}/idle={} rsp={} rdp={}({})",
                            pic.width,
                            pic.height,
                            p.total_ns as f64 / 1e6,
                            p.cpu_ns() as f64 / 1e6,
                            p.rsp_ns as f64 / 1e6,
                            p.rdp_ns as f64 / 1e6,
                            p.vi_ns as f64 / 1e6,
                            p.cpu_steps,
                            p.idle_steps,
                            p.rsp_steps,
                            p.rdp_lists,
                            p.rdp_cmds,
                        );
                    }
                }
            }
            Err(fault) => {
                let pc = m.cpu().pc;
                let instr = m.peek(pc as u32).unwrap_or(0);
                println!("\nHALT at frame {f}: {fault:?}");
                println!("  PC=0x{pc:016x} instr=0x{instr:08x} steps={}", m.cpu().steps);
                if let Some(u) = m.unsupported() {
                    println!("  VI unsupported: {u:?}");
                }
                if let Some(rf) = m.rsp_fault() {
                    println!("  RSP fault: {rf:?}");
                    if let rsp::RspFault::BadRegisterWrite { pc: sp_pc, reg, value } = rf {
                        let sp_instr = m.peek(0xa400_1000 + u32::from(sp_pc)).unwrap_or(0);
                        let dp_start = m.device_peek(0x0410_0000).unwrap_or(0);
                        let dp_cur = m.device_peek(0x0410_0008).unwrap_or(0);
                        let dp_status = m.device_peek(0x0410_000C).unwrap_or(0);
                        println!(
                            "  SP_IMEM[0x{sp_pc:03x}]=0x{sp_instr:08x} reg=c{reg} value=0x{value:08x} DP_START=0x{dp_start:08x} DP_CUR=0x{dp_cur:08x} DP_STATUS=0x{dp_status:08x}"
                        );
                        if reg == 9 {
                            let base = if dp_status & 1 != 0 { 0xa400_0000 } else { 0x8000_0000 };
                            let lo = dp_start.min(dp_cur);
                            let hi = value.min(lo.saturating_add(128));
                            let mut a = lo;
                            while a + 8 <= hi {
                                let w0 = m.peek(base + a).unwrap_or(0);
                                let w1 = m.peek(base + a + 4).unwrap_or(0);
                                println!("    RDP[0x{a:06x}] = {w0:08x} {w1:08x} (cmd=0x{:02x})", (w0 >> 24) & 0x3f);
                                a += 8;
                            }
                        }
                    }
                }
                if let Some(c0) = m.cop0() {
                    println!(
                        "  COP0 Status=0x{:08x} Cause=0x{:08x} EPC=0x{:016x} Count=0x{:08x} Compare=0x{:08x}",
                        c0.status, c0.cause, c0.epc, c0.count, c0.compare
                    );
                }
                println!(
                    "  MI_INTR=0x{:02x} MI_MASK=0x{:02x} SP_STATUS=0x{:04x} SP_PC=0x{:03x} PI_STATUS=0x{:02x} SI_STATUS=0x{:04x}",
                    m.device_peek(vi::MI_INTERRUPT).unwrap_or(0),
                    m.device_peek(vi::MI_MASK).unwrap_or(0),
                    m.device_peek(rsp::SP_STATUS).unwrap_or(0),
                    m.device_peek(rsp::SP_PC).unwrap_or(0),
                    m.device_peek(cartridge::PI_STATUS).unwrap_or(0),
                    m.device_peek(si::STATUS).unwrap_or(0),
                );
                if let Fault::Unimplemented { word, .. } = fault {
                    println!(
                        "  Decoded op={} rs={} rt={} rd={} sa={} funct={}",
                        word >> 26,
                        (word >> 21) & 31,
                        (word >> 16) & 31,
                        (word >> 11) & 31,
                        (word >> 6) & 31,
                        word & 63
                    );
                }
                let _ = cop0::STATUS;
                break;
            }
        }
    }

    if verify_cp_frame.is_some() {
        assert!(cp_verified, "never reached --verify-checkpoint frame");
    }
    if verify_rb_frame.is_some() {
        assert!(rb_verified, "never reached --verify-rollback frame");
    }

    if frames_done > 0 {
        let tot_ms = total.total_ns as f64 / 1e6;
        let cpu_ms = total.cpu_ns() as f64 / 1e6;
        let rsp_ms = total.rsp_ns as f64 / 1e6;
        let rdp_ms = total.rdp_ns as f64 / 1e6;
        let vi_ms = total.vi_ns as f64 / 1e6;
        let pct = |x: f64| if tot_ms > 0.0 { x * 100.0 / tot_ms } else { 0.0 };
        println!("\n=== Summary ({frames_done} frames, {tot_ms:.1} ms total, {:.2} ms/frame, {:.1} FPS) ===",
            tot_ms / frames_done as f64,
            frames_done as f64 * 1000.0 / tot_ms.max(0.001)
        );
        println!(
            "  Subsystem split: CPU {cpu_ms:.1} ms ({:.1}%) | RSP {rsp_ms:.1} ms ({:.1}%) | RDP {rdp_ms:.1} ms ({:.1}%) | VI {vi_ms:.1} ms ({:.1}%)",
            pct(cpu_ms), pct(rsp_ms), pct(rdp_ms), pct(vi_ms)
        );
        println!(
            "  Work counts:     cpu_steps={} (idle_folded={}) | rsp_steps={} | rdp_lists={} (cmds={}) | sp_dmas={} | pi_dmas={} | audio_frames={} (rate={} Hz)",
            total.cpu_steps, total.idle_steps, total.rsp_steps, total.rdp_lists, total.rdp_cmds,
            total.sp_dmas, total.pi_dmas, audio_frames_total, m.audio_rate()
        );
        println!(
            "  Visuals:         non_black_frames={non_black_frames}/{frames_done}, distinct_non_black={distinct_non_black}, first_non_black={first_non_black:?}"
        );
    }
}
