# Four-player gameplay in Chrome and on phones

The desktop browser comparison uses the engine Long Couch previously shipped as its baseline. The phone comparison tests LC64 against stock EmulatorJS, Kaillera Next, N64Wasm and n64js on real handheld hardware (Long Couch’s optimized Mupen build was not tested on phones). The [standalone benchmark](README.md) separately measures four browser instances and three native CPU interpreters.

The [desktop run](results/m2-max-gameplay.json) used LC64 `3c724b2` (January 1, 2027) and the [phone runs](results/phone-gameplay.json) remain from the December 25, 2026 baseline using LC64 `f1e6b5d` / `82f9c38` (`engineSha256.lc64Wasm`).

## What we compared

- **LC64** used the packaged Rust core, WebAssembly and WebGL 2.
- **Optimized Mupen** used Long Couch’s patched Mupen64Plus-Next browser build with rollback support. This is a different integration from stock EmulatorJS and the upstream native Mupen64Plus Core.
- **Kaillera Next** used the [upstream core archive](https://github.com/kwilson21/kaillera-next/tree/44648f3996c13b58ba2e9fa45e254a24afd38291/web/static/ejs/cores) in the same browser harness for Smash. Its lobby and network stack were outside the test.

All desktop runs used headless Chrome 159 on macOS and an Apple M2 Max. The [per-run results](results/m2-max-gameplay.json) include build identifiers, binary checksums and timings. Each integration kept its own renderer and memory configuration. Times cover synchronous emulation steps and exclude bot decisions, GPU completion, display latency, calls and network transport.

## Ordinary gameplay

On January 1, 2027, four Hard CouchBots played each scene three times per build in rotated order. Each run measured 360 ticks paced at 60 Hz after all four players started moving. Bots reacted to their own machine. We verified repeatable inputs, player paths and final RAM within each build. Different engines can produce different paths.

| Scene | LC64 median / p95 | Optimized Mupen median / p95 | LC64 median time reduction |
| --- | ---: | ---: | ---: |
| Mario Kart 64 · Luigi Raceway | 2.43 / 7.74 ms | 4.62 / 5.99 ms | 47% |
| Diddy Kong Racing · Ancient Lake | 2.13 / 6.41 ms | 4.13 / 6.83 ms | 48% |
| GoldenEye 007 · Temple | 3.07 / 8.99 ms | 5.27 / 6.80 ms | 42% |
| Super Smash Bros. · Dream Land | 2.92 / 3.67 ms | 3.90 / 4.71 ms | 25% |

- **Typical ticks.** LC64 had the lower median and lower mean across all four scenes (mean: 4.24 vs 4.50 ms in Mario Kart 64, 3.09 vs 4.18 ms in Diddy Kong Racing, 4.67 vs 5.67 ms in GoldenEye 007 and 2.99 vs 3.98 ms in Super Smash Bros.). The Kaillera Next core measured 6.50 ms median and 7.67 ms p95 in Smash.
- **Heavy ticks.** LC64 beat optimized Mupen on p95 in Diddy Kong Racing (6.41 ms vs 6.83 ms) and Super Smash Bros. (3.67 ms vs 4.71 ms), while optimized Mupen had the lower p95 in Mario Kart 64 (5.99 ms vs 7.74 ms) and GoldenEye 007 (6.80 ms vs 8.99 ms). At 60 Hz, LC64 never exceeded the 16.67 ms budget in 4,320 steps (0/4,320) and optimized Mupen exceeded it three times (3/4,320, all in GoldenEye).
- **Variation.** Each column takes the middle of three per-run statistics. We used nearest-rank percentiles and calculated reductions before rounding for display. Runs were short and background load can vary.

## Late inputs in Smash

On January 1, 2027, we replayed one four-player Dream Land recording on all three engines. Each engine took the first, second and third position once across three delayed replay rounds, verified against one on-time control per engine starting from the same engine-specific state.

1. Play the same four recorded controllers on time for 360 measured ticks after 36 warm-up ticks.
2. Repeat three times with six interruptions. Hold one remote seat’s changed input for four ticks, then deliver the queued inputs in order. Rotate through the three remote seats.
3. Time each correction from the start of the release step through four replayed ticks and the next forward tick. Require six successful corrections, 24 replayed ticks and a final RAM digest matching that engine’s control.

| Browser build | Median correction | Over 16.67 ms | Final RAM matched control |
| --- | ---: | ---: | ---: |
| LC64 | 14.14 ms | 4 of 18 | 3 of 3 runs |
| Optimized Mupen | 22.00 ms | 18 of 18 | 3 of 3 runs |
| Kaillera Next core | 31.66 ms | 18 of 18 | 3 of 3 runs |

LC64 took 36% less time than optimized Mupen and 55% less than the Kaillera Next core at the median (with worst-case corrections peaking at 25.70 ms vs 27.30 ms and 38.07 ms). LC64 was the only engine whose median four-tick correction fit inside a single 60 Hz tick (16.67 ms), completing 14 of 18 corrections within budget (all 12 in the first two rounds, and 2 of 6 in the third). Optimized Mupen and Kaillera Next exceeded the 16.67 ms budget on every correction (18 of 18 each).

The median pools 18 corrections per engine, repeating the same six interruptions in each round. These are simulated delays with no added input buffer. Predicted positions differed during the interruptions. We compared final memory against each engine’s own control because the engines store state differently.

## Four-player gameplay on phones

On December 25, 2026, we ran the same four four-player scenes on two phones using a five-engine browser harness in **matched 640 × 480** mode:

- **Samsung Galaxy S21 (`SM-G991U`)** in Android Chrome.
- **iPhone** in an iOS browser (iOS does not expose the device model string to browser JavaScript; phone OS and browser versions were not recorded).

### Engines compared on phones

- **LC64 (`f1e6b5d`)** — packaged Rust Wasm + WebGL 2 core, locked at 2× (`640 × 480`) with adaptive graphics turned off (`qualityTicks: [360, 0, 0]` on every pass).
- **Stock Mupen** — unmodified single-threaded EmulatorJS Mupen64Plus-Next 4.2.3 (`640 × 480` requested).
- **Kaillera Next** — upstream [Kaillera Next](https://github.com/kwilson21/kaillera-next/tree/44648f3996c13b58ba2e9fa45e254a24afd38291) patched Mupen browser core (`640 × 480` requested).
- **N64Wasm** — [N64Wasm](https://github.com/nbarkhina/N64Wasm/tree/bfac222f8a27287022844b47000328531834e9c1) with a 512 MiB heap. A step is one manual run-loop call with no independent VI frame counter.
- **n64js** — [n64js](https://github.com/hulkholden/n64js/tree/1bb89195e00fdbe542a414a5caf132132913e01b) JS CPU recompiler and WebGL 2 renderer. Omitted on Super Smash Bros. because it stalls before the four-player battle starts.

### Phone test design

Each game ran in **Standard** mode: shuffle the engine order once, run 360 timed ticks per engine at a 60 Hz target after warm-up and four-player movement verification, rest 45 seconds, then run the engines in reverse order (720 measured ticks per engine). Every verified pass replayed its own recorded inputs in a fresh frame and required matching inputs, player paths, final guest RAM and a `640 × 480` WebGL drawing buffer.

As in the desktop runs, times cover synchronous emulation steps and exclude bot decisions, deferred GPU completion, display latency, calls and network transport. No engine played audio: Stock Mupen and Kaillera Next ran with audio disabled, and the N64Wasm and n64js audio outputs were inactive; LC64 still prepared its audio samples inside each step.

Numbers below are the **mean of the two passes’ per-run medians, p95s and simulation rates (`Hz`)**, and the **sum** of steps over 16.67 ms across 720 ticks. Averaging two per-run p95 values can differ from a pooled p95; per-pass values, display dimensions and binary checksums are recorded in [phone-gameplay.json](results/phone-gameplay.json). `Hz` is simulation pace, not displayed frame rate: the loop catches up after a slow tick.

### Samsung Galaxy S21 (`SM-G991U`, matched 640 × 480)

| Scene | LC64 | Stock Mupen | Kaillera Next | N64Wasm | n64js |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mario Kart 64** | 7.54 / 21.71 ms · 59.8 Hz (263) | 13.15 / 75.83 ms · 42.4 Hz (227) | 13.44 / 27.93 ms · 53.9 Hz (285) | 11.96 / 453.47 ms · 7.1 Hz (336) | 25.17 / 76.18 ms · 24.2 Hz (560) |
| **Diddy Kong Racing** | 7.14 / 28.54 ms · 59.9 Hz (248) | 12.20 / 145.90 ms · 38.6 Hz (238) | 12.23 / 84.36 ms · 44.3 Hz (242)\* | 9.10 / 402.11 ms · 7.3 Hz (256) | 44.77 / 73.57 ms · 23.9 Hz (664) |
| **GoldenEye 007** | 7.19 / 23.70 ms · 59.8 Hz (302) | 16.64 / 27.82 ms · 49.6 Hz (355) | 35.85 / 47.96 ms · 27.6 Hz (657) | 10.40 / 374.66 ms · 13.5 Hz (293) | 67.83 / 81.77 ms · 14.3 Hz (711) |
| **Super Smash Bros.** | 9.07 / 12.08 ms · 59.9 Hz (0) | 15.20 / 113.01 ms · 34.5 Hz (205) | 18.11 / 92.78 ms · 35.4 Hz (584) | 220.09 / 238.47 ms · 5.5 Hz (664) | skipped |

Format: `median / p95 ms · Hz (over-budget ticks out of 720)`. \*Kaillera Next tripped the harness’s slowdown flag on Diddy Kong Racing (p95 at least 20% and 2 ms higher in the second pass: `+20.8%`, from `76.40 ms` to `92.32 ms`).

- **Simulation pace and percentiles.** Across all four games on Galaxy S21, LC64 was the only tested engine to hold ~60 Hz simulation pace (`59.8–59.9 Hz`) and recorded the lowest median and lowest p95 in every scene.
- **Over-budget ticks.** LC64 finished Super Smash Bros. with `0/720` over-budget ticks (`9.07 / 12.08 ms`, `1.4%` pass-to-pass p95 drift). In the other three games, LC64 still exceeded the 16.67 ms tick budget on **263/720** ticks in Mario Kart 64 (37%), **248/720** in Diddy Kong Racing (34%) and **302/720** in GoldenEye 007 (42%), and at least one slower-overall engine had fewer over-budget ticks in each (Stock Mupen 227 in Mario Kart 64, Stock 238 and Kaillera Next 242 in Diddy Kong Racing, N64Wasm 293 in GoldenEye 007).
- **Room checkpoint recovery.** After Mario Kart 64, LC64 matched **20 of 20** checkpoint memory checks across offsets 0, 1, 5, 20 and 40.

### iPhone (iOS browser, matched 640 × 480)

| Scene | LC64 | Stock Mupen | Kaillera Next | N64Wasm | n64js |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Mario Kart 64** | 2.85 / 9.66 ms · 59.9 Hz (0) | 4.20 / 5.47 ms · 59.9 Hz (0) | 3.86 / 4.79 ms · 59.9 Hz (0) | 2.67 / 20.23 ms · 59.9 Hz (96) | 7.19 / 21.37 ms · 59.8 Hz (149) |
| **Diddy Kong Racing** | 3.56 / 17.05 ms · 60.0 Hz (42) | 4.64 / 11.23 ms · 59.9 Hz (7) | 4.66 / 9.87 ms · 59.9 Hz (0) | 1.97 / 8.44 ms · 59.9 Hz (0) | 12.30 / 17.75 ms · 59.8 Hz (79) |
| **GoldenEye 007** | 3.05 / 10.25 ms · 60.0 Hz (0) | 5.07 / 6.72 ms · 59.9 Hz (0) | 8.40 / 10.09 ms · 59.9 Hz (0) | 4.16 / 9.17 ms · 59.9 Hz (3) | 31.35 / 43.41 ms · 30.4 Hz (700) |
| **Super Smash Bros.** | 4.52 / 5.82 ms · 59.9 Hz (0) | 4.39 / 5.29 ms · 59.9 Hz (0) | 4.35 / 5.17 ms · 59.9 Hz (0) | 2.95 / 3.47 ms · 60.0 Hz (0) | skipped |

- **Simulation pace and budgets.** LC64, Stock Mupen, Kaillera Next and N64Wasm all held `59.9–60.0 Hz` in every scene on iPhone. LC64 went over budget on **42/720** ticks in Diddy Kong Racing (`17.05 ms` p95, vs 7 for Stock Mupen and 0 for Kaillera Next and N64Wasm) and `0/720` in the other three games, and matched **20 of 20** Mario Kart room recovery checks.
- **Medians and p95.** LC64 had lower medians than Stock Mupen and Kaillera Next in Mario Kart 64, Diddy Kong Racing and GoldenEye 007 (and the lowest median overall in GoldenEye 007), while N64Wasm had the lowest median in Mario Kart 64, Diddy Kong Racing and Smash (with 96 over-budget ticks in Mario Kart 64). On p95, Stock Mupen and Kaillera Next were lower than LC64 in all four scenes, and N64Wasm was lower in three (all but Mario Kart 64). In Super Smash Bros., LC64 had the highest median and p95 of the four engines tested (`4.52 / 5.82 ms`), though all four finished with `0/720` over budget.
- **Interrupted iPhone runs.** One GoldenEye 007 run and one Diddy Kong Racing run stopped early on iPhone, each with Kaillera Next due to start next. We suspect iOS ended the tab, though the report records no crash or cause. Both were rerun in full; only complete, balanced two-pass runs are included above.

## Scope and reproduction

These measurements came from a separate Long Couch test harness using private cartridges. This repository includes aggregate timings, per-pass phone summaries and correction samples. It omits cartridges, save states and controller recordings. The tests don’t establish a universal emulator ranking or predict sustained thermal behavior beyond two mirrored passes.

For a repeatable test with the included game, [run the four-player browser race](README.md#run-in-a-browser) or [compare the native cores](README.md#compare-native-cores). For a live room, follow the [device and network protocol](../NETPLAY.md#how-to-run-a-fair-comparison).
