# Four-player gameplay in Chrome

The browser comparison uses the engine Long Couch previously shipped as its baseline. These are measurements of four controller ports on one Mac. The [standalone benchmark](README.md) separately measures four browser instances and three native CPU interpreters.

The [recorded run](results/m2-max-gameplay.json) used LC64 `3121509`. The `engineSha256.lc64Wasm` field identifies the tested binary. Running the current checkout measures a newer build.

## What we compared

- **LC64** used the packaged Rust core, WebAssembly and WebGL 2.
- **Optimized Mupen** used Long Couch’s patched Mupen64Plus-Next browser build with rollback support. This is a different integration from stock EmulatorJS and the upstream native Mupen64Plus Core.
- **Kaillera Next** used the [upstream core archive](https://github.com/kwilson21/kaillera-next/tree/44648f3996c13b58ba2e9fa45e254a24afd38291/web/static/ejs/cores) in the same browser harness for Smash. Its lobby and network stack were outside the test.

All runs used headless Chrome 159 on macOS and an Apple M2 Max. The [per-run results](results/m2-max-gameplay.json) include build identifiers, binary checksums and timings. Each integration kept its own renderer and memory configuration. Times cover synchronous emulation steps and exclude bot decisions, GPU completion, display latency, calls and network transport.

## Ordinary gameplay

On December 25, 2026, four Hard CouchBots played each scene three times per build in rotated order. Each run measured 360 ticks paced at 60 Hz after all four players started moving. Bots reacted to their own machine. We verified repeatable inputs, player paths and final RAM within each build. Different engines can produce different paths.

| Scene | LC64 median / p95 | Optimized Mupen median / p95 | LC64 median time reduction |
| --- | ---: | ---: | ---: |
| Mario Kart 64 · Luigi Raceway | 2.92 / 10.36 ms | 5.25 / 6.83 ms | 44% |
| Diddy Kong Racing · Ancient Lake | 2.84 / 10.93 ms | 4.82 / 9.26 ms | 41% |
| GoldenEye 007 · Temple | 3.80 / 11.45 ms | 6.06 / 7.43 ms | 37% |
| Super Smash Bros. · Dream Land | 4.57 / 6.00 ms | 5.04 / 6.03 ms | 9% |

- **Typical ticks.** LC64 had the lower median across all four scenes. The Kaillera Next core measured 6.91 ms median and 8.10 ms p95 in Smash.
- **Heavy ticks.** LC64 beat optimized Mupen on p95 in Smash (6.00 ms vs 6.03 ms); optimized Mupen had the lower p95 in the other three scenes. Mean step time favored LC64 in Diddy Kong Racing, GoldenEye and Smash, and Mupen slightly in Mario Kart 64 (5.27 ms vs 5.34 ms). At 60 Hz, LC64 never exceeded the 16.67 ms budget in 4,320 steps (0/4,320) and optimized Mupen exceeded it once (1/4,320).
- **Variation.** Each column takes the middle of three per-run statistics. We used nearest-rank percentiles and calculated reductions before rounding for display. Runs were short and background load can vary.

## Late inputs in Smash

On December 25, 2026, we replayed one four-player Dream Land recording on all three engines. Each engine took the first, second and third position once across three rounds. Each round paired a control with a delayed replay starting from the same engine-specific state.

1. Play the same four recorded controllers on time for 360 measured ticks after 36 warm-up ticks.
2. Repeat with six interruptions. Hold one remote seat’s changed input for four ticks, then deliver the queued inputs in order. Rotate through the three remote seats.
3. Time each correction from the start of the release step through four replayed ticks and the next forward tick. Require six successful corrections, 24 replayed ticks and a final RAM digest matching that engine’s control.

| Browser build | Median correction | Over 16.67 ms | Final RAM matched control |
| --- | ---: | ---: | ---: |
| LC64 | 21.05 ms | 18 of 18 | 3 of 3 runs |
| Optimized Mupen | 26.43 ms | 18 of 18 | 3 of 3 runs |
| Kaillera Next core | 34.59 ms | 18 of 18 | 3 of 3 runs |

LC64 took about 20% less time than optimized Mupen and 39% less than the Kaillera Next core at the median (with worst-case corrections peaking at 25.05 ms vs 32.03 ms and 38.05 ms). All three typically needed more than one 60 Hz tick to recover. A correction can hitch even when the ordinary p95 looks comfortable.

The median pools 18 corrections per engine, repeating the same six interruptions in each round. These are simulated delays with no added input buffer. Predicted positions differed during the interruptions. We compared final memory against each engine’s own control because the engines store state differently.

## Scope and reproduction

These measurements came from a separate Long Couch test harness using private cartridges. This repository includes aggregate timings and correction samples. It omits cartridges, save states and controller recordings. The tests don’t establish a universal emulator ranking or predict sustained performance on phones.

For a repeatable test with the included game, [run the four-player browser race](README.md#run-in-a-browser) or [compare the native cores](README.md#compare-native-cores). For a live room, follow the [device and network protocol](../NETPLAY.md#how-to-run-a-fair-comparison).
