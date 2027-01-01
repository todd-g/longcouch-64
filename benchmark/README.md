# Four-player benchmarks

For LC64 versus Long Couch’s previous browser engine, Kaillera Next and other browser emulators on Mac and phones, see [four-player gameplay and late inputs](GAMEPLAY.md).

The two reproducible tests below use the included [Three Frames Late race](../sunset/four.c). The browser test asks whether four independent copies recover from late steering. The native test asks how long three CPU interpreters take to run the same game logic and draw the same pixels.

The [native results](results/m2-max-native.json) and [browser results](results/m2-max-browser.json) record LC64 `3c724b2` (January 1, 2027), including the tested binary’s `wasmSha256`. Run the tests below to measure your checkout.

## Run in a browser

Open the built `site/benchmark.html` directly. Keep the tab visible and select **Run benchmark**. The test includes the game and emulator. **Copy summary** copies the results without collecting device identifiers. It works offline without a ROM download, server, account or install. On a phone, use HTTPS if the file viewer blocks scripts. To share it, [build the player from a clean checkout](../docs/hosting.md) and serve the matching `site/source.zip` alongside `site/benchmark.html`. A secure context is needed for the final Web Crypto digest.

To build it, use the [player toolchain](../README.md#build-from-source). From the repository root run:

```sh
npm ci --ignore-scripts
npm run bench:web
```

For an automated check, install Playwright's browsers with `npx playwright install chromium webkit` and run `npm run bench:browser`. Set `CHROME_CHANNEL=chrome` for installed Chrome. This writes `benchmark/.cache/browser.json` and fails if the browsers finish with different memory.

### What happens in the tab

- Each of four Web Workers loads its own copy of the regular LC64 Wasm package. Each generates one player's inputs. The page routes those inputs to the others and displays the first copy's four-way split screen.
- The [controller](browser.mjs) runs two 240-tick races at a target of 60 Hz. First all inputs arrive on time. Then, starting at source tick 12 and every 24 ticks thereafter, it holds six inputs from one player. The sender rotates. The other three workers predict steering. Two ticks of input delay leave four ticks to correct per worker.
- The test checks the four drivers' positions and sync checksums whenever all four copies are confirmed. It expects 240 shared checks in the control and 200 in the delayed race. The forty speculative ticks are excluded. It requires 30 successful rollbacks and 120 replayed ticks, then compares each copy's 4 MiB of RAM byte for byte and checks the final digest against the control.
- Response time starts when the page sends the tick and ends when all four workers return. This includes local messaging and one picture transfer. It excludes the scheduled wait and drawing to the page. We drop the first 36 ticks from timings. A tick above 16.67 ms can miss the 60 Hz budget. This test doesn't measure real packet transport, input-to-display latency, phone heat, live calls or sound.

### Recorded browser results

Apple M2 Max, macOS, headless Chrome 159 and Playwright WebKit 27.2, one pair of races per browser (January 1, 2027, LC64 `3c724b2`). Both agreed on final memory. No delayed batches exceeded budget in these short runs. Small differences between the two runs can be noise. [Browser results](results/m2-max-browser.json)

| Browser | All four reply, on time p95 | All four reply, delayed run p95 | One correcting worker's step p95 |
| --- | ---: | ---: | ---: |
| Chrome | 0.7 ms | 1.0 ms | 1.5 ms |
| WebKit | 1.0 ms | 1.0 ms | 2.0 ms |

The last column selects just the steps that correct a prediction, including the new forward tick. There are only nine measured bursts per delayed race after warm-up. The first two columns include ordinary ticks, so the slowest corrections can fall above their 95th percentile.

## Compare native cores

Run from a source checkout on a little-endian machine. Tested on Apple Silicon with Node 22.23.4, Rust 1.100.1, Zig 0.14.1, Xcode command line tools, CMake 3.31.6, Git, Make, pkg-config, SDL2, libpng and FreeType. The native test uses a newer Rust toolchain than the Wasm player because Gopher64 requires it. Set `ZIG` to an absolute executable path if needed. The first build fetches and compiles pinned upstream sources and locked dependencies. Allow several GB of free space. There is no need to install the emulators.

```sh
rustup toolchain install 1.100.1 --profile minimal
RUSTUP_TOOLCHAIN=1.100.1 npm run bench
```

The [builder](build.mjs) keeps downloads, modified sources, test images and binaries inside the ignored `benchmark/.cache/` directory. Local Rust and system tool caches may also grow. Use a fresh cache after changing compiler, flags or architecture. The report is `benchmark/.cache/native.json`. Use `npm run bench:repeat` to time the last build again without the compilers or network. It verifies the stored artifact hashes. Run `npm run bench` after source changes. Run on an idle machine. Use `npm run test:bench` for the output and timing parser tests.

### Recorded native results

Apple M2 Max, Darwin 25.3.0, 8 MiB emulated RAM (January 1, 2027, LC64 `3c724b2`). Five trials per configuration, 240 ticks per trial, first 36 excluded from timings. Each configuration runs once in each position. Times are nearest-rank percentiles over the pooled samples, with no outliers removed. [All timings, revisions and fixture hashes](results/m2-max-native.json)

| Native interpreter | Forward median | Forward p95 | Save p95 | Restore p95 | Four-tick recovery p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long Couch 64 | 0.466 ms | 0.506 ms | 0.010 ms | 0.015 ms | 2.010 ms |
| Mupen64Plus Core | 0.413 ms | 0.444 ms | — | — | — |
| Gopher64 | 0.661 ms | 0.700 ms | 0.300 ms | 0.227 ms | 3.914 ms |

Mupen64Plus Core had the lower forward step time here (`0.413 ms` median / `0.444 ms` p95 vs LC64’s `0.466 ms` / `0.506 ms`; on native, LC64 runs its Rust interpreter without the WebAssembly JIT, compiled here with Rust 1.88.0 while Gopher64 used Rust 1.100.1). Against Gopher64 (the other runner with same-process rewind), LC64 had faster single-snapshot saves (`0.010 ms` p95 vs `0.300 ms`), faster single-snapshot restores (`0.015 ms` p95 vs `0.227 ms`) and lower four-tick recovery time (`2.010 ms` p95 vs `3.914 ms`). All three produced identical driver records and pixels across the full trace. This is one silent, CPU-drawn game. Renderer-heavy titles, hardware accuracy, compiled CPU backends and full application performance are separate questions.

### How the comparison works

[The guest](guest.c) reuses the four-seat simulation, traffic, scoring and software drawing code. All three engines execute the same big-endian MIPS program. It supplies scripted pads directly to the game and writes VI_CURRENT once per completed frame instead of waiting for video interrupts. Boot and display pacing are excluded. Inputs change steering every 12 ticks and stagger boosts across seats. Every accepted tick must match the LC64 forward reference across 256 bytes of driver records and all 38,400 bytes of the 160 × 120 framebuffer. The [verifier](metrics.mjs) independently checks steering, boost, race state and tick count. Output copying, file I/O and assertions are outside each timed interval.

- [LC64](lc64.rs) loads the cartridge into a temporary copy of the native core. Its test hook ends a step on the guest marker. Recovery uses `save_pages` and `restore_pages`.
- [Mupen64Plus Core](https://github.com/mupen64plus/mupen64plus-core/tree/eb403312affbf1e17ad3338367e9a998b2dc90a0) uses the cached interpreter, dummy plugins and a test loader in the boot path. The [marker callback](mupen-tick.h) records elapsed time between ticks. This is upstream native Mupen64Plus Core. Long Couch's older patched Mupen64Plus-Next browser build is a different integration. Dashes mean the native runner doesn't implement same-process rewind at the marker. Disk savestate time would answer a different question.
- [Gopher64](https://github.com/gopher64/gopher64/tree/de483db784f16e143863b536916545401de162f3) starts at the same entry point with its CPU, memory and cache emulation. The [runner](gopher.rs) reads dirty cache lines without flushing them. The headless build skips GPU synchronization when there is no RDP instance. Recovery uses `Device::clone_state` in both directions with reusable buffers. Neither Rust runner includes frontend, GPU state, network protocol or video capture.

For the [recovery trial](shared.rs), each Rust runner retains five recent snapshots and injects four wrong turns for player two every 12 ticks. We require the speculative position to differ from the corrected position. Recovery sums the time to restore the first snapshot, execute four accepted ticks and replace the three intervening snapshots. It excludes work already spent on wrong predictions. Each engine contributes 1,020 measured forward ticks. Each Rust runner contributes 935 measured saves and 85 recoveries. Snapshot formats and the amount of hardware modeled differ.

For a full room study, see the [device and network protocol](../NETPLAY.md#how-to-run-a-fair-comparison). Keep results for physical devices, browser workers and native interpreters separate.
