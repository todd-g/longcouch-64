# Long Couch 64

**[Play in your browser](https://lc64.longcouch.com/)** · [Four-player benchmark](benchmark/README.md#run-in-a-browser) · [Download for offline play](https://lc64.longcouch.com/longcouch-64.zip)

**A Rust N64 emulator for browser multiplayer.** Each device runs the game locally and exchanges controller inputs. Use LC64 on its own or pair it with the [Long Couch SDK](https://github.com/todd-g/longcouch-sdk).

**v0.1.0-alpha.1** · [Game compatibility](docs/compatibility.md) · [Report a bug](https://github.com/todd-g/longcouch-64/issues/new?template=bug.yml)

The standalone player takes a local ROM and one controller. The benchmark runs four copies of an included test game in one browser. For online rooms, pair the core with a multiplayer host.

## Why rebuild the emulator?

- **Browser access.** Join a game from a link without installing an emulator.
- **Older devices.** Keep gameplay responsive on phones and laptops by matching rendering work to each device.
- **Performance headroom.** At 60 Hz, each tick gets **16.7 ms**. Leave time for audio, video chat, clip recording and late inputs.
- **Precise timing.** Our patched [Mupen64Plus-Next](https://github.com/libretro/mupen64plus-libretro-nx) player relied on callbacks to detect progress. LC64 lets the host advance exactly one tick with `step`.
- **Recovery.** Replay a late turn or bring a disconnected player back into the match from a [checkpoint](NETPLAY.md#4-check-agreement-and-let-a-guest-rejoin).

[Six design decisions behind distributed play](NETPLAY.md)

## How LC64 adapts to each device

- **Footprint.** The full WebAssembly core is about **900 KiB** (~265 KiB over Brotli) with zero host imports, keeping startup compile time, instruction-cache pressure and browser memory low across worker threads.
- **Memory.** Rewind saves pool and share unchanged [4 KiB pages](cpu/src/pages.rs), coalesce contiguous restores and reuse batched [sync checksums](cpu/src/memory_digest.rs).
- **CPU and RSP.** LC64 [compiles hot VR4300 loops](cpu/src/vr4300_jit.rs) (including inline data-TLB lookup, indirect dispatch and pure-integer FPU) and [RSP vector microcode](cpu/src/rsp_jit.rs) to WebAssembly SIMD.
- **Worker threads.** The [software renderer](sdk/room/rust-rdp-pool.mts) splits the picture into horizontal bands across up to three Web Workers by default, with SIMD raster, TMEM and [VI scanout](cpu/src/vi.rs) paths.
- **GPU.** The [WebGL 2 renderer](sdk/room/rust-rdp-webgl2.mts) can drop from 2× to native resolution. The [adapter](sdk/room/rust-n64-adapter.mts) checks GPU load before simplifying textures and restores detail as load falls.
- **Video chat.** The SDK’s [camera controller](https://github.com/todd-g/longcouch-sdk/blob/main/sdk/play/camera.mjs) adjusts bitrate, resolution and frame rate per connection. Local game timing and dropped clip frames also inform camera quality.

## Benchmark results

**Four players in Chrome, January 1, 2027.** These results record LC64 [`3c724b2`](benchmark/GAMEPLAY.md). Against Long Couch’s optimized Mupen64Plus-Next browser build, LC64 took **25–48% less time on the median tick**, beat Mupen on **mean** step time in all four scenes and on **p95** in Diddy Kong Racing and Super Smash Bros. (Mupen had the lower p95 in Mario Kart 64 and GoldenEye 007), and had **0 over-budget ticks in 4,320 steps** (vs 3 for Mupen). Both ran at about 60 ticks/s.

| Game | LC64 median / p95 | Optimized Mupen median / p95 |
| --- | ---: | ---: |
| Mario Kart 64 | 2.43 / 7.74 ms | 4.62 / 5.99 ms |
| Diddy Kong Racing | 2.13 / 6.41 ms | 4.13 / 6.83 ms |
| GoldenEye 007 | 3.07 / 8.99 ms | 5.27 / 6.80 ms |
| Super Smash Bros. | 2.92 / 3.67 ms | 3.90 / 4.71 ms |

Lower is better. The p95 is the time within which 95% of ticks finished. Three rotated runs per scene on one M2 Max with four bots. [Browser results and test conditions](benchmark/GAMEPLAY.md)

- **Four players on phones (December 25, 2026 baseline, LC64 `f1e6b5d` / `82f9c38`).** Tested at matched 640 × 480 against Stock Mupen (EmulatorJS 4.2.3), Kaillera Next, N64Wasm and n64js (n64js in three games; skipped on Smash). On **Samsung Galaxy S21**, LC64 was the only engine to hold ~60 Hz simulation pace in all four games (**59.8–59.9 Hz**; lowest median and p95 in every scene, **0/720** over-budget ticks in Smash vs **263**, **248** and **302** of 720 in the other three). On **iPhone**, LC64, Stock Mupen, Kaillera Next and N64Wasm all held ~60 Hz; LC64 had lower medians than both Mupen builds in three games, while both Mupen builds had lower p95 in all four (and N64Wasm in three), with LC64 over budget on **42/720** ticks in Diddy Kong Racing and none elsewhere. Both phones matched **20/20** Mario Kart room recovery checks. [Phone tables and conditions](benchmark/GAMEPLAY.md#four-player-gameplay-on-phones)
- **Late inputs in Smash.** Median [four-tick correction](benchmark/GAMEPLAY.md#late-inputs-in-smash) took **14.14 ms** on LC64 (max 25.70 ms, **4 of 18** over the 16.67 ms budget), **22.00 ms** on optimized Mupen (18 of 18 over budget) and **31.66 ms** on the Kaillera Next core (18 of 18 over budget). LC64 was the only engine whose median correction stayed within a single 60 Hz frame.
- **Native CPU comparison.** In a separate [CPU-drawn race](benchmark/README.md#recorded-native-results) (interpreter-only on native; LC64’s Wasm JIT does not run here), median step time was **0.466 ms** for LC64, **0.413 ms** for Mupen64Plus Core and **0.661 ms** for Gopher64, with LC64 restoring snapshots in **0.015 ms p95** (vs 0.227 ms on Gopher64) and recovering in **2.010 ms p95** (vs 3.914 ms). All three produced identical pixels and driver records.
- **[Run the four-player test](benchmark/README.md#run-in-a-browser).** In Chrome and WebKit, all four LC64 instances matched the on-time control after 10 late inputs triggered 30 peer rollbacks and 120 replayed ticks per race, with single-worker correction steps finishing in **1.5 ms p95** (Chrome) and **2.0 ms p95** (WebKit) and four-peer delayed ticks finishing in **1.0 ms p95** in both browsers.

## Play before you build

- **Play now.** [Open the standalone player](https://lc64.longcouch.com/). Select **LOAD ROM** and choose a game on your device. No account or install required.
- **Play offline.** [Download the ZIP](https://lc64.longcouch.com/longcouch-64.zip), unzip it and open `index.html` in a browser with WebAssembly SIMD support. It includes the [matching source and licenses](https://lc64.longcouch.com/source.zip).
- **Controller.** Connect a USB or Bluetooth gamepad and press a button in the player tab. Standard gamepads and the 8BitDo 64 Bluetooth layout are recognized automatically. Expand the controller guide to pick a layout manually.
- **ROM formats.** Choose a local, uncompressed `.z64`, `.v64` or `.n64` file. It stays in the tab. No commercial games or firmware are included.
- **Cartridge limits.** The player uses 8 MiB of emulated RAM and WebGL 2 rendering (with silent software fallback). Some titles run slowly or halt. Saves disappear on restart.

## Install and build

**Alpha.** [Install from source or a local archive](docs/install.md). Registry publishing is disabled.

- **Rust** — `longcouch-64`. Run the CPU and devices with `cd cpu && cargo run --release --offline --locked -- 600`.
- **JavaScript** — `@longcouch/n64` for browsers and Node.js. [Parallel software rendering](docs/install.md) requires a cross-origin isolated page. Single-threaded rendering works without shared memory.

### Build from source

- Tested with Rust 1.88.0, Node 22.23.4, npm 10 and Zig 0.14.1.
- Set `ZIG` to the executable if it’s outside `PATH`.
- Use a POSIX shell. Skip the first two commands if you are already in the repository.

```sh
git clone https://github.com/todd-g/longcouch-64.git
cd longcouch-64
rustup target add wasm32-unknown-unknown
npm ci --ignore-scripts
npm run player
```

- Open `site/index.html` directly. Select **LOAD ROM** to open a local cartridge.
- Run `npm run demo` to compare on-time and delayed inputs in two instances. See the [testing guide](docs/testing.md) for the full suite.

## Where the console fits

- **Standalone.** Play offline or embed LC64 without an account, room server or SDK.
- **Multiplayer.** Follow the [SDK host guide](https://github.com/todd-g/longcouch-sdk/blob/main/docs/host.md) to connect seats, calls and game events.
- **Bots and plugins.** Run the [two-machine race](https://github.com/todd-g/longcouch-sdk/blob/main/docs/gameplay.md#exercise-the-actual-game) to see a bot drive and a plugin announce a confirmed pass.

## Contributing with coding agents

Agent-written and co-authored contributions are welcome.

- Start with [AGENTS.md](AGENTS.md) and the relevant [Linked Literate Programming decision](cpu/llp/0000-core.explainer.md). Source comments such as `@ref LLP 0001#d1` point to those decisions.
- Reproduce the issue, review the diff and run the [relevant checks](docs/testing.md).
- In your [pull request](CONTRIBUTING.md), include commands, results and any untested cases. Be ready to explain the change.

[GPL v3 license](LICENSE) · [Security](SECURITY.md) · [Upstream credits](cpu/NOTICES.md) · [Static hosting](docs/hosting.md)
