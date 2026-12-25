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

- **Footprint.** The full WebAssembly core is about **1.0 MiB** (~250 KiB over Brotli) with zero host imports, keeping startup compile time, instruction-cache pressure and browser memory low across worker threads.
- **Memory.** Rewind saves pool and share unchanged [4 KiB pages](cpu/src/pages.rs), coalesce contiguous restores and reuse batched [sync checksums](cpu/src/memory_digest.rs).
- **CPU and RSP.** LC64 [compiles hot VR4300 loops](cpu/src/vr4300_jit.rs) (including inline data-TLB lookup, indirect dispatch and pure-integer FPU) and [RSP vector microcode](cpu/src/rsp_jit.rs) to WebAssembly SIMD.
- **Worker threads.** The [software renderer](sdk/room/rust-rdp-pool.mts) splits the picture into horizontal bands across up to three Web Workers by default, with SIMD raster, TMEM and [VI scanout](cpu/src/vi.rs) paths.
- **GPU.** The [WebGL 2 renderer](sdk/room/rust-rdp-webgl2.mts) can drop from 2× to native resolution. The [adapter](sdk/room/rust-n64-adapter.mts) checks GPU load before simplifying textures and restores detail as load falls.
- **Video chat.** The SDK’s [camera controller](https://github.com/todd-g/longcouch-sdk/blob/main/sdk/play/camera.mjs) adjusts bitrate, resolution and frame rate per connection. Local game timing and dropped clip frames also inform camera quality.

## Benchmark results

**Four players in Chrome, December 25, 2026.** These results record LC64 [`3121509`](benchmark/GAMEPLAY.md). Against Long Couch’s optimized Mupen64Plus-Next browser build, LC64 took **9–44% less time on the median tick**, was about level on p95 in Smash (Mupen had the lower p95 in the other three games), and had **0 over-budget ticks in 4,320 steps**. Both ran at about 60 ticks/s.

| Game | LC64 median / p95 | Optimized Mupen median / p95 |
| --- | ---: | ---: |
| Mario Kart 64 | 2.92 / 10.36 ms | 5.25 / 6.84 ms |
| Diddy Kong Racing | 2.84 / 10.93 ms | 4.81 / 9.26 ms |
| GoldenEye 007 | 3.79 / 11.45 ms | 6.06 / 7.43 ms |
| Super Smash Bros. | 4.57 / 6.00 ms | 5.04 / 6.03 ms |

Lower is better. The p95 is the time within which 95% of ticks finished. Three rotated runs per scene on one M2 Max with four bots. [Browser results and test conditions](benchmark/GAMEPLAY.md)

- **Four-player phones (matched 640 × 480).** On a **Samsung Galaxy S21 (`SM-G991U`)** across the same four games against Stock Mupen64Plus-Next (EmulatorJS 4.2.3), Kaillera Next, N64Wasm and n64js, LC64 (`f9fd5cf`, locked at 2×) was the **only engine to hold ~60 Hz in all four games** (`59.8–59.9 Hz`), with the lowest median and lowest p95 in every scene—including **`9.07 / 12.08 ms`** and **0/720 over-budget ticks** in Super Smash Bros. (vs `35.4 Hz` / `92.78 ms` p95 on Kaillera Next and `34.5 Hz` / `113.01 ms` p95 on Stock Mupen). On **iPhone**, LC64 held **`59.9–60.0 Hz`** across all four games (`0/720` over-budget ticks in Mario Kart 64, GoldenEye 007 and Smash), though Stock Mupen, Kaillera Next and N64Wasm had lower p95 on iPhone in several scenes. Both phones matched **20/20** Mario Kart room recovery checks. [Full phone tables and conditions](benchmark/GAMEPLAY.md#four-player-gameplay-on-phones)
- **Late inputs in Smash.** Median [four-tick correction](benchmark/GAMEPLAY.md#late-inputs-in-smash) took **21.02 ms** on LC64 (max 25.05 ms), **26.40 ms** on optimized Mupen and **34.57 ms** on the Kaillera Next core. Every correction exceeded the 16.67 ms budget (18 of 18 per engine).
- **Native CPU comparison.** In a separate [CPU-drawn race](benchmark/README.md#recorded-native-results), median step time was **0.407 ms** for LC64, **0.402 ms** for Mupen64Plus Core and **0.646 ms** for Gopher64, with LC64 restoring snapshots in **0.013 ms p95** (vs 0.247 ms on Gopher64) and recovering in **2.123 ms p95** (vs 3.672 ms). All three produced identical pixels and driver records.
- **[Run the four-player test](benchmark/README.md#run-in-a-browser).** In Chrome and WebKit, all four LC64 instances matched the on-time control after 10 late inputs triggered 30 peer rollbacks and 120 replayed ticks per race, with single-worker correction steps finishing in **7.5 ms p95** (Chrome) and **7.0 ms p95** (WebKit).

## Play before you build

- **Play now.** [Open the standalone player](https://lc64.longcouch.com/). Select **LOAD ROM** and choose a game on your device. No account or install required.
- **Play offline.** [Download the ZIP](https://lc64.longcouch.com/longcouch-64.zip), unzip it and open `index.html` in a browser with WebAssembly SIMD support. It includes the [matching source and licenses](https://lc64.longcouch.com/source.zip).
- **Controller.** Connect a USB or Bluetooth gamepad and press a button in the player tab. Standard gamepads and the 8BitDo 64 Bluetooth layout are recognized automatically. Expand the controller guide to pick a layout manually.
- **ROM formats.** Choose a local, uncompressed `.z64`, `.v64` or `.n64` file. It stays in the tab. No commercial games or firmware are included.
- **Cartridge limits.** The player uses 8 MiB of emulated RAM and software rendering. Some titles run slowly or halt. Saves disappear on restart.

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
