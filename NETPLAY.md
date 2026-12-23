# Why rebuild an emulator for distributed play?

In a four-player race, the host sees a turn, a guest sees a pass and a plugin wants to save a clip. A delayed steering input can change all three. The console needs a way to correct the race while the room keeps talking.

Long Couch already supported rollback in a patched emulator. The browser host had to interpret frontend callbacks to decide if a frame had actually advanced. When a callback disappeared, retrying could run a frame twice. Waiting could lose a turn. The Rust rebuild gives the host direct control over the machine's next step, its saved state and the evidence that two copies agree.

## Six changes that matter

### 1. Give the host the clock

The host supplies a set of controllers and calls [step](sdk/room/rust-n64-adapter.mts). The core runs to an emulated boundary with a finite instruction budget. A display refresh, a camera frame or a slow video encoder cannot decide how many game ticks elapsed. A server can drive the same sequence headlessly. A browser can present only the completed output.

### 2. Separate the order of play from the order packets arrive

A room can distribute ordered controller rows. Each playing device runs its own machine. A spectator could instead receive video. The room can retain rows until peers have consumed them and adjust the host's lead using measured round-trip time and brief waits. Sustained stalls do not earn a bigger jitter allowance.

The N64 adapter also supports prediction. It repeats the last known control when a remote sample is missing and compares the eventual sample with the one it actually used. These are different host policies. The Long Couch room path tested during extraction uses ordered rows with zero adapter delay. The race example exercises prediction separately.

### 3. Make correcting a turn affordable

Keep a short ring of pre-step saves. [Page snapshots](cpu/src/pages.rs) share unchanged memory between saves. When a correction arrives, rewind to the first wrong frame, apply the accepted controls and replay to the head. The adapter presents audio and the picture after correction. [Tests](cpu/tests/pages_dirty.rs) exercise stores that must invalidate shared pages. A workload rewriting most of RAM can still make saves expensive.

### 4. Check agreement and let a guest rejoin

Startup checks can bind the initial memory comparison to input timing and enabled pack IDs. During play, a compact sync checksum gives the host an inexpensive comparison. A full RAM comparison is a separate, stronger check of memory. Neither covers everything on screen or establishes who sent the data.

For a reconnect, transfer a [versioned checkpoint](cpu/src/checkpoint.rs), the matching frame number, settings and the subsequent input history. [The reconnect test](sdk/room/rust-n64-adapter.test.mts) restores a second machine at frame 15, then compares the next eight steps and RAM. A local snapshot handle cannot be passed to another machine.

### 5. Let different devices do different amounts of presentation work

[The WebGL renderer](sdk/room/rust-rdp-webgl2.mts) can change local detail. [Software workers](sdk/room/rust-rdp-pool.mts) can split scanline work. Keep game-visible memory under the core's control. Let call quality react to local conditions independently. The target is matching gameplay state even when players see different picture detail. A slow device can still miss its frame budget.

### 6. Replay inputs, publish effects once

In the Long Couch SDK, a [bot provider](https://github.com/todd-g/longcouch-sdk/blob/main/docs/bots.md) records the pad chosen at the deadline. Reuse that pad during replay. Asking a worker to decide again can produce a different result. A reader replaces provisional observations when the machine rewinds. The room publishes only through a contiguous confirmed frame. [Plugins](https://github.com/todd-g/longcouch-sdk/blob/main/docs/plugins.md) can request a banner or clip without seeing a camera or writing game memory through their API.

## What the experiment establishes

Run `npm run demo` after `npm test`. The reference and guest use different software worker counts. Source inputs 10–12 arrive together with 13. With delay 2, input 10 should have applied at tick 12. The guest has taken one speculative step. The test requires one rollback, replay, confirmation, matching checksums after correction and identical final RAM. Change the withheld range or the delay to explore the boundary.

This is a controlled correctness experiment on one computer. It does not measure internet latency, physical input-to-display time, device compatibility or a speedup over the previous core.

## Comparing performance

Start with the [four-player benchmark](benchmark/README.md) for reproducible native timing and a browser recovery test. The older phone observations below are from different builds and workloads.

### What we saw on a phone

In December 2026 we tested two-player *Diddy Kong Racing* with a Mac host and a Samsung Android guest. These are historical Long Couch room measurements from before the standalone package release. The guest's target was 60 simulation ticks per second. A tick can advance the game without producing a new picture.

| Guest build | Simulation ticks/s |
| --- | ---: |
| Early Rust build | 51.0 |
| Long Couch's patched Mupen64Plus-Next with WebGL | 57.1 |
| Later Rust build with WebGL 2 on Ancient Lake | 60.0 |

The early Rust run illustrates why we measure both speed and agreement. The peers reported zero mismatches over 10,369 frames, yet the phone fell behind real time. Reading all 4 MiB of game RAM for a periodic sync check took 19.5–34.8 ms on that phone. At 60 Hz a whole tick has about 16.7 ms. The later run recorded 14,177 frames with zero reported mismatches or drops.

We didn't record enough detail to match the exact scene, input history, browser version, phone temperature and network conditions across all three runs. Several parts of the emulator changed between builds. These observations can't isolate the effect of any one change or predict performance on another phone. The Mupen result applies to our browser integration only.

### How to run a fair comparison

Start with the two Long Couch browser builds. Use the same physical devices, game revision, player count, starting scene, controller trace, output resolution, audio settings and network trace. Verify the same in-game milestones on each engine. Saves and memory layouts can differ across engines, so compare each engine's delayed run with its own on-time control.

1. **Can both players keep up?** Measure ticks per second, the share of ticks over budget and audible gaps per minute. Check that both players' views render correctly. Repeat with an active video call.
2. **How does steering feel?** Measure input to first visible response and the time spent restoring and replaying late inputs. Report median and 95th percentile separately. Label software-only timings if the measurement stops before the display.
3. **Do the machines agree?** Report checks performed, mismatches, failed corrections and time to catch up after reconnecting. Verify that each player's controls changed the game.

Warm up each build, alternate run order and repeat each case. Publish the revisions, device and browser versions, renderer settings, traces, sample counts and failed cases with the results. Keep commercial cartridges, saves and personal data out of reports.

### Other useful comparisons

- [Gopher64](https://github.com/gopher64/gopher64#netplay) supports peer-to-peer rollback. Compare recovery from late inputs under the same network conditions and keep native results separate from browser timings.
- [n64js](https://github.com/hulkholden/n64js) runs in the browser. Compare single-player pacing and time to the first playable scene on the same phone.
- [ares](https://github.com/ares-emulator/ares) focuses on accuracy and preservation. Use it to investigate differences in hardware behavior. Where possible, check disputed results against a real N64.
