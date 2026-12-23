# Testing gameplay

Start with a known input history. A faster run is useful only if the machine still reaches the expected state.

## First experiment

From the root, install the [player toolchain](../README.md#build-from-source) and run `npm test`. This builds the machine and both guests, then checks the adapter. Run the race with different numbers of delayed inputs.

```sh
npm run demo -- 0
npm run demo -- 3
npm run demo -- 6
npm run demo -- 12
```

The [harness](../examples/late-input.mjs) steers the second driver in a four-driver MIPS program. One machine gets every pad immediately. The other misses the turn at source frame 10. It uses two software workers, holds back the requested number of inputs and then delivers the backlog.

| Inputs held | Expected replays | Why |
| --- | --- | --- |
| 0–2 | 0 | Two ticks of input delay cover the wait |
| 3 | 1 | Tick 12 already used the old stick |
| 6 | 4 | Replay from the first wrong tick |
| 12 | 10 | The largest delay accepted by this fixture |

The assertion checks rollback count, replay length, successful race start, checksums after recovery and all 4 MiB of final RAM. To investigate a failure, find the first differing tick, save the pad rows as numbers and compare a run with `fast: false` or `paged: false`. Change one setting at a time. For a new test include a control that would fail if the delayed input were discarded.

A host must track missing inputs beyond the adapter's recent confirmation window. Stop predicting before the oldest missing input falls outside `rollbackMax`. Wait for the missing rows or resync from a confirmed checkpoint. Never award a result just because an old gap aged out.

## Pick the right check

| Change | Run from repository root |
| --- | --- |
| Rust instructions or devices | `cargo test --manifest-path cpu/Cargo.toml --release --offline --locked` |
| Native and Wasm agreement | `node cpu/wasm-check.mjs` |
| Step, replay, audio, reconnect and worker contracts | `npm test` |
| One specific case after building | `node --test --test-name-pattern="rollback parity" sdk/room/rust-n64-adapter.test.mts` |
| Player or input changes | `npm run player`, then `npx playwright install chromium webkit` and `npm run test:browser` |
| Before submitting | `npm run verify` and the applicable browser checks |

Use `CHROME_CHANNEL=chrome npm run test:browser` to use installed Chrome alongside Playwright WebKit. The browser check verifies the ROM picker, bad input, canvas changes, pause and resume, restart, simulated standard and 8BitDo 64 controls, and no network requests. It loads the four-seat test cartridge from the harness. The standalone player ships without a game. It does not exercise a microphone, a physical controller, real cartridge compatibility or a live network.

`npm run verify` also packs and installs the npm archive and builds a separate Rust consumer from the extracted crate. An optional native timing benchmark is ignored by default. Some Rust tests only exercise private cartridges if explicitly supplied. Keep those files outside Git.

## Manual checks

Try the bundled race on desktop and a phone. Start, steer, pause, switch tabs, resume and restart. Try a controller disconnect and reconnect. For a local cartridge verify the first controllable scene, audio when enabled and continued play after a restart. Record OS, browser, device, revision, settings, input sequence, first failing tick and whether a second run reproduced it. Do not attach the cartridge or save data.

For an end-to-end bot, reader and plugin run, follow the [Long Couch SDK gameplay guide](https://github.com/todd-g/longcouch-sdk/blob/main/docs/gameplay.md#exercise-the-actual-game). That test installs the packages together and exercises an actual game memory reader.
