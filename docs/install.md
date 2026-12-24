# Install and iterate

## Rust only

Assume your app and the emulator checkout are siblings. Add the crate to your application's Cargo.toml.

```toml
[dependencies]
longcouch-64 = { path = "../longcouch-64/cpu" }
```

Copy [the replay program](../examples/replay.rs) into a new binary project's src/main.rs and run `cargo run --release --offline`. It steps 60 inputs, restores a saved machine, repeats them and checks the digest. There are no external Cargo dependencies. The [crate guide](../cpu/README.md) covers diagnostic, ELF and cartridge entry points.

For a local hardware change, run the smallest relevant test under [cpu/tests](../cpu/tests) before rerunning the full suite. Rebuilding your app picks up changes to the path dependency automatically.

## JavaScript without a Rust toolchain

Given the npm tarball, install it into the consuming app. This local alpha is not available by registry name.

```sh
npm install ../longcouch-64/longcouch-n64-0.1.0-alpha.1.tgz
```

Save this as `first-frame.mjs`. Supply a compatible **big-endian** cartridge. Only the standalone player converts swapped byte orders.

```js
import { readFileSync } from 'node:fs';
import { openRustN64Machine, ZERO_INPUT } from '@longcouch/n64';

const wasm = readFileSync(new URL(import.meta.resolve('@longcouch/n64/core.wasm')));
const machine = await openRustN64Machine({
  wasm, rom: readFileSync(process.argv[2]), gameId: 'local', contentId: 'my-test',
  activeSlots: [0], delay: 0, ramMiB: 8, rdpWorkers: 0, stepBudget: 32_000_000,
});
try {
  const result = machine.step({ pads: { 0: ZERO_INPUT } });
  console.log(result.frame, result.checkpointHash);
} finally {
  machine.close();
}
```

Run `node first-frame.mjs /path/to/cartridge.z64`. The [late-input example](../examples/late-input.mjs) shows a complete run with a fixture built from source.

Browser hosts can use a bundler, pass Wasm bytes or a compiled module, and supply a canvas and an audio sink. Start with `rdpWorkers: 0`. Parallel software rendering needs cross-origin isolation in the browser and an explicit URL to the packaged `@longcouch/n64/rdp-worker` when bundling relocates assets. Keep the worker, adapter and Wasm at the same version. [The player](../demo/player.mjs) shows input, pause and cleanup. Its embedded bytes are set by [the build](../scripts/site.mjs).

Once you can step the emulator, the [Long Couch SDK host guide](https://github.com/todd-g/longcouch-sdk/blob/main/docs/host.md) shows how to add multiplayer seats, calls and plugins.

## Make your own build

At the emulator root, after installing the Rust Wasm target and Node dependencies, run `npm pack`. This compiles the adapter and Rust library. Zig is only needed for the racing fixture. Use `npm run build` to update dist after adapter or core changes. Use `npm run guest` for changes under sunset. Run `npm run site` after either build and reload the page. The Rust Wasm build runs inside cpu so that its Cargo config supplies the SIMD and table flags.

For a shareable local build, create the archive again and reinstall it in the consumer. The automated package test uses a fresh temporary directory so linked files and cached dependencies cannot hide missing exports.
