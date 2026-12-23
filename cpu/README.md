# Long Couch 64

The `longcouch-64` crate is a Rust N64 core with no Cargo dependencies. Build on the host or compile to WebAssembly. The parent project supplies a separate JavaScript adapter for controller inputs, rendering and audio delivery. The core needs no account, network connection or browser.

Run the synthetic program with `cargo run --release --locked --offline -- 600`. Run the test suite with `cargo test --release --locked --offline`. For the Wasm comparison install the wasm32-unknown-unknown Rust target and run `node wasm-check.mjs` from this directory. The Cargo config here sets SIMD and table export flags for the browser build.

```rust
use longcouch_64::program::{machine, script, BUDGET};

let mut core = machine();
let before = core.save_pages(None);
for pad in script(60) {
    core.step_frame(pad, BUDGET).unwrap();
}
core.restore_pages(&before).unwrap();
```

`program::machine` is a small diagnostic. For a cartridge use `cartridge::load` with a supported big-endian image and 4 or 8 MiB of memory. It starts after IPL3. For a static, big-endian MIPS executable see `elf`. Unsupported operations may halt. Timing follows emulated events and is not cycle accurate.

Keep a recent `PageSnapshot` to share unchanged pages with the next save. Use the sized checkpoint API for transfers between instances. Match build, content, frame and settings before restoring. Raw FFI pointers are internal to the adapter. See NOTICES.md for provenance.
