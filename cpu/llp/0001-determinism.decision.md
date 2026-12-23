# LLP 0001 · What must agree across machines

### D1

Compute emulated arithmetic with integer operations, including guest floating point. Host floating point can round differently across targets. See [COP1](../src/fpu.rs) and [generated CPU code](../src/vr4300_jit.rs). Display and audio delivery happen outside this guarantee.

### D2

Advance devices on simulated time. The host may pace calls to step. Wall time, worker completion order and display refresh must never decide a guest instruction result.

### D3

Report unsupported behavior explicitly. A guessed success can hide the first divergent instruction until a much later checkpoint.

### D4

Compare accelerated execution against a reference path with the same initial state and input history. Test the boundary where the shortcut must stop. Include byte agreement and first divergence in a performance report.

### D5

The crate has no runtime Cargo dependencies. The Wasm interface and optimized paths use unsafe Rust. Explain lifetimes, aliasing, bounds and invalidation whenever those assumptions change.
