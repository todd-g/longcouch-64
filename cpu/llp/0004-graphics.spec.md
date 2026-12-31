# LLP 0004 · Graphics and guest state

### D1

The [software RDP](../src/rdp.rs) is the reference for drawing into emulated memory. The browser also offers workers and WebGL2. Exercise the chosen backend explicitly and record its settings.

### D2

Mark every modified memory page. A missed write can vanish on rewind even when the live picture looks right.

### D3

Use a small command stream with expected pixels from a documented reference. Resolve differences against hardware evidence where possible.

### D4

Coverage and depth depend on hidden RDRAM bits. Preserve them alongside the visible data during save and restore.

### D5

Derive noise from deterministic state, including the primitive count. Restoring midway through a list must reproduce the next draw.

### D6

Report unsupported drawing modes explicitly. Keep the RDP state needed by the next command, including copy-on-write texture memory (`Arc<[u16; 2048]>`) and trailing partial hidden-bit pages, through rollback and checkpoint recovery. Any cached pre-decoded RGBA16 TLUT (`Ctx::tlut_rgba16` / `tlut_pal_uniform`) is transient scratch and must be invalidated whenever upper TMEM (`0x400..0x800`) is modified by `LoadTLUT`/`LoadTile`/`LoadBlock`, parallel TMEM patches/init packets, or snapshot restores, falling back to exact per-slot TMEM reads for non-uniform banks.

### D7

Test the combiner's level-of-detail fraction in single-cycle mode separately from two-cycle drawing.

### D8

A frozen display processor holds the end of the submitted list. Clearing FREEZE runs the pending work. Preserve the held end across a checkpoint and check that the list runs once. See [the regression](../tests/rdp_freeze.rs).

### D9

The WebGL2 RDP backend coalesces adjacent batches on the same color target into one ring slot and defers aliased Z-buffer `Fill_Rectangle` clears until a depth target is bound, while caching immutable `(color, depth)` FBO handles per color target (sharing existing color textures and depth renderbuffers without mutating `DEPTH_ATTACHMENT` on split-screen Z-buffer switches; both attachments of a pair always have the same height, because WebGL2 drops every draw into a mismatched one, so a color target grows to its shared Z-buffer's height while `validRows` keeps the rows really drawn), keeping the active FBO bound across non-depth passes (`DEPTH_TEST` disabled and `depthMask(false)`), packing primitive rows and scanline vertices losslessly (12 bytes/vertex, 240-byte primitive rows), coalescing equivalent pipeline/depth states, discarding only fully retired depth attachments via `invalidateFramebuffer`, and reusing verified triangle geometry runs only when full geometry, vertex offsets, and clipping match. Untextured primitives (`!COPY` and neither `TEXEL0` nor `TEXEL1` sampled, or Live Portrait overrides) skip TMEM and tile-set staging/upload. Flush queued draws before color-target changes, depth-target switches or clears after depth-using draws, color clears, framebuffer-to-TMEM reads, surface invalidation, quality-tier changes, and presentation; discard queued draws on `invalidateAll` so rollback and checkpoint restores never leak stale geometry. Flush the remaining draws before presenting the corrected frame. Keep exact scissor-bounded target heights (`batch_rows`) without inflating past the scissor window, and track host RDRAM writes to closed GPU presentation targets across the full VI-presentable span (including bounded bottom overscan up to 240p) via `DirtyPages::gpu_written` so `presentFboIfFresh` rejects host-invalidated or out-of-bounds closest targets cleanly without falling through to earlier buffers (matching an interlaced frame by half the VI width, whose fields step two rows at a time; enforcing strict zero-slack per-row opaque coverage on host-invalidated targets until full-height coverage is restored, requiring full viewport opaque coverage after `invalidateAll()` resets, and allowing symmetric bottom overscan on fresh non-invalidated targets). In GPU mode a display batch that closes without a guest read is drawn by WebGL2 only: its pixels never reach RDRAM, hidden bits, or TMEM, and that stale memory is the machine's state. A CPU or DMA read—or a texture load not handled by GPU-side open-target `PKT_FB_TO_TMEM`—that overlaps the open batch replays that batch on the software RDP first, with one exception: a texture load in GPU mode that overlaps only the open depth target (not the open color target) closes the GPU batch cleanly without host software replay because aliased GPU depth clears never materialize RDRAM. An RGBA5551 texture load overlapping the open color target stays on the GPU via a deterministic `PKT_FB_TO_TMEM` (replayed via `tmem::load` if a later readback cancels that batch), and a read of memory from a closed batch returns the stale bytes. Back-to-back TMEM loads (`LoadTile`/`LoadBlock`/`LoadTLUT`) defer and coalesce their `PKT_TMEM_PATCH` deltas via a 4-word dirty bitset flushed before the next draw or `PKT_FB_TO_TMEM` without bridging across live `PKT_FB_TO_TMEM` regions, preserving the exact wire packet format. The queue holds no machine state at a frame boundary: clearing it there must not change any later `sync_digest()`. `sync_digest()`, `digest()`, `write_checkpoint()`, snapshots, and `vi_scan_now()` read RDRAM as it is and never rasterize. A texture load from a closed GPU target always performs the software load and may add a display-only `PKT_FB_TO_TMEM` hint that host replay skips; batch cut points depend only on guest state. Every peer in a room runs the same RDP backend; a game that needs framebuffer or depth readback runs on the software RDP. Every change touching CPU, RSP, RDP, WebGL2, or the adapter—whether performance or visual accuracy—must gate on real-game browser timing (p50/p95 step time and GPU FBO present rate) alongside synthetic microbenchmarks before landing on `main`.

### D10

The [standalone player](../../demo/index.html) scales the active video window to a 4:3 display, including when a game uses a smaller window. A 640 × 237 field and a 320 × 240 frame can fill the same TV screen. Preserve the raw canvas resolution for emulation and scale only its presentation. The [browser checks](../../scripts/browser.mjs) exercise both sizes.

In flexible (cartridge) interlaced mode (`VI_V_SYNC` non-zero and even, with `VI_CTRL.SERRATE` bit 6 set), [VI reads](../src/vi.rs) of `VI_V_CURRENT` expose alternating field parity in bit 0 (`(v_current & !1) | (fields & 1)`) so guest `osViGetCurrentField()` alternates even/odd fields cleanly without changing `ViState` or the V14 checkpoint wire layout (stored `v_current` remains even).
