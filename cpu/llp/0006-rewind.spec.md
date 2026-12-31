# LLP 0006 · Rewind and portable state

### D1

[Page snapshots](../src/pages.rs) reuse unchanged pages via pooled flat `SparsePages` tables (recycled `Vec<Option<Page>>` populated in a single sequential pass directly into pre-reserved spare capacity to avoid redundant `Rc::clone`+`Page::drop` churn on mutated pages, with batched single-borrow `PAGE_POOL` recycling on drop and 4 MiB warm pool capacity `MAX_POOL_PAGES = 1024`), switch from `Sparse` to pooled contiguous `DenseRam` at `>= 62.5%` dirty pages with `>= 25%` hysteresis while already `Dense` (avoiding `Dense <-> capture_scan` thrash on 8 MiB rings), skip already-proven-zero 64-byte prefixes via the shared `first_nonzero_chunk64_from` SIMD scanner (`blank`/`blank_from`/`copy_if_nonzero`), and coalesce contiguous zero or dirty runs on restore. Every writer, including DMA and generated code, must report dirty pages. Incremental `sync_hash` updates (including pre-mixed cached page hashes `premix64`/`mix64_premixed`, batched multi-page scalar+SIMD128 hashing, and all-zero page fast paths in [memory_digest](../src/memory_digest.rs)) must remain 100% bit-exact with `sync_hash_scratch`. Compare a restore with a full copy across a page boundary.

### D2

Reuse a candidate page only when its bytes agree. A checksum match alone permits collisions. A missed dirty page bypasses even this comparison.

### D3

[The checkpoint codec](../src/checkpoint.rs) defines the layout. Cartridge format 14 includes processor, device, TLB and graphics state, the held display list end and 4 or 8 MiB of RAM. Other machine kinds have their own layouts. [SI](../src/si.rs) keeps `STATE_BYTES = 88` compatible with existing format 14 checkpoints by packing cartridge-only 4-bit Rumble Pak attachment and motor masks into previously unused high bits (`16..19` and `20..23`) of `word(8)` (zero by default; rejected on non-cartridge formats and when a motor bit is set without its pak bit). Change the version when changing saved state, document compatibility, and test rejection as well as a round trip.

Use the same emulator build on all peers. The [cartridge timing change](0005-devices.spec.md#d2) keeps the V14 byte layout but changes interrupt scheduling. Earlier decoders reject in-flight SI transfers with more than 32 steps remaining, and earlier builds can diverge on later inputs even if a checkpoint loads.

### D4

A checkpoint checksum detects accidental corruption. The host must decide whose checkpoints to accept and verify content and settings. After recovery compare with a control that received the same inputs on time.

### D5

Write host patches at frame boundaries through `oc_patch_ram`. A changed byte must reach page saves, sync hashes and instruction decoding, including both pages of an unaligned halfword. Invalidate generated CPU code when a cached code page changes. Repeating an identical write must leave the caches warm. Verify with the host patch tests in pages_dirty.rs and rust-n64-adapter.test.mts. A restored guest with cold caches must agree with the running host after executing patched instructions.

### D6

Sequential rewind restores through `restore_pages` may restore only the union of pages dirtied since the target snapshot epoch (`DirtyHistory`), preserving decoded instruction pages, page digest hashes, RSP IMEM LRU entries (invalidating on IMEM mismatch), `RdpScratch` allocations, copy-on-write TMEM, and unaffected CPU JIT state across unmodified pages. Internal opaque `PageSnapshot` restores (`trusted_internal`) may skip redundant FlashRAM zero-scans already validated at creation, while external `restore` / `restore_checkpoint` bytes always run full validation. Any modified page in the delta mask must clear its `code_clean` bit, bump `jit_epoch` when overlapping `jit_watched`, mark `digest_dirty`, and detach CPU JIT whenever `COP0.FR` changes or an active/pending JIT code page's live instructions no longer match its compiled hash (keeping the active module attached when an overlapping delta page still has identical compiled instruction bytes); non-contiguous restores fall back to a full RAM copy and full cache invalidation. Restore-driven JIT invalidation may preserve the last compiled plan and re-offer it at the next frame start only if its live RAM hash and execution mode still match. An unrelated restore must preserve pending code invalidations until the JIT checks the active pages.
