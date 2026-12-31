# LLP 0005 · Devices and startup

### D1

[Cartridge startup](../src/cartridge.rs) initializes machine state without distributing console firmware. Check the selected memory size and boot variant. Unused PI register slots `0x0460_0034..=0x0460_003C` read as zero and ignore writes. Use original instruction fixtures in shared tests. The standalone player waits for a local ROM before it compiles Wasm or starts a machine. Test games belong in the harness.

Aligned 1, 2, 4 and 8-byte CPU stores to read-only cartridge ROM (`0x1000_0000..0x1FC0_0000`) drop without faulting and leave ROM bytes unchanged, matching RDRAM-to-ROM PI DMA. Non-FlashRAM SRAM (`0x0800_0000..0x0800_8000`) accepts aligned 1, 2, 4 and 8-byte CPU loads and stores. `PI_RD_LEN` and `PI_WR_LEN` mask writes to their 24-bit hardware width (`(value & 0x00FF_FFFF) + 1`), matching `PI_DRAM` and `PI_CART` alignment/width masking. PI DMA from unmapped PI Domain 1 Address 3 (`0x1FD0_0000..0x8000_0000`) fills RDRAM with PI open bus and marks dirty pages. DMA writes there drop. Partial loads and stores (LWL, LWR, LDL, LDR, SWL, SWR, SDL and SDR) in unmapped RDRAM (`ram.len()..0x03F0_0000`) read zero and drop writes silently like aligned accesses, while partial accesses outside RDRAM space (`>= 0x03F0_0000`) still fault explicitly. The model omits the transient PI write latch and IO_BUSY timing. Unmapped stores outside ROM, SRAM, FlashRAM and locked PIF ROM still fault explicitly. Guest CPU reads from cartridge FlashRAM (`0x0800_0000..0x1000_0000`) execute hardware status-latch and open-bus side effects, while host peeks remain side-effect-free. EEPROM detection honors the N64brew Advanced Homebrew ROM Header (`"ED"` + save nibble) alongside the 20-entry commercial 16 Kbit table.

### D2

Test all four controller ports independently through [SI](../src/si.rs). Check neutral, press, release and both signs of a stick. Verify the guest sees the right port after restore.

Cartridge SI DMA transfers that invoke PIF command handling (`PIF_WR64B` with a non-zero control byte or Joybus `PIF_RD64B`) complete after `CART_DMA_STEPS` (`1152`) emulated steps to allow guest OS threads to yield before the SI interrupt fires. Non-cartridge machines and raw non-Joybus transfers keep `DMA_STEPS` (`32`). This fixed delay approximates device latency. A saved read no longer records whether it was raw, so restore accepts either cartridge read duration. A pending write retains its control byte and has a mode-specific bound. Direct CPU loads and stores to PIF RAM both decode the 2 KiB mirrors across `0x1FC0_0000..0x1FD0_0000` (`(p & 0x7FF) >= 0x7C0`) and serialize any pending SI DMA; direct writes to the PIF control byte latch `raw_read = (control & 1 == 0)` consistently with `PIF_WR64B`, so a subsequent `PIF_RD64B` after a non-Joybus command (such as a CIC-6105 challenge) reads PIF RAM without running Joybus.

### D3

[Audio timing](../src/ai.rs) derives the reported PCM sample rate from the cartridge TV region's hardware VI master clock (`49_656_530 Hz` PAL, `48_681_812 Hz` NTSC, `48_628_316 Hz` MPAL; default NTSC without a PAL/MPAL header). Because both VI scanlines and AI sample periods (`dacrate + 1`) clock in VI master ticks, the checkpointed DMA schedule and V14 state layout remain unchanged across regions. Guest reads of `AI_STATUS` return the status register; guest reads of the other AI registers (`AI_DRAM_ADDR`, `AI_LEN`, `AI_CONTROL`, `AI_DACRATE`, `AI_BITRATE`) mirror `AI_LEN`, matching N64 hardware. Host playback rate and muting must leave the emulated DMA schedule unchanged. Check FIFO completion and interrupts separately from listening tests.

### D4

The standalone player reads the first supported gamepad on port 1. After loading a ROM, the [on-screen controller](../../demo/index.html) shows each keyboard binding and reflects the resolved buttons and stick from keyboard, gamepad, mouse or touch. All buttons accept simultaneous pointers. Press anywhere in the analog well or drag to steer within its octagonal gate. The active pointer controls the stick until release. Keep brief taps for one emulated frame and clear input on pause or focus loss.

[The player](../../demo/controls.mjs) translates the right stick and J/L to the [adapter’s](../../sdk/room/rust-n64-adapter.mts) positive-left C axis. Test the resulting N64 button bits in both directions. Connection and status updates must work before loading a ROM and while paused.

Prefer the browser’s standard layout. For raw 8BitDo 64 Bluetooth input (vendor 2dc8, product 3019), use Start on button 11, L/R on 6/7, Z on 8 or 9, C on axes 2/5 and the D-pad hat on axis 9. The layout selector lets users override detection for the current tab. Test all eight hat directions and neutral.

### D5

Cartridge [SI](../src/si.rs) supports deterministic per-port Rumble Pak attachment on Joybus channels `0..3` (default mask `0`, preserving no-pak status `0x02` and inverted bad CRCs). Attached ports report status `[0x05, 0x00, 0x01]`, return `0x80` bytes with valid `data_crc` for probe reads in `0x8000..0x9000` (and `0x00` elsewhere), acknowledge writes with valid `data_crc`, and latch the motor bit only on writes to `0xC000..0xD000` (`data[2] & 1`). Clearing a port's attachment bit clears its motor bit. Verify unit and cartridge Joybus round trips alongside rollback and checkpoint restores.

### D6

The RDP finishes a list the moment it arrives, so `SYNC_FULL` raises the DP interrupt at once. A game can depend on drawing taking time. Donkey Kong 64 (`DO`) counts the screen refreshes its last frame took, divides by that count, and enables the divide-by-zero trap itself; the first frames after a load have little to compute, finish inside one refresh, and stop the game on a black screen. Rayman 2 (`Y2`) tags per-frame inline texture sub-display lists with its VI refresh counter (`vi_count`); when `SYNC_FULL` completes instantaneously inside the same refresh, the next frame sees an unchanged `vi_count`, matches `tex->last_frame_id`, and overwrites an inline texture sub-DL into a 2-node GBI cycle that overflows the RSP's 18-deep F3DEX display-list stack and collapses 3D geometry.

[`min_draw_steps`](../src/cartridge.rs) lists such games by header code (`DO`, `Y2`) with the fewest steps a frame of drawing may take: one whole refresh (`820_000` NTSC / `1_000_000` PAL), counted from the first list after the last DP interrupt. An interrupt due sooner waits, and one due later is not delayed. This is a floor, not a model of RDP speed. Every other game has no floor and keeps its timing. Add a game only after finding the division or wait that needs it.

The wait is machine state: checkpoints carry it in the word after the held `DPC_END`, which is zero for every other game, and a game without a floor refuses a checkpoint that has one. Fast paths clock a whole span at once, so in a listed game a span ends before the RSP writes `DPC_END` or `DPC_STATUS`, before a DMA lands in IMEM (it may bring such a write), and before a waiting interrupt rises. [The tests](../tests/min_draw_steps.rs) compare folded, queued and checkpointed runs with single steps.
