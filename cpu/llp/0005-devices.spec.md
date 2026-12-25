# LLP 0005 · Devices and startup

### D1

[Cartridge startup](../src/cartridge.rs) initializes machine state without distributing console firmware. Check the selected memory size and boot variant. Use original instruction fixtures in shared tests. The standalone player waits for a local ROM before it compiles Wasm or starts a machine. Test games belong in the harness.

Aligned 1, 2, 4 and 8-byte CPU stores to read-only cartridge ROM (`0x1000_0000..0x1FC0_0000`) drop without faulting and leave ROM bytes unchanged, matching RDRAM-to-ROM PI DMA. PI DMA from unmapped PI Domain 1 Address 3 (`0x1FD0_0000..0x8000_0000`) fills RDRAM with PI open bus and marks dirty pages. DMA writes there drop. Partial stores (SWL, SWR, SDL and SDR) still fault outside RAM. The model omits the transient PI write latch and IO_BUSY timing. Unmapped stores outside ROM, SRAM, FlashRAM and locked PIF ROM still fault explicitly.

### D2

Test all four controller ports independently through [SI](../src/si.rs). Check neutral, press, release and both signs of a stick. Verify the guest sees the right port after restore.

Cartridge SI DMA transfers that invoke PIF command handling (`PIF_WR64B` with a non-zero control byte or Joybus `PIF_RD64B`) complete after `CART_DMA_STEPS` (`1152`) emulated steps to allow guest OS threads to yield before the SI interrupt fires. Non-cartridge machines and raw non-Joybus transfers keep `DMA_STEPS` (`32`). This fixed delay approximates device latency. A saved read no longer records whether it was raw, so restore accepts either cartridge read duration. A pending write retains its control byte and has a mode-specific bound.

### D3

[Audio timing](../src/ai.rs) assumes the North American console clock. Host playback rate and muting must leave the emulated DMA schedule unchanged. Check FIFO completion and interrupts separately from listening tests.

### D4

The standalone player reads the first supported gamepad on port 1. After loading a ROM, the [on-screen controller](../../demo/index.html) shows each keyboard binding and reflects the resolved buttons and stick from keyboard, gamepad, mouse or touch. All buttons accept simultaneous pointers. Press anywhere in the analog well or drag to steer within its octagonal gate. The active pointer controls the stick until release. Keep brief taps for one emulated frame and clear input on pause or focus loss.

[The player](../../demo/controls.mjs) translates the right stick and J/L to the [adapter’s](../../sdk/room/rust-n64-adapter.mts) positive-left C axis. Test the resulting N64 button bits in both directions. Connection and status updates must work before loading a ROM and while paused.

Prefer the browser’s standard layout. For raw 8BitDo 64 Bluetooth input (vendor 2dc8, product 3019), use Start on button 11, L/R on 6/7, Z on 8 or 9, C on axes 2/5 and the D-pad hat on axis 9. The layout selector lets users override detection for the current tab. Test all eight hat directions and neutral.

### D5

Cartridge [SI](../src/si.rs) supports deterministic per-port Rumble Pak attachment on Joybus channels `0..3` (default mask `0`, preserving no-pak status `0x02` and inverted bad CRCs). Attached ports report status `[0x05, 0x00, 0x01]`, return `0x80` bytes with valid `data_crc` for probe reads in `0x8000..0x9000` (and `0x00` elsewhere), acknowledge writes with valid `data_crc`, and latch the motor bit only on writes to `0xC000..0xD000` (`data[2] & 1`). Clearing a port's attachment bit clears its motor bit. Verify unit and cartridge Joybus round trips alongside rollback and checkpoint restores.
