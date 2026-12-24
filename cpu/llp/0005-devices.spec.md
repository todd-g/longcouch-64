# LLP 0005 · Devices and startup

### D1

[Cartridge startup](../src/cartridge.rs) initializes machine state without distributing console firmware. Check the selected memory size and boot variant. Use original instruction fixtures in shared tests. The standalone player waits for a local ROM before it compiles Wasm or starts a machine. Test games belong in the harness.

Aligned 1, 2, 4 and 8-byte CPU stores to read-only cartridge ROM (`0x1000_0000..0x1FC0_0000`) drop without faulting and leave ROM bytes unchanged, matching RDRAM-to-ROM PI DMA. PI DMA from unmapped PI Domain 1 Address 3 (`0x1FD0_0000..0x8000_0000`) fills RDRAM with PI open bus and marks dirty pages. DMA writes there drop. Partial stores (SWL, SWR, SDL and SDR) still fault outside RAM. The model omits the transient PI write latch and IO_BUSY timing. Unmapped stores outside ROM, SRAM, FlashRAM and locked PIF ROM still fault explicitly.

### D2

Test all four controller ports independently through [SI](../src/si.rs). Check neutral, press, release and both signs of a stick. Verify the guest sees the right port after restore.

### D3

[Audio timing](../src/ai.rs) assumes the North American console clock. Host playback rate and muting must leave the emulated DMA schedule unchanged. Check FIFO completion and interrupts separately from listening tests.

### D4

The standalone player reads the first supported gamepad on port 1. Keyboard and touch stay available. Touch provides left, right, Start and A. [The player](../../demo/controls.mjs) translates the right stick and J/L to the [adapter’s](../../sdk/room/rust-n64-adapter.mts) positive-left C axis. Test the resulting N64 button bits in both directions. Connection and status updates must work before loading a ROM and while paused.

Prefer the browser’s standard layout. For raw 8BitDo 64 Bluetooth input (vendor 2dc8, product 3019), use Start on button 11, L/R on 6/7, Z on 8 or 9, C on axes 2/5 and the D-pad hat on axis 9. The layout selector lets users override detection for the current tab. Test all eight hat directions and neutral.
