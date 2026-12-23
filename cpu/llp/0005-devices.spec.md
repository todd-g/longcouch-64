# LLP 0005 · Devices and startup

### D1

[Cartridge startup](../src/cartridge.rs) initializes machine state without distributing console firmware. Check the selected memory size and boot variant. Use original instruction fixtures in shared tests.

### D2

Test all four controller ports independently through [SI](../src/si.rs). Check neutral, press, release and both signs of a stick. Verify the guest sees the right port after restore.

### D3

[Audio timing](../src/ai.rs) assumes the North American console clock. Host playback rate and muting must leave the emulated DMA schedule unchanged. Check FIFO completion and interrupts separately from listening tests.

### D4

The standalone player reads the first connected standard gamepad on port 1. Keyboard and touch stay available. [The player](../../demo/controls.mjs) translates the right stick and J/L to the [adapter’s](../../sdk/room/rust-n64-adapter.mts) positive-left C axis. Test the resulting N64 button bits in both directions. Connection and status updates must work while the game is paused.
