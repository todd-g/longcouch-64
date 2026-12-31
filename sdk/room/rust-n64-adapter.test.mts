import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { ZERO_INPUT, type PadInput } from '../pad.ts';
import { cartridgeImage } from '../../sunset/cartridge.mjs';
import type { MachineCheckpoint, SimulationBoundary, SystemMachine } from './machine.mts';
import { openRustN64Machine, padInputToN64Word } from './rust-n64-adapter.mts';

const SUNSET_DIR = join(import.meta.dirname, '../../sunset');
const wasmBytes = readFileSync(join(import.meta.dirname, '../../dist/longcouch_64.wasm'));
const fourElf = readFileSync(join(SUNSET_DIR, 'out/four.elf'));
const fourCart = cartridgeImage(fourElf);

function pad(buttons: number, lx = 0, ly = 0, cx = 0, cy = 0): PadInput {
  return { buttons, lx, ly, cx, cy };
}

test('padInputToN64Word maps buttons, clamps axes, and inverts stick Y', () => {
  assert.equal(padInputToN64Word(ZERO_INPUT), 0);
  // Bit 0 -> N64 A (0x8000), lx=+40, ly=-20 (up -> N64 +20)
  assert.equal(padInputToN64Word(pad(1 << 0, 40, -20)), ((0x8000 << 16) | (40 << 8) | 20) >>> 0);
  // Bit 1 -> B (0x4000), bit 12 -> Z (0x2000), bit 3 -> Start (0x1000)
  assert.equal(padInputToN64Word(pad((1 << 1) | (1 << 12) | (1 << 3))), (0x7000 << 16) >>> 0);
  // D-pad bits 4..7 -> N64 0x0800..0x0100, L/R bits 10..11 -> 0x0020/0x0010
  assert.equal(padInputToN64Word(pad((1 << 4) | (1 << 7) | (1 << 10) | (1 << 11))), (0x0930 << 16) >>> 0);
  // C-stick axes trigger C-buttons past threshold
  assert.equal(padInputToN64Word(pad(0, 0, 0, 50, -50)), (0x000a << 16) >>> 0);
  // Clamping to [-83, +83] and signed byte packing
  const clamped = padInputToN64Word(pad(0, 120, 120)); // x=+83, y=-83 (0xad)
  assert.equal(clamped, ((83 & 0xff) << 8) | (-83 & 0xff));
});

test('openRustN64Machine implements SystemMachine on Three Frames Late cartridge with rollback parity', async () => {
  const ref = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 12,
  });

  const boundaries: SimulationBoundary[] = [];
  const candidate = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 12,
    onBoundary: (b) => boundaries.push(b),
  });

  try {
    assert.equal(ref.info.system, 'n64');
    assert.equal(ref.info.tickRateHz, 60);
    assert.equal(ref.info.ports, 4);
    assert.deepEqual(ref.info.capabilities.memoryRegions, ['rdram']);
    assert.equal(ref.info.capabilities.rollback, true);
    assert.equal(ref.info.capabilities.checkpoints, true);
    assert.equal(ref.info.capabilities.headlessReplay, true);
    assert.equal(ref.memory?.('sram'), null);

    const rdram = ref.memory?.('rdram');
    assert.ok(rdram);
    assert.equal(rdram.size, 4 * 1024 * 1024);
    assert.equal(rdram.read32(0x80000001), null); // unaligned
    assert.equal(rdram.read32(0x80400000), null); // past 4 MiB

    // Scripted inputs: press A on frame 1 to start race, then steer P1 & P2 differently.
    const p1Tape = (f: number): PadInput =>
      f === 1 ? pad(1 << 0) : f >= 8 ? pad(1 << 0, f % 2 ? 40 : -30) : ZERO_INPUT;
    const p2Tape = (f: number): PadInput => (f >= 6 ? pad(1 << 0, f >= 10 ? 60 : -50) : ZERO_INPUT);

    // Run 20 frames. On candidate, withhold P2 inputs for frames 10..12 and deliver them at frame 13.
    const withheld: Array<{ frame: number; pad: PadInput }> = [];
    for (let f = 0; f < 20; f++) {
      const p1 = p1Tape(f);
      const p2 = p2Tape(f);
      const refRes = ref.step({ pads: { 0: p1, 1: p2 } });
      assert.equal(refRes.advanced, true);
      assert.equal(refRes.frame, f + 1);
      assert.equal(refRes.confirmed, true);
      assert.ok(refRes.picture);
      assert.equal(refRes.picture.width, 160);
      assert.equal(refRes.picture.height, 120);

      if (f >= 10 && f <= 12) {
        withheld.push({ frame: f, pad: p2 });
        const candRes = candidate.step({ pads: { 0: p1 }, arrivals: [] });
        assert.equal(candRes.frame, f + 1);
        if (f >= 12) assert.equal(candRes.confirmed, false);
      } else if (f === 13) {
        const arrivals = [
          ...withheld.map((w) => ({ slot: 1 as const, frame: w.frame, pad: w.pad })),
          { slot: 1 as const, frame: f, pad: p2 },
        ];
        const candRes = candidate.step({ pads: { 0: p1 }, arrivals });
        assert.equal(candRes.frame, f + 1);
        assert.equal(candRes.confirmed, true);
        assert.equal(candRes.checkpointHash, refRes.checkpointHash);
      } else {
        const candRes = candidate.step({
          pads: { 0: p1 },
          arrivals: [{ slot: 1, frame: f, pad: p2 }],
        });
        assert.equal(candRes.checkpointHash, refRes.checkpointHash);
      }
    }

    const diag = candidate.diagnostics?.();
    assert.ok(diag);
    assert.equal(diag.frame, 20);
    assert.equal(diag.advanced, 20);
    assert.equal(diag.rollbacks, 1);
    assert.ok(diag.replayFrames >= 1);
    assert.equal(diag.failedRollbacks, 0);
    assert.equal(diag.confirmed, true);
    assert.ok(boundaries.some((b) => b.replay));
    assert.ok(boundaries.some((b) => !b.replay));

    // Full RDRAM byte-for-byte agreement after rollback recovery.
    assert.deepEqual(candidate.memory?.('rdram')?.readBytes(), ref.memory?.('rdram')?.readBytes());

    // Confirm Three Frames Late transitioned into active racing (port 0 state word == 1 at 0x8000f900).
    assert.equal(rdram.read32(0x8000f900), 1);
    assert.equal(rdram.read32(0x0000f900), 1);
  } finally {
    ref.close();
    candidate.close();
  }
});

test('reports boundaries and rejects invalid checkpoints', async () => {
  const boundaries: number[] = [];
  let machine: SystemMachine | null = null;
  machine = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
    onBoundary: ({ frame }) => boundaries.push(frame),
  });

  try {
    // Advance 12 frames with confirmed inputs so checkpoint capture is allowed.
    for (let f = 0; f < 12; f++) {
      const res = machine.step({
        pads: { 0: f === 1 ? pad(1 << 0) : pad(0, 30), 1: pad(0, -25) },
      });
      assert.ok(res.confirmed);
    }
    assert.deepEqual(boundaries, Array.from({ length: 12 }, (_, i) => i + 1));

    // Capture checkpoint, advance 8 frames, restore, replay same 8 frames -> identical hash & RAM.
    const cp = machine.captureCheckpoint!();
    assert.equal(cp.frame, 12);
    assert.equal(cp.system, 'n64');
    assert.equal(cp.gameId, 'three-frames-late');

    const hashesBefore: Array<number | null> = [];
    for (let f = 0; f < 8; f++) {
      hashesBefore.push(machine.step({ pads: { 0: pad(1 << 0, 45), 1: pad(0, -45) } }).checkpointHash);
    }
    const ramBefore = machine.memory?.('rdram')?.readBytes();

    // Negative checkpoint validation checks.
    const badVersion: MachineCheckpoint = { ...cp, version: 99 };
    const badSystem: MachineCheckpoint = { ...cp, system: 'snes' };
    const badBuild: MachineCheckpoint = { ...cp, build: 'other' };
    const badGame: MachineCheckpoint = { ...cp, gameId: 'mk64' };
    const forgedCopy: MachineCheckpoint = { ...cp };
    assert.throws(() => machine!.restoreCheckpoint!(badVersion));
    assert.throws(() => machine!.restoreCheckpoint!(badSystem));
    assert.throws(() => machine!.restoreCheckpoint!(badBuild));
    assert.throws(() => machine!.restoreCheckpoint!(badGame));
    assert.throws(() => machine!.restoreCheckpoint!(forgedCopy));

    machine.restoreCheckpoint!(cp);
    assert.equal(machine.frame, 12);
    const hashesAfter: Array<number | null> = [];
    for (let f = 0; f < 8; f++) {
      hashesAfter.push(machine.step({ pads: { 0: pad(1 << 0, 45), 1: pad(0, -45) } }).checkpointHash);
    }
    assert.deepEqual(hashesAfter, hashesBefore);
    assert.deepEqual(machine.memory?.('rdram')?.readBytes(), ramBefore);

    // Unconfirmed state blocks captureCheckpoint.
    machine.step({ pads: { 0: ZERO_INPUT }, arrivals: [] });
    assert.throws(() => machine!.captureCheckpoint!(), /unconfirmed/i);

    assert.equal(machine.memory!('rdram')!.read32(0x8000f900), 1);
  } finally {
    machine.close();
  }

  // Closed machine refuses steps and returns null for memory reads.
  assert.equal(machine.memory?.('rdram')?.read32(0x80000000), null);
  assert.equal(machine.memory?.('rdram')?.readBytes(), null);
  assert.throws(() => machine!.step({ pads: { 0: ZERO_INPUT } }), /closed/i);
});

test('a halted core says why, and keeps saying it on later steps', async () => {
  const machine = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    // Far too few instructions for a frame: the core halts on its step budget.
    stepBudget: 16,
  });
  try {
    const first = /Rust N64 core halted at frame 0 \(fault=budget pc=0x[0-9a-f]+ steps=16, unsupported=0x0\)$/;
    assert.throws(() => machine.step({ pads: { 0: pad(0) } }), first);
    // The machine refuses new input while halted. The first reason must survive.
    assert.throws(() => machine.step({ pads: { 0: pad(1) } }), first);
    assert.equal(machine.frame, 0);
  } finally {
    machine.close();
  }
});

test('openRustN64Machine exposes stereo MachineAudio from N64 AI DMA', async () => {
  // Build a tiny synthetic big-endian N64 cartridge that configures a 16x16 VI scanout
  // and starts an AI DMA of 8 stereo frames (32 bytes) at 0x80002000, then spins.
  const rom = new Uint8Array(0x1000 + (1 << 20));
  const dv = new DataView(rom.buffer);
  dv.setUint32(0, 0x80371240, false);
  dv.setUint32(8, 0x80001000, false);

  const code: number[] = [];
  const lui = (rt: number, imm: number) => code.push(((15 << 26) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const ori = (rt: number, rs: number, imm: number) =>
    code.push(((13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const sw = (rt: number, off: number, base: number) =>
    code.push(((43 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const j = (addr: number) => code.push(((2 << 26) | ((addr >>> 2) & 0x03ffffff)) >>> 0);

  const [vi, ai, tmp] = [8, 9, 10];
  // Configure minimal progressive VI (16x16 RGBA32, 32 steps/line, V_SYNC=35 -> ~576 steps/frame)
  lui(vi, 0xa440);
  for (const [off, val] of [
    [0x00, 0x303],
    [0x04, 0x00004000],
    [0x08, 16],
    [0x0c, 0x3ff],
    [0x1c, 31],
    [0x24, 16],
    [0x28, 32],
    [0x30, 0x400],
    [0x34, 0x400],
    [0x18, 35],
  ]) {
    lui(tmp, val >>> 16);
    ori(tmp, tmp, val & 0xffff);
    sw(tmp, off, vi);
  }
  // Configure AI: DMA enable, 44.1 kHz (dacrate=1102, period=2206 steps/sample? Use dacrate=20 -> period=42 so 8 frames emit in 1 VI field!)
  lui(ai, 0xa450);
  ori(tmp, 0, 1);
  sw(tmp, 0x08, ai); // AI_CONTROL = 1
  ori(tmp, 0, 20);
  sw(tmp, 0x10, ai); // AI_DACRATE = 20 -> rate = floor(48681812 / 21) = 2318181, step_period = 42
  ori(tmp, 0, 15);
  sw(tmp, 0x14, ai); // AI_BITRATE = 15
  ori(tmp, 0, 0x2000);
  sw(tmp, 0x00, ai); // AI_DRAM_ADDR = 0x2000
  ori(tmp, 0, 32);
  sw(tmp, 0x04, ai); // AI_LEN = 32 bytes (8 stereo frames)
  const loopAddr = 0x80001000 + code.length * 4;
  j(loopAddr);
  code.push(0); // nop

  for (let i = 0; i < code.length; i++) dv.setUint32(0x1000 + i * 4, code[i]!, false);
  // Write 8 stereo big-endian i16 pairs at RDRAM 0x2000 (ROM offset 0x2000)
  const expectedPcm = [120, -120, 240, -240, 360, -360, 480, -480, 600, -600, 720, -720, 840, -840, 960, -960];
  for (let i = 0; i < expectedPcm.length; i++) {
    dv.setInt16(0x2000 + i * 2, expectedPcm[i]!, false);
  }

  const machine = await openRustN64Machine({
    wasm: wasmBytes,
    rom,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'ai-smoke',
    contentId: 'ai-smoke-v1',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
  });
  try {
    const f1 = machine.step({ pads: { 0: ZERO_INPUT } });
    assert.ok(f1.audio, 'expected stereo audio on frame 1');
    assert.equal(f1.audio.channels, 2);
    assert.equal(f1.audio.rate, Math.floor(48681812 / 21));
    assert.deepEqual([...f1.audio.pcm], expectedPcm);

    // Next frame after the 32-byte FIFO drained should be silent.
    const f2 = machine.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(f2.audio, null);
  } finally {
    machine.close();
  }
});

test('openRustN64Machine exports raw OC64 checkpoint bytes and restores them on a fresh machine', async () => {
  const a = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
  });
  let cpBytes: Uint8Array;
  const expectedHashes: Array<number | null> = [];
  let expectedRam: Uint8Array | null = null;
  try {
    assert.ok(a.wasmMemoryBytes() >= 4 * 1024 * 1024);
    assert.equal(a.wasmMemoryBytes() % 65536, 0);
    for (let f = 0; f < 10; f++) {
      a.step({ pads: { 0: f === 1 ? pad(1 << 0) : pad(0, 20), 1: pad(0, -15) } });
    }
    cpBytes = a.exportCheckpointBytes();
    assert.equal(new TextDecoder().decode(cpBytes.subarray(0, 4)), 'OC64');
    for (let f = 0; f < 8; f++) {
      expectedHashes.push(a.step({ pads: { 0: pad(1 << 0, 40), 1: pad(0, -30) } }).checkpointHash);
    }
    expectedRam = a.memory('rdram')!.readBytes();
  } finally {
    a.close();
  }

  const b = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
    checkpoint: cpBytes,
  });
  try {
    const actualHashes: Array<number | null> = [];
    for (let f = 0; f < 8; f++) {
      actualHashes.push(b.step({ pads: { 0: pad(1 << 0, 40), 1: pad(0, -30) } }).checkpointHash);
    }
    assert.deepEqual(actualHashes, expectedHashes);
    assert.deepEqual(b.memory('rdram')!.readBytes(), expectedRam);
  } finally {
    b.close();
  }
});

test('openRustN64Machine parallel SAB RDP workers match single-threaded rollback and checkpoints bit-for-bit', async () => {
  const releaseWasm = wasmBytes;
  const single = await openRustN64Machine({
    wasm: releaseWasm,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 12,
    rdpWorkers: 0,
  });

  const parallel = await openRustN64Machine({
    wasm: releaseWasm,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 12,
    rdpWorkers: 2,
  });

  try {
    assert.equal(single.diagnostics().rdpWorkers, 0);
    assert.equal(parallel.diagnostics().rdpWorkers, 2);

    const p1Tape = (f: number): PadInput =>
      f === 1 ? pad(1 << 0) : f >= 8 ? pad(1 << 0, f % 2 ? 40 : -30) : ZERO_INPUT;
    const p2Tape = (f: number): PadInput => (f >= 6 ? pad(1 << 0, f >= 10 ? 60 : -50) : ZERO_INPUT);

    const withheld: Array<{ frame: number; pad: PadInput }> = [];
    for (let f = 0; f < 20; f++) {
      const p1 = p1Tape(f);
      const p2 = p2Tape(f);
      const refRes = single.step({ pads: { 0: p1, 1: p2 } });
      if (f >= 10 && f <= 12) {
        withheld.push({ frame: f, pad: p2 });
        parallel.step({ pads: { 0: p1 }, arrivals: [] });
      } else if (f === 13) {
        const arrivals = [
          ...withheld.map((w) => ({ slot: 1 as const, frame: w.frame, pad: w.pad })),
          { slot: 1 as const, frame: f, pad: p2 },
        ];
        const parRes = parallel.step({ pads: { 0: p1 }, arrivals });
        assert.equal(parRes.checkpointHash, refRes.checkpointHash);
      } else {
        const parRes = parallel.step({
          pads: { 0: p1 },
          arrivals: [{ slot: 1, frame: f, pad: p2 }],
        });
        assert.equal(parRes.checkpointHash, refRes.checkpointHash);
      }
    }
    assert.equal(parallel.diagnostics().rollbacks, 1);
    assert.deepEqual(parallel.memory('rdram')!.readBytes(), single.memory('rdram')!.readBytes());
  } finally {
    parallel.close();
    single.close();
  }
});

test('adaptive GPU-RDP quality governor ignores hidden/background-tab frames and wake transients', async () => {
  const releaseWasm = wasmBytes;
  let tier: 0 | 1 | 2 = 0;
  const changes: number[] = [];
  let hidden = false;
  let burnMs = 0;
  const listeners: Array<() => void> = [];
  const origDoc = (globalThis as { document?: unknown }).document;
  (globalThis as { document?: unknown }).document = {
    get hidden() {
      return hidden;
    },
    addEventListener(_ev: string, fn: () => void) {
      listeners.push(fn);
    },
    removeEventListener(_ev: string, fn: () => void) {
      const i = listeners.indexOf(fn);
      if (i >= 0) listeners.splice(i, 1);
    },
  };
  const fakeGpu = {
    executeBatch() {
      if (burnMs > 0) {
        const end = performance.now() + burnMs;
        while (performance.now() < end) {}
      }
    },
    invalidateSurface() {},
    invalidateAll() {},
    presentFboIfFresh() {
      return true;
    },
    presentRgba() {},
    setQualityTier(t: 0 | 1 | 2) {
      tier = t;
    },
    getQualityTier() {
      return tier;
    },
    getStats() {
      return {
        batches: 0,
        draws: 0,
        glDrawCalls: 0,
        fboPresents: 0,
        swFallbacks: 0,
        readbacks: 0,
        scale: tier === 0 ? 2 : 1,
        fastTex: tier === 2,
        qualityTier: tier,
      };
    },
    close() {},
  };
  const m = await openRustN64Machine({
    wasm: releaseWasm,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    rdpGpuRenderer: fakeGpu,
    rdpAdaptiveQuality: true,
    onGpuQualityChange: (t) => changes.push(t),
    rdpWorkers: 0,
  });
  try {
    // Warm past the 90-frame cooldown cleanly.
    for (let f = 0; f < 100; f++) m.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(tier, 0);
    // Simulate backgrounded tab with severe throttling (>25 ms/f) for 70 frames: must NOT downgrade.
    hidden = true;
    for (const fn of listeners) fn();
    burnMs = 26;
    for (let f = 0; f < 70; f++) m.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(tier, 0);
    assert.deepEqual(changes, []);
    // Simulate wake-up with 10 slow wake frames followed by normal frames: still must NOT downgrade.
    hidden = false;
    for (const fn of listeners) fn();
    for (let f = 0; f < 10; f++) m.step({ pads: { 0: ZERO_INPUT } });
    burnMs = 0;
    for (let f = 0; f < 65; f++) m.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(tier, 0);
    assert.deepEqual(changes, []);
  } finally {
    m.close();
    assert.equal(listeners.length, 0);
    if (origDoc === undefined) {
      delete (globalThis as { document?: unknown }).document;
    } else {
      (globalThis as { document?: unknown }).document = origDoc;
    }
  }
});

test('openRustN64Machine importCheckpointBytes restores mid-match state across peers bit-for-bit', async () => {
  const host = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
  });
  const guest = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 1,
    delay: 0,
  });
  try {
    // Advance host 15 frames ahead (simulating a mid-match reconnect).
    for (let f = 0; f < 15; f++) {
      host.step({ pads: { 0: pad(1 << 0, f * 2), 1: pad(0, -f) } });
    }
    const snapFrame = host.frame;
    const cpBytes = host.exportCheckpointBytes();
    // Guest was only at frame 2 before dropping/reloading, then imports host snapshot at frame 15.
    guest.step({ pads: { 0: ZERO_INPUT, 1: ZERO_INPUT } });
    guest.step({ pads: { 0: ZERO_INPUT, 1: ZERO_INPUT } });
    guest.importCheckpointBytes(cpBytes, snapFrame);
    assert.equal(guest.frame, snapFrame);

    for (let f = 0; f < 8; f++) {
      const pads = { 0: pad(1 << 0, 25), 1: pad(1 << 1, -40) };
      const hRes = host.step({ pads });
      const gRes = guest.step({ pads });
      assert.equal(gRes.checkpointHash, hRes.checkpointHash);
    }
    assert.deepEqual(guest.memory('rdram')!.readBytes(), host.memory('rdram')!.readBytes());
  } finally {
    guest.close();
    host.close();
  }
});

test('full room digest captures RAM before a subsequent step', async () => {
  const m = await openRustN64Machine({
    wasm: wasmBytes, rom: fourCart, activeSlots: [0], gameId: 'three-frames-late',
    contentId: 'sunset-four-cart', rdpWorkers: 0,
  });
  try {
    const before = m.memory('rdram')!.readBytes()!;
    const pending = m.checkpointDigest();
    m.step({ pads: { 0: ZERO_INPUT } });
    const expected = Buffer.from(await crypto.subtle.digest('SHA-256', before)).toString('hex');
    assert.equal(await pending, expected);
    assert.notEqual(await m.checkpointDigest(), expected);
  } finally {
    m.close();
  }
});

test('host writes spanning pages agree with a restored machine on the next sync hash', async () => {
  const open = () => openRustN64Machine({
    wasm: wasmBytes, rom: fourCart, format: 'cartridge', ramMiB: 4,
    gameId: 'three-frames-late', contentId: 'patch-test', activeSlots: [0, 1],
    localSlot: 0, delay: 0, rollbackMax: 12, hashInterval: 1,
  });
  const host = await open();
  const guest = await open();
  try {
    const step = (m: typeof host) => m.step({ pads: { 0: ZERO_INPUT, 1: ZERO_INPUT } });
    step(host);
    const ram = host.memory('rdram')!;
    host.applyRamPatches([
      { address: 0x30ffff, width: 2, value: 0x1234 },
      { address: 0x310001, width: 1, value: 0x56 },
      { address: 0x3fffff, width: 2, value: 0xffff },
    ]);
    assert.equal(ram.read32(0x8030fffc)! & 255, 0x12);
    assert.equal(ram.read32(0x80310000)! >>> 16, 0x3456);
    guest.importCheckpointBytes(host.exportCheckpointBytes(), host.frame);
    const a = step(host);
    const b = step(guest);
    assert.equal(await host.checkpointDigest(), await guest.checkpointDigest());
    assert.equal(a.checkpointHash, b.checkpointHash);
  } finally {
    host.close();
    guest.close();
  }
});

test('opt-in stepTrace is absent by default and records per-step breakdown, outliers, and tier changes when enabled', async () => {
  const defaultM = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    rdpWorkers: 0,
  });
  try {
    defaultM.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(defaultM.diagnostics().stepTrace, undefined);
  } finally {
    defaultM.close();
  }

  let tier: 0 | 1 | 2 = 0;
  let flushes = 0;
  let fbAttaches = 0;
  let clears = 0;
  let draws = 0;
  let glDrawCalls = 0;
  let burnPresentMs = 0;
  let burnFlushMs = 0;
  const fakeGpu = {
    executeBatch() {},
    invalidateSurface() {},
    invalidateAll() {},
    flush() {
      draws += 4;
      glDrawCalls += 1;
      flushes += 1;
      fbAttaches += 1;
      clears += 1;
      if (burnFlushMs > 0) {
        const end = performance.now() + burnFlushMs;
        while (performance.now() < end) {}
      }
    },
    presentFboIfFresh() {
      if (burnPresentMs > 0) {
        const end = performance.now() + burnPresentMs;
        while (performance.now() < end) {}
      }
      return true;
    },
    presentRgba() {},
    setQualityTier(t: 0 | 1 | 2) {
      tier = t;
    },
    getQualityTier() {
      return tier;
    },
    getStats() {
      return {
        batches: flushes,
        draws,
        glDrawCalls,
        fboPresents: 0,
        swFallbacks: 0,
        readbacks: 0,
        flushes,
        fbAttaches,
        clears,
        scale: (tier === 0 ? 2 : 1) as 1 | 2,
        fastTex: tier === 2,
        qualityTier: tier,
      };
    },
    close() {},
  };
  const seenFrames: number[] = [];
  const traced = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    rdpGpuRenderer: fakeGpu,
    rdpAdaptiveQuality: true,
    rdpWorkers: 0,
    stepTrace: {
      maxSamples: 10,
      worstCount: 5,
      onSample: (s) => seenFrames.push(s.frame),
    },
  });
  try {
    // Warm up cleanly past 90 frames, then trigger a 0 -> 1 tier downgrade via >21 ms p95 GPU load.
    for (let f = 0; f < 95; f++) traced.step({ pads: { 0: ZERO_INPUT } });
    burnFlushMs = 12;
    burnPresentMs = 10;
    for (let f = 0; f < 65; f++) traced.step({ pads: { 0: ZERO_INPUT } });
    const trace = traced.diagnostics().stepTrace;
    assert.ok(trace, 'expected stepTrace summary');
    assert.equal(trace.totalSteps, 160);
    assert.equal(trace.droppedSteps, 150);
    assert.equal(trace.samples.length, 10);
    assert.equal(seenFrames.length, 160);
    assert.equal(trace.worst.length, 5);
    for (let i = 1; i < trace.worst.length; i++) {
      assert.ok(trace.worst[i - 1].stepMs >= trace.worst[i].stepMs, 'worst must be sorted descending');
    }
    assert.ok(trace.worst[0].stepMs >= 20, `expected slow outlier >= 20 ms, got ${trace.worst[0].stepMs}`);
    assert.ok(trace.worst[0].gpuBatchMs >= 10, `expected flush time under gpuBatchMs, got ${trace.worst[0].gpuBatchMs}`);
    assert.ok(trace.worst[0].presentMs >= 8, `expected present time under presentMs, got ${trace.worst[0].presentMs}`);
    assert.ok(
      trace.worst[0].gpuBatchMs + trace.worst[0].presentMs <= trace.worst[0].stepMs + 1,
      'gpuBatchMs and presentMs must not double-count',
    );
    assert.equal(trace.worst[0].fboHit, 1);
    assert.ok(trace.worst[0].flushes >= 1 && trace.worst[0].draws >= 4);
    assert.ok(trace.worst[0].cpuActive > 0, 'expected oc_profile_stat cpuActive > 0');
    assert.ok(trace.tierTransitions.length >= 1, 'expected at least one tier transition sample');
    assert.equal(trace.tierTransitions[0].tierBefore, 0);
    assert.equal(trace.tierTransitions[0].tierAfter, 1);
  } finally {
    traced.close();
  }
});

test('GPU replay restores RAM and sync hashes after late inputs', async () => {
  const executedRef: Array<{ cBase: number; len: number }> = [];
  const executedCand: Array<{ cBase: number; len: number }> = [];
  const makeRecorder = (log: Array<{ cBase: number; len: number }>) => ({
    executeBatch(bytes: Uint8Array, cBase: number) {
      log.push({ cBase, len: bytes.byteLength });
    },
    invalidateSurface() {},
    invalidateAll() {},
    flush() {},
    presentFboIfFresh() {
      return true;
    },
    presentRgba() {},
    setQualityTier() {},
    getQualityTier() {
      return 0 as const;
    },
    getStats() {
      return {
        batches: log.length, draws: 0, glDrawCalls: 0, fboPresents: 0, swFallbacks: 0,
        readbacks: 0, flushes: 0, fbAttaches: 0, clears: 0, scale: 2 as const, fastTex: false, qualityTier: 0 as const,
      };
    },
    close() {},
  });
  const ref = await openRustN64Machine({
    wasm: wasmBytes, rom: fourCart, format: 'cartridge', ramMiB: 4,
    gameId: 'three-frames-late', contentId: 'sunset-four-cart',
    activeSlots: [0, 1], localSlot: 0, delay: 0, rollbackMax: 12,
    rdpGpuRenderer: makeRecorder(executedRef), rdpAdaptiveQuality: false, rdpWorkers: 0,
  });
  const cand = await openRustN64Machine({
    wasm: wasmBytes, rom: fourCart, format: 'cartridge', ramMiB: 4,
    gameId: 'three-frames-late', contentId: 'sunset-four-cart',
    activeSlots: [0, 1], localSlot: 0, delay: 0, rollbackMax: 12,
    rdpGpuRenderer: makeRecorder(executedCand), rdpAdaptiveQuality: false, rdpWorkers: 0,
  });
  try {
    const p1Tape = (f: number): PadInput => (f === 1 ? pad(1 << 0) : pad(1 << 0, f % 2 ? 35 : -25));
    const p2Tape = (f: number): PadInput => (f >= 4 ? pad(1 << 0, f % 2 ? -45 : 45) : ZERO_INPUT);
    const held: Array<{ frame: number; pad: PadInput }> = [];
    for (let f = 0; f < 18; f++) {
      const p1 = p1Tape(f);
      const p2 = p2Tape(f);
      const rRes = ref.step({ pads: { 0: p1, 1: p2 } });
      if (f >= 8 && f <= 11) {
        held.push({ frame: f, pad: p2 });
        cand.step({ pads: { 0: p1 }, arrivals: [] });
      } else if (f === 12) {
        const arrivals = [
          ...held.map((h) => ({ slot: 1 as const, frame: h.frame, pad: h.pad })),
          { slot: 1 as const, frame: f, pad: p2 },
        ];
        const cRes = cand.step({ pads: { 0: p1 }, arrivals });
        assert.equal(cRes.checkpointHash, rRes.checkpointHash);
      } else {
        const cRes = cand.step({ pads: { 0: p1 }, arrivals: [{ slot: 1, frame: f, pad: p2 }] });
        assert.equal(cRes.checkpointHash, rRes.checkpointHash);
      }
    }
    assert.equal(cand.diagnostics().rollbacks, 1);
    assert.equal(cand.diagnostics().failedRollbacks, 0);
    assert.deepEqual(cand.memory('rdram')!.readBytes(), ref.memory('rdram')!.readBytes());
  } finally {
    ref.close();
    cand.close();
  }
});

test('adjacent rollbacks invalidate GPU targets on deep replay and match clean RAM and checkpoint', async () => {
  let invalidateAllCalls = 0;
  let flushCalls = 0;
  let presentCalls = 0;
  const executedCand: Array<{ cBase: number; len: number }> = [];
  const makeRecorder = (track: boolean) => ({
    executeBatch(bytes: Uint8Array, cBase: number) {
      if (track) executedCand.push({ cBase, len: bytes.byteLength });
    },
    invalidateSurface() {},
    invalidateAll() {
      if (track) invalidateAllCalls++;
    },
    flush() {
      if (track) flushCalls++;
    },
    presentFboIfFresh() {
      if (track) presentCalls++;
      return true;
    },
    presentRgba() {},
    setQualityTier() {},
    getQualityTier() {
      return 0 as const;
    },
    getStats() {
      return {
        batches: executedCand.length, draws: 0, glDrawCalls: 0, fboPresents: presentCalls, swFallbacks: 0,
        readbacks: 0, flushes: flushCalls, fbAttaches: 0, clears: 0, scale: 2 as const, fastTex: false, qualityTier: 0 as const,
      };
    },
    close() {},
  });
  const ref = await openRustN64Machine({
    wasm: wasmBytes, rom: fourCart, format: 'cartridge', ramMiB: 4,
    gameId: 'three-frames-late', contentId: 'sunset-four-cart',
    activeSlots: [0, 1, 2], localSlot: 0, delay: 0, rollbackMax: 12,
    rdpGpuRenderer: makeRecorder(false), rdpAdaptiveQuality: false, rdpWorkers: 0,
  });
  const cand = await openRustN64Machine({
    wasm: wasmBytes, rom: fourCart, format: 'cartridge', ramMiB: 4,
    gameId: 'three-frames-late', contentId: 'sunset-four-cart',
    activeSlots: [0, 1, 2], localSlot: 0, delay: 0, rollbackMax: 12,
    rdpGpuRenderer: makeRecorder(true), rdpAdaptiveQuality: false, rdpWorkers: 0,
  });
  try {
    const p0Tape = (f: number): PadInput => (f === 1 ? pad(1 << 0) : pad(1 << 0, f % 2 ? 30 : -20));
    const p1Tape = (f: number): PadInput => (f >= 4 ? pad(1 << 0, f % 2 ? -40 : 40) : ZERO_INPUT);
    const p2Tape = (f: number): PadInput => (f >= 5 ? pad(1 << 1, f % 2 ? 50 : -50) : ZERO_INPUT);
    // Adjacent pair 1 (overlapping 3f + 1f): slot 1 held [8..10] -> rel 11; slot 2 held [11] -> rel 12
    // Adjacent pair 2 (4f + deep 6f > 4): slot 1 held [17..20] -> rel 21; slot 2 held [16..21] -> rel 22
    const holds = [
      { slot: 1 as const, start: 8, release: 11 },
      { slot: 2 as const, start: 11, release: 12 },
      { slot: 1 as const, start: 17, release: 21 },
      { slot: 2 as const, start: 16, release: 22 },
    ];
    const total = 28;
    const due: Array<Array<{ slot: 1 | 2; frame: number; pad: PadInput }>> = Array.from({ length: total }, () => []);
    for (let f = 0; f < total; f++) {
      for (const slot of [1, 2] as const) {
        const p = slot === 1 ? p1Tape(f) : p2Tape(f);
        const h = holds.find((x) => x.slot === slot && f >= x.start && f < x.release);
        due[h ? h.release : f].push({ slot, frame: f, pad: p });
      }
    }
    for (let f = 0; f < total; f++) {
      const rRes = ref.step({ pads: { 0: p0Tape(f), 1: p1Tape(f), 2: p2Tape(f) } });
      const cRes = cand.step({ pads: { 0: p0Tape(f) }, arrivals: due[f] });
      assert.equal(cRes.frame, f + 1);
      if (f === 12 || f === 22 || f === total - 1) {
        assert.equal(cand.diagnostics().confirmed, true, `expected confirmed at f=${f}`);
        assert.equal(cRes.checkpointHash, rRes.checkpointHash, `hash mismatch at f=${f}`);
      }
    }
    const diag = cand.diagnostics();
    assert.equal(diag.rollbacks, 4, `expected 4 back-to-back rollbacks, got ${diag.rollbacks}`);
    assert.equal(diag.failedRollbacks, 0);
    assert.ok(invalidateAllCalls >= 1, 'deep 6-frame adjacent rollback must invalidateAll GPU targets');
    assert.ok(flushCalls >= 1, 'rollback ticks must flush coalesced batches before presentation');
    assert.deepEqual(cand.memory('rdram')!.readBytes(), ref.memory('rdram')!.readBytes());
    assert.deepEqual(cand.exportCheckpointBytes(), ref.exportCheckpointBytes());
  } finally {
    ref.close();
    cand.close();
  }
});

test('executed-input ring wraparound, steady-pad reuse, and out-of-order confirmation watermark preserve rollback parity', async () => {
  const ref = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 8,
    rdpWorkers: 0,
  });
  const cand = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 8,
    rdpWorkers: 0,
  });
  try {
    const steadyA = pad(1 << 0, 25, -10);
    const steerChange = pad(1 << 0, -60, 15);
    // Run 72 frames (> 64-entry execRingCap) with steady pads, then withhold frames 68..70
    // and deliver them out of order at frame 71 to exercise ring wraparound + watermark recovery.
    const held: Array<{ slot: 1; frame: number; pad: PadInput }> = [];
    for (let f = 0; f < 74; f++) {
      const p0 = f === 1 ? pad(1 << 0) : steadyA;
      const p1 = f >= 68 && f <= 70 ? steerChange : steadyA;
      const rRes = ref.step({ pads: { 0: p0, 1: p1 } });
      if (f >= 68 && f <= 70) {
        held.push({ slot: 1, frame: f, pad: p1 });
        const cRes = cand.step({ pads: { 0: p0 }, arrivals: [] });
        if (f === 70) assert.equal(cRes.confirmed, false, 'missing applyFrame 70 must report unconfirmed');
      } else if (f === 71) {
        // Deliver out of order: 71, 70, 68, 69
        const cRes = cand.step({
          pads: { 0: p0 },
          arrivals: [{ slot: 1, frame: f, pad: p1 }, held[2], held[0], held[1]],
        });
        assert.equal(cRes.confirmed, true, 'out-of-order gap fill must restore confirmed=true');
        assert.equal(cRes.checkpointHash, rRes.checkpointHash);
      } else {
        const cRes = cand.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
        if (f >= 71) assert.equal(cRes.checkpointHash, rRes.checkpointHash);
      }
    }
    assert.equal(cand.diagnostics().rollbacks, 1);
    assert.equal(cand.diagnostics().failedRollbacks, 0);
    assert.equal(cand.memory('rdram')!.read32(0x8000f900), ref.memory('rdram')!.read32(0x8000f900));
    assert.deepEqual(cand.memory('rdram')!.readBytes(), ref.memory('rdram')!.readBytes());
  } finally {
    ref.close();
    cand.close();
  }
});

test('high-frame checkpoint (>= 2^31) preserves rollback parity and ignores malformed 2^32 arrivals', async () => {
  const highFrame = 0x80000000; // 2^31 — exceeds signed 32-bit Int32Array range
  const ref = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 8,
    rdpWorkers: 0,
  });
  const cand = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 2,
    rollbackMax: 8,
    rdpWorkers: 0,
  });
  try {
    // Advance past boot and export a clean checkpoint, then import at frame 2^31 on both peers.
    for (let f = 0; f < 6; f++) {
      ref.step({ pads: { 0: f === 1 ? pad(1 << 0) : ZERO_INPUT, 1: ZERO_INPUT } });
    }
    const cpBytes = ref.exportCheckpointBytes();
    ref.importCheckpointBytes(cpBytes, highFrame);
    cand.importCheckpointBytes(cpBytes, highFrame);
    assert.equal(ref.frame, highFrame);
    assert.equal(cand.frame, highFrame);

    const held: Array<{ slot: 1; frame: number; pad: PadInput }> = [];
    for (let i = 0; i < 12; i++) {
      const f = highFrame + i;
      const p0 = pad(1 << 0, i % 2 ? 30 : -20);
      const p1 = i >= 3 && i <= 5 ? pad(1 << 0, -55, 10) : pad(0, 15);
      const rRes = ref.step({ pads: { 0: p0, 1: p1 } });
      if (i >= 3 && i <= 5) {
        held.push({ slot: 1, frame: f, pad: p1 });
        // Also feed a malformed 2^32 arrival on i === 4 to ensure it does not alias or crash.
        const malformed = i === 4 ? [{ slot: 1 as const, frame: 0x1_0000_0000, pad: pad(1 << 1) }] : [];
        const cRes = cand.step({ pads: { 0: p0 }, arrivals: malformed });
        assert.equal(cRes.frame, f + 1);
      } else if (i === 6) {
        const cRes = cand.step({
          pads: { 0: p0 },
          arrivals: [...held, { slot: 1, frame: f, pad: p1 }],
        });
        assert.equal(cRes.frame, f + 1);
        assert.equal(cRes.checkpointHash, rRes.checkpointHash);
      } else {
        const cRes = cand.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
        assert.equal(cRes.frame, f + 1);
        if (i >= 6) assert.equal(cRes.checkpointHash, rRes.checkpointHash);
        // Once the window [frame - rollbackMax .. frame) moves past the post-import delay frames,
        // confirmedWatermark (Float64Array) must advance cleanly at >= 2^31 and report confirmed=true.
        if (i >= 9) assert.equal(cRes.confirmed, true);
      }
    }
    assert.equal(cand.diagnostics().rollbacks, 1);
    assert.equal(cand.diagnostics().failedRollbacks, 0);
    assert.equal(cand.diagnostics().confirmed, true);
    assert.deepEqual(cand.memory('rdram')!.readBytes(), ref.memory('rdram')!.readBytes());
  } finally {
    ref.close();
    cand.close();
  }
});

test('openRustN64Machine bounds rollbackMax, guards invalid arrival slots, and preserves executed-input pruning boundary', async () => {
  // Oversized rollbackMax must reject instead of overflowing ring allocation.
  await assert.rejects(
    openRustN64Machine({
      wasm: wasmBytes,
      rom: fourCart,
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'three-frames-late',
      contentId: 'sunset-four-cart',
      rollbackMax: 1 << 30,
      rdpWorkers: 0,
    }),
    RangeError,
  );
  await assert.rejects(
    openRustN64Machine({
      wasm: wasmBytes,
      rom: fourCart,
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'three-frames-late',
      contentId: 'sunset-four-cart',
      rollbackMax: 4097,
      rdpWorkers: 0,
    }),
    RangeError,
  );

  const m = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
    rollbackMax: 4,
    rdpWorkers: 0,
  });
  try {
    // Non-numeric / out-of-range arrival slots (e.g. 'length') must be ignored cleanly, never TypeError.
    for (let f = 0; f < 40; f++) {
      const bogusArrivals =
        f === 2
          ? [
              { slot: 'length' as unknown as 0, frame: 0, pad: pad(1 << 0) },
              { slot: 99 as unknown as 0, frame: 0, pad: pad(1 << 0) },
              { slot: -1 as unknown as 0, frame: 0, pad: pad(1 << 0) },
              { slot: 1.5 as unknown as 0, frame: 0, pad: pad(1 << 0) },
              { slot: 1 as const, frame: f, pad: ZERO_INPUT },
            ]
          : [{ slot: 1 as const, frame: f, pad: ZERO_INPUT }];
      m.step({ pads: { 0: ZERO_INPUT }, arrivals: bogusArrivals });
    }
    assert.equal(m.diagnostics().rollbacks, 0);

    // At frame 40 with rollbackMax=4 (retention threshold rollbackMax + 32 = 36),
    // executed input for frame 0 has been pruned (< 36 - 4 - 8 = 24), even though the ring capacity is 64.
    // A late differing arrival for frame 0 must therefore be ignored without throwing an out-of-window rollback error.
    assert.doesNotThrow(() => {
      m.step({
        pads: { 0: ZERO_INPUT },
        arrivals: [
          { slot: 1, frame: 0, pad: pad(1 << 0, 50) },
          { slot: 1, frame: 40, pad: ZERO_INPUT },
        ],
      });
    });
    assert.equal(m.diagnostics().rollbacks, 0);
    assert.equal(m.diagnostics().failedRollbacks, 0);
  } finally {
    m.close();
  }
});

test('custom external GPU renderer receives fresh VI metadata objects that can be frozen and retained', async () => {
  const seenVi: Array<Record<string, number>> = [];
  const customGpu = {
    executeBatch() {},
    invalidateSurface() {},
    invalidateAll() {},
    flush() {},
    presentFboIfFresh(vi: {
      origin: number;
      width: number;
      ctrl: number;
      hStart: number;
      vStart: number;
      xScale: number;
      yScale: number;
    }) {
      Object.freeze(vi);
      seenVi.push(vi);
      return true;
    },
    presentRgba() {},
    setQualityTier() {},
    getQualityTier() {
      return 0 as const;
    },
    getStats() {
      return {
        batches: 0,
        draws: 0,
        glDrawCalls: 0,
        fboPresents: seenVi.length,
        swFallbacks: 0,
        readbacks: 0,
        flushes: 0,
        fbAttaches: 0,
        clears: 0,
        scale: 2 as const,
        fastTex: false,
        qualityTier: 0 as const,
      };
    },
    close() {},
  };

  const m = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    rdpGpuRenderer: customGpu,
    rdpAdaptiveQuality: false,
    rdpWorkers: 0,
  });
  try {
    for (let f = 0; f < 4; f++) {
      m.step({ pads: { 0: ZERO_INPUT } });
    }
    assert.equal(seenVi.length, 4);
    assert.equal(new Set(seenVi).size, 4, 'each frame must hand custom renderer a distinct VI metadata object');
    for (const vi of seenVi) {
      assert.equal(Object.isFrozen(vi), true);
    }
  } finally {
    m.close();
  }
});

test('openRustN64Machine exposes deterministic Rumble Pak state across checkpoints and rollback', async () => {
  // Build a synthetic big-endian N64 cartridge that waits for VI_V_INTR each frame,
  // reads P0 & P1 pads, probes Rumble Pak ID (0x8000) on port 0, and writes P0 A -> ch0 motor
  // and P1 A -> ch1 motor (0xC000).
  const rom = new Uint8Array(0x1000 + (1 << 20));
  const dv = new DataView(rom.buffer);
  dv.setUint32(0, 0x80371240, false);
  dv.setUint32(8, 0x80001000, false);

  const code: number[] = [];
  const lui = (rt: number, imm: number) => code.push(((15 << 26) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const ori = (rt: number, rs: number, imm: number) =>
    code.push(((13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const andi = (rt: number, rs: number, imm: number) =>
    code.push(((12 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const srl = (rd: number, rt: number, sa: number) =>
    code.push(((rt << 16) | (rd << 11) | ((sa & 31) << 6) | 2) >>> 0);
  const lw = (rt: number, off: number, base: number) =>
    code.push(((35 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const lbu = (rt: number, off: number, base: number) =>
    code.push(((36 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const sb = (rt: number, off: number, base: number) =>
    code.push(((40 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const sw = (rt: number, off: number, base: number) =>
    code.push(((43 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const beq = (rs: number, rt: number, off: number) =>
    code.push(((4 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const j = (addr: number) => code.push(((2 << 26) | ((addr >>> 2) & 0x03ffffff)) >>> 0);
  const nop = () => code.push(0);

  const [vi, mi, si, pif, ram, tmp, val] = [8, 9, 10, 11, 12, 13, 14];
  lui(vi, 0xa440);
  lui(mi, 0xa430);
  lui(si, 0xa480);
  lui(pif, 0xbfc0);
  ori(pif, pif, 0x07c0);
  lui(ram, 0x8000);

  // Configure minimal progressive VI (16x16 RGBA32, 128 steps/line, V_SYNC=35, V_INTR=2)
  for (const [off, v] of [
    [0x00, 0x303],
    [0x04, 0x00004000],
    [0x08, 16],
    [0x0c, 2],
    [0x1c, 127],
    [0x24, 16],
    [0x28, 32],
    [0x30, 0x400],
    [0x34, 0x400],
    [0x18, 35],
  ]) {
    lui(tmp, v >>> 16);
    ori(tmp, tmp, v & 0xffff);
    sw(tmp, off, vi);
  }

  const emitSi = (src: number, dst: number) => {
    ori(tmp, 0, src);
    sw(tmp, 0x00, si); // SI_DRAM_ADDR = src
    sw(pif, 0x10, si); // PIF_WR64B
    lw(val, 0x00, pif); // serialize transfer
    ori(tmp, 0, dst);
    sw(tmp, 0x00, si); // SI_DRAM_ADDR = dst
    sw(pif, 0x04, si); // PIF_RD64B
    lw(val, 0x00, pif); // serialize transfer
  };

  const loopAddr = 0x80001000 + code.length * 4;
  // Wait for MI_INTR & MI_VI (bit 3 = 0x08), then clear via VI_V_CURRENT.
  const waitIdx = code.length;
  lw(tmp, 0x08, mi);
  andi(tmp, tmp, 0x08);
  beq(tmp, 0, waitIdx - (code.length + 1));
  nop();
  sw(0, 0x10, vi);

  // 1. Read P0 & P1 buttons (0x2000 -> 0x2100).
  emitSi(0x2000, 0x2100);
  // 2. Probe port 0 Rumble Pak at 0x8000 (0x2040 -> 0x2140).
  emitSi(0x2040, 0x2140);
  // 3. Copy P0 A (0x80002103 bit 7) -> 0x80002085 and write ch0 motor (0x2080 -> 0x2180).
  lbu(tmp, 0x2103, ram);
  andi(tmp, tmp, 0x80);
  srl(tmp, tmp, 7);
  sb(tmp, 0x2085, ram);
  emitSi(0x2080, 0x2180);
  // 4. Copy P1 A (0x8000210a bit 7) -> 0x800020c6 and write ch1 motor (0x20c0 -> 0x21c0).
  lbu(tmp, 0x210a, ram);
  andi(tmp, tmp, 0x80);
  srl(tmp, tmp, 7);
  sb(tmp, 0x20c6, ram);
  emitSi(0x20c0, 0x21c0);

  j(loopAddr);
  nop();

  for (let i = 0; i < code.length; i++) dv.setUint32(0x1000 + i * 4, code[i]!, false);

  // Packet 1 (0x2000): read pads on ch0 (bytes 3..6) and ch1 (bytes 10..13)
  rom.set([1, 4, 0x01, 0, 0, 0, 0, 1, 4, 0x01, 0, 0, 0, 0, 0xfe], 0x2000);
  rom[0x203f] = 0x01;
  // Packet 2 (0x2040): probe read 0x8000 on ch0 (response bytes 5..36)
  rom.set([3, 33, 0x02, 0x80, 0x01], 0x2040);
  rom[0x2040 + 38] = 0xfe;
  rom[0x207f] = 0x01;
  // Packet 3 (0x2080): motor write to 0xC000 on ch0 (data[2] at byte 5)
  rom.set([35, 1, 0x03, 0xc0, 0x1b], 0x2080);
  rom[0x2080 + 38] = 0xfe;
  rom[0x20bf] = 0x01;
  // Packet 4 (0x20c0): skip ch0, motor write to 0xC000 on ch1 (data[2] at byte 6)
  rom.set([0x00, 35, 1, 0x03, 0xc0, 0x1b], 0x20c0);
  rom[0x20c0 + 39] = 0xfe;
  rom[0x20ff] = 0x01;

  const ref = await openRustN64Machine({
    wasm: wasmBytes,
    rom,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'rumble-smoke',
    contentId: 'rumble-smoke-v1',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
    rollbackMax: 8,
    rdpWorkers: 0,
  });
  const cand = await openRustN64Machine({
    wasm: wasmBytes,
    rom,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'rumble-smoke',
    contentId: 'rumble-smoke-v1',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
    rollbackMax: 8,
    rdpWorkers: 0,
  });
  try {
    // Default mask 0: motor stays off and probe returns zeros.
    assert.equal(ref.rumbleState(), 0);
    ref.step({ pads: { 0: pad(1 << 0), 1: pad(1 << 0) } });
    assert.equal(ref.rumbleState(), 0);
    assert.equal(ref.memory('rdram')!.read32(0x80002148), 0);

    // Enable Rumble Paks on ports 0 and 1.
    ref.setRumblePakMask(0b0011);
    cand.setRumblePakMask(0b0011);

    // Frame 1: P0 A held -> motor bit 0 ON, probe reads 0x80 bytes.
    ref.step({ pads: { 0: pad(1 << 0), 1: ZERO_INPUT } });
    assert.equal(ref.rumbleState(), 0b0001);
    assert.equal(ref.memory('rdram')!.read32(0x80002148), 0x80808080);

    // Capture checkpoint & raw V14 bytes while motor bit 0 is ON, then turn motor OFF.
    const cp = ref.captureCheckpoint!();
    const rawCp = ref.exportCheckpointBytes();
    ref.step({ pads: { 0: ZERO_INPUT, 1: ZERO_INPUT } });
    assert.equal(ref.rumbleState(), 0);

    // Restore opaque checkpoint -> motor bit 0 is ON again.
    ref.restoreCheckpoint!(cp);
    assert.equal(ref.rumbleState(), 0b0001);

    // Import raw V14 bytes into a fresh machine -> preserves pak mask and active motor.
    const fresh = await openRustN64Machine({
      wasm: wasmBytes,
      rom,
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'rumble-smoke',
      contentId: 'rumble-smoke-v1',
      activeSlots: [0, 1],
      localSlot: 0,
      delay: 0,
      checkpoint: rawCp,
      rdpWorkers: 0,
    });
    try {
      assert.equal(fresh.rumbleState(), 0b0001);
      // Clearing pak mask immediately turns off motor.
      fresh.setRumblePakMask(0);
      assert.equal(fresh.rumbleState(), 0);
    } finally {
      fresh.close();
    }

    // Rollback test: sync cand to ref's state, then withhold P1 pressing A for 2 frames.
    cand.importCheckpointBytes(rawCp, ref.frame);
    assert.equal(cand.rumbleState(), 0b0001);
    const fStart = ref.frame;
    const r1 = ref.step({ pads: { 0: ZERO_INPUT, 1: pad(1 << 0) } });
    const r2 = ref.step({ pads: { 0: ZERO_INPUT, 1: pad(1 << 0) } });
    assert.equal(ref.rumbleState(), 0b0010);

    // Cand predicts P1 idle -> motor turns off on frame fStart.
    cand.step({ pads: { 0: ZERO_INPUT }, arrivals: [] });
    assert.equal(cand.rumbleState(), 0);
    // Late P1 A arrives for fStart and fStart+1 -> rollback restores motor bit 1 ON!
    const c2 = cand.step({
      pads: { 0: ZERO_INPUT },
      arrivals: [
        { slot: 1, frame: fStart, pad: pad(1 << 0) },
        { slot: 1, frame: fStart + 1, pad: pad(1 << 0) },
      ],
    });
    assert.equal(cand.diagnostics().rollbacks, 1);
    assert.equal(cand.rumbleState(), 0b0010);
    assert.equal(c2.checkpointHash, r2.checkpointHash);
    assert.notEqual(r1.checkpointHash, null);
  } finally {
    ref.close();
    cand.close();
  }
  // Closed machine safely returns 0 and ignores mask updates.
  assert.equal(ref.rumbleState(), 0);
  ref.setRumblePakMask(0b1111);
  assert.equal(ref.rumbleState(), 0);
});

test('importCheckpointBytes establishes a confirmation floor without weakening missing-input detection', async () => {
  const host = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0, 1],
    localSlot: 0,
    delay: 0,
    rollbackMax: 12,
    rdpWorkers: 0,
  });
  let cp30Bytes: Uint8Array;
  try {
    for (let f = 0; f < 30; f++) {
      host.step({ pads: { 0: f === 1 ? pad(1 << 0) : pad(0, 20), 1: pad(0, -15) } });
    }
    assert.equal(host.frame, 30);
    cp30Bytes = host.exportCheckpointBytes();
  } finally {
    host.close();
  }

  for (const delay of [0, 2] as const) {
    const ctrl = await openRustN64Machine({
      wasm: wasmBytes,
      rom: fourCart,
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'three-frames-late',
      contentId: 'sunset-four-cart',
      activeSlots: [0, 1],
      localSlot: 0,
      delay,
      rollbackMax: 12,
      rdpWorkers: 0,
    });
    const guest = await openRustN64Machine({
      wasm: wasmBytes,
      rom: fourCart,
      format: 'cartridge',
      ramMiB: 4,
      gameId: 'three-frames-late',
      contentId: 'sunset-four-cart',
      activeSlots: [0, 1],
      localSlot: 0,
      delay,
      rollbackMax: 12,
      rdpWorkers: 0,
    });
    try {
      // Capture an earlier checkpoint at f=10 so we can verify restoreCheckpoint restores the earlier floor.
      for (let f = 0; f < 10; f++) {
        guest.step({ pads: { 0: ZERO_INPUT }, arrivals: [{ slot: 1, frame: f, pad: ZERO_INPUT }] });
      }
      const cp10 = guest.captureCheckpoint();

      // Synchronized all-peer rewind at f=30 -> immediate confirmed=true and captureCheckpoint() succeeds.
      ctrl.importCheckpointBytes(cp30Bytes, 30, { allPeersRewind: true });
      guest.importCheckpointBytes(cp30Bytes, 30, { allPeersRewind: true });
      assert.equal(guest.frame, 30);
      assert.equal(guest.diagnostics().confirmed, true, `delay=${delay}: expected confirmed immediately after import`);
      const cp30 = guest.captureCheckpoint();
      assert.equal(cp30.frame, 30);

      // 1. On-time steps f=30..45 stay confirmed on every single tick.
      for (let f = 30; f <= 45; f++) {
        const p0 = pad(1 << 0, f % 2 ? 35 : -25);
        const p1 = pad(1 << 0, f % 2 ? -40 : 30);
        const r = guest.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
        assert.equal(r.confirmed, true, `delay=${delay}: on-time step f=${f} must remain confirmed`);
        if (f === 31 || f === 35) {
          assert.equal(guest.captureCheckpoint().frame, f + 1);
        }
      }

      // 2. Re-import at f=30 (allPeersRewind), withhold arrival at f=32 -> MUST still detect unconfirmed and roll back cleanly!
      ctrl.importCheckpointBytes(cp30Bytes, 30, { allPeersRewind: true });
      guest.importCheckpointBytes(cp30Bytes, 30, { allPeersRewind: true });
      let withheldPad: PadInput | null = null;
      let sawUnconfirmed = false;
      for (let f = 30; f <= 38; f++) {
        const p0 = pad(1 << 0, 20);
        const p1 = f === 32 ? pad(1 << 0, -65, 25) : pad(0, 10);
        const cRes = ctrl.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
        assert.equal(cRes.confirmed, true);

        if (f === 32) {
          withheldPad = p1;
          const gRes = guest.step({ pads: { 0: p0 }, arrivals: [] });
          if (delay === 0) {
            assert.equal(gRes.confirmed, false, 'delay=0: missing f=32 must mark unconfirmed immediately');
            assert.throws(() => guest.captureCheckpoint(), /unconfirmed/i);
            sawUnconfirmed = true;
          }
        } else if (f === 32 + delay) {
          // For delay=2, applyFrame=34 executes on f=34 while still missing -> unconfirmed!
          const gRes = guest.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
          assert.equal(gRes.confirmed, false, `delay=${delay}: missing applyFrame=${32 + delay} must mark unconfirmed`);
          assert.throws(() => guest.captureCheckpoint(), /unconfirmed/i);
          sawUnconfirmed = true;
        } else if (f === 33 + delay) {
          // Deliver late f=32 alongside on-time f -> rollback and restore confirmed=true + parity!
          const gRes = guest.step({
            pads: { 0: p0 },
            arrivals: [
              { slot: 1, frame: 32, pad: withheldPad! },
              { slot: 1, frame: f, pad: p1 },
            ],
          });
          assert.equal(gRes.confirmed, true, `delay=${delay}: late arrival must restore confirmed=true`);
          assert.equal(gRes.checkpointHash, cRes.checkpointHash);
        } else {
          const gRes = guest.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
          if (f > 33 + delay) {
            assert.equal(gRes.confirmed, true);
            assert.equal(gRes.checkpointHash, cRes.checkpointHash);
          }
        }
      }
      assert.equal(sawUnconfirmed, true);
      assert.equal(guest.diagnostics().rollbacks, 1);
      assert.equal(guest.diagnostics().failedRollbacks, 0);
      assert.deepEqual(guest.memory('rdram')!.readBytes(), ctrl.memory('rdram')!.readBytes());

      // 3. Single-peer mid-match import (default allPeersRewind=false) with delay=2 and withheld
      // in-flight rows from f=28..29 MUST report confirmed=false until those rows arrive!
      if (delay > 0) {
        guest.importCheckpointBytes(cp30Bytes, 30);
        assert.equal(guest.diagnostics().confirmed, true, 'immediate boundary at f=30 is confirmed');
        const s30 = guest.step({
          pads: { 0: pad(1 << 0, 20) },
          arrivals: [{ slot: 1, frame: 30, pad: pad(0, 10) }],
        });
        assert.equal(s30.confirmed, false, 'single-peer import with missing f=28..29 must be unconfirmed');
        assert.throws(() => guest.captureCheckpoint(), /unconfirmed/i);
        const s31 = guest.step({
          pads: { 0: pad(1 << 0, 20) },
          arrivals: [
            { slot: 1, frame: 28, pad: pad(0, -15) },
            { slot: 1, frame: 29, pad: pad(0, -15) },
            { slot: 1, frame: 31, pad: pad(0, 10) },
          ],
        });
        assert.equal(s31.confirmed, true, 'resending in-flight f=28..29 restores confirmed=true');
      }

      // 3. Restoring cp30 preserves the f=30 floor; restoring cp10 restores the earlier floor (does NOT leak 30!).
      guest.restoreCheckpoint(cp30);
      assert.equal(guest.frame, 30);
      assert.equal(guest.diagnostics().confirmed, true);

      guest.restoreCheckpoint(cp10);
      assert.equal(guest.frame, 10);
      assert.equal(guest.diagnostics().confirmed, true);
      // Withhold f=10 (applyFrame = 10 + delay) and advance past applyFrame -> MUST report unconfirmed!
      for (let f = 10; f <= 10 + delay; f++) {
        const res = guest.step({
          pads: { 0: ZERO_INPUT },
          arrivals: f === 10 ? [] : [{ slot: 1, frame: f, pad: ZERO_INPUT }],
        });
        if (f === 10 + delay) {
          assert.equal(res.confirmed, false, `delay=${delay}: restored cp10 must not inherit imported floor 30`);
        }
      }
    } finally {
      ctrl.close();
      guest.close();
    }
  }
});

test('cartridge default stepBudget clears >2M-step frame-0 boot while explicit small stepBudget still faults', async () => {
  // Build a synthetic big-endian N64 cartridge that spins ~2.6M steps on frame 0 before
  // configuring a minimal 16x16 VI scanout, then idles cleanly on subsequent frames.
  const rom = new Uint8Array(0x1000 + (1 << 20));
  const dv = new DataView(rom.buffer);
  dv.setUint32(0, 0x80371240, false);
  dv.setUint32(8, 0x80001000, false);

  const code: number[] = [];
  const lui = (rt: number, imm: number) => code.push(((15 << 26) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const ori = (rt: number, rs: number, imm: number) =>
    code.push(((13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const addiu = (rt: number, rs: number, imm: number) =>
    code.push(((9 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const bne = (rs: number, rt: number, off: number) =>
    code.push(((5 << 26) | (rs << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const sw = (rt: number, off: number, base: number) =>
    code.push(((43 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const j = (addr: number) => code.push(((2 << 26) | ((addr >>> 2) & 0x03ffffff)) >>> 0);

  const [cnt, vi, tmp] = [8, 9, 10];
  // Burn 900,000 iterations * 3 instructions (~2.7M steps) before touching VI_CONTROL.
  const iters = 900_000;
  lui(cnt, iters >>> 16);
  ori(cnt, cnt, iters & 0xffff);
  const spinIdx = code.length;
  addiu(cnt, cnt, -1);
  bne(cnt, 0, spinIdx - (code.length + 1));
  code.push(0); // nop delay slot

  // Configure minimal progressive VI (16x16 RGBA32, 32 steps/line, V_SYNC=35).
  lui(vi, 0xa440);
  for (const [off, val] of [
    [0x00, 0x303],
    [0x04, 0x00004000],
    [0x08, 16],
    [0x0c, 0x3ff],
    [0x1c, 31],
    [0x24, 16],
    [0x28, 32],
    [0x30, 0x400],
    [0x34, 0x400],
    [0x18, 35],
  ]) {
    lui(tmp, val >>> 16);
    ori(tmp, tmp, val & 0xffff);
    sw(tmp, off, vi);
  }
  const idleAddr = 0x80001000 + code.length * 4;
  j(idleAddr);
  code.push(0);
  for (let i = 0; i < code.length; i++) dv.setUint32(0x1000 + i * 4, code[i]!, false);

  // 1. Default cartridge options (no stepBudget) must boot cleanly past 2.7M steps!
  const defaultCart = await openRustN64Machine({
    wasm: wasmBytes,
    rom,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'slow-boot-cart',
    contentId: 'slow-boot-v1',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    rdpWorkers: 0,
  });
  try {
    const f0 = defaultCart.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(f0.frame, 1);
    assert.ok(f0.picture);
    const f1 = defaultCart.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(f1.frame, 2);
  } finally {
    defaultCart.close();
  }

  // 2. Explicit 2_000_000 budget must still fault with fault=budget on frame 0!
  const capped = await openRustN64Machine({
    wasm: wasmBytes,
    rom,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'slow-boot-cart',
    contentId: 'slow-boot-v1',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    stepBudget: 2_000_000,
    rdpWorkers: 0,
  });
  try {
    assert.throws(() => capped.step({ pads: { 0: ZERO_INPUT } }), /fault=budget/);
  } finally {
    capped.close();
  }

  // 3. Invalid stepBudget rejects with RangeError.
  await assert.rejects(
    openRustN64Machine({
      wasm: wasmBytes,
      rom,
      format: 'cartridge',
      gameId: 'slow-boot-cart',
      contentId: 'slow-boot-v1',
      stepBudget: 0,
      rdpWorkers: 0,
    }),
    RangeError,
  );
});

test('double close is idempotent, post-close APIs reject cleanly, and importCheckpointBytes clears halt state', async () => {
  const healthy = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    rdpWorkers: 0,
  });
  let cpBytes: Uint8Array;
  let cp: MachineCheckpoint;
  try {
    healthy.step({ pads: { 0: ZERO_INPUT } });
    cpBytes = healthy.exportCheckpointBytes();
    cp = healthy.captureCheckpoint();
  } finally {
    healthy.close();
  }

  // Double close must be a safe no-op, and all post-close mutators/readers must reject cleanly.
  assert.doesNotThrow(() => healthy.close());
  assert.throws(() => healthy.step({ pads: { 0: ZERO_INPUT } }), /closed/i);
  assert.throws(() => healthy.captureCheckpoint(), /closed/i);
  assert.throws(() => healthy.restoreCheckpoint(cp), /closed/i);
  assert.throws(() => healthy.exportCheckpointBytes(), /closed/i);
  assert.throws(() => healthy.importCheckpointBytes(cpBytes, 1), /closed/i);
  await assert.rejects(() => healthy.checkpointDigest(), /closed/i);
  assert.equal(healthy.memory('rdram')?.read32(0x80000000), null);
  assert.equal(healthy.memory('rdram')?.readBytes(), null);

  // Halted machine recovers cleanly via importCheckpointBytes (clears cached haltMessage).
  const halted = await openRustN64Machine({
    wasm: wasmBytes,
    rom: fourCart,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'three-frames-late',
    contentId: 'sunset-four-cart',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    stepBudget: 16,
    rdpWorkers: 0,
  });
  try {
    assert.throws(() => halted.step({ pads: { 0: ZERO_INPUT } }), /fault=budget/);
    halted.importCheckpointBytes(cpBytes, 5);
    assert.equal(halted.frame, 5);
    assert.doesNotThrow(() => halted.close());
    assert.doesNotThrow(() => halted.close());
  } finally {
    halted.close();
  }
});

test('silent AI DMA returns audio: null without PCM allocation and steady-state frames reuse MachinePicture', async () => {
  // Synthetic cartridge that DMAs 8 all-zero stereo frames (silent AI DMA) on frame 0.
  const rom = new Uint8Array(0x1000 + (1 << 20));
  const dv = new DataView(rom.buffer);
  dv.setUint32(0, 0x80371240, false);
  dv.setUint32(8, 0x80001000, false);

  const code: number[] = [];
  const lui = (rt: number, imm: number) => code.push(((15 << 26) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const ori = (rt: number, rs: number, imm: number) =>
    code.push(((13 << 26) | (rs << 21) | (rt << 16) | (imm & 0xffff)) >>> 0);
  const sw = (rt: number, off: number, base: number) =>
    code.push(((43 << 26) | (base << 21) | (rt << 16) | (off & 0xffff)) >>> 0);
  const j = (addr: number) => code.push(((2 << 26) | ((addr >>> 2) & 0x03ffffff)) >>> 0);

  const [vi, ai, tmp] = [8, 9, 10];
  lui(vi, 0xa440);
  for (const [off, val] of [
    [0x00, 0x303],
    [0x04, 0x00004000],
    [0x08, 16],
    [0x0c, 0x3ff],
    [0x1c, 31],
    [0x24, 16],
    [0x28, 32],
    [0x30, 0x400],
    [0x34, 0x400],
    [0x18, 35],
  ]) {
    lui(tmp, val >>> 16);
    ori(tmp, tmp, val & 0xffff);
    sw(tmp, off, vi);
  }
  lui(ai, 0xa450);
  ori(tmp, 0, 1);
  sw(tmp, 0x08, ai);
  ori(tmp, 0, 20);
  sw(tmp, 0x10, ai);
  ori(tmp, 0, 15);
  sw(tmp, 0x14, ai);
  ori(tmp, 0, 0x2000);
  sw(tmp, 0x00, ai);
  ori(tmp, 0, 32);
  sw(tmp, 0x04, ai); // 8 silent (all-zero) stereo frames at 0x2000
  const loopAddr = 0x80001000 + code.length * 4;
  j(loopAddr);
  code.push(0);
  for (let i = 0; i < code.length; i++) dv.setUint32(0x1000 + i * 4, code[i]!, false);

  const machine = await openRustN64Machine({
    wasm: wasmBytes,
    rom,
    format: 'cartridge',
    ramMiB: 4,
    gameId: 'silent-ai-test',
    contentId: 'silent-ai-v1',
    activeSlots: [0],
    localSlot: 0,
    delay: 0,
    rdpWorkers: 0,
  });
  try {
    const f1 = machine.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(f1.audio, null, 'all-zero silent AI DMA should return audio: null');
    assert.ok(f1.picture);
    const f2 = machine.step({ pads: { 0: ZERO_INPUT } });
    assert.equal(f2.audio, null);
    assert.equal(f2.picture, f1.picture, 'steady-state frame with unchanged dimensions should reuse MachinePicture');
  } finally {
    machine.close();
  }
});

test('snapshot slots reject stale corrections after wrap and trace samples retain chronological order', async () => {
  for (const paged of [true, false]) {
    const m = await openRustN64Machine({
      wasm: wasmBytes, rom: fourCart, format: 'cartridge', ramMiB: 4,
      gameId: 'three-frames-late', contentId: 'sunset-four-cart',
      activeSlots: [0, 1], localSlot: 0, delay: 0, rollbackMax: 2, paged,
      stepTrace: { maxSamples: 3 },
    });
    try {
      for (let f = 0; f < 8; f++) m.step({ pads: { 0: ZERO_INPUT, 1: ZERO_INPUT } });
      const prior = m.diagnostics().stepTrace!;
      assert.deepEqual(prior.samples.map(s => s.frame), [6, 7, 8]);
      m.step({ pads: { 0: ZERO_INPUT }, arrivals: [{ slot: 1, frame: 6, pad: pad(1) }] });
      assert.equal(m.diagnostics().replayFrames, 2);
      assert.deepEqual(m.diagnostics().stepTrace!.samples.map(s => s.frame), [7, 8, 9]);
      assert.deepEqual(prior.samples.map(s => s.frame), [6, 7, 8]);
      // Frame 5 aliases frame 8. A tag mismatch must fail before restoring that pointer.
      assert.throws(() => m.step({
        pads: { 0: ZERO_INPUT }, arrivals: [{ slot: 1, frame: 5, pad: pad(1) }],
      }), /outside retained window/);
      assert.equal(m.diagnostics().failedRollbacks, 1);
    } finally {
      m.close();
    }
  }
});
