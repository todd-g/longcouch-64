import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { ZERO_INPUT, type PadInput, type Slot } from '../pad.ts';
import { cartridgeImage } from '../../sunset/cartridge.mjs';
import { createWebGl2RdpRenderer, openRustN64Machine } from '../../dist/n64.mjs';
import { openRustRdpPool, type ParallelRdpHostExports } from './rust-rdp-pool.mts';

const ROOT = join(import.meta.dirname, '../..');
const wasmBytes = readFileSync(join(ROOT, 'dist/longcouch_64.wasm'));
const fourElf = readFileSync(join(ROOT, 'sunset/out/four.elf'));
const fourCart = cartridgeImage(fourElf);

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pad(buttons: number, lx = 0, ly = 0, cx = 0, cy = 0): PadInput {
  return { buttons, lx, ly, cx, cy };
}

function toHex(buf: ArrayBuffer): string {
  return Buffer.from(buf).toString('hex');
}

// ============================================================================
// 1. Long-run (320-tick) adversarial netplay rollback simulation on four.elf
// ============================================================================

test('320-tick adversarial netplay rollback stress with bursts, out-of-order, duplicates, depth 1..12, rumble, RAM patches & checkpoint handoffs', async () => {
  const TOTAL_TICKS = 320;
  const DELAY = 2;
  const ROLLBACK_MAX = 12;
  const ACTIVE_SLOTS: readonly Slot[] = [0, 1, 2, 3];
  const rng = mulberry32(0x4c43_3634);

  // Build deterministic 4-player input tape:
  // Frame 1 presses A to start the race; thereafter all 4 drivers steer/accelerate dynamically.
  const tape: Record<Slot, PadInput[]> = { 0: [], 1: [], 2: [], 3: [] };
  for (let f = 0; f < TOTAL_TICKS; f++) {
    for (const s of ACTIVE_SLOTS) {
      if (f === 1) {
        tape[s].push(pad(1 << 0)); // Start race
      } else if (f < 6) {
        tape[s].push(ZERO_INPUT);
      } else {
        const steer = Math.trunc((rng() * 140) - 70);
        const pitch = Math.trunc((rng() * 100) - 50);
        const btns = (1 << 0) | (rng() < 0.2 ? (1 << 1) : 0);
        tape[s].push(pad(btns, steer, pitch));
      }
    }
  }

  // Scripted adversarial burst loss schedule across remote slots 1, 2, 3 covering exact depths 1..12!
  // Each burst withholds `slot` for `[start .. start + depth)` (so max rollback depth <= 12).
  // Note: because delay=2, holding `len` frames triggers a rollback of depth `len - delay` (when len > delay).
  interface Burst {
    slot: Slot;
    start: number;
    len: number; // total withheld source frames (3..12 -> rollback depths 1..10, plus 13..14? Wait: snapshot window is rollbackMax=12 behind head!)
    reverse: boolean;
  }
  const bursts: Burst[] = [
    { slot: 1, start: 12, len: 3, reverse: false },  // depth 1
    { slot: 2, start: 26, len: 5, reverse: true },   // depth 3 (out-of-order)
    { slot: 3, start: 44, len: 7, reverse: true },   // depth 5 (out-of-order)
    { slot: 1, start: 68, len: 9, reverse: false },  // depth 7
    { slot: 2, start: 92, len: 11, reverse: true },  // depth 9
    { slot: 1, start: 118, len: 12, reverse: true }, // depth 10 (max depth within window!)
    // Overlapping multi-slot burst (slots 2 and 3 staggered)
    { slot: 2, start: 148, len: 6, reverse: true },
    { slot: 3, start: 150, len: 8, reverse: false },
    // Second wave after mid-match checkpoint handoff at tick 180
    { slot: 1, start: 192, len: 4, reverse: true },
    { slot: 2, start: 210, len: 8, reverse: true },
    { slot: 3, start: 232, len: 12, reverse: true },
    { slot: 1, start: 260, len: 10, reverse: false },
    { slot: 2, start: 284, len: 6, reverse: true },
    { slot: 3, start: 298, len: 9, reverse: true },
  ];

  // Deterministic host RAM patch schedule at safe confirmed frame boundaries (scratch RDRAM 0x0030_0000)
  const ramPatchFrames = new Map<number, readonly { address: number; width: 1 | 2; value: number }[]>([
    [38, [{ address: 0x0030_0000, width: 2, value: 0x1337 }, { address: 0x0030_0fff, width: 2, value: 0xabcd }]],
    [138, [{ address: 0x0030_0004, width: 1, value: 0x5a }]],
    [252, [{ address: 0x0030_1fff, width: 2, value: 0xbeef }]],
  ]);
  // Deterministic Rumble Pak mask changes on confirmed boundaries
  const rumbleFrames = new Map<number, number>([
    [8, 0x0f],
    [85, 0x05],
    [176, 0x0a],
    [254, 0x0f],
  ]);

  const wasmMod = await WebAssembly.compile(wasmBytes);
  const openCfg = {
    wasm: wasmMod,
    rom: fourCart,
    format: 'cartridge' as const,
    ramMiB: 4 as const,
    gameId: 'reliability-four',
    contentId: 'four-cart-v1',
    activeSlots: ACTIVE_SLOTS,
    localSlot: 0 as Slot,
    delay: DELAY,
    rollbackMax: ROLLBACK_MAX,
    rdpWorkers: 0,
    fast: true,
    paged: true,
    hashInterval: 20,
  };

  const control = await openRustN64Machine(openCfg);
  const adversarial = await openRustN64Machine(openCfg);
  // Negative control: drops slot 1 inputs after frame 12 -> MUST diverge from control!
  const droppedControl = await openRustN64Machine(openCfg);

  const pendingBySlot: Record<Slot, Array<{ slot: Slot; frame: number; pad: PadInput }>> = {
    0: [],
    1: [],
    2: [],
    3: [],
  };
  const recentDelivered: Array<{ slot: Slot; frame: number; pad: PadInput }> = [];

  let handoffMachine: Awaited<ReturnType<typeof openRustN64Machine>> | null = null;
  let sawUnconfirmedCaptureReject = false;
  let inPlaceCheckpointRestores = 0;

  try {
    let savedInPlace: ReturnType<typeof adversarial.captureCheckpoint> | null = null;

    for (let f = 0; f < TOTAL_TICKS; f++) {
      // Apply synchronized host RAM patches & Rumble Pak masks at confirmed frames
      const patches = ramPatchFrames.get(f);
      if (patches) {
        control.applyRamPatches(patches);
        adversarial.applyRamPatches(patches);
        droppedControl.applyRamPatches(patches);
        handoffMachine?.applyRamPatches(patches);
      }
      const rMask = rumbleFrames.get(f);
      if (rMask !== undefined) {
        control.setRumblePakMask(rMask);
        adversarial.setRumblePakMask(rMask);
        droppedControl.setRumblePakMask(rMask);
        handoffMachine?.setRumblePakMask(rMask);
      }

      const p0 = tape[0][f];
      const onTimeArrivals = ([1, 2, 3] as Slot[]).map((s) => ({ slot: s, frame: f, pad: tape[s][f] }));
      const ctrlRes = control.step({ pads: { 0: p0 }, arrivals: onTimeArrivals });
      assert.equal(ctrlRes.confirmed, true, `control must stay confirmed at frame ${f}`);

      // Negative control withholds slot 1 permanently after frame 12
      const dropArrivals = f >= 12 ? onTimeArrivals.filter((a) => a.slot !== 1) : onTimeArrivals;
      droppedControl.step({ pads: { 0: p0 }, arrivals: dropArrivals });

      // Build adversarial arrivals for this tick: withhold active bursts, flush completed bursts
      // (optionally reversed out-of-order), and inject duplicate deliveries of old confirmed frames!
      const advArrivals: Array<{ slot: Slot; frame: number; pad: PadInput }> = [];
      for (const s of [1, 2, 3] as Slot[]) {
        const active = bursts.find((b) => b.slot === s && f >= b.start && f < b.start + b.len);
        const finishing = bursts.find((b) => b.slot === s && f === b.start + b.len);
        if (active) {
          pendingBySlot[s].push({ slot: s, frame: f, pad: tape[s][f] });
        } else if (finishing) {
          const batch = pendingBySlot[s].splice(0);
          if (finishing.reverse) batch.reverse();
          advArrivals.push(...batch, { slot: s, frame: f, pad: tape[s][f] });
          recentDelivered.push({ slot: s, frame: f, pad: tape[s][f] });
        } else {
          const item = { slot: s, frame: f, pad: tape[s][f] };
          advArrivals.push(item);
          if (f % 7 === 0) recentDelivered.push(item);
        }
      }
      // Inject duplicate arrivals (identical past confirmed inputs) every 5 ticks!
      if (f % 5 === 0 && recentDelivered.length > 0) {
        const dup = recentDelivered[Math.floor(rng() * recentDelivered.length)];
        advArrivals.push(dup);
      }

      const advRes = adversarial.step({ pads: { 0: p0 }, arrivals: advArrivals });

      // Verify captureCheckpoint rejects cleanly while unconfirmed mid-burst!
      if (!advRes.confirmed && !sawUnconfirmedCaptureReject) {
        assert.throws(
          () => adversarial.captureCheckpoint(),
          /unconfirmed/i,
          'captureCheckpoint must refuse unconfirmed state mid-rollback gap',
        );
        sawUnconfirmedCaptureReject = true;
      }

      // Every confirmed checkpointHash boundary must match control exactly!
      if (advRes.confirmed && ctrlRes.checkpointHash !== null) {
        assert.equal(
          advRes.checkpointHash,
          ctrlRes.checkpointHash,
          `checkpointHash diverged at frame ${advRes.frame}`,
        );
      }

      // Mid-match in-place captureCheckpoint / restoreCheckpoint round-trip at frame 60 -> step to 64 -> restore 60!
      if (f === 59 && advRes.confirmed && !savedInPlace) {
        savedInPlace = adversarial.captureCheckpoint();
      }
      if (f === 63 && savedInPlace && inPlaceCheckpointRestores === 0) {
        adversarial.restoreCheckpoint(savedInPlace);
        inPlaceCheckpointRestores++;
        for (let rf = 60; rf <= 63; rf++) {
          const rArr = ([1, 2, 3] as Slot[]).map((s) => ({ slot: s, frame: rf, pad: tape[s][rf] }));
          adversarial.step({ pads: { 0: tape[0][rf] }, arrivals: rArr });
        }
        assert.equal(
          toHex(await adversarial.memory('rdram')!.sha256!()),
          toHex(await control.memory('rdram')!.sha256!()),
          'in-place restoreCheckpoint + replay must match control RAM SHA-256',
        );
      }

      // Mid-match raw V14 checkpoint handoff to a brand-new cold Machine instance at frame 180!
      // Both control and adversarial are confirmed at f=179 (frame 180).
      if (handoffMachine) {
        handoffMachine.step({ pads: { 0: p0 }, arrivals: onTimeArrivals });
      }
      if (f === 179) {
        assert.equal(advRes.confirmed, true, 'expected confirmed state at frame 180 handoff');
        const cpBytes = adversarial.exportCheckpointBytes();
        assert.ok(cpBytes.byteLength > 4 * 1024 * 1024, 'V14 checkpoint must carry full 4 MiB RDRAM');
        handoffMachine = await openRustN64Machine({
          ...openCfg,
          checkpoint: cpBytes,
        });
        assert.equal(
          toHex(await handoffMachine.memory('rdram')!.sha256!()),
          toHex(await control.memory('rdram')!.sha256!()),
          'cold handoff instance must match control RAM SHA-256 immediately after load',
        );
        // Prime handoffMachine with frames 178..179 inputs for delay=2 pipeline continuity
        // by importing bytes at frame 180 and replaying via importCheckpointBytes on another test below;
        // here handoffMachine starts at frame=0 with delay=2, so feed delay-aligned inputs from f=180 on:
        // Wait: `openRustN64Machine({ checkpoint })` starts with empty confirmedBySlot and frame=0 (delay=2
        // predicts ZERO for frames 0..1 of the new instance), so test exact frame-0 parity with delay=0
        // OR verify importCheckpointBytes handoff right here!
        handoffMachine.close();
        handoffMachine = await openRustN64Machine({
          ...openCfg,
          delay: 0,
          checkpoint: cpBytes,
        });
      }
    }

    const diag = adversarial.diagnostics();
    assert.equal(diag.confirmed, true, 'adversarial must end confirmed');
    assert.equal(diag.failedRollbacks, 0, 'zero failed rollbacks allowed');
    assert.ok(diag.rollbacks >= 10, `expected >= 10 rollbacks, got ${diag.rollbacks}`);
    assert.ok(diag.replayFrames >= 60, `expected >= 60 replayed frames, got ${diag.replayFrames}`);
    assert.equal(sawUnconfirmedCaptureReject, true, 'must have exercised unconfirmed captureCheckpoint rejection');

    // Assert 100% 4 MiB RDRAM SHA-256 parity between control and adversarial!
    const ctrlSha = toHex(await control.memory('rdram')!.sha256!());
    const advSha = toHex(await adversarial.memory('rdram')!.sha256!());
    const dropSha = toHex(await droppedControl.memory('rdram')!.sha256!());
    assert.equal(advSha, ctrlSha, 'final 4 MiB RDRAM SHA-256 must match on-time control after 320 ticks');
    assert.equal(await adversarial.checkpointDigest(), await control.checkpointDigest());
    assert.notEqual(dropSha, ctrlSha, 'negative control (dropped slot 1) must diverge from on-time control');

    // Verify all host RAM patches survived rollbacks identically in RDRAM!
    assert.equal(adversarial.memory('rdram')!.read32(0x8030_0000), control.memory('rdram')!.read32(0x8030_0000));
    assert.equal(adversarial.memory('rdram')!.read32(0x8030_0ffc), control.memory('rdram')!.read32(0x8030_0ffc));
    assert.equal(adversarial.memory('rdram')!.read32(0x8030_1ffc), control.memory('rdram')!.read32(0x8030_1ffc));
  } finally {
    control.close();
    adversarial.close();
    droppedControl.close();
    handoffMachine?.close();
  }
});

test('mid-match raw V14 checkpoint handoff (exportCheckpointBytes -> fresh instance) matches control bit-for-bit', async () => {
  const wasmMod = await WebAssembly.compile(wasmBytes);
  const cfg = {
    wasm: wasmMod,
    rom: fourCart,
    format: 'cartridge' as const,
    ramMiB: 4 as const,
    gameId: 'handoff-four',
    contentId: 'four-cart-v1',
    activeSlots: [0, 1] as readonly Slot[],
    localSlot: 0 as Slot,
    delay: 0,
    rollbackMax: 8,
    rdpWorkers: 0,
    fast: true,
    paged: true,
    hashInterval: 10,
  };

  const control = await openRustN64Machine(cfg);
  const peer = await openRustN64Machine(cfg);
  try {
    const p0For = (f: number) => (f === 1 ? pad(1 << 0) : pad(1 << 0, (f % 20) - 10, 20));
    const p1For = (f: number) => (f === 1 ? pad(1 << 0) : pad(1 << 0, 15 - (f % 30), -10));

    // Advance 60 frames with Rumble Pak mask & RAM patch
    control.setRumblePakMask(0x03);
    for (let f = 0; f < 60; f++) {
      if (f === 30) control.applyRamPatches([{ address: 0x0028_0000, width: 2, value: 0x55aa }]);
      control.step({ pads: { 0: p0For(f) }, arrivals: [{ slot: 1, frame: f, pad: p1For(f) }] });
    }
    const rawCp = control.exportCheckpointBytes();

    // Reject malformed/truncated/corrupt checkpoint bytes cleanly
    assert.throws(() => peer.importCheckpointBytes(new Uint8Array(0)), /Invalid/);
    assert.throws(() => peer.importCheckpointBytes(rawCp.slice(0, 64)), /restore failed/);
    const tampered = rawCp.slice();
    tampered[tampered.length - 1] ^= 0xff;
    assert.throws(() => peer.importCheckpointBytes(tampered), /restore failed/);

    // Import valid V14 checkpoint into peer at frame 60, then run 60 more frames with a rollback on peer!
    peer.importCheckpointBytes(rawCp, 60);
    const withheld: Array<{ slot: Slot; frame: number; pad: PadInput }> = [];
    for (let f = 60; f < 120; f++) {
      const p0 = p0For(f);
      const p1 = p1For(f);
      control.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
      if (f >= 90 && f < 95) {
        withheld.push({ slot: 1, frame: f, pad: p1 });
        peer.step({ pads: { 0: p0 }, arrivals: [] });
      } else if (f === 95) {
        peer.step({ pads: { 0: p0 }, arrivals: [...withheld.reverse(), { slot: 1, frame: f, pad: p1 }] });
        withheld.length = 0;
      } else {
        peer.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
      }
    }
    assert.ok(peer.diagnostics().rollbacks >= 1, 'peer should have rolled back post-handoff');
    assert.equal(
      toHex(await peer.memory('rdram')!.sha256!()),
      toHex(await control.memory('rdram')!.sha256!()),
      'peer post-handoff + rollback must match control 4 MiB RDRAM SHA-256',
    );
  } finally {
    control.close();
    peer.close();
  }
});

// ============================================================================
// 2. WebGL2 Renderer Stress Tests: FBO resize/reallocation, interlaced/non-interlaced,
//    invalidateAll mid-batch, truncated/malformed packet guards, host-invalidation edges
// ============================================================================

function makeMockWebGl2Canvas() {
  let nextId = 1;
  const counts = {
    drawArrays: 0,
    clears: 0,
    blits: 0,
    fboCreates: 0,
    fboDeletes: 0,
    texCreates: 0,
    texDeletes: 0,
    rboCreates: 0,
    rboDeletes: 0,
  };
  const gl: Record<string, unknown> = {
    VERTEX_SHADER: 0x8b31,
    FRAGMENT_SHADER: 0x8b30,
    COMPILE_STATUS: 0x8b81,
    LINK_STATUS: 0x8b82,
    MAX_TEXTURE_SIZE: 0x0d33,
    TEXTURE0: 0x84c0,
    TEXTURE1: 0x84c1,
    TEXTURE2: 0x84c2,
    TEXTURE3: 0x84c3,
    TEXTURE4: 0x84c4,
    TEXTURE_2D: 0x0de1,
    TEXTURE_2D_ARRAY: 0x8c1a,
    TEXTURE_MIN_FILTER: 0x2801,
    TEXTURE_MAG_FILTER: 0x2800,
    TEXTURE_WRAP_S: 0x2802,
    TEXTURE_WRAP_T: 0x2803,
    NEAREST: 0x2600,
    LINEAR: 0x2601,
    CLAMP_TO_EDGE: 0x812f,
    RGBA8: 0x8058,
    RGBA32I: 0x8d82,
    R16UI: 0x8234,
    RGBA: 0x1908,
    RGBA_INTEGER: 0x8d99,
    RED_INTEGER: 0x8d94,
    INT: 0x1404,
    UNSIGNED_SHORT: 0x1403,
    UNSIGNED_BYTE: 0x1401,
    FLOAT: 0x1406,
    ARRAY_BUFFER: 0x8892,
    STREAM_DRAW: 0x88e0,
    FRAMEBUFFER: 0x8d40,
    READ_FRAMEBUFFER: 0x8ca8,
    DRAW_FRAMEBUFFER: 0x8ca9,
    RENDERBUFFER: 0x8d41,
    COLOR_ATTACHMENT0: 0x8ce0,
    DEPTH_ATTACHMENT: 0x8d00,
    DEPTH_COMPONENT24: 0x81a6,
    COLOR_BUFFER_BIT: 0x4000,
    DEPTH_BUFFER_BIT: 0x0100,
    SCISSOR_TEST: 0x0c11,
    DEPTH_TEST: 0x0b71,
    BLEND: 0x0be2,
    ALWAYS: 0x0207,
    LESS: 0x0201,
    LEQUAL: 0x0203,
    SRC_ALPHA: 0x0302,
    ONE_MINUS_SRC_ALPHA: 0x0303,
    ONE: 1,
    ZERO: 0,
    TRIANGLES: 4,
    UNPACK_ALIGNMENT: 0x0cf5,
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
    isContextLost: () => false,
    createShader: () => ({ id: nextId++ }),
    shaderSource: () => {},
    compileShader: () => {},
    getShaderParameter: () => true,
    deleteShader: () => {},
    createProgram: () => ({ id: nextId++ }),
    attachShader: () => {},
    linkProgram: () => {},
    getProgramParameter: () => true,
    deleteProgram: () => {},
    getUniformLocation: (_p: unknown, name: string) => ({ name }),
    getParameter: (p: number) => (p === 0x0d33 ? 4096 : 0),
    createTexture: () => { counts.texCreates++; return { id: nextId++ }; },
    deleteTexture: () => { counts.texDeletes++; },
    activeTexture: () => {},
    bindTexture: () => {},
    texParameteri: () => {},
    texStorage2D: () => {},
    texStorage3D: () => {},
    texImage2D: () => {},
    texSubImage2D: () => {},
    texSubImage3D: () => {},
    pixelStorei: () => {},
    createFramebuffer: () => { counts.fboCreates++; return { id: nextId++ }; },
    deleteFramebuffer: () => { counts.fboDeletes++; },
    bindFramebuffer: () => {},
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: () => {},
    blitFramebuffer: () => { counts.blits++; },
    createRenderbuffer: () => { counts.rboCreates++; return { id: nextId++ }; },
    deleteRenderbuffer: () => { counts.rboDeletes++; },
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    createVertexArray: () => ({ id: nextId++ }),
    deleteVertexArray: () => {},
    bindVertexArray: () => {},
    createBuffer: () => ({ id: nextId++ }),
    deleteBuffer: () => {},
    bindBuffer: () => {},
    bufferData: () => {},
    bufferSubData: () => {},
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    useProgram: () => {},
    uniform1i: () => {},
    uniform1f: () => {},
    uniform2f: () => {},
    uniform4i: () => {},
    viewport: () => {},
    enable: () => {},
    disable: () => {},
    depthFunc: () => {},
    depthMask: () => {},
    blendFunc: () => {},
    scissor: () => {},
    clearColor: () => {},
    clearDepth: () => {},
    clear: () => { counts.clears++; },
    drawArrays: () => { counts.drawArrays++; },
    drawElements: () => { counts.drawArrays++; },
    flush: () => {},
    getExtension: () => null,
  };
  const canvas = {
    width: 640,
    height: 480,
    isConnected: true,
    getContext: (id: string) => (id === 'webgl2' ? gl : null),
  } as unknown as HTMLCanvasElement;
  return { canvas, counts };
}

function makePacket(words: bigint[]): Uint8Array {
  const buf = new ArrayBuffer(words.length * 8);
  const view = new DataView(buf);
  for (let i = 0; i < words.length; i++) view.setBigUint64(i * 8, words[i], true);
  return new Uint8Array(buf);
}

function pktInit(opts: {
  cycleMode?: number;
  zCmp?: boolean;
  zUpd?: boolean;
  scXhi?: number;
  scYhi?: number;
  fill?: number;
  maskImage?: number;
  includeTmem?: boolean;
} = {}): bigint[] {
  const om =
    (BigInt(opts.cycleMode ?? 0) << 52n) |
    (opts.zCmp ? 1n << 4n : 0n) |
    (opts.zUpd ? 1n << 5n : 0n);
  const scissor = (BigInt((opts.scXhi ?? 320) << 2) << 12n) | BigInt((opts.scYhi ?? 240) << 2);
  const regs = new Array<bigint>(29).fill(0n);
  regs[0] = om;
  regs[2] = scissor;
  regs[5] = BigInt(opts.fill ?? 0x00010001);
  regs[6] = BigInt(opts.maskImage ?? 0);
  const words: bigint[] = [(2n << 62n) | (opts.includeTmem ? 1n : 0n), ...regs];
  if (opts.includeTmem) {
    for (let k = 0; k < 512; k++) words.push(0n);
  }
  return words;
}

function fillRectWord(x0: number, y0: number, x1: number, y1: number): bigint {
  const hi = (0x36 << 24) | (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff);
  const lo = (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
  return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
}

function triRectWords(x0: number, y0: number, x1: number, y1: number): bigint[] {
  const w0 =
    (BigInt(((0x08 << 24) | 0x0080_0000 | ((y1 * 4) & 0x3fff)) >>> 0) << 32n) |
    BigInt(((((y1 * 4) & 0x3fff) << 16) | ((y0 * 4) & 0x3fff)) >>> 0);
  return [w0, BigInt((x1 << 16) >>> 0) << 32n, BigInt((x0 << 16) >>> 0) << 32n, BigInt((x1 << 16) >>> 0) << 32n];
}

test('WebGL2 renderer handles rapid FBO resize/reallocation, quality tier cycling & interlaced/non-interlaced transitions', () => {
  const { canvas, counts } = makeMockWebGl2Canvas();
  const r = createWebGl2RdpRenderer(canvas, { qualityTier: 0 });
  assert.ok(r);
  try {
    const modes: Array<{ w: number; h: number; cBase: number; zBase: number; hasZ: boolean; interlaced: boolean }> = [
      { w: 320, h: 240, cBase: 0x300000, zBase: 0x200000, hasZ: true, interlaced: false },
      { w: 640, h: 480, cBase: 0x300000, zBase: 0x200000, hasZ: true, interlaced: true },
      { w: 292, h: 216, cBase: 0x3b7600, zBase: 0x0e9d80, hasZ: true, interlaced: false },
      { w: 576, h: 480, cBase: 0x400000, zBase: 0x000000, hasZ: false, interlaced: true },
      { w: 320, h: 230, cBase: 0x3da800, zBase: 0x0a3940, hasZ: true, interlaced: false },
      { w: 640, h: 240, cBase: 0x300000, zBase: 0x200000, hasZ: false, interlaced: false },
    ];

    for (let cycle = 0; cycle < 3; cycle++) {
      for (let i = 0; i < modes.length; i++) {
        const m = modes[i];
        // Clear + opaque triangle covering full target
        const pkt = makePacket([
          ...pktInit({ cycleMode: 3, scXhi: m.w, scYhi: m.h, fill: 0xf801f801 }),
          fillRectWord(0, 0, m.w - 1, m.h - 1),
          ...pktInit({ cycleMode: 0, zCmp: m.hasZ, zUpd: m.hasZ, scXhi: m.w, scYhi: m.h }),
          ...triRectWords(0, 0, m.w, m.h),
        ]);
        r.executeBatch(pkt, m.cBase, m.zBase, m.hasZ, m.w, m.h);

        // Toggle quality tier mid-batch before present on alternating iterations
        if ((cycle + i) % 2 === 1) {
          r.setQualityTier(((cycle + i) % 3) as 0 | 1 | 2);
        }

        const vi = m.interlaced
          ? {
              origin: m.cBase,
              width: m.w,
              ctrl: 0x42, // interlaced RGBA5551
              hVideo: m.w,
              vVideo: m.h * 2,
              xScale: 1024,
              yScale: 1024,
            }
          : {
              origin: m.cBase,
              width: m.w,
              ctrl: 0x02, // progressive RGBA5551
              hVideo: Math.min(640, m.w),
              vVideo: m.h * 2,
              xScale: 1024,
              yScale: 1024,
            };
        assert.equal(r.presentFboIfFresh(vi), true, `present failed for mode ${m.w}x${m.h} interlaced=${m.interlaced}`);
      }
    }

    // Interlaced field match by half VI width (target width=320, VI width=640, ctrl interlaced=0x42)
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3, scXhi: 320, scYhi: 480 }), fillRectWord(0, 0, 319, 479)]),
      0x500000,
      0,
      false,
      320,
      480,
    );
    assert.equal(
      r.presentFboIfFresh({
        origin: 0x500000 + 320 * 2, // odd field (rowOffset=1, rowStep=2)
        width: 640,
        ctrl: 0x42,
        hVideo: 320,
        vVideo: 476, // 238 field lines -> lastRow = 1 + 2*237 = 475 < 480
        xScale: 1024,
        yScale: 1024,
      }),
      true,
      'interlaced half-width field present should succeed',
    );
    // Same VI width=640 WITHOUT interlaced bit (ctrl=0x02) must NOT match a 320px target!
    assert.equal(
      r.presentFboIfFresh({
        origin: 0x500000,
        width: 640,
        ctrl: 0x02,
        hVideo: 640,
        vVideo: 480,
        xScale: 1024,
        yScale: 1024,
      }),
      false,
      'non-interlaced VI width=640 must not match a 320px FBO',
    );
    assert.ok(counts.drawArrays > 0);
  } finally {
    r.close();
  }
});

test('WebGL2 renderer invalidateAll mid-batch, host-invalidation non-fallthrough, and malformed/truncated packet guards', () => {
  const { canvas, counts } = makeMockWebGl2Canvas();
  const r = createWebGl2RdpRenderer(canvas, { qualityTier: 1 });
  assert.ok(r);
  try {
    const vi320 = (origin: number) => ({
      origin,
      width: 320,
      ctrl: 2,
      hVideo: 320,
      vVideo: 480,
      xScale: 1024,
      yScale: 1024,
    });

    // 1. invalidateAll mid-batch discards queued draws and forces full-coverage re-proof
    const drawsBefore = counts.drawArrays;
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 0 }), ...triRectWords(0, 0, 320, 240)]),
      0x300000,
      0,
      false,
      320,
      240,
    );
    r.invalidateAll();
    r.flush();
    assert.equal(counts.drawArrays, drawsBefore, 'invalidateAll must discard queued draws without issuing GL draws');
    assert.equal(r.presentFboIfFresh(vi320(0x300000)), false, 'invalidated target must not present before redraw');

    // Partial redraw after invalidateAll (only rows 0..100) must NOT present
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3 }), fillRectWord(0, 0, 319, 100)]),
      0x300000,
      0,
      false,
      320,
      240,
    );
    assert.equal(r.presentFboIfFresh(vi320(0x300000)), false, 'partial redraw after invalidateAll must stay rejected');

    // Full redraw restores presentation
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3 }), fillRectWord(0, 0, 319, 239)]),
      0x300000,
      0,
      false,
      320,
      240,
    );
    assert.equal(r.presentFboIfFresh(vi320(0x300000)), true, 'full redraw restores FBO present');

    // 2. Host-invalidation non-fallthrough: fb0 at 0x300000 (240 rows = 0x25800 bytes),
    //    fb1 at 0x325800. If fb1 is invalidated by host, presenting 0x325800 must return false
    //    and NOT fall through to fb0!
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3 }), fillRectWord(0, 0, 319, 239)]),
      0x325800,
      0,
      false,
      320,
      240,
    );
    assert.equal(r.presentFboIfFresh(vi320(0x325800)), true);
    r.invalidateSurface(0x325800, 0, false);
    assert.equal(r.presentFboIfFresh(vi320(0x325800)), false, 'host-invalidated fb1 must be rejected');
    // Partial redraw of rows 0..238 on host-invalidated fb1 must stay rejected (0-slack strict coverage)
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3 }), fillRectWord(0, 0, 319, 238)]),
      0x325800,
      0,
      false,
      320,
      240,
    );
    assert.equal(r.presentFboIfFresh(vi320(0x325800)), false, 'host-invalidated target missing last row must stay rejected');
    // Drawing row 239 completes 100% coverage and clears invalidatedByHost
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3 }), fillRectWord(0, 239, 319, 239)]),
      0x325800,
      0,
      false,
      320,
      240,
    );
    assert.equal(r.presentFboIfFresh(vi320(0x325800)), true, 'full-height opaque coverage clears host invalidation');

    // 3. Truncated & malformed packet guards: none of these may throw, hang, or corrupt renderer state!
    const malformedPackets: Uint8Array[] = [
      new Uint8Array(0), // empty
      new Uint8Array([1, 2, 3]), // non-multiple of 8
      makePacket([2n << 62n]), // truncated PKT_INIT_STATE (missing 29 reg words)
      makePacket([(2n << 62n) | 1n, ...new Array<bigint>(29).fill(0n)]), // truncated PKT_INIT_STATE TMEM
      makePacket([(1n << 62n) | (2040n << 16n) | 16n, 0n, 0n, 0n, 0n, 0n]), // PKT_TMEM_PATCH start+count > 2048
      makePacket([(1n << 62n) | (0n << 16n) | 64n, 0n]), // truncated PKT_TMEM_PATCH payload
      makePacket([3n << 62n, 0n]), // truncated PKT_FB_TO_TMEM (< 6 words)
      makePacket([(0x0fn << 56n), 0n, 0n]), // truncated 22-word textured+shaded+Z triangle
      makePacket([(0x24n << 56n)]), // truncated 2-word Texture_Rectangle
    ];
    for (const pkt of malformedPackets) {
      assert.doesNotThrow(
        () => r.executeBatch(pkt, 0x300000, 0, false, 320, 240),
        `malformed packet len=${pkt.byteLength} must not throw`,
      );
    }

    // Renderer must remain completely usable after malformed packets!
    r.executeBatch(
      makePacket([...pktInit({ cycleMode: 3 }), fillRectWord(0, 0, 319, 239)]),
      0x300000,
      0,
      false,
      320,
      240,
    );
    assert.equal(r.presentFboIfFresh(vi320(0x300000)), true);
  } finally {
    r.close();
  }
});

// ============================================================================
// 3. Adversarial importCheckpointBytes(bytes, targetFrame) confirmation floor
//    & RDP worker pool error/shutdown resilience
// ============================================================================

test('importCheckpointBytes at f=30 with delay=2 stays confirmed on-time, allows immediate captureCheckpoint, and rolls back missing f=32', async () => {
  const wasmMod = await WebAssembly.compile(wasmBytes);
  const cfg = {
    wasm: wasmMod,
    rom: fourCart,
    format: 'cartridge' as const,
    ramMiB: 4 as const,
    gameId: 'import-confirm-four',
    contentId: 'four-cart-v1',
    activeSlots: [0, 1] as readonly Slot[],
    localSlot: 0 as Slot,
    delay: 2,
    rollbackMax: 12,
    rdpWorkers: 0,
    fast: true,
    paged: true,
    hashInterval: 1,
  };

  const host = await openRustN64Machine(cfg);
  const ctrl = await openRustN64Machine(cfg);
  const peer = await openRustN64Machine(cfg);
  try {
    for (let f = 0; f < 30; f++) {
      host.step({
        pads: { 0: f === 1 ? pad(1 << 0) : pad(1 << 0, 25) },
        arrivals: [{ slot: 1, frame: f, pad: f === 1 ? pad(1 << 0) : pad(0, -20) }],
      });
    }
    const rawCp = host.exportCheckpointBytes();

    ctrl.importCheckpointBytes(rawCp, 30, { allPeersRewind: true });
    peer.importCheckpointBytes(rawCp, 30, { allPeersRewind: true });
    assert.equal(peer.frame, 30);
    assert.equal(peer.diagnostics().confirmed, true);
    const immediateCp = peer.captureCheckpoint();
    assert.equal(immediateCp.frame, 30);

    // On-time f=30..31 stay confirmed; withhold f=32 (applyFrame=34); deliver f=32 late at f=35;
    // continue on-time f=36..45 -> must stay confirmed and match ctrl 4 MiB RDRAM SHA-256!
    let held32: PadInput | null = null;
    let sawUnconfirmedAt34 = false;
    for (let f = 30; f <= 45; f++) {
      const p0 = pad(1 << 0, f % 2 ? 40 : -35);
      const p1 = f === 32 ? pad(1 << 0, -70, 30) : pad(1 << 0, 20, -10);
      const cRes = ctrl.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
      assert.equal(cRes.confirmed, true, `ctrl must stay confirmed at f=${f}`);

      if (f === 32) {
        held32 = p1;
        const pRes = peer.step({ pads: { 0: p0 }, arrivals: [] });
        assert.equal(pRes.confirmed, true, 'delay=2: applyFrame=32 was already delivered at f=30');
      } else if (f === 34) {
        const pRes = peer.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
        assert.equal(pRes.confirmed, false, 'missing arrival from f=32 (applyFrame=34) must mark unconfirmed');
        assert.throws(() => peer.captureCheckpoint(), /unconfirmed/i);
        sawUnconfirmedAt34 = true;
      } else if (f === 35) {
        const pRes = peer.step({
          pads: { 0: p0 },
          arrivals: [
            { slot: 1, frame: 32, pad: held32! },
            { slot: 1, frame: f, pad: p1 },
          ],
        });
        assert.equal(pRes.confirmed, true, 'late f=32 arrival must restore confirmed=true');
        assert.equal(pRes.checkpointHash, cRes.checkpointHash);
        assert.equal(peer.captureCheckpoint().frame, 36);
      } else {
        const pRes = peer.step({ pads: { 0: p0 }, arrivals: [{ slot: 1, frame: f, pad: p1 }] });
        assert.equal(pRes.confirmed, true, `on-time f=${f} must be confirmed`);
        if (f >= 35) assert.equal(pRes.checkpointHash, cRes.checkpointHash);
      }
    }

    assert.equal(sawUnconfirmedAt34, true);
    assert.equal(peer.diagnostics().rollbacks, 1);
    assert.equal(peer.diagnostics().failedRollbacks, 0);
    assert.equal(
      toHex(await peer.memory('rdram')!.sha256!()),
      toHex(await ctrl.memory('rdram')!.sha256!()),
    );
  } finally {
    host.close();
    ctrl.close();
    peer.close();
  }
});

test('openRustRdpPool handles init failures, worker crashes, error propagation, and double close cleanly', async () => {
  // 1. Missing / invalid worker script must fail init cleanly and return null instead of hanging.
  const badPool = await openRustRdpPool({
    wasmBytes,
    workerUrl: join(ROOT, 'sdk/play/does-not-exist-worker.js'),
    ramBytes: 4 * 1024 * 1024,
    workers: 2,
  });
  assert.equal(badPool, null);

  // 2. Unexpected worker exit during init & post-init crash / error message propagation.
  const tmpDir = mkdtempSync(join(tmpdir(), 'lc64-rdp-pool-'));
  try {
    const exitInitPath = join(tmpDir, 'exit-init.mjs');
    writeFileSync(exitInitPath, 'process.exit(2);\n');
    const initCrashPool = await openRustRdpPool({
      wasmBytes,
      workerUrl: exitInitPath,
      ramBytes: 4 * 1024 * 1024,
      workers: 2,
    });
    assert.equal(initCrashPool, null, 'worker exiting during init must return null without hanging');

    const crashAfterReadyPath = join(tmpDir, 'crash-after-ready.mjs');
    writeFileSync(
      crashAfterReadyPath,
      "import { parentPort } from 'node:worker_threads';\nparentPort.postMessage({ type: 'ready' });\nsetTimeout(() => process.exit(3), 15);\n",
    );
    const crashPool = await openRustRdpPool({
      wasmBytes,
      workerUrl: crashAfterReadyPath,
      ramBytes: 4 * 1024 * 1024,
      workers: 2,
    });
    assert.ok(crashPool);
    try {
      await new Promise((r) => setTimeout(r, 80));
      assert.throws(
        () => crashPool.stepFrame({} as never, 0, 0, 1000, true),
        /exited unexpectedly/i,
      );
    } finally {
      crashPool.close();
    }

    const postErrorPath = join(tmpDir, 'post-error.mjs');
    writeFileSync(
      postErrorPath,
      "import { parentPort } from 'node:worker_threads';\nparentPort.postMessage({ type: 'ready' });\nsetTimeout(() => parentPort.postMessage({ type: 'error', error: 'simulated worker boom' }), 15);\n",
    );
    const errPool = await openRustRdpPool({
      wasmBytes,
      workerUrl: postErrorPath,
      ramBytes: 4 * 1024 * 1024,
      workers: 2,
    });
    assert.ok(errPool);
    try {
      await new Promise((r) => setTimeout(r, 80));
      assert.throws(
        () => errPool.stepFrame({} as never, 0, 0, 1000, true),
        /simulated worker boom/,
      );
    } finally {
      errPool.close();
    }
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }

  // 3. Healthy pool: double close is idempotent and post-close stepFrame throws cleanly.
  const pool = await openRustRdpPool({
    wasmBytes,
    ramBytes: 4 * 1024 * 1024,
    workers: 2,
  });
  assert.ok(pool);
  assert.equal(pool.workers, 2);
  pool.close();
  assert.doesNotThrow(() => pool.close());
  assert.throws(
    () => pool.stepFrame({} as never, 0, 0, 1000, true),
    /closed/i,
  );
});

test('openRustRdpPool handles oversized (>2 MiB) single & multi-push SAB command streams and exact 2 MiB boundary cleanly', async () => {
  const RAM_BYTES = 4 * 1024 * 1024;
  const FB_W = 64;
  const FB_ROWS = 32;
  const FB_PIXELS = FB_W * FB_ROWS;
  const FB_BYTES = FB_PIXELS * 2;
  const C_BASE = 0x100000;
  const CMD_CAP = 2 * 1024 * 1024;

  // Color constants in RGBA5551 (repeated 32-bit fill word)
  const BLUE = 0x003f;
  const RED = 0xf801;
  const GREEN = 0x07c1;
  const YELLOW = 0xffc1;
  const CYAN = 0x07ff;
  const MAGENTA = 0xf83f;

  const setFillColorWord = (c16: number): bigint =>
    (0x37n << 56n) | BigInt((((c16 & 0xffff) << 16) | (c16 & 0xffff)) >>> 0);

  const makeInitWithColorImage = (fill16: number, includeTmem = false): bigint[] => {
    const words = pktInit({
      cycleMode: 3,
      scXhi: FB_W,
      scYhi: FB_ROWS,
      fill: (((fill16 & 0xffff) << 16) | (fill16 & 0xffff)) >>> 0,
      includeTmem,
    });
    // regs[11] = color_image: RGBA5551 (size=2 at bit 51), width-1 at bit 32, dram_addr = C_BASE
    words[1 + 11] = (0x3fn << 56n) | (2n << 51n) | (BigInt(FB_W - 1) << 32n) | BigInt(C_BASE);
    return words;
  };

  // Pad a word stream up to at least `minBytes` using valid 542-word PKT_INIT_STATE(includeTmem=1) packets.
  const padWordsToBytes = (dst: bigint[], minBytes: number, initBlock: bigint[]): void => {
    const targetWords = Math.ceil(minBytes / 8);
    while (dst.length < targetWords) {
      for (let i = 0; i < initBlock.length; i++) dst.push(initBlock[i]!);
    }
  };

  // Build a minimal real WebAssembly.Memory-backed ParallelRdpHostExports harness feeding scripted chunks
  // into real `longcouch_64.wasm` workers!
  const makeHostHarness = (chunks: Array<{ kind: 1 | 2; needInitFb: boolean; bytes: Uint8Array }>, opts: {
    uniformInit?: boolean;
    fillWord?: number;
  }) => {
    const totalQueueBytes = chunks.reduce((a, c) => a + c.bytes.byteLength, 0);
    const totalMemBytes = RAM_BYTES + FB_PIXELS + totalQueueBytes + 65536;
    const pages = Math.ceil(totalMemBytes / 65536);
    const memory = new WebAssembly.Memory({ initial: pages });
    const memU8 = new Uint8Array(memory.buffer);
    const hiddenTmpPtr = RAM_BYTES;
    const queueBasePtr = RAM_BYTES + FB_PIXELS + 4096;
    const hidden = new Uint8Array(RAM_BYTES >>> 1).fill(3);

    if (opts.uniformInit) {
      const dv = new DataView(memory.buffer, C_BASE, FB_BYTES);
      for (let i = 0; i < FB_BYTES; i += 2) dv.setUint16(i, opts.fillWord ?? BLUE, false);
    } else {
      // Non-uniform pattern: row y filled with (0x0001 | ((y & 31) << 1))
      const dv = new DataView(memory.buffer, C_BASE, FB_BYTES);
      for (let y = 0; y < FB_ROWS; y++) {
        const px = (0x0001 | ((y & 31) << 1)) & 0xffff;
        for (let x = 0; x < FB_W; x++) dv.setUint16((y * FB_W + x) * 2, px, false);
      }
    }

    let stepIdx = 0;
    let curChunk: { kind: 1 | 2; needInitFb: boolean; bytes: Uint8Array } | null = null;
    let curQueueLen = 0;
    let syncDoneArgs: [number, number, number, number] | null = null;

    const ex: ParallelRdpHostExports = {
      memory,
      oc_ram_ptr: () => 0,
      oc_ram_ptr_mut: () => 0,
      oc_ram_bytes: () => RAM_BYTES,
      oc_rdp_parallel_enable: () => 1,
      oc_rdp_begin_frame: () => 0,
      oc_rdp_step_chunk: () => {
        if (stepIdx >= chunks.length) return 0; // CHUNK_DONE
        curChunk = chunks[stepIdx++]!;
        memU8.set(curChunk.bytes, queueBasePtr);
        curQueueLen = curChunk.bytes.byteLength;
        return curChunk.kind;
      },
      oc_rdp_frame_steps: () => 1234n,
      oc_rdp_queue_ptr: () => queueBasePtr,
      oc_rdp_queue_len: () => curQueueLen,
      oc_rdp_queue_clear: () => { curQueueLen = 0; },
      oc_rdp_batch_meta: (_m, field) => {
        if (field === 0) return C_BASE;
        if (field === 1) return 0;
        if (field === 2) return 0;
        if (field === 3) return FB_W;
        if (field === 4) return FB_ROWS;
        if (field === 5) return curChunk?.needInitFb ? 1 : 0;
        return 0;
      },
      oc_rdp_hidden_tmp_ptr: () => hiddenTmpPtr,
      oc_rdp_hidden_is_default: () => (opts.uniformInit ? 1 : 0),
      oc_rdp_ram_is_uniform_u32: () => (opts.uniformInit ? 1 : 0),
      oc_rdp_copy_hidden_out: (_m, baseWord, count) => {
        memU8.set(hidden.subarray(baseWord, baseWord + count), hiddenTmpPtr);
      },
      oc_rdp_copy_hidden_in: (_m, baseWord, count) => {
        hidden.set(memU8.subarray(hiddenTmpPtr, hiddenTmpPtr + count), baseWord);
      },
      oc_rdp_sync_done: (_m, cLo, cHi, zLo, zHi) => {
        syncDoneArgs = [cLo, cHi, zLo, zHi];
      },
    };
    const readPixel = (x: number, y: number): number =>
      new DataView(memory.buffer, C_BASE + (y * FB_W + x) * 2, 2).getUint16(0, false);
    return { ex, readPixel, getSyncDone: () => syncDoneArgs };
  };

  const pool = await openRustRdpPool({
    wasmBytes,
    ramBytes: RAM_BYTES,
    workers: 2,
  });
  assert.ok(pool);

  try {
    // 1. Single oversized (>2 MiB) chunk with uniform-fill initial FB:
    //    - Before 2 MiB boundary: fill rows 0..7 RED
    //    - After 2 MiB boundary: fill rows 8..15 GREEN, overwrite rows 0..3 YELLOW
    //    - Untouched rows 16..31 must retain uniform BLUE (tests uniform SAB backfill!)
    const padInit = makeInitWithColorImage(RED, true);
    const singleWords: bigint[] = [
      ...makeInitWithColorImage(RED, true),
      fillRectWord(0, 0, FB_W - 1, 7),
    ];
    padWordsToBytes(singleWords, CMD_CAP + 64 * 1024, padInit);
    singleWords.push(
      setFillColorWord(GREEN),
      fillRectWord(0, 8, FB_W - 1, 15),
      setFillColorWord(YELLOW),
      fillRectWord(0, 0, FB_W - 1, 3),
    );
    const singleBytes = makePacket(singleWords);
    assert.ok(singleBytes.byteLength > CMD_CAP, 'single chunk must exceed 2 MiB CMD_BYTES');

    const h1 = makeHostHarness(
      [{ kind: 2, needInitFb: true, bytes: singleBytes }],
      { uniformInit: true, fillWord: BLUE },
    );
    assert.equal(pool.stepFrame(h1.ex, 1, 0, 1000, true), 1234n);
    assert.equal(h1.readPixel(10, 1), YELLOW, 'rows 0..3 overwritten post-split must be YELLOW');
    assert.equal(h1.readPixel(10, 5), RED, 'rows 4..7 written pre-split must remain RED');
    assert.equal(h1.readPixel(10, 12), GREEN, 'rows 8..15 written post-split must be GREEN');
    assert.equal(h1.readPixel(10, 20), BLUE, 'untouched rows 16..31 must keep uniform BLUE');
    assert.ok(h1.getSyncDone() !== null && h1.getSyncDone()![1] > 0);

    // 2. Multi-push stream crossing 2 MiB (three ~900 KiB chunks = ~2.7 MiB total) on non-uniform FB:
    const chunkA = [...makeInitWithColorImage(RED, true), fillRectWord(0, 0, FB_W - 1, 7)];
    padWordsToBytes(chunkA, 900 * 1024, padInit);
    const chunkB = [setFillColorWord(CYAN), fillRectWord(0, 8, FB_W - 1, 15)];
    padWordsToBytes(chunkB, 900 * 1024, makeInitWithColorImage(CYAN, true));
    const chunkC = [setFillColorWord(MAGENTA), fillRectWord(0, 16, FB_W - 1, 23)];
    padWordsToBytes(chunkC, 900 * 1024, makeInitWithColorImage(MAGENTA, true));

    const h2 = makeHostHarness(
      [
        { kind: 1, needInitFb: true, bytes: makePacket(chunkA) },
        { kind: 1, needInitFb: false, bytes: makePacket(chunkB) },
        { kind: 2, needInitFb: false, bytes: makePacket(chunkC) },
      ],
      { uniformInit: false },
    );
    assert.equal(pool.stepFrame(h2.ex, 1, 0, 1000, true), 1234n);
    assert.equal(h2.readPixel(5, 2), RED, 'push 1 strip must be RED');
    assert.equal(h2.readPixel(5, 10), CYAN, 'push 2 strip must be CYAN');
    assert.equal(h2.readPixel(5, 18), MAGENTA, 'push 3 strip must be MAGENTA');
    assert.equal(h2.readPixel(5, 26), (0x0001 | ((26 & 31) << 1)) & 0xffff, 'untouched non-uniform row must persist');

    // 3. Exact 2 MiB boundary (2,097,152 bytes exactly) succeeds cleanly without extra split!
    const exactWords: bigint[] = [...makeInitWithColorImage(GREEN, false), fillRectWord(0, 0, FB_W - 1, 7)];
    const exactTargetWords = CMD_CAP / 8;
    while (exactWords.length < exactTargetWords) exactWords.push(0n); // valid 1-word NOP (op=0x00)
    const exactBytes = makePacket(exactWords);
    assert.equal(exactBytes.byteLength, CMD_CAP);
    const h3 = makeHostHarness(
      [{ kind: 2, needInitFb: true, bytes: exactBytes }],
      { uniformInit: true, fillWord: BLUE },
    );
    assert.equal(pool.stepFrame(h3.ex, 1, 0, 1000, true), 1234n);
    assert.equal(h3.readPixel(3, 3), GREEN, 'exact 2 MiB boundary draw must succeed');
    assert.equal(h3.readPixel(3, 12), BLUE, 'exact 2 MiB boundary untouched row must remain BLUE');

    // 4. Malformed oversized command stream (>2 MiB with invalid opcode) throws RangeError cleanly
    //    without hanging workers, and the pool remains healthy for subsequent batches!
    const badOversized = new Uint8Array(CMD_CAP + 16);
    // Write invalid RDP opcode 0x01 in first word's op field (bits 56..61)
    badOversized[7] = 0x01;
    const hBad = makeHostHarness(
      [{ kind: 2, needInitFb: true, bytes: badOversized }],
      { uniformInit: true, fillWord: BLUE },
    );
    assert.throws(
      () => pool.stepFrame(hBad.ex, 1, 0, 1000, true),
      RangeError,
      'malformed oversized stream must reject atomically with RangeError',
    );
    const hAfter = makeHostHarness(
      [{ kind: 2, needInitFb: true, bytes: makePacket([...makeInitWithColorImage(YELLOW, false), fillRectWord(0, 0, FB_W - 1, 7)]) }],
      { uniformInit: true, fillWord: BLUE },
    );
    assert.equal(pool.stepFrame(hAfter.ex, 1, 0, 1000, true), 1234n);
    assert.equal(hAfter.readPixel(0, 0), YELLOW, 'pool must remain usable after malformed oversized rejection');
  } finally {
    pool.close();
  }
});
