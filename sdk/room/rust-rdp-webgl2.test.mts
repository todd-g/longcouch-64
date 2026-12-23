import assert from 'node:assert/strict';
import test from 'node:test';
import { createWebGl2RdpRenderer } from '../../dist/n64.mjs';

interface RecordedOp {
  op: string;
  args: unknown[];
}

function makeMockCanvas() {
  const ops: RecordedOp[] = [];
  let nextId = 1;
  const primUploads: Array<{ y: number; h: number; data: Int32Array }> = [];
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
    createTexture: () => ({ id: nextId++ }),
    deleteTexture: () => {},
    activeTexture: (u: number) => {
      gl._activeTex = u;
    },
    bindTexture: () => {},
    texParameteri: () => {},
    texStorage2D: () => {},
    texStorage3D: () => {},
    texImage2D: () => {},
    texSubImage2D: (
      _t: number,
      _lvl: number,
      _x: number,
      y: number,
      w: number,
      h: number,
      _fmt: number,
      _type: number,
      src: ArrayBufferView,
      srcOffset = 0,
    ) => {
      ops.push({ op: 'texSubImage2D', args: [gl._activeTex, y, w, h] });
      if (gl._activeTex === 0x84c0 && src instanceof Int32Array) {
        primUploads.push({ y, h, data: src.slice(srcOffset, srcOffset + h * 64) });
      }
    },
    texSubImage3D: () => {},
    pixelStorei: () => {},
    createFramebuffer: () => ({ id: nextId++ }),
    deleteFramebuffer: () => {},
    bindFramebuffer: (target: number, fbo: { id: number } | null) => {
      ops.push({ op: 'bindFramebuffer', args: [target, fbo ? fbo.id : null] });
    },
    framebufferTexture2D: () => {},
    framebufferRenderbuffer: (_target: number, attachment: number, _rbTarget: number, rbo: { id: number } | null) => {
      ops.push({ op: 'framebufferRenderbuffer', args: [attachment, rbo ? rbo.id : null] });
    },
    blitFramebuffer: () => {
      ops.push({ op: 'blitFramebuffer', args: [] });
    },
    createRenderbuffer: () => ({ id: nextId++ }),
    deleteRenderbuffer: () => {},
    bindRenderbuffer: () => {},
    renderbufferStorage: () => {},
    createVertexArray: () => ({ id: nextId++ }),
    deleteVertexArray: () => {},
    bindVertexArray: () => {},
    createBuffer: () => ({ id: nextId++ }),
    deleteBuffer: () => {},
    bindBuffer: () => {},
    bufferData: () => {},
    bufferSubData: (_target: number, offset: number, _data: unknown, _srcOff: number, len: number) => {
      ops.push({ op: 'bufferSubData', args: [offset, len] });
    },
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    useProgram: () => {},
    uniform1i: (_loc: { name: string } | null, v: number) => {
      ops.push({ op: 'uniform1i', args: [_loc?.name ?? null, v] });
    },
    uniform2f: () => {},
    uniform4i: () => {},
    viewport: () => {},
    enable: (cap: number) => {
      if (cap === 0x0b71) ops.push({ op: 'enableDepth', args: [] });
    },
    disable: (cap: number) => {
      if (cap === 0x0b71) ops.push({ op: 'disableDepth', args: [] });
    },
    depthFunc: () => {},
    depthMask: (flag: boolean) => {
      ops.push({ op: 'depthMask', args: [flag] });
    },
    blendFunc: () => {},
    scissor: (x: number, y: number, w: number, h: number) => {
      ops.push({ op: 'scissor', args: [x, y, w, h] });
    },
    clearColor: () => {},
    clearDepth: (d: number) => {
      ops.push({ op: 'clearDepth', args: [d] });
    },
    clear: (mask: number) => {
      ops.push({ op: 'clear', args: [mask] });
    },
    drawArrays: (_mode: number, first: number, count: number) => {
      ops.push({ op: 'drawArrays', args: [first, count] });
    },
    flush: () => {},
    getExtension: () => null,
  };
  const canvas = {
    width: 640,
    height: 480,
    isConnected: true,
    getContext: (id: string) => (id === 'webgl2' ? gl : null),
  } as unknown as HTMLCanvasElement;
  return { canvas, ops, primUploads, clearOps: () => { ops.length = 0; primUploads.length = 0; } };
}

function makePacket(words: bigint[]): Uint8Array {
  const buf = new ArrayBuffer(words.length * 8);
  const view = new DataView(buf);
  for (let i = 0; i < words.length; i++) {
    view.setBigUint64(i * 8, words[i], true);
  }
  return new Uint8Array(buf);
}

function pktInitState(opts: {
  cycleMode?: number;
  zCmp?: boolean;
  zUpd?: boolean;
  combine?: bigint;
  scXhi?: number;
  scYhi?: number;
  fill?: number;
  maskImage?: number;
  prims?: number;
  includeTmem?: boolean;
}): bigint[] {
  const cycle = BigInt(opts.cycleMode ?? 0) << 52n;
  const zBits = (opts.zCmp ? 1n << 4n : 0n) | (opts.zUpd ? 1n << 5n : 0n);
  const om = cycle | zBits;
  const scXhi = BigInt((opts.scXhi ?? 320) << 2);
  const scYhi = BigInt((opts.scYhi ?? 240) << 2);
  const scissor = (scXhi << 12n) | scYhi;
  const words: bigint[] = [(2n << 62n) | (opts.includeTmem ? 1n : 0n)];
  const regs = new Array<bigint>(29).fill(0n);
  regs[0] = om;
  regs[1] = opts.combine ?? 0n;
  regs[2] = scissor;
  regs[5] = BigInt(opts.fill ?? 0xfffcfffc);
  regs[6] = BigInt(opts.maskImage ?? 0);
  regs[28] = BigInt(opts.prims ?? 0);
  words.push(...regs);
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

function nonShadedTriangleWords(x0: number, x1: number, y0: number, y1: number): bigint[] {
  // Op 0x08 (flat triangle), flip=1, yh=y0*4, ym=y1*4, yl=y1*4, xh=x0, xm=x1, xl=x1
  const hi = (0x08 << 24) | 0x0080_0000 | ((y1 * 4) & 0x3fff);
  const lo = (((y1 * 4) & 0x3fff) << 16) | ((y0 * 4) & 0x3fff);
  const w0 = (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  const xl = BigInt((x1 << 16) >>> 0) << 32n;
  const xh = BigInt((x0 << 16) >>> 0) << 32n;
  const xm = BigInt((x1 << 16) >>> 0) << 32n;
  return [w0, xl, xh, xm];
}

function pktFbToTmem(srcFbBase: number, srcFbW: number): bigint[] {
  const hdr = (3n << 62n) | (BigInt(srcFbBase & 0x00ff_ffff) << 32n) | BigInt(srcFbBase & 0x00ff_ffff);
  const sz = 0n;
  const dims = (BigInt(srcFbW & 0x7ff) << 48n) | (BigInt(srcFbW & 0x7ff) << 32n) | 16n;
  const sizeDxt = (16n << 48n) | (16n << 32n);
  return [hdr, sz, dims, sizeDxt, 0n, 0n];
}

test('WebGL2 renderer coalesces !hasZ + hasZ batches, preserves depth attachment, and flushes on depth target switch', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  assert.ok(r);
  mock.clearOps();

  // Batch 1: !hasZ sky draw on cBase=0x300000
  const bSky = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: false, zUpd: false }),
    ...nonShadedTriangleWords(0, 100, 0, 100),
  ]);
  // Batch 2: hasZ 3D draw on same cBase=0x300000, zBase=0x200000
  const b3dA = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: true, zUpd: true }),
    ...nonShadedTriangleWords(10, 90, 10, 90),
  ]);
  // Batch 3: !hasZ HUD draw on same cBase=0x300000
  const bHud = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: false, zUpd: false }),
    ...nonShadedTriangleWords(20, 40, 20, 40),
  ]);
  // Batch 4: hasZ draw switching to a DIFFERENT depth target zBase=0x220000
  const b3dB = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: true, zUpd: true }),
    ...nonShadedTriangleWords(160, 260, 10, 90),
  ]);

  r.executeBatch(bSky, 0x300000, 0, false, 320, 240);
  assert.equal(r.getStats().flushes, 0, 'sky batch stays staged');
  r.executeBatch(b3dA, 0x300000, 0x200000, true, 320, 240);
  assert.equal(r.getStats().flushes, 0, 'adjacent !hasZ + hasZ coalesce into one flush');
  r.executeBatch(bHud, 0x300000, 0, false, 320, 240);
  assert.equal(r.getStats().flushes, 0, 'trailing !hasZ HUD stays coalesced with prior 3D');

  // Switching to zBase=0x220000 must flush the staged draws targeting zBase=0x200000 BEFORE attaching the new RBO!
  r.executeBatch(b3dB, 0x300000, 0x220000, true, 320, 240);
  assert.equal(r.getStats().flushes, 1, 'depth target switch flushes prior depth-using draws first');
  r.flush!();
  assert.equal(r.getStats().flushes, 2);

  // Never detached depth RBO to null during !hasZ passes!
  const detaches = mock.ops.filter((o) => o.op === 'framebufferRenderbuffer' && o.args[1] === null);
  assert.equal(detaches.length, 0, 'must not detach depth RBO on !hasZ passes');

  // Verify drawArrays for Batch 1..3 happened BEFORE attaching second depth RBO!
  const attachIdx = mock.ops
    .map((o, idx) => (o.op === 'framebufferRenderbuffer' ? idx : -1))
    .filter((idx) => idx >= 0);
  const drawIdx = mock.ops
    .map((o, idx) => (o.op === 'drawArrays' ? idx : -1))
    .filter((idx) => idx >= 0);
  assert.equal(attachIdx.length, 2, 'only two depth attaches (dtA then dtB)');
  assert.ok(drawIdx.some((d) => d > attachIdx[0] && d < attachIdx[1]), 'dtA draws must execute before dtB attach');
  assert.ok(drawIdx.some((d) => d > attachIdx[1]), 'dtB draws must execute after dtB attach');
  r.close();
});

test('WebGL2 renderer defers aliased Z-clears, prunes shadowed rects, and flushes before color clear / R2T / invalidate / tier change', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 })!;
  mock.clearOps();

  // Two Z-clears to the same quadrant: the second shadows the first so only one depth clear runs on bindTarget!
  const zClear1 = makePacket([
    ...pktInitState({ cycleMode: 3, fill: 0xfffcfffc, maskImage: 0x233f40 }),
    fillRectWord(0, 0, 159, 119),
  ]);
  const zClear2 = makePacket([
    ...pktInitState({ cycleMode: 3, fill: 0xfffcfffc, maskImage: 0x233f40 }),
    fillRectWord(0, 0, 159, 119),
  ]);
  r.executeBatch(zClear1, 0x233f40, 0, false, 320, 240);
  r.executeBatch(zClear2, 0x233f40, 0, false, 320, 240);
  assert.equal(
    mock.ops.filter((o) => o.op === 'clear' && o.args[0] === 0x0100).length,
    0,
    'deferred Z-clears must not eagerly clear before a depth target is bound',
  );

  // Bind offset depth target (0x233f40 - 120 * 320 * 2 = 0x221340): runs init clear + 1 pruned aliased clear (not 2!).
  const b3d = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: true, zUpd: true }),
    ...nonShadedTriangleWords(0, 80, 120, 200),
  ]);
  r.executeBatch(b3d, 0x3b5000, 0x221340, true, 320, 240);
  const depthClears = mock.ops.filter((o) => o.op === 'clear' && o.args[0] === 0x0100);
  assert.equal(depthClears.length, 2, '1 initial depth clear + 1 coalesced aliased Z-clear');

  // Color clear on cBase=0x3b5000 must flush queued 3D draw BEFORE clearing color!
  const cClear = makePacket([
    ...pktInitState({ cycleMode: 3, fill: 0x00010001, maskImage: 0x233f40 }),
    fillRectWord(0, 0, 319, 239),
  ]);
  r.executeBatch(cClear, 0x3b5000, 0, false, 320, 240);
  assert.equal(r.getStats().flushes, 1, 'color clear must flush prior queued draw');

  // PKT_FB_TO_TMEM (R2T) must flush queued draws before reading srcTarget!
  r.executeBatch(b3d, 0x3b5000, 0x221340, true, 320, 240);
  const bR2t = makePacket([...pktFbToTmem(0x3b5000, 320)]);
  r.executeBatch(bR2t, 0x3b5000, 0, false, 320, 240);
  assert.equal(r.getStats().flushes, 2, 'PKT_FB_TO_TMEM must flush queued draws before sampling FBO');

  // invalidateSurface flushes queued draws before invalidating; invalidateAll discards queued draws without flushing!
  r.executeBatch(b3d, 0x3b5000, 0x221340, true, 320, 240);
  r.invalidateSurface(0x3b5000, 0x221340, true);
  assert.equal(r.getStats().flushes, 3, 'invalidateSurface must flush queued draws before marking invalid');

  r.executeBatch(b3d, 0x3b5000, 0x221340, true, 320, 240);
  r.invalidateAll();
  assert.equal(r.getStats().flushes, 3, 'invalidateAll must discard queued rollback draws without flushing');

  // setQualityTier must flush queued draws before changing uScaleShift / deleting depth targets!
  r.executeBatch(b3d, 0x3b5000, 0x221340, true, 320, 240);
  r.setQualityTier!(1);
  assert.equal(r.getStats().flushes, 4, 'setQualityTier must flush queued draws before scale change');
  r.close();
});

test('WebGL2 renderer derives noise seed from deterministic rdpPrims (invariant to coalescing) and resets clipped draws', () => {
  // Combiner with cycle1 color A = NOISE (sel 7 -> comb0 bits 5..8 = 7) sets usageFlags bit 128.
  const noiseCombine = (7n << 37n);
  const b1 = makePacket([
    ...pktInitState({ cycleMode: 0, combine: noiseCombine, prims: 42 }),
    ...nonShadedTriangleWords(0, 60, 0, 60),
  ]);
  const b2 = makePacket([
    ...pktInitState({ cycleMode: 0, combine: noiseCombine, prims: 43 }),
    ...nonShadedTriangleWords(60, 120, 0, 60),
  ]);

  // Run 1: flushed separately (b2 sits at staging slot v_prim = 0)
  const mSep = makeMockCanvas();
  const rSep = createWebGl2RdpRenderer(mSep.canvas, { qualityTier: 1 })!;
  mSep.clearOps();
  rSep.executeBatch(b1, 0x300000, 0, false, 320, 240);
  rSep.flush!();
  rSep.executeBatch(b2, 0x300000, 0, false, 320, 240);
  rSep.flush!();
  assert.equal(mSep.primUploads.length, 2);
  const sepSeed1 = mSep.primUploads[0].data[62];
  const sepSeed2 = mSep.primUploads[1].data[62];

  // Run 2: coalesced into one flush (b2 sits at staging slot v_prim = 1)
  const mCoal = makeMockCanvas();
  const rCoal = createWebGl2RdpRenderer(mCoal.canvas, { qualityTier: 1 })!;
  mCoal.clearOps();
  rCoal.executeBatch(b1, 0x300000, 0, false, 320, 240);
  rCoal.executeBatch(b2, 0x300000, 0, false, 320, 240);
  rCoal.flush!();
  assert.equal(mCoal.primUploads.length, 1);
  const coalSeed1 = mCoal.primUploads[0].data[62];
  const coalSeed2 = mCoal.primUploads[0].data[64 + 62];

  assert.equal(sepSeed1, 42);
  assert.equal(sepSeed2, 43);
  assert.equal(coalSeed1, sepSeed1, 'first primitive noise seed must match');
  assert.equal(coalSeed2, sepSeed2, 'coalesced second primitive noise seed must match separate flush');

  // Clipped-away zero-vertex draw followed by target switch must not leak staged prims or burn a flush!
  mCoal.clearOps();
  const clipped = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: true, zUpd: true, scXhi: 20, scYhi: 240 }),
    ...nonShadedTriangleWords(100, 200, 10, 50), // horizontally outside scissor [0..20)
  ]);
  rCoal.executeBatch(clipped, 0x300000, 0x200000, true, 320, 240);
  const flushesBefore = rCoal.getStats().flushes!;
  rCoal.flush!();
  assert.equal(rCoal.getStats().flushes, flushesBefore, 'clipped zero-vertex draw must not issue GPU flush');
  assert.equal(mCoal.primUploads.length, 0, 'clipped zero-vertex draw must not upload primTex');

  rSep.close();
  rCoal.close();
});

test('WebGL2 renderer caches immutable (color, depth) FBOs and skips TMEM/tile upload for untextured draws', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 })!;
  mock.clearOps();

  // Alternating between two Z-buffers on the same color target must only call framebufferRenderbuffer
  // once per unique (color, depth) pair (2 total across 6 batches), and untextured primitives must
  // not upload tile/TMEM rows (TEXTURE1/TEXTURE2).
  const z1Batch = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: true, zUpd: true, maskImage: 0x200000 }),
    ...nonShadedTriangleWords(0, 100, 0, 100),
  ]);
  const z2Batch = makePacket([
    ...pktInitState({ cycleMode: 0, zCmp: true, zUpd: true, maskImage: 0x240000 }),
    ...nonShadedTriangleWords(100, 200, 0, 100),
  ]);
  for (let i = 0; i < 3; i++) {
    r.executeBatch(z1Batch, 0x300000, 0x200000, true, 320, 240);
    r.executeBatch(z2Batch, 0x300000, 0x240000, true, 320, 240);
  }
  r.flush!();

  const fbAttaches = mock.ops.filter((o) => o.op === 'framebufferRenderbuffer');
  assert.equal(fbAttaches.length, 2, 'alternating two Z-buffers must attach depth only once per (color, depth) FBO');
  assert.equal(r.getStats().fbAttaches, 2);
  const tileOrTmemUploads = mock.ops.filter(
    (o) => o.op === 'texSubImage2D' && (o.args[0] === 0x84c1 || o.args[0] === 0x84c2),
  );
  assert.equal(tileOrTmemUploads.length, 0, 'untextured draws must not upload tile or TMEM textures');

  // Scale tier change drops old-scale depth targets & cached FBOs cleanly and re-attaches once per pair.
  mock.clearOps();
  r.setQualityTier!(1);
  r.executeBatch(z1Batch, 0x300000, 0x200000, true, 320, 240);
  r.executeBatch(z1Batch, 0x300000, 0x200000, true, 320, 240);
  r.flush!();
  assert.equal(
    mock.ops.filter((o) => o.op === 'framebufferRenderbuffer').length,
    1,
    'after scale change, new-scale (color, depth) FBO attaches once and stays cached',
  );
  r.close();
});
