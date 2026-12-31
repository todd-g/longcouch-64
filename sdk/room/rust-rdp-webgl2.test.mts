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
  const tmemUploads: Array<{ y: number; h: number; data: Uint16Array }> = [];
  const vertUploads: Array<{ offset: number; data: Float32Array }> = [];
  const shaderSrcById = new Map<number, string>();
  const programFragSrc = new Map<number, string>();
  let curProgramId = -1;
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
    ELEMENT_ARRAY_BUFFER: 0x8893,
    STATIC_DRAW: 0x88e4,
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
    shaderSource: (s: { id: number }, src: string) => {
      shaderSrcById.set(s.id, src);
    },
    compileShader: () => {},
    getShaderParameter: () => true,
    deleteShader: () => {},
    createProgram: () => ({ id: nextId++ }),
    attachShader: (p: { id: number }, s: { id: number }) => {
      const src = shaderSrcById.get(s.id);
      if (src && src.includes('outColor')) programFragSrc.set(p.id, src);
    },
    linkProgram: () => {},
    getProgramParameter: () => true,
    deleteProgram: () => {},
    getUniformLocation: (p: { id: number }, name: string) => ({ progId: p?.id ?? -1, name }),
    getParameter: (p: number) => (p === 0x0d33 ? 4096 : 0),
    createTexture: () => ({ id: nextId++ }),
    deleteTexture: () => {},
    activeTexture: (u: number) => {
      gl._activeTex = u;
    },
    bindTexture: (_target: number, tex: { id: number } | null) => {
      ops.push({ op: 'bindTexture', args: [gl._activeTex, tex ? tex.id : null] });
    },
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
        primUploads.push({ y, h, data: src.slice(srcOffset, srcOffset + h * 60) });
      } else if (gl._activeTex === 0x84c2 && src instanceof Uint16Array) {
        tmemUploads.push({ y, h, data: src.slice(srcOffset, srcOffset + h * 2048) });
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
    bufferSubData: (_target: number, offset: number, data: unknown, srcOff: number, len: number) => {
      ops.push({ op: 'bufferSubData', args: [offset, len] });
      if (data instanceof Float32Array) {
        vertUploads.push({ offset, data: data.slice(srcOff, srcOff + len) });
      }
    },
    enableVertexAttribArray: () => {},
    vertexAttribPointer: () => {},
    useProgram: (p: { id: number } | null) => {
      curProgramId = p ? p.id : -1;
      ops.push({ op: 'useProgram', args: [curProgramId] });
    },
    uniform1i: (loc: { progId?: number; name: string } | null, v: number) => {
      ops.push({ op: 'uniform1i', args: [loc?.name ?? null, v, loc?.progId ?? curProgramId] });
    },
    uniform1f: () => {},
    uniform2f: () => {},
    uniform4i: () => {},
    viewport: () => {},
    enable: (cap: number) => {
      if (cap === 0x0b71) ops.push({ op: 'enableDepth', args: [] });
    },
    disable: (cap: number) => {
      if (cap === 0x0b71) ops.push({ op: 'disableDepth', args: [] });
    },
    depthFunc: (fn: number) => { ops.push({ op: 'depthFunc', args: [fn] }); },
    invalidateFramebuffer: (target: number, attachments: number[]) => {
      ops.push({ op: 'invalidateFramebuffer', args: [target, ...attachments] });
    },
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
    drawElements: (_mode: number, count: number, _type: number, offset: number) => {
      ops.push({ op: 'drawElements', args: [offset, count, curProgramId] });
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
  return {
    canvas,
    ops,
    primUploads,
    tmemUploads,
    vertUploads,
    programFragSrc,
    clearOps: () => {
      ops.length = 0;
      primUploads.length = 0;
      tmemUploads.length = 0;
      vertUploads.length = 0;
    },
  };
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

  // Verify RDP draw calls for Batch 1..3 happened BEFORE attaching second depth RBO!
  const attachIdx = mock.ops
    .map((o, idx) => (o.op === 'framebufferRenderbuffer' ? idx : -1))
    .filter((idx) => idx >= 0);
  const drawIdx = mock.ops
    .map((o, idx) => (o.op === 'drawArrays' || o.op === 'drawElements' ? idx : -1))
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
  const sepSeed1 = mSep.primUploads[0].data[34];
  const sepSeed2 = mSep.primUploads[1].data[34];

  // Run 2: coalesced into one flush (b2 sits at staging slot v_prim = 1)
  const mCoal = makeMockCanvas();
  const rCoal = createWebGl2RdpRenderer(mCoal.canvas, { qualityTier: 1 })!;
  mCoal.clearOps();
  rCoal.executeBatch(b1, 0x300000, 0, false, 320, 240);
  rCoal.executeBatch(b2, 0x300000, 0, false, 320, 240);
  rCoal.flush!();
  assert.equal(mCoal.primUploads.length, 1);
  const coalSeed1 = mCoal.primUploads[0].data[34];
  const coalSeed2 = mCoal.primUploads[0].data[60 + 34];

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

test('WebGL2 renderer LUT usageFlags matches reference combiner/blender analysis across all modes', () => {
  function refUsageFlags(om0: number, om1: number, comb0: number, comb1: number): number {
    const cycleMode = (om0 >>> 20) & 3;
    const multiCyc = cycleMode === 1;
    const c0_a = (comb0 >>> 20) & 0xf, c0_b = (comb1 >>> 28) & 0xf, c0_c = (comb0 >>> 15) & 0x1f, c0_d = (comb1 >>> 15) & 7;
    const c0_aa = (comb0 >>> 12) & 7, c0_ab = (comb1 >>> 12) & 7, c0_ac = (comb0 >>> 9) & 7, c0_ad = (comb1 >>> 9) & 7;
    const c1_a = (comb0 >>> 5) & 0xf, c1_b = (comb1 >>> 24) & 0xf, c1_c = comb0 & 0x1f, c1_d = (comb1 >>> 6) & 7;
    const c1_aa = (comb1 >>> 21) & 7, c1_ab = (comb1 >>> 3) & 7, c1_ac = (comb1 >>> 18) & 7, c1_ad = comb1 & 7;
    let useT0 = false, useT1 = false, useLod = ((om0 >>> 16) & 1) !== 0;
    let useShade = (((om1 >>> 26) & 3) === 2) || (multiCyc && ((om1 >>> 24) & 3) === 2);
    let useP13 = useLod;
    let useP14 = ((om1 & 1) !== 0) && (((om1 >>> 1) & 1) === 0);
    let useKey = false;
    let useNoise = (om1 & 3) === 3;
    if (multiCyc) {
      const c0u0 = c0_a === 1 || c0_b === 1 || c0_c === 1 || c0_d === 1 || c0_c === 8 || c0_aa === 1 || c0_ab === 1 || c0_ac === 1 || c0_ad === 1;
      const c0u1 = c0_a === 2 || c0_b === 2 || c0_c === 2 || c0_d === 2 || c0_c === 9 || c0_aa === 2 || c0_ab === 2 || c0_ac === 2 || c0_ad === 2;
      const c1u0 = c1_a === 1 || c1_b === 1 || c1_c === 1 || c1_d === 1 || c1_c === 8 || c1_aa === 1 || c1_ab === 1 || c1_ac === 1 || c1_ad === 1;
      const c1u1 = c1_a === 2 || c1_b === 2 || c1_c === 2 || c1_d === 2 || c1_c === 9 || c1_aa === 2 || c1_ab === 2 || c1_ac === 2 || c1_ad === 2;
      useT0 = c0u0 || c1u1;
      useT1 = c0u1 || c1u0;
      useLod = useLod || c0_c === 13 || c0_ac === 0 || c1_c === 13 || c1_ac === 0;
      useShade = useShade ||
        c0_a === 4 || c0_b === 4 || c0_c === 4 || c0_d === 4 || c0_c === 11 || c0_aa === 4 || c0_ab === 4 || c0_ac === 4 || c0_ad === 4 ||
        c1_a === 4 || c1_b === 4 || c1_c === 4 || c1_d === 4 || c1_c === 11 || c1_aa === 4 || c1_ab === 4 || c1_ac === 4 || c1_ad === 4;
      const p0m = (om1 >>> 30) & 3, a0m = (om1 >>> 26) & 3, m0m = (om1 >>> 22) & 3;
      const fp = (om1 >>> 28) & 3, fa = (om1 >>> 24) & 3, fm = (om1 >>> 20) & 3;
      useP13 = useP13 || useLod ||
        p0m === 3 || m0m === 3 || a0m === 1 || fp === 3 || fm === 3 || fa === 1 ||
        c0_a === 3 || c0_b === 3 || c0_c === 3 || c0_d === 3 || c0_c === 10 || c0_aa === 3 || c0_ab === 3 || c0_ac === 3 || c0_ad === 3 ||
        c0_a === 5 || c0_b === 5 || c0_c === 5 || c0_d === 5 || c0_c === 12 || c0_aa === 5 || c0_ab === 5 || c0_ac === 5 || c0_ad === 5 ||
        c0_c === 14 || c0_ac === 6 ||
        c1_a === 3 || c1_b === 3 || c1_c === 3 || c1_d === 3 || c1_c === 10 || c1_aa === 3 || c1_ab === 3 || c1_ac === 3 || c1_ad === 3 ||
        c1_a === 5 || c1_b === 5 || c1_c === 5 || c1_d === 5 || c1_c === 12 || c1_aa === 5 || c1_ab === 5 || c1_ac === 5 || c1_ad === 5 ||
        c1_c === 14 || c1_ac === 6;
      useP14 = useP14 || p0m === 2 || m0m === 2 || fp === 2 || fm === 2 || c0_b === 7 || c0_c === 15 || c1_b === 7 || c1_c === 15;
      useKey = c0_b === 6 || c0_c === 6 || c1_b === 6 || c1_c === 6;
      useNoise = useNoise || c0_a === 7 || c1_a === 7;
    } else if (cycleMode === 0) {
      useT0 = c1_a === 1 || c1_b === 1 || c1_c === 1 || c1_d === 1 || c1_c === 8 || c1_aa === 1 || c1_ab === 1 || c1_ac === 1 || c1_ad === 1;
      useT1 = c1_a === 2 || c1_b === 2 || c1_c === 2 || c1_d === 2 || c1_c === 9 || c1_aa === 2 || c1_ab === 2 || c1_ac === 2 || c1_ad === 2;
      useLod = useLod || c1_c === 13 || c1_ac === 0;
      useShade = useShade ||
        c1_a === 4 || c1_b === 4 || c1_c === 4 || c1_d === 4 || c1_c === 11 || c1_aa === 4 || c1_ab === 4 || c1_ac === 4 || c1_ad === 4;
      const fp = (om1 >>> 30) & 3, fa = (om1 >>> 26) & 3, fm = (om1 >>> 22) & 3;
      useP13 = useP13 || useLod ||
        fp === 3 || fm === 3 || fa === 1 ||
        c1_a === 3 || c1_b === 3 || c1_c === 3 || c1_d === 3 || c1_c === 10 || c1_aa === 3 || c1_ab === 3 || c1_ac === 3 || c1_ad === 3 ||
        c1_a === 5 || c1_b === 5 || c1_c === 5 || c1_d === 5 || c1_c === 12 || c1_aa === 5 || c1_ab === 5 || c1_ac === 5 || c1_ad === 5 ||
        c1_c === 14 || c1_ac === 6;
      useP14 = useP14 || fp === 2 || fm === 2 || c1_b === 7 || c1_c === 15;
      useKey = c1_b === 6 || c1_c === 6;
      useNoise = useNoise || c1_a === 7;
    }
    return (
      (useT0 ? 1 : 0) |
      (useT1 ? 2 : 0) |
      (useLod ? 4 : 0) |
      (useShade ? 8 : 0) |
      (useP13 ? 16 : 0) |
      (useP14 ? 32 : 0) |
      (useKey ? 64 : 0) |
      (useNoise ? 128 : 0)
    );
  }

  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  // Exercise 128 pseudo-random (om0, om1, comb0, comb1) states across all 4 cycle modes.
  let s = 0x12345678;
  const nextU32 = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s;
  };
  const words: bigint[] = [...pktInitState({ cycleMode: 0 })];
  const expected: number[] = [];
  for (let i = 0; i < 128; i++) {
    const om0 = ((i & 3) << 20) | (nextU32() & 0x000f_ffff);
    const om1 = nextU32();
    const comb0 = nextU32() & 0x00ff_ffff;
    const comb1 = nextU32();
    words.push((BigInt(((0x2f << 24) | om0) >>> 0) << 32n) | BigInt(om1 >>> 0));
    words.push((BigInt(((0x3c << 24) | comb0) >>> 0) << 32n) | BigInt(comb1 >>> 0));
    words.push(...nonShadedTriangleWords(10, 80, 10, 60));
    expected.push(refUsageFlags((0x2f << 24) | om0, om1, (0x3c << 24) | comb0, comb1));
  }
  r.executeBatch(makePacket(words), 0x300000, 0, false, 320, 240);
  r.flush!();
  assert.equal(mock.primUploads.length, 1);
  const data = mock.primUploads[0].data;
  for (let i = 0; i < expected.length; i++) {
    const actual = data[i * 60 + 11] & 0xff;
    assert.equal(actual, expected[i], `usageFlags mismatch at case ${i}`);
  }
  r.close();
});

test('WebGL2 renderer handles even and odd PKT_TMEM_PATCH offsets and subline knee splits accurately', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  // Odd start=3, odd count=5, plus even start=10, odd count=3 -> verify exact TMEM words uploaded!
  const makePatch = (start: number, vals: number[]): bigint[] => {
    const dataWords = (vals.length + 3) >>> 2;
    const hdr = (1n << 62n) | (BigInt(start) << 16n) | BigInt(vals.length);
    const out: bigint[] = [hdr, 0n];
    for (let w = 0; w < dataWords; w++) {
      let v = 0n;
      for (let k = 0; k < 4; k++) {
        const idx = w * 4 + k;
        if (idx < vals.length) v |= BigInt(vals[idx] & 0xffff) << BigInt(k * 16);
      }
      out.push(v);
    }
    return out;
  };
  const combTex = (1n << 37n); // TEXEL0 in 1-cycle
  const oddVals = [0x1111, 0x2222, 0x3333, 0x4444, 0x5555];
  const evenVals = [0xaaaa, 0xbbbb, 0xcccc];
  const words: bigint[] = [
    ...pktInitState({ cycleMode: 0, combine: combTex, includeTmem: true }),
    ...makePatch(3, oddVals),
    ...makePatch(10, evenVals),
    // Triangle with subline knee ym = 20*4 + 2 (split=2) and non-zero slopes
    (() => {
      const yh = 10 * 4, ym = 20 * 4 + 2, yl = 30 * 4;
      const hi = (0x08 << 24) | 0x0080_0000 | (yl & 0x3fff);
      const lo = ((ym & 0x3fff) << 16) | (yh & 0x3fff);
      return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
    })(),
    (BigInt((80 << 16) >>> 0) << 32n) | BigInt(((1 << 16) << 2) >>> 0),
    (BigInt((20 << 16) >>> 0) << 32n) | BigInt(((1 << 15) << 2) >>> 0),
    (BigInt((90 << 16) >>> 0) << 32n) | BigInt(((-1 << 15) << 2) >>> 0),
  ];
  r.executeBatch(makePacket(words), 0x300000, 0, false, 320, 240);
  r.flush!();

  assert.equal(mock.tmemUploads.length, 1);
  const tmem = mock.tmemUploads[0].data;
  for (let k = 0; k < oddVals.length; k++) {
    assert.equal(tmem[3 + k], oddVals[k], `odd patch mismatch at offset ${3 + k}`);
  }
  for (let k = 0; k < evenVals.length; k++) {
    assert.equal(tmem[10 + k], evenVals[k], `even patch mismatch at offset ${10 + k}`);
  }
  // Upper band [10..20) + knee [20..21) + lower band [21..30) = 3 indexed quads = 12 vertices = 36 floats.
  assert.equal(mock.vertUploads.length, 1);
  assert.equal(mock.vertUploads[0].data.length, 36);
  r.close();
});

test('WebGL2 renderer rejects misaligned views and stops cleanly on truncated INIT/TMEM packets without reading past slice', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // 1. Misaligned byteOffset (not a multiple of 4) throws RangeError and does not bump batch stats.
  const misalignedBuf = new ArrayBuffer(32);
  const misalignedView = new Uint8Array(misalignedBuf, 2, 16);
  const batchesBefore = r.getStats().batches;
  assert.throws(() => r.executeBatch(misalignedView, 0x300000, 0, false, 320, 240), RangeError);
  assert.equal(r.getStats().batches, batchesBefore);

  // 2. Establish known baseline state: fill=0x11223344, TMEM[0..3]=0x5555, cycleMode=0, TEXEL0.
  const combTex = 1n << 37n;
  const baseInit = pktInitState({ cycleMode: 0, combine: combTex, fill: 0x11223344, includeTmem: true });
  baseInit[1 + 29] = 0x5555_5555_5555_5555n; // TMEM[0..3] = 0x5555
  r.executeBatch(makePacket(baseInit), 0x300000, 0, false, 320, 240);
  r.flush!();

  // 3. Truncated PKT_INIT_STATE (register-only) inside a larger buffer containing canary fill=0xdeadbeef.
  const fullRegInit = makePacket(pktInitState({ cycleMode: 3, fill: 0xdeadbeef, includeTmem: false }));
  const truncRegInit = fullRegInit.subarray(0, 16); // only 2 words of 30-word packet
  r.executeBatch(truncRegInit, 0x300000, 0, false, 320, 240);

  // 4. Truncated PKT_INIT_STATE (includeTmem=true) with canary registers & TMEM past slice boundary.
  const fullTmemInitWords = pktInitState({ cycleMode: 3, fill: 0xcafebabe, includeTmem: true });
  fullTmemInitWords[1 + 29] = 0x9999_9999_9999_9999n;
  const fullTmemInit = makePacket(fullTmemInitWords);
  const truncTmemInit = fullTmemInit.subarray(0, (1 + 29 + 4) * 8); // full regs, truncated TMEM
  r.executeBatch(truncTmemInit, 0x300000, 0, false, 320, 240);

  // 5. Truncated PKT_TMEM_PATCH (header claims count=8 -> needs 4 words, slice only has 3 words).
  const fullPatch = makePacket([
    (1n << 62n) | (0n << 16n) | 8n, // tile 0, start=0, count=8
    0x1234_5678_9abc_def0n, // canary tileSz
    0x7777_7777_7777_7777n, // canary TMEM[0..3]
    0x8888_8888_8888_8888n, // canary TMEM[4..7]
  ]);
  r.executeBatch(fullPatch.subarray(0, 24), 0x300000, 0, false, 320, 240);

  // 6. Out-of-bounds PKT_TMEM_PATCH destination (start=2040, count=16 -> end=2056 > 2048).
  const oobPatch = makePacket([
    (1n << 62n) | (2040n << 16n) | 16n,
    0x0fed_cba9_8765_4321n,
    0x6666_6666_6666_6666n,
    0x6666_6666_6666_6666n,
    0x6666_6666_6666_6666n,
    0x6666_6666_6666_6666n,
  ]);
  r.executeBatch(oobPatch, 0x300000, 0, false, 320, 240);

  // Verify none of the truncated/OOB packets mutated fill, cycleMode, tileSz, or TMEM.
  mock.clearOps();
  const setFillCycle = (BigInt((0x2f << 24) | (3 << 20)) << 32n);
  r.executeBatch(
    makePacket([
      ...nonShadedTriangleWords(10, 40, 10, 40),
      setFillCycle,
      ...nonShadedTriangleWords(50, 80, 10, 40),
    ]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  assert.equal(mock.primUploads.length, 1);
  // Prim 0 is the 1-cycle textured triangle (cycleMode=0), prim 1 is the FILL-mode triangle (cycleMode=3).
  assert.equal((mock.primUploads[0].data[0] >>> 20) & 3, 0, 'cycleMode must remain 0 before setFillCycle');
  assert.equal(mock.primUploads[0].data[60 + 57] >>> 0, 0x11223344, 'fill register must remain unmutated');
  assert.equal(mock.tmemUploads.length, 1);
  assert.equal(mock.tmemUploads[0].data[0], 0x5555, 'TMEM[0] must remain unmutated');
  assert.equal(mock.tmemUploads[0].data[3], 0x5555, 'TMEM[3] must remain unmutated');
  r.close();
});

test('WebGL2 renderer evaluates targetIsKnownZ at batch start for parity with maskImage changes mid-batch', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // Set maskImage = 0x200000 without adding it to knownZBases (hasZ=false).
  r.executeBatch(
    makePacket(pktInitState({ cycleMode: 3, fill: 0xfffcfffc, maskImage: 0x200000 })),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  mock.clearOps();

  // Target cBase = 0x200000 (matches maskImage at batch start), then issue Set_Z_Image (0x3e)
  // to change maskImage to 0x280000 BEFORE Fill_Rectangle. Batch-start targetIsKnownZ must still
  // classify the Fill_Rectangle as a Z-clear rather than emitting a color-target draw!
  const setZImage = (BigInt(0x3e << 24) << 32n) | 0x00280000n;
  r.executeBatch(
    makePacket([setZImage, fillRectWord(0, 0, 319, 239)]),
    0x200000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  assert.equal(mock.primUploads.length, 0, 'Z-clear via batch-start targetIsKnownZ must not emit a color prim');
  assert.equal(mock.ops.filter((o) => o.op === 'drawArrays' || o.op === 'drawElements').length, 0);
  r.close();
});

test('WebGL2 renderer rejects presentation when closest target is invalidated or outside validRows', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // Draw two closely-packed 292x217 targets: fb0 at 0x200000 and fb1 at 0x21ef00 (overlapping fb0's 240-row span).
  const fb0 = 0x200000;
  const fb1 = 0x21ef00;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 291, 216)]),
    fb0,
    0,
    false,
    292,
    217,
  );
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x07c107c1 }), fillRectWord(0, 0, 291, 216)]),
    fb1,
    0,
    false,
    292,
    217,
  );
  const viFb1 = { origin: fb1, width: 292, ctrl: 2, hVideo: 292, vVideo: 434, xScale: 1024, yScale: 1024 };
  assert.equal(r.presentFboIfFresh(viFb1), true, 'valid fb1 must present');

  // Invalidate fb1 (e.g. CPU overwrite): presentFboIfFresh MUST return false rather than
  // falling through to fb0's unused lower rows!
  r.invalidateSurface(fb1, 0, false);
  assert.equal(r.presentFboIfFresh(viFb1), false, 'invalidated closest fb1 must not fall through to fb0');

  // Scanning 240 rows on a 230-row target must reject presentation (no 5% slack!).
  const fbShort = 0x300000;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x003f003f }), fillRectWord(0, 0, 319, 229)]),
    fbShort,
    0,
    false,
    320,
    230,
  );
  const viTall = { origin: fbShort, width: 320, ctrl: 2, hVideo: 320, vVideo: 480, xScale: 1024, yScale: 1024 };
  assert.equal(r.presentFboIfFresh(viTall), false, 'VI scan past validRows (240 vs 230) must fall back to SW');

  // After invalidating a full 240-row target, a 3-row redraw must NOT present a 240-row VI scan!
  const fbPartial = 0x380000;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 239)]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  const viPartial = { origin: fbPartial, width: 320, ctrl: 2, hVideo: 320, vVideo: 480, xScale: 1024, yScale: 1024 };
  assert.equal(r.presentFboIfFresh(viPartial), true, 'full 240-row clear must present');
  r.invalidateSurface(fbPartial, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x07c107c1 }), fillRectWord(0, 0, 319, 2)]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viPartial), false, '3-row top redraw after invalidation must not present 240 rows');

  // Redrawing only bottom rows 230..239 (or 237..239) after invalidation must NOT present 240 rows!
  r.invalidateSurface(fbPartial, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x07c107c1 }), fillRectWord(0, 230, 319, 239)]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viPartial), false, 'bottom-strip redraw after invalidation must not present 240 rows');

  // Redrawing only narrow columns 1..3 (full height) after invalidation must NOT present 320x240!
  r.invalidateSurface(fbPartial, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x07c107c1 }), fillRectWord(1, 0, 3, 239)]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viPartial), false, 'narrow-column redraw after invalidation must not present 320x240');

  // Astra #6: Two full-height triangles spanning x=0..150 and x=170..320 (20-col hole) must NOT present!
  r.invalidateSurface(fbPartial, 0, false);
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 0 }),
      ...nonShadedTriangleWords(0, 150, 0, 240),
      ...nonShadedTriangleWords(170, 320, 0, 240),
    ]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viPartial), false, 'triangles with 20-col gap after invalidation must not present');

  // Positive control: two gapless full-height opaque triangles covering 0..160 + 160..320 prove 100% coverage.
  r.invalidateSurface(fbPartial, 0, false);
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 0 }),
      ...nonShadedTriangleWords(0, 160, 0, 240),
      ...nonShadedTriangleWords(160, 320, 0, 240),
    ]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viPartial), true, 'gapless opaque triangles covering full 320x240 must present');

  // Opus non-blocking #2: A full-width blended/translucent rectangle after invalidation must NOT present!
  r.invalidateSurface(fbPartial, 0, false);
  const omBlended = (BigInt(0x2f << 24) << 32n) | 0x0c18_4870n; // 1-cycle forceBlend + imageRead (translucent)
  const texRectFull = [
    (BigInt(0x24 << 24) << 32n) | (BigInt(319 * 4) << 44n) | (BigInt(239 * 4) << 32n),
    (4n << 26n) | (1n << 10n),
  ];
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0 }), omBlended, ...texRectFull]),
    fbPartial,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viPartial), false, 'translucent full-width rect after invalidation must not present');

  // Fresh or rollback-reset targets with an overscan border (e.g. 10..310 x 10..230 with alpha_compare_en,
  // batch_rows=230 while VI scans 238 rows) must stay on GPU FBO presentation rather than SW fallback.
  const fbOverscan = 0x3da800;
  const omAlphaCmp = (BigInt(0x2f << 24) << 32n) | 0x0f0a_4001n;
  const texRectInset = [
    (BigInt(0x24 << 24) << 32n) | (BigInt(310 * 4) << 44n) | (BigInt(230 * 4) << 32n) | (BigInt(10 * 4) << 12n) | BigInt(10 * 4),
    (4n << 26n) | (1n << 10n),
  ];
  const viOverscan = { origin: fbOverscan, width: 320, ctrl: 2, hVideo: 320, vVideo: 476, xScale: 1024, yScale: 1024 };
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0 }), omAlphaCmp, ...texRectInset]),
    fbOverscan,
    0,
    false,
    320,
    230,
  );
  assert.equal(r.presentFboIfFresh(viOverscan), true, 'fresh overscan-inset GPU target must present');
  r.invalidateAll();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0 }), omAlphaCmp, ...texRectInset]),
    fbOverscan,
    0,
    false,
    320,
    230,
  );
  assert.equal(r.presentFboIfFresh(viOverscan), true, 'rollback-reset overscan-inset GPU target must clear and present');
  r.invalidateSurface(fbOverscan, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0 }), omAlphaCmp, ...texRectInset]),
    fbOverscan,
    0,
    false,
    320,
    230,
  );
  assert.equal(r.presentFboIfFresh(viOverscan), false, 'host-invalidated overscan-inset target must fall back to SW');
  r.close();
});

test('WebGL2 renderer never draws into a color/depth pair of different heights', () => {
  const mock = makeMockCanvas();
  // Track attachment heights the way WebGL2 checks them: a mismatch is
  // FRAMEBUFFER_INCOMPLETE_DIMENSIONS and every draw or clear is dropped.
  const gl = mock.canvas.getContext('webgl2') as unknown as Record<string, unknown>;
  type Obj = { h?: number; color?: Obj; depth?: Obj };
  let tex: Obj | null = null;
  let rbo: Obj | null = null;
  let fbo: Obj | null = null;
  const mismatches: string[] = [];
  gl.bindTexture = (_t: number, o: Obj | null) => { tex = o; };
  gl.texStorage2D = (_t: number, _l: number, _f: number, _w: number, h: number) => { tex!.h = h; };
  gl.bindRenderbuffer = (_t: number, o: Obj | null) => { rbo = o; };
  gl.renderbufferStorage = (_t: number, _f: number, _w: number, h: number) => { rbo!.h = h; };
  gl.bindFramebuffer = (_t: number, o: Obj | null) => { fbo = o; };
  gl.framebufferTexture2D = (_t: number, _a: number, _tt: number, o: Obj) => { fbo!.color = o; };
  gl.framebufferRenderbuffer = (_t: number, _a: number, _rt: number, o: Obj) => { fbo!.depth = o; };
  const check = (op: string) => () => {
    if (fbo?.color && fbo.depth && fbo.color.h !== fbo.depth.h) {
      mismatches.push(`${op}: color ${fbo.color.h}, depth ${fbo.depth.h}`);
    }
  };
  gl.drawArrays = check('drawArrays');
  gl.drawElements = check('drawElements');
  gl.clear = check('clear');
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // Two 320-wide frame buffers share one Z-buffer. The first is drawn under a 459-row scissor
  // once, which grows it and the Z-buffer; the second only ever needs 240 rows.
  const zb = 0x5d5600;
  const fbs = [0x2a200, 0x4fa00];
  const frame = (fb: number, rows: number) => {
    r.executeBatch(
      makePacket([...pktInitState({ cycleMode: 3, maskImage: zb }), fillRectWord(0, 0, 319, 239)]),
      zb, 0, false, 320, 240,
    );
    r.executeBatch(
      makePacket([...pktInitState({ cycleMode: 3, fill: 0x00010001, maskImage: zb }), fillRectWord(0, 0, 319, 239)]),
      fb, 0, false, 320, 240,
    );
    r.executeBatch(
      makePacket([
        ...pktInitState({ zCmp: true, zUpd: true, scYhi: rows, maskImage: zb }),
        ...nonShadedTriangleWords(10, 90, 10, 90),
      ]),
      fb, zb, true, 320, rows,
    );
    r.flush!();
  };
  const vi = (fb: number, rows: number) =>
    ({ origin: fb, width: 320, ctrl: 2, hVideo: 320, vVideo: rows * 2, xScale: 1024, yScale: 1024 });
  frame(fbs[1], 240);
  frame(fbs[0], 459);
  frame(fbs[1], 240);
  assert.deepEqual(mismatches, []);
  assert.equal(r.presentFboIfFresh(vi(fbs[1], 240)), true, 'the shorter buffer still presents');
  assert.equal(r.presentFboIfFresh(vi(fbs[1], 300)), false, 'grown rows the game never drew must not present');
  r.close();
});

test('WebGL2 renderer presents an interlaced frame whose VI width skips every other row', () => {
  const mock = makeMockCanvas();
  const gl = mock.canvas.getContext('webgl2') as unknown as Record<string, unknown>;
  const uv: Record<string, number[]> = {};
  gl.uniform2f = (loc: { name: string }, a: number, b: number) => { uv[loc.name] = [a, b]; };
  const uniforms: Record<string, number> = {};
  gl.uniform1f = (loc: { name: string }, v: number) => { uniforms[loc.name] = v; };
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const fb = 0x34000;
  const draw = (rows: number) =>
    r.executeBatch(
      makePacket([
        ...pktInitState({ cycleMode: 3, fill: 0xf801f801, scXhi: 640, scYhi: rows }),
        fillRectWord(0, 0, 639, rows - 1),
      ]),
      fb, 0, false, 640, rows,
    );
  // Donkey Kong 64's startup logos: 640x480, 237 lines a field, starting on the second row.
  const vi = {
    origin: fb + 1280, width: 1280, ctrl: 0x13056,
    hVideo: 0x6c02ec, vVideo: 0x2301fd, xScale: 0x400, yScale: 0x400,
  };
  draw(480);
  assert.equal(r.presentFboIfFresh(vi), true, 'the 640-wide frame buffer must present');
  assert.deepEqual(uv.u_uvOffset, [0, 1 / 480]);
  assert.deepEqual(uv.u_uvScale, [1, 474 / 480]);
  assert.equal(uniforms.u_fieldRow, 1, 'and show only the field that starts on row 1');
  assert.equal(r.presentFboIfFresh({ ...vi, ctrl: vi.ctrl & ~0x40 }), false, 'only in interlaced modes');

  // A field reaches twice as far down, so a buffer with only the top half drawn is stale.
  r.invalidateSurface(fb, 0, false);
  draw(240);
  assert.equal(r.presentFboIfFresh(vi), false, 'rows below the drawn half must not present');

  // A leftover 320-wide target at the same address must not hide the real 640-wide frame,
  // whichever was drawn first.
  for (const [base, widths] of [[0x200000, [320, 640]], [0x300000, [640, 320]]] as const) {
    for (const w of widths) {
      r.executeBatch(
        makePacket([
          ...pktInitState({ cycleMode: 3, fill: 0xf801f801, scXhi: w, scYhi: 240 }),
          fillRectWord(0, 0, w - 1, 239),
        ]),
        base, 0, false, w, 240,
      );
    }
    const same = { ...vi, origin: base, width: 640 };
    assert.equal(r.presentFboIfFresh(same), true, 'the exact-width target must present');
    assert.equal(uniforms.u_fieldRow, -1);
    assert.deepEqual(uv.u_uvScale, [1, 237 / 240]);
  }
  r.close();
});

test('WebGL2 renderer clips FillRect against left and right scissor bounds', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // Scissor [16, 304) x [0, 240):
  // 1) FillRect entirely past right edge (x0=304..319) must produce 0 draws.
  // 2) FillRect entirely before left edge (x0=0..15) must produce 0 draws.
  const scClip = (BigInt((0x2d << 24) | ((16 * 4) << 12)) << 32n) | BigInt(((304 * 4) << 12) | (240 * 4));
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 3, fill: 0xf801f801 }),
      scClip,
      fillRectWord(304, 10, 319, 40),
      fillRectWord(0, 10, 15, 40),
    ]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  assert.equal(mock.primUploads.length, 0, 'out-of-scissor FillRects must be culled');
  assert.equal(mock.ops.filter((o) => o.op === 'clear').length, 0, 'out-of-scissor FillRects must not clear');

  // 3) FillRect straddling right edge (x0=280..319) must clamp gl.scissor to [280..=304] (w=25).
  mock.clearOps();
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 3, fill: 0xf801f801 }),
      scClip,
      fillRectWord(280, 10, 319, 40),
    ]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  const scissors = mock.ops.filter((o) => o.op === 'scissor');
  assert.equal(scissors.length, 1, 'straddling FillRect must emit 1 scissored clear');
  assert.deepEqual(scissors[0].args, [280, 10, 25, 31], 'straddling FillRect must clamp right edge to scXhi');
  r.close();
});

test('WebGL2 renderer preserves invalidatedByHost across cropped VI scans, reallocations, and invalidateAll, and rejects partial post-rollback draws', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const viFull = {
    origin: 0x300000,
    width: 320,
    ctrl: 2,
    hVideo: (0 << 16) | 320,
    vVideo: (0 << 16) | 480,
    xScale: 1024,
    yScale: 1024,
  };
  const viCropped = {
    origin: 0x300000 + 10 * 320 * 2,
    width: 320,
    ctrl: 2,
    hVideo: (0 << 16) | 320,
    vVideo: (0 << 16) | 440,
    xScale: 1024,
    yScale: 1024,
  };

  // 1. Invalidate a 240-row target, redraw only rows 10..229:
  //    Full 240p rejected, cropped 220p accepted, then full 240p MUST still be rejected!
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 239)]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.invalidateSurface(0x300000, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 10, 319, 229)]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viFull), false, 'full 240p must be rejected when rows 0..9/230..239 uncovered');
  assert.equal(r.presentFboIfFresh(viCropped), true, 'cropped 220p inside covered rows 10..229 may present');
  assert.equal(r.presentFboIfFresh(viFull), false, 'cropped presentation must NOT release invalidatedByHost for full 240p');

  // 2. Quality tier change / target reallocation after host invalidation must preserve invalidatedByHost.
  r.invalidateSurface(0x300000, 0, false);
  r.setQualityTier!(0); // 1x -> 2x reallocation
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 2)]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viFull), false, 'reallocated host-invalidated target with 3 rows must be rejected');

  // 3. invalidateAll() must preserve invalidatedByHost and reject a single small draw under 240-row scissor.
  r.invalidateAll();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 2)]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(viFull), false, 'post-invalidateAll single small draw must be rejected');

  // 4. Fresh target -> invalidateAll() -> single small draw under 240-row scissor must be rejected,
  //    then full-viewport inset clear (rows 10..229) must be accepted!
  const vi2 = { ...viFull, origin: 0x340000, vVideo: (0 << 16) | 476 };
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 239)]),
    0x340000,
    0,
    false,
    320,
    240,
  );
  r.invalidateAll();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 2)]),
    0x340000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(vi2), false, 'deep-rollback target with only 3 top rows must not present');

  // 4b. Bottom-only 3-row strip (rows 237..239) must NOT satisfy coverage after invalidateAll().
  r.invalidateAll();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 237, 319, 239)]),
    0x340000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(vi2), false, 'deep-rollback target with only bottom strip (rows 237..239) must not present');

  // 4c. Asymmetric partial clear (rows 0..203 = 85% height, missing 36 bottom rows) must NOT present.
  r.invalidateAll();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 203)]),
    0x340000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(vi2), false, 'asymmetric partial clear (rows 0..203) must not bypass post-rollback coverage');

  // 4d. Growing-scissor bypass: clear rows 0..119 with batchRows=120, then draw rows 237..239 with
  //     batchRows=240 (117 rows uncovered in the middle) must NOT present!
  r.invalidateAll();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 119)]),
    0x340000,
    0,
    false,
    320,
    120,
  );
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 237, 319, 239)]),
    0x340000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(vi2), false, 'growing-scissor clear (0..119 then 237..239) must not bypass post-rollback coverage');

  // 4e. Two contiguous split-screen inset clears (10..119 then 120..229) MUST be accepted!
  r.invalidateAll();
  const scHalfTop = (BigInt((0x2d << 24) | ((10 * 4) << 12) | (10 * 4)) << 32n) | BigInt(((310 * 4) << 12) | (120 * 4));
  const scHalfBot = (BigInt((0x2d << 24) | ((10 * 4) << 12) | (120 * 4)) << 32n) | BigInt(((310 * 4) << 12) | (230 * 4));
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), scHalfTop, fillRectWord(0, 10, 319, 119)]),
    0x340000,
    0,
    false,
    320,
    120,
  );
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), scHalfBot, fillRectWord(0, 120, 319, 229)]),
    0x340000,
    0,
    false,
    320,
    230,
  );
  assert.equal(r.presentFboIfFresh(vi2), true, 'two contiguous split-screen inset clears (10..119 + 120..229) may present');

  // 4f. Cropped 120-row VI presentation after clearing 0..119 must NOT prematurely release
  //     needsFullCoverage when a later batch grows validRows to 240 with only rows 237..239 drawn.
  r.invalidateAll();
  const viHalf = { ...vi2, vVideo: (0 << 16) | 240 };
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 119)]),
    0x340000,
    0,
    false,
    320,
    120,
  );
  assert.equal(r.presentFboIfFresh(viHalf), true, '120-row VI inside cleared 0..119 may present');
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 237, 319, 239)]),
    0x340000,
    0,
    false,
    320,
    240,
  );
  assert.equal(r.presentFboIfFresh(vi2), false, 'cropped presentation must not release needsFullCoverage for later uncovered rows');

  r.invalidateAll();
  const scInset = (BigInt((0x2d << 24) | ((10 * 4) << 12) | (10 * 4)) << 32n) | BigInt(((310 * 4) << 12) | (230 * 4));
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), scInset, fillRectWord(0, 10, 319, 229)]),
    0x340000,
    0,
    false,
    320,
    230,
  );
  assert.equal(r.presentFboIfFresh(vi2), true, 'deep-rollback target with full inset viewport covered may present');
  r.close();
});

test('WebGL2 renderer deduplicates identical TMEM rows (with exact memcmp safety) and active-tile descriptors', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  const makePatch = (tile: number, start: number, vals: number[]): bigint[] => {
    const dataWords = (vals.length + 3) >>> 2;
    const hdr = (1n << 62n) | (BigInt(tile & 7) << 56n) | (BigInt(start) << 16n) | BigInt(vals.length);
    const sz = (BigInt(tile) << 40n) | BigInt((vals.length << 2) & 0xfff);
    const out: bigint[] = [hdr, sz];
    for (let w = 0; w < dataWords; w++) {
      let v = 0n;
      for (let k = 0; k < 4; k++) {
        const idx = w * 4 + k;
        if (idx < vals.length) v |= BigInt(vals[idx] & 0xffff) << BigInt(k * 16);
      }
      out.push(v);
    }
    return out;
  };
  const setTile = (tile: number, line: number, tmem: number): bigint => {
    const hi = (0x35 << 24) | (2 << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
    const lo = (tile & 7) << 24;
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };

  const combTex = 1n << 37n; // 1-cycle TEXEL0 on tile 0
  const texA = Array.from({ length: 64 }, (_, i) => (0x1000 + i) & 0xffff);
  const texB = Array.from({ length: 64 }, (_, i) => (0x2000 + i) & 0xffff);
  // texACollide matches texA on EVERY strided fingerprint offset (k%32===0 and k%32===15 in i32)
  // and differs ONLY at u16 index 10 (i32 index 5): exact memcmp MUST reject dedup!
  const texACollide = [...texA];
  texACollide[10] = 0xbeef;

  const words: bigint[] = [
    ...pktInitState({ cycleMode: 0, combine: combTex, includeTmem: true }),
    setTile(0, 8, 0),
    // Draw 0: load texA via load tile 7, draw on tile 0
    ...makePatch(7, 0, texA),
    ...nonShadedTriangleWords(10, 40, 10, 40),
    // Draw 1: load texB via load tile 7 (changes unused tile 7 sz), draw on tile 0
    ...makePatch(7, 0, texB),
    ...nonShadedTriangleWords(50, 80, 10, 40),
    // Draw 2: reload texA via load tile 7 -> MUST reuse Draw 0's TMEM row AND tile-set row!
    ...makePatch(7, 0, texA),
    ...nonShadedTriangleWords(90, 120, 10, 40),
    // Draw 3: load texACollide (same strided fingerprint as texA, differs only at u16[10]) -> MUST allocate new TMEM row!
    ...makePatch(7, 0, texACollide),
    ...nonShadedTriangleWords(130, 160, 10, 40),
    // Draw 4: change tile 0 to line=16 -> allocates tile row 1, then revert tile 0 to line=8 -> reuses tile row 0!
    setTile(0, 16, 0),
    ...nonShadedTriangleWords(170, 200, 10, 40),
    setTile(0, 8, 0),
    ...nonShadedTriangleWords(210, 240, 10, 40),
  ];

  r.executeBatch(makePacket(words), 0x300000, 0, false, 320, 240);
  r.flush!();

  assert.equal(mock.primUploads.length, 1);
  assert.equal(mock.tmemUploads.length, 1);
  // 3 unique TMEM states (texA, texB, texACollide) across 6 textured draws!
  assert.equal(mock.tmemUploads[0].h, 3, 'duplicate texA must reuse TMEM row while unsampled-offset diff allocates new row');
  const p = mock.primUploads[0].data;
  const tmemRowOf = (i: number) => (p[i * 60 + 9] >>> 16) & 0x3ff;
  const tileRowOf = (i: number) => p[i * 60 + 10];
  assert.equal(tmemRowOf(0), 0);
  assert.equal(tmemRowOf(1), 1);
  assert.equal(tmemRowOf(2), 0, 'reloaded identical texA must reuse row 0');
  assert.equal(tmemRowOf(3), 2, 'unsampled-offset difference must never collide with row 0');
  assert.equal(mock.tmemUploads[0].data[2 * 2048 + 10], 0xbeef);

  // Tile uploads: only 2 unique tile-0 states (line=8 and line=16); unused tile-7 changes never allocate rows!
  const tileUploads = mock.ops.filter((o) => o.op === 'texSubImage2D' && o.args[0] === 0x84c1);
  assert.equal(tileUploads.length, 1);
  assert.equal(tileUploads[0].args[3], 2, 'only 2 unique tile-0 rows uploaded despite 4 tile-7 patches and tile-0 roundtrip');
  assert.equal(tileRowOf(0), 0);
  assert.equal(tileRowOf(1), 0, 'unused tile-7 patch must reuse tile-0 row');
  assert.equal(tileRowOf(2), 0);
  assert.equal(tileRowOf(4), 1);
  assert.equal(tileRowOf(5), 0, 'reverting tile-0 descriptor must reuse cached row 0');
  r.close();
});

test('WebGL2 renderer merges integer-aligned knees and packs short straddling triangles into one quad', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  const makeTri = (yh: number, ym: number, yl: number): bigint[] => {
    const hi = (0x08 << 24) | 0x0080_0000 | (yl & 0x3fff);
    const lo = ((ym & 0x3fff) << 16) | (yh & 0x3fff);
    return [
      (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0),
      (BigInt((80 << 16) >>> 0) << 32n) | BigInt(((1 << 15) << 2) >>> 0),
      (BigInt((20 << 16) >>> 0) << 32n) | BigInt(((1 << 15) << 2) >>> 0),
      (BigInt((90 << 16) >>> 0) << 32n) | BigInt(((-1 << 15) << 2) >>> 0),
    ];
  };

  // 1) Integer-aligned knee ym = 20*4 (split=0): upper [10..20) + merged lower [20..30) = 2 quads (8 verts = 24 floats).
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0 }), ...makeTri(10 * 4, 20 * 4, 30 * 4)]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  assert.equal(mock.vertUploads[0].data.length, 24, 'integer-aligned knee must emit 2 quads (8 verts = 24 floats)');

  // 2) Short triangle (height 3 scanlines) with fractional knee ym = 11*4+2: 1 tight quad (4 verts = 12 floats).
  mock.clearOps();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0 }), ...makeTri(10 * 4, 11 * 4 + 2, 13 * 4)]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  assert.equal(mock.vertUploads[0].data.length, 12, 'short straddling triangle must emit 1 quad (4 verts = 12 floats)');
  r.close();
});

test('WebGL2 renderer recovers host-invalidated overscanned viewports while rejecting partial or translucent redraws', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const setScissor = (x0: number, y0: number, x1: number, y1: number): bigint =>
    (BigInt(((0x2d << 24) | (((x0 * 4) & 0xfff) << 12) | ((y0 * 4) & 0xfff)) >>> 0) << 32n) |
    BigInt(((((x1 * 4) & 0xfff) << 12) | ((y1 * 4) & 0xfff)) >>> 0);
  const texRect = (x0: number, y0: number, x1: number, y1: number): bigint[] => [
    (BigInt(((0x24 << 24) | (((x1 * 4) & 0xfff) << 12) | ((y1 * 4) & 0xfff)) >>> 0) << 32n) |
      BigInt(((((x0 * 4) & 0xfff) << 12) | ((y0 * 4) & 0xfff)) >>> 0),
    (4n << 26n) | (1n << 10n),
  ];

  // 1) HAL-style 320x230 overscan scissor [10,10,310,230] with contiguous TexRect strips (even 1 row shy at 229).
  const fbHal = 0x392a00;
  const viHal = { origin: fbHal + 320 * 2, width: 320, ctrl: 2, hVideo: 320, vVideo: 474, xScale: 1024, yScale: 1024 };
  const omHal = (BigInt(0x2f << 24) << 32n) | 0x0f0a_4001n;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x00010001 }), setScissor(10, 10, 310, 230), fillRectWord(10, 10, 309, 229)]),
    fbHal, 0, false, 320, 230,
  );
  r.invalidateSurface(fbHal, 0, false);
  const halWords: bigint[] = [...pktInitState({ cycleMode: 0 }), setScissor(10, 10, 310, 230), omHal];
  for (let y = 10; y < 225; y += 5) halWords.push(...texRect(10, y, 310, y + 5));
  halWords.push(...texRect(10, 225, 310, 229)); // 1 row shy of 230 (Kirby 64)
  r.executeBatch(makePacket(halWords), fbHal, 0, false, 320, 230);
  assert.equal(r.presentFboIfFresh(viHal), true, 'host-invalidated 320x230 overscanned HAL viewport must recover and present');

  // 2) Star Fox 320x232 FillRect & Conker 292x216 FillRect overscanned scissors recover cleanly.
  const fbSf = 0x3b5000;
  const viSf = { origin: fbSf + 320 * 2, width: 320, ctrl: 2, hVideo: 320, vVideo: 474, xScale: 1024, yScale: 1024 };
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x00010001 }), setScissor(8, 8, 312, 232), fillRectWord(8, 8, 311, 231)]),
    fbSf, 0, false, 320, 232,
  );
  r.invalidateSurface(fbSf, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), setScissor(8, 8, 312, 232), fillRectWord(8, 8, 311, 231)]),
    fbSf, 0, false, 320, 232,
  );
  assert.equal(r.presentFboIfFresh(viSf), true, 'host-invalidated 320x232 overscan FillRect must recover');

  const fbConker = 0x3d6300;
  const viConker = { origin: fbConker + 292 * 2, width: 292, ctrl: 2, hVideo: 292, vVideo: 426, xScale: 1024, yScale: 1024 };
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x00010001 }), setScissor(2, 0, 290, 216), fillRectWord(2, 0, 289, 215)]),
    fbConker, 0, false, 292, 216,
  );
  r.invalidateSurface(fbConker, 0, false);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), setScissor(2, 0, 290, 216), fillRectWord(2, 0, 289, 215)]),
    fbConker, 0, false, 292, 216,
  );
  assert.equal(r.presentFboIfFresh(viConker), true, 'host-invalidated 292x216 horizontal-overscan FillRect must recover');

  // 3) F-Zero X 320x232 RGBA16 TEXEL0_ALPHA XLU_SURF full-viewport strips recover cleanly.
  const fbFz = 0x200000;
  const viFz = { origin: fbFz + 320 * 2, width: 320, ctrl: 2, hVideo: 320, vVideo: 474, xScale: 1024, yScale: 1024 };
  const omFz = (BigInt(0x2f << 24) << 32n) | 0x0040_4240n;
  const combTex0Alpha = (0x00ff_ffffn << 32n) | 0xfffc_f279n;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0x00010001 }), setScissor(12, 8, 308, 232), fillRectWord(12, 8, 307, 231)]),
    fbFz, 0, false, 320, 232,
  );
  r.invalidateSurface(fbFz, 0, false);
  const fzWords: bigint[] = [...pktInitState({ cycleMode: 0, combine: combTex0Alpha }), setScissor(12, 8, 308, 232), omFz];
  for (let y = 8; y < 232; y += 4) fzWords.push(...texRect(8, y, 312, y + 4));
  r.executeBatch(makePacket(fzWords), fbFz, 0, false, 320, 232);
  assert.equal(r.presentFboIfFresh(viFz), true, 'host-invalidated 320x232 TEXEL0_ALPHA XLU_SURF strips must recover');

  // 4) Negative controls: incomplete vertical strips or PRIM_ALPHA translucent fade inside overscan scissor MUST stay rejected.
  r.invalidateSurface(fbFz, 0, false);
  const partialFz: bigint[] = [...pktInitState({ cycleMode: 0, combine: combTex0Alpha }), setScissor(12, 8, 308, 232), omFz];
  for (let y = 8; y < 120; y += 4) partialFz.push(...texRect(8, y, 312, y + 4));
  r.executeBatch(makePacket(partialFz), fbFz, 0, false, 320, 232);
  assert.equal(r.presentFboIfFresh(viFz), false, 'incomplete vertical strips in overscan scissor must remain rejected');

  r.invalidateSurface(fbFz, 0, false);
  const combPrimAlpha = (0x00ff_ffffn << 32n) | 0xfffc_f27bn; // c1_ad = 3 (PRIM_ALPHA)
  const fadeFz: bigint[] = [...pktInitState({ cycleMode: 0, combine: combPrimAlpha }), setScissor(12, 8, 308, 232), omFz];
  for (let y = 8; y < 232; y += 4) fadeFz.push(...texRect(8, y, 312, y + 4));
  r.executeBatch(makePacket(fadeFz), fbFz, 0, false, 320, 232);
  assert.equal(r.presentFboIfFresh(viFz), false, 'translucent PRIM_ALPHA fade in overscan scissor must remain rejected');
  r.close();
});

test('WebGL2 renderer skips mid-batch flushes on offscreen PKT_FB_TO_TMEM strips and batches small FillRect clears', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const combTex0 = 1n << 37n;
  const texRect = (x0: number, y0: number, x1: number, y1: number): bigint[] => [
    (BigInt(((0x24 << 24) | (((x1 * 4) & 0xfff) << 12) | ((y1 * 4) & 0xfff)) >>> 0) << 32n) |
      BigInt(((((x0 * 4) & 0xfff) << 12) | ((y0 * 4) & 0xfff)) >>> 0),
    (4n << 26n) | (1n << 10n),
  ];

  // Establish closed offscreen source target 0x3a92c0
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 239)]),
    0x3a92c0, 0, false, 320, 240,
  );
  r.flush!();
  mock.clearOps();
  const flushesBefore = r.getStats().flushes!;
  const drawsBefore = r.getStats().glDrawCalls;

  // 40 alternating offscreen R2T strips (0x3a92c0 -> 0x500) must coalesce into 1 flush & 1 drawElements!
  const r2tWords: bigint[] = [...pktInitState({ cycleMode: 0, combine: combTex0 })];
  for (let s = 0; s < 40; s++) {
    r2tWords.push(...pktFbToTmem(0x3a92c0, 320), ...texRect(0, s * 5, 320, s * 5 + 5));
  }
  r.executeBatch(makePacket(r2tWords), 0x500, 0, false, 320, 240);
  r.flush!();
  assert.equal(r.getStats().flushes! - flushesBefore, 1, 'offscreen PKT_FB_TO_TMEM strips must coalesce into 1 flush');
  assert.equal(r.getStats().glDrawCalls - drawsBefore, 1, 'offscreen PKT_FB_TO_TMEM strips must coalesce into 1 draw call');

  // Same-target R2T (0x500 -> 0x500) MUST still flush queued draws before sampling!
  const flBeforeSame = r.getStats().flushes!;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0, combine: combTex0 }), ...texRect(0, 0, 32, 32), ...pktFbToTmem(0x500, 320)]),
    0x500, 0, false, 320, 240,
  );
  assert.equal(r.getStats().flushes! - flBeforeSame, 1, 'same-target PKT_FB_TO_TMEM must flush pending draws first');

  // Small 1x1 starfield FillRects and 4-row gradient FillRect strips must batch as quads (0 gl.clear calls).
  r.flush!();
  mock.clearOps();
  const fillWords: bigint[] = [...pktInitState({ cycleMode: 3, fill: 0xf801f801 })];
  for (let k = 0; k < 40; k++) fillWords.push(fillRectWord(10 + k * 4, 20 + k, 10 + k * 4, 20 + k));
  for (let y = 0; y < 80; y += 4) fillWords.push(fillRectWord(12, y, 307, y + 3));
  r.executeBatch(makePacket(fillWords), 0x500, 0, false, 320, 240);
  r.flush!();
  assert.equal(mock.ops.filter((o) => o.op === 'clear').length, 0, 'small/narrow FillRects must not invoke gl.clear');
  assert.equal(mock.ops.filter((o) => o.op === 'drawElements').length, 1, 'batched small FillRects must merge into 1 draw call');
  r.close();
});

test('WebGL2 renderer active-range TMEM deduplication ignores stale trailing bytes and unused CI4 banks while catching active changes', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  const makePatch = (tile: number, start: number, vals: number[]): bigint[] => {
    const dataWords = (vals.length + 3) >>> 2;
    const hdr = (1n << 62n) | (BigInt(tile & 7) << 56n) | (BigInt(start) << 16n) | BigInt(vals.length);
    const sz = (BigInt(tile) << 40n) | BigInt((vals.length << 2) & 0xfff);
    const out: bigint[] = [hdr, sz];
    for (let w = 0; w < dataWords; w++) {
      let v = 0n;
      for (let k = 0; k < 4; k++) {
        const idx = w * 4 + k;
        if (idx < vals.length) v |= BigInt(vals[idx] & 0xffff) << BigInt(k * 16);
      }
      out.push(v);
    }
    return out;
  };
  const setTile = (tile: number, fmt: number, size: number, line: number, tmem: number, pal: number, maskS: number, maskT: number): bigint => {
    const hi = (0x35 << 24) | ((fmt & 7) << 21) | ((size & 3) << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
    const lo = ((tile & 7) << 24) | ((pal & 15) << 20) | ((maskT & 15) << 14) | ((maskS & 15) << 4);
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };
  const setTileSize = (tile: number, w: number, h: number): bigint =>
    (BigInt(0x32 << 24) << 32n) | BigInt((((tile & 7) << 24) | (((w - 1) * 4) << 12) | ((h - 1) * 4)) >>> 0);

  const combTex = 1n << 37n;
  const omTlut = (BigInt(((0x2f << 24) | (1 << 15)) >>> 0) << 32n); // 1-cycle + TLUT enabled
  const texSmall = Array.from({ length: 64 }, (_, i) => (0x3100 + i) & 0xffff); // 128 B = chunk 0
  const texNoise = Array.from({ length: 64 }, (_, i) => (0x7700 + i) & 0xffff);
  const pal0 = Array.from({ length: 64 }, (_, i) => (0x1234 + i) & 0xffff); // chunk 16 (pal 0)
  const pal0Mod = [...pal0];
  pal0Mod[5] = 0xdead;
  const pal3 = Array.from({ length: 64 }, (_, i) => (0x5678 + i) & 0xffff); // chunk 19 (unused pal 3)

  const words: bigint[] = [
    ...pktInitState({ cycleMode: 0, combine: combTex, includeTmem: true }),
    omTlut,
    // Tile 0: CI4 16x16 at tmem=0 (line=1 -> 8 B/row -> 128 B = chunk 0), palette 0 (chunk 16)
    setTile(0, 2, 0, 1, 0, 0, 4, 4),
    setTileSize(0, 16, 16),
    // Draw 0: texSmall + pal0 -> allocates TMEM row 0
    ...makePatch(7, 0, texSmall),
    ...makePatch(7, 0x400, pal0),
    ...nonShadedTriangleWords(10, 40, 10, 40),
    // Draw 1: dirty stale trailing bytes (u16[256..320] = chunk 4) AND unused pal 3 (0x4c0 = chunk 19) -> MUST reuse row 0!
    ...makePatch(7, 256, texNoise),
    ...makePatch(7, 0x4c0, pal3),
    ...nonShadedTriangleWords(50, 80, 10, 40),
    // Draw 2: modify active pal 0 (0x400 = chunk 16) -> MUST allocate new row 1!
    ...makePatch(7, 0x400, pal0Mod),
    ...nonShadedTriangleWords(90, 120, 10, 40),
    // Draw 3: restore pal 0 while stale bytes stay dirty -> MUST reuse row 0!
    ...makePatch(7, 0x400, pal0),
    ...nonShadedTriangleWords(130, 160, 10, 40),
  ];

  r.executeBatch(makePacket(words), 0x300000, 0, false, 320, 240);
  r.flush!();

  assert.equal(mock.tmemUploads.length, 1);
  assert.equal(mock.tmemUploads[0].h, 2, 'only 2 unique active TMEM states should upload across 4 draws');
  const p = mock.primUploads[0].data;
  const tmemRowOf = (i: number) => (p[i * 60 + 9] >>> 16) & 0x3ff;
  assert.equal(tmemRowOf(0), 0);
  assert.equal(tmemRowOf(1), 0, 'stale trailing bytes and unused CI4 bank must reuse row 0');
  assert.equal(tmemRowOf(2), 1, 'active CI4 palette bank change must allocate new row 1');
  assert.equal(tmemRowOf(3), 0, 'restoring active CI4 palette with dirty trailing bytes must reuse row 0');
  r.close();
});

test('WebGL2 renderer retains persistent TMEM and tile-set rows across flushes and rotates banks on invalidateAll', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  const makePatch = (tile: number, start: number, vals: number[]): bigint[] => {
    const dataWords = (vals.length + 3) >>> 2;
    const hdr = (1n << 62n) | (BigInt(tile & 7) << 56n) | (BigInt(start) << 16n) | BigInt(vals.length);
    const sz = (BigInt(tile) << 40n) | BigInt((vals.length << 2) & 0xfff);
    const out: bigint[] = [hdr, sz];
    for (let w = 0; w < dataWords; w++) {
      let v = 0n;
      for (let k = 0; k < 4; k++) {
        const idx = w * 4 + k;
        if (idx < vals.length) v |= BigInt(vals[idx] & 0xffff) << BigInt(k * 16);
      }
      out.push(v);
    }
    return out;
  };
  const setTile = (tile: number, line: number, tmem: number): bigint => {
    const hi = (0x35 << 24) | (2 << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
    const lo = (tile & 7) << 24;
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };

  // Real 1-cycle TEXEL0 combiner (c1_ac = 7 ZERO, no LOD).
  const combTex = (1n << 37n) | (7n << 18n);
  const texA = Array.from({ length: 64 }, (_, i) => (0x4100 + i) & 0xffff);
  const texB = Array.from({ length: 64 }, (_, i) => (0x5200 + i) & 0xffff);
  const texC = Array.from({ length: 64 }, (_, i) => (0x6300 + i) & 0xffff);

  // Flush 1: uploads texA (row 0), texB (row 1), and tile-0 descriptor (row 0).
  const flush1 = makePacket([
    ...pktInitState({ cycleMode: 0, combine: combTex, includeTmem: true }),
    setTile(0, 8, 0),
    ...makePatch(7, 0, texA),
    ...nonShadedTriangleWords(10, 40, 10, 40),
    ...makePatch(7, 0, texB),
    ...nonShadedTriangleWords(50, 80, 10, 40),
  ]);
  r.executeBatch(flush1, 0x300000, 0, false, 320, 240);
  r.flush!();
  assert.equal(mock.tmemUploads.length, 1);
  assert.equal(mock.tmemUploads[0].y, 0);
  assert.equal(mock.tmemUploads[0].h, 2);
  const tileUp1 = mock.ops.filter((o) => o.op === 'texSubImage2D' && o.args[0] === 0x84c1);
  assert.equal(tileUp1.length, 1);
  assert.equal(tileUp1[0].args[1], 0);
  assert.equal(tileUp1[0].args[3], 1);

  // Flush 2: identical textures & tile across a new flush -> ZERO TMEM & tile uploads!
  mock.clearOps();
  r.executeBatch(flush1, 0x300000, 0, false, 320, 240);
  r.flush!();
  assert.equal(mock.tmemUploads.length, 0, 'second flush with identical TMEM must upload 0 TMEM rows');
  assert.equal(
    mock.ops.filter((o) => o.op === 'texSubImage2D' && o.args[0] === 0x84c1).length,
    0,
    'second flush with identical tile descriptors must upload 0 tile rows',
  );
  const p2 = mock.primUploads[0].data;
  assert.equal((p2[9] >>> 16) & 0x3ff, 0, 'reused texA must stay on resident TMEM row 0');
  assert.equal((p2[60 + 9] >>> 16) & 0x3ff, 1, 'reused texB must stay on resident TMEM row 1');
  assert.equal(p2[10], 0, 'reused tile-0 must stay on resident tile row 0');

  // Flush 3: append 1 brand-new texture texC -> uploads ONLY delta row y=2, h=1!
  mock.clearOps();
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 0, combine: combTex, includeTmem: true }),
      setTile(0, 8, 0),
      ...makePatch(7, 0, texC),
      ...nonShadedTriangleWords(90, 120, 10, 40),
    ]),
    0x300000,
    0,
    false,
    320,
    240,
  );
  r.flush!();
  assert.equal(mock.tmemUploads.length, 1);
  assert.equal(mock.tmemUploads[0].y, 2, 'append-only TMEM delta must start at row 2');
  assert.equal(mock.tmemUploads[0].h, 1, 'append-only TMEM delta must upload only the 1 new row');
  assert.equal((mock.primUploads[0].data[9] >>> 16) & 0x3ff, 2);

  // invalidateAll() rotates both persistent atlas banks so subsequent draws re-upload at row 0.
  mock.clearOps();
  r.invalidateAll();
  const bankBinds = mock.ops.filter((o) => o.op === 'bindTexture' && (o.args[0] === 0x84c1 || o.args[0] === 0x84c2));
  assert.ok(bankBinds.length >= 2, 'invalidateAll must rotate both persistent tile and TMEM atlas banks');
  r.executeBatch(flush1, 0x300000, 0, false, 320, 240);
  r.flush!();
  assert.equal(mock.tmemUploads.length, 1);
  assert.equal(mock.tmemUploads[0].y, 0, 'post-invalidateAll draw must upload fresh TMEM starting at row 0');
  assert.equal(mock.tmemUploads[0].h, 2);
  r.close();
});

test('WebGL2 renderer rotates persistent TMEM and tile-set atlas banks cleanly on capacity wrap', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  const makePatch = (tile: number, seed: number): bigint[] => {
    const hdr = (1n << 62n) | (BigInt(tile & 7) << 56n) | 4n;
    const sz = BigInt(tile) << 40n;
    const w = BigInt(seed & 0xffff) | (BigInt((seed * 31) & 0xffff) << 16n) | (BigInt((seed * 17) & 0xffff) << 32n);
    return [hdr, sz, w];
  };
  const setTile = (tile: number, line: number, pal: number, shiftS: number): bigint => {
    const hi = (0x35 << 24) | (2 << 19) | ((line & 0x1ff) << 9); // tmem=0 so patch at offset 0 is always active
    const lo = ((tile & 7) << 24) | ((pal & 15) << 20) | (4 << 14) | (4 << 4) | (shiftS & 15);
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };
  const combTex = (1n << 37n) | (7n << 18n);

  // Push 1030 unique TMEM rows and 1030 unique tile descriptors across batches (> 1024 bank cap).
  const totalUnique = 1030;
  const chunkSize = 64;
  for (let base = 0; base < totalUnique; base += chunkSize) {
    const end = Math.min(totalUnique, base + chunkSize);
    const words: bigint[] = [...pktInitState({ cycleMode: 0, combine: combTex, includeTmem: true })];
    for (let k = base; k < end; k++) {
      words.push(setTile(0, 8 + (k & 63), (k >>> 6) & 15, (k >>> 10) & 15));
      words.push(...makePatch(7, k + 1));
      words.push(...nonShadedTriangleWords(10, 30, 10, 30));
    }
    r.executeBatch(makePacket(words), 0x300000, 0, false, 320, 240);
    r.flush!();
  }

  assert.equal(r.getStats().draws, totalUnique, 'capacity wrap must never drop staged draws');
  // Every TMEM & tile row uploaded must stay strictly within [0..1024), and both banks must rotate at least once.
  const tmemBankBinds = new Set(
    mock.ops.filter((o) => o.op === 'bindTexture' && o.args[0] === 0x84c2).map((o) => o.args[1]),
  );
  const tileBankBinds = new Set(
    mock.ops.filter((o) => o.op === 'bindTexture' && o.args[0] === 0x84c1).map((o) => o.args[1]),
  );
  assert.ok(tmemBankBinds.size >= 1, 'TMEM atlas must rotate banks on wrap');
  assert.ok(tileBankBinds.size >= 1, 'tile atlas must rotate banks on wrap');
  for (const u of mock.tmemUploads) {
    assert.ok(u.y >= 0 && u.y + u.h <= 1024, `TMEM upload [${u.y}..${u.y + u.h}) must stay inside 1024-row cap`);
  }
  const lastPrim = mock.primUploads[mock.primUploads.length - 1].data;
  const lastTmemRow = (lastPrim[(lastPrim.length / 60 - 1) * 60 + 9] >>> 16) & 0x3ff;
  assert.equal(lastTmemRow, totalUnique - 1024 - 1, 'wrapped TMEM row index must restart cleanly from 0 on alternate bank');
  r.close();
});

test('WebGL2 renderer dispatches specialized FS_RDP_FLAT and FS_RDP_1C shaders with uber fallback and tier uniform sync', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 })!;

  const progKind = (progId: number): 'flat' | '1c' | 'uber' | 'other' => {
    const src = mock.programFragSrc.get(progId);
    if (!src) return 'other';
    if (src.includes('#define RDP_FLAT 1')) return 'flat';
    if (src.includes('#define RDP_1C 1')) return '1c';
    return 'uber';
  };
  const rdpIds = [...mock.programFragSrc.keys()];
  assert.equal(rdpIds.length, 3, 'init must precompile all 3 RDP shader variants (uber, 1C, FLAT)');
  assert.deepEqual(
    rdpIds.map(progKind).sort(),
    ['1c', 'flat', 'uber'],
    'precompiled variants must cover FLAT, 1C, and uber shaders',
  );

  // 1) FILL mode (small FillRect quad) -> FS_RDP_FLAT
  mock.clearOps();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(10, 10, 14, 14)]),
    0x300000, 0, false, 320, 240,
  );
  r.flush!();
  let draws = mock.ops.filter((o) => o.op === 'drawElements');
  assert.equal(draws.length, 1);
  assert.equal(progKind(draws[0].args[2] as number), 'flat', 'FILL rect must dispatch FS_RDP_FLAT');

  // 2) Untextured 1-cycle shaded triangle (c1_ac=7 ZERO, c1_d=4 SHADE) -> FS_RDP_FLAT
  mock.clearOps();
  const combFlat = (15n << 37n) | (31n << 32n) | (15n << 24n) | (7n << 21n) | (7n << 18n) | (4n << 6n) | (7n << 3n) | 7n;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0, combine: combFlat }), ...nonShadedTriangleWords(10, 40, 10, 40)]),
    0x300000, 0, false, 320, 240,
  );
  r.flush!();
  draws = mock.ops.filter((o) => o.op === 'drawElements');
  assert.equal(draws.length, 1);
  assert.equal(progKind(draws[0].args[2] as number), 'flat', 'untextured 1-cycle draw must dispatch FS_RDP_FLAT');

  // 3) Textured 1-cycle triangle (TEXEL0, no LOD/noise/T1/key) -> FS_RDP_1C
  mock.clearOps();
  const comb1c = (1n << 37n) | (31n << 32n) | (15n << 24n) | (7n << 21n) | (7n << 18n) | (7n << 6n) | (7n << 3n) | 7n;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 0, combine: comb1c }), ...nonShadedTriangleWords(10, 40, 10, 40)]),
    0x300000, 0, false, 320, 240,
  );
  r.flush!();
  draws = mock.ops.filter((o) => o.op === 'drawElements');
  assert.equal(draws.length, 1);
  assert.equal(progKind(draws[0].args[2] as number), '1c', '1-cycle textured draw must dispatch FS_RDP_1C');

  // 4) 2-cycle draw -> uber FS_RDP fallback
  mock.clearOps();
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 1, combine: comb1c }), ...nonShadedTriangleWords(10, 40, 10, 40)]),
    0x300000, 0, false, 320, 240,
  );
  r.flush!();
  draws = mock.ops.filter((o) => o.op === 'drawElements');
  assert.equal(draws.length, 1);
  assert.equal(progKind(draws[0].args[2] as number), 'uber', '2-cycle draw must fall back to uber FS_RDP');

  // 5) Mixed segment (FLAT + 1C with identical pipeline key) upgrades segment shader to 1C with ZERO extra draw split!
  mock.clearOps();
  const setComb1c = (BigInt(0x3c << 24) << 32n) | (comb1c & 0x00ff_ffff_ffff_ffffn);
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 0, combine: combFlat }),
      ...nonShadedTriangleWords(10, 40, 10, 40),
      setComb1c,
      ...nonShadedTriangleWords(50, 80, 10, 40),
    ]),
    0x300000, 0, false, 320, 240,
  );
  r.flush!();
  draws = mock.ops.filter((o) => o.op === 'drawElements');
  assert.equal(draws.length, 1, 'upgrading FLAT -> 1C inside same pipeline segment must not split glDrawCalls');
  assert.equal(progKind(draws[0].args[2] as number), '1c');

  // 6) setQualityTier(2) updates u_scaleShift on all 3 programs and u_fastTex on 1C + uber!
  mock.clearOps();
  r.setQualityTier!(2);
  const scaleUpdates = mock.ops.filter((o) => o.op === 'uniform1i' && o.args[0] === 'u_scaleShift' && o.args[1] === 0);
  const fastTexUpdates = mock.ops.filter((o) => o.op === 'uniform1i' && o.args[0] === 'u_fastTex' && o.args[1] === 1);
  assert.equal(scaleUpdates.length, 3, 'setQualityTier must update u_scaleShift on all 3 RDP programs');
  assert.equal(fastTexUpdates.length, 2, 'setQualityTier must update u_fastTex on FS_RDP_1C and uber FS_RDP');
  r.close();
});

test('WebGL2 renderer clamps wide splitscreen triangle bands to scissor bounds without shifting in-scissor edges', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  // Right-half 4P splitscreen scissor [160, 0, 320, 120]; wide triangle spans x=[20..360], y=[10..60].
  const setScissor = (x0: number, y0: number, x1: number, y1: number): bigint =>
    (BigInt(((0x2d << 24) | (((x0 * 4) & 0xfff) << 12) | ((y0 * 4) & 0xfff)) >>> 0) << 32n) |
    BigInt(((((x1 * 4) & 0xfff) << 12) | ((y1 * 4) & 0xfff)) >>> 0);
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 0 }),
      setScissor(160, 0, 320, 120),
      ...nonShadedTriangleWords(20, 360, 10, 60),
    ]),
    0x300000, 0, false, 320, 240,
  );
  r.flush!();
  assert.equal(mock.vertUploads.length, 1);
  const verts = mock.vertUploads[0].data;
  for (let i = 0; i < verts.length; i += 3) {
    const x = verts[i];
    assert.ok(x >= 160 && x <= 320, `clamped splitscreen vertex x=${x} must stay within scissor [160..320]`);
  }
  r.close();
});

test('WebGL2 renderer handles alternating even/odd interlaced hi-res fields, single-field scissor fills, and field-stepped coverage', () => {
  const mock = makeMockCanvas();
  const gl = mock.canvas.getContext('webgl2') as unknown as Record<string, unknown>;
  const uniforms: Record<string, number> = {};
  const uv: Record<string, number[]> = {};
  gl.uniform1f = (loc: { name: string }, v: number) => { uniforms[loc.name] = v; };
  gl.uniform2f = (loc: { name: string }, a: number, b: number) => { uv[loc.name] = [a, b]; };

  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const fb = 0x790000;
  // SET_SCISSOR with field=1 (bit 25) and odd=0|1 (bit 24)
  const setInterlacedScissor = (w: number, h: number, odd: 0 | 1): bigint => {
    const hi = (0x2d << 24);
    const lo = (1 << 25) | (odd << 24) | (((w * 4) & 0xfff) << 12) | ((h * 4) & 0xfff);
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };
  const drawField = (odd: 0 | 1, rows: number) => {
    r.executeBatch(
      makePacket([
        ...pktInitState({ cycleMode: 3, fill: odd ? 0x07c107c1 : 0xf801f801, scXhi: 512, scYhi: rows }),
        setInterlacedScissor(512, rows, odd),
        fillRectWord(0, 0, 511, rows - 1),
      ]),
      fb,
      0,
      false,
      512,
      rows,
    );
  };

  // Interlaced 512x447 hi-res target with VI width=1024 (rowStep=2), ctrl=0x3246, alternating
  // even field at rowOffset=2 (0x790800) and odd field at rowOffset=1 (0x790400), 224 field lines
  // (lastRow=448 on even field -> 1 row past batchRows=447, covered by interlaced overscanBot!).
  const viEven = {
    origin: fb + 2 * 512 * 2,
    width: 1024,
    ctrl: 0x3246,
    hVideo: (108 << 16) | 748,
    vVideo: (37 << 16) | (37 + 224 * 2),
    xScale: 0x333,
    yScale: 0x400,
  };
  const viOdd = { ...viEven, origin: fb + 1 * 512 * 2 };

  mock.clearOps();
  drawField(0, 447);
  r.flush!();
  // Single-field interlaced Fill_Rectangle MUST route through quad shader (not gl.clear) so the
  // opposite field's scanlines are preserved, and prim flags carry interlace bits (bit 3, odd=0).
  const colorClears = mock.ops.filter((o) => o.op === 'clear' && o.args[0] === 0x4000);
  assert.equal(colorClears.length, 1, 'only initial FBO allocation clear; interlaced FillRect must not gl.clear');
  assert.equal(mock.primUploads.length, 1);
  assert.equal(mock.primUploads[0].data[9] & 0x18, 0x08, 'even field FillRect must set field=1, odd=0 flags');

  assert.equal(r.presentFboIfFresh(viEven), true, 'even interlaced 512x447 field with 1-row bottom overscan must present');
  assert.equal(uniforms.u_fieldRow, 2, 'even field must sample starting on row 2');

  mock.clearOps();
  drawField(1, 447);
  r.flush!();
  assert.equal(mock.primUploads.length, 1);
  assert.equal(mock.primUploads[0].data[9] & 0x18, 0x18, 'odd field FillRect must set field=1, odd=1 flags');
  assert.equal(r.presentFboIfFresh(viOdd), true, 'odd interlaced 512x447 field must present');
  assert.equal(uniforms.u_fieldRow, 1, 'odd field must sample starting on row 1');

  // After host invalidation, redrawing ONLY the even field must allow presenting the even field
  // (stepping rowFull by rowStep=2) while STILL rejecting the un-redrawn odd field!
  const viEvenTight = { ...viEven, vVideo: (37 << 16) | (37 + 221 * 2) }; // lastRow = 442 < 447
  const viOddTight = { ...viOdd, vVideo: (37 << 16) | (37 + 221 * 2) };   // lastRow = 441 < 447
  r.invalidateSurface(fb, 0, false);
  drawField(0, 447);
  assert.equal(r.presentFboIfFresh(viEvenTight), true, 'redrawn even field must present via r += rowStep');
  assert.equal(r.presentFboIfFresh(viOddTight), false, 'un-redrawn odd field must stay rejected after host invalidation');

  drawField(1, 447);
  assert.equal(r.presentFboIfFresh(viOddTight), true, 'redrawn odd field must present once odd rows are covered');

  // Interlaced 2x yScale vertical center alignment (rowStep=1, yStep=2048, yStart=512 on 640x480)
  const fb640 = 0x6d3a00;
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801, scXhi: 640, scYhi: 480 }), fillRectWord(0, 0, 639, 479)]),
    fb640, 0, false, 640, 480,
  );
  assert.equal(
    r.presentFboIfFresh({
      origin: fb640 + 640 * 2,
      width: 640,
      ctrl: 0x13056,
      hVideo: (108 << 16) | 748,
      vVideo: (35 << 16) | 509,
      xScale: 0x400,
      yScale: 0x0200_0800,
    }),
    true,
    '640x480 interlaced yStep=2048 target must present',
  );
  assert.equal(uv.u_uvOffset[1], 1 / 480, 'yStep=2048 center adjustment (-0.5) cancels +0.5*2 shift');
  r.close();
});

test('WebGL2 renderer presents blank VI directly on GPU and proves exact hardware opacity on host-invalidated targets', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // 1) Blank VI frames (TYPE_BLANK, empty hVideo, zero xScale) clear canvas on GPU and return true;
  //    RGBA8888 (kind=3) still falls back to SW scanout (false).
  mock.clearOps();
  assert.equal(
    r.presentFboIfFresh({ origin: 0x100000, width: 320, ctrl: 0, hVideo: (108 << 16) | 748, vVideo: (37 << 16) | 511, xScale: 0x200, yScale: 0x400 }),
    true,
    'TYPE_BLANK VI must present black on GPU',
  );
  assert.equal(
    r.presentFboIfFresh({ origin: 0x100000, width: 320, ctrl: 0x13016, hVideo: 0, vVideo: (37 << 16) | 511, xScale: 0x200, yScale: 0x400 }),
    true,
    'osViBlack (hVideo=0) must present black on GPU',
  );
  assert.equal(
    r.presentFboIfFresh({ origin: 0x100000, width: 320, ctrl: 3, hVideo: (108 << 16) | 748, vVideo: (37 << 16) | 511, xScale: 0x200, yScale: 0x400 }),
    false,
    'RGBA8888 (kind=3) must still fall back to SW scanout',
  );

  // 2) COPY-mode TexRect with alpha_compare_en=1 recovers host-invalidated target IFF active TMEM alpha bits are all 1.
  const fb = 0x100000;
  const vi = { origin: fb + 320 * 2, width: 320, ctrl: 0x13016, hVideo: (108 << 16) | 748, vVideo: (37 << 16) | 511, xScale: 0x200, yScale: 0x400 };
  const setTileRgba16 = (tile: number, line: number): bigint =>
    (BigInt(((0x35 << 24) | (2 << 19) | ((line & 0x1ff) << 9)) >>> 0) << 32n) | BigInt(((tile & 7) << 24) >>> 0);
  const copyTexRect = (y0: number, y1: number): bigint[] => [
    (BigInt(((0x24 << 24) | ((319 * 4) << 12) | (y1 * 4)) >>> 0) << 32n) | BigInt((y0 * 4) >>> 0),
    (4n << 26n) | (1n << 10n),
  ];
  const makePatchAll = (val: number, count: number): bigint[] => {
    const dataWords = (count + 3) >>> 2;
    const w64 = BigInt(val) | (BigInt(val) << 16n) | (BigInt(val) << 32n) | (BigInt(val) << 48n);
    const out: bigint[] = [(1n << 62n) | BigInt(count), 0n];
    for (let k = 0; k < dataWords; k++) out.push(w64);
    return out;
  };
  const omCopyAlphaCmp = (BigInt(((0x2f << 24) | (2 << 20)) >>> 0) << 32n) | 0x0f0a_7009n;

  r.executeBatch(makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801 }), fillRectWord(0, 0, 319, 239)]), fb, 0, false, 320, 240);
  r.invalidateSurface(fb, 0, false);

  // Transparent TMEM (bit 0 == 0) MUST stay rejected
  const wordsTransp: bigint[] = [
    ...pktInitState({ cycleMode: 2, includeTmem: true }),
    omCopyAlphaCmp,
    setTileRgba16(0, 80), // 320 RGBA16 px = 640 bytes = 80 qwords/row
    ...makePatchAll(0xf800, 1920), // alpha bit = 0!
  ];
  for (let y = 0; y < 240; y += 6) wordsTransp.push(...copyTexRect(y, y + 5));
  r.executeBatch(makePacket(wordsTransp), fb, 0, false, 320, 240);
  assert.equal(r.presentFboIfFresh(vi), false, 'COPY TexRect with alpha=0 texels must remain rejected');

  // Opaque TMEM (bit 0 == 1) MUST recover and present
  const wordsOpaque: bigint[] = [
    ...pktInitState({ cycleMode: 2, includeTmem: true }),
    omCopyAlphaCmp,
    setTileRgba16(0, 80),
    ...makePatchAll(0xf801, 1920), // alpha bit = 1 on all 1920 texels!
  ];
  for (let y = 0; y < 240; y += 6) wordsOpaque.push(...copyTexRect(y, y + 5));
  r.executeBatch(makePacket(wordsOpaque), fb, 0, false, 320, 240);
  assert.equal(r.presentFboIfFresh(vi), true, 'COPY TexRect with all-1 TMEM alpha must recover host-invalidated target');
  r.close();
});

test('WebGL2 renderer handles >1024 distinct 2-cycle tile sets without hash-table hang and preserves FILL in 1-cycle shader', () => {
  const mock = makeMockCanvas();
  const gl = mock.canvas.getContext('webgl2') as unknown as Record<string, unknown>;
  const shaderSources = new Map<object, string>();
  const programShaders = new Map<object, string[]>();
  const usedProgramSources: string[] = [];
  const origShaderSource = gl.shaderSource as (s: object, src: string) => void;
  const origAttachShader = gl.attachShader as (p: object, s: object) => void;
  const origUseProgram = gl.useProgram as (p: object | null) => void;
  gl.shaderSource = (s: object, src: string) => {
    shaderSources.set(s, src);
    origShaderSource(s, src);
  };
  gl.attachShader = (p: object, s: object) => {
    const arr = programShaders.get(p) ?? [];
    arr.push(shaderSources.get(s) ?? '');
    programShaders.set(p, arr);
    origAttachShader(p, s);
  };
  gl.useProgram = (p: object | null) => {
    if (p) usedProgramSources.push((programShaders.get(p) ?? []).join('\n'));
    origUseProgram(p);
  };

  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;

  // 1) Small FILL rect next to an opaque 1-cycle textured triangle shares the 1-cycle tier;
  // its bound shader MUST include the FILL-mode color branch.
  const setTile = (tile: number, tmem: number): bigint =>
    (BigInt(((0x35 << 24) | (2 << 19) | (4 << 9) | (tmem & 0x1ff)) >>> 0) << 32n) |
    BigInt(((tile & 7) << 24) >>> 0);
  const om1c = (BigInt((0x2f << 24) >>> 0) << 32n) | 0x0f0a_4000n;
  const omFill = (BigInt(((0x2f << 24) | (3 << 20)) >>> 0) << 32n) | 0n;
  const texTri = (x0: number, x1: number, y0: number, y1: number): bigint[] => {
    const base = nonShadedTriangleWords(x0, x1, y0, y1);
    // Set opcode to textured triangle (0x0a) and append 8 texture-attribute words (total 12 words).
    const w0 = (base[0] & 0x00ff_ffff_ffff_ffffn) | (0x0an << 56n);
    return [w0, base[1], base[2], base[3], 0n, 0n, 0n, 0n, 0n, 0n, 0n, 0n];
  };
  usedProgramSources.length = 0;
  r.executeBatch(
    makePacket([
      ...pktInitState({ cycleMode: 3, fill: 0xf801f801 }),
      omFill,
      fillRectWord(4, 4, 20, 20),
      om1c,
      setTile(0, 0),
      ...texTri(30, 60, 10, 40),
    ]),
    0x100000, 0, false, 320, 240,
  );
  r.flush!();
  assert.ok(usedProgramSources.length > 0, 'expected at least one program use');
  assert.ok(
    usedProgramSources.some((src) => src.includes('p14Fill')),
    '1-cycle shader promoted with small FillRect must retain the FILL-mode color branch',
  );

  // 2) 1,030 distinct 2-cycle tile sets must complete cleanly (TILE_MULTI_SIZE=2048 prevents probe hang).
  const om2c = (BigInt(((0x2f << 24) | (1 << 20)) >>> 0) << 32n) | 0x0f0a_4000n;
  const words: bigint[] = [...pktInitState({ cycleMode: 1 }), om2c];
  for (let i = 0; i < 1030; i++) {
    words.push(setTile(0, i & 0x1ff));
    words.push(setTile(1, (i >>> 1) & 0x1ff));
    words.push(...texTri(10, 30, 10, 20));
  }
  r.executeBatch(makePacket(words), 0x100000, 0, false, 320, 240);
  r.flush!();

  // 3) Host-invalidated 512x447 interlaced target tiled across [0..511) (1px right-edge scissor
  // inset) must recover and present on both even and odd interlaced fields.
  const fbHi = 0x790000;
  const setInterlacedScissor = (w: number, h: number, odd: 0 | 1): bigint =>
    (BigInt((0x2d << 24) >>> 0) << 32n) |
    BigInt(((1 << 25) | (odd << 24) | (((w * 4) & 0xfff) << 12) | ((h * 4) & 0xfff)) >>> 0);
  r.executeBatch(
    makePacket([...pktInitState({ cycleMode: 3, fill: 0xf801f801, scXhi: 512, scYhi: 447 }), fillRectWord(0, 0, 511, 446)]),
    fbHi, 0, false, 512, 447,
  );
  r.invalidateSurface(fbHi, 0, false);
  for (const odd of [0, 1] as const) {
    const tileWords: bigint[] = [
      ...pktInitState({ cycleMode: 3, fill: 0x07c107c1, scXhi: 511, scYhi: 447 }),
      setInterlacedScissor(511, 447, odd),
    ];
    for (let y = 0; y < 447; y += 32) {
      for (let x = 0; x < 511; x += 64) {
        tileWords.push(fillRectWord(x, y, Math.min(510, x + 63), Math.min(446, y + 31)));
      }
    }
    r.executeBatch(makePacket(tileWords), fbHi, 0, false, 512, 447);
    const viField = {
      origin: fbHi + (odd === 0 ? 2 : 1) * 512 * 2,
      width: 1024,
      ctrl: 0x3246,
      hVideo: (108 << 16) | 748,
      vVideo: (37 << 16) | (37 + 221 * 2),
      xScale: 0x333,
      yScale: 0x400,
    };
    assert.equal(r.presentFboIfFresh(viField), true, `tiled 0..511 interlaced field odd=${odd} must recover and present`);
  }
  r.close();
});

test('WebGL2 groups equivalent Z modes, preserves decal comparison and discards only dead depth', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 })!;
  const tri = nonShadedTriangleWords(2, 18, 0, 12);
  const c = 0x300000, z = 0x200000;
  const setMode = (mode: number) => (0x2fn << 56n) | 0x30n | (BigInt(mode) << 10n);
  const batch = makePacket([...pktInitState({ zCmp: true, zUpd: true }), ...tri,
    setMode(1), ...tri, setMode(2), ...tri, setMode(3), ...tri]);
  const clear = (x1: number) => makePacket([
    ...pktInitState({ cycleMode: 3, maskImage: z }), fillRectWord(0, 0, x1, 239),
  ]);
  mock.clearOps();
  r.executeBatch(batch, c, z, true, 320, 240);
  r.flush!();
  assert.deepEqual(mock.ops.filter(o => o.op === 'drawElements').map(o => o.args[1]), [18, 6]);
  assert.deepEqual(mock.ops.filter(o => o.op === 'depthFunc').map(o => o.args[0]), [0x0201, 0x0203]);
  assert.equal(mock.primUploads[0].data.length, 4 * 60);
  for (let i = 0; i < 4; i++) {
    assert.equal((mock.primUploads[0].data[i * 60 + 49] >>> 10) & 3, i);
  }
  const discards = () => mock.ops.filter(o => o.op === 'invalidateFramebuffer');
  r.executeBatch(clear(159), z, 0, false, 320, 240);
  assert.equal(discards().length, 0, 'a partial viewport clear needs the other half');
  r.executeBatch(batch, c, z, true, 320, 240);
  r.presentFboIfFresh({ origin: c, width: 320, ctrl: 2, hVideo: 320, vVideo: 480, xScale: 1024, yScale: 1024 });
  assert.equal(discards().length, 0, 'depth survives presentation');
  r.executeBatch(batch, c, z, true, 320, 240);
  r.executeBatch(clear(319), z, 0, false, 320, 240);
  assert.deepEqual(discards().map(o => o.args), [[0x8d40, 0x8d00]]);
  assert.equal(mock.ops.at(-1)?.op, 'invalidateFramebuffer', 'discard follows outstanding draws');
  r.executeBatch(batch, c, z, true, 320, 240);
  r.invalidateAll();
  assert.equal(discards().length, 2);
  r.close();
});

test('WebGL2 bypasses depth writes on HUD draws and restores compare-only and update modes', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 })!;
  const tri = nonShadedTriangleWords(2, 18, 0, 12);
  const mode = 0x2fn << 56n;
  mock.clearOps();
  r.executeBatch(makePacket([
    ...pktInitState({ zCmp: true, zUpd: true }), ...tri,
    mode, ...tri, mode | 0x30n, ...tri,
    mode | 0x10n, ...tri, mode, ...tri, mode | 0x30n, ...tri,
  ]), 0x300000, 0x200000, true, 320, 240);
  r.flush!();
  assert.deepEqual(mock.ops.filter(o => o.op === 'depthMask').map(o => o.args[0]), [false, true]);
  assert.equal(mock.ops.filter(o => o.op === 'drawElements').length, 6);
  r.close();
});

test('WebGL2 packed vertices preserve fractional Y at both depth planes and primitive row 1023', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 0 })!;
  const words = pktInitState({ zCmp: true, zUpd: true });
  const tri = nonShadedTriangleWords(5, 18, 10, 20);
  for (let i = 0; i < 1023; i++) words.push(...tri);
  // Z runs from -1/8 to 19/8 across ten rows. Decal tolerance saturates
  // at 4096/262144, so the near and far intersections both have fractional Y.
  tri[0] |= 1n << 56n;
  words.push((0x2fn << 56n) | 0xc30n, ...tri, 0xf000000000000000n, 0x2000000020000000n);
  r.executeBatch(makePacket(words), 0x300000, 0x200000, true, 320, 240);
  r.flush!();
  assert.equal(mock.vertUploads.length, 1);
  const v = mock.vertUploads[0].data;
  const gaps = new Set<number>();
  for (let i = 1023 * 12; i < v.length; i += 3) {
    const code = v[i + 2] < -1.5 ? -v[i + 2] - 2 : v[i + 1];
    assert.equal(code & 1023, 1023);
    if (v[i + 2] < -1.5) {
      const gap = code >>> 10;
      gaps.add(gap);
      assert.equal(v[i + 1], gap === 0 ? 10.5625 : 14.5 - 4 / 262144);
    }
  }
  assert.deepEqual(gaps, new Set([0, 4097]));
  r.close();
});

test('WebGL2 repeated software fallback uploads select unit 3 after a draw', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const rgba = new Uint8Array(16);
  r.executeBatch(makePacket([...pktInitState({}), ...nonShadedTriangleWords(4, 18, 0, 12)]),
    0x300000, 0, false, 320, 240);
  r.presentRgba(rgba, 2, 2);
  mock.clearOps();
  r.executeBatch(makePacket([...pktInitState({}), ...nonShadedTriangleWords(5, 16, 2, 14)]),
    0x300000, 0, false, 320, 240);
  r.presentRgba(rgba, 2, 2);
  assert.deepEqual(mock.ops.filter(o => o.op === 'texSubImage2D').at(-1)?.args, [0x84c3, 0, 2, 2]);
  r.close();
});

test('WebGL2 replay compares full geometry, vertex offsets and clipping before reusing a run', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  const zTri = nonShadedTriangleWords(16, 72, 5, 22);
  zTri[0] |= 1n << 56n;
  const draw = (first: bigint[], z: bigint, scXhi: number, hasZ: boolean) => {
    mock.clearOps();
    r.executeBatch(makePacket([
      ...pktInitState({ zCmp: true, zUpd: true, scXhi }), ...first,
      ...zTri, z << 32n, 0n,
    ]), 0x300000, 0x200000, hasZ, 320, 240);
    r.flush!();
    return mock.vertUploads[0].data;
  };
  const original = nonShadedTriangleWords(8, 32, 4, 20);
  const control = draw(original, 0x10000000n, 320, true);
  assert.deepEqual(draw(original, 0x10000000n, 320, true), control);
  const changedZ = draw(original, 0x20000000n, 320, true);
  assert.equal(changedZ[14], -0.5);
  assert.equal(control[14], -0.75);
  const noDepth = draw(original, 0x20000000n, 320, false);
  assert.equal(noDepth[14], 0);
  const clipped = draw(original, 0x20000000n, 40, false);
  assert.equal(clipped[15], 40);
  // Same first command word, but the first triangle is now fully clipped.
  // The second must move to vertex zero, retaining primitive row one.
  const shifted = draw(nonShadedTriangleWords(80, 96, 4, 20), 0x20000000n, 40, false);
  assert.deepEqual(shifted, clipped.slice(12));
  r.invalidateAll();
  assert.deepEqual(draw(original, 0x10000000n, 320, true), control);
  r.close();
});

test('WebGL2 TMEM chunk interning and multi-tile compare detect exact single-bit diffs at every byte position and NaN bit patterns', () => {
  const mock = makeMockCanvas();
  const r = createWebGl2RdpRenderer(mock.canvas, { qualityTier: 1 })!;
  mock.clearOps();

  const makePatch = (tile: number, start: number, vals: number[]): bigint[] => {
    const dataWords = (vals.length + 3) >>> 2;
    const hdr = (1n << 62n) | (BigInt(tile & 7) << 56n) | (BigInt(start) << 16n) | BigInt(vals.length);
    const sz = (BigInt(tile) << 40n) | BigInt((vals.length << 2) & 0xfff);
    const out: bigint[] = [hdr, sz];
    for (let w = 0; w < dataWords; w++) {
      let v = 0n;
      for (let k = 0; k < 4; k++) {
        const idx = w * 4 + k;
        if (idx < vals.length) v |= BigInt(vals[idx] & 0xffff) << BigInt(k * 16);
      }
      out.push(v);
    }
    return out;
  };
  const setTile = (tile: number, line: number, tmem: number, maskS = 4, maskT = 4): bigint => {
    const hi = (0x35 << 24) | (2 << 19) | ((line & 0x1ff) << 9) | (tmem & 0x1ff);
    const lo = ((tile & 7) << 24) | ((maskT & 15) << 14) | ((maskS & 15) << 4);
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };
  const setTileSize = (tile: number, slo: number, tlo: number, shi: number, thi: number): bigint => {
    const hi = (0x32 << 24) | ((slo & 0xfff) << 12) | (tlo & 0xfff);
    const lo = ((tile & 7) << 24) | ((shi & 0xfff) << 12) | (thi & 0xfff);
    return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
  };

  // 1) Exact bit-level mismatch across EVERY byte position (0..127) of a 128-byte chunk,
  //    including NaN-like IEEE-754 float64 patterns (`0x7ff80000` / `0xffffffff`) and last word `w0+31`.
  const combTex1c = 1n << 37n; // 1-cycle TEXEL0 on tile 0
  // Base 64-u16 (128-byte) chunk filled with IEEE-754 quiet-NaN bit patterns (`0x7ff80000` / `0xffffffff` pairs)
  const baseChunk = new Array<number>(64);
  for (let i = 0; i < 64; i += 4) {
    baseChunk[i] = 0x0000;
    baseChunk[i + 1] = 0x7ff8; // 0x7ff80000
    baseChunk[i + 2] = 0xffff;
    baseChunk[i + 3] = 0xffff; // 0xffffffff
  }

  const words: bigint[] = [
    ...pktInitState({ cycleMode: 0, combine: combTex1c, includeTmem: true }),
    setTile(0, 2, 0, 3, 3), // 16-byte stride x 8 rows = exact 128-byte chunk 0
    setTileSize(0, 0, 0, 7 << 2, 7 << 2),
    ...makePatch(7, 0, baseChunk),
    ...nonShadedTriangleWords(10, 30, 10, 30),
  ];

  // Toggle 1 bit in EVERY single byte 0..127 (including byte 126 & 127 = last word w0+31 and NaN payloads).
  for (let bytePos = 0; bytePos < 128; bytePos++) {
    const mutated = [...baseChunk];
    const u16Idx = bytePos >>> 1;
    const bit = (bytePos & 1) === 0 ? 0x0001 : 0x0100;
    mutated[u16Idx] ^= bit;
    words.push(...makePatch(7, 0, mutated), ...nonShadedTriangleWords(10, 30, 10, 30));
  }
  // Reload exact baseChunk (including quiet-NaN bit patterns): MUST reuse TMEM row 0!
  words.push(...makePatch(7, 0, baseChunk), ...nonShadedTriangleWords(10, 30, 10, 30));
  // Reload exact last-word mutation (byte 127): MUST reuse row 128 (NOT allocate row 129)!
  const lastByteMut = [...baseChunk];
  lastByteMut[63] ^= 0x0100;
  words.push(...makePatch(7, 0, lastByteMut), ...nonShadedTriangleWords(10, 30, 10, 30));

  r.executeBatch(makePacket(words), 0x300000, 0, false, 320, 240);
  r.flush!();

  assert.equal(mock.primUploads.length, 1);
  assert.equal(mock.tmemUploads.length, 1);
  // 1 base chunk + 128 unique single-byte mutations = 129 distinct TMEM rows (zero false collisions!).
  assert.equal(mock.tmemUploads[0].h, 129, 'every single byte offset 0..127 (including NaN payloads & w0+31) must produce a distinct TMEM row');
  const p = mock.primUploads[0].data;
  const tmemRowOf = (i: number) => (p[i * 60 + 9] >>> 16) & 0x3ff;
  const seenRows = new Set<number>();
  for (let i = 0; i < 129; i++) {
    seenRows.add(tmemRowOf(i));
  }
  assert.equal(seenRows.size, 129, 'all 129 chunk variants must map to 129 distinct TMEM rows');
  assert.equal(tmemRowOf(129), tmemRowOf(0), 'reloaded identical NaN-pattern chunk must reuse row 0');
  assert.equal(tmemRowOf(130), tmemRowOf(128), 'reloaded last-word (w0+31) mutation must reuse row 128');

  // 2) Exercise large multi-chunk PKT_TMEM_PATCH (c1 - c0 >= 3) + uninterned atlas chunk fallback (`tmemSingleChunkEqual`)
  //    when switching from tile 0 (chunk 0) to tile 1 (chunks 1..4) on the same resident row.
  mock.clearOps();
  const largeBase = Array.from({ length: 320 }, (_, i) => (0x3000 + i) & 0xffff); // 5 chunks (0..4)
  const largeDiffTail = [...largeBase];
  largeDiffTail[319] ^= 0x8000; // Last byte of chunk 4 only (chunks 0..3 unchanged!)
  const tile1Tri = (): bigint[] => {
    const t = nonShadedTriangleWords(10, 30, 10, 30);
    t[0] |= 1n << 48n; // tile 1
    return t;
  };
  const largeWords: bigint[] = [
    ...pktInitState({ cycleMode: 0, combine: combTex1c, includeTmem: true }),
    setTile(0, 2, 0, 3, 3), // chunk 0
    setTileSize(0, 0, 0, 7 << 2, 7 << 2),
    setTile(1, 4, 16, 4, 4), // starts at TMEM 128B (chunk 1), spans chunks 1..4
    setTileSize(1, 0, 0, 15 << 2, 15 << 2),
    ...makePatch(7, 0, largeBase),
    // Draw 0 (tile 0): interns chunk 0 only, leaves chunks 1..4 uninterned in atlas row
    ...nonShadedTriangleWords(10, 30, 10, 30),
    // Draw 1 (tile 1, unchanged TMEM): promotes via exact Int32 `tmemSingleChunkEqual` -> MUST reuse Draw 0's row!
    ...tile1Tri(),
    // Draw 2 (tile 1 after large multi-chunk patch where ONLY chunk 4's last u16 changed): MUST allocate new row!
    ...makePatch(7, 0, largeDiffTail),
    ...tile1Tri(),
    // Draw 3 (tile 0 after reverting largeBase): chunk 0 never changed, so `applyLargeTmemPatch`
    // keeps chunk 0 valid on Draw 2's row (zero hash lookup / zero re-interning of unchanged chunk 0)!
    ...makePatch(7, 0, largeBase),
    ...nonShadedTriangleWords(10, 30, 10, 30),
    // Draw 4 (tile 1 on reverted largeBase): chunk 4 changed, so MUST NOT reuse Draw 2's row!
    ...tile1Tri(),
    // Draw 5 (tile 1 after re-applying largeDiffTail): MUST reuse Draw 2's row!
    ...makePatch(7, 0, largeDiffTail),
    ...tile1Tri(),
  ];
  r.executeBatch(makePacket(largeWords), 0x300000, 0, false, 320, 240);
  r.flush!();
  const pLarge = mock.primUploads[0].data;
  const lr = (i: number) => (pLarge[i * 60 + 9] >>> 16) & 0x3ff;
  assert.equal(lr(1), lr(0), 'switching to uninterned chunks 1..4 on unchanged TMEM must promote and reuse row 0');
  assert.notEqual(lr(2), lr(0), 'tail-chunk diff in large multi-chunk patch must not reuse row with original chunk 4');
  assert.equal(lr(3), lr(2), 'unchanged chunk 0 inside large multi-chunk patch stays valid on current row');
  assert.notEqual(lr(4), lr(2), 'reverted chunk 4 on tile 1 must not collide with tail-diff row');
  assert.equal(lr(5), lr(2), 're-applying tail-chunk diff on tile 1 must reuse row from Draw 2');

  // 3) Multi-tile dedup exactness (both 2-cycle T0+T1 and 8-tile LOD `0xff`):
  //    every tile 0..7 mutation in tile raw words (Set_Tile / Set_Tile_Size) must produce a distinct tile row,
  //    and reverting must reuse the original tile row.
  mock.clearOps();
  const comb2cT0T1 = (1n << 52n) | (2n << 47n) | (0n << 37n); // 2-cycle sampling TEXEL0 + TEXEL1
  const om2c = BigInt(((0x2f << 24) | (1 << 20)) >>> 0) << 32n;
  const om2cLod = BigInt(((0x2f << 24) | (1 << 20) | (1 << 16)) >>> 0) << 32n;
  const mtWords: bigint[] = [
    ...pktInitState({ cycleMode: 1, combine: comb2cT0T1, includeTmem: true }),
    om2c,
  ];
  for (let t = 0; t < 8; t++) {
    mtWords.push(setTile(t, 4 + t, t * 8, 4, 4), setTileSize(t, 0, 0, (15 + t) << 2, (15 + t) << 2));
  }
  // 2-cycle T0+T1: baseline, mutate T1 Set_Tile, mutate T1 Set_Tile_Size, revert both -> must reuse baseline!
  mtWords.push(
    ...nonShadedTriangleWords(10, 30, 10, 30),
    setTile(1, 12, 8, 4, 4),
    ...nonShadedTriangleWords(10, 30, 10, 30),
    setTileSize(1, 0, 0, 20 << 2, 16 << 2),
    ...nonShadedTriangleWords(10, 30, 10, 30),
    setTile(1, 5, 8, 4, 4),
    setTileSize(1, 0, 0, 16 << 2, 16 << 2),
    ...nonShadedTriangleWords(10, 30, 10, 30),
  );
  // 8-tile LOD (`0xff`): baseline, mutate tile 7 (last tile word), revert tile 7 -> must reuse LOD baseline!
  mtWords.push(
    om2cLod,
    ...nonShadedTriangleWords(10, 30, 10, 30),
    setTileSize(7, 0, 0, 31 << 2, 22 << 2),
    ...nonShadedTriangleWords(10, 30, 10, 30),
    setTileSize(7, 0, 0, 22 << 2, 22 << 2),
    ...nonShadedTriangleWords(10, 30, 10, 30),
  );
  r.executeBatch(makePacket(mtWords), 0x300000, 0, false, 320, 240);
  r.flush!();
  const pMt = mock.primUploads[0].data;
  const mtTileRow = (i: number) => pMt[i * 60 + 10];
  assert.notEqual(mtTileRow(1), mtTileRow(0), '2-cycle T1 Set_Tile change must allocate a distinct multi-tile row');
  assert.notEqual(mtTileRow(2), mtTileRow(1), '2-cycle T1 Set_Tile_Size change must allocate a distinct multi-tile row');
  assert.equal(mtTileRow(3), mtTileRow(0), 'reverting 2-cycle T0+T1 descriptors must reuse original multi-tile row');
  assert.notEqual(mtTileRow(5), mtTileRow(4), '8-tile LOD tile-7 mutation must allocate a distinct full-set row');
  assert.equal(mtTileRow(6), mtTileRow(4), 'reverting 8-tile LOD tile-7 descriptor must reuse original full-set row');

  // 4) Regression (P1-2): 2-cycle TEXEL1-only draws require `(t0 + 1) & 7`, NOT `t0`.
  //    Verify both ordering directions and tile 7 wrapping to tile 0 never poison `singleTileRow`.
  mock.clearOps();
  // Pure 1-cycle TEXEL0 (no LOD_FRACTION: ac1=7, aa1=7, ab1=7, ad1=7, b1=15, c1=31, d1=7, a1=1).
  const comb1cT0 =
    (BigInt((((15 << 20) | (31 << 15) | (7 << 12) | (7 << 9) | (1 << 5) | 31) >>> 0)) << 32n) |
    BigInt((((15 << 28) | (15 << 24) | (7 << 21) | (7 << 18) | (7 << 15) | (7 << 12) | (7 << 9) | (7 << 6) | (7 << 3) | 7) >>> 0));
  // Pure 2-cycle TEXEL1-only (cycle 0 samples TEXEL1 in d0=2/ad0=2; cycle 1 passes COMBINED, ac0=ac1=7 so no LOD).
  const comb2cTexel1Only =
    (BigInt((((15 << 20) | (31 << 15) | (7 << 12) | (7 << 9) | (15 << 5) | 31) >>> 0)) << 32n) |
    BigInt((((15 << 28) | (15 << 24) | (7 << 21) | (7 << 18) | (2 << 15) | (7 << 12) | (2 << 9) | (0 << 6) | (7 << 3) | 0) >>> 0));
  const om1c = BigInt(((0x2f << 24) | (0 << 20)) >>> 0) << 32n;
  const setComb = (c: bigint): bigint => ((0x3cn << 56n) | (c & 0x00ff_ffff_ffff_ffffn));
  const triTile = (tile: number): bigint[] => {
    const w = nonShadedTriangleWords(10, 30, 10, 30);
    w[0] = (w[0] & ~(7n << 48n)) | (BigInt(tile & 7) << 48n);
    return w;
  };
  const texel1Words: bigint[] = [
    ...pktInitState({ cycleMode: 0, combine: comb1cT0, includeTmem: true }),
    setTile(0, 4, 0, 4, 4),
    setTileSize(0, 0, 0, 15 << 2, 15 << 2),
    setTile(1, 8, 16, 4, 4),
    setTileSize(1, 0, 0, 31 << 2, 31 << 2),
    setTile(7, 12, 32, 4, 4),
    setTileSize(7, 0, 0, 23 << 2, 23 << 2),
    // Sequence A: 1-cycle tile 1 -> 2-cycle TEXEL1 base 0 (needs tile 1) -> 1-cycle tile 0 (needs tile 0!)
    om1c,
    setComb(comb1cT0),
    ...triTile(1),
    om2c,
    setComb(comb2cTexel1Only),
    ...triTile(0),
    om1c,
    setComb(comb1cT0),
    ...triTile(0),
    // Sequence B (tile 7 wrapping to 0): 2-cycle TEXEL1 base 7 (needs tile 0) -> 1-cycle tile 7 (needs tile 7!)
    om2c,
    setComb(comb2cTexel1Only),
    ...triTile(7),
    om1c,
    setComb(comb1cT0),
    ...triTile(7),
  ];
  r.executeBatch(makePacket(texel1Words), 0x300000, 0, false, 320, 240);
  r.flush!();
  const pT1 = mock.primUploads[0].data;
  const t1Row = (i: number) => pT1[i * 60 + 10];
  assert.equal(t1Row(1), t1Row(0), '2-cycle TEXEL1 base 0 must reuse tile 1 row');
  assert.notEqual(t1Row(2), t1Row(0), '1-cycle tile 0 after 2-cycle TEXEL1 base 0 must NOT reuse tile 1 row');
  assert.equal(t1Row(3), t1Row(2), '2-cycle TEXEL1 base 7 wraps to tile 0 and must reuse tile 0 row');
  assert.notEqual(t1Row(4), t1Row(2), '1-cycle tile 7 after 2-cycle TEXEL1 base 7 must NOT reuse tile 0 row');
  r.close();
});
