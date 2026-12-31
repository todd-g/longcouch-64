import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { build } from 'esbuild';
import { chromium, webkit } from 'playwright';
import { cartridgeImage } from '../sunset/cartridge.mjs';
import { controllerLayout, gate, playerPad } from '../demo/controls.mjs';
import { padInputToN64Word } from '@longcouch/n64';

// Verify the final N64 word, including Y inversion and the right stick's C buttons.
const buttonMasks = [0x8000, 0x4000, 0, 0, 0x20, 0x10, 0x2000, 0, 0, 0x1000, 0, 0, 0x800, 0x400, 0x200, 0x100, 0];
buttonMasks.forEach((mask, index) => {
  const pad = { axes: [], buttons: buttonMasks.map((_, i) => ({ pressed: i === index })) };
  assert.equal(padInputToN64Word(playerPad(pad, () => false)), mask * 65536, 'button ' + index);
});
for (const [axis, direction, key, expected] of [
  [0, -1, 'ArrowLeft', 0xb000], [0, 1, 'ArrowRight', 0x5000],
  [1, -1, 'ArrowUp', 0x50], [1, 1, 'ArrowDown', 0xb0],
  [2, -1, 'KeyJ', 0x20000], [2, 1, 'KeyL', 0x10000],
  [3, -1, 'KeyI', 0x80000], [3, 1, 'KeyK', 0x40000],
]) {
  const pad = { axes: [0, 0, 0, 0], buttons: [] };
  pad.axes[axis] = direction;
  assert.equal(padInputToN64Word(playerPad(pad, () => false)), expected, key);
  assert.equal(padInputToN64Word(playerPad(undefined, k => k === key)), expected, key);
}

// Pressing halfway, dragging outside, and returning to center override a connected stick.
const pointerWord = (x, y) => padInputToN64Word(playerPad(
  { axes: [1, 1], buttons: [] }, () => false, '', gate(x, y),
));
assert.equal(pointerWord(0, 0), 0);
assert.equal(pointerWord(.5, -.25), 0x2814);
assert.equal(pointerWord(-3, 0), 0xb000);
assert.equal(pointerWord(2, -2), 0x3939);
assert.deepEqual(gate(3, 1), { lx: 80, ly: 27 });

const raw = {
  id: '8BitDo 64 BT (Vendor: 2dc8 Product: 3019)', mapping: '', connected: true,
  axes: [0, 0, 0, 0, 0, 0, 0, 0, 0, 3.29], buttons: [],
};
assert.equal(controllerLayout(raw), '8bitdo64');
assert.equal(controllerLayout({ ...raw, id: '2DC8-3019-Controller' }), '8bitdo64');
assert.equal(controllerLayout({ ...raw, mapping: 'standard' }), 'standard');
assert.equal(controllerLayout({ ...raw, id: '2dc8-3018-other' }), '');
const rawWord = (buttons = [], axes = {}) => padInputToN64Word(playerPad({
  ...raw, buttons: Array.from({ length: 13 }, (_, i) => ({ pressed: buttons.includes(i) })),
  axes: { ...raw.axes, ...axes },
}, () => false));
assert.equal(rawWord(), 0);
assert.equal(rawWord([], { 9: 0 }), 0);
assert.equal(rawWord([], { 9: undefined }), 0);
assert.equal(rawWord([10, 12]), 0);
for (const [button, mask] of [[0, 0x8000], [1, 0x4000], [6, 0x20], [7, 0x10], [11, 0x1000]]) {
  assert.equal(rawWord([button]), mask * 65536);
}
for (const z of [8, 9]) assert.equal(rawWord([z]), 0x20000000);
assert.equal(rawWord([], { 2: -1, 5: 1 }), 0x60000);
assert.equal(rawWord([], { 2: 1, 5: -1 }), 0x90000);
assert.equal(rawWord([], { 0: -1, 1: -1, 3: 1 }), 0xb050);
for (const [i, mask] of [8, 9, 1, 5, 4, 6, 2, 10].entries()) {
  assert.equal(rawWord([], { 9: -1 + 2 * i / 7 }), mask * 0x1000000, 'hat ' + i);
}

const { outputFiles: glBundleFiles } = await build({
  entryPoints: ['dist/n64.mjs'],
  bundle: true,
  write: false,
  format: 'iife',
  globalName: 'LC64',
  target: 'es2022',
  define: { 'import.meta.url': 'location.href' },
});
const glBundle = glBundleFiles[0].text;

async function runRealWebGl2Tests(browser) {
  const page = await browser.newPage({ viewport: { width: 640, height: 480 } });
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  try {
    await page.setContent('<!doctype html><html><body><canvas id="a" width="320" height="240"></canvas><canvas id="b" width="320" height="240"></canvas></body></html>');
    await page.addScriptTag({ content: glBundle });
    await page.evaluate(() => {
      const makePacket = (words) => {
        const buf = new ArrayBuffer(words.length * 8);
        const view = new DataView(buf);
        for (let i = 0; i < words.length; i++) view.setBigUint64(i * 8, words[i], true);
        return new Uint8Array(buf);
      };
      const pktInit = ({ cycleMode = 0, zCmp = false, zUpd = false, primDepthEn = false, primDepth = 0, combine = 0n, primColor = 0xffffffff, fill = 0xfffcfffc, maskImage = 0, prims = 0, tile0Lo = 0n, tile0Hi = 0n, tile0Sz = 0n } = {}) => {
        const om = (BigInt(cycleMode) << 52n) | (zCmp ? 1n << 4n : 0n) | (zUpd ? 1n << 5n : 0n) | (primDepthEn ? 1n << 2n : 0n);
        const scissor = (BigInt(320 << 2) << 12n) | BigInt(240 << 2);
        const regs = new Array(29).fill(0n);
        regs[0] = om;
        regs[1] = combine;
        regs[2] = scissor;
        regs[3] = BigInt(primColor >>> 0);
        regs[5] = BigInt(fill >>> 0);
        regs[6] = (BigInt(primDepth >>> 0) << 32n) | BigInt(maskImage >>> 0);
        regs[12] = (tile0Hi << 32n) | tile0Lo;
        regs[20] = tile0Sz;
        regs[28] = BigInt(prims >>> 0);
        return [(2n << 62n), ...regs];
      };
      // 1-cycle combiner outputting PRIM color (cycle1 D = 3 -> comb1 bits 6..8 = 3, A=B=C=0; alpha D = 3)
      const COMB_PRIM = (0xfn << 52n) | (0xfn << 37n) | (0x1fn << 32n) | (3n << 6n) | 3n;
      // 1-cycle combiner outputting TEX0 color (cycle1 D = 1 -> comb1 bits 6..8 = 1; alpha D = 7 = 1.0)
      const COMB_TEX0 = (0xfn << 52n) | (0xfn << 37n) | (0x1fn << 32n) | (1n << 6n) | 7n;
      // 1-cycle combiner outputting NOISE (cycle1 A = 7 -> comb0 bits 5..8 = 7, B = 7 = 0, C = 31 = 0? Use A=7,B=15(0),C=31(0)? Wait: (A-B)*C+D -> A=7(NOISE), B=15(0), C=15(0)? No C=14(PRIM_LOD_FRAC) or C=10(PRIM_ALPHA=1.0)!)
      // Use cycle1: a=7 (NOISE), b=15 (0), c=10 (PRIM_ALPHA = 255), d=7 (0) -> comb0[5..8]=7, comb1[24..27]=15, comb0[0..4]=10, comb1[6..8]=7
      const COMB_NOISE = (7n << 37n) | (15n << 24n) | (10n << 32n) | (7n << 6n) | 7n;
      const fillRect = (x0, y0, x1, y1) => {
        const hi = (0x36 << 24) | (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff);
        const lo = (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
        return (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
      };
      const triRect = (x0, y0, x1, y1) => {
        const w0 = (BigInt(((0x08 << 24) | 0x0080_0000 | ((y1 * 4) & 0x3fff)) >>> 0) << 32n) | BigInt(((((y1 * 4) & 0x3fff) << 16) | ((y0 * 4) & 0x3fff)) >>> 0);
        return [w0, BigInt((x1 << 16) >>> 0) << 32n, BigInt((x0 << 16) >>> 0) << 32n, BigInt((x1 << 16) >>> 0) << 32n];
      };
      const texRect = (x0, y0, x1, y1) => {
        const hi = (0x24 << 24) | (((x1 << 2) & 0xfff) << 12) | ((y1 << 2) & 0xfff);
        const lo = (((x0 << 2) & 0xfff) << 12) | ((y0 << 2) & 0xfff);
        const w0 = (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
        const w1 = (0n << 32n) | BigInt(((1 << 10) << 16) | (1 << 10));
        return [w0, w1];
      };
      const vi = { origin: 0x300000, width: 320, ctrl: 2, hVideo: 320, vVideo: 480, xScale: 1024, yScale: 1024 };
      const readPixel = (gl, x, y) => {
        const px = new Uint8Array(4);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        // Canvas Y=0 in GL readPixels is bottom; present shader flips N64 top-down onto canvas.
        gl.readPixels(x, 239 - y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        return Array.from(px);
      };
      const expectColor = (actual, expected, msg) => {
        for (let k = 0; k < 3; k++) {
          if (Math.abs(actual[k] - expected[k]) > 16) {
            throw Error(`${msg}: expected ~${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
          }
        }
      };

      const cA = document.getElementById('a');
      const rA = LC64.createWebGl2RdpRenderer(cA, { qualityTier: 1 });
      if (!rA) throw Error('WebGL2 renderer unavailable');

      // 1. Mixed !hasZ sky + deferred aliased Z-clear + hasZ depth test + !hasZ HUD + color clear
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0x001f001f, maskImage: 0x233f40 }), fillRect(0, 0, 319, 239)]), 0x300000, 0, false, 320, 240);
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0xfffcfffc, maskImage: 0x233f40 }), fillRect(0, 0, 319, 119)]), 0x233f40, 0, false, 320, 240);
      // !hasZ red backdrop
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0xff0000ff }), ...triRect(0, 0, 320, 240)]), 0x300000, 0, false, 320, 240);
      // hasZ near green (primDepth=0x1000) then far blue (primDepth=0x6000) on offset Z-buffer (rows 120..239 alias 0x233f40 rows 0..119!)
      rA.executeBatch(makePacket([
        ...pktInit({ cycleMode: 0, zCmp: true, zUpd: true, primDepthEn: true, primDepth: 0x1000 << 16, combine: COMB_PRIM, primColor: 0x00ff00ff }),
        ...triRect(40, 140, 120, 220),
        (0x2en << 56n) | BigInt((0x6000 << 16) >>> 0), // Set_Prim_Depth far
        (0x3an << 56n) | BigInt(0x0000ffff >>> 0),     // Set_Prim_Color blue
        ...triRect(40, 140, 120, 220),
      ]), 0x300000, 0x233f40 - 120 * 320 * 2, true, 320, 240);
      // !hasZ white HUD drawn over green 3D box (must not be depth-rejected even with depth RBO attached!)
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0xffffffff }), ...triRect(60, 160, 80, 180)]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('presentFboIfFresh failed');
      expectColor(readPixel(rA.gl, 10, 10), [255, 0, 0], 'backdrop');
      expectColor(readPixel(rA.gl, 50, 150), [0, 255, 0], 'depth-tested near green over far blue');
      expectColor(readPixel(rA.gl, 70, 170), [255, 255, 255], 'HUD over 3D');

      // 2. PKT_FB_TO_TMEM (R2T) must flush queued yellow draw before sampling srcTarget FBO
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0xffff00ff }), ...triRect(0, 0, 32, 32)]), 0x300000, 0, false, 320, 240);
      // RGBA16 tile0: fmt=0 (RGBA), size=2 (16b), line=4 (32 bytes = 16 px), tmem=0
      const tile0Hi = BigInt((0x35 << 24) | (2 << 19) | (4 << 9));
      const tile0Sz = BigInt(((15 << 2) << 12) | (15 << 2));
      const r2tHdr = (3n << 62n) | (BigInt(0x300000) << 32n) | BigInt(0x300000);
      const r2tDims = (320n << 48n) | (320n << 32n) | 4n;
      const r2tSize = (16n << 48n) | (16n << 32n);
      rA.executeBatch(makePacket([
        ...pktInit({ cycleMode: 0, combine: COMB_TEX0, tile0Hi, tile0Sz }),
        r2tHdr, tile0Sz, r2tDims, r2tSize, 0n, 0n,
        ...texRect(200, 100, 216, 116),
      ]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('R2T present failed');
      expectColor(readPixel(rA.gl, 208, 108), [255, 255, 0], 'R2T sampled queued yellow');

      // 3. invalidateAll() must discard queued rollback draws without leaking onto restored frame
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0xff0000ff }), ...triRect(0, 0, 320, 240)]), 0x300000, 0, false, 320, 240);
      rA.invalidateAll();
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0x003f003f }), fillRect(0, 0, 319, 239)]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('post-invalidateAll present failed');
      expectColor(readPixel(rA.gl, 10, 10), [0, 0, 255], 'post-invalidateAll must be blue, not leaked red');

      // 4. setQualityTier(0 -> 1) with queued draws must flush & preserve pixels across 2x->1x blit
      rA.setQualityTier(0);
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0x00ff00ff }), ...triRect(0, 0, 320, 240)]), 0x300000, 0, false, 320, 240);
      rA.setQualityTier(1);
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0xff0000ff }), ...triRect(100, 100, 140, 140)]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('post-tier present failed');
      expectColor(readPixel(rA.gl, 20, 20), [0, 255, 0], 'tier 0->1 preserved queued green');
      expectColor(readPixel(rA.gl, 120, 120), [255, 0, 0], 'tier 1 red overlay');

      // 5. Deterministic noise seed (LLP 0004#d5): separate flushes vs coalesced flush must be bit-identical
      const cB = document.getElementById('b');
      const rB = LC64.createWebGl2RdpRenderer(cB, { qualityTier: 1 });
      const n1 = makePacket([...pktInit({ cycleMode: 0, combine: COMB_NOISE, primColor: 0xffffffff, prims: 77 }), ...triRect(0, 0, 160, 240)]);
      const n2 = makePacket([...pktInit({ cycleMode: 0, combine: COMB_NOISE, primColor: 0xffffffff, prims: 78 }), ...triRect(160, 0, 320, 240)]);
      rA.executeBatch(n1, 0x300000, 0, false, 320, 240);
      rA.flush();
      rA.executeBatch(n2, 0x300000, 0, false, 320, 240);
      rA.flush();
      rA.presentFboIfFresh(vi);

      rB.executeBatch(n1, 0x300000, 0, false, 320, 240);
      rB.executeBatch(n2, 0x300000, 0, false, 320, 240);
      rB.flush();
      rB.presentFboIfFresh(vi);

      const bufA = new Uint8Array(320 * 240 * 4);
      const bufB = new Uint8Array(320 * 240 * 4);
      rA.gl.bindFramebuffer(rA.gl.FRAMEBUFFER, null);
      rA.gl.readPixels(0, 0, 320, 240, rA.gl.RGBA, rA.gl.UNSIGNED_BYTE, bufA);
      rB.gl.bindFramebuffer(rB.gl.FRAMEBUFFER, null);
      rB.gl.readPixels(0, 0, 320, 240, rB.gl.RGBA, rB.gl.UNSIGNED_BYTE, bufB);
      let nonZero = 0;
      for (let i = 0; i < bufA.length; i++) {
        if (bufA[i] !== bufB[i]) throw Error(`noise mismatch at byte ${i}: sep=${bufA[i]} coal=${bufB[i]}`);
        if ((i & 3) === 0 && bufA[i] > 0) nonZero++;
      }
      if (nonZero < 1000) throw Error('expected non-trivial noise output, got nonZero=' + nonZero);

      // 6. COLOR_ON_CVG zero-coverage discard: CVG_X_ALPHA=1, ALPHA_CVG_SEL=0, COLOR_ON_CVG=1,
      // BL_M=MEMORY (bit 22 = 1), force_blend=0, prim alpha=0 must discard instead of overwriting green background with red!
      const omColorOnCvg = (1n << 22n) | (1n << 12n) | (1n << 7n); // BL_M=MEMORY | CVG_X_ALPHA | COLOR_ON_CVG
      const initColorOnCvg = pktInit({ cycleMode: 0, combine: COMB_PRIM, primColor: 0xff000000 });
      initColorOnCvg[1] = omColorOnCvg;
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0x07c107c1 }), fillRect(0, 0, 319, 239)]), 0x300000, 0, false, 320, 240);
      rA.executeBatch(makePacket([...initColorOnCvg, ...triRect(80, 80, 160, 160)]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('COLOR_ON_CVG present failed');
      expectColor(readPixel(rA.gl, 120, 120), [0, 255, 0], 'COLOR_ON_CVG zero-coverage alpha=0 must discard');

      // 7. ZMODE_DEC coplanar decal depth bias: equal-depth ZMODE_DEC (bits 11:10 = 3) passes over opaque base!
      const initBaseZ = pktInit({ cycleMode: 0, zCmp: true, zUpd: true, primDepthEn: true, primDepth: 0x3000 << 16, combine: COMB_PRIM, primColor: 0x0000ffff });
      const initDecZ = pktInit({ cycleMode: 0, zCmp: true, zUpd: false, primDepthEn: true, primDepth: 0x3000 << 16, combine: COMB_PRIM, primColor: 0xffff00ff });
      initDecZ[1] |= 3n << 10n; // ZMODE_DEC
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0xfffcfffc, maskImage: 0x280000 }), fillRect(0, 0, 319, 239)]), 0x280000, 0, false, 320, 240);
      rA.executeBatch(makePacket([...initBaseZ, ...triRect(40, 40, 200, 200), ...initDecZ, ...triRect(80, 80, 160, 160)]), 0x300000, 0x280000, true, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('ZMODE_DEC present failed');
      expectColor(readPixel(rA.gl, 120, 120), [255, 255, 0], 'ZMODE_DEC coplanar decal must pass over equal-depth base');

      // 8. FillRect right-scissor clipping and VI linear horizontal stride wrap
      const scRight = (BigInt(0x2d << 24) << 32n) | BigInt(((300 * 4) << 12) | (240 * 4));
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0x00000000 }), fillRect(0, 0, 319, 239)]), 0x300000, 0, false, 320, 240);
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0xf801f801 }), scRight, fillRect(0, 0, 319, 239)]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh(vi)) throw Error('FillRect scissor present failed');
      expectColor(readPixel(rA.gl, 290, 120), [255, 0, 0], 'inside right scissor must be red');
      expectColor(readPixel(rA.gl, 310, 120), [0, 0, 0], 'outside right scissor must remain black');

      // VI linear wrap: fill full 320x240 cyan, then present with hVideo=332 (> width=320), vVideo=476 (238 rows): rightmost pixel wraps to next row (cyan, not black)
      rA.executeBatch(makePacket([...pktInit({ cycleMode: 3, fill: 0x07ff07ff }), fillRect(0, 0, 319, 239)]), 0x300000, 0, false, 320, 240);
      if (!rA.presentFboIfFresh({ origin: 0x300000, width: 320, ctrl: 2, hVideo: 332, vVideo: 476, xScale: 1024, yScale: 1024 })) throw Error('VI wrap present failed');
      expectColor(readPixel(rA.gl, 318, 120), [0, 255, 255], 'VI horizontal stride wrap must not turn black');

      rA.close();
      rB.close();
    });
    assert.deepEqual(errors, []);
  } finally {
    await page.close();
  }
}

async function runStandaloneWebGl2PlayerCheck(browser, fileUrl, cartBuffer) {
  const gpuUrl = fileUrl + '?gpu=1';
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
  page.setDefaultTimeout(10000);
  const errors = [], requests = [];
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', m => { if (m.type() === 'error') console.error(m.text().slice(0, 250)); });
  page.on('request', r => { if (r.url() !== gpuUrl) requests.push(r.url()); });
  try {
    await page.goto(gpuUrl);
    const status = page.locator('#status');
    const rendererBtn = page.locator('#renderer');
    const load = page.getByRole('button', { name: 'LOAD ROM', exact: true });
    await load.waitFor();
    const [picker] = await Promise.all([page.waitForEvent('filechooser'), load.click()]);
    await picker.setFiles({ name: 'gpu-test.z64', mimeType: 'application/octet-stream', buffer: cartBuffer });
    await status.filter({ hasText: /Local ROM · WebGL2 · Frame [1-9]/ }).waitFor();
    assert.equal(await rendererBtn.textContent(), 'WebGL2 2x');
    assert.equal(await rendererBtn.getAttribute('aria-pressed'), 'true');
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);

    const picture = () => page.locator('canvas').evaluate(c => c.toDataURL());
    const start = await picture();
    assert.ok(start.length > 500, 'WebGL2 player canvas should draw non-empty image');
    await page.keyboard.press('Space');
    await page.waitForFunction(before => document.querySelector('canvas').toDataURL() !== before, start);

    // Pause, Resume, Restart cleanly in WebGL2 mode.
    await page.getByText('Pause', { exact: true }).click();
    await status.filter({ hasText: /Local ROM · WebGL2 · Paused/ }).waitFor();
    await page.getByText('Resume', { exact: true }).click();
    await status.filter({ hasText: /Local ROM · WebGL2 · Frame [1-9]/ }).waitFor();
    await page.locator('#reset').click();
    await status.filter({ hasText: /Local ROM · WebGL2 · Frame [1-9]/ }).waitFor();
    assert.equal(await rendererBtn.textContent(), 'WebGL2 2x');

    // Live toggle WebGL2 -> Software -> WebGL2 preserves gameplay without crashing.
    await rendererBtn.click();
    await status.filter({ hasText: /^Local ROM · Frame [1-9]/ }).waitFor();
    assert.equal(await rendererBtn.textContent(), 'Software');
    await rendererBtn.click();
    await status.filter({ hasText: /Local ROM · WebGL2 · Frame [1-9]/ }).waitFor();
    assert.equal(await rendererBtn.textContent(), 'WebGL2 2x');

    // Simulated webglcontextlost falls back cleanly to Software RDP and keeps advancing.
    await page.locator('canvas').evaluate(c => {
      c.dispatchEvent(new Event('webglcontextlost', { cancelable: true }));
    });
    await status.filter({ hasText: /^Local ROM · Frame [1-9]/ }).waitFor();
    assert.equal(await rendererBtn.textContent(), 'Software');
    assert.equal(await page.locator('#error').isVisible(), false);
    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);
  } finally {
    await page.close();
  }
}

async function checkController(page, engine) {
  const codes = ['Space', 'KeyZ', 'Enter', 'ShiftLeft', 'KeyQ', 'KeyE', 'KeyW', 'KeyS',
    'KeyA', 'KeyD', 'KeyI', 'KeyJ', 'KeyK', 'KeyL'];
  const button = code => page.locator(`#pad [data-code="${code}"]`);
  const held = (...codes) => page.waitForFunction(expected => {
    const active = [...document.querySelectorAll('#pad .held')].map(b => b.dataset.code);
    return active.length === expected.length && expected.every(code => active.includes(code));
  }, codes);
  const center = async locator => {
    const { x, y, width, height } = await locator.boundingBox();
    return { x: x + width / 2, y: y + height / 2 };
  };
  const stick = page.locator('#stick');
  const deflected = (x, y) => page.waitForFunction(([x, y]) => {
    const well = document.querySelector('#stick').getBoundingClientRect();
    const cap = document.querySelector('#cap').getBoundingClientRect();
    const dx = cap.left + cap.width / 2 - well.left - well.width / 2;
    const dy = cap.top + cap.height / 2 - well.top - well.height / 2;
    return Math.abs(dx - x * well.width / 4) < 2 && Math.abs(dy - y * well.height / 4) < 2;
  }, [x, y]);
  assert.equal(await page.locator('#pad [data-code]').count(), codes.length);
  for (const width of [1024, 350, 390]) {
    await page.setViewportSize({ width, height: 844 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    assert.ok((await page.locator('#pad').boundingBox()).height <= 220);
    assert.ok(await page.locator('#pad button').evaluateAll(buttons => buttons.every(b => {
      const r = b.getBoundingClientRect();
      const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
      return b.contains(hit) && b.getAttribute('aria-label') && b.querySelector('kbd')?.innerText;
    })), 'visible button centers and key legends at width ' + width);
  }
  for (const code of codes) {
    const { x, y } = await center(button(code));
    await page.mouse.move(x, y);
    await page.mouse.down();
    await held(code);
    await page.mouse.up();
    await held();
    assert.equal(await button(code).evaluate(b => b === document.activeElement), false);
    const key = { Space: 'KeyX', ShiftLeft: 'ShiftRight' }[code] ?? code;
    await page.keyboard.down(key);
    await held(code);
    await page.keyboard.up(key);
    await held();
  }

  await page.evaluate(() => {
    window.testPads = [{ connected: true, mapping: 'standard', axes: [-1, 0, -1, 1],
      buttons: Array.from({ length: 16 }, (_, i) => ({ pressed: [0, 1, 4, 5, 6, 9, 12, 15].includes(i) })) }];
  });
  await held('Space','KeyZ','KeyQ','KeyE','ShiftLeft','Enter','KeyW','KeyD','KeyJ','KeyK');
  await deflected(-1, 0);
  await page.evaluate(pad => {
    pad.axes[9] = -1 + 10 / 7; // Down-left hat
    pad.axes[2] = 1;
    pad.axes[5] = -1;
    window.testPads = [pad];
  }, raw);
  await held('KeyS','KeyA','KeyL','KeyI');
  await page.evaluate(() => { window.testPads = []; });
  await held();
  await page.keyboard.down('ArrowUp');
  await deflected(0, -1);
  await page.keyboard.up('ArrowUp');
  await deflected(0, 0);

  const { x, y } = await center(stick);
  await page.mouse.move(x + 8, y);
  await page.mouse.down();
  await deflected(.5, 0);
  await page.mouse.move(x - 90, y + 90);
  await deflected(-Math.SQRT1_2, Math.SQRT1_2);
  await page.mouse.up();
  await deflected(0, 0);
  await page.mouse.move(x + 24, y);
  await page.mouse.down();
  await deflected(1, 0);
  await page.keyboard.down('KeyZ');
  await held('KeyZ');
  await page.evaluate(() => window.dispatchEvent(new Event('blur')));
  await held();
  await deflected(0, 0);
  await page.mouse.up();
  await page.keyboard.up('KeyZ');

  await page.mouse.down();
  await deflected(1, 0);
  await page.keyboard.press('KeyP');
  await deflected(0, 0);
  await page.keyboard.press('KeyP');
  await page.mouse.move(x - 24, y);
  await page.mouse.up();
  await deflected(0, 0);

  // Chromium can send simultaneous touch contacts with real pointer capture.
  if (engine === chromium) {
    const client = await page.context().newCDPSession(page);
    const touch = (type, touchPoints) => client.send('Input.dispatchTouchEvent', { type, touchPoints });
    const points = [{ x, y: y - 20 }, await center(button('Space')), await center(button('ShiftLeft'))];
    await touch('touchStart', points);
    await held('Space','ShiftLeft');
    await deflected(0, -1);
    await touch('touchCancel', []);
    await held();
    await deflected(0, 0);
    await client.detach();
  }
}

const file = new URL('../site/index.html', import.meta.url).href;
const cartridge = cartridgeImage(readFileSync('sunset/out/four.elf'));
for (const engine of [chromium, webkit]) {
  const launchOpts = engine === chromium
    ? { args: ['--mute-audio'], ...(process.env.CHROME_CHANNEL ? { channel: process.env.CHROME_CHANNEL } : {}) }
    : {};
  const browser = await engine.launch(launchOpts);
  try {
    const page = await browser.newPage({ viewport: { width: 390, height: 844 }, hasTouch: true });
    page.setDefaultTimeout(10000);
    const errors = [], requests = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => { if (m.type() === 'error') console.error(m.text().slice(0,250)); });
    page.on('request', r => { if (r.url() !== file) requests.push(r.url()); });
    await page.goto(file);
    const status = page.locator('#status');
    const load = page.getByRole('button', { name: 'LOAD ROM', exact: true });
    await load.waitFor();
    assert.equal(await status.textContent(), 'Local player');
    assert.equal(await page.locator('nav').isVisible(), false);
    assert.equal(await page.locator('#pad').isVisible(), false);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    const controller = page.locator('#controller');
    await page.evaluate(pad => {
      window.testPads = [null, { ...pad, id: 'Unknown' }];
      Object.defineProperty(navigator, 'getGamepads', { configurable: true, value: () => window.testPads });
    }, raw);
    await controller.filter({ hasText: 'Choose a controller layout' }).waitFor();
    await controller.click();
    await page.selectOption('#layout', '8bitdo64');
    await controller.filter({ hasText: '8BitDo 64' }).waitFor();
    await page.selectOption('#layout', '');
    await controller.filter({ hasText: 'Choose a controller layout' }).waitFor();
    await page.evaluate(pad => { window.testPads = [null, pad]; }, raw);
    await controller.filter({ hasText: '8BitDo 64' }).waitFor();
    await controller.click();
    const choose = async (button, buffer) => {
      const [picker] = await Promise.all([page.waitForEvent('filechooser'), button.click()]);
      await picker.setFiles({ name: 'test.z64', mimeType: 'application/octet-stream', buffer });
    };
    await choose(load, Buffer.alloc(16));
    await page.locator('#error').waitFor();
    assert.equal(await page.locator('#pad').isVisible(), false);
    await choose(load, cartridge);
    await status.filter({ hasText: /Local ROM .*Frame [1-9]/ }).waitFor();
    assert.equal(await page.locator('#renderer').textContent(), 'Software');
    assert.equal(await load.isVisible(), false);
    assert.match(await page.locator('#hint').textContent(), /Start or Menu/);
    const picture = () => page.locator('canvas').evaluate(c => c.toDataURL());
    const start = await picture();
    assert.ok(start.length > 500);
    await controller.click();
    const layout = page.locator('#layout');
    await layout.focus();
    await layout.dispatchEvent('pointerdown');
    await layout.selectOption('8bitdo64');
    assert.equal(await layout.evaluate(el => document.activeElement === el), false);
    await page.evaluate(() => {
      window.testPads[0] = { ...window.testPads[1], id: 'Unknown', buttons: [] };
      window.testPads[1].buttons[11] = { pressed: true };
    });
    await page.locator('[data-code="Enter"].held').waitFor();
    await page.evaluate(() => {
      window.testPads[0].mapping = 'standard';
      window.testPads[1].id = 'Hidden';
      window.testPads[1].buttons = [{ pressed: true }];
    });
    await page.locator('[data-code="Space"].held').waitFor();
    await page.evaluate(pad => { window.testPads = [null, pad]; }, raw);
    await layout.selectOption('');
    await controller.click();
    await page.evaluate(() => { window.testPads[1].buttons = [{ pressed: true }]; });
    await page.locator('[data-code="Space"].held').waitFor();
    await page.evaluate(() => { window.testPads = []; });
    await controller.filter({ hasText: 'Connect a controller' }).waitFor();
    await page.keyboard.press('Space');
    await page.waitForFunction(before => document.querySelector('canvas').toDataURL() !== before, start);
    await page.getByText('Pause', { exact: true }).click();
    await status.filter({ hasText: 'Paused' }).waitFor();
    // VI samples are not necessarily square. Respect the display shape even when a
    // game produces a wide, single-field picture. Restore the cartridge buffer afterwards.
    const display = await page.locator('canvas').evaluate(canvas => {
      const [w, h] = [canvas.width, canvas.height];
      const sizes = [[w, h], [640, 237], [320, 240], [640, 480]].map(([width, height]) => {
        canvas.width = width;
        canvas.height = height;
        const rect = canvas.getBoundingClientRect();
        return { ratio: rect.width / rect.height, fit: getComputedStyle(canvas).objectFit };
      });
      canvas.width = w;
      canvas.height = h;
      return sizes;
    });
    for (const { ratio, fit } of display) {
      assert.equal(fit, 'fill');
      assert.ok(Math.abs(ratio - 4 / 3) < 0.001);
    }

    // Simulate gamepads becoming visible while paused, including sparse browser slots.
    await page.evaluate(() => window.testPads.push(null, {
      connected: true, mapping: 'standard', buttons: [{ pressed: true }], axes: [0, 0, 0, 0],
    }));
    await controller.filter({ hasText: 'Controller connected' }).waitFor();
    const announcement = page.locator('body > [role="status"]');
    assert.match(await announcement.textContent(), /Controller connected/);
    assert.match(await page.locator('#hint').textContent(), /Start or Menu/);
    await page.getByText('Resume', { exact: true }).click();
    await page.locator('[data-code="Space"].held').waitFor();
    await page.evaluate(() => { window.testPads = []; });
    await controller.filter({ hasText: 'Connect a controller' }).waitFor();
    assert.equal(await announcement.textContent(), 'Controller disconnected');
    assert.match(await page.locator('#hint').textContent(), /Press Enter/);
    await page.locator('[data-code="Space"].held').waitFor({ state: 'detached' });
    await checkController(page, engine);
    await page.evaluate(() => {
      Object.defineProperty(navigator, 'getGamepads', { configurable: true, value() { throw new Error('blocked'); } });
    });
    await controller.filter({ hasText: 'Controller access unavailable' }).waitFor();
    await page.evaluate(() => { delete navigator.getGamepads; });
    const change = page.locator('#change');
    await choose(change, Buffer.alloc(16));
    await page.locator('#error').waitFor();
    await status.filter({ hasText: /Local ROM .*Frame [1-9]/ }).waitFor();
    await page.getByText('Pause', { exact: true }).click();
    await page.locator('#reset').click();
    await status.filter({ hasText: /Local ROM .*Frame [1-9]/ }).waitFor();
    await page.getByText('Pause', { exact: true }).click();
    await choose(change, cartridge);
    await status.filter({ hasText: /Local ROM .*Frame [1-9]/ }).waitFor();
    const cartStart = await picture();
    await page.keyboard.press('Space');
    await page.waitForFunction(before => document.querySelector('canvas').toDataURL() !== before, cartStart);
    assert.equal(await page.locator('#error').isVisible(), false);
    await page.locator('#reset').click();
    await page.waitForFunction(before => document.querySelector('canvas').toDataURL() === before, cartStart);
    await page.locator('[data-code="Space"]').tap();
    await page.waitForFunction(before => document.querySelector('canvas').toDataURL() !== before, cartStart);
    await page.reload();
    await load.waitFor();
    assert.equal(await status.textContent(), 'Local player');
    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);
    await runRealWebGl2Tests(browser);
    await runStandaloneWebGl2PlayerCheck(browser, file, cartridge);
    console.log(engine.name(), 'ROM picker, 4:3 display, interactive controller, simulated standard and 8BitDo 64 gamepads, offline play, pause, cartridge, reload, WebGL2 RDP & ?gpu=1 player passed');
  } finally { await browser.close(); }
}
