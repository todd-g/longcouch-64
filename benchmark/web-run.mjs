import assert from 'node:assert/strict';
import { chromium, webkit } from 'playwright';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus } from 'node:os';
const url = new URL('../site/benchmark.html', import.meta.url).href;
const results = [];
const wasmSha256 = createHash('sha256').update(readFileSync(new URL('../dist/longcouch_64.wasm', import.meta.url))).digest('hex');
for (const engine of [chromium, webkit]) {
  const browser = await engine.launch(engine === chromium && process.env.CHROME_CHANNEL ? { channel: process.env.CHROME_CHANNEL } : {});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    page.on('request', r => { if (r.url() !== url && !r.url().startsWith('blob:')) errors.push(r.url()); });
    await page.goto(url);
    await page.click('#go');
    await page.waitForFunction(() => window.report, null, { timeout: 60000 });
    const report = await page.evaluate(() => window.report);
    assert.deepEqual(errors, []);
    assert(!report.error, report.error);
    // Report a small summary. A local file or blocked clipboard must still work.
    await page.evaluate(() => Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined }));
    await page.click('#copy');
    const summary = await page.locator('#manual').inputValue();
    assert.equal(await page.locator('#manual').isVisible(), true);
    assert.match(summary, /30 rollbacks · 120 ticks replayed/);
    assert(!summary.includes(report.delayed.ramSha256));
    await page.evaluate(() => {
      Object.defineProperty(navigator, 'clipboard', { value: { writeText: async text => { window.copied = text; } } });
    });
    await page.click('#copy');
    assert.equal(await page.evaluate(() => window.copied), summary);
    for (const width of [360, 390, 844, 1280]) {
      await page.setViewportSize({ width, height: 740 });
      assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    // A failed retry must not offer a stale successful result.
    await page.evaluate(() => { window.Worker = class { constructor() { throw Error('Workers unavailable'); } }; });
    await page.click('#go');
    await page.waitForFunction(() => window.report?.error);
    assert.equal(await page.locator('#copy').isVisible(), false);
    assert.equal(await page.locator('#manual').inputValue(), '');
    assert.equal(await page.locator('#result').textContent(), '');
    assert.equal(await page.locator('#phase').textContent(), 'Test incomplete');
    assert.deepEqual(errors, []);
    assert.deepEqual(requests, []);
    const result = { browser: engine.name(), version: browser.version(), cpu: cpus()[0].model, wasmSha256, ...report };
    results.push(result);
    console.log(result);
  } finally { await browser.close(); }
}
assert.equal(results[0].control.ramSha256, results[1].control.ramSha256);
mkdirSync(new URL('.cache/', import.meta.url), { recursive: true });
writeFileSync(new URL('.cache/browser.json', import.meta.url), JSON.stringify(results, null, 2) + '\n');
