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
    const result = { browser: engine.name(), version: browser.version(), cpu: cpus()[0].model, wasmSha256, ...report };
    results.push(result);
    console.log(result);
  } finally { await browser.close(); }
}
assert.equal(results[0].control.ramSha256, results[1].control.ramSha256);
mkdirSync(new URL('.cache/', import.meta.url), { recursive: true });
writeFileSync(new URL('.cache/browser.json', import.meta.url), JSON.stringify(results, null, 2) + '\n');
