// Background training gives exactly the same results as training on the page, and the
// Save buttons produce valid image files (with any hostile labels kept as plain text).

import { test, before, after, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';
import { setupPage } from './helpers.mjs';

const ROOT = new URL('../..', import.meta.url).pathname;
let server, browser;
before(async () => {
  server = await serve(ROOT);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
});
after(async () => { await browser?.close(); await server?.close(); });

async function run(query) {
  const ctx = await setupPage(browser, server.url);
  const { page } = ctx;
  await page.goto(`${server.url}/trainer.html?${query}`);
  await page.waitForSelector('#parse-status:not([hidden])');
  for (let i = 0; i < 900; i++) {
    const l = await page.textContent('#train-label');
    if (l === 'Finished' || l === 'Stopped early') break;
    await page.waitForTimeout(100);
  }
  const read = async (id) => page.textContent(id);
  return { ...ctx, result: { label: await read('#train-label'), trainLoss: await read('#m-train-loss'), testLoss: await read('#m-test-loss'), testAcc: await read('#m-test-acc'), epoch: await read('#epoch-out') } };
}

describe('background training', () => {
  for (const q of [
    'preset=spiral&model=nn&layers=2&neurons=8,8&epochs=60&speed=100&train=1',
    'preset=circles&model=svm&kernel=rbf&gamma=2&epochs=25&speed=100&train=1',
    'preset=spiral&points=300&noise=0.12&split=60&model=nn&layers=2&neurons=10&lr=0.01&epochs=600&early=1&patience=15&speed=100&train=1',
  ]) {
    test(`worker and page give identical results: ${q.split('&').slice(0, 3).join('&')}`, async () => {
      const a = await run(q);
      const b = await run(`${q}&worker=0`);
      assert.ok(a.page.workers().length >= 1, 'the worker should be running');
      assert.equal(b.page.workers().length, 0, 'worker=0 should train on the page');
      assert.deepEqual(a.result, b.result);
      await a.checkClean('worker run');
      await b.checkClean('page run');
      await a.page.close(); await b.page.close();
    });
  }
});

describe('saving images', () => {
  async function download(page, selector) {
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click(selector)]);
    return { name: dl.suggestedFilename(), bytes: readFileSync(await dl.path()) };
  }
  const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);

  test('plot, network and loss chart save as valid files', async () => {
    const { page, checkClean } = await run('preset=xor&model=nn&layers=1&neurons=4&epochs=20&speed=100&train=1');
    for (const [sel, name] of [['#save-plot', 'model-trainer-plot.png'], ['#save-loss', 'model-trainer-loss.png'], ['#save-network-png', 'model-trainer-network.png']]) {
      const f = await download(page, sel);
      assert.equal(f.name, name);
      assert.ok(f.bytes.subarray(0, 8).equals(PNG), `${name} is a PNG`);
      assert.ok(f.bytes.length > 2000, `${name} has content`);
    }
    const svg = await download(page, '#save-network-svg');
    assert.equal(svg.name, 'model-trainer-network.svg');
    const text = svg.bytes.toString('utf8');
    assert.match(text, /^<\?xml[\s\S]*<svg [^>]*xmlns="http:\/\/www\.w3\.org\/2000\/svg"/);
    assert.doesNotMatch(text, /<script|<foreignObject|\son[a-z]+=/i);
    await checkClean('saving');
    await page.close();
  });

  test('hostile column names and labels stay text in saved SVG', async () => {
    const ctx = await setupPage(browser, server.url);
    const { page } = ctx;
    await page.goto(`${server.url}/trainer.html?preset=xor&model=nn&layers=1&neurons=3`);
    await page.waitForSelector('#parse-status:not([hidden])');
    const rows = Array.from({ length: 30 }, (_, i) => `${(i % 5) / 5},${(i % 3) / 3},"${i % 2 ? '<script>alert(1)</script>' : '<img src=x onerror=alert(1)>'}"`);
    await page.fill('#csv-input', ['"<svg onload=alert(1)>",x2,label', ...rows].join('\n'));
    await page.click('#btn-use-text');
    const svg = await download(page, '#save-network-svg');
    const text = svg.bytes.toString('utf8');
    assert.match(text, /&lt;svg onload=alert\(1\)&gt;|&lt;svg onloa/); // escaped (possibly shortened) text
    assert.doesNotMatch(text, /<script|<img|<svg onload/i);
    const png = await download(page, '#save-plot');
    assert.ok(png.bytes.subarray(0, 8).equals(PNG));
    await ctx.checkClean('hostile export');
    await page.close();
  });
});
