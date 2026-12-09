// Browser tests for the topic map and for "Try it" links into the trainer.

import { test, before, after, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';
import { setupPage } from './helpers.mjs';

const ROOT = new URL('../..', import.meta.url).pathname;
const topics = JSON.parse(readFileSync(`${ROOT}notes/topics.json`, 'utf8')).topics;

let server, browser;
before(async () => {
  server = await serve(ROOT);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
});
after(async () => { await browser?.close(); await server?.close(); });

describe('topic map', () => {
  test('every topic opens and every equation renders without errors', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html`);
    await page.waitForSelector('.topic-node');
    assert.equal(await page.locator('.topic-node').count(), topics.length);
    for (const t of topics) {
      await page.click(`.topic-node[data-id="${t.id}"]`);
      assert.equal(await page.textContent('#topic-title'), t.title);
      assert.equal(await page.locator('#topic-equations .katex').count(), t.equations.length, `${t.id}: equations`);
      assert.equal(await page.locator('#topic-equations .katex-error').count(), 0, `${t.id}: KaTeX error`);
      assert.equal(await page.locator('#topic-try a').count(), t.tryIt.length);
      for (const href of await page.locator('#topic-try a').evaluateAll((as) => as.map((a) => a.getAttribute('href')))) {
        assert.match(href, /^trainer\.html\?[a-z0-9=&%,.-]+$/i, `${t.id}: unexpected link ${href}`);
      }
    }
    await checkClean('after opening every topic');
    await page.close();
  });

  test('timeline, progress and marks work and stay in this browser', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html#backpropagation`);
    await page.waitForSelector('#topic-panel:not([hidden])');
    await page.click('#mark-seg [data-value="shaky"]');
    await page.click('#tab-timeline');
    assert.ok(await page.locator('#timeline li').count() > 10);
    await page.click('#tab-progress');
    assert.match(await page.textContent('#progress-groups'), /Backpropagation/);
    const stored = await page.evaluate(() => localStorage.getItem('ml-notes-marks-v1'));
    assert.deepEqual(JSON.parse(stored), { backpropagation: 'shaky' });
    await checkClean('timeline and progress');
    await page.close();
  });

  test('hostile hash and hostile saved marks are ignored', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html`);
    await page.evaluate(() => localStorage.setItem('ml-notes-marks-v1', JSON.stringify({
      backpropagation: '<img src=x onerror=window.__pwned=1>', knn: 'solid', '<script>': 'okay', __proto__: { polluted: 1 },
    })));
    await page.goto(`${server.url}/notes.html#${encodeURIComponent('<img src=x onerror=window.__pwned=1>')}`);
    await page.waitForSelector('.topic-node');
    assert.equal(await page.isHidden('#topic-panel'), true);
    await page.click('#tab-progress');
    const groups = await page.textContent('#progress-groups');
    assert.match(groups, /Solid.*K-nearest neighbours/s);
    assert.doesNotMatch(groups, /<img|<script/);
    await page.evaluate(() => localStorage.setItem('ml-notes-marks-v1', 'not json {'));
    await page.reload();
    await page.waitForSelector('.topic-node');
    await checkClean('hostile hash and storage');
    await page.close();
  });
});

describe('Try it links', () => {
  test('a sample of links open the trainer with their settings', async () => {
    const samples = [
      ['perceptron', 0], ['svm', 1], ['knn', 0], ['pca', 0], ['activation-functions', 1],
    ];
    for (const [id, i] of samples) {
      const t = topics.find((x) => x.id === id);
      const s = t.tryIt[i].settings;
      const { page, checkClean } = await setupPage(browser, server.url);
      await page.goto(`${server.url}/notes.html#${id}`);
      await page.waitForSelector('#topic-try a');
      await page.locator('#topic-try a').nth(i).click();
      await page.waitForSelector('#from-banner:not([hidden])');
      await page.waitForTimeout(300);
      assert.equal(await page.getAttribute(`#model-seg [data-value="${s.model}"]`, 'aria-checked'), 'true', `${id}: model`);
      assert.equal(await page.getAttribute(`.preset[data-preset="${s.preset}"]`, 'aria-current'), 'true', `${id}: preset`);
      if (s.layers !== undefined) assert.equal(await page.inputValue('#nn-layers'), String(s.layers));
      if (s.k !== undefined) assert.equal(await page.inputValue('#knn-k'), String(s.k));
      if (s.act) assert.equal(await page.getAttribute(`#nn-act [data-value="${s.act}"]`, 'aria-checked'), 'true');
      if (s.pca) assert.equal(await page.isChecked('#pca-toggle'), true);
      assert.equal(await page.getAttribute('#from-link', 'href'), `notes.html#${id}`);
      await checkClean(`try-it ${id}`);
      await page.close();
    }
  });

  test('hostile trainer addresses fall back to defaults and run nothing', async () => {
    const hostile = [
      'model=<script>window.__pwned=1</script>&preset=../../etc/passwd',
      'from=javascript:window.__pwned=1',
      `from=${encodeURIComponent('"><img src=x onerror=window.__pwned=1>')}`,
      'preset=xor%00.csv&layers=999&neurons=1,2,3,4,5,6&epochs=0x10&c=Infinity',
      '__proto__[polluted]=1&constructor[prototype][polluted]=1',
      `lr=${encodeURIComponent('0.1;alert(1)')}&speed=1e9&split=1000`,
    ];
    for (const q of hostile) {
      const { page, checkClean } = await setupPage(browser, server.url);
      await page.goto(`${server.url}/trainer.html?${q}`);
      await page.waitForSelector('#parse-status:not([hidden])');
      await page.waitForTimeout(200);
      assert.equal(await page.isHidden('#from-banner'), true, `${q}: banner should stay hidden`);
      assert.equal(await page.getAttribute('#model-seg [data-value="nn"]', 'aria-checked'), 'true', `${q}: default model`);
      assert.equal(await page.getAttribute('.preset[data-preset="xor"]', 'aria-current'), 'true', `${q}: default preset`);
      assert.equal(await page.inputValue('#nn-layers'), '2');
      assert.equal(await page.evaluate(() => ({}).polluted ?? null), null);
      await checkClean(`hostile address ${q}`);
      await page.close();
    }
  });

  test('"Copy link to these settings" produces a link that restores them', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.context().grantPermissions(['clipboard-read', 'clipboard-write']);
    await page.goto(`${server.url}/trainer.html?preset=circles&model=knn&k=9&metric=manhattan`);
    await page.waitForSelector('#parse-status:not([hidden])');
    await page.click('#btn-copy-link');
    await page.waitForTimeout(100);
    const link = await page.evaluate(() => navigator.clipboard.readText()).catch(() => page.textContent('#copy-out'));
    const url = new URL(link.trim());
    assert.equal(url.searchParams.get('preset'), 'circles');
    assert.equal(url.searchParams.get('k'), '9');
    assert.equal(url.searchParams.get('metric'), 'manhattan');
    await checkClean('copy link');
    await page.close();
  });
});
