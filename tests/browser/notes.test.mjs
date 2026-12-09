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
      assert.equal(await page.locator('#topic-try > a.try, #topic-try > .ask').count(), t.tryIt.length);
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
      await page.waitForSelector('#topic-try a, #topic-try .ask');
      // answer any predict-before prompts so every link is shown, in order
      for (const ask of await page.locator('#topic-try .ask').all()) await ask.locator('.opt').first().click();
      await page.locator('#topic-try a.try').nth(i).click();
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

describe('notes features', () => {
  test('self-check questions mark answers and suggest a mark', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html#knn`);
    await page.waitForSelector('#topic-quiz .quiz-q');
    const t = topics.find((x) => x.id === 'knn');
    // answer the first question right and the second wrong
    await page.locator('.quiz-q').nth(0).locator('.opt').nth(t.quiz[0].answer).click();
    await page.locator('.quiz-q').nth(1).locator('.opt').nth((t.quiz[1].answer + 1) % t.quiz[1].options.length).click();
    assert.equal(await page.locator('.quiz-q').nth(0).locator('.opt.right').count(), 1);
    assert.equal(await page.locator('.quiz-q').nth(1).locator('.opt.wrong').count(), 1);
    assert.match(await page.textContent('#quiz-result'), /You got 1 of 2\. Mark this topic as okay\?/);
    await page.click('#quiz-result button');
    assert.equal(await page.getAttribute('#mark-seg [data-value="okay"]', 'aria-checked'), 'true');
    assert.equal(JSON.parse(await page.evaluate(() => localStorage.getItem('ml-notes-marks-v1'))).knn, 'okay');
    await checkClean('quiz');
    await page.close();
  });

  test('predict-before prompts hide the link until a prediction is made', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html#perceptron`);
    await page.waitForSelector('#topic-try .ask');
    const ask = page.locator('#topic-try .ask').first();
    assert.equal(await ask.locator('a.try').count(), 0);
    await ask.locator('.opt').first().click();
    assert.equal(await ask.locator('a.try').count(), 1);
    assert.match(await ask.textContent(), /You said: /);
    assert.equal(await ask.locator('.opt:disabled').count(), 2);
    await checkClean('ask');
    await page.close();
  });

  test('widgets draw and respond', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html#activation-functions`);
    await page.waitForSelector('.widget canvas');
    await page.locator('.widget [data-value="tanh"]').click();
    await page.fill('#act-z', '4.5');
    await page.dispatchEvent('#act-z', 'input');
    assert.match(await page.textContent('.widget .calc'), /Tanh: f\(4\.5\) = 1\.000 .*nearly vanish/);
    await page.goto(`${server.url}/notes.html#gradient-descent`);
    await page.waitForSelector('.widget canvas');
    await page.fill('#gd-lr', '0.22');
    await page.dispatchEvent('#gd-lr', 'input');
    await page.locator('.widget button', { hasText: 'Run 30 steps' }).click();
    await page.waitForTimeout(2200);
    assert.match(await page.textContent('.widget .calc'), /zig-zags outwards/);
    await checkClean('widgets');
    await page.close();
  });

  test('progress code round-trips and hostile codes are refused', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html#svm`);
    await page.waitForSelector('#mark-seg');
    await page.click('#mark-seg [data-value="solid"]');
    await page.click('#tab-progress');
    const code = await page.textContent('#progress-code');
    assert.match(code, /^ML1-[0-9a-f]{4}-[0-3]+$/);
    // hostile code
    await page.fill('#code-in', '<img src=x onerror=window.__pwned=1>');
    await page.click('#btn-load-code');
    assert.match(await page.textContent('#code-msg'), /does not look like a progress code/);
    // clear marks, then load the code back
    await page.click('#btn-clear'); await page.click('#btn-clear');
    await page.fill('#code-in', code);
    await page.click('#btn-load-code');
    assert.match(await page.textContent('#code-msg'), /Loaded 1 marks/);
    assert.equal(JSON.parse(await page.evaluate(() => localStorage.getItem('ml-notes-marks-v1'))).svm, 'solid');
    await checkClean('progress code');
    await page.close();
  });
});
