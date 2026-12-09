// Browser tests for evaluation features: confusion matrix, model comparison, early stopping,
// generated presets and the RBF kernel.

import { test, before, after, describe } from 'node:test';
import assert from 'node:assert/strict';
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

async function open(query) {
  const ctx = await setupPage(browser, server.url);
  await ctx.page.goto(`${server.url}/trainer.html?${query}`);
  await ctx.page.waitForSelector('#parse-status:not([hidden])');
  return ctx;
}
async function waitDone(page) {
  for (let i = 0; i < 900; i++) {
    const l = await page.textContent('#train-label');
    if (l === 'Finished' || l === 'Stopped early') return l;
    await page.waitForTimeout(100);
  }
  return page.textContent('#train-label');
}
const cmCounts = (page) => page.$$eval('#cm tbody tr', (rows) => rows.map((r) => [...r.querySelectorAll('td')].map((td) => Number(td.textContent))));

describe('evaluation', () => {
  test('confusion matrix adds up and matches the accuracy', async () => {
    const { page, checkClean } = await open('preset=iris&model=logreg&epochs=60&speed=100&train=1');
    await waitDone(page);
    const cm = await cmCounts(page);
    assert.equal(cm.length, 3);
    const total = cm.flat().reduce((a, b) => a + b, 0);
    const diag = cm.reduce((a, r, i) => a + r[i], 0);
    assert.equal(total, Number(await page.textContent('#stat-test')));
    assert.equal(`${Math.round((diag / total) * 100)}%`, (await page.textContent('#m-test-acc')).replace('>99%', '100%'));
    await page.click('#cm-set [data-value="train"]');
    const tr = await cmCounts(page);
    assert.equal(tr.flat().reduce((a, b) => a + b, 0), Number(await page.textContent('#stat-train')));
    await checkClean('confusion matrix');
    await page.close();
  });

  test('compare all four fills a table with one row per model', async () => {
    const { page, checkClean } = await open('preset=blobs&model=nn&epochs=30');
    await page.click('#btn-compare');
    for (let i = 0; i < 300 && (await page.isDisabled('#btn-compare')); i++) await page.waitForTimeout(100);
    const rows = await page.$$eval('#compare-table tbody tr', (trs) => trs.map((tr) => [...tr.children].map((td) => td.textContent)));
    assert.deepEqual(rows.map((r) => r[0]), ['Neural net', 'Logistic regression', 'SVM (linear)', 'KNN']);
    for (const r of rows) assert.match(r[1], /%$/);
    assert.ok(await page.locator('#compare-table tr.best').count() >= 1);
    await page.click('#compare-close');
    assert.equal(await page.isHidden('#compare-box'), true);
    await checkClean('compare');
    await page.close();
  });

  test('early stopping holds back a validation set, stops, and keeps the best weights', async () => {
    const { page, checkClean } = await open('preset=spiral&points=300&noise=0.12&split=60&model=nn&layers=3&neurons=12&lr=0.01&epochs=2000&early=1&patience=20&speed=100&train=1');
    const label = await waitDone(page);
    assert.equal(label, 'Stopped early');
    const note = await page.textContent('#train-note');
    const m = note.match(/Stopped early at epoch (\d+).*weights from epoch (\d+)/);
    assert.ok(m, note);
    assert.equal(Number(m[1]) - Number(m[2]), 20);
    assert.match(await page.textContent('#parse-status'), /Generated spiral: 300 points, noise 0\.12/);
    assert.equal(await page.textContent('#stat-train'), '180');
    await checkClean('early stopping');
    await page.close();
  });

  test('generate button makes a new dataset through the CSV checks', async () => {
    const { page, checkClean } = await open('preset=xor&model=knn');
    await page.click('#tab-presets');
    await page.selectOption('#gen-name', 'blobs');
    await page.fill('#gen-points', '400');
    await page.dispatchEvent('#gen-points', 'input');
    await page.click('#btn-generate');
    assert.match(await page.textContent('#parse-status'), /Parsed 400 rows · kept 400/);
    assert.match(await page.inputValue('#csv-input'), /^x1,x2,label\n/);
    await checkClean('generate');
    await page.close();
  });

  test('RBF kernel draws a curved boundary and handles circles', async () => {
    const { page, checkClean } = await open('preset=circles&model=svm&kernel=rbf&gamma=2&epochs=40&speed=100&train=1');
    await waitDone(page);
    const acc = parseInt(await page.textContent('#m-test-acc'), 10);
    assert.ok(acc >= 90, `test accuracy ${acc}`);
    assert.equal(await page.isVisible('#svm-terms-box'), true);
    assert.equal(await page.isVisible('#gamma-box'), true);
    assert.equal(await page.isHidden('#svm-lr-box'), true);
    await page.click('#svm-kernel [data-value="linear"]');
    assert.equal(await page.isHidden('#svm-terms-box'), true);
    await checkClean('rbf');
    await page.close();
  });
});
