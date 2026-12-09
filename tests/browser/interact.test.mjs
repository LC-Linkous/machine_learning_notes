// Browser tests for the trainer's interactive views: backward pass, click-to-predict,
// training replay and drawing your own data.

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
async function trainToEnd(page) {
  await page.click('#btn-train');
  for (let i = 0; i < 600 && (await page.textContent('#train-label')) !== 'Finished'; i++) await page.waitForTimeout(100);
}
async function clickPlot(page, fx, fy) {
  await page.locator('#plot').scrollIntoViewIfNeeded();
  const b = await page.locator('#plot').boundingBox();
  await page.mouse.click(b.x + b.width * fx, b.y + b.height * fy);
}

describe('trainer interactions', () => {
  test('backward pass shows error signals and gradient sizes', async () => {
    const { page, checkClean } = await open('preset=xor&model=nn&layers=2&neurons=4,4&act=tanh&epochs=40&speed=100'); // tanh: no dead units, so gradients are never all zero
    await trainToEnd(page);
    await page.click('#btn-predict');
    await page.click('#pass-dir [data-value="backward"]');
    await page.waitForTimeout(1500);
    assert.match(await page.textContent('#pass-note'), /Average gradient size per layer: into output/);
    assert.equal(await page.locator('#forward-steps li').count(), 3);
    assert.equal(await page.locator('#bw-target option').count(), 2);
    const titles = await page.locator('#network title').allTextContents();
    assert.ok(titles.some((t) => t.startsWith('gradient ')), 'edges should describe gradients');
    // Changing the label changes the gradients.
    const before = await page.textContent('#pass-note');
    const cur = await page.inputValue('#bw-target');
    await page.selectOption('#bw-target', cur === '0' ? '1' : '0');
    assert.notEqual(await page.textContent('#pass-note'), before);
    await page.click('#pass-dir [data-value="forward"]');
    assert.equal(await page.locator('#forward-steps li').count(), 4);
    await checkClean('backward pass');
    await page.close();
  });

  test('clicking the plot predicts that point, with no true label', async () => {
    const { page, checkClean } = await open('preset=blobs&model=logreg&epochs=30&speed=100');
    await trainToEnd(page);
    await clickPlot(page, 0.85, 0.15);
    const card = await page.textContent('#predict-result');
    assert.match(card, /A point you clicked/);
    assert.match(card, /No true label/);
    assert.equal(await page.textContent('#recent-tbody tr td'), 'click');
    // The opposite corner should get the other class.
    const first = await page.textContent('#predict-result .verdict strong');
    await clickPlot(page, 0.1, 0.9);
    assert.notEqual(await page.textContent('#predict-result .verdict strong'), first);
    for (const model of ['svm', 'knn']) {
      await page.click(`#model-seg [data-value="${model}"]`);
      await clickPlot(page, 0.5, 0.5);
      assert.match(await page.textContent('#predict-result'), /A point you clicked/);
    }
    await checkClean('click to predict');
    await page.close();
  });

  test('replay shows earlier epochs and returns to the latest', async () => {
    const { page, checkClean } = await open('preset=xor&model=nn&layers=1&neurons=4&epochs=60&speed=100');
    await trainToEnd(page);
    assert.match(await page.textContent('#replay-label'), /look back through 60 epochs/);
    const latestAcc = await page.textContent('#m-test-acc');
    await page.fill('#replay', '0');
    await page.dispatchEvent('#replay', 'input');
    assert.match(await page.textContent('#replay-label'), /Showing epoch 0 of 60/);
    assert.equal(await page.textContent('#epoch-out'), '0');
    await page.click('#replay-live');
    assert.equal(await page.textContent('#epoch-out'), '60');
    assert.equal(await page.textContent('#m-test-acc'), latestAcc);
    assert.equal(await page.isHidden('#replay-live'), true);
    await checkClean('replay');
    await page.close();
  });

  test('drawn points go through the normal CSV checks and train', async () => {
    const { page, checkClean } = await open('preset=xor&model=knn');
    await page.click('#tab-presets');
    await page.click('#btn-draw');
    assert.equal(await page.isVisible('#draw-bar'), true);
    assert.equal(await page.isDisabled('#draw-use'), true);
    for (let i = 0; i < 12; i++) await clickPlot(page, 0.15 + (i % 4) * 0.08, 0.2 + Math.floor(i / 4) * 0.2);
    await page.click('#draw-class [data-value="1"]');
    for (let i = 0; i < 12; i++) await clickPlot(page, 0.6 + (i % 4) * 0.08, 0.2 + Math.floor(i / 4) * 0.2);
    await page.click('#draw-undo');
    assert.equal(await page.textContent('#draw-use'), 'Use these 23 points');
    await page.click('#draw-use');
    await page.waitForTimeout(200);
    assert.match(await page.textContent('#parse-status'), /Parsed 23 rows · kept 23/);
    assert.match(await page.inputValue('#csv-input'), /^x1,x2,label\n/);
    assert.equal(await page.getAttribute('#btn-draw', 'aria-current'), 'true');
    assert.equal(await page.isHidden('#draw-bar'), true);
    assert.equal(await page.textContent('#m-test-acc'), '100%');
    // Cancel leaves the data alone.
    await page.click('#btn-draw');
    await clickPlot(page, 0.5, 0.5);
    await page.click('#draw-cancel');
    assert.match(await page.textContent('#parse-status'), /kept 23/);
    await checkClean('drawing');
    await page.close();
  });
});
