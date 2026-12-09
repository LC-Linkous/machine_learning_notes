// Prediction accuracy audit: click Predict many times and check every card against the source CSV.
//
// For each prediction: the row values shown match the CSV line it names, the "actual" label is the
// label on that line, the highlighted bar is the predicted class, the verdict says Correct exactly
// when predicted == actual, and probability bars never claim 100%/0% unless exact.

import { test, before, after, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';
import { setupPage } from './helpers.mjs';

const ROOT = new URL('../..', import.meta.url).pathname;
const csvLines = (name) => readFileSync(`${ROOT}data/${name}.csv`, 'utf8').trim().split(/\r?\n/).map((l) => l.split(','));

let server, browser;
before(async () => {
  server = await serve(ROOT);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
});
after(async () => { await browser?.close(); await server?.close(); });

async function trainToEnd(page) {
  await page.click('#btn-train');
  for (let i = 0; i < 600 && (await page.textContent('#train-label')) !== 'Finished'; i++) await page.waitForTimeout(100);
  assert.equal(await page.textContent('#train-label'), 'Finished');
}

async function readCard(page) {
  return page.evaluate(() => {
    const box = document.querySelector('#predict-result');
    const v = box.querySelector('.verdict');
    const [pred, actual] = [...v.querySelectorAll('strong')].map((s) => s.textContent);
    return {
      head: box.querySelector('strong').textContent,
      vals: box.querySelector('.calc').textContent,
      bars: [...box.querySelectorAll('.prob-row')].map((r) => ({ name: r.querySelector('.name').textContent, pct: r.querySelector('.pct').textContent, top: r.querySelector('.fill').classList.contains('top') })),
      pred, actual, correct: v.textContent.includes('Correct'), wrong: v.textContent.includes('Wrong'),
    };
  });
}

const CASES = [
  ['xor', 'nn'], ['xor', 'knn'], ['blobs', 'logreg'], ['circles', 'svm'], ['iris', 'nn'], ['iris', 'knn'],
];

describe('prediction cards match the data', () => {
  for (const [preset, model] of CASES) {
    test(`${preset} / ${model}`, async () => {
      const lines = csvLines(preset);
      const { page, checkClean } = await setupPage(browser, server.url);
      await page.goto(`${server.url}/trainer.html?preset=${preset}&model=${model}&epochs=60&speed=100`);
      await page.waitForSelector('#parse-status:not([hidden])');
      if (model !== 'knn') await trainToEnd(page);
      const counts = { correct: 0, wrong: 0 };
      for (let i = 0; i < 20; i++) {
        await page.click('#btn-predict');
        const c = await readCard(page);
        const lineNo = Number(c.head.match(/line (\d+)/)[1]);
        const row = lines[lineNo - 1];
        const where = `${preset}/${model} line ${lineNo}`;

        assert.equal(c.actual, row.at(-1), `${where}: actual label`);
        const shown = c.vals.replace(' · …', '').split(' · ').map((s) => Number(s.split('=')[1]));
        shown.forEach((v, j) => assert.equal(v, Number(row[j]), `${where}: value ${j}`));
        assert.equal(c.correct, c.pred === c.actual, `${where}: verdict`);
        assert.equal(c.correct, !c.wrong, `${where}: exactly one verdict`);
        const tops = c.bars.filter((b) => b.top).map((b) => b.name);
        if (model !== 'logreg') assert.deepEqual(tops, [c.pred], `${where}: highlighted bar`);
        if (model !== 'knn') {
          // only KNN vote shares can be exactly 0 or 1
          for (const b of c.bars) assert.ok(b.pct !== '100%' && b.pct !== '0%', `${where}: ${b.name} shows ${b.pct}`);
        }
        if (preset === 'xor') {
          const rule = String(Number((Number(row[0]) > 0) !== (Number(row[1]) > 0)));
          assert.equal(row.at(-1), rule, `${where}: XOR label`);
        }
        counts[c.correct ? 'correct' : 'wrong']++;
      }
      assert.equal(counts.correct + counts.wrong, 20);
      await checkClean(`${preset}/${model} predictions`);
      await page.close();
    });
  }
});
