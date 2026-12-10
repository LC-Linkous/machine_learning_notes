// Browser tests for the top-bar actions on every page (js/site.js): theme toggle, Reset,
// Share link, Report a problem, Source and About.

import { test, before, after, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';
import { setupPage } from './helpers.mjs';

const ROOT = new URL('../..', import.meta.url).pathname;
const REPO = 'https://github.com/LC-Linkous/machine_learning_notes';

let server, browser;
before(async () => {
  server = await serve(ROOT);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
});
after(async () => { await browser?.close(); await server?.close(); });

const theme = (page) => page.evaluate(() => document.documentElement.dataset.theme);
/** The link "Share link" would copy, read from the same module the button uses. */
const shareUrl = (page) => page.evaluate(() => import('/js/site.js').then((m) => m.shareUrl()));
/** Average RGB of the middle of a canvas. */
const canvasRgb = (page, sel) => page.$eval(sel, (c) => {
  const ctx = c.getContext('2d');
  const d = ctx.getImageData(Math.floor(c.width / 2) - 20, 4, 40, 4).data;
  const s = [0, 0, 0];
  for (let i = 0; i < d.length; i += 4) { s[0] += d[i]; s[1] += d[i + 1]; s[2] += d[i + 2]; }
  return s.map((v) => v / (d.length / 4));
});

describe('top bar', () => {
  for (const [file, hasReset] of [['index.html', false], ['notes.html', true], ['trainer.html', true], ['about.html', false]]) {
    test(`${file}: every action is there and points where it should`, async () => {
      const { page, checkClean } = await setupPage(browser, server.url);
      await page.goto(`${server.url}/${file}`);
      await page.waitForLoadState('load');
      for (const id of ['theme-btn', 'share-btn', 'report-btn']) assert.ok(await page.isVisible(`#${id}`), `${id} visible`);
      assert.equal(await page.isVisible('#reset-btn'), hasReset, 'Reset only where there is something to reset');
      assert.equal(await page.getAttribute('.topbar-actions a:text-is("Source")', 'href'), REPO);
      assert.equal(await page.getAttribute('.topbar-actions a:text-is("About")', 'href'), 'about.html');
      // The report link is filled in on focus with the share link and the bug form template.
      await page.focus('#report-btn');
      const href = new URL(await page.getAttribute('#report-btn', 'href'));
      assert.equal(`${href.origin}${href.pathname}`, `${REPO}/issues/new`);
      assert.equal(href.searchParams.get('template'), 'bug_report.yml');
      assert.equal(href.searchParams.get('share_link'), await shareUrl(page));
      assert.ok(href.searchParams.get('browser'));
      await checkClean(file);
      await page.close();
    });
  }

  test('the theme toggle switches, is remembered, and is set before scripts draw', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.emulateMedia({ colorScheme: 'light' });
    await page.goto(`${server.url}/index.html`);
    assert.equal(await theme(page), 'light');
    assert.equal(await page.textContent('#theme-btn'), 'Dark mode');
    await page.click('#theme-btn');
    assert.equal(await theme(page), 'dark');
    assert.equal(await page.textContent('#theme-btn'), 'Light mode');
    assert.equal(await page.getAttribute('#theme-btn', 'aria-pressed'), 'true');
    const bg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor);
    assert.notEqual(bg, 'rgb(244, 244, 242)', 'dark background applied');
    // Remembered across pages and reloads, and already set when the first module runs.
    await page.goto(`${server.url}/notes.html`);
    assert.equal(await theme(page), 'dark');
    await page.click('#theme-btn');
    await page.reload();
    assert.equal(await theme(page), 'light');
    await checkClean('theme');
    await page.close();
  });

  test('with no choice saved, the system setting decides', async () => {
    const { page } = await setupPage(browser, server.url);
    await page.emulateMedia({ colorScheme: 'dark' });
    await page.goto(`${server.url}/about.html`);
    assert.equal(await theme(page), 'dark');
    await page.emulateMedia({ colorScheme: 'light' });
    await page.waitForFunction(() => document.documentElement.dataset.theme === 'light', null, { timeout: 3000 });
    await page.close();
  });
});

describe('trainer', () => {
  test('dark mode redraws the plot, saved images stay light, share and reset work', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.emulateMedia({ colorScheme: 'light' });
    await page.goto(`${server.url}/trainer.html?preset=blobs&model=logreg&seed=7`);
    await page.waitForSelector('#parse-status:not([hidden])');
    await page.waitForTimeout(200);
    const light = await canvasRgb(page, '#plot');
    await page.click('#theme-btn');
    const dark = await canvasRgb(page, '#plot');
    assert.ok(dark[0] + dark[1] + dark[2] < light[0] + light[1] + light[2] - 200, `plot redrawn dark (${light} -> ${dark})`);
    assert.equal(await page.$eval('#network circle', (c) => c.getAttribute('fill')).then((f) => f !== '#ffffff'), true, 'network nodes redrawn');

    // Saving in dark mode gives a light file and leaves the page dark.
    const [dl] = await Promise.all([page.waitForEvent('download'), page.click('#save-network-svg')]);
    const svg = readFileSync(await dl.path(), 'utf8');
    assert.match(svg, /fill="#ffffff"/);
    assert.doesNotMatch(svg, /#1c1d20|#e6e6e1/, 'no dark-theme colours in the saved SVG');
    const after = await canvasRgb(page, '#plot');
    assert.deepEqual(after, dark, 'page is dark again after saving');

    // Share link carries the settings.
    const url = new URL(await shareUrl(page));
    assert.equal(url.pathname, '/trainer.html');
    assert.equal(url.searchParams.get('preset'), 'blobs');
    assert.equal(url.searchParams.get('model'), 'logreg');
    assert.equal(url.searchParams.get('seed'), '7');
    await page.click('#share-btn');
    await page.waitForSelector('#flash:not([hidden])');
    assert.match(await page.textContent('#flash'), /Link copied|Copy failed/);

    // Reset returns to the bare page with the default preset.
    await Promise.all([page.waitForURL(`${server.url}/trainer.html`), page.click('#reset-btn')]);
    await page.waitForSelector('#parse-status:not([hidden])');
    assert.equal(new URL(await shareUrl(page)).searchParams.get('preset'), 'xor');
    assert.equal(await theme(page), 'dark', 'reset keeps the theme');
    await checkClean('trainer top bar');
    await page.close();
  });
});

describe('topic map', () => {
  test('share link follows the open topic or view; reset closes it and keeps marks', async () => {
    const { page, checkClean } = await setupPage(browser, server.url);
    await page.goto(`${server.url}/notes.html`);
    await page.waitForSelector('.topic-node');
    const id = await page.getAttribute('.topic-node', 'data-id');
    await page.click(`.topic-node[data-id="${id}"]`);
    await page.click('#mark-seg [data-value="solid"]');
    assert.equal(new URL(await shareUrl(page)).hash, `#${id}`);
    await page.click('#btn-close');
    await page.click('#tab-timeline');
    assert.equal(new URL(await shareUrl(page)).hash, '#timeline');

    await page.click('#reset-btn');
    assert.equal(await page.isVisible('#topic-panel'), false);
    assert.equal(await page.getAttribute('#tab-map', 'aria-selected'), 'true');
    assert.equal(new URL(page.url()).hash, '');
    const marks = await page.evaluate(() => localStorage.getItem('ml-notes-marks-v1'));
    assert.match(marks, /solid/, 'reset leaves the marks alone');

    // Theme change redraws an open widget without errors.
    const withWidget = JSON.parse(readFileSync(`${ROOT}notes/topics.json`, 'utf8')).topics.find((t) => t.widget);
    if (withWidget) {
      await page.click(`.topic-node[data-id="${withWidget.id}"]`);
      await page.waitForSelector('.widget-canvas');
      await page.click('#theme-btn');
      await page.click('#theme-btn');
    }
    await checkClean('topic map top bar');
    await page.close();
  });
});
