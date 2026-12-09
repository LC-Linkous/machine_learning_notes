// Browser tests: load hostile CSV data into the real page and check that nothing executes.
//
// Every payload, if it ever ran, would set window.__pwned, open a dialog, or trip the page's
// Content Security Policy. After each step the test checks all three, and also scans the DOM for
// elements or attributes that could run code (script/iframe/object/img, on* handlers, javascript: URLs).
//
// Run with: npm run test:browser   (set CHROMIUM_PATH to use an already-installed Chromium)

import { test, before, after, describe } from 'node:test';
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
import { serve } from './serve.mjs';

const ROOT = new URL('../..', import.meta.url).pathname;

const PAYLOADS = [
  '<script>window.__pwned="script"</script>',
  '<img src=x onerror="window.__pwned=\'img\'">',
  '<svg onload="window.__pwned=\'svg\'">',
  '"><iframe srcdoc="<script>parent.__pwned=1</script>">',
  'javascript:window.__pwned="js-url"',
  '<a href="javascript:window.__pwned=1">x</a>',
  '{{constructor.constructor("window.__pwned=1")()}}',
  '${window.__pwned="template"}',
  '<style>@import "http://evil.example/x.css"</style>',
  '=HYPERLINK("http://evil.example","x")',
];
const q = (s) => `"${s.replace(/"/g, '""')}"`;

/** CSV with hostile header names and labels (4 classes), numeric features, plus hostile rows that should be skipped. */
function hostileCsv() {
  const header = [PAYLOADS[1], PAYLOADS[2], PAYLOADS[3], PAYLOADS[0]].map(q).join(',');
  const labels = [PAYLOADS[0], PAYLOADS[1], PAYLOADS[6], PAYLOADS[9]];
  const body = Array.from({ length: 60 }, (_, i) => {
    const c = i % labels.length;
    return `${(c + Math.sin(i)).toFixed(3)},${(c * 0.5 + Math.cos(i)).toFixed(3)},${((i * 7) % 11) / 10},${q(labels[c])}`;
  });
  const bad = PAYLOADS.map((p) => `${q(p)},1,2,${q(labels[0])}`);
  return [header, ...body, ...bad].join('\n');
}

let server, browser, page;
const events = { dialogs: [], csp: [], errors: [] };

async function checkClean(step) {
  const state = await page.evaluate(() => {
    const dangerous = [];
    for (const el of document.querySelectorAll('*')) {
      const tag = el.tagName.toLowerCase();
      if (['iframe', 'object', 'embed', 'img', 'frame', 'base', 'meta'].includes(tag) && !el.closest('head')) dangerous.push(`<${tag}>`);
      if (tag === 'script' && el.src && !el.src.endsWith('/js/trainer.js')) dangerous.push('<script>');
      if (tag === 'script' && !el.src) dangerous.push('inline <script>');
      if (tag === 'style' && !el.closest('head')) dangerous.push('<style>');
      for (const a of el.attributes) {
        if (/^on/i.test(a.name)) dangerous.push(`${tag}[${a.name}]`);
        if (/^\s*javascript:/i.test(a.value) && ['href', 'src', 'action', 'xlink:href', 'formaction'].includes(a.name)) dangerous.push(`${tag}[${a.name}=javascript:]`);
      }
    }
    return { pwned: window.__pwned ?? null, dangerous };
  });
  assert.equal(state.pwned, null, `${step}: a payload executed (${state.pwned})`);
  assert.deepEqual(state.dangerous, [], `${step}: dangerous elements in the DOM`);
  assert.deepEqual(events.dialogs, [], `${step}: a dialog opened`);
  assert.deepEqual(events.csp, [], `${step}: something tried to run and was blocked by CSP`);
  assert.deepEqual(events.errors, [], `${step}: page errors`);
}

async function useText(text) {
  await page.click('#tab-paste');
  await page.fill('#csv-input', text);
  await page.click('#btn-use-text');
  await page.waitForTimeout(150);
}

before(async () => {
  server = await serve(ROOT);
  browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
  page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.on('dialog', (d) => { events.dialogs.push(d.message()); d.dismiss(); });
  page.on('pageerror', (e) => events.errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error' && !/Content Security Policy/.test(m.text())) events.errors.push(m.text()); });
  await page.exposeFunction('__reportCsp', (v) => events.csp.push(v));
  await page.addInitScript(() => {
    document.addEventListener('securitypolicyviolation', (e) => window.__reportCsp(`${e.violatedDirective} ${e.blockedURI}`));
  });
  // Any request to another host means a payload tried to load something.
  await page.route((url) => !url.href.startsWith(server.url), (route) => { events.errors.push(`external request: ${route.request().url()}`); route.abort(); });
  await page.goto(`${server.url}/trainer.html`);
  await page.waitForSelector('#parse-status:not([hidden])');
});

after(async () => {
  await browser?.close();
  await server?.close();
});

describe('hostile CSV in the Model Trainer', () => {
  test('page loads clean', async () => { await checkClean('initial load'); });

  test('pasted hostile data is shown as text and nothing runs', async () => {
    await useText(hostileCsv());
    await checkClean('after paste');
    const status = await page.textContent('#parse-status');
    assert.match(status, /kept 60/);
    // Hostile rows are reported, with the hostile header name quoted as plain text.
    assert.ok(status.includes('is not a number'));
    // Payload text is visible as text somewhere (feature chips, legend).
    const text = await page.textContent('body');
    assert.ok(text.includes('<img src=x'), 'header payload should appear as literal text');
    assert.ok(text.includes('<script>window.__pwned'), 'label payload should appear as literal text');
  });

  test('every view that shows column names or labels stays inert', async () => {
    await page.click('#tab-table');
    await checkClean('table tab');
    await page.click('#parse-status .link-btn').catch(() => {});
    await checkClean('all issues listed');

    for (const model of ['nn', 'logreg', 'svm', 'knn']) {
      await page.click(`#model-seg [data-value="${model}"]`);
      if (model !== 'knn') {
        await page.click('#btn-step');
        await page.click('#btn-step');
      }
      for (let i = 0; i < 3; i++) {
        await page.click('#btn-predict');
        await page.waitForTimeout(model === 'nn' || model === 'logreg' ? 700 : 100);
      }
      await checkClean(`model ${model} after training and predicting`);
    }

    await page.click('#pca-toggle');
    await checkClean('PCA view');
    await page.click('#pca-toggle');
    await page.locator('#axes-boxes input').nth(2).click();
    await checkClean('axes changed');

    await page.selectOption('#target-col', { index: 0 });
    await checkClean('label column changed to a hostile-named column');
  });

  test('uploaded hostile file behaves the same as pasted data', async () => {
    await page.setInputFiles('#file-input', { name: '<img src=x onerror=alert(1)>.csv', mimeType: 'text/csv', buffer: Buffer.from(hostileCsv()) });
    await page.waitForTimeout(200);
    await checkClean('after upload');
    assert.match(await page.textContent('#parse-status'), /kept 60/);
  });

  test('binary and oversized uploads are refused without breaking the page', async () => {
    const png = Buffer.from('89504e470d0a1a0a0000000d4948445200000001000000010806000000', 'hex');
    await page.setInputFiles('#file-input', { name: 'x.png', mimeType: 'image/png', buffer: png });
    await page.waitForTimeout(150);
    assert.match(await page.textContent('#parse-status'), /Could not use this data/);

    await page.setInputFiles('#file-input', { name: 'big.csv', mimeType: 'text/csv', buffer: Buffer.alloc(1_200_000, 'a') });
    await page.waitForTimeout(150);
    assert.match(await page.textContent('#parse-status'), /limit is 1 MB/);
    await checkClean('after refused uploads');

    // The page still works afterwards.
    await page.click('#tab-presets');
    await page.click('[data-preset="blobs"]');
    await page.waitForTimeout(300);
    assert.match(await page.textContent('#parse-status'), /kept 200/);
    await checkClean('after loading a preset');
  });

  test('the CSP blocks injected inline script even if a future bug let markup through', async () => {
    // Simulates a regression: write markup straight into the page and confirm CSP stops it.
    await page.evaluate(() => {
      const div = document.createElement('div');
      div.setAttribute('id', 'csp-probe');
      document.body.appendChild(div);
      const s = document.createElement('script');
      s.textContent = 'window.__pwned = "inline"';
      div.appendChild(s);
      const img = document.createElement('img');
      img.setAttribute('src', 'data:,x');
      img.setAttribute('onerror', 'window.__pwned = "handler"');
      div.appendChild(img);
    });
    await page.waitForTimeout(200);
    assert.equal(await page.evaluate(() => window.__pwned ?? null), null, 'CSP should block inline script and handlers');
    assert.ok(events.csp.length >= 1, 'expected the CSP to report the blocked inline code');
    await page.evaluate(() => document.getElementById('csp-probe').remove());
    events.csp.length = 0;
  });
});
