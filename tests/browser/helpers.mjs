// Shared browser-test setup: a page that records anything that looks like injected code running.

import assert from 'node:assert/strict';

/** Scripts the site itself loads. Any other script element is treated as injected. */
const OWN_SCRIPTS = ['/js/trainer.js', '/js/notes.js', '/js/site.js', '/js/theme-init.js', '/vendor/katex/katex.min.js'];

export async function setupPage(browser, serverUrl) {
  const events = { dialogs: [], csp: [], errors: [] };
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.on('dialog', (d) => { events.dialogs.push(d.message()); d.dismiss(); });
  page.on('pageerror', (e) => events.errors.push(String(e)));
  page.on('console', (m) => { if (m.type() === 'error' && !/Content Security Policy/.test(m.text())) events.errors.push(m.text()); });
  await page.exposeFunction('__reportCsp', (v) => events.csp.push(v));
  await page.addInitScript(() => {
    document.addEventListener('securitypolicyviolation', (e) => window.__reportCsp(`${e.violatedDirective} ${e.blockedURI}`));
  });
  // Any request to another host means something tried to load or send data elsewhere.
  await page.route((url) => !url.href.startsWith(serverUrl), (route) => { events.errors.push(`external request: ${route.request().url()}`); route.abort(); });

  async function checkClean(step, { allowCsp = false } = {}) {
    const state = await page.evaluate((own) => {
      const dangerous = [];
      for (const el of document.querySelectorAll('*')) {
        const tag = el.tagName.toLowerCase();
        if (['iframe', 'object', 'embed', 'img', 'frame', 'base'].includes(tag)) dangerous.push(`<${tag}>`);
        if (tag === 'meta' && !el.closest('head')) dangerous.push('<meta>');
        if (tag === 'script' && (!el.src || !own.some((p) => new URL(el.src).pathname.endsWith(p)))) dangerous.push(`<script ${el.src || 'inline'}>`);
        if (tag === 'style' && !el.closest('head')) dangerous.push('<style>');
        for (const a of el.attributes) {
          if (/^on/i.test(a.name)) dangerous.push(`${tag}[${a.name}]`);
          if (/^\s*(javascript|data|vbscript):/i.test(a.value) && ['href', 'src', 'action', 'xlink:href', 'formaction'].includes(a.name)) dangerous.push(`${tag}[${a.name}=${a.value.slice(0, 20)}]`);
        }
      }
      return { pwned: window.__pwned ?? null, dangerous };
    }, OWN_SCRIPTS);
    assert.equal(state.pwned, null, `${step}: a payload executed (${state.pwned})`);
    assert.deepEqual(state.dangerous, [], `${step}: dangerous elements in the DOM`);
    assert.deepEqual(events.dialogs, [], `${step}: a dialog opened`);
    if (!allowCsp) assert.deepEqual(events.csp, [], `${step}: something tried to run and was blocked by CSP`);
    assert.deepEqual(events.errors, [], `${step}: page errors`);
  }

  return { page, events, checkClean };
}
