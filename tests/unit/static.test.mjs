// Static checks that guard against the usual ways user data ends up executed:
// HTML-string APIs, eval-like calls, inline handlers, and a missing Content Security Policy.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

const ROOT = new URL('../..', import.meta.url).pathname;

function walk(dir, ext) {
  return readdirSync(dir).flatMap((name) => {
    const p = join(dir, name);
    if (statSync(p).isDirectory()) return name === 'node_modules' || name.startsWith('.') || name === 'tests' ? [] : walk(p, ext);
    return p.endsWith(ext) ? [p] : [];
  });
}
const strip = (src) => src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/^\s*\/\/.*$/gm, '');

const BANNED_JS = [
  [/\.innerHTML\b/, 'innerHTML'],
  [/\.outerHTML\b/, 'outerHTML'],
  [/insertAdjacentHTML/, 'insertAdjacentHTML'],
  [/document\.write/, 'document.write'],
  [/\beval\s*\(/, 'eval()'],
  [/\bnew\s+Function\s*\(/, 'new Function()'],
  [/setTimeout\s*\(\s*['"`]/, 'setTimeout with a string'],
  [/setInterval\s*\(\s*['"`]/, 'setInterval with a string'],
  [/createContextualFragment/, 'createContextualFragment'],
  [/DOMParser/, 'DOMParser'],
  [/setAttribute\(\s*['"`]on/i, 'setAttribute("on…")'],
  [/setAttribute\(\s*['"`](href|src|srcdoc|style)['"`]/i, 'setAttribute on href/src/srcdoc/style'],
  [/\.srcdoc\s*=/, 'srcdoc'],
  [/renderToString/, 'katex.renderToString (returns an HTML string; use katex.render)'],
  [/trust\s*:\s*true/, 'KaTeX trust: true'],
];

test('site JavaScript never uses HTML-string or eval-style APIs', () => {
  const files = walk(join(ROOT, 'js'), '.js');
  assert.ok(files.length >= 10, 'expected to find the site JS files');
  const hits = [];
  for (const f of files) {
    const src = strip(readFileSync(f, 'utf8'));
    for (const [re, name] of BANNED_JS) if (re.test(src)) hits.push(`${relative(ROOT, f)}: ${name}`);
  }
  assert.deepEqual(hits, []);
});

for (const page of ['trainer.html', 'notes.html', 'index.html', 'about.html']) {
  test(`${page} has a strict Content Security Policy`, () => {
    const html = readFileSync(join(ROOT, page), 'utf8');
    const m = html.match(/<meta http-equiv="Content-Security-Policy" content="([^"]+)"/);
    assert.ok(m, 'CSP meta tag missing');
    const csp = Object.fromEntries(m[1].split(';').map((d) => d.trim().split(/\s+/)).map(([k, ...v]) => [k, v]));
    const scripts = csp['script-src'] ?? csp['default-src'];
    assert.deepEqual(scripts, ["'self'"], 'scripts must come from this site only');
    for (const bad of ["'unsafe-inline'", "'unsafe-eval'", '*', 'data:', 'blob:']) {
      assert.ok(!m[1].includes(bad) || (bad === 'data:' && /img-src[^;]*data:/.test(m[1]) && !/script-src[^;]*data:/.test(m[1])), `CSP must not allow ${bad} for scripts`);
    }
    assert.deepEqual(csp['object-src'], ["'none'"]);
    assert.deepEqual(csp['base-uri'], ["'none'"]);
  });

  test(`${page} has no inline scripts or inline event handlers`, () => {
    const html = readFileSync(join(ROOT, page), 'utf8');
    const scripts = [...html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)];
    for (const [, attrs, body] of scripts) {
      assert.match(attrs, /\bsrc=/, 'every script must load from a file');
      assert.equal(body.trim(), '', 'no inline script bodies');
    }
    assert.doesNotMatch(html, /\son[a-z]+\s*=/i, 'no onclick= style attributes');
    assert.doesNotMatch(html, /javascript:/i);
  });
}
