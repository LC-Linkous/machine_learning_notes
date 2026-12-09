// Checks the notes content (notes/topics.json, notes/timeline.json):
// structure, links between topics, "Try it" settings, and that every equation renders in KaTeX.

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { parseParams, buildQuery } from '../../js/params.js';

const ROOT = new URL('../..', import.meta.url);
const read = (p) => JSON.parse(readFileSync(new URL(p, ROOT), 'utf8'));
const topics = read('notes/topics.json');
const timeline = read('notes/timeline.json');
// katex.min.js is a UMD bundle; the repo's package.json says "type": "module", so load it in a sandbox
// with a CommonJS-style module object instead of require().
const katex = (() => {
  const mod = { exports: {} };
  vm.runInNewContext(readFileSync(new URL('vendor/katex/katex.min.js', ROOT), 'utf8'), { module: mod, exports: mod.exports });
  return mod.exports.default ?? mod.exports;
})();

const SLUG = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const ids = new Set(topics.topics.map((t) => t.id));
const isText = (s, max) => typeof s === 'string' && s.trim().length > 0 && s.length <= max;

describe('topics.json', () => {
  test('stages and topics are well-formed', () => {
    const stageIds = new Set(topics.stages.map((s) => s.id));
    assert.equal(stageIds.size, topics.stages.length, 'duplicate stage id');
    assert.equal(ids.size, topics.topics.length, 'duplicate topic id');
    for (const t of topics.topics) {
      assert.match(t.id, SLUG, `bad id ${t.id}`);
      assert.ok(t.id.length <= 40, `id too long: ${t.id}`);
      assert.ok(stageIds.has(t.stage), `${t.id}: unknown stage ${t.stage}`);
      assert.ok(isText(t.title, 80), `${t.id}: title`);
      assert.ok(isText(t.summary, 600), `${t.id}: summary`);
      for (const p of t.points ?? []) assert.ok(isText(p, 300), `${t.id}: point`);
      for (const r of t.requires) assert.ok(ids.has(r), `${t.id}: requires unknown topic ${r}`);
    }
  });

  test('"builds on" links have no cycles', () => {
    const byId = new Map(topics.topics.map((t) => [t.id, t]));
    const visiting = new Set(), done = new Set();
    const visit = (id, path) => {
      assert.ok(!visiting.has(id), `cycle: ${[...path, id].join(' → ')}`);
      if (done.has(id)) return;
      visiting.add(id);
      for (const r of byId.get(id).requires) visit(r, [...path, id]);
      visiting.delete(id); done.add(id);
    };
    for (const id of ids) visit(id, []);
  });

  test('every "Try it" link uses only valid trainer settings', () => {
    for (const t of topics.topics) {
      for (const item of t.tryIt) {
        assert.ok(isText(item.label, 60), `${t.id}: try-it label`);
        const q = buildQuery({ ...item.settings, from: t.id });
        const { values, ignored } = parseParams(q);
        assert.deepEqual(ignored, [], `${t.id} "${item.label}": settings dropped`);
        for (const key of Object.keys(item.settings)) assert.ok(key in values, `${t.id} "${item.label}": ${key} not accepted`);
        assert.ok(values.preset, `${t.id} "${item.label}": needs a preset`);
      }
    }
  });

  test('self-check questions and predict-before prompts are well-formed', () => {
    const KNOWN_WIDGETS = ['activations', 'gradient-descent'];
    for (const t of topics.topics) {
      for (const q of t.quiz ?? []) {
        assert.ok(isText(q.q, 200), `${t.id}: question text`);
        assert.ok(Array.isArray(q.options) && q.options.length >= 2 && q.options.length <= 5, `${t.id}: options`);
        q.options.forEach((o) => assert.ok(isText(o, 160), `${t.id}: option`));
        assert.ok(Number.isInteger(q.answer) && q.answer >= 0 && q.answer < q.options.length, `${t.id}: answer index`);
        assert.equal(new Set(q.options).size, q.options.length, `${t.id}: duplicate options`);
        assert.ok(isText(q.explain, 300), `${t.id}: explanation`);
      }
      for (const item of t.tryIt) {
        if (!item.ask) continue;
        const a = item.ask;
        assert.ok(isText(a.question, 200) && isText(a.explain, 300), `${t.id}: ask text`);
        assert.ok(Number.isInteger(a.answer) && a.answer >= 0 && a.answer < a.options.length, `${t.id}: ask answer index`);
      }
      if (t.widget) assert.ok(KNOWN_WIDGETS.includes(t.widget), `${t.id}: unknown widget ${t.widget}`);
    }
  });

  test('every topic has at least two self-check questions', () => {
    for (const t of topics.topics) assert.ok((t.quiz ?? []).length >= 2, t.id);
  });

  test('every equation renders in KaTeX with trust off', () => {
    for (const t of topics.topics) {
      for (const eq of t.equations) {
        assert.ok(isText(eq.tex, 400), `${t.id}: equation text`);
        assert.doesNotThrow(() => katex.renderToString(eq.tex, { displayMode: true, throwOnError: true, trust: false, strict: 'error' }), `${t.id}: ${eq.tex}`);
      }
    }
  });

  test('KaTeX refuses link and HTML commands with trust off', () => {
    for (const tex of [String.raw`\href{javascript:alert(1)}{x}`, String.raw`\url{javascript:alert(1)}`, String.raw`\htmlClass{x}{y}`, String.raw`\htmlData{onload=x}{y}`, String.raw`\includegraphics{x.png}`]) {
      const html = katex.renderToString(tex, { throwOnError: false, trust: false });
      assert.doesNotMatch(html, /<a\s|\shref=|<img|\sdata-[a-z]+=|\son[a-z]+=/i, tex); // the TeX source itself may be echoed as text
    }
  });
});

describe('timeline.json', () => {
  test('events are well-formed and point at real topics', () => {
    assert.ok(timeline.events.length > 0);
    for (const ev of timeline.events) {
      assert.ok(Number.isInteger(ev.year) && ev.year > 1500 && ev.year <= new Date().getFullYear(), `bad year ${ev.year}`);
      assert.ok(isText(ev.title, 100), `${ev.year}: title`);
      assert.ok(isText(ev.who, 120), `${ev.year}: who`);
      assert.ok(isText(ev.note, 300), `${ev.year}: note`);
      if (ev.topic) assert.ok(ids.has(ev.topic), `${ev.year} ${ev.title}: unknown topic ${ev.topic}`);
    }
  });
});
