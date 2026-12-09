// Progress codes: round-trip, and strict refusal of anything else.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { encodeProgress, decodeProgress, topicCheck } from '../../js/progress-code.js';

const ids = ['what-is-ml', 'data-and-splits', 'loss-functions', 'backpropagation', 'knn'];

test('round-trips marks', () => {
  const marks = { 'what-is-ml': 'solid', 'loss-functions': 'shaky', knn: 'okay' };
  const code = encodeProgress(ids, marks);
  assert.match(code, /^ML1-[0-9a-f]{4}-30102$/);
  assert.deepEqual(decodeProgress(ids, code).marks, marks);
  assert.deepEqual(decodeProgress(ids, `  ${code} \n`).marks, marks); // surrounding spaces are fine
});

test('a code for a different topic list is refused', () => {
  const code = encodeProgress(ids, { knn: 'solid' });
  assert.match(decodeProgress([...ids, 'pca'], code).error, /different version/);
  assert.match(decodeProgress(ids.slice().reverse(), code).error, /different version/);
  assert.notEqual(topicCheck(ids), topicCheck(['other']));
});

test('malformed or hostile codes are refused, never partly applied', () => {
  const good = encodeProgress(ids, {});
  for (const bad of [
    '', 'hello', 'ML2-0000-00000', `${good}0`, good.replace(/-0/, '-4'), good.replace('ML1', 'ml1'),
    '<script>alert(1)</script>', `ML1-${topicCheck(ids)}-0<img src=x onerror=alert(1)>`, 'ML1-zzzz-00000',
    `ML1-${topicCheck(ids)}-${'3'.repeat(500)}`, null, undefined, 12345, { toString: () => good },
  ]) {
    const r = decodeProgress(ids, bad);
    assert.ok(r.error && !r.marks, `should refuse ${String(bad).slice(0, 40)}`);
  }
});
