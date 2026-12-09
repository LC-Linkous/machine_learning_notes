// Generated presets: repeatable, within limits, and valid CSV for the normal checks.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { generateCsv, GENERATORS } from '../../js/generate.js';
import { parseCSV, buildDataset } from '../../js/csv.js';

test('every generator makes valid CSV that passes the data checks', () => {
  for (const name of GENERATORS) {
    for (const [points, noise] of [[50, 0], [200, 0.1], [1000, 0.5]]) {
      const p = parseCSV(generateCsv(name, points, noise, 1));
      assert.equal(p.fatal, null);
      const ds = buildDataset(p, [0, 1], 2);
      assert.equal(ds.fatal, null, `${name} ${points} ${noise}`);
      assert.equal(ds.X.length, points);
      assert.deepEqual(ds.classes, ['0', '1']);
      assert.equal(ds.issues.length, 0);
    }
  }
});

test('same seed gives the same data; a different seed does not', () => {
  assert.equal(generateCsv('spiral', 200, 0.2, 7), generateCsv('spiral', 200, 0.2, 7));
  assert.notEqual(generateCsv('spiral', 200, 0.2, 7), generateCsv('spiral', 200, 0.2, 8));
});

test('noise-free XOR labels follow the XOR rule', () => {
  const rows = generateCsv('xor', 300, 0, 3).split('\n').slice(1).map((l) => l.split(',').map(Number));
  for (const [x1, x2, c] of rows) assert.equal(c, (x1 > 0) !== (x2 > 0) ? 1 : 0);
});

test('out-of-range inputs are clamped and unknown shapes refused', () => {
  assert.equal(generateCsv('blobs', 1e9, 9, 1).split('\n').length - 1, 2000);
  assert.equal(generateCsv('blobs', -5, -1, 1).split('\n').length - 1, 20);
  assert.throws(() => generateCsv('<script>', 100, 0.1, 1));
});
