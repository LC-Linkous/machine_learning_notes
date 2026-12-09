// Display formatting must not overstate certainty.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatProb, formatLoss, formatAccuracy } from '../../js/format.js';

test('probabilities only show 100% / 0% when exact', () => {
  assert.equal(formatProb(1, true), '100%');
  assert.equal(formatProb(0, true), '0%');
  assert.equal(formatProb(1), '>99.9%'); // softmax can round to exactly 1.0
  assert.equal(formatProb(0), '<0.1%');
  assert.equal(formatProb(0.99987), '>99.9%');
  assert.equal(formatProb(0.00013), '<0.1%');
  assert.equal(formatProb(0.9996), '>99.9%');
  assert.equal(formatProb(0.995), '99.5%');
  assert.equal(formatProb(0.6), '60%');
  assert.equal(formatProb(0.054), '5.4%');
  assert.equal(formatProb(NaN), '–');
  for (let p = 0.0001; p < 1; p += 0.0007) {
    const s = formatProb(p);
    assert.notEqual(s, '100%', `p=${p}`);
    assert.notEqual(s, '0%', `p=${p}`);
  }
});

test('small losses are not rounded to zero', () => {
  assert.equal(formatLoss(0.214), '0.214');
  assert.equal(formatLoss(0.00021), '2.1e−4');
  assert.equal(formatLoss(0), '0');
  assert.equal(formatLoss(undefined), '–');
  assert.notEqual(formatLoss(0.0004), '0.000');
});

test('accuracy never rounds a miss up to 100%', () => {
  assert.equal(formatAccuracy(1), '100%');
  assert.equal(formatAccuracy(0.999), '>99%');
  assert.equal(formatAccuracy(0.975), '98%');
  assert.equal(formatAccuracy(39 / 40), '98%');
});
