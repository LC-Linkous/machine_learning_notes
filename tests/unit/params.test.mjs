// Unit tests for settings in the page address (js/params.js), used by "Try it" links.

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { parseParams, buildQuery, SPEC } from '../../js/params.js';

describe('parseParams: valid settings', () => {
  test('reads every kind of setting', () => {
    const { values, ignored } = parseParams('?preset=xor&model=nn&layers=2&neurons=4,6&act=tanh&out=softmax&loss=ce&opt=sgd&lr=0.03&batch=full&epochs=500&seed=7&split=70&shuffle=0&normalize=1&pca=1&train=1&speed=20&k=5&metric=manhattan&weight=distance&c=0.5&l2=0.01&thr=0.3&mc=ovr&from=backpropagation');
    assert.deepEqual(ignored, []);
    assert.equal(values.model, 'nn');
    assert.deepEqual(values.neurons, [4, 6]);
    assert.equal(values.layers, 2);
    assert.equal(values.shuffle, false);
    assert.equal(values.train, true);
    assert.equal(values.c, 0.5);
    assert.equal(values.from, 'backpropagation');
  });
  test('a single neuron count is repeated for every layer', () => {
    assert.deepEqual(parseParams('layers=3&neurons=5').values.neurons, [5, 5, 5]);
  });
  test('mismatched neurons and layers drops neurons', () => {
    const { values, ignored } = parseParams('layers=1&neurons=4,4');
    assert.equal(values.neurons, undefined);
    assert.ok(ignored.includes('neurons'));
  });
  test('accepts a URLSearchParams object', () => {
    assert.equal(parseParams(new URLSearchParams('model=knn')).values.model, 'knn');
  });
});

describe('parseParams: hostile or broken addresses are ignored', () => {
  const cases = {
    'script in an enum': 'model=<script>alert(1)</script>',
    'path traversal preset': 'preset=../../etc/passwd',
    'preset with extension': 'preset=xor.csv',
    'javascript: in from': 'from=javascript:alert(1)',
    'html in from': 'from=<img src=x onerror=alert(1)>',
    'uppercase / dots in from': 'from=Back.Prop',
    'hex number': 'epochs=0x10',
    'exponent number': 'c=1e2',
    'negative number': 'seed=-1',
    'number out of range': 'layers=99',
    'step not respected': 'split=72',
    'float where int expected': 'k=2.5',
    'Infinity': 'c=Infinity',
    'NaN': 'thr=NaN',
    'too many neurons': 'neurons=1,2,3,4,5',
    'neuron out of range': 'neurons=4,99',
    'bool other than 0/1': 'train=true',
    'empty value': 'model=',
    'very long value': `from=${'a'.repeat(500)}`,
    'lr not in list': 'lr=0.5',
    'unknown key': 'eval=alert(1)',
    '__proto__ key': '__proto__=x',
    'constructor key': 'constructor=x',
    'encoded script': 'model=%3Cscript%3E',
    'whitespace around value': 'model=%20nn%20',
    'unknown kernel': 'kernel=poly',
    'gamma too large': 'gamma=999',
    'patience too small': 'patience=1',
    'points not a step of 50': 'points=125',
    'noise out of range': 'noise=0.9',
  };
  for (const [name, q] of Object.entries(cases)) {
    test(name, () => {
      const { values, ignored } = parseParams(q);
      assert.deepEqual(Object.keys(values), [], `${q} should give no values`);
      assert.ok(ignored.length >= 1);
    });
  }

  test('the first value wins when a key repeats', () => {
    assert.equal(parseParams('model=nn&model=knn').values.model, 'nn');
  });
  test('values object has no prototype to pollute', () => {
    const { values } = parseParams('__proto__[polluted]=1&model=nn');
    assert.equal(Object.getPrototypeOf(values), null);
    assert.equal({}.polluted, undefined);
  });
  test('stops reading after too many settings', () => {
    const q = Array.from({ length: 200 }, (_, i) => `x${i}=1`).join('&');
    assert.ok(parseParams(q).ignored.includes('(too many settings)'));
  });
  test('every SPEC entry rejects a script payload', () => {
    for (const key of Object.keys(SPEC)) {
      assert.equal(parseParams(`${key}=${encodeURIComponent('<script>alert(1)</script>')}`).values[key], undefined, key);
    }
  });
});

describe('buildQuery', () => {
  test('round-trips through parseParams', () => {
    const settings = { preset: 'spiral', model: 'nn', layers: 2, neurons: [10, 10], train: true, epochs: 1000, from: 'neural-networks' };
    const { values, ignored } = parseParams(buildQuery(settings));
    assert.deepEqual(ignored, []);
    assert.deepEqual({ ...values }, settings);
  });
  test('drops unknown keys and invalid values', () => {
    const q = buildQuery({ model: 'nn', evil: '<script>', preset: '../x', k: 999, from: 'Bad Slug' });
    assert.equal(q, 'model=nn');
  });
  test('output is URL-encoded and contains no markup', () => {
    const q = buildQuery({ model: 'nn', neurons: [4, 4], layers: 2 });
    assert.doesNotMatch(q, /[<>"' ]/);
  });
});
