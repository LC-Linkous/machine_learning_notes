// Quick sanity checks for the hand-written models.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { makeRng, fitPCA } from '../../js/data.js';
import { NeuralNet } from '../../js/models/nn.js';
import { LogisticRegression } from '../../js/models/logreg.js';
import { LinearSVM } from '../../js/models/svm.js';
import { KNN } from '../../js/models/knn.js';

function blobs(n = 120, seed = 3) {
  const rng = makeRng(seed), X = [], y = [];
  for (let i = 0; i < n; i++) {
    const c = i % 2, s = c ? 1 : -1;
    X.push([s * 1.2 + rng.normal() * 0.5, s * 1.0 + rng.normal() * 0.5]);
    y.push(c);
  }
  return { X, y };
}
const acc = (m, X, y) => X.filter((x, i) => m.predict(x) === y[i]).length / X.length;

test('neural net backprop matches a numerical gradient', () => {
  for (const cfg of [
    { activation: 'tanh', output: 'softmax', loss: 'ce' },
    { activation: 'sigmoid', output: 'sigmoid', loss: 'mse' },
    { activation: 'leaky', output: 'softmax', loss: 'mse' },
  ]) {
    const net = new NeuralNet({ ...cfg, hidden: [3], optimizer: 'sgd', lr: 1e-3, batchSize: 1 }, 2, 3, makeRng(1));
    const x = [0.3, -0.7], yi = 2, h = 1e-6;
    const L = () => net.sampleLoss(net.forward(x).as.at(-1), yi);
    const w0 = net.layers[0].W[1][0];
    net.layers[0].W[1][0] = w0 + h; const lp = L();
    net.layers[0].W[1][0] = w0 - h; const lm = L();
    net.layers[0].W[1][0] = w0;
    const numeric = (lp - lm) / (2 * h);
    net.trainEpoch([x], [yi]);
    const analytic = (w0 - net.layers[0].W[1][0]) / 1e-3;
    assert.ok(Math.abs(numeric - analytic) < 1e-5, `${JSON.stringify(cfg)}: ${numeric} vs ${analytic}`);
  }
});

test('every model learns linearly separable blobs', () => {
  const { X, y } = blobs();
  const models = [
    new NeuralNet({ hidden: [4] }, 2, 2, makeRng(1)),
    new LogisticRegression({}, 2, 2, makeRng(1)),
    new LinearSVM({}, 2, 2, makeRng(1)),
  ];
  for (const m of models) for (let e = 0; e < 60; e++) m.trainEpoch(X, y);
  const knn = new KNN({ k: 5 }, 2, 2);
  knn.fit(X, y);
  for (const m of [...models, knn]) assert.ok(acc(m, X, y) >= 0.9, `${m.constructor.name}: ${acc(m, X, y)}`);
});

test('predictProba always returns a probability vector', () => {
  const { X, y } = blobs(40);
  const ms = [new NeuralNet({ output: 'linear' }, 2, 2, makeRng(2)), new LogisticRegression({}, 2, 2, makeRng(2)), new LinearSVM({}, 2, 2, makeRng(2)), new KNN({ k: 3 }, 2, 2)];
  ms[3].fit(X, y);
  for (const m of ms) {
    const p = m.predictProba([0.1, -0.2]);
    assert.equal(p.length, 2);
    assert.ok(p.every((v) => v >= 0 && v <= 1));
    assert.ok(Math.abs(p[0] + p[1] - 1) < 1e-9);
  }
});

test('PCA finds the direction of largest spread', () => {
  const rng = makeRng(5);
  const X = Array.from({ length: 200 }, () => { const t = rng.normal() * 3; return [t, t + rng.normal() * 0.1, rng.normal() * 0.1]; });
  const p = fitPCA(X, 2);
  assert.ok(p.explained[0] > 0.95);
  assert.ok(Math.abs(Math.abs(p.components[0][0]) - Math.SQRT1_2) < 0.05);
});
