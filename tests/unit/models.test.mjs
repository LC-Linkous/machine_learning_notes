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

test('backprop() gradients match numerical gradients for every weight', () => {
  for (const cfg of [{ activation: 'tanh', output: 'softmax', loss: 'ce' }, { activation: 'relu', output: 'sigmoid', loss: 'mse' }]) {
    const net = new NeuralNet({ ...cfg, hidden: [3, 2] }, 2, 3, makeRng(4));
    const x = [0.4, -0.9], yi = 1, h = 1e-6;
    const { as, deltas } = net.backprop(x, yi);
    const L = () => net.sampleLoss(net.forward(x).as.at(-1), yi);
    net.layers.forEach((layer, l) => layer.W.forEach((row, i) => row.forEach((w, j) => {
      row[j] = w + h; const lp = L(); row[j] = w - h; const lm = L(); row[j] = w;
      const numeric = (lp - lm) / (2 * h);
      assert.ok(Math.abs(numeric - deltas[l][i] * as[l][j]) < 1e-5, `${cfg.activation} W[${l}][${i}][${j}]`);
    })));
  }
});

test('logistic regression backprop gives prediction minus target', () => {
  const m = new LogisticRegression({}, 2, 2, makeRng(1));
  m.W = [[1, -2]]; m.b = [0.5];
  const { as, deltas } = m.backprop([0.3, 0.1], 1);
  const p = 1 / (1 + Math.exp(-(0.3 - 0.2 + 0.5)));
  assert.ok(Math.abs(as[1][0] - p) < 1e-12);
  assert.ok(Math.abs(deltas[0][0] - (p - 1)) < 1e-12);
});

test('getState/setState restore exactly the same predictions', () => {
  const { X, y } = blobs(60);
  for (const make of [() => new NeuralNet({ hidden: [4] }, 2, 2, makeRng(3)), () => new LogisticRegression({}, 2, 2, makeRng(3)), () => new LinearSVM({}, 2, 2, makeRng(3))]) {
    const m = make();
    for (let e = 0; e < 5; e++) m.trainEpoch(X, y);
    const snap = m.getState();
    const before = X.map((x) => m.predictProba(x));
    for (let e = 0; e < 5; e++) m.trainEpoch(X, y);
    const copy = make();
    copy.setState(snap);
    X.forEach((x, i) => assert.deepEqual(copy.predictProba(x), before[i]));
    snap.layers?.[0].W[0].fill(99); // the snapshot is a copy, not shared
    assert.ok(X.every((x, i) => copy.predictProba(x).every((v, k) => v === before[i][k])));
  }
});

test('RBF SVM learns circles, which a linear SVM cannot', () => {
  const rng = makeRng(9), X = [], y = [];
  for (let i = 0; i < 160; i++) {
    const c = i % 2, r = c ? rng() * 0.5 : 0.8 + rng() * 0.4, t = rng() * 2 * Math.PI;
    X.push([r * Math.cos(t), r * Math.sin(t)]); y.push(c);
  }
  const lin = new LinearSVM({}, 2, 2, makeRng(1));
  const rbf = new LinearSVM({ kernel: 'rbf', gamma: 2 }, 2, 2, makeRng(1));
  rbf.setTraining(X, y);
  for (let e = 0; e < 40; e++) { lin.trainEpoch(X, y); rbf.trainEpoch(X, y); }
  assert.ok(acc(rbf, X, y) > 0.95, `rbf ${acc(rbf, X, y)}`);
  assert.ok(acc(lin, X, y) < 0.8, `linear ${acc(lin, X, y)}`);
  assert.ok(rbf.kernelTerms() > 0 && rbf.kernelTerms() < X.length);
  // snapshots work for the kernel version too
  const snap = rbf.getState(), before = X.map((x) => rbf.predict(x));
  rbf.trainEpoch(X, y);
  rbf.setState(snap);
  assert.deepEqual(X.map((x) => rbf.predict(x)), before);
  // scores on training rows agree whether computed from the cache or directly
  for (let i = 0; i < 10; i++) assert.ok(Math.abs(rbf.kernelScoreRow(0, i) - rbf.scores(X[i])[0]) < 1e-4);
});
