// Logistic regression: a neural network with no hidden layers.
// Two classes: one sigmoid output, p(class 1) = sigmoid(w·x + b).
// Three or more: softmax over one score per class (multinomial), or one sigmoid per class (one-vs-rest).

import { softmax } from './nn.js';

const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const EPS = 1e-12;

export class LogisticRegression {
  /** cfg: { lr, batchSize, l2, multiclass: 'softmax'|'ovr', threshold } */
  constructor(cfg, nIn, nClasses, rng) {
    this.cfg = { lr: 0.1, batchSize: 16, l2: 0, multiclass: 'softmax', threshold: 0.5, ...cfg };
    this.trainable = true;
    this.nClasses = nClasses;
    this.binary = nClasses === 2;
    this.mode = this.binary ? 'binary' : this.cfg.multiclass;
    const nOut = this.binary ? 1 : nClasses;
    this.sizes = [nIn, nOut];
    this.rng = rng;
    this.W = Array.from({ length: nOut }, () => Array.from({ length: nIn }, () => rng.normal() * 0.01));
    this.b = new Array(nOut).fill(0);
  }

  scores(x) {
    return this.W.map((row, k) => row.reduce((s, w, j) => s + w * x[j], this.b[k]));
  }

  /** Output-layer activations as the network view draws them. */
  outputs(x) {
    const z = this.scores(x);
    return this.mode === 'softmax' ? softmax(z) : z.map(sigmoid);
  }

  predictProba(x) {
    const a = this.outputs(x);
    if (this.binary) return [1 - a[0], a[0]];
    if (this.mode === 'softmax') return a;
    const s = a.reduce((p, q) => p + q, 0) || 1;
    return a.map((v) => v / s);
  }

  predict(x) {
    const p = this.predictProba(x);
    if (this.binary) return p[1] >= this.cfg.threshold ? 1 : 0;
    return p.indexOf(Math.max(...p));
  }

  /** One example's forward and backward pass, in the same shape as NeuralNet.backprop. */
  backprop(x, yi) {
    const a = this.outputs(x);
    const target = this.binary ? [yi === 1 ? 1 : 0] : a.map((_, k) => (k === yi ? 1 : 0));
    return { as: [x, a], deltas: [a.map((ak, k) => ak - target[k])], loss: this.sampleLoss(x, yi) };
  }

  getState() { return { W: this.W.map((r) => r.slice()), b: this.b.slice() }; }
  setState(s) { this.W = s.W.map((r) => r.slice()); this.b = s.b.slice(); }

  sampleLoss(x, yi) {
    const a = this.outputs(x);
    if (this.binary) return yi === 1 ? -Math.log(a[0] + EPS) : -Math.log(1 - a[0] + EPS);
    if (this.mode === 'softmax') return -Math.log(a[yi] + EPS);
    return a.reduce((s, ak, k) => s - (k === yi ? Math.log(ak + EPS) : Math.log(1 - ak + EPS)), 0);
  }

  penalty() {
    if (!this.cfg.l2) return 0;
    return 0.5 * this.cfg.l2 * this.W.reduce((s, r) => s + r.reduce((t, w) => t + w * w, 0), 0);
  }

  trainEpoch(X, y) {
    const order = Array.from({ length: X.length }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(this.rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const bs = Math.max(1, Math.min(this.cfg.batchSize || X.length, X.length));
    let total = 0;
    for (let s = 0; s < order.length; s += bs) {
      const batch = order.slice(s, s + bs);
      const gW = this.W.map((r) => r.map(() => 0)), gb = this.b.map(() => 0);
      for (const i of batch) {
        const x = X[i];
        total += this.sampleLoss(x, y[i]);
        const a = this.outputs(x);
        // For sigmoid+log-loss and softmax+cross-entropy alike, dLoss/dz = a - target.
        const target = this.binary ? [y[i] === 1 ? 1 : 0] : a.map((_, k) => (k === y[i] ? 1 : 0));
        for (let k = 0; k < a.length; k++) {
          const d = a[k] - target[k];
          gb[k] += d;
          for (let j = 0; j < x.length; j++) gW[k][j] += d * x[j];
        }
      }
      const { lr, l2 } = this.cfg;
      for (let k = 0; k < this.W.length; k++) {
        for (let j = 0; j < this.W[k].length; j++) this.W[k][j] -= lr * (gW[k][j] / batch.length + l2 * this.W[k][j]);
        this.b[k] -= (lr * gb[k]) / batch.length;
      }
    }
    return total / X.length + this.penalty();
  }

  loss(X, y) {
    if (!X.length) return null;
    let s = 0;
    for (let i = 0; i < X.length; i++) s += this.sampleLoss(X[i], y[i]);
    return s / X.length + this.penalty();
  }
}
