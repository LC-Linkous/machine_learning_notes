// Linear support vector machine trained with stochastic gradient steps on the hinge loss.
//
// Objective per classifier:  (lambda / 2)·|w|²  +  mean over rows of  max(0, 1 − t·(w·x + b))
// where t is +1 or −1 and lambda = 1 / (C · n). Larger C means margin violations cost more.
// Two classes: one classifier (class 1 is the +1 side). More: one classifier per class (one-vs-rest).

export class LinearSVM {
  /** cfg: { C, lr } */
  constructor(cfg, nIn, nClasses, rng) {
    this.cfg = { C: 1, lr: 0.01, ...cfg };
    this.trainable = true;
    this.nClasses = nClasses;
    this.binary = nClasses === 2;
    const nClf = this.binary ? 1 : nClasses;
    this.rng = rng;
    this.W = Array.from({ length: nClf }, () => new Array(nIn).fill(0));
    this.b = new Array(nClf).fill(0);
    this.nTrain = 1;
  }

  lambda() { return 1 / (this.cfg.C * this.nTrain); }

  /** Raw scores w·x + b, one per classifier. */
  scores(x) {
    return this.W.map((w, k) => w.reduce((s, wj, j) => s + wj * x[j], this.b[k]));
  }

  target(yi, k) {
    return this.binary ? (yi === 1 ? 1 : -1) : (yi === k ? 1 : -1);
  }

  trainEpoch(X, y) {
    this.nTrain = X.length;
    const lam = this.lambda(), lr = this.cfg.lr;
    const order = Array.from({ length: X.length }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(this.rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    for (const i of order) {
      const x = X[i];
      for (let k = 0; k < this.W.length; k++) {
        const t = this.target(y[i], k);
        const w = this.W[k];
        const margin = t * (w.reduce((s, wj, j) => s + wj * x[j], this.b[k]));
        for (let j = 0; j < w.length; j++) w[j] -= lr * (lam * w[j] - (margin < 1 ? t * x[j] : 0));
        if (margin < 1) this.b[k] += lr * t;
      }
    }
    return this.loss(X, y);
  }

  loss(X, y) {
    if (!X.length) return null;
    const lam = this.lambda();
    let total = 0;
    for (let k = 0; k < this.W.length; k++) {
      let hinge = 0;
      for (let i = 0; i < X.length; i++) {
        const s = this.W[k].reduce((a, wj, j) => a + wj * X[i][j], this.b[k]);
        hinge += Math.max(0, 1 - this.target(y[i], k) * s);
      }
      total += (lam / 2) * this.W[k].reduce((a, w) => a + w * w, 0) + hinge / X.length;
    }
    return total / this.W.length;
  }

  predict(x) {
    const s = this.scores(x);
    if (this.binary) return s[0] >= 0 ? 1 : 0;
    return s.indexOf(Math.max(...s));
  }

  /** SVMs give scores, not probabilities. This squashes scores so the shared UI can still rank classes. */
  predictProba(x) {
    const s = this.scores(x);
    if (this.binary) { const p = 1 / (1 + Math.exp(-2 * s[0])); return [1 - p, p]; }
    const m = Math.max(...s), e = s.map((v) => Math.exp(2 * (v - m))), z = e.reduce((a, b) => a + b, 0);
    return e.map((v) => v / z);
  }

  /** Training rows on or inside the margin (t·score <= 1) for any classifier. */
  supportVectors(X, y) {
    const out = [];
    for (let i = 0; i < X.length; i++) {
      const s = this.scores(X[i]);
      if (s.some((v, k) => this.target(y[i], k) * v <= 1 + 1e-9)) out.push(i);
    }
    return out;
  }

  marginWidth(k = 0) {
    const n = Math.hypot(...this.W[k]);
    return n > 0 ? 2 / n : Infinity;
  }
}
