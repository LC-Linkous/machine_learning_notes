// Support vector machine, trained by stochastic steps on the hinge loss.
//
// Objective per classifier:  (lambda / 2)·|w|²  +  mean over rows of  max(0, 1 − t·f(x))
// where t is +1 or −1 and lambda = 1 / (C · n). Larger C means margin violations cost more.
// Two classes: one classifier (class 1 is the +1 side). More: one classifier per class (one-vs-rest).
//
// kernel 'linear': f(x) = w·x + b, updated with plain gradient steps (learning rate lr).
// kernel 'rbf':    f(x) = (1 / (lambda·s)) · Σ_j alpha_j t_j K(x_j, x), with K(a, b) = exp(−gamma·|a − b|²).
//                  Trained with kernel Pegasos (Shalev-Shwartz et al., 2007): at step s, a row that
//                  violates the margin gets alpha_j += 1. Rows with alpha_j > 0 define the boundary.

const KERNEL_CACHE_MAX_ROWS = 1200;

export class LinearSVM {
  /** cfg: { C, lr, kernel: 'linear'|'rbf', gamma } */
  constructor(cfg, nIn, nClasses, rng) {
    this.cfg = { C: 1, lr: 0.01, kernel: 'linear', gamma: 1, ...cfg };
    this.kernel = this.cfg.kernel;
    this.trainable = true;
    this.nClasses = nClasses;
    this.binary = nClasses === 2;
    const nClf = this.binary ? 1 : nClasses;
    this.nClf = nClf;
    this.rng = rng;
    this.W = Array.from({ length: nClf }, () => new Array(nIn).fill(0));
    this.b = new Array(nClf).fill(0);
    this.nTrain = 1;
    // kernel state
    this.X = null; this.y = null; this.alpha = null; this.steps = 0; this.K = null;
  }

  /** The kernel version keeps the training rows, because predictions are sums over them. */
  setTraining(X, y) {
    this.nTrain = X.length;
    if (this.kernel !== 'rbf') return;
    this.X = X; this.y = y;
    this.alpha = Array.from({ length: this.nClf }, () => new Float64Array(X.length));
    this.steps = 0;
    this.K = null;
    if (X.length <= KERNEL_CACHE_MAX_ROWS) {
      const n = X.length;
      this.K = new Float32Array(n * n);
      for (let i = 0; i < n; i++) for (let j = i; j < n; j++) { const v = this.k(X[i], X[j]); this.K[i * n + j] = v; this.K[j * n + i] = v; }
    }
  }

  k(a, b) {
    let s = 0;
    for (let j = 0; j < a.length; j++) { const d = a[j] - b[j]; s += d * d; }
    return Math.exp(-this.cfg.gamma * s);
  }

  getState() {
    if (this.kernel === 'rbf') return { alpha: this.alpha.map((a) => Float64Array.from(a)), steps: this.steps, nTrain: this.nTrain };
    return { W: this.W.map((r) => r.slice()), b: this.b.slice(), nTrain: this.nTrain };
  }
  setState(s) {
    if (this.kernel === 'rbf') { this.alpha = s.alpha.map((a) => Float64Array.from(a)); this.steps = s.steps; this.nTrain = s.nTrain; return; }
    this.W = s.W.map((r) => r.slice()); this.b = s.b.slice(); this.nTrain = s.nTrain;
  }

  lambda() { return 1 / (this.cfg.C * this.nTrain); }

  target(yi, k) {
    return this.binary ? (yi === 1 ? 1 : -1) : (yi === k ? 1 : -1);
  }

  /** Kernel score of classifier k for a training row (uses the cached kernel matrix when there is one). */
  kernelScoreRow(k, i) {
    if (!this.steps) return 0;
    const a = this.alpha[k], n = this.nTrain;
    let s = 0;
    for (let j = 0; j < n; j++) if (a[j]) s += a[j] * this.target(this.y[j], k) * (this.K ? this.K[i * n + j] : this.k(this.X[i], this.X[j]));
    return s / (this.lambda() * this.steps);
  }

  /** Raw scores f(x), one per classifier. */
  scores(x) {
    if (this.kernel === 'rbf') {
      if (!this.steps) return new Array(this.nClf).fill(0);
      const out = new Array(this.nClf).fill(0);
      const scale = 1 / (this.lambda() * this.steps);
      for (let j = 0; j < this.nTrain; j++) {
        let kv = null;
        for (let k = 0; k < this.nClf; k++) {
          const a = this.alpha[k][j];
          if (!a) continue;
          if (kv === null) kv = this.k(this.X[j], x);
          out[k] += a * this.target(this.y[j], k) * kv;
        }
      }
      return out.map((v) => v * scale);
    }
    return this.W.map((w, k) => w.reduce((s, wj, j) => s + wj * x[j], this.b[k]));
  }

  trainEpoch(X, y) {
    this.nTrain = X.length;
    const order = Array.from({ length: X.length }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(this.rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    if (this.kernel === 'rbf') {
      if (this.X !== X) this.setTraining(X, y);
      for (const i of order) {
        this.steps++;
        for (let k = 0; k < this.nClf; k++) {
          if (this.target(y[i], k) * this.kernelScoreRow(k, i) < 1) this.alpha[k][i] += 1;
        }
      }
      return this.loss(X, y);
    }
    const lam = this.lambda(), lr = this.cfg.lr;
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

  /** |w|² for classifier k (in the kernel's feature space for RBF). */
  normSq(k) {
    if (this.kernel !== 'rbf') return this.W[k].reduce((a, w) => a + w * w, 0);
    if (!this.steps) return 0;
    const a = this.alpha[k], n = this.nTrain, idx = [];
    for (let j = 0; j < n; j++) if (a[j]) idx.push(j);
    if (idx.length > 2000) return NaN; // too costly to show; the hinge part is still reported
    let s = 0;
    for (const i of idx) for (const j of idx) {
      const kv = this.K ? this.K[i * n + j] : this.k(this.X[i], this.X[j]);
      s += a[i] * a[j] * this.target(this.y[i], k) * this.target(this.y[j], k) * kv;
    }
    const scale = 1 / (this.lambda() * this.steps);
    return s * scale * scale;
  }

  loss(X, y) {
    if (!X.length) return null;
    const lam = this.lambda();
    const isTrain = this.kernel === 'rbf' && X === this.X;
    let total = 0;
    for (let k = 0; k < this.nClf; k++) {
      let hinge = 0;
      for (let i = 0; i < X.length; i++) {
        const s = isTrain ? this.kernelScoreRow(k, i) : this.scores(X[i])[k];
        hinge += Math.max(0, 1 - this.target(y[i], k) * s);
      }
      const n2 = this.normSq(k);
      total += (Number.isFinite(n2) ? (lam / 2) * n2 : 0) + hinge / X.length;
    }
    return total / this.nClf;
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
    const isTrain = this.kernel === 'rbf' && X === this.X;
    for (let i = 0; i < X.length; i++) {
      const s = isTrain ? Array.from({ length: this.nClf }, (_, k) => this.kernelScoreRow(k, i)) : this.scores(X[i]);
      if (s.some((v, k) => this.target(y[i], k) * v <= 1 + 1e-9)) out.push(i);
    }
    return out;
  }

  /** Rows with alpha > 0: the ones the RBF boundary is built from. */
  kernelTerms() {
    if (this.kernel !== 'rbf' || !this.alpha) return 0;
    let c = 0;
    for (let j = 0; j < this.nTrain; j++) if (this.alpha.some((a) => a[j] > 0)) c++;
    return c;
  }

  marginWidth(k = 0) {
    const n = Math.sqrt(this.normSq(k));
    return n > 0 ? 2 / n : Infinity;
  }

  /** Number of values the model stores, for the comparison table. */
  paramCount() {
    return this.kernel === 'rbf' ? this.kernelTerms() * (this.X?.[0]?.length ?? 0) : this.W.length * (this.W[0].length + 1);
  }
}
