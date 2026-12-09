// A small fully connected neural network, written out by hand so every step is visible.
//
// Shared model interface (all four models follow it):
//   trainable            true if trainEpoch does anything
//   trainEpoch(X, y)     one pass over the training rows, returns the average training loss
//   loss(X, y)           average loss on any rows (null if the model has no loss)
//   predictProba(x)      array of class scores that sum to 1
//   predict(x)           index of the most likely class

const ACT = {
  relu: { f: (z) => (z > 0 ? z : 0), df: (z) => (z > 0 ? 1 : 0) },
  leaky: { f: (z) => (z > 0 ? z : 0.01 * z), df: (z) => (z > 0 ? 1 : 0.01) },
  tanh: { f: Math.tanh, df: (z) => 1 - Math.tanh(z) ** 2 },
  sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), df: (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); } },
};

export function softmax(z) {
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const EPS = 1e-12;

export class NeuralNet {
  /**
   * cfg: { hidden: [4, 4], activation: 'relu'|'tanh'|'sigmoid'|'leaky',
   *        output: 'softmax'|'sigmoid'|'linear', loss: 'ce'|'mse',
   *        lr, optimizer: 'sgd'|'adam', batchSize, l2 }
   */
  constructor(cfg, nIn, nClasses, rng) {
    this.cfg = { hidden: [4, 4], activation: 'relu', output: 'softmax', loss: 'ce', lr: 0.03, optimizer: 'adam', batchSize: 16, l2: 0, ...cfg };
    if (this.cfg.output === 'linear') this.cfg.loss = 'mse'; // cross-entropy needs probabilities
    this.trainable = true;
    this.sizes = [nIn, ...this.cfg.hidden, nClasses];
    this.nClasses = nClasses;
    this.rng = rng;
    this.layers = [];
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const nI = this.sizes[l], nO = this.sizes[l + 1];
      const isOut = l === this.sizes.length - 2;
      const he = !isOut && (this.cfg.activation === 'relu' || this.cfg.activation === 'leaky');
      const scale = Math.sqrt((he ? 2 : 1) / nI);
      this.layers.push({
        W: Array.from({ length: nO }, () => Array.from({ length: nI }, () => rng.normal() * scale)),
        b: new Array(nO).fill(0),
      });
    }
    this.t = 0;
    this.m = this.layers.map((L) => ({ W: L.W.map((r) => r.map(() => 0)), b: L.b.map(() => 0) }));
    this.v = this.layers.map((L) => ({ W: L.W.map((r) => r.map(() => 0)), b: L.b.map(() => 0) }));
  }

  /** Forward pass. Returns { zs, as }: pre-activations and activations for every layer (as[0] is the input). */
  forward(x) {
    const zs = [], as = [x];
    let a = x;
    this.layers.forEach((L, l) => {
      const z = L.W.map((row, i) => row.reduce((s, w, j) => s + w * a[j], L.b[i]));
      const isOut = l === this.layers.length - 1;
      if (!isOut) a = z.map(ACT[this.cfg.activation].f);
      else if (this.cfg.output === 'softmax') a = softmax(z);
      else if (this.cfg.output === 'sigmoid') a = z.map(sigmoid);
      else a = z.slice();
      zs.push(z); as.push(a);
    });
    return { zs, as };
  }

  sampleLoss(out, yi) {
    const K = out.length;
    if (this.cfg.loss === 'ce') {
      if (this.cfg.output === 'softmax') return -Math.log(out[yi] + EPS);
      let s = 0;
      for (let k = 0; k < K; k++) s -= k === yi ? Math.log(out[k] + EPS) : Math.log(1 - out[k] + EPS);
      return s;
    }
    let s = 0;
    for (let k = 0; k < K; k++) s += (out[k] - (k === yi ? 1 : 0)) ** 2;
    return s / K;
  }

  /** Gradient of the loss with respect to the output layer's pre-activation z. */
  outputDelta(z, a, yi) {
    const K = a.length;
    const t = (k) => (k === yi ? 1 : 0);
    if (this.cfg.loss === 'ce') return a.map((ak, k) => ak - t(k)); // softmax+CE and sigmoid+BCE both simplify to a - t
    const g = a.map((ak, k) => (2 * (ak - t(k))) / K); // dL/da for MSE
    if (this.cfg.output === 'linear') return g;
    if (this.cfg.output === 'sigmoid') return g.map((gk, k) => gk * a[k] * (1 - a[k]));
    const dot = g.reduce((s, gk, k) => s + gk * a[k], 0); // softmax Jacobian
    return a.map((ak, k) => ak * (g[k] - dot));
  }

  /**
   * Forward and backward pass for one example. Returns the activations (as), pre-activations (zs),
   * the error signal for every layer (deltas[l] belongs to the outputs of layer l), and the loss.
   * The gradient for weight W[l][i][j] is deltas[l][i] * as[l][j]; for bias b[l][i] it is deltas[l][i].
   */
  backprop(x, yi) {
    const { zs, as } = this.forward(x);
    const last = as.length - 1;
    const loss = this.sampleLoss(as[last], yi);
    const deltas = new Array(this.layers.length);
    let delta = this.outputDelta(zs[zs.length - 1], as[last], yi);
    const dfn = ACT[this.cfg.activation].df;
    for (let l = this.layers.length - 1; l >= 0; l--) {
      deltas[l] = delta;
      if (l > 0) {
        const L = this.layers[l], aPrev = as[l];
        const next = new Array(aPrev.length).fill(0);
        for (let j = 0; j < aPrev.length; j++) {
          let s = 0;
          for (let i = 0; i < L.W.length; i++) s += L.W[i][j] * delta[i];
          next[j] = s * dfn(zs[l - 1][j]);
        }
        delta = next;
      }
    }
    return { zs, as, deltas, loss };
  }

  trainEpoch(X, y) {
    const order = Array.from({ length: X.length }, (_, i) => i);
    for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(this.rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
    const bs = Math.max(1, Math.min(this.cfg.batchSize || X.length, X.length));
    let total = 0;
    for (let start = 0; start < order.length; start += bs) {
      const batch = order.slice(start, start + bs);
      const gW = this.layers.map((L) => L.W.map((r) => r.map(() => 0)));
      const gb = this.layers.map((L) => L.b.map(() => 0));
      for (const idx of batch) {
        const { as, deltas, loss } = this.backprop(X[idx], y[idx]);
        total += loss;
        this.layers.forEach((L, l) => {
          const d = deltas[l], aPrev = as[l];
          for (let i = 0; i < L.W.length; i++) {
            gb[l][i] += d[i];
            for (let j = 0; j < aPrev.length; j++) gW[l][i][j] += d[i] * aPrev[j];
          }
        });
      }
      this.applyGradients(gW, gb, batch.length);
    }
    return total / X.length + this.l2Penalty();
  }

  /** Copy of the weights and biases (enough to predict; used for replay and to mirror a worker). */
  getState() {
    return { layers: this.layers.map((L) => ({ W: L.W.map((r) => r.slice()), b: L.b.slice() })) };
  }

  setState(state) {
    this.layers = state.layers.map((L) => ({ W: L.W.map((r) => r.slice()), b: L.b.slice() }));
  }

  l2Penalty() {
    if (!this.cfg.l2) return 0;
    let s = 0;
    for (const L of this.layers) for (const r of L.W) for (const w of r) s += w * w;
    return 0.5 * this.cfg.l2 * s;
  }

  applyGradients(gW, gb, n) {
    const { lr, optimizer, l2 } = this.cfg;
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const step = (g, l, key, i, j) => {
      if (optimizer !== 'adam') return lr * g;
      const m = this.m[l][key], v = this.v[l][key];
      if (j === undefined) {
        m[i] = b1 * m[i] + (1 - b1) * g; v[i] = b2 * v[i] + (1 - b2) * g * g;
        return (lr * (m[i] / (1 - b1 ** this.t))) / (Math.sqrt(v[i] / (1 - b2 ** this.t)) + eps);
      }
      m[i][j] = b1 * m[i][j] + (1 - b1) * g; v[i][j] = b2 * v[i][j] + (1 - b2) * g * g;
      return (lr * (m[i][j] / (1 - b1 ** this.t))) / (Math.sqrt(v[i][j] / (1 - b2 ** this.t)) + eps);
    };
    this.layers.forEach((L, l) => {
      for (let i = 0; i < L.W.length; i++) {
        for (let j = 0; j < L.W[i].length; j++) {
          const g = gW[l][i][j] / n + (l2 || 0) * L.W[i][j];
          L.W[i][j] -= step(g, l, 'W', i, j);
        }
        L.b[i] -= step(gb[l][i] / n, l, 'b', i);
      }
    });
  }

  loss(X, y) {
    let s = 0;
    for (let i = 0; i < X.length; i++) s += this.sampleLoss(this.forward(X[i]).as.at(-1), y[i]);
    return X.length ? s / X.length + this.l2Penalty() : null;
  }

  predictProba(x) {
    const out = this.forward(x).as.at(-1);
    if (this.cfg.output === 'softmax') return out;
    const pos = out.map((v) => Math.max(v, 0));
    const s = pos.reduce((a, b) => a + b, 0);
    return s > 0 ? pos.map((v) => v / s) : out.map(() => 1 / out.length);
  }

  predict(x) {
    const p = this.predictProba(x);
    return p.indexOf(Math.max(...p));
  }
}
