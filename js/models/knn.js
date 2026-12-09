// K-nearest neighbours. There is no training: the model keeps the training rows,
// and each prediction is a vote among the k closest of them.

export class KNN {
  /** cfg: { k, metric: 'euclidean'|'manhattan', weighting: 'uniform'|'distance' } */
  constructor(cfg, nIn, nClasses) {
    this.cfg = { k: 5, metric: 'euclidean', weighting: 'uniform', ...cfg };
    this.trainable = false;
    this.nClasses = nClasses;
    this.d = nIn;
    this.X = null; this.y = null; this.n = 0;
  }

  fit(X, y) {
    this.n = X.length;
    this.X = new Float64Array(this.n * this.d);
    X.forEach((row, i) => row.forEach((v, j) => { this.X[i * this.d + j] = v; }));
    this.y = Int32Array.from(y);
  }

  trainEpoch() { return null; }
  getState() { return {}; }
  setState() {}
  loss() { return null; }

  distance(x, i) {
    const off = i * this.d;
    let s = 0;
    if (this.cfg.metric === 'manhattan') {
      for (let j = 0; j < this.d; j++) s += Math.abs(x[j] - this.X[off + j]);
      return s;
    }
    for (let j = 0; j < this.d; j++) { const t = x[j] - this.X[off + j]; s += t * t; }
    return Math.sqrt(s);
  }

  /** The k nearest training rows: [{ index, dist, label }] closest first. `skip` leaves one row out. */
  neighbors(x, skip = -1) {
    const k = Math.min(this.cfg.k, this.n - (skip >= 0 ? 1 : 0));
    const best = []; // kept sorted, small k so insertion is cheap
    for (let i = 0; i < this.n; i++) {
      if (i === skip) continue;
      const d = this.distance(x, i);
      if (best.length < k || d < best[best.length - 1].dist) {
        let pos = best.length;
        while (pos > 0 && best[pos - 1].dist > d) pos--;
        best.splice(pos, 0, { index: i, dist: d, label: this.y[i] });
        if (best.length > k) best.pop();
      }
    }
    return best;
  }

  votes(nbrs) {
    const v = new Array(this.nClasses).fill(0);
    for (const nb of nbrs) v[nb.label] += this.cfg.weighting === 'distance' ? 1 / (nb.dist + 1e-9) : 1;
    return v;
  }

  predictProba(x) {
    const v = this.votes(this.neighbors(x));
    const s = v.reduce((a, b) => a + b, 0) || 1;
    return v.map((c) => c / s);
  }

  predict(x) {
    const p = this.predictProba(x);
    return p.indexOf(Math.max(...p));
  }
}
