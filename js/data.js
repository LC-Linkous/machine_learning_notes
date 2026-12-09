// Small data helpers: seeded random numbers, train/test split, standardizing, PCA.

/** mulberry32: tiny seeded PRNG so runs are repeatable for a given seed. */
export function makeRng(seed = 42) {
  let a = (seed >>> 0) || 1;
  const rand = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  rand.normal = () => {
    let u = 0, v = 0;
    while (u === 0) u = rand();
    while (v === 0) v = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  rand.int = (n) => Math.floor(rand() * n);
  return rand;
}

export function shuffleInPlace(arr, rng) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/** Returns { train: [indices], test: [indices] }. trainFrac in (0, 1). */
export function splitIndices(n, trainFrac, shuffle, rng) {
  const idx = Array.from({ length: n }, (_, i) => i);
  if (shuffle) shuffleInPlace(idx, rng);
  const nTrain = Math.min(n - 1, Math.max(1, Math.round(n * trainFrac)));
  return { train: idx.slice(0, nTrain), test: idx.slice(nTrain) };
}

/** Mean and standard deviation per column, computed on the given rows only (the training set). */
export function fitScaler(X) {
  const d = X[0].length, n = X.length;
  const mean = new Array(d).fill(0), std = new Array(d).fill(0);
  for (const row of X) for (let j = 0; j < d; j++) mean[j] += row[j] / n;
  for (const row of X) for (let j = 0; j < d; j++) std[j] += (row[j] - mean[j]) ** 2 / n;
  for (let j = 0; j < d; j++) std[j] = Math.sqrt(std[j]) || 1;
  return {
    mean, std,
    transform: (row) => row.map((v, j) => (v - mean[j]) / std[j]),
  };
}

export const identityScaler = (d) => ({
  mean: new Array(d).fill(0), std: new Array(d).fill(1), transform: (row) => row.slice(),
});

export function columnMeans(X) {
  const d = X[0].length, m = new Array(d).fill(0);
  for (const row of X) for (let j = 0; j < d; j++) m[j] += row[j] / X.length;
  return m;
}

/**
 * PCA on the training rows: centered covariance, top-k eigenvectors by power iteration with deflation.
 * Fine for the <= 20 columns allowed here. Returns { mean, components (k x d), explained (fractions) }.
 */
export function fitPCA(X, k = 2) {
  const n = X.length, d = X[0].length;
  const mean = columnMeans(X);
  const C = Array.from({ length: d }, () => new Array(d).fill(0));
  for (const row of X) {
    for (let i = 0; i < d; i++) {
      const ai = row[i] - mean[i];
      for (let j = i; j < d; j++) C[i][j] += (ai * (row[j] - mean[j])) / (n - 1 || 1);
    }
  }
  for (let i = 0; i < d; i++) for (let j = 0; j < i; j++) C[i][j] = C[j][i];
  const total = C.reduce((s, r, i) => s + r[i], 0) || 1;

  const comps = [], vals = [];
  const M = C.map((r) => r.slice());
  const rng = makeRng(7);
  for (let c = 0; c < Math.min(k, d); c++) {
    let v = Array.from({ length: d }, () => rng() - 0.5);
    let lambda = 0;
    for (let it = 0; it < 500; it++) {
      const w = M.map((r) => r.reduce((s, x, j) => s + x * v[j], 0));
      const norm = Math.hypot(...w) || 1;
      const next = w.map((x) => x / norm);
      const diff = next.reduce((s, x, j) => s + Math.abs(x - v[j]), 0);
      v = next; lambda = norm;
      if (diff < 1e-10) break;
    }
    // Make the sign stable: largest-magnitude loading positive.
    const big = v.reduce((bi, x, j) => (Math.abs(x) > Math.abs(v[bi]) ? j : bi), 0);
    if (v[big] < 0) v = v.map((x) => -x);
    comps.push(v); vals.push(lambda);
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) M[i][j] -= lambda * v[i] * v[j];
  }
  return {
    mean, components: comps, explained: vals.map((l) => l / total),
    project: (row) => comps.map((v) => v.reduce((s, x, j) => s + x * (row[j] - mean[j]), 0)),
    // Back from component space to feature space (other components set to 0).
    unproject: (z) => mean.map((m, j) => m + comps.reduce((s, v, c) => s + v[j] * (z[c] || 0), 0)),
  };
}
