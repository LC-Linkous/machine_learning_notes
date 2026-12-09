// Trainer settings carried in the page address, e.g. trainer.html?preset=xor&model=nn&layers=0
//
// The address is untrusted input (anyone can send a link), so only the keys and values listed
// in SPEC are accepted. Anything else is dropped, and nothing here touches the DOM.

const enumOf = (...values) => ({ type: 'enum', values });
const int = (min, max, step = 1) => ({ type: 'int', min, max, step });
const num = (min, max) => ({ type: 'num', min, max });
const bool = { type: 'bool' };

export const PRESETS = ['blobs', 'xor', 'circles', 'spiral', 'iris'];

export const SPEC = Object.freeze({
  preset: enumOf(...PRESETS),
  model: enumOf('nn', 'logreg', 'svm', 'knn'),
  // data
  split: int(50, 95, 5),
  shuffle: bool,
  normalize: bool,
  seed: int(0, 999999),
  pca: bool,
  // training
  epochs: int(1, 5000),
  speed: int(1, 100),
  train: bool,
  lr: enumOf('0.001', '0.003', '0.01', '0.03', '0.1', '0.3', '1'),
  batch: enumOf('1', '8', '16', '32', 'full'),
  // neural net
  layers: int(0, 4),
  neurons: { type: 'list', min: 1, max: 12, maxLen: 4 },
  act: enumOf('relu', 'tanh', 'sigmoid', 'leaky'),
  out: enumOf('softmax', 'sigmoid', 'linear'),
  loss: enumOf('ce', 'mse'),
  opt: enumOf('adam', 'sgd'),
  // L2 penalty (neural net and logistic regression)
  l2: enumOf('0', '0.001', '0.01', '0.1'),
  thr: num(0.05, 0.95),
  mc: enumOf('softmax', 'ovr'),
  // svm
  c: num(0.01, 100),
  kernel: enumOf('linear', 'rbf'),
  gamma: num(0.1, 20),
  // early stopping (neural net and logistic regression)
  early: bool,
  patience: int(5, 200),
  // generated versions of the 2-feature presets
  points: int(50, 1000, 50),
  noise: num(0, 0.5),
  // knn
  k: int(1, 25),
  metric: enumOf('euclidean', 'manhattan'),
  weight: enumOf('uniform', 'distance'),
  // worker=0 trains on the page instead of in a background worker (for testing and old browsers)
  worker: bool,
  // where the link came from (a notes topic id)
  from: { type: 'slug' },
});

const MAX_VALUE_LEN = 40;
const MAX_PARAMS = 40;
const INT_RE = /^\d{1,7}$/;
const NUM_RE = /^\d{1,4}(?:\.\d{1,6})?$/;
const SLUG_RE = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

/** Check one raw string against its spec. Returns the clean value or undefined. */
export function cleanValue(spec, raw) {
  if (typeof raw !== 'string' || raw.length === 0 || raw.length > MAX_VALUE_LEN) return undefined;
  switch (spec.type) {
    case 'enum': return spec.values.includes(raw) ? raw : undefined;
    case 'bool': return raw === '1' ? true : raw === '0' ? false : undefined;
    case 'int': {
      if (!INT_RE.test(raw)) return undefined;
      const v = Number(raw);
      return v >= spec.min && v <= spec.max && (v - spec.min) % spec.step === 0 ? v : undefined;
    }
    case 'num': {
      if (!NUM_RE.test(raw)) return undefined;
      const v = Number(raw);
      return v >= spec.min && v <= spec.max ? v : undefined;
    }
    case 'list': {
      const parts = raw.split(',');
      if (parts.length > spec.maxLen || !parts.every((p) => INT_RE.test(p))) return undefined;
      const vals = parts.map(Number);
      return vals.every((v) => v >= spec.min && v <= spec.max) ? vals : undefined;
    }
    case 'slug': return raw.length <= 40 && SLUG_RE.test(raw) ? raw : undefined;
    default: return undefined;
  }
}

/**
 * Parse a query string (or URLSearchParams). Returns { values, ignored }.
 * values only holds keys from SPEC with valid values; ignored lists every key that was dropped.
 */
export function parseParams(search) {
  const params = search instanceof URLSearchParams ? search : new URLSearchParams(String(search ?? ''));
  const values = Object.create(null);
  const ignored = [];
  let count = 0;
  for (const [key, raw] of params) {
    if (++count > MAX_PARAMS) { ignored.push('(too many settings)'); break; }
    const spec = Object.hasOwn(SPEC, key) ? SPEC[key] : null;
    const v = spec && !(key in values) ? cleanValue(spec, raw) : undefined;
    if (v === undefined) ignored.push(key.slice(0, 20));
    else values[key] = v;
  }
  // neurons and layers must agree; a single neuron count is repeated for every layer
  if (values.neurons && values.layers !== undefined && values.neurons.length !== values.layers) {
    if (values.neurons.length === 1) values.neurons = Array(values.layers).fill(values.neurons[0]);
    else { delete values.neurons; ignored.push('neurons'); }
  }
  return { values, ignored };
}

/** Build a query string from settings, keeping only valid ones. Used for "Try it" links. */
export function buildQuery(settings) {
  const out = new URLSearchParams();
  for (const [key, value] of Object.entries(settings || {})) {
    if (!Object.hasOwn(SPEC, key)) continue;
    const raw = Array.isArray(value) ? value.join(',') : typeof value === 'boolean' ? (value ? '1' : '0') : String(value);
    if (cleanValue(SPEC[key], raw) !== undefined) out.set(key, raw);
  }
  return out.toString();
}
