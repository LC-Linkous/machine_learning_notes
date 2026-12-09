// Number formatting that doesn't overstate certainty: a probability of 0.99987 is shown as
// ">99.9%", not "100%", and a loss of 0.00021 as "2.1e-4", not "0.000".

/**
 * Probability (0..1) as a percentage. Softmax and sigmoid outputs can round to exactly 1.0 in
 * floating point without the model being certain, so "100%" and "0%" are only shown when
 * `exact` is set (KNN vote shares, which really can be 5 out of 5).
 */
export function formatProb(p, exact = false) {
  if (!Number.isFinite(p)) return '–';
  if (exact && p >= 1) return '100%';
  if (exact && p <= 0) return '0%';
  if (p > 0.999) return '>99.9%';
  if (p < 0.001) return '<0.1%';
  const v = p * 100;
  return `${v < 10 || v > 90 ? v.toFixed(1) : v.toFixed(0)}%`;
}

/** Loss values: three decimals normally, scientific notation when very small. */
export function formatLoss(v) {
  if (!Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  if (Math.abs(v) < 0.001) return v.toExponential(1).replace('e-', 'e−');
  return v.toFixed(3);
}

/** Accuracy (0..1) as a whole percentage, but never rounds a miss up to 100%. */
export function formatAccuracy(a) {
  if (!Number.isFinite(a)) return '–';
  if (a < 1 && a > 0.995) return '>99%';
  return `${Math.round(a * 100)}%`;
}
