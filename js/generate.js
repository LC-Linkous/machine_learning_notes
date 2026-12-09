// Generated versions of the 2-feature presets, with a chosen number of points and amount of noise.
// Output is CSV text, so it goes through exactly the same parsing and checks as a pasted file.

import { makeRng } from './data.js';

export const GENERATORS = ['blobs', 'xor', 'circles', 'spiral'];

/**
 * name: one of GENERATORS. points: 20–2000. noise: 0–0.5 (0 = the cleanest version). seed: integer.
 * Returns CSV text with columns x1, x2, label (labels 0 and 1).
 */
export function generateCsv(name, points = 200, noise = 0.1, seed = 42) {
  if (!GENERATORS.includes(name)) throw new Error(`unknown generator ${name}`);
  const n = Math.max(20, Math.min(2000, Math.floor(points)));
  const s = Math.max(0, Math.min(0.5, Number(noise) || 0));
  const rng = makeRng(seed);
  const rows = [];
  const push = (x1, x2, c) => rows.push(`${x1.toFixed(3)},${x2.toFixed(3)},${c}`);
  for (let i = 0; i < n; i++) {
    const c = i % 2;
    if (name === 'blobs') {
      const sd = 0.2 + s; // default noise 0.25 matches the blobs.csv preset
      if (c) push(0.9 + rng.normal() * sd, 0.7 + rng.normal() * sd, 1);
      else push(-0.8 + rng.normal() * sd, -0.8 + rng.normal() * sd, 0);
    } else if (name === 'xor') {
      // Points on either side of the axes (with a small gap), then jittered, so noise pushes some across.
      let x1 = rng() * 2 - 1, x2 = rng() * 2 - 1;
      x1 += Math.sign(x1) * 0.05; x2 += Math.sign(x2) * 0.05;
      const label = (x1 > 0) !== (x2 > 0) ? 1 : 0;
      push(x1 + rng.normal() * s * 0.5, x2 + rng.normal() * s * 0.5, label);
    } else if (name === 'circles') {
      const r = c ? rng() * 0.5 : 0.7 + rng() * 0.3, t = rng() * 2 * Math.PI;
      push(r * Math.cos(t) + rng.normal() * s * 0.5, r * Math.sin(t) + rng.normal() * s * 0.5, c);
    } else {
      const k = Math.floor(i / 2), m = Math.ceil(n / 2);
      const r = k / m, t = (1.75 * k / m) * 2 * Math.PI + c * Math.PI;
      push(r * Math.sin(t) + rng.normal() * s * 0.5, r * Math.cos(t) + rng.normal() * s * 0.5, c);
    }
  }
  return ['x1,x2,label', ...rows].join('\n');
}
