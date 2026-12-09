// Draws a layered network as SVG and updates it in place as the weights change.
// Edge colour = sign of the weight, dashed = negative, thickness = size relative to the largest weight.

import { POS, NEG, INK, MUTED } from './palette.js';
import { formatProb } from '../format.js';

const NS = 'http://www.w3.org/2000/svg';

function el(name, attrs = {}, parent = null) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
const trunc = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);
const fmtSmall = (v) => (v !== 0 && Math.abs(v) < 0.01 ? v.toExponential(1).replace('-', '−').replace('e-', 'e−') : fmt(v));
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2)).replace('-', '−');

export class NetworkView {
  constructor(svg) {
    this.svg = svg;
  }

  /**
   * opts: { sizes, inputNames, outputNames, layerTitles, biasNode (bool), edgeLabels (bool), outputSymbol }
   * Rebuilds all SVG elements. Call update() afterwards to colour them.
   */
  build(opts) {
    this.opts = opts;
    const { sizes } = opts;
    const svg = this.svg;
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    const W = opts.biasNode ? 520 : 800; // logistic regression gets a narrower drawing
    this.W = W;
    const maxN = Math.max(...sizes) + (opts.biasNode ? 1 : 0);
    const gap = Math.max(26, Math.min(80, 420 / maxN));
    const H = Math.max(240, Math.min(560, maxN * gap + 70));
    this.r = Math.max(7, Math.min(24, gap / 2.6));
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const left = opts.biasNode ? 90 : 120, right = W - (opts.biasNode ? 110 : 130);
    const xs = sizes.map((_, l) => (sizes.length === 1 ? W / 2 : left + (l * (right - left)) / (sizes.length - 1)));
    const plotH = H - 40;
    const ys = sizes.map((n, l) => {
      const count = l === 0 && opts.biasNode ? n + 1 : n;
      const g = Math.min(gap, (plotH - 20) / Math.max(1, count));
      const top = plotH / 2 - (g * (count - 1)) / 2;
      return Array.from({ length: count }, (_, i) => top + i * g);
    });
    this.pos = { xs, ys };

    const gEdges = el('g', {}, svg), gLabels = el('g', {}, svg), gNodes = el('g', {}, svg), gText = el('g', {}, svg);
    this.edges = [];
    this.edgeLabels = [];
    const nEdges = sizes.slice(1).reduce((s, n, l) => s + n * (sizes[l] + (l === 0 && opts.biasNode ? 1 : 0)), 0);
    const showLabels = opts.edgeLabels && nEdges <= 12;
    for (let l = 0; l < sizes.length - 1; l++) {
      const layerEdges = [];
      const nFrom = ys[l].length;
      for (let i = 0; i < sizes[l + 1]; i++) {
        const row = [];
        for (let j = 0; j < nFrom; j++) {
          const line = el('line', { x1: xs[l], y1: ys[l][j], x2: xs[l + 1], y2: ys[l + 1][i], 'stroke-linecap': 'round' }, gEdges);
          const title = el('title', {}, line);
          row.push({ line, title });
          if (showLabels) {
            const mx = (xs[l] + xs[l + 1]) / 2 - 30, my = (ys[l][j] * 0.62 + ys[l + 1][i] * 0.38);
            const g = el('g', {}, gLabels);
            el('rect', { x: mx - 34, y: my - 11, width: 68, height: 20, rx: 4, fill: '#fff', stroke: '#d4d4d0' }, g);
            const t = el('text', { x: mx, y: my + 4, 'text-anchor': 'middle', 'font-size': 11, 'font-family': 'ui-monospace, Menlo, Consolas, monospace', fill: INK }, g);
            this.edgeLabels.push({ t, l, i, j });
          }
        }
        layerEdges.push(row);
      }
      this.edges.push(layerEdges);
    }

    this.nodes = sizes.map((n, l) => ys[l].map((y, i) => {
      const isBias = opts.biasNode && l === 0 && i === n;
      const shape = isBias
        ? el('rect', { x: xs[l] - this.r * 0.85, y: y - this.r * 0.85, width: this.r * 1.7, height: this.r * 1.7, rx: 5, fill: '#f4f4f2', stroke: INK, 'stroke-width': 1.5, 'stroke-dasharray': '3 3' }, gNodes)
        : el('circle', { cx: xs[l], cy: y, r: this.r, fill: '#fff', stroke: INK, 'stroke-width': 1.5 }, gNodes);
      const title = el('title', {}, shape);
      const text = el('text', { x: xs[l], y: y + 4, 'text-anchor': 'middle', 'font-size': this.r >= 16 ? 11 : 9, 'font-family': 'ui-monospace, Menlo, Consolas, monospace', fill: INK }, gText);
      if (isBias) text.textContent = '1';
      return { shape, title, text, isBias };
    }));

    // Side labels: feature names on the left, class names on the right.
    const nameSize = this.r >= 14 ? 12 : 10;
    ys[0].forEach((y, i) => {
      const t = el('text', { x: xs[0] - this.r - 8, y: y + 4, 'text-anchor': 'end', 'font-size': nameSize, fill: MUTED }, gText);
      t.textContent = opts.biasNode && i === sizes[0] ? 'bias' : trunc(opts.inputNames[i] ?? `x${i + 1}`, 14);
    });
    const last = sizes.length - 1;
    ys[last].forEach((y, i) => {
      const t = el('text', { x: xs[last] + this.r + 8, y: y + 4, 'font-size': nameSize, fill: MUTED }, gText);
      t.textContent = trunc(opts.outputNames[i] ?? `class ${i}`, 14);
    });
    // Layer titles along the bottom.
    (opts.layerTitles || []).forEach((title, l) => {
      const t = el('text', { x: xs[l], y: H - 10, 'text-anchor': 'middle', 'font-size': 12, fill: MUTED }, gText);
      t.textContent = title;
    });
    this.ring = el('circle', { r: this.r + 6, fill: 'none', stroke: POS, 'stroke-width': 2.5, visibility: 'hidden' }, svg);
  }

  /** Weight matrix for layer l including the bias column when the bias node is drawn. */
  matrix(layers, l) {
    const L = layers[l];
    if (this.opts.biasNode && l === 0) return L.W.map((row, i) => [...row, L.b[i]]);
    return L.W;
  }

  /**
   * layers: [{ W, b }]. trace (optional): { as: activations per layer, upTo: last layer to light up }.
   */
  update(layers, trace = null) {
    if (trace && trace.mode === 'backward') { this.updateBackward(layers, trace); return; }
    let maxAbs = 1e-9;
    layers.forEach((_, l) => this.matrix(layers, l).forEach((r) => r.forEach((w) => { maxAbs = Math.max(maxAbs, Math.abs(w)); })));
    layers.forEach((L, l) => {
      const M = this.matrix(layers, l);
      // During a forward pass, edges carrying a large share of their layer's signal stay bright.
      let contrib = null, maxC = 1e-9;
      if (trace && l < trace.upTo) {
        const aPrev = this.opts.biasNode && l === 0 ? [...trace.as[0], 1] : trace.as[l];
        contrib = M.map((row) => row.map((w, j) => Math.abs(w * aPrev[j])));
        contrib.forEach((r) => r.forEach((c) => { maxC = Math.max(maxC, c); }));
      }
      M.forEach((row, i) => row.forEach((w, j) => {
        const e = this.edges[l][i][j];
        const mag = Math.abs(w) / maxAbs;
        e.line.setAttribute('stroke', w >= 0 ? POS : NEG);
        e.line.setAttribute('stroke-width', (0.6 + 4.4 * mag).toFixed(2));
        e.line.setAttribute('stroke-dasharray', w >= 0 ? '' : '6 4');
        let op = 0.25 + 0.65 * mag;
        if (trace) op = l >= trace.upTo ? 0.07 : contrib[i][j] / maxC >= 0.25 ? 0.95 : 0.12;
        e.line.setAttribute('stroke-opacity', op.toFixed(2));
        e.title.textContent = `weight ${fmt(w)}`;
      }));
    });
    for (const lab of this.edgeLabels) {
      const w = this.matrix(layers, lab.l)[lab.i][lab.j];
      const isB = this.opts.biasNode && lab.l === 0 && lab.j === this.opts.sizes[0];
      lab.t.textContent = `${isB ? 'b' : 'w'}=${fmt(w)}`;
    }

    // Nodes
    const last = this.nodes.length - 1;
    this.nodes.forEach((layer, l) => layer.forEach((n, i) => {
      if (n.isBias) return;
      const bias = l > 0 ? layers[l - 1].b[i] : null;
      let fill = '#fff', text = '';
      if (trace && l <= trace.upTo) {
        const acts = trace.as[l];
        const maxA = Math.max(1e-9, ...acts.map(Math.abs));
        const a = acts[i];
        const t = l === last && this.opts.probOutputs ? a : Math.abs(a) / maxA;
        const mix = 0.06 + 0.5 * t;
        fill = `rgb(${Math.round(255 - 218 * mix)},${Math.round(255 - 156 * mix)},${Math.round(255 - 20 * mix)})`;
        text = l === last && this.opts.probOutputs ? formatProb(a) : fmt(a);
      }
      n.shape.setAttribute('fill', fill);
      if (this.r >= 12) n.text.textContent = text;
      n.title.textContent = [
        l === 0 ? (this.opts.inputNames[i] ?? `x${i + 1}`) : l === last ? (this.opts.outputNames[i] ?? `class ${i}`) : `hidden ${l}, neuron ${i + 1}`,
        bias !== null ? `bias ${fmt(bias)}` : null,
        text ? `value ${text}` : null,
      ].filter(Boolean).join(' · ');
    }));

    if (trace && trace.upTo === last && trace.picked != null) {
      const p = this.nodes[last][trace.picked];
      this.ring.setAttribute('cx', p.shape.getAttribute('cx'));
      this.ring.setAttribute('cy', p.shape.getAttribute('cy'));
      this.ring.setAttribute('visibility', 'visible');
    } else this.ring.setAttribute('visibility', 'hidden');
  }

  /**
   * Backward pass: trace = { as, deltas, from, target }.
   * Layers from `from` onwards show their error signal δ; edges into them show the gradient
   * δ_i · a_j. Sizes use one scale for the whole network, so vanishing gradients look thin.
   */
  updateBackward(layers, trace) {
    const { as, deltas, from } = trace;
    const grads = layers.map((_, l) => {
      const aPrev = this.opts.biasNode && l === 0 ? [...as[0], 1] : as[l];
      return deltas[l].map((d) => aPrev.map((a) => d * a));
    });
    let maxG = 1e-12, maxD = 1e-12;
    grads.forEach((G) => G.forEach((r) => r.forEach((g) => { maxG = Math.max(maxG, Math.abs(g)); })));
    deltas.forEach((D) => D.forEach((d) => { maxD = Math.max(maxD, Math.abs(d)); }));
    grads.forEach((G, l) => G.forEach((row, i) => row.forEach((g, j) => {
      const e = this.edges[l][i][j];
      const lit = l + 1 >= from;
      const mag = Math.abs(g) / maxG;
      e.line.setAttribute('stroke', g >= 0 ? POS : NEG);
      e.line.setAttribute('stroke-dasharray', g >= 0 ? '' : '6 4');
      e.line.setAttribute('stroke-width', (0.6 + 5 * mag).toFixed(2));
      e.line.setAttribute('stroke-opacity', lit ? (0.2 + 0.75 * Math.sqrt(mag)).toFixed(2) : '0.06');
      e.title.textContent = `gradient ${fmtSmall(g)}`;
    })));
    for (const lab of this.edgeLabels) {
      const g = grads[lab.l][lab.i][lab.j];
      lab.t.textContent = `∂=${fmtSmall(g)}`;
    }
    const last = this.nodes.length - 1;
    this.nodes.forEach((layer, l) => layer.forEach((n, i) => {
      if (n.isBias) return;
      let fill = '#fff', text = '';
      if (l === 0) text = fmt(as[0][i]);
      else if (l >= from) {
        const d = deltas[l - 1][i];
        const mix = 0.06 + 0.55 * (Math.abs(d) / maxD);
        fill = d >= 0
          ? `rgb(${Math.round(255 - 218 * mix)},${Math.round(255 - 156 * mix)},${Math.round(255 - 20 * mix)})`
          : `rgb(${Math.round(255 - 21 * mix)},${Math.round(255 - 167 * mix)},${Math.round(255 - 243 * mix)})`;
        text = fmtSmall(d);
      }
      n.shape.setAttribute('fill', fill);
      if (this.r >= 12) n.text.textContent = text;
      n.title.textContent = l === 0 ? `${this.opts.inputNames[i] ?? `x${i + 1}`} · value ${text}` : `error signal δ ${text || '(not reached yet)'}`;
    }));
    if (trace.target != null && from <= last) {
      const p = this.nodes[last][trace.target];
      this.ring.setAttribute('cx', p.shape.getAttribute('cx'));
      this.ring.setAttribute('cy', p.shape.getAttribute('cy'));
      this.ring.setAttribute('visibility', 'visible');
    } else this.ring.setAttribute('visibility', 'hidden');
  }
}
