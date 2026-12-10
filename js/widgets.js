// Small interactive plots inside topic cards. Built with DOM calls and a canvas; no HTML strings.

import * as P from './viz/palette.js';

// Read at draw time so the plots follow the light / dark theme (each widget exposes redraw()).
const NS_COLORS = {
  get ink() { return P.INK; }, get muted() { return P.MUTED; }, get pos() { return P.POS; }, get neg() { return P.NEG; },
  get grid() { return P.GRID; }, get panel() { return P.PANEL; },
};

function el(tag, attrs = {}, children = []) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'text') e.textContent = v;
    else if (k === 'cls') e.className = v;
    else e.setAttribute(k, v);
  }
  for (const c of children) if (c) e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
  return e;
}

function setupCanvas(canvas, cssH) {
  const cssW = canvas.clientWidth || 360;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  canvas.style.height = `${cssH}px`;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function segButtons(labels, onPick, label) {
  const seg = el('div', { cls: 'seg', role: 'radiogroup', 'aria-label': label });
  labels.forEach(([value, text], i) => {
    const b = el('button', { type: 'button', role: 'radio', 'aria-checked': String(i === 0), 'data-value': value, text });
    b.addEventListener('click', () => {
      seg.querySelectorAll('button').forEach((x) => x.setAttribute('aria-checked', String(x === b)));
      onPick(value);
    });
    seg.appendChild(b);
  });
  return seg;
}

// ---------------------------------------------------------------- activation functions
const ACTS = {
  sigmoid: { name: 'Sigmoid', f: (z) => 1 / (1 + Math.exp(-z)), df: (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); } },
  tanh: { name: 'Tanh', f: Math.tanh, df: (z) => 1 - Math.tanh(z) ** 2 },
  relu: { name: 'ReLU', f: (z) => Math.max(0, z), df: (z) => (z > 0 ? 1 : 0) },
  leaky: { name: 'Leaky ReLU', f: (z) => (z > 0 ? z : 0.01 * z), df: (z) => (z > 0 ? 1 : 0.01) },
};

function activationsWidget() {
  let act = 'sigmoid', z0 = 1;
  const canvas = el('canvas', { cls: 'widget-canvas', role: 'img', 'aria-label': 'Plot of the chosen activation function and its slope' });
  const readout = el('p', { cls: 'calc', 'aria-live': 'polite' });
  const slider = el('input', { type: 'range', min: '-5', max: '5', step: '0.1', value: '1', id: 'act-z', 'aria-label': 'Input z' });
  const draw = () => {
    const { ctx, w, h } = setupCanvas(canvas, 190);
    const A = ACTS[act];
    const x0 = -5, x1 = 5, y0 = -1.3, y1 = 1.6;
    const sx = (x) => ((x - x0) / (x1 - x0)) * w, sy = (y) => h - ((y - y0) / (y1 - y0)) * h;
    ctx.clearRect(0, 0, w, h);
    ctx.strokeStyle = NS_COLORS.grid; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(sx(0), 0); ctx.lineTo(sx(0), h); ctx.moveTo(0, sy(0)); ctx.lineTo(w, sy(0)); ctx.moveTo(0, sy(1)); ctx.lineTo(w, sy(1)); ctx.stroke();
    const curve = (fn, color, dash) => {
      ctx.save(); ctx.strokeStyle = color; ctx.lineWidth = 2.2; ctx.setLineDash(dash ? [6, 4] : []);
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) { const x = x0 + (i / 200) * (x1 - x0); const y = Math.max(y0, Math.min(y1, fn(x))); if (i) ctx.lineTo(sx(x), sy(y)); else ctx.moveTo(sx(x), sy(y)); }
      ctx.stroke(); ctx.restore();
    };
    curve(A.f, NS_COLORS.pos, false);
    curve(A.df, NS_COLORS.neg, true);
    const fz = A.f(z0), dz = A.df(z0);
    ctx.fillStyle = NS_COLORS.ink;
    ctx.beginPath(); ctx.arc(sx(z0), sy(Math.max(y0, Math.min(y1, fz))), 4.5, 0, Math.PI * 2); ctx.fill();
    // tangent line at z0
    ctx.save(); ctx.strokeStyle = NS_COLORS.ink; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(sx(z0 - 1.2), sy(fz - 1.2 * dz)); ctx.lineTo(sx(z0 + 1.2), sy(fz + 1.2 * dz)); ctx.stroke(); ctx.restore();
    ctx.fillStyle = NS_COLORS.muted; ctx.font = '11px system-ui, sans-serif';
    ctx.fillText('1', sx(0) + 4, sy(1) - 3); ctx.fillText('z →', w - 26, sy(0) - 4);
    readout.textContent = `${A.name}: f(${z0.toFixed(1)}) = ${fz.toFixed(3)} · slope f′(${z0.toFixed(1)}) = ${dz.toFixed(3)}${Math.abs(z0) >= 4 && act !== 'relu' && act !== 'leaky' ? ' (almost flat: gradients through here nearly vanish)' : ''}`;
  };
  slider.addEventListener('input', () => { z0 = Number(slider.value); draw(); });
  const seg = segButtons(Object.entries(ACTS).map(([k, v]) => [k, v.name]), (v) => { act = v; draw(); }, 'Activation function');
  const legend = el('div', { cls: 'legend' }, [el('span', { text: '— f(z)' }), el('span', { text: '- - slope f′(z)' })]);
  const root = el('div', { cls: 'widget' }, [seg, canvas, legend, el('label', { cls: 'check small', for: 'act-z' }, ['Move z: ']), slider, readout]);
  requestAnimationFrame(draw);
  root.redraw = draw;
  return root;
}

// ---------------------------------------------------------------- gradient descent on a bowl
function gradientDescentWidget() {
  // Loss surface L(x, y) = ½(x² + 10·y²): a long narrow valley, steep in y.
  const L = (x, y) => 0.5 * (x * x + 10 * y * y);
  const grad = (x, y) => [x, 10 * y];
  const start = [-1.8, 0.9];
  let lr = 0.1, path = [start], timer = null;
  const canvas = el('canvas', { cls: 'widget-canvas', role: 'img', 'aria-label': 'Contour plot of a loss surface with the path taken by gradient descent' });
  const readout = el('p', { cls: 'calc', 'aria-live': 'polite' });
  const lrOut = el('output', { cls: 'mono small', for: 'gd-lr', text: '0.10' });
  const slider = el('input', { type: 'range', min: '0.01', max: '0.22', step: '0.01', value: '0.1', id: 'gd-lr' });
  const runBtn = el('button', { type: 'button', cls: 'btn sm', text: 'Run 30 steps' });
  const resetBtn = el('button', { type: 'button', cls: 'btn sm', text: 'Reset' });
  const draw = () => {
    const { ctx, w, h } = setupCanvas(canvas, 210);
    const x0 = -2.2, x1 = 2.2, y0 = -1.1, y1 = 1.1;
    const sx = (x) => ((x - x0) / (x1 - x0)) * w, sy = (y) => h - ((y - y0) / (y1 - y0)) * h;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = NS_COLORS.panel; ctx.fillRect(0, 0, w, h);
    // contour ellipses
    ctx.save(); ctx.strokeStyle = NS_COLORS.pos; ctx.globalAlpha = 0.4; ctx.lineWidth = 1;
    for (const c of [0.1, 0.3, 0.6, 1, 1.6, 2.4, 3.4, 4.6]) {
      const rx = Math.sqrt(2 * c), ry = Math.sqrt(2 * c / 10);
      ctx.beginPath(); ctx.ellipse(sx(0), sy(0), (rx / (x1 - x0)) * w, (ry / (y1 - y0)) * h, 0, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.restore();
    ctx.fillStyle = NS_COLORS.ink; ctx.beginPath(); ctx.arc(sx(0), sy(0), 3, 0, Math.PI * 2); ctx.fill();
    // path
    ctx.strokeStyle = NS_COLORS.neg; ctx.lineWidth = 2; ctx.beginPath();
    path.forEach(([x, y], i) => { const px = sx(Math.max(-50, Math.min(50, x))), py = sy(Math.max(-50, Math.min(50, y))); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); });
    ctx.stroke();
    ctx.fillStyle = NS_COLORS.neg;
    for (const [x, y] of path) { ctx.beginPath(); ctx.arc(sx(x), sy(y), 2.5, 0, Math.PI * 2); ctx.fill(); }
    const [px, py] = path.at(-1);
    const loss = L(px, py);
    const note = lr > 0.2 ? 'Above 0.2 the steep direction overshoots more each step: the path zig-zags outwards and the loss grows.'
      : lr > 0.15 ? 'Close to the limit: big zig-zags across the steep direction.'
        : lr < 0.03 ? 'Very small steps: safe, but slow along the flat valley floor.' : '';
    readout.textContent = `step ${path.length - 1} · loss ${Number.isFinite(loss) && loss < 1e6 ? loss.toFixed(4) : 'diverged'}${note ? ` · ${note}` : ''}`;
  };
  const stop = () => { clearInterval(timer); timer = null; runBtn.disabled = false; };
  runBtn.addEventListener('click', () => {
    stop();
    runBtn.disabled = true;
    let n = 0;
    timer = setInterval(() => {
      const [x, y] = path.at(-1);
      const [gx, gy] = grad(x, y);
      path.push([x - lr * gx, y - lr * gy]);
      draw();
      if (++n >= 30 || Math.abs(path.at(-1)[1]) > 50) stop();
    }, 60);
  });
  resetBtn.addEventListener('click', () => { stop(); path = [start]; draw(); });
  slider.addEventListener('input', () => { lr = Number(slider.value); lrOut.textContent = lr.toFixed(2); stop(); path = [start]; draw(); });
  const controls = el('div', { cls: 'row-wrap' }, [el('label', { cls: 'check small', for: 'gd-lr' }, ['Learning rate']), slider, lrOut, runBtn, resetBtn]);
  const root = el('div', { cls: 'widget' }, [el('p', { cls: 'hint', text: 'Loss = ½(x² + 10y²): a narrow valley, ten times steeper across than along. Each step moves against the gradient.' }), canvas, controls, readout]);
  requestAnimationFrame(draw);
  root.redraw = draw;
  root.stop = stop;
  return root;
}

export const WIDGETS = { activations: activationsWidget, 'gradient-descent': gradientDescentWidget };
