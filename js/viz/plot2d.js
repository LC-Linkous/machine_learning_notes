// 2D scatter plot on a canvas with optional decision-region shading and overlays
// (boundary lines, margin lines, support-vector rings, KNN neighbour lines, the predicted point).

import { CLASS_COLORS, SHAPES, INK, SURFACE, PANEL, GRID, LABEL, POS, drawMarker, hexToRgb } from './palette.js';

export class Plot2D {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.shadeCanvas = document.createElement('canvas');
    this.domain = { x0: -1, x1: 1, y0: -1, y1: 1 };
    this.aspect = 0.62;
  }

  /** Fit the axis ranges to the points (with padding). Call when the data or axes change. */
  setDomain(points) {
    if (!points.length) return;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of points) { x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x); y0 = Math.min(y0, p.y); y1 = Math.max(y1, p.y); }
    const px = (x1 - x0 || 1) * 0.08, py = (y1 - y0 || 1) * 0.08;
    this.domain = { x0: x0 - px, x1: x1 + px, y0: y0 - py, y1: y1 + py };
    if (y1 - y0 === 0) this.domain = { ...this.domain, y0: -1, y1: 1 };
  }

  resize() {
    const cssW = this.canvas.clientWidth || 300;
    const cssH = Math.round(cssW * this.aspect);
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (this.canvas.width !== Math.round(cssW * dpr) || this.canvas.height !== Math.round(cssH * dpr)) {
      this.canvas.width = Math.round(cssW * dpr);
      this.canvas.height = Math.round(cssH * dpr);
      this.canvas.style.height = `${cssH}px`;
    }
    this.w = cssW; this.h = cssH; this.dpr = dpr;
  }

  /** Canvas position (CSS pixels from the top-left) back to data coordinates. */
  invert(px, py) {
    const d = this.domain;
    return { u: d.x0 + (px / this.w) * (d.x1 - d.x0), v: d.y1 - (py / this.h) * (d.y1 - d.y0) };
  }

  setFixedDomain(x0, x1, y0, y1) { this.domain = { x0, x1, y0, y1 }; }

  sx(x) { const d = this.domain; return ((x - d.x0) / (d.x1 - d.x0)) * this.w; }
  sy(y) { const d = this.domain; return this.h - ((y - d.y0) / (d.y1 - d.y0)) * this.h; }

  /** Compute region shading: probaAt(u, v) -> class probabilities. n = grid cells per side. */
  computeShade(probaAt, nClasses, n) {
    const c = this.shadeCanvas;
    c.width = n; c.height = n;
    const ctx = c.getContext('2d');
    const img = ctx.createImageData(n, n);
    const d = this.domain;
    const rgb = CLASS_COLORS.map(hexToRgb);
    const floor = 1 / nClasses;
    const [R0, G0, B0] = hexToRgb(SURFACE);
    const grid = nClasses === 2 ? new Float32Array(n * n) : null;
    for (let r = 0; r < n; r++) {
      const v = d.y1 - ((r + 0.5) / n) * (d.y1 - d.y0);
      for (let col = 0; col < n; col++) {
        const u = d.x0 + ((col + 0.5) / n) * (d.x1 - d.x0);
        const p = probaAt(u, v);
        if (grid) grid[r * n + col] = p[1];
        let k = 0;
        for (let i = 1; i < p.length; i++) if (p[i] > p[k]) k = i;
        const conf = Math.max(0, (p[k] - floor) / (1 - floor));
        const a = 0.1 + 0.32 * conf;
        const [R, G, B] = rgb[k % rgb.length];
        const o = (r * n + col) * 4;
        img.data[o] = Math.round(R0 * (1 - a) + R * a);
        img.data[o + 1] = Math.round(G0 * (1 - a) + G * a);
        img.data[o + 2] = Math.round(B0 * (1 - a) + B * a);
        img.data[o + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    this.hasShade = true;
    this.lastGrid = grid ? { n, vals: grid } : null;
  }

  /**
   * Line segments (data coordinates) where the last shading grid's class-1 probability crosses
   * `level`, by marching squares. Used to draw curved SVM boundaries and margins.
   */
  contours(level) {
    const g = this.lastGrid;
    if (!g) return [];
    const { n, vals } = g, d = this.domain, segs = [];
    const X = (c) => d.x0 + ((c + 0.5) / n) * (d.x1 - d.x0);
    const Y = (r) => d.y1 - ((r + 0.5) / n) * (d.y1 - d.y0);
    for (let r = 0; r < n - 1; r++) {
      for (let c = 0; c < n - 1; c++) {
        const v = [vals[r * n + c], vals[r * n + c + 1], vals[(r + 1) * n + c + 1], vals[(r + 1) * n + c]];
        const P = [[X(c), Y(r)], [X(c + 1), Y(r)], [X(c + 1), Y(r + 1)], [X(c), Y(r + 1)]];
        const pts = [];
        for (const [a, b] of [[0, 1], [1, 2], [2, 3], [3, 0]]) {
          if ((v[a] - level) * (v[b] - level) < 0) {
            const t = (level - v[a]) / (v[b] - v[a]);
            pts.push([P[a][0] + t * (P[b][0] - P[a][0]), P[a][1] + t * (P[b][1] - P[a][1])]);
          }
        }
        if (pts.length === 2) segs.push(pts);
        else if (pts.length === 4) segs.push([pts[0], pts[1]], [pts[2], pts[3]]);
      }
    }
    return segs;
  }

  clearShade() { this.hasShade = false; }

  /** Endpoints of the line a·u + b·v + c = 0 clipped to the domain, or null. */
  clipLine(a, b, c) {
    const d = this.domain, pts = [];
    if (Math.abs(b) > 1e-12) {
      for (const u of [d.x0, d.x1]) { const v = -(a * u + c) / b; if (v >= d.y0 - 1e-9 && v <= d.y1 + 1e-9) pts.push([u, v]); }
    }
    if (Math.abs(a) > 1e-12) {
      for (const v of [d.y0, d.y1]) { const u = -(b * v + c) / a; if (u >= d.x0 - 1e-9 && u <= d.x1 + 1e-9) pts.push([u, v]); }
    }
    if (pts.length < 2) return null;
    // Pick the two most distant intersection points.
    let best = [pts[0], pts[1]], bd = -1;
    for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
      const dd = (pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2;
      if (dd > bd) { bd = dd; best = [pts[i], pts[j]]; }
    }
    return best;
  }

  /**
   * points: [{ x, y, cls, test }]
   * overlays: { lines: [{ a, b, c, dash, width }], rings: [{ x, y }], neighbors: [{ x, y }],
   *             query: { x, y }, radius (data units, for KNN circle), labels: { x, y } }
   */
  draw(points, overlays = {}) {
    this.resize();
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    if (this.hasShade) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(this.shadeCanvas, 0, 0, this.w, this.h);
    } else {
      ctx.fillStyle = PANEL;
      ctx.fillRect(0, 0, this.w, this.h);
    }

    // Axes through zero when visible.
    ctx.strokeStyle = GRID;
    ctx.lineWidth = 1;
    const d = this.domain;
    if (d.x0 < 0 && d.x1 > 0) { ctx.beginPath(); ctx.moveTo(this.sx(0), 0); ctx.lineTo(this.sx(0), this.h); ctx.stroke(); }
    if (d.y0 < 0 && d.y1 > 0) { ctx.beginPath(); ctx.moveTo(0, this.sy(0)); ctx.lineTo(this.w, this.sy(0)); ctx.stroke(); }

    for (const ln of overlays.lines || []) {
      const seg = this.clipLine(ln.a, ln.b, ln.c);
      if (!seg) continue;
      ctx.save();
      ctx.strokeStyle = INK; ctx.lineWidth = ln.width || 2;
      ctx.setLineDash(ln.dash ? [6, 5] : []);
      ctx.beginPath(); ctx.moveTo(this.sx(seg[0][0]), this.sy(seg[0][1])); ctx.lineTo(this.sx(seg[1][0]), this.sy(seg[1][1])); ctx.stroke();
      ctx.restore();
    }

    for (const ct of overlays.contours || []) {
      ctx.save();
      ctx.strokeStyle = INK; ctx.lineWidth = ct.width || 2;
      ctx.setLineDash(ct.dash ? [6, 5] : []);
      ctx.beginPath();
      for (const [a, b] of ct.segs) { ctx.moveTo(this.sx(a[0]), this.sy(a[1])); ctx.lineTo(this.sx(b[0]), this.sy(b[1])); }
      ctx.stroke();
      ctx.restore();
    }

    if (overlays.query && overlays.radius) {
      ctx.save();
      const rx = Math.abs(this.sx(overlays.query.x + overlays.radius) - this.sx(overlays.query.x));
      const ry = Math.abs(this.sy(overlays.query.y + overlays.radius) - this.sy(overlays.query.y));
      ctx.setLineDash([5, 4]); ctx.strokeStyle = INK; ctx.fillStyle = POS;
      ctx.beginPath(); ctx.ellipse(this.sx(overlays.query.x), this.sy(overlays.query.y), rx, ry, 0, 0, Math.PI * 2);
      ctx.globalAlpha = 0.06; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
      ctx.restore();
    }
    if (overlays.query && overlays.neighbors) {
      ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = 1.2;
      for (const nb of overlays.neighbors) {
        ctx.beginPath(); ctx.moveTo(this.sx(overlays.query.x), this.sy(overlays.query.y)); ctx.lineTo(this.sx(nb.x), this.sy(nb.y)); ctx.stroke();
      }
      ctx.restore();
    }

    const r = this.w < 360 ? 3.2 : 4;
    for (const p of points) {
      if (p.test) continue;
      drawMarker(ctx, SHAPES[p.cls % SHAPES.length], this.sx(p.x), this.sy(p.y), r, CLASS_COLORS[p.cls % CLASS_COLORS.length], { alpha: 0.55 });
    }
    for (const p of points) {
      if (!p.test) continue;
      drawMarker(ctx, SHAPES[p.cls % SHAPES.length], this.sx(p.x), this.sy(p.y), r + 0.6, CLASS_COLORS[p.cls % CLASS_COLORS.length], { outline: INK });
    }

    ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = 1.4;
    for (const ring of overlays.rings || []) { ctx.beginPath(); ctx.arc(this.sx(ring.x), this.sy(ring.y), r + 4.5, 0, Math.PI * 2); ctx.stroke(); }
    if (overlays.neighbors) {
      overlays.neighbors.forEach((nb, i) => {
        ctx.beginPath(); ctx.arc(this.sx(nb.x), this.sy(nb.y), r + 5, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = INK; ctx.font = '600 11px system-ui, sans-serif';
        ctx.fillText(String(i + 1), this.sx(nb.x) + r + 6, this.sy(nb.y) - r - 4);
      });
    }
    ctx.restore();

    if (overlays.query) this.star(this.sx(overlays.query.x), this.sy(overlays.query.y), 9);

    if (overlays.labels) {
      ctx.save(); ctx.fillStyle = LABEL; ctx.font = '11px system-ui, sans-serif';
      ctx.textAlign = 'right'; ctx.fillText(overlays.labels.x, this.w - 6, this.h - 6);
      ctx.textAlign = 'left'; ctx.fillText(overlays.labels.y, 6, 14);
      ctx.restore();
    }
  }

  star(x, y, R) {
    const ctx = this.ctx;
    ctx.save(); ctx.beginPath();
    for (let i = 0; i < 10; i++) {
      const rr = i % 2 ? R * 0.45 : R;
      const a = -Math.PI / 2 + (i * Math.PI) / 5;
      ctx[i ? 'lineTo' : 'moveTo'](x + rr * Math.cos(a), y + rr * Math.sin(a));
    }
    ctx.closePath(); ctx.fillStyle = INK; ctx.strokeStyle = SURFACE; ctx.lineWidth = 1.5; ctx.fill(); ctx.stroke();
    ctx.restore();
  }
}
