// Loss-over-time line chart on a canvas: solid line for train, dashed for test.

import { INK, MUTED } from './palette.js';

export function drawLossChart(canvas, train, test, maxEpochs, marker = null, extra = null) {
  const ctx = canvas.getContext('2d');
  const cssW = canvas.clientWidth || 300, cssH = canvas.clientHeight || 130;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(cssW * dpr)) canvas.width = Math.round(cssW * dpr);
  if (canvas.height !== Math.round(cssH * dpr)) canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const L = 34, R = 8, T = 8, B = 18;
  const w = cssW - L - R, h = cssH - T - B;
  const all = [...train, ...test].filter(Number.isFinite);
  const yMax = all.length ? Math.max(...all) * 1.05 || 1 : 1;
  const xMax = Math.max(maxEpochs, train.length - 1, 1);

  ctx.strokeStyle = '#d4d4d0'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(L, T); ctx.lineTo(L, T + h); ctx.lineTo(L + w, T + h); ctx.stroke();
  ctx.fillStyle = MUTED; ctx.font = '10px system-ui, sans-serif';
  ctx.textAlign = 'right';
  ctx.fillText(yMax >= 10 ? yMax.toFixed(0) : yMax.toFixed(2), L - 4, T + 8);
  ctx.fillText('0', L - 4, T + h);
  ctx.fillText(`epoch ${train.length ? train.length - 1 : 0}`, L + w, cssH - 4);

  const line = (arr, dash) => {
    if (arr.length < 1) return;
    ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = 2; ctx.setLineDash(dash ? [5, 4] : []);
    ctx.beginPath();
    arr.forEach((v, i) => {
      const x = L + (i / xMax) * w, y = T + h - (Math.min(v, yMax) / yMax) * h;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke(); ctx.restore();
  };
  line(train, false);
  line(test, true);
  if (extra && extra.length) {
    ctx.save(); ctx.globalAlpha = 0.55; line(extra, true); ctx.restore();
  }
  if (marker != null) {
    // replay position
    const x = L + (marker / xMax) * w;
    ctx.save(); ctx.strokeStyle = '#2563eb'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, T + h); ctx.stroke(); ctx.restore();
  }
}
