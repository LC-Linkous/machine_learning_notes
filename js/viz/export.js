// Save the plot, network and loss chart as image files (for slides and handouts).

import { CLASS_COLORS, SHAPES, INK, MUTED, drawMarker } from './palette.js';

// Saved files are always light (white card, dark text) so they print and sit on slides cleanly;
// the trainer switches the palette to light while it captures (see save() in js/trainer.js).

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

const toBlob = (canvas) => new Promise((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('could not encode image'))), 'image/png'));

/**
 * Copy a canvas onto a white card with a title line above and, optionally, a class legend below.
 * title and legend names are drawn as canvas text, so nothing is interpreted as markup.
 */
export async function canvasToPng(src, { title = '', legend = null } = {}) {
  const scale = src.width / (src.clientWidth || src.width);
  const pad = Math.round(16 * scale), titleH = title ? Math.round(26 * scale) : 0, legendH = legend ? Math.round(26 * scale) : 0;
  const out = document.createElement('canvas');
  out.width = src.width + pad * 2;
  out.height = src.height + pad * 2 + titleH + legendH;
  const ctx = out.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, out.width, out.height);
  if (title) {
    ctx.fillStyle = INK;
    ctx.font = `600 ${Math.round(14 * scale)}px system-ui, sans-serif`;
    ctx.fillText(title, pad, pad + Math.round(14 * scale));
  }
  ctx.drawImage(src, pad, pad + titleH);
  if (legend) {
    let x = pad;
    const y = pad + titleH + src.height + Math.round(16 * scale);
    ctx.font = `${Math.round(12 * scale)}px system-ui, sans-serif`;
    legend.forEach((name, i) => {
      drawMarker(ctx, SHAPES[i % SHAPES.length], x + 5 * scale, y - 4 * scale, 4.5 * scale, CLASS_COLORS[i % CLASS_COLORS.length]);
      ctx.fillStyle = MUTED;
      const label = name.length > 24 ? `${name.slice(0, 23)}…` : name;
      ctx.fillText(label, x + 14 * scale, y);
      x += 14 * scale + ctx.measureText(label).width + 18 * scale;
    });
  }
  return toBlob(out);
}

/** A standalone SVG file of the network drawing. */
export function svgFile(svg) {
  const clone = svg.cloneNode(true);
  const vb = (svg.getAttribute('viewBox') || '0 0 800 400').split(/\s+/).map(Number);
  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  clone.setAttribute('width', String(vb[2]));
  clone.setAttribute('height', String(vb[3]));
  const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
  bg.setAttribute('width', '100%'); bg.setAttribute('height', '100%'); bg.setAttribute('fill', '#ffffff');
  clone.insertBefore(bg, clone.firstChild);
  const text = new XMLSerializer().serializeToString(clone);
  return { text, width: vb[2], height: vb[3] };
}

export function svgToSvgBlob(svg) {
  return new Blob([`<?xml version="1.0" encoding="UTF-8"?>\n${svgFile(svg).text}`], { type: 'image/svg+xml' });
}

/** Rasterize the network SVG to PNG at 2× size. */
export function svgToPng(svg, scale = 2) {
  const { text, width, height } = svgFile(svg);
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement('canvas');
      c.width = width * scale; c.height = height * scale;
      const ctx = c.getContext('2d');
      ctx.drawImage(img, 0, 0, c.width, c.height);
      toBlob(c).then(resolve, reject);
    };
    img.onerror = () => reject(new Error('could not draw the network'));
    img.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(text)}`;
  });
}
