// Class colours and marker shapes. Shapes change along with colour so classes
// can be told apart without relying on colour alone.

export const CLASS_COLORS = ['#ea580c', '#2563eb', '#0f766e', '#7c3aed', '#db2777', '#65a30d', '#92400e', '#475569', '#0891b2', '#ca8a04'];
export const SHAPES = ['square', 'circle', 'triangle', 'diamond', 'cross', 'circle', 'square', 'triangle', 'diamond', 'cross'];

export const POS = '#2563eb';
export const NEG = '#ea580c';
export const INK = '#1e1e1e';
export const MUTED = '#5f5f5a';

export function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/** Draw a class marker on a 2D canvas context. */
export function drawMarker(ctx, shape, x, y, r, color, { filled = true, alpha = 1, outline = null } = {}) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.beginPath();
  switch (shape) {
    case 'square': ctx.rect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7); break;
    case 'triangle': ctx.moveTo(x, y - r * 1.1); ctx.lineTo(x + r, y + r * 0.8); ctx.lineTo(x - r, y + r * 0.8); ctx.closePath(); break;
    case 'diamond': ctx.moveTo(x, y - r * 1.15); ctx.lineTo(x + r * 1.15, y); ctx.lineTo(x, y + r * 1.15); ctx.lineTo(x - r * 1.15, y); ctx.closePath(); break;
    case 'cross':
      ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r);
      ctx.strokeStyle = color; ctx.lineWidth = 2.2; ctx.stroke(); ctx.restore(); return;
    default: ctx.arc(x, y, r, 0, Math.PI * 2);
  }
  if (filled) { ctx.fillStyle = color; ctx.fill(); }
  else { ctx.fillStyle = '#ffffff'; ctx.fill(); }
  ctx.lineWidth = filled ? 1 : 1.6;
  ctx.strokeStyle = outline || color;
  ctx.stroke();
  ctx.restore();
}

/** A small inline SVG marker for legends (built with DOM calls, no HTML strings). */
export function markerSvg(classIndex, size = 12) {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('width', size); svg.setAttribute('height', size);
  svg.setAttribute('viewBox', '0 0 12 12'); svg.setAttribute('aria-hidden', 'true');
  const color = CLASS_COLORS[classIndex % CLASS_COLORS.length];
  const shape = SHAPES[classIndex % SHAPES.length];
  let el;
  if (shape === 'circle') { el = document.createElementNS(NS, 'circle'); el.setAttribute('cx', 6); el.setAttribute('cy', 6); el.setAttribute('r', 4.5); }
  else if (shape === 'square') { el = document.createElementNS(NS, 'rect'); el.setAttribute('x', 2); el.setAttribute('y', 2); el.setAttribute('width', 8); el.setAttribute('height', 8); }
  else if (shape === 'triangle') { el = document.createElementNS(NS, 'path'); el.setAttribute('d', 'M6 1.5L10.5 10H1.5Z'); }
  else if (shape === 'diamond') { el = document.createElementNS(NS, 'path'); el.setAttribute('d', 'M6 1L11 6L6 11L1 6Z'); }
  else { el = document.createElementNS(NS, 'path'); el.setAttribute('d', 'M2 2L10 10M10 2L2 10'); el.setAttribute('stroke-width', '2'); el.setAttribute('fill', 'none'); }
  el.setAttribute(shape === 'cross' ? 'stroke' : 'fill', color);
  svg.appendChild(el);
  return svg;
}
