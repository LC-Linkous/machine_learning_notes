// Class colours and marker shapes. Shapes change along with colour so classes
// can be told apart without relying on colour alone.
//
// Colours follow the light / dark theme. They are live bindings (`export let`), so a module
// that imports INK reads the current value each time it draws; js/site.js calls
// setPaletteTheme() and the page redraws. Saved images always use the light palette.

const THEMES = {
  light: {
    classes: ['#ea580c', '#2563eb', '#0f766e', '#7c3aed', '#db2777', '#65a30d', '#92400e', '#475569', '#0891b2', '#ca8a04'],
    ink: '#1e1e1e', muted: '#5f5f5a', pos: '#2563eb', neg: '#ea580c',
    surface: '#ffffff', panel: '#fafaf8', line: '#d4d4d0', grid: 'rgba(0,0,0,0.12)', label: 'rgba(30,30,30,0.75)',
  },
  dark: {
    classes: ['#fb923c', '#60a5fa', '#2dd4bf', '#a78bfa', '#f472b6', '#a3e635', '#d6a35c', '#94a3b8', '#22d3ee', '#facc15'],
    ink: '#e6e6e1', muted: '#a3a39c', pos: '#6b9cf5', neg: '#f0884a',
    surface: '#1c1d20', panel: '#232428', line: '#3d3e43', grid: 'rgba(255,255,255,0.16)', label: 'rgba(230,230,225,0.8)',
  },
};

export let CLASS_COLORS = THEMES.light.classes;
export const SHAPES = ['square', 'circle', 'triangle', 'diamond', 'cross', 'circle', 'square', 'triangle', 'diamond', 'cross'];

export let POS = THEMES.light.pos;
export let NEG = THEMES.light.neg;
export let INK = THEMES.light.ink;
export let MUTED = THEMES.light.muted;
/** Card background (markers drawn hollow, network nodes, the plot's star outline). */
export let SURFACE = THEMES.light.surface;
/** Plot background when there is no shading yet. */
export let PANEL = THEMES.light.panel;
export let LINE = THEMES.light.line;
export let GRID = THEMES.light.grid;
export let LABEL = THEMES.light.label;
export let paletteTheme = 'light';

export function hexToRgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function setPaletteTheme(name) {
  const t = THEMES[name] ? name : 'light';
  const p = THEMES[t];
  paletteTheme = t;
  CLASS_COLORS = p.classes;
  POS = p.pos; NEG = p.neg; INK = p.ink; MUTED = p.muted;
  SURFACE = p.surface; PANEL = p.panel; LINE = p.line; GRID = p.grid; LABEL = p.label;
}

/** rgb() string `mix` of the way from the card background to `rgb` (0 = background, 1 = colour). */
export function tint(rgb, mix) {
  const s = hexToRgb(SURFACE);
  return `rgb(${rgb.map((c, i) => Math.round(s[i] + (c - s[i]) * mix)).join(',')})`;
}

// theme-init.js has already set data-theme on <html> before any module runs.
if (typeof document !== 'undefined' && document.documentElement?.dataset.theme === 'dark') setPaletteTheme('dark');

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
  else { ctx.fillStyle = SURFACE; ctx.fill(); }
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
