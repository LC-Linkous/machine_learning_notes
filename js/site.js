// The top-bar actions shared by every page: dark / light mode, Reset, Share link, Report a
// problem, Source and About. Pages with state of their own (the trainer and the topic map) call
// registerPage() to say how to build their share link, how to reset, and how to redraw their
// plots when the theme changes. Pages that don't register share their plain address.
//
// The theme choice is remembered in this browser only (not in share links, so a link from an
// instructor never forces a theme on a student). With no choice, the system setting decides.

import { setPaletteTheme } from './viz/palette.js';

export const REPO = 'https://github.com/LC-Linkous/machine_learning_notes';
const THEME_KEY = 'ml-notes-theme';

const page = { shareUrl: null, shareNote: null, reset: null, onTheme: [] };
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- theme
export function currentTheme() {
  return document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
}

function storedTheme() {
  try { const t = localStorage.getItem(THEME_KEY); return t === 'dark' || t === 'light' ? t : null; } catch { return null; }
}

function systemTheme() {
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function applyTheme(t) {
  const changed = currentTheme() !== t;
  document.documentElement.dataset.theme = t;
  setPaletteTheme(t);
  syncThemeButton();
  if (changed) for (const fn of page.onTheme) fn(t);
}

function syncThemeButton() {
  const b = $('theme-btn');
  if (!b) return;
  const dark = currentTheme() === 'dark';
  b.setAttribute('aria-pressed', String(dark));
  b.textContent = dark ? 'Light mode' : 'Dark mode';
  b.title = dark ? 'Switch to the light theme' : 'Switch to the dark theme';
}

// ---------------------------------------------------------------- share and report
/** The link that reproduces this view: the page's own builder, or the current address. */
export function shareUrl() {
  try { if (page.shareUrl) return page.shareUrl(); } catch { /* fall back to the address bar */ }
  return window.location.href;
}

/** New-issue address for the bug form with this view's share link and the browser filled in. */
export function reportUrl(link = shareUrl()) {
  const q = new URLSearchParams({ template: 'bug_report.yml', share_link: link, browser: navigator.userAgent.slice(0, 200) });
  return `${REPO}/issues/new?${q.toString()}`;
}

async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch {
    // Older browsers, or the clipboard API blocked: copy through a temporary text box.
    const ta = document.createElement('textarea');
    ta.value = text; ta.setAttribute('readonly', ''); ta.className = 'visually-hidden';
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch { ok = false; }
    ta.remove();
    return ok;
  }
}

let flashTimer = null;
/** A short message at the bottom of the screen (also read out by screen readers). */
export function flash(text) {
  let n = $('flash');
  if (!n) {
    n = document.createElement('div');
    n.id = 'flash'; n.className = 'flash'; n.setAttribute('role', 'status'); n.hidden = true;
    document.body.appendChild(n);
  }
  n.textContent = text; n.hidden = false;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => { n.hidden = true; }, 2400);
}

async function share() {
  const url = shareUrl();
  const ok = await copyText(url);
  const note = page.shareNote?.() ?? '';
  flash(ok ? `Link copied${note ? ` ${note}` : ''}` : 'Copy failed: use the address bar');
}

// ---------------------------------------------------------------- page hooks
/**
 * shareUrl(): the address that reproduces this view.
 * shareNote(): optional text added to "Link copied", e.g. what the link leaves out.
 * reset(): put the page back to its defaults. Shows the Reset button.
 * onTheme(theme): redraw canvases and SVGs after the theme changes.
 */
export function registerPage({ shareUrl: s, shareNote, reset, onTheme } = {}) {
  if (s) page.shareUrl = s;
  if (shareNote) page.shareNote = shareNote;
  if (reset) {
    page.reset = reset;
    const b = $('reset-btn');
    if (b) b.hidden = false;
  }
  if (onTheme) page.onTheme.push(onTheme);
}

// ---------------------------------------------------------------- wiring
function init() {
  applyTheme(storedTheme() ?? currentTheme());
  $('theme-btn')?.addEventListener('click', () => {
    const t = currentTheme() === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem(THEME_KEY, t); } catch { /* private mode: the toggle still works for this visit */ }
    applyTheme(t);
  });
  window.matchMedia?.('(prefers-color-scheme: dark)').addEventListener?.('change', () => {
    if (!storedTheme()) applyTheme(systemTheme());
  });

  $('share-btn')?.addEventListener('click', share);
  $('reset-btn')?.addEventListener('click', () => {
    if (!page.reset) return;
    page.reset();
    flash('Reset to the defaults');
  });

  // Fill in the report link just before it is followed, so it carries the current view.
  const report = $('report-btn');
  if (report) {
    const fill = () => { report.href = reportUrl(); };
    report.addEventListener('pointerdown', fill);
    report.addEventListener('focus', fill);
    report.addEventListener('click', fill);
  }
}

init();
