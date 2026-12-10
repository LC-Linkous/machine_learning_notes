// Topic map, timeline and progress view for the course notes.
// Content comes from notes/topics.json and notes/timeline.json. Text is put on the page with
// textContent; equations are drawn with katex.render (DOM nodes, no HTML strings).

import { buildQuery } from './params.js';
import { WIDGETS } from './widgets.js';
import { encodeProgress, decodeProgress } from './progress-code.js';
import { registerPage } from './site.js';

const $ = (id) => document.getElementById(id);
function make(tag, opts = {}, children = []) {
  const e = document.createElement(tag);
  if (opts.cls) e.className = opts.cls;
  if (opts.text != null) e.textContent = opts.text;
  if (opts.attrs) for (const [k, v] of Object.entries(opts.attrs)) e.setAttribute(k, v);
  for (const c of children) if (c) e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c);
  return e;
}
const clear = (e) => { while (e.firstChild) e.removeChild(e.firstChild); };

const MARKS = ['shaky', 'okay', 'solid'];
const STORE_KEY = 'ml-notes-marks-v1';
const VIEWS = ['map', 'timeline', 'progress'];

const state = { widget: null, stages: [], topics: [], byId: new Map(), events: [], marks: {}, current: null, view: 'map' };

// ---------------------------------------------------------------- marks (saved in this browser only)
function loadMarks() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || '{}');
    const marks = {};
    // Only keep known topic ids and known values; anything else in storage is ignored.
    if (raw && typeof raw === 'object') for (const t of state.topics) if (MARKS.includes(raw[t.id])) marks[t.id] = raw[t.id];
    return marks;
  } catch { return {}; }
}
function saveMarks() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state.marks)); } catch { /* storage may be off; marks last for this visit */ }
}
function setMark(id, mark) {
  if (MARKS.includes(mark)) state.marks[id] = mark; else delete state.marks[id];
  saveMarks();
  renderMarkDots();
  if (state.view === 'progress') renderProgress();
}
const dot = (id) => make('span', { cls: `dot ${state.marks[id] || ''}`.trim(), attrs: { 'aria-hidden': 'true', 'data-dot': id } });
function renderMarkDots() {
  document.querySelectorAll('[data-dot]').forEach((d) => { d.className = `dot ${state.marks[d.dataset.dot] || ''}`.trim(); });
  document.querySelectorAll('.topic-node').forEach((b) => {
    const m = state.marks[b.dataset.id];
    b.setAttribute('aria-label', `${state.byId.get(b.dataset.id).title}${m ? ` (marked ${m})` : ''}`);
  });
}

// ---------------------------------------------------------------- map
function renderMap() {
  const map = $('map');
  clear(map);
  map.style.setProperty('--stages', String(state.stages.length));
  for (const stage of state.stages) {
    const col = make('div', { cls: 'stage' }, [make('h2', { cls: 'stage-title', text: stage.title })]);
    for (const t of state.topics.filter((x) => x.stage === stage.id)) {
      const btn = make('button', { cls: 'topic-node', attrs: { type: 'button', 'data-id': t.id } }, [dot(t.id), make('span', { text: t.title })]);
      btn.addEventListener('click', () => openTopic(t.id));
      col.appendChild(btn);
    }
    map.appendChild(col);
  }
  renderMarkDots();
  requestAnimationFrame(drawArrows);
}

function drawArrows() {
  const svg = $('map-arrows');
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  if ($('view-map').hidden) return;
  const box = $('view-map').getBoundingClientRect();
  const nodes = new Map([...document.querySelectorAll('.topic-node')].map((n) => [n.dataset.id, n.getBoundingClientRect()]));
  const NS = 'http://www.w3.org/2000/svg';
  const defs = document.createElementNS(NS, 'defs');
  const marker = document.createElementNS(NS, 'marker');
  for (const [k, v] of Object.entries({ id: 'arrow', viewBox: '0 0 10 10', refX: '9', refY: '5', markerWidth: '7', markerHeight: '7', orient: 'auto-start-reverse' })) marker.setAttribute(k, v);
  const tip = document.createElementNS(NS, 'path');
  tip.setAttribute('d', 'M0 0L10 5L0 10z'); tip.setAttribute('class', 'arrow-tip');
  marker.appendChild(tip); defs.appendChild(marker); svg.appendChild(defs);
  for (const t of state.topics) {
    const to = nodes.get(t.id);
    for (const req of t.requires) {
      const from = nodes.get(req);
      if (!from || !to) continue;
      let d;
      if (Math.abs(from.left - to.left) < 4) {
        // same column: a short arrow straight down (or a curve on the left if topics in between)
        const x = from.left + from.width / 2 - box.left, y1 = from.bottom - box.top, y2 = to.top - box.top;
        const gap = to.top - from.bottom;
        if (gap > 0 && gap < 30) d = `M${x} ${y1} L${x} ${y2}`;
        else {
          const lx = from.left - box.left, ty1 = from.top + from.height / 2 - box.top, ty2 = to.top + to.height / 2 - box.top;
          d = `M${lx} ${ty1} C${lx - 22} ${ty1}, ${lx - 22} ${ty2}, ${lx} ${ty2}`;
        }
      } else {
        const fwd = from.left < to.left;
        const x1 = (fwd ? from.right : from.left) - box.left, y1 = from.top + from.height / 2 - box.top;
        const x2 = (fwd ? to.left : to.right) - box.left, y2 = to.top + to.height / 2 - box.top;
        const mid = (x1 + x2) / 2;
        d = `M${x1} ${y1} C${mid} ${y1}, ${mid} ${y2}, ${x2} ${y2}`;
      }
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('d', d);
      p.setAttribute('marker-end', 'url(#arrow)');
      if (state.current && (state.current === t.id || state.current === req)) p.setAttribute('class', 'hot');
      svg.appendChild(p);
    }
  }
}

// ---------------------------------------------------------------- timeline
function renderTimeline() {
  const ol = $('timeline');
  clear(ol);
  const eras = [[0, 'Before computers'], [1940, 'First neurons and learning rules'], [1970, 'Backpropagation and kernels'], [2000, 'Deep learning']];
  let era = -1;
  for (const ev of state.events) {
    const e = eras.findLastIndex(([start]) => ev.year >= start);
    if (e !== era) { era = e; ol.appendChild(make('li', { cls: 'era', text: eras[e][1] })); }
    const li = make('li', {}, [
      make('span', { cls: 'year', text: String(ev.year) }),
      make('span', { cls: 'ev-title', text: ev.title }),
      make('span', { cls: 'who', text: ev.who }),
      make('p', { cls: 'ev-note', text: ev.note }),
    ]);
    const t = state.byId.get(ev.topic);
    if (t) {
      const btn = make('button', { cls: 'chip-btn', attrs: { type: 'button' } }, [dot(t.id), `Topic: ${t.title}`]);
      btn.addEventListener('click', () => openTopic(t.id));
      li.appendChild(btn);
    }
    ol.appendChild(li);
  }
  renderMarkDots();
}

// ---------------------------------------------------------------- progress
function renderProgress() {
  $('progress-code').textContent = encodeProgress(state.topics.map((t) => t.id), state.marks);
  const counts = $('progress-counts');
  clear(counts);
  const groups = { shaky: [], okay: [], solid: [], none: [] };
  for (const t of state.topics) groups[state.marks[t.id] || 'none'].push(t);
  const labels = { shaky: 'Shaky: review these first', okay: 'Okay', solid: 'Solid', none: 'Not marked yet' };
  for (const key of ['shaky', 'okay', 'solid', 'none']) {
    counts.appendChild(make('div', { cls: 'count' }, [make('strong', { text: String(groups[key].length) }), make('span', {}, [make('span', { cls: `dot ${key === 'none' ? '' : key}`.trim(), attrs: { 'aria-hidden': 'true' } }), key === 'none' ? 'not marked' : key])]));
  }
  const box = $('progress-groups');
  clear(box);
  for (const key of ['shaky', 'okay', 'solid', 'none']) {
    if (!groups[key].length) continue;
    const ul = make('ul');
    for (const t of groups[key]) {
      const b = make('button', { cls: 'link-like', text: t.title, attrs: { type: 'button' } });
      b.addEventListener('click', () => openTopic(t.id));
      ul.appendChild(make('li', {}, [b]));
    }
    box.appendChild(make('section', { cls: 'group' }, [make('h3', {}, [make('span', { cls: `dot ${key === 'none' ? '' : key}`.trim(), attrs: { 'aria-hidden': 'true' } }), labels[key]]), ul]));
  }
}

let clearArmed = false;
$('btn-clear').addEventListener('click', () => {
  const btn = $('btn-clear');
  if (!clearArmed) {
    clearArmed = true;
    btn.textContent = 'Click again to clear all marks';
    setTimeout(() => { clearArmed = false; btn.textContent = 'Clear marks'; }, 4000);
    return;
  }
  clearArmed = false;
  btn.textContent = 'Clear marks';
  state.marks = {};
  saveMarks();
  renderMarkDots();
  renderProgress();
});
$('btn-print').addEventListener('click', () => window.print());

$('btn-copy-code').addEventListener('click', async () => {
  const code = $('progress-code').textContent;
  try { await navigator.clipboard.writeText(code); $('code-msg').textContent = 'Code copied.'; } catch { $('code-msg').textContent = 'Select the code and copy it.'; }
});
let loadArmed = false;
$('btn-load-code').addEventListener('click', () => {
  const res = decodeProgress(state.topics.map((t) => t.id), $('code-in').value);
  if (res.error) { $('code-msg').textContent = res.error; return; }
  const n = Object.keys(state.marks).length;
  if (n && !loadArmed) {
    loadArmed = true;
    $('code-msg').textContent = `This replaces your ${n} current mark${n === 1 ? '' : 's'}. Click Load again to confirm.`;
    setTimeout(() => { loadArmed = false; }, 5000);
    return;
  }
  loadArmed = false;
  state.marks = res.marks;
  saveMarks();
  renderMarkDots();
  renderProgress();
  $('code-msg').textContent = `Loaded ${Object.keys(res.marks).length} marks.`;
});

// ---------------------------------------------------------------- topic panel
function renderEquation(tex) {
  const el = make('div', { cls: 'eq-math' });
  const katex = window.katex;
  if (!katex) { el.textContent = tex; return el; }
  try {
    // trust: false blocks \href, \url, \htmlClass and similar; errors show the TeX instead of throwing.
    katex.render(tex, el, { displayMode: true, throwOnError: false, trust: false, strict: 'ignore', maxSize: 20, maxExpand: 200, output: 'htmlAndMathml' });
  } catch {
    el.textContent = tex;
    el.classList.add('eq-error');
  }
  return el;
}

function tryLink(t, item) {
  const a = make('a', { cls: 'try' }, [
    make('span', { cls: 'play', attrs: { 'aria-hidden': 'true' }, text: '▶' }),
    make('span', {}, [make('strong', { text: item.label }), make('span', { cls: 'note', text: item.note || '' })]),
  ]);
  a.href = `trainer.html?${buildQuery({ ...item.settings, from: t.id })}`; // buildQuery keeps only whitelisted settings
  return a;
}

/** "Predict before you click": the student commits to an answer before the link appears. */
function renderAsk(t, item) {
  const box = make('div', { cls: 'ask' });
  const qid = `ask-${t.id}-${t.tryIt.indexOf(item)}`;
  box.appendChild(make('p', { cls: 'small hint', text: `Before you try "${item.label}": make a prediction.` }));
  box.appendChild(make('p', { text: item.ask.question, attrs: { id: qid } }));
  const opts = make('div', { cls: 'opts', attrs: { role: 'group', 'aria-labelledby': qid } });
  item.ask.options.forEach((o, i) => {
    const b = make('button', { cls: 'opt', text: o, attrs: { type: 'button' } });
    b.addEventListener('click', () => {
      opts.querySelectorAll('button').forEach((x) => { x.disabled = true; });
      b.classList.add('chosen');
      b.setAttribute('aria-pressed', 'true');
      box.appendChild(make('p', { cls: 'small', text: `You said: ${o}. Now run it and see.` }));
      box.appendChild(tryLink(t, item));
      const det = make('details', {}, [make('summary', { text: 'Answer and why' }), make('p', { cls: 'small', text: `${item.ask.options[item.ask.answer]}. ${item.ask.explain}` })]);
      box.appendChild(det);
      void i;
    });
    opts.appendChild(b);
  });
  box.appendChild(opts);
  return box;
}

/** Self-check questions. When all are answered, suggest a mark (the student decides). */
function renderQuiz(t) {
  const box = $('topic-quiz'); clear(box);
  const result = $('quiz-result'); clear(result); result.hidden = true;
  const qs = t.quiz || [];
  $('quiz-box').hidden = !qs.length;
  const answers = new Array(qs.length).fill(null);
  qs.forEach((q, qi) => {
    const qid = `quiz-${t.id}-${qi}`;
    const wrap = make('div', { cls: 'quiz-q' }, [make('p', { cls: 'q', text: `${qi + 1}. ${q.q}`, attrs: { id: qid } })]);
    const opts = make('div', { cls: 'opts', attrs: { role: 'group', 'aria-labelledby': qid } });
    q.options.forEach((o, oi) => {
      const b = make('button', { cls: 'opt', text: o, attrs: { type: 'button' } });
      b.addEventListener('click', () => {
        if (answers[qi] !== null) return;
        answers[qi] = oi === q.answer;
        opts.querySelectorAll('button').forEach((x, xi) => {
          x.disabled = true;
          if (xi === q.answer) x.classList.add('right');
          else if (xi === oi) x.classList.add('wrong');
        });
        const fb = make('p', { cls: 'feedback' }, [make('strong', { cls: answers[qi] ? 'ok' : 'no', text: answers[qi] ? 'Right. ' : 'Not quite. ' }), q.explain]);
        wrap.appendChild(fb);
        if (answers.every((a) => a !== null)) suggestMark(t, answers.filter(Boolean).length, qs.length);
      });
      opts.appendChild(b);
    });
    wrap.appendChild(opts);
    box.appendChild(wrap);
  });
}

function suggestMark(t, right, total) {
  const mark = right === total ? 'solid' : right === 0 ? 'shaky' : 'okay';
  const result = $('quiz-result'); clear(result); result.hidden = false;
  result.appendChild(make('span', { text: `You got ${right} of ${total}. Mark this topic as ${mark}?` }));
  const yes = make('button', { cls: 'btn sm', text: `Mark ${mark}`, attrs: { type: 'button' } });
  yes.addEventListener('click', () => {
    setMark(t.id, mark);
    for (const b of $('mark-seg').querySelectorAll('[role="radio"]')) b.setAttribute('aria-checked', String(b.dataset.value === mark));
    clear(result);
    result.appendChild(make('span', { text: `Marked ${mark}.` }));
  });
  result.appendChild(yes);
}

function topicChip(id) {
  const t = state.byId.get(id);
  const b = make('button', { cls: 'chip-btn', attrs: { type: 'button' } }, [dot(id), t.title]);
  b.addEventListener('click', () => openTopic(id));
  return b;
}

function openTopic(id, { focus = true, updateHash = true } = {}) {
  const t = state.byId.get(id);
  if (!t) return;
  state.current = id;
  const stage = state.stages.find((s) => s.id === t.stage);
  $('topic-stage').textContent = stage ? stage.title : '';
  $('topic-title').textContent = t.title;
  $('topic-summary').textContent = t.summary;
  const pts = $('topic-points'); clear(pts);
  for (const p of t.points || []) pts.appendChild(make('li', { text: p }));

  const eqs = $('topic-equations'); clear(eqs);
  $('eq-h').hidden = !t.equations.length;
  for (const eq of t.equations) eqs.appendChild(make('figure', { cls: 'eq' }, [renderEquation(eq.tex), eq.caption ? make('figcaption', { cls: 'eq-caption', text: eq.caption }) : null]));

  const tries = $('topic-try'); clear(tries);
  $('try-h').hidden = !t.tryIt.length;
  for (const item of t.tryIt) tries.appendChild(item.ask ? renderAsk(t, item) : tryLink(t, item));

  const wbox = $('topic-widget'); clear(wbox);
  if (state.widget && state.widget.stop) state.widget.stop();
  state.widget = t.widget && WIDGETS[t.widget] ? WIDGETS[t.widget]() : null;
  $('widget-h').hidden = !state.widget;
  if (state.widget) wbox.appendChild(state.widget);

  renderQuiz(t);

  const req = $('topic-requires'); clear(req);
  for (const r of t.requires) req.appendChild(topicChip(r));
  if (!t.requires.length) req.appendChild(make('span', { cls: 'hint', text: 'Start here' }));
  const leads = $('topic-leads'); clear(leads);
  const next = state.topics.filter((x) => x.requires.includes(t.id));
  for (const n of next) leads.appendChild(topicChip(n.id));
  if (!next.length) leads.appendChild(make('span', { cls: 'hint', text: '–' }));

  for (const b of $('mark-seg').querySelectorAll('[role="radio"]')) b.setAttribute('aria-checked', String(state.marks[id] === b.dataset.value));
  $('topic-pdf').textContent = 'Class notes (PDF) will be linked here.';

  document.querySelectorAll('.topic-node').forEach((n) => n.setAttribute('aria-current', String(n.dataset.id === id)));
  $('topic-panel').hidden = false;
  renderMarkDots();
  requestAnimationFrame(drawArrows);
  if (updateHash && window.location.hash !== `#${id}`) history.replaceState(null, '', `#${id}`);
  if (focus) $('topic-title').focus();
}

function closeTopic() {
  const was = state.current;
  state.current = null;
  $('topic-panel').hidden = true;
  document.querySelectorAll('.topic-node').forEach((n) => n.setAttribute('aria-current', 'false'));
  history.replaceState(null, '', window.location.pathname + window.location.search);
  requestAnimationFrame(drawArrows);
  const node = document.querySelector(`.topic-node[data-id="${CSS.escape(was || '')}"]`);
  if (node && !$('view-map').hidden) node.focus();
}
$('btn-close').addEventListener('click', closeTopic);
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.current) closeTopic(); });

$('mark-seg').querySelectorAll('[role="radio"]').forEach((b) => b.addEventListener('click', () => {
  if (!state.current) return;
  const same = state.marks[state.current] === b.dataset.value;
  setMark(state.current, same ? null : b.dataset.value); // clicking the current mark again clears it
  for (const x of $('mark-seg').querySelectorAll('[role="radio"]')) x.setAttribute('aria-checked', String(!same && x === b));
}));

// ---------------------------------------------------------------- views
function showView(view) {
  if (!VIEWS.includes(view)) return;
  state.view = view;
  for (const v of VIEWS) {
    $(`tab-${v}`).setAttribute('aria-selected', String(v === view));
    $(`view-${v}`).hidden = v !== view;
  }
  if (view === 'timeline') renderTimeline();
  if (view === 'progress') renderProgress();
  requestAnimationFrame(drawArrows);
}
VIEWS.forEach((v) => $(`tab-${v}`).addEventListener('click', () => showView(v)));

function routeFromHash() {
  const h = decodeURIComponent(window.location.hash.slice(1));
  if (VIEWS.includes(h)) showView(h);
  else if (state.byId.has(h)) openTopic(h, { focus: false, updateHash: false });
}
window.addEventListener('hashchange', routeFromHash);

// ---------------------------------------------------------------- start
async function start() {
  try {
    const [topics, timeline] = await Promise.all([
      fetch('notes/topics.json').then((r) => { if (!r.ok) throw new Error(`topics: HTTP ${r.status}`); return r.json(); }),
      fetch('notes/timeline.json').then((r) => { if (!r.ok) throw new Error(`timeline: HTTP ${r.status}`); return r.json(); }),
    ]);
    state.stages = topics.stages;
    state.topics = topics.topics.map((t) => ({ requires: [], tryIt: [], equations: [], points: [], ...t }));
    state.byId = new Map(state.topics.map((t) => [t.id, t]));
    state.events = [...timeline.events].sort((a, b) => a.year - b.year);
  } catch (err) {
    $('map').appendChild(make('p', { cls: 'hint', text: `Could not load the notes (${err.message}). If you opened this file directly, serve the folder over HTTP instead.` }));
    return;
  }
  state.marks = loadMarks();
  renderMap();
  routeFromHash();
  new ResizeObserver(() => requestAnimationFrame(drawArrows)).observe($('notes-layout'));
  if (document.fonts) document.fonts.ready.then(() => requestAnimationFrame(drawArrows));
}
// ---------------------------------------------------------------- top bar (js/site.js)
registerPage({
  // The open topic, or else the view, travels in the hash (#backprop, #timeline). Marks never do.
  shareUrl: () => {
    const url = new URL(window.location.href);
    url.hash = state.current ? state.current : state.view !== 'map' ? state.view : '';
    return url.href;
  },
  // Close the topic and go back to the map. Marks are the student's own record and stay put;
  // "Clear marks" in My progress is the way to remove them.
  reset: () => {
    if (state.current) closeTopic();
    showView('map');
    history.replaceState(null, '', window.location.pathname + window.location.search);
    window.scrollTo(0, 0);
  },
  onTheme: () => {
    if (state.widget && state.widget.redraw) state.widget.redraw();
    requestAnimationFrame(drawArrows);
  },
});

// katex.min.js is a deferred classic script, so it has run before this module executes.
start();
