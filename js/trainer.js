// Model Trainer: wires the data, the four models and the visualizations together.
// All user-supplied text is put on the page with textContent, never innerHTML.

import { parseCSV, guessColumns, buildDataset, LIMITS } from './csv.js';
import { makeRng, splitIndices, fitScaler, identityScaler, columnMeans, fitPCA } from './data.js';
import { NeuralNet } from './models/nn.js';
import { LogisticRegression } from './models/logreg.js';
import { LinearSVM } from './models/svm.js';
import { KNN } from './models/knn.js';
import { NetworkView } from './viz/network.js';
import { Plot2D } from './viz/plot2d.js';
import { drawLossChart } from './viz/charts.js';
import { CLASS_COLORS, markerSvg } from './viz/palette.js';
import { parseParams, buildQuery } from './params.js';
import { formatProb, formatLoss, formatAccuracy } from './format.js';

// ---------------------------------------------------------------- helpers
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
const fmt = (v, d = 2) => (Number.isFinite(v) ? v.toFixed(d).replace('-', '−') : '–');
const signed = (v, d = 2) => (v >= 0 ? `+${v.toFixed(d)}` : `−${Math.abs(v).toFixed(d)}`);
const trunc = (s, n) => (s.length > n ? `${s.slice(0, n - 1)}…` : s);

function segValue(seg) {
  const on = seg.querySelector('[aria-checked="true"]');
  return on ? on.dataset.value : null;
}
function segSet(seg, value) {
  for (const b of seg.querySelectorAll('[role="radio"]')) b.setAttribute('aria-checked', String(b.dataset.value === value));
}
function bindSeg(seg, onChange) {
  const buttons = [...seg.querySelectorAll('[role="radio"]')];
  buttons.forEach((b) => b.addEventListener('click', () => {
    if (b.disabled || b.getAttribute('aria-checked') === 'true') return;
    segSet(seg, b.dataset.value);
    onChange(b.dataset.value);
  }));
  seg.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const enabled = buttons.filter((b) => !b.disabled);
    const i = enabled.indexOf(document.activeElement);
    if (i < 0) return;
    const next = enabled[(i + (e.key === 'ArrowRight' ? 1 : enabled.length - 1)) % enabled.length];
    next.focus(); next.click(); e.preventDefault();
  });
}

// ---------------------------------------------------------------- state
const S = {
  parsed: null, ds: null, ready: false,
  featureCols: [], targetCol: -1,
  Xm: [], trainIdx: [], testIdx: [], trainX: [], trainY: [], testX: [], testY: [],
  baseline: [], pca: null, pcaOn: false, axes: [0, 1], axesKey: '',
  modelType: 'nn', model: null, epoch: 0, history: { train: [], test: [] },
  running: false, neurons: [4, 4],
  pred: null, fw: null, fwTimer: null, recent: [], knnMetrics: null,
};

const net = new NetworkView($('network'));
const plotBlock = $('plot-template').content.firstElementChild.cloneNode(true);
const plot = new Plot2D(plotBlock.querySelector('#plot'));
$('right-plot-slot').appendChild(plotBlock);

// ---------------------------------------------------------------- data loading
async function loadPreset(name) {
  try {
    const res = await fetch(`data/${encodeURIComponent(name)}.csv`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const text = await res.text();
    $('csv-input').value = text;
    for (const b of document.querySelectorAll('.preset')) b.setAttribute('aria-current', String(b.dataset.preset === name));
    loadText(text);
  } catch (err) {
    showFatal(`Could not load the ${name} preset (${err.message}). If you opened this file directly, serve the folder over HTTP instead.`);
  }
}

function loadText(text) {
  const parsed = parseCSV(text);
  if (parsed.fatal) { S.parsed = null; showFatal(parsed.fatal); setReady(false); return; }
  S.parsed = parsed;
  const g = guessColumns(parsed);
  S.featureCols = g.features;
  S.targetCol = g.target;
  renderColumnsUI();
  rebuildDataset();
}

const clearPresetMark = () => document.querySelectorAll('.preset').forEach((b) => b.setAttribute('aria-current', 'false'));
$('btn-use-text').addEventListener('click', () => { clearPresetMark(); loadText($('csv-input').value); });
$('file-input').addEventListener('change', async (e) => {
  const file = e.target.files && e.target.files[0];
  e.target.value = '';
  if (!file) return;
  if (file.size > LIMITS.maxBytes) { showFatal(`That file is ${(file.size / 1e6).toFixed(1)} MB. The limit is ${LIMITS.maxBytes / 1e6} MB.`); return; }
  const text = await file.text();
  clearPresetMark();
  $('csv-input').value = text.length <= 200_000 ? text : '';
  if (text.length > 200_000) $('csv-input').placeholder = `Loaded ${file.name} (too long to show here)`;
  loadText(text);
});
document.querySelectorAll('.preset').forEach((b) => b.addEventListener('click', () => loadPreset(b.dataset.preset)));

// Data tabs
const tabs = ['paste', 'table', 'presets'];
tabs.forEach((t) => $(`tab-${t}`).addEventListener('click', () => {
  tabs.forEach((u) => { $(`tab-${u}`).setAttribute('aria-selected', String(u === t)); $(`panel-${u}`).hidden = u !== t; });
}));

function renderColumnsUI() {
  const box = $('columns-box');
  box.hidden = !S.parsed;
  if (!S.parsed) return;
  const list = $('feature-list');
  clear(list);
  S.parsed.header.forEach((name, c) => {
    if (c === S.targetCol) return;
    const input = make('input', { attrs: { type: 'checkbox' } });
    input.checked = S.featureCols.includes(c);
    input.addEventListener('change', () => {
      S.featureCols = input.checked ? [...S.featureCols, c].sort((a, b) => a - b) : S.featureCols.filter((f) => f !== c);
      rebuildDataset();
    });
    list.appendChild(make('label', { cls: 'chip' }, [input, trunc(name, 24)]));
  });
  const sel = $('target-col');
  clear(sel);
  S.parsed.header.forEach((name, c) => {
    const o = make('option', { text: trunc(name, 30), attrs: { value: String(c) } });
    if (c === S.targetCol) o.selected = true;
    sel.appendChild(o);
  });
}
$('target-col').addEventListener('change', (e) => {
  const old = S.targetCol;
  S.targetCol = Number(e.target.value);
  S.featureCols = S.featureCols.filter((f) => f !== S.targetCol);
  if (old >= 0 && old !== S.targetCol) S.featureCols = [...S.featureCols, old].sort((a, b) => a - b);
  renderColumnsUI();
  rebuildDataset();
});

// ---------------------------------------------------------------- status box
function showFatal(msg) {
  const box = $('parse-status');
  box.hidden = false;
  box.className = 'status error';
  clear(box);
  box.appendChild(make('strong', { text: 'Could not use this data' }));
  box.appendChild(make('div', { text: msg }));
  box.appendChild(limitsLine());
}
function limitsLine() {
  return make('div', { cls: 'limits', text: `Limits: 1 MB · ${LIMITS.maxRows.toLocaleString()} rows · ${LIMITS.maxCols} columns · ${LIMITS.maxClasses} classes. Cells are read as plain text and never run as code.` });
}
function showDatasetStatus(ds) {
  const box = $('parse-status');
  box.hidden = false;
  clear(box);
  const realIssues = ds.issues.filter((i) => i.line !== null || !i.msg.startsWith('…'));
  box.className = `status ${ds.fatal ? 'error' : realIssues.length ? 'warn' : 'ok'}`;
  const head = make('div', { cls: 'row-between wrap-row' });
  head.appendChild(make('strong', { text: ds.fatal ? 'Could not use this data' : `Parsed ${ds.total} rows · kept ${ds.X.length}` }));
  box.appendChild(head);
  if (ds.fatal) box.appendChild(make('div', { text: ds.fatal }));
  if (ds.issues.length) {
    const ul = make('ul');
    const show = (all) => {
      clear(ul);
      (all ? ds.issues : ds.issues.slice(0, 3)).forEach((i) => ul.appendChild(make('li', { text: i.line ? `Line ${i.line}: ${i.msg}` : i.msg })));
    };
    show(false);
    if (ds.issues.length > 3) {
      const btn = make('button', { cls: 'link-btn', text: `View all ${ds.issues.length} issues`, attrs: { type: 'button', 'aria-expanded': 'false' } });
      btn.addEventListener('click', () => {
        const open = btn.getAttribute('aria-expanded') !== 'true';
        btn.setAttribute('aria-expanded', String(open));
        btn.textContent = open ? 'Show fewer' : `View all ${ds.issues.length} issues`;
        show(open);
      });
      head.appendChild(btn);
    }
    box.appendChild(ul);
  }
  box.appendChild(limitsLine());
}

// ---------------------------------------------------------------- dataset → split → scale
const seed = () => Math.max(0, Math.floor(Number($('seed').value) || 0));

function rebuildDataset() {
  stopTraining();
  if (!S.parsed) return;
  const ds = buildDataset(S.parsed, S.featureCols, S.targetCol);
  S.ds = ds;
  showDatasetStatus(ds);
  if (ds.fatal) { setReady(false); return; }

  const rng = makeRng(seed());
  const split = splitIndices(ds.X.length, Number($('split').value) / 100, $('shuffle').checked, rng);
  S.trainIdx = split.train; S.testIdx = split.test;
  const d = ds.featureNames.length;
  const normalize = $('normalize').checked || S.pcaOn;
  const scaler = normalize ? fitScaler(split.train.map((i) => ds.X[i])) : identityScaler(d);
  S.Xm = ds.X.map(scaler.transform);
  S.trainX = S.trainIdx.map((i) => S.Xm[i]); S.trainY = S.trainIdx.map((i) => ds.y[i]);
  S.testX = S.testIdx.map((i) => S.Xm[i]); S.testY = S.testIdx.map((i) => ds.y[i]);
  S.baseline = columnMeans(S.trainX);
  S.pca = d >= 3 ? fitPCA(S.trainX, 2) : null;
  if (!S.pca) S.pcaOn = false;
  $('normalize').disabled = S.pcaOn;

  const key = ds.featureNames.join('\u0000');
  if (key !== S.axesKey) { S.axesKey = key; S.axes = d >= 2 ? [0, 1] : [0]; }

  $('stat-rows').textContent = ds.X.length;
  $('stat-train').textContent = S.trainIdx.length;
  $('stat-test').textContent = S.testIdx.length;
  $('pred-pool').textContent = `from test set · ${S.testIdx.length} rows`;
  S.recent = [];
  renderRecent();
  renderTable();
  setReady(true);
  rebuildModel();
}

function setReady(ok) {
  S.ready = ok;
  for (const id of ['btn-train', 'btn-step', 'btn-reset', 'btn-predict']) $(id).disabled = !ok;
  if (!ok) {
    S.model = null;
    clearPrediction();
    for (const id of ['m-train-acc', 'm-test-acc', 'm-train-loss', 'm-test-loss']) $(id).textContent = '–';
  }
}

function renderTable() {
  const t = $('data-table');
  clear(t);
  const ds = S.ds;
  if (!ds || ds.fatal) { $('table-caption').textContent = 'No usable data loaded.'; return; }
  const shown = Math.min(100, ds.X.length);
  $('table-caption').textContent = `Showing ${shown} of ${ds.X.length} usable rows. Edit the data in the Paste CSV tab.`;
  const head = make('tr', {}, [make('th', { text: 'line', attrs: { scope: 'col' } }), ...ds.featureNames.map((n) => make('th', { text: trunc(n, 18), attrs: { scope: 'col' } })), make('th', { text: trunc(ds.targetName, 18), attrs: { scope: 'col' } })]);
  t.appendChild(make('thead', {}, [head]));
  const body = make('tbody');
  for (let i = 0; i < shown; i++) {
    body.appendChild(make('tr', {}, [make('td', { text: String(ds.lines[i]) }), ...ds.raw[i].map((v) => make('td', { text: String(v) })), make('td', { text: trunc(ds.classes[ds.y[i]], 20) })]));
  }
  t.appendChild(body);
}

['split', 'shuffle', 'normalize'].forEach((id) => $(id).addEventListener(id === 'split' ? 'input' : 'change', () => {
  if (id === 'split') { const v = Number($('split').value); $('split-out').textContent = `${v} / ${100 - v}`; }
  rebuildDataset();
}));
$('seed').addEventListener('change', rebuildDataset);

// ---------------------------------------------------------------- models
const modelSeg = $('model-seg');
bindSeg(modelSeg, (v) => { S.modelType = v; rebuildModel(); });
const TITLES = { nn: '2 · Neural net', logreg: '2 · Logistic regression', svm: '2 · Linear SVM', knn: '2 · K-nearest neighbours' };
const NOTES = {
  nn: 'Changing the shape rebuilds the network and resets the weights',
  logreg: 'Same as a neural net with 0 hidden layers',
  svm: 'Trained with gradient steps on hinge loss',
  knn: 'Changes apply instantly',
};

function nnConfig() {
  const output = segValue($('nn-output'));
  const lossSel = $('nn-loss');
  lossSel.querySelector('option[value="ce"]').disabled = output === 'linear';
  if (output === 'linear') lossSel.value = 'mse';
  return {
    hidden: S.neurons.slice(), activation: segValue($('nn-act')), output, loss: lossSel.value,
    lr: Number($('nn-lr').value), optimizer: $('nn-opt').value, batchSize: Number($('nn-bs').value) || 0,
  };
}
function lrConfig() {
  return { lr: Number($('lr-lr').value), batchSize: Number($('lr-bs').value) || 0, l2: Number($('lr-l2').value), multiclass: segValue($('lr-mc')), threshold: Number($('lr-thr').value) };
}
function svmConfig() { return { C: 10 ** Number($('svm-c').value), lr: Number($('svm-lr').value) }; }
function knnConfig() {
  const k = Math.max(1, Math.min(25, Math.floor(Number($('knn-k').value) || 1)));
  return { k: Math.min(k, Math.max(1, S.trainX.length - 1)), metric: segValue($('knn-metric')), weighting: segValue($('knn-weight')) };
}

function rebuildModel() {
  stopTraining();
  clearPrediction();
  applyModelVisibility();
  if (!S.ready) return;
  const d = S.ds.featureNames.length, K = S.ds.classes.length;
  const rng = makeRng(seed() + 1);
  const t = S.modelType;
  if (t === 'nn') S.model = new NeuralNet(nnConfig(), d, K, rng);
  else if (t === 'logreg') S.model = new LogisticRegression(lrConfig(), d, K, rng);
  else if (t === 'svm') S.model = new LinearSVM(svmConfig(), d, K, rng);
  else { S.model = new KNN(knnConfig(), d, K); S.model.fit(S.trainX, S.trainY); }
  if ('batchSize' in S.model.cfg && !S.model.cfg.batchSize) S.model.cfg.batchSize = S.trainX.length;
  if (t === 'svm') S.model.nTrain = S.trainX.length;

  S.epoch = 0;
  S.history = { train: [], test: [] };
  if (S.model.trainable) {
    S.history.train.push(S.model.loss(S.trainX, S.trainY));
    S.history.test.push(S.model.loss(S.testX, S.testY));
  }
  S.knnMetrics = null;
  $('nn-in').value = d;
  $('nn-out').value = K;
  $('lr-thr').disabled = K !== 2;
  $('lr-mc').querySelectorAll('button').forEach((b) => { b.disabled = K === 2; });
  buildNetwork();
  computePlotPoints();
  renderAxesPicker();
  renderLegend();
  render();
}

function applyModelVisibility() {
  const t = S.modelType;
  document.querySelectorAll('[data-for]').forEach((e) => { e.hidden = !e.dataset.for.split(' ').includes(t); });
  $('model-title').textContent = TITLES[t];
  $('settings-note').textContent = NOTES[t];
  $('model-body').classList.toggle('plot-main', t === 'svm' || t === 'knn');
  const slot = t === 'nn' ? $('right-plot-slot') : $('center-plot-slot');
  if (plotBlock.parentElement !== slot) slot.appendChild(plotBlock);
  plot.aspect = t === 'nn' ? 0.62 : t === 'logreg' ? 0.8 : 0.62;
  $('loss-block').hidden = t === 'knn';
  $('m-train-acc-l').textContent = t === 'knn' ? 'Train acc. (leave-one-out)' : 'Train accuracy';
  $('loss-name').textContent = t === 'nn' ? ($('nn-loss').value === 'ce' ? 'Cross-entropy' : 'MSE') : t === 'logreg' ? 'Log loss' : 'Hinge loss';
  $('epoch-max').textContent = maxEpochs();
}

const maxEpochs = () => Math.max(1, Math.min(5000, Math.floor(Number($('epochs').value) || 1)));

function buildNetwork() {
  const t = S.modelType, ds = S.ds;
  if (t !== 'nn' && t !== 'logreg') return;
  const K = ds.classes.length;
  if (t === 'nn') {
    const m = S.model;
    const actName = { relu: 'ReLU', tanh: 'Tanh', sigmoid: 'Sigmoid', leaky: 'Leaky ReLU' }[m.cfg.activation];
    const outName = { softmax: 'Softmax', sigmoid: 'Sigmoid', linear: 'Linear' }[m.cfg.output];
    net.build({
      sizes: m.sizes, inputNames: ds.featureNames, outputNames: ds.classes, biasNode: false, edgeLabels: false,
      probOutputs: m.cfg.output !== 'linear',
      layerTitles: m.sizes.map((n, l) => (l === 0 ? `Input · ${n}` : l === m.sizes.length - 1 ? `Output · ${outName} · ${n}` : `Hidden ${l} · ${actName} · ${n}`)),
    });
  } else {
    const m = S.model;
    const outTitle = m.binary ? 'Output · Sigmoid' : m.mode === 'softmax' ? `Output · Softmax · ${K}` : `Output · Sigmoid ×${K}`;
    net.build({
      sizes: m.sizes, inputNames: ds.featureNames, outputNames: m.binary ? [`p(${trunc(ds.classes[1], 10)})`] : ds.classes,
      biasNode: true, edgeLabels: true, probOutputs: true, layerTitles: [`Input · ${m.sizes[0]}`, outTitle],
    });
  }
  $('network').setAttribute('aria-label', `Network with layer sizes ${S.model.sizes.join(', ')}. Edge colour shows the sign of each weight and thickness its size.`);
}

function netLayers() {
  return S.modelType === 'nn' ? S.model.layers : [{ W: S.model.W, b: S.model.b }];
}

// ---------------------------------------------------------------- settings wiring
document.querySelectorAll('[data-step]').forEach((b) => b.addEventListener('click', () => {
  const input = $(b.dataset.step);
  const v = Math.max(Number(input.min), Math.min(Number(input.max), (Number(input.value) || 0) + Number(b.dataset.delta)));
  input.value = v;
  input.dispatchEvent(new Event('change'));
}));

$('nn-layers').addEventListener('change', () => {
  const n = Math.max(0, Math.min(4, Math.floor(Number($('nn-layers').value) || 0)));
  $('nn-layers').value = n;
  while (S.neurons.length < n) S.neurons.push(4);
  S.neurons.length = n;
  renderNeuronChips();
  rebuildModel();
});
function renderNeuronChips() {
  const box = $('neuron-chips');
  clear(box);
  if (!S.neurons.length) { box.appendChild(make('span', { cls: 'hint', text: 'No hidden layers: this is logistic regression with extra steps.' })); return; }
  S.neurons.forEach((n, i) => {
    const minus = make('button', { cls: 'btn sq sm', text: '−', attrs: { type: 'button', 'aria-label': `Fewer neurons in layer ${i + 1}` } });
    const plus = make('button', { cls: 'btn sq sm', text: '+', attrs: { type: 'button', 'aria-label': `More neurons in layer ${i + 1}` } });
    const val = make('strong', { text: String(n), attrs: { 'aria-live': 'polite' } });
    minus.disabled = n <= 1; plus.disabled = n >= 12;
    minus.addEventListener('click', () => { S.neurons[i] = Math.max(1, n - 1); renderNeuronChips(); rebuildModel(); });
    plus.addEventListener('click', () => { S.neurons[i] = Math.min(12, n + 1); renderNeuronChips(); rebuildModel(); });
    box.appendChild(make('div', { cls: 'chip' }, [`Layer ${i + 1}`, minus, val, plus]));
  });
}

bindSeg($('nn-act'), rebuildModel);
bindSeg($('nn-output'), rebuildModel);
$('nn-loss').addEventListener('change', rebuildModel);
// Learning settings apply live without resetting the weights.
const live = (id, key, map = Number) => $(id).addEventListener('change', () => {
  if (!S.model || !(key in S.model.cfg)) return;
  S.model.cfg[key] = map($(id).value);
  if (key === 'batchSize' && !S.model.cfg.batchSize) S.model.cfg.batchSize = S.trainX.length;
});
live('nn-lr', 'lr'); live('nn-bs', 'batchSize'); live('nn-opt', 'optimizer', String);
live('lr-lr', 'lr'); live('lr-bs', 'batchSize'); live('lr-l2', 'l2');
live('svm-lr', 'lr');
$('lr-thr').addEventListener('input', () => {
  $('lr-thr-out').textContent = Number($('lr-thr').value).toFixed(2);
  if (S.model && S.modelType === 'logreg') { S.model.cfg.threshold = Number($('lr-thr').value); render(); }
});
bindSeg($('lr-mc'), rebuildModel);
$('svm-c').addEventListener('input', () => {
  const C = 10 ** Number($('svm-c').value);
  $('svm-c-out').textContent = C >= 10 ? C.toFixed(0) : C >= 1 ? C.toFixed(1) : C.toFixed(2);
  if (S.model && S.modelType === 'svm') { S.model.cfg.C = C; if (!S.running) render(); }
});
const knnLive = () => {
  if (!S.model || S.modelType !== 'knn') return;
  Object.assign(S.model.cfg, knnConfig());
  $('knn-k').value = S.model.cfg.k;
  S.knnMetrics = null;
  if (S.pred) repredict(); else render();
};
$('knn-k').addEventListener('change', knnLive);
bindSeg($('knn-metric'), knnLive);
bindSeg($('knn-weight'), knnLive);
$('knn-shade').addEventListener('change', () => render());
$('epochs').addEventListener('change', () => { $('epochs').value = maxEpochs(); $('epoch-max').textContent = maxEpochs(); updateTrainButton(); render(); });

// ---------------------------------------------------------------- training loop
let lastT = 0, carry = 0;
const speedToEps = () => 0.5 * 1.06 ** Number($('speed').value);

function stepEpoch() {
  const m = S.model;
  const tl = m.trainEpoch(S.trainX, S.trainY);
  S.epoch++;
  S.history.train.push(tl);
  S.history.test.push(m.loss(S.testX, S.testY));
}

function loop(t) {
  if (!S.running) return;
  const dt = Math.min(0.1, (t - lastT) / 1000);
  lastT = t;
  carry += dt * speedToEps();
  let n = Math.floor(carry);
  carry -= n;
  const start = performance.now();
  while (n-- > 0 && S.epoch < maxEpochs() && performance.now() - start < 14) stepEpoch();
  render();
  if (S.epoch >= maxEpochs()) { stopTraining(); return; }
  requestAnimationFrame(loop);
}

function startTraining() {
  if (!S.ready || !S.model.trainable || S.epoch >= maxEpochs()) return;
  clearPrediction();
  S.running = true;
  lastT = performance.now();
  carry = 1; // run one epoch straight away so the click feels responsive
  updateTrainButton();
  requestAnimationFrame(loop);
}
function stopTraining() {
  S.running = false;
  updateTrainButton();
}
function updateTrainButton() {
  const done = S.model && S.epoch >= maxEpochs();
  $('train-label').textContent = S.running ? 'Pause' : done ? 'Finished' : S.epoch > 0 ? 'Resume' : 'Train';
  $('btn-train').setAttribute('aria-pressed', String(S.running));
  const icon = $('train-icon');
  clear(icon);
  const p = document.createElementNS('http://www.w3.org/2000/svg', 'path');
  p.setAttribute('d', S.running ? 'M1 0h3.5v14H1zM7.5 0H11v14H7.5z' : 'M0 0l12 7-12 7z');
  p.setAttribute('fill', 'currentColor');
  icon.appendChild(p);
  if (S.ready) $('btn-train').disabled = !!done && !S.running;
}

$('btn-train').addEventListener('click', () => (S.running ? stopTraining() : startTraining()));
$('btn-step').addEventListener('click', () => {
  if (!S.ready || !S.model.trainable || S.epoch >= maxEpochs()) return;
  stopTraining(); clearPrediction(); stepEpoch(); render(); updateTrainButton();
});
$('btn-reset').addEventListener('click', rebuildModel);

// ---------------------------------------------------------------- plot
function toPlot(x) {
  if (S.pcaOn && S.pca) return S.pca.project(x);
  return [x[S.axes[0]], S.axes.length > 1 ? x[S.axes[1]] : 0];
}
function toModel(u, v) {
  if (S.pcaOn && S.pca) return S.pca.unproject([u, v]);
  const x = S.baseline.slice();
  x[S.axes[0]] = u;
  if (S.axes.length > 1) x[S.axes[1]] = v;
  return x;
}
function computePlotPoints() {
  if (!S.ready) return;
  const testSet = new Set(S.testIdx);
  S.plotPts = S.Xm.map((x, i) => { const [px, py] = toPlot(x); return { x: px, y: py, cls: S.ds.y[i], test: testSet.has(i) }; });
  plot.setDomain(S.plotPts);
}

/** Fit f(u, v) = a·u + b·v + c for a function that is linear in the model inputs. */
function affineInPlot(f) {
  const f00 = f(toModel(0, 0)), f10 = f(toModel(1, 0)), f01 = f(toModel(0, 1));
  return { a: f10 - f00, b: f01 - f00, c: f00 };
}

function gridSize() {
  if (S.modelType !== 'knn') return 56;
  const cost = S.trainX.length * S.ds.featureNames.length;
  return Math.max(14, Math.min(56, Math.floor(Math.sqrt(2.5e7 / cost))));
}

function renderPlot() {
  if (!S.ready || !S.plotPts) return;
  const m = S.model, K = S.ds.classes.length, t = S.modelType;
  if (t === 'knn' && !$('knn-shade').checked) plot.clearShade();
  else plot.computeShade((u, v) => m.predictProba(toModel(u, v)), K, gridSize());

  const ov = { rings: [] };
  if (t === 'svm' && m.binary) {
    const L = affineInPlot((x) => m.scores(x)[0]);
    ov.lines = [{ ...L }, { ...L, c: L.c - 1, dash: true, width: 1.5 }, { ...L, c: L.c + 1, dash: true, width: 1.5 }];
  }
  if (t === 'svm') {
    for (const i of m.supportVectors(S.trainX, S.trainY)) { const p = S.plotPts[S.trainIdx[i]]; ov.rings.push(p); }
  }
  if (t === 'logreg' && m.binary) {
    const thr = m.cfg.threshold;
    const L = affineInPlot((x) => m.scores(x)[0]);
    ov.lines = [{ ...L, c: L.c - Math.log(thr / (1 - thr)) }];
  }
  if (S.pred) {
    const p = S.plotPts[S.pred.row];
    if (t === 'knn') {
      ov.query = p;
      ov.neighbors = S.pred.neighbors.map((nb) => S.plotPts[S.trainIdx[nb.index]]);
      const d = S.ds.featureNames.length;
      if (!S.pcaOn && d === 2 && m.cfg.metric === 'euclidean') ov.radius = S.pred.neighbors.at(-1).dist;
    } else ov.query = p;
  }
  const names = S.pcaOn ? ['PC1 →', 'PC2 ↑'] : [`${trunc(S.ds.featureNames[S.axes[0]], 20)} →`, S.axes.length > 1 ? `${trunc(S.ds.featureNames[S.axes[1]], 20)} ↑` : ''];
  ov.labels = { x: names[0], y: names[1] };
  plot.draw(S.plotPts, ov);
  plot.canvas.setAttribute('aria-label', `Scatter plot of ${S.plotPts.length} rows, ${names[0].replace(' →', '')} across and ${names[1].replace(' ↑', '') || 'nothing'} up, shaded by the class the model predicts.`);
}

function renderAxesPicker() {
  if (!S.ready) return;
  const box = plotBlock.querySelector('#axes-boxes');
  clear(box);
  const names = S.ds.featureNames, d = names.length;
  names.forEach((name, i) => {
    const input = make('input', { attrs: { type: 'checkbox' } });
    input.checked = S.axes.includes(i);
    input.disabled = S.pcaOn || d <= 2;
    input.addEventListener('change', () => {
      if (input.checked) {
        S.axes = [...S.axes, i];
        if (S.axes.length > 2) S.axes = S.axes.slice(1); // ticking a 3rd unticks the oldest
      } else if (S.axes.length <= 2) {
        input.checked = true; // exactly two stay ticked
        return;
      } else S.axes = S.axes.filter((a) => a !== i);
      renderAxesPicker(); computePlotPoints(); render();
    });
    box.appendChild(make('label', { cls: 'chip' }, [input, trunc(name, 16)]));
  });
  const pcaBox = plotBlock.querySelector('#pca-toggle');
  pcaBox.checked = S.pcaOn;
  pcaBox.disabled = d < 3;
  pcaBox.parentElement.title = d < 3 ? 'Needs 3 or more features' : '';
  const ev = S.pca ? S.pca.explained[0] + (S.pca.explained[1] || 0) : null;
  plotBlock.querySelector('#pca-var').textContent = S.pca ? `(PC1 + PC2 keep ${Math.round(ev * 100)}% of the spread)` : '(needs 3+ features)';
  const cap = plotBlock.querySelector('#axes-caption');
  if (S.pcaOn && S.pca) {
    const describe = (v) => v.map((w, j) => ({ w, j })).sort((a, b) => Math.abs(b.w) - Math.abs(a.w)).slice(0, 3)
      .map(({ w, j }, k) => `${k === 0 ? (w < 0 ? '−' : '') : w < 0 ? ' − ' : ' + '}${Math.abs(w).toFixed(2)}·${trunc(names[j], 14)}`).join('') + (d > 3 ? ' + …' : '');
    cap.textContent = `PC1 ≈ ${describe(S.pca.components[0])}  ·  PC2 ≈ ${describe(S.pca.components[1])}. The shading is a flat slice through a model that uses all ${d} features.`;
  } else if (d > 2) cap.textContent = `Ticking a 3rd box unticks the oldest. Unplotted features are held at their training average for the shading; the model still uses all ${d}.`;
  else cap.textContent = d === 1 ? 'Only one feature, so the plot has one axis.' : '';
  plotBlock.querySelector('#axes-picker').hidden = d <= 2 && !S.pca;
}
plotBlock.querySelector('#pca-toggle').addEventListener('change', (e) => {
  S.pcaOn = e.target.checked;
  // PCA needs normalized inputs. Lock the checkbox while it's on.
  $('normalize').disabled = S.pcaOn;
  if (S.pcaOn && !$('normalize').checked) { $('normalize').checked = true; rebuildDataset(); return; }
  renderAxesPicker(); computePlotPoints(); render();
});

function renderLegend() {
  const lg = plotBlock.querySelector('#plot-legend');
  clear(lg);
  if (!S.ready) return;
  S.ds.classes.forEach((c, i) => lg.appendChild(make('span', {}, [markerSvg(i), trunc(c, 16)])));
  lg.appendChild(make('span', { text: 'faded = train · outlined = test' }));
}

// ---------------------------------------------------------------- main render
function render() {
  if (!S.ready || !S.model) return;
  const m = S.model, t = S.modelType;
  // Metrics
  const acc = (X, y) => (X.length ? X.reduce((s, x, i) => s + (m.predict(x) === y[i] ? 1 : 0), 0) / X.length : NaN);
  if (t === 'knn') {
    if (!S.knnMetrics) {
      const n = S.trainX.length;
      let loo = NaN;
      if (n <= 1500) {
        let ok = 0;
        for (let i = 0; i < n; i++) {
          const v = m.votes(m.neighbors(S.trainX[i], i));
          if (v.indexOf(Math.max(...v)) === S.trainY[i]) ok++;
        }
        loo = ok / n;
      }
      S.knnMetrics = { train: loo, test: acc(S.testX, S.testY) };
    }
    $('m-train-acc').textContent = formatAccuracy(S.knnMetrics.train);
    $('m-test-acc').textContent = formatAccuracy(S.knnMetrics.test);
    $('m-train-loss').textContent = '–';
    $('m-test-loss').textContent = '–';
  } else {
    $('m-train-acc').textContent = formatAccuracy(acc(S.trainX, S.trainY));
    $('m-test-acc').textContent = formatAccuracy(acc(S.testX, S.testY));
    $('m-train-loss').textContent = formatLoss(S.history.train.at(-1));
    $('m-test-loss').textContent = formatLoss(S.history.test.at(-1));
    $('epoch-out').textContent = S.epoch;
    $('loss-out').textContent = formatLoss(S.history.train.at(-1));
    drawLossChart($('loss-chart'), S.history.train, S.history.test, maxEpochs());
  }

  if (t === 'nn' || t === 'logreg') net.update(netLayers(), S.fw);
  if (t === 'logreg') renderFormula();
  if (t === 'svm') renderSvmSide();
  renderPlot();
  updateTrainButton();
}

function renderFormula() {
  const m = S.model, ds = S.ds;
  const norm = $('normalize').checked ? ' · on normalized inputs' : '';
  if (m.binary) {
    const terms = m.W[0].map((w, j) => ({ w, n: trunc(ds.featureNames[j], 12) }));
    const shown = terms.slice(0, 5).map(({ w, n }, k) => `${k === 0 ? (w < 0 ? '−' : '') : w < 0 ? ' − ' : ' + '}${Math.abs(w).toFixed(2)}·${n}`).join('');
    const b = m.b[0];
    $('formula').textContent = `p(${trunc(ds.classes[1], 14)}) = σ( ${shown}${terms.length > 5 ? ' …' : ''} ${b < 0 ? '−' : '+'} ${Math.abs(b).toFixed(2)} )${norm}`;
  } else {
    $('formula').textContent = m.mode === 'softmax'
      ? `One score per class, z_k = w_k·x + b_k, turned into probabilities with softmax (${ds.classes.length} classes)${norm}`
      : `One sigmoid per class, each trained as "this class vs the rest" (${ds.classes.length} classes)${norm}`;
  }
}

function renderSvmSide() {
  const m = S.model;
  if (m.binary) {
    const w = m.W[0];
    $('svm-weights').textContent = `w = [${w.slice(0, 6).map((v) => v.toFixed(2)).join(', ')}${w.length > 6 ? ', …' : ''}]\nb = ${fmt(m.b[0])}`;
    $('svm-margin').textContent = Number.isFinite(m.marginWidth()) ? m.marginWidth().toFixed(2) : '–';
  } else {
    $('svm-weights').textContent = `${m.W.length} classifiers, one per class (one-vs-rest)`;
    $('svm-margin').textContent = 'one per classifier';
  }
  $('svm-sv').textContent = `${m.supportVectors(S.trainX, S.trainY).length} of ${S.trainX.length}`;
}

// ---------------------------------------------------------------- predict
$('btn-predict').addEventListener('click', () => {
  if (!S.ready || !S.testIdx.length) return;
  stopTraining();
  const row = S.testIdx[Math.floor(Math.random() * S.testIdx.length)];
  predictRow(row, true);
});

function repredict() { if (S.pred) predictRow(S.pred.row, false); }

function predictRow(row, addToRecent) {
  const m = S.model, ds = S.ds, t = S.modelType;
  const x = S.Xm[row];
  const proba = m.predictProba(x);
  const pred = m.predict(x);
  const actual = ds.y[row];
  S.pred = { row, pred, actual, proba, neighbors: t === 'knn' ? m.neighbors(x) : null };
  if (addToRecent) {
    S.recent.unshift({ line: ds.lines[row], pred, actual, conf: proba[pred], exact: t === 'knn' });
    S.recent.length = Math.min(S.recent.length, 8);
    renderRecent();
  }
  renderPredictBox(x);
  if (t === 'knn') renderKnnTable();
  if (t === 'nn' || t === 'logreg') startForwardPass(x, pred);
  else render();
}

function renderPredictBox(x) {
  const box = $('predict-result');
  clear(box);
  const { row, pred, actual, proba } = S.pred;
  const ds = S.ds, m = S.model, t = S.modelType;
  const vals = ds.featureNames.slice(0, 4).map((n, j) => `${trunc(n, 12)} = ${ds.raw[row][j]}`).join(' · ') + (ds.featureNames.length > 4 ? ' · …' : '');
  box.appendChild(make('div', { cls: 'row-between wrap-row' }, [make('strong', { text: `Test row, line ${ds.lines[row]}` }), make('span', { cls: 'calc', text: vals })]));
  if ($('normalize').checked) {
    // The model (and the network view) sees the normalized values, so show those too.
    const norm = ds.featureNames.slice(0, 4).map((n, j) => `${trunc(n, 12)} = ${x[j].toFixed(2)}`).join(' · ') + (ds.featureNames.length > 4 ? ' · …' : '');
    box.appendChild(make('div', { cls: 'calc', text: `normalized: ${norm}` }));
  }

  if (t === 'logreg' && m.binary) {
    const z = m.scores(x)[0];
    const terms = m.W[0].slice(0, 3).map((w, j) => `${w.toFixed(2)}·(${x[j].toFixed(2)})`).join(' + ') + (m.W[0].length > 3 ? ' + …' : '');
    box.appendChild(make('div', { cls: 'calc', text: `z = ${terms} + ${m.b[0].toFixed(2)} = ${z.toFixed(2)}` }));
    box.appendChild(make('div', { cls: 'calc', text: `σ(${z.toFixed(2)}) = ${(1 / (1 + Math.exp(-z))).toFixed(2)} · threshold ${m.cfg.threshold.toFixed(2)}` }));
  }
  if (t === 'svm') {
    const s = m.scores(x);
    if (m.binary) {
      box.appendChild(make('div', { cls: 'calc', text: `score = w·x + b = ${signed(s[0])} (margin edges at ±1)` }));
      const range = 3, toPct = (v) => ((Math.max(-range, Math.min(range, v)) + range) / (2 * range)) * 100;
      const gauge = make('div', { cls: 'gauge', attrs: { role: 'img', 'aria-label': `Score ${s[0].toFixed(2)} on a scale from −3 to +3; the margin runs from −1 to +1` } });
      const track = make('div', { cls: 'track' }, [make('span'), make('span')]);
      track.children[0].style.background = '#fce9dc'; track.children[1].style.background = '#dce6fb';
      const margin = make('div', { cls: 'margin' });
      margin.style.left = `${toPct(-1)}%`; margin.style.width = `${toPct(1) - toPct(-1)}%`;
      const needle = make('div', { cls: 'needle' });
      needle.style.left = `${toPct(s[0])}%`;
      gauge.append(track, margin, needle);
      box.appendChild(gauge);
      box.appendChild(make('div', { cls: 'row-between small hint' }, [make('span', { text: `${trunc(ds.classes[0], 12)} side` }), make('span', { text: 'margin' }), make('span', { text: `${trunc(ds.classes[1], 12)} side` })]));
      box.appendChild(make('p', { cls: 'hint', text: `${Math.abs(s[0]) >= 1 ? 'Outside the margin, so it is a confident call.' : 'Inside the margin: a close call.'} SVMs give a score, not a probability; the bars below are squashed scores.` }));
    } else {
      box.appendChild(make('div', { cls: 'calc', text: `scores: ${s.map((v, k) => `${trunc(ds.classes[k], 10)} ${signed(v)}`).join(' · ')}` }));
      box.appendChild(make('p', { cls: 'hint', text: 'Highest score wins. The bars below are squashed scores, not probabilities.' }));
    }
  }
  if (t === 'knn') {
    const votes = make('div', { cls: 'row-wrap small hint' }, ['Votes:']);
    S.pred.neighbors.forEach((nb) => {
      const chip = make('span', { cls: 'vote', text: String(nb.label), attrs: { title: ds.classes[nb.label] } });
      chip.style.background = CLASS_COLORS[nb.label % CLASS_COLORS.length];
      votes.appendChild(chip);
    });
    box.appendChild(votes);
    box.appendChild(make('p', { cls: 'hint', text: `k = ${m.cfg.k} · ${m.cfg.weighting === 'distance' ? 'closer neighbours count more' : 'every neighbour counts the same'} · numbers are class indexes` }));
  }
  if (t === 'nn') box.appendChild(make('p', { cls: 'hint', text: 'Step through the forward pass in the network view.' }));

  proba.forEach((p, k) => {
    const fill = make('div', { cls: `fill${k === pred ? ' top' : ''}` });
    fill.style.width = `${(p * 100).toFixed(1)}%`;
    box.appendChild(make('div', { cls: 'prob-row' }, [make('span', { cls: 'name', text: ds.classes[k], attrs: { title: ds.classes[k] } }), make('div', { cls: 'bar' }, [fill]), make('span', { cls: 'pct', text: formatProb(p, t === 'knn') })]));
  });
  const ok = pred === actual;
  const verdict = make('div', { cls: 'verdict' });
  const text = make('span');
  text.append('Predicted ', make('strong', { text: trunc(ds.classes[pred], 16) }), ' · actual ', make('strong', { text: trunc(ds.classes[actual], 16) }));
  verdict.append(text, make('span', { cls: ok ? 'ok-text' : 'bad-text', text: ok ? '✓ Correct' : '✗ Wrong' }));
  box.appendChild(verdict);
}

function renderKnnTable() {
  const tb = $('knn-tbody');
  clear(tb);
  if (!S.pred || !S.pred.neighbors) { $('knn-hint').hidden = false; return; }
  S.pred.neighbors.forEach((nb, i) => tb.appendChild(make('tr', {}, [make('td', { text: String(i + 1) }), make('td', { text: nb.dist.toFixed(2) }), make('td', { text: trunc(S.ds.classes[nb.label], 12) })])));
  $('knn-caption').textContent = `${S.pred.neighbors.length} nearest training rows`;
  $('knn-hint').textContent = S.pcaOn || S.ds.featureNames.length > 2
    ? 'Distances use all features, so on this 2D view the nearest rows may not look nearest.'
    : 'No training: all the work happens at predict time.';
}

function renderRecent() {
  const tb = $('recent-tbody');
  clear(tb);
  if (!S.recent.length) { tb.appendChild(make('tr', {}, [make('td', { cls: 'hint', text: 'None yet', attrs: { colspan: '4' } })])); return; }
  for (const r of S.recent) {
    const ok = r.pred === r.actual;
    const conf = make('td', { text: `${formatProb(r.conf, r.exact)}${ok ? '' : ' ✗'}` });
    if (!ok) conf.className = 'bad-text';
    tb.appendChild(make('tr', {}, [make('td', { text: String(r.line) }), make('td', { text: trunc(S.ds.classes[r.pred], 10) }), make('td', { text: trunc(S.ds.classes[r.actual], 10) }), conf]));
  }
}

// Forward pass, one layer at a time
function startForwardPass(x, pred) {
  const m = S.model;
  const as = S.modelType === 'nn' ? m.forward(x).as : [x, m.outputs(x)];
  const picked = S.modelType === 'logreg' && m.binary ? 0 : pred;
  S.fw = { as, upTo: 0, picked };
  const steps = $('forward-steps');
  clear(steps);
  const names = as.map((_, l) => (l === 0 ? 'Input' : l === as.length - 1 ? 'Output' : `Hidden ${l}`));
  names.forEach((n, l) => steps.appendChild(make('li', {}, [make('span', { cls: 'num', text: String(l + 1) }), n])));
  $('forward-bar').hidden = false;
  playForward();
}
function setForwardStep(l) {
  if (!S.fw) return;
  S.fw.upTo = Math.max(0, Math.min(S.fw.as.length - 1, l));
  [...$('forward-steps').children].forEach((li, i) => li.classList.toggle('on', i === S.fw.upTo));
  render();
}
function playForward() {
  clearInterval(S.fwTimer);
  setForwardStep(0);
  S.fwTimer = setInterval(() => {
    if (!S.fw || S.fw.upTo >= S.fw.as.length - 1) { clearInterval(S.fwTimer); return; }
    setForwardStep(S.fw.upTo + 1);
  }, 550);
}
$('fw-prev').addEventListener('click', () => { clearInterval(S.fwTimer); setForwardStep(S.fw.upTo - 1); });
$('fw-next').addEventListener('click', () => { clearInterval(S.fwTimer); setForwardStep(S.fw.upTo + 1); });
$('fw-replay').addEventListener('click', playForward);
$('fw-close').addEventListener('click', () => { clearPrediction(); render(); });

function clearPrediction() {
  clearInterval(S.fwTimer);
  S.pred = null;
  S.fw = null;
  $('forward-bar').hidden = true;
  const box = $('predict-result');
  clear(box);
  box.appendChild(make('p', { cls: 'hint', text: 'Picks a random row the model never trained on and shows what it predicts.' }));
  clear($('knn-tbody'));
  $('knn-caption').textContent = 'Nearest training rows';
  $('knn-hint').textContent = 'No training: KNN just stores the training rows. Click Predict to see a test point\'s neighbours.';
}

// ---------------------------------------------------------------- start
let resizeQueued = false;
new ResizeObserver(() => {
  if (resizeQueued) return;
  resizeQueued = true;
  requestAnimationFrame(() => { resizeQueued = false; if (!S.running) render(); });
}).observe(document.querySelector('.layout'));

// ---------------------------------------------------------------- settings in the address ("Try it" links)
function setSelect(id, value) {
  const sel = $(id);
  if ([...sel.options].some((o) => o.value === value)) sel.value = value;
}

/** Apply settings from the page address. Only values that pass js/params.js are used. */
async function applyUrlSettings() {
  const { values: v } = parseParams(window.location.search);
  if (v.model) { S.modelType = v.model; segSet(modelSeg, v.model); }
  if (v.layers !== undefined || v.neurons) {
    const n = v.layers ?? v.neurons.length;
    S.neurons = v.neurons ? v.neurons.slice() : Array(n).fill(4);
    $('nn-layers').value = n;
  }
  if (v.act) segSet($('nn-act'), v.act);
  if (v.out) segSet($('nn-output'), v.out);
  if (v.loss) setSelect('nn-loss', v.loss);
  if (v.opt) setSelect('nn-opt', v.opt);
  if (v.lr) for (const id of ['nn-lr', 'lr-lr', 'svm-lr']) setSelect(id, v.lr);
  if (v.batch) for (const id of ['nn-bs', 'lr-bs']) setSelect(id, v.batch === 'full' ? '0' : v.batch);
  if (v.l2) setSelect('lr-l2', v.l2);
  if (v.mc) segSet($('lr-mc'), v.mc);
  if (v.thr !== undefined) { $('lr-thr').value = v.thr; $('lr-thr-out').textContent = Number($('lr-thr').value).toFixed(2); }
  if (v.c !== undefined) {
    $('svm-c').value = Math.round(Math.log10(v.c) * 4) / 4;
    const C = 10 ** Number($('svm-c').value);
    $('svm-c-out').textContent = C >= 10 ? C.toFixed(0) : C >= 1 ? C.toFixed(1) : C.toFixed(2);
  }
  if (v.k !== undefined) $('knn-k').value = v.k;
  if (v.metric) segSet($('knn-metric'), v.metric);
  if (v.weight) segSet($('knn-weight'), v.weight);
  if (v.epochs !== undefined) $('epochs').value = v.epochs;
  if (v.seed !== undefined) $('seed').value = v.seed;
  if (v.speed !== undefined) $('speed').value = v.speed;
  if (v.split !== undefined) { $('split').value = v.split; $('split-out').textContent = `${v.split} / ${100 - v.split}`; }
  if (v.shuffle !== undefined) $('shuffle').checked = v.shuffle;
  if (v.normalize !== undefined) $('normalize').checked = v.normalize;
  renderNeuronChips();
  applyModelVisibility();

  await loadPreset(v.preset || 'xor');

  if (v.pca && S.pca) {
    const box = plotBlock.querySelector('#pca-toggle');
    box.checked = true;
    box.dispatchEvent(new Event('change'));
  }
  if (v.from) {
    $('from-link').href = `notes.html#${v.from}`; // v.from is a checked slug: lowercase letters, digits and dashes only
    $('from-banner').hidden = false;
  }
  if (v.train) startTraining();
}

/** Current settings as a query string, for writing "Try it" links. */
function currentQuery() {
  const preset = document.querySelector('.preset[aria-current="true"]');
  const t = S.modelType;
  const q = { model: t, split: Number($('split').value), shuffle: $('shuffle').checked, normalize: $('normalize').checked, seed: Number($('seed').value) };
  if (preset) q.preset = preset.dataset.preset;
  if (S.pcaOn) q.pca = true;
  if (t !== 'knn') { q.epochs = maxEpochs(); q.speed = Number($('speed').value); }
  if (t === 'nn') Object.assign(q, { layers: S.neurons.length, neurons: S.neurons.length ? S.neurons : undefined, act: segValue($('nn-act')), out: segValue($('nn-output')), loss: $('nn-loss').value, opt: $('nn-opt').value, lr: $('nn-lr').value, batch: $('nn-bs').value === '0' ? 'full' : $('nn-bs').value });
  if (t === 'logreg') Object.assign(q, { lr: $('lr-lr').value, batch: $('lr-bs').value === '0' ? 'full' : $('lr-bs').value, l2: $('lr-l2').value, mc: segValue($('lr-mc')), thr: $('lr-thr').value });
  if (t === 'svm') Object.assign(q, { c: Number((10 ** Number($('svm-c').value)).toPrecision(3)), lr: $('svm-lr').value });
  if (t === 'knn') Object.assign(q, { k: Number($('knn-k').value), metric: segValue($('knn-metric')), weight: segValue($('knn-weight')) });
  for (const key of Object.keys(q)) if (q[key] === undefined) delete q[key];
  return buildQuery(q);
}

$('btn-copy-link').addEventListener('click', async () => {
  const url = new URL(window.location.href);
  url.search = currentQuery();
  url.hash = '';
  const out = $('copy-out');
  try {
    await navigator.clipboard.writeText(url.href);
    out.textContent = 'Link copied. Paste it into a topic\'s "Try it" list or share it with students.';
  } catch {
    out.textContent = url.href;
  }
  if (!document.querySelector('.preset[aria-current="true"]')) out.textContent += ' (Your own pasted data is not part of the link.)';
});

renderNeuronChips();
applyModelVisibility();
setReady(false);
applyUrlSettings();
