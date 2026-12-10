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
import { CLASS_COLORS, markerSvg, paletteTheme, setPaletteTheme } from './viz/palette.js';
import { registerPage } from './site.js';
import { parseParams, buildQuery } from './params.js';
import { formatProb, formatLoss, formatAccuracy } from './format.js';
import { generateCsv, GENERATORS } from './generate.js';
import { TrainClient } from './train-client.js';
import { downloadBlob, canvasToPng, svgToSvgBlob, svgToPng } from './viz/export.js';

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
  scaler: null, fitX: [], fitY: [], valX: [], valY: [], early: null, generated: null, compareToken: 0, snaps: [], viewModel: null, viewSnap: null, draw: { active: false, pts: [], cls: 0 },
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
    S.generated = null;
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
$('btn-use-text').addEventListener('click', () => { clearPresetMark(); S.generated = null; loadText($('csv-input').value); });
$('file-input').addEventListener('change', async (e) => {
  const file = e.target.files && e.target.files[0];
  e.target.value = '';
  if (!file) return;
  if (file.size > LIMITS.maxBytes) { showFatal(`That file is ${(file.size / 1e6).toFixed(1)} MB. The limit is ${LIMITS.maxBytes / 1e6} MB.`); return; }
  const text = await file.text();
  clearPresetMark();
  S.generated = null;
  $('csv-input').value = text.length <= 200_000 ? text : '';
  if (text.length > 200_000) $('csv-input').placeholder = `Loaded ${file.name} (too long to show here)`;
  loadText(text);
});
document.querySelectorAll('.preset[data-preset]').forEach((b) => b.addEventListener('click', () => loadPreset(b.dataset.preset)));

// Generated versions of the 2-feature presets
$('gen-points').addEventListener('input', () => { $('gen-points-out').textContent = $('gen-points').value; });
$('gen-noise').addEventListener('input', () => { $('gen-noise-out').textContent = Number($('gen-noise').value).toFixed(2); });
function loadGenerated(name, points, noise) {
  const csv = generateCsv(name, points, noise, seed());
  $('csv-input').value = csv;
  clearPresetMark();
  S.generated = { name, points, noise };
  loadText(csv);
  showDataSource(`Generated ${name}: ${points} points, noise ${noise.toFixed(2)}, seed ${seed()}`);
}
function showDataSource(text) {
  const box = $('parse-status');
  if (!box.hidden && !box.classList.contains('error')) box.insertBefore(make('div', { cls: 'hint', text }), box.firstChild);
}
$('btn-generate').addEventListener('click', () => loadGenerated($('gen-name').value, Number($('gen-points').value), Number($('gen-noise').value)));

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
  if (!$('compare-box').hidden) { S.compareToken++; $('compare-box').hidden = true; $('btn-compare').disabled = false; }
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
  S.scaler = scaler;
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
const TITLES = { nn: '2 · Neural net', logreg: '2 · Logistic regression', svm: '2 · Support vector machine', knn: '2 · K-nearest neighbours' };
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
    lr: Number($('nn-lr').value), optimizer: $('nn-opt').value, batchSize: Number($('nn-bs').value) || 0, l2: Number($('nn-l2').value),
  };
}
function lrConfig() {
  return { lr: Number($('lr-lr').value), batchSize: Number($('lr-bs').value) || 0, l2: Number($('lr-l2').value), multiclass: segValue($('lr-mc')), threshold: Number($('lr-thr').value) };
}
function svmConfig() {
  return { C: 10 ** Number($('svm-c').value), lr: Number($('svm-lr').value), kernel: segValue($('svm-kernel')), gamma: Number((10 ** Number($('svm-gamma').value)).toFixed(2)) };
}
function knnConfig() {
  const k = Math.max(1, Math.min(25, Math.floor(Number($('knn-k').value) || 1)));
  return { k: Math.min(k, Math.max(1, S.trainX.length - 1)), metric: segValue($('knn-metric')), weighting: segValue($('knn-weight')) };
}

/** Training rows actually used for fitting: all of them, or 80% when early stopping holds back a validation set. */
function splitForEarlyStopping(t) {
  const early = (t === 'nn' || t === 'logreg') && $('early-stop').checked && S.trainX.length >= 20;
  if (!early) return { fitX: S.trainX, fitY: S.trainY, valX: [], valY: [], early: false };
  const order = Array.from({ length: S.trainX.length }, (_, i) => i);
  const rng = makeRng(seed() + 2);
  for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; }
  const nVal = Math.max(1, Math.round(order.length * 0.2));
  const val = order.slice(0, nVal), fit = order.slice(nVal);
  return { fitX: fit.map((i) => S.trainX[i]), fitY: fit.map((i) => S.trainY[i]), valX: val.map((i) => S.trainX[i]), valY: val.map((i) => S.trainY[i]), early: true };
}

function makeModel(t, fitX, fitY) {
  const d = S.ds.featureNames.length, K = S.ds.classes.length;
  const rng = makeRng(seed() + 1);
  let m;
  if (t === 'nn') m = new NeuralNet(nnConfig(), d, K, rng);
  else if (t === 'logreg') m = new LogisticRegression(lrConfig(), d, K, rng);
  else if (t === 'svm') { m = new LinearSVM(svmConfig(), d, K, rng); m.setTraining(fitX, fitY); }
  else { m = new KNN(knnConfig(), d, K); m.fit(fitX, fitY); }
  if ('batchSize' in m.cfg && !m.cfg.batchSize) m.cfg.batchSize = fitX.length;
  return m;
}

function rebuildModel() {
  stopTraining();
  clearPrediction();
  if (S.draw.active) exitDraw();
  applyModelVisibility();
  if (!S.ready) return;
  const d = S.ds.featureNames.length, K = S.ds.classes.length;
  const t = S.modelType;
  const sp = splitForEarlyStopping(t);
  Object.assign(S, { fitX: sp.fitX, fitY: sp.fitY, valX: sp.valX, valY: sp.valY });
  S.early = sp.early ? { patience: patience(), best: Infinity, bestEpoch: 0, bestState: null, stopped: false, restored: null } : null;
  S.model = makeModel(t, S.fitX, S.fitY);
  S.buildToken = (S.buildToken || 0) + 1;
  trainer.initPromise = startWorkerJob();

  S.epoch = 0;
  S.history = { train: [], test: [], val: [] };
  if (S.model.trainable) {
    S.history.train.push(S.model.loss(S.fitX, S.fitY));
    S.history.test.push(S.model.loss(S.testX, S.testY));
    if (S.early) S.history.val.push(S.model.loss(S.valX, S.valY));
  }
  $('train-note').hidden = !S.early;
  $('train-note').textContent = S.early ? `Early stopping: ${S.valX.length} of the ${S.trainX.length} training rows are held back as a validation set (faint dashed line). Training stops when its loss has not improved for ${S.early.patience} epochs, and the best weights are kept.` : '';
  $('loss-legend').textContent = S.early ? '— train · - - test · faint - - validation' : '— train · - - test';
  S.knnMetrics = null;
  S.knnCm = null;
  S.snaps = [];
  exitReplay();
  recordSnapshot();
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

const patience = () => Math.max(5, Math.min(200, Math.floor(Number($('patience').value) || 20)));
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
  const m = cur();
  return S.modelType === 'nn' ? m.layers : [{ W: m.W, b: m.b }];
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
  if (key === 'batchSize' && !S.model.cfg.batchSize) S.model.cfg.batchSize = S.fitX.length;
  if (trainer.gen) trainer.client.setCfg(trainer.gen, S.model.cfg);
});
live('nn-lr', 'lr'); live('nn-bs', 'batchSize'); live('nn-opt', 'optimizer', String);
live('lr-lr', 'lr'); live('lr-bs', 'batchSize'); live('lr-l2', 'l2');
live('svm-lr', 'lr');
live('nn-l2', 'l2');
function showKernelControls() {
  const rbf = segValue($('svm-kernel')) === 'rbf';
  $('gamma-box').hidden = !rbf;
  $('svm-lr-box').hidden = rbf;
}
bindSeg($('svm-kernel'), () => { showKernelControls(); rebuildModel(); });
$('svm-gamma').addEventListener('input', () => { $('svm-gamma-out').textContent = (10 ** Number($('svm-gamma').value)).toFixed(1); });
$('svm-gamma').addEventListener('change', () => { if (S.modelType === 'svm') rebuildModel(); });
$('early-stop').addEventListener('change', rebuildModel);
$('patience').addEventListener('change', () => { $('patience').value = patience(); rebuildModel(); });
$('lr-thr').addEventListener('input', () => {
  $('lr-thr-out').textContent = Number($('lr-thr').value).toFixed(2);
  if (S.model && S.modelType === 'logreg') { S.model.cfg.threshold = Number($('lr-thr').value); if (trainer.gen) trainer.client.setCfg(trainer.gen, S.model.cfg); render(); }
});
bindSeg($('lr-mc'), rebuildModel);
$('svm-c').addEventListener('input', () => {
  const C = 10 ** Number($('svm-c').value);
  $('svm-c-out').textContent = C >= 10 ? C.toFixed(0) : C >= 1 ? C.toFixed(1) : C.toFixed(2);
  if (S.model && S.modelType === 'svm') { S.model.cfg.C = C; if (trainer.gen) trainer.client.setCfg(trainer.gen, S.model.cfg); if (!S.running) render(); }
});
const knnLive = () => {
  if (!S.model || S.modelType !== 'knn') return;
  Object.assign(S.model.cfg, knnConfig());
  $('knn-k').value = S.model.cfg.k;
  S.knnMetrics = null;
  S.knnCm = null;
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

// Training runs in a background worker when one is available (see js/train-worker.js); the page
// keeps a copy of the model in sync with the weights the worker sends back. Without a worker,
// or with ?worker=0 in the address, the same epochs run on the page.
const trainer = { client: null, gen: 0, busy: false, useWorker: true };

function workerReady() { return trainer.useWorker && trainer.client && trainer.client.available; }

async function startWorkerJob() {
  trainer.gen = 0;
  if (!workerReady() || !S.model || !S.model.trainable) return;
  const token = S.buildToken;
  try {
    const gen = await trainer.client.init({
      modelType: S.modelType, cfg: S.model.cfg, nIn: S.ds.featureNames.length, K: S.ds.classes.length, seed: seed(),
      state: S.model.getState(), fitX: S.fitX, fitY: S.fitY, testX: S.testX, testY: S.testY, valX: S.valX, valY: S.valY,
    });
    if (token === S.buildToken) trainer.gen = gen;
  } catch { trainer.useWorker = false; }
}

/** Train n epochs on the page. Same result shape as the worker. */
function localEpochs(n) {
  const m = S.model, out = [];
  for (let i = 0; i < n; i++) {
    const train = m.trainEpoch(S.fitX, S.fitY);
    // Copy the weights after every epoch: replay and early stopping need each epoch's own weights.
    out.push({ train, test: m.loss(S.testX, S.testY), val: S.early ? m.loss(S.valX, S.valY) : null, state: m.getState() });
  }
  return out;
}

/** Train up to n epochs (worker or page) and apply the results. Resolves when done. */
async function trainEpochs(n) {
  if (trainer.busy) return;
  n = Math.min(n, maxEpochs() - S.epoch);
  if (n <= 0) return;
  trainer.busy = true;
  const token = S.buildToken;
  try {
    if (trainer.initPromise) await trainer.initPromise; // the worker is still receiving the data
    if (token !== S.buildToken) return;
    let results;
    if (workerReady() && trainer.gen) {
      results = (await trainer.client.run(trainer.gen, n)).epochs;
    } else {
      results = localEpochs(n);
    }
    if (token !== S.buildToken) return; // the model was rebuilt meanwhile
    for (const r of results) { if (applyEpoch(r)) break; }
  } catch {
    trainer.useWorker = false; // fall back to the page from now on
  } finally {
    trainer.busy = false;
  }
}

/** Book-keeping after one epoch. Returns true if early stopping ended training. */
function applyEpoch(r) {
  const m = S.model;
  if (r.state) m.setState(r.state);
  S.epoch++;
  S.history.train.push(r.train);
  S.history.test.push(r.test);
  recordSnapshot(r.state || undefined);
  const e = S.early;
  if (e && !e.stopped) {
    const v = r.val;
    S.history.val.push(v);
    if (v < e.best - 1e-7) { e.best = v; e.bestEpoch = S.epoch; e.bestState = r.state || m.getState(); }
    else if (S.epoch - e.bestEpoch >= e.patience) {
      // Stop and go back to the weights with the lowest validation loss.
      if (e.bestState) { m.setState(e.bestState); if (trainer.gen) trainer.client.setState(trainer.gen, e.bestState); }
      e.stopped = true;
      e.restored = { train: m.loss(S.fitX, S.fitY), test: m.loss(S.testX, S.testY) };
      $('train-note').textContent = `Stopped early at epoch ${S.epoch}: validation loss had not improved for ${e.patience} epochs. Using the weights from epoch ${e.bestEpoch}, where it was lowest.`;
      return true;
    }
  }
  return false;
}
const trainingDone = () => S.model && (S.epoch >= maxEpochs() || (S.early && S.early.stopped));

function loop(t) {
  if (!S.running) return;
  const dt = Math.min(0.1, (t - lastT) / 1000);
  lastT = t;
  carry += dt * speedToEps();
  const n = Math.floor(carry);
  if (n > 0 && !trainer.busy) {
    carry -= n;
    // On the page, keep each frame short; the worker can take a bigger batch.
    const batch = workerReady() && trainer.gen ? Math.min(n, 50) : n;
    const before = performance.now();
    trainEpochs(batch).then(() => {
      if (!workerReady()) carry = Math.min(carry, 2); // don't pile up epochs if the page is slow
      render();
      if (trainingDone()) stopTraining();
    });
    void before;
  }
  if (S.running && !trainingDone()) requestAnimationFrame(loop);
}

function startTraining() {
  if (!S.ready || !S.model.trainable || trainingDone()) return;
  clearPrediction();
  exitReplay();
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
  const done = trainingDone();
  $('train-label').textContent = S.running ? 'Pause' : done ? (S.early && S.early.stopped ? 'Stopped early' : 'Finished') : S.epoch > 0 ? 'Resume' : 'Train';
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
$('btn-step').addEventListener('click', async () => {
  if (!S.ready || !S.model.trainable || trainingDone() || trainer.busy) return;
  stopTraining(); clearPrediction(); exitReplay();
  await trainEpochs(1);
  render(); updateTrainButton();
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
  const m = cur();
  if (S.modelType === 'svm' && m.kernel === 'rbf') return Math.max(14, Math.min(72, Math.floor(Math.sqrt(2.5e7 / ((m.kernelTerms() || 1) * S.ds.featureNames.length)))));
  if (S.modelType !== 'knn') return 56;
  const cost = S.trainX.length * S.ds.featureNames.length;
  return Math.max(14, Math.min(56, Math.floor(Math.sqrt(2.5e7 / cost))));
}

function renderPlot() {
  if (!S.ready || !S.plotPts) return;
  const m = cur(), K = S.ds.classes.length, t = S.modelType;
  if (t === 'knn' && !$('knn-shade').checked) plot.clearShade();
  else plot.computeShade((u, v) => m.predictProba(toModel(u, v)), K, gridSize());

  const ov = { rings: [] };
  if (t === 'svm' && m.binary && m.kernel === 'rbf' && plot.lastGrid) {
    // Curved boundary (score 0) and margins (score ±1), traced on the shading grid.
    const at = (score) => 1 / (1 + Math.exp(-2 * score));
    ov.contours = [{ segs: plot.contours(at(0)) }, { segs: plot.contours(at(1)), dash: true, width: 1.5 }, { segs: plot.contours(at(-1)), dash: true, width: 1.5 }];
  } else if (t === 'svm' && m.binary) {
    const L = affineInPlot((x) => m.scores(x)[0]);
    ov.lines = [{ ...L }, { ...L, c: L.c - 1, dash: true, width: 1.5 }, { ...L, c: L.c + 1, dash: true, width: 1.5 }];
  }
  if (t === 'svm') {
    for (const i of m.supportVectors(S.fitX, S.fitY)) { const p = S.plotPts[S.trainIdx[i]]; ov.rings.push(p); }
  }
  if (t === 'logreg' && m.binary) {
    const thr = m.cfg.threshold;
    const L = affineInPlot((x) => m.scores(x)[0]);
    ov.lines = [{ ...L, c: L.c - Math.log(thr / (1 - thr)) }];
  }
  if (S.pred) {
    const p = S.pred.row != null ? S.plotPts[S.pred.row] : S.pred.plotPt;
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
  if (S.draw.active) { renderDraw(); return; }
  const m = cur(), t = S.modelType;
  const snap = S.viewSnap;
  // Metrics
  const acc = (X, y) => (X.length ? X.reduce((s, x, i) => s + (m.predict(x) === y[i] ? 1 : 0), 0) / X.length : NaN);
  const restored = !snap && S.early && S.early.stopped ? S.early.restored : null;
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
    $('m-train-acc').textContent = formatAccuracy(acc(S.fitX, S.fitY));
    $('m-test-acc').textContent = formatAccuracy(acc(S.testX, S.testY));
    const trainLoss = snap ? snap.train : restored ? restored.train : S.history.train.at(-1);
    $('m-train-loss').textContent = formatLoss(trainLoss);
    $('m-test-loss').textContent = formatLoss(snap ? snap.test : restored ? restored.test : S.history.test.at(-1));
    $('epoch-out').textContent = snap ? snap.epoch : S.epoch;
    $('loss-out').textContent = formatLoss(trainLoss);
    drawLossChart($('loss-chart'), S.history.train, S.history.test, S.early && S.early.stopped ? S.epoch : maxEpochs(), snap ? snap.epoch : restored ? S.early.bestEpoch : null, S.early ? S.history.val : null);
  }

  renderConfusion(m);
  if (t === 'nn' || t === 'logreg') net.update(netLayers(), passTrace());
  if (t === 'logreg') renderFormula();
  if (t === 'svm') renderSvmSide();
  renderPlot();
  updateTrainButton();
}

// ---------------------------------------------------------------- compare all four models
const MODEL_NAMES = { nn: 'Neural net', logreg: 'Logistic regression', svm: 'SVM (linear)', knn: 'KNN' };
const yieldToPage = () => new Promise((r) => setTimeout(r, 0));

function paramCount(m, t) {
  if (t === 'nn') return m.layers.reduce((s, L) => s + L.W.length * (L.W[0].length + 1), 0);
  if (t === 'logreg') return m.W.length * (m.W[0].length + 1);
  if (t === 'svm') return m.paramCount();
  return S.trainX.length * S.ds.featureNames.length;
}

async function compareAll() {
  if (!S.ready) return;
  stopTraining();
  const token = ++S.compareToken;
  const box = $('compare-box'), table = $('compare-table'), note = $('compare-note');
  box.hidden = false;
  $('btn-compare').disabled = true;
  clear(table);
  const epochs = maxEpochs();
  note.textContent = `Training each model for up to ${epochs} epochs on the same ${S.trainX.length} training rows with its current settings…`;
  const results = [];
  for (const t of ['nn', 'logreg', 'svm', 'knn']) {
    const m = makeModel(t, S.trainX, S.trainY);
    let ms = 0;
    const client = m.trainable && trainer.useWorker ? new TrainClient() : null;
    if (client && client.available) {
      // Train in a separate worker; the page only shows progress.
      try {
        const gen = await client.init({ modelType: t, cfg: m.cfg, nIn: S.ds.featureNames.length, K: S.ds.classes.length, seed: seed(), state: m.getState(), fitX: S.trainX, fitY: S.trainY, testX: S.testX, testY: S.testY, valX: [], valY: [] });
        for (let e = 0; e < epochs; e += 25) {
          const res = await client.run(gen, Math.min(25, epochs - e));
          ms += res.ms;
          m.setState(res.epochs.at(-1).state);
          if (token !== S.compareToken) { client.terminate(); return; }
          note.textContent = `Training ${MODEL_NAMES[t]}: epoch ${Math.min(epochs, e + 25)} of ${epochs}…`;
        }
      } finally { client.terminate(); }
    } else {
      const t0 = performance.now();
      let sliceStart = performance.now();
      for (let e = 0; m.trainable && e < epochs; e++) {
        m.trainEpoch(S.trainX, S.trainY);
        if (performance.now() - sliceStart > 30) {
          await yieldToPage(); // keep the page responsive
          if (token !== S.compareToken) return;
          note.textContent = `Training ${MODEL_NAMES[t]}: epoch ${e + 1} of ${epochs}…`;
          sliceStart = performance.now();
        }
      }
      ms = performance.now() - t0;
    }
    const acc = (X, y) => X.reduce((a, x, i) => a + (m.predict(x) === y[i] ? 1 : 0), 0) / X.length;
    const name = t === 'svm' && m.kernel === 'rbf' ? 'SVM (RBF)' : MODEL_NAMES[t];
    results.push({ t, name, train: t === 'knn' ? null : acc(S.trainX, S.trainY), test: acc(S.testX, S.testY), ms, params: paramCount(m, t) });
    await yieldToPage();
    if (token !== S.compareToken) return;
  }
  const best = Math.max(...results.map((r) => r.test));
  table.appendChild(make('thead', {}, [make('tr', {}, ['Model', 'Test acc.', 'Train acc.', 'Time', 'Stored values'].map((h) => make('th', { text: h, attrs: { scope: 'col' } })))]));
  const body = make('tbody');
  for (const r of results) {
    const tr = make('tr', { cls: r.test === best ? 'best' : '' }, [
      make('td', { text: r.name }), make('td', { text: formatAccuracy(r.test) }), make('td', { text: r.train == null ? '–' : formatAccuracy(r.train) }),
      make('td', { text: r.ms < 1000 ? `${Math.round(r.ms)} ms` : `${(r.ms / 1000).toFixed(1)} s` }), make('td', { text: r.params.toLocaleString() }),
    ]);
    body.appendChild(tr);
  }
  table.appendChild(body);
  note.textContent = `Same split and seed, ${epochs} epochs each (KNN has no training). Bold = best test accuracy. "Stored values" is weights for the neural net and linear models, kernel rows × features for the RBF SVM, and the whole training set for KNN.`;
  $('btn-compare').disabled = false;
}
$('btn-compare').addEventListener('click', compareAll);
$('compare-close').addEventListener('click', () => { S.compareToken++; $('compare-box').hidden = true; $('btn-compare').disabled = false; });

// ---------------------------------------------------------------- confusion matrix
bindSeg($('cm-set'), () => render());

function confusionCounts(m, which) {
  const K = S.ds.classes.length;
  const cm = Array.from({ length: K }, () => new Array(K).fill(0));
  const X = which === 'train' ? S.fitX : S.testX, y = which === 'train' ? S.fitY : S.testY;
  if (S.modelType === 'knn' && which === 'train') {
    // Leave-one-out, like the train accuracy: a row may not vote for itself.
    if (X.length > 1500) return null;
    for (let i = 0; i < X.length; i++) { const v = m.votes(m.neighbors(X[i], i)); cm[y[i]][v.indexOf(Math.max(...v))]++; }
    return cm;
  }
  for (let i = 0; i < X.length; i++) cm[y[i]][m.predict(X[i])]++;
  return cm;
}

function renderConfusion(m) {
  const which = segValue($('cm-set'));
  const key = `${which}|${S.viewSnap ? S.viewSnap.epoch : S.epoch}`;
  let cm;
  if (S.modelType === 'knn') {
    S.knnCm = S.knnCm || {};
    cm = S.knnCm[which] !== undefined ? S.knnCm[which] : (S.knnCm[which] = confusionCounts(m, which));
  } else cm = confusionCounts(m, which);
  const t = $('cm');
  clear(t);
  if (!cm) { t.appendChild(make('caption', { cls: 'hint', text: 'Too many training rows to count leave-one-out.' })); return; }
  const names = S.ds.classes;
  const head = make('tr', {}, [make('th', { cls: 'corner', text: 'true ↓ · pred →', attrs: { scope: 'col' } }), ...names.map((c) => make('th', { text: trunc(c, 10), attrs: { scope: 'col', title: c } }))]);
  t.appendChild(make('thead', {}, [head]));
  const body = make('tbody');
  cm.forEach((row, i) => {
    const total = row.reduce((a, b) => a + b, 0) || 1;
    const tr = make('tr', {}, [make('th', { text: trunc(names[i], 10), attrs: { scope: 'row', title: names[i] } })]);
    row.forEach((c, j) => {
      const td = make('td', { cls: i === j ? 'diag' : '', text: String(c), attrs: { title: `${c} rows of ${names[i]} predicted as ${names[j]}` } });
      const share = c / total;
      td.style.background = i === j ? `rgba(21,128,61,${(0.08 + 0.35 * share).toFixed(2)})` : c ? `rgba(185,28,28,${(0.08 + 0.4 * share).toFixed(2)})` : 'var(--panel)';
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
  t.appendChild(body);
  void key;
}

function renderFormula() {
  const m = cur(), ds = S.ds;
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
  const m = cur();
  const rbf = m.kernel === 'rbf';
  $('svm-terms-box').hidden = !rbf;
  if (rbf) {
    $('svm-weights').textContent = `RBF kernel, γ = ${m.cfg.gamma}\nf(x) = Σ αᵢ·tᵢ·K(xᵢ, x) / (λ·steps)`;
    $('svm-margin').textContent = m.binary ? 'curved: the dashed lines' : 'one per classifier';
    $('svm-terms').textContent = `${m.kernelTerms()} of ${S.fitX.length}`;
  } else if (m.binary) {
    const w = m.W[0];
    $('svm-weights').textContent = `w = [${w.slice(0, 6).map((v) => v.toFixed(2)).join(', ')}${w.length > 6 ? ', …' : ''}]\nb = ${fmt(m.b[0])}`;
    $('svm-margin').textContent = Number.isFinite(m.marginWidth()) ? m.marginWidth().toFixed(2) : '–';
  } else {
    $('svm-weights').textContent = `${m.W.length} classifiers, one per class (one-vs-rest)`;
    $('svm-margin').textContent = 'one per classifier';
  }
  $('svm-sv').textContent = `${m.supportVectors(S.fitX, S.fitY).length} of ${S.fitX.length}`;
}

// ---------------------------------------------------------------- predict
$('btn-predict').addEventListener('click', () => {
  if (!S.ready || !S.testIdx.length || S.draw.active) return;
  stopTraining();
  const row = S.testIdx[Math.floor(Math.random() * S.testIdx.length)];
  predictRow(row, true);
});

function repredict() {
  if (!S.pred) return;
  if (S.pred.row != null) predictRow(S.pred.row, false);
  else predictPoint(S.pred.plotPt.x, S.pred.plotPt.y, false);
}

/** Predict a row of the dataset (a test row from the Predict button). */
function predictRow(row, addToRecent) {
  const ds = S.ds;
  predictX({ x: S.Xm[row], row, actual: ds.y[row], plotPt: S.plotPts[row], line: ds.lines[row] }, addToRecent);
}

/** Predict any point on the plot (u, v in plot coordinates). It has no true label. */
function predictPoint(u, v, addToRecent = true) {
  predictX({ x: toModel(u, v), row: null, actual: null, plotPt: { x: u, y: v }, line: 'click' }, addToRecent);
}

function predictX(p, addToRecent) {
  const m = cur(), t = S.modelType;
  const proba = m.predictProba(p.x);
  const pred = m.predict(p.x);
  S.pred = { ...p, pred, proba, neighbors: t === 'knn' ? m.neighbors(p.x) : null };
  if (addToRecent) {
    S.recent.unshift({ line: p.line, pred, actual: p.actual, conf: proba[pred], exact: t === 'knn' });
    S.recent.length = Math.min(S.recent.length, 8);
    renderRecent();
  }
  renderPredictBox(p.x);
  if (t === 'knn') renderKnnTable();
  if (t === 'nn' || t === 'logreg') startPass(p.x, pred);
  else render();
}

/** Feature values for display: raw for data rows; for clicked points, undo the normalizing. */
function describePoint(x) {
  const ds = S.ds, d = ds.featureNames.length;
  const show = (vals, digits) => ds.featureNames.slice(0, 4).map((n, j) => `${trunc(n, 12)} = ${typeof vals[j] === 'number' ? Number(vals[j].toFixed(digits)) : vals[j]}`).join(' · ') + (d > 4 ? ' · …' : '');
  if (S.pred.row != null) return { head: `Test row, line ${S.pred.line}`, raw: show(ds.raw[S.pred.row], 6) };
  const raw = x.map((v, j) => v * S.scaler.std[j] + S.scaler.mean[j]);
  const where = S.pcaOn ? `PC1 = ${S.pred.plotPt.x.toFixed(2)} · PC2 = ${S.pred.plotPt.y.toFixed(2)}` : show(raw, 3);
  const note = S.pcaOn ? 'Other components set to 0.' : d > 2 ? 'Features not on the plot are at their training average.' : '';
  return { head: 'A point you clicked', raw: where, note };
}

function renderPredictBox(x) {
  const box = $('predict-result');
  clear(box);
  const { pred, actual, proba } = S.pred;
  const ds = S.ds, m = cur(), t = S.modelType;
  const info = describePoint(x);
  box.appendChild(make('div', { cls: 'row-between wrap-row' }, [make('strong', { text: info.head }), make('span', { cls: 'calc', text: info.raw })]));
  if (info.note) box.appendChild(make('p', { cls: 'hint', text: info.note }));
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
      box.appendChild(make('div', { cls: 'calc', text: `score = ${m.kernel === 'rbf' ? 'Σ α·y·K(x_i, x)' : 'w·x + b'} = ${signed(s[0])} (margin edges at ±1)` }));
      const range = 3, toPct = (v) => ((Math.max(-range, Math.min(range, v)) + range) / (2 * range)) * 100;
      const gauge = make('div', { cls: 'gauge', attrs: { role: 'img', 'aria-label': `Score ${s[0].toFixed(2)} on a scale from −3 to +3; the margin runs from −1 to +1` } });
      const track = make('div', { cls: 'track' }, [make('span'), make('span')]);
      track.children[0].style.background = 'var(--neg-soft)'; track.children[1].style.background = 'var(--pos-soft)';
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
  if (t === 'nn') box.appendChild(make('p', { cls: 'hint', text: 'Step through the forward pass in the network view, then switch to the backward pass to see the gradients.' }));

  proba.forEach((p, k) => {
    const fill = make('div', { cls: `fill${k === pred ? ' top' : ''}` });
    fill.style.width = `${(p * 100).toFixed(1)}%`;
    box.appendChild(make('div', { cls: 'prob-row' }, [make('span', { cls: 'name', text: ds.classes[k], attrs: { title: ds.classes[k] } }), make('div', { cls: 'bar' }, [fill]), make('span', { cls: 'pct', text: formatProb(p, t === 'knn') })]));
  });
  const verdict = make('div', { cls: 'verdict' });
  const text = make('span');
  if (actual == null) {
    text.append('Predicted ', make('strong', { text: trunc(ds.classes[pred], 16) }));
    verdict.append(text, make('span', { cls: 'hint', text: 'No true label: this point is not in the data' }));
  } else {
    const ok = pred === actual;
    text.append('Predicted ', make('strong', { text: trunc(ds.classes[pred], 16) }), ' · actual ', make('strong', { text: trunc(ds.classes[actual], 16) }));
    verdict.append(text, make('span', { cls: ok ? 'ok-text' : 'bad-text', text: ok ? '✓ Correct' : '✗ Wrong' }));
  }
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
    const ok = r.actual == null || r.pred === r.actual;
    const conf = make('td', { text: `${formatProb(r.conf, r.exact)}${ok ? '' : ' ✗'}` });
    if (!ok) conf.className = 'bad-text';
    tb.appendChild(make('tr', {}, [make('td', { text: String(r.line) }), make('td', { text: trunc(S.ds.classes[r.pred], 10) }), make('td', { text: r.actual == null ? '–' : trunc(S.ds.classes[r.actual], 10) }), conf]));
  }
}

// ---------------------------------------------------------------- forward and backward pass, one layer at a time
const passDir = $('pass-dir');
bindSeg(passDir, () => { if (S.fw) setPass(segValue(passDir)); });

function startPass(x, pred) {
  const m = cur();
  const as = S.modelType === 'nn' ? m.forward(x).as : [x, m.outputs(x)];
  const binaryLr = S.modelType === 'logreg' && m.binary;
  S.fw = { x, as, pred, binaryLr, mode: 'forward', step: 0 };
  // Backward pass needs a true label. Clicked points have none, so the user picks one.
  const sel = $('bw-target');
  clear(sel);
  S.ds.classes.forEach((c, k) => sel.appendChild(make('option', { text: trunc(c, 20), attrs: { value: String(k) } })));
  sel.value = String(S.pred.actual ?? pred);
  segSet(passDir, 'forward');
  $('forward-bar').hidden = false;
  setPass('forward');
}

function setPass(mode) {
  const fw = S.fw;
  fw.mode = mode;
  $('bw-target-wrap').hidden = mode !== 'backward';
  const L = fw.as.length - 1;
  const steps = $('forward-steps');
  clear(steps);
  const names = mode === 'forward'
    ? fw.as.map((_, l) => (l === 0 ? 'Input' : l === L ? 'Output' : `Hidden ${l}`))
    : Array.from({ length: L }, (_, i) => (i === 0 ? 'Output error' : `Hidden ${L - i}`));
  names.forEach((n, i) => steps.appendChild(make('li', {}, [make('span', { cls: 'num', text: String(i + 1) }), n])));
  if (mode === 'backward') computeBackward();
  else $('pass-note').textContent = '';
  playPass();
}

function computeBackward() {
  const fw = S.fw;
  const target = Number($('bw-target').value);
  const { deltas } = cur().backprop(fw.x, target);
  fw.deltas = deltas;
  fw.target = fw.binaryLr ? 0 : target;
  // Average gradient size per layer, from the output back to the input.
  const aPrevOf = (l) => (fw.binaryLr || S.modelType === 'logreg') && l === 0 ? [...fw.as[0], 1] : fw.as[l];
  const sizes = deltas.map((d, l) => {
    const a = aPrevOf(l);
    let s = 0;
    for (const di of d) for (const aj of a) s += Math.abs(di * aj);
    return s / (d.length * a.length);
  });
  const L = fw.as.length - 1;
  const parts = sizes.map((g, l) => `${l + 1 === L ? 'into output' : `into hidden ${l + 1}`} ${g < 0.001 ? g.toExponential(1) : g.toFixed(3)}`).reverse();
  $('pass-note').textContent = `Average gradient size per layer: ${parts.join(' · ')}. Edges show how much each weight would change for this one example${S.pred.actual == null ? ' if the true label were the one chosen above' : ''}.`;
  if (sizes.every((g) => g === 0)) {
    $('pass-note').textContent += ' Every weight gradient is zero here: the neurons feeding the output are all off (ReLU outputs 0 for this input), so this example cannot change any weight. Only the biases would move. This is the "dead ReLU" problem.';
  }
}
$('bw-target').addEventListener('change', () => { if (S.fw && S.fw.mode === 'backward') { computeBackward(); render(); } });

function passTrace() {
  const fw = S.fw;
  if (!fw) return null;
  const L = fw.as.length - 1;
  if (fw.mode === 'forward') return { as: fw.as, upTo: fw.step, picked: fw.binaryLr ? 0 : fw.pred };
  return { mode: 'backward', as: fw.as, deltas: fw.deltas, from: L - fw.step, target: fw.target };
}

function passSteps() { return S.fw.mode === 'forward' ? S.fw.as.length : S.fw.as.length - 1; }

function setPassStep(i) {
  if (!S.fw) return;
  S.fw.step = Math.max(0, Math.min(passSteps() - 1, i));
  [...$('forward-steps').children].forEach((li, k) => li.classList.toggle('on', k === S.fw.step));
  render();
}
function playPass() {
  clearInterval(S.fwTimer);
  setPassStep(0);
  S.fwTimer = setInterval(() => {
    if (!S.fw || S.fw.step >= passSteps() - 1) { clearInterval(S.fwTimer); return; }
    setPassStep(S.fw.step + 1);
  }, 550);
}
$('fw-prev').addEventListener('click', () => { clearInterval(S.fwTimer); setPassStep(S.fw.step - 1); });
$('fw-next').addEventListener('click', () => { clearInterval(S.fwTimer); setPassStep(S.fw.step + 1); });
$('fw-replay').addEventListener('click', playPass);
$('fw-close').addEventListener('click', () => { clearPrediction(); render(); });

function clearPrediction() {
  clearInterval(S.fwTimer);
  S.pred = null;
  S.fw = null;
  $('forward-bar').hidden = true;
  const box = $('predict-result');
  clear(box);
  box.appendChild(make('p', { cls: 'hint', text: 'Picks a random row the model never trained on and shows what it predicts. You can also click anywhere on the plot.' }));
  clear($('knn-tbody'));
  $('knn-caption').textContent = 'Nearest training rows';
  $('knn-hint').textContent = 'No training: KNN just stores the training rows. Click Predict, or click on the plot, to see a point\'s neighbours.';
}

// ---------------------------------------------------------------- clicking and drawing on the plot
const DRAW_CLASSES = ['A', 'B', 'C', 'D'];
const drawSeg = plotBlock.querySelector('#draw-class');
DRAW_CLASSES.forEach((c, i) => {
  const b = make('button', { attrs: { type: 'button', role: 'radio', 'aria-checked': String(i === 0), 'data-value': String(i), 'aria-label': `Class ${c}` } }, [markerSvg(i), c]);
  drawSeg.appendChild(b);
});
bindSeg(drawSeg, (v) => { S.draw.cls = Number(v); });

function canvasPoint(e) {
  const r = plot.canvas.getBoundingClientRect();
  return plot.invert(e.clientX - r.left, e.clientY - r.top);
}

plot.canvas.addEventListener('pointerdown', (e) => {
  const { u, v } = canvasPoint(e);
  if (S.draw.active) {
    plot.canvas.setPointerCapture(e.pointerId);
    S.draw.dragging = true;
    addDrawPoint(u, v);
    return;
  }
  if (!S.ready || !S.model) return;
  stopTraining();
  predictPoint(u, v);
});
plot.canvas.addEventListener('pointermove', (e) => {
  if (!S.draw.active || !S.draw.dragging) return;
  const { u, v } = canvasPoint(e);
  const last = S.draw.pts.at(-1);
  if (!last || Math.hypot(u - last.x, v - last.y) > 0.07) addDrawPoint(u, v);
});
const endDrag = () => { S.draw.dragging = false; };
plot.canvas.addEventListener('pointerup', endDrag);
plot.canvas.addEventListener('pointercancel', endDrag);

function addDrawPoint(u, v) {
  if (Math.abs(u) > 1.05 || Math.abs(v) > 1.05 || S.draw.pts.length >= 1000) return;
  S.draw.pts.push({ x: u, y: v, cls: S.draw.cls, test: true });
  renderDraw();
}

function enterDraw() {
  stopTraining();
  clearPrediction();
  S.draw = { active: true, pts: [], cls: Number(segValue(drawSeg) || 0), dragging: false };
  plotBlock.querySelector('#draw-bar').hidden = false;
  plotBlock.querySelector('#axes-picker').hidden = true;
  plotBlock.querySelector('#plot-hint').hidden = true;
  plot.setFixedDomain(-1.1, 1.1, -1.1, 1.1);
  plot.clearShade();
  plotBlock.scrollIntoView({ block: 'nearest' });
  renderDraw();
}
function exitDraw() {
  S.draw.active = false;
  plotBlock.querySelector('#draw-bar').hidden = true;
  plotBlock.querySelector('#plot-hint').hidden = false;
  renderAxesPicker();
  if (S.ready) { computePlotPoints(); render(); }
}
function renderDraw() {
  const pts = S.draw.pts;
  const classes = new Set(pts.map((p) => p.cls));
  const btn = plotBlock.querySelector('#draw-use');
  btn.disabled = pts.length < 10 || classes.size < 2;
  btn.textContent = `Use these ${pts.length} points`;
  plot.clearShade();
  plot.draw(pts, { labels: { x: 'x1 →', y: 'x2 ↑' } });
  plot.canvas.setAttribute('aria-label', `Drawing area with ${pts.length} points placed`);
}
$('btn-draw').addEventListener('click', enterDraw);
plotBlock.querySelector('#draw-undo').addEventListener('click', () => { S.draw.pts.pop(); renderDraw(); });
plotBlock.querySelector('#draw-clear').addEventListener('click', () => { S.draw.pts = []; renderDraw(); });
plotBlock.querySelector('#draw-cancel').addEventListener('click', exitDraw);
plotBlock.querySelector('#draw-use').addEventListener('click', () => {
  // Drawn points go through the same CSV parsing and checks as pasted data.
  const csv = ['x1,x2,label', ...S.draw.pts.map((p) => `${p.x.toFixed(3)},${p.y.toFixed(3)},${DRAW_CLASSES[p.cls]}`)].join('\n');
  $('csv-input').value = csv;
  clearPresetMark();
  $('btn-draw').setAttribute('aria-current', 'true');
  S.generated = null;
  S.draw.active = false;
  plotBlock.querySelector('#draw-bar').hidden = true;
  plotBlock.querySelector('#plot-hint').hidden = false;
  loadText(csv);
});

// ---------------------------------------------------------------- replay
/** The model being shown: the live one, or an earlier snapshot while replaying. */
function cur() { return S.viewModel || S.model; }

function recordSnapshot(state = null) {
  if (!S.model || !S.model.trainable) return;
  S.snaps.push({ epoch: S.epoch, state: state || S.model.getState(), train: S.history.train.at(-1), test: S.history.test.at(-1) });
  // Keep memory bounded on long runs: drop every other snapshot, always keeping the first and last.
  if (S.snaps.length > 400) S.snaps = S.snaps.filter((_, i, a) => i === 0 || i % 2 === 1 || i === a.length - 1);
  updateReplayUi();
}

function updateReplayUi() {
  const r = $('replay');
  const n = S.snaps.length;
  r.max = String(Math.max(0, n - 1));
  r.disabled = n < 2;
  if (!S.viewSnap) r.value = r.max;
  $('replay-live').hidden = !S.viewSnap;
  $('replay-label').textContent = S.viewSnap
    ? `Showing epoch ${S.viewSnap.epoch} of ${S.epoch}`
    : n < 2 ? 'Train to record the run' : `Drag to look back through ${S.epoch} epochs`;
}

function viewSnapshot(i) {
  const snap = S.snaps[i];
  if (!snap) return;
  stopTraining();
  clearPrediction();
  if (i === S.snaps.length - 1) { exitReplay(); render(); return; }
  const v = Object.assign(Object.create(Object.getPrototypeOf(S.model)), S.model);
  v.setState(snap.state);
  S.viewModel = v;
  S.viewSnap = snap;
  updateReplayUi();
  render();
}

function exitReplay() {
  S.viewModel = null;
  S.viewSnap = null;
  updateReplayUi();
}
$('replay').addEventListener('input', () => viewSnapshot(Number($('replay').value)));
$('replay-live').addEventListener('click', () => { exitReplay(); clearPrediction(); render(); });

// ---------------------------------------------------------------- saving images
function exportTitle() {
  const name = { nn: 'Neural net', logreg: 'Logistic regression', svm: cur() && cur().kernel === 'rbf' ? 'SVM (RBF)' : 'SVM (linear)', knn: `KNN (k = ${S.model ? S.model.cfg.k : ''})` }[S.modelType];
  const preset = document.querySelector('.preset[data-preset][aria-current="true"]');
  const data = S.generated ? `${S.generated.name} (generated)` : preset ? preset.dataset.preset : 'your data';
  const epoch = S.model && S.model.trainable ? ` · epoch ${S.viewSnap ? S.viewSnap.epoch : S.epoch}` : '';
  return `${name} · ${data}${epoch} · test accuracy ${$('m-test-acc').textContent}`;
}
async function save(kind) {
  const msg = $('save-msg');
  // Saved images are always light, for slides and handouts. In dark mode the page redraws in the
  // light palette, the image is captured (synchronously: the drawing happens before the first
  // await inside the export helpers), and the page redraws dark again before the next paint.
  const dark = paletteTheme === 'dark';
  let job;
  try {
    if (dark) { setPaletteTheme('light'); repaint(); }
    if (kind === 'plot') job = canvasToPng(plot.canvas, { title: exportTitle(), legend: S.ds ? S.ds.classes : null }).then((b) => downloadBlob(b, 'model-trainer-plot.png'));
    else if (kind === 'loss') job = canvasToPng($('loss-chart'), { title: `Loss over time · ${exportTitle()}` }).then((b) => downloadBlob(b, 'model-trainer-loss.png'));
    else if (kind === 'net-svg') { downloadBlob(svgToSvgBlob($('network')), 'model-trainer-network.svg'); job = Promise.resolve(); }
    else if (kind === 'net-png') job = svgToPng($('network')).then((b) => downloadBlob(b, 'model-trainer-network.png'));
  } catch (err) {
    job = Promise.reject(err);
  } finally {
    if (dark) { setPaletteTheme('dark'); repaint(); }
  }
  try {
    await job;
    msg.textContent = 'Saved.';
  } catch (err) {
    msg.textContent = `Could not save: ${err.message}`;
  }
  setTimeout(() => { msg.textContent = ''; }, 3000);
}

/** Redraw everything drawn with palette colours (after a theme change, and around saving). */
function repaint() {
  drawSeg.querySelectorAll('button').forEach((b, i) => b.firstChild.replaceWith(markerSvg(i)));
  if (!S.ready || !S.model) return;
  if (!S.draw.active) { buildNetwork(); renderLegend(); }
  render();
}
$('save-plot').addEventListener('click', () => save('plot'));
$('save-loss').addEventListener('click', () => save('loss'));
$('save-network-svg').addEventListener('click', () => save('net-svg'));
$('save-network-png').addEventListener('click', () => save('net-png'));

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
  if (v.l2) setSelect('nn-l2', v.l2);
  if (v.kernel) { segSet($('svm-kernel'), v.kernel); showKernelControls(); }
  if (v.gamma !== undefined) { $('svm-gamma').value = Math.round(Math.log10(v.gamma) * 10) / 10; $('svm-gamma-out').textContent = (10 ** Number($('svm-gamma').value)).toFixed(1); }
  if (v.early !== undefined) $('early-stop').checked = v.early;
  if (v.patience !== undefined) $('patience').value = v.patience;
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

  if (v.preset && GENERATORS.includes(v.preset) && (v.points !== undefined || v.noise !== undefined)) {
    loadGenerated(v.preset, v.points ?? 200, v.noise ?? 0.1);
    $('gen-name').value = v.preset;
    $('gen-points').value = v.points ?? 200; $('gen-points-out').textContent = $('gen-points').value;
    $('gen-noise').value = v.noise ?? 0.1; $('gen-noise-out').textContent = Number($('gen-noise').value).toFixed(2);
  } else await loadPreset(v.preset || 'xor');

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
  const preset = document.querySelector('.preset[data-preset][aria-current="true"]');
  const t = S.modelType;
  const q = { model: t, split: Number($('split').value), shuffle: $('shuffle').checked, normalize: $('normalize').checked, seed: Number($('seed').value) };
  if (preset) q.preset = preset.dataset.preset;
  if (S.generated) Object.assign(q, { preset: S.generated.name, points: S.generated.points, noise: S.generated.noise });
  if (S.pcaOn) q.pca = true;
  if (t !== 'knn') { q.epochs = maxEpochs(); q.speed = Number($('speed').value); }
  if ((t === 'nn' || t === 'logreg') && $('early-stop').checked) Object.assign(q, { early: true, patience: patience() });
  if (t === 'nn') Object.assign(q, { l2: $('nn-l2').value, layers: S.neurons.length, neurons: S.neurons.length ? S.neurons : undefined, act: segValue($('nn-act')), out: segValue($('nn-output')), loss: $('nn-loss').value, opt: $('nn-opt').value, lr: $('nn-lr').value, batch: $('nn-bs').value === '0' ? 'full' : $('nn-bs').value });
  if (t === 'logreg') Object.assign(q, { lr: $('lr-lr').value, batch: $('lr-bs').value === '0' ? 'full' : $('lr-bs').value, l2: $('lr-l2').value, mc: segValue($('lr-mc')), thr: $('lr-thr').value });
  if (t === 'svm') Object.assign(q, { c: Number((10 ** Number($('svm-c').value)).toPrecision(3)), kernel: segValue($('svm-kernel')) });
  if (t === 'svm' && segValue($('svm-kernel')) === 'rbf') q.gamma = Number((10 ** Number($('svm-gamma').value)).toFixed(1));
  else if (t === 'svm') q.lr = $('svm-lr').value;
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
  if (!document.querySelector('.preset[data-preset][aria-current="true"]') && !S.generated) out.textContent += ' (Your own pasted data is not part of the link.)';
});

// ---------------------------------------------------------------- top bar (js/site.js)
registerPage({
  shareUrl: () => {
    const url = new URL(window.location.href);
    url.search = currentQuery();
    url.hash = '';
    return url.href;
  },
  shareNote: () => (!document.querySelector('.preset[data-preset][aria-current="true"]') && !S.generated ? '(your own pasted data is not part of the link)' : ''),
  // Back to the default settings and the default preset. A fresh load is the only way to be sure
  // every control, the worker and any pasted data are back to their starting state.
  reset: () => window.location.assign(window.location.pathname),
  onTheme: repaint,
});

trainer.useWorker = parseParams(window.location.search).values.worker !== false;
trainer.client = trainer.useWorker ? new TrainClient() : null;
renderNeuronChips();
applyModelVisibility();
setReady(false);
applyUrlSettings();
