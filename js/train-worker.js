// Background training. The page keeps a copy of the model for drawing and predicting; this worker
// does the heavy part (the epochs) and sends back the losses and weights after each one, so the page
// stays responsive on large datasets. Same model code and seed as the page, so results are identical.

import { NeuralNet } from './models/nn.js';
import { LogisticRegression } from './models/logreg.js';
import { LinearSVM } from './models/svm.js';
import { makeRng } from './data.js';

let job = null;

function build(m) {
  const rng = makeRng(m.seed + 1);
  let model;
  if (m.modelType === 'nn') model = new NeuralNet(m.cfg, m.nIn, m.K, rng);
  else if (m.modelType === 'logreg') model = new LogisticRegression(m.cfg, m.nIn, m.K, rng);
  else if (m.modelType === 'svm') { model = new LinearSVM(m.cfg, m.nIn, m.K, rng); model.setTraining(m.fitX, m.fitY); }
  else throw new Error(`cannot train ${m.modelType} in the worker`);
  if (m.state) model.setState(m.state);
  return model;
}

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      job = { gen: m.gen, model: build(m), fitX: m.fitX, fitY: m.fitY, testX: m.testX, testY: m.testY, valX: m.valX || [], valY: m.valY || [] };
      self.postMessage({ type: 'ready', gen: m.gen });
    } else if (m.type === 'run') {
      if (!job || job.gen !== m.gen) return;
      const out = [];
      const t0 = performance.now();
      for (let i = 0; i < m.epochs; i++) {
        const train = job.model.trainEpoch(job.fitX, job.fitY);
        out.push({
          train,
          test: job.model.loss(job.testX, job.testY),
          val: job.valX.length ? job.model.loss(job.valX, job.valY) : null,
          state: job.model.getState(),
        });
      }
      self.postMessage({ type: 'progress', gen: m.gen, seq: m.seq, epochs: out, ms: performance.now() - t0 });
    } else if (m.type === 'set') {
      if (job && job.gen === m.gen) Object.assign(job.model.cfg, m.cfg);
    } else if (m.type === 'state') {
      if (job && job.gen === m.gen) job.model.setState(m.state);
    }
  } catch (err) {
    self.postMessage({ type: 'error', gen: m.gen, seq: m.seq, message: String(err && err.message ? err.message : err) });
  }
};
