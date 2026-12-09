// Page side of background training: wraps js/train-worker.js in promises.
// If a worker cannot be started, `available` is false and callers train on the page instead.

export class TrainClient {
  constructor() {
    this.available = false;
    this.gen = 0;
    this.seq = 0;
    this.waiting = new Map();
    try {
      this.worker = new Worker(new URL('./train-worker.js', import.meta.url), { type: 'module' });
      this.available = true;
      this.worker.onmessage = (e) => this.receive(e.data);
      this.worker.onerror = () => this.fail('The training worker stopped.');
    } catch {
      this.worker = null;
    }
  }

  receive(msg) {
    const key = msg.type === 'ready' ? `ready-${msg.gen}` : `run-${msg.seq}`;
    const w = this.waiting.get(key);
    if (!w) return;
    this.waiting.delete(key);
    if (msg.type === 'error') w.reject(new Error(msg.message));
    else w.resolve(msg);
  }

  fail(message) {
    this.available = false;
    for (const w of this.waiting.values()) w.reject(new Error(message));
    this.waiting.clear();
  }

  /** Start a new training job. Copies the data to the worker. Returns the job's generation number. */
  init(job) {
    const gen = ++this.gen;
    const p = new Promise((resolve, reject) => this.waiting.set(`ready-${gen}`, { resolve, reject }));
    this.worker.postMessage({ type: 'init', gen, ...job });
    return p.then(() => gen);
  }

  /** Train `epochs` epochs. Resolves with { epochs: [{ train, test, val, state }], ms }. */
  run(gen, epochs) {
    const seq = ++this.seq;
    const p = new Promise((resolve, reject) => this.waiting.set(`run-${seq}`, { resolve, reject }));
    this.worker.postMessage({ type: 'run', gen, seq, epochs });
    return p;
  }

  setCfg(gen, cfg) { if (this.available) this.worker.postMessage({ type: 'set', gen, cfg }); }
  setState(gen, state) { if (this.available) this.worker.postMessage({ type: 'state', gen, state }); }
  terminate() { if (this.worker) this.worker.terminate(); this.available = false; }
}
