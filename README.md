# Machine Learning Notes

Notes and interactive tools for the machine learning material I teach. The site runs entirely in the browser and is hosted with GitHub Pages: https://lc-linkous.github.io/machine_learning_notes/

## Table of contents

- [Top bar](#top-bar)
- [Topic map](#topic-map)
- [Model Trainer](#model-trainer)
- [Repo layout](#repo-layout)
- [Data and sanitizing](#data-and-sanitizing)
- [The models](#the-models)
- [Running locally](#running-locally)
- [Tests](#tests)
- [Adding a preset dataset](#adding-a-preset-dataset)
- [Hosting](#hosting)
- [Third-party code](#third-party-code)
- [License](#license)

## Top bar

Every page has the same actions at the top right, wired by `js/site.js`:

| Action | What it does |
| --- | --- |
| **Dark mode / Light mode** | Switches the theme. The choice is saved in this browser (`ml-notes-theme` in local storage), never in a link; with no choice the system setting decides. `js/theme-init.js` sets the theme in `<head>` before the first paint, so dark visits don't flash white. Plots, the network diagram and the topic widgets redraw in theme colours (`js/viz/palette.js`); saved PNG/SVG files and printouts are always light. |
| **Reset page** | Trainer: reloads `trainer.html` with no settings (default preset, cleared pasted data). Topic map: closes the topic and returns to the Map view; marks are kept. Not shown on the landing and About pages. |
| **Share link** | Copies a link that reopens this view. Trainer: the same settings as **Copy link to these settings** (pasted data is never included). Topic map: the open topic or view as a hash (`#backprop`, `#timeline`). |
| **Report a problem** | Opens the bug form with the share link and browser filled in (`?template=bug_report.yml&share_link=…&browser=…`). |
| **Source** / **About** | The repository, and `about.html` (what each page does, the top bar, privacy). |

A page with its own state calls `registerPage({ shareUrl, shareNote, reset, onTheme })` from `js/site.js`; pages that don't register share their plain address.

## Topic map

`notes.html` is an interactive map of the course topics, in the same style as electromagnetics_notes.

| View | What it does |
| --- | --- |
| **Map** | Topics in columns by stage (Foundations, Linear models, Neural networks, Other methods, In practice). Arrows point from a topic to the topics that build on it. |
| **Timeline** | Milestones from least squares (1805) to transformers (2017), each linked to its topic. |
| **My progress** | Topics grouped by how sure the student marked them (shaky, okay, solid), with a printable study list. Marks are saved in the student's own browser only. |

Clicking a topic opens a card with a summary, key points, equations (KaTeX), **Try it** links, two **Check yourself** questions and the topics it builds on and leads to. Answering both questions suggests a mark (two right: solid, one: okay, none: shaky); the student decides whether to apply it. Some topics also have a small interactive plot: the activation functions and their slopes, and gradient descent on a narrow valley with a learning-rate slider.

Each Try it link opens `trainer.html` with settings already chosen, for example `trainer.html?preset=xor&model=nn&layers=0` to show a network with no hidden layer failing on XOR. Some ask for a prediction first ("Will a network with no hidden layer learn XOR?"). The link appears only after the student picks an answer, with the explanation folded underneath.

The **My progress** view also shows a **progress code** such as `ML1-3b71-30102000000000`: one digit per topic plus a check of the topic list. Students can hand it in with the printed study list, or paste it into another browser to bring their marks across. A code made for a different topic list is refused.

The starter content is deliberately generic; it lives in `notes/topics.json` and `notes/timeline.json`. Class PDFs will go in `notes/`.

### Editing topics

Each topic in `notes/topics.json` has:

- `id` (lowercase, dashes), `stage`, `title`, `summary`, `points` (list)
- `equations`: `{ "tex": "...", "caption": "..." }`. TeX is rendered with KaTeX with `trust` off, so `\href`, `\url` and HTML commands are refused. Remember to double backslashes in JSON.
- `tryIt`: `{ "label", "note", "settings": { ... } }`. Settings use the same names as the trainer's address (below). The easiest way to write one: set the trainer up, click **Copy link to these settings**, and copy the values.
- `requires`: ids of the topics it builds on (these are the arrows).
- `quiz` (optional, two or more recommended): `{ "q", "options": [...], "answer": index, "explain" }`.
- `ask` on a Try it item (optional): `{ "question", "options", "answer", "explain" }` for a predict-before-you-click prompt.
- `widget` (optional): `activations` or `gradient-descent`.

Adding or reordering topics changes the progress-code check, so codes from before the change will not load. Do this between terms rather than mid-semester.

`npm run test:unit` checks the file: ids, links, that every equation renders, and that every Try it setting is accepted.

### Trainer settings in the address

`trainer.html` reads settings from its address. Only known names and values are used; anything else is ignored, so a hostile link cannot inject anything (see `js/params.js` and its tests).

| Setting | Values |
| --- | --- |
| `preset` | `blobs`, `xor`, `circles`, `spiral`, `iris` |
| `model` | `nn`, `logreg`, `svm`, `knn` |
| `split`, `shuffle`, `normalize`, `seed`, `pca` | 50–95 in steps of 5; `0`/`1`; `0`/`1`; 0–999999; `0`/`1` |
| `epochs`, `speed`, `train` | 1–5000; 1–100; `1` starts training straight away |
| `lr`, `batch` | `0.001` … `1`; `1`, `8`, `16`, `32`, `full` |
| `layers`, `neurons`, `act`, `out`, `loss`, `opt` | 0–4; e.g. `8,8` (1–12 each); `relu`/`tanh`/`sigmoid`/`leaky`; `softmax`/`sigmoid`/`linear`; `ce`/`mse`; `adam`/`sgd` |
| `l2`, `thr`, `mc` | `0`, `0.001`, `0.01`, `0.1` (neural net and logistic regression); 0.05–0.95; `softmax`/`ovr` |
| `c`, `kernel`, `gamma` | 0.01–100; `linear`/`rbf`; 0.1–20 |
| `early`, `patience` | `0`/`1`; 5–200 |
| `points`, `noise` | with a 2-feature `preset`, generate it instead: 50–1000 in steps of 50; 0–0.5 |
| `k`, `metric`, `weight` | 1–25; `euclidean`/`manhattan`; `uniform`/`distance` |
| `from` | a topic id; shows a "Back to the topic" link |
| `worker` | `0` trains on the page instead of in a background worker (for testing) |

## Model Trainer

`trainer.html` lets you load a small dataset and watch a model learn it.

| Area | What it does |
| --- | --- |
| **1 · Data** | Paste CSV, upload a `.csv`, pick a preset (Blobs, XOR, Circles, Spiral, Iris), or generate a new version of a 2-feature preset with a chosen number of points and amount of noise. Choose feature and label columns, the train/test split, shuffling and normalizing. |
| **Model** | Switch between a neural net, logistic regression, an SVM and KNN. Every model uses the same data and split, so test accuracy is directly comparable. **Compare all four** trains each with its current settings and shows test and train accuracy, time and stored values side by side. |
| **2 · Model view** | Neural net and logistic regression: the network, with edges coloured by weight sign and sized by magnitude, redrawn every epoch. SVM: the boundary, margin band and support vectors. KNN: the test point and its nearest neighbours. |
| **3 · Settings** | Hidden layers and neurons, activation (ReLU, Tanh, Sigmoid, Leaky ReLU), output (Softmax, Sigmoid, Linear), loss, optimizer, learning rate, batch size; L2 and threshold for logistic regression; the kernel (linear or RBF), γ and C for the SVM; L2 and early stopping for the neural net; k, distance and weighting for KNN. |
| **4 · Outputs** | Train and test accuracy and loss, a confusion matrix (test or train rows), a loss-over-time chart, and the decision regions on a 2D plot. With an RBF kernel the plot also traces the curved boundary and margins. |
| **Predict** | Picks a random test row, then shows the prediction, the class probabilities and whether it was right. For the neural net and logistic regression it steps through the forward pass layer by layer. |
| **Backward pass** | After a prediction, switch the network view to the backward pass: each layer's error signal δ and each weight's gradient, from the output back to the input, all on one scale so vanishing gradients look thin. Pick a different "true label" to see how the gradients change. |
| **Click the plot** | Click anywhere on the plot to predict that point. Features not on the plot are held at their training average. |
| **Draw your own** | In Presets, choose *Draw your own* and click or drag on the plot to place points of up to four classes. The points become CSV and go through the same checks as pasted data. |
| **Save for slides** | Save the plot (with a title line and class legend) and the loss chart as PNG, and the network as SVG or PNG. |
| **Replay** | Every epoch's weights are kept (thinned on long runs). Drag the Replay slider to see the network, boundary and scores at any earlier epoch. |

### Plotting more than two features

The plot has two axes. With more than two features, tick exactly two feature checkboxes to plot (ticking a third unticks the oldest), or tick **PCA view** to plot the two directions with the most spread. In both cases the shading is a flat slice through a model that still uses every feature:

- In checkbox mode, the unplotted features are held at their training average.
- PCA keeps the directions of largest spread, which are not always the directions that separate the classes. The page shows how much spread PC1 and PC2 keep; when that number is low, the picture is hiding a lot.
- Points that look close in the plot can be far apart in the full data, so KNN's "nearest" neighbours may not look nearest.
- PCA is fitted on the training rows only, on normalized inputs.

## Repo layout

```
index.html              landing page
about.html              about the site, the top bar, privacy
notes.html              topic map, timeline and progress
trainer.html            Model Trainer
favicon.svg
css/
  style.css             shared styles
  index.css             landing page
  notes.css             topic map
  trainer.css           Model Trainer
js/
  csv.js                CSV parsing and sanitizing
  data.js               seeded RNG, train/test split, normalizing, PCA
  params.js             trainer settings in the address (whitelist)
  format.js             probability, loss and accuracy formatting
  generate.js           generated versions of the 2-feature presets
  theme-init.js         sets the light / dark theme before the first paint
  site.js               top-bar actions shared by every page
  notes.js              topic map page
  widgets.js            interactive plots in topic cards
  progress-code.js      progress codes (encode and strict decode)
  trainer.js            page wiring
  train-worker.js       background training
  train-client.js       page side of the worker
  models/
    nn.js               neural network (backprop, SGD and Adam)
    logreg.js           logistic regression
    svm.js              SVM: linear or RBF kernel (hinge loss)
    knn.js              k-nearest neighbours
  viz/
    network.js          network diagram (SVG)
    plot2d.js           scatter plot and decision regions (canvas)
    charts.js           loss chart
    palette.js          class colours, marker shapes, light / dark drawing colours
    export.js           saving PNG and SVG files
data/                   preset CSV files
notes/
  topics.json           topics, equations and Try it links
  timeline.json         history timeline
vendor/katex/           KaTeX 0.19.1 (MIT): script, stylesheet, woff2 fonts
tests/
  unit/                 CSV sanitizing, static safety checks, model checks
  browser/              hostile data loaded into the real page
scripts/validate.py     checks the preset CSVs
.github/workflows/      runs the validator and the tests on pushes and pull requests
package.json            test tooling only; the site has no runtime dependencies
```

## Data and sanitizing

Anything pasted or uploaded is treated as untrusted text. Nothing is sent anywhere; it all stays in the browser.

- **Limits:** 1 MB, 5,000 rows, 20 columns, 40-character column names, 100-character cells and 10 classes. File size is checked before the file is read.
- **Parsing:** quoted fields, escaped quotes, CRLF/LF and a leading BOM are handled. Comma, semicolon and tab delimiters are detected from the header row. Control characters and invisible direction-override characters are stripped.
- **Features must be plain numbers.** `12`, `-0.5`, `.3`, `1e-4` are accepted; `NaN`, `Infinity`, `0x1F`, `1,000` and empty cells are not. Rows that fail are skipped and listed by line number, never silently changed.
- **Labels are strings.** Numeric labels sort numerically; others alphabetically.
- **Rendering:** every value is put on the page with `textContent`, never `innerHTML`, and the page sets a Content Security Policy that blocks inline and third-party scripts.
- **Exports:** there is no CSV export yet. If one is added, cells starting with `=`, `+`, `-` or `@` must be prefixed with `'` so spreadsheet apps do not run them as formulas.

## The models

All four are written by hand in plain JavaScript with no dependencies, so the code matches what the page shows. They share one interface: `trainEpoch(X, y)`, `loss(X, y)`, `predictProba(x)` and `predict(x)`.

- **Neural net:** fully connected, 0 to 4 hidden layers of 1 to 12 neurons. He initialization for ReLU-style activations, Xavier for Tanh and Sigmoid. Cross-entropy (Softmax or Sigmoid outputs) or MSE. SGD or Adam, mini-batches.
- **Logistic regression:** a network with no hidden layers. Two classes use one sigmoid output and an adjustable threshold; three or more use softmax or one-vs-rest. Optional L2 penalty.
- **SVM:** linear, by stochastic gradient steps on the hinge loss with `lambda = 1 / (C * n)`; or with an RBF kernel, trained by kernel Pegasos (rows that violate the margin get their weight α increased). One-vs-rest for more than two classes. Support vectors are the training rows on or inside the margin. Up to 1,200 training rows, the kernel values are cached.
- **Early stopping** (neural net and logistic regression) holds back 20% of the training rows as a validation set, stops when its loss has not improved for *patience* epochs, and keeps the best weights. The test set is never used for this.
- **KNN:** no training. Euclidean or Manhattan distance, equal or distance-weighted votes. Train accuracy is shown as leave-one-out accuracy (for up to 1,500 training rows).

Runs are repeatable: the split and the starting weights come from the **Seed** setting.

Training runs in a background worker (`js/train-worker.js`) so the page stays responsive on large datasets. The page keeps its own copy of the model, updated with the weights the worker sends after each epoch, for drawing and predicting. The worker uses the same code and seed, so results are identical to training on the page (`trainer.html?worker=0` does that, and the tests check the two match). If a worker can't start, the page trains by itself. **Compare all four** also trains in workers.

## Running locally

The pages use ES modules and load presets with `fetch`, so they must be served over HTTP rather than opened as files:

```bash
python -m http.server 8000
# then open http://localhost:8000/trainer.html
```

There is no build step.

## Tests

The site itself needs nothing installed. The tests use Node's built-in test runner, plus Playwright for the browser tests:

```bash
npm install
npx playwright install chromium
npm test                # everything
npm run test:unit       # no browser needed
npm run test:browser
```

What they cover:

- **`tests/unit/csv.test.mjs`:** which cells count as numbers (and which do not: `NaN`, `Infinity`, hex, `1,000`, `=1+1`, `@SUM(…)`…), quoting and delimiters, every limit, stripping of control and bidi-override characters, `__proto__`/`constructor` as headers or labels, HTML and script payloads kept as plain strings, and a worst-case timing check so the number check cannot be made slow on purpose.
- **`tests/unit/static.test.mjs`:** fails if any site JavaScript uses `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, `new Function`, string timers or `on…` attributes, and checks every page has a strict Content Security Policy and no inline scripts or handlers.
- **`tests/unit/params.test.mjs`:** trainer settings in the address: valid ones are read, and script payloads, path tricks, `javascript:` links, out-of-range and malformed numbers, `__proto__` keys and oversized values are all dropped.
- **`tests/unit/progress-code.test.mjs`:** codes round-trip, codes for a different topic list are refused, and malformed or hostile codes are refused without changing anything.
- **`tests/unit/content.test.mjs`:** the notes files: ids, links between topics (no cycles), that every Try it setting is accepted, that every quiz and predict-before prompt is well-formed with a valid answer, that every equation renders in KaTeX, and that KaTeX refuses link and HTML commands.
- **`tests/unit/format.test.mjs`:** probabilities never show 100% or 0% unless exact (only KNN votes can be), small losses are not rounded to 0, and accuracy never rounds a miss up to 100%.
- **`tests/unit/generate.test.mjs`:** generated presets are repeatable for a seed, pass the CSV checks, follow the XOR rule without noise, and clamp out-of-range settings.
- **`tests/unit/models.test.mjs`:** backprop against a numerical gradient for every weight, saved weight snapshots restoring identical predictions, every model learning a separable dataset, the RBF SVM learning Circles where the linear one cannot, probability outputs, PCA.
- **`tests/browser/sanitize.test.mjs`:** pastes and uploads CSV files whose column names, labels and cells are script, `<img onerror>`, `<svg onload>`, `<iframe srcdoc>`, `javascript:` and template payloads, then goes through every view (table, all four models, training, Predict, PCA, axes, label change). After each step it checks that no payload ran, no dialog opened, the CSP blocked nothing, no external request was made, and no script, iframe, image or `on…` attribute appeared in the page. It also checks binary and oversized uploads are refused, and that the CSP itself blocks inline script.
- **`tests/browser/predict.test.mjs`:** clicks Predict 20 times for six preset/model pairs and checks each card against the CSV file: the values shown are the ones on the named line, the actual label is that line's label, the highlighted bar is the predicted class, and the verdict says Correct exactly when they match. On XOR it also checks each label against the XOR rule.
- **`tests/browser/interact.test.mjs`:** the backward pass (steps, gradient sizes, changing the true label), clicking the plot to predict, replay, and drawing points that then load through the CSV checks.
- **`tests/browser/topbar.test.mjs`:** every top-bar action on every page; the theme toggle (switching, remembered across pages, following the system setting until chosen); the trainer redrawing dark, saving light files from dark mode, its share link and Reset; the topic map's share link and Reset (marks kept).
- **`tests/browser/evaluate.test.mjs`:** the confusion matrix adds up to the row counts and matches the accuracy, the comparison table, early stopping (stops after exactly *patience* epochs without improvement), the Generate button, and the RBF kernel on Circles.
- **`tests/browser/worker-export.test.mjs`:** the worker and on-page training give identical results (neural net, RBF SVM, and early stopping), and the Save buttons produce valid PNG and SVG files, with hostile column names and labels escaped as text in the SVG.
- **`tests/browser/notes.test.mjs`:** opens every topic and checks its equations render; checks the timeline, progress view and saved marks; checks that a hostile page hash or hostile saved marks are ignored; follows sample Try it links and checks the trainer picks up their settings; loads the trainer with hostile addresses and checks it falls back to defaults with nothing run; and checks **Copy link to these settings** round-trips. It also answers self-check questions and applies the suggested mark, checks predict-before prompts hide the link until answered, drives both widgets, and round-trips a progress code while refusing a hostile one.

`.github/workflows/validate.yml` runs the data check and the tests on pushes to `main` and on pull requests. GitHub Pages does not need it.

## Adding a preset dataset

1. Add a CSV to `data/` with a header row, numeric feature columns and the label in the last column.
2. Run `python scripts/validate.py`.
3. Add a button for it in the Presets panel in `trainer.html` (`data-preset` is the file name without `.csv`).

The included presets are generated (Blobs, XOR, Circles, Spiral) except Iris, which is Fisher's 1936 iris measurements.

## Hosting

GitHub Pages, deployed from the root of the `main` branch. The empty `.nojekyll` file tells Pages to publish the files as they are, without running Jekyll.

## Third-party code

KaTeX 0.19.1 (MIT) is copied into `vendor/katex/` so pages load nothing from other sites. Only the minified script, the stylesheet and the woff2 fonts are included. Equations are drawn with `katex.render`, which builds DOM nodes rather than an HTML string, so the Content Security Policy can stay strict. A few rarely used styles (the error colour, `\fcolorbox` borders) are set by KaTeX as inline style attributes, which the policy blocks; they render slightly plainer.

## License

GPL-2.0. See [LICENSE](LICENSE).
