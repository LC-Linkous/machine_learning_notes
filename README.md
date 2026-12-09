# Machine Learning Notes

Notes and interactive tools for the machine learning material I teach. The site runs entirely in the browser and is hosted with GitHub Pages: https://lc-linkous.github.io/machine_learning_notes/

## Table of contents

- [Model Trainer](#model-trainer)
- [Repo layout](#repo-layout)
- [Data and sanitizing](#data-and-sanitizing)
- [The models](#the-models)
- [Running locally](#running-locally)
- [Tests](#tests)
- [Adding a preset dataset](#adding-a-preset-dataset)
- [Hosting](#hosting)
- [License](#license)

## Model Trainer

`trainer.html` lets you load a small dataset and watch a model learn it.

| Area | What it does |
| --- | --- |
| **1 · Data** | Paste CSV, upload a `.csv`, or pick a preset (Blobs, XOR, Circles, Spiral, Iris). Choose feature and label columns, the train/test split, shuffling and normalizing. |
| **Model** | Switch between a neural net, logistic regression, a linear SVM and KNN. Every model uses the same data and split, so test accuracy is directly comparable. |
| **2 · Model view** | Neural net and logistic regression: the network, with edges coloured by weight sign and sized by magnitude, redrawn every epoch. SVM: the boundary, margin band and support vectors. KNN: the test point and its nearest neighbours. |
| **3 · Settings** | Hidden layers and neurons, activation (ReLU, Tanh, Sigmoid, Leaky ReLU), output (Softmax, Sigmoid, Linear), loss, optimizer, learning rate, batch size; L2 and threshold for logistic regression; C for the SVM; k, distance and weighting for KNN. |
| **4 · Outputs** | Train and test accuracy and loss, a loss-over-time chart, and the decision regions on a 2D plot. |
| **Predict** | Picks a random test row, then shows the prediction, the class probabilities and whether it was right. For the neural net and logistic regression it steps through the forward pass layer by layer. |

### Plotting more than two features

The plot has two axes. With more than two features, tick exactly two feature checkboxes to plot (ticking a third unticks the oldest), or tick **PCA view** to plot the two directions with the most spread. In both cases the shading is a flat slice through a model that still uses every feature:

- In checkbox mode, the unplotted features are held at their training average.
- PCA keeps the directions of largest spread, which are not always the directions that separate the classes. The page shows how much spread PC1 and PC2 keep; when that number is low, the picture is hiding a lot.
- Points that look close in the plot can be far apart in the full data, so KNN's "nearest" neighbours may not look nearest.
- PCA is fitted on the training rows only, on normalized inputs.

## Repo layout

```
index.html              landing page
trainer.html            Model Trainer
favicon.svg
css/
  style.css             shared styles
  index.css             landing page
  trainer.css           Model Trainer
js/
  csv.js                CSV parsing and sanitizing
  data.js               seeded RNG, train/test split, normalizing, PCA
  trainer.js            page wiring
  models/
    nn.js               neural network (backprop, SGD and Adam)
    logreg.js           logistic regression
    svm.js              linear SVM (hinge loss)
    knn.js              k-nearest neighbours
  viz/
    network.js          network diagram (SVG)
    plot2d.js           scatter plot and decision regions (canvas)
    charts.js           loss chart
    palette.js          class colours and marker shapes
data/                   preset CSV files
notes/                  course notes (in progress)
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
- **Linear SVM:** stochastic gradient steps on the hinge loss with `lambda = 1 / (C * n)`. One-vs-rest for more than two classes. Support vectors are the training rows on or inside the margin.
- **KNN:** no training. Euclidean or Manhattan distance, equal or distance-weighted votes. Train accuracy is shown as leave-one-out accuracy (for up to 1,500 training rows).

Runs are repeatable: the split and the starting weights come from the **Seed** setting.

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
- **`tests/unit/static.test.mjs`:** fails if any site JavaScript uses `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval`, `new Function`, string timers or `on…` attributes, and checks both pages have a strict Content Security Policy and no inline scripts or handlers.
- **`tests/unit/models.test.mjs`:** backprop against a numerical gradient, every model learning a separable dataset, probability outputs, PCA.
- **`tests/browser/sanitize.test.mjs`:** pastes and uploads CSV files whose column names, labels and cells are script, `<img onerror>`, `<svg onload>`, `<iframe srcdoc>`, `javascript:` and template payloads, then goes through every view (table, all four models, training, Predict, PCA, axes, label change). After each step it checks that no payload ran, no dialog opened, the CSP blocked nothing, no external request was made, and no script, iframe, image or `on…` attribute appeared in the page. It also checks binary and oversized uploads are refused, and that the CSP itself blocks inline script.

`.github/workflows/validate.yml` runs the data check and the tests on pushes to `main` and on pull requests. GitHub Pages does not need it.

## Adding a preset dataset

1. Add a CSV to `data/` with a header row, numeric feature columns and the label in the last column.
2. Run `python scripts/validate.py`.
3. Add a button for it in the Presets panel in `trainer.html` (`data-preset` is the file name without `.csv`).

The included presets are generated (Blobs, XOR, Circles, Spiral) except Iris, which is Fisher's 1936 iris measurements.

## Hosting

GitHub Pages, deployed from the root of the `main` branch. The empty `.nojekyll` file tells Pages to publish the files as they are, without running Jekyll.

## License

GPL-2.0. See [LICENSE](LICENSE).
