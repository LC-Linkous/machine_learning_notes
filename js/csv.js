// CSV parsing and sanitizing for user-supplied data.
//
// Everything here treats input as untrusted text:
//   - size, row, column and header-length limits are checked before or while parsing
//   - feature cells must be plain finite numbers (no NaN, Infinity, hex, etc.)
//   - rows that fail are skipped and reported, never silently "fixed"
//   - nothing in this module touches the DOM; callers must render with textContent

export const LIMITS = Object.freeze({
  maxBytes: 1_000_000,   // 1 MB
  maxRows: 5000,         // data rows, not counting the header
  maxCols: 20,
  maxHeaderLen: 40,
  maxCellLen: 100,
  maxClasses: 10,
  maxIssuesKept: 200,
});

// Plain decimal or scientific notation only. Rejects "", "0x1F", "Infinity", "1,000", " 12abc".
const NUMBER_RE = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/; // no overlapping groups, so no backtracking blow-up

export function parseNumber(cell) {
  if (typeof cell !== 'string' || !NUMBER_RE.test(cell)) return null;
  const v = Number(cell);
  return Number.isFinite(v) ? v : null;
}

// Strip control characters (except tab) so nothing odd ends up in labels or headers.
function cleanText(s) {
  // eslint-disable-next-line no-control-regex
  return s.replace(/[\u0000-\u0008\u000B-\u001F\u007F​-‏‪-‮⁦-⁩]/g, '').trim();
}

// Byte length of a string as UTF-8, without allocating an encoder per call.
export function utf8Bytes(str) {
  return new TextEncoder().encode(str).length;
}

/**
 * Split CSV text into rows of string cells. Handles quoted fields ("a,b"), escaped quotes (""),
 * CRLF/LF line endings and a leading BOM. Stops early if the row/column limits are blown.
 * Returns { header, rows: [{line, cells}], issues, fatal }.
 */
export function parseCSV(text, limits = LIMITS) {
  const issues = [];
  const result = { header: [], rows: [], issues, fatal: null };

  if (typeof text !== 'string') {
    result.fatal = 'Input is not text.';
    return result;
  }
  if (utf8Bytes(text) > limits.maxBytes) {
    result.fatal = `Data is larger than ${(limits.maxBytes / 1e6).toFixed(0)} MB.`;
    return result;
  }
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);

  // Detect delimiter from the first line: comma (default), semicolon or tab.
  const firstLine = text.slice(0, text.search(/\r?\n|$/));
  const counts = { ',': 0, ';': 0, '\t': 0 };
  let inQ = false;
  for (const ch of firstLine) {
    if (ch === '"') inQ = !inQ;
    else if (!inQ && ch in counts) counts[ch]++;
  }
  const delim = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][1] > 0
    ? Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0]
    : ',';

  const records = [];
  let row = [], cell = '', quoted = false, line = 1, rowLine = 1;
  const pushCell = () => { row.push(cell); cell = ''; };
  const pushRow = () => {
    pushCell();
    // Skip lines that are completely empty.
    if (!(row.length === 1 && row[0].trim() === '')) records.push({ line: rowLine, cells: row });
    row = [];
    rowLine = line;
  };

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') { cell += '"'; i++; }
        else quoted = false;
      } else {
        if (ch === '\n') line++;
        cell += ch;
      }
      continue;
    }
    if (ch === '"' && cell.trim() === '') { quoted = true; cell = ''; }
    else if (ch === delim) pushCell();
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      line++;
      pushRow();
      if (records.length > limits.maxRows + 1) break;
    } else cell += ch;
  }
  if (cell !== '' || row.length) pushRow();

  if (quoted) issues.push({ line, msg: 'Unclosed quote; the rest of the file was read as one cell.' });
  if (records.length === 0) { result.fatal = 'No rows found.'; return result; }

  // Header
  const rawHeader = records[0].cells.map(cleanText);
  if (rawHeader.length > limits.maxCols) {
    result.fatal = `Too many columns (${rawHeader.length}). The limit is ${limits.maxCols}.`;
    return result;
  }
  if (rawHeader.length < 2) {
    result.fatal = 'Need at least 2 columns: one or more features and a label.';
    return result;
  }
  const seen = new Set();
  result.header = rawHeader.map((h, i) => {
    let name = h.slice(0, limits.maxHeaderLen) || `col${i + 1}`;
    if (h.length > limits.maxHeaderLen) issues.push({ line: 1, msg: `Column ${i + 1} name was shortened to ${limits.maxHeaderLen} characters.` });
    while (seen.has(name)) name = `${name}_${i + 1}`;
    seen.add(name);
    return name;
  });

  let body = records.slice(1);
  if (body.length > limits.maxRows) {
    issues.push({ line: body[limits.maxRows].line, msg: `Only the first ${limits.maxRows} rows were kept.` });
    body = body.slice(0, limits.maxRows);
  }

  for (const rec of body) {
    if (rec.cells.length !== result.header.length) {
      issues.push({ line: rec.line, msg: `Has ${rec.cells.length} cells, expected ${result.header.length}. Skipped.` });
      continue;
    }
    const cells = rec.cells.map(cleanText);
    const longIdx = cells.findIndex((c) => c.length > limits.maxCellLen);
    if (longIdx >= 0) {
      issues.push({ line: rec.line, msg: `Cell in "${result.header[longIdx]}" is longer than ${limits.maxCellLen} characters. Skipped.` });
      continue;
    }
    result.rows.push({ line: rec.line, cells });
  }
  return result;
}

/** Guess sensible defaults: label = last column, features = other columns that are mostly numeric. */
export function guessColumns(parsed) {
  const n = parsed.header.length;
  const target = n - 1;
  const sample = parsed.rows.slice(0, 50);
  const features = [];
  for (let c = 0; c < n; c++) {
    if (c === target) continue;
    const ok = sample.filter((r) => parseNumber(r.cells[c]) !== null).length;
    if (sample.length === 0 || ok / sample.length >= 0.8) features.push(c);
  }
  return { features, target };
}

/**
 * Turn parsed rows into a numeric dataset.
 * Returns { X, y, raw, lines, classes, featureNames, targetName, issues, total, fatal }.
 */
export function buildDataset(parsed, featureCols, targetCol, limits = LIMITS) {
  const issues = [...parsed.issues];
  const out = {
    X: [], y: [], raw: [], lines: [], classes: [],
    featureNames: featureCols.map((c) => parsed.header[c]),
    targetName: parsed.header[targetCol],
    issues, total: parsed.rows.length, fatal: null,
  };
  if (!featureCols.length) { out.fatal = 'Pick at least one feature column.'; return out; }
  if (featureCols.includes(targetCol)) { out.fatal = 'The label column cannot also be a feature.'; return out; }

  const labels = [];
  for (const r of parsed.rows) {
    const vals = [];
    let bad = -1;
    for (const c of featureCols) {
      const v = parseNumber(r.cells[c]);
      if (v === null) { bad = c; break; }
      vals.push(v);
    }
    if (bad >= 0) {
      const shown = r.cells[bad] === '' ? 'is empty' : 'is not a number';
      issues.push({ line: r.line, msg: `"${parsed.header[bad]}" ${shown}. Skipped.` });
      continue;
    }
    const label = r.cells[targetCol];
    if (label === '') { issues.push({ line: r.line, msg: 'Label is empty. Skipped.' }); continue; }
    out.X.push(vals);
    out.raw.push(vals.slice());
    out.lines.push(r.line);
    labels.push(label);
  }

  const classSet = [...new Set(labels)];
  // Numeric labels sort numerically ("2" before "10"); text labels sort alphabetically.
  const allNum = classSet.every((c) => parseNumber(c) !== null);
  classSet.sort(allNum ? (a, b) => Number(a) - Number(b) : (a, b) => a.localeCompare(b));
  if (classSet.length > limits.maxClasses) {
    out.fatal = `Found ${classSet.length} different labels. The limit is ${limits.maxClasses} classes; is the label column right?`;
    return out;
  }
  if (classSet.length < 2) { out.fatal = 'Need at least 2 different labels to classify.'; return out; }
  out.classes = classSet;
  const idx = new Map(classSet.map((c, i) => [c, i]));
  out.y = labels.map((l) => idx.get(l));
  if (out.X.length < 10) out.fatal = `Only ${out.X.length} usable rows. Need at least 10.`;
  issues.sort((a, b) => (a.line ?? Infinity) - (b.line ?? Infinity));
  if (issues.length > limits.maxIssuesKept) {
    const extra = issues.length - limits.maxIssuesKept;
    issues.length = limits.maxIssuesKept;
    issues.push({ line: null, msg: `…and ${extra} more issues.` });
  }
  return out;
}
