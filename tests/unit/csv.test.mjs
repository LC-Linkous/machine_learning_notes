// Unit tests for CSV parsing and sanitizing (js/csv.js).
// Run with: node --test tests/unit/

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { parseCSV, parseNumber, guessColumns, buildDataset, LIMITS } from '../../js/csv.js';

/** Build a valid CSV body: n rows, two numeric features, labels cycling through `labels`. */
function rows(n, labels = ['a', 'b']) {
  return Array.from({ length: n }, (_, i) => `${i},${i % 7},${labels[i % labels.length]}`).join('\n');
}
/** Parse and build with features = first two columns and label = third (the layout used in these tests). */
function dataset(text) {
  const p = parseCSV(text);
  assert.equal(p.fatal, null, `parse failed: ${p.fatal}`);
  return buildDataset(p, [0, 1], 2);
}

describe('parseNumber: features must be plain finite numbers', () => {
  const accepted = ['0', '12', '-0.5', '+3', '.25', '5.', '1e-4', '2.5E3', '-1.5e+2'];
  const rejected = [
    '', ' ', 'NaN', 'Infinity', '-Infinity', '0x1F', '0b101', '0o17', '1,000', '1 000', '1_000',
    '12abc', 'abc12', '1e', '1e+', '--1', '+-1', '1..2', '.', '-', 'e5', '١٢', '１２',
    '=1+1', '+1+1', '-1+1', '@SUM(1)', '=cmd|"/c calc"!A0', 'true', 'null', '[1]', '{}',
    '1e400', '-1e400', // overflow to ±Infinity
  ];
  for (const s of accepted) test(`accepts ${JSON.stringify(s)}`, () => assert.notEqual(parseNumber(s), null));
  for (const s of rejected) test(`rejects ${JSON.stringify(s)}`, () => assert.equal(parseNumber(s), null));
  test('rejects non-strings', () => {
    for (const v of [1, null, undefined, {}, [], { toString: () => '1' }]) assert.equal(parseNumber(v), null);
  });
});

describe('parseCSV: structure', () => {
  test('quoted fields keep commas, newlines and escaped quotes', () => {
    const p = parseCSV('a,b,c\n"1,5","x\ny","say ""hi"""\n');
    assert.deepEqual(p.rows[0].cells, ['1,5', 'x\ny', 'say "hi"']);
  });
  test('CRLF and LF line endings both work, blank lines are skipped', () => {
    const p = parseCSV('a,b,c\r\n1,2,x\r\n\r\n3,4,y\n');
    assert.equal(p.rows.length, 2);
  });
  test('leading BOM is removed from the first header', () => {
    assert.equal(parseCSV('﻿a,b,c\n1,2,x').header[0], 'a');
  });
  test('semicolon and tab delimiters are detected', () => {
    assert.deepEqual(parseCSV('a;b;c\n1;2;x').header, ['a', 'b', 'c']);
    assert.deepEqual(parseCSV('a\tb\tc\n1\t2\tx').header, ['a', 'b', 'c']);
  });
  test('rows with the wrong number of cells are skipped and reported', () => {
    const p = parseCSV('a,b,c\n1,2\n1,2,x,9\n1,2,x');
    assert.equal(p.rows.length, 1);
    assert.equal(p.issues.length, 2);
  });
  test('unclosed quote is reported, not thrown', () => {
    const p = parseCSV('a,b,c\n1,2,"oops');
    assert.ok(p.issues.some((i) => /Unclosed quote/.test(i.msg)));
  });
  test('duplicate and empty header names are made unique', () => {
    const p = parseCSV('a,a,,c\n1,2,3,x');
    assert.equal(new Set(p.header).size, 4);
    assert.ok(p.header.every((h) => h.length > 0));
  });
});

describe('parseCSV: limits', () => {
  test('input over the byte limit is refused before parsing', () => {
    const p = parseCSV('a,b,c\n' + 'x'.repeat(LIMITS.maxBytes));
    assert.match(p.fatal, /larger than/);
    assert.equal(p.rows.length, 0);
  });
  test('byte limit counts UTF-8 bytes, not characters', () => {
    const text = 'a,b,c\n' + 'é'.repeat(LIMITS.maxBytes / 2); // 2 bytes each
    assert.match(parseCSV(text).fatal, /larger than/);
  });
  test('too many columns is fatal', () => {
    const header = Array.from({ length: LIMITS.maxCols + 1 }, (_, i) => `c${i}`).join(',');
    assert.match(parseCSV(`${header}\n`).fatal, /Too many columns/);
  });
  test('fewer than 2 columns is fatal', () => {
    assert.match(parseCSV('only\n1\n2').fatal, /at least 2 columns/);
  });
  test('rows beyond the row limit are dropped with a note', () => {
    const p = parseCSV(`a,b,c\n${rows(LIMITS.maxRows + 50)}`);
    assert.equal(p.rows.length, LIMITS.maxRows);
    assert.ok(p.issues.some((i) => /Only the first/.test(i.msg)));
  });
  test('long header names are cut to the limit', () => {
    const p = parseCSV(`${'h'.repeat(200)},b,c\n1,2,x`);
    assert.equal(p.header[0].length, LIMITS.maxHeaderLen);
  });
  test('rows with an over-long cell are skipped', () => {
    const p = parseCSV(`a,b,c\n1,2,${'z'.repeat(LIMITS.maxCellLen + 1)}\n1,2,x`);
    assert.equal(p.rows.length, 1);
  });
  test('more than the class limit is fatal', () => {
    const labels = Array.from({ length: LIMITS.maxClasses + 1 }, (_, i) => `k${i}`);
    assert.match(dataset(`a,b,label\n${rows(100, labels)}`).fatal, /limit is 10 classes/);
  });
  test('fewer than 10 usable rows is fatal', () => {
    assert.match(dataset(`a,b,label\n${rows(5)}`).fatal, /Need at least 10/);
  });
  test('non-string input is refused', () => {
    assert.ok(parseCSV(undefined).fatal);
    assert.ok(parseCSV({ length: 5 }).fatal);
  });
});

describe('sanitizing: hostile content stays inert data', () => {
  const payloads = [
    '<script>window.__pwned=1</script>',
    '<img src=x onerror=alert(1)>',
    '<svg onload=alert(1)>',
    'javascript:alert(1)',
    '{{constructor.constructor("alert(1)")()}}',
    '${alert(1)}',
    '=HYPERLINK("http://example.com")',
    '@SUM(A1)',
  ];

  test('HTML/JS payloads in labels are kept as plain strings, never evaluated', () => {
    const csv = 'a,b,label\n' + Array.from({ length: 24 }, (_, i) => `${i},${i % 3},"${payloads[i % payloads.length].replace(/"/g, '""')}"`).join('\n');
    const ds = dataset(csv);
    assert.equal(ds.fatal, null);
    assert.deepEqual([...ds.classes].sort(), [...payloads].sort());
    for (const c of ds.classes) assert.equal(typeof c, 'string');
    assert.equal(globalThis.__pwned, undefined);
  });

  test('payloads in feature cells are rejected as "not a number"', () => {
    const csv = `a,b,label\n${rows(12)}\n` + payloads.map((p) => `"${p.replace(/"/g, '""')}",1,a`).join('\n');
    const ds = dataset(csv);
    assert.equal(ds.X.length, 12);
    assert.equal(ds.issues.filter((i) => /not a number/.test(i.msg)).length, payloads.length);
    assert.ok(ds.X.flat().every(Number.isFinite));
  });

  test('formula-injection prefixes are never parsed as numbers', () => {
    for (const s of ['=1', '+1+2', '-1-2', '@1', '=1e3']) assert.equal(parseNumber(s), null, s);
  });

  test('control characters, zero-width and bidi-override characters are stripped', () => {
    const p = parseCSV('a\u0000b,c‮d,e\n1,2,x​y⁦z\u0007');
    assert.equal(p.header[0], 'ab');
    assert.equal(p.header[1], 'cd');
    assert.equal(p.rows[0].cells[2], 'xyz');
  });

  test('__proto__ / constructor as headers or labels do not pollute prototypes', () => {
    const csv = '__proto__,constructor,prototype\n' + Array.from({ length: 20 }, (_, i) => `${i},${i},${['__proto__', 'constructor', 'toString'][i % 3]}`).join('\n');
    const p = parseCSV(csv);
    const ds = buildDataset(p, [0, 1], 2);
    assert.equal(ds.fatal, null);
    assert.deepEqual(ds.classes, ['__proto__', 'constructor', 'toString']);
    assert.equal({}.polluted, undefined);
    assert.equal(Object.prototype.toString.call({}), '[object Object]');
    assert.equal(typeof ({}).constructor, 'function');
    assert.ok(ds.y.every((v) => Number.isInteger(v) && v >= 0 && v < 3));
  });

  test('the error messages quote header names verbatim but only as text', () => {
    const p = parseCSV('"<b>x</b>",b,label\nfoo,1,a\n' + rows(12));
    const ds = buildDataset(p, [0, 1], 2);
    const msg = ds.issues.find((i) => /not a number/.test(i.msg)).msg;
    assert.ok(msg.includes('<b>x</b>')); // the UI must render this with textContent
  });

  test('worst-case number checks stay fast (no regex backtracking blow-up)', () => {
    // Long digit runs that fail at the last character are the classic slow case for number regexes.
    const cell = '1'.repeat(LIMITS.maxCellLen - 1) + 'x';
    const t0 = performance.now();
    for (let i = 0; i < 20000; i++) parseNumber(cell);
    assert.ok(performance.now() - t0 < 500, `took ${(performance.now() - t0).toFixed(0)} ms`);
  });

  test('a maximum-size hostile file parses in reasonable time', () => {
    const cell = '9'.repeat(40) + 'x';
    const line = Array.from({ length: LIMITS.maxCols }, () => cell).join(',');
    let text = Array.from({ length: LIMITS.maxCols }, (_, i) => `c${i}`).join(',') + '\n';
    while (text.length + line.length + 1 < LIMITS.maxBytes) text += line + '\n';
    const t0 = performance.now();
    const p = parseCSV(text);
    const g = guessColumns(p);
    buildDataset(p, g.features.length ? g.features : [0], LIMITS.maxCols - 1);
    assert.ok(performance.now() - t0 < 3000, `took ${(performance.now() - t0).toFixed(0)} ms`);
  });
});

describe('buildDataset', () => {
  test('guessColumns picks the last column as label and mostly-numeric columns as features', () => {
    const p = parseCSV(`a,name,b,label\n${Array.from({ length: 20 }, (_, i) => `${i},row${i},${i * 2},x${i % 2}`).join('\n')}`);
    assert.deepEqual(guessColumns(p), { features: [0, 2], target: 3 });
  });
  test('numeric labels sort numerically, text labels alphabetically', () => {
    assert.deepEqual(dataset(`a,b,label\n${rows(30, ['10', '2', '1'])}`).classes, ['1', '2', '10']);
    assert.deepEqual(dataset(`a,b,label\n${rows(30, ['pear', 'apple'])}`).classes, ['apple', 'pear']);
  });
  test('label column cannot also be a feature', () => {
    const p = parseCSV(`a,b,label\n${rows(20)}`);
    assert.match(buildDataset(p, [0, 2], 2).fatal, /cannot also be a feature/);
  });
  test('issues are sorted by line and capped', () => {
    const bad = Array.from({ length: LIMITS.maxIssuesKept + 50 }, () => 'x,1,a').join('\n');
    const ds = dataset(`a,b,label\n${rows(20)}\n${bad}`);
    assert.equal(ds.issues.length, LIMITS.maxIssuesKept + 1);
    assert.match(ds.issues.at(-1).msg, /more issues/);
    const lines = ds.issues.filter((i) => i.line != null).map((i) => i.line);
    assert.deepEqual(lines, [...lines].sort((x, y) => x - y));
  });
});
