#!/usr/bin/env python3
"""Check the preset CSV files in data/ against the same limits the Model Trainer enforces.

Run from the repo root:  python scripts/validate.py
Exits with status 1 if any file has a problem.
"""
import csv
import math
import re
import sys
from pathlib import Path

MAX_BYTES = 1_000_000
MAX_ROWS = 5000
MAX_COLS = 20
MAX_HEADER_LEN = 40
MAX_CELL_LEN = 100
MAX_CLASSES = 10
NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def check(path: Path) -> list[str]:
    problems = []
    if path.stat().st_size > MAX_BYTES:
        return [f"larger than {MAX_BYTES} bytes"]
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    if not rows:
        return ["empty file"]
    header, body = rows[0], [r for r in rows[1:] if any(c.strip() for c in r)]
    if len(header) < 2 or len(header) > MAX_COLS:
        problems.append(f"has {len(header)} columns (need 2 to {MAX_COLS})")
    for name in header:
        if not name.strip() or len(name) > MAX_HEADER_LEN:
            problems.append(f"bad column name {name!r}")
    if len(body) < 10 or len(body) > MAX_ROWS:
        problems.append(f"has {len(body)} data rows (need 10 to {MAX_ROWS})")
    labels = set()
    for i, row in enumerate(body, start=2):
        if len(row) != len(header):
            problems.append(f"line {i}: {len(row)} cells, expected {len(header)}")
            continue
        for name, cell in zip(header[:-1], row[:-1]):
            cell = cell.strip()
            if not NUMBER_RE.match(cell) or not math.isfinite(float(cell)):
                problems.append(f"line {i}: {name} = {cell!r} is not a plain number")
        if any(len(cell) > MAX_CELL_LEN for cell in row):
            problems.append(f"line {i}: a cell is longer than {MAX_CELL_LEN} characters")
        label = row[-1].strip()
        if not label:
            problems.append(f"line {i}: empty label")
        labels.add(label)
    if not 2 <= len(labels) <= MAX_CLASSES:
        problems.append(f"has {len(labels)} classes (need 2 to {MAX_CLASSES})")
    return problems


def main() -> int:
    root = Path(__file__).resolve().parent.parent / "data"
    files = sorted(root.glob("*.csv"))
    if not files:
        print("No CSV files found in data/")
        return 1
    failed = False
    for path in files:
        problems = check(path)
        if problems:
            failed = True
            print(f"FAIL {path.name}")
            for p in problems[:20]:
                print(f"     {p}")
        else:
            print(f"ok   {path.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
