"""Runs: reading the run directory that the engines write (docs/EVALUATION.md).

A Run holds what the reports need: wall-clock hours, seeds, threads, cost, the seed-index range covered, the stage
profile of the last progress line, and the patch sizes (blocks2) with a flag for exact counts. Sizes below `floor`
are dropped on reading (huge runs write tens of millions of small rows)."""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CHUNK = 2_000_000


@dataclass
class Run:
    name: str
    hours: float = 0.0
    seeds: float = 0.0
    threads: int | None = None
    cost_per_hour: float | None = None
    first: int | None = None           # first seed index
    next: int | None = None            # next index not done (the run covered [first, next) where it is contiguous)
    sizes: np.ndarray = field(default_factory=lambda: np.zeros(0))
    exact: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))
    rows: pd.DataFrame | None = None   # the hit rows themselves (equiv, recall), when asked for
    stages: list = field(default_factory=list)   # [{name, in, out, share}] from the last progress line
    meta: dict = field(default_factory=dict)
    floor: float = 0.0                 # sizes under this were not read
    exact_from: float | None = None    # every patch from this size on has an exact count (the cascade's last step)

    @property
    def seeds_per_second(self) -> float:
        return self.seeds / (self.hours * 3600) if self.hours > 0 else float('nan')


def _filter_chunks(reader, size_of, floor, keep_rows):
    sizes, exact, rows = [], [], []
    for chunk in reader:
        s, ex = size_of(chunk)
        m = s >= floor
        sizes.append(s[m]); exact.append(ex[m])
        if keep_rows:
            rows.append(chunk[m])
    sizes = np.concatenate(sizes) if sizes else np.zeros(0)
    exact = np.concatenate(exact) if exact else np.zeros(0, dtype=bool)
    return sizes, exact, (pd.concat(rows, ignore_index=True) if keep_rows and rows else None)


def load_native(path: str, floor: float = 0.0, keep_rows: bool = False) -> Run:
    meta = json.load(open(os.path.join(path, 'run.json')))
    run = Run(os.path.basename(os.path.normpath(path)), meta=meta, floor=floor)
    run.threads = meta.get('threads')
    run.cost_per_hour = meta.get('cost_per_hour')
    run.first = meta.get('first')
    run.exact_from = meta.get('exact_from')
    last = None
    prog = os.path.join(path, 'progress.jsonl')
    if os.path.exists(prog):
        for line in open(prog):
            line = line.strip()
            if line:
                last = json.loads(line)
    if last:
        run.hours = last['t'] / 3600
        run.seeds = last['seeds']
        run.next = last.get('next')
        run.stages = last.get('stages', [])

    def size_of(c):
        ex = c['exact'].to_numpy(dtype=float)
        best = ex.copy()
        for col in ('s4', 's8', 's16', 's32'):
            if col in c:
                v = c[col].to_numpy(dtype=float)
                best = np.where(best > 0, best, v)
        return best, ex > 0

    hits = os.path.join(path, 'hits.csv')
    if os.path.exists(hits) and os.path.getsize(hits) > 0:
        reader = pd.read_csv(hits, chunksize=CHUNK, dtype={'seed': 'int64'})
        run.sizes, run.exact, run.rows = _filter_chunks(reader, size_of, floor, keep_rows)
    return run


def load(spec: str, floor: float = 0.0, keep_rows: bool = False) -> Run:
    """A run directory; RUN:HOURSh overrides the run's length."""
    m = re.match(r'^(.*):([0-9.]+)h$', spec)
    path = m.group(1) if m else spec
    if not os.path.isdir(path):
        raise FileNotFoundError(f'no run at {path}')
    run = load_native(path, floor, keep_rows)
    if m:
        run.hours = float(m.group(2))
    return run


def read_reference(path: str) -> pd.DataFrame:
    """A list of known patches for recall: csv with at least seed,size (blocks2), optionally x,z."""
    rows = list(csv.DictReader(open(path)))
    df = pd.DataFrame(rows)
    df['seed'] = df['seed'].astype('int64')
    df['size'] = df['size'].astype(float)
    return df
