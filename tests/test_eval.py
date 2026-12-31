"""The evaluation statistics on synthetic data with known answers, and the run format end to end."""
import json
import math
import os

import numpy as np
import pytest

from octavian.eval import report, runs, stats


def test_poisson_interval_known_values():
    lo, hi = stats.poisson_interval(0)
    assert lo == 0 and abs(hi - 3.689) < 1e-3
    lo, hi = stats.poisson_interval(10)
    assert abs(lo - 4.795) < 1e-3 and abs(hi - 18.39) < 1e-2


def test_efold_recovered_and_interval_covers():
    rng = np.random.default_rng(1)
    covered = 0
    for _ in range(200):
        s = 2.5e6 + rng.exponential(0.3e6, 400)
        t = stats.tail(s, 2.5e6, pareto=False)
        covered += t.efold_lo <= 0.3e6 <= t.efold_hi
    assert 180 <= covered <= 198          # about 95% of 200


def test_pareto_shape_detects_soft_tail():
    rng = np.random.default_rng(2)
    e = stats.stats.genpareto.rvs(-0.2, scale=0.3e6, size=5000, random_state=rng)
    t = stats.tail(2e6 + e, 2e6)
    assert t.xi < -0.1 and t.xi_p < 1e-3
    t = stats.tail(2e6 + rng.exponential(0.3e6, 5000), 2e6)
    assert t.xi_p > 0.001


def test_time_to_matches_formula():
    t = stats.Tail(2.5e6, 1000, 0.3e6, 0.28e6, 0.32e6)
    f = stats.time_to(100.0, t, 4.0e6)
    assert math.isclose(f.hours, 1 / (100 * math.exp(-1.5e6 / 0.3e6)))
    assert f.lo < f.hours < f.hi


def test_rate_ratio_interval():
    r, lo, hi = stats.rate_ratio(200, 1.0, 100, 1.0)
    assert math.isclose(r, 2.0) and lo < 2.0 < hi and lo > 1.5 and hi < 2.6


def test_time_ratio_split():
    ta = stats.Tail(2.5e6, 1000, 0.30e6, 0, 0)
    tb = stats.Tail(2.5e6, 1000, 0.25e6, 0, 0)
    r, lo, hi, uniform, shape = stats.time_ratio(200, ta, 100, tb, 4e6)
    assert math.isclose(math.log(r), uniform + shape, rel_tol=1e-9)
    assert uniform > 0 and shape > 0


def write_run(path, rows, t=3600.0, seeds=1e9, first=0, nxt=None):
    os.makedirs(path, exist_ok=True)
    json.dump({'engine': 'test', 'threads': 4, 'first': first}, open(os.path.join(path, 'run.json'), 'w'))
    with open(os.path.join(path, 'progress.jsonl'), 'w') as f:
        f.write(json.dumps({'t': t, 'seeds': seeds, 'next': nxt or first + int(seeds),
                            'stages': [{'name': 'gate', 'in': seeds, 'out': seeds / 100, 'share': 0.5}]}) + '\n')
    with open(os.path.join(path, 'hits.csv'), 'w') as f:
        f.write('seed,x,z,biome,s32,s16,s8,s4,exact\n')
        for r in rows:
            f.write(','.join(str(v) for v in r) + '\n')


def test_native_run_and_equiv(tmp_path):
    rows = [(i, 0, 0, 179, 1000000, 1100000, 1200000, 1250000, 1260000 if i % 2 else 0) for i in range(50)]
    a, b = str(tmp_path / 'a'), str(tmp_path / 'b')
    write_run(a, rows); write_run(b, list(reversed(rows)))
    ra, rb = runs.load(a, keep_rows=True), runs.load(b, keep_rows=True)
    assert len(ra.sizes) == 50 and ra.exact.sum() == 25
    assert ra.sizes[1] == 1260000 and ra.sizes[0] == 1250000
    ok, _ = report.equiv(ra, rb)
    assert ok
    write_run(b, rows[:-1])
    ok, text = report.equiv(ra, runs.load(b, keep_rows=True))
    assert not ok and '1 only in A' in text
    s = report.summary(ra, 1e6)
    assert s['rates'][0]['count'] == 50
