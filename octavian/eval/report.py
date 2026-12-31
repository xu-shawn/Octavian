"""Reports over runs (docs/EVALUATION.md): rates, tail, time to X, arms, equivalence, recall, stage profile."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import stats
from .runs import Run


def fmt_size(v: float) -> str:
    return f'{v / 1e6:.3g}M' if abs(v) >= 1e5 else f'{v:,.0f}'


def default_y0(run: Run) -> float:
    if run.exact_from:
        return run.exact_from
    s = np.sort(run.sizes)[::-1]
    return float(s[min(len(s) - 1, 999)]) if len(s) else 0.0


def summary(run: Run, y0: float | None = None, xs: list[float] | None = None, ys: list[float] | None = None,
            record: float | None = None) -> dict:
    """Everything one run says: rates at ys, the tail above y0, forecasts to each x (and to the record)."""
    y0 = default_y0(run) if y0 is None else y0
    t = stats.tail(run.sizes, y0)
    ys = ys or ([y0, y0 + t.efold, y0 + 2 * t.efold] if t.n else [y0])
    rates = []
    for y in ys:
        k = int(np.sum(run.sizes >= y))
        lo, hi = stats.poisson_interval(k)
        rates.append({'y': y, 'count': k, 'per_hour': k / run.hours, 'lo': lo / run.hours, 'hi': hi / run.hours})
    r0 = t.n / run.hours if run.hours else float('nan')
    targets = list(xs or [])
    if record and record not in targets:
        targets.append(record)
    if not targets and len(run.sizes):
        targets = [float(np.max(run.sizes))]
    forecasts = [stats.time_to(r0, t, x) for x in targets]
    return {'run': run, 'y0': y0, 'tail': t, 'rates': rates, 'forecasts': forecasts, 'record': record,
            'best': float(np.max(run.sizes)) if len(run.sizes) else 0.0}


def format_summary(s: dict) -> str:
    run, t = s['run'], s['tail']
    head = f"{run.name}: {run.hours:.2f} h, {run.seeds:.3g} seeds ({run.seeds_per_second:.3g}/s)"
    if run.threads:
        head += f', {run.threads} threads'
    if run.cost_per_hour:
        head += f', ${run.cost_per_hour:.3f}/h'
    lines = [head]
    lines.append('  per hour: ' + ', '.join(f"{fmt_size(r['y'])}+ {r['per_hour']:.4g} ({r['lo']:.3g}-{r['hi']:.3g})" for r in s['rates']))
    if t.n:
        tl = f"  tail above {fmt_size(t.y0)}: e-fold {fmt_size(t.efold)} ({fmt_size(t.efold_lo)}-{fmt_size(t.efold_hi)}), n {t.n}"
        if not math.isnan(t.xi):
            tl += f"; Pareto shape {t.xi:+.3f} (p {t.xi_p:.2g}{', tail softens at the top' if t.xi < 0 and t.xi_p < 0.05 else ''})"
        lines.append(tl)
    lines.append(f"  best {fmt_size(s['best'])}" + (f"; record {fmt_size(s['record'])}" if s['record'] else ''))
    if s['forecasts']:
        lines.append('  time to: ' + ', '.join(f"{fmt_size(f.x)} {stats.hms(f.hours)} ({stats.hms(f.lo)}-{stats.hms(f.hi)})" for f in s['forecasts']))
    if run.stages:
        lines.append('  stages: ' + ', '.join(f"{st['name']} {st.get('share', 0):.0%}" + (f" (pass {st['out'] / st['in']:.3g})" if st.get('in') else '') for st in run.stages))
    return '\n'.join(lines)


def compare(a: Run, b: Run, y0: float | None = None, ys: list[float] | None = None, xs: list[float] | None = None) -> str:
    """Arms: B against A. Rate ratios with exact intervals, e-fold difference, time-to-X ratio split into the
    uniform and the tail term (above 1: A is faster)."""
    y0 = y0 if y0 is not None else max(default_y0(a), default_y0(b))
    ta, tb = stats.tail(a.sizes, y0), stats.tail(b.sizes, y0)
    ys = ys or [y0, y0 + ta.efold, y0 + 2 * ta.efold]
    out = [f'A = {a.name} ({a.hours:.2f} h), B = {b.name} ({b.hours:.2f} h)']
    for y in ys:
        ka, kb = int(np.sum(a.sizes >= y)), int(np.sum(b.sizes >= y))
        r, lo, hi = stats.rate_ratio(ka, a.hours, kb, b.hours)
        out.append(f'  {fmt_size(y)}+: A {ka / a.hours:.4g}/h, B {kb / b.hours:.4g}/h; A/B {r:.3f} ({lo:.3f}-{hi:.3f})')
    out.append(f'  e-fold above {fmt_size(y0)}: A {fmt_size(ta.efold)} ({fmt_size(ta.efold_lo)}-{fmt_size(ta.efold_hi)}), '
               f'B {fmt_size(tb.efold)} ({fmt_size(tb.efold_lo)}-{fmt_size(tb.efold_hi)})')
    for x in xs or [max(float(np.max(a.sizes, initial=0)), float(np.max(b.sizes, initial=0)))]:
        if ta.n and tb.n:
            r, lo, hi, uni, shape = stats.time_ratio(ta.n / a.hours, ta, tb.n / b.hours, tb, x)
            out.append(f'  time to {fmt_size(x)}: B/A {r:.3f} ({lo:.3f}-{hi:.3f}); log terms: uniform {uni:+.3f}, tail {shape:+.3f}')
    return '\n'.join(out)


def equiv(a: Run, b: Run) -> tuple[bool, str]:
    """Identical rows over the seed indices both runs covered (rows need a seed index column 'index' or both runs
    over the same range). Compares sorted rows of seed, x, z and every size column."""
    ra, rb = a.rows, b.rows
    if ra is None or rb is None:
        return False, 'rows were not read'
    cols = [c for c in ('seed', 'x', 'z', 's32', 's16', 's8', 's4', 'exact') if c in ra and c in rb]
    if 'index' in ra and 'index' in rb:
        lo = max(ra['index'].min(), rb['index'].min()); hi = min(ra['index'].max(), rb['index'].max())
        ra = ra[(ra['index'] >= lo) & (ra['index'] <= hi)]; rb = rb[(rb['index'] >= lo) & (rb['index'] <= hi)]
    sa = ra[cols].sort_values(cols).reset_index(drop=True)
    sb = rb[cols].sort_values(cols).reset_index(drop=True)
    if len(sa) == len(sb) and (sa.values == sb.values).all():
        return True, f'identical: {len(sa)} rows ({", ".join(cols)})'
    merged = sa.merge(sb, how='outer', indicator=True)
    only_a = merged[merged['_merge'] == 'left_only']; only_b = merged[merged['_merge'] == 'right_only']
    text = f'DIFFERENT: {len(sa)} vs {len(sb)} rows; {len(only_a)} only in A, {len(only_b)} only in B'
    if len(only_a):
        text += '\n  first only in A: ' + only_a.head(3).drop(columns='_merge').to_string(index=False, header=False)
    if len(only_b):
        text += '\n  first only in B: ' + only_b.head(3).drop(columns='_merge').to_string(index=False, header=False)
    return False, text


def recall(reference: pd.DataFrame, run: Run, bins: list[float] | None = None, tolerance: int = 64) -> str:
    """Known patches found again by a run over their seeds, by size bin. A patch counts as found when a row has its
    seed (and, if both give places, lies within `tolerance` quarts of it)."""
    rows = run.rows
    if rows is None:
        return 'rows were not read'
    found = []
    by_seed = {s: g for s, g in rows.groupby('seed')}
    for _, ref in reference.iterrows():
        g = by_seed.get(ref['seed'])
        if g is None:
            found.append(False)
            continue
        ok = True
        if 'x' in ref and 'x' in g.columns and str(ref.get('x', '')) != '':
            near = ((g['x'] - int(ref['x'])).abs() <= tolerance * 4) & ((g['z'] - int(ref['z'])).abs() <= tolerance * 4)
            ok = bool(near.any())
        found.append(ok)
    reference = reference.assign(found=found)
    bins = bins or list(np.quantile(reference['size'], [0, 0.5, 0.9])) + [float('inf')]
    out = [f'{run.name}: {int(np.sum(found))} of {len(found)} known patches found']
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (reference['size'] >= lo) & (reference['size'] < hi)
        if m.any():
            out.append(f'  {fmt_size(lo)} to {fmt_size(hi) if math.isfinite(hi) else "top"}: {int(reference[m]["found"].sum())} of {int(m.sum())}')
    return '\n'.join(out)


def stage_profile(run: Run) -> str:
    if not run.stages:
        return f'{run.name}: no stage profile'
    out = [f'{run.name}: {run.seeds:.3g} seeds in {run.hours:.2f} h']
    for st in run.stages:
        line = f"  {st['name']:<16s} time {st.get('share', 0):6.1%}"
        if st.get('in'):
            line += f"  in {st['in']:.4g}  out {st['out']:.4g}  pass {st['out'] / st['in']:.4g}"
        out.append(line)
    return '\n'.join(out)
