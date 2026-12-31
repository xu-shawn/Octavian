#!/usr/bin/env python3
"""Side-by-side arms by their large patches at common absolute sizes (no bar needed). An arm is one or more run folders
(plain or .gz files); its patches are the distinct ones of hits.csv, each at its finest
estimate (exact, else s4, s8, ...), its time the engine's own. Levels: the sizes that about 1000 / 300 / 100 / 30 / 10
patches of all arms together reach. Ratios are against the first arm, with a 90% interval (binomial on the two counts).
Levels under an arm's flood thresholds compare estimates, not patches: read the high ones.
usage: tools/fit/ab_tail.py [--levels a,b,c] [--col exact|any] NAME=DIR[,DIR...] NAME=DIR[,DIR...] ..."""
import argparse, csv, glob, gzip, os, re, sys
from scipy.stats import beta

def op(p):
    return open(p) if os.path.exists(p) else gzip.open(p + '.gz', 'rt') if os.path.exists(p + '.gz') else None
def load(d):
    f = op(os.path.join(d, 'hits.csv')); seen = {}; secs = worlds = 0
    if f:
        try:
            for r in csv.DictReader(f):
                try: v = next((float(r[c]) for c in ('exact', 's4', 's8', 's16', 's32', 's64') if float(r.get(c) or 0) > 0), 0.0); e = float(r['exact'] or 0)
                except (ValueError, TypeError): continue
                k = (r['seed'], int(v)); seen[k] = (v, e, r)
        except EOFError: pass
    for line in op(os.path.join(d, 'engine.log')) or []:
        m = re.match(r'done: .* in ([\d.]+) s, (\d+) worlds', line)
        if m: secs, worlds = float(m[1]), int(m[2])
        m = re.match(r'(\d+) s: .* (\d+) worlds', line)
        if m and not secs: last = (float(m[1]), int(m[2]))
    if not secs: secs, worlds = locals().get('last', (0, 0))
    return list(seen.values()), secs, worlds

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('arms', nargs='+'); ap.add_argument('--levels'); ap.add_argument('--col', default='any'); a = ap.parse_args()
    arms = []
    for x in a.arms:
        n, ds = x.split('=', 1); H, S, W = [], 0, 0
        for d in ds.split(','):
            h, s, w = load(d); H += h; S += s; W += w
        arms.append((n, sorted((h[1] if a.col == 'exact' else h[0] for h in H), reverse=True), S / 60, W))
    pool = sorted((v for _, V, _, _ in arms for v in V), reverse=True)
    if a.levels: L = [float(x) * 1e6 for x in a.levels.split(',')]
    else: L = [pool[k - 1] for k in (1000, 300, 100, 30, 10) if len(pool) >= k]
    base = arms[0]
    print('size (M blocks2):'.ljust(34) + ''.join(f'{l / 1e6:>24.3f}' for l in L) + '      largest')
    for n, V, mins, W in arms:
        out = []
        for l in L:
            k = sum(v >= l for v in V); k0 = sum(v >= l for v in base[1])
            if n == base[0] or not mins or not k0: out.append(f'{k:6d}'.rjust(24)); continue
            t = mins / base[2]; q = lambda p: p / (1 - p) / t
            lo = q(beta.ppf(.05, k, k0 + 1)) if k else 0; hi = q(beta.ppf(.95, k + 1, k0))
            out.append(f'{k:6d} x{k / k0 / t:.2f} ({lo:.2f}-{hi:.2f})'.rjust(24))
        print(f'{n[:16]:16s} {mins:5.1f}m {W / max(mins, 1e-9) / 60:7.1f}w/s' + ''.join(out) + f'   {V[0] / 1e6 if V else 0:.3f}')
