#!/usr/bin/env python3
"""K of a whole-world profile's line 'order K' (a world's sites by target count + K x the scan's score), from a run that floods far more sites than usual:
  bin/anywhere PROFILE START 0 DIR THREADS gpu=1 look=0 share=STEP:HALF:0.1:400 placelog=61      (a few minutes; hits.csv then lists every flooded site)
  tools/fit/orderfit.py PROFILE DIR/hits.csv [--size 0.95] [--first 32]
Prints for each K the part of the large patches (the finest estimate SIZE x the last flood's threshold or more) that stand among a world's first 16, 32 and
64 sites. K is chosen on one half of the worlds and judged on the other, both ways; if that is no better than K = 0, leave the line out. The order in the
run itself does not matter as long as the 400 hold all sites worth a flood."""
import argparse, csv, gzip, sys, numpy as np
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('profile'); ap.add_argument('hits'); ap.add_argument('--size', type=float, default=.95)
ap.add_argument('--first', type=int, default=32); a = ap.parse_args()
T = float([l.split() for l in open(a.profile) if l.startswith('flood')][-1][-1]) * 1e6 * a.size; num = lambda v: float(v) if v else 0.; worlds = {}
rows = csv.DictReader((gzip.open if a.hits.endswith('.gz') else open)(a.hits, 'rt'))
if 'share' not in rows.fieldnames: sys.exit('no share column: the run needs placelog=')
for r in rows:
    if None in r.values() or not r['share']: continue   # (a last row cut short)
    e = [num(r[k]) for k in ('exact', 's4', 's8', 's16', 's32', 's64')]; past = sum(v > 0 for v in e) >= 2   # (past the first flood)
    worlds.setdefault(r['seed'], []).append((next(v for v in e if v > 0) if past else 0, num(r['share']), num(r['score'])))
W = [np.array(v) for v in worlds.values() if max(x[0] for x in v) >= T]; n = sum((w[:, 0] >= T).sum() for w in W)
if len(W) < 4: sys.exit(f'only {len(W)} worlds with a large patch: run longer or lower --size')
A = np.concatenate(W); unit = A[:, 1].std() / A[:, 2].std(); Ks = [round(w * unit, 2) for w in (0, .1, .2, .4, .7, 1, 1.5, 2.5, 4, 8)]
def ranks(w, k): o = np.empty(len(w)); o[np.argsort(-(w[:, 1] + k * w[:, 2]), kind='stable')] = np.arange(len(w)); return o[w[:, 0] >= T]
R = [[ranks(w, k) for w in W] for k in Ks]; part = lambda i, ws, m: float((np.concatenate([R[i][j] for j in ws]) < m).mean()); every = range(len(W))
print(f'{len(W)} worlds with {n} patches of {T / 1e6:.2f}M and more\n{"K":>8} {"in 16":>6} {"in 32":>6} {"in 64":>6}')
for i, k in enumerate(Ks): print(f'{k:8g} ' + ' '.join(f'{part(i, every, m):6.2f}' for m in (16, 32, 64)))
halves = [every[::2], every[1::2]]; got = []
for x, y in (halves, halves[::-1]): i = max(range(len(Ks)), key=lambda i: part(i, x, a.first)); got.append((Ks[i], part(i, y, a.first), part(0, y, a.first)))
print(f'chosen on half the worlds: K {got[0][0]:g} and {got[1][0]:g}; on the other half {(got[0][1] + got[1][1]) / 2:.2f} within the first {a.first}, against {(got[0][2] + got[1][2]) / 2:.2f} with K = 0')
