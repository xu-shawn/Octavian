#!/usr/bin/env python3
"""Whole-world flood ladders from bin/steps: every step from 64 to 8 quarts on 8 neighbours, its threshold the Q quantile of (lattice estimate / true
size) over a biome's largest known patches, times T, the last flood's threshold (which stays, like the steps themselves). The patches should come from
runs with a loose ladder: those that a tight one turned away are not in the sample.
usage: tools/fit/stepladder.py PROFILE STEPS.csv OUT [--q 0.05] [--scale 1] [--top 60]
STEPS.csv: 'seed x z' of the largest patches, one a line, through 'bin/steps BIOME:Y 8192 exact=1'"""
import argparse, csv, sys, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('profile'); ap.add_argument('steps'); ap.add_argument('out'); ap.add_argument('--q', type=float, default=.05)
ap.add_argument('--scale', type=float, default=1.); ap.add_argument('--top', type=int, default=60); a = ap.parse_args()
L = open(a.profile).read().splitlines(); F = [l.split('#')[0].split() for l in L if l.split()[:1] == ['flood']]
if any(x.startswith('w=') for l in F for x in l) or len(F) < 2: sys.exit('one flood only, or a widened one: left alone')
R = sorted(({k: float(v) for k, v in r.items()} for r in csv.DictReader(open(a.steps))), key=lambda r: -r['size']); R = [r for r in R if r['size'] > 0 and r['b8'] > 0][:a.top]
if len(R) < 20: sys.exit(f'only {len(R)} patches')
S = np.array([r['size'] for r in R]); T = float(F[-1][-1]); out = []; n = 0; msg = []
for l in L:
    if l.split()[:1] != ['flood']: out.append(l); continue
    x = l.split('#')[0].split(); s = int(x[1]); n += 1
    if s < 8 or n == len(F): out.append(l); continue
    q = np.array([r[f'b{s}'] for r in R]) / S; v = np.quantile(q, a.q) * a.scale * T
    out.append(f'flood {s} conn8 {v:.4g}'); msg.append(f'{s}: {x[-1]} -> {v:.4g} (median ratio {np.median(q):.2f})')
open(a.out, 'w').write('\n'.join(out) + '\n'); print(f'{len(R)} patches from {S.min() / 1e6:.3g}M, T {T}M; ' + ', '.join(msg))
